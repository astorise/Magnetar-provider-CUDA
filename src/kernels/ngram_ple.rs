//! Qwen4-Exp's n-gram PLE on the Device (`support-qwen38-flash-next`): the
//! layer's embeddings project to a key (one value per stream feature) and a
//! value (one per feature), the key and the residual are normalized per
//! stream, their dot product gates the value, and a dilated depthwise
//! convolution over the gated values, with its history carried across steps,
//! is added back. The Reference is
//! `magnetar_provider_api::operator_semantics::ngram_ple`; the two
//! projections (26 and 6.5 million weights at the export's dimensions) read
//! their bfloat16 weights where they are, the norms are the gated residual's,
//! and the gate, the convolution and the history are one small Kernel each.

use cudarc::driver::{LaunchConfig, PushKernelArg};

use super::{CudaDeviceBuffer, CudaKernels};
use crate::error::{CudaError, CudaErrorCode};

/// Threads of `ngram_gate_kernel`'s block (`GR_THREADS` in `kernels.cu`).
const GATE_THREADS: u32 = 256;

fn shape_error(detail: impl Into<String>) -> CudaError {
    CudaError::new(CudaErrorCode::ShapeUnsupported, detail)
}

/// An `ngram-ple` node's geometry, from its attributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramPleGeometry {
    pub hc: u64,
    pub epsilon: f32,
    pub weight_offset: f32,
    pub conv_kernel: u64,
    pub conv_dilation: u64,
}

impl CudaKernels {
    /// `ngram-ple`: the residual plus the PLE's contribution `[tokens, hc *
    /// hidden]` and the next convolution history `[hc * hidden, state_len]`.
    /// `inputs`: the residual, the embeddings `[tokens, embed]`, the key
    /// projection `[hc * hidden, embed]` and value projection `[hidden,
    /// embed]` (checkpoint `[out, in]` order), the key, query and
    /// convolution norms `[hc * hidden]`, the convolution `[hc * hidden,
    /// kernel]` and its history.
    pub fn ngram_ple(
        &self,
        [
            hidden_states,
            embeddings,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv,
            state,
        ]: [&CudaDeviceBuffer; 9],
        geometry: NgramPleGeometry,
    ) -> Result<[CudaDeviceBuffer; 2], CudaError> {
        let NgramPleGeometry {
            hc,
            epsilon,
            weight_offset,
            conv_kernel,
            conv_dilation,
        } = geometry;
        Self::require_f32(
            &[
                hidden_states,
                embeddings,
                norm_key,
                norm_query,
                norm_conv,
                conv,
                state,
            ],
            "ngram-ple's activations, norms and convolution",
        )?;
        let [tokens, width] = hidden_states.shape[..] else {
            return Err(shape_error("ngram-ple's residual must be rank two"));
        };
        let [_, embed] = embeddings.shape[..] else {
            return Err(shape_error("ngram-ple's embeddings must be rank two"));
        };
        if hc < 2
            || conv_kernel == 0
            || conv_dilation == 0
            || width == 0
            || !width.is_multiple_of(hc)
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(shape_error("ngram-ple has an invalid geometry"));
        }
        let stream = width / hc;
        let state_len = (conv_kernel - 1) * conv_dilation;
        if embeddings.shape != [tokens, embed]
            || key_proj.shape != [width, embed]
            || value_proj.shape != [stream, embed]
            || [norm_key, norm_query, norm_conv]
                .iter()
                .any(|norm| norm.shape != [width])
            || conv.shape != [width, conv_kernel]
            || state.shape != [width, state_len]
        {
            return Err(shape_error(format!(
                "ngram-ple's inputs do not fit a residual {:?} over {hc} streams: embeddings {:?}, \
                 key {:?}, value {:?}, convolution {:?}, history {:?}",
                hidden_states.shape,
                embeddings.shape,
                key_proj.shape,
                value_proj.shape,
                conv.shape,
                state.shape
            )));
        }

        let key = self.project(embeddings, key_proj)?;
        let value = self.project(embeddings, value_proj)?;
        let key_normed = self.grouped_norm(&key, norm_key, hc, epsilon, weight_offset)?;
        drop(key);
        let query_normed =
            self.grouped_norm(hidden_states, norm_query, hc, epsilon, weight_offset)?;

        let mut gated = self.alloc_output((tokens * width) as usize)?;
        let func = self.function("ngram_gate_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&key_normed.slice)
            .arg(&query_normed.slice)
            .arg(&value.slice)
            .arg(&mut gated)
            .arg(&hc)
            .arg(&stream);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(tokens * hc).map_err(|_| shape_error("too many rows"))?,
                1,
                1,
            ),
            block_dim: (GATE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }?;
        drop((key_normed, query_normed, value));
        let gated = CudaDeviceBuffer {
            slice: gated,
            shape: vec![tokens, width],
            bf16: None,
            f16: None,
            q8: None,
            tq: None,
            kv_blocks: None,
        };
        let normed = self.grouped_norm(&gated, norm_conv, hc, epsilon, weight_offset)?;

        let mut out = self.alloc_output((tokens * width) as usize)?;
        let func = self.function("ngram_conv_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&gated.slice)
            .arg(&normed.slice)
            .arg(&conv.slice)
            .arg(&state.slice)
            .arg(&mut out)
            .arg(&tokens)
            .arg(&width)
            .arg(&conv_kernel)
            .arg(&conv_dilation)
            .arg(&state_len);
        unsafe { args.launch(LaunchConfig::for_num_elems((tokens * width) as u32)) }?;

        let mut next = self.alloc_output((width * state_len) as usize)?;
        let func = self.function("ngram_state_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&normed.slice)
            .arg(&state.slice)
            .arg(&mut next)
            .arg(&tokens)
            .arg(&width)
            .arg(&state_len);
        unsafe { args.launch(LaunchConfig::for_num_elems((width * state_len) as u32)) }?;
        let buffer = |slice, shape| CudaDeviceBuffer {
            slice,
            shape,
            bf16: None,
            f16: None,
            q8: None,
            tq: None,
            kv_blocks: None,
        };
        Ok([
            buffer(out, vec![tokens, width]),
            buffer(next, vec![width, state_len]),
        ])
    }
}
