//! Qwen4-Exp's QSA token selection on the Device (`support-qwen38-flash-next`,
//! design D7): which earlier tokens each query attends. The Reference is
//! `magnetar_provider_api::operator_semantics::qsa_select`. On the host it
//! cost a second a layer over a 4K-token prompt (12 s of 87 in run
//! 46837749987) and 0.1 ms a layer a decode step.
//!
//! Two Kernels: the pooled, normalized and rotated key of every complete block
//! of keys (computed once however many queries see it), then one block per
//! query that scores the blocks it sees, keeps the best by rank (the lower
//! block on a tie) and writes the kept blocks' tokens, then the incomplete
//! tail's, ascending, padded with -1.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use magnetar_provider_api::operator_semantics::QsaSelect;

use super::{CudaDeviceBuffer, CudaKernels};
use crate::error::{CudaError, CudaErrorCode};

/// Threads of `qsa_select_kernel`'s block (`QSA_THREADS` in `kernels.cu`).
const SELECT_THREADS: u32 = 256;
/// The dynamic shared memory a block may ask for without raising the
/// function's limit.
const SHARED_BYTES: u64 = 48 * 1024;

impl CudaKernels {
    /// `qsa-select`: `inputs` the queries `[T, head_count * head_dim]`, the raw
    /// index keys `[K, head_dim]` of every token so far and the key norm's
    /// weight `[head_dim]`; the selection `[T, slots]`. `None`, with nothing
    /// launched, when the keys have more blocks than a block's shared memory
    /// holds (the caller runs the shared semantics on the host).
    pub fn qsa_select(
        &self,
        [queries, keys, norm]: [&CudaDeviceBuffer; 3],
        config: &QsaSelect,
    ) -> Result<Option<CudaDeviceBuffer>, CudaError> {
        let shape_error = |detail: String| CudaError::new(CudaErrorCode::ShapeUnsupported, detail);
        // The key history may be a compact store (`quantize-kv-history`).
        let expanded;
        let keys = if keys.is_compact_kv() {
            expanded = self.expand_kv(keys)?;
            &expanded
        } else {
            keys
        };
        Self::require_f32(&[queries, keys, norm], "qsa-select")?;
        let (heads, dim, ratio) = (
            config.head_count as u64,
            config.head_dim as u64,
            config.compress_ratio as u64,
        );
        if heads == 0
            || dim == 0
            || ratio == 0
            || config.budget == 0
            || !(config.budget as u64).is_multiple_of(ratio)
            || config.rotary_dim as u64 > dim
            || !(config.rotary_dim).is_multiple_of(2)
            || !config.epsilon.is_finite()
            || config.epsilon <= 0.0
            || !(config.rope_base.is_finite() && config.rope_base > 1.0)
        {
            return Err(shape_error("invalid qsa-select geometry".into()));
        }
        let [tokens, width] = queries.shape[..] else {
            return Err(shape_error("qsa-select queries must be rank two".into()));
        };
        let [key_count, key_dim] = keys.shape[..] else {
            return Err(shape_error("qsa-select keys must be rank two".into()));
        };
        if width != heads * dim || key_dim != dim || norm.shape != [dim] || key_count < tokens {
            return Err(shape_error(format!(
                "qsa-select needs queries [T, {}], keys [K >= T, {dim}] and a norm [{dim}], got {:?}, {:?} and {:?}",
                heads * dim,
                queries.shape,
                keys.shape,
                norm.shape
            )));
        }
        let blocks = key_count / ratio;
        let shared = 4 * (heads * dim + 3 * blocks.max(1));
        if shared > SHARED_BYTES {
            return Ok(None);
        }
        let slots = config.slots() as u64;
        let kept_blocks = config.budget as u64 / ratio;
        let rotary_dim = config.rotary_dim as u64;

        let mut block_keys = self.alloc_output((blocks.max(1) * dim) as usize)?;
        if blocks > 0 {
            let func = self.function("qsa_block_keys_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&keys.slice)
                .arg(&norm.slice)
                .arg(&mut block_keys)
                .arg(&ratio)
                .arg(&dim)
                .arg(&config.epsilon)
                .arg(&config.weight_offset)
                .arg(&config.rope_base)
                .arg(&rotary_dim);
            let threads = dim.min(256) as u32;
            let config = LaunchConfig {
                grid_dim: (blocks as u32, 1, 1),
                block_dim: (threads.max(32), 1, 1),
                shared_mem_bytes: (4 * dim) as u32,
            };
            unsafe { args.launch(config) }?;
        }
        let mut out = self.alloc_output((tokens * slots) as usize)?;
        let scale = (dim as f32).sqrt().recip();
        let max_blocks = blocks.max(1);
        let func = self.function("qsa_select_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&queries.slice)
            .arg(&block_keys)
            .arg(&mut out)
            .arg(&tokens)
            .arg(&key_count)
            .arg(&heads)
            .arg(&dim)
            .arg(&ratio)
            .arg(&kept_blocks)
            .arg(&slots)
            .arg(&scale)
            .arg(&max_blocks);
        let launch = LaunchConfig {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (SELECT_THREADS, 1, 1),
            shared_mem_bytes: shared as u32,
        };
        unsafe { args.launch(launch) }?;
        Ok(Some(CudaDeviceBuffer {
            slice: out,
            shape: vec![tokens, slots],
            bf16: None,
            f16: None,
            q8: None,
            tq: None,
            kv_blocks: None,
        }))
    }
}
