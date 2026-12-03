//! Qwen4-Exp's four-stream gated residual on the Device
//! (`support-qwen38-flash-next`): the residual `[tokens, hc * hidden]`
//! normalized per stream, projected down to a low rank and up again, mixed
//! into the block's input and given the per-stream write weights, then added
//! back stream by stream. The Reference is
//! `magnetar_provider_api::operator_semantics::gated_residual`; the three
//! projections read the weights where they are (bfloat16 or f32) through
//! [`CudaKernels::project`], and the rest is one small Kernel each, so a node
//! is a few launches and no transfer.

use cudarc::driver::{LaunchConfig, PushKernelArg};

use super::{CudaDeviceBuffer, CudaKernels};
use crate::error::{CudaError, CudaErrorCode};

/// Threads of `gr_normalize_kernel`'s block (`GR_THREADS` in `kernels.cu`).
const NORMALIZE_THREADS: u32 = 256;

fn shape_error(detail: impl Into<String>) -> CudaError {
    CudaError::new(CudaErrorCode::ShapeUnsupported, detail)
}

fn buffer(slice: cudarc::driver::CudaSlice<f32>, shape: Vec<u64>) -> CudaDeviceBuffer {
    CudaDeviceBuffer {
        slice,
        shape,
        bf16: None,
        q8: None,
        tq: None,
    }
}

impl CudaKernels {
    /// `gated-residual`: the mixed block input `[tokens, hidden]` and, with
    /// the injection projection `[hc, hc * hidden]`, the per-stream write
    /// weights `[tokens, hc]`; `gated-residual-final` takes no injection
    /// projection. `down` is `[rank, hc * hidden]` and `up` `[hc * hidden,
    /// rank]` (checkpoint `[out, in]` order).
    pub fn gated_residual(
        &self,
        [residual, norm_weight, down, up]: [&CudaDeviceBuffer; 4],
        inject: Option<&CudaDeviceBuffer>,
        hc: u64,
        epsilon: f32,
        weight_offset: f32,
    ) -> Result<(CudaDeviceBuffer, Option<CudaDeviceBuffer>), CudaError> {
        Self::require_f32(
            &[residual, norm_weight],
            "gated-residual's residual and norm",
        )?;
        let [tokens, width] = residual.shape[..] else {
            return Err(shape_error("gated-residual input must be rank two"));
        };
        if hc < 2
            || width == 0
            || !width.is_multiple_of(hc)
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(shape_error(
                "gated-residual needs hc_count >= 2, a width that hc_count divides and a positive epsilon",
            ));
        }
        let hidden = width / hc;
        let [rank, _] = down.shape[..] else {
            return Err(shape_error(
                "gated-residual's down projection must be rank two",
            ));
        };
        if norm_weight.shape != [width]
            || down.shape != [rank, width]
            || up.shape != [width, rank]
            || inject.is_some_and(|inject| inject.shape != [hc, width])
        {
            return Err(shape_error(format!(
                "gated-residual's weights do not fit a residual of {width} features over {hc} \
                 streams: norm {:?}, down {:?}, up {:?}",
                norm_weight.shape, down.shape, up.shape
            )));
        }
        let mut clock = self.phase_clock();
        let normed = self.grouped_norm(residual, norm_weight, hc, epsilon, weight_offset)?;
        self.phase_done("gated-residual: norm", &mut clock)?;

        // `silu(down(n) / hc)`, then `up` of it.
        let mut low = self.project(&normed, down)?;
        self.phase_done("gated-residual: down projection", &mut clock)?;
        let func = self.function("gr_activate_kernel")?;
        let count = tokens * rank;
        let hc_f = hc as f32;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&mut low.slice).arg(&count).arg(&hc_f);
        unsafe { args.launch(LaunchConfig::for_num_elems(count as u32)) }?;
        self.phase_done("gated-residual: activation", &mut clock)?;
        let up_out = self.project(&low, up)?;
        drop(low);
        self.phase_done("gated-residual: up projection", &mut clock)?;

        let mut mixed = self.alloc_output((tokens * hidden) as usize)?;
        let func = self.function("gr_mix_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&normed.slice)
            .arg(&up_out.slice)
            .arg(&mut mixed)
            .arg(&tokens)
            .arg(&hc)
            .arg(&hidden);
        unsafe { args.launch(LaunchConfig::for_num_elems((tokens * hidden) as u32)) }?;
        drop(up_out);
        let mixed = buffer(mixed, vec![tokens, hidden]);
        self.phase_done("gated-residual: mix", &mut clock)?;

        let write = match inject {
            None => None,
            Some(inject) => {
                let injected = self.project(&normed, inject)?;
                let mut write = self.alloc_output((tokens * hc) as usize)?;
                let func = self.function("gr_write_weights_kernel")?;
                let count = tokens * hc;
                let mut args = self.stream.launch_builder(&func);
                args.arg(&injected.slice)
                    .arg(&mut write)
                    .arg(&count)
                    .arg(&hc_f);
                unsafe { args.launch(LaunchConfig::for_num_elems(count as u32)) }?;
                Some(buffer(write, vec![tokens, hc]))
            }
        };
        self.phase_done("gated-residual: injection", &mut clock)?;
        Ok((mixed, write))
    }

    /// `gated-residual-inject`: `residual + block * write` for every stream,
    /// `[tokens, hc * hidden]`.
    pub fn gated_residual_inject(
        &self,
        residual: &CudaDeviceBuffer,
        block: &CudaDeviceBuffer,
        write: &CudaDeviceBuffer,
    ) -> Result<CudaDeviceBuffer, CudaError> {
        Self::require_f32(&[residual, block, write], "gated-residual-inject")?;
        let ([tokens, hidden], [write_tokens, hc]) = (&block.shape[..], &write.shape[..]) else {
            return Err(shape_error(
                "gated-residual-inject's block output and write weights must be rank two",
            ));
        };
        let (tokens, hidden, hc) = (*tokens, *hidden, *hc);
        if write_tokens != &tokens || residual.shape != [tokens, hc * hidden] {
            return Err(shape_error(format!(
                "gated-residual-inject: residual {:?}, block {:?} and write weights {:?} do not \
                 fit",
                residual.shape, block.shape, write.shape
            )));
        }
        let count = tokens * hc * hidden;
        let mut out = self.alloc_output(count as usize)?;
        let func = self.function("gr_inject_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&residual.slice)
            .arg(&block.slice)
            .arg(&write.slice)
            .arg(&mut out)
            .arg(&tokens)
            .arg(&hc)
            .arg(&hidden);
        unsafe { args.launch(LaunchConfig::for_num_elems(count as u32)) }?;
        Ok(buffer(out, residual.shape.clone()))
    }

    /// `repeat-features`: `[tokens, width]` repeated `count` times along the
    /// features.
    pub fn repeat_features(
        &self,
        input: &CudaDeviceBuffer,
        count: u64,
    ) -> Result<CudaDeviceBuffer, CudaError> {
        Self::require_f32(&[input], "repeat-features")?;
        let [tokens, width] = input.shape[..] else {
            return Err(shape_error("repeat-features input must be rank two"));
        };
        if count == 0 {
            return Err(shape_error("repeat-features needs a positive count"));
        }
        let total = tokens * width * count;
        let mut out = self.alloc_output(total as usize)?;
        let func = self.function("gr_repeat_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&input.slice)
            .arg(&mut out)
            .arg(&tokens)
            .arg(&width)
            .arg(&count);
        unsafe { args.launch(LaunchConfig::for_num_elems(total as u32)) }?;
        Ok(buffer(out, vec![tokens, width * count]))
    }
}

impl CudaKernels {
    /// `x` (`[tokens, hc * hidden]`) normalized per stream (groups of
    /// `hidden`) by the reciprocal of its root mean square and `offset +
    /// weight`, `weight` being `[hc * hidden]`: the norms of the gated
    /// residual and of the n-gram PLE.
    pub(super) fn grouped_norm(
        &self,
        x: &CudaDeviceBuffer,
        weight: &CudaDeviceBuffer,
        hc: u64,
        epsilon: f32,
        offset: f32,
    ) -> Result<CudaDeviceBuffer, CudaError> {
        let [tokens, width] = x.shape[..] else {
            return Err(shape_error("a grouped norm needs a rank-two input"));
        };
        let hidden = width / hc;
        let mut out = self.alloc_output((tokens * width) as usize)?;
        let func = self.function("gr_normalize_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&x.slice)
            .arg(&weight.slice)
            .arg(&mut out)
            .arg(&hc)
            .arg(&hidden)
            .arg(&epsilon)
            .arg(&offset);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(tokens * hc).map_err(|_| shape_error("too many rows"))?,
                1,
                1,
            ),
            block_dim: (NORMALIZE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }?;
        Ok(buffer(out, vec![tokens, width]))
    }
}
