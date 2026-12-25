//! Qwen4-Exp's four-stream gated residual on the Device
//! (`support-qwen38-flash-next`): the residual `[tokens, hc * hidden]`
//! normalized per stream, projected down to a low rank and up again, mixed
//! into the block's input and given the per-stream write weights, then added
//! back stream by stream. The Reference is
//! `magnetar_provider_api::operator_semantics::gated_residual`; the three
//! projections read the weights where they are (bfloat16 or f32) through
//! [`CudaKernels::project`], and the rest is one small Kernel each, so a node
//! is a few launches and no transfer. A decode step's node (one token) takes
//! two launches instead of seven ([`CudaKernels::gated_residual_fused`]).

use cudarc::driver::{LaunchConfig, PushKernelArg};

use super::{CudaDeviceBuffer, CudaKernels};
use crate::error::{CudaError, CudaErrorCode};

/// Threads of `gr_normalize_kernel`'s block (`GR_THREADS` in `kernels.cu`).
const NORMALIZE_THREADS: u32 = 256;
/// Threads of `gr_mix_kernel`'s block, along the features.
const MIX_THREADS: u64 = 256;
/// Warps of the fused Kernels' blocks, and the most streams they take
/// (`GRF_WARPS`, `GRF_MAX_HC` in `kernels.cu`).
const FUSED_WARPS: u64 = 8;
const FUSED_MAX_STREAMS: u64 = 8;
/// The shared memory a block takes without asking for more.
const FUSED_SHARED_BYTES: u64 = 48 * 1024;
/// The static shared memory `gr_fused_down_kernel` declares on top of its
/// dynamic one (`partial[GRF_WARPS][GRF_MAX_HC]` and `scale[GRF_MAX_HC]`, in
/// floats): the limit above covers both.
const FUSED_STATIC_SHARED_BYTES: u64 = (FUSED_WARPS * FUSED_MAX_STREAMS + FUSED_MAX_STREAMS) * 4;

/// Whether a one-token node runs on the fused Kernels
/// (`MAGNETAR_CUDA_FUSED_GATED_RESIDUAL=0` keeps the separate ones, to compare).
fn fused_gated_residual() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MAGNETAR_CUDA_FUSED_GATED_RESIDUAL").as_deref() != Ok("0"))
}

fn shape_error(detail: impl Into<String>) -> CudaError {
    CudaError::new(CudaErrorCode::ShapeUnsupported, detail)
}

fn buffer(slice: cudarc::driver::CudaSlice<f32>, shape: Vec<u64>) -> CudaDeviceBuffer {
    CudaDeviceBuffer {
        slice,
        shape,
        bf16: None,
        f16: None,
        q8: None,
        tq: None,
        kv_blocks: None,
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
        if tokens == 1
            && fused_gated_residual()
            && let Some(done) = self.gated_residual_fused(
                [residual, norm_weight, down, up],
                inject,
                hc,
                [hidden, rank],
                [epsilon, weight_offset],
            )?
        {
            return Ok(done);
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
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(hidden.div_ceil(MIX_THREADS))
                    .map_err(|_| shape_error("too many features"))?,
                u32::try_from(tokens.clamp(1, 65_535)).expect("clamped to a grid dimension"),
                1,
            ),
            block_dim: (MIX_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }?;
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

    /// [`Self::gated_residual`] of one token in two launches: the first
    /// normalizes the residual (in every block) and gives each warp one row of
    /// `down` or of the injection projection, the second gives each warp one
    /// feature of the mixed input (see `gr_fused_down_kernel`). `None`, with
    /// nothing launched, for shapes the Kernels do not take (more than eight
    /// streams, widths that are not multiples of eight, a block's shared memory,
    /// static and dynamic, past 48 KB) and packed or F16 weights.
    fn gated_residual_fused(
        &self,
        [residual, norm_weight, down, up]: [&CudaDeviceBuffer; 4],
        inject: Option<&CudaDeviceBuffer>,
        hc: u64,
        [hidden, rank]: [u64; 2],
        [epsilon, weight_offset]: [f32; 2],
    ) -> Result<Option<(CudaDeviceBuffer, Option<CudaDeviceBuffer>)>, CudaError> {
        let width = hc * hidden;
        // The forms its Kernels do not read.
        let packed =
            |weight: &CudaDeviceBuffer| weight.is_q8() || weight.is_tq() || weight.is_f16();
        if hc > FUSED_MAX_STREAMS
            || !width.is_multiple_of(8)
            || !rank.is_multiple_of(8)
            || width * 4 + FUSED_STATIC_SHARED_BYTES > FUSED_SHARED_BYTES
            || rank * 4 > FUSED_SHARED_BYTES
            || packed(down)
            || packed(up)
            || inject.is_some_and(packed)
        {
            return Ok(None);
        }
        let columns = rank + inject.map_or(0, |_| hc);
        let mut clock = self.phase_clock();
        let mut normed = self.alloc_output(width as usize)?;
        let mut low = self.alloc_output(rank as usize)?;
        let mut write = self.alloc_output(hc as usize)?;
        // Without an injection projection the Kernel never reads these.
        let injection = inject.unwrap_or(down);
        let (down16, inject16) = (self.bf16_address(down), self.bf16_address(injection));
        let func = self.function("gr_fused_down_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&residual.slice)
            .arg(&norm_weight.slice)
            .arg(&down.slice)
            .arg(&down16)
            .arg(&injection.slice)
            .arg(&inject16)
            .arg(&mut normed)
            .arg(&mut low)
            .arg(&mut write)
            .arg(&hc)
            .arg(&hidden)
            .arg(&rank)
            .arg(&columns)
            .arg(&epsilon)
            .arg(&weight_offset);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(columns.div_ceil(FUSED_WARPS))
                    .map_err(|_| shape_error("too many columns"))?,
                1,
                1,
            ),
            block_dim: (32, FUSED_WARPS as u32, 1),
            shared_mem_bytes: (width * 4) as u32,
        };
        unsafe { args.launch(config) }?;
        self.phase_done(
            "gated-residual: norm, down and injection projections",
            &mut clock,
        )?;

        let mut mixed = self.alloc_output(hidden as usize)?;
        let up16 = self.bf16_address(up);
        let func = self.function("gr_fused_up_mix_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&normed)
            .arg(&low)
            .arg(&up.slice)
            .arg(&up16)
            .arg(&mut mixed)
            .arg(&hc)
            .arg(&hidden)
            .arg(&rank);
        let config = LaunchConfig {
            grid_dim: (
                u32::try_from(hidden.div_ceil(FUSED_WARPS))
                    .map_err(|_| shape_error("too many features"))?,
                1,
                1,
            ),
            block_dim: (32, FUSED_WARPS as u32, 1),
            shared_mem_bytes: (rank * 4) as u32,
        };
        unsafe { args.launch(config) }?;
        self.phase_done("gated-residual: up projection and mix", &mut clock)?;
        let write = inject.map(|_| buffer(write, vec![1, hc]));
        Ok(Some((buffer(mixed, vec![1, hidden]), write)))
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
