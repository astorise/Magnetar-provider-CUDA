//! Qwen3.5's forms (`support-qwen38-flash-next`): the per-head `split` of
//! `q_proj` and the gated-delta linear-attention mixer. The mixer mirrors
//! `magnetar_provider_api::operator_semantics::gated_delta_mixer` step by
//! step: projections against the checkpoint-order `[out, in]` weights
//! ([`CudaKernels::project`]), then one Kernel per stage.

use cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};

use super::{CudaDeviceBuffer, CudaKernels, PackedWeightFormat};
use crate::error::{CudaError, CudaErrorCode};

/// The longest convolution history `gdn_conv_kernel` keeps
/// (`GDN_MAX_KERNEL` in `kernels.cu`).
pub const GATED_DELTA_MAX_CONV_KERNEL: u64 = 8;
/// The largest key head dimension `gdn_delta_kernel` keeps in registers
/// (`GDN_MAX_KEY_DIM` in `kernels.cu`).
pub const GATED_DELTA_MAX_KEY_DIM: u64 = 128;

/// A `gated-delta-mixer` node's geometry, from its attributes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GatedDeltaGeometry {
    pub key_heads: u64,
    pub value_heads: u64,
    pub key_dim: u64,
    pub value_dim: u64,
    pub conv_kernel: u64,
    pub epsilon: f32,
    /// The output gate is `sigmoid(z)` rather than `silu(z)`
    /// (`output_gate_type`).
    pub sigmoid_gate: bool,
    /// Value head `v` reads key head `v % key_heads` rather than `v /
    /// (value_heads / key_heads)` (`value_head_order = "tiled"`).
    pub tiled_value_heads: bool,
}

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

/// Output columns (warps) and rows of `a` one `gdn_project_kernel` block
/// serves (`GDN_PROJECT_WARPS`, `GDN_PROJECT_ROWS` in `kernels.cu`).
const PROJECT_WARPS: u64 = 8;
const PROJECT_ROWS: u64 = 8;
/// State columns one `gdn_delta_kernel` block advances (`GDN_DELTA_COLUMNS`), each shared by
/// `DELTA_SPLIT` threads (`GDN_DELTA_SPLIT`).
const DELTA_COLUMNS: u64 = 32;
const DELTA_SPLIT: u64 = 4;
/// Channels and tokens one `gdn_conv_kernel` block serves (`GDN_CONV_TOKENS` is the run of tokens
/// a thread takes).
const CONV_CHANNELS: u64 = 128;
const CONV_TOKENS: u64 = 32;
/// Threads per block of the kernels that give a warp to each row (`gdn_qk_norm_kernel`,
/// `gdn_gated_norm_kernel`).
const WARP_ROW_THREADS: u64 = 256;

/// The longest inner dimension a compact weight's projection takes the two-product kernel for.
/// `matmul_tcp_kernel` accumulates all of K in the Tensor Cores' accumulator (which truncates),
/// where `matmul_tcp_split2_kernel` adds each tile's products into an f32 sum with a rounding
/// add: over the gated residual's down projection (K of 10,240) the first was 2e-4 of the
/// result's scale away from the shared semantics (provider CI, run 48123936140), the second well
/// inside 1e-4. The up projection (K of 320) gained 1.7 ms a call of 4,032 tokens.
const COMPACT_TCP_MAX_K: u64 = 1024;

/// The shape of `int8_projection_tc*_kernel`: how many 16-row by 8-column tiles of the output a
/// warp holds (`MT x NT`: the more, the more output each decoded weight and each activation read
/// serve, and the more registers it takes) and whether it loads the next run's operands while
/// the Tensor Cores multiply this run's (`P`: about 40 registers more, the memory's latency
/// covered). Registers a thread, `ptxas` for sm_86: 163, 248, 121, 155, 70 and 96.
/// The tests that compare and time the shapes construct the ones a prompt does not run on.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Int8Tile {
    T4x4,
    T4x4P,
    T4x2,
    T4x2P,
    T2x2,
    T2x2P,
}

impl Int8Tile {
    /// Every shape, for the tests that compare them and time them.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 6] = [
        Self::T4x4,
        Self::T4x4P,
        Self::T4x2,
        Self::T4x2P,
        Self::T2x2,
        Self::T2x2P,
    ];

    /// The shape a prompt of `rows` rows runs on: four row tiles from 256 rows, where the grid has
    /// rows to fill it.
    fn for_rows(rows: u64) -> Self {
        if rows >= 256 {
            Self::T4x2P
        } else {
            Self::T2x2P
        }
    }

    fn kernel(self) -> &'static str {
        match self {
            Self::T4x4 => "int8_projection_tc4x4_kernel",
            Self::T4x4P => "int8_projection_tc4x4p_kernel",
            Self::T4x2 => "int8_projection_tc4x2_kernel",
            Self::T4x2P => "int8_projection_tc4x2p_kernel",
            Self::T2x2 => "int8_projection_tc2x2_kernel",
            Self::T2x2P => "int8_projection_tc2x2p_kernel",
        }
    }

    /// Row tiles and column tiles.
    fn tiles(self) -> (u64, u64) {
        match self {
            Self::T4x4 | Self::T4x4P => (4, 4),
            Self::T4x2 | Self::T4x2P => (4, 2),
            Self::T2x2 | Self::T2x2P => (2, 2),
        }
    }
}

/// The launch of a kernel with a warp for each of `rows` rows.
fn warp_per_row(rows: u64) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((rows * 32).div_ceil(WARP_ROW_THREADS) as u32, 1, 1),
        block_dim: (WARP_ROW_THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl CudaKernels {
    /// `x · weightᵀ` for a `[n, k]` weight in checkpoint `[out, in]` order,
    /// f32 or compact: one warp per output column reads its contiguous
    /// weight row (the generic matmul would read it with a stride of `k`).
    /// A packed weight takes the matmul's own path.
    pub(crate) fn project(
        &self,
        x: &CudaDeviceBuffer,
        weight: &CudaDeviceBuffer,
    ) -> Result<CudaDeviceBuffer, CudaError> {
        let ([m, _], [_, _]) = (&x.shape[..], &weight.shape[..]) else {
            return Err(shape_error("a projection needs rank-two operands"));
        };
        if weight.is_q8() || weight.is_tq() || m.div_ceil(PROJECT_ROWS) > 65_535 {
            // A packed checkpoint-order weight over a long prompt (the mixer's projections:
            // 4.5 s of the 4K prompt's 9 s of mixers, run 46893787234): the transposed
            // dequantization on the Tensor Cores with two bfloat16 terms of each operand,
            // as `project_dense`, where `matmul` keeps all three.
            if weight.is_q8()
                && *m > super::Q8_MATMUL_MAX_ROWS
                && let Some(out) = self.project_int8(x, weight, None)?
            {
                return Ok(out);
            }
            if weight.is_q8()
                && *m > super::Q8_MATMUL_MAX_ROWS
                && let [n, _] = weight.shape[..]
                && let [_, k] = x.shape[..]
            {
                let flipped = self.dequantize_packed(weight, None, true)?;
                if let Some(out) =
                    self.matmul_split_tcp_with(x, &flipped, [*m, k, n], None, true)?
                {
                    return Ok(out);
                }
            }
            return self.matmul(x, weight, false, true);
        }
        self.project_dense(x, weight)
    }

    /// [`Self::project`] for a packed weight over a long prompt on int8 products
    /// (`MAGNETAR_CUDA_INT8_PROJECTIONS`, `set_int8_projections`): the weight as the int8 codes it
    /// is made of (`iq4_int8_codes_kernel`, `iq_int8_codes_kernel`) with one f32 scale a run of
    /// 32 (`code * scale` is the value its dequantization gives, to the last bit), the prompt's
    /// activations as int8 values with one f32 scale a run of 32 (`quantize_activations_q8_kernel`,
    /// as the decode step's), and `mma.sync` `s8` products over a run, exact in int32, whose
    /// scaled sum is f32 (`int8_projection_tc*_kernel`). `None`, with nothing launched, when it is
    /// off or the shape or format is not one it reads: a weight stored transposed (its runs lie
    /// along the other axis), runs of other than one scale (`IQ2_XS`, `IQ2_S`, the K-quants, `Q8_0`
    /// which the dequantizing path serves), too few rows, or no Tensor Core module. A `tile` runs
    /// that shape of Kernel whatever the setting (the tests that compare the shapes).
    pub(crate) fn project_int8(
        &self,
        x: &CudaDeviceBuffer,
        weight: &CudaDeviceBuffer,
        tile: Option<Int8Tile>,
    ) -> Result<Option<CudaDeviceBuffer>, CudaError> {
        if tile.is_none() && !super::int8_projections_enabled() {
            return Ok(None);
        }
        let (Some(q8), &[m, k], &[n, weight_k]) =
            (weight.q8.as_ref(), &x.shape[..], &weight.shape[..])
        else {
            return Ok(None);
        };
        // Offsets are 32 bits in the Kernel.
        if x.is_compact()
            || q8.transposed
            || k != weight_k
            || q8.stored_rows != n
            || q8.stored_cols != k
            || m <= super::Q8_MATMUL_MAX_ROWS
            || !k.is_multiple_of(32)
            || m * k > u64::from(u32::MAX)
            || n * k > u64::from(u32::MAX)
        {
            return Ok(None);
        }
        let tile = tile.unwrap_or_else(|| Int8Tile::for_rows(m));
        let Some(func) = self.tensor_function(tile.kernel()) else {
            return Ok(None);
        };
        self.forbid_in_capture("an int8 projection's temporaries")?;
        let runs = n * k / 32;
        // SAFETY: the Kernels below write every element before the product, on this stream,
        // reads them.
        let mut codes = unsafe { self.stream.alloc::<i8>((n * k) as usize) }?;
        let mut run_scales = unsafe { self.stream.alloc::<f32>(runs as usize) }?;
        match q8.format {
            PackedWeightFormat::Iq4Nl | PackedWeightFormat::Iq4Xs | PackedWeightFormat::Q4_0 => {
                let format = super::iq4_format(q8.format);
                let subscales = q8.quants.slice(super::iq4_subscale_offset(q8)..);
                let unpack = self.function("iq4_int8_codes_kernel")?;
                let mut args = self.stream.launch_builder(&unpack);
                args.arg(&format)
                    .arg(&q8.quants)
                    .arg(&subscales)
                    .arg(&q8.scales)
                    .arg(&mut codes)
                    .arg(&mut run_scales)
                    .arg(&runs);
                unsafe { args.launch(LaunchConfig::for_num_elems(runs as u32)) }?;
            }
            PackedWeightFormat::Iq2Xxs | PackedWeightFormat::Iq3Xxs | PackedWeightFormat::Iq3S => {
                let format = super::iq_format(q8.format).expect("an IQ2/IQ3 format");
                let unpack = self.function("iq_int8_codes_kernel")?;
                let mut args = self.stream.launch_builder(&unpack);
                args.arg(&format)
                    .arg(&q8.quants)
                    .arg(&q8.scales)
                    .arg(&mut codes)
                    .arg(&mut run_scales)
                    .arg(&runs);
                unsafe { args.launch(LaunchConfig::for_num_elems(runs as u32)) }?;
            }
            _ => return Ok(None),
        }
        let blocks = m * k / 32;
        let mut aq = unsafe { self.stream.alloc::<i8>((m * k) as usize) }?;
        let mut ad = unsafe { self.stream.alloc::<f32>(blocks as usize) }?;
        let quantize = self.function("quantize_activations_q8_kernel")?;
        let mut args = self.stream.launch_builder(&quantize);
        args.arg(&x.slice).arg(&mut aq).arg(&mut ad).arg(&blocks);
        let config = LaunchConfig {
            grid_dim: (blocks.div_ceil(4) as u32, 1, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }?;
        let mut out = self.alloc_output((m * n) as usize)?;
        let (row_tiles, col_tiles) = tile.tiles();
        let (rows, columns) = (m as u32, n as u32);
        let inner = k as u32;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&aq)
            .arg(&ad)
            .arg(&codes)
            .arg(&run_scales)
            .arg(&mut out)
            .arg(&rows)
            .arg(&inner)
            .arg(&columns);
        let config = LaunchConfig {
            grid_dim: (
                n.div_ceil(u64::from(super::TC_EXPERT_WARPS) * 8 * col_tiles) as u32,
                m.div_ceil(16 * row_tiles) as u32,
                1,
            ),
            block_dim: (32, super::TC_EXPERT_WARPS, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }?;
        Ok(Some(buffer(out, vec![m, n])))
    }

    /// [`Self::project`] for a weight that is f32 or compact (not packed):
    /// `gdn_project_kernel`, one warp per output column. A packed weight a
    /// long prompt reads dequantized comes here too: the generic f32 matmul
    /// reads a transposed `b` one element a thread, a stride of `k` apart.
    pub(super) fn project_dense(
        &self,
        x: &CudaDeviceBuffer,
        weight: &CudaDeviceBuffer,
    ) -> Result<CudaDeviceBuffer, CudaError> {
        // Many rows (a prompt): the Tensor Cores, over the weight transposed
        // to the `[k, n]` they read. The gated residuals' projections of a
        // 4K-token prompt took 62 ms a call as SIMT multiply-adds (run
        // 46850353188: 5.9 s of 56 s). Shapes they do not take (a few
        // columns, an unaligned row) keep the projection Kernel.
        if let ([m, k], [n, k2]) = (&x.shape[..], &weight.shape[..])
            && *m >= super::MATMUL_TILE_MIN_ROWS
            && k == k2
            && !weight.is_q8()
            && !weight.is_tq()
        {
            // A compact (bfloat16) weight has no low term to multiply: two
            // products against the weight transposed as it is, not three
            // against an f32 copy. The same values, for a short inner
            // dimension (`COMPACT_TCP_MAX_K`); not with all three terms of
            // `MAGNETAR_CUDA_PRECISE_PROJECTIONS=1`.
            if weight.bf16.is_some()
                && *k <= COMPACT_TCP_MAX_K
                && !super::precise_projections()
                && let Some(out) = self.project_compact(x, weight, [*m, *k, *n])?
            {
                return Ok(out);
            }
            let transposed = self.transpose_to_f32(weight)?;
            if let Some(out) =
                self.matmul_split_tcp_with(x, &transposed, [*m, *k, *n], None, true)?
            {
                return Ok(out);
            }
        }
        self.project_simt(x, weight)
    }

    /// `x` (`[m, k]`) against the compact `weight` (`[n, k]`) on
    /// `matmul_tcp_kernel`: the weight transposed to a bfloat16 `[k, n]`
    /// (`transpose_bf16_kernel`), the hi and lo terms of `x` against it.
    /// `None`, with nothing launched, for shapes and devices the Kernel does
    /// not take.
    fn project_compact(
        &self,
        x: &CudaDeviceBuffer,
        weight: &CudaDeviceBuffer,
        [m, k, n]: [u64; 3],
    ) -> Result<Option<CudaDeviceBuffer>, CudaError> {
        if k % super::TCP_ALIGN != 0 || n % super::TCP_ALIGN != 0 || n.div_ceil(32) > 65_535 {
            return Ok(None);
        }
        let Some(func) = self.tensor_function("matmul_tcp_kernel") else {
            return Ok(None);
        };
        let Some((_split_lock, a_hi, a_lo)) = self.split_bf16(x, m * k)? else {
            return Ok(None);
        };
        let weight16 = self.bf16_address(weight);
        // SAFETY: `transpose_bf16_kernel` writes every element before the
        // Kernel below, on the same stream, reads them.
        let transposed = unsafe { self.stream.alloc::<u16>((k * n) as usize) }?;
        let transposed16 = transposed.device_ptr(&self.stream).0;
        let transpose = self.function("transpose_bf16_kernel")?;
        let mut args = self.stream.launch_builder(&transpose);
        args.arg(&weight16).arg(&transposed16).arg(&n).arg(&k);
        let config = LaunchConfig {
            grid_dim: (k.div_ceil(32) as u32, n.div_ceil(32) as u32, 1),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }?;
        let mut out = self.alloc_output((m * n) as usize)?;
        self.launch_tcp_compact(
            &func,
            (a_hi, a_lo),
            transposed16,
            [m, k, n],
            (&x.slice, 0),
            &mut out,
        )?;
        Ok(Some(buffer(out, vec![m, n])))
    }

    /// `weight` (`[n, k]`, f32 or compact) as an f32 `[k, n]`.
    fn transpose_to_f32(&self, weight: &CudaDeviceBuffer) -> Result<CudaDeviceBuffer, CudaError> {
        let [rows, cols] = weight.shape[..] else {
            return Err(shape_error("a transposition needs a rank-two weight"));
        };
        let weight16 = self.bf16_address(weight);
        let mut out = self.alloc_output((rows * cols) as usize)?;
        let func = self.function("transpose_to_f32_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&weight.slice)
            .arg(&weight16)
            .arg(&mut out)
            .arg(&rows)
            .arg(&cols);
        unsafe { args.launch(LaunchConfig::for_num_elems((rows * cols) as u32)) }?;
        Ok(buffer(out, vec![cols, rows]))
    }

    /// [`Self::project_dense`] on the projection Kernel alone.
    pub(super) fn project_simt(
        &self,
        x: &CudaDeviceBuffer,
        weight: &CudaDeviceBuffer,
    ) -> Result<CudaDeviceBuffer, CudaError> {
        let ([m, k], [n, k2]) = (&x.shape[..], &weight.shape[..]) else {
            return Err(shape_error("a projection needs rank-two operands"));
        };
        let (m, k, n) = (*m, *k, *n);
        if k != *k2 {
            return Err(shape_error(format!(
                "projection inner dimension mismatch: {k} vs {k2}"
            )));
        }
        Self::require_f32(&[x], "a projection")?;
        let weight16 = self.bf16_address(weight);
        let mut out = self.alloc_output((m * n) as usize)?;
        // A weight row of a multiple of 8 values is read 16 bytes a lane.
        let func = self.function(if k.is_multiple_of(8) {
            "gdn_project_wide_kernel"
        } else {
            "gdn_project_kernel"
        })?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&x.slice)
            .arg(&weight.slice)
            .arg(&weight16)
            .arg(&mut out)
            .arg(&m)
            .arg(&k)
            .arg(&n);
        let config = LaunchConfig {
            grid_dim: (
                n.div_ceil(PROJECT_WARPS) as u32,
                m.div_ceil(PROJECT_ROWS) as u32,
                1,
            ),
            block_dim: (32, PROJECT_WARPS as u32, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }?;
        Ok(buffer(out, vec![m, n]))
    }

    /// `split` (`split-per-head`): the last dimension divides into
    /// `head_count` equal blocks; the first half of every block goes to the
    /// first output and the second half to the second, block after block.
    /// `head_count = 1` halves the whole last dimension.
    pub fn split_halves(
        &self,
        input: &CudaDeviceBuffer,
        head_count: u64,
    ) -> Result<[CudaDeviceBuffer; 2], CudaError> {
        Self::require_f32(&[input], "split")?;
        let Some((&width, outer)) = input.shape.split_last() else {
            return Err(shape_error("split needs at least one dimension"));
        };
        if head_count == 0 || width == 0 || !width.is_multiple_of(2 * head_count) {
            return Err(shape_error(format!(
                "split of width {width} across {head_count} head(s) needs a multiple of {}",
                2 * head_count
            )));
        }
        let half = width / head_count / 2;
        let blocks = input.slice.len() as u64 / (2 * half);
        let len = (blocks * half) as usize;
        let mut left = self.alloc_output(len)?;
        let mut right = self.alloc_output(len)?;
        let func = self.function("split_halves_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&input.slice)
            .arg(&mut left)
            .arg(&mut right)
            .arg(&blocks)
            .arg(&half);
        unsafe { args.launch(LaunchConfig::for_num_elems(len as u32)) }?;
        let mut shape = outer.to_vec();
        shape.push(width / 2);
        Ok([buffer(left, shape.clone()), buffer(right, shape)])
    }

    /// `gated-delta-mixer`. `inputs` in the Operator's order: hidden
    /// `[T, H]`, convolution state `[C, K]`, recurrent state `[Vh, kd,
    /// vd]`, `in_proj_qkv` `[C, H]`, `in_proj_z` `[V, H]`, `in_proj_a` and
    /// `in_proj_b` `[Vh, H]`, the depthwise convolution `[C, K]`, `A_log`
    /// and `dt_bias` `[Vh]`, the norm `[vd]`, `out_proj` `[H, V]`, and an
    /// optional 0/1 token mask `[T]`. Returns the hidden output `[T, H]`
    /// and the next convolution and recurrent states.
    pub fn gated_delta_mixer(
        &self,
        inputs: &[&CudaDeviceBuffer],
        geometry: GatedDeltaGeometry,
    ) -> Result<[CudaDeviceBuffer; 3], CudaError> {
        let GatedDeltaGeometry {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            conv_kernel,
            epsilon,
            sigmoid_gate,
            tiled_value_heads,
        } = geometry;
        let tiled_flag = i32::from(tiled_value_heads);
        if !(12..=13).contains(&inputs.len()) {
            return Err(shape_error(
                "gated-delta mixer requires twelve or thirteen inputs",
            ));
        }
        if key_heads == 0
            || value_heads == 0
            || !value_heads.is_multiple_of(key_heads)
            || key_dim == 0
            || value_dim == 0
            || conv_kernel == 0
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(shape_error("invalid gated-delta geometry"));
        }
        if conv_kernel > GATED_DELTA_MAX_CONV_KERNEL || key_dim > GATED_DELTA_MAX_KEY_DIM {
            return Err(shape_error(format!(
                "the CUDA gated-delta mixer keeps at most {GATED_DELTA_MAX_CONV_KERNEL} \
                 convolution taps and {GATED_DELTA_MAX_KEY_DIM} key dimensions, got \
                 {conv_kernel} and {key_dim}"
            )));
        }
        let [tokens, hidden] = inputs[0].shape[..] else {
            return Err(shape_error("gated-delta hidden input must be rank two"));
        };
        let key_width = key_heads * key_dim;
        let value_width = value_heads * value_dim;
        let channels = 2 * key_width + value_width;
        let expected: [&[u64]; 13] = [
            &[tokens, hidden],
            &[channels, conv_kernel],
            &[value_heads, key_dim, value_dim],
            &[channels, hidden],
            &[value_width, hidden],
            &[value_heads, hidden],
            &[value_heads, hidden],
            &[channels, conv_kernel],
            &[value_heads],
            &[value_heads],
            &[value_dim],
            &[hidden, value_width],
            &[tokens],
        ];
        for (index, (input, shape)) in inputs.iter().zip(expected).enumerate() {
            if input.shape != shape {
                return Err(shape_error(format!(
                    "gated-delta input {index} has shape {:?}, expected {shape:?}",
                    input.shape
                )));
            }
        }
        // The projections read the weights (compact or packed) directly;
        // every other operand is read as f32.
        Self::require_f32(
            &[
                inputs[0], inputs[1], inputs[2], inputs[7], inputs[8], inputs[9], inputs[10],
            ],
            "gated-delta-mixer",
        )?;
        if let Some(mask) = inputs.get(12) {
            Self::require_f32(&[mask], "gated-delta-mixer")?;
        }
        let masked;
        let x = match inputs.get(12) {
            Some(mask) => {
                let mut out = self.alloc_output(inputs[0].slice.len())?;
                let func = self.function("mask_rows_kernel")?;
                let mut args = self.stream.launch_builder(&func);
                args.arg(&inputs[0].slice)
                    .arg(&mask.slice)
                    .arg(&mut out)
                    .arg(&tokens)
                    .arg(&hidden);
                unsafe { args.launch(LaunchConfig::for_num_elems((tokens * hidden) as u32)) }?;
                masked = buffer(out, vec![tokens, hidden]);
                &masked
            }
            None => inputs[0],
        };
        let mut clock = self.phase_clock();
        let projected = self.project(x, inputs[3])?;
        let z = self.project(x, inputs[4])?;
        let a = self.project(x, inputs[5])?;
        let b = self.project(x, inputs[6])?;
        self.phase_done("mixer: input projections", &mut clock)?;

        // The causal depthwise convolution and the next convolution state.
        let mut convolution_state = self.alloc_output((channels * conv_kernel) as usize)?;
        let mut convolved = self.alloc_output((tokens * channels) as usize)?;
        {
            let func = self.function("gdn_conv_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&projected.slice)
                .arg(&inputs[1].slice)
                .arg(&inputs[7].slice)
                .arg(&mut convolution_state)
                .arg(&mut convolved)
                .arg(&tokens)
                .arg(&channels)
                .arg(&conv_kernel);
            let config = LaunchConfig {
                grid_dim: (
                    channels.div_ceil(CONV_CHANNELS) as u32,
                    tokens.div_ceil(CONV_TOKENS) as u32,
                    1,
                ),
                block_dim: (CONV_CHANNELS as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        }
        self.phase_done("mixer: convolution", &mut clock)?;

        // Per-token, per-value-head decay and beta.
        let gate_len = tokens * value_heads;
        let mut decay = self.alloc_output(gate_len as usize)?;
        let mut beta = self.alloc_output(gate_len as usize)?;
        {
            let func = self.function("gdn_gates_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&a.slice)
                .arg(&b.slice)
                .arg(&inputs[8].slice)
                .arg(&inputs[9].slice)
                .arg(&mut decay)
                .arg(&mut beta)
                .arg(&tokens)
                .arg(&value_heads);
            unsafe { args.launch(LaunchConfig::for_num_elems(gate_len as u32)) }?;
        }
        self.phase_done("mixer: gates", &mut clock)?;

        // L2-normalized queries (scaled by 1/sqrt(key_dim)) and keys.
        let mut query = self.alloc_output((tokens * key_width) as usize)?;
        let mut key = self.alloc_output((tokens * key_width) as usize)?;
        {
            let func = self.function("gdn_qk_norm_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&convolved)
                .arg(&mut query)
                .arg(&mut key)
                .arg(&tokens)
                .arg(&channels)
                .arg(&key_heads)
                .arg(&key_dim);
            unsafe { args.launch(warp_per_row(tokens * key_heads)) }?;
        }
        self.phase_done("mixer: query and key norm", &mut clock)?;

        // The gated delta rule and the next recurrent state.
        let mut recurrent_state =
            self.alloc_output((value_heads * key_dim * value_dim) as usize)?;
        let mut values = self.alloc_output((tokens * value_width) as usize)?;
        {
            // Four rows to a load, and no lane without rows, at the widest key head (the models'
            // 128).
            let func = self.function(if key_dim == GATED_DELTA_MAX_KEY_DIM {
                "gdn_delta_kernel"
            } else {
                "gdn_delta_rows_kernel"
            })?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&query)
                .arg(&key)
                .arg(&convolved)
                .arg(&decay)
                .arg(&beta)
                .arg(&inputs[2].slice)
                .arg(&mut recurrent_state)
                .arg(&mut values)
                .arg(&tokens)
                .arg(&channels)
                .arg(&key_heads)
                .arg(&value_heads)
                .arg(&key_dim)
                .arg(&value_dim)
                .arg(&tiled_flag);
            let config = LaunchConfig {
                grid_dim: (value_width.div_ceil(DELTA_COLUMNS) as u32, 1, 1),
                block_dim: ((DELTA_COLUMNS * DELTA_SPLIT) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        }
        self.phase_done("mixer: delta rule", &mut clock)?;

        // The gated RMSNorm, then the output projection.
        let rows = tokens * value_heads;
        let sigmoid_flag = i32::from(sigmoid_gate);
        let mut normalized = self.alloc_output((tokens * value_width) as usize)?;
        {
            let func = self.function("gdn_gated_norm_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&values)
                .arg(&z.slice)
                .arg(&inputs[10].slice)
                .arg(&mut normalized)
                .arg(&rows)
                .arg(&value_dim)
                .arg(&epsilon)
                .arg(&sigmoid_flag);
            unsafe { args.launch(warp_per_row(rows)) }?;
        }
        let normalized = buffer(normalized, vec![tokens, value_width]);
        self.phase_done("mixer: gated norm", &mut clock)?;
        let output = self.project(&normalized, inputs[11])?;
        self.phase_done("mixer: output projection", &mut clock)?;
        Ok([
            output,
            buffer(convolution_state, vec![channels, conv_kernel]),
            buffer(recurrent_state, vec![value_heads, key_dim, value_dim]),
        ])
    }
}
