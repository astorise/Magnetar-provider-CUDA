//! A long prompt's matmuls against packed weights on int8 products
//! ([`super::set_packed_prefill_int8`]).
//!
//! Over the rows a matmul reads a packed weight for as it is, the weight is dequantized to f32 and
//! split, with the activations, into bfloat16 terms (`matmul_split_tcp_with`): three or six Tensor
//! Core products of 16 inner values each, and ten bytes of scratch for each weight. Here the
//! weight is read as the int8 codes it is made of, with one f32 scale a run of 32 (`Q6_K`: two),
//! and the activations as int8 values with one f32 scale a run of 32, as the decode steps' and the
//! short prompts' are: one `s8` product of 32 inner values, exact in int32, and a little over a
//! byte of scratch for each weight. The value is that of the weight's dequantization times the
//! rounded activations, to float rounding.
//!
//! `Q4_K` also adds a constant to each run (`-dmin * min`): the run's constants, an
//! `[k / 32, n]` matrix, times the sums of the activations' runs, an `[m, k / 32]` one, is a
//! product of a 32nd of the size, which takes the two-term path and is the int8 product's addend.

use cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};

use super::gated_delta::Int8Tile;
use super::prefill_options::packed_prefill_int8;
use super::{
    CudaDeviceBuffer, CudaKernels, CudaQ8Weight, MatmulAddend, PackedWeightFormat,
    SPLIT_TCP_BLOCK_ROWS, SplitTerms3All, precise_projections,
};
use crate::error::CudaError;

/// A packed weight as an int8 product reads it: `[n, k]` codes, a run of 32 of an output column
/// after the other.
pub(super) struct Int8Weight {
    /// The codes' address.
    codes: u64,
    /// The address of the scales: one a run, or two (`halves`).
    scales: u64,
    /// Each half of a run has its own scale (`Q6_K`).
    halves: bool,
    /// Each run's constant, `[k / 32, n]` (`Q4_K`).
    offsets: Option<CudaSlice<f32>>,
    /// What `codes` and `scales` point to when it is not the weight itself.
    _unpacked: Option<(CudaSlice<i8>, CudaSlice<f32>)>,
}

/// What the matmuls of one prompt against `weights` share: the weights' codes, and room for the
/// activations of one block of rows.
struct Int8Prefill<'a> {
    weights: Vec<Int8Weight>,
    k: u64,
    n: u64,
    block_rows: u64,
    values: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    /// For weights with offsets.
    offsets: Option<OffsetProduct<'a>>,
}

/// The two-term product of the activations' run sums with the runs' offsets.
struct OffsetProduct<'a> {
    func: CudaFunction,
    sums: CudaSlice<f32>,
    /// The terms of each weight's offsets, then those of a block's sums.
    split: SplitTerms3All<'a>,
}

/// The rows of a prompt a block at a time: each block's first row and its rows.
fn row_blocks(rows: u64, block: u64) -> impl Iterator<Item = (u64, u64)> {
    (0..rows.div_ceil(block)).map(move |index| {
        let first = index * block;
        (first, block.min(rows - first))
    })
}

impl CudaKernels {
    /// `a x weight` (`[m, k] x [k, n]`) plus the addend, on int8 products. `None`, with nothing
    /// launched, when the option or the int8 activations are off, or for a shape, a format or a
    /// Device they do not take: the caller's bfloat16 path then serves it.
    pub(super) fn matmul_int8_rows(
        &self,
        a: &CudaDeviceBuffer,
        weight: &CudaQ8Weight,
        [m, k, n]: [u64; 3],
        addend: Option<MatmulAddend<'_>>,
    ) -> Result<Option<CudaDeviceBuffer>, CudaError> {
        let Some(prefill) = self.int8_prefill(&[weight], [m, k, n])? else {
            return Ok(None);
        };
        let out_dev = self.alloc_output((m * n) as usize)?;
        let out = out_dev.device_ptr(&self.stream).0;
        let (addend, addend_mode) = match addend {
            None => (0_u64, 0_i32),
            Some(MatmulAddend::Row(bias)) => (bias.slice.device_ptr(&self.stream).0, 1),
            Some(MatmulAddend::Full(residual)) => (residual.slice.device_ptr(&self.stream).0, 2),
        };
        for (first, rows) in row_blocks(m, prefill.block_rows) {
            self.int8_block_activations(&prefill, a, first, rows)?;
            // A full addend's rows follow the block's; a bias is every row's.
            let addend = match addend_mode {
                2 => addend + first * n * 4,
                _ => addend,
            };
            self.int8_block_product(
                &prefill,
                0,
                rows,
                out + first * n * 4,
                (addend, addend_mode),
            )?;
        }
        Ok(Some(rank_two(out_dev, m, n)))
    }

    /// `silu(a x gate) * (a x up)` on int8 products: what [`Self::matmul_int8_rows`] of each
    /// weight and `silu_mul` give, bit for bit, with the two products held a block of rows at a
    /// time. `None` as [`Self::matmul_int8_rows`].
    pub(super) fn gated_matmul_int8_rows(
        &self,
        a: &CudaDeviceBuffer,
        gate: &CudaQ8Weight,
        up: &CudaQ8Weight,
        [m, k, n]: [u64; 3],
    ) -> Result<Option<CudaDeviceBuffer>, CudaError> {
        let Some(prefill) = self.int8_prefill(&[gate, up], [m, k, n])? else {
            return Ok(None);
        };
        let silu_mul = self.function("silu_mul_kernel")?;
        // SAFETY: each block's products are written before `silu_mul_kernel` reads them, on this
        // one stream.
        let products = unsafe {
            self.stream
                .alloc::<f32>((2 * prefill.block_rows * n) as usize)
        }?;
        let gate_rows = products.device_ptr(&self.stream).0;
        let up_rows = gate_rows + prefill.block_rows * n * 4;
        let out_dev = self.alloc_output((m * n) as usize)?;
        let out = out_dev.device_ptr(&self.stream).0;
        for (first, rows) in row_blocks(m, prefill.block_rows) {
            self.int8_block_activations(&prefill, a, first, rows)?;
            self.int8_block_product(&prefill, 0, rows, gate_rows, (0, 0))?;
            self.int8_block_product(&prefill, 1, rows, up_rows, (0, 0))?;
            let count = rows * n;
            let out_rows = out + first * n * 4;
            let mut args = self.stream.launch_builder(&silu_mul);
            args.arg(&gate_rows)
                .arg(&up_rows)
                .arg(&out_rows)
                .arg(&count);
            unsafe { args.launch(LaunchConfig::for_num_elems(count as u32)) }?;
        }
        Ok(Some(rank_two(out_dev, m, n)))
    }

    /// The weights' codes and the scratch of `m` rows against them, or `None`, with nothing
    /// launched, for what the int8 products do not take.
    fn int8_prefill(
        &self,
        weights: &[&CudaQ8Weight],
        [m, k, n]: [u64; 3],
    ) -> Result<Option<Int8Prefill<'_>>, CudaError> {
        let block_rows = m.min(SPLIT_TCP_BLOCK_ROWS);
        if !packed_prefill_int8()
            || !self.int8_activations()
            || precise_projections()
            || !self.has_tensor_cores()
            || m == 0
            || !k.is_multiple_of(32)
            // The product's offsets are 32 bits.
            || block_rows * k > u64::from(u32::MAX)
            || n * k > u64::from(u32::MAX)
            || !weights.iter().all(|weight| {
                weight.stored_rows == n && weight.stored_cols == k && reads_as_codes(weight.format)
            })
        {
            return Ok(None);
        }
        let runs = k / 32;
        let with_offsets = weights
            .iter()
            .filter(|weight| weight.format == PackedWeightFormat::Q4K)
            .count();
        let split_func = if with_offsets == 0 {
            None
        } else {
            let Some((func, _)) = self.split_tcp_function([m, runs, n], true)? else {
                return Ok(None);
            };
            Some(func)
        };
        self.forbid_in_capture("a long prompt's int8 matmul temporaries")?;
        let offsets = match split_func {
            None => None,
            Some(func) => {
                let mut regions = vec![runs * n; with_offsets];
                regions.push(block_rows * runs);
                let Some(split) = self.split_bf16_3_regions(&regions)? else {
                    return Ok(None);
                };
                // SAFETY: `int8_run_sums_kernel` writes a block's sums before they are split.
                let sums = unsafe { self.stream.alloc::<f32>((block_rows * runs) as usize) }?;
                Some(OffsetProduct { func, sums, split })
            }
        };
        let weights = weights
            .iter()
            .map(|weight| self.int8_weight(weight, n, k))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(offsets) = &offsets {
            let with_offsets = weights.iter().filter_map(|weight| weight.offsets.as_ref());
            for (constants, terms) in with_offsets.zip(&offsets.split.1) {
                let address = constants.device_ptr(&self.stream).0;
                self.split_bf16_3_into(address, runs * n, *terms)?;
            }
        }
        // SAFETY: `quantize_activations_q8_kernel` writes a block's values and scales before the
        // products read them.
        let values = unsafe { self.stream.alloc::<i8>((block_rows * k) as usize) }?;
        let scales = unsafe { self.stream.alloc::<f32>((block_rows * runs) as usize) }?;
        Ok(Some(Int8Prefill {
            weights,
            k,
            n,
            block_rows,
            values,
            scales,
            offsets,
        }))
    }

    /// `weight` (`[n, k]` stored, of a format [`reads_as_codes`] names) as its codes.
    pub(super) fn int8_weight(
        &self,
        weight: &CudaQ8Weight,
        n: u64,
        k: u64,
    ) -> Result<Int8Weight, CudaError> {
        if weight.format == PackedWeightFormat::Q8_0 {
            // The blocks' quants and scales are what the product reads.
            return Ok(Int8Weight {
                codes: weight.quants.device_ptr(&self.stream).0,
                scales: weight.scales.device_ptr(&self.stream).0,
                halves: false,
                offsets: None,
                _unpacked: None,
            });
        }
        let halves = weight.format == PackedWeightFormat::Q6K;
        let runs_per_row = k / 32;
        let runs = n * runs_per_row;
        // SAFETY: the Kernels below write every element before the products, on this stream, read
        // them.
        let mut codes = unsafe { self.stream.alloc::<i8>((n * k) as usize) }?;
        let scale_count = if halves { 2 * runs } else { runs };
        let mut scales = unsafe { self.stream.alloc::<f32>(scale_count as usize) }?;
        let mut offsets = None;
        let config = LaunchConfig::for_num_elems(runs as u32);
        match weight.format {
            PackedWeightFormat::Q4K => {
                let constants = offsets.insert(unsafe { self.stream.alloc::<f32>(runs as usize) }?);
                let unpack = self.function("q4k_int8_codes_kernel")?;
                let mut args = self.stream.launch_builder(&unpack);
                args.arg(&weight.quants)
                    .arg(&mut codes)
                    .arg(&mut scales)
                    .arg(constants)
                    .arg(&n)
                    .arg(&runs_per_row);
                unsafe { args.launch(config) }?;
            }
            PackedWeightFormat::Q6K => {
                let unpack = self.function("q6k_int8_codes_kernel")?;
                let mut args = self.stream.launch_builder(&unpack);
                args.arg(&weight.quants)
                    .arg(&weight.scales)
                    .arg(&mut codes)
                    .arg(&mut scales)
                    .arg(&runs);
                unsafe { args.launch(config) }?;
            }
            PackedWeightFormat::Iq4Nl
            | PackedWeightFormat::Iq4Xs
            | PackedWeightFormat::Q4_0
            | PackedWeightFormat::Q4Zp => {
                let format = super::iq4_format(weight.format);
                let subscales = weight.quants.slice(super::iq4_subscale_offset(weight)..);
                let unpack = self.function("iq4_int8_codes_kernel")?;
                let mut args = self.stream.launch_builder(&unpack);
                args.arg(&format)
                    .arg(&weight.quants)
                    .arg(&subscales)
                    .arg(&weight.scales)
                    .arg(&mut codes)
                    .arg(&mut scales)
                    .arg(&runs);
                unsafe { args.launch(config) }?;
            }
            _ => {
                let format = super::iq_format(weight.format).expect("an IQ2/IQ3 format");
                let unpack = self.function("iq_int8_codes_kernel")?;
                let mut args = self.stream.launch_builder(&unpack);
                args.arg(&format)
                    .arg(&weight.quants)
                    .arg(&weight.scales)
                    .arg(&mut codes)
                    .arg(&mut scales)
                    .arg(&runs);
                unsafe { args.launch(config) }?;
            }
        }
        let (codes_address, scales_address) = (
            codes.device_ptr(&self.stream).0,
            scales.device_ptr(&self.stream).0,
        );
        Ok(Int8Weight {
            codes: codes_address,
            scales: scales_address,
            halves,
            offsets,
            _unpacked: Some((codes, scales)),
        })
    }

    /// `rows` rows of `a` from row `first` as int8 values, in the scratch of `prefill`, with the
    /// sums of their runs for weights with offsets.
    fn int8_block_activations(
        &self,
        prefill: &Int8Prefill<'_>,
        a: &CudaDeviceBuffer,
        first: u64,
        rows: u64,
    ) -> Result<(), CudaError> {
        let runs = rows * prefill.k / 32;
        let input = a.slice.device_ptr(&self.stream).0 + first * prefill.k * 4;
        let quantize = self.function("quantize_activations_q8_kernel")?;
        let mut args = self.stream.launch_builder(&quantize);
        args.arg(&input)
            .arg(&prefill.values)
            .arg(&prefill.scales)
            .arg(&runs);
        let config = LaunchConfig {
            grid_dim: (runs.div_ceil(4) as u32, 1, 1),
            block_dim: (32, 4, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }?;
        let Some(offsets) = &prefill.offsets else {
            return Ok(());
        };
        let sum = self.function("int8_run_sums_kernel")?;
        let mut args = self.stream.launch_builder(&sum);
        args.arg(&prefill.values)
            .arg(&prefill.scales)
            .arg(&offsets.sums)
            .arg(&runs);
        unsafe { args.launch(LaunchConfig::for_num_elems(runs as u32)) }?;
        let sums = offsets.sums.device_ptr(&self.stream).0;
        let terms = *offsets.split.1.last().expect("the sums' region");
        self.split_bf16_3_into(sums, runs, terms)
    }

    /// The block of activations in `prefill` times its weight `index`, plus the addend, into the
    /// `rows` rows at `out`.
    fn int8_block_product(
        &self,
        prefill: &Int8Prefill<'_>,
        index: usize,
        rows: u64,
        out: u64,
        addend: (u64, i32),
    ) -> Result<(), CudaError> {
        let weight = &prefill.weights[index];
        let mut addend = addend;
        if weight.offsets.is_some() {
            let offsets = prefill.offsets.as_ref().expect("made for this weight");
            // Its terms are in the order of the weights that have offsets.
            let region = prefill.weights[..index]
                .iter()
                .filter(|weight| weight.offsets.is_some())
                .count();
            self.launch_split_tcp(
                &offsets.func,
                *offsets.split.1.last().expect("the sums' region"),
                offsets.split.1[region],
                out,
                [rows, prefill.k / 32, prefill.n],
                addend,
                true,
            )?;
            // The int8 product adds itself to it, in place.
            addend = (out, 2);
        }
        self.launch_int8_product(
            Int8Tile::for_rows(rows),
            (&prefill.values, &prefill.scales),
            weight,
            out,
            [rows, prefill.k, prefill.n],
            addend,
        )
    }

    /// One launch of an int8 product: `m` rows of int8 activations against `weight`'s codes, into
    /// `out`, plus the addend (`addend_mode` 1: a row; 2: `m` rows, which may be `out` itself).
    pub(super) fn launch_int8_product(
        &self,
        tile: Int8Tile,
        (values, value_scales): (&CudaSlice<i8>, &CudaSlice<f32>),
        weight: &Int8Weight,
        out: u64,
        [m, k, n]: [u64; 3],
        (addend, addend_mode): (u64, i32),
    ) -> Result<(), CudaError> {
        let tile = if weight.halves {
            tile.of_halves()
        } else {
            tile
        };
        let name = tile.kernel(weight.halves);
        let func = self.tensor_function(name).ok_or_else(|| {
            CudaError::new(
                crate::error::CudaErrorCode::ShapeUnsupported,
                format!("{name} needs Tensor Cores"),
            )
        })?;
        let (row_tiles, col_tiles) = tile.tiles();
        let (rows, inner, columns) = (m as u32, k as u32, n as u32);
        let mut args = self.stream.launch_builder(&func);
        args.arg(values)
            .arg(value_scales)
            .arg(&weight.codes)
            .arg(&weight.scales)
            .arg(&out)
            .arg(&rows)
            .arg(&inner)
            .arg(&columns)
            .arg(&addend)
            .arg(&addend_mode);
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
        Ok(())
    }
}

/// Whether [`CudaKernels::int8_weight`] reads the format: int8 codes with one scale a run of 32
/// values, or one a half run.
fn reads_as_codes(format: PackedWeightFormat) -> bool {
    matches!(
        format,
        PackedWeightFormat::Q8_0
            | PackedWeightFormat::Q4K
            | PackedWeightFormat::Q6K
            | PackedWeightFormat::Q4_0
            | PackedWeightFormat::Q4Zp
            | PackedWeightFormat::Iq4Nl
            | PackedWeightFormat::Iq4Xs
            | PackedWeightFormat::Iq2Xxs
            | PackedWeightFormat::Iq3Xxs
            | PackedWeightFormat::Iq3S
    )
}

fn rank_two(slice: CudaSlice<f32>, m: u64, n: u64) -> CudaDeviceBuffer {
    CudaDeviceBuffer {
        slice,
        shape: vec![m, n],
        bf16: None,
        f16: None,
        q8: None,
        tq: None,
        kv_blocks: None,
    }
}

#[cfg(test)]
mod tests {
    use super::row_blocks;

    #[test]
    fn row_blocks_cover_a_prompt_once() {
        let blocks = |rows, block| row_blocks(rows, block).collect::<Vec<_>>();
        assert_eq!(blocks(4100, 2048), [(0, 2048), (2048, 2048), (4096, 4)]);
        assert_eq!(blocks(2048, 2048), [(0, 2048)]);
        assert_eq!(blocks(65, 65), [(0, 65)]);
    }
}
