//! `rope-by-row` and `attention-by-row` (`decode-sessions-in-one-pass`): one
//! row of each of several sessions, all of them in each launch
//! (`launch-shared-rows-together`). What differs from one row to the other,
//! its position and its session's stores, is given to the launch by value; the
//! blocks of a row compute what those of its session's own launch do, so that
//! the row has the same bits.

use cudarc::driver::{DeviceRepr, LaunchConfig, PushKernelArg};
use magnetar_core::operator::ATTENTION_BY_ROW_MAX_ROWS;
use magnetar_provider_api::operator_semantics::AttentionByRow;

use super::{
    ATTENTION_CHUNK_KEYS, ATTENTION_GQA_THREADS, ATTENTION_SPLIT_THREADS, CudaDeviceBuffer,
    CudaKernels, CudaRope, RopeForm, RowWord, combine_launch, grouped_decode_kernel,
    rope_launch_work_items, rows_cols_buf,
};
use crate::error::{CudaError, CudaErrorCode};

/// Rows that one launch takes: `SHARED_ROWS_MAX` in `kernels.cu`.
const MAX_ROWS: usize = ATTENTION_BY_ROW_MAX_ROWS;

/// `SharedRows` in `kernels.cu`: the rows held by each session's stores before
/// its new one, the addresses of these stores, and the chunks of keys its
/// attention is split into.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SharedRows {
    held: [u64; MAX_ROWS],
    k: [u64; MAX_ROWS],
    v: [u64; MAX_ROWS],
    chunks: [u64; MAX_ROWS],
    /// The device address of what a replay adds to each row's `held`, `k` and
    /// `v`, or zero.
    moved: u64,
}

// SAFETY: plain numbers, laid out as the Kernels' `SharedRows`.
unsafe impl DeviceRepr for SharedRows {}

/// `RowPositions` in `kernels.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RowPositions {
    at: [u64; MAX_ROWS],
    /// The device address of what a replay adds to each position, or zero.
    moved: u64,
}

// SAFETY: plain numbers, laid out as the Kernels' `RowPositions`.
unsafe impl DeviceRepr for RowPositions {}

/// The Kernel that splits the attention of several rows as `name`, one of
/// [`grouped_decode_kernel`]'s, splits that of one.
fn by_row_kernel(name: &str) -> Option<&'static str> {
    Some(match name {
        "attention_split_gqa64_4_kernel" => "attention_split_gqa64_4_by_row_kernel",
        "attention_split_gqa64_8_kernel" => "attention_split_gqa64_8_by_row_kernel",
        "attention_split_gqa128_4_kernel" => "attention_split_gqa128_4_by_row_kernel",
        "attention_split_gqa128_8_kernel" => "attention_split_gqa128_8_by_row_kernel",
        _ => return None,
    })
}

fn overflow<E>(_: E) -> CudaError {
    CudaError::new(
        CudaErrorCode::ShapeUnsupported,
        "a by-row launch size overflows a grid dimension",
    )
}

impl CudaKernels {
    /// `rope-by-row`: row `i` of `input` rotated at `positions[i]`, with the
    /// bits that [`Self::rope_scaled`] gives that row alone.
    pub fn rope_by_row(
        &self,
        input: &CudaDeviceBuffer,
        positions: &[u64],
        rope: &CudaRope<'_>,
    ) -> Result<CudaDeviceBuffer, CudaError> {
        Self::require_f32(&[input], "rope-by-row")?;
        let (rows, cols) = rows_cols_buf(input)?;
        if rows == 0 || rows != positions.len() as u64 {
            return Err(CudaError::new(
                CudaErrorCode::ShapeUnsupported,
                format!(
                    "rope-by-row of {rows} rows has {} positions",
                    positions.len()
                ),
            ));
        }
        let form = RopeForm::new(cols, rope)?;
        // Checked for every row before anything is launched.
        rope_launch_work_items(rows, rope.head_count, form.half)?;
        if !form.rotates_whole_heads() {
            self.forbid_in_capture("a buffer copy")?;
        }
        let mut out_dev = self.alloc_output(input.slice.len())?;
        if !form.rotates_whole_heads() {
            self.stream.memcpy_dtod(&input.slice, &mut out_dev)?;
        }
        let func = self.function("rope_by_row_kernel")?;
        for (group, positions) in positions.chunks(MAX_ROWS).enumerate() {
            let first = group * MAX_ROWS;
            let words: Vec<RowWord> = (first..first + positions.len())
                .map(RowWord::Position)
                .collect();
            let mut at = RowPositions {
                moved: self.moved_words(&["position_offset"], u64::MAX, &words)?,
                ..RowPositions::default()
            };
            at.at[..positions.len()].copy_from_slice(positions);
            let count = positions.len() as u64;
            let values = first * cols as usize..(first + positions.len()) * cols as usize;
            let from = input.slice.slice(values.clone());
            let mut to = out_dev.slice_mut(values);
            let mut args = self.stream.launch_builder(&func);
            args.arg(&from).arg(&mut to).arg(&count);
            form.push_shape(&mut args);
            args.arg(&at).arg(&form.head_count).arg(&form.half_split);
            form.push_scaling(&mut args);
            let work_items = rope_launch_work_items(count, rope.head_count, form.half)?;
            unsafe { args.launch(LaunchConfig::for_num_elems(work_items)) }?;
        }
        Ok(CudaDeviceBuffer {
            slice: out_dev,
            shape: input.shape.clone(),
            bf16: None,
            f16: None,
            q8: None,
            tq: None,
            kv_blocks: None,
        })
    }

    /// `attention-by-row`, its operands already checked: the K and V rows are
    /// written after the `held[i]` rows of `stores[2 i]` and `stores[2 i + 1]`,
    /// then each query attends to the `held[i] + 1` rows of its session. Each
    /// row has the bits of [`Self::attention`] over its own stores.
    pub(crate) fn attention_by_row(
        &self,
        config: &AttentionByRow,
        [q, k, v]: [&CudaDeviceBuffer; 3],
        held: &[u64],
        stores: &mut [CudaDeviceBuffer],
    ) -> Result<CudaDeviceBuffer, CudaError> {
        let score_scale = match config.scale {
            None => 0.0_f32,
            Some(scale) if scale > 0.0 => scale,
            Some(scale) => {
                return Err(CudaError::new(
                    CudaErrorCode::ShapeUnsupported,
                    format!("attention scale {scale} must be finite and positive"),
                ));
            }
        };
        let AttentionByRow {
            head_count,
            kv_head_count,
            head_dimension,
            ..
        } = *config;
        let kv_width = config.kv_width();
        let window = config.window_size.map(|w| w as i64).unwrap_or(-1);
        let rows = held.len() as u64;
        // All query heads of a KV head in one block where the shapes allow it,
        // as in a session's own launch.
        let grouped = grouped_decode_kernel(head_dimension, head_count / kv_head_count)
            .and_then(|(name, keys)| Some((by_row_kernel(name)?, keys)));
        let chunk_keys = grouped.map_or(ATTENTION_CHUNK_KEYS, |(_, keys)| keys);

        let mut sessions = SharedRows::default();
        let mut words = Vec::with_capacity(3 * held.len());
        let mut room = u64::MAX;
        for (row, (&held, stores)) in held.iter().zip(stores.as_chunks::<2>().0).enumerate() {
            let capacity = stores[0].shape[0];
            room = room.min(capacity - (held + 1));
            let [of_k, of_v] = [&stores[0], &stores[1]].map(|store| self.address(store));
            (sessions.held[row], sessions.k[row], sessions.v[row]) = (held, of_k, of_v);
            sessions.chunks[row] = capacity.div_ceil(chunk_keys).max(1);
            words.extend([
                RowWord::Position(row),
                RowWord::Store(of_k),
                RowWord::Store(of_v),
            ]);
        }
        let row_chunks = sessions.chunks.iter().copied().max().unwrap_or(1);
        let partial_len = usize::try_from(rows * head_count * row_chunks * (head_dimension + 2))
            .map_err(overflow)?;
        let written = u32::try_from(2 * rows * kv_width).map_err(overflow)?;
        let mut scratch = self.attention_scratch.lock().unwrap();
        let partial = self.attention_partials(&mut scratch, partial_len)?;
        // Allocated after the scratch buffer, so that a capture refusing to
        // grow it has not taken the output offered.
        let mut out_dev = self.alloc_output(q.slice.len())?;
        sessions.moved = self.moved_words(&["row_offset", "key_count"], room, &words)?;

        let write = self.function("kv_write_by_row_kernel")?;
        let mut args = self.stream.launch_builder(&write);
        args.arg(&k.slice)
            .arg(&v.slice)
            .arg(&sessions)
            .arg(&rows)
            .arg(&kv_width);
        unsafe { args.launch(LaunchConfig::for_num_elems(written)) }?;

        let grid = |heads: u64| -> Result<(u32, u32, u32), CudaError> {
            Ok((
                u32::try_from(row_chunks).map_err(overflow)?,
                u32::try_from(heads).map_err(overflow)?,
                rows as u32,
            ))
        };
        let split =
            self.function(grouped.map_or("attention_split_by_row_kernel", |(name, _)| name))?;
        let mut args = self.stream.launch_builder(&split);
        args.arg(&q.slice)
            .arg(&sessions)
            .arg(&mut *partial)
            .arg(&head_count)
            .arg(&kv_head_count);
        let launch = match grouped {
            Some(_) => LaunchConfig {
                grid_dim: grid(kv_head_count)?,
                block_dim: (ATTENTION_GQA_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            None => {
                args.arg(&head_dimension);
                LaunchConfig {
                    grid_dim: grid(head_count)?,
                    block_dim: (ATTENTION_SPLIT_THREADS, 1, 1),
                    shared_mem_bytes: u32::try_from(head_dimension * 4).map_err(overflow)?,
                }
            }
        };
        args.arg(&kv_width)
            .arg(&window)
            .arg(&row_chunks)
            .arg(&score_scale);
        unsafe { args.launch(launch) }?;

        let combine = self.function("attention_combine_by_row_kernel")?;
        let (mut launch, cache_weights) = combine_launch(head_count, head_dimension, row_chunks)?;
        launch.grid_dim.1 = rows as u32;
        let mut args = self.stream.launch_builder(&combine);
        args.arg(&*partial)
            .arg(&mut out_dev)
            .arg(&head_count)
            .arg(&head_dimension)
            .arg(&sessions)
            .arg(&row_chunks)
            .arg(&cache_weights);
        unsafe { args.launch(launch) }?;
        Ok(CudaDeviceBuffer {
            slice: out_dev,
            shape: q.shape.clone(),
            bf16: None,
            f16: None,
            q8: None,
            tq: None,
            kv_blocks: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Kernels read these by value: both sides must lay them out alike.
    #[test]
    fn the_kernels_take_as_many_rows_as_the_operator() {
        let source = super::super::KERNEL_SOURCE;
        assert!(source.contains(&format!("#define SHARED_ROWS_MAX {MAX_ROWS}\n")));
        assert_eq!(size_of::<SharedRows>(), (4 * MAX_ROWS + 1) * 8);
        assert_eq!(size_of::<RowPositions>(), (MAX_ROWS + 1) * 8);
    }

    #[test]
    fn every_grouped_decode_kernel_has_one_for_several_rows() {
        for dimension in [32, 64, 96, 128] {
            for group in 1..=9 {
                if let Some((name, _)) = grouped_decode_kernel(dimension, group) {
                    let several = by_row_kernel(name).expect(name);
                    assert_eq!(several.replace("_by_row", ""), name);
                    assert!(super::super::KERNEL_SOURCE.contains(several));
                }
            }
        }
    }
}
