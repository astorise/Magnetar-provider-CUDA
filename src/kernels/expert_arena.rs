//! The experts' memory on the Device as one arena (`support-qwen38-flash-next`,
//! task 4.2): a single allocation for the cache of expert matrices, cut into
//! slots by geometry, instead of two allocations a matrix.
//!
//! The first form kept every matrix as a buffer of its own and recycled the
//! memory of what it evicted. On the real export that still left the Device
//! out of memory at the first Kernel that wanted a large block, with the
//! allocation pool reserving every byte (11.4 GiB) for 6 to 9 GiB used: the
//! pool was fragmented by thousands of small buffers. Here the pool sees the
//! arena once, at its first miss, and nothing else of the cache.
//!
//! A miss reads the matrix's bytes from the artifact's mapping straight into
//! page-locked memory (no host allocation, no host conversion), copies them
//! asynchronously to a ring of raw buffers on the Device, and one small Kernel
//! splits the blocks into the slot's quant bytes and scales (for `IQ1_M`,
//! whose `d` is spread over its scale words, it copies the 56 bytes and
//! assembles the `d`). The expert Kernels are the generic
//! `iq_matmul_rows_int8_kernel`, `iq1m_matmul_rows_int8_kernel`,
//! `q2_0_matmul_rows_int8_kernel` and `iq4_matmul_rows_int8_kernel` launched
//! on the slot's memory: a `Q2_0` matrix keeps its 2-bit codes (0.31 bytes a
//! value on the Device, where the `Q4_0` it equals takes 0.63).

use std::collections::HashMap;

use cudarc::driver::{CudaEvent, CudaSlice, LaunchConfig, PinnedHostSlice, PushKernelArg};
use magnetar_core::TensorResourceId;
use magnetar_provider_api::ExpertTable;
use magnetar_provider_api::packed_weight::PackedWeightFormat;

use super::{CudaDeviceBuffer, CudaKernels, Int8Scratch, iq_format, iq4_format};
use crate::error::{CudaError, CudaErrorCode};

/// Raw buffers in the ring a miss goes through (host staging and Device).
const RING: usize = 4;
/// Threads of the unpacking Kernels.
const UNPACK_THREADS: u64 = 256;
/// The fewest slots a geometry gets, so one expert's matrices always fit.
const MIN_SLOTS: u64 = 8;

/// What decides whether one matrix's slot can hold another: the format the
/// Kernels read, and the stored geometry.
pub(super) type Class = (PackedWeightFormat, u64, u64);

#[derive(Clone, Copy, Debug)]
enum Unpack {
    /// Blocks of `block_bytes` (an `f16` `d` then the rest): the rest as quant
    /// bytes, the `d` as an f32.
    Split { block_bytes: u64 },
    /// `IQ1_M` blocks of 56 bytes as they are, their `d` assembled apart.
    Iq1M,
}

/// How a matrix of a class sits in the file and on the Device.
#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    unpack: Unpack,
    /// Blocks in the file, and the bytes they take.
    blocks: u64,
    raw_bytes: u64,
    /// Quant bytes (rounded up to 16) and scales a slot holds.
    quants: u64,
    scales: u64,
}

impl Layout {
    fn device_bytes(&self) -> u64 {
        self.quants + 4 * self.scales
    }
}

/// The class of `table`'s matrices and their layout, when the arena holds
/// that format (the IQ1/IQ2/IQ3 formats, `Q2_0`, `Q4_0` and `IQ4_NL`).
pub(super) fn classify(table: &ExpertTable) -> Option<(Class, Layout)> {
    let format = table.format();
    let (kernel_format, unpack) = match format {
        PackedWeightFormat::Iq1M => (PackedWeightFormat::Iq1M, Unpack::Iq1M),
        other
            if iq_format(other).is_some()
                || matches!(
                    other,
                    PackedWeightFormat::Iq4Nl | PackedWeightFormat::Q4_0 | PackedWeightFormat::Q2_0
                ) =>
        {
            (
                other,
                Unpack::Split {
                    block_bytes: other.block_bytes(),
                },
            )
        }
        _ => return None,
    };
    let (rows, cols) = (table.rows_per_expert(), table.stored_cols());
    let blocks = rows * cols / format.block_elements();
    let raw_bytes = blocks * format.block_bytes();
    if raw_bytes != table.expert_bytes() {
        return None;
    }
    let (quants, scales) = match unpack {
        Unpack::Split { block_bytes } => (blocks * (block_bytes - 2), blocks),
        Unpack::Iq1M => (blocks * format.block_bytes(), blocks),
    };
    Some((
        (kernel_format, rows, cols),
        Layout {
            unpack,
            blocks,
            raw_bytes,
            quants: quants.next_multiple_of(16),
            scales,
        },
    ))
}

/// What the plan needs of a class: its layout and how many matrices of it the
/// model has.
#[derive(Clone, Copy, Debug)]
pub(super) struct ClassSpec {
    pub class: Class,
    pub layout: Layout,
    pub matrices: u64,
}

struct ArenaClass {
    layout: Layout,
    /// Offsets of the class's region in the quants (bytes) and scales
    /// (floats) arenas.
    quants_base: usize,
    scales_base: usize,
    free: Vec<usize>,
}

struct Entry {
    class: Class,
    slot: usize,
    last_use: u64,
}

pub(super) struct ExpertArena {
    quants: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    /// The ring of raw buffers on the Device and its page-locked twins.
    raw: CudaSlice<u8>,
    raw_slot: usize,
    staging: Vec<PinnedHostSlice<u8>>,
    copied: Vec<Option<CudaEvent>>,
    next: usize,
    classes: HashMap<Class, ArenaClass>,
    entries: HashMap<(TensorResourceId, u64), Entry>,
    pub bytes: u64,
}

/// What a lookup found.
pub(super) enum Lookup {
    Hit,
    Missed {
        /// Seconds of the whole miss on the host, of which `waited` for an
        /// earlier copy to release its staging buffer and `file` reading the
        /// artifact's bytes into it (and queueing their copy).
        read: f64,
        waited: f64,
        file: f64,
        bytes_read: u64,
        evicted: bool,
    },
}

impl ExpertArena {
    /// An arena of at most `budget` bytes for `plan`'s classes, each given a
    /// share of it in proportion to the bytes the model has of it. Halves the
    /// budget while the Device cannot hold it, down to 256 MiB.
    pub(super) fn new(
        kernels: &CudaKernels,
        plan: &[ClassSpec],
        mut budget: u64,
    ) -> Result<Self, CudaError> {
        let total: u64 = plan
            .iter()
            .map(|spec| spec.matrices * spec.layout.device_bytes())
            .sum();
        if total == 0 {
            return Err(CudaError::new(
                CudaErrorCode::ShapeUnsupported,
                "no expert class to give an arena",
            ));
        }
        loop {
            let share = (budget as f64 / total as f64).min(1.0);
            let mut classes = HashMap::new();
            let (mut quants_len, mut scales_len) = (0usize, 0usize);
            for spec in plan {
                let slots = ((spec.matrices as f64 * share) as u64)
                    .max(MIN_SLOTS)
                    .min(spec.matrices.max(MIN_SLOTS)) as usize;
                classes.insert(
                    spec.class,
                    ArenaClass {
                        layout: spec.layout,
                        quants_base: quants_len,
                        scales_base: scales_len,
                        free: (0..slots).rev().collect(),
                    },
                );
                quants_len += slots * spec.layout.quants as usize;
                scales_len += slots * spec.layout.scales as usize;
            }
            let raw_slot = plan
                .iter()
                .map(|spec| spec.layout.raw_bytes)
                .max()
                .unwrap_or(0)
                .next_multiple_of(256) as usize;
            // SAFETY: every slot is written by an unpacking Kernel before a
            // Kernel reads it.
            let attempt = unsafe {
                (
                    kernels.stream.alloc::<i8>(quants_len),
                    kernels.stream.alloc::<f32>(scales_len),
                    kernels.stream.alloc::<u8>(raw_slot * RING),
                )
            };
            match attempt {
                (Ok(quants), Ok(scales), Ok(raw)) => {
                    let context = kernels.stream.context();
                    let staging = (0..RING)
                        // SAFETY: page-locked memory the copies read; it is
                        // written (by `as_mut_slice`) only after the copy
                        // that read it last has completed.
                        .map(|_| unsafe { context.alloc_pinned::<u8>(raw_slot) })
                        .collect::<Result<Vec<_>, _>>()?;
                    let bytes = (quants_len + 4 * scales_len + raw_slot * RING) as u64;
                    return Ok(Self {
                        quants,
                        scales,
                        raw,
                        raw_slot,
                        staging,
                        copied: (0..RING).map(|_| None).collect(),
                        next: 0,
                        classes,
                        entries: HashMap::new(),
                        bytes,
                    });
                }
                (quants, scales, raw) => {
                    drop((quants, scales, raw));
                    if budget <= 256 << 20 {
                        return Err(CudaError::new(
                            CudaErrorCode::OutOfDeviceMemory,
                            "the Device cannot hold even a small arena of experts",
                        ));
                    }
                    budget /= 2;
                }
            }
        }
    }

    pub(super) fn knows(&self, class: &Class) -> bool {
        self.classes.contains_key(class)
    }

    pub(super) fn resident(&self) -> u64 {
        self.entries.len() as u64
    }

    pub(super) fn forget_table(&mut self, table: &TensorResourceId) {
        let gone: Vec<_> = self
            .entries
            .keys()
            .filter(|(id, _)| id == table)
            .cloned()
            .collect();
        for key in gone {
            if let Some(entry) = self.entries.remove(&key)
                && let Some(class) = self.classes.get_mut(&entry.class)
            {
                class.free.push(entry.slot);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// Makes (`id`, `expert`)'s matrix resident, reading it from `table` on a
    /// miss into the slot of the least recently used matrix of its class when
    /// the class has no free one (never one used at or after `protect_from`).
    pub(super) fn ensure(
        &mut self,
        kernels: &CudaKernels,
        id: &TensorResourceId,
        table: &ExpertTable,
        class: Class,
        expert: u64,
        now: u64,
        protect_from: u64,
    ) -> Result<Lookup, CudaError> {
        let key = (id.clone(), expert);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_use = now;
            return Ok(Lookup::Hit);
        }
        let region = self
            .classes
            .get_mut(&class)
            .ok_or_else(|| CudaError::new(CudaErrorCode::ShapeUnsupported, "an unplanned class"))?;
        let mut evicted = false;
        let slot = match region.free.pop() {
            Some(slot) => slot,
            None => {
                let victim = self
                    .entries
                    .iter()
                    .filter(|(_, entry)| entry.class == class && entry.last_use < protect_from)
                    .min_by_key(|(_, entry)| entry.last_use)
                    .map(|(key, entry)| (key.clone(), entry.slot));
                let Some((victim, slot)) = victim else {
                    return Err(CudaError::new(
                        CudaErrorCode::OutOfDeviceMemory,
                        "every slot of the class belongs to the expert being run",
                    ));
                };
                self.entries.remove(&victim);
                evicted = true;
                slot
            }
        };
        let layout = region.layout;
        let (quants_at, scales_at) = (
            region.quants_base + slot * layout.quants as usize,
            region.scales_base + slot * layout.scales as usize,
        );
        let started = std::time::Instant::now();
        let ring = self.next;
        self.next = (self.next + 1) % RING;
        let mut waited = 0.0;
        if let Some(event) = self.copied[ring].take() {
            let waiting = std::time::Instant::now();
            event.synchronize()?;
            waited = waiting.elapsed().as_secs_f64();
        }
        let raw_bytes = layout.raw_bytes as usize;
        let file_started = std::time::Instant::now();
        {
            let host = self.staging[ring].as_mut_slice()?;
            table
                .read_expert_into(expert, &mut host[..raw_bytes])
                .map_err(|reason| CudaError::new(CudaErrorCode::ShapeUnsupported, reason))?;
            let mut destination = self
                .raw
                .slice_mut(ring * self.raw_slot..ring * self.raw_slot + raw_bytes);
            kernels
                .stream
                .memcpy_htod(&host[..raw_bytes], &mut destination)?;
        }
        self.copied[ring] = Some(kernels.stream.record_event(None)?);
        let file = file_started.elapsed().as_secs_f64();
        let read = started.elapsed().as_secs_f64();

        let raw_view = self
            .raw
            .slice(ring * self.raw_slot..ring * self.raw_slot + raw_bytes);
        let mut quants = self
            .quants
            .slice_mut(quants_at..quants_at + layout.quants as usize);
        let mut scales = self
            .scales
            .slice_mut(scales_at..scales_at + layout.scales as usize);
        match layout.unpack {
            Unpack::Split { block_bytes } => {
                let elements = layout.blocks * (block_bytes - 2) + layout.blocks;
                let func = kernels.function("expert_split_blocks_kernel")?;
                let mut args = kernels.stream.launch_builder(&func);
                args.arg(&raw_view)
                    .arg(&mut quants)
                    .arg(&mut scales)
                    .arg(&layout.blocks)
                    .arg(&block_bytes);
                unsafe { args.launch(launch(elements)?) }?;
            }
            Unpack::Iq1M => {
                let elements = layout.blocks * 56 + layout.blocks;
                let func = kernels.function("expert_iq1m_kernel")?;
                let mut args = kernels.stream.launch_builder(&func);
                args.arg(&raw_view)
                    .arg(&mut quants)
                    .arg(&mut scales)
                    .arg(&layout.blocks);
                unsafe { args.launch(launch(elements)?) }?;
            }
        }
        self.entries.insert(
            key,
            Entry {
                class,
                slot,
                last_use: now,
            },
        );
        Ok(Lookup::Missed {
            read,
            waited,
            file,
            bytes_read: layout.raw_bytes,
            evicted,
        })
    }

    /// `x` (`m` rows of `k`, already int8-quantized in `scratch`) times the
    /// matrix of (`id`, `expert`): `[m, n]`. The slot must be resident.
    fn matmul(
        &self,
        kernels: &CudaKernels,
        scratch: &Int8Scratch,
        x: &CudaDeviceBuffer,
        id: &TensorResourceId,
        expert: u64,
        [m, k, n]: [u64; 3],
    ) -> Result<CudaDeviceBuffer, CudaError> {
        let entry = self
            .entries
            .get(&(id.clone(), expert))
            .ok_or_else(|| CudaError::new(CudaErrorCode::ShapeUnsupported, "slot not resident"))?;
        let region = &self.classes[&entry.class];
        let layout = region.layout;
        let quants_at = region.quants_base + entry.slot * layout.quants as usize;
        let scales_at = region.scales_base + entry.slot * layout.scales as usize;
        let quants = self
            .quants
            .slice(quants_at..quants_at + layout.quants as usize);
        let scales = self
            .scales
            .slice(scales_at..scales_at + layout.scales as usize);
        let mut out = kernels.alloc_output((m * n) as usize)?;
        let skipped_rows = kernels.padding_rows(m);
        let format = entry.class.0;
        let addend_mode = 0i32;
        if format == PackedWeightFormat::Iq1M {
            let func = kernels.function("iq1m_matmul_rows_int8_kernel")?;
            let mut args = kernels.stream.launch_builder(&func);
            args.arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&quants)
                .arg(&scales)
                .arg(&mut out)
                .arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(&x.slice)
                .arg(&addend_mode)
                .arg(&skipped_rows);
            let config = LaunchConfig {
                grid_dim: (
                    n.div_ceil(u64::from(super::Q8_MATMUL_WARPS) * super::IQ_MATMUL_COLS) as u32,
                    m.div_ceil(super::Q8_MATMUL_ROWS) as u32,
                    1,
                ),
                block_dim: (32, super::Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        } else if format == PackedWeightFormat::Q2_0 {
            let func = kernels.function("q2_0_matmul_rows_int8_kernel")?;
            let mut args = kernels.stream.launch_builder(&func);
            args.arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&quants)
                .arg(&scales)
                .arg(&mut out)
                .arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(&x.slice)
                .arg(&addend_mode)
                .arg(&skipped_rows);
            let config = LaunchConfig {
                grid_dim: (
                    n.div_ceil(u64::from(super::Q8_MATMUL_WARPS)) as u32,
                    m.div_ceil(super::Q8_MATMUL_ROWS) as u32,
                    1,
                ),
                block_dim: (32, super::Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        } else if let Some(code) = iq_format(format) {
            let func = kernels.function("iq_matmul_rows_int8_kernel")?;
            let mut args = kernels.stream.launch_builder(&func);
            args.arg(&code)
                .arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&quants)
                .arg(&scales)
                .arg(&mut out)
                .arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(&x.slice)
                .arg(&addend_mode)
                .arg(&skipped_rows);
            let config = LaunchConfig {
                grid_dim: (
                    n.div_ceil(u64::from(super::Q8_MATMUL_WARPS) * super::IQ_MATMUL_COLS) as u32,
                    m.div_ceil(super::Q8_MATMUL_ROWS) as u32,
                    1,
                ),
                block_dim: (32, super::Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        } else {
            // `Q4_0` and `IQ4_NL`: no sub-block scales.
            let code = iq4_format(format);
            let func = kernels.function("iq4_matmul_rows_int8_kernel")?;
            let mut args = kernels.stream.launch_builder(&func);
            args.arg(&code)
                .arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&quants)
                .arg(&quants)
                .arg(&scales)
                .arg(&mut out)
                .arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(&x.slice)
                .arg(&addend_mode)
                .arg(&skipped_rows);
            let config = LaunchConfig {
                grid_dim: (
                    n.div_ceil(u64::from(super::Q8_MATMUL_WARPS)) as u32,
                    m.div_ceil(super::Q8_MATMUL_ROWS) as u32,
                    1,
                ),
                block_dim: (32, super::Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        }
        Ok(CudaDeviceBuffer {
            slice: out,
            shape: vec![m, n],
            bf16: None,
            q8: None,
            tq: None,
        })
    }
}

fn launch(elements: u64) -> Result<LaunchConfig, CudaError> {
    let blocks = u32::try_from(elements.div_ceil(UNPACK_THREADS)).map_err(|_| {
        CudaError::new(
            CudaErrorCode::ShapeUnsupported,
            "an expert too large to unpack",
        )
    })?;
    Ok(LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (UNPACK_THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    })
}

impl CudaKernels {
    /// One expert on `m` rows of `x`: the gate and up projections of its
    /// resident matrices, `silu(gate) * up`, then the down projection. `None`
    /// when the activations cannot be quantized to int8 (switched off, or
    /// more rows or columns than the scratch holds).
    pub(super) fn arena_expert(
        &self,
        arena: &ExpertArena,
        x: &CudaDeviceBuffer,
        [gate_id, up_id, down_id]: [&TensorResourceId; 3],
        expert: u64,
        [m, hidden, inter]: [u64; 3],
    ) -> Result<Option<CudaDeviceBuffer>, CudaError> {
        let activated = {
            let Some(guard) = self.quantize_activations(x, m, hidden)? else {
                return Ok(None);
            };
            let scratch = guard.as_ref().expect("quantized above");
            let gate = arena.matmul(self, scratch, x, gate_id, expert, [m, hidden, inter])?;
            let up = arena.matmul(self, scratch, x, up_id, expert, [m, hidden, inter])?;
            self.silu_mul(&gate, &up)?
        };
        let Some(guard) = self.quantize_activations(&activated, m, inter)? else {
            return Ok(None);
        };
        let scratch = guard.as_ref().expect("quantized above");
        Ok(Some(arena.matmul(
            self,
            scratch,
            &activated,
            down_id,
            expert,
            [m, inter, hidden],
        )?))
    }
}
