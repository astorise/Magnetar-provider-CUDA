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

use std::collections::{BTreeMap, HashMap};

use std::sync::Arc;

use cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, CudaView, DeviceRepr, LaunchConfig, PinnedHostSlice,
    PushKernelArg,
};
use magnetar_core::TensorResourceId;
use magnetar_provider_api::ExpertTable;
use magnetar_provider_api::packed_weight::PackedWeightFormat;

mod slots;

use self::slots::SlotTables;
pub(super) use self::slots::{CapturedLayer, CapturedStep, RoutedLayer, StepLayer};
use super::expert_trace;
use super::host_tier::{HostTier, safe_limit};
use super::prefill_options::host_tier_bytes;
use super::reader_pool::{ReaderPool, Task};
use super::{CudaDeviceBuffer, CudaKernels, Int8Scratch, iq_format, iq4_format};
use crate::error::{CudaError, CudaErrorCode};
use crate::pinned_host::{Pinned, PinnedAccount, RING_CLASS, page_rounded};

/// Misses read, copied and unpacked together: a wave (and the fewest buffers of the ring a miss
/// goes through, host staging and Device).
pub(super) const WAVE: usize = 16;
/// A read of an expert's matrix (about 480 KiB) from the page cache takes 50 to 200 us; one that
/// takes this long was waiting for the storage.
const SLOW_READ_SECONDS: f64 = 0.001;
/// Readers a decode step's misses use when the files are in the page cache: the copy into the
/// page-locked buffers is bound by the memory (12.7 GB/s at two or three threads on the GPU
/// runner, 4 GB/s at eight).
const WARM_READERS: usize = 3;
/// Readers when the last decode waves found a quarter of their reads on the storage: it wants
/// several requests in flight.
const COLD_READERS: usize = 8;
/// Decode waves that read with [`COLD_READERS`] after a wave of slow reads, before the page cache
/// is tried again.
const COLD_WAVES: u32 = 16;

/// How many threads read the misses of a decode step (the Device's `expert_readers` fixes it,
/// `MAGNETAR_CUDA_EXPERT_READERS` being its override; `0` is a thread for each miss of a wave, as
/// before the pool).
struct ReaderPlan {
    fixed: Option<usize>,
    cold_waves_left: u32,
}

impl ReaderPlan {
    fn new(fixed: Option<usize>) -> Self {
        Self {
            fixed,
            cold_waves_left: 0,
        }
    }

    fn readers(&self) -> usize {
        match self.fixed {
            Some(0) => WAVE,
            Some(readers) => readers,
            None if self.cold_waves_left > 0 => COLD_READERS,
            None => WARM_READERS,
        }
    }

    /// What a decode wave found: a quarter of its reads or more on the storage keeps the cold
    /// readers for the next waves.
    fn note(&mut self, reads: u64, slow: u64) {
        if reads > 0 && slow * 4 >= reads {
            self.cold_waves_left = COLD_WAVES;
        } else {
            self.cold_waves_left = self.cold_waves_left.saturating_sub(1);
        }
    }
}
/// Threads of the unpacking Kernels.
const UNPACK_THREADS: u64 = 256;
/// The fewest slots a geometry gets, so one expert's matrices always fit.
const MIN_SLOTS: u64 = 8;
/// The most experts one token's grouped launch takes.
pub(super) const GROUPED_MAX: usize = 16;

/// The fewest rows of one expert that run on the Tensor Cores: a tile is 16 rows.
const EXPERT_TENSOR_CORE_MIN_ROWS: u64 = 16;
/// The variable that overrides the Device's `expert_tensor_cores` value
/// ([`crate::tuning`]), which turns the experts' int8 Tensor Core matmuls off (`0`) or fixes
/// their tile (`1x1`, `1x2`, `2x2`: row tiles of 16 and column tiles of 8 a warp); with no
/// value, the tile is chosen by the size of the launch.
pub const EXPERT_TENSOR_CORES_ENV: &str = "MAGNETAR_CUDA_EXPERT_TENSOR_CORES";
/// Warps a launch should have for each multiprocessor before a larger tile (more of the
/// weight's decoding shared, fewer warps) is chosen over a smaller one.
const EXPERT_TILE_WARPS_PER_SM: u64 = 8;

/// A warp's tile of an expert's Tensor Core matmul: `row_tiles` of 16 rows by `col_tiles` of 8
/// columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExpertTile {
    pub row_tiles: u64,
    pub col_tiles: u64,
}

impl ExpertTile {
    pub(super) const ALL: [Self; 3] = [
        Self {
            row_tiles: 2,
            col_tiles: 2,
        },
        Self {
            row_tiles: 1,
            col_tiles: 2,
        },
        Self {
            row_tiles: 1,
            col_tiles: 1,
        },
    ];

    fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|tile| tile.name() == text)
    }

    fn name(self) -> &'static str {
        match (self.row_tiles, self.col_tiles) {
            (2, 2) => "2x2",
            (1, 2) => "1x2",
            _ => "1x1",
        }
    }

    /// Warps of a launch of `[m, n]` outputs.
    fn warps(self, m: u64, n: u64) -> u64 {
        m.div_ceil(16 * self.row_tiles) * n.div_ceil(8 * self.col_tiles)
    }
}

/// What the Device's `expert_tensor_cores` value says ([`EXPERT_TENSOR_CORES_ENV`] overrides it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExpertTileChoice {
    Off,
    Auto,
    Fixed(ExpertTile),
}

impl ExpertTileChoice {
    /// The choice a tuning mode names: `0` is off, a tile's name fixes it, and no value or any
    /// other text leaves it to the size of the launch.
    pub(super) fn for_mode(mode: Option<&str>) -> Self {
        match mode {
            Some("0") => Self::Off,
            Some(text) => ExpertTile::parse(text).map_or(Self::Auto, Self::Fixed),
            None => Self::Auto,
        }
    }

    /// The choice as a byte, for the atomic that holds it on the Device's kernels.
    pub(super) fn code(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Off => 1,
            Self::Fixed(tile) => {
                2 + ExpertTile::ALL
                    .iter()
                    .position(|known| *known == tile)
                    .unwrap_or(0) as u8
            }
        }
    }

    /// The choice of a [`Self::code`]; any other byte leaves it to the launch's size.
    pub(super) fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Off,
            2.. => ExpertTile::ALL
                .get(usize::from(code) - 2)
                .map_or(Self::Auto, |tile| Self::Fixed(*tile)),
            _ => Self::Auto,
        }
    }
}

/// What the grouped expert Kernels read about the experts of a call: where the
/// slots of their matrices sit (six numbers an expert) and their routing
/// weights, passed as a Kernel argument. Uploading them took an allocation, a
/// copy from pageable memory and a free a layer, 48 times a decode step, with
/// the Device idle while the host did it.
#[repr(C)]
#[derive(Clone, Copy)]
struct ExpertRefs {
    offsets: [u64; 6 * GROUPED_MAX],
    weights: [f32; GROUPED_MAX],
}

// SAFETY: plain numbers, laid out as the Kernels' `ExpertRefs`.
unsafe impl DeviceRepr for ExpertRefs {}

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
/// `Q4Zp` is left out on purpose: its 20-byte block carries a zero point and
/// a reserved byte before its quants, so the `Split` unpack (which copies
/// every byte after the `f16` `d`) would not give the layout its Kernels read
/// (`upload_iq4_weight`'s runs of 16 quants and one zero point). A `Q4Zp`
/// table is therefore not planned and its matrices go through the cache.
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

/// Whether `arena_experts_decode` runs experts of these classes together:
/// gate and up of one IQ1/IQ2/IQ3 format, down `Q2_0`.
pub(super) fn groupable([gate, up, down]: [Class; 3]) -> bool {
    gate == up
        && down.0 == PackedWeightFormat::Q2_0
        && (gate.0 == PackedWeightFormat::Iq1M || iq_format(gate.0).is_some())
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
    /// The slots of the class.
    slots: usize,
    /// Offsets of the class's region in the quants (bytes) and scales
    /// (floats) arenas.
    quants_base: usize,
    scales_base: usize,
    free: Vec<usize>,
    /// The class's resident matrices by recency, least recent first: `(last use, sequence)`
    /// to the matrix. Finding the victim for a miss scanned every entry of the arena
    /// (10,000 of them), 5 s of 12 in Strata's protocol (run 46881672271).
    recency: BTreeMap<(u64, u64), (TensorResourceId, u64)>,
}

struct Entry {
    class: Class,
    slot: usize,
    last_use: u64,
    /// Breaks ties between matrices used at the same `last_use`, oldest first.
    sequence: u64,
}

/// The address of a page-locked staging buffer, handed to the reader that fills it.
struct HostBuffer(*mut u8);

// SAFETY: a buffer goes to one reader only, which is done with it before the caller reads it.
unsafe impl Send for HostBuffer {}

impl HostBuffer {
    /// The buffer's first `len` bytes.
    ///
    /// # Safety
    /// The buffer holds at least `len` bytes, and nothing else touches them while the slice lives.
    unsafe fn bytes<'a>(&self, len: usize) -> &'a mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.0, len) }
    }
}

pub(super) struct ExpertArena {
    quants: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    /// The ring of raw buffers on the Device and its page-locked twins.
    raw: CudaSlice<u8>,
    raw_slot: usize,
    /// Raw buffers in the ring (host staging and Device): the host reads this many misses ahead of the
    /// Device before it waits for a copy, at least a wave.
    ring: usize,
    staging: Vec<PinnedHostSlice<u8>>,
    /// The ring's page-locked bytes in the Provider's budget, given back with it.
    _ring_pinned: Pinned,
    /// The Device's account in that budget: the host tier's tables are reserved in it.
    pinned: PinnedAccount,
    /// The copies' own stream: they run beside the experts' Kernels instead of
    /// behind them (a miss waited 5 s of a 29 s prompt for copies queued
    /// after the Kernels of the group before it, run 46850353188).
    copy_stream: Arc<CudaStream>,
    /// Per ring slot: its last copy finished (the staging buffer is free),
    /// and the Kernel that unpacked it has been launched (the raw buffer on
    /// the Device is free for the next copy, once that Kernel has run).
    copied: Vec<Option<CudaEvent>>,
    unpacked: Vec<Option<CudaEvent>>,
    /// Events a miss load of a captured layer replaced, kept alive instead of destroyed: while
    /// the layer's stream wait is pending, `cuEventDestroy` (like a synchronization on an event
    /// of an earlier load) does not return (runs 49100081366 and 49102566026), so they are
    /// destroyed by [`Self::reap_events`] once the layer's wait is over.
    retired: Vec<CudaEvent>,
    /// Whether the events a load replaces are retired (true only while [`Self::serve_misses`]
    /// runs for a captured layer) or dropped as usual (every other load, background ones included).
    retire_events: bool,
    next: usize,
    /// After a [`Load::Background`] load: an event the Kernels' stream has yet to wait for
    /// (`ExpertCache::order_after_preload`) before any Kernel reads what it loaded.
    pending_ready: Option<CudaEvent>,
    /// The readers a decode step's misses use, and the decode waves left that read with the
    /// storage's own parallelism because the last ones found slow reads (see `decode_readers`).
    readers: ReaderPlan,
    classes: HashMap<Class, ArenaClass>,
    entries: HashMap<(TensorResourceId, u64), Entry>,
    /// The Device's tables of the slots of the matrices a routed layer reads (see [`slots`]),
    /// built the first time a layer asks and kept in step with `entries` from then on.
    slot_tables: SlotTables,
    /// The sequence of the next entry's recency (see [`Entry::sequence`]).
    next_sequence: u64,
    /// The page-locked host memory that keeps the first matrices read (see
    /// [`super::host_tier`]); it outlives the arena through [`Self::take_tier`].
    tier: HostTier,
    /// The tier's size in bytes when the cache fixes it (`ExpertCache::with_host_tier`), over
    /// the option's.
    pub tier_limit: Option<u64>,
    /// The tier asked for by the Device's tuning value when the arena was made
    /// (`expert_host_tier_mib`, [`crate::tuning`]), in MiB; [`super::set_host_tier_mib`] is over it.
    tuned_tier_mib: u64,
    pub bytes: u64,
}

/// Where a miss's bytes come from.
#[derive(Clone, Copy, Debug)]
pub(super) enum Source {
    /// Read from the files into the ring's staging buffer.
    Staging,
    /// Held by the host tier (its table is there, filled by this call or an earlier one): only
    /// the copy to the Device is left.
    Tier,
}

/// One matrix an expert needs: its table, class and expert.
pub(super) struct Job<'a> {
    pub id: &'a TensorResourceId,
    pub table: &'a ExpertTable,
    pub class: Class,
    pub expert: u64,
}

/// Where a load's matrices are unpacked, and so what the Kernels' stream waits for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Load {
    /// For experts about to be launched: each matrix's copy runs on the copy stream and its
    /// unpacking Kernel on the Kernels' stream, behind what was queued there, which waits for the
    /// copy before it.
    Compute,
    /// Ahead of the Kernels, while the host waits for the router: the copy and the unpacking
    /// Kernel both run on the copy stream, so the matrices arrive while the Kernels' stream
    /// runs the nodes queued before them (its unpacking Kernels would have waited behind those
    /// and held the ring's buffers until they ran). The caller makes the Kernels' stream wait for
    /// [`ExpertArena::ready`] before any Kernel reads the matrices.
    Background,
}

/// What a group of lookups found and what the host spent on the misses:
/// `read` seconds in all, of which `waited` for earlier copies to release
/// their staging buffers and `file` reading the artifact's bytes into them
/// (in parallel: the wall time of the slowest read of each wave).
#[derive(Default)]
pub(super) struct GroupLookup {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_read: u64,
    pub read: f64,
    pub waited: f64,
    pub file: f64,
    /// The files' reads of the group, and those of them that took [`SLOW_READ_SECONDS`] or
    /// more (the storage's, not the page cache's).
    pub reads: u64,
    pub slow_reads: u64,
    /// Misses the host tier served from an earlier call's fill (no read of the files), and the
    /// matrices a fill of this call read into the tier.
    pub tier_hits: u64,
    pub tier_admitted: u64,
}

impl ExpertArena {
    /// An arena of at most `budget` bytes for `plan`'s classes, each given a
    /// share of it in proportion to the bytes the model has of it. Halves the
    /// budget while the Device cannot hold it, down to 256 MiB.
    pub(super) fn new(
        kernels: &CudaKernels,
        plan: &[ClassSpec],
        mut budget: u64,
        ring: usize,
    ) -> Result<Self, CudaError> {
        let ring = ring.max(WAVE);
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
                        slots,
                        quants_base: quants_len,
                        scales_base: scales_len,
                        free: (0..slots).rev().collect(),
                        recency: BTreeMap::new(),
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
                    kernels.stream.alloc::<u8>(raw_slot * ring),
                )
            };
            match attempt {
                (Ok(quants), Ok(scales), Ok(raw)) => {
                    // The ring is reserved before it is page-locked: a ring the Runtime's quota
                    // has no room for leaves the arena unallocated, as a failed page-lock does
                    // (`govern-provider-tuning-and-host-memory`, P2; the tier gives way first).
                    // Each of the ring's buffers is an allocation of its own, of whole pages.
                    let pinned = kernels.pinned_account();
                    let ring_pinned = pinned
                        .reserve(RING_CLASS, page_rounded(raw_slot as u64) * ring as u64)
                        .map_err(|refused| {
                            CudaError::new(CudaErrorCode::HostMemoryQuota, refused.to_string())
                        })?;
                    let context = kernels.stream.context();
                    let staging = (0..ring)
                        // SAFETY: page-locked memory the copies read; it is
                        // written (by `as_mut_slice`) only after the copy
                        // that read it last has completed.
                        .map(|_| unsafe { context.alloc_pinned::<u8>(raw_slot) })
                        .collect::<Result<Vec<_>, _>>()?;
                    let bytes = (quants_len + 4 * scales_len + raw_slot * ring) as u64;
                    expert_trace::arena(
                        classes.iter().map(|(class, region)| (*class, region.slots)),
                    );
                    return Ok(Self {
                        quants,
                        scales,
                        raw,
                        raw_slot,
                        ring,
                        staging,
                        _ring_pinned: ring_pinned,
                        pinned,
                        copy_stream: Arc::clone(&kernels.copy_stream),
                        copied: (0..ring).map(|_| None).collect(),
                        unpacked: (0..ring).map(|_| None).collect(),
                        retired: Vec::new(),
                        retire_events: false,
                        next: 0,
                        pending_ready: None,
                        readers: ReaderPlan::new(
                            kernels
                                .tuned()
                                .expert_readers()
                                .map(|readers| usize::try_from(readers).unwrap_or(usize::MAX)),
                        ),
                        classes,
                        entries: HashMap::new(),
                        slot_tables: HashMap::new(),
                        next_sequence: 0,
                        tier: HostTier::default(),
                        tier_limit: None,
                        tuned_tier_mib: kernels.tuned().expert_host_tier_mib(),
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

    /// How many experts (at most `most`) may be resident together: an expert
    /// takes as many slots of a class as it has matrices in it (gate and up
    /// share a class, and with square experts of one format all three do), and
    /// a group's matrices are all protected from eviction until its experts
    /// have run.
    pub(super) fn experts_per_group(&self, most: usize, classes: [Class; 3]) -> usize {
        classes
            .iter()
            .map(|class| {
                let matrices = classes.iter().filter(|other| *other == class).count();
                self.classes.get(class).map_or(0, |region| region.slots) / matrices
            })
            .min()
            .unwrap_or(1)
            .clamp(1, most)
    }

    /// Where (`id`, `expert`)'s matrix sits in the arena (its quants' byte
    /// offset and its scales' float offset) and of which class, if resident.
    fn slot_of(&self, id: &TensorResourceId, expert: u64) -> Option<(Class, u64, u64)> {
        let entry = self.entries.get(&(id.clone(), expert))?;
        let region = self.classes.get(&entry.class)?;
        Some((
            entry.class,
            (region.quants_base + entry.slot * region.layout.quants as usize) as u64,
            (region.scales_base + entry.slot * region.layout.scales as usize) as u64,
        ))
    }

    pub(super) fn knows(&self, class: &Class) -> bool {
        self.classes.contains_key(class)
    }

    /// Whether (`id`, `expert`)'s matrix is resident.
    pub(super) fn holds(&self, id: &TensorResourceId, expert: u64) -> bool {
        self.entries.contains_key(&(id.clone(), expert))
    }

    /// The bytes the host tier may hold now: what the cache or the option asks for, cut to a
    /// share of the memory (zero: switched off, nothing is served from it).
    fn tier_bytes(&self) -> u64 {
        match self
            .tier_limit
            .unwrap_or_else(|| host_tier_bytes(self.tuned_tier_mib))
        {
            0 => 0,
            requested => safe_limit(requested, self.pinned.devices()),
        }
    }

    /// Whether the host tier (when it is switched on) holds (`id`, `expert`)'s matrix: its bytes
    /// need no hint to the files.
    pub(super) fn tier_holds(&self, id: &TensorResourceId, expert: u64) -> bool {
        self.tier.holds(id, expert, self.tier_bytes())
    }

    /// The tier, to keep it when the arena is given back to the Device.
    pub(super) fn take_tier(&mut self) -> HostTier {
        std::mem::take(&mut self.tier)
    }

    /// Hands a tier kept from an earlier arena to this one.
    pub(super) fn set_tier(&mut self, tier: HostTier) {
        self.tier = tier;
    }

    /// Matrices the tier holds, the bytes they take, and the page-locked bytes allocated.
    pub(super) fn tier_resident(&self) -> (u64, u64, u64) {
        let (matrices, bytes) = self.tier.resident();
        (matrices, bytes, self.tier.allocated())
    }

    /// Destroys the events the miss loads of a captured layer retired: called when no such layer
    /// is waiting on the Kernels' stream.
    pub(super) fn reap_events(&mut self) {
        self.retired.clear();
    }

    /// Waits for the copies queued on the arena's own stream, before the arena is dropped (its
    /// raw buffers are freed on the Kernels' stream).
    pub(super) fn settle(&self) {
        let _ = self.copy_stream.synchronize();
    }

    pub(super) fn resident(&self) -> u64 {
        self.entries.len() as u64
    }

    pub(super) fn forget_table(&mut self, table: &TensorResourceId) {
        self.tier.forget_table(table);
        self.slot_tables.remove(table);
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
                class.recency.remove(&(entry.last_use, entry.sequence));
                class.free.push(entry.slot);
            }
        }
    }

    /// Makes every matrix of `jobs` resident, reading the missing ones from
    /// their tables into the slot of the least recently used matrix of their
    /// class when the class has no free one (never one used at or after
    /// `protect_from`). The reads of a wave of up to [`WAVE`] misses go in
    /// parallel, one thread each, into page-locked buffers: a file read is
    /// bound by what the artifact's storage gives a single reader, and the
    /// mapping's page faults overlap.
    pub(super) fn ensure_all(
        &mut self,
        kernels: &CudaKernels,
        jobs: &[Job<'_>],
        now: u64,
        protect_from: u64,
        decode: bool,
        load: Load,
    ) -> Result<GroupLookup, CudaError> {
        struct Pending {
            job: usize,
            key: (TensorResourceId, u64),
            class: Class,
            slot: usize,
            source: Source,
        }
        let started = std::time::Instant::now();
        let tier_limit = self.tier_bytes();
        let mut found = GroupLookup::default();
        let mut pending: Vec<Pending> = Vec::new();
        // What each lookup found, for the trace (empty when none is written).
        let traced = expert_trace::enabled();
        let mut outcomes: Vec<bool> = Vec::new();
        // The tables a prompt's lookup reads whole into the tier (only a prompt fills one).
        let filled = if tier_limit > 0 && !decode {
            self.fill_tier(kernels, jobs, tier_limit, &mut found)?
        } else {
            Vec::new()
        };
        for (index, job) in jobs.iter().enumerate() {
            let key = (job.id.clone(), job.expert);
            if let Some(entry) = self.entries.get_mut(&key) {
                if let Some(region) = self.classes.get_mut(&entry.class) {
                    region.recency.remove(&(entry.last_use, entry.sequence));
                    entry.last_use = now;
                    entry.sequence = self.next_sequence;
                    self.next_sequence += 1;
                    region.recency.insert((entry.last_use, entry.sequence), key);
                }
                found.hits += 1;
                if traced {
                    outcomes.push(true);
                }
                continue;
            }
            if traced {
                outcomes.push(false);
            }
            let region = self.classes.get_mut(&job.class).ok_or_else(|| {
                CudaError::new(CudaErrorCode::ShapeUnsupported, "an unplanned class")
            })?;
            let slot = match region.free.pop() {
                Some(slot) => slot,
                None => {
                    // The least recently used matrix of the class, unless it is one of
                    // the group being run.
                    let victim = region
                        .recency
                        .first_key_value()
                        .filter(|((last_use, _), _)| *last_use < protect_from)
                        .map(|(order, key)| (*order, key.clone()));
                    let Some((order, victim)) = victim else {
                        // What was taken for this group goes back.
                        self.abandon(pending.iter().map(|p| (&p.key, p.class, p.slot)));
                        return Err(CudaError::new(
                            CudaErrorCode::OutOfDeviceMemory,
                            "every slot of the class belongs to the experts being run",
                        ));
                    };
                    region.recency.remove(&order);
                    let slot = self
                        .entries
                        .remove(&victim)
                        .map(|entry| entry.slot)
                        .expect("a recency entry has an entry");
                    self.note_absent(&victim);
                    found.evictions += 1;
                    slot
                }
            };
            found.misses += 1;
            let raw_bytes = self.classes[&job.class].layout.raw_bytes;
            let source = if self.tier.holds(job.id, job.expert, tier_limit) {
                Source::Tier
            } else {
                Source::Staging
            };
            match source {
                // Read into the tier by this call's fill: counted there.
                Source::Tier if filled.contains(job.id) => {}
                Source::Tier => found.tier_hits += 1,
                Source::Staging => found.bytes_read += raw_bytes,
            }
            // Resident from now on for the group's own lookups: never the
            // victim of a later job of it.
            let sequence = self.next_sequence;
            self.next_sequence += 1;
            self.classes
                .get_mut(&job.class)
                .expect("the class was found above")
                .recency
                .insert((now, sequence), key.clone());
            self.entries.insert(
                key.clone(),
                Entry {
                    class: job.class,
                    slot,
                    last_use: now,
                    sequence,
                },
            );
            self.note_resident(&key, job.class, slot);
            pending.push(Pending {
                job: index,
                key,
                class: job.class,
                slot,
                source,
            });
        }
        // A decode step's few misses are read by a few threads that stay; a prompt's waves by as
        // many as a wave has.
        let readers = if decode {
            self.readers.readers()
        } else {
            kernels.prompt_readers()
        };
        for wave in pending.chunks(WAVE) {
            if let Err(error) = self.load_wave(
                kernels,
                jobs,
                wave.iter().map(|p| (p.job, p.class, p.slot, p.source)),
                readers,
                load,
                &mut found,
            ) {
                self.abandon(pending.iter().map(|p| (&p.key, p.class, p.slot)));
                return Err(error);
            }
        }
        if decode {
            self.readers.note(found.reads, found.slow_reads);
        }
        found.read = started.elapsed().as_secs_f64();
        if traced {
            expert_trace::group(
                decode,
                load == Load::Background,
                now,
                jobs.iter().map(|job| (job.id, job.expert, job.class)),
                &outcomes,
            );
        }
        Ok(found)
    }

    /// Reads into the host tier every table of `jobs` that it does not hold yet, whose experts
    /// the arena is missing (a table with all its experts resident has nothing to read), while
    /// the tier is under `limit` bytes: every expert of the table, on the reader pool, into one
    /// page-locked allocation. The tables read, so that their matrices are not counted as hits.
    fn fill_tier(
        &mut self,
        kernels: &CudaKernels,
        jobs: &[Job<'_>],
        limit: u64,
        found: &mut GroupLookup,
    ) -> Result<Vec<TensorResourceId>, CudaError> {
        let mut filled: Vec<TensorResourceId> = Vec::new();
        let mut seen: Vec<&TensorResourceId> = Vec::new();
        for job in jobs {
            if seen.contains(&job.id) {
                continue;
            }
            seen.push(job.id);
            if self.tier.has_table(job.id) {
                continue;
            }
            let missing = jobs.iter().any(|other| {
                other.id == job.id && !self.entries.contains_key(&(other.id.clone(), other.expert))
            });
            if !missing {
                continue;
            }
            let (experts, expert_bytes) = (job.table.experts(), job.table.expert_bytes() as usize);
            let Some(fill) = self.tier.allocate(
                kernels.stream.context(),
                &self.pinned,
                limit,
                experts as usize * expert_bytes,
            ) else {
                continue;
            };
            let reading = std::time::Instant::now();
            // The experts in runs of a wave's size, one run a task: a reader reads its experts in
            // order, as the drive's read-ahead delivers them.
            let table = job.table;
            let mut tasks: Vec<Task<'_, Result<(), String>>> = Vec::new();
            let mut first = 0u64;
            while first < experts {
                let last = (first + WAVE as u64).min(experts);
                let at = HostBuffer(fill.address(first as usize * expert_bytes));
                tasks.push(Box::new(move || {
                    // SAFETY: this task is the only one to touch these experts' bytes of the
                    // allocation until the call returns.
                    let bytes = unsafe { at.bytes((last - first) as usize * expert_bytes) };
                    for (index, expert) in (first..last).enumerate() {
                        table.read_expert_into(
                            expert,
                            &mut bytes[index * expert_bytes..(index + 1) * expert_bytes],
                        )?;
                    }
                    Ok(())
                }));
                first = last;
            }
            let pool = ReaderPool::global(WAVE);
            let mut failure: Option<String> = None;
            pool.run_each(
                tasks,
                kernels.prompt_readers().min(pool.size()),
                |_, outcome| {
                    let result = outcome.unwrap_or_else(|message| {
                        Err(format!("a thread reading an expert panicked: {message}"))
                    });
                    if let Err(reason) = result
                        && failure.is_none()
                    {
                        failure = Some(reason);
                    }
                },
            );
            if let Some(reason) = failure {
                // The allocation is dropped with `fill`; the table is not held.
                return Err(CudaError::new(CudaErrorCode::ShapeUnsupported, reason));
            }
            found.file += reading.elapsed().as_secs_f64();
            found.bytes_read += experts * expert_bytes as u64;
            found.tier_admitted += experts;
            self.tier
                .insert(job.id.clone(), fill, experts, expert_bytes);
            filled.push(job.id.clone());
        }
        Ok(filled)
    }

    /// Drops the entries of a group that did not finish loading and gives
    /// their slots back.
    fn abandon<'a>(
        &mut self,
        taken: impl Iterator<Item = (&'a (TensorResourceId, u64), Class, usize)>,
    ) {
        for (key, class, slot) in taken {
            if let Some(entry) = self.entries.remove(key)
                && let Some(region) = self.classes.get_mut(&class)
            {
                region.recency.remove(&(entry.last_use, entry.sequence));
                region.free.push(slot);
            }
            self.note_absent(key);
        }
    }

    /// Reads, copies and unpacks a wave of at most [`WAVE`] missing matrices. Each matrix's copy
    /// and unpacking Kernel are queued the moment its own read ends, so the copies of the first
    /// ones run on the copy stream while the readers still fill the buffers of the last: a wave
    /// that queued its copies after its last read paid its reads and then its copies (21 ms and
    /// 17 ms of a decode step's 194 MB of misses on one GPU, run 47492773228).
    fn load_wave(
        &mut self,
        kernels: &CudaKernels,
        jobs: &[Job<'_>],
        wave: impl Iterator<Item = (usize, Class, usize, Source)>,
        readers: usize,
        load: Load,
        found: &mut GroupLookup,
    ) -> Result<(), CudaError> {
        let wave: Vec<(usize, Class, usize, Source)> = wave.collect();
        let first_ring = self.next;
        self.next = (self.next + wave.len()) % self.ring;
        let ring = self.ring;
        let ring_of = |k: usize| (first_ring + k) % ring;
        // The staging buffers of this wave are free once their last copy is.
        let waiting = std::time::Instant::now();
        // Only a staging buffer is reused: a matrix the tier holds or takes is read into, and
        // copied from, a slot of its own (a later copy on the same stream finishes after this
        // one, so the event a tier copy leaves in its place still covers it).
        for k in 0..wave.len() {
            if matches!(wave[k].3, Source::Staging)
                && let Some(event) = self.copied[ring_of(k)].take()
            {
                event.synchronize()?;
                if self.retire_events {
                    self.retired.push(event);
                }
            }
        }
        found.waited += waiting.elapsed().as_secs_f64();

        // The reads, in parallel, each followed by its copy.
        let reading = std::time::Instant::now();
        let mut tasks: Vec<Task<'_, (Result<(), String>, f64)>> = Vec::with_capacity(wave.len());
        for (k, &(job, class, _, source)) in wave.iter().enumerate() {
            let job = &jobs[job];
            let raw_bytes = self.classes[&class].layout.raw_bytes as usize;
            // The buffer's address, taken here: a reader fills it while the caller queues the
            // copies of the buffers whose reads have ended.
            let host = match source {
                Source::Staging => {
                    HostBuffer(self.staging[ring_of(k)].as_mut_slice()?.as_mut_ptr())
                }
                Source::Tier => HostBuffer(std::ptr::null_mut()),
            };
            tasks.push(Box::new(move || {
                if matches!(source, Source::Tier) {
                    return (Ok(()), 0.0);
                }
                let started = std::time::Instant::now();
                // SAFETY: this reader is the only one to touch the buffer until it reports its
                // read (through the pool's channel), and the caller reads it only after that.
                let buffer = unsafe { host.bytes(raw_bytes) };
                let result = job.table.read_expert_into(job.expert, buffer);
                (result, started.elapsed().as_secs_f64())
            }));
        }
        let pool = ReaderPool::global(WAVE);
        let mut failure: Option<CudaError> = None;
        pool.run_each(tasks, readers.min(pool.size()), |k, outcome| {
            let (job, class, slot, source) = wave[k];
            let read = match outcome {
                Ok((result, seconds)) => {
                    if !matches!(source, Source::Tier) {
                        found.reads += 1;
                        if seconds >= SLOW_READ_SECONDS {
                            found.slow_reads += 1;
                        }
                    }
                    result
                }
                Err(message) => Err(format!("a thread reading an expert panicked: {message}")),
            };
            // After a failure the other reads are still waited for (the pool does), not copied.
            if failure.is_some() {
                return;
            }
            let queued = match read {
                Ok(()) => {
                    let job = &jobs[job];
                    self.queue_copy(
                        kernels,
                        ring_of(k),
                        (class, slot),
                        source,
                        (job.id, job.expert),
                        load,
                    )
                }
                Err(reason) => Err(CudaError::new(CudaErrorCode::ShapeUnsupported, reason)),
            };
            if let Err(error) = queued {
                failure = Some(error);
            }
        });
        found.file += reading.elapsed().as_secs_f64();
        failure.map_or(Ok(()), Err)
    }

    /// Queues the copy of the staging buffer `ring` to the Device and the Kernel that unpacks it
    /// into `slot` of `class`.
    fn queue_copy(
        &mut self,
        kernels: &CudaKernels,
        ring: usize,
        (class, slot): (Class, usize),
        source: Source,
        (table, expert): (&TensorResourceId, u64),
        load: Load,
    ) -> Result<(), CudaError> {
        let region = &self.classes[&class];
        let layout = region.layout;
        let (quants_at, scales_at) = (
            region.quants_base + slot * layout.quants as usize,
            region.scales_base + slot * layout.scales as usize,
        );
        let raw_bytes = layout.raw_bytes as usize;
        // The copy waits for the Kernel that last unpacked this raw buffer,
        // runs on its own stream, and the unpacking Kernel waits for it.
        if let Some(event) = self.unpacked[ring].take() {
            self.copy_stream.wait(&event)?;
        }
        {
            let host: &[u8] = match source {
                Source::Staging => &self.staging[ring].as_slice()?[..raw_bytes],
                Source::Tier => self.tier.expert(table, expert).ok_or_else(|| {
                    CudaError::new(
                        CudaErrorCode::ShapeUnsupported,
                        "an expert of the host tier is missing",
                    )
                })?,
            };
            let mut destination = self
                .raw
                .slice_mut(ring * self.raw_slot..ring * self.raw_slot + raw_bytes);
            self.copy_stream.memcpy_htod(host, &mut destination)?;
            kernels.count_upload(host.len());
        }
        let copied = self.copy_stream.record_event(None)?;
        if load == Load::Compute {
            kernels.stream.wait(&copied)?;
        }
        if let Some(old) = self.copied[ring].replace(copied)
            && self.retire_events
        {
            self.retired.push(old);
        }
        // The stream the unpacking Kernel runs on: behind the copy on the copy stream itself for
        // a background load (the next copy into this raw buffer follows it there, so nothing
        // else orders them), or on the Kernels' stream.
        let stream = match load {
            Load::Compute => &kernels.stream,
            Load::Background => &self.copy_stream,
        };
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
                let mut args = stream.launch_builder(&func);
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
                let mut args = stream.launch_builder(&func);
                args.arg(&raw_view)
                    .arg(&mut quants)
                    .arg(&mut scales)
                    .arg(&layout.blocks);
                unsafe { args.launch(launch(elements)?) }?;
            }
        }
        self.unpacked[ring] = match load {
            Load::Compute => Some(stream.record_event(None)?),
            Load::Background => None,
        };
        Ok(())
    }

    /// Records that every matrix a [`Load::Background`] load queued is on the Device once the
    /// copy stream has run what it holds now: [`Self::take_ready`] gives the event the Kernels'
    /// stream waits for.
    pub(super) fn mark_ready(&mut self) -> Result<(), CudaError> {
        self.pending_ready = Some(self.copy_stream.record_event(None)?);
        Ok(())
    }

    /// The event the Kernels' stream must wait for before it reads what a background load put in
    /// the slots, once.
    pub(super) fn take_ready(&mut self) -> Option<CudaEvent> {
        self.pending_ready.take()
    }

    /// How many matrices of `class` the arena has slots for.
    pub(super) fn slots(&self, class: &Class) -> usize {
        self.classes.get(class).map_or(0, |region| region.slots)
    }

    /// Slots of `class` no matrix holds now: what a seeding may fill without evicting anything.
    pub(super) fn free_slots(&self, class: &Class) -> usize {
        self.classes
            .get(class)
            .map_or(0, |region| region.free.len())
    }

    /// The tile a Tensor Core matmul of `[m, n]` outputs runs with, or none when it does not run
    /// on the Tensor Cores (switched off, no Tensor Core module, too few rows).
    fn expert_tile(kernels: &CudaKernels, m: u64, n: u64) -> Option<ExpertTile> {
        if m < EXPERT_TENSOR_CORE_MIN_ROWS || !kernels.has_tensor_cores() {
            return None;
        }
        match kernels.expert_tile_choice() {
            ExpertTileChoice::Off => None,
            ExpertTileChoice::Fixed(tile) => Some(tile),
            ExpertTileChoice::Auto => {
                let wanted = EXPERT_TILE_WARPS_PER_SM * kernels.multiprocessors;
                // The largest tile that still keeps the Device's multiprocessors fed.
                Some(
                    ExpertTile::ALL
                        .into_iter()
                        .find(|tile| tile.warps(m, n) >= wanted)
                        .unwrap_or(ExpertTile::ALL[2]),
                )
            }
        }
    }

    /// `x` times the matrix on the Tensor Cores (`q2_0_matmul_rows_tc*_kernel`,
    /// `iq2_matmul_rows_tc*_kernel`, with `tile` fixed, or chosen by the size of the launch):
    /// the same arguments and the same products as the dp4a Kernels, the sum over runs in
    /// another order. Whether it ran: not for a format they do not read (`IQ1_M`, the IQ3 and
    /// IQ4 ones), too few rows, or no Tensor Core module.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn matmul_tensor_cores(
        kernels: &CudaKernels,
        scratch: &Int8Scratch,
        addend: &CudaSlice<f32>,
        quants: &CudaView<'_, i8>,
        scales: &CudaView<'_, f32>,
        out: &mut CudaSlice<f32>,
        format: PackedWeightFormat,
        [m, k, n]: [u64; 3],
        skipped_rows: u64,
        tile: Option<ExpertTile>,
    ) -> Result<bool, CudaError> {
        let q2_0 = format == PackedWeightFormat::Q2_0;
        let iq2 = iq_format(format).filter(|code| *code <= 2);
        if !q2_0 && iq2.is_none() {
            return Ok(false);
        }
        // A run is 32 values: the activations' scale blocks, and a `Q2_0` block is two of them.
        if k % 64 != 0 || (iq2.is_some() && k % 256 != 0) {
            return Ok(false);
        }
        let Some(tile) = tile.or_else(|| Self::expert_tile(kernels, m, n)) else {
            return Ok(false);
        };
        let addend_mode = 0i32;
        let config = LaunchConfig {
            grid_dim: (
                n.div_ceil(u64::from(super::TC_EXPERT_WARPS) * 8 * tile.col_tiles) as u32,
                m.div_ceil(16 * tile.row_tiles) as u32,
                1,
            ),
            block_dim: (32, super::TC_EXPERT_WARPS, 1),
            shared_mem_bytes: 0,
        };
        if q2_0 {
            let name = match tile.name() {
                "2x2" => "q2_0_matmul_rows_tc2x2_kernel",
                "1x2" => "q2_0_matmul_rows_tc1x2_kernel",
                _ => "q2_0_matmul_rows_tc1x1_kernel",
            };
            let Some(func) = kernels.tensor_function(name) else {
                return Ok(false);
            };
            let mut args = kernels.stream.launch_builder(&func);
            args.arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(quants)
                .arg(scales)
                .arg(out)
                .arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(addend)
                .arg(&addend_mode)
                .arg(&skipped_rows);
            unsafe { args.launch(config) }?;
            return Ok(true);
        }
        let code = iq2.expect("checked above");
        let name = match tile.name() {
            "2x2" => "iq2_matmul_rows_tc2x2_kernel",
            "1x2" => "iq2_matmul_rows_tc1x2_kernel",
            _ => "iq2_matmul_rows_tc1x1_kernel",
        };
        let (Some(func), Some(grids)) = (kernels.tensor_function(name), kernels.iq2_grids()) else {
            return Ok(false);
        };
        let mut args = kernels.stream.launch_builder(&func);
        args.arg(&code)
            .arg(grids)
            .arg(&scratch.values)
            .arg(&scratch.scales)
            .arg(quants)
            .arg(scales)
            .arg(out)
            .arg(&m)
            .arg(&k)
            .arg(&n)
            .arg(addend)
            .arg(&addend_mode)
            .arg(&skipped_rows);
        unsafe { args.launch(config) }?;
        Ok(true)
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
        if Self::matmul_tensor_cores(
            kernels,
            scratch,
            &x.slice,
            &quants,
            &scales,
            &mut out,
            format,
            [m, k, n],
            skipped_rows,
            None,
        )? {
            return Ok(CudaDeviceBuffer {
                slice: out,
                shape: vec![m, n],
                bf16: None,
                f16: None,
                q8: None,
                tq: None,
                kv_blocks: None,
            });
        }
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
            f16: None,
            q8: None,
            tq: None,
            kv_blocks: None,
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
    /// One token through the `experts` a layer chose, in four launches
    /// instead of a dozen an expert: gate and up with the activation of all
    /// of them, the activations' quantization, the down projections, and the
    /// weighted sum added into `out` (a `[1, hidden]` row, in expert order).
    /// `weights` holds the experts' routing weights in the same order. All
    /// their matrices must be resident. `false`, with nothing launched, when
    /// the forms do not allow it (gate and up of one IQ1/IQ2/IQ3 format, down
    /// `Q2_0`, widths the Kernels read, int8 activations).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn arena_experts_decode(
        &self,
        arena: &ExpertArena,
        h: &CudaDeviceBuffer,
        [gate_id, up_id, down_id]: [&TensorResourceId; 3],
        experts: &[u64],
        weights: &[f32],
        out: &mut CudaSlice<f32>,
        [hidden, inter]: [u64; 2],
    ) -> Result<bool, CudaError> {
        let count = experts.len() as u64;
        if count == 0
            || experts.len() > GROUPED_MAX
            || weights.len() != experts.len()
            || !self.int8_activations()
            || !hidden.is_multiple_of(256)
            || !inter.is_multiple_of(64)
            || count * inter > super::INT8_SCRATCH_VALUES
            || self.is_capturing()
        {
            return Ok(false);
        }
        // Six numbers an expert: where its gate, up and down matrices sit.
        let mut refs = ExpertRefs {
            offsets: [0; 6 * GROUPED_MAX],
            weights: [0.0; GROUPED_MAX],
        };
        refs.weights[..weights.len()].copy_from_slice(weights);
        let mut format = None;
        for (index, &expert) in experts.iter().enumerate() {
            let (Some(gate), Some(up), Some(down)) = (
                arena.slot_of(gate_id, expert),
                arena.slot_of(up_id, expert),
                arena.slot_of(down_id, expert),
            ) else {
                return Ok(false);
            };
            let this = gate.0.0;
            if up.0 != gate.0 || down.0.0 != PackedWeightFormat::Q2_0 {
                return Ok(false);
            }
            if *format.get_or_insert(this) != this {
                return Ok(false);
            }
            refs.offsets[6 * index..6 * index + 6]
                .copy_from_slice(&[gate.1, gate.2, up.1, up.2, down.1, down.2]);
        }
        let code = match format {
            Some(PackedWeightFormat::Iq1M) => 5,
            Some(other) => match iq_format(other) {
                Some(code) => code,
                None => return Ok(false),
            },
            None => return Ok(false),
        };
        let mut activated = self.alloc_output((count * inter) as usize)?;
        {
            let Some(guard) = self.quantize_activations(h, 1, hidden)? else {
                return Ok(false);
            };
            let scratch = guard.as_ref().expect("quantized above");
            let func = self.function("experts_gated_int8_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&code)
                .arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&arena.quants)
                .arg(&arena.scales)
                .arg(&refs)
                .arg(&mut activated)
                .arg(&hidden)
                .arg(&inter);
            let config = LaunchConfig {
                grid_dim: (
                    inter.div_ceil(u64::from(super::Q8_MATMUL_WARPS)) as u32,
                    count as u32,
                    1,
                ),
                block_dim: (32, super::Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        }
        let activated = CudaDeviceBuffer {
            slice: activated,
            shape: vec![count, inter],
            bf16: None,
            f16: None,
            q8: None,
            tq: None,
            kv_blocks: None,
        };
        let mut projected = self.alloc_output((count * hidden) as usize)?;
        {
            let Some(guard) = self.quantize_activations(&activated, count, inter)? else {
                return Err(CudaError::new(
                    CudaErrorCode::ShapeUnsupported,
                    "the experts' activations cannot be quantized to int8",
                ));
            };
            let scratch = guard.as_ref().expect("quantized above");
            let func = self.function("experts_down_q2_0_int8_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&arena.quants)
                .arg(&arena.scales)
                .arg(&refs)
                .arg(&mut projected)
                .arg(&inter)
                .arg(&hidden);
            let config = LaunchConfig {
                grid_dim: (
                    hidden.div_ceil(u64::from(super::Q8_MATMUL_WARPS)) as u32,
                    count as u32,
                    1,
                ),
                block_dim: (32, super::Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        }
        let func = self.function("experts_combine_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&projected)
            .arg(&refs)
            .arg(&mut *out)
            .arg(&count)
            .arg(&hidden);
        unsafe { args.launch(LaunchConfig::for_num_elems(hidden as u32)) }?;
        Ok(true)
    }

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

#[cfg(test)]
mod reader_plan_tests {
    use super::{COLD_READERS, COLD_WAVES, ReaderPlan, WARM_READERS, WAVE};

    fn plan(fixed: Option<usize>) -> ReaderPlan {
        ReaderPlan {
            fixed,
            cold_waves_left: 0,
        }
    }

    #[test]
    fn a_decode_step_reads_with_few_threads_until_the_storage_is_slow() {
        let mut plan = plan(None);
        assert_eq!(plan.readers(), WARM_READERS);
        // Reads from the page cache keep it there.
        plan.note(24, 0);
        plan.note(24, 5);
        assert_eq!(plan.readers(), WARM_READERS);
        // A quarter of a wave on the storage opens it up for the next waves.
        plan.note(24, 6);
        assert_eq!(plan.readers(), COLD_READERS);
        // Another slow wave keeps it open for the full count; quick ones close it after them.
        plan.note(24, 12);
        for _ in 0..COLD_WAVES {
            assert_eq!(plan.readers(), COLD_READERS);
            plan.note(24, 0);
        }
        assert_eq!(plan.readers(), WARM_READERS);
        // A wave without reads says nothing.
        plan.note(0, 0);
        assert_eq!(plan.readers(), WARM_READERS);
    }

    #[test]
    fn the_tuning_value_builds_the_plan_the_environment_did() {
        assert_eq!(ReaderPlan::new(None).readers(), WARM_READERS);
        assert_eq!(ReaderPlan::new(Some(0)).readers(), WAVE);
        assert_eq!(ReaderPlan::new(Some(5)).readers(), 5);
    }

    #[test]
    fn the_environment_fixes_the_readers_and_zero_is_a_thread_a_miss() {
        let mut plan = plan(Some(2));
        plan.note(24, 24);
        assert_eq!(plan.readers(), 2);
        assert_eq!(
            super::ReaderPlan {
                fixed: Some(0),
                cold_waves_left: 0
            }
            .readers(),
            WAVE
        );
    }
}

#[cfg(test)]
mod tensor_core_tests {
    use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
    use magnetar_provider_api::packed_weight::PackedWeightFormat;

    use super::super::{CudaKernels, IQ_MATMUL_COLS, Int8Scratch, Q8_MATMUL_ROWS, Q8_MATMUL_WARPS};
    use super::{ExpertArena, ExpertTile};
    use crate::provider::CudaProvider;

    /// Pseudo-random bytes: the packed formats read any byte string as valid codes, and the
    /// Kernels' time does not depend on the values.
    fn noise(count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            })
            .collect()
    }

    fn small_floats(count: usize, seed: u64) -> Vec<f32> {
        noise(count, seed)
            .into_iter()
            .map(|byte| 0.002 + f32::from(byte) * 1e-5)
            .collect()
    }

    fn signed(bytes: Vec<u8>) -> Vec<i8> {
        bytes.into_iter().map(|byte| byte as i8).collect()
    }

    /// An expert matrix of `format` as the arena stores it: its quant bytes and its scales.
    struct Matrix {
        quants: CudaSlice<i8>,
        scales: CudaSlice<f32>,
    }

    fn matrix(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        format: PackedWeightFormat,
        k: u64,
        n: u64,
        seed: u64,
    ) -> Matrix {
        // The bytes a super-block of 256 values takes after its `f16` `d`.
        let (quant_bytes, scale_count) = match format {
            PackedWeightFormat::Iq2Xxs => (64, n * k / 256),
            PackedWeightFormat::Iq2Xs => (72, n * k / 256),
            PackedWeightFormat::Iq2S => (80, n * k / 256),
            // Q2_0: 8 bytes of codes a run of 32 values, a scale a block of 64.
            _ => (0, n * k / 64),
        };
        let quants = if quant_bytes > 0 {
            noise((n * k / 256 * quant_bytes) as usize, seed)
        } else {
            noise((n * k / 4) as usize, seed)
        };
        Matrix {
            quants: stream.clone_htod(&signed(quants)).unwrap(),
            scales: stream
                .clone_htod(&small_floats(scale_count as usize, seed + 1))
                .unwrap(),
        }
    }

    /// The dp4a Kernel of `format` over the same arguments.
    #[allow(clippy::too_many_arguments)]
    fn run_dp4a(
        kernels: &CudaKernels,
        scratch: &Int8Scratch,
        matrix: &Matrix,
        format: PackedWeightFormat,
        [m, k, n]: [u64; 3],
        out: &mut CudaSlice<f32>,
    ) {
        let (no_rows_skipped, addend_mode) = (0u64, 0i32);
        if format == PackedWeightFormat::Q2_0 {
            let func = kernels.function("q2_0_matmul_rows_int8_kernel").unwrap();
            let mut args = kernels.stream().launch_builder(&func);
            args.arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&matrix.quants)
                .arg(&matrix.scales)
                .arg(out)
                .arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(&scratch.scales)
                .arg(&addend_mode)
                .arg(&no_rows_skipped);
            let config = LaunchConfig {
                grid_dim: (
                    n.div_ceil(u64::from(Q8_MATMUL_WARPS)) as u32,
                    m.div_ceil(Q8_MATMUL_ROWS) as u32,
                    1,
                ),
                block_dim: (32, Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }.unwrap();
        } else {
            let code = super::iq_format(format).unwrap();
            let func = kernels.function("iq_matmul_rows_int8_kernel").unwrap();
            let mut args = kernels.stream().launch_builder(&func);
            args.arg(&code)
                .arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&matrix.quants)
                .arg(&matrix.scales)
                .arg(out)
                .arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(&scratch.scales)
                .arg(&addend_mode)
                .arg(&no_rows_skipped);
            let config = LaunchConfig {
                grid_dim: (
                    n.div_ceil(u64::from(Q8_MATMUL_WARPS) * IQ_MATMUL_COLS) as u32,
                    m.div_ceil(Q8_MATMUL_ROWS) as u32,
                    1,
                ),
                block_dim: (32, Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }.unwrap();
        }
    }

    fn run_tensor_cores(
        kernels: &CudaKernels,
        scratch: &Int8Scratch,
        matrix: &Matrix,
        format: PackedWeightFormat,
        shape: [u64; 3],
        tile: ExpertTile,
        out: &mut CudaSlice<f32>,
    ) {
        let ran = ExpertArena::matmul_tensor_cores(
            kernels,
            scratch,
            &scratch.scales,
            &matrix.quants.slice(..),
            &matrix.scales.slice(..),
            out,
            format,
            shape,
            0,
            Some(tile),
        )
        .unwrap();
        assert!(ran, "{format:?} did not run on the Tensor Cores");
    }

    const FORMATS: [PackedWeightFormat; 4] = [
        PackedWeightFormat::Iq2Xxs,
        PackedWeightFormat::Iq2Xs,
        PackedWeightFormat::Iq2S,
        PackedWeightFormat::Q2_0,
    ];

    /// Each Tensor Core tile against the dp4a Kernel, for every format, at shapes with edges
    /// (rows and columns that do not fill a tile) and at the export's.
    fn check_tensor_cores_against_dp4a(kernels: &CudaKernels) {
        let stream = kernels.stream().clone();
        for [m, k, n] in [
            [37u64, 512, 21],
            [16, 256, 8],
            [130, 768, 24],
            [96, 2560, 640],
        ] {
            let aq = stream
                .clone_htod(&signed(noise((m * k) as usize, 11)))
                .unwrap();
            let ad = stream
                .clone_htod(&small_floats((m * k / 32) as usize, 12))
                .unwrap();
            let scratch = Int8Scratch {
                values: aq,
                scales: ad,
            };
            for format in FORMATS {
                let matrix = matrix(&stream, format, k, n, 21 + k + n);
                let mut expected = stream.alloc_zeros::<f32>((m * n) as usize).unwrap();
                run_dp4a(kernels, &scratch, &matrix, format, [m, k, n], &mut expected);
                let expected = stream.clone_dtoh(&expected).unwrap();
                let largest = expected.iter().fold(0f32, |most, v| most.max(v.abs()));
                assert!(
                    largest > 0.0 && largest.is_finite(),
                    "{format:?} {m}x{k}x{n}"
                );
                for tile in ExpertTile::ALL {
                    let mut got = stream.alloc_zeros::<f32>((m * n) as usize).unwrap();
                    run_tensor_cores(
                        kernels,
                        &scratch,
                        &matrix,
                        format,
                        [m, k, n],
                        tile,
                        &mut got,
                    );
                    let got = stream.clone_dtoh(&got).unwrap();
                    for (at, (want, have)) in expected.iter().zip(&got).enumerate() {
                        assert!(
                            (want - have).abs() <= 1e-4 * largest + 1e-6,
                            "{format:?} {tile:?} {m}x{k}x{n}: output {at} is {have}, the dp4a Kernel's {want}"
                        );
                    }
                }
            }
        }
        eprintln!("the Tensor Core Kernels match the dp4a Kernels at every shape and tile");
    }

    /// The Tensor Core Kernels give the dp4a Kernels' products (exact in int32) summed in
    /// another order: the same to float rounding.
    #[test]
    fn expert_tensor_core_matmuls_match_the_dp4a_kernels() {
        let provider = CudaProvider::new();
        let Some(context) = provider.context() else {
            return;
        };
        let kernels = CudaKernels::compile_and_load(&context).unwrap();
        if !kernels.has_tensor_cores() {
            return;
        }
        check_tensor_cores_against_dp4a(&kernels);
    }

    /// The Device time of the expert matmul Kernels of a prefill (rows of one expert against its
    /// matrix, int8 activations) at the Qwen3.8-Flash-Next export's shapes: the gate and up
    /// matrices (IQ2, 2560 -> 640) and the down matrix (`Q2_0`, 640 -> 2560), over the rows an
    /// expert gets from a 4K prompt (about 96 on average) and over a large block: the dp4a
    /// Kernels and each Tensor Core tile. Not a conformance check: it prints, per launch, the
    /// time and the multiply-adds a second.
    #[test]
    #[ignore = "a timing: cargo test --release --lib expert_prefill_matmul_times -- --ignored --nocapture"]
    fn expert_prefill_matmul_times() {
        let provider = CudaProvider::new();
        let Some(context) = provider.context() else {
            return;
        };
        let kernels = CudaKernels::compile_and_load(&context).unwrap();
        // A timing of a wrong Kernel says nothing: the check runs first, on the same Device.
        if kernels.has_tensor_cores() {
            check_tensor_cores_against_dp4a(&kernels);
        }
        let stream = kernels.stream().clone();
        let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let repeats = 20u32;
        for rows in [48u64, 96, 192, 512, 4032] {
            for (what, k, n, formats) in [
                (
                    "gate or up",
                    2560u64,
                    640u64,
                    &[PackedWeightFormat::Iq2Xs, PackedWeightFormat::Iq2S][..],
                ),
                ("down", 640, 2560, &[PackedWeightFormat::Q2_0][..]),
            ] {
                let aq = stream
                    .clone_htod(&signed(noise((rows * k) as usize, 11)))
                    .unwrap();
                let ad = stream
                    .clone_htod(&small_floats((rows * k / 32) as usize, 12))
                    .unwrap();
                let scratch = Int8Scratch {
                    values: aq,
                    scales: ad,
                };
                let mut out = stream.alloc_zeros::<f32>((rows * n) as usize).unwrap();
                let macs = (rows * k * n) as f64;
                let time = |run: &mut dyn FnMut()| -> f32 {
                    run();
                    let start = context.new_event(timing).unwrap();
                    let end = context.new_event(timing).unwrap();
                    start.record(&stream).unwrap();
                    for _ in 0..repeats {
                        run();
                    }
                    end.record(&stream).unwrap();
                    start.elapsed_ms(&end).unwrap() / repeats as f32
                };
                for &format in formats {
                    let matrix = matrix(&stream, format, k, n, 13);
                    let shape = [rows, k, n];
                    let report = |kernel: &str, millis: f32| {
                        eprintln!(
                            "{kernel}, {format:?} {what}, {rows} rows x {k} -> {n}: {millis:.3} ms, {:.2} T multiply-adds/s",
                            macs / f64::from(millis) / 1e9
                        );
                    };
                    let millis = time(&mut || {
                        run_dp4a(&kernels, &scratch, &matrix, format, shape, &mut out);
                    });
                    report("dp4a", millis);
                    if kernels.has_tensor_cores() {
                        for tile in ExpertTile::ALL {
                            let millis = time(&mut || {
                                run_tensor_cores(
                                    &kernels, &scratch, &matrix, format, shape, tile, &mut out,
                                );
                            });
                            report(
                                &format!("tensor cores {}x{}", tile.row_tiles, tile.col_tiles),
                                millis,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tile_choice_tests {
    use super::{ExpertTile, ExpertTileChoice};

    #[test]
    fn no_value_leaves_the_tile_to_the_size_of_the_launch() {
        assert_eq!(ExpertTileChoice::for_mode(None), ExpertTileChoice::Auto);
    }

    #[test]
    fn zero_switches_the_tensor_cores_off_and_a_tile_name_fixes_the_tile() {
        assert_eq!(ExpertTileChoice::for_mode(Some("0")), ExpertTileChoice::Off);
        for (name, row_tiles, col_tiles) in [("1x1", 1, 1), ("1x2", 1, 2), ("2x2", 2, 2)] {
            assert_eq!(
                ExpertTileChoice::for_mode(Some(name)),
                ExpertTileChoice::Fixed(ExpertTile {
                    row_tiles,
                    col_tiles
                }),
                "{name}"
            );
        }
    }

    #[test]
    fn a_text_that_is_no_tile_is_left_to_the_size_of_the_launch() {
        for text in ["4x4", "", "yes", "1X2"] {
            assert_eq!(
                ExpertTileChoice::for_mode(Some(text)),
                ExpertTileChoice::Auto,
                "{text:?}"
            );
        }
    }

    #[test]
    fn every_choice_survives_the_byte_the_kernels_keep_it_in() {
        let mut choices = vec![ExpertTileChoice::Auto, ExpertTileChoice::Off];
        choices.extend(ExpertTile::ALL.map(ExpertTileChoice::Fixed));
        for choice in choices {
            assert_eq!(ExpertTileChoice::from_code(choice.code()), choice);
        }
        assert_eq!(ExpertTileChoice::from_code(200), ExpertTileChoice::Auto);
    }
}

#[cfg(test)]
mod classify_tests {
    use super::classify;
    use magnetar_provider_api::ExpertTable;
    use magnetar_provider_api::packed_weight::PackedWeightFormat;
    use std::sync::Arc;

    /// Zero bytes of a table, enough for `ExpertTable::new` to check its size.
    #[derive(Debug)]
    struct Zeros(u64);

    impl magnetar_provider_api::ExpertBytes for Zeros {
        fn len(&self) -> u64 {
            self.0
        }

        fn read_at(&self, _offset: u64, out: &mut [u8]) -> Result<(), String> {
            out.fill(0);
            Ok(())
        }

        fn prefetch(&self, _spans: &[(u64, u64)]) {}
    }

    fn table(format: PackedWeightFormat) -> ExpertTable {
        // Two experts of four rows of 64 values: two blocks a row.
        let (experts, rows, cols) = (2_u64, 4_u64, 64_u64);
        let bytes = experts * rows * (cols / format.block_elements()) * format.block_bytes();
        ExpertTable::new(Arc::new(Zeros(bytes)), format, experts, rows, cols).unwrap()
    }

    /// `Q4Zp` is out of the arena on purpose (see [`classify`]): a table of it
    /// is not classified, while the `Q4_0` table of the same geometry is. If
    /// `Q4Zp` is added to `classify`, the first assertion fails.
    #[test]
    fn q4_zp_tables_stay_out_of_the_arena_on_purpose() {
        assert!(classify(&table(PackedWeightFormat::Q4Zp)).is_none());
        let (class, layout) = classify(&table(PackedWeightFormat::Q4_0)).unwrap();
        assert_eq!(class, (PackedWeightFormat::Q4_0, 4, 64));
        assert_eq!(layout.blocks, 8);
    }
}
