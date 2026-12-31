//! `CudaExecutor`: this Provider's [`ProviderExecutionApi`] implementation.
//! Mirrors `providers/cpu`'s `ReferenceCpuExecutor` structure (same opaque
//! `TensorResourceId`-keyed storage, same submit/complete bookkeeping, same
//! Kernel-level `submit_kernel`/`complete_kernel` dispatch), but
//! `run_invocation` calls [`CudaKernels`] methods instead of pure CPU
//! functions, and Memory Manager admission reports genuine
//! [`MemoryPlacement::Device`] residency instead of `ProviderOwnedOpaque`.
//!
//! # Storage is device-resident between calls
//!
//! Tensors live in an in-process `Mutex<BTreeMap<TensorResourceId,
//! CudaDeviceBuffer>>` between Kernel invocations: a real device
//! allocation, not host bytes (`enable-device-resident-kernel-chaining`'s
//! device allocation table decision). [`CudaKernels`]'s own methods take
//! and return [`CudaDeviceBuffer`] directly and perform no implicit
//! upload/download; this executor uploads only in `write_tensor`/
//! `write_tensor_admitted` (a genuine host-to-device crossing, e.g. weight
//! materialization) and downloads only in `read_tensor` (a genuine
//! device-to-host crossing, e.g. final output extraction). Two
//! back-to-back Kernel invocations that both read/write through this same
//! table never round-trip through host memory.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::kernels::{ExpertCache, ExpertCacheStats};
use crate::routed_server::{ExecutorPhase, RoutedServer, RoutedServerStats};
use magnetar_core::device::DeviceId;
use magnetar_core::{ComputeDType, DTypeDescriptor, TensorDescriptor, TensorResourceId};
use magnetar_core::{DeviceBinding, ProviderBinding};
use magnetar_core::{
    ProviderExecutionError, ProviderExecutionErrorCode, ProviderExecutionPhase,
    ScheduledOperationId,
};
use magnetar_core::{
    operator::ATTENTION_BY_ROW_LEADING_INPUTS, operator::ConcatAxis,
    operator::OperatorAttributeValue, operator::OperatorSpec, operator::RopeBandedFrequencyScaling,
    operator::RopeYarnFrequencyScaling,
};
use magnetar_graph::{
    memory::MemoryAllocationClass, memory::MemoryAllocationId, memory::MemoryAllocationOwner,
    memory::MemoryAllocationRequest, memory::MemoryError, memory::MemoryManager,
    memory::MemoryPlacement, memory::TensorResidency,
};
use magnetar_kernel::{
    kernel::KernelAdvertisement, kernel::KernelError, kernel::KernelInvocation,
    kernel::KernelObservation, kernel::KernelObservationKind, kernel::KernelResult,
    kernel::KernelResultStatus,
};
use magnetar_provider_api::ProviderExpertPopularityApi;
use magnetar_provider_api::operator_semantics::{CapturedRowStores, HYPER_STREAM_OPERATORS};
use magnetar_provider_api::{ExecutionPlanId, HostTensor, KvStorePrecision};
use magnetar_provider_api::{ExpertRanking, ExpertTable, ExpertTableWrite};
use magnetar_provider_api::{
    ProviderCancellationOutcome, ProviderExecutionHandle, ProviderExecutionId,
    ProviderExecutionRequest, ProviderExecutionResult, ProviderExecutionStatus, SchedulingState,
};
use magnetar_provider_api::{
    ProviderExecutionApi, StepCaptureId, StepCaptureRequest, StepReplayError, TensorValue,
    TensorValueAdmissionError,
};
use magnetar_provider_api::{
    RowSelection, RowSelectionRequest, SamplingCandidateRequest, SamplingCandidates,
};
use magnetar_provider_api::{packed_weight::PackedWeight, packed_weight::PackedWeightWrite};

use crate::error::{CudaError, CudaErrorCode};
use crate::kernels::{
    CapturedStep, CudaDeviceBuffer, CudaHalfDType, CudaKernels, CudaMoeOptions, CudaRope,
    CudaRopePairing, GatedDeltaGeometry, HostTransfers, kv_store_bytes,
};

/// Reads which half-precision format an `add-half`/`mul-half` invocation
/// was selected for from its own declared input dtype -- the Kernel
/// Registry already only selects this advertisement for a request whose
/// `dtype_requirements` matched `Float16`/`BrainFloat16`
/// (`advertisements::half_precision_advertisement`), so this cannot
/// disagree with what selection already decided; it just recovers which of
/// the two the caller asked for.
fn half_dtype_from_descriptor(descriptor: &TensorDescriptor) -> Result<CudaHalfDType, KernelError> {
    match &descriptor.dtype {
        DTypeDescriptor::Portable(ComputeDType::Float16) => Ok(CudaHalfDType::Float16),
        DTypeDescriptor::Portable(ComputeDType::BrainFloat16) => Ok(CudaHalfDType::BrainFloat16),
        other => Err(KernelError::KernelDTypeUnsupported {
            dtype: format!("{other:?}"),
        }),
    }
}

/// How many recent Kernel observations a [`CudaExecutor`] keeps.
pub const KERNEL_OBSERVATION_LOG_CAPACITY: usize = 4096;

/// Whether every dispatch waits for its Kernels (`MAGNETAR_CUDA_SYNC_NODES=1`):
/// a diagnostic, so that host-timed phase attribution covers Device time.
/// `MAGNETAR_CUDA_TRACE_MEMORY=1`: the Device's and the allocation pool's
/// memory is logged after each mixer, expert, n-gram, attention and embedding
/// node, to find what holds the memory a model's Kernels cannot get.
fn trace_memory() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("MAGNETAR_CUDA_TRACE_MEMORY").as_deref() == Ok("1"))
}

/// Whether each dispatch's host time is kept by Kernel name without waiting
/// for its Kernels (`MAGNETAR_CUDA_HOST_TIMINGS=1`): what the host spends
/// enqueuing a step, to tell a step bound by the host from one bound by the
/// Device. The time of a node that waits for the Device (`moe-experts` at its
/// routing) includes that wait.
fn record_host_timings() -> bool {
    static HOST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HOST.get_or_init(|| std::env::var("MAGNETAR_CUDA_HOST_TIMINGS").as_deref() == Ok("1"))
}

/// Whether each node is bracketed by two events on the compute stream
/// (`MAGNETAR_CUDA_NODE_EVENTS=1`): the Device time of each node by name, and of the gaps
/// between nodes (the Device waiting for the host), without waiting for the Device after
/// each node. The step's wall time is the sum of the two.
fn record_node_events() -> bool {
    static EVENTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EVENTS.get_or_init(|| std::env::var("MAGNETAR_CUDA_NODE_EVENTS").as_deref() == Ok("1"))
}

pub(crate) fn synchronize_each_node() -> bool {
    static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SYNC.get_or_init(|| std::env::var("MAGNETAR_CUDA_SYNC_NODES").as_deref() == Ok("1"))
}

/// The most times an operation that ran out of Device memory runs again, each time after
/// something was given back: the pool's idle memory, the expert arena and the cache's matrices
/// are three reliefs, the last of them repeated while it has matrices to give.
pub(crate) const MEMORY_RELIEFS: usize = 8;

/// `attempt`, run again after each call of `relieve` that gave memory back, while it fails for want
/// of Device memory ([`MEMORY_RELIEFS`] times at most). A prompt of 4K tokens in a process whose
/// arena was allocated for short ones: the pool's idle 537 MB were not enough for the first mixer
/// (run 48017186160), and the run that followed it gave back the arena's 6.4 GiB.
pub(crate) fn retry_while_relieved<T, E>(
    mut attempt: impl FnMut() -> Result<T, E>,
    out_of_memory: impl Fn(&E) -> bool,
    mut relieve: impl FnMut() -> bool,
) -> Result<T, E> {
    let mut reliefs = 0;
    loop {
        match attempt() {
            Err(error) if reliefs < MEMORY_RELIEFS && out_of_memory(&error) && relieve() => {
                reliefs += 1;
            }
            other => return other,
        }
    }
}

/// Gives memory back with the first of `steps` that has some to give, from `*next` on, and
/// remembers where it was: a step but the last gives back once for an operation (`*next` moves
/// past it), the last one as often as it has something to give.
///
/// The pool's idle memory is the first of them, and it has some to give on every run of an
/// operation that allocates before it fails: a mixer of a 4K prompt reserved 570 to 604 MB that the
/// pool took back seven times in a row (run 48028026410), and the eighth run was the last, with the
/// arena still allocated.
pub(crate) fn relieve_in_turn(next: &mut usize, steps: &mut [&mut dyn FnMut() -> bool]) -> bool {
    let last = steps.len().saturating_sub(1);
    while *next < steps.len() {
        let step = *next;
        if step < last {
            *next += 1;
        }
        if steps[step]() {
            return true;
        }
        if step == last {
            return false;
        }
    }
    false
}

/// The allocation pool's bytes: what it keeps from the driver, and the part of it in use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolBytes {
    pub(crate) reserved: u64,
    pub(crate) used: u64,
}

impl PoolBytes {
    /// Both from `attribute`, the pool's own or a test's.
    pub(crate) fn read(
        attribute: impl Fn(cudarc::driver::sys::CUmemPool_attribute) -> Option<u64>,
    ) -> Option<Self> {
        use cudarc::driver::sys::CUmemPool_attribute::{
            CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT as RESERVED,
            CU_MEMPOOL_ATTR_USED_MEM_CURRENT as USED,
        };
        Some(Self {
            reserved: attribute(RESERVED)?,
            used: attribute(USED)?,
        })
    }

    /// Reserved and not used: kept for reuse, so the driver counts it as taken.
    pub(crate) fn idle(self) -> u64 {
        self.reserved.saturating_sub(self.used)
    }
}

/// The parts of the Device memory an allocation can get. The expert cache's bytes are allocations
/// of the pool, so they are in the pool's used bytes and not in its idle ones: each part is a
/// different memory, and they add up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FreeMemory {
    pub(crate) driver_free: u64,
    pub(crate) pool: PoolBytes,
    /// What the expert cache gives back when an allocation fails.
    pub(crate) releasable: u64,
}

impl FreeMemory {
    /// A sum that overflows saturates, which is a figure too high, that only delays a refusal.
    pub(crate) fn total(self) -> u64 {
        self.driver_free
            .saturating_add(self.pool.idle())
            .saturating_add(self.releasable)
    }
}

/// Prompt tokens from which `moe-experts` hints the next layers' tables.
const LOOK_AHEAD_MIN_TOKENS: u64 = 64;
/// How many layers ahead of the one computing the tables are hinted. Four layers ahead, read
/// by background threads (loader d0a4db5), took the 4K prompt's experts from 23.8 to 25.8 s:
/// the storage (1 to 1.5 GB/s at random, deeper queues no faster) is the limit, and every
/// expert of a layer is read though a prompt uses four in five (run 46893787234).
const LOOK_AHEAD_LAYERS: u64 = 2;
/// `coverage` before a prompt's first layer has run.
const NO_COVERAGE: u64 = u64::MAX;

/// The decoder layer a resource name belongs to (`...layers.17.moe...`).
pub(crate) fn layer_of(name: &str) -> Option<u64> {
    let start = name.find("layers.")? + "layers.".len();
    let digits: String = name[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

mod by_row;
mod prepared;
mod resident;

use resident::Resident;

pub struct CudaExecutor {
    kernels: Arc<CudaKernels>,
    device_id: DeviceId,
    /// This executor's own Provider name -- not always
    /// `provider::CUDA_PROVIDER_NAME`: a second `CudaProvider` instance
    /// bound to a different real GPU ordinal registers under its own
    /// distinct name (`add-real-second-gpu-cuda-provider`), and every
    /// binding/execution-id this executor produces must carry exactly that
    /// name, matching what actually registered its Device.
    provider_name: String,
    storage: Mutex<Resident>,
    observations: Mutex<Vec<KernelObservation>>,
    submitted: Mutex<BTreeMap<ProviderExecutionId, ProviderExecutionRequest>>,
    kernel_executions: Mutex<BTreeMap<ProviderExecutionId, KernelResult>>,
    resource_allocations: Mutex<BTreeMap<TensorResourceId, MemoryAllocationId>>,
    next_execution_ordinal: AtomicU64,
    /// Decode-step capture and replay (`capture-and-replay-cuda-graphs`).
    step_capture: Mutex<StepCaptureState>,
    /// Each tensor-parallel reduction's copy of a peer's partial sum, kept
    /// so that reducing allocates nothing after the first time.
    reduce_scratch: Mutex<BTreeMap<TensorResourceId, CudaDeviceBuffer>>,
    /// Each tensor-parallel reduction's page-locked stage, for GPUs without
    /// peer access.
    /// Page-locked stages of reductions without peer access, one per
    /// tensor and other GPU: a stage is never shared between two GPUs'
    /// copies, so one GPU's write cannot overtake another's pending read.
    reduce_stages: Mutex<BTreeMap<(TensorResourceId, DeviceId), crate::kernels::PinnedStage>>,
    /// A layer's routed experts, kept in the artifact and read by expert
    /// (`write_expert_table`), and the experts of them on the Device.
    expert_tables: Mutex<BTreeMap<TensorResourceId, Arc<ExpertTable>>>,
    expert_cache: Arc<Mutex<ExpertCache>>,
    /// The thread that serves the routed layers a decode step queues on this executor's stream
    /// (the Device's `routed_decode`, which `MAGNETAR_CUDA_ROUTED_DECODE=1` overrides), started by
    /// the first of them.
    routed: std::sync::OnceLock<Option<RoutedServer>>,
    /// Per Kernel name: the dispatches and the seconds they took, kept while
    /// nodes are synchronized (`MAGNETAR_CUDA_SYNC_NODES=1`: the host time of
    /// a dispatch is then its Device time).
    kernel_timings: Mutex<BTreeMap<String, (u64, f64)>>,
    /// The last layer `moe-experts` hinted from and the last layer whose tables were hinted
    /// (see [`Self::hint_following_layers`]).
    hinted: Mutex<Option<(u64, u64)>>,
    /// The percent of its experts the latest `moe-experts` call routed a token to
    /// ([`NO_COVERAGE`] at a prompt's first layer): what the adaptive look-ahead decides on.
    coverage: AtomicU64,
    /// The events around each node since the last resolution, in order
    /// (`MAGNETAR_CUDA_NODE_EVENTS=1`), and the Device time they resolved to.
    node_events: Mutex<Vec<(String, cudarc::driver::CudaEvent, cudarc::driver::CudaEvent)>>,
    device_timings: Mutex<BTreeMap<String, (u64, f64)>>,
    /// The compact weights (bfloat16, packed) the host forms of Qwen4-Exp's
    /// operators read, expanded once: a weight is not rewritten, and
    /// downloading and expanding it at every call cost more than the call.
    host_weights: Mutex<BTreeMap<TensorResourceId, HostTensor>>,
    /// The kernels prepared from external images (see `prepared`).
    prepared: Mutex<prepared::PreparedTable<prepared::PreparedKernel>>,
    /// Each module `prepare` loaded. One is unloaded when its last reference
    /// drops, so a test can tell which are still loaded.
    #[cfg(test)]
    prepared_modules: Mutex<Vec<std::sync::Weak<cudarc::driver::CudaModule>>>,
}

/// [`CudaExecutor::rope_attributes`], owning what [`CudaRope`] borrows.
struct RopeAttributes {
    base: f32,
    scale: f32,
    dimension: u64,
    head_count: u64,
    pairing: CudaRopePairing,
    frequency_scaling: Option<RopeBandedFrequencyScaling>,
    yarn: Option<RopeYarnFrequencyScaling>,
    rotated_pairs: Option<u64>,
}

impl RopeAttributes {
    fn as_cuda(&self) -> CudaRope<'_> {
        CudaRope {
            base: self.base,
            scale: self.scale,
            dimension: self.dimension,
            head_count: self.head_count,
            pairing: self.pairing,
            frequency_scaling: self.frequency_scaling.as_ref(),
            yarn: self.yarn.as_ref(),
            rotated_pairs: self.rotated_pairs,
        }
    }
}

/// The device address and length (in floats) of a resource's buffer, as a
/// step capture recorded it.
type CapturedResources = BTreeMap<TensorResourceId, (u64, usize)>;

#[derive(Default)]
struct StepCaptureState {
    /// What the capture in progress touched so far.
    recording: Option<CaptureRecording>,
    captures: BTreeMap<StepCaptureId, CapturedExecutorStep>,
    next_capture: u64,
}

/// What a step capture records besides its graph.
#[derive(Default)]
struct CaptureRecording {
    /// Every resource the captured work reads or writes.
    resources: CapturedResources,
    /// The token-id inputs of captured embedding lookups, with their table's
    /// vocabulary size: replayed ids are checked on the host.
    embedding_ids: BTreeMap<TensorResourceId, u64>,
    /// The positions inputs of captured by-row launches, with the positions
    /// captured: replayed ones are checked against them.
    positions: BTreeMap<TensorResourceId, Vec<u64>>,
    /// The sessions' stores that captured by-row launches fill.
    row_stores: CapturedRowStores,
    /// The count of [`Resident::changes`] at which every one of `resources`
    /// was last seen in place.
    in_place: Option<u64>,
    /// The stores of the last replay over others.
    placed: Option<by_row::PlacedReplay>,
    /// One reference per captured launch of a prepared kernel: its module
    /// stays loaded while the graph exists.
    prepared: Vec<Arc<prepared::PreparedKernel>>,
}

impl CaptureRecording {
    /// Refuses a replay once a captured buffer is gone, moved or replaced.
    fn check_in_place(
        &mut self,
        storage: &Resident,
        kernels: &CudaKernels,
    ) -> Result<(), StepReplayError> {
        if self.in_place == Some(storage.changes()) {
            return Ok(());
        }
        for (resource, captured) in &self.resources {
            let current = storage.get(resource);
            if current.map(|buffer| (kernels.address(buffer), buffer.len())) != Some(*captured) {
                return Err(moved_storage(resource));
            }
        }
        self.in_place = Some(storage.changes());
        Ok(())
    }
}

fn moved_storage(resource: &TensorResourceId) -> StepReplayError {
    StepReplayError::Invalidated {
        reason: format!("resource '{resource}' no longer has its captured storage"),
    }
}

/// A GPU's part of a step captured into another GPU's graph
/// ([`CudaExecutor::join_step_capture`]).
pub struct JoinedStep {
    joined: crate::kernels::JoinedCapture,
    recording: CaptureRecording,
}

/// One captured step: its graph, and the exact buffers it reads and writes.
struct CapturedExecutorStep {
    step: CapturedStep,
    recording: CaptureRecording,
}

impl CudaExecutor {
    pub fn new(
        kernels: CudaKernels,
        device_id: DeviceId,
        provider_name: impl Into<String>,
    ) -> Self {
        kernels.set_pinned_account(crate::pinned_host::PinnedAccount::own(device_id.clone()));
        Self {
            kernels: Arc::new(kernels),
            device_id,
            provider_name: provider_name.into(),
            storage: Mutex::new(Resident::default()),
            observations: Mutex::new(Vec::new()),
            submitted: Mutex::new(BTreeMap::new()),
            kernel_executions: Mutex::new(BTreeMap::new()),
            resource_allocations: Mutex::new(BTreeMap::new()),
            next_execution_ordinal: AtomicU64::new(0),
            step_capture: Mutex::new(StepCaptureState::default()),
            reduce_scratch: Mutex::new(BTreeMap::new()),
            reduce_stages: Mutex::new(BTreeMap::new()),
            expert_tables: Mutex::new(BTreeMap::new()),
            expert_cache: Arc::new(Mutex::new(ExpertCache::default())),
            routed: std::sync::OnceLock::new(),
            kernel_timings: Mutex::new(BTreeMap::new()),
            hinted: Mutex::new(None),
            coverage: AtomicU64::new(NO_COVERAGE),
            node_events: Mutex::new(Vec::new()),
            device_timings: Mutex::new(BTreeMap::new()),
            host_weights: Mutex::new(BTreeMap::new()),
            prepared: Mutex::new(prepared::PreparedTable::default()),
            #[cfg(test)]
            prepared_modules: Mutex::default(),
        }
    }

    /// What has crossed between the host and this Device ([`HostTransfers`]
    /// says what is counted): a diagnostic, never part of the portable
    /// Provider contract.
    pub fn host_transfers(&self) -> HostTransfers {
        self.kernels.host_transfers()
    }

    /// What the cache of expert matrices did (`moe-experts` over expert
    /// tables): hits, misses, the bytes read and the memory it holds.
    pub fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.expert_cache.lock().unwrap().stats()
    }

    /// Admits into the expert arena the matrices of the ranking in force
    /// ([`crate::kernels::set_expert_seed`], else `MAGNETAR_CUDA_EXPERT_SEED`), the hottest pairs
    /// first and only into free slots, so nothing is evicted and a request's own lookups still
    /// decide what stays (`serve-expert-popularity-from-components`, task 4.1). A model's idle time
    /// is the time to call it, once its tables are loaded: the matrices are read and copied on the
    /// arena's own stream, and the Kernels wait for them at their next `moe-experts`. It is a
    /// hint, so the tokens do not depend on it. `None` when no ranking is set or this Device holds
    /// no expert table of a layer the ranking lists.
    pub fn seed_expert_cache(
        &self,
    ) -> Result<Option<crate::kernels::SeedReport>, crate::error::CudaError> {
        let Some(seed) = crate::kernels::current_seed() else {
            return Ok(None);
        };
        self.seed_expert_cache_with(&seed)
    }

    /// [`Self::seed_expert_cache`] with the ranking given: the explicit one in force, or the one
    /// the Runtime offered. Touches no process-wide state.
    ///
    /// Contract, by what the caller can rely on:
    /// - Order: the offer takes effect only for layers whose three tables are already written,
    ///   and returns `Ok(None)` when there is none. The Runtime offers after it has written every
    ///   table; an offer made earlier is dropped, not remembered.
    /// - Outcome: `Ok(None)` is "nothing seeded" whatever the reason (no tables, arena not
    ///   plannable, a capture in progress). A caller cannot tell a refusal from an empty offer.
    /// - Cost: the reads are synchronous on the calling thread, bounded by the arena's free
    ///   slots and not by time; `SeedReport::seconds` says what one offer cost.
    /// - Panics: the cache and table locks are taken with `unwrap`, so a poisoned lock panics
    ///   out of the offer; the Runtime contains a Provider panic as a refused hint.
    pub(crate) fn seed_expert_cache_with(
        &self,
        seed: &crate::kernels::ExpertSeed,
    ) -> Result<Option<crate::kernels::SeedReport>, crate::error::CudaError> {
        // The order the node's own path takes: the cache, then the tables.
        let mut cache = self.expert_cache.lock().unwrap();
        type Partial = [Option<(TensorResourceId, Arc<ExpertTable>)>; 3];
        let mut found: BTreeMap<u32, Partial> = BTreeMap::new();
        {
            let tables = self.expert_tables.lock().unwrap();
            cache.plan_arena(tables.values().map(|table| &**table));
            for (id, table) in tables.iter() {
                let name = id.as_str();
                let Some(layer) = layer_of(name).and_then(|layer| u32::try_from(layer).ok()) else {
                    continue;
                };
                let slot = if name.ends_with("experts_gate_proj") {
                    0
                } else if name.ends_with("experts_up_proj") {
                    1
                } else if name.ends_with("experts_down_proj") {
                    2
                } else {
                    continue;
                };
                found.entry(layer).or_default()[slot] = Some((id.clone(), table.clone()));
            }
        }
        let layers: BTreeMap<u32, crate::kernels::LayerTables> = found
            .into_iter()
            .filter_map(|(layer, [gate, up, down])| Some((layer, [gate?, up?, down?])))
            .collect();
        if layers.is_empty() {
            return Ok(None);
        }
        let report = cache.seed_by_rank(&self.kernels, seed, &layers)?;
        eprintln!(
            "expert seed: {} pairs of the ranking's {} ({} matrices, {:.2} GiB read) in {:.2} s; \
             left out: {} of other Devices, {} without a class, {} without a free slot, {} held",
            report.pairs,
            seed.len(),
            report.matrices,
            report.bytes_read as f64 / (1u64 << 30) as f64,
            report.seconds,
            report.other_device,
            report.unplanned,
            report.no_slot,
            report.held,
        );
        Ok(Some(report))
    }

    /// The time each Kernel took since the last
    /// [`Self::reset_kernel_timings`], as (name, dispatches, seconds) by
    /// decreasing time. Empty unless nodes are synchronized
    /// (`MAGNETAR_CUDA_SYNC_NODES=1`), which makes a dispatch's host time its
    /// Device time.
    ///
    /// The phases inside an operator follow, named `operator: phase` (they split
    /// the time of the operator's own row, and are not counted twice).
    pub fn kernel_timings(&self) -> Vec<(String, u64, f64)> {
        let mut timings: Vec<_> = self
            .kernel_timings
            .lock()
            .unwrap()
            .iter()
            .map(|(name, (count, seconds))| (name.clone(), *count, *seconds))
            .collect();
        timings.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut phases = self.kernels.phase_timings();
        phases.sort_by(|a, b| b.2.total_cmp(&a.2));
        timings.extend(phases);
        // The Device's time by node, from the events, named `device: kernel`.
        self.resolve_node_events();
        let mut device: Vec<_> = self
            .device_timings
            .lock()
            .unwrap()
            .iter()
            .map(|(name, (count, seconds))| (format!("device: {name}"), *count, *seconds))
            .collect();
        device.sort_by(|a, b| b.2.total_cmp(&a.2));
        timings.extend(device);
        timings
    }

    /// Waits for the Device and turns the events of the nodes run since the last call into
    /// the time of each node and of the gaps between them.
    fn resolve_node_events(&self) {
        let events = std::mem::take(&mut *self.node_events.lock().unwrap());
        if events.is_empty() {
            return;
        }
        if self.kernels.stream().synchronize().is_err() {
            return;
        }
        let mut timings = self.device_timings.lock().unwrap();
        let mut previous_end: Option<&cudarc::driver::CudaEvent> = None;
        for (name, start, end) in &events {
            if let Ok(milliseconds) = start.elapsed_ms(end) {
                let entry = timings.entry(name.clone()).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += f64::from(milliseconds) / 1e3;
            }
            if let Some(previous) = previous_end
                && let Ok(milliseconds) = previous.elapsed_ms(start)
            {
                let entry = timings
                    .entry("(gaps between nodes)".to_string())
                    .or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += f64::from(milliseconds.max(0.0)) / 1e3;
            }
            previous_end = Some(end);
        }
    }

    pub fn reset_kernel_timings(&self) {
        self.kernel_timings.lock().unwrap().clear();
        self.kernels.reset_phase_timings();
        self.node_events.lock().unwrap().clear();
        self.device_timings.lock().unwrap().clear();
    }

    /// Forgets the cache's counts, not its matrices.
    pub fn reset_expert_cache_stats(&self) {
        self.expert_cache.lock().unwrap().reset_stats();
    }

    /// What the allocation pool holds now.
    fn pool_bytes(&self) -> Option<PoolBytes> {
        let context = self.kernels.stream().context();
        context.bind_to_thread().ok()?;
        PoolBytes::read(|attribute| {
            let mut value = 0u64;
            // SAFETY: the default pool of this context's own Device, and
            // `value` is the `u64` these attributes are.
            unsafe {
                let pool =
                    cudarc::driver::result::device::get_default_mem_pool(context.cu_device())
                        .ok()?;
                cudarc::driver::result::mem_pool::get_attribute(
                    pool,
                    attribute,
                    (&mut value as *mut u64).cast(),
                )
                .ok()?;
            }
            Some(value)
        })
    }

    /// Gives the allocation pool's unused memory back to the driver when
    /// more than `slack` bytes of it are reserved and idle, once the stream
    /// has caught up (so every free has happened). The pool keeps the
    /// blocks Kernels allocate and free, in sizes that do not fit each other
    /// (a Kernel's large temporaries between thousands of small buffers):
    /// on the real export it reserved up to 3.5 GiB more than it used, until
    /// the Device had no block left for the next Kernel. Returns the bytes
    /// given back.
    fn trim_pool(&self, slack: u64) -> u64 {
        let Some(pool) = self.pool_bytes() else {
            return 0;
        };
        let PoolBytes { reserved, used } = pool;
        if pool.idle() <= slack || self.kernels.is_capturing() {
            return 0;
        }
        if self.kernels.stream().synchronize().is_err() {
            return 0;
        }
        let context = self.kernels.stream().context();
        // SAFETY: the default pool of this context's own Device.
        let trimmed = unsafe {
            cudarc::driver::result::device::get_default_mem_pool(context.cu_device())
                .and_then(|pool| cudarc::driver::result::mem_pool::trim_to(pool, used as usize))
        };
        if trimmed.is_err() {
            return 0;
        }
        let after = self.pool_bytes().map_or(reserved, |after| after.reserved);
        reserved.saturating_sub(after)
    }

    /// The Device memory an allocation can get, in bytes: what the driver reports free, the
    /// pool's idle memory and the expert cache's, which a failed allocation gives back
    /// ([`Self::relieve_memory`]). `None` when one of them cannot be read now: the Runtime refuses
    /// a prefill when the figure is below what it needs, and a part left out would make it too
    /// low and the refusal false.
    pub(crate) fn free_memory_bytes(&self) -> Option<u64> {
        self.free_memory().map(FreeMemory::total)
    }

    /// The parts of [`Self::free_memory_bytes`]. The cache's lock is only tried, as a running step
    /// holds it for as long as the step lasts and a query that waited for it would stall the
    /// caller; a lock a panic poisoned is not trusted either. The answer is unknown while a step
    /// is being captured, so that the query stays out of the capture.
    ///
    /// The stream is waited for first. A free is an operation of the stream, and CUDA does not say
    /// that the pool counts it before it has run, whereas the cache no longer counts what it
    /// released: read behind running work, those bytes could be in no part at all.
    ///
    /// The parts are read by separate calls, not atomically: the cache's bytes under its lock, the
    /// driver's free bytes (`cuMemGetInfo`), then the pool's reserved and used attributes, one call
    /// each. What another thread or process allocates or frees between them is counted once,
    /// twice or not at all: the figure is an estimate, for a refusal that is itself a lower bound.
    ///
    /// Whether `cuMemGetInfo` and the pool attribute queries are legal while another Device's
    /// stream is captured is not confirmed. NVIDIA's stream-capture page prohibits "potentially
    /// unsafe" calls from a thread while another thread has a global-mode capture under way, and
    /// does not list these two calls either way. The multi-GPU Provider therefore answers `None`
    /// while any member captures (`CudaMultiProvider::free_memory_bytes`, multi.rs).
    pub(crate) fn free_memory(&self) -> Option<FreeMemory> {
        if self.is_capturing() {
            return None;
        }
        let releasable = self.releasable_expert_bytes()?;
        self.kernels.stream().synchronize().ok()?;
        let (driver_free, _) = self.kernels.stream().context().mem_get_info().ok()?;
        Some(FreeMemory {
            driver_free: driver_free as u64,
            pool: self.pool_bytes()?,
            releasable,
        })
    }

    /// Whether a step is being captured on this Device.
    pub(crate) fn is_capturing(&self) -> bool {
        self.kernels.is_capturing()
    }

    /// The Kernels, for the tests that launch work or capture under the executor.
    #[cfg(test)]
    pub(crate) fn kernels(&self) -> &Arc<CudaKernels> {
        &self.kernels
    }

    /// The Device bytes the expert cache gives back under memory pressure, `None` while a step
    /// holds the cache.
    pub(crate) fn releasable_expert_bytes(&self) -> Option<u64> {
        let cache = self.expert_cache.try_lock().ok()?;
        Some(cache.releasable_bytes())
    }

    /// What the Device and its allocation pool hold, for the log: the memory
    /// free of the Device, and the pool's reserved and used bytes (memory the
    /// pool keeps for reuse is reserved and not used).
    fn device_memory_report(&self) -> String {
        let context = self.kernels.stream().context();
        let device = context
            .mem_get_info()
            .map_or("?".to_string(), |(free, total)| {
                format!(
                    "{:.2} GiB free of {:.2} GiB",
                    free as f64 / (1u64 << 30) as f64,
                    total as f64 / (1u64 << 30) as f64
                )
            });
        let gib = |bytes: u64| format!("{:.2}", bytes as f64 / (1u64 << 30) as f64);
        match self.pool_bytes() {
            Some(PoolBytes { reserved, used }) => format!(
                "{device}; pool reserves {} GiB, uses {} GiB",
                gib(reserved),
                gib(used)
            ),
            None => format!("{device}; pool unknown"),
        }
    }

    /// Gives memory back when the Device is out of memory, one step at a time (`next` is where
    /// the operation that failed stands, see [`relieve_in_turn`]): the allocation pool's idle
    /// memory, which costs the cache nothing; then the expert arena (the cache takes the memory
    /// that was free at its first miss, and a model's later allocations may need some of it),
    /// which is allocated again, smaller, at the next lookup; then the matrices of the formats
    /// the arena does not hold. `during` names the operation that failed, for the log. `true`
    /// when something was released.
    fn relieve_memory(&self, during: &str, next: &mut usize) -> bool {
        let device = format!("{during} [{}]", self.device_memory_report());
        let mut pool = || {
            let trimmed = self.trim_pool(0);
            if trimmed > 0 {
                eprintln!(
                    "memory: the Device ran out of memory during {device}; the allocation pool \
                     gave {:.0} MB of its idle memory back",
                    trimmed as f64 / 1e6
                );
            }
            trimmed > 0
        };
        let mut arena = || {
            let given = self.expert_cache.lock().unwrap().release_arena(&device) > 0;
            if given {
                // The arena's memory is freed on the stream: the pool hands it to the Device
                // once the stream is there.
                self.trim_pool(0);
            }
            given
        };
        let mut matrices = || self.expert_cache.lock().unwrap().release(0, &device) > 0;
        relieve_in_turn(next, &mut [&mut pool, &mut arena, &mut matrices])
    }

    /// `attempt`, run again each time something was given back (the pool's idle memory, then the
    /// expert arena, then the cache's matrices: [`Self::relieve_memory`]) when it failed for want
    /// of Device memory (`during` names it for the log).
    fn with_memory_relief<T, E>(
        &self,
        during: &str,
        attempt: impl FnMut() -> Result<T, E>,
        out_of_memory: impl Fn(&E) -> bool,
    ) -> Result<T, E> {
        let mut next = 0;
        retry_while_relieved(attempt, out_of_memory, || {
            self.relieve_memory(during, &mut next)
        })
    }

    /// Whether this executor computes `moe-experts` from expert tables:
    /// unless `MAGNETAR_CUDA_EXPERT_TABLES` is `0`, in which case Model
    /// Loading stages every expert tensor whole on the Device as before.
    fn expert_tables_enabled() -> bool {
        std::env::var("MAGNETAR_CUDA_EXPERT_TABLES").as_deref() != Ok("0")
    }

    /// The tables a `moe-experts` invocation reads as its gate, up and down
    /// experts, when all three are tables.
    fn moe_expert_tables(
        &self,
        invocation: &KernelInvocation,
    ) -> Option<[(TensorResourceId, Arc<ExpertTable>); 3]> {
        if invocation.kernel.name != "moe-experts" || !(5..=6).contains(&invocation.inputs.len()) {
            return None;
        }
        let tables = self.expert_tables.lock().unwrap();
        let pick = |index: usize| {
            let id = &invocation.inputs.get(index)?.resource.id;
            Some((id.clone(), tables.get(id)?.clone()))
        };
        Some([pick(2)?, pick(3)?, pick(4)?])
    }

    /// Stages whole, as Model Loading would have, the tables a form of
    /// `moe-experts` that is not read by expert needs (a GELU expert, a
    /// sigmoid router, a per-expert scale, experts on several Devices): they
    /// leave the tables and join the weights.
    fn materialize_expert_tables(
        &self,
        tables: &[(TensorResourceId, Arc<ExpertTable>)],
    ) -> Result<(), KernelError> {
        for (id, table) in tables {
            let whole = table
                .whole()
                .map_err(|reason| KernelError::KernelExecutionFailed { reason })?;
            let buffer = match self.kernels.upload_packed_weight(&whole) {
                Ok(buffer) => buffer,
                // A format with no Kernel here: the dequantized values.
                Err(_) => self
                    .kernels
                    .upload_weight(&whole.dequantize())
                    .map_err(KernelError::from)?,
            };
            self.storage.lock().unwrap().insert(id.clone(), buffer);
            self.expert_tables.lock().unwrap().remove(id);
            self.expert_cache.lock().unwrap().forget_table(id);
        }
        Ok(())
    }

    /// Stages whole every expert table `invocation` reads as a weight (its
    /// inputs from the third on). A `moe-experts` that does not read all of
    /// its gate, up and down experts from tables still reads some of them:
    /// Gemma 4's GGUF files restack the fused gate and up experts, so those
    /// are staged whole while the down experts, stored as they are, are a
    /// table. The Kernels read whole weights, so the tables join them.
    fn materialize_input_tables(&self, invocation: &KernelInvocation) -> Result<(), KernelError> {
        let held: Vec<(TensorResourceId, Arc<ExpertTable>)> = {
            let tables = self.expert_tables.lock().unwrap();
            if tables.is_empty() {
                return Ok(());
            }
            invocation
                .inputs
                .iter()
                .skip(2)
                .filter_map(|input| {
                    let id = &input.resource.id;
                    Some((id.clone(), tables.get(id)?.clone()))
                })
                .collect()
        };
        self.materialize_expert_tables(&held)
    }

    /// Hints the tables of the `LOOK_AHEAD_LAYERS` layers after `current`'s
    /// (every expert of them) to their mappings, so the storage and the page
    /// cache work while this layer computes. Over a 4K-token prompt every
    /// expert of every layer is read, 29 s of 87 s in run 46837749987, at 1 to
    /// 2 GB/s with the read starting only when the layer needed it. A layer is
    /// hinted once: the layers hinted by an earlier call (of the same prompt:
    /// the layer numbers only grow) are not hinted again.
    ///
    /// A prompt of 66 tokens uses a third of the experts and the hint reads all of them, the
    /// tables' 35.6 GB, 18.7 s at the drive's speed (run 48512819431): whether to hint is the
    /// look-ahead mode's call ([`crate::kernels::LookAhead`]), on the share of its experts the
    /// previous layer of this prompt used. Returns the tables it hinted and whether it held the
    /// hint back.
    fn hint_following_layers(
        &self,
        current: &TensorResourceId,
        experts: u64,
        tokens: u64,
    ) -> (u64, u64) {
        let Some(layer) = layer_of(current.as_str()) else {
            return (0, 0);
        };
        let target = layer + LOOK_AHEAD_LAYERS;
        let mode = self.kernels.look_ahead();
        let (hinted_through, wanted) = {
            let mut state = self.hinted.lock().unwrap();
            let (from, new_prompt) = match *state {
                // A layer before the last one is a new prompt.
                Some((last, hinted)) if layer >= last => (hinted.max(layer), false),
                _ => (layer, true),
            };
            if new_prompt {
                self.coverage.store(NO_COVERAGE, Ordering::Relaxed);
            }
            let previous = match self.coverage.load(Ordering::Relaxed) {
                NO_COVERAGE => None,
                percent => Some(percent),
            };
            let wanted = mode.hints(tokens, previous);
            // A layer whose hint is held back is not marked hinted: a later layer of the prompt
            // that uses most of its experts hints it.
            *state = Some((layer, if wanted { target.max(from) } else { from }));
            (from, wanted)
        };
        if target <= hinted_through {
            return (0, 0);
        }
        if !wanted {
            return (0, 1);
        }
        let all: Vec<u64> = (0..experts).collect();
        let mut hinted = 0;
        for (id, table) in self.expert_tables.lock().unwrap().iter() {
            if layer_of(id.as_str()).is_some_and(|other| other > hinted_through && other <= target)
            {
                table.prefetch(&all);
                hinted += 1;
            }
        }
        (hinted, 0)
    }

    /// `moe-experts` over expert tables, the plain form (SiLU experts, a
    /// softmax router over every expert, no per-expert scale): see
    /// [`CudaKernels::moe_experts_tables`].
    /// The experts of one `moe-experts` node over expert tables, resolved on the host: it reads
    /// the router's logits back, routes, makes the experts resident and launches them.
    fn moe_experts_on_the_host(
        &self,
        invocation: &KernelInvocation,
        tables: &[(TensorResourceId, Arc<ExpertTable>); 3],
        routing: magnetar_provider_api::MoeRouting,
    ) -> Result<CudaDeviceBuffer, KernelError> {
        let output = {
            let storage = self.storage.lock().unwrap();
            let input = |index: usize| {
                let id = Self::input_resource_id(invocation, index)?;
                storage
                    .get(id)
                    .ok_or_else(|| KernelError::KernelExecutionFailed {
                        reason: format!("no materialized data for input resource {id}"),
                    })
            };
            let h = input(0)?;
            let router_logits = input(1)?;
            // A prompt chooses most experts of every layer: the storage reads
            // the next layers' tables while this one computes. The hint comes
            // before the download of the router's logits: the download waits
            // for every node queued ahead of this one, the Device is busy for
            // all of that wait, and a hint made after it (84 ms a layer on a
            // 4K prompt, 4.0 s in all) left the Device idle for its whole time.
            let tokens = router_logits.shape.first().copied().unwrap_or(0);
            let prompt = tokens >= LOOK_AHEAD_MIN_TOKENS;
            let (hinted_tables, held_back) = if prompt {
                self.hint_following_layers(&tables[0].0, routing.experts, tokens)
            } else {
                (0, 0)
            };
            let experts = routing.experts;
            let mut cache = self.expert_cache.lock().unwrap();
            cache.note_look_ahead(hinted_tables, held_back);
            // The arena is planned from every table the Provider holds.
            cache.plan_arena(
                self.expert_tables
                    .lock()
                    .unwrap()
                    .values()
                    .map(|table| &**table),
            );
            let logits = if prompt && self.kernels.preload_enabled() {
                // The same wait is the host's time to load this layer's experts: it reads them
                // out of the loader's buffers while the Device runs what is queued before the
                // router's logits (see `ExpertCache::preload_layer`).
                let layer = [
                    (&tables[0].0, &*tables[0].1),
                    (&tables[1].0, &*tables[1].1),
                    (&tables[2].0, &*tables[2].1),
                ];
                let (logits, loaded, late) = std::thread::scope(|scope| {
                    let preloaded = &mut *cache;
                    let kernels = &self.kernels;
                    let loading = scope.spawn(move || preloaded.preload_layer(kernels, layer));
                    let logits = self.kernels.download(router_logits);
                    let waiting = std::time::Instant::now();
                    let loaded = loading.join();
                    (logits, loaded, waiting.elapsed())
                });
                let logits = logits.map_err(KernelError::from)?;
                match loaded {
                    Ok(Ok(_)) => cache.note_preload_late(late.as_secs_f64()),
                    Ok(Err(error)) => return Err(KernelError::from(error)),
                    Err(_) => {
                        return Err(KernelError::KernelExecutionFailed {
                            reason: "the thread loading the layer's experts panicked".into(),
                        });
                    }
                }
                logits
            } else {
                self.kernels
                    .download(router_logits)
                    .map_err(KernelError::from)?
            };
            let output = self
                .kernels
                .moe_experts_tables(
                    &mut cache,
                    h,
                    &logits,
                    [
                        (&tables[0].0, &*tables[0].1),
                        (&tables[1].0, &*tables[1].1),
                        (&tables[2].0, &*tables[2].1),
                    ],
                    routing,
                )
                .map_err(KernelError::from)?;
            // The share of the experts this layer's prompt used, for the next layer's hint.
            self.coverage.store(
                cache.last_selected().saturating_mul(100) / experts.max(1),
                Ordering::Relaxed,
            );
            output
        };
        Ok(output)
    }

    /// The routed-decode server of this executor, started by the first call, or `None` when
    /// the Device's `routed_decode` value (`MAGNETAR_CUDA_ROUTED_DECODE` overrides it) does not
    /// ask for it (or it could not start).
    fn routed_server(&self) -> Option<&RoutedServer> {
        self.routed
            .get_or_init(|| {
                if !self.kernels.tuned().routed_decode() {
                    return None;
                }
                match RoutedServer::start(Arc::clone(&self.kernels), Arc::clone(&self.expert_cache))
                {
                    Ok(server) => Some(server),
                    Err(error) => {
                        eprintln!("routed decode mode is off: {error}");
                        None
                    }
                }
            })
            .as_ref()
    }

    /// Turns the routed-decode mode on or off for this executor, ahead of its first `moe-experts`
    /// node (the Device's `routed_decode` value does so for each executor it is in force on): a
    /// test compares the two modes in one process. Ignored once the mode has been decided.
    pub fn set_routed_decode(&self, on: bool) {
        let server = on
            .then(|| {
                RoutedServer::start(Arc::clone(&self.kernels), Arc::clone(&self.expert_cache))
                    .map_err(|error| eprintln!("routed decode mode is off: {error}"))
                    .ok()
            })
            .flatten();
        let _ = self.routed.set(server);
    }

    /// Where the routed-decode server and the executor's node are, if the server runs.
    pub fn routed_server_debug(&self) -> Option<String> {
        self.routed
            .get()
            .and_then(Option::as_ref)
            .map(RoutedServer::debug_state)
    }

    /// What the routed-decode server did, if it runs.
    pub fn routed_server_stats(&self) -> Option<RoutedServerStats> {
        self.routed
            .get()
            .and_then(Option::as_ref)
            .map(RoutedServer::stats)
    }

    /// Waits for the routed layers queued on the stream to finish (the server thread serving
    /// them), without the cache's lock, and fails if one of its serves failed.
    fn drain_routed(&self) -> Result<(), KernelError> {
        let Some(server) = self.routed.get().and_then(Option::as_ref) else {
            return Ok(());
        };
        server
            .drain()
            .map_err(|reason| KernelError::KernelExecutionFailed { reason })
    }

    /// Waits for the routed layers queued on the stream with a bound, so that a wait for the host
    /// that never ends becomes a recorded failure and not a hang (the layers are let through, and
    /// whatever they computed is not read). `false` when the stream could not be brought to rest:
    /// a read of it would wait for ever.
    fn routed_stream_at_rest(&self) -> bool {
        self.routed
            .get()
            .and_then(Option::as_ref)
            .is_none_or(RoutedServer::wait_idle)
    }

    /// A serve of the routed layers that failed, left in place: a layer after it ran without
    /// some of the experts it chose, so whatever the stream computed since is not to be read.
    fn routed_failure(&self) -> Option<String> {
        self.routed
            .get()
            .and_then(Option::as_ref)
            .and_then(RoutedServer::failure)
    }

    /// One token's `moe-experts` queued on the stream as a routed layer: the Device routes and
    /// waits for the host thread to serve what the arena does not hold, and this call returns
    /// at once, with no read of the router's logits. `None` when the node is not one the Device
    /// routes (a prompt, formats the grouped Kernels do not run, no arena), or the mode is off.
    fn queue_routed_layer(
        &self,
        invocation: &KernelInvocation,
        tables: &[(TensorResourceId, Arc<ExpertTable>); 3],
        routing: magnetar_provider_api::MoeRouting,
    ) -> Result<Option<CudaDeviceBuffer>, KernelError> {
        use crate::kernels::RoutedQueue;
        let Some(server) = self.routed_server() else {
            return Ok(None);
        };
        server
            .check()
            .map_err(|reason| KernelError::KernelExecutionFailed { reason })?;
        if server.ended() {
            // The thread that serves the layers is gone: nothing queued would ever be served.
            return Ok(None);
        }
        // Before any lock the thread needs: it serves the layers the Device has reached while
        // this waits for it to pass them.
        server.note_executor(0, crate::routed_server::ExecutorPhase::Throttled);
        server
            .wait_for_room()
            .map_err(|reason| KernelError::KernelExecutionFailed { reason })?;
        if server.ended() {
            return Ok(None);
        }
        let storage = self.storage.lock().unwrap();
        let input = |index: usize| {
            let id = Self::input_resource_id(invocation, index)?;
            storage
                .get(id)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("no materialized data for input resource {id}"),
                })
        };
        let (h, logits) = (input(0)?, input(1)?);
        if logits.shape.first() != Some(&1) {
            return Ok(None);
        }
        let layer_at = server.register(tables, routing);
        let refs = [
            (&tables[0].0, &*tables[0].1),
            (&tables[1].0, &*tables[1].1),
            (&tables[2].0, &*tables[2].1),
        ];
        let ids = [&tables[0].0, &tables[1].0, &tables[2].0];
        for attempt in 0..2 {
            server.note_executor(layer_at, ExecutorPhase::Enqueueing);
            let mut cache = self.expert_cache.lock().unwrap();
            // The arena is planned from every table the Provider holds.
            cache.plan_arena(
                self.expert_tables
                    .lock()
                    .unwrap()
                    .values()
                    .map(|table| &**table),
            );
            match self
                .kernels
                .enqueue_routed_layer(
                    &mut cache,
                    h,
                    logits,
                    refs,
                    routing,
                    server.signal(),
                    layer_at,
                )
                .map_err(KernelError::from)?
            {
                RoutedQueue::Queued(output) => {
                    drop(cache);
                    server.note_executor(layer_at, ExecutorPhase::Queued);
                    server.queued();
                    return Ok(Some(*output));
                }
                RoutedQueue::Declined => return Ok(None),
                RoutedQueue::StaleTables if attempt == 0 => {
                    // Slot tables a prompt or a host-resolved layer changed: uploaded with
                    // nothing queued, since an upload ordered after the layers in flight would
                    // overwrite what the thread serves them.
                    drop(cache);
                    server.note_executor(layer_at, ExecutorPhase::Draining);
                    self.drain_routed()?;
                    server.note_executor(layer_at, ExecutorPhase::Preparing);
                    let mut cache = self.expert_cache.lock().unwrap();
                    self.kernels
                        .prepare_routed_tables(&mut cache, ids, routing.experts)
                        .map_err(KernelError::from)?;
                }
                RoutedQueue::StaleTables => return Ok(None),
            }
        }
        Ok(None)
    }

    fn run_moe_experts_tables(
        &self,
        invocation: &KernelInvocation,
        tables: &[(TensorResourceId, Arc<ExpertTable>); 3],
    ) -> Result<KernelResult, KernelError> {
        let integer = |name: &str| {
            Self::attribute_integer(&invocation.attributes, name)
                .filter(|value| *value > 0)
                .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                    attribute: name.into(),
                })
        };
        let routing = magnetar_provider_api::MoeRouting {
            experts: integer("experts")?,
            top_k: integer("top_k")?,
            normalize: Self::attribute_bool(&invocation.attributes, "normalize_top_k", false),
        };
        let output = if let Some(output) = self.queue_routed_layer(invocation, tables, routing)? {
            output
        } else {
            // The host path below holds the cache's lock while it waits for the Device: whatever
            // is queued must be served first.
            self.drain_routed()?;
            self.moe_experts_on_the_host(invocation, tables, routing)?
        };
        let expected = invocation
            .outputs
            .first()
            .map(|output| output.resource.descriptor.shape.dimensions.clone());
        if expected.as_deref() != Some(&output.shape[..]) {
            return Err(KernelError::KernelExecutionFailed {
                reason: "moe-experts output descriptor does not match computed shape".into(),
            });
        }
        let mut result = KernelResult::success(invocation.id.clone());
        let descriptor = self.store_output(invocation, 0, output)?;
        result
            .output_readiness
            .insert(descriptor.id.to_string(), true);
        result.updated_resources.push(descriptor);
        Ok(result)
    }

    fn step_capture_error(
        &self,
        phase: ProviderExecutionPhase,
        detail: String,
    ) -> ProviderExecutionError {
        ProviderExecutionError::new(
            ProviderExecutionErrorCode::ExecutionFailed,
            phase,
            self.provider_binding(),
            Some(self.device_binding()),
            detail,
        )
    }

    /// Captures this executor's steps without restricting the rest of the
    /// thread, for a caller capturing several GPUs from one thread.
    pub fn set_concurrent_capture(&self, concurrent: bool) {
        self.kernels.set_relaxed_capture(concurrent);
    }

    /// Allocates ahead what [`Self::begin_step_capture`] needs: a caller
    /// opening several GPUs' captures from one thread prepares every one of
    /// them before beginning any.
    pub fn prepare_step_capture(&self) -> Result<(), ProviderExecutionError> {
        self.kernels.prepare_capture().map_err(|error| {
            self.step_capture_error(ProviderExecutionPhase::Submit, error.to_string())
        })
    }

    /// See [`ProviderExecutionApi::begin_step_capture`]: the invocations up
    /// to [`Self::end_step_capture`] are captured into a CUDA graph instead
    /// of running.
    pub fn begin_step_capture(
        &self,
        request: &StepCaptureRequest,
    ) -> Result<(), ProviderExecutionError> {
        let mut state = self.step_capture.lock().unwrap();
        if state.recording.is_some() {
            return Err(self.step_capture_error(
                ProviderExecutionPhase::Submit,
                "a step capture is already in progress".into(),
            ));
        }
        self.kernels
            .begin_capture(request.advancing_attributes.iter().cloned().collect())
            .map_err(|error| {
                self.step_capture_error(ProviderExecutionPhase::Submit, error.to_string())
            })?;
        state.recording = Some(CaptureRecording::default());
        Ok(())
    }

    /// See [`ProviderExecutionApi::end_step_capture`]: instantiates the
    /// captured graph and runs it once, so the captured step's results are
    /// available.
    pub fn end_step_capture(&self) -> Result<StepCaptureId, ProviderExecutionError> {
        let mut state = self.step_capture.lock().unwrap();
        let Some(recording) = state.recording.take() else {
            return Err(self.step_capture_error(
                ProviderExecutionPhase::Complete,
                "no step capture is in progress".into(),
            ));
        };
        let complete = |error: CudaError| {
            self.step_capture_error(ProviderExecutionPhase::Complete, error.to_string())
        };
        let mut step = self.kernels.end_capture().map_err(complete)?;
        self.kernels
            .launch_captured(&mut step, 0)
            .map_err(complete)?;
        if step.has_embedding {
            self.kernels.check_embedding_flag().map_err(complete)?;
        }
        let id = StepCaptureId::new(format!(
            "{}:step-capture:{}",
            self.provider_name, state.next_capture
        ));
        state.next_capture += 1;
        state
            .captures
            .insert(id.clone(), CapturedExecutorStep { step, recording });
        Ok(id)
    }

    /// See [`ProviderExecutionApi::abort_step_capture`].
    pub fn abort_step_capture(&self) {
        self.step_capture.lock().unwrap().recording = None;
        self.kernels.abort_capture();
    }

    /// See [`ProviderExecutionApi::replay_step`].
    pub fn replay_step(
        &self,
        id: &StepCaptureId,
        offset: u64,
        inputs: Vec<(TensorResourceId, HostTensor)>,
    ) -> Result<(), StepReplayError> {
        let invalidated = |reason: String| StepReplayError::Invalidated { reason };
        let mut state = self.step_capture.lock().unwrap();
        let captured = state
            .captures
            .get_mut(id)
            .ok_or_else(|| invalidated(format!("no step capture '{id}'")))?;
        if offset > captured.step.max_offset {
            return Err(invalidated(format!(
                "offset {offset} leaves the captured bounds (at most {})",
                captured.step.max_offset
            )));
        }
        let mut storage = self.storage.lock().unwrap();
        (captured.recording).check_in_place(&storage, &self.kernels)?;
        self.check_replay_inputs(&captured.recording, &inputs)?;
        by_row::check_replayed_positions(&captured.recording.positions, offset, &inputs)
            .map_err(invalidated)?;
        self.write_replay_inputs(&mut storage, inputs)?;
        drop(storage);
        self.kernels
            .launch_captured(&mut captured.step, offset)
            .map_err(|error| self.replay_failed(error))
    }

    fn replay_failed(&self, error: CudaError) -> StepReplayError {
        StepReplayError::Failed(
            self.step_capture_error(ProviderExecutionPhase::Submit, error.to_string()),
        )
    }

    /// Refuses an input that the captured step did not read, or token ids
    /// outside their embedding table.
    fn check_replay_inputs(
        &self,
        recording: &CaptureRecording,
        inputs: &[(TensorResourceId, HostTensor)],
    ) -> Result<(), StepReplayError> {
        for (resource, tensor) in inputs {
            if !recording.resources.contains_key(resource) {
                return Err(StepReplayError::Invalidated {
                    reason: format!("input '{resource}' was not read by the captured step"),
                });
            }
            if let Some(&vocab) = recording.embedding_ids.get(resource)
                && tensor.data.iter().any(|&value| {
                    !(value >= 0.0 && value == value.floor() && (value as u64) < vocab)
                })
            {
                return Err(StepReplayError::Failed(self.step_capture_error(
                    ProviderExecutionPhase::Submit,
                    "embedding lookup id is not a valid in-range non-negative integer".into(),
                )));
            }
        }
        Ok(())
    }

    /// Writes inputs already checked into the buffers the captured step reads.
    fn write_replay_inputs(
        &self,
        storage: &mut Resident,
        inputs: Vec<(TensorResourceId, HostTensor)>,
    ) -> Result<(), StepReplayError> {
        for (resource, tensor) in inputs {
            storage
                .overwrite(&self.kernels, &resource, &tensor)
                .map_err(|error| self.replay_failed(error))?;
        }
        Ok(())
    }

    /// See [`ProviderExecutionApi::release_step_capture`].
    pub fn release_step_capture(&self, id: &StepCaptureId) {
        self.step_capture.lock().unwrap().captures.remove(id);
    }

    /// Records the buffers `invocation` read and wrote, while capturing.
    fn record_captured_resources(&self, invocation: &KernelInvocation) {
        if self.step_capture.lock().unwrap().recording.is_none() {
            return;
        }
        let (touched, embedding_ids, positions) = {
            let storage = self.storage.lock().unwrap();
            // An embedding lookup reads its table (input 0) and its ids
            // (input 1).
            let embedding_ids = match (
                invocation.kernel.name.as_str(),
                invocation.inputs.first(),
                invocation.inputs.get(1),
            ) {
                ("embedding", Some(table), Some(ids)) => storage
                    .get(&table.resource.id)
                    .and_then(|table| table.shape.first().copied())
                    .map(|vocab| (ids.resource.id.clone(), vocab)),
                _ => None,
            };
            let touched: Vec<(TensorResourceId, (u64, usize))> = invocation
                .inputs
                .iter()
                .chain(&invocation.outputs)
                .filter_map(|resource| {
                    let id = &resource.resource.id;
                    storage
                        .get(id)
                        .map(|buffer| (id.clone(), (self.kernels.address(buffer), buffer.len())))
                })
                .collect();
            // The invocation read them, so they parse; a capture reads no
            // positions but from the host copy.
            let positions = by_row::positions_input(&invocation.kernel.name)
                .and_then(|index| invocation.inputs.get(index))
                .and_then(|input| {
                    let id = &input.resource.id;
                    let values = storage.host_vector(id)?;
                    Some((
                        id.clone(),
                        values.iter().map(|&value| value as u64).collect(),
                    ))
                });
            (touched, embedding_ids, positions)
        };
        if let Some(recording) = self.step_capture.lock().unwrap().recording.as_mut() {
            recording.resources.extend(touched);
            recording.embedding_ids.extend(embedding_ids);
            recording.positions.extend(positions);
            recording.row_stores.capture(invocation);
        }
    }

    fn provider_binding(&self) -> ProviderBinding {
        ProviderBinding::new(self.provider_name.as_str())
    }

    fn device_binding(&self) -> DeviceBinding {
        DeviceBinding::new(self.device_id.clone())
    }

    /// What a Device allocation, copy or upload that failed is to the Runtime.
    /// A full Device has a code of its own: the Runtime then gives free memory
    /// back, or has the request wait for another to end, instead of failing it.
    fn device_failure(&self, what: &str, error: &CudaError) -> ProviderExecutionError {
        let code = match error.code {
            CudaErrorCode::OutOfDeviceMemory => ProviderExecutionErrorCode::OutOfMemory,
            _ => ProviderExecutionErrorCode::MaterializationFailed,
        };
        ProviderExecutionError::new(
            code,
            ProviderExecutionPhase::Submit,
            self.provider_binding(),
            Some(self.device_binding()),
            format!("{what}: {error}"),
        )
    }

    /// Uploads `tensor` into a fresh device allocation and stores it under
    /// `id`, replacing whatever this Provider previously held for `id` (its
    /// prior device allocation, if any, is freed when the replaced
    /// [`CudaDeviceBuffer`] drops). A real host-to-device crossing --
    /// callers that already have a same-Provider device-resident value
    /// should never reach this; see [`Self::write_tensor_value`].
    /// See [`ProviderExecutionApi::write_weight_tensor`]: a weight whose
    /// values are all bfloat16 values, or all F16 values, is stored compact
    /// ([`CudaKernels::upload_weight`]).
    pub fn write_weight_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), CudaError> {
        let buffer = self.with_memory_relief(
            "a weight upload",
            || self.kernels.upload_weight(&tensor),
            |error| error.code == CudaErrorCode::OutOfDeviceMemory,
        )?;
        self.host_weights.lock().unwrap().remove(&id);
        let mut storage = self.storage.lock().unwrap();
        storage.insert(id.clone(), buffer);
        storage.written_from_host(&id, &tensor);
        Ok(())
    }

    /// See [`ProviderExecutionApi::write_packed_weight_tensor`]: a `Q8_0`
    /// weight is stored packed ([`CudaKernels::upload_packed_weight`])
    /// unless [`crate::kernels::PACKED_WEIGHTS_ENV`] is `0`.
    pub fn write_packed_weight_tensor(
        &self,
        id: TensorResourceId,
        weight: &PackedWeight,
    ) -> Result<PackedWeightWrite, CudaError> {
        if std::env::var(crate::kernels::PACKED_WEIGHTS_ENV).as_deref() == Ok("0") {
            return Ok(PackedWeightWrite::Declined);
        }
        // `IQ1_M` has no kernel here yet: declined, the Runtime hands the
        // weight over dequantized (`Q2_0` is read as the `Q4_0` it expands to).
        if crate::kernels::has_no_packed_kernels(weight.format()) {
            return Ok(PackedWeightWrite::Declined);
        }
        let buffer = self.with_memory_relief(
            "a packed weight upload",
            || self.kernels.upload_packed_weight(weight),
            |error| error.code == CudaErrorCode::OutOfDeviceMemory,
        )?;
        self.host_weights.lock().unwrap().remove(&id);
        self.storage.lock().unwrap().insert(id, buffer);
        Ok(PackedWeightWrite::Stored)
    }

    /// The activations the weight under `id` is read with by a decode-step product over `rows`
    /// rows ([`CudaKernels::activation_precision`]); `None` when nothing is stored under `id`
    /// or the product is not reported there.
    pub fn stored_weight_activation_precision(
        &self,
        id: &TensorResourceId,
        rows: u64,
    ) -> Option<crate::kernels::ActivationPrecision> {
        let storage = self.storage.lock().unwrap();
        self.kernels.activation_precision(storage.get(id)?, rows)
    }

    pub fn write_tensor(&self, id: TensorResourceId, tensor: HostTensor) -> Result<(), CudaError> {
        let buffer = self.with_memory_relief(
            "a tensor upload",
            || self.kernels.upload(&tensor),
            |error| error.code == CudaErrorCode::OutOfDeviceMemory,
        )?;
        self.host_weights.lock().unwrap().remove(&id);
        let mut storage = self.storage.lock().unwrap();
        storage.insert(id.clone(), buffer);
        storage.written_from_host(&id, &tensor);
        Ok(())
    }

    /// Downloads `id`'s current device allocation to host-visible bytes. A
    /// real device-to-host crossing -- only reached when host bytes are
    /// genuinely requested (`TensorValue::into_host` at an actual
    /// materialization boundary), not on every Kernel invocation.
    pub fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        if !self.routed_stream_at_rest() {
            return None;
        }
        let storage = self.storage.lock().unwrap();
        let buffer = storage.get(id)?;
        let tensor = self.kernels.download(buffer).ok()?;
        self.without_failed_routed_layers(tensor)
    }

    /// `tensor` unless a routed layer's serve failed while the stream computed it (the download
    /// waited for the stream, so a failure of the last layer is recorded by now): an output
    /// computed with experts missing is not handed out. The reason stays for the next node.
    fn without_failed_routed_layers(&self, tensor: HostTensor) -> Option<HostTensor> {
        match self.routed_failure() {
            Some(reason) => {
                eprintln!("routed decode: an output was withheld, a serve failed: {reason}");
                None
            }
            None => Some(tensor),
        }
    }

    pub fn release_tensor(&self, id: &TensorResourceId) -> bool {
        self.host_weights.lock().unwrap().remove(id);
        self.storage.lock().unwrap().remove(id).is_some()
    }

    pub fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> bool {
        if let Some(allocation) = self.resource_allocations.lock().unwrap().remove(id) {
            let _ = memory.release(allocation);
        }
        self.release_tensor(id)
    }

    pub fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        let byte_size = tensor.data.len() as u64 * std::mem::size_of::<f32>() as u64;
        let allocation = memory.allocate(MemoryAllocationRequest::new(
            class,
            byte_size,
            MemoryPlacement::Device(self.device_binding()),
            owner,
        ))?;
        // Logical admission succeeded; now physically realize it. A real
        // device allocation can fail here (device OOM, driver error) in a
        // way host-resident storage never could -- roll the logical
        // admission back rather than leave the Memory Manager's ledger
        // claiming residency this Provider does not actually have.
        let buffer = match self.kernels.upload(&tensor) {
            Ok(buffer) => buffer,
            Err(error) => {
                let _ = memory.release(allocation.id);
                return Err(MemoryError::AllocationDenied {
                    reason: format!("CUDA device upload failed: {error}"),
                });
            }
        };
        let previous = self
            .resource_allocations
            .lock()
            .unwrap()
            .insert(id.clone(), allocation.id);
        if let Some(previous) = previous {
            let _ = memory.release(previous);
        }
        let mut storage = self.storage.lock().unwrap();
        storage.insert(id.clone(), buffer);
        storage.written_from_host(&id, &tensor);
        Ok(())
    }

    /// `Some(TensorValue::Opaque)` when `id` already has a live device
    /// allocation -- never downloads. Callers that need host bytes call
    /// [`Self::read_tensor`] (via `TensorValue::into_host`) explicitly.
    pub fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        if self.holds(id) {
            Some(TensorValue::Opaque)
        } else {
            None
        }
    }

    /// Whether this Provider holds `id`: a device allocation, or an expert
    /// table (kept in the artifact, read by expert).
    fn holds(&self, id: &TensorResourceId) -> bool {
        self.storage.lock().unwrap().contains_key(id)
            || self.expert_tables.lock().unwrap().contains_key(id)
    }

    /// See [`ProviderExecutionApi::resident_shape`]: the device allocation
    /// table already records each buffer's shape (`CudaDeviceBuffer.shape`),
    /// so this never touches the device itself, let alone downloads.
    pub fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        self.storage
            .lock()
            .unwrap()
            .get(id)
            .map(|buffer| buffer.shape.clone())
    }

    fn opaque_passthrough_error(&self, id: &TensorResourceId) -> ProviderExecutionError {
        ProviderExecutionError::new(
            ProviderExecutionErrorCode::MaterializationFailed,
            ProviderExecutionPhase::Submit,
            self.provider_binding(),
            Some(self.device_binding()),
            format!("no existing device allocation for opaque resource '{id}'"),
        )
    }

    pub fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        match value {
            TensorValue::Host(tensor) => self
                .write_tensor(id, tensor)
                .map_err(|error| self.device_failure("CUDA device upload failed", &error)),
            // This Provider already owns `id`'s data under its existing
            // device allocation (the same-Provider/Device passthrough
            // decision in `enable-device-resident-kernel-chaining`) -- an
            // `Opaque` write for a resource this table does not hold is
            // not a portable cross-Provider handle, it is a genuine
            // integrity failure.
            TensorValue::Opaque => {
                if self.holds(&id) {
                    Ok(())
                } else {
                    Err(self.opaque_passthrough_error(&id))
                }
            }
        }
    }

    /// See [`ProviderExecutionApi::write_zeroed_tensor`]: the zeros are set
    /// on the Device, replacing whatever this Provider held for `id`.
    /// See [`ProviderExecutionApi::write_zeroed_kv_store`]: a TurboQuant
    /// store of codes and norms (`turboquant-kv-history`), a bfloat16 one
    /// of two bytes a value or a `q8_0` or `q4_0` one of 34 or 18 bytes a 32
    /// values (`quantize-kv-history`), or an f32 one.
    pub fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
    ) -> Result<bool, ProviderExecutionError> {
        self.write_zeroed_kv_store_with_exact_head(id, shape, precision, head_dimension, 0)
    }

    /// See [`ProviderExecutionApi::write_zeroed_kv_store_with_exact_head`]:
    /// [`Self::write_zeroed_kv_store`] whose first `exact_rows` rows are
    /// kept exact in an f32 head (`keep-turboquant-kv-head-exact`).
    pub fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Result<bool, ProviderExecutionError> {
        let zeros = || match precision {
            KvStorePrecision::F32 => self.kernels.zeros(shape),
            KvStorePrecision::Bf16 => self.kernels.bf16_zeros(shape),
            KvStorePrecision::Q8_0 | KvStorePrecision::Q4_0 => {
                self.kernels
                    .kv_block_zeros(shape, precision, head_dimension)
            }
            _ => {
                self.kernels
                    .tq_zeros_with_exact_head(shape, precision, head_dimension, exact_rows)
            }
        };
        let buffer = self
            .with_memory_relief("a KV store", zeros, |error| {
                error.code == CudaErrorCode::OutOfDeviceMemory
            })
            .map_err(|error| {
                let what = format!("CUDA {} KV store allocation failed", precision.as_str());
                self.device_failure(&what, &error)
            })?;
        self.storage.lock().unwrap().insert(id.clone(), buffer);
        Ok(true)
    }

    pub fn write_zeroed_tensor(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
    ) -> Result<(), ProviderExecutionError> {
        let buffer = self
            .with_memory_relief(
                "a zeroed state",
                || self.kernels.zeros(shape),
                |error| error.code == CudaErrorCode::OutOfDeviceMemory,
            )
            .map_err(|error| self.device_failure("CUDA zeroed allocation failed", &error))?;
        self.storage.lock().unwrap().insert(id.clone(), buffer);
        Ok(())
    }

    pub fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        match value {
            TensorValue::Host(tensor) => self
                .write_tensor_admitted(memory, id, tensor, class, owner)
                .map_err(TensorValueAdmissionError::Memory),
            TensorValue::Opaque => {
                if self.holds(&id) {
                    Ok(())
                } else {
                    Err(TensorValueAdmissionError::Provider(
                        self.opaque_passthrough_error(&id),
                    ))
                }
            }
        }
    }

    /// See [`ProviderExecutionApi::copy_tensor_admitted`]: duplicates
    /// `from`'s current device-resident bytes to a fresh identity `to`, via
    /// a real device-to-device copy -- never downloading to host. Mirrors
    /// [`Self::write_tensor_admitted`]'s admit-then-write-with-rollback
    /// sequence, replacing (and releasing) whatever `to` previously held.
    pub fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        let cloned_buffer =
            {
                let storage = self.storage.lock().unwrap();
                let buffer = storage.get(from).ok_or_else(|| {
                    TensorValueAdmissionError::Provider(ProviderExecutionError::new(
                        ProviderExecutionErrorCode::MaterializationFailed,
                        ProviderExecutionPhase::Submit,
                        self.provider_binding(),
                        Some(self.device_binding()),
                        format!("copy_tensor_admitted: no existing device allocation for '{from}'"),
                    ))
                })?;
                self.kernels.clone_buffer(buffer).map_err(|error| {
                    TensorValueAdmissionError::Provider(self.device_failure(
                        "copy_tensor_admitted: device-to-device copy failed",
                        &error,
                    ))
                })?
            };
        let byte_size = cloned_buffer.held_bytes();
        let allocation = memory
            .allocate(MemoryAllocationRequest::new(
                class,
                byte_size,
                MemoryPlacement::Device(self.device_binding()),
                owner,
            ))
            .map_err(TensorValueAdmissionError::Memory)?;
        let previous = self
            .resource_allocations
            .lock()
            .unwrap()
            .insert(to.clone(), allocation.id);
        if let Some(previous) = previous {
            let _ = memory.release(previous);
        }
        self.storage.lock().unwrap().insert(to, cloned_buffer);
        Ok(allocation.id)
    }

    /// Waits for every operation queued on this executor's stream: a peer
    /// reading one of its buffers must not start before it is written.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        if !self.routed_stream_at_rest() {
            return Err(CudaError::new(
                CudaErrorCode::ExecutionFailed,
                self.routed_failure().unwrap_or_else(|| {
                    "the stream held by a routed layer could not be brought to rest".to_string()
                }),
            ));
        }
        self.kernels.stream().synchronize()?;
        match self.routed_failure() {
            Some(reason) => Err(CudaError::new(CudaErrorCode::ExecutionFailed, reason)),
            None => Ok(()),
        }
    }

    /// Copies `peer`'s current `id` into this executor's existing `id`
    /// buffer, in place (its device address unchanged, so a captured step
    /// reading it stays valid). `false`, copying nothing, when either side
    /// lacks a plain f32 buffer of the same length. The copy waits on
    /// `peer`'s stream, and can be captured.
    pub fn copy_from_peer_in_place(
        &self,
        peer: &CudaExecutor,
        id: &TensorResourceId,
    ) -> Result<bool, CudaError> {
        let peer_storage = peer.storage.lock().unwrap();
        let Some(source) = peer_storage.get(id) else {
            return Ok(false);
        };
        let mut storage = self.storage.lock().unwrap();
        let Some(destination) = storage.get_mut(id) else {
            return Ok(false);
        };
        if source.is_compact() || destination.is_compact() || source.len() != destination.len() {
            return Ok(false);
        }
        self.kernels
            .copy_from_peer(&peer.kernels, &source.slice, &mut destination.slice)?;
        Ok(true)
    }

    /// Adds `peer`'s `id` into this executor's `id`, in place (its device
    /// address unchanged): the reduction of a tensor-parallel partial sum.
    /// Both must be plain f32 buffers of the same shape. `peer`'s partial is
    /// first copied into a scratch buffer kept per `id`, so after the first
    /// time nothing allocates and the reduction can be captured. The copy
    /// waits on `peer`'s stream.
    pub fn accumulate_from_peer(
        &self,
        peer: &CudaExecutor,
        id: &TensorResourceId,
    ) -> Result<(), CudaError> {
        let missing = |side: &str| {
            CudaError::new(
                CudaErrorCode::ExecutionFailed,
                format!("cannot reduce '{id}': the {side} GPU holds no plain f32 buffer for it"),
            )
        };
        let peer_storage = peer.storage.lock().unwrap();
        let source = peer_storage.get(id).ok_or_else(|| missing("peer"))?;
        if source.is_compact() {
            return Err(missing("peer"));
        }
        if self.kernels.has_peer_access() {
            let mut storage = self.storage.lock().unwrap();
            let destination = storage.get_mut(id).ok_or_else(|| missing("reducing"))?;
            if destination.is_compact() {
                return Err(missing("reducing"));
            }
            return self
                .kernels
                .accumulate_from_peer(destination, &peer.kernels, source);
        }
        // Without peer access: `peer` stages its partial in page-locked
        // host memory, this GPU copies it into a scratch buffer and adds it,
        // all queued copies a capture records.
        let mut stages = self.reduce_stages.lock().unwrap();
        let stage = self.reduce_stage(&mut stages, id, peer.device_id(), source.len())?;
        peer.kernels.stage_out(&source.slice, stage)?;
        drop(peer_storage);
        self.kernels.follow(&peer.kernels)?;
        let mut storage = self.storage.lock().unwrap();
        let destination = storage.get_mut(id).ok_or_else(|| missing("reducing"))?;
        if destination.is_compact() {
            return Err(missing("reducing"));
        }
        let mut scratch = self.reduce_scratch.lock().unwrap();
        if !scratch
            .get(id)
            .is_some_and(|partial| partial.shape == destination.shape && !partial.is_compact())
        {
            scratch.insert(id.clone(), self.kernels.clone_buffer(destination)?);
        }
        let partial = scratch.get_mut(id).expect("inserted above");
        self.kernels.stage_in(stage, &mut partial.slice)?;
        self.kernels.accumulate(destination, partial)
    }

    /// This GPU's page-locked stage for `id` exchanged with `other`, made
    /// (or remade at a new size) on first use.
    fn reduce_stage<'s>(
        &self,
        stages: &'s mut BTreeMap<(TensorResourceId, DeviceId), crate::kernels::PinnedStage>,
        id: &TensorResourceId,
        other: &DeviceId,
        len: usize,
    ) -> Result<&'s crate::kernels::PinnedStage, CudaError> {
        let key = (id.clone(), other.clone());
        if !stages.get(&key).is_some_and(|stage| stage.len() == len) {
            stages.insert(
                key.clone(),
                crate::kernels::PinnedStage::new(&self.kernels, len)?,
            );
        }
        Ok(&stages[&key])
    }

    /// Copies `root`'s reduced `id` into this GPU's `id`, in place: the
    /// second half of a tensor-parallel reduction. With peer access, read
    /// directly; without, staged through `root`'s page-locked stage for
    /// `id`. Either way after `root`'s stream, and capturable.
    pub fn copy_reduced_from_peer(
        &self,
        root: &CudaExecutor,
        id: &TensorResourceId,
    ) -> Result<bool, CudaError> {
        if self.kernels.has_peer_access() {
            return self.copy_from_peer_in_place(root, id);
        }
        let root_storage = root.storage.lock().unwrap();
        let Some(source) = root_storage.get(id) else {
            return Ok(false);
        };
        let mut storage = self.storage.lock().unwrap();
        let Some(destination) = storage.get_mut(id) else {
            return Ok(false);
        };
        if source.is_compact() || destination.is_compact() || source.len() != destination.len() {
            return Ok(false);
        }
        // This GPU's own stage on `root`, made here when `root` reduced
        // over peer access and so staged nothing from it.
        let mut stages = root.reduce_stages.lock().unwrap();
        let stage = root.reduce_stage(&mut stages, id, self.device_id(), source.len())?;
        root.kernels.stage_out(&source.slice, stage)?;
        self.kernels.follow(&root.kernels)?;
        self.kernels.stage_in(stage, &mut destination.slice)?;
        Ok(true)
    }

    /// Lets this GPU read other GPUs' memory directly in reductions and
    /// copies (peer access enabled towards every other GPU).
    pub fn set_peer_access(&self, enabled: bool) {
        self.kernels.set_peer_access(enabled);
    }

    /// Joins `host`'s step capture, in progress, until
    /// [`Self::leave_step_capture`]: this GPU's work then belongs to
    /// `host`'s graph (a tensor-parallel step captured as one graph).
    pub fn join_step_capture(
        &self,
        host: &CudaExecutor,
        request: &StepCaptureRequest,
    ) -> Result<(), ProviderExecutionError> {
        let mut state = self.step_capture.lock().unwrap();
        if state.recording.is_some() {
            return Err(self.step_capture_error(
                ProviderExecutionPhase::Submit,
                "a step capture is already in progress".into(),
            ));
        }
        self.kernels
            .join_capture(
                &host.kernels,
                request.advancing_attributes.iter().cloned().collect(),
            )
            .map_err(|error| {
                self.step_capture_error(ProviderExecutionPhase::Submit, error.to_string())
            })?;
        state.recording = Some(CaptureRecording::default());
        Ok(())
    }

    /// Leaves `host`'s step capture; what replaying this GPU's part needs.
    pub fn leave_step_capture(
        &self,
        host: &CudaExecutor,
    ) -> Result<JoinedStep, ProviderExecutionError> {
        let recording = self.step_capture.lock().unwrap().recording.take();
        let left = self.kernels.leave_capture(&host.kernels);
        let (Some(recording), Ok(joined)) = (recording, left) else {
            return Err(self.step_capture_error(
                ProviderExecutionPhase::Complete,
                "this GPU's part of the step capture cannot be replayed".into(),
            ));
        };
        Ok(JoinedStep { joined, recording })
    }

    /// Abandons a joined step capture, rejoining `host`'s stream so that
    /// `host` can end its capture.
    pub fn abandon_joined_capture(&self, host: &CudaExecutor) {
        self.step_capture.lock().unwrap().recording = None;
        self.kernels.abandon_join(&host.kernels);
    }

    /// Discards any driver error recorded but not yet reported (after an
    /// abandoned capture), so the next call starts clean.
    pub fn clear_deferred_errors(&self) {
        let _ = self.kernels.take_deferred_error();
    }

    /// Readies this GPU's part of a replay of `host`'s graph: checks the
    /// captured buffers are still in place, writes `inputs` and the replay
    /// `offset`, and makes `host`'s stream wait for those writes.
    pub fn prepare_joined_replay(
        &self,
        step: &mut JoinedStep,
        offset: u64,
        inputs: Vec<(TensorResourceId, HostTensor)>,
        host: &CudaExecutor,
    ) -> Result<(), StepReplayError> {
        let invalidated = |reason: String| StepReplayError::Invalidated { reason };
        // The previous launch of `host`'s graph may still read this GPU's
        // inputs and offset: overwrite them only after it.
        self.kernels.follow(&host.kernels).map_err(|error| {
            StepReplayError::Failed(
                self.step_capture_error(ProviderExecutionPhase::Submit, error.to_string()),
            )
        })?;
        if offset > step.joined.max_offset {
            return Err(invalidated(format!(
                "offset {offset} leaves the captured bounds (at most {})",
                step.joined.max_offset
            )));
        }
        let mut storage = self.storage.lock().unwrap();
        (step.recording).check_in_place(&storage, &self.kernels)?;
        by_row::check_replayed_positions(&step.recording.positions, offset, &inputs)
            .map_err(invalidated)?;
        let failed = |error: CudaError| {
            StepReplayError::Failed(
                self.step_capture_error(ProviderExecutionPhase::Submit, error.to_string()),
            )
        };
        for (resource, tensor) in inputs {
            if !step.recording.resources.contains_key(&resource) {
                continue;
            }
            if let Some(&vocab) = step.recording.embedding_ids.get(&resource)
                && tensor.data.iter().any(|&value| {
                    !(value >= 0.0 && value == value.floor() && (value as u64) < vocab)
                })
            {
                return Err(StepReplayError::Failed(self.step_capture_error(
                    ProviderExecutionPhase::Submit,
                    "embedding lookup id is not a valid in-range non-negative integer".into(),
                )));
            }
            storage
                .overwrite(&self.kernels, &resource, &tensor)
                .map_err(failed)?;
        }
        drop(storage);
        self.kernels
            .write_joined_offset(&mut step.joined, offset, &host.kernels)
            .map_err(failed)
    }

    /// After `host` ran a graph this GPU joined for the first time, checks
    /// its embedding lookups' invalid-id flag.
    pub fn check_joined_embedding(
        &self,
        step: &JoinedStep,
        host: &CudaExecutor,
    ) -> Result<(), ProviderExecutionError> {
        if !step.joined.has_embedding {
            return Ok(());
        }
        let failed = |error: CudaError| {
            self.step_capture_error(ProviderExecutionPhase::Complete, error.to_string())
        };
        self.kernels.follow(&host.kernels).map_err(failed)?;
        self.kernels.check_embedding_flag().map_err(failed)
    }

    /// Makes this executor's stream wait, on the device, for everything
    /// queued on `peer`'s stream so far, without blocking the host.
    pub fn wait_for_peer(&self, peer: &CudaExecutor) -> Result<(), CudaError> {
        self.kernels.stream().join(peer.kernels.stream())?;
        Ok(())
    }

    /// This executor's stream capture status, for diagnostics.
    pub fn capture_status(&self) -> String {
        match self.kernels.stream().capture_status() {
            Ok(status) => format!("{status:?}"),
            Err(error) => format!("unknown ({error:?})"),
        }
    }

    /// This executor's Device.
    pub fn device_id(&self) -> &DeviceId {
        &self.device_id
    }

    /// The tuning values in force on this Device (`crate::tuning`).
    pub(crate) fn tuned(&self) -> crate::tuning::TunedValues {
        self.kernels.tuned()
    }

    /// Puts `values` in force on this Device (a multi-Device Provider hands its members the
    /// Runtime's values).
    pub(crate) fn set_tuned(&self, values: crate::tuning::TunedValues) {
        self.kernels.set_tuned(values);
    }

    /// Moves this Device into `budget`, the page-locked host memory budget its Provider's Devices
    /// share (a multi-Device Provider does it once, before anything is pinned).
    pub(crate) fn join_pinned_budget(&self, budget: &Arc<crate::pinned_host::PinnedBudget>) {
        self.kernels
            .set_pinned_account(crate::pinned_host::PinnedAccount::new(
                Arc::clone(budget),
                self.device_id.clone(),
            ));
    }

    /// This Device's Provider's page-locked host memory budget.
    pub(crate) fn pinned_budget(&self) -> Arc<crate::pinned_host::PinnedBudget> {
        Arc::clone(self.kernels.pinned_account().budget())
    }

    /// Copies `peer_id`'s current device allocation from `peer`'s own
    /// storage directly into this executor's own storage under `id`, via
    /// a real cross-context CUDA device-to-device copy
    /// (`CudaKernels::clone_buffer`'s own `CudaStream::memcpy_dtod`, which
    /// automatically takes the real `cuMemcpyPeerAsync` path whenever
    /// source and destination belong to different real CUDA contexts --
    /// see `crate::peer`'s own doc comment) -- never touching host
    /// memory, genuinely distinct from `write_tensor_value_admitted`'s
    /// explicit host-staged crossing every other cross-Device movement in
    /// this repository uses. Callers MUST have already confirmed real
    /// peer capability via `crate::peer::device_can_access_peer` and
    /// called `crate::peer::enable_peer_access` between the two Devices
    /// -- this method does not check or enable peer access itself
    /// (`multi-device-placement`'s "Peer Capability Is Explicit").
    pub fn copy_tensor_from_peer_admitted(
        &self,
        memory: &mut MemoryManager,
        peer: &CudaExecutor,
        peer_id: &TensorResourceId,
        id: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        let cloned_buffer = {
            let peer_storage = peer.storage.lock().unwrap();
            let buffer = peer_storage.get(peer_id).ok_or_else(|| {
                TensorValueAdmissionError::Provider(ProviderExecutionError::new(
                    ProviderExecutionErrorCode::MaterializationFailed,
                    ProviderExecutionPhase::Submit,
                    self.provider_binding(),
                    Some(self.device_binding()),
                    format!(
                        "copy_tensor_from_peer_admitted: no existing device allocation for \
                         '{peer_id}' on the peer Device"
                    ),
                ))
            })?;
            self.kernels.clone_buffer(buffer).map_err(|error| {
                TensorValueAdmissionError::Provider(self.device_failure(
                    "copy_tensor_from_peer_admitted: real peer device-to-device copy failed",
                    &error,
                ))
            })?
        };
        let byte_size = cloned_buffer.held_bytes();
        let allocation = memory
            .allocate(MemoryAllocationRequest::new(
                class,
                byte_size,
                MemoryPlacement::Device(self.device_binding()),
                owner,
            ))
            .map_err(TensorValueAdmissionError::Memory)?;
        let previous = self
            .resource_allocations
            .lock()
            .unwrap()
            .insert(id.clone(), allocation.id);
        if let Some(previous) = previous {
            let _ = memory.release(previous);
        }
        self.storage.lock().unwrap().insert(id, cloned_buffer);
        Ok(allocation.id)
    }

    /// The most recent Kernel observations, oldest first, at most
    /// `KERNEL_OBSERVATION_LOG_CAPACITY` of them.
    pub fn observations(&self) -> Vec<KernelObservation> {
        let observations = self.observations.lock().unwrap();
        let start = observations
            .len()
            .saturating_sub(KERNEL_OBSERVATION_LOG_CAPACITY);
        observations[start..].to_vec()
    }

    fn observe(&self, observation: KernelObservation) {
        let mut observations = self.observations.lock().unwrap();
        // Bounded like the Runtime's own observation logs: a resident model
        // records two observations per dispatched Kernel for as long as it
        // serves. Dropping the oldest half at twice the capacity keeps the
        // cost per observation amortized O(1).
        if observations.len() >= 2 * KERNEL_OBSERVATION_LOG_CAPACITY {
            observations.drain(..KERNEL_OBSERVATION_LOG_CAPACITY);
        }
        observations.push(observation);
    }

    fn next_provider_execution_id(&self, label: &str) -> ProviderExecutionId {
        let ordinal = self.next_execution_ordinal.fetch_add(1, Ordering::Relaxed);
        ProviderExecutionId::new(format!("{}:{label}:{ordinal}", self.provider_name))
    }

    fn input_resource_id(
        invocation: &KernelInvocation,
        index: usize,
    ) -> Result<&TensorResourceId, KernelError> {
        let resource =
            invocation
                .inputs
                .get(index)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("missing input at index {index}"),
                })?;
        Ok(&resource.resource.id)
    }

    fn store_output(
        &self,
        invocation: &KernelInvocation,
        index: usize,
        buffer: CudaDeviceBuffer,
    ) -> Result<magnetar_core::TensorResourceDescriptor, KernelError> {
        let resource =
            invocation
                .outputs
                .get(index)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("missing output at index {index}"),
                })?;
        self.storage
            .lock()
            .unwrap()
            .insert(resource.resource.id.clone(), buffer);
        Ok(resource.resource.clone())
    }

    /// The attributes of a `rope` or `rope-by-row` node but those that say
    /// where its rows are.
    fn rope_attributes(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
    ) -> Result<RopeAttributes, KernelError> {
        let base = Self::attribute_float(attributes, "base", 10000.0);
        let scale = Self::attribute_float(attributes, "scale", 1.0);
        let dimension = Self::attribute_integer(attributes, "dimension").ok_or_else(|| {
            KernelError::KernelAttributeUnsupported {
                attribute: "dimension".into(),
            }
        })?;
        // `make-first-native-cuda-hot-path-device-resident`:
        // absent means single-block, identical to this
        // Kernel's behavior before `head_count` existed.
        let head_count = Self::attribute_integer(attributes, "head_count").unwrap_or(1);
        // `fix-rope-rotation-pairing`: absent means
        // interleaved, this Kernel's behavior before the
        // attribute existed.
        let pairing = match attributes.get("rotation_pairing") {
            None => CudaRopePairing::Interleaved,
            Some(OperatorAttributeValue::String(value)) => CudaRopePairing::from_attribute(value)
                .ok_or_else(|| {
                KernelError::KernelAttributeUnsupported {
                    attribute: format!("rotation_pairing '{value}' is not implemented"),
                }
            })?,
            Some(_) => {
                return Err(KernelError::KernelAttributeUnsupported {
                    attribute: "rotation_pairing must be a string".into(),
                });
            }
        };
        // `express-latent-attention-forms`: YaRN first, the
        // banded scheme only when `frequency_scaling` names no
        // YaRN, as the Runtime reads them (the banded reader
        // refuses every other scheme, YaRN included).
        let yarn = RopeYarnFrequencyScaling::from_attributes(attributes)
            .map_err(|attribute| KernelError::KernelAttributeUnsupported { attribute })?;
        let frequency_scaling = match yarn {
            Some(_) => None,
            None => RopeBandedFrequencyScaling::from_attributes(attributes)
                .map_err(|attribute| KernelError::KernelAttributeUnsupported { attribute })?,
        };
        // `partial_rotary_factor`: only the first
        // floor(factor * dimension / 2) pairs rotate.
        let rotated_pairs = match attributes.get("partial_rotary_factor") {
            None => None,
            Some(OperatorAttributeValue::Float(factor)) if *factor > 0.0 && *factor <= 1.0 => {
                Some((*factor * dimension as f64 / 2.0).floor() as u64)
            }
            Some(other) => {
                return Err(KernelError::KernelAttributeUnsupported {
                    attribute: format!("partial_rotary_factor {other:?} must be a float in (0, 1]"),
                });
            }
        };
        Ok(RopeAttributes {
            base,
            scale,
            dimension,
            head_count,
            pairing,
            frequency_scaling,
            yarn,
            rotated_pairs,
        })
    }

    fn attribute_float(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
        default: f32,
    ) -> f32 {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Float(value)) => *value as f32,
            _ => default,
        }
    }

    /// A float attribute when present; any other value type is refused.
    fn attribute_float_opt(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
    ) -> Result<Option<f32>, KernelError> {
        match attributes.get(key) {
            None => Ok(None),
            Some(OperatorAttributeValue::Float(value)) => Ok(Some(*value as f32)),
            Some(other) => Err(KernelError::KernelAttributeUnsupported {
                attribute: format!("{key} {other:?} must be a float"),
            }),
        }
    }

    fn attribute_integer(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
    ) -> Option<u64> {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Integer(value)) if *value >= 0 => Some(*value as u64),
            _ => None,
        }
    }

    fn attribute_bool(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
        key: &str,
        default: bool,
    ) -> bool {
        match attributes.get(key) {
            Some(OperatorAttributeValue::Boolean(value)) => *value,
            _ => default,
        }
    }

    /// Executes one Runtime-created [`KernelInvocation`] against this
    /// Provider's advertised Kernel, dispatching to the matching
    /// [`CudaKernels`] method and recording its output in opaque host
    /// storage. Mirrors `providers/cpu::ReferenceCpuExecutor::execute_invocation`.
    pub fn execute_invocation(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
    ) -> KernelResult {
        self.observe(
            KernelObservation::new(KernelObservationKind::KernelDispatchStarted)
                .with_kernel(&invocation.kernel)
                .with_invocation(invocation.id.clone()),
        );
        if invocation.deadline_millis == Some(0) {
            let error = KernelError::KernelTimeout;
            self.observe(
                KernelObservation::new(KernelObservationKind::KernelTimeout)
                    .with_kernel(&invocation.kernel)
                    .with_invocation(invocation.id.clone()),
            );
            return KernelResult::failure(invocation.id.clone(), error);
        }
        match advertisement
            .validate_invocation(operator, invocation)
            .and_then(|()| self.run_invocation(invocation))
        {
            Ok(result) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelDispatchCompleted)
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone()),
                );
                result
            }
            Err(error) => {
                self.observe(
                    KernelObservation::new(KernelObservationKind::KernelDispatchFailed)
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone())
                        .with_redacted_metadata("error", error.id()),
                );
                KernelResult::failure(invocation.id.clone(), error)
            }
        }
    }

    /// `matmul` and `matmul-bias` accumulate in f32 only, like the CPU
    /// Providers; any other requested `accumulation_dtype` is rejected
    /// rather than silently computed in f32.
    fn require_f32_accumulation(
        attributes: &BTreeMap<String, OperatorAttributeValue>,
    ) -> Result<(), KernelError> {
        if let Some(OperatorAttributeValue::DType(dtype)) = attributes.get("accumulation_dtype")
            && *dtype != ComputeDType::Float32
        {
            return Err(KernelError::KernelDTypeUnsupported {
                dtype: format!("the CUDA Provider only accumulates in f32; requested {dtype:?}"),
            });
        }
        Ok(())
    }

    fn run_invocation(&self, invocation: &KernelInvocation) -> Result<KernelResult, KernelError> {
        let started = std::time::Instant::now();
        let events_failed =
            |error: cudarc::driver::DriverError| KernelError::KernelExecutionFailed {
                reason: format!(
                    "recording the events of {}: {error}",
                    invocation.kernel.name
                ),
            };
        let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let node_start = if record_node_events() && !self.kernels.is_capturing() {
            Some(
                self.kernels
                    .stream()
                    .record_event(timing)
                    .map_err(events_failed)?,
            )
        } else {
            None
        };
        let result = self.with_memory_relief(
            &format!("the {} node", invocation.kernel.name),
            || self.run_invocation_uncaptured(invocation),
            |error| matches!(error, KernelError::KernelOutOfDeviceMemory { .. }),
        );
        if result.is_ok() && invocation.kernel.name == "moe-experts" {
            // 512 MiB of idle reserve at most between two layers.
            self.trim_pool(512 << 20);
        }
        if result.is_ok() && trace_memory() {
            let name = invocation.kernel.name.as_str();
            if matches!(
                name,
                "gated-delta-mixer" | "moe-experts" | "ngram-ple" | "attention" | "embedding"
            ) {
                eprintln!(
                    "memory after the {name} node {}: {}",
                    invocation.id,
                    self.device_memory_report()
                );
            }
        }
        if let (Some(start), true) = (node_start, result.is_ok()) {
            let end = self
                .kernels
                .stream()
                .record_event(timing)
                .map_err(events_failed)?;
            self.node_events
                .lock()
                .unwrap()
                .push((invocation.kernel.name.clone(), start, end));
        }
        if result.is_ok() {
            self.record_captured_resources(invocation);
            // A diagnostic: the host time of each dispatch then covers its
            // Kernels' Device time (`MAGNETAR_CUDA_SYNC_NODES=1`), or is kept
            // as it is (`MAGNETAR_CUDA_HOST_TIMINGS=1`).
            if (synchronize_each_node() || record_host_timings()) && !self.kernels.is_capturing() {
                if synchronize_each_node() {
                    self.kernels.stream().synchronize().map_err(|error| {
                        KernelError::KernelExecutionFailed {
                            reason: format!(
                                "synchronizing after {}: {error}",
                                invocation.kernel.name
                            ),
                        }
                    })?;
                }
                let mut timings = self.kernel_timings.lock().unwrap();
                let entry = timings
                    .entry(invocation.kernel.name.clone())
                    .or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += started.elapsed().as_secs_f64();
            }
        }
        result
    }

    fn run_invocation_uncaptured(
        &self,
        invocation: &KernelInvocation,
    ) -> Result<KernelResult, KernelError> {
        self.expand_unsupported_compact_inputs(invocation)?;
        match invocation.kernel.name.as_str() {
            "kv-write" => return self.run_kv_write(invocation),
            "split" | "gated-delta-mixer" => return self.run_multi_output(invocation),
            name if HYPER_STREAM_OPERATORS.contains(&name) => {
                return self.run_hyper_stream(invocation);
            }
            _ => {}
        }
        if let Some(tables) = self.moe_expert_tables(invocation) {
            let attributes = &invocation.attributes;
            let top_k = Self::attribute_integer(attributes, "top_k").unwrap_or(0);
            let experts = Self::attribute_integer(attributes, "experts").unwrap_or(0);
            let silu = match attributes.get("activation") {
                None => true,
                Some(OperatorAttributeValue::String(name)) => name == "silu",
                Some(_) => false,
            };
            let plain = silu
                && invocation.inputs.len() == 5
                && magnetar_provider_api::operator_semantics::sigmoid_routing_from_attributes(
                    attributes, top_k,
                )
                .is_ok_and(|sigmoid| sigmoid.is_none())
                && magnetar_provider_api::moe_local_experts(attributes, experts) == (0, experts);
            if plain {
                return self.run_moe_experts_tables(invocation, &tables);
            }
            self.materialize_expert_tables(&tables)?;
        } else if invocation.kernel.name == "moe-experts" {
            // Some of the experts are tables and some are not.
            self.materialize_input_tables(invocation)?;
        }
        // The resource this invocation overwrites: its previous buffer is
        // dropped once the new output is stored anyway, so it is offered
        // to the Kernel as its output allocation (a fresh allocation and a
        // free per dispatched node otherwise). Never when the invocation
        // also reads that resource. A dispatch that fails before a Kernel
        // takes the buffer puts it back, so the resource keeps its value.
        let previous_output = invocation.outputs.first().and_then(|output| {
            let id = &output.resource.id;
            if invocation
                .inputs
                .iter()
                .any(|input| &input.resource.id == id)
            {
                return None;
            }
            let mut storage = self.storage.lock().unwrap();
            // A compact buffer has no f32 allocation to offer.
            if storage.get(id).is_none_or(CudaDeviceBuffer::is_compact) {
                return None;
            }
            let buffer = storage.remove(id)?;
            Some((id.clone(), buffer))
        });
        let (restore, offered_slice) = match previous_output {
            Some((id, buffer)) => (Some((id, buffer.shape)), Some(buffer.slice)),
            None => (None, None),
        };
        let offered = self.kernels.offer_output(offered_slice);
        let result = self.run_invocation_with_offer(invocation);
        if result.is_err()
            && let Some((id, shape)) = restore
            && let Some(slice) = offered.reclaim()
        {
            self.storage.lock().unwrap().insert(
                id,
                CudaDeviceBuffer {
                    slice,
                    shape,
                    bf16: None,
                    f16: None,
                    q8: None,
                    tq: None,
                    kv_blocks: None,
                },
            );
        }
        result
    }

    /// Stores as f32, for good, every compact input `invocation` reads
    /// through a Kernel argument that only reads f32: only the matmul
    /// family's `b` (input 1), the gated matmul's two weights (inputs 1 and
    /// 2) and the embedding lookup's table (input 0) read bfloat16 and F16
    /// weights (`execute-native-half-precision`). Other Operators list the
    /// compact inputs they take another way; none of them takes F16.
    fn expand_unsupported_compact_inputs(
        &self,
        invocation: &KernelInvocation,
    ) -> Result<(), KernelError> {
        let name = invocation.kernel.name.as_str();
        // A prepared kernel refuses a compact operand itself: its launch must
        // not cost the weight its compact form.
        if name.starts_with(prepared::NAME_PREFIX) {
            return Ok(());
        }
        let reads_f16 = |index: usize| match name {
            "matmul" | "matmul-bias" | "matmul-residual" => index == 1,
            "gated-matmul" => index == 1 || index == 2,
            "embedding" => index == 0,
            _ => false,
        };
        let reads_compact = |index: usize| match name {
            // The stacked expert weights: packed experts are read packed,
            // other compact ones expanded per call.
            "moe-experts" => index >= 2,
            // Compact KV stores (`turboquant-kv-history`,
            // `quantize-kv-history`): `kv-write` writes its store as it is
            // and attention reads K and V as they are or dequantizes them
            // for the call; neither is expanded for good.
            "kv-write" => index == 0,
            // Latent K and V's projections (`chunk-latent-prefills`) go
            // through the matmul, which reads them compact.
            "attention" => (1..=4).contains(&index),
            // The mixer's projection weights go through the matmul.
            "gated-delta-mixer" => matches!(index, 3..=6 | 11),
            // Qwen4-Exp's blocks download their inputs, compact ones
            // expanded for the call only.
            name if HYPER_STREAM_OPERATORS.contains(&name) => true,
            _ => reads_f16(index),
        };
        let mut storage = self.storage.lock().unwrap();
        for (index, input) in invocation.inputs.iter().enumerate() {
            let id = &input.resource.id;
            // A store `attention-by-row` writes and refuses unless f32:
            // expanding it would change its session's history for good.
            let written_store =
                name == "attention-by-row" && index >= ATTENTION_BY_ROW_LEADING_INPUTS;
            let reads = |buffer: &CudaDeviceBuffer| {
                written_store
                    || !buffer.is_compact()
                    || if buffer.is_f16() {
                        reads_f16(index)
                    } else {
                        reads_compact(index)
                    }
            };
            if storage.get(id).is_none_or(reads) {
                continue;
            }
            let expanded = self.kernels.expand(&storage[id]).map_err(|error| {
                KernelError::KernelExecutionFailed {
                    reason: format!(
                        "expanding compact input {index} of {}: {error}",
                        invocation.kernel.name
                    ),
                }
            })?;
            storage.insert(id.clone(), expanded);
        }
        Ok(())
    }

    /// `kv-write` (`append-kv-history-in-place`): writes the rows into the
    /// store's own device buffer in place when the output is the store, as
    /// it is for a KV history; otherwise into a copy stored under the output.
    fn run_kv_write(&self, invocation: &KernelInvocation) -> Result<KernelResult, KernelError> {
        let row_offset =
            Self::attribute_integer(&invocation.attributes, "row_offset").ok_or_else(|| {
                KernelError::KernelAttributeUnsupported {
                    attribute: "row_offset".into(),
                }
            })?;
        let store_id = Self::input_resource_id(invocation, 0)?;
        let rows_id = Self::input_resource_id(invocation, 1)?;
        let output =
            invocation
                .outputs
                .first()
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: "missing output at index 0".into(),
                })?;
        let mut storage = self.storage.lock().unwrap();
        let mut store = if output.resource.id == *store_id {
            storage.remove(store_id)
        } else {
            match storage.get(store_id) {
                Some(store) => Some(
                    self.kernels
                        .clone_buffer(store)
                        .map_err(KernelError::from)?,
                ),
                None => None,
            }
        }
        .ok_or_else(|| KernelError::KernelExecutionFailed {
            reason: format!("no materialized data for input resource {store_id}"),
        })?;
        let written = match storage.get(rows_id) {
            Some(rows) => self
                .kernels
                .kv_write(&mut store, rows, row_offset)
                .map_err(KernelError::from),
            None => Err(KernelError::KernelExecutionFailed {
                reason: format!("no materialized data for input resource {rows_id}"),
            }),
        };
        // The store goes back under its id either way: a failed write
        // leaves its previous rows.
        storage.insert(output.resource.id.clone(), store);
        written?;
        let mut result = KernelResult::success(invocation.id.clone());
        result
            .output_readiness
            .insert(output.resource.id.to_string(), true);
        result.updated_resources.push(output.resource.clone());
        Ok(result)
    }

    /// Qwen4-Exp's blocks (`support-qwen38-flash-next`: the gated residual
    /// and its variants, the feature repeat, the QSA selection and the
    /// n-gram embedding and PLE). The gated residual, its inject and the
    /// feature repeat run on the Device ([`Self::hyper_stream_on_device`]);
    /// the others through the shared semantics on the host: the inputs come
    /// down, the outputs go back up, right for a model whose streams are a
    /// few thousand values until a Kernel replaces them where a step spends
    /// its time. `MAGNETAR_CUDA_HOST_FORMS=1` runs all of them on the host
    /// (to compare). Outputs must be distinct from every input and from
    /// each other.
    fn run_hyper_stream(&self, invocation: &KernelInvocation) -> Result<KernelResult, KernelError> {
        let name = invocation.kernel.name.as_str();
        let outputs = &invocation.outputs;
        for (index, output) in outputs.iter().enumerate() {
            let id = &output.resource.id;
            if outputs[..index]
                .iter()
                .any(|other| &other.resource.id == id)
                || invocation
                    .inputs
                    .iter()
                    .any(|input| &input.resource.id == id)
            {
                return Err(KernelError::KernelExecutionFailed {
                    reason: format!("{name} outputs must be distinct from all inputs and outputs"),
                });
            }
        }
        let host_only = std::env::var("MAGNETAR_CUDA_HOST_FORMS").as_deref() == Ok("1");
        let computed = match (!host_only)
            .then(|| self.hyper_stream_on_device(invocation))
            .transpose()?
            .flatten()
        {
            Some(buffers) => buffers,
            None => self
                .hyper_stream_on_host(invocation)?
                .iter()
                .map(|tensor| self.kernels.upload(tensor).map_err(KernelError::from))
                .collect::<Result<Vec<_>, _>>()?,
        };
        if outputs.len() != computed.len()
            || outputs.iter().zip(&computed).any(|(resource, buffer)| {
                resource.resource.descriptor.shape.dimensions != buffer.shape
            })
        {
            return Err(KernelError::KernelExecutionFailed {
                reason: format!("{name} output descriptor does not match computed shape"),
            });
        }
        let mut result = KernelResult::success(invocation.id.clone());
        for (index, buffer) in computed.into_iter().enumerate() {
            let descriptor = self.store_output(invocation, index, buffer)?;
            result
                .output_readiness
                .insert(descriptor.id.to_string(), true);
            result.updated_resources.push(descriptor);
        }
        Ok(result)
    }

    /// The gated residual (`gated-residual`, `gated-residual-final`), its
    /// inject and the feature repeat on the Device, from the buffers where
    /// they are; `None` for the other Operators.
    fn hyper_stream_on_device(
        &self,
        invocation: &KernelInvocation,
    ) -> Result<Option<Vec<CudaDeviceBuffer>>, KernelError> {
        let name = invocation.kernel.name.as_str();
        if !matches!(
            name,
            "gated-residual"
                | "gated-residual-final"
                | "gated-residual-inject"
                | "repeat-features"
                | "ngram-ple"
                | "qsa-select"
        ) {
            return Ok(None);
        }
        let storage = self.storage.lock().unwrap();
        let input = |index: usize| {
            let id = Self::input_resource_id(invocation, index)?;
            storage
                .get(id)
                .ok_or_else(|| KernelError::KernelExecutionFailed {
                    reason: format!("no materialized data for input resource {id}"),
                })
        };
        let buffers = match name {
            "gated-residual" | "gated-residual-final" => {
                let config =
                    magnetar_provider_api::operator_semantics::gated_residual_from_attributes(
                        &invocation.attributes,
                    )
                    .map_err(KernelError::from)?;
                let expected = if name == "gated-residual" { 5 } else { 4 };
                if invocation.inputs.len() != expected {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: format!("{name} takes {expected} inputs"),
                    });
                }
                let (mixed, write) = self
                    .kernels
                    .gated_residual(
                        [input(0)?, input(1)?, input(2)?, input(3)?],
                        if expected == 5 { Some(input(4)?) } else { None },
                        config.hc_count as u64,
                        config.epsilon,
                        config.weight_offset,
                    )
                    .map_err(KernelError::from)?;
                std::iter::once(mixed).chain(write).collect()
            }
            "ngram-ple" => {
                let config = magnetar_provider_api::operator_semantics::ngram_ple_from_attributes(
                    &invocation.attributes,
                )
                .map_err(KernelError::from)?;
                if invocation.inputs.len() != 9 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "ngram-ple takes nine inputs".into(),
                    });
                }
                let [out, next] = self
                    .kernels
                    .ngram_ple(
                        [
                            input(0)?,
                            input(1)?,
                            input(2)?,
                            input(3)?,
                            input(4)?,
                            input(5)?,
                            input(6)?,
                            input(7)?,
                            input(8)?,
                        ],
                        crate::kernels::NgramPleGeometry {
                            hc: config.hc_count as u64,
                            epsilon: config.epsilon,
                            weight_offset: config.weight_offset,
                            conv_kernel: config.conv_kernel as u64,
                            conv_dilation: config.conv_dilation as u64,
                        },
                    )
                    .map_err(KernelError::from)?;
                vec![out, next]
            }
            "qsa-select" => {
                let config = magnetar_provider_api::operator_semantics::qsa_select_from_attributes(
                    &invocation.attributes,
                )
                .map_err(KernelError::from)?;
                if invocation.inputs.len() != 3 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "qsa-select takes three inputs".into(),
                    });
                }
                // More blocks than a block's shared memory holds: the host.
                match self
                    .kernels
                    .qsa_select([input(0)?, input(1)?, input(2)?], &config)
                    .map_err(KernelError::from)?
                {
                    Some(selection) => vec![selection],
                    None => return Ok(None),
                }
            }
            "gated-residual-inject" => {
                if invocation.inputs.len() != 3 {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "gated-residual-inject takes three inputs".into(),
                    });
                }
                vec![
                    self.kernels
                        .gated_residual_inject(input(0)?, input(1)?, input(2)?)
                        .map_err(KernelError::from)?,
                ]
            }
            _ => {
                let count = Self::attribute_integer(&invocation.attributes, "count")
                    .filter(|count| *count > 0)
                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                        attribute: "count".into(),
                    })?;
                vec![
                    self.kernels
                        .repeat_features(input(0)?, count)
                        .map_err(KernelError::from)?,
                ]
            }
        };
        Ok(Some(buffers))
    }

    /// The other Operators through the shared semantics on the host. A
    /// compact input is a weight: expanded once and kept on the host (taken
    /// out of the map for the call and put back after it, so nothing is
    /// copied); any other input is an activation, downloaded every time, as
    /// is `qsa-select`'s key history, whose compact store grows.
    fn hyper_stream_on_host(
        &self,
        invocation: &KernelInvocation,
    ) -> Result<Vec<HostTensor>, KernelError> {
        let name = invocation.kernel.name.as_str();
        let mut kept: Vec<bool> = Vec::new();
        let inputs = {
            let storage = self.storage.lock().unwrap();
            let mut host_weights = self.host_weights.lock().unwrap();
            invocation
                .inputs
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    let id = &input.resource.id;
                    let buffer =
                        storage
                            .get(id)
                            .ok_or_else(|| KernelError::KernelExecutionFailed {
                                reason: format!("no materialized data for input resource {id}"),
                            })?;
                    let history = name == "qsa-select" && index == 1;
                    let weight = buffer.is_compact() && !history;
                    kept.push(weight);
                    if weight && let Some(tensor) = host_weights.remove(id) {
                        return Ok(tensor);
                    }
                    self.kernels.download(buffer).map_err(KernelError::from)
                })
                .collect::<Result<Vec<_>, KernelError>>()?
        };
        let computed = magnetar_provider_api::operator_semantics::hyper_stream_operator(
            name,
            &inputs,
            &invocation.attributes,
        );
        // Put the weights back before anything else can fail.
        {
            let mut host_weights = self.host_weights.lock().unwrap();
            for ((input, tensor), weight) in invocation.inputs.iter().zip(inputs).zip(kept) {
                if weight {
                    host_weights.insert(input.resource.id.clone(), tensor);
                }
            }
        }
        computed.map_err(KernelError::from)
    }

    /// The Kernels with several outputs (`support-qwen38-flash-next`):
    /// Qwen3.5's per-head `split` and the `gated-delta-mixer`, whose second
    /// and third outputs are the next convolution and recurrent states.
    /// Outputs must be distinct from each other and from every input.
    fn run_multi_output(&self, invocation: &KernelInvocation) -> Result<KernelResult, KernelError> {
        let name = invocation.kernel.name.as_str();
        let expected = if name == "split" { 2 } else { 3 };
        let outputs = &invocation.outputs;
        if outputs.len() != expected {
            return Err(KernelError::KernelExecutionFailed {
                reason: format!("{name} requires exactly {expected} outputs"),
            });
        }
        for (index, output) in outputs.iter().enumerate() {
            let id = &output.resource.id;
            if outputs[..index]
                .iter()
                .any(|other| &other.resource.id == id)
                || invocation
                    .inputs
                    .iter()
                    .any(|input| &input.resource.id == id)
            {
                return Err(KernelError::KernelExecutionFailed {
                    reason: format!("{name} outputs must be distinct from all inputs and outputs"),
                });
            }
        }
        let computed: Vec<CudaDeviceBuffer> = {
            let storage = self.storage.lock().unwrap();
            let inputs = invocation
                .inputs
                .iter()
                .map(|input| {
                    let id = &input.resource.id;
                    storage
                        .get(id)
                        .ok_or_else(|| KernelError::KernelExecutionFailed {
                            reason: format!("no materialized data for input resource {id}"),
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            if name == "split" {
                let head_count = match invocation.attributes.get("head_count") {
                    None => 1,
                    Some(OperatorAttributeValue::Integer(value)) if *value > 0 => *value as u64,
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("split head_count {other:?}"),
                        });
                    }
                };
                let [input] = inputs[..] else {
                    return Err(KernelError::KernelExecutionFailed {
                        reason: "split requires exactly one input".into(),
                    });
                };
                self.kernels
                    .split_halves(input, head_count)
                    .map_err(KernelError::from)?
                    .into()
            } else {
                let config = magnetar_provider_api::gated_delta_mixer_from_attributes(
                    &invocation.attributes,
                )
                .map_err(KernelError::from)?;
                let geometry = GatedDeltaGeometry {
                    key_heads: config.key_heads as u64,
                    value_heads: config.value_heads as u64,
                    key_dim: config.key_dim as u64,
                    value_dim: config.value_dim as u64,
                    conv_kernel: config.conv_kernel as u64,
                    epsilon: config.epsilon,
                    sigmoid_gate: config.output_gate
                        == magnetar_provider_api::operator_semantics::MixerOutputGate::Sigmoid,
                    tiled_value_heads: config.value_head_order
                        == magnetar_provider_api::operator_semantics::ValueHeadOrder::Tiled,
                };
                self.kernels
                    .gated_delta_mixer(&inputs, geometry)
                    .map_err(KernelError::from)?
                    .into()
            }
        };
        if outputs
            .iter()
            .zip(&computed)
            .any(|(output, buffer)| output.resource.descriptor.shape.dimensions != buffer.shape)
        {
            return Err(KernelError::KernelExecutionFailed {
                reason: format!("{name} output descriptor does not match computed shape"),
            });
        }
        let mut result = KernelResult::success(invocation.id.clone());
        for (index, buffer) in computed.into_iter().enumerate() {
            let descriptor = self.store_output(invocation, index, buffer)?;
            result
                .output_readiness
                .insert(descriptor.id.to_string(), true);
            result.updated_resources.push(descriptor);
        }
        Ok(result)
    }

    fn run_invocation_with_offer(
        &self,
        invocation: &KernelInvocation,
    ) -> Result<KernelResult, KernelError> {
        let name = invocation.kernel.name.as_str();
        if name.starts_with(prepared::NAME_PREFIX) {
            return self.run_prepared(invocation);
        }
        // It writes its stores, so it cannot run under the shared borrow of
        // the buffers below.
        if name == "attention-by-row" {
            return self.run_attention_by_row(invocation);
        }
        let mut result = KernelResult::success(invocation.id.clone());
        // One storage lock for every input this invocation reads: each
        // `get(index)` borrows directly from the device allocation table
        // instead of downloading to host and re-uploading a fresh
        // per-invocation copy. The kernel call below returns a freshly
        // allocated, fully owned `CudaDeviceBuffer` that does not borrow
        // from `storage`, so the lock can drop as soon as the match arm
        // finishes.
        let output = {
            let storage = self.storage.lock().unwrap();
            let get = |index: usize| -> Result<&CudaDeviceBuffer, KernelError> {
                let id = Self::input_resource_id(invocation, index)?;
                storage
                    .get(id)
                    .ok_or_else(|| KernelError::KernelExecutionFailed {
                        reason: format!("no materialized data for input resource {id}"),
                    })
            };
            match name {
                "matmul" => {
                    let a = get(0)?;
                    let b = get(1)?;
                    let transpose_a =
                        Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                    let transpose_b =
                        Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                    Self::require_f32_accumulation(&invocation.attributes)?;
                    self.kernels
                        .matmul(a, b, transpose_a, transpose_b)
                        .map_err(KernelError::from)?
                }
                // The Runtime's fused `matmul(a, b) + bias` (`graph_fusion`).
                "matmul-bias" => {
                    let a = get(0)?;
                    let b = get(1)?;
                    let bias = get(2)?;
                    let transpose_a =
                        Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                    let transpose_b =
                        Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                    Self::require_f32_accumulation(&invocation.attributes)?;
                    self.kernels
                        .matmul_bias(a, b, bias, transpose_a, transpose_b)
                        .map_err(KernelError::from)?
                }
                // The Runtime's fused `residual + matmul(a, b)`.
                "matmul-residual" => {
                    let a = get(0)?;
                    let b = get(1)?;
                    let residual = get(2)?;
                    let transpose_a =
                        Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                    let transpose_b =
                        Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                    Self::require_f32_accumulation(&invocation.attributes)?;
                    self.kernels
                        .matmul_residual(a, b, residual, transpose_a, transpose_b)
                        .map_err(KernelError::from)?
                }
                // The Runtime's fused `silu(a x gate) * (a x up)`.
                "gated-matmul" => {
                    let transpose_a =
                        Self::attribute_bool(&invocation.attributes, "transpose_a", false);
                    let transpose_b =
                        Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                    Self::require_f32_accumulation(&invocation.attributes)?;
                    self.kernels
                        .gated_matmul(get(0)?, get(1)?, get(2)?, transpose_a, transpose_b)
                        .map_err(KernelError::from)?
                }
                // The Runtime's fused `silu(gate) * up`.
                "silu-mul" => self
                    .kernels
                    .silu_mul(get(0)?, get(1)?)
                    .map_err(KernelError::from)?,
                "embedding" => {
                    let table = get(0)?;
                    let ids = get(1)?;
                    let mut rows = self
                        .kernels
                        .embedding_lookup(table, ids)
                        .map_err(KernelError::from)?;
                    // `scale`: the gathered rows multiplied by it, in place.
                    if let Some(factor) =
                        Self::attribute_float_opt(&invocation.attributes, "scale")?
                    {
                        self.kernels
                            .scale_in_place(&mut rows, factor)
                            .map_err(KernelError::from)?;
                    }
                    rows
                }
                "rmsnorm" => {
                    let input = get(0)?;
                    // One input: a scale-less RMSNorm.
                    let weight = match invocation.inputs.len() {
                        1 => None,
                        _ => Some(get(1)?),
                    };
                    if let Some(OperatorAttributeValue::Boolean(with_scale)) =
                        invocation.attributes.get("with_scale")
                        && *with_scale != weight.is_some()
                    {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!(
                                "rmsnorm with_scale {with_scale} contradicts its {} input(s)",
                                invocation.inputs.len()
                            ),
                        });
                    }
                    let head = |name: &str| match invocation.attributes.get(name) {
                        None => Ok(None),
                        Some(OperatorAttributeValue::Integer(value)) if *value > 0 => {
                            Ok(Some(*value as u64))
                        }
                        Some(other) => Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!(
                                "rmsnorm {name} {other:?} must be a positive integer"
                            ),
                        }),
                    };
                    let heads = match (head("head_count")?, head("head_dimension")?) {
                        (Some(count), Some(dimension)) => Some((count, dimension)),
                        (None, None) => None,
                        _ => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: "rmsnorm head_count and head_dimension go together"
                                    .into(),
                            });
                        }
                    };
                    let epsilon = Self::attribute_float(&invocation.attributes, "epsilon", 1e-6);
                    // Zero-centered norms scale by `weight_offset + weight`
                    // (`support-qwen38-flash-next`).
                    let weight_offset = match invocation.attributes.get("weight_offset") {
                        None => 0.0,
                        Some(OperatorAttributeValue::Float(offset))
                            if offset.is_finite() && weight.is_some() =>
                        {
                            *offset as f32
                        }
                        Some(other) => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "rmsnorm weight_offset {other:?} (it needs a weight)"
                                ),
                            });
                        }
                    };
                    self.kernels
                        .rmsnorm_with(input, weight, epsilon, heads, weight_offset)
                        .map_err(KernelError::from)?
                }
                "rope" => {
                    let input = get(0)?;
                    if let Some(OperatorAttributeValue::String(mode)) =
                        invocation.attributes.get("position_mode")
                        && mode != "sequential"
                    {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("position_mode '{mode}' is not implemented"),
                        });
                    }
                    let position_offset = match invocation.attributes.get("position_offset") {
                        None => 0,
                        Some(OperatorAttributeValue::Integer(offset)) if *offset >= 0 => {
                            *offset as u64
                        }
                        Some(OperatorAttributeValue::Integer(offset)) => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!("position_offset {offset} must not be negative"),
                            });
                        }
                        Some(_) => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: "position_offset must be an integer".into(),
                            });
                        }
                    };
                    let form = Self::rope_attributes(&invocation.attributes)?;
                    let rope = form.as_cuda();
                    self.kernels
                        .rope_scaled(
                            input,
                            rope.base,
                            rope.scale,
                            rope.dimension,
                            position_offset,
                            rope.head_count,
                            rope.pairing,
                            rope.frequency_scaling,
                            rope.yarn,
                            rope.rotated_pairs,
                        )
                        .map_err(KernelError::from)?
                }
                // One position per row, each row a session's next token.
                "rope-by-row" => {
                    let input = get(0)?;
                    let positions = Self::input_resource_id(invocation, 1)?;
                    let rows = input.shape.first().copied().unwrap_or(0);
                    let positions = self.by_row_positions(&storage, positions, rows)?;
                    let form = Self::rope_attributes(&invocation.attributes)?;
                    self.kernels
                        .rope_by_row(input, &positions, &form.as_cuda())
                        .map_err(KernelError::from)?
                }
                "attention" => {
                    let q = get(0)?;
                    let k = get(1)?;
                    let v = get(2)?;
                    let head_count = Self::attribute_integer(&invocation.attributes, "head_count")
                        .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                            attribute: "head_count".into(),
                        })?;
                    let head_dimension =
                        Self::attribute_integer(&invocation.attributes, "head_dimension")
                            .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                                attribute: "head_dimension".into(),
                            })?;
                    let kv_head_count =
                        Self::attribute_integer(&invocation.attributes, "kv_head_count");
                    let window_size =
                        Self::attribute_integer(&invocation.attributes, "window_size");
                    let causal = Self::attribute_bool(&invocation.attributes, "causal", false);
                    if let Some(OperatorAttributeValue::String(mask_kind)) =
                        invocation.attributes.get("attention_mask_kind")
                    {
                        let expected_causal = match mask_kind.as_str() {
                            "causal" => true,
                            "bidirectional" => false,
                            other => {
                                return Err(KernelError::KernelAttributeUnsupported {
                                    attribute: format!(
                                        "attention_mask_kind '{other}' is not implemented"
                                    ),
                                });
                            }
                        };
                        if expected_causal != causal {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "attention_mask_kind '{mask_kind}' is inconsistent with causal={causal}"
                                ),
                            });
                        }
                    }
                    let key_count = Self::attribute_integer(&invocation.attributes, "key_count");
                    let scale = Self::attribute_float_opt(&invocation.attributes, "scale")?;
                    // `express-latent-attention-forms`: V rows of their
                    // own width.
                    let value_dimension = match invocation.attributes.get("value_head_dimension") {
                        None => None,
                        Some(OperatorAttributeValue::Integer(width)) if *width > 0 => {
                            Some(*width as u64)
                        }
                        Some(other) => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "value_head_dimension {other:?} must be a positive integer"
                                ),
                            });
                        }
                    };
                    // `cache-latent-attention-history`: V heads wider than
                    // the value.
                    let value_stride = match invocation.attributes.get("value_head_stride") {
                        None => None,
                        Some(OperatorAttributeValue::Integer(stride)) if *stride > 0 => {
                            Some(*stride as u64)
                        }
                        Some(other) => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "value_head_stride {other:?} must be a positive integer"
                                ),
                            });
                        }
                    };
                    // `chunk-latent-prefills`: latent K and V, expanded by
                    // the fourth and fifth inputs.
                    let latent_width = match invocation.attributes.get("latent_kv_width") {
                        None => None,
                        Some(OperatorAttributeValue::Integer(width)) if *width > 0 => {
                            Some(*width as u64)
                        }
                        Some(other) => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "latent_kv_width {other:?} must be a positive integer"
                                ),
                            });
                        }
                    };
                    // `token_selection`: the fourth input lists the key
                    // positions each query reads.
                    let token_selection =
                        Self::attribute_bool(&invocation.attributes, "token_selection", false);
                    if token_selection {
                        for unsupported in [
                            "latent_kv_width",
                            "value_head_dimension",
                            "value_head_stride",
                        ] {
                            if invocation.attributes.contains_key(unsupported) {
                                return Err(KernelError::KernelAttributeUnsupported {
                                    attribute: format!(
                                        "token_selection does not combine with {unsupported}"
                                    ),
                                });
                            }
                        }
                    }
                    if token_selection {
                        self.kernels.attention_selected(
                            q,
                            k,
                            v,
                            get(3)?,
                            head_count,
                            head_dimension,
                            kv_head_count,
                            window_size,
                            causal,
                            key_count,
                            scale,
                        )
                    } else {
                        match (latent_width, value_stride) {
                            (Some(latent_width), _) => self.kernels.attention_latent_kv(
                                [q, k, v],
                                [get(3)?, get(4)?],
                                latent_width,
                                [head_count, head_dimension],
                                value_dimension,
                                kv_head_count,
                                window_size,
                                causal,
                                key_count,
                                scale,
                            ),
                            (None, Some(stride)) => self.kernels.attention_strided_values(
                                q,
                                k,
                                v,
                                head_count,
                                head_dimension,
                                value_dimension,
                                stride,
                                kv_head_count,
                                window_size,
                                causal,
                                key_count,
                                scale,
                            ),
                            (None, None) => self.kernels.attention_valued(
                                q,
                                k,
                                v,
                                head_count,
                                head_dimension,
                                value_dimension,
                                kv_head_count,
                                window_size,
                                causal,
                                key_count,
                                scale,
                            ),
                        }
                    }
                    .map_err(KernelError::from)?
                }
                // `cache-latent-attention-history`.
                "batched-matmul" => {
                    let groups = Self::attribute_integer(&invocation.attributes, "group_count")
                        .filter(|groups| *groups > 0)
                        .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                            attribute: "group_count".into(),
                        })?;
                    let transpose_b =
                        Self::attribute_bool(&invocation.attributes, "transpose_b", false);
                    self.kernels
                        .batched_matmul(get(0)?, get(1)?, groups, transpose_b)
                        .map_err(KernelError::from)?
                }
                "softmax" => {
                    let input = get(0)?;
                    self.kernels
                        .softmax_rows(input)
                        .map_err(KernelError::from)?
                }
                "silu" => self.kernels.silu(get(0)?).map_err(KernelError::from)?,
                // The tanh approximation, the only one implemented.
                "gelu" => match invocation.attributes.get("approximate") {
                    None => self.kernels.gelu_tanh(get(0)?).map_err(KernelError::from)?,
                    Some(OperatorAttributeValue::String(value)) if value == "tanh" => {
                        self.kernels.gelu_tanh(get(0)?).map_err(KernelError::from)?
                    }
                    Some(other) => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("gelu approximate {other:?} is not implemented"),
                        });
                    }
                },
                "activation" => match invocation.attributes.get("kind") {
                    Some(OperatorAttributeValue::String(kind)) if kind == "sigmoid" => {
                        self.kernels.sigmoid(get(0)?).map_err(KernelError::from)?
                    }
                    Some(OperatorAttributeValue::String(kind)) if kind == "silu" => {
                        self.kernels.silu(get(0)?).map_err(KernelError::from)?
                    }
                    // `cap * tanh(x / cap)`.
                    Some(OperatorAttributeValue::String(kind)) if kind == "softcap" => {
                        let cap = Self::attribute_float_opt(&invocation.attributes, "cap")?
                            .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                                attribute: "softcap needs a cap".into(),
                            })?;
                        self.kernels
                            .softcap(get(0)?, cap)
                            .map_err(KernelError::from)?
                    }
                    // `x * factor`.
                    Some(OperatorAttributeValue::String(kind)) if kind == "scale" => {
                        let factor = Self::attribute_float_opt(&invocation.attributes, "factor")?
                            .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                            attribute: "scale needs a factor".into(),
                        })?;
                        self.kernels
                            .scale(get(0)?, factor)
                            .map_err(KernelError::from)?
                    }
                    other => {
                        return Err(KernelError::KernelAttributeUnsupported {
                            attribute: format!("activation kind {other:?} is not implemented"),
                        });
                    }
                },
                "row-scale" => self
                    .kernels
                    .row_scale(get(0)?, get(1)?)
                    .map_err(KernelError::from)?,
                // `execute-and-cache-moe-experts` F02.
                "moe-experts" => {
                    let integer = |name: &str| {
                        Self::attribute_integer(&invocation.attributes, name)
                            .filter(|value| *value > 0)
                            .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                                attribute: name.into(),
                            })
                    };
                    let routing = magnetar_provider_api::MoeRouting {
                        experts: integer("experts")?,
                        top_k: integer("top_k")?,
                        normalize: Self::attribute_bool(
                            &invocation.attributes,
                            "normalize_top_k",
                            false,
                        ),
                    };
                    let local = magnetar_provider_api::moe_local_experts(
                        &invocation.attributes,
                        routing.experts,
                    );
                    let gelu_tanh = match invocation.attributes.get("activation") {
                        None => false,
                        Some(OperatorAttributeValue::String(value)) if value == "silu" => false,
                        Some(OperatorAttributeValue::String(value)) if value == "gelu_tanh" => true,
                        Some(other) => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: format!(
                                    "moe-experts activation {other:?} is not implemented"
                                ),
                            });
                        }
                    };
                    let per_expert_scale = match invocation.inputs.len() {
                        6 => Some(get(5)?),
                        _ => None,
                    };
                    self.kernels
                        .moe_experts_with(
                            get(0)?,
                            get(1)?,
                            [get(2)?, get(3)?, get(4)?],
                            routing,
                            local,
                            CudaMoeOptions {
                                gelu_tanh,
                                per_expert_scale,
                            },
                        )
                        .map_err(KernelError::from)?
                }
                "add" => {
                    let a = get(0)?;
                    let b = get(1)?;
                    self.kernels.add(a, b).map_err(KernelError::from)?
                }
                "mul" => {
                    let a = get(0)?;
                    let b = get(1)?;
                    // A `[1]` second operand multiplies every element.
                    if b.shape.as_slice() == [1] && a.shape != b.shape {
                        self.kernels.mul_scalar(a, b).map_err(KernelError::from)?
                    } else {
                        self.kernels.mul(a, b).map_err(KernelError::from)?
                    }
                }
                "concat" => {
                    let a = get(0)?;
                    let b = get(1)?;
                    match magnetar_core::operator::concat_axis(&invocation.attributes) {
                        Some(ConcatAxis::Rows) => {
                            self.kernels.concat(a, b).map_err(KernelError::from)?
                        }
                        // `express-latent-attention-forms`: head by head.
                        Some(ConcatAxis::Heads) => {
                            let head_count =
                                Self::attribute_integer(&invocation.attributes, "head_count")
                                    .ok_or_else(|| KernelError::KernelAttributeUnsupported {
                                        attribute: "head_count".into(),
                                    })?;
                            let second_head_count = Self::attribute_integer(
                                &invocation.attributes,
                                "second_head_count",
                            )
                            .unwrap_or(head_count);
                            self.kernels
                                .concat_heads(a, b, head_count, second_head_count)
                                .map_err(KernelError::from)?
                        }
                        None => {
                            return Err(KernelError::KernelAttributeUnsupported {
                                attribute: "concat axis must be 'rows' or 'heads'".into(),
                            });
                        }
                    }
                }
                "residual-add" => {
                    let input = get(0)?;
                    let residual = get(1)?;
                    self.kernels
                        .residual_add(input, residual)
                        .map_err(KernelError::from)?
                }
                "add-half" | "mul-half" => {
                    // Genuine on-device half-precision compute -- real
                    // rounding, real `CudaHalfBuffer` bytes -- but the
                    // *resource* stays stored as `f32` in this table
                    // between invocations (Phase 3's deliberately narrower
                    // scope: dispatch/selection through the standard
                    // contract, not persistent half-precision residency;
                    // see `enable-native-cuda-half-precision-elementwise-
                    // compute`'s design.md Risks). A host round trip
                    // converts each side: this is real, verified compute,
                    // not a `f32`-labeled no-op, but it is not yet
                    // device-resident chaining like every other Kernel
                    // here.
                    let a = get(0)?;
                    let b = get(1)?;
                    let dtype =
                        half_dtype_from_descriptor(&invocation.inputs[0].resource.descriptor)?;
                    let a_host = self.kernels.download(a).map_err(KernelError::from)?;
                    let b_host = self.kernels.download(b).map_err(KernelError::from)?;
                    let a_half = self
                        .kernels
                        .upload_half(&a_host, dtype)
                        .map_err(KernelError::from)?;
                    let b_half = self
                        .kernels
                        .upload_half(&b_host, dtype)
                        .map_err(KernelError::from)?;
                    let result_half = if name == "add-half" {
                        self.kernels
                            .add_half(&a_half, &b_half)
                            .map_err(KernelError::from)?
                    } else {
                        self.kernels
                            .mul_half(&a_half, &b_half)
                            .map_err(KernelError::from)?
                    };
                    let result_host = self
                        .kernels
                        .download_half(&result_half)
                        .map_err(KernelError::from)?;
                    self.kernels
                        .upload(&result_host)
                        .map_err(KernelError::from)?
                }
                other => {
                    return Err(KernelError::KernelNotFound {
                        kernel: other.into(),
                    });
                }
            }
        };
        let descriptor = self.store_output(invocation, 0, output)?;
        result
            .output_readiness
            .insert(descriptor.id.to_string(), true);
        result.updated_resources.push(descriptor);
        Ok(result)
    }

    /// Admits every output's byte size through `memory` (with genuine
    /// [`MemoryPlacement::Device`] residency, unlike `ReferenceCpuProvider`'s
    /// `ProviderOwnedOpaque`) before executing, then records
    /// [`TensorResidency`] for whatever the invocation actually produced.
    /// Mirrors `providers/cpu::ReferenceCpuExecutor::execute_invocation_with_memory_manager`.
    pub fn execute_invocation_with_memory_manager(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> KernelResult {
        let provider = self.provider_binding();
        let mut admitted: Vec<(TensorResourceId, MemoryAllocationId)> =
            Vec::with_capacity(invocation.outputs.len());
        // Resource ids a caller already admitted before submission
        // (`MemoryManager::admit_kernel_output`,
        // `unify-provider-output-admission-and-residency`) -- this
        // Provider never self-admitted them (`resource_allocations` has no
        // entry), yet `memory` already has a residency record for them.
        // Honored as-is: no second, Provider-owned allocation, no
        // overwriting the caller's own residency/placement/ownership
        // choice.
        let mut preadmitted: std::collections::BTreeSet<TensorResourceId> =
            std::collections::BTreeSet::new();
        for output in &invocation.outputs {
            let resource = &output.resource;
            // Pre-admitted whenever the residency record names an
            // allocation other than the one this Provider tracks for the
            // id: the caller admitted it, or re-admitted it after this
            // Provider's own last write of the same id (an edge both
            // pre-admitted per step and explicitly written). Self-admitting
            // over it would overwrite the caller's residency record and
            // orphan the caller's allocation once per step
            // (`bound-memory-manager-bookkeeping`); instead the caller's
            // record stays authoritative and this Provider's stale
            // tracking entry for the id is dropped.
            let tracked = self
                .resource_allocations
                .lock()
                .unwrap()
                .get(&resource.id)
                .copied();
            let resident = memory
                .tensor_residency(&resource.id)
                .and_then(|residency| residency.allocation);
            if memory.tensor_residency(&resource.id).is_some() && resident != tracked {
                if let Some(stale) = self
                    .resource_allocations
                    .lock()
                    .unwrap()
                    .remove(&resource.id)
                {
                    let _ = memory.release(stale);
                }
                preadmitted.insert(resource.id.clone());
                continue;
            }
            let byte_size = match resource.descriptor.byte_size() {
                Ok(byte_size) => byte_size,
                Err(error) => {
                    for (_, allocation_id) in &admitted {
                        let _ = memory.release(*allocation_id);
                    }
                    return KernelResult::failure(
                        invocation.id.clone(),
                        KernelError::KernelExecutionFailed {
                            reason: format!(
                                "cannot admit output {}: invalid tensor descriptor ({error:?})",
                                resource.id
                            ),
                        },
                    );
                }
            };
            let request = MemoryAllocationRequest::new(
                MemoryAllocationClass::Tensor,
                byte_size,
                MemoryPlacement::Device(self.device_binding()),
                MemoryAllocationOwner::Provider(provider.clone()),
            )
            .with_affinity(resource.affinity.clone());
            match memory.allocate(request) {
                Ok(allocation) => admitted.push((resource.id.clone(), allocation.id)),
                Err(error) => {
                    self.observe(
                        KernelObservation::new(
                            KernelObservationKind::KernelMemoryFeasibilityFailed,
                        )
                        .with_kernel(&invocation.kernel)
                        .with_invocation(invocation.id.clone()),
                    );
                    for (_, allocation_id) in &admitted {
                        let _ = memory.release(*allocation_id);
                    }
                    return KernelResult::failure(
                        invocation.id.clone(),
                        KernelError::KernelExecutionFailed {
                            reason: format!(
                                "memory admission denied for output {}: {error:?}",
                                resource.id
                            ),
                        },
                    );
                }
            }
        }

        let result = self.execute_invocation(advertisement, operator, invocation);
        if result.status != KernelResultStatus::Succeeded {
            for (_, allocation_id) in &admitted {
                let _ = memory.release(*allocation_id);
            }
            return result;
        }
        for resource in &result.updated_resources {
            if preadmitted.contains(&resource.id) {
                // The caller's own residency record is already
                // authoritative -- do not overwrite it with a
                // Provider-chosen placement/affinity, and this Provider
                // does not own its lifecycle (no entry to add to
                // `resource_allocations`).
                continue;
            }
            let Some((_, allocation_id)) = admitted
                .iter()
                .find(|(resource_id, _)| *resource_id == resource.id)
                .map(|(resource_id, allocation_id)| (resource_id.clone(), *allocation_id))
            else {
                continue;
            };
            let _ = memory.record_tensor_residency(
                TensorResidency::new(
                    resource.id.clone(),
                    MemoryPlacement::Device(self.device_binding()),
                    resource.affinity.clone(),
                )
                .with_allocation(allocation_id),
            );
            // Replace-and-release whatever this same resource id's previous
            // Kernel invocation admitted, mirroring `write_tensor_admitted`'s
            // own pattern (`enable-device-resident-kernel-chaining`'s
            // discovered leak fix): a Kernel-internal output id (e.g.
            // `{operation_id}.out`) is stable across every generation step
            // that dispatches the same graph node, so without this, every
            // single node dispatch would admit a fresh `MemoryAllocationId`
            // that nothing ever releases -- an unbounded Memory Manager
            // ledger leak over a long-running session, even though the
            // underlying `CudaDeviceBuffer` itself does not physically leak
            // (`storage`'s `BTreeMap::insert` already drops the prior entry).
            let previous = self
                .resource_allocations
                .lock()
                .unwrap()
                .insert(resource.id.clone(), allocation_id);
            if let Some(previous) = previous {
                let _ = memory.release(previous);
            }
        }
        result
    }

    pub fn submit_kernel_invocation(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> ProviderExecutionHandle {
        let provider = self.provider_binding();
        let execution_id = self.next_provider_execution_id(invocation.id.as_str());
        let handle = ProviderExecutionHandle {
            id: execution_id.clone(),
            operation: ScheduledOperationId::new(
                self.next_execution_ordinal.load(Ordering::Relaxed),
            ),
            plan: ExecutionPlanId::new(invocation.id.as_str().to_string()),
            provider,
            device: Some(self.device_binding()),
        };
        let result = self.execute_invocation_with_memory_manager(
            advertisement,
            operator,
            invocation,
            memory,
        );
        self.kernel_executions
            .lock()
            .unwrap()
            .insert(execution_id, result);
        handle
    }

    pub fn complete_kernel_invocation(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.kernel_executions
            .lock()
            .unwrap()
            .remove(&handle.id)
            .ok_or_else(|| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::ExecutionFailed,
                    ProviderExecutionPhase::Complete,
                    handle.provider.clone(),
                    handle.device.clone(),
                    "no Kernel execution is associated with this handle: it was never \
                     submitted through submit_kernel_invocation, or has already been \
                     completed once",
                )
            })
    }
}

impl ProviderExpertPopularityApi for CudaExecutor {
    /// Seeds this Device's arena from the offer when `expert_priors` is on and no explicit ranking
    /// is in force; otherwise does nothing. A failure costs the hint only.
    fn offer_expert_ranking(&self, ranking: &ExpertRanking) -> Result<(), ProviderExecutionError> {
        let fail = |detail: String| {
            ProviderExecutionError::new(
                ProviderExecutionErrorCode::ExecutionFailed,
                ProviderExecutionPhase::Prepare,
                self.provider_binding(),
                Some(self.device_binding()),
                detail,
            )
        };
        let switch_on = self.kernels.tuned().expert_priors();
        let seed = crate::kernels::seed_for_offer(switch_on, ranking)
            .map_err(|error| fail(format!("the offered expert ranking is not usable: {error}")))?;
        if let Some(seed) = seed {
            self.seed_expert_cache_with(&seed)
                .map_err(|error| fail(format!("seeding the expert cache failed: {error}")))?;
        }
        Ok(())
    }
}

impl ProviderExecutionApi for CudaExecutor {
    /// Takes the quota into this Device's budget (the routed mode's shared words reserved first
    /// when it is on) and prints the load line of the values that size page-locked memory.
    fn apply_host_memory_quota(
        &self,
        quota: &magnetar_provider_api::HostMemoryQuota,
    ) -> Result<(), ProviderExecutionError> {
        let budget = self.pinned_budget();
        let tuned = self.kernels.tuned();
        let routed = crate::pinned_host::routed_decode_requested(&tuned);
        budget.apply(quota, routed).map_err(|detail| {
            ProviderExecutionError::new(
                ProviderExecutionErrorCode::MemoryPlanRejected,
                ProviderExecutionPhase::Prepare,
                self.provider_binding(),
                Some(self.device_binding()),
                detail,
            )
        })?;
        eprintln!("{}", crate::pinned_host::load_line(&budget, routed, &tuned));
        Ok(())
    }

    fn reported_pinned_host_bytes(&self) -> u64 {
        self.pinned_budget().pinned_total()
    }

    /// The sizes this Provider declares (`crate::tuning`); the counts, modes and switches follow.
    fn tuning_declarations(&self) -> Vec<magnetar_provider_api::ProviderTuningDeclaration> {
        crate::tuning::declarations()
    }

    /// Puts the Runtime's values in force on this Device, for the arena and the tier sized after
    /// this, and prints them with their sources.
    fn apply_tuning(
        &self,
        tuning: &magnetar_provider_api::ProviderTuning,
    ) -> Result<(), ProviderExecutionError> {
        let values = crate::tuning::TunedValues::from_runtime(tuning);
        eprintln!("{}", values.line());
        self.kernels.set_tuned(values);
        Ok(())
    }

    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        let handle = ProviderExecutionHandle::new(
            request.operation,
            request.plan.id.clone(),
            request.provider.clone(),
            request.device.clone(),
        );
        self.submitted
            .lock()
            .unwrap()
            .insert(handle.id.clone(), request);
        Ok(handle)
    }

    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        if !self.submitted.lock().unwrap().contains_key(&handle.id) {
            return Err(ProviderExecutionError::new(
                ProviderExecutionErrorCode::ExecutionFailed,
                ProviderExecutionPhase::Observe,
                handle.provider.clone(),
                handle.device.clone(),
                "no submission is associated with this handle: it was never submitted, \
                 or has already been completed and released",
            ));
        }
        Ok(ProviderExecutionStatus::new(
            handle.clone(),
            SchedulingState::Completed,
        ))
    }

    fn cancel(
        &self,
        _handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        // Synchronous per-call execution (design.md's "no async streams
        // yet" decision): by the time a caller could ask to cancel, the
        // kernel launch this baseline issued has already been submitted to
        // the CUDA stream and this call has already returned its result.
        Ok(ProviderCancellationOutcome::Unsupported)
    }

    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        self.submitted
            .lock()
            .unwrap()
            .remove(&handle.id)
            .ok_or_else(|| {
                ProviderExecutionError::new(
                    ProviderExecutionErrorCode::ExecutionFailed,
                    ProviderExecutionPhase::Complete,
                    handle.provider.clone(),
                    handle.device.clone(),
                    "no submission is associated with this handle: it was never \
                     submitted, or has already been completed once",
                )
            })?;
        Ok(ProviderExecutionResult::completed(
            handle.clone(),
            Vec::new(),
        ))
    }

    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.submitted.lock().unwrap().remove(&handle.id);
        Ok(())
    }

    fn submit_kernel(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        Ok(self.submit_kernel_invocation(advertisement, operator, invocation, memory))
    }

    fn complete_kernel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.complete_kernel_invocation(handle)
    }

    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        CudaExecutor::write_tensor(self, id, tensor)
            .map_err(|error| self.device_failure("CUDA device upload failed", &error))
    }

    fn write_packed_weight_tensor(
        &self,
        id: TensorResourceId,
        weight: PackedWeight,
    ) -> Result<PackedWeightWrite, ProviderExecutionError> {
        CudaExecutor::write_packed_weight_tensor(self, id, &weight)
            .map_err(|error| self.device_failure("CUDA packed weight upload failed", &error))
    }

    fn reads_expert_tables(&self) -> bool {
        Self::expert_tables_enabled()
    }

    fn write_expert_table(
        &self,
        id: TensorResourceId,
        table: ExpertTable,
    ) -> Result<ExpertTableWrite, ProviderExecutionError> {
        if !Self::expert_tables_enabled() {
            return Ok(ExpertTableWrite::Declined);
        }
        self.storage.lock().unwrap().remove(&id);
        self.expert_cache.lock().unwrap().forget_table(&id);
        self.expert_tables
            .lock()
            .unwrap()
            .insert(id, Arc::new(table));
        Ok(ExpertTableWrite::Stored)
    }

    fn write_weight_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        CudaExecutor::write_weight_tensor(self, id, tensor)
            .map_err(|error| self.device_failure("CUDA device upload failed", &error))
    }

    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        CudaExecutor::read_tensor(self, id)
    }

    /// Downloads only the requested rows (a prefill's last logits row).
    fn read_tensor_rows(
        &self,
        id: &TensorResourceId,
        first_row: u64,
        rows: u64,
    ) -> Option<HostTensor> {
        if !self.routed_stream_at_rest() {
            return None;
        }
        let storage = self.storage.lock().unwrap();
        let buffer = storage.get(id)?;
        match self.kernels.download_rows(buffer, first_row, rows) {
            Ok(Some(tensor)) => self.without_failed_routed_layers(tensor),
            // A compact or other-rank buffer: the whole tensor, sliced.
            Ok(None) => {
                let whole =
                    self.without_failed_routed_layers(self.kernels.download(buffer).ok()?)?;
                let [_, columns] = whole.shape[..] else {
                    return None;
                };
                let start = (first_row * columns) as usize;
                let end = ((first_row + rows) * columns) as usize;
                HostTensor::new([rows, columns], whole.data.get(start..end)?.to_vec()).ok()
            }
            Err(_) => None,
        }
    }

    /// The Device allocations of the buffer under `id`, and the f32 copy
    /// kept on the host once a host Operator read a compact weight.
    fn stored_weight_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        let device = self.storage.lock().unwrap().get(id)?.held_bytes();
        let host = self
            .host_weights
            .lock()
            .unwrap()
            .get(id)
            .map_or(0, |copy| std::mem::size_of_val(copy.data.as_slice()) as u64);
        Some(device + host)
    }

    fn release_tensor(&self, id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
        Ok(CudaExecutor::release_tensor(self, id))
    }

    fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> Result<bool, ProviderExecutionError> {
        Ok(CudaExecutor::release_admitted_tensor(self, memory, id))
    }

    fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        CudaExecutor::write_tensor_admitted(self, memory, resource_id, tensor, class, owner)
    }

    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        CudaExecutor::read_tensor_value(self, id)
    }

    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        CudaExecutor::resident_shape(self, id)
    }

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        CudaExecutor::write_tensor_value(self, id, value)
    }

    fn write_zeroed_tensor(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
    ) -> Result<bool, ProviderExecutionError> {
        CudaExecutor::write_zeroed_tensor(self, id, shape).map(|()| true)
    }

    fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
    ) -> Result<bool, ProviderExecutionError> {
        CudaExecutor::write_zeroed_kv_store(self, id, shape, precision, head_dimension)
    }

    fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Result<bool, ProviderExecutionError> {
        CudaExecutor::write_zeroed_kv_store_with_exact_head(
            self,
            id,
            shape,
            precision,
            head_dimension,
            exact_rows,
        )
    }

    fn kv_store_stored_bytes(
        &self,
        precision: KvStorePrecision,
        capacity: u64,
        width: u64,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Option<u64> {
        kv_store_bytes(precision, capacity, width, head_dimension, exact_rows)
    }

    fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        CudaExecutor::write_tensor_value_admitted(self, memory, resource_id, value, class, owner)
    }

    fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        CudaExecutor::copy_tensor_admitted(self, memory, from, to, class, owner)
    }

    fn observations(&self) -> Vec<KernelObservation> {
        CudaExecutor::observations(self)
    }

    fn supports_step_capture(&self) -> bool {
        true
    }

    fn begin_step_capture(
        &self,
        request: &StepCaptureRequest,
    ) -> Result<(), ProviderExecutionError> {
        CudaExecutor::begin_step_capture(self, request)
    }

    fn end_step_capture(&self) -> Result<StepCaptureId, ProviderExecutionError> {
        CudaExecutor::end_step_capture(self)
    }

    fn abort_step_capture(&self) {
        CudaExecutor::abort_step_capture(self)
    }

    fn replay_step(
        &self,
        id: &StepCaptureId,
        offset: u64,
        inputs: Vec<(TensorResourceId, HostTensor)>,
    ) -> Result<(), StepReplayError> {
        CudaExecutor::replay_step(self, id, offset, inputs)
    }

    fn replays_on_other_stores(&self) -> bool {
        true
    }

    // A replay launches the captured graph on the executor's stream. Reads and
    // selections copy from the Device behind it.
    fn replays_in_background(&self) -> bool {
        true
    }

    fn replay_step_on(
        &self,
        id: &StepCaptureId,
        inputs: Vec<(TensorResourceId, HostTensor)>,
        stores: &[(TensorResourceId, TensorResourceId)],
    ) -> Result<(), StepReplayError> {
        CudaExecutor::replay_step_on(self, id, inputs, stores)
    }

    fn release_step_capture(&self, id: &StepCaptureId) {
        CudaExecutor::release_step_capture(self, id)
    }

    /// Selects a plain greedy step's token on the Device: one reduction
    /// over the logits row and an 8-byte download instead of the row.
    fn select_greedy_column(
        &self,
        logits: &TensorResourceId,
        row: u64,
        excluded: &[std::ops::Range<u64>],
        temperature: f32,
    ) -> Option<u64> {
        let storage = self.storage.lock().unwrap();
        let buffer = storage.get(logits)?;
        self.kernels
            .greedy_select(buffer, row, excluded, temperature)
            .ok()
            .flatten()
    }

    /// Selects a sampling step's candidates on the Device: two passes over
    /// the logits row and a download of the few candidates instead of the
    /// row. [`crate::kernels::CudaKernels::select_rows`] says what it answers.
    fn select_sampling_candidates(
        &self,
        logits: &TensorResourceId,
        row: u64,
        request: &SamplingCandidateRequest,
    ) -> Option<SamplingCandidates> {
        let storage = self.storage.lock().unwrap();
        let buffer = storage.get(logits)?;
        self.kernels
            .sampling_candidates(buffer, row, request)
            .ok()
            .flatten()
    }

    /// Both for the rows of a pass: the Device is asked once.
    fn select_rows(
        &self,
        logits: &TensorResourceId,
        rows: &[(u64, RowSelectionRequest<'_>)],
    ) -> Vec<RowSelection> {
        let storage = self.storage.lock().unwrap();
        let Some(buffer) = storage.get(logits) else {
            return Vec::new();
        };
        let found = match self.kernels.select_rows(buffer, rows) {
            Ok(found) => found,
            // The rows before one that is refused have their answers.
            Err(_) => (rows.iter())
                .map_while(|row| self.kernels.select_rows(buffer, &[*row]).ok())
                .flatten()
                .collect(),
        };
        found.into_iter().map_while(|found| found).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::CudaProvider;
    use magnetar_graph::memory::MemoryManagerConfig;

    #[test]
    fn matmul_kernels_reject_any_accumulation_dtype_but_f32() {
        let with = |dtype| {
            BTreeMap::from([(
                "accumulation_dtype".to_string(),
                OperatorAttributeValue::DType(dtype),
            )])
        };
        assert!(CudaExecutor::require_f32_accumulation(&BTreeMap::new()).is_ok());
        assert!(CudaExecutor::require_f32_accumulation(&with(ComputeDType::Float32)).is_ok());
        for dtype in [
            ComputeDType::Float16,
            ComputeDType::BrainFloat16,
            ComputeDType::Float64,
        ] {
            assert!(matches!(
                CudaExecutor::require_f32_accumulation(&with(dtype)),
                Err(KernelError::KernelDTypeUnsupported { .. })
            ));
        }
    }

    fn executor_or_skip() -> Option<CudaExecutor> {
        let provider = CudaProvider::new();
        let context = provider.context()?;
        let kernels = CudaKernels::compile_and_load(&context).expect(
            "kernel compilation must succeed on a machine that already passed device discovery",
        );
        Some(CudaExecutor::new(
            kernels,
            DeviceId::new("test-device"),
            crate::provider::CUDA_PROVIDER_NAME,
        ))
    }

    #[test]
    fn repeated_write_release_cycles_do_not_grow_storage_unboundedly() {
        let Some(executor) = executor_or_skip() else {
            return;
        };
        // Simulates a multi-step generation run: each step writes a fresh
        // device-resident resource and releases the previous step's, the
        // same pattern `first_native_runtime.rs` follows for per-step
        // intermediate resources (`enable-device-resident-kernel-chaining`
        // task 2.9).
        for step in 0..50u32 {
            let id = TensorResourceId::new(format!("step-{step}"));
            let tensor = HostTensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]).unwrap();
            executor
                .write_tensor(id, tensor)
                .expect("upload must succeed");
            if step >= 1 {
                let previous = TensorResourceId::new(format!("step-{}", step - 1));
                assert!(
                    executor.release_tensor(&previous),
                    "previous step's resource must still be present to release"
                );
            }
            assert!(
                executor.storage.lock().unwrap().len() <= 2,
                "storage must not grow past the live window at step {step}"
            );
        }
    }

    #[test]
    fn a_host_copy_of_a_compact_weight_goes_with_the_weight() {
        let Some(executor) = executor_or_skip() else {
            crate::tests::no_device_skip("a_host_copy_of_a_compact_weight_goes_with_the_weight");
            return;
        };
        let id = TensorResourceId::new("weight");
        // Large enough to be stored compact, every value a bfloat16 one.
        let weight = HostTensor::new([256, 256], vec![0.5; 65_536]).unwrap();
        executor
            .write_weight_tensor(id.clone(), weight.clone())
            .unwrap();
        let held = || ProviderExecutionApi::stored_weight_bytes(&executor, &id);
        assert_eq!(held(), Some(65_536 * 2 + 4));
        // As `hyper_stream_on_host` keeps it.
        executor
            .host_weights
            .lock()
            .unwrap()
            .insert(id.clone(), weight.clone());
        assert_eq!(held(), Some(65_536 * 2 + 4 + 65_536 * 4));
        executor
            .write_weight_tensor(id.clone(), weight.clone())
            .unwrap();
        assert_eq!(held(), Some(65_536 * 2 + 4));
        executor
            .host_weights
            .lock()
            .unwrap()
            .insert(id.clone(), weight);
        assert!(executor.release_tensor(&id));
        assert!(executor.host_weights.lock().unwrap().is_empty());
        assert_eq!(held(), None);
    }

    /// `quantize-kv-history` 1.2: the Runtime admits a KV store at the size the
    /// Provider reports, and a copy at the size of the copy. Both are the bytes
    /// of the Device allocations the store holds.
    #[test]
    fn a_kv_store_and_its_copy_are_admitted_at_the_bytes_they_hold() {
        let Some(executor) = executor_or_skip() else {
            crate::tests::no_device_skip(
                "a_kv_store_and_its_copy_are_admitted_at_the_bytes_they_hold",
            );
            return;
        };
        // With a Device, the rest must be there too: only its absence skips.
        let peer = executor_or_skip().expect("a second executor on the same Device");
        let multi =
            crate::multi::CudaMultiProvider::for_devices(&[0], "magnetar:provider/cuda-test")
                .executor()
                .expect("a multi-Device executor over the same Device");
        let (capacity, width, head) = (8_u64, 128_u64, 64_u64);
        let refused = KvStorePrecision::Q2_0;
        assert_eq!(
            executor.kv_store_stored_bytes(refused, capacity, width, head, 0),
            None
        );
        executor
            .write_zeroed_kv_store_with_exact_head(
                &TensorResourceId::new("no-store"),
                &[capacity, width],
                refused,
                head,
                0,
            )
            .expect_err("a precision reported without a size has no store");
        for precision in [
            KvStorePrecision::F32,
            KvStorePrecision::Bf16,
            KvStorePrecision::Q8_0,
            KvStorePrecision::Q4_0,
            KvStorePrecision::Tq4,
            KvStorePrecision::Tq3,
        ] {
            for exact_rows in [0, 3, capacity + 1] {
                let case = format!("{}, {exact_rows} exact rows", precision.as_str());
                let reported = |provider: &dyn ProviderExecutionApi| {
                    provider.kv_store_stored_bytes(precision, capacity, width, head, exact_rows)
                };
                let [store, copy] = ["store", "copy"].map(TensorResourceId::new);
                executor
                    .write_zeroed_kv_store_with_exact_head(
                        &store,
                        &[capacity, width],
                        precision,
                        head,
                        exact_rows,
                    )
                    .unwrap();
                let held = |id| executor.storage.lock().unwrap()[id].held_bytes();
                assert_eq!(reported(&executor), Some(held(&store)), "{case}");
                assert_eq!(reported(&*multi), Some(held(&store)), "{case}");

                let mut memory = MemoryManager::default();
                let owner = || MemoryAllocationOwner::Session("test-session".into());
                let class = MemoryAllocationClass::Tensor;
                let copied = executor
                    .copy_tensor_admitted(&mut memory, &store, copy.clone(), class, owner())
                    .unwrap();
                assert_eq!(held(&copy), held(&store), "{case}");
                // The same store, copied from the executor of another Device.
                let crossed = peer
                    .copy_tensor_from_peer_admitted(
                        &mut memory,
                        &executor,
                        &store,
                        copy.clone(),
                        class,
                        owner(),
                    )
                    .unwrap();
                let held_by_peer = peer.storage.lock().unwrap()[&copy].held_bytes();
                assert_eq!(held_by_peer, held(&store), "{case}, from a peer");
                for allocation in [copied, crossed] {
                    let admitted = memory
                        .allocations()
                        .find(|entry| entry.id == allocation)
                        .map(|entry| entry.request.size_bytes);
                    assert_eq!(admitted, Some(held(&store)), "{case}");
                }
            }
        }
    }

    fn active_allocation_count(memory: &MemoryManager) -> usize {
        memory
            .allocations()
            .filter(|allocation| allocation.state == magnetar_graph::MemoryAllocationState::Active)
            .count()
    }

    /// `implement-device-resident-multi-step-cuda-decode` task 4.4:
    /// `copy_tensor_admitted` duplicates a Device-resident resource's real
    /// bytes to a fresh identity without downloading to host -- verified
    /// here by downloading only the *destination* (never the source) and
    /// comparing against the source's own real content.
    #[test]
    fn copy_tensor_admitted_duplicates_bytes_without_host_materialization() {
        let Some(executor) = executor_or_skip() else {
            return;
        };
        let mut memory = MemoryManager::new(MemoryManagerConfig::default());
        let source_id = TensorResourceId::new("copy-source");
        let tensor = HostTensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]).unwrap();
        executor
            .write_tensor_admitted(
                &mut memory,
                source_id.clone(),
                tensor.clone(),
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Session("test".into()),
            )
            .expect("source write must succeed");

        let dest_id = TensorResourceId::new("copy-destination");
        executor
            .copy_tensor_admitted(
                &mut memory,
                &source_id,
                dest_id.clone(),
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Session("test".into()),
            )
            .expect("copy must succeed");

        let copied = executor
            .read_tensor(&dest_id)
            .expect("destination resource must be present after copy");
        assert_eq!(copied.shape, tensor.shape);
        assert_eq!(copied.data, tensor.data);
    }

    /// A second copy to the same destination identity replaces (and
    /// releases) the first, matching `write_tensor_value_admitted`'s own
    /// replacement discipline -- the exact bounded-growth requirement the
    /// KV pending/commit paths depend on.
    #[test]
    fn copy_tensor_admitted_replaces_a_previous_allocation_at_the_same_destination() {
        let Some(executor) = executor_or_skip() else {
            return;
        };
        let mut memory = MemoryManager::new(MemoryManagerConfig::default());
        let source_id = TensorResourceId::new("copy-source-2");
        executor
            .write_tensor_admitted(
                &mut memory,
                source_id.clone(),
                HostTensor::new([2], [1.0, 2.0]).unwrap(),
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Session("test".into()),
            )
            .expect("source write must succeed");

        let dest_id = TensorResourceId::new("copy-destination-stable");
        executor
            .copy_tensor_admitted(
                &mut memory,
                &source_id,
                dest_id.clone(),
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Session("test".into()),
            )
            .expect("first copy must succeed");
        let count_after_first_copy = active_allocation_count(&memory);

        for _ in 0..4 {
            executor
                .copy_tensor_admitted(
                    &mut memory,
                    &source_id,
                    dest_id.clone(),
                    MemoryAllocationClass::Tensor,
                    MemoryAllocationOwner::Session("test".into()),
                )
                .expect("repeated copy to the same destination must succeed");
        }
        assert_eq!(
            active_allocation_count(&memory),
            count_after_first_copy,
            "repeated copies to the same destination id must not accumulate allocations \
             beyond the source's own allocation plus one stable destination allocation"
        );
    }

    #[test]
    fn copy_tensor_admitted_rejects_a_missing_source() {
        let Some(executor) = executor_or_skip() else {
            return;
        };
        let mut memory = MemoryManager::new(MemoryManagerConfig::default());
        let error = executor
            .copy_tensor_admitted(
                &mut memory,
                &TensorResourceId::new("does-not-exist"),
                TensorResourceId::new("copy-destination-3"),
                MemoryAllocationClass::Tensor,
                MemoryAllocationOwner::Session("test".into()),
            )
            .expect_err("copying a nonexistent source must fail structurally");
        assert!(matches!(error, TensorValueAdmissionError::Provider(_)));
    }
}
