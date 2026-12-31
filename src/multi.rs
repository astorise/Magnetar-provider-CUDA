//! A CUDA Provider spanning several local GPUs
//! (`enforce-local-multigpu-and-expert-placement` G05, staged layer
//! segments first).
//!
//! The Runtime sees one Provider exposing every member GPU as a Device. It
//! places the Model Instance's decoder layers across them
//! ([`magnetar_provider_api::layer_placement::LayerPlacement`]) and hands the plan
//! over through [`ProviderExecutionApi::apply_layer_placement`] before any
//! weight is written. This Provider then:
//!
//! - writes each weight on its layer's GPU (weights never move);
//! - runs each Kernel on the GPU holding its weights, or, for a Kernel with
//!   no weight input, on the GPU the step is currently running on;
//! - copies every input another GPU produced into the executing GPU first,
//!   device to device (`cuMemcpyPeerAsync`), after waiting for the producing
//!   GPU's stream -- the only movement, and an explicit one;
//! - tracks a version per resource, so a copy is made again only after its
//!   source changed, and a resource's stale copies are dropped when it is
//!   produced anew.
//!
//! Each member is an ordinary [`CudaExecutor`] bound to its own GPU, so every
//! Kernel, packed weight and admission rule is the single-GPU one. A step
//! is captured as one CUDA graph per contiguous run of a member's work,
//! with the boundary crossings between them recorded and repeated in place
//! at replay, so each graph's captured addresses stay valid.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use cudarc::driver::CudaContext;
use magnetar_core::ProviderError;
use magnetar_core::TensorResourceId;
use magnetar_core::operator::OperatorSpec;
use magnetar_core::{ProviderBinding, ProviderHealth};
use magnetar_core::{ProviderExecutionError, ProviderExecutionErrorCode, ProviderExecutionPhase};
use magnetar_core::{device::Device, device::DeviceDescriptor, device::DeviceId};
use magnetar_graph::{
    memory::MemoryAllocationClass, memory::MemoryAllocationId, memory::MemoryAllocationOwner,
    memory::MemoryError, memory::MemoryManager,
};
use magnetar_kernel::{
    kernel::KernelAdvertisement, kernel::KernelInvocation, kernel::KernelObservation,
    kernel::KernelResult,
};
use magnetar_provider_api::HostTensor;
use magnetar_provider_api::hardware::HardwareIdentity;
use magnetar_provider_api::layer_placement::LayerPlacement;
use magnetar_provider_api::tensor_parallel::TensorParallelPlan;
use magnetar_provider_api::{
    ExpertRanking, ExpertTable, ExpertTableWrite, ProviderExpertPopularityApi,
};
use magnetar_provider_api::{
    Provider, ProviderExecutionApi, ProviderMetadata, ProviderRegistry, StepCaptureId,
    StepCaptureRequest, StepReplayError, TensorValue, TensorValueAdmissionError,
};
use magnetar_provider_api::{
    ProviderCancellationOutcome, ProviderExecutionHandle, ProviderExecutionId,
    ProviderExecutionRequest, ProviderExecutionResult, ProviderExecutionStatus,
};
use magnetar_provider_api::{
    RowSelection, RowSelectionRequest, SamplingCandidateRequest, SamplingCandidates,
};
use magnetar_provider_api::{packed_weight::PackedWeight, packed_weight::PackedWeightWrite};

use crate::advertisements::cuda_kernel_advertisements;
use crate::executor::CudaExecutor;
use crate::kernels::HostTransfers;
use crate::provider::CudaProvider;

mod tensor_parallel;

/// Where each resource lives across the members.
#[derive(Default)]
struct Residency {
    /// The member each weight was written to.
    weights: BTreeMap<TensorResourceId, usize>,
    /// Every other resource: its current version, the member holding that
    /// version (its owner) and the version each member's copy holds.
    resources: BTreeMap<TensorResourceId, ResourceCopies>,
    /// The member the latest Kernel ran on.
    current: usize,
}

struct ResourceCopies {
    version: u64,
    owner: usize,
    copies: BTreeMap<usize, u64>,
}

impl Residency {
    /// Records that `member` produced a new version of `id`; returns the
    /// members whose copies just became stale.
    fn produced(&mut self, id: &TensorResourceId, member: usize) -> Vec<usize> {
        let entry = self
            .resources
            .entry(id.clone())
            .or_insert_with(|| ResourceCopies {
                version: 0,
                owner: member,
                copies: BTreeMap::new(),
            });
        entry.version += 1;
        entry.owner = member;
        let stale = entry
            .copies
            .keys()
            .copied()
            .filter(|holder| *holder != member)
            .collect();
        entry.copies = BTreeMap::from([(member, entry.version)]);
        stale
    }

    fn owner(&self, id: &TensorResourceId) -> Option<usize> {
        self.weights
            .get(id)
            .copied()
            .or_else(|| self.resources.get(id).map(|copies| copies.owner))
    }

    /// Whether `member` holds `id`'s current version.
    fn current_on(&self, id: &TensorResourceId, member: usize) -> bool {
        if let Some(weight_member) = self.weights.get(id) {
            return *weight_member == member;
        }
        self.resources
            .get(id)
            .is_some_and(|copies| copies.copies.get(&member) == Some(&copies.version))
    }

    fn holders(&self, id: &TensorResourceId) -> Vec<usize> {
        if let Some(member) = self.weights.get(id) {
            return vec![*member];
        }
        self.resources
            .get(id)
            .map(|copies| copies.copies.keys().copied().collect())
            .unwrap_or_default()
    }
}

/// One step of a multi-GPU capture, replayed in order.
enum CapturedOp {
    /// A member's own captured graph.
    Graph { member: usize, id: StepCaptureId },
    /// `id` copied in place from `from` to `to`, after `from`'s stream.
    Copy {
        id: TensorResourceId,
        from: usize,
        to: usize,
    },
    /// Tensor parallelism: `member`'s part of the next `Graph` op's graph,
    /// which `member` joined while it was captured.
    Joined {
        member: usize,
        step: crate::executor::JoinedStep,
    },
}

/// The step capture in progress: the operations so far and the member
/// whose own capture is open.
struct Recording {
    request: StepCaptureRequest,
    ops: Vec<CapturedOp>,
    open: Option<usize>,
    /// Tensor parallelism: every member's own capture is open.
    all_open: bool,
}

#[derive(Default)]
struct CaptureState {
    recording: Option<Recording>,
    captures: BTreeMap<StepCaptureId, Vec<CapturedOp>>,
    next: u64,
    /// Stale copies left in place while a capture was open: freeing a
    /// buffer while any stream on the thread captures fails (and cudarc
    /// reports that failure at the member's next driver call), so they are
    /// freed by the next uncaptured invocation.
    deferred_releases: Vec<(TensorResourceId, usize)>,
}

/// The execution side of [`CudaMultiProvider`].
pub struct CudaMultiExecutor {
    provider_name: String,
    members: Vec<Arc<CudaExecutor>>,
    placement: Mutex<Option<LayerPlacement>>,
    residency: Mutex<Residency>,
    completed: Mutex<BTreeMap<ProviderExecutionId, KernelResult>>,
    next_execution: std::sync::atomic::AtomicU64,
    capture: Mutex<CaptureState>,
    /// The tensor-parallel plan in force, if any (`tensor_parallel`).
    tensor_parallel: Mutex<Option<tensor_parallel::TensorParallel>>,
    /// The page-locked host memory budget the members share
    /// (`govern-provider-tuning-and-host-memory`): one ledger for the Provider, a share for each
    /// Device, and the tiers' part of the host's memory divided between them.
    pinned: Arc<crate::pinned_host::PinnedBudget>,
}

impl CudaMultiExecutor {
    #[cfg(test)]
    pub(crate) fn member_kernels(&self, member: usize) -> &Arc<crate::kernels::CudaKernels> {
        self.members[member].kernels()
    }

    /// Each member's counts of its expert cache, in the order of the
    /// ordinals (`support-qwen38-flash-next`, design D12): a diagnostic, never
    /// part of the portable Provider contract.
    pub fn expert_cache_stats(&self) -> Vec<crate::kernels::ExpertCacheStats> {
        self.members
            .iter()
            .map(|member| member.expert_cache_stats())
            .collect()
    }

    /// The [`CudaExecutor::host_transfers`] of every member, summed.
    pub fn host_transfers(&self) -> HostTransfers {
        self.members
            .iter()
            .map(|member| member.host_transfers())
            .sum()
    }

    /// Seeds each member's expert arena with the ranking in force
    /// ([`CudaExecutor::seed_expert_cache`]), in the order of the ordinals: a member seeds the
    /// layers whose tables it holds, within its own arena's free slots.
    pub fn seed_expert_cache(
        &self,
    ) -> Vec<Result<Option<crate::kernels::SeedReport>, crate::error::CudaError>> {
        self.members
            .iter()
            .map(|member| member.seed_expert_cache())
            .collect()
    }

    /// Each member's Kernel timings ([`CudaExecutor::kernel_timings`]), in
    /// the order of the ordinals.
    pub fn kernel_timings(&self) -> Vec<Vec<(String, u64, f64)>> {
        self.members
            .iter()
            .map(|member| member.kernel_timings())
            .collect()
    }

    /// Zeroes every member's Kernel timings.
    pub fn reset_kernel_timings(&self) {
        for member in &self.members {
            member.reset_kernel_timings();
        }
    }

    /// Zeroes every member's counts ([`Self::expert_cache_stats`]).
    pub fn reset_expert_cache_stats(&self) {
        for member in &self.members {
            member.reset_expert_cache_stats();
        }
    }

    fn error(
        &self,
        phase: ProviderExecutionPhase,
        detail: impl Into<String>,
    ) -> ProviderExecutionError {
        ProviderExecutionError::new(
            ProviderExecutionErrorCode::ExecutionFailed,
            phase,
            ProviderBinding::new(self.provider_name.clone()),
            None,
            detail,
        )
    }

    fn member_for_device(&self, device: &DeviceId) -> Option<usize> {
        self.members
            .iter()
            .position(|member| member.device_id() == device)
    }

    /// The member a weight goes to under the current placement (the first
    /// member without one).
    fn weight_member(&self, id: &TensorResourceId) -> usize {
        self.placement
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|placement| self.member_for_device(placement.device_for_weight(id.as_str())))
            .unwrap_or(0)
    }

    /// The member a write of the non-weight `id` goes to: wherever it
    /// lives, else the member the step is running on.
    fn write_member(&self, id: &TensorResourceId) -> usize {
        let residency = self.residency.lock().unwrap();
        residency.owner(id).unwrap_or(residency.current)
    }

    /// The member `invocation` runs on: the one holding its weights, else
    /// the current one if it holds an input, else the owner of its first
    /// input.
    fn execution_member(&self, invocation: &KernelInvocation) -> usize {
        let residency = self.residency.lock().unwrap();
        let ids = || invocation.inputs.iter().map(|input| &input.resource.id);
        if let Some(member) = ids().find_map(|id| residency.weights.get(id)) {
            return *member;
        }
        if ids().any(|id| residency.current_on(id, residency.current)) {
            return residency.current;
        }
        ids()
            .find_map(|id| residency.owner(id))
            .unwrap_or(residency.current)
    }

    /// The inputs of `invocation` that `member` lacks, with their owner and
    /// current version.
    fn missing_inputs(
        &self,
        invocation: &KernelInvocation,
        member: usize,
    ) -> Vec<(TensorResourceId, usize, u64)> {
        let residency = self.residency.lock().unwrap();
        invocation
            .inputs
            .iter()
            .map(|input| &input.resource.id)
            .filter(|id| !residency.current_on(id, member))
            .filter_map(|id| {
                residency
                    .resources
                    .get(id)
                    .map(|copies| (id.clone(), copies.owner, copies.version))
            })
            .collect()
    }

    /// Copies `missing` into `member` from each owner, after the owner's
    /// stream has written it: in place when `member` already has a buffer
    /// of the same size, else into a new one.
    fn bring_inputs(
        &self,
        missing: &[(TensorResourceId, usize, u64)],
        member: usize,
        memory: &mut MemoryManager,
    ) -> Result<(), ProviderExecutionError> {
        for (id, owner, version) in missing {
            let owner = *owner;
            let moving = |error: String| {
                let streams: Vec<String> = self
                    .members
                    .iter()
                    .enumerate()
                    .map(|(index, member)| format!("GPU {index} {}", member.capture_status()))
                    .collect();
                self.error(
                    ProviderExecutionPhase::Submit,
                    format!(
                        "moving '{id}' from GPU {owner} to GPU {member}: {error} (streams: {})",
                        streams.join(", ")
                    ),
                )
            };
            self.members[owner]
                .synchronize()
                .map_err(|error| moving(error.to_string()))?;
            let in_place = self.members[member]
                .copy_from_peer_in_place(&self.members[owner], id)
                .map_err(|error| moving(error.to_string()))?;
            if !in_place {
                self.members[member]
                    .copy_tensor_from_peer_admitted(
                        memory,
                        &self.members[owner],
                        id,
                        id.clone(),
                        MemoryAllocationClass::Tensor,
                        MemoryAllocationOwner::Provider(ProviderBinding::new(
                            self.provider_name.clone(),
                        )),
                    )
                    .map_err(|error| moving(format!("{error:?}")))?;
            }
            if let Some(copies) = self.residency.lock().unwrap().resources.get_mut(id) {
                copies.copies.insert(member, *version);
            }
        }
        Ok(())
    }

    /// While capturing, prepares `member` to run an invocation needing
    /// `missing`: the open member capture is closed (its graph recorded)
    /// whenever the member changes or an input must cross first, the
    /// crossings are made and recorded, and `member`'s own capture opened.
    /// `false` when no capture is in progress.
    fn prepare_captured_invocation(
        &self,
        member: usize,
        missing: &[(TensorResourceId, usize, u64)],
        memory: &mut MemoryManager,
    ) -> Result<bool, ProviderExecutionError> {
        let mut capture = self.capture.lock().unwrap();
        let Some(recording) = capture.recording.as_mut() else {
            return Ok(false);
        };
        if recording.open != Some(member) || !missing.is_empty() {
            if let Some(open) = recording.open.take() {
                let id = self.members[open].end_step_capture()?;
                recording.ops.push(CapturedOp::Graph { member: open, id });
            }
            self.bring_inputs(missing, member, memory)?;
            for (id, from, _) in missing {
                recording.ops.push(CapturedOp::Copy {
                    id: id.clone(),
                    from: *from,
                    to: member,
                });
            }
            self.members[member].begin_step_capture(&recording.request)?;
            recording.open = Some(member);
        }
        Ok(true)
    }

    /// Frees the stale copies a capture left in place, once none is open
    /// (and only those still stale: a copy refreshed since stays).
    fn release_deferred(&self, memory: &mut MemoryManager) {
        let releases = {
            let mut capture = self.capture.lock().unwrap();
            if capture.recording.is_some() {
                return;
            }
            std::mem::take(&mut capture.deferred_releases)
        };
        for (id, holder) in releases {
            if self.residency.lock().unwrap().current_on(&id, holder) {
                continue;
            }
            if let Some(copies) = self.residency.lock().unwrap().resources.get_mut(&id) {
                copies.copies.remove(&holder);
            }
            let _ =
                ProviderExecutionApi::release_admitted_tensor(&*self.members[holder], memory, &id);
        }
    }

    /// Releases every member capture `ops` holds.
    fn release_ops(&self, ops: &[CapturedOp]) {
        for op in ops {
            if let CapturedOp::Graph { member, id } = op {
                self.members[*member].release_step_capture(id);
            }
        }
    }

    /// Records `id` as produced by `member`, freeing the stale copies other
    /// members held.
    fn record_produced(
        &self,
        id: &TensorResourceId,
        member: usize,
        memory: Option<&mut MemoryManager>,
    ) {
        let stale = self.residency.lock().unwrap().produced(id, member);
        {
            let mut capture = self.capture.lock().unwrap();
            if capture.recording.is_some() {
                capture
                    .deferred_releases
                    .extend(stale.into_iter().map(|holder| (id.clone(), holder)));
                return;
            }
        }
        match memory {
            Some(memory) => {
                for holder in stale {
                    let _ = ProviderExecutionApi::release_admitted_tensor(
                        &*self.members[holder],
                        memory,
                        id,
                    );
                }
            }
            None => {
                for holder in stale {
                    let _ = ProviderExecutionApi::release_tensor(&*self.members[holder], id);
                }
            }
        }
    }

    fn owner_member(&self, id: &TensorResourceId) -> Option<&Arc<CudaExecutor>> {
        // Under tensor parallelism every member holds every resource (or
        // its share); the first one answers.
        if self.tensor_parallel_active() {
            return self.members.first();
        }
        let owner = self.residency.lock().unwrap().owner(id)?;
        Some(&self.members[owner])
    }
}

/// The sum over the members that hold a weight; `None` when none does.
pub(crate) fn total_held(members: impl Iterator<Item = Option<u64>>) -> Option<u64> {
    members.flatten().reduce(|total, held| total + held)
}

impl ProviderExecutionApi for CudaMultiExecutor {
    fn submit(
        &self,
        request: ProviderExecutionRequest,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        self.members[0].submit(request)
    }

    fn status(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionStatus, ProviderExecutionError> {
        self.members[0].status(handle)
    }

    fn cancel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderCancellationOutcome, ProviderExecutionError> {
        self.members[0].cancel(handle)
    }

    fn complete(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<ProviderExecutionResult, ProviderExecutionError> {
        self.members[0].complete(handle)
    }

    fn release(&self, handle: ProviderExecutionHandle) -> Result<(), ProviderExecutionError> {
        self.members[0].release(handle)
    }

    fn submit_kernel(
        &self,
        advertisement: &KernelAdvertisement,
        operator: &OperatorSpec,
        invocation: &KernelInvocation,
        memory: &mut MemoryManager,
    ) -> Result<ProviderExecutionHandle, ProviderExecutionError> {
        if self.tensor_parallel_active() {
            return self.submit_kernel_tensor_parallel(advertisement, operator, invocation, memory);
        }
        self.release_deferred(memory);
        let member = self.execution_member(invocation);
        let missing = self.missing_inputs(invocation, member);
        if !self.prepare_captured_invocation(member, &missing, memory)? {
            self.bring_inputs(&missing, member, memory)?;
        }
        let member_handle =
            self.members[member].submit_kernel(advertisement, operator, invocation, memory)?;
        let result = self.members[member].complete_kernel(&member_handle)?;
        if result.status == magnetar_kernel::kernel::KernelResultStatus::Succeeded {
            for resource in &result.updated_resources {
                self.record_produced(&resource.id, member, Some(memory));
            }
            for output in &invocation.outputs {
                self.record_produced(&output.resource.id, member, Some(memory));
            }
        }
        self.residency.lock().unwrap().current = member;
        let ordinal = self
            .next_execution
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id = ProviderExecutionId::new(format!(
            "{}:multi:{ordinal}:{}",
            self.provider_name,
            invocation.id.as_str()
        ));
        self.completed.lock().unwrap().insert(id.clone(), result);
        Ok(ProviderExecutionHandle {
            id,
            ..member_handle
        })
    }

    fn complete_kernel(
        &self,
        handle: &ProviderExecutionHandle,
    ) -> Result<KernelResult, ProviderExecutionError> {
        self.completed
            .lock()
            .unwrap()
            .remove(&handle.id)
            .ok_or_else(|| {
                self.error(
                    ProviderExecutionPhase::Complete,
                    "no Kernel execution is associated with this handle",
                )
            })
    }

    /// Takes the quota into the budget the members share: a share named for a Device that is not
    /// one of this Provider's is refused, as a layer placement's is.
    fn apply_host_memory_quota(
        &self,
        quota: &magnetar_provider_api::HostMemoryQuota,
    ) -> Result<(), ProviderExecutionError> {
        let tuned = self
            .members
            .first()
            .map_or_else(crate::tuning::TunedValues::from_environment, |member| {
                member.tuned()
            });
        let routed = crate::pinned_host::routed_decode_requested(&tuned);
        self.pinned.apply(quota, routed).map_err(|detail| {
            ProviderExecutionError::new(
                ProviderExecutionErrorCode::MemoryPlanRejected,
                ProviderExecutionPhase::Prepare,
                ProviderBinding::new(self.provider_name.clone()),
                None,
                detail,
            )
        })?;
        eprintln!(
            "{}",
            crate::pinned_host::load_line(&self.pinned, routed, &tuned)
        );
        Ok(())
    }

    fn reported_pinned_host_bytes(&self) -> u64 {
        self.pinned.pinned_total()
    }

    fn tuning_declarations(&self) -> Vec<magnetar_provider_api::ProviderTuningDeclaration> {
        crate::tuning::declarations()
    }

    /// Puts the Runtime's values in force on every member Device.
    fn apply_tuning(
        &self,
        tuning: &magnetar_provider_api::ProviderTuning,
    ) -> Result<(), ProviderExecutionError> {
        let values = crate::tuning::TunedValues::from_runtime(tuning);
        eprintln!("{}", values.line());
        for member in &self.members {
            member.set_tuned(values.clone());
        }
        Ok(())
    }

    fn apply_layer_placement(
        &self,
        placement: &LayerPlacement,
    ) -> Result<(), ProviderExecutionError> {
        for segment in placement.segments() {
            if self.member_for_device(&segment.device).is_none() {
                return Err(self.error(
                    ProviderExecutionPhase::Submit,
                    format!(
                        "layer placement names Device '{}', not one of this Provider's",
                        segment.device
                    ),
                ));
            }
        }
        *self.placement.lock().unwrap() = Some(placement.clone());
        Ok(())
    }

    /// Takes the plan only before any weight is written, and never
    /// alongside a layer placement.
    fn apply_tensor_parallel(
        &self,
        plan: &TensorParallelPlan,
    ) -> Result<(), ProviderExecutionError> {
        if !plan.splits() {
            return Ok(());
        }
        if self.placement.lock().unwrap().is_some() {
            return Err(self.error(
                ProviderExecutionPhase::Submit,
                "a layer placement is already in force",
            ));
        }
        self.take_tensor_parallel_plan(plan)?;
        // Every member's capture is open at once, from this one thread.
        for member in &self.members {
            member.set_concurrent_capture(true);
        }
        Ok(())
    }

    fn write_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        if self.tensor_parallel_active() {
            for member in &self.members {
                ProviderExecutionApi::write_tensor(&**member, id.clone(), tensor.clone())?;
            }
            return Ok(());
        }
        let member = self.write_member(&id);
        ProviderExecutionApi::write_tensor(&*self.members[member], id.clone(), tensor)?;
        self.record_produced(&id, member, None);
        Ok(())
    }

    fn write_weight_tensor(
        &self,
        id: TensorResourceId,
        tensor: HostTensor,
    ) -> Result<(), ProviderExecutionError> {
        if self.tensor_parallel_active() {
            return self.write_weight_tensor_parallel(id, tensor);
        }
        let member = self.weight_member(&id);
        ProviderExecutionApi::write_weight_tensor(&*self.members[member], id.clone(), tensor)?;
        self.residency.lock().unwrap().weights.insert(id, member);
        Ok(())
    }

    fn write_packed_weight_tensor(
        &self,
        id: TensorResourceId,
        weight: PackedWeight,
    ) -> Result<PackedWeightWrite, ProviderExecutionError> {
        if self.tensor_parallel_active() {
            return self.write_packed_weight_tensor_parallel(id, weight);
        }
        let member = self.weight_member(&id);
        let written = ProviderExecutionApi::write_packed_weight_tensor(
            &*self.members[member],
            id.clone(),
            weight,
        )?;
        if written == PackedWeightWrite::Stored {
            self.residency.lock().unwrap().weights.insert(id, member);
        }
        Ok(written)
    }

    /// Every member reads experts from tables (the control
    /// `MAGNETAR_CUDA_EXPERT_TABLES=0` applies to all of them).
    fn reads_expert_tables(&self) -> bool {
        self.members
            .iter()
            .all(|member| ProviderExecutionApi::reads_expert_tables(&**member))
    }

    /// A layer's experts stay in the artifact and are read by the member
    /// that runs the layer: its cache holds them on its GPU, so the members'
    /// caches add up (`support-qwen38-flash-next`, design D12).
    fn write_expert_table(
        &self,
        id: TensorResourceId,
        table: ExpertTable,
    ) -> Result<ExpertTableWrite, ProviderExecutionError> {
        if self.tensor_parallel_active() {
            return Ok(ExpertTableWrite::Declined);
        }
        let member = self.weight_member(&id);
        let written =
            ProviderExecutionApi::write_expert_table(&*self.members[member], id.clone(), table)?;
        if written == ExpertTableWrite::Stored {
            self.residency.lock().unwrap().weights.insert(id, member);
        }
        Ok(written)
    }

    fn read_tensor(&self, id: &TensorResourceId) -> Option<HostTensor> {
        ProviderExecutionApi::read_tensor(&**self.owner_member(id)?, id)
    }

    fn read_tensor_rows(
        &self,
        id: &TensorResourceId,
        first_row: u64,
        rows: u64,
    ) -> Option<HostTensor> {
        self.owner_member(id)?.read_tensor_rows(id, first_row, rows)
    }

    /// Asked of every member: a replicated weight is held once a Device, a
    /// split one in shares.
    fn stored_weight_bytes(&self, id: &TensorResourceId) -> Option<u64> {
        total_held(
            self.members
                .iter()
                .map(|member| ProviderExecutionApi::stored_weight_bytes(&**member, id)),
        )
    }

    fn release_tensor(&self, id: &TensorResourceId) -> Result<bool, ProviderExecutionError> {
        if let Some(tp) = self.tensor_parallel.lock().unwrap().as_mut() {
            tp.forget(id);
        }
        if self.tensor_parallel_active() {
            let mut released = false;
            for member in &self.members {
                released |= ProviderExecutionApi::release_tensor(&**member, id)?;
            }
            return Ok(released);
        }
        let holders = {
            let mut residency = self.residency.lock().unwrap();
            let holders = residency.holders(id);
            residency.resources.remove(id);
            residency.weights.remove(id);
            holders
        };
        let mut released = false;
        for holder in holders {
            released |= ProviderExecutionApi::release_tensor(&*self.members[holder], id)?;
        }
        Ok(released)
    }

    fn release_admitted_tensor(
        &self,
        memory: &mut MemoryManager,
        id: &TensorResourceId,
    ) -> Result<bool, ProviderExecutionError> {
        if let Some(tp) = self.tensor_parallel.lock().unwrap().as_mut() {
            tp.forget(id);
        }
        if self.tensor_parallel_active() {
            let mut released = false;
            for member in &self.members {
                released |= ProviderExecutionApi::release_admitted_tensor(&**member, memory, id)?;
            }
            return Ok(released);
        }
        let holders = {
            let mut residency = self.residency.lock().unwrap();
            let holders = residency.holders(id);
            residency.resources.remove(id);
            residency.weights.remove(id);
            holders
        };
        let mut released = false;
        for holder in holders {
            released |=
                ProviderExecutionApi::release_admitted_tensor(&*self.members[holder], memory, id)?;
        }
        Ok(released)
    }

    fn write_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        tensor: HostTensor,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), MemoryError> {
        if self.tensor_parallel_active() {
            for member in &self.members {
                member.write_tensor_admitted(
                    memory,
                    resource_id.clone(),
                    tensor.clone(),
                    class,
                    owner.clone(),
                )?;
            }
            return Ok(());
        }
        let member = self.write_member(&resource_id);
        self.members[member].write_tensor_admitted(
            memory,
            resource_id.clone(),
            tensor,
            class,
            owner,
        )?;
        self.record_produced(&resource_id, member, Some(memory));
        Ok(())
    }

    fn read_tensor_value(&self, id: &TensorResourceId) -> Option<TensorValue> {
        self.owner_member(id)?.read_tensor_value(id)
    }

    fn resident_shape(&self, id: &TensorResourceId) -> Option<Vec<u64>> {
        if let Some(shape) = self
            .tensor_parallel
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|tp| tp.logical_shape(id))
        {
            return Some(shape);
        }
        self.owner_member(id)?.resident_shape(id)
    }

    fn write_tensor_value(
        &self,
        id: TensorResourceId,
        value: TensorValue,
    ) -> Result<(), ProviderExecutionError> {
        if self.tensor_parallel_active() {
            for member in &self.members {
                ProviderExecutionApi::write_tensor_value(&**member, id.clone(), value.clone())?;
            }
            return Ok(());
        }
        let member = self.write_member(&id);
        ProviderExecutionApi::write_tensor_value(&*self.members[member], id.clone(), value)?;
        self.record_produced(&id, member, None);
        Ok(())
    }

    fn write_zeroed_tensor(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
    ) -> Result<bool, ProviderExecutionError> {
        if self.tensor_parallel_active() {
            let mut written = true;
            for member in &self.members {
                written &= ProviderExecutionApi::write_zeroed_tensor(&**member, id, shape)?;
            }
            return Ok(written);
        }
        let member = self.write_member(id);
        let written = ProviderExecutionApi::write_zeroed_tensor(&*self.members[member], id, shape)?;
        if written {
            self.record_produced(id, member, None);
        }
        Ok(written)
    }

    fn write_zeroed_kv_store(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: magnetar_provider_api::KvStorePrecision,
        head_dimension: u64,
    ) -> Result<bool, ProviderExecutionError> {
        self.write_zeroed_kv_store_with_exact_head(id, shape, precision, head_dimension, 0)
    }

    fn write_zeroed_kv_store_with_exact_head(
        &self,
        id: &TensorResourceId,
        shape: &[u64],
        precision: magnetar_provider_api::KvStorePrecision,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Result<bool, ProviderExecutionError> {
        if self.tensor_parallel_active() {
            let mut written = true;
            for member in &self.members {
                written &= ProviderExecutionApi::write_zeroed_kv_store_with_exact_head(
                    &**member,
                    id,
                    shape,
                    precision,
                    head_dimension,
                    exact_rows,
                )?;
            }
            return Ok(written);
        }
        let member = self.write_member(id);
        let written = ProviderExecutionApi::write_zeroed_kv_store_with_exact_head(
            &*self.members[member],
            id,
            shape,
            precision,
            head_dimension,
            exact_rows,
        )?;
        if written {
            self.record_produced(id, member, None);
        }
        Ok(written)
    }

    fn kv_store_stored_bytes(
        &self,
        precision: magnetar_provider_api::KvStorePrecision,
        capacity: u64,
        width: u64,
        head_dimension: u64,
        exact_rows: u64,
    ) -> Option<u64> {
        crate::kernels::kv_store_bytes(precision, capacity, width, head_dimension, exact_rows)
    }

    fn write_tensor_value_admitted(
        &self,
        memory: &mut MemoryManager,
        resource_id: TensorResourceId,
        value: TensorValue,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<(), TensorValueAdmissionError> {
        if self.tensor_parallel_active() {
            for member in &self.members {
                member.write_tensor_value_admitted(
                    memory,
                    resource_id.clone(),
                    value.clone(),
                    class,
                    owner.clone(),
                )?;
            }
            return Ok(());
        }
        let member = self.write_member(&resource_id);
        self.members[member].write_tensor_value_admitted(
            memory,
            resource_id.clone(),
            value,
            class,
            owner,
        )?;
        self.record_produced(&resource_id, member, Some(memory));
        Ok(())
    }

    fn copy_tensor_admitted(
        &self,
        memory: &mut MemoryManager,
        from: &TensorResourceId,
        to: TensorResourceId,
        class: MemoryAllocationClass,
        owner: MemoryAllocationOwner,
    ) -> Result<MemoryAllocationId, TensorValueAdmissionError> {
        if self.tensor_parallel_active() {
            let mut first = None;
            for member in &self.members {
                let allocation =
                    member.copy_tensor_admitted(memory, from, to.clone(), class, owner.clone())?;
                first.get_or_insert(allocation);
            }
            if let Some(tp) = self.tensor_parallel.lock().unwrap().as_mut() {
                tp.copied(from, &to);
            }
            return Ok(first.expect("a Provider has at least one member"));
        }
        let member = self.residency.lock().unwrap().owner(from).unwrap_or(0);
        let allocation =
            self.members[member].copy_tensor_admitted(memory, from, to.clone(), class, owner)?;
        self.record_produced(&to, member, Some(memory));
        Ok(allocation)
    }

    fn allocate_workspace(
        &self,
        memory: &mut MemoryManager,
        size_bytes: u64,
    ) -> Result<MemoryAllocationId, MemoryError> {
        let current = self.residency.lock().unwrap().current;
        self.members[current].allocate_workspace(memory, size_bytes)
    }

    fn observations(&self) -> Vec<KernelObservation> {
        self.members
            .iter()
            .flat_map(|member| ProviderExecutionApi::observations(&**member))
            .collect()
    }

    /// On by default; `MAGNETAR_CUDA_MULTI_CAPTURE=0` is the disable
    /// control (every step spanning GPUs then runs uncaptured).
    fn supports_step_capture(&self) -> bool {
        std::env::var("MAGNETAR_CUDA_MULTI_CAPTURE").as_deref() != Ok("0")
    }

    /// Opens a multi-GPU capture: each member's own capture opens with the
    /// first invocation it runs, and closes when the step moves to another
    /// member or an input must cross GPUs first (the crossing is recorded
    /// between the two graphs).
    fn begin_step_capture(
        &self,
        request: &StepCaptureRequest,
    ) -> Result<(), ProviderExecutionError> {
        let mut capture = self.capture.lock().unwrap();
        if capture.recording.is_some() {
            return Err(self.error(
                ProviderExecutionPhase::Submit,
                "a step capture is already in progress",
            ));
        }
        capture.recording = Some(Recording {
            request: request.clone(),
            ops: Vec::new(),
            open: None,
            all_open: false,
        });
        Ok(())
    }

    fn end_step_capture(&self) -> Result<StepCaptureId, ProviderExecutionError> {
        let mut capture = self.capture.lock().unwrap();
        let Some(mut recording) = capture.recording.take() else {
            return Err(self.error(
                ProviderExecutionPhase::Complete,
                "no step capture is in progress",
            ));
        };
        if let Some(open) = recording.open.take() {
            match self.members[open].end_step_capture() {
                Ok(id) => recording.ops.push(CapturedOp::Graph { member: open, id }),
                Err(error) => {
                    self.release_ops(&recording.ops);
                    return Err(error);
                }
            }
        }
        if let Err(error) = self.close_member_captures(&mut recording) {
            self.release_ops(&recording.ops);
            return Err(error);
        }
        let id = StepCaptureId::new(format!(
            "{}:multi-capture:{}",
            self.provider_name, capture.next
        ));
        capture.next += 1;
        capture.captures.insert(id.clone(), recording.ops);
        Ok(id)
    }

    fn abort_step_capture(&self) {
        let mut capture = self.capture.lock().unwrap();
        if let Some(recording) = capture.recording.take() {
            if let Some(open) = recording.open {
                self.members[open].abort_step_capture();
            }
            if recording.all_open {
                for member in &self.members[1..] {
                    member.abandon_joined_capture(&self.members[0]);
                }
                self.members[0].abort_step_capture();
                for member in &self.members {
                    member.clear_deferred_errors();
                }
            }
            self.release_ops(&recording.ops);
        }
    }

    /// Replays each member graph in order with the same `offset`, each
    /// input going to the first graph of the member holding it, and
    /// repeats each recorded crossing in place after its source's stream.
    fn replay_step(
        &self,
        id: &StepCaptureId,
        offset: u64,
        inputs: Vec<(TensorResourceId, HostTensor)>,
    ) -> Result<(), StepReplayError> {
        let mut capture = self.capture.lock().unwrap();
        if self.tensor_parallel_active() {
            let ops = capture
                .captures
                .get_mut(id)
                .ok_or_else(|| StepReplayError::Invalidated {
                    reason: format!("no step capture '{id}'"),
                })?;
            return self.replay_tensor_parallel(ops, offset, inputs);
        }
        let ops = capture
            .captures
            .get(id)
            .ok_or_else(|| StepReplayError::Invalidated {
                reason: format!("no step capture '{id}'"),
            })?;
        let mut pending: Vec<(Option<usize>, TensorResourceId, HostTensor)> = {
            let residency = self.residency.lock().unwrap();
            inputs
                .into_iter()
                .map(|(resource, tensor)| (residency.owner(&resource), resource, tensor))
                .collect()
        };
        let failed = |detail: String| {
            StepReplayError::Failed(self.error(ProviderExecutionPhase::Submit, detail))
        };
        for op in ops {
            match op {
                CapturedOp::Graph { member, id } => {
                    let (mine, rest): (Vec<_>, Vec<_>) = pending
                        .into_iter()
                        .partition(|(owner, _, _)| owner.is_none_or(|owner| owner == *member));
                    pending = rest;
                    let mine = mine
                        .into_iter()
                        .map(|(_, resource, tensor)| (resource, tensor))
                        .collect();
                    self.members[*member].replay_step(id, offset, mine)?;
                }
                CapturedOp::Copy { id, from, to } => {
                    self.members[*from]
                        .synchronize()
                        .map_err(|error| failed(error.to_string()))?;
                    let copied = self.members[*to]
                        .copy_from_peer_in_place(&self.members[*from], id)
                        .map_err(|error| failed(error.to_string()))?;
                    if !copied {
                        return Err(StepReplayError::Invalidated {
                            reason: format!(
                                "'{id}' no longer has its captured storage on GPU {to}"
                            ),
                        });
                    }
                }
                CapturedOp::Joined { .. } => {
                    return Err(StepReplayError::Invalidated {
                        reason: "a tensor-parallel capture outlived its plan".into(),
                    });
                }
            }
        }
        if let Some((_, resource, _)) = pending.first() {
            return Err(StepReplayError::Invalidated {
                reason: format!("input '{resource}' was not read by the captured step"),
            });
        }
        Ok(())
    }

    fn release_step_capture(&self, id: &StepCaptureId) {
        if let Some(ops) = self.capture.lock().unwrap().captures.remove(id) {
            self.release_ops(&ops);
        }
    }

    fn select_greedy_column(
        &self,
        logits: &TensorResourceId,
        row: u64,
        excluded: &[std::ops::Range<u64>],
        temperature: f32,
    ) -> Option<u64> {
        self.owner_member(logits)?
            .select_greedy_column(logits, row, excluded, temperature)
    }

    fn select_sampling_candidates(
        &self,
        logits: &TensorResourceId,
        row: u64,
        request: &SamplingCandidateRequest,
    ) -> Option<SamplingCandidates> {
        self.owner_member(logits)?
            .select_sampling_candidates(logits, row, request)
    }

    fn select_rows(
        &self,
        logits: &TensorResourceId,
        rows: &[(u64, RowSelectionRequest<'_>)],
    ) -> Vec<RowSelection> {
        (self.owner_member(logits)).map_or_else(Vec::new, |member| member.select_rows(logits, rows))
    }
}

/// A Provider spanning several local GPUs; see the module documentation.
pub struct CudaMultiProvider {
    metadata: ProviderMetadata,
    devices: Vec<Arc<DeviceDescriptor>>,
    contexts: Vec<Arc<CudaContext>>,
    executor: Option<Arc<CudaMultiExecutor>>,
}

impl CudaMultiProvider {
    /// Binds the GPUs of `ordinals`, enabling peer access between every pair
    /// that supports it. Unavailable unless every ordinal is.
    pub fn for_devices(ordinals: &[usize], provider_name: impl Into<String>) -> Self {
        let provider_name = provider_name.into();
        let members: Vec<CudaProvider> = ordinals
            .iter()
            .map(|ordinal| CudaProvider::for_device(*ordinal, provider_name.clone()))
            .collect();
        let devices = members
            .iter()
            .filter_map(|member| member.device_descriptor())
            .collect::<Vec<_>>();
        let executors = members
            .iter()
            .filter_map(CudaProvider::executor)
            .collect::<Vec<_>>();
        let contexts = members
            .iter()
            .filter_map(CudaProvider::context)
            .collect::<Vec<Arc<CudaContext>>>();
        let available = !ordinals.is_empty() && executors.len() == ordinals.len();
        // One budget for every member, before anything is pinned (the arenas and the routed
        // servers are made at the first call).
        let pinned = crate::pinned_host::PinnedBudget::new(
            executors
                .iter()
                .map(|executor| executor.device_id().clone())
                .collect(),
        );
        if available {
            for executor in &executors {
                executor.join_pinned_budget(&pinned);
            }
        }
        if available {
            for (from, executor) in contexts.iter().zip(&executors) {
                let mut reaches_every_peer = true;
                for to in &contexts {
                    if Arc::ptr_eq(from, to) {
                        continue;
                    }
                    let enabled = crate::peer::device_can_access_peer(from, to).unwrap_or(false)
                        && crate::peer::enable_peer_access(from, to).is_ok();
                    reaches_every_peer &= enabled;
                }
                // Reductions and copies then read peers' memory directly,
                // in Kernels a step capture records.
                executor.set_peer_access(reaches_every_peer);
            }
        }
        Self {
            metadata: crate::provider::cuda_provider_metadata_for(&provider_name),
            devices: if available { devices } else { Vec::new() },
            contexts: if available { contexts } else { Vec::new() },
            executor: available.then(|| {
                Arc::new(CudaMultiExecutor {
                    provider_name,
                    members: executors,
                    placement: Mutex::new(None),
                    residency: Mutex::new(Residency::default()),
                    completed: Mutex::new(BTreeMap::new()),
                    next_execution: std::sync::atomic::AtomicU64::new(0),
                    capture: Mutex::new(CaptureState::default()),
                    tensor_parallel: Mutex::new(None),
                    pinned,
                })
            }),
        }
    }

    pub fn is_available(&self) -> bool {
        self.executor.is_some()
    }

    pub fn executor(&self) -> Option<Arc<CudaMultiExecutor>> {
        self.executor.clone()
    }

    /// Each GPU's free memory in bytes, in the order of the ordinals
    /// (`None` where the driver does not say): a diagnostic, never part of
    /// the portable Provider contract.
    pub fn free_memory(&self) -> Vec<Option<u64>> {
        self.contexts
            .iter()
            .map(|context| context.mem_get_info().ok().map(|(free, _)| free as u64))
            .collect()
    }
}

impl ProviderExpertPopularityApi for CudaMultiExecutor {
    /// Seeds every member's arena from the offer, each with the layers it holds, when
    /// `expert_priors` is on and no explicit ranking is in force. Every member is tried; the
    /// first error is returned.
    fn offer_expert_ranking(&self, ranking: &ExpertRanking) -> Result<(), ProviderExecutionError> {
        let switch_on = self
            .members
            .first()
            .is_some_and(|m| m.tuned().expert_priors());
        let seed = crate::kernels::seed_for_offer(switch_on, ranking).map_err(|error| {
            self.error(
                ProviderExecutionPhase::Prepare,
                format!("the offered expert ranking is not usable: {error}"),
            )
        })?;
        let Some(seed) = seed else {
            return Ok(());
        };
        let mut first = None;
        for (ordinal, member) in self.members.iter().enumerate() {
            if let Err(error) = member.seed_expert_cache_with(&seed) {
                first.get_or_insert_with(|| {
                    self.error(
                        ProviderExecutionPhase::Prepare,
                        format!("seeding the expert cache of member {ordinal} failed: {error}"),
                    )
                });
            }
        }
        first.map_or(Ok(()), Err)
    }
}

impl Provider for CudaMultiProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        Ok(())
    }

    fn health(&self) -> ProviderHealth {
        if self.executor.is_some() {
            ProviderHealth::Available
        } else {
            ProviderHealth::Unavailable
        }
    }

    fn devices(&self) -> Vec<Arc<dyn Device>> {
        self.devices
            .iter()
            .map(|device| device.clone() as Arc<dyn Device>)
            .collect()
    }

    /// Kernels are advertised on the first GPU: the Runtime selects them
    /// there, and this Provider runs each invocation where its weights are.
    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        match self.devices.first() {
            // Without the by-row operators: a shared pass writes the stores
            // of several sessions, which this Provider does not place.
            Some(device) => cuda_kernel_advertisements(&device.metadata.id, &self.metadata.name)
                .into_iter()
                .filter(|kernel| {
                    !matches!(kernel.id.name.as_str(), "rope-by-row" | "attention-by-row")
                })
                .collect(),
            None => Vec::new(),
        }
    }

    fn initialize(&self) -> Result<(), ProviderError> {
        Ok(())
    }

    fn shutdown(&self) -> Result<(), ProviderError> {
        Ok(())
    }

    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.executor
            .clone()
            .map(|executor| executor as Arc<dyn ProviderExecutionApi>)
    }

    fn expert_popularity_api(&self) -> Option<Arc<dyn ProviderExpertPopularityApi>> {
        self.executor
            .clone()
            .map(|executor| executor as Arc<dyn ProviderExpertPopularityApi>)
    }

    /// The figure of the member whose Device is `device` ([`CudaExecutor::free_memory_bytes`]):
    /// each GPU has its own memory, pool and expert cache, so another member's says nothing.
    /// Unknown while any member captures: one thread captures a step on several members at once,
    /// and CUDA does not list the calls it forbids that thread meanwhile.
    fn free_memory_bytes(&self, device: &DeviceId) -> Option<u64> {
        let members = &self.executor.as_ref()?.members;
        let member = members.iter().find(|member| member.device_id() == device)?;
        if members.iter().any(|member| member.is_capturing()) {
            return None;
        }
        member.free_memory_bytes()
    }

    /// The figure of the member whose Device is `device` ([`CudaExecutor::hardware_identity`]).
    /// Unknown while any member captures, for the same reason as [`Self::free_memory_bytes`]:
    /// the architecture and driver queries are not confirmed safe during another Device's capture.
    fn hardware_identity(&self, device: &DeviceId) -> Option<HardwareIdentity> {
        let members = &self.executor.as_ref()?.members;
        let member = members.iter().find(|member| member.device_id() == device)?;
        if members.iter().any(|member| member.is_capturing()) {
            return None;
        }
        member.hardware_identity()
    }
}
