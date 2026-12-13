//! The arena as the Device sees it (`explore-component-kernel-ir-and-device-routing`, task 2.5):
//! a table of each matrix's slot kept in Device memory, and one token's layer routed, resolved
//! and run from it without the host in between.
//!
//! A decode step took the host 80 to 100 us a layer to route the logits it had downloaded,
//! find the slots of the chosen experts and launch their Kernels with those slots as arguments.
//! Here the router's own Kernel (`moe_route_kernel`) chooses, `experts_lookup_kernel` reads the
//! slot tables and leaves the six offsets of each resident expert, in expert order, and the list
//! of the experts the arena does not hold; the grouped Kernels read their places from that
//! output. Nothing in the launches needs a host value, so they can sit in a captured graph
//! (stage 2, which serves the missing experts, builds on this).

use std::collections::HashMap;

use cudarc::driver::sys;
use cudarc::driver::{
    CudaGraph, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
};
use magnetar_core::TensorResourceId;
use magnetar_provider_api::ExpertTable;
use magnetar_provider_api::operator_semantics::MoeRouting;
use magnetar_provider_api::packed_weight::PackedWeightFormat;

use super::{Class, ExpertArena, ExpertRefs, GROUPED_MAX, GroupLookup, Job, Load, groupable};
use crate::error::{CudaError, CudaErrorCode};
use crate::kernels::iq_format;
use crate::kernels::{
    CudaDeviceBuffer, CudaKernels, HostSignal, INT8_SCRATCH_VALUES, Q8_MATMUL_WARPS,
};

/// What a table holds for a matrix the arena does not: no slot's quants offset equals it
/// (`EXPERT_ABSENT` in the Kernels).
pub(super) const ABSENT: u64 = u64::MAX;

/// What `experts_lookup_kernel` leaves, laid out as the Kernels' `ExpertSlots`: the places of
/// the experts a router chose, in expert order and padded to `top_k` with absent ones, then how
/// many experts the router chose here and how many of them the arena did not hold, with their
/// indices and weights in the router's order.
#[repr(C)]
#[derive(Clone, Copy)]
struct ExpertSlots {
    refs: ExpertRefs,
    chosen: u32,
    missed: u32,
    miss_expert: [i32; GROUPED_MAX],
    miss_weight: [f32; GROUPED_MAX],
    /// The experts the router chose, in the router's order, `chosen` of them.
    chosen_expert: [i32; GROUPED_MAX],
}

// SAFETY: plain numbers, laid out as the Kernels' `ExpertSlots`.
unsafe impl DeviceRepr for ExpertSlots {}
// SAFETY: every field is valid as all zero bits.
unsafe impl ValidAsZeroBits for ExpertSlots {}

/// One matrix table's slots on the Device: two numbers an expert (its slot's quants offset in
/// bytes, its scales offset in floats), [`ABSENT`] for an expert the arena does not hold.
/// The host keeps the numbers and uploads them when a lookup changed them.
pub(super) struct SlotTable {
    shadow: Vec<u64>,
    device: CudaSlice<u64>,
    dirty: bool,
}

impl ExpertArena {
    /// Notes that `key`'s matrix now sits in `slot` of `class`, for a table the Device already
    /// holds (one it does not hold yet is built from the entries when it is first needed).
    pub(super) fn note_resident(
        &mut self,
        key: &(TensorResourceId, u64),
        class: Class,
        slot: usize,
    ) {
        let (Some(table), Some(region)) =
            (self.slot_tables.get_mut(&key.0), self.classes.get(&class))
        else {
            return;
        };
        let at = 2 * key.1 as usize;
        if let Some(cell) = table.shadow.get_mut(at..at + 2) {
            cell[0] = (region.quants_base + slot * region.layout.quants as usize) as u64;
            cell[1] = (region.scales_base + slot * region.layout.scales as usize) as u64;
            table.dirty = true;
        }
    }

    /// Notes that `key`'s matrix left the arena.
    pub(super) fn note_absent(&mut self, key: &(TensorResourceId, u64)) {
        let Some(table) = self.slot_tables.get_mut(&key.0) else {
            return;
        };
        let at = 2 * key.1 as usize;
        if let Some(cell) = table.shadow.get_mut(at..at + 2) {
            cell.fill(ABSENT);
            table.dirty = true;
        }
    }

    /// Makes the Device's slot tables of these three matrices (`experts` entries each) current,
    /// on the Kernels' stream so that they follow the unpacking Kernels queued there.
    pub(in crate::kernels) fn sync_slot_tables(
        &mut self,
        kernels: &CudaKernels,
        tables: [&TensorResourceId; 3],
        experts: u64,
    ) -> Result<(), CudaError> {
        let stream = kernels.stream.clone();
        self.sync_slot_tables_on(&stream, kernels, tables, experts)
    }

    /// Whether the Device holds a current slot table for each of `tables`: built, and not changed
    /// by a load or an eviction since its last upload.
    pub(in crate::kernels) fn slot_tables_current(&self, tables: [&TensorResourceId; 3]) -> bool {
        tables
            .iter()
            .all(|id| self.slot_tables.get(*id).is_some_and(|table| !table.dirty))
    }

    /// Uploads, on `stream`, every slot table of the Device that a load or an eviction changed.
    /// A load for one layer of a captured step can evict the experts of another layer, whose
    /// table is then out of date on the Device: its next lookup would find the expert held in a
    /// slot that now holds another one.
    pub(super) fn sync_dirty_slot_tables_on(
        &mut self,
        stream: &std::sync::Arc<CudaStream>,
    ) -> Result<(), CudaError> {
        for table in self.slot_tables.values_mut().filter(|table| table.dirty) {
            stream.memcpy_htod(&table.shadow, &mut table.device)?;
            table.dirty = false;
        }
        Ok(())
    }

    /// [`Self::sync_slot_tables`] on `stream`: the copy stream when a captured layer waits on
    /// the Kernels' (an upload queued there would wait behind the wait).
    pub(super) fn sync_slot_tables_on(
        &mut self,
        stream: &std::sync::Arc<CudaStream>,
        kernels: &CudaKernels,
        tables: [&TensorResourceId; 3],
        experts: u64,
    ) -> Result<(), CudaError> {
        let _ = kernels;
        for id in tables {
            if !self.slot_tables.contains_key(id) {
                let mut shadow = vec![ABSENT; 2 * experts as usize];
                for (entry_id, expert) in self.entries.keys() {
                    if entry_id != id || *expert >= experts {
                        continue;
                    }
                    if let Some((_, quants, scales)) = self.slot_of(id, *expert) {
                        shadow[2 * *expert as usize] = quants;
                        shadow[2 * *expert as usize + 1] = scales;
                    }
                }
                let device = stream.clone_htod(&shadow)?;
                self.slot_tables.insert(
                    id.clone(),
                    SlotTable {
                        shadow,
                        device,
                        dirty: false,
                    },
                );
            }
            let table = self.slot_tables.get_mut(id).expect("built above");
            if table.dirty {
                stream.memcpy_htod(&table.shadow, &mut table.device)?;
                table.dirty = false;
            }
        }
        Ok(())
    }
}

/// What a routed layer works in on the Device, and what it leaves there to read back: allocated
/// once, so that its launches can be captured into a graph and replayed.
pub(in crate::kernels) struct RoutedLayer {
    indices: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    slots: CudaSlice<ExpertSlots>,
    activated: CudaDeviceBuffer,
    projected: CudaSlice<f32>,
}

/// A routed layer read back on the host.
pub(in crate::kernels) struct RoutedReport {
    /// The experts the Device's router chose, in the router's order, and their weights.
    pub routed: Vec<i32>,
    pub weights: Vec<f32>,
    /// The chosen experts the arena did not hold, in the router's order, with their weights.
    pub missing: Vec<(u64, f32)>,
    /// The places the grouped launch ran, in order: the quants offset of each expert's gate
    /// (`u64::MAX` for a position that held nothing).
    pub placed: Vec<u64>,
}

impl RoutedLayer {
    pub(in crate::kernels) fn new(
        kernels: &CudaKernels,
        top_k: u64,
        [hidden, inter]: [u64; 2],
    ) -> Result<Self, CudaError> {
        let count = top_k as usize;
        Ok(Self {
            indices: kernels.stream.alloc_zeros::<i32>(count)?,
            weights: kernels.stream.alloc_zeros::<f32>(count)?,
            slots: kernels.stream.alloc_zeros::<ExpertSlots>(1)?,
            activated: CudaDeviceBuffer {
                slice: kernels.stream.alloc_zeros::<f32>(count * inter as usize)?,
                shape: vec![top_k, inter],
                bf16: None,
                q8: None,
                tq: None,
            },
            projected: kernels.stream.alloc_zeros::<f32>(count * hidden as usize)?,
        })
    }

    pub(in crate::kernels) fn read(
        &self,
        kernels: &CudaKernels,
    ) -> Result<RoutedReport, CudaError> {
        kernels.stream.synchronize()?;
        let routed = kernels.stream.clone_dtoh(&self.indices)?;
        let weights = kernels.stream.clone_dtoh(&self.weights)?;
        let slots = kernels.stream.clone_dtoh(&self.slots)?;
        kernels.stream.synchronize()?;
        let slots = &slots[0];
        let top_k = routed.len();
        Ok(RoutedReport {
            routed,
            weights,
            missing: (0..slots.missed as usize)
                .map(|at| (slots.miss_expert[at] as u64, slots.miss_weight[at]))
                .collect(),
            placed: (0..top_k).map(|at| slots.refs.offsets[6 * at]).collect(),
        })
    }
}

/// A routed layer captured into a graph, with the buffers its launches write.
pub(in crate::kernels) struct CapturedLayer {
    graph: CudaGraph,
    layer: RoutedLayer,
}

impl CapturedLayer {
    /// Queues the layer on the Kernels' stream. Its wait ends when the host releases it
    /// ([`HostSignal::release`]), or by itself when the layer missed nothing.
    pub(in crate::kernels) fn launch(&self) -> Result<(), CudaError> {
        self.graph.launch()?;
        Ok(())
    }

    pub(in crate::kernels) fn read(
        &self,
        kernels: &CudaKernels,
    ) -> Result<RoutedReport, CudaError> {
        self.layer.read(kernels)
    }
}

/// What one layer of a captured step reads, and the tables it routes into.
pub(in crate::kernels) struct StepLayer<'a> {
    pub h: &'a CudaDeviceBuffer,
    pub logits: &'a CudaDeviceBuffer,
    pub ids: [&'a TensorResourceId; 3],
}

/// Several routed layers captured into one graph, with the workspace their launches share.
pub(in crate::kernels) struct CapturedStep {
    graph: CudaGraph,
    _workspace: RoutedLayer,
}

impl CapturedStep {
    /// Queues the layers on the Kernels' stream. Each waits until the host serves it
    /// ([`HostSignal::release`]), or by itself when it missed nothing.
    pub(in crate::kernels) fn launch(&self) -> Result<(), CudaError> {
        self.graph.launch()?;
        Ok(())
    }
}

/// How long the host waits for the copy stream to serve a routed layer.
const SERVE_LIMIT: std::time::Duration = std::time::Duration::from_secs(10);

impl ExpertArena {
    /// Loads the matrices of `jobs` the arena does not hold, for a captured layer that waits on
    /// the stream: the copies and the unpacking Kernels run on the copy stream (a load on the
    /// Kernels' stream would queue behind the wait it is meant to end), and so does the upload of
    /// the slot tables, which the call waits for before it returns.
    pub(in crate::kernels) fn serve_misses(
        &mut self,
        kernels: &CudaKernels,
        jobs: &[Job<'_>],
        tables: [&TensorResourceId; 3],
        experts: u64,
        (now, protect_from): (u64, u64),
    ) -> Result<GroupLookup, CudaError> {
        // The events this load replaces are kept, not destroyed, for as long as it runs.
        self.retire_events = true;
        let served =
            self.serve_misses_retiring(kernels, jobs, tables, experts, (now, protect_from));
        self.retire_events = false;
        served
    }

    fn serve_misses_retiring(
        &mut self,
        kernels: &CudaKernels,
        jobs: &[Job<'_>],
        tables: [&TensorResourceId; 3],
        experts: u64,
        (now, protect_from): (u64, u64),
    ) -> Result<GroupLookup, CudaError> {
        let stream = self.copy_stream.clone();
        // Everything queued on the copy stream is done after this, so the events that stand for
        // the staging buffers' last copies are complete: retired without a synchronization or a
        // destruction, neither of which returns while the captured layer's wait is pending.
        stream.synchronize()?;
        for event in self.copied.iter_mut().filter_map(Option::take) {
            self.retired.push(event);
        }
        let found = self.ensure_all(kernels, jobs, now, protect_from, true, Load::Background)?;
        let loaded = self.mark_served(&stream)?;
        self.sync_slot_tables_on(&stream, kernels, tables, experts)?;
        let tabled = self.mark_served(&stream)?;
        // The load may have evicted what other layers' tables point to.
        self.sync_dirty_slot_tables_on(&stream)?;
        let finished = self.mark_served(&stream)?;
        // Waited for by polling the last mark, for at most `SERVE_LIMIT`: a copy stream that does
        // not finish would hold the Device's wait, and with it the stream, for good.
        let waiting = std::time::Instant::now();
        while !self.retired[finished].is_complete() {
            if waiting.elapsed() > SERVE_LIMIT {
                let done = |at: usize| self.retired[at].is_complete();
                return Err(CudaError::new(
                    CudaErrorCode::DriverFailed,
                    format!(
                        "the copy stream did not finish serving a layer in {} s: the loads {}, \
                         the slot tables {}, the other layers' tables {}; the Kernels' stream \
                         is {}",
                        SERVE_LIMIT.as_secs(),
                        if done(loaded) { "done" } else { "not done" },
                        if done(tabled) { "done" } else { "not done" },
                        if done(finished) { "done" } else { "not done" },
                        match kernels.stream_idle() {
                            Ok(true) => "idle",
                            Ok(false) => "busy",
                            Err(_) => "unknown",
                        }
                    ),
                ));
            }
            std::thread::yield_now();
        }
        Ok(found)
    }

    /// An event on `stream` that stands for what is queued on it now, kept with the retired
    /// events (not destroyed while the layer's wait may be pending): its index there.
    fn mark_served(&mut self, stream: &std::sync::Arc<CudaStream>) -> Result<usize, CudaError> {
        let event = stream.record_event(None)?;
        self.retired.push(event);
        Ok(self.retired.len() - 1)
    }
}

impl CudaKernels {
    /// The format code of the grouped Kernels when the layer's forms allow the routed launches
    /// (a checked list, before the first launch), `None` otherwise.
    fn routed_forms(
        &self,
        classes: [Class; 3],
        routing: MoeRouting,
        [hidden, inter]: [u64; 2],
    ) -> Option<i32> {
        let MoeRouting { experts, top_k, .. } = routing;
        if top_k == 0
            || top_k as usize > GROUPED_MAX
            || experts > Self::MOE_ROUTE_MAX_EXPERTS
            || !groupable(classes)
            || !self.int8_activations()
            || !hidden.is_multiple_of(256)
            || !inter.is_multiple_of(64)
            || top_k * inter > INT8_SCRATCH_VALUES
            || self.is_capturing()
        {
            return None;
        }
        match classes[0].0 {
            PackedWeightFormat::Iq1M => Some(5),
            other => iq_format(other),
        }
    }

    /// One token through the experts the Device's router chooses from `logits` (a `[1, experts]`
    /// row on the Device), in the launches of `arena_experts_decode` but with the experts'
    /// places read from the slot tables on the Device: `moe_route_kernel`,
    /// `experts_lookup_kernel`, the activations' quantization, then the three grouped Kernels
    /// over `top_k` positions (an expert the arena does not hold, or one held elsewhere, leaves
    /// its position empty and adds nothing). The routed experts' weights are the router's.
    ///
    /// `None` when the forms do not allow it (the checks come before the first launch, except
    /// that the activations' scratch is taken after the router's and the lookup's).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernels) fn arena_experts_routed(
        &self,
        arena: &mut ExpertArena,
        h: &CudaDeviceBuffer,
        logits: &CudaDeviceBuffer,
        tables: [(&TensorResourceId, &ExpertTable); 3],
        classes: [Class; 3],
        routing: MoeRouting,
        out: &mut CudaSlice<f32>,
        dims: [u64; 2],
    ) -> Result<Option<RoutedLayer>, CudaError> {
        let Some(code) = self.routed_forms(classes, routing, dims) else {
            return Ok(None);
        };
        let [(gate_id, _), (up_id, _), (down_id, _)] = tables;
        let ids = [gate_id, up_id, down_id];
        arena.sync_slot_tables(self, ids, routing.experts)?;
        let mut layer = RoutedLayer::new(self, routing.top_k, dims)?;
        if !self.enqueue_routed(
            arena, h, logits, ids, code, routing, out, dims, &mut layer, None,
        )? {
            return Ok(None);
        }
        Ok(Some(layer))
    }

    /// The routed layer as one graph: the launches of [`Self::arena_experts_routed`] with, after
    /// the lookup, `experts_signal_kernel` (the missed experts to the host, or the release of
    /// the wait when there are none), a wait on `signal`'s flag, its reset, and the lookup again
    /// (the host has made the missed experts resident and the slot tables current by then).
    /// Captured on the Kernels' stream and not launched. Nothing in it allocates: the layer's
    /// buffers and the activations' scratch are taken before the capture starts.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernels) fn capture_routed_layer_into(
        &self,
        arena: &mut ExpertArena,
        h: &CudaDeviceBuffer,
        logits: &CudaDeviceBuffer,
        tables: [(&TensorResourceId, &ExpertTable); 3],
        classes: [Class; 3],
        routing: MoeRouting,
        out: &mut CudaSlice<f32>,
        dims: [u64; 2],
        signal: &HostSignal,
    ) -> Result<Option<CapturedLayer>, CudaError> {
        let Some(code) = self.routed_forms(classes, routing, dims) else {
            return Ok(None);
        };
        let [(gate_id, _), (up_id, _), (down_id, _)] = tables;
        let ids = [gate_id, up_id, down_id];
        arena.sync_slot_tables(self, ids, routing.experts)?;
        let mut layer = RoutedLayer::new(self, routing.top_k, dims)?;
        // The scratch the quantizations share, allocated by the first of them.
        if self.quantize_activations(h, 1, dims[0])?.is_none() {
            return Ok(None);
        }
        self.stream.synchronize()?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        // The combining Kernel adds into `out`, and a graph is replayed over what the last
        // replay left: the layer's output starts from zero each time.
        if let Err(error) = self.stream.memset_zeros(out) {
            let _ = self.stream.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );
            return Err(error.into());
        }
        let enqueued = self.enqueue_routed(
            arena,
            h,
            logits,
            ids,
            code,
            routing,
            out,
            dims,
            &mut layer,
            Some((signal, 0)),
        );
        let graph = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        if !enqueued? {
            return Ok(None);
        }
        let Some(graph) = graph? else {
            return Err(CudaError::new(
                CudaErrorCode::CaptureUnsupported,
                "the routed layer's capture recorded no work",
            ));
        };
        Ok(Some(CapturedLayer { graph, layer }))
    }

    /// One routed layer queued on the Kernels' stream, outside a capture: the launches of
    /// [`Self::capture_routed_layer_into`] without the graph. The layer waits on the stream for
    /// the host to serve its missed experts (`signal`, told this layer as `layer_at`) and the
    /// call returns at once, the host running ahead of the Device. The slot tables of the layer
    /// are those the Device already holds (the caller checked [`ExpertArena::slot_tables_current`]):
    /// an upload queued here, ahead of the layers before it, would overwrite what the host serves
    /// them meanwhile. `false` when the forms do not allow it, with nothing queued.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernels) fn enqueue_routed_async(
        &self,
        arena: &ExpertArena,
        h: &CudaDeviceBuffer,
        logits: &CudaDeviceBuffer,
        ids: [&TensorResourceId; 3],
        classes: [Class; 3],
        routing: MoeRouting,
        out: &mut CudaSlice<f32>,
        dims: [u64; 2],
        workspace: &mut RoutedLayer,
        (signal, layer_at): (&HostSignal, u32),
    ) -> Result<bool, CudaError> {
        let Some(code) = self.routed_forms(classes, routing, dims) else {
            return Ok(false);
        };
        self.enqueue_routed(
            arena,
            h,
            logits,
            ids,
            code,
            routing,
            out,
            dims,
            workspace,
            Some((signal, layer_at)),
        )
    }

    /// Several routed layers as one graph, in order: the launches of
    /// [`Self::capture_routed_layer_into`] for each of `layers` between one `begin_capture` and
    /// one `end_capture`, layer `at` writing `outputs[at]` and telling the host its index
    /// ([`HostSignal::layer`]) when it asks for experts. The layers share one workspace: they run
    /// one after the other on the stream, so each finds the buffers as the one before left them
    /// and overwrites them. Their classes, routing and widths are the same (the caller checks).
    /// Captured on the Kernels' stream and not launched.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernels) fn capture_routed_step_into(
        &self,
        arena: &mut ExpertArena,
        layers: &[StepLayer<'_>],
        outputs: &mut [CudaDeviceBuffer],
        classes: [Class; 3],
        routing: MoeRouting,
        dims: [u64; 2],
        signal: &HostSignal,
    ) -> Result<Option<CapturedStep>, CudaError> {
        debug_assert_eq!(layers.len(), outputs.len());
        let Some(code) = self.routed_forms(classes, routing, dims) else {
            return Ok(None);
        };
        for layer in layers {
            arena.sync_slot_tables(self, layer.ids, routing.experts)?;
        }
        let mut workspace = RoutedLayer::new(self, routing.top_k, dims)?;
        // The scratch the quantizations share, allocated by the first of them.
        let Some(first) = layers.first() else {
            return Ok(None);
        };
        if self.quantize_activations(first.h, 1, dims[0])?.is_none() {
            return Ok(None);
        }
        self.stream.synchronize()?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let mut enqueued: Result<bool, CudaError> = Ok(true);
        for (at, (layer, out)) in layers.iter().zip(outputs.iter_mut()).enumerate() {
            // The combining Kernel adds into the output, and a graph is replayed over what the
            // last replay left.
            enqueued = self
                .stream
                .memset_zeros(&mut out.slice)
                .map_err(CudaError::from)
                .and_then(|()| {
                    self.enqueue_routed(
                        arena,
                        layer.h,
                        layer.logits,
                        layer.ids,
                        code,
                        routing,
                        &mut out.slice,
                        dims,
                        &mut workspace,
                        Some((signal, at as u32)),
                    )
                });
            if !matches!(enqueued, Ok(true)) {
                break;
            }
        }
        let graph = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        if !enqueued? {
            return Ok(None);
        }
        let Some(graph) = graph? else {
            return Err(CudaError::new(
                CudaErrorCode::CaptureUnsupported,
                "the routed step's capture recorded no work",
            ));
        };
        Ok(Some(CapturedStep {
            graph,
            _workspace: workspace,
        }))
    }

    /// The launches, on the Kernels' stream, of one routed layer into `layer`'s buffers and
    /// `out`; false when the activations' scratch is not available. With a `signal`, the wait
    /// for the host sits between two lookups (see [`Self::capture_routed_layer_into`]).
    #[allow(clippy::too_many_arguments)]
    fn enqueue_routed(
        &self,
        arena: &ExpertArena,
        h: &CudaDeviceBuffer,
        logits: &CudaDeviceBuffer,
        [gate_id, up_id, down_id]: [&TensorResourceId; 3],
        code: i32,
        routing: MoeRouting,
        out: &mut CudaSlice<f32>,
        [hidden, inter]: [u64; 2],
        layer: &mut RoutedLayer,
        signal: Option<(&HostSignal, u32)>,
    ) -> Result<bool, CudaError> {
        let MoeRouting {
            experts,
            top_k,
            normalize,
        } = routing;
        self.moe_route(
            logits,
            &mut layer.indices,
            &mut layer.weights,
            [1, experts, top_k, 0, experts],
            i32::from(normalize),
            0,
        )?;
        let lookup = |layer: &mut RoutedLayer| -> Result<(), CudaError> {
            let gate = &arena.slot_tables[gate_id].device;
            let up = &arena.slot_tables[up_id].device;
            let down = &arena.slot_tables[down_id].device;
            let func = self.function("experts_lookup_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&layer.indices)
                .arg(&layer.weights)
                .arg(&top_k)
                .arg(gate)
                .arg(up)
                .arg(down)
                .arg(&mut layer.slots);
            let config = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
            Ok(())
        };
        lookup(layer)?;
        if let Some((signal, layer_at)) = signal {
            let one_thread = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let device = signal.device_address();
            let func = self.function("experts_signal_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            let layer_at = layer_at as i32;
            args.arg(&layer.slots).arg(&device).arg(&layer_at);
            unsafe { args.launch(one_thread) }?;
            // SAFETY: the flag is in mapped host memory that outlives the graph (the caller
            // keeps the `HostSignal`), and the stream is this Kernels' own.
            let waited = unsafe {
                sys::cuStreamWaitValue32_v2(
                    self.stream.cu_stream(),
                    signal.flag_address(),
                    1,
                    sys::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_EQ as u32,
                )
            };
            if waited != sys::CUresult::CUDA_SUCCESS {
                return Err(CudaError::new(
                    CudaErrorCode::DriverFailed,
                    format!("cuStreamWaitValue32 on the layer's flag failed: {waited:?}"),
                ));
            }
            let func = self.function("experts_signal_reset_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&device);
            unsafe { args.launch(one_thread) }?;
            lookup(layer)?;
        }
        let count = top_k;
        {
            let Some(guard) = self.quantize_activations(h, 1, hidden)? else {
                return Ok(false);
            };
            let scratch = guard.as_ref().expect("quantized above");
            let func = self.function("experts_gated_int8_dev_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&code)
                .arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&arena.quants)
                .arg(&arena.scales)
                .arg(&layer.slots)
                .arg(&mut layer.activated.slice)
                .arg(&hidden)
                .arg(&inter);
            let config = LaunchConfig {
                grid_dim: (
                    inter.div_ceil(u64::from(Q8_MATMUL_WARPS)) as u32,
                    count as u32,
                    1,
                ),
                block_dim: (32, Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        }
        {
            let Some(guard) = self.quantize_activations(&layer.activated, count, inter)? else {
                return Err(CudaError::new(
                    CudaErrorCode::ShapeUnsupported,
                    "the experts' activations cannot be quantized to int8",
                ));
            };
            let scratch = guard.as_ref().expect("quantized above");
            let func = self.function("experts_down_q2_0_int8_dev_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&arena.quants)
                .arg(&arena.scales)
                .arg(&layer.slots)
                .arg(&mut layer.projected)
                .arg(&inter)
                .arg(&hidden);
            let config = LaunchConfig {
                grid_dim: (
                    hidden.div_ceil(u64::from(Q8_MATMUL_WARPS)) as u32,
                    count as u32,
                    1,
                ),
                block_dim: (32, Q8_MATMUL_WARPS, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        }
        let func = self.function("experts_combine_dev_kernel")?;
        let mut args = self.stream.launch_builder(&func);
        args.arg(&layer.projected)
            .arg(&layer.slots)
            .arg(&mut *out)
            .arg(&count)
            .arg(&hidden);
        unsafe { args.launch(LaunchConfig::for_num_elems(hidden as u32)) }?;
        Ok(true)
    }
}

/// The tables the arena keeps, by the matrix they describe.
pub(super) type SlotTables = HashMap<TensorResourceId, SlotTable>;

#[cfg(test)]
mod tests {
    use magnetar_provider_api::HostTensor;
    use magnetar_provider_api::operator_semantics::moe_route;

    use crate::kernels::CudaKernels;
    use crate::provider::CudaProvider;

    fn kernels_or_skip() -> Option<CudaKernels> {
        let provider = CudaProvider::new();
        let context = provider.context()?;
        Some(CudaKernels::compile_and_load(&context).expect("the kernels compile"))
    }

    /// Logits that are distinct, that tie everywhere, and that tie at the edge of the top-k,
    /// for `experts` experts: the cases where an order of the Device's reductions or its
    /// tie-breaking could choose another expert than the host's.
    fn cases(experts: usize) -> Vec<(&'static str, Vec<f32>)> {
        let distinct: Vec<f32> = (0..experts)
            .map(|e| ((e as u32).wrapping_mul(2_654_435_761) % 4001) as f32 / 500.0 - 4.0)
            .collect();
        let tied = vec![1.5_f32; experts];
        // Two experts tie for the last places of any top-k below.
        let mut edge: Vec<f32> = (0..experts).map(|e| (e % 7) as f32 * 0.25).collect();
        let (a, b) = (experts / 3, experts - 2);
        edge[a] = 9.0;
        edge[b] = 9.0;
        edge[experts / 2] = 8.0;
        vec![("distinct", distinct), ("tied", tied), ("edge ties", edge)]
    }

    /// The Device's router chooses the experts the host's does, in the same order, for the
    /// expert counts of the tests' fixtures, of the largest the router handled before (256) and
    /// of the export's layers (512); the weights agree to within the `f32` softmax's rounding (the
    /// Device's `expf` and warp sums against the host's `exp` and sequential sum).
    #[test]
    fn the_device_router_chooses_the_experts_the_host_router_does() {
        let Some(kernels) = kernels_or_skip() else {
            return;
        };
        for experts in [8_usize, 256, 512] {
            for top_k in [1_usize, 2, 10] {
                // The router chooses at most as many experts as it has.
                if top_k > experts {
                    continue;
                }
                for normalize in [true, false] {
                    for (name, logits) in cases(experts) {
                        let expected = moe_route(&logits, top_k, normalize);
                        let device = kernels
                            .upload(&HostTensor::new([1, experts as u64], logits.clone()).unwrap())
                            .unwrap();
                        let mut indices = kernels.stream.alloc_zeros::<i32>(top_k).unwrap();
                        let mut weights = kernels.stream.alloc_zeros::<f32>(top_k).unwrap();
                        kernels
                            .moe_route(
                                &device,
                                &mut indices,
                                &mut weights,
                                [1, experts as u64, top_k as u64, 0, experts as u64],
                                i32::from(normalize),
                                0,
                            )
                            .unwrap();
                        let indices = kernels.stream.clone_dtoh(&indices).unwrap();
                        let weights = kernels.stream.clone_dtoh(&weights).unwrap();
                        let chosen: Vec<i32> = expected.iter().map(|(e, _)| *e as i32).collect();
                        let context = format!(
                            "{name} logits, {experts} experts, top {top_k}, normalize {normalize}"
                        );
                        assert_eq!(indices, chosen, "{context}");
                        for ((_, want), got) in expected.iter().zip(&weights) {
                            assert!(
                                (want - got).abs() <= 1e-5 * want.abs().max(1e-3),
                                "{context}: weight {got} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}
