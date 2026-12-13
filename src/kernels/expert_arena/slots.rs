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

use cudarc::driver::{CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits};
use magnetar_core::TensorResourceId;
use magnetar_provider_api::ExpertTable;
use magnetar_provider_api::operator_semantics::MoeRouting;
use magnetar_provider_api::packed_weight::PackedWeightFormat;

use super::{Class, ExpertArena, ExpertRefs, GROUPED_MAX, groupable};
use crate::error::CudaError;
use crate::kernels::iq_format;
use crate::kernels::{CudaDeviceBuffer, CudaKernels, INT8_SCRATCH_VALUES, Q8_MATMUL_WARPS};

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
    pub(super) fn sync_slot_tables(
        &mut self,
        kernels: &CudaKernels,
        tables: [&TensorResourceId; 3],
        experts: u64,
    ) -> Result<(), CudaError> {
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
                let device = kernels.stream.clone_htod(&shadow)?;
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
                kernels
                    .stream
                    .memcpy_htod(&table.shadow, &mut table.device)?;
                table.dirty = false;
            }
        }
        Ok(())
    }
}

/// What a routed layer left on the Device, to read back.
pub(in crate::kernels) struct RoutedLayer {
    indices: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    slots: CudaSlice<ExpertSlots>,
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

impl CudaKernels {
    /// One token through the experts the Device's router chooses from `logits` (a `[1, experts]`
    /// row on the Device), in the launches of `arena_experts_decode` but with the experts'
    /// places read from the slot tables on the Device: `moe_route_kernel`,
    /// `experts_lookup_kernel`, the activations' quantization, then the three grouped Kernels
    /// over `top_k` positions (an expert the arena does not hold, or one held elsewhere, leaves
    /// its position empty and adds nothing). The routed experts' weights are the router's.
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
        [hidden, inter]: [u64; 2],
    ) -> Result<Option<RoutedLayer>, CudaError> {
        let MoeRouting {
            experts,
            top_k,
            normalize,
        } = routing;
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
            return Ok(None);
        }
        let code: i32 = match classes[0].0 {
            PackedWeightFormat::Iq1M => 5,
            other => match iq_format(other) {
                Some(code) => code,
                None => return Ok(None),
            },
        };
        let [(gate_id, _), (up_id, _), (down_id, _)] = tables;
        arena.sync_slot_tables(self, [gate_id, up_id, down_id], experts)?;

        let mut indices = self.stream.alloc_zeros::<i32>(top_k as usize)?;
        let mut weights = self.stream.alloc_zeros::<f32>(top_k as usize)?;
        self.moe_route(
            logits,
            &mut indices,
            &mut weights,
            [1, experts, top_k, 0, experts],
            i32::from(normalize),
            0,
        )?;
        let mut slots = self.stream.alloc_zeros::<ExpertSlots>(1)?;
        {
            let gate = &arena.slot_tables[gate_id].device;
            let up = &arena.slot_tables[up_id].device;
            let down = &arena.slot_tables[down_id].device;
            let func = self.function("experts_lookup_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&indices)
                .arg(&weights)
                .arg(&top_k)
                .arg(gate)
                .arg(up)
                .arg(down)
                .arg(&mut slots);
            let config = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(config) }?;
        }
        let count = top_k;
        let mut activated = self.alloc_output((count * inter) as usize)?;
        {
            let Some(guard) = self.quantize_activations(h, 1, hidden)? else {
                return Ok(None);
            };
            let scratch = guard.as_ref().expect("quantized above");
            let func = self.function("experts_gated_int8_dev_kernel")?;
            let mut args = self.stream.launch_builder(&func);
            args.arg(&code)
                .arg(&scratch.values)
                .arg(&scratch.scales)
                .arg(&arena.quants)
                .arg(&arena.scales)
                .arg(&slots)
                .arg(&mut activated)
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
        let activated = CudaDeviceBuffer {
            slice: activated,
            shape: vec![count, inter],
            bf16: None,
            q8: None,
            tq: None,
        };
        let mut projected = self.alloc_output((count * hidden) as usize)?;
        {
            let Some(guard) = self.quantize_activations(&activated, count, inter)? else {
                return Err(CudaError::new(
                    crate::error::CudaErrorCode::ShapeUnsupported,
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
                .arg(&slots)
                .arg(&mut projected)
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
        args.arg(&projected)
            .arg(&slots)
            .arg(&mut *out)
            .arg(&count)
            .arg(&hidden);
        unsafe { args.launch(LaunchConfig::for_num_elems(hidden as u32)) }?;
        Ok(Some(RoutedLayer {
            indices,
            weights,
            slots,
        }))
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
