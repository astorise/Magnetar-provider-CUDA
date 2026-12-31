//! `rope-by-row` and `attention-by-row` (`decode-sessions-in-one-pass`): the
//! decode step of several sessions in one pass, each row launched as its
//! session's own step is; and the replay of a captured pass over the stores
//! of other sessions (`replay-passes-over-any-stores`).

use std::collections::{BTreeMap, BTreeSet};

use magnetar_core::TensorResourceId;
use magnetar_core::operator::ATTENTION_BY_ROW_LEADING_INPUTS;
use magnetar_kernel::{KernelError, KernelInvocation, KernelResult};
use magnetar_provider_api::operator_semantics::{AttentionByRow, PlacedRowStores, row_positions};
use magnetar_provider_api::{HostTensor, StepCaptureId, StepReplayError};

use super::resident::Resident;
use super::{CaptureRecording, CudaExecutor, moved_storage};
use crate::error::{CudaError, CudaErrorCode};
use crate::kernels::{CudaDeviceBuffer, RowWord};

/// The stores of a replay over others, checked, for the next one over the same.
pub(super) struct PlacedReplay {
    /// The count of [`Resident::changes`] they were checked at.
    changes: u64,
    /// The pairs that the replay was given.
    given: Vec<(TensorResourceId, TensorResourceId)>,
    placed: PlacedRowStores,
    /// The address in the place of each captured store's.
    moved: BTreeMap<u64, u64>,
}

/// The input of a by-row operator that holds its rows' positions.
pub(super) fn positions_input(operator: &str) -> Option<usize> {
    match operator {
        "rope-by-row" => Some(1),
        "attention-by-row" => Some(ATTENTION_BY_ROW_LEADING_INPUTS - 1),
        _ => None,
    }
}

/// Refuses a replay at `offset` whose new inputs do not give every row the
/// position it was captured at plus `offset`, the one its launches use.
pub(super) fn check_replayed_positions(
    captured: &BTreeMap<TensorResourceId, Vec<u64>>,
    offset: u64,
    inputs: &[(TensorResourceId, HostTensor)],
) -> Result<(), String> {
    for (resource, rows) in captured {
        let expected: Option<Vec<u64>> = rows.iter().map(|row| row.checked_add(offset)).collect();
        let Some(expected) = expected else {
            return Err(format!("offset {offset} overflows a row position"));
        };
        let mut given = false;
        for (_, tensor) in inputs.iter().filter(|(id, _)| id == resource) {
            given = true;
            if row_positions(tensor, rows.len() as u64).ok().as_ref() != Some(&expected) {
                return Err(format!(
                    "'{resource}' does not give the captured positions {rows:?} plus {offset}"
                ));
            }
        }
        if !given && offset > 0 {
            return Err(format!(
                "a replay at offset {offset} needs new positions for '{resource}'"
            ));
        }
    }
    Ok(())
}

impl CudaExecutor {
    /// The positions of `rows` rows held by `id`: from the host copy, else
    /// read back from the Device, which a step capture refuses.
    pub(super) fn by_row_positions(
        &self,
        storage: &Resident,
        id: &TensorResourceId,
        rows: u64,
    ) -> Result<Vec<u64>, KernelError> {
        let tensor = match storage.host_vector(id) {
            Some(values) => HostTensor::new([values.len() as u64], values.to_vec())
                .map_err(KernelError::from)?,
            None => {
                let buffer = storage.get(id).ok_or_else(|| missing(id))?;
                self.kernels.download(buffer).map_err(KernelError::from)?
            }
        };
        row_positions(&tensor, rows).map_err(KernelError::from)
    }

    /// See [`magnetar_provider_api::ProviderExecutionApi::replay_step_on`].
    pub fn replay_step_on(
        &self,
        id: &StepCaptureId,
        inputs: Vec<(TensorResourceId, HostTensor)>,
        stores: &[(TensorResourceId, TensorResourceId)],
    ) -> Result<(), StepReplayError> {
        let invalidated = |reason: String| StepReplayError::Invalidated { reason };
        let mut state = self.step_capture.lock().unwrap();
        let captured = state
            .captures
            .get_mut(id)
            .ok_or_else(|| invalidated(format!("no step capture '{id}'")))?;
        let mut storage = self.storage.lock().unwrap();
        let recording = &mut captured.recording;
        let kept = (recording.placed.take())
            .filter(|kept| kept.changes == storage.changes() && kept.given == stores);
        let kept = match kept {
            Some(kept) => kept,
            None => self.place_stores(recording, &storage, stores)?,
        };
        let recording = &captured.recording;
        let positions = recording
            .row_stores
            .positions(&kept.placed, &inputs)
            .map_err(invalidated)?;
        self.check_replay_inputs(recording, &inputs)?;
        // One tensor holds every row's position: `place` checked it.
        let captured_at = recording.positions.values().next().cloned();
        let captured_at = captured_at.unwrap_or_default();
        self.write_replay_inputs(&mut storage, inputs)?;
        drop(storage);
        let word = |word| match word {
            RowWord::Position(row) => {
                let now: &u64 = positions.get(row)?;
                Some(now.wrapping_sub(*captured_at.get(row)?))
            }
            RowWord::Store(address) => Some(u64::wrapping_sub(*kept.moved.get(&address)?, address)),
        };
        self.kernels
            .launch_captured_moved(&mut captured.step, word)
            .map_err(|error| self.replay_failed(error))?;
        captured.recording.placed = Some(kept);
        Ok(())
    }

    /// Puts each second store of `stores` in the place of the first, once
    /// every other resource of the captured pass is seen in place.
    fn place_stores(
        &self,
        recording: &CaptureRecording,
        storage: &Resident,
        stores: &[(TensorResourceId, TensorResourceId)],
    ) -> Result<PlacedReplay, StepReplayError> {
        // The launches read and write f32 rows.
        let held = |id: &TensorResourceId| {
            let store = storage.get(id).filter(|store| !store.is_compact())?;
            Some(store.shape.clone())
        };
        let placed = recording
            .row_stores
            .place(stores, held)
            .map_err(|reason| StepReplayError::Invalidated { reason })?;
        let mut moved = BTreeMap::new();
        for (resource, &(address, len)) in &recording.resources {
            let at = |id: &TensorResourceId| {
                let buffer = storage.get(id)?;
                Some((self.kernels.address(buffer), buffer.len()))
            };
            match placed.stores.get(resource) {
                Some((store, _)) => moved.extend(at(store).map(|(now, _)| (address, now))),
                None if at(resource) == Some((address, len)) => {}
                None => return Err(moved_storage(resource)),
            }
        }
        Ok(PlacedReplay {
            changes: storage.changes(),
            given: stores.to_vec(),
            placed,
            moved,
        })
    }

    /// `attention-by-row`: every row is checked before the first store is
    /// written.
    pub(super) fn run_attention_by_row(
        &self,
        invocation: &KernelInvocation,
    ) -> Result<KernelResult, KernelError> {
        let failed = |reason: String| KernelError::KernelExecutionFailed { reason };
        let shapes: Vec<&[u64]> = invocation
            .inputs
            .iter()
            .map(|input| &input.resource.descriptor.shape.dimensions[..])
            .collect();
        let config =
            AttentionByRow::new(&invocation.attributes, &shapes).map_err(KernelError::from)?;
        let ids: Vec<&TensorResourceId> = invocation
            .inputs
            .iter()
            .map(|input| &input.resource.id)
            .collect();
        let (leading, store_ids) = ids.split_at(ATTENTION_BY_ROW_LEADING_INPUTS);
        if store_ids.iter().collect::<BTreeSet<_>>().len() != store_ids.len() {
            return Err(failed("two rows of attention-by-row share a store".into()));
        }
        let output = invocation
            .outputs
            .first()
            .ok_or_else(|| failed("missing output at index 0".into()))?;
        let output_id = &output.resource.id;
        if ids.contains(&output_id) || store_ids.iter().any(|id| leading.contains(id)) {
            return Err(failed(
                "attention-by-row stores must be distinct from its other operands".into(),
            ));
        }
        let output_shape = [config.rows, config.head_count * config.head_dimension];
        if output.resource.descriptor.shape.dimensions != output_shape {
            return Err(failed(format!(
                "attention-by-row gives {output_shape:?}, not the output shape declared"
            )));
        }

        let buffer = {
            let mut storage = self.storage.lock().unwrap();
            for (index, (id, shape)) in ids.iter().zip(&shapes).enumerate() {
                let buffer = storage.get(*id).ok_or_else(|| missing(id))?;
                if buffer.shape != *shape {
                    return Err(failed(format!(
                        "'{id}' holds {:?} where {shape:?} is declared",
                        buffer.shape
                    )));
                }
                // All but the positions, which no Kernel reads.
                if index != ATTENTION_BY_ROW_LEADING_INPUTS - 1 && buffer.is_compact() {
                    return Err(KernelError::from(CudaError::new(
                        CudaErrorCode::DTypeUnsupported,
                        format!("attention-by-row takes f32 activations and stores, not '{id}'"),
                    )));
                }
            }
            let held = self.by_row_positions(&storage, leading[3], config.rows)?;
            let pairs = shapes[ATTENTION_BY_ROW_LEADING_INPUTS..].as_chunks::<2>().0;
            for (row, pair) in pairs.iter().enumerate() {
                config
                    .check_room(row, held[row], pair[0][0])
                    .map_err(KernelError::from)?;
            }
            // Out of the map while they are written, and back whatever
            // happens: the rows a failed pass wrote are past every session's.
            let mut stores: Vec<CudaDeviceBuffer> = store_ids
                .iter()
                .map(|id| storage.remove(id).expect("checked above"))
                .collect();
            let operand = |index: usize| storage.get(leading[index]).expect("checked above");
            let buffer = self.kernels.attention_by_row(
                &config,
                [operand(0), operand(1), operand(2)],
                &held,
                &mut stores,
            );
            for (id, store) in store_ids.iter().zip(stores) {
                storage.insert((*id).clone(), store);
            }
            buffer.map_err(KernelError::from)?
        };
        let descriptor = self.store_output(invocation, 0, buffer)?;
        let mut result = KernelResult::success(invocation.id.clone());
        result
            .output_readiness
            .insert(descriptor.id.to_string(), true);
        result.updated_resources.push(descriptor);
        Ok(result)
    }
}

fn missing(id: &TensorResourceId) -> KernelError {
    KernelError::KernelExecutionFailed {
        reason: format!("no materialized data for input resource {id}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn positions(values: &[f32]) -> (TensorResourceId, HostTensor) {
        let tensor = HostTensor::new([values.len() as u64], values.to_vec()).unwrap();
        (TensorResourceId::new("positions"), tensor)
    }

    fn check(offset: u64, inputs: &[(TensorResourceId, HostTensor)]) -> Result<(), String> {
        let captured = BTreeMap::from([(TensorResourceId::new("positions"), vec![3, 127])]);
        check_replayed_positions(&captured, offset, inputs)
    }

    #[test]
    fn a_replay_takes_every_captured_position_advanced_by_its_offset() {
        assert!(check(2, &[positions(&[5.0, 129.0])]).is_ok());
        assert!(check(0, &[]).is_ok());
        for wrong in [&[5.0, 128.0][..], &[3.0, 127.0], &[5.5, 129.0], &[5.0]] {
            assert!(check(2, &[positions(wrong)]).is_err(), "{wrong:?}");
        }
        assert!(check(1, &[]).is_err());
        assert!(check(u64::MAX, &[positions(&[5.0, 129.0])]).is_err());
    }
}
