//! The buffers a CUDA executor holds, with a host copy of the small vectors
//! written from the host: `rope-by-row` and `attention-by-row` read their
//! rows' positions on the host.

use std::collections::BTreeMap;
use std::ops::Deref;

use magnetar_core::TensorResourceId;
use magnetar_core::operator::ATTENTION_BY_ROW_MAX_ROWS;
use magnetar_provider_api::HostTensor;

use crate::error::CudaError;
use crate::kernels::{CudaDeviceBuffer, CudaKernels};

/// The map of the buffers. It is read as a map, and changed only through the
/// methods here, each of which forgets the host copy of the resource: whatever
/// writes a buffer cannot leave a stale one.
#[derive(Default)]
pub(super) struct Resident {
    buffers: BTreeMap<TensorResourceId, CudaDeviceBuffer>,
    host_vectors: BTreeMap<TensorResourceId, Vec<f32>>,
    changes: u64,
}

impl Deref for Resident {
    type Target = BTreeMap<TensorResourceId, CudaDeviceBuffer>;

    fn deref(&self) -> &Self::Target {
        &self.buffers
    }
}

impl Resident {
    pub(super) fn insert(&mut self, id: TensorResourceId, buffer: CudaDeviceBuffer) {
        self.changes += 1;
        self.host_vectors.remove(&id);
        self.buffers.insert(id, buffer);
    }

    pub(super) fn remove(&mut self, id: &TensorResourceId) -> Option<CudaDeviceBuffer> {
        self.host_vectors.remove(id);
        let removed = self.buffers.remove(id);
        self.changes += u64::from(removed.is_some());
        removed
    }

    pub(super) fn get_mut(&mut self, id: &TensorResourceId) -> Option<&mut CudaDeviceBuffer> {
        self.changes += 1;
        self.host_vectors.remove(id);
        self.buffers.get_mut(id)
    }

    /// Writes `tensor` over the values of `id`, whose buffer stays the same.
    pub(super) fn overwrite(
        &mut self,
        kernels: &CudaKernels,
        id: &TensorResourceId,
        tensor: &HostTensor,
    ) -> Result<(), CudaError> {
        self.host_vectors.remove(id);
        let buffer = (self.buffers.get_mut(id)).expect("the caller checked the resource");
        kernels.write_into(buffer, &tensor.data)?;
        self.written_from_host(id, tensor);
        Ok(())
    }

    /// Changes whenever a buffer may have come, gone, moved or been replaced:
    /// at the same count, each resource has the buffer it had.
    pub(super) fn changes(&self) -> u64 {
        self.changes
    }

    /// Records that the buffer of `id` now holds `tensor`, written from the
    /// host.
    pub(super) fn written_from_host(&mut self, id: &TensorResourceId, tensor: &HostTensor) {
        if tensor.shape.len() == 1 && tensor.data.len() <= ATTENTION_BY_ROW_MAX_ROWS {
            self.host_vectors.insert(id.clone(), tensor.data.clone());
        }
    }

    /// The values of `id`, when they are still those the host wrote.
    pub(super) fn host_vector(&self, id: &TensorResourceId) -> Option<&[f32]> {
        self.host_vectors.get(id).map(Vec::as_slice)
    }
}
