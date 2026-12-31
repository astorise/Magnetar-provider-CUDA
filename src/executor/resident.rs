//! The buffers a CUDA executor holds, with a host copy of the small vectors
//! written from the host: `rope-by-row` and `attention-by-row` read their
//! rows' positions on the host.

use std::collections::BTreeMap;
use std::ops::Deref;

use magnetar_core::TensorResourceId;
use magnetar_core::operator::ATTENTION_BY_ROW_MAX_ROWS;
use magnetar_provider_api::HostTensor;

use crate::kernels::CudaDeviceBuffer;

/// The map of the buffers. It is read as a map, and changed only through the
/// methods here, each of which forgets the host copy of the resource: whatever
/// writes a buffer cannot leave a stale one.
#[derive(Default)]
pub(super) struct Resident {
    buffers: BTreeMap<TensorResourceId, CudaDeviceBuffer>,
    host_vectors: BTreeMap<TensorResourceId, Vec<f32>>,
}

impl Deref for Resident {
    type Target = BTreeMap<TensorResourceId, CudaDeviceBuffer>;

    fn deref(&self) -> &Self::Target {
        &self.buffers
    }
}

impl Resident {
    pub(super) fn insert(&mut self, id: TensorResourceId, buffer: CudaDeviceBuffer) {
        self.host_vectors.remove(&id);
        self.buffers.insert(id, buffer);
    }

    pub(super) fn remove(&mut self, id: &TensorResourceId) -> Option<CudaDeviceBuffer> {
        self.host_vectors.remove(id);
        self.buffers.remove(id)
    }

    pub(super) fn get_mut(&mut self, id: &TensorResourceId) -> Option<&mut CudaDeviceBuffer> {
        self.host_vectors.remove(id);
        self.buffers.get_mut(id)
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
