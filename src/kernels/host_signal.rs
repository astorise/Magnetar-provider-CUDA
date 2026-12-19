//! The words a captured layer shares with the host while it waits for its missed experts
//! (`explore-component-kernel-ir-and-device-routing`, task 2.6): page-locked host memory the
//! Device reads and writes through its own address for it.
//!
//! After a layer's lookup, `experts_signal_kernel` copies the list of the experts the arena did
//! not hold into [`SignalWords`] and sets `request` (the host clears it when it takes the
//! request); when there are none it writes `flag`
//! itself. The stream's wait, `experts_wait_reset_kernel` (a kernel that polls `flag`), ends when
//! `flag` is 1, the host writing it after it served the misses ([`HostSignal::release`]); the same
//! kernel closes it again before the next layer.

use std::ffi::c_void;
use std::sync::atomic::{Ordering, fence};

use cudarc::driver::sys;

use super::CudaKernels;
use super::expert_arena::GROUPED_MAX;
use crate::error::{CudaError, CudaErrorCode};

/// The host's view of the Kernels' `HostSignal`.
#[repr(C)]
struct SignalWords {
    /// Set by the Device when a layer has missed experts, cleared by the host.
    request: u32,
    /// What the stream's wait polls: 1 releases it.
    flag: u32,
    /// How many experts of the layer the arena did not hold, and which.
    missed: u32,
    /// How many experts the router chose, and which, held or not.
    chosen: u32,
    /// Which layer of a captured step asked.
    layer: u32,
    /// How many layers' waits the Device has passed (written by the wait kernel alone).
    passed: u32,
    miss_expert: [i32; GROUPED_MAX],
    chosen_expert: [i32; GROUPED_MAX],
}

/// One layer's shared words, in mapped host memory, valid on the Device that allocated them.
pub struct HostSignal {
    host: *mut SignalWords,
    device: u64,
    /// The words' page in the Provider's pinned host memory budget (reserved first when the
    /// quota arrives, `govern-provider-tuning-and-host-memory` P2), given back with them.
    _pinned: crate::pinned_host::Pinned,
}

// SAFETY: the words are plain integers in page-locked memory, read and written only through
// volatile accesses (and by the Device).
unsafe impl Send for HostSignal {}
// SAFETY: as above.
unsafe impl Sync for HostSignal {}

impl HostSignal {
    /// Allocates the words, zeroed, on `kernels`' Device.
    pub fn new(kernels: &CudaKernels) -> Result<Self, CudaError> {
        let pinned = kernels
            .pinned_account()
            .reserve_signal()
            .map_err(|refused| {
                CudaError::new(CudaErrorCode::HostMemoryQuota, refused.to_string())
            })?;
        kernels.stream.context().bind_to_thread()?;
        let mut host: *mut c_void = std::ptr::null_mut();
        // SAFETY: a valid out pointer; the context is current on this thread.
        let allocated = unsafe {
            sys::cuMemHostAlloc(
                &mut host,
                std::mem::size_of::<SignalWords>(),
                sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE,
            )
        };
        if allocated != sys::CUresult::CUDA_SUCCESS {
            return Err(CudaError::new(
                CudaErrorCode::DriverFailed,
                format!("cuMemHostAlloc of the layer's shared words failed: {allocated:?}"),
            ));
        }
        // SAFETY: the allocation is `size_of::<SignalWords>()` bytes.
        unsafe { std::ptr::write_bytes(host.cast::<u8>(), 0, std::mem::size_of::<SignalWords>()) };
        let mut device: sys::CUdeviceptr = 0;
        // SAFETY: a valid out pointer and a mapped allocation.
        let mapped = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut device, host, 0) };
        if mapped != sys::CUresult::CUDA_SUCCESS {
            // SAFETY: allocated above by `cuMemHostAlloc`.
            unsafe { sys::cuMemFreeHost(host) };
            return Err(CudaError::new(
                CudaErrorCode::DriverFailed,
                format!("cuMemHostGetDevicePointer of the layer's shared words failed: {mapped:?}"),
            ));
        }
        Ok(Self {
            host: host.cast(),
            device,
            _pinned: pinned,
        })
    }

    /// The address the Kernels write through.
    pub(in crate::kernels) fn device_address(&self) -> u64 {
        self.device
    }

    /// Whether the layer asked the host to serve missed experts and the host has not taken the
    /// request yet.
    pub fn requested(&self) -> bool {
        // SAFETY: `host` points at the live allocation.
        let requested = unsafe { std::ptr::read_volatile(&raw const (*self.host).request) } != 0;
        // What the Device wrote before setting the word is read after it.
        fence(Ordering::Acquire);
        requested
    }

    /// Takes the request: the Device sets the word again for the next layer's, only after the
    /// host has released this one's wait.
    pub fn take_request(&self) {
        // SAFETY: `host` points at the live allocation.
        unsafe { std::ptr::write_volatile(&raw mut (*self.host).request, 0) };
        fence(Ordering::SeqCst);
    }

    /// The three words as the host reads them now: request, flag and how many experts missed.
    pub fn snapshot(&self) -> (u32, u32, u32) {
        // SAFETY: `host` points at the live allocation.
        unsafe {
            (
                std::ptr::read_volatile(&raw const (*self.host).request),
                std::ptr::read_volatile(&raw const (*self.host).flag),
                std::ptr::read_volatile(&raw const (*self.host).missed),
            )
        }
    }

    /// How many waits of routed layers the stream has passed since the words were allocated,
    /// counted modulo 2^32 by the wait kernel: read from the words in host memory, with no call
    /// into the driver, so that it can be asked while a launch of another thread holds the
    /// driver's locks.
    pub fn passed(&self) -> u32 {
        // SAFETY: `host` points at the live allocation.
        let passed = unsafe { std::ptr::read_volatile(&raw const (*self.host).passed) };
        // What the Device wrote before it counted the wait is read after it.
        fence(Ordering::Acquire);
        passed
    }

    /// The layer of the captured step that made the latest request (0 for a single layer).
    pub fn layer(&self) -> usize {
        fence(Ordering::Acquire);
        // SAFETY: `host` points at the live allocation; written before `request`, as the list is.
        unsafe { std::ptr::read_volatile(&raw const (*self.host).layer) as usize }
    }

    /// The experts the latest request asks for, in the router's order.
    pub fn missed(&self) -> Vec<u64> {
        fence(Ordering::Acquire);
        // SAFETY: `host` points at the live allocation; the Device wrote the list before it
        // bumped `request`, which the caller read first.
        unsafe {
            let count = std::ptr::read_volatile(&raw const (*self.host).missed) as usize;
            (0..count.min(GROUPED_MAX))
                .map(|at| std::ptr::read_volatile(&raw const (*self.host).miss_expert[at]) as u64)
                .collect()
        }
    }

    /// Every expert the router chose for the latest request, held or missed: the ones the layer
    /// reads after its wait, which serving the misses must not evict.
    pub fn chosen(&self) -> Vec<u64> {
        fence(Ordering::Acquire);
        // SAFETY: as for [`Self::missed`].
        unsafe {
            let count = std::ptr::read_volatile(&raw const (*self.host).chosen) as usize;
            (0..count.min(GROUPED_MAX))
                .map(|at| std::ptr::read_volatile(&raw const (*self.host).chosen_expert[at]) as u64)
                .collect()
        }
    }

    /// Closes both words, as they are between two layers: what the executor does once it has let
    /// the waits of a stuck stream through and the stream is idle, so that no `flag` left set
    /// lets the next layer's wait pass without its experts.
    pub fn reset(&self) {
        // SAFETY: `host` points at the live allocation.
        unsafe {
            std::ptr::write_volatile(&raw mut (*self.host).request, 0);
            std::ptr::write_volatile(&raw mut (*self.host).flag, 0);
        }
        fence(Ordering::SeqCst);
    }

    /// Ends the wait of the layer: its missed experts are resident and the slot tables current.
    pub fn release(&self) {
        fence(Ordering::Release);
        // SAFETY: `host` points at the live allocation.
        unsafe { std::ptr::write_volatile(&raw mut (*self.host).flag, 1) };
        fence(Ordering::SeqCst);
    }
}

#[cfg(test)]
impl HostSignal {
    /// Queues the stream's wait on `kernels` and nothing else: a wait nobody answers, for the
    /// tests of what the executor does with a stream that stays held.
    pub(crate) fn enqueue_wait(&self, kernels: &CudaKernels) -> Result<(), CudaError> {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        let func = kernels.function("experts_wait_reset_kernel")?;
        let mut args = kernels.stream.launch_builder(&func);
        args.arg(&self.device);
        let one_thread = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the kernel takes the address of this signal's words, which outlive it.
        unsafe { args.launch(one_thread) }?;
        Ok(())
    }
}

impl Drop for HostSignal {
    fn drop(&mut self) {
        // SAFETY: allocated by `cuMemHostAlloc`; freeing it needs a context, which the
        // allocation's own is, current on this thread or not (the result is ignored: the
        // process may be tearing the driver down).
        unsafe { sys::cuMemFreeHost(self.host.cast()) };
    }
}
