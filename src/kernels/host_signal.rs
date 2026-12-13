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
    miss_expert: [i32; GROUPED_MAX],
    chosen_expert: [i32; GROUPED_MAX],
}

/// One layer's shared words, in mapped host memory, valid on the Device that allocated them.
pub struct HostSignal {
    host: *mut SignalWords,
    device: u64,
}

// SAFETY: the words are plain integers in page-locked memory, read and written only through
// volatile accesses (and by the Device).
unsafe impl Send for HostSignal {}
// SAFETY: as above.
unsafe impl Sync for HostSignal {}

impl HostSignal {
    /// Allocates the words, zeroed, on `kernels`' Device.
    pub fn new(kernels: &CudaKernels) -> Result<Self, CudaError> {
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

    /// Ends the wait of the layer: its missed experts are resident and the slot tables current.
    pub fn release(&self) {
        fence(Ordering::Release);
        // SAFETY: `host` points at the live allocation.
        unsafe { std::ptr::write_volatile(&raw mut (*self.host).flag, 1) };
        fence(Ordering::SeqCst);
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

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use cudarc::driver::{CudaEvent, CudaStream, LaunchConfig, PushKernelArg};

    use super::HostSignal;
    use crate::kernels::CudaKernels;
    use crate::provider::CudaProvider;

    /// How long a host call or a stream may take before it is called stuck.
    const PHASE_LIMIT: Duration = Duration::from_secs(5);

    fn say(line: &str) {
        // Straight to the process's stderr, which a passing test's capture does not hold back.
        let _ = writeln!(std::io::stderr(), "polling kernel probe: {line}");
    }

    /// Waits for `event` for up to [`PHASE_LIMIT`] from `since`: when it completed, or `None`.
    fn wait_for(event: &CudaEvent, since: Instant) -> Option<Duration> {
        while since.elapsed() < PHASE_LIMIT {
            if event.is_complete() {
                return Some(since.elapsed());
            }
            std::thread::yield_now();
        }
        None
    }

    fn mark(stream: &CudaStream) -> Result<CudaEvent, String> {
        stream.record_event(None).map_err(|error| error.to_string())
    }

    /// Holds the Kernels' stream with a polling kernel, runs `body` on another thread (a call to
    /// the driver that the routed layers' serving makes), and says whether the call returned and
    /// whether the copy stream finished what it queued, each within [`PHASE_LIMIT`]. The wait is
    /// released whatever happened, so that a call blocked by the polling kernel ends.
    fn scenario<F>(kernels: &CudaKernels, name: &str, body: F) -> bool
    where
        F: FnOnce() -> Result<CudaEvent, String> + Send,
    {
        let signal = HostSignal::new(kernels).expect("the shared words allocate");
        let device = signal.device_address();
        let one_thread = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let function = kernels
            .function("experts_wait_reset_kernel")
            .expect("the polling kernel loads");
        let mut args = kernels.stream.launch_builder(&function);
        args.arg(&device);
        // SAFETY: the kernel only reads and writes the words, which outlive it.
        unsafe { args.launch(one_thread) }.expect("the polling kernel launches");
        let started = Instant::now();
        let held = std::thread::scope(|scope| {
            let (sender, receiver) = mpsc::channel();
            scope.spawn(move || {
                let _ = sender.send(body().map(|event| (started.elapsed(), event)));
            });
            let held = match receiver.recv_timeout(PHASE_LIMIT) {
                Ok(Ok((call, event))) => match wait_for(&event, started) {
                    Some(done) => {
                        say(&format!(
                            "{name}: the call returned after {call:?}, the stream finished after {done:?}"
                        ));
                        true
                    }
                    None => {
                        say(&format!(
                            "{name}: the call returned after {call:?}, the stream did not finish in {PHASE_LIMIT:?}"
                        ));
                        false
                    }
                },
                Ok(Err(reason)) => {
                    say(&format!("{name}: the call failed: {reason}"));
                    false
                }
                Err(_) => {
                    say(&format!(
                        "{name}: the host call was still blocked after {PHASE_LIMIT:?}"
                    ));
                    false
                }
            };
            // Ends the wait, so that a blocked call can finish and the scope can join it.
            signal.release();
            held
        });
        kernels
            .stream
            .synchronize()
            .expect("the polling kernel ends");
        kernels
            .copy_stream
            .synchronize()
            .expect("the copy stream drains");
        held
    }

    /// The routed layers wait for the host with a kernel of the Kernels' stream while the arena's
    /// loads run on the copy stream. This isolates which calls and which stream operations the
    /// polling kernel holds back: each is tried alone, with its own polling kernel.
    #[test]
    fn a_polling_kernel_leaves_the_copy_stream_free_on_real_hardware() {
        let provider = CudaProvider::new();
        let Some(context) = provider.context() else {
            return;
        };
        let kernels = CudaKernels::compile_and_load(&context).expect("the kernels compile");
        // Ends the process if the test hangs; dropping `finished` (the test ending, by return
        // or by panic) tells the watchdog to stand down.
        let (finished, watch) = mpsc::channel::<()>();
        std::thread::spawn(move || {
            if let Err(mpsc::RecvTimeoutError::Timeout) =
                watch.recv_timeout(Duration::from_secs(120))
            {
                say("did not finish in two minutes");
                std::process::exit(2);
            }
        });
        let copy = &kernels.copy_stream;
        let count = 1usize << 18;
        let n = count as u64;
        let mut buffer = copy
            .alloc_zeros::<f32>(count)
            .expect("the buffer allocates");
        let out = copy
            .alloc_zeros::<f32>(count)
            .expect("the output allocates");
        // SAFETY: filled before it is read.
        let mut staging = unsafe { context.alloc_pinned::<f32>(count) }
            .expect("the page-locked memory allocates");
        staging.as_mut_slice().expect("mapped").fill(1.0);
        // One kernel launched once, so that its code is loaded.
        let config = LaunchConfig {
            grid_dim: (count.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let copier = kernels.function("copy_kernel").expect("a kernel loads");
        let mut args = copy.launch_builder(&copier);
        args.arg(&out).arg(&buffer).arg(&n);
        // SAFETY: both buffers hold `count` floats.
        unsafe { args.launch(config) }.expect("the kernel queues");
        copy.synchronize().expect("the warm-up ends");

        let mut quants = copy.alloc_zeros::<i8>(64).expect("the quants allocate");
        let mut scales = copy.alloc_zeros::<f32>(64).expect("the scales allocate");
        let mut results = Vec::new();
        results.push((
            "allocating page-locked memory",
            scenario(&kernels, "allocating page-locked memory", || {
                // SAFETY: never read; kept, so that only the allocation is timed.
                let pinned = unsafe { context.alloc_pinned::<f32>(count) }
                    .map_err(|error| error.to_string())?;
                std::mem::forget(pinned);
                mark(copy)
            }),
        ));
        results.push((
            "allocating a device buffer on the copy stream",
            scenario(
                &kernels,
                "allocating a device buffer on the copy stream",
                || {
                    let slice = copy
                        .alloc_zeros::<f32>(count)
                        .map_err(|error| error.to_string())?;
                    std::mem::forget(slice);
                    mark(copy)
                },
            ),
        ));
        results.push((
            "copying from page-locked memory",
            scenario(&kernels, "copying from page-locked memory", || {
                copy.memcpy_htod(&staging, &mut buffer)
                    .map_err(|error| error.to_string())?;
                mark(copy)
            }),
        ));
        results.push((
            "launching a kernel already launched",
            scenario(&kernels, "launching a kernel already launched", || {
                let mut args = copy.launch_builder(&copier);
                args.arg(&out).arg(&buffer).arg(&n);
                // SAFETY: both buffers hold `count` floats.
                unsafe { args.launch(config) }.map_err(|error| error.to_string())?;
                mark(copy)
            }),
        ));
        // A kernel launched for the first time beside a polling kernel does not run (measured in
        // run 49121424813: the launch returned, the copy stream did not finish in 5 s, and the
        // process stayed stuck), so it is not tried here: the unpack kernels the serving of
        // missed experts launches are launched once, over nothing, before any wait begins.
        kernels
            .load_unpack_kernels()
            .expect("the unpack kernels load");
        results.push((
            "launching an unpack kernel loaded beforehand",
            scenario(
                &kernels,
                "launching an unpack kernel loaded beforehand",
                || {
                    let unpack = kernels
                        .function("expert_iq1m_kernel")
                        .map_err(|error| error.to_string())?;
                    let none = LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let blocks = 0u64;
                    let mut args = copy.launch_builder(&unpack);
                    args.arg(&out)
                        .arg(&mut quants)
                        .arg(&mut scales)
                        .arg(&blocks);
                    // SAFETY: no block is read or written (`blocks` is 0).
                    unsafe { args.launch(none) }.map_err(|error| error.to_string())?;
                    mark(copy)
                },
            ),
        ));

        let held: Vec<&str> = results
            .iter()
            .filter(|(_, free)| !free)
            .map(|(name, _)| *name)
            .collect();
        drop(finished);
        assert!(
            held.is_empty(),
            "the polling kernel held back: {}",
            held.join(", ")
        );
    }
}
