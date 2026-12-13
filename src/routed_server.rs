//! The host's part of the routed layers a decode step queues on the stream
//! (`explore-component-kernel-ir-and-device-routing`, task 2.7).
//!
//! A routed layer ([`crate::kernels::CudaKernels::enqueue_routed_layer`]) routes on the Device and
//! waits on the stream for the host to serve the experts the arena does not hold. The node that
//! queues it returns at once and queues the layers after it; this thread is the host that
//! serves each request, for the layer the signal names, and releases the wait. It sleeps
//! while nothing is queued, and while something is it polls the signal's words and the stream:
//! a request is served within microseconds, which is what the Device's wait costs.
//!
//! The thread takes the expert cache's lock for each serve, so a node that holds the lock
//! while it waits for the Device would wait for this thread's request forever: the executor
//! drains the stream ([`RoutedServer::drain`]) before it takes the lock for a step of its own.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Instant;

use magnetar_core::TensorResourceId;
use magnetar_provider_api::ExpertTable;
use magnetar_provider_api::operator_semantics::MoeRouting;

use crate::error::CudaError;
use crate::kernels::{CudaKernels, ExpertCache, HostSignal};

/// The three tables of a layer's experts, with the ids the arena keeps them under.
pub(crate) type LayerTables = [(TensorResourceId, Arc<ExpertTable>); 3];

/// A layer the host may be asked to serve.
struct ServedLayer {
    tables: LayerTables,
    routing: MoeRouting,
}

/// What the thread did, for the diagnostics a run prints.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoutedServerStats {
    /// Layers queued, requests served (a layer whose experts were all held asks nothing),
    /// matrices loaded for them and the seconds the serves took.
    pub layers: u64,
    pub requests: u64,
    pub matrices: u64,
    pub serve_seconds: f64,
}

#[derive(Default)]
struct Work {
    /// Layers queued so far, and how many of them the thread has seen finished.
    queued: u64,
    seen: u64,
}

struct Shared {
    kernels: Arc<CudaKernels>,
    cache: Arc<Mutex<ExpertCache>>,
    signal: HostSignal,
    layers: Mutex<Vec<Arc<ServedLayer>>>,
    work: Mutex<Work>,
    wake: Condvar,
    stop: AtomicBool,
    failure: Mutex<Option<String>>,
    requests: AtomicU64,
    matrices: AtomicU64,
    serve_nanos: AtomicU64,
}

/// The thread that serves the routed layers queued on one executor's stream.
pub struct RoutedServer {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

/// A lock a panicking holder poisoned: the data is still the cache's, and the thread must go on
/// serving, since the Device's wait ends only when it does.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl RoutedServer {
    /// Starts the thread, with its shared words allocated on `kernels`' Device.
    pub fn start(
        kernels: Arc<CudaKernels>,
        cache: Arc<Mutex<ExpertCache>>,
    ) -> Result<Self, CudaError> {
        let shared = Arc::new(Shared {
            signal: HostSignal::new(&kernels)?,
            kernels,
            cache,
            layers: Mutex::new(Vec::new()),
            work: Mutex::new(Work::default()),
            wake: Condvar::new(),
            stop: AtomicBool::new(false),
            failure: Mutex::new(None),
            requests: AtomicU64::new(0),
            matrices: AtomicU64::new(0),
            serve_nanos: AtomicU64::new(0),
        });
        let thread = {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("magnetar-routed-server".into())
                .spawn(move || shared.run())
                .map_err(|error| {
                    CudaError::new(
                        crate::error::CudaErrorCode::DriverFailed,
                        format!("the routed layers' server thread did not start: {error}"),
                    )
                })?
        };
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    /// The words the queued layers share with the thread.
    pub fn signal(&self) -> &HostSignal {
        &self.shared.signal
    }

    /// The index a layer is told to the host by, the same one every time for the same layer.
    pub fn register(&self, tables: &LayerTables, routing: MoeRouting) -> u32 {
        let mut layers = locked(&self.shared.layers);
        let known = layers
            .iter()
            .position(|layer| layer.tables[0].0 == tables[0].0);
        known.unwrap_or_else(|| {
            layers.push(Arc::new(ServedLayer {
                tables: tables.clone(),
                routing,
            }));
            layers.len() - 1
        }) as u32
    }

    /// Notes that a layer was queued (after its launches, so that the thread never finds the
    /// stream idle with a layer still to be queued) and wakes the thread.
    pub fn queued(&self) {
        locked(&self.shared.work).queued += 1;
        self.shared.wake.notify_one();
    }

    /// Waits for everything queued on the stream to finish, with the thread serving it, then
    /// reports a serve that failed. Called without the expert cache's lock.
    pub fn drain(&self) -> Result<(), String> {
        self.shared
            .kernels
            .stream()
            .synchronize()
            .map_err(|error| error.to_string())?;
        self.check()
    }

    /// A serve that failed since the last check: the layer after it ran without some of the
    /// experts it chose, so the step that asks is failed.
    pub fn check(&self) -> Result<(), String> {
        match locked(&self.shared.failure).take() {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    pub fn stats(&self) -> RoutedServerStats {
        RoutedServerStats {
            layers: locked(&self.shared.work).queued,
            requests: self.shared.requests.load(Ordering::Relaxed),
            matrices: self.shared.matrices.load(Ordering::Relaxed),
            serve_seconds: self.shared.serve_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
        }
    }
}

impl Drop for RoutedServer {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.wake.notify_all();
        // A wait left pending would hold the stream for good.
        self.shared.signal.release();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Shared {
    fn fail(&self, reason: String) {
        locked(&self.failure).get_or_insert(reason);
    }

    fn run(&self) {
        if let Err(error) = self.kernels.stream().context().bind_to_thread() {
            self.fail(format!(
                "the routed layers' server could not bind the Device: {error}"
            ));
            return;
        }
        loop {
            let target = {
                let mut work = locked(&self.work);
                while work.queued == work.seen && !self.stop.load(Ordering::Acquire) {
                    work = self
                        .wake
                        .wait(work)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                if self.stop.load(Ordering::Acquire) {
                    return;
                }
                work.queued
            };
            let mut spins = 0_u32;
            loop {
                if self.stop.load(Ordering::Acquire) {
                    return;
                }
                if self.signal.requested() {
                    self.serve();
                    spins = 0;
                    continue;
                }
                spins += 1;
                if spins.is_multiple_of(64) {
                    match self.kernels.stream_idle() {
                        Ok(true) => break,
                        Ok(false) => {}
                        Err(error) => {
                            self.fail(format!(
                                "the routed layers' server lost the stream: {error}"
                            ));
                            break;
                        }
                    }
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
            self.reap();
            locked(&self.work).seen = target;
        }
    }

    /// Serves the request the signal holds, then releases the Device's wait whatever came of it.
    fn serve(&self) {
        let started = Instant::now();
        let layer_at = self.signal.layer();
        let chosen = self.signal.chosen();
        self.signal.take_request();
        let layer = locked(&self.layers).get(layer_at).cloned();
        let served = match layer {
            None => Err(format!(
                "the Device asked for layer {layer_at}, which was never queued"
            )),
            Some(layer) => {
                let mut cache = locked(&self.cache);
                let [gate, up, down] = &layer.tables;
                self.kernels
                    .serve_routed_misses(
                        &mut cache,
                        [(&gate.0, &*gate.1), (&up.0, &*up.1), (&down.0, &*down.1)],
                        layer.routing,
                        &chosen,
                    )
                    .map_err(|error| error.to_string())
            }
        };
        match served {
            Ok((matrices, _)) => {
                self.matrices.fetch_add(matrices, Ordering::Relaxed);
            }
            Err(reason) => self.fail(reason),
        }
        self.signal.release();
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.serve_nanos
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Frees the events the serves kept, once the stream is idle. Under the cache's lock, so
    /// that no layer is queued meanwhile: an event destroyed while a layer's wait is pending
    /// does not return.
    fn reap(&self) {
        let mut cache = locked(&self.cache);
        if self.kernels.stream_idle().unwrap_or(false) {
            cache.reap_retired_events();
        }
    }
}
