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

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use magnetar_core::TensorResourceId;
use magnetar_provider_api::ExpertTable;
use magnetar_provider_api::operator_semantics::MoeRouting;

use crate::error::{CudaError, CudaErrorCode};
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
    /// Where the thread and the executor's node are, read without any lock, for the diagnostics
    /// of a wait that does not end ([`RoutedServer::debug_state`]).
    server_phase: AtomicU32,
    executor_phase: AtomicU32,
    /// Set once the thread has ended: no layer is queued for it any more.
    ended: AtomicBool,
    /// Set when a wait for the host did not end within its bound ([`RoutedServer::wait_idle`]):
    /// the thread may be in the middle of a serve that will release a wait it was not asked to,
    /// so the server is not used again.
    stuck: AtomicBool,
    /// How many routed layers the executor may have queued beyond the Device's passed waits
    /// (`0`: no bound), and whether the bound was given up for this server because the counter
    /// stopped following the queue ([`RoutedServer::wait_for_room`]).
    lookahead: usize,
    /// How long the executor waits for the stream to go idle before it takes the wait as stuck.
    stuck_after: Duration,
    unbounded: AtomicBool,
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

/// The servers alive in this process, so that a hang the executor's own bounded wait does not
/// catch (the main thread inside some other wait on the stream) can still be explained from
/// outside, by [`routed_debug_states`].
static LIVE: Mutex<Vec<Weak<Shared>>> = Mutex::new(Vec::new());

/// [`RoutedServer::debug_state`] of every routed server alive in this process, read without
/// waiting for any lock: where the server's thread and the executor's node are, the layers
/// queued and seen, the Device's request and flag, and whether the expert cache's lock is held.
/// For a harness that finds the process silent and wants to know why before it ends it.
pub fn routed_debug_states() -> Vec<String> {
    let mut live = locked(&LIVE);
    live.retain(|server| server.strong_count() > 0);
    live.iter()
        .filter_map(Weak::upgrade)
        .map(|shared| shared.debug_state(false))
        .collect()
}

/// What the thread is doing, as [`RoutedServer::debug_state`] reports it.
#[derive(Clone, Copy)]
enum ServerPhase {
    Asleep = 1,
    Polling,
    WaitingForTheCache,
    Serving,
    Releasing,
    Reaping,
}

impl ServerPhase {
    fn name(code: u32) -> &'static str {
        match code {
            1 => "asleep, nothing queued",
            2 => "polling the signal and the stream",
            3 => "waiting for the expert cache's lock to serve",
            4 => "serving a request",
            5 => "releasing the Device's wait",
            6 => "freeing events at an idle stream",
            _ => "not started",
        }
    }
}

/// What the executor's node is doing, as [`RoutedServer::debug_state`] reports it.
#[derive(Clone, Copy)]
pub enum ExecutorPhase {
    /// Queuing a layer's launches, with the expert cache's lock.
    Enqueueing = 1,
    /// The layer is queued and the node about to return.
    Queued,
    /// Waiting for the stream to drain, without the lock.
    Draining,
    /// Uploading the slot tables, with the lock and nothing queued.
    Preparing,
    /// Holding back the next layer's launches until the Device has passed earlier ones
    /// ([`RoutedServer::wait_for_room`]).
    Throttled,
}

impl ExecutorPhase {
    fn name(code: u32) -> &'static str {
        match code {
            1 => "queuing a layer under the expert cache's lock",
            2 => "a layer queued, the node returning",
            3 => "draining the stream",
            4 => "uploading the slot tables",
            5 => "holding the next layer back until the Device passes earlier ones",
            _ => "no routed layer yet",
        }
    }
}

/// A mutex's content if it is free right now, or if a holder that panicked poisoned it.
fn peek<T, R>(mutex: &Mutex<T>, read: impl FnOnce(&T) -> R) -> Option<R> {
    match mutex.try_lock() {
        Ok(guard) => Some(read(&guard)),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(read(&poisoned.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// Whether the driver was told to load every kernel when its module is loaded (the setting
/// is read when CUDA starts, so this is the environment the process began with).
pub(crate) fn eager_module_loading() -> bool {
    std::env::var("CUDA_MODULE_LOADING").as_deref() == Ok("EAGER")
}

impl RoutedServer {
    /// Starts the thread, with its shared words allocated on `kernels`' Device.
    pub fn start(
        kernels: Arc<CudaKernels>,
        cache: Arc<Mutex<ExpertCache>>,
    ) -> Result<Self, CudaError> {
        if !eager_module_loading() {
            return Err(CudaError::new(
                CudaErrorCode::DriverFailed,
                "the routed decode mode needs CUDA_MODULE_LOADING=EAGER in the environment of the \
                 process, set before the first use of CUDA: the driver loads a kernel's code at \
                 its first launch, and that load does not go ahead while another kernel of the \
                 context runs, so a first launch made during a layer's wait for the host never \
                 ends, and neither does the wait",
            ));
        }
        let tuned = kernels.tuned();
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
            server_phase: AtomicU32::new(0),
            executor_phase: AtomicU32::new(0),
            ended: AtomicBool::new(false),
            stuck: AtomicBool::new(false),
            lookahead: usize::try_from(tuned.routed_lookahead()).unwrap_or(usize::MAX),
            stuck_after: stuck_after_for(tuned.routed_stuck_seconds()),
            unbounded: AtomicBool::new(false),
        });
        locked(&LIVE).push(Arc::downgrade(&shared));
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

    /// Whether the thread has ended (a panic, or a Device it could not bind), or a wait for the
    /// host did not end within its bound and the server was given up: the layers queued after
    /// it would wait for ever, or pass their wait on a word a late serve left set, so the
    /// executor takes the host's way instead.
    pub fn ended(&self) -> bool {
        self.shared.ended.load(Ordering::Acquire) || self.shared.stuck.load(Ordering::Acquire)
    }

    /// The words the queued layers share with the thread.
    pub fn signal(&self) -> &HostSignal {
        &self.shared.signal
    }

    /// The index a layer is told to the host by, the same one every time for the same tables.
    ///
    /// A table the Provider replaced under the same resource id (`write_expert_table`) is not
    /// the one registered: serving from the old one would load the old weights back into the
    /// arena. The three tables' identities must all match; a layer whose tables changed is
    /// registered anew, in the old entry's place when nothing is in flight (the thread has seen
    /// every queued layer finished), and beside it otherwise, since a layer already queued
    /// still has to be served from the tables it was queued with.
    pub fn register(&self, tables: &LayerTables, routing: MoeRouting) -> u32 {
        let same_tables = |layer: &ServedLayer| {
            layer
                .tables
                .iter()
                .zip(tables)
                .all(|(held, given)| held.0 == given.0 && Arc::ptr_eq(&held.1, &given.1))
        };
        let mut layers = locked(&self.shared.layers);
        if let Some(at) = layers.iter().position(|layer| same_tables(layer)) {
            return at as u32;
        }
        let entry = Arc::new(ServedLayer {
            tables: tables.clone(),
            routing,
        });
        let replaced = layers
            .iter()
            .position(|layer| layer.tables[0].0 == tables[0].0);
        if let Some(at) = replaced {
            let idle = {
                let work = locked(&self.shared.work);
                work.queued == work.seen
            };
            if idle {
                layers[at] = entry;
                return at as u32;
            }
        }
        layers.push(entry);
        (layers.len() - 1) as u32
    }

    /// Holds the executor back while it is further ahead of the Device than the server allows
    /// ([`lookahead`]): called before a layer's launches, without any lock the thread needs.
    ///
    /// The driver keeps a bounded queue of launches, and a launch made when it is full spins
    /// inside the driver, holding its locks, until the Device has run enough of what is queued.
    /// A layer's wait is a kernel that ends only when the thread releases it, and the thread's
    /// own calls into the driver (a query of the stream, a copy) need those locks: queue too far
    /// ahead and the launch waits for the Device, the Device for the thread, and the thread for
    /// the launch. The executor therefore queues no more than a few layers beyond the waits the
    /// Device has passed, counted by the wait kernel in host memory, which asks the driver
    /// nothing.
    ///
    /// Waiting is bounded like the other waits: a counter that moves no more for
    /// [`STUCK_AFTER`] is a stream the thread does not answer, which is let through and
    /// recorded as the failure this returns.
    pub fn wait_for_room(&self) -> Result<(), String> {
        let shared = &self.shared;
        let limit = shared.lookahead;
        if limit == 0 || shared.unbounded.load(Ordering::Acquire) {
            return Ok(());
        }
        let ahead = || lead(locked(&shared.work).queued, shared.signal.passed());
        if (ahead() as usize) < limit {
            return Ok(());
        }
        let started = Instant::now();
        let mut at = shared.signal.passed();
        let mut moved = started;
        let mut spins = 0_u32;
        while (ahead() as usize) >= limit {
            if self.ended() {
                // Nothing queued from now on is served: the executor takes the host's way.
                return Ok(());
            }
            spins += 1;
            if spins < 256 {
                std::hint::spin_loop();
            } else if spins < 2048 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(30));
            }
            if spins.is_multiple_of(512) {
                let now = shared.signal.passed();
                if now != at {
                    at = now;
                    moved = Instant::now();
                } else if moved.elapsed() >= shared.stuck_after {
                    // The stream holds a layer's wait the thread does not answer, or the count
                    // no longer follows the queue: bring the stream to rest, which lets the
                    // waits through and records what it found.
                    self.wait_idle();
                    return match self.check() {
                        Err(reason) => Err(reason),
                        Ok(()) => {
                            eprintln!(
                                "routed decode: the Device's count of passed layers stopped                                  following the queue ({}); the bound on the executor's lead                                  is given up",
                                self.debug_state(),
                            );
                            shared.unbounded.store(true, Ordering::Release);
                            Ok(())
                        }
                    };
                }
            }
        }
        Ok(())
    }

    /// How many layers the executor may queue beyond the Device's passed waits (`0`: no bound).
    #[cfg(test)]
    pub(crate) fn lookahead_limit(&self) -> usize {
        self.shared.lookahead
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
        if !self.wait_idle() {
            return Err(self.check().err().unwrap_or_else(|| {
                "the stream did not go idle and no reason was recorded".to_string()
            }));
        }
        self.shared
            .kernels
            .stream()
            .synchronize()
            .map_err(|error| error.to_string())?;
        self.check()
    }

    /// Waits for the stream to go idle with a bound ([`STUCK_AFTER`]). A wait that does not end
    /// is recorded as a failure (the state of the thread, the executor and the signal with it,
    /// printed once) and its layers are let through, so that a hang becomes an error the next
    /// check reports and the stream is not held for ever. The server is then given up
    /// ([`Self::ended`]): its thread is told to stop, and may still be in a serve (a slow read,
    /// a lock) that will release a wait it was not asked to, which no later layer is queued
    /// behind, since the executor takes the host's way from then on. `false` when the stream
    /// could not be brought to rest even so, which a caller must not synchronize with.
    pub fn wait_idle(&self) -> bool {
        self.wait_idle_for(self.shared.stuck_after, UNSTICK_FOR)
    }

    pub(crate) fn wait_idle_for(&self, limit: Duration, unstick: Duration) -> bool {
        let started = Instant::now();
        let outcome = wait_until_idle(
            &self.shared.kernels,
            &self.shared.signal,
            limit,
            unstick,
            || {
                let reason = format!(
                    "the stream held a routed layer's wait for the host for {:.1} s; the state \
                     when it was let through: {}",
                    started.elapsed().as_secs_f64(),
                    self.debug_state(),
                );
                eprintln!("routed decode: {reason}");
                locked(&self.shared.failure).get_or_insert(reason);
                self.shared.stuck.store(true, Ordering::Release);
                self.shared.stop.store(true, Ordering::Release);
                self.shared.wake.notify_all();
            },
        );
        outcome != IdleWait::Stuck
    }

    /// A serve that failed since the last check: the layer after it ran without some of the
    /// experts it chose, so the step that asks is failed.
    pub fn check(&self) -> Result<(), String> {
        match locked(&self.shared.failure).take() {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    /// The reason a serve failed, left in place for the next [`Self::check`]: what a read of
    /// the stream's output asks before it hands out data a layer computed with experts missing.
    pub fn failure(&self) -> Option<String> {
        locked(&self.shared.failure).clone()
    }

    /// Notes what the executor's node is doing (a phase of its own and the layer's index), for
    /// [`Self::debug_state`].
    pub fn note_executor(&self, layer_at: u32, phase: ExecutorPhase) {
        self.shared
            .executor_phase
            .store((layer_at << 8) | phase as u32, Ordering::Relaxed);
    }

    /// Where everything is, without waiting for any lock: what a wait that does not end needs
    /// to be explained. A lock that is held reads as `busy`.
    pub fn debug_state(&self) -> String {
        self.shared.debug_state(true)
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

/// How long a dropped server keeps serving layers still queued, before it gives up on them.
const DRAIN_ON_DROP: Duration = Duration::from_secs(30);

/// How long the executor waits for the stream to go idle before it takes a routed layer's wait
/// for the host as stuck, unless the Device's `routed_stuck_seconds` sets it
/// (`MAGNETAR_CUDA_ROUTED_STUCK_SECONDS` is its override). A decode step takes tens of
/// milliseconds, and a serve that reads from a slow disk a few seconds, so this is a wait that
/// has no end, not one that is slow.
pub(crate) const STUCK_AFTER: Duration = Duration::from_secs(120);

/// How long a stuck stream is then given, its waits let through one release after the other.
const UNSTICK_FOR: Duration = Duration::from_secs(30);

/// The bound for a tuning value of `seconds`: zero is [`STUCK_AFTER`].
fn stuck_after_for(seconds: u64) -> Duration {
    if seconds == 0 {
        STUCK_AFTER
    } else {
        Duration::from_secs(seconds)
    }
}

/// How many routed layers the executor may queue beyond the waits the Device has passed
/// unless the Device's `routed_lookahead` sets it (`MAGNETAR_CUDA_ROUTED_LOOKAHEAD` is its
/// override; `0` leaves it unbounded). A layer is some tens of launches and the driver's queue
/// holds on the order of a thousand: a stalled run had the
/// executor 22 layers ahead of the Device with a launch blocked, so a bound of a few layers
/// keeps every launch clear of a full queue while leaving the Device milliseconds of work queued
/// ahead of it.
pub(crate) const DEFAULT_LOOKAHEAD: usize = 6;

/// How many layers are queued beyond the ones the Device has passed: `queued` counts what the
/// executor queued since the server began and `passed` is the Device's counter, which wraps
/// at 2^32. A counter ahead of the queue (a layer whose launches failed after its wait was
/// queued) reads as no lead at all.
pub(crate) fn lead(queued: u64, passed: u32) -> u32 {
    let ahead = (queued as u32).wrapping_sub(passed);
    if ahead > u32::MAX / 2 { 0 } else { ahead }
}

/// How a wait for the stream to go idle ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IdleWait {
    /// The stream finished by itself.
    Idle,
    /// It did not within the limit; the waits of its layers were let through and it then
    /// finished, with the layers it held run on what the arena held.
    Unstuck,
    /// It did not finish even then: the stream is held by something other than a layer's wait.
    Stuck,
}

/// Waits up to `limit` for `kernels`' stream to go idle, polling without blocking; past it, calls
/// `on_stuck`, then lets the waits of the layers through with `signal` for up to `unstick`, and
/// closes the signal's words once the stream is idle.
pub(crate) fn wait_until_idle(
    kernels: &CudaKernels,
    signal: &HostSignal,
    limit: Duration,
    unstick: Duration,
    on_stuck: impl FnOnce(),
) -> IdleWait {
    let started = Instant::now();
    loop {
        // An error of the query is the caller's to meet at its own call into the stream.
        if kernels.stream_idle().unwrap_or(true) {
            return IdleWait::Idle;
        }
        if started.elapsed() >= limit {
            break;
        }
        std::thread::sleep(Duration::from_micros(50));
    }
    // Before the waits are let through, which changes the state the caller wants to see.
    on_stuck();
    let give_up = Instant::now() + unstick;
    while !kernels.stream_idle().unwrap_or(true) {
        if Instant::now() >= give_up {
            return IdleWait::Stuck;
        }
        signal.release();
        std::thread::sleep(Duration::from_micros(200));
    }
    signal.reset();
    IdleWait::Unstuck
}

impl Drop for RoutedServer {
    fn drop(&mut self) {
        // Layers still queued on the stream wait for the thread, and read the signal: they are
        // served before the thread stops, and the signal outlives them. Were the thread gone, a
        // release lets each wait through (the layers then run with what the arena holds, their
        // output being thrown away with the executor).
        let deadline = Instant::now() + DRAIN_ON_DROP;
        while !self.shared.kernels.stream_idle().unwrap_or(true) && Instant::now() < deadline {
            if self.shared.ended.load(Ordering::Acquire) {
                self.shared.signal.release();
            }
            std::thread::sleep(Duration::from_micros(200));
        }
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
    /// `ask_the_stream` adds whether the stream is idle, which is a driver call: from outside the
    /// executor (a harness explaining a hang) it can wait on a lock the stuck call holds, so it is
    /// left out there and everything else is read from the words the threads share.
    fn debug_state(&self, ask_the_stream: bool) -> String {
        let shared = self;
        let (request, flag, missed) = shared.signal.snapshot();
        let phase = |word: &AtomicU32| {
            let word = word.load(Ordering::Relaxed);
            (word >> 8, word & 0xff)
        };
        let (server_layer, server_phase) = phase(&shared.server_phase);
        let (executor_layer, executor_phase) = phase(&shared.executor_phase);
        let work = peek(&shared.work, |work| (work.queued, work.seen));
        let failure = peek(&shared.failure, Clone::clone);
        format!(
            "layers queued/seen {work:?}; server: {} (layer {server_layer}); executor: {} \
             (layer {executor_layer}); signal request {request} flag {flag} missed {missed} \
             layer {}; requests served {}; layers the Device passed {}; stream idle {:?}; \
             the expert cache's lock {}; failure {failure:?}",
            ServerPhase::name(server_phase),
            ExecutorPhase::name(executor_phase),
            shared.signal.layer(),
            shared.requests.load(Ordering::Relaxed),
            shared.signal.passed(),
            ask_the_stream
                .then(|| shared.kernels.stream_idle().ok())
                .flatten(),
            if shared.cache.try_lock().is_ok() {
                "is free"
            } else {
                "is held"
            },
        )
    }

    fn fail(&self, reason: String) {
        locked(&self.failure).get_or_insert(reason);
    }

    /// The thread's body: whatever ends it, the Device's wait is released, since a wait left
    /// pending would hold the stream for good, and the reason is kept for the next node.
    fn run(&self) {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.serve_all()));
        if let Err(panic) = outcome {
            let reason = panic
                .downcast_ref::<&str>()
                .map(|reason| (*reason).to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic of an unknown kind".into());
            self.fail(format!("the routed layers' server stopped: {reason}"));
        }
        self.ended.store(true, Ordering::Release);
        self.signal.release();
    }

    fn serve_all(&self) {
        if let Err(error) = self.kernels.stream().context().bind_to_thread() {
            self.fail(format!(
                "the routed layers' server could not bind the Device: {error}"
            ));
            return;
        }
        loop {
            self.server_phase
                .store(ServerPhase::Asleep as u32, Ordering::Relaxed);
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
            self.server_phase
                .store(ServerPhase::Polling as u32, Ordering::Relaxed);
            loop {
                if self.stop.load(Ordering::Acquire) {
                    return;
                }
                if self.signal.requested() {
                    self.serve();
                    self.server_phase
                        .store(ServerPhase::Polling as u32, Ordering::Relaxed);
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
        let phase = |phase: ServerPhase| {
            self.server_phase
                .store(((layer_at as u32) << 8) | phase as u32, Ordering::Relaxed);
        };
        phase(ServerPhase::WaitingForTheCache);
        self.signal.take_request();
        let layer = locked(&self.layers).get(layer_at).cloned();
        let served = match layer {
            None => Err(format!(
                "the Device asked for layer {layer_at}, which was never queued"
            )),
            Some(layer) => {
                let mut cache = locked(&self.cache);
                phase(ServerPhase::Serving);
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
        phase(ServerPhase::Releasing);
        self.signal.release();
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.serve_nanos
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Frees the events the serves kept, once the stream is idle. Under the cache's lock, so
    /// that no layer is queued meanwhile: an event destroyed while a layer's wait is pending
    /// does not return.
    fn reap(&self) {
        self.server_phase
            .store(ServerPhase::Reaping as u32, Ordering::Relaxed);
        let mut cache = locked(&self.cache);
        if self.kernels.stream_idle().unwrap_or(false) {
            cache.reap_retired_events();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{lead, stuck_after_for};
    use std::time::Duration;

    /// The lead is the layers queued beyond the ones the Device passed, whatever the counters'
    /// width does.
    #[test]
    fn the_lead_counts_the_layers_queued_beyond_the_ones_passed() {
        assert_eq!(lead(0, 0), 0);
        assert_eq!(lead(46, 40), 6);
        assert_eq!(lead(13_438, 13_392), 46);
        // The Device's counter wraps at 2^32 and the host's does not.
        assert_eq!(lead(u64::from(u32::MAX) + 4, u32::MAX - 1), 5);
        assert_eq!(lead(1 << 40, 0), 0);
        assert_eq!(lead((1 << 40) + 3, 0), 3);
    }

    /// A counter ahead of the queue (a layer whose launches failed after its wait was queued)
    /// reads as no lead, and never as a lead of billions of layers that would hold the
    /// executor for ever.
    #[test]
    fn a_count_ahead_of_the_queue_is_no_lead() {
        assert_eq!(lead(10, 11), 0);
        assert_eq!(lead(10, 1_000), 0);
    }

    #[test]
    fn zero_seconds_is_the_default_bound_and_other_counts_are_seconds() {
        assert_eq!(stuck_after_for(0), Duration::from_secs(120));
        assert_eq!(stuck_after_for(7), Duration::from_secs(7));
    }
}
