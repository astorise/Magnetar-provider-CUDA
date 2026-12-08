//! Threads that stay: the experts' reads of a decode step, a handful of them a layer, each started
//! by waking a parked thread instead of creating one.
//!
//! A wave of misses read on threads of their own (`std::thread::scope`) spent a third of a layer's
//! reads creating and joining them, and sixteen readers at once only fought for the memory: on the
//! GPU runner (an i7-7700 whose container is allowed three CPUs) a copy from the page cache into
//! page-locked buffers is fastest at two or three threads (12.7 and 14.9 GB/s with non-temporal
//! stores) and falls to 4 GB/s at eight. [`ReaderPool::run`] takes the number of readers a call may
//! use, and splits its tasks over that many.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, OnceLock};

/// What a reader runs: one chunk of a call's tasks, which reports itself when done.
type Chunk = Box<dyn FnOnce() + Send + 'static>;

/// One task of a call, which may borrow from the caller's stack.
pub(super) type Task<'a, T> = Box<dyn FnOnce() -> T + Send + 'a>;

/// Parked threads that run chunks of tasks one call at a time, and as many calls at once as there
/// are free readers.
pub(super) struct ReaderPool {
    readers: Vec<Mutex<Sender<Chunk>>>,
    /// Where the next call starts handing out chunks, so two calls at once (two GPUs) do not both
    /// begin with the first reader.
    next: Mutex<usize>,
}

impl ReaderPool {
    /// The pool of the process, with `size` parked threads the first time it is asked for.
    pub(super) fn global(size: usize) -> &'static ReaderPool {
        static POOL: OnceLock<ReaderPool> = OnceLock::new();
        POOL.get_or_init(|| ReaderPool::new(size.max(1)))
    }

    fn new(size: usize) -> Self {
        let readers = (0..size)
            .map(|index| {
                let (sender, receiver): (Sender<Chunk>, Receiver<Chunk>) = channel();
                let spawned = std::thread::Builder::new()
                    .name(format!("magnetar-expert-reader-{index}"))
                    .spawn(move || {
                        while let Ok(chunk) = receiver.recv() {
                            chunk();
                        }
                    });
                // A thread that cannot be created leaves a reader whose chunks run on the caller's
                // thread (its channel is closed: `run` sees the failed send).
                drop(spawned);
                Mutex::new(sender)
            })
            .collect();
        Self {
            readers,
            next: Mutex::new(0),
        }
    }

    /// How many readers the pool has.
    pub(super) fn size(&self) -> usize {
        self.readers.len()
    }

    /// Runs every task, at most `parallel` at a time (one reader runs its tasks in order), and
    /// returns their results in the tasks' order. A task that panics gives `Err` with its message;
    /// the call returns only when every task has finished, so the tasks may borrow what is on the
    /// caller's stack. (The Provider uses [`Self::run_each`]; this one gives the tests the results
    /// together.)
    #[cfg(test)]
    pub(super) fn run<'a, T: Send + 'static>(
        &self,
        tasks: Vec<Task<'a, T>>,
        parallel: usize,
    ) -> Vec<Result<T, String>> {
        let mut outcomes: Vec<Option<Result<T, String>>> = (0..tasks.len()).map(|_| None).collect();
        self.run_each(tasks, parallel, |index, outcome| {
            outcomes[index] = Some(outcome)
        });
        outcomes
            .into_iter()
            .map(|outcome| outcome.unwrap_or_else(|| Err("a reader did not answer".to_string())))
            .collect()
    }

    /// [`Self::run`], handing each task's result (its index and its outcome) to `each`, on the
    /// calling thread, as soon as the task ends instead of when they all have: the caller works on
    /// the first results while the readers still run the others. `each` is called exactly once
    /// for every task, in the order the tasks end; if it panics, the call still waits for every
    /// task before the panic goes on.
    pub(super) fn run_each<'a, T: Send + 'static>(
        &self,
        tasks: Vec<Task<'a, T>>,
        parallel: usize,
        mut each: impl FnMut(usize, Result<T, String>),
    ) {
        let count = tasks.len();
        let parallel = parallel.clamp(1, self.readers.len()).min(count.max(1));
        let first = {
            let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let first = *next;
            *next = (*next + parallel) % self.readers.len();
            first
        };
        let (done, results) = channel::<(usize, Result<T, String>)>();
        // The tasks of each reader, in order: task `k` goes to reader `k % parallel`.
        let mut chunks: Vec<Vec<(usize, Task<'a, T>)>> =
            (0..parallel).map(|_| Vec::new()).collect();
        for (index, task) in tasks.into_iter().enumerate() {
            chunks[index % parallel].push((index, task));
        }
        let mut sent = 0usize;
        for (slot, chunk) in chunks.into_iter().enumerate() {
            let size = chunk.len();
            let done = done.clone();
            let work: Box<dyn FnOnce() + Send + 'a> = Box::new(move || {
                for (index, task) in chunk {
                    let outcome = catch_unwind(AssertUnwindSafe(task)).map_err(panic_message);
                    // The receiver outlives every chunk: `run` waits for all of them.
                    let _ = done.send((index, outcome));
                }
            });
            // SAFETY: `run` does not return before it has received one result for each task it
            // sent (below), and a task is dropped or finished before its result is sent, so
            // nothing the closure borrows is used after the borrow ends.
            let work: Chunk =
                unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'a>, Chunk>(work) };
            let reader = &self.readers[(first + slot) % self.readers.len()];
            let sender = reader.lock().unwrap_or_else(|e| e.into_inner());
            match sender.send(work) {
                Ok(()) => sent += size,
                // The reader's thread is gone: the chunk comes back and runs here.
                Err(failed) => {
                    drop(sender);
                    (failed.0)();
                    sent += size;
                }
            }
        }
        drop(done);
        let mut answered = vec![false; count];
        // A panic of `each` waits until every task has finished: the tasks borrow the caller's
        // stack, which must outlive them.
        let mut panicked: Option<Box<dyn Any + Send>> = None;
        let mut call = |index: usize, outcome: Result<T, String>| {
            if panicked.is_none()
                && let Err(payload) = catch_unwind(AssertUnwindSafe(|| each(index, outcome)))
            {
                panicked = Some(payload);
            }
        };
        for _ in 0..sent {
            match results.recv() {
                Ok((index, outcome)) => {
                    answered[index] = true;
                    call(index, outcome);
                }
                Err(_) => break,
            }
        }
        for (index, answered) in answered.into_iter().enumerate() {
            if !answered {
                call(index, Err("a reader did not answer".to_string()));
            }
        }
        if let Some(payload) = panicked {
            std::panic::resume_unwind(payload);
        }
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a task panicked".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn tasks_borrowing_the_stack_all_run_and_answer_in_order() {
        let pool = ReaderPool::new(4);
        let data: Vec<u64> = (0..37).collect();
        let total = AtomicUsize::new(0);
        for parallel in [1, 2, 3, 4, 9] {
            let tasks: Vec<Box<dyn FnOnce() -> u64 + Send + '_>> = data
                .iter()
                .map(|value| {
                    let total = &total;
                    Box::new(move || {
                        total.fetch_add(1, Ordering::SeqCst);
                        value * 2
                    }) as Box<dyn FnOnce() -> u64 + Send + '_>
                })
                .collect();
            let results = pool.run(tasks, parallel);
            let results: Vec<u64> = results.into_iter().map(|r| r.unwrap()).collect();
            assert_eq!(results, data.iter().map(|v| v * 2).collect::<Vec<_>>());
        }
        assert_eq!(total.load(Ordering::SeqCst), 37 * 5);
    }

    #[test]
    fn each_result_is_handed_over_once_while_the_other_tasks_run() {
        let pool = ReaderPool::new(3);
        let started = std::time::Instant::now();
        // Task 0 takes a while; the others answer at once, so they are handed over first.
        let tasks: Vec<Box<dyn FnOnce() -> usize + Send + '_>> = (0..6usize)
            .map(|k| {
                Box::new(move || {
                    if k == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(200));
                    }
                    k
                }) as Box<dyn FnOnce() -> usize + Send + '_>
            })
            .collect();
        let mut order = Vec::new();
        let mut handed_over_at = Vec::new();
        pool.run_each(tasks, 2, |index, outcome| {
            assert_eq!(outcome, Ok(index));
            order.push(index);
            handed_over_at.push(started.elapsed());
        });
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4, 5], "every task, once");
        // Task 0 shares its reader with tasks 2 and 4, which wait behind its sleep; tasks 1, 3
        // and 5 (the other reader) are handed over before it.
        let position = order.iter().position(|&index| index == 0).unwrap();
        assert!(
            position >= 3,
            "task 0 came back at position {position} of {order:?}"
        );
        let first = handed_over_at[0];
        assert!(
            first < std::time::Duration::from_millis(150),
            "the first result waited for the slow task ({first:?})"
        );
    }

    #[test]
    fn a_panic_of_the_receiver_waits_for_the_tasks_and_goes_on() {
        let pool = ReaderPool::new(2);
        let finished = AtomicUsize::new(0);
        let tasks: Vec<Box<dyn FnOnce() -> u32 + Send + '_>> = (0..4u32)
            .map(|k| {
                let finished = &finished;
                Box::new(move || {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    finished.fetch_add(1, Ordering::SeqCst);
                    k
                }) as Box<dyn FnOnce() -> u32 + Send + '_>
            })
            .collect();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            pool.run_each(tasks, 2, |_, _| panic!("the caller's own failure"));
        }));
        assert!(outcome.is_err());
        assert_eq!(
            finished.load(Ordering::SeqCst),
            4,
            "every task ended before the panic went on"
        );
    }

    #[test]
    fn a_panicking_task_is_an_error_and_the_pool_goes_on() {
        let pool = ReaderPool::new(2);
        let tasks: Vec<Box<dyn FnOnce() -> u32 + Send + '_>> = vec![
            Box::new(|| 1),
            Box::new(|| panic!("a read went wrong")),
            Box::new(|| 3),
        ];
        let results = pool.run(tasks, 2);
        assert_eq!(results[0], Ok(1));
        assert_eq!(results[1], Err("a read went wrong".to_string()));
        assert_eq!(results[2], Ok(3));
        let again: Vec<Box<dyn FnOnce() -> u32 + Send + '_>> = vec![Box::new(|| 7)];
        assert_eq!(pool.run(again, 2)[0], Ok(7));
    }

    #[test]
    fn calls_from_several_threads_at_once_do_not_mix_their_results() {
        let pool = ReaderPool::new(3);
        std::thread::scope(|scope| {
            for caller in 0..4u64 {
                let pool = &pool;
                scope.spawn(move || {
                    for round in 0..50u64 {
                        let tasks: Vec<Box<dyn FnOnce() -> u64 + Send + '_>> = (0..6u64)
                            .map(|k| {
                                Box::new(move || caller * 1000 + round * 10 + k)
                                    as Box<dyn FnOnce() -> u64 + Send + '_>
                            })
                            .collect();
                        let results = pool.run(tasks, 3);
                        for (k, result) in results.into_iter().enumerate() {
                            assert_eq!(result, Ok(caller * 1000 + round * 10 + k as u64));
                        }
                    }
                });
            }
        });
    }
}
