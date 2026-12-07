//! Module `044`: Persistent Work-Stealing Thread Pool (`WorkStealingDeque`, `CpuWorkStealingPool`)
//! with zero-allocation `parallel_for` dispatch (inspired by PyTorch ATen intraop pool).

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Bounded work-stealing deque (LIFO local pop, FIFO remote steal).
pub struct WorkStealingDeque<T> {
    inner: Mutex<VecDeque<T>>,
}

impl<T> WorkStealingDeque<T> {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            inner: Mutex::new(VecDeque::with_capacity(cap)),
        }
    }

    pub fn push_local(&self, item: T) {
        self.inner.lock().expect("deque poisoned").push_back(item);
    }

    pub fn pop_local(&self) -> Option<T> {
        self.inner.lock().expect("deque poisoned").pop_back()
    }

    pub fn steal(&self) -> Option<T> {
        self.inner.lock().expect("deque poisoned").pop_front()
    }

    pub fn len(&self) -> usize {
        self.inner.lock().expect("deque poisoned").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Copy)]
struct TaskSlice {
    start: usize,
    end: usize,
    fn_ptr: unsafe fn(*const c_void, usize, usize),
    env_ptr: *const c_void,
    done_counter: *const AtomicUsize,
}

// SAFETY: `TaskSlice` is executed synchronously inside `parallel_for`, which blocks until
// `done_counter` reaches 0 before returning to the caller.
unsafe impl Send for TaskSlice {}

struct PoolShared {
    deques: Vec<WorkStealingDeque<TaskSlice>>,
    shutdown: AtomicBool,
    epoch: Mutex<u64>,
    wake_cv: Condvar,
    active_tasks: AtomicUsize,
    sleeping_workers: AtomicUsize,
}

impl PoolShared {
    fn try_fetch(&self, worker_id: usize) -> Option<TaskSlice> {
        if let Some(t) = self.deques[worker_id].pop_local() {
            return Some(t);
        }
        let n = self.deques.len();
        for offset in 1..n {
            let victim = (worker_id + offset) % n;
            if let Some(t) = self.deques[victim].steal() {
                return Some(t);
            }
        }
        None
    }
}

/// Persistent work-stealing thread pool (`044`) with zero-overhead scoped `parallel_for`.
pub struct CpuWorkStealingPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    /// Serializes concurrent `parallel_for` callers so stack-borrowed closures stay sound.
    dispatch_lock: Mutex<()>,
}

impl CpuWorkStealingPool {
    pub fn new(num_threads: usize) -> Arc<Self> {
        let count = num_threads.max(1);
        let mut deques = Vec::with_capacity(count);
        for _ in 0..count {
            deques.push(WorkStealingDeque::with_capacity(64));
        }
        let shared = Arc::new(PoolShared {
            deques,
            shutdown: AtomicBool::new(false),
            epoch: Mutex::new(0),
            wake_cv: Condvar::new(),
            active_tasks: AtomicUsize::new(0),
            sleeping_workers: AtomicUsize::new(0),
        });

        // Worker 0 is the calling thread during `parallel_for`; spawn `count - 1` background workers.
        let mut workers = Vec::with_capacity(count.saturating_sub(1));
        for wid in 1..count {
            let sh = Arc::clone(&shared);
            let h = thread::Builder::new()
                .name(format!("synop-cpu-{wid}"))
                .spawn(move || {
                    let mut seen_epoch = 0u64;
                    loop {
                        if let Some(task) = sh.try_fetch(wid) {
                            // SAFETY: `parallel_for` guarantees `env_ptr` & `done_counter` outlive execution.
                            unsafe {
                                (task.fn_ptr)(task.env_ptr, task.start, task.end);
                                (*task.done_counter).fetch_sub(1, Ordering::Release);
                            }
                            sh.active_tasks.fetch_sub(1, Ordering::AcqRel);
                            continue;
                        }
                        if sh.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        // Adaptive spin before parking so back-to-back micro-dispatches avoid futex wakeups.
                        let mut found = false;
                        for _ in 0..4096 {
                            core::hint::spin_loop();
                            if sh.active_tasks.load(Ordering::Acquire) > 0
                                || sh.shutdown.load(Ordering::Acquire)
                            {
                                found = true;
                                break;
                            }
                        }
                        if found {
                            continue;
                        }
                        let mut g = sh.epoch.lock().expect("pool epoch poisoned");
                        sh.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                        while *g == seen_epoch
                            && sh.active_tasks.load(Ordering::SeqCst) == 0
                            && !sh.shutdown.load(Ordering::SeqCst)
                        {
                            g = sh.wake_cv.wait(g).expect("pool cv poisoned");
                        }
                        sh.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                        seen_epoch = *g;
                        if sh.shutdown.load(Ordering::Acquire)
                            && sh.active_tasks.load(Ordering::Acquire) == 0
                        {
                            break;
                        }
                    }
                })
                .expect("failed to spawn synop-cpu worker");
            workers.push(h);
        }

        Arc::new(Self {
            shared,
            workers,
            dispatch_lock: Mutex::new(()),
        })
    }

    pub fn num_threads(&self) -> usize {
        self.shared.deques.len()
    }

    /// Executes `f(start, end)` in parallel across `[0, total)` in chunks of at least `grain`.
    ///
    /// Uses work-stealing across all worker threads + the calling thread (worker 0) and blocks
    /// until every chunk finishes.
    pub fn parallel_for<F>(&self, total: usize, grain: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        let n_threads = self.shared.deques.len();
        let eff_grain = grain.max(1);
        if n_threads <= 1 || total <= eff_grain {
            f(0, total);
            return;
        }

        let _guard = self.dispatch_lock.lock().expect("dispatch_lock poisoned");

        // Split into up to `2 * n_threads` chunks for fine work-stealing load balance.
        let max_chunks = (n_threads * 2).min(total.div_ceil(eff_grain));
        let chunk_sz = total.div_ceil(max_chunks).max(eff_grain);
        let num_chunks = total.div_ceil(chunk_sz);

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            env: *const c_void,
            start: usize,
            end: usize,
        ) {
            // SAFETY: `env` points to caller's live `F` for the duration of `parallel_for`.
            let func = unsafe { &*(env as *const F) };
            func(start, end);
        }

        let remaining = AtomicUsize::new(num_chunks);
        let env_ptr = (&f as *const F) as *const c_void;
        let done_ptr = &remaining as *const AtomicUsize;

        for c in 0..num_chunks {
            let start = c * chunk_sz;
            let end = (start + chunk_sz).min(total);
            let target_q = c % n_threads;
            self.shared.deques[target_q].push_local(TaskSlice {
                start,
                end,
                fn_ptr: trampoline::<F>,
                env_ptr,
                done_counter: done_ptr,
            });
        }
        // Dekker SeqCst fence pair with worker's `sleeping_workers.fetch_add(SeqCst)` + `active_tasks.load(SeqCst)`:
        // guarantees zero lost wakeups while avoiding futex syscalls when workers are already spinning.
        self.shared
            .active_tasks
            .fetch_add(num_chunks, Ordering::SeqCst);

        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let mut ep = self.shared.epoch.lock().expect("epoch poisoned");
            *ep = ep.wrapping_add(1);
            self.shared.wake_cv.notify_all();
        }

        // Caller participates as worker 0 until all chunks complete.
        while remaining.load(Ordering::Acquire) > 0 {
            if let Some(task) = self.shared.try_fetch(0) {
                unsafe {
                    (task.fn_ptr)(task.env_ptr, task.start, task.end);
                    (*task.done_counter).fetch_sub(1, Ordering::Release);
                }
                self.shared.active_tasks.fetch_sub(1, Ordering::AcqRel);
            } else {
                core::hint::spin_loop();
            }
        }
    }
}

impl Drop for CpuWorkStealingPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut ep = self.shared.epoch.lock().expect("epoch poisoned");
            *ep = ep.wrapping_add(1);
            self.shared.wake_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
