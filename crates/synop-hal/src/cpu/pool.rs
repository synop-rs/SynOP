//! Module `044`: Persistent Work-Stealing Thread Pool (`WorkStealingDeque`, `CpuWorkStealingPool`)
//! with zero-allocation `parallel_for` dispatch (inspired by PyTorch ATen intraop pool).

use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, AtomicUsize, Ordering, fence};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

#[repr(align(64))]
struct CachePadded<T>(T);

struct DequeSlot<T> {
    occupied: AtomicBool,
    value: UnsafeCell<MaybeUninit<T>>,
}

struct OwnerGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> OwnerGuard<'a> {
    #[inline]
    fn acquire(flag: &'a AtomicBool) -> Self {
        while flag
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        Self { flag }
    }
}

impl Drop for OwnerGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

struct DequeState<T> {
    top: CachePadded<AtomicIsize>,
    bottom: CachePadded<AtomicIsize>,
    owner_busy: AtomicBool,
    slots: Box<[DequeSlot<T>]>,
    mask: usize,
    overflow_len: AtomicUsize,
    overflow: Mutex<VecDeque<T>>,
}

/// Lock-free Chase-Lev work-stealing deque (LIFO local pop, FIFO remote steal)
/// backed by a cache-line-padded power-of-two ring buffer with an overflow fallback.
///
/// The hot path (`len <= capacity`) performs zero mutex operations and zero heap allocations.
/// The inner state is heap-boxed so `WorkStealingDeque<T>` keeps pointer alignment (safe to
/// embed in PyO3/N-API/C99 handles) while `top` and `bottom` stay 64-byte cache-line aligned.
pub struct WorkStealingDeque<T> {
    state: Box<DequeState<T>>,
}

// SAFETY: `WorkStealingDeque<T>` transfers ownership of `T` across threads via atomic slot
// synchronization (`top` CAS / `bottom` SeqCst / per-slot `occupied` Acquire-Release) and
// serializes concurrent owner calls via `owner_busy`. Requiring `T: Send` suffices for both.
unsafe impl<T: Send> Send for WorkStealingDeque<T> {}
unsafe impl<T: Send> Sync for WorkStealingDeque<T> {}

impl<T> WorkStealingDeque<T> {
    pub fn with_capacity(cap: usize) -> Self {
        let size = cap.max(2).next_power_of_two();
        let mut slots = Vec::with_capacity(size);
        for _ in 0..size {
            slots.push(DequeSlot {
                occupied: AtomicBool::new(false),
                value: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }
        Self {
            state: Box::new(DequeState {
                top: CachePadded(AtomicIsize::new(0)),
                bottom: CachePadded(AtomicIsize::new(0)),
                owner_busy: AtomicBool::new(false),
                slots: slots.into_boxed_slice(),
                mask: size - 1,
                overflow_len: AtomicUsize::new(0),
                overflow: Mutex::new(VecDeque::new()),
            }),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.state.mask + 1
    }

    pub fn push_local(&self, item: T) {
        let s = &*self.state;
        let _guard = OwnerGuard::acquire(&s.owner_busy);
        if s.overflow_len.load(Ordering::Acquire) > 0 {
            let mut ov = s.overflow.lock().unwrap_or_else(|e| e.into_inner());
            ov.push_back(item);
            s.overflow_len.store(ov.len(), Ordering::Release);
            return;
        }
        let b = s.bottom.0.load(Ordering::Relaxed);
        let t = s.top.0.load(Ordering::Acquire);
        let cap = self.capacity() as isize;
        let slot = &s.slots[(b as usize) & s.mask];
        if b.wrapping_sub(t) >= cap || slot.occupied.load(Ordering::Acquire) {
            let mut ov = s.overflow.lock().unwrap_or_else(|e| e.into_inner());
            ov.push_back(item);
            s.overflow_len.store(ov.len(), Ordering::Release);
            return;
        }
        // SAFETY: `owner_busy` ensures sole writer; `b - t < cap` and `!slot.occupied`
        // (Acquire) guarantee any prior stealer finished reading this slot.
        unsafe {
            (*slot.value.get()).write(item);
        }
        slot.occupied.store(true, Ordering::Release);
        s.bottom.0.store(b.wrapping_add(1), Ordering::Release);
    }

    pub fn pop_local(&self) -> Option<T> {
        let s = &*self.state;
        let _guard = OwnerGuard::acquire(&s.owner_busy);
        if s.overflow_len.load(Ordering::Acquire) > 0 {
            let mut ov = s.overflow.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(item) = ov.pop_back() {
                s.overflow_len.store(ov.len(), Ordering::Release);
                return Some(item);
            }
            s.overflow_len.store(0, Ordering::Release);
        }
        let b = s.bottom.0.load(Ordering::Relaxed).wrapping_sub(1);
        s.bottom.0.store(b, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        let t = s.top.0.load(Ordering::Relaxed);
        let diff = b.wrapping_sub(t);
        if diff < 0 {
            s.bottom.0.store(t, Ordering::Relaxed);
            return None;
        }
        if diff == 0 {
            // Last element: race against concurrent stealers on `top`.
            let won = s
                .top
                .0
                .compare_exchange(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
                .is_ok();
            s.bottom.0.store(t.wrapping_add(1), Ordering::Relaxed);
            if !won {
                return None;
            }
        }
        let slot = &s.slots[(b as usize) & s.mask];
        // SAFETY: Either `t < b` (unreachable by stealers) or this thread won the `top` CAS
        // for slot `b == t`, granting exclusive read ownership of the initialized element.
        let item = unsafe { (*slot.value.get()).assume_init_read() };
        slot.occupied.store(false, Ordering::Release);
        Some(item)
    }

    pub fn steal(&self) -> Option<T> {
        let s = &*self.state;
        loop {
            let t = s.top.0.load(Ordering::Acquire);
            fence(Ordering::SeqCst);
            let b = s.bottom.0.load(Ordering::Acquire);
            if t.wrapping_sub(b) >= 0 {
                if s.overflow_len.load(Ordering::Acquire) > 0 {
                    let mut ov = s.overflow.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(item) = ov.pop_front() {
                        s.overflow_len.store(ov.len(), Ordering::Release);
                        return Some(item);
                    }
                    s.overflow_len.store(0, Ordering::Release);
                }
                return None;
            }
            if s
                .top
                .0
                .compare_exchange_weak(t, t.wrapping_add(1), Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                let slot = &s.slots[(t as usize) & s.mask];
                // SAFETY: Winning the `top` CAS (`t -> t + 1`) grants unique ownership of slot `t`,
                // whose write happened-before `bottom` Release store observed above.
                let item = unsafe { (*slot.value.get()).assume_init_read() };
                slot.occupied.store(false, Ordering::Release);
                return Some(item);
            }
            core::hint::spin_loop();
        }
    }

    pub fn len(&self) -> usize {
        let s = &*self.state;
        let t = s.top.0.load(Ordering::Acquire);
        let b = s.bottom.0.load(Ordering::Acquire);
        let ring = b.wrapping_sub(t).max(0) as usize;
        ring + s.overflow_len.load(Ordering::Acquire)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T> Drop for DequeState<T> {
    fn drop(&mut self) {
        let t = *self.top.0.get_mut();
        let b = *self.bottom.0.get_mut();
        let mut idx = t;
        while idx.wrapping_sub(b) < 0 {
            let slot = &mut self.slots[(idx as usize) & self.mask];
            if *slot.occupied.get_mut() {
                // SAFETY: Exclusive `&mut self` in Drop guarantees no other readers/writers;
                // `occupied == true` guarantees this slot holds an initialized `T`.
                unsafe {
                    slot.value.get_mut().assume_init_drop();
                }
                *slot.occupied.get_mut() = false;
            }
            idx = idx.wrapping_add(1);
        }
    }
}

#[derive(Clone, Copy)]
struct ParallelJob {
    fn_ptr: unsafe fn(*const c_void, usize, usize),
    env_ptr: *const c_void,
    total: usize,
    chunk_sz: usize,
    num_chunks: usize,
}

unsafe fn noop_job(_: *const c_void, _: usize, _: usize) {}

struct PoolShared {
    num_threads: usize,
    job: UnsafeCell<ParallelJob>,
    /// Incremented by caller (Release/SeqCst) when a new job is published.
    job_epoch: CachePadded<AtomicU64>,
    /// Set `true` by caller once all chunks finish so late workers exit immediately before reuse.
    job_closed: CachePadded<AtomicBool>,
    /// Lock-free dynamic chunk cursor shared by all threads.
    next_chunk: CachePadded<AtomicUsize>,
    /// Completed chunk count for the current job.
    done_chunks: CachePadded<AtomicUsize>,
    /// Number of background workers currently inside the active job scope.
    active_workers: CachePadded<AtomicUsize>,
    shutdown: AtomicBool,
    sleep_lock: Mutex<()>,
    wake_cv: Condvar,
    sleeping_workers: AtomicUsize,
}

// SAFETY: `PoolShared::job` is written only by the thread holding `dispatch_lock` while
// `active_workers == 0`, and read by workers only between `job_epoch` Acquire load and
// `active_workers` Release decrement.
unsafe impl Send for PoolShared {}
unsafe impl Sync for PoolShared {}

/// Persistent ultra-low-latency parallel thread pool (`044`) with lock-free atomic broadcast
/// `parallel_for` dispatch (inspired by OpenMP / PyTorch ATen intraop pool).
pub struct CpuWorkStealingPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    /// Serializes concurrent `parallel_for` callers so stack-borrowed closures stay sound.
    dispatch_lock: Mutex<()>,
}

impl CpuWorkStealingPool {
    pub fn new(num_threads: usize) -> Arc<Self> {
        let count = num_threads.max(1);
        let shared = Arc::new(PoolShared {
            num_threads: count,
            job: UnsafeCell::new(ParallelJob {
                fn_ptr: noop_job,
                env_ptr: core::ptr::null(),
                total: 0,
                chunk_sz: 1,
                num_chunks: 0,
            }),
            job_epoch: CachePadded(AtomicU64::new(0)),
            job_closed: CachePadded(AtomicBool::new(true)),
            next_chunk: CachePadded(AtomicUsize::new(0)),
            done_chunks: CachePadded(AtomicUsize::new(0)),
            active_workers: CachePadded(AtomicUsize::new(0)),
            shutdown: AtomicBool::new(false),
            sleep_lock: Mutex::new(()),
            wake_cv: Condvar::new(),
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
                        let cur = sh.job_epoch.0.load(Ordering::Acquire);
                        if cur != seen_epoch {
                            seen_epoch = cur;
                            sh.active_workers.0.fetch_add(1, Ordering::AcqRel);
                            // Re-check `job_closed` after incrementing `active_workers` to guarantee
                            // caller never mutates `sh.job` while we read it.
                            if !sh.job_closed.0.load(Ordering::Acquire) {
                                // SAFETY: caller keeps `job` immutable until `job_closed == true && active_workers == 0`.
                                let job = unsafe { *sh.job.get() };
                                loop {
                                    let c = sh.next_chunk.0.fetch_add(1, Ordering::Relaxed);
                                    if c >= job.num_chunks {
                                        break;
                                    }
                                    let start = c * job.chunk_sz;
                                    let end = (start + job.chunk_sz).min(job.total);
                                    // SAFETY: `parallel_for` guarantees `env_ptr` outlives execution.
                                    unsafe {
                                        (job.fn_ptr)(job.env_ptr, start, end);
                                    }
                                    sh.done_chunks.0.fetch_add(1, Ordering::Release);
                                }
                            }
                            sh.active_workers.0.fetch_sub(1, Ordering::Release);
                            continue;
                        }
                        if sh.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        // Adaptive spin (~0.4ms) before parking so back-to-back layers / benchmark
                        // iterations incur ZERO futex wakeup latency while idle threads still sleep.
                        let mut found = false;
                        for _ in 0..65_536 {
                            core::hint::spin_loop();
                            if sh.job_epoch.0.load(Ordering::Acquire) != seen_epoch
                                || sh.shutdown.load(Ordering::Acquire)
                            {
                                found = true;
                                break;
                            }
                        }
                        if found {
                            continue;
                        }
                        let mut g = sh.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
                        sh.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                        while sh.job_epoch.0.load(Ordering::SeqCst) == seen_epoch
                            && !sh.shutdown.load(Ordering::SeqCst)
                        {
                            g = sh.wake_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                        sh.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                        if sh.shutdown.load(Ordering::Acquire)
                            && sh.job_epoch.0.load(Ordering::Acquire) == seen_epoch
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
        self.shared.num_threads
    }

    /// Executes `f(start, end)` in parallel across `[0, total)` in chunks of at least `grain`.
    ///
    /// Uses single-atomic-broadcast dynamic chunking across all worker threads + the calling
    /// thread (worker 0) and blocks until every chunk finishes.
    pub fn parallel_for<F>(&self, total: usize, grain: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        let n_threads = self.shared.num_threads;
        let eff_grain = grain.max(1);
        if n_threads <= 1 || total <= eff_grain {
            f(0, total);
            return;
        }

        let _guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // Split into up to `4 * n_threads` chunks for fine dynamic load balance (critical for triangular/causal workloads).
        let max_chunks = (n_threads * 4).min(total.div_ceil(eff_grain));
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

        // Wait for any straggler worker from a prior epoch to leave the job scope (normally already 0).
        while self.shared.active_workers.0.load(Ordering::Acquire) > 0 {
            core::hint::spin_loop();
        }

        // SAFETY: `dispatch_lock` held and `active_workers == 0`, so we have exclusive access to `job`.
        unsafe {
            *self.shared.job.get() = ParallelJob {
                fn_ptr: trampoline::<F>,
                env_ptr: (&f as *const F) as *const c_void,
                total,
                chunk_sz,
                num_chunks,
            };
        }
        self.shared.next_chunk.0.store(0, Ordering::Relaxed);
        self.shared.done_chunks.0.store(0, Ordering::Relaxed);
        self.shared.job_closed.0.store(false, Ordering::Release);

        // Dekker SeqCst pair with worker's `sleeping_workers.fetch_add(SeqCst)` + `job_epoch.load(SeqCst)`.
        self.shared.job_epoch.0.fetch_add(1, Ordering::SeqCst);

        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }

        // Caller participates as worker 0 until all chunks are claimed.
        loop {
            let c = self.shared.next_chunk.0.fetch_add(1, Ordering::Relaxed);
            if c >= num_chunks {
                break;
            }
            let start = c * chunk_sz;
            let end = (start + chunk_sz).min(total);
            f(start, end);
            self.shared.done_chunks.0.fetch_add(1, Ordering::Release);
        }

        while self.shared.done_chunks.0.load(Ordering::Acquire) < num_chunks {
            core::hint::spin_loop();
        }
        self.shared.job_closed.0.store(true, Ordering::Release);
        while self.shared.active_workers.0.load(Ordering::Acquire) > 0 {
            core::hint::spin_loop();
        }
    }

    /// Safe parallel element-range mutation over `data`: invokes `f(start_idx, subslice)` on
    /// strictly disjoint mutable sub-slices, completely eliminating caller-side `unsafe` pointers.
    pub fn parallel_for_slice_mut<T: Send, F>(&self, data: &mut [T], grain: usize, f: F)
    where
        F: Fn(usize, &mut [T]) + Sync,
    {
        let total = data.len();
        if total == 0 {
            return;
        }
        let base_addr = data.as_mut_ptr() as usize;
        self.parallel_for(total, grain, move |s, e| {
            // SAFETY: `parallel_for` partitions `[0, total)` into strictly disjoint half-open
            // ranges `[s, e)` and joins all worker threads before returning `&mut [T]` to caller.
            // `T: Send` guarantees transferring unique mutable access across threads is sound.
            let sub = unsafe { core::slice::from_raw_parts_mut((base_addr as *mut T).add(s), e - s) };
            f(s, sub);
        });
    }

    /// Safe parallel chunked mutation over `data` where each logical item occupies `chunk_len`
    /// elements: invokes `f(chunk_idx, chunk_slice)` for each disjoint chunk.
    pub fn parallel_for_chunks_mut<T: Send, F>(
        &self,
        data: &mut [T],
        chunk_len: usize,
        grain_chunks: usize,
        f: F,
    ) where
        F: Fn(usize, &mut [T]) + Sync,
    {
        if chunk_len == 0 || data.is_empty() {
            return;
        }
        let n_chunks = data.len() / chunk_len;
        if n_chunks == 0 {
            return;
        }
        let base_addr = data.as_mut_ptr() as usize;
        self.parallel_for(n_chunks, grain_chunks, move |c0, c1| {
            // SAFETY: `[c0, c1)` ranges are strictly disjoint across workers and bounded by
            // `n_chunks * chunk_len <= data.len()`; all threads join before `data` is accessible.
            let span = unsafe {
                core::slice::from_raw_parts_mut(
                    (base_addr as *mut T).add(c0 * chunk_len),
                    (c1 - c0) * chunk_len,
                )
            };
            for (rel, chunk) in span.chunks_exact_mut(chunk_len).enumerate() {
                f(c0 + rel, chunk);
            }
        });
    }

    /// Safe parallel chunked mutation over two independent mutable slices (`a` and `b`) that
    /// share the same logical item count `n_chunks`.
    pub fn parallel_for_2_chunks_mut<T: Send, U: Send, F>(
        &self,
        a: &mut [T],
        chunk_a: usize,
        b: &mut [U],
        chunk_b: usize,
        grain_chunks: usize,
        f: F,
    ) where
        F: Fn(usize, &mut [T], &mut [U]) + Sync,
    {
        if chunk_a == 0 || chunk_b == 0 {
            return;
        }
        let n_chunks = (a.len() / chunk_a).min(b.len() / chunk_b);
        if n_chunks == 0 {
            return;
        }
        let base_a = a.as_mut_ptr() as usize;
        let base_b = b.as_mut_ptr() as usize;
        self.parallel_for(n_chunks, grain_chunks, move |c0, c1| {
            // SAFETY: `a` and `b` are distinct `&mut` borrows passed into this call (no aliasing
            // between `a` and `b`), and `[c0, c1)` partitions are strictly disjoint across workers.
            let span_a = unsafe {
                core::slice::from_raw_parts_mut(
                    (base_a as *mut T).add(c0 * chunk_a),
                    (c1 - c0) * chunk_a,
                )
            };
            // SAFETY: `b` is a distinct `&mut` borrow from `a` and `[c0, c1)` partitions are disjoint across workers.
            let span_b = unsafe {
                core::slice::from_raw_parts_mut(
                    (base_b as *mut U).add(c0 * chunk_b),
                    (c1 - c0) * chunk_b,
                )
            };
            for (rel, (ca, cb)) in span_a
                .chunks_exact_mut(chunk_a)
                .zip(span_b.chunks_exact_mut(chunk_b))
                .enumerate()
            {
                f(c0 + rel, ca, cb);
            }
        });
    }

    /// Safe parallel chunked mutation over one required mutable slice `a` and one optional
    /// mutable slice `b`, physically eliminating `None => 0usize` NULL pointer sentinels.
    pub fn parallel_for_opt_2_chunks_mut<T: Send, U: Send, F>(
        &self,
        a: &mut [T],
        chunk_a: usize,
        b: Option<&mut [U]>,
        chunk_b: usize,
        grain_chunks: usize,
        f: F,
    ) where
        F: Fn(usize, &mut [T], Option<&mut [U]>) + Sync,
    {
        match b {
            Some(bs) => self.parallel_for_2_chunks_mut(
                a,
                chunk_a,
                bs,
                chunk_b,
                grain_chunks,
                |idx, ca, cb| f(idx, ca, Some(cb)),
            ),
            None => self.parallel_for_chunks_mut(a, chunk_a, grain_chunks, |idx, ca| {
                f(idx, ca, None);
            }),
        }
    }

    /// Safe parallel chunked mutation over three independent mutable slices (`a`, `b`, `c`).
    #[allow(clippy::too_many_arguments)]
    pub fn parallel_for_3_chunks_mut<T: Send, U: Send, V: Send, F>(
        &self,
        a: &mut [T],
        chunk_a: usize,
        b: &mut [U],
        chunk_b: usize,
        c: &mut [V],
        chunk_c: usize,
        grain_chunks: usize,
        f: F,
    ) where
        F: Fn(usize, &mut [T], &mut [U], &mut [V]) + Sync,
    {
        if chunk_a == 0 || chunk_b == 0 || chunk_c == 0 {
            return;
        }
        let n_chunks = (a.len() / chunk_a)
            .min(b.len() / chunk_b)
            .min(c.len() / chunk_c);
        if n_chunks == 0 {
            return;
        }
        let base_a = a.as_mut_ptr() as usize;
        let base_b = b.as_mut_ptr() as usize;
        let base_c = c.as_mut_ptr() as usize;
        self.parallel_for(n_chunks, grain_chunks, move |c0, c1| {
            // SAFETY: `a`, `b`, `c` are distinct `&mut` borrows and `[c0, c1)` partitions are
            // strictly disjoint across workers; all threads join before returning.
            let span_a = unsafe {
                core::slice::from_raw_parts_mut(
                    (base_a as *mut T).add(c0 * chunk_a),
                    (c1 - c0) * chunk_a,
                )
            };
            // SAFETY: `b` is disjoint from `a`/`c` and `[c0, c1)` partitions are disjoint across workers.
            let span_b = unsafe {
                core::slice::from_raw_parts_mut(
                    (base_b as *mut U).add(c0 * chunk_b),
                    (c1 - c0) * chunk_b,
                )
            };
            // SAFETY: `c` is disjoint from `a`/`b` and `[c0, c1)` partitions are disjoint across workers.
            let span_c = unsafe {
                core::slice::from_raw_parts_mut(
                    (base_c as *mut V).add(c0 * chunk_c),
                    (c1 - c0) * chunk_c,
                )
            };
            for (rel, ((ca, cb), cc)) in span_a
                .chunks_exact_mut(chunk_a)
                .zip(span_b.chunks_exact_mut(chunk_b))
                .zip(span_c.chunks_exact_mut(chunk_c))
                .enumerate()
            {
                f(c0 + rel, ca, cb, cc);
            }
        });
    }
}

impl Drop for CpuWorkStealingPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self
                .shared
                .sleep_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod work_stealing_deque_tests {
    use super::WorkStealingDeque;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn lifo_local_pop_and_fifo_steal_including_overflow() {
        let dq = WorkStealingDeque::with_capacity(4);
        for i in 0..10u64 {
            dq.push_local(i);
        }
        assert_eq!(dq.len(), 10);
        // LIFO local pop takes newest items first (including overflow tail).
        assert_eq!(dq.pop_local(), Some(9));
        assert_eq!(dq.pop_local(), Some(8));
        // FIFO steal takes oldest items first (from ring buffer head).
        assert_eq!(dq.steal(), Some(0));
        assert_eq!(dq.steal(), Some(1));
        assert_eq!(dq.len(), 6);
        // Drain remaining via steal: 2, 3, 4, 5, 6, 7.
        let mut drained = Vec::new();
        while let Some(v) = dq.steal() {
            drained.push(v);
        }
        assert_eq!(drained, vec![2, 3, 4, 5, 6, 7]);
        assert!(dq.is_empty());
        assert_eq!(dq.pop_local(), None);
        assert_eq!(dq.steal(), None);
    }

    #[test]
    fn drop_releases_remaining_ring_and_overflow_items_exactly_once() {
        struct Tracked(Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let dq = WorkStealingDeque::with_capacity(4);
            for _ in 0..9 {
                dq.push_local(Tracked(Arc::clone(&drops)));
            }
            let _ = dq.pop_local();
            let _ = dq.steal();
            assert_eq!(drops.load(Ordering::Relaxed), 2);
        }
        assert_eq!(drops.load(Ordering::Relaxed), 9);
    }

    #[test]
    fn concurrent_owner_and_stealers_lose_or_duplicate_zero_items() {
        const TOTAL: usize = 4096;
        let dq: Arc<WorkStealingDeque<usize>> = Arc::new(WorkStealingDeque::with_capacity(64));
        let done_pushing = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let seen: Arc<Vec<AtomicUsize>> =
            Arc::new((0..TOTAL).map(|_| AtomicUsize::new(0)).collect());

        let mut stealers = Vec::new();
        for _ in 0..4 {
            let dq_s = Arc::clone(&dq);
            let done_s = Arc::clone(&done_pushing);
            let seen_s = Arc::clone(&seen);
            stealers.push(thread::spawn(move || loop {
                if let Some(v) = dq_s.steal() {
                    seen_s[v].fetch_add(1, Ordering::Relaxed);
                } else if done_s.load(Ordering::Acquire) {
                    if let Some(v) = dq_s.steal() {
                        seen_s[v].fetch_add(1, Ordering::Relaxed);
                    } else {
                        break;
                    }
                } else {
                    thread::yield_now();
                }
            }));
        }

        for i in 0..TOTAL {
            dq.push_local(i);
            if i % 3 == 0 {
                if let Some(v) = dq.pop_local() {
                    seen[v].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        while let Some(v) = dq.pop_local() {
            seen[v].fetch_add(1, Ordering::Relaxed);
        }
        done_pushing.store(true, Ordering::Release);
        for h in stealers {
            h.join().unwrap();
        }
        for (i, slot) in seen.iter().enumerate() {
            assert_eq!(slot.load(Ordering::Relaxed), 1, "item {i} count mismatch");
        }
        assert!(dq.is_empty());
    }
}
