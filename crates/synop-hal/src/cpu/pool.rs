//! Module `044`: Persistent Work-Stealing Thread Pool (`WorkStealingDeque`, `CpuWorkStealingPool`)
//! with zero-allocation `parallel_for` dispatch (inspired by PyTorch ATen intraop pool).

use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering, fence};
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
                        let mut g = sh.epoch.lock().unwrap_or_else(|e| e.into_inner());
                        sh.sleeping_workers.fetch_add(1, Ordering::SeqCst);
                        while *g == seen_epoch
                            && sh.active_tasks.load(Ordering::SeqCst) == 0
                            && !sh.shutdown.load(Ordering::SeqCst)
                        {
                            g = sh.wake_cv.wait(g).unwrap_or_else(|e| e.into_inner());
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

        let _guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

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
            let mut ep = self.shared.epoch.lock().unwrap_or_else(|e| e.into_inner());
            *ep = ep.wrapping_add(1);
            self.shared.wake_cv.notify_all();
        }

        // Caller participates as worker 0 until all chunks complete.
        while remaining.load(Ordering::Acquire) > 0 {
            if let Some(task) = self.shared.try_fetch(0) {
                // SAFETY: `parallel_for` keeps `f` and `remaining` alive until `remaining == 0`.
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
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut ep = self.shared.epoch.lock().unwrap_or_else(|e| e.into_inner());
            *ep = ep.wrapping_add(1);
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
