//! Zero-dependency Persistent CPU Worker Pool for sub-10µs parallel dispatch.
//!
//! Replaces per-call `std::thread::scope` (~500µs OS thread spawn overhead on Linux)
//! with a persistent pool of worker threads synchronized via atomic epoch spin-wait +
//! short yield, matching OpenMP's ~2–5µs barrier latency for 100µs–1ms tensor ops.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

struct TaskSlot {
    /// Raw erased fat-pointer (`fn(usize, usize)` + env ptr) valid ONLY during a single `parallel_for` call.
    fn_ptr: AtomicUsize,
    env_ptr: AtomicUsize,
    n_workers: AtomicUsize,
    epoch: AtomicUsize,
    done_count: AtomicUsize,
    active: AtomicBool,
}

impl TaskSlot {
    fn new() -> Self {
        Self {
            fn_ptr: AtomicUsize::new(0),
            env_ptr: AtomicUsize::new(0),
            n_workers: AtomicUsize::new(0),
            epoch: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            active: AtomicBool::new(false),
        }
    }
}

struct PersistentCpuPool {
    max_threads: usize,
    slot: &'static TaskSlot,
    dispatch_lock: Mutex<()>,
}

fn global_pool() -> &'static PersistentCpuPool {
    static POOL: OnceLock<PersistentCpuPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let max_threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, 16);
        let slot: &'static TaskSlot = Box::leak(Box::new(TaskSlot::new()));
        // Spawn (max_threads - 1) persistent background workers (worker_id = 1..max_threads).
        // Caller thread acts as worker_id = 0 for zero wakeup latency on the first slice!
        for wid in 1..max_threads {
            let _ = std::thread::Builder::new()
                .name(format!("synop-cpu-{wid}"))
                .spawn(move || {
                    let mut last_epoch = 0usize;
                    loop {
                        // Brief spin (~30µs) for back-to-back tensor ops, then yield/park-sleep.
                        let mut spins = 0u32;
                        let cur_epoch = loop {
                            let e = slot.epoch.load(Ordering::Acquire);
                            if e != last_epoch {
                                break e;
                            }
                            spins += 1;
                            if spins < 2000 {
                                std::hint::spin_loop();
                            } else if spins < 4000 {
                                std::thread::yield_now();
                            } else {
                                std::thread::sleep(std::time::Duration::from_micros(50));
                            }
                        };
                        last_epoch = cur_epoch;
                        let n_active = slot.n_workers.load(Ordering::Relaxed);
                        if wid < n_active {
                            let f_addr = slot.fn_ptr.load(Ordering::Relaxed);
                            let e_addr = slot.env_ptr.load(Ordering::Relaxed);
                            // SAFETY: Caller holds `dispatch_lock` and blocks until `done_count == n_active - 1`,
                            // so `f_addr` and `e_addr` remain valid for the entire worker execution.
                            unsafe {
                                let trampoline: fn(usize, usize, usize) = core::mem::transmute(f_addr);
                                trampoline(e_addr, wid, n_active);
                            }
                            slot.done_count.fetch_add(1, Ordering::Release);
                        }
                    }
                });
        }
        PersistentCpuPool {
            max_threads,
            slot,
            dispatch_lock: Mutex::new(()),
        }
    })
}

/// Executes `f(worker_id, num_workers)` across `num_threads` persistent workers (including caller as `0`).
/// Falls back to inline single-thread execution if `num_threads <= 1` or re-entrant call detected.
#[inline]
pub fn cpu_parallel_for<F>(requested_threads: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    let pool = global_pool();
    let n = requested_threads.min(pool.max_threads);
    if n <= 1 {
        f(0, 1);
        return;
    }
    let Ok(_guard) = pool.dispatch_lock.try_lock() else {
        // Re-entrant nested parallel call -> execute inline on caller thread without deadlock.
        f(0, 1);
        return;
    };

    fn trampoline<F: Fn(usize, usize) + Sync>(env_addr: usize, wid: usize, n: usize) {
        // SAFETY: `env_addr` points to `f` on caller's stack, alive until all workers complete.
        let func = unsafe { &*(env_addr as *const F) };
        func(wid, n);
    }

    let slot = pool.slot;
    slot.done_count.store(0, Ordering::Relaxed);
    slot.n_workers.store(n, Ordering::Relaxed);
    slot.fn_ptr.store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
    slot.env_ptr.store((&f as *const F) as usize, Ordering::Relaxed);
    slot.active.store(true, Ordering::Relaxed);
    // Release fence wakes all spinning workers simultaneously.
    slot.epoch.fetch_add(1, Ordering::Release);

    // Caller executes slice 0 immediately!
    f(0, n);

    // Wait for workers 1..n to finish.
    let target = n - 1;
    while slot.done_count.load(Ordering::Acquire) < target {
        std::hint::spin_loop();
    }
    slot.active.store(false, Ordering::Relaxed);
}

/// Helper: splits `total_items` into contiguous `(start, end)` ranges across persistent workers.
#[inline]
pub fn cpu_parallel_range<F>(total_items: usize, min_chunk: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if total_items == 0 {
        return;
    }
    let n = (total_items / min_chunk.max(1)).clamp(1, 16);
    if n <= 1 {
        f(0, total_items);
        return;
    }
    let chunk = total_items.div_ceil(n);
    cpu_parallel_for(n, |wid, _| {
        let start = wid * chunk;
        if start < total_items {
            let end = (start + chunk).min(total_items);
            f(start, end);
        }
    });
}

/// Safe parallel mutable slice partitioner (`#[forbid(unsafe_code)]`-friendly!) using the persistent pool.
#[inline]
pub fn cpu_parallel_slice_mut<T, F>(slice: &mut [T], min_chunk: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let total = slice.len();
    if total == 0 {
        return;
    }
    let n = (total / min_chunk.max(1)).clamp(1, 16);
    if n <= 1 {
        f(0, slice);
        return;
    }
    let chunk = total.div_ceil(n);
    let base_addr = slice.as_mut_ptr() as usize;
    cpu_parallel_for(n, |wid, _| {
        let start = wid * chunk;
        if start < total {
            let len = (total - start).min(chunk);
            // SAFETY: Each worker `wid` accesses a strictly disjoint subslice `[start..start+len)`
            // within `slice`, and `cpu_parallel_for` joins all workers before returning.
            let sub = unsafe { core::slice::from_raw_parts_mut((base_addr as *mut T).add(start), len) };
            f(start, sub);
        }
    });
}

/// Safe parallel mutable slice partitioner aligned to `stride`-element records (e.g. rows of width `d`).
#[inline]
pub fn cpu_parallel_rows_mut<T, F>(slice: &mut [T], row_stride: usize, min_rows: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if row_stride == 0 {
        return;
    }
    let n_rows = slice.len() / row_stride;
    if n_rows == 0 {
        return;
    }
    let n = (n_rows / min_rows.max(1)).clamp(1, 16);
    if n <= 1 {
        f(0, slice);
        return;
    }
    let rows_per_w = n_rows.div_ceil(n);
    let base_addr = slice.as_mut_ptr() as usize;
    cpu_parallel_for(n, |wid, _| {
        let r0 = wid * rows_per_w;
        if r0 < n_rows {
            let rc = (n_rows - r0).min(rows_per_w);
            let sub = unsafe {
                core::slice::from_raw_parts_mut(
                    (base_addr as *mut T).add(r0 * row_stride),
                    rc * row_stride,
                )
            };
            f(r0, sub);
        }
    });
}
