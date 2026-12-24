//! L1 Caching Block Allocator (`CachingAllocator`, `PooledBuffer`):
//! - 8-sub-bucket geometric size classes (`<= 12.5%` worst-case internal fragmentation vs 50% power-of-two)
//! - Event-gated deferred recycling (`PooledBuffer::record_stream`) for multi-stream / async NCCL safety
//! - Automatic OOM fallback eviction (`poll_deferred` + `empty_cache` + retry)
//! - Lock-free `peak_live_bytes` / `peak_reserved_bytes` telemetry

use core::any::Any;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use synop_hal::{
    AllocHint, DeviceBuffer, DeviceHandle, EventFlags, ExecutionStream, HalEventToken, HalResult,
    HardwareDevice,
};

const MIN_BUCKET_BYTES: usize = 256;
const SUB_BUCKET_THRESHOLD: usize = 2048;
const MAX_CACHED_PER_BUCKET: usize = 128;

struct DeferredBlock {
    bucket: usize,
    buf: Box<dyn DeviceBuffer>,
    events: Vec<HalEventToken>,
}

/// Device-agnostic geometric-bucket caching block allocator with cross-stream event safety
/// and lock-free peak memory telemetry.
pub struct CachingAllocator {
    device: Arc<dyn HardwareDevice>,
    free_buckets: Mutex<HashMap<usize, Vec<Box<dyn DeviceBuffer>>>>,
    pending_free: Mutex<Vec<DeferredBlock>>,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    oom_recoveries: AtomicU64,
    live_bytes: AtomicUsize,
    cached_bytes: AtomicUsize,
    deferred_bytes: AtomicUsize,
    peak_live_bytes: AtomicUsize,
    peak_reserved_bytes: AtomicUsize,
    /// Optional upper bound on cached bytes (0 = unbounded, relying on OOM auto-eviction).
    max_cached_bytes: AtomicUsize,
}

impl CachingAllocator {
    pub fn new(device: Arc<dyn HardwareDevice>) -> Arc<Self> {
        Arc::new(Self {
            device,
            free_buckets: Mutex::new(HashMap::new()),
            pending_free: Mutex::new(Vec::new()),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            oom_recoveries: AtomicU64::new(0),
            live_bytes: AtomicUsize::new(0),
            cached_bytes: AtomicUsize::new(0),
            deferred_bytes: AtomicUsize::new(0),
            peak_live_bytes: AtomicUsize::new(0),
            peak_reserved_bytes: AtomicUsize::new(0),
            max_cached_bytes: AtomicUsize::new(0),
        })
    }

    pub fn device(&self) -> &Arc<dyn HardwareDevice> {
        &self.device
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache_hits.load(Ordering::Relaxed)
    }

    pub fn cache_misses(&self) -> u64 {
        self.cache_misses.load(Ordering::Relaxed)
    }

    pub fn oom_recoveries(&self) -> u64 {
        self.oom_recoveries.load(Ordering::Relaxed)
    }

    pub fn live_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Relaxed)
    }

    pub fn cached_bytes(&self) -> usize {
        self.cached_bytes.load(Ordering::Relaxed)
    }

    pub fn deferred_bytes(&self) -> usize {
        self.deferred_bytes.load(Ordering::Relaxed)
    }

    pub fn reserved_bytes(&self) -> usize {
        self.live_bytes() + self.cached_bytes() + self.deferred_bytes()
    }

    pub fn peak_live_bytes(&self) -> usize {
        self.peak_live_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_reserved_bytes(&self) -> usize {
        self.peak_reserved_bytes.load(Ordering::Relaxed)
    }

    /// Sets an explicit byte cap on cached free blocks (0 disables the cap).
    pub fn set_max_cached_bytes(&self, cap: usize) {
        self.max_cached_bytes.store(cap, Ordering::Relaxed);
    }

    /// Resets peak telemetry counters to the current live and reserved byte levels.
    pub fn reset_peak_stats(&self) {
        let live = self.live_bytes();
        let reserved = self.reserved_bytes();
        self.peak_live_bytes.store(live, Ordering::Relaxed);
        self.peak_reserved_bytes.store(reserved, Ordering::Relaxed);
    }

    #[inline]
    fn update_peaks(&self) {
        let live = self.live_bytes.load(Ordering::Relaxed);
        self.peak_live_bytes.fetch_max(live, Ordering::Relaxed);
        let reserved = live
            + self.cached_bytes.load(Ordering::Relaxed)
            + self.deferred_bytes.load(Ordering::Relaxed);
        self.peak_reserved_bytes
            .fetch_max(reserved, Ordering::Relaxed);
    }

    /// 8-sub-bucket geometric size class (`<= 12.5%` worst-case internal fragmentation for
    /// allocations `> 2 KiB`, always 256-byte aligned).
    #[inline]
    pub fn bucket_size(bytes: usize) -> usize {
        let clamped = bytes.max(MIN_BUCKET_BYTES);
        if clamped <= SUB_BUCKET_THRESHOLD {
            return clamped.next_power_of_two();
        }
        let next_pow2 = clamped.next_power_of_two();
        let prev_pow2 = next_pow2 >> 1;
        let step = prev_pow2 >> 3; // 1/8 of prev_pow2 (>= 256B since prev_pow2 >= 2048)
        clamped.div_ceil(step) * step
    }

    /// Polls cross-stream deferred buffers and promotes completed ones into `free_buckets`.
    /// Returns the number of buffers promoted.
    pub fn poll_deferred(&self) -> usize {
        if self.deferred_bytes.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        let mut ready = Vec::new();
        {
            let mut pending = self.pending_free.lock().expect("pending_free poisoned");
            let mut idx = 0;
            while idx < pending.len() {
                let all_done = pending[idx]
                    .events
                    .iter()
                    .all(|tok| self.device.query_event(tok).unwrap_or(true));
                if all_done {
                    let block = pending.swap_remove(idx);
                    self.deferred_bytes
                        .fetch_sub(block.bucket, Ordering::Relaxed);
                    ready.push((block.bucket, block.buf));
                } else {
                    idx += 1;
                }
            }
        }
        let promoted = ready.len();
        for (bucket, buf) in ready {
            self.return_to_cache(bucket, buf);
        }
        promoted
    }

    /// Allocates a buffer of at least `bytes`, reusing a cached size-class block when available.
    /// On driver OOM, automatically promotes completed deferred blocks, flushes the cache, and retries once.
    pub fn allocate(self: &Arc<Self>, bytes: usize, align: usize) -> HalResult<Arc<PooledBuffer>> {
        let bucket = Self::bucket_size(bytes);
        let eff_align = align.max(256);

        if self.deferred_bytes.load(Ordering::Relaxed) > 0 {
            self.poll_deferred();
        }

        let maybe_cached = {
            let mut map = self.free_buckets.lock().expect("caching allocator poisoned");
            map.get_mut(&bucket).and_then(|v| v.pop())
        };

        let inner = match maybe_cached {
            Some(buf) => {
                self.cache_hits.fetch_add(1, Ordering::Relaxed);
                self.cached_bytes.fetch_sub(bucket, Ordering::Relaxed);
                buf
            }
            None => {
                self.cache_misses.fetch_add(1, Ordering::Relaxed);
                match self
                    .device
                    .allocate(bucket, eff_align, AllocHint::device_local())
                {
                    Ok(buf) => buf,
                    Err(first_err) => {
                        // OOM recovery path: flush all cached free blocks and retry once.
                        self.poll_deferred();
                        let had_cached = self.cached_bytes() > 0;
                        if had_cached {
                            self.empty_cache();
                            let buf = self.device.allocate(
                                bucket,
                                eff_align,
                                AllocHint::device_local(),
                            )?;
                            self.oom_recoveries.fetch_add(1, Ordering::Relaxed);
                            buf
                        } else {
                            return Err(first_err);
                        }
                    }
                }
            }
        };

        self.live_bytes.fetch_add(bucket, Ordering::Relaxed);
        self.update_peaks();
        Ok(Arc::new(PooledBuffer {
            inner: Some(inner),
            logical_len: bytes,
            bucket_len: bucket,
            allocator: Arc::clone(self),
            recorded_events: Mutex::new(Vec::new()),
        }))
    }

    /// Drops every cached free block immediately, returning VRAM/RAM to the hardware driver.
    pub fn empty_cache(&self) {
        self.poll_deferred();
        let mut map = self.free_buckets.lock().expect("caching allocator poisoned");
        map.clear();
        self.cached_bytes.store(0, Ordering::Relaxed);
    }

    fn return_to_cache(&self, bucket: usize, buf: Box<dyn DeviceBuffer>) {
        let cap = self.max_cached_bytes.load(Ordering::Relaxed);
        if cap > 0 && self.cached_bytes.load(Ordering::Relaxed) + bucket > cap {
            // Exceeds configured cache budget; drop `buf` directly to release to driver.
            return;
        }
        let mut map = self.free_buckets.lock().expect("caching allocator poisoned");
        let list = map.entry(bucket).or_default();
        if list.len() < MAX_CACHED_PER_BUCKET {
            list.push(buf);
            self.cached_bytes.fetch_add(bucket, Ordering::Relaxed);
        }
    }

    fn recycle(&self, bucket: usize, buf: Box<dyn DeviceBuffer>, events: Vec<HalEventToken>) {
        self.live_bytes.fetch_sub(bucket, Ordering::Relaxed);
        if events.is_empty() {
            // Fast path (single-stream): zero event overhead, immediate return to bucket.
            self.return_to_cache(bucket, buf);
            return;
        }
        let all_done = events
            .iter()
            .all(|tok| self.device.query_event(tok).unwrap_or(true));
        if all_done {
            self.return_to_cache(bucket, buf);
        } else {
            self.deferred_bytes.fetch_add(bucket, Ordering::Relaxed);
            let mut pending = self.pending_free.lock().expect("pending_free poisoned");
            pending.push(DeferredBlock {
                bucket,
                buf,
                events,
            });
        }
    }
}

/// RAII pooled buffer implementing `DeviceBuffer`; automatically returns to `CachingAllocator` on drop,
/// respecting cross-stream [`PooledBuffer::record_stream`] completion events.
pub struct PooledBuffer {
    inner: Option<Box<dyn DeviceBuffer>>,
    logical_len: usize,
    bucket_len: usize,
    allocator: Arc<CachingAllocator>,
    recorded_events: Mutex<Vec<HalEventToken>>,
}

impl PooledBuffer {
    /// Wraps an externally-owned [`DeviceBuffer`] (e.g. a zero-copy DLPack import) in a
    /// [`PooledBuffer`] with `bucket_len = 0` so dropping it releases the external handle
    /// directly without recycling into `CachingAllocator`.
    pub fn from_external(
        allocator: Arc<CachingAllocator>,
        buf: Box<dyn DeviceBuffer>,
        logical_len: usize,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: Some(buf),
            logical_len,
            bucket_len: 0,
            allocator,
            recorded_events: Mutex::new(Vec::new()),
        })
    }

    pub fn inner_buf(&self) -> &dyn DeviceBuffer {
        self.inner.as_deref().expect("PooledBuffer already dropped")
    }

    pub fn bucket_len(&self) -> usize {
        self.bucket_len
    }

    /// Marks this buffer as used by `stream` (e.g., an async NCCL communication or D2H offload
    /// stream). Prevents the allocator from reusing this memory until `stream` reaches this point.
    pub fn record_stream(&self, stream: &dyn ExecutionStream) -> HalResult<()> {
        let tok = self
            .allocator
            .device
            .record_event(stream, EventFlags::DEFAULT)?;
        let mut evs = self
            .recorded_events
            .lock()
            .expect("recorded_events poisoned");
        evs.push(tok);
        Ok(())
    }
}

impl DeviceBuffer for PooledBuffer {
    fn device(&self) -> DeviceHandle {
        self.inner_buf().device()
    }
    fn byte_len(&self) -> usize {
        self.logical_len
    }
    fn align(&self) -> usize {
        self.inner_buf().align()
    }
    fn raw_ptr(&self) -> usize {
        self.inner_buf().raw_ptr()
    }
    fn as_host_slice(&self) -> Option<&[u8]> {
        self.inner_buf().as_host_slice().map(|s| &s[..self.logical_len])
    }
    fn as_host_slice_mut(&mut self) -> Option<&mut [u8]> {
        let len = self.logical_len;
        self.inner
            .as_deref_mut()
            .expect("PooledBuffer already dropped")
            .as_host_slice_mut()
            .map(|s| &mut s[..len])
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.inner.take() {
            if self.bucket_len == 0 {
                // External zero-copy buffer (e.g. DLPack): drop directly to invoke owner deleter.
                drop(buf);
                return;
            }
            let events = std::mem::take(
                &mut *self
                    .recorded_events
                    .lock()
                    .expect("recorded_events poisoned"),
            );
            self.allocator.recycle(self.bucket_len, buf, events);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synop_hal::{CpuDevice, StreamLeaseKind, StreamPriority};

    #[test]
    fn sub_bucket_fragmentation_is_at_most_12_5_percent() {
        // Exact power-of-two stays exact
        assert_eq!(CachingAllocator::bucket_size(16 * 1024 * 1024), 16 * 1024 * 1024);
        // 17 MiB -> 18 MiB (5.9% overhead instead of 32 MiB / 47%!)
        assert_eq!(CachingAllocator::bucket_size(17 * 1024 * 1024), 18 * 1024 * 1024);
        // 513 MiB -> 576 MiB (12.3% overhead instead of 1024 MiB / 50%!)
        assert_eq!(CachingAllocator::bucket_size(513 * 1024 * 1024), 576 * 1024 * 1024);
        // Exhaustive check across large sizes: worst-case waste <= 12.5%
        for kb in [3usize, 5, 9, 17, 33, 65, 129, 257, 1025, 4097] {
            let req = kb * 1024;
            let b = CachingAllocator::bucket_size(req);
            assert!(b >= req && b % 256 == 0);
            let overhead = (b - req) as f64 / (req as f64);
            assert!(overhead <= 0.125 + 1e-9, "req={req}, bucket={b}, overhead={overhead}");
        }
    }

    #[test]
    fn peak_stats_and_record_stream_recycle_cleanly() {
        let dev = CpuDevice::new(2);
        let alloc = CachingAllocator::new(dev.clone());
        let stream = dev
            .create_stream(StreamPriority::Normal, StreamLeaseKind::Pooled, None)
            .unwrap();

        alloc.reset_peak_stats();
        {
            let b1 = alloc.allocate(17 * 1024, 256).unwrap();
            let b2 = alloc.allocate(17 * 1024, 256).unwrap();
            b1.record_stream(stream.as_ref()).unwrap();
            assert_eq!(alloc.peak_live_bytes(), b1.bucket_len() * 2);
            drop(b1);
            drop(b2);
        }
        alloc.poll_deferred();
        assert_eq!(alloc.live_bytes(), 0);
        assert!(alloc.cached_bytes() > 0);
        alloc.empty_cache();
        assert_eq!(alloc.cached_bytes(), 0);
    }
}
