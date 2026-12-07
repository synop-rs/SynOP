//! L1 Caching Block Allocator (`CachingAllocator`, `PooledBuffer`):
//! Power-of-two size-class free-list pool over any `Arc<dyn HardwareDevice>` (CPU/CUDA/ROCm/Metal/Vulkan/TPU)
//! eliminating redundant `cuMemAlloc`/`mmap` calls on hot training & inference loops.

use core::any::Any;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use synop_hal::{AllocHint, DeviceBuffer, DeviceHandle, HalResult, HardwareDevice};

const MIN_BUCKET_BYTES: usize = 256;
const MAX_CACHED_PER_BUCKET: usize = 256;

/// Device-agnostic power-of-two caching block allocator.
pub struct CachingAllocator {
    device: Arc<dyn HardwareDevice>,
    free_buckets: Mutex<HashMap<usize, Vec<Box<dyn DeviceBuffer>>>>,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    live_bytes: AtomicUsize,
    cached_bytes: AtomicUsize,
}

impl CachingAllocator {
    pub fn new(device: Arc<dyn HardwareDevice>) -> Arc<Self> {
        Arc::new(Self {
            device,
            free_buckets: Mutex::new(HashMap::new()),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            live_bytes: AtomicUsize::new(0),
            cached_bytes: AtomicUsize::new(0),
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

    pub fn live_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Relaxed)
    }

    pub fn cached_bytes(&self) -> usize {
        self.cached_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    fn bucket_size(bytes: usize) -> usize {
        bytes.max(MIN_BUCKET_BYTES).next_power_of_two()
    }

    /// Allocates a buffer of at least `bytes`, reusing a cached size-class block when available.
    pub fn allocate(self: &Arc<Self>, bytes: usize, align: usize) -> HalResult<Arc<PooledBuffer>> {
        let bucket = Self::bucket_size(bytes);
        let eff_align = align.max(256);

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
                self.device
                    .allocate(bucket, eff_align, AllocHint::device_local())?
            }
        };

        self.live_bytes.fetch_add(bucket, Ordering::Relaxed);
        Ok(Arc::new(PooledBuffer {
            inner: Some(inner),
            logical_len: bytes,
            bucket_len: bucket,
            allocator: Arc::clone(self),
        }))
    }

    /// Drops every cached free block immediately, returning VRAM/RAM to the hardware driver.
    pub fn empty_cache(&self) {
        let mut map = self.free_buckets.lock().expect("caching allocator poisoned");
        map.clear();
        self.cached_bytes.store(0, Ordering::Relaxed);
    }

    fn recycle(&self, bucket: usize, buf: Box<dyn DeviceBuffer>) {
        self.live_bytes.fetch_sub(bucket, Ordering::Relaxed);
        let mut map = self.free_buckets.lock().expect("caching allocator poisoned");
        let list = map.entry(bucket).or_default();
        if list.len() < MAX_CACHED_PER_BUCKET {
            list.push(buf);
            self.cached_bytes.fetch_add(bucket, Ordering::Relaxed);
        }
    }
}

/// RAII pooled buffer implementing `DeviceBuffer`; automatically returns to `CachingAllocator` on drop.
pub struct PooledBuffer {
    inner: Option<Box<dyn DeviceBuffer>>,
    logical_len: usize,
    bucket_len: usize,
    allocator: Arc<CachingAllocator>,
}

impl PooledBuffer {
    pub fn inner_buf(&self) -> &dyn DeviceBuffer {
        self.inner.as_deref().expect("PooledBuffer already dropped")
    }

    pub fn bucket_len(&self) -> usize {
        self.bucket_len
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
            self.allocator.recycle(self.bucket_len, buf);
        }
    }
}
