//! Module `047`: Linux THP `mmap`/`madvise(MADV_HUGEPAGE)` + Size-Class NUMA Slab Allocator
//! with parallel first-touch page faulting (zero external crates).

use core::ffi::{c_int, c_void};
use core::ptr;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::cpu::pool::CpuWorkStealingPool;
use crate::pal::{HugePagePolicy, NumaNodeId};

#[cfg(target_os = "macos")]
mod macos_mmap {
    use core::ffi::c_void;
    pub const PROT_READ: i32 = 0x1;
    pub const PROT_WRITE: i32 = 0x2;
    pub const MAP_PRIVATE: i32 = 0x02;
    pub const MAP_ANON: i32 = 0x1000;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
}

#[cfg(target_os = "windows")]
mod win32_vm {
    use core::ffi::c_void;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        pub fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
    }
}

#[cfg(target_os = "linux")]
mod linux_mmap {
    use super::*;

    pub const PROT_READ: c_int = 0x1;
    pub const PROT_WRITE: c_int = 0x2;
    pub const MAP_PRIVATE: c_int = 0x02;
    pub const MAP_ANONYMOUS: c_int = 0x20;
    pub const MADV_HUGEPAGE: c_int = 14;
    pub const MADV_NOHUGEPAGE: c_int = 15;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, length: usize) -> c_int;
        pub fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    }
}

/// 2 MiB transparent huge-page threshold matching PyTorch's `CPUAllocator` THP heuristic.
pub const THP_THRESHOLD_BYTES: usize = 2 * 1024 * 1024;
const PAGE_SIZE: usize = 4096;

/// Backing allocation mode for a [`SlabAllocation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabBacking {
    /// Cached in a size-class slab free-list.
    SlabClass(usize),
    /// Direct OS `mmap` with optional `MADV_HUGEPAGE`.
    OsMmap { mapped_len: usize, thp_advised: bool },
}

/// RAII slab or THP `mmap` buffer owned by [`NumaSlabAllocator`].
pub struct SlabAllocation {
    ptr: *mut u8,
    byte_len: usize,
    backing: SlabBacking,
    allocator: Arc<NumaSlabAllocator>,
}

// SAFETY: exclusively owns `[ptr, ptr + byte_len)`.
unsafe impl Send for SlabAllocation {}
unsafe impl Sync for SlabAllocation {}

impl SlabAllocation {
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub const fn backing(&self) -> SlabBacking {
        self.backing
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: valid initialized region of `self.byte_len` bytes.
        unsafe { core::slice::from_raw_parts(self.ptr, self.byte_len) }
    }

    pub fn as_slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: uniquely borrowed for `self.byte_len` bytes.
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.byte_len) }
    }
}

impl Drop for SlabAllocation {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        self.allocator.release_raw(self.ptr, self.backing);
    }
}

/// Size-class NUMA slab + Linux THP `mmap` allocator (`047`).
///
/// Size classes: `[4 KiB, 64 KiB, 256 KiB, 1 MiB]`; allocations `>= 2 MiB` use direct OS `mmap`
/// with `madvise(MADV_HUGEPAGE)` and optional parallel first-touch page faulting.
pub struct NumaSlabAllocator {
    numa_node: NumaNodeId,
    free_lists: [Mutex<Vec<usize>>; 4],
    cache_hits: AtomicUsize,
    os_mmaps: AtomicUsize,
}

impl NumaSlabAllocator {
    pub const CLASS_SIZES: [usize; 4] = [4096, 65_536, 262_144, 1_048_576];
    const MAX_CACHED_PER_CLASS: usize = 32;

    pub fn new(numa_node: NumaNodeId) -> Arc<Self> {
        Arc::new(Self {
            numa_node,
            free_lists: [
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
            ],
            cache_hits: AtomicUsize::new(0),
            os_mmaps: AtomicUsize::new(0),
        })
    }

    pub const fn numa_node(&self) -> NumaNodeId {
        self.numa_node
    }

    pub fn cache_hits(&self) -> usize {
        self.cache_hits.load(Ordering::Relaxed)
    }

    pub fn os_mmaps(&self) -> usize {
        self.os_mmaps.load(Ordering::Relaxed)
    }

    fn os_mmap_alloc(len: usize, huge: HugePagePolicy) -> Option<(*mut u8, usize, bool)> {
        let page = crate::pal::OsPal::os_page_size().max(PAGE_SIZE);
        let mapped_len = len.max(page).div_ceil(page) * page;
        #[cfg(target_os = "linux")]
        {
            // SAFETY: anonymous private mapping, zero-initialized by Linux kernel on first fault.
            let p = unsafe {
                linux_mmap::mmap(
                    ptr::null_mut(),
                    mapped_len,
                    linux_mmap::PROT_READ | linux_mmap::PROT_WRITE,
                    linux_mmap::MAP_PRIVATE | linux_mmap::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if p == linux_mmap::MAP_FAILED || p.is_null() {
                return None;
            }
            let thp = match huge {
                HugePagePolicy::PreferTransparent | HugePagePolicy::Explicit2MiB
                    if mapped_len >= THP_THRESHOLD_BYTES =>
                {
                    // SAFETY: `p` is a valid non-null anonymous mapping of `mapped_len` bytes from `mmap`.
                    unsafe {
                        linux_mmap::madvise(p, mapped_len, linux_mmap::MADV_HUGEPAGE);
                    }
                    true
                }
                HugePagePolicy::Never => {
                    // SAFETY: `p` is a valid non-null anonymous mapping of `mapped_len` bytes from `mmap`.
                    unsafe {
                        linux_mmap::madvise(p, mapped_len, linux_mmap::MADV_NOHUGEPAGE);
                    }
                    false
                }
                _ => false,
            };
            Some((p as *mut u8, mapped_len, thp))
        }
        #[cfg(target_os = "macos")]
        {
            let _ = huge;
            // SAFETY: anonymous private mapping, zero-initialized by Darwin kernel on first fault.
            let p = unsafe {
                macos_mmap::mmap(
                    ptr::null_mut(),
                    mapped_len,
                    macos_mmap::PROT_READ | macos_mmap::PROT_WRITE,
                    macos_mmap::MAP_PRIVATE | macos_mmap::MAP_ANON,
                    -1,
                    0,
                )
            };
            if p == macos_mmap::MAP_FAILED || p.is_null() {
                None
            } else {
                Some((p as *mut u8, mapped_len, false))
            }
        }
        #[cfg(target_os = "windows")]
        {
            let _ = huge;
            // SAFETY: VirtualAlloc commits zero-initialized OS-page-aligned virtual memory.
            let p = unsafe {
                win32_vm::VirtualAlloc(
                    ptr::null_mut(),
                    mapped_len,
                    win32_vm::MEM_COMMIT | win32_vm::MEM_RESERVE,
                    win32_vm::PAGE_READWRITE,
                )
            };
            if p.is_null() {
                None
            } else {
                Some((p as *mut u8, mapped_len, false))
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            let _ = huge;
            let layout = std::alloc::Layout::from_size_align(mapped_len, 64).ok()?;
            // SAFETY: `layout` has non-zero size (`mapped_len` >= page size) and valid power-of-two alignment 64.
            let p = unsafe { std::alloc::alloc_zeroed(layout) };
            if p.is_null() {
                None
            } else {
                Some((p, mapped_len, false))
            }
        }
    }

    fn os_munmap_free(ptr: *mut u8, mapped_len: usize) {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `ptr` and `mapped_len` came directly from `mmap`.
            unsafe {
                linux_mmap::munmap(ptr as *mut c_void, mapped_len);
            }
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `ptr` and `mapped_len` came directly from `mmap`.
            unsafe {
                macos_mmap::munmap(ptr as *mut c_void, mapped_len);
            }
        }
        #[cfg(target_os = "windows")]
        {
            let _ = mapped_len;
            // SAFETY: `ptr` came directly from `VirtualAlloc`.
            unsafe {
                win32_vm::VirtualFree(ptr as *mut c_void, 0, win32_vm::MEM_RELEASE);
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            if let Ok(layout) = std::alloc::Layout::from_size_align(mapped_len, 64) {
                // SAFETY: `ptr` was allocated by `std::alloc::alloc_zeroed` with identical `(mapped_len, 64)` layout.
                unsafe { std::alloc::dealloc(ptr, layout) };
            }
        }
    }

    /// Allocates `bytes` from the NUMA slab cache (or THP `mmap` when `>= 2 MiB`).
    ///
    /// If `first_touch_pool` is `Some(pool)`, pages are faulted in parallel across workers so
    /// physical pages are placed locally per NUMA worker domain.
    pub fn allocate(
        self: &Arc<Self>,
        bytes: usize,
        huge: HugePagePolicy,
        zero_init: bool,
        first_touch_pool: Option<&CpuWorkStealingPool>,
    ) -> Option<SlabAllocation> {
        let req = bytes.max(1);
        if let Some((class_idx, &class_sz)) = Self::CLASS_SIZES
            .iter()
            .enumerate()
            .find(|(_, &sz)| req <= sz)
        {
            let maybe_ptr = self.free_lists[class_idx]
                .lock()
                .expect("slab free list poisoned")
                .pop();
            let ptr = match maybe_ptr {
                Some(addr) => {
                    self.cache_hits.fetch_add(1, Ordering::Relaxed);
                    let p = addr as *mut u8;
                    if zero_init {
                        // SAFETY: cached slab has size `class_sz >= req`.
                        unsafe { ptr::write_bytes(p, 0, bytes) };
                    }
                    p
                }
                None => {
                    let (p, _, _) = Self::os_mmap_alloc(class_sz, HugePagePolicy::Default)?;
                    self.os_mmaps.fetch_add(1, Ordering::Relaxed);
                    p
                }
            };
            return Some(SlabAllocation {
                ptr,
                byte_len: bytes,
                backing: SlabBacking::SlabClass(class_idx),
                allocator: Arc::clone(self),
            });
        }

        // Large allocation (>= 2 MiB): direct OS mmap + optional THP + parallel first-touch!
        let (ptr, mapped_len, thp_advised) = Self::os_mmap_alloc(req, huge)?;
        self.os_mmaps.fetch_add(1, Ordering::Relaxed);
        if let Some(pool) = first_touch_pool {
            let base_addr = ptr as usize;
            let pages = mapped_len / PAGE_SIZE;
            pool.parallel_for(pages, 16, move |p_start, p_end| {
                for p in p_start..p_end {
                    let addr = (base_addr + p * PAGE_SIZE) as *mut u8;
                    // SAFETY: disjoint 4 KiB page ranges inside freshly mapped region.
                    unsafe { ptr::write_volatile(addr, 0) };
                }
            });
        }
        Some(SlabAllocation {
            ptr,
            byte_len: bytes,
            backing: SlabBacking::OsMmap {
                mapped_len,
                thp_advised,
            },
            allocator: Arc::clone(self),
        })
    }

    fn release_raw(&self, ptr: *mut u8, backing: SlabBacking) {
        match backing {
            SlabBacking::SlabClass(idx) => {
                let mut fl = self.free_lists[idx]
                    .lock()
                    .expect("slab free list poisoned");
                if fl.len() < Self::MAX_CACHED_PER_CLASS {
                    fl.push(ptr as usize);
                } else {
                    drop(fl);
                    Self::os_munmap_free(ptr, Self::CLASS_SIZES[idx]);
                }
            }
            SlabBacking::OsMmap { mapped_len, .. } => {
                Self::os_munmap_free(ptr, mapped_len);
            }
        }
    }
}

impl Drop for NumaSlabAllocator {
    fn drop(&mut self) {
        for (idx, fl_mutex) in self.free_lists.iter().enumerate() {
            let mut fl = fl_mutex.lock().expect("slab free list poisoned");
            let sz = Self::CLASS_SIZES[idx];
            for addr in fl.drain(..) {
                Self::os_munmap_free(addr as *mut u8, sz);
            }
        }
    }
}
