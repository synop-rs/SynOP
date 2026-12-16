//! L0 W^X Executable JIT Memory & [`CpuCompiledKernel`] (`FMT_CPU_JIT_WX` / `FMT_CPU_STATIC_FN`).
//!
//! Enforces strict Write-XOR-Execute (W^X):
//! 1. Allocates anonymous page-aligned host pages as `PROT_READ | PROT_WRITE` (never RWX).
//! 2. Copies emitted native machine code into the RW buffer.
//! 3. Transitions page protection to `PROT_READ | PROT_EXEC` via `mprotect` (Linux/Unix)
//!    so the sealed buffer is immutable and safely `Send + Sync`.
//! 4. Releases pages deterministically via `munmap` on `Drop`.

use core::any::Any;
use core::ffi::c_void;

use crate::core::{CompiledKernel, DeviceHandle, HalError, HalResult};

/// Unified C-ABI entry point signature for `KernelSpec::FMT_CPU_JIT_WX` compiled CPU kernels.
///
/// Under System V AMD64 ABI (`x86_64` Linux/macOS):
/// - `rdi` = `bufs`: pointer to contiguous array of buffer base pointers (`*mut u8`)
/// - `rsi` = `scalars`: pointer to contiguous array of `u64` scalar arguments
/// - `rdx` = `begin`: inclusive start work item index (element or row)
/// - `rcx` = `end`: exclusive end work item index (element or row)
pub type CpuJitEntryFn = unsafe extern "C" fn(
    bufs: *const *mut u8,
    scalars: *const u64,
    begin: usize,
    end: usize,
);

#[cfg(target_os = "linux")]
mod os_wx {
    use core::ffi::c_void;

    pub const PROT_READ: i32 = 0x1;
    pub const PROT_WRITE: i32 = 0x2;
    pub const PROT_EXEC: i32 = 0x4;
    pub const MAP_PRIVATE: i32 = 0x02;
    pub const MAP_ANONYMOUS: i32 = 0x20;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
    pub const PAGE_SIZE: usize = 4096;

    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: isize,
        ) -> *mut c_void;
        pub fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        pub fn munmap(addr: *mut c_void, length: usize) -> i32;
    }
}

/// RAII W^X executable machine-code page buffer.
///
/// Once constructed via [`WxCodeBuffer::from_machine_code`], the underlying OS pages are
/// sealed `PROT_READ | PROT_EXEC` (immutable) until [`Drop`], making the buffer `Send + Sync`.
pub struct WxCodeBuffer {
    ptr: *mut u8,
    mapped_len: usize,
    code_len: usize,
    sealed_exec: bool,
}

// SAFETY: After construction, the pages are sealed read+execute (immutable) and exclusively
// owned by `WxCodeBuffer` until `Drop` unmaps them.
unsafe impl Send for WxCodeBuffer {}
unsafe impl Sync for WxCodeBuffer {}

impl WxCodeBuffer {
    /// Allocates page-aligned RW memory, copies `code`, and seals it as RX (strict W^X).
    pub fn from_machine_code(device: DeviceHandle, code: &[u8]) -> HalResult<Self> {
        if code.is_empty() {
            return Err(HalError::InvalidArgument {
                op: "WxCodeBuffer::from_machine_code",
                reason: "machine code slice must be non-empty",
            });
        }
        #[cfg(target_os = "linux")]
        {
            let page = os_wx::PAGE_SIZE;
            let mapped_len = code
                .len()
                .checked_add(page - 1)
                .map(|n| (n / page) * page)
                .ok_or(HalError::OutOfMemory {
                    device,
                    requested_bytes: code.len(),
                    available_bytes: None,
                })?;

            // Step 1: Allocate RW-only pages (never RWX).
            // SAFETY: anonymous private mapping with valid non-zero page-aligned size.
            let raw = unsafe {
                os_wx::mmap(
                    core::ptr::null_mut(),
                    mapped_len,
                    os_wx::PROT_READ | os_wx::PROT_WRITE,
                    os_wx::MAP_PRIVATE | os_wx::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw == os_wx::MAP_FAILED || raw.is_null() {
                return Err(HalError::OutOfMemory {
                    device,
                    requested_bytes: mapped_len,
                    available_bytes: None,
                });
            }

            // Step 2: Copy emitted machine code into RW mapping.
            // SAFETY: `raw` is a fresh writable mapping of `mapped_len >= code.len()` bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(code.as_ptr(), raw as *mut u8, code.len());
            }

            // Step 3: Transition RW -> RX (strict W^X enforcement).
            // SAFETY: `raw` and `mapped_len` are exact page-aligned `mmap` bounds.
            let rc = unsafe { os_wx::mprotect(raw, mapped_len, os_wx::PROT_READ | os_wx::PROT_EXEC) };
            if rc != 0 {
                // Roll back mapping on `mprotect` failure (e.g., SELinux/execmem denial).
                unsafe {
                    os_wx::munmap(raw, mapped_len);
                }
                return Err(HalError::UnsupportedCapability {
                    device,
                    capability: "cpu_jit_wx_mprotect",
                });
            }

            Ok(Self {
                ptr: raw as *mut u8,
                mapped_len,
                code_len: code.len(),
                sealed_exec: true,
            })
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = code;
            Err(HalError::UnsupportedCapability {
                device,
                capability: "cpu_jit_wx_os",
            })
        }
    }

    #[inline]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    #[inline]
    pub const fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    #[inline]
    pub const fn code_len(&self) -> usize {
        self.code_len
    }

    #[inline]
    pub const fn is_sealed_exec(&self) -> bool {
        self.sealed_exec
    }

    /// Returns the sealed machine code as a read-only byte slice for inspection/hashing.
    #[inline]
    pub fn code_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is readable (`PROT_READ | PROT_EXEC`) for `self.code_len` bytes.
        unsafe { core::slice::from_raw_parts(self.ptr, self.code_len) }
    }

    /// Reinterprets the sealed W^X entry address as a C-ABI [`CpuJitEntryFn`].
    #[inline]
    pub fn as_entry_fn(&self) -> CpuJitEntryFn {
        // SAFETY: `self.ptr` points to sealed executable machine code following `CpuJitEntryFn`.
        unsafe { core::mem::transmute::<*mut u8, CpuJitEntryFn>(self.ptr) }
    }
}

impl Drop for WxCodeBuffer {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.ptr.is_null() && self.mapped_len > 0 {
            // SAFETY: `self.ptr` and `self.mapped_len` came directly from `mmap`.
            unsafe {
                os_wx::munmap(self.ptr as *mut c_void, self.mapped_len);
            }
            self.ptr = core::ptr::null_mut();
            self.mapped_len = 0;
            self.sealed_exec = false;
        }
    }
}

/// Backing executable representation of a [`CpuCompiledKernel`].
enum CpuKernelBacking {
    /// Dynamically emitted W^X native machine code (`KernelSpec::FMT_CPU_JIT_WX`).
    JitWx(WxCodeBuffer),
    /// Static Rust/C function pointer (`KernelSpec::FMT_CPU_STATIC_FN`).
    StaticFn(CpuJitEntryFn),
}

/// Compiled L0 CPU kernel handle returned by [`crate::CpuDevice::compile_kernel`].
pub struct CpuCompiledKernel {
    name: String,
    backing: CpuKernelBacking,
    max_args: u8,
    compile_flags: u32,
}

impl CpuCompiledKernel {
    /// Compiles raw native machine code into an OS W^X executable page buffer.
    pub fn from_wx_code(
        device: DeviceHandle,
        name: impl Into<String>,
        code: &[u8],
        max_args: u8,
        compile_flags: u32,
    ) -> HalResult<Self> {
        let wx = WxCodeBuffer::from_machine_code(device, code)?;
        Ok(Self {
            name: name.into(),
            backing: CpuKernelBacking::JitWx(wx),
            max_args,
            compile_flags,
        })
    }

    /// Wraps a static `CpuJitEntryFn` function pointer (`KernelSpec::FMT_CPU_STATIC_FN`).
    pub fn from_static_fn(
        name: impl Into<String>,
        entry: CpuJitEntryFn,
        max_args: u8,
        compile_flags: u32,
    ) -> Self {
        Self {
            name: name.into(),
            backing: CpuKernelBacking::StaticFn(entry),
            max_args,
            compile_flags,
        }
    }

    #[inline]
    pub fn entry_fn(&self) -> CpuJitEntryFn {
        match &self.backing {
            CpuKernelBacking::JitWx(wx) => wx.as_entry_fn(),
            CpuKernelBacking::StaticFn(f) => *f,
        }
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        match &self.backing {
            CpuKernelBacking::JitWx(wx) => wx.code_len(),
            CpuKernelBacking::StaticFn(_) => core::mem::size_of::<usize>(),
        }
    }

    #[inline]
    pub fn mapped_len(&self) -> usize {
        match &self.backing {
            CpuKernelBacking::JitWx(wx) => wx.mapped_len(),
            CpuKernelBacking::StaticFn(_) => 0,
        }
    }

    #[inline]
    pub fn is_wx_jit(&self) -> bool {
        matches!(self.backing, CpuKernelBacking::JitWx(_))
    }

    #[inline]
    pub fn max_args(&self) -> u8 {
        self.max_args
    }

    #[inline]
    pub fn compile_flags(&self) -> u32 {
        self.compile_flags
    }

    /// Directly invokes the compiled kernel on range `[begin, end)`.
    ///
    /// # Safety
    /// Caller guarantees `bufs` and `scalars` satisfy the memory bounds expected by the
    /// compiled machine code for `[begin, end)`.
    #[inline]
    pub unsafe fn invoke_range(
        &self,
        bufs: &[*mut u8],
        scalars: &[u64],
        begin: usize,
        end: usize,
    ) {
        if begin >= end {
            return;
        }
        let f = self.entry_fn();
        // SAFETY: `self.entry_fn()` points to live RX machine code and caller upholds buffer/scalar bounds for `[begin, end)`.
        unsafe { f(bufs.as_ptr(), scalars.as_ptr(), begin, end) };
    }
}

impl CompiledKernel for CpuCompiledKernel {
    fn name(&self) -> &str {
        &self.name
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
