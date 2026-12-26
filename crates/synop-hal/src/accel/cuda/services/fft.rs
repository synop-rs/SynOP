//! Runtime-loaded `libcufft.so.11` GPU 1D/batched Complex-to-Complex FFT service.

use core::ffi::{c_int, c_void};
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::accel::cuda::driver::{CudaDevice, CudaError, CudaPrimaryContext, CudaStream};
use crate::core::{
    DeviceBuffer, DeviceHandle, ExecutionStream, HalError, HalResult, HardwareDevice,
};
use crate::pal::{
    DriverProbeResult, DriverProbeSpec, DynamicLib, ForkEpochStamp, LibrarySearchPolicy,
};

// ============================================================================
// CufftApiVTable & CudaFftService (Runtime-loaded libcufft.so.11)
// ============================================================================

const CUFFT_SUCCESS: c_int = 0;
const CUFFT_R2C: c_int = 0x2a;
const CUFFT_C2R: c_int = 0x2c;
const CUFFT_C2C: c_int = 0x29;
const CUFFT_FORWARD: c_int = -1;
const CUFFT_INVERSE: c_int = 1;

type CufftPlan1dFn = unsafe extern "C" fn(*mut c_int, c_int, c_int, c_int) -> c_int;
type CufftDestroyFn = unsafe extern "C" fn(c_int) -> c_int;
type CufftSetStreamFn = unsafe extern "C" fn(c_int, usize) -> c_int;
type CufftExecC2CFn = unsafe extern "C" fn(c_int, *mut c_void, *mut c_void, c_int) -> c_int;
type CufftExecR2CFn = unsafe extern "C" fn(c_int, *mut c_void, *mut c_void) -> c_int;
type CufftExecC2RFn = unsafe extern "C" fn(c_int, *mut c_void, *mut c_void) -> c_int;
type CufftGetVersionFn = unsafe extern "C" fn(*mut c_int) -> c_int;

pub struct CufftApiVTable {
    pub cufft_version: c_int,
    plan_1d: CufftPlan1dFn,
    destroy: CufftDestroyFn,
    set_stream: CufftSetStreamFn,
    exec_c2c: CufftExecC2CFn,
    exec_r2c: Option<CufftExecR2CFn>,
    exec_c2r: Option<CufftExecC2RFn>,
    _lib: Arc<DynamicLib>,
}

// SAFETY: cuFFT library symbols are immutable process-global pointers.
unsafe impl Send for CufftApiVTable {}
unsafe impl Sync for CufftApiVTable {}

impl CufftApiVTable {
    pub const PROBE_SPEC: DriverProbeSpec = DriverProbeSpec {
        driver_name: "cufft",
        linux_candidates: &[
            "libcufft.so.12",
            "/usr/local/cuda/lib64/libcufft.so.12",
            "libcufft.so.11",
            "/usr/local/cuda/lib64/libcufft.so.11",
            "/usr/local/cuda-12.4/targets/x86_64-linux/lib/libcufft.so.11",
            "libcufft.so",
        ],
        windows_candidates: &["cufft64_12.dll", "cufft64_11.dll"],
        macos_candidates: &[],
        required_symbols: &[
            c"cufftPlan1d",
            c"cufftDestroy",
            c"cufftSetStream",
            c"cufftExecC2C",
        ],
        abi_probe_fn: None,
        min_abi_version: 1,
        policy: LibrarySearchPolicy::SystemAndBundled,
    };

    pub fn probe_and_load() -> Result<Option<Arc<Self>>, CudaError> {
        static CACHED: std::sync::OnceLock<Option<Arc<CufftApiVTable>>> =
            std::sync::OnceLock::new();
        if let Some(cached) = CACHED.get() {
            return Ok(cached.clone());
        }
        let loaded = Self::probe_and_load_uncached()?;
        let _ = CACHED.set(loaded.clone());
        Ok(loaded)
    }

    fn probe_and_load_uncached() -> Result<Option<Arc<Self>>, CudaError> {
        let lib = match Self::PROBE_SPEC.probe() {
            DriverProbeResult::Found { lib, .. } => lib,
            _ => return Ok(None),
        };
        let r = lib.resolver();
        unsafe {
            let get_ver: Option<CufftGetVersionFn> = r.resolve_optional_fn(c"cufftGetVersion");
            let mut ver: c_int = 0;
            if let Some(f) = get_ver {
                let _ = f(&mut ver);
            }
            Ok(Some(Arc::new(Self {
                cufft_version: ver,
                plan_1d: r.resolve_fn(c"cufftPlan1d").map_err(CudaError::DriverNotFound)?,
                destroy: r.resolve_fn(c"cufftDestroy").map_err(CudaError::DriverNotFound)?,
                set_stream: r.resolve_fn(c"cufftSetStream").map_err(CudaError::DriverNotFound)?,
                exec_c2c: r.resolve_fn(c"cufftExecC2C").map_err(CudaError::DriverNotFound)?,
                exec_r2c: r.resolve_optional_fn(c"cufftExecR2C"),
                exec_c2r: r.resolve_optional_fn(c"cufftExecC2R"),
                _lib: lib,
            })))
        }
    }

    pub fn check_result(&self, rc: c_int, op: &'static str) -> Result<(), CudaError> {
        if rc == CUFFT_SUCCESS {
            Ok(())
        } else {
            Err(CudaError::ApiError {
                op,
                code: rc,
                name: format!("CUFFT_RESULT_{rc}").into_boxed_str(),
            })
        }
    }
}

type CufftPlanKey = (usize, usize, c_int);
type CufftPlanCache = VecDeque<(CufftPlanKey, c_int)>;

/// GPU 1D/Batched Complex-to-Complex FFT service backed by runtime-loaded `libcufft.so.11`,
/// with a bounded LRU plan cache matching PyTorch's `CuFFTPlanCache`.
pub struct CudaFftService {
    device: DeviceHandle,
    fork_epoch: ForkEpochStamp,
    primary_ctx: Arc<CudaPrimaryContext>,
    cufft_vtable: Arc<CufftApiVTable>,
    /// Bounded LRU cache of `((nx, batch, cufft_type), cufftHandle)` plans.
    plan_cache: Mutex<CufftPlanCache>,
    cache_hits: AtomicU64,
}

impl CudaFftService {
    const MAX_CACHED_PLANS: usize = 32;

    pub fn new(dev: &CudaDevice) -> HalResult<Option<Arc<Self>>> {
        let Some(cufft_vtable) =
            CufftApiVTable::probe_and_load().map_err(|e| e.into_hal(dev.handle()))?
        else {
            return Ok(None);
        };
        Ok(Some(Arc::new(Self {
            device: dev.handle(),
            fork_epoch: dev.fork_epoch(),
            primary_ctx: dev.primary_ctx(),
            cufft_vtable,
            plan_cache: Mutex::new(VecDeque::with_capacity(Self::MAX_CACHED_PLANS)),
            cache_hits: AtomicU64::new(0),
        })))
    }

    pub fn version(&self) -> i32 {
        self.cufft_vtable.cufft_version
    }

    pub fn plan_cache_hits(&self) -> u64 {
        self.cache_hits.load(Ordering::Relaxed)
    }

    /// Executes batched 1D Complex64 (`[f32; 2]`) FFT on GPU (`inverse == false` -> forward, `true` -> inverse).
    pub fn exec_c2c_1d(
        &self,
        stream: &dyn ExecutionStream,
        nx: usize,
        batch: usize,
        inverse: bool,
        input: &dyn DeviceBuffer,
        output: &dyn DeviceBuffer,
    ) -> HalResult<()> {
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaFftService::exec_c2c_1d",
                reason: "stream is not a CudaStream",
            })?;
        let key = (nx, batch, CUFFT_C2C);
        let mut cache = self.plan_cache.lock().expect("cufft plan_cache poisoned");
        let plan = if let Some(entry) = cache
            .iter()
            .position(|(k, _)| *k == key)
            .and_then(|pos| cache.remove(pos))
        {
            cache.push_front(entry);
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            entry.1
        } else {
            let mut new_plan: c_int = 0;
            // SAFETY: primary context is current.
            unsafe {
                self.cufft_vtable
                    .check_result(
                        (self.cufft_vtable.plan_1d)(
                            &mut new_plan,
                            nx as c_int,
                            CUFFT_C2C,
                            batch as c_int,
                        ),
                        "cufftPlan1d",
                    )
                    .map_err(|e| e.into_hal(self.device))?;
            }
            if cache.len() >= Self::MAX_CACHED_PLANS {
                if let Some((_, evicted)) = cache.pop_back() {
                    // SAFETY: evicted plan is owned exclusively by this cache.
                    let _ = unsafe { (self.cufft_vtable.destroy)(evicted) };
                }
            }
            cache.push_front((key, new_plan));
            new_plan
        };

        // Keep lock held across `cufftSetStream` + `cufftExecC2C` so concurrent streams cannot race on plan's stream binding.
        // SAFETY: primary context is current and `plan` is valid in cache.
        unsafe {
            self.cufft_vtable
                .check_result(
                    (self.cufft_vtable.set_stream)(plan, cu_stream.raw_stream()),
                    "cufftSetStream",
                )
                .map_err(|e| e.into_hal(self.device))?;
            let dir = if inverse { CUFFT_INVERSE } else { CUFFT_FORWARD };
            self.cufft_vtable
                .check_result(
                    (self.cufft_vtable.exec_c2c)(
                        plan,
                        input.raw_ptr() as *mut c_void,
                        output.raw_ptr() as *mut c_void,
                        dir,
                    ),
                    "cufftExecC2C",
                )
                .map_err(|e| e.into_hal(self.device))
        }
    }

    /// Executes batched 1D Real-to-Complex (`F32 -> C64[nx/2+1]`) FFT directly via `cufftExecR2C` (zero scratch).
    pub fn exec_r2c_1d(
        &self,
        stream: &dyn ExecutionStream,
        nx: usize,
        batch: usize,
        input: &dyn DeviceBuffer,
        output: &dyn DeviceBuffer,
    ) -> HalResult<()> {
        let Some(exec_r2c) = self.cufft_vtable.exec_r2c else {
            return Err(HalError::InvalidArgument {
                op: "CudaFftService::exec_r2c_1d",
                reason: "cufftExecR2C symbol unavailable in libcufft",
            });
        };
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaFftService::exec_r2c_1d",
                reason: "stream is not a CudaStream",
            })?;
        let key = (nx, batch, CUFFT_R2C);
        let mut cache = self.plan_cache.lock().expect("cufft plan_cache poisoned");
        let plan = if let Some(entry) = cache
            .iter()
            .position(|(k, _)| *k == key)
            .and_then(|pos| cache.remove(pos))
        {
            cache.push_front(entry);
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            entry.1
        } else {
            let mut new_plan: c_int = 0;
            unsafe {
                self.cufft_vtable
                    .check_result(
                        (self.cufft_vtable.plan_1d)(
                            &mut new_plan,
                            nx as c_int,
                            CUFFT_R2C,
                            batch as c_int,
                        ),
                        "cufftPlan1d(R2C)",
                    )
                    .map_err(|e| e.into_hal(self.device))?;
            }
            if cache.len() >= Self::MAX_CACHED_PLANS {
                if let Some((_, evicted)) = cache.pop_back() {
                    let _ = unsafe { (self.cufft_vtable.destroy)(evicted) };
                }
            }
            cache.push_front((key, new_plan));
            new_plan
        };
        unsafe {
            self.cufft_vtable
                .check_result(
                    (self.cufft_vtable.set_stream)(plan, cu_stream.raw_stream()),
                    "cufftSetStream",
                )
                .map_err(|e| e.into_hal(self.device))?;
            self.cufft_vtable
                .check_result(
                    exec_r2c(plan, input.raw_ptr() as *mut c_void, output.raw_ptr() as *mut c_void),
                    "cufftExecR2C",
                )
                .map_err(|e| e.into_hal(self.device))
        }
    }

    /// Executes batched 1D Complex-to-Real (`C64[nx/2+1] -> F32[nx]`, unnormalized) FFT via `cufftExecC2R`.
    pub fn exec_c2r_1d(
        &self,
        stream: &dyn ExecutionStream,
        nx: usize,
        batch: usize,
        input: &dyn DeviceBuffer,
        output: &dyn DeviceBuffer,
    ) -> HalResult<()> {
        let Some(exec_c2r) = self.cufft_vtable.exec_c2r else {
            return Err(HalError::InvalidArgument {
                op: "CudaFftService::exec_c2r_1d",
                reason: "cufftExecC2R symbol unavailable in libcufft",
            });
        };
        self.primary_ctx
            .bind_current()
            .map_err(|e| e.into_hal(self.device))?;
        let cu_stream = stream
            .downcast_ref::<CudaStream>()
            .ok_or(HalError::InvalidArgument {
                op: "CudaFftService::exec_c2r_1d",
                reason: "stream is not a CudaStream",
            })?;
        let key = (nx, batch, CUFFT_C2R);
        let mut cache = self.plan_cache.lock().expect("cufft plan_cache poisoned");
        let plan = if let Some(entry) = cache
            .iter()
            .position(|(k, _)| *k == key)
            .and_then(|pos| cache.remove(pos))
        {
            cache.push_front(entry);
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
            entry.1
        } else {
            let mut new_plan: c_int = 0;
            unsafe {
                self.cufft_vtable
                    .check_result(
                        (self.cufft_vtable.plan_1d)(
                            &mut new_plan,
                            nx as c_int,
                            CUFFT_C2R,
                            batch as c_int,
                        ),
                        "cufftPlan1d(C2R)",
                    )
                    .map_err(|e| e.into_hal(self.device))?;
            }
            if cache.len() >= Self::MAX_CACHED_PLANS {
                if let Some((_, evicted)) = cache.pop_back() {
                    let _ = unsafe { (self.cufft_vtable.destroy)(evicted) };
                }
            }
            cache.push_front((key, new_plan));
            new_plan
        };
        unsafe {
            self.cufft_vtable
                .check_result(
                    (self.cufft_vtable.set_stream)(plan, cu_stream.raw_stream()),
                    "cufftSetStream",
                )
                .map_err(|e| e.into_hal(self.device))?;
            self.cufft_vtable
                .check_result(
                    exec_c2r(plan, input.raw_ptr() as *mut c_void, output.raw_ptr() as *mut c_void),
                    "cufftExecC2R",
                )
                .map_err(|e| e.into_hal(self.device))
        }
    }
}

impl Drop for CudaFftService {
    fn drop(&mut self) {
        if self.fork_epoch.verify_current().is_err() {
            return;
        }
        if self.primary_ctx.bind_current().is_ok() {
            if let Ok(mut cache) = self.plan_cache.lock() {
                for (_, plan) in cache.drain(..) {
                    // SAFETY: destroying owned cached cuFFT plan.
                    let _ = unsafe { (self.cufft_vtable.destroy)(plan) };
                }
            }
        }
    }
}
