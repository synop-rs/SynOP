//! Runtime-loaded NVIDIA `libcusolver.so.11` dynamic loader (zero compile-time `-lcusolver` link).
//! Strict RFC 1857 drop order: `_lib: Arc<DynamicLib>` is the LAST field of [`CusolverDnVTable`].
//!
//! GPU-native LAPACK operations (zero host roundtrip on matrices):
//! - `cholesky_f32_gpu` (`cusolverDnSpotrf` + GPU `tril_triu`)
//! - `eigh_f32_gpu` (`cusolverDnSsyevd` + GPU `transpose`)
//! - `solve_f32_gpu` (`cusolverDnSgetrf` + `cusolverDnSgetrs` — LU factorization & solve on GPU!)
//! - `qr_f32_gpu` (`cusolverDnSgeqrf` + `cusolverDnSorgqr` — Householder QR on GPU!)
//! - `svd_f32_gpu` (`cusolverDnSgesvd` — full & reduced SVD on GPU!)

use core::ffi::{c_char, c_int, c_void, CStr};
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use synop_compute::{tril_triu, ComputeContext, ComputeError, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::pal::{DynamicLib, LibrarySearchPolicy};
use synop_hal::{
    CopyEndpoint, CudaStream, DeviceBuffer, ExecutionContext, KernelArgs, KernelSpec, LaunchGrid,
};

use crate::meta::{Tensor, TensorError, TensorResult};

pub type CusolverDnHandle = *mut c_void;
pub type CudaStreamRaw = *mut c_void;

// cublasFillMode_t
pub const CUBLAS_FILL_MODE_LOWER: c_int = 0;
pub const CUBLAS_FILL_MODE_UPPER: c_int = 1;

// cublasOperation_t
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;

// cusolverEigMode_t
pub const CUSOLVER_EIG_MODE_NOVECTOR: c_int = 0;
pub const CUSOLVER_EIG_MODE_VECTOR: c_int = 1;

type FnCreate = unsafe extern "C" fn(*mut CusolverDnHandle) -> c_int;
type FnDestroy = unsafe extern "C" fn(CusolverDnHandle) -> c_int;
type FnSetStream = unsafe extern "C" fn(CusolverDnHandle, CudaStreamRaw) -> c_int;

type FnSpotrfBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f32, c_int, *mut c_int) -> c_int;
type FnSpotrf = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f32, c_int, *mut f32, c_int, *mut c_int) -> c_int;

type FnSsyevdBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *const f32, c_int, *const f32, *mut c_int) -> c_int;
type FnSsyevd = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *mut f32, c_int, *mut f32, *mut f32, c_int, *mut c_int) -> c_int;

type FnSgetrfBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f32, c_int, *mut c_int) -> c_int;
type FnSgetrf = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f32, c_int, *mut f32, *mut c_int, *mut c_int) -> c_int;
type FnSgetrs = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *const f32, c_int, *const c_int, *mut f32, c_int, *mut c_int) -> c_int;

type FnSgeqrfBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f32, c_int, *mut c_int) -> c_int;
type FnSgeqrf = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f32, c_int, *mut f32, *mut f32, c_int, *mut c_int) -> c_int;
type FnSorgqrBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *const f32, c_int, *const f32, *mut c_int) -> c_int;
type FnSorgqr = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *mut f32, c_int, *const f32, *mut f32, c_int, *mut c_int) -> c_int;

type FnSgesvdBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut c_int) -> c_int;
type FnSgesvd = unsafe extern "C" fn(
    CusolverDnHandle,
    c_char,
    c_char,
    c_int,
    c_int,
    *mut f32,
    c_int,
    *mut f32,
    *mut f32,
    c_int,
    *mut f32,
    c_int,
    *mut f32,
    c_int,
    *mut f32,
    *mut c_int,
) -> c_int;

// FP64 cuSOLVER (`cusolverDnD*`) signatures
type FnDpotrfBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f64, c_int, *mut c_int) -> c_int;
type FnDpotrf = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f64, c_int, *mut f64, c_int, *mut c_int) -> c_int;
type FnDsyevdBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *const f64, c_int, *const f64, *mut c_int) -> c_int;
type FnDsyevd = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *mut f64, c_int, *mut f64, *mut f64, c_int, *mut c_int) -> c_int;
type FnDgetrfBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f64, c_int, *mut c_int) -> c_int;
type FnDgetrf = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f64, c_int, *mut f64, *mut c_int, *mut c_int) -> c_int;
type FnDgetrs = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *const f64, c_int, *const c_int, *mut f64, c_int, *mut c_int) -> c_int;
type FnDgeqrfBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f64, c_int, *mut c_int) -> c_int;
type FnDgeqrf = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f64, c_int, *mut f64, *mut f64, c_int, *mut c_int) -> c_int;
type FnDorgqrBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *const f64, c_int, *const f64, *mut c_int) -> c_int;
type FnDorgqr = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, c_int, *mut f64, c_int, *const f64, *mut f64, c_int, *mut c_int) -> c_int;
type FnDgesvdBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut c_int) -> c_int;
type FnDgesvd = unsafe extern "C" fn(
    CusolverDnHandle,
    c_char,
    c_char,
    c_int,
    c_int,
    *mut f64,
    c_int,
    *mut f64,
    *mut f64,
    c_int,
    *mut f64,
    c_int,
    *mut f64,
    c_int,
    *mut f64,
    *mut c_int,
) -> c_int;

static CUSOLVER_SVD_CALLS: AtomicU64 = AtomicU64::new(0);
static CUSOLVER_HANDLE_CREATES: AtomicU64 = AtomicU64::new(0);

/// Returns total number of native GPU `cusolverDnSgesvd` / `cusolverDnDgesvd` calls executed in this process.
pub fn cusolver_svd_calls() -> u64 {
    CUSOLVER_SVD_CALLS.load(Ordering::Relaxed)
}

/// Returns total number of `cusolverDnCreate` handle creations (proves `ComputeContext` ServiceMap reuse!).
pub fn cusolver_handle_creates() -> u64 {
    CUSOLVER_HANDLE_CREATES.load(Ordering::Relaxed)
}

pub struct CusolverDnVTable {
    pub create: FnCreate,
    pub destroy: FnDestroy,
    pub set_stream: FnSetStream,
    pub spotrf_buf_size: FnSpotrfBufSize,
    pub spotrf: FnSpotrf,
    pub ssyevd_buf_size: FnSsyevdBufSize,
    pub ssyevd: FnSsyevd,
    pub sgetrf_buf_size: FnSgetrfBufSize,
    pub sgetrf: FnSgetrf,
    pub sgetrs: FnSgetrs,
    pub sgeqrf_buf_size: FnSgeqrfBufSize,
    pub sgeqrf: FnSgeqrf,
    pub sorgqr_buf_size: FnSorgqrBufSize,
    pub sorgqr: FnSorgqr,
    pub sgesvd_buf_size: FnSgesvdBufSize,
    pub sgesvd: FnSgesvd,
    pub dpotrf_buf_size: Option<FnDpotrfBufSize>,
    pub dpotrf: Option<FnDpotrf>,
    pub dsyevd_buf_size: Option<FnDsyevdBufSize>,
    pub dsyevd: Option<FnDsyevd>,
    pub dgetrf_buf_size: Option<FnDgetrfBufSize>,
    pub dgetrf: Option<FnDgetrf>,
    pub dgetrs: Option<FnDgetrs>,
    pub dgeqrf_buf_size: Option<FnDgeqrfBufSize>,
    pub dgeqrf: Option<FnDgeqrf>,
    pub dorgqr_buf_size: Option<FnDorgqrBufSize>,
    pub dorgqr: Option<FnDorgqr>,
    pub dgesvd_buf_size: Option<FnDgesvdBufSize>,
    pub dgesvd: Option<FnDgesvd>,
    // STRICTLY LAST FIELD (RFC 1857 drop order)
    _lib: Arc<DynamicLib>,
}

// SAFETY: `CusolverDnVTable` stores immutable C-ABI function pointers backed by `_lib` for its entire lifetime.
unsafe impl Send for CusolverDnVTable {}
// SAFETY: `CusolverDnVTable` is immutable after initialization and safe to share across threads.
unsafe impl Sync for CusolverDnVTable {}

static CACHED_CUSOLVER: OnceLock<Option<Arc<CusolverDnVTable>>> = OnceLock::new();

unsafe fn load_sym<F: Copy>(lib: &DynamicLib, name: &'static CStr) -> Result<F, String> {
    let raw = lib
        .get_symbol(name)
        .map_err(|e| format!("missing cuSOLVER symbol {}: {e:?}", name.to_string_lossy()))?;
    // SAFETY: Caller guarantees `F` matches the C-ABI signature of cuSOLVER symbol `name` in `lib`.
    Ok(unsafe { raw.transmute_fn::<F>() })
}

impl CusolverDnVTable {
    pub fn probe_and_load() -> Option<Arc<Self>> {
        CACHED_CUSOLVER
            .get_or_init(|| {
                let candidates = [
                    ("libcusolver.so.12", LibrarySearchPolicy::SystemOnly),
                    (
                        "/usr/local/cuda/lib64/libcusolver.so.12",
                        LibrarySearchPolicy::ExplicitAbsPathOnly,
                    ),
                    (
                        "/usr/local/cuda/targets/x86_64-linux/lib/libcusolver.so.12",
                        LibrarySearchPolicy::ExplicitAbsPathOnly,
                    ),
                    ("libcusolver.so.11", LibrarySearchPolicy::SystemOnly),
                    (
                        "/usr/local/cuda/targets/x86_64-linux/lib/libcusolver.so.11",
                        LibrarySearchPolicy::ExplicitAbsPathOnly,
                    ),
                    ("libcusolver.so", LibrarySearchPolicy::SystemOnly),
                ];
                let mut lib = None;
                for (c, pol) in candidates {
                    if let Ok(l) = DynamicLib::open_arc(c, pol) {
                        lib = Some(l);
                        break;
                    }
                }
                let lib = lib?;
                // SAFETY: `lib` is a valid loaded `libcusolver` shared library kept alive inside `_lib`,
                // and every symbol name matches its declared cuSOLVER C-ABI function pointer typedef.
                unsafe {
                    Some(Arc::new(Self {
                        create: load_sym(&lib, c"cusolverDnCreate").ok()?,
                        destroy: load_sym(&lib, c"cusolverDnDestroy").ok()?,
                        set_stream: load_sym(&lib, c"cusolverDnSetStream").ok()?,
                        spotrf_buf_size: load_sym(&lib, c"cusolverDnSpotrf_bufferSize").ok()?,
                        spotrf: load_sym(&lib, c"cusolverDnSpotrf").ok()?,
                        ssyevd_buf_size: load_sym(&lib, c"cusolverDnSsyevd_bufferSize").ok()?,
                        ssyevd: load_sym(&lib, c"cusolverDnSsyevd").ok()?,
                        sgetrf_buf_size: load_sym(&lib, c"cusolverDnSgetrf_bufferSize").ok()?,
                        sgetrf: load_sym(&lib, c"cusolverDnSgetrf").ok()?,
                        sgetrs: load_sym(&lib, c"cusolverDnSgetrs").ok()?,
                        sgeqrf_buf_size: load_sym(&lib, c"cusolverDnSgeqrf_bufferSize").ok()?,
                        sgeqrf: load_sym(&lib, c"cusolverDnSgeqrf").ok()?,
                        sorgqr_buf_size: load_sym(&lib, c"cusolverDnSorgqr_bufferSize").ok()?,
                        sorgqr: load_sym(&lib, c"cusolverDnSorgqr").ok()?,
                        sgesvd_buf_size: load_sym(&lib, c"cusolverDnSgesvd_bufferSize").ok()?,
                        sgesvd: load_sym(&lib, c"cusolverDnSgesvd").ok()?,
                        dpotrf_buf_size: load_sym(&lib, c"cusolverDnDpotrf_bufferSize").ok(),
                        dpotrf: load_sym(&lib, c"cusolverDnDpotrf").ok(),
                        dsyevd_buf_size: load_sym(&lib, c"cusolverDnDsyevd_bufferSize").ok(),
                        dsyevd: load_sym(&lib, c"cusolverDnDsyevd").ok(),
                        dgetrf_buf_size: load_sym(&lib, c"cusolverDnDgetrf_bufferSize").ok(),
                        dgetrf: load_sym(&lib, c"cusolverDnDgetrf").ok(),
                        dgetrs: load_sym(&lib, c"cusolverDnDgetrs").ok(),
                        dgeqrf_buf_size: load_sym(&lib, c"cusolverDnDgeqrf_bufferSize").ok(),
                        dgeqrf: load_sym(&lib, c"cusolverDnDgeqrf").ok(),
                        dorgqr_buf_size: load_sym(&lib, c"cusolverDnDorgqr_bufferSize").ok(),
                        dorgqr: load_sym(&lib, c"cusolverDnDorgqr").ok(),
                        dgesvd_buf_size: load_sym(&lib, c"cusolverDnDgesvd_bufferSize").ok(),
                        dgesvd: load_sym(&lib, c"cusolverDnDgesvd").ok(),
                        _lib: lib,
                    }))
                }
            })
            .clone()
    }
}

/// Device-to-device zero-host-roundtrip clone of a `DenseTensor` on `ctx`.
fn clone_device_tensor(ctx: &ComputeContext, src: &DenseTensor) -> TensorResult<DenseTensor> {
    let shape: Vec<i64> = src.dims()[..src.rank()].iter().map(|&d| d as i64).collect();
    let dst = DenseTensor::allocate(ctx, &shape, src.dtype())?;
    if src.byte_len() > 0 {
        ctx.device()
            .copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::device_buf(src.buffer(), 0),
                CopyEndpoint::device_buf(dst.buffer(), 0),
                src.byte_len(),
            )
            .map_err(|e| TensorError::Compute(format!("D2D clone failed: {e:?}")))?;
    }
    Ok(dst)
}

/// Owned RAII `cusolverDnHandle_t` bound to a CUDA context (destroys handle strictly before `_vt`).
pub struct CudaSolverHandle {
    raw: CusolverDnHandle,
    vt: Arc<CusolverDnVTable>,
}

// SAFETY: `CudaSolverHandle` owns a valid `cusolverDnHandle_t` and binds the CUDA context before FFI calls.
unsafe impl Send for CudaSolverHandle {}
// SAFETY: Methods bind the CUDA context and synchronize via the associated stream; `_vt` outlives `raw`.
unsafe impl Sync for CudaSolverHandle {}

impl CudaSolverHandle {
    /// Returns the per-`ComputeContext` cached [`CudaSolverHandle`] via Layer 1's open `ServiceMap`,
    /// eliminating per-call `cusolverDnCreate`/`cusolverDnDestroy` overhead!
    pub fn cached(ctx: &ComputeContext) -> Option<Arc<Self>> {
        ctx.get_or_init_service::<Self, _>(|c| {
            Self::new(c)
                .map(Arc::new)
                .ok_or(ComputeError::InvalidArgument("cuSOLVER unavailable on this context"))
        })
        .ok()
    }

    pub fn new(ctx: &ComputeContext) -> Option<Self> {
        let cdev = ctx.cuda_device()?;
        cdev.bind_current_ctx().ok()?;
        let vt = CusolverDnVTable::probe_and_load()?;
        let mut raw: CusolverDnHandle = core::ptr::null_mut();
        // SAFETY: CUDA context is bound on this thread and `&mut raw` is a valid out-pointer for `cusolverDnCreate`.
        let rc = unsafe { (vt.create)(&mut raw) };
        if rc != 0 || raw.is_null() {
            return None;
        }
        if let Some(cs) = ctx.stream().as_any().downcast_ref::<CudaStream>() {
            // SAFETY: `raw` is a newly created valid `cusolverDnHandle_t` and `cs.raw_stream()` is a live CUstream.
            let _ = unsafe { (vt.set_stream)(raw, cs.raw_stream() as CudaStreamRaw) };
        }
        CUSOLVER_HANDLE_CREATES.fetch_add(1, Ordering::Relaxed);
        Some(Self { raw, vt })
    }

    fn read_dev_info(ctx: &ComputeContext, dev_info: &DenseTensor) -> TensorResult<i32> {
        let info_bytes = dev_info.to_raw_bytes(ctx)?;
        let arr: [u8; 4] = info_bytes
            .get(0..4)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| {
                TensorError::Compute("cuSOLVER dev_info buffer shorter than 4 bytes".into())
            })?;
        Ok(i32::from_le_bytes(arr))
    }

    /// 100% GPU-resident `cusolverDnSpotrf` Cholesky + GPU `tril_triu` masking (0 host matrix copy!).
    pub fn cholesky_f32_gpu(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<Tensor> {
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("cholesky_f32_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let n = a.shape()[0];
        let a_work = clone_device_tensor(ctx, a.as_dense())?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;
        let mut lwork: c_int = 0;
        // SAFETY: CUDA context is bound, `self.raw` is valid, `a_work` is an `n x n` F32 device buffer, and `&mut lwork` is valid.
        unsafe {
            let rc = (self.vt.spotrf_buf_size)(
                self.raw,
                CUBLAS_FILL_MODE_UPPER,
                n as c_int,
                a_work.buffer().raw_ptr() as *mut f32,
                n as c_int,
                &mut lwork,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSpotrf_bufferSize rc={rc}")));
            }
        }
        let work = DenseTensor::allocate(ctx, &[(lwork.max(1)) as i64], ScalarDType::F32)?;
        // SAFETY: `self.raw`, `a_work`, `work` (sized to `lwork`), and `dev_info` are valid device allocations on the bound CUDA context.
        unsafe {
            let rc = (self.vt.spotrf)(
                self.raw,
                CUBLAS_FILL_MODE_UPPER,
                n as c_int,
                a_work.buffer().raw_ptr() as *mut f32,
                n as c_int,
                work.buffer().raw_ptr() as *mut f32,
                lwork,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSpotrf rc={rc}")));
            }
        }
        ctx.synchronize()?;
        if Self::read_dev_info(ctx, &dev_info)? > 0 {
            return Err(TensorError::NotPositiveDefinite(
                "cusolverDnSpotrf: matrix is not positive definite",
            ));
        }
        // Column-major upper triangle IS row-major lower triangle -> mask purely on GPU via `tril_triu`!
        let lower = tril_triu(ctx, &a_work, 0, false)?;
        Ok(Tensor::from_dense(lower))
    }

    /// 100% GPU-resident `cusolverDnSsyevd` symmetric eigendecomposition (0 host matrix copy!).
    pub fn eigh_f32_gpu(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<(Tensor, Tensor)> {
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("eigh_f32_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let n = a.shape()[0];
        let a_work = clone_device_tensor(ctx, a.as_dense())?;
        let w_buf = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F32)?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;
        let mut lwork: c_int = 0;
        // SAFETY: CUDA context is bound, `self.raw` is valid, `a_work` (`n x n`) and `w_buf` (`n`) are live F32 device buffers.
        unsafe {
            let rc = (self.vt.ssyevd_buf_size)(
                self.raw,
                CUSOLVER_EIG_MODE_VECTOR,
                CUBLAS_FILL_MODE_UPPER,
                n as c_int,
                a_work.buffer().raw_ptr() as *const f32,
                n as c_int,
                w_buf.buffer().raw_ptr() as *const f32,
                &mut lwork,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSsyevd_bufferSize rc={rc}")));
            }
        }
        let work = DenseTensor::allocate(ctx, &[(lwork.max(1)) as i64], ScalarDType::F32)?;
        // SAFETY: `self.raw`, `a_work`, `w_buf`, `work` (`>= lwork`), and `dev_info` are valid device allocations on the bound CUDA context.
        unsafe {
            let rc = (self.vt.ssyevd)(
                self.raw,
                CUSOLVER_EIG_MODE_VECTOR,
                CUBLAS_FILL_MODE_UPPER,
                n as c_int,
                a_work.buffer().raw_ptr() as *mut f32,
                n as c_int,
                w_buf.buffer().raw_ptr() as *mut f32,
                work.buffer().raw_ptr() as *mut f32,
                lwork,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSsyevd rc={rc}")));
            }
        }
        ctx.synchronize()?;
        let info = Self::read_dev_info(ctx, &dev_info)?;
        if info != 0 {
            return Err(TensorError::Compute(format!("cusolverDnSsyevd failed info={info}")));
        }
        let v_row = Tensor::from_dense(a_work).transpose(ctx, 0, 1)?;
        Ok((Tensor::from_dense(w_buf), v_row))
    }

    /// 100% GPU-resident LU linear solver `A X = B` via `cusolverDnSgetrf` + `cusolverDnSgetrs`!
    /// Row-major `A` is column-major `A^T`, so we factorize `A^T` (zero transpose of `A`!) and
    /// call `cusolverDnSgetrs(CUBLAS_OP_T, ...)` on column-major `B` (`B^T` transposed on GPU)!
    pub fn solve_f32_gpu(&self, ctx: &ComputeContext, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("solve_f32_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let n = a.shape()[0];
        let sb = b.shape();
        let (nrhs, was_1d) = match sb.len() {
            1 => (1usize, true),
            2 => (sb[1], false),
            _ => return Err(TensorError::ShapeMismatch("solve_f32_gpu B must be 1D or 2D".into())),
        };
        if sb[0] != n {
            return Err(TensorError::ShapeMismatch("solve_f32_gpu row mismatch".into()));
        }
        // Row-major `a` in memory IS column-major `A^T`!
        let a_col_at = clone_device_tensor(ctx, a.as_dense())?;
        // Column-major `B` (size `[n, nrhs]`): if nrhs == 1, already contiguous; else GPU transpose `[n, nrhs] -> [nrhs, n]`!
        let b_col = if was_1d || nrhs == 1 {
            clone_device_tensor(ctx, b.as_dense())?
        } else {
            b.transpose(ctx, 0, 1)?.into_dense()
        };
        let ipiv = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::I32)?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;
        let mut lwork: c_int = 0;
        // SAFETY: CUDA context is bound, `self.raw` is valid, and `a_col_at` is an `n x n` F32 device matrix.
        unsafe {
            let rc = (self.vt.sgetrf_buf_size)(
                self.raw,
                n as c_int,
                n as c_int,
                a_col_at.buffer().raw_ptr() as *mut f32,
                n as c_int,
                &mut lwork,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSgetrf_bufferSize rc={rc}")));
            }
        }
        let work = DenseTensor::allocate(ctx, &[(lwork.max(1)) as i64], ScalarDType::F32)?;
        // SAFETY: `self.raw`, `a_col_at`, `work` (`>= lwork`), `ipiv` (`n` i32), and `dev_info` are valid device allocations.
        unsafe {
            let rc = (self.vt.sgetrf)(
                self.raw,
                n as c_int,
                n as c_int,
                a_col_at.buffer().raw_ptr() as *mut f32,
                n as c_int,
                work.buffer().raw_ptr() as *mut f32,
                ipiv.buffer().raw_ptr() as *mut c_int,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSgetrf rc={rc}")));
            }
        }
        ctx.synchronize()?;
        let info = Self::read_dev_info(ctx, &dev_info)?;
        if info > 0 {
            return Err(TensorError::SingularMatrix("cusolverDnSgetrf: singular matrix"));
        }
        // SAFETY: `a_col_at` and `ipiv` contain valid LU factors from `sgetrf`, and `b_col` holds `n x nrhs` F32 elements.
        unsafe {
            // Solve `(A^T)^T X = B` == `A X = B`!
            let rc = (self.vt.sgetrs)(
                self.raw,
                CUBLAS_OP_T,
                n as c_int,
                nrhs as c_int,
                a_col_at.buffer().raw_ptr() as *const f32,
                n as c_int,
                ipiv.buffer().raw_ptr() as *const c_int,
                b_col.buffer().raw_ptr() as *mut f32,
                n as c_int,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSgetrs rc={rc}")));
            }
        }
        ctx.synchronize()?;
        if was_1d {
            Ok(Tensor::from_dense(b_col).reshape(&[n as i64])?)
        } else if nrhs == 1 {
            Ok(Tensor::from_dense(b_col).reshape(&[n as i64, 1])?)
        } else {
            // b_col is stored as `[nrhs, n]` row-major -> GPU transpose back to `[n, nrhs]`!
            Tensor::from_dense(b_col)
                .reshape(&[nrhs as i64, n as i64])?
                .transpose(ctx, 0, 1)
        }
    }

    /// 100% GPU-resident reduced Householder QR (`m >= n`) via `cusolverDnSgeqrf` + `cusolverDnSorgqr`!
    pub fn qr_reduced_f32_gpu(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<(Tensor, Tensor)> {
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("qr_reduced_f32_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let (m, n) = (a.shape()[0], a.shape()[1]);
        if m < n {
            return Err(TensorError::InvalidArgument("qr_reduced_f32_gpu requires m >= n"));
        }
        // Transpose row-major `[m, n]` -> `[n, m]` on GPU so memory layout IS column-major `[m, n]`!
        let a_col = a.transpose(ctx, 0, 1)?.into_dense();
        let tau = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F32)?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;
        let mut lwork_qr: c_int = 0;
        let mut lwork_org: c_int = 0;
        // SAFETY: CUDA context is bound, `self.raw` is valid, and `a_col` (`m x n`) / `tau` (`n`) are live F32 device buffers.
        unsafe {
            let rc1 = (self.vt.sgeqrf_buf_size)(
                self.raw,
                m as c_int,
                n as c_int,
                a_col.buffer().raw_ptr() as *mut f32,
                m as c_int,
                &mut lwork_qr,
            );
            let rc2 = (self.vt.sorgqr_buf_size)(
                self.raw,
                m as c_int,
                n as c_int,
                n as c_int,
                a_col.buffer().raw_ptr() as *const f32,
                m as c_int,
                tau.buffer().raw_ptr() as *const f32,
                &mut lwork_org,
            );
            if rc1 != 0 || rc2 != 0 {
                return Err(TensorError::Compute(format!("cuSOLVER QR bufsize rc=({rc1},{rc2})")));
            }
        }
        let lwork = lwork_qr.max(lwork_org).max(1);
        let work = DenseTensor::allocate(ctx, &[lwork as i64], ScalarDType::F32)?;
        // SAFETY: `self.raw`, `a_col`, `tau`, `work` (`>= lwork`), and `dev_info` are valid device allocations on the bound CUDA context.
        unsafe {
            let rc = (self.vt.sgeqrf)(
                self.raw,
                m as c_int,
                n as c_int,
                a_col.buffer().raw_ptr() as *mut f32,
                m as c_int,
                tau.buffer().raw_ptr() as *mut f32,
                work.buffer().raw_ptr() as *mut f32,
                lwork,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSgeqrf rc={rc}")));
            }
        }
        // Extract R from top `n x n` of column-major `a_col` BEFORE `sorgqr` overwrites `a_col` with Q!
        // `a_col` has shape `[n, m]` row-major -> slice dim 1 `[0..n]` gives `[n, n]` row-major (= R^T), transpose -> R!
        let r_col_t = synop_compute::slice_dim(ctx, &a_col, 1, 0, n)?;
        let r_row_raw = Tensor::from_dense(r_col_t).transpose(ctx, 0, 1)?;
        let r_upper = Tensor::from_dense(tril_triu(ctx, r_row_raw.as_dense(), 0, true)?);

        // Now materialize orthonormal Q in-place in `a_col` via `cusolverDnSorgqr`!
        // SAFETY: `a_col` and `tau` hold valid Householder reflectors from `sgeqrf`, and `work` has `>= lwork_org` F32 elements.
        unsafe {
            let rc = (self.vt.sorgqr)(
                self.raw,
                m as c_int,
                n as c_int,
                n as c_int,
                a_col.buffer().raw_ptr() as *mut f32,
                m as c_int,
                tau.buffer().raw_ptr() as *const f32,
                work.buffer().raw_ptr() as *mut f32,
                lwork,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSorgqr rc={rc}")));
            }
        }
        ctx.synchronize()?;
        let q_row = Tensor::from_dense(a_col).transpose(ctx, 0, 1)?;
        Ok((q_row, r_upper))
    }

    /// 100% GPU-resident SVD (`A = U diag(S) V^T`, `m >= n`, reduced or full) via `cusolverDnSgesvd`!
    /// Zero host roundtrip on input/output matrices: GPU transpose maps row-major <-> column-major.
    pub fn svd_f32_gpu(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        full_matrices: bool,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("svd_f32_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let (m, n) = (a.shape()[0], a.shape()[1]);
        if m < n {
            return Err(TensorError::InvalidArgument(
                "cusolverDnSgesvd requires m >= n (transpose A first when m < n)",
            ));
        }
        // Transpose row-major `[m, n]` -> `[n, m]` on GPU so memory IS column-major `[m, n]`!
        let a_col = a.transpose(ctx, 0, 1)?.into_dense();
        let u_cols = if full_matrices { m } else { n };
        let jobu: c_char = if full_matrices {
            b'A' as c_char
        } else {
            b'S' as c_char
        };
        let jobvt: c_char = if full_matrices {
            b'A' as c_char
        } else {
            b'S' as c_char
        };

        // Column-major `U` (`m x u_cols`, ldu = m) == row-major `[u_cols, m]`
        let u_col = DenseTensor::allocate(ctx, &[u_cols as i64, m as i64], ScalarDType::F32)?;
        // Singular values `S` (`[n]`, descending)
        let s_buf = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F32)?;
        // Column-major `VT` (`n x n`, ldvt = n) == row-major `[n, n]`
        let vt_col = DenseTensor::allocate(ctx, &[n as i64, n as i64], ScalarDType::F32)?;
        let rwork_len = n.saturating_sub(1).max(1) as i64;
        let rwork = DenseTensor::allocate(ctx, &[rwork_len], ScalarDType::F32)?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;

        let mut lwork: c_int = 0;
        // SAFETY: CUDA context is bound, `self.raw` is valid, and `&mut lwork` is a valid out-pointer.
        unsafe {
            let rc = (self.vt.sgesvd_buf_size)(self.raw, m as c_int, n as c_int, &mut lwork);
            if rc != 0 {
                return Err(TensorError::Compute(format!(
                    "cusolverDnSgesvd_bufferSize rc={rc}"
                )));
            }
        }
        let work = DenseTensor::allocate(ctx, &[lwork.max(1) as i64], ScalarDType::F32)?;
        // SAFETY: All matrix, singular-value, workspace (`>= lwork`), `rwork`, and `dev_info` buffers are valid device allocations matching `(m, n, u_cols)`.
        unsafe {
            let rc = (self.vt.sgesvd)(
                self.raw,
                jobu,
                jobvt,
                m as c_int,
                n as c_int,
                a_col.buffer().raw_ptr() as *mut f32,
                m as c_int,
                s_buf.buffer().raw_ptr() as *mut f32,
                u_col.buffer().raw_ptr() as *mut f32,
                m as c_int,
                vt_col.buffer().raw_ptr() as *mut f32,
                n as c_int,
                work.buffer().raw_ptr() as *mut f32,
                lwork,
                rwork.buffer().raw_ptr() as *mut f32,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnSgesvd rc={rc}")));
            }
        }
        ctx.synchronize()?;
        let info = Self::read_dev_info(ctx, &dev_info)?;
        if info != 0 {
            return Err(TensorError::Compute(format!(
                "cusolverDnSgesvd failed info={info}"
            )));
        }
        CUSOLVER_SVD_CALLS.fetch_add(1, Ordering::Relaxed);
        // Transpose column-major outputs back to row-major purely on GPU!
        let u_row = Tensor::from_dense(u_col).transpose(ctx, 0, 1)?;
        let vt_row = Tensor::from_dense(vt_col).transpose(ctx, 0, 1)?;
        Ok((u_row, Tensor::from_dense(s_buf), vt_row))
    }

    // ========================================================================
    // 100% GPU-Resident FP64 cuSOLVER Operations (`cusolverDnD*`, 0 host matrix copy!)
    // ========================================================================

    fn gpu_transpose_2d_f64(ctx: &ComputeContext, src: &DenseTensor) -> TensorResult<DenseTensor> {
        const SRC: &str = r#"
extern "C" __global__ void synop_transpose_2d_f64(
    const double* src,
    double* dst,
    int rows,
    int cols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) {
        dst[c * rows + r] = src[r * cols + c];
    }
}
"#;
        let (rows, cols) = (src.dims()[0], src.dims()[1]);
        let dst = DenseTensor::allocate(ctx, &[cols as i64, rows as i64], ScalarDType::F64)?;
        let kern = ctx.get_or_compile_source(
            "synop_transpose_2d_f64",
            "synop_transpose_2d_f64",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            SRC.as_bytes(),
        )?;
        let grid = LaunchGrid::new_3d(
            [(rows as u32).div_ceil(16), (cols as u32).div_ceil(16), 1],
            [16, 16, 1],
            0,
        );
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
        let scalars = [rows as u64, cols as u64];
        let args = KernelArgs::new(grid, &bufs, &scalars);
        ctx.device()
            .launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &args,
                &ExecutionContext::default(),
            )
            .map_err(|e| TensorError::Compute(format!("gpu_transpose_2d_f64: {e:?}")))?;
        Ok(dst)
    }

    fn gpu_tril_triu_f64(
        ctx: &ComputeContext,
        src: &DenseTensor,
        upper: bool,
    ) -> TensorResult<DenseTensor> {
        const SRC: &str = r#"
extern "C" __global__ void synop_tril_triu_f64(
    const double* src,
    double* dst,
    int rows,
    int cols,
    int is_upper
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) {
        int keep = is_upper ? (c >= r) : (c <= r);
        dst[r * cols + c] = keep ? src[r * cols + c] : 0.0;
    }
}
"#;
        let (rows, cols) = (src.dims()[0], src.dims()[1]);
        let dst = DenseTensor::allocate(ctx, &[rows as i64, cols as i64], ScalarDType::F64)?;
        let kern = ctx.get_or_compile_source(
            "synop_tril_triu_f64",
            "synop_tril_triu_f64",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            SRC.as_bytes(),
        )?;
        let grid = LaunchGrid::new_3d(
            [(rows as u32).div_ceil(16), (cols as u32).div_ceil(16), 1],
            [16, 16, 1],
            0,
        );
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
        let scalars = [rows as u64, cols as u64, if upper { 1u64 } else { 0u64 }];
        let args = KernelArgs::new(grid, &bufs, &scalars);
        ctx.device()
            .launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &args,
                &ExecutionContext::default(),
            )
            .map_err(|e| TensorError::Compute(format!("gpu_tril_triu_f64: {e:?}")))?;
        Ok(dst)
    }

    fn gpu_extract_upper_r_from_col_f64(
        ctx: &ComputeContext,
        a_col: &DenseTensor,
        m: usize,
        n: usize,
    ) -> TensorResult<DenseTensor> {
        const SRC: &str = r#"
extern "C" __global__ void synop_extract_upper_r_col_f64(
    const double* a_col,
    double* r_row,
    int m,
    int n
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < n && c < n) {
        // a_col is column-major [m, n]: element (r, c) is at a_col[c * m + r]
        r_row[r * n + c] = (c >= r) ? a_col[c * m + r] : 0.0;
    }
}
"#;
        let r_row = DenseTensor::allocate(ctx, &[n as i64, n as i64], ScalarDType::F64)?;
        let kern = ctx.get_or_compile_source(
            "synop_extract_upper_r_col_f64",
            "synop_extract_upper_r_col_f64",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            SRC.as_bytes(),
        )?;
        let grid = LaunchGrid::new_3d(
            [(n as u32).div_ceil(16), (n as u32).div_ceil(16), 1],
            [16, 16, 1],
            0,
        );
        let bufs: [&dyn DeviceBuffer; 2] = [a_col.buffer(), r_row.buffer()];
        let scalars = [m as u64, n as u64];
        let args = KernelArgs::new(grid, &bufs, &scalars);
        ctx.device()
            .launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &args,
                &ExecutionContext::default(),
            )
            .map_err(|e| TensorError::Compute(format!("gpu_extract_upper_r_col_f64: {e:?}")))?;
        Ok(r_row)
    }

    pub fn cholesky_f64_gpu(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<Option<Tensor>> {
        let (Some(buf_fn), Some(potrf_fn)) = (self.vt.dpotrf_buf_size, self.vt.dpotrf) else {
            return Ok(None);
        };
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("cholesky_f64_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let n = a.shape()[0];
        let a_work = clone_device_tensor(ctx, a.as_dense())?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;
        let mut lwork: c_int = 0;
        // SAFETY: CUDA context is bound, `self.raw` is valid, and `a_work` is an `n x n` F64 device buffer.
        unsafe {
            let rc = buf_fn(
                self.raw,
                CUBLAS_FILL_MODE_UPPER,
                n as c_int,
                a_work.buffer().raw_ptr() as *mut f64,
                n as c_int,
                &mut lwork,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDpotrf_bufferSize rc={rc}")));
            }
        }
        let work = DenseTensor::allocate(ctx, &[(lwork.max(1)) as i64], ScalarDType::F64)?;
        // SAFETY: `self.raw`, `a_work`, `work` (`>= lwork` F64), and `dev_info` are valid device allocations on the bound CUDA context.
        unsafe {
            let rc = potrf_fn(
                self.raw,
                CUBLAS_FILL_MODE_UPPER,
                n as c_int,
                a_work.buffer().raw_ptr() as *mut f64,
                n as c_int,
                work.buffer().raw_ptr() as *mut f64,
                lwork,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDpotrf rc={rc}")));
            }
        }
        ctx.synchronize()?;
        if Self::read_dev_info(ctx, &dev_info)? > 0 {
            return Err(TensorError::NotPositiveDefinite(
                "cusolverDnDpotrf: matrix is not positive definite",
            ));
        }
        let lower = Self::gpu_tril_triu_f64(ctx, &a_work, false)?;
        Ok(Some(Tensor::from_dense(lower)))
    }

    pub fn eigh_f64_gpu(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
    ) -> TensorResult<Option<(Tensor, Tensor)>> {
        let (Some(buf_fn), Some(syevd_fn)) = (self.vt.dsyevd_buf_size, self.vt.dsyevd) else {
            return Ok(None);
        };
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("eigh_f64_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let n = a.shape()[0];
        let a_work = clone_device_tensor(ctx, a.as_dense())?;
        let w_buf = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F64)?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;
        let mut lwork: c_int = 0;
        // SAFETY: CUDA context is bound, `self.raw` is valid, and `a_work` (`n x n`) / `w_buf` (`n`) are live F64 device buffers.
        unsafe {
            let rc = buf_fn(
                self.raw,
                CUSOLVER_EIG_MODE_VECTOR,
                CUBLAS_FILL_MODE_UPPER,
                n as c_int,
                a_work.buffer().raw_ptr() as *const f64,
                n as c_int,
                w_buf.buffer().raw_ptr() as *const f64,
                &mut lwork,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDsyevd_bufferSize rc={rc}")));
            }
        }
        let work = DenseTensor::allocate(ctx, &[(lwork.max(1)) as i64], ScalarDType::F64)?;
        // SAFETY: `self.raw`, `a_work`, `w_buf`, `work` (`>= lwork` F64), and `dev_info` are valid device allocations.
        unsafe {
            let rc = syevd_fn(
                self.raw,
                CUSOLVER_EIG_MODE_VECTOR,
                CUBLAS_FILL_MODE_UPPER,
                n as c_int,
                a_work.buffer().raw_ptr() as *mut f64,
                n as c_int,
                w_buf.buffer().raw_ptr() as *mut f64,
                work.buffer().raw_ptr() as *mut f64,
                lwork,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDsyevd rc={rc}")));
            }
        }
        ctx.synchronize()?;
        let info = Self::read_dev_info(ctx, &dev_info)?;
        if info != 0 {
            return Err(TensorError::Compute(format!("cusolverDnDsyevd failed info={info}")));
        }
        let v_row = Self::gpu_transpose_2d_f64(ctx, &a_work)?;
        Ok(Some((Tensor::from_dense(w_buf), Tensor::from_dense(v_row))))
    }

    pub fn solve_f64_gpu(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        b: &Tensor,
    ) -> TensorResult<Option<Tensor>> {
        let (Some(buf_fn), Some(getrf_fn), Some(getrs_fn)) =
            (self.vt.dgetrf_buf_size, self.vt.dgetrf, self.vt.dgetrs)
        else {
            return Ok(None);
        };
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("solve_f64_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let n = a.shape()[0];
        let sb = b.shape();
        let (nrhs, was_1d) = match sb.len() {
            1 => (1usize, true),
            2 => (sb[1], false),
            _ => return Err(TensorError::ShapeMismatch("solve_f64_gpu B must be 1D or 2D".into())),
        };
        if sb[0] != n {
            return Err(TensorError::ShapeMismatch("solve_f64_gpu row mismatch".into()));
        }
        let a_col_at = clone_device_tensor(ctx, a.as_dense())?;
        let b_col = if was_1d || nrhs == 1 {
            clone_device_tensor(ctx, b.as_dense())?
        } else {
            Self::gpu_transpose_2d_f64(ctx, b.as_dense())?
        };
        let ipiv = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::I32)?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;
        let mut lwork: c_int = 0;
        // SAFETY: CUDA context is bound, `self.raw` is valid, and `a_col_at` is an `n x n` F64 device matrix.
        unsafe {
            let rc = buf_fn(
                self.raw,
                n as c_int,
                n as c_int,
                a_col_at.buffer().raw_ptr() as *mut f64,
                n as c_int,
                &mut lwork,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDgetrf_bufferSize rc={rc}")));
            }
        }
        let work = DenseTensor::allocate(ctx, &[(lwork.max(1)) as i64], ScalarDType::F64)?;
        // SAFETY: `self.raw`, `a_col_at`, `work` (`>= lwork` F64), `ipiv` (`n` i32), and `dev_info` are valid device allocations.
        unsafe {
            let rc = getrf_fn(
                self.raw,
                n as c_int,
                n as c_int,
                a_col_at.buffer().raw_ptr() as *mut f64,
                n as c_int,
                work.buffer().raw_ptr() as *mut f64,
                ipiv.buffer().raw_ptr() as *mut c_int,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDgetrf rc={rc}")));
            }
        }
        ctx.synchronize()?;
        if Self::read_dev_info(ctx, &dev_info)? > 0 {
            return Err(TensorError::SingularMatrix("cusolverDnDgetrf: singular matrix"));
        }
        // SAFETY: `a_col_at` and `ipiv` hold valid LU factors from `dgetrf`, and `b_col` holds `n x nrhs` F64 elements.
        unsafe {
            let rc = getrs_fn(
                self.raw,
                CUBLAS_OP_T,
                n as c_int,
                nrhs as c_int,
                a_col_at.buffer().raw_ptr() as *const f64,
                n as c_int,
                ipiv.buffer().raw_ptr() as *const c_int,
                b_col.buffer().raw_ptr() as *mut f64,
                n as c_int,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDgetrs rc={rc}")));
            }
        }
        ctx.synchronize()?;
        if was_1d {
            Ok(Some(Tensor::from_dense(b_col).reshape(&[n as i64])?))
        } else if nrhs == 1 {
            Ok(Some(Tensor::from_dense(b_col).reshape(&[n as i64, 1])?))
        } else {
            let r = b_col.reshape(&[nrhs as i64, n as i64])?;
            Ok(Some(Tensor::from_dense(Self::gpu_transpose_2d_f64(ctx, &r)?)))
        }
    }

    pub fn qr_reduced_f64_gpu(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
    ) -> TensorResult<Option<(Tensor, Tensor)>> {
        let (Some(b1), Some(geqrf), Some(b2), Some(orgqr)) = (
            self.vt.dgeqrf_buf_size,
            self.vt.dgeqrf,
            self.vt.dorgqr_buf_size,
            self.vt.dorgqr,
        ) else {
            return Ok(None);
        };
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("qr_reduced_f64_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let (m, n) = (a.shape()[0], a.shape()[1]);
        if m < n {
            return Err(TensorError::InvalidArgument("qr_reduced_f64_gpu requires m >= n"));
        }
        let a_col = Self::gpu_transpose_2d_f64(ctx, a.as_dense())?;
        let tau = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F64)?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;
        let (mut lw1, mut lw2): (c_int, c_int) = (0, 0);
        // SAFETY: CUDA context is bound, `self.raw` is valid, and `a_col` (`m x n`) / `tau` (`n`) are live F64 device buffers.
        unsafe {
            let rc1 = b1(self.raw, m as c_int, n as c_int, a_col.buffer().raw_ptr() as *mut f64, m as c_int, &mut lw1);
            let rc2 = b2(self.raw, m as c_int, n as c_int, n as c_int, a_col.buffer().raw_ptr() as *const f64, m as c_int, tau.buffer().raw_ptr() as *const f64, &mut lw2);
            if rc1 != 0 || rc2 != 0 {
                return Err(TensorError::Compute(format!("cuSOLVER FP64 QR bufsize rc=({rc1},{rc2})")));
            }
        }
        let lwork = lw1.max(lw2).max(1);
        let work = DenseTensor::allocate(ctx, &[lwork as i64], ScalarDType::F64)?;
        // SAFETY: `self.raw`, `a_col`, `tau`, `work` (`>= lwork` F64), and `dev_info` are valid device allocations.
        unsafe {
            let rc = geqrf(
                self.raw,
                m as c_int,
                n as c_int,
                a_col.buffer().raw_ptr() as *mut f64,
                m as c_int,
                tau.buffer().raw_ptr() as *mut f64,
                work.buffer().raw_ptr() as *mut f64,
                lwork,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDgeqrf rc={rc}")));
            }
        }
        let r_upper = Self::gpu_extract_upper_r_from_col_f64(ctx, &a_col, m, n)?;
        // SAFETY: `a_col` and `tau` hold valid Householder reflectors from `dgeqrf`, and `work` has `>= lw2` F64 elements.
        unsafe {
            let rc = orgqr(
                self.raw,
                m as c_int,
                n as c_int,
                n as c_int,
                a_col.buffer().raw_ptr() as *mut f64,
                m as c_int,
                tau.buffer().raw_ptr() as *const f64,
                work.buffer().raw_ptr() as *mut f64,
                lwork,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDorgqr rc={rc}")));
            }
        }
        ctx.synchronize()?;
        let q_row = Self::gpu_transpose_2d_f64(ctx, &a_col)?;
        Ok(Some((Tensor::from_dense(q_row), Tensor::from_dense(r_upper))))
    }

    pub fn svd_f64_gpu(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        full_matrices: bool,
    ) -> TensorResult<Option<(Tensor, Tensor, Tensor)>> {
        let (Some(buf_fn), Some(svd_fn)) = (self.vt.dgesvd_buf_size, self.vt.dgesvd) else {
            return Ok(None);
        };
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("svd_f64_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let (m, n) = (a.shape()[0], a.shape()[1]);
        if m < n {
            return Err(TensorError::InvalidArgument("cusolverDnDgesvd requires m >= n"));
        }
        let a_col = Self::gpu_transpose_2d_f64(ctx, a.as_dense())?;
        let u_cols = if full_matrices { m } else { n };
        let job: c_char = if full_matrices { b'A' as c_char } else { b'S' as c_char };
        let u_col = DenseTensor::allocate(ctx, &[u_cols as i64, m as i64], ScalarDType::F64)?;
        let s_buf = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F64)?;
        let vt_col = DenseTensor::allocate(ctx, &[n as i64, n as i64], ScalarDType::F64)?;
        let rwork = DenseTensor::allocate(ctx, &[n.saturating_sub(1).max(1) as i64], ScalarDType::F64)?;
        let dev_info = DenseTensor::allocate(ctx, &[1], ScalarDType::I32)?;
        let mut lwork: c_int = 0;
        // SAFETY: CUDA context is bound, `self.raw` is valid, and `&mut lwork` is a valid out-pointer.
        unsafe {
            let rc = buf_fn(self.raw, m as c_int, n as c_int, &mut lwork);
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDgesvd_bufferSize rc={rc}")));
            }
        }
        let work = DenseTensor::allocate(ctx, &[lwork.max(1) as i64], ScalarDType::F64)?;
        // SAFETY: All F64 matrix, singular-value, workspace (`>= lwork`), `rwork`, and `dev_info` buffers are valid device allocations matching `(m, n, u_cols)`.
        unsafe {
            let rc = svd_fn(
                self.raw,
                job,
                job,
                m as c_int,
                n as c_int,
                a_col.buffer().raw_ptr() as *mut f64,
                m as c_int,
                s_buf.buffer().raw_ptr() as *mut f64,
                u_col.buffer().raw_ptr() as *mut f64,
                m as c_int,
                vt_col.buffer().raw_ptr() as *mut f64,
                n as c_int,
                work.buffer().raw_ptr() as *mut f64,
                lwork,
                rwork.buffer().raw_ptr() as *mut f64,
                dev_info.buffer().raw_ptr() as *mut c_int,
            );
            if rc != 0 {
                return Err(TensorError::Compute(format!("cusolverDnDgesvd rc={rc}")));
            }
        }
        ctx.synchronize()?;
        let info = Self::read_dev_info(ctx, &dev_info)?;
        if info != 0 {
            return Err(TensorError::Compute(format!("cusolverDnDgesvd failed info={info}")));
        }
        CUSOLVER_SVD_CALLS.fetch_add(1, Ordering::Relaxed);
        let u_row = Self::gpu_transpose_2d_f64(ctx, &u_col)?;
        let vt_row = Self::gpu_transpose_2d_f64(ctx, &vt_col)?;
        Ok(Some((
            Tensor::from_dense(u_row),
            Tensor::from_dense(s_buf),
            Tensor::from_dense(vt_row),
        )))
    }
}

impl Drop for CudaSolverHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created by `cusolverDnCreate` and `_vt` keeps `libcusolver` loaded until after `Drop`.
            unsafe {
                let _ = (self.vt.destroy)(self.raw);
            }
        }
    }
}
