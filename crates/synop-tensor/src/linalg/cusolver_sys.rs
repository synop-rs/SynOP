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

use synop_compute::{tril_triu, ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::pal::{DynamicLib, LibrarySearchPolicy};
use synop_hal::{CopyEndpoint, CudaStream};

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

static CUSOLVER_SVD_CALLS: AtomicU64 = AtomicU64::new(0);

/// Returns total number of native GPU `cusolverDnSgesvd` calls executed in this process.
pub fn cusolver_svd_calls() -> u64 {
    CUSOLVER_SVD_CALLS.load(Ordering::Relaxed)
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
    // STRICTLY LAST FIELD (RFC 1857 drop order)
    _lib: Arc<DynamicLib>,
}

unsafe impl Send for CusolverDnVTable {}
unsafe impl Sync for CusolverDnVTable {}

static CACHED_CUSOLVER: OnceLock<Option<Arc<CusolverDnVTable>>> = OnceLock::new();

unsafe fn load_sym<F: Copy>(lib: &DynamicLib, name: &'static CStr) -> Result<F, String> {
    let raw = lib
        .get_symbol(name)
        .map_err(|e| format!("missing cuSOLVER symbol {}: {e:?}", name.to_string_lossy()))?;
    Ok(unsafe { raw.transmute_fn::<F>() })
}

impl CusolverDnVTable {
    pub fn probe_and_load() -> Option<Arc<Self>> {
        CACHED_CUSOLVER
            .get_or_init(|| {
                let candidates = [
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

unsafe impl Send for CudaSolverHandle {}
unsafe impl Sync for CudaSolverHandle {}

impl CudaSolverHandle {
    pub fn new(ctx: &ComputeContext) -> Option<Self> {
        let cdev = ctx.cuda_device()?;
        cdev.bind_current_ctx().ok()?;
        let vt = CusolverDnVTable::probe_and_load()?;
        let mut raw: CusolverDnHandle = core::ptr::null_mut();
        let rc = unsafe { (vt.create)(&mut raw) };
        if rc != 0 || raw.is_null() {
            return None;
        }
        if let Some(cs) = ctx.stream().as_any().downcast_ref::<CudaStream>() {
            let _ = unsafe { (vt.set_stream)(raw, cs.raw_stream() as CudaStreamRaw) };
        }
        Some(Self { raw, vt })
    }

    fn read_dev_info(ctx: &ComputeContext, dev_info: &DenseTensor) -> TensorResult<i32> {
        let info_bytes = dev_info.to_raw_bytes(ctx)?;
        Ok(i32::from_le_bytes(info_bytes[0..4].try_into().unwrap()))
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
        unsafe {
            let rc = (self.vt.sgesvd_buf_size)(self.raw, m as c_int, n as c_int, &mut lwork);
            if rc != 0 {
                return Err(TensorError::Compute(format!(
                    "cusolverDnSgesvd_bufferSize rc={rc}"
                )));
            }
        }
        let work = DenseTensor::allocate(ctx, &[lwork.max(1) as i64], ScalarDType::F32)?;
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
}

impl Drop for CudaSolverHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.vt.destroy)(self.raw);
            }
        }
    }
}
