//! Runtime-loaded NVIDIA `libcusolver.so.11` dynamic loader (zero compile-time `-lcusolver` link).
//! Strict RFC 1857 drop order: `_lib: Arc<DynamicLib>` is the LAST field of [`CusolverDnVTable`].

use core::ffi::{c_int, c_void, CStr};
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::pal::{DynamicLib, LibrarySearchPolicy};
use synop_hal::CudaStream;

use crate::meta::{Tensor, TensorError, TensorResult};

pub type CusolverDnHandle = *mut c_void;
pub type CudaStreamRaw = *mut c_void;

// cublasFillMode_t
pub const CUBLAS_FILL_MODE_LOWER: c_int = 0;
pub const CUBLAS_FILL_MODE_UPPER: c_int = 1;

// cusolverEigMode_t
pub const CUSOLVER_EIG_MODE_NOVECTOR: c_int = 0;
pub const CUSOLVER_EIG_MODE_VECTOR: c_int = 1;

type FnCreate = unsafe extern "C" fn(*mut CusolverDnHandle) -> c_int;
type FnDestroy = unsafe extern "C" fn(CusolverDnHandle) -> c_int;
type FnSetStream = unsafe extern "C" fn(CusolverDnHandle, CudaStreamRaw) -> c_int;
type FnSpotrfBufSize = unsafe extern "C" fn(CusolverDnHandle, c_int, c_int, *mut f32, c_int, *mut c_int) -> c_int;
type FnSpotrf = unsafe extern "C" fn(
    CusolverDnHandle,
    c_int,
    c_int,
    *mut f32,
    c_int,
    *mut f32,
    c_int,
    *mut c_int,
) -> c_int;
type FnSsyevdBufSize = unsafe extern "C" fn(
    CusolverDnHandle,
    c_int,
    c_int,
    c_int,
    *const f32,
    c_int,
    *const f32,
    *mut c_int,
) -> c_int;
type FnSsyevd = unsafe extern "C" fn(
    CusolverDnHandle,
    c_int,
    c_int,
    c_int,
    *mut f32,
    c_int,
    *mut f32,
    *mut f32,
    c_int,
    *mut c_int,
) -> c_int;

pub struct CusolverDnVTable {
    pub create: FnCreate,
    pub destroy: FnDestroy,
    pub set_stream: FnSetStream,
    pub spotrf_buf_size: FnSpotrfBufSize,
    pub spotrf: FnSpotrf,
    pub ssyevd_buf_size: FnSsyevdBufSize,
    pub ssyevd: FnSsyevd,
    // STRICTLY LAST FIELD (RFC 1857 drop order)
    _lib: Arc<DynamicLib>,
}

unsafe impl Send for CusolverDnVTable {}
unsafe impl Sync for CusolverDnVTable {}

unsafe fn load_sym<F: Copy>(lib: &DynamicLib, name: &'static CStr) -> Result<F, String> {
    let raw = lib
        .get_symbol(name)
        .map_err(|e| format!("missing cuSOLVER symbol {}: {e:?}", name.to_string_lossy()))?;
    Ok(unsafe { raw.transmute_fn::<F>() })
}

impl CusolverDnVTable {
    pub fn probe_and_load() -> Option<Arc<Self>> {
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
                _lib: lib,
            }))
        }
    }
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

    /// Real GPU `cusolverDnSpotrf` Cholesky factorization of symmetric positive-definite `[n, n]` F32 matrix.
    /// Returns lower-triangular `L` (row-major) such that `A = L L^T`!
    pub fn cholesky_f32_gpu(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<Tensor> {
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("cholesky_f32_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let n = a.shape()[0];
        let raw_bytes = a.as_dense().to_raw_bytes(ctx)?;
        let a_work = DenseTensor::from_raw_bytes(
            ctx,
            &[n as i64, n as i64],
            a.storage_format(),
            &raw_bytes,
        )?;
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
        ctx.synchronize()?;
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
        let info_bytes = dev_info.to_raw_bytes(ctx)?;
        let info = i32::from_le_bytes(info_bytes[0..4].try_into().unwrap());
        if info > 0 {
            return Err(TensorError::NotPositiveDefinite(
                "cusolverDnSpotrf: matrix is not positive definite",
            ));
        }
        // Column-major upper triangle IS row-major lower triangle! Zero strictly upper entries.
        let mut vals = a_work.to_f32_vec(ctx)?;
        for i in 0..n {
            for j in (i + 1)..n {
                vals[i * n + j] = 0.0;
            }
        }
        Tensor::from_f32(ctx, &[n as i64, n as i64], &vals)
    }

    /// Real GPU `cusolverDnSsyevd` symmetric eigendecomposition of `[n, n]` F32 matrix.
    /// Returns `(eigenvalues [n] ascending, eigenvectors [n, n] as columns)` such that `A = V diag(W) V^T`.
    pub fn eigh_f32_gpu(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<(Tensor, Tensor)> {
        let cdev = ctx
            .cuda_device()
            .ok_or(TensorError::InvalidArgument("eigh_f32_gpu requires CUDA context"))?;
        cdev.bind_current_ctx()
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        let n = a.shape()[0];
        let raw_bytes = a.as_dense().to_raw_bytes(ctx)?;
        let a_work = DenseTensor::from_raw_bytes(
            ctx,
            &[n as i64, n as i64],
            a.storage_format(),
            &raw_bytes,
        )?;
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
        ctx.synchronize()?;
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
        let info_bytes = dev_info.to_raw_bytes(ctx)?;
        let info = i32::from_le_bytes(info_bytes[0..4].try_into().unwrap());
        if info != 0 {
            return Err(TensorError::Compute(format!("cusolverDnSsyevd failed info={info}")));
        }
        // cuSOLVER returns column-major V where column j is eigenvector j -> row-major transpose!
        let v_col = Tensor::from_dense(a_work);
        let v_row = v_col.transpose(ctx, 0, 1)?;
        Ok((Tensor::from_dense(w_buf), v_row))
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
