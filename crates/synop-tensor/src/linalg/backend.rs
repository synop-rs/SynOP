//! Layer 2 Pluggable Linear Algebra Backend SPI & Global [`LinalgBackendRegistry`].
//!
//! Directly coupled to Layer 0 (`DeviceKind`, `StorageFormat`, `OpDomainTag::LINALG`) and
//! Layer 1 (`ComputeContext` open `ServiceMap` & unified kernel cache) with ZERO hardcoded
//! `DeviceKind::CUDA` branches in [`crate::linalg::exact`]!
//!
//! External developers adding ROCm (`rocSOLVER`), Metal (`MPS`), TPU, or custom OOT accelerators
//! implement [`LinalgBackend`] and register via `LinalgBackendRegistry::global().register(...)`:
//! - Any exact decomposition method returning `Ok(None)` automatically falls back to exact FP64 LAPACK.
//! - Any backend implementing the 6 Krylov vector primitives (`supports_device_krylov == true`)
//!   automatically accelerates ALL 5 Krylov solvers (`CG`, `PCG`, `GMRES`, `BiCGSTAB`, `MINRES`)
//!   with zero full-vector device <-> host roundtrips!

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::DeviceKind;

use crate::linalg::cusolver_sys::CudaSolverHandle;
use crate::linalg::gpu_krylov::{
    gpu_axpby_f32, gpu_axpy_f32, gpu_dot_f32, gpu_lincomb3_f32, gpu_scale_copy_f32, gpu_sub_f32,
};
use crate::meta::{Tensor, TensorError, TensorResult};

/// Open Layer 2 Linear Algebra Backend SPI (`Send + Sync + 'static`).
pub trait LinalgBackend: Send + Sync + 'static {
    fn device_kind(&self) -> DeviceKind;
    fn name(&self) -> &'static str;

    /// Reports whether this backend natively accelerates exact decompositions for `format`.
    fn supports_format(&self, _format: StorageFormat) -> bool {
        false
    }

    // --- Optional Exact Decomposition Hooks (`Ok(None)` -> universal FP64 LAPACK fallback) ---

    fn cholesky(&self, _ctx: &ComputeContext, _a: &Tensor) -> TensorResult<Option<Tensor>> {
        Ok(None)
    }

    fn qr(
        &self,
        _ctx: &ComputeContext,
        _a: &Tensor,
        _full_matrices: bool,
    ) -> TensorResult<Option<(Tensor, Tensor)>> {
        Ok(None)
    }

    fn eigh(&self, _ctx: &ComputeContext, _a: &Tensor) -> TensorResult<Option<(Tensor, Tensor)>> {
        Ok(None)
    }

    fn svd(
        &self,
        _ctx: &ComputeContext,
        _a: &Tensor,
        _full_matrices: bool,
    ) -> TensorResult<Option<(Tensor, Tensor, Tensor)>> {
        Ok(None)
    }

    fn solve(
        &self,
        _ctx: &ComputeContext,
        _a: &Tensor,
        _b: &Tensor,
    ) -> TensorResult<Option<Tensor>> {
        Ok(None)
    }

    // --- Optional Device-Resident Krylov Vector Primitives (powers all 5 Krylov solvers!) ---

    fn supports_device_krylov(&self, _format: StorageFormat) -> bool {
        false
    }

    fn krylov_axpy(
        &self,
        _ctx: &ComputeContext,
        _y: &Tensor,
        _x: &Tensor,
        _alpha: f64,
    ) -> TensorResult<()> {
        Err(TensorError::InvalidArgument("device krylov_axpy unsupported by backend"))
    }

    fn krylov_axpby(
        &self,
        _ctx: &ComputeContext,
        _y: &Tensor,
        _x: &Tensor,
        _alpha: f64,
        _beta: f64,
    ) -> TensorResult<()> {
        Err(TensorError::InvalidArgument("device krylov_axpby unsupported by backend"))
    }

    fn krylov_sub(
        &self,
        _ctx: &ComputeContext,
        _a: &Tensor,
        _b: &Tensor,
    ) -> TensorResult<Tensor> {
        Err(TensorError::InvalidArgument("device krylov_sub unsupported by backend"))
    }

    fn krylov_scale_copy(
        &self,
        _ctx: &ComputeContext,
        _x: &Tensor,
        _alpha: f64,
    ) -> TensorResult<Tensor> {
        Err(TensorError::InvalidArgument("device krylov_scale_copy unsupported by backend"))
    }

    #[allow(clippy::too_many_arguments)]
    fn krylov_lincomb3(
        &self,
        _ctx: &ComputeContext,
        _out: &Tensor,
        _a: &Tensor,
        _alpha: f64,
        _b: &Tensor,
        _beta: f64,
        _c: &Tensor,
        _gamma: f64,
    ) -> TensorResult<()> {
        Err(TensorError::InvalidArgument("device krylov_lincomb3 unsupported by backend"))
    }

    fn krylov_dot(
        &self,
        _ctx: &ComputeContext,
        _a: &Tensor,
        _b: &Tensor,
        _scratch: &DenseTensor,
    ) -> TensorResult<f64> {
        Err(TensorError::InvalidArgument("device krylov_dot unsupported by backend"))
    }
}

/// Built-in CPU Linalg backend plugin (delegates cleanly to built-in FP64 exact LAPACK & host Krylov).
pub struct CpuLinalgBackend;

impl LinalgBackend for CpuLinalgBackend {
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::CPU
    }
    fn name(&self) -> &'static str {
        "synop-cpu-linalg"
    }
    fn supports_format(&self, format: StorageFormat) -> bool {
        matches!(format, StorageFormat::Dense(ScalarDType::F32 | ScalarDType::F64))
    }
}

/// Built-in CUDA Linalg backend plugin:
/// - Reuses per-`ComputeContext` cached [`CudaSolverHandle`] (`ServiceMap`, 0 per-call handle churn!)
/// - Native GPU `F32` (`Spotrf`/`Ssyevd`/`Sgetrf+Sgetrs`/`Sgeqrf+Sorgqr`/`Sgesvd`) AND
///   native GPU `F64` (`Dpotrf`/`Dsyevd`/`Dgetrf+Dgetrs`/`Dgeqrf+Dorgqr`/`Dgesvd`)!
/// - Native GPU-resident Krylov vector kernels cached via Layer 1 `ComputeContext::get_or_compile_source`!
pub struct CudaLinalgBackend;

impl LinalgBackend for CudaLinalgBackend {
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::CUDA
    }
    fn name(&self) -> &'static str {
        "synop-cuda-cusolver-nvrtc-linalg"
    }
    fn supports_format(&self, format: StorageFormat) -> bool {
        matches!(format, StorageFormat::Dense(ScalarDType::F32 | ScalarDType::F64))
    }

    fn cholesky(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<Option<Tensor>> {
        let Some(handle) = CudaSolverHandle::cached(ctx) else {
            return Ok(None);
        };
        match a.storage_format() {
            StorageFormat::Dense(ScalarDType::F32) => Ok(Some(handle.cholesky_f32_gpu(ctx, a)?)),
            StorageFormat::Dense(ScalarDType::F64) => handle.cholesky_f64_gpu(ctx, a),
            _ => Ok(None),
        }
    }

    fn qr(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        full_matrices: bool,
    ) -> TensorResult<Option<(Tensor, Tensor)>> {
        if full_matrices || a.shape()[0] < a.shape()[1] {
            return Ok(None);
        }
        let Some(handle) = CudaSolverHandle::cached(ctx) else {
            return Ok(None);
        };
        match a.storage_format() {
            StorageFormat::Dense(ScalarDType::F32) => Ok(Some(handle.qr_reduced_f32_gpu(ctx, a)?)),
            StorageFormat::Dense(ScalarDType::F64) => handle.qr_reduced_f64_gpu(ctx, a),
            _ => Ok(None),
        }
    }

    fn eigh(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<Option<(Tensor, Tensor)>> {
        let Some(handle) = CudaSolverHandle::cached(ctx) else {
            return Ok(None);
        };
        match a.storage_format() {
            StorageFormat::Dense(ScalarDType::F32) => Ok(Some(handle.eigh_f32_gpu(ctx, a)?)),
            StorageFormat::Dense(ScalarDType::F64) => handle.eigh_f64_gpu(ctx, a),
            _ => Ok(None),
        }
    }

    fn svd(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        full_matrices: bool,
    ) -> TensorResult<Option<(Tensor, Tensor, Tensor)>> {
        if a.shape()[0] < a.shape()[1] {
            return Ok(None);
        }
        let Some(handle) = CudaSolverHandle::cached(ctx) else {
            return Ok(None);
        };
        match a.storage_format() {
            StorageFormat::Dense(ScalarDType::F32) => {
                Ok(Some(handle.svd_f32_gpu(ctx, a, full_matrices)?))
            }
            StorageFormat::Dense(ScalarDType::F64) => handle.svd_f64_gpu(ctx, a, full_matrices),
            _ => Ok(None),
        }
    }

    fn solve(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        b: &Tensor,
    ) -> TensorResult<Option<Tensor>> {
        if a.storage_format() != b.storage_format() {
            return Ok(None);
        }
        let Some(handle) = CudaSolverHandle::cached(ctx) else {
            return Ok(None);
        };
        match a.storage_format() {
            StorageFormat::Dense(ScalarDType::F32) => Ok(Some(handle.solve_f32_gpu(ctx, a, b)?)),
            StorageFormat::Dense(ScalarDType::F64) => handle.solve_f64_gpu(ctx, a, b),
            _ => Ok(None),
        }
    }

    fn supports_device_krylov(&self, format: StorageFormat) -> bool {
        format == StorageFormat::Dense(ScalarDType::F32)
    }

    fn krylov_axpy(
        &self,
        ctx: &ComputeContext,
        y: &Tensor,
        x: &Tensor,
        alpha: f64,
    ) -> TensorResult<()> {
        gpu_axpy_f32(ctx, y, x, alpha)
    }

    fn krylov_axpby(
        &self,
        ctx: &ComputeContext,
        y: &Tensor,
        x: &Tensor,
        alpha: f64,
        beta: f64,
    ) -> TensorResult<()> {
        gpu_axpby_f32(ctx, y, x, alpha, beta)
    }

    fn krylov_sub(&self, ctx: &ComputeContext, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
        gpu_sub_f32(ctx, a, b)
    }

    fn krylov_scale_copy(
        &self,
        ctx: &ComputeContext,
        x: &Tensor,
        alpha: f64,
    ) -> TensorResult<Tensor> {
        gpu_scale_copy_f32(ctx, x, alpha)
    }

    fn krylov_lincomb3(
        &self,
        ctx: &ComputeContext,
        out: &Tensor,
        a: &Tensor,
        alpha: f64,
        b: &Tensor,
        beta: f64,
        c: &Tensor,
        gamma: f64,
    ) -> TensorResult<()> {
        gpu_lincomb3_f32(ctx, out, a, alpha, b, beta, c, gamma)
    }

    fn krylov_dot(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        b: &Tensor,
        scratch: &DenseTensor,
    ) -> TensorResult<f64> {
        gpu_dot_f32(ctx, a, b, scratch)
    }
}

/// Global pluggable [`LinalgBackendRegistry`] (`OnceLock + RwLock`, zero external crates).
pub struct LinalgBackendRegistry {
    backends: RwLock<HashMap<DeviceKind, Arc<dyn LinalgBackend>>>,
}

impl LinalgBackendRegistry {
    pub fn global() -> &'static Self {
        static REGISTRY: OnceLock<LinalgBackendRegistry> = OnceLock::new();
        REGISTRY.get_or_init(|| {
            let mut map: HashMap<DeviceKind, Arc<dyn LinalgBackend>> = HashMap::new();
            map.insert(DeviceKind::CPU, Arc::new(CpuLinalgBackend));
            map.insert(DeviceKind::CUDA, Arc::new(CudaLinalgBackend));
            LinalgBackendRegistry {
                backends: RwLock::new(map),
            }
        })
    }

    pub fn register(&self, backend: Arc<dyn LinalgBackend>) {
        self.backends
            .write()
            .expect("LinalgBackendRegistry write lock poisoned")
            .insert(backend.device_kind(), backend);
    }

    pub fn unregister(&self, kind: DeviceKind) -> Option<Arc<dyn LinalgBackend>> {
        self.backends.write().ok()?.remove(&kind)
    }

    pub fn get(&self, kind: DeviceKind) -> Option<Arc<dyn LinalgBackend>> {
        self.backends.read().ok()?.get(&kind).cloned()
    }
}
