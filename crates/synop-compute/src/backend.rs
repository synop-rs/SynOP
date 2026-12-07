//! Pluggable Multi-Device Compute Backend SPI & Global [`BackendRegistry`] (Zero Hardcoded `DeviceKind::CUDA`):
//! - [`ComputeBackend`]: Open trait allowing external developers to plug in ROCm, Metal, Vulkan, WebGPU,
//!   TPU, NPU, or custom OOT accelerators (`DeviceKind::Oot(vendor_id)`) without modifying core crates.
//! - [`BackendRegistry`]: `OnceLock + RwLock` registry pre-registering [`CpuBackend`] and [`CudaBackend`]
//!   as equal plugins, with dynamic `register()` / `unregister()` / `get()`.
//! - Automatic **Host-Bridge fallback**: any custom backend that implements only a subset of primitives
//!   (e.g. `matmul_typed` + `binary_broadcast_typed`) automatically inherits 100% of SynOP's 120+ ops,
//!   autograd, and optimizers via transparent device↔CPU transfer!

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_dtype::{QuantScheme, ScalarDType, StorageFormat};
use synop_hal::{CopyEndpoint, DeviceKind};

use crate::dtype_ops::{
    cpu_binary_broadcast_typed, cpu_cast_dense, cpu_matmul_typed, cpu_quant_matmul,
    cpu_reduce_axis_typed, promote_dtypes,
};
use crate::kernels::cpu::cpu_matmul_f32;
use crate::kernels::cuda::cuda_matmul_f32;
use crate::kernels::dtype_cuda::{
    cuda_binary_broadcast_typed, cuda_cast_dense, cuda_matmul_typed,
    cuda_quant_matmul_f32_native, cuda_reduce_axis_typed,
};
use crate::kernels::tensor_core_cpu::{
    cpu_binary_bcast_fwd_f32, cpu_reduce_sum_mean_f32, BinaryBroadcastOp, BroadcastPlan,
};
use crate::kernels::tensor_core_cuda::{cuda_binary_bcast_fwd_f32, cuda_reduce_sum_mean_f32};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Compact capability bitmask advertised by a [`ComputeBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackendCapabilities {
    /// Bitmask over `ScalarDType as u8` (`0..=63`) natively accelerated without cast fallback.
    pub native_dtypes: u64,
    /// Bitmask over supported quantized schemes (`1u64 << (scheme_idx)`).
    pub native_quants: u64,
    pub supports_graph_capture: bool,
    pub supports_mixed_f32_accum: bool,
    pub supports_tensor_cores: bool,
}

impl BackendCapabilities {
    pub const fn dtype_bit(dt: ScalarDType) -> u64 {
        let idx = dt as u8;
        if idx < 64 {
            1u64 << idx
        } else {
            0
        }
    }

    pub const fn supports_dtype(self, dt: ScalarDType) -> bool {
        (self.native_dtypes & Self::dtype_bit(dt)) != 0
    }
}

/// Dispatch routing mode for high-level domain ops (`conv2d`, `sdpa`, `rmsnorm`, `optim`, `fft`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainDispatchMode {
    /// Execute via built-in multi-core CPU kernels directly on host memory.
    NativeCpu,
    /// Execute via built-in CUDA NVRTC / cuBLASLt / cuFFT kernels directly on GPU VRAM.
    NativeCuda,
    /// External / OOT backend fallback: transparently bridge tensors to the shared CPU bridge,
    /// run the op, and copy results back to the target device.
    HostBridged,
}

/// Shared lazily-initialized CPU bridge context used for Tier-3 DType/Quant and OOT Host-Bridge fallback.
pub fn shared_cpu_bridge_ctx() -> ComputeResult<Arc<ComputeContext>> {
    static BRIDGE: OnceLock<Arc<ComputeContext>> = OnceLock::new();
    if let Some(c) = BRIDGE.get() {
        return Ok(Arc::clone(c));
    }
    let created = ComputeContext::cpu(2)?;
    Ok(Arc::clone(BRIDGE.get_or_init(|| created)))
}

/// Copies host bytes from `src_cpu` back into an existing mutable device tensor `dst_dev` (in-place update bridge).
pub fn copy_back_inplace(
    cpu_ctx: &ComputeContext,
    src_cpu: &DenseTensor,
    dst_ctx: &ComputeContext,
    dst_dev: &mut DenseTensor,
) -> ComputeResult<()> {
    let raw = src_cpu.to_raw_bytes(cpu_ctx)?;
    if raw.len() != dst_dev.byte_len() {
        return Err(ComputeError::InvalidArgument("host-bridge inplace copy byte_len mismatch"));
    }
    if !raw.is_empty() {
        dst_ctx.device().copy_async(
            dst_ctx.stream().as_ref(),
            CopyEndpoint::host_slice(&raw, false),
            CopyEndpoint::device_buf(dst_dev.buffer(), 0),
            raw.len(),
        )?;
        dst_ctx.synchronize()?;
    }
    Ok(())
}

/// Pluggable Device Compute Backend SPI (`Send + Sync + 'static`).
///
/// External developers adding a new device (ROCm, Metal, Vulkan, WebGPU, TPU, Ascend NPU, or custom
/// `DeviceKind::Oot(vendor_id)`) only need to implement `device_kind`, `name`, `capabilities`, and
/// whichever primitive kernels they want to accelerate natively; every unoverridden method defaults
/// cleanly to the universal Host-Bridge fallback!
pub trait ComputeBackend: Send + Sync + 'static {
    fn device_kind(&self) -> DeviceKind;
    fn name(&self) -> &'static str;
    fn capabilities(&self) -> BackendCapabilities;

    /// High-level domain op routing (`NativeCpu`, `NativeCuda`, or `HostBridged` for external plugins).
    fn domain_dispatch_mode(&self) -> DomainDispatchMode {
        DomainDispatchMode::HostBridged
    }

    /// Casts a dense tensor to ANY of the 33 [`ScalarDType`]s.
    fn cast_dense(
        &self,
        ctx: &ComputeContext,
        src: &DenseTensor,
        target: ScalarDType,
    ) -> ComputeResult<DenseTensor> {
        let cpu = shared_cpu_bridge_ctx()?;
        let src_h = src.to_device(ctx, &cpu)?;
        let out_h = cpu_cast_dense(&cpu, &src_h, target)?;
        out_h.to_device(&cpu, ctx)
    }

    /// N-D broadcasting binary op (`Add`/`Sub`/`Mul`/`Div`/`Max`/`Min`) with automatic PyTorch/NumPy promotion.
    fn binary_broadcast_typed(
        &self,
        ctx: &ComputeContext,
        a: &DenseTensor,
        b: &DenseTensor,
        op: BinaryBroadcastOp,
    ) -> ComputeResult<DenseTensor> {
        let cpu = shared_cpu_bridge_ctx()?;
        let ah = a.to_device(ctx, &cpu)?;
        let bh = b.to_device(ctx, &cpu)?;
        let out_h = cpu_binary_broadcast_typed(&cpu, &ah, &bh, op)?;
        out_h.to_device(&cpu, ctx)
    }

    /// 2D Matrix multiplication `A @ B` (or `A @ B^T` when `trans_b == true`) across ANY of the 33 `ScalarDType`s.
    fn matmul_typed(
        &self,
        ctx: &ComputeContext,
        a: &DenseTensor,
        b: &DenseTensor,
        trans_b: bool,
    ) -> ComputeResult<DenseTensor> {
        let cpu = shared_cpu_bridge_ctx()?;
        let ah = a.to_device(ctx, &cpu)?;
        let bh = b.to_device(ctx, &cpu)?;
        let out_h = cpu_matmul_typed(&cpu, &ah, &bh, trans_b)?;
        out_h.to_device(&cpu, ctx)
    }

    /// Axis `sum` (`is_mean == false`) or `mean` (`is_mean == true`) across ANY of the 33 `ScalarDType`s.
    fn reduce_axis_typed(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        dim: usize,
        keepdim: bool,
        is_mean: bool,
    ) -> ComputeResult<DenseTensor> {
        let cpu = shared_cpu_bridge_ctx()?;
        let xh = x.to_device(ctx, &cpu)?;
        let out_h = cpu_reduce_axis_typed(&cpu, &xh, dim, keepdim, is_mean)?;
        out_h.to_device(&cpu, ctx)
    }

    /// Quantized Linear MatMul `Y[M, N] = X[M, K] @ W_q[N, K]^T` across ALL 26 LLM `QuantScheme`s + `FP4_E2M1_X2`.
    fn quant_matmul(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        w_quant: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let cpu = shared_cpu_bridge_ctx()?;
        let xh = x.to_device(ctx, &cpu)?;
        let wh = w_quant.to_device(ctx, &cpu)?;
        let out_h = cpu_quant_matmul(&cpu, &xh, &wh)?;
        out_h.to_device(&cpu, ctx)
    }
}

// ============================================================================
// Built-in Plugin #1: CpuBackend (All 33 ScalarDTypes + All 26 QuantSchemes)
// ============================================================================

pub struct CpuBackend;

impl ComputeBackend for CpuBackend {
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::CPU
    }
    fn name(&self) -> &'static str {
        "synop-cpu-builtin"
    }
    fn capabilities(&self) -> BackendCapabilities {
        let mut dt_mask = 0u64;
        for &dt in ScalarDType::ALL {
            dt_mask |= BackendCapabilities::dtype_bit(dt);
        }
        BackendCapabilities {
            native_dtypes: dt_mask,
            native_quants: (1u64 << QuantScheme::ALL.len()) - 1,
            supports_graph_capture: false,
            supports_mixed_f32_accum: true,
            supports_tensor_cores: false,
        }
    }
    fn domain_dispatch_mode(&self) -> DomainDispatchMode {
        DomainDispatchMode::NativeCpu
    }
    fn cast_dense(
        &self,
        ctx: &ComputeContext,
        src: &DenseTensor,
        target: ScalarDType,
    ) -> ComputeResult<DenseTensor> {
        cpu_cast_dense(ctx, src, target)
    }
    fn binary_broadcast_typed(
        &self,
        ctx: &ComputeContext,
        a: &DenseTensor,
        b: &DenseTensor,
        op: BinaryBroadcastOp,
    ) -> ComputeResult<DenseTensor> {
        if a.storage_format() == StorageFormat::Dense(ScalarDType::F32)
            && b.storage_format() == StorageFormat::Dense(ScalarDType::F32)
        {
            let plan = BroadcastPlan::compute(&a.dims()[..a.rank()], &b.dims()[..b.rank()])?;
            let mut out = DenseTensor::allocate(ctx, &plan.out_dims, ScalarDType::F32)?;
            if let Some(cpu) = ctx.cpu_device() {
                cpu_binary_bcast_fwd_f32(cpu, a, b, &plan, op, &mut out)?;
                return Ok(out);
            }
        }
        cpu_binary_broadcast_typed(ctx, a, b, op)
    }
    fn matmul_typed(
        &self,
        ctx: &ComputeContext,
        a: &DenseTensor,
        b: &DenseTensor,
        trans_b: bool,
    ) -> ComputeResult<DenseTensor> {
        if a.storage_format() == StorageFormat::Dense(ScalarDType::F32)
            && b.storage_format() == StorageFormat::Dense(ScalarDType::F32)
            && a.rank() == 2
            && b.rank() == 2
        {
            let (m, k) = (a.dims()[0], a.dims()[1]);
            let (n, kb) = if trans_b { (b.dims()[0], b.dims()[1]) } else { (b.dims()[1], b.dims()[0]) };
            if k != kb {
                return Err(ComputeError::InvalidArgument("matmul K mismatch"));
            }
            let mut out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::F32)?;
            if let Some(cpu) = ctx.cpu_device() {
                cpu_matmul_f32(cpu, a, b, trans_b, &mut out)?;
                return Ok(out);
            }
        }
        cpu_matmul_typed(ctx, a, b, trans_b)
    }
    fn reduce_axis_typed(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        dim: usize,
        keepdim: bool,
        is_mean: bool,
    ) -> ComputeResult<DenseTensor> {
        if x.storage_format() == StorageFormat::Dense(ScalarDType::F32) {
            let xd = x.dims();
            let mut out_dims = Vec::new();
            for i in 0..x.rank() {
                if i == dim {
                    if keepdim { out_dims.push(1i64); }
                } else {
                    out_dims.push(xd[i] as i64);
                }
            }
            if out_dims.is_empty() { out_dims.push(1); }
            let outer: usize = xd[..dim].iter().product::<usize>().max(1);
            let dim_size = xd[dim];
            let inner: usize = xd[dim + 1..x.rank()].iter().product::<usize>().max(1);
            let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
            cpu_reduce_sum_mean_f32(x, outer, dim_size, inner, is_mean, &mut out)?;
            return Ok(out);
        }
        cpu_reduce_axis_typed(ctx, x, dim, keepdim, is_mean)
    }
    fn quant_matmul(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        w_quant: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        cpu_quant_matmul(ctx, x, w_quant)
    }
}

// ============================================================================
// Built-in Plugin #2: CudaBackend (Native Multi-DType + Tensor Core + Fused FP4/NF4/HQQ + Tier-3 Fallback)
// ============================================================================

pub struct CudaBackend;

impl ComputeBackend for CudaBackend {
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::CUDA
    }
    fn name(&self) -> &'static str {
        "synop-cuda-builtin"
    }
    fn capabilities(&self) -> BackendCapabilities {
        let mut dt_mask = 0u64;
        for dt in [
            ScalarDType::Bool,
            ScalarDType::U8,
            ScalarDType::I8,
            ScalarDType::U16,
            ScalarDType::I16,
            ScalarDType::U32,
            ScalarDType::I32,
            ScalarDType::U64,
            ScalarDType::I64,
            ScalarDType::F16,
            ScalarDType::BF16,
            ScalarDType::F32,
            ScalarDType::F64,
        ] {
            dt_mask |= BackendCapabilities::dtype_bit(dt);
        }
        BackendCapabilities {
            native_dtypes: dt_mask,
            native_quants: 0b11111, // NVFP4, MXFP4, NF4, BnbFp4, HqqInt4 native GPU fused
            supports_graph_capture: true,
            supports_mixed_f32_accum: true,
            supports_tensor_cores: true,
        }
    }
    fn domain_dispatch_mode(&self) -> DomainDispatchMode {
        DomainDispatchMode::NativeCuda
    }
    fn cast_dense(
        &self,
        ctx: &ComputeContext,
        src: &DenseTensor,
        target: ScalarDType,
    ) -> ComputeResult<DenseTensor> {
        if let Some(native) = cuda_cast_dense(ctx, src, target)? {
            return Ok(native);
        }
        // Tier-3 universal cast bridge for F128, C32/C64/C128/C256, I128/U128, 9x FP8, QInt*
        let cpu = shared_cpu_bridge_ctx()?;
        let sh = src.to_device(ctx, &cpu)?;
        let oh = cpu_cast_dense(&cpu, &sh, target)?;
        oh.to_device(&cpu, ctx)
    }
    fn binary_broadcast_typed(
        &self,
        ctx: &ComputeContext,
        a: &DenseTensor,
        b: &DenseTensor,
        op: BinaryBroadcastOp,
    ) -> ComputeResult<DenseTensor> {
        let dt = promote_dtypes(a.dtype(), b.dtype())?;
        let ap = if a.dtype() == dt { a.clone() } else { self.cast_dense(ctx, a, dt)? };
        let bp = if b.dtype() == dt { b.clone() } else { self.cast_dense(ctx, b, dt)? };
        let plan = BroadcastPlan::compute(&ap.dims()[..ap.rank()], &bp.dims()[..bp.rank()])?;
        if dt == ScalarDType::F32 {
            let mut out = DenseTensor::allocate(ctx, &plan.out_dims, ScalarDType::F32)?;
            cuda_binary_bcast_fwd_f32(ctx, &ap, &bp, &plan, op, &mut out)?;
            return Ok(out);
        }
        if let Some(native) = cuda_binary_broadcast_typed(ctx, &ap, &bp, &plan, op)? {
            return Ok(native);
        }
        // Tier-3 fallback (F128, Complex, I128/U128, FP8)
        let cpu = shared_cpu_bridge_ctx()?;
        let ah = ap.to_device(ctx, &cpu)?;
        let bh = bp.to_device(ctx, &cpu)?;
        let oh = cpu_binary_broadcast_typed(&cpu, &ah, &bh, op)?;
        oh.to_device(&cpu, ctx)
    }
    fn matmul_typed(
        &self,
        ctx: &ComputeContext,
        a: &DenseTensor,
        b: &DenseTensor,
        trans_b: bool,
    ) -> ComputeResult<DenseTensor> {
        let dt = promote_dtypes(a.dtype(), b.dtype())?;
        let ap = if a.dtype() == dt { a.clone() } else { self.cast_dense(ctx, a, dt)? };
        let bp = if b.dtype() == dt { b.clone() } else { self.cast_dense(ctx, b, dt)? };
        if dt == ScalarDType::F32 && ap.rank() == 2 && bp.rank() == 2 {
            let (m, k) = (ap.dims()[0], ap.dims()[1]);
            let (n, kb) = if trans_b { (bp.dims()[0], bp.dims()[1]) } else { (bp.dims()[1], bp.dims()[0]) };
            if k != kb {
                return Err(ComputeError::InvalidArgument("matmul K mismatch"));
            }
            let mut out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::F32)?;
            cuda_matmul_f32(ctx, &ap, &bp, trans_b, &mut out)?;
            return Ok(out);
        }
        if let Some(native) = cuda_matmul_typed(ctx, &ap, &bp, trans_b)? {
            return Ok(native);
        }
        let cpu = shared_cpu_bridge_ctx()?;
        let ah = ap.to_device(ctx, &cpu)?;
        let bh = bp.to_device(ctx, &cpu)?;
        let oh = cpu_matmul_typed(&cpu, &ah, &bh, trans_b)?;
        oh.to_device(&cpu, ctx)
    }
    fn reduce_axis_typed(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        dim: usize,
        keepdim: bool,
        is_mean: bool,
    ) -> ComputeResult<DenseTensor> {
        if x.dtype() == ScalarDType::F32 {
            let xd = x.dims();
            let mut out_dims = Vec::new();
            for i in 0..x.rank() {
                if i == dim {
                    if keepdim { out_dims.push(1i64); }
                } else {
                    out_dims.push(xd[i] as i64);
                }
            }
            if out_dims.is_empty() { out_dims.push(1); }
            let outer: usize = xd[..dim].iter().product::<usize>().max(1);
            let dim_size = xd[dim];
            let inner: usize = xd[dim + 1..x.rank()].iter().product::<usize>().max(1);
            let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
            cuda_reduce_sum_mean_f32(ctx, x, outer, dim_size, inner, is_mean, &mut out)?;
            return Ok(out);
        }
        if let Some(native) = cuda_reduce_axis_typed(ctx, x, dim, keepdim, is_mean)? {
            return Ok(native);
        }
        let cpu = shared_cpu_bridge_ctx()?;
        let xh = x.to_device(ctx, &cpu)?;
        let oh = cpu_reduce_axis_typed(&cpu, &xh, dim, keepdim, is_mean)?;
        oh.to_device(&cpu, ctx)
    }
    fn quant_matmul(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        w_quant: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        if let Some(native) = cuda_quant_matmul_f32_native(ctx, x, w_quant)? {
            return Ok(native);
        }
        // Tier-3 universal bridge for all 26 QuantSchemes + FP4_E2M1_X2
        let cpu = shared_cpu_bridge_ctx()?;
        let xh = x.to_device(ctx, &cpu)?;
        let wh = w_quant.to_device(ctx, &cpu)?;
        let oh = cpu_quant_matmul(&cpu, &xh, &wh)?;
        oh.to_device(&cpu, ctx)
    }
}

// ============================================================================
// Global Pluggable `BackendRegistry` (OnceLock + RwLock, Zero External Crates)
// ============================================================================

pub struct BackendRegistry {
    backends: RwLock<HashMap<DeviceKind, Arc<dyn ComputeBackend>>>,
}

impl BackendRegistry {
    /// Returns the process-global [`BackendRegistry`], pre-populated with equal built-in plugins
    /// ([`CpuBackend`] and [`CudaBackend`]). External backends register via [`Self::register`].
    pub fn global() -> &'static Self {
        static REGISTRY: OnceLock<BackendRegistry> = OnceLock::new();
        REGISTRY.get_or_init(|| {
            let mut map: HashMap<DeviceKind, Arc<dyn ComputeBackend>> = HashMap::new();
            map.insert(DeviceKind::CPU, Arc::new(CpuBackend));
            map.insert(DeviceKind::CUDA, Arc::new(CudaBackend));
            BackendRegistry {
                backends: RwLock::new(map),
            }
        })
    }

    /// Registers (or replaces) a [`ComputeBackend`] plugin for `backend.device_kind()`.
    pub fn register(&self, backend: Arc<dyn ComputeBackend>) -> ComputeResult<()> {
        let kind = backend.device_kind();
        let mut guard = self
            .backends
            .write()
            .map_err(|_| ComputeError::InvalidArgument("BackendRegistry write lock poisoned"))?;
        guard.insert(kind, backend);
        Ok(())
    }

    /// Removes a previously registered backend plugin.
    pub fn unregister(&self, kind: DeviceKind) -> Option<Arc<dyn ComputeBackend>> {
        self.backends.write().ok()?.remove(&kind)
    }

    /// Resolves the active [`ComputeBackend`] for `kind`.
    pub fn get(&self, kind: DeviceKind) -> ComputeResult<Arc<dyn ComputeBackend>> {
        let guard = self
            .backends
            .read()
            .map_err(|_| ComputeError::InvalidArgument("BackendRegistry read lock poisoned"))?;
        guard
            .get(&kind)
            .cloned()
            .ok_or(ComputeError::InvalidArgument(
                "no ComputeBackend registered in BackendRegistry for this DeviceKind",
            ))
    }

    /// Lists all currently registered `DeviceKind`s.
    pub fn registered_kinds(&self) -> Vec<DeviceKind> {
        self.backends
            .read()
            .map(|g| g.keys().copied().collect())
            .unwrap_or_default()
    }
}

/// Resolves the [`DomainDispatchMode`] for `ctx` via [`BackendRegistry`] (zero hardcoded `DeviceKind::CUDA`).
#[inline]
pub fn resolve_dispatch_mode(ctx: &ComputeContext) -> ComputeResult<DomainDispatchMode> {
    Ok(BackendRegistry::global().get(ctx.device_kind())?.domain_dispatch_mode())
}

/// Public polymorphic multi-DType quantized matmul `Y[M, N] = X[M, K] @ W_q[N, K]^T` routed through [`BackendRegistry`].
pub fn quant_matmul(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_quant: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    BackendRegistry::global()
        .get(ctx.device_kind())?
        .quant_matmul(ctx, x, w_quant)
}

/// Public polymorphic multi-DType 2D matmul across ALL 33 `ScalarDType`s routed through [`BackendRegistry`].
pub fn matmul_typed(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    trans_b: bool,
) -> ComputeResult<DenseTensor> {
    BackendRegistry::global()
        .get(ctx.device_kind())?
        .matmul_typed(ctx, a, b, trans_b)
}
