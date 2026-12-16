//! L1 `ComputeContext` & `DenseTensor`:
//! Device-agnostic tensor storage backed by `CachingAllocator` + `synop-opschema` `TensorMetaSpec`
//! with an open `TypeId`-keyed `ServiceMap` (zero vendor-locked struct fields) and unified multi-IR
//! compiled kernel cache.

use core::any::{Any, TypeId};
use core::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use synop_dtype::{
    cast_dense_bytes, decode_fp4_e2m1_x2, encode_fp4_e2m1_x2, validate_slice_f32,
    validate_slice_f64, CustomQuantId, CustomQuantRegistry, NonFiniteError, QuantBlockRegistry,
    QuantScheme, RoundingMode, ScalarDType, ScalarElement, StorageFormat,
};
use synop_hal::{
    CompiledKernel, CopyEndpoint, CpuDevice, CudaBlasService, CudaDevice, CudaFftService,
    DeviceBuffer, DeviceHandle, DeviceKind, ExecutionContext, ExecutionStream, HalError,
    HardwareDevice, KernelSpec, StreamLeaseKind, StreamPriority,
};
use synop_opschema::{LayoutContract, OpSchemaError, TensorMetaSpec, TensorShapeSpec};

use crate::allocator::{CachingAllocator, PooledBuffer};

/// Unified L1 compute error combining schema validation (`synop-opschema`), hardware (`synop-hal`),
/// and IEEE-754 finite-value invariants (`synop-dtype::NonFiniteError`).
#[derive(Debug)]
pub enum ComputeError {
    Schema(OpSchemaError),
    Hal(HalError),
    InvalidArgument(&'static str),
    NonFinite {
        op: &'static str,
        index: usize,
        kind: NonFiniteError,
    },
}

impl From<OpSchemaError> for ComputeError {
    fn from(e: OpSchemaError) -> Self {
        Self::Schema(e)
    }
}

impl From<HalError> for ComputeError {
    fn from(e: HalError) -> Self {
        Self::Hal(e)
    }
}

impl core::fmt::Display for ComputeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Schema(e) => write!(f, "schema error: {e}"),
            Self::Hal(e) => write!(f, "hal error: {e:?}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::NonFinite { op, index, kind } => {
                write!(f, "non-finite value in {op} at index {index}: {kind}")
            }
        }
    }
}

impl std::error::Error for ComputeError {}

pub type ComputeResult<T> = Result<T, ComputeError>;

/// Policy controlling whether numerical ops enforce strict finite-value invariants
/// (rejecting `NaN` / `±Inf` at guarded boundaries).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FiniteGuardPolicy {
    /// Reject any `NaN` or `±Inf` values at guarded boundaries (default).
    #[default]
    StrictFinite = 0,
    /// Permit non-finite IEEE-754 values (e.g., masked `-Inf` logits or overflow testing).
    AllowNonFinite = 1,
}

impl FiniteGuardPolicy {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::AllowNonFinite,
            _ => Self::StrictFinite,
        }
    }
}

fn f32_slice_to_ne_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn f32_vec_from_ne_bytes(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        out.push(f32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
    }
    out
}

fn u16_slice_to_ne_bytes(data: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &v in data {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn u16_vec_from_ne_bytes(bytes: &[u8]) -> Vec<u16> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.chunks_exact(2) {
        out.push(u16::from_ne_bytes([c[0], c[1]]));
    }
    out
}

fn u32_slice_to_ne_bytes(data: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn u32_vec_from_ne_bytes(bytes: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        out.push(u32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
    }
    out
}

/// Per-device execution context owning stream, caching block allocator, open `TypeId`-keyed
/// `ServiceMap` (zero vendor-specific fields!), and unified multi-IR kernel cache.
/// Immutable snapshot of a [`DeviceNumericStatus`] 4-byte latch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NumericStatusSnapshot {
    pub raw_bits: u32,
    pub has_nan: bool,
    pub has_pos_inf: bool,
    pub has_neg_inf: bool,
    pub first_op_tag: u32,
}

impl NumericStatusSnapshot {
    #[inline]
    pub const fn is_clean(self) -> bool {
        self.raw_bits == 0
    }

    /// Classifies the highest-priority recorded non-finite fault (`NaN` > `+Inf` > `-Inf`).
    #[inline]
    pub const fn primary_error(self) -> Option<NonFiniteError> {
        if self.has_nan {
            Some(NonFiniteError::Nan)
        } else if self.has_pos_inf {
            Some(NonFiniteError::PosInfinity)
        } else if self.has_neg_inf {
            Some(NonFiniteError::NegInfinity)
        } else {
            None
        }
    }
}

/// Zero-sync 4-byte lock-free numeric status latch (`AtomicU32`) for CPU/GPU step boundaries.
///
/// Bit layout (identical on CPU host atomic and GPU `atomicOr` 4-byte device flag):
/// - Bit 31 (`0x8000_0000`): `FLAG_NAN`
/// - Bit 30 (`0x4000_0000`): `FLAG_POS_INF`
/// - Bit 29 (`0x2000_0000`): `FLAG_NEG_INF`
/// - Bits 0..=28 (`0x1FFF_FFFF`): first offending `op_tag` / `OpCode`
///
/// Hot kernels latch faults with a single relaxed atomic write (zero host/device sync),
/// and step boundaries (`VerifiedGrads`, `Optimizer::step_verified`, `GradScaler`) inspect
/// and reset the latch once per step via [`Self::check_and_clear`].
#[derive(Debug, Default)]
pub struct DeviceNumericStatus {
    bits: AtomicU32,
}

impl DeviceNumericStatus {
    pub const FLAG_NAN: u32 = 1u32 << 31;
    pub const FLAG_POS_INF: u32 = 1u32 << 30;
    pub const FLAG_NEG_INF: u32 = 1u32 << 29;
    pub const OP_TAG_MASK: u32 = 0x1FFF_FFFFu32;

    #[inline]
    pub const fn new() -> Self {
        Self {
            bits: AtomicU32::new(0),
        }
    }

    #[inline]
    const fn flag_for(kind: NonFiniteError) -> u32 {
        match kind {
            NonFiniteError::Nan => Self::FLAG_NAN,
            NonFiniteError::PosInfinity => Self::FLAG_POS_INF,
            NonFiniteError::NegInfinity => Self::FLAG_NEG_INF,
        }
    }

    /// Lock-free latch of a non-finite fault. Preserves the first non-zero `op_tag` while
    /// accumulating all observed fault-kind flags (`NaN`, `+Inf`, `-Inf`).
    #[inline]
    pub fn record(&self, op_tag: u32, kind: NonFiniteError) {
        let flag = Self::flag_for(kind);
        let tag = op_tag & Self::OP_TAG_MASK;
        let mut cur = self.bits.load(Ordering::Relaxed);
        loop {
            let next_tag = if (cur & Self::OP_TAG_MASK) != 0 {
                cur & Self::OP_TAG_MASK
            } else {
                tag
            };
            let next = (cur & !Self::OP_TAG_MASK) | flag | next_tag;
            if next == cur {
                return;
            }
            match self
                .bits
                .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
            {
                Ok(_) => return,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Checks a single `f32`, latching any non-finite fault. Returns `true` if finite.
    #[inline]
    pub fn record_f32(&self, op_tag: u32, v: f32) -> bool {
        if let Some(kind) = NonFiniteError::classify_f32(v) {
            self.record(op_tag, kind);
            return false;
        }
        true
    }

    /// Scans a slice of `f32`, latching the first non-finite fault. Returns `true` if all finite.
    #[inline]
    pub fn record_slice_f32(&self, op_tag: u32, data: &[f32]) -> bool {
        if let Err((_, kind)) = validate_slice_f32(data) {
            self.record(op_tag, kind);
            return false;
        }
        true
    }

    #[inline]
    pub fn is_clean(&self) -> bool {
        self.bits.load(Ordering::Acquire) == 0
    }

    #[inline]
    pub fn snapshot(&self) -> NumericStatusSnapshot {
        Self::decode(self.bits.load(Ordering::Acquire))
    }

    #[inline]
    pub fn clear(&self) {
        self.bits.store(0, Ordering::Release);
    }

    /// Atomically reads and clears the status latch. Returns `Err(ComputeError::NonFinite)`
    /// if any non-finite fault was recorded since the last clear.
    #[inline]
    pub fn check_and_clear(&self) -> ComputeResult<()> {
        let raw = self.bits.swap(0, Ordering::AcqRel);
        if raw == 0 {
            return Ok(());
        }
        let snap = Self::decode(raw);
        let kind = snap.primary_error().unwrap_or(NonFiniteError::Nan);
        Err(ComputeError::NonFinite {
            op: "DeviceNumericStatus",
            index: snap.first_op_tag as usize,
            kind,
        })
    }

    #[inline]
    const fn decode(raw_bits: u32) -> NumericStatusSnapshot {
        NumericStatusSnapshot {
            raw_bits,
            has_nan: (raw_bits & Self::FLAG_NAN) != 0,
            has_pos_inf: (raw_bits & Self::FLAG_POS_INF) != 0,
            has_neg_inf: (raw_bits & Self::FLAG_NEG_INF) != 0,
            first_op_tag: raw_bits & Self::OP_TAG_MASK,
        }
    }
}

pub struct ComputeContext {
    device: Arc<dyn HardwareDevice>,
    /// Immutable construction-time services: 0-lock O(1) `&Arc<T>` access for hot-path BLAS/FFT/Device services.
    init_services: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
    /// Runtime-extensible service map for lazy vendor/OOT services (`CudaSolverHandle`, `RocBlas`, `MetalMps`, OOT).
    dynamic_services: RwLock<HashMap<TypeId, Arc<dyn Any + Send + Sync>>>,
    stream: Arc<dyn ExecutionStream>,
    allocator: Arc<CachingAllocator>,
    exec: ExecutionContext,
    /// Unified multi-IR compiled kernel cache keyed by `(name, format_tag)` (NVRTC, HIPRTC, MSL, SPIR-V, OOT).
    kernel_cache: RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>,
    /// Guard policy controlling finite-value enforcement (`StrictFinite` by default).
    finite_guard: AtomicU8,
    /// Zero-sync 4-byte lock-free non-finite status latch checked at step boundaries.
    numeric_status: DeviceNumericStatus,
}

/// Builder helper for registering immutable construction-time services on [`ComputeContext`].
#[derive(Default)]
pub struct ServiceInitMap {
    inner: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
}

impl ServiceInitMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert<T: Send + Sync + 'static>(&mut self, service: Arc<T>) {
        self.inner.insert(TypeId::of::<T>(), Box::new(service));
    }
}

impl ComputeContext {
    /// Creates a device-agnostic compute context for ANY [`HardwareDevice`] — including
    /// ROCm, Metal, Vulkan, TPU, NPU, or external developer OOT custom accelerators (`DeviceKind::Oot`).
    pub fn from_device(dev: Arc<dyn HardwareDevice>) -> ComputeResult<Arc<Self>> {
        Self::from_device_with_services(dev, StreamPriority::Normal, ServiceInitMap::new())
    }

    /// Creates a device-agnostic compute context with pre-registered 0-lock vendor/OOT services.
    pub fn from_device_with_services(
        dev: Arc<dyn HardwareDevice>,
        priority: StreamPriority,
        services: ServiceInitMap,
    ) -> ComputeResult<Arc<Self>> {
        let stream = dev.create_stream(priority, StreamLeaseKind::Dedicated, None)?;
        let allocator = CachingAllocator::new(Arc::clone(&dev));
        Ok(Arc::new(Self {
            device: dev,
            init_services: services.inner,
            dynamic_services: RwLock::new(HashMap::new()),
            stream,
            allocator,
            exec: ExecutionContext::DEFAULT,
            kernel_cache: RwLock::new(HashMap::new()),
            finite_guard: AtomicU8::new(FiniteGuardPolicy::StrictFinite as u8),
            numeric_status: DeviceNumericStatus::new(),
        }))
    }

    /// Creates a CPU compute context with an explicit thread count (`044` work-stealing pool).
    pub fn cpu(num_threads: usize) -> ComputeResult<Arc<Self>> {
        let cpu = CpuDevice::with_threads(0, num_threads);
        let dev: Arc<dyn HardwareDevice> = Arc::clone(&cpu) as Arc<dyn HardwareDevice>;
        let mut services = ServiceInitMap::new();
        services.insert(cpu);
        Self::from_device_with_services(dev, StreamPriority::Normal, services)
    }

    /// Creates a CUDA GPU compute context with a lightweight cuBLASLt workspace (default 2 MiB)
    /// and a cached `CudaFftService` (`libcufft.so.11`), stored inside the open `ServiceMap`.
    pub fn cuda(cuda_dev: Arc<CudaDevice>, blas_workspace_bytes: usize) -> ComputeResult<Arc<Self>> {
        let cuda_blas = CudaBlasService::new(&cuda_dev, blas_workspace_bytes)?;
        let cuda_fft = CudaFftService::new(&cuda_dev).ok().flatten();
        let dev: Arc<dyn HardwareDevice> = Arc::clone(&cuda_dev) as Arc<dyn HardwareDevice>;
        let mut services = ServiceInitMap::new();
        services.insert(cuda_dev);
        if let Some(blas) = cuda_blas {
            services.insert(blas);
        }
        if let Some(fft) = cuda_fft {
            services.insert(fft);
        }
        Self::from_device_with_services(dev, StreamPriority::High, services)
    }

    pub fn device(&self) -> &Arc<dyn HardwareDevice> {
        &self.device
    }

    pub fn device_handle(&self) -> DeviceHandle {
        self.device.handle()
    }

    pub fn device_kind(&self) -> DeviceKind {
        self.device.handle().kind
    }

    /// Zero-lock O(1) lookup of an immutable construction-time service by concrete type `T`.
    #[inline]
    pub fn service_ref<T: Send + Sync + 'static>(&self) -> Option<&Arc<T>> {
        self.init_services
            .get(&TypeId::of::<T>())
            .and_then(|b| b.downcast_ref::<Arc<T>>())
    }

    /// Looks up a service by concrete type `T` across both construction-time and dynamic services.
    pub fn service<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        if let Some(s) = self.service_ref::<T>() {
            return Some(Arc::clone(s));
        }
        self.dynamic_services
            .read()
            .expect("dynamic_services poisoned")
            .get(&TypeId::of::<T>())
            .and_then(|a| Arc::clone(a).downcast::<T>().ok())
    }

    /// Registers or replaces a runtime-extensible service on this context (zero vendor coupling!).
    pub fn register_service<T: Send + Sync + 'static>(&self, service: Arc<T>) {
        self.dynamic_services
            .write()
            .expect("dynamic_services poisoned")
            .insert(TypeId::of::<T>(), service);
    }

    /// Returns an existing service `T` or lazily initializes and caches it once on this context.
    pub fn get_or_init_service<T, F>(&self, init: F) -> ComputeResult<Arc<T>>
    where
        T: Send + Sync + 'static,
        F: FnOnce(&ComputeContext) -> ComputeResult<Arc<T>>,
    {
        if let Some(hit) = self.service::<T>() {
            return Ok(hit);
        }
        let created = init(self)?;
        let mut guard = self
            .dynamic_services
            .write()
            .expect("dynamic_services poisoned");
        let entry = guard
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Arc::clone(&created) as Arc<dyn Any + Send + Sync>);
        Ok(Arc::clone(entry)
            .downcast::<T>()
            .expect("TypeId mismatch in dynamic_services"))
    }

    #[inline]
    pub fn cpu_device(&self) -> Option<&Arc<CpuDevice>> {
        self.service_ref::<CpuDevice>()
    }

    #[inline]
    pub fn require_cpu_device(&self) -> ComputeResult<&Arc<CpuDevice>> {
        self.cpu_device()
            .ok_or(ComputeError::InvalidArgument("expected CPU compute context"))
    }

    #[inline]
    pub fn cuda_device(&self) -> Option<&Arc<CudaDevice>> {
        self.service_ref::<CudaDevice>()
    }

    #[inline]
    pub fn require_cuda_device(&self) -> ComputeResult<&Arc<CudaDevice>> {
        self.cuda_device()
            .ok_or(ComputeError::InvalidArgument("expected CUDA compute context"))
    }

    #[inline]
    pub fn cuda_blas(&self) -> Option<&Arc<CudaBlasService>> {
        self.service_ref::<CudaBlasService>()
    }

    #[inline]
    pub fn cuda_fft(&self) -> Option<&Arc<CudaFftService>> {
        self.service_ref::<CudaFftService>()
    }

    pub fn stream(&self) -> &Arc<dyn ExecutionStream> {
        &self.stream
    }

    pub fn allocator(&self) -> &Arc<CachingAllocator> {
        &self.allocator
    }

    pub fn exec_ctx(&self) -> ExecutionContext {
        self.exec
    }

    /// Returns the active [`FiniteGuardPolicy`] for this compute context.
    #[inline]
    pub fn finite_guard_policy(&self) -> FiniteGuardPolicy {
        FiniteGuardPolicy::from_u8(self.finite_guard.load(Ordering::Relaxed))
    }

    /// Updates the [`FiniteGuardPolicy`] for this compute context.
    #[inline]
    pub fn set_finite_guard_policy(&self, policy: FiniteGuardPolicy) {
        self.finite_guard.store(policy as u8, Ordering::Relaxed);
    }

    /// Builder-style setter configuring [`FiniteGuardPolicy`] on an `Arc<ComputeContext>`.
    #[inline]
    pub fn with_finite_guard(self: Arc<Self>, policy: FiniteGuardPolicy) -> Arc<Self> {
        self.set_finite_guard_policy(policy);
        self
    }

    /// Returns the zero-sync 4-byte [`DeviceNumericStatus`] latch for this compute context.
    #[inline]
    pub fn numeric_status(&self) -> &DeviceNumericStatus {
        &self.numeric_status
    }

    /// Validates that a scalar `f32` value is finite when [`FiniteGuardPolicy::StrictFinite`] is active.
    #[inline]
    pub fn assert_finite_f32_if_strict(&self, value: f32, op: &'static str) -> ComputeResult<()> {
        if self.finite_guard_policy() == FiniteGuardPolicy::StrictFinite {
            if let Some(kind) = NonFiniteError::classify_f32(value) {
                self.numeric_status.record(0, kind);
                return Err(ComputeError::NonFinite {
                    op,
                    index: 0,
                    kind,
                });
            }
        }
        Ok(())
    }

    pub fn synchronize(&self) -> ComputeResult<()> {
        self.device.synchronize(self.stream.as_ref())?;
        Ok(())
    }

    /// Unified multi-IR kernel cache: compiles `src` for `self.device_kind()` + `format_tag`
    /// (NVRTC, HIPRTC, Metal MSL, SPIR-V, PTX, or OOT binary) once and reuses it across calls.
    pub fn get_or_compile_source(
        &self,
        name: &'static str,
        entry: &'static str,
        format_tag: u8,
        src: &[u8],
    ) -> ComputeResult<Arc<dyn CompiledKernel>> {
        let key = (name, format_tag);
        {
            let guard = self.kernel_cache.read().expect("kernel_cache poisoned");
            if let Some(k) = guard.get(&key) {
                return Ok(Arc::clone(k));
            }
        }
        let spec = KernelSpec::new(name, entry, self.device_kind(), format_tag, src);
        let compiled: Arc<dyn CompiledKernel> = Arc::from(self.device.compile_kernel(&spec)?);
        let mut guard = self.kernel_cache.write().expect("kernel_cache poisoned");
        let entry_ref = guard.entry(key).or_insert_with(|| Arc::clone(&compiled));
        Ok(Arc::clone(entry_ref))
    }

    pub fn get_or_compile_kernel<F>(
        &self,
        key: &'static str,
        build: F,
    ) -> ComputeResult<Arc<dyn CompiledKernel>>
    where
        F: FnOnce(&dyn HardwareDevice) -> HalErrorOrKernel,
    {
        let cache_key = (key, 0u8);
        {
            let guard = self.kernel_cache.read().expect("kernel_cache poisoned");
            if let Some(k) = guard.get(&cache_key) {
                return Ok(Arc::clone(k));
            }
        }
        let compiled: Arc<dyn CompiledKernel> = Arc::from(build(self.device.as_ref())?);
        let mut guard = self.kernel_cache.write().expect("kernel_cache poisoned");
        let entry = guard
            .entry(cache_key)
            .or_insert_with(|| Arc::clone(&compiled));
        Ok(Arc::clone(entry))
    }
}

pub type HalErrorOrKernel = Result<Box<dyn CompiledKernel>, HalError>;

/// Unified multi-DType & `StorageFormat` tensor residing on ANY [`HardwareDevice`] via `PooledBuffer`.
/// Supports all 33 dense [`ScalarDType`]s, all 26 LLM [`QuantScheme`]s (inline & split-scale),
/// `PackedSubByte` (`FP4_E2M1_X2`), and `BitPacked1`.
#[derive(Clone)]
pub struct DenseTensor {
    meta: TensorMetaSpec,
    strides: [i64; 8],
    numel: usize,
    dtype: ScalarDType,
    format: StorageFormat,
    byte_len: usize,
    storage: Arc<PooledBuffer>,
    /// Optional device-resident split scale buffer (`f32` per block or 2×`f32` for HQQ/two-level)
    /// for `BlockQuantized` formats (`NVFP4`, `MXFP4`, `MXFP6`, `MXFP8`, `NF4`, `BnbFp4`, `HQQ`, `AWQ`, `GPTQ`, `BitNet158`).
    quant_scales: Option<Arc<PooledBuffer>>,
    quant_scale_count: usize,
    quant_tensor_scale: Option<f32>,
}

impl DenseTensor {
    pub fn allocate(
        ctx: &ComputeContext,
        dims: &[i64],
        dtype: ScalarDType,
    ) -> ComputeResult<Self> {
        let shape = TensorShapeSpec::from_concrete(dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("shape numel overflow"))? as usize;
        let strides = shape
            .contiguous_strides()
            .ok_or(ComputeError::InvalidArgument("symbolic shape unsupported in eager alloc"))?;
        let elem_bytes = dtype.byte_size();
        let byte_len = numel
            .checked_mul(elem_bytes)
            .ok_or(ComputeError::InvalidArgument("byte_len overflow"))?;
        let storage = ctx.allocator().allocate(byte_len, 256)?;
        Ok(Self {
            meta: TensorMetaSpec::dense(shape, dtype, LayoutContract::Contiguous),
            strides,
            numel,
            dtype,
            format: StorageFormat::Dense(dtype),
            byte_len,
            storage,
            quant_scales: None,
            quant_scale_count: 0,
            quant_tensor_scale: None,
        })
    }

    /// Allocates a tensor for ANY [`StorageFormat`] (`Dense`, `BlockQuantized`, `PackedSubByte`, `BitPacked1`, `CustomFloat`).
    pub fn allocate_format(
        ctx: &ComputeContext,
        dims: &[i64],
        format: StorageFormat,
    ) -> ComputeResult<Self> {
        if let Some(dt) = format.as_dense() {
            return Self::allocate(ctx, dims, dt);
        }
        let shape = TensorShapeSpec::from_concrete(dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("shape numel overflow"))? as usize;
        let strides = shape
            .contiguous_strides()
            .ok_or(ComputeError::InvalidArgument("symbolic shape unsupported"))?;
        let byte_len = format
            .checked_byte_size_runtime(numel as u64)
            .map_err(|_| ComputeError::InvalidArgument("unaligned or overflowing StorageFormat byte size"))?
            as usize;
        let storage = ctx.allocator().allocate(byte_len, 256)?;
        Ok(Self {
            meta: TensorMetaSpec {
                shape,
                format,
                layout: LayoutContract::Contiguous,
            },
            strides,
            numel,
            dtype: ScalarDType::U8,
            format,
            byte_len,
            storage,
            quant_scales: None,
            quant_scale_count: 0,
            quant_tensor_scale: None,
        })
    }

    /// Polymorphic zero-FP32-hardcoding constructor accepting ANY of the 33 [`ScalarElement`] types.
    pub fn from_slice<T: ScalarElement>(
        ctx: &ComputeContext,
        dims: &[i64],
        data: &[T],
    ) -> ComputeResult<Self> {
        let dt = T::DTYPE;
        let t = Self::allocate(ctx, dims, dt)?;
        if data.len() != t.numel {
            return Err(ComputeError::InvalidArgument(
                "host slice length does not match tensor numel",
            ));
        }
        let bsz = dt.byte_size();
        let byte_len = data.len() * bsz;
        if byte_len > 0 {
            let mut raw = vec![0u8; byte_len];
            for (i, &val) in data.iter().enumerate() {
                val.encode_le_bytes(&mut raw[i * bsz..(i + 1) * bsz]);
            }
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&raw, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    /// Polymorphic download to host `Vec<T>` for ANY of the 33 [`ScalarElement`] types.
    pub fn to_vec<T: ScalarElement>(&self, ctx: &ComputeContext) -> ComputeResult<Vec<T>> {
        if self.format != StorageFormat::Dense(T::DTYPE) {
            return Err(ComputeError::InvalidArgument(
                "tensor StorageFormat does not match requested ScalarElement type",
            ));
        }
        let raw = self.to_raw_bytes(ctx)?;
        let bsz = T::DTYPE.byte_size();
        let mut out = Vec::with_capacity(self.numel);
        for i in 0..self.numel {
            out.push(T::decode_le_bytes(&raw[i * bsz..(i + 1) * bsz]));
        }
        Ok(out)
    }

    /// Allocates a zero-initialized dense tensor of ANY of the 33 [`ScalarDType`]s.
    pub fn zeros(ctx: &ComputeContext, dims: &[i64], dtype: ScalarDType) -> ComputeResult<Self> {
        let t = Self::allocate(ctx, dims, dtype)?;
        if t.byte_len > 0 {
            let z = vec![0u8; t.byte_len];
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&z, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                t.byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    /// Allocates a constant-filled dense tensor for ANY [`ScalarElement`] type.
    pub fn full<T: ScalarElement>(
        ctx: &ComputeContext,
        dims: &[i64],
        val: T,
    ) -> ComputeResult<Self> {
        let shape = TensorShapeSpec::from_concrete(dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("full numel overflow"))? as usize;
        let data = vec![val; numel];
        Self::from_slice(ctx, dims, &data)
    }

    /// Uploads raw little-endian bytes for ANY [`StorageFormat`].
    pub fn from_raw_bytes(
        ctx: &ComputeContext,
        dims: &[i64],
        format: StorageFormat,
        bytes: &[u8],
    ) -> ComputeResult<Self> {
        let t = Self::allocate_format(ctx, dims, format)?;
        if bytes.len() != t.byte_len {
            return Err(ComputeError::InvalidArgument(
                "raw byte slice length does not match StorageFormat byte_len",
            ));
        }
        if t.byte_len > 0 {
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(bytes, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                t.byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    /// Uploads raw little-endian bytes plus optional split quantization scales & global tensor scale
    /// for ANY [`StorageFormat`] (`Dense`, `BlockQuantized`, `CustomQuant`, `PackedSubByte`, `BitPacked1`).
    pub fn from_raw_bytes_with_scales(
        ctx: &ComputeContext,
        dims: &[i64],
        format: StorageFormat,
        bytes: &[u8],
        scales: &[f32],
        tensor_scale: Option<f32>,
    ) -> ComputeResult<Self> {
        let mut t = Self::from_raw_bytes(ctx, dims, format, bytes)?;
        if !scales.is_empty() {
            let src_b = f32_slice_to_ne_bytes(scales);
            let sbytes_len = src_b.len();
            let sbuf = ctx.allocator().allocate(sbytes_len, 256)?;
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_b, false),
                CopyEndpoint::device_buf(sbuf.inner_buf(), 0),
                sbytes_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
            t.quant_scales = Some(sbuf);
            t.quant_scale_count = scales.len();
        }
        t.quant_tensor_scale = tensor_scale;
        Ok(t)
    }

    /// Downloads raw payload bytes of this tensor from its device to host.
    pub fn to_raw_bytes(&self, ctx: &ComputeContext) -> ComputeResult<Vec<u8>> {
        let mut out = vec![0u8; self.byte_len];
        if self.byte_len > 0 {
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
                CopyEndpoint::host_slice_mut(&mut out, false),
                self.byte_len,
            )?;
            ctx.synchronize()?;
        }
        Ok(out)
    }

    /// Downloads split quantization scales (if any) to host `Vec<f32>`.
    pub fn quant_scales_to_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<f32>> {
        let Some(ref sbuf) = self.quant_scales else {
            return Ok(Vec::new());
        };
        let byte_len = self.quant_scale_count * 4;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; byte_len];
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(sbuf.inner_buf(), 0),
            CopyEndpoint::host_slice_mut(&mut raw, false),
            byte_len,
        )?;
        ctx.synchronize()?;
        Ok(f32_vec_from_ne_bytes(&raw))
    }

    /// Transfers this tensor (any [`StorageFormat`], including split quant scales) across ANY two devices.
    pub fn to_device(&self, src_ctx: &ComputeContext, dst_ctx: &ComputeContext) -> ComputeResult<Self> {
        let raw = self.to_raw_bytes(src_ctx)?;
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        let mut dst = Self::from_raw_bytes(dst_ctx, &dims_v, self.format, &raw)?;
        if self.quant_scales.is_some() && self.quant_scale_count > 0 {
            let scales = self.quant_scales_to_vec(src_ctx)?;
            let src_b = f32_slice_to_ne_bytes(&scales);
            let sbytes_len = src_b.len();
            let sbuf = dst_ctx.allocator().allocate(sbytes_len, 256)?;
            dst_ctx.device().copy_async(
                dst_ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_b, false),
                CopyEndpoint::device_buf(sbuf.inner_buf(), 0),
                sbytes_len,
            )?;
            if dst_ctx.device_kind() != DeviceKind::CPU {
                dst_ctx.synchronize()?;
            }
            dst.quant_scales = Some(sbuf);
            dst.quant_scale_count = self.quant_scale_count;
            dst.quant_tensor_scale = self.quant_tensor_scale;
        }
        Ok(dst)
    }

    /// Casts a dense tensor to ANY of the 33 [`ScalarDType`]s via `BackendRegistry` (native GPU cast or exact 33×33 bridge).
    pub fn cast(&self, ctx: &ComputeContext, target: ScalarDType) -> ComputeResult<Self> {
        if let StorageFormat::Dense(src_dt) = self.format {
            if src_dt == target {
                return Ok(self.clone());
            }
            return crate::backend::BackendRegistry::global()
                .get(ctx.device_kind())?
                .cast_dense(ctx, self, target);
        }
        self.dequantize(ctx, target)
    }

    /// Quantizes any dense tensor into ANY of the 26 LLM [`QuantScheme`]s (`NVFP4`, `MXFP4`, `MXFP6`, `MXFP8`, `NF4`, `BnbFp4`, `HQQ4/2`, `AWQ`, `GPTQ`, `BitNet158`, all 13 GGUF formats).
    pub fn quantize(&self, ctx: &ComputeContext, scheme: QuantScheme) -> ComputeResult<Self> {
        let f32_vals = self.to_f32_lossy_vec(ctx)?;
        let codec = QuantBlockRegistry::codec(scheme);
        let q_len = codec
            .required_dst_bytes(self.numel)
            .map_err(|_| ComputeError::InvalidArgument("tensor numel not aligned to QuantScheme block_elements"))?;
        let s_len = codec
            .required_scale_f32s(self.numel)
            .map_err(|_| ComputeError::InvalidArgument("scale count error"))?;
        let mut qbuf = vec![0u8; q_len];
        let mut sbuf_host = vec![0.0f32; s_len];
        codec
            .encode_from_f32(&f32_vals, &mut qbuf, &mut sbuf_host, RoundingMode::NearestEven)
            .map_err(|_| ComputeError::InvalidArgument("quantization encode failed"))?;
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        let mut out = Self::from_raw_bytes(ctx, &dims_v, StorageFormat::BlockQuantized(scheme), &qbuf)?;
        if s_len > 0 {
            let src_b = f32_slice_to_ne_bytes(&sbuf_host);
            let sbytes_len = src_b.len();
            let dev_s = ctx.allocator().allocate(sbytes_len, 256)?;
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_b, false),
                CopyEndpoint::device_buf(dev_s.inner_buf(), 0),
                sbytes_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
            out.quant_scales = Some(dev_s);
            out.quant_scale_count = s_len;
            if scheme == QuantScheme::Nvfp4E2M1 {
                let amax = f32_vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                out.quant_tensor_scale = Some(if amax > 0.0 { amax / 6.0 } else { 1.0 });
            }
        }
        Ok(out)
    }

    /// Packs a dense tensor into PyTorch 2.6+ `float4_e2m1fn_x2` (`StorageFormat::fp4_e2m1_x2()`).
    pub fn quantize_fp4_e2m1_x2(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let f32_vals = self.to_f32_lossy_vec(ctx)?;
        if f32_vals.len() % 2 != 0 {
            return Err(ComputeError::InvalidArgument("FP4_E2M1_X2 requires even numel"));
        }
        let mut packed = vec![0u8; f32_vals.len() / 2];
        encode_fp4_e2m1_x2(&f32_vals, &mut packed, RoundingMode::NearestEven)
            .map_err(|_| ComputeError::InvalidArgument("FP4_E2M1_X2 encode failed"))?;
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        Self::from_raw_bytes(ctx, &dims_v, StorageFormat::fp4_e2m1_x2(), &packed)
    }

    /// Quantizes any dense tensor into an externally registered OOT [`CustomQuantId`] format
    /// via Layer 0 [`CustomQuantRegistry`] (zero modifications to core crates required!).
    pub fn quantize_custom(&self, ctx: &ComputeContext, id: CustomQuantId) -> ComputeResult<Self> {
        let entry = CustomQuantRegistry::lookup(id)
            .ok_or(ComputeError::InvalidArgument("unregistered CustomQuantId"))?;
        let f32_vals = self.to_f32_lossy_vec(ctx)?;
        let codec = &entry.codec;
        let q_len = codec
            .required_dst_bytes(self.numel)
            .map_err(|_| ComputeError::InvalidArgument("tensor numel not aligned to CustomQuant block_elements"))?;
        let s_len = codec
            .required_scale_f32s(self.numel)
            .map_err(|_| ComputeError::InvalidArgument("custom quant scale count error"))?;
        let mut qbuf = vec![0u8; q_len];
        let mut sbuf_host = vec![0.0f32; s_len];
        codec
            .encode_from_f32(&f32_vals, &mut qbuf, &mut sbuf_host, RoundingMode::NearestEven)
            .map_err(|_| ComputeError::InvalidArgument("custom quantization encode failed"))?;
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        let mut out = Self::from_raw_bytes(ctx, &dims_v, StorageFormat::CustomQuant(id), &qbuf)?;
        if s_len > 0 {
            let src_b = f32_slice_to_ne_bytes(&sbuf_host);
            let sbytes_len = src_b.len();
            let dev_s = ctx.allocator().allocate(sbytes_len, 256)?;
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_b, false),
                CopyEndpoint::device_buf(dev_s.inner_buf(), 0),
                sbytes_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
            out.quant_scales = Some(dev_s);
            out.quant_scale_count = s_len;
        }
        Ok(out)
    }

    /// Dequantizes ANY `BlockQuantized(QuantScheme)`, `CustomQuant(CustomQuantId)`, or `PackedSubByte(FP4_E2M1)` tensor to ANY dense `ScalarDType`.
    pub fn dequantize(&self, ctx: &ComputeContext, out_dtype: ScalarDType) -> ComputeResult<Self> {
        let dims_v: Vec<i64> = self.dims()[..self.rank()].iter().map(|&d| d as i64).collect();
        let f32_vals = match self.format {
            StorageFormat::Dense(_) => return self.cast(ctx, out_dtype),
            StorageFormat::BlockQuantized(scheme) => {
                let raw = self.to_raw_bytes(ctx)?;
                let scales = self.quant_scales_to_vec(ctx)?;
                let codec = QuantBlockRegistry::codec(scheme);
                let mut dec = vec![0.0f32; self.numel];
                codec
                    .decode_to_f32(&raw, &scales, &mut dec)
                    .map_err(|_| ComputeError::InvalidArgument("quantization decode failed"))?;
                dec
            }
            StorageFormat::CustomQuant(id) => {
                let raw = self.to_raw_bytes(ctx)?;
                let scales = self.quant_scales_to_vec(ctx)?;
                let mut dec = vec![0.0f32; self.numel];
                CustomQuantRegistry::decode_to_f32(id, &raw, &scales, &mut dec)
                    .map_err(|_| ComputeError::InvalidArgument("custom quantization decode failed"))?;
                dec
            }
            StorageFormat::PackedSubByte(_) => {
                let raw = self.to_raw_bytes(ctx)?;
                let mut dec = vec![0.0f32; self.numel];
                decode_fp4_e2m1_x2(&raw, &mut dec)
                    .map_err(|_| ComputeError::InvalidArgument("FP4_E2M1_X2 decode failed"))?;
                dec
            }
            _ => return Err(ComputeError::InvalidArgument("unsupported StorageFormat for dequantize")),
        };
        let f32_t = Self::from_f32_slice(ctx, &dims_v, &f32_vals)?;
        if out_dtype == ScalarDType::F32 {
            Ok(f32_t)
        } else {
            f32_t.cast(ctx, out_dtype)
        }
    }

    /// Downloads ANY dense or quantized tensor as host `Vec<f32>` (converting via `cast_dense_bytes` if non-F32).
    pub fn to_f32_lossy_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<f32>> {
        match self.format {
            StorageFormat::Dense(ScalarDType::F32) => self.to_f32_vec(ctx),
            StorageFormat::Dense(src_dt) => {
                let raw = self.to_raw_bytes(ctx)?;
                let mut dst_bytes = vec![0u8; self.numel * 4];
                cast_dense_bytes(&raw, src_dt, ScalarDType::F32, &mut dst_bytes)
                    .map_err(|_| ComputeError::InvalidArgument("cast_dense_bytes to F32 failed"))?;
                let mut out = Vec::with_capacity(self.numel);
                for c in dst_bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(out)
            }
            _ => self.dequantize(ctx, ScalarDType::F32)?.to_f32_vec(ctx),
        }
    }

    pub fn from_f32_slice(ctx: &ComputeContext, dims: &[i64], data: &[f32]) -> ComputeResult<Self> {
        let t = Self::allocate(ctx, dims, ScalarDType::F32)?;
        if data.len() != t.numel {
            return Err(ComputeError::InvalidArgument(
                "host slice length does not match tensor numel",
            ));
        }
        let byte_len = data.len() * 4;
        if byte_len > 0 {
            let src_bytes = f32_slice_to_ne_bytes(data);
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_bytes, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    /// Constructs a dense `F32` tensor after verifying every element is finite (no `NaN` or `±Inf`).
    pub fn from_f32_slice_finite(
        ctx: &ComputeContext,
        dims: &[i64],
        data: &[f32],
    ) -> ComputeResult<Self> {
        validate_slice_f32(data).map_err(|(index, kind)| ComputeError::NonFinite {
            op: "DenseTensor::from_f32_slice_finite",
            index,
            kind,
        })?;
        Self::from_f32_slice(ctx, dims, data)
    }

    /// Validates that all host-accessible `F32` / `F64` elements of this tensor are finite
    /// (`!is_nan() && !is_infinite()`), returning `Err(ComputeError::NonFinite { op, index, kind })`
    /// on the first offending element.
    pub fn assert_finite(&self, op: &'static str) -> ComputeResult<()> {
        match self.format {
            StorageFormat::Dense(ScalarDType::F32) => {
                if let Ok(vals) = self.as_host_f32() {
                    validate_slice_f32(vals)
                        .map_err(|(index, kind)| ComputeError::NonFinite { op, index, kind })?;
                }
            }
            StorageFormat::Dense(ScalarDType::F64) => {
                if let Ok(bytes) = self.as_host_bytes() {
                    let mut vals = Vec::with_capacity(self.numel);
                    for c in bytes.chunks_exact(8) {
                        vals.push(f64::from_ne_bytes([
                            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                        ]));
                    }
                    validate_slice_f64(&vals)
                        .map_err(|(index, kind)| ComputeError::NonFinite { op, index, kind })?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Runs [`Self::assert_finite`] only when `ctx.finite_guard_policy() == FiniteGuardPolicy::StrictFinite`.
    #[inline]
    pub fn assert_finite_if_strict(&self, ctx: &ComputeContext, op: &'static str) -> ComputeResult<()> {
        if ctx.finite_guard_policy() == FiniteGuardPolicy::StrictFinite {
            if let Err(err) = self.assert_finite(op) {
                if let ComputeError::NonFinite { kind, .. } = err {
                    ctx.numeric_status().record(0, kind);
                }
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn to_f32_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<f32>> {
        if self.dtype != ScalarDType::F32 {
            return Err(ComputeError::InvalidArgument("tensor is not ScalarDType::F32"));
        }
        let byte_len = self.numel * 4;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; byte_len];
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
            CopyEndpoint::host_slice_mut(&mut raw, false),
            byte_len,
        )?;
        ctx.synchronize()?;
        Ok(f32_vec_from_ne_bytes(&raw))
    }

    pub fn zeros_f32(ctx: &ComputeContext, dims: &[i64]) -> ComputeResult<Self> {
        let shape = TensorShapeSpec::from_concrete(dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("zeros numel overflow"))?
            as usize;
        let zeros = vec![0.0f32; numel];
        Self::from_f32_slice(ctx, dims, &zeros)
    }

    pub fn from_bf16_slice(ctx: &ComputeContext, dims: &[i64], data: &[u16]) -> ComputeResult<Self> {
        let t = Self::allocate(ctx, dims, ScalarDType::BF16)?;
        if data.len() != t.numel {
            return Err(ComputeError::InvalidArgument(
                "BF16 slice length does not match tensor numel",
            ));
        }
        let byte_len = data.len() * 2;
        if byte_len > 0 {
            let src_bytes = u16_slice_to_ne_bytes(data);
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_bytes, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    pub fn to_bf16_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<u16>> {
        if self.dtype != ScalarDType::BF16 {
            return Err(ComputeError::InvalidArgument("tensor is not ScalarDType::BF16"));
        }
        let byte_len = self.numel * 2;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; byte_len];
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
            CopyEndpoint::host_slice_mut(&mut raw, false),
            byte_len,
        )?;
        ctx.synchronize()?;
        Ok(u16_vec_from_ne_bytes(&raw))
    }

    pub fn from_u32_slice(ctx: &ComputeContext, dims: &[i64], data: &[u32]) -> ComputeResult<Self> {
        let t = Self::allocate(ctx, dims, ScalarDType::U32)?;
        if data.len() != t.numel {
            return Err(ComputeError::InvalidArgument(
                "U32 slice length does not match tensor numel",
            ));
        }
        let byte_len = data.len() * 4;
        if byte_len > 0 {
            let src_bytes = u32_slice_to_ne_bytes(data);
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(&src_bytes, false),
                CopyEndpoint::device_buf(t.storage.inner_buf(), 0),
                byte_len,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(t)
    }

    pub fn to_u32_vec(&self, ctx: &ComputeContext) -> ComputeResult<Vec<u32>> {
        if self.dtype != ScalarDType::U32 {
            return Err(ComputeError::InvalidArgument("tensor is not ScalarDType::U32"));
        }
        let byte_len = self.numel * 4;
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; byte_len];
        ctx.device().copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(self.storage.inner_buf(), 0),
            CopyEndpoint::host_slice_mut(&mut raw, false),
            byte_len,
        )?;
        ctx.synchronize()?;
        Ok(u32_vec_from_ne_bytes(&raw))
    }

    /// Zero-copy view reshape sharing the exact underlying `Arc<PooledBuffer>`.
    pub fn reshape(&self, new_dims: &[i64]) -> ComputeResult<Self> {
        let shape = TensorShapeSpec::from_concrete(new_dims)?;
        let numel = shape
            .checked_concrete_numel()
            .ok_or(ComputeError::InvalidArgument("reshape numel overflow"))?
            as usize;
        if numel != self.numel {
            return Err(ComputeError::InvalidArgument("reshape numel mismatch"));
        }
        let strides = shape
            .contiguous_strides()
            .ok_or(ComputeError::InvalidArgument("symbolic reshape"))?;
        Ok(Self {
            meta: TensorMetaSpec {
                shape,
                format: self.format,
                layout: self.meta.layout,
            },
            strides,
            numel,
            dtype: self.dtype,
            format: self.format,
            byte_len: self.byte_len,
            storage: Arc::clone(&self.storage),
            quant_scales: self.quant_scales.clone(),
            quant_scale_count: self.quant_scale_count,
            quant_tensor_scale: self.quant_tensor_scale,
        })
    }

    pub const fn meta(&self) -> TensorMetaSpec {
        self.meta
    }

    pub const fn storage_format(&self) -> StorageFormat {
        self.format
    }

    pub const fn is_dense(&self) -> bool {
        self.format.as_dense().is_some()
    }

    pub const fn quant_scheme(&self) -> Option<QuantScheme> {
        self.format.as_quant_scheme()
    }

    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn quant_scales_buf(&self) -> Option<&dyn DeviceBuffer> {
        self.quant_scales.as_ref().map(|b| b.inner_buf())
    }

    pub const fn quant_scale_count(&self) -> usize {
        self.quant_scale_count
    }

    pub const fn quant_tensor_scale(&self) -> Option<f32> {
        self.quant_tensor_scale
    }

    pub fn as_host_bytes(&self) -> ComputeResult<&[u8]> {
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?;
        Ok(&bytes[..self.byte_len])
    }

    pub(crate) fn as_host_bytes_mut(&mut self) -> ComputeResult<&mut [u8]> {
        let len = self.byte_len;
        let host_len = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?
            .len();
        if host_len < len {
            return Err(ComputeError::InvalidArgument(
                "host buffer shorter than tensor byte_len",
            ));
        }
        if len == 0 {
            return Ok(&mut []);
        }
        let ptr = self.storage.raw_ptr() as *mut u8;
        if ptr.is_null() {
            return Err(ComputeError::InvalidArgument(
                "host buffer returned null pointer for non-empty tensor",
            ));
        }
        // SAFETY: `self.storage.as_host_slice()` verified the underlying CPU/UMA buffer is valid
        // host memory of at least `len` bytes, `ptr` is non-null, and `as_host_bytes_mut` is
        // crate-internal to kernels holding exclusive `&mut DenseTensor` write access for the
        // lifetime of the returned borrow.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    pub const fn shape(&self) -> TensorShapeSpec {
        self.meta.shape
    }

    pub fn dims(&self) -> [usize; 8] {
        let mut d = [0usize; 8];
        for i in 0..(self.meta.shape.rank() as usize) {
            d[i] = self.meta.shape.dims[i].as_concrete().unwrap_or(0) as usize;
        }
        d
    }

    pub const fn rank(&self) -> usize {
        self.meta.shape.rank() as usize
    }

    pub const fn strides(&self) -> [i64; 8] {
        self.strides
    }

    pub const fn numel(&self) -> usize {
        self.numel
    }

    pub const fn dtype(&self) -> ScalarDType {
        self.dtype
    }

    pub fn device(&self) -> DeviceHandle {
        self.storage.device()
    }

    pub fn buffer(&self) -> &dyn DeviceBuffer {
        self.storage.inner_buf()
    }

    /// Direct zero-copy `&[f32]` host view when tensor resides on CPU/UMA.
    pub fn as_host_f32(&self) -> ComputeResult<&[f32]> {
        if self.dtype != ScalarDType::F32 {
            return Err(ComputeError::InvalidArgument("expected F32 tensor"));
        }
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?;
        let expected_bytes = self
            .numel
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or(ComputeError::InvalidArgument("f32 byte length overflow"))?;
        if bytes.len() < expected_bytes || bytes.len() % core::mem::size_of::<f32>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for f32 slice",
            ));
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let ptr = bytes.as_ptr();
        if ptr.align_offset(core::mem::align_of::<f32>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer is not 4-byte aligned for f32 slice",
            ));
        }
        // SAFETY: `ptr` comes from a live `&[u8]` slice of at least `self.numel * 4` initialized
        // bytes, `ptr` is verified 4-byte aligned (`align_offset == 0`), `bytes.len() % 4 == 0`,
        // and all bit patterns are valid `f32` values.
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const f32, self.numel) })
    }

    /// Direct zero-copy `&mut [f32]` host view for CPU/UMA output/in-place tensors.
    pub(crate) fn as_host_f32_mut(&mut self) -> ComputeResult<&mut [f32]> {
        if self.dtype != ScalarDType::F32 {
            return Err(ComputeError::InvalidArgument("expected F32 tensor"));
        }
        let numel = self.numel;
        let expected_bytes = numel
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or(ComputeError::InvalidArgument("f32 byte length overflow"))?;
        let host_len = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?
            .len();
        if host_len < expected_bytes || host_len % core::mem::size_of::<f32>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for mutable f32 slice",
            ));
        }
        if numel == 0 {
            return Ok(&mut []);
        }
        let ptr = self.storage.raw_ptr() as *mut u8;
        if ptr.is_null() || ptr.align_offset(core::mem::align_of::<f32>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer pointer is null or not 4-byte aligned for mutable f32 slice",
            ));
        }
        // SAFETY: `self.storage.as_host_slice()` verified valid host memory of at least
        // `numel * 4` bytes with `host_len % 4 == 0`, `ptr` is non-null and 4-byte aligned,
        // every bit pattern is valid `f32`, and crate-internal callers hold `&mut DenseTensor`
        // without concurrent readers during the kernel execution.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, numel) })
    }

    pub fn as_host_u16(&self) -> ComputeResult<&[u16]> {
        if self.dtype != ScalarDType::BF16 {
            return Err(ComputeError::InvalidArgument("expected BF16 tensor"));
        }
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?;
        let expected_bytes = self
            .numel
            .checked_mul(core::mem::size_of::<u16>())
            .ok_or(ComputeError::InvalidArgument("u16 byte length overflow"))?;
        if bytes.len() < expected_bytes || bytes.len() % core::mem::size_of::<u16>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for u16 slice",
            ));
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let ptr = bytes.as_ptr();
        if ptr.align_offset(core::mem::align_of::<u16>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer is not 2-byte aligned for u16 slice",
            ));
        }
        // SAFETY: `ptr` comes from a live `&[u8]` slice of at least `self.numel * 2` initialized
        // bytes, `ptr` is verified 2-byte aligned (`align_offset == 0`), `bytes.len() % 2 == 0`,
        // and all bit patterns are valid `u16` values.
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u16, self.numel) })
    }

    pub(crate) fn as_host_u16_mut(&mut self) -> ComputeResult<&mut [u16]> {
        if self.dtype != ScalarDType::BF16 {
            return Err(ComputeError::InvalidArgument("expected BF16 tensor"));
        }
        let numel = self.numel;
        let expected_bytes = numel
            .checked_mul(core::mem::size_of::<u16>())
            .ok_or(ComputeError::InvalidArgument("u16 byte length overflow"))?;
        let host_len = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?
            .len();
        if host_len < expected_bytes || host_len % core::mem::size_of::<u16>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for mutable u16 slice",
            ));
        }
        if numel == 0 {
            return Ok(&mut []);
        }
        let ptr = self.storage.raw_ptr() as *mut u8;
        if ptr.is_null() || ptr.align_offset(core::mem::align_of::<u16>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer pointer is null or not 2-byte aligned for mutable u16 slice",
            ));
        }
        // SAFETY: `self.storage.as_host_slice()` verified valid host memory of at least
        // `numel * 2` bytes with `host_len % 2 == 0`, `ptr` is non-null and 2-byte aligned,
        // every bit pattern is valid `u16`, and crate-internal callers hold `&mut DenseTensor`
        // without concurrent readers during the kernel execution.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr as *mut u16, numel) })
    }

    pub fn as_host_u32(&self) -> ComputeResult<&[u32]> {
        if self.dtype != ScalarDType::U32 {
            return Err(ComputeError::InvalidArgument("expected U32 tensor"));
        }
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?;
        let expected_bytes = self
            .numel
            .checked_mul(core::mem::size_of::<u32>())
            .ok_or(ComputeError::InvalidArgument("u32 byte length overflow"))?;
        if bytes.len() < expected_bytes || bytes.len() % core::mem::size_of::<u32>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for u32 slice",
            ));
        }
        if self.numel == 0 {
            return Ok(&[]);
        }
        let ptr = bytes.as_ptr();
        if ptr.align_offset(core::mem::align_of::<u32>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer is not 4-byte aligned for u32 slice",
            ));
        }
        // SAFETY: `ptr` comes from a live `&[u8]` slice of at least `self.numel * 4` initialized
        // bytes, `ptr` is verified 4-byte aligned (`align_offset == 0`), `bytes.len() % 4 == 0`,
        // and all bit patterns are valid `u32` values.
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u32, self.numel) })
    }

    pub(crate) fn as_host_u32_mut(&mut self) -> ComputeResult<&mut [u32]> {
        if self.dtype != ScalarDType::U32 {
            return Err(ComputeError::InvalidArgument("expected U32 tensor"));
        }
        let numel = self.numel;
        let expected_bytes = numel
            .checked_mul(core::mem::size_of::<u32>())
            .ok_or(ComputeError::InvalidArgument("u32 byte length overflow"))?;
        let host_len = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("tensor buffer is not host-accessible"))?
            .len();
        if host_len < expected_bytes || host_len % core::mem::size_of::<u32>() != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer byte length invalid for mutable u32 slice",
            ));
        }
        if numel == 0 {
            return Ok(&mut []);
        }
        let ptr = self.storage.raw_ptr() as *mut u8;
        if ptr.is_null() || ptr.align_offset(core::mem::align_of::<u32>()) != 0 {
            return Err(ComputeError::InvalidArgument(
                "host buffer pointer is null or not 4-byte aligned for mutable u32 slice",
            ));
        }
        // SAFETY: `self.storage.as_host_slice()` verified valid host memory of at least
        // `numel * 4` bytes with `host_len % 4 == 0`, `ptr` is non-null and 4-byte aligned,
        // every bit pattern is valid `u32`, and crate-internal callers hold `&mut DenseTensor`
        // without concurrent readers during the kernel execution.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr as *mut u32, numel) })
    }
}

/// Device-resident Weight-Only GGUF `Q4_0` Quantized 2D Matrix (`[out_features, in_features]`),
/// stored as packed 18-byte blocks (32 elements per block) directly in `CachingAllocator` RAM/VRAM.
#[derive(Clone)]
pub struct QuantizedTensorQ4_0 {
    out_features: usize,
    in_features: usize,
    byte_len: usize,
    storage: Arc<PooledBuffer>,
}

impl QuantizedTensorQ4_0 {
    /// Uploads pre-packed GGUF `Q4_0` block bytes onto `ctx`'s device (CPU or CUDA GPU).
    pub fn from_q4_0_bytes(
        ctx: &ComputeContext,
        out_features: usize,
        in_features: usize,
        raw_bytes: &[u8],
    ) -> ComputeResult<Self> {
        if in_features == 0 || in_features % 32 != 0 {
            return Err(ComputeError::InvalidArgument(
                "Q4_0 requires in_features to be a non-zero multiple of 32",
            ));
        }
        let expected_bytes = out_features * (in_features / 32) * 18;
        if raw_bytes.len() != expected_bytes {
            return Err(ComputeError::InvalidArgument(
                "Q4_0 raw byte slice length does not match [out_features, in_features]",
            ));
        }
        let storage = ctx.allocator().allocate(expected_bytes, 256)?;
        if expected_bytes > 0 {
            ctx.device().copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::host_slice(raw_bytes, false),
                CopyEndpoint::device_buf(storage.inner_buf(), 0),
                expected_bytes,
            )?;
            if ctx.device_kind() != DeviceKind::CPU {
                ctx.synchronize()?;
            }
        }
        Ok(Self {
            out_features,
            in_features,
            byte_len: expected_bytes,
            storage,
        })
    }

    /// Quantizes row-major FP32 weights `[out_features, in_features]` into GGUF `Q4_0` blocks
    /// using `synop_dtype::GgufQ4_0Block` and uploads them onto `ctx`'s device.
    pub fn quantize_from_f32(
        ctx: &ComputeContext,
        out_features: usize,
        in_features: usize,
        weights: &[f32],
    ) -> ComputeResult<Self> {
        use synop_dtype::{GgufBlockCodec, GgufQ4_0Block, RoundingMode};
        if in_features == 0 || in_features % 32 != 0 || weights.len() != out_features * in_features {
            return Err(ComputeError::InvalidArgument(
                "Q4_0 quantize_from_f32 invalid shape or length",
            ));
        }
        let blocks_per_row = in_features / 32;
        let mut raw = Vec::with_capacity(out_features * blocks_per_row * 18);
        for (bi, chunk) in weights.chunks_exact(32).enumerate() {
            let blk = GgufQ4_0Block::encode_block(chunk, RoundingMode::NearestEven, bi as u64)
                .map_err(|_| ComputeError::InvalidArgument("Q4_0 block encode failed"))?;
            raw.extend_from_slice(blk.as_bytes());
        }
        Self::from_q4_0_bytes(ctx, out_features, in_features, &raw)
    }

    pub const fn out_features(&self) -> usize {
        self.out_features
    }

    pub const fn in_features(&self) -> usize {
        self.in_features
    }

    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn buffer(&self) -> &dyn DeviceBuffer {
        self.storage.inner_buf()
    }

    pub fn as_host_bytes(&self) -> ComputeResult<&[u8]> {
        let bytes = self
            .storage
            .as_host_slice()
            .ok_or(ComputeError::InvalidArgument("Q4_0 tensor is not host-accessible"))?;
        Ok(&bytes[..self.byte_len])
    }
}
