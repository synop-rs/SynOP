//! Compute error types, numeric finiteness latch, and device-agnostic `ComputeContext`.

use core::any::{Any, TypeId};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use synop_dtype::{validate_slice_f32, NonFiniteError};
use synop_hal::{
    BlasEpilogueService, CompiledKernel, CpuDevice, CudaBlasService, CudaDevice, CudaFftService,
    CudaGraphService, CudaQuantGemvEngine, CudaVmmService, DeviceHandle, DeviceKind,
    ExecutionContext, ExecutionStream, GraphCaptureService, HalError, HardwareDevice, KernelSpec,
    StreamLeaseKind, StreamPriority, enumerate_all_devices,
};
use synop_opschema::OpSchemaError;

use crate::allocator::CachingAllocator;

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

pub(super) fn f32_slice_to_ne_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

pub(super) fn f32_vec_from_ne_bytes(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        out.push(f32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
    }
    out
}

pub(super) fn u16_slice_to_ne_bytes(data: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for &v in data {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

pub(super) fn u16_vec_from_ne_bytes(bytes: &[u8]) -> Vec<u16> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.chunks_exact(2) {
        out.push(u16::from_ne_bytes([c[0], c[1]]));
    }
    out
}

pub(super) fn u32_slice_to_ne_bytes(data: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

pub(super) fn u32_vec_from_ne_bytes(bytes: &[u8]) -> Vec<u32> {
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
    kernel_cache: RwLock<KernelCacheMap>,
    /// Guard policy controlling finite-value enforcement (`StrictFinite` by default).
    finite_guard: AtomicU8,
    /// Lock-free runtime TF32 Tensor Core toggle (`false` = strict IEEE-754 FP32 by default).
    allow_tf32: AtomicBool,
    /// Zero-sync 4-byte lock-free non-finite status latch checked at step boundaries.
    numeric_status: DeviceNumericStatus,
}

type KernelCacheMap = HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>;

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
            allow_tf32: AtomicBool::new(false),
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
        let cuda_graph = CudaGraphService::new(&cuda_dev);
        let dev: Arc<dyn HardwareDevice> = Arc::clone(&cuda_dev) as Arc<dyn HardwareDevice>;
        let mut services = ServiceInitMap::new();
        services.insert(cuda_dev);
        if let Some(blas) = cuda_blas {
            let epi: Arc<dyn BlasEpilogueService> = Arc::clone(&blas) as Arc<dyn BlasEpilogueService>;
            services.insert(Arc::new(epi));
            services.insert(blas);
        }
        if let Some(fft) = cuda_fft {
            services.insert(fft);
        }
        let cap: Arc<dyn GraphCaptureService> =
            Arc::clone(&cuda_graph) as Arc<dyn GraphCaptureService>;
        services.insert(Arc::new(cap));
        services.insert(cuda_graph);
        Self::from_device_with_services(dev, StreamPriority::High, services)
    }

    /// Returns the device-agnostic hardware BLAS epilogue service (`cuBLASLt`, `rocBLASLt`,
    /// `MPSGraph`, etc.) if registered on this context.
    #[inline]
    pub fn blas_epilogue_service(&self) -> Option<&Arc<dyn BlasEpilogueService>> {
        self.service_ref::<Arc<dyn BlasEpilogueService>>()
            .map(|slot| slot.as_ref())
    }

    /// Returns the device-agnostic stream-capture service (`CUDA Graph`, `HIP Graph`,
    /// `Metal CommandBuffer`, etc.) if registered on this context.
    #[inline]
    pub fn graph_capture_service(&self) -> Option<&Arc<dyn GraphCaptureService>> {
        self.service_ref::<Arc<dyn GraphCaptureService>>()
            .map(|slot| slot.as_ref())
    }

    /// Probes every available hardware device across CPU, CUDA, ROCm, Metal, Vulkan, TPU (PJRT),
    /// and dynamically registered OOT/NPU plugins via `synop_hal::enumerate_all_devices`.
    pub fn enumerate_available_devices() -> ComputeResult<Vec<Arc<dyn HardwareDevice>>> {
        Ok(enumerate_all_devices()?)
    }

    /// Opens a device-agnostic [`ComputeContext`] for any [`DeviceHandle`] (CPU, CUDA, ROCm,
    /// Metal, Vulkan, TPU, NPU, WebGPU, or registered OOT plugin) without hardcoding vendor APIs.
    pub fn open(handle: DeviceHandle) -> ComputeResult<Arc<Self>> {
        match handle.kind {
            DeviceKind::CPU => {
                let threads = std::thread::available_parallelism()
                    .map(|n| n.get().min(8))
                    .unwrap_or(1);
                Self::cpu(threads)
            }
            DeviceKind::CUDA => {
                let dev = CudaDevice::open_device(handle.id.0)?;
                Self::cuda(dev, 8 * 1024 * 1024)
            }
            _ => {
                let devices = enumerate_all_devices()?;
                let dev = devices
                    .into_iter()
                    .find(|d| d.handle() == handle)
                    .ok_or(ComputeError::Hal(synop_hal::HalError::DeviceNotFound(handle)))?;
                Self::from_device(dev)
            }
        }
    }

    /// Selects the highest-priority available hardware accelerator automatically (CUDA / ROCm /
    /// Metal / Vulkan / TPU / NPU / OOT plugin), falling back cleanly to CPU when none is present.
    pub fn auto() -> ComputeResult<Arc<Self>> {
        let devices = enumerate_all_devices()?;
        if let Some(accel) = devices.iter().find(|d| d.handle().kind != DeviceKind::CPU) {
            return Self::open(accel.handle());
        }
        Self::open(DeviceHandle::cpu(0))
    }

    /// Lazily initializes and caches the CUDA Virtual Memory Management service (`CudaVmmService`)
    /// when this context targets a CUDA device; returns `Ok(None)` on non-CUDA devices.
    pub fn cuda_vmm_service(&self) -> ComputeResult<Option<Arc<CudaVmmService>>> {
        let Some(cuda_dev) = self.service_ref::<CudaDevice>() else {
            return Ok(None);
        };
        let dev = Arc::clone(cuda_dev);
        let svc = self.get_or_init_service::<CudaVmmService, _>(move |_| Ok(CudaVmmService::new(&dev)?))?;
        Ok(Some(svc))
    }

    /// Lazily compiles (via NVRTC) and caches the fused GPU quantized GEMV engine
    /// (`CudaQuantGemvEngine`: Q4_0, Q4_K, MXFP4, BitNet158) on CUDA devices; returns `Ok(None)`
    /// on non-CUDA devices.
    pub fn cuda_quant_gemv_engine(&self) -> ComputeResult<Option<Arc<CudaQuantGemvEngine>>> {
        let Some(cuda_dev) = self.service_ref::<CudaDevice>() else {
            return Ok(None);
        };
        let dev = Arc::clone(cuda_dev);
        let engine = self.get_or_init_service::<CudaQuantGemvEngine, _>(move |_| {
            Ok(Arc::new(CudaQuantGemvEngine::compile(dev.as_ref())?))
        })?;
        Ok(Some(engine))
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
        self.exec.with_tf32(self.allow_tf32.load(Ordering::Relaxed))
    }

    /// Enables or disables TF32 Tensor Core acceleration for FP32 GEMM/Conv/SDPA on this context.
    #[inline]
    pub fn set_allow_tf32(&self, allow: bool) {
        self.allow_tf32.store(allow, Ordering::Relaxed);
    }

    /// Returns whether TF32 Tensor Core acceleration is currently enabled on this context.
    #[inline]
    pub fn allow_tf32(&self) -> bool {
        self.exec_ctx().allow_tf32()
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
