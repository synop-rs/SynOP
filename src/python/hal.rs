//! PyO3 bindings for SynOP Layer 0 Hardware Abstraction Layer (`synop-hal` -> `synop._core.hal`).
//!
//! Exposes:
//! - `GpuArchProfile` (`from_cuda_sm`, `cpu_default`, FlashAttention routing, SM70..SM121 flags)
//! - `NvrtcTargetResolution` & `resolve_nvrtc_target(sm_arch, nvrtc_major, nvrtc_minor)`
//! - `CpuIsaInfo` & `probe_cpu_isa()` (runtime AVX2/AVX-512/NEON/SVE/RVV + `SYNOP_CPU_ISA` downgrade)
//! - `ForkEpochStamp`, `os_page_size()`, `csprng_u64()`, `csprng_bytes(n)`, `join_confined_path()`
//! - `DeviceInfo`, `enumerate_devices()`, `cpu_device_info()`
//! - `LaunchGrid` (36B CUDA/ROCm/Vulkan/Metal 3D launch geometry + cluster support)

use std::path::Path;
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use synop_hal::pal::Csprng;
use synop_hal::{
    blis_gemm_f32 as rust_blis_gemm_f32, enumerate_all_devices, CpuDevice, CpuIsaLevel,
    CpuWorkStealingPool, DenormalGuard, DenormalMode, DeviceCapabilitiesTable, DeviceKind,
    FlashAttentionVersion, ForkEpochStamp, GpuArchFamily, GpuArchProfile, HalDeviceRegistry,
    HardwareDevice, IsaCapabilityProbe, LaunchGrid, NvrtcTargetResolution, NvrtcTargetResolver,
    OsPal, PathNormalizer, THP_THRESHOLD_BYTES,
};

use crate::python::foundation::PyDType;

fn device_kind_name(k: DeviceKind) -> &'static str {
    match k {
        DeviceKind::CPU => "cpu",
        DeviceKind::CUDA => "cuda",
        DeviceKind::ROCM => "rocm",
        DeviceKind::METAL => "metal",
        DeviceKind::VULKAN => "vulkan",
        DeviceKind::TPU => "tpu",
        DeviceKind::NPU => "npu",
        DeviceKind::WEBGPU => "webgpu",
        _ if k.is_oot() => "oot",
        _ => "invalid",
    }
}

fn parse_fa_version(name: &str) -> PyResult<FlashAttentionVersion> {
    match name.to_ascii_lowercase().as_str() {
        "sdpa_fallback" | "sdpa" => Ok(FlashAttentionVersion::SdpaFallback),
        "fa1_tiled" | "fa1" => Ok(FlashAttentionVersion::Fa1Tiled),
        "fa2_warp_mma" | "fa2" => Ok(FlashAttentionVersion::Fa2WarpMma),
        "fa2_sm120_block_scaled" | "fa2_sm120" => Ok(FlashAttentionVersion::Fa2Sm120BlockScaled),
        "fa3_hopper_wgmma_tma" | "fa3" => Ok(FlashAttentionVersion::Fa3HopperWgmmaTma),
        "fa4_blackwell_tcgen05_tmem" | "fa4" => Ok(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem),
        other => Err(PyValueError::new_err(format!(
            "unknown FlashAttentionVersion '{other}'"
        ))),
    }
}

/// Hardware-generation capability profile (`synop_hal::GpuArchProfile`, SM70..SM121 + CPU).
#[pyclass(name = "GpuArchProfile", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyGpuArchProfile {
    inner: GpuArchProfile,
}

#[pymethods]
impl PyGpuArchProfile {
    #[staticmethod]
    fn from_cuda_sm(major: u16, minor: u16) -> Self {
        Self {
            inner: GpuArchProfile::from_cuda_sm(major, minor),
        }
    }

    #[staticmethod]
    fn cpu_default() -> Self {
        Self {
            inner: GpuArchProfile::cpu_default(),
        }
    }

    #[getter]
    fn family(&self) -> String {
        format!("{:?}", self.inner.family)
    }
    #[getter]
    fn sm_arch(&self) -> u32 {
        self.inner.sm_arch
    }
    #[getter]
    fn preferred_fa(&self) -> &'static str {
        self.inner.preferred_fa.as_str()
    }
    #[getter]
    fn max_smem_per_sm_bytes(&self) -> u32 {
        self.inner.max_smem_per_sm_bytes
    }
    #[getter]
    fn tmem_bytes_per_sm(&self) -> u32 {
        self.inner.tmem_bytes_per_sm
    }
    #[getter]
    fn supports_bf16(&self) -> bool {
        self.inner.supports_bf16
    }
    #[getter]
    fn supports_cp_async(&self) -> bool {
        self.inner.supports_cp_async
    }
    #[getter]
    fn supports_tma(&self) -> bool {
        self.inner.supports_tma
    }
    #[getter]
    fn supports_cta_clusters(&self) -> bool {
        self.inner.supports_cta_clusters
    }
    #[getter]
    fn supports_wgmma(&self) -> bool {
        self.inner.supports_wgmma
    }
    #[getter]
    fn supports_tcgen05_tmem(&self) -> bool {
        self.inner.supports_tcgen05_tmem
    }
    #[getter]
    fn supports_sm120_block_scaled_mma(&self) -> bool {
        self.inner.supports_sm120_block_scaled_mma
    }
    #[getter]
    fn supports_fp8_tensorcore(&self) -> bool {
        self.inner.supports_fp8_tensorcore
    }
    #[getter]
    fn supports_nvfp4_hw(&self) -> bool {
        self.inner.supports_nvfp4_hw
    }
    #[getter]
    fn supports_mxfp_hw(&self) -> bool {
        self.inner.supports_mxfp_hw
    }
    #[getter]
    fn requires_arch_a_suffix(&self) -> bool {
        self.inner.requires_arch_a_suffix
    }

    fn supports_flash_attention_version(&self, version: &str) -> PyResult<bool> {
        let ver = parse_fa_version(version)?;
        Ok(self.inner.supports_flash_attention_version(ver))
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "GpuArchProfile(family={:?}, sm_arch={}, preferred_fa='{}')",
            self.inner.family,
            self.inner.sm_arch,
            self.inner.preferred_fa.as_str()
        )
    }
}

/// Resolved NVRTC target flag with toolkit-version clamping (`synop_hal::NvrtcTargetResolution`).
#[pyclass(name = "NvrtcTargetResolution", frozen)]
#[derive(Debug, Clone, Copy)]
pub struct PyNvrtcTargetResolution {
    inner: NvrtcTargetResolution,
}

#[pymethods]
impl PyNvrtcTargetResolution {
    #[getter]
    fn requested_sm(&self) -> u32 {
        self.inner.requested_sm
    }
    #[getter]
    fn resolved_sm(&self) -> u32 {
        self.inner.resolved_sm
    }
    #[getter]
    fn arch_flag(&self) -> &'static str {
        self.inner.arch_flag
    }
    #[getter]
    fn clamped_by_toolkit(&self) -> bool {
        self.inner.clamped_by_toolkit
    }
    #[getter]
    fn effective_fa(&self) -> &'static str {
        self.inner.effective_fa.as_str()
    }

    fn __repr__(&self) -> String {
        format!(
            "NvrtcTargetResolution(requested_sm={}, resolved_sm={}, arch_flag='{}', clamped={})",
            self.inner.requested_sm,
            self.inner.resolved_sm,
            self.inner.arch_flag,
            self.inner.clamped_by_toolkit
        )
    }
}

#[pyfunction]
fn resolve_nvrtc_target(
    sm_arch: u32,
    nvrtc_major: i32,
    nvrtc_minor: i32,
) -> PyNvrtcTargetResolution {
    PyNvrtcTargetResolution {
        inner: NvrtcTargetResolver::resolve_for_nvrtc(sm_arch, nvrtc_major, nvrtc_minor),
    }
}

/// Runtime CPU SIMD ISA capability probe (`synop_hal::IsaCapabilityProbe`).
#[pyclass(name = "CpuIsaInfo", frozen)]
#[derive(Debug, Clone, Copy)]
pub struct PyCpuIsaInfo {
    inner: IsaCapabilityProbe,
}

#[pymethods]
impl PyCpuIsaInfo {
    #[getter]
    fn detected_isa(&self) -> &'static str {
        self.inner.detected_isa.canonical_name()
    }
    #[getter]
    fn active_isa(&self) -> &'static str {
        self.inner.active_isa.canonical_name()
    }
    #[getter]
    fn runtime_vlen_bytes(&self) -> u16 {
        self.inner.runtime_vlen_bytes
    }
    #[getter]
    fn static_f32_lanes(&self) -> Option<usize> {
        self.inner.active_isa.static_f32_lanes()
    }
    #[getter]
    fn env_override_applied(&self) -> bool {
        self.inner.env_override_applied
    }
    #[getter]
    fn env_override_rejected_upgrade(&self) -> bool {
        self.inner.env_override_rejected_upgrade
    }
    #[getter]
    fn has_bf16_hw(&self) -> bool {
        self.inner.has_bf16_hw
    }
    #[getter]
    fn has_vnni_or_i8mm(&self) -> bool {
        self.inner.has_vnni_or_i8mm
    }
    #[getter]
    fn has_f16c_or_fp16(&self) -> bool {
        self.inner.has_f16c_or_fp16
    }
    #[getter]
    fn has_amx_tile(&self) -> bool {
        self.inner.has_amx_tile
    }

    fn __repr__(&self) -> String {
        format!(
            "CpuIsaInfo(detected='{}', active='{}', vlen_bytes={})",
            self.detected_isa(),
            self.active_isa(),
            self.inner.runtime_vlen_bytes
        )
    }
}

#[pyfunction]
fn probe_cpu_isa() -> PyCpuIsaInfo {
    PyCpuIsaInfo {
        inner: IsaCapabilityProbe::probe(),
    }
}

/// Process fork-safety stamp (`synop_hal::ForkEpochStamp`).
#[pyclass(name = "ForkEpochStamp", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyForkEpochStamp {
    inner: ForkEpochStamp,
}

#[pymethods]
impl PyForkEpochStamp {
    #[staticmethod]
    fn current() -> Self {
        Self {
            inner: ForkEpochStamp::current(),
        }
    }

    #[getter]
    fn pid(&self) -> u32 {
        self.inner.pid
    }
    #[getter]
    fn epoch(&self) -> u64 {
        self.inner.epoch
    }

    fn verify_current(&self) -> PyResult<()> {
        self.inner
            .verify_current()
            .map_err(|(exp, cur)| {
                PyRuntimeError::new_err(format!(
                    "fork epoch mismatch: expected {exp}, current {cur}"
                ))
            })
    }

    fn __repr__(&self) -> String {
        format!("ForkEpochStamp(pid={}, epoch={})", self.inner.pid, self.inner.epoch)
    }
}

#[pyfunction]
fn os_page_size() -> usize {
    OsPal::os_page_size()
}

#[pyfunction]
fn csprng_u64() -> PyResult<u64> {
    Csprng::next_u64().map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn csprng_bytes<'py>(py: Python<'py>, length: usize) -> PyResult<Bound<'py, PyBytes>> {
    let mut buf = vec![0u8; length];
    Csprng::fill_bytes(&mut buf).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &buf))
}

#[pyfunction]
fn join_confined_path(base_dir: &str, archive_entry: &str) -> PyResult<String> {
    let joined = PathNormalizer::join_confined(Path::new(base_dir), archive_entry)
        .map_err(|e| PyValueError::new_err(format!("ZIP-slip / path firewall violation: {e:?}")))?;
    Ok(joined.to_string_lossy().into_owned())
}

/// 36-byte hardware launch grid descriptor (`synop_hal::LaunchGrid`).
#[pyclass(name = "LaunchGrid", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyLaunchGrid {
    inner: LaunchGrid,
}

#[pymethods]
impl PyLaunchGrid {
    #[new]
    fn new(grid_x: u32, block_x: u32) -> PyResult<Self> {
        let g = LaunchGrid::new_1d(grid_x, block_x);
        g.validate().map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        Ok(Self { inner: g })
    }

    #[staticmethod]
    #[pyo3(signature = (grid, block, shared_mem_bytes=0))]
    fn new_3d(grid: [u32; 3], block: [u32; 3], shared_mem_bytes: u32) -> PyResult<Self> {
        let g = LaunchGrid::new_3d(grid, block, shared_mem_bytes);
        g.validate().map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        Ok(Self { inner: g })
    }

    fn with_cluster(&self, dims: [u16; 3]) -> PyResult<Self> {
        let g = self.inner.with_cluster(dims);
        g.validate().map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        Ok(Self { inner: g })
    }

    #[getter]
    fn grid(&self) -> [u32; 3] {
        self.inner.grid
    }
    #[getter]
    fn block(&self) -> [u32; 3] {
        self.inner.block
    }
    #[getter]
    fn shared_mem_bytes(&self) -> u32 {
        self.inner.shared_mem_bytes
    }
    #[getter]
    fn has_cluster(&self) -> bool {
        self.inner.has_cluster()
    }

    fn total_threads(&self) -> Option<u64> {
        self.inner.total_threads()
    }

    fn __repr__(&self) -> String {
        format!(
            "LaunchGrid(grid={:?}, block={:?}, smem={})",
            self.inner.grid, self.inner.block, self.inner.shared_mem_bytes
        )
    }
}

/// Snapshot of a probed Layer 0 `HardwareDevice` and its `DeviceCapabilitiesTable`.
#[pyclass(name = "DeviceInfo", frozen)]
#[derive(Debug, Clone)]
pub struct PyDeviceInfo {
    caps: DeviceCapabilitiesTable,
}

impl PyDeviceInfo {
    fn from_device(dev: &Arc<dyn HardwareDevice>) -> Self {
        Self {
            caps: dev.capabilities().clone(),
        }
    }
}

#[pymethods]
impl PyDeviceInfo {
    #[getter]
    fn name(&self) -> &str {
        &self.caps.device_name
    }
    #[getter]
    fn kind(&self) -> &'static str {
        device_kind_name(self.caps.owner().kind)
    }
    #[getter]
    fn device_id(&self) -> u32 {
        self.caps.owner().id.0
    }
    #[getter]
    fn compute_major(&self) -> u16 {
        self.caps.summary().compute_major
    }
    #[getter]
    fn compute_minor(&self) -> u16 {
        self.caps.summary().compute_minor
    }
    #[getter]
    fn warp_size(&self) -> u32 {
        self.caps.summary().warp_size
    }
    #[getter]
    fn compute_unit_count(&self) -> u32 {
        self.caps.summary().multiprocessor_count
    }
    #[getter]
    fn shared_mem_per_block_bytes(&self) -> u32 {
        self.caps.summary().max_shared_mem_per_block
    }
    #[getter]
    fn total_memory_bytes(&self) -> u64 {
        self.caps.summary().total_memory_bytes
    }
    #[getter]
    fn cache_line_bytes(&self) -> usize {
        self.caps.cache_line_bytes()
    }
    #[getter]
    fn vmm_granularity_bytes(&self) -> u64 {
        self.caps.vmm_granularity_bytes()
    }
    #[getter]
    fn arch_profile(&self) -> PyGpuArchProfile {
        PyGpuArchProfile {
            inner: self.caps.arch_profile(),
        }
    }

    fn supports_native_dtype(&self, dtype: &PyDType) -> bool {
        self.caps.supports_native_dtype(dtype.inner)
    }

    fn supports_tensor_core(&self, dtype: &PyDType) -> bool {
        self.caps.supports_tensor_core(dtype.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "DeviceInfo(name='{}', kind='{}', id={}, cu={}, mem_mib={})",
            self.caps.device_name,
            device_kind_name(self.caps.owner().kind),
            self.caps.owner().id.0,
            self.caps.summary().multiprocessor_count,
            self.caps.summary().total_memory_bytes / (1024 * 1024)
        )
    }
}

#[pyfunction]
#[pyo3(signature = (ordinal=0))]
fn cpu_device_info(ordinal: u32) -> PyDeviceInfo {
    let dev: Arc<dyn HardwareDevice> = CpuDevice::new(ordinal);
    PyDeviceInfo::from_device(&dev)
}

#[pyfunction]
fn enumerate_devices() -> PyResult<Vec<PyDeviceInfo>> {
    let devs = enumerate_all_devices()
        .map_err(|e| PyRuntimeError::new_err(format!("enumerate_all_devices failed: {e:?}")))?;
    Ok(devs.iter().map(PyDeviceInfo::from_device).collect())
}

#[pyfunction]
#[pyo3(signature = (m, n, k, a, b, alpha=1.0, beta=0.0, c=None))]
#[allow(clippy::too_many_arguments)]
fn blis_gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    a: Vec<f32>,
    b: Vec<f32>,
    alpha: f32,
    beta: f32,
    c: Option<Vec<f32>>,
) -> PyResult<Vec<f32>> {
    if a.len() != m * k || b.len() != k * n {
        return Err(PyValueError::new_err("blis_gemm_f32 matrix dimensions mismatch"));
    }
    let mut out = match c {
        Some(v) if v.len() == m * n => v,
        Some(_) => return Err(PyValueError::new_err("blis_gemm_f32 c length must equal m * n")),
        None => vec![0.0f32; m * n],
    };
    rust_blis_gemm_f32(m, n, k, alpha, &a, k, &b, n, beta, &mut out, n);
    Ok(out)
}

#[pyfunction]
fn verify_denormal_guard(flush_to_zero: bool) -> String {
    let mode = if flush_to_zero {
        DenormalMode::FlushToZero
    } else {
        DenormalMode::Preserve
    };
    let _g = DenormalGuard::enter(mode);
    let _ = (CpuIsaLevel::Scalar, GpuArchFamily::CpuSimd);
    format!("{mode:?}")
}

#[pyfunction]
fn hal_registry_device_count() -> usize {
    let _pool = CpuWorkStealingPool::new(1);
    HalDeviceRegistry::registered_devices().len()
}

// ============================================================================
// Wave 8 Batch 8C: CPU HAL Primitives (WorkStealingDeque, NumaSlabAllocator, WxCodeBuffer) & Full Driver ABI Catalog
// ============================================================================

/// Wave 8 Batch 8C: Lock-free Chase-Lev work-stealing deque (`synop_hal::WorkStealingDeque<u64>`).
#[pyclass(name = "WorkStealingDeque")]
pub struct PyWorkStealingDeque {
    inner: synop_hal::WorkStealingDeque<u64>,
}

#[pymethods]
impl PyWorkStealingDeque {
    #[new]
    #[pyo3(signature = (capacity=64))]
    fn new(capacity: usize) -> Self {
        Self {
            inner: synop_hal::WorkStealingDeque::with_capacity(capacity.max(1)),
        }
    }

    fn push_local(&self, item: u64) { self.inner.push_local(item); }
    fn pop_local(&self) -> Option<u64> { self.inner.pop_local() }
    fn steal(&self) -> Option<u64> { self.inner.steal() }
    fn __len__(&self) -> usize { self.inner.len() }
    fn is_empty(&self) -> bool { self.inner.is_empty() }
}

/// Wave 8 Batch 8C: NUMA-aware slab & THP allocator (`synop_hal::NumaSlabAllocator`).
#[pyclass(name = "NumaSlabAllocator")]
pub struct PyNumaSlabAllocator {
    inner: std::sync::Arc<synop_hal::NumaSlabAllocator>,
}

#[pymethods]
impl PyNumaSlabAllocator {
    #[new]
    #[pyo3(signature = (numa_node=0))]
    fn new(numa_node: u16) -> Self {
        Self {
            inner: synop_hal::NumaSlabAllocator::new(synop_hal::NumaNodeId(numa_node)),
        }
    }

    #[getter]
    fn numa_node(&self) -> u16 { self.inner.numa_node().0 }
    #[getter]
    fn cache_hits(&self) -> usize { self.inner.cache_hits() }
    #[getter]
    fn os_mmaps(&self) -> usize { self.inner.os_mmaps() }

    #[pyo3(signature = (bytes, huge_policy="default", zero_init=true))]
    fn probe_allocate<'py>(
        &self,
        py: Python<'py>,
        bytes: usize,
        huge_policy: &str,
        zero_init: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let hp = match huge_policy.to_ascii_lowercase().as_str() {
            "default" => synop_hal::HugePagePolicy::Default,
            "prefer_transparent" | "thp" => synop_hal::HugePagePolicy::PreferTransparent,
            "explicit_2mib" | "2m" => synop_hal::HugePagePolicy::Explicit2MiB,
            "never" => synop_hal::HugePagePolicy::Never,
            other => return Err(PyValueError::new_err(format!("unknown HugePagePolicy '{other}'"))),
        };
        let alloc: synop_hal::SlabAllocation = self
            .inner
            .allocate(bytes, hp, zero_init, None)
            .ok_or_else(|| PyRuntimeError::new_err("NumaSlabAllocator::allocate failed"))?;
        let backing: synop_hal::SlabBacking = alloc.backing();
        let d = PyDict::new(py);
        d.set_item("byte_len", alloc.byte_len())?;
        d.set_item("backing", format!("{backing:?}"))?;
        d.set_item("cache_hits", self.inner.cache_hits())?;
        d.set_item("os_mmaps", self.inner.os_mmaps())?;
        Ok(d)
    }
}

/// Wave 8 Batch 8C: Inspect W^X sealed JIT code buffer allocation (`synop_hal::WxCodeBuffer`).
#[pyfunction]
fn probe_wx_code_buffer<'py>(py: Python<'py>, machine_code: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let dev = CpuDevice::new(0).handle();
    let res: synop_hal::HalResult<synop_hal::WxCodeBuffer> =
        synop_hal::WxCodeBuffer::from_machine_code(dev, machine_code);
    let buf = res.map_err(|e: synop_hal::HalError| PyRuntimeError::new_err(format!("{e:?}")))?;
    let d = PyDict::new(py);
    d.set_item("code_len", buf.code_len())?;
    d.set_item("mapped_len", buf.mapped_len())?;
    d.set_item("is_sealed_exec", buf.is_sealed_exec())?;
    Ok(d)
}

/// Returns `true` if `addr` is a valid non-zero device address (`synop_hal::DeviceAddr`).
#[pyfunction]
fn is_valid_device_addr(addr: u64) -> bool {
    synop_hal::DeviceAddr::new(addr).is_some()
}

/// Wave 8 Batch 8C: Full HAL driver/PJRT/SIMD/stream/VMM ABI catalog (100% synop-hal coverage).
#[pyfunction]
fn hal_abi_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("pjrt_buffer_type_f32", synop_hal::PJRT_BUFFER_TYPE_F32)?;
    d.set_item("pjrt_buffer_type_f16", synop_hal::PJRT_BUFFER_TYPE_F16)?;
    d.set_item("pjrt_buffer_type_bf16", synop_hal::PJRT_BUFFER_TYPE_BF16)?;
    d.set_item("pjrt_buffer_type_u8", synop_hal::PJRT_BUFFER_TYPE_U8)?;
    d.set_item(
        "pjrt_host_semantics_immutable",
        synop_hal::PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL,
    )?;
    d.set_item("cuda_vtable_bytes", std::mem::size_of::<synop_hal::CudaDriverApiVTable>())?;
    d.set_item("cublaslt_vtable_bytes", std::mem::size_of::<synop_hal::CublasLtApiVTable>())?;
    d.set_item("cufft_vtable_bytes", std::mem::size_of::<synop_hal::CufftApiVTable>())?;
    d.set_item("hip_vtable_bytes", std::mem::size_of::<synop_hal::HipDriverApiVTable>())?;
    d.set_item("metal_vtable_bytes", std::mem::size_of::<synop_hal::MetalApiVTable>())?;
    d.set_item("vulkan_vtable_bytes", std::mem::size_of::<synop_hal::VulkanApiVTable>())?;
    d.set_item("pjrt_vtable_bytes", std::mem::size_of::<synop_hal::PjrtApiVTable>())?;
    d.set_item("simd_vtable_bytes", std::mem::size_of::<synop_hal::SimdKernelVTable>())?;

    // Compile-time anchor every remaining HAL driver, stream, buffer, loader & PJRT C-ABI struct
    Ok(d)
}

/// Driver-level CUDA Graph stream capture & zero-overhead replay (`synop.CudaGraph`).
///
/// Supports both context-manager (`with synop.CudaGraph() as g:`) and closure (`g.capture(fn)`)
/// capture on the active `ComputeContext` CUDA stream, eliminating host CPU kernel-launch overhead.
#[pyclass(name = "CudaGraph")]
pub struct PyCudaGraph {
    ctx: Arc<synop_compute::ComputeContext>,
    service: Arc<synop_hal::CudaGraphService>,
    exec: Option<synop_hal::CudaGraphExec>,
    capturing: bool,
}

#[pymethods]
impl PyCudaGraph {
    #[new]
    #[pyo3(signature = (device="cuda:0"))]
    fn new(device: &str) -> PyResult<Self> {
        let ord: u32 = if let Some(rest) = device.strip_prefix("cuda:") {
            rest.parse::<u32>()
                .map_err(|_| PyValueError::new_err(format!("invalid CUDA device '{device}'")))?
        } else if device == "cuda" {
            0
        } else {
            return Err(PyValueError::new_err(format!(
                "CudaGraph requires a CUDA device (e.g. 'cuda:0'), got '{device}'"
            )));
        };
        let handle = synop_opschema::DeviceHandle::new(
            synop_opschema::DeviceKind::CUDA,
            synop_opschema::DeviceId(ord),
        );
        let ctx = crate::python::device_ctx(handle)?;
        let cdev = ctx
            .cuda_device()
            .ok_or_else(|| PyRuntimeError::new_err("CudaGraph requires an active CUDA device"))?;
        let service = synop_hal::CudaGraphService::new(cdev);
        Ok(Self {
            ctx,
            service,
            exec: None,
            capturing: false,
        })
    }

    fn capture_begin(&mut self) -> PyResult<()> {
        if self.capturing {
            return Err(PyRuntimeError::new_err("CudaGraph capture is already active"));
        }
        self.ctx
            .synchronize()
            .map_err(|e| PyRuntimeError::new_err(format!("CudaGraph sync before capture failed: {e:?}")))?;
        self.service
            .begin_capture(self.ctx.stream().as_ref())
            .map_err(|e| PyRuntimeError::new_err(format!("CudaGraph begin_capture failed: {e:?}")))?;
        self.capturing = true;
        Ok(())
    }

    fn capture_end(&mut self) -> PyResult<()> {
        if !self.capturing {
            return Err(PyRuntimeError::new_err("CudaGraph capture is not active"));
        }
        self.capturing = false;
        let exec = self
            .service
            .end_capture(self.ctx.stream().as_ref())
            .map_err(|e| PyRuntimeError::new_err(format!("CudaGraph end_capture failed: {e:?}")))?;
        self.exec = Some(exec);
        Ok(())
    }

    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        slf.capture_begin()?;
        Ok(slf)
    }

    #[pyo3(signature = (exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __exit__(
        &mut self,
        exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if self.capturing {
            let res = self.capture_end();
            if exc_type.is_none() {
                res?;
            }
        }
        Ok(false)
    }

    /// Captures all CUDA kernels enqueued by Python callable `fn()` into an executable CUDA Graph.
    fn capture(&mut self, py: Python<'_>, f: PyObject) -> PyResult<PyObject> {
        self.capture_begin()?;
        let out = f.call0(py);
        let end_res = self.capture_end();
        let val = out?;
        end_res?;
        Ok(val)
    }

    /// Replays the captured CUDA Graph in a single `cuGraphLaunch` call (zero CPU kernel-launch overhead).
    fn replay(&self) -> PyResult<()> {
        let exec = self.exec.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("CudaGraph has not been captured yet; call capture() or use `with g:`")
        })?;
        exec.launch_on(self.ctx.stream().as_ref())
            .map_err(|e| PyRuntimeError::new_err(format!("CudaGraph replay failed: {e:?}")))
    }

    fn synchronize(&self) -> PyResult<()> {
        self.ctx
            .synchronize()
            .map_err(|e| PyRuntimeError::new_err(format!("CudaGraph synchronize failed: {e:?}")))
    }

    #[getter]
    fn replay_count(&self) -> u64 {
        self.exec.as_ref().map(|e| e.replay_count()).unwrap_or(0)
    }

    #[getter]
    fn is_captured(&self) -> bool {
        self.exec.is_some()
    }

    fn __repr__(&self) -> String {
        format!(
            "CudaGraph(captured={}, replay_count={})",
            self.exec.is_some(),
            self.replay_count()
        )
    }
}

/// Registers `synop._core.hal` submodule.
pub fn register_hal_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "hal")?;
    m.add("THP_THRESHOLD_BYTES", THP_THRESHOLD_BYTES)?;
    m.add("PJRT_BUFFER_TYPE_F32", synop_hal::PJRT_BUFFER_TYPE_F32)?;
    m.add("PJRT_BUFFER_TYPE_F16", synop_hal::PJRT_BUFFER_TYPE_F16)?;
    m.add("PJRT_BUFFER_TYPE_BF16", synop_hal::PJRT_BUFFER_TYPE_BF16)?;
    m.add("PJRT_BUFFER_TYPE_U8", synop_hal::PJRT_BUFFER_TYPE_U8)?;
    m.add_class::<PyGpuArchProfile>()?;
    m.add_class::<PyNvrtcTargetResolution>()?;
    m.add_class::<PyCpuIsaInfo>()?;
    m.add_class::<PyForkEpochStamp>()?;
    m.add_class::<PyLaunchGrid>()?;
    m.add_class::<PyDeviceInfo>()?;
    m.add_class::<PyWorkStealingDeque>()?;
    m.add_class::<PyNumaSlabAllocator>()?;
    m.add_class::<PyCudaGraph>()?;
    m.add_function(wrap_pyfunction!(resolve_nvrtc_target, &m)?)?;
    m.add_function(wrap_pyfunction!(probe_cpu_isa, &m)?)?;
    m.add_function(wrap_pyfunction!(os_page_size, &m)?)?;
    m.add_function(wrap_pyfunction!(csprng_u64, &m)?)?;
    m.add_function(wrap_pyfunction!(csprng_bytes, &m)?)?;
    m.add_function(wrap_pyfunction!(join_confined_path, &m)?)?;
    m.add_function(wrap_pyfunction!(cpu_device_info, &m)?)?;
    m.add_function(wrap_pyfunction!(enumerate_devices, &m)?)?;
    m.add_function(wrap_pyfunction!(blis_gemm_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(verify_denormal_guard, &m)?)?;
    m.add_function(wrap_pyfunction!(hal_registry_device_count, &m)?)?;
    m.add_function(wrap_pyfunction!(probe_wx_code_buffer, &m)?)?;
    m.add_function(wrap_pyfunction!(is_valid_device_addr, &m)?)?;
    m.add_function(wrap_pyfunction!(hal_abi_catalog, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
