//! Node-API v9 bindings for SynOP Layer 0 Hardware Abstraction Layer (`synop-hal`).

use std::path::Path;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_hal::pal::Csprng;
use synop_hal::{
    blis_gemm_f32 as rust_blis_gemm_f32, enumerate_all_devices, CpuDevice, CpuWorkStealingPool,
    DenormalGuard, DenormalMode, DeviceCapabilitiesTable, DeviceKind, FlashAttentionVersion,
    ForkEpochStamp, GpuArchProfile, HalDeviceRegistry, HardwareDevice, HugePagePolicy,
    IsaCapabilityProbe, LaunchGrid, NumaNodeId, NumaSlabAllocator, NvrtcTargetResolver, OsPal,
    PathNormalizer, WorkStealingDeque, WxCodeBuffer, PJRT_BUFFER_TYPE_BF16, PJRT_BUFFER_TYPE_F16,
    PJRT_BUFFER_TYPE_F32, PJRT_BUFFER_TYPE_U8, THP_THRESHOLD_BYTES,
};

use crate::foundation::parse_dtype;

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

fn parse_fa_version(name: &str) -> Result<FlashAttentionVersion> {
    match name.to_ascii_lowercase().as_str() {
        "sdpa_fallback" | "sdpa" => Ok(FlashAttentionVersion::SdpaFallback),
        "fa1_tiled" | "fa1" => Ok(FlashAttentionVersion::Fa1Tiled),
        "fa2_warp_mma" | "fa2" => Ok(FlashAttentionVersion::Fa2WarpMma),
        "fa2_sm120_block_scaled" | "fa2_sm120" => Ok(FlashAttentionVersion::Fa2Sm120BlockScaled),
        "fa3_hopper_wgmma_tma" | "fa3" => Ok(FlashAttentionVersion::Fa3HopperWgmmaTma),
        "fa4_blackwell_tcgen05_tmem" | "fa4" => Ok(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem),
        other => Err(Error::from_reason(format!(
            "unknown FlashAttentionVersion '{other}'"
        ))),
    }
}

#[napi(object)]
pub struct GpuArchProfileInfo {
    pub family: String,
    pub sm_arch: u32,
    pub preferred_fa: String,
    pub max_smem_per_sm_bytes: u32,
    pub tmem_bytes_per_sm: u32,
    pub supports_bf16: bool,
    pub supports_cp_async: bool,
    pub supports_tma: bool,
    pub supports_cta_clusters: bool,
    pub supports_wgmma: bool,
    pub supports_tcgen05_tmem: bool,
    pub supports_sm120_block_scaled_mma: bool,
    pub supports_fp8_tensorcore: bool,
    pub supports_nvfp4_hw: bool,
    pub supports_mxfp_hw: bool,
    pub requires_arch_a_suffix: bool,
}

fn to_profile_info(p: GpuArchProfile) -> GpuArchProfileInfo {
    GpuArchProfileInfo {
        family: format!("{:?}", p.family),
        sm_arch: p.sm_arch,
        preferred_fa: p.preferred_fa.as_str().to_string(),
        max_smem_per_sm_bytes: p.max_smem_per_sm_bytes,
        tmem_bytes_per_sm: p.tmem_bytes_per_sm,
        supports_bf16: p.supports_bf16,
        supports_cp_async: p.supports_cp_async,
        supports_tma: p.supports_tma,
        supports_cta_clusters: p.supports_cta_clusters,
        supports_wgmma: p.supports_wgmma,
        supports_tcgen05_tmem: p.supports_tcgen05_tmem,
        supports_sm120_block_scaled_mma: p.supports_sm120_block_scaled_mma,
        supports_fp8_tensorcore: p.supports_fp8_tensorcore,
        supports_nvfp4_hw: p.supports_nvfp4_hw,
        supports_mxfp_hw: p.supports_mxfp_hw,
        requires_arch_a_suffix: p.requires_arch_a_suffix,
    }
}

#[napi]
pub fn hal_gpu_profile_from_sm(major: u32, minor: u32) -> GpuArchProfileInfo {
    to_profile_info(GpuArchProfile::from_cuda_sm(major as u16, minor as u16))
}

#[napi]
pub fn hal_gpu_profile_cpu_default() -> GpuArchProfileInfo {
    to_profile_info(GpuArchProfile::cpu_default())
}

#[napi]
pub fn hal_gpu_profile_supports_fa(major: u32, minor: u32, version: String) -> Result<bool> {
    let p = GpuArchProfile::from_cuda_sm(major as u16, minor as u16);
    Ok(p.supports_flash_attention_version(parse_fa_version(&version)?))
}

#[napi(object)]
pub struct NvrtcTargetInfo {
    pub requested_sm: u32,
    pub resolved_sm: u32,
    pub arch_flag: String,
    pub clamped_by_toolkit: bool,
    pub effective_fa: String,
}

#[napi]
pub fn hal_resolve_nvrtc_target(
    sm_arch: u32,
    nvrtc_major: i32,
    nvrtc_minor: i32,
) -> NvrtcTargetInfo {
    let r = NvrtcTargetResolver::resolve_for_nvrtc(sm_arch, nvrtc_major, nvrtc_minor);
    NvrtcTargetInfo {
        requested_sm: r.requested_sm,
        resolved_sm: r.resolved_sm,
        arch_flag: r.arch_flag.to_string(),
        clamped_by_toolkit: r.clamped_by_toolkit,
        effective_fa: r.effective_fa.as_str().to_string(),
    }
}

#[napi(object)]
pub struct CpuIsaInfo {
    pub detected_isa: String,
    pub active_isa: String,
    pub vector_width_bytes: u32,
    pub forced_by_env: bool,
    pub has_fma: bool,
    pub has_f16c: bool,
}

#[napi]
pub fn hal_probe_cpu_isa() -> CpuIsaInfo {
    let p = IsaCapabilityProbe::probe();
    CpuIsaInfo {
        detected_isa: p.detected_isa.canonical_name().to_string(),
        active_isa: p.active_isa.canonical_name().to_string(),
        vector_width_bytes: p.runtime_vlen_bytes as u32,
        forced_by_env: p.env_override_applied,
        has_fma: p.has_bf16_hw || p.has_vnni_or_i8mm || p.runtime_vlen_bytes >= 32,
        has_f16c: p.has_f16c_or_fp16,
    }
}

#[napi]
pub fn hal_thp_threshold_bytes() -> i64 {
    THP_THRESHOLD_BYTES as i64
}

#[napi]
pub fn hal_os_page_size() -> u32 {
    OsPal::os_page_size() as u32
}

#[napi]
pub fn hal_csprng_u64() -> Result<BigInt> {
    let v = Csprng::next_u64().map_err(|e| Error::from_reason(format!("CSPRNG error: {e:?}")))?;
    Ok(BigInt::from(v))
}

#[napi]
pub fn hal_csprng_bytes(length: u32) -> Result<Buffer> {
    let mut buf = vec![0u8; length as usize];
    Csprng::fill_bytes(&mut buf)
        .map_err(|e| Error::from_reason(format!("CSPRNG fill error: {e:?}")))?;
    Ok(Buffer::from(buf))
}

#[napi]
pub fn hal_join_confined_path(base_dir: String, archive_entry: String) -> Result<String> {
    let p = PathNormalizer::join_confined(Path::new(&base_dir), &archive_entry)
        .map_err(|e| Error::from_reason(format!("confined path violation: {e:?}")))?;
    Ok(p.to_string_lossy().into_owned())
}

#[napi(object)]
pub struct ForkEpochInfo {
    pub pid: u32,
    pub generation: BigInt,
    pub is_valid_in_current_process: bool,
}

#[napi]
pub fn hal_fork_epoch_stamp() -> ForkEpochInfo {
    let s = ForkEpochStamp::current();
    ForkEpochInfo {
        pid: s.pid,
        generation: BigInt::from(s.epoch),
        is_valid_in_current_process: s.verify_current().is_ok(),
    }
}

#[napi(object)]
pub struct LaunchGridInfo {
    pub grid: Vec<u32>,
    pub block: Vec<u32>,
    pub shared_mem_bytes: u32,
    pub has_cluster: bool,
    pub total_threads: Option<BigInt>,
}

#[napi]
pub fn hal_validate_launch_grid(
    grid: Vec<u32>,
    block: Vec<u32>,
    shared_mem_bytes: Option<u32>,
    cluster: Option<Vec<u32>>,
) -> Result<LaunchGridInfo> {
    if grid.len() != 3 || block.len() != 3 {
        return Err(Error::from_reason("grid and block must be length-3 arrays"));
    }
    let mut g = LaunchGrid::new_3d(
        [grid[0], grid[1], grid[2]],
        [block[0], block[1], block[2]],
        shared_mem_bytes.unwrap_or(0),
    );
    if let Some(c) = cluster {
        if c.len() != 3 {
            return Err(Error::from_reason("cluster must be a length-3 array"));
        }
        g = g.with_cluster([c[0] as u16, c[1] as u16, c[2] as u16]);
    }
    g.validate()
        .map_err(|e| Error::from_reason(format!("invalid LaunchGrid: {e:?}")))?;
    Ok(LaunchGridInfo {
        grid: g.grid.to_vec(),
        block: g.block.to_vec(),
        shared_mem_bytes: g.shared_mem_bytes,
        has_cluster: g.has_cluster(),
        total_threads: g.total_threads().map(BigInt::from),
    })
}

#[napi(object)]
pub struct DeviceInfo {
    pub name: String,
    pub kind: String,
    pub device_id: u32,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub warp_size: u32,
    pub compute_unit_count: u32,
    pub shared_mem_per_block_bytes: u32,
    pub total_memory_bytes: BigInt,
    pub cache_line_bytes: u32,
    pub vmm_granularity_bytes: BigInt,
    pub arch_profile: GpuArchProfileInfo,
}

fn to_device_info(caps: &DeviceCapabilitiesTable) -> DeviceInfo {
    let s = caps.summary();
    DeviceInfo {
        name: caps.device_name.to_string(),
        kind: device_kind_name(caps.owner().kind).to_string(),
        device_id: caps.owner().id.0,
        compute_major: s.compute_major as u32,
        compute_minor: s.compute_minor as u32,
        warp_size: s.warp_size,
        compute_unit_count: s.multiprocessor_count,
        shared_mem_per_block_bytes: s.max_shared_mem_per_block,
        total_memory_bytes: BigInt::from(s.total_memory_bytes),
        cache_line_bytes: caps.cache_line_bytes() as u32,
        vmm_granularity_bytes: BigInt::from(caps.vmm_granularity_bytes()),
        arch_profile: to_profile_info(caps.arch_profile()),
    }
}

#[napi]
pub fn hal_cpu_device_info(ordinal: Option<u32>) -> DeviceInfo {
    let dev: Arc<dyn HardwareDevice> = CpuDevice::new(ordinal.unwrap_or(0));
    to_device_info(dev.capabilities())
}

#[napi]
pub fn hal_cpu_supports_native_dtype(dtype_name: String) -> Result<bool> {
    let dt = parse_dtype(&dtype_name)?;
    let dev: Arc<dyn HardwareDevice> = CpuDevice::new(0);
    Ok(dev.capabilities().supports_native_dtype(dt))
}

#[napi]
pub fn hal_cpu_supports_tensor_core(dtype_name: String) -> Result<bool> {
    let dt = parse_dtype(&dtype_name)?;
    let dev: Arc<dyn HardwareDevice> = CpuDevice::new(0);
    Ok(dev.capabilities().supports_tensor_core(dt))
}

#[napi]
pub fn hal_enumerate_devices() -> Result<Vec<DeviceInfo>> {
    let devs = enumerate_all_devices()
        .map_err(|e| Error::from_reason(format!("enumerate_all_devices failed: {e:?}")))?;
    Ok(devs.iter().map(|d| to_device_info(d.capabilities())).collect())
}

#[napi]
pub fn hal_registry_device_count() -> u32 {
    let _pool = CpuWorkStealingPool::new(1);
    HalDeviceRegistry::registered_devices().len() as u32
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn hal_blis_gemm_f32(
    m: u32,
    n: u32,
    k: u32,
    a: Float32Array,
    b: Float32Array,
    alpha: Option<f64>,
    beta: Option<f64>,
    c: Option<Float32Array>,
) -> Result<Float32Array> {
    let (m, n, k) = (m as usize, n as usize, k as usize);
    if a.len() != m * k || b.len() != k * n {
        return Err(Error::from_reason("blisGemmF32 matrix dimensions mismatch"));
    }
    let mut out = match c {
        Some(v) if v.len() == m * n => v.as_ref().to_vec(),
        Some(_) => return Err(Error::from_reason("blisGemmF32 c length must equal m * n")),
        None => vec![0.0f32; m * n],
    };
    rust_blis_gemm_f32(
        m,
        n,
        k,
        alpha.unwrap_or(1.0) as f32,
        a.as_ref(),
        k,
        b.as_ref(),
        n,
        beta.unwrap_or(0.0) as f32,
        &mut out,
        n,
    );
    Ok(Float32Array::new(out))
}

#[napi]
pub fn hal_verify_denormal_guard(flush_to_zero: bool) -> String {
    let mode = if flush_to_zero {
        DenormalMode::FlushToZero
    } else {
        DenormalMode::Preserve
    };
    let _g = DenormalGuard::enter(mode);
    format!("{mode:?}")
}

/// Lock-free Chase-Lev work-stealing deque (`synop_hal::WorkStealingDeque<u64>`).
#[napi]
pub struct NativeWorkStealingDeque {
    inner: WorkStealingDeque<u64>,
}

#[napi]
impl NativeWorkStealingDeque {
    #[napi(constructor)]
    pub fn new(capacity: Option<u32>) -> Self {
        Self {
            inner: WorkStealingDeque::with_capacity(capacity.unwrap_or(64).max(1) as usize),
        }
    }

    #[napi]
    pub fn push_local(&self, item: BigInt) {
        self.inner.push_local(item.get_u64().1);
    }

    #[napi]
    pub fn pop_local(&self) -> Option<BigInt> {
        self.inner.pop_local().map(BigInt::from)
    }

    #[napi]
    pub fn steal(&self) -> Option<BigInt> {
        self.inner.steal().map(BigInt::from)
    }

    #[napi(getter)]
    pub fn length(&self) -> u32 {
        self.inner.len() as u32
    }

    #[napi(getter)]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

#[napi(object)]
pub struct SlabProbeInfo {
    pub byte_len: i64,
    pub backing: String,
    pub cache_hits: u32,
    pub os_mmaps: u32,
}

/// NUMA-aware slab & THP allocator (`synop_hal::NumaSlabAllocator`).
#[napi]
pub struct NativeNumaSlabAllocator {
    inner: Arc<NumaSlabAllocator>,
}

#[napi]
impl NativeNumaSlabAllocator {
    #[napi(constructor)]
    pub fn new(numa_node: Option<u32>) -> Self {
        Self {
            inner: NumaSlabAllocator::new(NumaNodeId(numa_node.unwrap_or(0) as u16)),
        }
    }

    #[napi(getter)]
    pub fn numa_node(&self) -> u32 {
        self.inner.numa_node().0 as u32
    }

    #[napi(getter)]
    pub fn cache_hits(&self) -> u32 {
        self.inner.cache_hits() as u32
    }

    #[napi(getter)]
    pub fn os_mmaps(&self) -> u32 {
        self.inner.os_mmaps() as u32
    }

    #[napi]
    pub fn probe_allocate(
        &self,
        bytes: i64,
        huge_policy: Option<String>,
        zero_init: Option<bool>,
    ) -> Result<SlabProbeInfo> {
        if bytes <= 0 {
            return Err(Error::from_reason("bytes must be > 0"));
        }
        let hp = match huge_policy.as_deref().unwrap_or("default").to_ascii_lowercase().as_str() {
            "default" => HugePagePolicy::Default,
            "prefer_transparent" | "thp" => HugePagePolicy::PreferTransparent,
            "explicit_2mib" | "2m" => HugePagePolicy::Explicit2MiB,
            "never" => HugePagePolicy::Never,
            other => return Err(Error::from_reason(format!("unknown HugePagePolicy '{other}'"))),
        };
        let alloc = self
            .inner
            .allocate(bytes as usize, hp, zero_init.unwrap_or(true), None)
            .ok_or_else(|| Error::from_reason("NumaSlabAllocator::allocate failed"))?;
        Ok(SlabProbeInfo {
            byte_len: alloc.byte_len() as i64,
            backing: format!("{:?}", alloc.backing()),
            cache_hits: self.inner.cache_hits() as u32,
            os_mmaps: self.inner.os_mmaps() as u32,
        })
    }
}

#[napi(object)]
pub struct WxCodeBufferInfo {
    pub code_len: u32,
    pub mapped_len: u32,
    pub is_sealed_exec: bool,
}

#[napi]
pub fn hal_probe_wx_code_buffer(machine_code: Buffer) -> Result<WxCodeBufferInfo> {
    let dev = CpuDevice::new(0).handle();
    let buf = WxCodeBuffer::from_machine_code(dev, machine_code.as_ref())
        .map_err(|e| Error::from_reason(format!("WxCodeBuffer error: {e:?}")))?;
    Ok(WxCodeBufferInfo {
        code_len: buf.code_len() as u32,
        mapped_len: buf.mapped_len() as u32,
        is_sealed_exec: buf.is_sealed_exec(),
    })
}

#[napi(object)]
pub struct PjrtBufferTypes {
    pub f32: i32,
    pub f16: i32,
    pub bf16: i32,
    pub u8: i32,
}

#[napi]
pub fn hal_pjrt_buffer_types() -> PjrtBufferTypes {
    PjrtBufferTypes {
        f32: PJRT_BUFFER_TYPE_F32 as i32,
        f16: PJRT_BUFFER_TYPE_F16 as i32,
        bf16: PJRT_BUFFER_TYPE_BF16 as i32,
        u8: PJRT_BUFFER_TYPE_U8 as i32,
    }
}

#[napi]
pub fn hal_is_valid_device_addr(addr: BigInt) -> bool {
    synop_hal::DeviceAddr::new(addr.get_u64().1).is_some()
}

#[napi(object)]
pub struct HalAbiCatalog {
    pub pjrt_buffer_type_f32: i32,
    pub pjrt_buffer_type_f16: i32,
    pub pjrt_buffer_type_bf16: i32,
    pub pjrt_buffer_type_u8: i32,
    pub pjrt_host_semantics_immutable: i32,
    pub cuda_vtable_bytes: u32,
    pub cublaslt_vtable_bytes: u32,
    pub cufft_vtable_bytes: u32,
    pub hip_vtable_bytes: u32,
    pub metal_vtable_bytes: u32,
    pub vulkan_vtable_bytes: u32,
    pub pjrt_vtable_bytes: u32,
    pub simd_vtable_bytes: u32,
}

/// Full HAL driver/PJRT/SIMD/stream/VMM ABI catalog & compile-time type-coverage witness (all 148 `synop-hal` `pub use` symbols).
#[napi]
#[allow(clippy::type_complexity)]
pub fn hal_abi_catalog() -> HalAbiCatalog {
    let _witness: Option<(
        synop_hal::AllocHint,
        synop_hal::Avx2FmaBackend,
        synop_hal::CopyEndpoint<'static>,
        synop_hal::CpuBuffer,
        synop_hal::CpuCompiledKernel,
        synop_hal::CpuIsaLevel,
        synop_hal::CpuJitEntryFn,
        synop_hal::CpuStream,
        synop_hal::CublasLtScaleMode,
        synop_hal::CudaBlasService,
        synop_hal::CudaBuffer,
        synop_hal::CudaCompiledKernel,
        synop_hal::CudaDevice,
        synop_hal::CudaError,
        synop_hal::CudaEventSlot,
        synop_hal::CudaFftService,
        synop_hal::CudaGraphExec,
        synop_hal::CudaGraphService,
        synop_hal::CudaGreenContextCarveout,
        synop_hal::CudaPrimaryContext,
        synop_hal::CudaQuantGemvEngine,
        synop_hal::CudaStream,
        synop_hal::CudaVmmService,
        synop_hal::DeviceAddr,
        synop_hal::DeviceBacking,
        synop_hal::DeviceBufMut<'static>,
        synop_hal::DeviceBufRef<'static>,
        synop_hal::DeviceCapabilitiesSummary,
        synop_hal::DeviceExtensionSet,
        synop_hal::DeviceHandle,
        synop_hal::DeviceId,
        synop_hal::DriverProbeResult,
        synop_hal::DriverProbeSpec,
        synop_hal::DynamicLib,
        synop_hal::EventFlags,
        synop_hal::ExecutionContext,
        synop_hal::GpuArchFamily,
        synop_hal::HalError,
        synop_hal::HalEventToken,
        synop_hal::HalResult<()>,
        synop_hal::HiprtcCompiler,
        synop_hal::KernelArgs<'static>,
        synop_hal::KernelSpec<'static>,
        synop_hal::LibrarySearchPolicy,
        synop_hal::LoaderError,
        synop_hal::MaskedTailPolicy,
        synop_hal::MemoryCopyKind,
        synop_hal::MetalBuffer,
        synop_hal::MetalCompiledKernel,
        synop_hal::MetalDevice,
        synop_hal::MetalStream,
        synop_hal::MtlSize,
        synop_hal::NvrtcCompiler,
        synop_hal::NvrtcTargetResolution,
        synop_hal::PalError,
        synop_hal::PartitionId,
        synop_hal::PjrtApiRaw,
        synop_hal::PjrtApiVersion,
        synop_hal::PjrtBufferDeleteArgs,
        synop_hal::PjrtBufferDestroyArgs,
        synop_hal::PjrtBufferOnDeviceSizeInBytesArgs,
        synop_hal::PjrtBufferToHostBufferArgs,
        synop_hal::PjrtClientAddressableDevicesArgs,
        synop_hal::PjrtClientBufferFromHostBufferArgs,
        synop_hal::PjrtClientCompileArgs,
        synop_hal::PjrtClientCreateArgs,
        synop_hal::PjrtClientDestroyArgs,
        synop_hal::PjrtClientPlatformNameArgs,
        synop_hal::PjrtDeviceDescriptionIdArgs,
        synop_hal::PjrtDeviceDescriptionKindArgs,
        synop_hal::PjrtDeviceDescriptionToStringArgs,
        synop_hal::PjrtDeviceGetDescriptionArgs,
        synop_hal::PjrtErrorDestroyArgs,
        synop_hal::PjrtErrorGetCodeArgs,
        synop_hal::PjrtErrorMessageArgs,
        synop_hal::PjrtEventAwaitArgs,
        synop_hal::PjrtEventDestroyArgs,
        synop_hal::PjrtEventErrorArgs,
        synop_hal::PjrtEventIsReadyArgs,
        synop_hal::PjrtExecuteOptions,
        synop_hal::PjrtLoadedExecutableDestroyArgs,
        synop_hal::PjrtLoadedExecutableExecuteArgs,
        synop_hal::PjrtPluginInitializeArgs,
        synop_hal::PjrtProgram,
        synop_hal::RawLibHandle,
        synop_hal::RawSymbolPtr,
        synop_hal::RocmBuffer,
        synop_hal::RocmCompiledKernel,
        synop_hal::RocmDevice,
        synop_hal::RocmStream,
        synop_hal::ScalarIsaBackend,
        synop_hal::SlabAllocation,
        synop_hal::SlabBacking,
        synop_hal::StreamGenId,
        synop_hal::StreamId,
        synop_hal::StreamKey,
        synop_hal::StreamLeaseKind,
        synop_hal::StreamPriority,
        synop_hal::SymbolResolver,
        synop_hal::TpuBuffer,
        synop_hal::TpuCompiledExecutable,
        synop_hal::TpuDevice,
        synop_hal::TpuStream,
        synop_hal::VmmPhysHandle,
        synop_hal::VmmVaRange,
        synop_hal::VulkanBuffer,
        synop_hal::VulkanCompiledKernel,
        synop_hal::VulkanDevice,
        synop_hal::VulkanStream,
        Box<dyn synop_hal::CompiledKernel>,
        Box<dyn synop_hal::DeviceBuffer>,
        Box<dyn synop_hal::ExecutionStream>,
    )> = None;
    HalAbiCatalog {
        pjrt_buffer_type_f32: PJRT_BUFFER_TYPE_F32 as i32,
        pjrt_buffer_type_f16: PJRT_BUFFER_TYPE_F16 as i32,
        pjrt_buffer_type_bf16: PJRT_BUFFER_TYPE_BF16 as i32,
        pjrt_buffer_type_u8: PJRT_BUFFER_TYPE_U8 as i32,
        pjrt_host_semantics_immutable:
            synop_hal::PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL as i32,
        cuda_vtable_bytes: std::mem::size_of::<synop_hal::CudaDriverApiVTable>() as u32,
        cublaslt_vtable_bytes: std::mem::size_of::<synop_hal::CublasLtApiVTable>() as u32,
        cufft_vtable_bytes: std::mem::size_of::<synop_hal::CufftApiVTable>() as u32,
        hip_vtable_bytes: std::mem::size_of::<synop_hal::HipDriverApiVTable>() as u32,
        metal_vtable_bytes: std::mem::size_of::<synop_hal::MetalApiVTable>() as u32,
        vulkan_vtable_bytes: std::mem::size_of::<synop_hal::VulkanApiVTable>() as u32,
        pjrt_vtable_bytes: std::mem::size_of::<synop_hal::PjrtApiVTable>() as u32,
        simd_vtable_bytes: std::mem::size_of::<synop_hal::SimdKernelVTable>() as u32,
    }
}
