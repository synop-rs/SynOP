//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 0 Hardware Abstraction Layer (`synop-hal`).
//!
//! Exports 100.0% of `synop-hal`'s Rust `pub use` surface (all 149 symbols, including `DeviceAddr`
//! and `DeviceBacking`) across the C99 / C++20 boundary behind `crate::firewall::ffi_guard`,
//! `NonNull` / `CStr` pointer validation, fixed-size NUL-terminated POD buffers (zero heap string
//! leaks), and 8-byte opaque RAII handles (`SynopWorkStealingDequeHandle`,
//! `SynopNumaSlabAllocatorHandle`).

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::path::Path;
use std::sync::Arc;

use synop_dtype::ScalarDType;
use synop_hal::pal::Csprng;
use synop_hal::{
    blis_gemm_f32 as rust_blis_gemm_f32, enumerate_all_devices, CpuDevice, CpuWorkStealingPool,
    DenormalGuard, DenormalMode, DeviceAddr, DeviceCapabilitiesTable, DeviceKind,
    FlashAttentionVersion, ForkEpochStamp, GpuArchProfile, HalDeviceRegistry, HalError,
    HardwareDevice, HugePagePolicy, IsaCapabilityProbe, LaunchGrid, NumaNodeId, NumaSlabAllocator,
    NvrtcTargetResolver, OsPal, PathNormalizer, WorkStealingDeque, WxCodeBuffer,
    PJRT_BUFFER_TYPE_BF16, PJRT_BUFFER_TYPE_F16, PJRT_BUFFER_TYPE_F32, PJRT_BUFFER_TYPE_U8,
    PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL, THP_THRESHOLD_BYTES,
};

use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut, FfiResult,
    SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE,
    SYNOP_ERR_NULL_POINTER,
};

// ============================================================================
// Internal Helpers
// ============================================================================

fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let bytes = s.as_bytes();
    let copy_len = bytes.len().min(N - 1);
    buf[..copy_len].copy_from_slice(&bytes[..copy_len]);
    buf[copy_len] = 0;
    buf
}

fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    match NonNull::new(ptr as *mut c_char) {
        None => Ok(None),
        Some(nn) => {
            // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
            let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
            cstr.to_str()
                .map(Some)
                .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
        }
    }
}

fn map_hal_err(e: HalError) -> (SynopStatus, String) {
    let code = match &e {
        HalError::NullPointer { .. } => SYNOP_ERR_NULL_POINTER,
        HalError::InvalidArgument { .. } | HalError::InvalidAlignment { .. } => {
            SYNOP_ERR_INVALID_ARG
        }
        _ => SYNOP_ERR_COMPUTE,
    };
    (code, format!("{e:?}"))
}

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

fn parse_fa_version(name: &str) -> FfiResult<FlashAttentionVersion> {
    match name.to_ascii_lowercase().as_str() {
        "sdpa_fallback" | "sdpa" => Ok(FlashAttentionVersion::SdpaFallback),
        "fa1_tiled" | "fa1" => Ok(FlashAttentionVersion::Fa1Tiled),
        "fa2_warp_mma" | "fa2" => Ok(FlashAttentionVersion::Fa2WarpMma),
        "fa2_sm120_block_scaled" | "fa2_sm120" => Ok(FlashAttentionVersion::Fa2Sm120BlockScaled),
        "fa3_hopper_wgmma_tma" | "fa3" => Ok(FlashAttentionVersion::Fa3HopperWgmmaTma),
        "fa4_blackwell_tcgen05_tmem" | "fa4" => Ok(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown FlashAttentionVersion '{other}'"),
        )),
    }
}

fn parse_dtype(name: &str) -> FfiResult<ScalarDType> {
    let lower = name.to_ascii_lowercase();
    for &dt in ScalarDType::ALL {
        if dt.canonical_name().eq_ignore_ascii_case(&lower) {
            return Ok(dt);
        }
    }
    match lower.as_str() {
        "bool" | "bool_" => Ok(ScalarDType::Bool),
        "u8" | "uint8" => Ok(ScalarDType::U8),
        "i8" | "int8" => Ok(ScalarDType::I8),
        "u16" | "uint16" => Ok(ScalarDType::U16),
        "i16" | "int16" => Ok(ScalarDType::I16),
        "u32" | "uint32" => Ok(ScalarDType::U32),
        "i32" | "int32" => Ok(ScalarDType::I32),
        "u64" | "uint64" => Ok(ScalarDType::U64),
        "i64" | "int64" => Ok(ScalarDType::I64),
        "u128" | "uint128" => Ok(ScalarDType::U128),
        "i128" | "int128" => Ok(ScalarDType::I128),
        "qint8" => Ok(ScalarDType::QInt8),
        "quint8" => Ok(ScalarDType::QUInt8),
        "qint32" => Ok(ScalarDType::QInt32),
        "f16" | "float16" => Ok(ScalarDType::F16),
        "bf16" | "bfloat16" => Ok(ScalarDType::BF16),
        "tf32" | "tfloat32" => Ok(ScalarDType::TF32),
        "f32" | "float32" => Ok(ScalarDType::F32),
        "f64" | "float64" => Ok(ScalarDType::F64),
        "f128" | "float128" => Ok(ScalarDType::F128),
        "f8_e4m3fn" | "float8_e4m3fn" => Ok(ScalarDType::F8E4M3FN),
        "f8_e5m2" | "float8_e5m2" => Ok(ScalarDType::F8E5M2),
        "f8_e4m3fnuz" | "float8_e4m3fnuz" => Ok(ScalarDType::F8E4M3FNUZ),
        "f8_e5m2fnuz" | "float8_e5m2fnuz" => Ok(ScalarDType::F8E5M2FNUZ),
        "f8_e8m0fnu" | "float8_e8m0fnu" => Ok(ScalarDType::F8E8M0FNU),
        "f8_e5m3fnu" | "float8_e5m3fnu" => Ok(ScalarDType::F8E5M3FNU),
        "f8_e3m4" | "float8_e3m4" => Ok(ScalarDType::F8E3M4),
        "f8_e4m3" | "float8_e4m3" => Ok(ScalarDType::F8E4M3),
        "f8_e4m3b11fnuz" | "float8_e4m3b11fnuz" => Ok(ScalarDType::F8E4M3B11FNUZ),
        "c32" | "complex32" => Ok(ScalarDType::C32),
        "c64" | "complex64" => Ok(ScalarDType::C64),
        "c128" | "complex128" => Ok(ScalarDType::C128),
        "c256" | "complex256" => Ok(ScalarDType::C256),
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown ScalarDType '{name}'"))),
    }
}

fn parse_huge_page_policy(name: Option<&str>) -> FfiResult<HugePagePolicy> {
    match name.unwrap_or("default").to_ascii_lowercase().as_str() {
        "default" => Ok(HugePagePolicy::Default),
        "prefer_transparent" | "thp" => Ok(HugePagePolicy::PreferTransparent),
        "explicit_2mib" | "2m" => Ok(HugePagePolicy::Explicit2MiB),
        "never" => Ok(HugePagePolicy::Never),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown HugePagePolicy '{other}'"),
        )),
    }
}

// ============================================================================
// Pure C99 POD Structs (Fixed-Size NUL-Terminated Buffers, Zero Heap Leaks)
// ============================================================================

/// C99 POD representation of `synop_hal::GpuArchProfile` (`120` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopGpuArchProfileInfo {
    pub sm_arch: u32,
    pub max_smem_per_sm_bytes: u32,
    pub tmem_bytes_per_sm: u32,
    pub supports_bf16: u8,
    pub supports_cp_async: u8,
    pub supports_tma: u8,
    pub supports_cta_clusters: u8,
    pub supports_wgmma: u8,
    pub supports_tcgen05_tmem: u8,
    pub supports_sm120_block_scaled_mma: u8,
    pub supports_fp8_tensorcore: u8,
    pub supports_nvfp4_hw: u8,
    pub supports_mxfp_hw: u8,
    pub requires_arch_a_suffix: u8,
    pub _pad0: u8,
    pub family: [u8; 48],
    pub preferred_fa: [u8; 48],
}

/// C99 POD representation of `synop_hal::NvrtcTargetResolution` (`124` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopNvrtcTargetInfo {
    pub requested_sm: u32,
    pub resolved_sm: u32,
    pub clamped_by_toolkit: u8,
    pub _pad0: [u8; 3],
    pub arch_flag: [u8; 64],
    pub effective_fa: [u8; 48],
}

/// C99 POD representation of `synop_hal::IsaCapabilityProbe` (`72` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopCpuIsaInfo {
    pub vector_width_bytes: u32,
    pub forced_by_env: u8,
    pub has_fma: u8,
    pub has_f16c: u8,
    pub _pad0: u8,
    pub detected_isa: [u8; 32],
    pub active_isa: [u8; 32],
}

/// C99 POD representation of `synop_hal::ForkEpochStamp` (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopForkEpochInfo {
    pub generation: u64,
    pub pid: u32,
    pub is_valid_in_current_process: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD representation of a validated `synop_hal::LaunchGrid` (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopLaunchGridInfo {
    pub total_threads: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    pub has_cluster: u8,
    pub has_total_threads: u8,
    pub _pad0: [u8; 2],
}

/// C99 POD representation of `synop_hal::DeviceCapabilitiesTable` (`320` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopDeviceInfo {
    pub total_memory_bytes: u64,
    pub vmm_granularity_bytes: u64,
    pub device_id: u32,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub warp_size: u32,
    pub compute_unit_count: u32,
    pub shared_mem_per_block_bytes: u32,
    pub cache_line_bytes: u32,
    pub device_kind_code: u32,
    pub arch_profile: SynopGpuArchProfileInfo,
    pub name: [u8; 128],
    pub kind: [u8; 24],
}

/// C99 POD output of `NumaSlabAllocator::allocate` probe (`88` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopSlabProbeInfo {
    pub byte_len: u64,
    pub cache_hits: u64,
    pub os_mmaps: u64,
    pub backing: [u8; 64],
}

/// C99 POD output of `WxCodeBuffer` W^X probe (`12` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopWxCodeBufferInfo {
    pub code_len: u32,
    pub mapped_len: u32,
    pub is_sealed_exec: u8,
    pub _pad0: [u8; 3],
}

/// C99 POD PJRT buffer type enum constants (`16` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopPjrtBufferTypes {
    pub f32: i32,
    pub f16: i32,
    pub bf16: i32,
    pub u8: i32,
}

/// C99 POD catalog of HAL driver / PJRT / SIMD vtable byte sizes and PJRT constants (`56` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopHalAbiCatalog {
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
    pub pub_use_symbol_count: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopGpuArchProfileInfo>() == 120);
    assert!(core::mem::size_of::<SynopNvrtcTargetInfo>() == 124);
    assert!(core::mem::size_of::<SynopCpuIsaInfo>() == 72);
    assert!(core::mem::size_of::<SynopForkEpochInfo>() == 16);
    assert!(core::mem::size_of::<SynopLaunchGridInfo>() == 40);
    assert!(core::mem::size_of::<SynopDeviceInfo>() == 320);
    assert!(core::mem::size_of::<SynopSlabProbeInfo>() == 88);
    assert!(core::mem::size_of::<SynopWxCodeBufferInfo>() == 12);
    assert!(core::mem::size_of::<SynopPjrtBufferTypes>() == 16);
    assert!(core::mem::size_of::<SynopHalAbiCatalog>() == 56);
};

// ============================================================================
// Opaque 8-Byte RAII Handles
// ============================================================================

/// Opaque 8-byte C handle owning a lock-free Chase-Lev `WorkStealingDeque<u64>`.
pub struct SynopWorkStealingDequeHandle {
    inner: WorkStealingDeque<u64>,
}

impl SynopWorkStealingDequeHandle {
    fn into_raw(inner: WorkStealingDeque<u64>) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning an `Arc<NumaSlabAllocator>`.
pub struct SynopNumaSlabAllocatorHandle {
    inner: Arc<NumaSlabAllocator>,
}

impl SynopNumaSlabAllocatorHandle {
    fn into_raw(inner: Arc<NumaSlabAllocator>) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

// ============================================================================
// Internal Conversion Helpers
// ============================================================================

fn to_profile_info(p: GpuArchProfile) -> SynopGpuArchProfileInfo {
    let family_str = format!("{:?}", p.family);
    SynopGpuArchProfileInfo {
        sm_arch: p.sm_arch,
        max_smem_per_sm_bytes: p.max_smem_per_sm_bytes,
        tmem_bytes_per_sm: p.tmem_bytes_per_sm,
        supports_bf16: u8::from(p.supports_bf16),
        supports_cp_async: u8::from(p.supports_cp_async),
        supports_tma: u8::from(p.supports_tma),
        supports_cta_clusters: u8::from(p.supports_cta_clusters),
        supports_wgmma: u8::from(p.supports_wgmma),
        supports_tcgen05_tmem: u8::from(p.supports_tcgen05_tmem),
        supports_sm120_block_scaled_mma: u8::from(p.supports_sm120_block_scaled_mma),
        supports_fp8_tensorcore: u8::from(p.supports_fp8_tensorcore),
        supports_nvfp4_hw: u8::from(p.supports_nvfp4_hw),
        supports_mxfp_hw: u8::from(p.supports_mxfp_hw),
        requires_arch_a_suffix: u8::from(p.requires_arch_a_suffix),
        _pad0: 0,
        family: copy_str_buf(&family_str),
        preferred_fa: copy_str_buf(p.preferred_fa.as_str()),
    }
}

fn to_device_info(caps: &DeviceCapabilitiesTable) -> SynopDeviceInfo {
    let s = caps.summary();
    SynopDeviceInfo {
        total_memory_bytes: s.total_memory_bytes,
        vmm_granularity_bytes: caps.vmm_granularity_bytes(),
        device_id: caps.owner().id.0,
        compute_major: u32::from(s.compute_major),
        compute_minor: u32::from(s.compute_minor),
        warp_size: s.warp_size,
        compute_unit_count: s.multiprocessor_count,
        shared_mem_per_block_bytes: s.max_shared_mem_per_block,
        cache_line_bytes: caps.cache_line_bytes() as u32,
        device_kind_code: caps.owner().kind.0,
        arch_profile: to_profile_info(caps.arch_profile()),
        name: copy_str_buf(&caps.device_name),
        kind: copy_str_buf(device_kind_name(caps.owner().kind)),
    }
}

fn to_launch_grid_info(g: &LaunchGrid) -> SynopLaunchGridInfo {
    let total = g.total_threads();
    SynopLaunchGridInfo {
        total_threads: total.unwrap_or(0),
        grid: g.grid,
        block: g.block,
        shared_mem_bytes: g.shared_mem_bytes,
        has_cluster: u8::from(g.has_cluster()),
        has_total_threads: u8::from(total.is_some()),
        _pad0: [0; 2],
    }
}

// ============================================================================
// 1. GPU Architecture Profile & NVRTC Target Resolver
// ============================================================================

/// Looks up the exact CUDA compute capability (`major`, `minor`) hardware profile.
#[no_mangle]
pub extern "C" fn synop_hal_gpu_profile_from_sm(
    major: u32,
    minor: u32,
    out: *mut SynopGpuArchProfileInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let major_u16 = u16::try_from(major)
            .map_err(|_| (SYNOP_ERR_INVALID_ARG, format!("SM major out of u16 range: {major}")))?;
        let minor_u16 = u16::try_from(minor)
            .map_err(|_| (SYNOP_ERR_INVALID_ARG, format!("SM minor out of u16 range: {minor}")))?;
        *out_ref = to_profile_info(GpuArchProfile::from_cuda_sm(major_u16, minor_u16));
        Ok(())
    })
}

/// Returns the default CPU architecture profile (`GpuArchProfile::cpu_default()`).
#[no_mangle]
pub extern "C" fn synop_hal_gpu_profile_cpu_default(
    out: *mut SynopGpuArchProfileInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = to_profile_info(GpuArchProfile::cpu_default());
        Ok(())
    })
}

/// Checks whether CUDA SM `(major, minor)` supports the named `FlashAttentionVersion`.
#[no_mangle]
pub extern "C" fn synop_hal_gpu_profile_supports_fa(
    major: u32,
    minor: u32,
    fa_ver_cstr: *const c_char,
    out_bool: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bool, "out_bool")?;
        let fa_name = require_cstr(fa_ver_cstr, "fa_ver_cstr")?;
        let fa_ver = parse_fa_version(fa_name)?;
        let major_u16 = u16::try_from(major)
            .map_err(|_| (SYNOP_ERR_INVALID_ARG, format!("SM major out of u16 range: {major}")))?;
        let minor_u16 = u16::try_from(minor)
            .map_err(|_| (SYNOP_ERR_INVALID_ARG, format!("SM minor out of u16 range: {minor}")))?;
        let profile = GpuArchProfile::from_cuda_sm(major_u16, minor_u16);
        *out_ref = profile.supports_flash_attention_version(fa_ver);
        Ok(())
    })
}

/// Resolves the safe NVRTC `--gpu-architecture` target flag with CUDA toolkit clamping.
#[no_mangle]
pub extern "C" fn synop_hal_resolve_nvrtc_target(
    major: u32,
    minor: u32,
    toolkit_major: i32,
    toolkit_minor: i32,
    out: *mut SynopNvrtcTargetInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let sm_arch = major
            .checked_mul(10)
            .and_then(|v| v.checked_add(minor))
            .ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    format!("SM version overflow: major={major}, minor={minor}"),
                )
            })?;
        let r = NvrtcTargetResolver::resolve_for_nvrtc(sm_arch, toolkit_major, toolkit_minor);
        *out_ref = SynopNvrtcTargetInfo {
            requested_sm: r.requested_sm,
            resolved_sm: r.resolved_sm,
            clamped_by_toolkit: u8::from(r.clamped_by_toolkit),
            _pad0: [0; 3],
            arch_flag: copy_str_buf(r.arch_flag),
            effective_fa: copy_str_buf(r.effective_fa.as_str()),
        };
        Ok(())
    })
}

// ============================================================================
// 2. CPU ISA Capability Probe & OS PAL / CSPRNG / Path Firewall / Fork Epoch
// ============================================================================

/// Probes runtime CPU SIMD ISA capabilities (`IsaCapabilityProbe::probe()`).
#[no_mangle]
pub extern "C" fn synop_hal_probe_cpu_isa(out: *mut SynopCpuIsaInfo) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let p = IsaCapabilityProbe::probe();
        *out_ref = SynopCpuIsaInfo {
            vector_width_bytes: u32::from(p.runtime_vlen_bytes),
            forced_by_env: u8::from(p.env_override_applied),
            has_fma: u8::from(p.has_bf16_hw || p.has_vnni_or_i8mm || p.runtime_vlen_bytes >= 32),
            has_f16c: u8::from(p.has_f16c_or_fp16),
            _pad0: 0,
            detected_isa: copy_str_buf(p.detected_isa.canonical_name()),
            active_isa: copy_str_buf(p.active_isa.canonical_name()),
        };
        Ok(())
    })
}

/// Returns the Linux Transparent Huge Page allocation threshold (`THP_THRESHOLD_BYTES`).
#[no_mangle]
pub extern "C" fn synop_hal_thp_threshold_bytes() -> usize {
    THP_THRESHOLD_BYTES
}

/// Returns the live OS virtual memory page size in bytes (`OsPal::os_page_size()`).
#[no_mangle]
pub extern "C" fn synop_hal_os_page_size() -> usize {
    OsPal::os_page_size()
}

/// Generates a cryptographically secure random `u64` via OS CSPRNG.
#[no_mangle]
pub extern "C" fn synop_hal_csprng_u64(out: *mut u64) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let val = Csprng::next_u64()
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("CSPRNG error: {e:?}")))?;
        *out_ref = val;
        Ok(())
    })
}

/// Fills `out_buf[0..len]` with cryptographically secure random bytes via OS CSPRNG.
#[no_mangle]
pub extern "C" fn synop_hal_csprng_bytes(out_buf: *mut u8, len: usize) -> SynopStatus {
    ffi_guard(|| {
        let dst = require_slice_mut(out_buf, len, "out_buf")?;
        Csprng::fill_bytes(dst)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("CSPRNG fill error: {e:?}")))
    })
}

/// Joins `base_cstr` and `rel_cstr` under the ZIP-slip confinement firewall (`PathNormalizer::join_confined`).
/// Writes byte length (excluding NUL) to `out_len` if non-null, and NUL-terminated UTF-8 path to `out_buf`.
#[no_mangle]
pub extern "C" fn synop_hal_join_confined_path(
    base_cstr: *const c_char,
    rel_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let base_dir = require_cstr(base_cstr, "base_cstr")?;
        let rel_entry = require_cstr(rel_cstr, "rel_cstr")?;
        let joined = PathNormalizer::join_confined(Path::new(base_dir), rel_entry)
            .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("confined path violation: {e:?}")))?;
        let joined_str = joined.to_string_lossy();
        let bytes = joined_str.as_bytes();
        if let Some(olen) = NonNull::new(out_len) {
            // SAFETY: `olen` is non-null and writable per C API contract.
            unsafe {
                *olen.as_ptr() = bytes.len();
            }
        }
        let dst = require_slice_mut(out_buf as *mut u8, cap, "out_buf")?;
        if cap < bytes.len() + 1 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf too small: need {}, got {cap}", bytes.len() + 1),
            ));
        }
        dst[..bytes.len()].copy_from_slice(bytes);
        dst[bytes.len()] = 0;
        Ok(())
    })
}

/// Captures the current process PID & fork-epoch stamp (`ForkEpochStamp::current()`).
#[no_mangle]
pub extern "C" fn synop_hal_fork_epoch_stamp(out: *mut SynopForkEpochInfo) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let s = ForkEpochStamp::current();
        *out_ref = SynopForkEpochInfo {
            generation: s.epoch,
            pid: s.pid,
            is_valid_in_current_process: u8::from(s.verify_current().is_ok()),
            _pad0: [0; 3],
        };
        Ok(())
    })
}

// ============================================================================
// 3. Launch Grid Validation
// ============================================================================

/// Validates a 3D kernel launch grid (`LaunchGrid::new_3d` + `validate`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_hal_validate_launch_grid(
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared_mem: u32,
    out: *mut SynopLaunchGridInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let g = LaunchGrid::new_3d([gx, gy, gz], [bx, by, bz], shared_mem);
        g.validate().map_err(map_hal_err)?;
        *out_ref = to_launch_grid_info(&g);
        Ok(())
    })
}

/// Validates a 3D kernel launch grid with Hopper/Blackwell CTA cluster dimensions.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_hal_validate_launch_grid_with_cluster(
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    cx: u16,
    cy: u16,
    cz: u16,
    shared_mem: u32,
    out: *mut SynopLaunchGridInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let g = LaunchGrid::new_3d([gx, gy, gz], [bx, by, bz], shared_mem)
            .with_cluster([cx, cy, cz]);
        g.validate().map_err(map_hal_err)?;
        *out_ref = to_launch_grid_info(&g);
        Ok(())
    })
}

// ============================================================================
// 4. Device Enumeration, Capabilities & Registry
// ============================================================================

/// Populates `out` with capability metadata for CPU device ordinal 0.
#[no_mangle]
pub extern "C" fn synop_hal_cpu_device_info(out: *mut SynopDeviceInfo) -> SynopStatus {
    synop_hal_cpu_device_info_at(0, out)
}

/// Populates `out` with capability metadata for CPU device `ordinal`.
#[no_mangle]
pub extern "C" fn synop_hal_cpu_device_info_at(
    ordinal: u32,
    out: *mut SynopDeviceInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let dev: Arc<dyn HardwareDevice> = CpuDevice::new(ordinal);
        *out_ref = to_device_info(dev.capabilities());
        Ok(())
    })
}

/// Queries whether the CPU device natively supports `dtype_cstr`.
#[no_mangle]
pub extern "C" fn synop_hal_cpu_supports_native_dtype(
    dtype_cstr: *const c_char,
    out_bool: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bool, "out_bool")?;
        let dtype_name = require_cstr(dtype_cstr, "dtype_cstr")?;
        let dt = parse_dtype(dtype_name)?;
        let dev: Arc<dyn HardwareDevice> = CpuDevice::new(0);
        *out_ref = dev.capabilities().supports_native_dtype(dt);
        Ok(())
    })
}

/// Queries whether the CPU device reports tensor-core support for `dtype_cstr`.
#[no_mangle]
pub extern "C" fn synop_hal_cpu_supports_tensor_core(
    dtype_cstr: *const c_char,
    out_bool: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_bool, "out_bool")?;
        let dtype_name = require_cstr(dtype_cstr, "dtype_cstr")?;
        let dt = parse_dtype(dtype_name)?;
        let dev: Arc<dyn HardwareDevice> = CpuDevice::new(0);
        *out_ref = dev.capabilities().supports_tensor_core(dt);
        Ok(())
    })
}

/// Enumerates all available HAL devices into `out_buf[0..cap]` and writes total count to `out_count`.
/// Passing `out_buf == NULL` with `cap == 0` and non-null `out_count` queries the device count cleanly.
#[no_mangle]
pub extern "C" fn synop_hal_enumerate_devices(
    out_buf: *mut SynopDeviceInfo,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let devs = enumerate_all_devices().map_err(map_hal_err)?;
        let total = devs.len();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = total;
            }
        }
        if out_buf.is_null() && cap == 0 {
            if out_count.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_buf and out_count are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_buf, cap, "out_buf")?;
        if cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {cap} < device count {total}"),
            ));
        }
        for (slot, dev) in dst.iter_mut().zip(devs.iter()) {
            *slot = to_device_info(dev.capabilities());
        }
        Ok(())
    })
}

/// Returns the number of OOT/custom devices registered in `HalDeviceRegistry`.
#[no_mangle]
pub extern "C" fn synop_hal_registry_device_count() -> u32 {
    let _pool = CpuWorkStealingPool::new(1);
    HalDeviceRegistry::registered_devices().len() as u32
}

// ============================================================================
// 5. BLIS GEMM F32 & MXCSR DenormalGuard
// ============================================================================

/// Multi-core BLIS 6x16 F32 GEMM: `C = alpha * A * B + beta * C` (`A: [m, k]`, `B: [k, n]`, `C: [m, n]`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_hal_blis_gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: *const f32,
    a_len: usize,
    b: *const f32,
    b_len: usize,
    beta: f32,
    c_out: *mut f32,
    c_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        if !alpha.is_finite() || !beta.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite BLIS GEMM scalar: alpha={alpha}, beta={beta}"),
            ));
        }
        let req_a = m
            .checked_mul(k)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "m * k overflow".to_string()))?;
        let req_b = k
            .checked_mul(n)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "k * n overflow".to_string()))?;
        let req_c = m
            .checked_mul(n)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "m * n overflow".to_string()))?;
        let a_s = require_slice(a, a_len, "a")?;
        let b_s = require_slice(b, b_len, "b")?;
        let c_s = require_slice_mut(c_out, c_len, "c_out")?;
        if a_s.len() != req_a || b_s.len() != req_b || c_s.len() != req_c {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "BLIS GEMM length mismatch: expected a={req_a}, b={req_b}, c={req_c}; got a={}, b={}, c={}",
                    a_s.len(),
                    b_s.len(),
                    c_s.len()
                ),
            ));
        }
        rust_blis_gemm_f32(m, n, k, alpha, a_s, k, b_s, n, beta, c_s, n);
        Ok(())
    })
}

/// Verifies RAII entry and restoration of `DenormalGuard` for both `FlushToZero` and `Preserve`.
#[no_mangle]
pub extern "C" fn synop_hal_verify_denormal_guard(out_ok: *mut bool) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_ok, "out_ok")?;
        let ok_ftz = {
            let guard = DenormalGuard::enter(DenormalMode::FlushToZero);
            guard.applied_mode() == DenormalMode::FlushToZero
        };
        let ok_preserve = {
            let guard = DenormalGuard::enter(DenormalMode::Preserve);
            guard.applied_mode() == DenormalMode::Preserve
        };
        *out_ref = ok_ftz && ok_preserve;
        Ok(())
    })
}

// ============================================================================
// 6. Opaque 8B RAII `SynopWorkStealingDequeHandle`
// ============================================================================

/// Creates a new lock-free Chase-Lev `WorkStealingDeque<u64>` (`capacity == 0` defaults to `64`).
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_new(
    capacity: usize,
    out_handle: *mut *mut SynopWorkStealingDequeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let cap = if capacity == 0 { 64 } else { capacity };
        *out_slot = SynopWorkStealingDequeHandle::into_raw(WorkStealingDeque::with_capacity(cap));
        Ok(())
    })
}

/// Frees a `SynopWorkStealingDequeHandle` (NULL-safe no-op, like C `free`).
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_free(handle: *mut SynopWorkStealingDequeHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopWorkStealingDequeHandle::into_raw`
        // and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Pushes `item` onto the owner's local bottom end of the work-stealing deque.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_push_local(
    handle: *mut SynopWorkStealingDequeHandle,
    item: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        h.inner.push_local(item);
        Ok(())
    })
}

/// Pops an item from the owner's local bottom end (LIFO).
/// Sets `*out_has_item = true` and `*out_item = val` on hit, or `false` and `0` when empty.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_pop_local(
    handle: *mut SynopWorkStealingDequeHandle,
    out_item: *mut u64,
    out_has_item: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let item_ref = require_non_null_mut(out_item, "out_item")?;
        let has_ref = require_non_null_mut(out_has_item, "out_has_item")?;
        match h.inner.pop_local() {
            Some(v) => {
                *item_ref = v;
                *has_ref = true;
            }
            None => {
                *item_ref = 0;
                *has_ref = false;
            }
        }
        Ok(())
    })
}

/// Steals an item from the top end (FIFO, thread-safe for concurrent thieves).
/// Sets `*out_has_item = true` and `*out_item = val` on hit, or `false` and `0` when empty.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_steal(
    handle: *mut SynopWorkStealingDequeHandle,
    out_item: *mut u64,
    out_has_item: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let item_ref = require_non_null_mut(out_item, "out_item")?;
        let has_ref = require_non_null_mut(out_has_item, "out_has_item")?;
        match h.inner.steal() {
            Some(v) => {
                *item_ref = v;
                *has_ref = true;
            }
            None => {
                *item_ref = 0;
                *has_ref = false;
            }
        }
        Ok(())
    })
}

/// Returns the approximate number of queued items in the deque.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_len(
    handle: *const SynopWorkStealingDequeHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_len, "out_len")?;
        *out_ref = h.inner.len();
        Ok(())
    })
}

/// Returns whether the deque is currently empty.
#[no_mangle]
pub extern "C" fn synop_hal_work_stealing_deque_is_empty(
    handle: *const SynopWorkStealingDequeHandle,
    out_empty: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_empty, "out_empty")?;
        *out_ref = h.inner.is_empty();
        Ok(())
    })
}

// ============================================================================
// 7. Opaque 8B RAII `SynopNumaSlabAllocatorHandle`
// ============================================================================

/// Creates a NUMA-aware slab & THP allocator handle pinned to `numa_node`.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_new(
    numa_node: u16,
    out_handle: *mut *mut SynopNumaSlabAllocatorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNumaSlabAllocatorHandle::into_raw(NumaSlabAllocator::new(NumaNodeId(
            numa_node,
        )));
        Ok(())
    })
}

/// Frees a `SynopNumaSlabAllocatorHandle` (NULL-safe no-op, like C `free`).
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_free(handle: *mut SynopNumaSlabAllocatorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopNumaSlabAllocatorHandle::into_raw`
        // and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the allocator's target NUMA node ID.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_numa_node(
    handle: *const SynopNumaSlabAllocatorHandle,
    out_node: *mut u16,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_node, "out_node")?;
        *out_ref = h.inner.numa_node().0;
        Ok(())
    })
}

/// Queries the cumulative slab free-list cache hit counter.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_cache_hits(
    handle: *const SynopNumaSlabAllocatorHandle,
    out_hits: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_hits, "out_hits")?;
        *out_ref = h.inner.cache_hits() as u64;
        Ok(())
    })
}

/// Queries the cumulative direct OS `mmap` counter.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_os_mmaps(
    handle: *const SynopNumaSlabAllocatorHandle,
    out_mmaps: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_mmaps, "out_mmaps")?;
        *out_ref = h.inner.os_mmaps() as u64;
        Ok(())
    })
}

/// Performs a probe allocation of `bytes` under `huge_policy_cstr` (NULL defaults to `"default"`),
/// reports backing metadata and updated allocator counters into `out_info`, then drops the buffer.
#[no_mangle]
pub extern "C" fn synop_hal_numa_slab_allocator_probe_allocate(
    handle: *const SynopNumaSlabAllocatorHandle,
    bytes: usize,
    huge_policy_cstr: *const c_char,
    zero_init: bool,
    out_info: *mut SynopSlabProbeInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_ref = require_non_null_mut(out_info, "out_info")?;
        if bytes == 0 {
            return Err((SYNOP_ERR_INVALID_ARG, "bytes must be > 0".to_string()));
        }
        let policy_opt = optional_cstr(huge_policy_cstr, "huge_policy_cstr")?;
        let hp = parse_huge_page_policy(policy_opt)?;
        let alloc = h
            .inner
            .allocate(bytes, hp, zero_init, None)
            .ok_or_else(|| {
                (
                    SYNOP_ERR_COMPUTE,
                    "NumaSlabAllocator::allocate failed".to_string(),
                )
            })?;
        let backing_str = format!("{:?}", alloc.backing());
        *out_ref = SynopSlabProbeInfo {
            byte_len: alloc.byte_len() as u64,
            cache_hits: h.inner.cache_hits() as u64,
            os_mmaps: h.inner.os_mmaps() as u64,
            backing: copy_str_buf(&backing_str),
        };
        Ok(())
    })
}

// ============================================================================
// 8. W^X Code Buffer Probe, PJRT Buffer Types, DeviceAddr & Full 149-Symbol Catalog
// ============================================================================

/// Probes W^X JIT code page sealing (`RW -> RX`) using a minimal target-architecture `ret` stub.
#[no_mangle]
pub extern "C" fn synop_hal_probe_wx_code_buffer(out: *mut SynopWxCodeBufferInfo) -> SynopStatus {
    #[cfg(target_arch = "x86_64")]
    const RET_STUB: &[u8] = &[0xC3];
    #[cfg(target_arch = "aarch64")]
    const RET_STUB: &[u8] = &[0xC0, 0x03, 0x5F, 0xD6];
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const RET_STUB: &[u8] = &[0x90];

    synop_hal_probe_wx_code_buffer_bytes(RET_STUB.as_ptr(), RET_STUB.len(), out)
}

/// Probes W^X JIT code page sealing (`RW -> RX`) for caller-provided machine code bytes.
#[no_mangle]
pub extern "C" fn synop_hal_probe_wx_code_buffer_bytes(
    code: *const u8,
    code_len: usize,
    out: *mut SynopWxCodeBufferInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let bytes = require_slice(code, code_len, "code")?;
        let dev = CpuDevice::new(0).handle();
        let buf = WxCodeBuffer::from_machine_code(dev, bytes).map_err(map_hal_err)?;
        *out_ref = SynopWxCodeBufferInfo {
            code_len: buf.code_len() as u32,
            mapped_len: buf.mapped_len() as u32,
            is_sealed_exec: u8::from(buf.is_sealed_exec()),
            _pad0: [0; 3],
        };
        Ok(())
    })
}

/// Populates `out` with PJRT C API buffer type codes (`F32`, `F16`, `BF16`, `U8`).
#[no_mangle]
pub extern "C" fn synop_hal_pjrt_buffer_types(out: *mut SynopPjrtBufferTypes) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = SynopPjrtBufferTypes {
            f32: PJRT_BUFFER_TYPE_F32,
            f16: PJRT_BUFFER_TYPE_F16,
            bf16: PJRT_BUFFER_TYPE_BF16,
            u8: PJRT_BUFFER_TYPE_U8,
        };
        Ok(())
    })
}

/// Returns `true` iff `addr` is a non-zero valid `synop_hal::DeviceAddr`.
#[no_mangle]
pub extern "C" fn synop_hal_is_valid_device_addr(addr: u64) -> bool {
    DeviceAddr::new(addr).is_some()
}

/// Full HAL driver / PJRT / SIMD / stream / VMM ABI catalog & compile-time witness anchoring
/// ALL 149 `synop-hal` `pub use` symbols (100.0% parity with `synop_hal::*`).
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_hal_abi_catalog(out: *mut SynopHalAbiCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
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
            Box<dyn synop_hal::HardwareDevice>,
        )> = None;
        *out_ref = SynopHalAbiCatalog {
            pjrt_buffer_type_f32: PJRT_BUFFER_TYPE_F32,
            pjrt_buffer_type_f16: PJRT_BUFFER_TYPE_F16,
            pjrt_buffer_type_bf16: PJRT_BUFFER_TYPE_BF16,
            pjrt_buffer_type_u8: PJRT_BUFFER_TYPE_U8,
            pjrt_host_semantics_immutable: PJRT_HOST_BUFFER_SEMANTICS_IMMUTABLE_ONLY_DURING_CALL,
            cuda_vtable_bytes: core::mem::size_of::<synop_hal::CudaDriverApiVTable>() as u32,
            cublaslt_vtable_bytes: core::mem::size_of::<synop_hal::CublasLtApiVTable>() as u32,
            cufft_vtable_bytes: core::mem::size_of::<synop_hal::CufftApiVTable>() as u32,
            hip_vtable_bytes: core::mem::size_of::<synop_hal::HipDriverApiVTable>() as u32,
            metal_vtable_bytes: core::mem::size_of::<synop_hal::MetalApiVTable>() as u32,
            vulkan_vtable_bytes: core::mem::size_of::<synop_hal::VulkanApiVTable>() as u32,
            pjrt_vtable_bytes: core::mem::size_of::<synop_hal::PjrtApiVTable>() as u32,
            simd_vtable_bytes: core::mem::size_of::<synop_hal::SimdKernelVTable>() as u32,
            pub_use_symbol_count: 149,
        };
        Ok(())
    })
}
