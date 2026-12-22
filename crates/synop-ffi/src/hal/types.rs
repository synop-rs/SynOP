//! Shared helpers, C99 POD structs, opaque handles, and conversion helpers for `hal`.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::sync::Arc;
use synop_dtype::ScalarDType;
use synop_hal::{
    DeviceCapabilitiesTable, DeviceKind, FlashAttentionVersion, GpuArchProfile, HalError,
    HugePagePolicy, LaunchGrid, NumaSlabAllocator, WorkStealingDeque,
};
use crate::firewall::{
    FfiResult, SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};

// ============================================================================
// Internal Helpers
// ============================================================================

pub(super) fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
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

pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` is non-null and caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

pub(super) fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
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

pub(super) fn map_hal_err(e: HalError) -> (SynopStatus, String) {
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

pub(super) fn parse_fa_version(name: &str) -> FfiResult<FlashAttentionVersion> {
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

pub(super) fn parse_dtype(name: &str) -> FfiResult<ScalarDType> {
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

pub(super) fn parse_huge_page_policy(name: Option<&str>) -> FfiResult<HugePagePolicy> {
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
    pub(super) inner: WorkStealingDeque<u64>,
}

impl SynopWorkStealingDequeHandle {
    pub(super) fn into_raw(inner: WorkStealingDeque<u64>) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning an `Arc<NumaSlabAllocator>`.
pub struct SynopNumaSlabAllocatorHandle {
    pub(super) inner: Arc<NumaSlabAllocator>,
}

impl SynopNumaSlabAllocatorHandle {
    pub(super) fn into_raw(inner: Arc<NumaSlabAllocator>) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

// ============================================================================
// Internal Conversion Helpers
// ============================================================================

pub(super) fn to_profile_info(p: GpuArchProfile) -> SynopGpuArchProfileInfo {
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

pub(super) fn to_device_info(caps: &DeviceCapabilitiesTable) -> SynopDeviceInfo {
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

pub(super) fn to_launch_grid_info(g: &LaunchGrid) -> SynopLaunchGridInfo {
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
