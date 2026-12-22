//! Pure C99 ABI bindings for hardware-aware DType conflict prevention (`synop_dist::dtype_compat`).

use synop_dist::{
    DTypeCompatibilityResolver, DTypeConflictReason, DTypeFallbackPolicy, DTypeResolutionReport,
    RuntimeSystemProfile,
};
use synop_dtype::ScalarDType;

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice,
};

pub const SYNOP_PROFILE_CPU: u32 = 0;
pub const SYNOP_PROFILE_CUDA: u32 = 1;
pub const SYNOP_PROFILE_METAL: u32 = 2;
pub const SYNOP_PROFILE_ROCM: u32 = 3;

pub const SYNOP_DTYPE_POLICY_AUTO_FALLBACK: u32 = 0;
pub const SYNOP_DTYPE_POLICY_STRICT_ERROR: u32 = 1;

/// Fixed-layout 32-byte C99 POD describing a rank's GPU/toolkit/NCCL profile.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRuntimeSystemProfile {
    pub backend_kind: u32,
    pub sm_major_or_gfx: u32,
    pub sm_minor_or_flags: u32,
    pub toolkit_major: u32,
    pub toolkit_minor: u32,
    pub nccl_major: u32,
    pub nccl_minor: u32,
    pub flags: u32,
}

/// Fixed-layout 24-byte C99 POD returned by `DTypeCompatibilityResolver`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopDTypeResolutionReport {
    pub requested_dtype: u32,
    pub resolved_compute_dtype: u32,
    pub resolved_wire_dtype: u32,
    pub reason: u32,
    pub bottleneck_rank: i32,
    pub was_fallback: u8,
    pub recommend_grad_scaler: u8,
    pub _pad0: [u8; 2],
}

const _: () = {
    assert!(core::mem::size_of::<SynopRuntimeSystemProfile>() == 32);
    assert!(core::mem::size_of::<SynopDTypeResolutionReport>() == 24);
};

fn decode_profile(p: &SynopRuntimeSystemProfile) -> Result<RuntimeSystemProfile, (SynopStatus, String)> {
    match p.backend_kind {
        SYNOP_PROFILE_CPU => Ok(RuntimeSystemProfile::cpu()),
        SYNOP_PROFILE_CUDA => Ok(RuntimeSystemProfile::from_cuda(
            p.sm_major_or_gfx as u16,
            p.sm_minor_or_flags as u16,
            (p.toolkit_major, p.toolkit_minor),
            (p.nccl_major, p.nccl_minor),
        )),
        SYNOP_PROFILE_METAL => Ok(RuntimeSystemProfile::metal((p.flags & 1) != 0)),
        SYNOP_PROFILE_ROCM => Ok(RuntimeSystemProfile::rocm(
            p.sm_major_or_gfx,
            (p.flags & 1) != 0,
            (p.flags & 2) != 0,
        )),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown backend_kind {other} (expected 0=cpu, 1=cuda, 2=metal, 3=rocm)"),
        )),
    }
}

fn decode_dtype(tag: u32) -> Result<ScalarDType, (SynopStatus, String)> {
    match tag {
        0 => Ok(ScalarDType::F32),
        1 => Ok(ScalarDType::F16),
        2 => Ok(ScalarDType::BF16),
        3 => Ok(ScalarDType::F64),
        4 => Ok(ScalarDType::F8E4M3),
        5 => Ok(ScalarDType::F8E5M2),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown dtype tag {other} (0=f32,1=f16,2=bf16,3=f64,4=f8e4m3,5=f8e5m2)"),
        )),
    }
}

fn encode_dtype(d: ScalarDType) -> u32 {
    match d {
        ScalarDType::F32 => 0,
        ScalarDType::F16 => 1,
        ScalarDType::BF16 => 2,
        ScalarDType::F64 => 3,
        ScalarDType::F8E4M3 => 4,
        ScalarDType::F8E5M2 => 5,
        _ => u32::MAX,
    }
}

fn decode_policy(tag: u32) -> Result<DTypeFallbackPolicy, (SynopStatus, String)> {
    match tag {
        SYNOP_DTYPE_POLICY_AUTO_FALLBACK => Ok(DTypeFallbackPolicy::AutoFallback),
        SYNOP_DTYPE_POLICY_STRICT_ERROR => Ok(DTypeFallbackPolicy::StrictError),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown fallback policy {other} (expected 0=auto_fallback, 1=strict_error)"),
        )),
    }
}

fn encode_reason(r: DTypeConflictReason) -> u32 {
    match r {
        DTypeConflictReason::None => 0,
        DTypeConflictReason::HardwareLacksBf16 => 1,
        DTypeConflictReason::HardwareLacksFp8 => 2,
        DTypeConflictReason::CudaVersionTooOldForFp8 => 3,
        DTypeConflictReason::NcclVersionTooOldForFp8 => 4,
        DTypeConflictReason::HardwareLacksNvfp4 => 5,
        DTypeConflictReason::CudaVersionTooOldForNvfp4 => 6,
        DTypeConflictReason::HardwareLacksFp64 => 7,
        DTypeConflictReason::HeterogeneousClusterDowngrade => 8,
    }
}

fn encode_report(rep: &DTypeResolutionReport) -> SynopDTypeResolutionReport {
    SynopDTypeResolutionReport {
        requested_dtype: encode_dtype(rep.requested),
        resolved_compute_dtype: encode_dtype(rep.resolved_compute),
        resolved_wire_dtype: encode_dtype(rep.resolved_collective_wire),
        reason: encode_reason(rep.reason),
        bottleneck_rank: rep.bottleneck_rank.map(|r| r as i32).unwrap_or(-1),
        was_fallback: u8::from(rep.was_fallback),
        recommend_grad_scaler: u8::from(rep.recommend_grad_scaler),
        _pad0: [0; 2],
    }
}

/// Resolves safe compute and collective wire DTypes for a single rank profile.
#[no_mangle]
pub extern "C" fn synop_dist_resolve_dtype_rank(
    profile: *const SynopRuntimeSystemProfile,
    requested_dtype: u32,
    policy: u32,
    out_report: *mut SynopDTypeResolutionReport,
) -> SynopStatus {
    ffi_guard(|| {
        let prof = decode_profile(require_non_null(profile, "profile")?)?;
        let dtype = decode_dtype(requested_dtype)?;
        let pol = decode_policy(policy)?;
        let out = require_non_null_mut(out_report, "out_report")?;
        let rep = DTypeCompatibilityResolver::resolve_rank(&prof, dtype, pol)
            .map_err(map_compute_err)?;
        *out = encode_report(&rep);
        Ok(())
    })
}

/// Negotiates the greatest common safe DType across a heterogeneous cluster of rank profiles.
#[no_mangle]
pub extern "C" fn synop_dist_negotiate_cluster_dtype(
    profiles: *const SynopRuntimeSystemProfile,
    num_profiles: usize,
    requested_dtype: u32,
    policy: u32,
    out_report: *mut SynopDTypeResolutionReport,
) -> SynopStatus {
    ffi_guard(|| {
        let raw = require_slice(profiles, num_profiles, "profiles")?;
        let mut decoded = Vec::with_capacity(raw.len());
        for p in raw {
            decoded.push(decode_profile(p)?);
        }
        let dtype = decode_dtype(requested_dtype)?;
        let pol = decode_policy(policy)?;
        let out = require_non_null_mut(out_report, "out_report")?;
        let rep = DTypeCompatibilityResolver::negotiate_cluster_dtype(&decoded, dtype, pol)
            .map_err(map_compute_err)?;
        *out = encode_report(&rep);
        Ok(())
    })
}

/// Checks whether native NVFP4 execution is supported on `profile` and returns the fallback DType.
#[no_mangle]
pub extern "C" fn synop_dist_resolve_nvfp4(
    profile: *const SynopRuntimeSystemProfile,
    policy: u32,
    out_native_supported: *mut u8,
    out_fallback_dtype: *mut u32,
    out_reason: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let prof = decode_profile(require_non_null(profile, "profile")?)?;
        let pol = decode_policy(policy)?;
        let out_sup = require_non_null_mut(out_native_supported, "out_native_supported")?;
        let out_fb = require_non_null_mut(out_fallback_dtype, "out_fallback_dtype")?;
        let out_rsn = require_non_null_mut(out_reason, "out_reason")?;
        let (native, fb, reason) = DTypeCompatibilityResolver::resolve_nvfp4(&prof, pol)
            .map_err(map_compute_err)?;
        *out_sup = u8::from(native);
        *out_fb = encode_dtype(fb);
        *out_rsn = encode_reason(reason);
        Ok(())
    })
}
