//! Node-API v9 bindings for hardware-aware DType compatibility guard (`synop_dist::dtype_compat`).

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dist::{
    DTypeCompatibilityResolver, DTypeConflictReason, DTypeFallbackPolicy, DTypeResolutionReport,
    RuntimeSystemProfile,
};
use synop_dtype::ScalarDType;

#[napi(object)]
pub struct RuntimeSystemProfileInput {
    pub backend: String,
    pub sm_major_or_gfx: Option<u32>,
    pub sm_minor: Option<u32>,
    pub toolkit_major: Option<u32>,
    pub toolkit_minor: Option<u32>,
    pub nccl_major: Option<u32>,
    pub nccl_minor: Option<u32>,
    pub supports_bf16: Option<bool>,
    pub supports_fp8: Option<bool>,
}

#[napi(object)]
pub struct DTypeResolutionInfo {
    pub requested: String,
    pub resolved_compute: String,
    pub resolved_collective_wire: String,
    pub was_fallback: bool,
    pub reason: String,
    pub bottleneck_rank: Option<u32>,
    pub recommend_grad_scaler: bool,
}

#[napi(object)]
pub struct Nvfp4ResolutionInfo {
    pub native_supported: bool,
    pub fallback_dtype: String,
    pub reason: String,
}

fn parse_profile(p: &RuntimeSystemProfileInput) -> Result<RuntimeSystemProfile> {
    match p.backend.to_ascii_lowercase().as_str() {
        "cpu" => Ok(RuntimeSystemProfile::cpu()),
        "cuda" => Ok(RuntimeSystemProfile::from_cuda(
            p.sm_major_or_gfx.unwrap_or(8) as u16,
            p.sm_minor.unwrap_or(0) as u16,
            (p.toolkit_major.unwrap_or(12), p.toolkit_minor.unwrap_or(4)),
            (p.nccl_major.unwrap_or(2), p.nccl_minor.unwrap_or(24)),
        )),
        "metal" => Ok(RuntimeSystemProfile::metal(p.supports_bf16.unwrap_or(true))),
        "rocm" => Ok(RuntimeSystemProfile::rocm(
            p.sm_major_or_gfx.unwrap_or(942),
            p.supports_bf16.unwrap_or(true),
            p.supports_fp8.unwrap_or(true),
        )),
        other => Err(Error::from_reason(format!(
            "unknown backend '{other}' (expected cpu/cuda/metal/rocm)"
        ))),
    }
}

fn parse_dtype(name: &str) -> Result<ScalarDType> {
    match name.to_ascii_lowercase().as_str() {
        "f32" | "float32" => Ok(ScalarDType::F32),
        "f16" | "float16" => Ok(ScalarDType::F16),
        "bf16" | "bfloat16" => Ok(ScalarDType::BF16),
        "f64" | "float64" => Ok(ScalarDType::F64),
        "f8e4m3" | "fp8_e4m3" | "f8_e4m3fn" => Ok(ScalarDType::F8E4M3),
        "f8e5m2" | "fp8_e5m2" => Ok(ScalarDType::F8E5M2),
        other => Err(Error::from_reason(format!("unsupported dtype '{other}'"))),
    }
}

fn dtype_name(d: ScalarDType) -> String {
    match d {
        ScalarDType::F32 => "f32",
        ScalarDType::F16 => "f16",
        ScalarDType::BF16 => "bf16",
        ScalarDType::F64 => "f64",
        ScalarDType::F8E4M3 => "f8e4m3",
        ScalarDType::F8E5M2 => "f8e5m2",
        _ => "other",
    }
    .to_owned()
}

fn parse_policy(policy: Option<String>) -> Result<DTypeFallbackPolicy> {
    match policy.as_deref().unwrap_or("auto_fallback").to_ascii_lowercase().as_str() {
        "auto" | "auto_fallback" => Ok(DTypeFallbackPolicy::AutoFallback),
        "strict" | "strict_error" => Ok(DTypeFallbackPolicy::StrictError),
        other => Err(Error::from_reason(format!(
            "unknown policy '{other}' (expected auto_fallback or strict_error)"
        ))),
    }
}

fn reason_name(r: DTypeConflictReason) -> String {
    format!("{r:?}")
}

fn report_to_info(rep: &DTypeResolutionReport) -> DTypeResolutionInfo {
    DTypeResolutionInfo {
        requested: dtype_name(rep.requested),
        resolved_compute: dtype_name(rep.resolved_compute),
        resolved_collective_wire: dtype_name(rep.resolved_collective_wire),
        was_fallback: rep.was_fallback,
        reason: reason_name(rep.reason),
        bottleneck_rank: rep.bottleneck_rank.map(|r| r as u32),
        recommend_grad_scaler: rep.recommend_grad_scaler,
    }
}

#[napi]
pub fn dist_resolve_dtype_rank(
    profile: RuntimeSystemProfileInput,
    requested_dtype: String,
    policy: Option<String>,
) -> Result<DTypeResolutionInfo> {
    let prof = parse_profile(&profile)?;
    let dt = parse_dtype(&requested_dtype)?;
    let pol = parse_policy(policy)?;
    let rep = DTypeCompatibilityResolver::resolve_rank(&prof, dt, pol)
        .map_err(|e| Error::from_reason(format!("synop-dist error: {e:?}")))?;
    Ok(report_to_info(&rep))
}

#[napi]
pub fn dist_negotiate_cluster_dtype(
    profiles: Vec<RuntimeSystemProfileInput>,
    requested_dtype: String,
    policy: Option<String>,
) -> Result<DTypeResolutionInfo> {
    let decoded: Vec<RuntimeSystemProfile> = profiles
        .iter()
        .map(parse_profile)
        .collect::<Result<Vec<_>>>()?;
    let dt = parse_dtype(&requested_dtype)?;
    let pol = parse_policy(policy)?;
    let rep = DTypeCompatibilityResolver::negotiate_cluster_dtype(&decoded, dt, pol)
        .map_err(|e| Error::from_reason(format!("synop-dist error: {e:?}")))?;
    Ok(report_to_info(&rep))
}

#[napi]
pub fn dist_resolve_nvfp4(
    profile: RuntimeSystemProfileInput,
    policy: Option<String>,
) -> Result<Nvfp4ResolutionInfo> {
    let prof = parse_profile(&profile)?;
    let pol = parse_policy(policy)?;
    let (native_supported, fb, reason) = DTypeCompatibilityResolver::resolve_nvfp4(&prof, pol)
        .map_err(|e| Error::from_reason(format!("synop-dist error: {e:?}")))?;
    Ok(Nvfp4ResolutionInfo {
        native_supported,
        fallback_dtype: dtype_name(fb),
        reason: reason_name(reason),
    })
}
