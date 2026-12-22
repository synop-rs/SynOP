//! PyO3 typed bindings for hardware-aware DType compatibility guard (`synop_dist::dtype_compat`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_dist::{
    DTypeCompatibilityResolver, DTypeConflictReason, DTypeFallbackPolicy, DTypeResolutionReport,
    RuntimeSystemProfile,
};
use synop_dtype::ScalarDType;

use super::dist_err;

fn parse_dtype(name: &str) -> PyResult<ScalarDType> {
    match name.to_ascii_lowercase().as_str() {
        "f32" | "float32" => Ok(ScalarDType::F32),
        "f16" | "float16" => Ok(ScalarDType::F16),
        "bf16" | "bfloat16" => Ok(ScalarDType::BF16),
        "f64" | "float64" => Ok(ScalarDType::F64),
        "f8e4m3" | "fp8_e4m3" | "f8_e4m3fn" => Ok(ScalarDType::F8E4M3),
        "f8e5m2" | "fp8_e5m2" => Ok(ScalarDType::F8E5M2),
        other => Err(PyValueError::new_err(format!("unsupported dtype '{other}'"))),
    }
}

fn dtype_name(d: ScalarDType) -> &'static str {
    match d {
        ScalarDType::F32 => "f32",
        ScalarDType::F16 => "f16",
        ScalarDType::BF16 => "bf16",
        ScalarDType::F64 => "f64",
        ScalarDType::F8E4M3 => "f8e4m3",
        ScalarDType::F8E5M2 => "f8e5m2",
        _ => "other",
    }
}

fn parse_policy(policy: &str) -> PyResult<DTypeFallbackPolicy> {
    match policy.to_ascii_lowercase().as_str() {
        "auto" | "auto_fallback" => Ok(DTypeFallbackPolicy::AutoFallback),
        "strict" | "strict_error" => Ok(DTypeFallbackPolicy::StrictError),
        other => Err(PyValueError::new_err(format!(
            "unknown policy '{other}' (expected 'auto_fallback' or 'strict_error')"
        ))),
    }
}

fn reason_name(r: DTypeConflictReason) -> String {
    format!("{r:?}")
}

/// Hardware + toolkit + NCCL runtime profile for a single rank.
#[pyclass(name = "RuntimeSystemProfile")]
#[derive(Clone)]
pub struct PyRuntimeSystemProfile {
    pub(super) inner: RuntimeSystemProfile,
}

#[pymethods]
impl PyRuntimeSystemProfile {
    #[staticmethod]
    #[pyo3(signature = (sm_major, sm_minor, cuda_version=(12, 8), nccl_version=(2, 27)))]
    fn from_cuda(
        sm_major: u16,
        sm_minor: u16,
        cuda_version: (u32, u32),
        nccl_version: (u32, u32),
    ) -> Self {
        Self {
            inner: RuntimeSystemProfile::from_cuda(sm_major, sm_minor, cuda_version, nccl_version),
        }
    }

    #[staticmethod]
    fn cpu() -> Self {
        Self {
            inner: RuntimeSystemProfile::cpu(),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (supports_bf16=true))]
    fn metal(supports_bf16: bool) -> Self {
        Self {
            inner: RuntimeSystemProfile::metal(supports_bf16),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (gfx_code=942, supports_bf16=true, supports_fp8=true))]
    fn rocm(gfx_code: u32, supports_bf16: bool, supports_fp8: bool) -> Self {
        Self {
            inner: RuntimeSystemProfile::rocm(gfx_code, supports_bf16, supports_fp8),
        }
    }

    #[getter]
    fn supports_compute_bf16(&self) -> bool { self.inner.supports_compute_bf16() }
    #[getter]
    fn supports_compute_fp8(&self) -> bool { self.inner.supports_compute_fp8() }
    #[getter]
    fn supports_compute_nvfp4(&self) -> bool { self.inner.supports_compute_nvfp4() }
    #[getter]
    fn supports_compute_fp64(&self) -> bool { self.inner.supports_compute_fp64() }
    #[getter]
    fn supports_nccl_fp8(&self) -> bool { self.inner.supports_nccl_fp8() }
}

/// Typed resolution report returned by `DTypeCompatibilityResolver`.
#[pyclass(name = "DTypeResolutionReport")]
pub struct PyDTypeResolutionReport {
    inner: DTypeResolutionReport,
}

#[pymethods]
impl PyDTypeResolutionReport {
    #[getter]
    fn requested(&self) -> &'static str { dtype_name(self.inner.requested) }
    #[getter]
    fn resolved_compute(&self) -> &'static str { dtype_name(self.inner.resolved_compute) }
    #[getter]
    fn resolved_collective_wire(&self) -> &'static str { dtype_name(self.inner.resolved_collective_wire) }
    #[getter]
    fn was_fallback(&self) -> bool { self.inner.was_fallback }
    #[getter]
    fn reason(&self) -> String { reason_name(self.inner.reason) }
    #[getter]
    fn bottleneck_rank(&self) -> Option<usize> { self.inner.bottleneck_rank }
    #[getter]
    fn recommend_grad_scaler(&self) -> bool { self.inner.recommend_grad_scaler }
}

#[pyfunction]
#[pyo3(signature = (profile, requested_dtype, policy="auto_fallback"))]
pub(super) fn resolve_dtype_rank(
    profile: &PyRuntimeSystemProfile,
    requested_dtype: &str,
    policy: &str,
) -> PyResult<PyDTypeResolutionReport> {
    let dt = parse_dtype(requested_dtype)?;
    let pol = parse_policy(policy)?;
    let rep = DTypeCompatibilityResolver::resolve_rank(&profile.inner, dt, pol).map_err(dist_err)?;
    Ok(PyDTypeResolutionReport { inner: rep })
}

#[pyfunction]
#[pyo3(signature = (profiles, requested_dtype, policy="auto_fallback"))]
pub(super) fn negotiate_cluster_dtype(
    profiles: Vec<PyRef<'_, PyRuntimeSystemProfile>>,
    requested_dtype: &str,
    policy: &str,
) -> PyResult<PyDTypeResolutionReport> {
    let raw: Vec<RuntimeSystemProfile> = profiles.iter().map(|p| p.inner).collect();
    let dt = parse_dtype(requested_dtype)?;
    let pol = parse_policy(policy)?;
    let rep =
        DTypeCompatibilityResolver::negotiate_cluster_dtype(&raw, dt, pol).map_err(dist_err)?;
    Ok(PyDTypeResolutionReport { inner: rep })
}

#[pyfunction]
#[pyo3(signature = (profile, policy="auto_fallback"))]
pub(super) fn resolve_nvfp4(
    profile: &PyRuntimeSystemProfile,
    policy: &str,
) -> PyResult<(bool, &'static str, String)> {
    let pol = parse_policy(policy)?;
    let (native, fb, reason) =
        DTypeCompatibilityResolver::resolve_nvfp4(&profile.inner, pol).map_err(dist_err)?;
    Ok((native, dtype_name(fb), reason_name(reason)))
}
