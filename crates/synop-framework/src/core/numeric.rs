//! Shared NumericFirewall finite-value validation helpers for all `synop-framework` modules
//! (supervised, alignment, distillation, runtime, and RL), delegating to L0 `synop_dtype`.

use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};

/// Validates that every `f32` element in `xs` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_f32(name: &str, xs: &[f32]) -> FrameworkResult<()> {
    synop_dtype::validate_slice_f32(xs).map_err(|(idx, err)| {
        FrameworkError::NumericalError(format!("non-finite {name} at index {idx}: {err}"))
    })
}

/// Validates that a scalar `f32` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_scalar(name: &str, v: f32) -> FrameworkResult<f32> {
    if !v.is_finite() {
        return Err(FrameworkError::NumericalError(format!(
            "non-finite {name}: {v}"
        )));
    }
    Ok(v)
}

/// Validates that a scalar `f64` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_f64(name: &str, v: f64) -> FrameworkResult<f64> {
    if !v.is_finite() {
        return Err(FrameworkError::NumericalError(format!(
            "non-finite {name}: {v}"
        )));
    }
    Ok(v)
}

/// Validates that every `f64` element in `xs` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_f64_slice(name: &str, xs: &[f64]) -> FrameworkResult<()> {
    synop_dtype::validate_slice_f64(xs).map_err(|(idx, err)| {
        FrameworkError::NumericalError(format!("non-finite {name} at index {idx}: {err}"))
    })
}

/// Validates that every metric scalar recorded in `metrics` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_metrics(context: &str, metrics: &MetricMap) -> FrameworkResult<()> {
    for (k, &v) in &metrics.scalars {
        if !v.is_finite() {
            return Err(FrameworkError::NumericalError(format!(
                "{context}: non-finite metric '{k}': {v}"
            )));
        }
    }
    Ok(())
}
