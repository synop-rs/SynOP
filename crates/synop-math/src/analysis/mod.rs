//! Layer 3 Mathematical Analysis module for [`crate::engine::AnalysisEngine`].
//!
//! Organized by mathematical concept:
//! - [`domain`]: `Domain` (`Interval`, `Box`, `Ball`, `Simplex`, `PositiveCone`) and `SpaceSpec`
//! - [`norms`]: `NormKind`, `vector_norm`, `vector_distance`, `lp_norm`, `inner_product_f64`, `cosine_similarity_f64`
//! - [`measure`]: `Measure`, `AnalysisEngine::expectation`, `AnalysisEngine::monte_carlo_integrate`
//! - [`pde_ops`]: `gradient_fd`, `jacobian_fd`, `hessian_fd`, `curl_3d`, `laplacian_fd`, `divergence_fd`
//! - [`solvers`]: `fixed_point`, `newton_1d`, `bisection_1d`, `secant_1d`, `adaptive_simpson_1d`
//!
//! Re-exports [`crate::geometry::Manifold`] for seamless backward compatibility.

pub mod domain;
pub mod measure;
pub mod norms;
pub mod pde_ops;
pub mod solvers;

pub use crate::geometry::Manifold;
pub use domain::{Domain, SpaceSpec};
pub use measure::Measure;
pub use norms::{NormKind, cosine_similarity_f64, inner_product_f64, lp_norm, vector_distance, vector_norm};
pub use pde_ops::{curl_3d, gradient_fd, hessian_fd, jacobian_fd};
pub use solvers::{adaptive_simpson_1d, bisection_1d, secant_1d};

/// Symmetric logarithmic compression `symlog(x) = sign(x) * ln(1 + |x|)`.
#[inline]
pub fn symlog(x: f64) -> f64 {
    x.signum() * x.abs().ln_1p()
}

/// Inverse of [`symlog`]: `symexp(y) = sign(y) * (exp(|y|.clamp(0, 20)) - 1)`.
#[inline]
pub fn symexp(y: f64) -> f64 {
    y.signum() * y.abs().clamp(0.0, 20.0).exp_m1()
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))` in `f64`.
#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))` in `f32`.
#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))` in `f64`.
#[inline]
pub fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))` in `f32`.
#[inline]
pub fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// Numerically stable `logsumexp(xs)` accumulated in `f64` over an `f32` slice.
#[inline]
pub fn logsumexp_f32(xs: &[f32]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let max_v = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    if !max_v.is_finite() {
        return max_v;
    }
    let sum_exp: f64 = xs.iter().map(|&x| ((x as f64) - max_v).exp()).sum();
    max_v + sum_exp.ln()
}

/// Numerically stable softmax over an `f32` slice (accumulated in `f64`).
pub fn softmax_slice_f32(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &l in logits {
        let e = ((l as f64) - max_v).exp();
        sum += e;
        probs.push(e as f32);
    }
    let inv = if sum > 0.0 { (1.0 / sum) as f32 } else { 0.0 };
    for p in &mut probs {
        *p *= inv;
    }
    probs
}

/// Numerically stable `ln(sigmoid(x)) = -ln(1 + exp(-x))` in `f64`.
#[inline]
pub fn log_sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        -((-x).exp().ln_1p())
    } else {
        x - (x.exp().ln_1p())
    }
}

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::NonFiniteError;

pub(crate) fn check_finite_f64(v: f64, op: &'static str, index: usize) -> ComputeResult<f64> {
    if let Some(kind) = NonFiniteError::classify_f64(v) {
        return Err(ComputeError::NonFinite { op, index, kind });
    }
    Ok(v)
}

pub(crate) fn check_finite_slice_f64(xs: &[f64], op: &'static str) -> ComputeResult<()> {
    for (i, &v) in xs.iter().enumerate() {
        check_finite_f64(v, op, i)?;
    }
    Ok(())
}
