//! Normed vector spaces: `NormKind`, `vector_norm`, `vector_distance`, general overflow-safe
//! `lp_norm`, `inner_product_f64`, and `cosine_similarity_f64`.

use synop_compute::{ComputeError, ComputeResult};

use super::{check_finite_f64, check_finite_slice_f64};

/// Norm kinds for normed vector spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    L1,
    L2,
    Linf,
}

/// Computes `||x||_p` with finite-value validation.
pub fn vector_norm(x: &[f64], kind: NormKind) -> ComputeResult<f64> {
    check_finite_slice_f64(x, "analysis::vector_norm")?;
    let val = match kind {
        NormKind::L1 => x.iter().map(|&v| v.abs()).sum(),
        NormKind::L2 => {
            let max_abs = x.iter().map(|&v| v.abs()).fold(0.0f64, f64::max);
            if max_abs == 0.0 {
                0.0
            } else {
                let s: f64 = x.iter().map(|&v| (v / max_abs).powi(2)).sum();
                max_abs * s.sqrt()
            }
        }
        NormKind::Linf => x.iter().map(|&v| v.abs()).fold(0.0f64, f64::max),
    };
    check_finite_f64(val, "analysis::vector_norm", 0)
}

/// Computes distance `||x - y||_p` with finite-value validation.
pub fn vector_distance(x: &[f64], y: &[f64], kind: NormKind) -> ComputeResult<f64> {
    if x.len() != y.len() {
        return Err(ComputeError::InvalidArgument(
            "analysis::vector_distance: length mismatch",
        ));
    }
    let diff: Vec<f64> = x.iter().zip(y.iter()).map(|(&a, &b)| a - b).collect();
    vector_norm(&diff, kind)
}

/// Overflow-safe general $L_p$ norm $\|x\|_p = \left(\sum_i |x_i|^p\right)^{1/p}$ for $p \ge 1$
/// (or $p = +\infty$).
pub fn lp_norm(x: &[f64], p: f64) -> ComputeResult<f64> {
    check_finite_slice_f64(x, "analysis::lp_norm")?;
    if p.is_nan() || p < 1.0 {
        return Err(ComputeError::InvalidArgument(
            "analysis::lp_norm: p must be >= 1.0 (or +inf)",
        ));
    }
    if p.is_infinite() {
        return vector_norm(x, NormKind::Linf);
    }
    let max_abs = x.iter().map(|&v| v.abs()).fold(0.0f64, f64::max);
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let sum: f64 = x.iter().map(|&v| (v.abs() / max_abs).powf(p)).sum();
    check_finite_f64(max_abs * sum.powf(1.0 / p), "analysis::lp_norm", 0)
}

/// Standard Euclidean inner product $\langle x, y \rangle = \sum_i x_i y_i$.
pub fn inner_product_f64(x: &[f64], y: &[f64]) -> ComputeResult<f64> {
    if x.len() != y.len() {
        return Err(ComputeError::InvalidArgument(
            "analysis::inner_product_f64: length mismatch",
        ));
    }
    check_finite_slice_f64(x, "analysis::inner_product_f64")?;
    check_finite_slice_f64(y, "analysis::inner_product_f64")?;
    let acc: f64 = x.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();
    check_finite_f64(acc, "analysis::inner_product_f64", 0)
}

/// Cosine similarity $\frac{\langle x, y \rangle}{\|x\|_2 \|y\|_2} \in [-1, 1]$.
pub fn cosine_similarity_f64(x: &[f64], y: &[f64]) -> ComputeResult<f64> {
    let dot = inner_product_f64(x, y)?;
    let nx = vector_norm(x, NormKind::L2)?;
    let ny = vector_norm(y, NormKind::L2)?;
    if nx < 1e-15 || ny < 1e-15 {
        return Err(ComputeError::InvalidArgument(
            "analysis::cosine_similarity_f64: zero-norm vector",
        ));
    }
    Ok((dot / (nx * ny)).clamp(-1.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lp_norm_overflow_safe_and_inner_product() {
        let huge = [3e200, 4e200];
        let n2 = vector_norm(&huge, NormKind::L2).unwrap();
        assert!((n2 - 5e200).abs() / 5e200 < 1e-12);

        let n3 = lp_norm(&[1.0, 2.0, 3.0], 3.0).unwrap();
        assert!((n3 - 36.0_f64.cbrt()).abs() < 1e-12);
        assert!((lp_norm(&[1.0, -5.0, 3.0], f64::INFINITY).unwrap() - 5.0).abs() < 1e-12);

        let cos = cosine_similarity_f64(&[1.0, 0.0], &[1.0, 1.0]).unwrap();
        assert!((cos - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    }
}
