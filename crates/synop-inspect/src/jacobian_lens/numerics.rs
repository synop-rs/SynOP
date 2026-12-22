use synop_dtype::PhiloxRng;

use crate::session::{InspectError, InspectResult};

use super::JacobianSpectrumReport;

/// Maximum cyclic Jacobi sweeps before terminating (typically converges in 6–12 sweeps).
const JACOBI_MAX_SWEEPS: usize = 128;

// ============================================================================
// Pure-Rust Numerical Helpers (0-unsafe, 0-unwrap, 0-partial_cmp)
// ============================================================================

pub(super) fn validate_dims(out_dim: usize, in_dim: usize) -> InspectResult<usize> {
    if in_dim == 0 || out_dim == 0 {
        return Err(InspectError::InvalidArgument(
            "Jacobian in_dim and out_dim must both be > 0",
        ));
    }
    out_dim.checked_mul(in_dim).ok_or(InspectError::InvalidArgument(
        "Jacobian dimensions out_dim * in_dim overflow usize",
    ))
}

pub(super) fn validate_vector_slice(v: &[f64], expected_len: usize, label: &'static str) -> InspectResult<()> {
    if v.len() != expected_len {
        return Err(InspectError::InvalidArgumentDetail(format!(
            "{label} length {} does not match expected {expected_len}",
            v.len()
        )));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(InspectError::InvalidArgumentDetail(format!(
            "{label} contains non-finite value (NaN or Inf)"
        )));
    }
    Ok(())
}

pub(super) fn compute_rank_ratio(stable_rank: f64, in_dim: usize, out_dim: usize) -> f64 {
    let min_dim = in_dim.min(out_dim).max(1) as f64;
    stable_rank / min_dim
}

pub(super) fn build_spectrum_report(
    in_dim: usize,
    out_dim: usize,
    singular_values: Vec<f64>,
    frobenius_norm_sq: f64,
    is_exact: bool,
) -> JacobianSpectrumReport {
    let sigma_max = singular_values.first().copied().unwrap_or(0.0);
    let sigma_min = singular_values.last().copied().unwrap_or(0.0);
    let condition_number = if sigma_max == 0.0 || sigma_min <= sigma_max * 1e-15 {
        f64::INFINITY
    } else {
        sigma_max / sigma_min
    };
    let frobenius_norm = frobenius_norm_sq.max(0.0).sqrt();
    let mean_squared_gain_chi1 = frobenius_norm_sq / (in_dim as f64);
    let stable_rank = if sigma_max > 0.0 {
        frobenius_norm_sq / (sigma_max * sigma_max)
    } else {
        0.0
    };

    let sv_sq_sum: f64 = singular_values.iter().map(|&s| s * s).sum();
    let effective_rank = if sv_sq_sum > 0.0 {
        let mut entropy = 0.0f64;
        for &s in &singular_values {
            let p = (s * s) / sv_sq_sum;
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
        entropy.exp()
    } else {
        0.0
    };

    JacobianSpectrumReport {
        in_dim,
        out_dim,
        singular_values,
        sigma_max,
        sigma_min,
        condition_number,
        frobenius_norm_sq,
        frobenius_norm,
        mean_squared_gain_chi1,
        stable_rank,
        effective_rank,
        is_exact,
    }
}

/// Overflow/underflow-safe Euclidean $L_2$ norm of a finite slice.
pub(super) fn safe_l2_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0f64;
    for &x in v {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let inv = 1.0 / max_abs;
    let mut sum_sq = 0.0f64;
    for &x in v {
        let s = x * inv;
        sum_sq += s * s;
    }
    max_abs * sum_sq.sqrt()
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Standard normal draw via Box-Muller transform backed by 53-bit open `(0, 1)` [`PhiloxRng`].
#[inline]
pub(super) fn next_standard_normal(rng: &mut PhiloxRng) -> f64 {
    let u1 = rng.next_open01_f64();
    let u2 = rng.next_open01_f64();
    (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
}

/// Two-pass Modified Gram-Schmidt orthonormalization maintaining orthogonality to machine
/// precision. Collapsed vectors are replaced by fresh orthogonal random directions.
pub(super) fn orthonormalize_mgs2(basis: &mut [Vec<f64>], rng: &mut PhiloxRng) {
    let dim = basis.first().map_or(0, Vec::len);
    if dim == 0 {
        return;
    }

    for i in 0..basis.len() {
        let (prev_basis, rest) = basis.split_at_mut(i);
        let cur = &mut rest[0];

        // Pre-scale to prevent overflow/underflow during inner products.
        let pre_norm = safe_l2_norm(cur);
        if pre_norm > 0.0 {
            let inv = 1.0 / pre_norm;
            for v in cur.iter_mut() {
                *v *= inv;
            }
        }

        for _pass in 0..2 {
            for prev in prev_basis.iter() {
                let proj = dot(prev, cur);
                for (c, &p) in cur.iter_mut().zip(prev.iter()) {
                    *c -= proj * p;
                }
            }
        }

        let norm = safe_l2_norm(cur);
        if norm > 1e-14 {
            let inv = 1.0 / norm;
            for v in cur.iter_mut() {
                *v *= inv;
            }
        } else {
            let mut filled = false;
            for _attempt in 0..4 {
                for v in cur.iter_mut() {
                    *v = next_standard_normal(rng);
                }
                for _pass in 0..2 {
                    for prev in prev_basis.iter() {
                        let proj = dot(prev, cur);
                        for (c, &p) in cur.iter_mut().zip(prev.iter()) {
                            *c -= proj * p;
                        }
                    }
                }
                let n2 = safe_l2_norm(cur);
                if n2 > 1e-14 {
                    let inv = 1.0 / n2;
                    for v in cur.iter_mut() {
                        *v *= inv;
                    }
                    filled = true;
                    break;
                }
            }
            if !filled {
                for v in cur.iter_mut() {
                    *v = 0.0;
                }
            }
        }
    }
}

/// Cyclic Jacobi eigensolver for a dense symmetric `n × n` matrix stored row-major.
///
/// Uses Rutishauser incremental similarity rotations with `hypot` overflow protection and
/// returns the diagonal eigenvalues upon convergence.
pub(super) fn symmetric_jacobi_eigenvalues(a: &mut [f64], n: usize) -> InspectResult<Vec<f64>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if a.len() != n * n {
        return Err(InspectError::InvalidArgument(
            "symmetric_jacobi_eigenvalues buffer size mismatch",
        ));
    }
    if n == 1 {
        let v = a[0];
        if !v.is_finite() {
            return Err(InspectError::InvalidArgument(
                "symmetric_jacobi_eigenvalues encountered non-finite entry",
            ));
        }
        return Ok(vec![v]);
    }

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut diag_scale = 0.0f64;
        for i in 0..n {
            let d = a[i * n + i].abs();
            if d > diag_scale {
                diag_scale = d;
            }
        }
        let scale_ref = diag_scale.max(1e-30);

        let mut max_off = 0.0f64;
        for p in 0..n {
            let row_p = p * n;
            for q in (p + 1)..n {
                let off = a[row_p + q].abs();
                if off > max_off {
                    max_off = off;
                }
            }
        }
        if max_off <= 1e-15 * scale_ref {
            break;
        }

        let pair_eps = 1e-16 * scale_ref;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= pair_eps {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let rho = s / (1.0 + c);

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let g = a[r * n + p];
                    let h = a[r * n + q];
                    let new_rp = g - s * (h + rho * g);
                    let new_rq = h + s * (g - rho * h);
                    a[r * n + p] = new_rp;
                    a[p * n + r] = new_rp;
                    a[r * n + q] = new_rq;
                    a[q * n + r] = new_rq;
                }
            }
        }
    }

    let mut eigs = Vec::with_capacity(n);
    for i in 0..n {
        let lam = a[i * n + i];
        if !lam.is_finite() {
            return Err(InspectError::InvalidArgument(
                "symmetric_jacobi_eigenvalues produced non-finite eigenvalue",
            ));
        }
        eigs.push(lam);
    }
    Ok(eigs)
}
