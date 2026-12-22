use synop_dtype::PhiloxRng;

use crate::session::{InspectError, InspectResult};

use super::{FiniteDiffMethod, GradCheckConfig, GradCheckReport, GradientChecker};

impl GradientChecker {
    /// Creates a new [`GradientChecker`] with the given [`GradCheckConfig`].
    #[inline]
    pub const fn new(config: GradCheckConfig) -> Self {
        Self { config }
    }

    /// Returns a reference to the active [`GradCheckConfig`].
    #[inline]
    pub const fn config(&self) -> &GradCheckConfig {
        &self.config
    }

    /// Computes the numerical gradient of a scalar-valued function `f: R^n -> R` at `x`.
    ///
    /// Stencils:
    /// - [`FiniteDiffMethod::Forward1st`]: `(f(x + h e_i) - f(x)) / h`
    /// - [`FiniteDiffMethod::Central2nd`]: `(f(x + h e_i) - f(x - h e_i)) / (2 h)`
    /// - [`FiniteDiffMethod::Richardson4th`]:
    ///   `(-f(x + h e_i) + 8 f(x + (h/2) e_i) - 8 f(x - (h/2) e_i) + f(x - h e_i)) / (6 h)`
    pub fn numerical_scalar_grad(
        &self,
        x: &[f64],
        f: impl Fn(&[f64]) -> InspectResult<f64>,
    ) -> InspectResult<Vec<f64>> {
        self.config.validate_eps()?;
        if x.is_empty() {
            return Err(InspectError::EmptyObservation(
                "numerical_scalar_grad requires non-empty input vector x",
            ));
        }

        let h = self.config.eps;
        let half_h = 0.5 * h;
        let mut xp = x.to_vec();
        let mut grad = Vec::with_capacity(x.len());

        match self.config.method {
            FiniteDiffMethod::Forward1st => {
                let fx = f(x)?;
                for i in 0..x.len() {
                    let orig = xp[i];
                    xp[i] = orig + h;
                    let fp = f(&xp)?;
                    xp[i] = orig;
                    grad.push((fp - fx) / h);
                }
            }
            FiniteDiffMethod::Central2nd => {
                for i in 0..x.len() {
                    let orig = xp[i];
                    xp[i] = orig + h;
                    let fp = f(&xp)?;
                    xp[i] = orig - h;
                    let fm = f(&xp)?;
                    xp[i] = orig;
                    grad.push((fp - fm) / (2.0 * h));
                }
            }
            FiniteDiffMethod::Richardson4th => {
                for i in 0..x.len() {
                    let orig = xp[i];
                    xp[i] = orig + h;
                    let f_ph = f(&xp)?;
                    xp[i] = orig + half_h;
                    let f_ph2 = f(&xp)?;
                    xp[i] = orig - half_h;
                    let f_mh2 = f(&xp)?;
                    xp[i] = orig - h;
                    let f_mh = f(&xp)?;
                    xp[i] = orig;
                    // Algebraically identical to (-f(x+h) + 8 f(x+h/2) - 8 f(x-h/2) + f(x-h)) / (6h),
                    // grouped as paired differences to cancel large constant offsets cleanly.
                    let deriv = (8.0 * (f_ph2 - f_mh2) - (f_ph - f_mh)) / (6.0 * h);
                    grad.push(deriv);
                }
            }
        }

        Ok(grad)
    }

    /// Verifies `analytic_grad` against the finite-difference gradient of scalar `f` at `x`.
    ///
    /// Enforces `|a_i - n_i| <= atol + rtol * |n_i|` for every coordinate and immediately
    /// rejects any NaN or infinite values (`passed = false`, `non_finite_count > 0`).
    pub fn check_scalar_grad(
        &self,
        x: &[f64],
        analytic_grad: &[f64],
        f: impl Fn(&[f64]) -> InspectResult<f64>,
    ) -> InspectResult<GradCheckReport> {
        self.config.validate_fd()?;
        if x.is_empty() {
            return Err(InspectError::EmptyObservation(
                "check_scalar_grad requires non-empty input vector x",
            ));
        }
        if x.len() != analytic_grad.len() {
            return Err(InspectError::InvalidArgumentDetail(format!(
                "check_scalar_grad length mismatch: x.len()={} vs analytic_grad.len()={}",
                x.len(),
                analytic_grad.len()
            )));
        }

        let numeric = self.numerical_scalar_grad(x, f)?;
        Ok(compare_vectors(
            self.config.method,
            analytic_grad,
            numeric,
            self.config.atol,
            self.config.rtol,
        ))
    }

    /// Computes the numerical row-major Jacobian `J in R^{out_dim x in_dim}` of `f_vec: R^n -> R^m`.
    pub fn numerical_jacobian(
        &self,
        x: &[f64],
        out_dim: usize,
        f_vec: impl Fn(&[f64]) -> InspectResult<Vec<f64>>,
    ) -> InspectResult<Vec<f64>> {
        self.config.validate_eps()?;
        let in_dim = x.len();
        if in_dim == 0 {
            return Err(InspectError::EmptyObservation(
                "numerical_jacobian requires non-empty input vector x",
            ));
        }
        if out_dim == 0 {
            return Err(InspectError::InvalidArgument(
                "numerical_jacobian requires out_dim > 0",
            ));
        }
        let total = out_dim.checked_mul(in_dim).ok_or(InspectError::InvalidArgument(
            "numerical_jacobian dimensions overflow usize",
        ))?;

        let h = self.config.eps;
        let half_h = 0.5 * h;
        let mut xp = x.to_vec();
        let mut jac = vec![0.0f64; total];

        match self.config.method {
            FiniteDiffMethod::Forward1st => {
                let f0 = eval_vec_checked(&f_vec, x, out_dim, "numerical_jacobian f(x)")?;
                for c in 0..in_dim {
                    let orig = xp[c];
                    xp[c] = orig + h;
                    let fp = eval_vec_checked(&f_vec, &xp, out_dim, "numerical_jacobian f(x+h)")?;
                    xp[c] = orig;
                    for r in 0..out_dim {
                        jac[r * in_dim + c] = (fp[r] - f0[r]) / h;
                    }
                }
            }
            FiniteDiffMethod::Central2nd => {
                for c in 0..in_dim {
                    let orig = xp[c];
                    xp[c] = orig + h;
                    let fp = eval_vec_checked(&f_vec, &xp, out_dim, "numerical_jacobian f(x+h)")?;
                    xp[c] = orig - h;
                    let fm = eval_vec_checked(&f_vec, &xp, out_dim, "numerical_jacobian f(x-h)")?;
                    xp[c] = orig;
                    for r in 0..out_dim {
                        jac[r * in_dim + c] = (fp[r] - fm[r]) / (2.0 * h);
                    }
                }
            }
            FiniteDiffMethod::Richardson4th => {
                for c in 0..in_dim {
                    let orig = xp[c];
                    xp[c] = orig + h;
                    let f_ph = eval_vec_checked(&f_vec, &xp, out_dim, "numerical_jacobian f(x+h)")?;
                    xp[c] = orig + half_h;
                    let f_ph2 =
                        eval_vec_checked(&f_vec, &xp, out_dim, "numerical_jacobian f(x+h/2)")?;
                    xp[c] = orig - half_h;
                    let f_mh2 =
                        eval_vec_checked(&f_vec, &xp, out_dim, "numerical_jacobian f(x-h/2)")?;
                    xp[c] = orig - h;
                    let f_mh = eval_vec_checked(&f_vec, &xp, out_dim, "numerical_jacobian f(x-h)")?;
                    xp[c] = orig;
                    for r in 0..out_dim {
                        jac[r * in_dim + c] =
                            (8.0 * (f_ph2[r] - f_mh2[r]) - (f_ph[r] - f_mh[r])) / (6.0 * h);
                    }
                }
            }
        }

        Ok(jac)
    }

    /// Verifies a row-major analytic Jacobian `J in R^{out_dim x x.len()}` against finite
    /// differences of `f_vec: R^n -> R^m`.
    pub fn check_jacobian(
        &self,
        x: &[f64],
        out_dim: usize,
        analytic_jac_row_major: &[f64],
        f_vec: impl Fn(&[f64]) -> InspectResult<Vec<f64>>,
    ) -> InspectResult<GradCheckReport> {
        self.config.validate_fd()?;
        let in_dim = x.len();
        if in_dim == 0 {
            return Err(InspectError::EmptyObservation(
                "check_jacobian requires non-empty input vector x",
            ));
        }
        if out_dim == 0 {
            return Err(InspectError::InvalidArgument(
                "check_jacobian requires out_dim > 0",
            ));
        }
        let expected_len = out_dim.checked_mul(in_dim).ok_or(InspectError::InvalidArgument(
            "check_jacobian dimensions overflow usize",
        ))?;
        if analytic_jac_row_major.len() != expected_len {
            return Err(InspectError::InvalidArgumentDetail(format!(
                "check_jacobian length mismatch: expected out_dim*in_dim={} ({}x{}), got {}",
                expected_len,
                out_dim,
                in_dim,
                analytic_jac_row_major.len()
            )));
        }

        let numeric_jac = self.numerical_jacobian(x, out_dim, f_vec)?;
        Ok(compare_vectors(
            self.config.method,
            analytic_jac_row_major,
            numeric_jac,
            self.config.atol,
            self.config.rtol,
        ))
    }
}

// ============================================================================
// Internal Numerical Helpers (0-unsafe, 0-unwrap, total_cmp-clean)
// ============================================================================

#[inline]
pub(super) fn max_finite(a: f64, b: f64) -> f64 {
    if a.total_cmp(&b).is_gt() {
        a
    } else {
        b
    }
}

#[inline]
fn relative_error(abs_err: f64, numeric: f64, analytic: f64) -> f64 {
    if abs_err == 0.0 {
        return 0.0;
    }
    let num_abs = numeric.abs();
    if num_abs > 1e-12 {
        abs_err / num_abs
    } else {
        abs_err / max_finite(analytic.abs(), 1e-12)
    }
}

#[inline]
pub(super) fn count_non_finite(values: &[f64]) -> usize {
    values.iter().filter(|v| !v.is_finite()).count()
}

pub(super) fn fill_shifted(dst: &mut [f64], x: &[f64], v: &[f64], step: f64) {
    for ((out, &xi), &vi) in dst.iter_mut().zip(x.iter()).zip(v.iter()) {
        *out = xi + step * vi;
    }
}

pub(super) fn eval_vec_checked(
    f: &impl Fn(&[f64]) -> InspectResult<Vec<f64>>,
    input: &[f64],
    expected_len: usize,
    context: &'static str,
) -> InspectResult<Vec<f64>> {
    let out = f(input)?;
    if out.len() != expected_len {
        return Err(InspectError::InvalidArgumentDetail(format!(
            "{context}: expected output length {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

/// Compensated (Kahan) inner product for reduced summation rounding error.
pub(super) fn kahan_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let prod = x * y;
        let y_corr = prod - comp;
        let t = sum + y_corr;
        comp = (t - sum) - y_corr;
        sum = t;
    }
    sum
}

/// Deterministic isotropic `N(0, 1)` probe vector generated via Box-Muller on L0 [`PhiloxRng`].
pub(super) fn sample_gaussian_vec(rng: &mut PhiloxRng, len: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let u1 = rng.next_open01_f64();
        let u2 = rng.next_open01_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = core::f64::consts::TAU * u2;
        out.push(r * theta.cos());
        i += 1;
        if i < len {
            out.push(r * theta.sin());
            i += 1;
        }
    }
    out
}

pub(super) fn compare_vectors(
    method: FiniteDiffMethod,
    analytic: &[f64],
    numeric: Vec<f64>,
    atol: f64,
    rtol: f64,
) -> GradCheckReport {
    let n = analytic.len();
    let mut passed = true;
    let mut non_finite_count = 0usize;
    let mut first_non_finite: Option<usize> = None;

    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;
    let mut sum_abs_err = 0.0f64;

    let mut worst_abs_idx = 0usize;
    let mut worst_abs_val = -1.0f64;

    let mut worst_fail_idx: Option<usize> = None;
    let mut worst_fail_ratio = -1.0f64;
    let mut worst_fail_abs = -1.0f64;

    for (i, (&a, &num)) in analytic.iter().zip(numeric.iter()).enumerate() {
        if !a.is_finite() || !num.is_finite() {
            non_finite_count += 1;
            passed = false;
            if first_non_finite.is_none() {
                first_non_finite = Some(i);
            }
            continue;
        }

        let abs_err = (a - num).abs();
        let rel_err = relative_error(abs_err, num, a);
        sum_abs_err += abs_err;

        if abs_err.total_cmp(&max_abs_err).is_gt() {
            max_abs_err = abs_err;
        }
        if rel_err.total_cmp(&max_rel_err).is_gt() {
            max_rel_err = rel_err;
        }
        if abs_err.total_cmp(&worst_abs_val).is_gt() {
            worst_abs_val = abs_err;
            worst_abs_idx = i;
        }

        let tol = atol + rtol * num.abs();
        if abs_err > tol {
            passed = false;
            let ratio = if tol > 0.0 {
                abs_err / tol
            } else {
                f64::INFINITY
            };
            let better = worst_fail_idx.is_none()
                || ratio.total_cmp(&worst_fail_ratio).is_gt()
                || (ratio.total_cmp(&worst_fail_ratio).is_eq()
                    && abs_err.total_cmp(&worst_fail_abs).is_gt());
            if better {
                worst_fail_idx = Some(i);
                worst_fail_ratio = ratio;
                worst_fail_abs = abs_err;
            }
        }
    }

    let worst_index = if let Some(idx) = first_non_finite {
        idx
    } else if let Some(idx) = worst_fail_idx {
        idx
    } else {
        worst_abs_idx
    };

    let mean_abs_err = if non_finite_count > 0 {
        max_abs_err = f64::INFINITY;
        max_rel_err = f64::INFINITY;
        f64::INFINITY
    } else if n == 0 {
        0.0
    } else {
        sum_abs_err / (n as f64)
    };

    let analytic_at_worst = analytic.get(worst_index).copied().unwrap_or(0.0);
    let numeric_at_worst = numeric.get(worst_index).copied().unwrap_or(0.0);

    GradCheckReport {
        method,
        num_elements: n,
        passed,
        max_abs_err,
        max_rel_err,
        mean_abs_err,
        worst_index,
        analytic_at_worst,
        numeric_at_worst,
        non_finite_count,
        numeric_grad: numeric,
    }
}
