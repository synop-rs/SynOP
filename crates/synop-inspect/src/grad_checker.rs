//! Higher-order numerical gradient, Jacobian, matrix-free adjoint (JVP/VJP),
//! Hessian symmetry, grad-of-grad (HVP), and bitwise determinism verifier.
//!
//! Provides `#![forbid(unsafe_code)]`, zero-external-dependency verification
//! primitives built on L0 deterministic [`synop_dtype::PhiloxRng`] probes:
//! - 1st-order forward, 2nd-order central, and 4th-order Richardson-extrapolated
//!   finite differences (`O(h)`, `O(h^2)`, `O(h^4)`) for scalar losses, vector
//!   Jacobians, and directional Hessian-vector products (`check_gradgrad`).
//! - Matrix-free `O(1)` adjoint consistency verification
//!   `<J v, u> == <v, J^T u>` and Hessian symmetry `<u, H v> == <v, H u>`.
//! - Bitwise (`f64::to_bits`) determinism, non-finite, and subnormal detection.
//! - Direct emission of structured findings into [`InspectReport`].

use synop_dtype::{PhiloxRng, RngDomain};

use crate::session::{InspectError, InspectResult};
use crate::telemetry_reports::{InspectReport, SeverityLevel};

// Domain sub-tags folded into `PhiloxRng` for independent probe streams.
const ADJOINT_PROBE_TAG: u64 = 0x4144_4A4F_494E_5401;
const HESSIAN_SYM_PROBE_TAG: u64 = 0x4845_5353_5359_4D02;

/// Finite-difference stencil order for numerical differentiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FiniteDiffMethod {
    /// 1st-order forward difference: `(f(x + h e_i) - f(x)) / h`, truncation error `O(h)`.
    Forward1st,
    /// 2nd-order central difference: `(f(x + h e_i) - f(x - h e_i)) / (2 h)`, truncation error `O(h^2)`.
    Central2nd,
    /// 4th-order Richardson extrapolation of central differences:
    /// `(-f(x + h e_i) + 8 f(x + (h/2) e_i) - 8 f(x - (h/2) e_i) + f(x - h e_i)) / (6 h)`,
    /// truncation error `O(h^4)`.
    #[default]
    Richardson4th,
}

impl FiniteDiffMethod {
    /// Recommended default step size `h` for this stencil in `f64` arithmetic.
    #[inline]
    pub const fn default_eps(self) -> f64 {
        match self {
            Self::Forward1st => 1e-6,
            Self::Central2nd => 1e-4,
            Self::Richardson4th => 1e-3,
        }
    }

    /// Formal truncation-error order of the stencil (`1`, `2`, or `4`).
    #[inline]
    pub const fn order(self) -> u32 {
        match self {
            Self::Forward1st => 1,
            Self::Central2nd => 2,
            Self::Richardson4th => 4,
        }
    }

    /// Human-readable method name for diagnostics.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Forward1st => "Forward1st",
            Self::Central2nd => "Central2nd",
            Self::Richardson4th => "Richardson4th",
        }
    }
}

/// Configuration for [`GradientChecker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradCheckConfig {
    /// Finite-difference stencil method (default: [`FiniteDiffMethod::Richardson4th`]).
    pub method: FiniteDiffMethod,
    /// Step size `h` (default: `1e-4` for [`FiniteDiffMethod::Central2nd`], `1e-3` for [`FiniteDiffMethod::Richardson4th`]).
    pub eps: f64,
    /// Relative tolerance `rtol` in `|a - n| <= atol + rtol * |n|` (default: `1e-4`).
    pub rtol: f64,
    /// Absolute tolerance `atol` in `|a - n| <= atol + rtol * |n|` (default: `1e-5`).
    pub atol: f64,
    /// Number of deterministic [`PhiloxRng`] probe pairs for adjoint and Hessian symmetry checks (default: `16`).
    pub adjoint_probes: usize,
    /// Number of repeated evaluations for determinism and finiteness verification (default: `4`).
    pub determinism_trials: usize,
    /// Deterministic seed for [`PhiloxRng`] probe generation (default: `0x6AAD_C4EC`).
    pub seed: u64,
}

impl GradCheckConfig {
    /// Default deterministic probe seed.
    pub const DEFAULT_SEED: u64 = 0x6AAD_C4EC;

    /// Constructs a configuration using the recommended step size for `method`.
    #[inline]
    pub const fn for_method(method: FiniteDiffMethod) -> Self {
        Self {
            method,
            eps: method.default_eps(),
            rtol: 1e-4,
            atol: 1e-5,
            adjoint_probes: 16,
            determinism_trials: 4,
            seed: Self::DEFAULT_SEED,
        }
    }

    /// Validates all fields of the configuration.
    pub fn validate(&self) -> InspectResult<()> {
        self.validate_fd()?;
        self.validate_probes()?;
        self.validate_determinism()?;
        Ok(())
    }

    fn validate_tolerances(&self) -> InspectResult<()> {
        if !self.rtol.is_finite() || self.rtol < 0.0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::rtol must be finite and >= 0.0",
            ));
        }
        if !self.atol.is_finite() || self.atol < 0.0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::atol must be finite and >= 0.0",
            ));
        }
        Ok(())
    }

    fn validate_eps(&self) -> InspectResult<()> {
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::eps must be finite and > 0.0",
            ));
        }
        Ok(())
    }

    fn validate_fd(&self) -> InspectResult<()> {
        self.validate_eps()?;
        self.validate_tolerances()
    }

    fn validate_probes(&self) -> InspectResult<()> {
        self.validate_tolerances()?;
        if self.adjoint_probes == 0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::adjoint_probes must be > 0",
            ));
        }
        Ok(())
    }

    fn validate_determinism(&self) -> InspectResult<()> {
        if self.determinism_trials == 0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::determinism_trials must be > 0",
            ));
        }
        Ok(())
    }
}

impl Default for GradCheckConfig {
    fn default() -> Self {
        Self::for_method(FiniteDiffMethod::Richardson4th)
    }
}

/// Summary report comparing analytic vs. numerical gradients, Jacobians, or HVPs.
#[derive(Debug, Clone)]
pub struct GradCheckReport {
    pub method: FiniteDiffMethod,
    pub num_elements: usize,
    pub passed: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub mean_abs_err: f64,
    pub worst_index: usize,
    pub analytic_at_worst: f64,
    pub numeric_at_worst: f64,
    pub non_finite_count: usize,
    pub numeric_grad: Vec<f64>,
}

/// Summary report for matrix-free JVP/VJP adjoint consistency (`<J v, u> == <v, J^T u>`).
#[derive(Debug, Clone, Copy)]
pub struct AdjointCheckReport {
    pub num_probes: usize,
    pub passed: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub worst_probe: usize,
    pub jvp_dot_at_worst: f64,
    pub vjp_dot_at_worst: f64,
    pub non_finite_count: usize,
}

/// Summary report for Hessian symmetry (`<u, H v> == <v, H u>`).
#[derive(Debug, Clone, Copy)]
pub struct HessianSymmetryReport {
    pub num_probes: usize,
    pub passed: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub worst_probe: usize,
    pub u_h_v_at_worst: f64,
    pub v_h_u_at_worst: f64,
}

/// Summary report for bitwise determinism, finiteness, and subnormal detection.
#[derive(Debug, Clone, Copy)]
pub struct DeterminismCheckReport {
    pub trials: usize,
    pub bitwise_deterministic: bool,
    pub max_drift: f64,
    pub non_finite_count: usize,
    pub subnormal_count: usize,
}

/// Numerical gradient, Jacobian, adjoint, Hessian, and determinism verifier.
#[derive(Debug, Clone, Copy)]
pub struct GradientChecker {
    config: GradCheckConfig,
}

impl Default for GradientChecker {
    fn default() -> Self {
        Self::new(GradCheckConfig::default())
    }
}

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

    /// Matrix-free `O(1)` adjoint consistency test verifying `<J v_k, u_k> == <v_k, J^T u_k>`
    /// across `config.adjoint_probes` deterministic [`PhiloxRng`] Gaussian probe pairs
    /// `(v_k in R^{in_dim}, u_k in R^{out_dim})`.
    pub fn check_adjoint_vjp_jvp(
        &self,
        in_dim: usize,
        out_dim: usize,
        jvp_fn: impl Fn(&[f64]) -> InspectResult<Vec<f64>>,
        vjp_fn: impl Fn(&[f64]) -> InspectResult<Vec<f64>>,
    ) -> InspectResult<AdjointCheckReport> {
        self.config.validate_probes()?;
        if in_dim == 0 || out_dim == 0 {
            return Err(InspectError::InvalidArgument(
                "check_adjoint_vjp_jvp requires in_dim > 0 and out_dim > 0",
            ));
        }

        let mut rng = PhiloxRng::from_seed(self.config.seed, RngDomain::TELEMETRY)
            .fork(ADJOINT_PROBE_TAG);
        let num_probes = self.config.adjoint_probes;

        let mut passed = true;
        let mut non_finite_count = 0usize;
        let mut first_non_finite: Option<(usize, f64, f64)> = None;
        let mut max_abs_err = 0.0f64;
        let mut max_rel_err = 0.0f64;

        let mut worst_abs_probe = 0usize;
        let mut worst_abs_val = -1.0f64;
        let mut worst_abs_pair = (0.0f64, 0.0f64);

        let mut worst_fail_probe: Option<(usize, f64, f64, f64, f64)> = None;

        for k in 0..num_probes {
            let v = sample_gaussian_vec(&mut rng, in_dim);
            let u = sample_gaussian_vec(&mut rng, out_dim);

            let jv = eval_vec_checked(&jvp_fn, &v, out_dim, "check_adjoint_vjp_jvp jvp_fn")?;
            let jtu = eval_vec_checked(&vjp_fn, &u, in_dim, "check_adjoint_vjp_jvp vjp_fn")?;

            let slice_nf = count_non_finite(&jv) + count_non_finite(&jtu);
            let jvp_dot = kahan_dot(&jv, &u);
            let vjp_dot = kahan_dot(&v, &jtu);

            if slice_nf > 0 || !jvp_dot.is_finite() || !vjp_dot.is_finite() {
                non_finite_count += slice_nf.max(1);
                passed = false;
                if first_non_finite.is_none() {
                    first_non_finite = Some((k, jvp_dot, vjp_dot));
                }
                continue;
            }

            let abs_err = (jvp_dot - vjp_dot).abs();
            let scale = max_finite(jvp_dot.abs(), vjp_dot.abs());
            let rel_err = if abs_err == 0.0 {
                0.0
            } else {
                abs_err / max_finite(scale, 1e-12)
            };

            if abs_err.total_cmp(&max_abs_err).is_gt() {
                max_abs_err = abs_err;
            }
            if rel_err.total_cmp(&max_rel_err).is_gt() {
                max_rel_err = rel_err;
            }
            if abs_err.total_cmp(&worst_abs_val).is_gt() {
                worst_abs_val = abs_err;
                worst_abs_probe = k;
                worst_abs_pair = (jvp_dot, vjp_dot);
            }

            let tol = self.config.atol + self.config.rtol * scale;
            if abs_err > tol {
                passed = false;
                let ratio = if tol > 0.0 {
                    abs_err / tol
                } else {
                    f64::INFINITY
                };
                let replace = match worst_fail_probe {
                    None => true,
                    Some((_, best_ratio, best_abs, _, _)) => {
                        ratio.total_cmp(&best_ratio).is_gt()
                            || (ratio.total_cmp(&best_ratio).is_eq()
                                && abs_err.total_cmp(&best_abs).is_gt())
                    }
                };
                if replace {
                    worst_fail_probe = Some((k, ratio, abs_err, jvp_dot, vjp_dot));
                }
            }
        }

        let (worst_probe, jvp_dot_at_worst, vjp_dot_at_worst) =
            if let Some((idx, jd, vd)) = first_non_finite {
                max_abs_err = f64::INFINITY;
                max_rel_err = f64::INFINITY;
                (idx, jd, vd)
            } else if let Some((idx, _, _, jd, vd)) = worst_fail_probe {
                (idx, jd, vd)
            } else {
                (worst_abs_probe, worst_abs_pair.0, worst_abs_pair.1)
            };

        Ok(AdjointCheckReport {
            num_probes,
            passed,
            max_abs_err,
            max_rel_err,
            worst_probe,
            jvp_dot_at_worst,
            vjp_dot_at_worst,
            non_finite_count,
        })
    }

    /// Verifies Hessian symmetry `<u_k, H v_k> == <v_k, H u_k>` across `config.adjoint_probes`
    /// deterministic [`PhiloxRng`] Gaussian probe pairs `(u_k, v_k) in R^{dim} x R^{dim}`.
    pub fn check_hessian_symmetry(
        &self,
        dim: usize,
        hvp_fn: impl Fn(&[f64]) -> InspectResult<Vec<f64>>,
    ) -> InspectResult<HessianSymmetryReport> {
        self.config.validate_probes()?;
        if dim == 0 {
            return Err(InspectError::InvalidArgument(
                "check_hessian_symmetry requires dim > 0",
            ));
        }

        let mut rng = PhiloxRng::from_seed(self.config.seed, RngDomain::TELEMETRY)
            .fork(HESSIAN_SYM_PROBE_TAG);
        let num_probes = self.config.adjoint_probes;

        let mut passed = true;
        let mut first_non_finite: Option<(usize, f64, f64)> = None;
        let mut max_abs_err = 0.0f64;
        let mut max_rel_err = 0.0f64;

        let mut worst_abs_probe = 0usize;
        let mut worst_abs_val = -1.0f64;
        let mut worst_abs_pair = (0.0f64, 0.0f64);

        let mut worst_fail_probe: Option<(usize, f64, f64, f64, f64)> = None;

        for k in 0..num_probes {
            let u = sample_gaussian_vec(&mut rng, dim);
            let v = sample_gaussian_vec(&mut rng, dim);

            let hv = eval_vec_checked(&hvp_fn, &v, dim, "check_hessian_symmetry H v")?;
            let hu = eval_vec_checked(&hvp_fn, &u, dim, "check_hessian_symmetry H u")?;

            let slice_nf = count_non_finite(&hv) + count_non_finite(&hu);
            let u_h_v = kahan_dot(&u, &hv);
            let v_h_u = kahan_dot(&v, &hu);

            if slice_nf > 0 || !u_h_v.is_finite() || !v_h_u.is_finite() {
                passed = false;
                if first_non_finite.is_none() {
                    first_non_finite = Some((k, u_h_v, v_h_u));
                }
                continue;
            }

            let abs_err = (u_h_v - v_h_u).abs();
            let scale = max_finite(u_h_v.abs(), v_h_u.abs());
            let rel_err = if abs_err == 0.0 {
                0.0
            } else {
                abs_err / max_finite(scale, 1e-12)
            };

            if abs_err.total_cmp(&max_abs_err).is_gt() {
                max_abs_err = abs_err;
            }
            if rel_err.total_cmp(&max_rel_err).is_gt() {
                max_rel_err = rel_err;
            }
            if abs_err.total_cmp(&worst_abs_val).is_gt() {
                worst_abs_val = abs_err;
                worst_abs_probe = k;
                worst_abs_pair = (u_h_v, v_h_u);
            }

            let tol = self.config.atol + self.config.rtol * scale;
            if abs_err > tol {
                passed = false;
                let ratio = if tol > 0.0 {
                    abs_err / tol
                } else {
                    f64::INFINITY
                };
                let replace = match worst_fail_probe {
                    None => true,
                    Some((_, best_ratio, best_abs, _, _)) => {
                        ratio.total_cmp(&best_ratio).is_gt()
                            || (ratio.total_cmp(&best_ratio).is_eq()
                                && abs_err.total_cmp(&best_abs).is_gt())
                    }
                };
                if replace {
                    worst_fail_probe = Some((k, ratio, abs_err, u_h_v, v_h_u));
                }
            }
        }

        let (worst_probe, u_h_v_at_worst, v_h_u_at_worst) =
            if let Some((idx, uhv, vhu)) = first_non_finite {
                max_abs_err = f64::INFINITY;
                max_rel_err = f64::INFINITY;
                (idx, uhv, vhu)
            } else if let Some((idx, _, _, uhv, vhu)) = worst_fail_probe {
                (idx, uhv, vhu)
            } else {
                (worst_abs_probe, worst_abs_pair.0, worst_abs_pair.1)
            };

        Ok(HessianSymmetryReport {
            num_probes,
            passed,
            max_abs_err,
            max_rel_err,
            worst_probe,
            u_h_v_at_worst,
            v_h_u_at_worst,
        })
    }

    /// Verifies an analytic Hessian-vector product `H(x) v` against directional finite
    /// differences of `grad_fn(x + t v)` with respect to scalar `t` at `t = 0`.
    pub fn check_gradgrad(
        &self,
        x: &[f64],
        v: &[f64],
        analytic_hvp: &[f64],
        grad_fn: impl Fn(&[f64]) -> InspectResult<Vec<f64>>,
    ) -> InspectResult<GradCheckReport> {
        self.config.validate_fd()?;
        let dim = x.len();
        if dim == 0 {
            return Err(InspectError::EmptyObservation(
                "check_gradgrad requires non-empty input vector x",
            ));
        }
        if v.len() != dim {
            return Err(InspectError::InvalidArgumentDetail(format!(
                "check_gradgrad direction length mismatch: x.len()={} vs v.len()={}",
                dim,
                v.len()
            )));
        }
        if analytic_hvp.len() != dim {
            return Err(InspectError::InvalidArgumentDetail(format!(
                "check_gradgrad analytic_hvp length mismatch: x.len()={} vs analytic_hvp.len()={}",
                dim,
                analytic_hvp.len()
            )));
        }

        let h = self.config.eps;
        let half_h = 0.5 * h;
        let mut x_buf = vec![0.0f64; dim];
        let mut numeric_hvp = vec![0.0f64; dim];

        match self.config.method {
            FiniteDiffMethod::Forward1st => {
                let g0 = eval_vec_checked(&grad_fn, x, dim, "check_gradgrad grad(x)")?;
                fill_shifted(&mut x_buf, x, v, h);
                let gp = eval_vec_checked(&grad_fn, &x_buf, dim, "check_gradgrad grad(x+hv)")?;
                for i in 0..dim {
                    numeric_hvp[i] = (gp[i] - g0[i]) / h;
                }
            }
            FiniteDiffMethod::Central2nd => {
                fill_shifted(&mut x_buf, x, v, h);
                let gp = eval_vec_checked(&grad_fn, &x_buf, dim, "check_gradgrad grad(x+hv)")?;
                fill_shifted(&mut x_buf, x, v, -h);
                let gm = eval_vec_checked(&grad_fn, &x_buf, dim, "check_gradgrad grad(x-hv)")?;
                for i in 0..dim {
                    numeric_hvp[i] = (gp[i] - gm[i]) / (2.0 * h);
                }
            }
            FiniteDiffMethod::Richardson4th => {
                fill_shifted(&mut x_buf, x, v, h);
                let g_ph = eval_vec_checked(&grad_fn, &x_buf, dim, "check_gradgrad grad(x+hv)")?;
                fill_shifted(&mut x_buf, x, v, half_h);
                let g_ph2 =
                    eval_vec_checked(&grad_fn, &x_buf, dim, "check_gradgrad grad(x+(h/2)v)")?;
                fill_shifted(&mut x_buf, x, v, -half_h);
                let g_mh2 =
                    eval_vec_checked(&grad_fn, &x_buf, dim, "check_gradgrad grad(x-(h/2)v)")?;
                fill_shifted(&mut x_buf, x, v, -h);
                let g_mh = eval_vec_checked(&grad_fn, &x_buf, dim, "check_gradgrad grad(x-hv)")?;
                for i in 0..dim {
                    numeric_hvp[i] =
                        (8.0 * (g_ph2[i] - g_mh2[i]) - (g_ph[i] - g_mh[i])) / (6.0 * h);
                }
            }
        }

        Ok(compare_vectors(
            self.config.method,
            analytic_hvp,
            numeric_hvp,
            self.config.atol,
            self.config.rtol,
        ))
    }

    /// Evaluates `eval_fn` `config.determinism_trials` times and checks exact IEEE-754
    /// `f64::to_bits()` equality against trial 0, maximum numerical drift, non-finite
    /// values (NaN/Inf), and subnormal numbers.
    pub fn check_determinism_and_finiteness(
        &self,
        eval_fn: impl Fn() -> InspectResult<Vec<f64>>,
    ) -> InspectResult<DeterminismCheckReport> {
        self.config.validate_determinism()?;
        let trials = self.config.determinism_trials;

        let baseline = eval_fn()?;
        if baseline.is_empty() {
            return Err(InspectError::EmptyObservation(
                "check_determinism_and_finiteness received empty output vector",
            ));
        }

        let mut bitwise_deterministic = true;
        let mut max_drift = 0.0f64;
        let mut non_finite_count = 0usize;
        let mut subnormal_count = 0usize;

        for &val in &baseline {
            if !val.is_finite() {
                non_finite_count += 1;
            } else if val.is_subnormal() {
                subnormal_count += 1;
            }
        }

        for trial in 1..trials {
            let cur = eval_fn()?;
            if cur.len() != baseline.len() {
                return Err(InspectError::InvalidArgumentDetail(format!(
                    "check_determinism_and_finiteness length drift on trial {}: baseline={} vs current={}",
                    trial,
                    baseline.len(),
                    cur.len()
                )));
            }

            for (&base_v, &cur_v) in baseline.iter().zip(cur.iter()) {
                if !cur_v.is_finite() {
                    non_finite_count += 1;
                } else if cur_v.is_subnormal() {
                    subnormal_count += 1;
                }

                if base_v.to_bits() != cur_v.to_bits() {
                    bitwise_deterministic = false;
                }

                if base_v.is_finite() && cur_v.is_finite() {
                    let drift = (base_v - cur_v).abs();
                    if drift.total_cmp(&max_drift).is_gt() {
                        max_drift = drift;
                    }
                } else if base_v.to_bits() != cur_v.to_bits() {
                    max_drift = f64::INFINITY;
                }
            }
        }

        Ok(DeterminismCheckReport {
            trials,
            bitwise_deterministic,
            max_drift,
            non_finite_count,
            subnormal_count,
        })
    }

    /// Appends structured diagnostic findings for a [`GradCheckReport`] into `out`.
    pub fn append_grad_findings(
        &self,
        path_id: u32,
        label: &str,
        report: &GradCheckReport,
        out: &mut InspectReport,
    ) {
        if report.non_finite_count > 0 {
            out.push_finding(
                SeverityLevel::Critical,
                "grad_check.non_finite",
                path_id,
                format!(
                    "[{label}] {} non-finite value(s) detected via {} (worst_idx={}, analytic={}, numeric={})",
                    report.non_finite_count,
                    report.method.name(),
                    report.worst_index,
                    report.analytic_at_worst,
                    report.numeric_at_worst
                ),
            );
        } else if !report.passed {
            out.push_finding(
                SeverityLevel::Critical,
                "grad_check.mismatch",
                path_id,
                format!(
                    "[{label}] gradient check FAILED via {} (max_abs_err={:.3e}, max_rel_err={:.3e}, worst_idx={}, analytic={:.6e}, numeric={:.6e}, atol={:.1e}, rtol={:.1e})",
                    report.method.name(),
                    report.max_abs_err,
                    report.max_rel_err,
                    report.worst_index,
                    report.analytic_at_worst,
                    report.numeric_at_worst,
                    self.config.atol,
                    self.config.rtol
                ),
            );
        } else {
            out.push_finding(
                SeverityLevel::Info,
                "grad_check.passed",
                path_id,
                format!(
                    "[{label}] gradient check PASSED via {} ({} elements, max_abs_err={:.3e}, max_rel_err={:.3e})",
                    report.method.name(),
                    report.num_elements,
                    report.max_abs_err,
                    report.max_rel_err
                ),
            );
        }
    }

    /// Appends structured diagnostic findings for an [`AdjointCheckReport`] into `out`.
    pub fn append_adjoint_findings(
        &self,
        path_id: u32,
        label: &str,
        report: &AdjointCheckReport,
        out: &mut InspectReport,
    ) {
        if report.non_finite_count > 0 {
            out.push_finding(
                SeverityLevel::Critical,
                "adjoint_check.non_finite",
                path_id,
                format!(
                    "[{label}] {} non-finite value(s) detected across {} adjoint probes (worst_probe={}, <Jv,u>={}, <v,J^Tu>={})",
                    report.non_finite_count,
                    report.num_probes,
                    report.worst_probe,
                    report.jvp_dot_at_worst,
                    report.vjp_dot_at_worst
                ),
            );
        } else if !report.passed {
            out.push_finding(
                SeverityLevel::Critical,
                "adjoint_check.mismatch",
                path_id,
                format!(
                    "[{label}] JVP/VJP adjoint check FAILED across {} probes (max_abs_err={:.3e}, max_rel_err={:.3e}, worst_probe={}, <Jv,u>={:.6e}, <v,J^Tu>={:.6e})",
                    report.num_probes,
                    report.max_abs_err,
                    report.max_rel_err,
                    report.worst_probe,
                    report.jvp_dot_at_worst,
                    report.vjp_dot_at_worst
                ),
            );
        } else {
            out.push_finding(
                SeverityLevel::Info,
                "adjoint_check.passed",
                path_id,
                format!(
                    "[{label}] JVP/VJP adjoint check PASSED across {} probes (max_abs_err={:.3e}, max_rel_err={:.3e})",
                    report.num_probes,
                    report.max_abs_err,
                    report.max_rel_err
                ),
            );
        }
    }

    /// Appends structured diagnostic findings for a [`HessianSymmetryReport`] into `out`.
    pub fn append_hessian_symmetry_findings(
        &self,
        path_id: u32,
        label: &str,
        report: &HessianSymmetryReport,
        out: &mut InspectReport,
    ) {
        if !report.passed {
            out.push_finding(
                SeverityLevel::Critical,
                "hessian_symmetry.mismatch",
                path_id,
                format!(
                    "[{label}] Hessian symmetry FAILED across {} probes (max_abs_err={:.3e}, max_rel_err={:.3e}, worst_probe={}, <u,Hv>={:.6e}, <v,Hu>={:.6e})",
                    report.num_probes,
                    report.max_abs_err,
                    report.max_rel_err,
                    report.worst_probe,
                    report.u_h_v_at_worst,
                    report.v_h_u_at_worst
                ),
            );
        } else {
            out.push_finding(
                SeverityLevel::Info,
                "hessian_symmetry.passed",
                path_id,
                format!(
                    "[{label}] Hessian symmetry PASSED across {} probes (max_abs_err={:.3e}, max_rel_err={:.3e})",
                    report.num_probes,
                    report.max_abs_err,
                    report.max_rel_err
                ),
            );
        }
    }

    /// Appends structured diagnostic findings for a [`DeterminismCheckReport`] into `out`.
    pub fn append_determinism_findings(
        &self,
        path_id: u32,
        label: &str,
        report: &DeterminismCheckReport,
        out: &mut InspectReport,
    ) {
        if report.non_finite_count > 0 {
            out.push_finding(
                SeverityLevel::Critical,
                "determinism.non_finite",
                path_id,
                format!(
                    "[{label}] {} non-finite value(s) across {} trials (bitwise_deterministic={}, max_drift={:.3e})",
                    report.non_finite_count,
                    report.trials,
                    report.bitwise_deterministic,
                    report.max_drift
                ),
            );
        }
        if !report.bitwise_deterministic {
            out.push_finding(
                SeverityLevel::Warn,
                "determinism.drift",
                path_id,
                format!(
                    "[{label}] non-deterministic output across {} trials (max_drift={:.3e})",
                    report.trials, report.max_drift
                ),
            );
        }
        if report.subnormal_count > 0 {
            out.push_finding(
                SeverityLevel::Warn,
                "determinism.subnormal",
                path_id,
                format!(
                    "[{label}] {} subnormal value(s) detected across {} trials",
                    report.subnormal_count, report.trials
                ),
            );
        }
        if report.non_finite_count == 0
            && report.bitwise_deterministic
            && report.subnormal_count == 0
        {
            out.push_finding(
                SeverityLevel::Info,
                "determinism.passed",
                path_id,
                format!(
                    "[{label}] bitwise deterministic & clean across {} trials",
                    report.trials
                ),
            );
        }
    }
}

// ============================================================================
// Internal Numerical Helpers (0-unsafe, 0-unwrap, total_cmp-clean)
// ============================================================================

#[inline]
fn max_finite(a: f64, b: f64) -> f64 {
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
fn count_non_finite(values: &[f64]) -> usize {
    values.iter().filter(|v| !v.is_finite()).count()
}

fn fill_shifted(dst: &mut [f64], x: &[f64], v: &[f64], step: f64) {
    for ((out, &xi), &vi) in dst.iter_mut().zip(x.iter()).zip(v.iter()) {
        *out = xi + step * vi;
    }
}

fn eval_vec_checked(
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
fn kahan_dot(a: &[f64], b: &[f64]) -> f64 {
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
fn sample_gaussian_vec(rng: &mut PhiloxRng, len: usize) -> Vec<f64> {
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

fn compare_vectors(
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

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// High-curvature scalar test function: `f(x) = sum_i (sin(x_i^2) + exp(0.7 * x_i))`.
    fn high_curvature_f(x: &[f64]) -> InspectResult<f64> {
        Ok(x.iter().map(|&xi| (xi * xi).sin() + (0.7 * xi).exp()).sum())
    }

    /// Exact analytic gradient of `high_curvature_f`: `2 x_i cos(x_i^2) + 0.7 exp(0.7 x_i)`.
    fn high_curvature_grad(x: &[f64]) -> Vec<f64> {
        x.iter()
            .map(|&xi| 2.0 * xi * (xi * xi).cos() + 0.7 * (0.7 * xi).exp())
            .collect()
    }

    #[test]
    fn richardson4th_beats_central2nd_on_high_curvature_at_coarse_h() {
        let x = [0.25, 0.8, -0.85, 0.82, -0.2];
        let analytic = high_curvature_grad(&x);
        let coarse_h = 1e-2;

        let central_cfg = GradCheckConfig {
            method: FiniteDiffMethod::Central2nd,
            eps: coarse_h,
            ..GradCheckConfig::for_method(FiniteDiffMethod::Central2nd)
        };
        let richardson_cfg = GradCheckConfig {
            method: FiniteDiffMethod::Richardson4th,
            eps: coarse_h,
            ..GradCheckConfig::for_method(FiniteDiffMethod::Richardson4th)
        };

        let central_rep = GradientChecker::new(central_cfg)
            .check_scalar_grad(&x, &analytic, high_curvature_f)
            .unwrap();
        let richardson_rep = GradientChecker::new(richardson_cfg)
            .check_scalar_grad(&x, &analytic, high_curvature_f)
            .unwrap();

        assert!(
            richardson_rep.max_abs_err < 1e-9,
            "expected Richardson4th error < 1e-9 at h=1e-2, got {:.3e}",
            richardson_rep.max_abs_err
        );
        assert!(
            central_rep.max_abs_err > 1e-5,
            "expected Central2nd error > 1e-5 at h=1e-2, got {:.3e}",
            central_rep.max_abs_err
        );
        assert!(richardson_rep.passed);
        assert_eq!(richardson_rep.non_finite_count, 0);
        assert_eq!(richardson_rep.num_elements, x.len());
    }

    #[test]
    fn forward1st_computes_accurate_linear_and_quadratic_grad() {
        let x = [1.5, -2.0, 0.75];
        let f = |v: &[f64]| -> InspectResult<f64> {
            Ok(2.0 * v[0] * v[0] - 3.0 * v[1] + 0.5 * v[2] * v[2] + v[0] * v[2])
        };
        let analytic = [4.0 * x[0] + x[2], -3.0, x[2] + x[0]];

        let checker = GradientChecker::new(GradCheckConfig::for_method(
            FiniteDiffMethod::Forward1st,
        ));
        let rep = checker.check_scalar_grad(&x, &analytic, f).unwrap();
        assert!(rep.passed, "Forward1st should pass: {:?}", rep);
        assert!(rep.max_abs_err < 1e-4);
    }

    #[test]
    fn catches_scale_bug_and_sign_flip_and_pinpoints_worst_index() {
        let x = [0.7, -1.1, 0.9, 1.3, -0.5];
        let true_grad = high_curvature_grad(&x);
        let checker = GradientChecker::default();

        // Inject 0.5% scale bug at index 3.
        let mut scaled_grad = true_grad.clone();
        scaled_grad[3] *= 1.005;
        let rep_scale = checker
            .check_scalar_grad(&x, &scaled_grad, high_curvature_f)
            .unwrap();
        assert!(!rep_scale.passed);
        assert_eq!(rep_scale.worst_index, 3);
        assert_eq!(rep_scale.non_finite_count, 0);
        assert!(rep_scale.max_rel_err > 4e-3);

        // Inject sign flip at index 1.
        let mut flipped_grad = true_grad.clone();
        flipped_grad[1] = -flipped_grad[1];
        let rep_flip = checker
            .check_scalar_grad(&x, &flipped_grad, high_curvature_f)
            .unwrap();
        assert!(!rep_flip.passed);
        assert_eq!(rep_flip.worst_index, 1);
        assert!(rep_flip.max_abs_err > 1.5 * true_grad[1].abs());
    }

    #[test]
    fn rejects_non_finite_gradients_immediately() {
        let x = [0.5, 1.0, -0.5];
        let mut grad = high_curvature_grad(&x);
        grad[2] = f64::NAN;

        let checker = GradientChecker::default();
        let rep = checker
            .check_scalar_grad(&x, &grad, high_curvature_f)
            .unwrap();
        assert!(!rep.passed);
        assert_eq!(rep.non_finite_count, 1);
        assert_eq!(rep.worst_index, 2);
        assert!(rep.analytic_at_worst.is_nan());
    }

    #[test]
    fn check_jacobian_verifies_vector_valued_map_and_catches_entry_bug() {
        // f: R^3 -> R^2
        // f_0(x) = x0^2 * x1 + sin(x2)
        // f_1(x) = exp(x0) - x1 * x2^2
        let x: [f64; 3] = [0.4, -0.8, 1.1];
        let f_vec = |v: &[f64]| -> InspectResult<Vec<f64>> {
            Ok(vec![
                v[0] * v[0] * v[1] + v[2].sin(),
                v[0].exp() - v[1] * v[2] * v[2],
            ])
        };
        let mut jac = vec![
            // row 0: df_0/dx
            2.0 * x[0] * x[1],
            x[0] * x[0],
            x[2].cos(),
            // row 1: df_1/dx
            x[0].exp(),
            -(x[2] * x[2]),
            -2.0 * x[1] * x[2],
        ];

        let checker = GradientChecker::default();
        let ok_rep = checker.check_jacobian(&x, 2, &jac, f_vec).unwrap();
        assert!(ok_rep.passed, "exact Jacobian should pass: {:?}", ok_rep);
        assert!(ok_rep.max_abs_err < 1e-10);
        assert_eq!(ok_rep.num_elements, 6);

        // Corrupt entry (row=1, col=2) => flat index 5.
        jac[5] += 0.02;
        let bad_rep = checker.check_jacobian(&x, 2, &jac, f_vec).unwrap();
        assert!(!bad_rep.passed);
        assert_eq!(bad_rep.worst_index, 5);
    }

    #[test]
    fn check_adjoint_vjp_jvp_passes_true_pair_and_catches_corrupted_vjp() {
        // Explicit 3x4 Jacobian J of a nonlinear map evaluated at a fixed point.
        let m = 3usize;
        let n = 4usize;
        let j_mat: [f64; 12] = [
            1.25, -0.4, 0.8, 2.1, // row 0
            -0.7, 1.6, -1.1, 0.3, // row 1
            0.5, 0.9, 1.4, -1.8, // row 2
        ];

        let jvp = |v: &[f64]| -> InspectResult<Vec<f64>> {
            let mut out = vec![0.0; m];
            for r in 0..m {
                for c in 0..n {
                    out[r] += j_mat[r * n + c] * v[c];
                }
            }
            Ok(out)
        };
        let true_vjp = |u: &[f64]| -> InspectResult<Vec<f64>> {
            let mut out = vec![0.0; n];
            for r in 0..m {
                for c in 0..n {
                    out[c] += j_mat[r * n + c] * u[r];
                }
            }
            Ok(out)
        };

        let checker = GradientChecker::default();
        let rep_ok = checker.check_adjoint_vjp_jvp(n, m, jvp, true_vjp).unwrap();
        assert!(rep_ok.passed, "true JVP/VJP should pass: {:?}", rep_ok);
        assert!(
            rep_ok.max_abs_err < 1e-12,
            "expected adjoint error < 1e-12, got {:.3e}",
            rep_ok.max_abs_err
        );
        assert_eq!(rep_ok.non_finite_count, 0);

        // Sign-flipped VJP must fail immediately.
        let flipped_vjp = |u: &[f64]| -> InspectResult<Vec<f64>> {
            Ok(true_vjp(u)?.into_iter().map(|val| -val).collect())
        };
        let rep_flip = checker
            .check_adjoint_vjp_jvp(n, m, jvp, flipped_vjp)
            .unwrap();
        assert!(!rep_flip.passed);

        // Subtly corrupted single-entry VJP (1% perturbation on entry (1, 2)) must also fail.
        let subtle_vjp = |u: &[f64]| -> InspectResult<Vec<f64>> {
            let mut out = true_vjp(u)?;
            out[2] += 0.01 * u[1];
            Ok(out)
        };
        let rep_subtle = checker
            .check_adjoint_vjp_jvp(n, m, jvp, subtle_vjp)
            .unwrap();
        assert!(!rep_subtle.passed);
    }

    #[test]
    fn check_hessian_symmetry_distinguishes_symmetric_and_asymmetric_hvp() {
        let dim = 4usize;
        // True symmetric Hessian matrix.
        let h_sym: [[f64; 4]; 4] = [
            [2.0, -0.5, 0.3, 0.1],
            [-0.5, 3.2, -0.8, 0.4],
            [0.3, -0.8, 1.7, -0.2],
            [0.1, 0.4, -0.2, 2.5],
        ];
        let sym_hvp = |v: &[f64]| -> InspectResult<Vec<f64>> {
            Ok((0..dim)
                .map(|r| (0..dim).map(|c| h_sym[r][c] * v[c]).sum())
                .collect())
        };

        let checker = GradientChecker::default();
        let rep_sym = checker.check_hessian_symmetry(dim, sym_hvp).unwrap();
        assert!(rep_sym.passed, "symmetric Hessian should pass: {:?}", rep_sym);
        assert!(rep_sym.max_abs_err < 1e-12);

        // Fake asymmetric operator (H[0][2] != H[2][0]).
        let mut h_asym = h_sym;
        h_asym[0][2] += 0.15;
        let asym_hvp = |v: &[f64]| -> InspectResult<Vec<f64>> {
            Ok((0..dim)
                .map(|r| (0..dim).map(|c| h_asym[r][c] * v[c]).sum())
                .collect())
        };
        let rep_asym = checker.check_hessian_symmetry(dim, asym_hvp).unwrap();
        assert!(!rep_asym.passed);
        assert!(rep_asym.max_abs_err > 1e-3);
    }

    #[test]
    fn check_gradgrad_verifies_analytic_hvp_of_quartic_plus_coupling() {
        // f(x) = sum_i x_i^4 + x_0 * x_1^2
        // grad_0 = 4 x_0^3 + x_1^2
        // grad_1 = 4 x_1^3 + 2 x_0 x_1
        // grad_i = 4 x_i^3  (i >= 2)
        // H(x) v:
        //   (Hv)_0 = 12 x_0^2 v_0 + 2 x_1 v_1
        //   (Hv)_1 = 2 x_1 v_0 + (12 x_1^2 + 2 x_0) v_1
        //   (Hv)_i = 12 x_i^2 v_i  (i >= 2)
        let x = [1.2, -0.7, 0.5, -1.1];
        let v = [0.3, -0.8, 1.4, 0.6];

        let grad_fn = |p: &[f64]| -> InspectResult<Vec<f64>> {
            let mut g: Vec<f64> = p.iter().map(|&xi| 4.0 * xi * xi * xi).collect();
            g[0] += p[1] * p[1];
            g[1] += 2.0 * p[0] * p[1];
            Ok(g)
        };

        let mut analytic_hvp: Vec<f64> = x
            .iter()
            .zip(v.iter())
            .map(|(&xi, &vi)| 12.0 * xi * xi * vi)
            .collect();
        analytic_hvp[0] += 2.0 * x[1] * v[1];
        analytic_hvp[1] += 2.0 * x[1] * v[0] + 2.0 * x[0] * v[1];

        let checker = GradientChecker::default();
        let rep_ok = checker
            .check_gradgrad(&x, &v, &analytic_hvp, grad_fn)
            .unwrap();
        assert!(rep_ok.passed, "exact HVP should pass: {:?}", rep_ok);
        assert!(rep_ok.max_abs_err < 1e-10);

        // Corrupt component 1 of analytic HVP and confirm detection.
        let mut bad_hvp = analytic_hvp;
        bad_hvp[1] += 0.05;
        let rep_bad = checker.check_gradgrad(&x, &v, &bad_hvp, grad_fn).unwrap();
        assert!(!rep_bad.passed);
        assert_eq!(rep_bad.worst_index, 1);
    }

    #[test]
    fn check_determinism_detects_clean_nan_subnormal_and_drift() {
        let checker = GradientChecker::default();

        // 1. Clean bitwise-deterministic output.
        let rep_clean = checker
            .check_determinism_and_finiteness(|| Ok(vec![1.0, -2.5, 0.0, 3.125]))
            .unwrap();
        assert_eq!(rep_clean.trials, 4);
        assert!(rep_clean.bitwise_deterministic);
        assert_eq!(rep_clean.max_drift, 0.0);
        assert_eq!(rep_clean.non_finite_count, 0);
        assert_eq!(rep_clean.subnormal_count, 0);

        // 2. Non-finite (NaN / Inf) detection.
        let rep_nan = checker
            .check_determinism_and_finiteness(|| Ok(vec![1.0, f64::NAN, f64::INFINITY]))
            .unwrap();
        assert_eq!(rep_nan.non_finite_count, 2 * 4);
        assert_eq!(rep_nan.subnormal_count, 0);

        // 3. Subnormal detection + non-deterministic drift.
        let counter = AtomicUsize::new(0);
        let subnormal = f64::from_bits(1); // smallest positive subnormal (~5e-324)
        assert!(subnormal.is_subnormal());
        let rep_drift = checker
            .check_determinism_and_finiteness(|| {
                let t = counter.fetch_add(1, Ordering::Relaxed);
                Ok(vec![1.0 + (t as f64) * 1e-6, subnormal])
            })
            .unwrap();
        assert!(!rep_drift.bitwise_deterministic);
        assert!((rep_drift.max_drift - 3e-6).abs() < 1e-12);
        assert_eq!(rep_drift.non_finite_count, 0);
        assert_eq!(rep_drift.subnormal_count, 4);
    }

    #[test]
    fn append_findings_populates_inspect_report_severities() {
        let checker = GradientChecker::default();
        let mut inspect_report = InspectReport::new(42);

        let x = [0.5, -0.8, 1.0];
        let mut grad = high_curvature_grad(&x);
        let pass_rep = checker
            .check_scalar_grad(&x, &grad, high_curvature_f)
            .unwrap();
        checker.append_grad_findings(10, "layer0", &pass_rep, &mut inspect_report);
        assert!(!inspect_report.has_critical());
        assert_eq!(inspect_report.count_by_severity(SeverityLevel::Info), 1);

        grad[1] += 0.1;
        let fail_rep = checker
            .check_scalar_grad(&x, &grad, high_curvature_f)
            .unwrap();
        checker.append_grad_findings(11, "layer1", &fail_rep, &mut inspect_report);
        assert!(inspect_report.has_critical());
        assert_eq!(inspect_report.count_by_severity(SeverityLevel::Critical), 1);

        // Adjoint finding (failed due to sign flip).
        let adj_fail = checker
            .check_adjoint_vjp_jvp(2, 2, |v| Ok(v.to_vec()), |u| Ok(vec![-u[0], -u[1]]))
            .unwrap();
        checker.append_adjoint_findings(12, "op_adj", &adj_fail, &mut inspect_report);
        assert_eq!(inspect_report.count_by_severity(SeverityLevel::Critical), 2);

        // Determinism finding (drift + subnormal => two Warn findings).
        let det_rep = DeterminismCheckReport {
            trials: 4,
            bitwise_deterministic: false,
            max_drift: 1e-6,
            non_finite_count: 0,
            subnormal_count: 2,
        };
        checker.append_determinism_findings(13, "op_det", &det_rep, &mut inspect_report);
        assert_eq!(inspect_report.count_by_severity(SeverityLevel::Warn), 2);
    }

    #[test]
    fn validates_config_dimensions_and_adjoint_non_finite() {
        // Invalid config values return InspectError rather than panicking.
        let bad_eps = GradientChecker::new(GradCheckConfig {
            eps: 0.0,
            ..GradCheckConfig::default()
        });
        assert!(bad_eps
            .check_scalar_grad(&[1.0], &[1.0], |x| Ok(x[0]))
            .is_err());

        let bad_nan_tol = GradientChecker::new(GradCheckConfig {
            rtol: f64::NAN,
            ..GradCheckConfig::default()
        });
        assert!(bad_nan_tol
            .check_scalar_grad(&[1.0], &[1.0], |x| Ok(x[0]))
            .is_err());

        let checker = GradientChecker::default();
        assert!(checker
            .check_scalar_grad(&[], &[], |_| Ok(0.0))
            .is_err());
        assert!(checker
            .check_scalar_grad(&[1.0, 2.0], &[1.0], |x| Ok(x[0] + x[1]))
            .is_err());
        assert!(checker
            .check_jacobian(&[1.0, 2.0], 2, &[1.0, 0.0, 0.0], |x| Ok(vec![x[0], x[1]]))
            .is_err());
        assert!(checker
            .check_gradgrad(&[1.0, 2.0], &[1.0], &[0.0, 0.0], |x| Ok(x.to_vec()))
            .is_err());

        // Adjoint check rejects NaN returned by VJP immediately.
        let adj_nan = checker
            .check_adjoint_vjp_jvp(
                3,
                2,
                |v| Ok(vec![v[0] + v[1], v[2]]),
                |_| Ok(vec![0.0, f64::NAN, 0.0]),
            )
            .unwrap();
        assert!(!adj_nan.passed);
        assert!(adj_nan.non_finite_count > 0);
        assert_eq!(adj_nan.worst_probe, 0);
    }
}
