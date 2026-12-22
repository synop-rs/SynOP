use synop_dtype::{PhiloxRng, RngDomain};

use crate::session::{InspectError, InspectResult};
use crate::telemetry_reports::{InspectReport, SeverityLevel};

use super::finite_diff::{
    compare_vectors, count_non_finite, eval_vec_checked, fill_shifted, kahan_dot, max_finite,
    sample_gaussian_vec,
};
use super::{
    AdjointCheckReport, DeterminismCheckReport, FiniteDiffMethod, GradCheckReport,
    GradientChecker, HessianSymmetryReport,
};

// Domain sub-tags folded into `PhiloxRng` for independent probe streams.
const ADJOINT_PROBE_TAG: u64 = 0x4144_4A4F_494E_5401;
const HESSIAN_SYM_PROBE_TAG: u64 = 0x4845_5353_5359_4D02;

impl GradientChecker {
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
