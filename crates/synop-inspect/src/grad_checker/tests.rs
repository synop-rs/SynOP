// ============================================================================
// Unit Tests
// ============================================================================

use core::sync::atomic::{AtomicUsize, Ordering};

use crate::telemetry_reports::{InspectReport, SeverityLevel};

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
