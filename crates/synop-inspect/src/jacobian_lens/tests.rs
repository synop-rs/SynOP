// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

use synop_dtype::{PhiloxRng, RngDomain};

use crate::telemetry_reports::{InspectReport, SeverityLevel};

use super::numerics::{next_standard_normal, orthonormalize_mgs2};
use super::*;

/// Generates a deterministic orthogonal `n × n` matrix via Gram-Schmidt on Philox draws.
fn random_orthogonal_matrix(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = PhiloxRng::from_seed(seed, RngDomain::SKETCH_LINALG);
    let mut cols: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..n).map(|_| next_standard_normal(&mut rng)).collect())
        .collect();
    orthonormalize_mgs2(&mut cols, &mut rng);
    let mut mat = vec![0.0f64; n * n];
    for r in 0..n {
        for c in 0..n {
            mat[r * n + c] = cols[c][r];
        }
    }
    mat
}

/// Constructs `J = U * diag(sigmas) * V^T` of shape `m × n` (row-major).
fn construct_svd_matrix(m: usize, n: usize, sigmas: &[f64], seed: u64) -> Vec<f64> {
    let k = m.min(n);
    assert_eq!(sigmas.len(), k);
    let u = random_orthogonal_matrix(m, seed);
    let v = random_orthogonal_matrix(n, seed ^ 0xA5A5_5A5A);
    let mut jac = vec![0.0f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0f64;
            for s_idx in 0..k {
                sum += u[r * m + s_idx] * sigmas[s_idx] * v[c * n + s_idx];
            }
            jac[r * n + c] = sum;
        }
    }
    jac
}

fn matvec(mat: &[f64], m: usize, n: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0f64; m];
    for (r, out) in y.iter_mut().enumerate() {
        let row = &mat[r * n..(r + 1) * n];
        *out = row.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
    }
    y
}

fn matvec_t(mat: &[f64], m: usize, n: usize, u: &[f64]) -> Vec<f64> {
    let mut g = vec![0.0f64; n];
    for (r, &ur) in u.iter().enumerate().take(m) {
        let row = &mat[r * n..(r + 1) * n];
        for (dst, &val) in g.iter_mut().zip(row.iter()) {
            *dst += val * ur;
        }
    }
    g
}

#[test]
fn exact_svd_diagonal_and_orthogonal_rotated_rectangular_matrices() {
    // Case 1: Tall diagonal matrix (6 x 4)
    let diag_sigmas = [5.0, 3.0, 2.0, 0.5];
    let mut diag_mat = vec![0.0f64; 6 * 4];
    for (i, &s) in diag_sigmas.iter().enumerate() {
        diag_mat[i * 4 + i] = s;
    }
    let rep = JacobianLens::analyze_exact_matrix(&diag_mat, 6, 4).unwrap();
    assert!(rep.is_exact);
    assert_eq!(rep.in_dim, 4);
    assert_eq!(rep.out_dim, 6);
    assert_eq!(rep.singular_values.len(), 4);
    for (got, exp) in rep.singular_values.iter().zip(diag_sigmas.iter()) {
        assert!((got - exp).abs() < 1e-12, "got={got}, exp={exp}");
    }
    let expected_fro_sq: f64 = diag_sigmas.iter().map(|s| s * s).sum();
    let expected_fro = expected_fro_sq.sqrt();
    let expected_cond = 5.0 / 0.5;
    let expected_stable_rank = expected_fro_sq / 25.0;
    let expected_entropy: f64 = diag_sigmas
        .iter()
        .map(|s| {
            let p = (s * s) / expected_fro_sq;
            -p * p.ln()
        })
        .sum();
    let expected_eff_rank = expected_entropy.exp();

    assert!((rep.sigma_max - 5.0).abs() < 1e-12);
    assert!((rep.sigma_min - 0.5).abs() < 1e-12);
    assert!((rep.condition_number - expected_cond).abs() < 1e-10);
    assert!((rep.frobenius_norm_sq - expected_fro_sq).abs() < 1e-10);
    assert!((rep.frobenius_norm - expected_fro).abs() < 1e-10);
    assert!((rep.mean_squared_gain_chi1 - expected_fro_sq / 4.0).abs() < 1e-10);
    assert!((rep.stable_rank - expected_stable_rank).abs() < 1e-10);
    assert!((rep.effective_rank - expected_eff_rank).abs() < 1e-10);

    // Case 2: Wide orthogonal-rotated rectangular matrix (5 x 9) -> exercises J * J^T branch
    let wide_sigmas = [8.5, 4.2, 1.7, 0.9, 0.25];
    let wide_mat = construct_svd_matrix(5, 9, &wide_sigmas, 0x1234_5678);
    let rep_wide = JacobianLens::analyze_exact_matrix(&wide_mat, 5, 9).unwrap();
    assert!(rep_wide.is_exact);
    assert_eq!(rep_wide.singular_values.len(), 5);
    for (got, exp) in rep_wide.singular_values.iter().zip(wide_sigmas.iter()) {
        assert!((got - exp).abs() < 1e-10, "got={got}, exp={exp}");
    }
    let wide_fro_sq: f64 = wide_sigmas.iter().map(|s| s * s).sum();
    let wide_entropy: f64 = wide_sigmas
        .iter()
        .map(|s| {
            let p = (s * s) / wide_fro_sq;
            -p * p.ln()
        })
        .sum();
    assert!((rep_wide.condition_number - (8.5 / 0.25)).abs() < 1e-10);
    assert!((rep_wide.frobenius_norm - wide_fro_sq.sqrt()).abs() < 1e-10);
    assert!((rep_wide.stable_rank - wide_fro_sq / (8.5 * 8.5)).abs() < 1e-10);
    assert!((rep_wide.effective_rank - wide_entropy.exp()).abs() < 1e-10);

    // Case 3: Tall orthogonal-rotated rectangular matrix (10 x 6) -> exercises J^T * J branch
    // via exact_jacobian_from_jvp and exact_jacobian_from_fd
    let tall_sigmas = [6.0, 4.5, 3.0, 2.0, 1.2, 0.4];
    let tall_mat = construct_svd_matrix(10, 6, &tall_sigmas, 0x9988_7766);
    let rep_jvp = JacobianLens::analyze_exact_from_jvp(6, 10, |v| {
        Ok(matvec(&tall_mat, 10, 6, v))
    })
    .unwrap();
    for (got, exp) in rep_jvp.singular_values.iter().zip(tall_sigmas.iter()) {
        assert!((got - exp).abs() < 1e-10, "got={got}, exp={exp}");
    }

    let x0 = [0.3, -1.2, 0.5, 2.1, -0.7, 0.9];
    let fd_jac =
        JacobianLens::exact_jacobian_from_fd(&x0, 1e-6, |x| Ok(matvec(&tall_mat, 10, 6, x)))
            .unwrap();
    let rep_fd = JacobianLens::analyze_exact_matrix(&fd_jac, 10, 6).unwrap();
    for (got, exp) in rep_fd.singular_values.iter().zip(tall_sigmas.iter()) {
        assert!((got - exp).abs() < 1e-8, "fd got={got}, exp={exp}");
    }
}

#[test]
fn matrix_free_subspace_iteration_and_hutchinson_match_exact_48x32() {
    let (out_dim, in_dim) = (48usize, 32usize);
    let mut sigmas = Vec::with_capacity(in_dim);
    for i in 0..in_dim {
        // Smooth geometric decay with distinct top singular values
        sigmas.push(12.0 * 0.82f64.powi(i as i32));
    }
    let jac = construct_svd_matrix(out_dim, in_dim, &sigmas, 0xCAFE_BABE);

    let exact = JacobianLens::analyze_exact_matrix(&jac, out_dim, in_dim).unwrap();
    let cfg = JacobianLensConfig {
        power_iters: 32,
        top_k: 8,
        hutchinson_probes: 64,
        seed: 0x51A0_7AC0,
        ..JacobianLensConfig::default()
    };
    let lens = JacobianLens::new(cfg).unwrap();
    let mf = lens
        .analyze_matrix_free(
            in_dim,
            out_dim,
            |v| Ok(matvec(&jac, out_dim, in_dim, v)),
            |u| Ok(matvec_t(&jac, out_dim, in_dim, u)),
        )
        .unwrap();

    assert!(!mf.is_exact);
    assert_eq!(mf.singular_values.len(), 8);
    assert!(
        (mf.sigma_max - exact.sigma_max).abs() < 1e-4,
        "mf.sigma_max={} exact.sigma_max={}",
        mf.sigma_max,
        exact.sigma_max
    );
    for (idx, (&got, &exp)) in mf
        .singular_values
        .iter()
        .zip(exact.singular_values.iter())
        .enumerate()
    {
        assert!(
            (got - exp).abs() < 1e-3,
            "sv[{idx}] mismatch: got={got}, exp={exp}"
        );
    }

    // Hutchinson Frobenius norm relative error bound for 64 Rademacher probes
    let rel_fro_err = (mf.frobenius_norm - exact.frobenius_norm).abs() / exact.frobenius_norm;
    assert!(
        rel_fro_err < 0.25,
        "Hutchinson Frobenius norm error too high: mf={} exact={} rel_err={rel_fro_err}",
        mf.frobenius_norm,
        exact.frobenius_norm
    );
}

#[test]
fn dynamical_isometry_profile_4_layer_stack_and_findings() {
    let dim = 8usize;
    let q0 = random_orthogonal_matrix(dim, 0x1001);
    let q1: Vec<f64> = random_orthogonal_matrix(dim, 0x1002)
        .into_iter()
        .map(|v| v * 0.02)
        .collect();
    let q2 = random_orthogonal_matrix(dim, 0x1003);
    let q3: Vec<f64> = random_orthogonal_matrix(dim, 0x1004)
        .into_iter()
        .map(|v| v * 250.0)
        .collect();

    let jvp0 = |v: &[f64]| Ok(matvec(&q0, dim, dim, v));
    let vjp0 = |u: &[f64]| Ok(matvec_t(&q0, dim, dim, u));
    let jvp1 = |v: &[f64]| Ok(matvec(&q1, dim, dim, v));
    let vjp1 = |u: &[f64]| Ok(matvec_t(&q1, dim, dim, u));
    let jvp2 = |v: &[f64]| Ok(matvec(&q2, dim, dim, v));
    let vjp2 = |u: &[f64]| Ok(matvec_t(&q2, dim, dim, u));
    let jvp3 = |v: &[f64]| Ok(matvec(&q3, dim, dim, v));
    let vjp3 = |u: &[f64]| Ok(matvec_t(&q3, dim, dim, u));

    let layers: Vec<LayerJacobianSpec<'_>> = vec![
        ("block0_norm", dim, dim, &jvp0, &vjp0),
        ("block1_vanish", dim, dim, &jvp1, &vjp1),
        ("block2_norm", dim, dim, &jvp2, &vjp2),
        ("block3_explode", dim, dim, &jvp3, &vjp3),
    ];

    let lens = JacobianLens::default();
    let profile = lens.analyze_dynamical_isometry(&layers).unwrap();

    assert_eq!(profile.layers.len(), 4);
    assert_eq!(profile.worst_vanishing_layer, Some(1));
    assert_eq!(profile.worst_exploding_layer, Some(3));
    assert_eq!(profile.worst_rank_collapse_layer, None);

    let expected_total_log_gain = 1.0f64.ln() + 0.02f64.ln() + 1.0f64.ln() + 250.0f64.ln();
    assert!(
        (profile.total_log_gain - expected_total_log_gain).abs() < 1e-10,
        "total_log_gain={} expected={expected_total_log_gain}",
        profile.total_log_gain
    );
    assert!((profile.layers[1].sigma_max - 0.02).abs() < 1e-10);
    assert!((profile.layers[1].mean_squared_gain_chi1 - 4e-4).abs() < 1e-12);
    assert!((profile.layers[3].sigma_max - 250.0).abs() < 1e-10);

    // Emit findings via append_findings for each layer and verify exact categories/severities.
    let mut inspect_report = InspectReport::new(42);
    let mats = [
        (0u32, "block0_norm", &q0),
        (1u32, "block1_vanish", &q1),
        (2u32, "block2_norm", &q2),
        (3u32, "block3_explode", &q3),
    ];
    for (pid, name, mat) in mats {
        let spec = JacobianLens::analyze_exact_matrix(mat, dim, dim).unwrap();
        lens.append_findings(pid, name, &spec, &mut inspect_report);
    }

    assert!(inspect_report.has_critical());
    assert!(inspect_report
        .findings
        .iter()
        .any(|f| f.path_id == 0 && f.category == "jacobian_healthy" && f.severity == SeverityLevel::Info));
    assert!(inspect_report
        .findings
        .iter()
        .any(|f| f.path_id == 1 && f.category == "jacobian_vanishing"));
    assert!(inspect_report
        .findings
        .iter()
        .any(|f| f.path_id == 2 && f.category == "jacobian_healthy" && f.severity == SeverityLevel::Info));
    assert!(inspect_report
        .findings
        .iter()
        .any(|f| f.path_id == 3 && f.category == "jacobian_exploding" && f.severity == SeverityLevel::Critical));
}

#[test]
fn sensitivity_map_ranks_dominant_input_columns() {
    // 3 x 5 matrix where column norms are known exactly:
    // col 0: sqrt(1^2 + 0 + 0) = 1.0
    // col 1: sqrt(3^2 + 4^2 + 0) = 5.0
    // col 2: sqrt(0 + 0 + 0.5^2) = 0.5
    // col 3: sqrt(6^2 + 8^2 + 0) = 10.0
    // col 4: sqrt(2^2 + 2^2 + 1^2) = 3.0
    let jac = vec![
        1.0, 3.0, 0.0, 6.0, 2.0, // row 0: sqrt(1+9+0+36+4) = sqrt(50)
        0.0, 4.0, 0.0, 8.0, 2.0, // row 1: sqrt(0+16+0+64+4) = sqrt(84)
        0.0, 0.0, 0.5, 0.0, 1.0, // row 2: sqrt(0.25 + 1.0) = sqrt(1.25)
    ];

    let smap = JacobianLens::sensitivity_from_matrix(&jac, 3, 5, 3).unwrap();
    assert_eq!(smap.in_dim, 5);
    assert_eq!(smap.out_dim, 3);
    let expected_cols = [1.0, 5.0, 0.5, 10.0, 3.0];
    for (got, exp) in smap.input_l2_sensitivities.iter().zip(expected_cols.iter()) {
        assert!((got - exp).abs() < 1e-12);
    }
    let expected_rows = [50.0f64.sqrt(), 84.0f64.sqrt(), 1.25f64.sqrt()];
    for (got, exp) in smap
        .output_l2_sensitivities
        .iter()
        .zip(expected_rows.iter())
    {
        assert!((got - exp).abs() < 1e-12);
    }
    assert_eq!(smap.top_influential_inputs.len(), 3);
    assert_eq!(smap.top_influential_inputs[0].0, 3);
    assert!((smap.top_influential_inputs[0].1 - 10.0).abs() < 1e-12);
    assert_eq!(smap.top_influential_inputs[1].0, 1);
    assert!((smap.top_influential_inputs[1].1 - 5.0).abs() < 1e-12);
    assert_eq!(smap.top_influential_inputs[2].0, 4);
    assert!((smap.top_influential_inputs[2].1 - 3.0).abs() < 1e-12);
}

#[test]
fn non_finite_jacobian_and_callbacks_rejected_cleanly_without_panic() {
    let nan_jac = [1.0, f64::NAN, 0.0, 1.0];
    assert!(JacobianLens::analyze_exact_matrix(&nan_jac, 2, 2).is_err());
    assert!(JacobianLens::sensitivity_from_matrix(&nan_jac, 2, 2, 2).is_err());

    let inf_jac = [1.0, 0.0, f64::INFINITY, 1.0];
    assert!(JacobianLens::analyze_exact_matrix(&inf_jac, 2, 2).is_err());

    let jvp_nan = JacobianLens::exact_jacobian_from_jvp(2, 2, |_| Ok(vec![1.0, f64::NAN]));
    assert!(jvp_nan.is_err());

    let fd_nan = JacobianLens::exact_jacobian_from_fd(&[1.0, f64::NAN], 1e-5, |x| Ok(x.to_vec()));
    assert!(fd_nan.is_err());

    let lens = JacobianLens::default();
    let mf_inf = lens.analyze_matrix_free(
        4,
        4,
        |_| Ok(vec![f64::NEG_INFINITY; 4]),
        |u| Ok(u.to_vec()),
    );
    assert!(mf_inf.is_err());

    // Also verify append_findings reports Critical on a non-finite report without panicking.
    let bad_report = JacobianSpectrumReport {
        in_dim: 4,
        out_dim: 4,
        singular_values: vec![f64::NAN],
        sigma_max: f64::NAN,
        sigma_min: f64::NAN,
        condition_number: f64::NAN,
        frobenius_norm_sq: f64::NAN,
        frobenius_norm: f64::NAN,
        mean_squared_gain_chi1: f64::NAN,
        stable_rank: f64::NAN,
        effective_rank: f64::NAN,
        is_exact: true,
    };
    let mut out = InspectReport::new(7);
    lens.append_findings(99, "corrupt_layer", &bad_report, &mut out);
    assert!(out.has_critical());
    assert_eq!(out.findings.len(), 1);
    assert_eq!(out.findings[0].category, "jacobian_non_finite");
}

#[test]
fn rank_collapse_and_ill_conditioned_diagnostics() {
    // Rank-1 matrix of size 16 x 16 -> stable_rank = 1.0, ratio = 1/16 = 0.0625 < 0.15
    let mut rank1 = vec![0.0f64; 16 * 16];
    for r in 0..16 {
        for c in 0..16 {
            rank1[r * 16 + c] = 0.25; // ||J||_F = 4.0, sigma_max = 4.0, sigma_min = 0.0
        }
    }
    let rep = JacobianLens::analyze_exact_matrix(&rank1, 16, 16).unwrap();
    assert!((rep.sigma_max - 4.0).abs() < 1e-10);
    assert!((rep.stable_rank - 1.0).abs() < 1e-10);
    assert!((rep.effective_rank - 1.0).abs() < 1e-10);
    assert!(!rep.condition_number.is_finite());

    let lens = JacobianLens::default();
    let mut out = InspectReport::new(10);
    lens.append_findings(5, "collapsed_proj", &rep, &mut out);
    assert!(out
        .findings
        .iter()
        .any(|f| f.category == "jacobian_rank_collapse" && f.severity == SeverityLevel::Warn));
    assert!(out
        .findings
        .iter()
        .any(|f| f.category == "jacobian_ill_conditioned"));
}

#[test]
fn zero_matrix_determinism_and_auto_matrix_free_isometry_switch() {
    // Zero Jacobian must produce clean finite zeros (no NaN) and infinite condition number.
    let zero = vec![0.0f64; 16];
    let exact_zero = JacobianLens::analyze_exact_matrix(&zero, 4, 4).unwrap();
    assert_eq!(exact_zero.sigma_max, 0.0);
    assert_eq!(exact_zero.frobenius_norm, 0.0);
    assert_eq!(exact_zero.stable_rank, 0.0);
    assert_eq!(exact_zero.effective_rank, 0.0);
    assert!(!exact_zero.condition_number.is_finite());

    let lens = JacobianLens::default();
    let mf_zero = lens
        .analyze_matrix_free(4, 4, |_| Ok(vec![0.0; 4]), |_| Ok(vec![0.0; 4]))
        .unwrap();
    assert_eq!(mf_zero.sigma_max, 0.0);
    assert_eq!(mf_zero.frobenius_norm, 0.0);
    assert_eq!(mf_zero.stable_rank, 0.0);
    assert_eq!(mf_zero.effective_rank, 0.0);

    // Determinism + auto switch in analyze_dynamical_isometry (wide exact-VJP + large >32 matrix-free)
    let wide_sigmas: Vec<f64> = (0..12).map(|i| 2.0 - 0.05 * (i as f64)).collect();
    let wide_mat = construct_svd_matrix(12, 40, &wide_sigmas, 0x5555_1111);
    let large_sigmas: Vec<f64> = (0..40).map(|i| 3.5 * 0.9f64.powi(i as i32)).collect();
    let large_mat = construct_svd_matrix(40, 40, &large_sigmas, 0x6666_2222);

    let jvp_wide = |v: &[f64]| Ok(matvec(&wide_mat, 12, 40, v));
    let vjp_wide = |u: &[f64]| Ok(matvec_t(&wide_mat, 12, 40, u));
    let jvp_large = |v: &[f64]| Ok(matvec(&large_mat, 40, 40, v));
    let vjp_large = |u: &[f64]| Ok(matvec_t(&large_mat, 40, 40, u));

    let layers: Vec<LayerJacobianSpec<'_>> = vec![
        ("wide_vjp_exact", 40, 12, &jvp_wide, &vjp_wide),
        ("large_matrix_free", 40, 40, &jvp_large, &vjp_large),
    ];
    let p1 = lens.analyze_dynamical_isometry(&layers).unwrap();
    let p2 = lens.analyze_dynamical_isometry(&layers).unwrap();
    assert!((p1.layers[0].sigma_max - 2.0).abs() < 1e-10);
    assert!((p1.layers[1].sigma_max - 3.5).abs() < 1e-4);
    assert_eq!(p1.total_log_gain.to_bits(), p2.total_log_gain.to_bits());

    let mut report = InspectReport::new(100);
    lens.append_profile_findings(10, &p1, &mut report);
    assert_eq!(report.findings.len(), 2);
}

#[test]
fn invalid_config_and_dimensions_rejected() {
    let mut bad = JacobianLensConfig::default();
    bad.power_iters = 0;
    assert!(JacobianLens::new(bad).is_err());

    bad = JacobianLensConfig::default();
    bad.rank_collapse_ratio = 0.0;
    assert!(JacobianLens::new(bad).is_err());

    assert!(JacobianLens::analyze_exact_matrix(&[], 0, 4).is_err());
    assert!(JacobianLens::analyze_exact_matrix(&[1.0, 2.0], 2, 2).is_err());
}
