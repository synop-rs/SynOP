// ============================================================================
// Unit Tests
// ============================================================================

use crate::telemetry_reports::SeverityLevel;

use super::*;

#[test]
fn test_compute_tensor_norms_exact_values_and_headroom() {
    let checker = NormChecker::default();
    let data = [3.0f32, -4.0, 0.0, 0.0];
    let m = checker.compute_tensor_norms(&data, None);

    assert_eq!(m.numel, 4);
    assert!((m.l1_norm - 7.0).abs() < 1e-12);
    assert!((m.l2_norm - 5.0).abs() < 1e-12);
    assert!((m.linf_norm - 4.0).abs() < 1e-12);
    // RMS = sqrt((9 + 16) / 4) = 2.5
    assert!((m.rms_norm - 2.5).abs() < 1e-12);
    // Crest = 4.0 / 2.5 = 1.6
    assert!((m.crest_factor - 1.6).abs() < 1e-12);
    assert!((m.zero_fraction - 0.5).abs() < 1e-12);
    assert_eq!(m.subnormal_fraction, 0.0);
    assert!(!m.has_non_finite());
    let expected_db = 20.0 * (448.0f64 / 4.0).log10();
    assert!((m.fp8_e4m3_headroom_db - expected_db).abs() < 1e-9);
    assert!(m.bf16_min_normal_margin > 37.0);
    assert!(m.spectral_norm.is_none());
    assert!(m.stable_rank.is_none());
}

#[test]
fn test_spectral_norm_and_stable_rank_2d_diagonal_and_rank1() {
    let checker = NormChecker::default();

    // 3x3 diagonal matrix diag(5, 3, 1): sigma_max = 5, ||W||_F^2 = 35, srank = 35/25 = 1.4
    let diag = [5.0f32, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0];
    let m = checker.compute_tensor_norms(&diag, Some((3, 3)));
    let sigma = m.spectral_norm.expect("spectral_norm present");
    let srank = m.stable_rank.expect("stable_rank present");
    assert!((sigma - 5.0).abs() < 1e-4, "sigma={sigma}");
    assert!((srank - 1.4).abs() < 1e-3, "srank={srank}");

    // 4x4 identity: sigma_max = 1.0, stable_rank = 4.0
    let eye = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let m_eye = checker.compute_tensor_norms(&eye, Some((4, 4)));
    assert!((m_eye.spectral_norm.expect("sigma") - 1.0).abs() < 1e-6);
    assert!((m_eye.stable_rank.expect("srank") - 4.0).abs() < 1e-5);

    // Rank-1 outer product [1, 2]^T * [3, 4] = [[3, 4], [6, 8]]: sigma_max = sqrt(5)*5 = sqrt(125), srank = 1.0
    let rank1 = [3.0f32, 4.0, 6.0, 8.0];
    let m_r1 = checker.compute_tensor_norms(&rank1, Some((2, 2)));
    assert!((m_r1.spectral_norm.expect("sigma") - 125.0f64.sqrt()).abs() < 1e-5);
    assert!((m_r1.stable_rank.expect("srank") - 1.0).abs() < 1e-5);
}

#[test]
fn test_non_finite_and_subnormal_detection() {
    let checker = NormChecker::default();
    let sub = f32::from_bits(1); // smallest positive f32 subnormal
    assert!(sub.is_subnormal());
    let data = [1.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, sub];
    let m = checker.compute_tensor_norms(&data, Some((1, 5)));

    assert_eq!(m.nan_count, 1);
    assert_eq!(m.pos_inf_count, 1);
    assert_eq!(m.neg_inf_count, 1);
    assert!(m.has_non_finite());
    assert!((m.subnormal_fraction - 0.2).abs() < 1e-12);
    // Subnormal is below BF16 min normal => negative margin in decades
    assert!(m.bf16_min_normal_margin < 0.0);
    // Spectral norm skipped when non-finite values exist
    assert!(m.spectral_norm.is_none());
}

#[test]
fn test_observe_step_findings_and_welford_spike_detection() {
    let mut checker = NormChecker::new(NormCheckerConfig::default()).expect("valid config");
    let weights = [1.0f32, 1.0, 1.0, 1.0]; // L2 = 2.0
    let healthy_update = [0.001f32, 0.001, 0.001, 0.001]; // L2 = 0.002 => ratio 1e-3 (healthy)

    // Feed 5 steady baseline steps with slight jitter so Welford establishes mean/std.
    let baseline_grads = [
        [0.10f32, 0.10, 0.10, 0.10],
        [0.11f32, 0.10, 0.10, 0.10],
        [0.09f32, 0.10, 0.10, 0.10],
        [0.10f32, 0.11, 0.10, 0.10],
        [0.10f32, 0.09, 0.10, 0.10],
    ];
    for (step, g) in baseline_grads.iter().enumerate() {
        let input = LayerNormInput::new(1, "block0.proj", &weights)
            .with_weight_shape(2, 2)
            .with_grads(g)
            .with_updates(&healthy_update);
        let rep = checker.observe_step(step as u64, &[input], Some(1.0)).expect("step ok");
        assert!(!rep.inspect_report.has_critical());
        assert_eq!(rep.clip_saturation_rate, 0.0);
    }

    // Step 5: huge gradient spike + critical update/weight ratio (> 0.1) + dead activations
    let spike_grad = [5.0f32, 5.0, 5.0, 5.0]; // L2 = 10.0 >> baseline ~0.2, saturates clip 1.0
    let huge_update = [0.5f32, 0.5, 0.5, 0.5]; // L2 = 1.0 => ratio 0.5 > 0.1 (Critical)
    let dead_act = [0.0f32, 0.0, 0.0, 1.0]; // 75% dead > 50% (Warn)
    let input = LayerNormInput::new(1, "block0.proj", &weights)
        .with_grads(&spike_grad)
        .with_updates(&huge_update)
        .with_activations(&dead_act);

    let rep = checker.observe_step(5, &[input], Some(1.0)).expect("step 5 ok");
    assert!(rep.inspect_report.has_critical());
    assert!(rep.layers[0].clip_saturated);
    assert!((rep.clip_saturation_rate - 1.0).abs() < 1e-12);
    let z = rep.layers[0].grad_norm_z_score.expect("z-score computed");
    assert!(z > 10.0, "expected huge spike z-score, got {z}");

    let categories: Vec<&str> = rep
        .inspect_report
        .findings
        .iter()
        .map(|f| f.category)
        .collect();
    assert!(categories.contains(&"grad_norm_spike"));
    assert!(categories.contains(&"update_weight_ratio"));
    assert!(categories.contains(&"dead_neurons"));
    assert!(categories.contains(&"grad_clip_saturation"));
}

#[test]
fn test_adjacent_layer_gradient_flow_ratios() {
    let mut checker = NormChecker::default();
    let w = [1.0f32; 4];
    let g0 = [1e-4f32; 4]; // L2 = 2e-4
    let g1 = [1.0f32; 4]; // L2 = 2.0 => ratio g0/g1 = 1e-4 < 1e-3 (Critical vanishing!)
    let g2 = [1.0f32; 4]; // L2 = 2.0 => ratio g1/g2 = 1.0 (Healthy)

    let inputs = [
        LayerNormInput::new(0, "layer0", &w).with_grads(&g0),
        LayerNormInput::new(1, "layer1", &w).with_grads(&g1),
        LayerNormInput::new(2, "layer2", &w).with_grads(&g2),
    ];
    let rep = checker.observe_step(0, &inputs, None).expect("observe ok");
    assert_eq!(rep.flow_ratios.len(), 2);
    assert!((rep.flow_ratios[0].grad_norm_ratio - 1e-4).abs() < 1e-7);
    assert!((rep.flow_ratios[1].grad_norm_ratio - 1.0).abs() < 1e-7);
    assert!(rep.inspect_report.has_critical());
    assert!(rep
        .inspect_report
        .findings
        .iter()
        .any(|f| f.category == "gradient_flow" && f.severity == SeverityLevel::Critical));
}

#[test]
fn test_crest_factor_and_fp8_overflow_and_validation() {
    let mut checker = NormChecker::default();
    // 1000 elements: one outlier 600.0 (exceeds FP8 E4M3 448.0), rest 0.1
    let mut outlier_w = vec![0.1f32; 1000];
    outlier_w[0] = 600.0;
    let input = LayerNormInput::new(7, "attn.q_proj", &outlier_w);
    let rep = checker.observe_step(0, &[input], None).expect("ok");

    let wn = &rep.layers[0].weight_norms;
    assert!(wn.crest_factor > 30.0);
    assert!(wn.fp8_e4m3_headroom_db < 0.0);
    assert!(rep
        .inspect_report
        .findings
        .iter()
        .any(|f| f.category == "crest_factor"));
    assert!(rep
        .inspect_report
        .findings
        .iter()
        .any(|f| f.category == "fp8_overflow_risk"));

    // Empty layers rejected cleanly without panic
    assert!(checker.observe_step(1, &[], None).is_err());
    // Invalid clip threshold rejected cleanly
    assert!(checker.observe_step(1, &[input], Some(-1.0)).is_err());
    assert!(checker.observe_step(1, &[input], Some(f64::NAN)).is_err());
    // Invalid config rejected cleanly
    let bad_cfg = NormCheckerConfig {
        spectral_power_iters: 0,
        ..NormCheckerConfig::default()
    };
    assert!(NormChecker::new(bad_cfg).is_err());
}
