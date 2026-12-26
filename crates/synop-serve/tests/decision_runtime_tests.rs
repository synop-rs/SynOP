use core::sync::atomic::{AtomicUsize, Ordering};
use std::collections::HashMap;

use synop_serve::{
    compute_calibration_metrics, evaluate_from_candidate_log_scores, CandidateSuffixTrie,
    DecisionGateTelemetry, DecisionOutput, DecisionPrimitive, DecisionRuntime, EscalationDecision,
    EscalationPolicy, EscalationReason, TemperatureScaler,
};

/// Deterministic SplitMix64 PRNG (zero external crates).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn sample_categorical(&mut self, probs: &[f64]) -> usize {
        let u = self.next_f64();
        let mut acc = 0.0_f64;
        for (idx, &p) in probs.iter().enumerate() {
            acc += p;
            if u <= acc {
                return idx;
            }
        }
        probs.len() - 1
    }
}

fn reference_softmax(logits: &[f64], temperature: f64) -> Vec<f64> {
    let max_s = logits
        .iter()
        .map(|&z| z / temperature)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits
        .iter()
        .map(|&z| ((z / temperature) - max_s).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

// ============================================================================
// 1. CandidateSuffixTrie Tests
// ============================================================================

#[test]
fn trie_single_token_fast_path_and_exact_log_probs() {
    let candidates = vec![vec![2], vec![5], vec![9]];
    let trie = CandidateSuffixTrie::from_candidates(&candidates).expect("valid single-token trie");

    assert!(trie.is_single_token_all());
    assert_eq!(trie.num_candidates(), 3);
    assert_eq!(trie.max_depth(), 1);
    assert!(
        trie.unique_prefix_paths().is_empty(),
        "single-token trie must require zero extra prefix forward evaluations"
    );

    let logits: Vec<f32> = vec![-1.0, 0.2, 3.0, -0.5, 0.0, 1.5, -2.0, 0.1, 0.4, 0.5];
    let scored = trie
        .score_single_token_logits(&logits, 1.0)
        .expect("single-token scoring succeeds");

    // Verify exact full-vocab log-likelihoods.
    let vocab_lse = {
        let max_v = logits.iter().map(|&x| x as f64).fold(f64::NEG_INFINITY, f64::max);
        let sum_e: f64 = logits.iter().map(|&x| ((x as f64) - max_v).exp()).sum();
        max_v + sum_e.ln()
    };
    let expected_raw = vec![
        (logits[2] as f64) - vocab_lse,
        (logits[5] as f64) - vocab_lse,
        (logits[9] as f64) - vocab_lse,
    ];
    for (obs, exp) in scored.raw_log_likelihoods.iter().zip(expected_raw.iter()) {
        assert!((obs - exp).abs() < 1e-12, "raw_lp obs={obs} vs exp={exp}");
    }

    // Verify candidate softmax parity & distribution invariants.
    let cand_logits = vec![logits[2] as f64, logits[5] as f64, logits[9] as f64];
    let expected_probs = reference_softmax(&cand_logits, 1.0);
    let prob_sum: f64 = scored.probabilities.iter().sum();
    assert!((prob_sum - 1.0).abs() < 1e-12);
    for (obs, exp) in scored.probabilities.iter().zip(expected_probs.iter()) {
        assert!((obs - exp).abs() < 1e-12);
    }
    assert_eq!(scored.best_index, 0);
    assert!((scored.confidence - expected_probs[0]).abs() < 1e-12);
    assert!((scored.margin - (expected_probs[0] - expected_probs[1])).abs() < 1e-12);

    // Verify temperature scaling T = 2.0 flattens the distribution identically to softmax(z/2).
    let scored_t2 = trie
        .score_single_token_logits(&logits, 2.0)
        .expect("T=2 scoring succeeds");
    let expected_probs_t2 = reference_softmax(&cand_logits, 2.0);
    for (obs, exp) in scored_t2.probabilities.iter().zip(expected_probs_t2.iter()) {
        assert!((obs - exp).abs() < 1e-12);
    }
    assert!(scored_t2.entropy > scored.entropy);
    assert!(scored_t2.confidence < scored.confidence);
}

#[test]
fn trie_shared_prefix_deduplication_and_tree_factorized_exact_parity() {
    // 10 candidates sharing only 3 first-token prefixes: [10], [20], [30].
    let candidates = vec![
        vec![10, 100],
        vec![10, 101],
        vec![10, 102],
        vec![20, 200],
        vec![20, 201],
        vec![20, 202],
        vec![20, 203],
        vec![30, 300],
        vec![30, 301],
        vec![30, 302],
    ];
    let trie = CandidateSuffixTrie::from_candidates(&candidates).expect("valid multi-token trie");
    assert!(!trie.is_single_token_all());
    assert_eq!(trie.num_candidates(), 10);
    assert_eq!(trie.max_depth(), 2);

    let unique_prefixes = trie.unique_prefix_paths();
    assert_eq!(
        unique_prefixes,
        vec![vec![10], vec![20], vec![30]],
        "10 candidates sharing 3 prefixes must collapse to exactly 3 prefix evaluations"
    );

    // Deterministic synthetic conditional probabilities P(tok | prefix).
    let mut cond_probs: HashMap<(Vec<u32>, u32), f64> = HashMap::new();
    cond_probs.insert((vec![], 10), 0.50);
    cond_probs.insert((vec![], 20), 0.35);
    cond_probs.insert((vec![], 30), 0.15);

    cond_probs.insert((vec![10], 100), 0.60);
    cond_probs.insert((vec![10], 101), 0.25);
    cond_probs.insert((vec![10], 102), 0.15);

    cond_probs.insert((vec![20], 200), 0.40);
    cond_probs.insert((vec![20], 201), 0.30);
    cond_probs.insert((vec![20], 202), 0.20);
    cond_probs.insert((vec![20], 203), 0.10);

    cond_probs.insert((vec![30], 300), 0.70);
    cond_probs.insert((vec![30], 301), 0.20);
    cond_probs.insert((vec![30], 302), 0.10);

    let edge_queries = AtomicUsize::new(0);
    let scored = trie
        .score_trie_log_probs(
            &|parent_idx, tok| {
                edge_queries.fetch_add(1, Ordering::Relaxed);
                let prefix = trie.node_prefix(parent_idx).expect("valid node");
                cond_probs[&(prefix, tok)].ln()
            },
            1.0,
        )
        .expect("tree scoring succeeds");

    // 10 length-2 candidates would naively require 20 token-step lookups; tree sharing requires only 13 edges!
    assert_eq!(edge_queries.load(Ordering::Relaxed), trie.num_nodes() - 1);
    assert_eq!(edge_queries.load(Ordering::Relaxed), 13);

    // Exact parity against brute-force sequence probability products.
    let brute_force_probs: Vec<f64> = candidates
        .iter()
        .map(|seq| {
            let mut prod = 1.0_f64;
            let mut prefix = Vec::new();
            for &tok in seq {
                prod *= cond_probs[&(prefix.clone(), tok)];
                prefix.push(tok);
            }
            prod
        })
        .collect();
    let bf_sum: f64 = brute_force_probs.iter().sum();
    for (k, &bf_p) in brute_force_probs.iter().enumerate() {
        let expected_lp = bf_p.ln();
        let expected_norm_p = bf_p / bf_sum;
        assert!(
            (scored.raw_log_likelihoods[k] - expected_lp).abs() < 1e-12,
            "candidate {k} raw log-prob mismatch"
        );
        assert!(
            (scored.probabilities[k] - expected_norm_p).abs() < 1e-12,
            "candidate {k} normalized prob mismatch"
        );
    }
    // Candidate 0 has 0.50 * 0.60 = 0.30 (highest); Candidate 3 has 0.35 * 0.40 = 0.14 (second).
    assert_eq!(scored.best_index, 0);
    assert!((scored.confidence - 0.30).abs() < 1e-12);
    assert!((scored.margin - (0.30 - 0.14)).abs() < 1e-12);
}

#[test]
fn trie_rejects_invalid_and_disambiguates_strict_prefixes_with_eos() {
    // Reject empty candidate list, empty sequence, duplicates, and raw prefix overlaps.
    assert!(CandidateSuffixTrie::from_candidates(&[]).is_err());
    assert!(CandidateSuffixTrie::from_candidates(&[vec![]]).is_err());
    assert!(CandidateSuffixTrie::from_candidates(&[vec![1, 2], vec![1, 2]]).is_err());
    assert!(CandidateSuffixTrie::from_candidates(&[vec![10], vec![10, 20]]).is_err());
    assert!(CandidateSuffixTrie::from_candidates(&[vec![10, 20], vec![10]]).is_err());

    // Disambiguate strict prefixes cleanly with EOS sentinel token `999`.
    let eos = 999u32;
    let candidates = vec![vec![10], vec![10, 20], vec![10, 20, 30]];
    let trie = CandidateSuffixTrie::from_candidates_with_eos(&candidates, eos)
        .expect("EOS disambiguation must succeed");

    assert_eq!(trie.eos_disambiguation_token(), Some(eos));
    assert_eq!(
        trie.effective_candidates(),
        &[vec![10, 999], vec![10, 20, 999], vec![10, 20, 30]]
    );
    assert_eq!(trie.unique_prefix_paths(), vec![vec![10], vec![10, 20]]);

    // Verify EOS-disambiguated scoring sums path log-probs cleanly.
    let mut edge_lp = HashMap::new();
    edge_lp.insert((vec![], 10u32), 0.8_f64.ln());
    edge_lp.insert((vec![10], 999u32), 0.25_f64.ln());
    edge_lp.insert((vec![10], 20u32), 0.75_f64.ln());
    edge_lp.insert((vec![10, 20], 999u32), 0.60_f64.ln());
    edge_lp.insert((vec![10, 20], 30u32), 0.40_f64.ln());

    let scored = trie
        .score_trie_log_probs(
            &|parent_idx, tok| {
                let prefix = trie.node_prefix(parent_idx).expect("valid node");
                edge_lp[&(prefix, tok)]
            },
            1.0,
        )
        .expect("disambiguated scoring succeeds");

    // Exact raw sequence probabilities:
    // c0: 0.8 * 0.25 = 0.20
    // c1: 0.8 * 0.75 * 0.60 = 0.36
    // c2: 0.8 * 0.75 * 0.40 = 0.24
    // Sum = 0.80 -> normalized = [0.25, 0.45, 0.30]
    let expected = [0.25, 0.45, 0.30];
    for (obs, &exp) in scored.probabilities.iter().zip(expected.iter()) {
        assert!((obs - exp).abs() < 1e-12, "obs={obs} vs exp={exp}");
    }
    assert_eq!(scored.best_index, 1);

    // Collision check: if an existing candidate already uses EOS in the colliding slot, reject.
    assert!(CandidateSuffixTrie::from_candidates_with_eos(&[vec![10], vec![10, eos]], eos).is_err());
}

// ============================================================================
// 2. Typed System-One Decision Primitives Tests
// ============================================================================

#[test]
fn decision_primitives_binary_choice_and_ordinal_math() {
    // 2a. Binary primitive
    let binary = DecisionPrimitive::Binary {
        positive_label: "YES".to_string(),
        negative_label: "NO".to_string(),
        positive_tokens: vec![100],
        negative_tokens: vec![200],
    };
    let bin_out = evaluate_from_candidate_log_scores(&binary, &[2.0, 0.0], 1.0)
        .expect("binary evaluation succeeds");
    match &bin_out {
        DecisionOutput::Binary(b) => {
            let p_pos = 1.0 / (1.0 + (-2.0_f64).exp());
            let p_neg = 1.0 - p_pos;
            assert!((b.p_positive - p_pos).abs() < 1e-12);
            assert!((b.p_negative - p_neg).abs() < 1e-12);
            assert!(b.verdict);
            assert_eq!(b.chosen_label, "YES");
            assert!((b.p_positive + b.p_negative - 1.0).abs() < 1e-12);
            assert!((b.margin - (p_pos - p_neg)).abs() < 1e-12);
        }
        _ => panic!("expected Binary output"),
    }
    assert!((bin_out.probabilities().iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // 2b. Choice primitive
    let choice = DecisionPrimitive::Choice {
        labels: vec!["A".into(), "B".into(), "C".into(), "D".into()],
        candidate_tokens: vec![vec![1], vec![2], vec![3], vec![4]],
    };
    let choice_out = evaluate_from_candidate_log_scores(&choice, &[0.1, 2.5, 1.0, -0.5], 1.0)
        .expect("choice evaluation succeeds");
    match &choice_out {
        DecisionOutput::Choice(c) => {
            assert_eq!(c.best_index, 1);
            assert_eq!(c.best_label, "B");
            assert!((c.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(c.confidence > 0.7);
            assert!(c.margin > 0.5);
        }
        _ => panic!("expected Choice output"),
    }

    // 2c. OrdinalScore primitive (1..=5 rubric) with exact expected score & variance verification
    let ordinal = DecisionPrimitive::OrdinalScore {
        levels: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        labels: vec!["1".into(), "2".into(), "3".into(), "4".into(), "5".into()],
        candidate_tokens: vec![vec![11], vec![12], vec![13], vec![14], vec![15]],
    };
    // Choose exact probabilities [0.05, 0.10, 0.25, 0.40, 0.20] by passing their logs!
    let target_p = [0.05_f64, 0.10, 0.25, 0.40, 0.20];
    let log_scores: Vec<f64> = target_p.iter().map(|p| p.ln()).collect();
    let ord_out = evaluate_from_candidate_log_scores(&ordinal, &log_scores, 1.0)
        .expect("ordinal evaluation succeeds");

    match &ord_out {
        DecisionOutput::OrdinalScore(o) => {
            let p_sum: f64 = o.level_probabilities.iter().sum();
            assert!((p_sum - 1.0).abs() < 1e-12);
            for (obs, &exp) in o.level_probabilities.iter().zip(target_p.iter()) {
                assert!((obs - exp).abs() < 1e-12);
            }
            // E[X] = 1*0.05 + 2*0.10 + 3*0.25 + 4*0.40 + 5*0.20 = 0.05 + 0.20 + 0.75 + 1.60 + 1.00 = 3.60
            let expected_mean = 3.60_f64;
            // Var(X) = sum p_i * (x_i - 3.60)^2
            let expected_var: f64 = [1.0, 2.0, 3.0, 4.0, 5.0]
                .iter()
                .zip(target_p.iter())
                .map(|(&lvl, &p)| p * (lvl - expected_mean).powi(2))
                .sum();
            assert!((o.expected_score - expected_mean).abs() < 1e-12);
            assert!((o.score_variance - expected_var).abs() < 1e-12);
            assert!((o.score_std - expected_var.sqrt()).abs() < 1e-12);
            assert_eq!(o.best_index, 3);
            assert_eq!(o.best_level, 4.0);
            assert_eq!(o.best_label, "4");
        }
        _ => panic!("expected OrdinalScore output"),
    }
}

// ============================================================================
// 3. Statistical Calibration & TemperatureScaler Newton-Raphson Tests
// ============================================================================

#[test]
fn temperature_scaler_recovers_overconfident_t3_and_reduces_nll_ece_brier() {
    let mut rng = SplitMix64::new(0x5EED_CAFE_1234_5678);
    let num_samples = 4000usize;
    let num_classes = 5usize;
    let t_true = 3.0_f64;

    let mut raw_logits_batch = Vec::with_capacity(num_samples);
    let mut targets = Vec::with_capacity(num_samples);

    for _ in 0..num_samples {
        let true_logits: Vec<f64> = (0..num_classes).map(|_| rng.next_normal() * 1.1).collect();
        let true_probs = reference_softmax(&true_logits, 1.0);
        let y = rng.sample_categorical(&true_probs);

        // Deliberately overconfident raw logits: z_raw = T_true * z_true.
        let overconfident_logits: Vec<f64> = true_logits.iter().map(|&z| z * t_true).collect();
        raw_logits_batch.push(overconfident_logits);
        targets.push(y);
    }

    let uncalibrated = TemperatureScaler::default();
    let uncal_probs = uncalibrated.apply_batch(&raw_logits_batch);
    let before =
        compute_calibration_metrics(&uncal_probs, &targets, 15).expect("before metrics succeed");

    let fitted = TemperatureScaler::fit_from_logits(&raw_logits_batch, &targets, 50)
        .expect("temperature fit succeeds");
    let cal_probs = fitted.apply_batch(&raw_logits_batch);
    let after =
        compute_calibration_metrics(&cal_probs, &targets, 15).expect("after metrics succeed");

    // Also compute oracle calibration metrics at exact T_true = 3.0 for reference.
    let oracle = TemperatureScaler::new(t_true).expect("valid oracle T");
    let oracle_metrics =
        compute_calibration_metrics(&oracle.apply_batch(&raw_logits_batch), &targets, 15)
            .expect("oracle metrics succeed");

    println!(
        "[Calibration T_true={:.2}] fitted_T={:.4} | BEFORE: acc={:.4} conf={:.4} nll={:.4} ece={:.4} mce={:.4} brier={:.4} | AFTER: acc={:.4} conf={:.4} nll={:.4} ece={:.4} mce={:.4} brier={:.4} | ORACLE_NLL={:.4}",
        t_true,
        fitted.temperature,
        before.accuracy,
        before.mean_confidence,
        before.nll,
        before.ece,
        before.mce,
        before.brier_score,
        after.accuracy,
        after.mean_confidence,
        after.nll,
        after.ece,
        after.mce,
        after.brier_score,
        oracle_metrics.nll,
    );

    // Fitted temperature must converge tightly around T_true = 3.0.
    assert!(
        (fitted.temperature - t_true).abs() < 0.15,
        "expected fitted temperature near {t_true}, got {}",
        fitted.temperature
    );

    // Temperature scaling is monotonic so accuracy is strictly invariant.
    assert!((before.accuracy - after.accuracy).abs() < 1e-12);

    // Sharp reductions in NLL (reaching <= oracle NLL), ECE, and Brier score after calibration.
    assert!(
        after.nll < before.nll * 0.75 && after.nll <= oracle_metrics.nll + 1e-9,
        "expected NLL to drop sharply to Bayes optimum: before={} after={} oracle={}",
        before.nll,
        after.nll,
        oracle_metrics.nll
    );
    assert!(
        after.ece < before.ece * 0.20,
        "expected ECE to drop >5x: before={} after={}",
        before.ece,
        after.ece
    );
    assert!(
        after.brier_score < before.brier_score * 0.86,
        "expected Brier score to drop significantly: before={} after={}",
        before.brier_score,
        after.brier_score
    );
    assert!(
        after.ece < 0.03,
        "post-calibration ECE should be very small: {}",
        after.ece
    );
}

#[test]
fn temperature_scaler_recovers_underconfident_t_less_than_one() {
    let mut rng = SplitMix64::new(0xA1B2_C3D4_E5F6_0718);
    let num_samples = 3000usize;
    let num_classes = 4usize;
    let t_true = 0.4_f64;

    let mut raw_logits_batch = Vec::with_capacity(num_samples);
    let mut targets = Vec::with_capacity(num_samples);

    for _ in 0..num_samples {
        let true_logits: Vec<f64> = (0..num_classes).map(|_| rng.next_normal() * 1.4).collect();
        let true_probs = reference_softmax(&true_logits, 1.0);
        let y = rng.sample_categorical(&true_probs);
        let underconfident_logits: Vec<f64> = true_logits.iter().map(|&z| z * t_true).collect();
        raw_logits_batch.push(underconfident_logits);
        targets.push(y);
    }

    let before = compute_calibration_metrics(
        &TemperatureScaler::default().apply_batch(&raw_logits_batch),
        &targets,
        10,
    )
    .expect("before metrics");
    let fitted = TemperatureScaler::fit_from_logits(&raw_logits_batch, &targets, 50)
        .expect("underconfident fit");
    let after = compute_calibration_metrics(&fitted.apply_batch(&raw_logits_batch), &targets, 10)
        .expect("after metrics");

    assert!(
        (fitted.temperature - t_true).abs() < 0.05,
        "expected fitted T near {t_true}, got {}",
        fitted.temperature
    );
    assert!(after.nll < before.nll);
    assert!(after.ece < before.ece * 0.25);
    assert!(after.brier_score < before.brier_score);
}

// ============================================================================
// 4. Escalation Gate & DecisionRuntime Telemetry Tests
// ============================================================================

#[test]
fn escalation_policy_and_runtime_telemetry_gate_decisions_accurately() {
    let policy = EscalationPolicy {
        min_confidence: 0.70,
        min_margin: 0.15,
        max_normalized_entropy: 0.65,
        max_ordinal_std: Some(0.80),
    };
    policy.validate().expect("valid policy");

    let choice = DecisionPrimitive::Choice {
        labels: vec!["Alpha".into(), "Beta".into(), "Gamma".into()],
        candidate_tokens: vec![vec![1], vec![2], vec![3]],
    };
    let choice_trie = choice.build_trie().expect("single-token choice trie");

    let runtime = DecisionRuntime::new(TemperatureScaler::default(), policy).expect("valid runtime");

    // Case 1: Sharp calibrated decision -> FastAccept
    let sharp_logits = vec![-2.0_f32, 4.5, 0.0, -0.5];
    let rep_sharp = runtime
        .evaluate_single_token(&choice, &choice_trie, &sharp_logits)
        .expect("sharp eval succeeds");
    assert!(rep_sharp.escalation.is_fast_accept());
    assert!(rep_sharp.escalation.reasons().is_empty());

    // Case 2: Near-tie uncertain decision -> EscalateSystem2 with LowConfidence, NarrowMargin, HighEntropy
    let tied_logits = vec![0.0_f32, 1.0, 0.98, 0.95];
    let rep_tied = runtime
        .evaluate_single_token(&choice, &choice_trie, &tied_logits)
        .expect("tied eval succeeds");
    assert!(rep_tied.escalation.is_escalated());
    let reasons = rep_tied.escalation.reasons();
    assert!(reasons
        .iter()
        .any(|r| matches!(r, EscalationReason::LowConfidence { .. })));
    assert!(reasons
        .iter()
        .any(|r| matches!(r, EscalationReason::NarrowMargin { .. })));
    assert!(reasons
        .iter()
        .any(|r| matches!(r, EscalationReason::HighEntropy { .. })));

    // Case 3: Bimodal ordinal decision (mass on 1.0 and 5.0) triggers HighOrdinalDispersion
    let ordinal = DecisionPrimitive::OrdinalScore {
        levels: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        labels: vec!["1".into(), "2".into(), "3".into(), "4".into(), "5".into()],
        candidate_tokens: vec![vec![10], vec![11], vec![12], vec![13], vec![14]],
    };
    // p = [0.75, 0.005, 0.005, 0.005, 0.235]: confidence=0.75 (>=0.70), margin=0.515 (>=0.15),
    // normalized entropy ~0.39 (<=0.65), BUT std ~ 1.71 (> 0.80)!
    let bimodal_p = [0.75_f64, 0.005, 0.005, 0.005, 0.235];
    let bimodal_logs: Vec<f64> = bimodal_p.iter().map(|p| p.ln()).collect();
    let rep_bimodal = runtime
        .evaluate_log_scores(&ordinal, &bimodal_logs)
        .expect("ordinal bimodal eval succeeds");
    assert!(rep_bimodal.escalation.is_escalated());
    assert_eq!(rep_bimodal.escalation.reasons().len(), 1);
    assert!(matches!(
        rep_bimodal.escalation.reasons()[0],
        EscalationReason::HighOrdinalDispersion {
            observed_std,
            threshold_std
        } if observed_std > 1.5 && (threshold_std - 0.80).abs() < 1e-12
    ));

    // Verify atomic telemetry counters on runtime.
    let snap = runtime.telemetry().snapshot();
    assert_eq!(snap.total_decisions, 3);
    assert_eq!(snap.fast_accepted, 1);
    assert_eq!(snap.escalated, 2);
    assert!((snap.fast_accept_rate - (1.0 / 3.0)).abs() < 1e-12);
    assert!((runtime.telemetry().escalation_rate() - (2.0 / 3.0)).abs() < 1e-12);

    // Direct standalone DecisionGateTelemetry check.
    let standalone = DecisionGateTelemetry::new();
    assert_eq!(standalone.fast_accept_rate(), 0.0);
    standalone.record(&EscalationDecision::FastAccept {
        confidence: 0.95,
        margin: 0.90,
        normalized_entropy: 0.12,
    });
    assert_eq!(standalone.total_decisions(), 1);
    assert_eq!(standalone.fast_accepted(), 1);
    assert_eq!(standalone.escalated(), 0);
    assert!((standalone.fast_accept_rate() - 1.0).abs() < 1e-12);
}

#[test]
fn calibration_metrics_exact_closed_form_and_numerical_edge_cases() {
    // 4 samples across 2 equal-width bins [0.0, 0.5) and [0.5, 1.0]:
    // All 4 samples have conf >= 0.5 so they land in bin 1:
    //   s0: [0.9, 0.1], y=0 (correct, conf=0.9, brier=(0.1^2 + 0.1^2)=0.02)
    //   s1: [0.8, 0.2], y=1 (wrong,   conf=0.8, brier=(0.8^2 + 0.8^2)=1.28)
    //   s2: [0.3, 0.7], y=1 (correct, conf=0.7, brier=(0.3^2 + 0.3^2)=0.18)
    //   s3: [0.4, 0.6], y=1 (correct, conf=0.6, brier=(0.4^2 + 0.4^2)=0.32)
    // Accuracy = 3/4 = 0.75, MeanConf = (0.9+0.8+0.7+0.6)/4 = 0.75 -> ECE = 0.0, MCE = 0.0!
    // Brier = (0.02 + 1.28 + 0.18 + 0.32) / 4 = 1.80 / 4 = 0.45
    // NLL = -(ln(0.9) + ln(0.2) + ln(0.7) + ln(0.6)) / 4
    let probs = vec![
        vec![0.9, 0.1],
        vec![0.8, 0.2],
        vec![0.3, 0.7],
        vec![0.4, 0.6],
    ];
    let targets = vec![0, 1, 1, 1];
    let m = compute_calibration_metrics(&probs, &targets, 2).expect("exact metrics");
    assert_eq!(m.sample_count, 4);
    assert!((m.accuracy - 0.75).abs() < 1e-12);
    assert!((m.mean_confidence - 0.75).abs() < 1e-12);
    assert!(m.ece.abs() < 1e-12);
    assert!(m.mce.abs() < 1e-12);
    assert!((m.brier_score - 0.45).abs() < 1e-12);
    let expected_nll = -(0.9_f64.ln() + 0.2_f64.ln() + 0.7_f64.ln() + 0.6_f64.ln()) / 4.0;
    assert!((m.nll - expected_nll).abs() < 1e-12);

    // Extreme logits numerical stability + masked -inf non-candidate logits.
    let trie = CandidateSuffixTrie::from_candidates(&[vec![0], vec![1]]).expect("valid trie");
    let extreme_logits = vec![10000.0_f32, 9999.0_f32, f32::NEG_INFINITY];
    let scored = trie
        .score_single_token_logits(&extreme_logits, 1.0)
        .expect("extreme logits remain numerically stable");
    let expected_p0 = 1.0 / (1.0 + (-1.0_f64).exp());
    assert!((scored.probabilities[0] - expected_p0).abs() < 1e-12);
    assert!((scored.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // Validation rejections.
    assert!(TemperatureScaler::fit_from_logits(&[], &[], 10).is_err());
    assert!(TemperatureScaler::fit_from_logits(&[vec![1.0, 2.0]], &[0], 0).is_err());
    assert!(TemperatureScaler::fit_from_logits(&[vec![f64::NAN, 1.0]], &[0], 10).is_err());
    assert!(TemperatureScaler::new(0.0).is_err());
    assert!(TemperatureScaler::new(-1.0).is_err());
}

#[test]
fn decision_runtime_multi_token_trie_end_to_end_with_temperature_calibration() {
    let prim = DecisionPrimitive::Binary {
        positive_label: "ACCEPT".into(),
        negative_label: "REJECT".into(),
        positive_tokens: vec![50, 60],
        negative_tokens: vec![50, 70],
    };
    let trie = prim.build_trie().expect("multi-token binary trie");
    assert_eq!(trie.unique_prefix_paths(), vec![vec![50]]);

    // Overconfident raw model calibrated with T = 2.0.
    let runtime = DecisionRuntime::new(
        TemperatureScaler::new(2.0).expect("T=2"),
        EscalationPolicy::default(),
    )
    .expect("valid runtime");

    // Prefix 50 is shared; edge 50->60 has logP = -0.1, edge 50->70 has logP = -4.1.
    // Raw diff = 4.0; scaled at T=2.0 -> diff = 2.0 -> p_positive = sigmoid(2.0) ~= 0.8808.
    let report = runtime
        .evaluate_trie(
            &prim,
            &trie,
            &|parent_idx, tok| match (parent_idx, tok) {
                (0, 50) => -0.2,
                (_, 60) => -0.1,
                (_, 70) => -4.1,
                _ => panic!("unexpected trie edge ({parent_idx}, {tok})"),
            },
        )
        .expect("trie runtime eval succeeds");

    let expected_p = 1.0 / (1.0 + (-2.0_f64).exp());
    match &report.output {
        DecisionOutput::Binary(b) => {
            assert!(b.verdict);
            assert!((b.p_positive - expected_p).abs() < 1e-12);
        }
        _ => panic!("expected Binary output"),
    }
    assert!(report.escalation.is_fast_accept());
    assert_eq!(runtime.telemetry().total_decisions(), 1);
    assert_eq!(runtime.telemetry().fast_accepted(), 1);
}
