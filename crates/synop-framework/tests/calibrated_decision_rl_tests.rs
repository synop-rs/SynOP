//! Comprehensive mathematical & end-to-end tests for Layer 6 Calibrated Decision RL (`RLCD`)
//! and Tree-Factorized Listwise Loss with Frozen Reference KL Anchor.
//!
//! Verifies:
//! 1. Exact central finite-difference gradient checks (`eps = 1e-6`, tol `< 1e-6`) across
//!    `LogScore`, `BrierScore`, `SphericalScore`, `CalibratedHybrid`, hard & soft targets,
//!    with & without `KL(p_theta || p_ref)` anchor, and unit & non-unit temperatures.
//! 2. Exact tree-factorized multi-token edge backpropagation (`tree_path_calibrated_step`)
//!    over shared prefix-free tries.
//! 3. Strict Propriety Theorem verification for Bernoulli & Categorical true distributions
//!    (both expected losses and bounded `rlcd_reward_from_outcome` signals).
//! 4. End-to-end gradient descent calibration convergence on a synthetic multi-class
//!    routing dataset with `CalibratedHybrid + KL anchor`.
//! 5. Exact batch calibration metrics (`ECE`, `MCE`, `Brier`, `NLL`, `KL`, `accuracy`) and
//!    boundary/error-firewall guards.

use synop_framework::{
    calibrated_decision_loss, evaluate_calibrated_batch, evaluate_calibrated_soft_batch,
    rlcd_reward_from_outcome, tree_factorized_calibrated_loss,
    tree_factorized_calibrated_soft_loss, tree_path_calibrated_step, CalibratedDecisionObjective,
    DecisionTarget, FrameworkError, ProperScoringRule, TreeListwiseMarginLoss,
};

const FD_EPS: f64 = 1e-6;
const FD_TOL: f64 = 1e-6;

fn central_fd_candidate_grad(
    logits: &[f64],
    ref_logits: Option<&[f64]>,
    target: DecisionTarget<'_>,
    obj: &CalibratedDecisionObjective,
) -> Vec<f64> {
    let mut num_grad = vec![0.0; logits.len()];
    for i in 0..logits.len() {
        let mut plus = logits.to_vec();
        let mut minus = logits.to_vec();
        plus[i] += FD_EPS;
        minus[i] -= FD_EPS;
        let l_plus = calibrated_decision_loss(&plus, ref_logits, target, obj)
            .unwrap()
            .total_loss;
        let l_minus = calibrated_decision_loss(&minus, ref_logits, target, obj)
            .unwrap()
            .total_loss;
        num_grad[i] = (l_plus - l_minus) / (2.0 * FD_EPS);
    }
    num_grad
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

#[test]
fn finite_diff_gradient_check_all_rules_kl_and_temperatures() {
    let candidate_logits = [1.35, -0.42, 0.88, -1.15, 0.21];
    let ref_logits = [0.60, 0.15, 0.45, -0.80, -0.30];
    let hard_target = 2usize;
    let soft_target = [0.10, 0.15, 0.50, 0.05, 0.20];

    let rules: [(&str, ProperScoringRule); 4] = [
        ("LogScore", ProperScoringRule::LogScore),
        ("BrierScore", ProperScoringRule::BrierScore),
        ("SphericalScore", ProperScoringRule::SphericalScore),
        (
            "CalibratedHybrid",
            ProperScoringRule::CalibratedHybrid {
                log_weight: 0.45,
                brier_weight: 0.90,
                spherical_weight: 0.65,
                margin_weight: 0.55,
                margin: 1.25,
            },
        ),
    ];

    let temperatures = [0.65, 1.0, 1.85];
    let kl_configs: [(&str, Option<&[f64]>, f64); 2] = [
        ("no_kl", None, 0.0),
        ("with_kl", Some(&ref_logits[..]), 0.35),
    ];

    let mut global_max_err = 0.0f64;

    for (rule_name, rule) in rules {
        for &tau in &temperatures {
            for &(kl_label, ref_opt, kl_coef) in &kl_configs {
                let obj = CalibratedDecisionObjective::new(rule)
                    .with_temperature(tau)
                    .with_kl_coef(kl_coef);

                // Hard target check
                let out_hard = tree_factorized_calibrated_loss(
                    &candidate_logits,
                    ref_opt,
                    hard_target,
                    &obj,
                )
                .unwrap();
                let fd_hard = central_fd_candidate_grad(
                    &candidate_logits,
                    ref_opt,
                    DecisionTarget::Hard(hard_target),
                    &obj,
                );
                let err_hard = max_abs_diff(&out_hard.d_logits, &fd_hard);
                global_max_err = global_max_err.max(err_hard);

                let prob_sum: f64 = out_hard.probs.iter().sum();
                let grad_sum: f64 = out_hard.d_logits.iter().sum();
                assert!(
                    (prob_sum - 1.0).abs() < 1e-12,
                    "{rule_name} hard prob sum drift: {prob_sum}"
                );
                assert!(
                    grad_sum.abs() < 1e-12,
                    "{rule_name} hard shift-invariance sum(d_logits)={grad_sum}"
                );
                assert!(
                    err_hard < FD_TOL,
                    "FD mismatch for {rule_name} hard tau={tau} {kl_label}: max_abs_err={err_hard:.3e}"
                );

                // Soft target check
                let out_soft = tree_factorized_calibrated_soft_loss(
                    &candidate_logits,
                    ref_opt,
                    &soft_target,
                    &obj,
                )
                .unwrap();
                let fd_soft = central_fd_candidate_grad(
                    &candidate_logits,
                    ref_opt,
                    DecisionTarget::Soft(&soft_target),
                    &obj,
                );
                let err_soft = max_abs_diff(&out_soft.d_logits, &fd_soft);
                global_max_err = global_max_err.max(err_soft);

                let soft_grad_sum: f64 = out_soft.d_logits.iter().sum();
                assert!(
                    soft_grad_sum.abs() < 1e-12,
                    "{rule_name} soft shift-invariance sum(d_logits)={soft_grad_sum}"
                );
                assert!(
                    err_soft < FD_TOL,
                    "FD mismatch for {rule_name} soft tau={tau} {kl_label}: max_abs_err={err_soft:.3e}"
                );

                println!(
                    "[FD] rule={rule_name:<16} tau={tau:.2} {kl_label:<7} | hard_err={err_hard:.3e} soft_err={err_soft:.3e}"
                );
            }
        }
    }

    println!("[FD] Global max abs error across 48 configurations: {global_max_err:.3e}");
    assert!(global_max_err < FD_TOL);
}

#[test]
fn finite_diff_tree_path_edge_gradients_and_shared_prefix_invariance() {
    // Prefix-free trie with 10 edges and 5 multi-token candidate paths:
    //   edge 0: root prefix shared by ALL 5 candidates -> exact zero gradient!
    //   edge 1: internal prefix shared by candidates 0, 1, 2
    //   edge 2: internal prefix shared by candidates 3, 4
    //   edge 3: deeper prefix shared by candidates 0, 1
    //   edges 4..9: candidate leaf edges
    let edge_log_probs = [
        -0.18, // 0: root
        -0.45, // 1: branch A (cands 0, 1, 2)
        -0.72, // 2: branch B (cands 3, 4)
        -0.31, // 3: sub-branch A1 (cands 0, 1)
        -0.55, // 4: cand 0 leaf
        -0.88, // 5: cand 1 leaf
        -0.40, // 6: cand 2 leaf
        -0.62, // 7: cand 3 leaf
        -0.29, // 8: cand 4 leaf
        -0.15, // 9: cand 4 extra continuation token
    ];
    let ref_edge_log_probs = [
        -0.20, -0.50, -0.65, -0.35, -0.60, -0.80, -0.45, -0.55, -0.35, -0.20,
    ];
    let paths: [&[usize]; 5] = [
        &[0, 1, 3, 4],
        &[0, 1, 3, 5],
        &[0, 1, 6],
        &[0, 2, 7],
        &[0, 2, 8, 9],
    ];

    let obj = CalibratedDecisionObjective::new(ProperScoringRule::CalibratedHybrid {
        log_weight: 0.5,
        brier_weight: 1.0,
        spherical_weight: 0.4,
        margin_weight: 0.6,
        margin: 0.85,
    })
    .with_temperature(0.75)
    .with_kl_coef(0.25);

    let soft_q = [0.05, 0.15, 0.55, 0.10, 0.15];
    for (label, target) in [
        ("hard", DecisionTarget::Hard(2)),
        ("soft", DecisionTarget::Soft(&soft_q)),
    ] {
        let step = tree_path_calibrated_step(
            &edge_log_probs,
            Some(&ref_edge_log_probs),
            &paths,
            target,
            &obj,
        )
        .unwrap();

        // Shared root edge 0 is present in all 5 candidates => sum_k d_logits[k] == 0!
        assert!(
            step.d_edge_log_probs[0].abs() < 1e-13,
            "root edge gradient must vanish identically, got {}",
            step.d_edge_log_probs[0]
        );
        // Subtree aggregation checks
        let d = &step.loss.d_logits;
        assert!((step.d_edge_log_probs[1] - (d[0] + d[1] + d[2])).abs() < 1e-14);
        assert!((step.d_edge_log_probs[2] - (d[3] + d[4])).abs() < 1e-14);
        assert!((step.d_edge_log_probs[3] - (d[0] + d[1])).abs() < 1e-14);
        assert!((step.d_edge_log_probs[8] - d[4]).abs() < 1e-14);
        assert!((step.d_edge_log_probs[9] - d[4]).abs() < 1e-14);

        // Central finite-difference check directly w.r.t. every edge log-prob
        let mut fd_edge = vec![0.0; edge_log_probs.len()];
        for e in 0..edge_log_probs.len() {
            let mut plus = edge_log_probs;
            let mut minus = edge_log_probs;
            plus[e] += FD_EPS;
            minus[e] -= FD_EPS;
            let l_plus = tree_path_calibrated_step(
                &plus,
                Some(&ref_edge_log_probs),
                &paths,
                target,
                &obj,
            )
            .unwrap()
            .loss
            .total_loss;
            let l_minus = tree_path_calibrated_step(
                &minus,
                Some(&ref_edge_log_probs),
                &paths,
                target,
                &obj,
            )
            .unwrap()
            .loss
            .total_loss;
            fd_edge[e] = (l_plus - l_minus) / (2.0 * FD_EPS);
        }

        let err = max_abs_diff(&step.d_edge_log_probs, &fd_edge);
        println!("[FD-Trie] {label:<4} max edge grad error = {err:.3e}");
        assert!(
            err < FD_TOL,
            "trie edge FD mismatch ({label}): max_abs_err={err:.3e}"
        );
    }
}

#[test]
fn standalone_tree_listwise_margin_loss_finite_diff_and_monotonicity() {
    let kernel = TreeListwiseMarginLoss::new(1.1).unwrap();
    let logits = [0.7, 1.2, -0.3, 0.4];
    let (loss_h, grad_h) = kernel.loss_and_grad(&logits, 1).unwrap();
    let mut fd_h = vec![0.0; logits.len()];
    for i in 0..logits.len() {
        let mut p = logits;
        let mut m = logits;
        p[i] += FD_EPS;
        m[i] -= FD_EPS;
        fd_h[i] = (kernel.loss_and_grad(&p, 1).unwrap().0 - kernel.loss_and_grad(&m, 1).unwrap().0)
            / (2.0 * FD_EPS);
    }
    let err_h = max_abs_diff(&grad_h, &fd_h);
    assert!(err_h < FD_TOL, "margin hard FD error {err_h:.3e}");

    let soft = [0.25, 0.50, 0.15, 0.10];
    let (_, grad_s) = kernel.soft_loss_and_grad(&logits, &soft).unwrap();
    let mut fd_s = vec![0.0; logits.len()];
    for i in 0..logits.len() {
        let mut p = logits;
        let mut m = logits;
        p[i] += FD_EPS;
        m[i] -= FD_EPS;
        fd_s[i] = (kernel.soft_loss_and_grad(&p, &soft).unwrap().0
            - kernel.soft_loss_and_grad(&m, &soft).unwrap().0)
            / (2.0 * FD_EPS);
    }
    let err_s = max_abs_diff(&grad_s, &fd_s);
    assert!(err_s < FD_TOL, "margin soft FD error {err_s:.3e}");

    // Widening target separation strictly decreases smooth margin loss toward 0
    let mut prev_loss = loss_h;
    for boost in [1.0, 2.5, 5.0, 10.0] {
        let mut boosted = logits;
        boosted[1] += boost;
        let (l, _) = kernel.loss_and_grad(&boosted, 1).unwrap();
        assert!(l < prev_loss, "margin loss must decrease as target rises");
        prev_loss = l;
    }
    assert!(prev_loss < 1e-3);
}

fn expected_scoring_loss(probs: &[f64], true_q: &[f64], rule: ProperScoringRule) -> f64 {
    let logits: Vec<f64> = probs.iter().map(|&p| p.ln()).collect();
    let obj = CalibratedDecisionObjective::new(rule);
    let mut exp_loss = 0.0;
    for (y, &qy) in true_q.iter().enumerate() {
        if qy > 0.0 {
            let out = tree_factorized_calibrated_loss(&logits, None, y, &obj).unwrap();
            exp_loss += qy * out.scoring_loss;
        }
    }
    exp_loss
}

fn expected_rlcd_reward(probs: &[f64], true_q: &[f64], rule: ProperScoringRule) -> f64 {
    let mut exp_reward = 0.0;
    for (y, &qy) in true_q.iter().enumerate() {
        let r = rlcd_reward_from_outcome(probs, y, rule);
        assert!(
            (0.0..=1.0).contains(&r),
            "rlcd reward out of [0, 1] bounds: {r}"
        );
        exp_reward += qy * r;
    }
    exp_reward
}

#[test]
fn strict_propriety_theorem_bernoulli_and_categorical() {
    let strict_rules: [(&str, ProperScoringRule); 4] = [
        ("LogScore", ProperScoringRule::LogScore),
        ("BrierScore", ProperScoringRule::BrierScore),
        ("SphericalScore", ProperScoringRule::SphericalScore),
        (
            "HybridProperOnly",
            ProperScoringRule::CalibratedHybrid {
                log_weight: 0.3,
                brier_weight: 0.5,
                spherical_weight: 0.2,
                margin_weight: 0.0,
                margin: 0.0,
            },
        ),
    ];

    // 1. Bernoulli true distribution q* = [0.73, 0.27]
    let q_bernoulli = [0.73, 0.27];
    let mut bernoulli_perturbed = Vec::new();
    for step in 1..100 {
        let p0 = (step as f64) * 0.01;
        if (p0 - q_bernoulli[0]).abs() > 1e-4 {
            bernoulli_perturbed.push([p0, 1.0 - p0]);
        }
    }

    for (name, rule) in strict_rules {
        let opt_loss = expected_scoring_loss(&q_bernoulli, &q_bernoulli, rule);
        let opt_reward = expected_rlcd_reward(&q_bernoulli, &q_bernoulli, rule);

        let mut min_loss_gap = f64::INFINITY;
        let mut min_reward_gap = f64::INFINITY;

        for p in &bernoulli_perturbed {
            let l = expected_scoring_loss(p, &q_bernoulli, rule);
            let r = expected_rlcd_reward(p, &q_bernoulli, rule);
            let loss_gap = l - opt_loss;
            let reward_gap = opt_reward - r;
            assert!(
                loss_gap > 0.0,
                "Strict propriety violated for {name} Bernoulli at p={p:?}: L(p)={l} <= L(q*)={opt_loss}"
            );
            assert!(
                reward_gap > 0.0,
                "Strict reward propriety violated for {name} Bernoulli at p={p:?}: R(p)={r} >= R(q*)={opt_reward}"
            );
            min_loss_gap = min_loss_gap.min(loss_gap);
            min_reward_gap = min_reward_gap.min(reward_gap);
        }

        // First-order stationarity at p == q* (gradient == 0)
        let opt_logits: Vec<f64> = q_bernoulli.iter().map(|&q| q.ln()).collect();
        let obj = CalibratedDecisionObjective::new(rule);
        let stat =
            tree_factorized_calibrated_soft_loss(&opt_logits, None, &q_bernoulli, &obj).unwrap();
        let max_grad = stat.d_logits.iter().map(|g| g.abs()).fold(0.0f64, f64::max);
        assert!(
            max_grad < 1e-12,
            "{name} Bernoulli stationarity failed at p=q*: max_grad={max_grad:.3e}"
        );

        println!(
            "[Propriety-Bernoulli] {name:<16} | opt_loss={opt_loss:.6} min_loss_gap={min_loss_gap:.3e} | opt_reward={opt_reward:.6} min_reward_gap={min_reward_gap:.3e} | |grad(q*)|={max_grad:.3e}"
        );
    }

    // 2. 4-class Categorical true distribution q* = [0.52, 0.28, 0.14, 0.06]
    let q_cat = [0.52, 0.28, 0.14, 0.06];
    let mut cat_perturbed: Vec<[f64; 4]> = vec![
        [0.25, 0.25, 0.25, 0.25], // uniform
        [0.85, 0.05, 0.05, 0.05], // overconfident
        [0.40, 0.30, 0.20, 0.10], // underconfident
        [0.28, 0.52, 0.14, 0.06], // swapped top-2
        [0.97, 0.01, 0.01, 0.01], // near-deterministic
        [0.52, 0.28, 0.06, 0.14], // tail swap
    ];
    // Add systematic pairwise transfers around q*
    for i in 0..4 {
        for j in 0..4 {
            if i == j {
                continue;
            }
            for &delta in &[0.005, 0.02, 0.05] {
                if q_cat[j] > delta + 1e-4 {
                    let mut p = q_cat;
                    p[i] += delta;
                    p[j] -= delta;
                    cat_perturbed.push(p);
                }
            }
        }
    }

    for (name, rule) in strict_rules {
        let opt_loss = expected_scoring_loss(&q_cat, &q_cat, rule);
        let opt_reward = expected_rlcd_reward(&q_cat, &q_cat, rule);

        let mut min_loss_gap = f64::INFINITY;
        let mut min_reward_gap = f64::INFINITY;

        for p in &cat_perturbed {
            let l = expected_scoring_loss(p, &q_cat, rule);
            let r = expected_rlcd_reward(p, &q_cat, rule);
            let loss_gap = l - opt_loss;
            let reward_gap = opt_reward - r;
            assert!(
                loss_gap > 0.0,
                "Strict propriety violated for {name} Categorical at p={p:?}: L(p)={l} <= L(q*)={opt_loss}"
            );
            assert!(
                reward_gap > 0.0,
                "Strict reward propriety violated for {name} Categorical at p={p:?}: R(p)={r} >= R(q*)={opt_reward}"
            );
            min_loss_gap = min_loss_gap.min(loss_gap);
            min_reward_gap = min_reward_gap.min(reward_gap);
        }

        let opt_logits: Vec<f64> = q_cat.iter().map(|&q| q.ln()).collect();
        let obj = CalibratedDecisionObjective::new(rule);
        let stat = tree_factorized_calibrated_soft_loss(&opt_logits, None, &q_cat, &obj).unwrap();
        let max_grad = stat.d_logits.iter().map(|g| g.abs()).fold(0.0f64, f64::max);
        assert!(
            max_grad < 1e-12,
            "{name} Categorical stationarity failed at p=q*: max_grad={max_grad:.3e}"
        );

        println!(
            "[Propriety-Cat4]      {name:<16} | opt_loss={opt_loss:.6} min_loss_gap={min_loss_gap:.3e} | opt_reward={opt_reward:.6} min_reward_gap={min_reward_gap:.3e} | |grad(q*)|={max_grad:.3e}"
        );
    }
}

#[test]
fn end_to_end_gradient_descent_calibration_convergence() {
    // Synthetic 32-example, 5-class candidate routing dataset.
    // Reference policy pi_ref starts mildly miscalibrated (predicting wrong neighbor route
    // on most examples), and policy pi_theta is initialized at pi_ref.
    let n_samples = 32usize;
    let n_classes = 5usize;

    let mut targets = Vec::with_capacity(n_samples);
    let mut ref_logits = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let y = i % n_classes;
        let wrong = (y + 1) % n_classes;
        targets.push(y);

        // Deterministic mildly-miscalibrated initial logits per example
        let mut row = vec![0.0; n_classes];
        for (c, slot) in row.iter_mut().enumerate() {
            let jitter = ((i * 7 + c * 13) % 11) as f64 * 0.02 - 0.10;
            *slot = if c == wrong {
                0.70 + jitter
            } else if c == y {
                -0.15 + jitter
            } else {
                -0.25 + jitter
            };
        }
        ref_logits.push(row);
    }

    let hybrid_rule = ProperScoringRule::CalibratedHybrid {
        log_weight: 0.4,
        brier_weight: 1.0,
        spherical_weight: 0.5,
        margin_weight: 0.35,
        margin: 1.0,
    };

    let cfg_anchored = CalibratedDecisionObjective::new(hybrid_rule)
        .with_temperature(1.0)
        .with_kl_coef(0.08)
        .with_ece_bins(10);

    let cfg_unanchored = CalibratedDecisionObjective::new(hybrid_rule)
        .with_temperature(1.0)
        .with_kl_coef(0.0)
        .with_ece_bins(10);

    let mut logits = ref_logits.clone();
    let mut logits_unanchored = ref_logits.clone();
    let lr = 0.25;
    let total_steps = 80usize;

    let (_, init_stats) =
        evaluate_calibrated_batch(&logits, Some(&ref_logits), &targets, &cfg_anchored).unwrap();
    assert!(
        init_stats.accuracy < 0.2,
        "initial routing accuracy should start low, got {}",
        init_stats.accuracy
    );
    assert!(
        init_stats.mean_kl < 1e-14,
        "initial KL(pi_ref || pi_ref) must be 0, got {}",
        init_stats.mean_kl
    );

    let mut prev_loss = init_stats.mean_loss;
    let mut prev_brier = init_stats.mean_brier;
    let mut checkpoint_losses = vec![init_stats.mean_loss];
    let mut checkpoint_briers = vec![init_stats.mean_brier];
    let mut checkpoint_eces = vec![init_stats.ece];

    for step in 1..=total_steps {
        let (outs, _) =
            evaluate_calibrated_batch(&logits, Some(&ref_logits), &targets, &cfg_anchored).unwrap();
        for (row, out) in logits.iter_mut().zip(outs.iter()) {
            for (z, &g) in row.iter_mut().zip(out.d_logits.iter()) {
                *z -= lr * g;
            }
        }

        // Parallel unanchored update for KL-bound comparison
        let (outs_u, _) = evaluate_calibrated_batch(
            &logits_unanchored,
            Some(&ref_logits),
            &targets,
            &cfg_unanchored,
        )
        .unwrap();
        for (row, out) in logits_unanchored.iter_mut().zip(outs_u.iter()) {
            for (z, &g) in row.iter_mut().zip(out.d_logits.iter()) {
                *z -= lr * g;
            }
        }

        let (_, stats) =
            evaluate_calibrated_batch(&logits, Some(&ref_logits), &targets, &cfg_anchored).unwrap();

        // Total loss and Brier score decrease strictly monotonically at every single step
        assert!(
            stats.mean_loss < prev_loss,
            "step {step}: total loss did not strictly decrease ({} >= {prev_loss})",
            stats.mean_loss
        );
        assert!(
            stats.mean_brier < prev_brier,
            "step {step}: brier did not strictly decrease ({} >= {prev_brier})",
            stats.mean_brier
        );
        prev_loss = stats.mean_loss;
        prev_brier = stats.mean_brier;

        if step % 16 == 0 {
            checkpoint_losses.push(stats.mean_loss);
            checkpoint_briers.push(stats.mean_brier);
            checkpoint_eces.push(stats.ece);
            println!(
                "[GD step={step:>2}] loss={:.5} brier={:.5} ece={:.5} mce={:.5} acc={:.3} conf={:.4} kl={:.4}",
                stats.mean_loss,
                stats.mean_brier,
                stats.ece,
                stats.mce,
                stats.accuracy,
                stats.mean_confidence,
                stats.mean_kl
            );
        }
    }

    // Verify strict monotonic decrease of loss, brier, and ECE across all checkpoints
    for w in checkpoint_losses.windows(2) {
        assert!(w[1] < w[0], "checkpoint loss not monotonic: {w:?}");
    }
    for w in checkpoint_briers.windows(2) {
        assert!(w[1] < w[0], "checkpoint brier not monotonic: {w:?}");
    }
    for w in checkpoint_eces.windows(2) {
        assert!(w[1] < w[0], "checkpoint ece not monotonic: {w:?}");
    }

    let (_, final_stats) =
        evaluate_calibrated_batch(&logits, Some(&ref_logits), &targets, &cfg_anchored).unwrap();
    let (_, final_unanchored) = evaluate_calibrated_batch(
        &logits_unanchored,
        Some(&ref_logits),
        &targets,
        &cfg_unanchored,
    )
    .unwrap();

    assert_eq!(
        final_stats.accuracy, 1.0,
        "routing accuracy must converge to 1.0, got {}",
        final_stats.accuracy
    );
    assert!(
        final_stats.mean_brier < 0.05,
        "final Brier should be < 0.05, got {}",
        final_stats.mean_brier
    );
    assert!(
        final_stats.ece < init_stats.ece * 0.4,
        "final ECE ({}) must drop sharply from initial ECE ({})",
        final_stats.ece,
        init_stats.ece
    );
    // KL anchor keeps drift cleanly bounded below the unanchored policy
    assert!(
        final_stats.mean_kl > 0.0 && final_stats.mean_kl < 2.5,
        "anchored KL should stay cleanly bounded, got {}",
        final_stats.mean_kl
    );
    assert!(
        final_stats.mean_kl < final_unanchored.mean_kl,
        "anchored KL ({:.4}) must stay strictly below unanchored KL ({:.4})",
        final_stats.mean_kl,
        final_unanchored.mean_kl
    );

    println!(
        "[GD Summary] init(loss={:.4}, brier={:.4}, ece={:.4}, acc={:.2}) -> final(loss={:.4}, brier={:.4}, ece={:.4}, acc={:.2}, kl={:.4} < unanchored_kl={:.4})",
        init_stats.mean_loss,
        init_stats.mean_brier,
        init_stats.ece,
        init_stats.accuracy,
        final_stats.mean_loss,
        final_stats.mean_brier,
        final_stats.ece,
        final_stats.accuracy,
        final_stats.mean_kl,
        final_unanchored.mean_kl
    );
}

#[test]
fn batch_calibration_stats_exact_analytics_and_edge_cases() {
    // Construct 4 samples whose softmax probabilities are exact:
    //   sample 0: p = [0.8, 0.2], target = 0 -> correct (conf=0.8, bin 8)
    //   sample 1: p = [0.8, 0.2], target = 1 -> wrong   (conf=0.8, bin 8)
    //   sample 2: p = [0.6, 0.4], target = 0 -> correct (conf=0.6, bin 6)
    //   sample 3: p = [0.6, 0.4], target = 0 -> correct (conf=0.6, bin 6)
    // Expected bin stats (ece_bins = 10):
    //   bin 8: count=2, acc=0.5, conf=0.8 -> gap=0.3
    //   bin 6: count=2, acc=1.0, conf=0.6 -> gap=0.4
    //   ECE = 0.5 * 0.3 + 0.5 * 0.4 = 0.35
    //   MCE = max(0.3, 0.4) = 0.40
    //   accuracy = 0.75, mean_confidence = 0.70
    let l_80 = [0.8_f64.ln(), 0.2_f64.ln()];
    let l_60 = [0.6_f64.ln(), 0.4_f64.ln()];
    let batch = [l_80, l_80, l_60, l_60];
    let targets = [0usize, 1, 0, 0];

    let cfg = CalibratedDecisionObjective::new(ProperScoringRule::BrierScore).with_ece_bins(10);
    let (outs, stats) = evaluate_calibrated_batch(&batch, None, &targets, &cfg).unwrap();
    assert_eq!(outs.len(), 4);
    assert_eq!(stats.count, 4);
    assert!((stats.accuracy - 0.75).abs() < 1e-12);
    assert!((stats.mean_confidence - 0.70).abs() < 1e-12);
    assert!((stats.ece - 0.35).abs() < 1e-12, "ece={}", stats.ece);
    assert!((stats.mce - 0.40).abs() < 1e-12, "mce={}", stats.mce);

    // Variable-fanout candidate sets in a single batch
    let var_batch: Vec<Vec<f64>> = vec![
        vec![0.5, -0.5],
        vec![0.1, 0.9, -0.2],
        vec![-1.0, 0.2, 0.3, 1.4, -0.5],
    ];
    let var_targets = [0usize, 1, 3];
    let (var_outs, var_stats) =
        evaluate_calibrated_batch(&var_batch, None, &var_targets, &cfg).unwrap();
    assert_eq!(var_outs.len(), 3);
    assert_eq!(var_stats.accuracy, 1.0);

    // Soft-target batch evaluation
    let soft_targets: Vec<Vec<f64>> = vec![
        vec![0.7, 0.3],
        vec![0.1, 0.8, 0.1],
        vec![0.05, 0.10, 0.15, 0.60, 0.10],
    ];
    let (soft_outs, soft_stats) =
        evaluate_calibrated_soft_batch(&var_batch, None, &soft_targets, &cfg).unwrap();
    assert_eq!(soft_outs.len(), 3);
    assert_eq!(soft_stats.accuracy, 1.0);

    // Shift-invariant reference KL == 0 regardless of temperature
    let s = [1.2, -0.4, 0.7];
    let r_shifted = [1.2 + 13.7, -0.4 + 13.7, 0.7 + 13.7];
    let kl_cfg = CalibratedDecisionObjective::new(ProperScoringRule::LogScore)
        .with_temperature(0.42)
        .with_kl_coef(1.5);
    let with_ref = tree_factorized_calibrated_loss(&s, Some(&r_shifted), 0, &kl_cfg).unwrap();
    let without_ref = tree_factorized_calibrated_loss(&s, None, 0, &kl_cfg).unwrap();
    assert!(with_ref.kl_anchor < 1e-14);
    assert!(max_abs_diff(&with_ref.d_logits, &without_ref.d_logits) < 1e-13);

    // Single-candidate edge case (K = 1)
    let k1 = tree_factorized_calibrated_loss(&[2.5], Some(&[-1.0]), 0, &kl_cfg).unwrap();
    assert_eq!(k1.probs, vec![1.0]);
    assert_eq!(k1.d_logits, vec![0.0]);
    assert_eq!(k1.total_loss, 0.0);
    assert!(k1.is_correct);

    // Error firewall checks
    assert!(matches!(
        tree_factorized_calibrated_loss(&[], None, 0, &cfg),
        Err(FrameworkError::EmptyBatch(_))
    ));
    assert!(matches!(
        tree_factorized_calibrated_loss(&[0.1, 0.2], None, 2, &cfg),
        Err(FrameworkError::InvalidConfig(_))
    ));
    assert!(matches!(
        tree_factorized_calibrated_loss(&[0.1, 0.2], Some(&[0.1]), 0, &cfg),
        Err(FrameworkError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        tree_factorized_calibrated_loss(&[f64::NAN, 0.2], None, 0, &cfg),
        Err(FrameworkError::NumericalError(_))
    ));
    assert!(matches!(
        tree_factorized_calibrated_soft_loss(&[0.1, 0.2], None, &[0.6, 0.6], &cfg),
        Err(FrameworkError::InvalidConfig(_))
    ));
    assert!(matches!(
        tree_factorized_calibrated_soft_loss(&[0.1, 0.2], None, &[-0.1, 1.1], &cfg),
        Err(FrameworkError::InvalidConfig(_))
    ));
    let bad_temp = CalibratedDecisionObjective::default().with_temperature(0.0);
    assert!(matches!(
        tree_factorized_calibrated_loss(&[0.1, 0.2], None, 0, &bad_temp),
        Err(FrameworkError::InvalidConfig(_))
    ));
    // Safe fallback on invalid inputs to rlcd_reward_from_outcome
    assert_eq!(rlcd_reward_from_outcome(&[], 0, ProperScoringRule::BrierScore), 0.0);
    assert_eq!(
        rlcd_reward_from_outcome(&[0.5, 0.5], 2, ProperScoringRule::BrierScore),
        0.0
    );
    assert_eq!(
        rlcd_reward_from_outcome(&[f64::NAN, 0.5], 0, ProperScoringRule::LogScore),
        0.0
    );
}
