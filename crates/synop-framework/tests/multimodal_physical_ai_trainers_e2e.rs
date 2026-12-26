//! End-to-End Integration & Exact Analytical Gradient Verification Suite for Phase 3
//! Multimodal, Looped Diffusion, Intern Cascade RL & Physical AI Trainers in `synop-framework`:
//!
//! - Non-RL Distillation (`synop_framework::distill`):
//!   1. `MeanFlowTrainer` (MeanFlow average-velocity identity + adaptive p-norm)
//!   2. `ShortcutScfmTrainer` (Shortcut Models / SCFM step-size self-consistency)
//!   3. `OfflineStreamingConsistencyTrainer` (Offline-to-Streaming Unified ASR consistency)
//!   4. `CausVidWorldDistillTrainer` (CausVid / Vid2World bidirectional-to-causal world distill)
//! - Pure RL (`synop_framework::rl`):
//!   5. `GrpoGuardConfig` & `grpo_guard_regulated_ratio` + `negative_wer_reward`
//!   6. `ReinFlowTrainer` (Online RL for Flow Matching robotics policies)
//!   7. `FlowQlearningTrainer` (FQL — 3-term Flow BC + Bellman Critic + 1-Step Distilled Actor)
//!   8. `CascadeRlOrchestrator` (InternVL3.5 Stage 1 Offline DPO -> Stage 2 Online GRPO)

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_framework::alignment::DpoLossKind;
use synop_framework::core::{
    FrameworkError, FrameworkResult, HistoryCallback, TrainConfig,
};
use synop_framework::distill::{
    asr_consistency_sequence_step, causvid_world_distill_step, cumulative_velocity_from_steps,
    mean_flow_fixed_weight_surrogate, mean_flow_step, shortcut_midpoint_state, shortcut_scfm_step,
    shortcut_step_sizes, ActionGuidanceScores, AsrConsistencyConfig, CausVidConfig,
    CausVidWorldDistillTrainer, MeanFlowConfig, MeanFlowTrainer,
    OfflineStreamingConsistencyTrainer, OpdDivergenceKind, ShortcutScfmConfig,
    ShortcutScfmTrainer,
};
use synop_framework::rl::{
    flow_bc_interpolant, fql_step, grpo_guard_regulated_ratio, negative_wer_reward,
    reinflow_gaussian_log_prob, reinflow_step_loss, CascadeRlConfig, CascadeRlOrchestrator,
    CascadeRlStage, CascadeTransitionPolicy, DenoisingTrajectory, FlowGrpoConfig, FlowGrpoTrainer,
    FlowQlearningConfig, FlowQlearningTrainer, FnReward, FqlStepInput, GrpoGuardConfig,
    KlEstimator, PolicyBackend, ReinFlowConfig, ReinFlowTrainer, ReinFlowTrajectoryInput,
    RewardOutcome, RolloutBackend, RolloutPrompt, RolloutSample,
};

const FD_EPS: f64 = 1e-6;
const FD_TOL: f64 = 1e-5;

// ============================================================================
// 1. MeanFlowTrainer — Exact Finite-Diff Gradients, Convergence & Telemetry
// ============================================================================

#[test]
fn mean_flow_exact_gradients_convergence_and_telemetry() {
    let u_pred = [0.45, -1.10, 0.80, 0.25, -0.35];
    let v_t = [0.70, -0.60, 0.50, 0.90, -0.15];
    let jvp = [0.30, -0.25, 0.40, -0.50, 0.20];
    let r = 0.2;
    let t = 0.85;

    // Verify analytical d_u_pred against central finite differences across all p values
    // (both fixed-weight stop-gradient surrogate AND smooth adaptive potential Phi_p).
    for &p in &[0.0, 0.5, 1.0, 1.5] {
        let cfg = MeanFlowConfig::default()
            .with_adaptive_p(p)
            .with_adaptive_c(1e-2);
        let out = mean_flow_step(&u_pred, &v_t, &jvp, r, t, &cfg).expect("mean_flow_step");

        // Exact identity check: u_tgt = v_t - (t - r) * jvp_du_dt.
        for i in 0..u_pred.len() {
            let expected_ut = v_t[i] - (t - r) * jvp[i];
            assert!((out.u_target[i] - expected_ut).abs() < 1e-12);
        }

        for i in 0..u_pred.len() {
            let mut plus = u_pred;
            let mut minus = u_pred;
            plus[i] += FD_EPS;
            minus[i] -= FD_EPS;

            // (a) Central FD of smooth adaptive potential Phi_p (unconstrained derivative == d_u_pred).
            let phi_p = mean_flow_step(&plus, &v_t, &jvp, r, t, &cfg)
                .expect("plus")
                .effective_potential_loss;
            let phi_m = mean_flow_step(&minus, &v_t, &jvp, r, t, &cfg)
                .expect("minus")
                .effective_potential_loss;
            let fd_phi = (phi_p - phi_m) / (2.0 * FD_EPS);
            assert!(
                (out.d_u_pred[i] - fd_phi).abs() < FD_TOL,
                "MeanFlow Phi_p FD mismatch at p={p}, i={i}: analytic={}, fd={fd_phi}",
                out.d_u_pred[i]
            );

            // (b) Central FD of stop-gradient fixed-weight MSE surrogate.
            let sg_p = mean_flow_fixed_weight_surrogate(&plus, &out.u_target, out.adaptive_weight)
                .expect("sg_p");
            let sg_m =
                mean_flow_fixed_weight_surrogate(&minus, &out.u_target, out.adaptive_weight)
                    .expect("sg_m");
            let fd_sg = (sg_p - sg_m) / (2.0 * FD_EPS);
            assert!(
                (out.d_u_pred[i] - fd_sg).abs() < FD_TOL,
                "MeanFlow sg-weight FD mismatch at p={p}, i={i}: analytic={}, fd={fd_sg}",
                out.d_u_pred[i]
            );
        }
    }

    // Boundary case r == t recovers pure Flow Matching (u_tgt == v_t).
    let cfg_fm = MeanFlowConfig::default().with_adaptive_p(0.0);
    let fm_out = mean_flow_step(&u_pred, &v_t, &jvp, 0.5, 0.5, &cfg_fm).expect("r==t");
    assert_eq!(fm_out.interval_span, 0.0);
    assert_eq!(fm_out.u_target, v_t);

    // Gradient descent convergence & trainer telemetry verification.
    let history = HistoryCallback::new();
    let mut trainer = MeanFlowTrainer::new(MeanFlowConfig::default().with_adaptive_p(0.5))
        .expect("trainer")
        .with_callback(Arc::clone(&history) as Arc<dyn synop_framework::Callback>);

    let mut u = vec![-1.5, 2.0, -0.75, 1.25];
    let v_target = [0.5, -0.4, 1.1, -0.2];
    let jvp_const = [0.1, 0.2, -0.15, 0.05];
    let first = trainer
        .step_mean_flow(&u, &v_target, &jvp_const, 0.0, 1.0)
        .expect("step 1");
    for (ui, &gi) in u.iter_mut().zip(first.d_u_pred.iter()) {
        *ui -= 0.05 * gi;
    }

    let mut last_res = first.one_step_nfe_residual;
    for _ in 0..200 {
        let step_out = trainer
            .step_mean_flow(&u, &v_target, &jvp_const, 0.0, 1.0)
            .expect("step");
        for (ui, &gi) in u.iter_mut().zip(step_out.d_u_pred.iter()) {
            *ui -= 0.05 * gi;
        }
        last_res = step_out.one_step_nfe_residual;
    }

    assert_eq!(trainer.total_steps(), 201);
    assert_eq!(history.step_history().len(), 201);
    assert!(last_res < 1e-4, "1-NFE residual should converge: {last_res}");
    assert!(trainer.last_loss() < first.loss * 1e-4);
    assert!(trainer.mean_loss() > 0.0 && trainer.mean_loss().is_finite());
    assert!(trainer.one_step_nfe_residual() > 0.0 && trainer.one_step_nfe_residual() < first.one_step_nfe_residual);
}

// ============================================================================
// 2. ShortcutScfmTrainer — Exact Finite-Diff Gradients, Helpers & Telemetry
// ============================================================================

#[test]
fn shortcut_scfm_exact_gradients_and_convergence() {
    let s_2d = [0.35, -0.80, 1.15, -0.20];
    let s_1 = [0.50, -0.40, 0.90, 0.10];
    let s_2 = [0.60, -0.20, 0.70, 0.30];
    let s_base = [0.15, -0.55, 0.45, 0.25];
    let v_true = [0.55, -0.30, 0.80, 0.20];
    let s_sub_a = [0.48, -0.42, 0.92, 0.08];
    let s_sub_b = [0.52, -0.35, 0.84, 0.16];
    let s_sub_c = [0.58, -0.26, 0.76, 0.24];
    let s_sub_d = [0.62, -0.17, 0.68, 0.32];
    let s_cum = cumulative_velocity_from_steps(&[&s_sub_a, &s_sub_b, &s_sub_c, &s_sub_d])
        .expect("cumulative velocity");

    // Verify Euler midpoint helper and dyadic step schedule.
    let x_t = [1.0, -0.5, 0.25, 0.75];
    let x_mid = shortcut_midpoint_state(&x_t, &s_1, 0.25).expect("midpoint");
    for i in 0..4 {
        assert!((x_mid[i] - (x_t[i] + 0.25 * s_1[i])).abs() < 1e-12);
    }
    let dyadic = shortcut_step_sizes(4).expect("dyadic");
    assert_eq!(dyadic, vec![0.0625, 0.125, 0.25, 0.5]);

    let cfg = ShortcutScfmConfig::default()
        .with_sc_weight(1.2)
        .with_fm_weight(0.4)
        .with_cumulative_weight(0.35);
    let out = shortcut_scfm_step(
        &s_2d,
        &s_1,
        &s_2,
        0.25,
        0.25,
        Some((&s_base, &v_true)),
        Some(&s_cum),
        &cfg,
    )
    .expect("shortcut_scfm_step");

    // Check s_target = 0.5 * (s_1 + s_2).
    for i in 0..4 {
        assert!((out.s_target[i] - 0.5 * (s_1[i] + s_2[i])).abs() < 1e-12);
    }

    // Central finite differences on BOTH s_2d and s_base.
    for i in 0..4 {
        let mut plus = s_2d;
        let mut minus = s_2d;
        plus[i] += FD_EPS;
        minus[i] -= FD_EPS;
        let lp = shortcut_scfm_step(
            &plus,
            &s_1,
            &s_2,
            0.25,
            0.25,
            Some((&s_base, &v_true)),
            Some(&s_cum),
            &cfg,
        )
        .expect("plus")
        .total_loss;
        let lm = shortcut_scfm_step(
            &minus,
            &s_1,
            &s_2,
            0.25,
            0.25,
            Some((&s_base, &v_true)),
            Some(&s_cum),
            &cfg,
        )
        .expect("minus")
        .total_loss;
        let fd = (lp - lm) / (2.0 * FD_EPS);
        assert!(
            (out.d_s_2d[i] - fd).abs() < FD_TOL,
            "ShortcutScfm d_s_2d FD mismatch at i={i}: analytic={}, fd={fd}",
            out.d_s_2d[i]
        );
    }

    let d_s_base = out.d_s_base.as_ref().expect("d_s_base present");
    for i in 0..4 {
        let mut plus = s_base;
        let mut minus = s_base;
        plus[i] += FD_EPS;
        minus[i] -= FD_EPS;
        let lp = shortcut_scfm_step(
            &s_2d,
            &s_1,
            &s_2,
            0.25,
            0.25,
            Some((&plus, &v_true)),
            Some(&s_cum),
            &cfg,
        )
        .expect("plus")
        .total_loss;
        let lm = shortcut_scfm_step(
            &s_2d,
            &s_1,
            &s_2,
            0.25,
            0.25,
            Some((&minus, &v_true)),
            Some(&s_cum),
            &cfg,
        )
        .expect("minus")
        .total_loss;
        let fd = (lp - lm) / (2.0 * FD_EPS);
        assert!(
            (d_s_base[i] - fd).abs() < FD_TOL,
            "ShortcutScfm d_s_base FD mismatch at i={i}: analytic={}, fd={fd}",
            d_s_base[i]
        );
    }

    // Trainer convergence & telemetry.
    let mut trainer = ShortcutScfmTrainer::new(cfg).expect("trainer");
    let mut cur_s2d = s_2d.to_vec();
    let mut cur_sbase = s_base.to_vec();
    let mut first_loss = 0.0;
    let mut final_loss = 0.0;
    for step in 0..120 {
        let rep = trainer
            .step_shortcut(
                &cur_s2d,
                &s_1,
                &s_2,
                0.25,
                0.25,
                Some((&cur_sbase, &v_true)),
                Some(&s_cum),
            )
            .expect("step_shortcut");
        if step == 0 {
            first_loss = rep.total_loss;
        }
        final_loss = rep.total_loss;
        for (x, &g) in cur_s2d.iter_mut().zip(rep.d_s_2d.iter()) {
            *x -= 0.5 * g;
        }
        if let Some(ref gb) = rep.d_s_base {
            for (x, &g) in cur_sbase.iter_mut().zip(gb.iter()) {
                *x -= 0.5 * g;
            }
        }
    }
    assert_eq!(trainer.total_steps(), 120);
    assert!(final_loss < first_loss * 1e-4, "ShortcutScfm must converge");
    assert!(trainer.mean_sc_loss() > 0.0 && trainer.mean_fm_loss() > 0.0);
    assert!(trainer.mean_cumulative_loss() > 0.0);
}

// ============================================================================
// 3. OfflineStreamingConsistencyTrainer — All Divergences, Masking & Agreement
// ============================================================================

#[test]
fn asr_offline_streaming_consistency_gradients_masking_and_agreement() {
    let stream_frames = [
        vec![0.4, -0.2, 1.1, -0.6, 0.3],
        vec![-0.5, 0.8, -0.3, 0.9, 0.1],
        vec![1.2, 0.1, -0.4, 0.2, -0.8], // masked padded frame
    ];
    let offline_frames = [
        vec![-0.3, 1.4, 0.2, -0.5, 0.1],
        vec![0.1, -0.2, 0.4, 1.5, -0.3],
        vec![-2.0, 2.0, 0.0, 0.0, 0.0],
    ];
    let targets = [Some(1usize), Some(3usize), Some(0usize)];
    let mask = [true, true, false];

    let stream_refs: Vec<&[f64]> = stream_frames.iter().map(Vec::as_slice).collect();
    let offline_refs: Vec<&[f64]> = offline_frames.iter().map(Vec::as_slice).collect();

    for div in [
        OpdDivergenceKind::ForwardKl,
        OpdDivergenceKind::ReverseKl,
        OpdDivergenceKind::GeneralizedJsd { beta: 0.5 },
        OpdDivergenceKind::SkewKl { alpha: 0.3 },
    ] {
        let cfg = AsrConsistencyConfig::default()
            .with_temperature(2.5)
            .with_divergence(div)
            .with_distill_weight(1.0)
            .with_ce_weight(0.4)
            .with_blank_token_id(0);
        let out = asr_consistency_sequence_step(
            &stream_refs,
            &offline_refs,
            Some(&targets),
            Some(&mask),
            &cfg,
        )
        .expect("asr step");

        // Masked frame 2 must receive exact zero gradient and zero divergence.
        assert_eq!(out.per_frame_divergence[2], 0.0);
        assert_eq!(out.d_student_logits[2], vec![0.0; 5]);
        assert_eq!(out.active_frames, 2);

        // Central finite differences across EVERY frame and vocab index.
        for f in 0..stream_frames.len() {
            for v in 0..stream_frames[f].len() {
                let mut plus = stream_frames.clone();
                let mut minus = stream_frames.clone();
                plus[f][v] += FD_EPS;
                minus[f][v] -= FD_EPS;
                let p_refs: Vec<&[f64]> = plus.iter().map(Vec::as_slice).collect();
                let m_refs: Vec<&[f64]> = minus.iter().map(Vec::as_slice).collect();
                let lp = asr_consistency_sequence_step(
                    &p_refs,
                    &offline_refs,
                    Some(&targets),
                    Some(&mask),
                    &cfg,
                )
                .expect("plus")
                .total_loss;
                let lm = asr_consistency_sequence_step(
                    &m_refs,
                    &offline_refs,
                    Some(&targets),
                    Some(&mask),
                    &cfg,
                )
                .expect("minus")
                .total_loss;
                let fd = (lp - lm) / (2.0 * FD_EPS);
                assert!(
                    (out.d_student_logits[f][v] - fd).abs() < FD_TOL,
                    "ASR consistency FD mismatch for {div:?} at ({f},{v}): analytic={}, fd={fd}",
                    out.d_student_logits[f][v]
                );
            }
        }
    }

    // Convergence test: streaming student aligns to offline teacher, driving top-1 agreement 0.0 -> 1.0.
    let cfg = AsrConsistencyConfig::default()
        .with_temperature(1.5)
        .with_divergence(OpdDivergenceKind::GeneralizedJsd { beta: 0.5 })
        .with_distill_weight(1.0)
        .with_ce_weight(0.5)
        .with_blank_token_id(0);
    let mut trainer = OfflineStreamingConsistencyTrainer::new(cfg).expect("asr trainer");
    let mut student = [vec![0.5, -0.3, 0.2, -0.4], vec![0.8, 0.1, -0.5, 0.0]];
    let teacher = [vec![-0.4, 2.1, -0.2, 0.1], vec![-0.2, 0.0, 2.4, -0.1]];
    let teacher_refs: Vec<&[f64]> = teacher.iter().map(Vec::as_slice).collect();
    let frame_targets = [Some(1usize), Some(2usize)];

    let mut initial_agreement = 0.0;
    let mut final_agreement = 0.0;
    let mut final_non_blank = None;
    for step in 0..80 {
        let s_refs: Vec<&[f64]> = student.iter().map(Vec::as_slice).collect();
        let rep = trainer
            .step_sequence(&s_refs, &teacher_refs, Some(&frame_targets), None)
            .expect("step_sequence");
        if step == 0 {
            initial_agreement = rep.top1_agreement;
        }
        final_agreement = rep.top1_agreement;
        final_non_blank = rep.non_blank_top1_agreement;
        for f in 0..student.len() {
            for v in 0..student[f].len() {
                student[f][v] -= 0.6 * rep.d_student_logits[f][v];
            }
        }
    }
    assert_eq!(initial_agreement, 0.0);
    assert_eq!(final_agreement, 1.0);
    assert_eq!(final_non_blank, Some(1.0));
    assert_eq!(trainer.total_steps(), 80);
    assert_eq!(trainer.total_active_frames(), 160);
    assert!(trainer.mean_top1_agreement() > 0.5);
}

// ============================================================================
// 4. CausVidWorldDistillTrainer — Exact Finite-Diff Gradients & Convergence
// ============================================================================

#[test]
fn causvid_world_distill_exact_gradients_and_convergence() {
    let student = [
        vec![0.30, -0.50, 0.80, 0.10],
        vec![-0.20, 0.65, -0.40, 0.90],
        vec![0.55, 0.25, -0.75, -0.15],
    ];
    let teacher = [
        vec![0.70, -0.10, 0.40, 0.60],
        vec![0.15, 0.30, -0.10, 0.45],
        vec![0.20, 0.60, -0.25, 0.35],
    ];
    let fake_critic = [
        vec![0.50, -0.35, 0.65, 0.25],
        vec![-0.05, 0.55, -0.25, 0.70],
        vec![0.40, 0.35, -0.60, 0.05],
    ];
    let student_uncond = [
        vec![0.10, -0.20, 0.30, 0.05],
        vec![-0.10, 0.25, -0.15, 0.40],
        vec![0.20, 0.10, -0.30, -0.05],
    ];
    let teacher_uncond = [
        vec![0.25, -0.05, 0.15, 0.20],
        vec![0.05, 0.10, -0.05, 0.15],
        vec![0.10, 0.25, -0.10, 0.10],
    ];
    let frame_weights = [1.0, 1.5, 2.5];

    let s_refs: Vec<&[f64]> = student.iter().map(Vec::as_slice).collect();
    let t_refs: Vec<&[f64]> = teacher.iter().map(Vec::as_slice).collect();
    let f_refs: Vec<&[f64]> = fake_critic.iter().map(Vec::as_slice).collect();
    let su_refs: Vec<&[f64]> = student_uncond.iter().map(Vec::as_slice).collect();
    let tu_refs: Vec<&[f64]> = teacher_uncond.iter().map(Vec::as_slice).collect();

    let cfg = CausVidConfig::default()
        .with_score_matching_weight(1.0)
        .with_dmd_weight(0.4)
        .with_normalize_dmd(true)
        .with_action_guidance_weight(0.6)
        .with_action_guidance_scale(1.5);

    let ag = ActionGuidanceScores {
        student_uncond_scores: &su_refs,
        teacher_uncond_scores: &tu_refs,
    };
    let out = causvid_world_distill_step(
        &s_refs,
        &t_refs,
        Some(&f_refs),
        Some(ag),
        Some(&frame_weights),
        &cfg,
    )
    .expect("causvid step");

    assert_eq!(out.per_frame_losses.len(), 3);
    assert!((out.normalized_frame_weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    // Central FD on d_student_score across all frames and dimensions.
    for f in 0..student.len() {
        for j in 0..student[f].len() {
            let mut plus = student.clone();
            let mut minus = student.clone();
            plus[f][j] += FD_EPS;
            minus[f][j] -= FD_EPS;
            let p_refs: Vec<&[f64]> = plus.iter().map(Vec::as_slice).collect();
            let m_refs: Vec<&[f64]> = minus.iter().map(Vec::as_slice).collect();
            let lp = causvid_world_distill_step(
                &p_refs,
                &t_refs,
                Some(&f_refs),
                Some(ag),
                Some(&frame_weights),
                &cfg,
            )
            .expect("plus")
            .total_loss;
            let lm = causvid_world_distill_step(
                &m_refs,
                &t_refs,
                Some(&f_refs),
                Some(ag),
                Some(&frame_weights),
                &cfg,
            )
            .expect("minus")
            .total_loss;
            let fd = (lp - lm) / (2.0 * FD_EPS);
            assert!(
                (out.d_student_score[f][j] - fd).abs() < FD_TOL,
                "CausVid d_student_score FD mismatch at ({f},{j}): analytic={}, fd={fd}",
                out.d_student_score[f][j]
            );
        }
    }

    // Central FD on d_student_uncond_score as well.
    let d_uncond = out
        .d_student_uncond_score
        .as_ref()
        .expect("d_student_uncond_score present");
    for f in 0..student_uncond.len() {
        for j in 0..student_uncond[f].len() {
            let mut plus = student_uncond.clone();
            let mut minus = student_uncond.clone();
            plus[f][j] += FD_EPS;
            minus[f][j] -= FD_EPS;
            let pu_refs: Vec<&[f64]> = plus.iter().map(Vec::as_slice).collect();
            let mu_refs: Vec<&[f64]> = minus.iter().map(Vec::as_slice).collect();
            let lp = causvid_world_distill_step(
                &s_refs,
                &t_refs,
                Some(&f_refs),
                Some(ActionGuidanceScores {
                    student_uncond_scores: &pu_refs,
                    teacher_uncond_scores: &tu_refs,
                }),
                Some(&frame_weights),
                &cfg,
            )
            .expect("plus")
            .total_loss;
            let lm = causvid_world_distill_step(
                &s_refs,
                &t_refs,
                Some(&f_refs),
                Some(ActionGuidanceScores {
                    student_uncond_scores: &mu_refs,
                    teacher_uncond_scores: &tu_refs,
                }),
                Some(&frame_weights),
                &cfg,
            )
            .expect("minus")
            .total_loss;
            let fd = (lp - lm) / (2.0 * FD_EPS);
            assert!(
                (d_uncond[f][j] - fd).abs() < FD_TOL,
                "CausVid d_student_uncond_score FD mismatch at ({f},{j}): analytic={}, fd={fd}",
                d_uncond[f][j]
            );
        }
    }

    // Trainer convergence & telemetry verification.
    let mut trainer = CausVidWorldDistillTrainer::new(
        CausVidConfig::default()
            .with_dmd_weight(0.0)
            .with_action_guidance_weight(0.5),
    )
    .expect("causvid trainer");
    let mut cur_s = student.to_vec();
    let mut cur_su = student_uncond.to_vec();
    let mut first_loss = 0.0;
    let mut final_loss = 0.0;
    for step in 0..140 {
        let sr: Vec<&[f64]> = cur_s.iter().map(Vec::as_slice).collect();
        let sur: Vec<&[f64]> = cur_su.iter().map(Vec::as_slice).collect();
        let rep = trainer
            .step_world_distill(
                &sr,
                &t_refs,
                None,
                Some(ActionGuidanceScores {
                    student_uncond_scores: &sur,
                    teacher_uncond_scores: &tu_refs,
                }),
                None,
            )
            .expect("step_world_distill");
        if step == 0 {
            first_loss = rep.total_loss;
        }
        final_loss = rep.total_loss;
        for f in 0..cur_s.len() {
            for j in 0..cur_s[f].len() {
                cur_s[f][j] -= 1.0 * rep.d_student_score[f][j];
                if let Some(ref du) = rep.d_student_uncond_score {
                    cur_su[f][j] -= 1.0 * du[f][j];
                }
            }
        }
    }
    assert_eq!(trainer.total_steps(), 140);
    assert_eq!(trainer.total_frames(), 420);
    assert!(final_loss < first_loss * 1e-4, "CausVid loss must converge");
}

// ============================================================================
// 5. GrpoGuardConfig & negative_wer_reward
// ============================================================================

#[test]
fn grpo_guard_stabilizes_noisy_timesteps_and_integrates_with_flow_grpo() {
    let guard_cfg = GrpoGuardConfig::default()
        .with_target_std(0.15)
        .with_clip_bounds(0.2, 0.28);

    // High-variance noisy timestep: raw log-ratios range in [-6, +6] -> raw exp(6) ~= 403!
    let noisy_deltas = [-6.0, -2.0, 2.0, 6.0];
    let noisy_out = grpo_guard_regulated_ratio(&noisy_deltas, &guard_cfg).expect("noisy guard");
    assert!(noisy_out.raw_std > 4.0);
    assert!(noisy_out.normalization_scale > 20.0);

    // Verify normalized log-ratio std is regulated to target_std (~0.15).
    let norm_mean: f64 = noisy_out.normalized_log_ratios.iter().sum::<f64>() / 4.0;
    let norm_std: f64 = (noisy_out
        .normalized_log_ratios
        .iter()
        .map(|&x| (x - norm_mean).powi(2))
        .sum::<f64>()
        / 4.0)
        .sqrt();
    assert!(
        (norm_std - guard_cfg.target_std).abs() < 1e-4,
        "regulated std should match target_std, got {norm_std}"
    );
    for &r in &noisy_out.regulated_ratios {
        assert!(
            (1.0 - guard_cfg.eps_low - 1e-12..=1.0 + guard_cfg.eps_high + 1e-12).contains(&r),
            "regulated ratio out of asymmetric clip bounds: {r}"
        );
    }

    // Low-variance clean timestep stays untouched (normalization_scale == 1.0).
    let clean_deltas = [-0.04, -0.01, 0.01, 0.04];
    let clean_out = grpo_guard_regulated_ratio(&clean_deltas, &guard_cfg).expect("clean guard");
    assert_eq!(clean_out.normalization_scale, 1.0);
    assert_eq!(clean_out.clip_fraction, 0.0);
    for (&raw, &norm) in clean_deltas
        .iter()
        .zip(clean_out.normalized_log_ratios.iter())
    {
        assert!((raw - norm).abs() < 1e-12);
    }

    // End-to-end integration with FlowGrpoTrainer::with_grpo_guard.
    struct DummyFlowPolicy {
        shift: f32,
        gen: u64,
    }
    impl PolicyBackend for DummyFlowPolicy {
        fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
            Ok(samples
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let n = s.as_denoising().map_or(2, |d| d.step_log_probs.len());
                    // Inject huge spread on step 0, calm spread on step 1.
                    let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                    vec![-1.0 + sign * 5.0 + self.shift; n]
                })
                .collect())
        }
        fn apply_step(
            &mut self,
            _samples: &[RolloutSample],
            grads: &[Vec<f32>],
            lr: f64,
            _max_grad_norm: Option<f64>,
        ) -> FrameworkResult<f64> {
            let norm_sq: f64 = grads
                .iter()
                .flat_map(|g| g.iter())
                .map(|&v| (v as f64) * (v as f64))
                .sum();
            self.shift -= (lr * norm_sq.sqrt()) as f32;
            self.gen += 1;
            Ok(norm_sq.sqrt())
        }
        fn weight_generation(&self) -> u64 {
            self.gen
        }
        fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
            let mut m = BTreeMap::new();
            m.insert("shift".to_owned(), vec![self.shift]);
            Ok(m)
        }
    }
    struct DummyFlowRollout;
    impl RolloutBackend for DummyFlowRollout {
        fn generate(
            &self,
            prompts: &[RolloutPrompt],
            group_size: usize,
        ) -> FrameworkResult<Vec<RolloutSample>> {
            let mut out = Vec::new();
            let mut sid = 0u64;
            for p in prompts {
                for g in 0..group_size {
                    sid += 1;
                    out.push(RolloutSample::denoising(
                        sid,
                        p.prompt_id,
                        DenoisingTrajectory {
                            latent_shape: [1, 1, 1, 4, 4],
                            timesteps: vec![0.9, 0.5, 0.1],
                            step_log_probs: vec![-1.0, -1.0, -1.0],
                            step_ref_log_probs: Some(vec![-1.0, -1.0, -1.0]),
                            step_weights: None,
                            pred_velocity_or_eps: vec![0.0; 16],
                            ref_velocity_or_eps: None,
                            target_velocity_or_eps: vec![0.0; 16],
                            final_sample: vec![g as f32; 16],
                            prompt_embedding: p.conditioning.clone(),
                        },
                    ));
                }
            }
            Ok(out)
        }
    }

    let flow_cfg = FlowGrpoConfig {
        train: TrainConfig::default(),
        group_size: 4,
        ..FlowGrpoConfig::default()
    };
    let reward_fn = Arc::new(FnReward::new(
        "dummy_flow_reward",
        |samples: &[RolloutSample]| {
            Ok(samples
                .iter()
                .enumerate()
                .map(|(i, _)| RewardOutcome::scalar((i as f32) * 0.5))
                .collect())
        },
    ));
    let mut trainer = FlowGrpoTrainer::new(
        flow_cfg,
        DummyFlowPolicy { shift: 0.0, gen: 0 },
        Arc::new(DummyFlowRollout),
        reward_fn,
    )
    .expect("FlowGrpoTrainer")
    .with_grpo_guard(guard_cfg)
    .expect("with_grpo_guard");

    let summary = trainer
        .train_step(&[RolloutPrompt::from_conditioning(1, vec![0.5, 0.5])])
        .expect("guarded train_step");
    let mean_scale = summary
        .metrics
        .get("flow_grpo/grpo_guard_mean_scale")
        .expect("grpo_guard_mean_scale metric emitted");
    assert!(mean_scale > 10.0, "noisy step should trigger scale > 10, got {mean_scale}");
    assert!(summary.loss.is_finite());
}

#[test]
fn negative_wer_reward_exact_levenshtein_cases() {
    // Identical utterances (including empty) -> exact 0.0 (never -0.0).
    assert_eq!(negative_wer_reward(&[], &[]).to_bits(), 0.0f64.to_bits());
    assert_eq!(
        negative_wer_reward(&["hello", "world"], &["hello", "world"]).to_bits(),
        0.0f64.to_bits()
    );

    // Empty reference with hallucinated insertions -> -(H.len()).
    assert_eq!(negative_wer_reward(&[], &["uh", "um", "hello"]), -3.0);

    // Empty hypothesis against non-empty reference -> -1.0 (100% deletions).
    assert_eq!(negative_wer_reward(&["a", "b", "c"], &[]), -1.0);

    // Single substitution: 1 / 4 = -0.25.
    assert!(
        (negative_wer_reward(
            &["the", "quick", "brown", "fox"],
            &["the", "fast", "brown", "fox"]
        ) - (-0.25))
            .abs()
            < 1e-12
    );

    // Single deletion: 1 / 4 = -0.25.
    assert!(
        (negative_wer_reward(&["the", "quick", "brown", "fox"], &["the", "brown", "fox"])
            - (-0.25))
            .abs()
            < 1e-12
    );

    // Excess insertions yield reward strictly below -1.0.
    assert_eq!(
        negative_wer_reward(&["yes"], &["yes", "no", "maybe", "sure"]),
        -3.0
    );

    // Classic multi-edit Levenshtein (1 sub + 1 ins + 1 del = 3 edits over 5 ref words = -0.6).
    let r = ["we", "build", "fast", "neural", "models"];
    let h = ["we", "train", "very", "fast", "models"];
    // we==we, build->train (sub), +very (ins), fast==fast, -neural (del), models==models => 3/5 = 0.6
    assert!((negative_wer_reward(&r, &h) - (-0.6)).abs() < 1e-12);
}

// ============================================================================
// 6. ReinFlowTrainer — Exact Gaussian Log-Prob, Finite-Diff Grads & Group GRPO
// ============================================================================

#[test]
fn reinflow_exact_gaussian_log_prob_gradients_and_group_optimization() {
    let mu = [
        vec![0.20, -0.35, 0.60],
        vec![-0.10, 0.45, 0.15],
        vec![0.50, -0.20, -0.40],
        vec![0.05, 0.10, 0.30],
    ];
    let log_sigma = [
        vec![-0.8, -0.5, -1.0],
        vec![-0.7, -0.9, -0.6],
        vec![-1.1, -0.4, -0.8],
        vec![-0.6, -0.7, -0.5],
    ];
    let next_actions = [
        vec![0.32, -0.18, 0.48],
        vec![0.05, 0.30, 0.31],
        vec![0.41, -0.05, -0.55],
        vec![0.22, -0.10, 0.45],
    ];

    let mu_refs: Vec<&[f64]> = mu.iter().map(Vec::as_slice).collect();
    let ls_refs: Vec<&[f64]> = log_sigma.iter().map(Vec::as_slice).collect();
    let act_refs: Vec<&[f64]> = next_actions.iter().map(Vec::as_slice).collect();

    // Direct Gaussian log-prob check against explicit closed form.
    let (base_lp, per_step) =
        reinflow_gaussian_log_prob(&mu_refs, &ls_refs, &act_refs).expect("gaussian log prob");
    let mut manual_lp = 0.0;
    for k in 0..4 {
        let mut s = 0.0;
        for d in 0..3 {
            let sigma = log_sigma[k][d].exp();
            let z = (next_actions[k][d] - mu[k][d]) / sigma;
            s += -0.5 * (z * z + 2.0 * sigma.ln() + (2.0 * std::f64::consts::PI).ln());
        }
        assert!((per_step[k] - s).abs() < 1e-12);
        manual_lp += s;
    }
    assert!((base_lp - manual_lp).abs() < 1e-12);

    // Choose old_log_prob close to base_lp so importance ratio sits smoothly inside unclipped region.
    let old_lp = base_lp - 0.05;
    let ref_lp = base_lp + 0.08;
    let advantage = 1.35;

    for kl_kind in [KlEstimator::K1, KlEstimator::K2, KlEstimator::K3] {
        let cfg = ReinFlowConfig::default()
            .with_clip_range(0.2, 0.25)
            .with_entropy_coef(0.03)
            .with_kl_beta(0.05)
            .with_kl_estimator(kl_kind);
        let out = reinflow_step_loss(
            &mu_refs,
            &ls_refs,
            &act_refs,
            old_lp,
            advantage,
            Some(ref_lp),
            &cfg,
        )
        .expect("reinflow_step_loss");
        assert!(!out.clipped);

        // Central FD wrt every mu[k][d] and log_sigma[k][d].
        for k in 0..4 {
            for d in 0..3 {
                let mut mu_p = mu.clone();
                let mut mu_m = mu.clone();
                mu_p[k][d] += FD_EPS;
                mu_m[k][d] -= FD_EPS;
                let pr: Vec<&[f64]> = mu_p.iter().map(Vec::as_slice).collect();
                let mr: Vec<&[f64]> = mu_m.iter().map(Vec::as_slice).collect();
                let lp = reinflow_step_loss(
                    &pr,
                    &ls_refs,
                    &act_refs,
                    old_lp,
                    advantage,
                    Some(ref_lp),
                    &cfg,
                )
                .expect("plus")
                .total_loss;
                let lm = reinflow_step_loss(
                    &mr,
                    &ls_refs,
                    &act_refs,
                    old_lp,
                    advantage,
                    Some(ref_lp),
                    &cfg,
                )
                .expect("minus")
                .total_loss;
                let fd_mu = (lp - lm) / (2.0 * FD_EPS);
                assert!(
                    (out.d_mu[k][d] - fd_mu).abs() < FD_TOL,
                    "ReinFlow d_mu FD mismatch ({kl_kind:?}) at ({k},{d}): analytic={}, fd={fd_mu}",
                    out.d_mu[k][d]
                );

                let mut ls_p = log_sigma.clone();
                let mut ls_m = log_sigma.clone();
                ls_p[k][d] += FD_EPS;
                ls_m[k][d] -= FD_EPS;
                let lpr: Vec<&[f64]> = ls_p.iter().map(Vec::as_slice).collect();
                let lmr: Vec<&[f64]> = ls_m.iter().map(Vec::as_slice).collect();
                let lp = reinflow_step_loss(
                    &mu_refs,
                    &lpr,
                    &act_refs,
                    old_lp,
                    advantage,
                    Some(ref_lp),
                    &cfg,
                )
                .expect("plus")
                .total_loss;
                let lm = reinflow_step_loss(
                    &mu_refs,
                    &lmr,
                    &act_refs,
                    old_lp,
                    advantage,
                    Some(ref_lp),
                    &cfg,
                )
                .expect("minus")
                .total_loss;
                let fd_ls = (lp - lm) / (2.0 * FD_EPS);
                assert!(
                    (out.d_log_sigma[k][d] - fd_ls).abs() < FD_TOL,
                    "ReinFlow d_log_sigma FD mismatch ({kl_kind:?}) at ({k},{d}): analytic={}, fd={fd_ls}",
                    out.d_log_sigma[k][d]
                );
            }
        }
    }

    // Group GRPO step via ReinFlowTrainer updates telemetry and pushes mu toward high-reward trajectory.
    let mut trainer = ReinFlowTrainer::new(
        ReinFlowConfig::default()
            .with_entropy_coef(0.01)
            .with_kl_beta(0.0),
    )
    .expect("ReinFlowTrainer");

    let mut shared_mu = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
    let mut shared_ls = [vec![-0.5, -0.5], vec![-0.5, -0.5]];
    let good_actions = [vec![0.8, 0.8], vec![0.9, 0.9]];
    let bad_actions = [vec![-0.8, -0.8], vec![-0.9, -0.9]];
    let good_refs: Vec<&[f64]> = good_actions.iter().map(Vec::as_slice).collect();
    let bad_refs: Vec<&[f64]> = bad_actions.iter().map(Vec::as_slice).collect();

    for _ in 0..20 {
        let mr: Vec<&[f64]> = shared_mu.iter().map(Vec::as_slice).collect();
        let lsr: Vec<&[f64]> = shared_ls.iter().map(Vec::as_slice).collect();
        let (old_good, _) = reinflow_gaussian_log_prob(&mr, &lsr, &good_refs).expect("lp good");
        let (old_bad, _) = reinflow_gaussian_log_prob(&mr, &lsr, &bad_refs).expect("lp bad");
        let report = trainer
            .step_group(&[
                ReinFlowTrajectoryInput {
                    group_id: 1,
                    reward: 2.0,
                    mu: &mr,
                    log_sigma: &lsr,
                    next_actions: &good_refs,
                    old_log_prob: old_good,
                    ref_log_prob: None,
                },
                ReinFlowTrajectoryInput {
                    group_id: 1,
                    reward: -2.0,
                    mu: &mr,
                    log_sigma: &lsr,
                    next_actions: &bad_refs,
                    old_log_prob: old_bad,
                    ref_log_prob: None,
                },
            ])
            .expect("step_group");

        for out in &report.trajectory_outputs {
            for k in 0..2 {
                for d in 0..2 {
                    shared_mu[k][d] -= 0.05 * out.d_mu[k][d];
                    shared_ls[k][d] = (shared_ls[k][d] - 0.01 * out.d_log_sigma[k][d]).clamp(-5.0, 1.0);
                }
            }
        }
    }

    assert_eq!(trainer.total_steps(), 20);
    assert_eq!(trainer.total_trajectories(), 40);
    // Policy mean must move decisively toward the positive high-reward trajectory!
    assert!(shared_mu[0][0] > 0.3 && shared_mu[1][1] > 0.3, "mu={shared_mu:?}");
}

// ============================================================================
// 7. FlowQlearningTrainer (FQL) — Exact 3-Term Finite-Diff & Convergence
// ============================================================================

#[test]
fn flow_qlearning_fql_exact_gradients_and_zero_bptt_convergence() {
    // Differentiable quadratic critic Q(a) = -0.5 * sum_i w_i * (a_i - a_star_i)^2 + 3.0.
    let a_star = [0.9, -0.7, 0.4, 1.2];
    let q_weights = [1.5, 2.0, 0.8, 1.2];
    let eval_q = |a: &[f64]| -> (f64, Vec<f64>) {
        let mut q = 3.0;
        let mut grad = Vec::with_capacity(a.len());
        for i in 0..a.len() {
            let diff = a[i] - a_star[i];
            q -= 0.5 * q_weights[i] * diff * diff;
            grad.push(-q_weights[i] * diff);
        }
        (q, grad)
    };

    let a0 = [-0.4, 0.2, -0.6, 0.3];
    let a1 = [0.8, -0.5, 0.5, 1.0];
    let a_mid = flow_bc_interpolant(&a0, &a1, 0.4).expect("interpolant");
    for i in 0..4 {
        assert!((a_mid[i] - (0.6 * a0[i] + 0.4 * a1[i])).abs() < 1e-12);
    }

    let v_pred = [0.9, -0.4, 0.8, 0.5];
    let q_pred = 1.75;
    let reward = 0.6;
    let next_target_q = 2.1;
    let a_1step = [0.25, -0.15, 0.10, 0.45];
    let a_flow_sg = [0.82, -0.52, 0.48, 0.98];
    let (q_1step, d_q_da) = eval_q(&a_1step);

    let cfg = FlowQlearningConfig::default()
        .with_gamma(0.95)
        .with_alpha_distill(4.0)
        .with_term_weights(1.2, 0.8, 1.5);

    let input = FqlStepInput {
        v_pred: &v_pred,
        a0_noise: &a0,
        a1_data: &a1,
        q_pred,
        reward,
        done: false,
        next_target_q,
        a_1step: &a_1step,
        a_flow_sg: &a_flow_sg,
        q_1step,
        d_q_da: &d_q_da,
    };
    let out = fql_step(&input, &cfg).expect("fql_step");

    // (a) Central FD wrt v_pred.
    for i in 0..4 {
        let mut vp = v_pred;
        let mut vm = v_pred;
        vp[i] += FD_EPS;
        vm[i] -= FD_EPS;
        let lp = fql_step(&FqlStepInput { v_pred: &vp, ..input }, &cfg)
            .expect("plus")
            .total_loss;
        let lm = fql_step(&FqlStepInput { v_pred: &vm, ..input }, &cfg)
            .expect("minus")
            .total_loss;
        let fd = (lp - lm) / (2.0 * FD_EPS);
        assert!(
            (out.d_v_pred[i] - fd).abs() < FD_TOL,
            "FQL d_v_pred FD mismatch at i={i}: analytic={}, fd={fd}",
            out.d_v_pred[i]
        );
    }

    // (b) Central FD wrt q_pred.
    let lp_q = fql_step(
        &FqlStepInput {
            q_pred: q_pred + FD_EPS,
            ..input
        },
        &cfg,
    )
    .expect("plus q")
    .total_loss;
    let lm_q = fql_step(
        &FqlStepInput {
            q_pred: q_pred - FD_EPS,
            ..input
        },
        &cfg,
    )
    .expect("minus q")
    .total_loss;
    let fd_q = (lp_q - lm_q) / (2.0 * FD_EPS);
    assert!(
        (out.d_q_pred - fd_q).abs() < FD_TOL,
        "FQL d_q_pred FD mismatch: analytic={}, fd={fd_q}",
        out.d_q_pred
    );

    // (c) Central FD wrt a_1step (propagating through real critic Q(a_1step) + distillation penalty).
    for i in 0..4 {
        let mut ap = a_1step;
        let mut am = a_1step;
        ap[i] += FD_EPS;
        am[i] -= FD_EPS;
        let (qp, gp) = eval_q(&ap);
        let (qm, gm) = eval_q(&am);
        let lp = fql_step(
            &FqlStepInput {
                a_1step: &ap,
                q_1step: qp,
                d_q_da: &gp,
                ..input
            },
            &cfg,
        )
        .expect("plus a")
        .total_loss;
        let lm = fql_step(
            &FqlStepInput {
                a_1step: &am,
                q_1step: qm,
                d_q_da: &gm,
                ..input
            },
            &cfg,
        )
        .expect("minus a")
        .total_loss;
        let fd = (lp - lm) / (2.0 * FD_EPS);
        assert!(
            (out.d_a_1step[i] - fd).abs() < FD_TOL,
            "FQL d_a_1step FD mismatch at i={i}: analytic={}, fd={fd}",
            out.d_a_1step[i]
        );
    }

    // Terminal done=true must zero out next_target_q bootstrap exactly.
    let done_out = fql_step(&FqlStepInput { done: true, ..input }, &cfg).expect("done step");
    assert!((done_out.td_target - reward).abs() < 1e-12);

    // Joint optimization loop through FlowQlearningTrainer (single + batch).
    let mut trainer = FlowQlearningTrainer::new(
        FlowQlearningConfig::default()
            .with_gamma(0.95)
            .with_alpha_distill(2.0),
    )
    .expect("FQL trainer");
    let mut cur_v = v_pred.to_vec();
    let mut cur_q = 0.0f64;
    let mut cur_a = vec![0.0; 4];
    let mut init_bc = 0.0;
    let mut init_critic = 0.0;
    let mut init_actor = 0.0;
    let mut last_bc = 0.0;
    let mut last_critic = 0.0;
    let mut last_actor = 0.0;

    for step in 0..80 {
        let (q1, dq) = eval_q(&cur_a);
        let rep = trainer
            .step_fql(&FqlStepInput {
                v_pred: &cur_v,
                a0_noise: &a0,
                a1_data: &a1,
                q_pred: cur_q,
                reward,
                done: false,
                next_target_q,
                a_1step: &cur_a,
                a_flow_sg: &a_flow_sg,
                q_1step: q1,
                d_q_da: &dq,
            })
            .expect("step_fql");
        if step == 0 {
            init_bc = rep.bc_loss;
            init_critic = rep.critic_loss;
            init_actor = rep.actor_loss;
        }
        last_bc = rep.bc_loss;
        last_critic = rep.critic_loss;
        last_actor = rep.actor_loss;

        for (v, &g) in cur_v.iter_mut().zip(rep.d_v_pred.iter()) {
            *v -= 0.25 * g;
        }
        cur_q -= 0.1 * rep.d_q_pred;
        for (a, &g) in cur_a.iter_mut().zip(rep.d_a_1step.iter()) {
            *a -= 0.1 * g;
        }
    }

    assert!(last_bc < init_bc * 1e-4, "Flow BC loss must converge");
    assert!(last_critic < init_critic * 1e-4, "Bellman critic loss must converge");
    assert!(last_actor < init_actor, "1-step actor loss must improve");

    // Verify batched FQL step as well.
    let (q1, dq) = eval_q(&cur_a);
    let item = FqlStepInput {
        v_pred: &cur_v,
        a0_noise: &a0,
        a1_data: &a1,
        q_pred: cur_q,
        reward,
        done: false,
        next_target_q,
        a_1step: &cur_a,
        a_flow_sg: &a_flow_sg,
        q_1step: q1,
        d_q_da: &dq,
    };
    let batch_rep = trainer.step_fql_batch(&[item, item]).expect("step_fql_batch");
    assert_eq!(batch_rep.step, 81);
    assert_eq!(trainer.total_steps(), 81);
    assert!(trainer.mean_q_value().is_finite());
}

// ============================================================================
// 8. CascadeRlOrchestrator — Stage 1 Offline -> KL Handoff -> Stage 2 Online
// ============================================================================

#[test]
fn cascade_rl_orchestrator_offline_to_online_transition_and_kl_budget_handoff() {
    let history = HistoryCallback::new();
    let cfg = CascadeRlConfig::default()
        .with_dpo(0.25, DpoLossKind::Sigmoid)
        .with_min_offline_steps(5)
        .with_target_margin(0.45)
        .with_transition_policy(CascadeTransitionPolicy::Either)
        .with_kl_budget(1.0, 0.4)
        .with_online_kl_beta(0.05, 0.5);

    let mut orch = CascadeRlOrchestrator::new(cfg)
        .expect("CascadeRlOrchestrator")
        .with_callback(Arc::clone(&history) as Arc<dyn synop_framework::Callback>);
    assert_eq!(orch.stage(), CascadeRlStage::OfflinePreference);

    // Calling Stage 2 before transition must fail cleanly.
    let early_online = orch.step_online_grpo(
        &[1, 1],
        &[1.0, 0.0],
        &[&[-0.5, -0.6], &[-0.7, -0.8]],
        &[&[-0.5, -0.6], &[-0.7, -0.8]],
        None,
        None,
    );
    assert!(matches!(early_online, Err(FrameworkError::InvalidConfig(_))));

    // Stage 1: optimize chosen/rejected log-probs via DPO gradients until target_margin triggers handoff.
    let mut chosen = [-2.0f32, -1.8, -2.2];
    let mut rejected = [-1.9f32, -1.7, -2.0];
    let ref_chosen = [-2.0f32, -1.8, -2.2];
    let ref_rejected = [-1.9f32, -1.7, -2.0];

    let mut transitioned_step = None;
    for _ in 0..10 {
        if orch.stage() == CascadeRlStage::OnlineGrpo {
            break;
        }
        let step_out = orch
            .step_offline_preference(&chosen, &rejected, Some(&ref_chosen), Some(&ref_rejected))
            .expect("offline step");
        for i in 0..chosen.len() {
            chosen[i] -= 1.8 * step_out.dpo.chosen_grads[i];
            rejected[i] -= 1.8 * step_out.dpo.rejected_grads[i];
        }
        if step_out.transitioned_to_online {
            transitioned_step = Some(step_out.offline_step);
            let handoff = step_out.handoff.expect("handoff receipt");
            assert_eq!(handoff.offline_steps_completed, step_out.offline_step);
            assert!(
                (handoff.online_kl_budget_allocated - (1.0 - handoff.offline_kl_spent).max(0.0))
                    .abs()
                    < 1e-12
            );
            break;
        }
    }

    assert!(transitioned_step.is_some(), "Stage 1 must transition to Stage 2");
    assert_eq!(orch.stage(), CascadeRlStage::OnlineGrpo);
    assert!(orch.handoff().is_some());

    // Calling Stage 1 again after transition must fail cleanly.
    let late_offline =
        orch.step_offline_preference(&chosen, &rejected, Some(&ref_chosen), Some(&ref_rejected));
    assert!(matches!(late_offline, Err(FrameworkError::InvalidConfig(_))));

    // Stage 2: Online Group-Relative RL with prompt/tool masking and reference KL budget tracking.
    let group_ids = [10u64, 10, 10, 10];
    let rewards = [2.0f32, 1.0, -0.5, -1.5];
    let mut new_lps = [
        vec![-0.8f32, -0.6, -2.5, -0.7],
        vec![-0.9f32, -0.7, -2.1, -0.8],
        vec![-0.7f32, -0.5, -1.9, -0.6],
        vec![-0.6f32, -0.5, -2.3, -0.5],
    ];
    let old_lps = [
        vec![-0.85f32, -0.62, -1.0, -0.72],
        vec![-0.88f32, -0.68, -1.0, -0.78],
        vec![-0.72f32, -0.52, -1.0, -0.62],
        vec![-0.62f32, -0.52, -1.0, -0.52],
    ];
    let ref_lps = [
        vec![-0.82f32, -0.60, -1.5, -0.70],
        vec![-0.85f32, -0.65, -1.5, -0.75],
        vec![-0.70f32, -0.50, -1.5, -0.60],
        vec![-0.60f32, -0.50, -1.5, -0.50],
    ];
    // Token index 2 is masked (e.g., environment/tool token) -> must receive exact 0.0 gradient!
    let masks = [
        vec![1u8, 1, 0, 1],
        vec![1u8, 1, 0, 1],
        vec![1u8, 1, 0, 1],
        vec![1u8, 1, 0, 1],
    ];

    let old_refs: Vec<&[f32]> = old_lps.iter().map(Vec::as_slice).collect();
    let ref_refs: Vec<&[f32]> = ref_lps.iter().map(Vec::as_slice).collect();
    let mask_refs: Vec<&[u8]> = masks.iter().map(Vec::as_slice).collect();

    for _ in 0..4 {
        let new_refs: Vec<&[f32]> = new_lps.iter().map(Vec::as_slice).collect();
        let on_out = orch
            .step_online_grpo(
                &group_ids,
                &rewards,
                &new_refs,
                &old_refs,
                Some(&ref_refs),
                Some(&mask_refs),
            )
            .expect("online grpo step");

        for ro in &on_out.rollout_outputs {
            assert_eq!(ro.log_prob_grads[2], 0.0, "masked token must have 0.0 grad");
        }
        // Apply gradient step on active tokens.
        for (seq, ro) in new_lps.iter_mut().zip(on_out.rollout_outputs.iter()) {
            for (lp, &g) in seq.iter_mut().zip(ro.log_prob_grads.iter()) {
                *lp -= 0.05 * g;
            }
        }
    }

    let tel = orch.telemetry();
    assert_eq!(tel.stage, CascadeRlStage::OnlineGrpo);
    assert_eq!(tel.online_steps, 4);
    assert_eq!(tel.total_steps, tel.offline_steps + tel.online_steps);
    assert_eq!(history.step_history().len(), tel.total_steps);
    assert!(tel.mean_offline_accuracy >= 0.5);
    assert!(tel.mean_online_kl >= 0.0);
    assert!(tel.remaining_total_kl_budget <= 1.0);

    // Also test min_offline_steps-only trigger without target_margin.
    let mut step_only = CascadeRlOrchestrator::new(
        CascadeRlConfig::default().with_min_offline_steps(2),
    )
    .expect("step_only");
    let s1 = step_only
        .step_offline_preference(&[-1.0], &[-1.0], None, None)
        .expect("s1");
    assert!(!s1.transitioned_to_online);
    let s2 = step_only
        .step_offline_preference(&[-1.0], &[-1.0], None, None)
        .expect("s2");
    assert!(s2.transitioned_to_online);
    assert_eq!(step_only.stage(), CascadeRlStage::OnlineGrpo);
}

// ============================================================================
// 9. NaN / Inf / Invalid-Domain Rejection Tests Across Every New Trainer
// ============================================================================

#[test]
fn all_new_trainers_reject_nan_inf_empty_shape_and_invalid_domains() {
    // 1. MeanFlowTrainer
    assert!(MeanFlowTrainer::new(MeanFlowConfig::default().with_adaptive_p(-0.1)).is_err());
    assert!(MeanFlowTrainer::new(MeanFlowConfig::default().with_adaptive_c(0.0)).is_err());
    assert!(MeanFlowTrainer::new(MeanFlowConfig::default().with_jvp_clip_norm(f64::NAN)).is_err());
    let mut mf = MeanFlowTrainer::new(MeanFlowConfig::default()).expect("mf");
    assert!(mf.step_mean_flow(&[], &[], &[], 0.0, 1.0).is_err());
    assert!(mf.step_mean_flow(&[f64::NAN], &[0.0], &[0.0], 0.0, 1.0).is_err());
    assert!(mf.step_mean_flow(&[0.0], &[f64::INFINITY], &[0.0], 0.0, 1.0).is_err());
    assert!(mf.step_mean_flow(&[0.0], &[0.0], &[0.0], 0.8, 0.2).is_err()); // r > t
    assert!(mf.step_mean_flow(&[0.0], &[0.0], &[0.0], -0.1, 0.5).is_err()); // r < 0
    assert!(mf.step_mean_flow(&[0.0], &[0.0], &[0.0], 0.5, 1.1).is_err()); // t > 1
    assert!(mf.step_mean_flow(&[0.0, 1.0], &[0.0], &[0.0, 1.0], 0.1, 0.5).is_err()); // shape

    // 2. ShortcutScfmTrainer
    assert!(ShortcutScfmTrainer::new(ShortcutScfmConfig::default().with_sc_weight(-1.0)).is_err());
    assert!(ShortcutScfmTrainer::new(ShortcutScfmConfig::default().with_fm_weight(f64::NAN)).is_err());
    assert!(shortcut_step_sizes(0).is_err());
    let mut sc = ShortcutScfmTrainer::new(ShortcutScfmConfig::default()).expect("sc");
    assert!(sc.step_shortcut(&[], &[], &[], 0.0, 0.25, None, None).is_err());
    assert!(sc.step_shortcut(&[f64::NAN], &[0.0], &[0.0], 0.0, 0.25, None, None).is_err());
    assert!(sc.step_shortcut(&[0.0], &[0.0], &[0.0], 0.0, 0.0, None, None).is_err()); // d == 0
    assert!(sc.step_shortcut(&[0.0], &[0.0], &[0.0], 0.6, 0.3, None, None).is_err()); // t + 2d > 1
    assert!(sc.step_shortcut(&[0.0], &[0.0], &[0.0], 1.0, 0.1, None, None).is_err()); // t >= 1

    // 3. OfflineStreamingConsistencyTrainer
    assert!(OfflineStreamingConsistencyTrainer::new(
        AsrConsistencyConfig::default().with_temperature(0.0)
    )
    .is_err());
    assert!(OfflineStreamingConsistencyTrainer::new(
        AsrConsistencyConfig::default()
            .with_divergence(OpdDivergenceKind::GeneralizedJsd { beta: 1.0 })
    )
    .is_err());
    assert!(OfflineStreamingConsistencyTrainer::new(
        AsrConsistencyConfig::default().with_divergence(OpdDivergenceKind::SkewKl { alpha: -0.1 })
    )
    .is_err());
    let mut asr =
        OfflineStreamingConsistencyTrainer::new(AsrConsistencyConfig::default()).expect("asr");
    assert!(asr.step_sequence(&[], &[], None, None).is_err());
    assert!(asr.step_frame(&[f64::NAN, 0.0], &[0.0, 1.0], None).is_err());
    assert!(asr.step_frame(&[0.0, f64::INFINITY], &[0.0, 1.0], None).is_err());
    assert!(asr.step_frame(&[0.0, 1.0], &[0.0, 1.0], Some(2)).is_err()); // target OOB

    // 4. CausVidWorldDistillTrainer
    assert!(CausVidWorldDistillTrainer::new(
        CausVidConfig::default().with_action_guidance_weight(-0.5)
    )
    .is_err());
    assert!(CausVidWorldDistillTrainer::new(
        CausVidConfig::default().with_frame_weight_decay(0.0)
    )
    .is_err());
    let mut cv = CausVidWorldDistillTrainer::new(CausVidConfig::default()).expect("cv");
    let frame_ok = [0.1, 0.2];
    let frame_nan = [f64::NAN, 0.2];
    assert!(cv.step_world_distill(&[], &[], None, None, None).is_err());
    assert!(cv
        .step_world_distill(&[&frame_nan], &[&frame_ok], None, None, None)
        .is_err());
    assert!(cv
        .step_world_distill(&[&frame_ok], &[&frame_ok], None, None, Some(&[-1.0]))
        .is_err());
    assert!(cv
        .step_world_distill(&[&frame_ok], &[&frame_ok], None, None, Some(&[0.0]))
        .is_err());

    // 5. GrpoGuardConfig & grpo_guard_regulated_ratio
    assert!(GrpoGuardConfig::default().with_target_std(0.0).validate().is_err());
    assert!(GrpoGuardConfig::default().with_clip_bounds(1.0, 0.2).validate().is_err());
    assert!(GrpoGuardConfig::default().with_clip_bounds(0.2, 0.0).validate().is_err());
    assert!(grpo_guard_regulated_ratio(&[], &GrpoGuardConfig::default()).is_err());
    assert!(grpo_guard_regulated_ratio(&[0.1, f64::NAN], &GrpoGuardConfig::default()).is_err());
    assert!(
        grpo_guard_regulated_ratio(&[0.1, f64::NEG_INFINITY], &GrpoGuardConfig::default())
            .is_err()
    );

    // 6. ReinFlowTrainer
    assert!(ReinFlowTrainer::new(ReinFlowConfig::default().with_clip_range(1.0, 0.2)).is_err());
    assert!(ReinFlowTrainer::new(ReinFlowConfig::default().with_entropy_coef(-0.01)).is_err());
    assert!(ReinFlowTrainer::new(ReinFlowConfig::default().with_log_sigma_bounds(1.0, 0.5)).is_err());
    let mut rf = ReinFlowTrainer::new(ReinFlowConfig::default()).expect("rf");
    let m0 = [0.0, 0.0];
    let ls_ok = [-0.5, -0.5];
    let ls_oob = [-25.0, -0.5];
    let a_nan = [f64::NAN, 0.0];
    assert!(rf.step_trajectory(&[], &[], &[], 0.0, 1.0, None).is_err());
    assert!(rf.step_trajectory(&[&m0], &[&ls_oob], &[&m0], 0.0, 1.0, None).is_err());
    assert!(rf.step_trajectory(&[&m0], &[&ls_ok], &[&a_nan], 0.0, 1.0, None).is_err());
    assert!(rf.step_trajectory(&[&m0], &[&ls_ok], &[&m0], f64::INFINITY, 1.0, None).is_err());
    assert!(rf.step_group(&[]).is_err());

    // 7. FlowQlearningTrainer
    assert!(FlowQlearningTrainer::new(FlowQlearningConfig::default().with_gamma(1.1)).is_err());
    assert!(FlowQlearningTrainer::new(FlowQlearningConfig::default().with_alpha_distill(-1.0)).is_err());
    assert!(flow_bc_interpolant(&[0.0], &[1.0], 1.5).is_err());
    let mut fql = FlowQlearningTrainer::new(FlowQlearningConfig::default()).expect("fql");
    let ok = [0.1, 0.2];
    let bad = [f64::INFINITY, 0.2];
    assert!(fql
        .step_fql(&FqlStepInput {
            v_pred: &bad,
            a0_noise: &ok,
            a1_data: &ok,
            q_pred: 0.0,
            reward: 0.0,
            done: false,
            next_target_q: 0.0,
            a_1step: &ok,
            a_flow_sg: &ok,
            q_1step: 0.0,
            d_q_da: &ok,
        })
        .is_err());
    assert!(fql
        .step_fql(&FqlStepInput {
            v_pred: &ok,
            a0_noise: &ok,
            a1_data: &ok,
            q_pred: f64::NAN,
            reward: 0.0,
            done: false,
            next_target_q: 0.0,
            a_1step: &ok,
            a_flow_sg: &ok,
            q_1step: 0.0,
            d_q_da: &ok,
        })
        .is_err());
    assert!(fql.step_fql_batch(&[]).is_err());

    // 8. CascadeRlOrchestrator
    assert!(CascadeRlOrchestrator::new(CascadeRlConfig::default().with_min_offline_steps(0)).is_err());
    assert!(CascadeRlOrchestrator::new(CascadeRlConfig::default().with_target_margin(0.0)).is_err());
    assert!(CascadeRlOrchestrator::new(CascadeRlConfig::default().with_kl_budget(0.0, 0.5)).is_err());
    assert!(CascadeRlOrchestrator::new(CascadeRlConfig::default().with_kl_budget(1.0, 1.0)).is_err());
    assert!(CascadeRlOrchestrator::new(CascadeRlConfig::default().with_online_kl_beta(0.5, 0.1)).is_err());
    let mut crl = CascadeRlOrchestrator::new(CascadeRlConfig::default()).expect("crl");
    assert!(crl.step_offline_preference(&[], &[], None, None).is_err());
    assert!(crl.step_offline_preference(&[f32::NAN], &[-1.0], None, None).is_err());
    let _ = crl.force_transition_to_online().expect("force");
    assert!(crl.step_online_grpo(&[], &[], &[], &[], None, None).is_err());
    assert!(crl
        .step_online_grpo(&[1], &[f32::INFINITY], &[&[-0.5]], &[&[-0.5]], None, None)
        .is_err());
}
