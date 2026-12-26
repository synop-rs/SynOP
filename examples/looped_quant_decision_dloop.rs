//! SynOP End-to-End Rust Example:
//! Typestate Safety, FP8 Quantization, Householder Gated DeltaProduct (GDP),
//! AdaLN-RMSNorm, Adaptive-Delta Looping, NAVER DLoop Speculative Drafting,
//! Looped Serving (LastLoop KV, L2 Residency, Continuous Depth Batching, Loop Folding),
//! Calibrated Decisions + Escalation, RLCD, and Elastic Depth Distillation.
//!
//! Zero external crates — pure `synop` workspace facade only.
//!
//! Run:
//!   CUDA_VISIBLE_DEVICES= cargo run --example looped_quant_decision_dloop

use synop::compute::{
    adaln_rmsnorm, adaptive_delta_state_update, apply_additive_mask, fp8_scaled_linear,
    gated_deltaproduct_recurrence, quantize_weight_to_fp8_e4m3, softmax_mask_safe, ComputeContext,
    DenseTensor, Finite, MaskSafe, TypedTensor,
};
use synop::distill::{
    DepthDistillationConfig, DepthDistillationMode, DepthDistillationTrainer, OpdDivergenceKind,
};
use synop::nn::{
    dloop_stage_confidence, DLoopConfidenceMetric, DLoopConfig, DLoopSpeculativeDrafter,
    DraftContext, MtpModuleChain, NoopParamOverlay, StaticVerificationScheduler,
};
use synop::rl::{
    calibrated_decision_loss, rlcd_reward_from_outcome, CalibratedDecisionObjective,
    DecisionTarget, ProperScoringRule,
};
use synop::serve::{
    ContinuousDepthBatcher, DecisionPrimitive, DecisionRuntime, EscalationPolicy,
    GpuL2HardwareProfile, LoopFoldPlanner, LoopedL2ResidencyPlanner, LoopedWorkingSetSpec,
    PendingDepthToken, RecurrentKvCacheMode, TemperatureScaler,
};

fn fill_wave(len: usize, seed: f32, bias: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i + 1) as f32) * 0.37 + seed).sin() * scale + bias)
        .collect()
}

fn main() {
    let ctx = ComputeContext::cpu(2).expect("create CPU compute context");
    println!(
        "=== SynOP Rust End-to-End Quickstart (version={}, backends={:?}) ===",
        synop::version(),
        synop::target_backends()
    );

    // ------------------------------------------------------------------------
    // 1. Zero-Cost Numeric Typestate: TypedTensor<Finite> + MaskSafe Softmax
    // ------------------------------------------------------------------------
    let scores = TypedTensor::<Finite>::from_f32_slice(
        &ctx,
        &[3, 3],
        &[0.5, 1.2, -0.3, 0.1, 0.8, 0.4, -0.2, 0.3, 1.5],
    )
    .expect("Finite attention scores");
    let causal_mask =
        TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, 3).expect("MaskSafe causal mask");
    let masked: TypedTensor<MaskSafe> =
        apply_additive_mask(&ctx, &scores, &causal_mask).expect("apply causal mask");
    let probs: TypedTensor<Finite> =
        softmax_mask_safe(&ctx, &masked).expect("purifying MaskSafe -> Finite softmax");
    let p_vals = probs.as_dense().to_f32_vec(&ctx).expect("probs to host");
    assert!(p_vals.iter().all(|v| v.is_finite()));
    assert!((p_vals[0] - 1.0).abs() < 1e-5 && p_vals[1] == 0.0 && p_vals[2] == 0.0);
    println!(
        "1. TypedTensor<Finite>+MaskSafe causal softmax [3x3]: row0=[{:.3}, {:.3}, {:.3}], row1=[{:.3}, {:.3}, {:.3}]",
        p_vals[0], p_vals[1], p_vals[2], p_vals[3], p_vals[4], p_vals[5]
    );

    // ------------------------------------------------------------------------
    // 2. Layer 1 FP8 E4M3 Quantization + fp8_scaled_linear
    // ------------------------------------------------------------------------
    let w_data: Vec<f32> = (0..(2 * 32)).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
    let x_data: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let w = DenseTensor::from_f32_slice(&ctx, &[2, 32], &w_data).expect("fp32 weight");
    let x = DenseTensor::from_f32_slice(&ctx, &[1, 32], &x_data).expect("fp32 input");
    let (w_fp8, w_scale) = quantize_weight_to_fp8_e4m3(&ctx, &w, true).expect("quantize FP8 E4M3");
    let y_fp8 =
        fp8_scaled_linear(&ctx, &x, &w_fp8, &w_scale, false, None).expect("fp8_scaled_linear");
    let y_vals = y_fp8.to_f32_vec(&ctx).expect("y_fp8 to host");
    assert!(y_vals.iter().all(|v| v.is_finite()));
    println!(
        "2. FP8 E4M3 ScaledLinear [1x32 -> 1x2]: [{:.5}, {:.5}]",
        y_vals[0], y_vals[1]
    );

    // ------------------------------------------------------------------------
    // 3. Householder Gated DeltaProduct (n_h=3) + AdaLN-RMSNorm + Adaptive-Delta
    // ------------------------------------------------------------------------
    let (batch, seq_len, n_h, h_k, h_v, d_k, d_v) = (1usize, 3, 3, 2, 4, 4, 2);
    let q = DenseTensor::from_f32_slice(
        &ctx,
        &[batch as i64, seq_len as i64, h_k as i64, d_k as i64],
        &fill_wave(batch * seq_len * h_k * d_k, 1.1, 0.0, 0.5),
    )
    .expect("gdp q");
    let k = DenseTensor::from_f32_slice(
        &ctx,
        &[batch as i64, seq_len as i64, n_h as i64, h_k as i64, d_k as i64],
        &fill_wave(batch * seq_len * n_h * h_k * d_k, 2.3, 0.0, 0.5),
    )
    .expect("gdp k");
    let v = DenseTensor::from_f32_slice(
        &ctx,
        &[batch as i64, seq_len as i64, n_h as i64, h_v as i64, d_v as i64],
        &fill_wave(batch * seq_len * n_h * h_v * d_v, 3.7, 0.0, 0.5),
    )
    .expect("gdp v");
    let a = DenseTensor::from_f32_slice(
        &ctx,
        &[batch as i64, seq_len as i64, h_v as i64],
        &fill_wave(batch * seq_len * h_v, 4.9, -2.5, 0.25),
    )
    .expect("gdp a");
    let b = DenseTensor::from_f32_slice(
        &ctx,
        &[batch as i64, seq_len as i64, n_h as i64, h_v as i64],
        &fill_wave(batch * seq_len * n_h * h_v, 5.5, 1.0, 0.4),
    )
    .expect("gdp b");
    let a_log = DenseTensor::from_f32_slice(&ctx, &[h_v as i64], &[-2.0, -1.5, -2.2, -1.8])
        .expect("gdp a_log");
    let dt_bias = DenseTensor::from_f32_slice(&ctx, &[h_v as i64], &[-0.8, -1.0, -0.5, -1.2])
        .expect("gdp dt_bias");
    let mut gdp_state =
        DenseTensor::zeros_f32(&ctx, &[batch as i64, h_v as i64, d_k as i64, d_v as i64])
            .expect("gdp state");
    let gdp_out = gated_deltaproduct_recurrence(
        &ctx,
        &q,
        &k,
        &v,
        &a,
        &b,
        &a_log,
        &dt_bias,
        true,
        &mut gdp_state,
    )
    .expect("gated_deltaproduct_recurrence");
    let gdp_vals = gdp_out.to_f32_vec(&ctx).expect("gdp_out to host");

    let h_in = DenseTensor::from_f32_slice(&ctx, &[2, 4], &[0.8, -0.4, 1.2, 0.3, -0.6, 0.9, 0.2, -1.1])
        .expect("adaln x");
    let norm_w = DenseTensor::from_f32_slice(&ctx, &[4], &[1.0, 1.0, 1.0, 1.0]).expect("adaln w");
    let scale = DenseTensor::from_f32_slice(&ctx, &[4], &[0.15, -0.10, 0.20, 0.05]).expect("scale");
    let shift = DenseTensor::from_f32_slice(&ctx, &[4], &[0.02, -0.03, 0.01, 0.04]).expect("shift");
    let normed = adaln_rmsnorm(&ctx, &h_in, &norm_w, &scale, &shift, 1e-6).expect("adaln_rmsnorm");
    let gate_logits = DenseTensor::from_f32_slice(&ctx, &[2, 1], &[0.6, -0.4]).expect("gate_logits");
    let base_alpha = DenseTensor::from_f32_slice(&ctx, &[4], &[0.2, 0.4, -0.1, 0.3]).expect("alpha");
    let loop_state =
        adaptive_delta_state_update(&ctx, &h_in, &normed, &gate_logits, &base_alpha)
            .expect("adaptive_delta_state_update");
    let loop_vals = loop_state.to_f32_vec(&ctx).expect("loop_state to host");
    assert!(gdp_vals.iter().all(|v| v.is_finite()) && loop_vals.iter().all(|v| v.is_finite()));
    println!(
        "3. GDP(n_h=3, neg_eigval=true) out[0..2]=[{:.4}, {:.4}] | AdaLN+AdaptiveDelta state[0..4]=[{:.4}, {:.4}, {:.4}, {:.4}]",
        gdp_vals[0], gdp_vals[1], loop_vals[0], loop_vals[1], loop_vals[2], loop_vals[3]
    );

    // ------------------------------------------------------------------------
    // 4. NAVER DLoop: Stage Confidence + DLoopSpeculativeDrafter
    // ------------------------------------------------------------------------
    let stage_probs = [0.92f32, 0.85, 0.78];
    let conf_sum =
        dloop_stage_confidence(&stage_probs, DLoopConfidenceMetric::SumLogProb).expect("sum");
    let conf_mean =
        dloop_stage_confidence(&stage_probs, DLoopConfidenceMetric::MeanLogProb).expect("mean");
    let conf_prod =
        dloop_stage_confidence(&stage_probs, DLoopConfidenceMetric::ProductProb).expect("prod");

    let (b_sz, d_model, vocab) = (1usize, 16, 32);
    let inner_drafter = MtpModuleChain::new(&ctx, vocab, d_model, 3, 0.3, 101).expect("MTP chain");
    let dloop_cfg = DLoopConfig {
        max_draft_loops: 3,
        max_total_draft_tokens: 16,
        confidence_threshold: -100.0,
        metric: DLoopConfidenceMetric::SumLogProb,
        loop_aware_stage_weights: vec![1.0, 1.0, 1.0],
    };
    let dloop = DLoopSpeculativeDrafter::new(inner_drafter, dloop_cfg).expect("DLoop drafter");
    let draft_ctx = DraftContext {
        last_hidden: DenseTensor::from_f32_slice(
            &ctx,
            &[b_sz as i64, d_model as i64],
            &fill_wave(b_sz * d_model, 0.7, 0.0, 0.4),
        )
        .expect("last_hidden"),
        anchor_tokens: vec![5u32],
        target_layer_contexts: Vec::new(),
    };
    let sched = StaticVerificationScheduler { draft_len: 3 };
    let looped = dloop
        .propose_looped_draft(&ctx, &draft_ctx, &sched, "dloop", &NoopParamOverlay)
        .expect("propose_looped_draft");
    println!(
        "4. NAVER DLoop confidence: sum_lp={:.4}, mean_lp={:.4}, prod={:.4} | drafter stages={}, tokens={}, saved_verifies={}",
        conf_sum,
        conf_mean,
        conf_prod,
        looped.stages_executed,
        looped.proposal.draft_tokens[0].len(),
        looped.saved_target_verifies
    );

    // ------------------------------------------------------------------------
    // 5. Looped Serving: LastLoop KV, L2 Residency, CDB, and Loop Folding
    // ------------------------------------------------------------------------
    let slots_per = RecurrentKvCacheMode::PerLoop.effective_loop_slots(4);
    let slots_last = RecurrentKvCacheMode::LastLoop.effective_loop_slots(4);
    assert_eq!((slots_per, slots_last), (4, 1));

    let hw = GpuL2HardwareProfile::rtx_a6000_ada();
    let ws = LoopedWorkingSetSpec {
        core_layers: 2,
        dense_params_per_core_layer: 20_000_000,
        active_experts_per_loop: 0,
        params_per_expert: 0,
        bits_per_weight: 8.0,
        supports_micro_loop: true,
        max_loops: 4,
    };
    let l2_plan = LoopedL2ResidencyPlanner::plan(&hw, &ws).expect("L2 residency plan");

    let mut cdb = ContinuousDepthBatcher::new(2, 0.85, 0.90).expect("CDB");
    cdb.submit_token(PendingDepthToken {
        seq_id: 1,
        token_pos: 0,
        min_loops: 1,
        target_loops: 3,
        engram_confidence: None,
    })
    .expect("submit seq 1");
    cdb.submit_token(PendingDepthToken {
        seq_id: 2,
        token_pos: 0,
        min_loops: 1,
        target_loops: 3,
        engram_confidence: None,
    })
    .expect("submit seq 2");
    cdb.submit_token(PendingDepthToken {
        seq_id: 3,
        token_pos: 0,
        min_loops: 1,
        target_loops: 2,
        engram_confidence: None,
    })
    .expect("queue seq 3");
    let cdb_step1 = cdb.step_cdb_wave(&[0.92, 0.20]).expect("CDB step 1");

    let fold_sched = LoopFoldPlanner::plan(6, 4, None).expect("LoopFoldPlanner");
    println!(
        "5. Looped Serving: KV slots PerLoop={} -> LastLoop={} | L2 plan={:?} (fit={:.2}) | CDB completed={}, refilled={}, util={:.2} | LoopFold stages {}->{} ({:.2}x)",
        slots_per,
        slots_last,
        l2_plan.strategy,
        l2_plan.l2_fit_ratio,
        cdb_step1.newly_completed.len(),
        cdb_step1.refilled_slot_ids.len(),
        cdb_step1.step_slot_utilization,
        fold_sched.naive_sequential_stages,
        fold_sched.folded_stages,
        fold_sched.stage_reduction_factor
    );

    // ------------------------------------------------------------------------
    // 6. Calibrated Decision Runtime & System-2 Escalation Gate
    // ------------------------------------------------------------------------
    let primitive = DecisionPrimitive::Choice {
        labels: vec!["deny".into(), "approve".into(), "review".into()],
        candidate_tokens: vec![vec![10], vec![11], vec![12]],
    };
    let policy = EscalationPolicy {
        min_confidence: 0.75,
        min_margin: 0.25,
        max_normalized_entropy: 0.60,
        max_ordinal_std: None,
    };
    let runtime = DecisionRuntime::new(TemperatureScaler::default(), policy).expect("runtime");
    let fast_rep = runtime
        .evaluate_log_scores(&primitive, &[0.3, 2.4, -0.5])
        .expect("fast decision");
    let esc_rep = runtime
        .evaluate_log_scores(&primitive, &[0.5, 0.45, 0.35])
        .expect("escalated decision");
    let snap = runtime.telemetry().snapshot();
    println!(
        "6. Calibrated DecisionRuntime: fast(conf={:.4}, fast_accept={}) | ambiguous(conf={:.4}, fast_accept={}) | telemetry total={}, fast_rate={:.2}",
        fast_rep.output.confidence(),
        fast_rep.escalation.is_fast_accept(),
        esc_rep.output.confidence(),
        esc_rep.escalation.is_fast_accept(),
        snap.total_decisions,
        snap.fast_accept_rate
    );

    // ------------------------------------------------------------------------
    // 7. RLCD Proper Scoring Loss + Elastic Depth Distillation (Ladder k <- k+1)
    // ------------------------------------------------------------------------
    let rlcd_obj = CalibratedDecisionObjective::new(ProperScoringRule::CalibratedHybrid {
        log_weight: 0.5,
        brier_weight: 0.5,
        spherical_weight: 0.0,
        margin_weight: 0.25,
        margin: 1.0,
    })
    .with_kl_coef(0.1)
    .with_temperature(1.0);
    let rlcd_out = calibrated_decision_loss(
        &[0.6, 1.4, -0.3],
        Some(&[0.2, 0.5, 0.1]),
        DecisionTarget::Hard(1),
        &rlcd_obj,
    )
    .expect("calibrated_decision_loss");
    let rlcd_rew = rlcd_reward_from_outcome(&rlcd_out.probs, 1, ProperScoringRule::BrierScore);

    let distill_cfg = DepthDistillationConfig::default()
        .with_max_loops(4)
        .with_temperature(1.25)
        .with_mode(DepthDistillationMode::Ladder)
        .with_divergence(OpdDivergenceKind::ForwardKl)
        .with_kl_weight(1.0)
        .with_ce_weight(0.25)
        .with_anchor_kl_weight(0.05);
    let mut trainer = DepthDistillationTrainer::new(distill_cfg).expect("DepthDistillationTrainer");
    let z_l1 = [0.6, 1.1, -0.2, 0.1];
    let z_l2 = [0.4, 1.5, -0.3, 0.0];
    let z_l3 = [0.2, 1.9, -0.4, -0.1];
    let z_l4 = [0.1, 2.2, -0.5, -0.2];
    let anchor = [0.2, 2.0, -0.4, -0.1];
    let report = trainer
        .step_multi_depth(&[&z_l1, &z_l2, &z_l3, &z_l4], Some(&anchor), Some(1))
        .expect("step_multi_depth");
    println!(
        "7. RLCD loss={:.5} (kl={:.5}, brier_reward={:.4}) | DepthDistillation(Ladder {:?}): total_loss={:.5}, mean_self_spec_accept={:.4}, top1_match_rate={:.2}",
        rlcd_out.total_loss,
        rlcd_out.kl_anchor,
        rlcd_rew,
        trainer.schedule(),
        report.total_loss,
        report.mean_self_spec_accept_prob,
        report.top1_match_rate
    );
}
