//! Phase 2 Universal Composable Blocks E2E Verification Suite:
//! Verifies all Layer 3 `synop-nn` Phase 2 modules with real math, zero stubs/mocks, and zero HAL leaks:
//! 1. `UniversalAttention`: GQA + 1D RoPE + QK-RMSNorm + Gemma softcap + Sliding Window,
//!    DeepSeek MLA (asymmetric qk/v dim) + ALiBi, Cross-Attention + padding mask, 3D M-RoPE.
//! 2. `NoiseFlowScheduler` (L0 `Philox4x32` Gaussian, exact Rectified Flow & DDIM recovery,
//!    sinusoidal timestep embedding) + `ConditionedDiTBlock` (AdaLN-Zero exact identity -> active
//!    modulation + cross-attention).
//! 3. `ActionConditionedDynamics` (World Model rollout + reward head + action sensitivity) +
//!    `ContinuousActionHead` (DirectRegression + Pi0 FlowVelocity `denoise_action_chunk` +
//!    `ActionSafetyConfig` bounds/slew-rate/NaN guard + `ParamOverlay` propagation).

use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeResult, DenseTensor};
use synop_hal::CudaDevice;
use synop_nn::{
    ActionConditionedDynamics, ActionConditionedDynamicsConfig, ActionHeadMode,
    ActionSafetyConfig, AttentionMaskMode, ConditionedDiTBlock, ConditionedDiTConfig,
    ContinuousActionHead, NoiseFlowScheduler, NoiseScheduleKind, ParamOverlay, PortModule,
    PositionEncodingKind, SplitMix64, TensorPacket, UniversalAttention, UniversalAttentionConfig,
};

fn pick_ctx() -> (Arc<ComputeContext>, &'static str) {
    let idx: u32 = std::env::var("SYNOP_SAFE_GPU_ID")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if let Ok(dev) = CudaDevice::open_device(idx) {
        if let Ok(ctx) = ComputeContext::cuda(dev, 1024 * 1024) {
            return (ctx, "GPU");
        }
    }
    (ComputeContext::cpu(2).unwrap(), "CPU-fallback")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Simple deterministic `ParamOverlay` scaling a matching parameter path by `scale` to prove
/// every Phase 2 block propagates overlays through `PortModule::forward_ports_with_overlay`.
struct ScaleOverlay {
    needle: &'static str,
    scale: f32,
}

impl ParamOverlay for ScaleOverlay {
    fn resolve(
        &self,
        ctx: &ComputeContext,
        path: &str,
        base: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        if !path.contains(self.needle) {
            return Ok(base.clone());
        }
        let s = DenseTensor::from_f32_slice(ctx, &[1], &[self.scale])?;
        synop_compute::binary_broadcast(
            ctx,
            base,
            &s,
            synop_compute::BinaryBroadcastOp::Mul,
        )
    }
}

#[test]
fn test_phase2_universal_attention_gqa_swa_mla_alibi_cross_mrope() {
    let (ctx, backend) = pick_ctx();
    let mut rng = SplitMix64::new(2026_0201);

    // 1. Causal GQA + 1D RoPE + QK-RMSNorm + Gemma Softcap vs SlidingWindow(window=2)
    let mut cfg_causal = UniversalAttentionConfig::causal_gqa(16, 4, 2, 10_000.0);
    cfg_causal.qk_norm = true;
    cfg_causal.logit_softcap = Some(30.0);
    let attn_causal = UniversalAttention::new_gqa(&ctx, &cfg_causal, &mut rng).unwrap();

    let mut cfg_swa = cfg_causal;
    cfg_swa.mask_mode = AttentionMaskMode::SlidingWindow { window_size: 2 };
    // Clone exact weights into SWA instance via rng reset? Better: build fresh and verify window isolation directly.
    let attn_swa = UniversalAttention::new_gqa(&ctx, &cfg_swa, &mut SplitMix64::new(2026_0201)).unwrap();

    let x_data = rng.normal_vec(2 * 5 * 16, 0.5);
    let x = DenseTensor::from_f32_slice(&ctx, &[2, 5, 16], &x_data).unwrap();
    let pkt = TensorPacket::single(TensorPacket::PORT_HIDDEN, x.clone());

    let y_causal = attn_causal.forward_ports(&ctx, &pkt).unwrap();
    let y_swa = attn_swa.forward_ports(&ctx, &pkt).unwrap();
    let vc = y_causal.require(TensorPacket::PORT_OUTPUT).unwrap().to_f32_vec(&ctx).unwrap();
    let vs = y_swa.require(TensorPacket::PORT_OUTPUT).unwrap().to_f32_vec(&ctx).unwrap();
    assert_eq!(vc.len(), 2 * 5 * 16);
    // Position 0 and 1 have identical receptive field in Causal vs SWA(window=2)!
    let diff_pos01 = max_abs_diff(&vc[0..32], &vs[0..32]);
    assert!(diff_pos01 < 1e-5, "SWA pos 0..1 should match Causal exactly, diff={diff_pos01:e}");
    // Position 4 sees [0..4] in Causal vs only [3..4] in SWA(2), so they must differ!
    let diff_pos4 = max_abs_diff(&vc[64..80], &vs[64..80]);
    assert!(diff_pos4 > 1e-4, "SWA pos 4 must ignore out-of-window tokens, diff={diff_pos4:e}");

    // 1b. QK-RMSNorm scale-invariance check + ParamOverlay propagation check on o_proj & q_norm
    let ov_q_scale = ScaleOverlay { needle: "q_proj", scale: 2.5 };
    let y_q_scaled = attn_causal
        .forward_ports_with_overlay(&ctx, &pkt, "layer0.self_attn", &ov_q_scale)
        .unwrap();
    let vqs = y_q_scaled.require(TensorPacket::PORT_OUTPUT).unwrap().to_f32_vec(&ctx).unwrap();
    assert!(
        max_abs_diff(&vc, &vqs) < 1e-4,
        "QK-RMSNorm should be invariant to positive uniform scaling of q_proj"
    );
    let ov_o = ScaleOverlay { needle: "o_proj", scale: 2.5 };
    let y_ov = attn_causal
        .forward_ports_with_overlay(&ctx, &pkt, "layer0.self_attn", &ov_o)
        .unwrap();
    let vo = y_ov.require(TensorPacket::PORT_OUTPUT).unwrap().to_f32_vec(&ctx).unwrap();
    assert!(max_abs_diff(&vc, &vo) > 1e-3, "ParamOverlay must affect UniversalAttention o_proj");

    // 2. DeepSeek-V2/V3/R1 Multi-Head Latent Attention (MLA) with asymmetric qk_head_dim=8 != v_head_dim=6 + ALiBi
    let attn_mla = UniversalAttention::new_mla(
        &ctx,
        16, // d_model
        3,  // non-pow2 n_heads to test ALiBi interpolation slopes too!
        8,  // q_lora_rank
        6,  // kv_lora_rank
        8,  // qk_head_dim
        6,  // v_head_dim (asymmetric!)
        AttentionMaskMode::Causal,
        PositionEncodingKind::Alibi,
        &mut rng,
    )
    .unwrap();
    let y_mla = attn_mla.forward_ports(&ctx, &pkt).unwrap();
    let mla_out = y_mla.require(TensorPacket::PORT_OUTPUT).unwrap();
    assert_eq!(&mla_out.dims()[..mla_out.rank()], &[2, 5, 16]);
    assert!(mla_out.to_f32_vec(&ctx).unwrap().iter().all(|v| v.is_finite()));

    // 3. Cross-Attention with additive padding mask: mutating a masked-out encoder token must NOT change output!
    let cfg_cross = UniversalAttentionConfig::cross_attention(16, 12, 4, 2);
    let attn_cross = UniversalAttention::new_gqa(&ctx, &cfg_cross, &mut rng).unwrap();
    let enc_a_data = rng.normal_vec(2 * 4 * 12, 0.5);
    let mut enc_b_data = enc_a_data.clone();
    // Perturb encoder token index 3 dramatically (masked out by padding mask!)
    for bi in 0..2 {
        for di in 0..12 {
            enc_b_data[(bi * 4 + 3) * 12 + di] += 100.0;
        }
    }
    let enc_a = DenseTensor::from_f32_slice(&ctx, &[2, 4, 12], &enc_a_data).unwrap();
    let enc_b = DenseTensor::from_f32_slice(&ctx, &[2, 4, 12], &enc_b_data).unwrap();
    // Mask shape [B, Sk]: mask token 3 with -1e9
    let pad_mask = DenseTensor::from_f32_slice(
        &ctx,
        &[2, 4],
        &[0.0, 0.0, 0.0, -1.0e9, 0.0, 0.0, 0.0, -1.0e9],
    )
    .unwrap();
    let pkt_a = TensorPacket::single(TensorPacket::PORT_HIDDEN, x.clone())
        .with_port(TensorPacket::PORT_ENCODER_KV, enc_a)
        .with_port(TensorPacket::PORT_MASK, pad_mask.clone());
    let pkt_b = TensorPacket::single(TensorPacket::PORT_HIDDEN, x.clone())
        .with_port(TensorPacket::PORT_ENCODER_KV, enc_b)
        .with_port(TensorPacket::PORT_MASK, pad_mask);
    let ya = attn_cross.forward_ports(&ctx, &pkt_a).unwrap().require(TensorPacket::PORT_OUTPUT).unwrap().to_f32_vec(&ctx).unwrap();
    let yb = attn_cross.forward_ports(&ctx, &pkt_b).unwrap().require(TensorPacket::PORT_OUTPUT).unwrap().to_f32_vec(&ctx).unwrap();
    let diff_masked = max_abs_diff(&ya, &yb);
    assert!(diff_masked < 1e-5, "Masked encoder token leaked into CrossAttention! diff={diff_masked:e}");

    // 4. 3D Multimodal M-RoPE (`axis_dims = [2, 2, 4]` summing to `head_dim = 8`)
    let mut cfg_mrope = UniversalAttentionConfig::bidirectional(16, 2, false);
    cfg_mrope.pos_encoding = PositionEncodingKind::MultiAxisRope {
        theta: 10_000.0,
        axis_dims: [2, 2, 4],
    };
    let attn_mrope = UniversalAttention::new_gqa(&ctx, &cfg_mrope, &mut rng).unwrap();
    // [3, S=5]: (t, h, w) coordinates
    let pos1 = DenseTensor::from_f32_slice(
        &ctx,
        &[3, 5],
        &[
            0.0, 0.0, 0.0, 1.0, 1.0, // T
            0.0, 0.0, 1.0, 0.0, 1.0, // H
            0.0, 1.0, 0.0, 0.0, 1.0, // W
        ],
    )
    .unwrap();
    let pos2 = DenseTensor::from_f32_slice(
        &ctx,
        &[3, 5],
        &[
            0.0, 2.0, 4.0, 6.0, 8.0, // shifted T
            0.0, 0.0, 1.0, 0.0, 1.0,
            0.0, 1.0, 0.0, 0.0, 1.0,
        ],
    )
    .unwrap();
    let ym1 = attn_mrope
        .forward_ports(
            &ctx,
            &TensorPacket::single(TensorPacket::PORT_HIDDEN, x.clone())
                .with_port(TensorPacket::PORT_POSITION_IDS, pos1),
        )
        .unwrap()
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let ym2 = attn_mrope
        .forward_ports(
            &ctx,
            &TensorPacket::single(TensorPacket::PORT_HIDDEN, x)
                .with_port(TensorPacket::PORT_POSITION_IDS, pos2),
        )
        .unwrap()
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert!(max_abs_diff(&ym1, &ym2) > 1e-4, "M-RoPE 3D coordinates must affect attention output");

    ctx.allocator().empty_cache();
    println!("[Phase 2 UniversalAttention {backend}] GQA+RoPE+QKNorm+Softcap+SWA + MLA(asymmetric)+ALiBi + CrossAttn+Mask + 3D M-RoPE OK");
}

#[test]
fn test_phase2_noise_flow_scheduler_and_conditioned_dit_adaln_zero() {
    let (ctx, backend) = pick_ctx();
    let mut rng = SplitMix64::new(2026_0202);

    // 1. L0 Philox4x32 deterministic Gaussian sampling
    let g1 = NoiseFlowScheduler::sample_gaussian(&ctx, &[4, 64], 42, 7).unwrap().to_f32_vec(&ctx).unwrap();
    let g2 = NoiseFlowScheduler::sample_gaussian(&ctx, &[4, 64], 42, 7).unwrap().to_f32_vec(&ctx).unwrap();
    let g3 = NoiseFlowScheduler::sample_gaussian(&ctx, &[4, 64], 42, 8).unwrap().to_f32_vec(&ctx).unwrap();
    assert_eq!(g1, g2, "Philox4x32 Gaussian must be bit-identical for same (seed, counter)");
    assert!(max_abs_diff(&g1, &g3) > 0.5, "Different Philox counter must produce independent noise");
    let mean: f32 = g1.iter().sum::<f32>() / (g1.len() as f32);
    let var: f32 = g1.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (g1.len() as f32);
    assert!(mean.abs() < 0.25 && var > 0.6 && var < 1.5, "Gaussian moments off: mean={mean} var={var}");

    // 2. Rectified Flow exact analytical ODE recovery (`x_t = (1-t) x_0 + t eps`, `v = eps - x_0`)
    let rf = NoiseFlowScheduler::rectified_flow(2.0).unwrap();
    let x0_data = rng.normal_vec(2 * 8, 1.0);
    let x0 = DenseTensor::from_f32_slice(&ctx, &[2, 8], &x0_data).unwrap();
    let eps = NoiseFlowScheduler::sample_gaussian(&ctx, &[2, 8], 999, 0).unwrap();
    let eps_data = eps.to_f32_vec(&ctx).unwrap();
    let true_v_data: Vec<f32> = eps_data.iter().zip(x0_data.iter()).map(|(e, x)| e - x).collect();
    let true_v = DenseTensor::from_f32_slice(&ctx, &[2, 8], &true_v_data).unwrap();

    let ts = rf.timesteps(10).unwrap();
    assert!((ts[0] - 1.0).abs() < 1e-6 && ts[10].abs() < 1e-6);
    let mut x_t = rf.add_noise(&ctx, &x0, &eps, ts[0]).unwrap();
    for w in ts.windows(2) {
        x_t = rf.step(&ctx, &true_v, w[0], w[1], &x_t, None).unwrap();
    }
    let rf_err = max_abs_diff(&x0_data, &x_t.to_f32_vec(&ctx).unwrap());
    assert!(rf_err < 1e-5, "Rectified Flow Euler ODE recovery failed: err={rf_err:e}");

    // 3. DDIM deterministic (`eta = 0.0`) recovery with true eps
    let ddim = NoiseFlowScheduler::new(NoiseScheduleKind::Ddim {
        num_train_steps: 100,
        beta_start: 0.00085,
        beta_end: 0.012,
        eta: 0.0,
    })
    .unwrap();
    let dts = ddim.timesteps(8).unwrap();
    let mut xd = ddim.add_noise(&ctx, &x0, &eps, dts[0]).unwrap();
    for w in dts.windows(2) {
        xd = ddim.step(&ctx, &eps, w[0], w[1], &xd, None).unwrap();
    }
    let ddim_err = max_abs_diff(&x0_data, &xd.to_f32_vec(&ctx).unwrap());
    assert!(ddim_err < 1e-4, "DDIM deterministic recovery failed: err={ddim_err:e}");

    // 4. ConditionedDiTBlock: AdaLN-Zero exact identity at init -> active modulation + CrossAttn + Overlay
    let mut dit_cfg = ConditionedDiTConfig::standard(16, 16, 4, 32);
    dit_cfg.cross_attn_kv_dim = Some(12);
    let mut dit = ConditionedDiTBlock::new(&ctx, &dit_cfg, &mut rng).unwrap();

    let h_data = rng.normal_vec(2 * 4 * 16, 0.5);
    let h = DenseTensor::from_f32_slice(&ctx, &[2, 4, 16], &h_data).unwrap();
    let t_emb = NoiseFlowScheduler::sinusoidal_timestep_embedding(&ctx, &[0.25, 0.75], 16, 10_000.0).unwrap();
    let pkt_init = TensorPacket::single(TensorPacket::PORT_HIDDEN, h.clone())
        .with_port(TensorPacket::PORT_COND, t_emb.clone());
    // Without encoder_kv, zero-initialized AdaLN gates must preserve exact identity (`y == h`)!
    let y_init = dit.forward_ports(&ctx, &pkt_init).unwrap().require(TensorPacket::PORT_OUTPUT).unwrap().to_f32_vec(&ctx).unwrap();
    let id_err = max_abs_diff(&h_data, &y_init);
    assert!(id_err < 1e-6, "AdaLN-Zero must start as exact identity! err={id_err:e}");

    // Activate AdaLN projection & attach text/multimodal cross-attention KV
    dit.randomize_adaln_for_test(&ctx, &mut rng).unwrap();
    let txt_kv = DenseTensor::from_f32_slice(&ctx, &[2, 3, 12], &rng.normal_vec(2 * 3 * 12, 0.5)).unwrap();
    let pkt_active = pkt_init.with_port(TensorPacket::PORT_ENCODER_KV, txt_kv);
    let y_active = dit.forward_ports(&ctx, &pkt_active).unwrap().require(TensorPacket::PORT_OUTPUT).unwrap().to_f32_vec(&ctx).unwrap();
    assert!(max_abs_diff(&h_data, &y_active) > 1e-2, "Active DiTBlock must modulate hidden states");

    let ov = ScaleOverlay { needle: "ada_ln_proj", scale: 2.0 };
    let y_ov = dit.forward_ports_with_overlay(&ctx, &pkt_active, "dit.block0", &ov).unwrap().require(TensorPacket::PORT_OUTPUT).unwrap().to_f32_vec(&ctx).unwrap();
    assert!(max_abs_diff(&y_active, &y_ov) > 1e-3, "ParamOverlay must modulate AdaLN projection");

    ctx.allocator().empty_cache();
    println!("[Phase 2 NoiseFlowScheduler + ConditionedDiTBlock {backend}] Philox4x32 + RF(err={rf_err:e}) + DDIM(err={ddim_err:e}) + AdaLN-Zero(id={id_err:e}) OK");
}

#[test]
fn test_phase2_world_dynamics_rollout_and_physical_vla_action_head_safety() {
    let (ctx, backend) = pick_ctx();
    let mut rng = SplitMix64::new(2026_0203);

    // 1. ActionConditionedDynamics (World Model 2-step rollout + reward head + action sensitivity)
    let dyn_cfg = ActionConditionedDynamicsConfig {
        d_latent: 16,
        d_action: 6,
        d_cond: 16,
        n_heads: 4,
        d_ff: 32,
        with_reward_head: true,
        norm_eps: 1e-6,
    };
    let mut world_dyn = ActionConditionedDynamics::new(&ctx, &dyn_cfg, &mut rng).unwrap();
    world_dyn.dit_block.randomize_adaln_for_test(&ctx, &mut rng).unwrap();

    let z0 = DenseTensor::from_f32_slice(&ctx, &[2, 4, 16], &rng.normal_vec(2 * 4 * 16, 0.5)).unwrap();
    let a_left = DenseTensor::from_f32_slice(&ctx, &[2, 6], &[-1.0; 12]).unwrap();
    let a_right = DenseTensor::from_f32_slice(&ctx, &[2, 6], &[1.0; 12]).unwrap();

    let out_left = world_dyn
        .forward_ports(
            &ctx,
            &TensorPacket::single(TensorPacket::PORT_LATENT, z0.clone())
                .with_port(TensorPacket::PORT_ACTION, a_left),
        )
        .unwrap();
    let out_right = world_dyn
        .forward_ports(
            &ctx,
            &TensorPacket::single(TensorPacket::PORT_LATENT, z0)
                .with_port(TensorPacket::PORT_ACTION, a_right.clone()),
        )
        .unwrap();

    let z1_left = out_left.require(TensorPacket::PORT_LATENT).unwrap();
    let z1_right = out_right.require(TensorPacket::PORT_LATENT).unwrap();
    let r1_left = out_left.require(ActionConditionedDynamics::PORT_REWARD).unwrap();
    assert_eq!(&z1_left.dims()[..z1_left.rank()], &[2, 4, 16]);
    assert_eq!(&r1_left.dims()[..r1_left.rank()], &[2, 1]);
    let action_div = max_abs_diff(&z1_left.to_f32_vec(&ctx).unwrap(), &z1_right.to_f32_vec(&ctx).unwrap());
    assert!(action_div > 1e-3, "Distinct actions must diverge predicted world latent! div={action_div:e}");

    // Step 2 rollout with 3D action chunk [B, H=3, D_action=6]
    let a_chunk = DenseTensor::from_f32_slice(&ctx, &[2, 3, 6], &rng.normal_vec(2 * 3 * 6, 0.8)).unwrap();
    let out_step2 = world_dyn
        .forward_ports(
            &ctx,
            &TensorPacket::single(TensorPacket::PORT_LATENT, z1_right.clone())
                .with_port(TensorPacket::PORT_ACTION, a_chunk),
        )
        .unwrap();
    let z2 = out_step2.require(TensorPacket::PORT_LATENT).unwrap();
    assert_eq!(&z2.dims()[..z2.rank()], &[2, 4, 16]);

    // 2. ContinuousActionHead — DirectRegression with hard bounds + slew-rate delta limiting + NaN rejection
    let safety = ActionSafetyConfig::symmetric(6, 1.0, Some(0.15)).unwrap();
    let head_direct = ContinuousActionHead::new(
        &ctx,
        16, // d_cond
        24, // d_hidden
        4,  // horizon H=4
        6,  // 6-DoF robot arm
        ActionHeadMode::DirectRegression,
        safety.clone(),
        &mut rng,
    )
    .unwrap();
    // Feed high-magnitude cond to force saturation and verify safety clamping & slew-rate!
    let vla_cond = DenseTensor::from_f32_slice(&ctx, &[2, 16], &vec![50.0f32; 32]).unwrap();
    let prev_proprio = DenseTensor::from_f32_slice(&ctx, &[2, 6], &vec![0.0f32; 12]).unwrap();
    let act_direct = head_direct
        .forward_ports(
            &ctx,
            &TensorPacket::single(TensorPacket::PORT_COND, vla_cond.clone())
                .with_port(TensorPacket::PORT_PROPRIO, prev_proprio.clone()),
        )
        .unwrap()
        .require(TensorPacket::PORT_OUTPUT)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert_eq!(act_direct.len(), 2 * 4 * 6);
    for bi in 0..2 {
        let mut prev = vec![0.0f32; 6];
        for hi in 0..4 {
            for di in 0..6 {
                let v = act_direct[(bi * 4 + hi) * 6 + di];
                assert!(v.abs() <= 1.0 + 1e-6, "Hard bound violated: {v}");
                assert!((v - prev[di]).abs() <= 0.15 + 1e-5, "Slew-rate violated: prev={} curr={}", prev[di], v);
                prev[di] = v;
            }
        }
    }
    // Verify NaN rejection guard
    let nan_chunk = DenseTensor::from_f32_slice(&ctx, &[1, 2, 6], &[f32::NAN; 12]).unwrap();
    assert!(safety.enforce_on_chunk(&ctx, &nan_chunk, None).is_err(), "NaN action command MUST be rejected");

    // 3. ContinuousActionHead — Pi0-style FlowVelocity full denoising loop + deterministic Philox4x32 + ParamOverlay
    let head_flow = ContinuousActionHead::new(
        &ctx,
        16,
        24,
        4,
        6,
        ActionHeadMode::FlowVelocity,
        safety,
        &mut rng,
    )
    .unwrap();
    let rf = NoiseFlowScheduler::rectified_flow(1.0).unwrap();
    let noop = synop_nn::NoopParamOverlay;
    // Use non-saturating conditioning for FlowVelocity so slew-rate clamping does not mask overlay deltas.
    let vla_cond_flow = DenseTensor::from_f32_slice(&ctx, &[2, 16], &vec![0.5f32; 32]).unwrap();
    let traj1 = head_flow
        .denoise_action_chunk(&ctx, &rf, &vla_cond_flow, Some(&prev_proprio), 5, 777, 0, "vla.action", &noop)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let traj2 = head_flow
        .denoise_action_chunk(&ctx, &rf, &vla_cond_flow, Some(&prev_proprio), 5, 777, 0, "vla.action", &noop)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert_eq!(traj1, traj2, "FlowVelocity denoising must be bit-identical under same Philox seed");
    assert!(traj1.iter().all(|v| v.is_finite() && v.abs() <= 1.0 + 1e-6));

    let ov = ScaleOverlay { needle: "fc2", scale: -3.0 };
    let traj_ov = head_flow
        .denoise_action_chunk(&ctx, &rf, &vla_cond_flow, Some(&prev_proprio), 5, 777, 0, "vla.action", &ov)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert!(max_abs_diff(&traj1, &traj_ov) > 1e-4, "ParamOverlay must affect FlowVelocity denoising");

    ctx.allocator().empty_cache();
    println!("[Phase 2 World + Physical VLA ActionHead {backend}] 2-Step Rollout (div={action_div:.4}) + DirectRegression Slew/Bounds/NaN + FlowVelocity Denoise OK");
}
