//! Layer 6 (`synop::rl` / `synop-framework::rl`) full Node-API v9 bindings:
//! - Advantages & returns: GRPO, RLOO, GAE, Monte Carlo, n-step TD, Dreamer lambda-returns, symlog/symexp
//! - Policy/Preference/LLM/SFT: PPO-Clip, GRPO, SFT masked CE, DPO/IPO/cDPO/SimPO, KTO, ORPO, Bradley-Terry
//! - On-Policy Distillation (OPD): reverse/forward/JSD/skew KL, hybrid RL+OPD advantage
//! - Distribution Matching Distillation (DMD/DMD2) & Consistency (sCM): score matching, GAN critic/gen, anchor, fake score
//! - Visual/Video/Audio RL: DDPO/Flow-GRPO, Diffusion-DPO, ReFL, video temporal consistency, RVQ multi-codebook GRPO, audio-text alignment
//! - Classic/Offline/World-Model RL: SAC, TD3, Double-DQN, CQL, IQL, World Dynamics KL
//! - Replay buffers: `NativeUniformReplayBuffer`, `NativePrioritizedReplayBuffer`

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_framework::rl::{
    audio_text_alignment_loss, bradley_terry_reward_loss, cql_conservative_penalty,
    ddpo_flow_grpo_loss, diffusion_dpo_loss, dmd2_gan_critic_loss, dmd2_gan_generator_loss,
    dmd_regression_anchor_loss, dmd_score_matching_grad, double_dqn_huber_loss, dpo_loss,
    dreamer_lambda_returns, fake_score_denoising_loss, iql_expectile_loss, kl_divergence, kto_loss,
    monte_carlo_returns, n_step_td_targets, opd_divergence_loss, opd_hybrid_advantage, orpo_loss,
    ppo_clip_loss, refl_direct_reward_loss, rvq_multi_codebook_grpo_loss, sac_actor_loss,
    sac_alpha_loss, sac_critic_loss, scm_consistency_loss, sft_masked_ce_loss, symexp, symlog,
    td3_actor_loss, video_temporal_consistency_loss, world_dynamics_kl_loss, Action, AlignmentSpan,
    DpoLossKind, EnvTransition, GaeEstimator, GrpoGroupNormalizer, KlEstimator, OpdDivergenceKind,
    PrioritizedReplayBuffer, ReplayBatch, ReplayBuffer, RlooEstimator, UniformReplayBuffer,
};

fn rl_err<E: std::fmt::Display>(e: E) -> Error {
    Error::new(Status::InvalidArg, e.to_string())
}

fn parse_kl_kind(kind: &str) -> Result<KlEstimator> {
    match kind.to_ascii_lowercase().as_str() {
        "k1" => Ok(KlEstimator::K1),
        "k2" => Ok(KlEstimator::K2),
        "k3" => Ok(KlEstimator::K3),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown klKind '{other}' (expected 'k1', 'k2', or 'k3')"),
        )),
    }
}

#[napi]
pub fn rl_grpo_advantages(
    group_ids: Vec<BigInt>,
    rewards: Float32Array,
    scale_by_std: Option<bool>,
    eps: Option<f64>,
) -> Result<Float32Array> {
    let gids: Vec<u64> = group_ids.into_iter().map(|b| b.get_u64().1).collect();
    let out = GrpoGroupNormalizer {
        scale_by_std: scale_by_std.unwrap_or(true),
        eps: eps.unwrap_or(1e-6),
    }
    .compute(&gids, rewards.as_ref())
    .map_err(rl_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn rl_rloo_advantages(group_ids: Vec<BigInt>, rewards: Float32Array) -> Result<Float32Array> {
    let gids: Vec<u64> = group_ids.into_iter().map(|b| b.get_u64().1).collect();
    let out = RlooEstimator.compute(&gids, rewards.as_ref()).map_err(rl_err)?;
    Ok(Float32Array::new(out))
}

#[napi(object)]
pub struct GaeResult {
    pub advantages: Float32Array,
    pub returns: Float32Array,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn rl_gae_advantages(
    rewards: Float32Array,
    values: Float32Array,
    dones: Vec<bool>,
    last_value: Option<f64>,
    gamma: Option<f64>,
    gae_lambda: Option<f64>,
    normalize: Option<bool>,
) -> Result<GaeResult> {
    let out = GaeEstimator {
        gamma: gamma.unwrap_or(0.99),
        lambda: gae_lambda.unwrap_or(0.95),
        normalize: normalize.unwrap_or(true),
    }
    .compute(
        rewards.as_ref(),
        values.as_ref(),
        &dones,
        last_value.unwrap_or(0.0) as f32,
    )
    .map_err(rl_err)?;
    Ok(GaeResult {
        advantages: Float32Array::new(out.advantages),
        returns: Float32Array::new(out.returns),
    })
}

#[napi]
pub fn rl_monte_carlo_returns(
    rewards: Float32Array,
    dones: Vec<bool>,
    gamma: Option<f64>,
) -> Result<Float32Array> {
    Ok(Float32Array::new(
        monte_carlo_returns(rewards.as_ref(), &dones, gamma.unwrap_or(0.99)).map_err(rl_err)?,
    ))
}

#[napi]
pub fn rl_n_step_td_targets(
    rewards: Float32Array,
    dones: Vec<bool>,
    bootstrap_values: Float32Array,
    gamma: Option<f64>,
    n_step: Option<u32>,
) -> Result<Float32Array> {
    Ok(Float32Array::new(
        n_step_td_targets(
            rewards.as_ref(),
            &dones,
            bootstrap_values.as_ref(),
            gamma.unwrap_or(0.99),
            n_step.unwrap_or(3) as usize,
        )
        .map_err(rl_err)?,
    ))
}

#[napi]
pub fn rl_kl_divergence(log_pi: f64, log_ref: f64, kl_kind: Option<String>) -> Result<f64> {
    Ok(kl_divergence(
        log_pi,
        log_ref,
        parse_kl_kind(kl_kind.as_deref().unwrap_or("k3"))?,
    ))
}

#[napi(object)]
pub struct PpoClipLossResult {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub kl_loss: f64,
    pub entropy_bonus: f64,
    pub clip_fraction: f64,
    pub approx_kl: f64,
    pub log_prob_grads: Float32Array,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn rl_ppo_clip_loss(
    new_log_probs: Float32Array,
    old_log_probs: Float32Array,
    advantages: Float32Array,
    clip_low: Option<f64>,
    clip_high: Option<f64>,
    entropy_coef: Option<f64>,
    ref_log_probs: Option<Float32Array>,
    kl_coef: Option<f64>,
    kl_kind: Option<String>,
) -> Result<PpoClipLossResult> {
    let kl = parse_kl_kind(kl_kind.as_deref().unwrap_or("k3"))?;
    let out = ppo_clip_loss(
        new_log_probs.as_ref(),
        old_log_probs.as_ref(),
        advantages.as_ref(),
        clip_low.unwrap_or(0.2),
        clip_high.unwrap_or(0.2),
        entropy_coef.unwrap_or(0.0),
        ref_log_probs.as_ref().map(|a| a.as_ref()),
        kl_coef.unwrap_or(0.0),
        kl,
    )
    .map_err(rl_err)?;
    Ok(PpoClipLossResult {
        total_loss: out.total_loss,
        policy_loss: out.policy_loss,
        kl_loss: out.kl_loss,
        entropy_bonus: out.entropy_bonus,
        clip_fraction: out.clip_fraction,
        approx_kl: out.approx_kl,
        log_prob_grads: Float32Array::new(out.log_prob_grads),
    })
}

#[napi(object)]
pub struct DpoLossResult {
    pub loss: f64,
    pub chosen_reward_mean: f64,
    pub rejected_reward_mean: f64,
    pub margin_mean: f64,
    pub accuracy: f64,
    pub chosen_grads: Float32Array,
    pub rejected_grads: Float32Array,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn rl_dpo_loss(
    policy_chosen_logp: Float32Array,
    policy_rejected_logp: Float32Array,
    ref_chosen_logp: Option<Float32Array>,
    ref_rejected_logp: Option<Float32Array>,
    beta: Option<f64>,
    kind: Option<String>,
    label_smoothing: Option<f64>,
    simpo_gamma: Option<f64>,
) -> Result<DpoLossResult> {
    let lk = match kind
        .as_deref()
        .unwrap_or("sigmoid")
        .to_ascii_lowercase()
        .as_str()
    {
        "sigmoid" | "dpo" => DpoLossKind::Sigmoid,
        "ipo" => DpoLossKind::Ipo,
        "cdpo" => DpoLossKind::Cdpo {
            label_smoothing: label_smoothing.unwrap_or(0.0),
        },
        "simpo" => DpoLossKind::SimPo {
            gamma: simpo_gamma.unwrap_or(0.5),
        },
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown dpo kind '{other}'"),
            ))
        }
    };
    let out = dpo_loss(
        policy_chosen_logp.as_ref(),
        policy_rejected_logp.as_ref(),
        ref_chosen_logp.as_ref().map(|a| a.as_ref()),
        ref_rejected_logp.as_ref().map(|a| a.as_ref()),
        beta.unwrap_or(0.1),
        lk,
    )
    .map_err(rl_err)?;
    Ok(DpoLossResult {
        loss: out.loss,
        chosen_reward_mean: out.chosen_reward_mean,
        rejected_reward_mean: out.rejected_reward_mean,
        margin_mean: out.margin_mean,
        accuracy: out.accuracy,
        chosen_grads: Float32Array::new(out.chosen_grads),
        rejected_grads: Float32Array::new(out.rejected_grads),
    })
}

#[napi(object)]
pub struct ScalarGradResult {
    pub loss: f64,
    pub grads: Float32Array,
}

#[napi]
pub fn rl_sft_masked_ce_loss(
    token_log_probs: Float32Array,
    loss_mask: Vec<bool>,
) -> Result<ScalarGradResult> {
    let (loss, grads) = sft_masked_ce_loss(token_log_probs.as_ref(), &loss_mask).map_err(rl_err)?;
    Ok(ScalarGradResult {
        loss,
        grads: Float32Array::new(grads),
    })
}

#[napi]
pub fn rl_kto_loss(
    policy_logp: Float32Array,
    ref_logp: Float32Array,
    desirable: Vec<bool>,
    beta: Option<f64>,
    desirable_weight: Option<f64>,
    undesirable_weight: Option<f64>,
) -> Result<ScalarGradResult> {
    let (loss, grads) = kto_loss(
        policy_logp.as_ref(),
        ref_logp.as_ref(),
        &desirable,
        beta.unwrap_or(0.1),
        desirable_weight.unwrap_or(1.0),
        undesirable_weight.unwrap_or(1.0),
    )
    .map_err(rl_err)?;
    Ok(ScalarGradResult {
        loss,
        grads: Float32Array::new(grads),
    })
}

#[napi(object)]
pub struct PreferenceMarginResult {
    pub loss: f64,
    pub margin_mean: f64,
    pub accuracy: f64,
    pub chosen_grads: Float32Array,
    pub rejected_grads: Float32Array,
}

#[napi]
pub fn rl_orpo_loss(
    chosen_avg_logp: Float32Array,
    rejected_avg_logp: Float32Array,
    lam: Option<f64>,
) -> Result<PreferenceMarginResult> {
    let out = orpo_loss(
        chosen_avg_logp.as_ref(),
        rejected_avg_logp.as_ref(),
        lam.unwrap_or(0.1),
    )
    .map_err(rl_err)?;
    Ok(PreferenceMarginResult {
        loss: out.loss,
        margin_mean: out.margin_mean,
        accuracy: out.accuracy,
        chosen_grads: Float32Array::new(out.chosen_grads),
        rejected_grads: Float32Array::new(out.rejected_grads),
    })
}

#[napi]
pub fn rl_bradley_terry_reward_loss(
    chosen_scores: Float32Array,
    rejected_scores: Float32Array,
    margin: Option<f64>,
) -> Result<PreferenceMarginResult> {
    let out = bradley_terry_reward_loss(
        chosen_scores.as_ref(),
        rejected_scores.as_ref(),
        margin.unwrap_or(0.0),
    )
    .map_err(rl_err)?;
    Ok(PreferenceMarginResult {
        loss: out.loss,
        margin_mean: out.margin_mean,
        accuracy: out.accuracy,
        chosen_grads: Float32Array::new(out.chosen_grads),
        rejected_grads: Float32Array::new(out.rejected_grads),
    })
}

#[napi(object)]
pub struct OpdDivergenceResult {
    pub loss: f64,
    pub mean_log_ratio: f64,
    pub student_log_prob_grads: Float32Array,
}

#[napi]
pub fn rl_opd_divergence_loss_ex(
    student_log_probs: Float32Array,
    teacher_log_probs: Float32Array,
    weights: Option<Float32Array>,
    kind: Option<String>,
    beta: Option<f64>,
    alpha: Option<f64>,
) -> Result<OpdDivergenceResult> {
    let div = match kind
        .as_deref()
        .unwrap_or("reverse_kl")
        .to_ascii_lowercase()
        .as_str()
    {
        "reverse_kl" => OpdDivergenceKind::ReverseKl,
        "forward_kl" => OpdDivergenceKind::ForwardKl,
        "jsd" | "generalized_jsd" => OpdDivergenceKind::GeneralizedJsd {
            beta: beta.unwrap_or(0.5),
        },
        "skew_kl" => OpdDivergenceKind::SkewKl {
            alpha: alpha.unwrap_or(0.1),
        },
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown opd divergence '{other}'"),
            ))
        }
    };
    let out = opd_divergence_loss(
        student_log_probs.as_ref(),
        teacher_log_probs.as_ref(),
        weights.as_ref().map(|a| a.as_ref()),
        div,
    )
    .map_err(rl_err)?;
    Ok(OpdDivergenceResult {
        loss: out.loss,
        mean_log_ratio: out.mean_log_ratio,
        student_log_prob_grads: Float32Array::new(out.student_log_prob_grads),
    })
}

#[napi]
pub fn rl_opd_hybrid_advantage(
    student_log_probs: Float32Array,
    teacher_log_probs: Float32Array,
    rl_advantage: f64,
    rl_weight: Option<f64>,
    opd_weight: Option<f64>,
) -> Result<Float32Array> {
    Ok(Float32Array::new(
        opd_hybrid_advantage(
            student_log_probs.as_ref(),
            teacher_log_probs.as_ref(),
            rl_advantage as f32,
            rl_weight.unwrap_or(1.0),
            opd_weight.unwrap_or(1.0),
        )
        .map_err(rl_err)?,
    ))
}

#[napi]
pub fn rl_dmd_score_matching_grad(
    x_fake: Float32Array,
    real_score_pred: Float32Array,
    fake_score_pred: Float32Array,
    timestep_weight: Option<f64>,
    normalize: Option<bool>,
) -> Result<ScalarGradResult> {
    let (loss, grads) = dmd_score_matching_grad(
        x_fake.as_ref(),
        real_score_pred.as_ref(),
        fake_score_pred.as_ref(),
        timestep_weight.unwrap_or(1.0),
        normalize.unwrap_or(true),
    )
    .map_err(rl_err)?;
    Ok(ScalarGradResult {
        loss,
        grads: Float32Array::new(grads),
    })
}

#[napi]
pub fn rl_dmd2_gan_critic_loss(
    real_logits: Float32Array,
    fake_logits: Float32Array,
) -> Result<f64> {
    dmd2_gan_critic_loss(real_logits.as_ref(), fake_logits.as_ref()).map_err(rl_err)
}

#[napi]
pub fn rl_dmd2_gan_generator_loss(fake_logits: Float32Array) -> Result<f64> {
    dmd2_gan_generator_loss(fake_logits.as_ref()).map_err(rl_err)
}

#[napi]
pub fn rl_dmd_regression_anchor_loss(
    x_fake: Float32Array,
    x_anchor: Float32Array,
    weight: Option<f64>,
) -> Result<ScalarGradResult> {
    let (loss, grads) =
        dmd_regression_anchor_loss(x_fake.as_ref(), x_anchor.as_ref(), weight.unwrap_or(1.0))
            .map_err(rl_err)?;
    Ok(ScalarGradResult {
        loss,
        grads: Float32Array::new(grads),
    })
}

#[napi]
pub fn rl_fake_score_denoising_loss(
    fake_score_pred: Float32Array,
    target: Float32Array,
    weight: Option<f64>,
) -> Result<f64> {
    fake_score_denoising_loss(fake_score_pred.as_ref(), target.as_ref(), weight.unwrap_or(1.0))
        .map_err(rl_err)
}

#[napi]
pub fn rl_scm_consistency_loss(
    pred_t: Float32Array,
    target_t_minus_dt: Float32Array,
    huber_c: Option<f64>,
    weight: Option<f64>,
) -> Result<ScalarGradResult> {
    let (loss, grads) = scm_consistency_loss(
        pred_t.as_ref(),
        target_t_minus_dt.as_ref(),
        huber_c.unwrap_or(0.05),
        weight.unwrap_or(1.0),
    )
    .map_err(rl_err)?;
    Ok(ScalarGradResult {
        loss,
        grads: Float32Array::new(grads),
    })
}

#[napi(object)]
pub struct PolicyStepLossResult {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub kl_loss: f64,
    pub clip_fraction: f64,
    pub log_prob_grads: Float32Array,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn rl_ddpo_flow_grpo_loss(
    new_step_log_probs: Float32Array,
    old_step_log_probs: Float32Array,
    advantage: f64,
    ref_step_log_probs: Option<Float32Array>,
    step_weights: Option<Float32Array>,
    clip_low: Option<f64>,
    clip_high: Option<f64>,
    kl_beta: Option<f64>,
    kl_kind: Option<String>,
) -> Result<PolicyStepLossResult> {
    let kl = parse_kl_kind(kl_kind.as_deref().unwrap_or("k3"))?;
    let out = ddpo_flow_grpo_loss(
        new_step_log_probs.as_ref(),
        old_step_log_probs.as_ref(),
        ref_step_log_probs.as_ref().map(|a| a.as_ref()),
        step_weights.as_ref().map(|a| a.as_ref()),
        advantage as f32,
        clip_low.unwrap_or(0.2),
        clip_high.unwrap_or(0.2),
        kl_beta.unwrap_or(0.04),
        kl,
    )
    .map_err(rl_err)?;
    Ok(PolicyStepLossResult {
        total_loss: out.total_loss,
        policy_loss: out.policy_loss,
        kl_loss: out.kl_loss,
        clip_fraction: out.clip_fraction,
        log_prob_grads: Float32Array::new(out.log_prob_grads),
    })
}

#[napi(object)]
pub struct DiffusionDpoResult {
    pub loss: f64,
    pub implicit_margin: f64,
    pub winner_grads: Float32Array,
    pub loser_grads: Float32Array,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn rl_diffusion_dpo_loss(
    model_pred_w: Float32Array,
    target_w: Float32Array,
    ref_pred_w: Float32Array,
    model_pred_l: Float32Array,
    target_l: Float32Array,
    ref_pred_l: Float32Array,
    beta: Option<f64>,
) -> Result<DiffusionDpoResult> {
    let (loss, implicit_margin, wg, lg) = diffusion_dpo_loss(
        model_pred_w.as_ref(),
        target_w.as_ref(),
        ref_pred_w.as_ref(),
        model_pred_l.as_ref(),
        target_l.as_ref(),
        ref_pred_l.as_ref(),
        beta.unwrap_or(1000.0),
    )
    .map_err(rl_err)?;
    Ok(DiffusionDpoResult {
        loss,
        implicit_margin,
        winner_grads: Float32Array::new(wg),
        loser_grads: Float32Array::new(lg),
    })
}

#[napi]
pub fn rl_refl_direct_reward_loss(
    reward_score: f64,
    reward_scale: f64,
    model_pred: Float32Array,
    anchor_pred: Option<Float32Array>,
    anchor_weight: Option<f64>,
) -> Result<ScalarGradResult> {
    let (loss, grads) = refl_direct_reward_loss(
        reward_score as f32,
        reward_scale,
        model_pred.as_ref(),
        anchor_pred.as_ref().map(|a| a.as_ref()),
        anchor_weight.unwrap_or(0.0),
    )
    .map_err(rl_err)?;
    Ok(ScalarGradResult {
        loss,
        grads: Float32Array::new(grads),
    })
}

#[napi]
pub fn rl_video_temporal_consistency_loss(
    frame_latents: Vec<Float32Array>,
    first_order_weight: Option<f64>,
    flicker_weight: Option<f64>,
) -> Result<f64> {
    let vecs: Vec<Vec<f32>> = frame_latents
        .into_iter()
        .map(|f| f.as_ref().to_vec())
        .collect();
    video_temporal_consistency_loss(
        &vecs,
        first_order_weight.unwrap_or(0.1),
        flicker_weight.unwrap_or(0.2),
    )
    .map_err(rl_err)
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn rl_rvq_multi_codebook_grpo_loss(
    new_text_lp: Float32Array,
    old_text_lp: Float32Array,
    new_cb_lps: Vec<Float32Array>,
    old_cb_lps: Vec<Float32Array>,
    text_weight: f64,
    codebook_weights: Vec<f64>,
    advantage: f64,
    ref_text_lp: Option<Float32Array>,
    ref_cb_lps: Option<Vec<Float32Array>>,
    clip_low: Option<f64>,
    clip_high: Option<f64>,
    kl_beta: Option<f64>,
    kl_kind: Option<String>,
) -> Result<PolicyStepLossResult> {
    let kl = parse_kl_kind(kl_kind.as_deref().unwrap_or("k3"))?;
    let ncb: Vec<Vec<f32>> = new_cb_lps.into_iter().map(|a| a.as_ref().to_vec()).collect();
    let ocb: Vec<Vec<f32>> = old_cb_lps.into_iter().map(|a| a.as_ref().to_vec()).collect();
    let rcb: Option<Vec<Vec<f32>>> =
        ref_cb_lps.map(|v| v.into_iter().map(|a| a.as_ref().to_vec()).collect());
    let out = rvq_multi_codebook_grpo_loss(
        new_text_lp.as_ref(),
        old_text_lp.as_ref(),
        ref_text_lp.as_ref().map(|a| a.as_ref()),
        &ncb,
        &ocb,
        rcb.as_deref(),
        text_weight,
        &codebook_weights,
        advantage as f32,
        clip_low.unwrap_or(0.2),
        clip_high.unwrap_or(0.2),
        kl_beta.unwrap_or(0.04),
        kl,
    )
    .map_err(rl_err)?;
    Ok(PolicyStepLossResult {
        total_loss: out.total_loss,
        policy_loss: out.policy_loss,
        kl_loss: out.kl_loss,
        clip_fraction: out.clip_fraction,
        log_prob_grads: Float32Array::new(out.log_prob_grads),
    })
}

#[napi(object)]
pub struct AlignmentSpanInput {
    pub text_start: u32,
    pub text_end: u32,
    pub audio_frame_start: u32,
    pub audio_frame_end: u32,
}

#[napi]
pub fn rl_audio_text_alignment_loss(
    spans: Vec<AlignmentSpanInput>,
    min_frames_per_tok: Option<f64>,
    max_frames_per_tok: Option<f64>,
) -> f64 {
    let rs: Vec<AlignmentSpan> = spans
        .into_iter()
        .map(|s| AlignmentSpan {
            text_start: s.text_start as usize,
            text_end: s.text_end as usize,
            audio_frame_start: s.audio_frame_start as usize,
            audio_frame_end: s.audio_frame_end as usize,
        })
        .collect();
    audio_text_alignment_loss(
        &rs,
        min_frames_per_tok.unwrap_or(1.0),
        max_frames_per_tok.unwrap_or(10.0),
    )
}

#[napi]
pub fn rl_sac_critic_loss(
    q_pred: Float32Array,
    q_target: Float32Array,
    is_weights: Option<Float32Array>,
) -> Result<ScalarGradResult> {
    let (loss, grads) = sac_critic_loss(
        q_pred.as_ref(),
        q_target.as_ref(),
        is_weights.as_ref().map(|a| a.as_ref()),
    )
    .map_err(rl_err)?;
    Ok(ScalarGradResult {
        loss,
        grads: Float32Array::new(grads),
    })
}

#[napi]
pub fn rl_sac_actor_loss(
    log_probs: Float32Array,
    min_q_values: Float32Array,
    alpha: f64,
) -> Result<f64> {
    sac_actor_loss(log_probs.as_ref(), min_q_values.as_ref(), alpha).map_err(rl_err)
}

#[napi(object)]
pub struct SacAlphaResult {
    pub loss: f64,
    pub grad_log_alpha: f64,
}

#[napi]
pub fn rl_sac_alpha_loss(
    log_alpha: f64,
    log_probs: Float32Array,
    target_entropy: f64,
) -> Result<SacAlphaResult> {
    let (loss, grad_log_alpha) =
        sac_alpha_loss(log_alpha, log_probs.as_ref(), target_entropy).map_err(rl_err)?;
    Ok(SacAlphaResult {
        loss,
        grad_log_alpha,
    })
}

#[napi]
pub fn rl_td3_actor_loss(q1_values: Float32Array) -> Result<f64> {
    td3_actor_loss(q1_values.as_ref()).map_err(rl_err)
}

#[napi]
pub fn rl_double_dqn_huber_loss(
    q_taken: Float32Array,
    targets: Float32Array,
    delta: Option<f64>,
    is_weights: Option<Float32Array>,
) -> Result<ScalarGradResult> {
    let (loss, grads) = double_dqn_huber_loss(
        q_taken.as_ref(),
        targets.as_ref(),
        delta.unwrap_or(1.0),
        is_weights.as_ref().map(|a| a.as_ref()),
    )
    .map_err(rl_err)?;
    Ok(ScalarGradResult {
        loss,
        grads: Float32Array::new(grads),
    })
}

#[napi]
pub fn rl_cql_conservative_penalty(
    q_all_actions: Vec<Float32Array>,
    q_dataset: Float32Array,
    cql_alpha: Option<f64>,
) -> Result<f64> {
    let qall: Vec<Vec<f32>> = q_all_actions
        .into_iter()
        .map(|a| a.as_ref().to_vec())
        .collect();
    cql_conservative_penalty(&qall, q_dataset.as_ref(), cql_alpha.unwrap_or(1.0)).map_err(rl_err)
}

#[napi]
pub fn rl_iql_expectile_loss(
    q_values: Float32Array,
    v_values: Float32Array,
    tau: Option<f64>,
) -> Result<f64> {
    iql_expectile_loss(q_values.as_ref(), v_values.as_ref(), tau.unwrap_or(0.7)).map_err(rl_err)
}

#[napi]
pub fn rl_dreamer_lambda_returns(
    rewards: Float32Array,
    values: Float32Array,
    continues: Float32Array,
    gamma: Option<f64>,
    gae_lambda: Option<f64>,
) -> Result<Float32Array> {
    Ok(Float32Array::new(
        dreamer_lambda_returns(
            rewards.as_ref(),
            values.as_ref(),
            continues.as_ref(),
            gamma.unwrap_or(0.99),
            gae_lambda.unwrap_or(0.95),
        )
        .map_err(rl_err)?,
    ))
}

#[napi]
pub fn rl_world_dynamics_kl_loss(
    post_log_probs: Float32Array,
    prior_log_probs: Float32Array,
    free_bits: Option<f64>,
) -> Result<f64> {
    world_dynamics_kl_loss(
        post_log_probs.as_ref(),
        prior_log_probs.as_ref(),
        free_bits.unwrap_or(1.0),
    )
    .map_err(rl_err)
}

#[napi]
pub fn rl_symlog(x: f64) -> f64 {
    symlog(x)
}

#[napi]
pub fn rl_symexp(x: f64) -> f64 {
    symexp(x)
}

#[napi(object)]
pub struct ReplayBatchObj {
    pub indices: Vec<u32>,
    pub weights: Float32Array,
    pub obs: Vec<Float32Array>,
    pub actions: Vec<Float32Array>,
    pub rewards: Float32Array,
    pub next_obs: Vec<Float32Array>,
    pub dones: Vec<bool>,
}

fn to_replay_obj(batch: ReplayBatch) -> ReplayBatchObj {
    let obs = batch
        .transitions
        .iter()
        .map(|t| Float32Array::new(t.obs.clone()))
        .collect();
    let next_obs = batch
        .transitions
        .iter()
        .map(|t| Float32Array::new(t.next_obs.clone()))
        .collect();
    let rewards: Vec<f32> = batch.transitions.iter().map(|t| t.reward).collect();
    let dones: Vec<bool> = batch.transitions.iter().map(|t| t.done()).collect();
    let actions = batch
        .transitions
        .iter()
        .map(|t| match &t.action {
            Action::Discrete(a) => Float32Array::new(vec![*a as f32]),
            Action::Continuous(v) => Float32Array::new(v.clone()),
            Action::Tokens(ids) => Float32Array::new(ids.iter().map(|&x| x as f32).collect()),
        })
        .collect();
    ReplayBatchObj {
        indices: batch.indices.into_iter().map(|i| i as u32).collect(),
        weights: Float32Array::new(batch.weights),
        obs,
        actions,
        rewards: Float32Array::new(rewards),
        next_obs,
        dones,
    }
}

#[napi]
pub struct NativeUniformReplayBuffer {
    inner: UniformReplayBuffer,
}

#[napi]
impl NativeUniformReplayBuffer {
    #[napi(constructor)]
    pub fn new(capacity: u32, seed: Option<BigInt>) -> Result<Self> {
        Ok(Self {
            inner: UniformReplayBuffer::new(
                capacity as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(rl_err)?,
        })
    }
    #[napi(getter)]
    pub fn capacity(&self) -> u32 {
        self.inner.capacity() as u32
    }
    #[napi(getter)]
    pub fn length(&self) -> u32 {
        self.inner.len() as u32
    }
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        obs: Float32Array,
        action: Float32Array,
        reward: f64,
        next_obs: Float32Array,
        terminated: Option<bool>,
        truncated: Option<bool>,
        log_prob: Option<f64>,
        value: Option<f64>,
    ) {
        self.inner.push(EnvTransition {
            obs: obs.as_ref().to_vec(),
            action: Action::Continuous(action.as_ref().to_vec()),
            reward: reward as f32,
            next_obs: next_obs.as_ref().to_vec(),
            terminated: terminated.unwrap_or(false),
            truncated: truncated.unwrap_or(false),
            log_prob: log_prob.unwrap_or(0.0) as f32,
            value: value.unwrap_or(0.0) as f32,
        });
    }
    #[napi]
    pub fn sample(&mut self, batch_size: u32) -> Result<ReplayBatchObj> {
        Ok(to_replay_obj(
            self.inner.sample(batch_size as usize).map_err(rl_err)?,
        ))
    }
}

#[napi]
pub struct NativePrioritizedReplayBuffer {
    inner: PrioritizedReplayBuffer,
}

#[napi]
impl NativePrioritizedReplayBuffer {
    #[napi(constructor)]
    pub fn new(
        capacity: u32,
        alpha: Option<f64>,
        beta: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        Ok(Self {
            inner: PrioritizedReplayBuffer::new(
                capacity as usize,
                alpha.unwrap_or(0.6),
                beta.unwrap_or(0.4),
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(rl_err)?,
        })
    }
    #[napi(getter)]
    pub fn capacity(&self) -> u32 {
        self.inner.capacity() as u32
    }
    #[napi(getter)]
    pub fn length(&self) -> u32 {
        self.inner.len() as u32
    }
    #[napi]
    pub fn set_beta(&mut self, beta: f64) {
        self.inner.set_beta(beta);
    }
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        obs: Float32Array,
        action: Float32Array,
        reward: f64,
        next_obs: Float32Array,
        terminated: Option<bool>,
        truncated: Option<bool>,
        log_prob: Option<f64>,
        value: Option<f64>,
    ) {
        self.inner.push(EnvTransition {
            obs: obs.as_ref().to_vec(),
            action: Action::Continuous(action.as_ref().to_vec()),
            reward: reward as f32,
            next_obs: next_obs.as_ref().to_vec(),
            terminated: terminated.unwrap_or(false),
            truncated: truncated.unwrap_or(false),
            log_prob: log_prob.unwrap_or(0.0) as f32,
            value: value.unwrap_or(0.0) as f32,
        });
    }
    #[napi]
    pub fn sample(&mut self, batch_size: u32) -> Result<ReplayBatchObj> {
        Ok(to_replay_obj(
            self.inner.sample(batch_size as usize).map_err(rl_err)?,
        ))
    }
    #[napi]
    pub fn update_priorities(&mut self, indices: Vec<u32>, td_errors: Float32Array) -> Result<()> {
        let idx: Vec<usize> = indices.into_iter().map(|i| i as usize).collect();
        self.inner
            .update_priorities(&idx, td_errors.as_ref())
            .map_err(rl_err)
    }
}
