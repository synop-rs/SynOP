use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_framework::alignment::{bradley_terry_reward_loss, dpo_loss, kto_loss, orpo_loss, DpoLossKind};
use synop_framework::rl::{kl_divergence, monte_carlo_returns, n_step_td_targets, ppo_clip_loss, GaeEstimator, GrpoGroupNormalizer, KlEstimator, RlooEstimator};
use synop_framework::distill::{opd_divergence_loss, opd_hybrid_advantage, OpdDivergenceKind};
use synop_framework::supervised::sft_masked_ce_loss;

pub(super) fn rl_err<E: std::fmt::Display>(e: E) -> Error {
    Error::new(Status::InvalidArg, e.to_string())
}

pub(super) fn parse_kl_kind(kind: &str) -> Result<KlEstimator> {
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
