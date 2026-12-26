//! Layer 6 (`synop-framework::rl::trainers`) multimodal & physical AI RL primitives:
//! - GRPO-Guard per-timestep variance-regulated asymmetric ratio (`rlGrpoGuardRegulatedRatio`)
//! - Exact Levenshtein negative WER reward (`rlNegativeWerReward`)
//! - ReinFlow Gaussian SDE trajectory surrogate & gradients (`rlReinflowStepLoss`)
//! - Flow Q-Learning (FQL) 3-term update & gradients (`rlFqlStep`)

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_framework::{
    fql_step, grpo_guard_regulated_ratio, negative_wer_reward, reinflow_step_loss,
    FlowQlearningConfig, FqlStepInput, GrpoGuardConfig, ReinFlowConfig,
};

use super::objectives::{parse_kl_kind, rl_err};

#[napi(object)]
pub struct GrpoGuardRatioResult {
    pub raw_mean: f64,
    pub raw_std: f64,
    pub normalization_scale: f64,
    pub normalized_log_ratios: Vec<f64>,
    pub unclipped_ratios: Vec<f64>,
    pub regulated_ratios: Vec<f64>,
    pub clip_fraction: f64,
}

/// Normalizes per-timestep cross-group log-ratio variance `sigma_t` and applies regulated
/// asymmetric clipping `[1 - epsLow, 1 + epsHigh]` (GRPO-Guard).
#[napi(js_name = "rlGrpoGuardRegulatedRatio")]
#[allow(clippy::too_many_arguments)]
pub fn rl_grpo_guard_regulated_ratio(
    group_log_ratios: Vec<f64>,
    target_std: Option<f64>,
    variance_eps: Option<f64>,
    eps_low: Option<f64>,
    eps_high: Option<f64>,
    center_log_ratios: Option<bool>,
    always_normalize: Option<bool>,
) -> Result<GrpoGuardRatioResult> {
    let defaults = GrpoGuardConfig::default();
    let cfg = GrpoGuardConfig {
        target_std: target_std.unwrap_or(defaults.target_std),
        variance_eps: variance_eps.unwrap_or(defaults.variance_eps),
        eps_low: eps_low.unwrap_or(defaults.eps_low),
        eps_high: eps_high.unwrap_or(defaults.eps_high),
        center_log_ratios: center_log_ratios.unwrap_or(defaults.center_log_ratios),
        always_normalize: always_normalize.unwrap_or(defaults.always_normalize),
    };
    let out = grpo_guard_regulated_ratio(&group_log_ratios, &cfg).map_err(rl_err)?;
    Ok(GrpoGuardRatioResult {
        raw_mean: out.raw_mean,
        raw_std: out.raw_std,
        normalization_scale: out.normalization_scale,
        normalized_log_ratios: out.normalized_log_ratios,
        unclipped_ratios: out.unclipped_ratios,
        regulated_ratios: out.regulated_ratios,
        clip_fraction: out.clip_fraction,
    })
}

/// Exact Levenshtein word edit distance reward `-WER` in `(-inf, 0.0]`.
#[napi(js_name = "rlNegativeWerReward")]
pub fn rl_negative_wer_reward(
    reference_words: Vec<String>,
    hypothesis_words: Vec<String>,
) -> f64 {
    let ref_slices: Vec<&str> = reference_words.iter().map(String::as_str).collect();
    let hyp_slices: Vec<&str> = hypothesis_words.iter().map(String::as_str).collect();
    negative_wer_reward(&ref_slices, &hyp_slices)
}

#[napi(object)]
pub struct ReinFlowStepResult {
    pub total_log_prob: f64,
    pub per_step_log_probs: Vec<f64>,
    pub importance_ratio: f64,
    pub clipped: bool,
    pub policy_loss: f64,
    pub entropy: f64,
    pub kl_loss: f64,
    pub approx_kl: f64,
    pub total_loss: f64,
    #[napi(js_name = "dMu")]
    pub d_mu: Vec<Vec<f64>>,
    #[napi(js_name = "dLogSigma")]
    pub d_log_sigma: Vec<Vec<f64>>,
}

/// Evaluates the ReinFlow PPO/GRPO clipped surrogate objective with Gaussian SDE entropy
/// regularization, optional reference KL, and exact analytical gradients `(dMu, dLogSigma)`.
#[napi(js_name = "rlReinflowStepLoss")]
#[allow(clippy::too_many_arguments)]
pub fn rl_reinflow_step_loss(
    mu: Vec<Vec<f64>>,
    log_sigma: Vec<Vec<f64>>,
    next_actions: Vec<Vec<f64>>,
    old_log_prob: f64,
    advantage: f64,
    ref_log_prob: Option<f64>,
    clip_low: Option<f64>,
    clip_high: Option<f64>,
    entropy_coef: Option<f64>,
    kl_beta: Option<f64>,
    kl_kind: Option<String>,
    min_log_sigma: Option<f64>,
    max_log_sigma: Option<f64>,
) -> Result<ReinFlowStepResult> {
    let defaults = ReinFlowConfig::default();
    let kl_estimator = match kl_kind {
        Some(ref s) => parse_kl_kind(s)?,
        None => defaults.kl_estimator,
    };
    let cfg = ReinFlowConfig {
        clip_low: clip_low.unwrap_or(defaults.clip_low),
        clip_high: clip_high.unwrap_or(defaults.clip_high),
        entropy_coef: entropy_coef.unwrap_or(defaults.entropy_coef),
        kl_beta: kl_beta.unwrap_or(defaults.kl_beta),
        kl_estimator,
        min_log_sigma: min_log_sigma.unwrap_or(defaults.min_log_sigma),
        max_log_sigma: max_log_sigma.unwrap_or(defaults.max_log_sigma),
        use_dr_grpo: defaults.use_dr_grpo,
    };
    let mu_refs: Vec<&[f64]> = mu.iter().map(Vec::as_slice).collect();
    let ls_refs: Vec<&[f64]> = log_sigma.iter().map(Vec::as_slice).collect();
    let act_refs: Vec<&[f64]> = next_actions.iter().map(Vec::as_slice).collect();

    let out = reinflow_step_loss(
        &mu_refs,
        &ls_refs,
        &act_refs,
        old_log_prob,
        advantage,
        ref_log_prob,
        &cfg,
    )
    .map_err(rl_err)?;

    Ok(ReinFlowStepResult {
        total_log_prob: out.total_log_prob,
        per_step_log_probs: out.per_step_log_probs,
        importance_ratio: out.importance_ratio,
        clipped: out.clipped,
        policy_loss: out.policy_loss,
        entropy: out.entropy,
        kl_loss: out.kl_loss,
        approx_kl: out.approx_kl,
        total_loss: out.total_loss,
        d_mu: out.d_mu,
        d_log_sigma: out.d_log_sigma,
    })
}

#[napi(object)]
pub struct FqlStepInputObj {
    pub v_pred: Vec<f64>,
    #[napi(js_name = "a0Noise")]
    pub a0_noise: Vec<f64>,
    #[napi(js_name = "a1Data")]
    pub a1_data: Vec<f64>,
    pub q_pred: f64,
    pub reward: f64,
    pub done: bool,
    pub next_target_q: f64,
    #[napi(js_name = "a1Step")]
    pub a_1step: Vec<f64>,
    pub a_flow_sg: Vec<f64>,
    #[napi(js_name = "q1Step")]
    pub q_1step: f64,
    #[napi(js_name = "dQDa")]
    pub d_q_da: Vec<f64>,
}

#[napi(object)]
pub struct FqlStepResult {
    pub bc_loss: f64,
    pub td_target: f64,
    pub td_error: f64,
    pub critic_loss: f64,
    pub distill_mse: f64,
    pub actor_loss: f64,
    pub total_loss: f64,
    #[napi(js_name = "dVPred")]
    pub d_v_pred: Vec<f64>,
    #[napi(js_name = "dQPred")]
    pub d_q_pred: f64,
    #[napi(js_name = "dA1Step")]
    pub d_a_1step: Vec<f64>,
}

/// Evaluates one exact 3-term Flow Q-Learning (FQL) step (Flow BC + Bellman TD Critic +
/// 1-Step Distilled Actor with zero ODE backprop) and returns exact analytical gradients.
#[napi(js_name = "rlFqlStep")]
pub fn rl_fql_step(
    input: FqlStepInputObj,
    gamma: Option<f64>,
    alpha_distill: Option<f64>,
    bc_weight: Option<f64>,
    critic_weight: Option<f64>,
    actor_weight: Option<f64>,
) -> Result<FqlStepResult> {
    let defaults = FlowQlearningConfig::default();
    let cfg = FlowQlearningConfig {
        gamma: gamma.unwrap_or(defaults.gamma),
        alpha_distill: alpha_distill.unwrap_or(defaults.alpha_distill),
        bc_weight: bc_weight.unwrap_or(defaults.bc_weight),
        critic_weight: critic_weight.unwrap_or(defaults.critic_weight),
        actor_weight: actor_weight.unwrap_or(defaults.actor_weight),
    };
    let step_in = FqlStepInput {
        v_pred: &input.v_pred,
        a0_noise: &input.a0_noise,
        a1_data: &input.a1_data,
        q_pred: input.q_pred,
        reward: input.reward,
        done: input.done,
        next_target_q: input.next_target_q,
        a_1step: &input.a_1step,
        a_flow_sg: &input.a_flow_sg,
        q_1step: input.q_1step,
        d_q_da: &input.d_q_da,
    };
    let out = fql_step(&step_in, &cfg).map_err(rl_err)?;
    Ok(FqlStepResult {
        bc_loss: out.bc_loss,
        td_target: out.td_target,
        td_error: out.td_error,
        critic_loss: out.critic_loss,
        distill_mse: out.distill_mse,
        actor_loss: out.actor_loss,
        total_loss: out.total_loss,
        d_v_pred: out.d_v_pred,
        d_q_pred: out.d_q_pred,
        d_a_1step: out.d_a_1step,
    })
}
