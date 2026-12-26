//! Layer 6 (`synop-framework::rl`) RLCD calibrated decision losses/rewards and masked on-policy
//! surrogate losses (PPO-Clip, CISPO, GSPO) Node-API v9 bindings.

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_framework::rl::{
    calibrated_decision_loss, cispo_loss_masked, gspo_loss_masked, ppo_clip_loss_masked,
    rlcd_reward_from_outcome, CalibratedDecisionObjective, DecisionTarget, PolicyLossOutput,
    ProperScoringRule,
};

use super::objectives::{parse_kl_kind, rl_err};

fn parse_proper_scoring_rule(rule: &str) -> Result<ProperScoringRule> {
    match rule.to_ascii_lowercase().as_str() {
        "log" | "log_score" | "nll" => Ok(ProperScoringRule::LogScore),
        "brier" | "brier_score" => Ok(ProperScoringRule::BrierScore),
        "spherical" | "spherical_score" => Ok(ProperScoringRule::SphericalScore),
        "hybrid" | "calibrated_hybrid" => Ok(ProperScoringRule::CalibratedHybrid {
            log_weight: 0.5,
            brier_weight: 0.5,
            spherical_weight: 0.0,
            margin_weight: 0.25,
            margin: 1.0,
        }),
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unknown proper scoring rule '{other}' (expected 'log', 'brier', 'spherical', or 'hybrid')"
            ),
        )),
    }
}

fn mask_f32_to_u8(mask: &[f32]) -> Result<(Vec<u8>, u32)> {
    let mut out = Vec::with_capacity(mask.len());
    let mut active = 0u32;
    for &m in mask {
        if !m.is_finite() {
            return Err(Error::new(
                Status::InvalidArg,
                "mask must contain finite numeric values",
            ));
        }
        if m > 0.0 {
            out.push(1u8);
            active += 1;
        } else {
            out.push(0u8);
        }
    }
    Ok((out, active))
}

#[napi(object)]
pub struct CalibratedLossResult {
    pub total_loss: f64,
    pub scoring_loss: f64,
    pub nll: f64,
    pub brier: f64,
    pub spherical: f64,
    pub margin_loss: f64,
    pub kl_anchor: f64,
    pub confidence: f64,
    pub predicted_class: u32,
    pub is_correct: bool,
    pub probs: Vec<f64>,
    pub d_logits: Vec<f64>,
}

#[napi(object)]
pub struct MaskedPolicyLossResult {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub kl_loss: f64,
    pub entropy_bonus: f64,
    pub clip_fraction: f64,
    pub approx_kl: f64,
    pub log_prob_grads: Float32Array,
    pub active_tokens: u32,
}

fn policy_output_to_masked_result(
    out: PolicyLossOutput,
    active_tokens: u32,
) -> MaskedPolicyLossResult {
    MaskedPolicyLossResult {
        total_loss: out.total_loss,
        policy_loss: out.policy_loss,
        kl_loss: out.kl_loss,
        entropy_bonus: out.entropy_bonus,
        clip_fraction: out.clip_fraction,
        approx_kl: out.approx_kl,
        log_prob_grads: Float32Array::new(out.log_prob_grads),
        active_tokens,
    }
}

/// Evaluates the RLCD calibrated decision loss and analytical gradients `d_logits` for a hard
/// `target_class` under `"log" | "brier" | "spherical" | "hybrid"` with optional frozen reference
/// KL anchor.
#[napi(js_name = "rlCalibratedDecisionLoss")]
pub fn rl_calibrated_decision_loss(
    candidate_logits: Vec<f64>,
    target_class: u32,
    rule: String,
    kl_coef: f64,
    temperature: f64,
    ref_logits: Option<Vec<f64>>,
) -> Result<CalibratedLossResult> {
    let parsed_rule = parse_proper_scoring_rule(&rule)?;
    let objective = CalibratedDecisionObjective::new(parsed_rule)
        .with_kl_coef(kl_coef)
        .with_temperature(temperature);
    let out = calibrated_decision_loss(
        &candidate_logits,
        ref_logits.as_deref(),
        DecisionTarget::Hard(target_class as usize),
        &objective,
    )
    .map_err(rl_err)?;

    Ok(CalibratedLossResult {
        total_loss: out.total_loss,
        scoring_loss: out.scoring_loss,
        nll: out.nll,
        brier: out.brier,
        spherical: out.spherical,
        margin_loss: out.margin_loss,
        kl_anchor: out.kl_anchor,
        confidence: out.confidence,
        predicted_class: out.predicted_class as u32,
        is_correct: out.is_correct,
        probs: out.probs,
        d_logits: out.d_logits,
    })
}

/// Computes the strictly proper bounded RLCD reward in `[0.0, 1.0]` for predicted probabilities
/// `probs` and observed outcome `target_class`.
#[napi(js_name = "rlRlcdReward")]
pub fn rl_rlcd_reward(probs: Vec<f64>, target_class: u32, rule: String) -> Result<f64> {
    let parsed_rule = parse_proper_scoring_rule(&rule)?;
    Ok(rlcd_reward_from_outcome(
        &probs,
        target_class as usize,
        parsed_rule,
    ))
}

/// Evaluates masked PPO-Clip surrogate loss where `mask[i] <= 0.0` tokens contribute zero loss
/// and exact zero gradient.
#[napi(js_name = "rlPpoClipLossMasked")]
pub fn rl_ppo_clip_loss_masked(
    new_logp: Float32Array,
    old_logp: Float32Array,
    advantages: Float32Array,
    mask: Float32Array,
    clip_eps: f64,
    entropy_coef: Option<f64>,
    ref_logp: Option<Float32Array>,
    kl_coef: Option<f64>,
    kl_kind: Option<String>,
) -> Result<MaskedPolicyLossResult> {
    let (mask_u8, active_tokens) = mask_f32_to_u8(mask.as_ref())?;
    let kl = parse_kl_kind(kl_kind.as_deref().unwrap_or("k3"))?;
    let out = ppo_clip_loss_masked(
        new_logp.as_ref(),
        old_logp.as_ref(),
        advantages.as_ref(),
        Some(&mask_u8),
        clip_eps,
        clip_eps,
        entropy_coef.unwrap_or(0.0),
        ref_logp.as_ref().map(|a| a.as_ref()),
        kl_coef.unwrap_or(0.0),
        kl,
    )
    .map_err(rl_err)?;
    Ok(policy_output_to_masked_result(out, active_tokens))
}

/// Evaluates masked CISPO (Clipped Importance Sampling Policy Optimization) surrogate loss with
/// asymmetric `(clipEpsLow, clipEpsHigh)` bounds on the detached importance weight.
#[napi(js_name = "rlCispoLossMasked")]
pub fn rl_cispo_loss_masked(
    new_logp: Float32Array,
    old_logp: Float32Array,
    advantages: Float32Array,
    mask: Float32Array,
    clip_eps_low: f64,
    clip_eps_high: f64,
    ref_logp: Option<Float32Array>,
    kl_coef: Option<f64>,
    kl_kind: Option<String>,
) -> Result<MaskedPolicyLossResult> {
    let (mask_u8, active_tokens) = mask_f32_to_u8(mask.as_ref())?;
    let kl = parse_kl_kind(kl_kind.as_deref().unwrap_or("k3"))?;
    let out = cispo_loss_masked(
        new_logp.as_ref(),
        old_logp.as_ref(),
        advantages.as_ref(),
        Some(&mask_u8),
        clip_eps_low,
        clip_eps_high,
        ref_logp.as_ref().map(|a| a.as_ref()),
        kl_coef.unwrap_or(0.0),
        kl,
    )
    .map_err(rl_err)?;
    Ok(policy_output_to_masked_result(out, active_tokens))
}

/// Evaluates masked GSPO (Group Sequence Policy Optimization) sequence-level surrogate loss across
/// one or more concatenated sequences specified by `seqLens` (or a single sequence if `seqLens` is empty).
#[napi(js_name = "rlGspoLossMasked")]
pub fn rl_gspo_loss_masked(
    new_logp: Float32Array,
    old_logp: Float32Array,
    advantages: Float32Array,
    mask: Float32Array,
    seq_lens: Vec<u32>,
    clip_eps: f64,
    ref_logp: Option<Float32Array>,
    kl_coef: Option<f64>,
    kl_kind: Option<String>,
) -> Result<MaskedPolicyLossResult> {
    let new_s = new_logp.as_ref();
    let old_s = old_logp.as_ref();
    let adv_s = advantages.as_ref();
    let ref_s = ref_logp.as_ref().map(|a| a.as_ref());
    let n = new_s.len();
    let (mask_u8, active_tokens) = mask_f32_to_u8(mask.as_ref())?;
    let kl = parse_kl_kind(kl_kind.as_deref().unwrap_or("k3"))?;
    let kl_c = kl_coef.unwrap_or(0.0);

    if seq_lens.is_empty() {
        let out = gspo_loss_masked(
            new_s,
            old_s,
            adv_s,
            Some(&mask_u8),
            clip_eps,
            clip_eps,
            ref_s,
            kl_c,
            kl,
        )
        .map_err(rl_err)?;
        return Ok(policy_output_to_masked_result(out, active_tokens));
    }

    if old_s.len() != n || adv_s.len() != n || mask_u8.len() != n {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "rlGspoLossMasked slice length mismatch: new={}, old={}, adv={}, mask={}",
                n,
                old_s.len(),
                adv_s.len(),
                mask_u8.len()
            ),
        ));
    }
    if let Some(rs) = ref_s {
        if rs.len() != n {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "rlGspoLossMasked refLogp length mismatch: expected {n}, got {}",
                    rs.len()
                ),
            ));
        }
    }

    let total_seq_len: usize = seq_lens.iter().try_fold(0usize, |acc, &l| {
        acc.checked_add(l as usize).ok_or_else(|| {
            Error::new(Status::InvalidArg, "seqLens total length overflow")
        })
    })?;
    if total_seq_len != n {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "rlGspoLossMasked sum(seqLens) = {total_seq_len} does not equal token count {n}"
            ),
        ));
    }

    let mut total_loss_sum = 0.0_f64;
    let mut policy_loss_sum = 0.0_f64;
    let mut kl_loss_sum = 0.0_f64;
    let mut entropy_bonus_sum = 0.0_f64;
    let mut clip_fraction_sum = 0.0_f64;
    let mut approx_kl_sum = 0.0_f64;
    let mut grads = vec![0.0_f32; n];
    let mut active_seqs = 0usize;
    let mut offset = 0usize;

    for &len_u32 in &seq_lens {
        let len = len_u32 as usize;
        if len == 0 {
            continue;
        }
        let end = offset + len;
        let seq_mask = &mask_u8[offset..end];
        let seq_active = seq_mask.iter().filter(|&&m| m != 0).count();
        let seq_out = gspo_loss_masked(
            &new_s[offset..end],
            &old_s[offset..end],
            &adv_s[offset..end],
            Some(seq_mask),
            clip_eps,
            clip_eps,
            ref_s.map(|rs| &rs[offset..end]),
            kl_c,
            kl,
        )
        .map_err(rl_err)?;

        if seq_active > 0 {
            active_seqs += 1;
            total_loss_sum += seq_out.total_loss;
            policy_loss_sum += seq_out.policy_loss;
            kl_loss_sum += seq_out.kl_loss;
            entropy_bonus_sum += seq_out.entropy_bonus;
            clip_fraction_sum += seq_out.clip_fraction;
            approx_kl_sum += seq_out.approx_kl;
            grads[offset..end].copy_from_slice(&seq_out.log_prob_grads);
        }
        offset = end;
    }

    if active_seqs == 0 {
        return Ok(MaskedPolicyLossResult {
            total_loss: 0.0,
            policy_loss: 0.0,
            kl_loss: 0.0,
            entropy_bonus: 0.0,
            clip_fraction: 0.0,
            approx_kl: 0.0,
            log_prob_grads: Float32Array::new(grads),
            active_tokens,
        });
    }

    let inv_seqs = 1.0 / (active_seqs as f64);
    let inv_seqs_f32 = inv_seqs as f32;
    for g in &mut grads {
        *g *= inv_seqs_f32;
    }

    Ok(MaskedPolicyLossResult {
        total_loss: total_loss_sum * inv_seqs,
        policy_loss: policy_loss_sum * inv_seqs,
        kl_loss: kl_loss_sum * inv_seqs,
        entropy_bonus: entropy_bonus_sum * inv_seqs,
        clip_fraction: clip_fraction_sum * inv_seqs,
        approx_kl: approx_kl_sum * inv_seqs,
        log_prob_grads: Float32Array::new(grads),
        active_tokens,
    })
}
