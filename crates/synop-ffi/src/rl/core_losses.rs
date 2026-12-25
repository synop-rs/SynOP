use synop_framework::alignment::{DpoLossKind, bradley_terry_reward_loss, dpo_loss, kto_loss, orpo_loss};
use synop_framework::rl::{GaeEstimator, GrpoGroupNormalizer, RlooEstimator, grpo_loss, kl_divergence, monte_carlo_returns, n_step_td_targets, ppo_clip_loss};
use synop_framework::distill::{OpdDivergenceKind, dmd2_gan_critic_loss, dmd2_gan_generator_loss, dmd_regression_anchor_loss, dmd_score_matching_grad, fake_score_denoising_loss, opd_divergence_loss, opd_hybrid_advantage, scm_consistency_loss};
use synop_framework::supervised::sft_masked_ce_loss;
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SYNOP_RL_DPO_CDPO, SYNOP_RL_DPO_IPO, SYNOP_RL_DPO_SIGMOID, SYNOP_RL_DPO_SIMPO,
    SYNOP_RL_OPD_FORWARD_KL, SYNOP_RL_OPD_JSD, SYNOP_RL_OPD_REVERSE_KL, SYNOP_RL_OPD_SKEW_KL,
    SynopRlOpdLossSummary, SynopRlPolicyLossSummary, SynopRlPreferenceLossSummary, map_rl_err,
    optional_f32_slice, parse_kl_kind, policy_to_summary, pref_to_summary, u8_flags_to_bools,
    write_optional_f32_slice,
};

// ============================================================================
// 1. Advantages & Returns
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_rl_grpo_advantages(
    group_ids: *const u64,
    rewards: *const f32,
    len: usize,
    scale_by_std: bool,
    eps: f64,
    out_advantages: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let gids = require_slice(group_ids, len, "group_ids")?;
        let rews = require_slice(rewards, len, "rewards")?;
        let out = require_slice_mut(out_advantages, len, "out_advantages")?;
        let adv = GrpoGroupNormalizer { scale_by_std, eps }
            .compute(gids, rews)
            .map_err(map_rl_err)?;
        out.copy_from_slice(&adv);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_rloo_advantages(
    group_ids: *const u64,
    rewards: *const f32,
    len: usize,
    out_advantages: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let gids = require_slice(group_ids, len, "group_ids")?;
        let rews = require_slice(rewards, len, "rewards")?;
        let out = require_slice_mut(out_advantages, len, "out_advantages")?;
        let adv = RlooEstimator.compute(gids, rews).map_err(map_rl_err)?;
        out.copy_from_slice(&adv);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_gae_advantages(
    rewards: *const f32,
    values: *const f32,
    dones: *const u8,
    len: usize,
    last_value: f32,
    gamma: f64,
    gae_lambda: f64,
    normalize: bool,
    out_advantages: *mut f32,
    out_returns: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let rews = require_slice(rewards, len, "rewards")?;
        let vals = require_slice(values, len, "values")?;
        let done_flags = u8_flags_to_bools(dones, len, "dones")?;
        let res = GaeEstimator {
            gamma,
            lambda: gae_lambda,
            normalize,
        }
        .compute(rews, vals, &done_flags, last_value)
        .map_err(map_rl_err)?;
        write_optional_f32_slice(out_advantages, &res.advantages, "out_advantages")?;
        write_optional_f32_slice(out_returns, &res.returns, "out_returns")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_monte_carlo_returns(
    rewards: *const f32,
    dones: *const u8,
    len: usize,
    gamma: f64,
    out_returns: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let rews = require_slice(rewards, len, "rewards")?;
        let done_flags = u8_flags_to_bools(dones, len, "dones")?;
        let out = require_slice_mut(out_returns, len, "out_returns")?;
        let ret = monte_carlo_returns(rews, &done_flags, gamma).map_err(map_rl_err)?;
        out.copy_from_slice(&ret);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_n_step_td_targets(
    rewards: *const f32,
    dones: *const u8,
    bootstrap_values: *const f32,
    len: usize,
    gamma: f64,
    n_step: usize,
    out_targets: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let rews = require_slice(rewards, len, "rewards")?;
        let done_flags = u8_flags_to_bools(dones, len, "dones")?;
        let boot = require_slice(bootstrap_values, len, "bootstrap_values")?;
        let out = require_slice_mut(out_targets, len, "out_targets")?;
        let targets =
            n_step_td_targets(rews, &done_flags, boot, gamma, n_step).map_err(map_rl_err)?;
        out.copy_from_slice(&targets);
        Ok(())
    })
}

// ============================================================================
// 2. Policy / Preference / LLM / SFT / Reward Modeling
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_rl_kl_divergence(
    log_pi: f64,
    log_ref: f64,
    kl_kind: u32,
    out_kl: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_kl, "out_kl")?;
        if !log_pi.is_finite() || !log_ref.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite KL inputs: log_pi={log_pi}, log_ref={log_ref}"),
            ));
        }
        let kind = parse_kl_kind(kl_kind)?;
        *out = kl_divergence(log_pi, log_ref, kind);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_ppo_clip_loss(
    new_log_probs: *const f32,
    old_log_probs: *const f32,
    advantages: *const f32,
    len: usize,
    clip_low: f64,
    clip_high: f64,
    entropy_coef: f64,
    ref_log_probs: *const f32,
    kl_coef: f64,
    kl_kind: u32,
    out_summary: *mut SynopRlPolicyLossSummary,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let new_lp = require_slice(new_log_probs, len, "new_log_probs")?;
        let old_lp = require_slice(old_log_probs, len, "old_log_probs")?;
        let adv = require_slice(advantages, len, "advantages")?;
        let ref_lp = optional_f32_slice(ref_log_probs, len, "ref_log_probs")?;
        let kl = parse_kl_kind(kl_kind)?;
        let res = ppo_clip_loss(
            new_lp,
            old_lp,
            adv,
            clip_low,
            clip_high,
            entropy_coef,
            ref_lp,
            kl_coef,
            kl,
        )
        .map_err(map_rl_err)?;
        *out_sum = policy_to_summary(&res);
        write_optional_f32_slice(out_grads, &res.log_prob_grads, "out_grads")?;
        Ok(())
    })
}

/// Extended GRPO loss returning full `SynopRlPolicyLossSummary` + optional analytical gradients
/// and configurable `kl_kind` (complements `synop_rl_grpo_loss` in `synop_c.h`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_grpo_loss_ex(
    new_log_probs: *const f32,
    old_log_probs: *const f32,
    ref_log_probs: *const f32,
    advantages: *const f32,
    len: usize,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: u32,
    out_summary: *mut SynopRlPolicyLossSummary,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let new_lp = require_slice(new_log_probs, len, "new_log_probs")?;
        let old_lp = require_slice(old_log_probs, len, "old_log_probs")?;
        let ref_lp = optional_f32_slice(ref_log_probs, len, "ref_log_probs")?;
        let adv = require_slice(advantages, len, "advantages")?;
        let kl = parse_kl_kind(kl_kind)?;
        let res = grpo_loss(new_lp, old_lp, ref_lp, adv, clip_low, clip_high, kl_beta, kl)
            .map_err(map_rl_err)?;
        *out_sum = policy_to_summary(&res);
        write_optional_f32_slice(out_grads, &res.log_prob_grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sft_masked_ce_loss(
    token_log_probs: *const f32,
    loss_mask: *const u8,
    len: usize,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let lp = require_slice(token_log_probs, len, "token_log_probs")?;
        let mask = u8_flags_to_bools(loss_mask, len, "loss_mask")?;
        let (loss, grads) = sft_masked_ce_loss(lp, &mask).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dpo_loss(
    policy_chosen_logp: *const f32,
    policy_rejected_logp: *const f32,
    ref_chosen_logp: *const f32,
    ref_rejected_logp: *const f32,
    len: usize,
    beta: f64,
    dpo_kind: u32,
    label_smoothing: f64,
    simpo_gamma: f64,
    out_summary: *mut SynopRlPreferenceLossSummary,
    out_chosen_grads: *mut f32,
    out_rejected_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let pc = require_slice(policy_chosen_logp, len, "policy_chosen_logp")?;
        let pr = require_slice(policy_rejected_logp, len, "policy_rejected_logp")?;
        let rc = optional_f32_slice(ref_chosen_logp, len, "ref_chosen_logp")?;
        let rr = optional_f32_slice(ref_rejected_logp, len, "ref_rejected_logp")?;
        let kind = match dpo_kind {
            SYNOP_RL_DPO_SIGMOID => DpoLossKind::Sigmoid,
            SYNOP_RL_DPO_IPO => DpoLossKind::Ipo,
            SYNOP_RL_DPO_CDPO => DpoLossKind::Cdpo { label_smoothing },
            SYNOP_RL_DPO_SIMPO => DpoLossKind::SimPo { gamma: simpo_gamma },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown dpo_kind {other} (expected 0=Sigmoid, 1=IPO, 2=cDPO, 3=SimPO)"),
                ))
            }
        };
        let res = dpo_loss(pc, pr, rc, rr, beta, kind).map_err(map_rl_err)?;
        *out_sum = pref_to_summary(&res);
        write_optional_f32_slice(out_chosen_grads, &res.chosen_grads, "out_chosen_grads")?;
        write_optional_f32_slice(
            out_rejected_grads,
            &res.rejected_grads,
            "out_rejected_grads",
        )?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_kto_loss(
    policy_logp: *const f32,
    ref_logp: *const f32,
    desirable: *const u8,
    len: usize,
    beta: f64,
    desirable_weight: f64,
    undesirable_weight: f64,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let p = require_slice(policy_logp, len, "policy_logp")?;
        let r = require_slice(ref_logp, len, "ref_logp")?;
        let des = u8_flags_to_bools(desirable, len, "desirable")?;
        let (loss, grads) =
            kto_loss(p, r, &des, beta, desirable_weight, undesirable_weight).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_orpo_loss(
    chosen_avg_logp: *const f32,
    rejected_avg_logp: *const f32,
    len: usize,
    lam: f64,
    out_summary: *mut SynopRlPreferenceLossSummary,
    out_chosen_grads: *mut f32,
    out_rejected_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let c = require_slice(chosen_avg_logp, len, "chosen_avg_logp")?;
        let r = require_slice(rejected_avg_logp, len, "rejected_avg_logp")?;
        let res = orpo_loss(c, r, lam).map_err(map_rl_err)?;
        *out_sum = pref_to_summary(&res);
        write_optional_f32_slice(out_chosen_grads, &res.chosen_grads, "out_chosen_grads")?;
        write_optional_f32_slice(
            out_rejected_grads,
            &res.rejected_grads,
            "out_rejected_grads",
        )?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_bradley_terry_reward_loss(
    chosen_scores: *const f32,
    rejected_scores: *const f32,
    len: usize,
    margin: f64,
    out_summary: *mut SynopRlPreferenceLossSummary,
    out_chosen_grads: *mut f32,
    out_rejected_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let c = require_slice(chosen_scores, len, "chosen_scores")?;
        let r = require_slice(rejected_scores, len, "rejected_scores")?;
        let res = bradley_terry_reward_loss(c, r, margin).map_err(map_rl_err)?;
        *out_sum = pref_to_summary(&res);
        write_optional_f32_slice(out_chosen_grads, &res.chosen_grads, "out_chosen_grads")?;
        write_optional_f32_slice(
            out_rejected_grads,
            &res.rejected_grads,
            "out_rejected_grads",
        )?;
        Ok(())
    })
}

// ============================================================================
// 3. On-Policy Distillation (OPD / GKD)
// ============================================================================

/// Extended OPD divergence loss with optional weights, JSD `beta` / Skew-KL `alpha`,
/// `mean_log_ratio`, and analytical `out_grads` (complements `synop_rl_opd_divergence_loss`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_opd_divergence_loss_ex(
    student_log_probs: *const f32,
    teacher_log_probs: *const f32,
    weights: *const f32,
    len: usize,
    opd_kind: u32,
    beta: f64,
    alpha: f64,
    out_summary: *mut SynopRlOpdLossSummary,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let s = require_slice(student_log_probs, len, "student_log_probs")?;
        let t = require_slice(teacher_log_probs, len, "teacher_log_probs")?;
        let w = optional_f32_slice(weights, len, "weights")?;
        let kind = match opd_kind {
            SYNOP_RL_OPD_REVERSE_KL => OpdDivergenceKind::ReverseKl,
            SYNOP_RL_OPD_FORWARD_KL => OpdDivergenceKind::ForwardKl,
            SYNOP_RL_OPD_JSD => OpdDivergenceKind::GeneralizedJsd { beta },
            SYNOP_RL_OPD_SKEW_KL => OpdDivergenceKind::SkewKl { alpha },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown opd_kind {other} (expected 0=ReverseKl, 1=ForwardKl, 2=JSD, 3=SkewKl)"),
                ))
            }
        };
        let res = opd_divergence_loss(s, t, w, kind).map_err(map_rl_err)?;
        *out_sum = SynopRlOpdLossSummary {
            loss: res.loss,
            mean_log_ratio: res.mean_log_ratio,
        };
        write_optional_f32_slice(out_grads, &res.student_log_prob_grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_opd_hybrid_advantage(
    student_log_probs: *const f32,
    teacher_log_probs: *const f32,
    len: usize,
    rl_advantage: f32,
    rl_weight: f64,
    opd_weight: f64,
    out_advantages: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let s = require_slice(student_log_probs, len, "student_log_probs")?;
        let t = require_slice(teacher_log_probs, len, "teacher_log_probs")?;
        let out = require_slice_mut(out_advantages, len, "out_advantages")?;
        let adv = opd_hybrid_advantage(s, t, rl_advantage, rl_weight, opd_weight)
            .map_err(map_rl_err)?;
        out.copy_from_slice(&adv);
        Ok(())
    })
}

// ============================================================================
// 4. Distribution Matching Distillation (DMD / DMD2) & Consistency (sCM)
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_dmd_score_matching_grad(
    x_fake: *const f32,
    real_score_pred: *const f32,
    fake_score_pred: *const f32,
    len: usize,
    timestep_weight: f64,
    normalize: bool,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let xf = require_slice(x_fake, len, "x_fake")?;
        let rs = require_slice(real_score_pred, len, "real_score_pred")?;
        let fs = require_slice(fake_score_pred, len, "fake_score_pred")?;
        let (loss, grads) =
            dmd_score_matching_grad(xf, rs, fs, timestep_weight, normalize).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_fake_score_denoising_loss(
    fake_score_pred: *const f32,
    target: *const f32,
    len: usize,
    weight: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let fs = require_slice(fake_score_pred, len, "fake_score_pred")?;
        let tgt = require_slice(target, len, "target")?;
        *out_l = fake_score_denoising_loss(fs, tgt, weight).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dmd2_gan_critic_loss(
    real_logits: *const f32,
    fake_logits: *const f32,
    len: usize,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let r = require_slice(real_logits, len, "real_logits")?;
        let f = require_slice(fake_logits, len, "fake_logits")?;
        *out_l = dmd2_gan_critic_loss(r, f).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dmd2_gan_generator_loss(
    fake_logits: *const f32,
    len: usize,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let f = require_slice(fake_logits, len, "fake_logits")?;
        *out_l = dmd2_gan_generator_loss(f).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dmd_regression_anchor_loss(
    x_fake: *const f32,
    x_anchor: *const f32,
    len: usize,
    weight: f64,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let xf = require_slice(x_fake, len, "x_fake")?;
        let xa = require_slice(x_anchor, len, "x_anchor")?;
        let (loss, grads) = dmd_regression_anchor_loss(xf, xa, weight).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_scm_consistency_loss(
    pred_t: *const f32,
    target_t_minus_dt: *const f32,
    len: usize,
    huber_c: f64,
    weight: f64,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let pt = require_slice(pred_t, len, "pred_t")?;
        let tgt = require_slice(target_t_minus_dt, len, "target_t_minus_dt")?;
        let (loss, grads) = scm_consistency_loss(pt, tgt, huber_c, weight).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

