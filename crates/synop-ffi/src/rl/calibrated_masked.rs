use synop_framework::rl::{
    CalibratedDecisionObjective, DecisionTarget, KlEstimator, calibrated_decision_loss,
    cispo_loss_masked, gspo_loss_masked, ppo_clip_loss_masked, rlcd_reward_from_outcome,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::callbacks::checked_sum_lens;
use super::types::{
    SynopRlCalibratedLossResult, SynopRlPolicyLossSummary, f32_mask_to_u8, map_rl_err,
    parse_proper_scoring_rule, policy_to_summary, write_optional_f32_slice,
};

// ============================================================================
// 11. Layer 6 RLCD Proper Scoring & Masked Agentic Surrogates (PPO / CISPO / GSPO)
// ============================================================================

/// Evaluates RLCD proper-scoring calibrated decision loss (`0=Log, 1=Brier, 2=Spherical, 3=Hybrid`)
/// with optional frozen reference KL anchor, returning exact analytical gradients `dL/d(logits)`.
/// `ref_logits`, `out_probs`, and `out_d_logits` are optional and may be `NULL`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_calibrated_decision_loss(
    candidate_logits: *const f64,
    ref_logits: *const f64,
    num_candidates: usize,
    target_class: usize,
    rule_tag: u32,
    kl_coef: f64,
    temperature: f64,
    out_probs: *mut f64,
    out_d_logits: *mut f64,
    out_result: *mut SynopRlCalibratedLossResult,
) -> SynopStatus {
    ffi_guard(|| {
        if candidate_logits.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: candidate_logits".to_string(),
            ));
        }
        let out_res = require_non_null_mut(out_result, "out_result")?;
        let logits_s = require_slice(candidate_logits, num_candidates, "candidate_logits")?;
        let ref_s = if ref_logits.is_null() {
            None
        } else {
            Some(require_slice(ref_logits, num_candidates, "ref_logits")?)
        };
        let rule = parse_proper_scoring_rule(rule_tag)?;
        let obj = CalibratedDecisionObjective::new(rule)
            .with_temperature(temperature)
            .with_kl_coef(kl_coef);

        let res = calibrated_decision_loss(
            logits_s,
            ref_s,
            DecisionTarget::Hard(target_class),
            &obj,
        )
        .map_err(map_rl_err)?;

        if !out_probs.is_null() {
            let dst = require_slice_mut(out_probs, num_candidates, "out_probs")?;
            dst.copy_from_slice(&res.probs);
        }
        if !out_d_logits.is_null() {
            let dst = require_slice_mut(out_d_logits, num_candidates, "out_d_logits")?;
            dst.copy_from_slice(&res.d_logits);
        }

        *out_res = SynopRlCalibratedLossResult {
            total_loss: res.total_loss,
            scoring_loss: res.scoring_loss,
            nll: res.nll,
            brier: res.brier,
            spherical: res.spherical,
            margin_loss: res.margin_loss,
            kl_anchor: res.kl_anchor,
            confidence: res.confidence,
            predicted_class: res.predicted_class as u64,
            is_correct: u8::from(res.is_correct),
            _pad0: [0; 7],
        };
        Ok(())
    })
}

/// Evaluates strictly proper bounded RLCD reward in `[0.0, 1.0]` for outcome `target_class`.
#[no_mangle]
pub extern "C" fn synop_rl_rlcd_reward(
    probs: *const f64,
    num_candidates: usize,
    target_class: usize,
    rule_tag: u32,
    out_reward: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        if probs.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: probs".to_string()));
        }
        let out_rew = require_non_null_mut(out_reward, "out_reward")?;
        if num_candidates == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "rlcd_reward requires num_candidates > 0".to_string(),
            ));
        }
        if target_class >= num_candidates {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("rlcd_reward: target_class {target_class} >= num_candidates {num_candidates}"),
            ));
        }
        let probs_s = require_slice(probs, num_candidates, "probs")?;
        let mut sum = 0.0_f64;
        for (i, &p) in probs_s.iter().enumerate() {
            if !p.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("rlcd_reward: non-finite probability at index {i}"),
                ));
            }
            if p < 0.0 {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("rlcd_reward: negative probability {p} at index {i}"),
                ));
            }
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "rlcd_reward: probability sum must be finite and > 0".to_string(),
            ));
        }
        let rule = parse_proper_scoring_rule(rule_tag)?;
        *out_rew = rlcd_reward_from_outcome(probs_s, target_class, rule);
        Ok(())
    })
}

/// Masked PPO-Clip surrogate loss with `mask[i] > 0.0` marking active assistant tokens.
/// `out_grad_new` is optional and may be `NULL`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_ppo_clip_loss_masked(
    new_logp: *const f32,
    old_logp: *const f32,
    advantages: *const f32,
    mask: *const f32,
    len: usize,
    clip_eps: f64,
    out_grad_new: *mut f32,
    out_summary: *mut SynopRlPolicyLossSummary,
) -> SynopStatus {
    ffi_guard(|| {
        if new_logp.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: new_logp".to_string()));
        }
        if old_logp.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: old_logp".to_string()));
        }
        if advantages.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: advantages".to_string()));
        }
        if mask.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: mask".to_string()));
        }
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        if !clip_eps.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("ppo_clip_loss_masked: non-finite clip_eps {clip_eps}"),
            ));
        }
        if clip_eps < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("ppo_clip_loss_masked: clip_eps must be >= 0, got {clip_eps}"),
            ));
        }
        let new_lp = require_slice(new_logp, len, "new_logp")?;
        let old_lp = require_slice(old_logp, len, "old_logp")?;
        let adv = require_slice(advantages, len, "advantages")?;
        let mask_u8 = f32_mask_to_u8(mask, len, "mask")?;

        let res = ppo_clip_loss_masked(
            new_lp,
            old_lp,
            adv,
            Some(&mask_u8),
            clip_eps,
            clip_eps,
            0.0,
            None,
            0.0,
            KlEstimator::K3,
        )
        .map_err(map_rl_err)?;

        *out_sum = policy_to_summary(&res);
        write_optional_f32_slice(out_grad_new, &res.log_prob_grads, "out_grad_new")?;
        Ok(())
    })
}

/// Masked CISPO surrogate loss with asymmetric clip bounds `(clip_eps_low, clip_eps_high)`.
/// `out_grad_new` is optional and may be `NULL`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_cispo_loss_masked(
    new_logp: *const f32,
    old_logp: *const f32,
    advantages: *const f32,
    mask: *const f32,
    len: usize,
    clip_eps_low: f64,
    clip_eps_high: f64,
    out_grad_new: *mut f32,
    out_summary: *mut SynopRlPolicyLossSummary,
) -> SynopStatus {
    ffi_guard(|| {
        if new_logp.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: new_logp".to_string()));
        }
        if old_logp.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: old_logp".to_string()));
        }
        if advantages.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: advantages".to_string()));
        }
        if mask.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: mask".to_string()));
        }
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        if !clip_eps_low.is_finite() || !clip_eps_high.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!(
                    "cispo_loss_masked: non-finite clip bounds ({clip_eps_low}, {clip_eps_high})"
                ),
            ));
        }
        if clip_eps_low < 0.0 || clip_eps_high < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "cispo_loss_masked: clip bounds must be >= 0, got ({clip_eps_low}, {clip_eps_high})"
                ),
            ));
        }
        let new_lp = require_slice(new_logp, len, "new_logp")?;
        let old_lp = require_slice(old_logp, len, "old_logp")?;
        let adv = require_slice(advantages, len, "advantages")?;
        let mask_u8 = f32_mask_to_u8(mask, len, "mask")?;

        let res = cispo_loss_masked(
            new_lp,
            old_lp,
            adv,
            Some(&mask_u8),
            clip_eps_low,
            clip_eps_high,
            None,
            0.0,
            KlEstimator::K3,
        )
        .map_err(map_rl_err)?;

        *out_sum = policy_to_summary(&res);
        write_optional_f32_slice(out_grad_new, &res.log_prob_grads, "out_grad_new")?;
        Ok(())
    })
}

/// Masked GSPO sequence-level surrogate loss over `num_seqs` packed sequences whose lengths are
/// `seq_lens[0..num_seqs]`. Averages sequence objectives and scales per-token gradients cleanly
/// across active sequences. `out_grad_new` is optional and may be `NULL`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_gspo_loss_masked(
    new_logp: *const f32,
    old_logp: *const f32,
    advantages: *const f32,
    mask: *const f32,
    seq_lens: *const usize,
    num_seqs: usize,
    clip_eps: f64,
    out_grad_new: *mut f32,
    out_summary: *mut SynopRlPolicyLossSummary,
) -> SynopStatus {
    ffi_guard(|| {
        if new_logp.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: new_logp".to_string()));
        }
        if old_logp.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: old_logp".to_string()));
        }
        if advantages.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: advantages".to_string()));
        }
        if mask.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: mask".to_string()));
        }
        if seq_lens.is_null() {
            return Err((SYNOP_ERR_NULL_POINTER, "null pointer: seq_lens".to_string()));
        }
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        if num_seqs == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "gspo_loss_masked requires num_seqs > 0".to_string(),
            ));
        }
        if !clip_eps.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("gspo_loss_masked: non-finite clip_eps {clip_eps}"),
            ));
        }
        if clip_eps < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("gspo_loss_masked: clip_eps must be >= 0, got {clip_eps}"),
            ));
        }

        let lens = require_slice(seq_lens, num_seqs, "seq_lens")?;
        for (idx, &sl) in lens.iter().enumerate() {
            if sl == 0 {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("gspo_loss_masked: seq_lens[{idx}] must be > 0"),
                ));
            }
        }
        let total_len = checked_sum_lens(lens, "seq_lens")?;
        let new_lp = require_slice(new_logp, total_len, "new_logp")?;
        let old_lp = require_slice(old_logp, total_len, "old_logp")?;
        let adv = require_slice(advantages, total_len, "advantages")?;
        let mask_u8 = f32_mask_to_u8(mask, total_len, "mask")?;

        let mut total_loss_sum = 0.0_f64;
        let mut policy_loss_sum = 0.0_f64;
        let mut kl_loss_sum = 0.0_f64;
        let mut entropy_sum = 0.0_f64;
        let mut clip_frac_sum = 0.0_f64;
        let mut approx_kl_sum = 0.0_f64;
        let mut active_seqs = 0usize;
        let mut all_grads = vec![0.0_f32; total_len];

        let mut offset = 0usize;
        for &sl in lens {
            let end = offset + sl;
            let seq_mask = &mask_u8[offset..end];
            let has_active = seq_mask.iter().any(|&m| m != 0);
            let res = gspo_loss_masked(
                &new_lp[offset..end],
                &old_lp[offset..end],
                &adv[offset..end],
                Some(seq_mask),
                clip_eps,
                clip_eps,
                None,
                0.0,
                KlEstimator::K3,
            )
            .map_err(map_rl_err)?;

            if has_active {
                active_seqs += 1;
                total_loss_sum += res.total_loss;
                policy_loss_sum += res.policy_loss;
                kl_loss_sum += res.kl_loss;
                entropy_sum += res.entropy_bonus;
                clip_frac_sum += res.clip_fraction;
                approx_kl_sum += res.approx_kl;
                all_grads[offset..end].copy_from_slice(&res.log_prob_grads);
            }
            offset = end;
        }

        if active_seqs == 0 {
            *out_sum = SynopRlPolicyLossSummary::default();
        } else {
            let inv = 1.0 / (active_seqs as f64);
            *out_sum = SynopRlPolicyLossSummary {
                total_loss: total_loss_sum * inv,
                policy_loss: policy_loss_sum * inv,
                kl_loss: kl_loss_sum * inv,
                entropy_bonus: entropy_sum * inv,
                clip_fraction: clip_frac_sum * inv,
                approx_kl: approx_kl_sum * inv,
            };
            if active_seqs > 1 {
                for g in &mut all_grads {
                    *g = ((*g as f64) * inv) as f32;
                }
            }
        }

        write_optional_f32_slice(out_grad_new, &all_grads, "out_grad_new")?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::{SYNOP_ERR_NULL_POINTER, SYNOP_OK};
    use crate::rl::{SYNOP_RL_SCORING_BRIER, SYNOP_RL_SCORING_HYBRID, SYNOP_RL_SCORING_LOG};
    use core::ptr;

    #[test]
    fn rlcd_and_masked_surrogates_ffi_accuracy_and_null_guards() {
        let mut res = SynopRlCalibratedLossResult::default();
        assert_eq!(
            synop_rl_calibrated_decision_loss(
                ptr::null(),
                ptr::null(),
                3,
                1,
                SYNOP_RL_SCORING_BRIER,
                0.1,
                1.0,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut res,
            ),
            SYNOP_ERR_NULL_POINTER
        );

        let logits = [0.6, 1.4, -0.3];
        let ref_logits = [0.2, 0.5, 0.1];
        let mut probs = [0.0f64; 3];
        let mut grads = [0.0f64; 3];
        assert_eq!(
            synop_rl_calibrated_decision_loss(
                logits.as_ptr(),
                ref_logits.as_ptr(),
                3,
                1,
                SYNOP_RL_SCORING_HYBRID,
                0.2,
                1.2,
                probs.as_mut_ptr(),
                grads.as_mut_ptr(),
                &mut res,
            ),
            SYNOP_OK
        );
        assert_eq!(res.predicted_class, 1);
        assert_eq!(res.is_correct, 1);
        assert!(res.kl_anchor > 0.0);

        // Central finite-difference verification on analytical d_logits
        let eps = 1e-6;
        for i in 0..3 {
            let mut lp = logits;
            let mut lm = logits;
            lp[i] += eps;
            lm[i] -= eps;
            let mut rp = SynopRlCalibratedLossResult::default();
            let mut rm = SynopRlCalibratedLossResult::default();
            assert_eq!(
                synop_rl_calibrated_decision_loss(
                    lp.as_ptr(),
                    ref_logits.as_ptr(),
                    3,
                    1,
                    SYNOP_RL_SCORING_HYBRID,
                    0.2,
                    1.2,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rp,
                ),
                SYNOP_OK
            );
            assert_eq!(
                synop_rl_calibrated_decision_loss(
                    lm.as_ptr(),
                    ref_logits.as_ptr(),
                    3,
                    1,
                    SYNOP_RL_SCORING_HYBRID,
                    0.2,
                    1.2,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    &mut rm,
                ),
                SYNOP_OK
            );
            let fd = (rp.total_loss - rm.total_loss) / (2.0 * eps);
            assert!((grads[i] - fd).abs() < 1e-7);
        }

        // RLCD reward
        let mut rew = 0.0f64;
        assert_eq!(
            synop_rl_rlcd_reward(probs.as_ptr(), 3, 1, SYNOP_RL_SCORING_LOG, &mut rew),
            SYNOP_OK
        );
        assert!((0.0..=1.0).contains(&rew));

        // Masked PPO, CISPO, GSPO
        let new_lp = [-0.8f32, -0.5, -1.1, -0.7, -0.4];
        let old_lp = [-0.9f32, -0.6, -1.0, -0.8, -0.5];
        let adv = [1.0f32, 0.5, -0.5, 1.2, -0.3];
        let mask = [0.0f32, 1.0, 1.0, 0.0, 1.0];
        let mut g_ppo = [0.0f32; 5];
        let mut s_ppo = SynopRlPolicyLossSummary::default();
        assert_eq!(
            synop_rl_ppo_clip_loss_masked(
                new_lp.as_ptr(),
                old_lp.as_ptr(),
                adv.as_ptr(),
                mask.as_ptr(),
                5,
                0.2,
                g_ppo.as_mut_ptr(),
                &mut s_ppo,
            ),
            SYNOP_OK
        );
        assert_eq!(g_ppo[0], 0.0);
        assert_eq!(g_ppo[3], 0.0);
        assert!(g_ppo[1] != 0.0);

        let mut g_cispo = [0.0f32; 5];
        let mut s_cispo = SynopRlPolicyLossSummary::default();
        assert_eq!(
            synop_rl_cispo_loss_masked(
                new_lp.as_ptr(),
                old_lp.as_ptr(),
                adv.as_ptr(),
                mask.as_ptr(),
                5,
                0.2,
                0.28,
                g_cispo.as_mut_ptr(),
                &mut s_cispo,
            ),
            SYNOP_OK
        );
        assert_eq!(g_cispo[0], 0.0);
        assert_eq!(g_cispo[3], 0.0);

        let seq_lens = [3usize, 2];
        let mut g_gspo = [0.0f32; 5];
        let mut s_gspo = SynopRlPolicyLossSummary::default();
        assert_eq!(
            synop_rl_gspo_loss_masked(
                new_lp.as_ptr(),
                old_lp.as_ptr(),
                adv.as_ptr(),
                mask.as_ptr(),
                seq_lens.as_ptr(),
                2,
                0.2,
                g_gspo.as_mut_ptr(),
                &mut s_gspo,
            ),
            SYNOP_OK
        );
        assert_eq!(g_gspo[0], 0.0);
        assert_eq!(g_gspo[3], 0.0);
        assert!(s_gspo.total_loss.is_finite());
    }
}
