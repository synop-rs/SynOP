use core::ptr::NonNull;
use synop_framework::rl::{AlignmentSpan, cql_conservative_penalty, ddpo_flow_grpo_loss, double_dqn_huber_loss, dreamer_lambda_returns, iql_expectile_loss, rvq_multi_codebook_grpo_loss, sac_actor_loss, sac_alpha_loss, sac_critic_loss, td3_actor_loss, world_dynamics_kl_loss};
use synop_framework::distill::{audio_text_alignment_loss, refl_direct_reward_loss, video_temporal_consistency_loss};
use synop_framework::alignment::diffusion_dpo_loss;
use synop_math::{symexp, symlog};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SynopRlAlignmentSpan, SynopRlDiffusionDpoSummary, SynopRlPolicyLossSummary,
    SynopRlSacAlphaSummary, map_rl_err, optional_f32_slice, parse_kl_kind, policy_to_summary,
    write_optional_f32_slice,
};

// ============================================================================
// 5. Image / Video Diffusion & Flow RL + Audio LM RL
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_ddpo_flow_grpo_loss(
    new_step_log_probs: *const f32,
    old_step_log_probs: *const f32,
    ref_step_log_probs: *const f32,
    step_weights: *const f32,
    len: usize,
    advantage: f32,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: u32,
    out_summary: *mut SynopRlPolicyLossSummary,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let nlp = require_slice(new_step_log_probs, len, "new_step_log_probs")?;
        let olp = require_slice(old_step_log_probs, len, "old_step_log_probs")?;
        let rlp = optional_f32_slice(ref_step_log_probs, len, "ref_step_log_probs")?;
        let sw = optional_f32_slice(step_weights, len, "step_weights")?;
        let kl = parse_kl_kind(kl_kind)?;
        let res = ddpo_flow_grpo_loss(
            nlp, olp, rlp, sw, advantage, clip_low, clip_high, kl_beta, kl,
        )
        .map_err(map_rl_err)?;
        *out_sum = policy_to_summary(&res);
        write_optional_f32_slice(out_grads, &res.log_prob_grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_diffusion_dpo_loss(
    model_pred_w: *const f32,
    target_w: *const f32,
    ref_pred_w: *const f32,
    model_pred_l: *const f32,
    target_l: *const f32,
    ref_pred_l: *const f32,
    len: usize,
    beta: f64,
    out_summary: *mut SynopRlDiffusionDpoSummary,
    out_winner_grads: *mut f32,
    out_loser_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let mpw = require_slice(model_pred_w, len, "model_pred_w")?;
        let tw = require_slice(target_w, len, "target_w")?;
        let rpw = require_slice(ref_pred_w, len, "ref_pred_w")?;
        let mpl = require_slice(model_pred_l, len, "model_pred_l")?;
        let tl = require_slice(target_l, len, "target_l")?;
        let rpl = require_slice(ref_pred_l, len, "ref_pred_l")?;
        let (loss, implicit_margin, wg, lg) =
            diffusion_dpo_loss(mpw, tw, rpw, mpl, tl, rpl, beta).map_err(map_rl_err)?;
        *out_sum = SynopRlDiffusionDpoSummary {
            loss,
            implicit_margin,
        };
        write_optional_f32_slice(out_winner_grads, &wg, "out_winner_grads")?;
        write_optional_f32_slice(out_loser_grads, &lg, "out_loser_grads")?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_refl_direct_reward_loss(
    reward_score: f32,
    reward_scale: f64,
    model_pred: *const f32,
    anchor_pred: *const f32,
    len: usize,
    anchor_weight: f64,
    out_loss: *mut f64,
    out_grads: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let mp = require_slice(model_pred, len, "model_pred")?;
        let ap = optional_f32_slice(anchor_pred, len, "anchor_pred")?;
        let (loss, grads) =
            refl_direct_reward_loss(reward_score, reward_scale, mp, ap, anchor_weight)
                .map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_grads, &grads, "out_grads")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_video_temporal_consistency_loss(
    flat_frame_latents: *const f32,
    num_frames: usize,
    frame_dim: usize,
    first_order_weight: f64,
    flicker_weight: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let total = num_frames
            .checked_mul(frame_dim)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "num_frames * frame_dim overflow".to_string()))?;
        let flat = require_slice(flat_frame_latents, total, "flat_frame_latents")?;
        let mut frames = Vec::with_capacity(num_frames);
        for f in 0..num_frames {
            let start = f * frame_dim;
            frames.push(flat[start..start + frame_dim].to_vec());
        }
        *out_l = video_temporal_consistency_loss(&frames, first_order_weight, flicker_weight)
            .map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_rvq_multi_codebook_grpo_loss(
    new_text_lp: *const f32,
    old_text_lp: *const f32,
    ref_text_lp: *const f32,
    text_len: usize,
    new_cb_flat: *const f32,
    old_cb_flat: *const f32,
    ref_cb_flat: *const f32,
    cb_lens: *const usize,
    num_codebooks: usize,
    text_weight: f64,
    codebook_weights: *const f64,
    advantage: f32,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: u32,
    out_summary: *mut SynopRlPolicyLossSummary,
    out_grads: *mut f32,
    out_grads_cap: usize,
    out_grads_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let nt = require_slice(new_text_lp, text_len, "new_text_lp")?;
        let ot = require_slice(old_text_lp, text_len, "old_text_lp")?;
        let rt = optional_f32_slice(ref_text_lp, text_len, "ref_text_lp")?;
        let lens = require_slice(cb_lens, num_codebooks, "cb_lens")?;
        let cb_w = require_slice(codebook_weights, num_codebooks, "codebook_weights")?;
        let cb_total: usize = lens
            .iter()
            .try_fold(0usize, |acc, &l| acc.checked_add(l))
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "codebook lengths overflow".to_string()))?;
        let ncb_flat = require_slice(new_cb_flat, cb_total, "new_cb_flat")?;
        let ocb_flat = require_slice(old_cb_flat, cb_total, "old_cb_flat")?;
        let rcb_flat = optional_f32_slice(ref_cb_flat, cb_total, "ref_cb_flat")?;

        let mut ncb = Vec::with_capacity(num_codebooks);
        let mut ocb = Vec::with_capacity(num_codebooks);
        let mut rcb = rcb_flat.map(|_| Vec::with_capacity(num_codebooks));
        let mut offset = 0usize;
        for &l in lens {
            ncb.push(ncb_flat[offset..offset + l].to_vec());
            ocb.push(ocb_flat[offset..offset + l].to_vec());
            if let (Some(rf), Some(rv)) = (rcb_flat, rcb.as_mut()) {
                rv.push(rf[offset..offset + l].to_vec());
            }
            offset += l;
        }

        let kl = parse_kl_kind(kl_kind)?;
        let res = rvq_multi_codebook_grpo_loss(
            nt,
            ot,
            rt,
            &ncb,
            &ocb,
            rcb.as_deref(),
            text_weight,
            cb_w,
            advantage,
            clip_low,
            clip_high,
            kl_beta,
            kl,
        )
        .map_err(map_rl_err)?;
        *out_sum = policy_to_summary(&res);
        if let Some(ol) = NonNull::new(out_grads_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = res.log_prob_grads.len();
            }
        }
        if !out_grads.is_null() {
            if out_grads_cap < res.log_prob_grads.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "out_grads_cap {out_grads_cap} < required {}",
                        res.log_prob_grads.len()
                    ),
                ));
            }
            let dst = require_slice_mut(out_grads, res.log_prob_grads.len(), "out_grads")?;
            dst.copy_from_slice(&res.log_prob_grads);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_audio_text_alignment_loss(
    spans: *const SynopRlAlignmentSpan,
    span_count: usize,
    min_frames_per_tok: f64,
    max_frames_per_tok: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        if !min_frames_per_tok.is_finite() || !max_frames_per_tok.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "non-finite frames_per_tok bounds".to_string(),
            ));
        }
        let raw = require_slice(spans, span_count, "spans")?;
        let rs: Vec<AlignmentSpan> = raw
            .iter()
            .map(|s| AlignmentSpan {
                text_start: s.text_start as usize,
                text_end: s.text_end as usize,
                audio_frame_start: s.audio_frame_start as usize,
                audio_frame_end: s.audio_frame_end as usize,
            })
            .collect();
        *out_l = audio_text_alignment_loss(&rs, min_frames_per_tok, max_frames_per_tok);
        Ok(())
    })
}

// ============================================================================
// 6. Classic Control / Offline / World Model (DreamerV3) RL
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_rl_sac_critic_loss(
    q_pred: *const f32,
    q_target: *const f32,
    is_weights: *const f32,
    len: usize,
    out_loss: *mut f64,
    out_td_errors: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let qp = require_slice(q_pred, len, "q_pred")?;
        let qt = require_slice(q_target, len, "q_target")?;
        let iw = optional_f32_slice(is_weights, len, "is_weights")?;
        let (loss, td) = sac_critic_loss(qp, qt, iw).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_td_errors, &td, "out_td_errors")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sac_actor_loss(
    log_probs: *const f32,
    min_q_values: *const f32,
    len: usize,
    alpha: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let lp = require_slice(log_probs, len, "log_probs")?;
        let mq = require_slice(min_q_values, len, "min_q_values")?;
        *out_l = sac_actor_loss(lp, mq, alpha).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_sac_alpha_loss(
    log_alpha: f64,
    log_probs: *const f32,
    len: usize,
    target_entropy: f64,
    out_summary: *mut SynopRlSacAlphaSummary,
) -> SynopStatus {
    ffi_guard(|| {
        let out_sum = require_non_null_mut(out_summary, "out_summary")?;
        let lp = require_slice(log_probs, len, "log_probs")?;
        let (loss, grad_log_alpha) =
            sac_alpha_loss(log_alpha, lp, target_entropy).map_err(map_rl_err)?;
        *out_sum = SynopRlSacAlphaSummary {
            loss,
            grad_log_alpha,
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_td3_actor_loss(
    q1_values: *const f32,
    len: usize,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let q1 = require_slice(q1_values, len, "q1_values")?;
        *out_l = td3_actor_loss(q1).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_double_dqn_huber_loss(
    q_taken: *const f32,
    targets: *const f32,
    is_weights: *const f32,
    len: usize,
    delta: f64,
    out_loss: *mut f64,
    out_td_errors: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let qt = require_slice(q_taken, len, "q_taken")?;
        let tgt = require_slice(targets, len, "targets")?;
        let iw = optional_f32_slice(is_weights, len, "is_weights")?;
        let (loss, td) = double_dqn_huber_loss(qt, tgt, delta, iw).map_err(map_rl_err)?;
        *out_l = loss;
        write_optional_f32_slice(out_td_errors, &td, "out_td_errors")?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_cql_conservative_penalty(
    flat_q_all_actions: *const f32,
    num_samples: usize,
    num_actions: usize,
    q_dataset: *const f32,
    cql_alpha: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let total = num_samples.checked_mul(num_actions).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "num_samples * num_actions overflow".to_string(),
            )
        })?;
        let flat = require_slice(flat_q_all_actions, total, "flat_q_all_actions")?;
        let qd = require_slice(q_dataset, num_samples, "q_dataset")?;
        let mut rows = Vec::with_capacity(num_samples);
        for i in 0..num_samples {
            let start = i * num_actions;
            rows.push(flat[start..start + num_actions].to_vec());
        }
        *out_l = cql_conservative_penalty(&rows, qd, cql_alpha).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_iql_expectile_loss(
    q_values: *const f32,
    v_values: *const f32,
    len: usize,
    tau: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let q = require_slice(q_values, len, "q_values")?;
        let v = require_slice(v_values, len, "v_values")?;
        *out_l = iql_expectile_loss(q, v, tau).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_dreamer_lambda_returns(
    rewards: *const f32,
    values: *const f32,
    continues: *const f32,
    len: usize,
    gamma: f64,
    gae_lambda: f64,
    out_returns: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let r = require_slice(rewards, len, "rewards")?;
        let v = require_slice(values, len, "values")?;
        let c = require_slice(continues, len, "continues")?;
        let out = require_slice_mut(out_returns, len, "out_returns")?;
        let ret = dreamer_lambda_returns(r, v, c, gamma, gae_lambda).map_err(map_rl_err)?;
        out.copy_from_slice(&ret);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_world_dynamics_kl_loss(
    post_log_probs: *const f32,
    prior_log_probs: *const f32,
    len: usize,
    free_bits: f64,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_l = require_non_null_mut(out_loss, "out_loss")?;
        let post = require_slice(post_log_probs, len, "post_log_probs")?;
        let prior = require_slice(prior_log_probs, len, "prior_log_probs")?;
        *out_l = world_dynamics_kl_loss(post, prior, free_bits).map_err(map_rl_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_rl_symlog(x: f64) -> f64 {
    symlog(x)
}

#[no_mangle]
pub extern "C" fn synop_rl_symexp(x: f64) -> f64 {
    symexp(x)
}

