use crate::core::config::{FrameworkError, FrameworkResult};

use super::policy::{
    ensure_finite_f32, ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_scalar,
    grpo_loss, validate_policy_loss_output, KlEstimator, PolicyLossOutput,
};

/// Video temporal consistency & anti-flicker regularization over frame latents `[T][D]`:
/// `first_order_weight * mean(||z_{t+1} - z_t||^2) + flicker_weight * mean(||z_{t+1} - 2 z_t + z_{t-1}||^2)`.
pub fn video_temporal_consistency_loss(
    frame_latents: &[Vec<f32>],
    first_order_weight: f64,
    flicker_weight: f64,
) -> FrameworkResult<f64> {
    ensure_finite_f64(
        "video_temporal_consistency_loss::first_order_weight",
        first_order_weight,
    )?;
    ensure_finite_f64(
        "video_temporal_consistency_loss::flicker_weight",
        flicker_weight,
    )?;
    for f in frame_latents {
        ensure_finite_f32("video_temporal_consistency_loss::frame_latents", f)?;
    }
    let t = frame_latents.len();
    if t < 2 {
        return Ok(0.0);
    }
    let d = frame_latents[0].len();
    if d == 0 {
        return Ok(0.0);
    }
    for f in frame_latents {
        if f.len() != d {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("all frames dim {d}"),
                actual: format!("{}", f.len()),
            });
        }
    }

    let mut first_sum = 0.0;
    for k in 0..(t - 1) {
        let mut s = 0.0;
        for j in 0..d {
            let diff = (frame_latents[k + 1][j] as f64) - (frame_latents[k][j] as f64);
            s += diff * diff;
        }
        first_sum += s / (d as f64);
    }
    let first_mean = first_sum / ((t - 1) as f64);

    let mut flicker_mean = 0.0;
    if t >= 3 {
        let mut second_sum = 0.0;
        for k in 1..(t - 1) {
            let mut s = 0.0;
            for j in 0..d {
                let acc = (frame_latents[k + 1][j] as f64)
                    - 2.0 * (frame_latents[k][j] as f64)
                    + (frame_latents[k - 1][j] as f64);
                s += acc * acc;
            }
            second_sum += s / (d as f64);
        }
        flicker_mean = second_sum / ((t - 2) as f64);
    }

    ensure_finite_f64(
        "video_temporal_consistency_loss::loss",
        first_order_weight * first_mean + flicker_weight * flicker_mean,
    )
}

/// Multi-codebook RVQ + Text GRPO loss for Audio Language Models (Speech Codec-LM / Omni).
///
/// Applies distinct weights to the text stream (`text_weight`) and each RVQ codebook layer
/// (`codebook_weights`, e.g. higher weight on semantic codebook 0 and decaying weights on
/// acoustic codebooks `1..Q-1`). Returns total loss, KL, clip fraction, and flattened
/// `[text..., cb0..., cb1..., ...]` gradients.
#[allow(clippy::too_many_arguments)]
pub fn rvq_multi_codebook_grpo_loss(
    new_text_lp: &[f32],
    old_text_lp: &[f32],
    ref_text_lp: Option<&[f32]>,
    new_cb_lps: &[Vec<f32>],
    old_cb_lps: &[Vec<f32>],
    ref_cb_lps: Option<&[Vec<f32>]>,
    text_weight: f64,
    codebook_weights: &[f64],
    advantage: f32,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    if new_cb_lps.len() != old_cb_lps.len() {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{} RVQ codebooks", old_cb_lps.len()),
            actual: format!("{} RVQ codebooks", new_cb_lps.len()),
        });
    }
    ensure_finite_f64("rvq_multi_codebook_grpo_loss::text_weight", text_weight)?;
    ensure_finite_f64_slice(
        "rvq_multi_codebook_grpo_loss::codebook_weights",
        codebook_weights,
    )?;
    ensure_finite_scalar("rvq_multi_codebook_grpo_loss::advantage", advantage)?;
    ensure_finite_f64("rvq_multi_codebook_grpo_loss::clip_low", clip_low)?;
    ensure_finite_f64("rvq_multi_codebook_grpo_loss::clip_high", clip_high)?;
    ensure_finite_f64("rvq_multi_codebook_grpo_loss::kl_beta", kl_beta)?;
    ensure_finite_f32("rvq_multi_codebook_grpo_loss::new_text_lp", new_text_lp)?;
    ensure_finite_f32("rvq_multi_codebook_grpo_loss::old_text_lp", old_text_lp)?;
    if let Some(rt) = ref_text_lp {
        ensure_finite_f32("rvq_multi_codebook_grpo_loss::ref_text_lp", rt)?;
    }
    for q in 0..new_cb_lps.len() {
        ensure_finite_f32("rvq_multi_codebook_grpo_loss::new_cb_lps", &new_cb_lps[q])?;
        ensure_finite_f32("rvq_multi_codebook_grpo_loss::old_cb_lps", &old_cb_lps[q])?;
        if let Some(rc) = ref_cb_lps.and_then(|r| r.get(q)) {
            ensure_finite_f32("rvq_multi_codebook_grpo_loss::ref_cb_lps", rc)?;
        }
    }

    let mut total_weight = 0.0;
    let mut total_loss = 0.0;
    let mut policy_loss = 0.0;
    let mut kl_loss = 0.0;
    let mut clip_acc = 0.0;
    let mut approx_kl_acc = 0.0;
    let mut flat_grads = Vec::new();

    if !new_text_lp.is_empty() && text_weight > 0.0 {
        let adv = vec![advantage; new_text_lp.len()];
        let out = grpo_loss(
            new_text_lp,
            old_text_lp,
            ref_text_lp,
            &adv,
            clip_low,
            clip_high,
            kl_beta,
            kl_kind,
        )?;
        total_weight += text_weight;
        total_loss += text_weight * out.total_loss;
        policy_loss += text_weight * out.policy_loss;
        kl_loss += text_weight * out.kl_loss;
        clip_acc += text_weight * out.clip_fraction;
        approx_kl_acc += text_weight * out.approx_kl;
        flat_grads.extend(out.log_prob_grads.into_iter().map(|g| g * (text_weight as f32)));
    } else {
        flat_grads.extend(vec![0.0f32; new_text_lp.len()]);
    }

    for q in 0..new_cb_lps.len() {
        let wq = codebook_weights.get(q).copied().unwrap_or(1.0).max(0.0);
        if new_cb_lps[q].is_empty() || wq == 0.0 {
            flat_grads.extend(vec![0.0f32; new_cb_lps[q].len()]);
            continue;
        }
        let adv = vec![advantage; new_cb_lps[q].len()];
        let ref_q = ref_cb_lps.and_then(|r| r.get(q)).map(Vec::as_slice);
        let out = grpo_loss(
            &new_cb_lps[q],
            &old_cb_lps[q],
            ref_q,
            &adv,
            clip_low,
            clip_high,
            kl_beta,
            kl_kind,
        )?;
        total_weight += wq;
        total_loss += wq * out.total_loss;
        policy_loss += wq * out.policy_loss;
        kl_loss += wq * out.kl_loss;
        clip_acc += wq * out.clip_fraction;
        approx_kl_acc += wq * out.approx_kl;
        flat_grads.extend(out.log_prob_grads.into_iter().map(|g| g * (wq as f32)));
    }

    if total_weight <= 0.0 {
        return Err(FrameworkError::EmptyBatch("rvq_multi_codebook_grpo_loss"));
    }
    let inv_w = 1.0 / total_weight;
    for g in &mut flat_grads {
        *g *= inv_w as f32;
    }

    validate_policy_loss_output(
        "rvq_multi_codebook_grpo_loss",
        PolicyLossOutput {
            total_loss: total_loss * inv_w,
            policy_loss: policy_loss * inv_w,
            kl_loss: kl_loss * inv_w,
            entropy_bonus: 0.0,
            clip_fraction: clip_acc * inv_w,
            approx_kl: approx_kl_acc * inv_w,
            log_prob_grads: flat_grads,
        },
    )
}

/// Duplex audio-text alignment regularization penalty (penalizes speech-rate drift
/// outside expected `[min_frames_per_tok, max_frames_per_tok]` ratio across alignment spans).
pub fn audio_text_alignment_loss(
    spans: &[crate::rl::space::AlignmentSpan],
    min_frames_per_tok: f64,
    max_frames_per_tok: f64,
) -> f64 {
    if spans.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    for sp in spans {
        let tok_len = sp.text_end.saturating_sub(sp.text_start).max(1) as f64;
        let aud_len = sp.audio_frame_end.saturating_sub(sp.audio_frame_start) as f64;
        let ratio = aud_len / tok_len;
        if ratio < min_frames_per_tok {
            let d = min_frames_per_tok - ratio;
            sum += d * d;
        } else if ratio > max_frames_per_tok {
            let d = ratio - max_frames_per_tok;
            sum += d * d;
        }
    }
    sum / (spans.len() as f64)
}

/// DreamerV3 `symlog(x) = sign(x) * ln(|x| + 1)` for scale-invariant rewards/values.
#[inline]
pub fn symlog(x: f64) -> f64 {
    x.signum() * x.abs().ln_1p()
}

/// Inverse of `symlog`: `symexp(x) = sign(x) * (exp(|x|) - 1)`.
#[inline]
pub fn symexp(x: f64) -> f64 {
    x.signum() * (x.abs().clamp(0.0, 20.0).exp_m1())
}

/// DreamerV3 / Dyna lambda-return calculation over imagined trajectories:
/// `R_t^lambda = r_t + gamma * c_t * ((1 - lambda) * V_{t+1} + lambda * R_{t+1}^lambda)`.
pub fn dreamer_lambda_returns(
    rewards: &[f32],
    values: &[f32],
    continues: &[f32],
    gamma: f64,
    lambda: f64,
) -> FrameworkResult<Vec<f32>> {
    let h = rewards.len();
    if h == 0 {
        return Err(FrameworkError::EmptyBatch("dreamer_lambda_returns"));
    }
    if values.len() != h || continues.len() != h {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all slices length {h}"),
            actual: format!("values={}, continues={}", values.len(), continues.len()),
        });
    }
    ensure_finite_f32("dreamer_lambda_returns::rewards", rewards)?;
    ensure_finite_f32("dreamer_lambda_returns::values", values)?;
    ensure_finite_f32("dreamer_lambda_returns::continues", continues)?;
    ensure_finite_f64("dreamer_lambda_returns::gamma", gamma)?;
    ensure_finite_f64("dreamer_lambda_returns::lambda", lambda)?;
    let mut returns = vec![0.0f32; h];
    let mut next_ret = values[h - 1] as f64;
    for t in (0..h).rev() {
        let c = (continues[t] as f64).clamp(0.0, 1.0);
        let next_v = if t + 1 < h { values[t + 1] as f64 } else { next_ret };
        let ret = (rewards[t] as f64)
            + gamma * c * ((1.0 - lambda) * next_v + lambda * next_ret);
        returns[t] = ret as f32;
        next_ret = ret;
    }
    ensure_finite_f32("dreamer_lambda_returns::returns", &returns)?;
    Ok(returns)
}

/// DreamerV3 free-bits balanced KL dynamics loss between posterior and prior categorical
/// log-probabilities: `max(free_bits, KL(post || prior))`.
pub fn world_dynamics_kl_loss(
    post_log_probs: &[f32],
    prior_log_probs: &[f32],
    free_bits: f64,
) -> FrameworkResult<f64> {
    let n = post_log_probs.len();
    if n == 0 || prior_log_probs.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("non-empty equal posterior/prior slices (post={n})"),
            actual: format!("prior={}", prior_log_probs.len()),
        });
    }
    ensure_finite_f32("world_dynamics_kl_loss::post_log_probs", post_log_probs)?;
    ensure_finite_f32("world_dynamics_kl_loss::prior_log_probs", prior_log_probs)?;
    ensure_finite_f64("world_dynamics_kl_loss::free_bits", free_bits)?;
    let mut kl = 0.0;
    for (&lp_post, &lp_prior) in post_log_probs.iter().zip(prior_log_probs.iter()) {
        let p = (lp_post as f64).clamp(-30.0, 0.0).exp();
        kl += p * ((lp_post as f64) - (lp_prior as f64));
    }
    ensure_finite_f64("world_dynamics_kl_loss::loss", kl.max(free_bits))
}
