use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};

/// NumericFirewall: validates that every `f32` element in `xs` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_f32(name: &str, xs: &[f32]) -> FrameworkResult<()> {
    synop_dtype::validate_slice_f32(xs).map_err(|(idx, err)| {
        FrameworkError::NumericalError(format!("non-finite {name} at index {idx}: {err}"))
    })
}

/// NumericFirewall: validates that a scalar `f32` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_scalar(name: &str, v: f32) -> FrameworkResult<f32> {
    if !v.is_finite() {
        return Err(FrameworkError::NumericalError(format!(
            "non-finite {name}: {v}"
        )));
    }
    Ok(v)
}

/// NumericFirewall: validates that a scalar `f64` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_f64(name: &str, v: f64) -> FrameworkResult<f64> {
    if !v.is_finite() {
        return Err(FrameworkError::NumericalError(format!(
            "non-finite {name}: {v}"
        )));
    }
    Ok(v)
}

/// NumericFirewall: validates that every `f64` element in `xs` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_f64_slice(name: &str, xs: &[f64]) -> FrameworkResult<()> {
    synop_dtype::validate_slice_f64(xs).map_err(|(idx, err)| {
        FrameworkError::NumericalError(format!("non-finite {name} at index {idx}: {err}"))
    })
}

/// NumericFirewall: validates that every metric scalar recorded in `metrics` is finite (no NaN/Inf).
#[inline]
pub fn ensure_finite_metrics(context: &str, metrics: &MetricMap) -> FrameworkResult<()> {
    for (k, &v) in &metrics.scalars {
        if !v.is_finite() {
            return Err(FrameworkError::NumericalError(format!(
                "{context}: non-finite metric '{k}': {v}"
            )));
        }
    }
    Ok(())
}

#[inline]
pub(super) fn validate_policy_loss_output(ctx: &str, out: PolicyLossOutput) -> FrameworkResult<PolicyLossOutput> {
    ensure_finite_f64(&format!("{ctx}::total_loss"), out.total_loss)?;
    ensure_finite_f64(&format!("{ctx}::policy_loss"), out.policy_loss)?;
    ensure_finite_f64(&format!("{ctx}::kl_loss"), out.kl_loss)?;
    ensure_finite_f64(&format!("{ctx}::entropy_bonus"), out.entropy_bonus)?;
    ensure_finite_f64(&format!("{ctx}::clip_fraction"), out.clip_fraction)?;
    ensure_finite_f64(&format!("{ctx}::approx_kl"), out.approx_kl)?;
    ensure_finite_f32(&format!("{ctx}::log_prob_grads"), &out.log_prob_grads)?;
    Ok(out)
}

#[inline]
pub(super) fn log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        -((-x).exp().ln_1p())
    } else {
        x - (x.exp().ln_1p())
    }
}

#[inline]
pub(super) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub(super) fn clamped_exp(x: f64) -> f64 {
    x.clamp(-20.0, 20.0).exp()
}

/// Schulman KL divergence estimator variants between policy `pi` and reference `pi_ref`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KlEstimator {
    /// `k1 = log_pi - log_ref` (unbiased, can be negative per-sample).
    K1,
    /// `k2 = 0.5 * (log_pi - log_ref)^2` (low-variance quadratic approximation).
    K2,
    /// `k3 = exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0` (non-negative, low-variance).
    #[default]
    K3,
}

#[inline]
pub fn kl_divergence(log_pi: f64, log_ref: f64, kind: KlEstimator) -> f64 {
    let diff = log_ref - log_pi;
    match kind {
        KlEstimator::K1 => -diff,
        KlEstimator::K2 => 0.5 * diff * diff,
        KlEstimator::K3 => clamped_exp(diff) - diff - 1.0,
    }
}

/// Output of clipped surrogate policy loss (PPO, GRPO, Flow-GRPO, DDPO).
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyLossOutput {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub kl_loss: f64,
    pub entropy_bonus: f64,
    pub clip_fraction: f64,
    pub approx_kl: f64,
    /// Analytical per-element gradient `d(total_loss) / d(new_log_prob)`.
    pub log_prob_grads: Vec<f32>,
}

/// PPO clipped surrogate policy objective with optional entropy bonus and KL penalty.
#[allow(clippy::too_many_arguments)]
pub fn ppo_clip_loss(
    new_log_probs: &[f32],
    old_log_probs: &[f32],
    advantages: &[f32],
    clip_low: f64,
    clip_high: f64,
    entropy_coef: f64,
    ref_log_probs: Option<&[f32]>,
    kl_coef: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    let n = new_log_probs.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("ppo_clip_loss"));
    }
    if old_log_probs.len() != n || advantages.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all slices length {n}"),
            actual: format!(
                "old={}, adv={}",
                old_log_probs.len(),
                advantages.len()
            ),
        });
    }
    if let Some(ref_lp) = ref_log_probs {
        if ref_lp.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("ref_log_probs length {n}"),
                actual: format!("{}", ref_lp.len()),
            });
        }
        ensure_finite_f32("ppo_clip_loss::ref_log_probs", ref_lp)?;
    }
    ensure_finite_f32("ppo_clip_loss::new_log_probs", new_log_probs)?;
    ensure_finite_f32("ppo_clip_loss::old_log_probs", old_log_probs)?;
    ensure_finite_f32("ppo_clip_loss::advantages", advantages)?;
    ensure_finite_f64("ppo_clip_loss::clip_low", clip_low)?;
    ensure_finite_f64("ppo_clip_loss::clip_high", clip_high)?;
    ensure_finite_f64("ppo_clip_loss::entropy_coef", entropy_coef)?;
    ensure_finite_f64("ppo_clip_loss::kl_coef", kl_coef)?;

    let inv_n = 1.0 / (n as f64);
    let mut pol_sum = 0.0;
    let mut kl_sum = 0.0;
    let mut approx_kl_sum = 0.0;
    let mut ent_sum = 0.0;
    let mut clipped_count = 0usize;
    let mut grads = vec![0.0f32; n];

    for i in 0..n {
        let lp_new = new_log_probs[i] as f64;
        let lp_old = old_log_probs[i] as f64;
        let adv = advantages[i] as f64;
        let log_ratio = (lp_new - lp_old).clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        let clipped_ratio = ratio.clamp(1.0 - clip_low, 1.0 + clip_high);

        let surr1 = ratio * adv;
        let surr2 = clipped_ratio * adv;
        let use_clipped = surr2 < surr1;
        if (ratio - clipped_ratio).abs() > 1e-12 {
            clipped_count += 1;
        }
        pol_sum += -surr1.min(surr2);

        // d(-min(r*A, clip(r)*A)) / d(log_pi) = -r * A when unclipped, else 0.
        let mut g = if use_clipped { 0.0 } else { -ratio * adv };

        // Approximate entropy proxy `-log_pi` (sample Monte-Carlo entropy estimate).
        let ent = -lp_new;
        ent_sum += ent;
        g += entropy_coef; // d(-entropy_coef * (-log_pi)) / d(log_pi) = +entropy_coef

        approx_kl_sum += (ratio - 1.0) - log_ratio;

        if let Some(ref_lp) = ref_log_probs {
            let lref = ref_lp[i] as f64;
            let kl = kl_divergence(lp_new, lref, kl_kind);
            kl_sum += kl;
            let dkl_dlpi = match kl_kind {
                KlEstimator::K1 => 1.0,
                KlEstimator::K2 => lp_new - lref,
                KlEstimator::K3 => 1.0 - clamped_exp(lref - lp_new),
            };
            g += kl_coef * dkl_dlpi;
        }

        grads[i] = (g * inv_n) as f32;
    }

    let policy_loss = pol_sum * inv_n;
    let kl_loss = kl_sum * inv_n;
    let entropy_bonus = ent_sum * inv_n;
    let total_loss = policy_loss + kl_coef * kl_loss - entropy_coef * entropy_bonus;

    validate_policy_loss_output(
        "ppo_clip_loss",
        PolicyLossOutput {
            total_loss,
            policy_loss,
            kl_loss,
            entropy_bonus,
            clip_fraction: (clipped_count as f64) * inv_n,
            approx_kl: approx_kl_sum * inv_n,
            log_prob_grads: grads,
        },
    )
}

/// GRPO / Dr.GRPO per-token clipped surrogate loss with reference KL penalty.
#[allow(clippy::too_many_arguments)]
pub fn grpo_loss(
    new_log_probs: &[f32],
    old_log_probs: &[f32],
    ref_log_probs: Option<&[f32]>,
    advantages: &[f32],
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    ppo_clip_loss(
        new_log_probs,
        old_log_probs,
        advantages,
        clip_low,
        clip_high,
        0.0,
        ref_log_probs,
        kl_beta,
        kl_kind,
    )
}

/// Completion-only masked cross-entropy loss for SFT (input: per-token target log-probs).
pub fn sft_masked_ce_loss(
    token_log_probs: &[f32],
    loss_mask: &[bool],
) -> FrameworkResult<(f64, Vec<f32>)> {
    if token_log_probs.len() != loss_mask.len() {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{} mask entries", token_log_probs.len()),
            actual: format!("{} mask entries", loss_mask.len()),
        });
    }
    let active = loss_mask.iter().filter(|&&m| m).count();
    if active == 0 {
        return Err(FrameworkError::EmptyBatch("sft_masked_ce_loss (0 masked tokens)"));
    }
    ensure_finite_f32("sft_masked_ce_loss::token_log_probs", token_log_probs)?;
    let inv = 1.0 / (active as f64);
    let mut sum = 0.0;
    let mut grads = vec![0.0f32; token_log_probs.len()];
    for (i, (&lp, &mask)) in token_log_probs.iter().zip(loss_mask.iter()).enumerate() {
        if mask {
            sum += -(lp as f64);
            grads[i] = (-inv) as f32;
        }
    }
    let loss = ensure_finite_f64("sft_masked_ce_loss::loss", sum * inv)?;
    ensure_finite_f32("sft_masked_ce_loss::grads", &grads)?;
    Ok((loss, grads))
}
