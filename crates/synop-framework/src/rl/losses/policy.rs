use crate::core::config::{FrameworkError, FrameworkResult};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64};

#[inline]
pub(super) fn validate_policy_loss_output(
    ctx: &str,
    out: PolicyLossOutput,
) -> FrameworkResult<PolicyLossOutput> {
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

#[inline]
fn kl_grad_wrt_log_pi(log_pi: f64, log_ref: f64, kind: KlEstimator) -> f64 {
    match kind {
        KlEstimator::K1 => 1.0,
        KlEstimator::K2 => log_pi - log_ref,
        KlEstimator::K3 => 1.0 - clamped_exp(log_ref - log_pi),
    }
}

/// On-policy surrogate objective family for token and trajectory policy gradients.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurrogateObjective {
    /// Clipped token-level surrogate (PPO-Clip / GRPO / DAPO).
    #[default]
    PpoClip,
    /// Clipped Importance Sampling Policy Optimization (CISPO): clips only the
    /// detached importance weight so clipped tokens still preserve non-zero policy gradient.
    Cispo,
    /// Group Sequence Policy Optimization (GSPO): length-normalized sequence-level
    /// importance ratio over active tokens.
    Gspo,
}

/// Output of clipped surrogate policy loss (PPO, GRPO, CISPO, GSPO, Flow-GRPO, DDPO).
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

#[allow(clippy::too_many_arguments)]
fn validate_masked_inputs(
    ctx: &'static str,
    new_log_probs: &[f32],
    old_log_probs: &[f32],
    advantages: &[f32],
    loss_mask: Option<&[u8]>,
    clip_low: f64,
    clip_high: f64,
    entropy_coef: f64,
    ref_log_probs: Option<&[f32]>,
    kl_coef: f64,
) -> FrameworkResult<usize> {
    let n = new_log_probs.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch(ctx));
    }
    if old_log_probs.len() != n || advantages.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all slices length {n}"),
            actual: format!("old={}, adv={}", old_log_probs.len(), advantages.len()),
        });
    }
    if let Some(mask) = loss_mask {
        if mask.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("loss_mask length {n}"),
                actual: format!("{}", mask.len()),
            });
        }
    }
    if let Some(ref_lp) = ref_log_probs {
        if ref_lp.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("ref_log_probs length {n}"),
                actual: format!("{}", ref_lp.len()),
            });
        }
        ensure_finite_f32(&format!("{ctx}::ref_log_probs"), ref_lp)?;
    }
    ensure_finite_f32(&format!("{ctx}::new_log_probs"), new_log_probs)?;
    ensure_finite_f32(&format!("{ctx}::old_log_probs"), old_log_probs)?;
    ensure_finite_f32(&format!("{ctx}::advantages"), advantages)?;
    ensure_finite_f64(&format!("{ctx}::clip_low"), clip_low)?;
    ensure_finite_f64(&format!("{ctx}::clip_high"), clip_high)?;
    ensure_finite_f64(&format!("{ctx}::entropy_coef"), entropy_coef)?;
    ensure_finite_f64(&format!("{ctx}::kl_coef"), kl_coef)?;

    let active_count = match loss_mask {
        Some(mask) => mask.iter().filter(|&&m| m != 0).count(),
        None => n,
    };
    Ok(active_count)
}

#[inline]
fn zero_loss_output(n: usize) -> PolicyLossOutput {
    PolicyLossOutput {
        total_loss: 0.0,
        policy_loss: 0.0,
        kl_loss: 0.0,
        entropy_bonus: 0.0,
        clip_fraction: 0.0,
        approx_kl: 0.0,
        log_prob_grads: vec![0.0f32; n],
    }
}

/// Masked PPO clipped surrogate policy objective with optional entropy bonus and KL penalty.
///
/// Elements with `loss_mask[i] == 0` (e.g., environment/tool-response or prompt tokens)
/// contribute `0.0` to policy loss, KL, entropy, clip fraction, and receive exact `0.0`
/// gradient. If every element is masked, returns zero loss and zero gradients cleanly.
#[allow(clippy::too_many_arguments)]
pub fn ppo_clip_loss_masked(
    new_log_probs: &[f32],
    old_log_probs: &[f32],
    advantages: &[f32],
    loss_mask: Option<&[u8]>,
    clip_low: f64,
    clip_high: f64,
    entropy_coef: f64,
    ref_log_probs: Option<&[f32]>,
    kl_coef: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    let active_count = validate_masked_inputs(
        "ppo_clip_loss_masked",
        new_log_probs,
        old_log_probs,
        advantages,
        loss_mask,
        clip_low,
        clip_high,
        entropy_coef,
        ref_log_probs,
        kl_coef,
    )?;
    let n = new_log_probs.len();
    if active_count == 0 {
        return Ok(zero_loss_output(n));
    }

    let inv_active = 1.0 / (active_count as f64);
    let mut pol_sum = 0.0;
    let mut kl_sum = 0.0;
    let mut approx_kl_sum = 0.0;
    let mut ent_sum = 0.0;
    let mut clipped_count = 0usize;
    let mut grads = vec![0.0f32; n];

    for i in 0..n {
        if loss_mask.is_some_and(|m| m[i] == 0) {
            continue;
        }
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
            kl_sum += kl_divergence(lp_new, lref, kl_kind);
            g += kl_coef * kl_grad_wrt_log_pi(lp_new, lref, kl_kind);
        }

        grads[i] = (g * inv_active) as f32;
    }

    let policy_loss = pol_sum * inv_active;
    let kl_loss = kl_sum * inv_active;
    let entropy_bonus = ent_sum * inv_active;
    let total_loss = policy_loss + kl_coef * kl_loss - entropy_coef * entropy_bonus;

    validate_policy_loss_output(
        "ppo_clip_loss_masked",
        PolicyLossOutput {
            total_loss,
            policy_loss,
            kl_loss,
            entropy_bonus,
            clip_fraction: (clipped_count as f64) * inv_active,
            approx_kl: approx_kl_sum * inv_active,
            log_prob_grads: grads,
        },
    )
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
    ppo_clip_loss_masked(
        new_log_probs,
        old_log_probs,
        advantages,
        None,
        clip_low,
        clip_high,
        entropy_coef,
        ref_log_probs,
        kl_coef,
        kl_kind,
    )
}

/// Masked GRPO / Dr.GRPO per-token clipped surrogate loss with reference KL penalty.
#[allow(clippy::too_many_arguments)]
pub fn grpo_loss_masked(
    new_log_probs: &[f32],
    old_log_probs: &[f32],
    ref_log_probs: Option<&[f32]>,
    advantages: &[f32],
    loss_mask: Option<&[u8]>,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    ppo_clip_loss_masked(
        new_log_probs,
        old_log_probs,
        advantages,
        loss_mask,
        clip_low,
        clip_high,
        0.0,
        ref_log_probs,
        kl_beta,
        kl_kind,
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
    grpo_loss_masked(
        new_log_probs,
        old_log_probs,
        ref_log_probs,
        advantages,
        None,
        clip_low,
        clip_high,
        kl_beta,
        kl_kind,
    )
}

/// Masked CISPO (Clipped Importance Sampling Policy Optimization) surrogate loss.
///
/// Objective over active tokens:
/// `L_cispo = -mean_{active}[ sg(clip(r_t, 1 - clip_low, 1 + clip_high)) * A_t * log_pi_new_t ] + kl_coef * KL`.
///
/// Unlike PPO-Clip, clipping applies solely to the detached importance-sampling weight
/// so clipped tokens retain non-vanishing gradient `-clipped_ratio * A_t / |active|`.
/// Masked tokens (`loss_mask[t] == 0`) contribute `0.0` loss and exact `0.0` gradient.
#[allow(clippy::too_many_arguments)]
pub fn cispo_loss_masked(
    new_log_probs: &[f32],
    old_log_probs: &[f32],
    advantages: &[f32],
    loss_mask: Option<&[u8]>,
    clip_low: f64,
    clip_high: f64,
    ref_log_probs: Option<&[f32]>,
    kl_coef: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    let active_count = validate_masked_inputs(
        "cispo_loss_masked",
        new_log_probs,
        old_log_probs,
        advantages,
        loss_mask,
        clip_low,
        clip_high,
        0.0,
        ref_log_probs,
        kl_coef,
    )?;
    let n = new_log_probs.len();
    if active_count == 0 {
        return Ok(zero_loss_output(n));
    }

    let inv_active = 1.0 / (active_count as f64);
    let mut pol_sum = 0.0;
    let mut kl_sum = 0.0;
    let mut approx_kl_sum = 0.0;
    let mut ent_sum = 0.0;
    let mut clipped_count = 0usize;
    let mut grads = vec![0.0f32; n];

    for i in 0..n {
        if loss_mask.is_some_and(|m| m[i] == 0) {
            continue;
        }
        let lp_new = new_log_probs[i] as f64;
        let lp_old = old_log_probs[i] as f64;
        let adv = advantages[i] as f64;
        let log_ratio = (lp_new - lp_old).clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        let clipped_ratio = ratio.clamp(1.0 - clip_low, 1.0 + clip_high);

        if (ratio - clipped_ratio).abs() > 1e-12 {
            clipped_count += 1;
        }

        // Detached clipped IS weight multiplies advantage * log_pi_new.
        pol_sum += -clipped_ratio * adv * lp_new;
        let mut g = -clipped_ratio * adv;

        ent_sum += -lp_new;
        approx_kl_sum += (ratio - 1.0) - log_ratio;

        if let Some(ref_lp) = ref_log_probs {
            let lref = ref_lp[i] as f64;
            kl_sum += kl_divergence(lp_new, lref, kl_kind);
            g += kl_coef * kl_grad_wrt_log_pi(lp_new, lref, kl_kind);
        }

        grads[i] = (g * inv_active) as f32;
    }

    let policy_loss = pol_sum * inv_active;
    let kl_loss = kl_sum * inv_active;
    let entropy_bonus = ent_sum * inv_active;
    let total_loss = policy_loss + kl_coef * kl_loss;

    validate_policy_loss_output(
        "cispo_loss_masked",
        PolicyLossOutput {
            total_loss,
            policy_loss,
            kl_loss,
            entropy_bonus,
            clip_fraction: (clipped_count as f64) * inv_active,
            approx_kl: approx_kl_sum * inv_active,
            log_prob_grads: grads,
        },
    )
}

/// Masked GSPO (Group Sequence Policy Optimization) sequence-level surrogate loss.
///
/// Computes the length-normalized geometric importance ratio over active tokens:
/// - `mean_log_r = (1 / |active|) * sum_{t in active} (log_pi_new[t] - log_pi_old[t])`
/// - `s = exp(clamp(mean_log_r, -20, 20))`
/// - `A_seq = (1 / |active|) * sum_{t in active} advantages[t]`
/// - `surr = min(s * A_seq, clip(s, 1 - clip_low, 1 + clip_high) * A_seq)`
/// - `L_gspo = -surr + kl_coef * mean_{active}[KL(log_pi_new[t], log_pi_ref[t])]`
///
/// Exact analytical gradient per active token:
/// `(-s * A_seq * inv_active if unclipped else 0.0) + kl_coef * dKL_t * inv_active`.
/// Masked tokens (`loss_mask[t] == 0`) receive exact `0.0` gradient.
#[allow(clippy::too_many_arguments)]
pub fn gspo_loss_masked(
    new_log_probs: &[f32],
    old_log_probs: &[f32],
    advantages: &[f32],
    loss_mask: Option<&[u8]>,
    clip_low: f64,
    clip_high: f64,
    ref_log_probs: Option<&[f32]>,
    kl_coef: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    let active_count = validate_masked_inputs(
        "gspo_loss_masked",
        new_log_probs,
        old_log_probs,
        advantages,
        loss_mask,
        clip_low,
        clip_high,
        0.0,
        ref_log_probs,
        kl_coef,
    )?;
    let n = new_log_probs.len();
    if active_count == 0 {
        return Ok(zero_loss_output(n));
    }

    let inv_active = 1.0 / (active_count as f64);
    let mut log_r_sum = 0.0;
    let mut adv_sum = 0.0;
    let mut ent_sum = 0.0;

    for i in 0..n {
        if loss_mask.is_some_and(|m| m[i] == 0) {
            continue;
        }
        let lp_new = new_log_probs[i] as f64;
        let lp_old = old_log_probs[i] as f64;
        log_r_sum += lp_new - lp_old;
        adv_sum += advantages[i] as f64;
        ent_sum += -lp_new;
    }

    let mean_log_r = (log_r_sum * inv_active).clamp(-20.0, 20.0);
    let s = mean_log_r.exp();
    let adv_seq = adv_sum * inv_active;
    let s_clip = s.clamp(1.0 - clip_low, 1.0 + clip_high);

    let surr1 = s * adv_seq;
    let surr2 = s_clip * adv_seq;
    let use_clipped = surr2 < surr1;
    let policy_loss = -surr1.min(surr2);
    let clip_fraction = if (s - s_clip).abs() > 1e-12 { 1.0 } else { 0.0 };
    let approx_kl = (s - 1.0) - mean_log_r;

    // d(-s * A_seq) / d(lp_new[t]) = -s * A_seq * (1 / |active|) when unclipped.
    let seq_pol_grad = if use_clipped {
        0.0
    } else {
        -s * adv_seq * inv_active
    };

    let mut kl_sum = 0.0;
    let mut grads = vec![0.0f32; n];
    for i in 0..n {
        if loss_mask.is_some_and(|m| m[i] == 0) {
            continue;
        }
        let mut g = seq_pol_grad;
        if let Some(ref_lp) = ref_log_probs {
            let lp_new = new_log_probs[i] as f64;
            let lref = ref_lp[i] as f64;
            kl_sum += kl_divergence(lp_new, lref, kl_kind);
            g += kl_coef * kl_grad_wrt_log_pi(lp_new, lref, kl_kind) * inv_active;
        }
        grads[i] = g as f32;
    }

    let kl_loss = kl_sum * inv_active;
    let entropy_bonus = ent_sum * inv_active;
    let total_loss = policy_loss + kl_coef * kl_loss;

    validate_policy_loss_output(
        "gspo_loss_masked",
        PolicyLossOutput {
            total_loss,
            policy_loss,
            kl_loss,
            entropy_bonus,
            clip_fraction,
            approx_kl,
            log_prob_grads: grads,
        },
    )
}

/// Unified masked on-policy surrogate loss dispatcher supporting PPO-Clip/GRPO,
/// CISPO, and GSPO objectives.
#[allow(clippy::too_many_arguments)]
pub fn surrogate_policy_loss_masked(
    objective: SurrogateObjective,
    new_log_probs: &[f32],
    old_log_probs: &[f32],
    advantages: &[f32],
    loss_mask: Option<&[u8]>,
    clip_low: f64,
    clip_high: f64,
    entropy_coef: f64,
    ref_log_probs: Option<&[f32]>,
    kl_coef: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    match objective {
        SurrogateObjective::PpoClip => ppo_clip_loss_masked(
            new_log_probs,
            old_log_probs,
            advantages,
            loss_mask,
            clip_low,
            clip_high,
            entropy_coef,
            ref_log_probs,
            kl_coef,
            kl_kind,
        ),
        SurrogateObjective::Cispo | SurrogateObjective::Gspo => {
            ensure_finite_f64("surrogate_policy_loss_masked::entropy_coef", entropy_coef)?;
            let mut out = match objective {
                SurrogateObjective::Cispo => cispo_loss_masked(
                    new_log_probs,
                    old_log_probs,
                    advantages,
                    loss_mask,
                    clip_low,
                    clip_high,
                    ref_log_probs,
                    kl_coef,
                    kl_kind,
                )?,
                SurrogateObjective::Gspo => gspo_loss_masked(
                    new_log_probs,
                    old_log_probs,
                    advantages,
                    loss_mask,
                    clip_low,
                    clip_high,
                    ref_log_probs,
                    kl_coef,
                    kl_kind,
                )?,
                SurrogateObjective::PpoClip => unreachable!(),
            };
            if entropy_coef != 0.0 {
                let active_count = match loss_mask {
                    Some(mask) => mask.iter().filter(|&&m| m != 0).count(),
                    None => new_log_probs.len(),
                };
                if active_count > 0 {
                    let ent_grad = (entropy_coef / (active_count as f64)) as f32;
                    out.total_loss -= entropy_coef * out.entropy_bonus;
                    for (i, g) in out.log_prob_grads.iter_mut().enumerate() {
                        if loss_mask.is_none_or(|m| m[i] != 0) {
                            *g += ent_grad;
                        }
                    }
                    out = validate_policy_loss_output("surrogate_policy_loss_masked", out)?;
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_losses_zero_out_tool_response_gradients_and_match_active_subset() {
        // Tokens 0,1 = assistant turn 1; tokens 2,3 = <tool_response> (masked); tokens 4,5 = assistant turn 2.
        let new_lp = [-0.5f32, -0.8, -4.2, -3.7, -0.6, -1.1];
        let old_lp = [-0.6f32, -0.7, -0.1, -0.2, -0.8, -1.0];
        let ref_lp = [-0.55f32, -0.75, -2.5, -2.9, -0.65, -1.05];
        let adv = [1.2f32, 1.2, 99.0, -99.0, 0.8, 0.8];
        let mask = [1u8, 1, 0, 0, 1, 1];

        let active_new = [-0.5f32, -0.8, -0.6, -1.1];
        let active_old = [-0.6f32, -0.7, -0.8, -1.0];
        let active_ref = [-0.55f32, -0.75, -0.65, -1.05];
        let active_adv = [1.2f32, 1.2, 0.8, 0.8];

        for obj in [
            SurrogateObjective::PpoClip,
            SurrogateObjective::Cispo,
            SurrogateObjective::Gspo,
        ] {
            let masked_out = surrogate_policy_loss_masked(
                obj,
                &new_lp,
                &old_lp,
                &adv,
                Some(&mask),
                0.2,
                0.28,
                0.0,
                Some(&ref_lp),
                0.04,
                KlEstimator::K3,
            )
            .unwrap();
            let unmasked_subset = surrogate_policy_loss_masked(
                obj,
                &active_new,
                &active_old,
                &active_adv,
                None,
                0.2,
                0.28,
                0.0,
                Some(&active_ref),
                0.04,
                KlEstimator::K3,
            )
            .unwrap();

            // Exact zero gradient on masked <tool_response> tokens.
            assert_eq!(masked_out.log_prob_grads[2], 0.0, "{obj:?} masked idx 2");
            assert_eq!(masked_out.log_prob_grads[3], 0.0, "{obj:?} masked idx 3");

            // Active tokens & scalar losses match active-only computation to machine precision.
            assert!((masked_out.total_loss - unmasked_subset.total_loss).abs() < 1e-12);
            assert!((masked_out.policy_loss - unmasked_subset.policy_loss).abs() < 1e-12);
            assert!((masked_out.kl_loss - unmasked_subset.kl_loss).abs() < 1e-12);
            assert!((masked_out.clip_fraction - unmasked_subset.clip_fraction).abs() < 1e-12);
            assert!((masked_out.log_prob_grads[0] - unmasked_subset.log_prob_grads[0]).abs() < 1e-7);
            assert!((masked_out.log_prob_grads[1] - unmasked_subset.log_prob_grads[1]).abs() < 1e-7);
            assert!((masked_out.log_prob_grads[4] - unmasked_subset.log_prob_grads[2]).abs() < 1e-7);
            assert!((masked_out.log_prob_grads[5] - unmasked_subset.log_prob_grads[3]).abs() < 1e-7);
        }
    }

    #[test]
    fn all_masked_sequence_returns_clean_zero_loss_and_grads() {
        let new_lp = [-1.0f32, -2.0, -3.0];
        let old_lp = [-1.5f32, -1.5, -1.5];
        let adv = [2.0f32, -1.0, 0.5];
        let mask = [0u8, 0, 0];

        for obj in [
            SurrogateObjective::PpoClip,
            SurrogateObjective::Cispo,
            SurrogateObjective::Gspo,
        ] {
            let out = surrogate_policy_loss_masked(
                obj,
                &new_lp,
                &old_lp,
                &adv,
                Some(&mask),
                0.2,
                0.28,
                0.01,
                Some(&old_lp),
                0.04,
                KlEstimator::K3,
            )
            .unwrap();
            assert_eq!(out.total_loss, 0.0);
            assert_eq!(out.policy_loss, 0.0);
            assert_eq!(out.kl_loss, 0.0);
            assert_eq!(out.clip_fraction, 0.0);
            assert_eq!(out.log_prob_grads, vec![0.0; 3]);
        }
    }

    #[test]
    fn cispo_preserves_nonzero_gradient_on_clipped_tokens_unlike_ppo() {
        // ratio = exp(0.8) ~= 2.2255 > 1 + 0.28 = 1.28 with positive advantage => clipped!
        let new_lp = [-0.2f32, -0.3];
        let old_lp = [-1.0f32, -1.1];
        let adv = [1.5f32, 1.5];
        let clip_low = 0.2;
        let clip_high = 0.28;

        let ppo = ppo_clip_loss_masked(
            &new_lp,
            &old_lp,
            &adv,
            None,
            clip_low,
            clip_high,
            0.0,
            None,
            0.0,
            KlEstimator::K3,
        )
        .unwrap();
        let cispo = cispo_loss_masked(
            &new_lp,
            &old_lp,
            &adv,
            None,
            clip_low,
            clip_high,
            None,
            0.0,
            KlEstimator::K3,
        )
        .unwrap();

        assert_eq!(ppo.clip_fraction, 1.0);
        assert_eq!(cispo.clip_fraction, 1.0);
        // PPO-Clip zeroes out policy gradient on clipped tokens.
        assert_eq!(ppo.log_prob_grads, vec![0.0, 0.0]);
        // CISPO preserves exact clipped IS gradient: -(1 + clip_high) * adv / active_count.
        let expected_g = (-(1.0 + clip_high) * 1.5 * 0.5) as f32;
        for &g in &cispo.log_prob_grads {
            assert!(g.abs() > 0.5, "CISPO gradient must stay non-zero on clipped tokens");
            assert!((g - expected_g).abs() < 1e-6);
        }
    }

    #[test]
    fn gspo_analytical_gradients_match_central_finite_differences() {
        // Choose ratio inside unclipped region so objective is smooth everywhere.
        let new_lp = [-0.62f32, -0.81, -2.50, -0.74, -0.95];
        let old_lp = [-0.60f32, -0.85, -0.10, -0.70, -0.90];
        let ref_lp = [-0.58f32, -0.83, -1.00, -0.72, -0.92];
        let adv = [1.1f32, 0.9, 50.0, 1.3, 0.7];
        let mask = [1u8, 1, 0, 1, 1];

        let base = gspo_loss_masked(
            &new_lp,
            &old_lp,
            &adv,
            Some(&mask),
            0.2,
            0.28,
            Some(&ref_lp),
            0.05,
            KlEstimator::K3,
        )
        .unwrap();

        assert_eq!(base.log_prob_grads[2], 0.0);

        let eps = 1e-3f32;
        let mut max_abs_err = 0.0f64;
        for idx in 0..new_lp.len() {
            let mut plus = new_lp;
            let mut minus = new_lp;
            plus[idx] += eps;
            minus[idx] -= eps;
            let l_plus = gspo_loss_masked(
                &plus,
                &old_lp,
                &adv,
                Some(&mask),
                0.2,
                0.28,
                Some(&ref_lp),
                0.05,
                KlEstimator::K3,
            )
            .unwrap()
            .total_loss;
            let l_minus = gspo_loss_masked(
                &minus,
                &old_lp,
                &adv,
                Some(&mask),
                0.2,
                0.28,
                Some(&ref_lp),
                0.05,
                KlEstimator::K3,
            )
            .unwrap()
            .total_loss;
            let fd = (l_plus - l_minus) / (2.0 * (eps as f64));
            let err = (fd - (base.log_prob_grads[idx] as f64)).abs();
            if err > max_abs_err {
                max_abs_err = err;
            }
        }
        assert!(
            max_abs_err < 1e-4,
            "GSPO analytical vs finite-difference gradient max_abs_err={max_abs_err} >= 1e-4"
        );
    }
}
