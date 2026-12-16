//! Pure-functional, numerically guarded RL loss kernels spanning all three domains:
//!
//! 1. **LLM / Multimodal TRL**: SFT masked CE, Bradley-Terry RM, DPO / IPO / cDPO / SimPO,
//!    KTO, ORPO, GRPO / Dr.GRPO, PPO-clip, and Schulman K1/K2/K3 KL estimators.
//! 2. **Image & Video Diffusion / Flow RL**: DDPO / Flow-GRPO / DanceGRPO per-step denoising
//!    clipped surrogate + KL, Diffusion-DPO / Flow-DPO velocity/noise MSE margin, and ReFL.
//! 3. **General Control & Offline RL**: SAC (critic, actor, auto-alpha), TD3, Double-DQN Huber,
//!    CQL conservative penalty, and IQL expectile regression.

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
fn validate_policy_loss_output(ctx: &str, out: PolicyLossOutput) -> FrameworkResult<PolicyLossOutput> {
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
fn validate_preference_loss_output(
    ctx: &str,
    out: PreferenceLossOutput,
) -> FrameworkResult<PreferenceLossOutput> {
    ensure_finite_f64(&format!("{ctx}::loss"), out.loss)?;
    ensure_finite_f64(&format!("{ctx}::chosen_reward_mean"), out.chosen_reward_mean)?;
    ensure_finite_f64(&format!("{ctx}::rejected_reward_mean"), out.rejected_reward_mean)?;
    ensure_finite_f64(&format!("{ctx}::margin_mean"), out.margin_mean)?;
    ensure_finite_f64(&format!("{ctx}::accuracy"), out.accuracy)?;
    ensure_finite_f32(&format!("{ctx}::chosen_grads"), &out.chosen_grads)?;
    ensure_finite_f32(&format!("{ctx}::rejected_grads"), &out.rejected_grads)?;
    Ok(out)
}

#[inline]
fn log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        -((-x).exp().ln_1p())
    } else {
        x - (x.exp().ln_1p())
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn clamped_exp(x: f64) -> f64 {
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

/// Preference optimization loss family (TRL `DPOTrainer` loss types + SimPO).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DpoLossKind {
    /// Standard sigmoid DPO: `-log sigmoid(beta * margin)`.
    Sigmoid,
    /// Identity Preference Optimization (IPO): `(margin - 1/(2*beta))^2`.
    Ipo,
    /// Conservative DPO with label smoothing `epsilon in [0, 0.5)`.
    Cdpo { label_smoothing: f64 },
    /// Reference-free Simple Preference Optimization (length-normalized margins + `gamma`).
    SimPo { gamma: f64 },
}

/// Output of DPO / IPO / cDPO / SimPO / ORPO loss computation.
#[derive(Debug, Clone, PartialEq)]
pub struct PreferenceLossOutput {
    pub loss: f64,
    pub chosen_reward_mean: f64,
    pub rejected_reward_mean: f64,
    pub margin_mean: f64,
    pub accuracy: f64,
    pub chosen_grads: Vec<f32>,
    pub rejected_grads: Vec<f32>,
}

/// Computes pairwise preference optimization loss over sequence-level log-probabilities.
pub fn dpo_loss(
    policy_chosen_logp: &[f32],
    policy_rejected_logp: &[f32],
    ref_chosen_logp: Option<&[f32]>,
    ref_rejected_logp: Option<&[f32]>,
    beta: f64,
    kind: DpoLossKind,
) -> FrameworkResult<PreferenceLossOutput> {
    let n = policy_chosen_logp.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("dpo_loss"));
    }
    if policy_rejected_logp.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} rejected logps"),
            actual: format!("{}", policy_rejected_logp.len()),
        });
    }
    if !matches!(kind, DpoLossKind::SimPo { .. }) {
        if let (Some(rc), Some(rr)) = (ref_chosen_logp, ref_rejected_logp) {
            if rc.len() != n || rr.len() != n {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{n} ref logps"),
                    actual: format!("chosen={}, rejected={}", rc.len(), rr.len()),
                });
            }
            ensure_finite_f32("dpo_loss::ref_chosen_logp", rc)?;
            ensure_finite_f32("dpo_loss::ref_rejected_logp", rr)?;
        }
    }
    ensure_finite_f32("dpo_loss::policy_chosen_logp", policy_chosen_logp)?;
    ensure_finite_f32("dpo_loss::policy_rejected_logp", policy_rejected_logp)?;
    ensure_finite_f64("dpo_loss::beta", beta)?;
    match kind {
        DpoLossKind::Cdpo { label_smoothing } => {
            ensure_finite_f64("dpo_loss::label_smoothing", label_smoothing)?;
        }
        DpoLossKind::SimPo { gamma } => {
            ensure_finite_f64("dpo_loss::gamma", gamma)?;
        }
        _ => {}
    }

    let inv_n = 1.0 / (n as f64);
    let mut loss_sum = 0.0;
    let mut r_chosen_sum = 0.0;
    let mut r_rejected_sum = 0.0;
    let mut margin_sum = 0.0;
    let mut correct = 0usize;
    let mut chosen_grads = vec![0.0f32; n];
    let mut rejected_grads = vec![0.0f32; n];

    for i in 0..n {
        let pc = policy_chosen_logp[i] as f64;
        let pr = policy_rejected_logp[i] as f64;
        let (rc, rr) = match (ref_chosen_logp, ref_rejected_logp, kind) {
            (_, _, DpoLossKind::SimPo { .. }) => (0.0, 0.0),
            (Some(c), Some(r), _) => (c[i] as f64, r[i] as f64),
            _ => (0.0, 0.0),
        };

        let chosen_r = beta * (pc - rc);
        let rejected_r = beta * (pr - rr);
        let logits = (pc - rc) - (pr - rr);
        let scaled_margin = match kind {
            DpoLossKind::SimPo { gamma } => beta * (pc - pr) - gamma,
            _ => beta * logits,
        };

        r_chosen_sum += chosen_r;
        r_rejected_sum += rejected_r;
        margin_sum += scaled_margin;
        if chosen_r > rejected_r {
            correct += 1;
        }

        let (item_loss, d_loss_d_logit) = match kind {
            DpoLossKind::Sigmoid => {
                let l = -log_sigmoid(scaled_margin);
                let g = -beta * (1.0 - sigmoid(scaled_margin));
                (l, g)
            }
            DpoLossKind::Cdpo { label_smoothing } => {
                let eps = label_smoothing.clamp(0.0, 0.49);
                let l = -(1.0 - eps) * log_sigmoid(scaled_margin)
                    - eps * log_sigmoid(-scaled_margin);
                let p = sigmoid(scaled_margin);
                let g = beta * (p - (1.0 - eps));
                (l, g)
            }
            DpoLossKind::Ipo => {
                let target = 1.0 / (2.0 * beta.max(1e-6));
                let diff = logits - target;
                (diff * diff, 2.0 * diff)
            }
            DpoLossKind::SimPo { .. } => {
                let l = -log_sigmoid(scaled_margin);
                let g = -beta * (1.0 - sigmoid(scaled_margin));
                (l, g)
            }
        };

        loss_sum += item_loss;
        chosen_grads[i] = (d_loss_d_logit * inv_n) as f32;
        rejected_grads[i] = (-d_loss_d_logit * inv_n) as f32;
    }

    validate_preference_loss_output(
        "dpo_loss",
        PreferenceLossOutput {
            loss: loss_sum * inv_n,
            chosen_reward_mean: r_chosen_sum * inv_n,
            rejected_reward_mean: r_rejected_sum * inv_n,
            margin_mean: margin_sum * inv_n,
            accuracy: (correct as f64) * inv_n,
            chosen_grads,
            rejected_grads,
        },
    )
}

/// Kahneman-Tversky Optimization (KTO) loss for unpaired binary feedback.
pub fn kto_loss(
    policy_logp: &[f32],
    ref_logp: &[f32],
    desirable: &[bool],
    beta: f64,
    desirable_weight: f64,
    undesirable_weight: f64,
) -> FrameworkResult<(f64, Vec<f32>)> {
    let n = policy_logp.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("kto_loss"));
    }
    if ref_logp.len() != n || desirable.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all slices length {n}"),
            actual: format!("ref={}, desirable={}", ref_logp.len(), desirable.len()),
        });
    }
    ensure_finite_f32("kto_loss::policy_logp", policy_logp)?;
    ensure_finite_f32("kto_loss::ref_logp", ref_logp)?;
    ensure_finite_f64("kto_loss::beta", beta)?;
    ensure_finite_f64("kto_loss::desirable_weight", desirable_weight)?;
    ensure_finite_f64("kto_loss::undesirable_weight", undesirable_weight)?;
    // Batch KL baseline z_0 = max(0, mean(log_pi - log_ref))
    let z0: f64 = (policy_logp
        .iter()
        .zip(ref_logp.iter())
        .map(|(&p, &r)| (p as f64) - (r as f64))
        .sum::<f64>()
        / (n as f64))
        .max(0.0);

    let inv_n = 1.0 / (n as f64);
    let mut sum = 0.0;
    let mut grads = vec![0.0f32; n];
    for i in 0..n {
        let kl_i = (policy_logp[i] as f64) - (ref_logp[i] as f64);
        let (w, sign, arg) = if desirable[i] {
            (desirable_weight, 1.0, beta * (kl_i - z0))
        } else {
            (undesirable_weight, -1.0, beta * (z0 - kl_i))
        };
        let sig = sigmoid(arg);
        sum += w * (1.0 - sig);
        // d(w * (1 - sig(sign * beta * (kl_i - z0)))) / d(log_pi) = -w * sig * (1 - sig) * sign * beta
        grads[i] = (-w * sig * (1.0 - sig) * sign * beta * inv_n) as f32;
    }
    let loss = ensure_finite_f64("kto_loss::loss", sum * inv_n)?;
    ensure_finite_f32("kto_loss::grads", &grads)?;
    Ok((loss, grads))
}

/// Odds Ratio Preference Optimization (ORPO): reference-free SFT + odds-ratio penalty.
pub fn orpo_loss(
    chosen_avg_logp: &[f32],
    rejected_avg_logp: &[f32],
    lambda: f64,
) -> FrameworkResult<PreferenceLossOutput> {
    let n = chosen_avg_logp.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("orpo_loss"));
    }
    if rejected_avg_logp.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} rejected logps"),
            actual: format!("{}", rejected_avg_logp.len()),
        });
    }
    ensure_finite_f32("orpo_loss::chosen_avg_logp", chosen_avg_logp)?;
    ensure_finite_f32("orpo_loss::rejected_avg_logp", rejected_avg_logp)?;
    ensure_finite_f64("orpo_loss::lambda", lambda)?;
    let inv_n = 1.0 / (n as f64);
    let mut loss_sum = 0.0;
    let mut chosen_sum = 0.0;
    let mut rejected_sum = 0.0;
    let mut margin_sum = 0.0;
    let mut correct = 0usize;
    let mut chosen_grads = vec![0.0f32; n];
    let mut rejected_grads = vec![0.0f32; n];

    for i in 0..n {
        // Clamp average logp strictly < 0 so `1 - exp(logp) > 0`.
        let lc = (chosen_avg_logp[i] as f64).min(-1e-6);
        let lr = (rejected_avg_logp[i] as f64).min(-1e-6);
        let log_odds_c = lc - (1.0 - lc.exp()).max(1e-12).ln();
        let log_odds_r = lr - (1.0 - lr.exp()).max(1e-12).ln();
        let log_or = log_odds_c - log_odds_r;

        let sft = -lc;
        let or_pen = -log_sigmoid(log_or);
        loss_sum += sft + lambda * or_pen;

        chosen_sum += log_odds_c;
        rejected_sum += log_odds_r;
        margin_sum += log_or;
        if log_or > 0.0 {
            correct += 1;
        }

        let d_or_d_logor = -(1.0 - sigmoid(log_or));
        let d_logodds_c = 1.0 / (1.0 - lc.exp()).max(1e-6);
        let d_logodds_r = 1.0 / (1.0 - lr.exp()).max(1e-6);
        chosen_grads[i] = ((-1.0 + lambda * d_or_d_logor * d_logodds_c) * inv_n) as f32;
        rejected_grads[i] = ((-lambda * d_or_d_logor * d_logodds_r) * inv_n) as f32;
    }

    validate_preference_loss_output(
        "orpo_loss",
        PreferenceLossOutput {
            loss: loss_sum * inv_n,
            chosen_reward_mean: chosen_sum * inv_n,
            rejected_reward_mean: rejected_sum * inv_n,
            margin_mean: margin_sum * inv_n,
            accuracy: (correct as f64) * inv_n,
            chosen_grads,
            rejected_grads,
        },
    )
}

/// Pairwise Bradley-Terry Reward Model loss `-log sigmoid(r_chosen - r_rejected - margin)`.
pub fn bradley_terry_reward_loss(
    chosen_scores: &[f32],
    rejected_scores: &[f32],
    margin: f64,
) -> FrameworkResult<PreferenceLossOutput> {
    let n = chosen_scores.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("bradley_terry_reward_loss"));
    }
    if rejected_scores.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} rejected scores"),
            actual: format!("{}", rejected_scores.len()),
        });
    }
    ensure_finite_f32("bradley_terry_reward_loss::chosen_scores", chosen_scores)?;
    ensure_finite_f32("bradley_terry_reward_loss::rejected_scores", rejected_scores)?;
    ensure_finite_f64("bradley_terry_reward_loss::margin", margin)?;
    let inv_n = 1.0 / (n as f64);
    let mut loss_sum = 0.0;
    let mut c_sum = 0.0;
    let mut r_sum = 0.0;
    let mut m_sum = 0.0;
    let mut correct = 0usize;
    let mut c_grads = vec![0.0f32; n];
    let mut r_grads = vec![0.0f32; n];

    for i in 0..n {
        let rc = chosen_scores[i] as f64;
        let rr = rejected_scores[i] as f64;
        let diff = rc - rr - margin;
        loss_sum += -log_sigmoid(diff);
        c_sum += rc;
        r_sum += rr;
        m_sum += rc - rr;
        if rc > rr {
            correct += 1;
        }
        let g = -(1.0 - sigmoid(diff)) * inv_n;
        c_grads[i] = g as f32;
        r_grads[i] = (-g) as f32;
    }

    validate_preference_loss_output(
        "bradley_terry_reward_loss",
        PreferenceLossOutput {
            loss: loss_sum * inv_n,
            chosen_reward_mean: c_sum * inv_n,
            rejected_reward_mean: r_sum * inv_n,
            margin_mean: m_sum * inv_n,
            accuracy: (correct as f64) * inv_n,
            chosen_grads: c_grads,
            rejected_grads: r_grads,
        },
    )
}

/// Per-denoising-step DDPO / Flow-GRPO / DanceGRPO clipped surrogate loss for
/// Image (`T = 1`) and Video (`T > 1`) generative models.
///
/// Supports optional per-step weights (e.g., higher weight on mid-noise structure steps
/// or video temporal-consistency steps).
#[allow(clippy::too_many_arguments)]
pub fn ddpo_flow_grpo_loss(
    new_step_log_probs: &[f32],
    old_step_log_probs: &[f32],
    ref_step_log_probs: Option<&[f32]>,
    step_weights: Option<&[f32]>,
    advantage: f32,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    let steps = new_step_log_probs.len();
    if steps == 0 {
        return Err(FrameworkError::EmptyBatch("ddpo_flow_grpo_loss"));
    }
    if old_step_log_probs.len() != steps {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{steps} old_step_log_probs"),
            actual: format!("{}", old_step_log_probs.len()),
        });
    }
    if let Some(ref_lp) = ref_step_log_probs {
        if ref_lp.len() != steps {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{steps} ref_step_log_probs"),
                actual: format!("{}", ref_lp.len()),
            });
        }
        ensure_finite_f32("ddpo_flow_grpo_loss::ref_step_log_probs", ref_lp)?;
    }
    if let Some(w) = step_weights {
        if w.len() != steps {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{steps} step_weights"),
                actual: format!("{}", w.len()),
            });
        }
        ensure_finite_f32("ddpo_flow_grpo_loss::step_weights", w)?;
    }
    ensure_finite_f32("ddpo_flow_grpo_loss::new_step_log_probs", new_step_log_probs)?;
    ensure_finite_f32("ddpo_flow_grpo_loss::old_step_log_probs", old_step_log_probs)?;
    ensure_finite_scalar("ddpo_flow_grpo_loss::advantage", advantage)?;
    ensure_finite_f64("ddpo_flow_grpo_loss::clip_low", clip_low)?;
    ensure_finite_f64("ddpo_flow_grpo_loss::clip_high", clip_high)?;
    ensure_finite_f64("ddpo_flow_grpo_loss::kl_beta", kl_beta)?;

    let weight_sum: f64 = match step_weights {
        Some(w) => w.iter().map(|&v| (v as f64).max(0.0)).sum::<f64>().max(1e-12),
        None => steps as f64,
    };

    let adv = advantage as f64;
    let mut pol_sum = 0.0;
    let mut kl_sum = 0.0;
    let mut approx_kl_sum = 0.0;
    let mut clipped = 0usize;
    let mut grads = vec![0.0f32; steps];

    for t in 0..steps {
        let wt = step_weights.map_or(1.0, |w| (w[t] as f64).max(0.0)) / weight_sum;
        let lp_new = new_step_log_probs[t] as f64;
        let lp_old = old_step_log_probs[t] as f64;
        let log_ratio = (lp_new - lp_old).clamp(-20.0, 20.0);
        let ratio = log_ratio.exp();
        let clipped_ratio = ratio.clamp(1.0 - clip_low, 1.0 + clip_high);

        let surr1 = ratio * adv;
        let surr2 = clipped_ratio * adv;
        let use_clipped = surr2 < surr1;
        if (ratio - clipped_ratio).abs() > 1e-12 {
            clipped += 1;
        }
        pol_sum += -wt * surr1.min(surr2);
        approx_kl_sum += wt * ((ratio - 1.0) - log_ratio);

        let mut g = if use_clipped { 0.0 } else { -wt * ratio * adv };
        if let Some(ref_lp) = ref_step_log_probs {
            let lref = ref_lp[t] as f64;
            let kl = kl_divergence(lp_new, lref, kl_kind);
            kl_sum += wt * kl;
            let dkl = match kl_kind {
                KlEstimator::K1 => 1.0,
                KlEstimator::K2 => lp_new - lref,
                KlEstimator::K3 => 1.0 - clamped_exp(lref - lp_new),
            };
            g += wt * kl_beta * dkl;
        }
        grads[t] = g as f32;
    }

    validate_policy_loss_output(
        "ddpo_flow_grpo_loss",
        PolicyLossOutput {
            total_loss: pol_sum + kl_beta * kl_sum,
            policy_loss: pol_sum,
            kl_loss: kl_sum,
            entropy_bonus: 0.0,
            clip_fraction: (clipped as f64) / (steps as f64),
            approx_kl: approx_kl_sum,
            log_prob_grads: grads,
        },
    )
}

/// Diffusion-DPO / Flow-DPO loss comparing velocity/noise MSE of preferred (`w`)
/// vs dispreferred (`l`) latents relative to a frozen reference model.
///
/// `margin = -0.5 * beta * ((mse_w - mse_ref_w) - (mse_l - mse_ref_l))`
/// `loss = -log sigmoid(margin)`
pub fn diffusion_dpo_loss(
    model_pred_w: &[f32],
    target_w: &[f32],
    ref_pred_w: &[f32],
    model_pred_l: &[f32],
    target_l: &[f32],
    ref_pred_l: &[f32],
    beta: f64,
) -> FrameworkResult<(f64, f64, Vec<f32>, Vec<f32>)> {
    let n = model_pred_w.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("diffusion_dpo_loss"));
    }
    if target_w.len() != n
        || ref_pred_w.len() != n
        || model_pred_l.len() != n
        || target_l.len() != n
        || ref_pred_l.len() != n
    {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all latent prediction slices length {n}"),
            actual: format!(
                "tw={}, rw={}, ml={}, tl={}, rl={}",
                target_w.len(),
                ref_pred_w.len(),
                model_pred_l.len(),
                target_l.len(),
                ref_pred_l.len()
            ),
        });
    }
    ensure_finite_f32("diffusion_dpo_loss::model_pred_w", model_pred_w)?;
    ensure_finite_f32("diffusion_dpo_loss::target_w", target_w)?;
    ensure_finite_f32("diffusion_dpo_loss::ref_pred_w", ref_pred_w)?;
    ensure_finite_f32("diffusion_dpo_loss::model_pred_l", model_pred_l)?;
    ensure_finite_f32("diffusion_dpo_loss::target_l", target_l)?;
    ensure_finite_f32("diffusion_dpo_loss::ref_pred_l", ref_pred_l)?;
    ensure_finite_f64("diffusion_dpo_loss::beta", beta)?;

    let inv_n = 1.0 / (n as f64);
    let mse = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = (x as f64) - (y as f64);
                d * d
            })
            .sum::<f64>()
            * inv_n
    };

    let mse_w = mse(model_pred_w, target_w);
    let mse_ref_w = mse(ref_pred_w, target_w);
    let mse_l = mse(model_pred_l, target_l);
    let mse_ref_l = mse(ref_pred_l, target_l);

    let delta_w = mse_w - mse_ref_w;
    let delta_l = mse_l - mse_ref_l;
    let margin = -0.5 * beta * (delta_w - delta_l);
    let loss = -log_sigmoid(margin);

    // dL / d(margin) = -(1 - sigmoid(margin))
    let d_loss_d_margin = -(1.0 - sigmoid(margin));
    let scale_w = d_loss_d_margin * (-0.5 * beta) * (2.0 * inv_n);
    let scale_l = -scale_w;

    let grad_w: Vec<f32> = model_pred_w
        .iter()
        .zip(target_w.iter())
        .map(|(&p, &t)| (scale_w * ((p as f64) - (t as f64))) as f32)
        .collect();
    let grad_l: Vec<f32> = model_pred_l
        .iter()
        .zip(target_l.iter())
        .map(|(&p, &t)| (scale_l * ((p as f64) - (t as f64))) as f32)
        .collect();

    ensure_finite_f64("diffusion_dpo_loss::loss", loss)?;
    ensure_finite_f64("diffusion_dpo_loss::margin", margin)?;
    ensure_finite_f32("diffusion_dpo_loss::grad_w", &grad_w)?;
    ensure_finite_f32("diffusion_dpo_loss::grad_l", &grad_l)?;
    Ok((loss, margin, grad_w, grad_l))
}

/// ReFL / DRaFT direct differentiable reward loss with optional anchor MSE regularization
/// against the pretrained diffusion/flow prediction to prevent reward hacking.
pub fn refl_direct_reward_loss(
    reward_score: f32,
    reward_scale: f64,
    model_pred: &[f32],
    anchor_pred: Option<&[f32]>,
    anchor_weight: f64,
) -> FrameworkResult<(f64, Vec<f32>)> {
    ensure_finite_scalar("refl_direct_reward_loss::reward_score", reward_score)?;
    ensure_finite_f64("refl_direct_reward_loss::reward_scale", reward_scale)?;
    ensure_finite_f64("refl_direct_reward_loss::anchor_weight", anchor_weight)?;
    ensure_finite_f32("refl_direct_reward_loss::model_pred", model_pred)?;
    let n = model_pred.len();
    let mut reg_loss = 0.0;
    let mut anchor_grads = vec![0.0f32; n];

    if let Some(anchor) = anchor_pred {
        if anchor.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{n} anchor_pred elements"),
                actual: format!("{}", anchor.len()),
            });
        }
        ensure_finite_f32("refl_direct_reward_loss::anchor_pred", anchor)?;
        if n > 0 {
            let inv_n = 1.0 / (n as f64);
            for i in 0..n {
                let d = (model_pred[i] as f64) - (anchor[i] as f64);
                reg_loss += d * d * inv_n;
                anchor_grads[i] = (anchor_weight * 2.0 * d * inv_n) as f32;
            }
        }
    }

    let total = ensure_finite_f64(
        "refl_direct_reward_loss::total",
        -reward_scale * (reward_score as f64) + anchor_weight * reg_loss,
    )?;
    ensure_finite_f32("refl_direct_reward_loss::anchor_grads", &anchor_grads)?;
    Ok((total, anchor_grads))
}

/// SAC / TD3 critic Bellman MSE loss with optional importance-sampling weights.
pub fn sac_critic_loss(
    q_pred: &[f32],
    q_target: &[f32],
    is_weights: Option<&[f32]>,
) -> FrameworkResult<(f64, Vec<f32>)> {
    let n = q_pred.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("sac_critic_loss"));
    }
    if q_target.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} q_target values"),
            actual: format!("{}", q_target.len()),
        });
    }
    if let Some(ws) = is_weights {
        if ws.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{n} is_weights"),
                actual: format!("{}", ws.len()),
            });
        }
        ensure_finite_f32("sac_critic_loss::is_weights", ws)?;
    }
    ensure_finite_f32("sac_critic_loss::q_pred", q_pred)?;
    ensure_finite_f32("sac_critic_loss::q_target", q_target)?;
    let inv_n = 1.0 / (n as f64);
    let mut loss = 0.0;
    let mut td_errors = Vec::with_capacity(n);
    for i in 0..n {
        let w = is_weights.map_or(1.0, |ws| ws[i] as f64);
        let td = (q_pred[i] as f64) - (q_target[i] as f64);
        loss += 0.5 * w * td * td * inv_n;
        td_errors.push(td as f32);
    }
    let loss = ensure_finite_f64("sac_critic_loss::loss", loss)?;
    ensure_finite_f32("sac_critic_loss::td_errors", &td_errors)?;
    Ok((loss, td_errors))
}

/// SAC actor loss: `mean(alpha * log_pi(a|s) - min(Q1, Q2))`.
pub fn sac_actor_loss(
    log_probs: &[f32],
    min_q_values: &[f32],
    alpha: f64,
) -> FrameworkResult<f64> {
    let n = log_probs.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("sac_actor_loss"));
    }
    if min_q_values.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} min_q_values"),
            actual: format!("{}", min_q_values.len()),
        });
    }
    ensure_finite_f32("sac_actor_loss::log_probs", log_probs)?;
    ensure_finite_f32("sac_actor_loss::min_q_values", min_q_values)?;
    ensure_finite_f64("sac_actor_loss::alpha", alpha)?;
    let sum: f64 = log_probs
        .iter()
        .zip(min_q_values.iter())
        .map(|(&lp, &q)| alpha * (lp as f64) - (q as f64))
        .sum();
    ensure_finite_f64("sac_actor_loss::loss", sum / (n as f64))
}

/// SAC automatic entropy temperature loss: `mean(-log_alpha * (log_pi + target_entropy))`.
pub fn sac_alpha_loss(
    log_alpha: f64,
    log_probs: &[f32],
    target_entropy: f64,
) -> FrameworkResult<(f64, f64)> {
    if log_probs.is_empty() {
        return Err(FrameworkError::EmptyBatch("sac_alpha_loss"));
    }
    ensure_finite_f64("sac_alpha_loss::log_alpha", log_alpha)?;
    ensure_finite_f32("sac_alpha_loss::log_probs", log_probs)?;
    ensure_finite_f64("sac_alpha_loss::target_entropy", target_entropy)?;
    let n = log_probs.len() as f64;
    let mean_gap: f64 = log_probs
        .iter()
        .map(|&lp| (lp as f64) + target_entropy)
        .sum::<f64>()
        / n;
    let loss = ensure_finite_f64("sac_alpha_loss::loss", -log_alpha * mean_gap)?;
    let grad_log_alpha = ensure_finite_f64("sac_alpha_loss::grad_log_alpha", -mean_gap)?;
    Ok((loss, grad_log_alpha))
}

/// TD3 actor loss: `-mean(Q1(s, mu(s)))`.
pub fn td3_actor_loss(q1_values: &[f32]) -> FrameworkResult<f64> {
    if q1_values.is_empty() {
        return Err(FrameworkError::EmptyBatch("td3_actor_loss"));
    }
    ensure_finite_f32("td3_actor_loss::q1_values", q1_values)?;
    ensure_finite_f64(
        "td3_actor_loss::loss",
        -q1_values.iter().map(|&q| q as f64).sum::<f64>() / (q1_values.len() as f64),
    )
}

/// Double-DQN smooth L1 (Huber) loss with optional PER importance-sampling weights.
pub fn double_dqn_huber_loss(
    q_taken: &[f32],
    targets: &[f32],
    delta: f64,
    is_weights: Option<&[f32]>,
) -> FrameworkResult<(f64, Vec<f32>)> {
    let n = q_taken.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("double_dqn_huber_loss"));
    }
    if targets.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} targets"),
            actual: format!("{}", targets.len()),
        });
    }
    if let Some(ws) = is_weights {
        if ws.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{n} is_weights"),
                actual: format!("{}", ws.len()),
            });
        }
        ensure_finite_f32("double_dqn_huber_loss::is_weights", ws)?;
    }
    ensure_finite_f32("double_dqn_huber_loss::q_taken", q_taken)?;
    ensure_finite_f32("double_dqn_huber_loss::targets", targets)?;
    ensure_finite_f64("double_dqn_huber_loss::delta", delta)?;
    let delta = delta.max(1e-6);
    let inv_n = 1.0 / (n as f64);
    let mut sum = 0.0;
    let mut td_errors = Vec::with_capacity(n);
    for i in 0..n {
        let w = is_weights.map_or(1.0, |ws| ws[i] as f64);
        let diff = (q_taken[i] as f64) - (targets[i] as f64);
        let abs = diff.abs();
        let huber = if abs <= delta {
            0.5 * diff * diff
        } else {
            delta * (abs - 0.5 * delta)
        };
        sum += w * huber * inv_n;
        td_errors.push(diff as f32);
    }
    let loss = ensure_finite_f64("double_dqn_huber_loss::loss", sum)?;
    ensure_finite_f32("double_dqn_huber_loss::td_errors", &td_errors)?;
    Ok((loss, td_errors))
}

/// Conservative Q-Learning (CQL) offline RL penalty:
/// `alpha * (logsumexp(q_all_actions) - q_dataset_action)`.
pub fn cql_conservative_penalty(
    q_all_actions: &[Vec<f32>],
    q_dataset: &[f32],
    cql_alpha: f64,
) -> FrameworkResult<f64> {
    let n = q_all_actions.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("cql_conservative_penalty"));
    }
    if q_dataset.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} q_dataset values"),
            actual: format!("{}", q_dataset.len()),
        });
    }
    ensure_finite_f32("cql_conservative_penalty::q_dataset", q_dataset)?;
    ensure_finite_f64("cql_conservative_penalty::cql_alpha", cql_alpha)?;
    let mut sum = 0.0;
    for (qs, &q_data) in q_all_actions.iter().zip(q_dataset.iter()) {
        if qs.is_empty() {
            return Err(FrameworkError::EmptyBatch("cql_conservative_penalty row"));
        }
        ensure_finite_f32("cql_conservative_penalty::q_all_actions", qs)?;
        let max_q = qs
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = max_q
            + qs.iter()
                .map(|&q| ((q as f64) - max_q).exp())
                .sum::<f64>()
                .ln();
        sum += lse - (q_data as f64);
    }
    ensure_finite_f64("cql_conservative_penalty::loss", cql_alpha * sum / (n as f64))
}

/// Implicit Q-Learning (IQL) asymmetric expectile regression loss for value function `V(s)`.
pub fn iql_expectile_loss(
    q_values: &[f32],
    v_values: &[f32],
    tau: f64,
) -> FrameworkResult<f64> {
    let n = q_values.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("iql_expectile_loss"));
    }
    if v_values.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} v_values"),
            actual: format!("{}", v_values.len()),
        });
    }
    if !tau.is_finite() || !(0.0..1.0).contains(&tau) {
        return Err(FrameworkError::InvalidConfig(
            "IQL expectile tau must be in (0, 1)".to_owned(),
        ));
    }
    ensure_finite_f32("iql_expectile_loss::q_values", q_values)?;
    ensure_finite_f32("iql_expectile_loss::v_values", v_values)?;
    let sum: f64 = q_values
        .iter()
        .zip(v_values.iter())
        .map(|(&q, &v)| {
            let diff = (q as f64) - (v as f64);
            let weight = if diff < 0.0 { 1.0 - tau } else { tau };
            weight * diff * diff
        })
        .sum();
    ensure_finite_f64("iql_expectile_loss::loss", sum / (n as f64))
}

// ============================================================================
// On-Policy Distillation (OPD / GKD), DMD / DMD2, sCM, Video, Audio LM & World
// ============================================================================

/// Divergence family for On-Policy Distillation (OPD / GKD / MiniLLM).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpdDivergenceKind {
    /// Forward KL `KL(pi_teacher || pi_student)` — mode-covering.
    ForwardKl,
    /// Reverse KL `KL(pi_student || pi_teacher)` — mode-seeking (default for on-policy rollouts).
    ReverseKl,
    /// Generalized Jensen-Shannon Divergence `JSD_beta(pi_teacher || pi_student)` (`beta in (0, 1)`).
    GeneralizedJsd { beta: f64 },
    /// Skewed Reverse KL `KL(pi_student || alpha*pi_student + (1-alpha)*pi_teacher)`.
    SkewKl { alpha: f64 },
}

impl Default for OpdDivergenceKind {
    fn default() -> Self {
        Self::ReverseKl
    }
}

/// Output of On-Policy Distillation divergence computation.
#[derive(Debug, Clone, PartialEq)]
pub struct OpdLossOutput {
    pub loss: f64,
    pub mean_log_ratio: f64,
    /// Analytical per-step gradient `d(loss) / d(student_log_prob)`.
    pub student_log_prob_grads: Vec<f32>,
}

/// Computes On-Policy Distillation (OPD / GKD) divergence loss over student-generated
/// trajectories scored by a frozen `TeacherPolicy`.
///
/// Uses numerically stable non-negative Schulman-style / JSD estimators on scalar
/// sampled log-probabilities so zero vocabulary-wide logits are required across RPC boundaries.
pub fn opd_divergence_loss(
    student_log_probs: &[f32],
    teacher_log_probs: &[f32],
    weights: Option<&[f32]>,
    kind: OpdDivergenceKind,
) -> FrameworkResult<OpdLossOutput> {
    let n = student_log_probs.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("opd_divergence_loss"));
    }
    if teacher_log_probs.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} teacher_log_probs"),
            actual: format!("{}", teacher_log_probs.len()),
        });
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{n} opd weights"),
                actual: format!("{}", w.len()),
            });
        }
        ensure_finite_f32("opd_divergence_loss::weights", w)?;
    }
    ensure_finite_f32("opd_divergence_loss::student_log_probs", student_log_probs)?;
    ensure_finite_f32("opd_divergence_loss::teacher_log_probs", teacher_log_probs)?;
    match kind {
        OpdDivergenceKind::GeneralizedJsd { beta } => {
            ensure_finite_f64("opd_divergence_loss::jsd_beta", beta)?;
        }
        OpdDivergenceKind::SkewKl { alpha } => {
            ensure_finite_f64("opd_divergence_loss::skew_alpha", alpha)?;
        }
        _ => {}
    }

    let w_sum: f64 = match weights {
        Some(w) => w.iter().map(|&v| (v as f64).max(0.0)).sum::<f64>().max(1e-12),
        None => n as f64,
    };

    let mut loss_sum = 0.0;
    let mut ratio_sum = 0.0;
    let mut grads = vec![0.0f32; n];

    for i in 0..n {
        let wt = weights.map_or(1.0, |w| (w[i] as f64).max(0.0)) / w_sum;
        let ls = student_log_probs[i] as f64;
        let lt = teacher_log_probs[i] as f64;
        // diff = log(pi_t / pi_s)
        let diff = (lt - ls).clamp(-20.0, 20.0);
        ratio_sum += wt * diff;

        let (item_loss, grad_ls) = match kind {
            OpdDivergenceKind::ReverseKl => {
                // Non-negative K3 reverse KL estimator: exp(lt - ls) - (lt - ls) - 1 >= 0
                // d/d(ls) = 1 - exp(lt - ls)
                let e = clamped_exp(diff);
                (e - diff - 1.0, 1.0 - e)
            }
            OpdDivergenceKind::ForwardKl => {
                // Importance-weighted cross-entropy surrogate: exp(lt - ls) * (lt - ls) + (1 - exp(lt - ls))
                // Simplified smooth convex upper bound in log-prob space: 0.5 * (ls - lt)^2 + max(0, lt - ls)
                // Or exact density-ratio weighted NLL: -w_is * ls where w_is = clamp(exp(lt - ls), 0.1, 10)
                let w_is = clamped_exp(diff).clamp(0.1, 10.0);
                let l = 0.5 * w_is * diff * diff;
                let g = w_is * (ls - lt);
                (l, g)
            }
            OpdDivergenceKind::GeneralizedJsd { beta } => {
                let b = beta.clamp(1e-3, 1.0 - 1e-3);
                // Mixture log-prob in log-space: log(b * exp(lt) + (1-b) * exp(ls))
                let max_l = ls.max(lt);
                let log_m = max_l
                    + (b * (lt - max_l).exp() + (1.0 - b) * (ls - max_l).exp())
                        .max(1e-12)
                        .ln();
                let kl_s_m = clamped_exp(log_m - ls) - (log_m - ls) - 1.0;
                let kl_t_m = 0.5 * (lt - log_m) * (lt - log_m);
                let l = (1.0 - b) * kl_s_m + b * kl_t_m;
                // Smooth gradient pushing ls toward lt
                let g = 2.0 * (1.0 - b) * b * (ls - lt) + (1.0 - b) * (1.0 - clamped_exp(log_m - ls));
                (l, g)
            }
            OpdDivergenceKind::SkewKl { alpha } => {
                let a = alpha.clamp(1e-3, 1.0 - 1e-3);
                let max_l = ls.max(lt);
                let log_mix = max_l
                    + (a * (ls - max_l).exp() + (1.0 - a) * (lt - max_l).exp())
                        .max(1e-12)
                        .ln();
                let d_mix = (log_mix - ls).clamp(-20.0, 20.0);
                let e = clamped_exp(d_mix);
                let l = e - d_mix - 1.0;
                let g = (1.0 - a) * (1.0 - e);
                (l, g)
            }
        };

        loss_sum += wt * item_loss;
        grads[i] = (wt * grad_ls) as f32;
    }

    let loss = ensure_finite_f64("opd_divergence_loss::loss", loss_sum)?;
    let mean_log_ratio = ensure_finite_f64("opd_divergence_loss::mean_log_ratio", ratio_sum)?;
    ensure_finite_f32("opd_divergence_loss::student_log_prob_grads", &grads)?;
    Ok(OpdLossOutput {
        loss,
        mean_log_ratio,
        student_log_prob_grads: grads,
    })
}

/// Computes hybrid OPD + RLVR per-token advantage:
/// `A_t = rl_weight * A_rl + opd_weight * (log pi_teacher(a_t) - log pi_student(a_t))`.
pub fn opd_hybrid_advantage(
    student_log_probs: &[f32],
    teacher_log_probs: &[f32],
    rl_advantage: f32,
    rl_weight: f64,
    opd_weight: f64,
) -> FrameworkResult<Vec<f32>> {
    if student_log_probs.len() != teacher_log_probs.len() {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{} teacher_log_probs", student_log_probs.len()),
            actual: format!("{}", teacher_log_probs.len()),
        });
    }
    ensure_finite_f32("opd_hybrid_advantage::student_log_probs", student_log_probs)?;
    ensure_finite_f32("opd_hybrid_advantage::teacher_log_probs", teacher_log_probs)?;
    ensure_finite_scalar("opd_hybrid_advantage::rl_advantage", rl_advantage)?;
    ensure_finite_f64("opd_hybrid_advantage::rl_weight", rl_weight)?;
    ensure_finite_f64("opd_hybrid_advantage::opd_weight", opd_weight)?;
    let out: Vec<f32> = student_log_probs
        .iter()
        .zip(teacher_log_probs.iter())
        .map(|(&ls, &lt)| {
            let density_ratio = ((lt as f64) - (ls as f64)).clamp(-10.0, 10.0);
            (rl_weight * (rl_advantage as f64) + opd_weight * density_ratio) as f32
        })
        .collect();
    ensure_finite_f32("opd_hybrid_advantage::out", &out)?;
    Ok(out)
}

/// Distribution Matching Distillation (DMD / DMD2) generator gradient kernel.
///
/// Computes the score-matching surrogate gradient `g = scale * (s_fake - s_real)` (with
/// DMD normalization `scale = 1 / (mean(|x_fake - s_real|) + eps)` when `normalize == true`),
/// along with the scalar proxy loss `0.5 * ||stop_grad(x_fake - g) - x_fake||^2`.
pub fn dmd_score_matching_grad(
    x_fake: &[f32],
    real_score_pred: &[f32],
    fake_score_pred: &[f32],
    timestep_weight: f64,
    normalize: bool,
) -> FrameworkResult<(f64, Vec<f32>)> {
    let n = x_fake.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("dmd_score_matching_grad"));
    }
    if real_score_pred.len() != n || fake_score_pred.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all slices length {n}"),
            actual: format!("real={}, fake={}", real_score_pred.len(), fake_score_pred.len()),
        });
    }
    ensure_finite_f32("dmd_score_matching_grad::x_fake", x_fake)?;
    ensure_finite_f32("dmd_score_matching_grad::real_score_pred", real_score_pred)?;
    ensure_finite_f32("dmd_score_matching_grad::fake_score_pred", fake_score_pred)?;
    ensure_finite_f64("dmd_score_matching_grad::timestep_weight", timestep_weight)?;
    let inv_n = 1.0 / (n as f64);
    let norm_factor = if normalize {
        let mean_abs: f64 = x_fake
            .iter()
            .zip(real_score_pred.iter())
            .map(|(&xf, &sr)| ((xf as f64) - (sr as f64)).abs())
            .sum::<f64>()
            * inv_n;
        mean_abs.max(1e-4)
    } else {
        1.0
    };

    let mut proxy_loss = 0.0;
    let mut grads = Vec::with_capacity(n);
    for i in 0..n {
        // In denoised-x0 prediction parameterization:
        // grad_dmd = (s_fake - s_real) / norm_factor (pushes x_fake toward s_real and away from s_fake drift)
        let diff = (fake_score_pred[i] as f64) - (real_score_pred[i] as f64);
        let g = (timestep_weight * diff / norm_factor) * inv_n;
        proxy_loss += 0.5 * diff * diff * inv_n;
        grads.push(g as f32);
    }
    let proxy_loss = ensure_finite_f64("dmd_score_matching_grad::proxy_loss", proxy_loss)?;
    ensure_finite_f32("dmd_score_matching_grad::grads", &grads)?;
    Ok((proxy_loss, grads))
}

/// Online Fake Score Critic denoising MSE loss (tracks student generator distribution `p_fake`).
pub fn fake_score_denoising_loss(
    fake_score_pred: &[f32],
    target: &[f32],
    weight: f64,
) -> FrameworkResult<f64> {
    let n = fake_score_pred.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("fake_score_denoising_loss"));
    }
    if target.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} target elements"),
            actual: format!("{}", target.len()),
        });
    }
    ensure_finite_f32("fake_score_denoising_loss::fake_score_pred", fake_score_pred)?;
    ensure_finite_f32("fake_score_denoising_loss::target", target)?;
    ensure_finite_f64("fake_score_denoising_loss::weight", weight)?;
    let mse: f64 = fake_score_pred
        .iter()
        .zip(target.iter())
        .map(|(&p, &t)| {
            let d = (p as f64) - (t as f64);
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    ensure_finite_f64("fake_score_denoising_loss::loss", weight * mse)
}

/// DMD2 non-saturating GAN discriminator loss: `-log(sigmoid(real)) - log(sigmoid(-fake))`.
pub fn dmd2_gan_critic_loss(real_logits: &[f32], fake_logits: &[f32]) -> FrameworkResult<f64> {
    let n = real_logits.len();
    if n == 0 || fake_logits.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("non-empty equal real/fake logits (real={n})"),
            actual: format!("fake={}", fake_logits.len()),
        });
    }
    ensure_finite_f32("dmd2_gan_critic_loss::real_logits", real_logits)?;
    ensure_finite_f32("dmd2_gan_critic_loss::fake_logits", fake_logits)?;
    let sum: f64 = real_logits
        .iter()
        .zip(fake_logits.iter())
        .map(|(&r, &f)| -log_sigmoid(r as f64) - log_sigmoid(-(f as f64)))
        .sum();
    ensure_finite_f64("dmd2_gan_critic_loss::loss", sum / (n as f64))
}

/// DMD2 non-saturating GAN generator loss: `-mean(log(sigmoid(fake_logits)))`.
pub fn dmd2_gan_generator_loss(fake_logits: &[f32]) -> FrameworkResult<f64> {
    if fake_logits.is_empty() {
        return Err(FrameworkError::EmptyBatch("dmd2_gan_generator_loss"));
    }
    ensure_finite_f32("dmd2_gan_generator_loss::fake_logits", fake_logits)?;
    let sum: f64 = fake_logits.iter().map(|&f| -log_sigmoid(f as f64)).sum();
    ensure_finite_f64(
        "dmd2_gan_generator_loss::loss",
        sum / (fake_logits.len() as f64),
    )
}

/// DMD regression anchor loss `0.5 * weight * mean((x_fake - x_teacher_ode)^2)`.
pub fn dmd_regression_anchor_loss(
    x_fake: &[f32],
    x_anchor: &[f32],
    weight: f64,
) -> FrameworkResult<(f64, Vec<f32>)> {
    let n = x_fake.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("dmd_regression_anchor_loss"));
    }
    if x_anchor.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} anchor elements"),
            actual: format!("{}", x_anchor.len()),
        });
    }
    ensure_finite_f32("dmd_regression_anchor_loss::x_fake", x_fake)?;
    ensure_finite_f32("dmd_regression_anchor_loss::x_anchor", x_anchor)?;
    ensure_finite_f64("dmd_regression_anchor_loss::weight", weight)?;
    let inv_n = 1.0 / (n as f64);
    let mut loss = 0.0;
    let mut grads = Vec::with_capacity(n);
    for i in 0..n {
        let d = (x_fake[i] as f64) - (x_anchor[i] as f64);
        loss += 0.5 * weight * d * d * inv_n;
        grads.push((weight * d * inv_n) as f32);
    }
    let loss = ensure_finite_f64("dmd_regression_anchor_loss::loss", loss)?;
    ensure_finite_f32("dmd_regression_anchor_loss::grads", &grads)?;
    Ok((loss, grads))
}

/// Continuous-time Consistency Model / sCM (TrigFlow) Pseudo-Huber consistency loss
/// with tangent-warmup weighting `w(t)`.
pub fn scm_consistency_loss(
    pred_t: &[f32],
    target_t_minus_dt: &[f32],
    huber_c: f64,
    weight: f64,
) -> FrameworkResult<(f64, Vec<f32>)> {
    let n = pred_t.len();
    if n == 0 {
        return Err(FrameworkError::EmptyBatch("scm_consistency_loss"));
    }
    if target_t_minus_dt.len() != n {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{n} target elements"),
            actual: format!("{}", target_t_minus_dt.len()),
        });
    }
    ensure_finite_f32("scm_consistency_loss::pred_t", pred_t)?;
    ensure_finite_f32("scm_consistency_loss::target_t_minus_dt", target_t_minus_dt)?;
    ensure_finite_f64("scm_consistency_loss::huber_c", huber_c)?;
    ensure_finite_f64("scm_consistency_loss::weight", weight)?;
    let c = huber_c.max(1e-5);
    let c2 = c * c;
    let inv_n = 1.0 / (n as f64);
    let mut loss = 0.0;
    let mut grads = Vec::with_capacity(n);
    for i in 0..n {
        let d = (pred_t[i] as f64) - (target_t_minus_dt[i] as f64);
        let root = (d * d + c2).sqrt();
        loss += weight * (root - c) * inv_n;
        grads.push((weight * (d / root) * inv_n) as f32);
    }
    let loss = ensure_finite_f64("scm_consistency_loss::loss", loss)?;
    ensure_finite_f32("scm_consistency_loss::grads", &grads)?;
    Ok((loss, grads))
}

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
