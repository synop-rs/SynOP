use crate::core::config::{FrameworkError, FrameworkResult};

use super::policy::{
    clamped_exp, ensure_finite_f32, ensure_finite_f64, ensure_finite_scalar, kl_divergence,
    log_sigmoid, sigmoid, validate_policy_loss_output, KlEstimator, PolicyLossOutput,
};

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
