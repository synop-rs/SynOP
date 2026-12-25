use synop_math::{log_sigmoid_f64 as log_sigmoid, sigmoid_f64 as sigmoid};

use crate::core::config::{FrameworkError, FrameworkResult};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64};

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

/// Diffusion-DPO / Flow-DPO velocity/noise MSE preference margin loss:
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
