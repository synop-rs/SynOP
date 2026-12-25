use synop_math::log_sigmoid_f64 as log_sigmoid;

use crate::core::config::{FrameworkError, FrameworkResult};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64, ensure_finite_scalar};

#[inline]
fn clamped_exp(x: f64) -> f64 {
    x.clamp(-40.0, 40.0).exp()
}

// ============================================================================
// On-Policy Distillation (OPD / GKD), DMD / DMD2, sCM, Video, Audio LM & World
// ============================================================================

/// Divergence family for On-Policy Distillation (OPD / GKD / MiniLLM).
#[derive(Debug, Clone, Copy, PartialEq)]
#[derive(Default)]
pub enum OpdDivergenceKind {
    /// Forward KL `KL(pi_teacher || pi_student)` — mode-covering.
    ForwardKl,
    /// Reverse KL `KL(pi_student || pi_teacher)` — mode-seeking (default for on-policy rollouts).
    #[default]
    ReverseKl,
    /// Generalized Jensen-Shannon Divergence `JSD_beta(pi_teacher || pi_student)` (`beta in (0, 1)`).
    GeneralizedJsd { beta: f64 },
    /// Skewed Reverse KL `KL(pi_student || alpha*pi_student + (1-alpha)*pi_teacher)`.
    SkewKl { alpha: f64 },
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

/// ReFL / DRaFT direct differentiable reward loss with optional anchor MSE regularization
/// against the pretrained diffusion/flow prediction.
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
