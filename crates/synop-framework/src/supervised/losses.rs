//! Supervised fine-tuning losses (`sft_masked_ce_loss`).

use crate::core::config::{FrameworkError, FrameworkResult};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64};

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
        return Err(FrameworkError::EmptyBatch(
            "sft_masked_ce_loss (0 masked tokens)",
        ));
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
