//! Native Qwen3.5 1-Step Multi-Token Prediction (MTP) Speculative Drafter (`mtp.*`).
//!
//! Official `Qwen/Qwen3.5-4B` bundles a dedicated 1-layer Full-Attention MTP drafter:
//! `mtp_in = fc(cat([ZeroCenteredRMSNorm(next_tok_embed), ZeroCenteredRMSNorm(prev_hidden)], -1))`
//! -> `mtp.layers.0` (Full Gated Attention + SwiGLU) -> `ZeroCenteredRMSNorm(mtp.norm)` -> tied `lm_head`.

use synop_compute::{
    cat_dim, qwen35_rmsnorm_zero_centered, ComputeContext, ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;

use crate::layers::SplitMix64;
use crate::qwen35::config::{Qwen35LayerType, Qwen35TextConfig};
use crate::qwen35::layers::{qwen35_linear, rand_weight, Qwen35DecoderLayer};

/// 1-step Multi-Token Prediction speculative drafting module (`mtp.*`).
pub struct Qwen35MtpHead {
    pub pre_fc_norm_embedding: DenseTensor, // [H] F32 Zero-Centered
    pub pre_fc_norm_hidden: DenseTensor,    // [H] F32 Zero-Centered
    pub fc: DenseTensor,                    // [H, 2*H]
    pub layer: Qwen35DecoderLayer,          // FullAttention layer (`mtp.layers.0`)
    pub norm: DenseTensor,                  // [H] F32 Zero-Centered
    pub eps: f32,
}

impl Qwen35MtpHead {
    pub fn new_random(
        ctx: &ComputeContext,
        cfg: &Qwen35TextConfig,
        weight_dtype: ScalarDType,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let h = cfg.hidden_size;
        let zeros_h = vec![0.0f32; h];
        let sc = (1.0f32 / ((2 * h) as f32).sqrt()) * 0.5;
        Ok(Self {
            pre_fc_norm_embedding: DenseTensor::from_f32_slice(ctx, &[h as i64], &zeros_h)?,
            pre_fc_norm_hidden: DenseTensor::from_f32_slice(ctx, &[h as i64], &zeros_h)?,
            fc: rand_weight(ctx, &[h as i64, (2 * h) as i64], sc, weight_dtype, rng)?,
            layer: Qwen35DecoderLayer::new_random(
                ctx,
                cfg,
                cfg.num_hidden_layers,
                Qwen35LayerType::FullAttention,
                weight_dtype,
                rng,
            )?,
            norm: DenseTensor::from_f32_slice(ctx, &[h as i64], &zeros_h)?,
            eps: cfg.rms_norm_eps,
        })
    }

    /// Fuses `[norm(next_tok_embed), norm(prev_hidden)] -> fc` to produce input `[B, S, H]` for `mtp.layers.0`.
    pub fn fuse_inputs(
        &self,
        ctx: &ComputeContext,
        next_tok_embed: &DenseTensor,
        prev_hidden: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let ne = qwen35_rmsnorm_zero_centered(ctx, next_tok_embed, &self.pre_fc_norm_embedding, self.eps)?;
        let nh = qwen35_rmsnorm_zero_centered(ctx, prev_hidden, &self.pre_fc_norm_hidden, self.eps)?;
        let cat = cat_dim(ctx, &[&ne, &nh], 2)?;
        qwen35_linear(ctx, &cat, &self.fc)
    }

    /// Applies final `mtp.norm` (`ZeroCenteredRMSNorm`).
    pub fn final_norm(&self, ctx: &ComputeContext, h: &DenseTensor) -> ComputeResult<DenseTensor> {
        qwen35_rmsnorm_zero_centered(ctx, h, &self.norm, self.eps)
    }
}
