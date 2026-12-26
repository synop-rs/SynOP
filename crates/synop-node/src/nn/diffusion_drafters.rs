use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_nn::{
    dloop_stage_confidence, ConditionedDiTBlock, ConditionedDiTConfig, DFlashBlockDiffusionDrafter,
    DLoopConfidenceMetric, DSparkConfidenceDrafter, DiscreteDiffusionScheduler, DraftContext,
    DraftProposal, MtpModuleChain, NoiseFlowScheduler, NoopParamOverlay, SpeculativeDrafter,
    SplitMix64, StaticVerificationScheduler,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

// ============================================================================
// Diffusion, Flow & Discrete Diffusion + Speculative Drafters
// ============================================================================

#[napi]
pub struct NativeNoiseFlowScheduler {
    inner: NoiseFlowScheduler,
}

#[napi]
impl NativeNoiseFlowScheduler {
    #[napi(factory)]
    pub fn rectified_flow(shift: Option<f64>) -> Result<Self> {
        Ok(Self {
            inner: NoiseFlowScheduler::rectified_flow(shift.unwrap_or(1.0) as f32)
                .map_err(compute_err)?,
        })
    }
    #[napi(factory)]
    pub fn ddim_default(num_train_steps: Option<u32>, eta: Option<f64>) -> Result<Self> {
        Ok(Self {
            inner: NoiseFlowScheduler::ddim_default(
                num_train_steps.unwrap_or(1000) as usize,
                eta.unwrap_or(0.0) as f32,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn timesteps(&self, num_inference_steps: u32) -> Result<Float32Array> {
        Ok(Float32Array::new(
            self.inner
                .timesteps(num_inference_steps as usize)
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn add_noise(
        &self,
        clean_x0: &NativeTensor,
        noise: &NativeTensor,
        t_norm: f64,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .add_noise(&ctx, clean_x0.tensor_ref()?, noise.tensor_ref()?, t_norm as f32)
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn step(
        &self,
        model_output: &NativeTensor,
        t_curr: f64,
        t_next: f64,
        x_t: &NativeTensor,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .step(
                    &ctx,
                    model_output.tensor_ref()?,
                    t_curr as f32,
                    t_next as f32,
                    x_t.tensor_ref()?,
                    None,
                )
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn sample_logit_normal_timesteps(
        &self,
        batch: u32,
        mean: Option<f64>,
        std: Option<f64>,
        seed: Option<BigInt>,
        step_idx: Option<BigInt>,
    ) -> Float32Array {
        Float32Array::new(NoiseFlowScheduler::sample_logit_normal_timesteps(
            batch as usize,
            mean.unwrap_or(0.0) as f32,
            std.unwrap_or(1.0) as f32,
            seed.map_or(42u64, |b| b.get_u64().1),
            step_idx.map_or(0u64, |b| b.get_u64().1),
        ))
    }
    #[napi]
    pub fn sinusoidal_timestep_embedding(
        &self,
        timesteps: Float32Array,
        dim: u32,
        max_period: Option<f64>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            NoiseFlowScheduler::sinusoidal_timestep_embedding(
                &ctx,
                timesteps.as_ref(),
                dim as usize,
                max_period.unwrap_or(10000.0) as f32,
            )
            .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeConditionedDiTBlock {
    inner: ConditionedDiTBlock,
}

#[napi]
impl NativeConditionedDiTBlock {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        d_cond: u32,
        n_heads: u32,
        d_ff: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = ConditionedDiTConfig::standard(
            d_model as usize,
            d_cond as usize,
            n_heads as usize,
            d_ff.unwrap_or(d_model * 4) as usize,
        );
        Ok(Self {
            inner: ConditionedDiTBlock::new(&ctx, &cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, hidden: &NativeTensor, cond: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_dit_with_overlay(
                    &ctx,
                    hidden.tensor_ref()?,
                    cond.tensor_ref()?,
                    None,
                    None,
                    None,
                    "",
                    &NoopParamOverlay,
                )
                .map_err(compute_err)?,
        ))
    }
}

#[napi(object)]
pub struct MaskedDiffusionElboResult {
    pub loss: f64,
    pub masked_count: u32,
}

#[napi(object)]
pub struct CorruptTokensResult {
    pub corrupted_ids: Vec<u32>,
    pub mask_flags: Vec<bool>,
}

#[napi]
pub struct NativeDiscreteDiffusionScheduler {
    inner: DiscreteDiffusionScheduler,
}

#[napi]
impl NativeDiscreteDiffusionScheduler {
    #[napi(factory)]
    pub fn llada_default(vocab_size: u32, mask_token_id: u32) -> Self {
        Self {
            inner: DiscreteDiffusionScheduler::llada_default(vocab_size as usize, mask_token_id),
        }
    }
    #[napi(factory)]
    pub fn diffusion_gemma_default(
        vocab_size: u32,
        mask_token_id: u32,
        block_size: u32,
    ) -> Self {
        Self {
            inner: DiscreteDiffusionScheduler::diffusion_gemma_default(
                vocab_size as usize,
                mask_token_id,
                block_size as usize,
            ),
        }
    }
    #[napi(factory)]
    pub fn tidar_default(vocab_size: u32, mask_token_id: u32) -> Self {
        Self {
            inner: DiscreteDiffusionScheduler::tidar_default(vocab_size as usize, mask_token_id),
        }
    }
    #[napi]
    pub fn forward_corrupt_tokens(
        &self,
        clean_ids: Vec<u32>,
        prompt_len: u32,
        t: f64,
        seed: Option<BigInt>,
    ) -> CorruptTokensResult {
        let (corrupted_ids, mask_flags) = self.inner.forward_corrupt_tokens(
            &clean_ids,
            prompt_len as usize,
            t as f32,
            seed.map_or(42u64, |b| b.get_u64().1),
        );
        CorruptTokensResult {
            corrupted_ids,
            mask_flags,
        }
    }
    #[napi]
    pub fn compute_masked_diffusion_elbo_loss(
        &self,
        logits: &NativeTensor,
        clean_ids: Vec<Vec<u32>>,
        mask_flags: Vec<Vec<bool>>,
        t: f64,
    ) -> Result<MaskedDiffusionElboResult> {
        let ctx = cpu_ctx()?;
        let (loss, masked_count) = self
            .inner
            .compute_masked_diffusion_elbo_loss(
                &ctx,
                logits.tensor_ref()?,
                &clean_ids,
                &mask_flags,
                t as f32,
            )
            .map_err(compute_err)?;
        Ok(MaskedDiffusionElboResult {
            loss: loss as f64,
            masked_count: masked_count as u32,
        })
    }
}

#[napi(object)]
pub struct MtpTrainingLossResult {
    pub total_loss: f64,
    pub depth_losses: Float32Array,
}

#[napi(object)]
pub struct DraftProposalInfo {
    pub draft_tokens: Vec<Vec<u32>>,
    pub step_confidences: Vec<Vec<f64>>,
    pub drafter_forward_passes: u32,
}

fn to_draft_info(prop: DraftProposal) -> DraftProposalInfo {
    DraftProposalInfo {
        draft_tokens: prop.draft_tokens,
        step_confidences: prop
            .step_confidences
            .into_iter()
            .map(|row| row.into_iter().map(|v| v as f64).collect())
            .collect(),
        drafter_forward_passes: prop.drafter_forward_passes as u32,
    }
}

#[napi]
pub struct NativeMtpModuleChain {
    inner: MtpModuleChain,
}

#[napi]
impl NativeMtpModuleChain {
    #[napi(constructor)]
    pub fn new(
        vocab_size: u32,
        d_model: u32,
        depth: Option<u32>,
        loss_weight: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: MtpModuleChain::new(
                &ctx,
                vocab_size as usize,
                d_model as usize,
                depth.unwrap_or(3) as usize,
                loss_weight.unwrap_or(0.3) as f32,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn propose_draft(
        &self,
        last_hidden: &NativeTensor,
        anchor_tokens: Vec<u32>,
        draft_len: Option<u32>,
    ) -> Result<DraftProposalInfo> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.tensor_ref()?.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler {
            draft_len: draft_len.unwrap_or(3) as usize,
        };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(to_draft_info(prop))
    }
    #[napi]
    pub fn compute_mtp_training_loss(
        &self,
        h_seq: &NativeTensor,
        token_ids: Vec<Vec<u32>>,
    ) -> Result<MtpTrainingLossResult> {
        let ctx = cpu_ctx()?;
        let (total_loss, depth_losses) = self
            .inner
            .compute_mtp_training_loss(&ctx, h_seq.tensor_ref()?, &token_ids)
            .map_err(compute_err)?;
        Ok(MtpTrainingLossResult {
            total_loss: total_loss as f64,
            depth_losses: Float32Array::new(depth_losses),
        })
    }
}

#[napi]
pub struct NativeDFlashBlockDiffusionDrafter {
    inner: DFlashBlockDiffusionDrafter,
}

#[napi]
impl NativeDFlashBlockDiffusionDrafter {
    #[napi(constructor)]
    pub fn new(
        vocab_size: u32,
        d_model: u32,
        block_len: Option<u32>,
        num_injected_layers: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: DFlashBlockDiffusionDrafter::new(
                &ctx,
                vocab_size as usize,
                d_model as usize,
                block_len.unwrap_or(4) as usize,
                num_injected_layers.unwrap_or(2) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn propose_draft(
        &self,
        last_hidden: &NativeTensor,
        anchor_tokens: Vec<u32>,
        draft_len: Option<u32>,
    ) -> Result<DraftProposalInfo> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.tensor_ref()?.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler {
            draft_len: draft_len.unwrap_or(4) as usize,
        };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(to_draft_info(prop))
    }
}

#[napi]
pub struct NativeDSparkConfidenceDrafter {
    inner: DSparkConfidenceDrafter,
}

#[napi]
impl NativeDSparkConfidenceDrafter {
    #[napi(constructor)]
    pub fn new(
        vocab_size: u32,
        d_model: u32,
        low_rank: Option<u32>,
        max_steps: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: DSparkConfidenceDrafter::new(
                &ctx,
                vocab_size as usize,
                d_model as usize,
                low_rank.unwrap_or(16) as usize,
                max_steps.unwrap_or(6) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn propose_draft(
        &self,
        last_hidden: &NativeTensor,
        anchor_tokens: Vec<u32>,
        draft_len: Option<u32>,
    ) -> Result<DraftProposalInfo> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.tensor_ref()?.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler {
            draft_len: draft_len.unwrap_or(4) as usize,
        };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(to_draft_info(prop))
    }
}

fn parse_dloop_confidence_metric(metric: &str) -> Result<DLoopConfidenceMetric> {
    match metric.trim().to_ascii_lowercase().as_str() {
        "sum_log_prob" | "sum-log-prob" | "sumlogprob" => Ok(DLoopConfidenceMetric::SumLogProb),
        "mean_log_prob" | "mean-log-prob" | "meanlogprob" => Ok(DLoopConfidenceMetric::MeanLogProb),
        "product_prob" | "product-prob" | "productprob" => Ok(DLoopConfidenceMetric::ProductProb),
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unknown DLoop confidence metric '{other}' (expected 'sum_log_prob', 'mean_log_prob', or 'product_prob')"
            ),
        )),
    }
}

/// Computes the exact NAVER AI Lab DLoop stage confidence score over drafted token probabilities
/// under `'sum_log_prob'` (default), `'mean_log_prob'`, or `'product_prob'`.
#[napi(js_name = "nnDloopStageConfidence")]
pub fn nn_dloop_stage_confidence(probs: Vec<f64>, metric: Option<String>) -> Result<f64> {
    let parsed_metric =
        parse_dloop_confidence_metric(metric.as_deref().unwrap_or("sum_log_prob"))?;
    let mut probs_f32 = Vec::with_capacity(probs.len());
    for &p in &probs {
        if !p.is_finite() {
            return Err(Error::new(
                Status::InvalidArg,
                "dloopStageConfidence encountered non-finite probability",
            ));
        }
        if p < 0.0 {
            return Err(Error::new(
                Status::InvalidArg,
                "dloopStageConfidence requires non-negative probabilities",
            ));
        }
        let pf = p as f32;
        if !pf.is_finite() {
            return Err(Error::new(
                Status::InvalidArg,
                "dloopStageConfidence encountered probability overflowing f32",
            ));
        }
        probs_f32.push(pf);
    }
    let score = dloop_stage_confidence(&probs_f32, parsed_metric).map_err(compute_err)?;
    Ok(score as f64)
}
