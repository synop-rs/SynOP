use std::collections::BTreeMap;
use std::sync::Arc;
use synop_compute::{mean_dim, slice_dim, ComputeContext, DenseTensor};
use synop_dtype::PhiloxKey;
use synop_model::{ModelExecutor, NetRole, TokenizerBackend};
use synop_nn::{LinearAttention, TensorPacket};
use crate::core::decode::{
    LogitProcessorChain, SamplingParams, StatelessTokenSampler, StopCriteriaEvaluator, StopReason,
};
use crate::core::sched::{monotonic_now_ns, SeqId, ServeError, ServeResult};
use crate::exec::telemetry::LockFreeHdrHistogram;
use super::{PipelineKind, ServingPipeline, ServingRequest, ServingResponse};

// ============================================================================
// 1. AutoregressivePipeline (Causal LM / Enc-Dec / LinearAttention / VLM)
// ============================================================================

/// Autoregressive multi-step serving pipeline supporting:
/// - Optional multilingual [`TokenizerBackend`] encode/decode
/// - Multi-tenant `AdapterId` LoRA/DoRA/Steering via Layer 4 `ModelExecutor`
/// - Stateless Layer 0 `Philox4x32` sampling via Layer 5 [`StatelessTokenSampler`]
/// - Automatic O(1) recurrent state carryover (`state_out -> state_in`) for `LinearAttention`
///   (KDA / GDN / GDN-2 / GLA / DeltaNet / SSD) & `SsmBlock` backbones!
pub struct AutoregressivePipeline {
    executor: Arc<dyn ModelExecutor>,
    tokenizer: Option<Arc<dyn TokenizerBackend>>,
    sampler: StatelessTokenSampler,
    sampling_params: SamplingParams,
    stop_eval: StopCriteriaEvaluator,
    logits_role: NetRole,
    recurrent_role: NetRole,
    latency_hist: LockFreeHdrHistogram,
}

impl AutoregressivePipeline {
    pub fn new(
        executor: Arc<dyn ModelExecutor>,
        tokenizer: Option<Arc<dyn TokenizerBackend>>,
        sampling_params: SamplingParams,
        stop_eval: StopCriteriaEvaluator,
        root_seed: PhiloxKey,
    ) -> Self {
        Self {
            executor,
            tokenizer,
            sampler: StatelessTokenSampler::new(root_seed, LogitProcessorChain::new()),
            sampling_params,
            stop_eval,
            logits_role: NetRole::LM_HEAD,
            recurrent_role: NetRole::BACKBONE,
            latency_hist: LockFreeHdrHistogram::new(),
        }
    }

    pub fn with_roles(mut self, logits_role: NetRole, recurrent_role: NetRole) -> Self {
        self.logits_role = logits_role;
        self.recurrent_role = recurrent_role;
        self
    }

    pub fn latency_histogram(&self) -> &LockFreeHdrHistogram {
        &self.latency_hist
    }
}

impl ServingPipeline for AutoregressivePipeline {
    fn kind(&self) -> PipelineKind {
        PipelineKind::Autoregressive
    }

    fn name(&self) -> &'static str {
        "autoregressive_pipeline"
    }

    fn execute(&self, ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse> {
        let t0 = monotonic_now_ns();
        let mut history = req.prompt_tokens.clone();
        if history.is_empty() {
            if let (Some(tok), Some(txt)) = (&self.tokenizer, &req.prompt_text) {
                history = tok.encode(txt, false)?;
            }
        }

        let steps = req.max_steps.max(1);
        let seq_id = SeqId::new(req.request_id.raw()).ok_or(ServeError::InvalidConfig {
            reason: "request_id must be non-zero",
        })?;
        let mut generated = Vec::with_capacity(steps);
        let mut cur_inputs = req.inputs.clone();
        let mut last_outputs = BTreeMap::new();
        let mut cum_logprob = 0.0f32;

        for step in 0..steps {
            let outs = self
                .executor
                .forward_dag_ports_for_adapter(ctx, &cur_inputs, req.adapter_id)?;

            // Extract last-position logits [vocab] from `logits_role` (`LM_HEAD` or fallback `BACKBONE`)
            let logits_pkt = outs
                .get(&self.logits_role)
                .or_else(|| outs.get(&NetRole::BACKBONE))
                .ok_or(ServeError::InvalidConfig {
                    reason: "AutoregressivePipeline missing logits role in DAG outputs",
                })?;
            let logits_t = logits_pkt
                .get(TensorPacket::PORT_LOGITS)
                .or_else(|| logits_pkt.get(TensorPacket::PORT_OUTPUT))
                .ok_or(ServeError::InvalidConfig {
                    reason: "AutoregressivePipeline missing logits/output tensor",
                })?;

            // Slice last token of batch 0 -> [vocab]
            let vocab = logits_t.dims()[logits_t.rank() - 1];
            let all_logits = logits_t.to_f32_vec(ctx)?;
            let last_slice = if logits_t.rank() == 3 {
                let s_len = logits_t.dims()[1];
                let off = (s_len - 1) * vocab;
                &all_logits[off..off + vocab]
            } else if logits_t.rank() == 2 {
                &all_logits[..vocab]
            } else {
                &all_logits[..vocab]
            };
            let mut step_logits = last_slice.to_vec();

            let mut params = self.sampling_params;
            params.seed = req.seed;
            let outcome = self.sampler.sample_host_step(
                seq_id,
                step as u64,
                generated.len() as u32,
                cum_logprob,
                &history,
                &params,
                None,
                &self.stop_eval,
                &mut step_logits,
            )?;
            cum_logprob = outcome.cumulative_logprob;
            generated.push(outcome.token_id);
            history.push(outcome.token_id);

            // Carry O(1) recurrent state (`LinearAttention` KDA/GDN/GDN-2 / SSM) into next decode step!
            if let Some(rec_pkt) = outs.get(&self.recurrent_role) {
                if let Some(st_out) = rec_pkt.get(LinearAttention::PORT_STATE_OUT) {
                    cur_inputs
                        .entry(self.recurrent_role)
                        .or_default()
                        .insert(LinearAttention::PORT_STATE_IN, st_out.clone());
                }
            }
            last_outputs = outs;

            if outcome.stop_reason() != StopReason::NotStopped {
                break;
            }
            if let Some(tok) = &self.tokenizer {
                if tok.special_ids().eos == Some(outcome.token_id) {
                    break;
                }
            }
        }

        let decoded_text = if let Some(tok) = &self.tokenizer {
            Some(tok.decode(&generated, true)?)
        } else {
            None
        };
        let latency_us = monotonic_now_ns().saturating_sub(t0) / 1_000;
        self.latency_hist.record_us(latency_us);
        let deadline_met = req.deadline_us.is_none_or(|d| latency_us <= d);

        Ok(ServingResponse {
            request_id: req.request_id,
            pipeline_kind: PipelineKind::Autoregressive,
            steps_executed: generated.len(),
            generated_tokens: generated,
            decoded_text,
            outputs: last_outputs,
            trajectory: Vec::new(),
            latency_us,
            deadline_met,
            safety_clamped: false,
            emergency_fallback: false,
        })
    }
}

// ============================================================================
// 2. EncoderPipeline (BERT / XLM-R / mBERT / BGE / E5 Embedding & Reranker)
// ============================================================================

/// Pooling strategy for [`EncoderPipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderPoolingMode {
    MeanPool,
    ClsFirstToken,
    LastToken,
}

/// Single-pass bidirectional embedding / reranker serving pipeline with configurable pooling
/// and optional L2 unit normalization (for cosine similarity retrieval).
pub struct EncoderPipeline {
    executor: Arc<dyn ModelExecutor>,
    encoder_role: NetRole,
    pooling: EncoderPoolingMode,
    l2_normalize: bool,
    latency_hist: LockFreeHdrHistogram,
}

impl EncoderPipeline {
    pub fn new(
        executor: Arc<dyn ModelExecutor>,
        encoder_role: NetRole,
        pooling: EncoderPoolingMode,
        l2_normalize: bool,
    ) -> Self {
        Self {
            executor,
            encoder_role,
            pooling,
            l2_normalize,
            latency_hist: LockFreeHdrHistogram::new(),
        }
    }

    pub fn latency_histogram(&self) -> &LockFreeHdrHistogram {
        &self.latency_hist
    }
}

impl ServingPipeline for EncoderPipeline {
    fn kind(&self) -> PipelineKind {
        PipelineKind::Encoder
    }

    fn name(&self) -> &'static str {
        "encoder_pipeline"
    }

    fn execute(&self, ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse> {
        let t0 = monotonic_now_ns();
        let mut outs = self
            .executor
            .forward_dag_ports_for_adapter(ctx, &req.inputs, req.adapter_id)?;
        let enc_out = outs
            .get(&self.encoder_role)
            .and_then(|p| p.get(TensorPacket::PORT_OUTPUT))
            .ok_or(ServeError::InvalidConfig {
                reason: "EncoderPipeline missing encoder_role output",
            })?
            .clone();

        let pooled = if enc_out.rank() == 3 {
            let s = enc_out.dims()[1];
            match self.pooling {
                EncoderPoolingMode::MeanPool => mean_dim(ctx, &enc_out, 1, false)?,
                EncoderPoolingMode::ClsFirstToken => {
                    let b = enc_out.dims()[0];
                    let d = enc_out.dims()[2];
                    slice_dim(ctx, &enc_out, 1, 0, 1)?.reshape(&[b as i64, d as i64])?
                }
                EncoderPoolingMode::LastToken => {
                    let b = enc_out.dims()[0];
                    let d = enc_out.dims()[2];
                    slice_dim(ctx, &enc_out, 1, s - 1, s)?.reshape(&[b as i64, d as i64])?
                }
            }
        } else {
            enc_out
        };

        let emb = if self.l2_normalize && pooled.rank() == 2 {
            let (b, d) = (pooled.dims()[0], pooled.dims()[1]);
            let mut vals = pooled.to_f32_vec(ctx)?;
            for row in vals.chunks_exact_mut(d) {
                let row_f64: Vec<f64> = row.iter().map(|&v| v as f64).collect();
                let norm = (synop_math::vector_norm(&row_f64, synop_math::NormKind::L2)
                    .unwrap_or(0.0) as f32)
                    .max(1e-12);
                for v in row.iter_mut() {
                    *v /= norm;
                }
            }
            DenseTensor::from_f32_slice(ctx, &[b as i64, d as i64], &vals)?
        } else {
            pooled
        };

        outs.entry(self.encoder_role)
            .or_default()
            .insert(TensorPacket::PORT_LATENT, emb.clone());

        let latency_us = monotonic_now_ns().saturating_sub(t0) / 1_000;
        self.latency_hist.record_us(latency_us);
        let deadline_met = req.deadline_us.is_none_or(|d| latency_us <= d);

        Ok(ServingResponse {
            request_id: req.request_id,
            pipeline_kind: PipelineKind::Encoder,
            generated_tokens: Vec::new(),
            decoded_text: None,
            outputs: outs,
            trajectory: vec![emb],
            steps_executed: 1,
            latency_us,
            deadline_met,
            safety_clamped: false,
            emergency_fallback: false,
        })
    }
}
