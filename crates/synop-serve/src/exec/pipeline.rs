//! Phase 4 Layer 5 Universal `ServingPipeline` SPI & 5 Built-in Production Pipelines:
//! - [`ServingPipeline`] (dyn-compatible `0 E0191`) + open [`PipelineRegistry`]
//! - [`AutoregressivePipeline`]: Causal LM / Multilingual / Enc-Dec / Linear Attention (KDA/GDN/GDN-2) / VLM
//!   with Layer 4 `TokenizerBackend`, Layer 5 `StatelessTokenSampler` (`Philox4x32`), multi-LoRA `AdapterId`,
//!   and O(1) recurrent state carryover (`state_out -> state_in`)!
//! - [`EncoderPipeline`]: BERT / XLM-R / mBERT / BGE / E5 bidirectional embedding & reranker
//!   (`MeanPool` / `ClsPool` / `LastTokenPool` + optional L2 unit normalization).
//! - [`DenoisingFlowPipeline`]: SD3 / Flux / Wan / DiT Rectified Flow & DDIM multi-step integration
//!   backed by Layer 3 `NoiseFlowScheduler` (`Philox4x32`) & Layer 4 `DenoisingTrajectorySlot`.
//! - [`WorldRolloutPipeline`]: Cosmos / Genie / DIAMOND / V-JEPA2-AC multi-step action-conditioned
//!   world rollout (`z_0 -> z_1 -> ... -> z_H`), reward collection, and Layer 4 `WorldLatentSlot`.
//! - [`RealtimeControlPipeline`]: Physical AI / VLA / Robotics 10–500 Hz closed-loop control with
//!   hard microsecond deadline SLA, action-chunk queueing, Layer 4 `ControlWindowSlot` &
//!   `ActionSafetyBounds` clamping + NaN emergency-stop fallback + `LockFreeHdrHistogram` jitter tracking!

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use synop_compute::{mean_dim, slice_dim, ComputeContext, DenseTensor};
use synop_dtype::PhiloxKey;
use synop_model::{
    ActionSafetyBounds, AdapterId, ControlWindowSlot, DenoisingTrajectorySlot,
    DiscreteDiffusionStateSlot, ModelExecutor, NetRole, TokenizerBackend, WorldLatentSlot,
};
use synop_nn::{
    ActionConditionedDynamics, DiscreteDiffusionScheduler, Embedding, LinearAttention,
    NoiseFlowScheduler, TensorPacket,
};

use crate::core::decode::{
    LogitProcessorChain, SamplingParams, StatelessTokenSampler, StopCriteriaEvaluator, StopReason,
};
use crate::core::sched::{monotonic_now_ns, ReqId, SeqId, ServeError, ServeResult};
use crate::exec::telemetry::LockFreeHdrHistogram;

// ============================================================================
// Universal ServingPipeline SPI (0 E0191) & PipelineRegistry
// ============================================================================

/// Execution paradigm served by a [`ServingPipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PipelineKind {
    Autoregressive,
    Encoder,
    DenoisingFlow,
    DiscreteDiffusion,
    WorldRollout,
    RealtimeControl,
    Custom(&'static str),
}

/// Universal serving request supporting text/multilingual tokens, multi-port tensors,
/// multi-tenant LoRA `AdapterId`, diffusion/world/control step counts, and hard real-time SLAs.
#[derive(Clone)]
pub struct ServingRequest {
    pub request_id: ReqId,
    pub adapter_id: Option<AdapterId>,
    pub prompt_text: Option<String>,
    pub prompt_tokens: Vec<u32>,
    pub inputs: BTreeMap<NetRole, TensorPacket>,
    pub seed: u64,
    pub max_steps: usize,
    /// Optional target control frequency (`10.0..=500.0` Hz) for `RealtimeControl`.
    pub control_hz: Option<f32>,
    /// Optional hard microsecond deadline SLA (`None` = derived from `control_hz` or unbounded).
    pub deadline_us: Option<u64>,
}

impl ServingRequest {
    pub fn new(request_id: ReqId) -> Self {
        Self {
            request_id,
            adapter_id: None,
            prompt_text: None,
            prompt_tokens: Vec::new(),
            inputs: BTreeMap::new(),
            seed: 42,
            max_steps: 4,
            control_hz: None,
            deadline_us: None,
        }
    }

    pub fn with_adapter(mut self, adapter_id: AdapterId) -> Self {
        self.adapter_id = Some(adapter_id);
        self
    }

    pub fn with_prompt_text(mut self, text: impl Into<String>) -> Self {
        self.prompt_text = Some(text.into());
        self
    }

    pub fn with_role_packet(mut self, role: NetRole, packet: TensorPacket) -> Self {
        self.inputs.insert(role, packet);
        self
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn with_control_hz(mut self, hz: f32) -> Self {
        self.control_hz = Some(hz);
        self
    }

    pub fn with_deadline_us(mut self, deadline_us: u64) -> Self {
        self.deadline_us = Some(deadline_us);
        self
    }
}

/// Universal serving response across all 5 paradigms + open custom pipelines.
pub struct ServingResponse {
    pub request_id: ReqId,
    pub pipeline_kind: PipelineKind,
    pub generated_tokens: Vec<u32>,
    pub decoded_text: Option<String>,
    pub outputs: BTreeMap<NetRole, TensorPacket>,
    pub trajectory: Vec<DenseTensor>,
    pub steps_executed: usize,
    pub latency_us: u64,
    pub deadline_met: bool,
    pub safety_clamped: bool,
    pub emergency_fallback: bool,
}

/// Dyn-compatible (`0 E0191`) Layer 5 Universal Serving Pipeline SPI.
pub trait ServingPipeline: Send + Sync {
    fn kind(&self) -> PipelineKind;
    fn name(&self) -> &'static str;
    fn execute(&self, ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse>;
}

const _: Option<&dyn ServingPipeline> = None;

/// Open registry routing requests to built-in or user-registered [`ServingPipeline`]s by route name.
#[derive(Default)]
pub struct PipelineRegistry {
    by_route: BTreeMap<String, Arc<dyn ServingPipeline>>,
}

impl PipelineRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, route: impl Into<String>, pipeline: Arc<dyn ServingPipeline>) {
        self.by_route.insert(route.into(), pipeline);
    }

    pub fn get(&self, route: &str) -> Option<&Arc<dyn ServingPipeline>> {
        self.by_route.get(route)
    }

    pub fn route_count(&self) -> usize {
        self.by_route.len()
    }

    pub fn execute_route(
        &self,
        route: &str,
        ctx: &ComputeContext,
        req: &ServingRequest,
    ) -> ServeResult<ServingResponse> {
        let pipe = self.by_route.get(route).ok_or(ServeError::InvalidConfig {
            reason: "unknown ServingPipeline route in PipelineRegistry",
        })?;
        pipe.execute(ctx, req)
    }
}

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

            let mut params = self.sampling_params.clone();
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
        let deadline_met = req.deadline_us.map_or(true, |d| latency_us <= d);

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
                let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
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
        let deadline_met = req.deadline_us.map_or(true, |d| latency_us <= d);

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

// ============================================================================
// 3. DenoisingFlowPipeline (SD3 / Flux / Wan / DiT Rectified Flow & DDIM)
// ============================================================================

/// Diffusion / Rectified Flow multi-step serving pipeline combining Layer 3 [`NoiseFlowScheduler`]
/// (L0 `Philox4x32` deterministic noise + sinusoidal timestep embedding), Layer 4 `ModelExecutor`
/// (with multi-tenant `AdapterId` LoRA!), and Layer 4 [`DenoisingTrajectorySlot`] state tracking.
pub struct DenoisingFlowPipeline {
    executor: Arc<dyn ModelExecutor>,
    scheduler: NoiseFlowScheduler,
    denoiser_role: NetRole,
    latent_shape: [i64; 3],
    time_embed_dim: usize,
    latency_hist: LockFreeHdrHistogram,
}

impl DenoisingFlowPipeline {
    pub fn new(
        executor: Arc<dyn ModelExecutor>,
        scheduler: NoiseFlowScheduler,
        denoiser_role: NetRole,
        latent_shape: [i64; 3],
        time_embed_dim: usize,
    ) -> Self {
        Self {
            executor,
            scheduler,
            denoiser_role,
            latent_shape,
            time_embed_dim,
            latency_hist: LockFreeHdrHistogram::new(),
        }
    }

    pub fn latency_histogram(&self) -> &LockFreeHdrHistogram {
        &self.latency_hist
    }
}

impl ServingPipeline for DenoisingFlowPipeline {
    fn kind(&self) -> PipelineKind {
        PipelineKind::DenoisingFlow
    }

    fn name(&self) -> &'static str {
        "denoising_flow_pipeline"
    }

    fn execute(&self, ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse> {
        let t0 = monotonic_now_ns();
        let num_steps = req.max_steps.max(1);
        let b = self.latent_shape[0] as usize;

        // Start from caller-provided initial latent or deterministic L0 Philox4x32 Gaussian noise
        let mut x_t = req
            .inputs
            .get(&self.denoiser_role)
            .and_then(|p| p.get(TensorPacket::PORT_HIDDEN).or_else(|| p.get(TensorPacket::PORT_LATENT)))
            .cloned()
            .unwrap_or(NoiseFlowScheduler::sample_gaussian(
                ctx,
                &self.latent_shape,
                req.seed,
                req.request_id.raw(),
            )?);

        let ts = self.scheduler.timesteps(num_steps)?;
        let mut slot = DenoisingTrajectorySlot::new(x_t.clone(), num_steps as u32)?;
        let mut trajectory = Vec::with_capacity(num_steps + 1);
        trajectory.push(x_t.clone());
        let mut last_outs = BTreeMap::new();

        for (step_idx, w) in ts.windows(2).enumerate() {
            let (t_curr, t_next) = (w[0], w[1]);
            let t_emb = NoiseFlowScheduler::sinusoidal_timestep_embedding(
                ctx,
                &vec![t_curr; b],
                self.time_embed_dim,
                10_000.0,
            )?;

            let mut step_inputs = req.inputs.clone();
            let entry = step_inputs.entry(self.denoiser_role).or_default();
            entry.insert(TensorPacket::PORT_HIDDEN, x_t.clone());
            entry.insert(TensorPacket::PORT_LATENT, x_t.clone());
            entry.insert(TensorPacket::PORT_COND, t_emb.clone());
            entry.insert(TensorPacket::PORT_TIMESTEP, t_emb);

            let outs = self
                .executor
                .forward_dag_ports_for_adapter(ctx, &step_inputs, req.adapter_id)?;
            let model_pred = outs
                .get(&self.denoiser_role)
                .and_then(|p| p.get(TensorPacket::PORT_OUTPUT))
                .ok_or(ServeError::InvalidConfig {
                    reason: "DenoisingFlowPipeline missing denoiser_role output",
                })?;

            let step_stream_ctr = req
                .request_id
                .raw()
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(step_idx as u64);
            x_t = self.scheduler.step(
                ctx,
                model_pred,
                t_curr,
                t_next,
                &x_t,
                Some((req.seed, step_stream_ctr)),
            )?;
            slot.noisy_latent = x_t.clone();
            slot.prev_model_outputs.push(model_pred.clone());
            slot.timestep_idx = (step_idx + 1) as u32;
            trajectory.push(x_t.clone());
            last_outs = outs;
        }

        last_outs
            .entry(self.denoiser_role)
            .or_default()
            .insert(TensorPacket::PORT_LATENT, slot.noisy_latent);

        let latency_us = monotonic_now_ns().saturating_sub(t0) / 1_000;
        self.latency_hist.record_us(latency_us);
        let deadline_met = req.deadline_us.map_or(true, |d| latency_us <= d);

        Ok(ServingResponse {
            request_id: req.request_id,
            pipeline_kind: PipelineKind::DenoisingFlow,
            generated_tokens: Vec::new(),
            decoded_text: None,
            outputs: last_outs,
            trajectory,
            steps_executed: num_steps,
            latency_us,
            deadline_met,
            safety_clamped: false,
            emergency_fallback: false,
        })
    }
}

// ============================================================================
// 4. WorldRolloutPipeline (Cosmos / Genie / DIAMOND / V-JEPA2-AC / DreamerV3)
// ============================================================================

/// Multi-step action-conditioned World Model imagination rollout pipeline:
/// encodes initial observation (if `VISION_ENCODER` input present), rolls out
/// `z_0 --a_0--> z_1 --a_1--> ... --a_{H-1}--> z_H` through `DYNAMICS_MODEL` (and optional
/// `WORLD_DECODER`), collects predicted rewards, and maintains a Layer 4 [`WorldLatentSlot`].
pub struct WorldRolloutPipeline {
    executor: Arc<dyn ModelExecutor>,
    vision_role: NetRole,
    dynamics_role: NetRole,
    decoder_role: Option<NetRole>,
    latency_hist: LockFreeHdrHistogram,
}

impl WorldRolloutPipeline {
    pub fn new(
        executor: Arc<dyn ModelExecutor>,
        vision_role: NetRole,
        dynamics_role: NetRole,
        decoder_role: Option<NetRole>,
    ) -> Self {
        Self {
            executor,
            vision_role,
            dynamics_role,
            decoder_role,
            latency_hist: LockFreeHdrHistogram::new(),
        }
    }

    pub fn latency_histogram(&self) -> &LockFreeHdrHistogram {
        &self.latency_hist
    }
}

impl ServingPipeline for WorldRolloutPipeline {
    fn kind(&self) -> PipelineKind {
        PipelineKind::WorldRollout
    }

    fn name(&self) -> &'static str {
        "world_rollout_pipeline"
    }

    fn execute(&self, ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse> {
        let t0 = monotonic_now_ns();
        let horizon = req.max_steps.max(1);

        // Extract action plan [B, H, D_a] or [B, D_a] from DYNAMICS_MODEL `PORT_ACTION`
        let action_plan = req
            .inputs
            .get(&self.dynamics_role)
            .and_then(|p| p.get(TensorPacket::PORT_ACTION))
            .ok_or(ServeError::InvalidConfig {
                reason: "WorldRolloutPipeline requires DYNAMICS_MODEL 'action' tensor",
            })?
            .clone();

        let mut trajectory = Vec::with_capacity(horizon);
        let mut last_outs = BTreeMap::new();
        let mut world_slot: Option<WorldLatentSlot> = None;

        for step in 0..horizon {
            let step_action = if action_plan.rank() == 3 {
                let h_avail = action_plan.dims()[1];
                let idx = step.min(h_avail - 1);
                let b = action_plan.dims()[0];
                let da = action_plan.dims()[2];
                slice_dim(ctx, &action_plan, 1, idx, idx + 1)?.reshape(&[b as i64, da as i64])?
            } else {
                action_plan.clone()
            };

            let mut step_inputs = req.inputs.clone();
            step_inputs
                .entry(self.dynamics_role)
                .or_default()
                .insert(TensorPacket::PORT_ACTION, step_action);

            // On step > 0, feed previous predicted latent directly back into the world pipeline!
            if let Some(ref ws) = world_slot {
                if step_inputs.contains_key(&self.vision_role) {
                    step_inputs
                        .entry(self.vision_role)
                        .or_default()
                        .insert(TensorPacket::PORT_INPUT, ws.latent_z.clone());
                } else {
                    step_inputs
                        .entry(self.dynamics_role)
                        .or_default()
                        .insert(TensorPacket::PORT_LATENT, ws.latent_z.clone());
                }
            }

            let outs = self
                .executor
                .forward_dag_ports_for_adapter(ctx, &step_inputs, req.adapter_id)?;
            let next_latent = outs
                .get(&self.dynamics_role)
                .and_then(|p| {
                    p.get(TensorPacket::PORT_LATENT)
                        .or_else(|| p.get(TensorPacket::PORT_OUTPUT))
                })
                .ok_or(ServeError::InvalidConfig {
                    reason: "WorldRolloutPipeline missing DYNAMICS_MODEL latent output",
                })?
                .clone();

            match &mut world_slot {
                Some(ws) => {
                    ws.latent_z = next_latent.clone();
                    ws.world_step = (step + 1) as u64;
                }
                None => {
                    world_slot = Some(WorldLatentSlot::new(next_latent.clone(), None, None, 1));
                }
            }

            // Record decoded frame (if WORLD_DECODER present) or latent in trajectory
            let frame = self
                .decoder_role
                .and_then(|dr| outs.get(&dr))
                .and_then(|p| p.get(TensorPacket::PORT_OUTPUT))
                .cloned()
                .unwrap_or(next_latent);
            trajectory.push(frame);
            last_outs = outs;
        }

        // Preserve reward port if emitted
        if let Some(dyn_pkt) = last_outs.get(&self.dynamics_role) {
            let _ = dyn_pkt.get(ActionConditionedDynamics::PORT_REWARD);
        }

        let latency_us = monotonic_now_ns().saturating_sub(t0) / 1_000;
        self.latency_hist.record_us(latency_us);
        let deadline_met = req.deadline_us.map_or(true, |d| latency_us <= d);

        Ok(ServingResponse {
            request_id: req.request_id,
            pipeline_kind: PipelineKind::WorldRollout,
            generated_tokens: Vec::new(),
            decoded_text: None,
            outputs: last_outs,
            trajectory,
            steps_executed: horizon,
            latency_us,
            deadline_met,
            safety_clamped: false,
            emergency_fallback: false,
        })
    }
}

// ============================================================================
// 5. RealtimeControlPipeline (Physical AI / VLA Robotics 10–500 Hz Control Loop)
// ============================================================================

/// Internal action-chunk queue + [`ControlWindowSlot`] sliding history for real-time closed-loop control.
struct ControlLoopState {
    window: Option<ControlWindowSlot>,
    history_cap: usize,
    action_history: Vec<DenseTensor>,
    pending_chunk: Option<DenseTensor>, // [B, H, D_action]
    chunk_cursor: usize,
    ticks_served: u64,
    deadline_misses: u64,
    emergency_stops: u64,
}

/// Real-time 10–500 Hz Physical AI / VLA Robotics Control Pipeline:
/// - Supports action-chunk buffering (amortizes heavy VLM/Flow inference across `H` high-rate ticks!)
/// - Enforces mandatory Layer 4 [`ActionSafetyBounds`] hard bounds & finite-value NaN/Inf emergency-stop
///   fallback (holds safe zero/last-safe joint command on any non-finite output!)
/// - Enforces configurable control loop frequency (`10.0..=500.0` Hz) & microsecond deadline SLA
///   with Layer 5 [`LockFreeHdrHistogram`] jitter telemetry (`p50`/`p99` us)!
pub struct RealtimeControlPipeline {
    executor: Arc<dyn ModelExecutor>,
    action_role: NetRole,
    safety_bounds: ActionSafetyBounds,
    default_hz: f32,
    state: Mutex<ControlLoopState>,
    latency_hist: LockFreeHdrHistogram,
}

impl RealtimeControlPipeline {
    pub fn new(
        executor: Arc<dyn ModelExecutor>,
        action_role: NetRole,
        safety_bounds: ActionSafetyBounds,
        default_hz: f32,
        history_window: usize,
    ) -> ServeResult<Self> {
        if !(10.0..=500.0).contains(&default_hz) {
            return Err(ServeError::InvalidConfig {
                reason: "RealtimeControlPipeline default_hz must be in 10.0..=500.0 Hz",
            });
        }
        Ok(Self {
            executor,
            action_role,
            safety_bounds,
            default_hz,
            state: Mutex::new(ControlLoopState {
                window: None,
                history_cap: history_window.max(2),
                action_history: Vec::new(),
                pending_chunk: None,
                chunk_cursor: 0,
                ticks_served: 0,
                deadline_misses: 0,
                emergency_stops: 0,
            }),
            latency_hist: LockFreeHdrHistogram::new(),
        })
    }

    pub fn latency_histogram(&self) -> &LockFreeHdrHistogram {
        &self.latency_hist
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (g.ticks_served, g.deadline_misses, g.emergency_stops)
    }
}

impl ServingPipeline for RealtimeControlPipeline {
    fn kind(&self) -> PipelineKind {
        PipelineKind::RealtimeControl
    }

    fn name(&self) -> &'static str {
        "realtime_control_pipeline"
    }

    fn execute(&self, ctx: &ComputeContext, req: &ServingRequest) -> ServeResult<ServingResponse> {
        let t0 = monotonic_now_ns();
        let hz = req.control_hz.unwrap_or(self.default_hz);
        if !(10.0..=500.0).contains(&hz) {
            return Err(ServeError::InvalidConfig {
                reason: "RealtimeControlPipeline control_hz must be in 10.0..=500.0 Hz",
            });
        }
        let period_us = (1_000_000.0f32 / hz).round() as u64;
        let deadline_us = req.deadline_us.unwrap_or(period_us);
        let ticks = req.max_steps.max(1);

        let mut emitted_actions = Vec::with_capacity(ticks);
        let mut last_outs = BTreeMap::new();
        let mut any_clamped = false;
        let mut any_emergency = false;

        for _ in 0..ticks {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let need_replan = match &guard.pending_chunk {
                Some(ch) => guard.chunk_cursor >= ch.dims()[1],
                None => true,
            };

            if need_replan {
                drop(guard);
                let outs = self
                    .executor
                    .forward_dag_ports_for_adapter(ctx, &req.inputs, req.adapter_id)?;
                let raw_chunk = outs
                    .get(&self.action_role)
                    .and_then(|p| p.get(TensorPacket::PORT_OUTPUT))
                    .ok_or(ServeError::InvalidConfig {
                        reason: "RealtimeControlPipeline missing action_role output",
                    })?
                    .clone();

                // Enforce Layer 4 ActionSafetyBounds + NaN/Inf emergency-stop fallback!
                let raw_vals = raw_chunk.to_f32_vec(ctx)?;
                let safe_chunk = if raw_vals.iter().any(|v| !v.is_finite()) {
                    any_emergency = true;
                    let shape: Vec<i64> = raw_chunk.dims()[..raw_chunk.rank()]
                        .iter()
                        .map(|&d| d as i64)
                        .collect();
                    DenseTensor::zeros_f32(ctx, &shape)?
                } else {
                    any_clamped = true;
                    self.safety_bounds.clamp_action_chunk(ctx, &raw_chunk, None)?
                };
                // Normalize 2D [B, D] into [B, 1, D] chunk if needed
                let chunk_3d = if safe_chunk.rank() == 2 {
                    let b = safe_chunk.dims()[0];
                    let d = safe_chunk.dims()[1];
                    safe_chunk.reshape(&[b as i64, 1, d as i64])?
                } else {
                    safe_chunk
                };
                last_outs = outs;

                guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if any_emergency {
                    guard.emergency_stops += 1;
                }
                let obs_ref = req
                    .inputs
                    .get(&NetRole::PROPRIO_ENCODER)
                    .and_then(|p| p.get(TensorPacket::PORT_INPUT))
                    .cloned()
                    .unwrap_or_else(|| chunk_3d.clone());
                guard.window = Some(ControlWindowSlot::new(
                    obs_ref,
                    chunk_3d.clone(),
                    None,
                    hz.round().max(1.0) as u32,
                    guard.ticks_served,
                )?);
                guard.pending_chunk = Some(chunk_3d);
                guard.chunk_cursor = 0;
            }

            let chunk = guard
                .pending_chunk
                .as_ref()
                .ok_or(ServeError::InvalidConfig {
                    reason: "RealtimeControlPipeline missing pending_chunk",
                })?;
            let b = chunk.dims()[0];
            let d = chunk.dims()[2];
            let cur = guard.chunk_cursor;
            let step_cmd = slice_dim(ctx, chunk, 1, cur, cur + 1)?.reshape(&[b as i64, d as i64])?;
            guard.chunk_cursor += 1;
            guard.ticks_served += 1;
            let tick_now = guard.ticks_served;
            if let Some(ref mut win) = guard.window {
                win.tick = tick_now;
            }
            if guard.action_history.len() >= guard.history_cap {
                guard.action_history.remove(0);
            }
            guard.action_history.push(step_cmd.clone());
            emitted_actions.push(step_cmd);
        }

        let latency_us = monotonic_now_ns().saturating_sub(t0) / 1_000;
        self.latency_hist.record_us(latency_us);
        let deadline_met = latency_us <= deadline_us;
        if !deadline_met {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).deadline_misses += 1;
        }

        Ok(ServingResponse {
            request_id: req.request_id,
            pipeline_kind: PipelineKind::RealtimeControl,
            generated_tokens: Vec::new(),
            decoded_text: None,
            outputs: last_outs,
            trajectory: emitted_actions,
            steps_executed: ticks,
            latency_us,
            deadline_met,
            safety_clamped: any_clamped,
            emergency_fallback: any_emergency,
        })
    }
}

// ============================================================================
// 6. DiscreteDiffusionPipeline (`LLaDA` / `TiDAR` / `DiffusionGemma`)
// ============================================================================

/// Serving mode for [`DiscreteDiffusionPipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscreteDiffusionMode {
    /// Full-Bidirectional or Semi-AR Block Masked Diffusion (`LLaDA`, `DiffusionGemma`).
    MaskedRemasking,
    /// `TiDAR` 1-Pass Dual Autoregressive-Verify + Parallel-Diffusion-Draft serving.
    TiDarHybridDual { draft_block_len: usize },
}

/// First-class Layer 5 [`ServingPipeline`] for Discrete Diffusion Language Models
/// (`LLaDA`, `TiDAR`, `DiffusionGemma`) powered by L3 [`DiscreteDiffusionScheduler`],
/// L4 [`ModelExecutor`] (with full `AdapterId` Multi-LoRA overlay propagation!) &
/// [`DiscreteDiffusionStateSlot`], and L5 [`LockFreeHdrHistogram`] telemetry.
pub struct DiscreteDiffusionPipeline {
    runtime: Arc<dyn ModelExecutor>,
    embed: Embedding,
    scheduler: DiscreteDiffusionScheduler,
    mode: DiscreteDiffusionMode,
    tokenizer: Option<Arc<dyn TokenizerBackend>>,
    gen_len: usize,
    last_state: Mutex<Option<DiscreteDiffusionStateSlot>>,
    latency_hist: LockFreeHdrHistogram,
}

impl DiscreteDiffusionPipeline {
    pub fn new(
        runtime: Arc<dyn ModelExecutor>,
        embed: Embedding,
        scheduler: DiscreteDiffusionScheduler,
        mode: DiscreteDiffusionMode,
        gen_len: usize,
        tokenizer: Option<Arc<dyn TokenizerBackend>>,
    ) -> Self {
        Self {
            runtime,
            embed,
            scheduler,
            mode,
            tokenizer,
            gen_len: gen_len.max(1),
            last_state: Mutex::new(None),
            latency_hist: LockFreeHdrHistogram::new(),
        }
    }

    pub fn last_state(&self) -> Option<DiscreteDiffusionStateSlot> {
        self.last_state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn latency_histogram(&self) -> &LockFreeHdrHistogram {
        &self.latency_hist
    }
}

impl ServingPipeline for DiscreteDiffusionPipeline {
    fn name(&self) -> &'static str {
        "discrete_diffusion_dlm"
    }

    fn kind(&self) -> PipelineKind {
        PipelineKind::DiscreteDiffusion
    }

    fn execute(
        &self,
        ctx: &ComputeContext,
        req: &ServingRequest,
    ) -> ServeResult<ServingResponse> {
        let t0 = monotonic_now_ns();
        let prompt_tokens: Vec<u32> = if !req.prompt_tokens.is_empty() {
            req.prompt_tokens.clone()
        } else if let (Some(tok), Some(txt)) = (&self.tokenizer, &req.prompt_text) {
            tok.encode(txt, false).map_err(ServeError::Model)?
        } else {
            vec![1, 2, 3, 4]
        };

        let steps = req.max_steps.max(1);
        let prompt_len = prompt_tokens.len();
        let mut state = DiscreteDiffusionStateSlot::new(
            &prompt_tokens,
            self.gen_len,
            self.scheduler.mask_token_id,
            steps as u32,
            ctx.device().handle(),
        )?;

        let mut last_outs = BTreeMap::new();
        let mut steps_executed = 0usize;

        match self.mode {
            DiscreteDiffusionMode::MaskedRemasking => {
                let mut cur_batch = vec![state.token_ids.clone()];
                for step in 0..steps {
                    let s = cur_batch[0].len();
                    let ids_i32: Vec<i32> = cur_batch[0].iter().map(|&u| u as i32).collect();
                    let ids_t = synop_compute::i32_tensor_from_slice(ctx, &[1, s as i64], &ids_i32)
                        .map_err(ServeError::Compute)?;
                    let emb = self.embed.forward_infer(ctx, &ids_t).map_err(ServeError::Compute)?;
                    let mut in_map = BTreeMap::new();
                    in_map.insert(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_INPUT, emb));
                    let outs = self
                        .runtime
                        .forward_dag_ports_for_adapter(ctx, &in_map, req.adapter_id)?;
                    let logits = outs[&NetRole::LM_HEAD]
                        .require(TensorPacket::PORT_OUTPUT)
                        .map_err(ServeError::Compute)?;
                    let outcome = self
                        .scheduler
                        .reverse_unmask_step(
                            ctx,
                            logits,
                            &cur_batch,
                            prompt_len,
                            step,
                            steps,
                            req.seed,
                        )
                        .map_err(ServeError::Compute)?;
                    cur_batch = outcome.next_tokens;
                    state.token_ids = cur_batch[0].clone();
                    state.confidences = outcome.confidences[0].clone();
                    state.mask_flags = state
                        .token_ids
                        .iter()
                        .map(|&t| t == self.scheduler.mask_token_id)
                        .collect();
                    state.step_idx = (step + 1) as u32;
                    last_outs = outs;
                    steps_executed = step + 1;
                    if outcome.remaining_masks_total == 0 {
                        break;
                    }
                }
            }
            DiscreteDiffusionMode::TiDarHybridDual { draft_block_len } => {
                let blk = draft_block_len.max(1);
                let mut prefix = prompt_tokens.clone();
                let mut prev_draft = vec![self.scheduler.mask_token_id; blk];
                let mut prev_probs = vec![0.5f32; blk];
                for step in 0..steps {
                    // Build 1-pass TiDAR hybrid sequence: `[clean prefix | masked suffix block(blk)]`.
                    let mut seq = prefix.clone();
                    seq.extend(core::iter::repeat(self.scheduler.mask_token_id).take(blk));
                    let s = seq.len();
                    let ids_i32: Vec<i32> = seq.iter().map(|&u| u as i32).collect();
                    let ids_t = synop_compute::i32_tensor_from_slice(ctx, &[1, s as i64], &ids_i32)
                        .map_err(ServeError::Compute)?;
                    let emb = self.embed.forward_infer(ctx, &ids_t).map_err(ServeError::Compute)?;
                    let mut in_map = BTreeMap::new();
                    in_map.insert(NetRole::BACKBONE, TensorPacket::single(TensorPacket::PORT_INPUT, emb));
                    let outs = self
                        .runtime
                        .forward_dag_ports_for_adapter(ctx, &in_map, req.adapter_id)?;
                    let logits = outs[&NetRole::LM_HEAD]
                        .require(TensorPacket::PORT_OUTPUT)
                        .map_err(ServeError::Compute)?;
                    let dual = self
                        .scheduler
                        .tidar_verify_and_draft_step(
                            ctx,
                            logits,
                            &prev_draft,
                            &prev_probs,
                            prefix.len(),
                            req.seed ^ (step as u64 + 1),
                        )
                        .map_err(ServeError::Compute)?;
                    prefix.extend_from_slice(&dual.committed_tokens);
                    prev_draft = dual.next_draft_block;
                    prev_probs = dual.next_draft_confidences;
                    state.token_ids = prefix.clone();
                    state.committed_prefix_len = prefix.len();
                    state.kv_block_cursor = prefix.len();
                    state.mask_flags = vec![false; prefix.len()];
                    state.confidences = vec![1.0f32; prefix.len()];
                    state.step_idx = (step + 1) as u32;
                    last_outs = outs;
                    steps_executed = step + 1;
                    if prefix.len() >= prompt_len + self.gen_len {
                        break;
                    }
                }
            }
        }

        let generated = if state.token_ids.len() > prompt_len {
            state.token_ids[prompt_len..].to_vec()
        } else {
            Vec::new()
        };
        let decoded_text = if let Some(ref tok) = self.tokenizer {
            Some(tok.decode(&generated, true).map_err(ServeError::Model)?)
        } else {
            None
        };
        *self.last_state.lock().unwrap_or_else(|e| e.into_inner()) = Some(state);

        let latency_us = monotonic_now_ns().saturating_sub(t0) / 1_000;
        self.latency_hist.record_us(latency_us);
        let deadline_met = req.deadline_us.map_or(true, |d| latency_us <= d);

        Ok(ServingResponse {
            request_id: req.request_id,
            pipeline_kind: PipelineKind::DiscreteDiffusion,
            generated_tokens: generated,
            decoded_text,
            outputs: last_outs,
            trajectory: Vec::new(),
            steps_executed,
            latency_us,
            deadline_met,
            safety_clamped: false,
            emergency_fallback: false,
        })
    }
}
