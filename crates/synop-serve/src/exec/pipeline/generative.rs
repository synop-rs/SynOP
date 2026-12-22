use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use synop_compute::ComputeContext;
use synop_model::{
    DenoisingTrajectorySlot, DiscreteDiffusionStateSlot, ModelExecutor, NetRole, TokenizerBackend,
};
use synop_nn::{DiscreteDiffusionScheduler, Embedding, NoiseFlowScheduler, TensorPacket};
use crate::core::sched::{monotonic_now_ns, ServeError, ServeResult};
use crate::exec::telemetry::LockFreeHdrHistogram;
use super::{PipelineKind, ServingPipeline, ServingRequest, ServingResponse};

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
