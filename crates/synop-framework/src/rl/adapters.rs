//! First-party adapters bridging SynOP Layer 4 (`synop-model`) and Layer 5 (`synop-serve`)
//! to Layer 6 `synop::rl` SPIs, plus lightweight ergonomic helpers (`FnReward`, `NoOpWeightSync`,
//! `CachedRefPolicy`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_model::{AdapterBank, ModalityHash, WeightBank};
use synop_serve::{
    monotonic_now_ns, AdmissionRequest, RequestId, SeqId, ServingEngine, TokenStreamFrame,
    WeightHotSwapCoordinator,
};

use crate::core::config::{FrameworkError, FrameworkResult};
use crate::rl::space::{RolloutPrompt, RolloutSample, SamplePayload, TokenRollout};
use crate::rl::spi::{
    ReferencePolicy, RewardFn, RewardOutcome, RolloutBackend, WeightSyncPort, WeightSyncReceipt,
};

/// Closure-backed `RewardFn` for rapid custom verifier / heuristic / API integration.
pub struct FnReward<F>
where
    F: Fn(&[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> + Send + Sync,
{
    name: String,
    func: F,
}

impl<F> FnReward<F>
where
    F: Fn(&[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> + Send + Sync,
{
    pub fn new(name: impl Into<String>, func: F) -> Self {
        Self {
            name: name.into(),
            func,
        }
    }
}

impl<F> RewardFn for FnReward<F>
where
    F: Fn(&[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> + Send + Sync,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn score(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> {
        (self.func)(samples)
    }
}

/// Zero-overhead no-op `WeightSyncPort` for offline or single-process runs.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoOpWeightSync;

impl WeightSyncPort for NoOpWeightSync {
    fn sync_weights(
        &self,
        generation: u64,
        params: &BTreeMap<String, Vec<f32>>,
    ) -> FrameworkResult<WeightSyncReceipt> {
        Ok(WeightSyncReceipt {
            generation,
            synced_tensors: params.len(),
            backend_tag: "noop".to_owned(),
        })
    }
}

/// `ReferencePolicy` that reads pre-computed `ref_log_probs` directly from each `RolloutSample`
/// (avoids redundant forward passes when remote samplers/pre-processors already attach them).
#[derive(Debug, Default, Clone, Copy)]
pub struct CachedRefPolicy;

impl ReferencePolicy for CachedRefPolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            match &s.payload {
                SamplePayload::Tokens(tok) => {
                    if let Some(r) = &tok.ref_log_probs {
                        out.push(r.clone());
                    } else {
                        out.push(tok.old_log_probs.clone());
                    }
                }
                SamplePayload::Denoising(den) => {
                    if let Some(r) = &den.step_ref_log_probs {
                        out.push(r.clone());
                    } else {
                        out.push(den.step_log_probs.clone());
                    }
                }
                SamplePayload::Video(vid) => {
                    if let Some(r) = &vid.chunk_ref_log_probs {
                        out.push(r.clone());
                    } else {
                        out.push(vid.chunk_log_probs.clone());
                    }
                }
                SamplePayload::AudioLm(aud) => {
                    if let Some(flat) = aud.flatten_ref_log_probs() {
                        out.push(flat);
                    } else {
                        out.push(aud.flatten_old_log_probs());
                    }
                }
                SamplePayload::Control(tr) => out.push(vec![tr.log_prob]),
                SamplePayload::WorldImagination(w) => out.push(w.log_probs.clone()),
            }
        }
        Ok(out)
    }
}

/// Layer 4 adapter: 0-byte base-copy reference policy backed by `synop_model::AdapterBank`.
///
/// Supplies the immutable base `WeightBank` (with LoRA/DoRA/Steering disabled) to a caller-
/// provided scoring closure so KL regularization requires zero duplicated base weights.
pub struct LoraDisableRef<F>
where
    F: Fn(&WeightBank, &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> + Send + Sync,
{
    adapter_bank: Arc<AdapterBank>,
    scorer: F,
}

impl<F> LoraDisableRef<F>
where
    F: Fn(&WeightBank, &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> + Send + Sync,
{
    pub fn new(adapter_bank: Arc<AdapterBank>, scorer: F) -> Self {
        Self {
            adapter_bank,
            scorer,
        }
    }

    pub fn base_weight_epoch(&self) -> u64 {
        self.adapter_bank.base_weights().epoch()
    }
}

impl<F> ReferencePolicy for LoraDisableRef<F>
where
    F: Fn(&WeightBank, &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> + Send + Sync,
{
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let base_weights = self.adapter_bank.base_weights();
        (self.scorer)(base_weights.as_ref(), samples)
    }
}

/// Layer 5 adapter: bridges `synop_serve::ServingEngine::generate_rollout_batch` to
/// `synop::rl::RolloutBackend` with zero extra copies.
pub struct LocalServeRollout {
    engine: Arc<ServingEngine>,
    ctx: Arc<ComputeContext>,
    hidden_dim: usize,
    max_new_tokens: u32,
    max_steps: usize,
    tenant_id: u32,
    adapter_slot_id: Option<u64>,
    next_id: AtomicU64,
}

impl LocalServeRollout {
    pub fn new(
        engine: Arc<ServingEngine>,
        ctx: Arc<ComputeContext>,
        hidden_dim: usize,
        max_new_tokens: u32,
    ) -> Self {
        Self {
            engine,
            ctx,
            hidden_dim,
            max_new_tokens,
            max_steps: (max_new_tokens as usize).saturating_add(32),
            tenant_id: 1,
            adapter_slot_id: None,
            next_id: AtomicU64::new(1),
        }
    }

    pub fn with_adapter_slot(mut self, adapter_slot_id: Option<u64>) -> Self {
        self.adapter_slot_id = adapter_slot_id;
        self
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }
}

impl RolloutBackend for LocalServeRollout {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch("LocalServeRollout::generate"));
        }
        let mut reqs = Vec::with_capacity(prompts.len() * group_size);
        let mut meta_by_req: BTreeMap<u64, (u64, Vec<u32>)> = BTreeMap::new();
        let now = monotonic_now_ns();

        for prompt in prompts {
            let prompt_tokens = if prompt.token_ids.is_empty() {
                vec![1u32]
            } else {
                prompt.token_ids.clone()
            };
            for _ in 0..group_size {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                let req_id = RequestId::new(id).ok_or_else(|| {
                    FrameworkError::RolloutError("exhausted non-zero RequestId".to_owned())
                })?;
                let seq_id = SeqId::new(id).ok_or_else(|| {
                    FrameworkError::RolloutError("exhausted non-zero SeqId".to_owned())
                })?;
                reqs.push(AdmissionRequest {
                    req_id,
                    seq_id,
                    tenant_id: self.tenant_id,
                    priority: 1,
                    prompt_tokens: Arc::from(prompt_tokens.clone().into_boxed_slice()),
                    max_new_tokens: self.max_new_tokens.max(1),
                    adapter_slot_id: self.adapter_slot_id,
                    mm_hash: ModalityHash::NONE,
                    disagg_peer_id: None,
                    total_kv_layers: 1,
                    arrival_ns: now,
                    requires_hybrid_state: false,
                    has_guided_grammar: false,
                });
                meta_by_req.insert(id, (prompt.prompt_id, prompt_tokens.clone()));
            }
        }

        let frames = self
            .engine
            .generate_rollout_batch(&self.ctx, self.hidden_dim, &reqs, self.max_steps)
            .map_err(|e| FrameworkError::RolloutError(format!("ServingEngine rollout failed: {e}")))?;

        let mut grouped_frames: BTreeMap<u64, Vec<TokenStreamFrame>> = BTreeMap::new();
        for f in frames {
            grouped_frames.entry(f.req_id_raw).or_default().push(f);
        }

        let mut samples = Vec::with_capacity(reqs.len());
        for (req_raw, (group_id, prompt_ids)) in meta_by_req {
            let req_frames = grouped_frames.remove(&req_raw).unwrap_or_default();
            let mut response_ids = Vec::with_capacity(req_frames.len());
            let mut old_log_probs = Vec::with_capacity(req_frames.len());
            let mut finish_reason = "length".to_owned();
            for frame in req_frames {
                response_ids.push(frame.token_id);
                old_log_probs.push(frame.logprob().unwrap_or(0.0));
                if (frame.flags & TokenStreamFrame::FLAG_FINAL) != 0 {
                    finish_reason = format!("stop_code_{}", frame.finish_or_err_code);
                }
            }
            samples.push(RolloutSample::tokens(
                req_raw,
                group_id,
                TokenRollout {
                    prompt_ids,
                    response_ids,
                    old_log_probs,
                    ref_log_probs: None,
                    values: None,
                    finish_reason,
                },
            ));
        }
        Ok(samples)
    }
}

/// Layer 5 adapter: atomic weight hot-swap bridge into `synop_serve::WeightHotSwapCoordinator`.
///
/// Updates matching canonical parameters via `WeightBank::cow_replace`, pushes an atomic
/// cutover via `push_weight_cutover`, and commits immediately on success (rolling back on error).
pub struct HotSwapWeightSync {
    coordinator: Arc<WeightHotSwapCoordinator>,
    adapter_bank: Arc<AdapterBank>,
    ctx: Arc<ComputeContext>,
}

impl HotSwapWeightSync {
    pub fn new(
        coordinator: Arc<WeightHotSwapCoordinator>,
        adapter_bank: Arc<AdapterBank>,
        ctx: Arc<ComputeContext>,
    ) -> Self {
        Self {
            coordinator,
            adapter_bank,
            ctx,
        }
    }

    pub fn active_generation(&self) -> u64 {
        self.coordinator.current_weight_gen()
    }
}

impl WeightSyncPort for HotSwapWeightSync {
    fn sync_weights(
        &self,
        _generation: u64,
        params: &BTreeMap<String, Vec<f32>>,
    ) -> FrameworkResult<WeightSyncReceipt> {
        let base_bank = self.adapter_bank.base_weights();
        let path_registry = base_bank.registry().path_registry();
        let mut updates = Vec::new();

        for (name, values) in params {
            if let Some(pid) = path_registry.id_of(name) {
                let desc = path_registry.require(pid).map_err(|e| {
                    FrameworkError::WeightSyncError(format!("param lookup '{name}': {e:?}"))
                })?;
                if desc.numel != values.len() {
                    return Err(FrameworkError::ShapeMismatch {
                        expected: format!("{} elements for '{name}'", desc.numel),
                        actual: format!("{} elements", values.len()),
                    });
                }
                let tensor = DenseTensor::from_f32_slice(&self.ctx, &desc.shape, values)
                    .map_err(|e| {
                        FrameworkError::WeightSyncError(format!(
                            "tensor hydrate '{name}' failed: {e:?}"
                        ))
                    })?;
                updates.push((pid, tensor));
            }
        }

        let updated_bank = Arc::new(base_bank.cow_replace(&updates).map_err(|e| {
            FrameworkError::WeightSyncError(format!("WeightBank::cow_replace failed: {e:?}"))
        })?);
        let prev_gen = self.coordinator.current_weight_gen();
        let receipt = self
            .coordinator
            .push_weight_cutover(updated_bank, Some(prev_gen))
            .map_err(|e| {
                FrameworkError::WeightSyncError(format!("push_weight_cutover failed: {e}"))
            })?;
        self.coordinator
            .commit_weight_cutover(receipt.active_gen)
            .map_err(|e| {
                let _ = self.coordinator.rollback_weight_cutover();
                FrameworkError::WeightSyncError(format!("commit_weight_cutover failed: {e}"))
            })?;

        Ok(WeightSyncReceipt {
            generation: receipt.active_gen,
            synced_tensors: updates.len(),
            backend_tag: "synop_serve_hot_swap".to_owned(),
        })
    }
}
