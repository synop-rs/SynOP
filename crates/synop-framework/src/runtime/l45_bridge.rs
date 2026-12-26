//! Open Layer 6 (`synop-framework`) <-> Layer 4+5 (`synop-model` × `synop-serve`) Bridge.
//!
//! Connects Layer 6 RL trainers directly to Layer 5's extensible [`UnifiedRuntimeHub`] and
//! Layer 4's 3-way split (`WeightBank`, `AdapterBank`, `StateBank`):
//! - [`UnifiedHubRolloutBackend`]: invokes named serving capabilities with automatic role-to-adapter
//!   resolution and optional O(1) CoW `StateBank` branch fork/discard per rollout sample.
//! - [`UnifiedHubRefPolicy`]: scores frozen reference log-probabilities over the 0-byte base
//!   `WeightBank` (`policy_slot: None`, `role_tag: None`, `metadata["mode"] = "score_ref"`).
//! - [`UnifiedHubWeightSync`]: atomically publishes trained adapter parameters into Layer 4
//!   `AdapterBank` and commits via Layer 5 `WeightHotSwapCoordinator` through
//!   `UnifiedRuntimeHub::hot_swap_role_policy`.
//! - [`SynopPolicyWeightBus`]: lightweight thread-safe (`RwLock`) generation-stamped in-process
//!   `WeightSyncPort` for multi-worker and multi-agent parameter synchronization.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use synop_compute::ComputeContext;
use synop_model::{AdapterSlot, StateBranchId};
use synop_serve::{CapabilityInvokeRequest, UnifiedRuntimeHub};

use crate::core::config::{FrameworkError, FrameworkResult};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_scalar};
use crate::rl::space::{AgenticTrajectory, RolloutPrompt, RolloutSample, SamplePayload};
use crate::rl::spi::{ReferencePolicy, RolloutBackend, WeightSyncPort, WeightSyncReceipt};

/// Layer 6 `RolloutBackend` backed by Layer 4+5 [`UnifiedRuntimeHub`].
///
/// For each `(prompt, group_idx)` sample:
/// 1. Optionally performs an O(1) CoW `fork_branch(root_branch, ...)` in Layer 4 `StateBank`.
/// 2. Invokes the named `ServingCapabilityProvider` with `policy_slot: None` and `role_tag` so
///    the hub automatically resolves the active adapter slot for that role.
/// 3. Wraps output tokens, log-probs, loss mask (defaulting to all `1`s if empty), and
///    `policy_epoch` into a [`RolloutSample::agentic`] trajectory.
/// 4. Always discards any forked CoW branch before returning so no state leaks.
pub struct UnifiedHubRolloutBackend {
    hub: Arc<UnifiedRuntimeHub>,
    ctx: Arc<ComputeContext>,
    capability_name: String,
    role_tag: Option<String>,
    max_steps: usize,
    root_branch: Option<StateBranchId>,
    next_id: AtomicU64,
}

impl UnifiedHubRolloutBackend {
    pub fn new(
        hub: Arc<UnifiedRuntimeHub>,
        ctx: Arc<ComputeContext>,
        capability_name: impl Into<String>,
    ) -> Self {
        Self {
            hub,
            ctx,
            capability_name: capability_name.into(),
            role_tag: None,
            max_steps: 64,
            root_branch: None,
            next_id: AtomicU64::new(1),
        }
    }

    pub fn with_role_tag(mut self, role_tag: impl Into<String>) -> Self {
        self.role_tag = Some(role_tag.into());
        self
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps.max(1);
        self
    }

    pub fn with_root_branch(mut self, root_branch: StateBranchId) -> Self {
        self.root_branch = Some(root_branch);
        self
    }

    pub fn hub(&self) -> &Arc<UnifiedRuntimeHub> {
        &self.hub
    }

    pub fn capability_name(&self) -> &str {
        &self.capability_name
    }

    pub fn role_tag(&self) -> Option<&str> {
        self.role_tag.as_deref()
    }

    pub fn root_branch(&self) -> Option<StateBranchId> {
        self.root_branch
    }
}

impl RolloutBackend for UnifiedHubRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch(
                "UnifiedHubRolloutBackend::generate",
            ));
        }

        let mut samples = Vec::with_capacity(prompts.len().saturating_mul(group_size));

        for prompt in prompts {
            for g in 0..group_size {
                let req_id = self.next_id.fetch_add(1, Ordering::Relaxed);
                let forked_branch = if let Some(root) = self.root_branch {
                    let tag = format!("rollout_{}_{}_{}", prompt.prompt_id, g, req_id);
                    let child = self.hub.fork_branch(root, &tag).map_err(|e| {
                        FrameworkError::RolloutError(format!(
                            "UnifiedRuntimeHub::fork_branch failed: {e}"
                        ))
                    })?;
                    Some(child)
                } else {
                    None
                };

                let mut req = CapabilityInvokeRequest::new(req_id, req_id)
                    .with_token_ids(prompt.token_ids.clone())
                    .with_continuous_input(prompt.conditioning.clone())
                    .with_max_steps(self.max_steps);
                req.policy_slot = None;
                req.role_tag = self.role_tag.clone();
                if let Some(branch) = forked_branch {
                    req.branch_id = Some(branch);
                }
                for (k, v) in &prompt.metadata {
                    req.metadata.insert(k.clone(), v.clone());
                }
                req.metadata
                    .entry("prompt_id".to_owned())
                    .or_insert_with(|| prompt.prompt_id.to_string());
                req.metadata
                    .entry("group_index".to_owned())
                    .or_insert_with(|| g.to_string());

                let invoke_res = self.hub.invoke(&self.capability_name, &self.ctx, &req);

                if let Some(branch) = forked_branch {
                    let discard_res = self.hub.discard_branch(branch);
                    if invoke_res.is_ok() {
                        discard_res.map_err(|e| {
                            FrameworkError::RolloutError(format!(
                                "UnifiedRuntimeHub::discard_branch failed: {e}"
                            ))
                        })?;
                    }
                }

                let out = invoke_res.map_err(|e| {
                    FrameworkError::RolloutError(format!(
                        "UnifiedRuntimeHub::invoke('{}') failed: {e}",
                        self.capability_name
                    ))
                })?;

                let seq_len = out.token_ids.len();
                let old_log_probs = if out.token_log_probs.len() == seq_len {
                    out.token_log_probs
                } else if out.token_log_probs.is_empty() {
                    vec![0.0f32; seq_len]
                } else {
                    return Err(FrameworkError::ShapeMismatch {
                        expected: format!("token_log_probs length {seq_len}"),
                        actual: format!("{}", out.token_log_probs.len()),
                    });
                };
                ensure_finite_f32("UnifiedHubRolloutBackend::token_log_probs", &old_log_probs)?;

                let loss_mask = if out.token_loss_mask.is_empty() {
                    vec![1u8; seq_len]
                } else if out.token_loss_mask.len() == seq_len {
                    out.token_loss_mask
                } else {
                    return Err(FrameworkError::ShapeMismatch {
                        expected: format!("token_loss_mask length {seq_len}"),
                        actual: format!("{}", out.token_loss_mask.len()),
                    });
                };

                let values = match out.value_estimate {
                    Some(v) => {
                        let v = ensure_finite_scalar("UnifiedHubRolloutBackend::value_estimate", v)?;
                        Some(vec![v; seq_len])
                    }
                    None => None,
                };

                let agent_roles = self.role_tag.iter().cloned().collect();
                let traj = AgenticTrajectory {
                    prompt_ids: prompt.token_ids.clone(),
                    response_ids: out.token_ids,
                    old_log_probs,
                    ref_log_probs: None,
                    values,
                    loss_mask,
                    turn_boundaries: Vec::new(),
                    turn_rewards: Vec::new(),
                    agent_roles,
                    policy_generation: out.policy_epoch,
                    finish_reason: "stop".to_owned(),
                };

                let mut sample = RolloutSample::agentic(req_id, prompt.prompt_id, traj);
                if let Some(ref role) = self.role_tag {
                    sample.metadata.insert("role_tag".to_owned(), role.clone());
                }
                if out.safety_clamped {
                    sample
                        .metadata
                        .insert("safety_clamped".to_owned(), "true".to_owned());
                }
                samples.push(sample);
            }
        }

        Ok(samples)
    }
}

/// Layer 6 `ReferencePolicy` invoking [`UnifiedRuntimeHub`] with `policy_slot: None` and
/// `role_tag: None` (0-byte frozen Layer 4 `WeightBank` reference) and
/// `metadata["mode"] = "score_ref"`.
pub struct UnifiedHubRefPolicy {
    hub: Arc<UnifiedRuntimeHub>,
    ctx: Arc<ComputeContext>,
    capability_name: String,
    next_id: AtomicU64,
}

impl UnifiedHubRefPolicy {
    pub fn new(
        hub: Arc<UnifiedRuntimeHub>,
        ctx: Arc<ComputeContext>,
        capability_name: impl Into<String>,
    ) -> Self {
        Self {
            hub,
            ctx,
            capability_name: capability_name.into(),
            next_id: AtomicU64::new(1),
        }
    }

    pub fn hub(&self) -> &Arc<UnifiedRuntimeHub> {
        &self.hub
    }

    pub fn capability_name(&self) -> &str {
        &self.capability_name
    }
}

impl ReferencePolicy for UnifiedHubRefPolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let mut results = Vec::with_capacity(samples.len());

        for sample in samples {
            let req_id = self.next_id.fetch_add(1, Ordering::Relaxed);
            let (token_ids, continuous_input, expected_len) = match &sample.payload {
                SamplePayload::Agentic(ag) => (
                    ag.response_ids.clone(),
                    Vec::new(),
                    ag.response_ids.len(),
                ),
                SamplePayload::Tokens(tok) => (
                    tok.response_ids.clone(),
                    Vec::new(),
                    tok.response_ids.len(),
                ),
                SamplePayload::ActionChunk(ac) => (Vec::new(), ac.action_chunk.clone(), 1usize),
                SamplePayload::Denoising(den) => (
                    Vec::new(),
                    den.final_sample.clone(),
                    den.step_log_probs.len(),
                ),
                SamplePayload::Video(vid) => (
                    Vec::new(),
                    vid.conditioning.clone(),
                    vid.chunk_log_probs.len(),
                ),
                SamplePayload::AudioLm(aud) => (
                    aud.text_ids.clone(),
                    Vec::new(),
                    aud.flatten_old_log_probs().len(),
                ),
                SamplePayload::Control(tr) => (Vec::new(), tr.obs.clone(), 1usize),
                SamplePayload::WorldImagination(w) => (Vec::new(), Vec::new(), w.log_probs.len()),
            };

            let mut req = CapabilityInvokeRequest::new(req_id, req_id)
                .with_token_ids(token_ids)
                .with_continuous_input(continuous_input)
                .with_max_steps(expected_len.max(1))
                .with_metadata("mode", "score_ref")
                .with_metadata("sample_id", sample.sample_id.to_string())
                .with_metadata("group_id", sample.group_id.to_string());
            // Explicitly force 0-byte frozen Layer 4 WeightBank reference (no adapter overlay).
            req.policy_slot = None;
            req.role_tag = None;

            let out = self
                .hub
                .invoke(&self.capability_name, &self.ctx, &req)
                .map_err(|e| {
                    FrameworkError::PolicyError(format!(
                        "UnifiedHubRefPolicy invoke('{}') failed: {e}",
                        self.capability_name
                    ))
                })?;

            if out.token_log_probs.len() != expected_len {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{expected_len} ref_log_probs from '{}'", self.capability_name),
                    actual: format!("{} ref_log_probs", out.token_log_probs.len()),
                });
            }
            ensure_finite_f32("UnifiedHubRefPolicy::ref_log_probs", &out.token_log_probs)?;
            results.push(out.token_log_probs);
        }

        Ok(results)
    }
}

/// Layer 6 `WeightSyncPort` publishing updated policy parameters atomically into Layer 4
/// `AdapterBank` and Layer 5 `WeightHotSwapCoordinator` via [`UnifiedRuntimeHub::hot_swap_role_policy`].
pub struct UnifiedHubWeightSync<F>
where
    F: Fn(&BTreeMap<String, Vec<f32>>, u64) -> FrameworkResult<AdapterSlot> + Send + Sync,
{
    hub: Arc<UnifiedRuntimeHub>,
    role_name: String,
    slot_builder: F,
}

impl<F> UnifiedHubWeightSync<F>
where
    F: Fn(&BTreeMap<String, Vec<f32>>, u64) -> FrameworkResult<AdapterSlot> + Send + Sync,
{
    pub fn new(
        hub: Arc<UnifiedRuntimeHub>,
        role_name: impl Into<String>,
        slot_builder: F,
    ) -> Self {
        Self {
            hub,
            role_name: role_name.into(),
            slot_builder,
        }
    }

    pub fn hub(&self) -> &Arc<UnifiedRuntimeHub> {
        &self.hub
    }

    pub fn role_name(&self) -> &str {
        &self.role_name
    }

    pub fn current_role_epoch(&self) -> Option<u64> {
        self.hub.policy_slots().role_epoch(&self.role_name)
    }
}

impl<F> WeightSyncPort for UnifiedHubWeightSync<F>
where
    F: Fn(&BTreeMap<String, Vec<f32>>, u64) -> FrameworkResult<AdapterSlot> + Send + Sync,
{
    fn sync_weights(
        &self,
        generation: u64,
        params: &BTreeMap<String, Vec<f32>>,
    ) -> FrameworkResult<WeightSyncReceipt> {
        for (name, values) in params {
            ensure_finite_f32(&format!("UnifiedHubWeightSync::params[{name}]"), values)?;
        }
        let new_slot = (self.slot_builder)(params, generation)?;
        let _swap_receipt = self
            .hub
            .hot_swap_role_policy(&self.role_name, new_slot, generation)
            .map_err(|e| {
                FrameworkError::WeightSyncError(format!(
                    "UnifiedRuntimeHub::hot_swap_role_policy('{}', gen={generation}) failed: {e}",
                    self.role_name
                ))
            })?;

        Ok(WeightSyncReceipt {
            generation,
            synced_tensors: params.len(),
            backend_tag: "l45_unified_hub".to_owned(),
        })
    }
}

#[derive(Debug, Default)]
struct PolicyWeightBusState {
    generation: u64,
    snapshot: BTreeMap<String, Vec<f32>>,
    sync_count: u64,
}

/// Thread-safe (`RwLock`) generation-stamped in-process weight bus implementing [`WeightSyncPort`]
/// for lightweight multi-worker and multi-agent parameter synchronization.
#[derive(Debug, Default)]
pub struct SynopPolicyWeightBus {
    state: RwLock<PolicyWeightBusState>,
}

impl SynopPolicyWeightBus {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn latest_generation(&self) -> u64 {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .generation
    }

    pub fn latest_snapshot(&self) -> BTreeMap<String, Vec<f32>> {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot
            .clone()
    }

    pub fn sync_count(&self) -> u64 {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .sync_count
    }
}

impl WeightSyncPort for SynopPolicyWeightBus {
    fn sync_weights(
        &self,
        generation: u64,
        params: &BTreeMap<String, Vec<f32>>,
    ) -> FrameworkResult<WeightSyncReceipt> {
        for (name, values) in params {
            ensure_finite_f32(&format!("SynopPolicyWeightBus::params[{name}]"), values)?;
        }

        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        if guard.sync_count > 0 && generation < guard.generation {
            return Err(FrameworkError::WeightSyncError(format!(
                "SynopPolicyWeightBus rejected stale generation {generation} < {}",
                guard.generation
            )));
        }
        guard.generation = generation;
        guard.snapshot = params.clone();
        guard.sync_count = guard.sync_count.saturating_add(1);

        Ok(WeightSyncReceipt {
            generation,
            synced_tensors: params.len(),
            backend_tag: "synop_policy_weight_bus".to_owned(),
        })
    }
}
