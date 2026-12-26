//! Open, Plugin-Extensible Layer 4 (`synop-model`) × Layer 5 (`synop-serve`) Runtime Binding.
//!
//! Connects Layer 4's strict 3-way split (`WeightBank` + `AdapterBank` + `StateBank` + `ModalityRouter`)
//! to Layer 5's serving primitives (`WeightHotSwapCoordinator`, `MultiLoraBatchDispatcher`,
//! `PipelineRegistry`) behind open, trait-based registries:
//! - [`ServingCapabilityProvider`] + [`CapabilityKind`] (extensible plugin SPI with `Custom(String)`)
//! - [`PolicySlotBinding`] + [`PolicySlotCoordinator`] (multi-role/multi-agent heterogeneous adapter
//!   routing over a single frozen base `WeightBank`, atomic L4+L5 hot-swap, and SGMV batch grouping)
//! - [`CoWBranchCoordinator`] (thread-safe O(1) CoW branch lifecycle over Layer 4 `StateBank`)
//! - [`UnifiedRuntimeHub`] (top-level L4+L5 runtime facade with automatic role->adapter resolution,
//!   Layer 4 `ActionSafetyBounds` enforcement, hot-swap notification broadcast, and CoW propagation)
//!
//! Strictly pure inference (zero training loops, zero optimizers, zero external crates, zero
//! model-specific names — INV-5).

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, RwLock};

use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::DeviceHandle;
use synop_model::{
    ActionSafetyBounds, AdapterBank, AdapterKind, AdapterSlot, AdapterSlotId, ModalityKind,
    ModalityRouter, ModelStateSlot, ParamPathId, StateBank, StateBranchId, StateForkPolicy,
    StateSlotKey, WeightBank,
};

use crate::core::sched::{ServeError, ServeResult};
use crate::exec::gov_and_transport::{WeightHotSwapCoordinator, WeightSwapReceipt};
use crate::exec::pipeline::{PipelineRegistry, ServingPipeline, ServingRequest, ServingResponse};
use crate::exec::spec_and_lora::{
    MultiLoraBatchDispatcher, SgmvBatchDescriptor, SgmvSegmentEntry,
};
use crate::exec::telemetry::LiveTelemetrySidecar;

// ============================================================================
// 1. Open Plugin Capability SPI (`CapabilityKind` & `ServingCapabilityProvider`)
// ============================================================================

/// Open-ended capability paradigm tag for pluggable serving providers.
///
/// Any future modality, agent role, embodied controller, simulator, or adapter paradigm
/// can register under [`CapabilityKind::Custom`] without modifying `synop-serve`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CapabilityKind {
    Autoregressive,
    ToolAgent,
    MultiAgentCoordinator,
    RoboticsControl,
    WorldModel,
    DiffusionFlow,
    EncoderReranker,
    Custom(String),
}

impl CapabilityKind {
    /// Returns a canonical human-readable identifier for this capability family.
    pub fn canonical_name(&self) -> &str {
        match self {
            Self::Autoregressive => "autoregressive",
            Self::ToolAgent => "tool_agent",
            Self::MultiAgentCoordinator => "multi_agent_coordinator",
            Self::RoboticsControl => "robotics_control",
            Self::WorldModel => "world_model",
            Self::DiffusionFlow => "diffusion_flow",
            Self::EncoderReranker => "encoder_reranker",
            Self::Custom(name) => name.as_str(),
        }
    }
}

/// Declarative descriptor published by each [`ServingCapabilityProvider`].
#[derive(Debug, Clone)]
pub struct CapabilityMetadata {
    pub name: String,
    pub kind: CapabilityKind,
    pub supported_modalities: Vec<ModalityKind>,
    pub supports_policy_adapters: bool,
    pub supports_cow_branching: bool,
    pub safety_bounds: Option<ActionSafetyBounds>,
}

impl CapabilityMetadata {
    pub fn new(name: impl Into<String>, kind: CapabilityKind) -> Self {
        Self {
            name: name.into(),
            kind,
            supported_modalities: Vec::new(),
            supports_policy_adapters: false,
            supports_cow_branching: false,
            safety_bounds: None,
        }
    }

    pub fn with_modalities(mut self, modalities: Vec<ModalityKind>) -> Self {
        self.supported_modalities = modalities;
        self
    }

    pub fn with_policy_adapters(mut self, enabled: bool) -> Self {
        self.supports_policy_adapters = enabled;
        self
    }

    pub fn with_cow_branching(mut self, enabled: bool) -> Self {
        self.supports_cow_branching = enabled;
        self
    }

    pub fn with_safety_bounds(mut self, bounds: ActionSafetyBounds) -> Self {
        self.safety_bounds = Some(bounds);
        self
    }
}

/// Unified invocation payload routed through [`UnifiedRuntimeHub`] to a [`ServingCapabilityProvider`].
#[derive(Debug, Clone, Default)]
pub struct CapabilityInvokeRequest {
    pub req_id: u64,
    pub seq_id: u64,
    pub branch_id: Option<StateBranchId>,
    pub policy_slot: Option<AdapterSlotId>,
    pub role_tag: Option<String>,
    pub token_ids: Vec<u32>,
    pub continuous_input: Vec<f32>,
    pub max_steps: usize,
    pub metadata: BTreeMap<String, String>,
}

impl CapabilityInvokeRequest {
    pub fn new(req_id: u64, seq_id: u64) -> Self {
        Self {
            req_id,
            seq_id,
            branch_id: None,
            policy_slot: None,
            role_tag: None,
            token_ids: Vec::new(),
            continuous_input: Vec::new(),
            max_steps: 1,
            metadata: BTreeMap::new(),
        }
    }

    pub fn with_branch(mut self, branch_id: StateBranchId) -> Self {
        self.branch_id = Some(branch_id);
        self
    }

    pub fn with_policy_slot(mut self, slot: AdapterSlotId) -> Self {
        self.policy_slot = Some(slot);
        self
    }

    pub fn with_role_tag(mut self, role_tag: impl Into<String>) -> Self {
        self.role_tag = Some(role_tag.into());
        self
    }

    pub fn with_token_ids(mut self, token_ids: Vec<u32>) -> Self {
        self.token_ids = token_ids;
        self
    }

    pub fn with_continuous_input(mut self, continuous_input: Vec<f32>) -> Self {
        self.continuous_input = continuous_input;
        self
    }

    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }
}

/// Unified invocation output returned by a [`ServingCapabilityProvider`].
#[derive(Debug, Clone, Default)]
pub struct CapabilityInvokeOutput {
    pub token_ids: Vec<u32>,
    pub token_log_probs: Vec<f32>,
    pub token_loss_mask: Vec<u8>,
    pub continuous_output: Vec<f32>,
    pub value_estimate: Option<f32>,
    pub policy_epoch: u64,
    pub safety_clamped: bool,
    pub metrics: BTreeMap<String, f64>,
}

/// Open, dyn-compatible (`0 E0191`) SPI implemented by pluggable Layer 5 serving capabilities.
pub trait ServingCapabilityProvider: Send + Sync {
    fn metadata(&self) -> &CapabilityMetadata;

    fn invoke(
        &self,
        ctx: &ComputeContext,
        req: &CapabilityInvokeRequest,
    ) -> ServeResult<CapabilityInvokeOutput>;

    /// Notified automatically when an adapter policy slot is atomically hot-swapped via L4+L5.
    fn on_policy_slot_updated(
        &self,
        _slot_id: AdapterSlotId,
        _new_epoch: u64,
    ) -> ServeResult<()> {
        Ok(())
    }

    /// Notified automatically when an O(1) CoW branch is forked in Layer 4 `StateBank`.
    fn on_branch_fork(&self, _src: StateBranchId, _dst: StateBranchId) -> ServeResult<()> {
        Ok(())
    }

    /// Notified automatically when a CoW branch is discarded in Layer 4 `StateBank`.
    fn on_branch_discard(&self, _branch: StateBranchId) -> ServeResult<()> {
        Ok(())
    }
}

const _: Option<&dyn ServingCapabilityProvider> = None;

// ============================================================================
// 2. Policy Slot Binding & Coordinator (L4 AdapterBank x L5 HotSwap x SGMV)
// ============================================================================

/// Snapshot record of an active named role/agent bound to an L4 [`AdapterSlotId`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicySlotBinding {
    pub role_name: String,
    pub slot_id: AdapterSlotId,
    pub epoch: u64,
}

/// Coordinates multi-role/multi-agent heterogeneous adapter policies over a single frozen
/// Layer 4 [`WeightBank`] (0-byte base weight duplication) using L4 [`AdapterBank`],
/// L5 [`WeightHotSwapCoordinator`], and L5 [`MultiLoraBatchDispatcher`].
pub struct PolicySlotCoordinator {
    adapter_bank: Arc<AdapterBank>,
    hot_swap: Arc<WeightHotSwapCoordinator>,
    dispatcher: Arc<MultiLoraBatchDispatcher>,
    role_slots: RwLock<BTreeMap<String, AdapterSlotId>>,
    slot_epochs: RwLock<BTreeMap<AdapterSlotId, u64>>,
    current_epoch: AtomicU64,
    swap_lock: Mutex<()>,
}

impl PolicySlotCoordinator {
    /// Creates a coordinator backed by a fresh L5 [`WeightHotSwapCoordinator`] and
    /// [`MultiLoraBatchDispatcher`] over the given L4 [`AdapterBank`].
    pub fn new(
        device: DeviceHandle,
        adapter_bank: Arc<AdapterBank>,
        telemetry: Option<Arc<LiveTelemetrySidecar>>,
    ) -> ServeResult<Self> {
        let hot_swap = WeightHotSwapCoordinator::new(
            device,
            Arc::clone(&adapter_bank),
            telemetry.clone(),
        );
        let dispatcher = MultiLoraBatchDispatcher::new(
            Arc::clone(&adapter_bank),
            device,
            AdapterBank::DEFAULT_MAX_RESIDENT_ADAPTERS as u32,
            telemetry,
        )?;
        Ok(Self::with_components(adapter_bank, hot_swap, dispatcher))
    }

    /// Creates a coordinator composing caller-provided L4/L5 components directly.
    pub fn with_components(
        adapter_bank: Arc<AdapterBank>,
        hot_swap: Arc<WeightHotSwapCoordinator>,
        dispatcher: Arc<MultiLoraBatchDispatcher>,
    ) -> Self {
        Self {
            adapter_bank,
            hot_swap,
            dispatcher,
            role_slots: RwLock::new(BTreeMap::new()),
            slot_epochs: RwLock::new(BTreeMap::new()),
            current_epoch: AtomicU64::new(0),
            swap_lock: Mutex::new(()),
        }
    }

    /// Registers an [`AdapterSlot`] in Layer 4 [`AdapterBank`] and binds `role_name -> slot_id`.
    ///
    /// Multiple heterogeneous roles/agents share the exact same frozen base [`WeightBank`]
    /// with 0-byte base weight duplication.
    pub fn register_role_slot(
        &self,
        role_name: &str,
        slot: AdapterSlot,
    ) -> ServeResult<AdapterSlotId> {
        if role_name.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "role_name must not be empty",
            });
        }
        let _guard = self.swap_lock.lock().unwrap_or_else(|e| e.into_inner());
        let slot_id = slot.id;
        let _receipt = self.hot_swap.swap_adapter_slot(slot, false)?;
        self.role_slots
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(role_name.to_owned(), slot_id);
        self.slot_epochs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(slot_id)
            .or_insert(0);
        Ok(slot_id)
    }

    /// Explicitly binds `role_name` as a frozen reference policy (`None` -> 0-byte base weights).
    pub fn register_frozen_reference_role(&self, role_name: &str) {
        let _guard = self.swap_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.role_slots
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(role_name);
    }

    /// Removes a role-to-slot binding from the routing table without unloading base weights.
    pub fn unbind_role_slot(&self, role_name: &str) -> Option<AdapterSlotId> {
        let _guard = self.swap_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.role_slots
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(role_name)
    }

    /// Resolves a named role/agent to its active [`AdapterSlotId`].
    ///
    /// Returns `None` for unmapped / frozen reference roles (0-byte reference over base weights).
    pub fn resolve_role_slot(&self, role_name: &str) -> Option<AdapterSlotId> {
        self.role_slots
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(role_name)
            .copied()
    }

    /// Lists all active role-to-adapter bindings with their current per-slot policy epochs.
    pub fn list_role_bindings(&self) -> Vec<PolicySlotBinding> {
        let roles = self.role_slots.read().unwrap_or_else(|e| e.into_inner());
        let epochs = self.slot_epochs.read().unwrap_or_else(|e| e.into_inner());
        roles
            .iter()
            .map(|(role_name, &slot_id)| PolicySlotBinding {
                role_name: role_name.clone(),
                slot_id,
                epoch: epochs.get(&slot_id).copied().unwrap_or(0),
            })
            .collect()
    }

    /// Returns the monotonic policy epoch for a specific adapter slot, if tracked.
    pub fn slot_epoch(&self, slot_id: AdapterSlotId) -> Option<u64> {
        self.slot_epochs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&slot_id)
            .copied()
    }

    /// Returns the monotonic policy epoch for a bound role name, if registered.
    pub fn role_epoch(&self, role_name: &str) -> Option<u64> {
        let slot_id = self.resolve_role_slot(role_name)?;
        self.slot_epoch(slot_id)
    }

    /// Atomically publishes updated adapter weights into Layer 4 [`AdapterBank`] and commits
    /// a verified Layer 5 [`WeightSwapReceipt`] via [`WeightHotSwapCoordinator`].
    ///
    /// Enforces slot ID identity and strictly monotonic per-slot `target_epoch`.
    pub fn hot_swap_slot_weights(
        &self,
        slot_id: AdapterSlotId,
        new_slot: AdapterSlot,
        target_epoch: u64,
    ) -> ServeResult<WeightSwapReceipt> {
        if new_slot.id != slot_id {
            return Err(ServeError::WeightSwapFailed(format!(
                "new_slot.id ({}) != target slot_id ({})",
                new_slot.id.get(),
                slot_id.get()
            )));
        }
        let _guard = self.swap_lock.lock().unwrap_or_else(|e| e.into_inner());
        let is_resident = self.adapter_bank.load_snapshot().adapter(slot_id).is_some()
            || self
                .slot_epochs
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&slot_id);
        if !is_resident {
            return Err(ServeError::WeightSwapFailed(format!(
                "cannot hot-swap unregistered adapter slot {}",
                slot_id.get()
            )));
        }
        let prev_epoch = self
            .slot_epochs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&slot_id)
            .copied()
            .unwrap_or(0);
        if target_epoch <= prev_epoch {
            return Err(ServeError::WeightSwapFailed(format!(
                "non-monotonic target_epoch ({target_epoch}) <= current slot epoch ({prev_epoch}) for slot {}",
                slot_id.get()
            )));
        }

        let receipt = self.hot_swap.swap_adapter_slot(new_slot, false)?;
        self.slot_epochs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(slot_id, target_epoch);
        self.current_epoch.fetch_max(target_epoch, Ordering::AcqRel);
        Ok(receipt)
    }

    /// Groups heterogeneous multi-agent/multi-policy batch items into contiguous Layer 5
    /// [`SgmvSegmentEntry`] descriptors backed by live Layer 4 [`AdapterBank`] pointers.
    ///
    /// `None` entries produce `FLAG_BASE_ONLY_SKIP` segments (0-byte frozen base reference).
    pub fn build_sgmv_segments(
        &self,
        batch_slots: &[Option<AdapterSlotId>],
    ) -> Vec<SgmvSegmentEntry> {
        if batch_slots.is_empty() {
            return Vec::new();
        }
        let snap = self.adapter_bank.load_snapshot();
        let mut segments = Vec::new();

        let mut run_start = 0u32;
        let mut run_slot = batch_slots[0];

        for (idx, &slot_opt) in batch_slots.iter().enumerate().skip(1) {
            if slot_opt != run_slot {
                segments.push(build_single_sgmv_segment(
                    &snap,
                    run_slot,
                    run_start,
                    idx as u32,
                ));
                run_start = idx as u32;
                run_slot = slot_opt;
            }
        }
        segments.push(build_single_sgmv_segment(
            &snap,
            run_slot,
            run_start,
            batch_slots.len() as u32,
        ));
        segments
    }

    /// Coalesces `batch_slots` into a full Layer 5 [`SgmvBatchDescriptor`] targeting a specific
    /// parameter path via [`MultiLoraBatchDispatcher::build_batch_descriptor`].
    pub fn build_sgmv_batch_descriptor(
        &self,
        batch_slots: &[Option<AdapterSlotId>],
        target_param: ParamPathId,
    ) -> ServeResult<SgmvBatchDescriptor> {
        let mut runs: Vec<(Option<AdapterSlotId>, u32)> = Vec::new();
        for &slot_opt in batch_slots {
            if let Some(last) = runs.last_mut() {
                if last.0 == slot_opt {
                    last.1 += 1;
                    continue;
                }
            }
            runs.push((slot_opt, 1));
        }
        self.dispatcher.build_batch_descriptor(&runs, target_param)
    }

    /// Returns the highest committed policy epoch across all managed adapter slots.
    pub fn current_epoch(&self) -> u64 {
        self.current_epoch.load(Ordering::Acquire)
    }

    pub fn adapter_bank(&self) -> &Arc<AdapterBank> {
        &self.adapter_bank
    }

    pub fn hot_swap(&self) -> &Arc<WeightHotSwapCoordinator> {
        &self.hot_swap
    }

    pub fn dispatcher(&self) -> &Arc<MultiLoraBatchDispatcher> {
        &self.dispatcher
    }

    pub fn base_weights(&self) -> Arc<WeightBank> {
        self.adapter_bank.base_weights()
    }
}

fn build_single_sgmv_segment(
    snap: &synop_model::AdapterOverlayBinding,
    slot_opt: Option<AdapterSlotId>,
    token_start: u32,
    token_end: u32,
) -> SgmvSegmentEntry {
    let Some(aid) = slot_opt else {
        return SgmvSegmentEntry::base_only(token_start, token_end);
    };
    let Some(slot) = snap.adapter(aid) else {
        return SgmvSegmentEntry::base_only(token_start, token_end);
    };
    let Some(first_pid) = slot.target_paths().next() else {
        return SgmvSegmentEntry::base_only(token_start, token_end);
    };
    let Some(lw) = slot.layer(first_pid) else {
        return SgmvSegmentEntry::base_only(token_start, token_end);
    };
    let (a_ptr, b_ptr) = lw.raw_ab_device_ptrs().unwrap_or((0, 0));
    let aux_ptr = lw
        .dora_magnitude
        .as_ref()
        .map(|t| t.buffer().raw_ptr() as u64)
        .unwrap_or(0);
    let mut flags = 0u8;
    if lw.spec.kind == AdapterKind::DoRa {
        flags |= SgmvSegmentEntry::FLAG_DORA_MAGNITUDE;
    } else if lw.spec.kind == AdapterKind::Steering {
        flags |= SgmvSegmentEntry::FLAG_STEERING_VECTOR;
    }
    SgmvSegmentEntry::lora(
        aid,
        lw.spec.rank,
        lw.spec.scaling(),
        token_start,
        token_end,
        a_ptr,
        b_ptr,
        aux_ptr,
        lw.spec.dtype,
        flags,
    )
}

// ============================================================================
// 3. L4 StateBank x L5 CoW Branch Coordinator (`CoWBranchCoordinator`)
// ============================================================================

/// Read-only metadata snapshot describing an active CoW branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchDescriptor {
    pub branch_id: StateBranchId,
    pub parent_id: Option<StateBranchId>,
    pub tag: String,
    pub generation: u64,
    pub slot_count: usize,
}

struct BranchEntry {
    state: StateBank,
    tag: String,
    parent: Option<StateBranchId>,
}

struct BranchTable {
    template: StateBank,
    root_claimed: bool,
    branches: BTreeMap<StateBranchId, BranchEntry>,
}

/// Thread-safe (`Mutex`) lifecycle coordinator over Layer 4 [`StateBank`] (`ModelStateContainer`)
/// providing O(1) Copy-on-Write branching for parallel group rollouts, multi-agent workers,
/// and counterfactual world/control simulations.
pub struct CoWBranchCoordinator {
    inner: Mutex<BranchTable>,
}

impl CoWBranchCoordinator {
    /// Initializes a coordinator from a clean Layer 4 [`StateBank`] template.
    pub fn new(template_state_bank: StateBank) -> Self {
        Self {
            inner: Mutex::new(BranchTable {
                template: template_state_bank,
                root_claimed: false,
                branches: BTreeMap::new(),
            }),
        }
    }

    /// Creates a new root branch sharing the template's initial slots in O(1) CoW.
    pub fn create_root_branch(&self, tag: &str) -> ServeResult<StateBranchId> {
        let mut table = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let state = if !table.root_claimed {
            table.root_claimed = true;
            table.template.clone()
        } else {
            table
                .template
                .fork_branch(StateForkPolicy::ZeroCopyCowAll, None)?
        };
        let branch_id = state.stamp().branch_id().ok_or(ServeError::InvalidConfig {
            reason: "root StateBank missing valid StateBranchId",
        })?;
        table.branches.insert(
            branch_id,
            BranchEntry {
                state,
                tag: tag.to_owned(),
                parent: None,
            },
        );
        Ok(branch_id)
    }

    /// Performs an O(1) zero-copy CoW fork of `parent` inside Layer 4 [`StateBank`].
    pub fn fork_branch(&self, parent: StateBranchId, tag: &str) -> ServeResult<StateBranchId> {
        self.fork_branch_with_policy(parent, tag, StateForkPolicy::ZeroCopyCowAll, None)
    }

    /// Forks `parent` using an explicit Layer 4 [`StateForkPolicy`] (e.g. `ZeroCopyCowAll`,
    /// `ResetSequenceKeepStats`, or `DeepDetachSequence`).
    pub fn fork_branch_with_policy(
        &self,
        parent: StateBranchId,
        tag: &str,
        policy: StateForkPolicy,
        deep_ctx: Option<&ComputeContext>,
    ) -> ServeResult<StateBranchId> {
        let mut table = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let parent_entry = table
            .branches
            .get(&parent)
            .ok_or(ServeError::SnapshotNotFound {
                snapshot_id: parent.raw(),
            })?;
        let child_state = parent_entry.state.fork_branch(policy, deep_ctx)?;
        let child_id = child_state
            .stamp()
            .branch_id()
            .ok_or(ServeError::InvalidConfig {
                reason: "forked StateBank missing valid StateBranchId",
            })?;
        table.branches.insert(
            child_id,
            BranchEntry {
                state: child_state,
                tag: tag.to_owned(),
                parent: Some(parent),
            },
        );
        Ok(child_id)
    }

    /// Discards an active branch and releases its CoW state references out-of-lock.
    pub fn discard_branch(&self, branch: StateBranchId) -> ServeResult<()> {
        let removed = {
            let mut table = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            table
                .branches
                .remove(&branch)
                .ok_or(ServeError::SnapshotNotFound {
                    snapshot_id: branch.raw(),
                })?
        };
        drop(removed);
        Ok(())
    }

    /// Number of currently live branches tracked by this coordinator.
    pub fn active_branches(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .branches
            .len()
    }

    pub fn contains_branch(&self, branch: StateBranchId) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .branches
            .contains_key(&branch)
    }

    pub fn branch_tag(&self, branch: StateBranchId) -> Option<String> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .branches
            .get(&branch)
            .map(|e| e.tag.clone())
    }

    pub fn branch_parent(&self, branch: StateBranchId) -> Option<StateBranchId> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .branches
            .get(&branch)
            .and_then(|e| e.parent)
    }

    /// Returns an O(1) CoW snapshot clone of the Layer 4 [`StateBank`] for `branch`.
    pub fn snapshot_branch_state(&self, branch: StateBranchId) -> ServeResult<StateBank> {
        let table = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        table
            .branches
            .get(&branch)
            .map(|e| e.state.clone())
            .ok_or(ServeError::SnapshotNotFound {
                snapshot_id: branch.raw(),
            })
    }

    /// Performs a persistent CoW slot update on `branch` without mutating its parent or siblings.
    pub fn update_branch_slot(
        &self,
        branch: StateBranchId,
        key: StateSlotKey,
        slot: ModelStateSlot,
    ) -> ServeResult<u64> {
        let mut table = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let entry = table
            .branches
            .get_mut(&branch)
            .ok_or(ServeError::SnapshotNotFound {
                snapshot_id: branch.raw(),
            })?;
        let next = entry.state.with_slot(key, slot)?;
        let gen = next.generation();
        entry.state = next;
        Ok(gen)
    }

    /// Lists descriptors for all active branches in deterministic `StateBranchId` order.
    pub fn list_branches(&self) -> Vec<BranchDescriptor> {
        let table = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        table
            .branches
            .iter()
            .map(|(&branch_id, entry)| BranchDescriptor {
                branch_id,
                parent_id: entry.parent,
                tag: entry.tag.clone(),
                generation: entry.state.generation(),
                slot_count: entry.state.len(),
            })
            .collect()
    }
}

// ============================================================================
// 4. Top-Level Extensible L4+L5 Facade (`UnifiedRuntimeHub`)
// ============================================================================

/// Top-level extensible Layer 4 + Layer 5 runtime hub unifying:
/// - Shared frozen base [`WeightBank`] & multi-policy [`AdapterBank`] via [`PolicySlotCoordinator`]
/// - O(1) CoW runtime [`StateBank`] branching via [`CoWBranchCoordinator`]
/// - Optional Layer 4 [`ModalityRouter`]
/// - Layer 5 [`PipelineRegistry`]
/// - Open plugin registry of [`ServingCapabilityProvider`]s
pub struct UnifiedRuntimeHub {
    policy_slots: Arc<PolicySlotCoordinator>,
    cow_branches: Arc<CoWBranchCoordinator>,
    modality_router: Option<Arc<ModalityRouter>>,
    pipelines: RwLock<PipelineRegistry>,
    capabilities: RwLock<BTreeMap<String, Arc<dyn ServingCapabilityProvider>>>,
}

impl UnifiedRuntimeHub {
    pub fn new(
        policy_slots: Arc<PolicySlotCoordinator>,
        cow_branches: Arc<CoWBranchCoordinator>,
    ) -> Self {
        Self {
            policy_slots,
            cow_branches,
            modality_router: None,
            pipelines: RwLock::new(PipelineRegistry::new()),
            capabilities: RwLock::new(BTreeMap::new()),
        }
    }

    pub fn with_modality_router(mut self, router: Arc<ModalityRouter>) -> Self {
        self.modality_router = Some(router);
        self
    }

    pub fn with_pipeline_registry(mut self, pipelines: PipelineRegistry) -> Self {
        self.pipelines = RwLock::new(pipelines);
        self
    }

    /// Registers (or hot-replaces) a named [`ServingCapabilityProvider`] plugin.
    pub fn register_capability(
        &self,
        name: impl Into<String>,
        provider: Arc<dyn ServingCapabilityProvider>,
    ) -> ServeResult<()> {
        let name = name.into();
        if name.is_empty() {
            return Err(ServeError::InvalidConfig {
                reason: "capability name must not be empty",
            });
        }
        if let Some(ref bounds) = provider.metadata().safety_bounds {
            if bounds.lower.is_empty() || bounds.lower.len() != bounds.upper.len() {
                return Err(ServeError::InvalidConfig {
                    reason: "capability ActionSafetyBounds lower/upper must be non-empty and equal length",
                });
            }
        }
        self.capabilities
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name, provider);
        Ok(())
    }

    /// Unregisters a named capability provider, returning `true` if one was removed.
    pub fn unregister_capability(&self, name: &str) -> bool {
        self.capabilities
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name)
            .is_some()
    }

    pub fn get_capability(&self, name: &str) -> Option<Arc<dyn ServingCapabilityProvider>> {
        self.capabilities
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned()
    }

    pub fn capability_count(&self) -> usize {
        self.capabilities
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Returns metadata for all registered capability providers in deterministic key order.
    pub fn list_capabilities(&self) -> Vec<CapabilityMetadata> {
        self.capabilities
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|p| p.metadata().clone())
            .collect()
    }

    /// Returns registered capability names matching `kind`.
    pub fn capabilities_by_kind(&self, kind: &CapabilityKind) -> Vec<String> {
        self.capabilities
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(_, p)| &p.metadata().kind == kind)
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Invokes a registered capability provider:
    /// 1. Resolves `req.role_tag -> policy_slot` automatically if `req.policy_slot` is `None`.
    /// 2. Executes the provider out-of-lock.
    /// 3. Enforces Layer 4 [`ActionSafetyBounds`] when configured in metadata and `continuous_output`
    ///    is non-empty (rejecting non-finite values and marking `safety_clamped` if clamped).
    pub fn invoke(
        &self,
        capability_name: &str,
        ctx: &ComputeContext,
        req: &CapabilityInvokeRequest,
    ) -> ServeResult<CapabilityInvokeOutput> {
        let provider = self
            .get_capability(capability_name)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown capability in UnifiedRuntimeHub",
            })?;

        let resolved_slot = match (req.policy_slot, req.role_tag.as_deref()) {
            (Some(explicit), _) => Some(explicit),
            (None, Some(role)) => self.policy_slots.resolve_role_slot(role),
            (None, None) => None,
        };

        let mut output = if resolved_slot != req.policy_slot {
            let mut effective_req = req.clone();
            effective_req.policy_slot = resolved_slot;
            provider.invoke(ctx, &effective_req)?
        } else {
            provider.invoke(ctx, req)?
        };

        if let Some(ref bounds) = provider.metadata().safety_bounds {
            if !output.continuous_output.is_empty() {
                enforce_action_safety_bounds(ctx, bounds, &mut output)?;
            }
        }

        Ok(output)
    }

    /// Atomically updates the adapter weights for `role_name` in Layer 4 [`AdapterBank`],
    /// commits a Layer 5 [`WeightSwapReceipt`] via [`WeightHotSwapCoordinator`], and
    /// broadcasts `on_policy_slot_updated` to all capabilities with `supports_policy_adapters == true`.
    pub fn hot_swap_role_policy(
        &self,
        role_name: &str,
        new_slot: AdapterSlot,
        target_epoch: u64,
    ) -> ServeResult<WeightSwapReceipt> {
        let slot_id = self
            .policy_slots
            .resolve_role_slot(role_name)
            .ok_or_else(|| {
                ServeError::WeightSwapFailed(format!(
                    "role '{role_name}' has no mutable adapter slot bound"
                ))
            })?;
        self.hot_swap_slot_policy(slot_id, new_slot, target_epoch)
    }

    /// Atomically updates `slot_id` weights in L4+L5 and broadcasts `on_policy_slot_updated`
    /// to all adapter-aware capability providers.
    pub fn hot_swap_slot_policy(
        &self,
        slot_id: AdapterSlotId,
        new_slot: AdapterSlot,
        target_epoch: u64,
    ) -> ServeResult<WeightSwapReceipt> {
        let receipt = self
            .policy_slots
            .hot_swap_slot_weights(slot_id, new_slot, target_epoch)?;
        let listeners: Vec<Arc<dyn ServingCapabilityProvider>> = self
            .capabilities
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|p| p.metadata().supports_policy_adapters)
            .cloned()
            .collect();
        for provider in listeners {
            provider.on_policy_slot_updated(slot_id, target_epoch)?;
        }
        Ok(receipt)
    }

    /// Creates a new root branch in the hub's [`CoWBranchCoordinator`].
    pub fn create_root_branch(&self, tag: &str) -> ServeResult<StateBranchId> {
        self.cow_branches.create_root_branch(tag)
    }

    /// Forks `parent` in O(1) CoW inside Layer 4 [`StateBank`] and broadcasts `on_branch_fork`
    /// to all capabilities with `supports_cow_branching == true`.
    pub fn fork_branch(&self, parent: StateBranchId, tag: &str) -> ServeResult<StateBranchId> {
        let dst = self.cow_branches.fork_branch(parent, tag)?;
        let listeners: Vec<Arc<dyn ServingCapabilityProvider>> = self
            .capabilities
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|p| p.metadata().supports_cow_branching)
            .cloned()
            .collect();
        for provider in listeners {
            if let Err(err) = provider.on_branch_fork(parent, dst) {
                let _ = self.cow_branches.discard_branch(dst);
                return Err(err);
            }
        }
        Ok(dst)
    }

    /// Discards `branch` in Layer 4 [`StateBank`] and broadcasts `on_branch_discard`
    /// to all capabilities with `supports_cow_branching == true`.
    pub fn discard_branch(&self, branch: StateBranchId) -> ServeResult<()> {
        self.cow_branches.discard_branch(branch)?;
        let listeners: Vec<Arc<dyn ServingCapabilityProvider>> = self
            .capabilities
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|p| p.metadata().supports_cow_branching)
            .cloned()
            .collect();
        for provider in listeners {
            provider.on_branch_discard(branch)?;
        }
        Ok(())
    }

    /// Registers an existing Layer 5 [`ServingPipeline`] in the hub's [`PipelineRegistry`].
    pub fn register_pipeline(
        &self,
        route: impl Into<String>,
        pipeline: Arc<dyn ServingPipeline>,
    ) {
        self.pipelines
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .register(route, pipeline);
    }

    /// Executes a registered Layer 5 [`ServingPipeline`] route out-of-lock.
    pub fn execute_pipeline(
        &self,
        route: &str,
        ctx: &ComputeContext,
        req: &ServingRequest,
    ) -> ServeResult<ServingResponse> {
        let pipe = self
            .pipelines
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(route)
            .cloned()
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown ServingPipeline route in UnifiedRuntimeHub",
            })?;
        pipe.execute(ctx, req)
    }

    pub fn pipeline_count(&self) -> usize {
        self.pipelines
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .route_count()
    }

    pub fn policy_slots(&self) -> &Arc<PolicySlotCoordinator> {
        &self.policy_slots
    }

    pub fn cow_branches(&self) -> &Arc<CoWBranchCoordinator> {
        &self.cow_branches
    }

    pub fn base_weights(&self) -> Arc<WeightBank> {
        self.policy_slots.base_weights()
    }

    pub fn adapter_bank(&self) -> &Arc<AdapterBank> {
        self.policy_slots.adapter_bank()
    }

    pub fn modality_router(&self) -> Option<&Arc<ModalityRouter>> {
        self.modality_router.as_ref()
    }
}

fn enforce_action_safety_bounds(
    ctx: &ComputeContext,
    bounds: &ActionSafetyBounds,
    output: &mut CapabilityInvokeOutput,
) -> ServeResult<()> {
    let act_dim = bounds.lower.len();
    if act_dim == 0 || output.continuous_output.len() % act_dim != 0 {
        return Err(ServeError::InvalidConfig {
            reason: "continuous_output length not divisible by ActionSafetyBounds dimension",
        });
    }
    let horizon = output.continuous_output.len() / act_dim;
    let raw_tensor = DenseTensor::from_f32_slice(
        ctx,
        &[horizon as i64, act_dim as i64],
        &output.continuous_output,
    )?;
    let clamped_tensor = bounds.clamp_action_chunk(ctx, &raw_tensor, None)?;
    let clamped_vals = clamped_tensor.to_f32_vec(ctx)?;
    let was_clamped = output
        .continuous_output
        .iter()
        .zip(clamped_vals.iter())
        .any(|(&orig, &clamped)| (orig - clamped).abs() > 0.0);
    output.continuous_output = clamped_vals;
    if was_clamped {
        output.safety_clamped = true;
    }
    Ok(())
}
