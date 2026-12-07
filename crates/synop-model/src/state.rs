//! Class 157 — `crates/synop-model/src/state.rs`:
//! Strict 3-Way Split Pillar #3 (Gate 0 §2.2 #6 Strictly 4 Non-Training State Slots ONLY,
//! 32B StateEpochStamp, 8B StateSlotKey & Pure Functional CoW ModelStateContainer / StateBank).
//!
//! ZERO training state (no optimizer moments, no EMA weights, no grad scalers — INV-5).

use core::num::{NonZeroU32, NonZeroU64};
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::DeviceHandle;

use crate::topology::{tensor_shape_i64, ModelError, ModelResult, NetRegistry, NetRole};

// ============================================================================
// Compact Fixed-Layout Key, Discriminator, Branch ID & 32B Lineage Stamp
// ============================================================================

/// 4B non-zero state slot identifier.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateSlotId(NonZeroU32);

impl StateSlotId {
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
    pub const fn raw(self) -> u32 {
        self.0.get()
    }
}

/// 8B non-zero serving branch identifier.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateBranchId(NonZeroU64);

impl StateBranchId {
    pub const ROOT: Self = Self(NonZeroU64::new(1).unwrap());
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
    pub const fn raw(self) -> u64 {
        self.0.get()
    }
}

/// Gate 0 §2.2 #6: Strictly 4 non-training runtime state variants (1B Pure C99 POD).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelStateSlotKind {
    KvCache = 0,
    SsmRecurrent = 1,
    Spiking = 2,
    CalibrationAndStats = 3,
}

/// Class 157 `StateSlotKey`: `#[repr(C)]`, **EXACT 8B**, `align(4)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateSlotKey {
    pub slot_id: StateSlotId,
    pub role: NetRole,
    pub kind: ModelStateSlotKind,
    pub _pad: u8,
}

impl StateSlotKey {
    pub const fn new(role: NetRole, slot_id: StateSlotId, kind: ModelStateSlotKind) -> Self {
        Self {
            slot_id,
            role,
            kind,
            _pad: 0,
        }
    }
}

/// Class 157 `StateEpochStamp`: `#[repr(C)]` Pure C99 POD, **EXACT 32B**, `align(8)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateEpochStamp {
    pub generation: u64,
    pub epoch: u64,
    pub branch_id_raw: u64,
    pub parent_branch_id_raw: u64,
}

impl StateEpochStamp {
    pub const ROOT: Self = Self {
        generation: 0,
        epoch: 0,
        branch_id_raw: 1,
        parent_branch_id_raw: 0,
    };

    pub const fn branch_id(self) -> Option<StateBranchId> {
        StateBranchId::new(self.branch_id_raw)
    }

    pub const fn parent_branch_id(self) -> Option<StateBranchId> {
        StateBranchId::new(self.parent_branch_id_raw)
    }
}

/// 1B serving branch fork policy (beam search / speculative decoding / tree attention).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateForkPolicy {
    ZeroCopyCowAll = 0,
    CowSequenceShareStats = 1,
    ResetSequenceKeepStats = 2,
    DeepDetachSequence = 3,
}

const _: () = {
    assert!(core::mem::size_of::<StateSlotKey>() == 8);
    assert!(core::mem::align_of::<StateSlotKey>() == 4);
    assert!(core::mem::size_of::<StateEpochStamp>() == 32);
    assert!(core::mem::align_of::<StateEpochStamp>() == 8);
    assert!(core::mem::size_of::<ModelStateSlotKind>() == 1);
    assert!(core::mem::size_of::<StateForkPolicy>() == 1);
};

// ============================================================================
// Strictly 4 Non-Training Payload Types & ModelStateSlot Enum
// ============================================================================

/// Arc-backed Paged / Contiguous / MLA KV-Cache state reference (`0` dangling VAs, `0` host sync).
#[derive(Clone)]
pub struct KvCacheStateRef {
    pub k_cache: Option<DenseTensor>,
    pub v_cache: Option<DenseTensor>,
    pub k_pe_cache: Option<DenseTensor>,
    pub block_table: Option<DenseTensor>,
    pub layer_idx: u16,
    pub num_kv_heads: u16,
    pub head_dim: u16,
    pub page_size: u32,
    pub cache_position_offset: u32,
}

impl KvCacheStateRef {
    pub fn from_contiguous(
        layer_idx: u16,
        num_kv_heads: u16,
        head_dim: u16,
        k_cache: DenseTensor,
        v_cache: DenseTensor,
    ) -> ModelResult<Self> {
        let s = Self {
            k_cache: Some(k_cache),
            v_cache: Some(v_cache),
            k_pe_cache: None,
            block_table: None,
            layer_idx,
            num_kv_heads,
            head_dim,
            page_size: 0,
            cache_position_offset: 0,
        };
        s.validate()?;
        Ok(s)
    }

    pub fn from_paged(
        layer_idx: u16,
        num_kv_heads: u16,
        head_dim: u16,
        page_size: u32,
        k_pool: DenseTensor,
        v_pool: Option<DenseTensor>,
        block_table: DenseTensor,
    ) -> ModelResult<Self> {
        if page_size == 0 {
            return Err(ModelError::InvalidArgument("paged KV cache requires page_size > 0"));
        }
        let s = Self {
            k_cache: Some(k_pool),
            v_cache: v_pool,
            k_pe_cache: None,
            block_table: Some(block_table),
            layer_idx,
            num_kv_heads,
            head_dim,
            page_size,
            cache_position_offset: 0,
        };
        s.validate()?;
        Ok(s)
    }

    pub fn device(&self) -> ModelResult<DeviceHandle> {
        self.k_cache
            .as_ref()
            .map(|t| t.device())
            .ok_or(ModelError::StateSlotMismatch("KvCacheStateRef has no k_cache"))
    }

    pub fn validate(&self) -> ModelResult<()> {
        let dev = self.device()?;
        if let Some(v) = &self.v_cache {
            if v.device() != dev {
                return Err(ModelError::StateSlotMismatch("KvCache K/V device mismatch"));
            }
        }
        if let Some(kpe) = &self.k_pe_cache {
            if kpe.device() != dev {
                return Err(ModelError::StateSlotMismatch("KvCache K/K_pe device mismatch"));
            }
        }
        Ok(())
    }

    pub fn deep_clone(&self, ctx: &ComputeContext) -> ModelResult<Self> {
        let clone_opt = |opt: &Option<DenseTensor>| -> ModelResult<Option<DenseTensor>> {
            match opt {
                Some(t) => {
                    let bytes = t.to_raw_bytes(ctx)?;
                    let shape = tensor_shape_i64(t);
                    Ok(Some(DenseTensor::from_raw_bytes(
                        ctx,
                        &shape,
                        t.storage_format(),
                        &bytes,
                    )?))
                }
                None => Ok(None),
            }
        };
        Ok(Self {
            k_cache: clone_opt(&self.k_cache)?,
            v_cache: clone_opt(&self.v_cache)?,
            k_pe_cache: clone_opt(&self.k_pe_cache)?,
            block_table: clone_opt(&self.block_table)?,
            layer_idx: self.layer_idx,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            page_size: self.page_size,
            cache_position_offset: self.cache_position_offset,
        })
    }
}

/// Recurrent SSM / Mamba-2 / DeltaNet / RWKV-7 / TTT hidden state slot.
#[derive(Clone)]
pub struct SsmRecurrentState {
    pub hidden_state: DenseTensor,
    pub conv_state: Option<DenseTensor>,
    pub step_index: u64,
}

impl SsmRecurrentState {
    pub fn new(hidden_state: DenseTensor, conv_state: Option<DenseTensor>) -> ModelResult<Self> {
        if let Some(c) = &conv_state {
            if c.device() != hidden_state.device() {
                return Err(ModelError::StateSlotMismatch("SsmRecurrentState device mismatch"));
            }
        }
        Ok(Self {
            hidden_state,
            conv_state,
            step_index: 0,
        })
    }

    pub fn device(&self) -> DeviceHandle {
        self.hidden_state.device()
    }
}

/// Detached Spiking Neural Network (LIF / ALIF) membrane potential & refractory state.
#[derive(Clone)]
pub struct SpikingStateSlot {
    pub membrane_potential: DenseTensor,
    pub refractory_counter: Option<DenseTensor>,
    pub timestep: u32,
}

impl SpikingStateSlot {
    pub fn new(
        membrane_potential: DenseTensor,
        refractory_counter: Option<DenseTensor>,
    ) -> ModelResult<Self> {
        if let Some(r) = &refractory_counter {
            if r.device() != membrane_potential.device() {
                return Err(ModelError::StateSlotMismatch("SpikingStateSlot device mismatch"));
            }
        }
        Ok(Self {
            membrane_potential,
            refractory_counter,
            timestep: 0,
        })
    }

    pub fn device(&self) -> DeviceHandle {
        self.membrane_potential.device()
    }
}

/// Non-trainable calibration & running statistics slot (FP8 delayed Amax, online block scales,
/// detached BatchNorm running mean/var, or read-only auxiliary buffers).
#[derive(Clone)]
pub struct CalibrationStatsSlot {
    pub fp8_amax_history: Option<DenseTensor>,
    pub online_block_scales: Option<DenseTensor>,
    pub running_mean: Option<DenseTensor>,
    pub running_var: Option<DenseTensor>,
    pub aux_buffer: Option<DenseTensor>,
}

impl CalibrationStatsSlot {
    pub fn from_fp8_amax(amax: DenseTensor) -> Self {
        Self {
            fp8_amax_history: Some(amax),
            online_block_scales: None,
            running_mean: None,
            running_var: None,
            aux_buffer: None,
        }
    }

    pub fn from_running_norm(mean: DenseTensor, var: DenseTensor) -> ModelResult<Self> {
        if mean.device() != var.device() {
            return Err(ModelError::StateSlotMismatch("running_norm mean/var device mismatch"));
        }
        Ok(Self {
            fp8_amax_history: None,
            online_block_scales: None,
            running_mean: Some(mean),
            running_var: Some(var),
            aux_buffer: None,
        })
    }

    pub fn from_online_scales(scales: DenseTensor) -> Self {
        Self {
            fp8_amax_history: None,
            online_block_scales: Some(scales),
            running_mean: None,
            running_var: None,
            aux_buffer: None,
        }
    }

    pub fn from_aux_buffer(aux: DenseTensor) -> Self {
        Self {
            fp8_amax_history: None,
            online_block_scales: None,
            running_mean: None,
            running_var: None,
            aux_buffer: Some(aux),
        }
    }

    pub fn device(&self) -> ModelResult<DeviceHandle> {
        self.fp8_amax_history
            .as_ref()
            .or(self.online_block_scales.as_ref())
            .or(self.running_mean.as_ref())
            .or(self.aux_buffer.as_ref())
            .map(|t| t.device())
            .ok_or(ModelError::StateSlotMismatch("empty CalibrationStatsSlot"))
    }
}

/// Gate 0 §2.2 #6: Strictly 4 Non-Training Variants ONLY (0 Optimizer / 0 EMA).
#[derive(Clone)]
pub enum ModelStateSlot {
    KvCache(KvCacheStateRef),
    SsmRecurrent(SsmRecurrentState),
    Spiking(SpikingStateSlot),
    CalibrationAndStats(CalibrationStatsSlot),
}

impl ModelStateSlot {
    pub const fn kind(&self) -> ModelStateSlotKind {
        match self {
            Self::KvCache(_) => ModelStateSlotKind::KvCache,
            Self::SsmRecurrent(_) => ModelStateSlotKind::SsmRecurrent,
            Self::Spiking(_) => ModelStateSlotKind::Spiking,
            Self::CalibrationAndStats(_) => ModelStateSlotKind::CalibrationAndStats,
        }
    }

    pub fn device(&self) -> ModelResult<DeviceHandle> {
        match self {
            Self::KvCache(k) => k.device(),
            Self::SsmRecurrent(s) => Ok(s.device()),
            Self::Spiking(s) => Ok(s.device()),
            Self::CalibrationAndStats(c) => c.device(),
        }
    }

    pub fn validate(&self) -> ModelResult<()> {
        match self {
            Self::KvCache(k) => k.validate(),
            Self::SsmRecurrent(_) | Self::Spiking(_) => Ok(()),
            Self::CalibrationAndStats(c) => {
                let _ = c.device()?;
                Ok(())
            }
        }
    }

    pub fn as_kv_cache(&self) -> ModelResult<&KvCacheStateRef> {
        match self {
            Self::KvCache(k) => Ok(k),
            _ => Err(ModelError::StateSlotMismatch("expected KvCache slot")),
        }
    }

    pub fn as_ssm(&self) -> ModelResult<&SsmRecurrentState> {
        match self {
            Self::SsmRecurrent(s) => Ok(s),
            _ => Err(ModelError::StateSlotMismatch("expected SsmRecurrent slot")),
        }
    }

    pub fn as_spiking(&self) -> ModelResult<&SpikingStateSlot> {
        match self {
            Self::Spiking(s) => Ok(s),
            _ => Err(ModelError::StateSlotMismatch("expected Spiking slot")),
        }
    }

    pub fn as_calibration_stats(&self) -> ModelResult<&CalibrationStatsSlot> {
        match self {
            Self::CalibrationAndStats(c) => Ok(c),
            _ => Err(ModelError::StateSlotMismatch("expected CalibrationAndStats slot")),
        }
    }
}

// ============================================================================
// Pure Functional CoW ModelStateContainer (Alias: StateBank)
// ============================================================================

/// Pure functional O(1) CoW runtime state container (`0B` training state).
/// Alias: `StateBank` (P9-R2).
#[derive(Clone)]
pub struct ModelStateContainer {
    registry: Arc<NetRegistry>,
    slots: Arc<BTreeMap<StateSlotKey, ModelStateSlot>>,
    stamp: StateEpochStamp,
    next_branch_seq: Arc<AtomicU64>,
    max_fork_branches: usize,
}

pub type StateBank = ModelStateContainer;

impl ModelStateContainer {
    pub const DEFAULT_MAX_FORK_BRANCHES: usize = 65_536;

    pub fn empty(registry: Arc<NetRegistry>) -> Self {
        Self {
            registry,
            slots: Arc::new(BTreeMap::new()),
            stamp: StateEpochStamp::ROOT,
            next_branch_seq: Arc::new(AtomicU64::new(2)),
            max_fork_branches: Self::DEFAULT_MAX_FORK_BRANCHES,
        }
    }

    pub fn with_max_fork_branches(mut self, max_branches: usize) -> Self {
        self.max_fork_branches = max_branches.max(1);
        self
    }

    pub fn from_entries(
        registry: Arc<NetRegistry>,
        entries: impl IntoIterator<Item = (StateSlotKey, ModelStateSlot)>,
    ) -> ModelResult<Self> {
        let mut container = Self::empty(registry);
        for (k, v) in entries {
            container.insert_slot(k, v)?;
        }
        Ok(container)
    }

    fn validate_key_and_slot(&self, key: StateSlotKey, slot: &ModelStateSlot) -> ModelResult<()> {
        self.registry.require_subnet(key.role)?;
        if key.kind != slot.kind() {
            return Err(ModelError::StateSlotMismatch(
                "StateSlotKey::kind != ModelStateSlot::kind",
            ));
        }
        slot.validate()
    }

    pub fn get(&self, key: StateSlotKey) -> Option<&ModelStateSlot> {
        self.slots.get(&key)
    }

    pub fn require(&self, key: StateSlotKey) -> ModelResult<&ModelStateSlot> {
        self.get(key)
            .ok_or(ModelError::StateSlotMismatch("requested StateSlotKey not found"))
    }

    /// Persistent CoW update: original container remains completely untouched!
    pub fn with_slot(&self, key: StateSlotKey, slot: ModelStateSlot) -> ModelResult<Self> {
        self.validate_key_and_slot(key, &slot)?;
        let mut next = self.clone();
        Arc::make_mut(&mut next.slots).insert(key, slot);
        next.stamp.generation += 1;
        Ok(next)
    }

    /// Consuming CoW update: zero map clone when `Arc::strong_count == 1`.
    pub fn into_with_slot(mut self, key: StateSlotKey, slot: ModelStateSlot) -> ModelResult<Self> {
        self.validate_key_and_slot(key, &slot)?;
        Arc::make_mut(&mut self.slots).insert(key, slot);
        self.stamp.generation += 1;
        Ok(self)
    }

    pub fn insert_slot(
        &mut self,
        key: StateSlotKey,
        slot: ModelStateSlot,
    ) -> ModelResult<Option<ModelStateSlot>> {
        self.validate_key_and_slot(key, &slot)?;
        let prev = Arc::make_mut(&mut self.slots).insert(key, slot);
        self.stamp.generation += 1;
        Ok(prev)
    }

    pub fn advance_epoch(&mut self, expected_epoch: u64) -> ModelResult<u64> {
        if self.stamp.epoch != expected_epoch {
            return Err(ModelError::EpochMismatch {
                expected: expected_epoch,
                actual: self.stamp.epoch,
            });
        }
        self.stamp.epoch += 1;
        Ok(self.stamp.epoch)
    }

    /// O(1) CoW branch fork for serving beam search / speculative decoding trees.
    /// When `policy == StateForkPolicy::DeepDetachSequence`, pass `Some(ctx)` to physically copy
    /// sequence buffers (KV/SSM/Spiking) onto separate storage.
    pub fn fork_branch(
        &self,
        policy: StateForkPolicy,
        deep_ctx: Option<&ComputeContext>,
    ) -> ModelResult<Self> {
        let new_branch_id = self.next_branch_seq.fetch_add(1, Ordering::Relaxed);
        if (new_branch_id as usize) > self.max_fork_branches + 1 {
            return Err(ModelError::ForkBranchLimitExceeded {
                limit: self.max_fork_branches,
            });
        }
        let next_slots = match policy {
            StateForkPolicy::ZeroCopyCowAll | StateForkPolicy::CowSequenceShareStats => {
                // O(1) Arc refcount bump — true zero-copy CoW until a branch mutates!
                Arc::clone(&self.slots)
            }
            StateForkPolicy::ResetSequenceKeepStats => {
                let kept: BTreeMap<StateSlotKey, ModelStateSlot> = self
                    .slots
                    .iter()
                    .filter(|(k, _)| k.kind == ModelStateSlotKind::CalibrationAndStats)
                    .map(|(k, v)| (*k, v.clone()))
                    .collect();
                Arc::new(kept)
            }
            StateForkPolicy::DeepDetachSequence => {
                let ctx = deep_ctx.ok_or(ModelError::InvalidArgument(
                    "DeepDetachSequence requires ComputeContext",
                ))?;
                let mut detached = BTreeMap::new();
                for (k, v) in self.slots.iter() {
                    let cloned = match v {
                        ModelStateSlot::KvCache(kv) => {
                            ModelStateSlot::KvCache(kv.deep_clone(ctx)?)
                        }
                        ModelStateSlot::SsmRecurrent(s) => {
                            let hb = s.hidden_state.to_raw_bytes(ctx)?;
                            let hshape = tensor_shape_i64(&s.hidden_state);
                            let nh = DenseTensor::from_raw_bytes(
                                ctx,
                                &hshape,
                                s.hidden_state.storage_format(),
                                &hb,
                            )?;
                            let nc = match &s.conv_state {
                                Some(c) => {
                                    let cb = c.to_raw_bytes(ctx)?;
                                    let cshape = tensor_shape_i64(c);
                                    Some(DenseTensor::from_raw_bytes(
                                        ctx,
                                        &cshape,
                                        c.storage_format(),
                                        &cb,
                                    )?)
                                }
                                None => None,
                            };
                            ModelStateSlot::SsmRecurrent(SsmRecurrentState {
                                hidden_state: nh,
                                conv_state: nc,
                                step_index: s.step_index,
                            })
                        }
                        ModelStateSlot::Spiking(sp) => {
                            let mb = sp.membrane_potential.to_raw_bytes(ctx)?;
                            let mshape = tensor_shape_i64(&sp.membrane_potential);
                            let nm = DenseTensor::from_raw_bytes(
                                ctx,
                                &mshape,
                                sp.membrane_potential.storage_format(),
                                &mb,
                            )?;
                            ModelStateSlot::Spiking(SpikingStateSlot {
                                membrane_potential: nm,
                                refractory_counter: sp.refractory_counter.clone(),
                                timestep: sp.timestep,
                            })
                        }
                        ModelStateSlot::CalibrationAndStats(c) => {
                            ModelStateSlot::CalibrationAndStats(c.clone())
                        }
                    };
                    detached.insert(*k, cloned);
                }
                Arc::new(detached)
            }
        };

        Ok(Self {
            registry: Arc::clone(&self.registry),
            slots: next_slots,
            stamp: StateEpochStamp {
                generation: self.stamp.generation,
                epoch: self.stamp.epoch,
                branch_id_raw: new_branch_id,
                parent_branch_id_raw: self.stamp.branch_id_raw,
            },
            next_branch_seq: Arc::clone(&self.next_branch_seq),
            max_fork_branches: self.max_fork_branches,
        })
    }

    pub const fn stamp(&self) -> StateEpochStamp {
        self.stamp
    }

    pub const fn generation(&self) -> u64 {
        self.stamp.generation
    }

    pub const fn epoch(&self) -> u64 {
        self.stamp.epoch
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn slots_arc_strong_count(&self) -> usize {
        Arc::strong_count(&self.slots)
    }
}
