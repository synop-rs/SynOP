//! Class 164 — `crates/synop-serve/src/core/state_and_online.rs`:
//! Unified SSM / RNN / Streaming SNN CoW `PagedStatePool` wrapping L4 `157::ModelStateSlot`,
//! `OnlineSequenceStateTable`, 16B `StateSlotHandle`, 32B `StateSnapshotToken`, and
//! pure-inference `OnlineSubgraphRecSysHook` wired to L2 `CsrMatrix::spmm` & L4 `ModelExecutor`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use synop_compute::{ComputeContext, DenseTensor};
use synop_hal::{DeviceHandle, ForkEpochStamp};
use synop_model::{
    AdapterId, ModelExecutor, ModelStateSlot, NetRole, SpikingStateSlot, SsmRecurrentState,
    StateSlotId,
};
use synop_tensor::CsrMatrix;

use crate::core::kv::PageLeaseGuard;
use crate::core::sched::{RequestId, SeqId, ServeError, ServeResult};

// ============================================================================
// Fixed-Layout POD Handles & 1B Recurrent Kind (164)
// ============================================================================

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecurrentStateKind {
    SsmMambaSsd = 0,
    LinearAttnFastWeight = 1,
    RnnLstmGru = 2,
    SpikingLifAlif = 3,
    HybridKvPlusSsm = 4,
    HybridKvPlusSnn = 5,
}

impl RecurrentStateKind {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::SsmMambaSsd),
            1 => Some(Self::LinearAttnFastWeight),
            2 => Some(Self::RnnLstmGru),
            3 => Some(Self::SpikingLifAlif),
            4 => Some(Self::HybridKvPlusSsm),
            5 => Some(Self::HybridKvPlusSnn),
            _ => None,
        }
    }
}

/// Exact **16-byte** Pure C99 POD handle with 16-bit ABA generation guard.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateSlotHandle {
    pub seq_id_raw: u64,
    pub slot_index: u32,
    pub generation: u16,
    pub kind_tag: u8,
    pub flags: u8,
}

impl StateSlotHandle {
    pub const FLAG_SWAPPED_HOST: u8 = 1 << 0;
    pub const FLAG_COW_SHARED: u8 = 1 << 1;
    pub const FLAG_DMA_PINNED: u8 = 1 << 2;

    pub const fn is_swapped_host(self) -> bool {
        (self.flags & Self::FLAG_SWAPPED_HOST) != 0
    }
}

/// Exact **32-byte** Pure C99 POD CoW snapshot token (speculative pre-verify / beam fork).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StateSnapshotToken {
    pub snapshot_id: u64,
    pub seq_id_raw: u64,
    pub captured_seq_pos: u64,
    pub slot_index: u32,
    pub slot_generation: u16,
    pub reason_tag: u8,
    pub _pad: u8,
}

impl StateSnapshotToken {
    pub const REASON_SPECULATIVE_PRE_VERIFY: u8 = 0;
    pub const REASON_BEAM_FORK: u8 = 1;
    pub const REASON_PRE_SWAP_CHECKPOINT: u8 = 2;
}

const _: () = {
    assert!(core::mem::size_of::<RecurrentStateKind>() == 1);
    assert!(core::mem::size_of::<StateSlotHandle>() == 16);
    assert!(core::mem::align_of::<StateSlotHandle>() == 8);
    assert!(core::mem::size_of::<StateSnapshotToken>() == 32);
    assert!(core::mem::align_of::<StateSnapshotToken>() == 8);
};

// ============================================================================
// O(1) Arc CoW `HybridSequenceState` Bridging L4 `157::ModelStateSlot`
// ============================================================================

#[derive(Clone)]
pub enum HybridSequenceState {
    Ssm {
        kind: RecurrentStateKind,
        layer_idx: u16,
        slot_id: StateSlotId,
        state: Arc<SsmRecurrentState>,
    },
    Spiking {
        layer_idx: u16,
        slot_id: StateSlotId,
        state: Arc<SpikingStateSlot>,
    },
    HybridMultiLayer {
        kind: RecurrentStateKind,
        ssm_layers: Vec<(u16, StateSlotId, Arc<SsmRecurrentState>)>,
        snn_layers: Vec<(u16, StateSlotId, Arc<SpikingStateSlot>)>,
    },
    SwappedHost {
        kind: RecurrentStateKind,
        host_values: Arc<Vec<f32>>,
        shape: Vec<i64>,
        seq_pos: u64,
    },
}

impl HybridSequenceState {
    pub fn kind(&self) -> RecurrentStateKind {
        match self {
            Self::Ssm { kind, .. } => *kind,
            Self::Spiking { .. } => RecurrentStateKind::SpikingLifAlif,
            Self::HybridMultiLayer { kind, .. } => *kind,
            Self::SwappedHost { kind, .. } => *kind,
        }
    }

    pub fn seq_pos(&self) -> u64 {
        match self {
            Self::Ssm { state, .. } => state.step_index,
            Self::Spiking { state, .. } => state.timestep as u64,
            Self::HybridMultiLayer {
                ssm_layers,
                snn_layers,
                ..
            } => ssm_layers
                .first()
                .map(|(_, _, s)| s.step_index)
                .or_else(|| snn_layers.first().map(|(_, _, s)| s.timestep as u64))
                .unwrap_or(0),
            Self::SwappedHost { seq_pos, .. } => *seq_pos,
        }
    }

    /// O(1) Arc CoW snapshot (0B HBM copy!).
    pub fn cow_snapshot(&self) -> Self {
        self.clone()
    }

    /// Bridges Layer 4 `157::ModelStateSlot` (strictly non-training slots) into Layer 5 `PagedStatePool`.
    pub fn from_model_state_slot(
        slot: &ModelStateSlot,
        layer_idx: u16,
        slot_id: StateSlotId,
    ) -> ServeResult<Self> {
        match slot {
            ModelStateSlot::SsmRecurrent(s) => Ok(Self::Ssm {
                kind: RecurrentStateKind::SsmMambaSsd,
                layer_idx,
                slot_id,
                state: Arc::new(s.clone()),
            }),
            ModelStateSlot::Spiking(s) => Ok(Self::Spiking {
                layer_idx,
                slot_id,
                state: Arc::new(s.clone()),
            }),
            _ => Err(ServeError::StateKindMismatch(
                "HybridSequenceState expects SsmRecurrent or Spiking ModelStateSlot",
            )),
        }
    }
}

// ============================================================================
// `PagedStatePool` & `OnlineSequenceStateTable`
// ============================================================================

struct StatePoolSlots {
    entries: Vec<Option<(u16, HybridSequenceState)>>,
    free_indices: Vec<u32>,
    next_snapshot_id: u64,
}

/// CoW state pool for SSM / Mamba / SSD / Streaming SNN sequences (strict lock order: `slots` -> `snapshots`,
/// out-of-lock tensor drops, DMA-lease-safe host swap).
pub struct PagedStatePool {
    device: DeviceHandle,
    max_slots: u32,
    slots: Mutex<StatePoolSlots>,
    snapshots: Mutex<HashMap<u64, (StateSnapshotToken, HybridSequenceState)>>,
    fork_epoch: ForkEpochStamp,
}

impl PagedStatePool {
    pub fn new(device: DeviceHandle, max_slots: u32) -> ServeResult<Arc<Self>> {
        if max_slots == 0 {
            return Err(ServeError::InvalidConfig {
                reason: "PagedStatePool max_slots must be > 0",
            });
        }
        let free_indices: Vec<u32> = (0..max_slots).rev().collect();
        Ok(Arc::new(Self {
            device,
            max_slots,
            slots: Mutex::new(StatePoolSlots {
                entries: vec![None; max_slots as usize],
                free_indices,
                next_snapshot_id: 1,
            }),
            snapshots: Mutex::new(HashMap::new()),
            fork_epoch: ForkEpochStamp::current(),
        }))
    }

    pub fn allocate_slot(
        &self,
        seq_id: SeqId,
        initial_state: HybridSequenceState,
    ) -> ServeResult<StateSlotHandle> {
        self.fork_epoch
            .verify_current()
            .map_err(|(expected_epoch, actual_epoch)| ServeError::ForkedChildInvalid {
                expected_epoch,
                actual_epoch,
            })?;
        let kind_tag = initial_state.kind() as u8;
        let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let idx = s.free_indices.pop().ok_or(ServeError::StateSlotExhausted {
            capacity: self.max_slots,
        })?;
        let next_gen = s.entries[idx as usize]
            .as_ref()
            .map(|(g, _)| g.wrapping_add(1).max(1))
            .unwrap_or(1);
        s.entries[idx as usize] = Some((next_gen, initial_state));
        Ok(StateSlotHandle {
            seq_id_raw: seq_id.raw(),
            slot_index: idx,
            generation: next_gen,
            kind_tag,
            flags: 0,
        })
    }

    pub fn update_slot(
        &self,
        handle: StateSlotHandle,
        next_state: HybridSequenceState,
    ) -> ServeResult<()> {
        let old = {
            let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let slot = s
                .entries
                .get_mut(handle.slot_index as usize)
                .ok_or(ServeError::StateKindMismatch("slot_index out of bounds"))?;
            let Some((g, cur)) = slot.as_mut() else {
                return Err(ServeError::StateKindMismatch("state slot not allocated"));
            };
            if *g != handle.generation {
                return Err(ServeError::StateKindMismatch("state slot generation ABA mismatch"));
            }
            std::mem::replace(cur, next_state)
        };
        drop(old); // Dropped strictly out-of-lock!
        Ok(())
    }

    pub fn get_state(&self, handle: StateSlotHandle) -> ServeResult<HybridSequenceState> {
        let s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let Some((g, st)) = s
            .entries
            .get(handle.slot_index as usize)
            .and_then(|o| o.as_ref())
        else {
            return Err(ServeError::StateKindMismatch("state slot not allocated"));
        };
        if *g != handle.generation {
            return Err(ServeError::StateKindMismatch("state slot generation ABA mismatch"));
        }
        Ok(st.clone())
    }

    /// O(1) CoW snapshot (0B HBM copy!).
    pub fn create_cow_snapshot(
        &self,
        handle: StateSlotHandle,
        reason_tag: u8,
    ) -> ServeResult<StateSnapshotToken> {
        let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let (captured_pos, snap_state) = {
            let Some((g, st)) = s
                .entries
                .get(handle.slot_index as usize)
                .and_then(|o| o.as_ref())
            else {
                return Err(ServeError::StateKindMismatch("state slot not allocated"));
            };
            if *g != handle.generation {
                return Err(ServeError::StateKindMismatch("state slot generation ABA mismatch"));
            }
            (st.seq_pos(), st.cow_snapshot())
        };
        let sid = s.next_snapshot_id;
        s.next_snapshot_id += 1;
        let token = StateSnapshotToken {
            snapshot_id: sid,
            seq_id_raw: handle.seq_id_raw,
            captured_seq_pos: captured_pos,
            slot_index: handle.slot_index,
            slot_generation: handle.generation,
            reason_tag,
            _pad: 0,
        };
        self.snapshots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(sid, (token, snap_state));
        Ok(token)
    }

    /// Atomically rolls back a sequence's SSM/SNN state to a previously captured CoW snapshot.
    pub fn rollback_to_snapshot(&self, token: StateSnapshotToken) -> ServeResult<()> {
        let old = {
            let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let snaps = self.snapshots.lock().unwrap_or_else(|e| e.into_inner());
            let (_, saved) = snaps
                .get(&token.snapshot_id)
                .ok_or(ServeError::SnapshotNotFound {
                    snapshot_id: token.snapshot_id,
                })?;
            let slot = s
                .entries
                .get_mut(token.slot_index as usize)
                .ok_or(ServeError::StateKindMismatch("slot_index out of bounds"))?;
            let Some((g, cur)) = slot.as_mut() else {
                return Err(ServeError::StateKindMismatch("state slot not allocated"));
            };
            if *g != token.slot_generation {
                return Err(ServeError::StateKindMismatch("rollback slot generation mismatch"));
            }
            std::mem::replace(cur, saved.cow_snapshot())
        };
        drop(old); // Dropped strictly out-of-lock!
        Ok(())
    }

    /// Forks a brand-new beam sequence from a snapshot in O(1) with 0B HBM copy.
    pub fn fork_slot_from_snapshot(
        &self,
        token: StateSnapshotToken,
        child_seq_id: SeqId,
    ) -> ServeResult<StateSlotHandle> {
        let cloned = {
            let snaps = self.snapshots.lock().unwrap_or_else(|e| e.into_inner());
            let (_, saved) = snaps
                .get(&token.snapshot_id)
                .ok_or(ServeError::SnapshotNotFound {
                    snapshot_id: token.snapshot_id,
                })?;
            saved.cow_snapshot()
        };
        let mut h = self.allocate_slot(child_seq_id, cloned)?;
        h.flags |= StateSlotHandle::FLAG_COW_SHARED;
        Ok(h)
    }

    /// Lease-safe host swap: statically blocked if an active `PageLeaseGuard` is present.
    pub fn swap_out_slot(
        &self,
        ctx: &ComputeContext,
        handle: &mut StateSlotHandle,
        active_lease_check: Option<&PageLeaseGuard>,
    ) -> ServeResult<()> {
        if let Some(guard) = active_lease_check {
            if guard.pinned_page_count() > 0 {
                return Err(ServeError::PagePinnedByDma {
                    seq_id: guard.seq_id(),
                    active_pins: guard.pinned_page_count() as u32,
                });
            }
        }
        let cur = self.get_state(*handle)?;
        let (vals, shape, kind, pos) = match &cur {
            HybridSequenceState::Ssm { kind, state, .. } => {
                let sh: Vec<i64> = (0..state.hidden_state.rank())
                    .map(|i| state.hidden_state.dims()[i] as i64)
                    .collect();
                (
                    state.hidden_state.to_f32_vec(ctx)?,
                    sh,
                    *kind,
                    state.step_index,
                )
            }
            HybridSequenceState::Spiking { state, .. } => {
                let sh: Vec<i64> = (0..state.membrane_potential.rank())
                    .map(|i| state.membrane_potential.dims()[i] as i64)
                    .collect();
                (
                    state.membrane_potential.to_f32_vec(ctx)?,
                    sh,
                    RecurrentStateKind::SpikingLifAlif,
                    state.timestep as u64,
                )
            }
            HybridSequenceState::SwappedHost { .. } => return Ok(()),
            HybridSequenceState::HybridMultiLayer { kind, .. } => (Vec::new(), Vec::new(), *kind, cur.seq_pos()),
        };
        self.update_slot(
            *handle,
            HybridSequenceState::SwappedHost {
                kind,
                host_values: Arc::new(vals),
                shape,
                seq_pos: pos,
            },
        )?;
        handle.flags |= StateSlotHandle::FLAG_SWAPPED_HOST;
        Ok(())
    }

    pub fn release_snapshot(&self, snapshot_id: u64) -> bool {
        self.snapshots.lock().unwrap_or_else(|e| e.into_inner()).remove(&snapshot_id).is_some()
    }

    pub fn free_slot(&self, handle: StateSlotHandle) -> ServeResult<()> {
        let removed = {
            let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let slot = s
                .entries
                .get_mut(handle.slot_index as usize)
                .ok_or(ServeError::StateKindMismatch("slot_index out of bounds"))?;
            let Some((g, _)) = slot.as_ref() else {
                return Err(ServeError::StateKindMismatch("state slot not allocated"));
            };
            if *g != handle.generation {
                return Err(ServeError::StateKindMismatch("free_slot generation mismatch"));
            }
            let r = slot.take();
            s.free_indices.push(handle.slot_index);
            r
        };
        drop(removed); // Dropped strictly out-of-lock!
        Ok(())
    }

    pub fn available_slots(&self) -> u32 {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).free_indices.len() as u32
    }

    pub const fn max_slots(&self) -> u32 {
        self.max_slots
    }

    pub const fn device(&self) -> DeviceHandle {
        self.device
    }
}

#[derive(Debug, Clone)]
pub struct OnlineSeqRecord {
    pub req_id: RequestId,
    pub state_slot: Option<StateSlotHandle>,
    pub snapshots: Vec<StateSnapshotToken>,
    pub adapter_slot_id: Option<u64>,
    pub disagg_peer_id: Option<u32>,
    pub seq_pos: u64,
}

pub struct OnlineSequenceStateTable {
    state_pool: Arc<PagedStatePool>,
    entries: RwLock<HashMap<SeqId, OnlineSeqRecord>>,
}

impl OnlineSequenceStateTable {
    pub fn new(state_pool: Arc<PagedStatePool>) -> Arc<Self> {
        Arc::new(Self {
            state_pool,
            entries: RwLock::new(HashMap::new()),
        })
    }

    pub fn register_sequence(
        &self,
        req_id: RequestId,
        seq_id: SeqId,
        state_slot: Option<StateSlotHandle>,
        adapter_slot_id: Option<u64>,
        disagg_peer_id: Option<u32>,
    ) -> ServeResult<()> {
        self.entries.write().unwrap_or_else(|e| e.into_inner()).insert(
            seq_id,
            OnlineSeqRecord {
                req_id,
                state_slot,
                snapshots: Vec::new(),
                adapter_slot_id,
                disagg_peer_id,
                seq_pos: 0,
            },
        );
        Ok(())
    }

    pub fn snapshot_sequence(
        &self,
        seq_id: SeqId,
        reason_tag: u8,
    ) -> ServeResult<Option<StateSnapshotToken>> {
        let mut entries = self.entries.write().unwrap_or_else(|e| e.into_inner());
        let rec = entries
            .get_mut(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        let Some(handle) = rec.state_slot else {
            return Ok(None);
        };
        let tok = self.state_pool.create_cow_snapshot(handle, reason_tag)?;
        rec.snapshots.push(tok);
        Ok(Some(tok))
    }

    pub fn rollback_sequence(
        &self,
        seq_id: SeqId,
        token: StateSnapshotToken,
    ) -> ServeResult<()> {
        self.state_pool.rollback_to_snapshot(token)?;
        if let Some(rec) = self.entries.write().unwrap_or_else(|e| e.into_inner()).get_mut(&seq_id) {
            rec.seq_pos = token.captured_seq_pos;
        }
        Ok(())
    }

    pub fn remove_sequence(&self, seq_id: SeqId) -> ServeResult<()> {
        let rec = self
            .entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&seq_id)
            .ok_or(ServeError::UnknownSequence(seq_id))?;
        for snap in rec.snapshots {
            self.state_pool.release_snapshot(snap.snapshot_id);
        }
        if let Some(handle) = rec.state_slot {
            let _ = self.state_pool.free_slot(handle);
        }
        Ok(())
    }

    /// Isolates `TransportAborted` faults by purging ONLY sequences belonging to `peer_id`.
    pub fn purge_peer_sequences(&self, peer_id: u32) -> usize {
        let victim_ids: Vec<SeqId> = self
            .entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(_, r)| r.disagg_peer_id == Some(peer_id))
            .map(|(k, _)| *k)
            .collect();
        let n = victim_ids.len();
        for sid in victim_ids {
            let _ = self.remove_sequence(sid);
        }
        n
    }

    pub fn state_pool(&self) -> &Arc<PagedStatePool> {
        &self.state_pool
    }
}

// ============================================================================
// Pure-Inference Online GNN Subgraph & RecSys Serving Hook (L2 `CsrMatrix` + L4)
// ============================================================================

/// Pure-inference online GNN subgraph aggregation (`synop_tensor::CsrMatrix::spmm`) and
/// RecSys ragged feature projection via Layer 4 [`ModelExecutor`] (0 METIS, 0 training state — INV-5).
pub struct OnlineSubgraphRecSysHook {
    device: DeviceHandle,
    fork_epoch: ForkEpochStamp,
}

impl OnlineSubgraphRecSysHook {
    pub fn new(device: DeviceHandle) -> Arc<Self> {
        Arc::new(Self {
            device,
            fork_epoch: ForkEpochStamp::current(),
        })
    }

    pub const fn device(&self) -> DeviceHandle {
        self.device
    }

    /// Runs live 1x-upload GPU/CPU CSR message passing (`A * X`) via Layer 2 `CsrMatrix::spmm`,
    /// then projects through Layer 4 [`ModelExecutor`] (supporting optional per-request LoRA adapter).
    pub fn serve_online_subgraph(
        &self,
        ctx: &ComputeContext,
        adjacency_csr: &CsrMatrix,
        node_features: &DenseTensor,
        model: &dyn ModelExecutor,
        role: NetRole,
        adapter_override: Option<AdapterId>,
    ) -> ServeResult<DenseTensor> {
        self.fork_epoch
            .verify_current()
            .map_err(|(expected_epoch, actual_epoch)| ServeError::ForkedChildInvalid {
                expected_epoch,
                actual_epoch,
            })?;
        let feat_t = synop_tensor::Tensor::from_dense(node_features.clone());
        let agg = adjacency_csr.spmm(ctx, &feat_t)?;
        Ok(model.forward_role_for_adapter(ctx, role, agg.as_dense(), adapter_override)?)
    }

    /// Runs ragged bag embedding sum-pooling on CPU/GPU and projects through Layer 4 [`ModelExecutor`].
    #[allow(clippy::too_many_arguments)]
    pub fn serve_ragged_embedding_bags(
        &self,
        ctx: &ComputeContext,
        embedding_table: &DenseTensor,
        indices: &[usize],
        offsets: &[usize],
        model: &dyn ModelExecutor,
        role: NetRole,
        adapter_override: Option<AdapterId>,
    ) -> ServeResult<DenseTensor> {
        if offsets.is_empty() {
            return Err(ServeError::OnlineGraphOrRecSysFailed(
                "offsets must be non-empty".to_owned(),
            ));
        }
        let table = embedding_table.to_f32_vec(ctx)?;
        let rows = embedding_table.dims()[0];
        let dim = embedding_table.dims()[1];
        let num_bags = offsets.len();
        let mut pooled = vec![0.0f32; num_bags * dim];
        for b in 0..num_bags {
            let start = offsets[b];
            let end = if b + 1 < num_bags {
                offsets[b + 1]
            } else {
                indices.len()
            };
            if start > end || end > indices.len() {
                return Err(ServeError::OnlineGraphOrRecSysFailed(
                    "ragged bag offsets out of bounds".to_owned(),
                ));
            }
            for &idx in &indices[start..end] {
                if idx >= rows {
                    return Err(ServeError::OnlineGraphOrRecSysFailed(
                        "embedding index out of bounds".to_owned(),
                    ));
                }
                let src = &table[idx * dim..(idx + 1) * dim];
                let dst = &mut pooled[b * dim..(b + 1) * dim];
                for d in 0..dim {
                    dst[d] += src[d];
                }
            }
        }
        let pooled_t = DenseTensor::from_f32_slice(ctx, &[num_bags as i64, dim as i64], &pooled)?;
        Ok(model.forward_role_for_adapter(ctx, role, &pooled_t, adapter_override)?)
    }
}
