//! Model-agnostic O(1) recurrent state pool (`RecurrentStatePool`) with stream-ordered CoW
//! snapshot/rollback for hybrid SSM / Gated DeltaNet / Mamba-2 / GLA / RWKV serving engines.

use std::collections::HashMap;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;

use crate::core::sched::{ServeError, ServeResult};

/// Per-sequence O(1) state tensors for a single recurrent/linear-attention layer.
pub struct RecurrentLayerState {
    /// Short-conv ring buffer `[1, conv_dim, conv_kernel - 1]` (F32).
    pub conv_state: DenseTensor,
    /// Recurrent state matrix `[1, num_v_heads, head_k_dim, head_v_dim]` (F32).
    pub rec_state: DenseTensor,
}

impl RecurrentLayerState {
    pub fn zeros(
        ctx: &ComputeContext,
        conv_dim: usize,
        conv_window: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) -> ServeResult<Self> {
        Ok(Self {
            conv_state: DenseTensor::zeros(
                ctx,
                &[1, conv_dim.max(1) as i64, conv_window.max(1) as i64],
                ScalarDType::F32,
            )?,
            rec_state: DenseTensor::zeros(
                ctx,
                &[
                    1,
                    num_v_heads.max(1) as i64,
                    head_k_dim.max(1) as i64,
                    head_v_dim.max(1) as i64,
                ],
                ScalarDType::F32,
            )?,
        })
    }

    /// Stream-ordered Copy-on-Write clone (no host synchronize stall!).
    pub fn deep_clone(&self, ctx: &ComputeContext) -> ServeResult<Self> {
        let mut conv_state = self.conv_state.clone();
        conv_state.ensure_unique_storage(ctx)?;
        let mut rec_state = self.rec_state.clone();
        rec_state.ensure_unique_storage(ctx)?;
        Ok(Self {
            conv_state,
            rec_state,
        })
    }

    pub fn bytes(&self) -> usize {
        (self.conv_state.numel() + self.rec_state.numel()) * 4
    }
}

/// Device-resident snapshot of all recurrent layers belonging to one sequence (for speculative rollback).
pub struct RecurrentSeqSnapshot {
    pub layers: Vec<RecurrentLayerState>,
}

/// Manages O(1) recurrent states for any number of active sequences across `num_layers` layers.
pub struct RecurrentStatePool {
    pub num_layers: usize,
    pub conv_dim: usize,
    pub conv_window: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub sequences: HashMap<u64, Vec<RecurrentLayerState>>,
}

impl RecurrentStatePool {
    pub fn new(
        num_layers: usize,
        conv_dim: usize,
        conv_window: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) -> Self {
        Self {
            num_layers,
            conv_dim,
            conv_window,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            sequences: HashMap::new(),
        }
    }

    pub fn init_sequence(&mut self, ctx: &ComputeContext, seq_id: u64) -> ServeResult<()> {
        let mut layers = Vec::with_capacity(self.num_layers);
        for _ in 0..self.num_layers {
            layers.push(RecurrentLayerState::zeros(
                ctx,
                self.conv_dim,
                self.conv_window,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
            )?);
        }
        self.sequences.insert(seq_id, layers);
        Ok(())
    }

    pub fn free_sequence(&mut self, seq_id: u64) {
        self.sequences.remove(&seq_id);
    }

    pub fn layer_state_mut(
        &mut self,
        seq_id: u64,
        layer_idx: usize,
    ) -> ServeResult<&mut RecurrentLayerState> {
        let layers = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in RecurrentStatePool",
            })?;
        layers.get_mut(layer_idx).ok_or(ServeError::InvalidConfig {
            reason: "layer_idx out of bounds in RecurrentStatePool",
        })
    }

    pub fn layer_state(&self, seq_id: u64, layer_idx: usize) -> ServeResult<&RecurrentLayerState> {
        let layers = self
            .sequences
            .get(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in RecurrentStatePool",
            })?;
        layers.get(layer_idx).ok_or(ServeError::InvalidConfig {
            reason: "layer_idx out of bounds in RecurrentStatePool",
        })
    }

    pub fn snapshot(&self, ctx: &ComputeContext, seq_id: u64) -> ServeResult<RecurrentSeqSnapshot> {
        let layers = self
            .sequences
            .get(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in RecurrentStatePool::snapshot",
            })?;
        let mut cloned = Vec::with_capacity(layers.len());
        for st in layers {
            cloned.push(st.deep_clone(ctx)?);
        }
        Ok(RecurrentSeqSnapshot { layers: cloned })
    }

    pub fn restore(&mut self, seq_id: u64, snap: RecurrentSeqSnapshot) -> ServeResult<()> {
        let layers = self
            .sequences
            .get_mut(&seq_id)
            .ok_or(ServeError::InvalidConfig {
                reason: "unknown seq_id in RecurrentStatePool::restore",
            })?;
        *layers = snap.layers;
        Ok(())
    }

    pub fn total_bytes(&self) -> usize {
        self.sequences
            .values()
            .map(|ls| ls.iter().map(|l| l.bytes()).sum::<usize>())
            .sum()
    }
}
