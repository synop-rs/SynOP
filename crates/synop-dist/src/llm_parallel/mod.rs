//! Next-Generation LLM Distributed Parallelism (0-D2H Device-Resident Paths)
//!
//! Extends `synop-dist` beyond baseline 5D parallelism with modern large-scale LLM training &
//! serving strategies:
//! 1. [`ZigZagRingAttentionCp`]: Symmetric `(i, 2P-1-i)` chunk pairing for 1.0x causal FLOP
//!    load balance across Ring Context Parallel ranks (zero D2H).
//! 2. [`HybridUlyssesRingCp`]: 2D Context Parallelism (USP: intra-node `Ulysses` All-to-All ×
//!    inter-node `Ring` P2P) over a 2D `DeviceMesh` `[cp_ring, cp_ulysses]` (zero D2H).
//! 3. [`Interleaved1F1BSchedule`], [`ZeroBubblePpSchedule`] (`ZB-H1`/`ZB-H2` splitting `B` and `W`),
//!    and [`DualPipeSchedule`] (bidirectional pipeline with MoE comm/compute overlap ticks).
//! 4. [`AsyncTensorParallelLinear`]: Micro-tiled Colwise/Rowwise TP overlapping `CommStreamPool`
//!    collectives with GEMM execution (zero D2H).
//! 5. [`PdDisaggregationCoordinator`] & [`DpAttnEpFfnRouter`]: Serving-side Prefill–Decode
//!    disaggregation with Paged KV handoff and Attention-DP + MoE-EP hybrid routing.

use std::sync::Arc;

use synop_compute::ComputeContext;

use crate::mesh::DeviceMesh;

mod cp;
mod pipeline;
mod tp_serving;

pub use cp::{HybridUlyssesRingCp, ZigZagRingAttentionCp};
pub use pipeline::{
    AdvancedPpAction, DualPipeSchedule, Interleaved1F1BSchedule, ZeroBubblePpSchedule,
    ZeroBubbleVariant,
};
pub use tp_serving::{
    AsyncTensorParallelLinear, DpAttnEpFfnRouter, KvTransferPacket, PdDisaggregationCoordinator,
};

fn mesh_slot(mesh: &DeviceMesh, global_rank: usize) -> usize {
    mesh.global_ranks()
        .iter()
        .position(|&r| r == global_rank)
        .expect("global_rank in mesh")
}

fn select_ctxs(ctxs: &[Arc<ComputeContext>], ranks: &[usize]) -> Vec<Arc<ComputeContext>> {
    ranks.iter().map(|&r| Arc::clone(&ctxs[r])).collect()
}
