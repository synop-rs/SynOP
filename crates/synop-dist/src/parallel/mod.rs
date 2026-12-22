//! Composable N-D Parallelism Primitives over [`DeviceMesh`] (synthesizes cleanly with FSDP2/HSDP):
//! 1. **Tensor Parallel + Sequence Parallel (`tp`)**: [`ColwiseParallelLinear`], [`RowwiseParallelLinear`],
//!    [`TensorParallelMlp`] (`AllReduce` or Megatron-LM Sequence-Parallel `AllGather`/`ReduceScatter`).
//! 2. **Context Parallel (`cp`)**: [`RingAttentionCp`] (P2P ring KV rotation with exact Online Softmax
//!    + optional causal masking) and [`UlyssesAllToAllCp`] (seq↔head `AllToAll` transpose attention).
//! 3. **Expert Parallel (`ep`)**: [`MoEAllToAllDispatcher`] (Top-K token routing, `AllToAll` dispatch,
//!    local expert compute, reverse `AllToAll` combine).
//! 4. **Pipeline Parallel (`pp`)**: [`PipelineSchedule1F1B`] (Warmup → Steady 1F1B → Cooldown schedule
//!    with bounded `<= P` in-flight activations and P2P stage-to-stage activation/gradient handoff).

use std::sync::Arc;

use synop_compute::ComputeContext;

use crate::mesh::DeviceMesh;

mod cp;
mod ep;
mod pp;
mod tp;

pub use cp::{RingAttentionCp, UlyssesAllToAllCp};
pub use ep::{LatentEpCommStats, LatentMoEAllToAllDispatcher, MoEAllToAllDispatcher};
pub use pp::{PipelineAction, PipelineSchedule1F1B};
pub use tp::{ColwiseParallelLinear, RowwiseParallelLinear, TensorParallelMlp};

fn mesh_slot(mesh: &DeviceMesh, global_rank: usize) -> usize {
    mesh.global_ranks()
        .iter()
        .position(|&r| r == global_rank)
        .expect("global_rank in mesh")
}

fn select_ctxs(ctxs: &[Arc<ComputeContext>], ranks: &[usize]) -> Vec<Arc<ComputeContext>> {
    ranks.iter().map(|&r| Arc::clone(&ctxs[r])).collect()
}
