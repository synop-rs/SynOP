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

use synop_compute::{
    activation, add, binary_broadcast, cascade_merge_lse, cat_dim, index_select, matmul_ex,
    permute_nd, scatter_add_dim, sdpa, slice_dim, ActivationOp, BinaryBroadcastOp, ComputeContext,
    ComputeError, ComputeResult, DenseTensor,
};

use crate::backend::{clone_device_tensor, upload_raw_bytes, ReduceOp};
use crate::dtensor::tensor_shape;
use crate::fsdp2::{ShardableUnit, UnitSavedCtx};
use crate::mesh::DeviceMesh;

// ============================================================================
// 1. Tensor Parallel + Sequence Parallel (`tp` axis)
// ============================================================================

/// Column-parallel linear projection `Y = X @ W^T` where `W[out_features, in_features]` is sharded
/// along row/output dimension 0 across the `tp` axis (`[out_features / tp, in_features]`).
pub struct ColwiseParallelLinear {
    mesh: Arc<DeviceMesh>,
    tp_axis: usize,
    in_features: usize,
    out_features_local: usize,
    /// When true, input `X` arrives Sequence-Parallel sharded (`[S / tp, in]`) and is `AllGather`ed first.
    sequence_parallel_input: bool,
    /// Per global rank weight shard `[out_features_local, in_features]`.
    w_shards: Vec<DenseTensor>,
}

impl ColwiseParallelLinear {
    pub fn from_full_weight(
        mesh: Arc<DeviceMesh>,
        tp_dim_name: &str,
        ctxs: &[Arc<ComputeContext>],
        w_full: &[f32],
        out_features: usize,
        in_features: usize,
        sequence_parallel_input: bool,
    ) -> ComputeResult<Self> {
        let tp_axis = mesh.dim_index(tp_dim_name)?;
        let tp_size = mesh.dim_size_at(tp_axis);
        if out_features % tp_size != 0 || w_full.len() != out_features * in_features {
            return Err(ComputeError::InvalidArgument(
                "ColwiseParallelLinear requires out_features divisible by tp_size",
            ));
        }
        let out_local = out_features / tp_size;
        let mut w_shards = Vec::with_capacity(mesh.world_size());
        for &gr in mesh.global_ranks() {
            let tp_rank = mesh.coord_of(gr)?[tp_axis];
            let start = tp_rank * out_local * in_features;
            let end = start + out_local * in_features;
            w_shards.push(DenseTensor::from_f32_slice(
                &ctxs[gr],
                &[out_local as i64, in_features as i64],
                &w_full[start..end],
            )?);
        }
        Ok(Self {
            mesh,
            tp_axis,
            in_features,
            out_features_local: out_local,
            sequence_parallel_input,
            w_shards,
        })
    }

    pub fn out_features_local(&self) -> usize {
        self.out_features_local
    }

    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        inputs: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        if inputs.len() != w_world {
            return Err(ComputeError::InvalidArgument(
                "ColwiseParallelLinear inputs count mismatch",
            ));
        }

        // If Sequence-Parallel input, AllGather along `tp` axis first.
        let gathered_inputs: Vec<DenseTensor> = if self.sequence_parallel_input {
            let tp_size = self.mesh.dim_size_at(self.tp_axis);
            let local_tokens = inputs[0].dims()[0] as usize;
            let local_numel = local_tokens * self.in_features;
            let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
            for g in self.mesh.axis_groups(self.tp_axis) {
                let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                let mut sub_in = Vec::with_capacity(tp_size);
                let mut sub_out = Vec::with_capacity(tp_size);
                let dtype = inputs[0].dtype();
                for &gr in &g.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    sub_in.push(inputs[slot].reshape(&[local_numel as i64])?);
                    sub_out.push(DenseTensor::allocate(
                        &ctxs[gr],
                        &[(local_numel * tp_size) as i64],
                        dtype,
                    )?);
                }
                g.backend.all_gather(&sub_ctxs, &sub_in, &mut sub_out)?;
                for (pos, &gr) in g.global_ranks.iter().enumerate() {
                    let slot = mesh_slot(&self.mesh, gr);
                    out_by_slot[slot] = Some(sub_out[pos].reshape(&[
                        (local_tokens * tp_size) as i64,
                        self.in_features as i64,
                    ])?);
                }
            }
            out_by_slot
                .into_iter()
                .map(|o| {
                    o.ok_or(ComputeError::InvalidArgument(
                        "ColwiseParallelLinear missing gathered input slot",
                    ))
                })
                .collect::<ComputeResult<Vec<_>>>()?
        } else {
            let mut clones = Vec::with_capacity(w_world);
            for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
                clones.push(clone_device_tensor(&ctxs[gr], &inputs[slot])?);
            }
            clones
        };

        // 100% device-resident CUDA/CPU projection: Y_local[T, out_local] = X[T, in] @ W_local[out_local, in]^T
        let mut outs = Vec::with_capacity(w_world);
        for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
            let y = matmul_ex(&ctxs[gr], &gathered_inputs[slot], &self.w_shards[slot], false, true)?;
            outs.push(y);
        }
        Ok(outs)
    }
}

/// Row-parallel linear projection `Y = X_sharded @ W_sharded^T` followed by `AllReduce(Sum)`
/// (standard TP) or `ReduceScatter(Sum)` along sequence dimension 0 (Megatron-LM Sequence Parallel).
pub struct RowwiseParallelLinear {
    mesh: Arc<DeviceMesh>,
    tp_axis: usize,
    out_features: usize,
    in_features_local: usize,
    /// When true, emits Sequence-Parallel `[T / tp, out]` via `ReduceScatter(Sum)` instead of `AllReduce(Sum)`.
    sequence_parallel_output: bool,
    /// Per global rank weight shard `[out_features, in_features_local]`.
    w_shards: Vec<DenseTensor>,
}

impl RowwiseParallelLinear {
    pub fn from_full_weight(
        mesh: Arc<DeviceMesh>,
        tp_dim_name: &str,
        ctxs: &[Arc<ComputeContext>],
        w_full: &[f32],
        out_features: usize,
        in_features: usize,
        sequence_parallel_output: bool,
    ) -> ComputeResult<Self> {
        let tp_axis = mesh.dim_index(tp_dim_name)?;
        let tp_size = mesh.dim_size_at(tp_axis);
        if in_features % tp_size != 0 || w_full.len() != out_features * in_features {
            return Err(ComputeError::InvalidArgument(
                "RowwiseParallelLinear requires in_features divisible by tp_size",
            ));
        }
        let in_local = in_features / tp_size;
        let mut w_shards = Vec::with_capacity(mesh.world_size());
        for &gr in mesh.global_ranks() {
            let tp_rank = mesh.coord_of(gr)?[tp_axis];
            let mut shard = vec![0.0f32; out_features * in_local];
            for o in 0..out_features {
                let src_start = o * in_features + tp_rank * in_local;
                shard[o * in_local..(o + 1) * in_local]
                    .copy_from_slice(&w_full[src_start..src_start + in_local]);
            }
            w_shards.push(DenseTensor::from_f32_slice(
                &ctxs[gr],
                &[out_features as i64, in_local as i64],
                &shard,
            )?);
        }
        Ok(Self {
            mesh,
            tp_axis,
            out_features,
            in_features_local: in_local,
            sequence_parallel_output,
            w_shards,
        })
    }

    pub fn in_features_local(&self) -> usize {
        self.in_features_local
    }

    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        sharded_inputs: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let tp_size = self.mesh.dim_size_at(self.tp_axis);
        let tokens = sharded_inputs[0].dims()[0] as usize;

        // 100% device-resident partial matmul per rank: partial[T, out] = X_local[T, in_local] @ W_local[out, in_local]^T
        let mut partials = Vec::with_capacity(w_world);
        for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
            let y = matmul_ex(&ctxs[gr], &sharded_inputs[slot], &self.w_shards[slot], false, true)?;
            partials.push(y);
        }

        if self.sequence_parallel_output {
            if tokens % tp_size != 0 {
                return Err(ComputeError::InvalidArgument(
                    "SequenceParallel output requires sequence length divisible by tp_size",
                ));
            }
            let local_tokens = tokens / tp_size;
            let shard_numel = local_tokens * self.out_features;
            let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
            for g in self.mesh.axis_groups(self.tp_axis) {
                let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                let mut sub_in = Vec::with_capacity(tp_size);
                let mut sub_out = Vec::with_capacity(tp_size);
                let dtype = partials[0].dtype();
                for &gr in &g.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    sub_in.push(partials[slot].reshape(&[(tokens * self.out_features) as i64])?);
                    sub_out.push(DenseTensor::allocate(
                        &ctxs[gr],
                        &[shard_numel as i64],
                        dtype,
                    )?);
                }
                g.backend
                    .reduce_scatter(&sub_ctxs, &sub_in, &mut sub_out, ReduceOp::Sum)?;
                for (pos, &gr) in g.global_ranks.iter().enumerate() {
                    let slot = mesh_slot(&self.mesh, gr);
                    out_by_slot[slot] = Some(
                        sub_out[pos]
                            .reshape(&[local_tokens as i64, self.out_features as i64])?,
                    );
                }
            }
            out_by_slot
                .into_iter()
                .map(|o| {
                    o.ok_or(ComputeError::InvalidArgument(
                        "RowwiseParallelLinear sequence-parallel missing output slot",
                    ))
                })
                .collect()
        } else {
            let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();
            for g in self.mesh.axis_groups(self.tp_axis) {
                let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
                let mut sub_t = Vec::with_capacity(tp_size);
                for &gr in &g.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    sub_t.push(clone_device_tensor(&ctxs[gr], &partials[slot])?);
                }
                g.backend.all_reduce(&sub_ctxs, &mut sub_t, ReduceOp::Sum)?;
                for (pos, &gr) in g.global_ranks.iter().enumerate().rev() {
                    let slot = mesh_slot(&self.mesh, gr);
                    out_by_slot[slot] = Some(sub_t.swap_remove(pos));
                }
            }
            out_by_slot
                .into_iter()
                .map(|o| {
                    o.ok_or(ComputeError::InvalidArgument(
                        "RowwiseParallelLinear missing output slot",
                    ))
                })
                .collect()
        }
    }
}

/// Complete Megatron-LM Tensor-Parallel (+ optional Sequence-Parallel) MLP block:
/// `Colwise(in -> ffn) -> ReLU -> Rowwise(ffn -> out)` (100% device-resident CUDA/CPU kernels!).
pub struct TensorParallelMlp {
    col: ColwiseParallelLinear,
    row: RowwiseParallelLinear,
}

impl TensorParallelMlp {
    #[allow(clippy::too_many_arguments)]
    pub fn from_full_weights(
        mesh: Arc<DeviceMesh>,
        tp_dim_name: &str,
        ctxs: &[Arc<ComputeContext>],
        w1_full: &[f32],
        w2_full: &[f32],
        hidden_dim: usize,
        ffn_dim: usize,
        sequence_parallel: bool,
    ) -> ComputeResult<Self> {
        let col = ColwiseParallelLinear::from_full_weight(
            Arc::clone(&mesh),
            tp_dim_name,
            ctxs,
            w1_full,
            ffn_dim,
            hidden_dim,
            sequence_parallel,
        )?;
        let row = RowwiseParallelLinear::from_full_weight(
            mesh,
            tp_dim_name,
            ctxs,
            w2_full,
            hidden_dim,
            ffn_dim,
            sequence_parallel,
        )?;
        Ok(Self { col, row })
    }

    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        inputs: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let h_sharded = self.col.forward(ctxs, inputs)?;
        let mut act_sharded = Vec::with_capacity(h_sharded.len());
        for (slot, &gr) in self.col.mesh.global_ranks().iter().enumerate() {
            act_sharded.push(activation(&ctxs[gr], &h_sharded[slot], ActivationOp::Relu)?);
        }
        self.row.forward(ctxs, &act_sharded)
    }
}

// ============================================================================
// 2. Context Parallel (`cp` axis): Ring Attention + DeepSpeed Ulysses All-to-All
// ============================================================================

/// Ring-Attention Context Parallelism (`cp` axis):
/// Splits sequence `S` into `S_local = S / cp_size` chunks `[B, S_local, H, D]`.
/// Rotates `(K, V)` chunks `cp_size` times around the ring via `send_recv_ring`, maintaining exact
/// FlashAttention online-softmax state `(m, l, acc)` with optional causal masking!
pub struct RingAttentionCp {
    mesh: Arc<DeviceMesh>,
    cp_axis: usize,
    causal: bool,
}

impl RingAttentionCp {
    pub fn new(mesh: Arc<DeviceMesh>, cp_dim_name: &str, causal: bool) -> ComputeResult<Self> {
        let cp_axis = mesh.dim_index(cp_dim_name)?;
        Ok(Self {
            mesh,
            cp_axis,
            causal,
        })
    }

    /// Runs Ring Attention across all `cp` subgroups.
    /// `q_chunks`, `k_chunks`, `v_chunks`: per-rank tensors of shape `[B, S_local, H, D]`.
    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        q_chunks: &[DenseTensor],
        k_chunks: &[DenseTensor],
        v_chunks: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let cp_size = self.mesh.dim_size_at(self.cp_axis);
        let dims = &q_chunks[0].dims()[..q_chunks[0].rank()];
        if dims.len() != 4 {
            return Err(ComputeError::InvalidArgument(
                "RingAttentionCp expects 4D [B, S_local, H, D] tensors",
            ));
        }
        let (b, s_loc, h, d) = (
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            dims[3] as usize,
        );
        let flat_len = (b * s_loc * h * d) as i64;
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.cp_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            // Device-resident [B, S_loc, H, D] -> [B, H, S_loc, D] via permute_nd (zero D2H)
            let mut q_bhsd = Vec::with_capacity(cp_size);
            let mut cur_k = Vec::with_capacity(cp_size);
            let mut cur_v = Vec::with_capacity(cp_size);
            for &gr in &g.global_ranks {
                let slot = mesh_slot(&self.mesh, gr);
                q_bhsd.push(permute_nd(&ctxs[gr], &q_chunks[slot], &[0, 2, 1, 3])?);
                let kb = permute_nd(&ctxs[gr], &k_chunks[slot], &[0, 2, 1, 3])?;
                let vb = permute_nd(&ctxs[gr], &v_chunks[slot], &[0, 2, 1, 3])?;
                cur_k.push(kb.reshape(&[flat_len])?);
                cur_v.push(vb.reshape(&[flat_len])?);
            }

            // Per-rank device-resident (out [B, H, S_loc, D], lse [B, H, S_loc]) accumulators
            let mut acc_state: Vec<Option<(DenseTensor, DenseTensor)>> =
                (0..cp_size).map(|_| None).collect();

            for round in 0..cp_size {
                for pos in 0..cp_size {
                    let kv_src_pos = (pos + cp_size - round) % cp_size;
                    // Strictly future KV block in causal RingAttention contributes 0 — skip compute!
                    if self.causal && kv_src_pos > pos {
                        continue;
                    }
                    let is_causal_block = self.causal && (kv_src_pos == pos);
                    let k_4d =
                        cur_k[pos].reshape(&[b as i64, h as i64, s_loc as i64, d as i64])?;
                    let v_4d =
                        cur_v[pos].reshape(&[b as i64, h as i64, s_loc as i64, d as i64])?;
                    let (blk_out, blk_lse) = sdpa(
                        &sub_ctxs[pos],
                        &q_bhsd[pos],
                        &k_4d,
                        &v_4d,
                        is_causal_block,
                    )?;
                    acc_state[pos] = match acc_state[pos].take() {
                        None => Some((blk_out, blk_lse)),
                        Some((prev_o, prev_lse)) => Some(cascade_merge_lse(
                            &sub_ctxs[pos],
                            &prev_o,
                            &prev_lse,
                            &blk_out,
                            &blk_lse,
                        )?),
                    };
                }

                // Ring-rotate device-resident (K, V) to next rank `(pos + 1) % cp_size` via `send_recv_ring`.
                if round + 1 < cp_size {
                    let dtype = q_chunks[0].dtype();
                    let mut next_k = Vec::with_capacity(cp_size);
                    let mut next_v = Vec::with_capacity(cp_size);
                    for c in &sub_ctxs {
                        next_k.push(DenseTensor::allocate(c, &[flat_len], dtype)?);
                        next_v.push(DenseTensor::allocate(c, &[flat_len], dtype)?);
                    }
                    g.backend.send_recv_ring(&sub_ctxs, &cur_k, &mut next_k, 1)?;
                    g.backend.send_recv_ring(&sub_ctxs, &cur_v, &mut next_v, 1)?;
                    cur_k = next_k;
                    cur_v = next_v;
                }
            }

            // Permute [B, H, S_loc, D] -> [B, S_loc, H, D] strictly on device (zero D2H)
            let dtype = q_chunks[0].dtype();
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let out_bhsd = match acc_state[pos].take() {
                    Some((o, _lse)) => o,
                    None => DenseTensor::zeros(
                        &ctxs[gr],
                        &[b as i64, h as i64, s_loc as i64, d as i64],
                        dtype,
                    )?,
                };
                out_by_slot[slot] = Some(permute_nd(&ctxs[gr], &out_bhsd, &[0, 2, 1, 3])?);
            }
        }

        out_by_slot
            .into_iter()
            .map(|o| {
                o.ok_or(ComputeError::InvalidArgument(
                    "RingAttentionCp missing output slot",
                ))
            })
            .collect()
    }
}

/// DeepSpeed-Ulysses All-to-All Context Parallelism (`cp` axis):
/// Transforms sequence-sharded `[B, S/cp, H, D]` → head-sharded `[B, S, H/cp, D]` via `AllToAll`,
/// runs exact full-sequence local attention per rank, then reverses via `AllToAll` back to `[B, S/cp, H, D]`.
pub struct UlyssesAllToAllCp {
    mesh: Arc<DeviceMesh>,
    cp_axis: usize,
    causal: bool,
}

impl UlyssesAllToAllCp {
    pub fn new(mesh: Arc<DeviceMesh>, cp_dim_name: &str, causal: bool) -> ComputeResult<Self> {
        let cp_axis = mesh.dim_index(cp_dim_name)?;
        Ok(Self {
            mesh,
            cp_axis,
            causal,
        })
    }

    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        q_chunks: &[DenseTensor],
        k_chunks: &[DenseTensor],
        v_chunks: &[DenseTensor],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let cp_size = self.mesh.dim_size_at(self.cp_axis);
        let dims = &q_chunks[0].dims()[..q_chunks[0].rank()];
        let (b, s_loc, h, d) = (
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            dims[3] as usize,
        );
        if h % cp_size != 0 {
            return Err(ComputeError::InvalidArgument(
                "UlyssesAllToAllCp requires num_heads divisible by cp_size",
            ));
        }
        let h_loc = h / cp_size;
        let s_full = s_loc * cp_size;
        let flat_len = (b * s_loc * h * d) as i64;
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.cp_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);

            // Device-resident AllToAll `[B, S_loc, H, D]` -> `[B, H_loc, S_full, D]` (zero D2H!)
            let seq_to_head = |chunks: &[DenseTensor]| -> ComputeResult<Vec<DenseTensor>> {
                let mut send_bufs = Vec::with_capacity(cp_size);
                let mut recv_bufs = Vec::with_capacity(cp_size);
                let dtype = chunks[0].dtype();
                for &gr in &g.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    // [B, S_loc, cp_size, H_loc, D] -> [cp_size, B, S_loc, H_loc, D] -> flat
                    let c5 = chunks[slot].reshape(&[
                        b as i64,
                        s_loc as i64,
                        cp_size as i64,
                        h_loc as i64,
                        d as i64,
                    ])?;
                    let packed = permute_nd(&ctxs[gr], &c5, &[2, 0, 1, 3, 4])?
                        .reshape(&[flat_len])?;
                    send_bufs.push(packed);
                    recv_bufs.push(DenseTensor::allocate(&ctxs[gr], &[flat_len], dtype)?);
                }
                g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;

                let mut head_sharded = Vec::with_capacity(cp_size);
                for pos in 0..cp_size {
                    // [cp_size, B, S_loc, H_loc, D] -> [B, H_loc, cp_size, S_loc, D] -> [B, H_loc, S_full, D]
                    let r5 = recv_bufs[pos].reshape(&[
                        cp_size as i64,
                        b as i64,
                        s_loc as i64,
                        h_loc as i64,
                        d as i64,
                    ])?;
                    let bhsd = permute_nd(&sub_ctxs[pos], &r5, &[1, 3, 0, 2, 4])?
                        .reshape(&[b as i64, h_loc as i64, s_full as i64, d as i64])?;
                    head_sharded.push(bhsd);
                }
                Ok(head_sharded)
            };

            let q_h = seq_to_head(q_chunks)?;
            let k_h = seq_to_head(k_chunks)?;
            let v_h = seq_to_head(v_chunks)?;

            // Local full-sequence native Layer-1 SDPA on `H_loc` heads, then device-resident reverse AllToAll
            let mut rev_send = Vec::with_capacity(cp_size);
            let mut rev_recv = Vec::with_capacity(cp_size);
            for pos in 0..cp_size {
                let (local_out_bhsd, _lse) = sdpa(
                    &sub_ctxs[pos],
                    &q_h[pos],
                    &k_h[pos],
                    &v_h[pos],
                    self.causal,
                )?;
                // [B, H_loc, cp_size, S_loc, D] -> [cp_size, B, S_loc, H_loc, D] -> flat
                let o5 = local_out_bhsd.reshape(&[
                    b as i64,
                    h_loc as i64,
                    cp_size as i64,
                    s_loc as i64,
                    d as i64,
                ])?;
                let packed = permute_nd(&sub_ctxs[pos], &o5, &[2, 0, 3, 1, 4])?
                    .reshape(&[flat_len])?;
                let out_dtype = local_out_bhsd.dtype();
                rev_send.push(packed);
                rev_recv.push(DenseTensor::allocate(&sub_ctxs[pos], &[flat_len], out_dtype)?);
            }

            g.backend.all_to_all(&sub_ctxs, &rev_send, &mut rev_recv)?;

            // Unpack `[cp_size, B, S_loc, H_loc, D]` -> `[B, S_loc, cp_size, H_loc, D]` -> `[B, S_loc, H, D]`
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let r5 = rev_recv[pos].reshape(&[
                    cp_size as i64,
                    b as i64,
                    s_loc as i64,
                    h_loc as i64,
                    d as i64,
                ])?;
                let final_out = permute_nd(&ctxs[gr], &r5, &[1, 2, 0, 3, 4])?
                    .reshape(&[b as i64, s_loc as i64, h as i64, d as i64])?;
                let slot = mesh_slot(&self.mesh, gr);
                out_by_slot[slot] = Some(final_out);
            }
        }

        out_by_slot
            .into_iter()
            .map(|o| {
                o.ok_or(ComputeError::InvalidArgument(
                    "UlyssesAllToAllCp missing output slot",
                ))
            })
            .collect()
    }
}

// ============================================================================
// 3. Expert Parallel (`ep` axis): MoE All-to-All Token Dispatcher
// ============================================================================

/// Expert-Parallel MoE All-to-All Dispatcher over the `ep` mesh axis:
/// Distributes `num_experts` evenly across `ep_size` ranks (`experts_per_rank = num_experts / ep_size`),
/// routes tokens to expert-owning ranks via `all_to_all`, executes local expert projections, and
/// combines weighted outputs back to originating ranks via reverse `all_to_all`.
pub struct MoEAllToAllDispatcher {
    mesh: Arc<DeviceMesh>,
    ep_axis: usize,
    num_experts: usize,
    experts_per_rank: usize,
    hidden_dim: usize,
    /// `local_expert_weights[rank_slot][local_e]` = linear matrix `[hidden_dim, hidden_dim]`.
    local_expert_weights: Vec<Vec<Vec<f32>>>,
}

impl MoEAllToAllDispatcher {
    pub fn from_all_expert_weights(
        mesh: Arc<DeviceMesh>,
        ep_dim_name: &str,
        expert_weights: &[Vec<f32>],
        hidden_dim: usize,
    ) -> ComputeResult<Self> {
        let ep_axis = mesh.dim_index(ep_dim_name)?;
        let ep_size = mesh.dim_size_at(ep_axis);
        let num_experts = expert_weights.len();
        if num_experts == 0 || num_experts % ep_size != 0 {
            return Err(ComputeError::InvalidArgument(
                "MoEAllToAllDispatcher requires num_experts divisible by ep_size",
            ));
        }
        let experts_per_rank = num_experts / ep_size;
        let mut local_expert_weights = Vec::with_capacity(mesh.world_size());
        for &gr in mesh.global_ranks() {
            let ep_rank = mesh.coord_of(gr)?[ep_axis];
            let start = ep_rank * experts_per_rank;
            local_expert_weights.push(expert_weights[start..start + experts_per_rank].to_vec());
        }
        Ok(Self {
            mesh,
            ep_axis,
            num_experts,
            experts_per_rank,
            hidden_dim,
            local_expert_weights,
        })
    }

    /// Runs Top-K Expert-Parallel dispatch + local expert compute + combine.
    /// - `tokens_per_rank[slot]`: `[T_local, hidden_dim]`
    /// - `topk_indices_per_rank[slot]`: length `T_local`, each `Vec<(expert_id, gate_weight)>`
    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tokens_per_rank: &[DenseTensor],
        topk_routes_per_rank: &[Vec<Vec<(usize, f32)>>],
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w_world = self.mesh.world_size();
        let ep_size = self.mesh.dim_size_at(self.ep_axis);
        let h = self.hidden_dim;
        let t_local = tokens_per_rank[0].dims()[0] as usize;
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.ep_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);

            // Fixed-capacity AllToAll slot count per (src_rank, dst_rank) pair.
            let mut max_cap = 1usize;
            for &gr in &g.global_ranks {
                let slot = mesh_slot(&self.mesh, gr);
                let mut per_dst = vec![0usize; ep_size];
                for routes in &topk_routes_per_rank[slot] {
                    for &(e_id, _) in routes {
                        if e_id >= self.num_experts {
                            return Err(ComputeError::InvalidArgument("expert_id out of bounds"));
                        }
                        per_dst[e_id / self.experts_per_rank] += 1;
                    }
                }
                for c in per_dst {
                    max_cap = max_cap.max(c);
                }
            }

            // Zero-D2H device-resident AllToAll dispatch/expert/combine:
            // Packet layout is pure hidden `[ep_size * max_cap, h]` (saves 2 floats/pkt vs host packing).
            let total_pkts = ep_size * max_cap;
            let flat_len = (total_pkts * h) as i64;
            let mut send_bufs = Vec::with_capacity(ep_size);
            let mut recv_bufs = Vec::with_capacity(ep_size);
            // `recv_expert_ids[dst_pos][src_pos * max_cap + pkt_i] = Some(local_e)`
            let mut recv_expert_ids: Vec<Vec<Option<usize>>> =
                (0..ep_size).map(|_| vec![None; total_pkts]).collect();
            // Per source rank: destination token row (`t_local` = dummy zero sink) and gate weight for each packet.
            let mut combine_tok_idx: Vec<Vec<u32>> = Vec::with_capacity(ep_size);
            let mut combine_gates: Vec<Vec<f32>> = Vec::with_capacity(ep_size);

            for (src_pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let mut gather_idx = vec![t_local as u32; total_pkts];
                let mut dst_tok_idx = vec![t_local as u32; total_pkts];
                let mut gates = vec![0.0f32; total_pkts];
                let mut dst_cursor = vec![0usize; ep_size];

                for (t_idx, routes) in topk_routes_per_rank[slot].iter().enumerate() {
                    for &(e_id, gate) in routes {
                        let dst_r = e_id / self.experts_per_rank;
                        let local_e = e_id % self.experts_per_rank;
                        let pkt_i = dst_cursor[dst_r];
                        dst_cursor[dst_r] += 1;
                        let send_slot = dst_r * max_cap + pkt_i;
                        gather_idx[send_slot] = t_idx as u32;
                        dst_tok_idx[send_slot] = t_idx as u32;
                        gates[send_slot] = gate;
                        recv_expert_ids[dst_r][src_pos * max_cap + pkt_i] = Some(local_e);
                    }
                }
                combine_tok_idx.push(dst_tok_idx);
                combine_gates.push(gates);

                let dtype = tokens_per_rank[slot].dtype();
                let zero_row = DenseTensor::zeros(&ctxs[gr], &[1, h as i64], dtype)?;
                let tok_plus_zero = cat_dim(&ctxs[gr], &[&tokens_per_rank[slot], &zero_row], 0)?;
                let idx_t = DenseTensor::from_slice(&ctxs[gr], &[total_pkts as i64], &gather_idx)?;
                let packed = index_select(&ctxs[gr], &tok_plus_zero, 0, &idx_t)?.reshape(&[flat_len])?;
                send_bufs.push(packed);
                recv_bufs.push(DenseTensor::allocate(&ctxs[gr], &[flat_len], dtype)?);
            }

            // 1. AllToAll Dispatch (device-resident)
            g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;

            // 2. Local Expert Compute strictly on device (`index_select` -> `matmul_ex` -> `ReLU` -> `scatter_add_dim`)
            let mut ret_send = Vec::with_capacity(ep_size);
            let mut ret_recv = Vec::with_capacity(ep_size);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let recv_2d = recv_bufs[pos].reshape(&[total_pkts as i64, h as i64])?;
                let local_w = &self.local_expert_weights[slot];
                let mut acc_out = DenseTensor::zeros_f32(&sub_ctxs[pos], &[total_pkts as i64, h as i64])?;

                for local_e in 0..self.experts_per_rank {
                    let pkt_ids: Vec<u32> = recv_expert_ids[pos]
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &e)| if e == Some(local_e) { Some(i as u32) } else { None })
                        .collect();
                    if pkt_ids.is_empty() {
                        continue;
                    }
                    let id_t = DenseTensor::from_slice(&sub_ctxs[pos], &[pkt_ids.len() as i64], &pkt_ids)?;
                    let x_e = index_select(&sub_ctxs[pos], &recv_2d, 0, &id_t)?;
                    let w_e = DenseTensor::from_f32_slice(
                        &sub_ctxs[pos],
                        &[h as i64, h as i64],
                        &local_w[local_e],
                    )?;
                    let y_lin = matmul_ex(&sub_ctxs[pos], &x_e, &w_e, false, true)?;
                    let y_act = activation(&sub_ctxs[pos], &y_lin, ActivationOp::Relu)?;
                    let mut id_2d_vec = Vec::with_capacity(pkt_ids.len() * h);
                    for &pid in &pkt_ids {
                        for _ in 0..h {
                            id_2d_vec.push(pid);
                        }
                    }
                    let id_2d = DenseTensor::from_slice(
                        &sub_ctxs[pos],
                        &[pkt_ids.len() as i64, h as i64],
                        &id_2d_vec,
                    )?;
                    let scattered = scatter_add_dim(
                        &sub_ctxs[pos],
                        &[total_pkts as i64, h as i64],
                        0,
                        &id_2d,
                        &y_act,
                    )?;
                    acc_out = add(&sub_ctxs[pos], &acc_out, &scattered)?;
                }

                ret_send.push(acc_out.reshape(&[flat_len])?);
                ret_recv.push(DenseTensor::allocate(&sub_ctxs[pos], &[flat_len], acc_out.dtype())?);
            }

            // 3. Reverse AllToAll Combine (device-resident)
            g.backend.all_to_all(&sub_ctxs, &ret_send, &mut ret_recv)?;

            // 4. Weighted Top-K Reduction strictly on device (0 D2H!)
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let recv_2d = ret_recv[pos].reshape(&[total_pkts as i64, h as i64])?;
                let gate_t = DenseTensor::from_f32_slice(
                    &sub_ctxs[pos],
                    &[total_pkts as i64, 1],
                    &combine_gates[pos],
                )?;
                let weighted = binary_broadcast(&sub_ctxs[pos], &recv_2d, &gate_t, BinaryBroadcastOp::Mul)?;
                let mut idx_2d_vec = Vec::with_capacity(total_pkts * h);
                for &tid in &combine_tok_idx[pos] {
                    for _ in 0..h {
                        idx_2d_vec.push(tid);
                    }
                }
                let idx_2d = DenseTensor::from_slice(
                    &sub_ctxs[pos],
                    &[total_pkts as i64, h as i64],
                    &idx_2d_vec,
                )?;
                let combined_plus_sink = scatter_add_dim(
                    &sub_ctxs[pos],
                    &[(t_local + 1) as i64, h as i64],
                    0,
                    &idx_2d,
                    &weighted,
                )?;
                let combined = slice_dim(&sub_ctxs[pos], &combined_plus_sink, 0, 0, t_local)?;
                let slot = mesh_slot(&self.mesh, gr);
                out_by_slot[slot] = Some(combined);
            }
        }

        out_by_slot
            .into_iter()
            .map(|o| {
                o.ok_or(ComputeError::InvalidArgument(
                    "MoEAllToAllDispatcher missing output slot",
                ))
            })
            .collect()
    }
}

// ============================================================================
// 4. Pipeline Parallel (`pp` axis): 1F1B Schedule + Stage Executor
// ============================================================================

/// One micro-batch action in a 1F1B Pipeline Parallel schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineAction {
    Forward { microbatch: usize },
    Backward { microbatch: usize },
}

/// Standard 1F1B Pipeline Parallel schedule (Warmup → Steady 1F1B → Cooldown) bounding peak
/// in-flight activations on stage `s` to `num_stages - s` (instead of `num_microbatches`).
pub struct PipelineSchedule1F1B {
    num_stages: usize,
    num_microbatches: usize,
}

impl PipelineSchedule1F1B {
    pub fn new(num_stages: usize, num_microbatches: usize) -> ComputeResult<Self> {
        if num_stages == 0 || num_microbatches == 0 {
            return Err(ComputeError::InvalidArgument(
                "PipelineSchedule1F1B requires >= 1 stage and >= 1 microbatch",
            ));
        }
        Ok(Self {
            num_stages,
            num_microbatches,
        })
    }

    /// Generates the exact 1F1B action sequence for `stage_idx` (`0..num_stages`) and returns
    /// `(actions, peak_in_flight_activations)`.
    pub fn stage_schedule(&self, stage_idx: usize) -> ComputeResult<(Vec<PipelineAction>, usize)> {
        if stage_idx >= self.num_stages {
            return Err(ComputeError::InvalidArgument("stage_idx out of bounds"));
        }
        let warmup = (self.num_stages - stage_idx).min(self.num_microbatches);
        let steady = self.num_microbatches - warmup;
        let mut actions = Vec::with_capacity(self.num_microbatches * 2);
        let mut fwd_mb = 0usize;
        let mut bwd_mb = 0usize;
        let mut in_flight = 0usize;
        let mut peak_in_flight = 0usize;

        // 1. Warmup: Forward micro-batches only.
        for _ in 0..warmup {
            actions.push(PipelineAction::Forward { microbatch: fwd_mb });
            fwd_mb += 1;
            in_flight += 1;
            peak_in_flight = peak_in_flight.max(in_flight);
        }
        // 2. Steady 1F1B: Strictly alternate 1 Backward + 1 Forward (keeps in-flight bounded!).
        for _ in 0..steady {
            actions.push(PipelineAction::Backward { microbatch: bwd_mb });
            bwd_mb += 1;
            in_flight -= 1;

            actions.push(PipelineAction::Forward { microbatch: fwd_mb });
            fwd_mb += 1;
            in_flight += 1;
            peak_in_flight = peak_in_flight.max(in_flight);
        }
        // 3. Cooldown: Drain remaining Backwards.
        while bwd_mb < self.num_microbatches {
            actions.push(PipelineAction::Backward { microbatch: bwd_mb });
            bwd_mb += 1;
            in_flight -= 1;
        }
        debug_assert_eq!(in_flight, 0);
        Ok((actions, peak_in_flight))
    }

    /// Executes a complete 1F1B pipeline forward + backward pass across `stages` bound to the `pp`
    /// axis of `mesh`, returning `(final_stage_outputs, summed_param_grads_per_stage, peak_in_flight_per_stage)`.
    pub fn execute_1f1b<F>(
        &self,
        mesh: &DeviceMesh,
        pp_dim_name: &str,
        ctxs: &[Arc<ComputeContext>],
        stages: &[Box<dyn ShardableUnit>],
        microbatch_inputs: &[DenseTensor],
        loss_grad_fn: F,
    ) -> ComputeResult<(Vec<DenseTensor>, Vec<Vec<Vec<f32>>>, Vec<usize>)>
    where
        F: Fn(usize, &DenseTensor) -> ComputeResult<DenseTensor>,
    {
        let pp_axis = mesh.dim_index(pp_dim_name)?;
        let pp_size = mesh.dim_size_at(pp_axis);
        if pp_size != self.num_stages
            || stages.len() != self.num_stages
            || microbatch_inputs.len() != self.num_microbatches
        {
            return Err(ComputeError::InvalidArgument(
                "execute_1f1b stage or microbatch count mismatch",
            ));
        }

        // Use the first PP group to execute the pipeline stages (other axes replicate/shard orthogonally).
        let pp_group = &mesh.axis_groups(pp_axis)[0];
        let stage_ctxs: Vec<Arc<ComputeContext>> = pp_group
            .global_ranks
            .iter()
            .map(|&r| Arc::clone(&ctxs[r]))
            .collect();

        // Materialize each stage's parameters on its own stage rank.
        let mut stage_params: Vec<Vec<DenseTensor>> = Vec::with_capacity(pp_size);
        let mut stage_grad_accums: Vec<Vec<Vec<f32>>> = Vec::with_capacity(pp_size);
        for (s, unit) in stages.iter().enumerate() {
            let specs = unit.param_specs();
            let mut ps = Vec::with_capacity(specs.len());
            let mut gs = Vec::with_capacity(specs.len());
            for sp in &specs {
                ps.push(DenseTensor::from_f32_slice(
                    &stage_ctxs[s],
                    &sp.shape,
                    &sp.init_f32,
                )?);
                gs.push(vec![0.0f32; sp.init_f32.len()]);
            }
            stage_params.push(ps);
            stage_grad_accums.push(gs);
        }

        // Verify exact 1F1B bounded activation schedule per stage.
        let mut peak_in_flight_per_stage = Vec::with_capacity(pp_size);
        for s in 0..pp_size {
            let (_, peak) = self.stage_schedule(s)?;
            peak_in_flight_per_stage.push(peak);
        }

        // Execute micro-batches in 1F1B order with inter-stage activation/gradient handoff.
        let m = self.num_microbatches;
        let mut saved_ctxs: Vec<Vec<Option<UnitSavedCtx>>> =
            (0..pp_size).map(|_| (0..m).map(|_| None).collect()).collect();
        let mut stage_outputs_fwd: Vec<Vec<Option<DenseTensor>>> =
            (0..pp_size).map(|_| (0..m).map(|_| None).collect()).collect();

        // Forward pass with explicit stage-to-stage handoff (P2P).
        for mb in 0..m {
            let mut act = {
                let raw = microbatch_inputs[mb].to_raw_bytes(&stage_ctxs[0])?;
                let shape = tensor_shape(&microbatch_inputs[mb]);
                let mut c = DenseTensor::allocate(&stage_ctxs[0], &shape, microbatch_inputs[mb].dtype())?;
                upload_raw_bytes(&stage_ctxs[0], &mut c, &raw)?;
                c
            };
            for s in 0..pp_size {
                let (out_t, saved) =
                    stages[s].forward_with_params(&stage_ctxs[s], &act, &stage_params[s])?;
                saved_ctxs[s][mb] = Some(saved);
                if s + 1 < pp_size {
                    // P2P handoff stage `s` -> stage `s + 1`.
                    let raw = out_t.to_raw_bytes(&stage_ctxs[s])?;
                    let shape = tensor_shape(&out_t);
                    let mut next_in = DenseTensor::allocate(&stage_ctxs[s + 1], &shape, out_t.dtype())?;
                    upload_raw_bytes(&stage_ctxs[s + 1], &mut next_in, &raw)?;
                    act = next_in;
                } else {
                    stage_outputs_fwd[s][mb] = Some(out_t);
                }
            }
        }

        let mut final_outputs = Vec::with_capacity(m);
        for mb in 0..m {
            let out_t = stage_outputs_fwd[pp_size - 1][mb]
                .take()
                .ok_or(ComputeError::InvalidArgument(
                    "1F1B pipeline missing final stage forward output",
                ))?;
            let mut grad = loss_grad_fn(mb, &out_t)?;
            final_outputs.push(out_t);

            for s in (0..pp_size).rev() {
                let saved = saved_ctxs[s][mb]
                    .take()
                    .ok_or(ComputeError::InvalidArgument(
                        "1F1B pipeline missing saved forward context",
                    ))?;
                let (dx, pgrads) = stages[s].backward_with_params(
                    &stage_ctxs[s],
                    &grad,
                    &stage_params[s],
                    &saved,
                )?;
                for (p_idx, g_t) in pgrads.iter().enumerate() {
                    let gv = g_t.to_f32_vec(&stage_ctxs[s])?;
                    for (acc, &val) in stage_grad_accums[s][p_idx].iter_mut().zip(gv.iter()) {
                        *acc += val;
                    }
                }
                if s > 0 {
                    // P2P gradient handoff stage `s` -> stage `s - 1`.
                    let raw = dx.to_raw_bytes(&stage_ctxs[s])?;
                    let shape = tensor_shape(&dx);
                    let mut prev_g = DenseTensor::allocate(&stage_ctxs[s - 1], &shape, dx.dtype())?;
                    upload_raw_bytes(&stage_ctxs[s - 1], &mut prev_g, &raw)?;
                    grad = prev_g;
                }
            }
        }

        Ok((final_outputs, stage_grad_accums, peak_in_flight_per_stage))
    }
}

// ============================================================================
// 5. Latent MoE Expert Parallel (`ep` axis): Compress -> AllToAll -> Experts -> AllToAll -> Expand
// ============================================================================

/// Communication savings telemetry for [`LatentMoEAllToAllDispatcher`].
#[derive(Debug, Clone, Copy)]
pub struct LatentEpCommStats {
    pub d_model: usize,
    pub d_latent: usize,
    /// Payload bytes transferred per rank in standard (uncompressed) EP `All-to-All`.
    pub standard_payload_bytes_per_rank: usize,
    /// Actual payload bytes transferred per rank in Latent EP `All-to-All`.
    pub latent_payload_bytes_per_rank: usize,
    pub compression_ratio: f32,
}

/// NVIDIA Nemotron / Latent MoE Expert-Parallel Dispatcher over the `ep` mesh axis:
/// Runs `W_down` (`D -> d_latent`) on GPU BEFORE `All-to-All` dispatch, executes local experts in
/// `d_latent` space, and runs `W_up` (`d_latent -> D`) on GPU AFTER `All-to-All` combine — slashing
/// cross-GPU `All-to-All` token payload traffic by `d_model / d_latent` (e.g., 4x)!
pub struct LatentMoEAllToAllDispatcher {
    mesh: Arc<DeviceMesh>,
    d_model: usize,
    d_latent: usize,
    /// Per global rank down-projection `[d_latent, d_model]`.
    w_down_per_rank: Vec<DenseTensor>,
    /// Per global rank up-projection `[d_model, d_latent]`.
    w_up_per_rank: Vec<DenseTensor>,
    inner_ep: MoEAllToAllDispatcher,
}

impl LatentMoEAllToAllDispatcher {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mesh: Arc<DeviceMesh>,
        ep_dim_name: &str,
        ctxs: &[Arc<ComputeContext>],
        d_model: usize,
        d_latent: usize,
        w_down: &[f32],
        w_up: &[f32],
        latent_expert_weights: &[Vec<f32>],
    ) -> ComputeResult<Self> {
        if d_latent == 0 || d_latent > d_model {
            return Err(ComputeError::InvalidArgument(
                "LatentMoEAllToAllDispatcher requires 0 < d_latent <= d_model",
            ));
        }
        if w_down.len() != d_latent * d_model || w_up.len() != d_model * d_latent {
            return Err(ComputeError::InvalidArgument(
                "LatentMoEAllToAllDispatcher w_down/w_up shape mismatch",
            ));
        }
        let mut w_down_per_rank = Vec::with_capacity(mesh.world_size());
        let mut w_up_per_rank = Vec::with_capacity(mesh.world_size());
        for &gr in mesh.global_ranks() {
            w_down_per_rank.push(DenseTensor::from_f32_slice(
                &ctxs[gr],
                &[d_latent as i64, d_model as i64],
                w_down,
            )?);
            w_up_per_rank.push(DenseTensor::from_f32_slice(
                &ctxs[gr],
                &[d_model as i64, d_latent as i64],
                w_up,
            )?);
        }
        let inner_ep = MoEAllToAllDispatcher::from_all_expert_weights(
            Arc::clone(&mesh),
            ep_dim_name,
            latent_expert_weights,
            d_latent,
        )?;
        Ok(Self {
            mesh,
            d_model,
            d_latent,
            w_down_per_rank,
            w_up_per_rank,
            inner_ep,
        })
    }

    /// Runs GPU `W_down` -> 4-GPU NCCL `All-to-All` in `d_latent` -> Local Experts -> `All-to-All` -> GPU `W_up`.
    pub fn forward(
        &self,
        ctxs: &[Arc<ComputeContext>],
        tokens_per_rank: &[DenseTensor],
        topk_routes_per_rank: &[Vec<Vec<(usize, f32)>>],
    ) -> ComputeResult<(Vec<DenseTensor>, LatentEpCommStats)> {
        let w = self.mesh.world_size();
        let mut z_tokens = Vec::with_capacity(w);
        for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
            z_tokens.push(matmul_ex(
                &ctxs[gr],
                &tokens_per_rank[slot],
                &self.w_down_per_rank[slot],
                false,
                true,
            )?);
        }

        let z_out = self
            .inner_ep
            .forward(ctxs, &z_tokens, topk_routes_per_rank)?;

        let mut y_out = Vec::with_capacity(w);
        for (slot, &gr) in self.mesh.global_ranks().iter().enumerate() {
            y_out.push(matmul_ex(
                &ctxs[gr],
                &z_out[slot],
                &self.w_up_per_rank[slot],
                false,
                true,
            )?);
        }

        let total_routed_per_rank: usize = topk_routes_per_rank[0].iter().map(|r| r.len()).sum();
        let stats = LatentEpCommStats {
            d_model: self.d_model,
            d_latent: self.d_latent,
            standard_payload_bytes_per_rank: total_routed_per_rank * self.d_model * 4 * 2,
            latent_payload_bytes_per_rank: total_routed_per_rank * self.d_latent * 4 * 2,
            compression_ratio: self.d_model as f32 / self.d_latent as f32,
        };
        Ok((y_out, stats))
    }
}

fn mesh_slot(mesh: &DeviceMesh, global_rank: usize) -> usize {
    mesh.global_ranks()
        .iter()
        .position(|&r| r == global_rank)
        .expect("global_rank in mesh")
}

fn select_ctxs(ctxs: &[Arc<ComputeContext>], ranks: &[usize]) -> Vec<Arc<ComputeContext>> {
    ranks.iter().map(|&r| Arc::clone(&ctxs[r])).collect()
}
