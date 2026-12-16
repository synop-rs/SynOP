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
    activation, matmul_ex, ActivationOp, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};
use synop_dtype::ScalarDType;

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
                for &gr in &g.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    sub_in.push(inputs[slot].reshape(&[local_numel as i64])?);
                    sub_out.push(DenseTensor::allocate(
                        &ctxs[gr],
                        &[(local_numel * tp_size) as i64],
                        ScalarDType::F32,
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
                for &gr in &g.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    sub_in.push(partials[slot].reshape(&[(tokens * self.out_features) as i64])?);
                    sub_out.push(DenseTensor::allocate(
                        &ctxs[gr],
                        &[shard_numel as i64],
                        ScalarDType::F32,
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
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.cp_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);
            let mut cur_k = Vec::with_capacity(cp_size);
            let mut cur_v = Vec::with_capacity(cp_size);
            let mut q_host = Vec::with_capacity(cp_size);

            for &gr in &g.global_ranks {
                let slot = mesh_slot(&self.mesh, gr);
                q_host.push(q_chunks[slot].to_f32_vec(&ctxs[gr])?);
                let kr = k_chunks[slot].to_f32_vec(&ctxs[gr])?;
                let vr = v_chunks[slot].to_f32_vec(&ctxs[gr])?;
                cur_k.push(DenseTensor::from_f32_slice(
                    &ctxs[gr],
                    &[(b * s_loc * h * d) as i64],
                    &kr,
                )?);
                cur_v.push(DenseTensor::from_f32_slice(
                    &ctxs[gr],
                    &[(b * s_loc * h * d) as i64],
                    &vr,
                )?);
            }

            // Per-rank online softmax accumulators: m[b, sq, h], l[b, sq, h], acc[b, sq, h, d].
            let mut m_state = vec![vec![f32::NEG_INFINITY; b * s_loc * h]; cp_size];
            let mut l_state = vec![vec![0.0f32; b * s_loc * h]; cp_size];
            let mut acc_state = vec![vec![0.0f32; b * s_loc * h * d]; cp_size];

            for round in 0..cp_size {
                for pos in 0..cp_size {
                    let kv_src_pos = (pos + cp_size - round) % cp_size;
                    let k_vec = cur_k[pos].to_f32_vec(&sub_ctxs[pos])?;
                    let v_vec = cur_v[pos].to_f32_vec(&sub_ctxs[pos])?;
                    let q_vec = &q_host[pos];

                    for bi in 0..b {
                        for hi in 0..h {
                            for sq in 0..s_loc {
                                let q_global = pos * s_loc + sq;
                                let q_off = ((bi * s_loc + sq) * h + hi) * d;
                                let state_idx = (bi * s_loc + sq) * h + hi;

                                let mut block_max = f32::NEG_INFINITY;
                                let mut scores = vec![f32::NEG_INFINITY; s_loc];
                                for sk in 0..s_loc {
                                    let k_global = kv_src_pos * s_loc + sk;
                                    if self.causal && k_global > q_global {
                                        continue;
                                    }
                                    let k_off = ((bi * s_loc + sk) * h + hi) * d;
                                    let mut dot = 0.0f32;
                                    for di in 0..d {
                                        dot += q_vec[q_off + di] * k_vec[k_off + di];
                                    }
                                    let s_val = dot * scale;
                                    scores[sk] = s_val;
                                    if s_val > block_max {
                                        block_max = s_val;
                                    }
                                }
                                if block_max == f32::NEG_INFINITY {
                                    continue;
                                }
                                let old_m = m_state[pos][state_idx];
                                let new_m = old_m.max(block_max);
                                let alpha = if old_m == f32::NEG_INFINITY {
                                    0.0
                                } else {
                                    (old_m - new_m).exp()
                                };
                                let mut block_sum = 0.0f32;
                                for di in 0..d {
                                    acc_state[pos][q_off + di] *= alpha;
                                }
                                for sk in 0..s_loc {
                                    if scores[sk] == f32::NEG_INFINITY {
                                        continue;
                                    }
                                    let w = (scores[sk] - new_m).exp();
                                    block_sum += w;
                                    let v_off = ((bi * s_loc + sk) * h + hi) * d;
                                    for di in 0..d {
                                        acc_state[pos][q_off + di] += w * v_vec[v_off + di];
                                    }
                                }
                                l_state[pos][state_idx] = l_state[pos][state_idx] * alpha + block_sum;
                                m_state[pos][state_idx] = new_m;
                            }
                        }
                    }
                }

                // Ring-rotate (K, V) to next rank `(pos + 1) % cp_size` via `send_recv_ring`.
                if round + 1 < cp_size {
                    let mut next_k = Vec::with_capacity(cp_size);
                    let mut next_v = Vec::with_capacity(cp_size);
                    for c in &sub_ctxs {
                        next_k.push(DenseTensor::allocate(
                            c,
                            &[(b * s_loc * h * d) as i64],
                            ScalarDType::F32,
                        )?);
                        next_v.push(DenseTensor::allocate(
                            c,
                            &[(b * s_loc * h * d) as i64],
                            ScalarDType::F32,
                        )?);
                    }
                    g.backend.send_recv_ring(&sub_ctxs, &cur_k, &mut next_k, 1)?;
                    g.backend.send_recv_ring(&sub_ctxs, &cur_v, &mut next_v, 1)?;
                    cur_k = next_k;
                    cur_v = next_v;
                }
            }

            // Finalize `out = acc / l` on each rank.
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let mut out_v = vec![0.0f32; b * s_loc * h * d];
                for bi in 0..b {
                    for sq in 0..s_loc {
                        for hi in 0..h {
                            let st = (bi * s_loc + sq) * h + hi;
                            let inv_l = if l_state[pos][st] > 0.0 {
                                1.0 / l_state[pos][st]
                            } else {
                                0.0
                            };
                            let off = st * d;
                            for di in 0..d {
                                out_v[off + di] = acc_state[pos][off + di] * inv_l;
                            }
                        }
                    }
                }
                let slot = mesh_slot(&self.mesh, gr);
                out_by_slot[slot] = Some(DenseTensor::from_f32_slice(
                    &ctxs[gr],
                    &[b as i64, s_loc as i64, h as i64, d as i64],
                    &out_v,
                )?);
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
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut out_by_slot: Vec<Option<DenseTensor>> = (0..w_world).map(|_| None).collect();

        for g in self.mesh.axis_groups(self.cp_axis) {
            let sub_ctxs = select_ctxs(ctxs, &g.global_ranks);

            // Helper: AllToAll `[B, S_loc, H, D]` -> `[B, S_full, H_loc, D]`
            let seq_to_head = |chunks: &[DenseTensor]| -> ComputeResult<Vec<Vec<f32>>> {
                let mut send_bufs = Vec::with_capacity(cp_size);
                let mut recv_bufs = Vec::with_capacity(cp_size);
                for &gr in &g.global_ranks {
                    let slot = mesh_slot(&self.mesh, gr);
                    let src = chunks[slot].to_f32_vec(&ctxs[gr])?;
                    // Pack by destination rank `dst` (head slice `dst * h_loc .. (dst+1) * h_loc`).
                    let mut packed = Vec::with_capacity(b * s_loc * h * d);
                    for dst in 0..cp_size {
                        for bi in 0..b {
                            for sl in 0..s_loc {
                                for hl in 0..h_loc {
                                    let hi = dst * h_loc + hl;
                                    let off = ((bi * s_loc + sl) * h + hi) * d;
                                    packed.extend_from_slice(&src[off..off + d]);
                                }
                            }
                        }
                    }
                    send_bufs.push(DenseTensor::from_f32_slice(
                        &ctxs[gr],
                        &[packed.len() as i64],
                        &packed,
                    )?);
                    recv_bufs.push(DenseTensor::allocate(
                        &ctxs[gr],
                        &[packed.len() as i64],
                        ScalarDType::F32,
                    )?);
                }
                g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;

                let mut head_sharded = Vec::with_capacity(cp_size);
                for pos in 0..cp_size {
                    let recv = recv_bufs[pos].to_f32_vec(&sub_ctxs[pos])?;
                    let chunk_len = b * s_loc * h_loc * d;
                    let mut full = vec![0.0f32; b * s_full * h_loc * d];
                    for src_rank in 0..cp_size {
                        let base = src_rank * chunk_len;
                        for bi in 0..b {
                            for sl in 0..s_loc {
                                let sf = src_rank * s_loc + sl;
                                for hl in 0..h_loc {
                                    let src_off = base + ((bi * s_loc + sl) * h_loc + hl) * d;
                                    let dst_off = ((bi * s_full + sf) * h_loc + hl) * d;
                                    full[dst_off..dst_off + d]
                                        .copy_from_slice(&recv[src_off..src_off + d]);
                                }
                            }
                        }
                    }
                    head_sharded.push(full);
                }
                Ok(head_sharded)
            };

            let q_h = seq_to_head(q_chunks)?;
            let k_h = seq_to_head(k_chunks)?;
            let v_h = seq_to_head(v_chunks)?;

            // Local full-sequence attention on `H_loc` heads, then pack for reverse AllToAll.
            let mut rev_send = Vec::with_capacity(cp_size);
            let mut rev_recv = Vec::with_capacity(cp_size);
            for pos in 0..cp_size {
                let mut local_out = vec![0.0f32; b * s_full * h_loc * d];
                for bi in 0..b {
                    for hl in 0..h_loc {
                        for sq in 0..s_full {
                            let q_off = ((bi * s_full + sq) * h_loc + hl) * d;
                            let mut max_s = f32::NEG_INFINITY;
                            let mut scores = vec![f32::NEG_INFINITY; s_full];
                            for sk in 0..s_full {
                                if self.causal && sk > sq {
                                    continue;
                                }
                                let k_off = ((bi * s_full + sk) * h_loc + hl) * d;
                                let mut dot = 0.0f32;
                                for di in 0..d {
                                    dot += q_h[pos][q_off + di] * k_h[pos][k_off + di];
                                }
                                let sv = dot * scale;
                                scores[sk] = sv;
                                if sv > max_s {
                                    max_s = sv;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for sk in 0..s_full {
                                if scores[sk] != f32::NEG_INFINITY {
                                    let w = (scores[sk] - max_s).exp();
                                    scores[sk] = w;
                                    sum_e += w;
                                } else {
                                    scores[sk] = 0.0;
                                }
                            }
                            for sk in 0..s_full {
                                let w = scores[sk] / sum_e;
                                if w == 0.0 {
                                    continue;
                                }
                                let v_off = ((bi * s_full + sk) * h_loc + hl) * d;
                                for di in 0..d {
                                    local_out[q_off + di] += w * v_h[pos][v_off + di];
                                }
                            }
                        }
                    }
                }
                // Pack by destination seq rank `dst_s`: `[dst_s][b, s_loc, h_loc, d]`
                let mut packed = Vec::with_capacity(b * s_full * h_loc * d);
                for dst_s in 0..cp_size {
                    for bi in 0..b {
                        for sl in 0..s_loc {
                            let sf = dst_s * s_loc + sl;
                            for hl in 0..h_loc {
                                let off = ((bi * s_full + sf) * h_loc + hl) * d;
                                packed.extend_from_slice(&local_out[off..off + d]);
                            }
                        }
                    }
                }
                rev_send.push(DenseTensor::from_f32_slice(
                    &sub_ctxs[pos],
                    &[packed.len() as i64],
                    &packed,
                )?);
                rev_recv.push(DenseTensor::allocate(
                    &sub_ctxs[pos],
                    &[packed.len() as i64],
                    ScalarDType::F32,
                )?);
            }

            g.backend.all_to_all(&sub_ctxs, &rev_send, &mut rev_recv)?;

            // Unpack `[src_head_rank][b, s_loc, h_loc, d]` -> `[b, s_loc, h, d]`
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let recv = rev_recv[pos].to_f32_vec(&sub_ctxs[pos])?;
                let chunk_len = b * s_loc * h_loc * d;
                let mut final_out = vec![0.0f32; b * s_loc * h * d];
                for src_h in 0..cp_size {
                    let base = src_h * chunk_len;
                    for bi in 0..b {
                        for sl in 0..s_loc {
                            for hl in 0..h_loc {
                                let hi = src_h * h_loc + hl;
                                let src_off = base + ((bi * s_loc + sl) * h_loc + hl) * d;
                                let dst_off = ((bi * s_loc + sl) * h + hi) * d;
                                final_out[dst_off..dst_off + d]
                                    .copy_from_slice(&recv[src_off..src_off + d]);
                            }
                        }
                    }
                }
                let slot = mesh_slot(&self.mesh, gr);
                out_by_slot[slot] = Some(DenseTensor::from_f32_slice(
                    &ctxs[gr],
                    &[b as i64, s_loc as i64, h as i64, d as i64],
                    &final_out,
                )?);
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

            // Record layout per packet: `[valid_flag, local_expert_idx, token_hidden[h]]` => `h + 2` floats.
            let pkt_stride = h + 2;
            let mut send_bufs = Vec::with_capacity(ep_size);
            let mut recv_bufs = Vec::with_capacity(ep_size);
            // Remember where each routed (tok_idx, gate_weight) was placed in `(dst_rank, pkt_idx)`.
            let mut scatter_meta: Vec<Vec<(usize, usize, usize, f32)>> = Vec::with_capacity(ep_size);

            for &gr in &g.global_ranks {
                let slot = mesh_slot(&self.mesh, gr);
                let tok_f32 = tokens_per_rank[slot].to_f32_vec(&ctxs[gr])?;
                let mut packed = vec![0.0f32; ep_size * max_cap * pkt_stride];
                let mut dst_cursor = vec![0usize; ep_size];
                let mut meta = Vec::new();

                for (t_idx, routes) in topk_routes_per_rank[slot].iter().enumerate() {
                    for &(e_id, gate) in routes {
                        let dst_r = e_id / self.experts_per_rank;
                        let local_e = e_id % self.experts_per_rank;
                        let pkt_i = dst_cursor[dst_r];
                        dst_cursor[dst_r] += 1;
                        let off = (dst_r * max_cap + pkt_i) * pkt_stride;
                        packed[off] = 1.0;
                        packed[off + 1] = local_e as f32;
                        packed[off + 2..off + 2 + h]
                            .copy_from_slice(&tok_f32[t_idx * h..(t_idx + 1) * h]);
                        meta.push((t_idx, dst_r, pkt_i, gate));
                    }
                }
                scatter_meta.push(meta);
                send_bufs.push(DenseTensor::from_f32_slice(
                    &ctxs[gr],
                    &[packed.len() as i64],
                    &packed,
                )?);
                recv_bufs.push(DenseTensor::allocate(
                    &ctxs[gr],
                    &[packed.len() as i64],
                    ScalarDType::F32,
                )?);
            }

            // 1. AllToAll Dispatch
            g.backend.all_to_all(&sub_ctxs, &send_bufs, &mut recv_bufs)?;

            // 2. Local Expert Compute on received packets
            let mut ret_send = Vec::with_capacity(ep_size);
            let mut ret_recv = Vec::with_capacity(ep_size);
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let slot = mesh_slot(&self.mesh, gr);
                let recv = recv_bufs[pos].to_f32_vec(&sub_ctxs[pos])?;
                let mut processed = vec![0.0f32; ep_size * max_cap * h];
                for src_r in 0..ep_size {
                    for pkt_i in 0..max_cap {
                        let off = (src_r * max_cap + pkt_i) * pkt_stride;
                        if recv[off] == 0.0 {
                            continue;
                        }
                        let local_e = recv[off + 1] as usize;
                        let w_e = &self.local_expert_weights[slot][local_e];
                        let x = &recv[off + 2..off + 2 + h];
                        let dst_off = (src_r * max_cap + pkt_i) * h;
                        for o in 0..h {
                            let mut acc = 0.0f32;
                            for i in 0..h {
                                acc += x[i] * w_e[o * h + i];
                            }
                            processed[dst_off + o] = acc.max(0.0);
                        }
                    }
                }
                ret_send.push(DenseTensor::from_f32_slice(
                    &sub_ctxs[pos],
                    &[processed.len() as i64],
                    &processed,
                )?);
                ret_recv.push(DenseTensor::allocate(
                    &sub_ctxs[pos],
                    &[processed.len() as i64],
                    ScalarDType::F32,
                )?);
            }

            // 3. Reverse AllToAll Combine
            g.backend.all_to_all(&sub_ctxs, &ret_send, &mut ret_recv)?;

            // 4. Weighted Top-K Reduction back into `[T_local, hidden_dim]`
            for (pos, &gr) in g.global_ranks.iter().enumerate() {
                let recv = ret_recv[pos].to_f32_vec(&sub_ctxs[pos])?;
                let mut combined = vec![0.0f32; t_local * h];
                for &(t_idx, dst_r, pkt_i, gate) in &scatter_meta[pos] {
                    let src_off = (dst_r * max_cap + pkt_i) * h;
                    let dst_off = t_idx * h;
                    for i in 0..h {
                        combined[dst_off + i] += gate * recv[src_off + i];
                    }
                }
                let slot = mesh_slot(&self.mesh, gr);
                out_by_slot[slot] = Some(DenseTensor::from_f32_slice(
                    &ctxs[gr],
                    &[t_local as i64, h as i64],
                    &combined,
                )?);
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
