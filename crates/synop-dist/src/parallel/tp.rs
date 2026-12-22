use std::sync::Arc;

use synop_compute::{
    activation, matmul_ex, ActivationOp, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};

use crate::backend::{clone_device_tensor, ReduceOp};
use crate::mesh::DeviceMesh;

use super::{mesh_slot, select_ctxs};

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
