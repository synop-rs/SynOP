//! ZeRO-3 / Fully Sharded Data Parallel (`FsdpShardedParam`) over any [`CollectiveBackend`] (NCCL 2.x or InProcess).
//! Each rank permanently owns ONLY `1 / world_size` of the parameter weights and `1 / world_size`
//! of the AdamW optimizer states (`m`, `v`), materializing full weights on-the-fly via `AllGather`
//! and scattering averaged gradients via `ReduceScatter(ReduceOp::Avg)`.

use std::sync::Arc;

use synop_compute::{adamw_step, ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;

use crate::backend::{CollectiveBackend, ReduceOp};

/// A parameter tensor sharded evenly across `world_size` GPUs with sharded AdamW `(m, v)` states.
pub struct FsdpShardedParam {
    full_dims: Vec<i64>,
    shard_numel: usize,
    dtype: ScalarDType,
    /// Per-rank owned weight shard (`[shard_numel]` on GPU `r`).
    shards: Vec<DenseTensor>,
    /// Per-rank owned AdamW first moment shard (`[shard_numel]` on GPU `r`).
    m_shards: Vec<DenseTensor>,
    /// Per-rank owned AdamW second moment shard (`[shard_numel]` on GPU `r`).
    v_shards: Vec<DenseTensor>,
}

impl FsdpShardedParam {
    /// Shards an initial flat FP32 parameter vector (`full_dims`) evenly across `ctxs` (`world_size` GPUs).
    pub fn from_f32_slice(
        ctxs: &[Arc<ComputeContext>],
        full_dims: &[i64],
        init_data: &[f32],
    ) -> ComputeResult<Self> {
        let w = ctxs.len();
        if w == 0 || init_data.len() % w != 0 {
            return Err(ComputeError::InvalidArgument(
                "FsdpShardedParam requires numel divisible by world_size",
            ));
        }
        let shard_numel = init_data.len() / w;
        let mut shards = Vec::with_capacity(w);
        let mut m_shards = Vec::with_capacity(w);
        let mut v_shards = Vec::with_capacity(w);
        for r in 0..w {
            let slice = &init_data[r * shard_numel..(r + 1) * shard_numel];
            shards.push(DenseTensor::from_f32_slice(&ctxs[r], &[shard_numel as i64], slice)?);
            m_shards.push(DenseTensor::zeros_f32(&ctxs[r], &[shard_numel as i64])?);
            v_shards.push(DenseTensor::zeros_f32(&ctxs[r], &[shard_numel as i64])?);
        }
        Ok(Self {
            full_dims: full_dims.to_vec(),
            shard_numel,
            dtype: ScalarDType::F32,
            shards,
            m_shards,
            v_shards,
        })
    }

    pub fn shard_numel(&self) -> usize {
        self.shard_numel
    }

    pub fn full_numel(&self) -> usize {
        self.shard_numel * self.shards.len()
    }

    /// Permanent per-rank state bytes (`param_shard + m_shard + v_shard` = `3 * shard_numel * 4`),
    /// proving exact `1 / world_size` VRAM reduction vs unsharded DDP!
    pub fn per_rank_permanent_bytes(&self) -> usize {
        self.shards[0].byte_len() + self.m_shards[0].byte_len() + self.v_shards[0].byte_len()
    }

    /// Materializes temporary full-shape `[full_dims]` parameter tensors on every rank via `AllGather`.
    pub fn all_gather_full(
        &self,
        ctxs: &[Arc<ComputeContext>],
        backend: &dyn CollectiveBackend,
    ) -> ComputeResult<Vec<DenseTensor>> {
        let w = self.shards.len();
        let total = self.full_numel();
        let mut flat_full = Vec::with_capacity(w);
        for ctx in ctxs.iter().take(w) {
            flat_full.push(DenseTensor::allocate(ctx, &[total as i64], self.dtype)?);
        }
        backend.all_gather(ctxs, &self.shards, &mut flat_full)?;
        let mut shaped = Vec::with_capacity(w);
        for t in flat_full {
            shaped.push(t.reshape(&self.full_dims)?);
        }
        Ok(shaped)
    }

    /// Reduces full gradients across all ranks and scatters each rank's averaged shard via `ReduceScatter(Avg)`,
    /// then runs AdamW exclusively on each rank's `1 / world_size` local shard!
    #[allow(clippy::too_many_arguments)]
    pub fn reduce_scatter_and_step_adamw(
        &mut self,
        ctxs: &[Arc<ComputeContext>],
        backend: &dyn CollectiveBackend,
        full_grads: &[DenseTensor],
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: u32,
    ) -> ComputeResult<()> {
        let w = self.shards.len();
        let mut grad_shards = Vec::with_capacity(w);
        for ctx in ctxs.iter().take(w) {
            grad_shards.push(DenseTensor::allocate(ctx, &[self.shard_numel as i64], self.dtype)?);
        }
        backend.reduce_scatter(ctxs, full_grads, &mut grad_shards, ReduceOp::Avg)?;
        for r in 0..w {
            adamw_step(
                &ctxs[r],
                &mut self.shards[r],
                &grad_shards[r],
                &mut self.m_shards[r],
                &mut self.v_shards[r],
                lr,
                beta1,
                beta2,
                eps,
                weight_decay,
                step,
            )?;
        }
        Ok(())
    }
}
