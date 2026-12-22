use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::ComputeContext;
use synop_dist::{
    ColwiseParallelLinear, LatentEpCommStats, LatentMoEAllToAllDispatcher, MoEAllToAllDispatcher,
    RingAttentionCp, RowwiseParallelLinear, TensorParallelMlp, UlyssesAllToAllCp,
};

use crate::NativeTensor;

use super::mesh_dtensor::{NativeDeviceMesh, build_world_ctxs, dist_err};

// ============================================================================
// Tensor Parallelism, Context Parallelism & Expert Parallelism
// ============================================================================

/// Column-parallel linear layer (`synop_dist::ColwiseParallelLinear`).
#[napi]
pub struct NativeColwiseParallelLinear {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: ColwiseParallelLinear,
}

#[napi]
impl NativeColwiseParallelLinear {
    #[napi(factory)]
    pub fn from_full_weight(
        mesh: &NativeDeviceMesh,
        tp_dim_name: String,
        w_full: Float32Array,
        out_features: u32,
        in_features: u32,
        sequence_parallel_input: Option<bool>,
    ) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let inner = ColwiseParallelLinear::from_full_weight(
            Arc::clone(&mesh.inner),
            &tp_dim_name,
            &ctxs,
            w_full.as_ref(),
            out_features as usize,
            in_features as usize,
            sequence_parallel_input.unwrap_or(false),
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    #[napi(getter)]
    pub fn out_features_local(&self) -> u32 {
        self.inner.out_features_local() as u32
    }

    #[napi]
    pub fn forward(&self, inputs: Vec<&NativeTensor>) -> Result<Vec<NativeTensor>> {
        let ins: Vec<_> = inputs
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let outs = self.inner.forward(&self.ctxs, &ins).map_err(dist_err)?;
        Ok(outs.into_iter().map(NativeTensor::from_inner).collect())
    }
}

/// Row-parallel linear layer (`synop_dist::RowwiseParallelLinear`).
#[napi]
pub struct NativeRowwiseParallelLinear {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: RowwiseParallelLinear,
}

#[napi]
impl NativeRowwiseParallelLinear {
    #[napi(factory)]
    pub fn from_full_weight(
        mesh: &NativeDeviceMesh,
        tp_dim_name: String,
        w_full: Float32Array,
        out_features: u32,
        in_features: u32,
        sequence_parallel_output: Option<bool>,
    ) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let inner = RowwiseParallelLinear::from_full_weight(
            Arc::clone(&mesh.inner),
            &tp_dim_name,
            &ctxs,
            w_full.as_ref(),
            out_features as usize,
            in_features as usize,
            sequence_parallel_output.unwrap_or(false),
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    #[napi(getter)]
    pub fn in_features_local(&self) -> u32 {
        self.inner.in_features_local() as u32
    }

    #[napi]
    pub fn forward(&self, sharded_inputs: Vec<&NativeTensor>) -> Result<Vec<NativeTensor>> {
        let ins: Vec<_> = sharded_inputs
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let outs = self.inner.forward(&self.ctxs, &ins).map_err(dist_err)?;
        Ok(outs.into_iter().map(NativeTensor::from_inner).collect())
    }
}

/// Tensor-Parallel / Sequence-Parallel 2-layer MLP (`synop_dist::TensorParallelMlp`).
#[napi]
pub struct NativeTensorParallelMlp {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: TensorParallelMlp,
}

#[napi]
impl NativeTensorParallelMlp {
    #[napi(factory)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_full_weights(
        mesh: &NativeDeviceMesh,
        tp_dim_name: String,
        w1_full: Float32Array,
        w2_full: Float32Array,
        hidden_dim: u32,
        ffn_dim: u32,
        sequence_parallel: Option<bool>,
    ) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let inner = TensorParallelMlp::from_full_weights(
            Arc::clone(&mesh.inner),
            &tp_dim_name,
            &ctxs,
            w1_full.as_ref(),
            w2_full.as_ref(),
            hidden_dim as usize,
            ffn_dim as usize,
            sequence_parallel.unwrap_or(false),
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    #[napi]
    pub fn forward(&self, inputs: Vec<&NativeTensor>) -> Result<Vec<NativeTensor>> {
        let ins: Vec<_> = inputs
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let outs = self.inner.forward(&self.ctxs, &ins).map_err(dist_err)?;
        Ok(outs.into_iter().map(NativeTensor::from_inner).collect())
    }
}

/// Ring-Attention Context Parallelism (`synop_dist::RingAttentionCp`).
#[napi]
pub struct NativeRingAttentionCp {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: RingAttentionCp,
}

#[napi]
impl NativeRingAttentionCp {
    #[napi(constructor)]
    pub fn new(mesh: &NativeDeviceMesh, cp_dim_name: String, causal: Option<bool>) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let inner = RingAttentionCp::new(
            Arc::clone(&mesh.inner),
            &cp_dim_name,
            causal.unwrap_or(true),
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    #[napi]
    pub fn forward(
        &self,
        q_chunks: Vec<&NativeTensor>,
        k_chunks: Vec<&NativeTensor>,
        v_chunks: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        let qs: Vec<_> = q_chunks
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let ks: Vec<_> = k_chunks
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let vs: Vec<_> = v_chunks
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let outs = self
            .inner
            .forward(&self.ctxs, &qs, &ks, &vs)
            .map_err(dist_err)?;
        Ok(outs.into_iter().map(NativeTensor::from_inner).collect())
    }
}

/// DeepSpeed-Ulysses All-to-All Context Parallelism (`synop_dist::UlyssesAllToAllCp`).
#[napi]
pub struct NativeUlyssesAllToAllCp {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: UlyssesAllToAllCp,
}

#[napi]
impl NativeUlyssesAllToAllCp {
    #[napi(constructor)]
    pub fn new(mesh: &NativeDeviceMesh, cp_dim_name: String, causal: Option<bool>) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let inner = UlyssesAllToAllCp::new(
            Arc::clone(&mesh.inner),
            &cp_dim_name,
            causal.unwrap_or(true),
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    #[napi]
    pub fn forward(
        &self,
        q_chunks: Vec<&NativeTensor>,
        k_chunks: Vec<&NativeTensor>,
        v_chunks: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        let qs: Vec<_> = q_chunks
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let ks: Vec<_> = k_chunks
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let vs: Vec<_> = v_chunks
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let outs = self
            .inner
            .forward(&self.ctxs, &qs, &ks, &vs)
            .map_err(dist_err)?;
        Ok(outs.into_iter().map(NativeTensor::from_inner).collect())
    }
}

#[napi(object)]
pub struct MoeRouteEntry {
    pub expert_id: u32,
    pub weight: f64,
}

fn convert_moe_routes(routes: Vec<Vec<Vec<MoeRouteEntry>>>) -> Vec<Vec<Vec<(usize, f32)>>> {
    routes
        .into_iter()
        .map(|rank_routes| {
            rank_routes
                .into_iter()
                .map(|tok_routes| {
                    tok_routes
                        .into_iter()
                        .map(|e| (e.expert_id as usize, e.weight as f32))
                        .collect()
                })
                .collect()
        })
        .collect()
}

/// Expert-Parallel MoE All-to-All Dispatcher (`synop_dist::MoEAllToAllDispatcher`).
#[napi]
pub struct NativeMoEAllToAllDispatcher {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: MoEAllToAllDispatcher,
}

#[napi]
impl NativeMoEAllToAllDispatcher {
    #[napi(factory)]
    pub fn from_all_expert_weights(
        mesh: &NativeDeviceMesh,
        ep_dim_name: String,
        expert_weights: Vec<Float32Array>,
        hidden_dim: u32,
    ) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let weights: Vec<Vec<f32>> = expert_weights
            .iter()
            .map(|a| a.as_ref().to_vec())
            .collect();
        let inner = MoEAllToAllDispatcher::from_all_expert_weights(
            Arc::clone(&mesh.inner),
            &ep_dim_name,
            &weights,
            hidden_dim as usize,
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    #[napi]
    pub fn forward(
        &self,
        tokens_per_rank: Vec<&NativeTensor>,
        topk_routes_per_rank: Vec<Vec<Vec<MoeRouteEntry>>>,
    ) -> Result<Vec<NativeTensor>> {
        let toks: Vec<_> = tokens_per_rank
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let routes = convert_moe_routes(topk_routes_per_rank);
        let outs = self
            .inner
            .forward(&self.ctxs, &toks, &routes)
            .map_err(dist_err)?;
        Ok(outs.into_iter().map(NativeTensor::from_inner).collect())
    }
}

#[napi(object)]
pub struct LatentEpCommStatsInfo {
    pub d_model: u32,
    pub d_latent: u32,
    pub standard_payload_bytes_per_rank: i64,
    pub latent_payload_bytes_per_rank: i64,
    pub compression_ratio: f64,
}

/// Result handle from `NativeLatentMoEAllToAllDispatcher::forward`.
#[napi]
pub struct NativeLatentMoEForwardResult {
    outputs: Vec<synop_compute::DenseTensor>,
    stats: LatentEpCommStats,
}

#[napi]
impl NativeLatentMoEForwardResult {
    #[napi]
    pub fn outputs(&self) -> Vec<NativeTensor> {
        self.outputs
            .iter()
            .cloned()
            .map(NativeTensor::from_inner)
            .collect()
    }

    #[napi(getter)]
    pub fn stats(&self) -> LatentEpCommStatsInfo {
        LatentEpCommStatsInfo {
            d_model: self.stats.d_model as u32,
            d_latent: self.stats.d_latent as u32,
            standard_payload_bytes_per_rank: self.stats.standard_payload_bytes_per_rank as i64,
            latent_payload_bytes_per_rank: self.stats.latent_payload_bytes_per_rank as i64,
            compression_ratio: self.stats.compression_ratio as f64,
        }
    }
}

/// Latent-Space MoE Expert-Parallel Dispatcher (`synop_dist::LatentMoEAllToAllDispatcher`).
#[napi]
pub struct NativeLatentMoEAllToAllDispatcher {
    ctxs: Vec<Arc<ComputeContext>>,
    d_latent: usize,
    inner: LatentMoEAllToAllDispatcher,
}

#[napi]
impl NativeLatentMoEAllToAllDispatcher {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mesh: &NativeDeviceMesh,
        ep_dim_name: String,
        d_model: u32,
        d_latent: u32,
        w_down: Float32Array,
        w_up: Float32Array,
        latent_expert_weights: Vec<Float32Array>,
    ) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let weights: Vec<Vec<f32>> = latent_expert_weights
            .iter()
            .map(|a| a.as_ref().to_vec())
            .collect();
        let inner = LatentMoEAllToAllDispatcher::new(
            Arc::clone(&mesh.inner),
            &ep_dim_name,
            &ctxs,
            d_model as usize,
            d_latent as usize,
            w_down.as_ref(),
            w_up.as_ref(),
            &weights,
        )
        .map_err(dist_err)?;
        Ok(Self {
            ctxs,
            d_latent: d_latent as usize,
            inner,
        })
    }

    #[napi(getter)]
    pub fn d_latent(&self) -> u32 {
        self.d_latent as u32
    }

    #[napi]
    pub fn forward(
        &self,
        tokens_per_rank: Vec<&NativeTensor>,
        topk_routes_per_rank: Vec<Vec<Vec<MoeRouteEntry>>>,
    ) -> Result<NativeLatentMoEForwardResult> {
        let toks: Vec<_> = tokens_per_rank
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let routes = convert_moe_routes(topk_routes_per_rank);
        let (outputs, stats) = self
            .inner
            .forward(&self.ctxs, &toks, &routes)
            .map_err(dist_err)?;
        Ok(NativeLatentMoEForwardResult { outputs, stats })
    }
}
