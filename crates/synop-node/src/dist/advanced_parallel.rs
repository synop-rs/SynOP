//! Node-API v9 bindings for `synop-dist` PD disaggregation, CFG parallelism,
//! 2D Hybrid Ulysses+Ring CP, and RL RolloutLearnerResharder.

use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::ComputeContext;
use synop_dist::{
    CfgParallelExecutor, HybridUlyssesRingCp, PdDisaggregationCoordinator, Placement,
    RolloutLearnerResharder,
};

use crate::NativeTensor;

use super::mesh_dtensor::{
    NativeDTensor, NativeDeviceMesh, NativePlacement, build_world_ctxs, dist_err,
};

#[napi]
pub struct NativeKvTransferPacket {
    pub request_id: BigInt,
    pub src_prefill_rank: u32,
    pub dst_decode_rank: u32,
    pub bytes_transferred: u32,
    k_block: Option<NativeTensor>,
    v_block: Option<NativeTensor>,
}

#[napi]
impl NativeKvTransferPacket {
    #[napi]
    pub fn take_k_block(&mut self) -> Result<NativeTensor> {
        self.k_block
            .take()
            .ok_or_else(|| Error::from_reason("k_block already taken"))
    }
    #[napi]
    pub fn take_v_block(&mut self) -> Result<NativeTensor> {
        self.v_block
            .take()
            .ok_or_else(|| Error::from_reason("v_block already taken"))
    }
}

#[napi]
pub struct NativePdDisaggregationCoordinator {
    inner: PdDisaggregationCoordinator,
    ctxs: Vec<Arc<ComputeContext>>,
}

#[napi]
impl NativePdDisaggregationCoordinator {
    #[napi(constructor)]
    pub fn new(prefill_ranks: Vec<u32>, decode_ranks: Vec<u32>) -> Result<Self> {
        let p: Vec<usize> = prefill_ranks.into_iter().map(|r| r as usize).collect();
        let d: Vec<usize> = decode_ranks.into_iter().map(|r| r as usize).collect();
        let max_rank = p.iter().chain(d.iter()).copied().max().unwrap_or(0) + 1;
        let ctxs = build_world_ctxs(max_rank)?;
        let inner = PdDisaggregationCoordinator::new(p, d).map_err(dist_err)?;
        Ok(Self { inner, ctxs })
    }

    #[napi]
    pub fn transfer_kv_block(
        &self,
        request_id: BigInt,
        src_prefill_rank: u32,
        dst_decode_rank: u32,
        k_src: &NativeTensor,
        v_src: &NativeTensor,
    ) -> Result<NativeKvTransferPacket> {
        let pkt = self
            .inner
            .transfer_kv_block(
                &self.ctxs,
                request_id.get_u64().1,
                src_prefill_rank as usize,
                dst_decode_rank as usize,
                k_src.tensor_ref()?,
                v_src.tensor_ref()?,
            )
            .map_err(dist_err)?;
        Ok(NativeKvTransferPacket {
            request_id: BigInt::from(pkt.request_id),
            src_prefill_rank: pkt.src_prefill_rank as u32,
            dst_decode_rank: pkt.dst_decode_rank as u32,
            bytes_transferred: pkt.bytes_transferred as u32,
            k_block: Some(NativeTensor::from_inner(pkt.k_block)),
            v_block: Some(NativeTensor::from_inner(pkt.v_block)),
        })
    }
}

#[napi]
pub struct NativeCfgParallelExecutor {
    inner: CfgParallelExecutor,
    ctxs: Vec<Arc<ComputeContext>>,
}

#[napi]
impl NativeCfgParallelExecutor {
    #[napi(constructor)]
    pub fn new(mesh: &NativeDeviceMesh, cfg_dim_name: String) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let inner = CfgParallelExecutor::new(Arc::clone(&mesh.inner), &cfg_dim_name).map_err(dist_err)?;
        Ok(Self { inner, ctxs })
    }

    #[napi]
    pub fn combine(
        &self,
        branch_preds: Vec<&NativeTensor>,
        guidance_scale: f64,
    ) -> Result<Vec<NativeTensor>> {
        let preds: Vec<_> = branch_preds
            .iter()
            .map(|t| t.tensor_ref().map(Clone::clone))
            .collect::<Result<Vec<_>>>()?;
        let outs = self
            .inner
            .combine(&self.ctxs, &preds, guidance_scale as f32)
            .map_err(dist_err)?;
        Ok(outs.into_iter().map(NativeTensor::from_inner).collect())
    }
}

#[napi]
pub struct NativeHybridUlyssesRingCp {
    inner: HybridUlyssesRingCp,
    ctxs: Vec<Arc<ComputeContext>>,
}

#[napi]
impl NativeHybridUlyssesRingCp {
    #[napi(constructor)]
    pub fn new(
        mesh: &NativeDeviceMesh,
        cp_ring_dim: String,
        cp_ulysses_dim: String,
        causal: Option<bool>,
    ) -> Result<Self> {
        let ctxs = build_world_ctxs(mesh.inner.world_size())?;
        let inner = HybridUlyssesRingCp::new(
            Arc::clone(&mesh.inner),
            &cp_ring_dim,
            &cp_ulysses_dim,
            causal.unwrap_or(true),
        )
        .map_err(dist_err)?;
        Ok(Self { inner, ctxs })
    }

    #[napi]
    pub fn forward(
        &self,
        q_chunks: Vec<&NativeTensor>,
        k_chunks: Vec<&NativeTensor>,
        v_chunks: Vec<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        let qs: Vec<_> = q_chunks.iter().map(|t| t.tensor_ref().map(Clone::clone)).collect::<Result<Vec<_>>>()?;
        let ks: Vec<_> = k_chunks.iter().map(|t| t.tensor_ref().map(Clone::clone)).collect::<Result<Vec<_>>>()?;
        let vs: Vec<_> = v_chunks.iter().map(|t| t.tensor_ref().map(Clone::clone)).collect::<Result<Vec<_>>>()?;
        let outs = self.inner.forward(&self.ctxs, &qs, &ks, &vs).map_err(dist_err)?;
        Ok(outs.into_iter().map(NativeTensor::from_inner).collect())
    }
}

#[napi]
pub fn dist_reshard_learner_to_rollout(
    learner_param: &NativeDTensor,
    rollout_placements: Vec<&NativePlacement>,
) -> Result<NativeDTensor> {
    let pls: Vec<Placement> = rollout_placements.iter().map(|p| p.inner).collect();
    let resharded =
        RolloutLearnerResharder::reshard_learner_to_rollout(&learner_param.ctxs, &learner_param.inner, &pls)
            .map_err(dist_err)?;
    Ok(NativeDTensor {
        ctxs: learner_param.ctxs.clone(),
        inner: resharded,
    })
}
