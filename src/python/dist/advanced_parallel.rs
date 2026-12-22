//! PyO3 bindings for `synop-dist` PD disaggregation, CFG parallelism,
//! 2D Hybrid Ulysses+Ring CP, and RL RolloutLearnerResharder.

use std::sync::Arc;

use pyo3::prelude::*;

use synop_compute::ComputeContext;
use synop_dist::{
    CfgParallelExecutor, HybridUlyssesRingCp, PdDisaggregationCoordinator, Placement,
    RolloutLearnerResharder,
};

use crate::python::{PyTensor, cpu_ctx};

use super::{PyDTensor, PyDeviceMesh, PyPlacement, dist_err};

#[pyclass(name = "PdDisaggregationCoordinator")]
pub struct PyPdDisaggregationCoordinator {
    inner: PdDisaggregationCoordinator,
    ctxs: Vec<Arc<ComputeContext>>,
}

#[pymethods]
impl PyPdDisaggregationCoordinator {
    #[new]
    fn new(prefill_ranks: Vec<usize>, decode_ranks: Vec<usize>) -> PyResult<Self> {
        let max_rank = prefill_ranks
            .iter()
            .chain(decode_ranks.iter())
            .copied()
            .max()
            .unwrap_or(0)
            + 1;
        let base = cpu_ctx()?;
        let ctxs = (0..max_rank).map(|_| Arc::clone(&base)).collect();
        let inner =
            PdDisaggregationCoordinator::new(prefill_ranks, decode_ranks).map_err(dist_err)?;
        Ok(Self { inner, ctxs })
    }

    #[getter]
    fn prefill_ranks(&self) -> Vec<usize> {
        self.inner.prefill_ranks().to_vec()
    }

    #[getter]
    fn decode_ranks(&self) -> Vec<usize> {
        self.inner.decode_ranks().to_vec()
    }

    fn transfer_kv_block(
        &self,
        request_id: u64,
        src_prefill_rank: usize,
        dst_decode_rank: usize,
        k_src: &PyTensor,
        v_src: &PyTensor,
    ) -> PyResult<(PyTensor, PyTensor, usize)> {
        let pkt = self
            .inner
            .transfer_kv_block(
                &self.ctxs,
                request_id,
                src_prefill_rank,
                dst_decode_rank,
                &k_src.inner,
                &v_src.inner,
            )
            .map_err(dist_err)?;
        Ok((
            PyTensor { inner: pkt.k_block },
            PyTensor { inner: pkt.v_block },
            pkt.bytes_transferred,
        ))
    }
}

#[pyclass(name = "CfgParallelExecutor")]
pub struct PyCfgParallelExecutor {
    inner: CfgParallelExecutor,
    ctxs: Vec<Arc<ComputeContext>>,
}

#[pymethods]
impl PyCfgParallelExecutor {
    #[new]
    fn new(mesh: &PyDeviceMesh, cfg_dim_name: &str) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs = (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner = CfgParallelExecutor::new(Arc::clone(&mesh.inner), cfg_dim_name).map_err(dist_err)?;
        Ok(Self { inner, ctxs })
    }

    fn combine(&self, branch_preds: Vec<PyRef<'_, PyTensor>>, guidance_scale: f32) -> PyResult<Vec<PyTensor>> {
        let preds: Vec<_> = branch_preds.iter().map(|t| t.inner.clone()).collect();
        let outs = self.inner.combine(&self.ctxs, &preds, guidance_scale).map_err(dist_err)?;
        Ok(outs.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

#[pyclass(name = "HybridUlyssesRingCp")]
pub struct PyHybridUlyssesRingCp {
    inner: HybridUlyssesRingCp,
    ctxs: Vec<Arc<ComputeContext>>,
}

#[pymethods]
impl PyHybridUlyssesRingCp {
    #[new]
    #[pyo3(signature = (mesh, cp_ring_dim, cp_ulysses_dim, causal=true))]
    fn new(
        mesh: &PyDeviceMesh,
        cp_ring_dim: &str,
        cp_ulysses_dim: &str,
        causal: bool,
    ) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs = (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner =
            HybridUlyssesRingCp::new(Arc::clone(&mesh.inner), cp_ring_dim, cp_ulysses_dim, causal)
                .map_err(dist_err)?;
        Ok(Self { inner, ctxs })
    }

    fn forward(
        &self,
        q_chunks: Vec<PyRef<'_, PyTensor>>,
        k_chunks: Vec<PyRef<'_, PyTensor>>,
        v_chunks: Vec<PyRef<'_, PyTensor>>,
    ) -> PyResult<Vec<PyTensor>> {
        let qs: Vec<_> = q_chunks.iter().map(|t| t.inner.clone()).collect();
        let ks: Vec<_> = k_chunks.iter().map(|t| t.inner.clone()).collect();
        let vs: Vec<_> = v_chunks.iter().map(|t| t.inner.clone()).collect();
        let outs = self.inner.forward(&self.ctxs, &qs, &ks, &vs).map_err(dist_err)?;
        Ok(outs.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

#[pyfunction]
pub(super) fn reshard_learner_to_rollout(
    learner_param: &PyDTensor,
    rollout_placements: Vec<PyRef<'_, PyPlacement>>,
) -> PyResult<PyDTensor> {
    let base = cpu_ctx()?;
    let world = learner_param.inner.mesh().world_size();
    let ctxs: Vec<Arc<ComputeContext>> = (0..world).map(|_| Arc::clone(&base)).collect();
    let pls: Vec<Placement> = rollout_placements.iter().map(|p| p.inner).collect();
    let resharded =
        RolloutLearnerResharder::reshard_learner_to_rollout(&ctxs, &learner_param.inner, &pls)
            .map_err(dist_err)?;
    Ok(PyDTensor { inner: resharded })
}
