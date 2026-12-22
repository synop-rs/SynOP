//! Submodule `dist::parallel` (split verbatim from `dist.rs`).

use std::sync::Arc;

use pyo3::prelude::*;

use synop_compute::ComputeContext;
use synop_dist::{
    CollectiveBackend,
    ColwiseParallelLinear,
    DTensor,
    DTensorSpec,
    DdpGroup,
    InProcessCollectiveBackend,
    LatentMoEAllToAllDispatcher,
    MagiSparseCpEngine,
    MoEAllToAllDispatcher,
    Placement,
    RingAttentionCp,
    RowwiseParallelLinear,
    TensorParallelMlp,
    UlyssesAllToAllCp,
    distribute_tensor as rust_distribute_tensor,
};

use crate::python::{PyTensor, cpu_ctx};

use super::{PyDeviceMesh, PyPlacement, dist_err};

#[pyclass(name = "ColwiseParallelLinear")]
pub struct PyColwiseParallelLinear {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: ColwiseParallelLinear,
}

#[pymethods]
impl PyColwiseParallelLinear {
    #[staticmethod]
    #[pyo3(signature = (mesh, tp_dim_name, w_full, out_features, in_features, sequence_parallel_input=false))]
    fn from_full_weight(
        mesh: &PyDeviceMesh,
        tp_dim_name: &str,
        w_full: Vec<f32>,
        out_features: usize,
        in_features: usize,
        sequence_parallel_input: bool,
    ) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> =
            (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner = ColwiseParallelLinear::from_full_weight(
            Arc::clone(&mesh.inner),
            tp_dim_name,
            &ctxs,
            &w_full,
            out_features,
            in_features,
            sequence_parallel_input,
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    fn forward(&self, inputs: Vec<PyRef<'_, PyTensor>>) -> PyResult<Vec<PyTensor>> {
        let ins: Vec<_> = inputs.iter().map(|t| t.inner.clone()).collect();
        let outs = self.inner.forward(&self.ctxs, &ins).map_err(dist_err)?;
        Ok(outs.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

#[pyclass(name = "RowwiseParallelLinear")]
pub struct PyRowwiseParallelLinear {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: RowwiseParallelLinear,
}

#[pymethods]
impl PyRowwiseParallelLinear {
    #[staticmethod]
    #[pyo3(signature = (mesh, tp_dim_name, w_full, out_features, in_features, sequence_parallel_output=false))]
    fn from_full_weight(
        mesh: &PyDeviceMesh,
        tp_dim_name: &str,
        w_full: Vec<f32>,
        out_features: usize,
        in_features: usize,
        sequence_parallel_output: bool,
    ) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> =
            (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner = RowwiseParallelLinear::from_full_weight(
            Arc::clone(&mesh.inner),
            tp_dim_name,
            &ctxs,
            &w_full,
            out_features,
            in_features,
            sequence_parallel_output,
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    fn forward(&self, sharded_inputs: Vec<PyRef<'_, PyTensor>>) -> PyResult<Vec<PyTensor>> {
        let ins: Vec<_> = sharded_inputs.iter().map(|t| t.inner.clone()).collect();
        let outs = self.inner.forward(&self.ctxs, &ins).map_err(dist_err)?;
        Ok(outs.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

#[pyclass(name = "TensorParallelMlp")]
pub struct PyTensorParallelMlp {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: TensorParallelMlp,
}

#[pymethods]
impl PyTensorParallelMlp {
    #[staticmethod]
    #[pyo3(signature = (mesh, tp_dim_name, w1_full, w2_full, hidden_dim, ffn_dim, sequence_parallel=false))]
    #[allow(clippy::too_many_arguments)]
    fn from_full_weights(
        mesh: &PyDeviceMesh,
        tp_dim_name: &str,
        w1_full: Vec<f32>,
        w2_full: Vec<f32>,
        hidden_dim: usize,
        ffn_dim: usize,
        sequence_parallel: bool,
    ) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> =
            (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner = TensorParallelMlp::from_full_weights(
            Arc::clone(&mesh.inner),
            tp_dim_name,
            &ctxs,
            &w1_full,
            &w2_full,
            hidden_dim,
            ffn_dim,
            sequence_parallel,
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    fn forward(&self, inputs: Vec<PyRef<'_, PyTensor>>) -> PyResult<Vec<PyTensor>> {
        let ins: Vec<_> = inputs.iter().map(|t| t.inner.clone()).collect();
        let outs = self.inner.forward(&self.ctxs, &ins).map_err(dist_err)?;
        Ok(outs.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

#[pyclass(name = "DdpGroup")]
pub struct PyDdpGroup {
    inner: DdpGroup,
}

#[pymethods]
impl PyDdpGroup {
    #[new]
    fn new(world_size: usize) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> = (0..world_size).map(|_| Arc::clone(&base)).collect();
        let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(world_size);
        let inner = DdpGroup::new(ctxs, backend).map_err(dist_err)?;
        Ok(Self { inner })
    }

    fn sync_gradients(&self, per_rank_grads: Vec<PyRef<'_, PyTensor>>) -> PyResult<Vec<PyTensor>> {
        let mut buckets: Vec<Vec<_>> = per_rank_grads
            .iter()
            .map(|t| vec![t.inner.clone()])
            .collect();
        self.inner.sync_gradients(&mut buckets).map_err(dist_err)?;
        Ok(buckets
            .into_iter()
            .map(|mut v| PyTensor { inner: v.remove(0) })
            .collect())
    }
}

#[pyclass(name = "DTensor")]
pub struct PyDTensor {
    pub(super) inner: DTensor,
}

#[pymethods]
impl PyDTensor {
    #[getter]
    fn global_shape(&self) -> Vec<i64> {
        let _spec: &DTensorSpec = self.inner.spec();
        self.inner.global_shape().to_vec()
    }

    #[getter]
    fn local_bytes_per_rank(&self) -> usize {
        self.inner.local_bytes_per_rank()
    }

    fn local_shards(&self) -> Vec<PyTensor> {
        self.inner
            .local_shards()
            .iter()
            .cloned()
            .map(|inner| PyTensor { inner })
            .collect()
    }
}

#[pyfunction]
pub(super) fn distribute_tensor(
    mesh: &PyDeviceMesh,
    global_tensor: &PyTensor,
    placements: Vec<PyRef<'_, PyPlacement>>,
) -> PyResult<PyDTensor> {
    let base = cpu_ctx()?;
    let ctxs: Vec<Arc<ComputeContext>> =
        (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
    let ps: Vec<Placement> = placements.iter().map(|p| p.inner).collect();
    let dt = rust_distribute_tensor(Arc::clone(&mesh.inner), &ctxs, &global_tensor.inner, &ps)
        .map_err(dist_err)?;
    Ok(PyDTensor { inner: dt })
}

#[pyclass(name = "RingAttentionCp")]
pub struct PyRingAttentionCp {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: RingAttentionCp,
}

#[pymethods]
impl PyRingAttentionCp {
    #[new]
    #[pyo3(signature = (mesh, cp_dim_name, causal=true))]
    fn new(mesh: &PyDeviceMesh, cp_dim_name: &str, causal: bool) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> =
            (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner = RingAttentionCp::new(Arc::clone(&mesh.inner), cp_dim_name, causal)
            .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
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

#[pyclass(name = "UlyssesAllToAllCp")]
pub struct PyUlyssesAllToAllCp {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: UlyssesAllToAllCp,
}

#[pymethods]
impl PyUlyssesAllToAllCp {
    #[new]
    #[pyo3(signature = (mesh, cp_dim_name, causal=true))]
    fn new(mesh: &PyDeviceMesh, cp_dim_name: &str, causal: bool) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> =
            (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner = UlyssesAllToAllCp::new(Arc::clone(&mesh.inner), cp_dim_name, causal)
            .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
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

#[pyclass(name = "MagiSparseCpEngine")]
pub struct PyMagiSparseCpEngine {
    inner: MagiSparseCpEngine,
}

#[pymethods]
impl PyMagiSparseCpEngine {
    #[new]
    fn new(
        mesh: &PyDeviceMesh,
        cp_axis: usize,
        d_r: usize,
        block_tokens: usize,
        top_k_blocks: usize,
    ) -> PyResult<Self> {
        let inner = MagiSparseCpEngine::new(
            Arc::clone(&mesh.inner),
            cp_axis,
            d_r,
            block_tokens,
            top_k_blocks,
        )
        .map_err(dist_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn block_tokens(&self) -> usize { self.inner.block_tokens }
    #[getter]
    fn top_k_blocks(&self) -> usize { self.inner.top_k_blocks }
}

#[pyclass(name = "MoEAllToAllDispatcher")]
pub struct PyMoEAllToAllDispatcher {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: MoEAllToAllDispatcher,
}

#[pymethods]
impl PyMoEAllToAllDispatcher {
    #[staticmethod]
    fn from_all_expert_weights(
        mesh: &PyDeviceMesh,
        ep_dim_name: &str,
        expert_weights: Vec<Vec<f32>>,
        hidden_dim: usize,
    ) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> =
            (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner = MoEAllToAllDispatcher::from_all_expert_weights(
            Arc::clone(&mesh.inner),
            ep_dim_name,
            &expert_weights,
            hidden_dim,
        )
        .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    fn forward(
        &self,
        tokens_per_rank: Vec<PyRef<'_, PyTensor>>,
        topk_routes_per_rank: Vec<Vec<Vec<(usize, f32)>>>,
    ) -> PyResult<Vec<PyTensor>> {
        let toks: Vec<_> = tokens_per_rank.iter().map(|t| t.inner.clone()).collect();
        let outs = self
            .inner
            .forward(&self.ctxs, &toks, &topk_routes_per_rank)
            .map_err(dist_err)?;
        Ok(outs.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

#[pyclass(name = "LatentMoEAllToAllDispatcher")]
pub struct PyLatentMoEAllToAllDispatcher {
    d_latent: usize,
    inner: LatentMoEAllToAllDispatcher,
}

#[pymethods]
impl PyLatentMoEAllToAllDispatcher {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        mesh: &PyDeviceMesh,
        ep_dim_name: &str,
        d_model: usize,
        d_latent: usize,
        w_down: Vec<f32>,
        w_up: Vec<f32>,
        latent_expert_weights: Vec<Vec<f32>>,
    ) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> =
            (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner = LatentMoEAllToAllDispatcher::new(
            Arc::clone(&mesh.inner),
            ep_dim_name,
            &ctxs,
            d_model,
            d_latent,
            &w_down,
            &w_up,
            &latent_expert_weights,
        )
        .map_err(dist_err)?;
        Ok(Self { d_latent, inner })
    }

    #[getter]
    fn d_latent(&self) -> usize {
        let _ = &self.inner;
        self.d_latent
    }
}
