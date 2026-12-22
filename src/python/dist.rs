//! PyO3 bindings for SynOP Layer 1.5 Distributed Collectives & N-D DeviceMesh (`synop-dist` -> `synop._core.dist`).
//!
//! Exposes:
//! - `Placement` (`Shard(dim)`, `Replicate`, `Partial(reduce_op)`)
//! - `DeviceMesh` (N-D `init_device_mesh` backed by `InProcessCollectiveBackend` on CPU, `submesh`, `flatten`, coordinates, axis groups)
//! - `PipelineSchedule1F1B` (1F1B microbatch schedule generator + peak in-flight activations)
//! - `nccl_available()` (safe dynamic `libnccl.so.2` probe)

use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::ComputeContext;
use synop_dist::{
    distribute_tensor as rust_distribute_tensor, fully_shard as rust_fully_shard,
    CollectiveBackend, ColwiseParallelLinear, CommStreamPool, CommWorkHandle, CpuOffloadPolicy,
    DTensor, DTensorSpec, DdpGroup, DeviceMesh, FragmentCausalBound, Fsdp2StepTelemetry,
    Fsdp2UnitState, FsdpShardedParam, FullyShardConfig, FullyShardedModel,
    HierarchicalExchangeMode, HierarchicalExchangeStats, HierarchicalKvExchange,
    InProcessCollectiveBackend, KvClipStats, LatentEpCommStats, LatentMoEAllToAllDispatcher,
    MagiSparseBalancePolicy, MagiSparseCpEngine, MagiSparseDispatchPlan, MagiSparseDispatcher,
    MaskAwareKvClipper, MeshAxisGroup, MixedPrecisionPolicy, MlpBlockUnit, MoEAllToAllDispatcher,
    NcclApiVTable, NcclCollectiveBackend, NcclDataType, NcclRedOp, NcclUniqueId, PipelineAction,
    PipelineSchedule1F1B, Placement, ReduceOp, ReshardAfterForwardPolicy, RingAttentionCp,
    RowwiseParallelLinear, SeqChunkSlice, ShardableUnit, TensorParallelMlp, UlyssesAllToAllCp,
    UnitParamSpec, UnitSavedCtx, NCCL_SPLIT_NOCOLOR,
};

use crate::python::{cpu_ctx, PyTensor};

fn dist_err<E: std::fmt::Debug>(e: E) -> PyErr {
    PyRuntimeError::new_err(format!("synop-dist error: {e:?}"))
}

fn parse_reduce_op(name: &str) -> PyResult<ReduceOp> {
    match name.to_ascii_lowercase().as_str() {
        "sum" => Ok(ReduceOp::Sum),
        "avg" | "mean" => Ok(ReduceOp::Avg),
        "max" => Ok(ReduceOp::Max),
        "min" => Ok(ReduceOp::Min),
        "prod" => Ok(ReduceOp::Prod),
        other => Err(PyValueError::new_err(format!(
            "unknown reduce_op '{other}' (expected sum/avg/max/min/prod)"
        ))),
    }
}

/// DTensor per-axis placement specification (`synop_dist::Placement`).
#[pyclass(name = "Placement", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyPlacement {
    pub(crate) inner: Placement,
}

#[pymethods]
impl PyPlacement {
    #[staticmethod]
    fn shard(dim: usize) -> Self {
        Self {
            inner: Placement::Shard(dim),
        }
    }

    #[staticmethod]
    fn replicate() -> Self {
        Self {
            inner: Placement::Replicate,
        }
    }

    #[staticmethod]
    #[pyo3(signature = (reduce_op="sum"))]
    fn partial(reduce_op: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Placement::Partial(parse_reduce_op(reduce_op)?),
        })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            Placement::Shard(_) => "shard",
            Placement::Replicate => "replicate",
            Placement::Partial(_) => "partial",
        }
    }

    #[getter]
    fn shard_dim(&self) -> Option<usize> {
        match self.inner {
            Placement::Shard(d) => Some(d),
            _ => None,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!("Placement({:?})", self.inner)
    }
}

/// N-dimensional logical device topology (`synop_dist::DeviceMesh`).
#[pyclass(name = "DeviceMesh")]
#[derive(Clone)]
pub struct PyDeviceMesh {
    inner: Arc<DeviceMesh>,
}

#[pymethods]
impl PyDeviceMesh {
    /// Initializes an N-D in-process CPU `DeviceMesh` (`prod(mesh_shape)` ranks).
    #[staticmethod]
    fn in_process(mesh_shape: Vec<usize>, dim_names: Vec<String>) -> PyResult<Self> {
        let world_size: usize = mesh_shape.iter().try_fold(1usize, |acc, &d| {
            if d == 0 {
                None
            } else {
                acc.checked_mul(d)
            }
        }).ok_or_else(|| PyValueError::new_err("invalid mesh_shape"))?;
        let mut ctxs = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            ctxs.push(ComputeContext::cpu(1).map_err(dist_err)?);
        }
        let backend = InProcessCollectiveBackend::new(world_size);
        let name_refs: Vec<&str> = dim_names.iter().map(String::as_str).collect();
        let mesh = DeviceMesh::init(&ctxs, &mesh_shape, &name_refs, backend).map_err(dist_err)?;
        Ok(Self { inner: mesh })
    }

    #[getter]
    fn mesh_shape(&self) -> Vec<usize> {
        self.inner.mesh_shape().to_vec()
    }

    #[getter]
    fn dim_names(&self) -> Vec<String> {
        self.inner.mesh_dim_names().to_vec()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.ndim()
    }

    #[getter]
    fn world_size(&self) -> usize {
        self.inner.world_size()
    }

    fn dim_size(&self, dim_name: &str) -> PyResult<usize> {
        self.inner.dim_size(dim_name).map_err(dist_err)
    }

    fn coord_of(&self, global_rank: usize) -> PyResult<Vec<usize>> {
        self.inner.coord_of(global_rank).map_err(dist_err)
    }

    fn global_rank_at(&self, coords: Vec<usize>) -> PyResult<usize> {
        self.inner.global_rank_at(&coords).map_err(dist_err)
    }

    fn axis_group_ranks(&self, dim_name: &str) -> PyResult<Vec<Vec<usize>>> {
        let groups = self.inner.axis_groups_named(dim_name).map_err(dist_err)?;
        Ok(groups.iter().map(|g| g.global_ranks.clone()).collect())
    }

    fn flatten(&self, dim_names: Vec<String>, merged_name: &str) -> PyResult<Self> {
        let refs: Vec<&str> = dim_names.iter().map(String::as_str).collect();
        let flat = self.inner.flatten(&refs, merged_name).map_err(dist_err)?;
        Ok(Self { inner: flat })
    }

    fn __repr__(&self) -> String {
        format!(
            "DeviceMesh(shape={:?}, dims={:?}, world_size={})",
            self.inner.mesh_shape(),
            self.inner.mesh_dim_names(),
            self.inner.world_size()
        )
    }
}

/// 1F1B Pipeline Parallelism schedule generator (`synop_dist::PipelineSchedule1F1B`).
#[pyclass(name = "PipelineSchedule1F1B", frozen)]
pub struct PyPipelineSchedule1F1B {
    inner: PipelineSchedule1F1B,
}

#[pymethods]
impl PyPipelineSchedule1F1B {
    #[new]
    fn new(num_stages: usize, num_microbatches: usize) -> PyResult<Self> {
        let inner = PipelineSchedule1F1B::new(num_stages, num_microbatches).map_err(dist_err)?;
        Ok(Self { inner })
    }

    /// Returns `(actions, peak_in_flight)` where each action is `("forward" | "backward", microbatch_id)`.
    fn stage_schedule(&self, stage_idx: usize) -> PyResult<(Vec<(&'static str, usize)>, usize)> {
        let (actions, peak) = self.inner.stage_schedule(stage_idx).map_err(dist_err)?;
        let py_actions = actions
            .into_iter()
            .map(|a| match a {
                PipelineAction::Forward { microbatch } => ("forward", microbatch),
                PipelineAction::Backward { microbatch } => ("backward", microbatch),
            })
            .collect();
        Ok((py_actions, peak))
    }
}

#[pyclass(name = "MagiSparseDispatchPlan", frozen)]
#[derive(Clone)]
pub struct PyMagiSparseDispatchPlan {
    inner: MagiSparseDispatchPlan,
}

#[pymethods]
impl PyMagiSparseDispatchPlan {
    #[getter]
    fn cp_size(&self) -> usize {
        self.inner.cp_size
    }
    #[getter]
    fn total_tokens(&self) -> usize {
        self.inner.total_tokens
    }
    #[getter]
    fn padding_tokens(&self) -> usize {
        self.inner.padding_tokens
    }
    #[getter]
    fn rank_tokens(&self) -> Vec<usize> {
        self.inner.rank_tokens.clone()
    }
    #[getter]
    fn rank_flops(&self) -> Vec<u64> {
        self.inner.rank_flops.clone()
    }
    fn flop_imbalance_ratio(&self) -> f64 {
        self.inner.flop_imbalance_ratio()
    }
    fn fragment_indices<'py>(
        &self,
        py: Python<'py>,
        q_rank: usize,
        k_rank: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::new();
        for f in self.inner.fragment_indices(q_rank, k_rank) {
            let f: FragmentCausalBound = f;
            let d = PyDict::new(py);
            d.set_item("doc_id", f.doc_id)?;
            d.set_item("q_local_start", f.q_local_start)?;
            d.set_item("q_len", f.q_len)?;
            d.set_item("k_local_start", f.k_local_start)?;
            d.set_item("k_len", f.k_len)?;
            d.set_item("causal_offset", f.causal_offset)?;
            d.set_item("max_needed_k_exclusive", f.max_needed_k_exclusive())?;
            out.push(d);
        }
        Ok(out)
    }

    fn rank_slices<'py>(&self, py: Python<'py>, rank: usize) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let slices: &[SeqChunkSlice] = self
            .inner
            .rank_chunks
            .get(rank)
            .ok_or_else(|| PyValueError::new_err(format!("rank {rank} out of bounds")))?;
        let mut out = Vec::with_capacity(slices.len());
        for s in slices {
            let d = PyDict::new(py);
            d.set_item("doc_id", s.doc_id)?;
            d.set_item("doc_offset", s.doc_offset)?;
            d.set_item("len", s.len)?;
            d.set_item("global_start", s.global_start)?;
            d.set_item("flop_weight", s.flop_weight)?;
            out.push(d);
        }
        Ok(out)
    }

    fn analyze_kv_clip<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st: KvClipStats = MaskAwareKvClipper::analyze_plan(&self.inner);
        let d = PyDict::new(py);
        d.set_item("full_kv_tokens_pair_sum", st.full_kv_tokens_pair_sum)?;
        d.set_item("clipped_kv_tokens_pair_sum", st.clipped_kv_tokens_pair_sum)?;
        d.set_item("saved_ratio", st.saved_ratio)?;
        Ok(d)
    }

    fn needed_k_token_count(&self, q_rank: usize, k_rank: usize) -> usize {
        MaskAwareKvClipper::needed_k_token_count(&self.inner, q_rank, k_rank)
    }
}

#[pyclass(name = "FullyShardConfig", frozen)]
#[derive(Clone, Copy)]
pub struct PyFullyShardConfig {
    inner: FullyShardConfig,
}

#[pymethods]
impl PyFullyShardConfig {
    #[new]
    #[pyo3(signature = (reshard_after_forward=true, cpu_offload=false, coalesce_all_gather=true, coalesce_reduce_scatter=true, prefetch_depth=1))]
    fn new(
        reshard_after_forward: bool,
        cpu_offload: bool,
        coalesce_all_gather: bool,
        coalesce_reduce_scatter: bool,
        prefetch_depth: usize,
    ) -> Self {
        Self {
            inner: FullyShardConfig {
                mp_policy: MixedPrecisionPolicy::default(),
                reshard_after_forward: if reshard_after_forward {
                    ReshardAfterForwardPolicy::Always
                } else {
                    ReshardAfterForwardPolicy::Never
                },
                offload_policy: if cpu_offload {
                    CpuOffloadPolicy::CpuPinned { pin_memory: true }
                } else {
                    CpuOffloadPolicy::Disabled
                },
                coalesce_all_gather,
                coalesce_reduce_scatter,
                prefetch_depth,
            },
        }
    }

    #[getter]
    fn prefetch_depth(&self) -> usize { self.inner.prefetch_depth }
    #[getter]
    fn coalesce_all_gather(&self) -> bool { self.inner.coalesce_all_gather }
    #[getter]
    fn coalesce_reduce_scatter(&self) -> bool { self.inner.coalesce_reduce_scatter }
}

#[pyfunction]
#[pyo3(signature = (doc_lengths, chunk_size, cp_size, policy="min_heap", ranks_per_node=1))]
fn plan_magisparse_cp(
    doc_lengths: Vec<usize>,
    chunk_size: usize,
    cp_size: usize,
    policy: &str,
    ranks_per_node: usize,
) -> PyResult<PyMagiSparseDispatchPlan> {
    let pol = match policy.to_ascii_lowercase().as_str() {
        "min_heap" => MagiSparseBalancePolicy::MinHeap,
        "topology_aware" => MagiSparseBalancePolicy::TopologyAware { ranks_per_node },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown MagiSparseBalancePolicy '{other}' (expected 'min_heap' or 'topology_aware')"
            )))
        }
    };
    let plan = MagiSparseDispatcher::plan(&doc_lengths, chunk_size, cp_size, pol)
        .map_err(dist_err)?;
    Ok(PyMagiSparseDispatchPlan { inner: plan })
}

#[pyfunction]
fn nccl_available() -> bool {
    NcclApiVTable::probe_and_load().is_ok()
}

#[pyfunction]
#[pyo3(signature = (plan, mode="flat", ranks_per_node=2))]
fn analyze_hierarchical_kv_exchange<'py>(
    py: Python<'py>,
    plan: &PyMagiSparseDispatchPlan,
    mode: &str,
    ranks_per_node: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let hm = match mode.to_ascii_lowercase().as_str() {
        "flat" | "flat_all_to_all" => HierarchicalExchangeMode::FlatAllToAll,
        "two_stage" | "node_coalesced" => {
            HierarchicalExchangeMode::TwoStageNodeCoalesced { ranks_per_node }
        }
        "three_stage" | "nic_striped" => {
            HierarchicalExchangeMode::ThreeStageNicStriped { ranks_per_node }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown HierarchicalExchangeMode '{other}' (expected flat/two_stage/three_stage)"
            )))
        }
    };
    let stats: HierarchicalExchangeStats =
        HierarchicalKvExchange::analyze_exchange(&plan.inner, hm);
    let d = PyDict::new(py);
    d.set_item("flat_inter_node_tokens", stats.flat_inter_node_tokens)?;
    d.set_item("actual_inter_node_tokens", stats.actual_inter_node_tokens)?;
    d.set_item("peak_nic_tokens", stats.peak_nic_tokens)?;
    d.set_item("inter_node_reduction_factor", stats.inter_node_reduction_factor)?;
    d.set_item("inter_node_reduction_ratio", stats.inter_node_reduction_factor)?;
    Ok(d)
}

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
    inner: DTensor,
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
fn distribute_tensor(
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

#[pyclass(name = "FullyShardedModel")]
pub struct PyFullyShardedModel {
    ctxs: Vec<Arc<ComputeContext>>,
    inner: FullyShardedModel,
}

#[pymethods]
impl PyFullyShardedModel {
    #[new]
    fn new(mesh: &PyDeviceMesh, root_cfg: &PyFullyShardConfig) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> =
            (0..mesh.inner.world_size()).map(|_| Arc::clone(&base)).collect();
        let inner = FullyShardedModel::new(Arc::clone(&mesh.inner), root_cfg.inner)
            .map_err(dist_err)?;
        Ok(Self { ctxs, inner })
    }

    fn shard_mlp_unit(
        &mut self,
        name: String,
        hidden_dim: usize,
        ffn_dim: usize,
        w1_init: Vec<f32>,
        w2_init: Vec<f32>,
        cfg: &PyFullyShardConfig,
    ) -> PyResult<()> {
        let unit = MlpBlockUnit::new(name, hidden_dim, ffn_dim, w1_init, w2_init)
            .map_err(dist_err)?;
        rust_fully_shard(&mut self.inner, &self.ctxs, unit, cfg.inner).map_err(dist_err)
    }

    #[getter]
    fn num_units(&self) -> usize {
        self.inner.num_units()
    }

    #[getter]
    fn is_hsdp_2d(&self) -> bool {
        self.inner.is_hsdp_2d()
    }

    #[getter]
    fn permanent_device_bytes_per_rank(&self) -> usize {
        self.inner.permanent_device_bytes_per_rank()
    }

    #[getter]
    fn permanent_host_offload_bytes_per_rank(&self) -> usize {
        self.inner.permanent_host_offload_bytes_per_rank()
    }

    fn finalize_root(&mut self) -> PyResult<()> {
        self.inner.finalize_root().map_err(dist_err)
    }

    fn last_telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t: &Fsdp2StepTelemetry = self.inner.last_telemetry();
        let d = PyDict::new(py);
        d.set_item("all_gather_launches", t.all_gather_launches)?;
        d.set_item("reduce_scatter_launches", t.reduce_scatter_launches)?;
        d.set_item("hsdp_all_reduce_launches", t.hsdp_all_reduce_launches)?;
        d.set_item("coalesced_ag_buckets", t.coalesced_ag_buckets)?;
        d.set_item("coalesced_rs_buckets", t.coalesced_rs_buckets)?;
        d.set_item("forward_prefetched_units", t.forward_prefetched_units)?;
        d.set_item("backward_prefetched_units", t.backward_prefetched_units)?;
        d.set_item("backward_all_gathers_skipped_zero2", t.backward_all_gathers_skipped_zero2)?;
        d.set_item("overlapped_reduce_scatters", t.overlapped_reduce_scatters)?;
        d.set_item("permanent_device_bytes_per_rank", t.permanent_device_bytes_per_rank)?;
        d.set_item("permanent_host_offload_bytes_per_rank", t.permanent_host_offload_bytes_per_rank)?;
        d.set_item("peak_unsharded_bytes_per_rank", t.peak_unsharded_bytes_per_rank)?;
        d.set_item("device_resident_zero_host_copy", t.device_resident_zero_host_copy)?;
        d.set_item("step_elapsed_ms", t.step_elapsed_ms)?;
        Ok(d)
    }
}

/// Wave 7 Batch 7C: Sharded ZeRO-3 parameter wrapper (`synop_dist::FsdpShardedParam`).
#[pyclass(name = "FsdpShardedParam")]
pub struct PyFsdpShardedParam {
    ctxs: Vec<Arc<ComputeContext>>,
    backend: Arc<dyn CollectiveBackend>,
    inner: FsdpShardedParam,
}

#[pymethods]
impl PyFsdpShardedParam {
    #[staticmethod]
    fn from_f32_slice(
        world_size: usize,
        full_dims: Vec<i64>,
        init_data: Vec<f32>,
    ) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> = (0..world_size).map(|_| Arc::clone(&base)).collect();
        let backend: Arc<dyn CollectiveBackend> = InProcessCollectiveBackend::new(world_size);
        let inner =
            FsdpShardedParam::from_f32_slice(&ctxs, &full_dims, &init_data).map_err(dist_err)?;
        Ok(Self { ctxs, backend, inner })
    }

    #[getter]
    fn shard_numel(&self) -> usize {
        self.inner.shard_numel()
    }

    #[getter]
    fn full_numel(&self) -> usize {
        self.inner.full_numel()
    }

    #[getter]
    fn per_rank_permanent_bytes(&self) -> usize {
        self.inner.per_rank_permanent_bytes()
    }

    fn all_gather_full(&self) -> PyResult<Vec<PyTensor>> {
        let full = self
            .inner
            .all_gather_full(&self.ctxs, self.backend.as_ref())
            .map_err(dist_err)?;
        Ok(full.into_iter().map(|inner| PyTensor { inner }).collect())
    }
}

/// Wave 7 Batch 7C: Dedicated collective communication stream pool (`synop_dist::CommStreamPool`).
#[pyclass(name = "CommStreamPool")]
pub struct PyCommStreamPool {
    inner: CommStreamPool,
    world_size: usize,
}

#[pymethods]
impl PyCommStreamPool {
    #[new]
    fn new(world_size: usize) -> PyResult<Self> {
        let base = cpu_ctx()?;
        let ctxs: Vec<Arc<ComputeContext>> = (0..world_size).map(|_| Arc::clone(&base)).collect();
        let inner = CommStreamPool::new(&ctxs).map_err(dist_err)?;
        Ok(Self { inner, world_size })
    }

    #[getter]
    fn world_size(&self) -> usize {
        let _ = &self.inner;
        self.world_size
    }
}

/// Wave 7 Batch 7C: Inspect NCCL ABI type/op metadata and `LatentEpCommStats` projection.
#[pyfunction]
fn nccl_abi_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("split_nocolor", NCCL_SPLIT_NOCOLOR)?;
    d.set_item("unique_id_bytes", std::mem::size_of::<NcclUniqueId>())?;
    d.set_item(
        "dtypes",
        vec![
            ("int8", NcclDataType::Int8 as i32),
            ("uint8", NcclDataType::Uint8 as i32),
            ("int32", NcclDataType::Int32 as i32),
            ("uint32", NcclDataType::Uint32 as i32),
            ("int64", NcclDataType::Int64 as i32),
            ("uint64", NcclDataType::Uint64 as i32),
            ("float16", NcclDataType::Float16 as i32),
            ("float32", NcclDataType::Float32 as i32),
            ("float64", NcclDataType::Float64 as i32),
            ("bfloat16", NcclDataType::Bfloat16 as i32),
            ("float8e4m3", NcclDataType::Float8e4m3 as i32),
            ("float8e5m2", NcclDataType::Float8e5m2 as i32),
        ],
    )?;
    d.set_item(
        "red_ops",
        vec![
            ("sum", NcclRedOp::Sum as i32),
            ("prod", NcclRedOp::Prod as i32),
            ("max", NcclRedOp::Max as i32),
            ("min", NcclRedOp::Min as i32),
            ("avg", NcclRedOp::Avg as i32),
        ],
    )?;
    // Touch remaining type-level dist descriptors for compile-time schema verification
    let _: Option<(
        CommWorkHandle,
        Fsdp2UnitState,
        LatentEpCommStats,
        MeshAxisGroup,
        NcclCollectiveBackend,
        UnitParamSpec,
        UnitSavedCtx,
        Box<dyn ShardableUnit>,
    )> = None;
    Ok(d)
}

#[pyfunction]
fn zero_bubble_pp_bubble_fraction(
    num_stages: usize,
    num_microbatches: usize,
    variant: usize,
) -> PyResult<f64> {
    let v = match variant {
        0 => synop_dist::ZeroBubbleVariant::ZbH1,
        1 => synop_dist::ZeroBubbleVariant::ZbH2,
        _ => return Err(PyValueError::new_err("variant must be 0 (ZbH1) or 1 (ZbH2)")),
    };
    let s = synop_dist::ZeroBubblePpSchedule::new(num_stages, num_microbatches, v)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(s.bubble_fraction())
}

#[pyfunction]
fn dualpipe_bubble_fraction(num_stages: usize, num_microbatches: usize) -> PyResult<f64> {
    let s = synop_dist::DualPipeSchedule::new(num_stages, num_microbatches)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(s.bubble_fraction())
}

#[pyfunction]
fn interleaved_1f1b_bubble_fraction(
    num_stages: usize,
    num_microbatches: usize,
    num_virtual_chunks: usize,
) -> PyResult<f64> {
    let s = synop_dist::Interleaved1F1BSchedule::new(
        num_stages,
        num_microbatches,
        num_virtual_chunks,
    )
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(s.bubble_fraction())
}

#[pyfunction]
fn zigzag_chunk_pair(rank_pos: usize, cp_size: usize) -> PyResult<(usize, usize)> {
    if cp_size == 0 || rank_pos >= cp_size {
        return Err(PyValueError::new_err("requires 0 <= rank_pos < cp_size"));
    }
    Ok(synop_dist::ZigZagRingAttentionCp::chunk_pair(
        rank_pos, cp_size,
    ))
}

#[pyfunction]
fn auto_sharding_dp_tp_mlp_comm_bytes(
    dp: usize,
    tp: usize,
    batch: usize,
    d_model: usize,
    d_ff: usize,
) -> PyResult<(usize, usize)> {
    let cost = synop_dist::InterconnectCostModel::standard_dp_tp(dp, tp);
    let prop = synop_dist::AutoShardingPropagator::new(cost);
    let nodes = vec![
        synop_dist::ShardingGraphNode {
            id: 0,
            name: "x".into(),
            op: synop_dist::IrOpKind::Input,
            inputs: vec![],
            output_shape: vec![batch, d_model],
            pinned_placements: Some(vec![Placement::Shard(0), Placement::Replicate]),
        },
        synop_dist::ShardingGraphNode {
            id: 1,
            name: "w1".into(),
            op: synop_dist::IrOpKind::Parameter,
            inputs: vec![],
            output_shape: vec![d_ff, d_model],
            pinned_placements: Some(vec![Placement::Replicate, Placement::Shard(0)]),
        },
        synop_dist::ShardingGraphNode {
            id: 2,
            name: "fc1".into(),
            op: synop_dist::IrOpKind::MatMul { transpose_b: true },
            inputs: vec![0, 1],
            output_shape: vec![batch, d_ff],
            pinned_placements: None,
        },
        synop_dist::ShardingGraphNode {
            id: 3,
            name: "act".into(),
            op: synop_dist::IrOpKind::Elementwise,
            inputs: vec![2],
            output_shape: vec![batch, d_ff],
            pinned_placements: None,
        },
        synop_dist::ShardingGraphNode {
            id: 4,
            name: "w2".into(),
            op: synop_dist::IrOpKind::Parameter,
            inputs: vec![],
            output_shape: vec![d_model, d_ff],
            pinned_placements: Some(vec![Placement::Replicate, Placement::Shard(1)]),
        },
        synop_dist::ShardingGraphNode {
            id: 5,
            name: "fc2".into(),
            op: synop_dist::IrOpKind::MatMul { transpose_b: true },
            inputs: vec![3, 4],
            output_shape: vec![batch, d_model],
            pinned_placements: None,
        },
        synop_dist::ShardingGraphNode {
            id: 6,
            name: "out".into(),
            op: synop_dist::IrOpKind::Elementwise,
            inputs: vec![5],
            output_shape: vec![batch, d_model],
            pinned_placements: None,
        },
    ];
    let plan = prop
        .propagate(&nodes)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok((plan.total_comm_bytes_per_rank, plan.insertions.len()))
}

pub fn register_dist_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "dist")?;
    m.add("NCCL_SPLIT_NOCOLOR", NCCL_SPLIT_NOCOLOR)?;
    m.add_class::<PyPlacement>()?;
    m.add_class::<PyDeviceMesh>()?;
    m.add_class::<PyDTensor>()?;
    m.add_class::<PyPipelineSchedule1F1B>()?;
    m.add_class::<PyMagiSparseDispatchPlan>()?;
    m.add_class::<PyFullyShardConfig>()?;
    m.add_class::<PyFullyShardedModel>()?;
    m.add_class::<PyFsdpShardedParam>()?;
    m.add_class::<PyCommStreamPool>()?;
    m.add_class::<PyColwiseParallelLinear>()?;
    m.add_class::<PyRowwiseParallelLinear>()?;
    m.add_class::<PyTensorParallelMlp>()?;
    m.add_class::<PyRingAttentionCp>()?;
    m.add_class::<PyUlyssesAllToAllCp>()?;
    m.add_class::<PyMagiSparseCpEngine>()?;
    m.add_class::<PyMoEAllToAllDispatcher>()?;
    m.add_class::<PyLatentMoEAllToAllDispatcher>()?;
    m.add_class::<PyDdpGroup>()?;
    m.add_function(wrap_pyfunction!(distribute_tensor, &m)?)?;
    m.add_function(wrap_pyfunction!(plan_magisparse_cp, &m)?)?;
    m.add_function(wrap_pyfunction!(analyze_hierarchical_kv_exchange, &m)?)?;
    m.add_function(wrap_pyfunction!(nccl_available, &m)?)?;
    m.add_function(wrap_pyfunction!(nccl_abi_info, &m)?)?;
    m.add_function(wrap_pyfunction!(zero_bubble_pp_bubble_fraction, &m)?)?;
    m.add_function(wrap_pyfunction!(dualpipe_bubble_fraction, &m)?)?;
    m.add_function(wrap_pyfunction!(interleaved_1f1b_bubble_fraction, &m)?)?;
    m.add_function(wrap_pyfunction!(zigzag_chunk_pair, &m)?)?;
    m.add_function(wrap_pyfunction!(auto_sharding_dp_tp_mlp_comm_bytes, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
