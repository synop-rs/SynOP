//! Submodule `dist::mesh` (split verbatim from `dist.rs`).

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::ComputeContext;
use synop_dist::{
    CpuOffloadPolicy,
    DeviceMesh,
    FragmentCausalBound,
    FullyShardConfig,
    HierarchicalExchangeMode,
    HierarchicalExchangeStats,
    HierarchicalKvExchange,
    InProcessCollectiveBackend,
    KvClipStats,
    MagiSparseBalancePolicy,
    MagiSparseDispatchPlan,
    MagiSparseDispatcher,
    MaskAwareKvClipper,
    MixedPrecisionPolicy,
    NcclApiVTable,
    NcclCollectiveBackend,
    PipelineAction,
    PipelineSchedule1F1B,
    Placement,
    ReshardAfterForwardPolicy,
    SeqChunkSlice,
};

use super::{dist_err, parse_reduce_op};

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
    pub(super) inner: Arc<DeviceMesh>,
    pub(super) ctxs: Vec<Arc<ComputeContext>>,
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
        Ok(Self { inner: mesh, ctxs })
    }

    /// Initializes an N-D live multi-GPU CUDA `DeviceMesh` backed by `NcclCollectiveBackend`.
    #[staticmethod]
    #[pyo3(signature = (mesh_shape, dim_names, device_ids=None))]
    fn cuda_nccl(
        mesh_shape: Vec<usize>,
        dim_names: Vec<String>,
        device_ids: Option<Vec<u32>>,
    ) -> PyResult<Self> {
        let world_size: usize = mesh_shape
            .iter()
            .try_fold(1usize, |acc, &d| if d == 0 { None } else { acc.checked_mul(d) })
            .ok_or_else(|| PyValueError::new_err("invalid mesh_shape"))?;
        let (ids, ctxs) = super::nccl_group::PyNcclProcessGroup::resolve_cuda_contexts(device_ids)?;
        if ids.len() != world_size {
            return Err(PyValueError::new_err(format!(
                "mesh_shape product ({world_size}) != CUDA device count ({})",
                ids.len()
            )));
        }
        let backend = NcclCollectiveBackend::from_cuda_contexts(&ctxs).map_err(dist_err)?;
        let name_refs: Vec<&str> = dim_names.iter().map(String::as_str).collect();
        let mesh = DeviceMesh::init(&ctxs, &mesh_shape, &name_refs, backend).map_err(dist_err)?;
        Ok(Self { inner: mesh, ctxs })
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
        Ok(Self {
            inner: flat,
            ctxs: self.ctxs.clone(),
        })
    }

    #[getter]
    fn is_cuda(&self) -> bool {
        self.ctxs.first().is_some_and(|c| c.cuda_device().is_some())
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
    pub(super) inner: FullyShardConfig,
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
pub(super) fn plan_magisparse_cp(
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
pub(super) fn nccl_available() -> bool {
    NcclApiVTable::probe_and_load().is_ok()
}

#[pyfunction]
#[pyo3(signature = (plan, mode="flat", ranks_per_node=2))]
pub(super) fn analyze_hierarchical_kv_exchange<'py>(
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
