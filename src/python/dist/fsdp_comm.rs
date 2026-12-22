//! Submodule `dist::fsdp_comm` (split verbatim from `dist.rs`).

use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::ComputeContext;
use synop_dist::{
    CollectiveBackend,
    CommStreamPool,
    CommWorkHandle,
    Fsdp2StepTelemetry,
    Fsdp2UnitState,
    FsdpShardedParam,
    FullyShardedModel,
    InProcessCollectiveBackend,
    LatentEpCommStats,
    MeshAxisGroup,
    MlpBlockUnit,
    NCCL_SPLIT_NOCOLOR,
    NcclCollectiveBackend,
    NcclDataType,
    NcclRedOp,
    NcclUniqueId,
    Placement,
    ShardableUnit,
    UnitParamSpec,
    UnitSavedCtx,
    fully_shard as rust_fully_shard,
};

use crate::python::{PyTensor, cpu_ctx};

use super::{PyDeviceMesh, PyFullyShardConfig, dist_err};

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
pub(super) fn nccl_abi_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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
pub(super) fn zero_bubble_pp_bubble_fraction(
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
pub(super) fn dualpipe_bubble_fraction(num_stages: usize, num_microbatches: usize) -> PyResult<f64> {
    let s = synop_dist::DualPipeSchedule::new(num_stages, num_microbatches)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(s.bubble_fraction())
}

#[pyfunction]
pub(super) fn interleaved_1f1b_bubble_fraction(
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
pub(super) fn zigzag_chunk_pair(rank_pos: usize, cp_size: usize) -> PyResult<(usize, usize)> {
    if cp_size == 0 || rank_pos >= cp_size {
        return Err(PyValueError::new_err("requires 0 <= rank_pos < cp_size"));
    }
    Ok(synop_dist::ZigZagRingAttentionCp::chunk_pair(
        rank_pos, cp_size,
    ))
}

#[pyfunction]
pub(super) fn auto_sharding_dp_tp_mlp_comm_bytes(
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
