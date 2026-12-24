//! PyO3 bindings for SynOP Layer 1.5 Distributed Collectives & N-D DeviceMesh (`synop-dist` -> `synop._core.dist`).
//!
//! Exposes:
//! - `Placement` (`Shard(dim)`, `Replicate`, `Partial(reduce_op)`)
//! - `DeviceMesh` (N-D `init_device_mesh` backed by `InProcessCollectiveBackend` on CPU, `submesh`, `flatten`, coordinates, axis groups)
//! - `PipelineSchedule1F1B` (1F1B microbatch schedule generator + peak in-flight activations)
//! - `nccl_available()` (safe dynamic `libnccl.so.2` probe)

mod advanced_parallel;
mod dtype_compat;
mod mesh;
mod nccl_group;
mod parallel;
mod fsdp_comm;
mod spmd_group;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_dist::{NCCL_SPLIT_NOCOLOR, ReduceOp};

pub use mesh::{
    PyDeviceMesh,
    PyFullyShardConfig,
    PyMagiSparseDispatchPlan,
    PyPipelineSchedule1F1B,
    PyPlacement,
};
pub use parallel::{
    PyColwiseParallelLinear,
    PyDTensor,
    PyDdpGroup,
    PyLatentMoEAllToAllDispatcher,
    PyMagiSparseCpEngine,
    PyMoEAllToAllDispatcher,
    PyRingAttentionCp,
    PyRowwiseParallelLinear,
    PyTensorParallelMlp,
    PyUlyssesAllToAllCp,
};
pub use nccl_group::PyNcclProcessGroup;
pub use spmd_group::{PySpmdProcessGroup, PySpmdWorkHandle};
pub use fsdp_comm::{PyCommStreamPool, PyFsdpShardedParam, PyFullyShardedModel};
pub use dtype_compat::{PyDTypeResolutionReport, PyRuntimeSystemProfile};
pub use advanced_parallel::{
    PyCfgParallelExecutor, PyHybridUlyssesRingCp, PyPdDisaggregationCoordinator,
};
use advanced_parallel::reshard_learner_to_rollout;
use dtype_compat::{negotiate_cluster_dtype, resolve_dtype_rank, resolve_nvfp4};
use mesh::{analyze_hierarchical_kv_exchange, nccl_available, plan_magisparse_cp};
use parallel::{distribute_tensor};
use fsdp_comm::{
    auto_sharding_dp_tp_mlp_comm_bytes,
    dualpipe_bubble_fraction,
    interleaved_1f1b_bubble_fraction,
    nccl_abi_info,
    zero_bubble_pp_bubble_fraction,
    zigzag_chunk_pair,
};

pub(super) fn dist_err<E: std::fmt::Debug>(e: E) -> PyErr {
    PyRuntimeError::new_err(format!("synop-dist error: {e:?}"))
}

pub(super) fn parse_reduce_op(name: &str) -> PyResult<ReduceOp> {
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
    m.add_class::<PyNcclProcessGroup>()?;
    m.add_class::<PySpmdProcessGroup>()?;
    m.add_class::<PySpmdWorkHandle>()?;
    m.add_class::<PyRuntimeSystemProfile>()?;
    m.add_class::<PyDTypeResolutionReport>()?;
    m.add_function(wrap_pyfunction!(resolve_dtype_rank, &m)?)?;
    m.add_function(wrap_pyfunction!(negotiate_cluster_dtype, &m)?)?;
    m.add_function(wrap_pyfunction!(resolve_nvfp4, &m)?)?;
    m.add_class::<PyPdDisaggregationCoordinator>()?;
    m.add_class::<PyCfgParallelExecutor>()?;
    m.add_class::<PyHybridUlyssesRingCp>()?;
    m.add_function(wrap_pyfunction!(reshard_learner_to_rollout, &m)?)?;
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
