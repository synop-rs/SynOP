//! PyO3 bindings for SynOP Layer 1/2 Static SSA Graph IR, Passes, MemoryPlanner, and Executor
//! (`synop-graph` -> `synop._core.graph`).

mod ir;
mod jit;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_compute::ActivationOp;

pub use ir::{PyGraphBuilder, PyGraphExecutor, PyIrGraph, PyMemoryPlan, PyPassReport, PyValueId};
pub use jit::{
    PyGraphTracer,
    PyLoopedGraphRunner,
    PyPointsToAliasDb,
    PySymEngine,
    PySymExpr,
    PySymbolicGuardCache,
    PyTieredJitEngine,
    PyTracedTensor,
};
use ir::{cse_pass, dce_pass, optimize_graph, optimize_graph_general};
use jit::{
    build_ce_backward_graph,
    build_mse_backward_graph,
    emit_x86_64_avx2_add_kernel,
    fusion_pass,
    general_fusion_pass,
    list_attention_mask_predicates,
    list_codegen_targets,
    load_aot_container,
    resolve_graph_dispatch,
    save_aot_container,
    verify_spirv_binary,
};

pub(super) fn graph_err<E: std::fmt::Debug>(e: E) -> PyErr {
    PyRuntimeError::new_err(format!("synop-graph error: {e:?}"))
}

pub(super) fn parse_act(name: &str) -> PyResult<ActivationOp> {
    match name.to_ascii_lowercase().as_str() {
        "relu" => Ok(ActivationOp::Relu),
        "gelu" => Ok(ActivationOp::Gelu),
        "silu" | "swish" => Ok(ActivationOp::Silu),
        "sigmoid" => Ok(ActivationOp::Sigmoid),
        "tanh" => Ok(ActivationOp::Tanh),
        other => Err(PyValueError::new_err(format!("unknown activation '{other}'"))),
    }
}

pub fn register_graph_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "graph")?;
    m.add_class::<PyValueId>()?;
    m.add_class::<PyIrGraph>()?;
    m.add_class::<PyGraphBuilder>()?;
    m.add_class::<PyTracedTensor>()?;
    m.add_class::<PyGraphTracer>()?;
    m.add_class::<PyPassReport>()?;
    m.add_class::<PyMemoryPlan>()?;
    m.add_class::<PyPointsToAliasDb>()?;
    m.add_class::<PySymbolicGuardCache>()?;
    m.add_class::<PyGraphExecutor>()?;
    m.add_class::<PyTieredJitEngine>()?;
    m.add_class::<PyLoopedGraphRunner>()?;
    m.add_class::<PySymExpr>()?;
    m.add_class::<PySymEngine>()?;
    m.add_function(wrap_pyfunction!(cse_pass, &m)?)?;
    m.add_function(wrap_pyfunction!(dce_pass, &m)?)?;
    m.add_function(wrap_pyfunction!(fusion_pass, &m)?)?;
    m.add_function(wrap_pyfunction!(general_fusion_pass, &m)?)?;
    m.add_function(wrap_pyfunction!(optimize_graph, &m)?)?;
    m.add_function(wrap_pyfunction!(optimize_graph_general, &m)?)?;
    m.add_function(wrap_pyfunction!(save_aot_container, &m)?)?;
    m.add_function(wrap_pyfunction!(load_aot_container, &m)?)?;
    m.add_function(wrap_pyfunction!(build_mse_backward_graph, &m)?)?;
    m.add_function(wrap_pyfunction!(build_ce_backward_graph, &m)?)?;
    m.add_function(wrap_pyfunction!(verify_spirv_binary, &m)?)?;
    m.add_function(wrap_pyfunction!(resolve_graph_dispatch, &m)?)?;
    m.add_function(wrap_pyfunction!(list_codegen_targets, &m)?)?;
    m.add_function(wrap_pyfunction!(emit_x86_64_avx2_add_kernel, &m)?)?;
    m.add_function(wrap_pyfunction!(list_attention_mask_predicates, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
