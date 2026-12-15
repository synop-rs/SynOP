//! PyO3 bindings for SynOP Layer 1/2 Static SSA Graph IR, Passes, MemoryPlanner, and Executor
//! (`synop-graph` -> `synop._core.graph`).

use std::collections::BTreeMap;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use synop_compute::ActivationOp;
use synop_graph::{
    build_ce_backward_graph as rust_build_ce_backward_graph,
    build_mse_backward_graph as rust_build_mse_backward_graph, cse_pass as rust_cse_pass,
    dce_pass as rust_dce_pass, emit_x86_64_avx2_kernel as rust_emit_x86_64_avx2_kernel,
    fusion_pass as rust_fusion_pass, general_fusion_pass as rust_general_fusion_pass,
    optimize_graph as rust_optimize_graph, optimize_graph_general as rust_optimize_graph_general,
    resolve_graph_dispatch_mode as rust_resolve_graph_dispatch_mode,
    resolve_graph_domain_route as rust_resolve_graph_domain_route,
    verify_spirv_binary as rust_verify_spirv_binary, AttentionMaskPredicate, CodegenRegistry,
    CodegenTarget, CompiledJitKernelInfo, CpuGraphBackend, CpuJitKernelCache, CudaGraphBackend,
    EmittedKernelArtifact, FusedMicroOp, FusedRegionIr, FusedRegionKind, FusionPolicy,
    GeneralFusionReport, GradGraphResult, GraphBackendCompiler, GraphBackendRegistry,
    GraphBuilder, GraphExecutor, GraphTracer, GuardKey7Layer, IrGraph, IrNode, IrOp, JitTier,
    LoopExecutionReport, LoopedGraphRunner, MemoryPlan, MemoryPlanner, PassReport,
    PointsToAliasDb, RegionCodegenBackend, SlotSpec, StorageLoc, SymConstraint, SymEngine,
    SymExpr, SymVarId, SymbolicGuardCache, SymbolicJitExecutor, SynopModelContainer,
    TieredJitEngine, TileScheduleSpec, TracedTensor, ValueId, ValueLiveInterval, ValueMeta,
};

use crate::python::foundation::PyDType;
use crate::python::{cpu_ctx, PyTensor};

fn graph_err<E: std::fmt::Debug>(e: E) -> PyErr {
    PyRuntimeError::new_err(format!("synop-graph error: {e:?}"))
}

fn parse_act(name: &str) -> PyResult<ActivationOp> {
    match name.to_ascii_lowercase().as_str() {
        "relu" => Ok(ActivationOp::Relu),
        "gelu" => Ok(ActivationOp::Gelu),
        "silu" | "swish" => Ok(ActivationOp::Silu),
        "sigmoid" => Ok(ActivationOp::Sigmoid),
        "tanh" => Ok(ActivationOp::Tanh),
        other => Err(PyValueError::new_err(format!("unknown activation '{other}'"))),
    }
}

/// SSA Value handle inside a `GraphBuilder`.
#[pyclass(name = "ValueId", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyValueId {
    inner: ValueId,
}

#[pymethods]
impl PyValueId {
    #[getter]
    fn id(&self) -> u32 {
        self.inner.0
    }
    fn __repr__(&self) -> String {
        format!("ValueId({})", self.inner.0)
    }
}

/// Compiled / frozen static SSA IR graph (`synop_graph::IrGraph`).
#[pyclass(name = "IrGraph")]
#[derive(Clone)]
pub struct PyIrGraph {
    inner: IrGraph,
}

#[pymethods]
impl PyIrGraph {
    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.nodes.len()
    }

    #[getter]
    fn num_values(&self) -> usize {
        self.inner.values.len()
    }

    #[getter]
    fn live_compute_ops(&self) -> usize {
        self.inner.live_compute_ops()
    }

    fn plan_memory(&self) -> PyMemoryPlan {
        PyMemoryPlan {
            inner: MemoryPlanner::plan(&self.inner),
        }
    }

    /// Wave 7 Batch 7C: Inspect every SSA `IrNode` (`id`, `op`, `outputs`, `alive`, `checkpoint_group`, `remat_epoch`).
    fn inspect_nodes<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::with_capacity(self.inner.nodes.len());
        for node in &self.inner.nodes {
            let node: &IrNode = node;
            let op: &IrOp = &node.op;
            let d = PyDict::new(py);
            d.set_item("id", node.id.0)?;
            d.set_item("op", format!("{op:?}"))?;
            d.set_item("outputs", node.outputs.iter().map(|v| v.0).collect::<Vec<_>>())?;
            d.set_item("alive", node.alive)?;
            d.set_item("checkpoint_group", node.checkpoint_group)?;
            d.set_item("remat_epoch", node.remat_epoch)?;
            out.push(d);
        }
        Ok(out)
    }

    /// Wave 7 Batch 7C: Inspect every SSA `ValueMeta` (`dims`, `dtype`, `numel`, `producer`).
    fn inspect_values<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::with_capacity(self.inner.values.len());
        for (idx, meta) in self.inner.values.iter().enumerate() {
            let meta: &ValueMeta = meta;
            let d = PyDict::new(py);
            d.set_item("value_id", idx as u32)?;
            d.set_item("dims", meta.dims.clone())?;
            d.set_item("dtype", format!("{:?}", meta.dtype))?;
            d.set_item("numel", meta.numel)?;
            d.set_item("producer", meta.producer.map(|p| p.0))?;
            out.push(d);
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!(
            "IrGraph(nodes={}, values={}, live_ops={})",
            self.inner.nodes.len(),
            self.inner.values.len(),
            self.inner.live_compute_ops()
        )
    }
}

/// Mutable SSA IR graph builder (`synop_graph::GraphBuilder`).
#[pyclass(name = "GraphBuilder")]
pub struct PyGraphBuilder {
    inner: Option<GraphBuilder>,
}

impl PyGraphBuilder {
    fn builder_mut(&mut self) -> PyResult<&mut GraphBuilder> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("GraphBuilder already consumed by build()"))
    }
}

#[pymethods]
impl PyGraphBuilder {
    #[new]
    fn new() -> Self {
        Self {
            inner: Some(GraphBuilder::new()),
        }
    }

    #[pyo3(signature = (shape, dtype=None))]
    fn input(&mut self, shape: Vec<i64>, dtype: Option<&PyDType>) -> PyResult<PyValueId> {
        let dt = dtype.map_or(synop_dtype::ScalarDType::F32, |d| d.inner);
        let vid = self.builder_mut()?.input(&shape, dt).map_err(graph_err)?;
        Ok(PyValueId { inner: vid })
    }

    fn param(&mut self, name: String, tensor: &PyTensor) -> PyResult<PyValueId> {
        let vid = self
            .builder_mut()?
            .param(name, tensor.inner.clone())
            .map_err(graph_err)?;
        Ok(PyValueId { inner: vid })
    }

    fn add(&mut self, a: PyValueId, b: PyValueId) -> PyResult<PyValueId> {
        Ok(PyValueId {
            inner: self.builder_mut()?.add(a.inner, b.inner).map_err(graph_err)?,
        })
    }

    fn sub(&mut self, a: PyValueId, b: PyValueId) -> PyResult<PyValueId> {
        Ok(PyValueId {
            inner: self.builder_mut()?.sub(a.inner, b.inner).map_err(graph_err)?,
        })
    }

    fn mul(&mut self, a: PyValueId, b: PyValueId) -> PyResult<PyValueId> {
        Ok(PyValueId {
            inner: self.builder_mut()?.mul(a.inner, b.inner).map_err(graph_err)?,
        })
    }

    fn scale(&mut self, x: PyValueId, factor: f32) -> PyResult<PyValueId> {
        Ok(PyValueId {
            inner: self.builder_mut()?.scale(x.inner, factor).map_err(graph_err)?,
        })
    }

    #[pyo3(signature = (a, b, transpose_b=false))]
    fn matmul(&mut self, a: PyValueId, b: PyValueId, transpose_b: bool) -> PyResult<PyValueId> {
        Ok(PyValueId {
            inner: self
                .builder_mut()?
                .matmul(a.inner, b.inner, transpose_b)
                .map_err(graph_err)?,
        })
    }

    #[pyo3(signature = (x, kind="silu"))]
    fn activation(&mut self, x: PyValueId, kind: &str) -> PyResult<PyValueId> {
        let op = parse_act(kind)?;
        Ok(PyValueId {
            inner: self.builder_mut()?.activation(x.inner, op).map_err(graph_err)?,
        })
    }

    #[pyo3(signature = (x, weight, eps=1e-6))]
    fn rmsnorm(&mut self, x: PyValueId, weight: PyValueId, eps: f32) -> PyResult<PyValueId> {
        Ok(PyValueId {
            inner: self
                .builder_mut()?
                .rmsnorm(x.inner, weight.inner, eps)
                .map_err(graph_err)?,
        })
    }

    fn swiglu(&mut self, gate: PyValueId, up: PyValueId) -> PyResult<PyValueId> {
        Ok(PyValueId {
            inner: self
                .builder_mut()?
                .swiglu(gate.inner, up.inner)
                .map_err(graph_err)?,
        })
    }

    fn set_outputs(&mut self, outputs: Vec<PyValueId>) -> PyResult<()> {
        let ids: Vec<ValueId> = outputs.into_iter().map(|v| v.inner).collect();
        self.builder_mut()?.set_outputs(&ids);
        Ok(())
    }

    fn build(&mut self) -> PyResult<PyIrGraph> {
        let gb = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("GraphBuilder already consumed"))?;
        Ok(PyIrGraph {
            inner: gb.build().map_err(graph_err)?,
        })
    }
}

/// Compiler optimization pass report (`synop_graph::PassReport`).
#[pyclass(name = "PassReport", frozen)]
#[derive(Debug, Clone)]
pub struct PyPassReport {
    inner: PassReport,
}

#[pymethods]
impl PyPassReport {
    #[getter]
    fn orig_live_ops(&self) -> usize {
        self.inner.orig_live_ops
    }
    #[getter]
    fn dce_removed(&self) -> usize {
        self.inner.dce_removed
    }
    #[getter]
    fn cse_deduped(&self) -> usize {
        self.inner.cse_deduped
    }
    #[getter]
    fn fused_add_rmsnorm(&self) -> usize {
        self.inner.fused_add_rmsnorm
    }
    #[getter]
    fn fused_bias_act(&self) -> usize {
        self.inner.fused_bias_act
    }
    #[getter]
    fn opt_live_ops(&self) -> usize {
        self.inner.opt_live_ops
    }

    fn __repr__(&self) -> String {
        format!(
            "PassReport(orig={}, opt={}, dce={}, cse={}, fused_add_rms={}, fused_bias_act={})",
            self.inner.orig_live_ops,
            self.inner.opt_live_ops,
            self.inner.dce_removed,
            self.inner.cse_deduped,
            self.inner.fused_add_rmsnorm,
            self.inner.fused_bias_act
        )
    }
}

/// Static liveness slot-reuse memory plan (`synop_graph::MemoryPlan`).
#[pyclass(name = "MemoryPlan", frozen)]
#[derive(Debug, Clone)]
pub struct PyMemoryPlan {
    inner: MemoryPlan,
}

#[pymethods]
impl PyMemoryPlan {
    #[getter]
    fn slot_count(&self) -> usize {
        self.inner.slots.len()
    }
    #[getter]
    fn naive_intermediate_bytes(&self) -> usize {
        self.inner.naive_intermediate_bytes
    }
    #[getter]
    fn planned_intermediate_bytes(&self) -> usize {
        self.inner.planned_intermediate_bytes
    }

    /// Wave 7 Batch 7C: Inspect allocated intermediate `SlotSpec` entries and `StorageLoc` assignments.
    fn inspect_slots<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::with_capacity(self.inner.slots.len());
        for (i, slot) in self.inner.slots.iter().enumerate() {
            let slot: &SlotSpec = slot;
            let d = PyDict::new(py);
            d.set_item("slot", i)?;
            d.set_item("numel", slot.numel)?;
            d.set_item("dtype", format!("{:?}", slot.dtype))?;
            out.push(d);
        }
        Ok(out)
    }

    fn value_locations(&self) -> Vec<String> {
        self.inner
            .locations
            .iter()
            .map(|loc: &StorageLoc| format!("{loc:?}"))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "MemoryPlan(slots={}, naive_bytes={}, planned_bytes={})",
            self.inner.slots.len(),
            self.inner.naive_intermediate_bytes,
            self.inner.planned_intermediate_bytes
        )
    }
}

/// Compiled static zero-allocation GraphExecutor (`synop_graph::GraphExecutor`).
#[pyclass(name = "GraphExecutor")]
pub struct PyGraphExecutor {
    inner: GraphExecutor,
}

#[pymethods]
impl PyGraphExecutor {
    #[staticmethod]
    #[pyo3(signature = (graph, optimize=true, jit=false))]
    fn compile(graph: &PyIrGraph, optimize: bool, jit: bool) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let exec = if jit {
            GraphExecutor::compile_jit(ctx, graph.inner.clone(), FusionPolicy::default())
                .map_err(graph_err)?
        } else {
            GraphExecutor::compile(ctx, graph.inner.clone(), optimize).map_err(graph_err)?
        };
        Ok(Self { inner: exec })
    }

    #[getter]
    fn pass_report(&self) -> PyPassReport {
        PyPassReport {
            inner: self.inner.pass_report().clone(),
        }
    }

    #[getter]
    fn memory_plan(&self) -> PyMemoryPlan {
        PyMemoryPlan {
            inner: self.inner.memory_plan().clone(),
        }
    }

    #[getter]
    fn live_kernel_count(&self) -> usize {
        self.inner.live_kernel_count()
    }

    #[getter]
    fn jit_kernel_count(&self) -> usize {
        self.inner.jit_kernel_infos().len()
    }

    /// Wave 7 Batch 7C: Inspect compiled JIT kernel descriptors (`CompiledJitKernelInfo`).
    fn jit_kernel_infos<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::new();
        for info in self.inner.jit_kernel_infos() {
            let info: &CompiledJitKernelInfo = info;
            let d = PyDict::new(py);
            d.set_item("fingerprint", info.fingerprint)?;
            d.set_item("code_bytes", info.code_bytes)?;
            d.set_item("mapped_bytes", info.mapped_bytes)?;
            d.set_item("num_vregs", info.num_vregs)?;
            d.set_item("spill_slots", info.spill_slots)?;
            d.set_item("used_native_avx2", info.used_native_avx2)?;
            out.push(d);
        }
        Ok(out)
    }

    fn set_input_f32(&self, slot: usize, data: Vec<f32>) -> PyResult<()> {
        self.inner.set_input_f32(slot, &data).map_err(graph_err)
    }

    fn execute(&self) -> PyResult<()> {
        self.inner.execute().map_err(graph_err)
    }

    fn read_output_f32(&self, out_idx: usize) -> PyResult<Vec<f32>> {
        self.inner.read_output_f32(out_idx).map_err(graph_err)
    }

    fn output_tensor(&self, out_idx: usize) -> PyResult<PyTensor> {
        let t = self.inner.output_tensor(out_idx).map_err(graph_err)?;
        Ok(PyTensor { inner: t })
    }
}

#[pyfunction]
fn cse_pass(graph: &PyIrGraph) -> (PyIrGraph, usize) {
    let mut g = graph.inner.clone();
    let n = rust_cse_pass(&mut g);
    (PyIrGraph { inner: g }, n)
}

#[pyfunction]
fn dce_pass(graph: &PyIrGraph) -> (PyIrGraph, usize) {
    let mut g = graph.inner.clone();
    let n = rust_dce_pass(&mut g);
    (PyIrGraph { inner: g }, n)
}

#[pyfunction]
fn optimize_graph(graph: &PyIrGraph) -> (PyIrGraph, PyPassReport) {
    let mut g = graph.inner.clone();
    let rep = rust_optimize_graph(&mut g);
    (PyIrGraph { inner: g }, PyPassReport { inner: rep })
}

#[pyfunction]
fn optimize_graph_general(graph: &PyIrGraph) -> (PyIrGraph, PyPassReport) {
    let mut g = graph.inner.clone();
    let rep = rust_optimize_graph_general(&mut g, FusionPolicy::default());
    (PyIrGraph { inner: g }, PyPassReport { inner: rep })
}

#[pyclass(name = "SymExpr", frozen)]
#[derive(Clone)]
pub struct PySymExpr {
    inner: SymExpr,
}

#[pymethods]
impl PySymExpr {
    #[staticmethod]
    fn constant(v: i64) -> Self {
        Self {
            inner: SymExpr::constant(v),
        }
    }

    fn __add__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.clone().add(other.inner.clone()),
        }
    }

    fn __mul__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.clone().mul(other.inner.clone()),
        }
    }

    fn __floordiv__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.clone().floor_div(other.inner.clone()),
        }
    }

    fn __mod__(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.clone().rem(other.inner.clone()),
        }
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!("SymExpr({})", self.inner)
    }
}

#[pyclass(name = "SymEngine")]
pub struct PySymEngine {
    inner: SymEngine,
}

#[pymethods]
impl PySymEngine {
    #[new]
    fn new() -> Self {
        Self {
            inner: SymEngine::new(),
        }
    }

    fn new_var(&mut self, name: &str, min_val: i64, max_val: i64) -> (u32, PySymExpr) {
        let id = self.inner.new_var(name, min_val, max_val);
        (id.raw(), PySymExpr { inner: SymExpr::var(id) })
    }

    fn add_ge_constraint(&mut self, expr: &PySymExpr, lb: i64) {
        self.inner
            .add_constraint(SymConstraint::Ge(expr.inner.clone(), lb));
    }

    fn add_divisible_constraint(&mut self, expr: &PySymExpr, divisor: i64) {
        self.inner
            .add_constraint(SymConstraint::DivisibleBy(expr.inner.clone(), divisor));
    }

    fn bounds_of(&self, expr: &PySymExpr) -> (i64, i64) {
        self.inner.bounds_of(&expr.inner)
    }

    fn eval(&self, expr: &PySymExpr, bindings: BTreeMap<u32, i64>) -> PyResult<i64> {
        let mut map = BTreeMap::new();
        for (k, v) in bindings {
            let vid = SymVarId::new(k).ok_or_else(|| PyValueError::new_err("var id must be > 0"))?;
            map.insert(vid, v);
        }
        expr.inner.eval(&map).map_err(graph_err)
    }
}

#[pyfunction]
fn list_codegen_targets() -> Vec<String> {
    [
        CodegenTarget::X86_64Avx2Wx,
        CodegenTarget::CudaC { sm_arch: 120 },
        CodegenTarget::CudaPtx { sm_arch: 120 },
        CodegenTarget::RocmHip,
        CodegenTarget::MetalMsl,
        CodegenTarget::WebGpuWgsl,
        CodegenTarget::VulkanSpirv,
        CodegenTarget::PortableC99,
    ]
    .iter()
    .map(|t| format!("{t:?}"))
    .collect()
}

#[pyfunction]
fn fusion_pass(graph: &PyIrGraph) -> (PyIrGraph, usize, usize) {
    let mut g = graph.inner.clone();
    let (a, b) = rust_fusion_pass(&mut g);
    (PyIrGraph { inner: g }, a, b)
}

#[pyfunction]
fn general_fusion_pass<'py>(
    py: Python<'py>,
    graph: &PyIrGraph,
) -> PyResult<(PyIrGraph, Bound<'py, PyDict>)> {
    let mut g = graph.inner.clone();
    let rep: GeneralFusionReport = rust_general_fusion_pass(&mut g, FusionPolicy::default());
    let d = PyDict::new(py);
    d.set_item("regions_created", rep.regions_created)?;
    d.set_item("nodes_absorbed", rep.nodes_absorbed)?;
    d.set_item("elementwise_regions", rep.elementwise_regions)?;
    d.set_item("rmsnorm_fused_regions", rep.rmsnorm_fused_regions)?;
    d.set_item("fma_rewrites", rep.fma_rewrites)?;
    Ok((PyIrGraph { inner: g }, d))
}

#[pyclass(name = "TieredJitEngine")]
pub struct PyTieredJitEngine {
    inner: TieredJitEngine,
}

#[pymethods]
impl PyTieredJitEngine {
    #[new]
    #[pyo3(signature = (graph, tier1_threshold=2, tier2_threshold=8))]
    fn new(graph: &PyIrGraph, tier1_threshold: u64, tier2_threshold: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let inner = TieredJitEngine::new(
            ctx,
            graph.inner.clone(),
            FusionPolicy::default(),
            tier1_threshold,
            tier2_threshold,
        )
        .map_err(graph_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn call_count(&self) -> u64 {
        self.inner.call_count()
    }

    #[getter]
    fn current_tier(&self) -> String {
        format!("{:?}", self.inner.current_tier())
    }
}

#[pyclass(name = "LoopedGraphRunner")]
pub struct PyLoopedGraphRunner {
    inner: LoopedGraphRunner,
}

#[pymethods]
impl PyLoopedGraphRunner {
    #[new]
    #[pyo3(signature = (graph, state_input_slot=0, state_output_slot=0, optimize=true))]
    fn new(
        graph: &PyIrGraph,
        state_input_slot: usize,
        state_output_slot: usize,
        optimize: bool,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let body = GraphExecutor::compile(ctx, graph.inner.clone(), optimize).map_err(graph_err)?;
        Ok(Self {
            inner: LoopedGraphRunner::new(body, state_input_slot, state_output_slot),
        })
    }

    #[pyo3(signature = (initial_state, max_steps, convergence_tol=None))]
    fn run_loop<'py>(
        &self,
        py: Python<'py>,
        initial_state: Vec<f32>,
        max_steps: usize,
        convergence_tol: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rep: LoopExecutionReport = self
            .inner
            .run_loop(&initial_state, &[], max_steps, convergence_tol)
            .map_err(graph_err)?;
        let d = PyDict::new(py);
        d.set_item("steps_executed", rep.steps_executed)?;
        d.set_item("converged", rep.converged)?;
        d.set_item("final_max_delta", rep.final_max_delta)?;
        d.set_item("final_state", rep.final_state)?;
        Ok(d)
    }
}

#[pyclass(name = "TracedTensor", frozen)]
#[derive(Clone)]
pub struct PyTracedTensor {
    inner: TracedTensor,
}

#[pymethods]
impl PyTracedTensor {
    #[getter]
    fn dims(&self) -> Vec<i64> {
        self.inner.dims().to_vec()
    }
    #[getter]
    fn value_id(&self) -> PyValueId {
        PyValueId { inner: self.inner.id() }
    }
}

#[pyclass(name = "GraphTracer")]
pub struct PyGraphTracer {
    inner: Option<GraphTracer>,
}

impl PyGraphTracer {
    fn tracer_mut(&mut self) -> PyResult<&mut GraphTracer> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("GraphTracer already finalized"))
    }
}

#[pymethods]
impl PyGraphTracer {
    #[new]
    fn new() -> Self {
        Self { inner: Some(GraphTracer::new()) }
    }

    fn input(&mut self, dims: Vec<i64>, dtype: &PyDType) -> PyResult<PyTracedTensor> {
        Ok(PyTracedTensor {
            inner: self.tracer_mut()?.input(&dims, dtype.inner).map_err(graph_err)?,
        })
    }

    fn add(&mut self, a: &PyTracedTensor, b: &PyTracedTensor) -> PyResult<PyTracedTensor> {
        Ok(PyTracedTensor {
            inner: self.tracer_mut()?.add(&a.inner, &b.inner).map_err(graph_err)?,
        })
    }

    fn sub(&mut self, a: &PyTracedTensor, b: &PyTracedTensor) -> PyResult<PyTracedTensor> {
        Ok(PyTracedTensor {
            inner: self.tracer_mut()?.sub(&a.inner, &b.inner).map_err(graph_err)?,
        })
    }

    fn mul(&mut self, a: &PyTracedTensor, b: &PyTracedTensor) -> PyResult<PyTracedTensor> {
        Ok(PyTracedTensor {
            inner: self.tracer_mut()?.mul(&a.inner, &b.inner).map_err(graph_err)?,
        })
    }

    fn relu(&mut self, x: &PyTracedTensor) -> PyResult<PyTracedTensor> {
        Ok(PyTracedTensor {
            inner: self.tracer_mut()?.relu(&x.inner).map_err(graph_err)?,
        })
    }

    fn gelu(&mut self, x: &PyTracedTensor) -> PyResult<PyTracedTensor> {
        Ok(PyTracedTensor {
            inner: self.tracer_mut()?.gelu(&x.inner).map_err(graph_err)?,
        })
    }

    fn silu(&mut self, x: &PyTracedTensor) -> PyResult<PyTracedTensor> {
        Ok(PyTracedTensor {
            inner: self.tracer_mut()?.silu(&x.inner).map_err(graph_err)?,
        })
    }

    #[pyo3(signature = (a, b, transpose_b=false))]
    fn matmul(&mut self, a: &PyTracedTensor, b: &PyTracedTensor, transpose_b: bool) -> PyResult<PyTracedTensor> {
        Ok(PyTracedTensor {
            inner: self.tracer_mut()?.matmul(&a.inner, &b.inner, transpose_b).map_err(graph_err)?,
        })
    }

    fn swiglu(&mut self, gate: &PyTracedTensor, up: &PyTracedTensor) -> PyResult<PyTracedTensor> {
        Ok(PyTracedTensor {
            inner: self.tracer_mut()?.swiglu(&gate.inner, &up.inner).map_err(graph_err)?,
        })
    }

    fn finish(&mut self, outputs: Vec<PyRef<'_, PyTracedTensor>>) -> PyResult<PyIrGraph> {
        let tr = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("GraphTracer already finalized"))?;
        let refs: Vec<&TracedTensor> = outputs.iter().map(|t| &t.inner).collect();
        let g = tr.finish(&refs).map_err(graph_err)?;
        Ok(PyIrGraph { inner: g })
    }
}

#[pyclass(name = "PointsToAliasDb")]
pub struct PyPointsToAliasDb {
    inner: PointsToAliasDb,
}

#[pymethods]
impl PyPointsToAliasDb {
    #[staticmethod]
    fn analyze(graph: &PyIrGraph, plan: &PyMemoryPlan) -> PyResult<Self> {
        let inner = PointsToAliasDb::analyze(&graph.inner, &plan.inner).map_err(graph_err)?;
        Ok(Self { inner })
    }

    fn verify_hazard_free(&self) -> PyResult<bool> {
        self.inner.verify_hazard_free().map_err(graph_err)?;
        Ok(true)
    }

    fn may_alias(&self, a: PyValueId, b: PyValueId) -> bool {
        self.inner.may_alias(a.inner, b.inner)
    }
}

#[pyclass(name = "SymbolicGuardCache")]
pub struct PySymbolicGuardCache {
    inner: SymbolicGuardCache,
}

#[pymethods]
impl PySymbolicGuardCache {
    #[new]
    fn new() -> Self {
        Self { inner: SymbolicGuardCache::new() }
    }

    #[getter]
    fn hits(&self) -> u64 { self.inner.hits() }
    #[getter]
    fn misses(&self) -> u64 { self.inner.misses() }
    fn __len__(&self) -> usize { self.inner.len() }
    fn is_empty(&self) -> bool { self.inner.is_empty() }
    fn invalidate_precision_epoch(&self, old_epoch: u64) -> usize {
        self.inner.invalidate_precision_epoch(old_epoch)
    }
    fn invalidate_adapter(&self, adapter_tag: u64) -> usize {
        self.inner.invalidate_adapter(adapter_tag)
    }
}

#[pyfunction]
fn save_aot_container<'py>(py: Python<'py>, graph: &PyIrGraph) -> PyResult<Bound<'py, PyBytes>> {
    let ctx = cpu_ctx()?;
    let bytes = SynopModelContainer::save_bytes(&graph.inner, &ctx).map_err(graph_err)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
fn load_aot_container(raw: &[u8]) -> PyResult<PyIrGraph> {
    let ctx = cpu_ctx()?;
    let g = SynopModelContainer::load_bytes(raw, &ctx).map_err(graph_err)?;
    Ok(PyIrGraph { inner: g })
}

#[pyfunction]
#[pyo3(signature = (graph, pred_val, target_val, enable_checkpointing=false))]
fn build_mse_backward_graph(
    graph: &PyIrGraph,
    pred_val: PyValueId,
    target_val: PyValueId,
    enable_checkpointing: bool,
) -> PyResult<PyIrGraph> {
    let res: GradGraphResult = rust_build_mse_backward_graph(
        &graph.inner,
        pred_val.inner,
        target_val.inner,
        enable_checkpointing,
    )
    .map_err(graph_err)?;
    Ok(PyIrGraph { inner: res.graph })
}

#[pyfunction]
#[pyo3(signature = (graph, logits_val, targets_val, enable_checkpointing=false))]
fn build_ce_backward_graph(
    graph: &PyIrGraph,
    logits_val: PyValueId,
    targets_val: PyValueId,
    enable_checkpointing: bool,
) -> PyResult<PyIrGraph> {
    let res = rust_build_ce_backward_graph(
        &graph.inner,
        logits_val.inner,
        targets_val.inner,
        enable_checkpointing,
    )
    .map_err(graph_err)?;
    Ok(PyIrGraph { inner: res.graph })
}

#[pyfunction]
fn verify_spirv_binary(bytes: &[u8]) -> PyResult<usize> {
    rust_verify_spirv_binary(bytes).map_err(graph_err)
}

#[pyfunction]
fn resolve_graph_dispatch(device_kind: &str) -> PyResult<(String, String)> {
    let dk = match device_kind.to_ascii_lowercase().as_str() {
        "cpu" => synop_opschema::DeviceKind::CPU,
        "cuda" => synop_opschema::DeviceKind::CUDA,
        "metal" => synop_opschema::DeviceKind::METAL,
        "rocm" => synop_opschema::DeviceKind::ROCM,
        "vulkan" => synop_opschema::DeviceKind::VULKAN,
        "tpu" => synop_opschema::DeviceKind::TPU,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown DeviceKind '{other}'"
            )))
        }
    };
    let mode = rust_resolve_graph_dispatch_mode(dk).map_err(graph_err)?;
    let route = rust_resolve_graph_domain_route(dk).map_err(graph_err)?;
    let _ = (
        CodegenRegistry::global(),
        GraphBackendRegistry::global(),
        CpuJitKernelCache::global(),
    );
    let _: Option<(
        GuardKey7Layer,
        JitTier,
        SymbolicJitExecutor,
        CpuGraphBackend,
        CudaGraphBackend,
        ValueLiveInterval,
        EmittedKernelArtifact,
        Box<dyn GraphBackendCompiler>,
        Box<dyn RegionCodegenBackend>,
    )> = None;
    Ok((format!("{mode:?}"), format!("{route:?}")))
}

/// Wave 7 Batch 7C: Emit native x86_64 AVX2 machine code for a 1D fused elementwise add kernel (`emit_x86_64_avx2_kernel`).
#[pyfunction]
#[pyo3(signature = (total_elems=1024))]
fn emit_x86_64_avx2_add_kernel<'py>(
    py: Python<'py>,
    total_elems: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let region = FusedRegionIr {
        kind: FusedRegionKind::Elementwise1D { total_elems },
        external_inputs: vec![ValueId(0), ValueId(1)],
        input_broadcast_last_dim: vec![false, false],
        num_outputs: 1,
        num_vregs: 3,
        ops: vec![
            FusedMicroOp::LoadInput { dst: 0, in_idx: 0, broadcast_last_dim: false },
            FusedMicroOp::LoadInput { dst: 1, in_idx: 1, broadcast_last_dim: false },
            FusedMicroOp::Add { dst: 2, a: 0, b: 1 },
            FusedMicroOp::StoreOutput { out_idx: 0, src: 2 },
        ],
        fused_node_count: 1,
    };
    let bytes = rust_emit_x86_64_avx2_kernel(&region).map_err(graph_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Wave 7 Batch 7C: Inspect codegen attention mask predicates & default tile schedule (`AttentionMaskPredicate`, `TileScheduleSpec`).
#[pyfunction]
fn list_attention_mask_predicates<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let preds = [
        AttentionMaskPredicate::Causal,
        AttentionMaskPredicate::Bidirectional,
        AttentionMaskPredicate::SlidingWindow { window_size: 4096 },
        AttentionMaskPredicate::BlockDiffusion { block_size: 64 },
        AttentionMaskPredicate::HybridPrefixBidirectional { prefix_len: 128, block_len: 64 },
    ];
    let sched = TileScheduleSpec {
        block_threads: 256,
        vector_width: 8,
        unroll_factor: 4,
        tile_rows: 64,
        tile_cols: 64,
        use_shared_mem: true,
    };
    let d = PyDict::new(py);
    d.set_item(
        "predicates",
        preds.iter().map(|p| format!("{p:?}")).collect::<Vec<_>>(),
    )?;
    d.set_item("default_block_threads", sched.block_threads)?;
    d.set_item("default_vector_width", sched.vector_width)?;
    d.set_item("default_tile_rows", sched.tile_rows)?;
    d.set_item("default_tile_cols", sched.tile_cols)?;
    Ok(d)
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
