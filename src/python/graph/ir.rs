//! Submodule `graph::ir` (split verbatim from `graph.rs`).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_graph::{
    CompiledJitKernelInfo,
    FusionPolicy,
    GraphBuilder,
    GraphExecutor,
    IrGraph,
    IrNode,
    IrOp,
    MemoryPlan,
    MemoryPlanner,
    PassReport,
    SlotSpec,
    StorageLoc,
    ValueId,
    ValueMeta,
    cse_pass as rust_cse_pass,
    dce_pass as rust_dce_pass,
    optimize_graph as rust_optimize_graph,
    optimize_graph_general as rust_optimize_graph_general,
};

use crate::python::PyTensor;
use crate::python::foundation::PyDType;

use super::{graph_err, parse_act};

/// SSA Value handle inside a `GraphBuilder`.
#[pyclass(name = "ValueId", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyValueId {
    pub(super) inner: ValueId,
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
    pub(super) inner: IrGraph,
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
    pub(super) inner: MemoryPlan,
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
    #[pyo3(signature = (graph, optimize=true, jit=false, device=None))]
    fn compile(
        graph: &PyIrGraph,
        optimize: bool,
        jit: bool,
        device: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let ctx = crate::python::ctx_for_py_device(device)?;
        let exec = if jit {
            GraphExecutor::compile_jit(ctx, graph.inner.clone(), FusionPolicy::default())
                .map_err(graph_err)?
        } else {
            GraphExecutor::compile(ctx, graph.inner.clone(), optimize).map_err(graph_err)?
        };
        Ok(Self { inner: exec })
    }

    #[getter]
    fn device_kind(&self) -> String {
        format!("{:?}", self.inner.device_kind())
    }

    #[getter]
    fn supports_graph_capture(&self) -> bool {
        self.inner.supports_graph_capture()
    }

    fn capture_graph(&mut self) -> PyResult<()> {
        self.inner.capture_graph().map_err(graph_err)
    }

    fn replay_graph(&self) -> PyResult<()> {
        self.inner.replay_graph().map_err(graph_err)
    }

    fn capture_cuda_graph(&mut self) -> PyResult<()> {
        self.inner.capture_graph().map_err(graph_err)
    }

    fn replay_cuda_graph(&self) -> PyResult<()> {
        self.inner.replay_graph().map_err(graph_err)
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
pub(super) fn cse_pass(graph: &PyIrGraph) -> (PyIrGraph, usize) {
    let mut g = graph.inner.clone();
    let n = rust_cse_pass(&mut g);
    (PyIrGraph { inner: g }, n)
}

#[pyfunction]
pub(super) fn dce_pass(graph: &PyIrGraph) -> (PyIrGraph, usize) {
    let mut g = graph.inner.clone();
    let n = rust_dce_pass(&mut g);
    (PyIrGraph { inner: g }, n)
}

#[pyfunction]
pub(super) fn optimize_graph(graph: &PyIrGraph) -> (PyIrGraph, PyPassReport) {
    let mut g = graph.inner.clone();
    let rep = rust_optimize_graph(&mut g);
    (PyIrGraph { inner: g }, PyPassReport { inner: rep })
}

#[pyfunction]
pub(super) fn optimize_graph_general(graph: &PyIrGraph) -> (PyIrGraph, PyPassReport) {
    let mut g = graph.inner.clone();
    let rep = rust_optimize_graph_general(&mut g, FusionPolicy::default());
    (PyIrGraph { inner: g }, PyPassReport { inner: rep })
}
