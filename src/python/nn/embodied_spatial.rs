use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_compute::{AelifParams, DenseTensor};
use synop_nn::{
    ActionConditionedDynamics, ActionConditionedDynamicsConfig, ActionHeadMode,
    ActionSafetyConfig, AelifSpikingBlock, AttentionResidualConnection, ContinuousActionHead,
    DeformConv2d, DynamicChunkRouter, EquivariantTpLayer, GatedResidualConnection,
    GlobalGraphPool, HardwareAwareConfidenceScheduler, HyperConnection, MpnnEdgeConv,
    MultiHeadNgramHasher, NoopParamOverlay, RGcnConv, ResidualConnection, ResidualStreamState,
    SpectralConv1d, SpectralConv2d, SplitMix64, UnaryModule, VerificationLengthScheduler,
};

use crate::python::{PyTensor, cpu_ctx};

use super::{compute_err, parse_scatter_reduce};
use super::gnn_snn::PyGraphBatch;

// ============================================================================
// Embodied / Physical World Models
// ============================================================================

#[pyclass(name = "ActionConditionedDynamics")]
pub struct PyActionConditionedDynamics { inner: ActionConditionedDynamics }

#[pymethods]
impl PyActionConditionedDynamics {
    #[new]
    #[pyo3(signature = (d_latent, d_action, d_cond, n_heads, d_ff=None, with_reward_head=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_latent: usize,
        d_action: usize,
        d_cond: usize,
        n_heads: usize,
        d_ff: Option<usize>,
        with_reward_head: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = ActionConditionedDynamicsConfig {
            d_latent,
            d_action,
            d_cond,
            n_heads,
            d_ff: d_ff.unwrap_or(d_latent * 2),
            with_reward_head,
            norm_eps: 1e-5,
        };
        Ok(Self { inner: ActionConditionedDynamics::new(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }
    fn step_dynamics(&self, latent: &PyTensor, action: &PyTensor) -> PyResult<(PyTensor, Option<PyTensor>)> {
        let ctx = cpu_ctx()?;
        let (next_z, rew) = self
            .inner
            .step_dynamics_with_overlay(&ctx, &latent.inner, &action.inner, None, None, None, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: next_z }, rew.map(|inner| PyTensor { inner })))
    }
}

#[pyclass(name = "ContinuousActionHead")]
pub struct PyContinuousActionHead { inner: ContinuousActionHead }

#[pymethods]
impl PyContinuousActionHead {
    #[new]
    #[pyo3(signature = (d_cond, d_hidden, horizon, action_dim, mode="direct", limit=1.0, max_delta=None, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_cond: usize,
        d_hidden: usize,
        horizon: usize,
        action_dim: usize,
        mode: &str,
        limit: f32,
        max_delta: Option<f32>,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let m = match mode.to_ascii_lowercase().as_str() {
            "direct" | "direct_regression" => ActionHeadMode::DirectRegression,
            "flow" | "flow_velocity" => ActionHeadMode::FlowVelocity,
            other => return Err(PyValueError::new_err(format!("unknown action mode '{other}'"))),
        };
        let safety = ActionSafetyConfig::symmetric(action_dim, limit, max_delta).map_err(compute_err)?;
        Ok(Self {
            inner: ContinuousActionHead::new(&ctx, d_cond, d_hidden, horizon, action_dim, m, safety, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, cond: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward_action_with_overlay(&ctx, &cond.inner, None, None, None, "", &NoopParamOverlay)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "DeformConv2d")]
pub struct PyDeformConv2d { inner: DeformConv2d }

#[pymethods]
impl PyDeformConv2d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1], seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: DeformConv2d::new(&ctx, in_channels, out_channels, kernel_size, stride, padding, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "SpectralConv1d")]
pub struct PySpectralConv1d { inner: SpectralConv1d }

#[pymethods]
impl PySpectralConv1d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, modes, seed=42))]
    fn new(in_channels: usize, out_channels: usize, modes: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SpectralConv1d::new(&ctx, in_channels, out_channels, modes, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "SpectralConv2d")]
pub struct PySpectralConv2d { inner: SpectralConv2d }

#[pymethods]
impl PySpectralConv2d {
    #[new]
    #[pyo3(signature = (c_in, c_out, modes_h, modes_w, seed=42))]
    fn new(c_in: usize, c_out: usize, modes_h: usize, modes_w: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SpectralConv2d::new(&ctx, c_in, c_out, modes_h, modes_w, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "EquivariantTpLayer")]
pub struct PyEquivariantTpLayer { inner: EquivariantTpLayer }

#[pymethods]
impl PyEquivariantTpLayer {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, seed=42))]
    fn new(in_channels: usize, out_channels: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: EquivariantTpLayer::new(&ctx, in_channels, out_channels, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, coords: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward_infer(&ctx, &x.inner, &coords.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "AelifSpikingBlock")]
pub struct PyAelifSpikingBlock { inner: AelifSpikingBlock }

#[pymethods]
impl PyAelifSpikingBlock {
    #[new]
    #[pyo3(signature = (hidden_dim, time_steps=4, preset="adapting", seed=42))]
    fn new(hidden_dim: usize, time_steps: usize, preset: &str, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let p = match preset.to_ascii_lowercase().as_str() {
            "adapting" | "rs" => AelifParams::adapting(),
            "bursting" => AelifParams::bursting(),
            "tonic" => AelifParams::tonic(),
            other => return Err(PyValueError::new_err(format!("unknown AELIF preset '{other}'"))),
        };
        Ok(Self {
            inner: AelifSpikingBlock::new(&ctx, hidden_dim, time_steps, p, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "MpnnEdgeConv")]
pub struct PyMpnnEdgeConv { inner: MpnnEdgeConv }

#[pymethods]
impl PyMpnnEdgeConv {
    #[new]
    #[pyo3(signature = (node_dim, edge_dim, out_dim, seed=42))]
    fn new(node_dim: usize, edge_dim: usize, out_dim: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: MpnnEdgeConv::new(&ctx, node_dim, edge_dim, out_dim, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "RGcnConv")]
pub struct PyRGcnConv { inner: RGcnConv }

#[pymethods]
impl PyRGcnConv {
    #[new]
    #[pyo3(signature = (in_dim, out_dim, num_relations, num_bases=2, seed=42))]
    fn new(in_dim: usize, out_dim: usize, num_relations: usize, num_bases: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: RGcnConv::new(&ctx, in_dim, out_dim, num_relations, num_bases, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "GlobalGraphPool", frozen)]
pub struct PyGlobalGraphPool { inner: GlobalGraphPool }

#[pymethods]
impl PyGlobalGraphPool {
    #[new]
    #[pyo3(signature = (op="mean"))]
    fn new(op: &str) -> PyResult<Self> {
        Ok(Self { inner: GlobalGraphPool::new(parse_scatter_reduce(op)?) })
    }
    fn forward(&self, node_features: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &node_features.inner, &graph.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "MultiHeadNgramHasher", frozen)]
pub struct PyMultiHeadNgramHasher { inner: MultiHeadNgramHasher }

#[pymethods]
impl PyMultiHeadNgramHasher {
    #[new]
    #[pyo3(signature = (ngram_orders=vec![2, 3], heads_per_order=2, base_buckets=128))]
    fn new(ngram_orders: Vec<usize>, heads_per_order: usize, base_buckets: usize) -> PyResult<Self> {
        Ok(Self {
            inner: MultiHeadNgramHasher::new(ngram_orders, heads_per_order, base_buckets)
                .map_err(compute_err)?,
        })
    }
    #[getter]
    fn num_total_heads(&self) -> usize { self.inner.num_total_heads() }
    #[getter]
    fn total_entries(&self) -> usize { self.inner.total_entries() }
    fn hash_sequence(&self, canonical_ids: Vec<u32>) -> Vec<i32> {
        self.inner.hash_sequence(&canonical_ids)
    }
}

#[pyclass(name = "DynamicChunkRouter")]
pub struct PyDynamicChunkRouter { inner: DynamicChunkRouter }

#[pymethods]
impl PyDynamicChunkRouter {
    #[new]
    #[pyo3(signature = (d_byte, threshold=0.5, seed=42))]
    fn new(d_byte: usize, threshold: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: DynamicChunkRouter::new(&ctx, d_byte, threshold, &mut rng).map_err(compute_err)? })
    }
    fn route(&self, h: &PyTensor) -> PyResult<(Vec<f32>, Vec<bool>)> {
        let ctx = cpu_ctx()?;
        self.inner.route(&ctx, &h.inner, "", &NoopParamOverlay).map_err(compute_err)
    }
}

#[pyclass(name = "HardwareAwareConfidenceScheduler", frozen)]
pub struct PyHardwareAwareConfidenceScheduler { inner: HardwareAwareConfidenceScheduler }

#[pymethods]
impl PyHardwareAwareConfidenceScheduler {
    #[new]
    #[pyo3(signature = (min_len=1, max_len=16, survival_stop_threshold=0.25))]
    fn new(min_len: usize, max_len: usize, survival_stop_threshold: f32) -> Self {
        let mut inner = HardwareAwareConfidenceScheduler::default();
        inner.min_len = min_len;
        inner.max_len = max_len;
        inner.survival_stop_threshold = survival_stop_threshold;
        Self { inner }
    }
    fn should_stop_drafting(&self, step_confidences: Vec<f32>) -> bool {
        self.inner.should_stop_drafting(&step_confidences)
    }
    fn choose_verify_length(&self, step_confidences: Vec<f32>) -> usize {
        self.inner.choose_verify_length(&step_confidences)
    }
}

#[pyclass(name = "HyperConnection")]
pub struct PyHyperConnection { inner: HyperConnection }

#[pymethods]
impl PyHyperConnection {
    #[new]
    #[pyo3(signature = (num_branches=4, seed=42))]
    fn new(num_branches: usize, seed: u64) -> PyResult<Self> {
        Ok(Self { inner: HyperConnection::new(num_branches, seed).map_err(compute_err)? })
    }
    #[getter]
    fn connection_name(&self) -> &'static str { self.inner.connection_name() }
    #[getter]
    fn num_branches(&self) -> usize { self.inner.num_branches() }
    fn apply_step(&self, x: &PyTensor, sublayer_out: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let st = ResidualStreamState::init_multi_branch(&ctx, &x.inner, self.inner.num_branches())
            .map_err(compute_err)?;
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, &sublayer_out.inner)
            .map_err(compute_err)?;
        let out = self.inner.collapse_to_single(&ctx, &merged).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "GatedResidualConnection")]
pub struct PyGatedResidualConnection { inner: GatedResidualConnection }

#[pymethods]
impl PyGatedResidualConnection {
    #[new]
    #[pyo3(signature = (d_model, num_branches=4, seed=42))]
    fn new(d_model: usize, num_branches: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: GatedResidualConnection::new(&ctx, d_model, num_branches, seed).map_err(compute_err)? })
    }
    #[getter]
    fn connection_name(&self) -> &'static str { self.inner.connection_name() }
    #[getter]
    fn num_branches(&self) -> usize { self.inner.num_branches() }
    fn apply_step(&self, x: &PyTensor, sublayer_out: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let st = ResidualStreamState::init_multi_branch(&ctx, &x.inner, self.inner.num_branches())
            .map_err(compute_err)?;
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, &sublayer_out.inner)
            .map_err(compute_err)?;
        let out = self.inner.collapse_to_single(&ctx, &merged).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "AttentionResidualConnection", frozen)]
pub struct PyAttentionResidualConnection { inner: AttentionResidualConnection }

#[pymethods]
impl PyAttentionResidualConnection {
    #[staticmethod]
    #[pyo3(signature = (d_model, seed=42))]
    fn full_attn_res(d_model: usize, seed: u64) -> Self {
        Self { inner: AttentionResidualConnection::full_attn_res(d_model, seed) }
    }
    #[staticmethod]
    #[pyo3(signature = (d_model, seed=42))]
    fn block_attn_res(d_model: usize, seed: u64) -> Self {
        Self { inner: AttentionResidualConnection::block_attn_res(d_model, seed) }
    }
    #[getter]
    fn connection_name(&self) -> &'static str { self.inner.connection_name() }
    fn attend_over_depth(&self, candidates: Vec<PyRef<'_, PyTensor>>) -> PyResult<(PyTensor, Vec<f32>)> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = candidates.iter().map(|t| &t.inner).collect();
        let (out, weights) = self.inner.attend_over_depth(&ctx, &refs).map_err(compute_err)?;
        Ok((PyTensor { inner: out }, weights))
    }
}
