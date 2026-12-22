use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_compute::{AelifParams, DenseTensor};
use synop_nn::{
    AelifNeuron, AlifNeuron, BitPackedSpikeLinear, EpropLinear, GatV2Conv, GcnConv, GinConv,
    GraphBatch, GraphSageConv, GraphTransformerGpsBlock, IzhikevichNeuron, LifNeuron, PlifNeuron,
    SpikformerBlock, SpikformerConfig, SplitMix64, StdpSynapse,
};

use crate::python::{PyTensor, cpu_ctx};

use super::{compute_err, parse_reset_mode, parse_scatter_reduce, parse_surrogate};

// ============================================================================
// Graph Neural Networks (GNN)
// ============================================================================

#[pyclass(name = "GraphBatch")]
#[derive(Clone)]
pub struct PyGraphBatch { pub(super) inner: GraphBatch }

#[pymethods]
impl PyGraphBatch {
    #[new]
    #[pyo3(signature = (num_nodes, edge_src, edge_dst, node_graph_id=None, num_graphs=1))]
    fn new(
        num_nodes: usize,
        edge_src: Vec<usize>,
        edge_dst: Vec<usize>,
        node_graph_id: Option<Vec<usize>>,
        num_graphs: usize,
    ) -> Self {
        Self {
            inner: GraphBatch {
                num_nodes,
                edge_src,
                edge_dst,
                edge_attr: None,
                edge_type: None,
                node_graph_id: node_graph_id.unwrap_or_else(|| vec![0; num_nodes]),
                num_graphs: num_graphs.max(1),
            },
        }
    }
    #[getter]
    fn num_nodes(&self) -> usize { self.inner.num_nodes }
    #[getter]
    fn num_edges(&self) -> usize { self.inner.edge_src.len() }
}

#[pyclass(name = "GcnConv")]
pub struct PyGcnConv { inner: GcnConv }

#[pymethods]
impl PyGcnConv {
    #[new]
    #[pyo3(signature = (in_features, out_features, seed=42))]
    fn new(in_features: usize, out_features: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: GcnConv::new(&ctx, in_features, out_features, &mut rng).map_err(compute_err)? })
    }
    fn forward(
        &self,
        x: &PyTensor,
        edge_src: &PyTensor,
        edge_dst: &PyTensor,
        edge_weight: &PyTensor,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward_infer(&ctx, &x.inner, &edge_src.inner, &edge_dst.inner, &edge_weight.inner)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "GatV2Conv")]
pub struct PyGatV2Conv { inner: GatV2Conv }

#[pymethods]
impl PyGatV2Conv {
    #[new]
    #[pyo3(signature = (in_dim, out_head_dim, num_heads, neg_slope=0.2, seed=42))]
    fn new(in_dim: usize, out_head_dim: usize, num_heads: usize, neg_slope: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GatV2Conv::new(&ctx, in_dim, out_head_dim, num_heads, neg_slope, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "GraphSageConv")]
pub struct PyGraphSageConv { inner: GraphSageConv }

#[pymethods]
impl PyGraphSageConv {
    #[new]
    #[pyo3(signature = (in_dim, out_dim, agg="mean", l2_normalize=true, seed=42))]
    fn new(in_dim: usize, out_dim: usize, agg: &str, l2_normalize: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GraphSageConv::new(&ctx, in_dim, out_dim, parse_scatter_reduce(agg)?, l2_normalize, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "GinConv")]
pub struct PyGinConv { inner: GinConv }

#[pymethods]
impl PyGinConv {
    #[new]
    #[pyo3(signature = (in_dim, hidden_dim, out_dim, init_eps=0.0, seed=42))]
    fn new(in_dim: usize, hidden_dim: usize, out_dim: usize, init_eps: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GinConv::new(&ctx, in_dim, hidden_dim, out_dim, init_eps, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "GraphTransformerGpsBlock")]
pub struct PyGraphTransformerGpsBlock { inner: GraphTransformerGpsBlock }

#[pymethods]
impl PyGraphTransformerGpsBlock {
    #[new]
    #[pyo3(signature = (hidden_size, num_heads, ffn_hidden=None, seed=42))]
    fn new(hidden_size: usize, num_heads: usize, ffn_hidden: Option<usize>, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GraphTransformerGpsBlock::new(
                &ctx, hidden_size, num_heads, ffn_hidden.unwrap_or(hidden_size * 2), &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_graph(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

// ============================================================================
// Neuromorphic SNN Suite
// ============================================================================

#[pyclass(name = "LifNeuron", frozen)]
pub struct PyLifNeuron { inner: LifNeuron }

#[pymethods]
impl PyLifNeuron {
    #[new]
    #[pyo3(signature = (beta=0.9, threshold=1.0, surrogate_alpha=2.0))]
    fn new(beta: f32, threshold: f32, surrogate_alpha: f32) -> Self {
        Self { inner: LifNeuron { beta, threshold, surrogate_alpha } }
    }
    fn step(&self, x: &PyTensor, v_prev: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (sp, vn) = self.inner.step_infer(&ctx, &x.inner, &v_prev.inner).map_err(compute_err)?;
        Ok((PyTensor { inner: sp }, PyTensor { inner: vn }))
    }
}

#[pyclass(name = "PlifNeuron")]
pub struct PyPlifNeuron { inner: PlifNeuron }

#[pymethods]
impl PyPlifNeuron {
    #[new]
    #[pyo3(signature = (num_neurons, init_beta=0.9, threshold=1.0, surrogate="fast_sigmoid", surrogate_alpha=4.0, reset_mode="soft"))]
    fn new(
        num_neurons: usize,
        init_beta: f32,
        threshold: f32,
        surrogate: &str,
        surrogate_alpha: f32,
        reset_mode: &str,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: PlifNeuron::new(
                &ctx, num_neurons, init_beta, threshold, parse_surrogate(surrogate)?,
                surrogate_alpha, parse_reset_mode(reset_mode)?,
            )
            .map_err(compute_err)?,
        })
    }
    fn effective_betas(&self) -> PyResult<Vec<f32>> {
        let ctx = cpu_ctx()?;
        self.inner.effective_betas(&ctx).map_err(compute_err)
    }
    fn step(&self, x: &PyTensor, v_prev: &PyTensor) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (s, vn, vp) = self.inner.step(&ctx, &x.inner, &v_prev.inner).map_err(compute_err)?;
        Ok((PyTensor { inner: s }, PyTensor { inner: vn }, PyTensor { inner: vp }))
    }
    fn forward_sequence(&self, inputs: Vec<PyRef<'_, PyTensor>>) -> PyResult<(Vec<PyTensor>, PyTensor)> {
        let ctx = cpu_ctx()?;
        let owned: Vec<DenseTensor> = inputs.iter().map(|t| t.inner.clone()).collect();
        let (spikes, final_v, _, _) = self.inner.forward_sequence(&ctx, &owned).map_err(compute_err)?;
        Ok((
            spikes.into_iter().map(|inner| PyTensor { inner }).collect(),
            PyTensor { inner: final_v },
        ))
    }
}

#[pyclass(name = "AlifNeuron", frozen)]
pub struct PyAlifNeuron { inner: AlifNeuron }

#[pymethods]
impl PyAlifNeuron {
    #[new]
    #[pyo3(signature = (beta_mem=0.9, rho_adapt=0.95, base_threshold=1.0, beta_adapt=0.2, reset_mode="soft"))]
    fn new(
        beta_mem: f32,
        rho_adapt: f32,
        base_threshold: f32,
        beta_adapt: f32,
        reset_mode: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: AlifNeuron::new(
                beta_mem, rho_adapt, base_threshold, beta_adapt, parse_reset_mode(reset_mode)?,
            ),
        })
    }
    fn step(
        &self,
        x: &PyTensor,
        v_prev: &PyTensor,
        a_prev: &PyTensor,
    ) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (s, vn, an, th) = self
            .inner
            .step(&ctx, &x.inner, &v_prev.inner, &a_prev.inner)
            .map_err(compute_err)?;
        Ok((
            PyTensor { inner: s },
            PyTensor { inner: vn },
            PyTensor { inner: an },
            PyTensor { inner: th },
        ))
    }
}

#[pyclass(name = "AelifNeuron")]
pub struct PyAelifNeuron { inner: AelifNeuron }

#[pymethods]
impl PyAelifNeuron {
    #[new]
    #[pyo3(signature = (num_neurons, preset="regular_spiking", surrogate="fast_sigmoid", surrogate_alpha=4.0))]
    fn new(
        num_neurons: usize,
        preset: &str,
        surrogate: &str,
        surrogate_alpha: f32,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let p = match preset.to_ascii_lowercase().as_str() {
            "adapting" | "regular_spiking" | "rs" => AelifParams::adapting(),
            "bursting" => AelifParams::bursting(),
            "tonic" => AelifParams::tonic(),
            other => return Err(PyValueError::new_err(format!("unknown AELIF preset '{other}'"))),
        };
        Ok(Self {
            inner: AelifNeuron::new(&ctx, num_neurons, p, parse_surrogate(surrogate)?, surrogate_alpha)
                .map_err(compute_err)?,
        })
    }
    fn step(
        &self,
        current: &PyTensor,
        v_prev: &PyTensor,
        w_prev: &PyTensor,
    ) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (s, vn, wn, vp) = self
            .inner
            .step(&ctx, &current.inner, &v_prev.inner, &w_prev.inner)
            .map_err(compute_err)?;
        Ok((
            PyTensor { inner: s },
            PyTensor { inner: vn },
            PyTensor { inner: wn },
            PyTensor { inner: vp },
        ))
    }
}

#[pyclass(name = "IzhikevichNeuron", frozen)]
pub struct PyIzhikevichNeuron { inner: IzhikevichNeuron }

#[pymethods]
impl PyIzhikevichNeuron {
    #[staticmethod]
    fn regular_spiking() -> Self { Self { inner: IzhikevichNeuron::regular_spiking() } }
    #[staticmethod]
    fn fast_spiking() -> Self { Self { inner: IzhikevichNeuron::fast_spiking() } }
    #[staticmethod]
    fn chattering() -> Self { Self { inner: IzhikevichNeuron::chattering() } }
    fn init_state(&self, n: usize) -> (Vec<f32>, Vec<f32>) { self.inner.init_state(n) }
    fn step(&self, i_ext: Vec<f32>, mut v: Vec<f32>, mut u: Vec<f32>) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let sp = self.inner.step(&i_ext, &mut v, &mut u).map_err(compute_err)?;
        Ok((sp, v, u))
    }
}

#[pyclass(name = "SpikformerBlock")]
pub struct PySpikformerBlock { inner: SpikformerBlock }

#[pymethods]
impl PySpikformerBlock {
    #[new]
    #[pyo3(signature = (hidden_size, num_heads, ffn_hidden=None, num_timesteps=4, beta=0.9, threshold=1.0, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        hidden_size: usize,
        num_heads: usize,
        ffn_hidden: Option<usize>,
        num_timesteps: usize,
        beta: f32,
        threshold: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = SpikformerConfig {
            hidden_size,
            num_heads,
            ffn_hidden: ffn_hidden.unwrap_or(hidden_size * 2),
            num_timesteps,
            beta,
            threshold,
        };
        Ok(Self { inner: SpikformerBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "BitPackedSpikeLinear")]
pub struct PyBitPackedSpikeLinear { inner: BitPackedSpikeLinear }

#[pymethods]
impl PyBitPackedSpikeLinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, bias=true, seed=42))]
    fn new(in_features: usize, out_features: usize, bias: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: BitPackedSpikeLinear::new(&ctx, in_features, out_features, bias, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward_events(&self, spikes: &PyTensor) -> PyResult<(PyTensor, usize, f32)> {
        let ctx = cpu_ctx()?;
        let (y, active, density) = self.inner.forward_events(&ctx, &spikes.inner).map_err(compute_err)?;
        Ok((PyTensor { inner: y }, active, density))
    }
}

#[pyclass(name = "EpropLinear")]
pub struct PyEpropLinear { inner: EpropLinear }

#[pymethods]
impl PyEpropLinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, beta_mem=0.9, threshold=1.0, seed=42))]
    fn new(in_features: usize, out_features: usize, beta_mem: f32, threshold: f32, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        Self { inner: EpropLinear::new(in_features, out_features, beta_mem, threshold, &mut rng) }
    }
    #[pyo3(signature = (x_pre, learning_signal=None))]
    fn step_and_accumulate(&mut self, x_pre: Vec<f32>, learning_signal: Option<Vec<f32>>) -> PyResult<Vec<f32>> {
        self.inner
            .step_and_accumulate(&x_pre, learning_signal.as_deref())
            .map_err(compute_err)
    }
}

#[pyclass(name = "StdpSynapse")]
pub struct PyStdpSynapse { inner: StdpSynapse }

#[pymethods]
impl PyStdpSynapse {
    #[new]
    #[pyo3(signature = (in_features, out_features, init_weight=0.5, decay_pre=0.9, decay_post=0.9, a_plus=0.01, a_minus=0.01))]
    fn new(
        in_features: usize,
        out_features: usize,
        init_weight: f32,
        decay_pre: f32,
        decay_post: f32,
        a_plus: f32,
        a_minus: f32,
    ) -> Self {
        Self {
            inner: StdpSynapse::new(
                in_features, out_features, init_weight, decay_pre, decay_post, a_plus, a_minus,
            ),
        }
    }
    fn update(&mut self, s_pre: Vec<f32>, s_post: Vec<f32>) -> PyResult<()> {
        self.inner.update(&s_pre, &s_post).map_err(compute_err)
    }
    #[getter]
    fn weight(&self) -> Vec<f32> { self.inner.weight.clone() }
}
