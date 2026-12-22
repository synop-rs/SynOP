use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::{QuantizedTensorQ4_0, VoxelRulebook};
use synop_nn::{
    AuxLossFreeBiasState, AvgPoolCompressor, DataLoader, DataLoaderCursor, Dataset,
    FpsL2KMeansCompressor, GruCell, HeavyKvCompressor, IdentityCompressor, IdentityProjector,
    InputInjectionMode, KvSequenceCompressor, LatentBottleneckProjector, LoopedTransformerBlock,
    LoopedTransformerConfig, LstmCell, MoeLayer, MoeTokenProjector, NoopParamOverlay,
    QuantizedLinearQ4_0, RandomSampler, ResidualConnection, ResidualStreamState,
    RunningNormStats, Sampler, SequenceMixer, SequentialSampler, SharedExpertBranch,
    SoftmaxPoolCompressor, SplitMix64, StandardResidual, SubmanifoldSparseConv3d, SwiGluExpert,
    SwiGluExpertBank, TensorDataset, TensorPacket, UniversalAttention,
    UniversalAttentionConfig, WeightedRandomSampler, join_param_path as rust_join_param_path,
};

use crate::python::{PyTensor, cpu_ctx};
use crate::python::autograd::{PyTape, PyTrackedTensor};

use super::compute_err;

// ============================================================================
// Wave 5 Batch 5A: RNNs, LoopedTransformer, Q4_0 Linear, MoE/KV Components, DataLoader
// ============================================================================

#[pyfunction]
pub(super) fn join_param_path(prefix: &str, name: &str) -> String {
    rust_join_param_path(prefix, name)
}

#[pyclass(name = "GruCell")]
pub struct PyGruCell {
    inner: GruCell,
}

#[pymethods]
impl PyGruCell {
    #[new]
    #[pyo3(signature = (input_size, hidden_size, seed=42))]
    fn new(input_size: usize, hidden_size: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GruCell::new(&ctx, input_size, hidden_size, &mut rng).map_err(compute_err)?,
        })
    }

    #[getter]
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size
    }

    fn unroll_train(
        &self,
        tape: &mut PyTape,
        xs: Vec<PyRef<'_, PyTrackedTensor>>,
        h0: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let x_vec: Vec<_> = xs.iter().map(|t| t.inner.clone()).collect();
        let mut leaves = Vec::new();
        let out = self
            .inner
            .unroll_train(&mut tape.inner, &x_vec, &h0.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: out },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }
}

#[pyclass(name = "LstmCell")]
pub struct PyLstmCell {
    inner: LstmCell,
}

#[pymethods]
impl PyLstmCell {
    #[new]
    #[pyo3(signature = (input_size, hidden_size, seed=42))]
    fn new(input_size: usize, hidden_size: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: LstmCell::new(&ctx, input_size, hidden_size, &mut rng).map_err(compute_err)?,
        })
    }

    #[getter]
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size
    }

    fn unroll_train(
        &self,
        tape: &mut PyTape,
        xs: Vec<PyRef<'_, PyTrackedTensor>>,
        h0: &PyTrackedTensor,
        c0: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let x_vec: Vec<_> = xs.iter().map(|t| t.inner.clone()).collect();
        let mut leaves = Vec::new();
        let (hn, cn) = self
            .inner
            .unroll_train(&mut tape.inner, &x_vec, &h0.inner, &c0.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: hn },
            PyTrackedTensor { inner: cn },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }
}

#[pyclass(name = "LoopedTransformerBlock")]
pub struct PyLoopedTransformerBlock {
    inner: LoopedTransformerBlock,
}

#[pymethods]
impl PyLoopedTransformerBlock {
    #[new]
    #[pyo3(signature = (d_model, d_ff, num_heads=2, max_loops=4, min_loops=1, halting_threshold=None, injection_mode="additive", seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        d_ff: usize,
        num_heads: usize,
        max_loops: usize,
        min_loops: usize,
        halting_threshold: Option<f32>,
        injection_mode: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inj = match injection_mode.to_ascii_lowercase().as_str() {
            "none" => InputInjectionMode::None,
            "additive" => InputInjectionMode::Additive,
            "gated" => InputInjectionMode::Gated,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown injection_mode '{other}' (expected none/additive/gated)"
                )))
            }
        };
        let cfg = LoopedTransformerConfig {
            d_model,
            d_ff,
            min_loops: min_loops.max(1),
            max_loops: max_loops.max(min_loops.max(1)),
            input_injection: inj,
            use_step_embedding: true,
            halting_threshold,
            norm_eps: 1e-5,
        };
        let attn_cfg = UniversalAttentionConfig::causal_gqa(d_model, num_heads, num_heads, 10000.0);
        let mixer: Arc<dyn SequenceMixer> = Arc::new(
            UniversalAttention::new_gqa(&ctx, &attn_cfg, &mut rng).map_err(compute_err)?,
        );
        let inner = LoopedTransformerBlock::new(&ctx, cfg, vec![mixer], &mut rng)
            .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (x, override_max_loops=None))]
    fn forward(&self, x: &PyTensor, override_max_loops: Option<usize>) -> PyResult<(PyTensor, usize)> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, x.inner.clone());
        let (out, loops) = self
            .inner
            .forward_looped_with_overlay(&ctx, &pkt, override_max_loops, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: out }, loops))
    }
}

#[pyclass(name = "QuantizedLinearQ4_0")]
pub struct PyQuantizedLinearQ4_0 {
    inner: QuantizedLinearQ4_0,
}

#[pymethods]
impl PyQuantizedLinearQ4_0 {
    #[staticmethod]
    fn from_f32_weights(weights: Vec<f32>, out_features: usize, in_features: usize) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let qt = QuantizedTensorQ4_0::quantize_from_f32(&ctx, out_features, in_features, &weights)
            .map_err(compute_err)?;
        Ok(Self {
            inner: QuantizedLinearQ4_0 { weight: qt },
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "SwiGluExpert")]
pub struct PySwiGluExpert {
    inner: SwiGluExpert,
}

#[pymethods]
impl PySwiGluExpert {
    #[new]
    #[pyo3(signature = (d_io, d_ffn, seed=42))]
    fn new(d_io: usize, d_ffn: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SwiGluExpert::new(&ctx, d_io, d_ffn, &mut rng).map_err(compute_err)?,
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "LatentBottleneckProjector")]
pub struct PyLatentBottleneckProjector {
    inner: LatentBottleneckProjector,
}

#[pymethods]
impl PyLatentBottleneckProjector {
    #[new]
    #[pyo3(signature = (d_model, d_latent, use_latent_norm=true, seed=42))]
    fn new(d_model: usize, d_latent: usize, use_latent_norm: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: LatentBottleneckProjector::new(&ctx, d_model, d_latent, use_latent_norm, seed)
                .map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> f32 {
        self.inner.compression_ratio()
    }

    fn compress(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress(&ctx, &x.inner).map_err(compute_err)?,
        })
    }

    fn expand(&self, z: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.expand(&ctx, &z.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "AuxLossFreeBiasState")]
pub struct PyAuxLossFreeBiasState {
    inner: AuxLossFreeBiasState,
}

#[pymethods]
impl PyAuxLossFreeBiasState {
    #[new]
    #[pyo3(signature = (num_experts, update_rate_gamma=0.001, bias_clamp=None))]
    fn new(num_experts: usize, update_rate_gamma: f32, bias_clamp: Option<f32>) -> Self {
        Self {
            inner: AuxLossFreeBiasState::new(num_experts, update_rate_gamma, bias_clamp),
        }
    }

    fn update_from_loads(&mut self, expert_loads: Vec<usize>) {
        self.inner.update_from_loads(&expert_loads);
    }

    #[getter]
    fn biases(&self) -> Vec<f32> {
        self.inner.expert_bias.clone()
    }
}

#[pyclass(name = "AvgPoolCompressor", frozen)]
pub struct PyAvgPoolCompressor {
    inner: AvgPoolCompressor,
}

#[pymethods]
impl PyAvgPoolCompressor {
    #[new]
    fn new(window: usize) -> PyResult<Self> {
        Ok(Self {
            inner: AvgPoolCompressor::new(window).map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> usize {
        self.inner.compression_ratio()
    }

    fn compress_keys(&self, keys: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress_keys(&ctx, &keys.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "SoftmaxPoolCompressor")]
pub struct PySoftmaxPoolCompressor {
    inner: SoftmaxPoolCompressor,
}

#[pymethods]
impl PySoftmaxPoolCompressor {
    #[new]
    #[pyo3(signature = (window, d_idx, seed=42))]
    fn new(window: usize, d_idx: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: SoftmaxPoolCompressor::new(&ctx, window, d_idx, seed).map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> usize {
        self.inner.compression_ratio()
    }

    fn compress_keys(&self, keys: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress_keys(&ctx, &keys.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "FpsL2KMeansCompressor", frozen)]
pub struct PyFpsL2KMeansCompressor {
    inner: FpsL2KMeansCompressor,
}

#[pymethods]
impl PyFpsL2KMeansCompressor {
    #[new]
    #[pyo3(signature = (block_tokens, centroids_per_block, iters=3))]
    fn new(block_tokens: usize, centroids_per_block: usize, iters: usize) -> PyResult<Self> {
        Ok(Self {
            inner: FpsL2KMeansCompressor::new(block_tokens, centroids_per_block, iters)
                .map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> usize {
        self.inner.compression_ratio()
    }

    fn compress_keys(&self, keys: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress_keys(&ctx, &keys.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "StandardResidual", frozen)]
pub struct PyStandardResidual {
    inner: StandardResidual,
}

#[pymethods]
impl PyStandardResidual {
    #[new]
    fn new() -> Self {
        let _ = IdentityCompressor;
        let _ = IdentityProjector::new(1);
        Self {
            inner: StandardResidual,
        }
    }

    #[getter]
    fn connection_name(&self) -> &'static str {
        self.inner.connection_name()
    }

    fn apply_step(&self, x: &PyTensor, sublayer_out: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let st = ResidualStreamState::single(x.inner.clone());
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, &sublayer_out.inner)
            .map_err(compute_err)?;
        Ok(PyTensor {
            inner: self.inner.collapse_to_single(&ctx, &merged).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "TensorDataset", frozen)]
pub struct PyTensorDataset {
    inner: Arc<TensorDataset>,
}

#[pymethods]
impl PyTensorDataset {
    #[new]
    fn new(features: Vec<f32>, targets: Vec<f32>, feat_dim: usize, tgt_dim: usize) -> PyResult<Self> {
        if feat_dim == 0 || tgt_dim == 0 || features.len() % feat_dim != 0 {
            return Err(PyValueError::new_err("invalid TensorDataset dimensions"));
        }
        let n = features.len() / feat_dim;
        if targets.len() != n * tgt_dim {
            return Err(PyValueError::new_err("targets length mismatch"));
        }
        Ok(Self {
            inner: Arc::new(TensorDataset::new(features, targets, feat_dim, tgt_dim)),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn get(&self, index: usize) -> PyResult<(Vec<f32>, Vec<f32>)> {
        if index >= self.inner.len() {
            return Err(PyValueError::new_err("dataset index out of range"));
        }
        Ok(self.inner.get(index))
    }
}

#[pyclass(name = "DataLoader")]
pub struct PyDataLoader {
    inner: DataLoader,
}

#[pymethods]
impl PyDataLoader {
    #[new]
    #[pyo3(signature = (dataset, batch_size, sampler="sequential", seed=42, weights=None, num_samples=None, drop_last=false, prefetch_factor=2))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        dataset: &PyTensorDataset,
        batch_size: usize,
        sampler: &str,
        seed: u64,
        weights: Option<Vec<f64>>,
        num_samples: Option<usize>,
        drop_last: bool,
        prefetch_factor: usize,
    ) -> PyResult<Self> {
        let samp: Arc<dyn Sampler> = match sampler.to_ascii_lowercase().as_str() {
            "sequential" => Arc::new(SequentialSampler),
            "random" | "shuffle" => Arc::new(RandomSampler { seed }),
            "weighted" => {
                let w = weights.ok_or_else(|| {
                    PyValueError::new_err("weights must be provided for sampler='weighted'")
                })?;
                let ns = num_samples.unwrap_or(w.len());
                Arc::new(WeightedRandomSampler {
                    weights: w,
                    num_samples: ns,
                    seed,
                })
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown sampler '{other}' (expected sequential/random/weighted)"
                )))
            }
        };
        let ds: Arc<dyn Dataset> = Arc::clone(&dataset.inner) as Arc<dyn Dataset>;
        Ok(Self {
            inner: DataLoader::new(ds, samp, batch_size, drop_last, prefetch_factor),
        })
    }

    #[pyo3(signature = (epoch=0, start_batch_idx=0))]
    fn collect_epoch<'py>(
        &self,
        py: Python<'py>,
        epoch: usize,
        start_batch_idx: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let iter = self.inner.iter_from(DataLoaderCursor {
            epoch,
            next_batch_idx: start_batch_idx,
        });
        let mut out = Vec::new();
        for b in iter {
            let d = PyDict::new(py);
            d.set_item("batch_idx", b.batch_idx)?;
            d.set_item("batch_size", b.batch_size)?;
            d.set_item("features", b.features)?;
            d.set_item("targets", b.targets)?;
            out.push(d);
        }
        Ok(out)
    }
}

#[pyclass(name = "VoxelRulebook")]
pub struct PyVoxelRulebook {
    inner: VoxelRulebook,
}

#[pymethods]
impl PyVoxelRulebook {
    #[staticmethod]
    fn build(coords: Vec<[i32; 4]>, kernel_size: [usize; 3]) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let inner = VoxelRulebook::build(&ctx, &coords, kernel_size).map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_active(&self) -> usize { self.inner.n_active }
    #[getter]
    fn total_rules(&self) -> usize { self.inner.total_rules }
}

#[pyclass(name = "SubmanifoldSparseConv3d")]
pub struct PySubmanifoldSparseConv3d {
    inner: SubmanifoldSparseConv3d,
}

#[pymethods]
impl PySubmanifoldSparseConv3d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size=[3, 3, 3], with_bias=true, seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        with_bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inner = SubmanifoldSparseConv3d::new(
            &ctx,
            in_channels,
            out_channels,
            kernel_size,
            with_bias,
            &mut rng,
        )
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    fn forward(&self, feats: &PyTensor, rulebook: &PyVoxelRulebook) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward_infer(&ctx, &feats.inner, &rulebook.inner)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "MoeLayer")]
pub struct PyMoeLayer {
    inner: MoeLayer,
}

#[pymethods]
impl PyMoeLayer {
    #[new]
    #[pyo3(signature = (d_model, d_ff, num_experts, seed=42))]
    fn new(d_model: usize, d_ff: usize, num_experts: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: MoeLayer::new(&ctx, d_model, d_ff, num_experts, &mut rng).map_err(compute_err)?,
        })
    }

    fn forward_train(
        &self,
        tape: &mut PyTape,
        x: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let mut leaves = Vec::new();
        let (out, probs) = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: out },
            PyTrackedTensor { inner: probs },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }
}

#[pyclass(name = "SharedExpertBranch")]
pub struct PySharedExpertBranch {
    inner: SharedExpertBranch,
}

#[pymethods]
impl PySharedExpertBranch {
    #[new]
    #[pyo3(signature = (num_shared, d_model, d_ffn_shared, with_sigmoid_gate=false, seed=42))]
    fn new(
        num_shared: usize,
        d_model: usize,
        d_ffn_shared: usize,
        with_sigmoid_gate: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let _ = SwiGluExpertBank::new(&ctx, 1, d_model, d_ffn_shared, seed);
        Ok(Self {
            inner: SharedExpertBranch::new(
                &ctx,
                num_shared,
                d_model,
                d_ffn_shared,
                with_sigmoid_gate,
                seed,
            )
            .map_err(compute_err)?,
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "HeavyKvCompressor", frozen)]
pub struct PyHeavyKvCompressor {
    inner: HeavyKvCompressor,
}

#[pymethods]
impl PyHeavyKvCompressor {
    #[new]
    #[pyo3(signature = (window, residual_blend=0.5))]
    fn new(window: usize, residual_blend: f32) -> PyResult<Self> {
        Ok(Self {
            inner: HeavyKvCompressor::new(window, residual_blend).map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> usize { self.inner.compression_ratio() }

    fn compress_keys(&self, keys: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress_keys(&ctx, &keys.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "RunningNormStats")]
pub struct PyRunningNormStats {
    inner: RunningNormStats,
}

#[pymethods]
impl PyRunningNormStats {
    #[new]
    fn new(num_features: usize) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: RunningNormStats::new(&ctx, num_features).map_err(compute_err)?,
        })
    }

    #[getter]
    fn running_mean(&self) -> PyTensor { PyTensor { inner: self.inner.running_mean.clone() } }
    #[getter]
    fn running_var(&self) -> PyTensor { PyTensor { inner: self.inner.running_var.clone() } }
}
