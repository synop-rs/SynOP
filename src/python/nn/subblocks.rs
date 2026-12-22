use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_nn::{
    AffinityKind, AttentionProjectionKind, BatchPrefetchIter, DiffusionStepOptions,
    DiscreteNoiseSchedule, DrafterKind, ExecMode, FlowChurnConfig, ForwardCtx,
    HNetRaggedBackbone, HybridSequenceBlock, LayerKvCache, Linear, LinearAttention,
    LinearAttentionConfig, LlamaBlock, LutTokenCanonicalizer, Module, MoeBalancePolicy,
    MoeDispatchPolicy, MoeExpert, MoeRoutingPlan, MoeRoutingTelemetry, MtpDepthHead,
    NoiseInjectionConfig, NoiseScheduleKind, NoopParamOverlay, PORT_AUX_KL_LOSS,
    PORT_LOOKAHEAD_HIDDEN, PORT_PRECOMPUTED_TOPK, PORT_SELECTED_TOPK, ParamOverlay,
    PortCrossFusionBlock, PortModule, PredictionType, QuantizedLlamaBlock,
    QuantizedLlamaForCausalLM, RemaskPolicy, ResidualBlock, RoutingSelection, SequenceMixer,
    SequenceMixerKind, SparseAttentionVariant, SplitMix64, TensorPacket, TiDarDualStepOutcome,
    TiDarJointLossReport, TokenCanonicalizer, TokenDropPolicy, UnaryModule, UnaryPortAdapter,
    UniversalMoeRouter, UnmaskStepOutcome, VarianceType,
};

use crate::python::{PyTensor, cpu_ctx};

use super::{compute_err, parse_linear_attn_variant};
use super::sequence::{PyKvCache, PyLlamaConfig};

// ============================================================================
// Wave 7 Batch 7C: Granular nn sub-blocks, routers, adapters & option structs
// ============================================================================

#[pyclass(name = "LlamaBlock")]
pub struct PyLlamaBlock {
    inner: LlamaBlock,
}

#[pymethods]
impl PyLlamaBlock {
    #[new]
    #[pyo3(signature = (cfg, seed=42))]
    fn new(cfg: &PyLlamaConfig, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: LlamaBlock::new(&ctx, &cfg.inner, &mut rng).map_err(compute_err)?,
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.forward_infer(&ctx, &x.inner, 0, None).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }

    fn num_params(&self) -> usize {
        let mut out = Vec::new();
        self.inner.append_named_params(0, &mut out);
        out.len()
    }
}

#[pyclass(name = "QuantizedLlamaForCausalLM")]
pub struct PyQuantizedLlamaForCausalLM {
    inner: QuantizedLlamaForCausalLM,
}

#[pymethods]
impl PyQuantizedLlamaForCausalLM {
    #[staticmethod]
    fn load_gguf_mmap(path: &str) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let inner = QuantizedLlamaForCausalLM::load_gguf_mmap(path, &ctx)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        Ok(Self { inner })
    }

    fn forward(&self, tokens: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.forward_infer(&ctx, &tokens.inner).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }

    fn prefill(&self, prompt: &PyTensor, cache: &mut PyKvCache) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .prefill(&ctx, &prompt.inner, &mut cache.inner)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }

    fn decode_step(&self, next_token_ids: &PyTensor, cache: &mut PyKvCache) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .decode_step(&ctx, &next_token_ids.inner, &mut cache.inner)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "HNetRaggedBackbone")]
pub struct PyHNetRaggedBackbone {
    inner: HNetRaggedBackbone,
}

#[pymethods]
impl PyHNetRaggedBackbone {
    #[new]
    #[pyo3(signature = (d_main, n_heads=2, n_kv_heads=2, d_ff=None, norm_eps=1e-5, seed=42))]
    fn new(
        d_main: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: Option<usize>,
        norm_eps: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let ff = d_ff.unwrap_or(d_main * 2);
        Ok(Self {
            inner: HNetRaggedBackbone::new(&ctx, d_main, n_heads, n_kv_heads, ff, norm_eps, &mut rng)
                .map_err(compute_err)?,
        })
    }

    fn forward_ragged(&self, packed: &PyTensor, cu_seqlens: Vec<i32>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let cu = synop_compute::i32_tensor_from_slice(&ctx, &[cu_seqlens.len() as i64], &cu_seqlens)
            .map_err(compute_err)?;
        let out = self
            .inner
            .forward_ragged(&ctx, &packed.inner, &cu, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "MtpDepthHead")]
pub struct PyMtpDepthHead {
    inner: MtpDepthHead,
}

#[pymethods]
impl PyMtpDepthHead {
    #[new]
    #[pyo3(signature = (d_model, seed=42))]
    fn new(d_model: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: MtpDepthHead::new(&ctx, d_model, seed).map_err(compute_err)?,
        })
    }

    fn step(&self, h_prev: &PyTensor, tok_emb: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .step(&ctx, &h_prev.inner, &tok_emb.inner, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "UniversalMoeRouter")]
pub struct PyUniversalMoeRouter {
    inner: UniversalMoeRouter,
}

#[pymethods]
impl PyUniversalMoeRouter {
    #[new]
    #[pyo3(signature = (d_model, num_experts, top_k=2, affinity="softmax", norm_topk_prob=true, routed_scaling_factor=1.0, bias_gamma=0.001, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        num_experts: usize,
        top_k: usize,
        affinity: &str,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        bias_gamma: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let aff = match affinity.to_ascii_lowercase().as_str() {
            "softmax" => AffinityKind::Softmax,
            "sigmoid" => AffinityKind::Sigmoid,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown affinity '{other}' (expected softmax/sigmoid)"
                )))
            }
        };
        let inner = UniversalMoeRouter::new(
            &ctx,
            d_model,
            num_experts,
            top_k,
            aff,
            RoutingSelection::StandardTopK,
            norm_topk_prob,
            routed_scaling_factor,
            MoeBalancePolicy::default(),
            MoeDispatchPolicy::Dropless,
            bias_gamma,
            seed,
        )
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (x, batch_size=1))]
    fn route<'py>(&self, py: Python<'py>, x: &PyTensor, batch_size: usize) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let n_tok = x.inner.dims()[0] as usize;
        let seq_len = (n_tok / batch_size.max(1)).max(1);
        let plan: MoeRoutingPlan = self
            .inner
            .route(&ctx, &x.inner, batch_size.max(1), seq_len)
            .map_err(compute_err)?;
        let telem: &MoeRoutingTelemetry = &plan.telemetry;
        let d = PyDict::new(py);
        d.set_item("num_tokens", plan.per_token_routes.len())?;
        d.set_item("top_k", self.inner.top_k)?;
        d.set_item("packed_src_tokens", plan.packed_src_tokens)?;
        d.set_item("packed_weights", plan.packed_weights)?;
        d.set_item("group_ends", plan.group_ends)?;
        d.set_item("expert_loads", telem.expert_loads.clone())?;
        d.set_item("load_cv", telem.load_cv)?;
        d.set_item("total_routed_assignments", telem.total_routed_assignments)?;
        d.set_item("dropped_assignments", telem.dropped_assignments)?;
        d.set_item("total_balance_loss", telem.total_balance_loss)?;
        Ok(d)
    }
}

#[pyclass(name = "HybridSequenceBlock")]
pub struct PyHybridSequenceBlock {
    inner: HybridSequenceBlock,
}

#[pymethods]
impl PyHybridSequenceBlock {
    #[new]
    #[pyo3(signature = (d_model, n_heads=2, d_ff=None, variant="gdn", norm_eps=1e-5, seed=42))]
    fn new(
        d_model: usize,
        n_heads: usize,
        d_ff: Option<usize>,
        variant: &str,
        norm_eps: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let var = parse_linear_attn_variant(variant)?;
        let cfg = LinearAttentionConfig::for_variant(var, d_model, n_heads);
        let mixer: Arc<dyn SequenceMixer> =
            Arc::new(LinearAttention::new(&ctx, &cfg, &mut rng).map_err(compute_err)?);
        let inner =
            HybridSequenceBlock::new(&ctx, mixer, d_ff.unwrap_or(d_model * 2), norm_eps, &mut rng)
                .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn mixer_kind(&self) -> String {
        let mk: SequenceMixerKind = self.inner.mixer_kind();
        format!("{mk:?}")
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, x.inner.clone());
        let out_pkt = self
            .inner
            .forward_ports(&ctx, &pkt)
            .map_err(compute_err)?;
        let out = out_pkt
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| PyRuntimeError::new_err("HybridSequenceBlock missing output port"))?;
        Ok(PyTensor { inner: out.clone() })
    }
}

#[pyclass(name = "ResidualBlock")]
pub struct PyResidualBlock {
    inner: ResidualBlock,
}

#[pymethods]
impl PyResidualBlock {
    #[new]
    #[pyo3(signature = (dim, seed=42))]
    fn new(dim: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = Linear::new(&ctx, dim, dim, &mut rng).map_err(compute_err)?;
        Ok(Self { inner: ResidualBlock { inner: Box::new(lin) } })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "UnaryPortAdapter")]
pub struct PyUnaryPortAdapter {
    inner: UnaryPortAdapter,
}

#[pymethods]
impl PyUnaryPortAdapter {
    #[new]
    #[pyo3(signature = (in_features, out_features, seed=42))]
    fn new(in_features: usize, out_features: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = Arc::new(Linear::new(&ctx, in_features, out_features, &mut rng).map_err(compute_err)?);
        Ok(Self {
            inner: UnaryPortAdapter::new(lin),
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_INPUT, x.inner.clone());
        let out = self.inner.forward_ports(&ctx, &pkt).map_err(compute_err)?;
        let y = out
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| PyRuntimeError::new_err("missing output port"))?;
        Ok(PyTensor { inner: y.clone() })
    }
}

#[pyclass(name = "PortCrossFusionBlock")]
pub struct PyPortCrossFusionBlock {
    inner: PortCrossFusionBlock,
}

#[pymethods]
impl PyPortCrossFusionBlock {
    #[new]
    #[pyo3(signature = (d_hidden, d_cond, d_out, seed=42))]
    fn new(d_hidden: usize, d_cond: usize, d_out: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let h_proj = Linear::new(&ctx, d_hidden, d_out, &mut rng).map_err(compute_err)?;
        let c_proj = Linear::new(&ctx, d_cond, d_out, &mut rng).map_err(compute_err)?;
        let o_proj = Linear::new(&ctx, d_out, d_out, &mut rng).map_err(compute_err)?;
        Ok(Self {
            inner: PortCrossFusionBlock::new(
                h_proj,
                c_proj,
                o_proj,
                TensorPacket::PORT_HIDDEN,
                TensorPacket::PORT_COND,
                TensorPacket::PORT_OUTPUT,
            ),
        })
    }

    fn forward(&self, hidden: &PyTensor, cond: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hidden.inner.clone());
        pkt.insert(TensorPacket::PORT_COND, cond.inner.clone());
        let out = self.inner.forward_ports(&ctx, &pkt).map_err(compute_err)?;
        let y = out
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| PyRuntimeError::new_err("missing output port"))?;
        Ok(PyTensor { inner: y.clone() })
    }
}

#[pyclass(name = "LutTokenCanonicalizer")]
pub struct PyLutTokenCanonicalizer {
    inner: LutTokenCanonicalizer,
}

#[pymethods]
impl PyLutTokenCanonicalizer {
    #[staticmethod]
    fn from_vocab_surfaces(surfaces: Vec<String>) -> Self {
        let refs: Vec<&str> = surfaces.iter().map(String::as_str).collect();
        Self { inner: LutTokenCanonicalizer::from_vocab_surfaces(&refs) }
    }

    #[staticmethod]
    fn identity(vocab_size: usize) -> Self {
        Self { inner: LutTokenCanonicalizer::identity(vocab_size) }
    }

    #[getter]
    fn unique_canonical_count(&self) -> usize {
        self.inner.unique_canonical_count()
    }

    fn canonicalize_ids(&self, raw_ids: Vec<u32>) -> Vec<u32> {
        TokenCanonicalizer::canonicalize_ids(&self.inner, &raw_ids)
    }
}

#[pyclass(name = "NoiseInjectionConfig", frozen)]
#[derive(Clone, Copy)]
pub struct PyNoiseInjectionConfig {
    inner: NoiseInjectionConfig,
}

#[pymethods]
impl PyNoiseInjectionConfig {
    #[new]
    #[pyo3(signature = (noise_offset=0.0, input_perturbation=0.0))]
    fn new(noise_offset: f32, input_perturbation: f32) -> Self {
        Self { inner: NoiseInjectionConfig { noise_offset, input_perturbation } }
    }
    #[getter]
    fn noise_offset(&self) -> f32 { self.inner.noise_offset }
    #[getter]
    fn input_perturbation(&self) -> f32 { self.inner.input_perturbation }
}

#[pyclass(name = "FlowChurnConfig", frozen)]
#[derive(Clone, Copy)]
pub struct PyFlowChurnConfig {
    inner: FlowChurnConfig,
}

#[pymethods]
impl PyFlowChurnConfig {
    #[new]
    #[pyo3(signature = (s_churn=0.0, s_tmin=0.0, s_tmax=f32::INFINITY, s_noise=1.0))]
    fn new(s_churn: f32, s_tmin: f32, s_tmax: f32, s_noise: f32) -> Self {
        Self { inner: FlowChurnConfig { s_churn, s_tmin, s_tmax, s_noise } }
    }
    #[getter]
    fn s_churn(&self) -> f32 { self.inner.s_churn }
    #[getter]
    fn s_tmin(&self) -> f32 { self.inner.s_tmin }
    #[getter]
    fn s_tmax(&self) -> f32 { self.inner.s_tmax }
    #[getter]
    fn s_noise(&self) -> f32 { self.inner.s_noise }
}

#[pyclass(name = "DiffusionStepOptions", frozen)]
#[derive(Clone, Copy)]
pub struct PyDiffusionStepOptions {
    inner: DiffusionStepOptions,
}

#[pymethods]
impl PyDiffusionStepOptions {
    #[new]
    #[pyo3(signature = (prediction_type="epsilon", variance_type="fixed_small", clip_sample=None, dynamic_thresholding_ratio=None, num_inference_steps=50))]
    fn new(
        prediction_type: &str,
        variance_type: &str,
        clip_sample: Option<f32>,
        dynamic_thresholding_ratio: Option<f32>,
        num_inference_steps: usize,
    ) -> PyResult<Self> {
        let pt = match prediction_type.to_ascii_lowercase().as_str() {
            "epsilon" => PredictionType::Epsilon,
            "sample" => PredictionType::Sample,
            "v_prediction" | "v" => PredictionType::VPrediction,
            other => return Err(PyValueError::new_err(format!("unknown PredictionType '{other}'"))),
        };
        let vt = match variance_type.to_ascii_lowercase().as_str() {
            "fixed_small" => VarianceType::FixedSmall,
            "fixed_large" => VarianceType::FixedLarge,
            other => return Err(PyValueError::new_err(format!("unknown VarianceType '{other}'"))),
        };
        Ok(Self {
            inner: DiffusionStepOptions {
                prediction_type: pt,
                variance_type: vt,
                clip_sample,
                dynamic_thresholding_ratio,
                flow_churn: FlowChurnConfig::default(),
                num_inference_steps,
            },
        })
    }

    #[getter]
    fn prediction_type(&self) -> String { format!("{:?}", self.inner.prediction_type) }
    #[getter]
    fn variance_type(&self) -> String { format!("{:?}", self.inner.variance_type) }
    #[getter]
    fn num_inference_steps(&self) -> usize { self.inner.num_inference_steps }
}

/// Wave 7 Batch 7C: Enumerate all NN mode/schedule/variant enums & compile-time type anchors.
#[pyfunction]
pub(super) fn nn_enum_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("exec_modes", vec![format!("{:?}", ExecMode::Train), format!("{:?}", ExecMode::Eval)])?;
    d.set_item("drafter_kinds", vec![
        format!("{:?}", DrafterKind::MtpChain),
        format!("{:?}", DrafterKind::DFlashBlockDiffusion),
        format!("{:?}", DrafterKind::DSparkConfidence),
    ])?;
    d.set_item("sparse_attention_variants", vec![
        format!("{:?}", SparseAttentionVariant::Msa2),
        format!("{:?}", SparseAttentionVariant::Dsa),
        format!("{:?}", SparseAttentionVariant::Csa),
        format!("{:?}", SparseAttentionVariant::Hca),
        format!("{:?}", SparseAttentionVariant::Qsa),
        format!("{:?}", SparseAttentionVariant::GatedMla),
    ])?;
    d.set_item("token_drop_policies", vec![
        format!("{:?}", TokenDropPolicy::FirstCome),
        format!("{:?}", TokenDropPolicy::HighestProb),
    ])?;
    d.set_item("ports", vec![
        PORT_AUX_KL_LOSS,
        PORT_LOOKAHEAD_HIDDEN,
        PORT_PRECOMPUTED_TOPK,
        PORT_SELECTED_TOPK,
    ])?;
    let _: Option<(
        AttentionProjectionKind,
        DiscreteNoiseSchedule,
        ForwardCtx,
        LayerKvCache,
        MoeExpert,
        NoiseScheduleKind,
        QuantizedLlamaBlock,
        RemaskPolicy,
        TiDarDualStepOutcome,
        TiDarJointLossReport,
        UnmaskStepOutcome,
        BatchPrefetchIter,
        &'static dyn Module,
        &'static dyn ParamOverlay,
    )> = None;
    Ok(d)
}
