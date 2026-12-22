use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_nn::{
    AffinityKind, EngramConfig, EngramMemoryBlock, Fno2dBlock, HNetBlock, HNetConfig, KvCache,
    LinearAttention, LinearAttentionConfig, LlamaConfig, LlamaForCausalLM, LutTokenCanonicalizer,
    MemoryTableResidency, MoeBalancePolicy, MoeDispatchPolicy, MultiHeadAttention,
    NoopParamOverlay, RoutingSelection, SparseAttentionBlock, SparseAttentionConfig, SplitMix64,
    SsmBlock, TttLinearBlock, UnaryModule, UniversalAttention, UniversalAttentionConfig,
    UniversalMoeBlock, UniversalMoeConfig, sparse_attn_forward,
};
use synop_opschema::PrecisionPolicy;

use crate::python::{PyTensor, cpu_ctx};

use super::{compute_err, parse_linear_attn_variant};

// ============================================================================
// Frontier Attention, Linear Attention, Sparse Attention, MoE & LLM
// ============================================================================

#[pyclass(name = "MultiHeadAttention")]
pub struct PyMultiHeadAttention { inner: MultiHeadAttention }

#[pymethods]
impl PyMultiHeadAttention {
    #[new]
    #[pyo3(signature = (d_model, n_heads, seed=42))]
    fn new(d_model: usize, n_heads: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: MultiHeadAttention::new(&ctx, d_model, n_heads, &mut rng).map_err(compute_err)? })
    }
    #[pyo3(signature = (q_in, kv_in, is_causal=false))]
    fn forward(&self, q_in: &PyTensor, kv_in: &PyTensor, is_causal: bool) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward_infer(&ctx, &q_in.inner, &kv_in.inner, is_causal).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "UniversalAttention")]
pub struct PyUniversalAttention { inner: UniversalAttention }

#[pymethods]
impl PyUniversalAttention {
    #[staticmethod]
    #[pyo3(signature = (d_model, n_heads, n_kv_heads=None, rope_theta=10000.0, seed=42))]
    fn causal_gqa(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: Option<usize>,
        rope_theta: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = UniversalAttentionConfig::causal_gqa(d_model, n_heads, n_kv_heads.unwrap_or(n_heads), rope_theta);
        Ok(Self { inner: UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }

    #[staticmethod]
    #[pyo3(signature = (d_model, n_heads, qk_norm=false, seed=42))]
    fn bidirectional(d_model: usize, n_heads: usize, qk_norm: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = UniversalAttentionConfig::bidirectional(d_model, n_heads, qk_norm);
        Ok(Self { inner: UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }

    #[staticmethod]
    #[pyo3(signature = (d_model, n_heads, q_lora_rank, kv_lora_rank, qk_head_dim, v_head_dim, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn causal_mla(
        d_model: usize,
        n_heads: usize,
        q_lora_rank: usize,
        kv_lora_rank: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: UniversalAttention::new_mla(
                &ctx,
                d_model,
                n_heads,
                q_lora_rank,
                kv_lora_rank,
                qk_head_dim,
                v_head_dim,
                synop_nn::AttentionMaskMode::Causal,
                synop_nn::PositionEncodingKind::Rope { theta: 10000.0, pos_offset: 0 },
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (hidden, encoder_kv=None, mask=None, position_ids=None))]
    fn forward(
        &self,
        hidden: &PyTensor,
        encoder_kv: Option<&PyTensor>,
        mask: Option<&PyTensor>,
        position_ids: Option<&PyTensor>,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .forward_attention_with_overlay(
                &ctx,
                &hidden.inner,
                encoder_kv.map(|t| &t.inner),
                mask.map(|t| &t.inner),
                position_ids.map(|t| &t.inner),
                "",
                &NoopParamOverlay,
            )
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
    fn __call__(&self, hidden: &PyTensor) -> PyResult<PyTensor> {
        self.forward(hidden, None, None, None)
    }
}

#[pyclass(name = "SparseAttentionBlock")]
pub struct PySparseAttentionBlock { inner: SparseAttentionBlock }

#[pymethods]
impl PySparseAttentionBlock {
    #[staticmethod]
    #[pyo3(signature = (d_model, num_q_heads, head_dim, rotary_dim, block_tokens=4, top_k_blocks=2, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn gated_mla(
        d_model: usize,
        num_q_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        block_tokens: usize,
        top_k_blocks: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let cfg = SparseAttentionConfig::gated_mla(
            d_model, num_q_heads, head_dim, rotary_dim, block_tokens, top_k_blocks,
        );
        Ok(Self { inner: SparseAttentionBlock::new(&ctx, cfg, None, seed).map_err(compute_err)? })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: sparse_attn_forward(&ctx, &self.inner, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "LinearAttention")]
pub struct PyLinearAttention { inner: LinearAttention }

#[pymethods]
impl PyLinearAttention {
    #[new]
    #[pyo3(signature = (variant, d_model, n_heads, seed=42))]
    fn new(variant: &str, d_model: usize, n_heads: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let v = parse_linear_attn_variant(variant)?;
        let cfg = LinearAttentionConfig::for_variant(v, d_model, n_heads);
        Ok(Self { inner: LinearAttention::new(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }

    #[pyo3(signature = (hidden, init_state=None))]
    fn forward(
        &self,
        hidden: &PyTensor,
        init_state: Option<&PyTensor>,
    ) -> PyResult<(PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (y, st) = self
            .inner
            .forward_linear_attn_with_state(
                &ctx,
                &hidden.inner,
                init_state.map(|s| &s.inner),
                "",
                &NoopParamOverlay,
            )
            .map_err(compute_err)?;
        Ok((PyTensor { inner: y }, PyTensor { inner: st }))
    }
}

#[pyclass(name = "UniversalMoeBlock")]
pub struct PyUniversalMoeBlock { inner: UniversalMoeBlock }

#[pymethods]
impl PyUniversalMoeBlock {
    #[new]
    #[pyo3(signature = (d_model, num_routed_experts, top_k, d_ffn_routed, num_shared_experts=0, d_ffn_shared=0, latent_dim=None, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        num_routed_experts: usize,
        top_k: usize,
        d_ffn_routed: usize,
        num_shared_experts: usize,
        d_ffn_shared: usize,
        latent_dim: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let cfg = UniversalMoeConfig {
            d_model,
            latent_dim,
            use_latent_norm: latent_dim.is_some(),
            num_routed_experts,
            top_k,
            d_ffn_routed,
            num_shared_experts,
            d_ffn_shared: if d_ffn_shared == 0 { d_ffn_routed } else { d_ffn_shared },
            gated_shared_expert: false,
            affinity: AffinityKind::Softmax,
            selection: RoutingSelection::StandardTopK,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            bias_update_gamma: 0.001,
            balance_policy: MoeBalancePolicy::default(),
            dispatch_policy: MoeDispatchPolicy::Dropless,
        };
        Ok(Self { inner: UniversalMoeBlock::new(&ctx, cfg, seed).map_err(compute_err)? })
    }

    fn forward<'py>(&self, py: Python<'py>, x: &PyTensor) -> PyResult<(PyTensor, Bound<'py, PyDict>)> {
        let ctx = cpu_ctx()?;
        let (y, tel) = self.inner.forward_moe(&ctx, &x.inner).map_err(compute_err)?;
        let d = PyDict::new(py);
        d.set_item("total_balance_loss", tel.total_balance_loss)?;
        d.set_item("load_cv", tel.load_cv)?;
        d.set_item("dropped_assignments", tel.dropped_assignments)?;
        d.set_item("expert_loads", tel.expert_loads)?;
        Ok((PyTensor { inner: y }, d))
    }
}

#[pyclass(name = "LlamaConfig", frozen)]
#[derive(Clone, Copy)]
pub struct PyLlamaConfig { pub(super) inner: LlamaConfig }

#[pymethods]
impl PyLlamaConfig {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, n_layers, n_heads, n_kv_heads=None, d_ff=None, rope_theta=10000.0, rms_eps=1e-5))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab_size: usize,
        d_model: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: Option<usize>,
        d_ff: Option<usize>,
        rope_theta: f32,
        rms_eps: f32,
    ) -> PyResult<Self> {
        let cfg = LlamaConfig {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads: n_kv_heads.unwrap_or(n_heads),
            d_ff: d_ff.unwrap_or(d_model * 4),
            rope_theta,
            rms_eps,
        };
        cfg.validate().map_err(compute_err)?;
        Ok(Self { inner: cfg })
    }
    #[getter]
    fn vocab_size(&self) -> usize { self.inner.vocab_size }
    #[getter]
    fn d_model(&self) -> usize { self.inner.d_model }
    #[getter]
    fn n_layers(&self) -> usize { self.inner.n_layers }
}

#[pyclass(name = "KvCache")]
pub struct PyKvCache { pub(super) inner: KvCache }

#[pymethods]
impl PyKvCache {
    #[new]
    fn new(
        n_layers: usize,
        batch_size: usize,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: KvCache::new(&ctx, n_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "LlamaForCausalLM")]
pub struct PyLlamaForCausalLM { inner: LlamaForCausalLM }

#[pymethods]
impl PyLlamaForCausalLM {
    #[new]
    #[pyo3(signature = (cfg, seed=42))]
    fn new(cfg: &PyLlamaConfig, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: LlamaForCausalLM::init_deterministic(&ctx, cfg.inner, seed).map_err(compute_err)?,
        })
    }

    fn forward(&self, token_ids: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &token_ids.inner).map_err(compute_err)? })
    }

    fn decode_step(&self, next_token_ids: &PyTensor, cache: &mut PyKvCache) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .decode_step(&ctx, &next_token_ids.inner, &mut cache.inner)
                .map_err(compute_err)?,
        })
    }

    fn forward_backward(&self, token_ids: &PyTensor, targets: &PyTensor) -> PyResult<(f32, Vec<PyTensor>)> {
        let ctx = cpu_ctx()?;
        let (loss, grads) = self
            .inner
            .forward_backward(ctx, PrecisionPolicy::Fp32Strict, &token_ids.inner, &targets.inner)
            .map_err(compute_err)?;
        Ok((loss, grads.into_iter().map(|inner| PyTensor { inner }).collect()))
    }
}

#[pyclass(name = "SsmBlock")]
pub struct PySsmBlock { inner: SsmBlock }

#[pymethods]
impl PySsmBlock {
    #[new]
    #[pyo3(signature = (d_model, d_state=16, seed=42))]
    fn new(d_model: usize, d_state: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: SsmBlock::new(&ctx, d_model, d_state, &mut rng).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "EngramMemoryBlock")]
pub struct PyEngramMemoryBlock { inner: EngramMemoryBlock }

#[pymethods]
impl PyEngramMemoryBlock {
    #[new]
    #[pyo3(signature = (d_model, d_mem, vocab_size, ngram_orders=vec![2, 3], heads_per_order=2, base_buckets_per_head=128, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        d_mem: usize,
        vocab_size: usize,
        ngram_orders: Vec<usize>,
        heads_per_order: usize,
        base_buckets_per_head: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let cfg = EngramConfig {
            d_model,
            d_mem,
            ngram_orders,
            heads_per_order,
            base_buckets_per_head,
            residency: MemoryTableResidency::DeviceHbm,
        };
        let canon = Arc::new(LutTokenCanonicalizer::identity(vocab_size));
        Ok(Self { inner: EngramMemoryBlock::new(&ctx, cfg, canon, seed).map_err(compute_err)? })
    }
    fn forward(&self, hidden: &PyTensor, token_ids: Vec<u32>) -> PyResult<(PyTensor, f32)> {
        let ctx = cpu_ctx()?;
        let (y, gate_mean) = self
            .inner
            .forward_engram(&ctx, &hidden.inner, &token_ids)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: y }, gate_mean))
    }
}

#[pyclass(name = "HNetBlock")]
pub struct PyHNetBlock { inner: HNetBlock }

#[pymethods]
impl PyHNetBlock {
    #[new]
    #[pyo3(signature = (d_byte, d_main, n_main_heads, n_main_kv_heads=None, d_ff_byte=None, d_ff_main=None, boundary_threshold=0.5, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_byte: usize,
        d_main: usize,
        n_main_heads: usize,
        n_main_kv_heads: Option<usize>,
        d_ff_byte: Option<usize>,
        d_ff_main: Option<usize>,
        boundary_threshold: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = HNetConfig {
            d_byte,
            d_main,
            n_main_heads,
            n_main_kv_heads: n_main_kv_heads.unwrap_or(n_main_heads),
            d_ff_byte: d_ff_byte.unwrap_or(d_byte * 2),
            d_ff_main: d_ff_main.unwrap_or(d_main * 2),
            boundary_threshold,
            norm_eps: 1e-5,
        };
        Ok(Self { inner: HNetBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)? })
    }
    fn forward(&self, hidden: &PyTensor) -> PyResult<(PyTensor, Vec<f32>)> {
        let ctx = cpu_ctx()?;
        let (y, probs) = self
            .inner
            .forward_hnet_with_overlay(&ctx, &hidden.inner, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: y }, probs))
    }
}

#[pyclass(name = "Fno2dBlock")]
pub struct PyFno2dBlock { inner: Fno2dBlock }

#[pymethods]
impl PyFno2dBlock {
    #[new]
    #[pyo3(signature = (channels, grid_h, grid_w, modes_h, modes_w, seed=42))]
    fn new(
        channels: usize,
        grid_h: usize,
        grid_w: usize,
        modes_h: usize,
        modes_w: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: Fno2dBlock::new(&ctx, channels, grid_h, grid_w, modes_h, modes_w, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_grid(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "TttLinearBlock")]
pub struct PyTttLinearBlock { inner: TttLinearBlock }

#[pymethods]
impl PyTttLinearBlock {
    #[new]
    #[pyo3(signature = (hidden_size, mini_batch_size=4, base_lr=0.1, seed=42))]
    fn new(hidden_size: usize, mini_batch_size: usize, base_lr: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: TttLinearBlock::new(&ctx, hidden_size, mini_batch_size, base_lr, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (y, w, b) = self.inner.forward_adapt(&ctx, &x.inner).map_err(compute_err)?;
        Ok((PyTensor { inner: y }, PyTensor { inner: w }, PyTensor { inner: b }))
    }
}
