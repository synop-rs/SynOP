use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::DenseTensor;
use synop_nn::{
    AffinityKind, AttentionMaskMode, EngramConfig, EngramMemoryBlock, KvCache, LinearAttention,
    LinearAttentionConfig, LlamaConfig, LlamaForCausalLM, LutTokenCanonicalizer,
    MemoryTableResidency, MoeBalancePolicy, MoeDispatchPolicy, MultiHeadAttention,
    NoopParamOverlay, PositionEncodingKind, RoutingSelection, SparseAttentionBlock,
    SparseAttentionConfig, SplitMix64, SsmBlock, UnaryModule, UniversalAttention,
    UniversalAttentionConfig, UniversalMoeBlock, UniversalMoeConfig, sparse_attn_forward,
};
use synop_opschema::PrecisionPolicy;

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::helpers::parse_linear_attn_variant;
use super::llama_scientific::NativeLlamaConfig;

// ============================================================================
// Frontier Attention, Linear Attention, MoE, Llama, SSM, Engram
// ============================================================================

#[napi]
pub struct NativeMultiHeadAttention {
    inner: MultiHeadAttention,
}

#[napi]
impl NativeMultiHeadAttention {
    #[napi(constructor)]
    pub fn new(d_model: u32, n_heads: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: MultiHeadAttention::new(&ctx, d_model as usize, n_heads as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(
        &self,
        q_in: &NativeTensor,
        kv_in: &NativeTensor,
        is_causal: Option<bool>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(
                    &ctx,
                    q_in.tensor_ref()?,
                    kv_in.tensor_ref()?,
                    is_causal.unwrap_or(false),
                )
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeUniversalAttention {
    inner: UniversalAttention,
}

#[napi]
impl NativeUniversalAttention {
    #[napi(factory)]
    pub fn causal_gqa(
        d_model: u32,
        n_heads: u32,
        n_kv_heads: Option<u32>,
        rope_theta: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = UniversalAttentionConfig::causal_gqa(
            d_model as usize,
            n_heads as usize,
            n_kv_heads.unwrap_or(n_heads) as usize,
            rope_theta.unwrap_or(10000.0) as f32,
        );
        Ok(Self {
            inner: UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(compute_err)?,
        })
    }

    #[napi(factory)]
    pub fn bidirectional(
        d_model: u32,
        n_heads: u32,
        qk_norm: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = UniversalAttentionConfig::bidirectional(
            d_model as usize,
            n_heads as usize,
            qk_norm.unwrap_or(false),
        );
        Ok(Self {
            inner: UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(compute_err)?,
        })
    }

    #[napi(factory)]
    #[allow(clippy::too_many_arguments)]
    pub fn causal_mla(
        d_model: u32,
        n_heads: u32,
        q_lora_rank: u32,
        kv_lora_rank: u32,
        qk_head_dim: u32,
        v_head_dim: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: UniversalAttention::new_mla(
                &ctx,
                d_model as usize,
                n_heads as usize,
                q_lora_rank as usize,
                kv_lora_rank as usize,
                qk_head_dim as usize,
                v_head_dim as usize,
                AttentionMaskMode::Causal,
                PositionEncodingKind::Rope {
                    theta: 10000.0,
                    pos_offset: 0,
                },
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, hidden: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_attention_with_overlay(
                    &ctx,
                    hidden.tensor_ref()?,
                    None,
                    None,
                    None,
                    "",
                    &NoopParamOverlay,
                )
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSparseAttentionBlock {
    inner: SparseAttentionBlock,
}

#[napi]
impl NativeSparseAttentionBlock {
    #[napi(factory)]
    #[allow(clippy::too_many_arguments)]
    pub fn gated_mla(
        d_model: u32,
        num_q_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        block_tokens: Option<u32>,
        top_k_blocks: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let cfg = SparseAttentionConfig::gated_mla(
            d_model as usize,
            num_q_heads as usize,
            head_dim as usize,
            rotary_dim as usize,
            block_tokens.unwrap_or(4) as usize,
            top_k_blocks.unwrap_or(2) as usize,
        );
        Ok(Self {
            inner: SparseAttentionBlock::new(
                &ctx,
                cfg,
                None,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            sparse_attn_forward(&ctx, &self.inner, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeLinearAttention {
    inner: LinearAttention,
}

#[napi]
impl NativeLinearAttention {
    #[napi(constructor)]
    pub fn new(
        variant: String,
        d_model: u32,
        n_heads: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let v = parse_linear_attn_variant(&variant)?;
        let cfg = LinearAttentionConfig::for_variant(v, d_model as usize, n_heads as usize);
        Ok(Self {
            inner: LinearAttention::new(&ctx, &cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(
        &self,
        hidden: &NativeTensor,
        init_state: Option<&NativeTensor>,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let st_ref = match init_state {
            Some(s) => Some(s.tensor_ref()?),
            None => None,
        };
        let (y, st) = self
            .inner
            .forward_linear_attn_with_state(
                &ctx,
                hidden.tensor_ref()?,
                st_ref,
                "",
                &NoopParamOverlay,
            )
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(y),
            NativeTensor::from_inner(st),
        ])
    }
}

#[napi]
pub struct NativeMoeForwardResult {
    output: DenseTensor,
    total_balance_loss: f64,
    load_cv: f64,
    dropped_assignments: u32,
    expert_loads: Vec<u32>,
}

#[napi]
impl NativeMoeForwardResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }
    #[napi(getter)]
    pub fn total_balance_loss(&self) -> f64 {
        self.total_balance_loss
    }
    #[napi(getter)]
    pub fn load_cv(&self) -> f64 {
        self.load_cv
    }
    #[napi(getter)]
    pub fn dropped_assignments(&self) -> u32 {
        self.dropped_assignments
    }
    #[napi(getter)]
    pub fn expert_loads(&self) -> Vec<u32> {
        self.expert_loads.clone()
    }
}

#[napi]
pub struct NativeUniversalMoeBlock {
    inner: UniversalMoeBlock,
}

#[napi]
impl NativeUniversalMoeBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: u32,
        num_routed_experts: u32,
        top_k: u32,
        d_ffn_routed: u32,
        num_shared_experts: Option<u32>,
        d_ffn_shared: Option<u32>,
        latent_dim: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let cfg = UniversalMoeConfig {
            d_model: d_model as usize,
            latent_dim: latent_dim.map(|d| d as usize),
            use_latent_norm: latent_dim.is_some(),
            num_routed_experts: num_routed_experts as usize,
            top_k: top_k as usize,
            d_ffn_routed: d_ffn_routed as usize,
            num_shared_experts: num_shared_experts.unwrap_or(0) as usize,
            d_ffn_shared: d_ffn_shared.unwrap_or(d_ffn_routed) as usize,
            gated_shared_expert: false,
            affinity: AffinityKind::Softmax,
            selection: RoutingSelection::StandardTopK,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            bias_update_gamma: 0.001,
            balance_policy: MoeBalancePolicy::default(),
            dispatch_policy: MoeDispatchPolicy::Dropless,
        };
        Ok(Self {
            inner: UniversalMoeBlock::new(&ctx, cfg, seed.map_or(42u64, |b| b.get_u64().1))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeMoeForwardResult> {
        let ctx = cpu_ctx()?;
        let (y, tel) = self
            .inner
            .forward_moe(&ctx, x.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeMoeForwardResult {
            output: y,
            total_balance_loss: tel.total_balance_loss as f64,
            load_cv: tel.load_cv as f64,
            dropped_assignments: tel.dropped_assignments as u32,
            expert_loads: tel.expert_loads.into_iter().map(|v| v as u32).collect(),
        })
    }
}

#[napi]
pub struct NativeKvCache {
    pub(super) inner: KvCache,
}

#[napi]
impl NativeKvCache {
    #[napi(constructor)]
    pub fn new(
        n_layers: u32,
        batch_size: u32,
        n_kv_heads: u32,
        max_seq_len: u32,
        head_dim: u32,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: KvCache::new(
                &ctx,
                n_layers as usize,
                batch_size as usize,
                n_kv_heads as usize,
                max_seq_len as usize,
                head_dim as usize,
            )
            .map_err(compute_err)?,
        })
    }
}

#[napi]
pub struct NativeLlamaForCausalLM {
    inner: LlamaForCausalLM,
}

#[napi]
impl NativeLlamaForCausalLM {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab_size: u32,
        d_model: u32,
        n_layers: u32,
        n_heads: u32,
        n_kv_heads: Option<u32>,
        d_ff: Option<u32>,
        rope_theta: Option<f64>,
        rms_eps: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let cfg = LlamaConfig {
            vocab_size: vocab_size as usize,
            d_model: d_model as usize,
            n_layers: n_layers as usize,
            n_heads: n_heads as usize,
            n_kv_heads: n_kv_heads.unwrap_or(n_heads) as usize,
            d_ff: d_ff.unwrap_or(d_model * 4) as usize,
            rope_theta: rope_theta.unwrap_or(10000.0) as f32,
            rms_eps: rms_eps.unwrap_or(1e-5) as f32,
        };
        cfg.validate().map_err(compute_err)?;
        Ok(Self {
            inner: LlamaForCausalLM::init_deterministic(
                &ctx,
                cfg,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(factory)]
    pub fn from_config(cfg: &NativeLlamaConfig, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: LlamaForCausalLM::init_deterministic(
                &ctx,
                cfg.inner,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, token_ids: Vec<u32>, batch: u32, seq_len: u32) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let ids = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, seq_len as i64], &token_ids)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner.forward_infer(&ctx, &ids).map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn decode_step(
        &self,
        next_token_ids: Vec<u32>,
        batch: u32,
        cache: &mut NativeKvCache,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let ids = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, 1], &next_token_ids)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner
                .decode_step(&ctx, &ids, &mut cache.inner)
                .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn forward_backward_loss(
        &self,
        token_ids: Vec<u32>,
        targets: Vec<u32>,
        batch: u32,
        seq_len: u32,
    ) -> Result<f64> {
        let ctx = cpu_ctx()?;
        let ids = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, seq_len as i64], &token_ids)
            .map_err(compute_err)?;
        let tgt = DenseTensor::from_slice::<u32>(&ctx, &[batch as i64, seq_len as i64], &targets)
            .map_err(compute_err)?;
        let (loss, _grads) = self
            .inner
            .forward_backward(ctx, PrecisionPolicy::Fp32Strict, &ids, &tgt)
            .map_err(compute_err)?;
        Ok(loss as f64)
    }
}

#[napi]
pub struct NativeSsmBlock {
    inner: SsmBlock,
}

#[napi]
impl NativeSsmBlock {
    #[napi(constructor)]
    pub fn new(d_model: u32, d_state: Option<u32>, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SsmBlock::new(
                &ctx,
                d_model as usize,
                d_state.unwrap_or(16) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeEngramMemoryBlock {
    inner: EngramMemoryBlock,
}

#[napi]
impl NativeEngramMemoryBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: u32,
        d_mem: u32,
        vocab_size: u32,
        ngram_orders: Option<Vec<u32>>,
        heads_per_order: Option<u32>,
        base_buckets_per_head: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let cfg = EngramConfig {
            d_model: d_model as usize,
            d_mem: d_mem as usize,
            ngram_orders: ngram_orders
                .unwrap_or_else(|| vec![2, 3])
                .into_iter()
                .map(|o| o as usize)
                .collect(),
            heads_per_order: heads_per_order.unwrap_or(2) as usize,
            base_buckets_per_head: base_buckets_per_head.unwrap_or(128) as usize,
            residency: MemoryTableResidency::DeviceHbm,
        };
        let canon = Arc::new(LutTokenCanonicalizer::identity(vocab_size as usize));
        Ok(Self {
            inner: EngramMemoryBlock::new(
                &ctx,
                cfg,
                canon,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, hidden: &NativeTensor, token_ids: Vec<u32>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let (y, _gate) = self
            .inner
            .forward_engram(&ctx, hidden.tensor_ref()?, &token_ids)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(y))
    }
}
