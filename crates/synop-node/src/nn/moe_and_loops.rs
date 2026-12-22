use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::DenseTensor;
use synop_nn::{
    AffinityKind, AuxLossFreeBiasState, AvgPoolCompressor, FpsL2KMeansCompressor,
    HeavyKvCompressor, HybridSequenceBlock, InputInjectionMode, KvSequenceCompressor,
    LatentBottleneckProjector, LinearAttention, LinearAttentionConfig, LoopedTransformerBlock,
    LoopedTransformerConfig, MoeBalancePolicy, MoeDispatchPolicy, MoeLayer, MoeRoutingPlan,
    MoeRoutingTelemetry, MoeTokenProjector, NoopParamOverlay, PortModule, RoutingSelection,
    SequenceMixer, SequenceMixerKind, SharedExpertBranch, SoftmaxPoolCompressor, SplitMix64,
    SwiGluExpert, SwiGluExpertBank, TensorPacket, UniversalAttention, UniversalAttentionConfig,
    UniversalMoeRouter,
};

use crate::{NativeTensor, compute_err, cpu_ctx};
use crate::autograd::{NativeTape, NativeTrackedTensor};

use super::helpers::parse_linear_attn_variant;

// ============================================================================
// MoE Components, KV Compressors, Looped & Hybrid Blocks, Drafters, Configs, DataLoader
// ============================================================================

#[napi]
pub struct NativeMoeLayerTrainOutput {
    output: synop_autograd::TrackedTensor,
    probs: synop_autograd::TrackedTensor,
    leaves: Vec<synop_autograd::TrackedTensor>,
}

#[napi]
impl NativeMoeLayerTrainOutput {
    #[napi]
    pub fn output(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.output.clone(),
        }
    }

    #[napi]
    pub fn probs(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.probs.clone(),
        }
    }

    #[napi]
    pub fn leaves(&self) -> Vec<NativeTrackedTensor> {
        self.leaves
            .iter()
            .cloned()
            .map(|inner| NativeTrackedTensor { inner })
            .collect()
    }
}

#[napi]
pub struct NativeMoeLayer {
    inner: MoeLayer,
}

#[napi]
impl NativeMoeLayer {
    #[napi(constructor)]
    pub fn new(d_model: u32, d_ff: u32, num_experts: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: MoeLayer::new(
                &ctx,
                d_model as usize,
                d_ff as usize,
                num_experts as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward_train(
        &self,
        tape: &mut NativeTape,
        x: &NativeTrackedTensor,
    ) -> Result<NativeMoeLayerTrainOutput> {
        let mut leaves = Vec::new();
        let (output, probs) = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok(NativeMoeLayerTrainOutput {
            output,
            probs,
            leaves,
        })
    }
}

#[napi]
pub struct NativeSwiGluExpert {
    inner: SwiGluExpert,
}

#[napi]
impl NativeSwiGluExpert {
    #[napi(constructor)]
    pub fn new(d_io: u32, d_ffn: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SwiGluExpert::new(&ctx, d_io as usize, d_ffn as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSharedExpertBranch {
    inner: SharedExpertBranch,
}

#[napi]
impl NativeSharedExpertBranch {
    #[napi(constructor)]
    pub fn new(
        num_shared: u32,
        d_model: u32,
        d_ffn_shared: u32,
        with_sigmoid_gate: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let s = seed.map_or(42u64, |b| b.get_u64().1);
        let _ = SwiGluExpertBank::new(&ctx, 1, d_model as usize, d_ffn_shared as usize, s);
        Ok(Self {
            inner: SharedExpertBranch::new(
                &ctx,
                num_shared as usize,
                d_model as usize,
                d_ffn_shared as usize,
                with_sigmoid_gate.unwrap_or(false),
                s,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeLatentBottleneckProjector {
    inner: LatentBottleneckProjector,
}

#[napi]
impl NativeLatentBottleneckProjector {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        d_latent: u32,
        use_latent_norm: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: LatentBottleneckProjector::new(
                &ctx,
                d_model as usize,
                d_latent as usize,
                use_latent_norm.unwrap_or(true),
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn compression_ratio(&self) -> f64 {
        self.inner.compression_ratio() as f64
    }

    #[napi]
    pub fn compress(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .compress(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn expand(&self, z: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .expand(&ctx, z.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeAuxLossFreeBiasState {
    inner: AuxLossFreeBiasState,
}

#[napi]
impl NativeAuxLossFreeBiasState {
    #[napi(constructor)]
    pub fn new(
        num_experts: u32,
        update_rate_gamma: Option<f64>,
        bias_clamp: Option<f64>,
    ) -> Self {
        Self {
            inner: AuxLossFreeBiasState::new(
                num_experts as usize,
                update_rate_gamma.unwrap_or(0.001) as f32,
                bias_clamp.map(|v| v as f32),
            ),
        }
    }

    #[napi]
    pub fn update_from_loads(&mut self, expert_loads: Vec<u32>) {
        let loads: Vec<usize> = expert_loads.into_iter().map(|v| v as usize).collect();
        self.inner.update_from_loads(&loads);
    }

    #[napi(getter)]
    pub fn biases(&self) -> Float32Array {
        Float32Array::new(self.inner.expert_bias.clone())
    }
}

#[napi(object)]
pub struct MoeRoutingPlanInfo {
    pub num_tokens: u32,
    pub top_k: u32,
    pub packed_src_tokens: Vec<i32>,
    pub packed_weights: Float32Array,
    pub group_ends: Vec<u32>,
    pub expert_loads: Vec<u32>,
    pub load_cv: f64,
    pub total_routed_assignments: u32,
    pub dropped_assignments: u32,
    pub total_balance_loss: f64,
}

#[napi]
pub struct NativeUniversalMoeRouter {
    inner: UniversalMoeRouter,
}

#[napi]
impl NativeUniversalMoeRouter {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: u32,
        num_experts: u32,
        top_k: Option<u32>,
        affinity: Option<String>,
        norm_topk_prob: Option<bool>,
        routed_scaling_factor: Option<f64>,
        bias_gamma: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let aff = match affinity
            .as_deref()
            .unwrap_or("softmax")
            .to_ascii_lowercase()
            .as_str()
        {
            "softmax" => AffinityKind::Softmax,
            "sigmoid" => AffinityKind::Sigmoid,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown affinity '{other}' (expected softmax/sigmoid)"),
                ))
            }
        };
        let inner = UniversalMoeRouter::new(
            &ctx,
            d_model as usize,
            num_experts as usize,
            top_k.unwrap_or(2) as usize,
            aff,
            RoutingSelection::StandardTopK,
            norm_topk_prob.unwrap_or(true),
            routed_scaling_factor.unwrap_or(1.0) as f32,
            MoeBalancePolicy::default(),
            MoeDispatchPolicy::Dropless,
            bias_gamma.unwrap_or(0.001) as f32,
            seed.map_or(42u64, |b| b.get_u64().1),
        )
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn route(&self, x: &NativeTensor, batch_size: Option<u32>) -> Result<MoeRoutingPlanInfo> {
        let ctx = cpu_ctx()?;
        let xt = x.tensor_ref()?;
        let bs = (batch_size.unwrap_or(1) as usize).max(1);
        let n_tok = xt.dims()[0] as usize;
        let seq_len = (n_tok / bs).max(1);
        let plan: MoeRoutingPlan = self
            .inner
            .route(&ctx, xt, bs, seq_len)
            .map_err(compute_err)?;
        let telem: &MoeRoutingTelemetry = &plan.telemetry;
        Ok(MoeRoutingPlanInfo {
            num_tokens: plan.per_token_routes.len() as u32,
            top_k: self.inner.top_k as u32,
            packed_src_tokens: plan.packed_src_tokens,
            packed_weights: Float32Array::new(plan.packed_weights),
            group_ends: plan.group_ends.into_iter().map(|v| v as u32).collect(),
            expert_loads: telem.expert_loads.iter().map(|&v| v as u32).collect(),
            load_cv: telem.load_cv as f64,
            total_routed_assignments: telem.total_routed_assignments as u32,
            dropped_assignments: telem.dropped_assignments as u32,
            total_balance_loss: telem.total_balance_loss as f64,
        })
    }
}

#[napi]
pub struct NativeAvgPoolCompressor {
    inner: AvgPoolCompressor,
}

#[napi]
impl NativeAvgPoolCompressor {
    #[napi(constructor)]
    pub fn new(window: u32) -> Result<Self> {
        Ok(Self {
            inner: AvgPoolCompressor::new(window as usize).map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn compression_ratio(&self) -> u32 {
        self.inner.compression_ratio() as u32
    }

    #[napi]
    pub fn compress_keys(&self, keys: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .compress_keys(&ctx, keys.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSoftmaxPoolCompressor {
    inner: SoftmaxPoolCompressor,
}

#[napi]
impl NativeSoftmaxPoolCompressor {
    #[napi(constructor)]
    pub fn new(window: u32, d_idx: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: SoftmaxPoolCompressor::new(
                &ctx,
                window as usize,
                d_idx as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn compression_ratio(&self) -> u32 {
        self.inner.compression_ratio() as u32
    }

    #[napi]
    pub fn compress_keys(&self, keys: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .compress_keys(&ctx, keys.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeFpsL2KMeansCompressor {
    inner: FpsL2KMeansCompressor,
}

#[napi]
impl NativeFpsL2KMeansCompressor {
    #[napi(constructor)]
    pub fn new(block_tokens: u32, centroids_per_block: u32, iters: Option<u32>) -> Result<Self> {
        Ok(Self {
            inner: FpsL2KMeansCompressor::new(
                block_tokens as usize,
                centroids_per_block as usize,
                iters.unwrap_or(3) as usize,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn compression_ratio(&self) -> u32 {
        self.inner.compression_ratio() as u32
    }

    #[napi]
    pub fn compress_keys(&self, keys: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .compress_keys(&ctx, keys.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeHeavyKvCompressor {
    inner: HeavyKvCompressor,
}

#[napi]
impl NativeHeavyKvCompressor {
    #[napi(constructor)]
    pub fn new(window: u32, residual_blend: Option<f64>) -> Result<Self> {
        Ok(Self {
            inner: HeavyKvCompressor::new(window as usize, residual_blend.unwrap_or(0.5) as f32)
                .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn compression_ratio(&self) -> u32 {
        self.inner.compression_ratio() as u32
    }

    #[napi]
    pub fn compress_keys(&self, keys: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .compress_keys(&ctx, keys.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeLoopedForwardResult {
    output: DenseTensor,
    loops_executed: u32,
}

#[napi]
impl NativeLoopedForwardResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }

    #[napi(getter)]
    pub fn loops_executed(&self) -> u32 {
        self.loops_executed
    }
}

#[napi]
pub struct NativeLoopedTransformerBlock {
    inner: LoopedTransformerBlock,
}

#[napi]
impl NativeLoopedTransformerBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: u32,
        d_ff: u32,
        num_heads: Option<u32>,
        max_loops: Option<u32>,
        min_loops: Option<u32>,
        halting_threshold: Option<f64>,
        injection_mode: Option<String>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let inj = match injection_mode
            .as_deref()
            .unwrap_or("additive")
            .to_ascii_lowercase()
            .as_str()
        {
            "none" => InputInjectionMode::None,
            "additive" => InputInjectionMode::Additive,
            "gated" => InputInjectionMode::Gated,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown injection_mode '{other}' (expected none/additive/gated)"),
                ))
            }
        };
        let min_l = (min_loops.unwrap_or(1) as usize).max(1);
        let max_l = (max_loops.unwrap_or(4) as usize).max(min_l);
        let nh = num_heads.unwrap_or(2) as usize;
        let cfg = LoopedTransformerConfig {
            d_model: d_model as usize,
            d_ff: d_ff as usize,
            min_loops: min_l,
            max_loops: max_l,
            input_injection: inj,
            use_step_embedding: true,
            halting_threshold: halting_threshold.map(|v| v as f32),
            norm_eps: 1e-5,
        };
        let attn_cfg = UniversalAttentionConfig::causal_gqa(d_model as usize, nh, nh, 10000.0);
        let mixer: Arc<dyn SequenceMixer> = Arc::new(
            UniversalAttention::new_gqa(&ctx, &attn_cfg, &mut rng).map_err(compute_err)?,
        );
        let inner = LoopedTransformerBlock::new(&ctx, cfg, vec![mixer], &mut rng)
            .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn forward(
        &self,
        x: &NativeTensor,
        override_max_loops: Option<u32>,
    ) -> Result<NativeLoopedForwardResult> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, x.tensor_ref()?.clone());
        let (output, loops) = self
            .inner
            .forward_looped_with_overlay(
                &ctx,
                &pkt,
                override_max_loops.map(|v| v as usize),
                "",
                &NoopParamOverlay,
            )
            .map_err(compute_err)?;
        Ok(NativeLoopedForwardResult {
            output,
            loops_executed: loops as u32,
        })
    }
}

#[napi]
pub struct NativeHybridSequenceBlock {
    inner: HybridSequenceBlock,
}

#[napi]
impl NativeHybridSequenceBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: u32,
        n_heads: Option<u32>,
        d_ff: Option<u32>,
        variant: Option<String>,
        norm_eps: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let var = parse_linear_attn_variant(variant.as_deref().unwrap_or("gdn"))?;
        let cfg = LinearAttentionConfig::for_variant(
            var,
            d_model as usize,
            n_heads.unwrap_or(2) as usize,
        );
        let mixer: Arc<dyn SequenceMixer> =
            Arc::new(LinearAttention::new(&ctx, &cfg, &mut rng).map_err(compute_err)?);
        let inner = HybridSequenceBlock::new(
            &ctx,
            mixer,
            d_ff.unwrap_or(d_model * 2) as usize,
            norm_eps.unwrap_or(1e-5) as f32,
            &mut rng,
        )
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn mixer_kind(&self) -> String {
        let mk: SequenceMixerKind = self.inner.mixer_kind();
        format!("{mk:?}")
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, x.tensor_ref()?.clone());
        let out_pkt = self.inner.forward_ports(&ctx, &pkt).map_err(compute_err)?;
        let out = out_pkt
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| Error::from_reason("HybridSequenceBlock missing output port"))?;
        Ok(NativeTensor::from_inner(out.clone()))
    }
}
