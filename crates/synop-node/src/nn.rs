//! Layer 3 (`synop-nn`) Node-API v9 bindings — 100% Rust `pub use` (188/188) & Python parity:
//! - Core, Spatial & Norm Layers: `NativeLinear` (incl. `forwardTrain` & 26-scheme `quantizeBlock`),
//!   `NativeEmbedding`, `NativeRmsNorm`, `NativeLayerNorm`, `NativeGroupNorm`, `NativeBatchNorm1d`,
//!   `NativeBatchNorm2d`, `NativeInstanceNorm2d`, `NativeRunningNormStats`, `NativeConv1d`,
//!   `NativeConv2d`, `NativeConv3d`, `NativeConvTranspose2d`, `NativeMaxPool2d`, `NativeAvgPool2d`,
//!   `NativeAdaptiveAvgPool2d`, `NativeUpsample2d`, `NativePixelShuffle`, `NativePixelUnshuffle`,
//!   `NativePad2d`, `NativeDropout`, `NativeDropout2d`, `NativeDropPath`, `NativePReLU`,
//!   `NativeFlatten`, `NativeResidualBlock`, `NativeUnaryPortAdapter`, `NativePortCrossFusionBlock`
//! - Residual Highways & Birkhoff Polytope: `nn_build_helmert_basis`, `nn_join_param_path`,
//!   `NativeRaonHelmertRadialProjector`, `NativeSinkhornKnoppProjector`, `NativeStandardResidual`,
//!   `NativeHyperConnection`, `NativeGatedResidualConnection`, `NativeAttentionResidualConnection`,
//!   `NativeManifoldHyperConnection`
//! - Frontier Sequence, Attention, MoE & LLMs: `NativeMultiHeadAttention`, `NativeUniversalAttention`,
//!   `NativeSparseAttentionBlock`, `NativeAvgPoolCompressor`, `NativeSoftmaxPoolCompressor`,
//!   `NativeFpsL2KMeansCompressor`, `NativeHeavyKvCompressor`, `NativeLinearAttention`,
//!   `NativeHybridSequenceBlock`, `NativeLoopedTransformerBlock`, `NativeUniversalMoeBlock`,
//!   `NativeUniversalMoeRouter`, `NativeMoeLayer`, `NativeSwiGluExpert`, `NativeSharedExpertBranch`,
//!   `NativeLatentBottleneckProjector`, `NativeAuxLossFreeBiasState`, `NativeLlamaConfig`,
//!   `NativeLlamaBlock`, `NativeKvCache`, `NativeLlamaForCausalLM`, `NativeQuantizedLinearQ40`,
//!   `NativeQuantizedLlamaForCausalLM`, `NativeSsmBlock`, `NativeEngramMemoryBlock`,
//!   `NativeLutTokenCanonicalizer`, `NativeMultiHeadNgramHasher`, `NativeHNetBlock`,
//!   `NativeHNetRaggedBackbone`, `NativeDynamicChunkRouter`, `NativeGruCell`, `NativeLstmCell`
//! - Scientific, Equivariant & Sparse 3D: `NativeFno2dBlock`, `NativeSpectralConv1d`,
//!   `NativeSpectralConv2d`, `NativeTttLinearBlock`, `NativeDeformConv2d`,
//!   `NativeEquivariantTpLayer`, `NativeVoxelRulebook`, `NativeSubmanifoldSparseConv3d`
//! - Diffusion / Flow / Discrete Diffusion: `NativeNoiseFlowScheduler`, `NativeNoiseInjectionConfig`,
//!   `NativeFlowChurnConfig`, `NativeDiffusionStepOptions`, `NativeConditionedDiTBlock`,
//!   `NativeDiscreteDiffusionScheduler`
//! - Speculative Drafters: `NativeMtpDepthHead`, `NativeMtpModuleChain`,
//!   `NativeDFlashBlockDiffusionDrafter`, `NativeDSparkConfidenceDrafter`,
//!   `NativeHardwareAwareConfidenceScheduler`
//! - Graph Neural Networks: `NativeGraphBatch`, `NativeGcnConv`, `NativeGatV2Conv`,
//!   `NativeGraphSageConv`, `NativeGinConv`, `NativeMpnnEdgeConv`, `NativeRGcnConv`,
//!   `NativeGlobalGraphPool`, `NativeGraphTransformerGpsBlock`
//! - Neuromorphic SNN: `NativeLifNeuron`, `NativePlifNeuron`, `NativeAlifNeuron`,
//!   `NativeAelifNeuron`, `NativeAelifSpikingBlock`, `NativeIzhikevichNeuron`,
//!   `NativeSpikformerBlock`, `NativeBitPackedSpikeLinear`, `NativeEpropLinear`, `NativeStdpSynapse`
//! - Embodied / World Models & DataLoader: `NativeActionConditionedDynamics`,
//!   `NativeContinuousActionHead`, `NativeTensorDataset`, `NativeDataLoader`, `nn_enum_catalog`

use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{
    i32_tensor_from_slice, AelifParams, DenseTensor, InterpolateMode, QuantizedTensorQ4_0,
    SpikeResetMode, SurrogateGradKind, VoxelRulebook,
};
use synop_nn::{
    build_helmert_basis as rust_build_helmert_basis, join_param_path as rust_join_param_path,
    sparse_attn_forward, ActionConditionedDynamics, ActionConditionedDynamicsConfig,
    ActionHeadMode, ActionSafetyConfig, Activation, AdaptiveAvgPool2d, AelifNeuron,
    AelifSpikingBlock, AffinityKind, AlifNeuron, AttentionMaskMode, AttentionProjectionKind,
    AttentionResidualConnection, AudioVisualSyncBlock, AuxLossFreeBiasState, AvgPool2d,
    AvgPoolCompressor, AxialAttention, AxialAttentionConfig, Batch,
    BatchNorm1d, BatchNorm2d, BatchPrefetchIter, BirkhoffProjector, BitPackedSpikeLinear,
    CausalConv3d, ConditionedDiTBlock, ConditionedDiTConfig, ContinuousActionHead, Conv1d, Conv2d,
    Conv3d, ConvTranspose1d, ConvTranspose2d, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter,
    DataLoader, DataLoaderCursor, Dataset, DeformConv2d, DiffusionStepOptions,
    DiscreteDiffusionScheduler, DiscreteNoiseSchedule, DraftContext, DraftProposal, DrafterKind,
    DropPath, Dropout, Dropout2d, DynamicChunkRouter, Embedding, EngramConfig, EngramMemoryBlock,
    EpropLinear, EquivariantTpLayer, ExecMode, Flatten, FlowChurnConfig, Fno2dBlock, ForwardCtx,
    FpsL2KMeansCompressor, GatV2Conv, GatedResidualConnection, GcnConv, GinConv, GlobalGraphPool,
    GraphBatch, GraphSageConv, GraphTransformerGpsBlock, GroupNorm, GruCell, HNetBlock, HNetConfig,
    HNetRaggedBackbone, HardwareAwareConfidenceScheduler, HeavyKvCompressor, HybridSequenceBlock,
    HyperConnection, IdentityCompressor, IdentityProjector, InputInjectionMode, InstanceNorm2d,
    InvariantPointAttention, IpaConfig, IzhikevichNeuron, KvCache, KvSequenceCompressor,
    LatentBottleneckProjector, LayerKvCache, LayerNorm, LifNeuron, Linear, LinearAttention,
    LinearAttentionConfig, LinearAttentionVariant, LlamaBlock, LlamaConfig, LlamaForCausalLM,
    LoopedTransformerBlock, LoopedTransformerConfig, LstmCell, LutTokenCanonicalizer, MMDiTBlock,
    MMDiTConfig, ManifoldHyperConnection, MaxPool2d, MemoryTableResidency, MoeBalancePolicy,
    MoeDispatchPolicy, MoeExpert, MoeLayer, MoeRoutingPlan, MoeRoutingTelemetry, MoeTokenProjector,
    Module, MpnnEdgeConv, MtpDepthHead, MtpModuleChain, MultiHeadAttention, MultiHeadNgramHasher,
    NoiseFlowScheduler, NoiseInjectionConfig, NoiseScheduleKind, NoopParamOverlay, PReLU, Pad2d,
    ParamOverlay, PixelShuffle, PixelUnshuffle, PlifNeuron, PortCrossFusionBlock, PortModule,
    PositionEncodingKind, PredictionType, QuantizedLinearQ4_0, QuantizedLlamaBlock,
    QuantizedLlamaForCausalLM, RGcnConv, RandomSampler, RaonHelmertRadialProjector, RemaskPolicy,
    ResidualBlock, ResidualConnection, ResidualStreamState, Rigid3D, RmsNorm, RoutingSelection,
    RunningNormStats, Sampler, SequenceMixer, SequenceMixerKind, Sequential, SequentialSampler,
    SharedExpertBranch, SinkhornKnoppProjector, SnakeActivation, SoftmaxPoolCompressor,
    SparseAttentionBlock, SparseAttentionConfig, SparseAttentionVariant, SpectralConv1d,
    SpectralConv2d, SpeculativeDrafter, SpikformerBlock, SpikformerConfig, SplitMix64, SsmBlock,
    StandardResidual, StaticVerificationScheduler, StdpSynapse, SubmanifoldSparseConv3d,
    SwiGluExpert, SwiGluExpertBank, SwinWindowAttention, TensorDataset, TensorPacket,
    TiDarDualStepOutcome, TiDarJointLossReport, TokenCanonicalizer, TokenDropPolicy,
    TriangleAttention, TriangleAttnAxis, TriangleDirection, TriangleMultiplicativeUpdate,
    TttLinearBlock, UnaryModule, UnaryPortAdapter, UniversalAttention, UniversalAttentionConfig,
    UniversalMoeBlock, UniversalMoeConfig, UniversalMoeRouter, UnmaskStepOutcome, Upsample2d,
    VarianceType, VerificationLengthScheduler, WeightedRandomSampler, PORT_AUX_KL_LOSS,
    PORT_LOOKAHEAD_HIDDEN, PORT_PRECOMPUTED_TOPK, PORT_SELECTED_TOPK,
};
use synop_opschema::PrecisionPolicy;
use synop_tensor::ScatterReduceOp;

use crate::autograd::{NativeTape, NativeTrackedTensor};
use crate::foundation::parse_quant_scheme;
use crate::{compute_err, cpu_ctx, NativeTensor};

fn parse_usize2(v: &[u32], name: &str) -> Result<[usize; 2]> {
    if v.len() != 2 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must have length 2"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize])
}

fn parse_usize3(v: &[u32], name: &str) -> Result<[usize; 3]> {
    if v.len() != 3 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must have length 3"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize, v[2] as usize])
}

fn parse_usize4(v: &[u32], name: &str) -> Result<[usize; 4]> {
    if v.len() != 4 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("{name} must have length 4"),
        ));
    }
    Ok([v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
}

fn parse_surrogate(name: &str) -> Result<SurrogateGradKind> {
    match name.to_ascii_lowercase().as_str() {
        "fast_sigmoid" => Ok(SurrogateGradKind::FastSigmoid),
        "atan" => Ok(SurrogateGradKind::Atan),
        "superspike" | "super_spike" => Ok(SurrogateGradKind::SuperSpike),
        "triangular" => Ok(SurrogateGradKind::Triangular),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown surrogate gradient '{other}'"),
        )),
    }
}

fn parse_reset_mode(name: &str) -> Result<SpikeResetMode> {
    match name.to_ascii_lowercase().as_str() {
        "hard" | "zero" | "zero_hard" => Ok(SpikeResetMode::ZeroHard),
        "soft" | "subtract" | "subtract_soft" => Ok(SpikeResetMode::SubtractSoft),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown reset_mode '{other}'"),
        )),
    }
}

fn parse_linear_attn_variant(name: &str) -> Result<LinearAttentionVariant> {
    match name.to_ascii_lowercase().as_str() {
        "standard" | "standard_linear" => Ok(LinearAttentionVariant::StandardLinear),
        "retnet" => Ok(LinearAttentionVariant::RetNet),
        "gla" => Ok(LinearAttentionVariant::Gla),
        "mamba2_ssd" | "ssd" => Ok(LinearAttentionVariant::Mamba2Ssd),
        "deltanet" => Ok(LinearAttentionVariant::DeltaNet),
        "gdn" => Ok(LinearAttentionVariant::Gdn),
        "gdn2" => Ok(LinearAttentionVariant::Gdn2),
        "kda" => Ok(LinearAttentionVariant::Kda),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown linear attention variant '{other}'"),
        )),
    }
}

fn parse_scatter_reduce(name: &str) -> Result<ScatterReduceOp> {
    match name.to_ascii_lowercase().as_str() {
        "sum" => Ok(ScatterReduceOp::Sum),
        "mean" => Ok(ScatterReduceOp::Mean),
        "max" => Ok(ScatterReduceOp::Max),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown scatter reduce '{other}'"),
        )),
    }
}

// ============================================================================
// Core Neural Layers
// ============================================================================

#[napi]
pub struct NativeLinearTrainOutput {
    output: synop_autograd::TrackedTensor,
    leaves: Vec<synop_autograd::TrackedTensor>,
}

#[napi]
impl NativeLinearTrainOutput {
    #[napi]
    pub fn output(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.output.clone(),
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
pub struct NativeLinear {
    inner: Linear,
}

#[napi]
impl NativeLinear {
    #[napi(constructor)]
    pub fn new(
        in_features: u32,
        out_features: u32,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let inner = if bias.unwrap_or(true) {
            Linear::new_with_bias(&ctx, in_features as usize, out_features as usize, &mut rng)
        } else {
            Linear::new(&ctx, in_features as usize, out_features as usize, &mut rng)
        }
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn in_features(&self) -> u32 {
        self.inner.in_features as u32
    }
    #[napi(getter)]
    pub fn out_features(&self) -> u32 {
        self.inner.out_features as u32
    }
    #[napi]
    pub fn weight(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.weight.clone())
    }
    #[napi]
    pub fn bias(&self) -> Option<NativeTensor> {
        self.inner
            .bias
            .as_ref()
            .cloned()
            .map(NativeTensor::from_inner)
    }
    #[napi]
    pub fn set_weight(&mut self, weight: &NativeTensor) -> Result<()> {
        self.inner.weight = weight.tensor_ref()?.clone();
        Ok(())
    }
    #[napi]
    pub fn set_bias(&mut self, bias: Option<&NativeTensor>) -> Result<()> {
        self.inner.bias = match bias {
            Some(b) => Some(b.tensor_ref()?.clone()),
            None => None,
        };
        Ok(())
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn forward_train(
        &self,
        tape: &mut NativeTape,
        x: &NativeTrackedTensor,
    ) -> Result<NativeLinearTrainOutput> {
        let mut leaves = Vec::new();
        let y = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok(NativeLinearTrainOutput { output: y, leaves })
    }
    #[napi]
    pub fn quantize_block(&self, scheme: String) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let sc = parse_quant_scheme(&scheme)?;
        Ok(Self {
            inner: self.inner.quantize_block(&ctx, sc).map_err(compute_err)?,
        })
    }
}

#[napi]
pub struct NativeEmbedding {
    inner: Embedding,
}

#[napi]
impl NativeEmbedding {
    #[napi(constructor)]
    pub fn new(vocab_size: u32, d_model: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: Embedding::new(&ctx, vocab_size as usize, d_model as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn weight(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.weight.clone())
    }
    #[napi]
    pub fn forward(&self, ids: Vec<u32>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let id_t =
            DenseTensor::from_slice::<u32>(&ctx, &[ids.len() as i64], &ids).map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner.forward_infer(&ctx, &id_t).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeRmsNorm {
    inner: RmsNorm,
}

#[napi]
impl NativeRmsNorm {
    #[napi(constructor)]
    pub fn new(d_model: u32, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: RmsNorm::new(&ctx, d_model as usize, eps.unwrap_or(1e-5) as f32)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn weight(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.weight.clone())
    }
    #[napi(getter)]
    pub fn eps(&self) -> f64 {
        self.inner.eps as f64
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn forward_train(
        &self,
        tape: &mut NativeTape,
        x: &NativeTrackedTensor,
    ) -> Result<NativeLinearTrainOutput> {
        let mut leaves = Vec::new();
        let y = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok(NativeLinearTrainOutput { output: y, leaves })
    }
}

#[napi]
pub struct NativeLayerNorm {
    inner: LayerNorm,
}

#[napi]
impl NativeLayerNorm {
    #[napi(constructor)]
    pub fn new(normalized_shape: u32, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: LayerNorm::new(&ctx, normalized_shape as usize, eps.unwrap_or(1e-5) as f32)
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
pub struct NativeGroupNorm {
    inner: GroupNorm,
}

#[napi]
impl NativeGroupNorm {
    #[napi(constructor)]
    pub fn new(num_groups: u32, num_channels: u32, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: GroupNorm::new(
                &ctx,
                num_groups as usize,
                num_channels as usize,
                eps.unwrap_or(1e-5) as f32,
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
pub struct NativeConv1d {
    inner: Conv1d,
}

#[napi]
impl NativeConv1d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: u32,
        stride: Option<u32>,
        padding: Option<u32>,
        dilation: Option<u32>,
        groups: Option<u32>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: Conv1d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                kernel_size as usize,
                stride.unwrap_or(1) as usize,
                padding.unwrap_or(0) as usize,
                dilation.unwrap_or(1) as usize,
                groups.unwrap_or(1) as usize,
                bias.unwrap_or(true),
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
pub struct NativeConv2d {
    inner: Conv2d,
}

#[napi]
impl NativeConv2d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        dilation: Option<Vec<u32>>,
        groups: Option<u32>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let st = stride.unwrap_or_else(|| vec![1, 1]);
        let pd = padding.unwrap_or_else(|| vec![0, 0]);
        let dl = dilation.unwrap_or_else(|| vec![1, 1]);
        if kernel_size.len() != 2 || st.len() != 2 || pd.len() != 2 || dl.len() != 2 {
            return Err(Error::new(
                Status::InvalidArg,
                "kernel/stride/padding/dilation must have length 2",
            ));
        }
        Ok(Self {
            inner: Conv2d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                [kernel_size[0] as usize, kernel_size[1] as usize],
                [st[0] as usize, st[1] as usize],
                [pd[0] as usize, pd[1] as usize],
                [dl[0] as usize, dl[1] as usize],
                groups.unwrap_or(1) as usize,
                bias.unwrap_or(true),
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

// ============================================================================
// Birkhoff Polytope & Raon Helmert Radial Projection (mHC)
// ============================================================================

#[napi]
pub fn nn_build_helmert_basis(n: u32) -> Result<Float32Array> {
    Ok(Float32Array::new(
        rust_build_helmert_basis(n as usize).map_err(compute_err)?,
    ))
}

#[napi(object)]
pub struct RaonDetailedProjection {
    pub h: Float32Array,
    pub phi: Float32Array,
    pub e: Float32Array,
    pub rho: f64,
    pub gamma: f64,
}

#[napi]
pub struct NativeRaonHelmertRadialProjector {
    inner: RaonHelmertRadialProjector,
}

#[napi]
impl NativeRaonHelmertRadialProjector {
    #[napi(constructor)]
    pub fn new(num_branches: u32, eta: Option<f64>) -> Result<Self> {
        Ok(Self {
            inner: RaonHelmertRadialProjector::new(
                num_branches as usize,
                eta.unwrap_or(0.0) as f32,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi(getter)]
    pub fn method_name(&self) -> String {
        self.inner.method_name().to_string()
    }
    #[napi(getter)]
    pub fn num_branches(&self) -> u32 {
        self.inner.num_branches() as u32
    }
    #[napi(getter)]
    pub fn param_len(&self) -> u32 {
        self.inner.param_len() as u32
    }
    #[napi(getter)]
    pub fn eta(&self) -> f64 {
        self.inner.eta() as f64
    }
    #[napi]
    pub fn helmert_q(&self) -> Float32Array {
        Float32Array::new(self.inner.helmert_q().to_vec())
    }
    #[napi]
    pub fn project(&self, z_params: Float32Array) -> Result<Float32Array> {
        Ok(Float32Array::new(
            self.inner.project(z_params.as_ref()).map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn project_detailed(
        &self,
        z_params: Float32Array,
        eta_override: Option<f64>,
    ) -> Result<RaonDetailedProjection> {
        let (h, phi, e, rho, gamma) = self
            .inner
            .project_detailed(z_params.as_ref(), eta_override.map(|v| v as f32))
            .map_err(compute_err)?;
        Ok(RaonDetailedProjection {
            h: Float32Array::new(h),
            phi: Float32Array::new(phi),
            e: Float32Array::new(e),
            rho: rho as f64,
            gamma: gamma as f64,
        })
    }
}

#[napi]
pub struct NativeSinkhornKnoppProjector {
    inner: SinkhornKnoppProjector,
}

#[napi]
impl NativeSinkhornKnoppProjector {
    #[napi(constructor)]
    pub fn new(num_branches: u32, iters: Option<u32>) -> Result<Self> {
        Ok(Self {
            inner: SinkhornKnoppProjector::new(
                num_branches as usize,
                iters.unwrap_or(20) as usize,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi(getter)]
    pub fn method_name(&self) -> String {
        self.inner.method_name().to_string()
    }
    #[napi(getter)]
    pub fn num_branches(&self) -> u32 {
        self.inner.num_branches() as u32
    }
    #[napi(getter)]
    pub fn param_len(&self) -> u32 {
        self.inner.param_len() as u32
    }
    #[napi]
    pub fn project(&self, params: Float32Array) -> Result<Float32Array> {
        Ok(Float32Array::new(
            self.inner.project(params.as_ref()).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeManifoldHyperConnection {
    inner: ManifoldHyperConnection,
}

#[napi]
impl NativeManifoldHyperConnection {
    #[napi(factory)]
    pub fn raon_helmert(
        num_branches: u32,
        eta: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ManifoldHyperConnection::new_raon_helmert(
                num_branches as usize,
                eta.unwrap_or(0.0) as f32,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi(factory)]
    pub fn sinkhorn(num_branches: u32, iters: Option<u32>, seed: Option<BigInt>) -> Result<Self> {
        Ok(Self {
            inner: ManifoldHyperConnection::new_sinkhorn(
                num_branches as usize,
                iters.unwrap_or(20) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn mixing_matrix(&self) -> Result<Float32Array> {
        Ok(Float32Array::new(
            self.inner.mixing_matrix().map_err(compute_err)?,
        ))
    }
}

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
    inner: KvCache,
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

// ============================================================================
// Diffusion, Flow & Discrete Diffusion + Speculative Drafters
// ============================================================================

#[napi]
pub struct NativeNoiseFlowScheduler {
    inner: NoiseFlowScheduler,
}

#[napi]
impl NativeNoiseFlowScheduler {
    #[napi(factory)]
    pub fn rectified_flow(shift: Option<f64>) -> Result<Self> {
        Ok(Self {
            inner: NoiseFlowScheduler::rectified_flow(shift.unwrap_or(1.0) as f32)
                .map_err(compute_err)?,
        })
    }
    #[napi(factory)]
    pub fn ddim_default(num_train_steps: Option<u32>, eta: Option<f64>) -> Result<Self> {
        Ok(Self {
            inner: NoiseFlowScheduler::ddim_default(
                num_train_steps.unwrap_or(1000) as usize,
                eta.unwrap_or(0.0) as f32,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn timesteps(&self, num_inference_steps: u32) -> Result<Float32Array> {
        Ok(Float32Array::new(
            self.inner
                .timesteps(num_inference_steps as usize)
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn add_noise(
        &self,
        clean_x0: &NativeTensor,
        noise: &NativeTensor,
        t_norm: f64,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .add_noise(&ctx, clean_x0.tensor_ref()?, noise.tensor_ref()?, t_norm as f32)
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn step(
        &self,
        model_output: &NativeTensor,
        t_curr: f64,
        t_next: f64,
        x_t: &NativeTensor,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .step(
                    &ctx,
                    model_output.tensor_ref()?,
                    t_curr as f32,
                    t_next as f32,
                    x_t.tensor_ref()?,
                    None,
                )
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn sample_logit_normal_timesteps(
        &self,
        batch: u32,
        mean: Option<f64>,
        std: Option<f64>,
        seed: Option<BigInt>,
        step_idx: Option<BigInt>,
    ) -> Float32Array {
        Float32Array::new(NoiseFlowScheduler::sample_logit_normal_timesteps(
            batch as usize,
            mean.unwrap_or(0.0) as f32,
            std.unwrap_or(1.0) as f32,
            seed.map_or(42u64, |b| b.get_u64().1),
            step_idx.map_or(0u64, |b| b.get_u64().1),
        ))
    }
    #[napi]
    pub fn sinusoidal_timestep_embedding(
        &self,
        timesteps: Float32Array,
        dim: u32,
        max_period: Option<f64>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            NoiseFlowScheduler::sinusoidal_timestep_embedding(
                &ctx,
                timesteps.as_ref(),
                dim as usize,
                max_period.unwrap_or(10000.0) as f32,
            )
            .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeConditionedDiTBlock {
    inner: ConditionedDiTBlock,
}

#[napi]
impl NativeConditionedDiTBlock {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        d_cond: u32,
        n_heads: u32,
        d_ff: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = ConditionedDiTConfig::standard(
            d_model as usize,
            d_cond as usize,
            n_heads as usize,
            d_ff.unwrap_or(d_model * 4) as usize,
        );
        Ok(Self {
            inner: ConditionedDiTBlock::new(&ctx, &cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, hidden: &NativeTensor, cond: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_dit_with_overlay(
                    &ctx,
                    hidden.tensor_ref()?,
                    cond.tensor_ref()?,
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

#[napi(object)]
pub struct MaskedDiffusionElboResult {
    pub loss: f64,
    pub masked_count: u32,
}

#[napi(object)]
pub struct CorruptTokensResult {
    pub corrupted_ids: Vec<u32>,
    pub mask_flags: Vec<bool>,
}

#[napi]
pub struct NativeDiscreteDiffusionScheduler {
    inner: DiscreteDiffusionScheduler,
}

#[napi]
impl NativeDiscreteDiffusionScheduler {
    #[napi(factory)]
    pub fn llada_default(vocab_size: u32, mask_token_id: u32) -> Self {
        Self {
            inner: DiscreteDiffusionScheduler::llada_default(vocab_size as usize, mask_token_id),
        }
    }
    #[napi(factory)]
    pub fn diffusion_gemma_default(
        vocab_size: u32,
        mask_token_id: u32,
        block_size: u32,
    ) -> Self {
        Self {
            inner: DiscreteDiffusionScheduler::diffusion_gemma_default(
                vocab_size as usize,
                mask_token_id,
                block_size as usize,
            ),
        }
    }
    #[napi(factory)]
    pub fn tidar_default(vocab_size: u32, mask_token_id: u32) -> Self {
        Self {
            inner: DiscreteDiffusionScheduler::tidar_default(vocab_size as usize, mask_token_id),
        }
    }
    #[napi]
    pub fn forward_corrupt_tokens(
        &self,
        clean_ids: Vec<u32>,
        prompt_len: u32,
        t: f64,
        seed: Option<BigInt>,
    ) -> CorruptTokensResult {
        let (corrupted_ids, mask_flags) = self.inner.forward_corrupt_tokens(
            &clean_ids,
            prompt_len as usize,
            t as f32,
            seed.map_or(42u64, |b| b.get_u64().1),
        );
        CorruptTokensResult {
            corrupted_ids,
            mask_flags,
        }
    }
    #[napi]
    pub fn compute_masked_diffusion_elbo_loss(
        &self,
        logits: &NativeTensor,
        clean_ids: Vec<Vec<u32>>,
        mask_flags: Vec<Vec<bool>>,
        t: f64,
    ) -> Result<MaskedDiffusionElboResult> {
        let ctx = cpu_ctx()?;
        let (loss, masked_count) = self
            .inner
            .compute_masked_diffusion_elbo_loss(
                &ctx,
                logits.tensor_ref()?,
                &clean_ids,
                &mask_flags,
                t as f32,
            )
            .map_err(compute_err)?;
        Ok(MaskedDiffusionElboResult {
            loss: loss as f64,
            masked_count: masked_count as u32,
        })
    }
}

#[napi(object)]
pub struct MtpTrainingLossResult {
    pub total_loss: f64,
    pub depth_losses: Float32Array,
}

#[napi(object)]
pub struct DraftProposalInfo {
    pub draft_tokens: Vec<Vec<u32>>,
    pub step_confidences: Vec<Vec<f64>>,
    pub drafter_forward_passes: u32,
}

fn to_draft_info(prop: DraftProposal) -> DraftProposalInfo {
    DraftProposalInfo {
        draft_tokens: prop.draft_tokens,
        step_confidences: prop
            .step_confidences
            .into_iter()
            .map(|row| row.into_iter().map(|v| v as f64).collect())
            .collect(),
        drafter_forward_passes: prop.drafter_forward_passes as u32,
    }
}

#[napi]
pub struct NativeMtpModuleChain {
    inner: MtpModuleChain,
}

#[napi]
impl NativeMtpModuleChain {
    #[napi(constructor)]
    pub fn new(
        vocab_size: u32,
        d_model: u32,
        depth: Option<u32>,
        loss_weight: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: MtpModuleChain::new(
                &ctx,
                vocab_size as usize,
                d_model as usize,
                depth.unwrap_or(3) as usize,
                loss_weight.unwrap_or(0.3) as f32,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn propose_draft(
        &self,
        last_hidden: &NativeTensor,
        anchor_tokens: Vec<u32>,
        draft_len: Option<u32>,
    ) -> Result<DraftProposalInfo> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.tensor_ref()?.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler {
            draft_len: draft_len.unwrap_or(3) as usize,
        };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(to_draft_info(prop))
    }
    #[napi]
    pub fn compute_mtp_training_loss(
        &self,
        h_seq: &NativeTensor,
        token_ids: Vec<Vec<u32>>,
    ) -> Result<MtpTrainingLossResult> {
        let ctx = cpu_ctx()?;
        let (total_loss, depth_losses) = self
            .inner
            .compute_mtp_training_loss(&ctx, h_seq.tensor_ref()?, &token_ids)
            .map_err(compute_err)?;
        Ok(MtpTrainingLossResult {
            total_loss: total_loss as f64,
            depth_losses: Float32Array::new(depth_losses),
        })
    }
}

#[napi]
pub struct NativeDFlashBlockDiffusionDrafter {
    inner: DFlashBlockDiffusionDrafter,
}

#[napi]
impl NativeDFlashBlockDiffusionDrafter {
    #[napi(constructor)]
    pub fn new(
        vocab_size: u32,
        d_model: u32,
        block_len: Option<u32>,
        num_injected_layers: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: DFlashBlockDiffusionDrafter::new(
                &ctx,
                vocab_size as usize,
                d_model as usize,
                block_len.unwrap_or(4) as usize,
                num_injected_layers.unwrap_or(2) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn propose_draft(
        &self,
        last_hidden: &NativeTensor,
        anchor_tokens: Vec<u32>,
        draft_len: Option<u32>,
    ) -> Result<DraftProposalInfo> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.tensor_ref()?.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler {
            draft_len: draft_len.unwrap_or(4) as usize,
        };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(to_draft_info(prop))
    }
}

#[napi]
pub struct NativeDSparkConfidenceDrafter {
    inner: DSparkConfidenceDrafter,
}

#[napi]
impl NativeDSparkConfidenceDrafter {
    #[napi(constructor)]
    pub fn new(
        vocab_size: u32,
        d_model: u32,
        low_rank: Option<u32>,
        max_steps: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: DSparkConfidenceDrafter::new(
                &ctx,
                vocab_size as usize,
                d_model as usize,
                low_rank.unwrap_or(16) as usize,
                max_steps.unwrap_or(6) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn propose_draft(
        &self,
        last_hidden: &NativeTensor,
        anchor_tokens: Vec<u32>,
        draft_len: Option<u32>,
    ) -> Result<DraftProposalInfo> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.tensor_ref()?.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler {
            draft_len: draft_len.unwrap_or(4) as usize,
        };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(to_draft_info(prop))
    }
}

// ============================================================================
// Graph Neural Networks & Neuromorphic SNN & Embodied
// ============================================================================

#[napi]
pub struct NativeGraphBatch {
    inner: GraphBatch,
}

#[napi]
impl NativeGraphBatch {
    #[napi(constructor)]
    pub fn new(
        num_nodes: u32,
        edge_src: Vec<u32>,
        edge_dst: Vec<u32>,
        node_graph_id: Option<Vec<u32>>,
        num_graphs: Option<u32>,
    ) -> Self {
        let nn = num_nodes as usize;
        Self {
            inner: GraphBatch {
                num_nodes: nn,
                edge_src: edge_src.into_iter().map(|i| i as usize).collect(),
                edge_dst: edge_dst.into_iter().map(|i| i as usize).collect(),
                edge_attr: None,
                edge_type: None,
                node_graph_id: node_graph_id
                    .map(|v| v.into_iter().map(|i| i as usize).collect())
                    .unwrap_or_else(|| vec![0; nn]),
                num_graphs: num_graphs.unwrap_or(1).max(1) as usize,
            },
        }
    }
    #[napi(getter)]
    pub fn num_nodes(&self) -> u32 {
        self.inner.num_nodes as u32
    }
    #[napi(getter)]
    pub fn num_edges(&self) -> u32 {
        self.inner.edge_src.len() as u32
    }
    #[napi]
    pub fn set_edge_attr(&mut self, edge_attr: &NativeTensor) -> Result<()> {
        self.inner.edge_attr = Some(edge_attr.tensor_ref()?.clone());
        Ok(())
    }
    #[napi]
    pub fn set_edge_type(&mut self, edge_type: Vec<u32>) {
        self.inner.edge_type = Some(edge_type.into_iter().map(|t| t as usize).collect());
    }
}

#[napi]
pub struct NativeGcnConv {
    inner: GcnConv,
}
#[napi]
impl NativeGcnConv {
    #[napi(constructor)]
    pub fn new(in_features: u32, out_features: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GcnConv::new(&ctx, in_features as usize, out_features as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(
        &self,
        x: &NativeTensor,
        edge_src: &NativeTensor,
        edge_dst: &NativeTensor,
        edge_weight: &NativeTensor,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(
                    &ctx,
                    x.tensor_ref()?,
                    edge_src.tensor_ref()?,
                    edge_dst.tensor_ref()?,
                    edge_weight.tensor_ref()?,
                )
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGatV2Conv {
    inner: GatV2Conv,
}
#[napi]
impl NativeGatV2Conv {
    #[napi(constructor)]
    pub fn new(
        in_dim: u32,
        out_head_dim: u32,
        num_heads: u32,
        neg_slope: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GatV2Conv::new(
                &ctx,
                in_dim as usize,
                out_head_dim as usize,
                num_heads as usize,
                neg_slope.unwrap_or(0.2) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGraphSageConv {
    inner: GraphSageConv,
}
#[napi]
impl NativeGraphSageConv {
    #[napi(constructor)]
    pub fn new(
        in_dim: u32,
        out_dim: u32,
        agg: Option<String>,
        l2_normalize: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GraphSageConv::new(
                &ctx,
                in_dim as usize,
                out_dim as usize,
                parse_scatter_reduce(agg.as_deref().unwrap_or("mean"))?,
                l2_normalize.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGinConv {
    inner: GinConv,
}
#[napi]
impl NativeGinConv {
    #[napi(constructor)]
    pub fn new(
        in_dim: u32,
        hidden_dim: u32,
        out_dim: u32,
        init_eps: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GinConv::new(
                &ctx,
                in_dim as usize,
                hidden_dim as usize,
                out_dim as usize,
                init_eps.unwrap_or(0.0) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGraphTransformerGpsBlock {
    inner: GraphTransformerGpsBlock,
}
#[napi]
impl NativeGraphTransformerGpsBlock {
    #[napi(constructor)]
    pub fn new(
        hidden_size: u32,
        num_heads: u32,
        ffn_hidden: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GraphTransformerGpsBlock::new(
                &ctx,
                hidden_size as usize,
                num_heads as usize,
                ffn_hidden.unwrap_or(hidden_size * 2) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_graph(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeLifNeuron {
    inner: LifNeuron,
}
#[napi]
impl NativeLifNeuron {
    #[napi(constructor)]
    pub fn new(beta: Option<f64>, threshold: Option<f64>, surrogate_alpha: Option<f64>) -> Self {
        Self {
            inner: LifNeuron {
                beta: beta.unwrap_or(0.9) as f32,
                threshold: threshold.unwrap_or(1.0) as f32,
                surrogate_alpha: surrogate_alpha.unwrap_or(2.0) as f32,
            },
        }
    }
    #[napi]
    pub fn step(&self, x: &NativeTensor, v_prev: &NativeTensor) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (sp, vn) = self
            .inner
            .step_infer(&ctx, x.tensor_ref()?, v_prev.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(sp),
            NativeTensor::from_inner(vn),
        ])
    }
}

#[napi]
pub struct NativePlifSequenceResult {
    spikes: Vec<DenseTensor>,
    final_v: DenseTensor,
}

#[napi]
impl NativePlifSequenceResult {
    #[napi]
    pub fn spikes(&self) -> Vec<NativeTensor> {
        self.spikes
            .iter()
            .cloned()
            .map(NativeTensor::from_inner)
            .collect()
    }
    #[napi]
    pub fn final_v(&self) -> NativeTensor {
        NativeTensor::from_inner(self.final_v.clone())
    }
}

#[napi]
pub struct NativePlifNeuron {
    inner: PlifNeuron,
}
#[napi]
impl NativePlifNeuron {
    #[napi(constructor)]
    pub fn new(
        num_neurons: u32,
        init_beta: Option<f64>,
        threshold: Option<f64>,
        surrogate: Option<String>,
        surrogate_alpha: Option<f64>,
        reset_mode: Option<String>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: PlifNeuron::new(
                &ctx,
                num_neurons as usize,
                init_beta.unwrap_or(0.9) as f32,
                threshold.unwrap_or(1.0) as f32,
                parse_surrogate(surrogate.as_deref().unwrap_or("fast_sigmoid"))?,
                surrogate_alpha.unwrap_or(4.0) as f32,
                parse_reset_mode(reset_mode.as_deref().unwrap_or("soft"))?,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn step(&self, x: &NativeTensor, v_prev: &NativeTensor) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (s, vn, vp) = self
            .inner
            .step(&ctx, x.tensor_ref()?, v_prev.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(s),
            NativeTensor::from_inner(vn),
            NativeTensor::from_inner(vp),
        ])
    }
    #[napi]
    pub fn effective_betas(&self) -> Result<Float32Array> {
        let ctx = cpu_ctx()?;
        Ok(Float32Array::new(
            self.inner.effective_betas(&ctx).map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn forward_sequence(
        &self,
        inputs: Vec<&NativeTensor>,
    ) -> Result<NativePlifSequenceResult> {
        let ctx = cpu_ctx()?;
        let mut owned = Vec::with_capacity(inputs.len());
        for t in &inputs {
            owned.push(t.tensor_ref()?.clone());
        }
        let (spikes, final_v, _, _) = self
            .inner
            .forward_sequence(&ctx, &owned)
            .map_err(compute_err)?;
        Ok(NativePlifSequenceResult { spikes, final_v })
    }
}

#[napi]
pub struct NativeAlifNeuron {
    inner: AlifNeuron,
}
#[napi]
impl NativeAlifNeuron {
    #[napi(constructor)]
    pub fn new(
        beta_mem: Option<f64>,
        rho_adapt: Option<f64>,
        base_threshold: Option<f64>,
        beta_adapt: Option<f64>,
        reset_mode: Option<String>,
    ) -> Result<Self> {
        Ok(Self {
            inner: AlifNeuron::new(
                beta_mem.unwrap_or(0.9) as f32,
                rho_adapt.unwrap_or(0.95) as f32,
                base_threshold.unwrap_or(1.0) as f32,
                beta_adapt.unwrap_or(0.2) as f32,
                parse_reset_mode(reset_mode.as_deref().unwrap_or("soft"))?,
            ),
        })
    }
    #[napi]
    pub fn step(
        &self,
        x: &NativeTensor,
        v_prev: &NativeTensor,
        a_prev: &NativeTensor,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (s, vn, an, th) = self
            .inner
            .step(&ctx, x.tensor_ref()?, v_prev.tensor_ref()?, a_prev.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(s),
            NativeTensor::from_inner(vn),
            NativeTensor::from_inner(an),
            NativeTensor::from_inner(th),
        ])
    }
}

#[napi]
pub struct NativeAelifNeuron {
    inner: AelifNeuron,
}
#[napi]
impl NativeAelifNeuron {
    #[napi(constructor)]
    pub fn new(
        num_neurons: u32,
        preset: Option<String>,
        surrogate: Option<String>,
        surrogate_alpha: Option<f64>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let p = match preset
            .as_deref()
            .unwrap_or("adapting")
            .to_ascii_lowercase()
            .as_str()
        {
            "adapting" | "regular_spiking" | "rs" => AelifParams::adapting(),
            "bursting" => AelifParams::bursting(),
            "tonic" => AelifParams::tonic(),
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown AELIF preset '{other}'"),
                ))
            }
        };
        Ok(Self {
            inner: AelifNeuron::new(
                &ctx,
                num_neurons as usize,
                p,
                parse_surrogate(surrogate.as_deref().unwrap_or("fast_sigmoid"))?,
                surrogate_alpha.unwrap_or(4.0) as f32,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn step(
        &self,
        current: &NativeTensor,
        v_prev: &NativeTensor,
        w_prev: &NativeTensor,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (s, vn, wn, vp) = self
            .inner
            .step(&ctx, current.tensor_ref()?, v_prev.tensor_ref()?, w_prev.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(s),
            NativeTensor::from_inner(vn),
            NativeTensor::from_inner(wn),
            NativeTensor::from_inner(vp),
        ])
    }
}

#[napi(object)]
pub struct IzhikevichInitState {
    pub v: Float32Array,
    pub u: Float32Array,
}

#[napi(object)]
pub struct IzhikevichStepResult {
    pub spikes: Float32Array,
    pub v: Float32Array,
    pub u: Float32Array,
}

#[napi]
pub struct NativeIzhikevichNeuron {
    inner: IzhikevichNeuron,
}
#[napi]
impl NativeIzhikevichNeuron {
    #[napi(factory)]
    pub fn regular_spiking() -> Self {
        Self {
            inner: IzhikevichNeuron::regular_spiking(),
        }
    }
    #[napi(factory)]
    pub fn fast_spiking() -> Self {
        Self {
            inner: IzhikevichNeuron::fast_spiking(),
        }
    }
    #[napi(factory)]
    pub fn chattering() -> Self {
        Self {
            inner: IzhikevichNeuron::chattering(),
        }
    }
    #[napi]
    pub fn init_state(&self, n: u32) -> IzhikevichInitState {
        let (v, u) = self.inner.init_state(n as usize);
        IzhikevichInitState {
            v: Float32Array::new(v),
            u: Float32Array::new(u),
        }
    }
    #[napi]
    pub fn step(
        &self,
        i_ext: Float32Array,
        v: Float32Array,
        u: Float32Array,
    ) -> Result<IzhikevichStepResult> {
        let mut v_vec = v.as_ref().to_vec();
        let mut u_vec = u.as_ref().to_vec();
        let sp = self
            .inner
            .step(i_ext.as_ref(), &mut v_vec, &mut u_vec)
            .map_err(compute_err)?;
        Ok(IzhikevichStepResult {
            spikes: Float32Array::new(sp),
            v: Float32Array::new(v_vec),
            u: Float32Array::new(u_vec),
        })
    }
}

#[napi]
pub struct NativeSpikformerBlock {
    inner: SpikformerBlock,
}
#[napi]
impl NativeSpikformerBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden_size: u32,
        num_heads: u32,
        ffn_hidden: Option<u32>,
        num_timesteps: Option<u32>,
        beta: Option<f64>,
        threshold: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = SpikformerConfig {
            hidden_size: hidden_size as usize,
            num_heads: num_heads as usize,
            ffn_hidden: ffn_hidden.unwrap_or(hidden_size * 2) as usize,
            num_timesteps: num_timesteps.unwrap_or(4) as usize,
            beta: beta.unwrap_or(0.9) as f32,
            threshold: threshold.unwrap_or(1.0) as f32,
        };
        Ok(Self {
            inner: SpikformerBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeBitPackedEventsResult {
    output: DenseTensor,
    active_events: u32,
    density: f64,
}

#[napi]
impl NativeBitPackedEventsResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }
    #[napi(getter)]
    pub fn active_events(&self) -> u32 {
        self.active_events
    }
    #[napi(getter)]
    pub fn density(&self) -> f64 {
        self.density
    }
}

#[napi]
pub struct NativeBitPackedSpikeLinear {
    inner: BitPackedSpikeLinear,
}
#[napi]
impl NativeBitPackedSpikeLinear {
    #[napi(constructor)]
    pub fn new(
        in_features: u32,
        out_features: u32,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: BitPackedSpikeLinear::new(
                &ctx,
                in_features as usize,
                out_features as usize,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, spikes: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let (y, _active, _density) = self
            .inner
            .forward_events(&ctx, spikes.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(y))
    }
    #[napi]
    pub fn forward_events(&self, spikes: &NativeTensor) -> Result<NativeBitPackedEventsResult> {
        let ctx = cpu_ctx()?;
        let (output, active, density) = self
            .inner
            .forward_events(&ctx, spikes.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeBitPackedEventsResult {
            output,
            active_events: active as u32,
            density: density as f64,
        })
    }
}

#[napi]
pub struct NativeEpropLinear {
    inner: EpropLinear,
}
#[napi]
impl NativeEpropLinear {
    #[napi(constructor)]
    pub fn new(
        in_features: u32,
        out_features: u32,
        beta_mem: Option<f64>,
        threshold: Option<f64>,
        seed: Option<BigInt>,
    ) -> Self {
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Self {
            inner: EpropLinear::new(
                in_features as usize,
                out_features as usize,
                beta_mem.unwrap_or(0.9) as f32,
                threshold.unwrap_or(1.0) as f32,
                &mut rng,
            ),
        }
    }
    #[napi]
    pub fn step_and_accumulate(
        &mut self,
        x_pre: Float32Array,
        learning_signal: Option<Float32Array>,
    ) -> Result<Float32Array> {
        let ls = learning_signal.as_ref().map(|a| a.as_ref());
        Ok(Float32Array::new(
            self.inner
                .step_and_accumulate(x_pre.as_ref(), ls)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeStdpSynapse {
    inner: StdpSynapse,
}
#[napi]
impl NativeStdpSynapse {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_features: u32,
        out_features: u32,
        init_weight: Option<f64>,
        decay_pre: Option<f64>,
        decay_post: Option<f64>,
        a_plus: Option<f64>,
        a_minus: Option<f64>,
    ) -> Self {
        Self {
            inner: StdpSynapse::new(
                in_features as usize,
                out_features as usize,
                init_weight.unwrap_or(0.5) as f32,
                decay_pre.unwrap_or(0.9) as f32,
                decay_post.unwrap_or(0.9) as f32,
                a_plus.unwrap_or(0.01) as f32,
                a_minus.unwrap_or(0.01) as f32,
            ),
        }
    }
    #[napi]
    pub fn update(&mut self, s_pre: Float32Array, s_post: Float32Array) -> Result<()> {
        self.inner
            .update(s_pre.as_ref(), s_post.as_ref())
            .map_err(compute_err)
    }
    #[napi]
    pub fn weight(&self) -> Float32Array {
        Float32Array::new(self.inner.weight.clone())
    }
}

#[napi]
pub struct NativeActionConditionedDynamics {
    inner: ActionConditionedDynamics,
}
#[napi]
impl NativeActionConditionedDynamics {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_latent: u32,
        d_action: u32,
        d_cond: u32,
        n_heads: u32,
        d_ff: Option<u32>,
        with_reward_head: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = ActionConditionedDynamicsConfig {
            d_latent: d_latent as usize,
            d_action: d_action as usize,
            d_cond: d_cond as usize,
            n_heads: n_heads as usize,
            d_ff: d_ff.unwrap_or(d_latent * 2) as usize,
            with_reward_head: with_reward_head.unwrap_or(true),
            norm_eps: 1e-5,
        };
        Ok(Self {
            inner: ActionConditionedDynamics::new(&ctx, &cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn step_dynamics(
        &self,
        latent: &NativeTensor,
        action: &NativeTensor,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (next_z, rew) = self
            .inner
            .step_dynamics_with_overlay(
                &ctx,
                latent.tensor_ref()?,
                action.tensor_ref()?,
                None,
                None,
                None,
                "",
                &NoopParamOverlay,
            )
            .map_err(compute_err)?;
        let mut out = vec![NativeTensor::from_inner(next_z)];
        if let Some(r) = rew {
            out.push(NativeTensor::from_inner(r));
        }
        Ok(out)
    }
}

#[napi]
pub struct NativeContinuousActionHead {
    inner: ContinuousActionHead,
}
#[napi]
impl NativeContinuousActionHead {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_cond: u32,
        d_hidden: u32,
        horizon: u32,
        action_dim: u32,
        mode: Option<String>,
        limit: Option<f64>,
        max_delta: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let m = match mode
            .as_deref()
            .unwrap_or("direct")
            .to_ascii_lowercase()
            .as_str()
        {
            "direct" | "direct_regression" => ActionHeadMode::DirectRegression,
            "flow" | "flow_velocity" => ActionHeadMode::FlowVelocity,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown action mode '{other}'"),
                ))
            }
        };
        let safety = ActionSafetyConfig::symmetric(
            action_dim as usize,
            limit.unwrap_or(1.0) as f32,
            max_delta.map(|d| d as f32),
        )
        .map_err(compute_err)?;
        Ok(Self {
            inner: ContinuousActionHead::new(
                &ctx,
                d_cond as usize,
                d_hidden as usize,
                horizon as usize,
                action_dim as usize,
                m,
                safety,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, cond: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_action_with_overlay(
                    &ctx,
                    cond.tensor_ref()?,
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

// ============================================================================
// Spatial, Norm, Pooling, Padding, Dropout & Activation Layers
// ============================================================================

#[napi]
pub struct NativeBatchNorm1d {
    inner: BatchNorm1d,
}

#[napi]
impl NativeBatchNorm1d {
    #[napi(constructor)]
    pub fn new(num_features: u32, momentum: Option<f64>, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: BatchNorm1d::new(
                &ctx,
                num_features as usize,
                momentum.unwrap_or(0.1) as f32,
                eps.unwrap_or(1e-5) as f32,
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
pub struct NativeBatchNorm2d {
    inner: BatchNorm2d,
}

#[napi]
impl NativeBatchNorm2d {
    #[napi(constructor)]
    pub fn new(num_features: u32, momentum: Option<f64>, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: BatchNorm2d::new(
                &ctx,
                num_features as usize,
                momentum.unwrap_or(0.1) as f32,
                eps.unwrap_or(1e-5) as f32,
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
pub struct NativeInstanceNorm2d {
    inner: InstanceNorm2d,
}

#[napi]
impl NativeInstanceNorm2d {
    #[napi(constructor)]
    pub fn new(num_features: u32, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: InstanceNorm2d::new(&ctx, num_features as usize, eps.unwrap_or(1e-5) as f32)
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
pub struct NativeRunningNormStats {
    inner: RunningNormStats,
}

#[napi]
impl NativeRunningNormStats {
    #[napi(constructor)]
    pub fn new(num_features: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: RunningNormStats::new(&ctx, num_features as usize).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn running_mean(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.running_mean.clone())
    }

    #[napi]
    pub fn running_var(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inner.running_var.clone())
    }
}

#[napi]
pub struct NativeConv3d {
    inner: Conv3d,
}

#[napi]
impl NativeConv3d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let ks = parse_usize3(&kernel_size, "kernel_size")?;
        let st = match stride {
            Some(v) => parse_usize3(&v, "stride")?,
            None => [1, 1, 1],
        };
        let pd = match padding {
            Some(v) => parse_usize3(&v, "padding")?,
            None => [0, 0, 0],
        };
        Ok(Self {
            inner: Conv3d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                ks,
                st,
                pd,
                bias.unwrap_or(true),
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
pub struct NativeConvTranspose2d {
    inner: ConvTranspose2d,
}

#[napi]
impl NativeConvTranspose2d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let ks = parse_usize2(&kernel_size, "kernel_size")?;
        let st = match stride {
            Some(v) => parse_usize2(&v, "stride")?,
            None => [1, 1],
        };
        let pd = match padding {
            Some(v) => parse_usize2(&v, "padding")?,
            None => [0, 0],
        };
        Ok(Self {
            inner: ConvTranspose2d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                ks,
                st,
                pd,
                bias.unwrap_or(true),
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
pub struct NativeMaxPool2d {
    inner: MaxPool2d,
}

#[napi]
impl NativeMaxPool2d {
    #[napi(constructor)]
    pub fn new(
        kernel: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
    ) -> Result<Self> {
        let k = parse_usize2(&kernel, "kernel")?;
        let st = match stride {
            Some(v) => parse_usize2(&v, "stride")?,
            None => k,
        };
        let pd = match padding {
            Some(v) => parse_usize2(&v, "padding")?,
            None => [0, 0],
        };
        Ok(Self {
            inner: MaxPool2d::new(k, st, pd),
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
pub struct NativeAvgPool2d {
    inner: AvgPool2d,
}

#[napi]
impl NativeAvgPool2d {
    #[napi(constructor)]
    pub fn new(
        kernel: Vec<u32>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
    ) -> Result<Self> {
        let k = parse_usize2(&kernel, "kernel")?;
        let st = match stride {
            Some(v) => parse_usize2(&v, "stride")?,
            None => k,
        };
        let pd = match padding {
            Some(v) => parse_usize2(&v, "padding")?,
            None => [0, 0],
        };
        Ok(Self {
            inner: AvgPool2d::new(k, st, pd),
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
pub struct NativeAdaptiveAvgPool2d {
    inner: AdaptiveAvgPool2d,
}

#[napi]
impl NativeAdaptiveAvgPool2d {
    #[napi(constructor)]
    pub fn new(out_hw: Vec<u32>) -> Result<Self> {
        let hw = parse_usize2(&out_hw, "out_hw")?;
        Ok(Self {
            inner: AdaptiveAvgPool2d::new(hw),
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
pub struct NativeUpsample2d {
    inner: Upsample2d,
}

#[napi]
impl NativeUpsample2d {
    #[napi(constructor)]
    pub fn new(
        out_hw: Vec<u32>,
        mode: Option<String>,
        align_corners: Option<bool>,
    ) -> Result<Self> {
        let hw = parse_usize2(&out_hw, "out_hw")?;
        let m = match mode
            .as_deref()
            .unwrap_or("bilinear")
            .to_ascii_lowercase()
            .as_str()
        {
            "nearest" => InterpolateMode::Nearest,
            "bilinear" => InterpolateMode::Bilinear,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown upsample mode '{other}'"),
                ))
            }
        };
        Ok(Self {
            inner: Upsample2d::new(hw, m, align_corners.unwrap_or(false)),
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
pub struct NativePixelShuffle {
    inner: PixelShuffle,
}

#[napi]
impl NativePixelShuffle {
    #[napi(constructor)]
    pub fn new(upscale_factor: u32) -> Self {
        Self {
            inner: PixelShuffle::new(upscale_factor as usize),
        }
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
pub struct NativePixelUnshuffle {
    inner: PixelUnshuffle,
}

#[napi]
impl NativePixelUnshuffle {
    #[napi(constructor)]
    pub fn new(downscale_factor: u32) -> Self {
        Self {
            inner: PixelUnshuffle::new(downscale_factor as usize),
        }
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
pub struct NativePad2d {
    inner: Pad2d,
}

#[napi]
impl NativePad2d {
    #[napi(constructor)]
    pub fn new(pad: Vec<u32>, mode: Option<String>) -> Result<Self> {
        let p = parse_usize4(&pad, "pad")?;
        let inner = match mode
            .as_deref()
            .unwrap_or("zero")
            .to_ascii_lowercase()
            .as_str()
        {
            "zero" | "constant" => Pad2d::zero(p),
            "reflect" | "reflection" => Pad2d::reflection(p),
            "replicate" | "replication" => Pad2d::replication(p),
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown pad mode '{other}'"),
                ))
            }
        };
        Ok(Self { inner })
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
pub struct NativeDropout {
    inner: Dropout,
}

#[napi]
impl NativeDropout {
    #[napi(constructor)]
    pub fn new(p: Option<f64>) -> Self {
        Self {
            inner: Dropout {
                p: p.unwrap_or(0.5) as f32,
            },
        }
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
pub struct NativeDropout2d {
    inner: Dropout2d,
}

#[napi]
impl NativeDropout2d {
    #[napi(constructor)]
    pub fn new(p: Option<f64>) -> Self {
        Self {
            inner: Dropout2d::new(p.unwrap_or(0.5) as f32),
        }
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
pub struct NativeDropPath {
    inner: DropPath,
}

#[napi]
impl NativeDropPath {
    #[napi(constructor)]
    pub fn new(drop_prob: Option<f64>) -> Self {
        Self {
            inner: DropPath::new(drop_prob.unwrap_or(0.1) as f32),
        }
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
pub struct NativePReLU {
    inner: PReLU,
}

#[napi]
impl NativePReLU {
    #[napi(constructor)]
    pub fn new(num_parameters: Option<u32>, init: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: PReLU::new(
                &ctx,
                num_parameters.unwrap_or(1) as usize,
                init.unwrap_or(0.25) as f32,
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
pub struct NativeFlatten {
    inner: Flatten,
}

#[napi]
impl NativeFlatten {
    #[napi(constructor)]
    pub fn new(start_dim: Option<u32>) -> Self {
        Self {
            inner: Flatten {
                start_dim: start_dim.unwrap_or(1) as usize,
            },
        }
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

// ============================================================================
// Llama Sub-Blocks, Q4_0 Quantized Llama, H-Net, Scientific, Sparse 3D & RNNs
// ============================================================================

#[napi]
pub struct NativeLlamaConfig {
    pub(crate) inner: LlamaConfig,
}

#[napi]
impl NativeLlamaConfig {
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
    ) -> Result<Self> {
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
        Ok(Self { inner: cfg })
    }

    #[napi(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.inner.vocab_size as u32
    }
    #[napi(getter)]
    pub fn d_model(&self) -> u32 {
        self.inner.d_model as u32
    }
    #[napi(getter)]
    pub fn n_layers(&self) -> u32 {
        self.inner.n_layers as u32
    }
    #[napi(getter)]
    pub fn n_heads(&self) -> u32 {
        self.inner.n_heads as u32
    }
    #[napi(getter)]
    pub fn n_kv_heads(&self) -> u32 {
        self.inner.n_kv_heads as u32
    }
    #[napi(getter)]
    pub fn d_ff(&self) -> u32 {
        self.inner.d_ff as u32
    }
    #[napi(getter)]
    pub fn rope_theta(&self) -> f64 {
        self.inner.rope_theta as f64
    }
    #[napi(getter)]
    pub fn rms_eps(&self) -> f64 {
        self.inner.rms_eps as f64
    }
}

#[napi]
pub struct NativeLlamaBlock {
    inner: LlamaBlock,
}

#[napi]
impl NativeLlamaBlock {
    #[napi(constructor)]
    pub fn new(cfg: &NativeLlamaConfig, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: LlamaBlock::new(&ctx, &cfg.inner, &mut rng).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, 0, None)
                .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn num_params(&self) -> u32 {
        let mut out = Vec::new();
        self.inner.append_named_params(0, &mut out);
        out.len() as u32
    }
}

#[napi]
pub struct NativeQuantizedLinearQ40 {
    inner: QuantizedLinearQ4_0,
}

#[napi]
impl NativeQuantizedLinearQ40 {
    #[napi(factory)]
    pub fn from_f32_weights(
        weights: Float32Array,
        out_features: u32,
        in_features: u32,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let qt = QuantizedTensorQ4_0::quantize_from_f32(
            &ctx,
            out_features as usize,
            in_features as usize,
            weights.as_ref(),
        )
        .map_err(compute_err)?;
        Ok(Self {
            inner: QuantizedLinearQ4_0 { weight: qt },
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeQuantizedLlamaForCausalLM {
    inner: QuantizedLlamaForCausalLM,
}

#[napi]
impl NativeQuantizedLlamaForCausalLM {
    #[napi(factory)]
    pub fn load_gguf_mmap(path: String) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let inner = QuantizedLlamaForCausalLM::load_gguf_mmap(&path, &ctx)
            .map_err(|e| Error::from_reason(format!("quantized llama gguf error: {e:?}")))?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn forward(&self, tokens: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, tokens.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn prefill(&self, prompt: &NativeTensor, cache: &mut NativeKvCache) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .prefill(&ctx, prompt.tensor_ref()?, &mut cache.inner)
                .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn decode_step(
        &self,
        next_token_ids: &NativeTensor,
        cache: &mut NativeKvCache,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .decode_step(&ctx, next_token_ids.tensor_ref()?, &mut cache.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeHNetForwardResult {
    output: DenseTensor,
    boundary_probs: Vec<f32>,
}

#[napi]
impl NativeHNetForwardResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }

    #[napi(getter)]
    pub fn boundary_probs(&self) -> Float32Array {
        Float32Array::new(self.boundary_probs.clone())
    }
}

#[napi]
pub struct NativeHNetBlock {
    inner: HNetBlock,
}

#[napi]
impl NativeHNetBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_byte: u32,
        d_main: u32,
        n_main_heads: u32,
        n_main_kv_heads: Option<u32>,
        d_ff_byte: Option<u32>,
        d_ff_main: Option<u32>,
        boundary_threshold: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = HNetConfig {
            d_byte: d_byte as usize,
            d_main: d_main as usize,
            n_main_heads: n_main_heads as usize,
            n_main_kv_heads: n_main_kv_heads.unwrap_or(n_main_heads) as usize,
            d_ff_byte: d_ff_byte.unwrap_or(d_byte * 2) as usize,
            d_ff_main: d_ff_main.unwrap_or(d_main * 2) as usize,
            boundary_threshold: boundary_threshold.unwrap_or(0.5) as f32,
            norm_eps: 1e-5,
        };
        Ok(Self {
            inner: HNetBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, hidden: &NativeTensor) -> Result<NativeHNetForwardResult> {
        let ctx = cpu_ctx()?;
        let (output, boundary_probs) = self
            .inner
            .forward_hnet_with_overlay(&ctx, hidden.tensor_ref()?, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(NativeHNetForwardResult {
            output,
            boundary_probs,
        })
    }
}

#[napi]
pub struct NativeHNetRaggedBackbone {
    inner: HNetRaggedBackbone,
}

#[napi]
impl NativeHNetRaggedBackbone {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_main: u32,
        n_heads: Option<u32>,
        n_kv_heads: Option<u32>,
        d_ff: Option<u32>,
        norm_eps: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let nh = n_heads.unwrap_or(2) as usize;
        let nkvh = n_kv_heads.unwrap_or(nh as u32) as usize;
        let ff = d_ff.unwrap_or(d_main * 2) as usize;
        Ok(Self {
            inner: HNetRaggedBackbone::new(
                &ctx,
                d_main as usize,
                nh,
                nkvh,
                ff,
                norm_eps.unwrap_or(1e-5) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward_ragged(&self, packed: &NativeTensor, cu_seqlens: Vec<i32>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let cu = i32_tensor_from_slice(&ctx, &[cu_seqlens.len() as i64], &cu_seqlens)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_ragged(&ctx, packed.tensor_ref()?, &cu, "", &NoopParamOverlay)
                .map_err(compute_err)?,
        ))
    }
}

#[napi(object)]
pub struct DynamicChunkRouteResult {
    pub probs: Float32Array,
    pub boundaries: Vec<bool>,
}

#[napi]
pub struct NativeDynamicChunkRouter {
    inner: DynamicChunkRouter,
}

#[napi]
impl NativeDynamicChunkRouter {
    #[napi(constructor)]
    pub fn new(d_byte: u32, threshold: Option<f64>, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: DynamicChunkRouter::new(
                &ctx,
                d_byte as usize,
                threshold.unwrap_or(0.5) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn route(&self, h: &NativeTensor) -> Result<DynamicChunkRouteResult> {
        let ctx = cpu_ctx()?;
        let (probs, boundaries) = self
            .inner
            .route(&ctx, h.tensor_ref()?, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(DynamicChunkRouteResult {
            probs: Float32Array::new(probs),
            boundaries,
        })
    }
}

#[napi]
pub struct NativeFno2dBlock {
    inner: Fno2dBlock,
}

#[napi]
impl NativeFno2dBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        channels: u32,
        grid_h: u32,
        grid_w: u32,
        modes_h: u32,
        modes_w: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: Fno2dBlock::new(
                &ctx,
                channels as usize,
                grid_h as usize,
                grid_w as usize,
                modes_h as usize,
                modes_w as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_grid(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeTttLinearBlock {
    inner: TttLinearBlock,
}

#[napi]
impl NativeTttLinearBlock {
    #[napi(constructor)]
    pub fn new(
        hidden_size: u32,
        mini_batch_size: Option<u32>,
        base_lr: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: TttLinearBlock::new(
                &ctx,
                hidden_size as usize,
                mini_batch_size.unwrap_or(4) as usize,
                base_lr.unwrap_or(0.1) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (y, w, b) = self
            .inner
            .forward_adapt(&ctx, x.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(y),
            NativeTensor::from_inner(w),
            NativeTensor::from_inner(b),
        ])
    }
}

#[napi]
pub struct NativeDeformConv2d {
    inner: DeformConv2d,
}

#[napi]
impl NativeDeformConv2d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Option<Vec<u32>>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let ks = match kernel_size {
            Some(v) => parse_usize2(&v, "kernel_size")?,
            None => [3, 3],
        };
        let st = match stride {
            Some(v) => parse_usize2(&v, "stride")?,
            None => [1, 1],
        };
        let pd = match padding {
            Some(v) => parse_usize2(&v, "padding")?,
            None => [1, 1],
        };
        Ok(Self {
            inner: DeformConv2d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                ks,
                st,
                pd,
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
pub struct NativeSpectralConv1d {
    inner: SpectralConv1d,
}

#[napi]
impl NativeSpectralConv1d {
    #[napi(constructor)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        modes: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SpectralConv1d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                modes as usize,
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
pub struct NativeSpectralConv2d {
    inner: SpectralConv2d,
}

#[napi]
impl NativeSpectralConv2d {
    #[napi(constructor)]
    pub fn new(
        c_in: u32,
        c_out: u32,
        modes_h: u32,
        modes_w: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SpectralConv2d::new(
                &ctx,
                c_in as usize,
                c_out as usize,
                modes_h as usize,
                modes_w as usize,
                &mut rng,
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
pub struct NativeEquivariantTpLayer {
    inner: EquivariantTpLayer,
}

#[napi]
impl NativeEquivariantTpLayer {
    #[napi(constructor)]
    pub fn new(in_channels: u32, out_channels: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: EquivariantTpLayer::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor, coords: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, coords.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeVoxelRulebook {
    inner: VoxelRulebook,
}

#[napi]
impl NativeVoxelRulebook {
    #[napi(factory)]
    pub fn build(coords: Vec<Vec<i32>>, kernel_size: Vec<u32>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut c4: Vec<[i32; 4]> = Vec::with_capacity(coords.len());
        for row in &coords {
            if row.len() != 4 {
                return Err(Error::new(
                    Status::InvalidArg,
                    "each coordinate row must have length 4 [b, x, y, z]",
                ));
            }
            c4.push([row[0], row[1], row[2], row[3]]);
        }
        let ks = parse_usize3(&kernel_size, "kernel_size")?;
        let inner = VoxelRulebook::build(&ctx, &c4, ks).map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn n_active(&self) -> u32 {
        self.inner.n_active as u32
    }

    #[napi(getter)]
    pub fn total_rules(&self) -> u32 {
        self.inner.total_rules as u32
    }
}

#[napi]
pub struct NativeSubmanifoldSparseConv3d {
    inner: SubmanifoldSparseConv3d,
}

#[napi]
impl NativeSubmanifoldSparseConv3d {
    #[napi(constructor)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Option<Vec<u32>>,
        with_bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let ks = match kernel_size {
            Some(v) => parse_usize3(&v, "kernel_size")?,
            None => [3, 3, 3],
        };
        Ok(Self {
            inner: SubmanifoldSparseConv3d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                ks,
                with_bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(
        &self,
        feats: &NativeTensor,
        rulebook: &NativeVoxelRulebook,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, feats.tensor_ref()?, &rulebook.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGruCell {
    inner: GruCell,
}

#[napi]
impl NativeGruCell {
    #[napi(constructor)]
    pub fn new(input_size: u32, hidden_size: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: GruCell::new(&ctx, input_size as usize, hidden_size as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn hidden_size(&self) -> u32 {
        self.inner.hidden_size as u32
    }

    #[napi]
    pub fn unroll_train(
        &self,
        tape: &mut NativeTape,
        xs: Vec<&NativeTrackedTensor>,
        h0: &NativeTrackedTensor,
    ) -> Result<NativeLinearTrainOutput> {
        let x_vec: Vec<_> = xs.iter().map(|t| t.inner.clone()).collect();
        let mut leaves = Vec::new();
        let output = self
            .inner
            .unroll_train(&mut tape.inner, &x_vec, &h0.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok(NativeLinearTrainOutput { output, leaves })
    }
}

#[napi]
pub struct NativeLstmTrainOutput {
    hn: synop_autograd::TrackedTensor,
    cn: synop_autograd::TrackedTensor,
    leaves: Vec<synop_autograd::TrackedTensor>,
}

#[napi]
impl NativeLstmTrainOutput {
    #[napi]
    pub fn hn(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.hn.clone(),
        }
    }

    #[napi]
    pub fn cn(&self) -> NativeTrackedTensor {
        NativeTrackedTensor {
            inner: self.cn.clone(),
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
pub struct NativeLstmCell {
    inner: LstmCell,
}

#[napi]
impl NativeLstmCell {
    #[napi(constructor)]
    pub fn new(input_size: u32, hidden_size: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: LstmCell::new(&ctx, input_size as usize, hidden_size as usize, &mut rng)
                .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn hidden_size(&self) -> u32 {
        self.inner.hidden_size as u32
    }

    #[napi]
    pub fn unroll_train(
        &self,
        tape: &mut NativeTape,
        xs: Vec<&NativeTrackedTensor>,
        h0: &NativeTrackedTensor,
        c0: &NativeTrackedTensor,
    ) -> Result<NativeLstmTrainOutput> {
        let x_vec: Vec<_> = xs.iter().map(|t| t.inner.clone()).collect();
        let mut leaves = Vec::new();
        let (hn, cn) = self
            .inner
            .unroll_train(&mut tape.inner, &x_vec, &h0.inner, &c0.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok(NativeLstmTrainOutput { hn, cn, leaves })
    }
}

// ============================================================================
// Residual Connections, Port Adapters, Engram Helpers, GNN & SNN Extensions
// ============================================================================

#[napi]
pub struct NativeStandardResidual {
    inner: StandardResidual,
}

impl Default for NativeStandardResidual {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeStandardResidual {
    #[napi(constructor)]
    pub fn new() -> Self {
        let _ = IdentityCompressor;
        let _ = IdentityProjector::new(1);
        Self {
            inner: StandardResidual,
        }
    }

    #[napi(getter)]
    pub fn connection_name(&self) -> String {
        self.inner.connection_name().to_string()
    }

    #[napi]
    pub fn apply_step(&self, x: &NativeTensor, sublayer_out: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let st = ResidualStreamState::single(x.tensor_ref()?.clone());
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, sublayer_out.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner
                .collapse_to_single(&ctx, &merged)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeHyperConnection {
    inner: HyperConnection,
}

#[napi]
impl NativeHyperConnection {
    #[napi(constructor)]
    pub fn new(num_branches: Option<u32>, seed: Option<BigInt>) -> Result<Self> {
        Ok(Self {
            inner: HyperConnection::new(
                num_branches.unwrap_or(4) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn connection_name(&self) -> String {
        self.inner.connection_name().to_string()
    }

    #[napi(getter)]
    pub fn num_branches(&self) -> u32 {
        self.inner.num_branches() as u32
    }

    #[napi]
    pub fn apply_step(&self, x: &NativeTensor, sublayer_out: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let st =
            ResidualStreamState::init_multi_branch(&ctx, x.tensor_ref()?, self.inner.num_branches())
                .map_err(compute_err)?;
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, sublayer_out.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner
                .collapse_to_single(&ctx, &merged)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGatedResidualConnection {
    inner: GatedResidualConnection,
}

#[napi]
impl NativeGatedResidualConnection {
    #[napi(constructor)]
    pub fn new(d_model: u32, num_branches: Option<u32>, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: GatedResidualConnection::new(
                &ctx,
                d_model as usize,
                num_branches.unwrap_or(4) as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn connection_name(&self) -> String {
        self.inner.connection_name().to_string()
    }

    #[napi(getter)]
    pub fn num_branches(&self) -> u32 {
        self.inner.num_branches() as u32
    }

    #[napi]
    pub fn apply_step(&self, x: &NativeTensor, sublayer_out: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let st =
            ResidualStreamState::init_multi_branch(&ctx, x.tensor_ref()?, self.inner.num_branches())
                .map_err(compute_err)?;
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, sublayer_out.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner
                .collapse_to_single(&ctx, &merged)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeAttentionResidualResult {
    output: DenseTensor,
    weights: Vec<f32>,
}

#[napi]
impl NativeAttentionResidualResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }

    #[napi(getter)]
    pub fn weights(&self) -> Float32Array {
        Float32Array::new(self.weights.clone())
    }
}

#[napi]
pub struct NativeAttentionResidualConnection {
    inner: AttentionResidualConnection,
}

#[napi]
impl NativeAttentionResidualConnection {
    #[napi(factory)]
    pub fn full_attn_res(d_model: u32, seed: Option<BigInt>) -> Self {
        Self {
            inner: AttentionResidualConnection::full_attn_res(
                d_model as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            ),
        }
    }

    #[napi(factory)]
    pub fn block_attn_res(d_model: u32, seed: Option<BigInt>) -> Self {
        Self {
            inner: AttentionResidualConnection::block_attn_res(
                d_model as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            ),
        }
    }

    #[napi(getter)]
    pub fn connection_name(&self) -> String {
        self.inner.connection_name().to_string()
    }

    #[napi]
    pub fn attend_over_depth(
        &self,
        candidates: Vec<&NativeTensor>,
    ) -> Result<NativeAttentionResidualResult> {
        let ctx = cpu_ctx()?;
        let mut refs: Vec<&DenseTensor> = Vec::with_capacity(candidates.len());
        for t in &candidates {
            refs.push(t.tensor_ref()?);
        }
        let (output, weights) = self
            .inner
            .attend_over_depth(&ctx, &refs)
            .map_err(compute_err)?;
        Ok(NativeAttentionResidualResult { output, weights })
    }
}

#[napi]
pub struct NativeResidualBlock {
    inner: ResidualBlock,
}

#[napi]
impl NativeResidualBlock {
    #[napi(constructor)]
    pub fn new(dim: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let lin = Linear::new(&ctx, dim as usize, dim as usize, &mut rng).map_err(compute_err)?;
        Ok(Self {
            inner: ResidualBlock {
                inner: Box::new(lin),
            },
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
pub struct NativeUnaryPortAdapter {
    inner: UnaryPortAdapter,
}

#[napi]
impl NativeUnaryPortAdapter {
    #[napi(constructor)]
    pub fn new(in_features: u32, out_features: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let lin = Arc::new(
            Linear::new(&ctx, in_features as usize, out_features as usize, &mut rng)
                .map_err(compute_err)?,
        );
        Ok(Self {
            inner: UnaryPortAdapter::new(lin),
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_INPUT, x.tensor_ref()?.clone());
        let out = self.inner.forward_ports(&ctx, &pkt).map_err(compute_err)?;
        let y = out
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| Error::from_reason("UnaryPortAdapter missing output port"))?;
        Ok(NativeTensor::from_inner(y.clone()))
    }
}

#[napi]
pub struct NativePortCrossFusionBlock {
    inner: PortCrossFusionBlock,
}

#[napi]
impl NativePortCrossFusionBlock {
    #[napi(constructor)]
    pub fn new(d_hidden: u32, d_cond: u32, d_out: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let h_proj =
            Linear::new(&ctx, d_hidden as usize, d_out as usize, &mut rng).map_err(compute_err)?;
        let c_proj =
            Linear::new(&ctx, d_cond as usize, d_out as usize, &mut rng).map_err(compute_err)?;
        let o_proj =
            Linear::new(&ctx, d_out as usize, d_out as usize, &mut rng).map_err(compute_err)?;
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

    #[napi]
    pub fn forward(&self, hidden: &NativeTensor, cond: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hidden.tensor_ref()?.clone());
        pkt.insert(TensorPacket::PORT_COND, cond.tensor_ref()?.clone());
        let out = self.inner.forward_ports(&ctx, &pkt).map_err(compute_err)?;
        let y = out
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| Error::from_reason("PortCrossFusionBlock missing output port"))?;
        Ok(NativeTensor::from_inner(y.clone()))
    }
}

#[napi]
pub struct NativeLutTokenCanonicalizer {
    inner: LutTokenCanonicalizer,
}

#[napi]
impl NativeLutTokenCanonicalizer {
    #[napi(factory)]
    pub fn from_vocab_surfaces(surfaces: Vec<String>) -> Self {
        let refs: Vec<&str> = surfaces.iter().map(String::as_str).collect();
        Self {
            inner: LutTokenCanonicalizer::from_vocab_surfaces(&refs),
        }
    }

    #[napi(factory)]
    pub fn identity(vocab_size: u32) -> Self {
        Self {
            inner: LutTokenCanonicalizer::identity(vocab_size as usize),
        }
    }

    #[napi(getter)]
    pub fn unique_canonical_count(&self) -> u32 {
        self.inner.unique_canonical_count() as u32
    }

    #[napi]
    pub fn canonicalize_ids(&self, raw_ids: Vec<u32>) -> Vec<u32> {
        TokenCanonicalizer::canonicalize_ids(&self.inner, &raw_ids)
    }
}

#[napi]
pub struct NativeMultiHeadNgramHasher {
    inner: MultiHeadNgramHasher,
}

#[napi]
impl NativeMultiHeadNgramHasher {
    #[napi(constructor)]
    pub fn new(
        ngram_orders: Option<Vec<u32>>,
        heads_per_order: Option<u32>,
        base_buckets: Option<u32>,
    ) -> Result<Self> {
        let orders: Vec<usize> = ngram_orders
            .unwrap_or_else(|| vec![2, 3])
            .into_iter()
            .map(|o| o as usize)
            .collect();
        Ok(Self {
            inner: MultiHeadNgramHasher::new(
                orders,
                heads_per_order.unwrap_or(2) as usize,
                base_buckets.unwrap_or(128) as usize,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi(getter)]
    pub fn num_total_heads(&self) -> u32 {
        self.inner.num_total_heads() as u32
    }

    #[napi(getter)]
    pub fn total_entries(&self) -> u32 {
        self.inner.total_entries() as u32
    }

    #[napi]
    pub fn hash_sequence(&self, canonical_ids: Vec<u32>) -> Vec<i32> {
        self.inner.hash_sequence(&canonical_ids)
    }
}

#[napi]
pub struct NativeAelifSpikingBlock {
    inner: AelifSpikingBlock,
}

#[napi]
impl NativeAelifSpikingBlock {
    #[napi(constructor)]
    pub fn new(
        hidden_dim: u32,
        time_steps: Option<u32>,
        preset: Option<String>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let p = match preset
            .as_deref()
            .unwrap_or("adapting")
            .to_ascii_lowercase()
            .as_str()
        {
            "adapting" | "regular_spiking" | "rs" => AelifParams::adapting(),
            "bursting" => AelifParams::bursting(),
            "tonic" => AelifParams::tonic(),
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown AELIF preset '{other}'"),
                ))
            }
        };
        Ok(Self {
            inner: AelifSpikingBlock::new(
                &ctx,
                hidden_dim as usize,
                time_steps.unwrap_or(4) as usize,
                p,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeMpnnEdgeConv {
    inner: MpnnEdgeConv,
}

#[napi]
impl NativeMpnnEdgeConv {
    #[napi(constructor)]
    pub fn new(node_dim: u32, edge_dim: u32, out_dim: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: MpnnEdgeConv::new(
                &ctx,
                node_dim as usize,
                edge_dim as usize,
                out_dim as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeRGcnConv {
    inner: RGcnConv,
}

#[napi]
impl NativeRGcnConv {
    #[napi(constructor)]
    pub fn new(
        in_dim: u32,
        out_dim: u32,
        num_relations: u32,
        num_bases: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: RGcnConv::new(
                &ctx,
                in_dim as usize,
                out_dim as usize,
                num_relations as usize,
                num_bases.unwrap_or(2) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor, graph: &NativeGraphBatch) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGlobalGraphPool {
    inner: GlobalGraphPool,
}

#[napi]
impl NativeGlobalGraphPool {
    #[napi(constructor)]
    pub fn new(op: Option<String>) -> Result<Self> {
        Ok(Self {
            inner: GlobalGraphPool::new(parse_scatter_reduce(op.as_deref().unwrap_or("mean"))?),
        })
    }

    #[napi]
    pub fn forward(
        &self,
        node_features: &NativeTensor,
        graph: &NativeGraphBatch,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward(&ctx, node_features.tensor_ref()?, &graph.inner)
                .map_err(compute_err)?,
        ))
    }
}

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

#[napi]
pub struct NativeMtpDepthHead {
    inner: MtpDepthHead,
}

#[napi]
impl NativeMtpDepthHead {
    #[napi(constructor)]
    pub fn new(d_model: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: MtpDepthHead::new(&ctx, d_model as usize, seed.map_or(42u64, |b| b.get_u64().1))
                .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn step(&self, h_prev: &NativeTensor, tok_emb: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .step(
                    &ctx,
                    h_prev.tensor_ref()?,
                    tok_emb.tensor_ref()?,
                    "",
                    &NoopParamOverlay,
                )
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeHardwareAwareConfidenceScheduler {
    inner: HardwareAwareConfidenceScheduler,
}

#[napi]
impl NativeHardwareAwareConfidenceScheduler {
    #[napi(constructor)]
    pub fn new(
        min_len: Option<u32>,
        max_len: Option<u32>,
        survival_stop_threshold: Option<f64>,
    ) -> Self {
        Self {
            inner: HardwareAwareConfidenceScheduler {
                min_len: min_len.unwrap_or(1) as usize,
                max_len: max_len.unwrap_or(16) as usize,
                survival_stop_threshold: survival_stop_threshold.unwrap_or(0.25) as f32,
                ..HardwareAwareConfidenceScheduler::default()
            },
        }
    }

    #[napi]
    pub fn should_stop_drafting(&self, step_confidences: Float32Array) -> bool {
        self.inner.should_stop_drafting(step_confidences.as_ref())
    }

    #[napi]
    pub fn choose_verify_length(&self, step_confidences: Float32Array) -> u32 {
        self.inner.choose_verify_length(step_confidences.as_ref()) as u32
    }
}

#[napi]
pub struct NativeNoiseInjectionConfig {
    inner: NoiseInjectionConfig,
}

#[napi]
impl NativeNoiseInjectionConfig {
    #[napi(constructor)]
    pub fn new(noise_offset: Option<f64>, input_perturbation: Option<f64>) -> Self {
        Self {
            inner: NoiseInjectionConfig {
                noise_offset: noise_offset.unwrap_or(0.0) as f32,
                input_perturbation: input_perturbation.unwrap_or(0.0) as f32,
            },
        }
    }

    #[napi(getter)]
    pub fn noise_offset(&self) -> f64 {
        self.inner.noise_offset as f64
    }

    #[napi(getter)]
    pub fn input_perturbation(&self) -> f64 {
        self.inner.input_perturbation as f64
    }
}

#[napi]
pub struct NativeFlowChurnConfig {
    inner: FlowChurnConfig,
}

#[napi]
impl NativeFlowChurnConfig {
    #[napi(constructor)]
    pub fn new(
        s_churn: Option<f64>,
        s_tmin: Option<f64>,
        s_tmax: Option<f64>,
        s_noise: Option<f64>,
    ) -> Self {
        Self {
            inner: FlowChurnConfig {
                s_churn: s_churn.unwrap_or(0.0) as f32,
                s_tmin: s_tmin.unwrap_or(0.0) as f32,
                s_tmax: s_tmax.map_or(f32::INFINITY, |v| v as f32),
                s_noise: s_noise.unwrap_or(1.0) as f32,
            },
        }
    }

    #[napi(getter)]
    pub fn s_churn(&self) -> f64 {
        self.inner.s_churn as f64
    }

    #[napi(getter)]
    pub fn s_tmin(&self) -> f64 {
        self.inner.s_tmin as f64
    }

    #[napi(getter)]
    pub fn s_tmax(&self) -> f64 {
        self.inner.s_tmax as f64
    }

    #[napi(getter)]
    pub fn s_noise(&self) -> f64 {
        self.inner.s_noise as f64
    }
}

#[napi]
pub struct NativeDiffusionStepOptions {
    inner: DiffusionStepOptions,
}

#[napi]
impl NativeDiffusionStepOptions {
    #[napi(constructor)]
    pub fn new(
        prediction_type: Option<String>,
        variance_type: Option<String>,
        clip_sample: Option<f64>,
        dynamic_thresholding_ratio: Option<f64>,
        num_inference_steps: Option<u32>,
    ) -> Result<Self> {
        let pt = match prediction_type
            .as_deref()
            .unwrap_or("epsilon")
            .to_ascii_lowercase()
            .as_str()
        {
            "epsilon" => PredictionType::Epsilon,
            "sample" => PredictionType::Sample,
            "v_prediction" | "v" => PredictionType::VPrediction,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown PredictionType '{other}'"),
                ))
            }
        };
        let vt = match variance_type
            .as_deref()
            .unwrap_or("fixed_small")
            .to_ascii_lowercase()
            .as_str()
        {
            "fixed_small" => VarianceType::FixedSmall,
            "fixed_large" => VarianceType::FixedLarge,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown VarianceType '{other}'"),
                ))
            }
        };
        Ok(Self {
            inner: DiffusionStepOptions {
                prediction_type: pt,
                variance_type: vt,
                clip_sample: clip_sample.map(|v| v as f32),
                dynamic_thresholding_ratio: dynamic_thresholding_ratio.map(|v| v as f32),
                flow_churn: FlowChurnConfig::default(),
                num_inference_steps: num_inference_steps.unwrap_or(50) as usize,
            },
        })
    }

    #[napi(getter)]
    pub fn prediction_type(&self) -> String {
        format!("{:?}", self.inner.prediction_type)
    }

    #[napi(getter)]
    pub fn variance_type(&self) -> String {
        format!("{:?}", self.inner.variance_type)
    }

    #[napi(getter)]
    pub fn num_inference_steps(&self) -> u32 {
        self.inner.num_inference_steps as u32
    }
}

#[napi(object)]
pub struct DatasetSample {
    pub features: Float32Array,
    pub targets: Float32Array,
}

#[napi]
pub struct NativeTensorDataset {
    inner: Arc<TensorDataset>,
}

#[napi]
impl NativeTensorDataset {
    #[napi(constructor)]
    pub fn new(
        features: Float32Array,
        targets: Float32Array,
        feat_dim: u32,
        tgt_dim: u32,
    ) -> Result<Self> {
        let fd = feat_dim as usize;
        let td = tgt_dim as usize;
        let f_vec = features.as_ref().to_vec();
        let t_vec = targets.as_ref().to_vec();
        if fd == 0 || td == 0 || f_vec.len() % fd != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "invalid TensorDataset dimensions",
            ));
        }
        let n = f_vec.len() / fd;
        if t_vec.len() != n * td {
            return Err(Error::new(Status::InvalidArg, "targets length mismatch"));
        }
        Ok(Self {
            inner: Arc::new(TensorDataset::new(f_vec, t_vec, fd, td)),
        })
    }

    #[napi(getter)]
    pub fn len(&self) -> u32 {
        self.inner.len() as u32
    }

    #[napi(getter)]
    pub fn is_empty(&self) -> bool {
        self.inner.len() == 0
    }

    #[napi]
    pub fn get(&self, index: u32) -> Result<DatasetSample> {
        let idx = index as usize;
        if idx >= self.inner.len() {
            return Err(Error::new(
                Status::InvalidArg,
                "dataset index out of range",
            ));
        }
        let (f, t) = self.inner.get(idx);
        Ok(DatasetSample {
            features: Float32Array::new(f),
            targets: Float32Array::new(t),
        })
    }
}

#[napi(object)]
pub struct DataLoaderBatchInfo {
    pub batch_idx: u32,
    pub batch_size: u32,
    pub features: Float32Array,
    pub targets: Float32Array,
}

#[napi]
pub struct NativeDataLoader {
    inner: DataLoader,
}

#[napi]
impl NativeDataLoader {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dataset: &NativeTensorDataset,
        batch_size: u32,
        sampler: Option<String>,
        seed: Option<BigInt>,
        weights: Option<Vec<f64>>,
        num_samples: Option<u32>,
        drop_last: Option<bool>,
        prefetch_factor: Option<u32>,
    ) -> Result<Self> {
        let s = seed.map_or(42u64, |b| b.get_u64().1);
        let samp: Arc<dyn Sampler> = match sampler
            .as_deref()
            .unwrap_or("sequential")
            .to_ascii_lowercase()
            .as_str()
        {
            "sequential" => Arc::new(SequentialSampler),
            "random" | "shuffle" => Arc::new(RandomSampler { seed: s }),
            "weighted" => {
                let w = weights.ok_or_else(|| {
                    Error::new(
                        Status::InvalidArg,
                        "weights must be provided for sampler='weighted'",
                    )
                })?;
                let ns = num_samples.map_or(w.len(), |v| v as usize);
                Arc::new(WeightedRandomSampler {
                    weights: w,
                    num_samples: ns,
                    seed: s,
                })
            }
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown sampler '{other}' (expected sequential/random/weighted)"),
                ))
            }
        };
        let ds: Arc<dyn Dataset> = Arc::clone(&dataset.inner) as Arc<dyn Dataset>;
        Ok(Self {
            inner: DataLoader::new(
                ds,
                samp,
                batch_size as usize,
                drop_last.unwrap_or(false),
                prefetch_factor.unwrap_or(2) as usize,
            ),
        })
    }

    #[napi]
    pub fn collect_epoch(
        &self,
        epoch: Option<u32>,
        start_batch_idx: Option<u32>,
    ) -> Vec<DataLoaderBatchInfo> {
        let iter = self.inner.iter_from(DataLoaderCursor {
            epoch: epoch.unwrap_or(0) as usize,
            next_batch_idx: start_batch_idx.unwrap_or(0) as usize,
        });
        let mut out = Vec::new();
        for b in iter {
            out.push(DataLoaderBatchInfo {
                batch_idx: b.batch_idx as u32,
                batch_size: b.batch_size as u32,
                features: Float32Array::new(b.features),
                targets: Float32Array::new(b.targets),
            });
        }
        out
    }
}

// ============================================================================
// NN Utility Functions & Complete 188-Symbol Compile-Time Parity Catalog
// ============================================================================

#[napi]
pub fn nn_join_param_path(prefix: String, name: String) -> String {
    rust_join_param_path(&prefix, &name)
}

#[napi(object)]
pub struct NnEnumCatalog {
    pub exported_symbol_count: u32,
    pub exec_modes: Vec<String>,
    pub drafter_kinds: Vec<String>,
    pub sparse_attention_variants: Vec<String>,
    pub token_drop_policies: Vec<String>,
    pub ports: Vec<String>,
}

/// Enumerates NN mode/schedule/variant enums & port constants with a compile-time witness
/// covering ALL 188 `pub use` symbols of `synop_nn`.
#[napi]
#[allow(clippy::type_complexity)]
pub fn nn_enum_catalog() -> NnEnumCatalog {
    let _fn_const_witness = (
        rust_build_helmert_basis,
        rust_join_param_path,
        sparse_attn_forward,
        PORT_AUX_KL_LOSS,
        PORT_LOOKAHEAD_HIDDEN,
        PORT_PRECOMPUTED_TOPK,
        PORT_SELECTED_TOPK,
    );
    let _type_witness: Option<(
        (
            AttentionResidualConnection,
            &'static dyn BirkhoffProjector,
            GatedResidualConnection,
            HyperConnection,
            ManifoldHyperConnection,
            RaonHelmertRadialProjector,
            &'static dyn ResidualConnection,
            ResidualStreamState,
            SinkhornKnoppProjector,
            StandardResidual,
        ),
        (
            Batch,
            BatchPrefetchIter,
            DataLoader,
            DataLoaderCursor,
            &'static dyn Dataset,
            RandomSampler,
            &'static dyn Sampler,
            SequentialSampler,
            TensorDataset,
            WeightedRandomSampler,
        ),
        (
            ConditionedDiTBlock,
            ConditionedDiTConfig,
            DiffusionStepOptions,
            FlowChurnConfig,
            NoiseFlowScheduler,
            NoiseInjectionConfig,
            NoiseScheduleKind,
            PredictionType,
            VarianceType,
        ),
        (
            DiscreteDiffusionScheduler,
            DiscreteNoiseSchedule,
            RemaskPolicy,
            TiDarDualStepOutcome,
            TiDarJointLossReport,
            UnmaskStepOutcome,
            GcnConv,
            GruCell,
            LifNeuron,
            MoeExpert,
            MoeLayer,
            MultiHeadAttention,
        ),
        (
            EngramConfig,
            EngramMemoryBlock,
            LutTokenCanonicalizer,
            MemoryTableResidency,
            MultiHeadNgramHasher,
            &'static dyn TokenCanonicalizer,
            GatV2Conv,
            GinConv,
            GlobalGraphPool,
            GraphBatch,
            GraphSageConv,
            GraphTransformerGpsBlock,
            MpnnEdgeConv,
            RGcnConv,
        ),
        (
            DynamicChunkRouter,
            HNetBlock,
            HNetConfig,
            HNetRaggedBackbone,
            KvCache,
            LayerKvCache,
            Embedding,
            Linear,
            RmsNorm,
            SplitMix64,
        ),
        (
            HybridSequenceBlock,
            LinearAttention,
            LinearAttentionConfig,
            LinearAttentionVariant,
            &'static dyn SequenceMixer,
            SequenceMixerKind,
            LlamaBlock,
            LlamaConfig,
            LlamaForCausalLM,
            InputInjectionMode,
            LoopedTransformerBlock,
            LoopedTransformerConfig,
        ),
        (
            Activation,
            Dropout,
            ExecMode,
            Flatten,
            ForwardCtx,
            &'static dyn Module,
            NoopParamOverlay,
            PReLU,
            &'static dyn ParamOverlay,
            PortCrossFusionBlock,
            &'static dyn PortModule,
            ResidualBlock,
            Sequential,
            TensorPacket,
            &'static dyn UnaryModule,
            UnaryPortAdapter,
        ),
        (
            AffinityKind,
            AuxLossFreeBiasState,
            IdentityProjector,
            LatentBottleneckProjector,
            MoeBalancePolicy,
            MoeDispatchPolicy,
            MoeRoutingPlan,
            MoeRoutingTelemetry,
            &'static dyn MoeTokenProjector,
            RoutingSelection,
            SharedExpertBranch,
            SwiGluExpert,
            SwiGluExpertBank,
            TokenDropPolicy,
            UniversalMoeBlock,
            UniversalMoeConfig,
            UniversalMoeRouter,
        ),
        (
            QuantizedLinearQ4_0,
            QuantizedLlamaBlock,
            QuantizedLlamaForCausalLM,
            Fno2dBlock,
            SpectralConv2d,
            TttLinearBlock,
            AelifNeuron,
            AelifSpikingBlock,
            AlifNeuron,
            BitPackedSpikeLinear,
            EpropLinear,
            IzhikevichNeuron,
            PlifNeuron,
            SpikformerBlock,
            SpikformerConfig,
            StdpSynapse,
        ),
        (
            AvgPoolCompressor,
            FpsL2KMeansCompressor,
            HeavyKvCompressor,
            IdentityCompressor,
            &'static dyn KvSequenceCompressor,
            SoftmaxPoolCompressor,
            SparseAttentionBlock,
            SparseAttentionConfig,
            SparseAttentionVariant,
            Conv3d,
            ConvTranspose2d,
            DeformConv2d,
            EquivariantTpLayer,
            LstmCell,
            SpectralConv1d,
            SsmBlock,
            SubmanifoldSparseConv3d,
        ),
        (
            DFlashBlockDiffusionDrafter,
            DSparkConfidenceDrafter,
            DraftContext,
            DraftProposal,
            DrafterKind,
            HardwareAwareConfidenceScheduler,
            MtpDepthHead,
            MtpModuleChain,
            &'static dyn SpeculativeDrafter,
            StaticVerificationScheduler,
            &'static dyn VerificationLengthScheduler,
            AttentionMaskMode,
            AttentionProjectionKind,
            PositionEncodingKind,
            UniversalAttention,
            UniversalAttentionConfig,
        ),
        (
            BatchNorm1d,
            DropPath,
            Dropout2d,
            InstanceNorm2d,
            Pad2d,
            PixelShuffle,
            PixelUnshuffle,
            Upsample2d,
            AdaptiveAvgPool2d,
            AvgPool2d,
            BatchNorm2d,
            Conv1d,
            Conv2d,
            GroupNorm,
            LayerNorm,
            MaxPool2d,
            RunningNormStats,
            ActionConditionedDynamics,
            ActionConditionedDynamicsConfig,
            ActionHeadMode,
            ActionSafetyConfig,
            ContinuousActionHead,
        ),
    )> = None;

    NnEnumCatalog {
        exported_symbol_count: 188,
        exec_modes: vec![
            format!("{:?}", ExecMode::Train),
            format!("{:?}", ExecMode::Eval),
        ],
        drafter_kinds: vec![
            format!("{:?}", DrafterKind::MtpChain),
            format!("{:?}", DrafterKind::DFlashBlockDiffusion),
            format!("{:?}", DrafterKind::DSparkConfidence),
        ],
        sparse_attention_variants: vec![
            format!("{:?}", SparseAttentionVariant::Msa2),
            format!("{:?}", SparseAttentionVariant::Dsa),
            format!("{:?}", SparseAttentionVariant::Csa),
            format!("{:?}", SparseAttentionVariant::Hca),
            format!("{:?}", SparseAttentionVariant::Qsa),
            format!("{:?}", SparseAttentionVariant::GatedMla),
        ],
        token_drop_policies: vec![
            format!("{:?}", TokenDropPolicy::FirstCome),
            format!("{:?}", TokenDropPolicy::HighestProb),
        ],
        ports: vec![
            PORT_AUX_KL_LOSS.to_string(),
            PORT_LOOKAHEAD_HIDDEN.to_string(),
            PORT_PRECOMPUTED_TOPK.to_string(),
            PORT_SELECTED_TOPK.to_string(),
        ],
    }
}

// ============================================================================
// Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
// ============================================================================

#[napi]
pub struct NativeSwinWindowAttention {
    inner: SwinWindowAttention,
}
#[napi]
impl NativeSwinWindowAttention {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        n_heads: u32,
        window_size: u32,
        shift_size: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SwinWindowAttention::new(
                &ctx,
                d_model as usize,
                n_heads as usize,
                window_size as usize,
                shift_size.unwrap_or(0) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeAxialAttention {
    inner: AxialAttention,
}
#[napi]
impl NativeAxialAttention {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        n_heads: u32,
        include_time_axis: Option<bool>,
        causal_time: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        if n_heads == 0 || d_model % n_heads != 0 {
            return Err(Error::new(
                Status::InvalidArg,
                "d_model must be divisible by n_heads > 0",
            ));
        }
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = AxialAttentionConfig {
            d_model: d_model as usize,
            n_heads: n_heads as usize,
            head_dim: (d_model / n_heads) as usize,
            include_time_axis: include_time_axis.unwrap_or(false),
            causal_time: causal_time.unwrap_or(false),
            qk_norm: true,
            use_bias: true,
            residual: true,
        };
        Ok(Self {
            inner: AxialAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward_2d(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward_2d(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn forward_3d(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward_3d(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeMMDiTBlock {
    inner: MMDiTBlock,
}
#[napi]
impl NativeMMDiTBlock {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        d_cond: u32,
        n_heads: u32,
        d_ff: Option<u32>,
        qk_norm: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = MMDiTConfig {
            d_model: d_model as usize,
            d_cond: d_cond as usize,
            n_heads: n_heads as usize,
            d_ff: d_ff.unwrap_or(d_model * 4) as usize,
            qk_norm: qk_norm.unwrap_or(true),
            norm_eps: 1e-6,
        };
        Ok(Self {
            inner: MMDiTBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(
        &self,
        stream_a: &NativeTensor,
        stream_b: &NativeTensor,
        cond: &NativeTensor,
    ) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (ya, yb) = self
            .inner
            .forward(&ctx, stream_a.tensor_ref()?, stream_b.tensor_ref()?, cond.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![NativeTensor::from_inner(ya), NativeTensor::from_inner(yb)])
    }
}

#[napi]
pub struct NativeAudioVisualSyncBlock {
    inner: AudioVisualSyncBlock,
}
#[napi]
impl NativeAudioVisualSyncBlock {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        n_heads: u32,
        temporal_sigma: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: AudioVisualSyncBlock::new(
                &ctx,
                d_model as usize,
                n_heads as usize,
                temporal_sigma.unwrap_or(0.25) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, video: &NativeTensor, audio: &NativeTensor) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (yv, ya) = self
            .inner
            .forward(&ctx, video.tensor_ref()?, audio.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![NativeTensor::from_inner(yv), NativeTensor::from_inner(ya)])
    }
}

#[napi]
pub struct NativeCausalConv3d {
    inner: CausalConv3d,
}
#[napi]
impl NativeCausalConv3d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Vec<u32>,
        stride: Option<Vec<u32>>,
        spatial_padding: Option<Vec<u32>>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        if kernel_size.len() != 3 {
            return Err(Error::new(Status::InvalidArg, "kernel_size must have length 3"));
        }
        let st = match stride {
            Some(v) if v.len() == 3 => [v[0] as usize, v[1] as usize, v[2] as usize],
            None => [1, 1, 1],
            _ => return Err(Error::new(Status::InvalidArg, "stride must have length 3")),
        };
        let sp = match spatial_padding {
            Some(v) if v.len() == 2 => [v[0] as usize, v[1] as usize],
            None => [0, 0],
            _ => return Err(Error::new(Status::InvalidArg, "spatial_padding must have length 2")),
        };
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: CausalConv3d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                [kernel_size[0] as usize, kernel_size[1] as usize, kernel_size[2] as usize],
                st,
                sp,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeConvTranspose1d {
    inner: ConvTranspose1d,
}
#[napi]
impl NativeConvTranspose1d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: u32,
        stride: Option<u32>,
        padding: Option<u32>,
        output_padding: Option<u32>,
        bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: ConvTranspose1d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                kernel_size as usize,
                stride.unwrap_or(1) as usize,
                padding.unwrap_or(0) as usize,
                output_padding.unwrap_or(0) as usize,
                bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSnakeActivation {
    inner: SnakeActivation,
}
#[napi]
impl NativeSnakeActivation {
    #[napi(constructor)]
    pub fn new(channels: u32) -> Result<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: SnakeActivation::new(&ctx, channels as usize).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeTriangleAttention {
    inner: TriangleAttention,
}
#[napi]
impl NativeTriangleAttention {
    #[napi(constructor)]
    pub fn new(
        c_z: u32,
        c_hidden: u32,
        n_heads: u32,
        ending_node: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let axis = if ending_node.unwrap_or(false) {
            TriangleAttnAxis::EndingNode
        } else {
            TriangleAttnAxis::StartingNode
        };
        Ok(Self {
            inner: TriangleAttention::new(
                &ctx,
                c_z as usize,
                c_hidden as usize,
                n_heads as usize,
                axis,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, z: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, z.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeTriangleMultiplicativeUpdate {
    inner: TriangleMultiplicativeUpdate,
}
#[napi]
impl NativeTriangleMultiplicativeUpdate {
    #[napi(constructor)]
    pub fn new(
        c_z: u32,
        c_hidden: u32,
        incoming: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let dir = if incoming.unwrap_or(false) {
            TriangleDirection::Incoming
        } else {
            TriangleDirection::Outgoing
        };
        Ok(Self {
            inner: TriangleMultiplicativeUpdate::new(
                &ctx,
                c_z as usize,
                c_hidden as usize,
                dir,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, z: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.forward(&ctx, z.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeInvariantPointAttention {
    inner: InvariantPointAttention,
}
#[napi]
impl NativeInvariantPointAttention {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        c_s: u32,
        c_z: u32,
        c_hidden: u32,
        n_heads: u32,
        n_qk_points: Option<u32>,
        n_v_points: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = IpaConfig {
            c_s: c_s as usize,
            c_z: c_z as usize,
            c_hidden: c_hidden as usize,
            n_heads: n_heads as usize,
            n_qk_points: n_qk_points.unwrap_or(4) as usize,
            n_v_points: n_v_points.unwrap_or(4) as usize,
        };
        Ok(Self {
            inner: InvariantPointAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(
        &self,
        s: &NativeTensor,
        z: &NativeTensor,
        quats: &NativeTensor,
        trans: &NativeTensor,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let qv = quats.tensor_ref()?.to_f32_vec(&ctx).map_err(compute_err)?;
        let tv = trans.tensor_ref()?.to_f32_vec(&ctx).map_err(compute_err)?;
        let n = s.tensor_ref()?.dims()[0];
        if qv.len() != n * 4 || tv.len() != n * 3 {
            return Err(Error::new(Status::InvalidArg, "IPA expects quats [N, 4] and trans [N, 3]"));
        }
        let mut rot = Vec::with_capacity(n);
        let mut tr = Vec::with_capacity(n);
        for i in 0..n {
            rot.push(Rigid3D::rot_from_quat([qv[i * 4], qv[i * 4 + 1], qv[i * 4 + 2], qv[i * 4 + 3]]));
            tr.push([tv[i * 3], tv[i * 3 + 1], tv[i * 3 + 2]]);
        }
        let frames = Rigid3D { rot, trans: tr };
        Ok(NativeTensor::from_inner(
            self.inner
                .forward(&ctx, s.tensor_ref()?, z.tensor_ref()?, &frames)
                .map_err(compute_err)?,
        ))
    }
}
