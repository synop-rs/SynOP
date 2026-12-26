//! # `synop-nn`
//!
//! SynOP v1.3 L4 Neural Network Modules, Pre-Allocated KV-Cache, and Complete `LlamaForCausalLM`
//! with FP32 / `MixedBf16` AMP training, `Safetensors` v1 checkpointing, and incremental decode
//! (zero external crates).

#![forbid(unsafe_code)]

/// Direct reference to SynOP's foundational mathematics library (`synop-math`: algebra,
/// analysis, geometry, calculus, probability, and reverse-mode `Tape` autograd).
pub use synop_math as math;
pub use synop_math::{AlgebraEngine, Differential, GradStore, NodeId, Tape, TrackedTensor};

pub mod bio_attn;
pub mod connections;
pub mod data;
pub mod diffusion_flow;
pub mod discrete_diffusion;
pub mod domains;
pub mod engine_bridge;
pub mod engram;
pub mod gnn;
pub mod hnet;
pub mod init;
pub mod kv_cache;
pub mod layer;
pub mod layers;
pub mod linear_attn;
pub mod llama;
pub mod looped_diffusion_mobius;
pub mod looped_transformer;
pub mod module;
pub mod moe;
pub mod multimodal_gen;
pub mod quantized_llama;
pub mod scientific;
pub mod snn;
pub mod sparse_attn;
pub mod spatial_attn;
pub mod specialized;
pub mod speculative_draft;
pub mod universal_attn;
pub mod vision_ext;
pub mod vision_norm;
pub mod world_physical;

pub use bio_attn::{
    fape_loss, InvariantPointAttention, IpaConfig, Rigid3D, TriangleAttention, TriangleAttnAxis,
    TriangleDirection, TriangleMultiplicativeUpdate,
};
pub use connections::{
    build_helmert_basis, AttentionResidualConnection, BirkhoffProjector, GatedResidualConnection,
    HyperConnection, ManifoldHyperConnection, RaonHelmertRadialProjector, ResidualConnection,
    ResidualStreamState, SinkhornKnoppProjector, StandardResidual,
};
pub use data::{
    Batch, BatchPrefetchIter, DataLoader, DataLoaderCursor, Dataset, RandomSampler, Sampler,
    SequentialSampler, TensorDataset, WeightedRandomSampler,
};
pub use diffusion_flow::{
    integrate_schedule_curve, ConditionedDiTBlock, ConditionedDiTConfig, DiffusionStepOptions,
    FlowChurnConfig, NoiseFlowScheduler, NoiseInjectionConfig, NoiseScheduleKind, PredictionType,
    VarianceType,
};
pub use discrete_diffusion::{
    token_distribution_entropy, DiscreteDiffusionScheduler, DiscreteNoiseSchedule, RemaskPolicy,
    TiDarDualStepOutcome, TiDarJointLossReport, UnmaskStepOutcome,
};
pub use domains::{GcnConv, GruCell, LifNeuron, MoeExpert, MoeLayer, MultiHeadAttention};
pub use engine_bridge::{BoundModule, Parameter};
pub use engram::{
    EngramConfig, EngramMemoryBlock, LutTokenCanonicalizer, MemoryTableResidency,
    MultiHeadNgramHasher, TokenCanonicalizer,
};
pub use gnn::{
    GatV2Conv, GinConv, GlobalGraphPool, GraphBatch, GraphSageConv, GraphTransformerGpsBlock,
    MpnnEdgeConv, RGcnConv,
};
pub use hnet::{DynamicChunkRouter, HNetBlock, HNetConfig, HNetRaggedBackbone};
pub use kv_cache::{KvCache, LayerKvCache};
pub use layer::{
    EinsumLayer, ExecCtx, ExecTensor, Layer, LayerBackwardFn, LayerGrads, LayerSeq, dispatch_layer,
};
pub use layers::{Embedding, Linear, RmsNorm, SplitMix64};
pub use linear_attn::{
    HybridSequenceBlock, LinearAttention, LinearAttentionConfig, LinearAttentionVariant,
    SequenceMixer, SequenceMixerKind,
};
pub use llama::{LlamaBlock, LlamaConfig, LlamaForCausalLM};
pub use looped_diffusion_mobius::{
    DualLoopStateCarry, FeatureCacheForecaster, FlowMapConditioner, LatentCycleShiftSchedule,
    LoopedDiTBlock, LoopedDiTConfig, MobiusAttentionReasoner, MobiusBackwardResidual,
    MobiusDecoupledBlock, MobiusDecoupledConfig, MobiusReasoningOutput, RtcChunkStitcher,
    SharedMemoryFfnPool, TaylorSeerForecaster, TransportFormulation,
};
pub use looped_transformer::{
    InputInjectionMode, LoopedTransformerBlock, LoopedTransformerConfig,
};
pub use module::{
    Activation, Dropout, ExecMode, Flatten, ForwardCtx, Module, NoopParamOverlay, PReLU,
    ParamOverlay, PortCrossFusionBlock, PortModule, ResidualBlock, Sequential, TensorPacket,
    UnaryModule, UnaryPortAdapter, join_param_path,
};
pub use moe::{
    AffinityKind, AuxLossFreeBiasState, IdentityProjector, LatentBottleneckProjector,
    MoeBalancePolicy, MoeDispatchPolicy, MoeRoutingPlan, MoeRoutingTelemetry, MoeTokenProjector,
    RoutingSelection, SharedExpertBranch, SwiGluExpert, SwiGluExpertBank, TokenDropPolicy,
    UniversalMoeBlock, UniversalMoeConfig, UniversalMoeRouter,
};
pub use multimodal_gen::{
    cfg_combine, multi_cfg_combine, AudioVisualSyncBlock, CausalConv3d, ConvTranspose1d,
    ConvTranspose3d, MMDiTBlock, MMDiTConfig, PatchEmbed3d, SinusoidalTimestepEmbed,
    SnakeActivation, Unpatchify3d,
};
pub use quantized_llama::{QuantizedLinearQ4_0, QuantizedLlamaBlock, QuantizedLlamaForCausalLM};
pub use scientific::{Fno2dBlock, SpectralConv2d, TttLinearBlock};
pub use snn::{
    AelifNeuron, AelifSpikingBlock, AlifNeuron, BitPackedSpikeLinear, EpropLinear,
    IzhikevichNeuron, PlifNeuron, SpikformerBlock, SpikformerConfig, StdpSynapse,
};
pub use sparse_attn::{
    sparse_attn_forward, AvgPoolCompressor, FpsL2KMeansCompressor, HeavyKvCompressor,
    IdentityCompressor, KvSequenceCompressor, SoftmaxPoolCompressor, SparseAttentionBlock,
    SparseAttentionConfig, SparseAttentionVariant, PORT_AUX_KL_LOSS, PORT_LOOKAHEAD_HIDDEN,
    PORT_PRECOMPUTED_TOPK, PORT_SELECTED_TOPK,
};
pub use spatial_attn::{
    ms_deform_attn_core_bwd_f32, ms_deform_attn_core_f32, AxialAttention, AxialAttentionConfig,
    MSDeformAttnConfig, MultiScaleDeformableAttention, SwinWindowAttention,
};
pub use specialized::{
    Conv3d, ConvTranspose2d, DeformConv2d, EquivariantTpLayer, LstmCell, SpectralConv1d, SsmBlock,
    SubmanifoldSparseConv3d,
};
pub use speculative_draft::{
    compute_dloop_loop_aware_loss, dloop_stage_confidence, DFlashBlockDiffusionDrafter,
    DLoopConfidenceMetric, DLoopConfig, DLoopLoopAwareLossReport, DLoopLoopedProposal,
    DLoopSpeculativeDrafter, DLoopStageRecord, DSparkConfidenceDrafter, DraftContext,
    DraftProposal, DrafterKind, HardwareAwareConfidenceScheduler, MtpDepthHead, MtpModuleChain,
    SpeculativeDrafter, StaticVerificationScheduler, VerificationLengthScheduler,
};
pub use universal_attn::{
    AttentionMaskMode, AttentionProjectionKind, PositionEncodingKind, UniversalAttention,
    UniversalAttentionConfig,
};
pub use vision_ext::{
    BatchNorm1d, DropPath, Dropout2d, InstanceNorm2d, Pad2d, PixelShuffle, PixelUnshuffle,
    Upsample2d,
};
pub use vision_norm::{
    AdaptiveAvgPool2d, AvgPool2d, BatchNorm2d, Conv1d, Conv2d, GroupNorm, LayerNorm, MaxPool2d,
    RunningNormStats,
};
pub use world_physical::{
    ActionConditionedDynamics, ActionConditionedDynamicsConfig, ActionHeadMode,
    ActionSafetyConfig, ContinuousActionHead,
};
