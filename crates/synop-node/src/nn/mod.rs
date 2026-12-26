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

mod helpers;
mod core_layers;
mod attention_llm;
mod diffusion_drafters;
mod graph_and_neurons;
mod spiking_embodied;
mod spatial_layers;
mod llama_scientific;
mod rnn_residual_gnn;
mod moe_and_loops;
mod sampling_data;
mod multimodal_bio;
mod multimodal_deform;
mod looped_diffusion_rtc;

pub use core_layers::{
    NativeLinearTrainOutput, NativeLinear, NativeEmbedding, NativeRmsNorm, NativeLayerNorm,
    NativeGroupNorm, NativeConv1d, NativeConv2d, nn_build_helmert_basis, RaonDetailedProjection,
    NativeRaonHelmertRadialProjector, NativeSinkhornKnoppProjector, NativeManifoldHyperConnection,
};
pub use attention_llm::{
    NativeMultiHeadAttention, NativeUniversalAttention, NativeSparseAttentionBlock,
    NativeLinearAttention, NativeMoeForwardResult, NativeUniversalMoeBlock, NativeKvCache,
    NativeLlamaForCausalLM, NativeSsmBlock, NativeEngramMemoryBlock,
};
pub use diffusion_drafters::{
    NativeNoiseFlowScheduler, NativeConditionedDiTBlock, MaskedDiffusionElboResult,
    CorruptTokensResult, NativeDiscreteDiffusionScheduler, MtpTrainingLossResult,
    DraftProposalInfo, NativeMtpModuleChain, NativeDFlashBlockDiffusionDrafter,
    NativeDSparkConfidenceDrafter, nn_dloop_stage_confidence,
};
pub use graph_and_neurons::{
    NativeGraphBatch, NativeGcnConv, NativeGatV2Conv, NativeGraphSageConv, NativeGinConv,
    NativeGraphTransformerGpsBlock, NativeLifNeuron, NativePlifSequenceResult, NativePlifNeuron,
    NativeAlifNeuron, NativeAelifNeuron,
};
pub use spiking_embodied::{
    IzhikevichInitState, IzhikevichStepResult, NativeIzhikevichNeuron, NativeSpikformerBlock,
    NativeBitPackedEventsResult, NativeBitPackedSpikeLinear, NativeEpropLinear,
    NativeStdpSynapse, NativeActionConditionedDynamics, NativeContinuousActionHead,
};
pub use spatial_layers::{
    NativeBatchNorm1d, NativeBatchNorm2d, NativeInstanceNorm2d, NativeRunningNormStats,
    NativeConv3d, NativeConvTranspose2d, NativeMaxPool2d, NativeAvgPool2d,
    NativeAdaptiveAvgPool2d, NativeUpsample2d, NativePixelShuffle, NativePixelUnshuffle,
    NativePad2d, NativeDropout, NativeDropout2d, NativeDropPath, NativePReLU, NativeFlatten,
};
pub use llama_scientific::{
    NativeLlamaConfig, NativeLlamaBlock, NativeQuantizedLinearQ40,
    NativeQuantizedLlamaForCausalLM, NativeHNetForwardResult, NativeHNetBlock,
    NativeHNetRaggedBackbone, DynamicChunkRouteResult, NativeDynamicChunkRouter,
    NativeFno2dBlock, NativeTttLinearBlock, NativeDeformConv2d, NativeSpectralConv1d,
    NativeSpectralConv2d, NativeEquivariantTpLayer, NativeVoxelRulebook,
    NativeSubmanifoldSparseConv3d,
};
pub use rnn_residual_gnn::{
    NativeGruCell, NativeLstmTrainOutput, NativeLstmCell, NativeStandardResidual,
    NativeHyperConnection, NativeGatedResidualConnection, NativeAttentionResidualResult,
    NativeAttentionResidualConnection, NativeResidualBlock, NativeUnaryPortAdapter,
    NativePortCrossFusionBlock, NativeLutTokenCanonicalizer, NativeMultiHeadNgramHasher,
    NativeAelifSpikingBlock, NativeMpnnEdgeConv, NativeRGcnConv, NativeGlobalGraphPool,
};
pub use moe_and_loops::{
    NativeMoeLayerTrainOutput, NativeMoeLayer, NativeSwiGluExpert, NativeSharedExpertBranch,
    NativeLatentBottleneckProjector, NativeAuxLossFreeBiasState, MoeRoutingPlanInfo,
    NativeUniversalMoeRouter, NativeAvgPoolCompressor, NativeSoftmaxPoolCompressor,
    NativeFpsL2KMeansCompressor, NativeHeavyKvCompressor, NativeLoopedForwardResult,
    NativeLoopedTransformerBlock, NativeHybridSequenceBlock,
};
pub use sampling_data::{
    NativeMtpDepthHead, NativeHardwareAwareConfidenceScheduler, NativeNoiseInjectionConfig,
    NativeFlowChurnConfig, NativeDiffusionStepOptions, DatasetSample, NativeTensorDataset,
    DataLoaderBatchInfo, NativeDataLoader, nn_join_param_path, NnEnumCatalog, nn_enum_catalog,
};
pub use multimodal_bio::{
    NativeSwinWindowAttention, NativeAxialAttention, NativeMMDiTBlock,
    NativeAudioVisualSyncBlock, NativeCausalConv3d, NativeConvTranspose1d, NativeSnakeActivation,
    NativeTriangleAttention, NativeTriangleMultiplicativeUpdate, NativeInvariantPointAttention,
};
pub use multimodal_deform::{
    NativeMultiScaleDeformableAttention, NativeConvTranspose3d, NativePatchEmbed3d,
    NativeUnpatchify3d, NativeSinusoidalTimestepEmbed, nn_cfg_combine, nn_fape_loss,
};
pub use looped_diffusion_rtc::{nn_rtc_blend_prefix_inpaint, nn_latent_cycle_shift_frames};
