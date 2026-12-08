//! # `synop-nn`
//!
//! SynOP v1.3 L4 Neural Network Modules, Pre-Allocated KV-Cache, and Complete `LlamaForCausalLM`
//! with FP32 / `MixedBf16` AMP training, `Safetensors` v1 checkpointing, and incremental decode
//! (zero external crates).

pub mod data;
pub mod diffusion_flow;
pub mod domains;
pub mod hnet;
pub mod init;
pub mod kv_cache;
pub mod layers;
pub mod linear_attn;
pub mod llama;
pub mod looped_transformer;
pub mod module;
pub mod quantized_llama;
pub mod specialized;
pub mod universal_attn;
pub mod vision_ext;
pub mod vision_norm;
pub mod world_physical;

pub use data::{
    Batch, BatchPrefetchIter, DataLoader, DataLoaderCursor, Dataset, RandomSampler, Sampler,
    SequentialSampler, TensorDataset, WeightedRandomSampler,
};
pub use diffusion_flow::{
    ConditionedDiTBlock, ConditionedDiTConfig, NoiseFlowScheduler, NoiseScheduleKind,
};
pub use domains::{GcnConv, GruCell, LifNeuron, MoeExpert, MoeLayer, MultiHeadAttention};
pub use hnet::{DynamicChunkRouter, HNetBlock, HNetConfig, HNetRaggedBackbone};
pub use kv_cache::{KvCache, LayerKvCache};
pub use layers::{Embedding, Linear, RmsNorm, SplitMix64};
pub use linear_attn::{
    HybridSequenceBlock, LinearAttention, LinearAttentionConfig, LinearAttentionVariant,
    SequenceMixer, SequenceMixerKind,
};
pub use llama::{LlamaBlock, LlamaConfig, LlamaForCausalLM};
pub use looped_transformer::{
    InputInjectionMode, LoopedTransformerBlock, LoopedTransformerConfig,
};
pub use module::{
    Activation, Dropout, ExecMode, Flatten, ForwardCtx, Module, NoopParamOverlay, PReLU,
    ParamOverlay, PortCrossFusionBlock, PortModule, ResidualBlock, Sequential, TensorPacket,
    UnaryModule, UnaryPortAdapter, join_param_path,
};
pub use quantized_llama::{QuantizedLinearQ4_0, QuantizedLlamaBlock, QuantizedLlamaForCausalLM};
pub use specialized::{
    Conv3d, ConvTranspose2d, DeformConv2d, EquivariantTpLayer, LstmCell, SpectralConv1d, SsmBlock,
    SubmanifoldSparseConv3d,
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
