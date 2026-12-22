//! # `synop-model` (Layer 4: Model Organization & Runtime State — Classes `155`–`160`)
//!
//! Strict 3-Way Separation (zero training logic, zero external crates):
//! 1. [`topology`] (`155`): Frozen multi-net DAG (`NetRegistry`, 64B `ModelConfig`, `ModelInstance`, `PathRegistry`)
//! 2. [`weights`] (`156`): Zero-copy `WeightBank`, 48B `WeightShardEntry`, ZIP-Slip guarded `ShardedWeightManifest`,
//!    0B `AliasGroupVerifier`, `WeightSource` DIP (`SafetensorsWeightSource`), `ParamOverlayResolver`
//! 3. [`state`] (`157`): Pure functional CoW `ModelStateContainer` (`StateBank`) with strictly 4 non-training slots
//!    (`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`), 32B `StateEpochStamp`, O(1) `fork_branch`
//! 4. [`precision`] (`158`): Unified 64B 4-domain `PathPrecisionEntry` SSOT, 14 `QuantRecipePreset`s,
//!    R6 grad-disconnect gate, `GATE-07` FP32 coordinate pin, downward `QuantFeedbackReport` ingestion
//! 5. [`adapter`] (`159`): Lock-free snapshot `AdapterBank` (`LoRA`/`DoRA`/`QLoRA`/`Steering`), orthogonal
//!    `ParamTransform` (`WeightNorm`/`SpectralNorm`/`SemiStructured2To4`/`ScaleShift`), 0B base copy (INV-5)
//! 6. [`modality`] (`160`): 6-family `ModalityRouter`, 32B RFC 7693 BLAKE2b-256 `ModalityHash`, 48B `ModalitySpanHeader`,
//!    pluggable `ModalityInputCodec`/`ModalityOutputCodec`, `GATE-07` 3D FP32 coordinate enforcement

#![forbid(unsafe_code)]

pub mod adapter;
pub mod blake2b;
pub mod compiled_graph;
pub mod json;
pub mod modality;
pub mod precision;
pub mod recipe;
pub mod runtime;
pub mod state;
pub mod tokenizer;
pub mod topology;
pub mod weights;

pub use adapter::{
    AdapterBank, AdapterId, AdapterKind, AdapterLayerWeights, AdapterOverlayBinding, AdapterSlot,
    AdapterSlotId, AdapterWeightSpec, ParamTransform, ParamTransformOp, ScopedAdapterOverlay,
};
pub use blake2b::Blake2b256;
pub use compiled_graph::CompiledModelGraph;
pub use json::JsonValue;
pub use modality::{
    ActionSafetyBounds, DenseF32ModalityCodec, EncodedModalityBatch, EncoderProjectorBridge,
    ModalityCodecRegistry, ModalityHash, ModalityId, ModalityInputCodec, ModalityKind,
    ModalityOutputCodec, ModalityPayload, ModalityRouter, ModalitySpanHeader,
};
pub use precision::{
    AttnDescaleGranularity, KvCachePrecisionSpec, PathPrecisionEntry, PrecisionMapManager,
    PrecisionRule, PrecisionScope, PrecisionUpdateReceipt, QatStePolicy, QuantFeedbackReport,
    QuantRecipePreset, ScalingType, SurrogateKind,
};
pub use recipe::{
    AelifNeuromorphicRecipe, ArchitectureRegistry, BuiltArchitecture, CausalGqaDecoderRecipe,
    ConformerAudioRecipe, ConvNeXtVisionRecipe, DeepSeekMlaRecipe, DeepSeekV4Recipe,
    DiffusionFlowDiTRecipe, DiffusionGemmaRecipe, Fno2dPdeRecipe, FrontierCompositeLayer,
    FrontierCompositeStack, GaussianSplatting3dRecipe, GraphTransformerGpsRecipe, HNetRecipe,
    HfConfig, HybridSsmRecipe, InstantNgpNerfRecipe, KimiK3Recipe, LLaDARecipe,
    LinearAttentionHybridRecipe, LoopedTransformerRecipe, MiniMaxM4Msa2Recipe,
    ModelArchitectureRecipe, MultilingualEncDecRecipe, MultilingualEncoderRecipe,
    MultimodalVlmRecipe, NemotronLatentMoeRecipe, PhysicalVlaRecipe, Qwen4FrontierRecipe,
    RaonHelmertMhcRecipe, RnntConformerAsrRecipe, SpikformerRecipe, TiDARRecipe, TttTitansRecipe,
    WeightKeyMapper, WeightKeyRule, WorldModelRecipe,
};
pub use runtime::{BoundModelRuntime, ModelExecutor};
pub use state::{
    CalibrationStatsSlot, ControlWindowSlot, DenoisingTrajectorySlot, DiscreteDiffusionStateSlot,
    KvCacheStateRef, ModelStateContainer, ModelStateSlot, ModelStateSlotKind, RuntimeStatePayload,
    SpikingStateSlot, SsmRecurrentState, StateBank, StateBranchId, StateEpochStamp,
    StateForkPolicy, StateSlotId, StateSlotKey, WorldLatentSlot,
};
pub use tokenizer::{
    gpt2_byte_to_unicode, ByteLevelBpeTokenizer, SpecialTokenIds, TokenizerBackend,
    TokenizerLoader, TokenizerRegistry, UnigramTokenizer, WordPieceTokenizer,
};
pub use topology::{
    AliasGroupId, ModelArchFamily, ModelCard, ModelConfig, ModelError, ModelGraphBuilder,
    ModelInstance, ModelResult, ModelRoleCapabilities, ModelRuntime, NetRegistry, NetRole,
    ParamDescriptor, ParamPathId, PathGlobMatcher, PathRegistry, PortEdgeBinding, SubnetDescriptor,
    TopologyEdge,
};
pub use weights::{
    AliasGroupVerifier, BoundWeightView, GgufWeightSource, ParamOverlayResolver,
    QuantizedMemoryWeightSource, SafetensorsWeightSource, ShardedWeightManifest, WeightBank,
    WeightBufferBinder, WeightBufferView, WeightShardEntry, WeightSource, WeightSourceLoader,
    WeightSourceRegistry,
};
