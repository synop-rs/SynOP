//! Layer 4 (`synop-model`) Node-API v9 bindings (100% Rust `pub use` & Python parity across all 138 symbols):
//! - Universal HF config & 31-family `NativeArchitectureRegistry` (`NativeHfConfig`, `NativeBuiltArchitecture`, `NativeModelGraphBuilder`)
//! - Pure-Rust multilingual tokenizers (`NativeTokenizer`, `NativeByteLevelBpeTokenizer`, `NativeWordPieceTokenizer`, `NativeUnigramTokenizer`, `NativeTokenizerRegistry`)
//! - Multimodal `ModalityHash` (BLAKE2b-256), GATE-07 FP32 checks, `NativeActionSafetyBounds`, `NativeModalityPayload`, `NativeModalityCodecRegistry`, `NativeModalitySpanHeader`, `NativeEncoderProjectorBridge`
//! - Precision SSOT (`model_precision_scope_from_dtype`, `NativePrecisionMapManager`, `NativeKvCachePrecisionSpec`, `NativeQatStePolicy`, `model_all_quant_recipe_presets`)
//! - CoW `NativeModelStateContainer`, `NativeAdapterLayerWeights`, `NativeParamTransform`, `NativePathGlobMatcher`
//! - `NativeWeightBank`, `NativeAdapterBank`, `NativeBoundModelRuntime`, `NativeWeightKeyMapper`, `NativeShardedWeightManifest`
//! - Introspection & full 138-symbol catalog (`model_gpt2_byte_to_unicode`, `model_inspect_weight_source_bytes`, `model_parse_json_kind`, `model_list_builtin_recipe_specs`, `model_inspect_architecture_topology`, `model_architecture_catalog`)

mod config_state;
mod modality_transforms;
mod tokenizers_weights;
mod builder_catalog;

pub use config_state::{
    NativeHfConfig, ModelCardInfo, NativeWeightBank, NativeAdapterBank, NativeBoundModelRuntime,
    PrecisionPathInfo, NativePrecisionMapManager, NativeModelStateContainer,
    NativeBuiltArchitecture, NativeArchitectureRegistry,
};
pub use modality_transforms::{
    NativeTokenizer, model_modality_requires_fp32_coords, model_modality_hash, model_blake2b_256,
    PrecisionScopeInfo, model_precision_scope_from_dtype, model_all_quant_recipe_presets,
    NativeActionSafetyBounds, NativeAdapterLayerWeights, NativePathGlobMatcher,
    NativeParamTransform,
};
pub use tokenizers_weights::{
    model_gpt2_byte_to_unicode, ModelBpeMergePair, NativeByteLevelBpeTokenizer,
    NativeWordPieceTokenizer, ModelUnigramPiece, NativeUnigramTokenizer, NativeTokenizerRegistry,
    NativeWeightKeyMapper, NativeShardedWeightManifest, NativeQatStePolicy,
    NativeModalityPayload, NativeModalityCodecRegistry, ModelWeightSourceInfo,
    model_inspect_weight_source_bytes, model_parse_json_kind, ModelRecipeSpecInfo,
    model_list_builtin_recipe_specs,
};
pub use builder_catalog::{
    ModelGraphBuildSummary, NativeModelGraphBuilder, NativeKvCachePrecisionSpec,
    NativeModalitySpanHeader, NativeEncoderProjectorBridge, ModelArchitectureTopologyInfo,
    model_inspect_architecture_topology, ModelArchitectureCatalog, model_architecture_catalog,
};
