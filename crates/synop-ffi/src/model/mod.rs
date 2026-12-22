//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 4 Model Organization & Runtime State
//! (`synop-model`, 138/138 `pub use` parity).
//!
//! Exposes:
//! - Universal HuggingFace config parsing (`HfConfig`) & 31-family `ArchitectureRegistry` + `BuiltArchitecture`
//! - Weight & Adapter lifecycle (`WeightBank`, `AdapterLayerWeights`, `AdapterBank`, `BoundModelRuntime`, `WeightKeyMapper`, `ShardedWeightManifest`)
//! - Unified 4-domain precision SSOT (`PrecisionMapManager`, `PrecisionScope`, `QatStePolicy`, `KvCachePrecisionSpec`)
//! - Pure functional CoW `ModelStateContainer` (`StateBank`) with all non-training runtime slots & O(1) `fork_branch`
//! - Pure-Rust multilingual tokenizers (`TokenizerLoader`, `TokenizerRegistry`, `ByteLevelBpeTokenizer`, `WordPieceTokenizer`, `UnigramTokenizer`, `gpt2_byte_to_unicode`)
//! - Multimodal routing & safety (`ModalityHash` BLAKE2b-256, `Blake2b256`, GATE-07 FP32 checks, `ActionSafetyBounds`, `ModalityPayload`, `ModalityCodecRegistry`, `ModalitySpanHeader`, `EncoderProjectorBridge`)
//! - Composable `ModelGraphBuilder`, `PathGlobMatcher`, `ParamTransform`, `JsonValue`, weight source inspection, and full 138-symbol `SynopModelArchitectureCatalog`.

mod types;
mod architecture;
mod weights;
mod precision_state;
mod tokenizer;
mod multimodal;
mod builder;
mod catalog;

pub use self::types::{
    SynopModelActionSafetyBoundsHandle, SynopModelAdapterBankHandle,
    SynopModelAdapterLayerWeightsHandle, SynopModelArchRegistryHandle,
    SynopModelArchitectureCatalog, SynopModelBoundRuntimeHandle, SynopModelBuiltArchHandle,
    SynopModelCardInfo, SynopModelEncoderProjectorBridgeInfo, SynopModelGraphBuilderHandle,
    SynopModelHfConfigHandle, SynopModelHfConfigInfo, SynopModelKvCachePrecisionInfo,
    SynopModelModalityCodecRegistryHandle, SynopModelModalityPayloadHandle,
    SynopModelModalitySpanHeaderInfo, SynopModelParamTransformHandle,
    SynopModelPathGlobMatcherHandle, SynopModelPrecisionManagerHandle, SynopModelPrecisionPathInfo,
    SynopModelPrecisionScopeInfo, SynopModelQatStePolicyInfo, SynopModelShardedManifestHandle,
    SynopModelStateContainerHandle, SynopModelStateStampInfo, SynopModelTokenizerHandle,
    SynopModelTokenizerRegistryHandle, SynopModelTopologyInfo, SynopModelWeightBankHandle,
    SynopModelWeightKeyMapperHandle, SynopModelWeightSourceInfo,
};
pub use self::architecture::{
    synop_model_arch_registry_build_from_config, synop_model_arch_registry_build_from_json,
    synop_model_arch_registry_free, synop_model_arch_registry_recipe_count,
    synop_model_arch_registry_supports_model_type, synop_model_arch_registry_with_builtins,
    synop_model_built_arch_canonical_param_path_at, synop_model_built_arch_card,
    synop_model_built_arch_create_adapter_bank, synop_model_built_arch_create_bound_runtime,
    synop_model_built_arch_create_weight_bank, synop_model_built_arch_family_name,
    synop_model_built_arch_forward, synop_model_built_arch_free,
    synop_model_built_arch_inspect_weight_source, synop_model_built_arch_map_hf_key,
    synop_model_built_arch_model_type, synop_model_built_arch_param_path_at,
    synop_model_built_arch_precision_manager, synop_model_built_arch_state_container,
    synop_model_built_arch_topology, synop_model_hf_config_architecture_at,
    synop_model_hf_config_free, synop_model_hf_config_from_json, synop_model_hf_config_info,
};
pub use self::weights::{
    synop_model_adapter_bank_adapter_count, synop_model_adapter_bank_free,
    synop_model_adapter_bank_register_adapter, synop_model_adapter_bank_swap_active_adapter,
    synop_model_adapter_bank_unload_adapter, synop_model_adapter_layer_apply,
    synop_model_adapter_layer_free, synop_model_adapter_layer_lora,
    synop_model_adapter_layer_steering, synop_model_bound_runtime_adapter_count,
    synop_model_bound_runtime_free, synop_model_bound_runtime_model_id,
    synop_model_weight_bank_epoch, synop_model_weight_bank_free,
    synop_model_weight_bank_total_physical_bytes, synop_model_weight_bank_verify_complete,
};
pub use self::precision_state::{
    synop_model_kv_cache_precision_spec_validate, synop_model_precision_manager_free,
    synop_model_precision_manager_guard_epoch, synop_model_precision_manager_resolve_path,
    synop_model_precision_scope_from_dtype, synop_model_qat_ste_policy_init,
    synop_model_quant_recipe_preset_at, synop_model_quant_recipe_preset_count,
    synop_model_state_container_advance_epoch, synop_model_state_container_fork_branch,
    synop_model_state_container_free, synop_model_state_container_insert_calibration_stats,
    synop_model_state_container_insert_control_window,
    synop_model_state_container_insert_denoising_trajectory,
    synop_model_state_container_insert_discrete_diffusion,
    synop_model_state_container_insert_spiking, synop_model_state_container_insert_world_latent,
    synop_model_state_container_stamp,
};
pub use self::tokenizer::{
    synop_model_gpt2_byte_to_unicode_at, synop_model_tokenizer_algorithm_name,
    synop_model_tokenizer_byte_level_bpe_new, synop_model_tokenizer_decode,
    synop_model_tokenizer_encode, synop_model_tokenizer_free, synop_model_tokenizer_from_hf_json,
    synop_model_tokenizer_id_to_token, synop_model_tokenizer_is_special_token,
    synop_model_tokenizer_registry_free, synop_model_tokenizer_registry_load_hf_json,
    synop_model_tokenizer_registry_new, synop_model_tokenizer_token_to_id,
    synop_model_tokenizer_unigram_new, synop_model_tokenizer_vocab_size,
    synop_model_tokenizer_wordpiece_new,
};
pub use self::multimodal::{
    synop_model_action_safety_bounds_clamp, synop_model_action_safety_bounds_free,
    synop_model_action_safety_bounds_new, synop_model_blake2b_256,
    synop_model_encoder_projector_bridge_init, synop_model_modality_codec_registry_free,
    synop_model_modality_codec_registry_has_input_codec, synop_model_modality_codec_registry_new,
    synop_model_modality_codec_registry_register_dense_f32_input, synop_model_modality_hash,
    synop_model_modality_payload_free, synop_model_modality_payload_kind,
    synop_model_modality_payload_new, synop_model_modality_payload_validate,
    synop_model_modality_requires_fp32_coords, synop_model_modality_span_header_init,
};
pub use self::builder::{
    synop_model_graph_builder_add_linear_subnet, synop_model_graph_builder_build_summary,
    synop_model_graph_builder_connect_ports, synop_model_graph_builder_free,
    synop_model_graph_builder_new, synop_model_graph_builder_pin_fp32_coord_path,
    synop_model_param_transform_apply, synop_model_param_transform_free,
    synop_model_param_transform_scale_shift, synop_model_param_transform_semi_structured_2to4,
    synop_model_param_transform_spectral_norm, synop_model_param_transform_weight_norm,
    synop_model_path_glob_matcher_free, synop_model_path_glob_matcher_matches,
    synop_model_path_glob_matcher_new, synop_model_path_glob_matcher_pattern,
    synop_model_sharded_manifest_fingerprint, synop_model_sharded_manifest_free,
    synop_model_sharded_manifest_new, synop_model_sharded_manifest_shard_count,
    synop_model_weight_key_mapper_add_exact, synop_model_weight_key_mapper_add_prefix,
    synop_model_weight_key_mapper_free, synop_model_weight_key_mapper_map_hf_to_synop,
    synop_model_weight_key_mapper_map_synop_to_hf, synop_model_weight_key_mapper_new,
    synop_model_weight_key_mapper_rule_count,
};
pub use self::catalog::{
    synop_model_architecture_catalog, synop_model_builtin_recipe_count,
    synop_model_builtin_recipe_family_at, synop_model_builtin_recipe_model_type_at,
    synop_model_builtin_recipe_model_type_count, synop_model_parse_json_kind,
};
