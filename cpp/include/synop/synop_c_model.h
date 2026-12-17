/* Pure ISO C99 ABI subheader for SynOP Layer 4 Model Organization & Runtime State
 * (`synop-model`, 138/138 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_MODEL_H_
#define SYNOP_C_MODEL_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopModelHfConfigHandle SynopModelHfConfigHandle;
typedef struct SynopModelArchRegistryHandle SynopModelArchRegistryHandle;
typedef struct SynopModelBuiltArchHandle SynopModelBuiltArchHandle;
typedef struct SynopModelWeightBankHandle SynopModelWeightBankHandle;
typedef struct SynopModelAdapterLayerWeightsHandle SynopModelAdapterLayerWeightsHandle;
typedef struct SynopModelAdapterBankHandle SynopModelAdapterBankHandle;
typedef struct SynopModelBoundRuntimeHandle SynopModelBoundRuntimeHandle;
typedef struct SynopModelPrecisionManagerHandle SynopModelPrecisionManagerHandle;
typedef struct SynopModelStateContainerHandle SynopModelStateContainerHandle;
typedef struct SynopModelTokenizerHandle SynopModelTokenizerHandle;
typedef struct SynopModelTokenizerRegistryHandle SynopModelTokenizerRegistryHandle;
typedef struct SynopModelActionSafetyBoundsHandle SynopModelActionSafetyBoundsHandle;
typedef struct SynopModelPathGlobMatcherHandle SynopModelPathGlobMatcherHandle;
typedef struct SynopModelParamTransformHandle SynopModelParamTransformHandle;
typedef struct SynopModelWeightKeyMapperHandle SynopModelWeightKeyMapperHandle;
typedef struct SynopModelShardedManifestHandle SynopModelShardedManifestHandle;
typedef struct SynopModelModalityPayloadHandle SynopModelModalityPayloadHandle;
typedef struct SynopModelModalityCodecRegistryHandle SynopModelModalityCodecRegistryHandle;
typedef struct SynopModelGraphBuilderHandle SynopModelGraphBuilderHandle;

/* Fixed-layout POD structs matching `crates/synop-ffi/src/model.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopModelHfConfigInfo {
    double rope_theta;
    double rms_norm_eps;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t architectures_count;
    uint32_t _pad0;
    char model_type[64];
} SynopModelHfConfigInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelHfConfigInfo) == 112, "SynopModelHfConfigInfo size");

typedef struct SynopModelCardInfo {
    uint64_t parameter_count_total;
    uint64_t parameter_count_tied_unique;
    uint64_t topology_fingerprint;
    uint64_t capabilities_bits;
    uint32_t vocab_size;
    uint32_t max_context_len;
    uint32_t runtime_slot_count;
    uint32_t _pad0;
    char model_id[96];
    char arch_family[64];
} SynopModelCardInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelCardInfo) == 208, "SynopModelCardInfo size");

typedef struct SynopModelTopologyInfo {
    uint64_t role_capabilities_bits;
    uint32_t subnet_count;
    uint32_t param_count;
    uint32_t edge_count;
    uint32_t port_binding_count;
    char model_id[96];
} SynopModelTopologyInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelTopologyInfo) == 120, "SynopModelTopologyInfo size");

typedef struct SynopModelPrecisionScopeInfo {
    char forward_dtype[24];
    char backward_dtype[24];
    char accum_dtype[24];
    char norm_accum_dtype[24];
    char softmax_accum_dtype[24];
    char residual_dtype[24];
    uint8_t allow_tf32;
    uint8_t allow_fp8_gemm;
    uint8_t _pad0[6];
} SynopModelPrecisionScopeInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelPrecisionScopeInfo) == 152, "SynopModelPrecisionScopeInfo size");

typedef struct SynopModelPrecisionPathInfo {
    char weight_format[48];
    char forward_dtype[24];
    char accum_dtype[24];
    uint8_t fp32_coord_pinned;
    uint8_t _pad0[7];
} SynopModelPrecisionPathInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelPrecisionPathInfo) == 104, "SynopModelPrecisionPathInfo size");

typedef struct SynopModelQatStePolicyInfo {
    uint32_t surrogate_kind;
    uint8_t mode;
    uint8_t is_dual_axis;
    uint8_t stochastic_bwd_rounding;
    uint8_t clamp_grad_outside_range;
} SynopModelQatStePolicyInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelQatStePolicyInfo) == 8, "SynopModelQatStePolicyInfo size");

typedef struct SynopModelKvCachePrecisionInfo {
    char k_dtype[24];
    char v_dtype[24];
    char scale_dtype[24];
    uint32_t quant_group_size;
    uint8_t descale_granularity;
    uint8_t k_scaling;
    uint8_t v_scaling;
    uint8_t allow_fp8_qk_gemm;
    uint8_t force_fp32_softmax_lse;
    uint8_t is_valid;
    uint8_t _pad0[2];
} SynopModelKvCachePrecisionInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelKvCachePrecisionInfo) == 84, "SynopModelKvCachePrecisionInfo size");

typedef struct SynopModelModalitySpanHeaderInfo {
    uint8_t mm_hash[32];
    uint32_t token_offset;
    uint32_t token_len;
    uint32_t custom_modality_id;
    uint8_t flags;
    uint8_t _pad0[3];
    char encoder_role[32];
    char kind[32];
} SynopModelModalitySpanHeaderInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelModalitySpanHeaderInfo) == 112, "SynopModelModalitySpanHeaderInfo size");

typedef struct SynopModelEncoderProjectorBridgeInfo {
    uint32_t output_dim;
    uint32_t custom_modality_id;
    uint8_t has_projector_role;
    uint8_t requires_fp32_coords;
    uint8_t _pad0[6];
    char kind[32];
    char encoder_role[32];
    char projector_role[32];
    char target_role[32];
} SynopModelEncoderProjectorBridgeInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelEncoderProjectorBridgeInfo) == 144, "SynopModelEncoderProjectorBridgeInfo size");

typedef struct SynopModelWeightSourceInfo {
    uint64_t total_bytes;
    uint32_t entry_count;
    uint32_t _pad0;
    char format_family[48];
} SynopModelWeightSourceInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelWeightSourceInfo) == 64, "SynopModelWeightSourceInfo size");

typedef struct SynopModelStateStampInfo {
    uint64_t epoch;
    uint64_t generation;
    uint32_t slot_count;
    uint32_t _pad0;
} SynopModelStateStampInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopModelStateStampInfo) == 24, "SynopModelStateStampInfo size");

typedef struct SynopModelArchitectureCatalog {
    uint32_t exported_symbol_count;
    uint32_t builtin_recipe_count;
    uint32_t quant_recipe_preset_count;
    uint32_t weight_source_format_count;
    uint32_t gpt2_unicode_vocab_size;
    uint32_t model_config_bytes;
    uint32_t path_precision_entry_bytes;
    uint32_t state_epoch_stamp_bytes;
    uint32_t modality_hash_bytes;
    uint32_t modality_span_header_bytes;
    uint32_t weight_shard_entry_bytes;
    uint32_t _pad0;
} SynopModelArchitectureCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopModelArchitectureCatalog) == 48, "SynopModelArchitectureCatalog size");

/* 1. HfConfig, ArchitectureRegistry & BuiltArchitecture */
SynopStatus synop_model_hf_config_from_json(
    const char* json_cstr,
    SynopModelHfConfigHandle** out_handle
);
void synop_model_hf_config_free(SynopModelHfConfigHandle* handle);
SynopStatus synop_model_hf_config_info(
    const SynopModelHfConfigHandle* handle,
    SynopModelHfConfigInfo* out_info
);
SynopStatus synop_model_hf_config_architecture_at(
    const SynopModelHfConfigHandle* handle,
    size_t index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_model_arch_registry_with_builtins(
    SynopModelArchRegistryHandle** out_handle
);
void synop_model_arch_registry_free(SynopModelArchRegistryHandle* handle);
SynopStatus synop_model_arch_registry_recipe_count(
    const SynopModelArchRegistryHandle* handle,
    uint32_t* out_count
);
SynopStatus synop_model_arch_registry_supports_model_type(
    const SynopModelArchRegistryHandle* handle,
    const char* model_type_cstr,
    bool* out_supported
);
SynopStatus synop_model_arch_registry_build_from_json(
    const SynopModelArchRegistryHandle* handle,
    const char* config_json_cstr,
    uint64_t seed,
    SynopModelBuiltArchHandle** out_built
);
SynopStatus synop_model_arch_registry_build_from_config(
    const SynopModelArchRegistryHandle* handle,
    const SynopModelHfConfigHandle* cfg,
    uint64_t seed,
    SynopModelBuiltArchHandle** out_built
);

void synop_model_built_arch_free(SynopModelBuiltArchHandle* handle);
SynopStatus synop_model_built_arch_family_name(
    const SynopModelBuiltArchHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_built_arch_model_type(
    const SynopModelBuiltArchHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_built_arch_card(
    const SynopModelBuiltArchHandle* handle,
    SynopModelCardInfo* out_card
);
SynopStatus synop_model_built_arch_topology(
    const SynopModelBuiltArchHandle* handle,
    SynopModelTopologyInfo* out_topology
);
SynopStatus synop_model_built_arch_param_path_at(
    const SynopModelBuiltArchHandle* handle,
    size_t index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_built_arch_canonical_param_path_at(
    const SynopModelBuiltArchHandle* handle,
    size_t index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_built_arch_map_hf_key(
    const SynopModelBuiltArchHandle* handle,
    const char* hf_key_cstr,
    char* out_buf,
    size_t cap,
    size_t* out_len,
    bool* out_found
);
SynopStatus synop_model_built_arch_forward(
    const SynopModelBuiltArchHandle* handle,
    const SynopTensorHandle* input_tensor,
    const char* entry_role_cstr,
    SynopTensorHandle** out_tensor
);
SynopStatus synop_model_built_arch_precision_manager(
    const SynopModelBuiltArchHandle* handle,
    const char* preset_cstr,
    SynopModelPrecisionManagerHandle** out_mgr
);
SynopStatus synop_model_built_arch_create_weight_bank(
    const SynopModelBuiltArchHandle* handle,
    SynopModelWeightBankHandle** out_bank
);
SynopStatus synop_model_built_arch_create_adapter_bank(
    const SynopModelBuiltArchHandle* handle,
    const SynopModelWeightBankHandle* weight_bank,
    uint32_t max_resident,
    SynopModelAdapterBankHandle** out_bank
);
SynopStatus synop_model_built_arch_create_bound_runtime(
    const SynopModelBuiltArchHandle* handle,
    const SynopModelAdapterBankHandle* adapter_bank,
    SynopModelBoundRuntimeHandle** out_rt
);
SynopStatus synop_model_built_arch_state_container(
    const SynopModelBuiltArchHandle* handle,
    SynopModelStateContainerHandle** out_state
);
SynopStatus synop_model_built_arch_inspect_weight_source(
    const SynopModelBuiltArchHandle* handle,
    const char* format_cstr,
    const uint8_t* raw_bytes,
    size_t raw_len,
    SynopModelWeightSourceInfo* out_info
);

/* 2. WeightBank, AdapterLayerWeights, AdapterBank & BoundModelRuntime */
void synop_model_weight_bank_free(SynopModelWeightBankHandle* handle);
SynopStatus synop_model_weight_bank_epoch(
    const SynopModelWeightBankHandle* handle,
    uint64_t* out_epoch
);
SynopStatus synop_model_weight_bank_total_physical_bytes(
    const SynopModelWeightBankHandle* handle,
    uint64_t* out_bytes
);
SynopStatus synop_model_weight_bank_verify_complete(
    const SynopModelWeightBankHandle* handle,
    bool* out_ok
);

SynopStatus synop_model_adapter_layer_lora(
    uint32_t path_index,
    const SynopTensorHandle* lora_a,
    const SynopTensorHandle* lora_b,
    uint16_t rank,
    float alpha,
    SynopModelAdapterLayerWeightsHandle** out_handle
);
SynopStatus synop_model_adapter_layer_steering(
    uint32_t path_index,
    const SynopTensorHandle* vector,
    float alpha,
    SynopModelAdapterLayerWeightsHandle** out_handle
);
void synop_model_adapter_layer_free(SynopModelAdapterLayerWeightsHandle* handle);
SynopStatus synop_model_adapter_layer_apply(
    const SynopModelAdapterLayerWeightsHandle* handle,
    const SynopTensorHandle* base_weight,
    SynopTensorHandle** out_tensor
);

void synop_model_adapter_bank_free(SynopModelAdapterBankHandle* handle);
SynopStatus synop_model_adapter_bank_adapter_count(
    const SynopModelAdapterBankHandle* handle,
    uint32_t* out_count
);
SynopStatus synop_model_adapter_bank_register_adapter(
    const SynopModelAdapterBankHandle* handle,
    uint32_t adapter_id,
    const char* name_cstr,
    const char* role_cstr,
    const char* kind_cstr,
    const SynopModelAdapterLayerWeightsHandle* const* layers,
    size_t layer_count,
    uint64_t* out_epoch
);
SynopStatus synop_model_adapter_bank_swap_active_adapter(
    const SynopModelAdapterBankHandle* handle,
    bool has_adapter_id,
    uint32_t adapter_id,
    uint64_t* out_epoch
);
SynopStatus synop_model_adapter_bank_unload_adapter(
    const SynopModelAdapterBankHandle* handle,
    uint32_t adapter_id,
    uint64_t* out_epoch
);

void synop_model_bound_runtime_free(SynopModelBoundRuntimeHandle* handle);
SynopStatus synop_model_bound_runtime_model_id(
    const SynopModelBoundRuntimeHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_bound_runtime_adapter_count(
    const SynopModelBoundRuntimeHandle* handle,
    uint32_t* out_count
);

/* 3. Precision SSOT */
void synop_model_precision_manager_free(SynopModelPrecisionManagerHandle* handle);
SynopStatus synop_model_precision_manager_guard_epoch(
    const SynopModelPrecisionManagerHandle* handle,
    uint64_t* out_epoch
);
SynopStatus synop_model_precision_manager_resolve_path(
    const SynopModelPrecisionManagerHandle* handle,
    uint32_t path_index,
    const char* role_cstr,
    SynopModelPrecisionPathInfo* out_info
);
SynopStatus synop_model_precision_scope_from_dtype(
    const char* forward_dtype_cstr,
    SynopModelPrecisionScopeInfo* out_info
);
SynopStatus synop_model_quant_recipe_preset_count(size_t* out_count);
SynopStatus synop_model_quant_recipe_preset_at(
    size_t index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_qat_ste_policy_init(
    bool dual_axis,
    bool stochastic_bwd_rounding,
    bool clamp_grad_outside_range,
    SynopModelQatStePolicyInfo* out_info
);
SynopStatus synop_model_kv_cache_precision_spec_validate(
    const char* k_dtype_cstr,
    const char* v_dtype_cstr,
    const char* scale_dtype_cstr,
    const char* descale_granularity_cstr,
    const char* k_scaling_cstr,
    const char* v_scaling_cstr,
    bool allow_fp8_qk_gemm,
    bool force_fp32_softmax_lse,
    uint16_t quant_group_size,
    SynopModelKvCachePrecisionInfo* out_info
);

/* 4. CoW ModelStateContainer */
void synop_model_state_container_free(SynopModelStateContainerHandle* handle);
SynopStatus synop_model_state_container_stamp(
    const SynopModelStateContainerHandle* handle,
    SynopModelStateStampInfo* out_stamp
);
SynopStatus synop_model_state_container_advance_epoch(
    SynopModelStateContainerHandle* handle,
    uint64_t expected_epoch,
    uint64_t* out_next_epoch
);
SynopStatus synop_model_state_container_insert_spiking(
    SynopModelStateContainerHandle* handle,
    const char* role_cstr,
    uint32_t slot_id,
    const SynopTensorHandle* membrane_potential
);
SynopStatus synop_model_state_container_insert_world_latent(
    SynopModelStateContainerHandle* handle,
    const char* role_cstr,
    uint32_t slot_id,
    const SynopTensorHandle* latent_z,
    uint64_t world_step
);
SynopStatus synop_model_state_container_insert_control_window(
    SynopModelStateContainerHandle* handle,
    const char* role_cstr,
    uint32_t slot_id,
    const SynopTensorHandle* obs_window,
    const SynopTensorHandle* action_chunk,
    uint32_t control_hz,
    uint64_t tick
);
SynopStatus synop_model_state_container_insert_denoising_trajectory(
    SynopModelStateContainerHandle* handle,
    const char* role_cstr,
    uint32_t slot_id,
    const SynopTensorHandle* noisy_latent,
    uint32_t total_steps
);
SynopStatus synop_model_state_container_insert_discrete_diffusion(
    SynopModelStateContainerHandle* handle,
    const char* role_cstr,
    uint32_t slot_id,
    const uint32_t* prompt_tokens,
    size_t prompt_len,
    size_t gen_len,
    uint32_t mask_token_id,
    uint32_t total_steps,
    uint32_t* out_remaining_masks
);
SynopStatus synop_model_state_container_insert_calibration_stats(
    SynopModelStateContainerHandle* handle,
    const char* role_cstr,
    uint32_t slot_id,
    const SynopTensorHandle* amax_tensor
);
SynopStatus synop_model_state_container_fork_branch(
    const SynopModelStateContainerHandle* handle,
    bool deep,
    SynopModelStateContainerHandle** out_forked
);

/* 5. Pure-Rust Multilingual Tokenizers */
SynopStatus synop_model_tokenizer_from_hf_json(
    const char* json_cstr,
    SynopModelTokenizerHandle** out_handle
);
SynopStatus synop_model_tokenizer_byte_level_bpe_new(
    const char* const* vocab_tokens,
    const uint32_t* vocab_ids,
    size_t vocab_len,
    const char* const* merge_lefts,
    const char* const* merge_rights,
    size_t merge_len,
    const uint32_t* special_ids,
    size_t special_len,
    SynopModelTokenizerHandle** out_handle
);
SynopStatus synop_model_tokenizer_wordpiece_new(
    const char* const* vocab_tokens,
    const uint32_t* vocab_ids,
    size_t vocab_len,
    const char* continuing_prefix_cstr,
    const uint32_t* special_ids,
    size_t special_len,
    bool lowercase,
    SynopModelTokenizerHandle** out_handle
);
SynopStatus synop_model_tokenizer_unigram_new(
    const char* const* pieces,
    const double* scores,
    size_t piece_len,
    const uint32_t* special_ids,
    size_t special_len,
    bool add_dummy_prefix,
    SynopModelTokenizerHandle** out_handle
);
void synop_model_tokenizer_free(SynopModelTokenizerHandle* handle);
SynopStatus synop_model_tokenizer_algorithm_name(
    const SynopModelTokenizerHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_tokenizer_vocab_size(
    const SynopModelTokenizerHandle* handle,
    uint32_t* out_size
);
SynopStatus synop_model_tokenizer_token_to_id(
    const SynopModelTokenizerHandle* handle,
    const char* token_cstr,
    uint32_t* out_id,
    bool* out_found
);
SynopStatus synop_model_tokenizer_id_to_token(
    const SynopModelTokenizerHandle* handle,
    uint32_t id,
    char* out_buf,
    size_t cap,
    size_t* out_len,
    bool* out_found
);
SynopStatus synop_model_tokenizer_is_special_token(
    const SynopModelTokenizerHandle* handle,
    uint32_t id,
    bool* out_is_special
);
SynopStatus synop_model_tokenizer_encode(
    const SynopModelTokenizerHandle* handle,
    const char* text_cstr,
    bool add_special_tokens,
    uint32_t* out_ids,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_tokenizer_decode(
    const SynopModelTokenizerHandle* handle,
    const uint32_t* ids,
    size_t ids_len,
    bool skip_special_tokens,
    char* out_buf,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_model_tokenizer_registry_new(
    SynopModelTokenizerRegistryHandle** out_handle
);
void synop_model_tokenizer_registry_free(SynopModelTokenizerRegistryHandle* handle);
SynopStatus synop_model_tokenizer_registry_load_hf_json(
    const SynopModelTokenizerRegistryHandle* handle,
    const char* json_cstr,
    SynopModelTokenizerHandle** out_tokenizer
);
SynopStatus synop_model_gpt2_byte_to_unicode_at(
    uint8_t byte_val,
    char* out_buf,
    size_t cap,
    size_t* out_len
);

/* 6. Multimodal Routing, BLAKE2b-256, Safety Bounds & Bridges */
SynopStatus synop_model_modality_requires_fp32_coords(
    const char* kind_cstr,
    bool* out_required
);
SynopStatus synop_model_modality_hash(
    const char* kind_cstr,
    uint32_t codec_id,
    const int64_t* shape,
    size_t rank,
    const char* dtype_cstr,
    const uint8_t* raw_bytes,
    size_t raw_len,
    uint8_t* out_digest_32
);
SynopStatus synop_model_blake2b_256(
    const uint8_t* data,
    size_t len,
    const uint8_t* personalization_16,
    uint8_t* out_digest_32
);

SynopStatus synop_model_action_safety_bounds_new(
    const float* lower,
    const float* upper,
    size_t len,
    bool has_max_abs_delta,
    float max_abs_delta,
    SynopModelActionSafetyBoundsHandle** out_handle
);
void synop_model_action_safety_bounds_free(SynopModelActionSafetyBoundsHandle* handle);
SynopStatus synop_model_action_safety_bounds_clamp(
    const SynopModelActionSafetyBoundsHandle* handle,
    const SynopTensorHandle* chunk,
    const float* prev_action,
    size_t prev_action_len,
    SynopTensorHandle** out_tensor
);

SynopStatus synop_model_modality_payload_new(
    const char* kind_cstr,
    const SynopTensorHandle* primary,
    SynopModelModalityPayloadHandle** out_handle
);
void synop_model_modality_payload_free(SynopModelModalityPayloadHandle* handle);
SynopStatus synop_model_modality_payload_validate(
    const SynopModelModalityPayloadHandle* handle,
    bool* out_ok
);
SynopStatus synop_model_modality_payload_kind(
    const SynopModelModalityPayloadHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_model_modality_codec_registry_new(
    SynopModelModalityCodecRegistryHandle** out_handle
);
void synop_model_modality_codec_registry_free(
    SynopModelModalityCodecRegistryHandle* handle
);
SynopStatus synop_model_modality_codec_registry_register_dense_f32_input(
    const SynopModelModalityCodecRegistryHandle* handle,
    uint32_t id,
    const char* kind_cstr,
    uint32_t feature_dim
);
SynopStatus synop_model_modality_codec_registry_has_input_codec(
    const SynopModelModalityCodecRegistryHandle* handle,
    const char* kind_cstr,
    bool* out_has
);

SynopStatus synop_model_modality_span_header_init(
    uint32_t token_offset,
    uint32_t token_len,
    const char* encoder_role_cstr,
    const char* kind_cstr,
    uint8_t flags,
    SynopModelModalitySpanHeaderInfo* out_info
);
SynopStatus synop_model_encoder_projector_bridge_init(
    const char* kind_cstr,
    const char* encoder_role_cstr,
    const char* target_role_cstr,
    uint32_t output_dim,
    const char* projector_role_cstr,
    bool requires_fp32_coords,
    SynopModelEncoderProjectorBridgeInfo* out_info
);

/* 7. PathGlobMatcher, ParamTransform, WeightKeyMapper, ShardedManifest & ModelGraphBuilder */
SynopStatus synop_model_path_glob_matcher_new(
    const char* pattern_cstr,
    SynopModelPathGlobMatcherHandle** out_handle
);
void synop_model_path_glob_matcher_free(SynopModelPathGlobMatcherHandle* handle);
SynopStatus synop_model_path_glob_matcher_pattern(
    const SynopModelPathGlobMatcherHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_path_glob_matcher_matches(
    const SynopModelPathGlobMatcherHandle* handle,
    const char* path_cstr,
    bool* out_matches
);

SynopStatus synop_model_param_transform_weight_norm(
    const SynopTensorHandle* magnitude_g,
    int8_t dim,
    float eps,
    SynopModelParamTransformHandle** out_handle
);
SynopStatus synop_model_param_transform_spectral_norm(
    const SynopTensorHandle* u_vec,
    uint8_t power_iterations,
    float eps,
    SynopModelParamTransformHandle** out_handle
);
SynopStatus synop_model_param_transform_semi_structured_2to4(
    const SynopTensorHandle* mask_2_4,
    uint8_t inner_axis,
    SynopModelParamTransformHandle** out_handle
);
SynopStatus synop_model_param_transform_scale_shift(
    const SynopTensorHandle* scale,
    const SynopTensorHandle* shift,
    int8_t axis,
    SynopModelParamTransformHandle** out_handle
);
void synop_model_param_transform_free(SynopModelParamTransformHandle* handle);
SynopStatus synop_model_param_transform_apply(
    const SynopModelParamTransformHandle* handle,
    const SynopTensorHandle* weight,
    SynopTensorHandle** out_tensor
);

SynopStatus synop_model_weight_key_mapper_new(
    SynopModelWeightKeyMapperHandle** out_handle
);
void synop_model_weight_key_mapper_free(SynopModelWeightKeyMapperHandle* handle);
SynopStatus synop_model_weight_key_mapper_add_exact(
    SynopModelWeightKeyMapperHandle* handle,
    const char* hf_key_cstr,
    const char* synop_key_cstr
);
SynopStatus synop_model_weight_key_mapper_add_prefix(
    SynopModelWeightKeyMapperHandle* handle,
    const char* hf_prefix_cstr,
    const char* synop_prefix_cstr
);
SynopStatus synop_model_weight_key_mapper_rule_count(
    const SynopModelWeightKeyMapperHandle* handle,
    uint32_t* out_count
);
SynopStatus synop_model_weight_key_mapper_map_hf_to_synop(
    const SynopModelWeightKeyMapperHandle* handle,
    const char* hf_key_cstr,
    char* out_buf,
    size_t cap,
    size_t* out_len,
    bool* out_found
);
SynopStatus synop_model_weight_key_mapper_map_synop_to_hf(
    const SynopModelWeightKeyMapperHandle* handle,
    const char* synop_key_cstr,
    char* out_buf,
    size_t cap,
    size_t* out_len,
    bool* out_found
);

SynopStatus synop_model_sharded_manifest_new(
    const char* format_family_cstr,
    const char* const* shard_paths,
    const uint64_t* shard_byte_sizes,
    const uint8_t* shard_digests_32,
    size_t shard_count,
    SynopModelShardedManifestHandle** out_handle
);
void synop_model_sharded_manifest_free(SynopModelShardedManifestHandle* handle);
SynopStatus synop_model_sharded_manifest_shard_count(
    const SynopModelShardedManifestHandle* handle,
    uint32_t* out_count
);
SynopStatus synop_model_sharded_manifest_fingerprint(
    const SynopModelShardedManifestHandle* handle,
    uint64_t* out_fingerprint
);

SynopStatus synop_model_graph_builder_new(
    const char* model_id_cstr,
    uint32_t hidden_size,
    SynopModelGraphBuilderHandle** out_handle
);
void synop_model_graph_builder_free(SynopModelGraphBuilderHandle* handle);
SynopStatus synop_model_graph_builder_add_linear_subnet(
    SynopModelGraphBuilderHandle* handle,
    const char* role_cstr,
    uint32_t in_features,
    uint32_t out_features,
    uint64_t seed
);
SynopStatus synop_model_graph_builder_connect_ports(
    SynopModelGraphBuilderHandle* handle,
    const char* src_role_cstr,
    const char* src_port_cstr,
    const char* dst_role_cstr,
    const char* dst_port_cstr
);
SynopStatus synop_model_graph_builder_pin_fp32_coord_path(
    SynopModelGraphBuilderHandle* handle,
    const char* canonical_path_cstr
);
SynopStatus synop_model_graph_builder_build_summary(
    SynopModelGraphBuilderHandle* handle,
    SynopModelTopologyInfo* out_topology
);

/* 8. JSON Parser, Builtin Recipe Specs & Full 138-Symbol Catalog */
SynopStatus synop_model_parse_json_kind(
    const char* json_cstr,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_builtin_recipe_count(size_t* out_count);
SynopStatus synop_model_builtin_recipe_family_at(
    size_t index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_builtin_recipe_model_type_count(
    size_t recipe_index,
    size_t* out_count
);
SynopStatus synop_model_builtin_recipe_model_type_at(
    size_t recipe_index,
    size_t type_index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_model_architecture_catalog(
    SynopModelArchitectureCatalog* out_catalog
);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_MODEL_H_ */
