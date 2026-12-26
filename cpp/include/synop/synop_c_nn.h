/* Pure ISO C99 ABI subheader for SynOP Layer 3 Neural Networks (`synop-nn`, 188/188 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus`, `SynopTensorHandle`, and `synop_abi.h` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_NN_H_
#define SYNOP_C_NN_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Tag Constants Matching `synop-nn` Rust Dispatch Enums
 * ============================================================================ */

#define SYNOP_NN_ACT_RELU    0u
#define SYNOP_NN_ACT_GELU    1u
#define SYNOP_NN_ACT_SILU    2u
#define SYNOP_NN_ACT_SIGMOID 3u
#define SYNOP_NN_ACT_TANH    4u

#define SYNOP_NN_UPSAMPLE_NEAREST  0u
#define SYNOP_NN_UPSAMPLE_BILINEAR 1u

#define SYNOP_NN_PAD_ZERO        0u
#define SYNOP_NN_PAD_REFLECTION  1u
#define SYNOP_NN_PAD_REPLICATION 2u

#define SYNOP_NN_INJECT_NONE     0u
#define SYNOP_NN_INJECT_ADDITIVE 1u
#define SYNOP_NN_INJECT_GATED    2u

#define SYNOP_NN_AFFINITY_SOFTMAX 0u
#define SYNOP_NN_AFFINITY_SIGMOID 1u

#define SYNOP_NN_PRED_EPSILON      0u
#define SYNOP_NN_PRED_SAMPLE       1u
#define SYNOP_NN_PRED_V_PREDICTION 2u

#define SYNOP_NN_VAR_FIXED_SMALL 0u
#define SYNOP_NN_VAR_FIXED_LARGE 1u

#define SYNOP_NN_SCATTER_SUM  0u
#define SYNOP_NN_SCATTER_MEAN 1u
#define SYNOP_NN_SCATTER_MAX  2u

#define SYNOP_NN_SURROGATE_FAST_SIGMOID 0u
#define SYNOP_NN_SURROGATE_ATAN         1u
#define SYNOP_NN_SURROGATE_SUPER_SPIKE  2u
#define SYNOP_NN_SURROGATE_TRIANGULAR   3u

#define SYNOP_NN_RESET_ZERO_HARD     0u
#define SYNOP_NN_RESET_SUBTRACT_SOFT 1u

#define SYNOP_NN_AELIF_ADAPTING 0u
#define SYNOP_NN_AELIF_BURSTING 1u
#define SYNOP_NN_AELIF_TONIC    2u

#define SYNOP_NN_IZHIKEVICH_REGULAR_SPIKING 0u
#define SYNOP_NN_IZHIKEVICH_FAST_SPIKING    1u
#define SYNOP_NN_IZHIKEVICH_CHATTERING      2u

#define SYNOP_NN_ACTION_DIRECT_REGRESSION 0u
#define SYNOP_NN_ACTION_FLOW_VELOCITY     1u

#define SYNOP_NN_SAMPLER_SEQUENTIAL 0u
#define SYNOP_NN_SAMPLER_RANDOM     1u
#define SYNOP_NN_SAMPLER_WEIGHTED   2u

#define SYNOP_NN_DLOOP_SUM_LOG_PROB 0u
#define SYNOP_NN_DLOOP_MEAN_LOG_PROB 1u
#define SYNOP_NN_DLOOP_PRODUCT_PROB 2u

/* ============================================================================
 * Fixed-Layout POD Structs Matching `crates/synop-ffi/src/nn.rs` `#[repr(C)]`
 * ============================================================================ */

typedef struct SynopNnLlamaConfig {
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t d_ff;
    float rope_theta;
    float rms_eps;
} SynopNnLlamaConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopNnLlamaConfig) == 32, "SynopNnLlamaConfig size");

typedef struct SynopNnRaonProjectionMetrics {
    double rho;
    double gamma;
} SynopNnRaonProjectionMetrics;
SYNOP_STATIC_ASSERT(sizeof(SynopNnRaonProjectionMetrics) == 16, "SynopNnRaonProjectionMetrics size");

typedef struct SynopNnMoeTelemetry {
    double total_balance_loss;
    double load_cv;
    uint32_t num_tokens;
    uint32_t top_k;
    uint32_t total_routed_assignments;
    uint32_t dropped_assignments;
} SynopNnMoeTelemetry;
SYNOP_STATIC_ASSERT(sizeof(SynopNnMoeTelemetry) == 32, "SynopNnMoeTelemetry size");

typedef struct SynopNnMaskedDiffusionElbo {
    double loss;
    uint32_t masked_count;
    uint32_t _pad0;
} SynopNnMaskedDiffusionElbo;
SYNOP_STATIC_ASSERT(sizeof(SynopNnMaskedDiffusionElbo) == 16, "SynopNnMaskedDiffusionElbo size");

typedef struct SynopNnBitPackedStats {
    double density;
    uint32_t active_events;
    uint32_t _pad0;
} SynopNnBitPackedStats;
SYNOP_STATIC_ASSERT(sizeof(SynopNnBitPackedStats) == 16, "SynopNnBitPackedStats size");

typedef struct SynopNnDiffusionStepConfig {
    uint32_t prediction_type;
    uint32_t variance_type;
    uint32_t num_inference_steps;
    float clip_sample;
    float dynamic_thresholding_ratio;
    uint8_t has_clip_sample;
    uint8_t has_dynamic_thresholding;
    uint8_t _pad0[2];
    float flow_s_churn;
    float flow_s_noise;
} SynopNnDiffusionStepConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopNnDiffusionStepConfig) == 32, "SynopNnDiffusionStepConfig size");

typedef struct SynopNnCatalog {
    uint32_t pub_use_symbol_count;
    uint32_t linear_bytes;
    uint32_t llama_config_bytes;
    uint32_t llama_model_bytes;
    uint32_t kv_cache_bytes;
    uint32_t universal_attn_bytes;
    uint32_t linear_attn_bytes;
    uint32_t universal_moe_bytes;
    uint32_t sparse_attn_bytes;
    uint32_t engram_block_bytes;
    uint32_t hnet_block_bytes;
    uint32_t noise_flow_scheduler_bytes;
    uint32_t discrete_diffusion_bytes;
    uint32_t spikformer_block_bytes;
    uint32_t graph_batch_bytes;
    uint32_t action_dynamics_bytes;
} SynopNnCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopNnCatalog) == 64, "SynopNnCatalog size");

/* ============================================================================
 * Opaque 8-Byte RAII Handles Owned by Rust (`libsynop_ffi`)
 * ============================================================================ */

typedef struct SynopNnLinearHandle SynopNnLinearHandle;
typedef struct SynopNnEmbeddingHandle SynopNnEmbeddingHandle;
typedef struct SynopNnRmsNormHandle SynopNnRmsNormHandle;
typedef struct SynopNnUnaryModuleHandle SynopNnUnaryModuleHandle;
typedef struct SynopNnSequentialHandle SynopNnSequentialHandle;
typedef struct SynopNnRunningNormStatsHandle SynopNnRunningNormStatsHandle;
typedef struct SynopNnPortFusionHandle SynopNnPortFusionHandle;
typedef struct SynopNnRaonProjectorHandle SynopNnRaonProjectorHandle;
typedef struct SynopNnSinkhornProjectorHandle SynopNnSinkhornProjectorHandle;
typedef struct SynopNnResidualConnHandle SynopNnResidualConnHandle;
typedef struct SynopNnAttnResidualHandle SynopNnAttnResidualHandle;
typedef struct SynopNnMhaHandle SynopNnMhaHandle;
typedef struct SynopNnUniversalAttnHandle SynopNnUniversalAttnHandle;
typedef struct SynopNnSparseAttnHandle SynopNnSparseAttnHandle;
typedef struct SynopNnKvCompressorHandle SynopNnKvCompressorHandle;
typedef struct SynopNnLinearAttnHandle SynopNnLinearAttnHandle;
typedef struct SynopNnHybridBlockHandle SynopNnHybridBlockHandle;
typedef struct SynopNnLoopedBlockHandle SynopNnLoopedBlockHandle;
typedef struct SynopNnUniversalMoeHandle SynopNnUniversalMoeHandle;
typedef struct SynopNnMoeRouterHandle SynopNnMoeRouterHandle;
typedef struct SynopNnMoeLayerHandle SynopNnMoeLayerHandle;
typedef struct SynopNnAuxBiasHandle SynopNnAuxBiasHandle;
typedef struct SynopNnLatentProjectorHandle SynopNnLatentProjectorHandle;
typedef struct SynopNnSwiGluExpertHandle SynopNnSwiGluExpertHandle;
typedef struct SynopNnSharedExpertHandle SynopNnSharedExpertHandle;
typedef struct SynopNnKvCacheHandle SynopNnKvCacheHandle;
typedef struct SynopNnLlamaBlockHandle SynopNnLlamaBlockHandle;
typedef struct SynopNnLlamaHandle SynopNnLlamaHandle;
typedef struct SynopNnQuantizedLinearQ40Handle SynopNnQuantizedLinearQ40Handle;
typedef struct SynopNnQuantizedLlamaHandle SynopNnQuantizedLlamaHandle;
typedef struct SynopNnEngramHandle SynopNnEngramHandle;
typedef struct SynopNnTokenCanonHandle SynopNnTokenCanonHandle;
typedef struct SynopNnNgramHasherHandle SynopNnNgramHasherHandle;
typedef struct SynopNnHNetHandle SynopNnHNetHandle;
typedef struct SynopNnHNetRaggedHandle SynopNnHNetRaggedHandle;
typedef struct SynopNnDynamicChunkRouterHandle SynopNnDynamicChunkRouterHandle;
typedef struct SynopNnFno2dHandle SynopNnFno2dHandle;
typedef struct SynopNnSpectralConv2dHandle SynopNnSpectralConv2dHandle;
typedef struct SynopNnTttLinearHandle SynopNnTttLinearHandle;
typedef struct SynopNnEquivariantTpHandle SynopNnEquivariantTpHandle;
typedef struct SynopNnVoxelRulebookHandle SynopNnVoxelRulebookHandle;
typedef struct SynopNnSparseConv3dHandle SynopNnSparseConv3dHandle;
typedef struct SynopNnGruCellHandle SynopNnGruCellHandle;
typedef struct SynopNnLstmCellHandle SynopNnLstmCellHandle;
typedef struct SynopNnNoiseFlowHandle SynopNnNoiseFlowHandle;
typedef struct SynopNnDiTBlockHandle SynopNnDiTBlockHandle;
typedef struct SynopNnDiscreteDiffusionHandle SynopNnDiscreteDiffusionHandle;
typedef struct SynopNnDrafterHandle SynopNnDrafterHandle;
typedef struct SynopNnMtpDepthHeadHandle SynopNnMtpDepthHeadHandle;
typedef struct SynopNnVerifySchedulerHandle SynopNnVerifySchedulerHandle;
typedef struct SynopNnGraphBatchHandle SynopNnGraphBatchHandle;
typedef struct SynopNnGcnConvHandle SynopNnGcnConvHandle;
typedef struct SynopNnGraphLayerHandle SynopNnGraphLayerHandle;
typedef struct SynopNnLifHandle SynopNnLifHandle;
typedef struct SynopNnPlifHandle SynopNnPlifHandle;
typedef struct SynopNnAlifHandle SynopNnAlifHandle;
typedef struct SynopNnAelifHandle SynopNnAelifHandle;
typedef struct SynopNnAelifBlockHandle SynopNnAelifBlockHandle;
typedef struct SynopNnIzhikevichHandle SynopNnIzhikevichHandle;
typedef struct SynopNnSpikformerHandle SynopNnSpikformerHandle;
typedef struct SynopNnBitPackedLinearHandle SynopNnBitPackedLinearHandle;
typedef struct SynopNnEpropLinearHandle SynopNnEpropLinearHandle;
typedef struct SynopNnStdpSynapseHandle SynopNnStdpSynapseHandle;
typedef struct SynopNnActionDynamicsHandle SynopNnActionDynamicsHandle;
typedef struct SynopNnActionHeadHandle SynopNnActionHeadHandle;
typedef struct SynopNnTensorDatasetHandle SynopNnTensorDatasetHandle;
typedef struct SynopNnDataLoaderHandle SynopNnDataLoaderHandle;
typedef struct SynopNnSwinWindowAttnHandle SynopNnSwinWindowAttnHandle;
typedef struct SynopNnAxialAttnHandle SynopNnAxialAttnHandle;
typedef struct SynopNnMMDiTBlockHandle SynopNnMMDiTBlockHandle;
typedef struct SynopNnAudioVisualSyncHandle SynopNnAudioVisualSyncHandle;
typedef struct SynopNnCausalConv3dHandle SynopNnCausalConv3dHandle;
typedef struct SynopNnConvTranspose1dHandle SynopNnConvTranspose1dHandle;
typedef struct SynopNnSnakeActivationHandle SynopNnSnakeActivationHandle;
typedef struct SynopNnTriangleAttnHandle SynopNnTriangleAttnHandle;
typedef struct SynopNnTriangleMultHandle SynopNnTriangleMultHandle;
typedef struct SynopNnIpaHandle SynopNnIpaHandle;

/* ============================================================================
 * 1. Core Layers, UnaryModule Factories, Sequential, RunningNorm & PortFusion
 * ============================================================================ */

SynopStatus synop_nn_linear_new(
    size_t in_features,
    size_t out_features,
    bool bias,
    uint64_t seed,
    SynopNnLinearHandle** out_handle
);
void synop_nn_linear_free(SynopNnLinearHandle* handle);
SynopStatus synop_nn_linear_dims(
    const SynopNnLinearHandle* handle,
    size_t* out_in_features,
    size_t* out_out_features
);
SynopStatus synop_nn_linear_weight(
    const SynopNnLinearHandle* handle,
    SynopTensorHandle** out_tensor
);
SynopStatus synop_nn_linear_bias(
    const SynopNnLinearHandle* handle,
    SynopTensorHandle** out_tensor,
    bool* out_has_bias
);
SynopStatus synop_nn_linear_set_weight(
    SynopNnLinearHandle* handle,
    const SynopTensorHandle* weight
);
SynopStatus synop_nn_linear_set_bias(
    SynopNnLinearHandle* handle,
    const SynopTensorHandle* bias
);
SynopStatus synop_nn_linear_forward(
    const SynopNnLinearHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);
SynopStatus synop_nn_linear_quantize_block(
    const SynopNnLinearHandle* handle,
    const char* scheme_cstr,
    SynopNnLinearHandle** out_handle
);

SynopStatus synop_nn_embedding_new(
    size_t vocab_size,
    size_t d_model,
    uint64_t seed,
    SynopNnEmbeddingHandle** out_handle
);
void synop_nn_embedding_free(SynopNnEmbeddingHandle* handle);
SynopStatus synop_nn_embedding_weight(
    const SynopNnEmbeddingHandle* handle,
    SynopTensorHandle** out_tensor
);
SynopStatus synop_nn_embedding_forward(
    const SynopNnEmbeddingHandle* handle,
    const uint32_t* token_ids,
    size_t len,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_rmsnorm_new(
    size_t d_model,
    float eps,
    SynopNnRmsNormHandle** out_handle
);
void synop_nn_rmsnorm_free(SynopNnRmsNormHandle* handle);
SynopStatus synop_nn_rmsnorm_weight(
    const SynopNnRmsNormHandle* handle,
    SynopTensorHandle** out_tensor
);
SynopStatus synop_nn_rmsnorm_eps(const SynopNnRmsNormHandle* handle, float* out_eps);
SynopStatus synop_nn_rmsnorm_forward(
    const SynopNnRmsNormHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

void synop_nn_unary_free(SynopNnUnaryModuleHandle* handle);
SynopStatus synop_nn_unary_forward(
    const SynopNnUnaryModuleHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);
SynopStatus synop_nn_unary_param_count(
    const SynopNnUnaryModuleHandle* handle,
    size_t* out_count
);
SynopStatus synop_nn_unary_linear(
    size_t in_features,
    size_t out_features,
    bool bias,
    uint64_t seed,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_rmsnorm(
    size_t d_model,
    float eps,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_layernorm(
    size_t normalized_shape,
    float eps,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_groupnorm(
    size_t num_groups,
    size_t num_channels,
    float eps,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_batchnorm1d(
    size_t num_features,
    float momentum,
    float eps,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_batchnorm2d(
    size_t num_features,
    float momentum,
    float eps,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_instancenorm2d(
    size_t num_features,
    float eps,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_conv1d(
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t stride,
    size_t padding,
    size_t dilation,
    size_t groups,
    bool bias,
    uint64_t seed,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_conv2d(
    size_t in_channels,
    size_t out_channels,
    size_t k_h,
    size_t k_w,
    size_t s_h,
    size_t s_w,
    size_t p_h,
    size_t p_w,
    size_t d_h,
    size_t d_w,
    size_t groups,
    bool bias,
    uint64_t seed,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_conv3d(
    size_t in_channels,
    size_t out_channels,
    size_t k_d,
    size_t k_h,
    size_t k_w,
    size_t s_d,
    size_t s_h,
    size_t s_w,
    size_t p_d,
    size_t p_h,
    size_t p_w,
    bool bias,
    uint64_t seed,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_conv_transpose2d(
    size_t in_channels,
    size_t out_channels,
    size_t k_h,
    size_t k_w,
    size_t s_h,
    size_t s_w,
    size_t p_h,
    size_t p_w,
    bool bias,
    uint64_t seed,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_max_pool2d(
    size_t k_h,
    size_t k_w,
    size_t s_h,
    size_t s_w,
    size_t p_h,
    size_t p_w,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_avg_pool2d(
    size_t k_h,
    size_t k_w,
    size_t s_h,
    size_t s_w,
    size_t p_h,
    size_t p_w,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_adaptive_avg_pool2d(
    size_t out_h,
    size_t out_w,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_upsample2d(
    size_t out_h,
    size_t out_w,
    uint32_t mode_tag,
    bool align_corners,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_pixel_shuffle(
    size_t upscale_factor,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_pixel_unshuffle(
    size_t downscale_factor,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_pad2d(
    size_t left,
    size_t right,
    size_t top,
    size_t bottom,
    uint32_t mode_tag,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_dropout(float p, SynopNnUnaryModuleHandle** out_handle);
SynopStatus synop_nn_unary_dropout2d(float p, SynopNnUnaryModuleHandle** out_handle);
SynopStatus synop_nn_unary_drop_path(float drop_prob, SynopNnUnaryModuleHandle** out_handle);
SynopStatus synop_nn_unary_prelu(
    size_t num_parameters,
    float init,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_flatten(
    size_t start_dim,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_activation(
    uint32_t act_tag,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_residual_block(
    size_t dim,
    uint64_t seed,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_ssm_block(
    size_t d_model,
    size_t d_state,
    uint64_t seed,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_deform_conv2d(
    size_t in_channels,
    size_t out_channels,
    size_t k_h,
    size_t k_w,
    size_t s_h,
    size_t s_w,
    size_t p_h,
    size_t p_w,
    uint64_t seed,
    SynopNnUnaryModuleHandle** out_handle
);
SynopStatus synop_nn_unary_spectral_conv1d(
    size_t in_channels,
    size_t out_channels,
    size_t modes,
    uint64_t seed,
    SynopNnUnaryModuleHandle** out_handle
);

SynopStatus synop_nn_sequential_new(SynopNnSequentialHandle** out_handle);
void synop_nn_sequential_free(SynopNnSequentialHandle* handle);
SynopStatus synop_nn_sequential_push(
    SynopNnSequentialHandle* seq,
    SynopNnUnaryModuleHandle** layer_inout
);
SynopStatus synop_nn_sequential_len(
    const SynopNnSequentialHandle* seq,
    size_t* out_len
);
SynopStatus synop_nn_sequential_param_count(
    const SynopNnSequentialHandle* seq,
    size_t* out_count
);
SynopStatus synop_nn_sequential_forward(
    const SynopNnSequentialHandle* seq,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_running_norm_stats_new(
    size_t num_features,
    SynopNnRunningNormStatsHandle** out_handle
);
void synop_nn_running_norm_stats_free(SynopNnRunningNormStatsHandle* handle);
SynopStatus synop_nn_running_norm_stats_tensors(
    const SynopNnRunningNormStatsHandle* handle,
    SynopTensorHandle** out_mean,
    SynopTensorHandle** out_var
);

SynopStatus synop_nn_port_fusion_new(
    size_t d_hidden,
    size_t d_cond,
    size_t d_out,
    uint64_t seed,
    SynopNnPortFusionHandle** out_handle
);
void synop_nn_port_fusion_free(SynopNnPortFusionHandle* handle);
SynopStatus synop_nn_port_fusion_forward(
    const SynopNnPortFusionHandle* handle,
    const SynopTensorHandle* hidden,
    const SynopTensorHandle* cond,
    SynopTensorHandle** out_y
);
SynopStatus synop_nn_unary_port_adapter_apply(
    size_t in_features,
    size_t out_features,
    uint64_t seed,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

/* ============================================================================
 * 2. Residual Highways & Birkhoff Polytope (Raon-Helmert / Sinkhorn / mHC / AttnRes)
 * ============================================================================ */

SynopStatus synop_nn_build_helmert_basis(
    size_t n,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_nn_join_param_path(
    const char* prefix_cstr,
    const char* name_cstr,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);

SynopStatus synop_nn_raon_projector_new(
    size_t num_branches,
    float eta,
    SynopNnRaonProjectorHandle** out_handle
);
void synop_nn_raon_projector_free(SynopNnRaonProjectorHandle* handle);
SynopStatus synop_nn_raon_projector_param_len(
    const SynopNnRaonProjectorHandle* handle,
    size_t* out_param_len
);
SynopStatus synop_nn_raon_projector_project(
    const SynopNnRaonProjectorHandle* handle,
    const float* z_params,
    size_t z_len,
    float* out_matrix,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_nn_raon_projector_project_detailed(
    const SynopNnRaonProjectorHandle* handle,
    const float* z_params,
    size_t z_len,
    float eta_override,
    bool has_eta_override,
    float* out_matrix,
    size_t cap,
    size_t* out_len,
    SynopNnRaonProjectionMetrics* out_metrics
);

SynopStatus synop_nn_sinkhorn_projector_new(
    size_t num_branches,
    size_t iters,
    SynopNnSinkhornProjectorHandle** out_handle
);
void synop_nn_sinkhorn_projector_free(SynopNnSinkhornProjectorHandle* handle);
SynopStatus synop_nn_sinkhorn_projector_project(
    const SynopNnSinkhornProjectorHandle* handle,
    const float* params,
    size_t len,
    float* out_matrix,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_nn_residual_standard_new(SynopNnResidualConnHandle** out_handle);
SynopStatus synop_nn_residual_hyper_new(
    size_t num_branches,
    uint64_t seed,
    SynopNnResidualConnHandle** out_handle
);
SynopStatus synop_nn_residual_gated_new(
    size_t d_model,
    size_t num_branches,
    uint64_t seed,
    SynopNnResidualConnHandle** out_handle
);
SynopStatus synop_nn_residual_mhc_raon_new(
    size_t num_branches,
    float eta,
    uint64_t seed,
    SynopNnResidualConnHandle** out_handle
);
SynopStatus synop_nn_residual_mhc_sinkhorn_new(
    size_t num_branches,
    size_t iters,
    uint64_t seed,
    SynopNnResidualConnHandle** out_handle
);
void synop_nn_residual_free(SynopNnResidualConnHandle* handle);
SynopStatus synop_nn_residual_name(
    const SynopNnResidualConnHandle* handle,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);
SynopStatus synop_nn_residual_num_branches(
    const SynopNnResidualConnHandle* handle,
    size_t* out_num_branches
);
SynopStatus synop_nn_residual_apply_step(
    const SynopNnResidualConnHandle* handle,
    const SynopTensorHandle* x,
    const SynopTensorHandle* sublayer_out,
    SynopTensorHandle** out_y
);
SynopStatus synop_nn_residual_mhc_mixing_matrix(
    const SynopNnResidualConnHandle* handle,
    float* out_matrix,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_nn_attn_residual_full_new(
    size_t d_model,
    uint64_t seed,
    SynopNnAttnResidualHandle** out_handle
);
SynopStatus synop_nn_attn_residual_block_new(
    size_t d_model,
    uint64_t seed,
    SynopNnAttnResidualHandle** out_handle
);
void synop_nn_attn_residual_free(SynopNnAttnResidualHandle* handle);
SynopStatus synop_nn_attn_residual_attend(
    const SynopNnAttnResidualHandle* handle,
    const SynopTensorHandle* const* candidates,
    size_t count,
    SynopTensorHandle** out_y,
    float* out_weights,
    size_t weights_cap,
    size_t* out_weights_len
);

/* ============================================================================
 * 3. Attention, Sparse Attention, KV Compressors, Linear / Hybrid / Looped
 * ============================================================================ */

SynopStatus synop_nn_mha_new(
    size_t d_model,
    size_t n_heads,
    uint64_t seed,
    SynopNnMhaHandle** out_handle
);
void synop_nn_mha_free(SynopNnMhaHandle* handle);
SynopStatus synop_nn_mha_forward(
    const SynopNnMhaHandle* handle,
    const SynopTensorHandle* q_in,
    const SynopTensorHandle* kv_in,
    bool is_causal,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_universal_attn_causal_gqa(
    size_t d_model,
    size_t n_heads,
    size_t n_kv_heads,
    float rope_theta,
    uint64_t seed,
    SynopNnUniversalAttnHandle** out_handle
);
SynopStatus synop_nn_universal_attn_bidirectional(
    size_t d_model,
    size_t n_heads,
    bool qk_norm,
    uint64_t seed,
    SynopNnUniversalAttnHandle** out_handle
);
SynopStatus synop_nn_universal_attn_causal_mla(
    size_t d_model,
    size_t n_heads,
    size_t q_lora_rank,
    size_t kv_lora_rank,
    size_t qk_head_dim,
    size_t v_head_dim,
    uint64_t seed,
    SynopNnUniversalAttnHandle** out_handle
);
void synop_nn_universal_attn_free(SynopNnUniversalAttnHandle* handle);
SynopStatus synop_nn_universal_attn_forward(
    const SynopNnUniversalAttnHandle* handle,
    const SynopTensorHandle* hidden,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_sparse_attn_gated_mla(
    size_t d_model,
    size_t num_q_heads,
    size_t head_dim,
    size_t rotary_dim,
    size_t block_tokens,
    size_t top_k_blocks,
    uint64_t seed,
    SynopNnSparseAttnHandle** out_handle
);
void synop_nn_sparse_attn_free(SynopNnSparseAttnHandle* handle);
SynopStatus synop_nn_sparse_attn_forward(
    const SynopNnSparseAttnHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_kv_compressor_avg_pool(
    size_t window,
    SynopNnKvCompressorHandle** out_handle
);
SynopStatus synop_nn_kv_compressor_softmax_pool(
    size_t window,
    size_t d_idx,
    uint64_t seed,
    SynopNnKvCompressorHandle** out_handle
);
SynopStatus synop_nn_kv_compressor_fps_kmeans(
    size_t block_tokens,
    size_t centroids_per_block,
    size_t iters,
    SynopNnKvCompressorHandle** out_handle
);
SynopStatus synop_nn_kv_compressor_heavy(
    size_t window,
    float residual_blend,
    SynopNnKvCompressorHandle** out_handle
);
SynopStatus synop_nn_kv_compressor_identity(SynopNnKvCompressorHandle** out_handle);
void synop_nn_kv_compressor_free(SynopNnKvCompressorHandle* handle);
SynopStatus synop_nn_kv_compressor_ratio(
    const SynopNnKvCompressorHandle* handle,
    size_t* out_ratio
);
SynopStatus synop_nn_kv_compressor_compress_keys(
    const SynopNnKvCompressorHandle* handle,
    const SynopTensorHandle* keys,
    SynopTensorHandle** out_compressed
);

SynopStatus synop_nn_linear_attn_new(
    const char* variant_cstr,
    size_t d_model,
    size_t n_heads,
    uint64_t seed,
    SynopNnLinearAttnHandle** out_handle
);
void synop_nn_linear_attn_free(SynopNnLinearAttnHandle* handle);
SynopStatus synop_nn_linear_attn_forward(
    const SynopNnLinearAttnHandle* handle,
    const SynopTensorHandle* hidden,
    const SynopTensorHandle* init_state,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_state
);

SynopStatus synop_nn_hybrid_block_new(
    size_t d_model,
    size_t n_heads,
    size_t d_ff,
    const char* variant_cstr,
    float norm_eps,
    uint64_t seed,
    SynopNnHybridBlockHandle** out_handle
);
void synop_nn_hybrid_block_free(SynopNnHybridBlockHandle* handle);
SynopStatus synop_nn_hybrid_block_mixer_kind(
    const SynopNnHybridBlockHandle* handle,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);
SynopStatus synop_nn_hybrid_block_forward(
    const SynopNnHybridBlockHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_looped_block_new(
    size_t d_model,
    size_t d_ff,
    size_t num_heads,
    size_t min_loops,
    size_t max_loops,
    float halting_threshold,
    bool has_halting,
    uint32_t injection_mode_tag,
    uint64_t seed,
    SynopNnLoopedBlockHandle** out_handle
);
void synop_nn_looped_block_free(SynopNnLoopedBlockHandle* handle);
SynopStatus synop_nn_looped_block_forward(
    const SynopNnLoopedBlockHandle* handle,
    const SynopTensorHandle* x,
    size_t override_max_loops,
    SynopTensorHandle** out_y,
    size_t* out_loops_executed
);

/* ============================================================================
 * 4. Universal MoE, Router, Experts, Latent Projector & Aux-Loss-Free Bias
 * ============================================================================ */

SynopStatus synop_nn_universal_moe_new(
    size_t d_model,
    size_t num_routed_experts,
    size_t top_k,
    size_t d_ffn_routed,
    size_t num_shared_experts,
    size_t d_ffn_shared,
    size_t latent_dim,
    uint64_t seed,
    SynopNnUniversalMoeHandle** out_handle
);
void synop_nn_universal_moe_free(SynopNnUniversalMoeHandle* handle);
SynopStatus synop_nn_universal_moe_forward(
    const SynopNnUniversalMoeHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y,
    SynopNnMoeTelemetry* out_telemetry,
    uint32_t* out_expert_loads,
    size_t loads_cap,
    size_t* out_loads_len
);

SynopStatus synop_nn_moe_router_new(
    size_t d_model,
    size_t num_experts,
    size_t top_k,
    uint32_t affinity_tag,
    bool norm_topk_prob,
    float routed_scaling_factor,
    float bias_gamma,
    uint64_t seed,
    SynopNnMoeRouterHandle** out_handle
);
void synop_nn_moe_router_free(SynopNnMoeRouterHandle* handle);
SynopStatus synop_nn_moe_router_route(
    const SynopNnMoeRouterHandle* handle,
    const SynopTensorHandle* x,
    size_t batch_size,
    SynopNnMoeTelemetry* out_telemetry,
    uint32_t* out_expert_loads,
    size_t loads_cap,
    size_t* out_loads_len
);

SynopStatus synop_nn_moe_layer_new(
    size_t d_model,
    size_t d_ff,
    size_t num_experts,
    uint64_t seed,
    SynopNnMoeLayerHandle** out_handle
);
void synop_nn_moe_layer_free(SynopNnMoeLayerHandle* handle);
SynopStatus synop_nn_moe_layer_forward(
    const SynopNnMoeLayerHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_probs
);

SynopStatus synop_nn_aux_bias_new(
    size_t num_experts,
    float update_rate_gamma,
    float bias_clamp,
    bool has_bias_clamp,
    SynopNnAuxBiasHandle** out_handle
);
void synop_nn_aux_bias_free(SynopNnAuxBiasHandle* handle);
SynopStatus synop_nn_aux_bias_update(
    SynopNnAuxBiasHandle* handle,
    const uint32_t* expert_loads,
    size_t len
);
SynopStatus synop_nn_aux_bias_copy(
    const SynopNnAuxBiasHandle* handle,
    float* out_biases,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_nn_latent_projector_new(
    size_t d_model,
    size_t d_latent,
    bool use_latent_norm,
    uint64_t seed,
    SynopNnLatentProjectorHandle** out_handle
);
void synop_nn_latent_projector_free(SynopNnLatentProjectorHandle* handle);
SynopStatus synop_nn_latent_projector_ratio(
    const SynopNnLatentProjectorHandle* handle,
    float* out_ratio
);
SynopStatus synop_nn_latent_projector_compress(
    const SynopNnLatentProjectorHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_z
);
SynopStatus synop_nn_latent_projector_expand(
    const SynopNnLatentProjectorHandle* handle,
    const SynopTensorHandle* z,
    SynopTensorHandle** out_x
);

SynopStatus synop_nn_swiglu_expert_new(
    size_t d_io,
    size_t d_ffn,
    uint64_t seed,
    SynopNnSwiGluExpertHandle** out_handle
);
void synop_nn_swiglu_expert_free(SynopNnSwiGluExpertHandle* handle);
SynopStatus synop_nn_swiglu_expert_forward(
    const SynopNnSwiGluExpertHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_shared_expert_new(
    size_t num_shared,
    size_t d_model,
    size_t d_ffn_shared,
    bool with_sigmoid_gate,
    uint64_t seed,
    SynopNnSharedExpertHandle** out_handle
);
void synop_nn_shared_expert_free(SynopNnSharedExpertHandle* handle);
SynopStatus synop_nn_shared_expert_forward(
    const SynopNnSharedExpertHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

/* ============================================================================
 * 5. LlamaForCausalLM, LlamaBlock, KvCache & Q4_0 Quantized Llama
 * ============================================================================ */

SynopStatus synop_nn_kv_cache_new(
    size_t n_layers,
    size_t batch_size,
    size_t n_kv_heads,
    size_t max_seq_len,
    size_t head_dim,
    SynopNnKvCacheHandle** out_handle
);
void synop_nn_kv_cache_free(SynopNnKvCacheHandle* handle);
SynopStatus synop_nn_kv_cache_info(
    const SynopNnKvCacheHandle* handle,
    size_t* out_seq_len,
    size_t* out_max_seq_len,
    size_t* out_num_layers
);
SynopStatus synop_nn_kv_cache_reset(SynopNnKvCacheHandle* handle);

SynopStatus synop_nn_llama_block_new(
    const SynopNnLlamaConfig* cfg,
    uint64_t seed,
    SynopNnLlamaBlockHandle** out_handle
);
void synop_nn_llama_block_free(SynopNnLlamaBlockHandle* handle);
SynopStatus synop_nn_llama_block_forward(
    const SynopNnLlamaBlockHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);
SynopStatus synop_nn_llama_block_num_params(
    const SynopNnLlamaBlockHandle* handle,
    size_t* out_count
);

SynopStatus synop_nn_llama_new(
    const SynopNnLlamaConfig* cfg,
    uint64_t seed,
    SynopNnLlamaHandle** out_handle
);
void synop_nn_llama_free(SynopNnLlamaHandle* handle);
SynopStatus synop_nn_llama_forward(
    const SynopNnLlamaHandle* handle,
    const uint32_t* token_ids,
    size_t batch,
    size_t seq_len,
    SynopTensorHandle** out_logits
);
SynopStatus synop_nn_llama_prefill(
    const SynopNnLlamaHandle* handle,
    const uint32_t* token_ids,
    size_t batch,
    size_t seq_len,
    SynopNnKvCacheHandle* cache,
    SynopTensorHandle** out_logits
);
SynopStatus synop_nn_llama_decode_step(
    const SynopNnLlamaHandle* handle,
    const uint32_t* next_token_ids,
    size_t batch,
    SynopNnKvCacheHandle* cache,
    SynopTensorHandle** out_logits
);
SynopStatus synop_nn_llama_forward_backward_loss(
    const SynopNnLlamaHandle* handle,
    const uint32_t* token_ids,
    const uint32_t* targets,
    size_t batch,
    size_t seq_len,
    double* out_loss
);
SynopStatus synop_nn_llama_save_safetensors(
    const SynopNnLlamaHandle* handle,
    const char* path_cstr
);
SynopStatus synop_nn_llama_load_safetensors(
    SynopNnLlamaHandle* handle,
    const char* path_cstr
);
SynopStatus synop_nn_llama_export_gguf_q4_0(
    const SynopNnLlamaHandle* handle,
    const char* path_cstr
);

SynopStatus synop_nn_quantized_linear_q4_0_from_f32(
    const float* weights,
    size_t len,
    size_t out_features,
    size_t in_features,
    SynopNnQuantizedLinearQ40Handle** out_handle
);
void synop_nn_quantized_linear_q4_0_free(SynopNnQuantizedLinearQ40Handle* handle);
SynopStatus synop_nn_quantized_linear_q4_0_forward(
    const SynopNnQuantizedLinearQ40Handle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_quantized_llama_load_gguf_mmap(
    const char* path_cstr,
    SynopNnQuantizedLlamaHandle** out_handle
);
void synop_nn_quantized_llama_free(SynopNnQuantizedLlamaHandle* handle);
SynopStatus synop_nn_quantized_llama_forward(
    const SynopNnQuantizedLlamaHandle* handle,
    const SynopTensorHandle* tokens,
    SynopTensorHandle** out_logits
);
SynopStatus synop_nn_quantized_llama_prefill(
    const SynopNnQuantizedLlamaHandle* handle,
    const SynopTensorHandle* prompt,
    SynopNnKvCacheHandle* cache,
    SynopTensorHandle** out_logits
);
SynopStatus synop_nn_quantized_llama_decode_step(
    const SynopNnQuantizedLlamaHandle* handle,
    const SynopTensorHandle* next_tokens,
    SynopNnKvCacheHandle* cache,
    SynopTensorHandle** out_logits
);

/* ============================================================================
 * 6. Engram Memory, H-Net, Scientific, Equivariant, Sparse 3D & RNNs
 * ============================================================================ */

SynopStatus synop_nn_engram_new(
    size_t d_model,
    size_t d_mem,
    size_t vocab_size,
    const uint32_t* ngram_orders,
    size_t num_orders,
    size_t heads_per_order,
    size_t base_buckets_per_head,
    uint64_t seed,
    SynopNnEngramHandle** out_handle
);
void synop_nn_engram_free(SynopNnEngramHandle* handle);
SynopStatus synop_nn_engram_forward(
    const SynopNnEngramHandle* handle,
    const SynopTensorHandle* hidden,
    const uint32_t* token_ids,
    size_t num_tokens,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_token_canon_identity(
    size_t vocab_size,
    SynopNnTokenCanonHandle** out_handle
);
SynopStatus synop_nn_token_canon_from_surfaces(
    const char* const* surfaces,
    size_t count,
    SynopNnTokenCanonHandle** out_handle
);
void synop_nn_token_canon_free(SynopNnTokenCanonHandle* handle);
SynopStatus synop_nn_token_canon_unique_count(
    const SynopNnTokenCanonHandle* handle,
    size_t* out_count
);
SynopStatus synop_nn_token_canon_canonicalize(
    const SynopNnTokenCanonHandle* handle,
    const uint32_t* raw_ids,
    size_t len,
    uint32_t* out_ids,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_nn_ngram_hasher_new(
    const uint32_t* ngram_orders,
    size_t num_orders,
    size_t heads_per_order,
    size_t base_buckets,
    SynopNnNgramHasherHandle** out_handle
);
void synop_nn_ngram_hasher_free(SynopNnNgramHasherHandle* handle);
SynopStatus synop_nn_ngram_hasher_info(
    const SynopNnNgramHasherHandle* handle,
    size_t* out_total_heads,
    size_t* out_total_entries
);
SynopStatus synop_nn_ngram_hasher_hash_sequence(
    const SynopNnNgramHasherHandle* handle,
    const uint32_t* canonical_ids,
    size_t len,
    int32_t* out_hashes,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_nn_hnet_new(
    size_t d_byte,
    size_t d_main,
    size_t n_main_heads,
    size_t n_main_kv_heads,
    size_t d_ff_byte,
    size_t d_ff_main,
    float boundary_threshold,
    uint64_t seed,
    SynopNnHNetHandle** out_handle
);
void synop_nn_hnet_free(SynopNnHNetHandle* handle);
SynopStatus synop_nn_hnet_forward(
    const SynopNnHNetHandle* handle,
    const SynopTensorHandle* hidden,
    SynopTensorHandle** out_y,
    float* out_boundary_probs,
    size_t probs_cap,
    size_t* out_probs_len
);

SynopStatus synop_nn_hnet_ragged_new(
    size_t d_main,
    size_t n_heads,
    size_t n_kv_heads,
    size_t d_ff,
    float norm_eps,
    uint64_t seed,
    SynopNnHNetRaggedHandle** out_handle
);
void synop_nn_hnet_ragged_free(SynopNnHNetRaggedHandle* handle);
SynopStatus synop_nn_hnet_ragged_forward(
    const SynopNnHNetRaggedHandle* handle,
    const SynopTensorHandle* packed,
    const int32_t* cu_seqlens,
    size_t num_cu,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_chunk_router_new(
    size_t d_byte,
    float threshold,
    uint64_t seed,
    SynopNnDynamicChunkRouterHandle** out_handle
);
void synop_nn_chunk_router_free(SynopNnDynamicChunkRouterHandle* handle);
SynopStatus synop_nn_chunk_router_route(
    const SynopNnDynamicChunkRouterHandle* handle,
    const SynopTensorHandle* hidden,
    float* out_probs,
    uint8_t* out_boundaries,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_nn_fno2d_new(
    size_t channels,
    size_t grid_h,
    size_t grid_w,
    size_t modes_h,
    size_t modes_w,
    uint64_t seed,
    SynopNnFno2dHandle** out_handle
);
void synop_nn_fno2d_free(SynopNnFno2dHandle* handle);
SynopStatus synop_nn_fno2d_forward(
    const SynopNnFno2dHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_spectral_conv2d_new(
    size_t c_in,
    size_t c_out,
    size_t modes_h,
    size_t modes_w,
    uint64_t seed,
    SynopNnSpectralConv2dHandle** out_handle
);
void synop_nn_spectral_conv2d_free(SynopNnSpectralConv2dHandle* handle);
SynopStatus synop_nn_spectral_conv2d_forward(
    const SynopNnSpectralConv2dHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_ttt_linear_new(
    size_t hidden_size,
    size_t mini_batch_size,
    float base_lr,
    uint64_t seed,
    SynopNnTttLinearHandle** out_handle
);
void synop_nn_ttt_linear_free(SynopNnTttLinearHandle* handle);
SynopStatus synop_nn_ttt_linear_forward(
    const SynopNnTttLinearHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_w,
    SynopTensorHandle** out_b
);

SynopStatus synop_nn_equivariant_tp_new(
    size_t in_channels,
    size_t out_channels,
    uint64_t seed,
    SynopNnEquivariantTpHandle** out_handle
);
void synop_nn_equivariant_tp_free(SynopNnEquivariantTpHandle* handle);
SynopStatus synop_nn_equivariant_tp_forward(
    const SynopNnEquivariantTpHandle* handle,
    const SynopTensorHandle* x,
    const SynopTensorHandle* coords,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_voxel_rulebook_build(
    const int32_t* coords_flat_4,
    size_t num_voxels,
    size_t k_d,
    size_t k_h,
    size_t k_w,
    SynopNnVoxelRulebookHandle** out_handle
);
void synop_nn_voxel_rulebook_free(SynopNnVoxelRulebookHandle* handle);
SynopStatus synop_nn_voxel_rulebook_stats(
    const SynopNnVoxelRulebookHandle* handle,
    size_t* out_n_active,
    size_t* out_total_rules
);

SynopStatus synop_nn_sparse_conv3d_new(
    size_t in_channels,
    size_t out_channels,
    size_t k_d,
    size_t k_h,
    size_t k_w,
    bool with_bias,
    uint64_t seed,
    SynopNnSparseConv3dHandle** out_handle
);
void synop_nn_sparse_conv3d_free(SynopNnSparseConv3dHandle* handle);
SynopStatus synop_nn_sparse_conv3d_forward(
    const SynopNnSparseConv3dHandle* handle,
    const SynopTensorHandle* feats,
    const SynopNnVoxelRulebookHandle* rulebook,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_gru_cell_new(
    size_t input_size,
    size_t hidden_size,
    uint64_t seed,
    SynopNnGruCellHandle** out_handle
);
void synop_nn_gru_cell_free(SynopNnGruCellHandle* handle);
SynopStatus synop_nn_gru_cell_unroll(
    const SynopNnGruCellHandle* handle,
    const SynopTensorHandle* const* xs,
    size_t steps,
    const SynopTensorHandle* h0,
    SynopTensorHandle** out_hn
);

SynopStatus synop_nn_lstm_cell_new(
    size_t input_size,
    size_t hidden_size,
    uint64_t seed,
    SynopNnLstmCellHandle** out_handle
);
void synop_nn_lstm_cell_free(SynopNnLstmCellHandle* handle);
SynopStatus synop_nn_lstm_cell_unroll(
    const SynopNnLstmCellHandle* handle,
    const SynopTensorHandle* const* xs,
    size_t steps,
    const SynopTensorHandle* h0,
    const SynopTensorHandle* c0,
    SynopTensorHandle** out_hn,
    SynopTensorHandle** out_cn
);

/* ============================================================================
 * 7. Diffusion / Flow / Discrete Diffusion & Speculative Drafters
 * ============================================================================ */

SynopStatus synop_nn_noise_flow_rectified_flow(
    float shift,
    SynopNnNoiseFlowHandle** out_handle
);
SynopStatus synop_nn_noise_flow_ddim_default(
    size_t num_train_steps,
    float eta,
    SynopNnNoiseFlowHandle** out_handle
);
void synop_nn_noise_flow_free(SynopNnNoiseFlowHandle* handle);
SynopStatus synop_nn_noise_flow_timesteps(
    const SynopNnNoiseFlowHandle* handle,
    size_t num_inference_steps,
    float* out_timesteps,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_nn_noise_flow_add_noise(
    const SynopNnNoiseFlowHandle* handle,
    const SynopTensorHandle* clean_x0,
    const SynopTensorHandle* noise,
    float t_norm,
    SynopTensorHandle** out_xt
);
SynopStatus synop_nn_noise_flow_step(
    const SynopNnNoiseFlowHandle* handle,
    const SynopTensorHandle* model_output,
    float t_curr,
    float t_next,
    const SynopTensorHandle* x_t,
    const SynopNnDiffusionStepConfig* opt_cfg,
    uint64_t seed,
    SynopTensorHandle** out_prev
);
SynopStatus synop_nn_noise_flow_sample_logit_normal(
    size_t batch,
    float mean,
    float std_dev,
    uint64_t seed,
    uint64_t step_idx,
    float* out_timesteps,
    size_t cap
);
SynopStatus synop_nn_noise_flow_sinusoidal_embedding(
    const float* timesteps,
    size_t len,
    size_t dim,
    float max_period,
    SynopTensorHandle** out_emb
);

SynopStatus synop_nn_dit_block_new(
    size_t d_model,
    size_t d_cond,
    size_t n_heads,
    size_t d_ff,
    uint64_t seed,
    SynopNnDiTBlockHandle** out_handle
);
void synop_nn_dit_block_free(SynopNnDiTBlockHandle* handle);
SynopStatus synop_nn_dit_block_forward(
    const SynopNnDiTBlockHandle* handle,
    const SynopTensorHandle* hidden,
    const SynopTensorHandle* cond,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_discrete_diffusion_llada(
    size_t vocab_size,
    uint32_t mask_token_id,
    SynopNnDiscreteDiffusionHandle** out_handle
);
SynopStatus synop_nn_discrete_diffusion_gemma(
    size_t vocab_size,
    uint32_t mask_token_id,
    size_t block_size,
    SynopNnDiscreteDiffusionHandle** out_handle
);
SynopStatus synop_nn_discrete_diffusion_tidar(
    size_t vocab_size,
    uint32_t mask_token_id,
    SynopNnDiscreteDiffusionHandle** out_handle
);
void synop_nn_discrete_diffusion_free(SynopNnDiscreteDiffusionHandle* handle);
SynopStatus synop_nn_discrete_diffusion_corrupt(
    const SynopNnDiscreteDiffusionHandle* handle,
    const uint32_t* clean_ids,
    size_t len,
    size_t prompt_len,
    float t,
    uint64_t seed,
    uint32_t* out_corrupted,
    uint8_t* out_mask_flags
);
SynopStatus synop_nn_discrete_diffusion_elbo_loss(
    const SynopNnDiscreteDiffusionHandle* handle,
    const SynopTensorHandle* logits,
    const uint32_t* clean_ids_flat,
    const uint8_t* mask_flags_flat,
    size_t batch,
    size_t seq_len,
    float t,
    SynopNnMaskedDiffusionElbo* out_elbo
);

SynopStatus synop_nn_drafter_mtp_chain_new(
    size_t vocab_size,
    size_t d_model,
    size_t depth,
    float loss_weight,
    uint64_t seed,
    SynopNnDrafterHandle** out_handle
);
SynopStatus synop_nn_drafter_dflash_new(
    size_t vocab_size,
    size_t d_model,
    size_t block_len,
    size_t num_injected_layers,
    uint64_t seed,
    SynopNnDrafterHandle** out_handle
);
SynopStatus synop_nn_drafter_dspark_new(
    size_t vocab_size,
    size_t d_model,
    size_t low_rank,
    size_t max_steps,
    uint64_t seed,
    SynopNnDrafterHandle** out_handle
);
void synop_nn_drafter_free(SynopNnDrafterHandle* handle);
SynopStatus synop_nn_drafter_propose(
    const SynopNnDrafterHandle* handle,
    const SynopTensorHandle* last_hidden,
    const uint32_t* anchor_tokens,
    size_t batch,
    size_t draft_len,
    uint32_t* out_tokens_flat,
    float* out_conf_flat,
    size_t cap,
    size_t* out_total_tokens,
    size_t* out_forward_passes
);
SynopStatus synop_nn_drafter_mtp_training_loss(
    const SynopNnDrafterHandle* handle,
    const SynopTensorHandle* h_seq,
    const uint32_t* token_ids_flat,
    size_t batch,
    size_t seq_len,
    double* out_total_loss,
    float* out_depth_losses,
    size_t depth_cap,
    size_t* out_depth_len
);

SynopStatus synop_nn_mtp_depth_head_new(
    size_t d_model,
    uint64_t seed,
    SynopNnMtpDepthHeadHandle** out_handle
);
void synop_nn_mtp_depth_head_free(SynopNnMtpDepthHeadHandle* handle);
SynopStatus synop_nn_mtp_depth_head_step(
    const SynopNnMtpDepthHeadHandle* handle,
    const SynopTensorHandle* h_prev,
    const SynopTensorHandle* tok_emb,
    SynopTensorHandle** out_h
);

SynopStatus synop_nn_verify_scheduler_new(
    size_t min_len,
    size_t max_len,
    float survival_stop_threshold,
    SynopNnVerifySchedulerHandle** out_handle
);
void synop_nn_verify_scheduler_free(SynopNnVerifySchedulerHandle* handle);
SynopStatus synop_nn_verify_scheduler_should_stop(
    const SynopNnVerifySchedulerHandle* handle,
    const float* step_confidences,
    size_t len,
    bool* out_stop
);
SynopStatus synop_nn_verify_scheduler_choose_len(
    const SynopNnVerifySchedulerHandle* handle,
    const float* step_confidences,
    size_t len,
    size_t* out_len
);

/* ============================================================================
 * 8. Graph Neural Networks (GNN)
 * ============================================================================ */

SynopStatus synop_nn_graph_batch_new(
    size_t num_nodes,
    const uint32_t* edge_src,
    const uint32_t* edge_dst,
    size_t num_edges,
    const uint32_t* node_graph_id,
    size_t num_graphs,
    SynopNnGraphBatchHandle** out_handle
);
void synop_nn_graph_batch_free(SynopNnGraphBatchHandle* handle);
SynopStatus synop_nn_graph_batch_counts(
    const SynopNnGraphBatchHandle* handle,
    size_t* out_num_nodes,
    size_t* out_num_edges
);
SynopStatus synop_nn_graph_batch_set_edge_attr(
    SynopNnGraphBatchHandle* handle,
    const SynopTensorHandle* edge_attr
);
SynopStatus synop_nn_graph_batch_set_edge_type(
    SynopNnGraphBatchHandle* handle,
    const uint32_t* edge_type,
    size_t num_edges
);

SynopStatus synop_nn_gcn_conv_new(
    size_t in_features,
    size_t out_features,
    uint64_t seed,
    SynopNnGcnConvHandle** out_handle
);
void synop_nn_gcn_conv_free(SynopNnGcnConvHandle* handle);
SynopStatus synop_nn_gcn_conv_forward(
    const SynopNnGcnConvHandle* handle,
    const SynopTensorHandle* x,
    const SynopTensorHandle* edge_src,
    const SynopTensorHandle* edge_dst,
    const SynopTensorHandle* edge_weight,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_graph_gatv2_new(
    size_t in_dim,
    size_t out_head_dim,
    size_t num_heads,
    float neg_slope,
    uint64_t seed,
    SynopNnGraphLayerHandle** out_handle
);
SynopStatus synop_nn_graph_sage_new(
    size_t in_dim,
    size_t out_dim,
    uint32_t agg_tag,
    bool l2_normalize,
    uint64_t seed,
    SynopNnGraphLayerHandle** out_handle
);
SynopStatus synop_nn_graph_gin_new(
    size_t in_dim,
    size_t hidden_dim,
    size_t out_dim,
    float init_eps,
    uint64_t seed,
    SynopNnGraphLayerHandle** out_handle
);
SynopStatus synop_nn_graph_mpnn_edge_new(
    size_t node_dim,
    size_t edge_dim,
    size_t out_dim,
    uint64_t seed,
    SynopNnGraphLayerHandle** out_handle
);
SynopStatus synop_nn_graph_rgcn_new(
    size_t in_dim,
    size_t out_dim,
    size_t num_relations,
    size_t num_bases,
    uint64_t seed,
    SynopNnGraphLayerHandle** out_handle
);
SynopStatus synop_nn_graph_global_pool_new(
    uint32_t op_tag,
    SynopNnGraphLayerHandle** out_handle
);
SynopStatus synop_nn_graph_gps_block_new(
    size_t hidden_size,
    size_t num_heads,
    size_t ffn_hidden,
    uint64_t seed,
    SynopNnGraphLayerHandle** out_handle
);
void synop_nn_graph_layer_free(SynopNnGraphLayerHandle* handle);
SynopStatus synop_nn_graph_layer_forward(
    const SynopNnGraphLayerHandle* handle,
    const SynopTensorHandle* x,
    const SynopNnGraphBatchHandle* graph,
    SynopTensorHandle** out_y
);

/* ============================================================================
 * 9. Neuromorphic SNN (LIF, PLIF, ALIF, AELIF, Izhikevich, Spikformer, BitPacked, e-prop, STDP)
 * ============================================================================ */

SynopStatus synop_nn_lif_new(
    float beta,
    float threshold,
    float surrogate_alpha,
    SynopNnLifHandle** out_handle
);
void synop_nn_lif_free(SynopNnLifHandle* handle);
SynopStatus synop_nn_lif_step(
    const SynopNnLifHandle* handle,
    const SynopTensorHandle* x,
    const SynopTensorHandle* v_prev,
    SynopTensorHandle** out_spikes,
    SynopTensorHandle** out_v_next
);

SynopStatus synop_nn_plif_new(
    size_t num_neurons,
    float init_beta,
    float threshold,
    uint32_t surrogate_tag,
    float surrogate_alpha,
    uint32_t reset_mode_tag,
    SynopNnPlifHandle** out_handle
);
void synop_nn_plif_free(SynopNnPlifHandle* handle);
SynopStatus synop_nn_plif_step(
    const SynopNnPlifHandle* handle,
    const SynopTensorHandle* x,
    const SynopTensorHandle* v_prev,
    SynopTensorHandle** out_spikes,
    SynopTensorHandle** out_v_next,
    SynopTensorHandle** out_v_pre
);
SynopStatus synop_nn_plif_effective_betas(
    const SynopNnPlifHandle* handle,
    float* out_betas,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_nn_alif_new(
    float beta_mem,
    float rho_adapt,
    float base_threshold,
    float beta_adapt,
    uint32_t reset_mode_tag,
    SynopNnAlifHandle** out_handle
);
void synop_nn_alif_free(SynopNnAlifHandle* handle);
SynopStatus synop_nn_alif_step(
    const SynopNnAlifHandle* handle,
    const SynopTensorHandle* x,
    const SynopTensorHandle* v_prev,
    const SynopTensorHandle* a_prev,
    SynopTensorHandle** out_spikes,
    SynopTensorHandle** out_v_next,
    SynopTensorHandle** out_a_next,
    SynopTensorHandle** out_thresh
);

SynopStatus synop_nn_aelif_new(
    size_t num_neurons,
    uint32_t preset_tag,
    uint32_t surrogate_tag,
    float surrogate_alpha,
    SynopNnAelifHandle** out_handle
);
void synop_nn_aelif_free(SynopNnAelifHandle* handle);
SynopStatus synop_nn_aelif_step(
    const SynopNnAelifHandle* handle,
    const SynopTensorHandle* current,
    const SynopTensorHandle* v_prev,
    const SynopTensorHandle* w_prev,
    SynopTensorHandle** out_spikes,
    SynopTensorHandle** out_v_next,
    SynopTensorHandle** out_w_next,
    SynopTensorHandle** out_v_pre
);

SynopStatus synop_nn_aelif_block_new(
    size_t hidden_dim,
    size_t time_steps,
    uint32_t preset_tag,
    uint64_t seed,
    SynopNnAelifBlockHandle** out_handle
);
void synop_nn_aelif_block_free(SynopNnAelifBlockHandle* handle);
SynopStatus synop_nn_aelif_block_forward(
    const SynopNnAelifBlockHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_izhikevich_new(
    uint32_t preset_tag,
    SynopNnIzhikevichHandle** out_handle
);
void synop_nn_izhikevich_free(SynopNnIzhikevichHandle* handle);
SynopStatus synop_nn_izhikevich_init_state(
    const SynopNnIzhikevichHandle* handle,
    size_t n,
    float* out_v,
    float* out_u
);
SynopStatus synop_nn_izhikevich_step(
    const SynopNnIzhikevichHandle* handle,
    const float* i_ext,
    size_t len,
    float* v_inout,
    float* u_inout,
    float* out_spikes
);

SynopStatus synop_nn_spikformer_new(
    size_t hidden_size,
    size_t num_heads,
    size_t ffn_hidden,
    size_t num_timesteps,
    float beta,
    float threshold,
    uint64_t seed,
    SynopNnSpikformerHandle** out_handle
);
void synop_nn_spikformer_free(SynopNnSpikformerHandle* handle);
SynopStatus synop_nn_spikformer_forward(
    const SynopNnSpikformerHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_bitpacked_linear_new(
    size_t in_features,
    size_t out_features,
    bool bias,
    uint64_t seed,
    SynopNnBitPackedLinearHandle** out_handle
);
void synop_nn_bitpacked_linear_free(SynopNnBitPackedLinearHandle* handle);
SynopStatus synop_nn_bitpacked_linear_forward(
    const SynopNnBitPackedLinearHandle* handle,
    const SynopTensorHandle* spikes,
    SynopTensorHandle** out_y,
    SynopNnBitPackedStats* out_stats
);

SynopStatus synop_nn_eprop_linear_new(
    size_t in_features,
    size_t out_features,
    float beta_mem,
    float threshold,
    uint64_t seed,
    SynopNnEpropLinearHandle** out_handle
);
void synop_nn_eprop_linear_free(SynopNnEpropLinearHandle* handle);
SynopStatus synop_nn_eprop_linear_step(
    SynopNnEpropLinearHandle* handle,
    const float* x_pre,
    size_t in_len,
    const float* learning_signal,
    size_t ls_len,
    float* out_spikes,
    size_t out_cap,
    size_t* out_len
);

SynopStatus synop_nn_stdp_synapse_new(
    size_t in_features,
    size_t out_features,
    float init_weight,
    float decay_pre,
    float decay_post,
    float a_plus,
    float a_minus,
    SynopNnStdpSynapseHandle** out_handle
);
void synop_nn_stdp_synapse_free(SynopNnStdpSynapseHandle* handle);
SynopStatus synop_nn_stdp_synapse_update(
    SynopNnStdpSynapseHandle* handle,
    const float* s_pre,
    size_t pre_len,
    const float* s_post,
    size_t post_len
);
SynopStatus synop_nn_stdp_synapse_copy_weight(
    const SynopNnStdpSynapseHandle* handle,
    float* out_weight,
    size_t cap,
    size_t* out_len
);

/* ============================================================================
 * 10. Embodied World Models & TensorDataset / DataLoader
 * ============================================================================ */

SynopStatus synop_nn_action_dynamics_new(
    size_t d_latent,
    size_t d_action,
    size_t d_cond,
    size_t n_heads,
    size_t d_ff,
    bool with_reward_head,
    uint64_t seed,
    SynopNnActionDynamicsHandle** out_handle
);
void synop_nn_action_dynamics_free(SynopNnActionDynamicsHandle* handle);
SynopStatus synop_nn_action_dynamics_step(
    const SynopNnActionDynamicsHandle* handle,
    const SynopTensorHandle* latent,
    const SynopTensorHandle* action,
    SynopTensorHandle** out_next_z,
    SynopTensorHandle** out_reward
);

SynopStatus synop_nn_action_head_new(
    size_t d_cond,
    size_t d_hidden,
    size_t horizon,
    size_t action_dim,
    uint32_t mode_tag,
    float limit,
    float max_delta,
    bool has_max_delta,
    uint64_t seed,
    SynopNnActionHeadHandle** out_handle
);
void synop_nn_action_head_free(SynopNnActionHeadHandle* handle);
SynopStatus synop_nn_action_head_forward(
    const SynopNnActionHeadHandle* handle,
    const SynopTensorHandle* cond,
    SynopTensorHandle** out_actions
);

SynopStatus synop_nn_tensor_dataset_new(
    const float* features,
    size_t feat_len,
    const float* targets,
    size_t tgt_len,
    size_t feat_dim,
    size_t tgt_dim,
    SynopNnTensorDatasetHandle** out_handle
);
void synop_nn_tensor_dataset_free(SynopNnTensorDatasetHandle* handle);
SynopStatus synop_nn_tensor_dataset_len(
    const SynopNnTensorDatasetHandle* handle,
    size_t* out_len
);
SynopStatus synop_nn_tensor_dataset_get(
    const SynopNnTensorDatasetHandle* handle,
    size_t index,
    float* out_features,
    size_t feat_cap,
    size_t* out_feat_len,
    float* out_targets,
    size_t tgt_cap,
    size_t* out_tgt_len
);

SynopStatus synop_nn_data_loader_new(
    const SynopNnTensorDatasetHandle* dataset,
    size_t batch_size,
    uint32_t sampler_tag,
    uint64_t seed,
    const double* weights,
    size_t weights_len,
    size_t num_samples,
    bool drop_last,
    size_t prefetch_factor,
    SynopNnDataLoaderHandle** out_handle
);
void synop_nn_data_loader_free(SynopNnDataLoaderHandle* handle);
SynopStatus synop_nn_data_loader_count_batches(
    const SynopNnDataLoaderHandle* handle,
    size_t epoch,
    size_t start_batch_idx,
    size_t* out_num_batches
);
SynopStatus synop_nn_data_loader_collect_batch(
    const SynopNnDataLoaderHandle* handle,
    size_t epoch,
    size_t batch_idx,
    size_t* out_batch_size,
    float* out_features,
    size_t feat_cap,
    size_t* out_feat_len,
    float* out_targets,
    size_t tgt_cap,
    size_t* out_tgt_len
);

/* ============================================================================
 * 11. Complete 188-Symbol Catalog
 * ============================================================================ */

SynopStatus synop_nn_catalog(SynopNnCatalog* out);

/* ============================================================================
 * 12. Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
 * ============================================================================ */

SynopStatus synop_nn_swin_window_attn_new(
    size_t d_model,
    size_t n_heads,
    size_t window_size,
    size_t shift_size,
    uint64_t seed,
    SynopNnSwinWindowAttnHandle** out_handle
);
void synop_nn_swin_window_attn_free(SynopNnSwinWindowAttnHandle* handle);
SynopStatus synop_nn_swin_window_attn_forward(
    const SynopNnSwinWindowAttnHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_axial_attn_new(
    size_t d_model,
    size_t n_heads,
    bool include_time_axis,
    bool causal_time,
    uint64_t seed,
    SynopNnAxialAttnHandle** out_handle
);
void synop_nn_axial_attn_free(SynopNnAxialAttnHandle* handle);
SynopStatus synop_nn_axial_attn_forward_2d(
    const SynopNnAxialAttnHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);
SynopStatus synop_nn_axial_attn_forward_3d(
    const SynopNnAxialAttnHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_mmdit_block_new(
    size_t d_model,
    size_t d_cond,
    size_t n_heads,
    size_t d_ff,
    bool qk_norm,
    uint64_t seed,
    SynopNnMMDiTBlockHandle** out_handle
);
void synop_nn_mmdit_block_free(SynopNnMMDiTBlockHandle* handle);
SynopStatus synop_nn_mmdit_block_forward(
    const SynopNnMMDiTBlockHandle* handle,
    const SynopTensorHandle* stream_a,
    const SynopTensorHandle* stream_b,
    const SynopTensorHandle* cond,
    SynopTensorHandle** out_a,
    SynopTensorHandle** out_b
);

SynopStatus synop_nn_audiovisual_sync_new(
    size_t d_model,
    size_t n_heads,
    float temporal_sigma,
    uint64_t seed,
    SynopNnAudioVisualSyncHandle** out_handle
);
void synop_nn_audiovisual_sync_free(SynopNnAudioVisualSyncHandle* handle);
SynopStatus synop_nn_audiovisual_sync_forward(
    const SynopNnAudioVisualSyncHandle* handle,
    const SynopTensorHandle* video,
    const SynopTensorHandle* audio,
    SynopTensorHandle** out_video,
    SynopTensorHandle** out_audio
);

SynopStatus synop_nn_causal_conv3d_new(
    size_t in_channels,
    size_t out_channels,
    size_t kt,
    size_t kh,
    size_t kw,
    size_t st,
    size_t sh,
    size_t sw,
    size_t pad_h,
    size_t pad_w,
    bool with_bias,
    uint64_t seed,
    SynopNnCausalConv3dHandle** out_handle
);
void synop_nn_causal_conv3d_free(SynopNnCausalConv3dHandle* handle);
SynopStatus synop_nn_causal_conv3d_forward(
    const SynopNnCausalConv3dHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_conv_transpose1d_new(
    size_t in_channels,
    size_t out_channels,
    size_t kernel_size,
    size_t stride,
    size_t padding,
    size_t output_padding,
    bool with_bias,
    uint64_t seed,
    SynopNnConvTranspose1dHandle** out_handle
);
void synop_nn_conv_transpose1d_free(SynopNnConvTranspose1dHandle* handle);
SynopStatus synop_nn_conv_transpose1d_forward(
    const SynopNnConvTranspose1dHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_snake_activation_new(
    size_t channels,
    SynopNnSnakeActivationHandle** out_handle
);
void synop_nn_snake_activation_free(SynopNnSnakeActivationHandle* handle);
SynopStatus synop_nn_snake_activation_forward(
    const SynopNnSnakeActivationHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_triangle_attn_new(
    size_t c_z,
    size_t c_hidden,
    size_t n_heads,
    bool ending_node,
    uint64_t seed,
    SynopNnTriangleAttnHandle** out_handle
);
void synop_nn_triangle_attn_free(SynopNnTriangleAttnHandle* handle);
SynopStatus synop_nn_triangle_attn_forward(
    const SynopNnTriangleAttnHandle* handle,
    const SynopTensorHandle* z,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_triangle_mult_new(
    size_t c_z,
    size_t c_hidden,
    bool incoming,
    uint64_t seed,
    SynopNnTriangleMultHandle** out_handle
);
void synop_nn_triangle_mult_free(SynopNnTriangleMultHandle* handle);
SynopStatus synop_nn_triangle_mult_forward(
    const SynopNnTriangleMultHandle* handle,
    const SynopTensorHandle* z,
    SynopTensorHandle** out_y
);

SynopStatus synop_nn_ipa_new(
    size_t c_s,
    size_t c_z,
    size_t c_hidden,
    size_t n_heads,
    size_t n_qk_points,
    size_t n_v_points,
    uint64_t seed,
    SynopNnIpaHandle** out_handle
);
void synop_nn_ipa_free(SynopNnIpaHandle* handle);
SynopStatus synop_nn_ipa_forward(
    const SynopNnIpaHandle* handle,
    const SynopTensorHandle* s,
    const SynopTensorHandle* z,
    const SynopTensorHandle* quats,
    const SynopTensorHandle* trans,
    SynopTensorHandle** out_y
);

/* 13. NAVER DLoop Confidence-Gated Speculative Drafting */
SynopStatus synop_nn_dloop_stage_confidence(
    const float* probs,
    size_t count,
    uint32_t metric_tag,
    float* out_score
);

/* 14. Looped Diffusion & Real-Time Chunking (RTC) Stitching */
SynopStatus synop_rtc_blend_prefix_inpaint(
    const float* prev_chunk,
    const float* proposed_chunk,
    size_t horizon,
    size_t action_dim,
    size_t committed_prefix_len,
    size_t delay_steps,
    float soft_mask_decay,
    float* out_blended,
    size_t out_cap
);
SynopStatus synop_latent_cycle_shift_frames(
    const SynopTensorHandle* video_latent,
    size_t shift_offset,
    uint8_t inverse,
    SynopTensorHandle** out_tensor
);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_NN_H_ */
