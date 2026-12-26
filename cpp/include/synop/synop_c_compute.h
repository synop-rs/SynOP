/* Pure ISO C99 ABI subheader for SynOP Layer 1 Compute (`synop-compute`, 331/331 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus`, `SynopTensorHandle`, and `synop_abi.h` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_COMPUTE_H_
#define SYNOP_C_COMPUTE_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII Philox RNG generator handle owned by Rust (`libsynop_ffi`). */
typedef struct SynopGeneratorHandle SynopGeneratorHandle;

/* Tag constants matching `synop_compute` Rust dispatch enums */
#define SYNOP_BINARY_ADD 0u
#define SYNOP_BINARY_SUB 1u
#define SYNOP_BINARY_MUL 2u
#define SYNOP_BINARY_DIV 3u
#define SYNOP_BINARY_MAX 4u
#define SYNOP_BINARY_MIN 5u

#define SYNOP_CMP_EQ 0u
#define SYNOP_CMP_NE 1u
#define SYNOP_CMP_LT 2u
#define SYNOP_CMP_LE 3u
#define SYNOP_CMP_GT 4u
#define SYNOP_CMP_GE 5u

#define SYNOP_UNARY_EXP        0u
#define SYNOP_UNARY_LOG        1u
#define SYNOP_UNARY_SQRT       2u
#define SYNOP_UNARY_RSQRT      3u
#define SYNOP_UNARY_ABS        4u
#define SYNOP_UNARY_NEG        5u
#define SYNOP_UNARY_SIN        6u
#define SYNOP_UNARY_COS        7u
#define SYNOP_UNARY_POW_SCALAR 8u
#define SYNOP_UNARY_CLAMP      9u

#define SYNOP_ACT_RELU        0u
#define SYNOP_ACT_GELU        1u
#define SYNOP_ACT_SILU        2u
#define SYNOP_ACT_SIGMOID     3u
#define SYNOP_ACT_TANH        4u
#define SYNOP_ACT_GELU_EXACT  5u
#define SYNOP_ACT_LEAKY_RELU  6u
#define SYNOP_ACT_ELU         7u
#define SYNOP_ACT_SELU        8u
#define SYNOP_ACT_CELU        9u
#define SYNOP_ACT_RELU6       10u
#define SYNOP_ACT_HARDSWISH   11u
#define SYNOP_ACT_HARDSIGMOID 12u
#define SYNOP_ACT_HARDTANH    13u
#define SYNOP_ACT_MISH        14u
#define SYNOP_ACT_SOFTPLUS    15u
#define SYNOP_ACT_SOFTSIGN    16u
#define SYNOP_ACT_LOG_SIGMOID 17u

#define SYNOP_INTERP_NEAREST  0u
#define SYNOP_INTERP_BILINEAR 1u

#define SYNOP_PAD_ZERO        0u
#define SYNOP_PAD_REFLECTION  1u
#define SYNOP_PAD_REPLICATION 2u

#define SYNOP_LOSS_REDUCTION_MEAN 0u
#define SYNOP_LOSS_REDUCTION_SUM  1u
#define SYNOP_LOSS_REDUCTION_NONE 2u

#define SYNOP_LINEAR_ATTN_ADDITIVE    0u
#define SYNOP_LINEAR_ATTN_GATED_DELTA 1u

#define SYNOP_KV_CACHE_F32                0u
#define SYNOP_KV_CACHE_INT8_PER_TOKEN     1u
#define SYNOP_KV_CACHE_FP8_E4M3_PER_TOKEN 2u

#define SYNOP_GGUF_SCHEME_Q4_0 0u
#define SYNOP_GGUF_SCHEME_Q8_0 1u
#define SYNOP_GGUF_SCHEME_Q4_K 2u
#define SYNOP_GGUF_SCHEME_Q6_K 3u

#define SYNOP_EVT_ACT_NONE               0u
#define SYNOP_EVT_ACT_RELU               1u
#define SYNOP_EVT_ACT_GELU               2u
#define SYNOP_EVT_ACT_SILU               3u
#define SYNOP_EVT_ACT_SWIGLU_INTERLEAVED 4u

#define SYNOP_SUBCUBIC_RECURSION_AUTO  (-1)
#define SYNOP_SUBCUBIC_RECURSION_CUBIC 0
#define SYNOP_SUBCUBIC_RECURSION_SW1   1
#define SYNOP_SUBCUBIC_RECURSION_SW2   2

#define SYNOP_SUBCUBIC_PRECISION_FP32              0u
#define SYNOP_SUBCUBIC_PRECISION_BF16              1u
#define SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT 2u
#define SYNOP_SUBCUBIC_PRECISION_FP4_E2M1_BF16_OUT 3u

/* Fixed-layout POD structs matching `crates/synop-ffi/src/compute.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopFlashAttnReceipt {
    uint32_t sm_arch;
    uint8_t used_external_port;
    uint8_t _pad0[3];
    char backend_name[48];
    char version[48];
    char arch_family[32];
} SynopFlashAttnReceipt;
SYNOP_STATIC_ASSERT(sizeof(SynopFlashAttnReceipt) == 136, "SynopFlashAttnReceipt size");

typedef struct SynopAelifParams {
    float c_mem;
    float g_leak;
    float e_leak;
    float v_thresh;
    float delta_t;
    float v_peak;
    float v_reset;
    float tau_w;
    float a_subthresh;
    float b_spike_adapt;
    float dt;
    float exp_clamp;
} SynopAelifParams;
SYNOP_STATIC_ASSERT(sizeof(SynopAelifParams) == 48, "SynopAelifParams size");

typedef struct SynopComplex64 {
    double re;
    double im;
} SynopComplex64;
SYNOP_STATIC_ASSERT(sizeof(SynopComplex64) == 16, "SynopComplex64 size");

typedef struct SynopComputeKernelCatalog {
    uint32_t pub_use_symbol_count;
    uint32_t flash_attn_cuda_src_bytes;
    uint32_t audio_vision_3d_cuda_src_bytes;
    uint32_t dense_tensor_bytes;
    uint32_t quantized_q4_0_bytes;
    uint32_t generator_bytes;
    uint32_t generator_state_bytes;
    uint32_t broadcast_plan_bytes;
    uint32_t numeric_status_bytes;
    uint32_t typed_tensor_finite_bytes;
    uint32_t typed_tensor_mask_safe_bytes;
    uint32_t caching_allocator_bytes;
} SynopComputeKernelCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopComputeKernelCatalog) == 48, "SynopComputeKernelCatalog size");

typedef struct SynopSubCubicConfig {
    int32_t recursion_mode;
    uint32_t precision_mode;
    uint64_t cubic_cutoff_min_dim;
    uint64_t sw2_min_dim;
    uint64_t seed;
    uint8_t enable_permutation;
    uint8_t _pad0[7];
} SynopSubCubicConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopSubCubicConfig) == 40, "SynopSubCubicConfig size");

typedef struct SynopSubCubicPlanResult {
    double theoretical_flop_ratio;
    uint32_t recursion_mode;
    uint32_t sub_gemm_count;
    uint32_t k1_kernel_count;
    uint32_t k4_kernel_count;
    uint32_t precision_mode;
    uint8_t preserves_bf16_output;
    uint8_t _pad0[3];
} SynopSubCubicPlanResult;
SYNOP_STATIC_ASSERT(sizeof(SynopSubCubicPlanResult) == 32, "SynopSubCubicPlanResult size");

/* 1. Integer Tensor Ingress / Readback Helpers (`U32` & `I32`) */
SynopStatus synop_compute_tensor_from_u32(
    const uint32_t* data,
    size_t data_len,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_tensor_from_i32(
    const int32_t* data,
    size_t data_len,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_tensor_copy_u32(
    const SynopTensorHandle* handle,
    uint32_t* out_data,
    size_t cap
);
SynopStatus synop_compute_tensor_copy_i32(
    const SynopTensorHandle* handle,
    int32_t* out_data,
    size_t cap
);

/* 2. Philox `SynopGeneratorHandle` */
SynopStatus synop_generator_new(uint64_t seed, SynopGeneratorHandle** out_handle);
void synop_generator_free(SynopGeneratorHandle* handle);
SynopStatus synop_generator_seed(const SynopGeneratorHandle* handle, uint64_t* out_seed);
SynopStatus synop_generator_reseed(SynopGeneratorHandle* handle, uint64_t seed);
SynopStatus synop_generator_fork(
    const SynopGeneratorHandle* handle,
    uint64_t tag,
    SynopGeneratorHandle** out_handle
);
SynopStatus synop_generator_uniform_f32(
    SynopGeneratorHandle* handle,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_generator_randn_f32(
    SynopGeneratorHandle* handle,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_generator_bernoulli_f32(
    SynopGeneratorHandle* handle,
    const SynopTensorHandle* probs,
    SynopTensorHandle** out_handle
);
SynopStatus synop_generator_multinomial_rows(
    SynopGeneratorHandle* handle,
    const float* probs_2d,
    size_t probs_len,
    size_t rows,
    size_t cols,
    size_t num_samples,
    bool replacement,
    uint32_t* out_indices,
    size_t out_cap
);

/* 3. Dtype Promotion & FlashAttention Dispatch */
SynopStatus synop_compute_promote_dtypes(
    const char* dtype_a,
    const char* dtype_b,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);
SynopStatus synop_compute_resolve_flash_attn_version(
    uint32_t sm_major,
    uint32_t sm_minor,
    const char* requested_cstr,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);
SynopStatus synop_compute_dispatch_flash_attn(
    const SynopTensorHandle* q,
    const SynopTensorHandle* k,
    const SynopTensorHandle* v,
    bool is_causal,
    float scale,
    size_t sliding_window,
    float logit_softcap,
    bool has_softcap,
    const char* requested_ver_cstr,
    SynopTensorHandle** out_o,
    SynopTensorHandle** out_lse,
    SynopFlashAttnReceipt* out_receipt
);

/* 4. Core Tensor Ops, Broadcast, Cmp, Activations, Unary Math & MaskSafe Ops */
SynopStatus synop_compute_binary_broadcast(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    uint32_t op,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_cmp_broadcast(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    uint32_t op,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_masked_fill(
    const SynopTensorHandle* x,
    const SynopTensorHandle* mask,
    float value,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_activation(
    const SynopTensorHandle* x,
    uint32_t op,
    float param1,
    float param2,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_unary_math(
    const SynopTensorHandle* x,
    uint32_t op,
    float param1,
    float param2,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_swiglu(
    const SynopTensorHandle* gate,
    const SynopTensorHandle* up,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_geglu(
    const SynopTensorHandle* gate,
    const SynopTensorHandle* up,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_prelu(
    const SynopTensorHandle* x,
    const SynopTensorHandle* weight,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_embedding(
    const SynopTensorHandle* table,
    const SynopTensorHandle* ids,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_add_bias(
    const SynopTensorHandle* x,
    const SynopTensorHandle* bias,
    size_t axis,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_dropout(
    const SynopTensorHandle* x,
    float p,
    uint64_t seed,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_apply_additive_mask(
    const SynopTensorHandle* scores,
    const SynopTensorHandle* mask,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_log_softmax_mask_safe(
    const SynopTensorHandle* logits,
    SynopTensorHandle** out_handle
);

/* 5. Normalization Ops */
SynopStatus synop_compute_rmsnorm(
    const SynopTensorHandle* x,
    const SynopTensorHandle* weight,
    float eps,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_rstd
);
SynopStatus synop_compute_layernorm(
    const SynopTensorHandle* x,
    const SynopTensorHandle* gamma,
    const SynopTensorHandle* beta,
    float eps,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_mean,
    SynopTensorHandle** out_rstd
);
SynopStatus synop_compute_groupnorm(
    const SynopTensorHandle* x,
    const SynopTensorHandle* gamma,
    const SynopTensorHandle* beta,
    size_t num_groups,
    float eps,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_mean,
    SynopTensorHandle** out_rstd
);
SynopStatus synop_compute_batchnorm2d(
    const SynopTensorHandle* x,
    const SynopTensorHandle* gamma,
    const SynopTensorHandle* beta,
    const SynopTensorHandle* running_mean,
    const SynopTensorHandle* running_var,
    bool is_train,
    float momentum,
    float eps,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_saved_mean,
    SynopTensorHandle** out_saved_rstd,
    SynopTensorHandle** out_new_running_mean,
    SynopTensorHandle** out_new_running_var
);

/* 6. Reductions & Shape / Index Ops */
SynopStatus synop_compute_sum_dim(
    const SynopTensorHandle* x,
    size_t dim,
    bool keepdim,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_mean_dim(
    const SynopTensorHandle* x,
    size_t dim,
    bool keepdim,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_var_dim(
    const SynopTensorHandle* x,
    size_t dim,
    bool unbiased,
    bool keepdim,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_logsumexp_dim(
    const SynopTensorHandle* x,
    size_t dim,
    bool keepdim,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_argmax_dim(
    const SynopTensorHandle* x,
    size_t dim,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_cumsum_dim(
    const SynopTensorHandle* x,
    size_t dim,
    bool reverse,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_topk_dim(
    const SynopTensorHandle* x,
    size_t k,
    size_t dim,
    bool largest,
    SynopTensorHandle** out_values,
    SynopTensorHandle** out_indices
);
SynopStatus synop_compute_cat_dim(
    const SynopTensorHandle* const* tensors,
    size_t count,
    size_t dim,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_stack_dim(
    const SynopTensorHandle* const* tensors,
    size_t count,
    size_t dim,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_slice_dim(
    const SynopTensorHandle* x,
    size_t dim,
    size_t start,
    size_t end,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_permute_nd(
    const SynopTensorHandle* x,
    const size_t* perm,
    size_t perm_len,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_index_select(
    const SynopTensorHandle* x,
    size_t dim,
    const SynopTensorHandle* indices,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_where_select(
    const SynopTensorHandle* mask,
    const SynopTensorHandle* x,
    const SynopTensorHandle* y,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_tril_triu(
    const SynopTensorHandle* x,
    int32_t diagonal,
    bool upper,
    SynopTensorHandle** out_handle
);

/* 7. Conv / Pool / Vision Ops */
SynopStatus synop_compute_conv1d(
    const SynopTensorHandle* x,
    const SynopTensorHandle* w,
    const SynopTensorHandle* bias,
    size_t stride,
    size_t padding,
    size_t dilation,
    size_t groups,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_conv2d(
    const SynopTensorHandle* x,
    const SynopTensorHandle* w,
    const SynopTensorHandle* bias,
    size_t stride_h,
    size_t stride_w,
    size_t pad_h,
    size_t pad_w,
    size_t dil_h,
    size_t dil_w,
    size_t groups,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_max_pool2d(
    const SynopTensorHandle* x,
    size_t kernel_h,
    size_t kernel_w,
    size_t stride_h,
    size_t stride_w,
    size_t pad_h,
    size_t pad_w,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_argmax
);
SynopStatus synop_compute_avg_pool2d(
    const SynopTensorHandle* x,
    size_t kernel_h,
    size_t kernel_w,
    size_t stride_h,
    size_t stride_w,
    size_t pad_h,
    size_t pad_w,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_adaptive_avg_pool2d(
    const SynopTensorHandle* x,
    size_t out_h,
    size_t out_w,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_interpolate_2d(
    const SynopTensorHandle* x,
    size_t out_h,
    size_t out_w,
    uint32_t mode,
    bool align_corners,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_pad_2d(
    const SynopTensorHandle* x,
    size_t pad_left,
    size_t pad_right,
    size_t pad_top,
    size_t pad_bottom,
    uint32_t mode,
    SynopTensorHandle** out_handle
);

/* 8. Attention / RoPE / SSM / Quant / MoE / SNN / Spectral */
SynopStatus synop_compute_sdpa(
    const SynopTensorHandle* q,
    const SynopTensorHandle* k,
    const SynopTensorHandle* v,
    bool is_causal,
    SynopTensorHandle** out_o,
    SynopTensorHandle** out_lse
);
SynopStatus synop_compute_rope(
    const SynopTensorHandle* x,
    float theta,
    size_t pos_offset,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_ssm_scan(
    const SynopTensorHandle* x,
    const SynopTensorHandle* a,
    const SynopTensorHandle* b_in,
    const SynopTensorHandle* c_out,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_h
);
SynopStatus synop_compute_quantized_linear_q4_0(
    const SynopTensorHandle* x,
    const float* weights_f32,
    size_t weights_len,
    size_t out_features,
    size_t in_features,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_lif_step(
    const SynopTensorHandle* x,
    const SynopTensorHandle* v_prev,
    float beta,
    float threshold,
    SynopTensorHandle** out_spikes,
    SynopTensorHandle** out_v_next,
    SynopTensorHandle** out_v_pre
);
SynopStatus synop_compute_aelif_params_default(SynopAelifParams* out);
SynopStatus synop_compute_aelif_step(
    const SynopTensorHandle* current,
    const SynopTensorHandle* v_prev,
    const SynopTensorHandle* w_prev,
    const SynopAelifParams* params,
    SynopTensorHandle** out_spikes,
    SynopTensorHandle** out_v_next,
    SynopTensorHandle** out_w_next,
    SynopTensorHandle** out_v_pre
);
SynopStatus synop_compute_moe_topk_permute(
    const SynopTensorHandle* x,
    const SynopTensorHandle* src_tokens,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_moe_unpermute_combine(
    const SynopTensorHandle* expert_out,
    const SynopTensorHandle* src_tokens,
    const SynopTensorHandle* weights,
    size_t num_tokens,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_fft_1d(
    const SynopComplex64* input,
    size_t len,
    bool inverse,
    SynopComplex64* out,
    size_t out_cap
);
SynopStatus synop_compute_ttt_linear_inner_step(
    const SynopTensorHandle* xk,
    const SynopTensorHandle* xv,
    const SynopTensorHandle* xq,
    const SynopTensorHandle* w_fast,
    const SynopTensorHandle* b_fast,
    const float* eta,
    size_t eta_len,
    float eps,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_w_next,
    SynopTensorHandle** out_b_next
);

/* 9. Loss Forward + Backward */
SynopStatus synop_compute_cross_entropy_fwd_bwd(
    const SynopTensorHandle* logits,
    const SynopTensorHandle* targets,
    float* out_loss,
    SynopTensorHandle** out_grad
);
SynopStatus synop_compute_mse_loss_fwd_bwd(
    const SynopTensorHandle* pred,
    const SynopTensorHandle* target,
    float* out_loss,
    SynopTensorHandle** out_grad
);
SynopStatus synop_compute_l1_loss_fwd_bwd(
    const SynopTensorHandle* pred,
    const SynopTensorHandle* target,
    float* out_loss,
    SynopTensorHandle** out_grad
);
SynopStatus synop_compute_huber_loss_fwd_bwd(
    const SynopTensorHandle* pred,
    const SynopTensorHandle* target,
    float delta,
    float* out_loss,
    SynopTensorHandle** out_grad
);
SynopStatus synop_compute_bce_with_logits_fwd_bwd(
    const SynopTensorHandle* logits,
    const SynopTensorHandle* targets,
    float* out_loss,
    SynopTensorHandle** out_grad
);
SynopStatus synop_compute_kl_div_fwd_bwd(
    const SynopTensorHandle* log_probs,
    const SynopTensorHandle* target_probs,
    float* out_loss,
    SynopTensorHandle** out_grad
);
SynopStatus synop_compute_smooth_l1_loss_fwd_bwd(
    const SynopTensorHandle* pred,
    const SynopTensorHandle* target,
    float beta,
    uint32_t reduction,
    float* out_loss,
    SynopTensorHandle** out_grad
);
SynopStatus synop_compute_nll_loss_fwd_bwd(
    const SynopTensorHandle* log_probs,
    const SynopTensorHandle* targets,
    int64_t ignore_index,
    uint32_t reduction,
    float* out_loss,
    SynopTensorHandle** out_grad
);

/* 10. Standalone Backward & Fused Optimizers */
SynopStatus synop_compute_unary_math_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* x,
    uint32_t op,
    float param1,
    float param2,
    SynopTensorHandle** out_dx
);
SynopStatus synop_compute_layernorm_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* x,
    const SynopTensorHandle* gamma,
    const SynopTensorHandle* mean,
    const SynopTensorHandle* rstd,
    SynopTensorHandle** out_dx,
    SynopTensorHandle** out_dgamma,
    SynopTensorHandle** out_dbeta
);
SynopStatus synop_compute_sdpa_bwd(
    const SynopTensorHandle* do_t,
    const SynopTensorHandle* q,
    const SynopTensorHandle* k,
    const SynopTensorHandle* v,
    const SynopTensorHandle* o,
    const SynopTensorHandle* lse,
    bool is_causal,
    SynopTensorHandle** out_dq,
    SynopTensorHandle** out_dk,
    SynopTensorHandle** out_dv
);
SynopStatus synop_compute_adamw_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* m,
    SynopTensorHandle* v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    uint32_t step
);
SynopStatus synop_compute_adam_fused_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* m,
    SynopTensorHandle* v,
    SynopTensorHandle* v_max,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    bool decoupled_wd,
    uint32_t step
);
SynopStatus synop_compute_sgd_fused_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* vel,
    float lr,
    float momentum,
    float dampening,
    float weight_decay,
    bool nesterov,
    uint32_t step
);
SynopStatus synop_compute_l2_norm_sq_f32(
    const SynopTensorHandle* x,
    double* out_norm_sq
);
SynopStatus synop_compute_scale_inplace_f32(
    SynopTensorHandle* dst,
    float scale
);

/* 10b. Additional Fused Optimizers (RMSProp, Adagrad, Adadelta, NAdam, RAdam, Lion, Adafactor) */
SynopStatus synop_compute_rmsprop_fused_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* v,
    SynopTensorHandle* buf,
    SynopTensorHandle* g_avg,
    float lr,
    float alpha,
    float eps,
    float weight_decay,
    float momentum,
    bool centered
);
SynopStatus synop_compute_adagrad_fused_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* sum_sq,
    float lr,
    float lr_decay,
    float weight_decay,
    float eps,
    uint32_t step
);
SynopStatus synop_compute_adadelta_fused_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* sq_avg,
    SynopTensorHandle* acc_delta,
    float lr,
    float rho,
    float eps,
    float weight_decay
);
SynopStatus synop_compute_nadam_fused_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* m,
    SynopTensorHandle* v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float mu_t,
    float mu_next,
    float prod_mu_t,
    float prod_mu_next,
    uint32_t step
);
SynopStatus synop_compute_radam_fused_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* m,
    SynopTensorHandle* v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    uint32_t step
);
SynopStatus synop_compute_lion_fused_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* m,
    float lr,
    float beta1,
    float beta2,
    float weight_decay
);
SynopStatus synop_compute_adafactor_step(
    SynopTensorHandle* param,
    const SynopTensorHandle* grad,
    SynopTensorHandle* v_row,
    SynopTensorHandle* v_col,
    float lr,
    float beta2_t,
    float eps1,
    float clip_threshold,
    float weight_decay
);

/* 10c. Additional Math / Shape / Reduction / Cast / FFT / Conv / Losses */
SynopStatus synop_compute_gather_dim(
    const SynopTensorHandle* x,
    size_t dim,
    const SynopTensorHandle* indices,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_scatter_add_dim(
    const int64_t* out_dims,
    size_t out_rank,
    size_t dim,
    const SynopTensorHandle* indices,
    const SynopTensorHandle* src,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_max_min_dim(
    const SynopTensorHandle* x,
    size_t dim,
    bool is_max,
    bool keepdim,
    SynopTensorHandle** out_values,
    SynopTensorHandle** out_indices
);
SynopStatus synop_compute_transpose_12(
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_fft_2d(
    const SynopComplex64* input,
    size_t input_len,
    size_t rows,
    size_t cols,
    bool inverse,
    SynopComplex64* out,
    size_t out_cap
);
SynopStatus synop_compute_cast_f32_to_bf16(
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_cast_bf16_to_f32(
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_log_softmax(
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_conv3d(
    const SynopTensorHandle* x,
    const SynopTensorHandle* w,
    const SynopTensorHandle* bias,
    size_t stride_d,
    size_t stride_h,
    size_t stride_w,
    size_t pad_d,
    size_t pad_h,
    size_t pad_w,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_conv_transpose2d(
    const SynopTensorHandle* x,
    const SynopTensorHandle* w,
    const SynopTensorHandle* bias,
    size_t stride_h,
    size_t stride_w,
    size_t pad_h,
    size_t pad_w,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_ctc_loss_fwd_bwd(
    const SynopTensorHandle* logits,
    const uint32_t* targets_flat,
    size_t targets_flat_len,
    const size_t* target_lengths,
    size_t batch_size,
    uint32_t blank,
    float* out_loss,
    SynopTensorHandle** out_grad
);
SynopStatus synop_compute_cosine_embedding_loss_fwd_bwd(
    const SynopTensorHandle* x1,
    const SynopTensorHandle* x2,
    const SynopTensorHandle* y_sign,
    float margin,
    float eps,
    float* out_loss,
    SynopTensorHandle** out_dx1,
    SynopTensorHandle** out_dx2
);
SynopStatus synop_compute_margin_ranking_loss_fwd_bwd(
    const SynopTensorHandle* x1,
    const SynopTensorHandle* x2,
    const SynopTensorHandle* y_sign,
    float margin,
    float* out_loss,
    SynopTensorHandle** out_dx1,
    SynopTensorHandle** out_dx2
);
SynopStatus synop_compute_triplet_margin_loss_fwd_bwd(
    const SynopTensorHandle* anchor,
    const SynopTensorHandle* positive,
    const SynopTensorHandle* negative,
    float margin,
    float eps,
    float* out_loss,
    SynopTensorHandle** out_d_anchor,
    SynopTensorHandle** out_d_positive,
    SynopTensorHandle** out_d_negative
);

/* 10d. Additional Attention / Sequence / RNG Kernels */
SynopStatus synop_compute_linear_attention_recurrence(
    const SynopTensorHandle* q,
    const SynopTensorHandle* k,
    const SynopTensorHandle* k_erase,
    const SynopTensorHandle* v,
    const SynopTensorHandle* alpha,
    const SynopTensorHandle* beta,
    const SynopTensorHandle* init_state,
    uint32_t mode,
    SynopTensorHandle** out_y,
    SynopTensorHandle** out_final_state
);
SynopStatus synop_compute_flash_attn_varlen(
    const SynopTensorHandle* q,
    const SynopTensorHandle* k,
    const SynopTensorHandle* v,
    const SynopTensorHandle* cu_seqlens_q,
    const SynopTensorHandle* cu_seqlens_k,
    float scale,
    bool is_causal,
    size_t sliding_window,
    float logit_softcap,
    bool has_softcap,
    SynopTensorHandle** out_o,
    SynopTensorHandle** out_lse
);
SynopStatus synop_compute_paged_attention_splitk(
    const SynopTensorHandle* q,
    const SynopTensorHandle* k_cache,
    const SynopTensorHandle* v_cache,
    const SynopTensorHandle* k_scales,
    const SynopTensorHandle* v_scales,
    const SynopTensorHandle* block_tables,
    const SynopTensorHandle* context_lens,
    float scale,
    size_t num_splits,
    uint32_t kv_mode,
    size_t sliding_window,
    float logit_softcap,
    bool has_softcap,
    SynopTensorHandle** out_o,
    SynopTensorHandle** out_lse
);
SynopStatus synop_compute_parallel_associative_scan(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_rand_tensor(
    SynopGeneratorHandle* gen,
    uint64_t default_seed,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_randn_tensor(
    SynopGeneratorHandle* gen,
    uint64_t default_seed,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_bernoulli_tensor(
    SynopGeneratorHandle* gen,
    uint64_t default_seed,
    const SynopTensorHandle* probs,
    SynopTensorHandle** out_handle
);
SynopStatus synop_compute_multinomial_rows(
    SynopGeneratorHandle* gen,
    uint64_t default_seed,
    const float* probs_2d,
    size_t probs_len,
    size_t rows,
    size_t cols,
    size_t num_samples,
    bool replacement,
    uint32_t* out_indices,
    size_t out_cap
);
SynopStatus synop_compute_sample_gumbel_max_logits(
    const float* logits,
    size_t logits_len,
    float temperature,
    bool has_forbidden,
    uint32_t forbidden_token,
    uint64_t seed,
    uint32_t* out_token,
    float* out_prob
);

/* 10e. Core Backward Kernels */
SynopStatus synop_compute_activation_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* x,
    uint32_t op,
    float param1,
    float param2,
    SynopTensorHandle** out_dx
);
SynopStatus synop_compute_binary_broadcast_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    uint32_t op,
    SynopTensorHandle** out_da,
    SynopTensorHandle** out_db
);
SynopStatus synop_compute_conv1d_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* x,
    const SynopTensorHandle* w,
    bool has_bias,
    size_t stride,
    size_t padding,
    size_t dilation,
    size_t groups,
    SynopTensorHandle** out_dx,
    SynopTensorHandle** out_dw,
    SynopTensorHandle** out_db
);
SynopStatus synop_compute_conv2d_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* x,
    const SynopTensorHandle* w,
    bool has_bias,
    size_t stride_h,
    size_t stride_w,
    size_t pad_h,
    size_t pad_w,
    size_t dil_h,
    size_t dil_w,
    size_t groups,
    SynopTensorHandle** out_dx,
    SynopTensorHandle** out_dw,
    SynopTensorHandle** out_db
);
SynopStatus synop_compute_embedding_bwd(
    const SynopTensorHandle* dout,
    const SynopTensorHandle* ids,
    size_t vocab,
    SynopTensorHandle** out_dtable
);
SynopStatus synop_compute_rmsnorm_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* x,
    const SynopTensorHandle* weight,
    const SynopTensorHandle* rstd,
    SynopTensorHandle** out_dx,
    SynopTensorHandle** out_dweight
);
SynopStatus synop_compute_groupnorm_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* x,
    const SynopTensorHandle* gamma,
    const SynopTensorHandle* mean,
    const SynopTensorHandle* rstd,
    size_t num_groups,
    SynopTensorHandle** out_dx,
    SynopTensorHandle** out_dgamma,
    SynopTensorHandle** out_dbeta
);
SynopStatus synop_compute_softmax_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* y,
    SynopTensorHandle** out_dx
);
SynopStatus synop_compute_log_softmax_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* y,
    SynopTensorHandle** out_dx
);
SynopStatus synop_compute_rope_bwd(
    const SynopTensorHandle* dy,
    float theta,
    size_t pos_offset,
    SynopTensorHandle** out_dx
);
SynopStatus synop_compute_swiglu_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* gate,
    const SynopTensorHandle* up,
    SynopTensorHandle** out_dgate,
    SynopTensorHandle** out_dup
);
SynopStatus synop_compute_geglu_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* gate,
    const SynopTensorHandle* up,
    SynopTensorHandle** out_dgate,
    SynopTensorHandle** out_dup
);
SynopStatus synop_compute_ssm_scan_bwd(
    const SynopTensorHandle* dy,
    const SynopTensorHandle* x,
    const SynopTensorHandle* a,
    const SynopTensorHandle* b_in,
    const SynopTensorHandle* c_out,
    const SynopTensorHandle* h_states,
    SynopTensorHandle** out_dx,
    SynopTensorHandle** out_da,
    SynopTensorHandle** out_db,
    SynopTensorHandle** out_dc
);

/* 10f. FP8 Quantization/Linear, Fused Decode Micro-Ops & GGUF / Group-INT4 */
SynopStatus synop_compute_quantize_fp8_e4m3(
    const SynopTensorHandle* w,
    bool per_channel,
    SynopTensorHandle** out_w_fp8,
    SynopTensorHandle** out_scale
);
SynopStatus synop_compute_fp8_scaled_linear(
    const SynopTensorHandle* x,
    const SynopTensorHandle* w_fp8,
    const SynopTensorHandle* w_scale,
    bool is_e5m2,
    const SynopTensorHandle* bias,
    SynopTensorHandle** out
);
SynopStatus synop_compute_fused_residual_rmsnorm(
    const SynopTensorHandle* residual,
    const SynopTensorHandle* delta,
    const SynopTensorHandle* weight,
    float eps,
    SynopTensorHandle** out_residual,
    SynopTensorHandle** out_normed
);
SynopStatus synop_compute_fused_silu_mul(
    const SynopTensorHandle* gate,
    const SynopTensorHandle* up,
    SynopTensorHandle** out
);
SynopStatus synop_compute_gguf_pack_q4_k(
    const SynopTensorHandle* w,
    SynopTensorHandle** out_raw
);
SynopStatus synop_compute_gguf_pack_q8_0(
    const SynopTensorHandle* w,
    SynopTensorHandle** out_raw
);
SynopStatus synop_compute_gguf_linear(
    const SynopTensorHandle* x,
    const SynopTensorHandle* raw_blocks,
    size_t out_features,
    size_t in_features,
    uint32_t scheme_tag,
    const SynopTensorHandle* bias,
    SynopTensorHandle** out
);
SynopStatus synop_compute_group_int4_pack(
    const SynopTensorHandle* w,
    size_t group_size,
    bool symmetric,
    SynopTensorHandle** out_qweight,
    SynopTensorHandle** out_scales,
    SynopTensorHandle** out_qzeros
);
SynopStatus synop_compute_group_int4_linear(
    const SynopTensorHandle* x,
    const SynopTensorHandle* qweight,
    const SynopTensorHandle* scales,
    const SynopTensorHandle* qzeros,
    size_t group_size,
    const SynopTensorHandle* bias,
    SynopTensorHandle** out
);
SynopStatus synop_compute_gguf_dequantize(
    const SynopTensorHandle* raw_blocks,
    size_t out_features,
    size_t in_features,
    uint32_t scheme_tag,
    SynopTensorHandle** out_f32
);

/* 10g. Householder Gated DeltaProduct (GDP), AdaLN-RMSNorm & Adaptive-Delta */
SynopStatus synop_compute_gated_deltaproduct_recurrence(
    const SynopTensorHandle* q,
    const SynopTensorHandle* k,
    const SynopTensorHandle* v,
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    const SynopTensorHandle* a_log,
    const SynopTensorHandle* dt_bias,
    uint8_t allow_neg_eigval,
    SynopTensorHandle* state_inout,
    SynopTensorHandle** out_tensor
);
SynopStatus synop_compute_adaln_rmsnorm(
    const SynopTensorHandle* x,
    const SynopTensorHandle* weight,
    const SynopTensorHandle* scale,
    const SynopTensorHandle* shift,
    float eps,
    SynopTensorHandle** out_tensor
);
SynopStatus synop_compute_adaptive_delta_state_update(
    const SynopTensorHandle* state,
    const SynopTensorHandle* proposal,
    const SynopTensorHandle* gate_logits,
    const SynopTensorHandle* base_alpha_raw,
    SynopTensorHandle** out_tensor
);

/* 10h. Multimodal Frontier Ops: Radial Attention, SVG2, SageAttention,
 *      TDT Transducer Loss/Decode & FAST DCT Action Codec */
SynopStatus synop_radial_spatiotemporal_attn(
    const SynopTensorHandle* q,
    const SynopTensorHandle* k,
    const SynopTensorHandle* v,
    size_t frames,
    size_t spatial_tokens,
    size_t base_band_width,
    uint8_t causal_temporal,
    SynopTensorHandle** out_tensor,
    float* out_density_or_null
);
SynopStatus synop_svg2_semantic_block_sparse_attn(
    const SynopTensorHandle* q,
    const SynopTensorHandle* k,
    const SynopTensorHandle* v,
    size_t num_clusters,
    size_t top_k_clusters,
    size_t kmeans_iters,
    uint8_t causal,
    SynopTensorHandle** out_tensor,
    float* out_density_or_null
);
SynopStatus synop_sage_smooth_quant_attn(
    const SynopTensorHandle* q,
    const SynopTensorHandle* k,
    const SynopTensorHandle* v,
    size_t block_size,
    uint8_t causal,
    SynopTensorHandle** out_tensor
);
SynopStatus synop_tdt_transducer_forward_loss(
    const SynopTensorHandle* token_logits,
    const SynopTensorHandle* duration_logits,
    const uint32_t* targets_flat,
    size_t targets_flat_len,
    const size_t* target_lengths,
    const size_t* input_lengths,
    size_t batch_size,
    const size_t* durations,
    size_t num_durations,
    uint32_t blank_id,
    float* out_loss
);
SynopStatus synop_tdt_greedy_decode(
    const SynopTensorHandle* token_logits,
    const SynopTensorHandle* duration_logits,
    const size_t* durations,
    size_t num_durations,
    uint32_t blank_id,
    size_t max_symbols_per_step,
    uint32_t* out_tokens,
    size_t* out_timestamps_or_null,
    size_t out_cap,
    size_t* out_len,
    size_t* out_frames_skipped_or_null
);
SynopStatus synop_fast_dct_action_encode(
    const SynopTensorHandle* actions,
    float scale,
    SynopTensorHandle** out_tokens_i32,
    SynopTensorHandle** out_coeffs_f32_or_null
);
SynopStatus synop_fast_dct_action_decode(
    const SynopTensorHandle* tokens,
    float scale,
    SynopTensorHandle** out_actions
);

/* 10i. CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290) */
SynopStatus synop_cute_swizzle_offset(
    uint32_t b_bits,
    uint32_t m_base,
    uint32_t s_shift,
    size_t offset,
    size_t* out_swizzled
);
SynopStatus synop_evt_matmul(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    uint8_t transpose_b,
    const SynopTensorHandle* bias_or_null,
    const SynopTensorHandle* residual_or_null,
    float alpha,
    float beta,
    uint32_t activation_kind,
    uint8_t round_bf16,
    SynopTensorHandle** out_tensor
);
SynopStatus synop_subcubic_select_plan(
    size_t m,
    size_t n,
    size_t k,
    const SynopSubCubicConfig* cfg_or_null,
    SynopSubCubicPlanResult* out_plan
);
SynopStatus synop_subcubic_matmul(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    const SynopSubCubicConfig* cfg_or_null,
    SynopTensorHandle** out_tensor
);
SynopStatus synop_subcubic_matmul_swiglu_fused(
    const SynopTensorHandle* x,
    const SynopTensorHandle* w_up,
    const SynopTensorHandle* w_gate,
    const SynopSubCubicConfig* cfg_or_null,
    SynopTensorHandle** out_tensor
);

/* 11. Kernel Catalog & 331/331 Parity Witness */
SynopStatus synop_compute_kernel_catalog(SynopComputeKernelCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_COMPUTE_H_ */
