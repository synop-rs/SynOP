/* Pure ISO C99 ABI subheader for SynOP Layer 3a Autograd
 * (`synop-autograd`, 55/55 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_AUTOGRAD_H_
#define SYNOP_C_AUTOGRAD_H_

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
typedef struct SynopTapeHandle SynopTapeHandle;
typedef struct SynopTrackedTensorHandle SynopTrackedTensorHandle;
typedef struct SynopGradStoreHandle SynopGradStoreHandle;
typedef struct SynopParamGroupHandle SynopParamGroupHandle;
typedef struct SynopOptimizerStateDictHandle SynopOptimizerStateDictHandle;
typedef struct SynopOptimizerHandle SynopOptimizerHandle;
typedef struct SynopMuonHandle SynopMuonHandle;
typedef struct SynopLbfgsHandle SynopLbfgsHandle;
typedef struct SynopGradScalerHandle SynopGradScalerHandle;
typedef struct SynopGradAccumulatorHandle SynopGradAccumulatorHandle;
typedef struct SynopReduceLrOnPlateauHandle SynopReduceLrOnPlateauHandle;
typedef struct SynopDualTensorHandle SynopDualTensorHandle;
typedef struct SynopForwardDualGuardHandle SynopForwardDualGuardHandle;
typedef struct SynopImplicitIftSolverHandle SynopImplicitIftSolverHandle;
typedef struct SynopNeuralOdeAdjointHandle SynopNeuralOdeAdjointHandle;

/* Loss reduction tags (`nll_loss`, `smooth_l1_loss`). */
#define SYNOP_REDUCTION_MEAN 0u
#define SYNOP_REDUCTION_SUM  1u
#define SYNOP_REDUCTION_NONE 2u

/* C99 callback function pointer types for higher-order AD, L-BFGS, IFT, and Neural ODE. */
typedef SynopStatus (*SynopDualFn)(
    const SynopDualTensorHandle* dual_in,
    void* user_data,
    SynopDualTensorHandle** out_dual
);
typedef SynopStatus (*SynopLbfgsEvalFn)(
    const double* x,
    size_t len,
    void* user_data,
    double* out_loss,
    double* out_grad
);
typedef SynopStatus (*SynopTensorUnaryFn)(
    const SynopTensorHandle* z,
    void* user_data,
    SynopTensorHandle** out_tensor
);
typedef SynopStatus (*SynopOdeDynamicsFn)(
    const SynopTensorHandle* z,
    float t,
    void* user_data,
    SynopTensorHandle** out_dz
);
typedef SynopStatus (*SynopOdeVjpFn)(
    const SynopTensorHandle* z,
    const SynopTensorHandle* az,
    float t,
    void* user_data,
    SynopTensorHandle** out_vjp
);

/* Fixed-layout POD structs matching `crates/synop-ffi/src/autograd.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopTapeLossNode {
    double loss;
    uint32_t node_id;
    uint32_t _pad0;
} SynopTapeLossNode;
SYNOP_STATIC_ASSERT(sizeof(SynopTapeLossNode) == 16, "SynopTapeLossNode size");

typedef struct SynopAdamWConfig {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    uint8_t amsgrad;
    uint8_t _pad0[3];
} SynopAdamWConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopAdamWConfig) == 24, "SynopAdamWConfig size");

typedef struct SynopAdamConfig {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    uint8_t amsgrad;
    uint8_t _pad0[3];
} SynopAdamConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopAdamConfig) == 24, "SynopAdamConfig size");

typedef struct SynopSgdConfig {
    float lr;
    float momentum;
    float weight_decay;
    uint8_t nesterov;
    uint8_t _pad0[3];
} SynopSgdConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopSgdConfig) == 16, "SynopSgdConfig size");

typedef struct SynopRmspropConfig {
    float lr;
    float alpha;
    float eps;
    float weight_decay;
    float momentum;
    uint8_t centered;
    uint8_t _pad0[3];
} SynopRmspropConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRmspropConfig) == 24, "SynopRmspropConfig size");

typedef struct SynopAdagradConfig {
    float lr;
    float lr_decay;
    float weight_decay;
    float eps;
} SynopAdagradConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopAdagradConfig) == 16, "SynopAdagradConfig size");

typedef struct SynopAdadeltaConfig {
    float lr;
    float rho;
    float eps;
    float weight_decay;
} SynopAdadeltaConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopAdadeltaConfig) == 16, "SynopAdadeltaConfig size");

typedef struct SynopNAdamConfig {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float momentum_decay;
} SynopNAdamConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopNAdamConfig) == 24, "SynopNAdamConfig size");

typedef struct SynopRAdamConfig {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
} SynopRAdamConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopRAdamConfig) == 20, "SynopRAdamConfig size");

typedef struct SynopLionConfig {
    float lr;
    float beta1;
    float beta2;
    float weight_decay;
} SynopLionConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopLionConfig) == 16, "SynopLionConfig size");

typedef struct SynopAdafactorConfig {
    float lr;
    float decay_rate;
    float eps1;
    float clip_threshold;
    float weight_decay;
} SynopAdafactorConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopAdafactorConfig) == 20, "SynopAdafactorConfig size");

typedef struct SynopMuonConfig {
    float lr;
    float momentum;
    float weight_decay;
    float eps;
    uint32_t ns_steps;
    uint8_t nesterov;
    uint8_t match_rms_scale;
    uint8_t _pad0[2];
} SynopMuonConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopMuonConfig) == 24, "SynopMuonConfig size");

typedef struct SynopLbfgsConfig {
    double lr;
    double c1_armijo;
    double tol_grad;
    uint32_t history_size;
    uint32_t max_line_search;
} SynopLbfgsConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopLbfgsConfig) == 32, "SynopLbfgsConfig size");

typedef struct SynopLbfgsStepResult {
    double loss;
    double grad_norm;
} SynopLbfgsStepResult;
SYNOP_STATIC_ASSERT(sizeof(SynopLbfgsStepResult) == 16, "SynopLbfgsStepResult size");

typedef struct SynopFixedPointInfo {
    double residual;
    uint32_t iterations;
    uint32_t _pad0;
} SynopFixedPointInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopFixedPointInfo) == 16, "SynopFixedPointInfo size");

typedef struct SynopImplicitVjpInfo {
    double residual;
    uint32_t gmres_iters;
    uint32_t _pad0;
} SynopImplicitVjpInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopImplicitVjpInfo) == 16, "SynopImplicitVjpInfo size");

typedef struct SynopAutogradRuntimeCatalog {
    uint32_t exported_symbol_count;
    uint32_t optimizer_count;
    uint32_t scheduler_count;
    uint32_t max_forward_dual_nesting;
    uint32_t forward_dual_guard_bytes;
    uint32_t diff_level_id_bytes;
} SynopAutogradRuntimeCatalog;
SYNOP_STATIC_ASSERT(
    sizeof(SynopAutogradRuntimeCatalog) == 24,
    "SynopAutogradRuntimeCatalog size"
);

/* 1. Reverse-Mode Autograd Tape, TrackedTensor & GradStore */
void synop_autograd_tracked_free(SynopTrackedTensorHandle* handle);
SynopStatus synop_autograd_tracked_id(
    const SynopTrackedTensorHandle* handle,
    uint32_t* out_id
);
SynopStatus synop_autograd_tracked_requires_grad(
    const SynopTrackedTensorHandle* handle,
    bool* out_req
);
SynopStatus synop_autograd_tracked_tensor(
    const SynopTrackedTensorHandle* handle,
    SynopTensorHandle** out_tensor
);

void synop_autograd_grad_store_free(SynopGradStoreHandle* handle);
SynopStatus synop_autograd_grad_store_get(
    const SynopGradStoreHandle* store,
    const SynopTrackedTensorHandle* tracked,
    SynopTensorHandle** out_grad,
    bool* out_found
);
SynopStatus synop_autograd_grad_store_get_by_id(
    const SynopGradStoreHandle* store,
    uint32_t node_id,
    SynopTensorHandle** out_grad,
    bool* out_found
);

SynopStatus synop_autograd_tape_new(SynopTapeHandle** out_handle);
void synop_autograd_tape_free(SynopTapeHandle* handle);
SynopStatus synop_autograd_tape_leaf(
    SynopTapeHandle* tape,
    const SynopTensorHandle* tensor,
    bool requires_grad,
    SynopTrackedTensorHandle** out_tracked
);

SynopStatus synop_autograd_tape_add(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* a,
    const SynopTrackedTensorHandle* b,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_sub(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* a,
    const SynopTrackedTensorHandle* b,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_mul(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* a,
    const SynopTrackedTensorHandle* b,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_div(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* a,
    const SynopTrackedTensorHandle* b,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_scale(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    float factor,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_matmul(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* a,
    const SynopTrackedTensorHandle* b,
    bool transpose_b,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_add_bias(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const SynopTrackedTensorHandle* bias,
    size_t axis,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_reshape(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const int64_t* dims,
    size_t rank,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_permute(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const size_t* perm,
    size_t rank,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_cat(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* const* tensors,
    size_t count,
    size_t dim,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_stack(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* const* tensors,
    size_t count,
    size_t dim,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_sum_dim(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    size_t dim,
    bool keepdim,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_mean_dim(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    size_t dim,
    bool keepdim,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_rmsnorm(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const SynopTrackedTensorHandle* w,
    float eps,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_layernorm(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const SynopTrackedTensorHandle* gamma,
    const SynopTrackedTensorHandle* beta,
    float eps,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_groupnorm(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const SynopTrackedTensorHandle* gamma,
    const SynopTrackedTensorHandle* beta,
    size_t num_groups,
    float eps,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_softmax(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_log_softmax(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_swiglu(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* gate,
    const SynopTrackedTensorHandle* up,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_sdpa(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* q,
    const SynopTrackedTensorHandle* k,
    const SynopTrackedTensorHandle* v,
    bool is_causal,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_conv1d(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const SynopTrackedTensorHandle* w,
    const SynopTrackedTensorHandle* bias,
    size_t stride,
    size_t padding,
    size_t dilation,
    size_t groups,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_conv2d(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const SynopTrackedTensorHandle* w,
    const SynopTrackedTensorHandle* bias,
    size_t stride_h,
    size_t stride_w,
    size_t pad_h,
    size_t pad_w,
    size_t dil_h,
    size_t dil_w,
    size_t groups,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_max_pool2d(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    size_t kernel_h,
    size_t kernel_w,
    size_t stride_h,
    size_t stride_w,
    size_t pad_h,
    size_t pad_w,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_avg_pool2d(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    size_t kernel_h,
    size_t kernel_w,
    size_t stride_h,
    size_t stride_w,
    size_t pad_h,
    size_t pad_w,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_adaptive_avg_pool2d(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    size_t out_h,
    size_t out_w,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_lif_step(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const SynopTrackedTensorHandle* v_prev,
    float beta,
    float threshold,
    float surrogate_alpha,
    SynopTrackedTensorHandle** out_spikes,
    SynopTrackedTensorHandle** out_v_next
);
SynopStatus synop_autograd_tape_ssm_scan(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    const SynopTrackedTensorHandle* a,
    const SynopTrackedTensorHandle* b_in,
    const SynopTrackedTensorHandle* c_out,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_dropout(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    float p,
    uint64_t seed,
    SynopTrackedTensorHandle** out_tracked
);

SynopStatus synop_autograd_tape_relu(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_gelu(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_silu(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_sigmoid(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_tanh(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_exp(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_log(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_sqrt(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_abs(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_neg(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_sin(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_cos(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_pow_scalar(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    float p,
    SynopTrackedTensorHandle** out_tracked
);
SynopStatus synop_autograd_tape_clamp(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* x,
    float lo,
    float hi,
    SynopTrackedTensorHandle** out_tracked
);

SynopStatus synop_autograd_tape_cross_entropy_loss(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* logits,
    const SynopTensorHandle* targets,
    SynopTapeLossNode* out
);
SynopStatus synop_autograd_tape_nll_loss(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* log_probs,
    const SynopTensorHandle* targets,
    bool has_ignore_index,
    uint32_t ignore_index,
    uint32_t reduction,
    SynopTapeLossNode* out
);
SynopStatus synop_autograd_tape_mse_loss(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* pred,
    const SynopTensorHandle* target,
    SynopTapeLossNode* out
);
SynopStatus synop_autograd_tape_l1_loss(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* pred,
    const SynopTensorHandle* target,
    SynopTapeLossNode* out
);
SynopStatus synop_autograd_tape_huber_loss(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* pred,
    const SynopTensorHandle* target,
    float delta,
    SynopTapeLossNode* out
);
SynopStatus synop_autograd_tape_smooth_l1_loss(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* pred,
    const SynopTensorHandle* target,
    float beta,
    uint32_t reduction,
    SynopTapeLossNode* out
);
SynopStatus synop_autograd_tape_bce_with_logits_loss(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* logits,
    const SynopTensorHandle* targets,
    SynopTapeLossNode* out
);
SynopStatus synop_autograd_tape_kl_div_loss(
    SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* log_probs,
    const SynopTensorHandle* target_probs,
    SynopTapeLossNode* out
);

SynopStatus synop_autograd_tape_backward(
    const SynopTapeHandle* tape,
    const SynopTrackedTensorHandle* root,
    const SynopTensorHandle* grad_out,
    SynopGradStoreHandle** out_grads
);
SynopStatus synop_autograd_tape_backward_from_loss(
    const SynopTapeHandle* tape,
    uint32_t loss_id,
    SynopGradStoreHandle** out_grads
);

/* 2. ParamGroup & OptimizerStateDict */
SynopStatus synop_autograd_param_group_new(
    const size_t* param_indices,
    size_t count,
    float lr,
    float weight_decay,
    SynopParamGroupHandle** out_handle
);
void synop_autograd_param_group_free(SynopParamGroupHandle* handle);
SynopStatus synop_autograd_param_group_lr(
    const SynopParamGroupHandle* handle,
    float* out_lr
);
SynopStatus synop_autograd_param_group_weight_decay(
    const SynopParamGroupHandle* handle,
    float* out_wd
);
SynopStatus synop_autograd_param_group_indices(
    const SynopParamGroupHandle* handle,
    size_t* out_indices,
    size_t cap,
    size_t* out_len
);

SynopStatus synop_autograd_state_dict_new(
    const char* optimizer_type_cstr,
    uint32_t step_count,
    SynopOptimizerStateDictHandle** out_handle
);
void synop_autograd_state_dict_free(SynopOptimizerStateDictHandle* handle);
SynopStatus synop_autograd_state_dict_optimizer_type(
    const SynopOptimizerStateDictHandle* handle,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_autograd_state_dict_step_count(
    const SynopOptimizerStateDictHandle* handle,
    uint32_t* out_step_count
);
SynopStatus synop_autograd_state_dict_tensor_count(
    const SynopOptimizerStateDictHandle* handle,
    size_t* out_count
);
SynopStatus synop_autograd_state_dict_tensor_key_at(
    const SynopOptimizerStateDictHandle* handle,
    size_t index,
    char* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_autograd_state_dict_insert_tensor(
    SynopOptimizerStateDictHandle* handle,
    const char* key_cstr,
    const int64_t* dims,
    size_t rank,
    const float* values,
    size_t values_len
);
SynopStatus synop_autograd_state_dict_get_tensor(
    const SynopOptimizerStateDictHandle* handle,
    const char* key_cstr,
    int64_t* out_dims,
    size_t dims_cap,
    size_t* out_rank,
    float* out_values,
    size_t values_cap,
    size_t* out_values_len
);

/* 3. Complete 12-Optimizer Suite */
SynopStatus synop_autograd_adamw_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopAdamWConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_adamw_with_param_groups(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopParamGroupHandle* const* groups,
    size_t group_count,
    const SynopAdamWConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_adam_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopAdamConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_sgd_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopSgdConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_rmsprop_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopRmspropConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_adagrad_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopAdagradConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_adadelta_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopAdadeltaConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_nadam_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopNAdamConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_radam_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopRAdamConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_lion_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopLionConfig* cfg,
    SynopOptimizerHandle** out_handle
);
SynopStatus synop_autograd_adafactor_new(
    const SynopTensorHandle* const* params,
    size_t param_count,
    const SynopAdafactorConfig* cfg,
    SynopOptimizerHandle** out_handle
);

void synop_autograd_optimizer_free(SynopOptimizerHandle* handle);
SynopStatus synop_autograd_optimizer_lr(const SynopOptimizerHandle* handle, float* out_lr);
SynopStatus synop_autograd_optimizer_set_lr(SynopOptimizerHandle* handle, float lr);
SynopStatus synop_autograd_optimizer_set_group_lr(
    SynopOptimizerHandle* handle,
    size_t group_idx,
    float lr
);
SynopStatus synop_autograd_optimizer_step_count(
    const SynopOptimizerHandle* handle,
    uint32_t* out_step_count
);
SynopStatus synop_autograd_optimizer_state_numel(
    const SynopOptimizerHandle* handle,
    size_t* out_numel
);
SynopStatus synop_autograd_optimizer_step(
    SynopOptimizerHandle* handle,
    SynopTensorHandle* const* params,
    const SynopTensorHandle* const* grads,
    size_t count
);
SynopStatus synop_autograd_optimizer_step_verified(
    SynopOptimizerHandle* handle,
    SynopTensorHandle* const* params,
    SynopTensorHandle* const* grads,
    size_t count,
    float clip_max_norm,
    float* out_total_norm
);
SynopStatus synop_autograd_optimizer_state_dict(
    const SynopOptimizerHandle* handle,
    SynopOptimizerStateDictHandle** out_state
);
SynopStatus synop_autograd_optimizer_load_state_dict(
    SynopOptimizerHandle* handle,
    const SynopOptimizerStateDictHandle* state
);

SynopStatus synop_autograd_muon_newton_schulz_5(
    const float* g,
    size_t rows,
    size_t cols,
    size_t steps,
    float eps,
    float* out_ortho,
    size_t out_cap
);
SynopStatus synop_autograd_muon_new(
    const SynopMuonConfig* cfg,
    SynopMuonHandle** out_handle
);
void synop_autograd_muon_free(SynopMuonHandle* handle);
SynopStatus synop_autograd_muon_step_count(
    const SynopMuonHandle* handle,
    uint64_t* out_step_count
);
SynopStatus synop_autograd_muon_step(
    SynopMuonHandle* handle,
    SynopTensorHandle* const* params,
    const SynopTensorHandle* const* grads,
    size_t count
);

SynopStatus synop_autograd_lbfgs_new(
    const SynopLbfgsConfig* cfg,
    SynopLbfgsHandle** out_handle
);
void synop_autograd_lbfgs_free(SynopLbfgsHandle* handle);
SynopStatus synop_autograd_lbfgs_reset(SynopLbfgsHandle* handle);
SynopStatus synop_autograd_lbfgs_step_closure(
    SynopLbfgsHandle* handle,
    double* x,
    size_t len,
    SynopLbfgsEvalFn eval_fn,
    void* user_data,
    SynopLbfgsStepResult* out_result
);

/* 4. clip_grad_norm_, VerifiedGrads, GradScaler & GradAccumulator */
SynopStatus synop_autograd_clip_grad_norm(
    SynopTensorHandle* const* grads,
    size_t count,
    float max_norm,
    float* out_total_norm
);
SynopStatus synop_autograd_verify_grads(
    const SynopTensorHandle* const* grads,
    size_t count,
    float* out_total_norm
);

SynopStatus synop_autograd_grad_scaler_new(
    float init_scale,
    float growth_factor,
    float backoff_factor,
    size_t growth_interval,
    SynopGradScalerHandle** out_handle
);
void synop_autograd_grad_scaler_free(SynopGradScalerHandle* handle);
SynopStatus synop_autograd_grad_scaler_scale(
    const SynopGradScalerHandle* handle,
    float* out_scale
);
SynopStatus synop_autograd_grad_scaler_skipped_steps(
    const SynopGradScalerHandle* handle,
    size_t* out_skipped
);
SynopStatus synop_autograd_grad_scaler_scale_grads_inplace(
    const SynopGradScalerHandle* handle,
    SynopTensorHandle* const* grads,
    size_t count
);
SynopStatus synop_autograd_grad_scaler_step_and_update(
    SynopGradScalerHandle* handle,
    SynopOptimizerHandle* opt,
    SynopTensorHandle* const* params,
    SynopTensorHandle* const* grads,
    size_t count,
    bool* out_applied
);

SynopStatus synop_autograd_grad_accumulator_new(SynopGradAccumulatorHandle** out_handle);
void synop_autograd_grad_accumulator_free(SynopGradAccumulatorHandle* handle);
SynopStatus synop_autograd_grad_accumulator_micro_steps(
    const SynopGradAccumulatorHandle* handle,
    size_t* out_steps
);
SynopStatus synop_autograd_grad_accumulator_tensor_count(
    const SynopGradAccumulatorHandle* handle,
    size_t* out_count
);
SynopStatus synop_autograd_grad_accumulator_add_micro_grads(
    SynopGradAccumulatorHandle* handle,
    const SynopTensorHandle* const* grads,
    size_t count
);
SynopStatus synop_autograd_grad_accumulator_finish_mean(
    SynopGradAccumulatorHandle* handle,
    SynopTensorHandle** out_grads,
    size_t cap,
    size_t* out_count
);

/* 5. Complete 9-Scheduler Suite */
SynopStatus synop_autograd_cosine_warmup_lr(
    float base_lr,
    float min_lr,
    size_t warmup_steps,
    size_t total_steps,
    size_t step,
    float* out_lr
);
SynopStatus synop_autograd_step_lr(
    float base_lr,
    size_t step_size,
    float gamma,
    size_t step,
    float* out_lr
);
SynopStatus synop_autograd_multi_step_lr(
    float base_lr,
    const size_t* milestones,
    size_t milestone_count,
    float gamma,
    size_t step,
    float* out_lr
);
SynopStatus synop_autograd_exponential_lr(
    float base_lr,
    float gamma,
    size_t step,
    float* out_lr
);
SynopStatus synop_autograd_linear_lr(
    float base_lr,
    float start_factor,
    float end_factor,
    size_t total_iters,
    size_t step,
    float* out_lr
);
SynopStatus synop_autograd_polynomial_lr(
    float base_lr,
    float end_lr,
    size_t total_iters,
    float power,
    size_t step,
    float* out_lr
);
SynopStatus synop_autograd_one_cycle_lr(
    float max_lr,
    size_t total_steps,
    float pct_start,
    float div_factor,
    float final_div_factor,
    size_t step,
    float* out_lr
);
SynopStatus synop_autograd_cosine_warm_restarts_lr(
    float base_lr,
    size_t t_0,
    size_t t_mult,
    float eta_min,
    size_t step,
    float* out_lr
);

SynopStatus synop_autograd_reduce_lr_on_plateau_new(
    float initial_lr,
    float factor,
    size_t patience,
    float min_lr,
    SynopReduceLrOnPlateauHandle** out_handle
);
void synop_autograd_reduce_lr_on_plateau_free(SynopReduceLrOnPlateauHandle* handle);
SynopStatus synop_autograd_reduce_lr_on_plateau_lr(
    const SynopReduceLrOnPlateauHandle* handle,
    float* out_lr
);
SynopStatus synop_autograd_reduce_lr_on_plateau_step_metric(
    SynopReduceLrOnPlateauHandle* handle,
    float metric,
    float* out_lr
);

/* 6. Forward-Mode AD (`ForwardDualGuard`, `DualTensor`, `jvp`, `kth`, `pinn`, `HvpLinearOperator`) */
uint32_t synop_autograd_forward_dual_guard_max_depth(void);
uint32_t synop_autograd_forward_dual_guard_current_level(void);
SynopStatus synop_autograd_forward_dual_guard_enter(SynopForwardDualGuardHandle** out_handle);
void synop_autograd_forward_dual_guard_free(SynopForwardDualGuardHandle* handle);
SynopStatus synop_autograd_forward_dual_guard_level(
    const SynopForwardDualGuardHandle* handle,
    uint32_t* out_level
);
SynopStatus synop_autograd_forward_dual_guard_parent_level(
    const SynopForwardDualGuardHandle* handle,
    uint32_t* out_parent_level
);
SynopStatus synop_autograd_forward_dual_guard_nesting_depth(
    const SynopForwardDualGuardHandle* handle,
    uint32_t* out_depth
);
SynopStatus synop_autograd_forward_dual_guard_make_dual(
    const SynopForwardDualGuardHandle* guard,
    const SynopTensorHandle* primal,
    const SynopTensorHandle* tangent,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_forward_dual_guard_unpack_tangent(
    const SynopForwardDualGuardHandle* guard,
    const SynopDualTensorHandle* dual,
    SynopTensorHandle** out_tangent,
    bool* out_found
);
SynopStatus synop_autograd_forward_dual_guard_verify_nested_enter(
    size_t depth,
    uint32_t* out_entered
);

SynopStatus synop_autograd_dual_constant(
    const SynopTensorHandle* primal,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_new(
    const SynopTensorHandle* primal,
    const SynopTensorHandle* tangent,
    uint32_t level,
    SynopDualTensorHandle** out_dual
);
void synop_autograd_dual_free(SynopDualTensorHandle* handle);
SynopStatus synop_autograd_dual_nesting_order(
    const SynopDualTensorHandle* handle,
    uint32_t* out_order
);
SynopStatus synop_autograd_dual_primal(
    const SynopDualTensorHandle* handle,
    SynopTensorHandle** out_primal
);
SynopStatus synop_autograd_dual_tangent(
    const SynopDualTensorHandle* handle,
    uint32_t level,
    SynopTensorHandle** out_tangent,
    bool* out_found
);

SynopStatus synop_autograd_dual_add(
    const SynopDualTensorHandle* lhs,
    const SynopDualTensorHandle* rhs,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_sub(
    const SynopDualTensorHandle* lhs,
    const SynopDualTensorHandle* rhs,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_mul(
    const SynopDualTensorHandle* lhs,
    const SynopDualTensorHandle* rhs,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_div(
    const SynopDualTensorHandle* lhs,
    const SynopDualTensorHandle* rhs,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_matmul(
    const SynopDualTensorHandle* lhs,
    const SynopDualTensorHandle* rhs,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_scale(
    const SynopDualTensorHandle* x,
    float s,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_add_scalar(
    const SynopDualTensorHandle* x,
    float c,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_recip(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_sin(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_cos(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_exp(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_log(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_sqrt(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_tanh(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_sigmoid(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_silu(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_gelu(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_relu(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_softmax_last(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_sum_axis(
    const SynopDualTensorHandle* x,
    size_t dim,
    bool keepdim,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_reshape(
    const SynopDualTensorHandle* x,
    const int64_t* dims,
    size_t rank,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_transpose(
    const SynopDualTensorHandle* x,
    size_t dim0,
    size_t dim1,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_pow_u32(
    const SynopDualTensorHandle* x,
    uint32_t exp_val,
    SynopDualTensorHandle** out_dual
);
SynopStatus synop_autograd_dual_sum_all(
    const SynopDualTensorHandle* x,
    SynopDualTensorHandle** out_dual
);

SynopStatus synop_autograd_jvp(
    SynopDualFn func,
    void* user_data,
    const SynopTensorHandle* primal,
    const SynopTensorHandle* tangent,
    SynopTensorHandle** out_primal,
    SynopTensorHandle** out_tangent
);
SynopStatus synop_autograd_kth_directional_derivative(
    SynopDualFn func,
    void* user_data,
    const SynopTensorHandle* primal,
    const SynopTensorHandle* direction,
    size_t order,
    SynopTensorHandle** out_deriv
);
SynopStatus synop_autograd_pinn_pde_derivatives(
    SynopDualFn func,
    void* user_data,
    const SynopTensorHandle* coords,
    const SynopTensorHandle* direction,
    SynopTensorHandle** out_u,
    SynopTensorHandle** out_d1,
    SynopTensorHandle** out_d2
);
SynopStatus synop_autograd_hvp(
    SynopDualFn grad_fn,
    void* user_data,
    const SynopTensorHandle* point,
    const SynopTensorHandle* vector,
    SynopTensorHandle** out_hv
);
SynopStatus synop_autograd_hvp_quadratic(
    const SynopTensorHandle* hessian_matrix,
    const SynopTensorHandle* point,
    const SynopTensorHandle* vector,
    SynopTensorHandle** out_hv
);

/* 7. Implicit Function Theorem & Neural ODE Adjoint */
SynopStatus synop_autograd_ift_solver_new(
    size_t max_fwd_iters,
    double fwd_tol,
    SynopImplicitIftSolverHandle** out_handle
);
void synop_autograd_ift_solver_free(SynopImplicitIftSolverHandle* handle);
SynopStatus synop_autograd_ift_solve_fixed_point(
    const SynopImplicitIftSolverHandle* solver,
    const SynopTensorHandle* z0,
    SynopTensorUnaryFn g_fn,
    void* user_data,
    SynopTensorHandle** out_z_star,
    SynopFixedPointInfo* out_info
);
SynopStatus synop_autograd_ift_implicit_vjp_linear(
    const SynopImplicitIftSolverHandle* solver,
    const SynopTensorHandle* z_star,
    const SynopTensorHandle* dl_dz,
    const SynopTensorHandle* jacobian_z_t,
    const SynopTensorHandle* jacobian_theta_t,
    SynopTensorHandle** out_grad_theta,
    SynopImplicitVjpInfo* out_info
);

SynopStatus synop_autograd_ode_adjoint_new(
    size_t num_steps,
    SynopNeuralOdeAdjointHandle** out_handle
);
void synop_autograd_ode_adjoint_free(SynopNeuralOdeAdjointHandle* handle);
SynopStatus synop_autograd_ode_adjoint_num_steps(
    const SynopNeuralOdeAdjointHandle* handle,
    size_t* out_steps
);
SynopStatus synop_autograd_ode_integrate_rk4(
    const SynopNeuralOdeAdjointHandle* ode,
    const SynopTensorHandle* z0,
    float t0,
    float t1,
    SynopOdeDynamicsFn f_fn,
    void* user_data,
    SynopTensorHandle** out_z1
);
SynopStatus synop_autograd_ode_backward_adjoint(
    const SynopNeuralOdeAdjointHandle* ode,
    const SynopTensorHandle* z1,
    const SynopTensorHandle* dl_dz1,
    const int64_t* theta_dims,
    size_t theta_rank,
    float t0,
    float t1,
    SynopOdeDynamicsFn f_fn,
    SynopOdeVjpFn vjp_z_fn,
    SynopOdeVjpFn vjp_theta_fn,
    void* user_data,
    SynopTensorHandle** out_z0_reconstructed,
    SynopTensorHandle** out_grad_z0,
    SynopTensorHandle** out_grad_theta
);

/* 8. Live 55-Symbol Runtime Capability Catalog */
SynopStatus synop_autograd_runtime_catalog(SynopAutogradRuntimeCatalog* out);

/* 9. Mathematical Engines: Algebra (GF(p), SO3, SE3), Geometry (MetricTensor, Wedge), Analysis (Manifold, Quadrature) */
SynopStatus synop_algebra_prime_field_mul(uint64_t p, uint64_t a, uint64_t b, uint64_t* out);
SynopStatus synop_algebra_prime_field_inv(uint64_t p, uint64_t a, uint64_t* out);
SynopStatus synop_algebra_so3_exp_map(const double* omega3, double* out_r9);
SynopStatus synop_algebra_so3_log_map(const double* r9, double* out_omega3);
SynopStatus synop_algebra_so3_compose(const double* r1_9, const double* r2_9, double* out_r9);
SynopStatus synop_algebra_so3_act(const double* r9, const double* v3, double* out_v3);
SynopStatus synop_algebra_se3_act(const double* r9, const double* t3, const double* p3, double* out_p3);

SynopStatus synop_geometry_metric_lower_index(size_t dim, const double* g, const double* v_contra, double* out_cov);
SynopStatus synop_geometry_metric_raise_index(size_t dim, const double* g, const double* v_cov, double* out_contra);
SynopStatus synop_geometry_metric_det(size_t dim, const double* g, double* out_det);
SynopStatus synop_geometry_wedge_product(size_t dim, const double* u, const double* v, double* out_mat);

SynopStatus synop_analysis_simplex_project(size_t dim, const double* x, double* out);
SynopStatus synop_analysis_sphere_riemannian_step(size_t dim, const double* x, const double* grad, double lr, double* out);
SynopStatus synop_analysis_birkhoff_project(size_t n, size_t sinkhorn_iters, const double* x, double* out);
SynopStatus synop_analysis_birkhoff_riemannian_step(size_t n, size_t sinkhorn_iters, const double* x, const double* grad, double lr, double* out);
SynopStatus synop_analysis_vector_norm(size_t dim, const double* x, uint32_t norm_kind, double* out);
SynopStatus synop_analysis_quadrature_nodes_weights(double a, double b, size_t n_panels, uint32_t rule_tag, double* out_nodes, double* out_weights, size_t capacity, size_t* out_len);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_AUTOGRAD_H_ */
