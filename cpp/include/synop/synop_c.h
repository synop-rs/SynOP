/* Pure C99 ABI for SynOP (`libsynop_ffi`).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_H_
#define SYNOP_C_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "synop_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef uint32_t SynopStatus;
#define SYNOP_OK                0u
#define SYNOP_ERR_NULL_POINTER  1u
#define SYNOP_ERR_INVALID_ARG   2u
#define SYNOP_ERR_NON_FINITE    3u
#define SYNOP_ERR_OUT_OF_DOMAIN 4u
#define SYNOP_ERR_COMPUTE       5u
#define SYNOP_ERR_RL            6u
#define SYNOP_ERR_PANIC         255u

/* Opaque 8-byte RAII tensor handle owned by Rust (`libsynop_ffi`). */
typedef struct SynopTensorHandle SynopTensorHandle;

typedef struct SynopNumericStatusInfo {
    uint32_t raw_bits;
    uint32_t first_op_tag;
    uint8_t is_clean;
    uint8_t has_nan;
    uint8_t has_pos_inf;
    uint8_t has_neg_inf;
} SynopNumericStatusInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopNumericStatusInfo) == 12, "SynopNumericStatusInfo size");

typedef struct SynopGrpoLossResult {
    double total_loss;
    double policy_loss;
    double kl_loss;
    double clip_fraction;
    double approx_kl;
} SynopGrpoLossResult;
SYNOP_STATIC_ASSERT(sizeof(SynopGrpoLossResult) == 40, "SynopGrpoLossResult size");

/* Thread-local PanicFirewall error inspection */
const char* synop_last_error_utf8(size_t* out_len);
SynopStatus synop_last_error_code(void);
void synop_clear_last_error(void);

/* Metadata & SSOT ABI introspection */
const char* synop_version_utf8(void);
uint32_t synop_abi_version(void);
uint32_t synop_core_op_count(void);
size_t synop_target_backends_count(void);
SynopStatus synop_target_backend_at(
    size_t index,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);

/* Step 1-3 Rust safety primitives across C99 ABI */
SynopStatus synop_validate_f32_slice(const float* data, size_t len, size_t* out_bad_index);
SynopStatus synop_validate_f64_slice(const double* data, size_t len, size_t* out_bad_index);
SynopStatus synop_validate_finite_f32(float v, float* out_val);
SynopStatus synop_validate_finite_f64(double v, double* out_val);
SynopStatus synop_validate_positive_f32(float v, float* out_val);
SynopStatus synop_validate_non_negative_f32(float v, float* out_val);
SynopStatus synop_validate_unit_interval_f32(float v, float* out_val);
SynopStatus synop_validate_log_prob_f32(float v, float* out_val);
bool synop_is_valid_device_addr(uint64_t addr);
SynopStatus synop_numeric_status_snapshot(SynopNumericStatusInfo* out);
SynopStatus synop_numeric_status_clear(void);

/* Tensor lifecycle & core ops */
SynopStatus synop_tensor_from_f32(
    const float* data,
    size_t data_len,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_from_f32_finite(
    const float* data,
    size_t data_len,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_from_f32_mask_safe(
    const float* data,
    size_t data_len,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_causal_mask_f32(size_t seq_len, SynopTensorHandle** out_handle);
SynopStatus synop_tensor_zeros_f32(
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_ones_f32(
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_clone(
    const SynopTensorHandle* handle,
    SynopTensorHandle** out_handle
);
void synop_tensor_free(SynopTensorHandle* handle);

/* Heap-allocated UTF-8 string release (NULL-safe no-op, matching C `free`). */
void synop_string_free(char* ptr);

SynopStatus synop_tensor_rank(const SynopTensorHandle* handle, size_t* out_rank);
SynopStatus synop_tensor_numel(const SynopTensorHandle* handle, size_t* out_numel);
SynopStatus synop_tensor_shape(
    const SynopTensorHandle* handle,
    int64_t* out_dims,
    size_t cap,
    size_t* out_rank
);
SynopStatus synop_tensor_from_f64(
    const double* data,
    size_t data_len,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_from_i64(
    const int64_t* data,
    size_t data_len,
    const int64_t* dims,
    size_t rank,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_copy_f64(
    const SynopTensorHandle* handle,
    double* out_data,
    size_t cap
);
SynopStatus synop_tensor_copy_i64(
    const SynopTensorHandle* handle,
    int64_t* out_data,
    size_t cap
);
SynopStatus synop_tensor_dtype_tag(
    const SynopTensorHandle* handle,
    uint32_t* out_dtype_tag
);
SynopStatus synop_tensor_copy_f32(
    const SynopTensorHandle* handle,
    float* out_data,
    size_t cap
);
SynopStatus synop_tensor_assert_finite(const SynopTensorHandle* handle);
SynopStatus synop_tensor_assert_mask_safe(const SynopTensorHandle* handle);

SynopStatus synop_tensor_add(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_add_finite(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_sub(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_mul(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_matmul(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    bool transpose_b,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_softmax(
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_softmax_mask_safe(
    const SynopTensorHandle* logits,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_apply_additive_mask(
    const SynopTensorHandle* scores,
    const SynopTensorHandle* mask,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_log_softmax_mask_safe(
    const SynopTensorHandle* logits,
    SynopTensorHandle** out_handle
);

/* Verified gradients & Layer 6 RL */
SynopStatus synop_clip_and_verify_grads(
    SynopTensorHandle* const* grads,
    size_t count,
    float max_norm,
    float* out_total_norm
);
SynopStatus synop_rl_grpo_loss(
    const float* policy_log_probs,
    const float* old_log_probs,
    const float* ref_log_probs,
    const float* advantages,
    size_t len,
    double clip_low,
    double clip_high,
    double kl_beta,
    SynopGrpoLossResult* out
);
SynopStatus synop_rl_opd_divergence_loss(
    const float* student_log_probs,
    const float* teacher_log_probs,
    size_t len,
    uint32_t mode,
    double* out_loss
);

#ifdef __cplusplus
}
#endif

#include "synop/synop_c_foundation.h"
#include "synop/synop_c_hal.h"
#include "synop/synop_c_compute.h"
#include "synop/synop_c_dist.h"
#include "synop/synop_c_graph.h"
#include "synop/synop_c_tensor.h"
#include "synop/synop_c_io.h"
#include "synop/synop_c_autograd.h"
#include "synop/synop_c_nn.h"
#include "synop/synop_c_vision.h"
#include "synop/synop_c_audio.h"
#include "synop/synop_c_three_d.h"
#include "synop/synop_c_inspect.h"
#include "synop/synop_c_model.h"
#include "synop/synop_c_serve.h"
#include "synop/synop_c_framework.h"
#include "synop/synop_c_rl.h"
#include "synop/synop_c_rl_trainers.h"
#include "synop/synop_c_diagnostics.h"
#include "synop/synop_c_translate.h"

#endif /* SYNOP_C_H_ */
