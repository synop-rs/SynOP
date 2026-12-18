/* Pure ISO C99 ABI subheader for SynOP Layer 3b Deep Diagnostics Suite
 * (`synop-inspect`: JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite).
 * Included inside `synop_c.h` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_DIAGNOSTICS_H_
#define SYNOP_C_DIAGNOSTICS_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Finite-difference stencil tags for `synop_diag_grad_check_scalar`. */
#define SYNOP_FD_FORWARD_1ST    0u
#define SYNOP_FD_CENTRAL_2ND    1u
#define SYNOP_FD_RICHARDSON_4TH 2u

/* 1. 3 C99 Callback Typedefs */
typedef SynopStatus (*SynopDiagScalarFn)(
    const double* x,
    size_t len,
    void* user_data,
    double* out_val
);
typedef SynopStatus (*SynopDiagVecFn)(
    const double* v,
    size_t in_len,
    void* user_data,
    double* out_y,
    size_t out_len
);
typedef void (*SynopDiagDropFn)(void* user_data);

/* 2. Opaque 8-byte RAII DiagnosticsSuite handle owned by Rust (`libsynop_ffi`). */
typedef struct SynopDiagnosticsSuiteHandle SynopDiagnosticsSuiteHandle;

/* 3. 5 Fixed-Layout POD Structs matching `crates/synop-ffi/src/diagnostics.rs`. */

typedef struct SynopJacobianSpectrumInfo {
    uint64_t in_dim;
    uint64_t out_dim;
    double sigma_max;
    double sigma_min;
    double condition_number;
    double frobenius_norm_sq;
    double frobenius_norm;
    double mean_squared_gain_chi1;
    double stable_rank;
    double effective_rank;
} SynopJacobianSpectrumInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopJacobianSpectrumInfo) == 80, "SynopJacobianSpectrumInfo size");

typedef struct SynopGradCheckInfo {
    uint64_t num_elements;
    uint64_t worst_index;
    uint64_t non_finite_count;
    double max_abs_err;
    double max_rel_err;
    double mean_abs_err;
    uint8_t passed;
    uint8_t method;
    uint8_t _pad0[6];
} SynopGradCheckInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopGradCheckInfo) == 56, "SynopGradCheckInfo size");

typedef struct SynopAdjointCheckInfo {
    uint64_t num_probes;
    uint64_t worst_probe;
    uint64_t non_finite_count;
    double max_abs_err;
    double max_rel_err;
    uint8_t passed;
    uint8_t _pad0[7];
} SynopAdjointCheckInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopAdjointCheckInfo) == 48, "SynopAdjointCheckInfo size");

typedef struct SynopTensorNormInfo {
    uint64_t numel;
    uint64_t nan_count;
    uint64_t pos_inf_count;
    uint64_t neg_inf_count;
    double l1_norm;
    double l2_norm;
    double linf_norm;
    double rms_norm;
    double crest_factor;
    double zero_fraction;
    double subnormal_fraction;
    double fp8_e4m3_headroom_db;
    double spectral_norm;
    double stable_rank;
} SynopTensorNormInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopTensorNormInfo) == 112, "SynopTensorNormInfo size");

typedef struct SynopLayerHealthInfo {
    double weight_l2;
    double grad_l2;
    double update_l2;
    double update_to_weight_ratio;
    double grad_to_weight_ratio;
    double grad_norm_z_score;
    uint8_t clip_saturated;
    uint8_t has_critical;
    uint16_t finding_count;
    uint8_t _pad0[4];
    uint32_t path_id;
    uint32_t _pad1;
} SynopLayerHealthInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopLayerHealthInfo) == 64, "SynopLayerHealthInfo size");

/* 4. 16 Pure C99 ABI Functions */

SynopStatus synop_diag_jacobian_exact_matrix(
    const double* jac_row_major,
    size_t out_dim,
    size_t in_dim,
    SynopJacobianSpectrumInfo* out_info,
    double* out_svs,
    size_t sv_cap,
    size_t* out_sv_len
);

SynopStatus synop_diag_jacobian_matrix_free(
    size_t in_dim,
    size_t out_dim,
    size_t power_iters,
    size_t top_k,
    size_t hutchinson_probes,
    uint64_t seed,
    SynopDiagVecFn jvp_fn,
    SynopDiagVecFn vjp_fn,
    void* user_data,
    SynopJacobianSpectrumInfo* out_info,
    double* out_svs,
    size_t sv_cap,
    size_t* out_sv_len
);

SynopStatus synop_diag_jacobian_sensitivity(
    const double* jac_row_major,
    size_t out_dim,
    size_t in_dim,
    double* out_in_sens,
    double* out_out_sens
);

SynopStatus synop_diag_grad_check_scalar(
    const double* x,
    size_t len,
    const double* analytic_grad,
    uint32_t method,
    double eps,
    double rtol,
    double atol,
    SynopDiagScalarFn f_fn,
    void* user_data,
    SynopGradCheckInfo* out_info,
    double* out_numeric_grad
);

SynopStatus synop_diag_grad_check_adjoint(
    size_t in_dim,
    size_t out_dim,
    size_t num_probes,
    double rtol,
    double atol,
    uint64_t seed,
    SynopDiagVecFn jvp_fn,
    SynopDiagVecFn vjp_fn,
    void* user_data,
    SynopAdjointCheckInfo* out_info
);

SynopStatus synop_diag_grad_check_hessian_symmetry(
    size_t dim,
    size_t num_probes,
    double rtol,
    double atol,
    uint64_t seed,
    SynopDiagVecFn hvp_fn,
    void* user_data,
    SynopAdjointCheckInfo* out_info
);

SynopStatus synop_diag_tensor_norms(
    const float* data,
    size_t len,
    size_t rows,
    size_t cols,
    size_t power_iters,
    SynopTensorNormInfo* out_info
);

SynopStatus synop_diag_suite_new(
    const char* model_name,
    SynopDiagnosticsSuiteHandle** out_handle
);

void synop_diag_suite_free(SynopDiagnosticsSuiteHandle* handle);

SynopStatus synop_diag_suite_observe_layer(
    SynopDiagnosticsSuiteHandle* handle,
    uint64_t step,
    uint32_t path_id,
    const char* layer_name,
    const float* weights,
    size_t w_len,
    size_t rows,
    size_t cols,
    const float* grads,
    size_t g_len,
    const float* updates,
    size_t u_len,
    double clip_threshold,
    SynopLayerHealthInfo* out_health
);

SynopStatus synop_diag_suite_record_jacobian(
    SynopDiagnosticsSuiteHandle* handle,
    uint32_t path_id,
    const char* layer_name,
    const SynopJacobianSpectrumInfo* spec
);

SynopStatus synop_diag_suite_record_grad_check(
    SynopDiagnosticsSuiteHandle* handle,
    uint32_t path_id,
    const char* name,
    const SynopGradCheckInfo* gc,
    double rtol,
    double atol
);

SynopStatus synop_diag_suite_export_json(
    const SynopDiagnosticsSuiteHandle* handle,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);

SynopStatus synop_diag_suite_export_markdown(
    const SynopDiagnosticsSuiteHandle* handle,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);

SynopStatus synop_diag_suite_export_html(
    const SynopDiagnosticsSuiteHandle* handle,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len
);

SynopStatus synop_diag_suite_has_critical(
    const SynopDiagnosticsSuiteHandle* handle,
    uint8_t* out_has_critical
);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_DIAGNOSTICS_H_ */
