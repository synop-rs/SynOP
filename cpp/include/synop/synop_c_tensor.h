/* Pure ISO C99 ABI subheader for SynOP Layer 2 Tensor, Linear Algebra, Sparse & Spatial
 * (`synop-tensor`, 45/45 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_TENSOR_H_
#define SYNOP_C_TENSOR_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII sparse matrix handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopCsrMatrixHandle SynopCsrMatrixHandle;
typedef struct SynopCooMatrixHandle SynopCooMatrixHandle;
typedef struct SynopCscMatrixHandle SynopCscMatrixHandle;
typedef struct SynopBsrMatrixHandle SynopBsrMatrixHandle;

/* Fixed-layout POD structs matching `crates/synop-ffi/src/tensor.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopTensorMetaInfo {
    int64_t dims[5];
    int64_t strides[5];
    uint64_t numel;
    uint64_t byte_offset;
    uint64_t byte_len;
    uint32_t rank;
    uint32_t flags;
    uint8_t is_contiguous;
    uint8_t is_conjugated;
    uint8_t is_negated;
    uint8_t _pad0[5];
    char storage_format[64];
} SynopTensorMetaInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopTensorMetaInfo) == 184, "SynopTensorMetaInfo size");

typedef struct SynopLinalgTelemetryInfo {
    uint64_t cusolver_handle_creates;
    uint64_t cusolver_svd_calls;
    uint64_t gpu_krylov_kernel_launches;
} SynopLinalgTelemetryInfo;
SYNOP_STATIC_ASSERT(sizeof(SynopLinalgTelemetryInfo) == 24, "SynopLinalgTelemetryInfo size");

typedef struct SynopSlogdetResult {
    double sign;
    double logabsdet;
} SynopSlogdetResult;
SYNOP_STATIC_ASSERT(sizeof(SynopSlogdetResult) == 16, "SynopSlogdetResult size");

typedef struct SynopKrylovStats {
    double rel_residual;
    uint32_t iterations;
    uint32_t _pad0;
} SynopKrylovStats;
SYNOP_STATIC_ASSERT(sizeof(SynopKrylovStats) == 16, "SynopKrylovStats size");

typedef struct SynopRadiusNeighbor {
    uint32_t query_idx;
    uint32_t point_idx;
    double dist;
} SynopRadiusNeighbor;
SYNOP_STATIC_ASSERT(sizeof(SynopRadiusNeighbor) == 16, "SynopRadiusNeighbor size");

typedef struct SynopTensorBackendCatalog {
    uint64_t cusolver_handle_creates;
    uint64_t cusolver_svd_calls;
    uint64_t gpu_krylov_kernel_launches;
    uint32_t cusolver_vtable_bytes;
    uint32_t csr_device_buffers_bytes;
    uint32_t inline_shape_strides_bytes;
    uint32_t tensor_meta_bytes;
    uint32_t pub_use_symbol_count;
    uint8_t linalg_backends_registered;
    uint8_t sparse_spatial_backends_registered;
    uint8_t _pad0[2];
} SynopTensorBackendCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopTensorBackendCatalog) == 48, "SynopTensorBackendCatalog size");

/* 1. Einsum & Meta */
SynopStatus synop_tensor_einsum(
    const char* equation_cstr,
    const SynopTensorHandle* const* operands,
    size_t num_operands,
    SynopTensorHandle** out_handle
);
SynopStatus synop_tensor_parse_einsum_spec(
    const char* equation_cstr,
    const uint32_t* operand_ranks,
    size_t num_operands,
    char* out_output_subscripts,
    size_t out_cap,
    size_t* out_len,
    size_t* out_input_count
);
SynopStatus synop_tensor_meta_info(
    const SynopTensorHandle* handle,
    SynopTensorMetaInfo* out
);
SynopStatus synop_linalg_telemetry_counters(SynopLinalgTelemetryInfo* out);

/* 2. Exact Linear Algebra */
SynopStatus synop_linalg_cholesky(
    const SynopTensorHandle* a,
    bool upper,
    SynopTensorHandle** out_handle
);
SynopStatus synop_linalg_lu(
    const SynopTensorHandle* a,
    SynopTensorHandle** out_l,
    SynopTensorHandle** out_u,
    uint32_t* out_p,
    size_t p_cap,
    size_t* out_p_len,
    double* out_sign
);
SynopStatus synop_linalg_qr(
    const SynopTensorHandle* a,
    bool full_matrices,
    SynopTensorHandle** out_q,
    SynopTensorHandle** out_r
);
SynopStatus synop_linalg_eigh(
    const SynopTensorHandle* a,
    SynopTensorHandle** out_eigenvalues,
    SynopTensorHandle** out_eigenvectors
);
SynopStatus synop_linalg_svd(
    const SynopTensorHandle* a,
    bool full_matrices,
    SynopTensorHandle** out_u,
    SynopTensorHandle** out_s,
    SynopTensorHandle** out_vt
);
SynopStatus synop_linalg_solve(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    SynopTensorHandle** out_handle
);
SynopStatus synop_linalg_triangular_solve(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    bool upper,
    bool unit_diagonal,
    SynopTensorHandle** out_handle
);
SynopStatus synop_linalg_inv(
    const SynopTensorHandle* a,
    SynopTensorHandle** out_handle
);
SynopStatus synop_linalg_pinv(
    const SynopTensorHandle* a,
    double rcond,
    SynopTensorHandle** out_handle
);
SynopStatus synop_linalg_det(const SynopTensorHandle* a, double* out_det);
SynopStatus synop_linalg_slogdet(
    const SynopTensorHandle* a,
    SynopSlogdetResult* out
);
SynopStatus synop_linalg_matrix_norm(
    const SynopTensorHandle* a,
    bool has_ord,
    double ord,
    double* out_norm
);
SynopStatus synop_linalg_nuclear_norm(
    const SynopTensorHandle* a,
    double* out_norm
);
SynopStatus synop_linalg_cond(const SynopTensorHandle* a, double* out_cond);
SynopStatus synop_linalg_matrix_exp(
    const SynopTensorHandle* a,
    SynopTensorHandle** out_handle
);
SynopStatus synop_linalg_matrix_sqrt_spd(
    const SynopTensorHandle* a,
    double eps,
    SynopTensorHandle** out_sqrt,
    SynopTensorHandle** out_inv_sqrt
);
SynopStatus synop_linalg_newton_schulz_orthogonalize(
    const SynopTensorHandle* g,
    uint32_t steps,
    double eps,
    SynopTensorHandle** out_handle
);

/* 3. Krylov Iterative Solvers, Randomized Spectral Ops & Scaled/Grouped GEMM */
SynopStatus synop_linalg_solve_cg(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    uint32_t max_iters,
    double rtol,
    double atol,
    SynopTensorHandle** out_solution,
    SynopKrylovStats* out_stats
);
SynopStatus synop_linalg_solve_gmres(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    uint16_t restart_m,
    uint32_t max_iters,
    double rtol,
    SynopTensorHandle** out_solution,
    SynopKrylovStats* out_stats
);
SynopStatus synop_linalg_randomized_svd(
    const SynopTensorHandle* a,
    uint32_t target_rank,
    uint32_t oversampling,
    uint32_t power_iterations,
    uint64_t seed,
    SynopTensorHandle** out_u,
    SynopTensorHandle** out_s,
    SynopTensorHandle** out_vt
);
SynopStatus synop_linalg_hutchinson_trace(
    const SynopTensorHandle* a,
    uint32_t num_samples,
    uint64_t seed,
    double* out_trace
);
SynopStatus synop_linalg_scaled_mm(
    const SynopTensorHandle* a,
    const SynopTensorHandle* b,
    float scale_a,
    float scale_b,
    const char* out_dtype_cstr,
    SynopTensorHandle** out_handle
);
SynopStatus synop_linalg_grouped_mm(
    const SynopTensorHandle* x_packed,
    const SynopTensorHandle* const* expert_weights,
    size_t num_experts,
    const uint32_t* group_ends,
    size_t num_groups,
    bool transpose_w,
    SynopTensorHandle** out_handle
);

/* 4. Sparse Matrices (CSR / COO / CSC / BSR) */
SynopStatus synop_sparse_csr_from_dense(
    const SynopTensorHandle* dense,
    float eps,
    SynopCsrMatrixHandle** out_handle
);
void synop_sparse_csr_free(SynopCsrMatrixHandle* handle);
SynopStatus synop_sparse_csr_shape(
    const SynopCsrMatrixHandle* handle,
    size_t* out_rows,
    size_t* out_cols
);
SynopStatus synop_sparse_csr_nnz(
    const SynopCsrMatrixHandle* handle,
    size_t* out_nnz
);
SynopStatus synop_sparse_csr_transpose(
    const SynopCsrMatrixHandle* handle,
    SynopCsrMatrixHandle** out_handle
);
SynopStatus synop_sparse_csr_to_csc(
    const SynopCsrMatrixHandle* handle,
    SynopCscMatrixHandle** out_handle
);
SynopStatus synop_sparse_csr_spmm(
    const SynopCsrMatrixHandle* handle,
    const SynopTensorHandle* rhs,
    SynopTensorHandle** out_handle
);
SynopStatus synop_sparse_csr_spmv(
    const SynopCsrMatrixHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);
SynopStatus synop_sparse_csr_sddmm(
    const SynopCsrMatrixHandle* handle,
    const SynopTensorHandle* lhs,
    const SynopTensorHandle* rhs,
    SynopCsrMatrixHandle** out_handle
);

SynopStatus synop_sparse_coo_new(
    size_t rows,
    size_t cols,
    const int32_t* row_indices,
    const int32_t* col_indices,
    const float* values,
    size_t nnz,
    SynopCooMatrixHandle** out_handle
);
void synop_sparse_coo_free(SynopCooMatrixHandle* handle);
SynopStatus synop_sparse_coo_shape(
    const SynopCooMatrixHandle* handle,
    size_t* out_rows,
    size_t* out_cols
);
SynopStatus synop_sparse_coo_nnz(
    const SynopCooMatrixHandle* handle,
    size_t* out_nnz
);
SynopStatus synop_sparse_coo_to_csr(
    const SynopCooMatrixHandle* handle,
    SynopCsrMatrixHandle** out_handle
);

SynopStatus synop_sparse_csc_from_csr(
    const SynopCsrMatrixHandle* csr,
    SynopCscMatrixHandle** out_handle
);
void synop_sparse_csc_free(SynopCscMatrixHandle* handle);
SynopStatus synop_sparse_csc_shape(
    const SynopCscMatrixHandle* handle,
    size_t* out_rows,
    size_t* out_cols
);
SynopStatus synop_sparse_csc_nnz(
    const SynopCscMatrixHandle* handle,
    size_t* out_nnz
);
SynopStatus synop_sparse_csc_spmm(
    const SynopCscMatrixHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);

SynopStatus synop_sparse_bsr_new(
    size_t block_rows,
    size_t block_cols,
    size_t block_r,
    size_t block_c,
    const uint32_t* row_ptr,
    size_t row_ptr_len,
    const uint32_t* col_idx,
    size_t col_idx_len,
    const float* blocks,
    size_t blocks_len,
    SynopBsrMatrixHandle** out_handle
);
void synop_sparse_bsr_free(SynopBsrMatrixHandle* handle);
SynopStatus synop_sparse_bsr_shape(
    const SynopBsrMatrixHandle* handle,
    size_t* out_rows,
    size_t* out_cols
);
SynopStatus synop_sparse_bsr_nnz(
    const SynopBsrMatrixHandle* handle,
    size_t* out_nnz
);
SynopStatus synop_sparse_bsr_spmm(
    const SynopBsrMatrixHandle* handle,
    const SynopTensorHandle* x,
    SynopTensorHandle** out_handle
);

/* 5. Spatial & Graph Primitives */
SynopStatus synop_spatial_knn_search(
    const SynopTensorHandle* points,
    const SynopTensorHandle* queries,
    uint32_t k,
    uint32_t* out_indices,
    float* out_dists_sq,
    size_t cap,
    size_t* out_total
);
SynopStatus synop_spatial_radius_search(
    const SynopTensorHandle* points,
    const SynopTensorHandle* queries,
    float radius,
    SynopRadiusNeighbor* out_neighbors,
    size_t cap,
    size_t* out_count
);
SynopStatus synop_spatial_ball_query(
    const SynopTensorHandle* points,
    const SynopTensorHandle* queries,
    float radius,
    uint32_t max_samples,
    uint32_t* out_indices,
    size_t cap,
    size_t* out_total
);
SynopStatus synop_spatial_farthest_point_sampling(
    const SynopTensorHandle* points,
    uint32_t num_samples,
    uint32_t start_idx,
    uint32_t* out_indices,
    size_t cap,
    size_t* out_count
);
SynopStatus synop_spatial_scatter_reduce(
    const SynopTensorHandle* src,
    const uint32_t* dst_indices,
    size_t edge_count,
    uint32_t num_dst,
    const char* reduce_cstr,
    SynopTensorHandle** out_handle
);
SynopStatus synop_spatial_scatter_softmax(
    const SynopTensorHandle* edge_logits,
    const uint32_t* dst_indices,
    size_t edge_count,
    uint32_t num_dst,
    SynopTensorHandle** out_handle
);

/* 6. Full 45-Symbol Backend Catalog */
SynopStatus synop_tensor_backend_catalog(SynopTensorBackendCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_TENSOR_H_ */
