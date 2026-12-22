//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 2 Tensor, Linear Algebra,
//! Sparse Matrix & Spatial/Graph primitives (`synop-tensor`, 45/45 `pub use` parity).
//!
//! Every entry point is guarded by `crate::firewall::ffi_guard` (PanicFirewall), validates
//! every pointer / C string / slice via `NonNull` / `CStr` / `require_*`, uses fixed-layout
//! `#[repr(C)]` POD structs verified with compile-time `size_of` / `!needs_drop` assertions,
//! and exposes 8-byte opaque RAII handles for `CsrMatrix`, `CooMatrix`, `CscMatrix`, and
//! `BsrMatrix`.

mod types;
mod linalg;
mod sparse;
mod spatial;

pub use types::{
    SynopTensorMetaInfo, SynopLinalgTelemetryInfo, SynopSlogdetResult, SynopKrylovStats,
    SynopRadiusNeighbor, SynopTensorBackendCatalog, SynopCsrMatrixHandle, SynopCooMatrixHandle,
    SynopCscMatrixHandle, SynopBsrMatrixHandle,
};
pub use linalg::{
    synop_tensor_einsum, synop_tensor_parse_einsum_spec, synop_tensor_meta_info,
    synop_linalg_telemetry_counters, synop_linalg_cholesky, synop_linalg_lu, synop_linalg_qr,
    synop_linalg_eigh, synop_linalg_svd, synop_linalg_solve, synop_linalg_triangular_solve,
    synop_linalg_inv, synop_linalg_pinv, synop_linalg_det, synop_linalg_slogdet,
    synop_linalg_matrix_norm, synop_linalg_nuclear_norm, synop_linalg_cond,
    synop_linalg_matrix_exp, synop_linalg_matrix_sqrt_spd,
    synop_linalg_newton_schulz_orthogonalize, synop_linalg_solve_cg, synop_linalg_solve_gmres,
    synop_linalg_randomized_svd, synop_linalg_hutchinson_trace, synop_linalg_scaled_mm,
    synop_linalg_grouped_mm,
};
pub use sparse::{
    synop_sparse_csr_from_dense, synop_sparse_csr_free, synop_sparse_csr_shape,
    synop_sparse_csr_nnz, synop_sparse_csr_transpose, synop_sparse_csr_to_csc,
    synop_sparse_csr_spmm, synop_sparse_csr_spmv, synop_sparse_csr_sddmm, synop_sparse_coo_new,
    synop_sparse_coo_free, synop_sparse_coo_shape, synop_sparse_coo_nnz, synop_sparse_coo_to_csr,
    synop_sparse_csc_from_csr, synop_sparse_csc_free, synop_sparse_csc_shape, synop_sparse_csc_nnz,
    synop_sparse_csc_spmm, synop_sparse_bsr_new, synop_sparse_bsr_free, synop_sparse_bsr_shape,
    synop_sparse_bsr_nnz, synop_sparse_bsr_spmm,
};
pub use spatial::{
    synop_spatial_knn_search, synop_spatial_radius_search, synop_spatial_ball_query,
    synop_spatial_farthest_point_sampling, synop_spatial_scatter_reduce,
    synop_spatial_scatter_softmax, synop_tensor_backend_catalog,
};
