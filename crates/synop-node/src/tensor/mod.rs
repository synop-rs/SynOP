//! Layer 2 (`synop-tensor`) Node-API v9 bindings:
//! - Generalized `einsum` contraction & `EinsumSpec` parser
//! - Shape/stride & `TensorMeta` inspection
//! - Exact linear algebra (`cholesky`, `lu`, `qr`, `eigh`, `svd`, `solve`, `triangular_solve`,
//!   `inv`, `pinv`, `det`, `slogdet`, `matrix_norm`, `nuclear_norm`, `cond`, `matrix_exp`,
//!   `matrix_sqrt_spd`, `newton_schulz_orthogonalize`)
//! - Krylov iterative solvers (`solve_cg`, `solve_gmres`) & randomized spectral ops
//!   (`randomized_svd`, `hutchinson_trace`), `scaled_mm`, `grouped_mm`
//! - Sparse matrices (`CsrMatrix`, `CooMatrix`, `CscMatrix`, `BsrMatrix`)
//! - Spatial & graph primitives (`knn_search`, `radius_search`, `ball_query`,
//!   `farthest_point_sampling`, `scatter_reduce`, `scatter_softmax`)

mod linalg;
mod sparse_spatial;

pub use linalg::{
    NativeLuResult,
    NativeQrResult,
    NativeEighResult,
    NativeSvdResult,
    NativeMatrixSqrtResult,
    NativeKrylovResult,
    SlogdetResult,
    EinsumSpecInfo,
    ShapeStridesInfo,
    TensorMetaInfo,
    LinalgTelemetryInfo,
    KnnSearchResult,
    RadiusNeighbor,
    tensor_einsum,
    tensor_parse_einsum_spec,
    tensor_contiguous_shape_strides,
    tensor_meta,
    tensor_linalg_telemetry_counters,
    tensor_cholesky,
    tensor_lu,
    tensor_qr,
    tensor_eigh,
    tensor_svd,
    tensor_solve,
    tensor_triangular_solve,
    tensor_inv,
    tensor_pinv,
    tensor_det,
    tensor_slogdet,
    tensor_matrix_norm,
    tensor_nuclear_norm,
    tensor_cond,
    tensor_matrix_exp,
    tensor_matrix_sqrt_spd,
    tensor_newton_schulz_orthogonalize,
    tensor_solve_cg,
    tensor_solve_gmres,
    tensor_randomized_svd,
    tensor_hutchinson_trace,
    tensor_scaled_mm,
    tensor_grouped_mm,
};
pub use sparse_spatial::{
    NativeCsrMatrix,
    NativeCooMatrix,
    NativeCscMatrix,
    NativeBsrMatrix,
    tensor_knn_search,
    tensor_radius_search,
    tensor_ball_query,
    tensor_farthest_point_sampling,
    tensor_scatter_reduce,
    tensor_scatter_softmax,
    TensorBackendCatalog,
    tensor_backend_catalog,
};
