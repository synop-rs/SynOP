//! # `synop-tensor` (Layer 2: Standalone Matrix, Einsum, ScaledBlas/GroupedMM, Exact/Iterative/Randomized
//! Linear Algebra, Sparse CSR/COO & Spatial kNN — Zero-NN-Dep, Classes `092`–`105`).

pub mod blas_einsum;
pub mod linalg;
pub mod meta;
pub mod sparse_spatial;

pub use blas_einsum::{einsum, grouped_mm, scaled_mm, EinsumSpec};
pub use linalg::{
    cusolver_svd_calls, gpu_krylov_kernel_launches, CudaSolverHandle, CusolverDnVTable,
    DenseLinearOperator, EighResult, ExactDecompositionEngine, KrylovIterativeSolver,
    LinearOperator, LuResult, QrResult, RandomizedSpectralEngine, SvdResult,
};
pub use meta::{InlineShapeStrides, Tensor, TensorError, TensorMeta, TensorResult};
pub use sparse_spatial::{knn_search, radius_search, CooMatrix, CsrMatrix, KnnResult};
