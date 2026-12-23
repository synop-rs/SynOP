//! # `synop-tensor` (Layer 2: Standalone Matrix, Einsum, ScaledBlas/GroupedMM, Exact/Iterative/Randomized
//! Linear Algebra, Sparse CSR/COO & Spatial kNN — Zero-NN-Dep, Classes `092`–`105`).

pub mod blas_einsum;
pub mod linalg;
pub mod meta;
pub mod sparse_spatial;
pub mod taxonomy;

pub use blas_einsum::{einsum, grouped_mm, scaled_mm, EinsumSpec};
pub use linalg::{
    cusolver_handle_creates, cusolver_svd_calls, gpu_krylov_kernel_launches, CpuLinalgBackend,
    CudaLinalgBackend, CudaSolverHandle, CusolverDnVTable, DenseLinearOperator, EighResult,
    ExactDecompositionEngine, KrylovIterativeSolver, LinalgBackend, LinalgBackendRegistry,
    LinearOperator, LuResult, QrResult, RandomizedSpectralEngine, SvdResult,
};
pub use meta::{InlineShapeStrides, Tensor, TensorError, TensorMeta, TensorResult};
pub use sparse_spatial::{
    ball_query, farthest_point_sampling, knn_search, radius_search, scatter_reduce,
    scatter_softmax, scatter_softmax_gpu, BsrMatrix, CooMatrix, CpuSparseSpatialBackend, CscMatrix,
    CsrDeviceBuffers, CsrMatrix, CudaSparseSpatialBackend, KnnResult, ScatterReduceOp,
    SparseSpatialBackend, SparseSpatialBackendRegistry,
};
pub use taxonomy::{
    SparseLayout, TensorDescriptor, TensorType, UnifiedTensor, build_tensor_meta,
};
