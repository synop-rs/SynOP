//! Class `103` — Sparse Matrices (`CooMatrix`, device-resident `CsrMatrix`, `spmv`, `spmm`, `sddmm`,
//! `impl LinearOperator`), Open Layer 2 [`SparseSpatialBackend`] SPI + [`SparseSpatialBackendRegistry`],
//! and Exact FP32 Spatial `knn_search` / `radius_search` (GATE-07 FP32 Coordinate Enforcement).
//!
//! Zero hardcoded `ctx.cuda_device()` branches in public ops; all GPU kernels compile & cache through
//! Layer 1 `ComputeContext::get_or_compile_source`, and `CsrMatrix` caches its device buffers once per
//! `DeviceHandle` (eliminating per-iteration H2D uploads in Sparse-CG & GNNs!).

mod backend;
mod sparse;
mod spatial;

pub use backend::{
    CpuSparseSpatialBackend, CudaSparseSpatialBackend, SparseSpatialBackend,
    SparseSpatialBackendRegistry,
};
pub use sparse::{BsrMatrix, CooMatrix, CscMatrix, CsrDeviceBuffers, CsrMatrix};
pub use spatial::{
    ball_query, farthest_point_sampling, knn_search, radius_search, scatter_reduce,
    scatter_softmax, scatter_softmax_gpu, KnnResult, ScatterReduceOp,
};
