//! # `synop-compute`
//!
//! SynOP v1.3 L1 Compute Engine:
//! - [`allocator`]: Device-agnostic power-of-two `CachingAllocator` + RAII `PooledBuffer`
//! - [`tensor`]: `ComputeContext` (stream + caching allocator + cached `CudaBlasService` + NVRTC cache) & `DenseTensor`
//! - [`kernels`]: Multi-core AVX2+FMA CPU kernels & fused CUDA NVRTC / `cuBLASLt` GPU kernels
//! - [`ops`]: `synop-opschema`-validated `rmsnorm`, `rope`, `softmax`, `swiglu`, `add`, `matmul`, `sdpa`

pub mod allocator;
pub mod kernels;
pub mod ops;
pub mod tensor;

pub use allocator::{CachingAllocator, PooledBuffer};
pub use ops::{add, matmul, rmsnorm, rope, sdpa, softmax, swiglu, transpose_12};
pub use tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
