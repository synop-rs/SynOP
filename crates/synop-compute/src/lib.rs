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
pub use ops::{
    adamw_step, add, cast_bf16_to_f32, cast_f32_to_bf16, cross_entropy_fwd_bwd, embedding,
    embedding_bwd, kv_cache_slice, kv_cache_update, matmul, matmul_ex, rmsnorm, rmsnorm_bwd, rope,
    rope_bwd, sdpa, sdpa_bwd, softmax, softmax_bwd, swiglu, swiglu_bwd, transpose_12,
};
pub use tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
