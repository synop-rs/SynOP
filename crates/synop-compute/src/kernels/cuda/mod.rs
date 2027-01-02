//! Fused NVIDIA CUDA C++ kernels compiled via NVRTC (`libnvrtc.so.12`) for exact target SM
//! + `cuBLASLt` Tensor Core GEMM dispatch.

pub(crate) mod cuda_src;
mod launchers;

pub use launchers::{
    cuda_adamw_step_f32, cuda_add_f32, cuda_add_inplace_f32, cuda_axpy_out_f32,
    cuda_cast_bf16_to_f32, cuda_cast_f32_to_bf16, cuda_check_finite_dense,
    cuda_cross_entropy_fwd_bwd_f32,
    cuda_embedding_bwd_f32, cuda_embedding_f32, cuda_flash_sdpa_bwd_bf16, cuda_flash_sdpa_bwd_f32,
    cuda_flash_sdpa_f32_strided, cuda_kv_cache_slice_f32, cuda_kv_cache_update_f32,
    cuda_l2_norm_sq_f32, cuda_matmul_f32, cuda_matmul_general, cuda_qkv_split_transpose,
    cuda_quantized_linear_q4_0,
    cuda_rk4_combine_inplace_f32, cuda_rmsnorm_bwd_f32, cuda_rmsnorm_f32, cuda_rope_bwd_f32,
    cuda_rope_f32, cuda_scale_f32, cuda_scale_inplace_f32, cuda_softmax_bwd_f32,
    cuda_softmax_f32, cuda_swiglu_bwd_f32, cuda_swiglu_f32, cuda_transpose_12_f32, cuda_zero_f32,
};
