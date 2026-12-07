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
pub mod specialized_ops;
pub mod tensor;
pub mod universal_ops;

pub use allocator::{CachingAllocator, PooledBuffer};
pub use kernels::universal_cpu::ActivationOp;
pub use ops::{
    adamw_step, add, cast_bf16_to_f32, cast_f32_to_bf16, cross_entropy_fwd_bwd, embedding,
    embedding_bwd, kv_cache_slice, kv_cache_update, l2_norm_sq_f32, matmul, matmul_ex,
    quantized_linear_q4_0, rmsnorm, rmsnorm_bwd, rope, rope_bwd, scale_inplace_f32, sdpa,
    sdpa_bwd, sdpa_cached, softmax, softmax_bwd, swiglu, swiglu_bwd, transpose_12, zero_f32,
};
pub use specialized_ops::{
    VoxelRulebook, conv3d, conv3d_bwd, conv_transpose2d, conv_transpose2d_bwd, ctc_loss_fwd_bwd,
    deform_conv2d, deform_conv2d_bwd, e3_cg_tp, e3_cg_tp_bwd, sparse_conv3d_rulebook,
    sparse_conv3d_rulebook_bwd, spectral_conv1d, spectral_conv1d_bwd, spherical_harmonics_l012,
    ssm_scan, ssm_scan_bwd, triplet_margin_loss_fwd_bwd,
};
pub use tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor, QuantizedTensorQ4_0};
pub use universal_ops::{
    activation, activation_bwd, adaptive_avg_pool2d, adaptive_avg_pool2d_bwd, add_bias, avg_pool2d,
    avg_pool2d_bwd, batchnorm2d, batchnorm2d_bwd, bce_with_logits_fwd_bwd, bias_bwd, conv1d,
    conv1d_bwd, conv2d, conv2d_bwd, dropout, gcn_aggregate, gcn_aggregate_bwd, groupnorm,
    groupnorm_bwd, huber_loss_fwd_bwd, kl_div_fwd_bwd, l1_loss_fwd_bwd, layernorm, layernorm_bwd,
    lif_step, lif_step_bwd, max_pool2d, max_pool2d_bwd, mse_loss_fwd_bwd, mul, sub,
};
