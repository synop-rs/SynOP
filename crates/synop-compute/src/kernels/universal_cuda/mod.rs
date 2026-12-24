//! Universal CUDA NVRTC Kernels (Forward + Backward) matching `universal_cpu.rs` bit-for-bit
//! on NVIDIA GPUs (RTX 6000 Ada SM 8.9+), with zero host fallbacks.

mod cuda_src;
mod launchers;

pub use launchers::{
    cuda_activation_bwd_f32, cuda_activation_fwd_bf16_vec8, cuda_activation_fwd_f32,
    cuda_add_bias_f32, cuda_avg_pool2d_bwd_f32,
    cuda_avg_pool2d_fwd_f32, cuda_batchnorm2d_bwd_f32, cuda_batchnorm2d_fwd_f32,
    cuda_bias_bwd_f32, cuda_conv2d_bwd_f32, cuda_conv2d_fwd_f32, cuda_dropout_f32,
    cuda_gcn_agg_f32, cuda_groupnorm_bwd_f32, cuda_groupnorm_fwd_f32, cuda_layernorm_bwd_f32,
    cuda_layernorm_fwd_f32, cuda_lif_step_bwd_f32, cuda_lif_step_fwd_f32, cuda_loss_fwd_bwd_f32,
    cuda_max_pool2d_bwd_f32, cuda_max_pool2d_fwd_f32, cuda_mul_f32, cuda_sub_f32,
};
