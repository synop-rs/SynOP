//! Shared CUDA device/PTX helpers concatenated into NVRTC kernel sources
//! to avoid duplicating warp reductions, BF16/F16/FP8/NVFP4 conversions,
//! and Ampere/Ada/Blackwell Tensor Core (`mma.sync`, `ldmatrix`, `cp.async`) wrappers.

/// Common warp reductions + BF16/F16/FP8/NVFP4 conversions + Tensor Core PTX helpers.
pub const CUDA_COMMON_PTX_HELPERS: &str = include_str!("shaders/common_ptx.cuh");
