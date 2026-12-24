//! Specialized CUDA NVRTC Kernels (Forward + Backward) matching `specialized_cpu.rs`
//! on NVIDIA GPUs (RTX 6000 Ada SM 8.9+):
//! - `Conv3d`, `ConvTranspose2d`, `DeformConv2d` (DCNv2 4-way backward),
//! - `SpectralConv1d` (FNO RFFT/IRFFT + Wirtinger adjoint),
//! - `SsmScan` (`Mamba2`-style selective scan forward + reverse-time BPTT adjoint),
//! - `TripletMarginLoss`.

mod conv_bwd_gemm;
mod conv_implicit_gemm;
mod cuda_src;
mod launchers_conv_spectral;
mod launchers_ssm_geom;

pub use launchers_conv_spectral::{
    cuda_conv3d_bwd_f32, cuda_conv3d_fwd_f32, cuda_conv_transpose2d_bwd_f32,
    cuda_conv_transpose2d_fwd_f32, cuda_deform_conv2d_bwd_f32, cuda_deform_conv2d_fwd_f32,
    cuda_spectral_conv1d_bwd_f32, cuda_spectral_conv1d_fwd_f32,
};
pub use launchers_ssm_geom::{
    cuda_e3_cg_tp_bwd_f32, cuda_e3_cg_tp_fwd_f32, cuda_linear_attn_recurrence_fwd_f32,
    cuda_sparse_conv3d_bwd_f32, cuda_sparse_conv3d_fwd_f32, cuda_spherical_harmonics_l012_f32,
    cuda_ssm_scan_bwd_f32, cuda_ssm_scan_fwd_f32, cuda_triplet_margin_fwd_bwd_f32,
};
