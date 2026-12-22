//! Specialized Multi-Core CPU Kernels (Forward + Backward) completing Part 6 (`113`, `116`, `119`, `121`):
//! - `Conv3d` (`[N, C_in, D, H, W]`) & `ConvTranspose2d` (`[N, C_in, H, W] -> [N, C_out, H_out, W_out]`)
//! - `DeformConv2d` (`DCNv2` bilinear sampling + modulation masks with exact `dX/dW/dOffset/dMask`)
//! - `SpectralConv1d` (Fourier Neural Operator with exact Wirtinger complex backward `dX/dW_real/dW_imag`)
//! - `SsmScan` (`Mamba2`-style selective state-space scan with exact reverse-time BPTT adjoint)
//! - `CtcLoss` (pure-Rust FP64 log-space forward-backward DP) & `TripletMarginLoss`

#![forbid(unsafe_code)]

mod conv_deform;
mod geom_sparse_linear;
mod spectral_ssm_ctc;

pub use conv_deform::{
    cpu_conv3d_bwd_f32, cpu_conv3d_fwd_f32, cpu_conv_transpose2d_bwd_f32,
    cpu_conv_transpose2d_fwd_f32, cpu_deform_conv2d_bwd_f32, cpu_deform_conv2d_fwd_f32,
};
pub use geom_sparse_linear::{
    cpu_e3_cg_tp_bwd_f32, cpu_e3_cg_tp_fwd_f32, cpu_linear_attn_recurrence_fwd_f32,
    cpu_sparse_conv3d_bwd_f32, cpu_sparse_conv3d_fwd_f32, cpu_spherical_harmonics_l012_f32,
    cpu_triplet_margin_fwd_bwd_f32,
};
pub use spectral_ssm_ctc::{
    compute_ctc_loss_host, cpu_spectral_conv1d_bwd_f32, cpu_spectral_conv1d_fwd_f32,
    cpu_ssm_scan_bwd_f32, cpu_ssm_scan_fwd_f32,
};
