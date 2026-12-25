//! # `synop-3d`
//!
//! SynOP 3D & Neural Rendering Ecosystem (zero external crates):
//! - [`ops`]: 3DGS EWA projection & rasterizer fwd/bwd, Instant-NGP HashGrid fwd/bwd, NeRF volume render fwd/bwd
//! - [`gs3d`]: `GaussianSplat3dScene`
//! - [`nerf`]: `InstantNgpNerfModel`
//! - [`pointnet`]: `PointNet2SetAbstraction`

#![forbid(unsafe_code)]

pub mod gs3d;
pub mod nerf;
pub mod ops;
pub mod pointnet;

pub use gs3d::GaussianSplat3dScene;
pub use nerf::InstantNgpNerfModel;
pub use ops::{
    gaussian_3d_project_splats, gaussian_splat_rasterize_bwd, gaussian_splat_rasterize_fwd,
    hash_grid_encode_bwd, hash_grid_encode_fwd, nerf_volume_render_bwd, nerf_volume_render_fwd,
    CameraIntrinsics, HashGridConfig, ProjectedSplatSet,
};
pub use pointnet::PointNet2SetAbstraction;

/// Single crate-internal scalar sigmoid shared by 3DGS opacity and NeRF RGB decoding.
#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
