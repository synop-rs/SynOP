//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3 3D & Neural Rendering Ecosystem
//! (`synop-3d`, 13/13 `pub use` parity).
//!
//! Exposes 3D Gaussian Splatting (EWA projection, rasterize fwd/bwd tensor & flat,
//! `GaussianSplat3dScene` with render & densify/prune), Instant-NGP Multi-Resolution HashGrid
//! (`HashGridConfig`, `hash_grid_encode_fwd/bwd`), NeRF volume rendering (fwd/bwd tensor & flat,
//! `InstantNgpNerfModel`), and `PointNet2SetAbstraction` (FPS + BallQuery + MLP + MaxPool).

mod types;
mod gaussian;
mod nerf_pointnet;

pub use types::{
    SynopCameraIntrinsics, SynopHashGridConfig, SynopThreeDCatalog, SynopProjectedSplatSetHandle,
    SynopGaussianSplat3dSceneHandle, SynopInstantNgpNerfModelHandle,
    SynopPointNet2SetAbstractionHandle,
};
pub use gaussian::{
    synop_3d_camera_intrinsics_identity, synop_3d_hash_grid_config_default,
    synop_3d_hash_grid_config_out_dim, synop_3d_hash_grid_config_level_resolutions,
    synop_3d_gaussian_project_splats, synop_3d_projected_splats_free,
    synop_3d_projected_splats_count, synop_3d_projected_splats_copy_indices,
    synop_3d_projected_splats_copy_means2d, synop_3d_projected_splats_copy_conics,
    synop_3d_projected_splats_copy_colors, synop_3d_projected_splats_copy_opacities,
    synop_3d_projected_splats_copy_depths, synop_3d_gaussian_splat_rasterize_fwd,
    synop_3d_gaussian_splat_rasterize_bwd_tensor, synop_3d_gaussian_splat_rasterize_bwd_flat,
    synop_3d_gs3d_scene_new, synop_3d_gs3d_scene_free, synop_3d_gs3d_scene_num_gaussians,
    synop_3d_gs3d_scene_render_camera, synop_3d_gs3d_scene_densify_and_prune,
};
pub use nerf_pointnet::{
    synop_3d_hash_grid_encode_fwd, synop_3d_hash_grid_encode_bwd,
    synop_3d_nerf_volume_render_fwd_tensor, synop_3d_nerf_volume_render_fwd_flat,
    synop_3d_nerf_volume_render_bwd_flat, synop_3d_nerf_volume_render_bwd_tensor,
    synop_3d_nerf_model_new, synop_3d_nerf_model_free, synop_3d_nerf_model_query_points,
    synop_3d_nerf_model_render_rays, synop_3d_pointnet2_new, synop_3d_pointnet2_free,
    synop_3d_pointnet2_num_centroids, synop_3d_pointnet2_forward, synop_3d_catalog,
};
