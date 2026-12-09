//! 3D Neural Rendering & Spatial Kernels (`synop-3d::ops`).

pub use synop_compute::domains::rendering::{
    ball_query_gpu, gaussian_3d_project_splats, gaussian_splat_rasterize_bwd,
    gaussian_splat_rasterize_bwd_tensor, gaussian_splat_rasterize_fwd, hash_grid_encode_bwd,
    hash_grid_encode_fwd, nerf_volume_render_bwd, nerf_volume_render_bwd_tensor,
    nerf_volume_render_fwd, nerf_volume_render_fwd_tensor, scatter_sum_gpu, CameraIntrinsics,
    HashGridConfig, ProjectedSplatSet,
};
