"""SynOP Layer 3 (`synop-3d`): 3D Gaussian Splatting, Instant-NGP NeRF & PointNet++."""

from synop._core import three_d as _three_d

CameraIntrinsics = _three_d.CameraIntrinsics
ProjectedSplatSet = _three_d.ProjectedSplatSet
GaussianSplat3dScene = _three_d.GaussianSplat3dScene
HashGridConfig = _three_d.HashGridConfig
InstantNgpNerfModel = _three_d.InstantNgpNerfModel
PointNet2SetAbstraction = _three_d.PointNet2SetAbstraction
gaussian_3d_project_splats = _three_d.gaussian_3d_project_splats
gaussian_splat_rasterize_fwd = _three_d.gaussian_splat_rasterize_fwd
gaussian_splat_rasterize_bwd = _three_d.gaussian_splat_rasterize_bwd
hash_grid_encode_fwd = _three_d.hash_grid_encode_fwd
hash_grid_encode_bwd = _three_d.hash_grid_encode_bwd
nerf_volume_render_fwd = _three_d.nerf_volume_render_fwd
nerf_volume_render_bwd = _three_d.nerf_volume_render_bwd

__all__ = [
    "CameraIntrinsics",
    "ProjectedSplatSet",
    "GaussianSplat3dScene",
    "HashGridConfig",
    "InstantNgpNerfModel",
    "PointNet2SetAbstraction",
    "gaussian_3d_project_splats",
    "gaussian_splat_rasterize_fwd",
    "gaussian_splat_rasterize_bwd",
    "hash_grid_encode_fwd",
    "hash_grid_encode_bwd",
    "nerf_volume_render_fwd",
    "nerf_volume_render_bwd",
]
