/* Pure ISO C99 ABI subheader for SynOP Layer 3 3D & Neural Rendering Ecosystem
 * (`synop-3d`, 13/13 `pub use` parity).
 * Included inside `synop_c.h` after `SynopStatus` and `SynopTensorHandle` (or standalone).
 * Passes `gcc -std=c99 -Wall -Wextra -Werror -pedantic` and
 * `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti`. */
#ifndef SYNOP_C_THREE_D_H_
#define SYNOP_C_THREE_D_H_

#ifndef SYNOP_C_H_
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "synop_c.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque 8-byte RAII handles owned by Rust (`libsynop_ffi`). */
typedef struct SynopProjectedSplatSetHandle SynopProjectedSplatSetHandle;
typedef struct SynopGaussianSplat3dSceneHandle SynopGaussianSplat3dSceneHandle;
typedef struct SynopInstantNgpNerfModelHandle SynopInstantNgpNerfModelHandle;
typedef struct SynopPointNet2SetAbstractionHandle SynopPointNet2SetAbstractionHandle;

/* Fixed-layout POD structs matching `crates/synop-ffi/src/three_d.rs` `#[repr(C)]` exact sizes. */

typedef struct SynopCameraIntrinsics {
    uint32_t width;
    uint32_t height;
    float fx;
    float fy;
    float cx;
    float cy;
    float view_r[9];
    float view_t[3];
} SynopCameraIntrinsics;
SYNOP_STATIC_ASSERT(sizeof(SynopCameraIntrinsics) == 72, "SynopCameraIntrinsics size");

typedef struct SynopHashGridConfig {
    uint32_t num_levels;
    uint32_t table_size;
    uint32_t feat_dim;
    uint32_t base_resolution;
    float per_level_scale;
} SynopHashGridConfig;
SYNOP_STATIC_ASSERT(sizeof(SynopHashGridConfig) == 20, "SynopHashGridConfig size");

typedef struct SynopThreeDCatalog {
    uint32_t pub_use_symbol_count;
    uint32_t op_fn_count;
    uint32_t struct_count;
    uint32_t camera_intrinsics_bytes;
    uint32_t hash_grid_config_bytes;
    uint32_t projected_splat_set_bytes;
    uint32_t gs3d_scene_bytes;
    uint32_t nerf_model_bytes;
    uint32_t pointnet2_bytes;
    uint32_t default_hash_grid_levels;
    uint32_t default_hash_grid_out_dim;
} SynopThreeDCatalog;
SYNOP_STATIC_ASSERT(sizeof(SynopThreeDCatalog) == 44, "SynopThreeDCatalog size");

/* 1. CameraIntrinsics & HashGridConfig POD Helpers */
SynopStatus synop_3d_camera_intrinsics_identity(
    uint32_t width,
    uint32_t height,
    float focal,
    SynopCameraIntrinsics* out_cam
);
SynopStatus synop_3d_hash_grid_config_default(SynopHashGridConfig* out_cfg);
SynopStatus synop_3d_hash_grid_config_out_dim(
    const SynopHashGridConfig* cfg,
    uint32_t* out_dim
);
SynopStatus synop_3d_hash_grid_config_level_resolutions(
    const SynopHashGridConfig* cfg,
    uint32_t* out_res,
    size_t cap,
    size_t* out_len
);

/* 2. 3D Gaussian Splatting (3DGS) */
SynopStatus synop_3d_gaussian_project_splats(
    const float* means3d,
    const float* log_scales,
    const float* quats_wxyz,
    const float* sh_dc,
    const float* opacity_logits,
    size_t num_gaussians,
    const SynopCameraIntrinsics* cam,
    SynopProjectedSplatSetHandle** out_handle
);
void synop_3d_projected_splats_free(SynopProjectedSplatSetHandle* handle);
SynopStatus synop_3d_projected_splats_count(
    const SynopProjectedSplatSetHandle* handle,
    size_t* out_count
);
SynopStatus synop_3d_projected_splats_copy_indices(
    const SynopProjectedSplatSetHandle* handle,
    uint32_t* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_3d_projected_splats_copy_means2d(
    const SynopProjectedSplatSetHandle* handle,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_3d_projected_splats_copy_conics(
    const SynopProjectedSplatSetHandle* handle,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_3d_projected_splats_copy_colors(
    const SynopProjectedSplatSetHandle* handle,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_3d_projected_splats_copy_opacities(
    const SynopProjectedSplatSetHandle* handle,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_3d_projected_splats_copy_depths(
    const SynopProjectedSplatSetHandle* handle,
    float* out_buf,
    size_t cap,
    size_t* out_len
);
SynopStatus synop_3d_gaussian_splat_rasterize_fwd(
    const SynopTensorHandle* means2d,
    const SynopTensorHandle* conics,
    const SynopTensorHandle* colors,
    const SynopTensorHandle* opacities,
    uint32_t height,
    uint32_t width,
    const float* bg_rgb,
    SynopTensorHandle** out_image,
    SynopTensorHandle** out_transmittance
);
SynopStatus synop_3d_gaussian_splat_rasterize_bwd_tensor(
    const SynopTensorHandle* d_img,
    const SynopTensorHandle* means2d,
    const SynopTensorHandle* conics,
    const SynopTensorHandle* colors,
    const SynopTensorHandle* opacities,
    uint32_t height,
    uint32_t width,
    const float* bg_rgb,
    SynopTensorHandle** out_d_means2d,
    SynopTensorHandle** out_d_conics,
    SynopTensorHandle** out_d_colors,
    SynopTensorHandle** out_d_opacities
);
SynopStatus synop_3d_gaussian_splat_rasterize_bwd_flat(
    const float* d_img,
    const float* means2d,
    const float* conics,
    const float* colors,
    const float* opacities,
    size_t num_splats,
    uint32_t height,
    uint32_t width,
    const float* bg_rgb,
    float* out_d_means2d,
    float* out_d_conics,
    float* out_d_colors,
    float* out_d_opacities
);

SynopStatus synop_3d_gs3d_scene_new(
    uint32_t num_gaussians,
    uint64_t seed,
    SynopGaussianSplat3dSceneHandle** out_handle
);
void synop_3d_gs3d_scene_free(SynopGaussianSplat3dSceneHandle* handle);
SynopStatus synop_3d_gs3d_scene_num_gaussians(
    const SynopGaussianSplat3dSceneHandle* handle,
    size_t* out_num
);
SynopStatus synop_3d_gs3d_scene_render_camera(
    const SynopGaussianSplat3dSceneHandle* handle,
    const SynopCameraIntrinsics* cam,
    const float* bg_rgb,
    SynopTensorHandle** out_image,
    SynopTensorHandle** out_transmittance,
    SynopProjectedSplatSetHandle** out_projected
);
SynopStatus synop_3d_gs3d_scene_densify_and_prune(
    SynopGaussianSplat3dSceneHandle* handle,
    const float* grad_norms,
    size_t len,
    float grad_threshold,
    float min_opacity,
    size_t* out_added,
    size_t* out_pruned
);

/* 3. Instant-NGP HashGrid & NeRF Volume Rendering */
SynopStatus synop_3d_hash_grid_encode_fwd(
    const SynopTensorHandle* coords,
    const SynopTensorHandle* table,
    const SynopHashGridConfig* cfg,
    SynopTensorHandle** out_handle
);
SynopStatus synop_3d_hash_grid_encode_bwd(
    const SynopTensorHandle* coords,
    const SynopTensorHandle* d_out,
    const SynopHashGridConfig* cfg,
    SynopTensorHandle** out_handle
);
SynopStatus synop_3d_nerf_volume_render_fwd_tensor(
    const SynopTensorHandle* sigmas,
    const SynopTensorHandle* rgbs,
    const SynopTensorHandle* deltas,
    const SynopTensorHandle* z_vals,
    uint32_t n_rays,
    uint32_t n_samples,
    const float* bg_rgb,
    SynopTensorHandle** out_rgb,
    SynopTensorHandle** out_depth,
    SynopTensorHandle** out_acc,
    SynopTensorHandle** out_weights
);
SynopStatus synop_3d_nerf_volume_render_fwd_flat(
    const float* sigmas,
    const float* rgbs,
    const float* deltas,
    const float* z_vals,
    uint32_t n_rays,
    uint32_t n_samples,
    const float* bg_rgb,
    float* out_rgb,
    float* out_depth,
    float* out_acc,
    float* out_weights
);
SynopStatus synop_3d_nerf_volume_render_bwd_flat(
    const float* d_rgb,
    const float* sigmas,
    const float* rgbs,
    const float* deltas,
    uint32_t n_rays,
    uint32_t n_samples,
    const float* bg_rgb,
    float* out_d_sigmas,
    float* out_d_rgbs
);
SynopStatus synop_3d_nerf_volume_render_bwd_tensor(
    const SynopTensorHandle* d_rgb,
    const SynopTensorHandle* sigmas,
    const SynopTensorHandle* rgbs,
    const SynopTensorHandle* deltas,
    uint32_t n_rays,
    uint32_t n_samples,
    const float* bg_rgb,
    SynopTensorHandle** out_d_sigmas,
    SynopTensorHandle** out_d_rgbs
);

SynopStatus synop_3d_nerf_model_new(
    const SynopHashGridConfig* cfg,
    uint32_t hidden_dim,
    uint64_t seed,
    SynopInstantNgpNerfModelHandle** out_handle
);
void synop_3d_nerf_model_free(SynopInstantNgpNerfModelHandle* handle);
SynopStatus synop_3d_nerf_model_query_points(
    const SynopInstantNgpNerfModelHandle* handle,
    const SynopTensorHandle* coords,
    float* out_sigmas,
    size_t sigmas_cap,
    float* out_rgbs,
    size_t rgbs_cap,
    size_t* out_num_points
);
SynopStatus synop_3d_nerf_model_render_rays(
    const SynopInstantNgpNerfModelHandle* handle,
    const SynopTensorHandle* coords,
    const float* deltas,
    const float* z_vals,
    uint32_t n_rays,
    uint32_t n_samples,
    const float* bg_rgb,
    SynopTensorHandle** out_rgb,
    SynopTensorHandle** out_depth,
    SynopTensorHandle** out_acc
);

/* 4. PointNet++ 3D Point-Cloud Set Abstraction */
SynopStatus synop_3d_pointnet2_new(
    uint32_t num_centroids,
    float radius,
    uint32_t max_samples,
    uint32_t coord_dim,
    uint32_t in_feat_dim,
    uint32_t hidden_dim,
    uint32_t out_dim,
    uint64_t seed,
    SynopPointNet2SetAbstractionHandle** out_handle
);
void synop_3d_pointnet2_free(SynopPointNet2SetAbstractionHandle* handle);
SynopStatus synop_3d_pointnet2_num_centroids(
    const SynopPointNet2SetAbstractionHandle* handle,
    size_t* out_num_centroids
);
SynopStatus synop_3d_pointnet2_forward(
    const SynopPointNet2SetAbstractionHandle* handle,
    const SynopTensorHandle* coords,
    const SynopTensorHandle* features_opt,
    SynopTensorHandle** out_centroid_coords,
    SynopTensorHandle** out_pooled_features,
    uint32_t* out_centroid_indices,
    size_t indices_cap,
    size_t* out_num_centroids
);

/* 5. Full 13-Symbol 3D Catalog */
SynopStatus synop_3d_catalog(SynopThreeDCatalog* out);

#ifdef __cplusplus
}
#endif

#endif /* SYNOP_C_THREE_D_H_ */
