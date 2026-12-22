//! Camera/HashGrid config helpers and 3D Gaussian Splatting C99 ABI.

use core::ptr::NonNull;
use synop_3d::ops::gaussian_splat_rasterize_bwd_tensor as rust_gs_bwd_tensor;
use synop_3d::{
    gaussian_3d_project_splats as rust_project_splats,
    gaussian_splat_rasterize_bwd as rust_gs_bwd_flat, gaussian_splat_rasterize_fwd as rust_gs_fwd,
    CameraIntrinsics, GaussianSplat3dScene, HashGridConfig,
};
use synop_nn::SplitMix64;
use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, SynopStatus,
};
use crate::{cpu_ctx, SynopTensorHandle};

use super::types::{
    SynopCameraIntrinsics, SynopGaussianSplat3dSceneHandle, SynopHashGridConfig,
    SynopProjectedSplatSetHandle, from_rust_camera, from_rust_hash_cfg, read_bg_rgb,
    to_rust_camera, to_rust_hash_cfg, write_f32_buf, write_u32_buf,
};

// ============================================================================
// 1. CameraIntrinsics & HashGridConfig POD Helpers
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_3d_camera_intrinsics_identity(
    width: u32,
    height: u32,
    focal: f32,
    out_cam: *mut SynopCameraIntrinsics,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_cam, "out_cam")?;
        let cam = CameraIntrinsics::identity(width as usize, height as usize, focal);
        *out_ref = from_rust_camera(&cam);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_hash_grid_config_default(
    out_cfg: *mut SynopHashGridConfig,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_cfg, "out_cfg")?;
        *out_ref = from_rust_hash_cfg(&HashGridConfig::default());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_hash_grid_config_out_dim(
    cfg: *const SynopHashGridConfig,
    out_dim: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let c = to_rust_hash_cfg(require_non_null(cfg, "cfg")?);
        let out_ref = require_non_null_mut(out_dim, "out_dim")?;
        *out_ref = c.out_dim() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_hash_grid_config_level_resolutions(
    cfg: *const SynopHashGridConfig,
    out_res: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let c = to_rust_hash_cfg(require_non_null(cfg, "cfg")?);
        let res = c.level_resolutions();
        write_u32_buf(&res, out_res, cap, out_len)
    })
}

// ============================================================================
// 2. 3D Gaussian Splatting (Projection, Rasterization Fwd/Bwd, Scene)
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_gaussian_project_splats(
    means3d: *const f32,
    log_scales: *const f32,
    quats_wxyz: *const f32,
    sh_dc: *const f32,
    opacity_logits: *const f32,
    num_gaussians: usize,
    cam: *const SynopCameraIntrinsics,
    out_handle: *mut *mut SynopProjectedSplatSetHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let m3 = require_slice(means3d, num_gaussians.saturating_mul(3), "means3d")?;
        let ls = require_slice(log_scales, num_gaussians.saturating_mul(3), "log_scales")?;
        let qw = require_slice(quats_wxyz, num_gaussians.saturating_mul(4), "quats_wxyz")?;
        let sh = require_slice(sh_dc, num_gaussians.saturating_mul(3), "sh_dc")?;
        let op = require_slice(opacity_logits, num_gaussians, "opacity_logits")?;
        let cam_r = to_rust_camera(require_non_null(cam, "cam")?);
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let set = rust_project_splats(m3, ls, qw, sh, op, &cam_r);
        *out_slot = SynopProjectedSplatSetHandle::into_raw(set);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_projected_splats_free(handle: *mut SynopProjectedSplatSetHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopProjectedSplatSetHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_3d_projected_splats_count(
    handle: *const SynopProjectedSplatSetHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.indices.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_projected_splats_copy_indices(
    handle: *const SynopProjectedSplatSetHandle,
    out_buf: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let idx: Vec<u32> = h.inner.indices.iter().map(|&i| i as u32).collect();
        write_u32_buf(&idx, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_projected_splats_copy_means2d(
    handle: *const SynopProjectedSplatSetHandle,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_f32_buf(&h.inner.means2d, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_projected_splats_copy_conics(
    handle: *const SynopProjectedSplatSetHandle,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_f32_buf(&h.inner.conics, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_projected_splats_copy_colors(
    handle: *const SynopProjectedSplatSetHandle,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_f32_buf(&h.inner.colors, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_projected_splats_copy_opacities(
    handle: *const SynopProjectedSplatSetHandle,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_f32_buf(&h.inner.opacities, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_projected_splats_copy_depths(
    handle: *const SynopProjectedSplatSetHandle,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_f32_buf(&h.inner.depths, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_gaussian_splat_rasterize_fwd(
    means2d: *const SynopTensorHandle,
    conics: *const SynopTensorHandle,
    colors: *const SynopTensorHandle,
    opacities: *const SynopTensorHandle,
    height: u32,
    width: u32,
    bg_rgb: *const f32,
    out_image: *mut *mut SynopTensorHandle,
    out_transmittance: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hm = require_non_null(means2d, "means2d")?;
        let hc = require_non_null(conics, "conics")?;
        let hcol = require_non_null(colors, "colors")?;
        let ho = require_non_null(opacities, "opacities")?;
        let img_slot = require_non_null_mut(out_image, "out_image")?;
        let tr_slot = require_non_null_mut(out_transmittance, "out_transmittance")?;
        let bg = read_bg_rgb(bg_rgb)?;
        let ctx = cpu_ctx()?;
        let (img, tr) = rust_gs_fwd(
            &ctx,
            hm.as_dense(),
            hc.as_dense(),
            hcol.as_dense(),
            ho.as_dense(),
            bg,
            height as usize,
            width as usize,
        )
        .map_err(map_compute_err)?;
        *img_slot = SynopTensorHandle::into_raw(img);
        *tr_slot = SynopTensorHandle::into_raw(tr);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_gaussian_splat_rasterize_bwd_tensor(
    d_img: *const SynopTensorHandle,
    means2d: *const SynopTensorHandle,
    conics: *const SynopTensorHandle,
    colors: *const SynopTensorHandle,
    opacities: *const SynopTensorHandle,
    height: u32,
    width: u32,
    bg_rgb: *const f32,
    out_d_means2d: *mut *mut SynopTensorHandle,
    out_d_conics: *mut *mut SynopTensorHandle,
    out_d_colors: *mut *mut SynopTensorHandle,
    out_d_opacities: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdi = require_non_null(d_img, "d_img")?;
        let hm = require_non_null(means2d, "means2d")?;
        let hc = require_non_null(conics, "conics")?;
        let hcol = require_non_null(colors, "colors")?;
        let ho = require_non_null(opacities, "opacities")?;
        let dm_slot = require_non_null_mut(out_d_means2d, "out_d_means2d")?;
        let dc_slot = require_non_null_mut(out_d_conics, "out_d_conics")?;
        let dcol_slot = require_non_null_mut(out_d_colors, "out_d_colors")?;
        let dop_slot = require_non_null_mut(out_d_opacities, "out_d_opacities")?;
        let bg = read_bg_rgb(bg_rgb)?;
        let ctx = cpu_ctx()?;
        let (dm, dc, dcol, dop) = rust_gs_bwd_tensor(
            &ctx,
            hdi.as_dense(),
            hm.as_dense(),
            hc.as_dense(),
            hcol.as_dense(),
            ho.as_dense(),
            bg,
            height as usize,
            width as usize,
        )
        .map_err(map_compute_err)?;
        *dm_slot = SynopTensorHandle::into_raw(dm);
        *dc_slot = SynopTensorHandle::into_raw(dc);
        *dcol_slot = SynopTensorHandle::into_raw(dcol);
        *dop_slot = SynopTensorHandle::into_raw(dop);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_gaussian_splat_rasterize_bwd_flat(
    d_img: *const f32,
    means2d: *const f32,
    conics: *const f32,
    colors: *const f32,
    opacities: *const f32,
    num_splats: usize,
    height: u32,
    width: u32,
    bg_rgb: *const f32,
    out_d_means2d: *mut f32,
    out_d_conics: *mut f32,
    out_d_colors: *mut f32,
    out_d_opacities: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = height as usize;
        let w = width as usize;
        let di = require_slice(d_img, h.saturating_mul(w).saturating_mul(3), "d_img")?;
        let m2 = require_slice(means2d, num_splats.saturating_mul(2), "means2d")?;
        let co = require_slice(conics, num_splats.saturating_mul(3), "conics")?;
        let col = require_slice(colors, num_splats.saturating_mul(3), "colors")?;
        let op = require_slice(opacities, num_splats, "opacities")?;
        let dm_dst = require_slice_mut(out_d_means2d, num_splats.saturating_mul(2), "out_d_means2d")?;
        let dc_dst = require_slice_mut(out_d_conics, num_splats.saturating_mul(3), "out_d_conics")?;
        let dcol_dst =
            require_slice_mut(out_d_colors, num_splats.saturating_mul(3), "out_d_colors")?;
        let dop_dst = require_slice_mut(out_d_opacities, num_splats, "out_d_opacities")?;
        let bg = read_bg_rgb(bg_rgb)?;
        let (dm, dc, dcol, dop) = rust_gs_bwd_flat(di, m2, co, col, op, bg, h, w);
        dm_dst.copy_from_slice(&dm);
        dc_dst.copy_from_slice(&dc);
        dcol_dst.copy_from_slice(&dcol);
        dop_dst.copy_from_slice(&dop);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_gs3d_scene_new(
    num_gaussians: u32,
    seed: u64,
    out_handle: *mut *mut SynopGaussianSplat3dSceneHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let scene = GaussianSplat3dScene::new(&ctx, num_gaussians as usize, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopGaussianSplat3dSceneHandle::into_raw(scene);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_gs3d_scene_free(handle: *mut SynopGaussianSplat3dSceneHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopGaussianSplat3dSceneHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_3d_gs3d_scene_num_gaussians(
    handle: *const SynopGaussianSplat3dSceneHandle,
    out_num: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_num, "out_num")?;
        *out = h.inner.num_gaussians;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_gs3d_scene_render_camera(
    handle: *const SynopGaussianSplat3dSceneHandle,
    cam: *const SynopCameraIntrinsics,
    bg_rgb: *const f32,
    out_image: *mut *mut SynopTensorHandle,
    out_transmittance: *mut *mut SynopTensorHandle,
    out_projected: *mut *mut SynopProjectedSplatSetHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let cam_r = to_rust_camera(require_non_null(cam, "cam")?);
        let bg = read_bg_rgb(bg_rgb)?;
        let img_slot = require_non_null_mut(out_image, "out_image")?;
        let tr_slot = require_non_null_mut(out_transmittance, "out_transmittance")?;
        let proj_slot = require_non_null_mut(out_projected, "out_projected")?;
        let ctx = cpu_ctx()?;
        let (img, tr, proj) = h
            .inner
            .render_camera(&ctx, &cam_r, bg)
            .map_err(map_compute_err)?;
        *img_slot = SynopTensorHandle::into_raw(img);
        *tr_slot = SynopTensorHandle::into_raw(tr);
        *proj_slot = SynopProjectedSplatSetHandle::into_raw(proj);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_gs3d_scene_densify_and_prune(
    handle: *mut SynopGaussianSplat3dSceneHandle,
    grad_norms: *const f32,
    len: usize,
    grad_threshold: f32,
    min_opacity: f32,
    out_added: *mut usize,
    out_pruned: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let gn = require_slice(grad_norms, len, "grad_norms")?;
        let added_ref = require_non_null_mut(out_added, "out_added")?;
        let pruned_ref = require_non_null_mut(out_pruned, "out_pruned")?;
        let ctx = cpu_ctx()?;
        let (added, pruned) = h
            .inner
            .densify_and_prune(&ctx, gn, grad_threshold, min_opacity)
            .map_err(map_compute_err)?;
        *added_ref = added;
        *pruned_ref = pruned;
        Ok(())
    })
}
