//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3 3D & Neural Rendering Ecosystem
//! (`synop-3d`, 13/13 `pub use` parity).
//!
//! Exposes 3D Gaussian Splatting (EWA projection, rasterize fwd/bwd tensor & flat,
//! `GaussianSplat3dScene` with render & densify/prune), Instant-NGP Multi-Resolution HashGrid
//! (`HashGridConfig`, `hash_grid_encode_fwd/bwd`), NeRF volume rendering (fwd/bwd tensor & flat,
//! `InstantNgpNerfModel`), and `PointNet2SetAbstraction` (FPS + BallQuery + MLP + MaxPool).

use core::ptr::NonNull;

use synop_3d::ops::{
    gaussian_splat_rasterize_bwd_tensor as rust_gs_bwd_tensor,
    nerf_volume_render_bwd_tensor as rust_nerf_bwd_tensor,
    nerf_volume_render_fwd_tensor as rust_nerf_fwd_tensor,
};
use synop_3d::{
    gaussian_3d_project_splats as rust_project_splats,
    gaussian_splat_rasterize_bwd as rust_gs_bwd_flat,
    gaussian_splat_rasterize_fwd as rust_gs_fwd, hash_grid_encode_bwd as rust_hash_bwd,
    hash_grid_encode_fwd as rust_hash_fwd, nerf_volume_render_bwd as rust_nerf_bwd_flat,
    nerf_volume_render_fwd as rust_nerf_fwd_flat, CameraIntrinsics, GaussianSplat3dScene,
    HashGridConfig, InstantNgpNerfModel, PointNet2SetAbstraction, ProjectedSplatSet,
};
use synop_nn::SplitMix64;

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD pinhole camera intrinsics & extrinsics (`72` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopCameraIntrinsics {
    pub width: u32,
    pub height: u32,
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub view_r: [f32; 9],
    pub view_t: [f32; 3],
}

/// C99 POD Instant-NGP multi-resolution hash grid configuration (`20` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopHashGridConfig {
    pub num_levels: u32,
    pub table_size: u32,
    pub feat_dim: u32,
    pub base_resolution: u32,
    pub per_level_scale: f32,
}

/// C99 POD 3D catalog anchoring all 13 `synop-3d` `pub use` symbols (`44` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopThreeDCatalog {
    pub pub_use_symbol_count: u32,
    pub op_fn_count: u32,
    pub struct_count: u32,
    pub camera_intrinsics_bytes: u32,
    pub hash_grid_config_bytes: u32,
    pub projected_splat_set_bytes: u32,
    pub gs3d_scene_bytes: u32,
    pub nerf_model_bytes: u32,
    pub pointnet2_bytes: u32,
    pub default_hash_grid_levels: u32,
    pub default_hash_grid_out_dim: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopCameraIntrinsics>() == 72);
    assert!(!core::mem::needs_drop::<SynopCameraIntrinsics>());
    assert!(core::mem::size_of::<SynopHashGridConfig>() == 20);
    assert!(!core::mem::needs_drop::<SynopHashGridConfig>());
    assert!(core::mem::size_of::<SynopThreeDCatalog>() == 44);
    assert!(!core::mem::needs_drop::<SynopThreeDCatalog>());
};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn to_rust_camera(c: &SynopCameraIntrinsics) -> CameraIntrinsics {
    CameraIntrinsics {
        width: c.width as usize,
        height: c.height as usize,
        fx: c.fx,
        fy: c.fy,
        cx: c.cx,
        cy: c.cy,
        view_r: c.view_r,
        view_t: c.view_t,
    }
}

#[inline]
fn from_rust_camera(c: &CameraIntrinsics) -> SynopCameraIntrinsics {
    SynopCameraIntrinsics {
        width: c.width as u32,
        height: c.height as u32,
        fx: c.fx,
        fy: c.fy,
        cx: c.cx,
        cy: c.cy,
        view_r: c.view_r,
        view_t: c.view_t,
    }
}

#[inline]
fn to_rust_hash_cfg(c: &SynopHashGridConfig) -> HashGridConfig {
    HashGridConfig {
        num_levels: c.num_levels as usize,
        table_size: c.table_size as usize,
        feat_dim: c.feat_dim as usize,
        base_resolution: c.base_resolution,
        per_level_scale: c.per_level_scale,
    }
}

#[inline]
fn from_rust_hash_cfg(c: &HashGridConfig) -> SynopHashGridConfig {
    SynopHashGridConfig {
        num_levels: c.num_levels as u32,
        table_size: c.table_size as u32,
        feat_dim: c.feat_dim as u32,
        base_resolution: c.base_resolution,
        per_level_scale: c.per_level_scale,
    }
}

#[inline]
fn read_bg_rgb(bg_rgb: *const f32) -> FfiResult<[f32; 3]> {
    if bg_rgb.is_null() {
        return Ok([0.0, 0.0, 0.0]);
    }
    let s = require_slice(bg_rgb, 3, "bg_rgb")?;
    Ok([s[0], s[1], s[2]])
}

#[inline]
fn write_f32_buf(src: &[f32], out_buf: *mut f32, cap: usize, out_len: *mut usize) -> FfiResult<()> {
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = src.len();
        }
    }
    if out_buf.is_null() && cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf, cap, "out_buf")?;
    if cap < src.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf capacity {cap} < required {}", src.len()),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

#[inline]
fn write_u32_buf(src: &[u32], out_buf: *mut u32, cap: usize, out_len: *mut usize) -> FfiResult<()> {
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = src.len();
        }
    }
    if out_buf.is_null() && cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf, cap, "out_buf")?;
    if cap < src.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf capacity {cap} < required {}", src.len()),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

// ============================================================================
// Opaque 8-Byte RAII Handles (4 Handles)
// ============================================================================

/// Opaque 8-byte C handle owning a `synop_3d::ProjectedSplatSet`.
pub struct SynopProjectedSplatSetHandle {
    inner: ProjectedSplatSet,
}
impl SynopProjectedSplatSetHandle {
    fn into_raw(inner: ProjectedSplatSet) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_3d::GaussianSplat3dScene`.
pub struct SynopGaussianSplat3dSceneHandle {
    inner: GaussianSplat3dScene,
}
impl SynopGaussianSplat3dSceneHandle {
    fn into_raw(inner: GaussianSplat3dScene) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_3d::InstantNgpNerfModel`.
pub struct SynopInstantNgpNerfModelHandle {
    inner: InstantNgpNerfModel,
}
impl SynopInstantNgpNerfModelHandle {
    fn into_raw(inner: InstantNgpNerfModel) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_3d::PointNet2SetAbstraction`.
pub struct SynopPointNet2SetAbstractionHandle {
    inner: PointNet2SetAbstraction,
}
impl SynopPointNet2SetAbstractionHandle {
    fn into_raw(inner: PointNet2SetAbstraction) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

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

// ============================================================================
// 3. Instant-NGP HashGrid & NeRF Volume Rendering
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_3d_hash_grid_encode_fwd(
    coords: *const SynopTensorHandle,
    table: *const SynopTensorHandle,
    cfg: *const SynopHashGridConfig,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hc = require_non_null(coords, "coords")?;
        let ht = require_non_null(table, "table")?;
        let c = to_rust_hash_cfg(require_non_null(cfg, "cfg")?);
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_hash_fwd(&ctx, hc.as_dense(), ht.as_dense(), c).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_hash_grid_encode_bwd(
    coords: *const SynopTensorHandle,
    d_out: *const SynopTensorHandle,
    cfg: *const SynopHashGridConfig,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hc = require_non_null(coords, "coords")?;
        let hd = require_non_null(d_out, "d_out")?;
        let c = to_rust_hash_cfg(require_non_null(cfg, "cfg")?);
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_hash_bwd(&ctx, hc.as_dense(), hd.as_dense(), c).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_nerf_volume_render_fwd_tensor(
    sigmas: *const SynopTensorHandle,
    rgbs: *const SynopTensorHandle,
    deltas: *const SynopTensorHandle,
    z_vals: *const SynopTensorHandle,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: *const f32,
    out_rgb: *mut *mut SynopTensorHandle,
    out_depth: *mut *mut SynopTensorHandle,
    out_acc: *mut *mut SynopTensorHandle,
    out_weights: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hs = require_non_null(sigmas, "sigmas")?;
        let hr = require_non_null(rgbs, "rgbs")?;
        let hd = require_non_null(deltas, "deltas")?;
        let hz = require_non_null(z_vals, "z_vals")?;
        let rgb_slot = require_non_null_mut(out_rgb, "out_rgb")?;
        let depth_slot = require_non_null_mut(out_depth, "out_depth")?;
        let acc_slot = require_non_null_mut(out_acc, "out_acc")?;
        let w_slot = require_non_null_mut(out_weights, "out_weights")?;
        let bg = read_bg_rgb(bg_rgb)?;
        let ctx = cpu_ctx()?;
        let (rgb, depth, acc, weights) = rust_nerf_fwd_tensor(
            &ctx,
            hs.as_dense(),
            hr.as_dense(),
            hd.as_dense(),
            hz.as_dense(),
            n_rays as usize,
            n_samples as usize,
            bg,
        )
        .map_err(map_compute_err)?;
        *rgb_slot = SynopTensorHandle::into_raw(rgb);
        *depth_slot = SynopTensorHandle::into_raw(depth);
        *acc_slot = SynopTensorHandle::into_raw(acc);
        *w_slot = SynopTensorHandle::into_raw(weights);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_nerf_volume_render_fwd_flat(
    sigmas: *const f32,
    rgbs: *const f32,
    deltas: *const f32,
    z_vals: *const f32,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: *const f32,
    out_rgb: *mut f32,
    out_depth: *mut f32,
    out_acc: *mut f32,
    out_weights: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let nr = n_rays as usize;
        let ns = n_samples as usize;
        let total = nr.saturating_mul(ns);
        let s = require_slice(sigmas, total, "sigmas")?;
        let r = require_slice(rgbs, total.saturating_mul(3), "rgbs")?;
        let d = require_slice(deltas, total, "deltas")?;
        let z = require_slice(z_vals, total, "z_vals")?;
        let rgb_dst = require_slice_mut(out_rgb, nr.saturating_mul(3), "out_rgb")?;
        let depth_dst = require_slice_mut(out_depth, nr, "out_depth")?;
        let acc_dst = require_slice_mut(out_acc, nr, "out_acc")?;
        let w_dst = require_slice_mut(out_weights, total, "out_weights")?;
        let bg = read_bg_rgb(bg_rgb)?;
        let (rgb, depth, acc, weights) = rust_nerf_fwd_flat(s, r, d, z, nr, ns, bg);
        rgb_dst.copy_from_slice(&rgb);
        depth_dst.copy_from_slice(&depth);
        acc_dst.copy_from_slice(&acc);
        w_dst.copy_from_slice(&weights);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_nerf_volume_render_bwd_flat(
    d_rgb: *const f32,
    sigmas: *const f32,
    rgbs: *const f32,
    deltas: *const f32,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: *const f32,
    out_d_sigmas: *mut f32,
    out_d_rgbs: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let nr = n_rays as usize;
        let ns = n_samples as usize;
        let total = nr.saturating_mul(ns);
        let dr = require_slice(d_rgb, nr.saturating_mul(3), "d_rgb")?;
        let s = require_slice(sigmas, total, "sigmas")?;
        let r = require_slice(rgbs, total.saturating_mul(3), "rgbs")?;
        let d = require_slice(deltas, total, "deltas")?;
        let ds_dst = require_slice_mut(out_d_sigmas, total, "out_d_sigmas")?;
        let dr_dst = require_slice_mut(out_d_rgbs, total.saturating_mul(3), "out_d_rgbs")?;
        let bg = read_bg_rgb(bg_rgb)?;
        let (d_sigmas, d_rgbs) = rust_nerf_bwd_flat(dr, s, r, d, nr, ns, bg);
        ds_dst.copy_from_slice(&d_sigmas);
        dr_dst.copy_from_slice(&d_rgbs);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_nerf_volume_render_bwd_tensor(
    d_rgb: *const SynopTensorHandle,
    sigmas: *const SynopTensorHandle,
    rgbs: *const SynopTensorHandle,
    deltas: *const SynopTensorHandle,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: *const f32,
    out_d_sigmas: *mut *mut SynopTensorHandle,
    out_d_rgbs: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hdr = require_non_null(d_rgb, "d_rgb")?;
        let hs = require_non_null(sigmas, "sigmas")?;
        let hr = require_non_null(rgbs, "rgbs")?;
        let hd = require_non_null(deltas, "deltas")?;
        let ds_slot = require_non_null_mut(out_d_sigmas, "out_d_sigmas")?;
        let dr_slot = require_non_null_mut(out_d_rgbs, "out_d_rgbs")?;
        let bg = read_bg_rgb(bg_rgb)?;
        let ctx = cpu_ctx()?;
        let (d_sigmas, d_rgbs) = rust_nerf_bwd_tensor(
            &ctx,
            hdr.as_dense(),
            hs.as_dense(),
            hr.as_dense(),
            hd.as_dense(),
            n_rays as usize,
            n_samples as usize,
            bg,
        )
        .map_err(map_compute_err)?;
        *ds_slot = SynopTensorHandle::into_raw(d_sigmas);
        *dr_slot = SynopTensorHandle::into_raw(d_rgbs);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_nerf_model_new(
    cfg: *const SynopHashGridConfig,
    hidden_dim: u32,
    seed: u64,
    out_handle: *mut *mut SynopInstantNgpNerfModelHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = to_rust_hash_cfg(require_non_null(cfg, "cfg")?);
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let m = InstantNgpNerfModel::new(&ctx, c, hidden_dim as usize, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopInstantNgpNerfModelHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_nerf_model_free(handle: *mut SynopInstantNgpNerfModelHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopInstantNgpNerfModelHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_nerf_model_query_points(
    handle: *const SynopInstantNgpNerfModelHandle,
    coords: *const SynopTensorHandle,
    out_sigmas: *mut f32,
    sigmas_cap: usize,
    out_rgbs: *mut f32,
    rgbs_cap: usize,
    out_num_points: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null(coords, "coords")?;
        let ctx = cpu_ctx()?;
        let (sigmas, rgbs) = h
            .inner
            .query_points(&ctx, hc.as_dense())
            .map_err(map_compute_err)?;
        if let Some(onp) = NonNull::new(out_num_points) {
            // SAFETY: `onp` is non-null and writable per C API contract.
            unsafe {
                *onp.as_ptr() = sigmas.len();
            }
        }
        if out_sigmas.is_null() && sigmas_cap == 0 && out_rgbs.is_null() && rgbs_cap == 0 {
            if out_num_points.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "all output pointers are null".to_string(),
                ));
            }
            return Ok(());
        }
        let s_dst = require_slice_mut(out_sigmas, sigmas_cap, "out_sigmas")?;
        let r_dst = require_slice_mut(out_rgbs, rgbs_cap, "out_rgbs")?;
        if sigmas_cap < sigmas.len() || rgbs_cap < rgbs.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "query_points output buffers too small: need ({}, {}), got ({sigmas_cap}, {rgbs_cap})",
                    sigmas.len(),
                    rgbs.len()
                ),
            ));
        }
        s_dst[..sigmas.len()].copy_from_slice(&sigmas);
        r_dst[..rgbs.len()].copy_from_slice(&rgbs);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_nerf_model_render_rays(
    handle: *const SynopInstantNgpNerfModelHandle,
    coords: *const SynopTensorHandle,
    deltas: *const f32,
    z_vals: *const f32,
    n_rays: u32,
    n_samples: u32,
    bg_rgb: *const f32,
    out_rgb: *mut *mut SynopTensorHandle,
    out_depth: *mut *mut SynopTensorHandle,
    out_acc: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null(coords, "coords")?;
        let total = (n_rays as usize).saturating_mul(n_samples as usize);
        let d = require_slice(deltas, total, "deltas")?;
        let z = require_slice(z_vals, total, "z_vals")?;
        let bg = read_bg_rgb(bg_rgb)?;
        let rgb_slot = require_non_null_mut(out_rgb, "out_rgb")?;
        let depth_slot = require_non_null_mut(out_depth, "out_depth")?;
        let acc_slot = require_non_null_mut(out_acc, "out_acc")?;
        let ctx = cpu_ctx()?;
        let (rgb, depth, acc) = h
            .inner
            .render_rays(&ctx, hc.as_dense(), d, z, n_rays as usize, n_samples as usize, bg)
            .map_err(map_compute_err)?;
        *rgb_slot = SynopTensorHandle::into_raw(rgb);
        *depth_slot = SynopTensorHandle::into_raw(depth);
        *acc_slot = SynopTensorHandle::into_raw(acc);
        Ok(())
    })
}

// ============================================================================
// 4. PointNet++ 3D Point-Cloud Set Abstraction
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_pointnet2_new(
    num_centroids: u32,
    radius: f32,
    max_samples: u32,
    coord_dim: u32,
    in_feat_dim: u32,
    hidden_dim: u32,
    out_dim: u32,
    seed: u64,
    out_handle: *mut *mut SynopPointNet2SetAbstractionHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let sa = PointNet2SetAbstraction::new(
            &ctx,
            num_centroids as usize,
            radius,
            max_samples as usize,
            coord_dim as usize,
            in_feat_dim as usize,
            hidden_dim as usize,
            out_dim as usize,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopPointNet2SetAbstractionHandle::into_raw(sa);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_3d_pointnet2_free(handle: *mut SynopPointNet2SetAbstractionHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopPointNet2SetAbstractionHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_3d_pointnet2_num_centroids(
    handle: *const SynopPointNet2SetAbstractionHandle,
    out_num_centroids: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_num_centroids, "out_num_centroids")?;
        *out = h.inner.num_centroids;
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_3d_pointnet2_forward(
    handle: *const SynopPointNet2SetAbstractionHandle,
    coords: *const SynopTensorHandle,
    features_opt: *const SynopTensorHandle,
    out_centroid_coords: *mut *mut SynopTensorHandle,
    out_pooled_features: *mut *mut SynopTensorHandle,
    out_centroid_indices: *mut u32,
    indices_cap: usize,
    out_num_centroids: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null(coords, "coords")?;
        let f_opt = if features_opt.is_null() {
            None
        } else {
            Some(require_non_null(features_opt, "features_opt")?.as_dense())
        };
        let cc_slot = require_non_null_mut(out_centroid_coords, "out_centroid_coords")?;
        let pf_slot = require_non_null_mut(out_pooled_features, "out_pooled_features")?;
        let ctx = cpu_ctx()?;
        let (cc, pf, idx) = h
            .inner
            .forward_infer(&ctx, hc.as_dense(), f_opt)
            .map_err(map_compute_err)?;
        let idx_u32: Vec<u32> = idx.into_iter().map(|i| i as u32).collect();
        if let Some(onc) = NonNull::new(out_num_centroids) {
            // SAFETY: `onc` is non-null and writable per C API contract.
            unsafe {
                *onc.as_ptr() = idx_u32.len();
            }
        }
        let dst = require_slice_mut(out_centroid_indices, indices_cap, "out_centroid_indices")?;
        if indices_cap < idx_u32.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_centroid_indices capacity {indices_cap} < required {}", idx_u32.len()),
            ));
        }
        dst[..idx_u32.len()].copy_from_slice(&idx_u32);
        *cc_slot = SynopTensorHandle::into_raw(cc);
        *pf_slot = SynopTensorHandle::into_raw(pf);
        Ok(())
    })
}

// ============================================================================
// 5. Full 13-Symbol 3D Catalog
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_3d_catalog(out: *mut SynopThreeDCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let def_cfg = HashGridConfig::default();
        *out_ref = SynopThreeDCatalog {
            pub_use_symbol_count: 13,
            op_fn_count: 7,
            struct_count: 6,
            camera_intrinsics_bytes: core::mem::size_of::<CameraIntrinsics>() as u32,
            hash_grid_config_bytes: core::mem::size_of::<HashGridConfig>() as u32,
            projected_splat_set_bytes: core::mem::size_of::<ProjectedSplatSet>() as u32,
            gs3d_scene_bytes: core::mem::size_of::<GaussianSplat3dScene>() as u32,
            nerf_model_bytes: core::mem::size_of::<InstantNgpNerfModel>() as u32,
            pointnet2_bytes: core::mem::size_of::<PointNet2SetAbstraction>() as u32,
            default_hash_grid_levels: def_cfg.num_levels as u32,
            default_hash_grid_out_dim: def_cfg.out_dim() as u32,
        };
        Ok(())
    })
}
