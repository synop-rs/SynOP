//! Fixed-layout C99 POD structs, helpers, and opaque handles for `three_d`.

use core::ptr::NonNull;
use synop_3d::{
    CameraIntrinsics, GaussianSplat3dScene, HashGridConfig, InstantNgpNerfModel,
    PointNet2SetAbstraction, ProjectedSplatSet,
};
use crate::firewall::{
    require_slice, require_slice_mut, FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};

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
pub(super) fn to_rust_camera(c: &SynopCameraIntrinsics) -> CameraIntrinsics {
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
pub(super) fn from_rust_camera(c: &CameraIntrinsics) -> SynopCameraIntrinsics {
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
pub(super) fn to_rust_hash_cfg(c: &SynopHashGridConfig) -> HashGridConfig {
    HashGridConfig {
        num_levels: c.num_levels as usize,
        table_size: c.table_size as usize,
        feat_dim: c.feat_dim as usize,
        base_resolution: c.base_resolution,
        per_level_scale: c.per_level_scale,
    }
}

#[inline]
pub(super) fn from_rust_hash_cfg(c: &HashGridConfig) -> SynopHashGridConfig {
    SynopHashGridConfig {
        num_levels: c.num_levels as u32,
        table_size: c.table_size as u32,
        feat_dim: c.feat_dim as u32,
        base_resolution: c.base_resolution,
        per_level_scale: c.per_level_scale,
    }
}

#[inline]
pub(super) fn read_bg_rgb(bg_rgb: *const f32) -> FfiResult<[f32; 3]> {
    if bg_rgb.is_null() {
        return Ok([0.0, 0.0, 0.0]);
    }
    let s = require_slice(bg_rgb, 3, "bg_rgb")?;
    Ok([s[0], s[1], s[2]])
}

#[inline]
pub(super) fn write_f32_buf(src: &[f32], out_buf: *mut f32, cap: usize, out_len: *mut usize) -> FfiResult<()> {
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
pub(super) fn write_u32_buf(src: &[u32], out_buf: *mut u32, cap: usize, out_len: *mut usize) -> FfiResult<()> {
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
    pub(super) inner: ProjectedSplatSet,
}
impl SynopProjectedSplatSetHandle {
    pub(super) fn into_raw(inner: ProjectedSplatSet) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_3d::GaussianSplat3dScene`.
pub struct SynopGaussianSplat3dSceneHandle {
    pub(super) inner: GaussianSplat3dScene,
}
impl SynopGaussianSplat3dSceneHandle {
    pub(super) fn into_raw(inner: GaussianSplat3dScene) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_3d::InstantNgpNerfModel`.
pub struct SynopInstantNgpNerfModelHandle {
    pub(super) inner: InstantNgpNerfModel,
}
impl SynopInstantNgpNerfModelHandle {
    pub(super) fn into_raw(inner: InstantNgpNerfModel) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a `synop_3d::PointNet2SetAbstraction`.
pub struct SynopPointNet2SetAbstractionHandle {
    pub(super) inner: PointNet2SetAbstraction,
}
impl SynopPointNet2SetAbstractionHandle {
    pub(super) fn into_raw(inner: PointNet2SetAbstraction) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}
