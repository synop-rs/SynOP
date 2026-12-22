//! Instant-NGP HashGrid, NeRF volume rendering, PointNet++, and 3D catalog.

use core::ptr::NonNull;
use synop_3d::ops::{
    nerf_volume_render_bwd_tensor as rust_nerf_bwd_tensor,
    nerf_volume_render_fwd_tensor as rust_nerf_fwd_tensor,
};
use synop_3d::{
    hash_grid_encode_bwd as rust_hash_bwd, hash_grid_encode_fwd as rust_hash_fwd,
    nerf_volume_render_bwd as rust_nerf_bwd_flat, nerf_volume_render_fwd as rust_nerf_fwd_flat,
    CameraIntrinsics, GaussianSplat3dScene, HashGridConfig, InstantNgpNerfModel,
    PointNet2SetAbstraction, ProjectedSplatSet,
};
use synop_nn::SplitMix64;
use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};
use crate::{cpu_ctx, SynopTensorHandle};

use super::types::{
    SynopHashGridConfig, SynopInstantNgpNerfModelHandle, SynopPointNet2SetAbstractionHandle,
    SynopThreeDCatalog, read_bg_rgb, to_rust_hash_cfg,
};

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
