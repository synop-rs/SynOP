//! Pure C99 ABI bindings for `synop-nn` deformable attention, 3D video patchify/deconv,
//! diffusion timestep/CFG helpers, and AlphaFold2 FAPE loss.

use synop_nn::{
    ConvTranspose3d, MSDeformAttnConfig, MultiScaleDeformableAttention, PatchEmbed3d, Rigid3D,
    SinusoidalTimestepEmbed, SplitMix64, Unpatchify3d, cfg_combine as rust_cfg_combine,
    fape_loss as rust_fape_loss,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice,
};
use crate::{SynopTensorHandle, cpu_ctx};

pub struct SynopNnMsDeformAttnHandle {
    inner: MultiScaleDeformableAttention,
}
pub struct SynopNnConvTranspose3dHandle {
    inner: ConvTranspose3d,
}
pub struct SynopNnPatchEmbed3dHandle {
    inner: PatchEmbed3d,
}
pub struct SynopNnUnpatchify3dHandle {
    inner: Unpatchify3d,
}
pub struct SynopNnSinusoidalTimestepEmbedHandle {
    inner: SinusoidalTimestepEmbed,
}

#[no_mangle]
pub extern "C" fn synop_nn_ms_deform_attn_new(
    d_model: usize,
    n_levels: usize,
    n_heads: usize,
    n_points: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnMsDeformAttnHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = MSDeformAttnConfig { d_model, n_levels, n_heads, n_points };
        let inner = MultiScaleDeformableAttention::new(&ctx, cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = Box::into_raw(Box::new(SynopNnMsDeformAttnHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_ms_deform_attn_free(handle: *mut SynopNnMsDeformAttnHandle) {
    if !handle.is_null() {
        // SAFETY: `handle` was allocated via `Box::into_raw` in `synop_nn_ms_deform_attn_new`.
        unsafe { drop(Box::from_raw(handle)) };
    }
}

#[no_mangle]
pub extern "C" fn synop_nn_ms_deform_attn_forward(
    handle: *const SynopNnMsDeformAttnHandle,
    query: *const SynopTensorHandle,
    reference_points: *const SynopTensorHandle,
    input_flatten: *const SynopTensorHandle,
    spatial_h: *const usize,
    spatial_w: *const usize,
    n_levels: usize,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let q = require_non_null(query, "query")?;
        let rp = require_non_null(reference_points, "reference_points")?;
        let vf = require_non_null(input_flatten, "input_flatten")?;
        let sh = require_slice(spatial_h, n_levels, "spatial_h")?;
        let sw = require_slice(spatial_w, n_levels, "spatial_w")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let shapes: Vec<(usize, usize)> = sh.iter().copied().zip(sw.iter().copied()).collect();
        let ctx = cpu_ctx()?;
        let res = h
            .inner
            .forward(&ctx, q.as_dense(), rp.as_dense(), vf.as_dense(), &shapes)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_conv_transpose3d_new(
    in_channels: usize,
    out_channels: usize,
    kd: usize,
    kh: usize,
    kw: usize,
    sd: usize,
    sh: usize,
    sw: usize,
    pd: usize,
    ph: usize,
    pw: usize,
    with_bias: u8,
    seed: u64,
    out_handle: *mut *mut SynopNnConvTranspose3dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inner = ConvTranspose3d::new(
            &ctx,
            in_channels,
            out_channels,
            [kd, kh, kw],
            [sd, sh, sw],
            [pd, ph, pw],
            [0, 0, 0],
            with_bias != 0,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = Box::into_raw(Box::new(SynopNnConvTranspose3dHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_conv_transpose3d_free(handle: *mut SynopNnConvTranspose3dHandle) {
    if !handle.is_null() {
        // SAFETY: `handle` was allocated via `Box::into_raw` in `synop_nn_conv_transpose3d_new`.
        unsafe { drop(Box::from_raw(handle)) };
    }
}

#[no_mangle]
pub extern "C" fn synop_nn_conv_transpose3d_forward(
    handle: *const SynopNnConvTranspose3dHandle,
    x: *const SynopTensorHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let xt = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let res = h.inner.forward(&ctx, xt.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(res);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_patch_embed3d_new(
    in_channels: usize,
    d_model: usize,
    pt: usize,
    ph: usize,
    pw: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnPatchEmbed3dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inner = PatchEmbed3d::new(&ctx, in_channels, d_model, [pt, ph, pw], &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = Box::into_raw(Box::new(SynopNnPatchEmbed3dHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_patch_embed3d_free(handle: *mut SynopNnPatchEmbed3dHandle) {
    if !handle.is_null() {
        // SAFETY: `handle` was allocated via `Box::into_raw` in `synop_nn_patch_embed3d_new`.
        unsafe { drop(Box::from_raw(handle)) };
    }
}

#[no_mangle]
pub extern "C" fn synop_nn_patch_embed3d_forward(
    handle: *const SynopNnPatchEmbed3dHandle,
    x: *const SynopTensorHandle,
    out_tokens: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let xt = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_tokens, "out_tokens")?;
        let ctx = cpu_ctx()?;
        let (tokens, _coords) = h.inner.forward(&ctx, xt.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(tokens);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unpatchify3d_new(
    d_model: usize,
    out_channels: usize,
    pt: usize,
    ph: usize,
    pw: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUnpatchify3dHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inner = Unpatchify3d::new(&ctx, d_model, out_channels, [pt, ph, pw], &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = Box::into_raw(Box::new(SynopNnUnpatchify3dHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_unpatchify3d_free(handle: *mut SynopNnUnpatchify3dHandle) {
    if !handle.is_null() {
        // SAFETY: `handle` was allocated via `Box::into_raw` in `synop_nn_unpatchify3d_new`.
        unsafe { drop(Box::from_raw(handle)) };
    }
}

#[no_mangle]
pub extern "C" fn synop_nn_unpatchify3d_forward(
    handle: *const SynopNnUnpatchify3dHandle,
    tokens: *const SynopTensorHandle,
    gt: usize,
    gh: usize,
    gw: usize,
    out_video: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tok = require_non_null(tokens, "tokens")?;
        let out_slot = require_non_null_mut(out_video, "out_video")?;
        let ctx = cpu_ctx()?;
        let video = h
            .inner
            .forward(&ctx, tok.as_dense(), [gt, gh, gw])
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(video);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sinusoidal_timestep_embed_new(
    freq_dim: usize,
    d_out: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnSinusoidalTimestepEmbedHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inner = SinusoidalTimestepEmbed::new(&ctx, freq_dim, d_out, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = Box::into_raw(Box::new(SynopNnSinusoidalTimestepEmbedHandle { inner }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_sinusoidal_timestep_embed_free(
    handle: *mut SynopNnSinusoidalTimestepEmbedHandle,
) {
    if !handle.is_null() {
        // SAFETY: `handle` was allocated via `Box::into_raw` in `synop_nn_sinusoidal_timestep_embed_new`.
        unsafe { drop(Box::from_raw(handle)) };
    }
}

#[no_mangle]
pub extern "C" fn synop_nn_sinusoidal_timestep_embed_forward(
    handle: *const SynopNnSinusoidalTimestepEmbedHandle,
    timesteps: *const f32,
    n_timesteps: usize,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ts = require_slice(timesteps, n_timesteps, "timesteps")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let res = h.inner.forward(&ctx, ts).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(res);
        Ok(())
    })
}

/// Device-resident Classifier-Free Guidance combination: `uncond + guidance_scale * (cond - uncond)`.
#[no_mangle]
pub extern "C" fn synop_nn_cfg_combine(
    uncond: *const SynopTensorHandle,
    cond: *const SynopTensorHandle,
    guidance_scale: f32,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let u = require_non_null(uncond, "uncond")?;
        let c = require_non_null(cond, "cond")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let res = rust_cfg_combine(&ctx, u.as_dense(), c.as_dense(), guidance_scale)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(res);
        Ok(())
    })
}

/// AlphaFold2 SE(3)-invariant clamped Frame Aligned Point Error (FAPE) loss.
#[no_mangle]
pub extern "C" fn synop_nn_fape_loss(
    pred_rot_flat: *const f32,
    pred_trans_flat: *const f32,
    true_rot_flat: *const f32,
    true_trans_flat: *const f32,
    n_frames: usize,
    pred_points_flat: *const f32,
    true_points_flat: *const f32,
    n_points: usize,
    clamp_dist: f32,
    length_scale: f32,
    eps: f32,
    out_loss: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        if n_frames == 0 || n_points == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "synop_nn_fape_loss requires n_frames > 0 and n_points > 0".to_owned(),
            ));
        }
        let pr = require_slice(pred_rot_flat, n_frames * 9, "pred_rot_flat")?;
        let pt = require_slice(pred_trans_flat, n_frames * 3, "pred_trans_flat")?;
        let tr = require_slice(true_rot_flat, n_frames * 9, "true_rot_flat")?;
        let tt = require_slice(true_trans_flat, n_frames * 3, "true_trans_flat")?;
        let pp = require_slice(pred_points_flat, n_points * 3, "pred_points_flat")?;
        let tp = require_slice(true_points_flat, n_points * 3, "true_points_flat")?;
        let out = require_non_null_mut(out_loss, "out_loss")?;

        let pred_frames = Rigid3D {
            rot: pr.chunks_exact(9).map(|c| c.try_into().unwrap_or([0.0; 9])).collect(),
            trans: pt.chunks_exact(3).map(|c| c.try_into().unwrap_or([0.0; 3])).collect(),
        };
        let true_frames = Rigid3D {
            rot: tr.chunks_exact(9).map(|c| c.try_into().unwrap_or([0.0; 9])).collect(),
            trans: tt.chunks_exact(3).map(|c| c.try_into().unwrap_or([0.0; 3])).collect(),
        };
        let pred_pts: Vec<[f32; 3]> = pp.chunks_exact(3).map(|c| c.try_into().unwrap_or([0.0; 3])).collect();
        let true_pts: Vec<[f32; 3]> = tp.chunks_exact(3).map(|c| c.try_into().unwrap_or([0.0; 3])).collect();
        *out = rust_fape_loss(&pred_frames, &true_frames, &pred_pts, &true_pts, clamp_dist, length_scale, eps)
            .map_err(map_compute_err)?;
        Ok(())
    })
}
