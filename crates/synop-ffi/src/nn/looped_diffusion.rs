use synop_nn::{LatentCycleShiftSchedule, RtcChunkStitcher};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard,
    map_compute_err, require_non_null, require_non_null_mut, require_slice, require_slice_mut,
};
use crate::{SynopTensorHandle, cpu_ctx};

// ============================================================================
// 14. Looped Diffusion & Real-Time Chunking (RTC) Stitching
// ============================================================================

/// Real-Time Chunking (RTC) prefix-preserving action chunk stitcher (`RtcChunkStitcher::blend_prefix_inpaint`).
///
/// Stitches `proposed_chunk` onto `prev_chunk` (both flattened `[horizon, action_dim]`):
/// - Steps `0..committed_prefix_len` are preserved bit-identically from `prev_chunk`
/// - Steps `committed_prefix_len..(committed_prefix_len + delay_steps).min(horizon)` apply
///   exponential soft-mask blending with decay `soft_mask_decay > 0`
/// - Remaining steps are copied bit-identically from `proposed_chunk`
///
/// Writes `horizon * action_dim` blended floats into `out_blended[0..out_cap]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rtc_blend_prefix_inpaint(
    prev_chunk: *const f32,
    proposed_chunk: *const f32,
    horizon: usize,
    action_dim: usize,
    committed_prefix_len: usize,
    delay_steps: usize,
    soft_mask_decay: f32,
    out_blended: *mut f32,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        if prev_chunk.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: prev_chunk".to_string(),
            ));
        }
        if proposed_chunk.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: proposed_chunk".to_string(),
            ));
        }
        if out_blended.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "null pointer: out_blended".to_string(),
            ));
        }
        if horizon == 0 || action_dim == 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "rtc_blend_prefix_inpaint requires horizon > 0 and action_dim > 0".to_string(),
            ));
        }
        if !soft_mask_decay.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("rtc_blend_prefix_inpaint: non-finite soft_mask_decay {soft_mask_decay}"),
            ));
        }
        if soft_mask_decay <= 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "rtc_blend_prefix_inpaint: soft_mask_decay must be > 0, got {soft_mask_decay}"
                ),
            ));
        }
        let total = horizon.checked_mul(action_dim).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "rtc_blend_prefix_inpaint: horizon * action_dim overflow".to_string(),
            )
        })?;
        if out_cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("rtc_blend_prefix_inpaint: out_cap {out_cap} < required {total}"),
            ));
        }
        let prev_s = require_slice(prev_chunk, total, "prev_chunk")?;
        let prop_s = require_slice(proposed_chunk, total, "proposed_chunk")?;
        for (i, &v) in prev_s.iter().enumerate() {
            if !v.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("rtc_blend_prefix_inpaint: non-finite prev_chunk[{i}]"),
                ));
            }
        }
        for (i, &v) in prop_s.iter().enumerate() {
            if !v.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("rtc_blend_prefix_inpaint: non-finite proposed_chunk[{i}]"),
                ));
            }
        }
        let blended = RtcChunkStitcher::blend_prefix_inpaint(
            prev_s,
            prop_s,
            horizon,
            action_dim,
            committed_prefix_len,
            delay_steps,
            soft_mask_decay,
        )
        .map_err(map_compute_err)?;
        let dst = require_slice_mut(out_blended, out_cap, "out_blended")?;
        dst[..total].copy_from_slice(&blended);
        Ok(())
    })
}

/// Circular frame-axis latent shift/unshift (`LatentCycleShiftSchedule::shift_frames` / `unshift_frames`)
/// over a 4D `[B, F, S, D]` video latent tensor.
///
/// - `inverse == 0`: forward shift (`out[:, f, :, :] == video_latent[:, (f + shift_offset) % F, :, :]`)
/// - `inverse != 0`: exact bit-identical inverse unshift (`unshift(shift(x, k), k) == x`)
#[no_mangle]
pub extern "C" fn synop_latent_cycle_shift_frames(
    video_latent: *const SynopTensorHandle,
    shift_offset: usize,
    inverse: u8,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hv = require_non_null(video_latent, "video_latent")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let out = if inverse == 0 {
            LatentCycleShiftSchedule::shift_frames(&ctx, hv.as_dense(), shift_offset)
        } else {
            LatentCycleShiftSchedule::unshift_frames(&ctx, hv.as_dense(), shift_offset)
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::SYNOP_OK;
    use crate::{synop_tensor_copy_f32, synop_tensor_free, synop_tensor_from_f32_finite};
    use core::ptr;

    #[test]
    fn rtc_blend_prefix_inpaint_bit_exact_and_validation() {
        let horizon = 6usize;
        let action_dim = 2usize;
        let prev: Vec<f32> = (0..horizon * action_dim).map(|i| 1.0 + i as f32).collect();
        let prop: Vec<f32> = (0..horizon * action_dim).map(|i| 100.0 + i as f32).collect();
        let mut out = vec![0.0f32; horizon * action_dim];

        // Null & invalid rejections
        assert_eq!(
            synop_rtc_blend_prefix_inpaint(
                ptr::null(),
                prop.as_ptr(),
                horizon,
                action_dim,
                2,
                2,
                2.0,
                out.as_mut_ptr(),
                out.len(),
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_rtc_blend_prefix_inpaint(
                prev.as_ptr(),
                prop.as_ptr(),
                horizon,
                action_dim,
                2,
                2,
                2.0,
                ptr::null_mut(),
                out.len(),
            ),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_rtc_blend_prefix_inpaint(
                prev.as_ptr(),
                prop.as_ptr(),
                horizon,
                action_dim,
                2,
                2,
                f32::NAN,
                out.as_mut_ptr(),
                out.len(),
            ),
            SYNOP_ERR_NON_FINITE
        );
        assert_eq!(
            synop_rtc_blend_prefix_inpaint(
                prev.as_ptr(),
                prop.as_ptr(),
                horizon,
                action_dim,
                2,
                2,
                0.0,
                out.as_mut_ptr(),
                out.len(),
            ),
            SYNOP_ERR_INVALID_ARG
        );
        assert_eq!(
            synop_rtc_blend_prefix_inpaint(
                prev.as_ptr(),
                prop.as_ptr(),
                horizon,
                action_dim,
                2,
                2,
                2.0,
                out.as_mut_ptr(),
                4,
            ),
            SYNOP_ERR_INVALID_ARG
        );
        let mut nan_prev = prev.clone();
        nan_prev[0] = f32::NAN;
        assert_eq!(
            synop_rtc_blend_prefix_inpaint(
                nan_prev.as_ptr(),
                prop.as_ptr(),
                horizon,
                action_dim,
                2,
                2,
                2.0,
                out.as_mut_ptr(),
                out.len(),
            ),
            SYNOP_ERR_NON_FINITE
        );

        // Valid stitch: committed_prefix_len=2, delay_steps=2, suffix=2
        assert_eq!(
            synop_rtc_blend_prefix_inpaint(
                prev.as_ptr(),
                prop.as_ptr(),
                horizon,
                action_dim,
                2,
                2,
                2.0,
                out.as_mut_ptr(),
                out.len(),
            ),
            SYNOP_OK
        );
        // Prefix steps [0, 1] are bit-identical to prev
        for i in 0..4 {
            assert_eq!(out[i].to_bits(), prev[i].to_bits());
        }
        // Transition steps [2, 3] lie strictly between prev and prop and move toward prop
        assert!(out[4] > prev[4] && out[4] < prop[4]);
        assert!(out[6] > out[4] && out[6] < prop[6]);
        // Suffix steps [4, 5] are bit-identical to prop
        for i in 8..12 {
            assert_eq!(out[i].to_bits(), prop[i].to_bits());
        }
    }

    #[test]
    fn latent_cycle_shift_frames_bit_exact_roundtrip_and_guards() {
        let mut out: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_latent_cycle_shift_frames(ptr::null(), 1, 0, &mut out),
            SYNOP_ERR_NULL_POINTER
        );

        // 4D [B=1, F=4, S=2, D=2]
        let dims = [1i64, 4, 2, 2];
        let data: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5 - 3.25).collect();
        let mut latent: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_tensor_from_f32_finite(
                data.as_ptr(),
                data.len(),
                dims.as_ptr(),
                dims.len(),
                &mut latent,
            ),
            SYNOP_OK
        );
        assert_eq!(
            synop_latent_cycle_shift_frames(latent, 1, 0, ptr::null_mut()),
            SYNOP_ERR_NULL_POINTER
        );

        let mut shifted: *mut SynopTensorHandle = ptr::null_mut();
        let mut unshifted: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(synop_latent_cycle_shift_frames(latent, 3, 0, &mut shifted), SYNOP_OK);
        assert_eq!(synop_latent_cycle_shift_frames(shifted, 3, 1, &mut unshifted), SYNOP_OK);

        let mut sh_vec = vec![0.0f32; 16];
        let mut un_vec = vec![0.0f32; 16];
        assert_eq!(synop_tensor_copy_f32(shifted, sh_vec.as_mut_ptr(), 16), SYNOP_OK);
        assert_eq!(synop_tensor_copy_f32(unshifted, un_vec.as_mut_ptr(), 16), SYNOP_OK);

        // Frame 0 of shifted == frame (0 + 3) % 4 = frame 3 of original
        for i in 0..4 {
            assert_eq!(sh_vec[i].to_bits(), data[3 * 4 + i].to_bits());
        }
        // Unshifted is bit-identical to original
        for i in 0..16 {
            assert_eq!(un_vec[i].to_bits(), data[i].to_bits());
        }

        // Non-4D tensor rejected
        let d2 = [4i64, 4];
        let mut bad2d: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_tensor_from_f32_finite(data.as_ptr(), data.len(), d2.as_ptr(), d2.len(), &mut bad2d),
            SYNOP_OK
        );
        assert_eq!(
            synop_latent_cycle_shift_frames(bad2d, 1, 0, &mut out),
            SYNOP_ERR_INVALID_ARG
        );

        for h in [latent, shifted, unshifted, bad2d] {
            synop_tensor_free(h);
        }
    }
}
