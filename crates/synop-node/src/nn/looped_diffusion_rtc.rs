//! Layer 3 (`synop-nn::looped_diffusion_mobius`) Node-API v9 bindings for:
//! - Physical Intelligence Real-Time Chunking (RTC) prefix-preserving action chunk stitching
//!   (`nnRtcBlendPrefixInpaint`)
//! - Mobius seamless looping video circular latent frame shifting (`nnLatentCycleShiftFrames`)

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_nn::{LatentCycleShiftSchedule, RtcChunkStitcher};

use crate::{compute_err, cpu_ctx, NativeTensor};

/// Stitches an asynchronous `proposedChunk` onto the active `prevChunk` (flattened `[horizon, actionDim]`):
/// - `0..committedPrefixLen`: bit-exact copy from `prevChunk`
/// - `committedPrefixLen..(committedPrefixLen + delaySteps).min(horizon)`: normalized exponential soft-mask blend
/// - remainder: bit-exact copy from `proposedChunk`
#[napi(js_name = "nnRtcBlendPrefixInpaint")]
#[allow(clippy::too_many_arguments)]
pub fn nn_rtc_blend_prefix_inpaint(
    prev_chunk: Float32Array,
    proposed_chunk: Float32Array,
    horizon: u32,
    action_dim: u32,
    committed_prefix_len: u32,
    delay_steps: u32,
    soft_mask_decay: Option<f64>,
) -> Result<Float32Array> {
    let decay_f64 = soft_mask_decay.unwrap_or(3.0);
    if !decay_f64.is_finite() || decay_f64 <= 0.0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("rtcBlendPrefixInpaint requires finite softMaskDecay > 0, got {decay_f64}"),
        ));
    }
    let decay_f32 = decay_f64 as f32;
    if !decay_f32.is_finite() || decay_f32 <= 0.0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("rtcBlendPrefixInpaint softMaskDecay underflows/overflows f32: {decay_f64}"),
        ));
    }
    let stitched = RtcChunkStitcher::blend_prefix_inpaint(
        prev_chunk.as_ref(),
        proposed_chunk.as_ref(),
        horizon as usize,
        action_dim as usize,
        committed_prefix_len as usize,
        delay_steps as usize,
        decay_f32,
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(stitched))
}

/// Circularly shifts a 4D `[B, F, S, D]` video latent tensor along the frame axis `F` (`dim = 1`).
///
/// When `inverse` is `false` (default), computes `out[:, f, :, :] == videoLatent[:, (f + shiftOffset) % F, :, :]`.
/// When `inverse` is `true`, executes the exact bit-identical inverse (`unshift_frames`).
#[napi(js_name = "nnLatentCycleShiftFrames")]
pub fn nn_latent_cycle_shift_frames(
    video_latent: &NativeTensor,
    shift_offset: u32,
    inverse: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = if inverse.unwrap_or(false) {
        LatentCycleShiftSchedule::unshift_frames(
            &ctx,
            video_latent.tensor_ref()?,
            shift_offset as usize,
        )
    } else {
        LatentCycleShiftSchedule::shift_frames(
            &ctx,
            video_latent.tensor_ref()?,
            shift_offset as usize,
        )
    }
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}
