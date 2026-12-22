use core::ptr::NonNull;

use synop_audio::{
    CmvnTransform, ConformerBlock, FsqQuantizer, GriffinLimVocoder, LogMelFrontend, MfccFrontend,
    MuLawCodec, PitchShiftTransform, ResidualVectorQuantizer, RnntTransducerModel, SincResampler,
    SpecAugmentTransform, SpectrogramController, TimeStretchTransform,
};
use synop_nn::SplitMix64;

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{
    SynopAudioCatalog, SynopAudioConformerBlockHandle, SynopAudioFsqHandle,
    SynopAudioRnntModelHandle, SynopAudioRvqHandle, write_u32_buf,
};

// ============================================================================
// 3. Speech & Audio Codec Models (4 Handles)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_audio_conformer_block_new(
    d_model: u32,
    num_heads: u32,
    ffn_hidden: u32,
    conv_kernel: u32,
    seed: u64,
    out_handle: *mut *mut SynopAudioConformerBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = ConformerBlock::new(
            &ctx,
            d_model as usize,
            num_heads as usize,
            ffn_hidden as usize,
            conv_kernel as usize,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopAudioConformerBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_conformer_block_free(handle: *mut SynopAudioConformerBlockHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioConformerBlockHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_conformer_block_forward(
    handle: *const SynopAudioConformerBlockHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_rnnt_model_new(
    d_model: u32,
    joint_dim: u32,
    vocab_size: u32,
    blank_id: u32,
    seed: u64,
    out_handle: *mut *mut SynopAudioRnntModelHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let m = RnntTransducerModel::new(
            &ctx,
            d_model as usize,
            joint_dim as usize,
            vocab_size as usize,
            blank_id as usize,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopAudioRnntModelHandle::into_raw(m);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_rnnt_model_free(handle: *mut SynopAudioRnntModelHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioRnntModelHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_rnnt_model_forward_joint(
    handle: *const SynopAudioRnntModelHandle,
    enc_frames: *const SynopTensorHandle,
    pred_tokens: *const u32,
    pred_tokens_len: usize,
    batch: u32,
    u_len: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let he = require_non_null(enc_frames, "enc_frames")?;
        let pt = require_slice(pred_tokens, pred_tokens_len, "pred_tokens")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .forward_joint(&ctx, he.as_dense(), pt, batch as usize, u_len as usize)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_rnnt_model_greedy_decode(
    handle: *const SynopAudioRnntModelHandle,
    enc_frames: *const SynopTensorHandle,
    max_symbols_per_step: u32,
    out_tokens: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let he = require_non_null(enc_frames, "enc_frames")?;
        let ctx = cpu_ctx()?;
        let toks = h
            .inner
            .greedy_decode(&ctx, he.as_dense(), max_symbols_per_step as usize)
            .map_err(map_compute_err)?;
        write_u32_buf(&toks, out_tokens, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_rvq_new(
    num_quantizers: u32,
    codebook_size: u32,
    dim: u32,
    ema_decay: f32,
    seed: u64,
    out_handle: *mut *mut SynopAudioRvqHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut rng = SplitMix64::new(seed);
        let rvq = ResidualVectorQuantizer::new(
            num_quantizers as usize,
            codebook_size as usize,
            dim as usize,
            ema_decay,
            &mut rng,
        );
        *out_slot = SynopAudioRvqHandle::into_raw(rvq);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_rvq_free(handle: *mut SynopAudioRvqHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioRvqHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_rvq_num_quantizers(
    handle: *const SynopAudioRvqHandle,
    out_num_quantizers: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_num_quantizers, "out_num_quantizers")?;
        *out = h.inner.num_quantizers as u32;
        Ok(())
    })
}

/// Quantizes `x [N, dim]` across all RVQ stages.
/// Writes flat codes `[num_quantizers * N]` row-major into `out_codes[0..codes_cap]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_rvq_quantize(
    handle: *mut SynopAudioRvqHandle,
    x: *const SynopTensorHandle,
    update_ema: bool,
    out_quantized: *mut *mut SynopTensorHandle,
    out_codes: *mut u32,
    codes_cap: usize,
    out_num_quantizers: *mut u32,
    out_num_tokens: *mut u32,
    out_commitment_loss: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let q_slot = require_non_null_mut(out_quantized, "out_quantized")?;
        let loss_ref = require_non_null_mut(out_commitment_loss, "out_commitment_loss")?;
        let ctx = cpu_ctx()?;
        let (quantized, codes, loss) = h
            .inner
            .quantize(&ctx, hx.as_dense(), update_ema)
            .map_err(map_compute_err)?;
        let nq = codes.len();
        let nt = codes.first().map_or(0, Vec::len);
        if let Some(onq) = NonNull::new(out_num_quantizers) {
            // SAFETY: `onq` is non-null and writable per C API contract.
            unsafe {
                *onq.as_ptr() = nq as u32;
            }
        }
        if let Some(ont) = NonNull::new(out_num_tokens) {
            // SAFETY: `ont` is non-null and writable per C API contract.
            unsafe {
                *ont.as_ptr() = nt as u32;
            }
        }
        let mut flat = Vec::with_capacity(nq.saturating_mul(nt));
        for stage in &codes {
            for &c in stage {
                flat.push(c as u32);
            }
        }
        let dst = require_slice_mut(out_codes, codes_cap, "out_codes")?;
        if codes_cap < flat.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_codes capacity {codes_cap} < required {}", flat.len()),
            ));
        }
        dst[..flat.len()].copy_from_slice(&flat);
        *q_slot = SynopTensorHandle::into_raw(quantized);
        *loss_ref = loss;
        Ok(())
    })
}

/// Decodes flat row-major RVQ codes `[num_quantizers * num_tokens]` back to `[num_tokens, dim]`.
#[no_mangle]
pub extern "C" fn synop_audio_rvq_decode_codes(
    handle: *const SynopAudioRvqHandle,
    codes_flat: *const u32,
    num_quantizers: u32,
    num_tokens: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let nq = num_quantizers as usize;
        let nt = num_tokens as usize;
        let flat = require_slice(codes_flat, nq.saturating_mul(nt), "codes_flat")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut stages = Vec::with_capacity(nq);
        for q in 0..nq {
            let row = &flat[q * nt..(q + 1) * nt];
            stages.push(row.iter().map(|&c| c as usize).collect());
        }
        let ctx = cpu_ctx()?;
        let out = h.inner.decode_codes(&ctx, &stages).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_fsq_new(
    levels: *const u32,
    num_levels: usize,
    out_handle: *mut *mut SynopAudioFsqHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let lv = require_slice(levels, num_levels, "levels")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let lv_usize: Vec<usize> = lv.iter().map(|&v| v as usize).collect();
        let fsq = FsqQuantizer::new(lv_usize).map_err(map_compute_err)?;
        *out_slot = SynopAudioFsqHandle::into_raw(fsq);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_fsq_free(handle: *mut SynopAudioFsqHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioFsqHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_fsq_codebook_size(
    handle: *const SynopAudioFsqHandle,
    out_size: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_size, "out_size")?;
        *out = h.inner.codebook_size;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_fsq_quantize(
    handle: *const SynopAudioFsqHandle,
    z: *const SynopTensorHandle,
    out_quantized: *mut *mut SynopTensorHandle,
    out_codes: *mut u32,
    codes_cap: usize,
    out_codes_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hz = require_non_null(z, "z")?;
        let q_slot = require_non_null_mut(out_quantized, "out_quantized")?;
        let ctx = cpu_ctx()?;
        let (quantized, codes) = h.inner.quantize(&ctx, hz.as_dense()).map_err(map_compute_err)?;
        let codes_u32: Vec<u32> = codes.into_iter().map(|c| c as u32).collect();
        if let Some(olen) = NonNull::new(out_codes_len) {
            // SAFETY: `olen` is non-null and writable per C API contract.
            unsafe {
                *olen.as_ptr() = codes_u32.len();
            }
        }
        let dst = require_slice_mut(out_codes, codes_cap, "out_codes")?;
        if codes_cap < codes_u32.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_codes capacity {codes_cap} < required {}", codes_u32.len()),
            ));
        }
        dst[..codes_u32.len()].copy_from_slice(&codes_u32);
        *q_slot = SynopTensorHandle::into_raw(quantized);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_fsq_decode_codes(
    handle: *const SynopAudioFsqHandle,
    codes: *const u32,
    codes_len: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let cs = require_slice(codes, codes_len, "codes")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let cs_usize: Vec<usize> = cs.iter().map(|&c| c as usize).collect();
        let ctx = cpu_ctx()?;
        let out = h.inner.decode_codes(&ctx, &cs_usize).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

// ============================================================================
// 4. Full 42-Symbol Audio Catalog
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_audio_catalog(out: *mut SynopAudioCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = SynopAudioCatalog {
            pub_use_symbol_count: 42,
            dsp_fn_count: 24,
            frontend_count: 10,
            model_count: 4,
            cmvn_transform_bytes: core::mem::size_of::<CmvnTransform>() as u32,
            griffin_lim_vocoder_bytes: core::mem::size_of::<GriffinLimVocoder>() as u32,
            log_mel_frontend_bytes: core::mem::size_of::<LogMelFrontend>() as u32,
            mfcc_frontend_bytes: core::mem::size_of::<MfccFrontend>() as u32,
            mu_law_codec_bytes: core::mem::size_of::<MuLawCodec>() as u32,
            pitch_shift_transform_bytes: core::mem::size_of::<PitchShiftTransform>() as u32,
            sinc_resampler_bytes: core::mem::size_of::<SincResampler>() as u32,
            spec_augment_transform_bytes: core::mem::size_of::<SpecAugmentTransform>() as u32,
            spectrogram_controller_bytes: core::mem::size_of::<SpectrogramController>() as u32,
            time_stretch_transform_bytes: core::mem::size_of::<TimeStretchTransform>() as u32,
            conformer_block_bytes: core::mem::size_of::<ConformerBlock>() as u32,
            fsq_quantizer_bytes: core::mem::size_of::<FsqQuantizer>() as u32,
            rvq_bytes: core::mem::size_of::<ResidualVectorQuantizer>() as u32,
            rnnt_model_bytes: core::mem::size_of::<RnntTransducerModel>() as u32,
        };
        Ok(())
    })
}
