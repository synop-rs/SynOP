use core::ptr::NonNull;

use synop_audio::{
    CmvnTransform, GriffinLimVocoder, LogMelFrontend, MfccFrontend, MuLawCodec,
    PitchShiftTransform, SincResampler, SpecAugmentTransform, SpectrogramController,
    TimeStretchTransform,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SynopStatus, ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
};

use super::types::{
    SynopAudioCmvnTransformHandle, SynopAudioGriffinLimVocoderHandle,
    SynopAudioLogMelFrontendHandle, SynopAudioMfccFrontendHandle, SynopAudioMuLawCodecHandle,
    SynopAudioPitchShiftTransformHandle, SynopAudioSincResamplerHandle,
    SynopAudioSpecAugmentTransformHandle, SynopAudioSpectrogramControllerHandle,
    SynopAudioStftConfig, SynopAudioTimeStretchTransformHandle, decode_stft_config,
    read_complex_buf, write_complex_buf, write_f32_buf, write_u32_buf,
};

// ============================================================================
// 2. Acoustic Frontends & Transforms (10 Handles)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_audio_log_mel_frontend_new(
    sample_rate: f64,
    n_fft: u32,
    hop_length: u32,
    n_mels: u32,
    eps: f32,
    out_handle: *mut *mut SynopAudioLogMelFrontendHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioLogMelFrontendHandle::into_raw(LogMelFrontend {
            sample_rate,
            n_fft: n_fft as usize,
            hop_length: hop_length as usize,
            n_mels: n_mels as usize,
            eps,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_log_mel_frontend_whisper_default(
    out_handle: *mut *mut SynopAudioLogMelFrontendHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioLogMelFrontendHandle::into_raw(LogMelFrontend::whisper_default());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_log_mel_frontend_free(handle: *mut SynopAudioLogMelFrontendHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioLogMelFrontendHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_log_mel_frontend_extract(
    handle: *const SynopAudioLogMelFrontendHandle,
    pcm: *const f32,
    pcm_len: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let s = require_slice(pcm, pcm_len, "pcm")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.extract(&ctx, s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_mfcc_frontend_speech_16k(
    out_handle: *mut *mut SynopAudioMfccFrontendHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioMfccFrontendHandle::into_raw(MfccFrontend::speech_16k());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_mfcc_frontend_free(handle: *mut SynopAudioMfccFrontendHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioMfccFrontendHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_mfcc_frontend_out_dim(
    handle: *const SynopAudioMfccFrontendHandle,
    out_dim: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_dim, "out_dim")?;
        *out = h.inner.out_dim() as u32;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_mfcc_frontend_extract(
    handle: *const SynopAudioMfccFrontendHandle,
    waveform: *const f32,
    len: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let s = require_slice(waveform, len, "waveform")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.extract(&ctx, s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_spectrogram_controller_new(
    cfg: *const SynopAudioStftConfig,
    power: f32,
    out_handle: *mut *mut SynopAudioSpectrogramControllerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = decode_stft_config(require_non_null(cfg, "cfg")?)?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot =
            SynopAudioSpectrogramControllerHandle::into_raw(SpectrogramController::new(c, power));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_spectrogram_controller_free(
    handle: *mut SynopAudioSpectrogramControllerHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioSpectrogramControllerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_spectrogram_controller_batch(
    handle: *const SynopAudioSpectrogramControllerHandle,
    waveforms: *const f32,
    total_len: usize,
    batch: u32,
    sig_len: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let w = require_slice(waveforms, total_len, "waveforms")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .spectrogram_batch(&ctx, w, batch as usize, sig_len as usize)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_spec_augment_transform_new(
    freq_mask_param: u32,
    num_freq_masks: u32,
    time_mask_param: u32,
    num_time_masks: u32,
    mask_value: f32,
    out_handle: *mut *mut SynopAudioSpecAugmentTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioSpecAugmentTransformHandle::into_raw(SpecAugmentTransform {
            freq_mask_param: freq_mask_param as usize,
            num_freq_masks: num_freq_masks as usize,
            time_mask_param: time_mask_param as usize,
            num_time_masks: num_time_masks as usize,
            mask_value,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_spec_augment_transform_free(
    handle: *mut SynopAudioSpecAugmentTransformHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioSpecAugmentTransformHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_spec_augment_transform_apply(
    handle: *const SynopAudioSpecAugmentTransformHandle,
    spec: *const SynopTensorHandle,
    seed: u64,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hs = require_non_null(spec, "spec")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.apply(&ctx, hs.as_dense(), seed).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_griffin_lim_vocoder_new(
    n_fft: u32,
    hop_length: u32,
    n_iter: u32,
    momentum: f32,
    out_handle: *mut *mut SynopAudioGriffinLimVocoderHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioGriffinLimVocoderHandle::into_raw(GriffinLimVocoder {
            n_fft: n_fft as usize,
            hop_length: hop_length as usize,
            n_iter: n_iter as usize,
            momentum,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_griffin_lim_vocoder_free(
    handle: *mut SynopAudioGriffinLimVocoderHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioGriffinLimVocoderHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_griffin_lim_vocoder_synthesize(
    handle: *const SynopAudioGriffinLimVocoderHandle,
    magnitude: *const f32,
    mag_len: usize,
    n_frames: u32,
    seed: u64,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mag = require_slice(magnitude, mag_len, "magnitude")?;
        let out = h
            .inner
            .synthesize(mag, n_frames as usize, seed)
            .map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_sinc_resampler_new(
    orig_freq: u32,
    new_freq: u32,
    out_handle: *mut *mut SynopAudioSincResamplerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioSincResamplerHandle::into_raw(SincResampler::new(orig_freq, new_freq));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_sinc_resampler_free(handle: *mut SynopAudioSincResamplerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioSincResamplerHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_sinc_resampler_resample(
    handle: *const SynopAudioSincResamplerHandle,
    signal: *const f32,
    sig_len: usize,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sig = require_slice(signal, sig_len, "signal")?;
        let out = h.inner.resample(sig).map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_mu_law_codec_new(
    quantization_channels: u32,
    out_handle: *mut *mut SynopAudioMuLawCodecHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioMuLawCodecHandle::into_raw(MuLawCodec {
            quantization_channels: quantization_channels as usize,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_mu_law_codec_free(handle: *mut SynopAudioMuLawCodecHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioMuLawCodecHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_mu_law_codec_encode(
    handle: *const SynopAudioMuLawCodecHandle,
    signal: *const f32,
    sig_len: usize,
    out_codes: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let sig = require_slice(signal, sig_len, "signal")?;
        let codes = h.inner.encode(sig);
        write_u32_buf(&codes, out_codes, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_mu_law_codec_decode(
    handle: *const SynopAudioMuLawCodecHandle,
    codes: *const u32,
    codes_len: usize,
    out_signal: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let cs = require_slice(codes, codes_len, "codes")?;
        let out = h.inner.decode(cs);
        write_f32_buf(&out, out_signal, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_cmvn_transform_new(
    norm_var: bool,
    eps: f32,
    out_handle: *mut *mut SynopAudioCmvnTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioCmvnTransformHandle::into_raw(CmvnTransform { norm_var, eps });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_cmvn_transform_free(handle: *mut SynopAudioCmvnTransformHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioCmvnTransformHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_cmvn_transform_apply(
    handle: *const SynopAudioCmvnTransformHandle,
    feats: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hf = require_non_null(feats, "feats")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.apply(&ctx, hf.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_pitch_shift_transform_new(
    sample_rate: u32,
    cfg: *const SynopAudioStftConfig,
    out_handle: *mut *mut SynopAudioPitchShiftTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let c = decode_stft_config(require_non_null(cfg, "cfg")?)?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioPitchShiftTransformHandle::into_raw(PitchShiftTransform {
            sample_rate,
            stft: c,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_pitch_shift_transform_free(
    handle: *mut SynopAudioPitchShiftTransformHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioPitchShiftTransformHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_audio_pitch_shift_transform_shift(
    handle: *const SynopAudioPitchShiftTransformHandle,
    waveform: *const f32,
    len: usize,
    n_steps: f32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let w = require_slice(waveform, len, "waveform")?;
        let out = h.inner.shift(w, n_steps).map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_time_stretch_transform_new(
    hop_length: u32,
    out_handle: *mut *mut SynopAudioTimeStretchTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopAudioTimeStretchTransformHandle::into_raw(TimeStretchTransform {
            hop_length: hop_length as usize,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_time_stretch_transform_free(
    handle: *mut SynopAudioTimeStretchTransformHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopAudioTimeStretchTransformHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_time_stretch_transform_stretch(
    handle: *const SynopAudioTimeStretchTransformHandle,
    real: *const f64,
    imag: *const f64,
    spec_len: usize,
    n_frames: u32,
    n_bins: u32,
    rate: f32,
    out_real: *mut f64,
    out_imag: *mut f64,
    cap: usize,
    out_len: *mut usize,
    out_num_frames: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let spec = read_complex_buf(real, imag, spec_len)?;
        let (nf, out_spec) = h
            .inner
            .stretch(&spec, n_frames as usize, n_bins as usize, rate)
            .map_err(map_compute_err)?;
        if let Some(onf) = NonNull::new(out_num_frames) {
            // SAFETY: `onf` is non-null and writable per C API contract.
            unsafe {
                *onf.as_ptr() = nf as u32;
            }
        }
        write_complex_buf(&out_spec, out_real, out_imag, cap, out_len)
    })
}
