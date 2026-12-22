use core::ptr::NonNull;

use synop_audio::{
    amplitude_to_db as rust_amplitude_to_db, cmvn_normalize as rust_cmvn_normalize,
    compute_deltas as rust_compute_deltas, dct_ii_matrix as rust_dct_ii_matrix,
    griffin_lim as rust_griffin_lim, istft as rust_istft, istft_batch as rust_istft_batch,
    istft_ex as rust_istft_ex, log_mel_spectrogram as rust_log_mel_spectrogram,
    mel_filterbank_ex as rust_mel_filterbank_ex,
    mel_filterbank_matrix as rust_mel_filterbank_matrix, mfcc as rust_mfcc,
    mu_law_decode as rust_mu_law_decode, mu_law_encode as rust_mu_law_encode,
    pitch_shift_waveform as rust_pitch_shift_waveform, preemphasis as rust_preemphasis,
    resample_sinc as rust_resample_sinc, rnnt_loss_fwd_bwd as rust_rnnt_loss_fwd_bwd,
    spec_augment as rust_spec_augment, spec_augment_batch as rust_spec_augment_batch,
    stft as rust_stft, stft_batch as rust_stft_batch, stft_ex as rust_stft_ex,
    time_stretch_complex as rust_time_stretch_complex,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice,
};

use super::types::{
    SynopAudioStftConfig, decode_db_scale, decode_mel_scale, decode_stft_config, decode_window,
    read_complex_buf, write_complex_buf, write_f32_buf, write_u32_buf,
};

// ============================================================================
// 1. Spectral & Waveform DSP (24 Functions)
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_stft(
    signal: *const f32,
    sig_len: usize,
    n_fft: u32,
    hop_length: u32,
    window_kind: u32,
    out_real: *mut f64,
    out_imag: *mut f64,
    cap: usize,
    out_len: *mut usize,
    out_num_frames: *mut u32,
    out_num_bins: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let sig = require_slice(signal, sig_len, "signal")?;
        let wk = decode_window(window_kind)?;
        let (nf, nb, spec) =
            rust_stft(sig, n_fft as usize, hop_length as usize, wk).map_err(map_compute_err)?;
        if let Some(onf) = NonNull::new(out_num_frames) {
            // SAFETY: `onf` is non-null and writable per C API contract.
            unsafe {
                *onf.as_ptr() = nf as u32;
            }
        }
        if let Some(onb) = NonNull::new(out_num_bins) {
            // SAFETY: `onb` is non-null and writable per C API contract.
            unsafe {
                *onb.as_ptr() = nb as u32;
            }
        }
        write_complex_buf(&spec, out_real, out_imag, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_istft(
    real: *const f64,
    imag: *const f64,
    spec_len: usize,
    num_frames: u32,
    n_fft: u32,
    hop_length: u32,
    window_kind: u32,
    out_signal: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let spec = read_complex_buf(real, imag, spec_len)?;
        let wk = decode_window(window_kind)?;
        let out = rust_istft(
            &spec,
            num_frames as usize,
            n_fft as usize,
            hop_length as usize,
            wk,
        )
        .map_err(map_compute_err)?;
        write_f32_buf(&out, out_signal, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_stft_ex(
    signal: *const f32,
    sig_len: usize,
    cfg: *const SynopAudioStftConfig,
    out_real: *mut f64,
    out_imag: *mut f64,
    cap: usize,
    out_len: *mut usize,
    out_num_frames: *mut u32,
    out_num_bins: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let sig = require_slice(signal, sig_len, "signal")?;
        let c = decode_stft_config(require_non_null(cfg, "cfg")?)?;
        let (nf, nb, spec) = rust_stft_ex(sig, c).map_err(map_compute_err)?;
        if let Some(onf) = NonNull::new(out_num_frames) {
            // SAFETY: `onf` is non-null and writable per C API contract.
            unsafe {
                *onf.as_ptr() = nf as u32;
            }
        }
        if let Some(onb) = NonNull::new(out_num_bins) {
            // SAFETY: `onb` is non-null and writable per C API contract.
            unsafe {
                *onb.as_ptr() = nb as u32;
            }
        }
        write_complex_buf(&spec, out_real, out_imag, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_istft_ex(
    real: *const f64,
    imag: *const f64,
    spec_len: usize,
    num_frames: u32,
    cfg: *const SynopAudioStftConfig,
    has_orig_len: bool,
    orig_len: u32,
    out_signal: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let spec = read_complex_buf(real, imag, spec_len)?;
        let c = decode_stft_config(require_non_null(cfg, "cfg")?)?;
        let olen = if has_orig_len {
            Some(orig_len as usize)
        } else {
            None
        };
        let out = rust_istft_ex(&spec, num_frames as usize, c, olen).map_err(map_compute_err)?;
        write_f32_buf(&out, out_signal, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_stft_batch(
    signals: *const f32,
    total_len: usize,
    batch: u32,
    sig_len: u32,
    cfg: *const SynopAudioStftConfig,
    out_real: *mut f64,
    out_imag: *mut f64,
    cap: usize,
    out_len: *mut usize,
    out_num_frames: *mut u32,
    out_num_bins: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let sigs = require_slice(signals, total_len, "signals")?;
        let c = decode_stft_config(require_non_null(cfg, "cfg")?)?;
        let (nf, nb, spec) =
            rust_stft_batch(sigs, batch as usize, sig_len as usize, c).map_err(map_compute_err)?;
        if let Some(onf) = NonNull::new(out_num_frames) {
            // SAFETY: `onf` is non-null and writable per C API contract.
            unsafe {
                *onf.as_ptr() = nf as u32;
            }
        }
        if let Some(onb) = NonNull::new(out_num_bins) {
            // SAFETY: `onb` is non-null and writable per C API contract.
            unsafe {
                *onb.as_ptr() = nb as u32;
            }
        }
        write_complex_buf(&spec, out_real, out_imag, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_istft_batch(
    real: *const f64,
    imag: *const f64,
    spec_len: usize,
    batch: u32,
    n_frames: u32,
    cfg: *const SynopAudioStftConfig,
    has_orig_len: bool,
    orig_len: u32,
    out_signals: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let spec = read_complex_buf(real, imag, spec_len)?;
        let c = decode_stft_config(require_non_null(cfg, "cfg")?)?;
        let nf = n_frames as usize;
        let target_len = if has_orig_len {
            orig_len as usize
        } else {
            nf.saturating_sub(1) * c.hop_length + c.n_fft
        };
        let out = rust_istft_batch(&spec, batch as usize, nf, c, target_len)
            .map_err(map_compute_err)?;
        write_f32_buf(&out, out_signals, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_mel_filterbank_ex(
    sample_rate: f32,
    n_fft: u32,
    n_mels: u32,
    f_min: f32,
    f_max: f32,
    mel_scale: u32,
    slaney_norm: bool,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let sk = decode_mel_scale(mel_scale)?;
        let out = rust_mel_filterbank_ex(
            sample_rate,
            n_fft as usize,
            n_mels as usize,
            f_min,
            f_max,
            sk,
            slaney_norm,
        );
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_mel_filterbank_matrix(
    sample_rate: f64,
    n_fft: u32,
    n_mels: u32,
    f_min: f64,
    f_max: f64,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out = rust_mel_filterbank_matrix(
            sample_rate,
            n_fft as usize,
            n_mels as usize,
            f_min,
            f_max,
        )
        .map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_log_mel_spectrogram(
    signal: *const f32,
    sig_len: usize,
    sample_rate: f64,
    n_fft: u32,
    hop_length: u32,
    n_mels: u32,
    eps: f32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let sig = require_slice(signal, sig_len, "signal")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_log_mel_spectrogram(
            &ctx,
            sig,
            sample_rate,
            n_fft as usize,
            hop_length as usize,
            n_mels as usize,
            eps,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_amplitude_to_db(
    data: *const f32,
    len: usize,
    db_scale: u32,
    amin: f32,
    has_top_db: bool,
    top_db: f32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let xs = require_slice(data, len, "data")?;
        let dk = decode_db_scale(db_scale)?;
        let tdb = if has_top_db { Some(top_db) } else { None };
        let out = rust_amplitude_to_db(xs, dk, amin, tdb);
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_dct_ii_matrix(
    n_mfcc: u32,
    n_mels: u32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out = rust_dct_ii_matrix(n_mfcc as usize, n_mels as usize);
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_mfcc(
    signal: *const f32,
    sig_len: usize,
    sample_rate: f32,
    n_fft: u32,
    hop_length: u32,
    n_mels: u32,
    n_mfcc: u32,
    f_min: f32,
    f_max: f32,
    mel_scale: u32,
    has_top_db: bool,
    top_db: f32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
    out_num_frames: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let sig = require_slice(signal, sig_len, "signal")?;
        let sk = decode_mel_scale(mel_scale)?;
        let tdb = if has_top_db { Some(top_db) } else { None };
        let (data, nf) = rust_mfcc(
            sig,
            sample_rate,
            n_fft as usize,
            hop_length as usize,
            n_mels as usize,
            n_mfcc as usize,
            f_min,
            f_max,
            sk,
            tdb,
        )
        .map_err(map_compute_err)?;
        if let Some(onf) = NonNull::new(out_num_frames) {
            // SAFETY: `onf` is non-null and writable per C API contract.
            unsafe {
                *onf.as_ptr() = nf as u32;
            }
        }
        write_f32_buf(&data, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_compute_deltas(
    feats: *const f32,
    len: usize,
    n_frames: u32,
    feat_dim: u32,
    win_length: u32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let fs = require_slice(feats, len, "feats")?;
        let expected = (n_frames as usize).saturating_mul(feat_dim as usize);
        if fs.len() != expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("compute_deltas: expected {expected} elements, got {}", fs.len()),
            ));
        }
        let out = rust_compute_deltas(
            fs,
            n_frames as usize,
            feat_dim as usize,
            win_length as usize,
        );
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_griffin_lim(
    magnitude: *const f32,
    mag_len: usize,
    n_frames: u32,
    n_fft: u32,
    hop_length: u32,
    n_iter: u32,
    momentum: f32,
    seed: u64,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let mag = require_slice(magnitude, mag_len, "magnitude")?;
        let out = rust_griffin_lim(
            mag,
            n_frames as usize,
            n_fft as usize,
            hop_length as usize,
            n_iter as usize,
            momentum,
            seed,
        )
        .map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_resample_sinc(
    signal: *const f32,
    sig_len: usize,
    orig_freq: u32,
    new_freq: u32,
    lowpass_filter_width: u32,
    rolloff: f32,
    kaiser_beta: f32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let sig = require_slice(signal, sig_len, "signal")?;
        let out = rust_resample_sinc(
            sig,
            orig_freq,
            new_freq,
            lowpass_filter_width as usize,
            rolloff,
            kaiser_beta,
        )
        .map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_preemphasis(
    signal: *const f32,
    sig_len: usize,
    coeff: f32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let sig = require_slice(signal, sig_len, "signal")?;
        let out = rust_preemphasis(sig, coeff);
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_mu_law_encode(
    signal: *const f32,
    sig_len: usize,
    quantization_channels: u32,
    out_codes: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let sig = require_slice(signal, sig_len, "signal")?;
        let codes = rust_mu_law_encode(sig, quantization_channels as usize);
        write_u32_buf(&codes, out_codes, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_audio_mu_law_decode(
    codes: *const u32,
    codes_len: usize,
    quantization_channels: u32,
    out_signal: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let cs = require_slice(codes, codes_len, "codes")?;
        let out = rust_mu_law_decode(cs, quantization_channels as usize);
        write_f32_buf(&out, out_signal, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_spec_augment(
    spec: *const f32,
    spec_len: usize,
    n_frames: u32,
    n_bins: u32,
    freq_mask_param: u32,
    num_freq_masks: u32,
    time_mask_param: u32,
    num_time_masks: u32,
    mask_value: f32,
    seed: u64,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let sp = require_slice(spec, spec_len, "spec")?;
        let expected = (n_frames as usize).saturating_mul(n_bins as usize);
        if sp.len() != expected {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("spec_augment: expected {expected} elements, got {}", sp.len()),
            ));
        }
        let out = rust_spec_augment(
            sp,
            n_frames as usize,
            n_bins as usize,
            freq_mask_param as usize,
            num_freq_masks as usize,
            time_mask_param as usize,
            num_time_masks as usize,
            mask_value,
            seed,
        );
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_spec_augment_batch(
    specs: *const f32,
    specs_len: usize,
    batch: u32,
    n_frames: u32,
    n_bins: u32,
    time_warp_w: u32,
    freq_mask_param: u32,
    num_freq_masks: u32,
    time_mask_param: u32,
    num_time_masks: u32,
    mask_value: f32,
    seed: u64,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let sp = require_slice(specs, specs_len, "specs")?;
        let out = rust_spec_augment_batch(
            sp,
            batch as usize,
            n_frames as usize,
            n_bins as usize,
            time_warp_w as usize,
            freq_mask_param as usize,
            num_freq_masks as usize,
            time_mask_param as usize,
            num_time_masks as usize,
            mask_value,
            seed,
        )
        .map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_cmvn_normalize(
    feats: *const f32,
    feats_len: usize,
    batch: u32,
    n_frames: u32,
    feat_dim: u32,
    norm_var: bool,
    eps: f32,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let fs = require_slice(feats, feats_len, "feats")?;
        let out = rust_cmvn_normalize(
            fs,
            batch as usize,
            n_frames as usize,
            feat_dim as usize,
            norm_var,
            eps,
        )
        .map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_pitch_shift_waveform(
    signal: *const f32,
    sig_len: usize,
    sample_rate: u32,
    n_steps: f32,
    cfg: *const SynopAudioStftConfig,
    out_buf: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let sig = require_slice(signal, sig_len, "signal")?;
        let c = decode_stft_config(require_non_null(cfg, "cfg")?)?;
        let out = rust_pitch_shift_waveform(sig, sample_rate, n_steps, c).map_err(map_compute_err)?;
        write_f32_buf(&out, out_buf, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_time_stretch_complex(
    real: *const f64,
    imag: *const f64,
    spec_len: usize,
    n_frames: u32,
    n_bins: u32,
    hop_length: u32,
    rate: f32,
    out_real: *mut f64,
    out_imag: *mut f64,
    cap: usize,
    out_len: *mut usize,
    out_num_frames: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let spec = read_complex_buf(real, imag, spec_len)?;
        let (out_nf, out_spec) = rust_time_stretch_complex(
            &spec,
            n_frames as usize,
            n_bins as usize,
            hop_length as usize,
            rate,
        )
        .map_err(map_compute_err)?;
        if let Some(onf) = NonNull::new(out_num_frames) {
            // SAFETY: `onf` is non-null and writable per C API contract.
            unsafe {
                *onf.as_ptr() = out_nf as u32;
            }
        }
        write_complex_buf(&out_spec, out_real, out_imag, cap, out_len)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_audio_rnnt_loss_fwd_bwd(
    logits: *const SynopTensorHandle,
    targets: *const i32,
    targets_len: usize,
    logit_lens: *const i32,
    batch: usize,
    target_lens: *const i32,
    blank_id: i32,
    out_loss: *mut f32,
    out_grad: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let tg = require_slice(targets, targets_len, "targets")?;
        let ll = require_slice(logit_lens, batch, "logit_lens")?;
        let tl = require_slice(target_lens, batch, "target_lens")?;
        let loss_ref = require_non_null_mut(out_loss, "out_loss")?;
        let grad_slot = require_non_null_mut(out_grad, "out_grad")?;
        let ctx = cpu_ctx()?;
        let (loss, grad) = rust_rnnt_loss_fwd_bwd(&ctx, hl.as_dense(), tg, ll, tl, blank_id)
            .map_err(map_compute_err)?;
        *loss_ref = loss;
        *grad_slot = SynopTensorHandle::into_raw(grad);
        Ok(())
    })
}
