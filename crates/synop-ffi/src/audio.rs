//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 3 Audio Ecosystem
//! (`synop-audio`, 42/42 `pub use` parity).
//!
//! Exposes all 24 spectral & waveform DSP kernels (`stft`, `istft`, `stft_ex`, `istft_ex`,
//! `stft_batch`, `istft_batch`, `mel_filterbank_ex`, `mel_filterbank_matrix`,
//! `log_mel_spectrogram`, `amplitude_to_db`, `dct_ii_matrix`, `mfcc`, `compute_deltas`,
//! `griffin_lim`, `resample_sinc`, `preemphasis`, `mu_law_encode`, `mu_law_decode`,
//! `spec_augment`, `spec_augment_batch`, `cmvn_normalize`, `pitch_shift_waveform`,
//! `time_stretch_complex`, `rnnt_loss_fwd_bwd`), all 10 acoustic frontends/transforms,
//! and all 4 speech/codec neural models (`ConformerBlock`, `RnntTransducerModel`,
//! `ResidualVectorQuantizer`, `FsqQuantizer`).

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
    time_stretch_complex as rust_time_stretch_complex, CmvnTransform, ConformerBlock, DbScaleKind,
    FsqQuantizer, GriffinLimVocoder, LogMelFrontend, MelScaleKind, MfccFrontend, MuLawCodec,
    PitchShiftTransform, ResidualVectorQuantizer, RnntTransducerModel, SincResampler,
    SpecAugmentTransform, SpectrogramController, StftConfig, StftPadMode, TimeStretchTransform,
};
use synop_compute::special_domain_ops::{WindowKind, C64};
use synop_nn::SplitMix64;

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// C99 Tag Constants
// ============================================================================

pub const SYNOP_AUDIO_WINDOW_HANN: u32 = 0;
pub const SYNOP_AUDIO_WINDOW_HAMMING: u32 = 1;
pub const SYNOP_AUDIO_WINDOW_BLACKMAN: u32 = 2;
pub const SYNOP_AUDIO_WINDOW_RECTANGULAR: u32 = 3;

pub const SYNOP_AUDIO_MEL_HTK: u32 = 0;
pub const SYNOP_AUDIO_MEL_SLANEY: u32 = 1;

pub const SYNOP_AUDIO_DB_POWER: u32 = 0;
pub const SYNOP_AUDIO_DB_MAGNITUDE: u32 = 1;

pub const SYNOP_AUDIO_STFT_PAD_REFLECT: u32 = 0;
pub const SYNOP_AUDIO_STFT_PAD_CONSTANT_ZERO: u32 = 1;

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD STFT configuration (`20` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopAudioStftConfig {
    pub n_fft: u32,
    pub hop_length: u32,
    pub window_kind: u32,
    pub pad_mode: u32,
    pub center: u8,
    pub normalized: u8,
    pub _pad0: [u8; 2],
}

/// C99 POD audio catalog anchoring all 42 `synop-audio` `pub use` symbols (`72` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopAudioCatalog {
    pub pub_use_symbol_count: u32,
    pub dsp_fn_count: u32,
    pub frontend_count: u32,
    pub model_count: u32,
    pub cmvn_transform_bytes: u32,
    pub griffin_lim_vocoder_bytes: u32,
    pub log_mel_frontend_bytes: u32,
    pub mfcc_frontend_bytes: u32,
    pub mu_law_codec_bytes: u32,
    pub pitch_shift_transform_bytes: u32,
    pub sinc_resampler_bytes: u32,
    pub spec_augment_transform_bytes: u32,
    pub spectrogram_controller_bytes: u32,
    pub time_stretch_transform_bytes: u32,
    pub conformer_block_bytes: u32,
    pub fsq_quantizer_bytes: u32,
    pub rvq_bytes: u32,
    pub rnnt_model_bytes: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopAudioStftConfig>() == 20);
    assert!(!core::mem::needs_drop::<SynopAudioStftConfig>());
    assert!(core::mem::size_of::<SynopAudioCatalog>() == 72);
    assert!(!core::mem::needs_drop::<SynopAudioCatalog>());
};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn decode_window(tag: u32) -> FfiResult<WindowKind> {
    match tag {
        SYNOP_AUDIO_WINDOW_HANN => Ok(WindowKind::Hann),
        SYNOP_AUDIO_WINDOW_HAMMING => Ok(WindowKind::Hamming),
        SYNOP_AUDIO_WINDOW_BLACKMAN => Ok(WindowKind::Blackman),
        SYNOP_AUDIO_WINDOW_RECTANGULAR => Ok(WindowKind::Rectangular),
        other => Err((SYNOP_ERR_INVALID_ARG, format!("unknown WindowKind tag {other}"))),
    }
}

#[inline]
fn decode_mel_scale(tag: u32) -> FfiResult<MelScaleKind> {
    match tag {
        SYNOP_AUDIO_MEL_HTK => Ok(MelScaleKind::Htk),
        SYNOP_AUDIO_MEL_SLANEY => Ok(MelScaleKind::Slaney),
        other => Err((SYNOP_ERR_INVALID_ARG, format!("unknown MelScaleKind tag {other}"))),
    }
}

#[inline]
fn decode_db_scale(tag: u32) -> FfiResult<DbScaleKind> {
    match tag {
        SYNOP_AUDIO_DB_POWER => Ok(DbScaleKind::Power),
        SYNOP_AUDIO_DB_MAGNITUDE => Ok(DbScaleKind::Magnitude),
        other => Err((SYNOP_ERR_INVALID_ARG, format!("unknown DbScaleKind tag {other}"))),
    }
}

#[inline]
fn decode_stft_pad_mode(tag: u32) -> FfiResult<StftPadMode> {
    match tag {
        SYNOP_AUDIO_STFT_PAD_REFLECT => Ok(StftPadMode::Reflect),
        SYNOP_AUDIO_STFT_PAD_CONSTANT_ZERO => Ok(StftPadMode::ConstantZero),
        other => Err((SYNOP_ERR_INVALID_ARG, format!("unknown StftPadMode tag {other}"))),
    }
}

#[inline]
fn decode_stft_config(cfg: &SynopAudioStftConfig) -> FfiResult<StftConfig> {
    Ok(StftConfig {
        n_fft: cfg.n_fft as usize,
        hop_length: cfg.hop_length as usize,
        window: decode_window(cfg.window_kind)?,
        center: cfg.center != 0,
        pad_mode: decode_stft_pad_mode(cfg.pad_mode)?,
        normalized: cfg.normalized != 0,
    })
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

#[inline]
fn write_complex_buf(
    spec: &[C64],
    out_real: *mut f64,
    out_imag: *mut f64,
    cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = spec.len();
        }
    }
    if out_real.is_null() && out_imag.is_null() && cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "out_real, out_imag, and out_len are all null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst_re = require_slice_mut(out_real, cap, "out_real")?;
    let dst_im = require_slice_mut(out_imag, cap, "out_imag")?;
    if cap < spec.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("complex output capacity {cap} < required {}", spec.len()),
        ));
    }
    for (i, c) in spec.iter().enumerate() {
        dst_re[i] = c.re;
        dst_im[i] = c.im;
    }
    Ok(())
}

#[inline]
fn read_complex_buf(real: *const f64, imag: *const f64, len: usize) -> FfiResult<Vec<C64>> {
    let re = require_slice(real, len, "real")?;
    let im = require_slice(imag, len, "imag")?;
    Ok(re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| C64::new(r, i))
        .collect())
}

// ============================================================================
// Opaque 8-Byte RAII Handles (10 Frontends + 4 Models)
// ============================================================================

pub struct SynopAudioLogMelFrontendHandle {
    inner: LogMelFrontend,
}
impl SynopAudioLogMelFrontendHandle {
    fn into_raw(inner: LogMelFrontend) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioMfccFrontendHandle {
    inner: MfccFrontend,
}
impl SynopAudioMfccFrontendHandle {
    fn into_raw(inner: MfccFrontend) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioSpectrogramControllerHandle {
    inner: SpectrogramController,
}
impl SynopAudioSpectrogramControllerHandle {
    fn into_raw(inner: SpectrogramController) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioSpecAugmentTransformHandle {
    inner: SpecAugmentTransform,
}
impl SynopAudioSpecAugmentTransformHandle {
    fn into_raw(inner: SpecAugmentTransform) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioGriffinLimVocoderHandle {
    inner: GriffinLimVocoder,
}
impl SynopAudioGriffinLimVocoderHandle {
    fn into_raw(inner: GriffinLimVocoder) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioSincResamplerHandle {
    inner: SincResampler,
}
impl SynopAudioSincResamplerHandle {
    fn into_raw(inner: SincResampler) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioMuLawCodecHandle {
    inner: MuLawCodec,
}
impl SynopAudioMuLawCodecHandle {
    fn into_raw(inner: MuLawCodec) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioCmvnTransformHandle {
    inner: CmvnTransform,
}
impl SynopAudioCmvnTransformHandle {
    fn into_raw(inner: CmvnTransform) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioPitchShiftTransformHandle {
    inner: PitchShiftTransform,
}
impl SynopAudioPitchShiftTransformHandle {
    fn into_raw(inner: PitchShiftTransform) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioTimeStretchTransformHandle {
    inner: TimeStretchTransform,
}
impl SynopAudioTimeStretchTransformHandle {
    fn into_raw(inner: TimeStretchTransform) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioConformerBlockHandle {
    inner: ConformerBlock,
}
impl SynopAudioConformerBlockHandle {
    fn into_raw(inner: ConformerBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioRnntModelHandle {
    inner: RnntTransducerModel,
}
impl SynopAudioRnntModelHandle {
    fn into_raw(inner: RnntTransducerModel) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioRvqHandle {
    inner: ResidualVectorQuantizer,
}
impl SynopAudioRvqHandle {
    fn into_raw(inner: ResidualVectorQuantizer) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioFsqHandle {
    inner: FsqQuantizer,
}
impl SynopAudioFsqHandle {
    fn into_raw(inner: FsqQuantizer) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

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
