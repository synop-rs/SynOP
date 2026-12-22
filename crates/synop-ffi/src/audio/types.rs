use core::ptr::NonNull;

use synop_audio::{
    CmvnTransform, ConformerBlock, DbScaleKind, FsqQuantizer, GriffinLimVocoder, LogMelFrontend,
    MelScaleKind, MfccFrontend, MuLawCodec, PitchShiftTransform, ResidualVectorQuantizer,
    RnntTransducerModel, SincResampler, SpecAugmentTransform, SpectrogramController, StftConfig,
    StftPadMode, TimeStretchTransform,
};
use synop_compute::special_domain_ops::{
    C64, WindowKind,
};

use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, require_slice, require_slice_mut,
};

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
pub(super) fn decode_window(tag: u32) -> FfiResult<WindowKind> {
    match tag {
        SYNOP_AUDIO_WINDOW_HANN => Ok(WindowKind::Hann),
        SYNOP_AUDIO_WINDOW_HAMMING => Ok(WindowKind::Hamming),
        SYNOP_AUDIO_WINDOW_BLACKMAN => Ok(WindowKind::Blackman),
        SYNOP_AUDIO_WINDOW_RECTANGULAR => Ok(WindowKind::Rectangular),
        other => Err((SYNOP_ERR_INVALID_ARG, format!("unknown WindowKind tag {other}"))),
    }
}

#[inline]
pub(super) fn decode_mel_scale(tag: u32) -> FfiResult<MelScaleKind> {
    match tag {
        SYNOP_AUDIO_MEL_HTK => Ok(MelScaleKind::Htk),
        SYNOP_AUDIO_MEL_SLANEY => Ok(MelScaleKind::Slaney),
        other => Err((SYNOP_ERR_INVALID_ARG, format!("unknown MelScaleKind tag {other}"))),
    }
}

#[inline]
pub(super) fn decode_db_scale(tag: u32) -> FfiResult<DbScaleKind> {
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
pub(super) fn decode_stft_config(cfg: &SynopAudioStftConfig) -> FfiResult<StftConfig> {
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

#[inline]
pub(super) fn write_complex_buf(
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
pub(super) fn read_complex_buf(real: *const f64, imag: *const f64, len: usize) -> FfiResult<Vec<C64>> {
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
    pub(super) inner: LogMelFrontend,
}
impl SynopAudioLogMelFrontendHandle {
    pub(super) fn into_raw(inner: LogMelFrontend) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioMfccFrontendHandle {
    pub(super) inner: MfccFrontend,
}
impl SynopAudioMfccFrontendHandle {
    pub(super) fn into_raw(inner: MfccFrontend) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioSpectrogramControllerHandle {
    pub(super) inner: SpectrogramController,
}
impl SynopAudioSpectrogramControllerHandle {
    pub(super) fn into_raw(inner: SpectrogramController) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioSpecAugmentTransformHandle {
    pub(super) inner: SpecAugmentTransform,
}
impl SynopAudioSpecAugmentTransformHandle {
    pub(super) fn into_raw(inner: SpecAugmentTransform) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioGriffinLimVocoderHandle {
    pub(super) inner: GriffinLimVocoder,
}
impl SynopAudioGriffinLimVocoderHandle {
    pub(super) fn into_raw(inner: GriffinLimVocoder) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioSincResamplerHandle {
    pub(super) inner: SincResampler,
}
impl SynopAudioSincResamplerHandle {
    pub(super) fn into_raw(inner: SincResampler) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioMuLawCodecHandle {
    pub(super) inner: MuLawCodec,
}
impl SynopAudioMuLawCodecHandle {
    pub(super) fn into_raw(inner: MuLawCodec) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioCmvnTransformHandle {
    pub(super) inner: CmvnTransform,
}
impl SynopAudioCmvnTransformHandle {
    pub(super) fn into_raw(inner: CmvnTransform) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioPitchShiftTransformHandle {
    pub(super) inner: PitchShiftTransform,
}
impl SynopAudioPitchShiftTransformHandle {
    pub(super) fn into_raw(inner: PitchShiftTransform) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioTimeStretchTransformHandle {
    pub(super) inner: TimeStretchTransform,
}
impl SynopAudioTimeStretchTransformHandle {
    pub(super) fn into_raw(inner: TimeStretchTransform) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioConformerBlockHandle {
    pub(super) inner: ConformerBlock,
}
impl SynopAudioConformerBlockHandle {
    pub(super) fn into_raw(inner: ConformerBlock) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioRnntModelHandle {
    pub(super) inner: RnntTransducerModel,
}
impl SynopAudioRnntModelHandle {
    pub(super) fn into_raw(inner: RnntTransducerModel) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioRvqHandle {
    pub(super) inner: ResidualVectorQuantizer,
}
impl SynopAudioRvqHandle {
    pub(super) fn into_raw(inner: ResidualVectorQuantizer) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

pub struct SynopAudioFsqHandle {
    pub(super) inner: FsqQuantizer,
}
impl SynopAudioFsqHandle {
    pub(super) fn into_raw(inner: FsqQuantizer) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}
