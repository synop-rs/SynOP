//! Layer 3 (`synop-audio`) Node-API v9 bindings (100.0% `synop-audio` 42 `pub use` & Python parity):
//! - Spectral DSP: `audio_stft`, `audio_istft`, `audio_stft_ex`, `audio_istft_ex`,
//!   `audio_stft_batch`, `audio_istft_batch`, `audio_mel_filterbank`,
//!   `audio_mel_filterbank_matrix`, `audio_log_mel_spectrogram`, `audio_amplitude_to_db`,
//!   `audio_dct_ii_matrix`, `audio_mfcc`, `audio_compute_deltas`, `audio_griffin_lim`,
//!   `audio_resample_sinc`, `audio_preemphasis`, `audio_mu_law_encode`, `audio_mu_law_decode`,
//!   `audio_spec_augment`, `audio_spec_augment_batch`, `audio_cmvn_normalize`,
//!   `audio_pitch_shift_waveform`, `audio_time_stretch_complex`, `audio_rnnt_loss_fwd_bwd`
//! - Frontends & Transforms: `NativeLogMelFrontend`, `NativeMfccFrontend`,
//!   `NativeSpectrogramController`, `NativeSpecAugmentTransform`, `NativeGriffinLimVocoder`,
//!   `NativeSincResampler`, `NativeMuLawCodec`, `NativeCmvnTransform`,
//!   `NativePitchShiftTransform`, `NativeTimeStretchTransform`
//! - Speech & Audio Codec Models: `NativeConformerBlock`, `NativeRnntTransducerModel`,
//!   `NativeResidualVectorQuantizer`, `NativeFsqQuantizer`

use napi::bindgen_prelude::*;
use napi_derive::napi;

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

use crate::{compute_err, cpu_ctx, NativeTensor};

fn parse_window(name: &str) -> Result<WindowKind> {
    match name.to_ascii_lowercase().as_str() {
        "hann" => Ok(WindowKind::Hann),
        "hamming" => Ok(WindowKind::Hamming),
        "blackman" => Ok(WindowKind::Blackman),
        "rectangular" | "rect" => Ok(WindowKind::Rectangular),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown window '{other}'"),
        )),
    }
}

fn parse_mel_scale(name: &str) -> Result<MelScaleKind> {
    match name.to_ascii_lowercase().as_str() {
        "htk" => Ok(MelScaleKind::Htk),
        "slaney" => Ok(MelScaleKind::Slaney),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown mel scale '{other}'"),
        )),
    }
}

fn parse_db_scale(name: &str) -> Result<DbScaleKind> {
    match name.to_ascii_lowercase().as_str() {
        "power" => Ok(DbScaleKind::Power),
        "magnitude" => Ok(DbScaleKind::Magnitude),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown db scale '{other}'"),
        )),
    }
}

fn parse_stft_pad_mode(name: &str) -> Result<StftPadMode> {
    match name.to_ascii_lowercase().as_str() {
        "reflect" => Ok(StftPadMode::Reflect),
        "constant" | "zero" => Ok(StftPadMode::ConstantZero),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown pad_mode '{other}'"),
        )),
    }
}

fn build_stft_cfg(
    n_fft: u32,
    hop_length: u32,
    window: Option<String>,
    center: Option<bool>,
    pad_mode: Option<String>,
    normalized: Option<bool>,
) -> Result<StftConfig> {
    Ok(StftConfig {
        n_fft: n_fft as usize,
        hop_length: hop_length as usize,
        window: parse_window(window.as_deref().unwrap_or("hann"))?,
        center: center.unwrap_or(true),
        pad_mode: parse_stft_pad_mode(pad_mode.as_deref().unwrap_or("reflect"))?,
        normalized: normalized.unwrap_or(false),
    })
}

#[napi(object)]
pub struct StftResult {
    pub num_frames: u32,
    pub num_bins: u32,
    pub real: Float64Array,
    pub imag: Float64Array,
}

#[napi]
pub fn audio_stft(
    signal: Float32Array,
    n_fft: u32,
    hop_length: u32,
    window: Option<String>,
) -> Result<StftResult> {
    let wk = parse_window(window.as_deref().unwrap_or("hann"))?;
    let (nf, nb, spec) =
        rust_stft(signal.as_ref(), n_fft as usize, hop_length as usize, wk).map_err(compute_err)?;
    Ok(StftResult {
        num_frames: nf as u32,
        num_bins: nb as u32,
        real: Float64Array::new(spec.iter().map(|c| c.re).collect()),
        imag: Float64Array::new(spec.iter().map(|c| c.im).collect()),
    })
}

#[napi]
pub fn audio_istft(
    real: Float64Array,
    imag: Float64Array,
    num_frames: u32,
    n_fft: u32,
    hop_length: u32,
    window: Option<String>,
) -> Result<Float32Array> {
    if real.len() != imag.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "real and imag length mismatch",
        ));
    }
    let wk = parse_window(window.as_deref().unwrap_or("hann"))?;
    let spec: Vec<C64> = real
        .as_ref()
        .iter()
        .zip(imag.as_ref().iter())
        .map(|(&re, &im)| C64::new(re, im))
        .collect();
    let out = rust_istft(
        &spec,
        num_frames as usize,
        n_fft as usize,
        hop_length as usize,
        wk,
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn audio_mel_filterbank(
    sample_rate: f64,
    n_fft: u32,
    n_mels: u32,
    f_min: Option<f64>,
    f_max: Option<f64>,
    scale: Option<String>,
    slaney_norm: Option<bool>,
) -> Result<Float32Array> {
    let sk = parse_mel_scale(scale.as_deref().unwrap_or("htk"))?;
    Ok(Float32Array::new(rust_mel_filterbank_ex(
        sample_rate as f32,
        n_fft as usize,
        n_mels as usize,
        f_min.unwrap_or(0.0) as f32,
        f_max.unwrap_or(0.0) as f32,
        sk,
        slaney_norm.unwrap_or(false),
    )))
}

#[napi]
pub fn audio_log_mel_spectrogram(
    signal: Float32Array,
    sample_rate: Option<f64>,
    n_fft: Option<u32>,
    hop_length: Option<u32>,
    n_mels: Option<u32>,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_log_mel_spectrogram(
        &ctx,
        signal.as_ref(),
        sample_rate.unwrap_or(16000.0),
        n_fft.unwrap_or(400) as usize,
        hop_length.unwrap_or(160) as usize,
        n_mels.unwrap_or(80) as usize,
        eps.unwrap_or(1e-10) as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

#[napi]
pub fn audio_amplitude_to_db(
    data: Float32Array,
    kind: Option<String>,
    amin: Option<f64>,
    top_db: Option<f64>,
) -> Result<Float32Array> {
    let dk = parse_db_scale(kind.as_deref().unwrap_or("power"))?;
    Ok(Float32Array::new(rust_amplitude_to_db(
        data.as_ref(),
        dk,
        amin.unwrap_or(1e-10) as f32,
        top_db.map(|v| v as f32),
    )))
}

#[napi(object)]
pub struct MfccResult {
    pub data: Float32Array,
    pub num_frames: u32,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn audio_mfcc(
    signal: Float32Array,
    sample_rate: Option<f64>,
    n_fft: Option<u32>,
    hop_length: Option<u32>,
    n_mels: Option<u32>,
    n_mfcc: Option<u32>,
    scale: Option<String>,
) -> Result<MfccResult> {
    let sk = parse_mel_scale(scale.as_deref().unwrap_or("slaney"))?;
    let (data, nf) = rust_mfcc(
        signal.as_ref(),
        sample_rate.unwrap_or(16000.0) as f32,
        n_fft.unwrap_or(400) as usize,
        hop_length.unwrap_or(160) as usize,
        n_mels.unwrap_or(40) as usize,
        n_mfcc.unwrap_or(13) as usize,
        0.0,
        0.0,
        sk,
        Some(80.0),
    )
    .map_err(compute_err)?;
    Ok(MfccResult {
        data: Float32Array::new(data),
        num_frames: nf as u32,
    })
}

#[napi]
pub fn audio_compute_deltas(
    feats: Float32Array,
    n_frames: u32,
    feat_dim: u32,
    win_length: Option<u32>,
) -> Float32Array {
    Float32Array::new(rust_compute_deltas(
        feats.as_ref(),
        n_frames as usize,
        feat_dim as usize,
        win_length.unwrap_or(5) as usize,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn audio_griffin_lim(
    magnitude: Float32Array,
    n_frames: u32,
    n_fft: u32,
    hop_length: u32,
    n_iter: Option<u32>,
    momentum: Option<f64>,
    seed: Option<BigInt>,
) -> Result<Float32Array> {
    let out = rust_griffin_lim(
        magnitude.as_ref(),
        n_frames as usize,
        n_fft as usize,
        hop_length as usize,
        n_iter.unwrap_or(32) as usize,
        momentum.unwrap_or(0.99) as f32,
        seed.map_or(42u64, |b| b.get_u64().1),
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn audio_resample_sinc(
    signal: Float32Array,
    orig_freq: u32,
    new_freq: u32,
    lowpass_filter_width: Option<u32>,
    rolloff: Option<f64>,
    kaiser_beta: Option<f64>,
) -> Result<Float32Array> {
    let out = rust_resample_sinc(
        signal.as_ref(),
        orig_freq,
        new_freq,
        lowpass_filter_width.unwrap_or(6) as usize,
        rolloff.unwrap_or(0.99) as f32,
        kaiser_beta.unwrap_or(14.769656) as f32,
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn audio_mu_law_encode(signal: Float32Array, quantization_channels: Option<u32>) -> Vec<u32> {
    rust_mu_law_encode(
        signal.as_ref(),
        quantization_channels.unwrap_or(256) as usize,
    )
}

#[napi]
pub fn audio_mu_law_decode(
    codes: Vec<u32>,
    quantization_channels: Option<u32>,
) -> Float32Array {
    Float32Array::new(rust_mu_law_decode(
        &codes,
        quantization_channels.unwrap_or(256) as usize,
    ))
}

#[napi]
pub fn audio_stft_ex(
    signal: Float32Array,
    n_fft: u32,
    hop_length: u32,
    window: Option<String>,
    center: Option<bool>,
    pad_mode: Option<String>,
    normalized: Option<bool>,
) -> Result<StftResult> {
    let cfg = build_stft_cfg(n_fft, hop_length, window, center, pad_mode, normalized)?;
    let (nf, nb, spec) = rust_stft_ex(signal.as_ref(), cfg).map_err(compute_err)?;
    Ok(StftResult {
        num_frames: nf as u32,
        num_bins: nb as u32,
        real: Float64Array::new(spec.iter().map(|c| c.re).collect()),
        imag: Float64Array::new(spec.iter().map(|c| c.im).collect()),
    })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn audio_istft_ex(
    real: Float64Array,
    imag: Float64Array,
    num_frames: u32,
    n_fft: u32,
    hop_length: u32,
    window: Option<String>,
    center: Option<bool>,
    pad_mode: Option<String>,
    normalized: Option<bool>,
    orig_len: Option<u32>,
) -> Result<Float32Array> {
    if real.len() != imag.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "real and imag length mismatch",
        ));
    }
    let cfg = build_stft_cfg(n_fft, hop_length, window, center, pad_mode, normalized)?;
    let spec: Vec<C64> = real
        .as_ref()
        .iter()
        .zip(imag.as_ref().iter())
        .map(|(&re, &im)| C64::new(re, im))
        .collect();
    let out = rust_istft_ex(
        &spec,
        num_frames as usize,
        cfg,
        orig_len.map(|v| v as usize),
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn audio_stft_batch(
    signals: Float32Array,
    batch: u32,
    sig_len: u32,
    n_fft: u32,
    hop_length: u32,
    window: Option<String>,
    center: Option<bool>,
    pad_mode: Option<String>,
    normalized: Option<bool>,
) -> Result<StftResult> {
    let cfg = build_stft_cfg(n_fft, hop_length, window, center, pad_mode, normalized)?;
    let (nf, nb, spec) =
        rust_stft_batch(signals.as_ref(), batch as usize, sig_len as usize, cfg)
            .map_err(compute_err)?;
    Ok(StftResult {
        num_frames: nf as u32,
        num_bins: nb as u32,
        real: Float64Array::new(spec.iter().map(|c| c.re).collect()),
        imag: Float64Array::new(spec.iter().map(|c| c.im).collect()),
    })
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn audio_istft_batch(
    real: Float64Array,
    imag: Float64Array,
    batch: u32,
    n_frames: u32,
    n_fft: u32,
    hop_length: u32,
    window: Option<String>,
    center: Option<bool>,
    pad_mode: Option<String>,
    normalized: Option<bool>,
    orig_len: Option<u32>,
) -> Result<Float32Array> {
    if real.len() != imag.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "real and imag length mismatch",
        ));
    }
    let cfg = build_stft_cfg(n_fft, hop_length, window, center, pad_mode, normalized)?;
    let spec: Vec<C64> = real
        .as_ref()
        .iter()
        .zip(imag.as_ref().iter())
        .map(|(&re, &im)| C64::new(re, im))
        .collect();
    let nf = n_frames as usize;
    let target_len = orig_len.map_or_else(
        || nf.saturating_sub(1) * (hop_length as usize) + (n_fft as usize),
        |v| v as usize,
    );
    let out = rust_istft_batch(&spec, batch as usize, nf, cfg, target_len).map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn audio_mel_filterbank_matrix(
    sample_rate: f64,
    n_fft: u32,
    n_mels: u32,
    f_min: Option<f64>,
    f_max: Option<f64>,
) -> Result<Float32Array> {
    let fmax = f_max.unwrap_or(sample_rate * 0.5);
    let out = rust_mel_filterbank_matrix(
        sample_rate,
        n_fft as usize,
        n_mels as usize,
        f_min.unwrap_or(0.0),
        fmax,
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn audio_dct_ii_matrix(n_mfcc: u32, n_mels: u32) -> Float32Array {
    Float32Array::new(rust_dct_ii_matrix(n_mfcc as usize, n_mels as usize))
}

#[napi]
pub fn audio_preemphasis(signal: Float32Array, coeff: Option<f64>) -> Float32Array {
    Float32Array::new(rust_preemphasis(
        signal.as_ref(),
        coeff.unwrap_or(0.97) as f32,
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn audio_spec_augment(
    spec: Float32Array,
    n_frames: u32,
    n_bins: u32,
    freq_mask_param: u32,
    num_freq_masks: u32,
    time_mask_param: u32,
    num_time_masks: u32,
    mask_value: Option<f64>,
    seed: Option<BigInt>,
) -> Float32Array {
    Float32Array::new(rust_spec_augment(
        spec.as_ref(),
        n_frames as usize,
        n_bins as usize,
        freq_mask_param as usize,
        num_freq_masks as usize,
        time_mask_param as usize,
        num_time_masks as usize,
        mask_value.unwrap_or(0.0) as f32,
        seed.map_or(42u64, |b| b.get_u64().1),
    ))
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn audio_spec_augment_batch(
    specs: Float32Array,
    batch: u32,
    n_frames: u32,
    n_bins: u32,
    freq_mask_param: u32,
    num_freq_masks: u32,
    time_mask_param: u32,
    num_time_masks: u32,
    mask_value: Option<f64>,
    seed: Option<BigInt>,
    time_warp_w: Option<u32>,
) -> Result<Float32Array> {
    let out = rust_spec_augment_batch(
        specs.as_ref(),
        batch as usize,
        n_frames as usize,
        n_bins as usize,
        time_warp_w.unwrap_or(0) as usize,
        freq_mask_param as usize,
        num_freq_masks as usize,
        time_mask_param as usize,
        num_time_masks as usize,
        mask_value.unwrap_or(0.0) as f32,
        seed.map_or(42u64, |b| b.get_u64().1),
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn audio_cmvn_normalize(
    feats: Float32Array,
    batch: u32,
    n_frames: u32,
    feat_dim: u32,
    norm_var: Option<bool>,
    eps: Option<f64>,
) -> Result<Float32Array> {
    let out = rust_cmvn_normalize(
        feats.as_ref(),
        batch as usize,
        n_frames as usize,
        feat_dim as usize,
        norm_var.unwrap_or(true),
        eps.unwrap_or(1e-5) as f32,
    )
    .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn audio_pitch_shift_waveform(
    signal: Float32Array,
    sample_rate: u32,
    n_steps: f64,
    n_fft: Option<u32>,
    hop_length: Option<u32>,
) -> Result<Float32Array> {
    let cfg = build_stft_cfg(
        n_fft.unwrap_or(512),
        hop_length.unwrap_or(128),
        None,
        Some(true),
        None,
        Some(false),
    )?;
    let out = rust_pitch_shift_waveform(signal.as_ref(), sample_rate, n_steps as f32, cfg)
        .map_err(compute_err)?;
    Ok(Float32Array::new(out))
}

#[napi(object)]
pub struct TimeStretchResult {
    pub num_frames: u32,
    pub real: Float64Array,
    pub imag: Float64Array,
}

#[napi]
pub fn audio_time_stretch_complex(
    real: Float64Array,
    imag: Float64Array,
    n_frames: u32,
    n_bins: u32,
    hop_length: u32,
    rate: f64,
) -> Result<TimeStretchResult> {
    if real.len() != imag.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "real and imag length mismatch",
        ));
    }
    let spec: Vec<C64> = real
        .as_ref()
        .iter()
        .zip(imag.as_ref().iter())
        .map(|(&re, &im)| C64::new(re, im))
        .collect();
    let (out_frames, out_spec) = rust_time_stretch_complex(
        &spec,
        n_frames as usize,
        n_bins as usize,
        hop_length as usize,
        rate as f32,
    )
    .map_err(compute_err)?;
    Ok(TimeStretchResult {
        num_frames: out_frames as u32,
        real: Float64Array::new(out_spec.iter().map(|c| c.re).collect()),
        imag: Float64Array::new(out_spec.iter().map(|c| c.im).collect()),
    })
}

#[napi]
pub struct NativeRnntLossResult {
    loss: f64,
    grad: synop_compute::DenseTensor,
}

#[napi]
impl NativeRnntLossResult {
    #[napi(getter)]
    pub fn loss(&self) -> f64 {
        self.loss
    }
    #[napi]
    pub fn grad(&self) -> NativeTensor {
        NativeTensor::from_inner(self.grad.clone())
    }
}

#[napi]
pub fn audio_rnnt_loss_fwd_bwd(
    logits: &NativeTensor,
    targets: Vec<i32>,
    logit_lens: Vec<i32>,
    target_lens: Vec<i32>,
    blank_id: Option<i32>,
) -> Result<NativeRnntLossResult> {
    let ctx = cpu_ctx()?;
    let (loss, grad) = rust_rnnt_loss_fwd_bwd(
        &ctx,
        logits.tensor_ref()?,
        &targets,
        &logit_lens,
        &target_lens,
        blank_id.unwrap_or(0),
    )
    .map_err(compute_err)?;
    Ok(NativeRnntLossResult {
        loss: loss as f64,
        grad,
    })
}

#[napi]
pub struct NativeLogMelFrontend {
    inner: LogMelFrontend,
}
#[napi]
impl NativeLogMelFrontend {
    #[napi(constructor)]
    pub fn new(
        sample_rate: Option<f64>,
        n_fft: Option<u32>,
        hop_length: Option<u32>,
        n_mels: Option<u32>,
        eps: Option<f64>,
    ) -> Self {
        let def = LogMelFrontend::whisper_default();
        Self {
            inner: LogMelFrontend {
                sample_rate: sample_rate.unwrap_or(def.sample_rate),
                n_fft: n_fft.map_or(def.n_fft, |v| v as usize),
                hop_length: hop_length.map_or(def.hop_length, |v| v as usize),
                n_mels: n_mels.map_or(def.n_mels, |v| v as usize),
                eps: eps.map_or(def.eps, |v| v as f32),
            },
        }
    }
    #[napi(factory)]
    pub fn whisper_default() -> Self {
        Self {
            inner: LogMelFrontend::whisper_default(),
        }
    }
    #[napi]
    pub fn extract(&self, pcm: Float32Array) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner.extract(&ctx, pcm.as_ref()).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeMfccFrontend {
    inner: MfccFrontend,
}
#[napi]
impl NativeMfccFrontend {
    #[napi(factory)]
    pub fn speech_16k() -> Self {
        Self {
            inner: MfccFrontend::speech_16k(),
        }
    }
    #[napi(getter)]
    pub fn out_dim(&self) -> u32 {
        self.inner.out_dim() as u32
    }
    #[napi]
    pub fn extract(&self, waveform: Float32Array) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .extract(&ctx, waveform.as_ref())
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSpecAugmentTransform {
    inner: SpecAugmentTransform,
}
#[napi]
impl NativeSpecAugmentTransform {
    #[napi(constructor)]
    pub fn new(
        freq_mask_param: Option<u32>,
        num_freq_masks: Option<u32>,
        time_mask_param: Option<u32>,
        num_time_masks: Option<u32>,
        mask_value: Option<f64>,
    ) -> Self {
        Self {
            inner: SpecAugmentTransform {
                freq_mask_param: freq_mask_param.unwrap_or(15) as usize,
                num_freq_masks: num_freq_masks.unwrap_or(2) as usize,
                time_mask_param: time_mask_param.unwrap_or(25) as usize,
                num_time_masks: num_time_masks.unwrap_or(2) as usize,
                mask_value: mask_value.unwrap_or(0.0) as f32,
            },
        }
    }
    #[napi]
    pub fn apply(&self, spec: &NativeTensor, seed: Option<BigInt>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .apply(&ctx, spec.tensor_ref()?, seed.map_or(42u64, |b| b.get_u64().1))
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeGriffinLimVocoder {
    inner: GriffinLimVocoder,
}
#[napi]
impl NativeGriffinLimVocoder {
    #[napi(constructor)]
    pub fn new(
        n_fft: Option<u32>,
        hop_length: Option<u32>,
        n_iter: Option<u32>,
        momentum: Option<f64>,
    ) -> Self {
        Self {
            inner: GriffinLimVocoder {
                n_fft: n_fft.unwrap_or(400) as usize,
                hop_length: hop_length.unwrap_or(160) as usize,
                n_iter: n_iter.unwrap_or(32) as usize,
                momentum: momentum.unwrap_or(0.99) as f32,
            },
        }
    }
    #[napi]
    pub fn synthesize(
        &self,
        magnitude: Float32Array,
        n_frames: u32,
        seed: Option<BigInt>,
    ) -> Result<Float32Array> {
        let out = self
            .inner
            .synthesize(
                magnitude.as_ref(),
                n_frames as usize,
                seed.map_or(42u64, |b| b.get_u64().1),
            )
            .map_err(compute_err)?;
        Ok(Float32Array::new(out))
    }
}

#[napi]
pub struct NativeSincResampler {
    inner: SincResampler,
}
#[napi]
impl NativeSincResampler {
    #[napi(constructor)]
    pub fn new(orig_freq: u32, new_freq: u32) -> Self {
        Self {
            inner: SincResampler::new(orig_freq, new_freq),
        }
    }
    #[napi]
    pub fn resample(&self, signal: Float32Array) -> Result<Float32Array> {
        let out = self.inner.resample(signal.as_ref()).map_err(compute_err)?;
        Ok(Float32Array::new(out))
    }
}

#[napi]
pub struct NativeMuLawCodec {
    inner: MuLawCodec,
}
#[napi]
impl NativeMuLawCodec {
    #[napi(constructor)]
    pub fn new(quantization_channels: Option<u32>) -> Self {
        Self {
            inner: MuLawCodec {
                quantization_channels: quantization_channels.unwrap_or(256) as usize,
            },
        }
    }
    #[napi]
    pub fn encode(&self, signal: Float32Array) -> Vec<u32> {
        self.inner.encode(signal.as_ref())
    }
    #[napi]
    pub fn decode(&self, codes: Vec<u32>) -> Float32Array {
        Float32Array::new(self.inner.decode(&codes))
    }
}

#[napi]
pub struct NativeCmvnTransform {
    inner: CmvnTransform,
}
#[napi]
impl NativeCmvnTransform {
    #[napi(constructor)]
    pub fn new(norm_var: Option<bool>, eps: Option<f64>) -> Self {
        Self {
            inner: CmvnTransform {
                norm_var: norm_var.unwrap_or(true),
                eps: eps.unwrap_or(1e-5) as f32,
            },
        }
    }
    #[napi]
    pub fn apply(&self, feats: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .apply(&ctx, feats.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativePitchShiftTransform {
    inner: PitchShiftTransform,
}
#[napi]
impl NativePitchShiftTransform {
    #[napi(constructor)]
    pub fn new(
        sample_rate: Option<u32>,
        n_fft: Option<u32>,
        hop_length: Option<u32>,
    ) -> Result<Self> {
        let stft = build_stft_cfg(
            n_fft.unwrap_or(512),
            hop_length.unwrap_or(128),
            None,
            Some(true),
            None,
            Some(false),
        )?;
        Ok(Self {
            inner: PitchShiftTransform {
                sample_rate: sample_rate.unwrap_or(16000),
                stft,
            },
        })
    }
    #[napi]
    pub fn shift(&self, waveform: Float32Array, n_steps: f64) -> Result<Float32Array> {
        let out = self
            .inner
            .shift(waveform.as_ref(), n_steps as f32)
            .map_err(compute_err)?;
        Ok(Float32Array::new(out))
    }
}

#[napi]
pub struct NativeTimeStretchTransform {
    inner: TimeStretchTransform,
}
#[napi]
impl NativeTimeStretchTransform {
    #[napi(constructor)]
    pub fn new(hop_length: Option<u32>) -> Self {
        Self {
            inner: TimeStretchTransform {
                hop_length: hop_length.unwrap_or(128) as usize,
            },
        }
    }
    #[napi]
    pub fn stretch(
        &self,
        real: Float64Array,
        imag: Float64Array,
        n_frames: u32,
        n_bins: u32,
        rate: f64,
    ) -> Result<TimeStretchResult> {
        if real.len() != imag.len() {
            return Err(Error::new(
                Status::InvalidArg,
                "real and imag length mismatch",
            ));
        }
        let spec: Vec<C64> = real
            .as_ref()
            .iter()
            .zip(imag.as_ref().iter())
            .map(|(&re, &im)| C64::new(re, im))
            .collect();
        let (nf, out) = self
            .inner
            .stretch(&spec, n_frames as usize, n_bins as usize, rate as f32)
            .map_err(compute_err)?;
        Ok(TimeStretchResult {
            num_frames: nf as u32,
            real: Float64Array::new(out.iter().map(|c| c.re).collect()),
            imag: Float64Array::new(out.iter().map(|c| c.im).collect()),
        })
    }
}

#[napi]
pub struct NativeSpectrogramController {
    inner: SpectrogramController,
}
#[napi]
impl NativeSpectrogramController {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_fft: Option<u32>,
        hop_length: Option<u32>,
        power: Option<f64>,
        window: Option<String>,
        center: Option<bool>,
        pad_mode: Option<String>,
        normalized: Option<bool>,
    ) -> Result<Self> {
        let cfg = StftConfig {
            n_fft: n_fft.unwrap_or(400) as usize,
            hop_length: hop_length.unwrap_or(160) as usize,
            window: parse_window(window.as_deref().unwrap_or("hann"))?,
            center: center.unwrap_or(true),
            pad_mode: parse_stft_pad_mode(pad_mode.as_deref().unwrap_or("reflect"))?,
            normalized: normalized.unwrap_or(false),
        };
        Ok(Self {
            inner: SpectrogramController::new(cfg, power.unwrap_or(2.0) as f32),
        })
    }
    #[napi]
    pub fn spectrogram_batch(
        &self,
        waveforms: Float32Array,
        batch: u32,
        sig_len: u32,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .spectrogram_batch(&ctx, waveforms.as_ref(), batch as usize, sig_len as usize)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeConformerBlock {
    inner: ConformerBlock,
}
#[napi]
impl NativeConformerBlock {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        num_heads: u32,
        ffn_hidden: u32,
        conv_kernel: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: ConformerBlock::new(
                &ctx,
                d_model as usize,
                num_heads as usize,
                ffn_hidden as usize,
                conv_kernel.unwrap_or(7) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeRnntTransducerModel {
    inner: RnntTransducerModel,
}
#[napi]
impl NativeRnntTransducerModel {
    #[napi(constructor)]
    pub fn new(
        d_model: u32,
        joint_dim: u32,
        vocab_size: u32,
        blank_id: Option<u32>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: RnntTransducerModel::new(
                &ctx,
                d_model as usize,
                joint_dim as usize,
                vocab_size as usize,
                blank_id.unwrap_or(0) as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn forward_joint(
        &self,
        enc_frames: &NativeTensor,
        pred_tokens: Vec<u32>,
        batch: u32,
        u_len: u32,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_joint(
                    &ctx,
                    enc_frames.tensor_ref()?,
                    &pred_tokens,
                    batch as usize,
                    u_len as usize,
                )
                .map_err(compute_err)?,
        ))
    }
    #[napi]
    pub fn greedy_decode(
        &self,
        enc_frames: &NativeTensor,
        max_symbols_per_step: Option<u32>,
    ) -> Result<Vec<u32>> {
        let ctx = cpu_ctx()?;
        self.inner
            .greedy_decode(
                &ctx,
                enc_frames.tensor_ref()?,
                max_symbols_per_step.unwrap_or(4) as usize,
            )
            .map_err(compute_err)
    }
}

#[napi]
pub struct NativeRvqResult {
    quantized: synop_compute::DenseTensor,
    codes: Vec<Vec<u32>>,
    commitment_loss: f64,
}
#[napi]
impl NativeRvqResult {
    #[napi]
    pub fn quantized(&self) -> NativeTensor {
        NativeTensor::from_inner(self.quantized.clone())
    }
    #[napi(getter)]
    pub fn codes(&self) -> Vec<Vec<u32>> {
        self.codes.clone()
    }
    #[napi(getter)]
    pub fn commitment_loss(&self) -> f64 {
        self.commitment_loss
    }
}

#[napi]
pub struct NativeResidualVectorQuantizer {
    inner: ResidualVectorQuantizer,
}
#[napi]
impl NativeResidualVectorQuantizer {
    #[napi(constructor)]
    pub fn new(
        num_quantizers: u32,
        codebook_size: u32,
        dim: u32,
        ema_decay: Option<f64>,
        seed: Option<BigInt>,
    ) -> Self {
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Self {
            inner: ResidualVectorQuantizer::new(
                num_quantizers as usize,
                codebook_size as usize,
                dim as usize,
                ema_decay.unwrap_or(0.99) as f32,
                &mut rng,
            ),
        }
    }
    #[napi]
    pub fn quantize(&mut self, x: &NativeTensor, update_ema: Option<bool>) -> Result<NativeRvqResult> {
        let ctx = cpu_ctx()?;
        let (q, codes, loss) = self
            .inner
            .quantize(&ctx, x.tensor_ref()?, update_ema.unwrap_or(false))
            .map_err(compute_err)?;
        Ok(NativeRvqResult {
            quantized: q,
            codes: codes
                .into_iter()
                .map(|row| row.into_iter().map(|c| c as u32).collect())
                .collect(),
            commitment_loss: loss as f64,
        })
    }
    #[napi]
    pub fn decode_codes(&self, codes: Vec<Vec<u32>>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let cs: Vec<Vec<usize>> = codes
            .into_iter()
            .map(|r| r.into_iter().map(|c| c as usize).collect())
            .collect();
        Ok(NativeTensor::from_inner(
            self.inner.decode_codes(&ctx, &cs).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeFsqResult {
    quantized: synop_compute::DenseTensor,
    codes: Vec<u32>,
}
#[napi]
impl NativeFsqResult {
    #[napi]
    pub fn quantized(&self) -> NativeTensor {
        NativeTensor::from_inner(self.quantized.clone())
    }
    #[napi(getter)]
    pub fn codes(&self) -> Vec<u32> {
        self.codes.clone()
    }
}

#[napi]
pub struct NativeFsqQuantizer {
    inner: FsqQuantizer,
}
#[napi]
impl NativeFsqQuantizer {
    #[napi(constructor)]
    pub fn new(levels: Vec<u32>) -> Result<Self> {
        let lv: Vec<usize> = levels.into_iter().map(|v| v as usize).collect();
        Ok(Self {
            inner: FsqQuantizer::new(lv).map_err(compute_err)?,
        })
    }
    #[napi]
    pub fn quantize(&self, z: &NativeTensor) -> Result<NativeFsqResult> {
        let ctx = cpu_ctx()?;
        let (q, codes) = self
            .inner
            .quantize(&ctx, z.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(NativeFsqResult {
            quantized: q,
            codes: codes.into_iter().map(|c| c as u32).collect(),
        })
    }
    #[napi]
    pub fn decode_codes(&self, codes: Vec<u32>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let cs: Vec<usize> = codes.into_iter().map(|c| c as usize).collect();
        Ok(NativeTensor::from_inner(
            self.inner.decode_codes(&ctx, &cs).map_err(compute_err)?,
        ))
    }
}

#[napi(object)]
pub struct AudioRuntimeCatalog {
    pub exported_symbol_count: u32,
    pub frontends: Vec<String>,
    pub models: Vec<String>,
    pub window_kinds: Vec<String>,
    pub mel_scales: Vec<String>,
    pub db_scales: Vec<String>,
    pub stft_pad_modes: Vec<String>,
}

/// Returns the live `synop-audio` catalog covering all 42 `pub use` symbols.
#[napi]
pub fn audio_runtime_catalog() -> AudioRuntimeCatalog {
    AudioRuntimeCatalog {
        exported_symbol_count: 42,
        frontends: vec![
            "LogMelFrontend".to_string(),
            "MfccFrontend".to_string(),
            "SpectrogramController".to_string(),
            "SpecAugmentTransform".to_string(),
            "GriffinLimVocoder".to_string(),
            "SincResampler".to_string(),
            "MuLawCodec".to_string(),
            "CmvnTransform".to_string(),
            "PitchShiftTransform".to_string(),
            "TimeStretchTransform".to_string(),
        ],
        models: vec![
            "ConformerBlock".to_string(),
            "RnntTransducerModel".to_string(),
            "ResidualVectorQuantizer".to_string(),
            "FsqQuantizer".to_string(),
        ],
        window_kinds: vec![
            "hann".to_string(),
            "hamming".to_string(),
            "blackman".to_string(),
            "rectangular".to_string(),
        ],
        mel_scales: vec!["htk".to_string(), "slaney".to_string()],
        db_scales: vec!["power".to_string(), "magnitude".to_string()],
        stft_pad_modes: vec!["reflect".to_string(), "constant".to_string()],
    }
}
