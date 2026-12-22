use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_audio::{
    amplitude_to_db as rust_amplitude_to_db,
    cmvn_normalize as rust_cmvn_normalize,
    compute_deltas as rust_compute_deltas,
    dct_ii_matrix as rust_dct_ii_matrix,
    griffin_lim as rust_griffin_lim,
    istft as rust_istft,
    istft_batch as rust_istft_batch,
    istft_ex as rust_istft_ex,
    log_mel_spectrogram as rust_log_mel_spectrogram,
    mel_filterbank_ex as rust_mel_filterbank_ex,
    mel_filterbank_matrix as rust_mel_filterbank_matrix,
    mfcc as rust_mfcc,
    mu_law_decode as rust_mu_law_decode,
    mu_law_encode as rust_mu_law_encode,
    pitch_shift_waveform as rust_pitch_shift_waveform,
    preemphasis as rust_preemphasis,
    resample_sinc as rust_resample_sinc,
    spec_augment as rust_spec_augment,
    spec_augment_batch as rust_spec_augment_batch,
    stft as rust_stft,
    stft_batch as rust_stft_batch,
    stft_ex as rust_stft_ex,
    time_stretch_complex as rust_time_stretch_complex,
    DbScaleKind,
    MelScaleKind,
    StftConfig,
    StftPadMode,
};
use synop_compute::special_domain_ops::{WindowKind, C64};
use crate::{compute_err, cpu_ctx, NativeTensor};

pub(super) fn parse_window(name: &str) -> Result<WindowKind> {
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

pub(super) fn parse_stft_pad_mode(name: &str) -> Result<StftPadMode> {
    match name.to_ascii_lowercase().as_str() {
        "reflect" => Ok(StftPadMode::Reflect),
        "constant" | "zero" => Ok(StftPadMode::ConstantZero),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown pad_mode '{other}'"),
        )),
    }
}

pub(super) fn build_stft_cfg(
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
