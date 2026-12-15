//! Layer 3 (`synop-audio`) PyO3 bindings exposed as `synop._core.audio`:
//! - Spectral DSP: `stft`, `istft`, `stft_ex`, `istft_ex`, `mel_filterbank`, `log_mel_spectrogram`,
//!   `amplitude_to_db`, `dct_ii_matrix`, `mfcc`, `compute_deltas`, `griffin_lim`, `resample_sinc`,
//!   `preemphasis`, `mu_law_encode`, `mu_law_decode`, `spec_augment`, `cmvn_normalize`,
//!   `pitch_shift_waveform`, `time_stretch_complex`, `rnnt_loss_fwd_bwd`
//! - Frontends: `LogMelFrontend`, `MfccFrontend`, `SpectrogramController`
//! - Speech & Audio Codec Models: `ConformerBlock`, `RnntTransducerModel`,
//!   `ResidualVectorQuantizer`, `FsqQuantizer`

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_audio::{
    amplitude_to_db as rust_amplitude_to_db, cmvn_normalize as rust_cmvn_normalize,
    compute_deltas as rust_compute_deltas, dct_ii_matrix as rust_dct_ii_matrix,
    griffin_lim as rust_griffin_lim, istft as rust_istft, istft_batch as rust_istft_batch,
    istft_ex as rust_istft_ex, log_mel_spectrogram as rust_log_mel_spectrogram,
    mel_filterbank_ex as rust_mel_filterbank_ex, mel_filterbank_matrix as rust_mel_filterbank_matrix,
    mfcc as rust_mfcc, mu_law_decode as rust_mu_law_decode, mu_law_encode as rust_mu_law_encode,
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
use synop_compute::ComputeError;
use synop_nn::SplitMix64;

use super::{cpu_ctx, PyTensor};

fn compute_err(e: ComputeError) -> PyErr {
    match e {
        ComputeError::InvalidArgument(_) => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
    }
}

fn parse_window(name: &str) -> PyResult<WindowKind> {
    match name.to_ascii_lowercase().as_str() {
        "hann" => Ok(WindowKind::Hann),
        "hamming" => Ok(WindowKind::Hamming),
        "blackman" => Ok(WindowKind::Blackman),
        "rectangular" | "rect" => Ok(WindowKind::Rectangular),
        other => Err(PyValueError::new_err(format!(
            "unknown window '{other}' (expected hann/hamming/blackman/rectangular)"
        ))),
    }
}

fn parse_mel_scale(name: &str) -> PyResult<MelScaleKind> {
    match name.to_ascii_lowercase().as_str() {
        "htk" => Ok(MelScaleKind::Htk),
        "slaney" => Ok(MelScaleKind::Slaney),
        other => Err(PyValueError::new_err(format!(
            "unknown mel scale '{other}' (expected 'htk' or 'slaney')"
        ))),
    }
}

fn parse_db_scale(name: &str) -> PyResult<DbScaleKind> {
    match name.to_ascii_lowercase().as_str() {
        "power" => Ok(DbScaleKind::Power),
        "magnitude" => Ok(DbScaleKind::Magnitude),
        other => Err(PyValueError::new_err(format!(
            "unknown db scale '{other}' (expected 'power' or 'magnitude')"
        ))),
    }
}

fn parse_stft_pad_mode(name: &str) -> PyResult<StftPadMode> {
    match name.to_ascii_lowercase().as_str() {
        "reflect" => Ok(StftPadMode::Reflect),
        "constant" | "zero" => Ok(StftPadMode::ConstantZero),
        other => Err(PyValueError::new_err(format!(
            "unknown pad_mode '{other}' (expected reflect/constant)"
        ))),
    }
}

fn build_stft_cfg(
    n_fft: usize,
    hop_length: usize,
    window: &str,
    center: bool,
    pad_mode: &str,
    normalized: bool,
) -> PyResult<StftConfig> {
    Ok(StftConfig {
        n_fft,
        hop_length,
        window: parse_window(window)?,
        center,
        pad_mode: parse_stft_pad_mode(pad_mode)?,
        normalized,
    })
}

// ============================================================================
// Spectral DSP Functions
// ============================================================================

#[pyfunction]
#[pyo3(signature = (signal, n_fft, hop_length, window="hann"))]
fn stft(
    signal: Vec<f32>,
    n_fft: usize,
    hop_length: usize,
    window: &str,
) -> PyResult<(usize, usize, Vec<f64>, Vec<f64>)> {
    let wk = parse_window(window)?;
    let (nf, nb, spec) = rust_stft(&signal, n_fft, hop_length, wk).map_err(compute_err)?;
    let re: Vec<f64> = spec.iter().map(|c| c.re).collect();
    let im: Vec<f64> = spec.iter().map(|c| c.im).collect();
    Ok((nf, nb, re, im))
}

#[pyfunction]
#[pyo3(signature = (real_flat, imag_flat, num_frames, n_fft, hop_length, window="hann"))]
fn istft(
    real_flat: Vec<f64>,
    imag_flat: Vec<f64>,
    num_frames: usize,
    n_fft: usize,
    hop_length: usize,
    window: &str,
) -> PyResult<Vec<f32>> {
    if real_flat.len() != imag_flat.len() {
        return Err(PyValueError::new_err("real_flat and imag_flat length mismatch"));
    }
    let wk = parse_window(window)?;
    let spec: Vec<C64> = real_flat
        .into_iter()
        .zip(imag_flat)
        .map(|(re, im)| C64::new(re, im))
        .collect();
    rust_istft(&spec, num_frames, n_fft, hop_length, wk).map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (signal, n_fft, hop_length, window="hann", center=true, pad_mode="reflect", normalized=false))]
fn stft_ex(
    signal: Vec<f32>,
    n_fft: usize,
    hop_length: usize,
    window: &str,
    center: bool,
    pad_mode: &str,
    normalized: bool,
) -> PyResult<(usize, usize, Vec<f64>, Vec<f64>)> {
    let cfg = build_stft_cfg(n_fft, hop_length, window, center, pad_mode, normalized)?;
    let (nf, nb, spec) = rust_stft_ex(&signal, cfg).map_err(compute_err)?;
    Ok((
        nf,
        nb,
        spec.iter().map(|c| c.re).collect(),
        spec.iter().map(|c| c.im).collect(),
    ))
}

#[pyfunction]
#[pyo3(signature = (real_flat, imag_flat, num_frames, n_fft, hop_length, window="hann", center=true, pad_mode="reflect", normalized=false, orig_len=None))]
#[allow(clippy::too_many_arguments)]
fn istft_ex(
    real_flat: Vec<f64>,
    imag_flat: Vec<f64>,
    num_frames: usize,
    n_fft: usize,
    hop_length: usize,
    window: &str,
    center: bool,
    pad_mode: &str,
    normalized: bool,
    orig_len: Option<usize>,
) -> PyResult<Vec<f32>> {
    if real_flat.len() != imag_flat.len() {
        return Err(PyValueError::new_err("real_flat and imag_flat length mismatch"));
    }
    let cfg = build_stft_cfg(n_fft, hop_length, window, center, pad_mode, normalized)?;
    let spec: Vec<C64> = real_flat
        .into_iter()
        .zip(imag_flat)
        .map(|(re, im)| C64::new(re, im))
        .collect();
    rust_istft_ex(&spec, num_frames, cfg, orig_len).map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (sample_rate, n_fft, n_mels, f_min=0.0, f_max=0.0, scale="htk", slaney_norm=false))]
fn mel_filterbank(
    sample_rate: f32,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
    scale: &str,
    slaney_norm: bool,
) -> PyResult<Vec<f32>> {
    let sk = parse_mel_scale(scale)?;
    Ok(rust_mel_filterbank_ex(
        sample_rate, n_fft, n_mels, f_min, f_max, sk, slaney_norm,
    ))
}

#[pyfunction]
#[pyo3(signature = (signal, sample_rate=16000.0, n_fft=400, hop_length=160, n_mels=80, eps=1e-10))]
fn log_mel_spectrogram(
    signal: Vec<f32>,
    sample_rate: f64,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    eps: f32,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_log_mel_spectrogram(&ctx, &signal, sample_rate, n_fft, hop_length, n_mels, eps)
        .map_err(compute_err)?;
    Ok(PyTensor { inner: out })
}

#[pyfunction]
#[pyo3(signature = (data, kind="power", amin=1e-10, top_db=None))]
fn amplitude_to_db(
    data: Vec<f32>,
    kind: &str,
    amin: f32,
    top_db: Option<f32>,
) -> PyResult<Vec<f32>> {
    let dk = parse_db_scale(kind)?;
    Ok(rust_amplitude_to_db(&data, dk, amin, top_db))
}

#[pyfunction]
fn dct_ii_matrix(n_mfcc: usize, n_mels: usize) -> Vec<f32> {
    rust_dct_ii_matrix(n_mfcc, n_mels)
}

#[pyfunction]
#[pyo3(signature = (signal, sample_rate=16000.0, n_fft=400, hop_length=160, n_mels=40, n_mfcc=13, f_min=0.0, f_max=0.0, scale="slaney", top_db=Some(80.0)))]
#[allow(clippy::too_many_arguments)]
fn mfcc(
    signal: Vec<f32>,
    sample_rate: f32,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    n_mfcc: usize,
    f_min: f32,
    f_max: f32,
    scale: &str,
    top_db: Option<f32>,
) -> PyResult<(Vec<f32>, usize)> {
    let sk = parse_mel_scale(scale)?;
    rust_mfcc(
        &signal, sample_rate, n_fft, hop_length, n_mels, n_mfcc, f_min, f_max, sk, top_db,
    )
    .map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (feats, n_frames, feat_dim, win_length=5))]
fn compute_deltas(feats: Vec<f32>, n_frames: usize, feat_dim: usize, win_length: usize) -> Vec<f32> {
    rust_compute_deltas(&feats, n_frames, feat_dim, win_length)
}

#[pyfunction]
#[pyo3(signature = (magnitude, n_frames, n_fft, hop_length, n_iter=32, momentum=0.99, seed=42))]
fn griffin_lim(
    magnitude: Vec<f32>,
    n_frames: usize,
    n_fft: usize,
    hop_length: usize,
    n_iter: usize,
    momentum: f32,
    seed: u64,
) -> PyResult<Vec<f32>> {
    rust_griffin_lim(&magnitude, n_frames, n_fft, hop_length, n_iter, momentum, seed)
        .map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (signal, orig_freq, new_freq, lowpass_filter_width=6, rolloff=0.99, kaiser_beta=14.769656))]
fn resample_sinc(
    signal: Vec<f32>,
    orig_freq: u32,
    new_freq: u32,
    lowpass_filter_width: usize,
    rolloff: f32,
    kaiser_beta: f32,
) -> PyResult<Vec<f32>> {
    rust_resample_sinc(
        &signal, orig_freq, new_freq, lowpass_filter_width, rolloff, kaiser_beta,
    )
    .map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (signal, coeff=0.97))]
fn preemphasis(signal: Vec<f32>, coeff: f32) -> Vec<f32> {
    rust_preemphasis(&signal, coeff)
}

#[pyfunction]
#[pyo3(signature = (signal, quantization_channels=256))]
fn mu_law_encode(signal: Vec<f32>, quantization_channels: usize) -> Vec<u32> {
    rust_mu_law_encode(&signal, quantization_channels)
}

#[pyfunction]
#[pyo3(signature = (codes, quantization_channels=256))]
fn mu_law_decode(codes: Vec<u32>, quantization_channels: usize) -> Vec<f32> {
    rust_mu_law_decode(&codes, quantization_channels)
}

#[pyfunction]
#[pyo3(signature = (spec, n_frames, n_bins, freq_mask_param, num_freq_masks, time_mask_param, num_time_masks, mask_value=0.0, seed=42))]
#[allow(clippy::too_many_arguments)]
fn spec_augment(
    spec: Vec<f32>,
    n_frames: usize,
    n_bins: usize,
    freq_mask_param: usize,
    num_freq_masks: usize,
    time_mask_param: usize,
    num_time_masks: usize,
    mask_value: f32,
    seed: u64,
) -> Vec<f32> {
    rust_spec_augment(
        &spec, n_frames, n_bins, freq_mask_param, num_freq_masks, time_mask_param,
        num_time_masks, mask_value, seed,
    )
}

#[pyfunction]
#[pyo3(signature = (feats, batch, n_frames, feat_dim, norm_var=true, eps=1e-5))]
fn cmvn_normalize(
    feats: Vec<f32>,
    batch: usize,
    n_frames: usize,
    feat_dim: usize,
    norm_var: bool,
    eps: f32,
) -> PyResult<Vec<f32>> {
    rust_cmvn_normalize(&feats, batch, n_frames, feat_dim, norm_var, eps).map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (signal, sample_rate, n_steps, n_fft=512, hop_length=128))]
fn pitch_shift_waveform(
    signal: Vec<f32>,
    sample_rate: u32,
    n_steps: f32,
    n_fft: usize,
    hop_length: usize,
) -> PyResult<Vec<f32>> {
    let cfg = build_stft_cfg(n_fft, hop_length, "hann", true, "reflect", false)?;
    rust_pitch_shift_waveform(&signal, sample_rate, n_steps, cfg).map_err(compute_err)
}

#[pyfunction]
fn time_stretch_complex(
    real_flat: Vec<f64>,
    imag_flat: Vec<f64>,
    n_frames: usize,
    n_bins: usize,
    hop_length: usize,
    rate: f32,
) -> PyResult<(usize, Vec<f64>, Vec<f64>)> {
    if real_flat.len() != imag_flat.len() {
        return Err(PyValueError::new_err("real_flat and imag_flat length mismatch"));
    }
    let spec: Vec<C64> = real_flat
        .into_iter()
        .zip(imag_flat)
        .map(|(re, im)| C64::new(re, im))
        .collect();
    let (out_frames, out_spec) =
        rust_time_stretch_complex(&spec, n_frames, n_bins, hop_length, rate)
            .map_err(compute_err)?;
    Ok((
        out_frames,
        out_spec.iter().map(|c| c.re).collect(),
        out_spec.iter().map(|c| c.im).collect(),
    ))
}

#[pyfunction]
#[pyo3(signature = (logits, targets, logit_lens, target_lens, blank_id=0))]
fn rnnt_loss_fwd_bwd(
    logits: &PyTensor,
    targets: Vec<i32>,
    logit_lens: Vec<i32>,
    target_lens: Vec<i32>,
    blank_id: i32,
) -> PyResult<(f32, PyTensor)> {
    let ctx = cpu_ctx()?;
    let (loss, grad) =
        rust_rnnt_loss_fwd_bwd(&ctx, &logits.inner, &targets, &logit_lens, &target_lens, blank_id)
            .map_err(compute_err)?;
    Ok((loss, PyTensor { inner: grad }))
}

// ============================================================================
// Frontends & Models
// ============================================================================

#[pyclass(name = "LogMelFrontend", frozen)]
pub struct PyLogMelFrontend {
    inner: LogMelFrontend,
}
#[pymethods]
impl PyLogMelFrontend {
    #[staticmethod]
    fn whisper_default() -> Self {
        Self { inner: LogMelFrontend::whisper_default() }
    }
    fn extract(&self, pcm: Vec<f32>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.extract(&ctx, &pcm).map_err(compute_err)? })
    }
}

#[pyclass(name = "MfccFrontend", frozen)]
pub struct PyMfccFrontend {
    inner: MfccFrontend,
}
#[pymethods]
impl PyMfccFrontend {
    #[staticmethod]
    fn speech_16k() -> Self {
        Self { inner: MfccFrontend::speech_16k() }
    }
    #[getter]
    fn out_dim(&self) -> usize { self.inner.out_dim() }
    fn extract(&self, waveform: Vec<f32>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.extract(&ctx, &waveform).map_err(compute_err)? })
    }
}

#[pyclass(name = "SpectrogramController", frozen)]
pub struct PySpectrogramController {
    inner: SpectrogramController,
}
#[pymethods]
impl PySpectrogramController {
    #[new]
    #[pyo3(signature = (n_fft=400, hop_length=160, power=2.0, window="hann", center=true, pad_mode="reflect", normalized=false))]
    fn new(
        n_fft: usize,
        hop_length: usize,
        power: f32,
        window: &str,
        center: bool,
        pad_mode: &str,
        normalized: bool,
    ) -> PyResult<Self> {
        let cfg = build_stft_cfg(n_fft, hop_length, window, center, pad_mode, normalized)?;
        Ok(Self { inner: SpectrogramController::new(cfg, power) })
    }

    fn spectrogram_batch(&self, waveforms: Vec<f32>, batch: usize, sig_len: usize) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .spectrogram_batch(&ctx, &waveforms, batch, sig_len)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "ConformerBlock")]
pub struct PyConformerBlock {
    inner: ConformerBlock,
}
#[pymethods]
impl PyConformerBlock {
    #[new]
    #[pyo3(signature = (d_model, num_heads, ffn_hidden, conv_kernel=7, seed=42))]
    fn new(
        d_model: usize,
        num_heads: usize,
        ffn_hidden: usize,
        conv_kernel: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: ConformerBlock::new(&ctx, d_model, num_heads, ffn_hidden, conv_kernel, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "RnntTransducerModel")]
pub struct PyRnntTransducerModel {
    inner: RnntTransducerModel,
}
#[pymethods]
impl PyRnntTransducerModel {
    #[new]
    #[pyo3(signature = (d_model, joint_dim, vocab_size, blank_id=0, seed=42))]
    fn new(
        d_model: usize,
        joint_dim: usize,
        vocab_size: usize,
        blank_id: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: RnntTransducerModel::new(&ctx, d_model, joint_dim, vocab_size, blank_id, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward_joint(
        &self,
        enc_frames: &PyTensor,
        pred_tokens: Vec<u32>,
        batch: usize,
        u_len: usize,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward_joint(&ctx, &enc_frames.inner, &pred_tokens, batch, u_len)
                .map_err(compute_err)?,
        })
    }
    #[pyo3(signature = (enc_frames, max_symbols_per_step=4))]
    fn greedy_decode(&self, enc_frames: &PyTensor, max_symbols_per_step: usize) -> PyResult<Vec<u32>> {
        let ctx = cpu_ctx()?;
        self.inner
            .greedy_decode(&ctx, &enc_frames.inner, max_symbols_per_step)
            .map_err(compute_err)
    }
}

#[pyclass(name = "ResidualVectorQuantizer")]
pub struct PyResidualVectorQuantizer {
    inner: ResidualVectorQuantizer,
}
#[pymethods]
impl PyResidualVectorQuantizer {
    #[new]
    #[pyo3(signature = (num_quantizers, codebook_size, dim, ema_decay=0.99, seed=42))]
    fn new(
        num_quantizers: usize,
        codebook_size: usize,
        dim: usize,
        ema_decay: f32,
        seed: u64,
    ) -> Self {
        let mut rng = SplitMix64::new(seed);
        Self {
            inner: ResidualVectorQuantizer::new(num_quantizers, codebook_size, dim, ema_decay, &mut rng),
        }
    }
    #[pyo3(signature = (x, update_ema=false))]
    fn quantize(&mut self, x: &PyTensor, update_ema: bool) -> PyResult<(PyTensor, Vec<Vec<usize>>, f32)> {
        let ctx = cpu_ctx()?;
        let (q, codes, loss) = self
            .inner
            .quantize(&ctx, &x.inner, update_ema)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: q }, codes, loss))
    }
    fn decode_codes(&self, codes: Vec<Vec<usize>>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.decode_codes(&ctx, &codes).map_err(compute_err)? })
    }
}

#[pyclass(name = "FsqQuantizer", frozen)]
pub struct PyFsqQuantizer {
    inner: FsqQuantizer,
}
#[pymethods]
impl PyFsqQuantizer {
    #[new]
    fn new(levels: Vec<usize>) -> PyResult<Self> {
        Ok(Self { inner: FsqQuantizer::new(levels).map_err(compute_err)? })
    }
    fn quantize(&self, z: &PyTensor) -> PyResult<(PyTensor, Vec<usize>)> {
        let ctx = cpu_ctx()?;
        let (q, codes) = self.inner.quantize(&ctx, &z.inner).map_err(compute_err)?;
        Ok((PyTensor { inner: q }, codes))
    }
    fn decode_codes(&self, codes: Vec<usize>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.decode_codes(&ctx, &codes).map_err(compute_err)? })
    }
}

#[pyfunction]
#[pyo3(signature = (sample_rate, n_fft, n_mels, f_min=0.0, f_max=None))]
fn mel_filterbank_matrix(
    sample_rate: f64,
    n_fft: usize,
    n_mels: usize,
    f_min: f64,
    f_max: Option<f64>,
) -> PyResult<Vec<f32>> {
    let fmax = f_max.unwrap_or(sample_rate * 0.5);
    rust_mel_filterbank_matrix(sample_rate, n_fft, n_mels, f_min, fmax).map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (signals, batch, sig_len, n_fft, hop_length, window="hann", center=true, pad_mode="reflect", normalized=false))]
#[allow(clippy::too_many_arguments)]
fn stft_batch(
    signals: Vec<f32>,
    batch: usize,
    sig_len: usize,
    n_fft: usize,
    hop_length: usize,
    window: &str,
    center: bool,
    pad_mode: &str,
    normalized: bool,
) -> PyResult<(usize, usize, Vec<f64>, Vec<f64>)> {
    let cfg = build_stft_cfg(n_fft, hop_length, window, center, pad_mode, normalized)?;
    let (nf, nb, spec) = rust_stft_batch(&signals, batch, sig_len, cfg).map_err(compute_err)?;
    Ok((
        nf,
        nb,
        spec.iter().map(|c| c.re).collect(),
        spec.iter().map(|c| c.im).collect(),
    ))
}

#[pyfunction]
#[pyo3(signature = (real_flat, imag_flat, batch, n_frames, n_fft, hop_length, window="hann", center=true, pad_mode="reflect", normalized=false, orig_len=None))]
#[allow(clippy::too_many_arguments)]
fn istft_batch(
    real_flat: Vec<f64>,
    imag_flat: Vec<f64>,
    batch: usize,
    n_frames: usize,
    n_fft: usize,
    hop_length: usize,
    window: &str,
    center: bool,
    pad_mode: &str,
    normalized: bool,
    orig_len: Option<usize>,
) -> PyResult<Vec<f32>> {
    if real_flat.len() != imag_flat.len() {
        return Err(PyValueError::new_err("real_flat and imag_flat length mismatch"));
    }
    let cfg = build_stft_cfg(n_fft, hop_length, window, center, pad_mode, normalized)?;
    let spec: Vec<C64> = real_flat
        .into_iter()
        .zip(imag_flat)
        .map(|(re, im)| C64::new(re, im))
        .collect();
    let target_len = orig_len.unwrap_or_else(|| n_frames.saturating_sub(1) * hop_length + n_fft);
    rust_istft_batch(&spec, batch, n_frames, cfg, target_len).map_err(compute_err)
}

#[pyfunction]
#[pyo3(signature = (specs, batch, n_frames, n_bins, freq_mask_param, num_freq_masks, time_mask_param, num_time_masks, mask_value=0.0, seed=42, time_warp_w=0))]
#[allow(clippy::too_many_arguments)]
fn spec_augment_batch(
    specs: Vec<f32>,
    batch: usize,
    n_frames: usize,
    n_bins: usize,
    freq_mask_param: usize,
    num_freq_masks: usize,
    time_mask_param: usize,
    num_time_masks: usize,
    mask_value: f32,
    seed: u64,
    time_warp_w: usize,
) -> PyResult<Vec<f32>> {
    rust_spec_augment_batch(
        &specs,
        batch,
        n_frames,
        n_bins,
        time_warp_w,
        freq_mask_param,
        num_freq_masks,
        time_mask_param,
        num_time_masks,
        mask_value,
        seed,
    )
    .map_err(compute_err)
}

#[pyclass(name = "SpecAugmentTransform", frozen)]
pub struct PySpecAugmentTransform { inner: SpecAugmentTransform }
#[pymethods]
impl PySpecAugmentTransform {
    #[new]
    #[pyo3(signature = (freq_mask_param=15, num_freq_masks=2, time_mask_param=25, num_time_masks=2, mask_value=0.0))]
    fn new(
        freq_mask_param: usize,
        num_freq_masks: usize,
        time_mask_param: usize,
        num_time_masks: usize,
        mask_value: f32,
    ) -> Self {
        Self {
            inner: SpecAugmentTransform {
                freq_mask_param, num_freq_masks, time_mask_param, num_time_masks, mask_value,
            },
        }
    }
    #[pyo3(signature = (spec, seed=42))]
    fn apply(&self, spec: &PyTensor, seed: u64) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.apply(&ctx, &spec.inner, seed).map_err(compute_err)? })
    }
}

#[pyclass(name = "GriffinLimVocoder", frozen)]
pub struct PyGriffinLimVocoder { inner: GriffinLimVocoder }
#[pymethods]
impl PyGriffinLimVocoder {
    #[new]
    #[pyo3(signature = (n_fft=400, hop_length=160, n_iter=32, momentum=0.99))]
    fn new(n_fft: usize, hop_length: usize, n_iter: usize, momentum: f32) -> Self {
        Self { inner: GriffinLimVocoder { n_fft, hop_length, n_iter, momentum } }
    }
    #[pyo3(signature = (magnitude, n_frames, seed=42))]
    fn synthesize(&self, magnitude: Vec<f32>, n_frames: usize, seed: u64) -> PyResult<Vec<f32>> {
        self.inner.synthesize(&magnitude, n_frames, seed).map_err(compute_err)
    }
}

#[pyclass(name = "SincResampler", frozen)]
pub struct PySincResampler { inner: SincResampler }
#[pymethods]
impl PySincResampler {
    #[new]
    fn new(orig_freq: u32, new_freq: u32) -> Self {
        Self { inner: SincResampler::new(orig_freq, new_freq) }
    }
    fn resample(&self, signal: Vec<f32>) -> PyResult<Vec<f32>> {
        self.inner.resample(&signal).map_err(compute_err)
    }
}

#[pyclass(name = "MuLawCodec", frozen)]
pub struct PyMuLawCodec { inner: MuLawCodec }
#[pymethods]
impl PyMuLawCodec {
    #[new]
    #[pyo3(signature = (quantization_channels=256))]
    fn new(quantization_channels: usize) -> Self {
        Self { inner: MuLawCodec { quantization_channels } }
    }
    fn encode(&self, signal: Vec<f32>) -> Vec<u32> { self.inner.encode(&signal) }
    fn decode(&self, codes: Vec<u32>) -> Vec<f32> { self.inner.decode(&codes) }
}

#[pyclass(name = "CmvnTransform", frozen)]
pub struct PyCmvnTransform { inner: CmvnTransform }
#[pymethods]
impl PyCmvnTransform {
    #[new]
    #[pyo3(signature = (norm_var=true, eps=1e-5))]
    fn new(norm_var: bool, eps: f32) -> Self {
        Self { inner: CmvnTransform { norm_var, eps } }
    }
    fn apply(&self, feats: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.apply(&ctx, &feats.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "PitchShiftTransform", frozen)]
pub struct PyPitchShiftTransform { inner: PitchShiftTransform }
#[pymethods]
impl PyPitchShiftTransform {
    #[new]
    #[pyo3(signature = (sample_rate=16000, n_fft=512, hop_length=128))]
    fn new(sample_rate: u32, n_fft: usize, hop_length: usize) -> PyResult<Self> {
        let stft = build_stft_cfg(n_fft, hop_length, "hann", true, "reflect", false)?;
        Ok(Self { inner: PitchShiftTransform { sample_rate, stft } })
    }
    fn shift(&self, waveform: Vec<f32>, n_steps: f32) -> PyResult<Vec<f32>> {
        self.inner.shift(&waveform, n_steps).map_err(compute_err)
    }
}

#[pyclass(name = "TimeStretchTransform", frozen)]
pub struct PyTimeStretchTransform { inner: TimeStretchTransform }
#[pymethods]
impl PyTimeStretchTransform {
    #[new]
    #[pyo3(signature = (hop_length=128))]
    fn new(hop_length: usize) -> Self {
        Self { inner: TimeStretchTransform { hop_length } }
    }
    fn stretch(
        &self,
        real_flat: Vec<f64>,
        imag_flat: Vec<f64>,
        n_frames: usize,
        n_bins: usize,
        rate: f32,
    ) -> PyResult<(usize, Vec<f64>, Vec<f64>)> {
        if real_flat.len() != imag_flat.len() {
            return Err(PyValueError::new_err("real_flat and imag_flat length mismatch"));
        }
        let spec: Vec<C64> = real_flat.into_iter().zip(imag_flat).map(|(r, i)| C64::new(r, i)).collect();
        let (nf, out) = self.inner.stretch(&spec, n_frames, n_bins, rate).map_err(compute_err)?;
        Ok((nf, out.iter().map(|c| c.re).collect(), out.iter().map(|c| c.im).collect()))
    }
}

pub fn register_audio_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "audio")?;
    m.add_class::<PyLogMelFrontend>()?;
    m.add_class::<PyMfccFrontend>()?;
    m.add_class::<PySpectrogramController>()?;
    m.add_class::<PySpecAugmentTransform>()?;
    m.add_class::<PyGriffinLimVocoder>()?;
    m.add_class::<PySincResampler>()?;
    m.add_class::<PyMuLawCodec>()?;
    m.add_class::<PyCmvnTransform>()?;
    m.add_class::<PyPitchShiftTransform>()?;
    m.add_class::<PyTimeStretchTransform>()?;
    m.add_class::<PyConformerBlock>()?;
    m.add_class::<PyRnntTransducerModel>()?;
    m.add_class::<PyResidualVectorQuantizer>()?;
    m.add_class::<PyFsqQuantizer>()?;
    m.add_function(wrap_pyfunction!(stft, &m)?)?;
    m.add_function(wrap_pyfunction!(istft, &m)?)?;
    m.add_function(wrap_pyfunction!(stft_ex, &m)?)?;
    m.add_function(wrap_pyfunction!(istft_ex, &m)?)?;
    m.add_function(wrap_pyfunction!(mel_filterbank, &m)?)?;
    m.add_function(wrap_pyfunction!(log_mel_spectrogram, &m)?)?;
    m.add_function(wrap_pyfunction!(amplitude_to_db, &m)?)?;
    m.add_function(wrap_pyfunction!(dct_ii_matrix, &m)?)?;
    m.add_function(wrap_pyfunction!(mfcc, &m)?)?;
    m.add_function(wrap_pyfunction!(compute_deltas, &m)?)?;
    m.add_function(wrap_pyfunction!(griffin_lim, &m)?)?;
    m.add_function(wrap_pyfunction!(resample_sinc, &m)?)?;
    m.add_function(wrap_pyfunction!(preemphasis, &m)?)?;
    m.add_function(wrap_pyfunction!(mu_law_encode, &m)?)?;
    m.add_function(wrap_pyfunction!(mu_law_decode, &m)?)?;
    m.add_function(wrap_pyfunction!(spec_augment, &m)?)?;
    m.add_function(wrap_pyfunction!(cmvn_normalize, &m)?)?;
    m.add_function(wrap_pyfunction!(pitch_shift_waveform, &m)?)?;
    m.add_function(wrap_pyfunction!(time_stretch_complex, &m)?)?;
    m.add_function(wrap_pyfunction!(rnnt_loss_fwd_bwd, &m)?)?;
    m.add_function(wrap_pyfunction!(mel_filterbank_matrix, &m)?)?;
    m.add_function(wrap_pyfunction!(stft_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(istft_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(spec_augment_batch, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
