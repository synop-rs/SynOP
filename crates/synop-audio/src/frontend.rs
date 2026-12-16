//! `torchaudio` Acoustic Frontends & Vocoders (`synop-audio::frontend`).

#![allow(unused_imports)]
use synop_compute::{
    compute_deltas, griffin_lim, log_mel_spectrogram, mfcc, mu_law_decode, mu_law_encode,
    preemphasis, resample_sinc, spec_augment, ComputeContext, ComputeError, ComputeResult,
    DenseTensor, MelScaleKind,
};
use synop_nn::layers::{Embedding, Linear, RmsNorm, SplitMix64};
use synop_nn::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};


// ============================================================================
// 1. torchaudio Transforms & Frontends
// ============================================================================

/// `torchaudio.transforms.MFCC` frontend with optional preemphasis and Delta / Delta-Delta stacking.
#[derive(Debug, Clone, Copy)]
pub struct MfccFrontend {
    pub sample_rate: f32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub n_mfcc: usize,
    pub f_min: f32,
    pub f_max: f32,
    pub mel_scale: MelScaleKind,
    pub top_db: Option<f32>,
    pub preemphasis_coeff: f32,
    pub include_deltas: bool,
}

impl MfccFrontend {
    pub fn speech_16k() -> Self {
        Self {
            sample_rate: 16_000.0,
            n_fft: 256,
            hop_length: 128,
            n_mels: 40,
            n_mfcc: 13,
            f_min: 0.0,
            f_max: 8_000.0,
            mel_scale: MelScaleKind::Slaney,
            top_db: Some(80.0),
            preemphasis_coeff: 0.97,
            include_deltas: true,
        }
    }

    pub fn out_dim(&self) -> usize {
        if self.include_deltas {
            self.n_mfcc * 3
        } else {
            self.n_mfcc
        }
    }

    /// Extracts `[n_frames, out_dim]` MFCC (+ optional Δ + ΔΔ) tensor from raw 1D waveform.
    pub fn extract(&self, ctx: &ComputeContext, waveform: &[f32]) -> ComputeResult<DenseTensor> {
        let sig = if self.preemphasis_coeff > 0.0 {
            preemphasis(waveform, self.preemphasis_coeff)
        } else {
            waveform.to_vec()
        };
        let (base, n_frames) = mfcc(
            &sig,
            self.sample_rate,
            self.n_fft,
            self.hop_length,
            self.n_mels,
            self.n_mfcc,
            self.f_min,
            self.f_max,
            self.mel_scale,
            self.top_db,
        )?;
        if !self.include_deltas {
            return DenseTensor::from_f32_slice(ctx, &[n_frames as i64, self.n_mfcc as i64], &base);
        }
        let d1 = compute_deltas(&base, n_frames, self.n_mfcc, 5);
        let d2 = compute_deltas(&d1, n_frames, self.n_mfcc, 5);
        let mut stacked = vec![0.0f32; n_frames * self.n_mfcc * 3];
        for t in 0..n_frames {
            let dst = t * self.n_mfcc * 3;
            let src = t * self.n_mfcc;
            stacked[dst..dst + self.n_mfcc].copy_from_slice(&base[src..src + self.n_mfcc]);
            stacked[dst + self.n_mfcc..dst + 2 * self.n_mfcc]
                .copy_from_slice(&d1[src..src + self.n_mfcc]);
            stacked[dst + 2 * self.n_mfcc..dst + 3 * self.n_mfcc]
                .copy_from_slice(&d2[src..src + self.n_mfcc]);
        }
        DenseTensor::from_f32_slice(ctx, &[n_frames as i64, (self.n_mfcc * 3) as i64], &stacked)
    }
}

/// `torchaudio` SpecAugment (`FrequencyMasking` + `TimeMasking`).
#[derive(Debug, Clone, Copy)]
pub struct SpecAugmentTransform {
    pub freq_mask_param: usize,
    pub num_freq_masks: usize,
    pub time_mask_param: usize,
    pub num_time_masks: usize,
    pub mask_value: f32,
}

impl SpecAugmentTransform {
    pub fn apply(
        &self,
        ctx: &ComputeContext,
        spec: &DenseTensor,
        seed: u64,
    ) -> ComputeResult<DenseTensor> {
        let d = spec.dims();
        let (n_frames, n_bins) = (d[0], d[1]);
        let sh = spec.to_vec::<f32>(ctx)?;
        let out = spec_augment(
            &sh,
            n_frames,
            n_bins,
            self.freq_mask_param,
            self.num_freq_masks,
            self.time_mask_param,
            self.num_time_masks,
            self.mask_value,
            seed,
        );
        DenseTensor::from_f32_slice(ctx, &[n_frames as i64, n_bins as i64], &out)
    }
}

/// `torchaudio.transforms.GriffinLim` vocoder.
#[derive(Debug, Clone, Copy)]
pub struct GriffinLimVocoder {
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_iter: usize,
    pub momentum: f32,
}

impl GriffinLimVocoder {
    pub fn synthesize(&self, magnitude: &[f32], n_frames: usize, seed: u64) -> ComputeResult<Vec<f32>> {
        griffin_lim(magnitude, n_frames, self.n_fft, self.hop_length, self.n_iter, self.momentum, seed)
    }
}

/// `torchaudio.transforms.Resample` Kaiser-windowed sinc resampler.
#[derive(Debug, Clone, Copy)]
pub struct SincResampler {
    pub orig_freq: u32,
    pub new_freq: u32,
    pub lowpass_filter_width: usize,
    pub rolloff: f32,
    pub kaiser_beta: f32,
}

impl SincResampler {
    pub fn new(orig_freq: u32, new_freq: u32) -> Self {
        Self {
            orig_freq,
            new_freq,
            lowpass_filter_width: 6,
            rolloff: 0.99,
            kaiser_beta: 14.769_656,
        }
    }

    pub fn resample(&self, signal: &[f32]) -> ComputeResult<Vec<f32>> {
        resample_sinc(
            signal,
            self.orig_freq,
            self.new_freq,
            self.lowpass_filter_width,
            self.rolloff,
            self.kaiser_beta,
        )
    }
}

/// `torchaudio.transforms.MuLawEncoding` / `MuLawDecoding` codec.
#[derive(Debug, Clone, Copy)]
pub struct MuLawCodec {
    pub quantization_channels: usize,
}

impl MuLawCodec {
    pub fn encode(&self, signal: &[f32]) -> Vec<u32> {
        mu_law_encode(signal, self.quantization_channels)
    }
    pub fn decode(&self, codes: &[u32]) -> Vec<f32> {
        mu_law_decode(codes, self.quantization_channels)
    }
}


// ============================================================================
// 2. Audio / Speech: LogMelFrontend, ConformerBlock, RVQ & FSQ Quantizers
// ============================================================================

/// Whisper / Conformer audio frontend turning raw mono PCM into Log-Mel frames `[T, n_mels]`.
#[derive(Debug, Clone, Copy)]
pub struct LogMelFrontend {
    pub sample_rate: f64,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub eps: f32,
}

impl LogMelFrontend {
    pub const fn whisper_default() -> Self {
        Self {
            sample_rate: 16_000.0,
            n_fft: 400,
            hop_length: 160,
            n_mels: 80,
            eps: 1e-6,
        }
    }

    pub fn extract(&self, ctx: &ComputeContext, pcm: &[f32]) -> ComputeResult<DenseTensor> {
        log_mel_spectrogram(
            ctx,
            pcm,
            self.sample_rate,
            self.n_fft,
            self.hop_length,
            self.n_mels,
            self.eps,
        )
    }
}

/// High-level spectrogram controller (`torchaudio.transforms.Spectrogram` + `InverseSpectrogram`)
/// supporting centered reflect/zero padding, power/magnitude/dB scaling, and batched CPU-parallel STFT.
#[derive(Debug, Clone, Copy)]
pub struct SpectrogramController {
    pub stft: synop_compute::StftConfig,
    pub power: f32,
}

impl SpectrogramController {
    pub fn new(stft: synop_compute::StftConfig, power: f32) -> Self {
        Self { stft, power }
    }

    /// Computes `[batch, n_frames, n_bins]` magnitude/power spectrogram from `[batch, sig_len]` PCM.
    pub fn spectrogram_batch(
        &self,
        ctx: &ComputeContext,
        waveforms: &[f32],
        batch: usize,
        sig_len: usize,
    ) -> ComputeResult<DenseTensor> {
        let (nf, nb, cspec) = synop_compute::stft_batch(waveforms, batch, sig_len, self.stft)?;
        let mut mag = vec![0.0f32; cspec.len()];
        let pwr = self.power;
        let fill_slice = |i0: usize, dst: &mut [f32]| {
            for (rel, slot) in dst.iter_mut().enumerate() {
                let c = cspec[i0 + rel];
                let p2 = (c.re * c.re + c.im * c.im) as f32;
                *slot = if (pwr - 2.0).abs() < 1e-6 {
                    p2
                } else if (pwr - 1.0).abs() < 1e-6 {
                    p2.sqrt()
                } else {
                    p2.max(0.0).powf(0.5 * pwr)
                };
            }
        };
        if let Some(cpu) = ctx.cpu_device() {
            cpu.pool().parallel_for_slice_mut(&mut mag, 2048, fill_slice);
        } else if mag.len() <= 2048 {
            fill_slice(0, &mut mag);
        } else {
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(mag.len().div_ceil(2048));
            if threads <= 1 {
                fill_slice(0, &mut mag);
            } else {
                let stride = mag.len().div_ceil(threads);
                let fill_ref = &fill_slice;
                std::thread::scope(|s| {
                    for (t_idx, band) in mag.chunks_mut(stride).enumerate() {
                        let start = t_idx * stride;
                        s.spawn(move || fill_ref(start, band));
                    }
                });
            }
        }
        DenseTensor::from_f32_slice(ctx, &[batch as i64, nf as i64, nb as i64], &mag)
    }
}

/// `torchaudio.transforms.TimeStretch` (Phase Vocoder) wrapper.
#[derive(Debug, Clone, Copy)]
pub struct TimeStretchTransform {
    pub hop_length: usize,
}

impl TimeStretchTransform {
    pub fn stretch(
        &self,
        spec: &[synop_compute::C64],
        n_frames: usize,
        n_bins: usize,
        rate: f32,
    ) -> ComputeResult<(usize, Vec<synop_compute::C64>)> {
        synop_compute::time_stretch_complex(spec, n_frames, n_bins, self.hop_length, rate)
    }
}

/// `torchaudio.transforms.PitchShift` wrapper.
#[derive(Debug, Clone, Copy)]
pub struct PitchShiftTransform {
    pub sample_rate: u32,
    pub stft: synop_compute::StftConfig,
}

impl PitchShiftTransform {
    pub fn shift(&self, waveform: &[f32], n_steps: f32) -> ComputeResult<Vec<f32>> {
        synop_compute::pitch_shift_waveform(waveform, self.sample_rate, n_steps, self.stft)
    }
}

/// Per-utterance Cepstral Mean-Variance Normalization (`CMVN`) transform on `[B, T, F]`.
#[derive(Debug, Clone, Copy)]
pub struct CmvnTransform {
    pub norm_var: bool,
    pub eps: f32,
}

impl Default for CmvnTransform {
    fn default() -> Self {
        Self {
            norm_var: true,
            eps: 1e-8,
        }
    }
}

impl CmvnTransform {
    pub fn apply(&self, ctx: &ComputeContext, feats: &DenseTensor) -> ComputeResult<DenseTensor> {
        if feats.rank() != 3 {
            return Err(ComputeError::InvalidArgument("CmvnTransform::apply: expect 3D [B, T, F]"));
        }
        let d = feats.dims();
        let (b, t, f) = (d[0], d[1], d[2]);
        let host = feats.to_vec::<f32>(ctx)?;
        let norm = synop_compute::cmvn_normalize(&host, b, t, f, self.norm_var, self.eps)?;
        DenseTensor::from_f32_slice(ctx, &[b as i64, t as i64, f as i64], &norm)
    }
}
