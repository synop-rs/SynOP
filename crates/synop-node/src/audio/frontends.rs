use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_audio::{
    CmvnTransform,
    GriffinLimVocoder,
    LogMelFrontend,
    MfccFrontend,
    MuLawCodec,
    PitchShiftTransform,
    SincResampler,
    SpecAugmentTransform,
    SpectrogramController,
    StftConfig,
    TimeStretchTransform,
};
use synop_compute::special_domain_ops::C64;
use crate::{compute_err, cpu_ctx, NativeTensor};

use super::dsp::{TimeStretchResult, build_stft_cfg, parse_stft_pad_mode, parse_window};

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
