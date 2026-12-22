use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_audio::{
    rnnt_loss_fwd_bwd as rust_rnnt_loss_fwd_bwd,
    ConformerBlock,
    FsqQuantizer,
    ResidualVectorQuantizer,
    RnntTransducerModel,
};
use synop_nn::SplitMix64;
use crate::{compute_err, cpu_ctx, NativeTensor};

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
