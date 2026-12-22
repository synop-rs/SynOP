use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{DenseTensor, QuantizedTensorQ4_0, VoxelRulebook, i32_tensor_from_slice};
use synop_nn::{
    DeformConv2d, DynamicChunkRouter, EquivariantTpLayer, Fno2dBlock, HNetBlock, HNetConfig,
    HNetRaggedBackbone, LlamaBlock, LlamaConfig, NoopParamOverlay, QuantizedLinearQ4_0,
    QuantizedLlamaForCausalLM, SpectralConv1d, SpectralConv2d, SplitMix64,
    SubmanifoldSparseConv3d, TttLinearBlock, UnaryModule,
};

use crate::{NativeTensor, compute_err, cpu_ctx};

use super::attention_llm::NativeKvCache;
use super::helpers::{parse_usize2, parse_usize3};

// ============================================================================
// Llama Sub-Blocks, Q4_0 Quantized Llama, H-Net, Scientific, Sparse 3D & RNNs
// ============================================================================

#[napi]
pub struct NativeLlamaConfig {
    pub(crate) inner: LlamaConfig,
}

#[napi]
impl NativeLlamaConfig {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab_size: u32,
        d_model: u32,
        n_layers: u32,
        n_heads: u32,
        n_kv_heads: Option<u32>,
        d_ff: Option<u32>,
        rope_theta: Option<f64>,
        rms_eps: Option<f64>,
    ) -> Result<Self> {
        let cfg = LlamaConfig {
            vocab_size: vocab_size as usize,
            d_model: d_model as usize,
            n_layers: n_layers as usize,
            n_heads: n_heads as usize,
            n_kv_heads: n_kv_heads.unwrap_or(n_heads) as usize,
            d_ff: d_ff.unwrap_or(d_model * 4) as usize,
            rope_theta: rope_theta.unwrap_or(10000.0) as f32,
            rms_eps: rms_eps.unwrap_or(1e-5) as f32,
        };
        cfg.validate().map_err(compute_err)?;
        Ok(Self { inner: cfg })
    }

    #[napi(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.inner.vocab_size as u32
    }
    #[napi(getter)]
    pub fn d_model(&self) -> u32 {
        self.inner.d_model as u32
    }
    #[napi(getter)]
    pub fn n_layers(&self) -> u32 {
        self.inner.n_layers as u32
    }
    #[napi(getter)]
    pub fn n_heads(&self) -> u32 {
        self.inner.n_heads as u32
    }
    #[napi(getter)]
    pub fn n_kv_heads(&self) -> u32 {
        self.inner.n_kv_heads as u32
    }
    #[napi(getter)]
    pub fn d_ff(&self) -> u32 {
        self.inner.d_ff as u32
    }
    #[napi(getter)]
    pub fn rope_theta(&self) -> f64 {
        self.inner.rope_theta as f64
    }
    #[napi(getter)]
    pub fn rms_eps(&self) -> f64 {
        self.inner.rms_eps as f64
    }
}

#[napi]
pub struct NativeLlamaBlock {
    inner: LlamaBlock,
}

#[napi]
impl NativeLlamaBlock {
    #[napi(constructor)]
    pub fn new(cfg: &NativeLlamaConfig, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: LlamaBlock::new(&ctx, &cfg.inner, &mut rng).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, 0, None)
                .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn num_params(&self) -> u32 {
        let mut out = Vec::new();
        self.inner.append_named_params(0, &mut out);
        out.len() as u32
    }
}

#[napi]
pub struct NativeQuantizedLinearQ40 {
    inner: QuantizedLinearQ4_0,
}

#[napi]
impl NativeQuantizedLinearQ40 {
    #[napi(factory)]
    pub fn from_f32_weights(
        weights: Float32Array,
        out_features: u32,
        in_features: u32,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let qt = QuantizedTensorQ4_0::quantize_from_f32(
            &ctx,
            out_features as usize,
            in_features as usize,
            weights.as_ref(),
        )
        .map_err(compute_err)?;
        Ok(Self {
            inner: QuantizedLinearQ4_0 { weight: qt },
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
pub struct NativeQuantizedLlamaForCausalLM {
    inner: QuantizedLlamaForCausalLM,
}

#[napi]
impl NativeQuantizedLlamaForCausalLM {
    #[napi(factory)]
    pub fn load_gguf_mmap(path: String) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let inner = QuantizedLlamaForCausalLM::load_gguf_mmap(&path, &ctx)
            .map_err(|e| Error::from_reason(format!("quantized llama gguf error: {e:?}")))?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn forward(&self, tokens: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, tokens.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn prefill(&self, prompt: &NativeTensor, cache: &mut NativeKvCache) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .prefill(&ctx, prompt.tensor_ref()?, &mut cache.inner)
                .map_err(compute_err)?,
        ))
    }

    #[napi]
    pub fn decode_step(
        &self,
        next_token_ids: &NativeTensor,
        cache: &mut NativeKvCache,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .decode_step(&ctx, next_token_ids.tensor_ref()?, &mut cache.inner)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeHNetForwardResult {
    output: DenseTensor,
    boundary_probs: Vec<f32>,
}

#[napi]
impl NativeHNetForwardResult {
    #[napi]
    pub fn output(&self) -> NativeTensor {
        NativeTensor::from_inner(self.output.clone())
    }

    #[napi(getter)]
    pub fn boundary_probs(&self) -> Float32Array {
        Float32Array::new(self.boundary_probs.clone())
    }
}

#[napi]
pub struct NativeHNetBlock {
    inner: HNetBlock,
}

#[napi]
impl NativeHNetBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_byte: u32,
        d_main: u32,
        n_main_heads: u32,
        n_main_kv_heads: Option<u32>,
        d_ff_byte: Option<u32>,
        d_ff_main: Option<u32>,
        boundary_threshold: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let cfg = HNetConfig {
            d_byte: d_byte as usize,
            d_main: d_main as usize,
            n_main_heads: n_main_heads as usize,
            n_main_kv_heads: n_main_kv_heads.unwrap_or(n_main_heads) as usize,
            d_ff_byte: d_ff_byte.unwrap_or(d_byte * 2) as usize,
            d_ff_main: d_ff_main.unwrap_or(d_main * 2) as usize,
            boundary_threshold: boundary_threshold.unwrap_or(0.5) as f32,
            norm_eps: 1e-5,
        };
        Ok(Self {
            inner: HNetBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, hidden: &NativeTensor) -> Result<NativeHNetForwardResult> {
        let ctx = cpu_ctx()?;
        let (output, boundary_probs) = self
            .inner
            .forward_hnet_with_overlay(&ctx, hidden.tensor_ref()?, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(NativeHNetForwardResult {
            output,
            boundary_probs,
        })
    }
}

#[napi]
pub struct NativeHNetRaggedBackbone {
    inner: HNetRaggedBackbone,
}

#[napi]
impl NativeHNetRaggedBackbone {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_main: u32,
        n_heads: Option<u32>,
        n_kv_heads: Option<u32>,
        d_ff: Option<u32>,
        norm_eps: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let nh = n_heads.unwrap_or(2) as usize;
        let nkvh = n_kv_heads.unwrap_or(nh as u32) as usize;
        let ff = d_ff.unwrap_or(d_main * 2) as usize;
        Ok(Self {
            inner: HNetRaggedBackbone::new(
                &ctx,
                d_main as usize,
                nh,
                nkvh,
                ff,
                norm_eps.unwrap_or(1e-5) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward_ragged(&self, packed: &NativeTensor, cu_seqlens: Vec<i32>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let cu = i32_tensor_from_slice(&ctx, &[cu_seqlens.len() as i64], &cu_seqlens)
            .map_err(compute_err)?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_ragged(&ctx, packed.tensor_ref()?, &cu, "", &NoopParamOverlay)
                .map_err(compute_err)?,
        ))
    }
}

#[napi(object)]
pub struct DynamicChunkRouteResult {
    pub probs: Float32Array,
    pub boundaries: Vec<bool>,
}

#[napi]
pub struct NativeDynamicChunkRouter {
    inner: DynamicChunkRouter,
}

#[napi]
impl NativeDynamicChunkRouter {
    #[napi(constructor)]
    pub fn new(d_byte: u32, threshold: Option<f64>, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: DynamicChunkRouter::new(
                &ctx,
                d_byte as usize,
                threshold.unwrap_or(0.5) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn route(&self, h: &NativeTensor) -> Result<DynamicChunkRouteResult> {
        let ctx = cpu_ctx()?;
        let (probs, boundaries) = self
            .inner
            .route(&ctx, h.tensor_ref()?, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(DynamicChunkRouteResult {
            probs: Float32Array::new(probs),
            boundaries,
        })
    }
}

#[napi]
pub struct NativeFno2dBlock {
    inner: Fno2dBlock,
}

#[napi]
impl NativeFno2dBlock {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        channels: u32,
        grid_h: u32,
        grid_w: u32,
        modes_h: u32,
        modes_w: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: Fno2dBlock::new(
                &ctx,
                channels as usize,
                grid_h as usize,
                grid_w as usize,
                modes_h as usize,
                modes_w as usize,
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
                .forward_grid(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeTttLinearBlock {
    inner: TttLinearBlock,
}

#[napi]
impl NativeTttLinearBlock {
    #[napi(constructor)]
    pub fn new(
        hidden_size: u32,
        mini_batch_size: Option<u32>,
        base_lr: Option<f64>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: TttLinearBlock::new(
                &ctx,
                hidden_size as usize,
                mini_batch_size.unwrap_or(4) as usize,
                base_lr.unwrap_or(0.1) as f32,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<Vec<NativeTensor>> {
        let ctx = cpu_ctx()?;
        let (y, w, b) = self
            .inner
            .forward_adapt(&ctx, x.tensor_ref()?)
            .map_err(compute_err)?;
        Ok(vec![
            NativeTensor::from_inner(y),
            NativeTensor::from_inner(w),
            NativeTensor::from_inner(b),
        ])
    }
}

#[napi]
pub struct NativeDeformConv2d {
    inner: DeformConv2d,
}

#[napi]
impl NativeDeformConv2d {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Option<Vec<u32>>,
        stride: Option<Vec<u32>>,
        padding: Option<Vec<u32>>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let ks = match kernel_size {
            Some(v) => parse_usize2(&v, "kernel_size")?,
            None => [3, 3],
        };
        let st = match stride {
            Some(v) => parse_usize2(&v, "stride")?,
            None => [1, 1],
        };
        let pd = match padding {
            Some(v) => parse_usize2(&v, "padding")?,
            None => [1, 1],
        };
        Ok(Self {
            inner: DeformConv2d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                ks,
                st,
                pd,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSpectralConv1d {
    inner: SpectralConv1d,
}

#[napi]
impl NativeSpectralConv1d {
    #[napi(constructor)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        modes: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SpectralConv1d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                modes as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            UnaryModule::forward_infer(&self.inner, &ctx, x.tensor_ref()?).map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeSpectralConv2d {
    inner: SpectralConv2d,
}

#[napi]
impl NativeSpectralConv2d {
    #[napi(constructor)]
    pub fn new(
        c_in: u32,
        c_out: u32,
        modes_h: u32,
        modes_w: u32,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: SpectralConv2d::new(
                &ctx,
                c_in as usize,
                c_out as usize,
                modes_h as usize,
                modes_w as usize,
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
                .forward(&ctx, x.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeEquivariantTpLayer {
    inner: EquivariantTpLayer,
}

#[napi]
impl NativeEquivariantTpLayer {
    #[napi(constructor)]
    pub fn new(in_channels: u32, out_channels: u32, seed: Option<BigInt>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        Ok(Self {
            inner: EquivariantTpLayer::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(&self, x: &NativeTensor, coords: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, x.tensor_ref()?, coords.tensor_ref()?)
                .map_err(compute_err)?,
        ))
    }
}

#[napi]
pub struct NativeVoxelRulebook {
    inner: VoxelRulebook,
}

#[napi]
impl NativeVoxelRulebook {
    #[napi(factory)]
    pub fn build(coords: Vec<Vec<i32>>, kernel_size: Vec<u32>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut c4: Vec<[i32; 4]> = Vec::with_capacity(coords.len());
        for row in &coords {
            if row.len() != 4 {
                return Err(Error::new(
                    Status::InvalidArg,
                    "each coordinate row must have length 4 [b, x, y, z]",
                ));
            }
            c4.push([row[0], row[1], row[2], row[3]]);
        }
        let ks = parse_usize3(&kernel_size, "kernel_size")?;
        let inner = VoxelRulebook::build(&ctx, &c4, ks).map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn n_active(&self) -> u32 {
        self.inner.n_active as u32
    }

    #[napi(getter)]
    pub fn total_rules(&self) -> u32 {
        self.inner.total_rules as u32
    }
}

#[napi]
pub struct NativeSubmanifoldSparseConv3d {
    inner: SubmanifoldSparseConv3d,
}

#[napi]
impl NativeSubmanifoldSparseConv3d {
    #[napi(constructor)]
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        kernel_size: Option<Vec<u32>>,
        with_bias: Option<bool>,
        seed: Option<BigInt>,
    ) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let ks = match kernel_size {
            Some(v) => parse_usize3(&v, "kernel_size")?,
            None => [3, 3, 3],
        };
        Ok(Self {
            inner: SubmanifoldSparseConv3d::new(
                &ctx,
                in_channels as usize,
                out_channels as usize,
                ks,
                with_bias.unwrap_or(true),
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[napi]
    pub fn forward(
        &self,
        feats: &NativeTensor,
        rulebook: &NativeVoxelRulebook,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .forward_infer(&ctx, feats.tensor_ref()?, &rulebook.inner)
                .map_err(compute_err)?,
        ))
    }
}
