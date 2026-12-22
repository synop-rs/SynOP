use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dtype::StorageFormat;
use synop_model::{
    ActionSafetyBounds, AdapterLayerWeights, AdapterWeightSpec, Blake2b256, ModalityHash,
    ParamPathId, ParamTransform, PathGlobMatcher, PrecisionScope, TokenizerBackend,
    TokenizerLoader,
};

use crate::{NativeTensor, cpu_ctx};
use crate::foundation::parse_dtype;

use super::config_state::{model_err, parse_modality_kind};

// ============================================================================
// Pure-Rust Multilingual Tokenizer
// ============================================================================

#[napi]
pub struct NativeTokenizer {
    pub(super) inner: Arc<dyn TokenizerBackend>,
}

#[napi]
impl NativeTokenizer {
    #[napi(factory)]
    pub fn from_hf_tokenizer_json(json_str: String) -> Result<Self> {
        let inner = TokenizerLoader::from_hf_tokenizer_json(&json_str).map_err(model_err)?;
        Ok(Self { inner })
    }
    #[napi(getter)]
    pub fn algorithm_name(&self) -> String {
        self.inner.algorithm_name().to_string()
    }
    #[napi(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.inner.vocab_size() as u32
    }
    #[napi]
    pub fn token_to_id(&self, token: String) -> Option<u32> {
        self.inner.token_to_id(&token)
    }
    #[napi]
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id).map(ToString::to_string)
    }
    #[napi]
    pub fn is_special_token(&self, id: u32) -> bool {
        self.inner.is_special_token(id)
    }
    #[napi]
    pub fn encode(&self, text: String, add_special_tokens: Option<bool>) -> Result<Vec<u32>> {
        self.inner
            .encode(&text, add_special_tokens.unwrap_or(true))
            .map_err(model_err)
    }
    #[napi]
    pub fn decode(&self, ids: Vec<u32>, skip_special_tokens: Option<bool>) -> Result<String> {
        self.inner
            .decode(&ids, skip_special_tokens.unwrap_or(true))
            .map_err(model_err)
    }
}

// ============================================================================
// ModalityHash, PrecisionScope, ActionSafetyBounds, AdapterLayerWeights, ParamTransform
// ============================================================================

#[napi]
pub fn model_modality_requires_fp32_coords(kind: String) -> Result<bool> {
    Ok(parse_modality_kind(&kind)?.requires_fp32_coords())
}

#[napi]
pub fn model_modality_hash(
    kind: String,
    codec_id: u32,
    shape: Vec<i64>,
    dtype_name: String,
    raw_bytes: Buffer,
) -> Result<Buffer> {
    let mk = parse_modality_kind(&kind)?;
    let dt = parse_dtype(&dtype_name)?;
    let h = ModalityHash::from_payload_bytes(
        mk,
        codec_id,
        &shape,
        StorageFormat::Dense(dt),
        raw_bytes.as_ref(),
    );
    Ok(Buffer::from(h.digest.to_vec()))
}

#[napi]
pub fn model_blake2b_256(data: Buffer, personalization: Option<Buffer>) -> Result<Buffer> {
    let mut h = if let Some(p) = personalization {
        if p.len() != 16 {
            return Err(Error::new(
                Status::InvalidArg,
                "personalization must be exactly 16 bytes",
            ));
        }
        let mut arr = [0u8; 16];
        arr.copy_from_slice(p.as_ref());
        Blake2b256::with_personalization(Some(&arr))
    } else {
        Blake2b256::new()
    };
    h.update(data.as_ref());
    Ok(Buffer::from(h.finalize().to_vec()))
}

#[napi(object)]
pub struct PrecisionScopeInfo {
    pub forward_dtype: String,
    pub backward_dtype: String,
    pub accum_dtype: String,
    pub norm_accum_dtype: String,
    pub softmax_accum_dtype: String,
    pub residual_dtype: String,
    pub allow_tf32: bool,
    pub allow_fp8_gemm: bool,
}

#[napi]
pub fn model_precision_scope_from_dtype(forward_dtype: String) -> Result<PrecisionScopeInfo> {
    let dt = parse_dtype(&forward_dtype)?;
    let sc = PrecisionScope::from_layer0_policy(dt);
    Ok(PrecisionScopeInfo {
        forward_dtype: sc.forward_dtype.canonical_name().to_string(),
        backward_dtype: sc.backward_dtype.canonical_name().to_string(),
        accum_dtype: sc.accum_dtype.canonical_name().to_string(),
        norm_accum_dtype: sc.norm_accum_dtype.canonical_name().to_string(),
        softmax_accum_dtype: sc.softmax_accum_dtype.canonical_name().to_string(),
        residual_dtype: sc.residual_dtype.canonical_name().to_string(),
        allow_tf32: sc.allow_tf32,
        allow_fp8_gemm: sc.allow_fp8_gemm,
    })
}

#[napi]
pub fn model_all_quant_recipe_presets() -> Vec<String> {
    [
        "fp32_strict",
        "mixed_bf16",
        "mixed_fp16",
        "fp8_delayed_e4m3",
        "fp8_blockwise_1x128",
        "ocp_mxfp8_e4m3",
        "ocp_mxfp4_e2m1",
        "nvfp4_two_level",
        "gguf_q4_k",
        "gguf_q8_0",
        "awq_int4_group128",
        "gptq_int4_group128",
        "nf4_double_quant",
        "bitnet_158_ternary",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect()
}

#[napi]
pub struct NativeActionSafetyBounds {
    inner: ActionSafetyBounds,
}

#[napi]
impl NativeActionSafetyBounds {
    #[napi(constructor)]
    pub fn new(
        lower: Float32Array,
        upper: Float32Array,
        max_abs_delta: Option<f64>,
    ) -> Result<Self> {
        let inner = ActionSafetyBounds::new(
            lower.as_ref().to_vec(),
            upper.as_ref().to_vec(),
            max_abs_delta.map(|v| v as f32),
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }
    #[napi]
    pub fn clamp_action_chunk(
        &self,
        chunk: &NativeTensor,
        prev_action: Option<Float32Array>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let pa = prev_action.as_ref().map(|a| a.as_ref());
        Ok(NativeTensor::from_inner(
            self.inner
                .clamp_action_chunk(&ctx, chunk.tensor_ref()?, pa)
                .map_err(model_err)?,
        ))
    }
}

#[napi]
pub struct NativeAdapterLayerWeights {
    pub(super) inner: AdapterLayerWeights,
}

#[napi]
impl NativeAdapterLayerWeights {
    #[napi(factory)]
    pub fn lora(
        path_index: u32,
        lora_a: &NativeTensor,
        lora_b: &NativeTensor,
        rank: u32,
        alpha: Option<f64>,
    ) -> Result<Self> {
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| Error::new(Status::InvalidArg, "invalid path_index"))?;
        let la = lora_a.tensor_ref()?;
        let lb = lora_b.tensor_ref()?;
        let spec = AdapterWeightSpec::lora(
            pid,
            rank as u16,
            la.dims()[1] as u32,
            lb.dims()[0] as u32,
            alpha.unwrap_or(16.0) as f32,
            synop_dtype::ScalarDType::F32,
        );
        Ok(Self {
            inner: AdapterLayerWeights::new_lora(spec, la.clone(), lb.clone()).map_err(model_err)?,
        })
    }

    #[napi(factory)]
    pub fn steering(
        path_index: u32,
        vector: &NativeTensor,
        alpha: Option<f64>,
    ) -> Result<Self> {
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| Error::new(Status::InvalidArg, "invalid path_index"))?;
        let vr = vector.tensor_ref()?;
        let spec = AdapterWeightSpec::steering(
            pid,
            vr.dims()[0] as u32,
            alpha.unwrap_or(1.0) as f32,
            synop_dtype::ScalarDType::F32,
        );
        Ok(Self {
            inner: AdapterLayerWeights::new_steering(spec, vr.clone()).map_err(model_err)?,
        })
    }

    #[napi]
    pub fn apply(&self, base_weight: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .compose_onto_base(&ctx, base_weight.tensor_ref()?)
                .map_err(model_err)?,
        ))
    }
}

#[napi]
pub struct NativePathGlobMatcher {
    inner: PathGlobMatcher,
}

#[napi]
impl NativePathGlobMatcher {
    #[napi(constructor)]
    pub fn new(pattern: String) -> Result<Self> {
        Ok(Self {
            inner: PathGlobMatcher::compile(&pattern).map_err(model_err)?,
        })
    }
    #[napi(getter)]
    pub fn pattern(&self) -> String {
        self.inner.pattern().to_string()
    }
    #[napi]
    pub fn matches(&self, path: String) -> bool {
        self.inner.matches(&path)
    }
}

#[napi]
pub struct NativeParamTransform {
    inner: ParamTransform,
}

#[napi]
impl NativeParamTransform {
    #[napi(factory)]
    pub fn weight_norm(
        magnitude_g: &NativeTensor,
        dim: Option<i32>,
        eps: Option<f64>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ParamTransform::WeightNorm {
                dim: dim.unwrap_or(0) as i8,
                eps: eps.unwrap_or(1e-12) as f32,
                magnitude_g: magnitude_g.tensor_ref()?.clone(),
            },
        })
    }

    #[napi(factory)]
    pub fn spectral_norm(
        u_vec: &NativeTensor,
        power_iterations: Option<u32>,
        eps: Option<f64>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ParamTransform::SpectralNorm {
                power_iterations: power_iterations.unwrap_or(1) as u8,
                eps: eps.unwrap_or(1e-12) as f32,
                u_vec: u_vec.tensor_ref()?.clone(),
            },
        })
    }

    #[napi(factory)]
    pub fn semi_structured_2to4(
        mask_2_4: &NativeTensor,
        inner_axis: Option<u32>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ParamTransform::SemiStructured2To4 {
                mask_2_4: mask_2_4.tensor_ref()?.clone(),
                inner_axis: inner_axis.unwrap_or(1) as u8,
            },
        })
    }

    #[napi(factory)]
    pub fn scale_shift(
        scale: &NativeTensor,
        shift: Option<&NativeTensor>,
        axis: Option<i32>,
    ) -> Result<Self> {
        let sh = match shift {
            Some(s) => Some(s.tensor_ref()?.clone()),
            None => None,
        };
        Ok(Self {
            inner: ParamTransform::ScaleShift {
                scale: scale.tensor_ref()?.clone(),
                shift: sh,
                axis: axis.unwrap_or(0) as i8,
            },
        })
    }

    #[napi]
    pub fn apply(&self, weight: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .apply(&ctx, weight.tensor_ref()?)
                .map_err(model_err)?,
        ))
    }
}
