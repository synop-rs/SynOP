//! Node-API v9 bindings for SynOP Foundation Layer (`synop-dtype` + `synop-opschema`).

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dtype::{
    cast_dense_bytes as rust_cast_dense_bytes, decode_fp4_e2m1_x2 as rust_decode_fp4_e2m1_x2,
    encode_fp4_e2m1_x2 as rust_encode_fp4_e2m1_x2,
    read_dense_elem_c128 as rust_read_dense_elem_c128,
    write_dense_elem_c128 as rust_write_dense_elem_c128, AccumulationPolicyTable, AmaxComputeAlgo,
    BitPackedSliceCodec, BitPackedWord, BlockAlignmentGuard, CustomQuantId, CustomQuantRegistry,
    DTypeCategory, DelayedAmaxCalculator, FloatSpec, FloatSpecLimits, GenericSoftFloatEngine,
    Philox4x32, PhiloxKey, PhiloxRng, QuantBlockRegistry, QuantBlockSpec, QuantScheme, RngDomain,
    RoundingMode, ScalarDType, SliceAlignmentVerdict, SliceFallbackPolicy, StorageFormat,
    SurrogateEvaluator, SurrogateKind, SurrogateParams,
};
use synop_opschema::{
    infer_core_op_meta as rust_infer_core_op_meta, CompileContext, CompileStance,
    ConcreteSymDimResolver, CoreOpTableView, DenormalMode, DeviceCapabilitiesSummary, DeviceHandle,
    DeviceId, DeviceKind, ExecutionContext, ExecutionMode, FeatureGateMask, LayoutContract,
    MetaInferenceContext, OpCode, OpDescriptor, SdpaBackendPref, SymDim, TensorMetaSpec,
    TensorShapeSpec, TOTAL_DEFINED_CORE_OPS,
};

fn val_err<E: std::fmt::Debug>(e: E) -> Error {
    Error::from_reason(format!("synop foundation error: {e:?}"))
}

pub(crate) fn parse_dtype(name: &str) -> Result<ScalarDType> {
    let lower = name.to_ascii_lowercase();
    for &dt in ScalarDType::ALL {
        if dt.canonical_name().eq_ignore_ascii_case(&lower) {
            return Ok(dt);
        }
    }
    match lower.as_str() {
        "bool" | "bool_" => Ok(ScalarDType::Bool),
        "u8" | "uint8" => Ok(ScalarDType::U8),
        "i8" | "int8" => Ok(ScalarDType::I8),
        "u16" | "uint16" => Ok(ScalarDType::U16),
        "i16" | "int16" => Ok(ScalarDType::I16),
        "u32" | "uint32" => Ok(ScalarDType::U32),
        "i32" | "int32" => Ok(ScalarDType::I32),
        "u64" | "uint64" => Ok(ScalarDType::U64),
        "i64" | "int64" => Ok(ScalarDType::I64),
        "u128" | "uint128" => Ok(ScalarDType::U128),
        "i128" | "int128" => Ok(ScalarDType::I128),
        "qint8" => Ok(ScalarDType::QInt8),
        "quint8" => Ok(ScalarDType::QUInt8),
        "qint32" => Ok(ScalarDType::QInt32),
        "f16" | "float16" => Ok(ScalarDType::F16),
        "bf16" | "bfloat16" => Ok(ScalarDType::BF16),
        "tf32" | "tfloat32" => Ok(ScalarDType::TF32),
        "f32" | "float32" => Ok(ScalarDType::F32),
        "f64" | "float64" => Ok(ScalarDType::F64),
        "f128" | "float128" => Ok(ScalarDType::F128),
        "f8_e4m3fn" | "float8_e4m3fn" => Ok(ScalarDType::F8E4M3FN),
        "f8_e5m2" | "float8_e5m2" => Ok(ScalarDType::F8E5M2),
        "f8_e4m3fnuz" | "float8_e4m3fnuz" => Ok(ScalarDType::F8E4M3FNUZ),
        "f8_e5m2fnuz" | "float8_e5m2fnuz" => Ok(ScalarDType::F8E5M2FNUZ),
        "f8_e8m0fnu" | "float8_e8m0fnu" => Ok(ScalarDType::F8E8M0FNU),
        "f8_e5m3fnu" | "float8_e5m3fnu" => Ok(ScalarDType::F8E5M3FNU),
        "f8_e3m4" | "float8_e3m4" => Ok(ScalarDType::F8E3M4),
        "f8_e4m3" | "float8_e4m3" => Ok(ScalarDType::F8E4M3),
        "f8_e4m3b11fnuz" | "float8_e4m3b11fnuz" => Ok(ScalarDType::F8E4M3B11FNUZ),
        "c32" | "complex32" => Ok(ScalarDType::C32),
        "c64" | "complex64" => Ok(ScalarDType::C64),
        "c128" | "complex128" => Ok(ScalarDType::C128),
        "c256" | "complex256" => Ok(ScalarDType::C256),
        _ => Err(Error::from_reason(format!("unknown ScalarDType '{name}'"))),
    }
}

fn quant_scheme_name(s: QuantScheme) -> &'static str {
    match s {
        QuantScheme::GgufQ4_0 => "gguf_q4_0",
        QuantScheme::GgufQ8_0 => "gguf_q8_0",
        QuantScheme::GgufQ4_K => "gguf_q4_k",
        QuantScheme::GgufQ5_K => "gguf_q5_k",
        QuantScheme::GgufQ6_K => "gguf_q6_k",
        QuantScheme::GgufIq2Xxs => "gguf_iq2_xxs",
        QuantScheme::GgufIq4Nl => "gguf_iq4_nl",
        QuantScheme::GgufQ4_1 => "gguf_q4_1",
        QuantScheme::GgufQ2_K => "gguf_q2_k",
        QuantScheme::GgufQ3_K => "gguf_q3_k",
        QuantScheme::GgufIq4Xs => "gguf_iq4_xs",
        QuantScheme::GgufIq3Xxs => "gguf_iq3_xxs",
        QuantScheme::GgufIq1S => "gguf_iq1_s",
        QuantScheme::Mxfp4E2M1 => "mxfp4_e2m1",
        QuantScheme::Nvfp4E2M1 => "nvfp4_e2m1",
        QuantScheme::Mxfp6E2M3 => "mxfp6_e2m3",
        QuantScheme::Mxfp6E3M2 => "mxfp6_e3m2",
        QuantScheme::Mxfp8E4M3 => "mxfp8_e4m3",
        QuantScheme::Mxfp8E5M2 => "mxfp8_e5m2",
        QuantScheme::Nf4 => "nf4",
        QuantScheme::AwqInt4 => "awq_int4",
        QuantScheme::GptqInt4 => "gptq_int4",
        QuantScheme::BitNet158 => "bitnet158",
        QuantScheme::BnbFp4 => "bnb_fp4",
        QuantScheme::HqqInt4 => "hqq_int4",
        QuantScheme::HqqInt2 => "hqq_int2",
    }
}

pub(crate) fn parse_quant_scheme(name: &str) -> Result<QuantScheme> {
    let lower = name.to_ascii_lowercase();
    for &s in QuantScheme::ALL {
        if quant_scheme_name(s) == lower {
            return Ok(s);
        }
    }
    Err(Error::from_reason(format!("unknown QuantScheme '{name}'")))
}

fn parse_float_spec(name: &str) -> Result<FloatSpec> {
    match name.to_ascii_lowercase().as_str() {
        "fp4_e2m1fn" => Ok(FloatSpec::FP4_E2M1FN),
        "fp6_e2m3fn" => Ok(FloatSpec::FP6_E2M3FN),
        "fp6_e3m2fn" => Ok(FloatSpec::FP6_E3M2FN),
        "f8_e4m3fn" | "float8_e4m3fn" => Ok(FloatSpec::F8_E4M3FN),
        "f8_e5m2" | "float8_e5m2" => Ok(FloatSpec::F8_E5M2),
        "bf16" | "bfloat16" => Ok(FloatSpec::BF16),
        "f16" | "float16" => Ok(FloatSpec::F16),
        "tf32" | "tfloat32" => Ok(FloatSpec::TF32),
        "f32" | "float32" => Ok(FloatSpec::F32),
        "f64" | "float64" => Ok(FloatSpec::F64),
        _ => Err(Error::from_reason(format!("unknown FloatSpec preset '{name}'"))),
    }
}

fn parse_rounding(mode: Option<String>) -> Result<RoundingMode> {
    match mode.as_deref().unwrap_or("rne").to_ascii_lowercase().as_str() {
        "rne" | "nearest_even" => Ok(RoundingMode::NearestEven),
        "rto" | "round_to_odd" => Ok(RoundingMode::RoundToOdd),
        "ties_away" => Ok(RoundingMode::TiesAway),
        "rtz" | "toward_zero" => Ok(RoundingMode::TowardZero),
        other => Err(Error::from_reason(format!("unknown RoundingMode '{other}'"))),
    }
}

// ============================================================================
// Foundation #1: synop-dtype
// ============================================================================

#[napi(object)]
pub struct DTypeInfo {
    pub canonical_name: String,
    pub category: String,
    pub bit_width: u32,
    pub byte_size: u32,
    pub is_floating: bool,
    pub is_integer: bool,
    pub is_complex: bool,
    pub is_signed: bool,
    pub is_fp8: bool,
}

#[napi]
pub fn dtype_all_names() -> Vec<String> {
    ScalarDType::ALL
        .iter()
        .map(|dt| dt.canonical_name().to_string())
        .collect()
}

#[napi]
pub fn dtype_info(name: String) -> Result<DTypeInfo> {
    let dt = parse_dtype(&name)?;
    Ok(DTypeInfo {
        canonical_name: dt.canonical_name().to_string(),
        category: format!("{:?}", dt.category()),
        bit_width: (dt.byte_size() * 8) as u32,
        byte_size: dt.byte_size() as u32,
        is_floating: dt.is_floating(),
        is_integer: dt.is_integer(),
        is_complex: dt.is_complex(),
        is_signed: dt.is_signed(),
        is_fp8: dt.is_floating() && dt.byte_size() == 1,
    })
}

#[napi]
pub fn dtype_classify_cast(src: String, dst: String) -> Result<String> {
    let s = parse_dtype(&src)?;
    let d = parse_dtype(&dst)?;
    Ok(format!("{:?}", AccumulationPolicyTable::classify_cast(s, d)))
}

#[napi(object)]
pub struct FloatSpecInfo {
    pub name: String,
    pub exp_bits: u32,
    pub mantissa_bits: u32,
    pub bias: i32,
    pub total_bits: u32,
    pub is_sub_byte: bool,
    pub has_inf: bool,
    pub has_nan: bool,
    pub supports_subnormal: bool,
    pub is_signed: bool,
    pub min_exponent: i32,
    pub max_exponent: i32,
}

#[napi]
pub fn dtype_float_spec_info(preset: String) -> Result<FloatSpecInfo> {
    let spec = parse_float_spec(&preset)?;
    let lim = spec.limits().map_err(val_err)?;
    Ok(FloatSpecInfo {
        name: preset,
        exp_bits: spec.exp_bits as u32,
        mantissa_bits: spec.mantissa_bits as u32,
        bias: spec.bias,
        total_bits: lim.total_bits as u32,
        is_sub_byte: spec.is_sub_byte(),
        has_inf: spec.has_inf,
        has_nan: spec.has_nan,
        supports_subnormal: spec.supports_subnormal,
        is_signed: spec.is_signed,
        min_exponent: lim.min_exponent,
        max_exponent: lim.max_exponent,
    })
}

#[napi]
pub fn dtype_softfloat_roundtrip_f32(
    preset: String,
    values: Float32Array,
    rounding: Option<String>,
) -> Result<Float32Array> {
    let spec = parse_float_spec(&preset)?;
    let rm = parse_rounding(rounding)?;
    let mut out = Vec::with_capacity(values.len());
    for (idx, &v) in values.as_ref().iter().enumerate() {
        let bits = GenericSoftFloatEngine::encode_from_f32(spec, v, rm, idx as u64).map_err(val_err)?;
        let dec = GenericSoftFloatEngine::decode_to_f32(spec, bits).map_err(val_err)?;
        out.push(dec);
    }
    Ok(Float32Array::new(out))
}

#[napi(object)]
pub struct QuantBlockSpecInfo {
    pub scheme: String,
    pub block_elements: u32,
    pub data_block_bytes: u32,
    pub alignment_bytes: u32,
    pub scale_granularity: String,
    pub scale_storage: String,
}

#[napi]
pub fn dtype_all_quant_schemes() -> Vec<String> {
    QuantScheme::ALL
        .iter()
        .map(|&s| quant_scheme_name(s).to_string())
        .collect()
}

#[napi]
pub fn dtype_quant_block_spec(scheme: String) -> Result<QuantBlockSpecInfo> {
    let s = parse_quant_scheme(&scheme)?;
    let spec = QuantBlockSpec::from_scheme(s);
    Ok(QuantBlockSpecInfo {
        scheme: quant_scheme_name(s).to_string(),
        block_elements: spec.block_elements as u32,
        data_block_bytes: spec.data_block_bytes as u32,
        alignment_bytes: spec.alignment_bytes as u32,
        scale_granularity: format!("{:?}", spec.scale_granularity),
        scale_storage: format!("{:?}", spec.scale_storage),
    })
}

#[napi(object)]
pub struct QuantizedBlockResult {
    pub data: Buffer,
    pub scales: Float32Array,
}

#[napi]
pub fn dtype_quantize_block_f32(
    scheme: String,
    values: Float32Array,
) -> Result<QuantizedBlockResult> {
    let s = parse_quant_scheme(&scheme)?;
    let codec = QuantBlockRegistry::codec(s);
    let n = values.len();
    let dst_bytes = codec.required_dst_bytes(n).map_err(val_err)?;
    let scale_len = codec.required_scale_f32s(n).map_err(val_err)?;
    let mut q_buf = vec![0u8; dst_bytes];
    let mut s_buf = vec![0.0f32; scale_len];
    codec
        .encode_from_f32(values.as_ref(), &mut q_buf, &mut s_buf, RoundingMode::NearestEven)
        .map_err(val_err)?;
    Ok(QuantizedBlockResult {
        data: Buffer::from(q_buf),
        scales: Float32Array::new(s_buf),
    })
}

#[napi]
pub fn dtype_dequantize_block_f32(
    scheme: String,
    data: Buffer,
    scales: Float32Array,
    numel: u32,
) -> Result<Float32Array> {
    let s = parse_quant_scheme(&scheme)?;
    let codec = QuantBlockRegistry::codec(s);
    let mut out = vec![0.0f32; numel as usize];
    codec
        .decode_to_f32(data.as_ref(), scales.as_ref(), &mut out)
        .map_err(val_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn dtype_quantized_dot_f32(
    scheme: String,
    data: Buffer,
    scales: Float32Array,
    rhs: Float32Array,
) -> Result<f64> {
    let s = parse_quant_scheme(&scheme)?;
    let codec = QuantBlockRegistry::codec(s);
    let mut deq = vec![0.0f32; rhs.len()];
    codec
        .decode_to_f32(data.as_ref(), scales.as_ref(), &mut deq)
        .map_err(val_err)?;
    let dot: f32 = deq.iter().zip(rhs.as_ref().iter()).map(|(a, b)| a * b).sum();
    Ok(dot as f64)
}

#[napi(object)]
pub struct QuantSliceVerdict {
    pub kind: String,
    pub start_block: i64,
    pub num_blocks: i64,
    pub data_byte_offset: i64,
    pub elem_trim_left: i64,
    pub elem_trim_right: i64,
}

#[napi]
pub fn dtype_validate_quant_slice(
    scheme: String,
    inner_offset: i64,
    inner_len: i64,
    allow_lazy_dequant: Option<bool>,
) -> Result<QuantSliceVerdict> {
    if inner_offset < 0 || inner_len < 0 {
        return Err(Error::from_reason("inner_offset and inner_len must be >= 0"));
    }
    let s = parse_quant_scheme(&scheme)?;
    let spec = QuantBlockSpec::from_scheme(s);
    let pol = if allow_lazy_dequant.unwrap_or(true) {
        SliceFallbackPolicy::ExplicitLazyDequant
    } else {
        SliceFallbackPolicy::RequireZeroCopy
    };
    let verdict =
        BlockAlignmentGuard::validate_slice(&spec, inner_offset as u64, inner_len as u64, pol)
            .map_err(val_err)?;
    Ok(match verdict {
        SliceAlignmentVerdict::ZeroCopyAligned {
            start_block,
            num_blocks,
            data_byte_offset,
        } => QuantSliceVerdict {
            kind: "zero_copy_aligned".to_string(),
            start_block: start_block as i64,
            num_blocks: num_blocks as i64,
            data_byte_offset: data_byte_offset as i64,
            elem_trim_left: 0,
            elem_trim_right: 0,
        },
        SliceAlignmentVerdict::RequiresLazyDequant {
            covering_start_block,
            covering_blocks,
            elem_trim_left,
            elem_trim_right,
        } => QuantSliceVerdict {
            kind: "requires_lazy_dequant".to_string(),
            start_block: covering_start_block as i64,
            num_blocks: covering_blocks as i64,
            data_byte_offset: 0,
            elem_trim_left: elem_trim_left as i64,
            elem_trim_right: elem_trim_right as i64,
        },
    })
}

#[napi(object)]
pub struct BitPackedResult {
    pub words: Vec<BigInt>,
    pub active_count: i64,
}

#[napi]
pub fn dtype_pack_bitpacked1(values: Float32Array, threshold: Option<f64>) -> Result<BitPackedResult> {
    let thresh = threshold.unwrap_or(0.5) as f32;
    let req = BitPackedSliceCodec::required_words(values.len() as u64).map_err(val_err)? as usize;
    let mut words = vec![BitPackedWord::ZERO; req];
    let active = BitPackedSliceCodec::pack_f32_heaviside(values.as_ref(), thresh, &mut words)
        .map_err(val_err)?;
    Ok(BitPackedResult {
        words: words.into_iter().map(|w| BigInt::from(w.raw())).collect(),
        active_count: active as i64,
    })
}

#[napi]
pub fn dtype_unpack_bitpacked1(words: Vec<BigInt>, num_bits: u32) -> Result<Float32Array> {
    let bp: Vec<BitPackedWord> = words
        .into_iter()
        .map(|b| BitPackedWord::from_u64(b.get_u64().1))
        .collect();
    let mut out = vec![0.0f32; num_bits as usize];
    BitPackedSliceCodec::unpack_to_f32(&bp, num_bits as usize, &mut out).map_err(val_err)?;
    Ok(Float32Array::new(out))
}

#[napi]
pub fn dtype_iter_active_bits(word: BigInt) -> Vec<u32> {
    BitPackedWord::from_u64(word.get_u64().1)
        .active_bits()
        .map(|b| b as u32)
        .collect()
}

#[napi]
pub fn dtype_surrogate_grad(
    kind: String,
    x: f64,
    alpha: Option<f64>,
    threshold: Option<f64>,
) -> Result<f64> {
    let sk = match kind.to_ascii_lowercase().as_str() {
        "atan" => SurrogateKind::ATan,
        "fast_sigmoid" => SurrogateKind::FastSigmoid,
        "superspike" | "super_spike" => SurrogateKind::SuperSpike,
        "triangular" => SurrogateKind::Triangular,
        "ste_identity" | "ste" => SurrogateKind::SteIdentity,
        "ste_clipped" => SurrogateKind::SteClipped,
        other => return Err(Error::from_reason(format!("unknown SurrogateKind '{other}'"))),
    };
    let mut params: SurrogateParams = sk.default_params();
    if let Some(a) = alpha {
        params.alpha = a as f32;
    }
    params.threshold = threshold.unwrap_or(0.0) as f32;
    params.validate(sk).map_err(val_err)?;
    Ok(SurrogateEvaluator::derivative(sk, params, x as f32) as f64)
}

#[napi]
pub fn dtype_compute_fp8_scale(
    amax: f64,
    target_dtype: String,
    margin_exp2: Option<i32>,
) -> Result<f64> {
    let dt = parse_dtype(&target_dtype)?;
    let s = DelayedAmaxCalculator::compute_fp8_scale(amax as f32, dt, margin_exp2.unwrap_or(0))
        .map_err(val_err)?;
    Ok(s as f64)
}

#[napi(object)]
pub struct Nvfp4TwoLevelScales {
    pub global_scale: f64,
    pub block_scale_bits: u32,
}

#[napi]
pub fn dtype_compute_nvfp4_two_level_scales(
    tensor_amax: f64,
    block_amax: f64,
) -> Result<Nvfp4TwoLevelScales> {
    let (sg, sb) =
        DelayedAmaxCalculator::compute_nvfp4_two_level_scales(tensor_amax as f32, block_amax as f32)
            .map_err(val_err)?;
    Ok(Nvfp4TwoLevelScales {
        global_scale: sg as f64,
        block_scale_bits: sb.to_bits() as u32,
    })
}

#[napi]
pub fn dtype_reduce_amax_history(
    history: Float32Array,
    algo: Option<String>,
    ema_decay: Option<f64>,
) -> Result<f64> {
    let a = match algo.as_deref().unwrap_or("max").to_ascii_lowercase().as_str() {
        "max" => AmaxComputeAlgo::Max,
        "most_recent" | "recent" => AmaxComputeAlgo::MostRecent,
        "ema" | "exponential_moving_avg" => AmaxComputeAlgo::ExponentialMovingAvg,
        other => return Err(Error::from_reason(format!("unknown AmaxComputeAlgo '{other}'"))),
    };
    let v = DelayedAmaxCalculator::reduce_amax_history(
        history.as_ref(),
        a,
        ema_decay.unwrap_or(0.9) as f32,
    )
    .map_err(val_err)?;
    Ok(v as f64)
}

#[napi]
pub fn dtype_cast_dense_bytes(src: Buffer, src_dtype: String, dst_dtype: String) -> Result<Buffer> {
    let s = parse_dtype(&src_dtype)?;
    let d = parse_dtype(&dst_dtype)?;
    let sb = s.byte_size();
    let db = d.byte_size();
    if sb == 0 || src.len() % sb != 0 {
        return Err(Error::from_reason(
            "src byte length must be a multiple of src_dtype byte_size",
        ));
    }
    let n = src.len() / sb;
    let mut dst = vec![0u8; n * db];
    rust_cast_dense_bytes(src.as_ref(), s, d, &mut dst).map_err(val_err)?;
    Ok(Buffer::from(dst))
}

#[napi]
pub fn dtype_encode_fp4_e2m1_x2(src: Float32Array) -> Result<Buffer> {
    if src.len() % 2 != 0 {
        return Err(Error::from_reason("encodeFp4E2m1X2 requires even element count"));
    }
    let mut dst = vec![0u8; src.len() / 2];
    rust_encode_fp4_e2m1_x2(src.as_ref(), &mut dst, RoundingMode::NearestEven).map_err(val_err)?;
    Ok(Buffer::from(dst))
}

#[napi]
pub fn dtype_decode_fp4_e2m1_x2(src: Buffer) -> Result<Float32Array> {
    let mut dst = vec![0.0f32; src.len() * 2];
    rust_decode_fp4_e2m1_x2(src.as_ref(), &mut dst).map_err(val_err)?;
    Ok(Float32Array::new(dst))
}

#[napi]
pub fn dtype_philox4x32_block(seed: BigInt, domain: BigInt, block_idx: BigInt) -> Vec<u32> {
    let pk = PhiloxKey::from_seed_domain(seed.get_u64().1, domain.get_u64().1);
    Philox4x32::sample_4(pk, block_idx.get_u64().1).to_vec()
}

/// Deterministic counter-based L0 Philox4x32 PRNG (`synop_dtype::PhiloxRng`).
#[napi]
pub struct NativePhiloxRng {
    inner: PhiloxRng,
}

#[napi]
impl NativePhiloxRng {
    #[napi(constructor)]
    pub fn new(seed: BigInt, domain: BigInt) -> Self {
        Self {
            inner: PhiloxRng::from_seed(seed.get_u64().1, domain.get_u64().1),
        }
    }

    #[napi]
    pub fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    #[napi]
    pub fn next_uniform_f32(&mut self, count: u32) -> Float32Array {
        let mut out = Vec::with_capacity(count as usize);
        for _ in 0..count {
            out.push(self.inner.next_unit_f32());
        }
        Float32Array::new(out)
    }

    #[napi]
    pub fn next_normal_f32(&mut self, count: u32) -> Float32Array {
        let mut out = Vec::with_capacity(count as usize);
        let mut i = 0u32;
        while i < count {
            let u1 = self.inner.next_open01_f32();
            let u2 = self.inner.next_unit_f32();
            let r = (-2.0f32 * u1.ln()).sqrt();
            let theta = 2.0f32 * std::f32::consts::PI * u2;
            out.push(r * theta.cos());
            i += 1;
            if i < count {
                out.push(r * theta.sin());
                i += 1;
            }
        }
        Float32Array::new(out)
    }

    #[napi]
    pub fn fork(&self, sub_tag: BigInt) -> Self {
        Self {
            inner: self.inner.fork(sub_tag.get_u64().1),
        }
    }

    #[napi]
    pub fn next_u64(&mut self) -> BigInt {
        BigInt::from(self.inner.next_u64())
    }

    #[napi]
    pub fn next_unit_f32(&mut self) -> f64 {
        self.inner.next_unit_f32() as f64
    }

    #[napi]
    pub fn next_open01_f32(&mut self) -> f64 {
        self.inner.next_open01_f32() as f64
    }

    #[napi]
    pub fn next_unit_f64(&mut self) -> f64 {
        self.inner.next_unit_f64()
    }

    #[napi]
    pub fn next_open01_f64(&mut self) -> f64 {
        self.inner.next_open01_f64()
    }

    #[napi]
    pub fn next_rademacher_f64(&mut self) -> f64 {
        self.inner.next_rademacher_f64()
    }

    #[napi]
    pub fn next_bounded_u32(&mut self, bound: u32) -> u32 {
        self.inner.next_bounded_u32(bound)
    }

    #[napi]
    pub fn next_bounded_u64(&mut self, bound: BigInt) -> BigInt {
        BigInt::from(self.inner.next_bounded_u64(bound.get_u64().1))
    }

    #[napi]
    pub fn shuffle_indices(&mut self, n: u32) -> Vec<u32> {
        let mut idx: Vec<usize> = (0..n as usize).collect();
        self.inner.shuffle(&mut idx);
        idx.into_iter().map(|i| i as u32).collect()
    }
}

#[napi(object)]
pub struct Complex128Pair {
    pub re: f64,
    pub im: f64,
}

#[napi]
pub fn dtype_complex_mul_f64(a_re: f64, a_im: f64, b_re: f64, b_im: f64) -> Complex128Pair {
    let a = synop_dtype::Complex128 { re: a_re, im: a_im };
    let b = synop_dtype::Complex128 { re: b_re, im: b_im };
    Complex128Pair {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}

#[napi]
pub fn dtype_validate_quant_inner_dim(scheme: String, inner_dim: i64) -> Result<bool> {
    if inner_dim < 0 {
        return Err(Error::from_reason("inner_dim must be >= 0"));
    }
    let s = parse_quant_scheme(&scheme)?;
    let spec = QuantBlockSpec::from_scheme(s);
    match BlockAlignmentGuard::validate_inner_dim(&spec, inner_dim as u64) {
        Ok(()) => Ok(true),
        Err(e) => Err(val_err(e)),
    }
}

#[napi]
pub fn dtype_read_dense_elem_c128(
    buf: Buffer,
    dtype: String,
    idx: u32,
) -> Result<Complex128Pair> {
    let dt = parse_dtype(&dtype)?;
    let bsz = dt.byte_size();
    let i = idx as usize;
    if bsz == 0 || i.saturating_add(1).saturating_mul(bsz) > buf.len() {
        return Err(Error::from_reason("index out of bounds for buffer"));
    }
    let (re, im) = rust_read_dense_elem_c128(buf.as_ref(), dt, i);
    Ok(Complex128Pair { re, im })
}

#[napi]
pub fn dtype_write_dense_elem_c128(dtype: String, re: f64, im: f64) -> Result<Buffer> {
    let dt = parse_dtype(&dtype)?;
    let bsz = dt.byte_size();
    if bsz == 0 {
        return Err(Error::from_reason("invalid zero-byte dtype"));
    }
    let mut buf = vec![0u8; bsz];
    rust_write_dense_elem_c128(&mut buf, dt, 0, re, im);
    Ok(Buffer::from(buf))
}

#[napi]
pub fn dtype_custom_quant_exists(id: u32) -> bool {
    u16::try_from(id)
        .ok()
        .and_then(|raw| CustomQuantId::from_raw(raw).ok())
        .and_then(CustomQuantRegistry::lookup)
        .is_some()
}

#[napi]
pub fn dtype_category(dtype: String) -> Result<String> {
    let dt = parse_dtype(&dtype)?;
    let cat: DTypeCategory = dt.category();
    Ok(format!("{cat:?}"))
}

#[napi(object)]
pub struct FloatSpecLimitsInfo {
    pub total_bits: u32,
    pub min_exponent: i32,
    pub max_exponent: i32,
    pub min_normal_bits: u32,
    pub max_finite_bits: u32,
    pub lowest_finite_bits: u32,
    pub min_subnormal_bits: Option<u32>,
    pub pos_inf_bits: Option<u32>,
    pub neg_inf_bits: Option<u32>,
    pub canonical_nan_bits: Option<u32>,
    pub max_finite_f32: f64,
    pub min_normal_f32: f64,
    pub default_rounding: String,
}

#[napi]
pub fn dtype_float_spec_limits(preset: String) -> Result<FloatSpecLimitsInfo> {
    let spec = parse_float_spec(&preset)?;
    let lim: FloatSpecLimits = spec.limits().map_err(val_err)?;
    Ok(FloatSpecLimitsInfo {
        total_bits: lim.total_bits as u32,
        min_exponent: lim.min_exponent,
        max_exponent: lim.max_exponent,
        min_normal_bits: lim.min_normal_bits,
        max_finite_bits: lim.max_finite_bits,
        lowest_finite_bits: lim.lowest_finite_bits,
        min_subnormal_bits: lim.min_subnormal_bits,
        pos_inf_bits: lim.pos_inf_bits,
        neg_inf_bits: lim.neg_inf_bits,
        canonical_nan_bits: lim.canonical_nan_bits,
        max_finite_f32: lim.max_finite_f32 as f64,
        min_normal_f32: lim.min_normal_f32 as f64,
        default_rounding: format!("{:?}", lim.default_rounding),
    })
}

#[napi]
pub fn dtype_validate_slice_f32(values: Float32Array) -> Result<()> {
    synop_dtype::validate_slice_f32(values.as_ref()).map_err(|(idx, err)| {
        Error::new(
            Status::InvalidArg,
            format!("non-finite f32 at index {idx}: {err}"),
        )
    })
}

#[napi]
pub fn dtype_validate_slice_f64(values: Float64Array) -> Result<()> {
    synop_dtype::validate_slice_f64(values.as_ref()).map_err(|(idx, err)| {
        Error::new(
            Status::InvalidArg,
            format!("non-finite f64 at index {idx}: {err}"),
        )
    })
}

#[napi]
pub fn dtype_finite_f32(v: f64) -> Result<f64> {
    synop_dtype::FiniteF32::try_new(v as f32)
        .map(|f| f.get() as f64)
        .map_err(|err| Error::new(Status::InvalidArg, format!("non-finite f32: {err}")))
}

#[napi]
pub fn dtype_finite_f64(v: f64) -> Result<f64> {
    synop_dtype::FiniteF64::try_new(v)
        .map(synop_dtype::FiniteF64::get)
        .map_err(|err| Error::new(Status::InvalidArg, format!("non-finite f64: {err}")))
}

#[napi]
pub fn dtype_positive_f32(v: f64) -> Result<f64> {
    synop_dtype::PositiveF32::try_new(v as f32)
        .map(|p| p.get() as f64)
        .map_err(|err| Error::new(Status::InvalidArg, format!("{err}")))
}

#[napi]
pub fn dtype_non_negative_f32(v: f64) -> Result<f64> {
    synop_dtype::NonNegativeF32::try_new(v as f32)
        .map(|p| p.get() as f64)
        .map_err(|err| Error::new(Status::InvalidArg, format!("{err}")))
}

#[napi]
pub fn dtype_unit_interval_f32(v: f64) -> Result<f64> {
    synop_dtype::UnitIntervalF32::try_new(v as f32)
        .map(|p| p.get() as f64)
        .map_err(|err| Error::new(Status::InvalidArg, format!("{err}")))
}

#[napi]
pub fn dtype_log_prob_f32(v: f64) -> Result<f64> {
    synop_dtype::LogProbF32::try_new(v as f32)
        .map(|p| p.get() as f64)
        .map_err(|err| Error::new(Status::InvalidArg, format!("{err}")))
}

#[napi(object)]
pub struct DTypeCodecCatalog {
    pub complex32_bytes: u32,
    pub complex64_bytes: u32,
    pub complex128_bytes: u32,
    pub complex256_bytes: u32,
    pub gguf_q4_0_block_bytes: u32,
    pub gguf_q8_0_block_bytes: u32,
    pub gguf_q4_k_block_bytes: u32,
    pub gguf_q5_k_block_bytes: u32,
    pub gguf_q6_k_block_bytes: u32,
    pub gguf_iq2_xxs_block_bytes: u32,
    pub gguf_iq4_nl_block_bytes: u32,
    pub dtype_tag_bytes: u32,
    pub storage_format_tag_bytes: u32,
}

/// Runtime catalog & compile-time type-coverage witness for all 112 `synop-dtype` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn dtype_codec_catalog() -> DTypeCodecCatalog {
    let _witness: Option<(
        synop_dtype::ActiveBitIter,
        synop_dtype::AwqInt4Codec,
        synop_dtype::BF16,
        synop_dtype::BitNet158Codec,
        synop_dtype::BitPackError,
        synop_dtype::BnbFp4Codec,
        synop_dtype::CastKind,
        synop_dtype::CompactFloatSpec,
        synop_dtype::CustomQuantEntry,
        synop_dtype::DTypeFormatError,
        synop_dtype::F128,
        synop_dtype::F16,
        synop_dtype::F8E3M4,
        synop_dtype::F8E4M3,
        synop_dtype::F8E4M3B11FNUZ,
        synop_dtype::F8E4M3FN,
        synop_dtype::F8E4M3FNUZ,
        synop_dtype::F8E5M2,
        synop_dtype::F8E5M2FNUZ,
        synop_dtype::F8E5M3FNU,
        synop_dtype::F8E8M0FNU,
        synop_dtype::DomainScalarError,
        synop_dtype::FiniteF32,
        synop_dtype::FiniteF64,
        synop_dtype::LogProbF32,
        synop_dtype::NonNegativeF32,
        synop_dtype::PositiveF32,
        synop_dtype::UnitIntervalF32,
        synop_dtype::GgufCodecError,
        synop_dtype::GgufIq1SCodec,
        synop_dtype::GgufIq3XxsCodec,
        synop_dtype::GgufIq4XsCodec,
        synop_dtype::GgufQ2KCodec,
        synop_dtype::GgufQ3KCodec,
        synop_dtype::GgufQ4_1Codec,
        synop_dtype::GgufScaleUnpacker,
        synop_dtype::GptqInt4Codec,
        synop_dtype::HqqInt2Codec,
        synop_dtype::HqqInt4Codec,
        synop_dtype::MicroscalingBlockView<'static>,
        synop_dtype::MicroscalingError,
        synop_dtype::Mxfp4Codec,
        synop_dtype::Mxfp6E2M3Codec,
        synop_dtype::Mxfp6E3M2Codec,
        synop_dtype::Mxfp8E4M3Codec,
        synop_dtype::Mxfp8E5M2Codec,
        synop_dtype::NanEncoding,
        synop_dtype::Nf4DoubleQuantCodec,
        synop_dtype::NonFiniteError,
        synop_dtype::Nvfp4TwoLevelCodec,
        synop_dtype::OverflowPolicy,
        synop_dtype::PackedSubByteCodec,
        synop_dtype::QInt32,
        synop_dtype::QInt8,
        synop_dtype::QUInt8,
        synop_dtype::QuantCodecError,
        synop_dtype::QuantSpecError,
        synop_dtype::QuantizedDotF32,
        synop_dtype::ScalarCastError,
        synop_dtype::ScaleGranularity,
        synop_dtype::ScaleStorageMode,
        synop_dtype::SoftFloatError,
        synop_dtype::TF32,
        synop_dtype::ZeroPolicy,
        &'static dyn synop_dtype::QuantCodecPair,
    )> = None;
    fn _assert_dtype_traits<
        A: synop_dtype::ScalarCodec,
        B: synop_dtype::ComplexScalar,
        C: synop_dtype::ScalarElement,
        D: synop_dtype::GgufBlockCodec,
        E: synop_dtype::Fp8Codec,
    >() {
    }
    let _assert_fn: fn() = _assert_dtype_traits::<
        f32,
        synop_dtype::Complex64,
        f32,
        synop_dtype::GgufQ4_0Block,
        synop_dtype::F8E4M3FN,
    >;
    DTypeCodecCatalog {
        complex32_bytes: std::mem::size_of::<synop_dtype::Complex32>() as u32,
        complex64_bytes: std::mem::size_of::<synop_dtype::Complex64>() as u32,
        complex128_bytes: std::mem::size_of::<synop_dtype::Complex128>() as u32,
        complex256_bytes: std::mem::size_of::<synop_dtype::Complex256>() as u32,
        gguf_q4_0_block_bytes: std::mem::size_of::<synop_dtype::GgufQ4_0Block>() as u32,
        gguf_q8_0_block_bytes: std::mem::size_of::<synop_dtype::GgufQ8_0Block>() as u32,
        gguf_q4_k_block_bytes: std::mem::size_of::<synop_dtype::GgufQ4KBlock>() as u32,
        gguf_q5_k_block_bytes: std::mem::size_of::<synop_dtype::GgufQ5KBlock>() as u32,
        gguf_q6_k_block_bytes: std::mem::size_of::<synop_dtype::GgufQ6KBlock>() as u32,
        gguf_iq2_xxs_block_bytes: std::mem::size_of::<synop_dtype::GgufIq2XxsBlock>() as u32,
        gguf_iq4_nl_block_bytes: std::mem::size_of::<synop_dtype::GgufIq4NlBlock>() as u32,
        dtype_tag_bytes: std::mem::size_of::<synop_dtype::SynopDTypeTag>() as u32,
        storage_format_tag_bytes: std::mem::size_of::<synop_dtype::SynopStorageFormatTag>() as u32,
    }
}

#[napi(object)]
pub struct RngDomainMap {
    pub weight_init: BigInt,
    pub dropout: BigInt,
    pub diffusion_init: BigInt,
    pub diffusion_step: BigInt,
    pub diffusion_timestep: BigInt,
    pub dlm_corrupt: BigInt,
    pub dlm_sample: BigInt,
    pub dlm_remask: BigInt,
    pub token_sample: BigInt,
    pub spec_verify: BigInt,
    pub data_shuffle: BigInt,
    pub sketch_linalg: BigInt,
    pub telemetry: BigInt,
}

#[napi]
pub fn dtype_rng_domains() -> RngDomainMap {
    RngDomainMap {
        weight_init: BigInt::from(RngDomain::WEIGHT_INIT),
        dropout: BigInt::from(RngDomain::DROPOUT),
        diffusion_init: BigInt::from(RngDomain::DIFFUSION_INIT),
        diffusion_step: BigInt::from(RngDomain::DIFFUSION_STEP),
        diffusion_timestep: BigInt::from(RngDomain::DIFFUSION_TIMESTEP),
        dlm_corrupt: BigInt::from(RngDomain::DLM_CORRUPT),
        dlm_sample: BigInt::from(RngDomain::DLM_SAMPLE),
        dlm_remask: BigInt::from(RngDomain::DLM_REMASK),
        token_sample: BigInt::from(RngDomain::TOKEN_SAMPLE),
        spec_verify: BigInt::from(RngDomain::SPEC_VERIFY),
        data_shuffle: BigInt::from(RngDomain::DATA_SHUFFLE),
        sketch_linalg: BigInt::from(RngDomain::SKETCH_LINALG),
        telemetry: BigInt::from(RngDomain::TELEMETRY),
    }
}

#[napi(object)]
pub struct TurboQuantMseResult {
    pub reconstructed: Float32Array,
    pub vector_norm: f64,
    pub packed_bytes: u32,
}

#[napi(object)]
pub struct TurboQuantProdResult {
    pub inner_product: f64,
    pub packed_bytes: u32,
}

#[napi]
pub fn dtype_turboquant_mse_roundtrip(
    values: Float32Array,
    bits: Option<u32>,
    seed: Option<BigInt>,
) -> Result<TurboQuantMseResult> {
    let b = bits.unwrap_or(3) as u8;
    let s = seed.map(|v| v.get_u64().1).unwrap_or(42);
    let tq_bits = synop_dtype::TurboQuantBits::from_u8(b)
        .ok_or_else(|| Error::from_reason(format!("TurboQuant bits must be 2, 3, or 4 (got {b})")))?;
    let src = values.as_ref();
    let d = src.len();
    let mut scratch_rot = vec![0.0f32; d];
    let mut scratch_idx = vec![0u8; d];
    let packed_len = tq_bits.packed_index_bytes(d);
    let mut packed = vec![0u8; packed_len];
    let norm = synop_dtype::quantize_mse_into(
        src,
        tq_bits,
        s,
        &mut scratch_rot,
        &mut scratch_idx,
        &mut packed,
    )
    .map_err(val_err)?;
    let mut out = vec![0.0f32; d];
    synop_dtype::dequantize_mse_into(&packed, norm, tq_bits, s, &mut scratch_idx, &mut out)
        .map_err(val_err)?;
    Ok(TurboQuantMseResult {
        reconstructed: Float32Array::new(out),
        vector_norm: norm as f64,
        packed_bytes: (packed_len + 4) as u32,
    })
}

#[napi]
pub fn dtype_turboquant_prod_inner_product(
    q: Float32Array,
    k: Float32Array,
    bits: Option<u32>,
    seed: Option<BigInt>,
) -> Result<TurboQuantProdResult> {
    let q_s = q.as_ref();
    let k_s = k.as_ref();
    if q_s.len() != k_s.len() {
        return Err(Error::from_reason("q and k must have identical length"));
    }
    let b = bits.unwrap_or(4) as u8;
    let s = seed.map(|v| v.get_u64().1).unwrap_or(42);
    let mse_bits = match synop_dtype::TurboQuantBits::from_u8(b) {
        Some(synop_dtype::TurboQuantBits::Bits3) => synop_dtype::TurboQuantBits::Bits2,
        Some(synop_dtype::TurboQuantBits::Bits4) => synop_dtype::TurboQuantBits::Bits3,
        _ => {
            return Err(Error::from_reason(format!(
                "TurboQuant_prod requires total bits in {{3, 4}} (got {b})"
            )));
        }
    };
    let d = k_s.len();
    let mut scratch_rot = vec![0.0f32; d];
    let mut scratch_idx = vec![0u8; d];
    let mse_packed_len = mse_bits.packed_index_bytes(d);
    let mut mse_packed = vec![0u8; mse_packed_len];
    let norm = synop_dtype::quantize_mse_into(
        k_s,
        mse_bits,
        s,
        &mut scratch_rot,
        &mut scratch_idx,
        &mut mse_packed,
    )
    .map_err(val_err)?;
    let mut k_hat = vec![0.0f32; d];
    synop_dtype::dequantize_mse_into(
        &mse_packed,
        norm,
        mse_bits,
        s,
        &mut scratch_idx,
        &mut k_hat,
    )
    .map_err(val_err)?;
    let residual: Vec<f32> = k_s.iter().zip(k_hat.iter()).map(|(a, b)| a - b).collect();
    let qjl_bytes = d.div_ceil(8);
    let mut sign_bits = vec![0u8; qjl_bytes];
    let rnorm = synop_dtype::qjl_sketch_residual_into(&residual, s, &mut sign_bits)
        .map_err(val_err)?;
    let base: f64 = q_s.iter().zip(k_hat.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
    let corr = synop_dtype::qjl_residual_inner_product(q_s, rnorm, &sign_bits, s)
        .map_err(val_err)? as f64;
    Ok(TurboQuantProdResult {
        inner_product: base + corr,
        packed_bytes: (mse_packed_len + qjl_bytes + 8) as u32,
    })
}

// ============================================================================
// Foundation #2: synop-opschema
// ============================================================================

#[napi(object)]
pub struct OpDescriptorInfo {
    pub opcode: u32,
    pub name: String,
    pub qualified_name: String,
    pub namespace: String,
    pub domain: String,
    pub arity_in: u32,
    pub arity_out: u32,
    pub flags: BigInt,
    pub adjoint_policy: String,
    pub args: Vec<String>,
    pub returns: Vec<String>,
    pub doc: String,
}

fn to_op_info(op: &OpDescriptor) -> OpDescriptorInfo {
    OpDescriptorInfo {
        opcode: op.opcode.raw(),
        name: op.name().to_string(),
        qualified_name: op.qualified_name().to_string(),
        namespace: op.cold.namespace.to_string(),
        domain: format!("{:?}", op.domain),
        arity_in: op.arity_in as u32,
        arity_out: op.arity_out as u32,
        flags: BigInt::from(op.flags.0),
        adjoint_policy: format!("{:?}", op.adjoint),
        args: op.cold.args.iter().map(|a| a.name().to_string()).collect(),
        returns: op.cold.returns.iter().map(|r| format!("{r:?}")).collect(),
        doc: op.cold.doc.to_string(),
    }
}

#[napi]
pub fn opschema_total_defined_core_ops() -> u32 {
    TOTAL_DEFINED_CORE_OPS as u32
}

#[napi]
pub fn opschema_list_ops() -> Vec<OpDescriptorInfo> {
    CoreOpTableView::pin_core_op_table()
        .ops
        .iter()
        .map(to_op_info)
        .collect()
}

#[napi]
pub fn opschema_get_op(opcode: u32) -> Result<OpDescriptorInfo> {
    let op = CoreOpTableView::pin_core_op_table()
        .get_by_opcode(OpCode(opcode))
        .map_err(val_err)?;
    Ok(to_op_info(op))
}

#[napi]
pub fn opschema_get_op_by_name(name: String) -> Result<OpDescriptorInfo> {
    for op in CoreOpTableView::pin_core_op_table().ops {
        if op.name() == name || op.qualified_name() == name {
            return Ok(to_op_info(op));
        }
    }
    Err(Error::from_reason(format!("unknown core op '{name}'")))
}

#[napi(object)]
pub struct OpNumericPolicyInfo {
    pub input_promote_rule: String,
    pub coord_and_aux_guard: String,
    pub low_prec_allow_mask: BigInt,
    pub fp32_coord_operand_mask: u32,
    pub fwd_accum_dtype: String,
    pub bwd_accum_dtype: String,
    pub min_reduce_dtype: String,
}

#[napi]
pub fn opschema_get_numeric_policy(opcode: u32) -> Result<OpNumericPolicyInfo> {
    let op = CoreOpTableView::pin_core_op_table()
        .get_by_opcode(OpCode(opcode))
        .map_err(val_err)?;
    let p = op.numeric_policy;
    Ok(OpNumericPolicyInfo {
        input_promote_rule: format!("{:?}", p.input_promote_rule),
        coord_and_aux_guard: format!("{:?}", p.coord_and_aux_guard),
        low_prec_allow_mask: BigInt::from(p.low_prec_allow_mask as u64),
        fp32_coord_operand_mask: p.fp32_coord_operand_mask as u32,
        fwd_accum_dtype: p.fwd_accum_dtype.canonical_name().to_string(),
        bwd_accum_dtype: p.bwd_accum_dtype.canonical_name().to_string(),
        min_reduce_dtype: p.min_reduce_dtype.canonical_name().to_string(),
    })
}

#[napi(object)]
pub struct InferredTensorMeta {
    pub dims: Vec<i64>,
    pub format: String,
}

#[napi]
pub fn opschema_infer_core_op_meta(
    opcode: u32,
    input_shapes: Vec<Vec<i64>>,
    input_dtypes: Vec<String>,
) -> Result<Vec<InferredTensorMeta>> {
    if input_shapes.len() != input_dtypes.len() {
        return Err(Error::from_reason(
            "input_shapes and input_dtypes must have equal length",
        ));
    }
    let desc = CoreOpTableView::pin_core_op_table()
        .get_by_opcode(OpCode(opcode))
        .map_err(val_err)?;
    let mut inputs = Vec::with_capacity(input_shapes.len());
    for (sh, dt_name) in input_shapes.iter().zip(input_dtypes.iter()) {
        let dt = parse_dtype(dt_name)?;
        let syms: Vec<SymDim> = sh
            .iter()
            .map(|&d| SymDim::concrete(d))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(val_err)?;
        let shape = TensorShapeSpec::from_slice(&syms).map_err(val_err)?;
        inputs.push(TensorMetaSpec::new(
            shape,
            StorageFormat::Dense(dt),
            LayoutContract::Contiguous,
        ));
    }
    let mut resolver = ConcreteSymDimResolver::new();
    let empty_shape = TensorShapeSpec::from_concrete(&[]).map_err(val_err)?;
    let mut outputs = [TensorMetaSpec::new(
        empty_shape,
        StorageFormat::Dense(ScalarDType::F32),
        LayoutContract::Contiguous,
    ); 4];
    let mut mctx = MetaInferenceContext {
        opcode: desc.opcode,
        inputs: &inputs,
        attrs: &[],
        resolver: &mut resolver,
        exec: ExecutionContext::default(),
        outputs: &mut outputs,
        output_count: 0,
    };
    rust_infer_core_op_meta(&mut mctx).map_err(val_err)?;
    let n_out = mctx.output_count;
    let mut res = Vec::with_capacity(n_out);
    for o in &outputs[..n_out] {
        let dims: Vec<i64> = (0..o.shape.rank as usize)
            .map(|i| o.shape.dims[i].as_concrete().unwrap_or(-1))
            .collect();
        res.push(InferredTensorMeta {
            dims,
            format: format!("{:?}", o.format),
        });
    }
    Ok(res)
}

#[napi(object)]
pub struct CompileContextCheck {
    pub stance: String,
    pub exec_mode: String,
    pub sdpa_pref: String,
    pub denormal_mode: String,
    pub allows_recompile: bool,
    pub is_lazy: bool,
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn opschema_check_compile_context(
    stance: Option<String>,
    exec_mode: Option<String>,
    sdpa_pref: Option<String>,
    flush_denormals: Option<bool>,
    frame_count: Option<u32>,
    accum_count: Option<u32>,
) -> Result<CompileContextCheck> {
    let st = match stance.as_deref().unwrap_or("default").to_ascii_lowercase().as_str() {
        "default" | "release" => CompileStance::Default,
        "static_only" | "aot" => CompileStance::StaticOnly,
        "no_recompile" | "jit" => CompileStance::NoRecompile,
        "force_eager" | "eager" => CompileStance::ForceEager,
        other => return Err(Error::from_reason(format!("unknown CompileStance '{other}'"))),
    };
    let em = match exec_mode.as_deref().unwrap_or("eager").to_ascii_lowercase().as_str() {
        "lazy" => ExecutionMode::Lazy,
        "eager" => ExecutionMode::Eager,
        other => return Err(Error::from_reason(format!("unknown ExecutionMode '{other}'"))),
    };
    let sp = match sdpa_pref.as_deref().unwrap_or("auto").to_ascii_lowercase().as_str() {
        "auto" | "flash_auto" => SdpaBackendPref::FlashAuto,
        "flash" | "flash_only" => SdpaBackendPref::FlashOnly,
        "mem_efficient" => SdpaBackendPref::MemEfficient,
        "math" | "math_exact" => SdpaBackendPref::MathExact,
        "flex" | "flex_block_sparse" => SdpaBackendPref::FlexBlockSparse,
        other => return Err(Error::from_reason(format!("unknown SdpaBackendPref '{other}'"))),
    };
    let dm = if flush_denormals.unwrap_or(false) {
        DenormalMode::FlushToZero
    } else {
        DenormalMode::Preserve
    };
    let mut exec = ExecutionContext::DEFAULT;
    exec.sdpa_pref = sp;
    exec.denormal = dm;
    let caps = DeviceCapabilitiesSummary {
        owner: DeviceHandle::new(DeviceKind::CPU, DeviceId(0)),
        arch_code: 0,
        arch_revision: 0,
        warp_size: 1,
        compute_unit_count: 1,
        shared_mem_per_block_bytes: 0,
        max_threads_per_block: 1,
        l2_cache_bytes: 0,
        vmm_granularity_bytes: 4096,
        total_memory_bytes: 0,
        peak_mem_bandwidth_gbps: 0,
        max_alignment_bytes: 64,
        cache_line_bytes: 64,
        native_dtypes_mask: 0,
        tensor_core_dtypes_mask: 0,
        quant_hw_mask: 0,
        compute_features: 0,
        memory_features: 0,
        collective_features: 0,
    };
    let _ = FeatureGateMask::EMPTY;
    let ctx = CompileContext {
        exec,
        active_probe_sig: 0,
        caps: &caps,
        eval_gen: 0,
        recompile_limits: (8, 64),
        mode: em,
        stance: st,
    };
    Ok(CompileContextCheck {
        stance: format!("{st:?}"),
        exec_mode: format!("{em:?}"),
        sdpa_pref: format!("{sp:?}"),
        denormal_mode: format!("{dm:?}"),
        allows_recompile: ctx.allows_recompile(
            frame_count.unwrap_or(0) as u16,
            accum_count.unwrap_or(0) as u16,
        ),
        is_lazy: ctx.is_lazy(),
    })
}

#[napi(object)]
pub struct OpDetailsInfo {
    pub name: String,
    pub qualified_name: String,
    pub domain: String,
    pub adjoint_policy: String,
    pub args: Vec<String>,
    pub returns: Vec<String>,
    pub doc: String,
}

#[napi]
pub fn opschema_get_op_details(opcode: u32) -> Result<OpDetailsInfo> {
    let table = CoreOpTableView::pin_core_op_table();
    let desc = table
        .ops
        .iter()
        .find(|op| op.opcode.raw() == opcode)
        .ok_or_else(|| Error::from_reason(format!("unknown OpCode {opcode}")))?;
    let adj: synop_opschema::AdjointPolicy = desc.adjoint;
    let dom: synop_opschema::OpDomainTag = desc.domain;
    let cold: &synop_opschema::OpColdMeta = desc.cold;
    let args: Vec<String> = cold
        .args
        .iter()
        .map(|a: &synop_opschema::ArgSpec| a.name().to_string())
        .collect();
    let returns: Vec<String> = cold
        .returns
        .iter()
        .map(|r: &synop_opschema::ReturnSpec| format!("{r:?}"))
        .collect();
    Ok(OpDetailsInfo {
        name: desc.name().to_string(),
        qualified_name: desc.qualified_name().to_string(),
        domain: format!("{dom:?}"),
        adjoint_policy: format!("{adj:?}"),
        args,
        returns,
        doc: cold.doc.to_string(),
    })
}

#[napi(object)]
pub struct OpSchemaSlotCatalog {
    pub schema_abi_version: u32,
    pub core_op_table_len: u32,
    pub core_op_slots_len: u32,
    pub active_slot_count: u32,
    pub path_id_bytes: u32,
    pub region_id_bytes: u32,
    pub sharding_spec_id_bytes: u32,
    pub sym_dim_id_bytes: u32,
    pub alias_group_id_bytes: u32,
}

/// Runtime catalog & compile-time type-coverage witness for all 43 `synop-opschema` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn opschema_slot_catalog() -> OpSchemaSlotCatalog {
    let table_len = synop_opschema::CORE_OP_TABLE.len();
    let slots: &[synop_opschema::CoreOpSlot] = synop_opschema::CORE_OP_SLOTS;
    let active_slots = slots.iter().filter(|s| s.0 != u16::MAX).count();
    let _witness: Option<(
        synop_opschema::AttrValueSpec<'static>,
        synop_opschema::FiveAxisNumericPolicy,
        synop_opschema::OpFlags,
        synop_opschema::OpSchemaError,
        synop_opschema::PrecisionPolicy,
        Box<dyn synop_opschema::SymDimResolver>,
    )> = None;
    #[allow(dead_code)]
    struct _OpMetaProbe<T: synop_opschema::OpMeta>(std::marker::PhantomData<T>);
    let _ = std::mem::size_of::<Option<_OpMetaProbe<synop_opschema::ops::reduce::ReduceMetaRule>>>();
    OpSchemaSlotCatalog {
        schema_abi_version: synop_opschema::SCHEMA_ABI_VERSION,
        core_op_table_len: table_len as u32,
        core_op_slots_len: slots.len() as u32,
        active_slot_count: active_slots as u32,
        path_id_bytes: std::mem::size_of::<synop_opschema::PathId>() as u32,
        region_id_bytes: std::mem::size_of::<synop_opschema::RegionId>() as u32,
        sharding_spec_id_bytes: std::mem::size_of::<synop_opschema::ShardingSpecId>() as u32,
        sym_dim_id_bytes: std::mem::size_of::<synop_opschema::SymDimId>() as u32,
        alias_group_id_bytes: std::mem::size_of::<synop_opschema::AliasGroupId>() as u32,
    }
}
