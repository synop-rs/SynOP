use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_dtype::{
    cast_dense_bytes as rust_cast_dense_bytes,
    decode_fp4_e2m1_x2 as rust_decode_fp4_e2m1_x2,
    encode_fp4_e2m1_x2 as rust_encode_fp4_e2m1_x2,
    AccumulationPolicyTable,
    AmaxComputeAlgo,
    BitPackedSliceCodec,
    BitPackedWord,
    BlockAlignmentGuard,
    DelayedAmaxCalculator,
    FloatSpec,
    GenericSoftFloatEngine,
    Philox4x32,
    PhiloxKey,
    QuantBlockRegistry,
    QuantBlockSpec,
    QuantScheme,
    RoundingMode,
    ScalarDType,
    SliceAlignmentVerdict,
    SliceFallbackPolicy,
    SurrogateEvaluator,
    SurrogateKind,
    SurrogateParams,
};

pub(super) fn val_err<E: std::fmt::Debug>(e: E) -> Error {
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

pub(super) fn parse_float_spec(name: &str) -> Result<FloatSpec> {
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
