use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_dtype::{
    read_dense_elem_c128 as rust_read_dense_elem_c128,
    write_dense_elem_c128 as rust_write_dense_elem_c128,
    BlockAlignmentGuard,
    CustomQuantId,
    CustomQuantRegistry,
    DTypeCategory,
    FloatSpecLimits,
    PhiloxRng,
    QuantBlockSpec,
    RngDomain,
};

use super::dtype::{parse_dtype, parse_float_spec, parse_quant_scheme, val_err};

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
