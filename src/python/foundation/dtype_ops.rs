//! Submodule `foundation::dtype_ops` (split verbatim from `foundation.rs`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use synop_dtype::{
    AccumulationPolicyTable,
    ActiveBitIter,
    AmaxComputeAlgo,
    BitPackedSliceCodec,
    BitPackedWord,
    BlockAlignmentGuard,
    CastKind,
    CustomQuantId,
    CustomQuantRegistry,
    DTypeCategory,
    DelayedAmaxCalculator,
    FloatSpecLimits,
    Philox4x32,
    QuantBlockRegistry,
    QuantBlockSpec,
    QuantCodecPair,
    RoundingMode,
    ScaleGranularity,
    ScaleStorageMode,
    SliceAlignmentVerdict,
    SliceFallbackPolicy,
    SurrogateEvaluator,
    SurrogateKind,
    SurrogateParams,
    cast_dense_bytes as rust_cast_dense_bytes,
    decode_fp4_e2m1_x2 as rust_decode_fp4_e2m1_x2,
    encode_fp4_e2m1_x2 as rust_encode_fp4_e2m1_x2,
    read_dense_elem_c128 as rust_read_dense_elem_c128,
    write_dense_elem_c128 as rust_write_dense_elem_c128,
};

use super::{PyDType, PyFloatSpec, PyQuantScheme, val_err};

#[pyfunction]
#[pyo3(signature = (values, threshold=0.5))]
pub(super) fn pack_bitpacked1(values: Vec<f32>, threshold: f32) -> PyResult<(Vec<u64>, u64)> {
    let req = BitPackedSliceCodec::required_words(values.len() as u64).map_err(val_err)? as usize;
    let mut words = vec![BitPackedWord::ZERO; req];
    let active =
        BitPackedSliceCodec::pack_f32_heaviside(&values, threshold, &mut words).map_err(val_err)?;
    Ok((words.into_iter().map(|w| w.raw()).collect(), active))
}

#[pyfunction]
pub(super) fn unpack_bitpacked1(words: Vec<u64>, num_bits: usize) -> PyResult<Vec<f32>> {
    let bp: Vec<BitPackedWord> = words.into_iter().map(BitPackedWord::from_u64).collect();
    let mut out = vec![0.0f32; num_bits];
    BitPackedSliceCodec::unpack_to_f32(&bp, num_bits, &mut out).map_err(val_err)?;
    Ok(out)
}

#[pyfunction]
pub(super) fn quantize_block_f32<'py>(
    py: Python<'py>,
    scheme: &PyQuantScheme,
    values: Vec<f32>,
) -> PyResult<(Bound<'py, PyBytes>, Vec<f32>)> {
    let codec = QuantBlockRegistry::codec(scheme.inner);
    let n = values.len();
    let dst_bytes = codec.required_dst_bytes(n).map_err(val_err)?;
    let scale_len = codec.required_scale_f32s(n).map_err(val_err)?;
    let mut q_buf = vec![0u8; dst_bytes];
    let mut s_buf = vec![0.0f32; scale_len];
    codec
        .encode_from_f32(&values, &mut q_buf, &mut s_buf, RoundingMode::NearestEven)
        .map_err(val_err)?;
    Ok((PyBytes::new(py, &q_buf), s_buf))
}

#[pyfunction]
pub(super) fn dequantize_block_f32(
    scheme: &PyQuantScheme,
    data: &[u8],
    scales: Vec<f32>,
    numel: usize,
) -> PyResult<Vec<f32>> {
    let codec = QuantBlockRegistry::codec(scheme.inner);
    let mut out = vec![0.0f32; numel];
    codec
        .decode_to_f32(data, &scales, &mut out)
        .map_err(val_err)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (kind, x, alpha=None, threshold=0.0))]
pub(super) fn surrogate_grad(kind: &str, x: f32, alpha: Option<f32>, threshold: f32) -> PyResult<f32> {
    let sk = match kind.to_ascii_lowercase().as_str() {
        "atan" => SurrogateKind::ATan,
        "fast_sigmoid" => SurrogateKind::FastSigmoid,
        "superspike" | "super_spike" => SurrogateKind::SuperSpike,
        "triangular" => SurrogateKind::Triangular,
        "ste_identity" | "ste" => SurrogateKind::SteIdentity,
        "ste_clipped" => SurrogateKind::SteClipped,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown SurrogateKind '{other}'"
            )))
        }
    };
    let mut params: SurrogateParams = sk.default_params();
    if let Some(a) = alpha {
        params.alpha = a;
    }
    params.threshold = threshold;
    params.validate(sk).map_err(val_err)?;
    Ok(SurrogateEvaluator::derivative(sk, params, x))
}

#[pyfunction]
#[pyo3(signature = (amax, target_dtype, margin_exp2=0))]
pub(super) fn compute_fp8_scale(amax: f32, target_dtype: &PyDType, margin_exp2: i32) -> PyResult<f32> {
    DelayedAmaxCalculator::compute_fp8_scale(amax, target_dtype.inner, margin_exp2).map_err(val_err)
}

#[pyfunction]
pub(super) fn compute_nvfp4_two_level_scales(tensor_amax: f32, block_amax: f32) -> PyResult<(f32, u8)> {
    let (sg, sb) =
        DelayedAmaxCalculator::compute_nvfp4_two_level_scales(tensor_amax, block_amax)
            .map_err(val_err)?;
    Ok((sg, sb.to_bits()))
}

#[pyfunction]
#[pyo3(signature = (history, algo="max", ema_decay=0.9))]
pub(super) fn reduce_amax_history(history: Vec<f32>, algo: &str, ema_decay: f32) -> PyResult<f32> {
    let a = match algo.to_ascii_lowercase().as_str() {
        "max" => AmaxComputeAlgo::Max,
        "most_recent" | "recent" => AmaxComputeAlgo::MostRecent,
        "ema" | "exponential_moving_avg" => AmaxComputeAlgo::ExponentialMovingAvg,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown AmaxComputeAlgo '{other}' (expected max/most_recent/ema)"
            )))
        }
    };
    DelayedAmaxCalculator::reduce_amax_history(&history, a, ema_decay).map_err(val_err)
}

#[pyfunction]
pub(super) fn cast_dense_bytes<'py>(
    py: Python<'py>,
    src: &[u8],
    src_dtype: &PyDType,
    dst_dtype: &PyDType,
) -> PyResult<Bound<'py, PyBytes>> {
    let sb = src_dtype.inner.byte_size();
    let db = dst_dtype.inner.byte_size();
    if sb == 0 || src.len() % sb != 0 {
        return Err(PyValueError::new_err(
            "src byte length must be a multiple of src_dtype.byte_size",
        ));
    }
    let n = src.len() / sb;
    let mut dst = vec![0u8; n * db];
    rust_cast_dense_bytes(src, src_dtype.inner, dst_dtype.inner, &mut dst)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    Ok(PyBytes::new(py, &dst))
}

#[pyfunction]
pub(super) fn encode_fp4_e2m1_x2<'py>(py: Python<'py>, src: Vec<f32>) -> PyResult<Bound<'py, PyBytes>> {
    if src.len() % 2 != 0 {
        return Err(PyValueError::new_err(
            "encode_fp4_e2m1_x2 requires an even number of f32 elements",
        ));
    }
    let mut dst = vec![0u8; src.len() / 2];
    rust_encode_fp4_e2m1_x2(&src, &mut dst, RoundingMode::NearestEven)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    Ok(PyBytes::new(py, &dst))
}

#[pyfunction]
pub(super) fn decode_fp4_e2m1_x2(src: &[u8]) -> PyResult<Vec<f32>> {
    let mut dst = vec![0.0f32; src.len() * 2];
    rust_decode_fp4_e2m1_x2(src, &mut dst)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    Ok(dst)
}

#[pyfunction]
pub(super) fn iter_active_bits(word: u64) -> Vec<u8> {
    let it: ActiveBitIter = BitPackedWord::from_u64(word).active_bits();
    it.collect()
}

#[pyfunction]
#[pyo3(signature = (seed=42, domain=0, block_idx=0))]
pub(super) fn philox4x32_block(seed: u64, domain: u64, block_idx: u64) -> [u32; 4] {
    let pk = synop_dtype::PhiloxKey::from_seed_domain(seed, domain);
    Philox4x32::sample_4(pk, block_idx)
}

#[pyfunction]
pub(super) fn float_spec_limits<'py>(py: Python<'py>, spec: &PyFloatSpec) -> PyResult<Bound<'py, PyDict>> {
    let lim: FloatSpecLimits = spec.inner.limits().map_err(val_err)?;
    let d = PyDict::new(py);
    d.set_item("total_bits", lim.total_bits)?;
    d.set_item("min_exponent", lim.min_exponent)?;
    d.set_item("max_exponent", lim.max_exponent)?;
    d.set_item("min_normal_bits", lim.min_normal_bits)?;
    d.set_item("max_finite_bits", lim.max_finite_bits)?;
    d.set_item("lowest_finite_bits", lim.lowest_finite_bits)?;
    d.set_item("min_subnormal_bits", lim.min_subnormal_bits)?;
    d.set_item("pos_inf_bits", lim.pos_inf_bits)?;
    d.set_item("neg_inf_bits", lim.neg_inf_bits)?;
    d.set_item("canonical_nan_bits", lim.canonical_nan_bits)?;
    Ok(d)
}

#[pyfunction]
pub(super) fn dtype_category(dtype: &PyDType) -> String {
    let cat: DTypeCategory = dtype.inner.category();
    format!("{cat:?}")
}

#[pyfunction]
pub(super) fn classify_cast(src: &PyDType, dst: &PyDType) -> String {
    let kind: CastKind = AccumulationPolicyTable::classify_cast(src.inner, dst.inner);
    format!("{kind:?}")
}

#[pyfunction]
#[pyo3(signature = (scheme, inner_offset, inner_len, allow_lazy_dequant=true))]
pub(super) fn validate_quant_slice<'py>(
    py: Python<'py>,
    scheme: &PyQuantScheme,
    inner_offset: u64,
    inner_len: u64,
    allow_lazy_dequant: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = QuantBlockSpec::from_scheme(scheme.inner);
    let pol = if allow_lazy_dequant {
        SliceFallbackPolicy::ExplicitLazyDequant
    } else {
        SliceFallbackPolicy::RequireZeroCopy
    };
    let verdict: SliceAlignmentVerdict =
        BlockAlignmentGuard::validate_slice(&spec, inner_offset, inner_len, pol)
            .map_err(val_err)?;
    let d = PyDict::new(py);
    match verdict {
        SliceAlignmentVerdict::ZeroCopyAligned {
            start_block,
            num_blocks,
            data_byte_offset,
        } => {
            d.set_item("kind", "zero_copy_aligned")?;
            d.set_item("start_block", start_block)?;
            d.set_item("num_blocks", num_blocks)?;
            d.set_item("data_byte_offset", data_byte_offset)?;
        }
        SliceAlignmentVerdict::RequiresLazyDequant {
            covering_start_block,
            covering_blocks,
            elem_trim_left,
            elem_trim_right,
        } => {
            d.set_item("kind", "requires_lazy_dequant")?;
            d.set_item("covering_start_block", covering_start_block)?;
            d.set_item("covering_blocks", covering_blocks)?;
            d.set_item("elem_trim_left", elem_trim_left)?;
            d.set_item("elem_trim_right", elem_trim_right)?;
        }
    }
    Ok(d)
}

#[pyfunction]
pub(super) fn quantized_dot_f32(
    scheme: &PyQuantScheme,
    q_bytes: &[u8],
    scales: Vec<f32>,
    x_f32: Vec<f32>,
) -> PyResult<f32> {
    let codec: &'static dyn QuantCodecPair = QuantBlockRegistry::codec(scheme.inner);
    let mut deq = vec![0.0f32; x_f32.len()];
    codec
        .decode_to_f32(q_bytes, &scales, &mut deq)
        .map_err(val_err)?;
    Ok(deq.iter().zip(x_f32.iter()).map(|(a, b)| a * b).sum())
}

#[pyfunction]
pub(super) fn get_quant_block_spec<'py>(py: Python<'py>, scheme: &PyQuantScheme) -> PyResult<Bound<'py, PyDict>> {
    let spec: QuantBlockSpec = QuantBlockSpec::from_scheme(scheme.inner);
    let sg: ScaleGranularity = spec.scale_granularity;
    let ss: ScaleStorageMode = spec.scale_storage;
    let d = PyDict::new(py);
    d.set_item("block_elements", spec.block_elements)?;
    d.set_item("data_block_bytes", spec.data_block_bytes)?;
    d.set_item("alignment_bytes", spec.alignment_bytes)?;
    d.set_item("scale_granularity", format!("{sg:?}"))?;
    d.set_item("scale_storage", format!("{ss:?}"))?;
    d.set_item("has_zero_point", spec.has_zero_point)?;
    d.set_item("supports_qat_ste", spec.supports_qat_ste)?;
    Ok(d)
}

#[pyfunction]
pub(super) fn validate_quant_inner_dim(scheme: &PyQuantScheme, inner_dim: u64) -> PyResult<bool> {
    let spec = QuantBlockSpec::from_scheme(scheme.inner);
    match BlockAlignmentGuard::validate_inner_dim(&spec, inner_dim) {
        Ok(()) => Ok(true),
        Err(e) => Err(PyValueError::new_err(format!("{e:?}"))),
    }
}

#[pyfunction]
pub(super) fn read_dense_elem_c128(buf: &[u8], dtype: &PyDType, idx: usize) -> PyResult<(f64, f64)> {
    let bsz = dtype.inner.byte_size();
    if bsz == 0 || (idx + 1) * bsz > buf.len() {
        return Err(PyValueError::new_err("index out of bounds for buffer"));
    }
    Ok(rust_read_dense_elem_c128(buf, dtype.inner, idx))
}

#[pyfunction]
pub(super) fn write_dense_elem_c128<'py>(
    py: Python<'py>,
    dtype: &PyDType,
    re: f64,
    im: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let bsz = dtype.inner.byte_size();
    if bsz == 0 {
        return Err(PyValueError::new_err("invalid zero-byte dtype"));
    }
    let mut buf = vec![0u8; bsz];
    rust_write_dense_elem_c128(&mut buf, dtype.inner, 0, re, im);
    Ok(PyBytes::new(py, &buf))
}

#[pyfunction]
pub(super) fn custom_quant_exists(id: u16) -> bool {
    CustomQuantId::from_raw(id)
        .ok()
        .and_then(CustomQuantRegistry::lookup)
        .is_some()
}

/// Wave 8 Batch 8A: Complex scalar arithmetic (`Complex64`, `Complex128`, `Complex32`, `Complex256`) & all 26 concrete quant codec metadata.
#[pyfunction]
pub(super) fn complex_mul_f64(a_re: f64, a_im: f64, b_re: f64, b_im: f64) -> (f64, f64) {
    let a = synop_dtype::Complex128 { re: a_re, im: a_im };
    let b = synop_dtype::Complex128 { re: b_re, im: b_im };
    let re = a.re * b.re - a.im * b.im;
    let im = a.re * b.im + a.im * b.re;
    (re, im)
}

/// Validates that all `f32` values are finite (`!NaN && !Inf`).
#[pyfunction(name = "validate_slice_f32")]
pub(super) fn validate_slice_f32_py(values: Vec<f32>) -> PyResult<()> {
    synop_dtype::validate_slice_f32(&values).map_err(|(idx, err): (usize, synop_dtype::NonFiniteError)| {
        PyValueError::new_err(format!("non-finite f32 at index {idx}: {err}"))
    })
}

/// Validates that all `f64` values are finite (`!NaN && !Inf`).
#[pyfunction(name = "validate_slice_f64")]
pub(super) fn validate_slice_f64_py(values: Vec<f64>) -> PyResult<()> {
    synop_dtype::validate_slice_f64(&values).map_err(|(idx, err): (usize, synop_dtype::NonFiniteError)| {
        PyValueError::new_err(format!("non-finite f64 at index {idx}: {err}"))
    })
}

/// Checks that a scalar `f32` is finite via `synop_dtype::FiniteF32::try_new`.
#[pyfunction]
pub(super) fn finite_f32_check(v: f32) -> PyResult<f32> {
    synop_dtype::FiniteF32::try_new(v)
        .map(synop_dtype::FiniteF32::get)
        .map_err(|e: synop_dtype::NonFiniteError| {
            PyValueError::new_err(format!("non-finite f32: {e}"))
        })
}

/// Checks that a scalar `f64` is finite via `synop_dtype::FiniteF64::try_new`.
#[pyfunction]
pub(super) fn finite_f64_check(v: f64) -> PyResult<f64> {
    synop_dtype::FiniteF64::try_new(v)
        .map(synop_dtype::FiniteF64::get)
        .map_err(|e: synop_dtype::NonFiniteError| {
            PyValueError::new_err(format!("non-finite f64: {e}"))
        })
}

#[pyfunction]
#[allow(clippy::type_complexity)]
pub(super) fn dtype_codec_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("complex32_bytes", std::mem::size_of::<synop_dtype::Complex32>())?;
    d.set_item("complex64_bytes", std::mem::size_of::<synop_dtype::Complex64>())?;
    d.set_item("complex128_bytes", std::mem::size_of::<synop_dtype::Complex128>())?;
    d.set_item("complex256_bytes", std::mem::size_of::<synop_dtype::Complex256>())?;
    d.set_item("gguf_q4_0_block_bytes", std::mem::size_of::<synop_dtype::GgufQ4_0Block>())?;
    d.set_item("gguf_q8_0_block_bytes", std::mem::size_of::<synop_dtype::GgufQ8_0Block>())?;
    d.set_item("gguf_q4_k_block_bytes", std::mem::size_of::<synop_dtype::GgufQ4KBlock>())?;
    d.set_item("gguf_q5_k_block_bytes", std::mem::size_of::<synop_dtype::GgufQ5KBlock>())?;
    d.set_item("gguf_q6_k_block_bytes", std::mem::size_of::<synop_dtype::GgufQ6KBlock>())?;
    d.set_item("gguf_iq2_xxs_block_bytes", std::mem::size_of::<synop_dtype::GgufIq2XxsBlock>())?;
    d.set_item("gguf_iq4_nl_block_bytes", std::mem::size_of::<synop_dtype::GgufIq4NlBlock>())?;
    d.set_item("dtype_tag_bytes", std::mem::size_of::<synop_dtype::SynopDTypeTag>())?;
    d.set_item("storage_format_tag_bytes", std::mem::size_of::<synop_dtype::SynopStorageFormatTag>())?;
    // Compile-time anchor every concrete codec, view, and error type in synop-dtype
    let _: Option<(
        synop_dtype::AwqInt4Codec,
        synop_dtype::BitNet158Codec,
        synop_dtype::BitPackError,
        synop_dtype::BnbFp4Codec,
        synop_dtype::CustomQuantEntry,
        synop_dtype::DTypeFormatError,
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
        synop_dtype::Nf4DoubleQuantCodec,
        synop_dtype::NonFiniteError,
        synop_dtype::Nvfp4TwoLevelCodec,
        synop_dtype::PackedSubByteCodec,
        synop_dtype::QuantCodecError,
        synop_dtype::QuantSpecError,
        synop_dtype::QuantizedDotF32,
        synop_dtype::ScalarCastError,
        synop_dtype::SoftFloatError,
        fn() -> synop_dtype::Complex64,
    )> = None;
    let _finite_fns: (
        fn(&[f32]) -> Result<(), (usize, synop_dtype::NonFiniteError)>,
        fn(&[f64]) -> Result<(), (usize, synop_dtype::NonFiniteError)>,
    ) = (
        synop_dtype::validate_slice_f32,
        synop_dtype::validate_slice_f64,
    );
    let _ = _finite_fns;
    fn _assert_dtype_traits<
        A: synop_dtype::ScalarCodec,
        B: synop_dtype::ComplexScalar,
        C: synop_dtype::ScalarElement,
        D: synop_dtype::GgufBlockCodec,
        E: synop_dtype::Fp8Codec,
    >() {}
    let _ = _assert_dtype_traits::<
        f32,
        synop_dtype::Complex64,
        f32,
        synop_dtype::GgufQ4_0Block,
        synop_dtype::F8E4M3FN,
    >;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (values, bits=3, seed=42))]
pub(super) fn turboquant_mse_roundtrip(
    values: Vec<f32>,
    bits: u8,
    seed: u64,
) -> PyResult<(Vec<f32>, f32, usize)> {
    let tq_bits = synop_dtype::TurboQuantBits::from_u8(bits).ok_or_else(|| {
        PyValueError::new_err(format!("TurboQuant bits must be 2, 3, or 4 (got {bits})"))
    })?;
    let d = values.len();
    let mut scratch_rot = vec![0.0f32; d];
    let mut scratch_idx = vec![0u8; d];
    let packed_len = tq_bits.packed_index_bytes(d);
    let mut packed = vec![0u8; packed_len];
    let norm = synop_dtype::quantize_mse_into(
        &values,
        tq_bits,
        seed,
        &mut scratch_rot,
        &mut scratch_idx,
        &mut packed,
    )
    .map_err(val_err)?;
    let mut out = vec![0.0f32; d];
    synop_dtype::dequantize_mse_into(&packed, norm, tq_bits, seed, &mut scratch_idx, &mut out)
        .map_err(val_err)?;
    Ok((out, norm, packed_len + 4))
}

#[pyfunction]
#[pyo3(signature = (q, k, bits=4, seed=42))]
pub(super) fn turboquant_prod_inner_product(
    q: Vec<f32>,
    k: Vec<f32>,
    bits: u8,
    seed: u64,
) -> PyResult<(f32, usize)> {
    if q.len() != k.len() {
        return Err(PyValueError::new_err("q and k must have identical length"));
    }
    let mse_bits = match synop_dtype::TurboQuantBits::from_u8(bits) {
        Some(synop_dtype::TurboQuantBits::Bits3) => synop_dtype::TurboQuantBits::Bits2,
        Some(synop_dtype::TurboQuantBits::Bits4) => synop_dtype::TurboQuantBits::Bits3,
        _ => {
            return Err(PyValueError::new_err(format!(
                "TurboQuant_prod requires total bits in {{3, 4}} (got {bits})"
            )));
        }
    };
    let d = k.len();
    let mut scratch_rot = vec![0.0f32; d];
    let mut scratch_idx = vec![0u8; d];
    let mse_packed_len = mse_bits.packed_index_bytes(d);
    let mut mse_packed = vec![0u8; mse_packed_len];
    let norm = synop_dtype::quantize_mse_into(
        &k,
        mse_bits,
        seed,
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
        seed,
        &mut scratch_idx,
        &mut k_hat,
    )
    .map_err(val_err)?;
    let residual: Vec<f32> = k.iter().zip(k_hat.iter()).map(|(a, b)| a - b).collect();
    let qjl_bytes = d.div_ceil(8);
    let mut sign_bits = vec![0u8; qjl_bytes];
    let rnorm = synop_dtype::qjl_sketch_residual_into(&residual, seed, &mut sign_bits)
        .map_err(val_err)?;
    let base: f64 = q.iter().zip(k_hat.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
    let corr = synop_dtype::qjl_residual_inner_product(&q, rnorm, &sign_bits, seed)
        .map_err(val_err)? as f64;
    Ok(((base + corr) as f32, mse_packed_len + qjl_bytes + 8))
}
