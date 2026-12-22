//! PyO3 bindings for SynOP Foundation Layer (`synop-dtype` + `synop-opschema`).
//!
//! Exposes:
//! - `synop._core.dtype`: all 33 `ScalarDType` singletons, 10-attribute `FloatSpec` + pure-int
//!   `GenericSoftFloatEngine`, all 26 `QuantScheme`s, 8B `StorageFormat`, and L0 `PhiloxRng` / `RngDomain`.
//! - `synop._core.opschema`: live `.rodata` `CoreOpTableView` (`OpDescriptor`, `list_ops`, `get_op`).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use synop_dtype::{
    cast_dense_bytes as rust_cast_dense_bytes, decode_fp4_e2m1_x2 as rust_decode_fp4_e2m1_x2,
    encode_fp4_e2m1_x2 as rust_encode_fp4_e2m1_x2,
    read_dense_elem_c128 as rust_read_dense_elem_c128,
    write_dense_elem_c128 as rust_write_dense_elem_c128, AccumulationPolicyTable, ActiveBitIter,
    AmaxComputeAlgo, BitPackedSliceCodec, BitPackedWord, BlockAlignmentGuard, CastKind,
    CompactFloatSpec, CustomQuantId, CustomQuantRegistry, DTypeCategory, DelayedAmaxCalculator,
    FloatSpec, FloatSpecLimits, GenericSoftFloatEngine, NanEncoding, OverflowPolicy, Philox4x32,
    PhiloxRng, QuantBlockRegistry, QuantBlockSpec, QuantCodecPair, QuantScheme, RngDomain,
    RoundingMode, ScalarDType, ScaleGranularity, ScaleStorageMode, SliceAlignmentVerdict,
    SliceFallbackPolicy, StorageFormat, SurrogateEvaluator, SurrogateKind, SurrogateParams,
    ZeroPolicy,
};
use synop_opschema::{
    infer_core_op_meta as rust_infer_core_op_meta, AdjointPolicy, ArgSpec, CompileContext,
    CompileStance, ConcreteSymDimResolver, CoreOpTableView, DenormalMode, ExecutionContext,
    ExecutionMode, FeatureGateMask, FiveAxisNumericPolicy, LayoutContract, MetaInferenceContext,
    OpColdMeta, OpCode, OpDescriptor, OpDomainTag, OpFlags, ReturnSpec, SdpaBackendPref, SymDim,
    TensorMetaSpec, TensorShapeSpec, SCHEMA_ABI_VERSION, TOTAL_DEFINED_CORE_OPS,
};

fn val_err<E: std::fmt::Debug>(e: E) -> PyErr {
    PyValueError::new_err(format!("{e:?}"))
}

fn hash_val<T: Hash>(v: &T) -> isize {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish() as isize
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

fn parse_rounding_mode(mode: &str) -> PyResult<RoundingMode> {
    match mode.to_ascii_lowercase().as_str() {
        "rne" | "nearest_even" => Ok(RoundingMode::NearestEven),
        "rto" | "round_to_odd" => Ok(RoundingMode::RoundToOdd),
        "ties_away" => Ok(RoundingMode::TiesAway),
        "rtz" | "toward_zero" => Ok(RoundingMode::TowardZero),
        other => Err(PyValueError::new_err(format!(
            "unknown rounding mode '{other}' (expected rne/rto/ties_away/rtz)"
        ))),
    }
}

/// 10-attribute pure-integer floating-point specification (`synop_dtype::FloatSpec`).
#[pyclass(name = "FloatSpec", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyFloatSpec {
    pub(crate) inner: FloatSpec,
}

#[pymethods]
impl PyFloatSpec {
    #[new]
    #[pyo3(signature = (exp_bits, mantissa_bits, bias, has_inf=true, has_nan=true, supports_subnormal=true, is_signed=true, saturate_overflow=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        exp_bits: u8,
        mantissa_bits: u8,
        bias: i32,
        has_inf: bool,
        has_nan: bool,
        supports_subnormal: bool,
        is_signed: bool,
        saturate_overflow: bool,
    ) -> PyResult<Self> {
        let spec = FloatSpec {
            exp_bits,
            mantissa_bits,
            bias,
            has_inf,
            has_nan,
            supports_subnormal,
            is_signed,
            overflow: if saturate_overflow {
                OverflowPolicy::Saturate
            } else {
                OverflowPolicy::ToInf
            },
            zero: if is_signed {
                ZeroPolicy::SignedZero
            } else {
                ZeroPolicy::UnsignedZeroOnly
            },
            nan_enc: NanEncoding::AllOnesMantissa,
        };
        spec.validate().map_err(val_err)?;
        Ok(Self { inner: spec })
    }

    #[staticmethod]
    fn fp4_e2m1fn() -> Self {
        Self {
            inner: FloatSpec::FP4_E2M1FN,
        }
    }
    #[staticmethod]
    fn fp6_e2m3fn() -> Self {
        Self {
            inner: FloatSpec::FP6_E2M3FN,
        }
    }
    #[staticmethod]
    fn fp6_e3m2fn() -> Self {
        Self {
            inner: FloatSpec::FP6_E3M2FN,
        }
    }
    #[staticmethod]
    fn f8_e4m3fn() -> Self {
        Self {
            inner: FloatSpec::F8_E4M3FN,
        }
    }
    #[staticmethod]
    fn f8_e5m2() -> Self {
        Self {
            inner: FloatSpec::F8_E5M2,
        }
    }
    #[staticmethod]
    fn bf16() -> Self {
        Self {
            inner: FloatSpec::BF16,
        }
    }
    #[staticmethod]
    fn f16() -> Self {
        Self {
            inner: FloatSpec::F16,
        }
    }
    #[staticmethod]
    fn tf32() -> Self {
        Self {
            inner: FloatSpec::TF32,
        }
    }
    #[staticmethod]
    fn f32() -> Self {
        Self {
            inner: FloatSpec::F32,
        }
    }
    #[staticmethod]
    fn f64() -> Self {
        Self {
            inner: FloatSpec::F64,
        }
    }

    #[getter]
    fn exp_bits(&self) -> u8 {
        self.inner.exp_bits
    }
    #[getter]
    fn mantissa_bits(&self) -> u8 {
        self.inner.mantissa_bits
    }
    #[getter]
    fn bias(&self) -> i32 {
        self.inner.bias
    }
    #[getter]
    fn total_bits(&self) -> u8 {
        self.inner.total_bits()
    }
    #[getter]
    fn is_sub_byte(&self) -> bool {
        self.inner.is_sub_byte()
    }
    #[getter]
    fn has_inf(&self) -> bool {
        self.inner.has_inf
    }
    #[getter]
    fn has_nan(&self) -> bool {
        self.inner.has_nan
    }
    #[getter]
    fn supports_subnormal(&self) -> bool {
        self.inner.supports_subnormal
    }
    #[getter]
    fn is_signed(&self) -> bool {
        self.inner.is_signed
    }

    #[pyo3(signature = (value, rounding="rne"))]
    fn encode_f32(&self, value: f32, rounding: &str) -> PyResult<u32> {
        let mode = parse_rounding_mode(rounding)?;
        GenericSoftFloatEngine::encode_from_f32(self.inner, value, mode, 0).map_err(val_err)
    }

    fn decode_f32(&self, raw_bits: u32) -> PyResult<f32> {
        GenericSoftFloatEngine::decode_to_f32(self.inner, raw_bits).map_err(val_err)
    }

    #[pyo3(signature = (values, rounding="rne"))]
    fn encode_slice(&self, values: Vec<f32>, rounding: &str) -> PyResult<Vec<u32>> {
        let mode = parse_rounding_mode(rounding)?;
        let mut out = vec![0u32; values.len()];
        GenericSoftFloatEngine::encode_slice_f32(self.inner, &values, &mut out, mode)
            .map_err(val_err)?;
        Ok(out)
    }

    fn decode_slice(&self, raw_bits: Vec<u32>) -> PyResult<Vec<f32>> {
        let mut out = vec![0.0f32; raw_bits.len()];
        GenericSoftFloatEngine::decode_slice_to_f32(self.inner, &raw_bits, &mut out)
            .map_err(val_err)?;
        Ok(out)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
    fn __hash__(&self) -> isize {
        hash_val(&self.inner)
    }
    fn __repr__(&self) -> String {
        format!(
            "FloatSpec(total_bits={}, exp_bits={}, mantissa_bits={}, bias={})",
            self.inner.total_bits(),
            self.inner.exp_bits,
            self.inner.mantissa_bits,
            self.inner.bias
        )
    }
}

/// Immutable scalar data type (`synop_dtype::ScalarDType`, 33 concrete variants).
#[pyclass(name = "DType", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyDType {
    pub(crate) inner: ScalarDType,
}

#[pymethods]
impl PyDType {
    #[staticmethod]
    fn from_name(name: &str) -> PyResult<Self> {
        let norm = name.to_ascii_lowercase();
        for &dt in ScalarDType::ALL {
            if dt.canonical_name().eq_ignore_ascii_case(&norm)
                || format!("{dt:?}").eq_ignore_ascii_case(&norm)
            {
                return Ok(Self { inner: dt });
            }
        }
        Err(PyValueError::new_err(format!("unknown ScalarDType '{name}'")))
    }

    #[staticmethod]
    fn all() -> Vec<Self> {
        ScalarDType::ALL
            .iter()
            .copied()
            .map(|inner| Self { inner })
            .collect()
    }

    #[getter]
    fn name(&self) -> &'static str {
        self.inner.canonical_name()
    }
    #[getter]
    fn byte_size(&self) -> usize {
        self.inner.byte_size()
    }
    #[getter]
    fn align_bytes(&self) -> usize {
        self.inner.align_bytes()
    }
    #[getter]
    fn abi_tag(&self) -> u8 {
        self.inner as u8
    }
    #[getter]
    fn is_floating(&self) -> bool {
        self.inner.is_floating()
    }
    #[getter]
    fn is_float8(&self) -> bool {
        self.inner.is_float8()
    }
    #[getter]
    fn is_integer(&self) -> bool {
        self.inner.is_integer()
    }
    #[getter]
    fn is_signed(&self) -> bool {
        self.inner.is_signed()
    }
    #[getter]
    fn is_complex(&self) -> bool {
        self.inner.is_complex()
    }
    #[getter]
    fn is_quantized_affine(&self) -> bool {
        self.inner.is_quantized_affine()
    }
    #[getter]
    fn is_scale_only(&self) -> bool {
        self.inner.is_scale_only()
    }

    fn real_component_dtype(&self) -> Self {
        Self {
            inner: self.inner.real_component_dtype(),
        }
    }

    fn float_spec(&self) -> Option<PyFloatSpec> {
        self.inner.float_spec().map(|inner| PyFloatSpec { inner })
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
    fn __hash__(&self) -> isize {
        hash_val(&self.inner)
    }
    fn __str__(&self) -> &'static str {
        self.inner.canonical_name()
    }
    fn __repr__(&self) -> String {
        format!("synop.dtype.{}", self.inner.canonical_name())
    }
}

/// Block quantization scheme (`synop_dtype::QuantScheme`, 26 schemes: GGUF / MXFP / NVFP4 / NF4 / AWQ / GPTQ / BitNet1.58 / HQQ).
#[pyclass(name = "QuantScheme", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyQuantScheme {
    pub(crate) inner: QuantScheme,
}

#[pymethods]
impl PyQuantScheme {
    #[staticmethod]
    fn from_name(name: &str) -> PyResult<Self> {
        let norm = name.to_ascii_lowercase();
        for &s in QuantScheme::ALL {
            if quant_scheme_name(s) == norm || format!("{s:?}").eq_ignore_ascii_case(&norm) {
                return Ok(Self { inner: s });
            }
        }
        Err(PyValueError::new_err(format!("unknown QuantScheme '{name}'")))
    }

    #[staticmethod]
    fn from_abi_u16(raw: u16) -> PyResult<Self> {
        let inner = QuantScheme::from_abi_u16(raw).map_err(val_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn all() -> Vec<Self> {
        QuantScheme::ALL
            .iter()
            .copied()
            .map(|inner| Self { inner })
            .collect()
    }

    #[getter]
    fn name(&self) -> &'static str {
        quant_scheme_name(self.inner)
    }
    #[getter]
    fn abi_u16(&self) -> u16 {
        self.inner.abi_u16()
    }
    #[getter]
    fn block_elements(&self) -> u32 {
        self.inner.block_spec().block_elements
    }
    #[getter]
    fn data_block_bytes(&self) -> u32 {
        self.inner.block_spec().data_block_bytes
    }
    #[getter]
    fn alignment_bytes(&self) -> u16 {
        self.inner.block_spec().alignment_bytes
    }
    #[getter]
    fn has_zero_point(&self) -> bool {
        self.inner.block_spec().has_zero_point
    }
    #[getter]
    fn supports_qat_ste(&self) -> bool {
        self.inner.block_spec().supports_qat_ste
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
    fn __hash__(&self) -> isize {
        hash_val(&self.inner)
    }
    fn __repr__(&self) -> String {
        format!("QuantScheme('{}')", self.name())
    }
}

/// 8-byte canonical tensor storage format (`synop_dtype::StorageFormat`).
#[pyclass(name = "StorageFormat", frozen)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyStorageFormat {
    pub(crate) inner: StorageFormat,
}

#[pymethods]
impl PyStorageFormat {
    #[staticmethod]
    fn dense(dtype: &PyDType) -> Self {
        Self {
            inner: StorageFormat::Dense(dtype.inner),
        }
    }

    #[staticmethod]
    fn block_quantized(scheme: &PyQuantScheme) -> Self {
        Self {
            inner: StorageFormat::BlockQuantized(scheme.inner),
        }
    }

    #[staticmethod]
    fn bit_packed1() -> Self {
        Self {
            inner: StorageFormat::BitPacked1,
        }
    }

    #[staticmethod]
    fn fp4_e2m1_x2() -> Self {
        Self {
            inner: StorageFormat::fp4_e2m1_x2(),
        }
    }

    #[staticmethod]
    fn mxfp4() -> Self {
        Self {
            inner: StorageFormat::mxfp4(),
        }
    }

    #[staticmethod]
    fn nvfp4() -> Self {
        Self {
            inner: StorageFormat::nvfp4(),
        }
    }

    #[staticmethod]
    fn nf4() -> Self {
        Self {
            inner: StorageFormat::nf4(),
        }
    }

    #[staticmethod]
    fn custom_float(spec: &PyFloatSpec) -> PyResult<Self> {
        let compact = CompactFloatSpec::from_spec(spec.inner).map_err(val_err)?;
        Ok(Self {
            inner: StorageFormat::CustomFloat(compact),
        })
    }

    #[staticmethod]
    fn custom_quant(vendor_scheme_id: u16) -> PyResult<Self> {
        let id = CustomQuantId::oot(vendor_scheme_id).map_err(val_err)?;
        Ok(Self {
            inner: StorageFormat::CustomQuant(id),
        })
    }

    fn checked_byte_size(&self, numel: u64) -> PyResult<u64> {
        self.inner.checked_byte_size(numel).map_err(val_err)
    }

    #[getter]
    fn is_byte_addressable(&self) -> bool {
        self.inner.is_byte_addressable()
    }

    #[getter]
    fn is_sub_byte_or_packed(&self) -> bool {
        self.inner.is_sub_byte_or_packed()
    }

    #[getter]
    fn logical_elem_bits(&self) -> Option<u8> {
        self.inner.logical_elem_bits()
    }

    #[getter]
    fn abi_tag(&self) -> u32 {
        self.inner.abi_tag().0
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
    fn __hash__(&self) -> isize {
        hash_val(&self.inner)
    }
    fn __repr__(&self) -> String {
        format!("StorageFormat({:?})", self.inner)
    }
}

/// L0 Counter-Based PRNG (`synop_dtype::PhiloxRng`) with 53-bit f64, open (0,1),
/// Lemire unbiased bounded ints, and cryptographic `RngDomain` separation.
#[pyclass(name = "PhiloxRng")]
#[derive(Debug, Clone)]
pub struct PyPhiloxRng {
    inner: PhiloxRng,
}

#[pymethods]
impl PyPhiloxRng {
    #[new]
    #[pyo3(signature = (seed, domain=RngDomain::WEIGHT_INIT))]
    fn new(seed: u64, domain: u64) -> Self {
        Self {
            inner: PhiloxRng::from_seed(seed, domain),
        }
    }

    fn fork(&self, sub_tag: u64) -> Self {
        Self {
            inner: self.inner.fork(sub_tag),
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }
    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }
    fn next_unit_f32(&mut self) -> f32 {
        self.inner.next_unit_f32()
    }
    fn next_open01_f32(&mut self) -> f32 {
        self.inner.next_open01_f32()
    }
    fn next_unit_f64(&mut self) -> f64 {
        self.inner.next_unit_f64()
    }
    fn next_open01_f64(&mut self) -> f64 {
        self.inner.next_open01_f64()
    }
    fn next_rademacher_f64(&mut self) -> f64 {
        self.inner.next_rademacher_f64()
    }
    fn next_bounded_u32(&mut self, bound: u32) -> u32 {
        self.inner.next_bounded_u32(bound)
    }
    fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        self.inner.next_bounded_u64(bound)
    }

    fn shuffle_indices(&mut self, n: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..n).collect();
        self.inner.shuffle(&mut idx);
        idx
    }
}

/// Live `.rodata` operator schema descriptor (`synop_opschema::OpDescriptor`).
#[pyclass(name = "OpDescriptor", frozen)]
#[derive(Debug, Clone, Copy)]
pub struct PyOpDescriptor {
    inner: &'static OpDescriptor,
}

#[pymethods]
impl PyOpDescriptor {
    #[getter]
    fn opcode(&self) -> u32 {
        self.inner.opcode.raw()
    }
    #[getter]
    fn domain(&self) -> u16 {
        self.inner.domain.0
    }
    #[getter]
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    #[getter]
    fn qualified_name(&self) -> &'static str {
        self.inner.qualified_name()
    }
    #[getter]
    fn namespace(&self) -> &'static str {
        self.inner.cold.namespace
    }
    #[getter]
    fn doc(&self) -> &'static str {
        self.inner.cold.doc
    }
    #[getter]
    fn arity_in(&self) -> u8 {
        self.inner.arity_in
    }
    #[getter]
    fn arity_out(&self) -> u8 {
        self.inner.arity_out
    }
    #[getter]
    fn flags(&self) -> u64 {
        self.inner.flags.raw()
    }
    #[getter]
    fn requires_fp32_coords(&self) -> bool {
        self.inner.has_flag(OpFlags::FP32_COORD_REQUIRED)
    }

    fn has_flag(&self, flag_bits: u64) -> bool {
        (self.inner.flags.raw() & flag_bits) == flag_bits
    }

    fn __repr__(&self) -> String {
        format!(
            "OpDescriptor(opcode=0x{:04X}, name='{}', arity={}->{})",
            self.inner.opcode.raw(),
            self.inner.qualified_name(),
            self.inner.arity_in,
            self.inner.arity_out
        )
    }
}

#[pyfunction]
fn list_ops() -> Vec<PyOpDescriptor> {
    let table = CoreOpTableView::pin_core_op_table();
    table.ops.iter().map(|op| PyOpDescriptor { inner: op }).collect()
}

#[pyfunction]
fn get_op(opcode: u32) -> PyResult<PyOpDescriptor> {
    let table = CoreOpTableView::pin_core_op_table();
    let op = table.get_by_opcode(OpCode(opcode)).map_err(val_err)?;
    Ok(PyOpDescriptor { inner: op })
}

#[pyfunction]
fn get_op_by_name(name: &str) -> PyResult<PyOpDescriptor> {
    let table = CoreOpTableView::pin_core_op_table();
    for op in table.ops {
        if op.name() == name || op.qualified_name() == name {
            return Ok(PyOpDescriptor { inner: op });
        }
    }
    Err(PyValueError::new_err(format!("unknown core op '{name}'")))
}

#[pyfunction]
#[pyo3(signature = (values, threshold=0.5))]
fn pack_bitpacked1(values: Vec<f32>, threshold: f32) -> PyResult<(Vec<u64>, u64)> {
    let req = BitPackedSliceCodec::required_words(values.len() as u64).map_err(val_err)? as usize;
    let mut words = vec![BitPackedWord::ZERO; req];
    let active =
        BitPackedSliceCodec::pack_f32_heaviside(&values, threshold, &mut words).map_err(val_err)?;
    Ok((words.into_iter().map(|w| w.raw()).collect(), active))
}

#[pyfunction]
fn unpack_bitpacked1(words: Vec<u64>, num_bits: usize) -> PyResult<Vec<f32>> {
    let bp: Vec<BitPackedWord> = words.into_iter().map(BitPackedWord::from_u64).collect();
    let mut out = vec![0.0f32; num_bits];
    BitPackedSliceCodec::unpack_to_f32(&bp, num_bits, &mut out).map_err(val_err)?;
    Ok(out)
}

#[pyfunction]
fn quantize_block_f32<'py>(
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
fn dequantize_block_f32(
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
fn surrogate_grad(kind: &str, x: f32, alpha: Option<f32>, threshold: f32) -> PyResult<f32> {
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
fn compute_fp8_scale(amax: f32, target_dtype: &PyDType, margin_exp2: i32) -> PyResult<f32> {
    DelayedAmaxCalculator::compute_fp8_scale(amax, target_dtype.inner, margin_exp2).map_err(val_err)
}

#[pyfunction]
fn compute_nvfp4_two_level_scales(tensor_amax: f32, block_amax: f32) -> PyResult<(f32, u8)> {
    let (sg, sb) =
        DelayedAmaxCalculator::compute_nvfp4_two_level_scales(tensor_amax, block_amax)
            .map_err(val_err)?;
    Ok((sg, sb.to_bits()))
}

#[pyfunction]
#[pyo3(signature = (history, algo="max", ema_decay=0.9))]
fn reduce_amax_history(history: Vec<f32>, algo: &str, ema_decay: f32) -> PyResult<f32> {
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
fn cast_dense_bytes<'py>(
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
fn encode_fp4_e2m1_x2<'py>(py: Python<'py>, src: Vec<f32>) -> PyResult<Bound<'py, PyBytes>> {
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
fn decode_fp4_e2m1_x2(src: &[u8]) -> PyResult<Vec<f32>> {
    let mut dst = vec![0.0f32; src.len() * 2];
    rust_decode_fp4_e2m1_x2(src, &mut dst)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
    Ok(dst)
}

#[pyfunction]
fn iter_active_bits(word: u64) -> Vec<u8> {
    let it: ActiveBitIter = BitPackedWord::from_u64(word).active_bits();
    it.collect()
}

#[pyfunction]
#[pyo3(signature = (seed=42, domain=0, block_idx=0))]
fn philox4x32_block(seed: u64, domain: u64, block_idx: u64) -> [u32; 4] {
    let pk = synop_dtype::PhiloxKey::from_seed_domain(seed, domain);
    Philox4x32::sample_4(pk, block_idx)
}

#[pyfunction]
fn float_spec_limits<'py>(py: Python<'py>, spec: &PyFloatSpec) -> PyResult<Bound<'py, PyDict>> {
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
fn dtype_category(dtype: &PyDType) -> String {
    let cat: DTypeCategory = dtype.inner.category();
    format!("{cat:?}")
}

#[pyfunction]
fn classify_cast(src: &PyDType, dst: &PyDType) -> String {
    let kind: CastKind = AccumulationPolicyTable::classify_cast(src.inner, dst.inner);
    format!("{kind:?}")
}

#[pyfunction]
#[pyo3(signature = (scheme, inner_offset, inner_len, allow_lazy_dequant=true))]
fn validate_quant_slice<'py>(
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
fn quantized_dot_f32(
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
fn get_op_details<'py>(py: Python<'py>, op_code: u32) -> PyResult<Bound<'py, PyDict>> {
    let table = CoreOpTableView::pin_core_op_table();
    let desc = table
        .ops
        .iter()
        .find(|op| op.opcode.raw() == op_code)
        .ok_or_else(|| PyValueError::new_err(format!("unknown OpCode {op_code}")))?;
    let adj: AdjointPolicy = desc.adjoint;
    let dom: OpDomainTag = desc.domain;
    let cold: &OpColdMeta = desc.cold;
    let args: Vec<String> = cold
        .args
        .iter()
        .map(|a: &ArgSpec| a.name().to_string())
        .collect();
    let rets: Vec<String> = cold
        .returns
        .iter()
        .map(|r: &ReturnSpec| format!("{r:?}"))
        .collect();
    let d = PyDict::new(py);
    d.set_item("name", desc.name())?;
    d.set_item("qualified_name", desc.qualified_name())?;
    d.set_item("domain", format!("{dom:?}"))?;
    d.set_item("adjoint_policy", format!("{adj:?}"))?;
    d.set_item("args", args)?;
    d.set_item("returns", rets)?;
    d.set_item("doc", cold.doc)?;
    Ok(d)
}

#[pyclass(name = "CompileContext", frozen)]
#[derive(Clone, Copy)]
pub struct PyCompileContext {
    stance: CompileStance,
    mode: ExecutionMode,
    sdpa_pref: SdpaBackendPref,
    denormal: DenormalMode,
    recompile_limits: (u16, u16),
}

#[pymethods]
impl PyCompileContext {
    #[new]
    #[pyo3(signature = (stance="default", exec_mode="eager", sdpa_pref="auto", flush_denormals=false))]
    fn new(
        stance: &str,
        exec_mode: &str,
        sdpa_pref: &str,
        flush_denormals: bool,
    ) -> PyResult<Self> {
        let st = match stance.to_ascii_lowercase().as_str() {
            "default" | "release" => CompileStance::Default,
            "static_only" | "aot" => CompileStance::StaticOnly,
            "no_recompile" | "jit" | "compile" => CompileStance::NoRecompile,
            "force_eager" | "eager" => CompileStance::ForceEager,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown CompileStance '{other}' (expected default/static_only/no_recompile/force_eager)"
                )))
            }
        };
        let em = match exec_mode.to_ascii_lowercase().as_str() {
            "lazy" => ExecutionMode::Lazy,
            "eager" => ExecutionMode::Eager,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown ExecutionMode '{other}' (expected lazy/eager)"
                )))
            }
        };
        let sp = match sdpa_pref.to_ascii_lowercase().as_str() {
            "auto" | "flash_auto" => SdpaBackendPref::FlashAuto,
            "flash" | "flash_only" => SdpaBackendPref::FlashOnly,
            "mem_efficient" => SdpaBackendPref::MemEfficient,
            "math" | "math_exact" => SdpaBackendPref::MathExact,
            "flex" | "flex_block_sparse" => SdpaBackendPref::FlexBlockSparse,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown SdpaBackendPref '{other}' (expected auto/flash/mem_efficient/math/flex)"
                )))
            }
        };
        let dm = if flush_denormals {
            DenormalMode::FlushToZero
        } else {
            DenormalMode::Preserve
        };
        let _ = FeatureGateMask::EMPTY;
        Ok(Self {
            stance: st,
            mode: em,
            sdpa_pref: sp,
            denormal: dm,
            recompile_limits: (8, 64),
        })
    }

    fn allows_recompile(&self, frame_count: u16, accum_count: u16) -> bool {
        let mut exec = synop_opschema::ExecutionContext::DEFAULT;
        exec.sdpa_pref = self.sdpa_pref;
        exec.denormal = self.denormal;
        let caps = synop_opschema::DeviceCapabilitiesSummary {
            owner: synop_opschema::DeviceHandle::new(
                synop_opschema::DeviceKind::CPU,
                synop_opschema::DeviceId(0),
            ),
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
        let ctx = CompileContext {
            exec,
            active_probe_sig: 0,
            caps: &caps,
            eval_gen: 0,
            recompile_limits: self.recompile_limits,
            mode: self.mode,
            stance: self.stance,
        };
        ctx.allows_recompile(frame_count, accum_count)
    }

    #[getter]
    fn stance(&self) -> String { format!("{:?}", self.stance) }
    #[getter]
    fn exec_mode(&self) -> String { format!("{:?}", self.mode) }
    #[getter]
    fn sdpa_pref(&self) -> String { format!("{:?}", self.sdpa_pref) }
    #[getter]
    fn denormal_mode(&self) -> String { format!("{:?}", self.denormal) }
}

#[pyfunction]
fn get_quant_block_spec<'py>(py: Python<'py>, scheme: &PyQuantScheme) -> PyResult<Bound<'py, PyDict>> {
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
fn validate_quant_inner_dim(scheme: &PyQuantScheme, inner_dim: u64) -> PyResult<bool> {
    let spec = QuantBlockSpec::from_scheme(scheme.inner);
    match BlockAlignmentGuard::validate_inner_dim(&spec, inner_dim) {
        Ok(()) => Ok(true),
        Err(e) => Err(PyValueError::new_err(format!("{e:?}"))),
    }
}

#[pyfunction]
fn read_dense_elem_c128(buf: &[u8], dtype: &PyDType, idx: usize) -> PyResult<(f64, f64)> {
    let bsz = dtype.inner.byte_size();
    if bsz == 0 || (idx + 1) * bsz > buf.len() {
        return Err(PyValueError::new_err("index out of bounds for buffer"));
    }
    Ok(rust_read_dense_elem_c128(buf, dtype.inner, idx))
}

#[pyfunction]
fn write_dense_elem_c128<'py>(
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
fn custom_quant_exists(id: u16) -> bool {
    CustomQuantId::from_raw(id)
        .ok()
        .and_then(CustomQuantRegistry::lookup)
        .is_some()
}

#[pyfunction]
fn infer_core_op_meta<'py>(
    py: Python<'py>,
    op_code: u32,
    input_shapes: Vec<Vec<i64>>,
    input_dtypes: Vec<PyRef<'_, PyDType>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if input_shapes.len() != input_dtypes.len() {
        return Err(PyValueError::new_err(
            "input_shapes and input_dtypes length mismatch",
        ));
    }
    let table = CoreOpTableView::pin_core_op_table();
    let desc = table
        .ops
        .iter()
        .find(|op| op.opcode.raw() == op_code)
        .ok_or_else(|| PyValueError::new_err(format!("unknown OpCode {op_code}")))?;
    let mut inputs = Vec::with_capacity(input_shapes.len());
    for (shp, dt) in input_shapes.iter().zip(input_dtypes.iter()) {
        let syms: Vec<SymDim> = shp
            .iter()
            .map(|&d| SymDim::concrete(d))
            .collect::<Result<Vec<_>, _>>()
            .map_err(val_err)?;
        let shape_spec = TensorShapeSpec::from_slice(&syms).map_err(val_err)?;
        inputs.push(TensorMetaSpec::new(
            shape_spec,
            StorageFormat::Dense(dt.inner),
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
        let d = PyDict::new(py);
        let dims: Vec<i64> = (0..o.shape.rank as usize)
            .map(|i| o.shape.dims[i].as_concrete().unwrap_or(-1))
            .collect();
        d.set_item("dims", dims)?;
        d.set_item("format", format!("{:?}", o.format))?;
        res.push(d);
    }
    Ok(res)
}

#[pyfunction]
fn get_op_numeric_policy<'py>(py: Python<'py>, op_code: u32) -> PyResult<Bound<'py, PyDict>> {
    let table = CoreOpTableView::pin_core_op_table();
    let desc = table
        .ops
        .iter()
        .find(|op| op.opcode.raw() == op_code)
        .ok_or_else(|| PyValueError::new_err(format!("unknown OpCode {op_code}")))?;
    let p: &FiveAxisNumericPolicy = desc.numeric_policy;
    let d = PyDict::new(py);
    d.set_item("input_promote_rule", format!("{:?}", p.input_promote_rule))?;
    d.set_item("coord_and_aux_guard", format!("{:?}", p.coord_and_aux_guard))?;
    d.set_item("low_prec_allow_mask", p.low_prec_allow_mask)?;
    d.set_item("fp32_coord_operand_mask", p.fp32_coord_operand_mask)?;
    d.set_item("fwd_accum_dtype", p.fwd_accum_dtype.canonical_name())?;
    d.set_item("bwd_accum_dtype", p.bwd_accum_dtype.canonical_name())?;
    d.set_item("min_reduce_dtype", p.min_reduce_dtype.canonical_name())?;
    Ok(d)
}

/// Wave 8 Batch 8A: Complex scalar arithmetic (`Complex64`, `Complex128`, `Complex32`, `Complex256`) & all 26 concrete quant codec metadata.
#[pyfunction]
fn complex_mul_f64(a_re: f64, a_im: f64, b_re: f64, b_im: f64) -> (f64, f64) {
    let a = synop_dtype::Complex128 { re: a_re, im: a_im };
    let b = synop_dtype::Complex128 { re: b_re, im: b_im };
    let re = a.re * b.re - a.im * b.im;
    let im = a.re * b.im + a.im * b.re;
    (re, im)
}

/// Validates that all `f32` values are finite (`!NaN && !Inf`).
#[pyfunction(name = "validate_slice_f32")]
fn validate_slice_f32_py(values: Vec<f32>) -> PyResult<()> {
    synop_dtype::validate_slice_f32(&values).map_err(|(idx, err): (usize, synop_dtype::NonFiniteError)| {
        PyValueError::new_err(format!("non-finite f32 at index {idx}: {err}"))
    })
}

/// Validates that all `f64` values are finite (`!NaN && !Inf`).
#[pyfunction(name = "validate_slice_f64")]
fn validate_slice_f64_py(values: Vec<f64>) -> PyResult<()> {
    synop_dtype::validate_slice_f64(&values).map_err(|(idx, err): (usize, synop_dtype::NonFiniteError)| {
        PyValueError::new_err(format!("non-finite f64 at index {idx}: {err}"))
    })
}

/// Checks that a scalar `f32` is finite via `synop_dtype::FiniteF32::try_new`.
#[pyfunction]
fn finite_f32_check(v: f32) -> PyResult<f32> {
    synop_dtype::FiniteF32::try_new(v)
        .map(synop_dtype::FiniteF32::get)
        .map_err(|e: synop_dtype::NonFiniteError| {
            PyValueError::new_err(format!("non-finite f32: {e}"))
        })
}

/// Checks that a scalar `f64` is finite via `synop_dtype::FiniteF64::try_new`.
#[pyfunction]
fn finite_f64_check(v: f64) -> PyResult<f64> {
    synop_dtype::FiniteF64::try_new(v)
        .map(synop_dtype::FiniteF64::get)
        .map_err(|e: synop_dtype::NonFiniteError| {
            PyValueError::new_err(format!("non-finite f64: {e}"))
        })
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn dtype_codec_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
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

/// Wave 8 Batch 8A: Inspect static `CORE_OP_TABLE`, `CORE_OP_SLOTS`, handle IDs & schema traits.
#[pyfunction]
fn opschema_slot_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let table_len = synop_opschema::CORE_OP_TABLE.len();
    let slots: &[synop_opschema::CoreOpSlot] = synop_opschema::CORE_OP_SLOTS;
    let active_slots = slots.iter().filter(|s| s.0 != u16::MAX).count();
    let d = PyDict::new(py);
    d.set_item("core_op_table_len", table_len)?;
    d.set_item("core_op_slots_len", slots.len())?;
    d.set_item("active_slot_count", active_slots)?;
    d.set_item("path_id_bytes", std::mem::size_of::<synop_opschema::PathId>())?;
    d.set_item("region_id_bytes", std::mem::size_of::<synop_opschema::RegionId>())?;
    d.set_item("sharding_spec_id_bytes", std::mem::size_of::<synop_opschema::ShardingSpecId>())?;
    d.set_item("sym_dim_id_bytes", std::mem::size_of::<synop_opschema::SymDimId>())?;
    let _: Option<(
        synop_opschema::AttrValueSpec<'static>,
        synop_opschema::OpSchemaError,
        Box<dyn synop_opschema::SymDimResolver>,
    )> = None;
    struct _OpMetaProbe<T: synop_opschema::OpMeta>(std::marker::PhantomData<T>);
    let _ = std::mem::size_of::<Option<_OpMetaProbe<synop_opschema::ops::reduce::ReduceMetaRule>>>();
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (values, bits=3, seed=42))]
fn turboquant_mse_roundtrip(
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
fn turboquant_prod_inner_product(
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

/// Registers `synop._core.dtype` submodule.
pub fn register_dtype_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "dtype")?;
    m.add_class::<PyDType>()?;
    m.add_class::<PyFloatSpec>()?;
    m.add_class::<PyQuantScheme>()?;
    m.add_class::<PyStorageFormat>()?;
    m.add_class::<PyPhiloxRng>()?;
    m.add_function(wrap_pyfunction!(pack_bitpacked1, &m)?)?;
    m.add_function(wrap_pyfunction!(unpack_bitpacked1, &m)?)?;
    m.add_function(wrap_pyfunction!(quantize_block_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(dequantize_block_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(surrogate_grad, &m)?)?;
    m.add_function(wrap_pyfunction!(compute_fp8_scale, &m)?)?;
    m.add_function(wrap_pyfunction!(compute_nvfp4_two_level_scales, &m)?)?;
    m.add_function(wrap_pyfunction!(reduce_amax_history, &m)?)?;
    m.add_function(wrap_pyfunction!(cast_dense_bytes, &m)?)?;
    m.add_function(wrap_pyfunction!(encode_fp4_e2m1_x2, &m)?)?;
    m.add_function(wrap_pyfunction!(decode_fp4_e2m1_x2, &m)?)?;
    m.add_function(wrap_pyfunction!(get_quant_block_spec, &m)?)?;
    m.add_function(wrap_pyfunction!(validate_quant_inner_dim, &m)?)?;
    m.add_function(wrap_pyfunction!(read_dense_elem_c128, &m)?)?;
    m.add_function(wrap_pyfunction!(write_dense_elem_c128, &m)?)?;
    m.add_function(wrap_pyfunction!(custom_quant_exists, &m)?)?;
    m.add_function(wrap_pyfunction!(iter_active_bits, &m)?)?;
    m.add_function(wrap_pyfunction!(philox4x32_block, &m)?)?;
    m.add_function(wrap_pyfunction!(float_spec_limits, &m)?)?;
    m.add_function(wrap_pyfunction!(dtype_category, &m)?)?;
    m.add_function(wrap_pyfunction!(classify_cast, &m)?)?;
    m.add_function(wrap_pyfunction!(validate_quant_slice, &m)?)?;
    m.add_function(wrap_pyfunction!(quantized_dot_f32, &m)?)?;
    m.add_function(wrap_pyfunction!(complex_mul_f64, &m)?)?;
    m.add_function(wrap_pyfunction!(validate_slice_f32_py, &m)?)?;
    m.add_function(wrap_pyfunction!(validate_slice_f64_py, &m)?)?;
    m.add_function(wrap_pyfunction!(finite_f32_check, &m)?)?;
    m.add_function(wrap_pyfunction!(finite_f64_check, &m)?)?;
    m.add_function(wrap_pyfunction!(dtype_codec_catalog, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_mse_roundtrip, &m)?)?;
    m.add_function(wrap_pyfunction!(turboquant_prod_inner_product, &m)?)?;

    // Expose all 33 canonical ScalarDType singletons (PyTorch canonical name + short Rust alias).
    for &dt in ScalarDType::ALL {
        let py_dt = PyDType { inner: dt };
        let canon = match dt {
            ScalarDType::Bool => "bool_",
            other => other.canonical_name(),
        };
        m.add(canon, py_dt)?;
        let short = match dt {
            ScalarDType::Bool => "bool_",
            ScalarDType::U8 => "u8",
            ScalarDType::I8 => "i8",
            ScalarDType::U16 => "u16",
            ScalarDType::I16 => "i16",
            ScalarDType::U32 => "u32",
            ScalarDType::I32 => "i32",
            ScalarDType::U64 => "u64",
            ScalarDType::I64 => "i64",
            ScalarDType::U128 => "u128",
            ScalarDType::I128 => "i128",
            ScalarDType::QInt8 => "qint8",
            ScalarDType::QUInt8 => "quint8",
            ScalarDType::QInt32 => "qint32",
            ScalarDType::F16 => "f16",
            ScalarDType::BF16 => "bf16",
            ScalarDType::TF32 => "tf32",
            ScalarDType::F32 => "f32",
            ScalarDType::F64 => "f64",
            ScalarDType::F128 => "f128",
            ScalarDType::F8E4M3FN => "f8_e4m3fn",
            ScalarDType::F8E5M2 => "f8_e5m2",
            ScalarDType::F8E4M3FNUZ => "f8_e4m3fnuz",
            ScalarDType::F8E5M2FNUZ => "f8_e5m2fnuz",
            ScalarDType::F8E8M0FNU => "f8_e8m0fnu",
            ScalarDType::F8E5M3FNU => "f8_e5m3fnu",
            ScalarDType::F8E3M4 => "f8_e3m4",
            ScalarDType::F8E4M3 => "f8_e4m3",
            ScalarDType::F8E4M3B11FNUZ => "f8_e4m3b11fnuz",
            ScalarDType::C32 => "c32",
            ScalarDType::C64 => "c64",
            ScalarDType::C128 => "c128",
            ScalarDType::C256 => "c256",
        };
        if short != canon {
            m.add(short, py_dt)?;
        }
    }

    // Expose all 13 RngDomain constants.
    let dom = PyModule::new(py, "RngDomain")?;
    dom.add("WEIGHT_INIT", RngDomain::WEIGHT_INIT)?;
    dom.add("DROPOUT", RngDomain::DROPOUT)?;
    dom.add("DIFFUSION_INIT", RngDomain::DIFFUSION_INIT)?;
    dom.add("DIFFUSION_STEP", RngDomain::DIFFUSION_STEP)?;
    dom.add("DIFFUSION_TIMESTEP", RngDomain::DIFFUSION_TIMESTEP)?;
    dom.add("DLM_CORRUPT", RngDomain::DLM_CORRUPT)?;
    dom.add("DLM_SAMPLE", RngDomain::DLM_SAMPLE)?;
    dom.add("DLM_REMASK", RngDomain::DLM_REMASK)?;
    dom.add("TOKEN_SAMPLE", RngDomain::TOKEN_SAMPLE)?;
    dom.add("SPEC_VERIFY", RngDomain::SPEC_VERIFY)?;
    dom.add("DATA_SHUFFLE", RngDomain::DATA_SHUFFLE)?;
    dom.add("SKETCH_LINALG", RngDomain::SKETCH_LINALG)?;
    dom.add("TELEMETRY", RngDomain::TELEMETRY)?;
    m.add_submodule(&dom)?;

    parent.add_submodule(&m)?;
    Ok(())
}

/// Registers `synop._core.opschema` submodule.
pub fn register_opschema_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "opschema")?;
    m.add("SCHEMA_ABI_VERSION", SCHEMA_ABI_VERSION)?;
    m.add("CORE_OP_COUNT", CoreOpTableView::pin_core_op_table().len())?;
    m.add("TOTAL_DEFINED_CORE_OPS", TOTAL_DEFINED_CORE_OPS)?;
    m.add_class::<PyOpDescriptor>()?;
    m.add_class::<PyCompileContext>()?;
    m.add_function(wrap_pyfunction!(list_ops, &m)?)?;
    m.add_function(wrap_pyfunction!(get_op, &m)?)?;
    m.add_function(wrap_pyfunction!(get_op_by_name, &m)?)?;
    m.add_function(wrap_pyfunction!(get_op_numeric_policy, &m)?)?;
    m.add_function(wrap_pyfunction!(infer_core_op_meta, &m)?)?;
    m.add_function(wrap_pyfunction!(get_op_details, &m)?)?;
    m.add_function(wrap_pyfunction!(opschema_slot_catalog, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
