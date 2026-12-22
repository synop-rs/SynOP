//! Submodule `foundation::types` (split verbatim from `foundation.rs`).

use std::hash::Hash;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_dtype::{
    CompactFloatSpec,
    CustomQuantId,
    FloatSpec,
    GenericSoftFloatEngine,
    NanEncoding,
    OverflowPolicy,
    PhiloxRng,
    QuantScheme,
    RngDomain,
    ScalarDType,
    StorageFormat,
    ZeroPolicy,
};

use super::{hash_val, parse_rounding_mode, quant_scheme_name, val_err};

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
    pub(super) inner: PhiloxRng,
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
