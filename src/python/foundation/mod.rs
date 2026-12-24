//! PyO3 bindings for SynOP Foundation Layer (`synop-dtype` + `synop-opschema`).
//!
//! Exposes:
//! - `synop._core.dtype`: all 33 `ScalarDType` singletons, 10-attribute `FloatSpec` + pure-int
//!   `GenericSoftFloatEngine`, all 26 `QuantScheme`s, 8B `StorageFormat`, and L0 `PhiloxRng` / `RngDomain`.
//! - `synop._core.opschema`: live `.rodata` `CoreOpTableView` (`OpDescriptor`, `list_ops`, `get_op`).

mod types;
mod dtype_ops;
mod opschema;

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use synop_dtype::{QuantScheme, RngDomain, RoundingMode, ScalarDType};
use synop_opschema::{CoreOpTableView, SCHEMA_ABI_VERSION, TOTAL_DEFINED_CORE_OPS};

pub use types::{PyDType, PyFloatSpec, PyPhiloxRng, PyQuantScheme, PyStorageFormat};
pub use opschema::{PyCompileContext, PyOpDescriptor};
use dtype_ops::{
    cast_dense_bytes,
    classify_cast,
    complex_mul_f64,
    compute_fp8_scale,
    compute_nvfp4_two_level_scales,
    custom_quant_exists,
    decode_fp4_e2m1_x2,
    dequantize_block_f32,
    dtype_category,
    dtype_codec_catalog,
    encode_fp4_e2m1_x2,
    finite_f32_check,
    finite_f64_check,
    float_spec_limits,
    get_quant_block_spec,
    iter_active_bits,
    pack_bitpacked1,
    philox4x32_block,
    quantize_block_f32,
    quantized_dot_f32,
    read_dense_elem_c128,
    reduce_amax_history,
    surrogate_grad,
    turboquant_mse_roundtrip,
    turboquant_prod_inner_product,
    unpack_bitpacked1,
    validate_quant_inner_dim,
    validate_quant_slice,
    validate_slice_f32_py,
    validate_slice_f64_py,
    write_dense_elem_c128,
};
use opschema::{
    get_op,
    get_op_by_name,
    get_op_details,
    get_op_numeric_policy,
    infer_core_op_meta,
    list_ops,
    opschema_slot_catalog,
};

pub(super) fn val_err<E: std::fmt::Debug>(e: E) -> PyErr {
    PyValueError::new_err(format!("{e:?}"))
}

pub(super) fn hash_val<T: Hash>(v: &T) -> isize {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish() as isize
}

pub(super) fn quant_scheme_name(s: QuantScheme) -> &'static str {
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

pub(super) fn parse_rounding_mode(mode: &str) -> PyResult<RoundingMode> {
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
            ScalarDType::BC32 => "bc32",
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
