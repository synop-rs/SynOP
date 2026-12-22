use core::ffi::{
    CStr, c_char,
};
use core::ptr::NonNull;

use synop_dtype::{
    FloatSpec, PhiloxRng, QuantScheme, RoundingMode, ScalarDType,
};

use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, require_slice_mut,
};

// ============================================================================
// Internal FFI Helpers
// ============================================================================

#[inline]
pub(super) fn val_err<E: core::fmt::Debug>(e: E) -> (SynopStatus, String) {
    (SYNOP_ERR_INVALID_ARG, format!("synop foundation error: {e:?}"))
}

#[inline]
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null cstr pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    let Some(nn) = NonNull::new(ptr as *mut c_char) else {
        return Ok(None);
    };
    // SAFETY: `nn` is non-null; caller guarantees a valid NUL-terminated C string for this call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map(Some)
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn copy_str_to_fixed<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let mut copy_len = s.len().min(N - 1);
    while copy_len > 0 && !s.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    buf[..copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
    buf[copy_len] = 0;
    buf
}

#[inline]
pub(super) fn write_cstr_buf(
    s: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = s.as_bytes();
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = bytes.len();
        }
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < bytes.len() + 1 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {}, got {buf_cap}", bytes.len() + 1),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

pub(crate) fn parse_dtype(name: &str) -> FfiResult<ScalarDType> {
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
        _ => Err((SYNOP_ERR_INVALID_ARG, format!("unknown ScalarDType '{name}'"))),
    }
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

pub(crate) fn parse_quant_scheme(name: &str) -> FfiResult<QuantScheme> {
    let lower = name.to_ascii_lowercase();
    for &s in QuantScheme::ALL {
        if quant_scheme_name(s) == lower {
            return Ok(s);
        }
    }
    Err((SYNOP_ERR_INVALID_ARG, format!("unknown QuantScheme '{name}'")))
}

pub(super) fn parse_float_spec(name: &str) -> FfiResult<FloatSpec> {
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
        _ => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown FloatSpec preset '{name}'"),
        )),
    }
}

pub(super) fn parse_rounding(mode: Option<&str>) -> FfiResult<RoundingMode> {
    match mode.unwrap_or("rne").to_ascii_lowercase().as_str() {
        "rne" | "nearest_even" => Ok(RoundingMode::NearestEven),
        "rto" | "round_to_odd" => Ok(RoundingMode::RoundToOdd),
        "ties_away" => Ok(RoundingMode::TiesAway),
        "rtz" | "toward_zero" => Ok(RoundingMode::TowardZero),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown RoundingMode '{other}'"),
        )),
    }
}

// ============================================================================
// C99 POD Structs — Foundation #1 (`synop-dtype`)
// ============================================================================

/// C99 POD metadata for a `ScalarDType` (`112` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopDTypeInfo {
    pub canonical_name: [u8; 64],
    pub category: [u8; 32],
    pub bit_width: u32,
    pub byte_size: u32,
    pub is_floating: u8,
    pub is_integer: u8,
    pub is_complex: u8,
    pub is_signed: u8,
    pub is_fp8: u8,
    pub _pad: [u8; 3],
}

/// C99 POD metadata for a `FloatSpec` preset (`64` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopFloatSpecInfo {
    pub name: [u8; 32],
    pub exp_bits: u32,
    pub mantissa_bits: u32,
    pub bias: i32,
    pub total_bits: u32,
    pub min_exponent: i32,
    pub max_exponent: i32,
    pub is_sub_byte: u8,
    pub has_inf: u8,
    pub has_nan: u8,
    pub supports_subnormal: u8,
    pub is_signed: u8,
    pub _pad: [u8; 3],
}

/// C99 POD limits for a `FloatSpec` preset (`96` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopFloatSpecLimitsInfo {
    pub default_rounding: [u8; 32],
    pub max_finite_f32: f64,
    pub min_normal_f32: f64,
    pub total_bits: u32,
    pub min_exponent: i32,
    pub max_exponent: i32,
    pub min_normal_bits: u32,
    pub max_finite_bits: u32,
    pub lowest_finite_bits: u32,
    pub min_subnormal_bits: u32,
    pub pos_inf_bits: u32,
    pub neg_inf_bits: u32,
    pub canonical_nan_bits: u32,
    pub has_min_subnormal: u8,
    pub has_pos_inf: u8,
    pub has_neg_inf: u8,
    pub has_canonical_nan: u8,
    pub _pad: [u8; 4],
}

/// C99 POD block specification for a `QuantScheme` (`108` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopQuantBlockSpecInfo {
    pub scheme: [u8; 32],
    pub scale_granularity: [u8; 32],
    pub scale_storage: [u8; 32],
    pub block_elements: u32,
    pub data_block_bytes: u32,
    pub alignment_bytes: u32,
}

/// C99 POD alignment verdict for a quantized tensor slice (`72` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopQuantSliceVerdict {
    pub kind: [u8; 32],
    pub start_block: u64,
    pub num_blocks: u64,
    pub data_byte_offset: u64,
    pub elem_trim_left: u64,
    pub elem_trim_right: u64,
}

/// C99 POD output of NVFP4 two-level scaling (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNvfp4TwoLevelScales {
    pub global_scale: f64,
    pub block_scale_bits: u32,
    pub _pad: u32,
}

/// C99 POD complex128 `(re, im)` pair (`16` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopComplex128Pair {
    pub re: f64,
    pub im: f64,
}

/// C99 POD domain separation constants for `synop_dtype::RngDomain` (`104` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopRngDomains {
    pub weight_init: u64,
    pub dropout: u64,
    pub diffusion_init: u64,
    pub diffusion_step: u64,
    pub diffusion_timestep: u64,
    pub dlm_corrupt: u64,
    pub dlm_sample: u64,
    pub dlm_remask: u64,
    pub token_sample: u64,
    pub spec_verify: u64,
    pub data_shuffle: u64,
    pub sketch_linalg: u64,
    pub telemetry: u64,
}

/// C99 POD codec & ABI tag byte-size catalog for `synop-dtype` (`52` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopDTypeCodecCatalog {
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

/// Opaque 8-byte C handle owning a stateful Rust `PhiloxRng`.
pub struct SynopPhiloxRngHandle {
    pub(super) inner: PhiloxRng,
}

impl SynopPhiloxRngHandle {
    pub(super) fn into_raw(inner: PhiloxRng) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

// ============================================================================
// C99 POD Structs — Foundation #2 (`synop-opschema`)
// ============================================================================

/// C99 POD summary of a pinned core `OpDescriptor` (`592` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopOpDescriptorInfo {
    pub opcode: u32,
    pub arity_in: u32,
    pub arity_out: u32,
    pub arg_count: u32,
    pub return_count: u32,
    pub _pad: u32,
    pub flags: u64,
    pub name: [u8; 64],
    pub qualified_name: [u8; 96],
    pub op_namespace: [u8; 32],
    pub domain: [u8; 48],
    pub adjoint_policy: [u8; 64],
    pub doc: [u8; 256],
}

/// C99 POD 5-axis numerical policy for a core op (`208` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopOpNumericPolicyInfo {
    pub low_prec_allow_mask: u64,
    pub fp32_coord_operand_mask: u32,
    pub _pad: u32,
    pub input_promote_rule: [u8; 48],
    pub coord_and_aux_guard: [u8; 48],
    pub fwd_accum_dtype: [u8; 32],
    pub bwd_accum_dtype: [u8; 32],
    pub min_reduce_dtype: [u8; 32],
}

/// C99 POD detailed metadata for a core op (`1056` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopOpDetailsInfo {
    pub opcode: u32,
    pub arg_count: u32,
    pub return_count: u32,
    pub _pad: u32,
    pub name: [u8; 64],
    pub qualified_name: [u8; 96],
    pub domain: [u8; 48],
    pub adjoint_policy: [u8; 64],
    pub args_summary: [u8; 256],
    pub returns_summary: [u8; 256],
    pub doc: [u8; 256],
}

/// C99 POD output tensor metadata from `infer_core_op_meta` (`136` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopInferredTensorMeta {
    pub dims: [i64; 8],
    pub rank: u32,
    pub _pad: u32,
    pub format: [u8; 64],
}

/// C99 POD result of `CompileContext` evaluation (`132` bytes, `align(1)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopCompileContextCheck {
    pub stance: [u8; 32],
    pub exec_mode: [u8; 32],
    pub sdpa_pref: [u8; 32],
    pub denormal_mode: [u8; 32],
    pub allows_recompile: u8,
    pub is_lazy: u8,
    pub _pad: [u8; 2],
}

/// C99 POD slot & handle size catalog for `synop-opschema` (`36` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopOpSchemaSlotCatalog {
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

const _: () = {
    assert!(core::mem::size_of::<SynopDTypeInfo>() == 112);
    assert!(!core::mem::needs_drop::<SynopDTypeInfo>());
    assert!(core::mem::size_of::<SynopFloatSpecInfo>() == 64);
    assert!(!core::mem::needs_drop::<SynopFloatSpecInfo>());
    assert!(core::mem::size_of::<SynopFloatSpecLimitsInfo>() == 96);
    assert!(!core::mem::needs_drop::<SynopFloatSpecLimitsInfo>());
    assert!(core::mem::size_of::<SynopQuantBlockSpecInfo>() == 108);
    assert!(!core::mem::needs_drop::<SynopQuantBlockSpecInfo>());
    assert!(core::mem::size_of::<SynopQuantSliceVerdict>() == 72);
    assert!(!core::mem::needs_drop::<SynopQuantSliceVerdict>());
    assert!(core::mem::size_of::<SynopNvfp4TwoLevelScales>() == 16);
    assert!(!core::mem::needs_drop::<SynopNvfp4TwoLevelScales>());
    assert!(core::mem::size_of::<SynopComplex128Pair>() == 16);
    assert!(!core::mem::needs_drop::<SynopComplex128Pair>());
    assert!(core::mem::size_of::<SynopRngDomains>() == 104);
    assert!(!core::mem::needs_drop::<SynopRngDomains>());
    assert!(core::mem::size_of::<SynopDTypeCodecCatalog>() == 52);
    assert!(!core::mem::needs_drop::<SynopDTypeCodecCatalog>());
    assert!(core::mem::size_of::<SynopOpDescriptorInfo>() == 592);
    assert!(!core::mem::needs_drop::<SynopOpDescriptorInfo>());
    assert!(core::mem::size_of::<SynopOpNumericPolicyInfo>() == 208);
    assert!(!core::mem::needs_drop::<SynopOpNumericPolicyInfo>());
    assert!(core::mem::size_of::<SynopOpDetailsInfo>() == 1056);
    assert!(!core::mem::needs_drop::<SynopOpDetailsInfo>());
    assert!(core::mem::size_of::<SynopInferredTensorMeta>() == 136);
    assert!(!core::mem::needs_drop::<SynopInferredTensorMeta>());
    assert!(core::mem::size_of::<SynopCompileContextCheck>() == 132);
    assert!(!core::mem::needs_drop::<SynopCompileContextCheck>());
    assert!(core::mem::size_of::<SynopOpSchemaSlotCatalog>() == 36);
    assert!(!core::mem::needs_drop::<SynopOpSchemaSlotCatalog>());
};
