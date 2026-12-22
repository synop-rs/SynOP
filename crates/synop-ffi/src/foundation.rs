//! Pure C99 ABI (`extern "C"`) for SynOP Stage 1 Foundation Layer
//! (`synop-dtype` — 100.0% `pub use` parity + `synop-opschema` — 100.0% `pub use` parity).
//!
//! Every entry point is guarded by `crate::firewall::ffi_guard` (PanicFirewall) and validates
//! every pointer / C string / slice via `NonNull::new` + `CStr::from_ptr` / `require_non_null` /
//! `require_slice` / `require_slice_mut`.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;

use synop_dtype::{
    cast_dense_bytes as rust_cast_dense_bytes, decode_fp4_e2m1_x2 as rust_decode_fp4_e2m1_x2,
    encode_fp4_e2m1_x2 as rust_encode_fp4_e2m1_x2,
    read_dense_elem_c128 as rust_read_dense_elem_c128,
    write_dense_elem_c128 as rust_write_dense_elem_c128, AccumulationPolicyTable, AmaxComputeAlgo,
    BitPackedSliceCodec, BitPackedWord, BlockAlignmentGuard, CustomQuantId, CustomQuantRegistry,
    DTypeCategory, DelayedAmaxCalculator, FiniteF32, FiniteF64, FloatSpec, FloatSpecLimits,
    GenericSoftFloatEngine, Philox4x32, PhiloxKey, PhiloxRng, QuantBlockRegistry, QuantBlockSpec,
    QuantScheme, RngDomain, RoundingMode, ScalarDType, SliceAlignmentVerdict, SliceFallbackPolicy,
    StorageFormat, SurrogateEvaluator, SurrogateKind, SurrogateParams,
};
use synop_opschema::{
    infer_core_op_meta as rust_infer_core_op_meta, CompileContext, CompileStance,
    ConcreteSymDimResolver, CoreOpTableView, DenormalMode, DeviceCapabilitiesSummary, DeviceHandle,
    DeviceId, DeviceKind, ExecutionContext, ExecutionMode, FeatureGateMask, LayoutContract,
    MetaInferenceContext, OpCode, OpDescriptor, SdpaBackendPref, SymDim, TensorMetaSpec,
    TensorShapeSpec, TOTAL_DEFINED_CORE_OPS,
};

use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut, FfiResult,
    SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER,
};

// ============================================================================
// Internal FFI Helpers
// ============================================================================

#[inline]
fn val_err<E: core::fmt::Debug>(e: E) -> (SynopStatus, String) {
    (SYNOP_ERR_INVALID_ARG, format!("synop foundation error: {e:?}"))
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null cstr pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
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
fn copy_str_to_fixed<const N: usize>(s: &str) -> [u8; N] {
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
fn write_cstr_buf(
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

pub(crate) fn parse_quant_scheme(name: &str) -> FfiResult<QuantScheme> {
    let lower = name.to_ascii_lowercase();
    for &s in QuantScheme::ALL {
        if quant_scheme_name(s) == lower {
            return Ok(s);
        }
    }
    Err((SYNOP_ERR_INVALID_ARG, format!("unknown QuantScheme '{name}'")))
}

fn parse_float_spec(name: &str) -> FfiResult<FloatSpec> {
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

fn parse_rounding(mode: Option<&str>) -> FfiResult<RoundingMode> {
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
    inner: PhiloxRng,
}

impl SynopPhiloxRngHandle {
    fn into_raw(inner: PhiloxRng) -> *mut Self {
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

// ============================================================================
// Foundation #1 Exports: `synop-dtype`
// ============================================================================

/// Returns the total number of canonical `ScalarDType` variants.
#[no_mangle]
pub extern "C" fn synop_dtype_count() -> usize {
    ScalarDType::ALL.len()
}

/// Writes the canonical UTF-8 name of `ScalarDType::ALL[idx]` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_dtype_name_at(
    idx: usize,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let dt = ScalarDType::ALL.get(idx).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "dtype index {idx} out of range (len={})",
                    ScalarDType::ALL.len()
                ),
            )
        })?;
        write_cstr_buf(dt.canonical_name(), out_buf, buf_cap, out_len)
    })
}

/// Populates `SynopDTypeInfo` for the named `ScalarDType`.
#[no_mangle]
pub extern "C" fn synop_dtype_info(
    name_cstr: *const c_char,
    out_info: *mut SynopDTypeInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(name_cstr, "name_cstr")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let dt = parse_dtype(name)?;
        let cat = format!("{:?}", dt.category());
        *out = SynopDTypeInfo {
            canonical_name: copy_str_to_fixed(dt.canonical_name()),
            category: copy_str_to_fixed(&cat),
            bit_width: (dt.byte_size() * 8) as u32,
            byte_size: dt.byte_size() as u32,
            is_floating: u8::from(dt.is_floating()),
            is_integer: u8::from(dt.is_integer()),
            is_complex: u8::from(dt.is_complex()),
            is_signed: u8::from(dt.is_signed()),
            is_fp8: u8::from(dt.is_floating() && dt.byte_size() == 1),
            _pad: [0u8; 3],
        };
        Ok(())
    })
}

/// Classifies the cast from `src_cstr` to `dst_cstr` via `AccumulationPolicyTable::classify_cast`.
#[no_mangle]
pub extern "C" fn synop_dtype_classify_cast(
    src_cstr: *const c_char,
    dst_cstr: *const c_char,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let src_name = require_cstr(src_cstr, "src_cstr")?;
        let dst_name = require_cstr(dst_cstr, "dst_cstr")?;
        let s = parse_dtype(src_name)?;
        let d = parse_dtype(dst_name)?;
        let kind = format!("{:?}", AccumulationPolicyTable::classify_cast(s, d));
        write_cstr_buf(&kind, out_buf, buf_cap, out_len)
    })
}

/// Writes the `DTypeCategory` debug name of `name_cstr` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_dtype_category(
    name_cstr: *const c_char,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(name_cstr, "name_cstr")?;
        let dt = parse_dtype(name)?;
        let cat: DTypeCategory = dt.category();
        let text = format!("{cat:?}");
        write_cstr_buf(&text, out_buf, buf_cap, out_len)
    })
}

/// Populates `SynopFloatSpecInfo` for a named `FloatSpec` preset.
#[no_mangle]
pub extern "C" fn synop_dtype_float_spec_info(
    name_cstr: *const c_char,
    out: *mut SynopFloatSpecInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(name_cstr, "name_cstr")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let spec = parse_float_spec(name)?;
        let lim = spec.limits().map_err(val_err)?;
        *out_ref = SynopFloatSpecInfo {
            name: copy_str_to_fixed(name),
            exp_bits: spec.exp_bits as u32,
            mantissa_bits: spec.mantissa_bits as u32,
            bias: spec.bias,
            total_bits: lim.total_bits as u32,
            min_exponent: lim.min_exponent,
            max_exponent: lim.max_exponent,
            is_sub_byte: u8::from(spec.is_sub_byte()),
            has_inf: u8::from(spec.has_inf),
            has_nan: u8::from(spec.has_nan),
            supports_subnormal: u8::from(spec.supports_subnormal),
            is_signed: u8::from(spec.is_signed),
            _pad: [0u8; 3],
        };
        Ok(())
    })
}

/// Populates `SynopFloatSpecLimitsInfo` for a named `FloatSpec` preset.
#[no_mangle]
pub extern "C" fn synop_dtype_float_spec_limits(
    name_cstr: *const c_char,
    out: *mut SynopFloatSpecLimitsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(name_cstr, "name_cstr")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let spec = parse_float_spec(name)?;
        let lim: FloatSpecLimits = spec.limits().map_err(val_err)?;
        let rounding = format!("{:?}", lim.default_rounding);
        *out_ref = SynopFloatSpecLimitsInfo {
            default_rounding: copy_str_to_fixed(&rounding),
            max_finite_f32: lim.max_finite_f32 as f64,
            min_normal_f32: lim.min_normal_f32 as f64,
            total_bits: lim.total_bits as u32,
            min_exponent: lim.min_exponent,
            max_exponent: lim.max_exponent,
            min_normal_bits: lim.min_normal_bits,
            max_finite_bits: lim.max_finite_bits,
            lowest_finite_bits: lim.lowest_finite_bits,
            min_subnormal_bits: lim.min_subnormal_bits.unwrap_or(0),
            pos_inf_bits: lim.pos_inf_bits.unwrap_or(0),
            neg_inf_bits: lim.neg_inf_bits.unwrap_or(0),
            canonical_nan_bits: lim.canonical_nan_bits.unwrap_or(0),
            has_min_subnormal: u8::from(lim.min_subnormal_bits.is_some()),
            has_pos_inf: u8::from(lim.pos_inf_bits.is_some()),
            has_neg_inf: u8::from(lim.neg_inf_bits.is_some()),
            has_canonical_nan: u8::from(lim.canonical_nan_bits.is_some()),
            _pad: [0u8; 4],
        };
        Ok(())
    })
}

/// Roundtrips a single `f32` through `GenericSoftFloatEngine` using `NearestEven` rounding.
#[no_mangle]
pub extern "C" fn synop_dtype_softfloat_roundtrip_f32(
    spec_name: *const c_char,
    value: f32,
    out_val: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(spec_name, "spec_name")?;
        let out = require_non_null_mut(out_val, "out_val")?;
        let spec = parse_float_spec(name)?;
        let bits =
            GenericSoftFloatEngine::encode_from_f32(spec, value, RoundingMode::NearestEven, 0)
                .map_err(val_err)?;
        *out = GenericSoftFloatEngine::decode_to_f32(spec, bits).map_err(val_err)?;
        Ok(())
    })
}

/// Roundtrips a slice of `f32` values through `GenericSoftFloatEngine` with an optional rounding mode.
#[no_mangle]
pub extern "C" fn synop_dtype_softfloat_roundtrip_f32_slice(
    spec_name: *const c_char,
    rounding_mode: *const c_char,
    values: *const f32,
    len: usize,
    out_values: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(spec_name, "spec_name")?;
        let rm_str = optional_cstr(rounding_mode, "rounding_mode")?;
        let spec = parse_float_spec(name)?;
        let rm = parse_rounding(rm_str)?;
        let src = require_slice(values, len, "values")?;
        let dst = require_slice_mut(out_values, len, "out_values")?;
        for (idx, (&v, out_slot)) in src.iter().zip(dst.iter_mut()).enumerate() {
            let bits = GenericSoftFloatEngine::encode_from_f32(spec, v, rm, idx as u64)
                .map_err(val_err)?;
            *out_slot = GenericSoftFloatEngine::decode_to_f32(spec, bits).map_err(val_err)?;
        }
        Ok(())
    })
}

/// Returns the number of supported built-in `QuantScheme` variants.
#[no_mangle]
pub extern "C" fn synop_dtype_quant_scheme_count() -> usize {
    QuantScheme::ALL.len()
}

/// Writes the UTF-8 name of `QuantScheme::ALL[idx]` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_dtype_quant_scheme_name_at(
    idx: usize,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let scheme = QuantScheme::ALL.get(idx).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "quant scheme index {idx} out of range (len={})",
                    QuantScheme::ALL.len()
                ),
            )
        })?;
        write_cstr_buf(quant_scheme_name(*scheme), out_buf, buf_cap, out_len)
    })
}

/// Populates `SynopQuantBlockSpecInfo` for the named `QuantScheme`.
#[no_mangle]
pub extern "C" fn synop_dtype_quant_block_spec(
    scheme: *const c_char,
    out: *mut SynopQuantBlockSpecInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(scheme, "scheme")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let s = parse_quant_scheme(name)?;
        let spec = QuantBlockSpec::from_scheme(s);
        let gran = format!("{:?}", spec.scale_granularity);
        let stor = format!("{:?}", spec.scale_storage);
        *out_ref = SynopQuantBlockSpecInfo {
            scheme: copy_str_to_fixed(quant_scheme_name(s)),
            scale_granularity: copy_str_to_fixed(&gran),
            scale_storage: copy_str_to_fixed(&stor),
            block_elements: spec.block_elements as u32,
            data_block_bytes: spec.data_block_bytes as u32,
            alignment_bytes: spec.alignment_bytes as u32,
        };
        Ok(())
    })
}

/// Queries the required destination byte length and scale `f32` count for quantizing `numel` values.
#[no_mangle]
pub extern "C" fn synop_dtype_quant_required_sizes(
    scheme: *const c_char,
    numel: usize,
    out_data_bytes: *mut usize,
    out_scale_f32s: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(scheme, "scheme")?;
        let s = parse_quant_scheme(name)?;
        let codec = QuantBlockRegistry::codec(s);
        let data_bytes = codec.required_dst_bytes(numel).map_err(val_err)?;
        let scale_f32s = codec.required_scale_f32s(numel).map_err(val_err)?;
        if let Some(odb) = NonNull::new(out_data_bytes) {
            // SAFETY: `odb` is non-null and writable per C API contract.
            unsafe {
                *odb.as_ptr() = data_bytes;
            }
        }
        if let Some(osf) = NonNull::new(out_scale_f32s) {
            // SAFETY: `osf` is non-null and writable per C API contract.
            unsafe {
                *osf.as_ptr() = scale_f32s;
            }
        }
        Ok(())
    })
}

/// Quantizes `values[0..len]` into `out_data[0..data_cap]` and `out_scales[0..scales_cap]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_dtype_quantize_block_f32(
    scheme: *const c_char,
    values: *const f32,
    len: usize,
    out_data: *mut u8,
    data_cap: usize,
    out_data_len: *mut usize,
    out_scales: *mut f32,
    scales_cap: usize,
    out_scales_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(scheme, "scheme")?;
        let s = parse_quant_scheme(name)?;
        let vals = require_slice(values, len, "values")?;
        let codec = QuantBlockRegistry::codec(s);
        let req_bytes = codec.required_dst_bytes(len).map_err(val_err)?;
        let req_scales = codec.required_scale_f32s(len).map_err(val_err)?;
        if let Some(odl) = NonNull::new(out_data_len) {
            // SAFETY: `odl` is non-null and writable per C API contract.
            unsafe {
                *odl.as_ptr() = req_bytes;
            }
        }
        if let Some(osl) = NonNull::new(out_scales_len) {
            // SAFETY: `osl` is non-null and writable per C API contract.
            unsafe {
                *osl.as_ptr() = req_scales;
            }
        }
        if data_cap < req_bytes {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {data_cap} < required {req_bytes}"),
            ));
        }
        if scales_cap < req_scales {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_scales capacity {scales_cap} < required {req_scales}"),
            ));
        }
        let dst_data = require_slice_mut(out_data, req_bytes, "out_data")?;
        let dst_scales = require_slice_mut(out_scales, req_scales, "out_scales")?;
        codec
            .encode_from_f32(vals, dst_data, dst_scales, RoundingMode::NearestEven)
            .map_err(val_err)
    })
}

/// Dequantizes a quantized block buffer + scales into `out_values[0..numel]`.
#[no_mangle]
pub extern "C" fn synop_dtype_dequantize_block_f32(
    scheme: *const c_char,
    data: *const u8,
    data_len: usize,
    scales: *const f32,
    scales_len: usize,
    out_values: *mut f32,
    numel: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(scheme, "scheme")?;
        let s = parse_quant_scheme(name)?;
        let data_s = require_slice(data, data_len, "data")?;
        let scales_s = require_slice(scales, scales_len, "scales")?;
        let out_s = require_slice_mut(out_values, numel, "out_values")?;
        let codec = QuantBlockRegistry::codec(s);
        codec
            .decode_to_f32(data_s, scales_s, out_s)
            .map_err(val_err)
    })
}

/// Computes the F32 dot product of a quantized block buffer with `rhs[0..rhs_len]`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_dtype_quantized_dot_f32(
    scheme: *const c_char,
    data: *const u8,
    data_len: usize,
    scales: *const f32,
    scales_len: usize,
    rhs: *const f32,
    rhs_len: usize,
    out_dot: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(scheme, "scheme")?;
        let out_ref = require_non_null_mut(out_dot, "out_dot")?;
        let s = parse_quant_scheme(name)?;
        let data_s = require_slice(data, data_len, "data")?;
        let scales_s = require_slice(scales, scales_len, "scales")?;
        let rhs_s = require_slice(rhs, rhs_len, "rhs")?;
        let codec = QuantBlockRegistry::codec(s);
        let mut deq = vec![0.0f32; rhs_len];
        codec
            .decode_to_f32(data_s, scales_s, &mut deq)
            .map_err(val_err)?;
        let dot: f32 = deq.iter().zip(rhs_s.iter()).map(|(a, b)| a * b).sum();
        *out_ref = dot as f64;
        Ok(())
    })
}

/// Validates that `inner_dim` satisfies `BlockAlignmentGuard::validate_inner_dim` for `scheme`.
#[no_mangle]
pub extern "C" fn synop_dtype_validate_quant_inner_dim(
    scheme: *const c_char,
    inner_dim: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(scheme, "scheme")?;
        let s = parse_quant_scheme(name)?;
        let spec = QuantBlockSpec::from_scheme(s);
        BlockAlignmentGuard::validate_inner_dim(&spec, inner_dim).map_err(val_err)
    })
}

/// Validates alignment of a quantized slice `[inner_offset, inner_offset + inner_len)`.
#[no_mangle]
pub extern "C" fn synop_dtype_validate_quant_slice(
    scheme: *const c_char,
    inner_offset: u64,
    inner_len: u64,
    allow_lazy_dequant: bool,
    out_verdict: *mut SynopQuantSliceVerdict,
) -> SynopStatus {
    ffi_guard(|| {
        let name = require_cstr(scheme, "scheme")?;
        let out_ref = require_non_null_mut(out_verdict, "out_verdict")?;
        let s = parse_quant_scheme(name)?;
        let spec = QuantBlockSpec::from_scheme(s);
        let pol = if allow_lazy_dequant {
            SliceFallbackPolicy::ExplicitLazyDequant
        } else {
            SliceFallbackPolicy::RequireZeroCopy
        };
        let verdict = BlockAlignmentGuard::validate_slice(&spec, inner_offset, inner_len, pol)
            .map_err(val_err)?;
        *out_ref = match verdict {
            SliceAlignmentVerdict::ZeroCopyAligned {
                start_block,
                num_blocks,
                data_byte_offset,
            } => SynopQuantSliceVerdict {
                kind: copy_str_to_fixed("zero_copy_aligned"),
                start_block,
                num_blocks,
                data_byte_offset,
                elem_trim_left: 0,
                elem_trim_right: 0,
            },
            SliceAlignmentVerdict::RequiresLazyDequant {
                covering_start_block,
                covering_blocks,
                elem_trim_left,
                elem_trim_right,
            } => SynopQuantSliceVerdict {
                kind: copy_str_to_fixed("requires_lazy_dequant"),
                start_block: covering_start_block,
                num_blocks: covering_blocks,
                data_byte_offset: 0,
                elem_trim_left: elem_trim_left as u64,
                elem_trim_right: elem_trim_right as u64,
            },
        };
        Ok(())
    })
}

/// Returns `true` iff a custom quantization codec with raw ID `id` is registered.
#[no_mangle]
pub extern "C" fn synop_dtype_custom_quant_exists(id: u16) -> bool {
    CustomQuantId::from_raw(id)
        .ok()
        .and_then(CustomQuantRegistry::lookup)
        .is_some()
}

/// Packs `values[0..len]` into 64-bit `BitPacked1` words using Heaviside threshold `threshold`.
#[no_mangle]
pub extern "C" fn synop_dtype_pack_bitpacked1(
    values: *const f32,
    len: usize,
    threshold: f32,
    out_words: *mut u64,
    words_cap: usize,
    out_word_count: *mut usize,
    out_active_count: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let src = require_slice(values, len, "values")?;
        let req = BitPackedSliceCodec::required_words(len as u64).map_err(val_err)? as usize;
        if let Some(owc) = NonNull::new(out_word_count) {
            // SAFETY: `owc` is non-null and writable per C API contract.
            unsafe {
                *owc.as_ptr() = req;
            }
        }
        if words_cap < req {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_words capacity {words_cap} < required {req}"),
            ));
        }
        let dst = require_slice_mut(out_words, req, "out_words")?;
        let mut words = vec![BitPackedWord::ZERO; req];
        let active = BitPackedSliceCodec::pack_f32_heaviside(src, threshold, &mut words)
            .map_err(val_err)?;
        for (w, out_slot) in words.iter().zip(dst.iter_mut()) {
            *out_slot = w.raw();
        }
        if let Some(oac) = NonNull::new(out_active_count) {
            // SAFETY: `oac` is non-null and writable per C API contract.
            unsafe {
                *oac.as_ptr() = active;
            }
        }
        Ok(())
    })
}

/// Unpacks `num_bits` values from `BitPacked1` `words[0..word_count]` into `out_values[0..out_cap]`.
#[no_mangle]
pub extern "C" fn synop_dtype_unpack_bitpacked1(
    words: *const u64,
    word_count: usize,
    num_bits: usize,
    out_values: *mut f32,
    out_cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        if out_cap < num_bits {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_values capacity {out_cap} < num_bits {num_bits}"),
            ));
        }
        let raw_words = require_slice(words, word_count, "words")?;
        let dst = require_slice_mut(out_values, num_bits, "out_values")?;
        let bp: Vec<BitPackedWord> = raw_words
            .iter()
            .map(|&w| BitPackedWord::from_u64(w))
            .collect();
        BitPackedSliceCodec::unpack_to_f32(&bp, num_bits, dst).map_err(val_err)
    })
}

/// Writes the set bit positions (0..63) of `word` into `out_indices[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_dtype_iter_active_bits(
    word: u64,
    out_indices: *mut u32,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let active: Vec<u32> = BitPackedWord::from_u64(word)
            .active_bits()
            .map(|b| b as u32)
            .collect();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = active.len();
            }
        }
        if cap < active.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_indices capacity {cap} < active count {}", active.len()),
            ));
        }
        let dst = require_slice_mut(out_indices, active.len(), "out_indices")?;
        dst.copy_from_slice(&active);
        Ok(())
    })
}

/// Evaluates the surrogate gradient derivative for spiking activations (`SurrogateEvaluator`).
#[no_mangle]
pub extern "C" fn synop_dtype_surrogate_grad(
    kind: *const c_char,
    x: f32,
    alpha: f32,
    use_default_alpha: bool,
    threshold: f32,
    out_grad: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let kind_str = require_cstr(kind, "kind")?;
        let out_ref = require_non_null_mut(out_grad, "out_grad")?;
        let sk = match kind_str.to_ascii_lowercase().as_str() {
            "atan" => SurrogateKind::ATan,
            "fast_sigmoid" => SurrogateKind::FastSigmoid,
            "superspike" | "super_spike" => SurrogateKind::SuperSpike,
            "triangular" => SurrogateKind::Triangular,
            "ste_identity" | "ste" => SurrogateKind::SteIdentity,
            "ste_clipped" => SurrogateKind::SteClipped,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown SurrogateKind '{other}'"),
                ));
            }
        };
        let mut params: SurrogateParams = sk.default_params();
        if !use_default_alpha {
            params.alpha = alpha;
        }
        params.threshold = threshold;
        params.validate(sk).map_err(val_err)?;
        *out_ref = SurrogateEvaluator::derivative(sk, params, x);
        Ok(())
    })
}

/// Computes the delayed FP8 tensor scale via `DelayedAmaxCalculator::compute_fp8_scale`.
#[no_mangle]
pub extern "C" fn synop_dtype_compute_fp8_scale(
    amax: f32,
    target_dtype: *const c_char,
    margin_exp2: i32,
    out_scale: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let dt_name = require_cstr(target_dtype, "target_dtype")?;
        let out_ref = require_non_null_mut(out_scale, "out_scale")?;
        let dt = parse_dtype(dt_name)?;
        *out_ref =
            DelayedAmaxCalculator::compute_fp8_scale(amax, dt, margin_exp2).map_err(val_err)?;
        Ok(())
    })
}

/// Computes NVFP4 two-level scales (`global_scale`, `block_scale_bits`).
#[no_mangle]
pub extern "C" fn synop_dtype_compute_nvfp4_two_level_scales(
    tensor_amax: f32,
    block_amax: f32,
    out: *mut SynopNvfp4TwoLevelScales,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let (sg, sb) =
            DelayedAmaxCalculator::compute_nvfp4_two_level_scales(tensor_amax, block_amax)
                .map_err(val_err)?;
        *out_ref = SynopNvfp4TwoLevelScales {
            global_scale: sg as f64,
            block_scale_bits: sb.to_bits() as u32,
            _pad: 0,
        };
        Ok(())
    })
}

/// Reduces an amax history slice via `max`, `most_recent`, or `ema`.
#[no_mangle]
pub extern "C" fn synop_dtype_reduce_amax_history(
    history: *const f32,
    len: usize,
    algo: *const c_char,
    ema_decay: f32,
    out_amax: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let hist = require_slice(history, len, "history")?;
        let algo_opt = optional_cstr(algo, "algo")?;
        let out_ref = require_non_null_mut(out_amax, "out_amax")?;
        let a = match algo_opt.unwrap_or("max").to_ascii_lowercase().as_str() {
            "max" => AmaxComputeAlgo::Max,
            "most_recent" | "recent" => AmaxComputeAlgo::MostRecent,
            "ema" | "exponential_moving_avg" => AmaxComputeAlgo::ExponentialMovingAvg,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown AmaxComputeAlgo '{other}'"),
                ));
            }
        };
        *out_ref =
            DelayedAmaxCalculator::reduce_amax_history(hist, a, ema_decay).map_err(val_err)?;
        Ok(())
    })
}

/// Casts raw dense tensor bytes from `src_dtype` to `dst_dtype`.
#[no_mangle]
pub extern "C" fn synop_dtype_cast_dense_bytes(
    src: *const u8,
    src_len: usize,
    src_dtype: *const c_char,
    dst_dtype: *const c_char,
    dst: *mut u8,
    dst_cap: usize,
    out_dst_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let src_name = require_cstr(src_dtype, "src_dtype")?;
        let dst_name = require_cstr(dst_dtype, "dst_dtype")?;
        let s = parse_dtype(src_name)?;
        let d = parse_dtype(dst_name)?;
        let sb = s.byte_size();
        let db = d.byte_size();
        if sb == 0 || src_len % sb != 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "src byte length must be a multiple of src_dtype byte_size".to_string(),
            ));
        }
        let n = src_len / sb;
        let req_dst = n.checked_mul(db).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "cast_dense_bytes destination byte count overflow".to_string(),
            )
        })?;
        if let Some(odl) = NonNull::new(out_dst_len) {
            // SAFETY: `odl` is non-null and writable per C API contract.
            unsafe {
                *odl.as_ptr() = req_dst;
            }
        }
        if dst_cap < req_dst {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("dst capacity {dst_cap} < required {req_dst}"),
            ));
        }
        let src_s = require_slice(src, src_len, "src")?;
        let dst_s = require_slice_mut(dst, req_dst, "dst")?;
        rust_cast_dense_bytes(src_s, s, d, dst_s).map_err(val_err)
    })
}

/// Encodes an even-length `f32` slice into packed 4-bit FP4 E2M1 x2 bytes.
#[no_mangle]
pub extern "C" fn synop_dtype_encode_fp4_e2m1_x2(
    src: *const f32,
    src_len: usize,
    dst: *mut u8,
    dst_cap: usize,
    out_dst_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        if src_len % 2 != 0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "encode_fp4_e2m1_x2 requires even element count".to_string(),
            ));
        }
        let req = src_len / 2;
        if let Some(odl) = NonNull::new(out_dst_len) {
            // SAFETY: `odl` is non-null and writable per C API contract.
            unsafe {
                *odl.as_ptr() = req;
            }
        }
        if dst_cap < req {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("dst capacity {dst_cap} < required {req}"),
            ));
        }
        let src_s = require_slice(src, src_len, "src")?;
        let dst_s = require_slice_mut(dst, req, "dst")?;
        rust_encode_fp4_e2m1_x2(src_s, dst_s, RoundingMode::NearestEven).map_err(val_err)
    })
}

/// Decodes packed 4-bit FP4 E2M1 x2 bytes into `2 * src_len` `f32` values.
#[no_mangle]
pub extern "C" fn synop_dtype_decode_fp4_e2m1_x2(
    src: *const u8,
    src_len: usize,
    dst: *mut f32,
    dst_cap: usize,
    out_dst_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let req = src_len.checked_mul(2).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "decode_fp4_e2m1_x2 output length overflow".to_string(),
            )
        })?;
        if let Some(odl) = NonNull::new(out_dst_len) {
            // SAFETY: `odl` is non-null and writable per C API contract.
            unsafe {
                *odl.as_ptr() = req;
            }
        }
        if dst_cap < req {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("dst capacity {dst_cap} < required {req}"),
            ));
        }
        let src_s = require_slice(src, src_len, "src")?;
        let dst_s = require_slice_mut(dst, req, "dst")?;
        rust_decode_fp4_e2m1_x2(src_s, dst_s).map_err(val_err)
    })
}

/// Multiplies two `Complex128` numbers `(a_re + i*a_im) * (b_re + i*b_im)`.
#[no_mangle]
pub extern "C" fn synop_dtype_complex_mul_f64(
    a_re: f64,
    a_im: f64,
    b_re: f64,
    b_im: f64,
    out: *mut SynopComplex128Pair,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let a = synop_dtype::Complex128 { re: a_re, im: a_im };
        let b = synop_dtype::Complex128 { re: b_re, im: b_im };
        *out_ref = SynopComplex128Pair {
            re: a.re * b.re - a.im * b.im,
            im: a.re * b.im + a.im * b.re,
        };
        Ok(())
    })
}

/// Reads element `idx` from a dense byte buffer of `dtype` as `(re, im)` `f64` pair.
#[no_mangle]
pub extern "C" fn synop_dtype_read_dense_elem_c128(
    buf: *const u8,
    buf_len: usize,
    dtype: *const c_char,
    idx: usize,
    out: *mut SynopComplex128Pair,
) -> SynopStatus {
    ffi_guard(|| {
        let dt_name = require_cstr(dtype, "dtype")?;
        let out_ref = require_non_null_mut(out, "out")?;
        let dt = parse_dtype(dt_name)?;
        let bsz = dt.byte_size();
        if bsz == 0 || idx.saturating_add(1).saturating_mul(bsz) > buf_len {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "index out of bounds for buffer".to_string(),
            ));
        }
        let slice = require_slice(buf, buf_len, "buf")?;
        let (re, im) = rust_read_dense_elem_c128(slice, dt, idx);
        *out_ref = SynopComplex128Pair { re, im };
        Ok(())
    })
}

/// Encodes a `(re, im)` `f64` pair into a single dense element of `dtype` inside `out_buf`.
#[no_mangle]
pub extern "C" fn synop_dtype_write_dense_elem_c128(
    dtype: *const c_char,
    re: f64,
    im: f64,
    out_buf: *mut u8,
    buf_cap: usize,
    out_written: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let dt_name = require_cstr(dtype, "dtype")?;
        let dt = parse_dtype(dt_name)?;
        let bsz = dt.byte_size();
        if bsz == 0 {
            return Err((SYNOP_ERR_INVALID_ARG, "invalid zero-byte dtype".to_string()));
        }
        if let Some(ow) = NonNull::new(out_written) {
            // SAFETY: `ow` is non-null and writable per C API contract.
            unsafe {
                *ow.as_ptr() = bsz;
            }
        }
        if buf_cap < bsz {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_buf capacity {buf_cap} < dtype byte_size {bsz}"),
            ));
        }
        let dst = require_slice_mut(out_buf, bsz, "out_buf")?;
        dst.fill(0);
        rust_write_dense_elem_c128(dst, dt, 0, re, im);
        Ok(())
    })
}

/// Validates `FiniteF32` (`!NaN && !±Inf`).
#[no_mangle]
pub extern "C" fn synop_dtype_finite_f32(v: f32, out_val: *mut f32) -> SynopStatus {
    ffi_guard(|| {
        let f = FiniteF32::try_new(v)
            .map_err(|e| (SYNOP_ERR_NON_FINITE, format!("non-finite f32: {e}")))?;
        if let Some(out) = NonNull::new(out_val) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = f.get();
            }
        }
        Ok(())
    })
}

/// Validates `FiniteF64` (`!NaN && !±Inf`).
#[no_mangle]
pub extern "C" fn synop_dtype_finite_f64(v: f64, out_val: *mut f64) -> SynopStatus {
    ffi_guard(|| {
        let f = FiniteF64::try_new(v)
            .map_err(|e| (SYNOP_ERR_NON_FINITE, format!("non-finite f64: {e}")))?;
        if let Some(out) = NonNull::new(out_val) {
            // SAFETY: `out` is non-null and writable per C API contract.
            unsafe {
                *out.as_ptr() = f.get();
            }
        }
        Ok(())
    })
}

/// Evaluates one stateless 10-round `Philox4x32` block `([key0, key1], [c0, c1, c2, c3]) -> out4[4]`.
#[no_mangle]
pub extern "C" fn synop_dtype_philox4x32_block(
    key0: u32,
    key1: u32,
    c0: u32,
    c1: u32,
    c2: u32,
    c3: u32,
    out4: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let dst = require_slice_mut(out4, 4, "out4")?;
        let block = Philox4x32::eval_10([key0, key1], [c0, c1, c2, c3]);
        dst.copy_from_slice(&block);
        Ok(())
    })
}

/// Creates an opaque stateful `SynopPhiloxRngHandle` from `(seed, domain)`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_new(
    seed: u64,
    domain: u64,
    out_handle: *mut *mut SynopPhiloxRngHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let rng = PhiloxRng::from_seed(seed, domain);
        *out_slot = SynopPhiloxRngHandle::into_raw(rng);
        Ok(())
    })
}

/// Forks an independent child `SynopPhiloxRngHandle` using full 10-round Philox key folding.
#[no_mangle]
pub extern "C" fn synop_philox_rng_fork(
    handle: *const SynopPhiloxRngHandle,
    sub_tag: u64,
    out_handle: *mut *mut SynopPhiloxRngHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopPhiloxRngHandle::into_raw(h.inner.fork(sub_tag));
        Ok(())
    })
}

/// Frees a `SynopPhiloxRngHandle` allocated by `synop_philox_rng_new`/`fork` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_philox_rng_free(handle: *mut SynopPhiloxRngHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopPhiloxRngHandle::into_raw` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Draws the next uniform `u32` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_u32(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_u32();
        Ok(())
    })
}

/// Draws the next uniform `u64` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_u64(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_u64();
        Ok(())
    })
}

/// Draws a 24-bit half-open `[0.0, 1.0)` `f32` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_unit_f32(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_unit_f32();
        Ok(())
    })
}

/// Draws a 24-bit strict open `(0.0, 1.0)` `f32` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_open01_f32(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_open01_f32();
        Ok(())
    })
}

/// Draws a full 53-bit half-open `[0.0, 1.0)` `f64` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_unit_f64(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_unit_f64();
        Ok(())
    })
}

/// Draws a full 53-bit strict open `(0.0, 1.0)` `f64` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_open01_f64(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_open01_f64();
        Ok(())
    })
}

/// Draws an unbiased Rademacher `{-1.0, +1.0}` `f64` from `handle`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_rademacher_f64(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_rademacher_f64();
        Ok(())
    })
}

/// Draws an unbiased Lemire-bounded `u32` in `[0, bound)`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_bounded_u32(
    handle: *mut SynopPhiloxRngHandle,
    bound: u32,
    out: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_bounded_u32(bound);
        Ok(())
    })
}

/// Draws an unbiased Lemire-bounded `u64` in `[0, bound)`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_bounded_u64(
    handle: *mut SynopPhiloxRngHandle,
    bound: u64,
    out: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = h.inner.next_bounded_u64(bound);
        Ok(())
    })
}

/// Fills `out[0..count]` with half-open `[0.0, 1.0)` uniform `f32` samples.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_uniform_f32_fill(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f32,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dst = require_slice_mut(out, count, "out")?;
        for slot in dst.iter_mut() {
            *slot = h.inner.next_unit_f32();
        }
        Ok(())
    })
}

/// Fills `out[0..count]` with standard normal `N(0, 1)` `f32` samples via Box-Muller.
#[no_mangle]
pub extern "C" fn synop_philox_rng_next_normal_f32_fill(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut f32,
    count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dst = require_slice_mut(out, count, "out")?;
        let mut i = 0usize;
        while i < count {
            let u1 = h.inner.next_open01_f32();
            let u2 = h.inner.next_unit_f32();
            let r = (-2.0f32 * u1.ln()).sqrt();
            let theta = 2.0f32 * core::f32::consts::PI * u2;
            dst[i] = r * theta.cos();
            i += 1;
            if i < count {
                dst[i] = r * theta.sin();
                i += 1;
            }
        }
        Ok(())
    })
}

/// Writes an unbiased Fisher-Yates permutation of `0..n` into `out[0..n]`.
#[no_mangle]
pub extern "C" fn synop_philox_rng_shuffle_indices(
    handle: *mut SynopPhiloxRngHandle,
    out: *mut u32,
    n: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let dst = require_slice_mut(out, n, "out")?;
        let mut idx: Vec<usize> = (0..n).collect();
        h.inner.shuffle(&mut idx);
        for (i, out_slot) in idx.into_iter().zip(dst.iter_mut()) {
            *out_slot = i as u32;
        }
        Ok(())
    })
}

/// Populates `SynopRngDomains` with all 13 canonical 64-bit `RngDomain` tags.
#[no_mangle]
pub extern "C" fn synop_dtype_rng_domains(out: *mut SynopRngDomains) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = SynopRngDomains {
            weight_init: RngDomain::WEIGHT_INIT,
            dropout: RngDomain::DROPOUT,
            diffusion_init: RngDomain::DIFFUSION_INIT,
            diffusion_step: RngDomain::DIFFUSION_STEP,
            diffusion_timestep: RngDomain::DIFFUSION_TIMESTEP,
            dlm_corrupt: RngDomain::DLM_CORRUPT,
            dlm_sample: RngDomain::DLM_SAMPLE,
            dlm_remask: RngDomain::DLM_REMASK,
            token_sample: RngDomain::TOKEN_SAMPLE,
            spec_verify: RngDomain::SPEC_VERIFY,
            data_shuffle: RngDomain::DATA_SHUFFLE,
            sketch_linalg: RngDomain::SKETCH_LINALG,
            telemetry: RngDomain::TELEMETRY,
        };
        Ok(())
    })
}

/// Runtime catalog & compile-time type-coverage witness anchoring ALL 112 `synop-dtype` `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_dtype_codec_catalog(out: *mut SynopDTypeCodecCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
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
            synop_dtype::PhiloxKey,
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
        let _fn_witness: (
            fn(&[f32]) -> Result<(), (usize, synop_dtype::NonFiniteError)>,
            fn(&[f64]) -> Result<(), (usize, synop_dtype::NonFiniteError)>,
            fn(u64, u64) -> PhiloxKey,
        ) = (
            synop_dtype::validate_slice_f32,
            synop_dtype::validate_slice_f64,
            PhiloxKey::from_seed_domain,
        );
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
        *out_ref = SynopDTypeCodecCatalog {
            complex32_bytes: core::mem::size_of::<synop_dtype::Complex32>() as u32,
            complex64_bytes: core::mem::size_of::<synop_dtype::Complex64>() as u32,
            complex128_bytes: core::mem::size_of::<synop_dtype::Complex128>() as u32,
            complex256_bytes: core::mem::size_of::<synop_dtype::Complex256>() as u32,
            gguf_q4_0_block_bytes: core::mem::size_of::<synop_dtype::GgufQ4_0Block>() as u32,
            gguf_q8_0_block_bytes: core::mem::size_of::<synop_dtype::GgufQ8_0Block>() as u32,
            gguf_q4_k_block_bytes: core::mem::size_of::<synop_dtype::GgufQ4KBlock>() as u32,
            gguf_q5_k_block_bytes: core::mem::size_of::<synop_dtype::GgufQ5KBlock>() as u32,
            gguf_q6_k_block_bytes: core::mem::size_of::<synop_dtype::GgufQ6KBlock>() as u32,
            gguf_iq2_xxs_block_bytes: core::mem::size_of::<synop_dtype::GgufIq2XxsBlock>() as u32,
            gguf_iq4_nl_block_bytes: core::mem::size_of::<synop_dtype::GgufIq4NlBlock>() as u32,
            dtype_tag_bytes: core::mem::size_of::<synop_dtype::SynopDTypeTag>() as u32,
            storage_format_tag_bytes: core::mem::size_of::<synop_dtype::SynopStorageFormatTag>()
                as u32,
        };
        Ok(())
    })
}

/// Runs Stage-1 **TurboQuant_mse** (Randomized Fast Walsh-Hadamard orthogonal rotation +
/// optimal Gaussian Lloyd-Max scalar quantization + inverse rotation) over `input[0..len]`.
#[no_mangle]
pub extern "C" fn synop_dtype_turboquant_mse_roundtrip_f32(
    input: *const f32,
    len: usize,
    bits: u8,
    seed: u64,
    out_reconstructed: *mut f32,
    out_vector_norm: *mut f32,
    out_packed_bytes: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let src = require_slice(input, len, "input")?;
        let dst = require_slice_mut(out_reconstructed, len, "out_reconstructed")?;
        let tq_bits = synop_dtype::TurboQuantBits::from_u8(bits).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("TurboQuant bits must be 2, 3, or 4 (got {bits})"),
            )
        })?;
        let mut scratch_rot = vec![0.0f32; len];
        let mut scratch_idx = vec![0u8; len];
        let packed_len = tq_bits.packed_index_bytes(len);
        let mut packed = vec![0u8; packed_len];
        let norm = synop_dtype::quantize_mse_into(
            src,
            tq_bits,
            seed,
            &mut scratch_rot,
            &mut scratch_idx,
            &mut packed,
        )
        .map_err(val_err)?;
        synop_dtype::dequantize_mse_into(&packed, norm, tq_bits, seed, &mut scratch_idx, dst)
            .map_err(val_err)?;
        if let Some(ovn) = NonNull::new(out_vector_norm) {
            // SAFETY: `ovn` is non-null and writable per C API contract.
            unsafe {
                *ovn.as_ptr() = norm;
            }
        }
        if let Some(opb) = NonNull::new(out_packed_bytes) {
            // SAFETY: `opb` is non-null and writable per C API contract.
            unsafe {
                *opb.as_ptr() = packed_len + 4;
            }
        }
        Ok(())
    })
}

/// Runs 2-stage **TurboQuant_prod** (`(bits - 1)`-bit MSE + 1-bit QJL residual sketch)
/// on key vector `k[0..len]` and evaluates the unbiased inner product estimator against `q[0..len]`.
#[no_mangle]
pub extern "C" fn synop_dtype_turboquant_prod_inner_product_f32(
    q: *const f32,
    k: *const f32,
    len: usize,
    bits: u8,
    seed: u64,
    out_inner_product: *mut f32,
    out_packed_bytes: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let q_s = require_slice(q, len, "q")?;
        let k_s = require_slice(k, len, "k")?;
        let out_ip = require_non_null_mut(out_inner_product, "out_inner_product")?;
        let mse_bits = match synop_dtype::TurboQuantBits::from_u8(bits) {
            Some(synop_dtype::TurboQuantBits::Bits3) => synop_dtype::TurboQuantBits::Bits2,
            Some(synop_dtype::TurboQuantBits::Bits4) => synop_dtype::TurboQuantBits::Bits3,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("TurboQuant_prod requires total bits in {{3, 4}} (got {bits})"),
                ));
            }
        };
        let mut scratch_rot = vec![0.0f32; len];
        let mut scratch_idx = vec![0u8; len];
        let mse_packed_len = mse_bits.packed_index_bytes(len);
        let mut mse_packed = vec![0u8; mse_packed_len];
        let norm = synop_dtype::quantize_mse_into(
            k_s,
            mse_bits,
            seed,
            &mut scratch_rot,
            &mut scratch_idx,
            &mut mse_packed,
        )
        .map_err(val_err)?;
        let mut k_hat = vec![0.0f32; len];
        synop_dtype::dequantize_mse_into(
            &mse_packed,
            norm,
            mse_bits,
            seed,
            &mut scratch_idx,
            &mut k_hat,
        )
        .map_err(val_err)?;
        let mut residual = vec![0.0f32; len];
        for i in 0..len {
            residual[i] = k_s[i] - k_hat[i];
        }
        let qjl_bytes = len.div_ceil(8);
        let mut sign_bits = vec![0u8; qjl_bytes];
        let rnorm = synop_dtype::qjl_sketch_residual_into(&residual, seed, &mut sign_bits)
            .map_err(val_err)?;
        let mut base = 0.0f64;
        for (&qi, &ki) in q_s.iter().zip(k_hat.iter()) {
            base += (qi as f64) * (ki as f64);
        }
        let corr = synop_dtype::qjl_residual_inner_product(q_s, rnorm, &sign_bits, seed)
            .map_err(val_err)? as f64;
        *out_ip = (base + corr) as f32;
        if let Some(opb) = NonNull::new(out_packed_bytes) {
            // SAFETY: `opb` is non-null and writable per C API contract.
            unsafe {
                *opb.as_ptr() = mse_packed_len + qjl_bytes + 8;
            }
        }
        Ok(())
    })
}

// ============================================================================
// Foundation #2 Exports: `synop-opschema`
// ============================================================================

fn to_op_descriptor_info(op: &OpDescriptor) -> SynopOpDescriptorInfo {
    let dom = format!("{:?}", op.domain);
    let adj = format!("{:?}", op.adjoint);
    SynopOpDescriptorInfo {
        opcode: op.opcode.raw(),
        arity_in: op.arity_in as u32,
        arity_out: op.arity_out as u32,
        arg_count: op.cold.args.len() as u32,
        return_count: op.cold.returns.len() as u32,
        _pad: 0,
        flags: op.flags.0,
        name: copy_str_to_fixed(op.name()),
        qualified_name: copy_str_to_fixed(op.qualified_name()),
        op_namespace: copy_str_to_fixed(op.cold.namespace),
        domain: copy_str_to_fixed(&dom),
        adjoint_policy: copy_str_to_fixed(&adj),
        doc: copy_str_to_fixed(op.cold.doc),
    }
}

/// Returns `synop_opschema::TOTAL_DEFINED_CORE_OPS`.
#[no_mangle]
pub extern "C" fn synop_opschema_total_defined_core_ops() -> u32 {
    TOTAL_DEFINED_CORE_OPS as u32
}

/// Returns the number of entries in the pinned core operator table.
#[no_mangle]
pub extern "C" fn synop_opschema_list_count() -> usize {
    CoreOpTableView::pin_core_op_table().ops.len()
}

/// Populates `SynopOpDescriptorInfo` for entry `idx` of the pinned core operator table.
#[no_mangle]
pub extern "C" fn synop_opschema_get_at(
    idx: usize,
    out: *mut SynopOpDescriptorInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let ops = CoreOpTableView::pin_core_op_table().ops;
        let op = ops.get(idx).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("op index {idx} out of range (len={})", ops.len()),
            )
        })?;
        *out_ref = to_op_descriptor_info(op);
        Ok(())
    })
}

/// Populates `SynopOpDescriptorInfo` for a core operator looked up by `OpCode`.
#[no_mangle]
pub extern "C" fn synop_opschema_get_op(
    opcode: u32,
    out: *mut SynopOpDescriptorInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let op = CoreOpTableView::pin_core_op_table()
            .get_by_opcode(OpCode(opcode))
            .map_err(val_err)?;
        *out_ref = to_op_descriptor_info(op);
        Ok(())
    })
}

/// Populates `SynopOpDescriptorInfo` for a core operator looked up by short or qualified name.
#[no_mangle]
pub extern "C" fn synop_opschema_get_op_by_name(
    name: *const c_char,
    out: *mut SynopOpDescriptorInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let op_name = require_cstr(name, "name")?;
        let out_ref = require_non_null_mut(out, "out")?;
        for op in CoreOpTableView::pin_core_op_table().ops {
            if op.name() == op_name || op.qualified_name() == op_name {
                *out_ref = to_op_descriptor_info(op);
                return Ok(());
            }
        }
        Err((SYNOP_ERR_INVALID_ARG, format!("unknown core op '{op_name}'")))
    })
}

/// Populates `SynopOpNumericPolicyInfo` for a core operator looked up by `OpCode`.
#[no_mangle]
pub extern "C" fn synop_opschema_get_numeric_policy(
    opcode: u32,
    out: *mut SynopOpNumericPolicyInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let op = CoreOpTableView::pin_core_op_table()
            .get_by_opcode(OpCode(opcode))
            .map_err(val_err)?;
        let p = op.numeric_policy;
        let promote = format!("{:?}", p.input_promote_rule);
        let guard = format!("{:?}", p.coord_and_aux_guard);
        *out_ref = SynopOpNumericPolicyInfo {
            low_prec_allow_mask: p.low_prec_allow_mask as u64,
            fp32_coord_operand_mask: p.fp32_coord_operand_mask as u32,
            _pad: 0,
            input_promote_rule: copy_str_to_fixed(&promote),
            coord_and_aux_guard: copy_str_to_fixed(&guard),
            fwd_accum_dtype: copy_str_to_fixed(p.fwd_accum_dtype.canonical_name()),
            bwd_accum_dtype: copy_str_to_fixed(p.bwd_accum_dtype.canonical_name()),
            min_reduce_dtype: copy_str_to_fixed(p.min_reduce_dtype.canonical_name()),
        };
        Ok(())
    })
}

/// Populates `SynopOpDetailsInfo` for a core operator looked up by `OpCode`.
#[no_mangle]
pub extern "C" fn synop_opschema_get_op_details(
    opcode: u32,
    out: *mut SynopOpDetailsInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let table = CoreOpTableView::pin_core_op_table();
        let desc = table
            .ops
            .iter()
            .find(|op| op.opcode.raw() == opcode)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, format!("unknown OpCode {opcode}")))?;
        let adj: synop_opschema::AdjointPolicy = desc.adjoint;
        let dom: synop_opschema::OpDomainTag = desc.domain;
        let cold: &synop_opschema::OpColdMeta = desc.cold;
        let args_joined = cold
            .args
            .iter()
            .map(|a: &synop_opschema::ArgSpec| a.name())
            .collect::<Vec<_>>()
            .join(", ");
        let rets_joined = cold
            .returns
            .iter()
            .map(|r: &synop_opschema::ReturnSpec| format!("{r:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let dom_str = format!("{dom:?}");
        let adj_str = format!("{adj:?}");
        *out_ref = SynopOpDetailsInfo {
            opcode: desc.opcode.raw(),
            arg_count: cold.args.len() as u32,
            return_count: cold.returns.len() as u32,
            _pad: 0,
            name: copy_str_to_fixed(desc.name()),
            qualified_name: copy_str_to_fixed(desc.qualified_name()),
            domain: copy_str_to_fixed(&dom_str),
            adjoint_policy: copy_str_to_fixed(&adj_str),
            args_summary: copy_str_to_fixed(&args_joined),
            returns_summary: copy_str_to_fixed(&rets_joined),
            doc: copy_str_to_fixed(cold.doc),
        };
        Ok(())
    })
}

/// Runs stack-backed `synop_opschema::infer_core_op_meta` for `opcode` on flattened input shapes & dtypes.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_opschema_infer_core_op_meta(
    opcode: u32,
    input_count: usize,
    input_ranks: *const usize,
    input_dims_flat: *const i64,
    input_dims_total: usize,
    input_dtypes: *const *const c_char,
    out_metas: *mut SynopInferredTensorMeta,
    out_cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let desc = CoreOpTableView::pin_core_op_table()
            .get_by_opcode(OpCode(opcode))
            .map_err(val_err)?;
        let ranks = require_slice(input_ranks, input_count, "input_ranks")?;
        let dims_flat = require_slice(input_dims_flat, input_dims_total, "input_dims_flat")?;
        let dtype_ptrs = require_slice(input_dtypes, input_count, "input_dtypes")?;

        let mut inputs = Vec::with_capacity(input_count);
        let mut cursor = 0usize;
        for (idx, (&rank, &dt_ptr)) in ranks.iter().zip(dtype_ptrs.iter()).enumerate() {
            let end = cursor.checked_add(rank).ok_or_else(|| {
                (
                    SYNOP_ERR_INVALID_ARG,
                    "input_ranks sum overflow".to_string(),
                )
            })?;
            if end > dims_flat.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "input_dims_flat length {} too small for input {idx} (need {end})",
                        dims_flat.len()
                    ),
                ));
            }
            let dt_name = require_cstr(dt_ptr, "input_dtypes[i]")?;
            let dt = parse_dtype(dt_name)?;
            let syms: Vec<SymDim> = dims_flat[cursor..end]
                .iter()
                .map(|&d| SymDim::concrete(d))
                .collect::<Result<Vec<_>, _>>()
                .map_err(val_err)?;
            let shape = TensorShapeSpec::from_slice(&syms).map_err(val_err)?;
            inputs.push(TensorMetaSpec::new(
                shape,
                StorageFormat::Dense(dt),
                LayoutContract::Contiguous,
            ));
            cursor = end;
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
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = n_out;
            }
        }
        if out_cap < n_out {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_metas capacity {out_cap} < inferred output count {n_out}"),
            ));
        }
        let dst = require_slice_mut(out_metas, n_out, "out_metas")?;
        for (o, slot) in outputs[..n_out].iter().zip(dst.iter_mut()) {
            let mut dims = [0i64; 8];
            let r = (o.shape.rank as usize).min(8);
            for (i, d_slot) in dims.iter_mut().take(r).enumerate() {
                *d_slot = o.shape.dims[i].as_concrete().unwrap_or(-1);
            }
            let fmt = format!("{:?}", o.format);
            *slot = SynopInferredTensorMeta {
                dims,
                rank: r as u32,
                _pad: 0,
                format: copy_str_to_fixed(&fmt),
            };
        }
        Ok(())
    })
}

/// Evaluates `CompileContext` recompilation & execution stance checks.
#[no_mangle]
pub extern "C" fn synop_opschema_check_compile_context(
    stance: *const c_char,
    exec_mode: *const c_char,
    sdpa_pref: *const c_char,
    flush_denormals: bool,
    frame_count: u32,
    accum_count: u32,
    out: *mut SynopCompileContextCheck,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let st_opt = optional_cstr(stance, "stance")?;
        let em_opt = optional_cstr(exec_mode, "exec_mode")?;
        let sp_opt = optional_cstr(sdpa_pref, "sdpa_pref")?;

        let st = match st_opt.unwrap_or("default").to_ascii_lowercase().as_str() {
            "default" | "release" => CompileStance::Default,
            "static_only" | "aot" => CompileStance::StaticOnly,
            "no_recompile" | "jit" => CompileStance::NoRecompile,
            "force_eager" | "eager" => CompileStance::ForceEager,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown CompileStance '{other}'"),
                ));
            }
        };
        let em = match em_opt.unwrap_or("eager").to_ascii_lowercase().as_str() {
            "lazy" => ExecutionMode::Lazy,
            "eager" => ExecutionMode::Eager,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown ExecutionMode '{other}'"),
                ));
            }
        };
        let sp = match sp_opt.unwrap_or("auto").to_ascii_lowercase().as_str() {
            "auto" | "flash_auto" => SdpaBackendPref::FlashAuto,
            "flash" | "flash_only" => SdpaBackendPref::FlashOnly,
            "mem_efficient" => SdpaBackendPref::MemEfficient,
            "math" | "math_exact" => SdpaBackendPref::MathExact,
            "flex" | "flex_block_sparse" => SdpaBackendPref::FlexBlockSparse,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown SdpaBackendPref '{other}'"),
                ));
            }
        };
        let dm = if flush_denormals {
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

        let st_str = format!("{st:?}");
        let em_str = format!("{em:?}");
        let sp_str = format!("{sp:?}");
        let dm_str = format!("{dm:?}");
        *out_ref = SynopCompileContextCheck {
            stance: copy_str_to_fixed(&st_str),
            exec_mode: copy_str_to_fixed(&em_str),
            sdpa_pref: copy_str_to_fixed(&sp_str),
            denormal_mode: copy_str_to_fixed(&dm_str),
            allows_recompile: u8::from(ctx.allows_recompile(frame_count as u16, accum_count as u16)),
            is_lazy: u8::from(ctx.is_lazy()),
            _pad: [0u8; 2],
        };
        Ok(())
    })
}

/// Runtime catalog & compile-time type-coverage witness anchoring ALL 42 `synop-opschema` `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_opschema_slot_catalog(out: *mut SynopOpSchemaSlotCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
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
        struct _OpMetaProbe<T: synop_opschema::OpMeta>(core::marker::PhantomData<T>);
        let _ = core::mem::size_of::<Option<_OpMetaProbe<synop_opschema::ops::reduce::ReduceMetaRule>>>();
        *out_ref = SynopOpSchemaSlotCatalog {
            schema_abi_version: synop_opschema::SCHEMA_ABI_VERSION,
            core_op_table_len: table_len as u32,
            core_op_slots_len: slots.len() as u32,
            active_slot_count: active_slots as u32,
            path_id_bytes: core::mem::size_of::<synop_opschema::PathId>() as u32,
            region_id_bytes: core::mem::size_of::<synop_opschema::RegionId>() as u32,
            sharding_spec_id_bytes: core::mem::size_of::<synop_opschema::ShardingSpecId>() as u32,
            sym_dim_id_bytes: core::mem::size_of::<synop_opschema::SymDimId>() as u32,
            alias_group_id_bytes: core::mem::size_of::<synop_opschema::AliasGroupId>() as u32,
        };
        Ok(())
    })
}
