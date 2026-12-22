use core::ffi::c_char;
use core::ptr::NonNull;

use synop_dtype::{
    AccumulationPolicyTable, BlockAlignmentGuard, CustomQuantId, CustomQuantRegistry,
    DTypeCategory, FloatSpecLimits, GenericSoftFloatEngine, QuantBlockRegistry, QuantBlockSpec,
    QuantScheme, RoundingMode, ScalarDType, SliceAlignmentVerdict, SliceFallbackPolicy,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null_mut, require_slice,
    require_slice_mut,
};

use super::types::{
    SynopDTypeInfo, SynopFloatSpecInfo, SynopFloatSpecLimitsInfo, SynopQuantBlockSpecInfo,
    SynopQuantSliceVerdict, copy_str_to_fixed, optional_cstr, parse_dtype, parse_float_spec,
    parse_quant_scheme, parse_rounding, quant_scheme_name, require_cstr, val_err, write_cstr_buf,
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
