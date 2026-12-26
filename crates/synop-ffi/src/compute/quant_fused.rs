use core::ptr::NonNull;
use synop_compute::{
    dequantize_gguf_blocks as rust_dequantize_gguf_blocks,
    fp8_scaled_linear as rust_fp8_scaled_linear,
    fused_residual_rmsnorm as rust_fused_residual_rmsnorm,
    fused_silu_mul as rust_fused_silu_mul,
    pack_gguf_q4_k as rust_pack_gguf_q4_k,
    pack_gguf_q8_0 as rust_pack_gguf_q8_0,
    pack_group_int4_weights as rust_pack_group_int4_weights,
    pack_group_int4_weights_symmetric as rust_pack_group_int4_weights_symmetric,
    quantize_weight_to_fp8_e4m3 as rust_quantize_weight_to_fp8_e4m3,
    quantized_linear_gguf as rust_quantized_linear_gguf,
    quantized_linear_group_int4 as rust_quantized_linear_group_int4,
};
use synop_dtype::QuantScheme;
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    FfiResult, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard,
    map_compute_err, require_non_null, require_non_null_mut,
};

use super::types::optional_tensor;

pub const SYNOP_GGUF_SCHEME_Q4_0: u32 = 0;
pub const SYNOP_GGUF_SCHEME_Q8_0: u32 = 1;
pub const SYNOP_GGUF_SCHEME_Q4_K: u32 = 2;
pub const SYNOP_GGUF_SCHEME_Q6_K: u32 = 3;

#[inline]
fn decode_gguf_scheme(scheme_tag: u32) -> FfiResult<QuantScheme> {
    match scheme_tag {
        SYNOP_GGUF_SCHEME_Q4_0 => Ok(QuantScheme::GgufQ4_0),
        SYNOP_GGUF_SCHEME_Q8_0 => Ok(QuantScheme::GgufQ8_0),
        SYNOP_GGUF_SCHEME_Q4_K => Ok(QuantScheme::GgufQ4_K),
        SYNOP_GGUF_SCHEME_Q6_K => Ok(QuantScheme::GgufQ6_K),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown GGUF scheme_tag {other} (expected 0=Q4_0, 1=Q8_0, 2=Q4_K, 3=Q6_K)"),
        )),
    }
}

// ============================================================================
// 10f. FP8 Quantization/Linear, Fused Decode Micro-Ops & GGUF / Group-INT4
// ============================================================================

/// Quantizes a 2D weight matrix `[N, K]` to `F8E4M3FN` plus per-tensor `[1]` or per-channel `[N]`
/// `F32` scales.
#[no_mangle]
pub extern "C" fn synop_compute_quantize_fp8_e4m3(
    w: *const SynopTensorHandle,
    per_channel: bool,
    out_w_fp8: *mut *mut SynopTensorHandle,
    out_scale: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hw = require_non_null(w, "w")?;
        if !out_w_fp8.is_null() && out_w_fp8 == out_scale {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "quantize_fp8_e4m3: out_w_fp8 and out_scale must not alias".to_string(),
            ));
        }
        let w_slot = require_non_null_mut(out_w_fp8, "out_w_fp8")?;
        let s_slot = require_non_null_mut(out_scale, "out_scale")?;
        let ctx = cpu_ctx()?;
        let (w_fp8, scale) =
            rust_quantize_weight_to_fp8_e4m3(&ctx, hw.as_dense(), per_channel)
                .map_err(map_compute_err)?;
        *w_slot = SynopTensorHandle::into_raw(w_fp8);
        *s_slot = SynopTensorHandle::into_raw(scale);
        Ok(())
    })
}

/// FP8 (`E4M3FN` or `E5M2`) scaled linear: `y = x @ (w_scale * dequant(w_fp8))^T (+ bias)`.
/// `bias` is optional and may be `NULL`.
#[no_mangle]
pub extern "C" fn synop_compute_fp8_scaled_linear(
    x: *const SynopTensorHandle,
    w_fp8: *const SynopTensorHandle,
    w_scale: *const SynopTensorHandle,
    is_e5m2: bool,
    bias: *const SynopTensorHandle,
    out: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hw = require_non_null(w_fp8, "w_fp8")?;
        let hs = require_non_null(w_scale, "w_scale")?;
        let out_slot = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let y = rust_fp8_scaled_linear(
            &ctx,
            hx.as_dense(),
            hw.as_dense(),
            hs.as_dense(),
            is_e5m2,
            optional_tensor(bias),
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

/// Fused Residual Add + RMSNorm: returns `(residual + delta, rmsnorm(residual + delta, weight, eps))`.
#[no_mangle]
pub extern "C" fn synop_compute_fused_residual_rmsnorm(
    residual: *const SynopTensorHandle,
    delta: *const SynopTensorHandle,
    weight: *const SynopTensorHandle,
    eps: f32,
    out_residual: *mut *mut SynopTensorHandle,
    out_normed: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hr = require_non_null(residual, "residual")?;
        let hd = require_non_null(delta, "delta")?;
        let hw = require_non_null(weight, "weight")?;
        if !out_residual.is_null() && out_residual == out_normed {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "fused_residual_rmsnorm: out_residual and out_normed must not alias".to_string(),
            ));
        }
        let r_slot = require_non_null_mut(out_residual, "out_residual")?;
        let n_slot = require_non_null_mut(out_normed, "out_normed")?;
        if !eps.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("fused_residual_rmsnorm: non-finite eps {eps}"),
            ));
        }
        if eps < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("fused_residual_rmsnorm: eps must be >= 0, got {eps}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let (new_res, normed) =
            rust_fused_residual_rmsnorm(&ctx, hr.as_dense(), hd.as_dense(), hw.as_dense(), eps)
                .map_err(map_compute_err)?;
        *r_slot = SynopTensorHandle::into_raw(new_res);
        *n_slot = SynopTensorHandle::into_raw(normed);
        Ok(())
    })
}

/// Fused SiLU-Mul (`silu(gate) * up`).
#[no_mangle]
pub extern "C" fn synop_compute_fused_silu_mul(
    gate: *const SynopTensorHandle,
    up: *const SynopTensorHandle,
    out: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hg = require_non_null(gate, "gate")?;
        let hu = require_non_null(up, "up")?;
        let out_slot = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let y = rust_fused_silu_mul(&ctx, hg.as_dense(), hu.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q4_K` super-blocks (`U8`).
#[no_mangle]
pub extern "C" fn synop_compute_gguf_pack_q4_k(
    w: *const SynopTensorHandle,
    out_raw: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_raw, "out_raw")?;
        let ctx = cpu_ctx()?;
        let raw = rust_pack_gguf_q4_k(&ctx, hw.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(raw);
        Ok(())
    })
}

/// Packs 2D `[out_features, in_features]` weights into GGUF `Q8_0` blocks (`U8`).
#[no_mangle]
pub extern "C" fn synop_compute_gguf_pack_q8_0(
    w: *const SynopTensorHandle,
    out_raw: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hw = require_non_null(w, "w")?;
        let out_slot = require_non_null_mut(out_raw, "out_raw")?;
        let ctx = cpu_ctx()?;
        let raw = rust_pack_gguf_q8_0(&ctx, hw.as_dense()).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(raw);
        Ok(())
    })
}

/// GGUF weight-only block quantized linear (`scheme_tag`: `0=Q4_0`, `1=Q8_0`, `2=Q4_K`, `3=Q6_K`).
/// `bias` is optional and may be `NULL`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_gguf_linear(
    x: *const SynopTensorHandle,
    raw_blocks: *const SynopTensorHandle,
    out_features: usize,
    in_features: usize,
    scheme_tag: u32,
    bias: *const SynopTensorHandle,
    out: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hraw = require_non_null(raw_blocks, "raw_blocks")?;
        let out_slot = require_non_null_mut(out, "out")?;
        let scheme = decode_gguf_scheme(scheme_tag)?;
        let ctx = cpu_ctx()?;
        let y = rust_quantized_linear_gguf(
            &ctx,
            hx.as_dense(),
            hraw.as_dense(),
            out_features,
            in_features,
            scheme,
            optional_tensor(bias),
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

/// Packs 2D `[out_features, in_features]` weights into canonical N-major Group-INT4 tensors.
/// When `symmetric == true`, `out_qzeros` may be `NULL` (if non-null, `*out_qzeros` is set to `NULL`).
/// When `symmetric == false`, `out_qzeros` must be non-null and receives the packed `U32` zero-points.
#[no_mangle]
pub extern "C" fn synop_compute_group_int4_pack(
    w: *const SynopTensorHandle,
    group_size: usize,
    symmetric: bool,
    out_qweight: *mut *mut SynopTensorHandle,
    out_scales: *mut *mut SynopTensorHandle,
    out_qzeros: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hw = require_non_null(w, "w")?;
        if !out_qweight.is_null() && out_qweight == out_scales {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "group_int4_pack: out_qweight and out_scales must not alias".to_string(),
            ));
        }
        if !out_qzeros.is_null() && (out_qzeros == out_qweight || out_qzeros == out_scales) {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "group_int4_pack: out_qzeros must not alias out_qweight or out_scales".to_string(),
            ));
        }
        let qw_slot = require_non_null_mut(out_qweight, "out_qweight")?;
        let sc_slot = require_non_null_mut(out_scales, "out_scales")?;
        let ctx = cpu_ctx()?;
        if symmetric {
            let (qw, sc) = rust_pack_group_int4_weights_symmetric(&ctx, hw.as_dense(), group_size)
                .map_err(map_compute_err)?;
            *qw_slot = SynopTensorHandle::into_raw(qw);
            *sc_slot = SynopTensorHandle::into_raw(sc);
            if let Some(qz_nn) = NonNull::new(out_qzeros) {
                // SAFETY: `qz_nn` is non-null, distinct from `out_qweight`/`out_scales`, and writable.
                unsafe {
                    *qz_nn.as_ptr() = core::ptr::null_mut();
                }
            }
        } else {
            let qz_slot = require_non_null_mut(out_qzeros, "out_qzeros")?;
            let (qw, sc, qz) = rust_pack_group_int4_weights(&ctx, hw.as_dense(), group_size)
                .map_err(map_compute_err)?;
            *qw_slot = SynopTensorHandle::into_raw(qw);
            *sc_slot = SynopTensorHandle::into_raw(sc);
            *qz_slot = SynopTensorHandle::into_raw(qz);
        }
        Ok(())
    })
}

/// Fused Group-INT4 dequant-linear (`qzeros` and `bias` are optional and may be `NULL`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_compute_group_int4_linear(
    x: *const SynopTensorHandle,
    qweight: *const SynopTensorHandle,
    scales: *const SynopTensorHandle,
    qzeros: *const SynopTensorHandle,
    group_size: usize,
    bias: *const SynopTensorHandle,
    out: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let hqw = require_non_null(qweight, "qweight")?;
        let hsc = require_non_null(scales, "scales")?;
        let out_slot = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let y = rust_quantized_linear_group_int4(
            &ctx,
            hx.as_dense(),
            hqw.as_dense(),
            hsc.as_dense(),
            optional_tensor(qzeros),
            group_size,
            optional_tensor(bias),
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

/// Dequantizes GGUF wire-format `U8` blocks (`scheme_tag`: `0=Q4_0`, `1=Q8_0`, `2=Q4_K`, `3=Q6_K`)
/// into a dense `[out_features, in_features]` `F32` tensor.
#[no_mangle]
pub extern "C" fn synop_compute_gguf_dequantize(
    raw_blocks: *const SynopTensorHandle,
    out_features: usize,
    in_features: usize,
    scheme_tag: u32,
    out_f32: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hraw = require_non_null(raw_blocks, "raw_blocks")?;
        let out_slot = require_non_null_mut(out_f32, "out_f32")?;
        let scheme = decode_gguf_scheme(scheme_tag)?;
        let ctx = cpu_ctx()?;
        let f32_t = rust_dequantize_gguf_blocks(
            &ctx,
            hraw.as_dense(),
            out_features,
            in_features,
            scheme,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(f32_t);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::{SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SYNOP_OK};
    use crate::{synop_tensor_copy_f32, synop_tensor_free, synop_tensor_from_f32_finite};
    use core::ptr;

    #[test]
    fn fp8_fused_gguf_and_group_int4_roundtrip_and_null_rejection() {
        let mut out: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_fused_silu_mul(ptr::null(), ptr::null(), &mut out),
            SYNOP_ERR_NULL_POINTER
        );
        assert_eq!(
            synop_compute_gguf_dequantize(ptr::null(), 2, 32, SYNOP_GGUF_SCHEME_Q8_0, &mut out),
            SYNOP_ERR_NULL_POINTER
        );

        let w_dims = [2i64, 256];
        let w_data: Vec<f32> = (0..512).map(|i| ((i % 37) as f32 - 18.0) * 0.05).collect();
        let mut w: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_tensor_from_f32_finite(w_data.as_ptr(), w_data.len(), w_dims.as_ptr(), 2, &mut w),
            SYNOP_OK
        );

        let x_dims = [2i64, 256];
        let x_data: Vec<f32> = (0..512).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
        let mut x: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_tensor_from_f32_finite(x_data.as_ptr(), x_data.len(), x_dims.as_ptr(), 2, &mut x),
            SYNOP_OK
        );

        // FP8 E4M3 quantize + scaled linear
        let mut w_fp8: *mut SynopTensorHandle = ptr::null_mut();
        let mut w_sc: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_quantize_fp8_e4m3(w, true, &mut w_fp8, &mut w_sc),
            SYNOP_OK
        );
        let mut y_fp8: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_fp8_scaled_linear(x, w_fp8, w_sc, false, ptr::null(), &mut y_fp8),
            SYNOP_OK
        );
        let mut y_fp8_vec = [0.0f32; 4];
        assert_eq!(synop_tensor_copy_f32(y_fp8, y_fp8_vec.as_mut_ptr(), 4), SYNOP_OK);
        assert!(y_fp8_vec.iter().all(|v| v.is_finite()));

        // GGUF Q4_K & Q8_0 pack + dequantize + linear
        let mut raw_q4k: *mut SynopTensorHandle = ptr::null_mut();
        let mut raw_q80: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(synop_compute_gguf_pack_q4_k(w, &mut raw_q4k), SYNOP_OK);
        assert_eq!(synop_compute_gguf_pack_q8_0(w, &mut raw_q80), SYNOP_OK);
        let mut dq_q80: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_gguf_dequantize(raw_q80, 2, 256, SYNOP_GGUF_SCHEME_Q8_0, &mut dq_q80),
            SYNOP_OK
        );
        assert_eq!(
            synop_compute_gguf_dequantize(raw_q80, 2, 256, 99, &mut out),
            SYNOP_ERR_INVALID_ARG
        );
        let mut y_q4k: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_gguf_linear(x, raw_q4k, 2, 256, SYNOP_GGUF_SCHEME_Q4_K, ptr::null(), &mut y_q4k),
            SYNOP_OK
        );

        // Group-INT4 pack (asymmetric + symmetric) + linear
        let mut qw: *mut SynopTensorHandle = ptr::null_mut();
        let mut sc: *mut SynopTensorHandle = ptr::null_mut();
        let mut qz: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_group_int4_pack(w, 64, false, &mut qw, &mut sc, &mut qz),
            SYNOP_OK
        );
        let mut y_int4: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_group_int4_linear(x, qw, sc, qz, 64, ptr::null(), &mut y_int4),
            SYNOP_OK
        );

        let mut qw_sym: *mut SynopTensorHandle = ptr::null_mut();
        let mut sc_sym: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_group_int4_pack(w, 64, true, &mut qw_sym, &mut sc_sym, ptr::null_mut()),
            SYNOP_OK
        );
        let mut y_int4_sym: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_group_int4_linear(x, qw_sym, sc_sym, ptr::null(), 64, ptr::null(), &mut y_int4_sym),
            SYNOP_OK
        );

        // Fused residual RMSNorm + SiLU-Mul
        let ones_dims = [256i64];
        let ones = vec![1.0f32; 256];
        let mut gamma: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_tensor_from_f32_finite(ones.as_ptr(), ones.len(), ones_dims.as_ptr(), 1, &mut gamma),
            SYNOP_OK
        );
        let mut new_res: *mut SynopTensorHandle = ptr::null_mut();
        let mut normed: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(
            synop_compute_fused_residual_rmsnorm(x, w, gamma, 1e-6, &mut new_res, &mut normed),
            SYNOP_OK
        );
        let mut silu_out: *mut SynopTensorHandle = ptr::null_mut();
        assert_eq!(synop_compute_fused_silu_mul(x, w, &mut silu_out), SYNOP_OK);

        for h in [
            w, x, w_fp8, w_sc, y_fp8, raw_q4k, raw_q80, dq_q80, y_q4k, qw, sc, qz, y_int4,
            qw_sym, sc_sym, y_int4_sym, gamma, new_res, normed, silu_out,
        ] {
            synop_tensor_free(h);
        }
    }
}
