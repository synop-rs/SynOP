use core::ffi::c_char;
use core::ptr::NonNull;

use synop_dtype::{
    AmaxComputeAlgo, BitPackedSliceCodec, BitPackedWord, DelayedAmaxCalculator, FiniteF32,
    FiniteF64, Philox4x32, RoundingMode, SurrogateEvaluator, SurrogateKind, SurrogateParams,
    cast_dense_bytes as rust_cast_dense_bytes, decode_fp4_e2m1_x2 as rust_decode_fp4_e2m1_x2,
    encode_fp4_e2m1_x2 as rust_encode_fp4_e2m1_x2,
    read_dense_elem_c128 as rust_read_dense_elem_c128,
    write_dense_elem_c128 as rust_write_dense_elem_c128,
};

use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, require_non_null_mut,
    require_slice, require_slice_mut,
};

use super::types::{
    SynopComplex128Pair, SynopNvfp4TwoLevelScales, optional_cstr, parse_dtype, require_cstr,
    val_err,
};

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
