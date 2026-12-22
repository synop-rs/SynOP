use crate::ir::{TranslateError, TranslateResult};

// ============================================================================
// Exact Tensor Layout Algebra (Overflow-Checked & Length-Validated)
// ============================================================================

pub(super) fn checked_mul2(a: usize, b: usize, ctx: &str) -> TranslateResult<usize> {
    a.checked_mul(b).ok_or_else(|| {
        TranslateError::InvalidArgument(format!("{ctx}: shape product overflows usize ({a} * {b})"))
    })
}

fn checked_mul3(a: usize, b: usize, c: usize, ctx: &str) -> TranslateResult<usize> {
    checked_mul2(a, b, ctx).and_then(|ab| checked_mul2(ab, c, ctx))
}

fn checked_mul4(a: usize, b: usize, c: usize, d: usize, ctx: &str) -> TranslateResult<usize> {
    checked_mul2(a, b, ctx)
        .and_then(|ab| checked_mul2(ab, c, ctx))
        .and_then(|abc| checked_mul2(abc, d, ctx))
}

/// Exact 2D transpose `[rows, cols] -> [cols, rows]`.
pub fn transpose_2d_f32(src: &[f32], rows: usize, cols: usize) -> TranslateResult<Vec<f32>> {
    let total = checked_mul2(rows, cols, "transpose_2d_f32")?;
    if src.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "transpose_2d_f32 length mismatch: expected {rows}*{cols}={total}, got {}",
            src.len()
        )));
    }
    let mut dst = vec![0.0f32; total];
    for r in 0..rows {
        let row_base = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[row_base + c];
        }
    }
    Ok(dst)
}

/// Exact 4D Conv2d kernel transposition `[O, I, kH, kW] -> [kH, kW, I, O]`.
pub fn transpose_oihw_to_hwio_f32(
    src: &[f32],
    o: usize,
    i: usize,
    kh: usize,
    kw: usize,
) -> TranslateResult<Vec<f32>> {
    let total = checked_mul4(o, i, kh, kw, "transpose_oihw_to_hwio_f32")?;
    if src.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "transpose_oihw_to_hwio_f32 length mismatch: expected {o}*{i}*{kh}*{kw}={total}, got {}",
            src.len()
        )));
    }
    let mut dst = vec![0.0f32; total];
    for oo in 0..o {
        for ii in 0..i {
            for h in 0..kh {
                for w in 0..kw {
                    let src_idx = ((oo * i + ii) * kh + h) * kw + w;
                    let dst_idx = ((h * kw + w) * i + ii) * o + oo;
                    dst[dst_idx] = src[src_idx];
                }
            }
        }
    }
    Ok(dst)
}

/// Exact 4D Conv2d kernel transposition `[kH, kW, I, O] -> [O, I, kH, kW]`.
pub fn transpose_hwio_to_oihw_f32(
    src: &[f32],
    kh: usize,
    kw: usize,
    i: usize,
    o: usize,
) -> TranslateResult<Vec<f32>> {
    let total = checked_mul4(kh, kw, i, o, "transpose_hwio_to_oihw_f32")?;
    if src.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "transpose_hwio_to_oihw_f32 length mismatch: expected {kh}*{kw}*{i}*{o}={total}, got {}",
            src.len()
        )));
    }
    let mut dst = vec![0.0f32; total];
    for h in 0..kh {
        for w in 0..kw {
            for ii in 0..i {
                for oo in 0..o {
                    let src_idx = ((h * kw + w) * i + ii) * o + oo;
                    let dst_idx = ((oo * i + ii) * kh + h) * kw + w;
                    dst[dst_idx] = src[src_idx];
                }
            }
        }
    }
    Ok(dst)
}

/// Splits a fused QKV projection `[q_dim + k_dim + v_dim, in_dim]` into `(Q, K, V)`.
pub fn split_fused_qkv_f32(
    fused: &[f32],
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    in_dim: usize,
) -> TranslateResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let q_len = checked_mul2(q_dim, in_dim, "split_fused_qkv_f32(q)")?;
    let k_len = checked_mul2(k_dim, in_dim, "split_fused_qkv_f32(k)")?;
    let v_len = checked_mul2(v_dim, in_dim, "split_fused_qkv_f32(v)")?;
    let qk_len = q_len.checked_add(k_len).ok_or_else(|| {
        TranslateError::InvalidArgument("split_fused_qkv_f32: q_len + k_len overflows usize".to_owned())
    })?;
    let total = qk_len.checked_add(v_len).ok_or_else(|| {
        TranslateError::InvalidArgument("split_fused_qkv_f32: total length overflows usize".to_owned())
    })?;
    if fused.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "split_fused_qkv_f32 length mismatch: expected ({q_dim}+{k_dim}+{v_dim})*{in_dim}={total}, got {}",
            fused.len()
        )));
    }
    let q = fused[0..q_len].to_vec();
    let k = fused[q_len..qk_len].to_vec();
    let v = fused[qk_len..total].to_vec();
    Ok((q, k, v))
}

/// Fuses separate `(Q, K, V)` projections into a single `[q_dim + k_dim + v_dim, in_dim]` tensor.
pub fn fuse_qkv_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    in_dim: usize,
) -> TranslateResult<Vec<f32>> {
    let q_len = checked_mul2(q_dim, in_dim, "fuse_qkv_f32(q)")?;
    let k_len = checked_mul2(k_dim, in_dim, "fuse_qkv_f32(k)")?;
    let v_len = checked_mul2(v_dim, in_dim, "fuse_qkv_f32(v)")?;
    if q.len() != q_len {
        return Err(TranslateError::WeightMismatch(format!(
            "fuse_qkv_f32 Q length mismatch: expected {q_len}, got {}",
            q.len()
        )));
    }
    if k.len() != k_len {
        return Err(TranslateError::WeightMismatch(format!(
            "fuse_qkv_f32 K length mismatch: expected {k_len}, got {}",
            k.len()
        )));
    }
    if v.len() != v_len {
        return Err(TranslateError::WeightMismatch(format!(
            "fuse_qkv_f32 V length mismatch: expected {v_len}, got {}",
            v.len()
        )));
    }
    let total = q_len
        .checked_add(k_len)
        .and_then(|s| s.checked_add(v_len))
        .ok_or_else(|| {
            TranslateError::InvalidArgument("fuse_qkv_f32: total length overflows usize".to_owned())
        })?;
    let mut fused = Vec::with_capacity(total);
    fused.extend_from_slice(q);
    fused.extend_from_slice(k);
    fused.extend_from_slice(v);
    Ok(fused)
}

/// Permutes Q/K projection weights `[num_heads * head_dim, in_dim]` from interleaved RoPE
/// `(re_0, im_0, re_1, im_1, ...)` into split-half RoPE `(re_0..re_{d/2-1}, im_0..im_{d/2-1})`.
pub fn rope_interleaved_to_half_f32(
    w: &[f32],
    num_heads: usize,
    head_dim: usize,
    in_dim: usize,
) -> TranslateResult<Vec<f32>> {
    if head_dim % 2 != 0 {
        return Err(TranslateError::InvalidArgument(format!(
            "rope_interleaved_to_half_f32 requires even head_dim, got {head_dim}"
        )));
    }
    let total = checked_mul3(num_heads, head_dim, in_dim, "rope_interleaved_to_half_f32")?;
    if w.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "rope_interleaved_to_half_f32 length mismatch: expected {num_heads}*{head_dim}*{in_dim}={total}, got {}",
            w.len()
        )));
    }
    let half = head_dim / 2;
    let mut dst = vec![0.0f32; total];
    for h in 0..num_heads {
        let head_row_base = h * head_dim;
        for p in 0..half {
            let src_even_start = (head_row_base + 2 * p) * in_dim;
            let src_odd_start = (head_row_base + 2 * p + 1) * in_dim;
            let dst_even_start = (head_row_base + p) * in_dim;
            let dst_odd_start = (head_row_base + half + p) * in_dim;
            dst[dst_even_start..dst_even_start + in_dim]
                .copy_from_slice(&w[src_even_start..src_even_start + in_dim]);
            dst[dst_odd_start..dst_odd_start + in_dim]
                .copy_from_slice(&w[src_odd_start..src_odd_start + in_dim]);
        }
    }
    Ok(dst)
}

/// Permutes Q/K projection weights `[num_heads * head_dim, in_dim]` from split-half RoPE
/// `(re_0..re_{d/2-1}, im_0..im_{d/2-1})` into interleaved RoPE `(re_0, im_0, re_1, im_1, ...)`.
pub fn rope_half_to_interleaved_f32(
    w: &[f32],
    num_heads: usize,
    head_dim: usize,
    in_dim: usize,
) -> TranslateResult<Vec<f32>> {
    if head_dim % 2 != 0 {
        return Err(TranslateError::InvalidArgument(format!(
            "rope_half_to_interleaved_f32 requires even head_dim, got {head_dim}"
        )));
    }
    let total = checked_mul3(num_heads, head_dim, in_dim, "rope_half_to_interleaved_f32")?;
    if w.len() != total {
        return Err(TranslateError::WeightMismatch(format!(
            "rope_half_to_interleaved_f32 length mismatch: expected {num_heads}*{head_dim}*{in_dim}={total}, got {}",
            w.len()
        )));
    }
    let half = head_dim / 2;
    let mut dst = vec![0.0f32; total];
    for h in 0..num_heads {
        let head_row_base = h * head_dim;
        for p in 0..half {
            let src_even_start = (head_row_base + p) * in_dim;
            let src_odd_start = (head_row_base + half + p) * in_dim;
            let dst_even_start = (head_row_base + 2 * p) * in_dim;
            let dst_odd_start = (head_row_base + 2 * p + 1) * in_dim;
            dst[dst_even_start..dst_even_start + in_dim]
                .copy_from_slice(&w[src_even_start..src_even_start + in_dim]);
            dst[dst_odd_start..dst_odd_start + in_dim]
                .copy_from_slice(&w[src_odd_start..src_odd_start + in_dim]);
        }
    }
    Ok(dst)
}
