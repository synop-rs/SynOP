//! Multi-core safe-Rust (`#[forbid(unsafe_code)]`) CPU kernels for unified quantized block
//! linear layers: GGUF (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) and canonical Group-INT4.

use synop_dtype::{
    bf16_bits_to_f32_fast, f16_bits_to_f32_fast, f32_to_bf16_rne_fast, f32_to_f16_rne_fast,
    GgufScaleUnpacker, ScalarDType,
};

use crate::kernels::cpu_pool::{cpu_parallel_rows_mut, cpu_parallel_slice_mut};
use crate::quant_linear_ops::GgufQuantFormat;
use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

#[inline(always)]
fn read_le_f16(bytes: &[u8], off: usize) -> f32 {
    f16_bits_to_f32_fast(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
}

/// Decodes a host-resident `F32` / `BF16` / `F16` tensor into an `f32` vector once outside the inner loop.
fn decode_host_to_f32(t: &DenseTensor) -> ComputeResult<Vec<f32>> {
    match t.dtype() {
        ScalarDType::F32 => Ok(t.as_host_f32()?.to_vec()),
        ScalarDType::BF16 => {
            let bytes = t.as_host_bytes()?;
            let mut out = vec![0.0f32; t.numel()];
            for (c, dst) in bytes.chunks_exact(2).zip(out.iter_mut()) {
                *dst = bf16_bits_to_f32_fast(u16::from_ne_bytes([c[0], c[1]]));
            }
            Ok(out)
        }
        ScalarDType::F16 => {
            let bytes = t.as_host_bytes()?;
            let mut out = vec![0.0f32; t.numel()];
            for (c, dst) in bytes.chunks_exact(2).zip(out.iter_mut()) {
                *dst = f16_bits_to_f32_fast(u16::from_ne_bytes([c[0], c[1]]));
            }
            Ok(out)
        }
        _ => Err(ComputeError::InvalidArgument(
            "CPU quantized linear expects F32, BF16, or F16 activations/scales/bias",
        )),
    }
}

#[inline(always)]
fn dot_row_q4_0(row_bytes: &[u8], x_row: &[f32], blocks_per_row: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..blocks_per_row {
        let bp = &row_bytes[b * 18..(b + 1) * 18];
        let d = read_le_f16(bp, 0);
        let xp = &x_row[b * 32..(b + 1) * 32];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for j in 0..16 {
            let byte = bp[2 + j];
            let q0 = ((byte & 0x0F) as i32 - 8) as f32;
            let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
            s0 += q0 * xp[j];
            s1 += q1 * xp[j + 16];
        }
        acc += d * (s0 + s1);
    }
    acc
}

#[inline(always)]
fn dot_row_q8_0(row_bytes: &[u8], x_row: &[f32], blocks_per_row: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..blocks_per_row {
        let bp = &row_bytes[b * 34..(b + 1) * 34];
        let d = read_le_f16(bp, 0);
        let xp = &x_row[b * 32..(b + 1) * 32];
        let mut local = 0.0f32;
        for i in 0..32 {
            local += (bp[2 + i] as i8 as f32) * xp[i];
        }
        acc += d * local;
    }
    acc
}

#[inline(always)]
fn dot_row_q4_k(row_bytes: &[u8], x_row: &[f32], blocks_per_row: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..blocks_per_row {
        let bp = &row_bytes[b * 144..(b + 1) * 144];
        let d = read_le_f16(bp, 0);
        let dmin = read_le_f16(bp, 2);
        let packed_sc: &[u8; 12] = bp[4..16].try_into().expect("12-byte Q4_K scales");
        let (sc, mn) = GgufScaleUnpacker::unpack_k4_all(packed_sc);
        let qs = &bp[16..144];
        let xp = &x_row[b * 256..(b + 1) * 256];

        for g in 0..4 {
            let d0 = d * (sc[g * 2] as f32);
            let m0 = dmin * (mn[g * 2] as f32);
            let d1 = d * (sc[g * 2 + 1] as f32);
            let m1 = dmin * (mn[g * 2 + 1] as f32);
            let q_slice = &qs[g * 32..(g + 1) * 32];
            let x0 = &xp[g * 64..g * 64 + 32];
            let x1 = &xp[g * 64 + 32..g * 64 + 64];
            let (mut qd0, mut sr0, mut qd1, mut sr1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for l in 0..32 {
                let q = q_slice[l];
                let xv0 = x0[l];
                let xv1 = x1[l];
                qd0 += ((q & 0x0F) as f32) * xv0;
                sr0 += xv0;
                qd1 += (((q >> 4) & 0x0F) as f32) * xv1;
                sr1 += xv1;
            }
            acc += (d0 * qd0 - m0 * sr0) + (d1 * qd1 - m1 * sr1);
        }
    }
    acc
}

#[inline(always)]
fn dot_row_q6_k(row_bytes: &[u8], x_row: &[f32], blocks_per_row: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..blocks_per_row {
        let bp = &row_bytes[b * 210..(b + 1) * 210];
        let d = read_le_f16(bp, 208);
        let xp = &x_row[b * 256..(b + 1) * 256];
        let mut blk_sum = 0.0f32;
        for half in 0..2 {
            let y_base = half * 128;
            let ql_base = half * 64;
            let qh_base = 128 + half * 32;
            let sc_base = 192 + half * 8;
            for is in 0..2 {
                let l_start = is * 16;
                let s0 = bp[sc_base + is] as i8 as f32;
                let s1 = bp[sc_base + is + 2] as i8 as f32;
                let s2 = bp[sc_base + is + 4] as i8 as f32;
                let s3 = bp[sc_base + is + 6] as i8 as f32;
                let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for k in 0..16 {
                    let l = l_start + k;
                    let ql0 = bp[ql_base + l];
                    let ql1 = bp[ql_base + 32 + l];
                    let qh = bp[qh_base + l];
                    let q1 = (((ql0 & 0x0F) | ((qh & 0x03) << 4)) as i32 - 32) as f32;
                    let q2 = (((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4)) as i32 - 32) as f32;
                    let q3 = ((((ql0 >> 4) & 0x0F) | (((qh >> 4) & 0x03) << 4)) as i32 - 32) as f32;
                    let q4 = ((((ql1 >> 4) & 0x0F) | (((qh >> 6) & 0x03) << 4)) as i32 - 32) as f32;
                    a0 += q1 * xp[y_base + l];
                    a1 += q2 * xp[y_base + l + 32];
                    a2 += q3 * xp[y_base + l + 64];
                    a3 += q4 * xp[y_base + l + 96];
                }
                blk_sum += s0 * a0 + s1 * a1 + s2 * a2 + s3 * a3;
            }
        }
        acc += d * blk_sum;
    }
    acc
}

/// Multi-core CPU unified GGUF quantized linear (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`).
#[allow(clippy::too_many_arguments)]
pub fn cpu_quantized_linear_gguf(
    x: &DenseTensor,
    raw_blocks_u8: &DenseTensor,
    out_features: usize,
    in_features: usize,
    fmt: GgufQuantFormat,
    bias: Option<&DenseTensor>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let m_rows = x.numel() / in_features;
    if m_rows == 0 || out_features == 0 {
        return Ok(());
    }
    let blocks_per_row = in_features / fmt.block_elems();
    let row_bytes_len = blocks_per_row * fmt.block_bytes();
    let w_raw = raw_blocks_u8.as_host_bytes()?;

    let x_owned: Option<Vec<f32>> = if x.dtype() == ScalarDType::F32 {
        None
    } else {
        Some(decode_host_to_f32(x)?)
    };
    let x_f32: &[f32] = match x_owned.as_deref() {
        Some(v) => v,
        None => x.as_host_f32()?,
    };
    let bias_owned: Option<Vec<f32>> = match bias {
        Some(b) if b.dtype() != ScalarDType::F32 => Some(decode_host_to_f32(b)?),
        _ => None,
    };
    let bias_f32: Option<&[f32]> = match (bias, bias_owned.as_deref()) {
        (Some(_), Some(v)) => Some(v),
        (Some(b), None) => Some(b.as_host_f32()?),
        (None, _) => None,
    };

    let compute_elem = |idx: usize| -> f32 {
        let m = idx / out_features;
        let n = idx - m * out_features;
        let x_row = &x_f32[m * in_features..(m + 1) * in_features];
        let w_row = &w_raw[n * row_bytes_len..(n + 1) * row_bytes_len];
        let mut val = match fmt {
            GgufQuantFormat::Q4_0 => dot_row_q4_0(w_row, x_row, blocks_per_row),
            GgufQuantFormat::Q8_0 => dot_row_q8_0(w_row, x_row, blocks_per_row),
            GgufQuantFormat::Q4_K => dot_row_q4_k(w_row, x_row, blocks_per_row),
            GgufQuantFormat::Q6_K => dot_row_q6_k(w_row, x_row, blocks_per_row),
        };
        if let Some(b) = bias_f32 {
            val += b[n];
        }
        val
    };

    let total = m_rows * out_features;
    let grain = (total / 16).clamp(1, 32);
    match out.dtype() {
        ScalarDType::F32 => {
            let ys = out.as_host_f32_mut()?;
            cpu_parallel_slice_mut(&mut ys[..total], grain, |start, dst| {
                for (offset, slot) in dst.iter_mut().enumerate() {
                    *slot = compute_elem(start + offset);
                }
            });
        }
        ScalarDType::BF16 => {
            let yb = out.as_host_bytes_mut()?;
            cpu_parallel_rows_mut(&mut yb[..total * 2], 2, grain, |start, dst| {
                for (offset, pair) in dst.chunks_exact_mut(2).enumerate() {
                    let bits = f32_to_bf16_rne_fast(compute_elem(start + offset));
                    pair.copy_from_slice(&bits.to_ne_bytes());
                }
            });
        }
        ScalarDType::F16 => {
            let yb = out.as_host_bytes_mut()?;
            cpu_parallel_rows_mut(&mut yb[..total * 2], 2, grain, |start, dst| {
                for (offset, pair) in dst.chunks_exact_mut(2).enumerate() {
                    let bits = f32_to_f16_rne_fast(compute_elem(start + offset));
                    pair.copy_from_slice(&bits.to_ne_bytes());
                }
            });
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "cpu_quantized_linear_gguf output dtype must be F32, BF16, or F16",
            ));
        }
    }
    Ok(())
}

/// Multi-core CPU canonical N-major Group-INT4 fused dequant-linear.
#[allow(clippy::too_many_arguments)]
pub fn cpu_quantized_linear_group_int4(
    x: &DenseTensor,
    qweight_u32: &DenseTensor,
    scales: &DenseTensor,
    qzeros_u32: Option<&DenseTensor>,
    group_size: usize,
    bias: Option<&DenseTensor>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let out_features = qweight_u32.dims()[0];
    let words_per_row = qweight_u32.dims()[1];
    let in_features = words_per_row * 8;
    let m_rows = x.numel() / in_features;
    if m_rows == 0 || out_features == 0 {
        return Ok(());
    }
    let num_groups = in_features / group_size;
    let qz_words = num_groups.div_ceil(8);
    let words_per_group = group_size / 8;

    let qw = qweight_u32.as_host_u32()?;
    let qz = match qzeros_u32 {
        Some(t) => Some(t.as_host_u32()?),
        None => None,
    };

    let x_owned: Option<Vec<f32>> = if x.dtype() == ScalarDType::F32 {
        None
    } else {
        Some(decode_host_to_f32(x)?)
    };
    let x_f32: &[f32] = match x_owned.as_deref() {
        Some(v) => v,
        None => x.as_host_f32()?,
    };

    let sc_owned: Option<Vec<f32>> = if scales.dtype() == ScalarDType::F32 {
        None
    } else {
        Some(decode_host_to_f32(scales)?)
    };
    let sc_f32: &[f32] = match sc_owned.as_deref() {
        Some(v) => v,
        None => scales.as_host_f32()?,
    };

    let bias_owned: Option<Vec<f32>> = match bias {
        Some(b) if b.dtype() != ScalarDType::F32 => Some(decode_host_to_f32(b)?),
        _ => None,
    };
    let bias_f32: Option<&[f32]> = match (bias, bias_owned.as_deref()) {
        (Some(_), Some(v)) => Some(v),
        (Some(b), None) => Some(b.as_host_f32()?),
        (None, _) => None,
    };

    let compute_elem = |idx: usize| -> f32 {
        let m = idx / out_features;
        let n = idx - m * out_features;
        let x_row = &x_f32[m * in_features..(m + 1) * in_features];
        let qw_row = &qw[n * words_per_row..(n + 1) * words_per_row];
        let sc_row = &sc_f32[n * num_groups..(n + 1) * num_groups];
        let qz_row = qz.map(|z| &z[n * qz_words..(n + 1) * qz_words]);

        let mut acc = 0.0f32;
        for g in 0..num_groups {
            let sc = sc_row[g];
            let zp = match qz_row {
                Some(zr) => ((zr[g >> 3] >> ((g & 7) * 4)) & 0x0F) as f32,
                None => 8.0f32,
            };
            let w_start = g * words_per_group;
            let mut local = 0.0f32;
            for lw in 0..words_per_group {
                let packed = qw_row[w_start + lw];
                let k0 = (w_start + lw) * 8;
                let x_blk = &x_row[k0..k0 + 8];
                for (i, &xv) in x_blk.iter().enumerate() {
                    let q = ((packed >> (i * 4)) & 0x0F) as f32;
                    local += (q - zp) * xv;
                }
            }
            acc += sc * local;
        }
        if let Some(b) = bias_f32 {
            acc += b[n];
        }
        acc
    };

    let total = m_rows * out_features;
    let grain = (total / 16).clamp(1, 32);
    match out.dtype() {
        ScalarDType::F32 => {
            let ys = out.as_host_f32_mut()?;
            cpu_parallel_slice_mut(&mut ys[..total], grain, |start, dst| {
                for (offset, slot) in dst.iter_mut().enumerate() {
                    *slot = compute_elem(start + offset);
                }
            });
        }
        ScalarDType::BF16 => {
            let yb = out.as_host_bytes_mut()?;
            cpu_parallel_rows_mut(&mut yb[..total * 2], 2, grain, |start, dst| {
                for (offset, pair) in dst.chunks_exact_mut(2).enumerate() {
                    let bits = f32_to_bf16_rne_fast(compute_elem(start + offset));
                    pair.copy_from_slice(&bits.to_ne_bytes());
                }
            });
        }
        ScalarDType::F16 => {
            let yb = out.as_host_bytes_mut()?;
            cpu_parallel_rows_mut(&mut yb[..total * 2], 2, grain, |start, dst| {
                for (offset, pair) in dst.chunks_exact_mut(2).enumerate() {
                    let bits = f32_to_f16_rne_fast(compute_elem(start + offset));
                    pair.copy_from_slice(&bits.to_ne_bytes());
                }
            });
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "cpu_quantized_linear_group_int4 output dtype must be F32, BF16, or F16",
            ));
        }
    }
    Ok(())
}
