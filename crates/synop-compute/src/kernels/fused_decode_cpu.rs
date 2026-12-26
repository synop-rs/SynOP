//! Multi-core safe-Rust (`#[forbid(unsafe_code)]`) CPU kernels for Phase 2 fast FP8 scaled
//! linear and fused decode micro-ops (`fused_residual_rmsnorm`, `fused_silu_mul`).

use synop_dtype::{
    bf16_bits_to_f32_fast, e4m3fn_slice_to_f32, e5m2_slice_to_f32, f16_bits_to_f32_fast,
    f32_to_bf16_rne_fast, f32_to_f16_rne_fast, ScalarDType,
};
use synop_hal::CpuDevice;

use crate::kernels::cpu_pool::{cpu_parallel_rows_mut, cpu_parallel_slice_mut};
use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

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
            "CPU fused decode kernel expects F32, BF16, or F16 tensor",
        )),
    }
}

fn fp8_lut(is_e5m2: bool) -> ComputeResult<[f32; 256]> {
    let codes: [u8; 256] = core::array::from_fn(|i| i as u8);
    let mut lut = [0.0f32; 256];
    if is_e5m2 {
        e5m2_slice_to_f32(&codes, &mut lut)
            .map_err(|_| ComputeError::InvalidArgument("256-entry E5M2 LUT conversion failed"))?;
    } else {
        e4m3fn_slice_to_f32(&codes, &mut lut)
            .map_err(|_| ComputeError::InvalidArgument("256-entry E4M3FN LUT conversion failed"))?;
    }
    Ok(lut)
}

/// Multi-core CPU reference FP8 (`E4M3FN` or `E5M2`) scaled linear with optional bias.
#[allow(clippy::too_many_arguments)]
pub fn cpu_fp8_scaled_linear(
    x: &DenseTensor,
    w_fp8: &DenseTensor,
    w_scale: &DenseTensor,
    is_e5m2: bool,
    bias: Option<&DenseTensor>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = w_fp8.dims()[0];
    let k = w_fp8.dims()[1];
    let m = x.numel() / k;
    if m == 0 || n == 0 {
        return Ok(());
    }
    let w_bytes = w_fp8.as_host_bytes()?;
    let sc_f32 = w_scale.as_host_f32()?;
    let per_channel = sc_f32.len() == n;
    let lut = fp8_lut(is_e5m2)?;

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
        let row_m = idx / n;
        let col_n = idx - row_m * n;
        let x_row = &x_f32[row_m * k..(row_m + 1) * k];
        let w_row = &w_bytes[col_n * k..(col_n + 1) * k];
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let k4 = k & !3usize;
        let mut j = 0usize;
        while j < k4 {
            acc0 += lut[w_row[j] as usize] * x_row[j];
            acc1 += lut[w_row[j + 1] as usize] * x_row[j + 1];
            acc2 += lut[w_row[j + 2] as usize] * x_row[j + 2];
            acc3 += lut[w_row[j + 3] as usize] * x_row[j + 3];
            j += 4;
        }
        let mut acc = (acc0 + acc1) + (acc2 + acc3);
        while j < k {
            acc += lut[w_row[j] as usize] * x_row[j];
            j += 1;
        }
        let sc = if per_channel { sc_f32[col_n] } else { sc_f32[0] };
        let mut val = acc * sc;
        if let Some(b) = bias_f32 {
            val += b[col_n];
        }
        val
    };

    let total = m * n;
    let grain = (total / 16).clamp(1, 32);
    match out.dtype() {
        ScalarDType::F32 => {
            let ys = out.as_host_f32_mut()?;
            cpu_parallel_slice_mut(&mut ys[..total], grain, |start, dst| {
                for (off, slot) in dst.iter_mut().enumerate() {
                    *slot = compute_elem(start + off);
                }
            });
        }
        ScalarDType::BF16 => {
            let yb = out.as_host_bytes_mut()?;
            cpu_parallel_rows_mut(&mut yb[..total * 2], 2, grain, |start, dst| {
                for (off, pair) in dst.chunks_exact_mut(2).enumerate() {
                    let bits = f32_to_bf16_rne_fast(compute_elem(start + off));
                    pair.copy_from_slice(&bits.to_ne_bytes());
                }
            });
        }
        ScalarDType::F16 => {
            let yb = out.as_host_bytes_mut()?;
            cpu_parallel_rows_mut(&mut yb[..total * 2], 2, grain, |start, dst| {
                for (off, pair) in dst.chunks_exact_mut(2).enumerate() {
                    let bits = f32_to_f16_rne_fast(compute_elem(start + off));
                    pair.copy_from_slice(&bits.to_ne_bytes());
                }
            });
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "cpu_fp8_scaled_linear output dtype must be F32, BF16, or F16",
            ));
        }
    }
    Ok(())
}

/// Multi-core CPU fused residual add + RMSNorm returning both `new_residual` and `normed`.
pub fn cpu_fused_residual_rmsnorm(
    cpu: &CpuDevice,
    residual: &DenseTensor,
    delta: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    new_residual: &mut DenseTensor,
    normed: &mut DenseTensor,
) -> ComputeResult<()> {
    let hidden = residual.dims()[residual.rank() - 1];
    let rows = residual.numel() / hidden;
    if rows == 0 || hidden == 0 {
        return Ok(());
    }

    let w_owned: Option<Vec<f32>> = if weight.dtype() == ScalarDType::F32 {
        None
    } else {
        Some(decode_host_to_f32(weight)?)
    };
    let ws: &[f32] = match w_owned.as_deref() {
        Some(v) => v,
        None => weight.as_host_f32()?,
    };

    match residual.dtype() {
        ScalarDType::F32 => {
            let res_in = residual.as_host_f32()?;
            let del_in = delta.as_host_f32()?;
            let res_out = new_residual.as_host_f32_mut()?;
            let norm_out = normed.as_host_f32_mut()?;
            cpu.pool().parallel_for_2_chunks_mut(
                &mut res_out[..rows * hidden],
                hidden,
                &mut norm_out[..rows * hidden],
                hidden,
                4,
                |r, r_dst, n_dst| {
                    let base = r * hidden;
                    let r_src = &res_in[base..base + hidden];
                    let d_src = &del_in[base..base + hidden];
                    let mut ss = 0.0f32;
                    for j in 0..hidden {
                        let v = r_src[j] + d_src[j];
                        r_dst[j] = v;
                        ss += v * v;
                    }
                    let inv = 1.0f32 / (ss / (hidden as f32) + eps).sqrt();
                    for j in 0..hidden {
                        n_dst[j] = r_dst[j] * inv * ws[j];
                    }
                },
            );
        }
        ScalarDType::BF16 | ScalarDType::F16 => {
            let is_bf16 = residual.dtype() == ScalarDType::BF16;
            let res_in = residual.as_host_bytes()?;
            let del_in = delta.as_host_bytes()?;
            let res_out = new_residual.as_host_bytes_mut()?;
            let norm_out = normed.as_host_bytes_mut()?;
            let row_b = hidden * 2;
            cpu.pool().parallel_for_2_chunks_mut(
                &mut res_out[..rows * row_b],
                row_b,
                &mut norm_out[..rows * row_b],
                row_b,
                4,
                |r, r_dst, n_dst| {
                    let base = r * row_b;
                    let r_src = &res_in[base..base + row_b];
                    let d_src = &del_in[base..base + row_b];
                    let mut ss = 0.0f32;
                    for j in 0..hidden {
                        let rb = u16::from_ne_bytes([r_src[j * 2], r_src[j * 2 + 1]]);
                        let db = u16::from_ne_bytes([d_src[j * 2], d_src[j * 2 + 1]]);
                        let v = if is_bf16 {
                            bf16_bits_to_f32_fast(rb) + bf16_bits_to_f32_fast(db)
                        } else {
                            f16_bits_to_f32_fast(rb) + f16_bits_to_f32_fast(db)
                        };
                        let enc = if is_bf16 {
                            f32_to_bf16_rne_fast(v)
                        } else {
                            f32_to_f16_rne_fast(v)
                        };
                        r_dst[j * 2..j * 2 + 2].copy_from_slice(&enc.to_ne_bytes());
                        ss += v * v;
                    }
                    let inv = 1.0f32 / (ss / (hidden as f32) + eps).sqrt();
                    for j in 0..hidden {
                        let rb = u16::from_ne_bytes([r_src[j * 2], r_src[j * 2 + 1]]);
                        let db = u16::from_ne_bytes([d_src[j * 2], d_src[j * 2 + 1]]);
                        let v = if is_bf16 {
                            bf16_bits_to_f32_fast(rb) + bf16_bits_to_f32_fast(db)
                        } else {
                            f16_bits_to_f32_fast(rb) + f16_bits_to_f32_fast(db)
                        };
                        let nv = v * inv * ws[j];
                        let enc = if is_bf16 {
                            f32_to_bf16_rne_fast(nv)
                        } else {
                            f32_to_f16_rne_fast(nv)
                        };
                        n_dst[j * 2..j * 2 + 2].copy_from_slice(&enc.to_ne_bytes());
                    }
                },
            );
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "cpu_fused_residual_rmsnorm expects F32, BF16, or F16 tensors",
            ));
        }
    }
    Ok(())
}

/// Multi-core CPU fused typed SiLU-Mul (`silu(gate) * up`) supporting `F32`, `BF16`, and `F16`.
pub fn cpu_fused_silu_mul(
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    if n == 0 {
        return Ok(());
    }
    match gate.dtype() {
        ScalarDType::F32 => {
            let gs = gate.as_host_f32()?;
            let us = up.as_host_f32()?;
            let ys = out.as_host_f32_mut()?;
            cpu_parallel_slice_mut(&mut ys[..n], 2048, |start, dst| {
                for (k, slot) in dst.iter_mut().enumerate() {
                    let g = gs[start + k];
                    *slot = (g / (1.0f32 + (-g).exp())) * us[start + k];
                }
            });
        }
        ScalarDType::BF16 => {
            let gb = gate.as_host_bytes()?;
            let ub = up.as_host_bytes()?;
            let yb = out.as_host_bytes_mut()?;
            cpu_parallel_rows_mut(&mut yb[..n * 2], 2, 2048, |start, dst| {
                for (k, pair) in dst.chunks_exact_mut(2).enumerate() {
                    let off = (start + k) * 2;
                    let g = bf16_bits_to_f32_fast(u16::from_ne_bytes([gb[off], gb[off + 1]]));
                    let u = bf16_bits_to_f32_fast(u16::from_ne_bytes([ub[off], ub[off + 1]]));
                    let y = (g / (1.0f32 + (-g).exp())) * u;
                    pair.copy_from_slice(&f32_to_bf16_rne_fast(y).to_ne_bytes());
                }
            });
        }
        ScalarDType::F16 => {
            let gb = gate.as_host_bytes()?;
            let ub = up.as_host_bytes()?;
            let yb = out.as_host_bytes_mut()?;
            cpu_parallel_rows_mut(&mut yb[..n * 2], 2, 2048, |start, dst| {
                for (k, pair) in dst.chunks_exact_mut(2).enumerate() {
                    let off = (start + k) * 2;
                    let g = f16_bits_to_f32_fast(u16::from_ne_bytes([gb[off], gb[off + 1]]));
                    let u = f16_bits_to_f32_fast(u16::from_ne_bytes([ub[off], ub[off + 1]]));
                    let y = (g / (1.0f32 + (-g).exp())) * u;
                    pair.copy_from_slice(&f32_to_f16_rne_fast(y).to_ne_bytes());
                }
            });
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "cpu_fused_silu_mul expects F32, BF16, or F16 tensors",
            ));
        }
    }
    Ok(())
}
