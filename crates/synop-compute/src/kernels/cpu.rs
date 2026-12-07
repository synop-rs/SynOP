//! Multi-core CPU compute kernels powered by `synop-hal`'s `CpuWorkStealingPool` (`044`)
//! and AVX2+FMA BLIS 6×16 GEMM (`048`).

use synop_hal::CpuDevice;

use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

/// Parallel RMSNorm across `[rows, hidden]`: `y[r, j] = x[r, j] * rsqrt(mean(x[r]^2) + eps) * w[j]`.
pub fn cpu_rmsnorm_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    out: &mut DenseTensor,
    rstd_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let rank = x.rank();
    let hidden = x.dims()[rank - 1];
    let rows = x.numel() / hidden;
    let xs = x.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let y_ptr = ys.as_mut_ptr() as usize;
    let rstd_ptr = match rstd_out {
        Some(rt) => rt.as_host_f32_mut()?.as_mut_ptr() as usize,
        None => 0usize,
    };

    cpu.pool().parallel_for(rows, 8, move |r0, r1| {
        for r in r0..r1 {
            let base = r * hidden;
            let row = &xs[base..base + hidden];
            let mut ss = 0.0f32;
            for &v in row {
                ss += v * v;
            }
            let inv = 1.0f32 / (ss / (hidden as f32) + eps).sqrt();
            if rstd_ptr != 0 {
                unsafe { *(rstd_ptr as *mut f32).add(r) = inv };
            }
            let out_row =
                unsafe { core::slice::from_raw_parts_mut((y_ptr as *mut f32).add(base), hidden) };
            for j in 0..hidden {
                out_row[j] = row[j] * inv * ws[j];
            }
        }
    });
    Ok(())
}

/// Parallel NeoX half-split RoPE on `[B, H, S, D]` (`D` even).
pub fn cpu_rope_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    theta: f32,
    pos_offset: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let dims = x.dims();
    let (b, h, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    if d % 2 != 0 {
        return Err(ComputeError::InvalidArgument("RoPE head_dim must be even"));
    }
    let half = d / 2;
    let total_vecs = b * h * s;
    let xs = x.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let y_ptr = ys.as_mut_ptr() as usize;

    cpu.pool().parallel_for(total_vecs, 16, move |v0, v1| {
        for v in v0..v1 {
            let pos = (v % s) + pos_offset;
            let base = v * d;
            let src = &xs[base..base + d];
            let dst = unsafe { core::slice::from_raw_parts_mut((y_ptr as *mut f32).add(base), d) };
            for i in 0..half {
                let freq = 1.0f32 / theta.powf((2 * i) as f32 / (d as f32));
                let angle = (pos as f32) * freq;
                let (sn, cs) = angle.sin_cos();
                let x0 = src[i];
                let x1 = src[i + half];
                dst[i] = x0 * cs - x1 * sn;
                dst[i + half] = x0 * sn + x1 * cs;
            }
        }
    });
    Ok(())
}

/// Parallel numerically stable Softmax over the last dimension `[rows, cols]`.
pub fn cpu_softmax_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = x.dims()[x.rank() - 1];
    let rows = x.numel() / cols;
    let xs = x.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let y_ptr = ys.as_mut_ptr() as usize;

    cpu.pool().parallel_for(rows, 8, move |r0, r1| {
        for r in r0..r1 {
            let base = r * cols;
            let row = &xs[base..base + cols];
            let dst =
                unsafe { core::slice::from_raw_parts_mut((y_ptr as *mut f32).add(base), cols) };
            let mut max_v = f32::NEG_INFINITY;
            for &v in row {
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum = 0.0f32;
            for j in 0..cols {
                let e = (row[j] - max_v).exp();
                dst[j] = e;
                sum += e;
            }
            let inv = 1.0f32 / sum;
            for j in 0..cols {
                dst[j] *= inv;
            }
        }
    });
    Ok(())
}

/// Parallel fused SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
pub fn cpu_swiglu_f32(
    cpu: &CpuDevice,
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let gs = gate.as_host_f32()?;
    let us = up.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let y_ptr = ys.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n, 2048, move |i0, i1| {
        let dst = unsafe { core::slice::from_raw_parts_mut((y_ptr as *mut f32).add(i0), i1 - i0) };
        for k in 0..(i1 - i0) {
            let g = gs[i0 + k];
            let silu = g / (1.0f32 + (-g).exp());
            dst[k] = silu * us[i0 + k];
        }
    });
    Ok(())
}

/// Parallel elementwise residual addition `out[i] = a[i] + b[i]`.
pub fn cpu_add_f32(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let a_s = a.as_host_f32()?;
    let b_s = b.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let y_ptr = ys.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n, 4096, move |i0, i1| {
        let dst = unsafe { core::slice::from_raw_parts_mut((y_ptr as *mut f32).add(i0), i1 - i0) };
        for k in 0..(i1 - i0) {
            dst[k] = a_s[i0 + k] + b_s[i0 + k];
        }
    });
    Ok(())
}

/// Multi-core BLIS 6×16 AVX2+FMA MatMul supporting 2D and batched 3D/4D + optional `transpose_b`.
pub fn cpu_matmul_f32(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let ra = a.rank();
    let rb = b.rank();
    let ad = a.dims();
    let bd = b.dims();
    let (m, k) = (ad[ra - 2], ad[ra - 1]);
    let n = if transpose_b { bd[rb - 2] } else { bd[rb - 1] };
    let batch_a = a.numel() / (m * k);
    let batch_b = b.numel() / (k * n);
    let batch_out = out.numel() / (m * n);

    let a_s = a.as_host_f32()?;
    let b_s = b.as_host_f32()?;
    let c_s = out.as_host_f32_mut()?;

    // Pack transposed B into contiguous `[K, N]` per batch when `transpose_b == true` so BLIS 6x16 runs full speed.
    let mut b_contig = Vec::new();
    for bi in 0..batch_out {
        let ai = bi % batch_a;
        let b_idx = bi % batch_b;
        let a_slice = &a_s[ai * m * k..(ai + 1) * m * k];
        let b_raw = &b_s[b_idx * k * n..(b_idx + 1) * k * n];
        let c_slice = &mut c_s[bi * m * n..(bi + 1) * m * n];
        if transpose_b {
            b_contig.resize(k * n, 0.0f32);
            for row in 0..n {
                for col in 0..k {
                    b_contig[col * n + row] = b_raw[row * k + col];
                }
            }
            cpu.gemm_f32_parallel(m, n, k, 1.0, a_slice, &b_contig, 0.0, c_slice);
        } else {
            cpu.gemm_f32_parallel(m, n, k, 1.0, a_slice, b_raw, 0.0, c_slice);
        }
    }
    Ok(())
}

/// Multi-core FlashAttention-style Online Softmax SDPA with zero-copy GQA, zero-copy KV-Cache
/// striding (`kv_stride = k.dims()[2]`, `valid_kv_len <= kv_stride`), bottom-right aligned causal
/// mask (`j <= i + (valid_kv_len - s_q)` for chunked prefill & decode), and FP32 `ln` LSE.
#[allow(clippy::too_many_arguments)]
pub fn cpu_flash_sdpa_f32_strided(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    valid_kv_len: usize,
    is_causal: bool,
    scale: f32,
    out: &mut DenseTensor,
    lse_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, kv_stride) = (kd[1], kd[2]);
    let s_kv = valid_kv_len;
    if s_kv > kv_stride {
        return Err(ComputeError::InvalidArgument("valid_kv_len exceeds KV cache stride"));
    }
    let gqa_ratio = h_q / h_kv;
    let causal_offset = s_kv.saturating_sub(s_q);

    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let o_ptr = os.as_mut_ptr() as usize;
    let lse_ptr = match lse_out {
        Some(lt) => lt.as_host_f32_mut()?.as_mut_ptr() as usize,
        None => 0usize,
    };

    let total_rows = b * h_q * s_q;
    cpu.pool().parallel_for(total_rows, 8, move |r0, r1| {
        let mut acc = vec![0.0f32; d];
        for r in r0..r1 {
            let qi = r % s_q;
            let bh = r / s_q;
            let hq = bh % h_q;
            let bi = bh / h_q;
            let hkv = hq / gqa_ratio;

            let q_base = ((bi * h_q + hq) * s_q + qi) * d;
            let kv_head_base = (bi * h_kv + hkv) * kv_stride * d;
            let q_row = &qs[q_base..q_base + d];

            let max_kv = if is_causal {
                (qi + 1 + causal_offset).min(s_kv)
            } else {
                s_kv
            };

            let mut m_i = f32::NEG_INFINITY;
            let mut l_i = 0.0f32;
            acc.fill(0.0f32);

            for kj in 0..max_kv {
                let k_row = &ks[kv_head_base + kj * d..kv_head_base + (kj + 1) * d];
                let mut dot = 0.0f32;
                for x in 0..d {
                    dot += q_row[x] * k_row[x];
                }
                let score = dot * scale;
                let m_new = m_i.max(score);
                let alpha = if m_i.is_finite() {
                    (m_i - m_new).exp()
                } else {
                    0.0f32
                };
                let p = (score - m_new).exp();
                let v_row = &vs[kv_head_base + kj * d..kv_head_base + (kj + 1) * d];
                for x in 0..d {
                    acc[x] = acc[x] * alpha + p * v_row[x];
                }
                l_i = l_i * alpha + p;
                m_i = m_new;
            }

            let inv_l = if l_i > 0.0 { 1.0f32 / l_i } else { 0.0f32 };
            let out_row =
                unsafe { core::slice::from_raw_parts_mut((o_ptr as *mut f32).add(q_base), d) };
            for x in 0..d {
                out_row[x] = acc[x] * inv_l;
            }
            if lse_ptr != 0 {
                let lse = if l_i > 0.0 {
                    m_i + l_i.ln()
                } else {
                    f32::NEG_INFINITY
                };
                unsafe { *(lse_ptr as *mut f32).add(r) = lse };
            }
        }
    });
    Ok(())
}


/// Parallel 4D axis 1<->2 transpose: `[B, D1, D2, D3] -> [B, D2, D1, D3]` (attention layout transform).
pub fn cpu_transpose_12_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims();
    let (b, d1, d2, d3) = (d[0], d[1], d[2], d[3]);
    let xs = x.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let y_ptr = ys.as_mut_ptr() as usize;
    let total = b * d1 * d2;
    cpu.pool().parallel_for(total, 16, move |i0, i1| {
        for idx in i0..i1 {
            let j2 = idx % d2;
            let t = idx / d2;
            let j1 = t % d1;
            let bi = t / d1;
            let src_off = ((bi * d1 + j1) * d2 + j2) * d3;
            let dst_off = ((bi * d2 + j2) * d1 + j1) * d3;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    xs.as_ptr().add(src_off),
                    (y_ptr as *mut f32).add(dst_off),
                    d3,
                );
            }
        }
    });
    Ok(())
}


/// AVX2+F16C-accelerated F32 -> BF16 cast via `CpuDevice::vtable()`.
pub fn cpu_cast_f32_to_bf16(
    cpu: &CpuDevice,
    src: &DenseTensor,
    dst: &mut DenseTensor,
) -> ComputeResult<()> {
    let s = src.as_host_f32()?;
    let d = dst.as_host_u16_mut()?;
    unsafe { (cpu.vtable().f32_to_bf16_slice)(s.as_ptr(), d.as_mut_ptr(), s.len()) };
    Ok(())
}

/// AVX2-accelerated BF16 -> F32 cast via `CpuDevice::vtable()`.
pub fn cpu_cast_bf16_to_f32(
    cpu: &CpuDevice,
    src: &DenseTensor,
    dst: &mut DenseTensor,
) -> ComputeResult<()> {
    let s = src.as_host_u16()?;
    let d = dst.as_host_f32_mut()?;
    unsafe { (cpu.vtable().bf16_to_f32_slice)(s.as_ptr(), d.as_mut_ptr(), s.len()) };
    Ok(())
}

/// General Multi-core BLIS 6×16 AVX2+FMA MatMul supporting `transpose_a`, `transpose_b`,
/// arbitrary 2D/3D/4D batches, AND `F32` / `BF16` dtypes!
pub fn cpu_matmul_general(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_a: bool,
    transpose_b: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let ra = a.rank();
    let rb = b.rank();
    let ad = a.dims();
    let bd = b.dims();
    let (m, k) = if transpose_a {
        (ad[ra - 1], ad[ra - 2])
    } else {
        (ad[ra - 2], ad[ra - 1])
    };
    let n = if transpose_b { bd[rb - 2] } else { bd[rb - 1] };
    let batch_a = a.numel() / (m * k);
    let batch_b = b.numel() / (k * n);
    let batch_out = out.numel() / (m * n);

    // Promote BF16 inputs on CPU via AVX2 bf16->f32 if needed.
    let a_f32_owned: Vec<f32>;
    let a_s: &[f32] = if a.dtype() == synop_dtype::ScalarDType::BF16 {
        let raw = a.as_host_u16()?;
        a_f32_owned = {
            let mut v = vec![0.0f32; raw.len()];
            unsafe { (cpu.vtable().bf16_to_f32_slice)(raw.as_ptr(), v.as_mut_ptr(), raw.len()) };
            v
        };
        &a_f32_owned
    } else {
        a.as_host_f32()?
    };

    let b_f32_owned: Vec<f32>;
    let b_s: &[f32] = if b.dtype() == synop_dtype::ScalarDType::BF16 {
        let raw = b.as_host_u16()?;
        b_f32_owned = {
            let mut v = vec![0.0f32; raw.len()];
            unsafe { (cpu.vtable().bf16_to_f32_slice)(raw.as_ptr(), v.as_mut_ptr(), raw.len()) };
            v
        };
        &b_f32_owned
    } else {
        b.as_host_f32()?
    };

    let mut c_f32_tmp: Vec<f32> = if out.dtype() == synop_dtype::ScalarDType::BF16 {
        vec![0.0f32; out.numel()]
    } else {
        Vec::new()
    };
    let c_s: &mut [f32] = if out.dtype() == synop_dtype::ScalarDType::BF16 {
        &mut c_f32_tmp
    } else {
        out.as_host_f32_mut()?
    };

    let mut a_contig = Vec::new();
    let mut b_contig = Vec::new();
    for bi in 0..batch_out {
        let ai = bi % batch_a;
        let b_idx = bi % batch_b;
        let a_raw = &a_s[ai * m * k..(ai + 1) * m * k];
        let b_raw = &b_s[b_idx * k * n..(b_idx + 1) * k * n];
        let c_slice = &mut c_s[bi * m * n..(bi + 1) * m * n];

        let a_use: &[f32] = if transpose_a {
            a_contig.resize(m * k, 0.0f32);
            // a_raw is [K, M] -> transpose to [M, K]
            for kk in 0..k {
                for mm in 0..m {
                    a_contig[mm * k + kk] = a_raw[kk * m + mm];
                }
            }
            &a_contig
        } else {
            a_raw
        };

        let b_use: &[f32] = if transpose_b {
            b_contig.resize(k * n, 0.0f32);
            // b_raw is [N, K] -> transpose to [K, N]
            for nn in 0..n {
                for kk in 0..k {
                    b_contig[kk * n + nn] = b_raw[nn * k + kk];
                }
            }
            &b_contig
        } else {
            b_raw
        };

        cpu.gemm_f32_parallel(m, n, k, 1.0, a_use, b_use, 0.0, c_slice);
    }

    if out.dtype() == synop_dtype::ScalarDType::BF16 {
        let dst = out.as_host_u16_mut()?;
        unsafe { (cpu.vtable().f32_to_bf16_slice)(c_f32_tmp.as_ptr(), dst.as_mut_ptr(), dst.len()) };
    }
    Ok(())
}

/// Exact RMSNorm Backward: `(dy, x, weight, rstd) -> (dx, dweight)`.
pub fn cpu_rmsnorm_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dweight: &mut DenseTensor,
) -> ComputeResult<()> {
    let hidden = x.dims()[x.rank() - 1];
    let rows = x.numel() / hidden;
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let rs = rstd.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dx_ptr = dxs.as_mut_ptr() as usize;

    // 1. Parallel dx across rows.
    cpu.pool().parallel_for(rows, 8, move |r0, r1| {
        for r in r0..r1 {
            let base = r * hidden;
            let inv = rs[r];
            let inv2 = inv * inv;
            let mut dot_gx = 0.0f32;
            for j in 0..hidden {
                dot_gx += (dys[base + j] * ws[j]) * xs[base + j];
            }
            let c = dot_gx / (hidden as f32);
            let out_row =
                unsafe { core::slice::from_raw_parts_mut((dx_ptr as *mut f32).add(base), hidden) };
            for j in 0..hidden {
                out_row[j] = inv * (dys[base + j] * ws[j] - inv2 * c * xs[base + j]);
            }
        }
    });

    // 2. Parallel dweight reduction over hidden columns.
    let dws = dweight.as_host_f32_mut()?;
    let dw_ptr = dws.as_mut_ptr() as usize;
    cpu.pool().parallel_for(hidden, 32, move |j0, j1| {
        for j in j0..j1 {
            let mut acc = 0.0f32;
            for r in 0..rows {
                let idx = r * hidden + j;
                acc += dys[idx] * xs[idx] * rs[r];
            }
            unsafe { *(dw_ptr as *mut f32).add(j) = acc };
        }
    });
    Ok(())
}

/// Exact RoPE Backward (inverse rotation `-angle`): `dy -> dx`.
pub fn cpu_rope_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    theta: f32,
    pos_offset: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dims = dy.dims();
    let (b, h, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    let half = d / 2;
    let total_vecs = b * h * s;
    let dys = dy.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dx_ptr = dxs.as_mut_ptr() as usize;

    cpu.pool().parallel_for(total_vecs, 16, move |v0, v1| {
        for v in v0..v1 {
            let pos = (v % s) + pos_offset;
            let base = v * d;
            let src = &dys[base..base + d];
            let dst = unsafe { core::slice::from_raw_parts_mut((dx_ptr as *mut f32).add(base), d) };
            for i in 0..half {
                let freq = 1.0f32 / theta.powf((2 * i) as f32 / (d as f32));
                let angle = (pos as f32) * freq;
                let (sn, cs) = angle.sin_cos();
                let g0 = src[i];
                let g1 = src[i + half];
                dst[i] = g0 * cs + g1 * sn;
                dst[i + half] = -g0 * sn + g1 * cs;
            }
        }
    });
    Ok(())
}

/// Exact Softmax Backward: `(dy, y) -> dx`.
pub fn cpu_softmax_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    y: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = y.dims()[y.rank() - 1];
    let rows = y.numel() / cols;
    let dys = dy.as_host_f32()?;
    let ys = y.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dx_ptr = dxs.as_mut_ptr() as usize;

    cpu.pool().parallel_for(rows, 8, move |r0, r1| {
        for r in r0..r1 {
            let base = r * cols;
            let mut dot = 0.0f32;
            for j in 0..cols {
                dot += dys[base + j] * ys[base + j];
            }
            let out_row =
                unsafe { core::slice::from_raw_parts_mut((dx_ptr as *mut f32).add(base), cols) };
            for j in 0..cols {
                out_row[j] = ys[base + j] * (dys[base + j] - dot);
            }
        }
    });
    Ok(())
}

/// Exact SwiGLU Backward: `(dy, gate, up) -> (dgate, dup)`.
pub fn cpu_swiglu_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
    dgate: &mut DenseTensor,
    dup: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let dys = dy.as_host_f32()?;
    let gs = gate.as_host_f32()?;
    let us = up.as_host_f32()?;
    let dg_ptr = dgate.as_host_f32_mut()?.as_mut_ptr() as usize;
    let du_ptr = dup.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n, 2048, move |i0, i1| {
        for i in i0..i1 {
            let g = gs[i];
            let sig = 1.0f32 / (1.0f32 + (-g).exp());
            let silu = g * sig;
            let dsilu = sig * (1.0f32 + g * (1.0f32 - sig));
            let go = dys[i];
            unsafe {
                *(dg_ptr as *mut f32).add(i) = go * us[i] * dsilu;
                *(du_ptr as *mut f32).add(i) = go * silu;
            }
        }
    });
    Ok(())
}

/// Exact FlashAttention-2 Backward with Zero-Copy GQA & Causal Mask:
/// `(dO, Q, K, V, O, LSE) -> (dQ, dK, dV)`.
pub fn cpu_flash_sdpa_bwd_f32(
    cpu: &CpuDevice,
    do_t: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    o: &DenseTensor,
    lse: &DenseTensor,
    is_causal: bool,
    scale: f32,
    dq: &mut DenseTensor,
    dk: &mut DenseTensor,
    dv: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_kv) = (kd[1], kd[2]);
    let gqa = h_q / h_kv;

    let dos = do_t.as_host_f32()?;
    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let os = o.as_host_f32()?;
    let lses = lse.as_host_f32()?;

    let dq_ptr = dq.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dk_ptr = dk.as_host_f32_mut()?.as_mut_ptr() as usize;
    let dv_ptr = dv.as_host_f32_mut()?.as_mut_ptr() as usize;

    // Precompute D_i = rowsum(dO_i * O_i) for every (b, h_q, q_i)
    let mut d_vec = vec![0.0f32; b * h_q * s_q];
    for r in 0..(b * h_q * s_q) {
        let base = r * d;
        let mut acc = 0.0f32;
        for x in 0..d {
            acc += dos[base + x] * os[base + x];
        }
        d_vec[r] = acc;
    }

    // Parallel over (b, h_kv) groups so each worker exclusively owns its dK[b, h_kv], dV[b, h_kv]
    // and its group of dQ[b, h_kv*gqa .. (h_kv+1)*gqa] -> ZERO atomics, 100% deterministic!
    let total_kv_heads = b * h_kv;
    let causal_offset = s_kv.saturating_sub(s_q);
    let d_vec_ref = &d_vec;
    cpu.pool().parallel_for(total_kv_heads, 1, move |g0, g1| {
        for bhkv in g0..g1 {
            let bi = bhkv / h_kv;
            let hkv = bhkv % h_kv;
            let kv_base = bhkv * s_kv * d;

            let dk_head = unsafe {
                core::slice::from_raw_parts_mut((dk_ptr as *mut f32).add(kv_base), s_kv * d)
            };
            let dv_head = unsafe {
                core::slice::from_raw_parts_mut((dv_ptr as *mut f32).add(kv_base), s_kv * d)
            };
            dk_head.fill(0.0f32);
            dv_head.fill(0.0f32);

            for g in 0..gqa {
                let hq = hkv * gqa + g;
                let bhq = bi * h_q + hq;
                let q_head_base = bhq * s_q * d;
                let dq_head = unsafe {
                    core::slice::from_raw_parts_mut((dq_ptr as *mut f32).add(q_head_base), s_q * d)
                };
                dq_head.fill(0.0f32);

                for qi in 0..s_q {
                    let row_idx = bhq * s_q + qi;
                    let lse_i = lses[row_idx];
                    let d_i = d_vec_ref[row_idx];
                    let q_row = &qs[q_head_base + qi * d..q_head_base + (qi + 1) * d];
                    let do_row = &dos[q_head_base + qi * d..q_head_base + (qi + 1) * d];
                    let dq_row = &mut dq_head[qi * d..(qi + 1) * d];

                    let max_kv = if is_causal {
                        (qi + 1 + causal_offset).min(s_kv)
                    } else {
                        s_kv
                    };
                    for kj in 0..max_kv {
                        let k_row = &ks[kv_base + kj * d..kv_base + (kj + 1) * d];
                        let v_row = &vs[kv_base + kj * d..kv_base + (kj + 1) * d];
                        let mut dot = 0.0f32;
                        let mut dp = 0.0f32;
                        for x in 0..d {
                            dot += q_row[x] * k_row[x];
                            dp += do_row[x] * v_row[x];
                        }
                        let p = (dot * scale - lse_i).exp();
                        let ds = scale * p * (dp - d_i);

                        let dk_row = &mut dk_head[kj * d..(kj + 1) * d];
                        let dv_row = &mut dv_head[kj * d..(kj + 1) * d];
                        for x in 0..d {
                            dq_row[x] += ds * k_row[x];
                            dk_row[x] += ds * q_row[x];
                            dv_row[x] += p * do_row[x];
                        }
                    }
                }
            }
        }
    });
    Ok(())
}

/// Numerically stable Fused Cross-Entropy Forward + Backward:
/// `logits[N, V]`, `targets[N] (U32)` -> `(mean_loss, dlogits[N, V])`.
pub fn cpu_cross_entropy_fwd_bwd_f32(
    cpu: &CpuDevice,
    logits: &DenseTensor,
    targets: &DenseTensor,
    dlogits: &mut DenseTensor,
) -> ComputeResult<f32> {
    let dims = logits.dims();
    let (n, vocab) = (dims[0], dims[1]);
    let ls = logits.as_host_f32()?;
    let ts = targets.as_host_u32()?;
    let dls = dlogits.as_host_f32_mut()?;
    let dl_ptr = dls.as_mut_ptr() as usize;

    let mut row_losses = vec![0.0f32; n];
    let rl_ptr = row_losses.as_mut_ptr() as usize;
    let inv_n = 1.0f32 / (n as f32);

    cpu.pool().parallel_for(n, 8, move |r0, r1| {
        for r in r0..r1 {
            let base = r * vocab;
            let row = &ls[base..base + vocab];
            let mut max_v = f32::NEG_INFINITY;
            for &v in row {
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_e = 0.0f32;
            let out_row =
                unsafe { core::slice::from_raw_parts_mut((dl_ptr as *mut f32).add(base), vocab) };
            for j in 0..vocab {
                let e = (row[j] - max_v).exp();
                out_row[j] = e;
                sum_e += e;
            }
            let inv_sum = 1.0f32 / sum_e;
            let tgt = ts[r] as usize;
            let loss_r = -(row[tgt] - max_v - sum_e.ln());
            unsafe { *(rl_ptr as *mut f32).add(r) = loss_r };
            for j in 0..vocab {
                let mut g = out_row[j] * inv_sum;
                if j == tgt {
                    g -= 1.0f32;
                }
                out_row[j] = g * inv_n;
            }
        }
    });

    let mean_loss = row_losses.iter().sum::<f32>() * inv_n;
    Ok(mean_loss)
}

/// Fused Decoupled Weight-Decay AdamW Parameter Update (in-place on CPU).
#[allow(clippy::too_many_arguments)]
pub fn cpu_adamw_step_f32(
    cpu: &CpuDevice,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> ComputeResult<()> {
    let n = param.numel();
    let gs = grad.as_host_f32()?;
    let p_ptr = param.as_host_f32_mut()?.as_mut_ptr() as usize;
    let m_ptr = m.as_host_f32_mut()?.as_mut_ptr() as usize;
    let v_ptr = v.as_host_f32_mut()?.as_mut_ptr() as usize;

    let bc1 = 1.0f32 - beta1.powi(step as i32);
    let bc2 = 1.0f32 - beta2.powi(step as i32);
    let decay_mul = 1.0f32 - lr * weight_decay;

    cpu.pool().parallel_for(n, 4096, move |i0, i1| {
        for i in i0..i1 {
            unsafe {
                let p = (p_ptr as *mut f32).add(i);
                let mp = (m_ptr as *mut f32).add(i);
                let vp = (v_ptr as *mut f32).add(i);
                let g = gs[i];
                let m_new = beta1 * (*mp) + (1.0f32 - beta1) * g;
                let v_new = beta2 * (*vp) + (1.0f32 - beta2) * g * g;
                *mp = m_new;
                *vp = v_new;
                let m_hat = m_new / bc1;
                let v_hat = v_new / bc2;
                *p = (*p) * decay_mul - lr * m_hat / (v_hat.sqrt() + eps);
            }
        }
    });
    Ok(())
}


/// Embedding lookup: `table[V, D]`, `ids[N] (U32)` -> `out[N, D]`.
pub fn cpu_embedding_f32(
    cpu: &CpuDevice,
    table: &DenseTensor,
    ids: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = table.dims()[1];
    let n = ids.numel();
    let ts = table.as_host_f32()?;
    let id_s = ids.as_host_u32()?;
    let y_ptr = out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n, 16, move |i0, i1| {
        for i in i0..i1 {
            let tok = id_s[i] as usize;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    ts.as_ptr().add(tok * d),
                    (y_ptr as *mut f32).add(i * d),
                    d,
                );
            }
        }
    });
    Ok(())
}

/// Embedding Backward scatter-add: `dout[N, D]`, `ids[N] (U32)` -> `dtable[V, D]`.
pub fn cpu_embedding_bwd_f32(
    _cpu: &CpuDevice,
    dout: &DenseTensor,
    ids: &DenseTensor,
    dtable: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = dtable.dims()[1];
    let n = ids.numel();
    let gs = dout.as_host_f32()?;
    let id_s = ids.as_host_u32()?;
    let dt = dtable.as_host_f32_mut()?;
    dt.fill(0.0f32);
    for i in 0..n {
        let tok = id_s[i] as usize;
        let dst = &mut dt[tok * d..(tok + 1) * d];
        let src = &gs[i * d..(i + 1) * d];
        for j in 0..d {
            dst[j] += src[j];
        }
    }
    Ok(())
}

/// In-place KV-Cache append: writes `new_kv[B, H_kv, S_new, D]` into `cache[B, H_kv, MaxSeq, D]` at `pos_offset`.
pub fn cpu_kv_cache_update_f32(
    _cpu: &CpuDevice,
    cache: &mut DenseTensor,
    new_kv: &DenseTensor,
    pos_offset: usize,
) -> ComputeResult<()> {
    let cd = cache.dims();
    let nd = new_kv.dims();
    let (b, h_kv, max_s, d) = (cd[0], cd[1], cd[2], cd[3]);
    let s_new = nd[2];
    if pos_offset + s_new > max_s {
        return Err(ComputeError::InvalidArgument("KV cache overflow"));
    }
    let src = new_kv.as_host_f32()?;
    let dst = cache.as_host_f32_mut()?;
    for bi in 0..b {
        for hi in 0..h_kv {
            let bh = bi * h_kv + hi;
            let dst_off = (bh * max_s + pos_offset) * d;
            let src_off = (bh * s_new) * d;
            dst[dst_off..dst_off + s_new * d].copy_from_slice(&src[src_off..src_off + s_new * d]);
        }
    }
    Ok(())
}

/// Extracts contiguous prefix `[B, H_kv, valid_len, D]` from `cache[B, H_kv, MaxSeq, D]`.
pub fn cpu_kv_cache_slice_f32(
    _cpu: &CpuDevice,
    cache: &DenseTensor,
    valid_len: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cd = cache.dims();
    let (b, h_kv, max_s, d) = (cd[0], cd[1], cd[2], cd[3]);
    let src = cache.as_host_f32()?;
    let dst = out.as_host_f32_mut()?;
    for bi in 0..b {
        for hi in 0..h_kv {
            let bh = bi * h_kv + hi;
            let src_off = (bh * max_s) * d;
            let dst_off = (bh * valid_len) * d;
            dst[dst_off..dst_off + valid_len * d]
                .copy_from_slice(&src[src_off..src_off + valid_len * d]);
        }
    }
    Ok(())
}

/// Fills an F32 tensor with zeros on CPU.
pub fn cpu_zero_f32(_cpu: &CpuDevice, dst: &mut DenseTensor) -> ComputeResult<()> {
    dst.as_host_f32_mut()?.fill(0.0f32);
    Ok(())
}

/// Scales an F32 tensor in-place (`dst[i] *= scale`) on CPU.
pub fn cpu_scale_inplace_f32(
    cpu: &CpuDevice,
    dst: &mut DenseTensor,
    scale: f32,
) -> ComputeResult<()> {
    let n = dst.numel();
    let ptr = dst.as_host_f32_mut()?.as_mut_ptr() as usize;
    cpu.pool().parallel_for(n, 4096, move |i0, i1| {
        for i in i0..i1 {
            unsafe {
                let p = (ptr as *mut f32).add(i);
                *p *= scale;
            }
        }
    });
    Ok(())
}

/// Computes exact FP64-accumulated sum of squares (`sum(x[i]^2)`) on CPU.
pub fn cpu_l2_norm_sq_f32(_cpu: &CpuDevice, x: &DenseTensor) -> ComputeResult<f64> {
    let xs = x.as_host_f32()?;
    let mut sum = 0.0f64;
    for &v in xs {
        let vf = v as f64;
        sum += vf * vf;
    }
    Ok(sum)
}

/// Multi-core AVX2+FMA Weight-Only GGUF `Q4_0` Linear: `x[..., K] @ W_q4[N, K]^T -> y[..., N]`.
pub fn cpu_quantized_linear_q4_0(
    cpu: &CpuDevice,
    x: &DenseTensor,
    w: &crate::tensor::QuantizedTensorQ4_0,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = w.in_features();
    let n = w.out_features();
    let m_rows = x.numel() / k;
    let xs = x.as_host_f32()?;
    let wb = w.as_host_bytes()?;
    let ys = out.as_host_f32_mut()?;
    for r in 0..m_rows {
        let x_row = &xs[r * k..(r + 1) * k];
        let y_row = &mut ys[r * n..(r + 1) * n];
        cpu.gemv_q4_0_f32_parallel(n, k, wb, x_row, y_row);
    }
    Ok(())
}
