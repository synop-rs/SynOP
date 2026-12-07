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

/// Multi-core FlashAttention-style Online Softmax SDPA with zero-copy GQA + causal mask + FP32 `ln` LSE.
///
/// Shapes: `Q[B, H_q, S_q, D]`, `K[B, H_kv, S_kv, D]`, `V[B, H_kv, S_kv, D]`
/// -> `O[B, H_q, S_q, D]`, `LSE[B, H_q, S_q]`.
pub fn cpu_flash_sdpa_f32(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    is_causal: bool,
    scale: f32,
    out: &mut DenseTensor,
    lse_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_kv) = (kd[1], kd[2]);
    let gqa_ratio = h_q / h_kv;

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
            let kv_head_base = (bi * h_kv + hkv) * s_kv * d;
            let q_row = &qs[q_base..q_base + d];

            let max_kv = if is_causal {
                (qi + 1).min(s_kv)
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
