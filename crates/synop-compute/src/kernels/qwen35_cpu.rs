//! Layer 1 Multi-Core CPU Kernels for Qwen3.5 Native Primitives.

use synop_hal::CpuDevice;

use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

#[inline]
fn read_i32_vec(t: &DenseTensor) -> ComputeResult<Vec<i32>> {
    let bytes = t.as_host_bytes()?;
    if bytes.len() % 4 != 0 {
        return Err(ComputeError::InvalidArgument("I32 tensor byte len not divisible by 4"));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0f32 + x.exp()).ln()
    }
}

pub fn cpu_qwen35_rmsnorm_zero_centered(
    cpu: &CpuDevice,
    x: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = weight.dims()[0];
    let xs = x.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let rows = xs.len() / d;
    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..rows * d], d, 8, |r, o_row| {
            let x_row = &xs[r * d..(r + 1) * d];
            let mut sq = 0.0f64;
            for &v in x_row {
                let vf = v as f64;
                sq += vf * vf;
            }
            let rstd = (1.0 / ((sq / d as f64) + eps as f64).sqrt()) as f32;
            for i in 0..d {
                o_row[i] = x_row[i] * rstd * (1.0f32 + ws[i]);
            }
        });
    Ok(())
}

pub fn cpu_qwen35_rmsnorm_gated(
    cpu: &CpuDevice,
    x: &DenseTensor,
    gate: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = weight.dims()[0];
    let xs = x.as_host_f32()?;
    let gs = gate.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let rows = xs.len() / d;
    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..rows * d], d, 8, |r, o_row| {
            let x_row = &xs[r * d..(r + 1) * d];
            let g_row = &gs[r * d..(r + 1) * d];
            let mut sq = 0.0f64;
            for &v in x_row {
                let vf = v as f64;
                sq += vf * vf;
            }
            let rstd = (1.0 / ((sq / d as f64) + eps as f64).sqrt()) as f32;
            for i in 0..d {
                o_row[i] = (x_row[i] * rstd * ws[i]) * silu_f32(g_row[i]);
            }
        });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_qwen35_partial_mrope(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    pos_thw: &DenseTensor,
    rotary_dim: usize,
    rope_theta: f32,
    mrope_section: [usize; 3],
    q_out: &mut DenseTensor,
    k_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (batch, h_q, seq_len, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k.dims()[1];
    let half = rotary_dim / 2;
    let pos = read_i32_vec(pos_thw)?;

    let mut inv_freq = vec![0.0f32; half];
    for i in 0..half {
        inv_freq[i] = 1.0f32 / rope_theta.powf((2 * i) as f32 / rotary_dim as f32);
    }
    // Precompute axis selector (0=T, 1=H, 2=W) matching `recomposition_frequencies`
    let mut axis_sel = vec![0usize; half];
    let h_end = (mrope_section[1] * 3).min(half);
    let mut idx = 1usize;
    while idx < h_end {
        axis_sel[idx] = 1;
        idx += 3;
    }
    let w_end = (mrope_section[2] * 3).min(half);
    idx = 2usize;
    while idx < w_end {
        axis_sel[idx] = 2;
        idx += 3;
    }

    // Precompute cos/sin table `[B, S, half]`
    let bs = batch * seq_len;
    let mut cos_tab = vec![0.0f32; bs * half];
    let mut sin_tab = vec![0.0f32; bs * half];
    for bi in 0..batch {
        for si in 0..seq_len {
            let p_off = bi * seq_len + si;
            let p_t = pos[p_off] as f32;
            let p_h = pos[bs + p_off] as f32;
            let p_w = pos[2 * bs + p_off] as f32;
            let p_arr = [p_t, p_h, p_w];
            let base = p_off * half;
            for f in 0..half {
                let ang = p_arr[axis_sel[f]] * inv_freq[f];
                cos_tab[base + f] = ang.cos();
                sin_tab[base + f] = ang.sin();
            }
        }
    }

    let apply_tensor = |src: &[f32], dst: &mut [f32], n_heads: usize| {
        cpu.pool()
            .parallel_for_chunks_mut(&mut dst[..batch * n_heads * seq_len * head_dim], head_dim, 8, |row, out_row| {
                let si = row % seq_len;
                let bh = row / seq_len;
                let bi = bh / n_heads;
                let in_row = &src[row * head_dim..(row + 1) * head_dim];
                let cs_base = (bi * seq_len + si) * half;
                for f in 0..half {
                    let c = cos_tab[cs_base + f];
                    let s = sin_tab[cs_base + f];
                    let x0 = in_row[f];
                    let x1 = in_row[f + half];
                    out_row[f] = x0 * c - x1 * s;
                    out_row[f + half] = x1 * c + x0 * s;
                }
                if rotary_dim < head_dim {
                    out_row[rotary_dim..head_dim].copy_from_slice(&in_row[rotary_dim..head_dim]);
                }
            });
    };

    apply_tensor(q.as_host_f32()?, q_out.as_host_f32_mut()?, h_q);
    apply_tensor(k.as_host_f32()?, k_out.as_host_f32_mut()?, h_kv);
    Ok(())
}

pub fn cpu_qwen35_causal_conv1d_silu(
    cpu: &CpuDevice,
    x: &DenseTensor,
    weight: &DenseTensor,
    conv_state: &mut DenseTensor,
    k: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (batch, channels, seq_len) = (xd[0], xd[1], xd[2]);
    let km1 = k - 1;
    let xs = x.as_host_f32()?;
    let ws = weight.as_host_f32()?;
    let st = conv_state.as_host_f32_mut()?;
    let os = out.as_host_f32_mut()?;

    cpu.pool().parallel_for_2_chunks_mut(
        &mut os[..batch * channels * seq_len],
        seq_len,
        &mut st[..batch * channels * km1],
        km1,
        16,
        |bc, o_seq, st_buf| {
            let ch = bc % channels;
            let x_seq = &xs[bc * seq_len..(bc + 1) * seq_len];
            let w_k = &ws[ch * k..(ch + 1) * k];

            for t in 0..seq_len {
                let mut acc = 0.0f32;
                for j in 0..k {
                    let pos = (t as isize) - (km1 as isize) + (j as isize);
                    let v = if pos < 0 {
                        st_buf[(km1 as isize + pos) as usize]
                    } else {
                        x_seq[pos as usize]
                    };
                    acc += w_k[j] * v;
                }
                o_seq[t] = silu_f32(acc);
            }

            // Update ring buffer to last `km1` raw inputs
            if seq_len >= km1 {
                st_buf.copy_from_slice(&x_seq[seq_len - km1..seq_len]);
            } else {
                let keep = km1 - seq_len;
                for i in 0..keep {
                    st_buf[i] = st_buf[i + seq_len];
                }
                st_buf[keep..km1].copy_from_slice(x_seq);
            }
        },
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_qwen35_gated_deltanet_recurrence(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    a: &DenseTensor,
    b: &DenseTensor,
    a_log: &DenseTensor,
    dt_bias: &DenseTensor,
    state: &mut DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let vd = v.dims();
    let (batch, seq_len, h_k, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_v, d_v) = (vd[2], vd[3]);
    let gva = h_v / h_k;
    let q_scale = 1.0f32 / (d_k as f32).sqrt();

    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let as_ = a.as_host_f32()?;
    let bs_ = b.as_host_f32()?;
    let alogs = a_log.as_host_f32()?;
    let dtbs = dt_bias.as_host_f32()?;
    let sts = state.as_host_f32_mut()?;
    let os = out.as_host_f32_mut()?;

    // Parallel over `(batch, h_v)`: each slot owns `state[bi, hv, :, :]` exclusively!
    // Write into per-(bi, hv) temporary outputs, then scatter into `[B, S, H_v, D_v]`.
    let state_stride = d_k * d_v;
    let mut tmp_out = vec![0.0f32; batch * h_v * seq_len * d_v];

    cpu.pool().parallel_for_2_chunks_mut(
        &mut sts[..batch * h_v * state_stride],
        state_stride,
        &mut tmp_out[..batch * h_v * seq_len * d_v],
        seq_len * d_v,
        1,
        |bhv, s_mat, o_head| {
            let bi = bhv / h_v;
            let hv = bhv % h_v;
            let hk = hv / gva;
            let neg_exp_a = -alogs[hv].exp();
            let dtb = dtbs[hv];

            let mut q_norm = vec![0.0f32; d_k];
            let mut k_norm = vec![0.0f32; d_k];
            let mut kv_mem = vec![0.0f32; d_v];
            let mut delta = vec![0.0f32; d_v];

            for t in 0..seq_len {
                let qk_off = ((bi * seq_len + t) * h_k + hk) * d_k;
                let v_off = ((bi * seq_len + t) * h_v + hv) * d_v;
                let ab_off = (bi * seq_len + t) * h_v + hv;

                // F32 L2-norm(q, eps=1e-6) * (1/sqrt(d_k)) and L2-norm(k, eps=1e-6)
                let mut qsq = 0.0f32;
                let mut ksq = 0.0f32;
                for dk in 0..d_k {
                    let qv = qs[qk_off + dk];
                    let kv = ks[qk_off + dk];
                    qsq += qv * qv;
                    ksq += kv * kv;
                }
                let inv_q = q_scale / (qsq + 1e-6f32).sqrt();
                let inv_k = 1.0f32 / (ksq + 1e-6f32).sqrt();
                for dk in 0..d_k {
                    q_norm[dk] = qs[qk_off + dk] * inv_q;
                    k_norm[dk] = ks[qk_off + dk] * inv_k;
                }

                let beta = 1.0f32 / (1.0f32 + (-bs_[ab_off]).exp());
                let g = neg_exp_a * softplus_f32(as_[ab_off] + dtb);
                let decay = g.exp();

                // 1. Decay state & compute kv_mem[dv] = sum_dk S[dk, dv] * k[dk]
                kv_mem.fill(0.0);
                for dk in 0..d_k {
                    let row = &mut s_mat[dk * d_v..(dk + 1) * d_v];
                    let kk = k_norm[dk];
                    for dv in 0..d_v {
                        let sd = row[dv] * decay;
                        row[dv] = sd;
                        kv_mem[dv] += sd * kk;
                    }
                }

                // 2. Delta rule update: delta[dv] = (v[dv] - kv_mem[dv]) * beta
                for dv in 0..d_v {
                    delta[dv] = (vs[v_off + dv] - kv_mem[dv]) * beta;
                }

                // 3. S[dk, dv] += k[dk] * delta[dv] AND o[t, dv] = sum_dk S[dk, dv] * q[dk]
                let o_t = &mut o_head[t * d_v..(t + 1) * d_v];
                o_t.fill(0.0);
                for dk in 0..d_k {
                    let row = &mut s_mat[dk * d_v..(dk + 1) * d_v];
                    let kk = k_norm[dk];
                    let qq = q_norm[dk];
                    for dv in 0..d_v {
                        let updated = row[dv] + kk * delta[dv];
                        row[dv] = updated;
                        o_t[dv] += updated * qq;
                    }
                }
            }
        },
    );

    // Transpose `[B, H_v, S, D_v]` -> `[B, S, H_v, D_v]`
    for bi in 0..batch {
        for t in 0..seq_len {
            for hv in 0..h_v {
                let src_off = ((bi * h_v + hv) * seq_len + t) * d_v;
                let dst_off = ((bi * seq_len + t) * h_v + hv) * d_v;
                os[dst_off..dst_off + d_v].copy_from_slice(&tmp_out[src_off..src_off + d_v]);
            }
        }
    }
    Ok(())
}

/// CPU direct BF16 / F32 embedding table gather `[vocab, H]` + `ids[N] (U32)` -> F32 `[N, H]`.
pub fn cpu_qwen35_embedding_f32(
    cpu: &CpuDevice,
    table: &DenseTensor,
    ids: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let vocab = table.dims()[0];
    let hidden = table.dims()[1];
    let n_tokens = ids.numel();
    let id_s = ids.as_host_u32()?;
    let os = out.as_host_f32_mut()?;
    match table.dtype() {
        synop_dtype::ScalarDType::BF16 => {
            let raw = table.as_host_bytes()?;
            cpu.pool().parallel_for_chunks_mut(&mut os[..n_tokens * hidden], hidden, 16, |ti, dst| {
                let tid = id_s[ti] as usize;
                if tid >= vocab {
                    dst.fill(0.0);
                    return;
                }
                let row_off = tid * hidden * 2;
                for c in 0..hidden {
                    let b0 = raw[row_off + c * 2] as u16;
                    let b1 = raw[row_off + c * 2 + 1] as u16;
                    let bits = ((b1 << 8) | b0) as u32;
                    dst[c] = f32::from_bits(bits << 16);
                }
            });
            Ok(())
        }
        synop_dtype::ScalarDType::F32 => {
            let ts = table.as_host_f32()?;
            cpu.pool().parallel_for_chunks_mut(&mut os[..n_tokens * hidden], hidden, 16, |ti, dst| {
                let tid = id_s[ti] as usize;
                if tid >= vocab {
                    dst.fill(0.0);
                    return;
                }
                let row_off = tid * hidden;
                dst.copy_from_slice(&ts[row_off..row_off + hidden]);
            });
            Ok(())
        }
        _ => Err(ComputeError::InvalidArgument(
            "qwen35_embedding_f32 requires BF16 or F32 embedding table",
        )),
    }
}
