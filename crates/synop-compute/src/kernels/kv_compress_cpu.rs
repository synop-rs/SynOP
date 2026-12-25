//! Layer 1 Multi-Core CPU Kernels for Model-Agnostic KV-Cache Compression & Head Profiling:
//! - `cpu_obs_window_attn_scores`: causal observation-window attention importance scoring
//! - `cpu_pool1d_importance_scores`: symmetric 1D Max/Avg pooling over token importance scores
//! - `cpu_select_obs_window_from_pooled`: deterministic sink + obs-window pinning + top-K selection
//! - `cpu_gather_kv_by_head_indices`: shared 1D `[K]` or per-head 2D `[H_kv, K]` KV gather
//! - `cpu_rope_with_pos_ids`: full/partial, split-half/interleaved RoPE with arbitrary I32 `pos_ids`
//! - `cpu_compute_head_retrieval_scores`: middle-context attention mass per KV head for head profiling

use std::cmp::Ordering;

use synop_hal::CpuDevice;

use crate::kv_compress_ops::KvPoolKind;
use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

#[inline]
fn read_i32_vec(t: &DenseTensor) -> ComputeResult<Vec<i32>> {
    let bytes = t.as_host_bytes()?;
    if bytes.len() % 4 != 0 {
        return Err(ComputeError::InvalidArgument(
            "I32 tensor byte len not divisible by 4",
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

#[inline]
fn cmp_score_desc(a: &(f32, u32), b: &(f32, u32)) -> Ordering {
    match (a.0.is_nan(), b.0.is_nan()) {
        (true, true) => a.1.cmp(&b.1),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)),
    }
}

/// Computes observation-window causal attention importance scores `[H_kv, S]` (F32).
#[allow(clippy::too_many_arguments)]
pub fn cpu_obs_window_attn_scores(
    cpu: &CpuDevice,
    q_shd: &DenseTensor,
    k_shd: &DenseTensor,
    obs_window: usize,
    scale: f32,
    logit_softcap: Option<f32>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q_shd.dims();
    let (s, h_q, d) = (qd[0], qd[1], qd[2]);
    let h_kv = k_shd.dims()[1];
    let group = h_q / h_kv;
    let w_obs = obs_window.min(s);
    let q_start = s - w_obs;
    let inv_norm = 1.0f64 / ((w_obs * group) as f64);

    let qs = q_shd.as_host_f32()?;
    let ks = k_shd.as_host_f32()?;
    let os = out.as_host_f32_mut()?;

    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..h_kv * s], s, 1, |kv_hi, out_row| {
            let mut acc = vec![0.0f64; s];
            let mut logits = vec![0.0f32; s];
            for g in 0..group {
                let hq = kv_hi * group + g;
                for tq in q_start..s {
                    let q_off = (tq * h_q + hq) * d;
                    let q_vec = &qs[q_off..q_off + d];
                    let mut max_l = f32::NEG_INFINITY;
                    for (tk, logit_slot) in logits.iter_mut().enumerate().take(tq + 1) {
                        let k_off = (tk * h_kv + kv_hi) * d;
                        let k_vec = &ks[k_off..k_off + d];
                        let mut dot = 0.0f32;
                        for di in 0..d {
                            dot += q_vec[di] * k_vec[di];
                        }
                        let mut sc = dot * scale;
                        if let Some(cap) = logit_softcap {
                            if cap > 0.0 {
                                sc = cap * (sc / cap).tanh();
                            }
                        }
                        *logit_slot = sc;
                        if sc > max_l {
                            max_l = sc;
                        }
                    }
                    if max_l.is_finite() {
                        let mut sum_e = 0.0f64;
                        for logit in logits.iter_mut().take(tq + 1) {
                            let e = (*logit - max_l).exp();
                            *logit = e;
                            sum_e += e as f64;
                        }
                        if sum_e > 0.0 && sum_e.is_finite() {
                            let inv_sum = 1.0f64 / sum_e;
                            for tk in 0..=tq {
                                acc[tk] += (logits[tk] as f64) * inv_sum;
                            }
                        }
                    }
                }
            }
            for tk in 0..s {
                out_row[tk] = (acc[tk] * inv_norm) as f32;
            }
        });
    Ok(())
}

/// Applies symmetric 1D pooling (`Max` or `Avg`, `padding = pool_kernel / 2`) on `[H, S]` (F32).
pub fn cpu_pool1d_importance_scores(
    cpu: &CpuDevice,
    scores_hs: &DenseTensor,
    pool_kernel: usize,
    pool_kind: KvPoolKind,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let sd = scores_hs.dims();
    let (h, s) = (sd[0], sd[1]);
    let xs = scores_hs.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let pad = (pool_kernel / 2) as isize;
    let s_isize = s as isize;
    let inv_k = 1.0f32 / (pool_kernel as f32);

    cpu.pool()
        .parallel_for_slice_mut(&mut os[..h * s], 1024, |start, dst| {
            for (k_off, slot) in dst.iter_mut().enumerate() {
                let idx = start + k_off;
                let hi = idx / s;
                let pos = (idx % s) as isize;
                let row = &xs[hi * s..(hi + 1) * s];
                match pool_kind {
                    KvPoolKind::Max => {
                        let mut has_val = false;
                        let mut best = 0.0f32;
                        for j in 0..pool_kernel {
                            let sp = pos + (j as isize) - pad;
                            if sp >= 0 && sp < s_isize {
                                let v = row[sp as usize];
                                if !has_val || v > best {
                                    best = v;
                                    has_val = true;
                                }
                            }
                        }
                        *slot = best;
                    }
                    KvPoolKind::Avg => {
                        let mut sum = 0.0f32;
                        for j in 0..pool_kernel {
                            let sp = pos + (j as isize) - pad;
                            if sp >= 0 && sp < s_isize {
                                sum += row[sp as usize];
                            }
                        }
                        *slot = sum * inv_k;
                    }
                }
            }
        });
    Ok(())
}

/// Selects strictly ascending kept token indices `[h_eff * k_keep]` (`U32`) from pooled scores
/// `[h_eff, s]`, pinning sinks `[0..sink_n]` and trailing obs window `[s - w_obs..s]`.
pub fn cpu_select_obs_window_from_pooled(
    cpu: Option<&CpuDevice>,
    pooled_scores: &[f32],
    h_eff: usize,
    s: usize,
    sink_n: usize,
    w_obs: usize,
    k_keep: usize,
) -> Vec<u32> {
    let mut out = vec![0u32; h_eff * k_keep];

    let fill_row = |hi: usize, dst: &mut [u32]| {
        if k_keep >= s {
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = i as u32;
            }
            return;
        }
        if w_obs >= k_keep {
            let tail_start = s - k_keep;
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = (tail_start + i) as u32;
            }
            return;
        }
        if sink_n + w_obs >= k_keep {
            let keep_sinks = k_keep - w_obs;
            for (i, slot) in dst.iter_mut().enumerate().take(keep_sinks) {
                *slot = i as u32;
            }
            let obs_start = s - w_obs;
            for i in 0..w_obs {
                dst[keep_sinks + i] = (obs_start + i) as u32;
            }
            return;
        }

        let obs_start = s - w_obs;
        let k_mid = k_keep - sink_n - w_obs;
        let row = &pooled_scores[hi * s..(hi + 1) * s];
        let mut cands: Vec<(f32, u32)> = (sink_n..obs_start)
            .map(|t| (row[t], t as u32))
            .collect();
        if k_mid < cands.len() {
            cands.select_nth_unstable_by(k_mid, cmp_score_desc);
            cands.truncate(k_mid);
        }
        let mut mid_ids: Vec<u32> = cands.into_iter().map(|(_, idx)| idx).collect();
        mid_ids.sort_unstable();

        for (i, slot) in dst.iter_mut().enumerate().take(sink_n) {
            *slot = i as u32;
        }
        dst[sink_n..sink_n + k_mid].copy_from_slice(&mid_ids);
        for i in 0..w_obs {
            dst[sink_n + k_mid + i] = (obs_start + i) as u32;
        }
    };

    if let Some(dev) = cpu {
        if h_eff > 1 {
            dev.pool()
                .parallel_for_chunks_mut(&mut out[..h_eff * k_keep], k_keep, 1, fill_row);
            return out;
        }
    }
    for hi in 0..h_eff {
        fill_row(hi, &mut out[hi * k_keep..(hi + 1) * k_keep]);
    }
    out
}

/// Gathers `x_shd: [S, H_kv, D]` by shared 1D `[K]` or per-head 2D `[H_kv, K]` U32 indices -> `[K, H_kv, D]`.
pub fn cpu_gather_kv_by_head_indices(
    cpu: &CpuDevice,
    x_shd: &DenseTensor,
    indices: &DenseTensor,
    per_head: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x_shd.dims();
    let (s, h_kv, d) = (xd[0], xd[1], xd[2]);
    let k_keep = out.dims()[0];
    let xs = x_shd.as_host_f32()?;
    let idxs = indices.as_host_u32()?;
    for &idx in idxs {
        if (idx as usize) >= s {
            return Err(ComputeError::InvalidArgument(
                "gather_kv_by_head_indices: index out of bounds",
            ));
        }
    }
    let os = out.as_host_f32_mut()?;
    let total_jh = k_keep * h_kv;

    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..total_jh * d], d, 16, |jh, dst_vec| {
            let ji = jh / h_kv;
            let hi = jh % h_kv;
            let src_t = if per_head {
                idxs[hi * k_keep + ji] as usize
            } else {
                idxs[ji] as usize
            };
            let src_off = (src_t * h_kv + hi) * d;
            dst_vec.copy_from_slice(&xs[src_off..src_off + d]);
        });
    Ok(())
}

/// Applies RoPE with arbitrary I32 `pos_ids` (`[S]` or `[B, S]`) on `x_bhsd: [B, H, S, D]` (F32).
#[allow(clippy::too_many_arguments)]
pub fn cpu_rope_with_pos_ids(
    cpu: &CpuDevice,
    x_bhsd: &DenseTensor,
    pos_ids: &DenseTensor,
    rope_dim: usize,
    theta: f32,
    interleaved: bool,
    pos_batched: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x_bhsd.dims();
    let (b, h, s, d) = (xd[0], xd[1], xd[2], xd[3]);
    let half = rope_dim / 2;
    let pos = read_i32_vec(pos_ids)?;

    let mut inv_freq = vec![0.0f32; half];
    for (p, slot) in inv_freq.iter_mut().enumerate() {
        *slot = 1.0f32 / theta.powf((2 * p) as f32 / (rope_dim as f32));
    }

    let pos_batches = if pos_batched { b } else { 1 };
    let mut cos_tab = vec![0.0f32; pos_batches * s * half];
    let mut sin_tab = vec![0.0f32; pos_batches * s * half];
    for pb in 0..pos_batches {
        for si in 0..s {
            let p_val = pos[pb * s + si] as f32;
            let base = (pb * s + si) * half;
            for f in 0..half {
                let (sn, cs) = (p_val * inv_freq[f]).sin_cos();
                cos_tab[base + f] = cs;
                sin_tab[base + f] = sn;
            }
        }
    }

    let xs = x_bhsd.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let total_rows = b * h * s;

    cpu.pool()
        .parallel_for_chunks_mut(&mut ys[..total_rows * d], d, 16, |row, out_row| {
            let si = row % s;
            let bh = row / s;
            let bi = bh / h;
            let p_batch = if pos_batched { bi } else { 0 };
            let cs_base = (p_batch * s + si) * half;
            let in_row = &xs[row * d..(row + 1) * d];
            if interleaved {
                for p in 0..half {
                    let c = cos_tab[cs_base + p];
                    let sn = sin_tab[cs_base + p];
                    let x0 = in_row[2 * p];
                    let x1 = in_row[2 * p + 1];
                    out_row[2 * p] = x0 * c - x1 * sn;
                    out_row[2 * p + 1] = x0 * sn + x1 * c;
                }
            } else {
                for p in 0..half {
                    let c = cos_tab[cs_base + p];
                    let sn = sin_tab[cs_base + p];
                    let x0 = in_row[p];
                    let x1 = in_row[p + half];
                    out_row[p] = x0 * c - x1 * sn;
                    out_row[p + half] = x0 * sn + x1 * c;
                }
            }
            if rope_dim < d {
                out_row[rope_dim..d].copy_from_slice(&in_row[rope_dim..d]);
            }
        });
    Ok(())
}

/// Computes per-KV-head retrieval scores `[H_kv]` (F32 in `[0.0, 1.0]`) as average attention mass
/// in `[sink_tokens, t_q.saturating_sub(recent_window))` over tail `W_obs` queries and GQA group.
#[allow(clippy::too_many_arguments)]
pub fn cpu_compute_head_retrieval_scores(
    cpu: &CpuDevice,
    q_shd: &DenseTensor,
    k_shd: &DenseTensor,
    obs_window: usize,
    sink_tokens: usize,
    recent_window: usize,
    scale: f32,
    logit_softcap: Option<f32>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q_shd.dims();
    let (s, h_q, d) = (qd[0], qd[1], qd[2]);
    let h_kv = k_shd.dims()[1];
    let group = h_q / h_kv;
    let w_obs = obs_window.min(s);
    let q_start = s - w_obs;
    let inv_norm = 1.0f64 / ((w_obs * group) as f64);

    let qs = q_shd.as_host_f32()?;
    let ks = k_shd.as_host_f32()?;
    let os = out.as_host_f32_mut()?;

    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..h_kv], 1, 1, |kv_hi, out_slot| {
            let mut logits = vec![0.0f32; s];
            let mut total_mid_mass = 0.0f64;
            for g in 0..group {
                let hq = kv_hi * group + g;
                for tq in q_start..s {
                    let mid_end = tq.saturating_sub(recent_window);
                    if mid_end <= sink_tokens {
                        continue;
                    }
                    let q_off = (tq * h_q + hq) * d;
                    let q_vec = &qs[q_off..q_off + d];
                    let mut max_l = f32::NEG_INFINITY;
                    for (tk, logit_slot) in logits.iter_mut().enumerate().take(tq + 1) {
                        let k_off = (tk * h_kv + kv_hi) * d;
                        let k_vec = &ks[k_off..k_off + d];
                        let mut dot = 0.0f32;
                        for di in 0..d {
                            dot += q_vec[di] * k_vec[di];
                        }
                        let mut sc = dot * scale;
                        if let Some(cap) = logit_softcap {
                            if cap > 0.0 {
                                sc = cap * (sc / cap).tanh();
                            }
                        }
                        *logit_slot = sc;
                        if sc > max_l {
                            max_l = sc;
                        }
                    }
                    if max_l.is_finite() {
                        let mut sum_e = 0.0f64;
                        for logit in logits.iter_mut().take(tq + 1) {
                            let e = (*logit - max_l).exp();
                            *logit = e;
                            sum_e += e as f64;
                        }
                        if sum_e > 0.0 && sum_e.is_finite() {
                            let mut mid_e = 0.0f64;
                            for &e in &logits[sink_tokens..mid_end] {
                                mid_e += e as f64;
                            }
                            total_mid_mass += mid_e / sum_e;
                        }
                    }
                }
            }
            out_slot[0] = ((total_mid_mass * inv_norm) as f32).clamp(0.0, 1.0);
        });
    Ok(())
}
