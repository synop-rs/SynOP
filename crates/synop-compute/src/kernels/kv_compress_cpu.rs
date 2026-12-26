//! Layer 1 Multi-Core CPU Kernels for Model-Agnostic KV-Cache Compression, Head Profiling,
//! and Dynamic Block-Sparse PagedAttention Bounding-Box Primitives:
//! - `cpu_obs_window_attn_scores`: causal observation-window attention importance scoring
//! - `cpu_pool1d_importance_scores`: symmetric 1D Max/Avg pooling over token importance scores
//! - `cpu_select_obs_window_from_pooled`: deterministic sink + obs-window pinning + top-K selection
//! - `cpu_gather_kv_by_head_indices`: shared 1D `[K]` or per-head 2D `[H_kv, K]` KV gather
//! - `cpu_rope_with_pos_ids`: full/partial, split-half/interleaved RoPE with arbitrary I32 `pos_ids`
//! - `cpu_compute_head_retrieval_scores`: middle-context attention mass per KV head for head profiling
//! - `cpu_paged_kv_block_minmax_reset`: resets physical KV-block bounding boxes to `(+f32::MAX, -f32::MAX)`
//! - `cpu_paged_kv_block_minmax_update`: race-free incremental bounding-box min/max update via `slot_mapping`
//! - `cpu_quest_block_sparse_scores`: exact GQA-group bounding-box upper-bound block relevance scoring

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

/// Resets `[bid, :, :]` entries in `k_block_min` / `k_block_max` (`[num_blocks, H_kv, D]`, F32)
/// to `(+f32::MAX, -f32::MAX)` for each non-negative `bid` in `block_ids: [R]` (I32).
pub fn cpu_paged_kv_block_minmax_reset(
    cpu: &CpuDevice,
    block_ids: &DenseTensor,
    k_block_min: &mut DenseTensor,
    k_block_max: &mut DenseTensor,
) -> ComputeResult<()> {
    let md = k_block_min.dims();
    let (num_blocks, h_kv, d) = (md[0], md[1], md[2]);
    let ids = read_i32_vec(block_ids)?;

    let mut reset_mask = vec![false; num_blocks];
    let mut valid_bids = Vec::with_capacity(ids.len());
    for &raw_bid in &ids {
        if raw_bid < 0 {
            continue;
        }
        let bid = raw_bid as usize;
        if bid >= num_blocks {
            return Err(ComputeError::InvalidArgument(
                "paged_kv_block_minmax_reset: block_id out of bounds",
            ));
        }
        if !reset_mask[bid] {
            reset_mask[bid] = true;
            valid_bids.push(bid);
        }
    }
    if valid_bids.is_empty() {
        return Ok(());
    }

    let stride = h_kv * d;
    let min_s = k_block_min.as_host_f32_mut()?;
    let max_s = k_block_max.as_host_f32_mut()?;

    if valid_bids.len() * stride >= 32_768 && num_blocks <= valid_bids.len() * 4 {
        cpu.pool().parallel_for_2_chunks_mut(
            &mut min_s[..num_blocks * stride],
            stride,
            &mut max_s[..num_blocks * stride],
            stride,
            4,
            |bid, min_blk, max_blk| {
                if reset_mask[bid] {
                    min_blk.fill(f32::MAX);
                    max_blk.fill(-f32::MAX);
                }
            },
        );
    } else {
        for &bid in &valid_bids {
            let off = bid * stride;
            min_s[off..off + stride].fill(f32::MAX);
            max_s[off..off + stride].fill(-f32::MAX);
        }
    }
    Ok(())
}

/// Race-free incremental bounding-box min/max update of `k_block_min`/`k_block_max`
/// (`[num_blocks, H_kv, D]`, F32) from `k_new` (`[N, H_kv, D]`, F32) via `slot_mapping` (`[N]`, I32).
pub fn cpu_paged_kv_block_minmax_update(
    cpu: &CpuDevice,
    k_new: &DenseTensor,
    slot_mapping: &DenseTensor,
    block_size: usize,
    k_block_min: &mut DenseTensor,
    k_block_max: &mut DenseTensor,
) -> ComputeResult<()> {
    let kd = k_new.dims();
    let (n, h_kv, d) = (kd[0], kd[1], kd[2]);
    let num_blocks = k_block_min.dims()[0];
    let slots = read_i32_vec(slot_mapping)?;

    let mut token_bids: Vec<Option<usize>> = Vec::with_capacity(n);
    let mut active_tokens = 0usize;
    for &slot in &slots {
        if slot < 0 {
            token_bids.push(None);
        } else {
            let bid = (slot as usize) / block_size;
            if bid >= num_blocks {
                return Err(ComputeError::InvalidArgument(
                    "paged_kv_block_minmax_update: slot block_id out of bounds",
                ));
            }
            token_bids.push(Some(bid));
            active_tokens += 1;
        }
    }
    if active_tokens == 0 {
        return Ok(());
    }

    let stride = h_kv * d;
    let kn = k_new.as_host_f32()?;
    let min_s = k_block_min.as_host_f32_mut()?;
    let max_s = k_block_max.as_host_f32_mut()?;

    #[inline]
    fn accumulate_token(src: &[f32], dst_min: &mut [f32], dst_max: &mut [f32]) {
        for i in 0..src.len() {
            let v = src[i];
            if v.is_nan() {
                continue;
            }
            if v < dst_min[i] || dst_min[i].is_nan() {
                dst_min[i] = v;
            }
            if v > dst_max[i] || dst_max[i].is_nan() {
                dst_max[i] = v;
            }
        }
    }

    if active_tokens >= 4 && active_tokens * stride >= 32_768 && num_blocks <= active_tokens * 4 {
        let mut per_block: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
        for (tok, maybe_bid) in token_bids.iter().enumerate() {
            if let Some(bid) = *maybe_bid {
                per_block[bid].push(tok);
            }
        }
        cpu.pool().parallel_for_2_chunks_mut(
            &mut min_s[..num_blocks * stride],
            stride,
            &mut max_s[..num_blocks * stride],
            stride,
            1,
            |bid, dst_min, dst_max| {
                for &tok in &per_block[bid] {
                    let src = &kn[tok * stride..(tok + 1) * stride];
                    accumulate_token(src, dst_min, dst_max);
                }
            },
        );
    } else {
        for (tok, maybe_bid) in token_bids.iter().enumerate() {
            let Some(bid) = *maybe_bid else {
                continue;
            };
            let src = &kn[tok * stride..(tok + 1) * stride];
            let dst_off = bid * stride;
            accumulate_token(
                src,
                &mut min_s[dst_off..dst_off + stride],
                &mut max_s[dst_off..dst_off + stride],
            );
        }
    }
    Ok(())
}

/// Computes exact GQA-group bounding-box upper-bound block relevance scores `[B, H_kv, max_blocks]` (F32).
#[allow(clippy::too_many_arguments)]
pub fn cpu_quest_block_sparse_scores(
    cpu: &CpuDevice,
    q_bhd: &DenseTensor,
    k_block_min: &DenseTensor,
    k_block_max: &DenseTensor,
    block_tables: &DenseTensor,
    num_blocks_per_seq: &DenseTensor,
    scale: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q_bhd.dims();
    let (b, h_q, d) = (qd[0], qd[1], qd[2]);
    let md = k_block_min.dims();
    let (num_blocks, h_kv) = (md[0], md[1]);
    let max_blocks = block_tables.dims()[1];
    let group = h_q / h_kv;

    let bt = read_i32_vec(block_tables)?;
    let nblk = read_i32_vec(num_blocks_per_seq)?;
    let qs = q_bhd.as_host_f32()?;
    let kmin = k_block_min.as_host_f32()?;
    let kmax = k_block_max.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let total = b * h_kv * max_blocks;

    cpu.pool()
        .parallel_for_slice_mut(&mut os[..total], 64, |start, dst| {
            for (off, slot) in dst.iter_mut().enumerate() {
                let idx = start + off;
                let j = idx % max_blocks;
                let bh = idx / max_blocks;
                let hkv = bh % h_kv;
                let bi = bh / h_kv;

                let valid_blocks = nblk[bi];
                if valid_blocks <= 0 || j >= (valid_blocks as usize) {
                    *slot = -1.0e30f32;
                    continue;
                }
                let raw_bid = bt[bi * max_blocks + j];
                if raw_bid < 0 || (raw_bid as usize) >= num_blocks {
                    *slot = -1.0e30f32;
                    continue;
                }
                let bid = raw_bid as usize;
                let kb_off = (bid * h_kv + hkv) * d;
                let kmin_vec = &kmin[kb_off..kb_off + d];
                let kmax_vec = &kmax[kb_off..kb_off + d];
                if kmin_vec[0] > kmax_vec[0] {
                    *slot = 1.0e30f32;
                    continue;
                }

                let mut best_s = 0.0f32;
                for g in 0..group {
                    let hq = hkv * group + g;
                    let q_off = (bi * h_q + hq) * d;
                    let q_vec = &qs[q_off..q_off + d];
                    let mut acc = 0.0f32;
                    for di in 0..d {
                        let qv = q_vec[di];
                        let p0 = qv * kmin_vec[di];
                        let p1 = qv * kmax_vec[di];
                        acc += if p0 >= p1 { p0 } else { p1 };
                    }
                    let s_hq = acc * scale;
                    if g == 0 || s_hq > best_s {
                        best_s = s_hq;
                    }
                }
                *slot = best_s;
            }
        });
    Ok(())
}
