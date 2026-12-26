//! Layer 1 Multi-Core CPU Kernels for Multimodal Spatiotemporal, Semantic Block-Sparse,
//! Outlier-Smoothed Quantized Attention, Token-and-Duration Transducer, and Orthonormal
//! Spectral Action Codec Primitives.

use std::sync::atomic::{AtomicU64, Ordering};

use synop_dtype::ScalarDType;
use synop_hal::CpuDevice;

use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

/// Computes `band(dt) = (base_band_width >> floor_log2(dt + 1)).max(1)`.
#[inline]
pub fn radial_band_for_dt(base_band_width: usize, dt: usize) -> usize {
    let x = dt.saturating_add(1);
    let shift = usize::BITS - 1 - x.leading_zeros();
    base_band_width.checked_shr(shift).unwrap_or(0).max(1)
}

/// Exact analytical active attention density in `(0, 1]` for radial spatiotemporal decay.
pub fn radial_spatiotemporal_density(
    frames: usize,
    spatial_tokens: usize,
    base_band_width: usize,
    causal_temporal: bool,
) -> f32 {
    let s = spatial_tokens as u128;
    let s2 = s * s;
    let band_pairs = |band: usize| -> u128 {
        if band + 1 >= spatial_tokens {
            s2
        } else {
            let rem = (spatial_tokens - 1 - band) as u128;
            s2 - rem * (rem + 1)
        }
    };

    let mut active: u128 = (frames as u128) * band_pairs(radial_band_for_dt(base_band_width, 0));
    for dt in 1..frames {
        let frame_pairs = (frames - dt) as u128;
        let mult = if causal_temporal { 1u128 } else { 2u128 };
        active += mult * frame_pairs * band_pairs(radial_band_for_dt(base_band_width, dt));
    }
    let n = (frames as u128) * s;
    let total = n * n;
    ((active as f64) / (total as f64)).clamp(0.0, 1.0) as f32
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_radial_spatiotemporal_attn(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    frames: usize,
    spatial_tokens: usize,
    base_band_width: usize,
    causal_temporal: bool,
    out: &mut DenseTensor,
) -> ComputeResult<f32> {
    let qd = q.dims();
    let (batch, h_q, n, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k.dims()[1];
    let gqa = h_q / h_kv;
    let scale = 1.0f64 / (head_dim as f64).sqrt();

    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let total_rows = batch * h_q * n;

    // Precompute spatial band per temporal distance `dt in 0..frames`
    let bands: Vec<usize> = (0..frames)
        .map(|dt| radial_band_for_dt(base_band_width, dt))
        .collect();

    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..total_rows * head_dim], head_dim, 8, |row, o_row| {
            let q_idx = row % n;
            let bh_q = row / n;
            let bi = bh_q / h_q;
            let hi = bh_q % h_q;
            let kv_hi = hi / gqa;
            let bh_kv = bi * h_kv + kv_hi;

            let t_q = q_idx / spatial_tokens;
            let s_q = q_idx % spatial_tokens;
            let t_end = if causal_temporal { t_q + 1 } else { frames };

            let q_row = &qs[row * head_dim..(row + 1) * head_dim];
            let kv_head_off = bh_kv * n * head_dim;

            let mut acc = vec![0.0f64; head_dim];
            let mut has_any = false;
            let mut m_max = 0.0f64;
            let mut l_sum = 0.0f64;

            for t_k in 0..t_end {
                let dt = t_q.abs_diff(t_k);
                let band = bands[dt];
                let s_lo = s_q.saturating_sub(band);
                let s_hi = (s_q + band).min(spatial_tokens - 1);
                let frame_base = t_k * spatial_tokens;

                for s_k in s_lo..=s_hi {
                    let k_idx = frame_base + s_k;
                    let k_off = kv_head_off + k_idx * head_dim;
                    let k_row = &ks[k_off..k_off + head_dim];
                    let v_row = &vs[k_off..k_off + head_dim];

                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        dot += (q_row[d] as f64) * (k_row[d] as f64);
                    }
                    let score = dot * scale;

                    if !has_any {
                        has_any = true;
                        m_max = score;
                        l_sum = 1.0;
                        for d in 0..head_dim {
                            acc[d] = v_row[d] as f64;
                        }
                    } else if score > m_max {
                        let alpha = (m_max - score).exp();
                        l_sum = l_sum * alpha + 1.0;
                        m_max = score;
                        for d in 0..head_dim {
                            acc[d] = acc[d] * alpha + (v_row[d] as f64);
                        }
                    } else {
                        let p = (score - m_max).exp();
                        l_sum += p;
                        for d in 0..head_dim {
                            acc[d] += p * (v_row[d] as f64);
                        }
                    }
                }
            }

            if has_any && l_sum > 0.0 {
                let inv_l = 1.0 / l_sum;
                for d in 0..head_dim {
                    o_row[d] = (acc[d] * inv_l) as f32;
                }
            } else {
                o_row.fill(0.0);
            }
        });

    Ok(radial_spatiotemporal_density(
        frames,
        spatial_tokens,
        base_band_width,
        causal_temporal,
    ))
}

struct SemanticClusters {
    centroids: Vec<f32>,
    assign: Vec<usize>,
    offsets: Vec<usize>,
    perm: Vec<usize>,
    k_perm: Vec<f32>,
    v_perm: Vec<f32>,
}

fn build_semantic_clusters(
    k_head: &[f32],
    v_head: &[f32],
    n: usize,
    d: usize,
    num_clusters: usize,
    kmeans_iters: usize,
) -> SemanticClusters {
    let mut centroids = vec![0.0f32; num_clusters * d];
    for c in 0..num_clusters {
        let init_idx = (c * n) / num_clusters;
        centroids[c * d..(c + 1) * d].copy_from_slice(&k_head[init_idx * d..(init_idx + 1) * d]);
    }

    let mut sum_buf = vec![0.0f64; num_clusters * d];
    let mut counts = vec![0usize; num_clusters];

    for _ in 0..kmeans_iters {
        sum_buf.fill(0.0);
        counts.fill(0);
        for i in 0..n {
            let ki = &k_head[i * d..(i + 1) * d];
            let mut best_c = 0usize;
            let mut best_dist = f64::INFINITY;
            for c in 0..num_clusters {
                let cc = &centroids[c * d..(c + 1) * d];
                let mut dist2 = 0.0f64;
                for m in 0..d {
                    let diff = (ki[m] as f64) - (cc[m] as f64);
                    dist2 += diff * diff;
                }
                if dist2 < best_dist {
                    best_dist = dist2;
                    best_c = c;
                }
            }
            counts[best_c] += 1;
            let dst = &mut sum_buf[best_c * d..(best_c + 1) * d];
            for m in 0..d {
                dst[m] += ki[m] as f64;
            }
        }
        for c in 0..num_clusters {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f64);
                let src = &sum_buf[c * d..(c + 1) * d];
                let dst = &mut centroids[c * d..(c + 1) * d];
                for m in 0..d {
                    dst[m] = (src[m] * inv) as f32;
                }
            }
        }
    }

    // Final assignment and CSR permutation preserving ascending token index within each cluster
    let mut assign = vec![0usize; n];
    counts.fill(0);
    for (i, slot) in assign.iter_mut().enumerate().take(n) {
        let ki = &k_head[i * d..(i + 1) * d];
        let mut best_c = 0usize;
        let mut best_dist = f64::INFINITY;
        for c in 0..num_clusters {
            let cc = &centroids[c * d..(c + 1) * d];
            let mut dist2 = 0.0f64;
            for m in 0..d {
                let diff = (ki[m] as f64) - (cc[m] as f64);
                dist2 += diff * diff;
            }
            if dist2 < best_dist {
                best_dist = dist2;
                best_c = c;
            }
        }
        *slot = best_c;
        counts[best_c] += 1;
    }

    let mut offsets = vec![0usize; num_clusters + 1];
    let mut cursor = vec![0usize; num_clusters];
    let mut acc = 0usize;
    for c in 0..num_clusters {
        offsets[c] = acc;
        cursor[c] = acc;
        acc += counts[c];
    }
    offsets[num_clusters] = acc;

    let mut perm = vec![0usize; n];
    let mut k_perm = vec![0.0f32; n * d];
    let mut v_perm = vec![0.0f32; n * d];
    for (i, &c) in assign.iter().enumerate().take(n) {
        let pos = cursor[c];
        cursor[c] += 1;
        perm[pos] = i;
        k_perm[pos * d..(pos + 1) * d].copy_from_slice(&k_head[i * d..(i + 1) * d]);
        v_perm[pos * d..(pos + 1) * d].copy_from_slice(&v_head[i * d..(i + 1) * d]);
    }

    SemanticClusters {
        centroids,
        assign,
        offsets,
        perm,
        k_perm,
        v_perm,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_svg2_semantic_block_sparse_attn(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    num_clusters: usize,
    top_k_clusters: usize,
    kmeans_iters: usize,
    causal: bool,
    out: &mut DenseTensor,
) -> ComputeResult<f32> {
    let qd = q.dims();
    let (batch, h_q, n, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k.dims()[1];
    let gqa = h_q / h_kv;
    let scale = 1.0f64 / (head_dim as f64).sqrt();

    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let os = out.as_host_f32_mut()?;

    // Build deterministic semantic clusters per (batch, h_kv)
    let kv_heads = batch * h_kv;
    let head_elems = n * head_dim;
    let mut clusters: Vec<Option<SemanticClusters>> = (0..kv_heads).map(|_| None).collect();
    cpu.pool()
        .parallel_for_slice_mut(&mut clusters, 1, |start, slots| {
            for (off, slot) in slots.iter_mut().enumerate() {
                let bh_kv = start + off;
                let k_head = &ks[bh_kv * head_elems..(bh_kv + 1) * head_elems];
                let v_head = &vs[bh_kv * head_elems..(bh_kv + 1) * head_elems];
                *slot = Some(build_semantic_clusters(
                    k_head,
                    v_head,
                    n,
                    head_dim,
                    num_clusters,
                    kmeans_iters,
                ));
            }
        });

    let total_active = AtomicU64::new(0);
    let q_heads = batch * h_q;
    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..q_heads * head_elems], head_elems, 1, |bh_q, o_head| {
            let bi = bh_q / h_q;
            let hi = bh_q % h_q;
            let kv_hi = hi / gqa;
            let bh_kv = bi * h_kv + kv_hi;
            let Some(cl) = clusters[bh_kv].as_ref() else {
                o_head.fill(0.0);
                return;
            };

            let q_head = &qs[bh_q * head_elems..(bh_q + 1) * head_elems];
            let mut out_perm = vec![0.0f32; head_elems];
            let mut c_scores = vec![0.0f64; num_clusters];
            let mut eligible = vec![false; num_clusters];
            let mut selected = vec![false; num_clusters];
            let mut acc = vec![0.0f64; head_dim];
            let mut head_active = 0u64;

            // Attend in densified permuted query order, then scatter back to original token order
            for q_pos in 0..n {
                let q_orig = cl.perm[q_pos];
                let q_row = &q_head[q_orig * head_dim..(q_orig + 1) * head_dim];

                for c in 0..num_clusters {
                    let start = cl.offsets[c];
                    let end = cl.offsets[c + 1];
                    let is_elig = end > start && (!causal || cl.perm[start] <= q_orig);
                    eligible[c] = is_elig;
                    selected[c] = false;
                    if is_elig {
                        let cc = &cl.centroids[c * head_dim..(c + 1) * head_dim];
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += (q_row[d] as f64) * (cc[d] as f64);
                        }
                        c_scores[c] = dot * scale;
                    }
                }

                for _ in 0..top_k_clusters {
                    let mut best: Option<(usize, f64)> = None;
                    for c in 0..num_clusters {
                        if eligible[c] && !selected[c] {
                            let s = c_scores[c];
                            if best.is_none_or(|(_, bs)| s > bs) {
                                best = Some((c, s));
                            }
                        }
                    }
                    if let Some((bc, _)) = best {
                        selected[bc] = true;
                    } else {
                        break;
                    }
                }
                // Always include self-cluster to strictly guarantee non-empty attention
                selected[cl.assign[q_orig]] = true;

                let mut has_any = false;
                let mut m_max = 0.0f64;
                let mut l_sum = 0.0f64;
                acc.fill(0.0);

                for c in 0..num_clusters {
                    if !selected[c] {
                        continue;
                    }
                    let start = cl.offsets[c];
                    let end = cl.offsets[c + 1];
                    for pos in start..end {
                        let k_orig = cl.perm[pos];
                        if causal && k_orig > q_orig {
                            break;
                        }
                        let k_row = &cl.k_perm[pos * head_dim..(pos + 1) * head_dim];
                        let v_row = &cl.v_perm[pos * head_dim..(pos + 1) * head_dim];

                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += (q_row[d] as f64) * (k_row[d] as f64);
                        }
                        let score = dot * scale;
                        head_active += 1;

                        if !has_any {
                            has_any = true;
                            m_max = score;
                            l_sum = 1.0;
                            for d in 0..head_dim {
                                acc[d] = v_row[d] as f64;
                            }
                        } else if score > m_max {
                            let alpha = (m_max - score).exp();
                            l_sum = l_sum * alpha + 1.0;
                            m_max = score;
                            for d in 0..head_dim {
                                acc[d] = acc[d] * alpha + (v_row[d] as f64);
                            }
                        } else {
                            let p = (score - m_max).exp();
                            l_sum += p;
                            for d in 0..head_dim {
                                acc[d] += p * (v_row[d] as f64);
                            }
                        }
                    }
                }

                let dst_perm = &mut out_perm[q_pos * head_dim..(q_pos + 1) * head_dim];
                if has_any && l_sum > 0.0 {
                    let inv_l = 1.0 / l_sum;
                    for d in 0..head_dim {
                        dst_perm[d] = (acc[d] * inv_l) as f32;
                    }
                } else {
                    dst_perm.fill(0.0);
                }
            }

            // Scatter back into original token order
            for q_pos in 0..n {
                let q_orig = cl.perm[q_pos];
                o_head[q_orig * head_dim..(q_orig + 1) * head_dim]
                    .copy_from_slice(&out_perm[q_pos * head_dim..(q_pos + 1) * head_dim]);
            }
            total_active.fetch_add(head_active, Ordering::Relaxed);
        });

    let active = total_active.load(Ordering::Relaxed);
    let total_possible = (batch as f64) * (h_q as f64) * (n as f64) * (n as f64);
    Ok(((active as f64) / total_possible).clamp(0.0, 1.0) as f32)
}

fn quantize_blocks_symmetric_i8(
    src: &[f32],
    channel_mean: Option<&[f64]>,
    n: usize,
    head_dim: usize,
    block_size: usize,
) -> (Vec<i8>, Vec<f32>) {
    let num_blocks = n.div_ceil(block_size);
    let mut dst = vec![0i8; n * head_dim];
    let mut scales = vec![1e-8f32; num_blocks];

    for (blk, sc_slot) in scales.iter_mut().enumerate().take(num_blocks) {
        let t_start = blk * block_size;
        let t_end = (t_start + block_size).min(n);

        let mut amax = 0.0f32;
        for t in t_start..t_end {
            let row = &src[t * head_dim..(t + 1) * head_dim];
            match channel_mean {
                Some(mean) => {
                    for d in 0..head_dim {
                        let v = ((row[d] as f64) - mean[d]) as f32;
                        amax = amax.max(v.abs());
                    }
                }
                None => {
                    for &v in row {
                        amax = amax.max(v.abs());
                    }
                }
            }
        }
        let sc = (amax / 127.0f32).max(1e-8f32);
        *sc_slot = sc;
        let inv_sc = 1.0f32 / sc;

        for t in t_start..t_end {
            let row = &src[t * head_dim..(t + 1) * head_dim];
            let d_row = &mut dst[t * head_dim..(t + 1) * head_dim];
            match channel_mean {
                Some(mean) => {
                    for d in 0..head_dim {
                        let v = ((row[d] as f64) - mean[d]) as f32;
                        d_row[d] = (v * inv_sc).round().clamp(-127.0, 127.0) as i8;
                    }
                }
                None => {
                    for d in 0..head_dim {
                        d_row[d] = (row[d] * inv_sc).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
    }
    (dst, scales)
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_sage_smooth_quant_attn(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    block_size: usize,
    causal: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (batch, h_q, n, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k.dims()[1];
    let gqa = h_q / h_kv;
    let num_blocks = n.div_ceil(block_size);
    let inv_sqrt_d = 1.0f64 / (head_dim as f64).sqrt();
    let head_elems = n * head_dim;

    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let os = out.as_host_f32_mut()?;

    // 1. Per-(batch, h_kv) channel-wise key outlier smoothing + per-block symmetric INT8 quantization
    let kv_heads = batch * h_kv;
    let mut k_quant_heads: Vec<(Vec<i8>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); kv_heads];
    cpu.pool()
        .parallel_for_slice_mut(&mut k_quant_heads, 1, |start, slots| {
            for (off, slot) in slots.iter_mut().enumerate() {
                let bh_kv = start + off;
                let k_head = &ks[bh_kv * head_elems..(bh_kv + 1) * head_elems];
                let mut mean = vec![0.0f64; head_dim];
                for t in 0..n {
                    let row = &k_head[t * head_dim..(t + 1) * head_dim];
                    for d in 0..head_dim {
                        mean[d] += row[d] as f64;
                    }
                }
                let inv_n = 1.0 / (n as f64);
                for m in &mut mean {
                    *m *= inv_n;
                }
                *slot = quantize_blocks_symmetric_i8(k_head, Some(&mean), n, head_dim, block_size);
            }
        });

    // 2. Per-(batch, h_q) per-block INT8 quantization of Q + dequantized attention + V aggregation
    let q_heads = batch * h_q;
    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..q_heads * head_elems], head_elems, 1, |bh_q, o_head| {
            let bi = bh_q / h_q;
            let hi = bh_q % h_q;
            let kv_hi = hi / gqa;
            let bh_kv = bi * h_kv + kv_hi;

            let q_head = &qs[bh_q * head_elems..(bh_q + 1) * head_elems];
            let v_head = &vs[bh_kv * head_elems..(bh_kv + 1) * head_elems];
            let (q_i8, q_scales) =
                quantize_blocks_symmetric_i8(q_head, None, n, head_dim, block_size);
            let (ref k_i8, ref k_scales) = k_quant_heads[bh_kv];

            let mut acc = vec![0.0f64; head_dim];
            for qi in 0..n {
                let q_blk = qi / block_size;
                let s_q = q_scales[q_blk] as f64;
                let q_row = &q_i8[qi * head_dim..(qi + 1) * head_dim];
                let k_limit = if causal { qi + 1 } else { n };
                let k_blk_end = k_limit.div_ceil(block_size).min(num_blocks);

                let mut has_any = false;
                let mut m_max = 0.0f64;
                let mut l_sum = 0.0f64;
                acc.fill(0.0);

                for (k_blk, &k_sc) in k_scales.iter().enumerate().take(k_blk_end) {
                    let qk_scale = s_q * (k_sc as f64) * inv_sqrt_d;
                    let t_start = k_blk * block_size;
                    let t_end = (t_start + block_size).min(k_limit);
                    for ki in t_start..t_end {
                        let k_row = &k_i8[ki * head_dim..(ki + 1) * head_dim];
                        let v_row = &v_head[ki * head_dim..(ki + 1) * head_dim];

                        let mut idot = 0i64;
                        for d in 0..head_dim {
                            idot += (q_row[d] as i64) * (k_row[d] as i64);
                        }
                        let score = (idot as f64) * qk_scale;

                        if !has_any {
                            has_any = true;
                            m_max = score;
                            l_sum = 1.0;
                            for d in 0..head_dim {
                                acc[d] = v_row[d] as f64;
                            }
                        } else if score > m_max {
                            let alpha = (m_max - score).exp();
                            l_sum = l_sum * alpha + 1.0;
                            m_max = score;
                            for d in 0..head_dim {
                                acc[d] = acc[d] * alpha + (v_row[d] as f64);
                            }
                        } else {
                            let p = (score - m_max).exp();
                            l_sum += p;
                            for d in 0..head_dim {
                                acc[d] += p * (v_row[d] as f64);
                            }
                        }
                    }
                }

                let o_row = &mut o_head[qi * head_dim..(qi + 1) * head_dim];
                if has_any && l_sum > 0.0 {
                    let inv_l = 1.0 / l_sum;
                    for d in 0..head_dim {
                        o_row[d] = (acc[d] * inv_l) as f32;
                    }
                } else {
                    o_row.fill(0.0);
                }
            }
        });

    Ok(())
}

#[inline]
fn log_add_exp_f64(a: f64, b: f64) -> f64 {
    if a.is_infinite() && a.is_sign_negative() {
        return b;
    }
    if b.is_infinite() && b.is_sign_negative() {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn log_softmax_into_f64(logits: &[f32], out: &mut [f64]) {
    let mut m = f64::NEG_INFINITY;
    for &x in logits {
        let xf = x as f64;
        if xf > m {
            m = xf;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x as f64) - m).exp();
    }
    let lse = m + sum_exp.ln();
    for (o, &x) in out.iter_mut().zip(logits.iter()) {
        *o = (x as f64) - lse;
    }
}

/// Exact log-space Token-and-Duration Transducer forward negative log-likelihood on host slices.
#[allow(clippy::too_many_arguments)]
pub fn cpu_tdt_transducer_forward_loss_slice(
    token_logits: &[f32],
    duration_logits: &[f32],
    batch: usize,
    t_max: usize,
    u_p1: usize,
    vocab: usize,
    d_dur: usize,
    targets: &[Vec<u32>],
    input_lengths: &[usize],
    durations: &[usize],
    blank_id: u32,
) -> ComputeResult<f32> {
    let mut total_nll = 0.0f64;
    let mut log_p_tok = vec![0.0f64; vocab];
    let mut log_p_dur = vec![0.0f64; d_dur];

    for bi in 0..batch {
        let t_b = input_lengths[bi];
        let tgt = &targets[bi];
        let u_b = tgt.len();
        let u_stride = u_b + 1;

        let mut alpha = vec![f64::NEG_INFINITY; (t_b + 1) * u_stride];
        alpha[0] = 0.0;

        for t in 0..t_b {
            for u in 0..=u_b {
                let cur = alpha[t * u_stride + u];
                if cur.is_infinite() && cur.is_sign_negative() {
                    continue;
                }
                let node_idx = (bi * t_max + t) * u_p1 + u;
                let t_slice = &token_logits[node_idx * vocab..(node_idx + 1) * vocab];
                let d_slice = &duration_logits[node_idx * d_dur..(node_idx + 1) * d_dur];
                log_softmax_into_f64(t_slice, &mut log_p_tok);
                log_softmax_into_f64(d_slice, &mut log_p_dur);

                // Blank transitions: require d > 0 and t + d <= T_b
                let lp_blank = log_p_tok[blank_id as usize];
                for (j, &d) in durations.iter().enumerate() {
                    if d > 0 && t + d <= t_b {
                        let dst = (t + d) * u_stride + u;
                        let cand = cur + lp_blank + log_p_dur[j];
                        alpha[dst] = log_add_exp_f64(alpha[dst], cand);
                    }
                }

                // Emit transitions: allow d >= 0 and t + d <= T_b (d == 0 advances u -> u + 1 in order)
                if u < u_b {
                    let lp_y = log_p_tok[tgt[u] as usize];
                    for (j, &d) in durations.iter().enumerate() {
                        if t + d <= t_b {
                            let dst = (t + d) * u_stride + (u + 1);
                            let cand = cur + lp_y + log_p_dur[j];
                            alpha[dst] = log_add_exp_f64(alpha[dst], cand);
                        }
                    }
                }
            }
        }

        let final_ll = alpha[t_b * u_stride + u_b];
        if !final_ll.is_finite() {
            return Err(ComputeError::InvalidArgument(
                "tdt_transducer_forward_loss terminal state (T, U) unreachable with given durations",
            ));
        }
        total_nll += (-final_ll).max(0.0);
    }

    let mean_nll = (total_nll / (batch as f64)) as f32;
    if !mean_nll.is_finite() {
        return Err(ComputeError::InvalidArgument(
            "tdt_transducer_forward_loss produced non-finite loss",
        ));
    }
    Ok(mean_nll.max(0.0))
}

/// Single-utterance TDT greedy decoding with multi-frame duration skipping on host slices.
#[allow(clippy::too_many_arguments)]
pub fn cpu_tdt_greedy_decode_slice(
    token_logits: &[f32],
    duration_logits: &[f32],
    t_len: usize,
    vocab: usize,
    d_dur: usize,
    durations: &[usize],
    blank_id: u32,
    max_symbols_per_step: usize,
) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)> {
    let mut emitted_tokens = Vec::new();
    let mut frame_timestamps = Vec::new();
    let mut frames_skipped = 0usize;

    let mut t = 0usize;
    let mut symbols_at_t = 0usize;

    while t < t_len {
        let t_row = &token_logits[t * vocab..(t + 1) * vocab];
        let d_row = &duration_logits[t * d_dur..(t + 1) * d_dur];

        let mut best_tok = 0usize;
        let mut best_tok_val = t_row[0];
        for (v, &val) in t_row.iter().enumerate().skip(1) {
            if val > best_tok_val {
                best_tok_val = val;
                best_tok = v;
            }
        }

        let mut best_dur_idx = 0usize;
        let mut best_dur_val = d_row[0];
        for (j, &val) in d_row.iter().enumerate().skip(1) {
            if val > best_dur_val {
                best_dur_val = val;
                best_dur_idx = j;
            }
        }
        let dur = durations[best_dur_idx];

        if best_tok as u32 == blank_id {
            // Blank must advance at least one frame; if argmax picked d == 0, choose highest-scoring d > 0
            let step = if dur > 0 {
                dur
            } else {
                let mut best_pos_d = 1usize;
                let mut best_pos_val = f32::NEG_INFINITY;
                for (j, &d) in durations.iter().enumerate() {
                    if d > 0 && d_row[j] > best_pos_val {
                        best_pos_val = d_row[j];
                        best_pos_d = d;
                    }
                }
                best_pos_d
            };
            let next_t = (t + step).min(t_len);
            if next_t > t + 1 {
                frames_skipped += next_t - t - 1;
            }
            t += step;
            symbols_at_t = 0;
        } else {
            emitted_tokens.push(best_tok as u32);
            frame_timestamps.push(t);
            if dur > 0 {
                let next_t = (t + dur).min(t_len);
                if next_t > t + 1 {
                    frames_skipped += next_t - t - 1;
                }
                t += dur;
                symbols_at_t = 0;
            } else {
                symbols_at_t += 1;
                if symbols_at_t >= max_symbols_per_step {
                    t += 1;
                    symbols_at_t = 0;
                }
            }
        }
    }

    Ok((emitted_tokens, frame_timestamps, frames_skipped))
}

fn build_ortho_dct_ii_basis(horizon: usize) -> Vec<f64> {
    let h_f = horizon as f64;
    let alpha0 = (1.0 / h_f).sqrt();
    let alpha_k = (2.0 / h_f).sqrt();
    let mut basis = vec![0.0f64; horizon * horizon];
    for k in 0..horizon {
        let alpha = if k == 0 { alpha0 } else { alpha_k };
        let freq = std::f64::consts::PI * (k as f64) / h_f;
        let row = &mut basis[k * horizon..(k + 1) * horizon];
        for (n, slot) in row.iter_mut().enumerate().take(horizon) {
            *slot = alpha * (freq * ((n as f64) + 0.5)).cos();
        }
    }
    basis
}

pub fn cpu_fast_dct_action_encode(
    cpu: &CpuDevice,
    actions: &DenseTensor,
    scale: f32,
    tokens_i32: &mut DenseTensor,
    coeffs_f32: &mut DenseTensor,
) -> ComputeResult<()> {
    let ad = actions.dims();
    let (batch, horizon, action_dim) = (ad[0], ad[1], ad[2]);
    let act = actions.as_host_f32()?;
    let coeffs = coeffs_f32.as_host_f32_mut()?;
    let tok_bytes = tokens_i32.as_host_bytes_mut()?;
    let basis = build_ortho_dct_ii_basis(horizon);
    let scale_f64 = scale as f64;

    cpu.pool().parallel_for_2_chunks_mut(
        &mut coeffs[..batch * horizon * action_dim],
        action_dim,
        &mut tok_bytes[..batch * horizon * action_dim * 4],
        action_dim * 4,
        4,
        |bk, coeff_row, tok_row| {
            let b = bk / horizon;
            let k = bk % horizon;
            let b_row = &basis[k * horizon..(k + 1) * horizon];
            let batch_base = b * horizon * action_dim;

            let mut acc = vec![0.0f64; action_dim];
            for (n, &w) in b_row.iter().enumerate() {
                let src = &act[batch_base + n * action_dim..batch_base + (n + 1) * action_dim];
                for a in 0..action_dim {
                    acc[a] += w * (src[a] as f64);
                }
            }
            for a in 0..action_dim {
                let c = acc[a] as f32;
                coeff_row[a] = c;
                let q = ((c as f64) * scale_f64)
                    .round()
                    .clamp(i32::MIN as f64, i32::MAX as f64) as i32;
                tok_row[a * 4..(a + 1) * 4].copy_from_slice(&q.to_le_bytes());
            }
        },
    );
    Ok(())
}

pub fn cpu_fast_dct_action_decode(
    cpu: &CpuDevice,
    tokens: &DenseTensor,
    scale: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let td = tokens.dims();
    let (batch, horizon, action_dim) = (td[0], td[1], td[2]);
    let numel = batch * horizon * action_dim;
    let inv_scale = 1.0 / (scale as f64);

    let deq: Vec<f64> = match tokens.dtype() {
        ScalarDType::I32 => {
            let raw = tokens.as_host_bytes()?;
            if raw.len() < numel * 4 {
                return Err(ComputeError::InvalidArgument(
                    "fast_dct_action_decode I32 tensor byte length too short",
                ));
            }
            raw[..numel * 4]
                .chunks_exact(4)
                .map(|c| (i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64) * inv_scale)
                .collect()
        }
        ScalarDType::F32 => {
            let src = tokens.as_host_f32()?;
            src.iter().map(|&v| (v as f64) * inv_scale).collect()
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "fast_dct_action_decode requires I32 or F32 tokens",
            ))
        }
    };

    let os = out.as_host_f32_mut()?;
    let basis = build_ortho_dct_ii_basis(horizon);

    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..numel], action_dim, 4, |bn, out_row| {
            let b = bn / horizon;
            let n = bn % horizon;
            let batch_base = b * horizon * action_dim;

            let mut acc = vec![0.0f64; action_dim];
            for k in 0..horizon {
                let w = basis[k * horizon + n];
                let src = &deq[batch_base + k * action_dim..batch_base + (k + 1) * action_dim];
                for a in 0..action_dim {
                    acc[a] += w * src[a];
                }
            }
            for a in 0..action_dim {
                out_row[a] = acc[a] as f32;
            }
        });

    Ok(())
}
