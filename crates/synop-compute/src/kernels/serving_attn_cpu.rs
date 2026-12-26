//! Layer 1 Multi-Core CPU Kernels for Production Serving Attention Optimizations:
//! - `cpu_paged_kv_scatter` (F32 / INT8 / FP8_E4M3FN on-the-fly quantized KV page scatter)
//! - `cpu_paged_attn_splitk` (PagedAttention + FlashDecoding Split-K parallel LSE reduction +
//!   GQA + sliding window + Gemma logit soft-capping + on-the-fly INT8/FP8 KV dequantization)
//! - `cpu_flash_attn_varlen` (Zero-padding ragged `cu_seqlens_q`/`cu_seqlens_k` FlashAttention
//!   for Continuous Batching, Mixed Chunked Prefill+Decode, and H-Net dynamic chunks)
//! - `cpu_cascade_merge_lse` (Exact 2-stage FlashAttention-2 shared-prefix LSE merge)
//! - `cpu_absorbed_mla_paged` (DeepSeek Absorbed MLA directly over paged compressed `c_KV` latents)

use synop_dtype::{F8E4M3FN, Fp8Codec, RoundingMode, ScalarDType};
use synop_hal::CpuDevice;

use crate::serving_attn::{KvCacheStorageMode, PagedAttentionParams, VarlenFlashAttnParams};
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

#[derive(Clone, Copy)]
enum KvCacheReader<'a> {
    F32(&'a [f32]),
    Int8PerToken { raw: &'a [u8], scales: &'a [f32] },
    Fp8E4M3PerToken { raw: &'a [u8], scales: &'a [f32] },
}

impl<'a> KvCacheReader<'a> {
    fn new(
        cache: &'a DenseTensor,
        scales: Option<&'a DenseTensor>,
        mode: KvCacheStorageMode,
    ) -> ComputeResult<Self> {
        match mode {
            KvCacheStorageMode::F32 => Ok(Self::F32(cache.as_host_f32()?)),
            KvCacheStorageMode::Int8PerToken => Ok(Self::Int8PerToken {
                raw: cache.as_host_bytes()?,
                scales: scales
                    .ok_or(ComputeError::InvalidArgument(
                        "Int8PerToken KV attention requires scales tensor",
                    ))?
                    .as_host_f32()?,
            }),
            KvCacheStorageMode::Fp8E4M3PerToken => Ok(Self::Fp8E4M3PerToken {
                raw: cache.as_host_bytes()?,
                scales: scales
                    .ok_or(ComputeError::InvalidArgument(
                        "Fp8E4M3PerToken KV attention requires scales tensor",
                    ))?
                    .as_host_f32()?,
            }),
        }
    }

    #[inline]
    fn decode(self, elem_idx: usize, scale_idx: usize) -> f32 {
        match self {
            Self::F32(s) => s[elem_idx],
            Self::Int8PerToken { raw, scales } => (raw[elem_idx] as i8 as f32) * scales[scale_idx],
            Self::Fp8E4M3PerToken { raw, scales } => {
                F8E4M3FN::from_bits(raw[elem_idx]).decode_f32() * scales[scale_idx]
            }
        }
    }
}

#[inline]
fn quantize_kv_head(
    src: &[f32],
    dst: &mut [u8],
    max_code: f32,
    mode: KvCacheStorageMode,
) -> f32 {
    let mut amax = 0.0f32;
    for &v in src {
        amax = amax.max(v.abs());
    }
    let sc = (amax / max_code).max(1e-8);
    let inv = 1.0 / sc;
    match mode {
        KvCacheStorageMode::Int8PerToken => {
            for (v, out) in src.iter().zip(dst.iter_mut()) {
                *out = ((v * inv).round().clamp(-127.0, 127.0) as i8) as u8;
            }
        }
        KvCacheStorageMode::Fp8E4M3PerToken => {
            for (d, (v, out)) in src.iter().zip(dst.iter_mut()).enumerate() {
                *out = F8E4M3FN::encode_f32(v * inv, RoundingMode::NearestEven, d as u64).to_bits();
            }
        }
        KvCacheStorageMode::F32 => {}
    }
    sc
}

/// Scatters `k_new`, `v_new` (`[num_tokens, H_kv, D]`, F32) into physical paged caches
/// `k_cache`, `v_cache` (`[num_blocks, block_size, H_kv, D]`) at `slot_mapping[tok] = page_id * block_size + offset`.
/// When `mode` is `Int8PerToken` or `Fp8E4M3PerToken`, quantizes on-the-fly and writes per-(page, offset, head)
/// scale factors into `k_scales`, `v_scales` (`[num_blocks, block_size, H_kv]`).
#[allow(clippy::too_many_arguments)]
pub fn cpu_paged_kv_scatter(
    cpu: &CpuDevice,
    k_new: &DenseTensor,
    v_new: &DenseTensor,
    slot_mapping: &DenseTensor,
    k_cache: &mut DenseTensor,
    v_cache: &mut DenseTensor,
    k_scales: Option<&mut DenseTensor>,
    v_scales: Option<&mut DenseTensor>,
    mode: KvCacheStorageMode,
) -> ComputeResult<()> {
    let nd = k_new.dims();
    let (num_tokens, h_kv, head_dim) = (nd[0], nd[1], nd[2]);
    let cd = k_cache.dims();
    let (num_blocks, block_size) = (cd[0], cd[1]);
    let max_slots = num_blocks * block_size;

    let slots = read_i32_vec(slot_mapping)?;
    if slots.len() < num_tokens {
        return Err(ComputeError::InvalidArgument("slot_mapping shorter than num_tokens"));
    }
    let kn = k_new.as_host_f32()?;
    let vn = v_new.as_host_f32()?;

    match mode {
        KvCacheStorageMode::F32 => {
            let kc = k_cache.as_host_f32_mut()?;
            let vc = v_cache.as_host_f32_mut()?;
            let stride = h_kv * head_dim;
            for (tok, &slot) in slots[..num_tokens].iter().enumerate() {
                if slot < 0 || (slot as usize) >= max_slots {
                    continue;
                }
                let dst_base = (slot as usize) * stride;
                let src_base = tok * stride;
                kc[dst_base..dst_base + stride].copy_from_slice(&kn[src_base..src_base + stride]);
                vc[dst_base..dst_base + stride].copy_from_slice(&vn[src_base..src_base + stride]);
            }
        }
        KvCacheStorageMode::Int8PerToken | KvCacheStorageMode::Fp8E4M3PerToken => {
            let ks = k_scales
                .ok_or(ComputeError::InvalidArgument("quantized KV scatter requires k_scales"))?
                .as_host_f32_mut()?;
            let vs = v_scales
                .ok_or(ComputeError::InvalidArgument("quantized KV scatter requires v_scales"))?
                .as_host_f32_mut()?;
            let kc_raw = k_cache.as_host_bytes_mut()?;
            let vc_raw = v_cache.as_host_bytes_mut()?;
            let max_code = match mode {
                KvCacheStorageMode::Int8PerToken => 127.0f32,
                KvCacheStorageMode::Fp8E4M3PerToken => 448.0f32,
                KvCacheStorageMode::F32 => unreachable!(),
            };
            let total_heads = num_tokens * h_kv;
            if total_heads >= 32 {
                // Parallel quantization into disjoint buffers, followed by race-free scatter copy.
                let mut qk_buf = vec![0u8; total_heads * head_dim];
                let mut qv_buf = vec![0u8; total_heads * head_dim];
                let mut sk_buf = vec![0.0f32; total_heads];
                let mut sv_buf = vec![0.0f32; total_heads];
                cpu.pool().parallel_for_2_chunks_mut(
                    &mut qk_buf,
                    head_dim,
                    &mut sk_buf,
                    1,
                    8,
                    |th, dst_k, sc_slot| {
                        let tok = th / h_kv;
                        let slot = slots[tok];
                        if slot < 0 || (slot as usize) >= max_slots {
                            return;
                        }
                        let src_off = th * head_dim;
                        sc_slot[0] =
                            quantize_kv_head(&kn[src_off..src_off + head_dim], dst_k, max_code, mode);
                    },
                );
                cpu.pool().parallel_for_2_chunks_mut(
                    &mut qv_buf,
                    head_dim,
                    &mut sv_buf,
                    1,
                    8,
                    |th, dst_v, sc_slot| {
                        let tok = th / h_kv;
                        let slot = slots[tok];
                        if slot < 0 || (slot as usize) >= max_slots {
                            return;
                        }
                        let src_off = th * head_dim;
                        sc_slot[0] =
                            quantize_kv_head(&vn[src_off..src_off + head_dim], dst_v, max_code, mode);
                    },
                );
                for (tok, &slot) in slots[..num_tokens].iter().enumerate() {
                    if slot < 0 || (slot as usize) >= max_slots {
                        continue;
                    }
                    let slot_u = slot as usize;
                    for hi in 0..h_kv {
                        let th = tok * h_kv + hi;
                        let src_off = th * head_dim;
                        let dst_off = (slot_u * h_kv + hi) * head_dim;
                        let sc_idx = slot_u * h_kv + hi;
                        ks[sc_idx] = sk_buf[th];
                        vs[sc_idx] = sv_buf[th];
                        kc_raw[dst_off..dst_off + head_dim]
                            .copy_from_slice(&qk_buf[src_off..src_off + head_dim]);
                        vc_raw[dst_off..dst_off + head_dim]
                            .copy_from_slice(&qv_buf[src_off..src_off + head_dim]);
                    }
                }
            } else {
                for (tok, &slot) in slots[..num_tokens].iter().enumerate() {
                    if slot < 0 || (slot as usize) >= max_slots {
                        continue;
                    }
                    let slot_u = slot as usize;
                    for hi in 0..h_kv {
                        let src_off = (tok * h_kv + hi) * head_dim;
                        let dst_off = (slot_u * h_kv + hi) * head_dim;
                        let sc_idx = slot_u * h_kv + hi;
                        ks[sc_idx] = quantize_kv_head(
                            &kn[src_off..src_off + head_dim],
                            &mut kc_raw[dst_off..dst_off + head_dim],
                            max_code,
                            mode,
                        );
                        vs[sc_idx] = quantize_kv_head(
                            &vn[src_off..src_off + head_dim],
                            &mut vc_raw[dst_off..dst_off + head_dim],
                            max_code,
                            mode,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// CPU PagedAttention + Split-K FlashDecoding with exact FP32 online-softmax & LSE merge,
/// supporting GQA, sliding window, Gemma logit soft-capping, and on-the-fly INT8/FP8 KV dequant.
#[allow(clippy::too_many_arguments)]
pub fn cpu_paged_attn_splitk(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k_cache: &DenseTensor,
    v_cache: &DenseTensor,
    k_scales: Option<&DenseTensor>,
    v_scales: Option<&DenseTensor>,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    params: &PagedAttentionParams,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let cd = k_cache.dims();
    let (block_size, h_kv) = (cd[1], cd[2]);
    let max_blocks = block_tables.dims()[1];
    let group = h_q / h_kv;
    let num_splits = params.num_splits.max(1);
    let scale = params.scale;
    let softcap = params.logit_softcap;
    let sw = params.sliding_window;
    let mode = params.kv_mode;

    let qs = q.as_host_f32()?;
    let bt = read_i32_vec(block_tables)?;
    let clens = read_i32_vec(context_lens)?;
    let k_reader = KvCacheReader::new(k_cache, k_scales, mode)?;
    let v_reader = KvCacheReader::new(v_cache, v_scales, mode)?;

    let os = out.as_host_f32_mut()?;
    let ls = lse_out.as_host_f32_mut()?;
    let total_bh = b * h_q;

    // Parallelize across all (b, h_q) while executing exact Split-K partitioning + LSE reduction
    cpu.pool().parallel_for_2_chunks_mut(
        &mut os[..total_bh * head_dim],
        head_dim,
        &mut ls[..total_bh],
        1,
        4,
        |bh, out_row, lse_slot| {
            let bi = bh / h_q;
            let hi = bh % h_q;
            let kv_hi = hi / group;
            let ctx_len = (clens[bi].max(0)) as usize;
            let q_off = bh * head_dim;

            if ctx_len == 0 {
                out_row.fill(0.0);
                lse_slot[0] = f32::NEG_INFINITY;
                return;
            }

            let win_start = match sw {
                Some(w) if w > 0 && ctx_len > w => ctx_len - w,
                _ => 0,
            };
            let sink_n = params.num_sink_tokens.min(win_start);
            let active_len = sink_n + (ctx_len - win_start);
            let eff_splits = num_splits.min(active_len.max(1));
            let chunk = active_len.div_ceil(eff_splits);
            let mut part_o = vec![0.0f32; eff_splits * head_dim];
            let mut part_lse = vec![f32::NEG_INFINITY; eff_splits];

            // Stage 1: per-split online FlashDecoding pass over `[0..sink_n] ∪ [win_start..ctx_len]`
            for (sp, part_lse_slot) in part_lse.iter_mut().enumerate() {
                let idx_start = sp * chunk;
                let idx_end = (idx_start + chunk).min(active_len);
                let mut m_val = f32::NEG_INFINITY;
                let mut l_val = 0.0f32;
                let po_base = sp * head_dim;
                for v_idx in idx_start..idx_end {
                    let pos = if v_idx < sink_n {
                        v_idx
                    } else {
                        win_start + (v_idx - sink_n)
                    };
                    let logical_blk = pos / block_size;
                    let blk_off = pos % block_size;
                    let phys_blk = bt[bi * max_blocks + logical_blk] as usize;
                    let kv_tok_slot = phys_blk * block_size + blk_off;
                    let kv_base = (kv_tok_slot * h_kv + kv_hi) * head_dim;
                    let sc_idx = kv_tok_slot * h_kv + kv_hi;

                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let kv_val = k_reader.decode(kv_base + d, sc_idx);
                        dot += qs[q_off + d] * kv_val;
                    }
                    let mut score = dot * scale;
                    if let Some(cap) = softcap {
                        if cap > 0.0 {
                            score = cap * (score / cap).tanh();
                        }
                    }
                    if score == f32::NEG_INFINITY {
                        continue;
                    }

                    let m_new = m_val.max(score);
                    let alpha = if m_val.is_finite() { (m_val - m_new).exp() } else { 0.0 };
                    let p = (score - m_new).exp();
                    l_val = l_val * alpha + p;
                    for d in 0..head_dim {
                        let vv = v_reader.decode(kv_base + d, sc_idx);
                        part_o[po_base + d] = part_o[po_base + d] * alpha + p * vv;
                    }
                    m_val = m_new;
                }
                if l_val > 0.0 && l_val.is_finite() {
                    let inv_l = 1.0 / l_val;
                    for d in 0..head_dim {
                        part_o[po_base + d] *= inv_l;
                    }
                    *part_lse_slot = m_val + l_val.ln();
                } else {
                    *part_lse_slot = f32::NEG_INFINITY;
                }
            }

            // Stage 2: Exact FlashDecoding Split-K LSE reduction
            let mut max_lse = f32::NEG_INFINITY;
            for &lse_v in &part_lse {
                max_lse = max_lse.max(lse_v);
            }
            out_row.fill(0.0);
            if !max_lse.is_finite() {
                lse_slot[0] = f32::NEG_INFINITY;
                return;
            }
            let mut sum_w = 0.0f32;
            for (sp, &sp_lse) in part_lse.iter().enumerate() {
                if !sp_lse.is_finite() {
                    continue;
                }
                let w = (sp_lse - max_lse).exp();
                sum_w += w;
                let po_base = sp * head_dim;
                for d in 0..head_dim {
                    out_row[d] += w * part_o[po_base + d];
                }
            }
            if sum_w > 0.0 && sum_w.is_finite() {
                let inv_w = 1.0 / sum_w;
                for v in out_row.iter_mut() {
                    *v *= inv_w;
                }
                lse_slot[0] = max_lse + sum_w.ln();
            } else {
                out_row.fill(0.0);
                lse_slot[0] = f32::NEG_INFINITY;
            }
        },
    );
    Ok(())
}

/// CPU Zero-Padding Ragged / Varlen FlashAttention (`q[total_q, H_q, D]`, `k/v[total_k, H_kv, D]`,
/// `cu_seqlens_q[B+1]`, `cu_seqlens_k[B+1]`) with bottom-right causal masking for mixed
/// chunked-prefill + decode batches & H-Net dynamic chunk sequences.
#[allow(clippy::too_many_arguments)]
pub fn cpu_flash_attn_varlen(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    cu_seqlens_q: &DenseTensor,
    cu_seqlens_k: &DenseTensor,
    params: &VarlenFlashAttnParams,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (total_q, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let h_kv = k.dims()[1];
    let group = h_q / h_kv;
    let cu_q = read_i32_vec(cu_seqlens_q)?;
    let cu_k = read_i32_vec(cu_seqlens_k)?;
    if cu_q.len() < 2 || cu_q.len() != cu_k.len() {
        return Err(ComputeError::InvalidArgument("cu_seqlens_q and cu_seqlens_k length mismatch"));
    }
    let batch = cu_q.len() - 1;
    let qs = q.as_host_f32()?;
    let ks = k.as_host_f32()?;
    let vs = v.as_host_f32()?;
    let scale = params.scale;
    let is_causal = params.is_causal;
    let softcap = params.logit_softcap;
    let sw = params.sliding_window;

    // Precompute (seq_idx, local_q_idx) per global token for flat parallel dispatch
    let mut tok_meta = vec![(0usize, 0usize); total_q];
    for bi in 0..batch {
        let q0 = cu_q[bi] as usize;
        let q1 = cu_q[bi + 1] as usize;
        let q_end = q1.min(total_q);
        for (offset, slot) in tok_meta[q0.min(q_end)..q_end].iter_mut().enumerate() {
            *slot = (bi, offset);
        }
    }

    let os = out.as_host_f32_mut()?;
    let ls = lse_out.as_host_f32_mut()?;
    let total_th = total_q * h_q;

    cpu.pool().parallel_for_2_chunks_mut(
        &mut os[..total_th * head_dim],
        head_dim,
        &mut ls[..total_th],
        1,
        8,
        |th, out_row, lse_slot| {
            let tok = th / h_q;
            let hi = th % h_q;
            let kv_hi = hi / group;
            let (bi, local_q) = tok_meta[tok];
            let q_len = (cu_q[bi + 1] - cu_q[bi]) as usize;
            let k_start = cu_k[bi] as usize;
            let k_len = (cu_k[bi + 1] - cu_k[bi]) as usize;

            let max_k = if is_causal {
                // Bottom-right causal alignment: local_k <= local_q + (k_len - q_len)
                let shift = k_len.saturating_sub(q_len);
                (local_q + shift + 1).min(k_len)
            } else {
                k_len
            };
            let min_k = match sw {
                Some(w) if w > 0 && max_k > w => max_k - w,
                _ => 0,
            };

            let q_off = th * head_dim;
            let mut m_val = f32::NEG_INFINITY;
            let mut l_val = 0.0f32;
            out_row.fill(0.0);

            for lk in min_k..max_k {
                let k_tok = k_start + lk;
                let k_off = (k_tok * h_kv + kv_hi) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qs[q_off + d] * ks[k_off + d];
                }
                let mut score = dot * scale;
                if let Some(cap) = softcap {
                    if cap > 0.0 {
                        score = cap * (score / cap).tanh();
                    }
                }
                if score == f32::NEG_INFINITY {
                    continue;
                }
                let m_new = m_val.max(score);
                let alpha = if m_val.is_finite() { (m_val - m_new).exp() } else { 0.0 };
                let p = (score - m_new).exp();
                l_val = l_val * alpha + p;
                for d in 0..head_dim {
                    out_row[d] = out_row[d] * alpha + p * vs[k_off + d];
                }
                m_val = m_new;
            }

            if l_val > 0.0 && l_val.is_finite() {
                let inv_l = 1.0 / l_val;
                for v in out_row.iter_mut() {
                    *v *= inv_l;
                }
                lse_slot[0] = m_val + l_val.ln();
            } else {
                out_row.fill(0.0);
                lse_slot[0] = f32::NEG_INFINITY;
            }
        },
    );
    Ok(())
}

/// Exact FlashAttention-2 Cascade / Shared-Prefix 2-stage LSE merge:
/// combines `(o1, lse1)` and `(o2, lse2)` (`o*: [N, D]`, `lse*: [N]`) into exact `(o_out, lse_out)`.
pub fn cpu_cascade_merge_lse(
    cpu: &CpuDevice,
    o1: &DenseTensor,
    lse1: &DenseTensor,
    o2: &DenseTensor,
    lse2: &DenseTensor,
    o_out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = lse1.numel();
    let d = o1.numel() / n.max(1);
    let o1s = o1.as_host_f32()?;
    let l1s = lse1.as_host_f32()?;
    let o2s = o2.as_host_f32()?;
    let l2s = lse2.as_host_f32()?;
    let os = o_out.as_host_f32_mut()?;
    let ls = lse_out.as_host_f32_mut()?;

    cpu.pool().parallel_for_2_chunks_mut(
        &mut os[..n * d],
        d,
        &mut ls[..n],
        1,
        16,
        |r, out_row, lse_slot| {
            let a = l1s[r];
            let b = l2s[r];
            let base = r * d;
            if !a.is_finite() && !b.is_finite() {
                out_row.fill(0.0);
                lse_slot[0] = f32::NEG_INFINITY;
                return;
            }
            let m = a.max(b);
            let wa = if a.is_finite() { (a - m).exp() } else { 0.0 };
            let wb = if b.is_finite() { (b - m).exp() } else { 0.0 };
            let denom = wa + wb;
            if denom > 0.0 && denom.is_finite() {
                let inv = 1.0 / denom;
                let fa = wa * inv;
                let fb = wb * inv;
                for di in 0..d {
                    out_row[di] = fa * o1s[base + di] + fb * o2s[base + di];
                }
                lse_slot[0] = m + denom.ln();
            } else {
                out_row.fill(0.0);
                lse_slot[0] = f32::NEG_INFINITY;
            }
        },
    );
    Ok(())
}

/// DeepSeek Absorbed MLA PagedAttention directly over compressed latent KV pages
/// `c_kv_cache[num_blocks, block_size, kv_lora_rank]` (4–16× smaller KV memory!).
/// - `q_absorbed`: `[B, H, kv_lora_rank]` (`q @ W_UK^T` pre-absorbed)
/// - Returns `out_latent: [B, H, kv_lora_rank]` (ready for single `W_UV` output projection) + `lse[B, H]`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_absorbed_mla_paged(
    cpu: &CpuDevice,
    q_absorbed: &DenseTensor,
    c_kv_cache: &DenseTensor,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    scale: f32,
    out_latent: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q_absorbed.dims();
    let (b, h, r) = (qd[0], qd[1], qd[2]);
    let block_size = c_kv_cache.dims()[1];
    let max_blocks = block_tables.dims()[1];
    let qs = q_absorbed.as_host_f32()?;
    let cs = c_kv_cache.as_host_f32()?;
    let bt = read_i32_vec(block_tables)?;
    let clens = read_i32_vec(context_lens)?;
    let os = out_latent.as_host_f32_mut()?;
    let ls = lse_out.as_host_f32_mut()?;
    let total_bh = b * h;

    cpu.pool().parallel_for_2_chunks_mut(
        &mut os[..total_bh * r],
        r,
        &mut ls[..total_bh],
        1,
        4,
        |bh, out_row, lse_slot| {
            let bi = bh / h;
            let ctx_len = (clens[bi].max(0)) as usize;
            let q_off = bh * r;
            let mut m_val = f32::NEG_INFINITY;
            let mut l_val = 0.0f32;
            out_row.fill(0.0);

            for pos in 0..ctx_len {
                let logical_blk = pos / block_size;
                let blk_off = pos % block_size;
                let phys_blk = bt[bi * max_blocks + logical_blk] as usize;
                let c_off = (phys_blk * block_size + blk_off) * r;

                let mut dot = 0.0f32;
                for d in 0..r {
                    dot += qs[q_off + d] * cs[c_off + d];
                }
                let score = dot * scale;
                if score == f32::NEG_INFINITY {
                    continue;
                }
                let m_new = m_val.max(score);
                let alpha = if m_val.is_finite() { (m_val - m_new).exp() } else { 0.0 };
                let p = (score - m_new).exp();
                l_val = l_val * alpha + p;
                for d in 0..r {
                    out_row[d] = out_row[d] * alpha + p * cs[c_off + d];
                }
                m_val = m_new;
            }
            if l_val > 0.0 && l_val.is_finite() {
                let inv_l = 1.0 / l_val;
                for v in out_row.iter_mut() {
                    *v *= inv_l;
                }
                lse_slot[0] = m_val + l_val.ln();
            } else {
                out_row.fill(0.0);
                lse_slot[0] = f32::NEG_INFINITY;
            }
        },
    );
    let _ = ScalarDType::F32;
    Ok(())
}
