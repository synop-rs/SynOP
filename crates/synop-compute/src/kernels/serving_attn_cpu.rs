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

#[inline]
fn decode_kv_elem(
    raw: &[u8],
    f32_slice: Option<&[f32]>,
    scales: Option<&[f32]>,
    elem_idx: usize,
    scale_idx: usize,
    mode: KvCacheStorageMode,
) -> f32 {
    match mode {
        KvCacheStorageMode::F32 => f32_slice.unwrap()[elem_idx],
        KvCacheStorageMode::Int8PerToken => {
            let q = raw[elem_idx] as i8;
            let sc = scales.unwrap()[scale_idx];
            (q as f32) * sc
        }
        KvCacheStorageMode::Fp8E4M3PerToken => {
            let b = raw[elem_idx];
            let v = F8E4M3FN::from_bits(b).decode_f32();
            let sc = scales.unwrap()[scale_idx];
            v * sc
        }
    }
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
    mut k_scales: Option<&mut DenseTensor>,
    mut v_scales: Option<&mut DenseTensor>,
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
            let kp = kc.as_mut_ptr() as usize;
            let vp = vc.as_mut_ptr() as usize;
            cpu.pool().parallel_for(num_tokens, 4, move |i0, i1| {
                for tok in i0..i1 {
                    let slot = slots[tok];
                    if slot < 0 || (slot as usize) >= max_slots {
                        continue;
                    }
                    let dst_base = (slot as usize) * h_kv * head_dim;
                    let src_base = tok * h_kv * head_dim;
                    for i in 0..(h_kv * head_dim) {
                        unsafe {
                            *(kp as *mut f32).add(dst_base + i) = kn[src_base + i];
                            *(vp as *mut f32).add(dst_base + i) = vn[src_base + i];
                        }
                    }
                }
            });
        }
        KvCacheStorageMode::Int8PerToken | KvCacheStorageMode::Fp8E4M3PerToken => {
            let ks = k_scales
                .as_deref_mut()
                .ok_or(ComputeError::InvalidArgument("quantized KV scatter requires k_scales"))?
                .as_host_f32_mut()?;
            let vs = v_scales
                .as_deref_mut()
                .ok_or(ComputeError::InvalidArgument("quantized KV scatter requires v_scales"))?
                .as_host_f32_mut()?;
            let kc_raw = k_cache.as_host_bytes_mut()?;
            let vc_raw = v_cache.as_host_bytes_mut()?;
            let kp = kc_raw.as_mut_ptr() as usize;
            let vp = vc_raw.as_mut_ptr() as usize;
            let ksp = ks.as_mut_ptr() as usize;
            let vsp = vs.as_mut_ptr() as usize;
            let max_code = match mode {
                KvCacheStorageMode::Int8PerToken => 127.0f32,
                KvCacheStorageMode::Fp8E4M3PerToken => 448.0f32,
                KvCacheStorageMode::F32 => unreachable!(),
            };
            cpu.pool().parallel_for(num_tokens * h_kv, 8, move |i0, i1| {
                for th in i0..i1 {
                    let tok = th / h_kv;
                    let hi = th % h_kv;
                    let slot = slots[tok];
                    if slot < 0 || (slot as usize) >= max_slots {
                        continue;
                    }
                    let src_off = (tok * h_kv + hi) * head_dim;
                    let dst_off = ((slot as usize) * h_kv + hi) * head_dim;
                    let sc_idx = (slot as usize) * h_kv + hi;

                    let mut amax_k = 0.0f32;
                    let mut amax_v = 0.0f32;
                    for d in 0..head_dim {
                        amax_k = amax_k.max(kn[src_off + d].abs());
                        amax_v = amax_v.max(vn[src_off + d].abs());
                    }
                    let sc_k = (amax_k / max_code).max(1e-8);
                    let sc_v = (amax_v / max_code).max(1e-8);
                    unsafe {
                        *(ksp as *mut f32).add(sc_idx) = sc_k;
                        *(vsp as *mut f32).add(sc_idx) = sc_v;
                    }
                    let inv_k = 1.0 / sc_k;
                    let inv_v = 1.0 / sc_v;
                    for d in 0..head_dim {
                        let qk_byte = match mode {
                            KvCacheStorageMode::Int8PerToken => {
                                ((kn[src_off + d] * inv_k).round().clamp(-127.0, 127.0) as i8) as u8
                            }
                            KvCacheStorageMode::Fp8E4M3PerToken => {
                                F8E4M3FN::encode_f32(
                                    kn[src_off + d] * inv_k,
                                    RoundingMode::NearestEven,
                                    d as u64,
                                )
                                .to_bits()
                            }
                            KvCacheStorageMode::F32 => unreachable!(),
                        };
                        let qv_byte = match mode {
                            KvCacheStorageMode::Int8PerToken => {
                                ((vn[src_off + d] * inv_v).round().clamp(-127.0, 127.0) as i8) as u8
                            }
                            KvCacheStorageMode::Fp8E4M3PerToken => {
                                F8E4M3FN::encode_f32(
                                    vn[src_off + d] * inv_v,
                                    RoundingMode::NearestEven,
                                    d as u64,
                                )
                                .to_bits()
                            }
                            KvCacheStorageMode::F32 => unreachable!(),
                        };
                        unsafe {
                            *(kp as *mut u8).add(dst_off + d) = qk_byte;
                            *(vp as *mut u8).add(dst_off + d) = qv_byte;
                        }
                    }
                }
            });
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
    let k_raw = k_cache.as_host_bytes()?;
    let v_raw = v_cache.as_host_bytes()?;
    let k_f32 = if mode == KvCacheStorageMode::F32 {
        Some(k_cache.as_host_f32()?)
    } else {
        None
    };
    let v_f32 = if mode == KvCacheStorageMode::F32 {
        Some(v_cache.as_host_f32()?)
    } else {
        None
    };
    let ks = match k_scales {
        Some(t) => Some(t.as_host_f32()?),
        None => None,
    };
    let vs = match v_scales {
        Some(t) => Some(t.as_host_f32()?),
        None => None,
    };

    let op = out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let lp = lse_out.as_host_f32_mut()?.as_mut_ptr() as usize;

    // Parallelize across all (b, h_q) while executing exact Split-K partitioning + LSE reduction
    cpu.pool().parallel_for(b * h_q, 4, move |i0, i1| {
        let mut part_o = vec![0.0f32; num_splits * head_dim];
        let mut part_lse = vec![f32::NEG_INFINITY; num_splits];
        for bh in i0..i1 {
            let bi = bh / h_q;
            let hi = bh % h_q;
            let kv_hi = hi / group;
            let ctx_len = (clens[bi].max(0)) as usize;
            let q_off = bh * head_dim;

            if ctx_len == 0 {
                for d in 0..head_dim {
                    unsafe { *(op as *mut f32).add(q_off + d) = 0.0 };
                }
                unsafe { *(lp as *mut f32).add(bh) = f32::NEG_INFINITY };
                continue;
            }

            let win_start = match sw {
                Some(w) if w > 0 && ctx_len > w => ctx_len - w,
                _ => 0,
            };
            let active_len = ctx_len - win_start;
            let eff_splits = num_splits.min(active_len.max(1));
            let chunk = active_len.div_ceil(eff_splits);

            // Stage 1: per-split online FlashDecoding pass
            for sp in 0..eff_splits {
                let t_start = win_start + sp * chunk;
                let t_end = (t_start + chunk).min(ctx_len);
                let mut m_val = f32::NEG_INFINITY;
                let mut l_val = 0.0f32;
                let po_base = sp * head_dim;
                for d in 0..head_dim {
                    part_o[po_base + d] = 0.0;
                }
                for pos in t_start..t_end {
                    let logical_blk = pos / block_size;
                    let blk_off = pos % block_size;
                    let phys_blk = bt[bi * max_blocks + logical_blk] as usize;
                    let kv_tok_slot = phys_blk * block_size + blk_off;
                    let kv_base = (kv_tok_slot * h_kv + kv_hi) * head_dim;
                    let sc_idx = kv_tok_slot * h_kv + kv_hi;

                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        let kv_val = decode_kv_elem(k_raw, k_f32, ks, kv_base + d, sc_idx, mode);
                        dot += qs[q_off + d] * kv_val;
                    }
                    let mut score = dot * scale;
                    if let Some(cap) = softcap {
                        if cap > 0.0 {
                            score = cap * (score / cap).tanh();
                        }
                    }

                    let m_new = m_val.max(score);
                    let alpha = if m_val.is_finite() { (m_val - m_new).exp() } else { 0.0 };
                    let p = (score - m_new).exp();
                    l_val = l_val * alpha + p;
                    for d in 0..head_dim {
                        let vv = decode_kv_elem(v_raw, v_f32, vs, kv_base + d, sc_idx, mode);
                        part_o[po_base + d] = part_o[po_base + d] * alpha + p * vv;
                    }
                    m_val = m_new;
                }
                if l_val > 0.0 {
                    let inv_l = 1.0 / l_val;
                    for d in 0..head_dim {
                        part_o[po_base + d] *= inv_l;
                    }
                    part_lse[sp] = m_val + l_val.ln();
                } else {
                    part_lse[sp] = f32::NEG_INFINITY;
                }
            }

            // Stage 2: Exact FlashDecoding Split-K LSE reduction
            let mut max_lse = f32::NEG_INFINITY;
            for sp in 0..eff_splits {
                max_lse = max_lse.max(part_lse[sp]);
            }
            let mut sum_w = 0.0f32;
            for d in 0..head_dim {
                unsafe { *(op as *mut f32).add(q_off + d) = 0.0 };
            }
            for sp in 0..eff_splits {
                if !part_lse[sp].is_finite() {
                    continue;
                }
                let w = (part_lse[sp] - max_lse).exp();
                sum_w += w;
                let po_base = sp * head_dim;
                for d in 0..head_dim {
                    unsafe {
                        let ptr = (op as *mut f32).add(q_off + d);
                        *ptr += w * part_o[po_base + d];
                    }
                }
            }
            if sum_w > 0.0 {
                let inv_w = 1.0 / sum_w;
                for d in 0..head_dim {
                    unsafe { *(op as *mut f32).add(q_off + d) *= inv_w };
                }
                unsafe { *(lp as *mut f32).add(bh) = max_lse + sum_w.ln() };
            } else {
                unsafe { *(lp as *mut f32).add(bh) = f32::NEG_INFINITY };
            }
        }
    });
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
        for t in q0..q1 {
            if t < total_q {
                tok_meta[t] = (bi, t - q0);
            }
        }
    }

    let op = out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let lp = lse_out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(total_q * h_q, 8, move |i0, i1| {
        let mut acc = vec![0.0f32; head_dim];
        for th in i0..i1 {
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
            acc.fill(0.0);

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
                let m_new = m_val.max(score);
                let alpha = if m_val.is_finite() { (m_val - m_new).exp() } else { 0.0 };
                let p = (score - m_new).exp();
                l_val = l_val * alpha + p;
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + p * vs[k_off + d];
                }
                m_val = m_new;
            }

            if l_val > 0.0 {
                let inv_l = 1.0 / l_val;
                for d in 0..head_dim {
                    unsafe { *(op as *mut f32).add(q_off + d) = acc[d] * inv_l };
                }
                unsafe { *(lp as *mut f32).add(th) = m_val + l_val.ln() };
            } else {
                for d in 0..head_dim {
                    unsafe { *(op as *mut f32).add(q_off + d) = 0.0 };
                }
                unsafe { *(lp as *mut f32).add(th) = f32::NEG_INFINITY };
            }
        }
    });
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
    let op = o_out.as_host_f32_mut()?.as_mut_ptr() as usize;
    let lp = lse_out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(n, 16, move |i0, i1| {
        for r in i0..i1 {
            let a = l1s[r];
            let b = l2s[r];
            let base = r * d;
            if !a.is_finite() && !b.is_finite() {
                for di in 0..d {
                    unsafe { *(op as *mut f32).add(base + di) = 0.0 };
                }
                unsafe { *(lp as *mut f32).add(r) = f32::NEG_INFINITY };
                continue;
            }
            let m = a.max(b);
            let wa = if a.is_finite() { (a - m).exp() } else { 0.0 };
            let wb = if b.is_finite() { (b - m).exp() } else { 0.0 };
            let denom = wa + wb;
            let inv = 1.0 / denom;
            let fa = wa * inv;
            let fb = wb * inv;
            for di in 0..d {
                unsafe {
                    *(op as *mut f32).add(base + di) = fa * o1s[base + di] + fb * o2s[base + di];
                }
            }
            unsafe { *(lp as *mut f32).add(r) = m + denom.ln() };
        }
    });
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
    let op = out_latent.as_host_f32_mut()?.as_mut_ptr() as usize;
    let lp = lse_out.as_host_f32_mut()?.as_mut_ptr() as usize;

    cpu.pool().parallel_for(b * h, 4, move |i0, i1| {
        let mut acc = vec![0.0f32; r];
        for bh in i0..i1 {
            let bi = bh / h;
            let ctx_len = (clens[bi].max(0)) as usize;
            let q_off = bh * r;
            let mut m_val = f32::NEG_INFINITY;
            let mut l_val = 0.0f32;
            acc.fill(0.0);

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
                let m_new = m_val.max(score);
                let alpha = if m_val.is_finite() { (m_val - m_new).exp() } else { 0.0 };
                let p = (score - m_new).exp();
                l_val = l_val * alpha + p;
                for d in 0..r {
                    acc[d] = acc[d] * alpha + p * cs[c_off + d];
                }
                m_val = m_new;
            }
            if l_val > 0.0 {
                let inv_l = 1.0 / l_val;
                for d in 0..r {
                    unsafe { *(op as *mut f32).add(q_off + d) = acc[d] * inv_l };
                }
                unsafe { *(lp as *mut f32).add(bh) = m_val + l_val.ln() };
            } else {
                for d in 0..r {
                    unsafe { *(op as *mut f32).add(q_off + d) = 0.0 };
                }
                unsafe { *(lp as *mut f32).add(bh) = f32::NEG_INFINITY };
            }
        }
    });
    let _ = ScalarDType::F32;
    Ok(())
}
