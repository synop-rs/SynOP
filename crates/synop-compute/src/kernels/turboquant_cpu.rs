//! Layer 1 Multi-Core CPU Kernels for TurboQuant × PagedAttention:
//! - Deterministic SplitMix64 Rademacher sign flips + O(D log D) Fast Walsh-Hadamard Transform
//! - Analytical Max-Lloyd 2/3/4-bit bit-packing & unpacking
//! - Optional Stage-2 QJL 1-bit unbiased inner-product residual correction
//! - Zero-inverse-rotation fused PagedAttention Split-K FlashDecoding

use synop_hal::CpuDevice;

use crate::serving_attn::PagedAttentionParams;
use crate::tensor::{ComputeError, ComputeResult, DenseTensor};
use crate::turboquant::{
    TurboQuantBits, TurboQuantConfig, LLOYD_MAX_2BIT, LLOYD_MAX_2BIT_THRESH, LLOYD_MAX_3BIT,
    LLOYD_MAX_3BIT_THRESH, LLOYD_MAX_4BIT, LLOYD_MAX_4BIT_THRESH,
};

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

/// Deterministic Rademacher sign `±1.0f32` via SplitMix64 (matches CUDA `synop_tq_rademacher_sign`).
#[inline]
pub fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    let mut z = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if (z & 1) == 0 { 1.0f32 } else { -1.0f32 }
}

/// In-place unnormalized Fast Walsh-Hadamard Transform (`n` must be power of 2).
#[inline]
fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..(i + h) {
                let a = buf[j];
                let b = buf[j + h];
                buf[j] = a + b;
                buf[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
}

/// Forward orthogonal rotation `y = (1/sqrt(D)) * H_D * (D_sign * x)`.
#[inline]
pub fn rotate_forward(src: &[f32], dst: &mut [f32], seed: u64) {
    let n = src.len();
    for (i, (&v, o)) in src.iter().zip(dst.iter_mut()).enumerate() {
        *o = v * rademacher_sign(seed, i);
    }
    fwht_inplace(dst);
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    for v in dst.iter_mut() {
        *v *= inv_sqrt;
    }
}

/// Inverse orthogonal rotation `x = D_sign * (1/sqrt(D)) * H_D * y`.
#[inline]
pub fn rotate_inverse(buf: &mut [f32], seed: u64) {
    let n = buf.len();
    fwht_inplace(buf);
    let inv_sqrt = 1.0f32 / (n as f32).sqrt();
    for (i, v) in buf.iter_mut().enumerate() {
        *v *= inv_sqrt * rademacher_sign(seed, i);
    }
}

#[inline]
fn quantize_scalar_lloyd(z: f32, bits: TurboQuantBits) -> (u8, f32) {
    match bits {
        TurboQuantBits::Bits2 => {
            let c = if z < LLOYD_MAX_2BIT_THRESH[1] {
                if z < LLOYD_MAX_2BIT_THRESH[0] { 0u8 } else { 1u8 }
            } else if z < LLOYD_MAX_2BIT_THRESH[2] {
                2u8
            } else {
                3u8
            };
            (c, LLOYD_MAX_2BIT[c as usize])
        }
        TurboQuantBits::Bits3 => {
            let c = if z < LLOYD_MAX_3BIT_THRESH[3] {
                if z < LLOYD_MAX_3BIT_THRESH[1] {
                    if z < LLOYD_MAX_3BIT_THRESH[0] { 0u8 } else { 1u8 }
                } else if z < LLOYD_MAX_3BIT_THRESH[2] {
                    2u8
                } else {
                    3u8
                }
            } else if z < LLOYD_MAX_3BIT_THRESH[5] {
                if z < LLOYD_MAX_3BIT_THRESH[4] { 4u8 } else { 5u8 }
            } else if z < LLOYD_MAX_3BIT_THRESH[6] {
                6u8
            } else {
                7u8
            };
            (c, LLOYD_MAX_3BIT[c as usize])
        }
        TurboQuantBits::Bits4 => {
            // Binary search over 15 thresholds -> 4 comparisons
            let mut lo = 0usize;
            let mut hi = 15usize;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if z < LLOYD_MAX_4BIT_THRESH[mid] {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            (lo as u8, LLOYD_MAX_4BIT[lo])
        }
    }
}

#[inline]
fn dequant_centroid(code: u8, bits: TurboQuantBits) -> f32 {
    match bits {
        TurboQuantBits::Bits2 => LLOYD_MAX_2BIT[(code & 0x3) as usize],
        TurboQuantBits::Bits3 => LLOYD_MAX_3BIT[(code & 0x7) as usize],
        TurboQuantBits::Bits4 => LLOYD_MAX_4BIT[(code & 0xF) as usize],
    }
}

/// Packs `codes[0..D]` densely into `dst[0..packed_bytes]`.
#[inline]
fn pack_codes(codes: &[u8], dst: &mut [u8], bits: TurboQuantBits) {
    match bits {
        TurboQuantBits::Bits2 => {
            for (chunk, out) in codes.chunks_exact(4).zip(dst.iter_mut()) {
                *out = (chunk[0] & 3)
                    | ((chunk[1] & 3) << 2)
                    | ((chunk[2] & 3) << 4)
                    | ((chunk[3] & 3) << 6);
            }
        }
        TurboQuantBits::Bits3 => {
            for (chunk, out) in codes.chunks_exact(8).zip(dst.chunks_exact_mut(3)) {
                let v: u32 = ((chunk[0] & 7) as u32)
                    | (((chunk[1] & 7) as u32) << 3)
                    | (((chunk[2] & 7) as u32) << 6)
                    | (((chunk[3] & 7) as u32) << 9)
                    | (((chunk[4] & 7) as u32) << 12)
                    | (((chunk[5] & 7) as u32) << 15)
                    | (((chunk[6] & 7) as u32) << 18)
                    | (((chunk[7] & 7) as u32) << 21);
                out[0] = (v & 0xFF) as u8;
                out[1] = ((v >> 8) & 0xFF) as u8;
                out[2] = ((v >> 16) & 0xFF) as u8;
            }
        }
        TurboQuantBits::Bits4 => {
            for (chunk, out) in codes.chunks_exact(2).zip(dst.iter_mut()) {
                *out = (chunk[0] & 0xF) | ((chunk[1] & 0xF) << 4);
            }
        }
    }
}

/// Computes `dot(q_rot, u_hat)` directly from bit-packed codes (unscaled by `1/sqrt(D)` and `r_k`).
#[inline]
fn dot_packed_centroids(q_rot: &[f32], packed: &[u8], bits: TurboQuantBits) -> f32 {
    let mut acc = 0.0f32;
    match bits {
        TurboQuantBits::Bits2 => {
            for (bi, &byte) in packed.iter().enumerate() {
                let base = bi << 2;
                acc += q_rot[base] * LLOYD_MAX_2BIT[(byte & 3) as usize]
                    + q_rot[base + 1] * LLOYD_MAX_2BIT[((byte >> 2) & 3) as usize]
                    + q_rot[base + 2] * LLOYD_MAX_2BIT[((byte >> 4) & 3) as usize]
                    + q_rot[base + 3] * LLOYD_MAX_2BIT[((byte >> 6) & 3) as usize];
            }
        }
        TurboQuantBits::Bits3 => {
            for (gi, chunk) in packed.chunks_exact(3).enumerate() {
                let v = (chunk[0] as u32) | ((chunk[1] as u32) << 8) | ((chunk[2] as u32) << 16);
                let base = gi << 3;
                acc += q_rot[base] * LLOYD_MAX_3BIT[(v & 7) as usize]
                    + q_rot[base + 1] * LLOYD_MAX_3BIT[((v >> 3) & 7) as usize]
                    + q_rot[base + 2] * LLOYD_MAX_3BIT[((v >> 6) & 7) as usize]
                    + q_rot[base + 3] * LLOYD_MAX_3BIT[((v >> 9) & 7) as usize]
                    + q_rot[base + 4] * LLOYD_MAX_3BIT[((v >> 12) & 7) as usize]
                    + q_rot[base + 5] * LLOYD_MAX_3BIT[((v >> 15) & 7) as usize]
                    + q_rot[base + 6] * LLOYD_MAX_3BIT[((v >> 18) & 7) as usize]
                    + q_rot[base + 7] * LLOYD_MAX_3BIT[((v >> 21) & 7) as usize];
            }
        }
        TurboQuantBits::Bits4 => {
            for (bi, &byte) in packed.iter().enumerate() {
                let base = bi << 1;
                acc += q_rot[base] * LLOYD_MAX_4BIT[(byte & 0xF) as usize]
                    + q_rot[base + 1] * LLOYD_MAX_4BIT[((byte >> 4) & 0xF) as usize];
            }
        }
    }
    acc
}

/// Accumulates `o_rot += weight * u_v_hat` directly from bit-packed V codes.
#[inline]
fn accum_packed_v(o_rot: &mut [f32], packed: &[u8], weight: f32, bits: TurboQuantBits) {
    match bits {
        TurboQuantBits::Bits2 => {
            for (bi, &byte) in packed.iter().enumerate() {
                let base = bi << 2;
                o_rot[base] += weight * LLOYD_MAX_2BIT[(byte & 3) as usize];
                o_rot[base + 1] += weight * LLOYD_MAX_2BIT[((byte >> 2) & 3) as usize];
                o_rot[base + 2] += weight * LLOYD_MAX_2BIT[((byte >> 4) & 3) as usize];
                o_rot[base + 3] += weight * LLOYD_MAX_2BIT[((byte >> 6) & 3) as usize];
            }
        }
        TurboQuantBits::Bits3 => {
            for (gi, chunk) in packed.chunks_exact(3).enumerate() {
                let v = (chunk[0] as u32) | ((chunk[1] as u32) << 8) | ((chunk[2] as u32) << 16);
                let base = gi << 3;
                o_rot[base] += weight * LLOYD_MAX_3BIT[(v & 7) as usize];
                o_rot[base + 1] += weight * LLOYD_MAX_3BIT[((v >> 3) & 7) as usize];
                o_rot[base + 2] += weight * LLOYD_MAX_3BIT[((v >> 6) & 7) as usize];
                o_rot[base + 3] += weight * LLOYD_MAX_3BIT[((v >> 9) & 7) as usize];
                o_rot[base + 4] += weight * LLOYD_MAX_3BIT[((v >> 12) & 7) as usize];
                o_rot[base + 5] += weight * LLOYD_MAX_3BIT[((v >> 15) & 7) as usize];
                o_rot[base + 6] += weight * LLOYD_MAX_3BIT[((v >> 18) & 7) as usize];
                o_rot[base + 7] += weight * LLOYD_MAX_3BIT[((v >> 21) & 7) as usize];
            }
        }
        TurboQuantBits::Bits4 => {
            for (bi, &byte) in packed.iter().enumerate() {
                let base = bi << 1;
                o_rot[base] += weight * LLOYD_MAX_4BIT[(byte & 0xF) as usize];
                o_rot[base + 1] += weight * LLOYD_MAX_4BIT[((byte >> 4) & 0xF) as usize];
            }
        }
    }
}

/// Dot product `<q_qjl, sign(S e)>` from 1-bit packed signs (`1` -> `+1`, `0` -> `-1`).
#[inline]
fn dot_qjl_signs(q_qjl: &[f32], signs: &[u8]) -> f32 {
    let mut acc = 0.0f32;
    for (bi, &byte) in signs.iter().enumerate() {
        let base = bi << 3;
        for bit in 0..8usize {
            let s = if ((byte >> bit) & 1) != 0 { 1.0f32 } else { -1.0f32 };
            acc += q_qjl[base + bit] * s;
        }
    }
    acc
}

/// CPU TurboQuant Paged KV Scatter: rotates, Lloyd-Max quantizes & packs K/V (+ optional QJL K).
#[allow(clippy::too_many_arguments)]
pub fn cpu_turboquant_paged_kv_scatter(
    _cpu: &CpuDevice,
    k_new: &DenseTensor,
    v_new: &DenseTensor,
    slot_mapping: &DenseTensor,
    k_packed: &mut DenseTensor,
    v_packed: &mut DenseTensor,
    k_norms: &mut DenseTensor,
    v_norms: &mut DenseTensor,
    mut k_qjl_signs: Option<&mut DenseTensor>,
    mut k_qjl_gammas: Option<&mut DenseTensor>,
    cfg: &TurboQuantConfig,
) -> ComputeResult<()> {
    let nd = k_new.dims();
    let (num_tokens, h_kv, head_dim) = (nd[0], nd[1], nd[2]);
    let pk = cfg.bits_k.packed_bytes(head_dim);
    let pv = cfg.bits_v.packed_bytes(head_dim);
    let qjl_bytes = head_dim / 8;
    let max_slots = k_packed.dims()[0] * k_packed.dims()[1];
    let sqrt_d = (head_dim as f32).sqrt();
    let inv_sqrt_d = 1.0f32 / sqrt_d;

    let slots = read_i32_vec(slot_mapping)?;
    if slots.len() < num_tokens {
        return Err(ComputeError::InvalidArgument("slot_mapping shorter than num_tokens"));
    }
    let kn = k_new.as_host_f32()?;
    let vn = v_new.as_host_f32()?;
    let kp = k_packed.as_host_bytes_mut()?;
    let vp = v_packed.as_host_bytes_mut()?;
    let knorm = k_norms.as_host_f32_mut()?;
    let vnorm = v_norms.as_host_f32_mut()?;
    let mut qjl_s_mut = match k_qjl_signs.as_mut() {
        Some(t) => Some(t.as_host_bytes_mut()?),
        None => None,
    };
    let mut qjl_g_mut = match k_qjl_gammas.as_mut() {
        Some(t) => Some(t.as_host_f32_mut()?),
        None => None,
    };

    let mut rot_buf = vec![0.0f32; head_dim];
    let mut res_buf = vec![0.0f32; head_dim];
    let mut qjl_proj = vec![0.0f32; head_dim];
    let mut codes = vec![0u8; head_dim];

    for (tok, &slot_i32) in slots.iter().take(num_tokens).enumerate() {
        if slot_i32 < 0 || (slot_i32 as usize) >= max_slots {
            continue;
        }
        let slot = slot_i32 as usize;
        for hi in 0..h_kv {
            let src_off = (tok * h_kv + hi) * head_dim;
            let meta_idx = slot * h_kv + hi;

            // --- Quantize K ---
            let k_src = &kn[src_off..src_off + head_dim];
            let rk = k_src.iter().map(|&x| x * x).sum::<f32>().sqrt();
            knorm[meta_idx] = rk;
            let inv_rk = if rk > 1e-12 { 1.0f32 / rk } else { 0.0f32 };
            for d in 0..head_dim {
                res_buf[d] = k_src[d] * inv_rk;
            }
            rotate_forward(&res_buf, &mut rot_buf, cfg.seed_k);
            let mut res_norm_sq = 0.0f32;
            for d in 0..head_dim {
                let z = rot_buf[d] * sqrt_d;
                let (c, cent) = quantize_scalar_lloyd(z, cfg.bits_k);
                codes[d] = c;
                let e = rot_buf[d] - cent * inv_sqrt_d;
                res_buf[d] = e;
                res_norm_sq += e * e;
            }
            pack_codes(&codes, &mut kp[meta_idx * pk..(meta_idx + 1) * pk], cfg.bits_k);

            if cfg.enable_qjl_k {
                let gamma = res_norm_sq.sqrt();
                if let Some(g_slice) = qjl_g_mut.as_deref_mut() {
                    g_slice[meta_idx] = gamma;
                }
                // Project rotated residual `e` (in R_k-space) onto independent QJL frame S
                rotate_forward(&res_buf, &mut qjl_proj, cfg.seed_qjl);
                if let Some(s_slice) = qjl_s_mut.as_deref_mut() {
                    let dst = &mut s_slice[meta_idx * qjl_bytes..(meta_idx + 1) * qjl_bytes];
                    for (bi, out_b) in dst.iter_mut().enumerate() {
                        let base = bi << 3;
                        let mut bits_u8 = 0u8;
                        for bit in 0..8usize {
                            if qjl_proj[base + bit] >= 0.0 {
                                bits_u8 |= 1u8 << bit;
                            }
                        }
                        *out_b = bits_u8;
                    }
                }
            }

            // --- Quantize V ---
            let v_src = &vn[src_off..src_off + head_dim];
            let rv = v_src.iter().map(|&x| x * x).sum::<f32>().sqrt();
            vnorm[meta_idx] = rv;
            let inv_rv = if rv > 1e-12 { 1.0f32 / rv } else { 0.0f32 };
            for d in 0..head_dim {
                res_buf[d] = v_src[d] * inv_rv;
            }
            rotate_forward(&res_buf, &mut rot_buf, cfg.seed_v);
            for d in 0..head_dim {
                let z = rot_buf[d] * sqrt_d;
                let (c, _) = quantize_scalar_lloyd(z, cfg.bits_v);
                codes[d] = c;
            }
            pack_codes(&codes, &mut vp[meta_idx * pv..(meta_idx + 1) * pv], cfg.bits_v);
        }
    }
    Ok(())
}

/// CPU Zero-Inverse-Rotation TurboQuant PagedAttention + Split-K FlashDecoding.
#[allow(clippy::too_many_arguments)]
pub fn cpu_turboquant_paged_attn_splitk(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k_packed: &DenseTensor,
    v_packed: &DenseTensor,
    k_norms: &DenseTensor,
    v_norms: &DenseTensor,
    k_qjl_signs: Option<&DenseTensor>,
    k_qjl_gammas: Option<&DenseTensor>,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    params: &PagedAttentionParams,
    cfg: &TurboQuantConfig,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let cd = k_packed.dims();
    let (block_size, h_kv) = (cd[1], cd[2]);
    let pk = cd[3];
    let pv = v_packed.dims()[3];
    let qjl_bytes = head_dim / 8;
    let max_blocks = block_tables.dims()[1];
    let gqa = h_q / h_kv;
    let num_splits = params.num_splits.max(1);
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    // QJL unbiased estimator scale: sqrt(pi / 2) / sqrt(D) (because our S is already normalized by 1/sqrt(D)!)
    // Proof: For S = (1/sqrt(D)) H D_s, S e has coords ~ N(0, ||e||^2 / D), so E[sign(S e)_i] = sqrt(2/pi) * (S e)_i / (||e|| / sqrt(D)).
    // Hence E[<S q, sign(S e)>] = sqrt(2/pi) * (sqrt(D) / ||e||) * <S q, S e> = sqrt(2/pi) * (sqrt(D) / ||e||) * <q, e>.
    // Therefore unbiased <q, e> = sqrt(pi / 2) / sqrt(D) * ||e|| * <S q, sign(S e)>!
    let qjl_const = (std::f32::consts::FRAC_PI_2).sqrt() * inv_sqrt_d;

    let qs = q.as_host_f32()?;
    let kp = k_packed.as_host_bytes()?;
    let vp = v_packed.as_host_bytes()?;
    let knorm = k_norms.as_host_f32()?;
    let vnorm = v_norms.as_host_f32()?;
    let qjl_s = match k_qjl_signs {
        Some(t) => Some(t.as_host_bytes()?),
        None => None,
    };
    let qjl_g = match k_qjl_gammas {
        Some(t) => Some(t.as_host_f32()?),
        None => None,
    };
    let bt = read_i32_vec(block_tables)?;
    let clens = read_i32_vec(context_lens)?;
    let out_s = out.as_host_f32_mut()?;
    let lse_s = lse_out.as_host_f32_mut()?;

    cpu.pool().parallel_for_2_chunks_mut(
        &mut out_s[..b * h_q * head_dim],
        head_dim,
        &mut lse_s[..b * h_q],
        1,
        1,
        |bh, o_dst, lse_dst| {
            let bi = bh / h_q;
            let hi = bh % h_q;
            let kv_hi = hi / gqa;
            let ctx_len = clens[bi].max(0) as usize;
            if ctx_len == 0 {
                o_dst.fill(0.0);
                lse_dst[0] = f32::NEG_INFINITY;
                return;
            }
            let win_start = match params.sliding_window {
                Some(w) if w > 0 && ctx_len > w => ctx_len - w,
                _ => 0,
            };
            let sink_n = params.num_sink_tokens.min(win_start);
            let active = sink_n + (ctx_len - win_start);
            let q_vec = &qs[bh * head_dim..(bh + 1) * head_dim];

            // Rotate query ONCE for K (and ONCE into QJL frame `S * (R_k * q)` if QJL enabled!)
            let mut q_rot_k = vec![0.0f32; head_dim];
            rotate_forward(q_vec, &mut q_rot_k, cfg.seed_k);
            let mut q_qjl = Vec::new();
            if cfg.enable_qjl_k {
                q_qjl.resize(head_dim, 0.0f32);
                rotate_forward(&q_rot_k, &mut q_qjl, cfg.seed_qjl);
            }

            let split_size = active.div_ceil(num_splits);
            let mut part_o = vec![0.0f32; num_splits * head_dim];
            let mut part_lse = vec![f32::NEG_INFINITY; num_splits];

            for sp in 0..num_splits {
                let v_lo = sp * split_size;
                let v_hi = (v_lo + split_size).min(active);
                if v_lo >= v_hi {
                    continue;
                }
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let acc = &mut part_o[sp * head_dim..(sp + 1) * head_dim];

                for v_idx in v_lo..v_hi {
                    let t = if v_idx < sink_n {
                        v_idx
                    } else {
                        win_start + (v_idx - sink_n)
                    };
                    let logical_blk = t / block_size;
                    let blk_off = t % block_size;
                    let phys_blk = bt[bi * max_blocks + logical_blk];
                    if phys_blk < 0 {
                        continue;
                    }
                    let slot = (phys_blk as usize) * block_size + blk_off;
                    let meta_idx = slot * h_kv + kv_hi;

                    let rk = knorm[meta_idx];
                    let k_slice = &kp[meta_idx * pk..(meta_idx + 1) * pk];
                    let mut dot = dot_packed_centroids(&q_rot_k, k_slice, cfg.bits_k) * (rk * inv_sqrt_d);
                    if cfg.enable_qjl_k {
                        if let (Some(qs_bytes), Some(qg_vals)) = (qjl_s, qjl_g) {
                            let gamma = qg_vals[meta_idx];
                            let s_slice = &qs_bytes[meta_idx * qjl_bytes..(meta_idx + 1) * qjl_bytes];
                            dot += qjl_const * rk * gamma * dot_qjl_signs(&q_qjl, s_slice);
                        }
                    }

                    let mut sc = dot * params.scale;
                    if let Some(cap) = params.logit_softcap {
                        if cap > 0.0 {
                            sc = cap * (sc / cap).tanh();
                        }
                    }
                    let m_new = m.max(sc);
                    let alpha = if m.is_finite() { (m - m_new).exp() } else { 0.0 };
                    let p = (sc - m_new).exp();
                    l = l * alpha + p;
                    m = m_new;
                    for v_slot in acc.iter_mut() {
                        *v_slot *= alpha;
                    }
                    let v_w = p * vnorm[meta_idx] * inv_sqrt_d;
                    let v_slice = &vp[meta_idx * pv..(meta_idx + 1) * pv];
                    accum_packed_v(acc, v_slice, v_w, cfg.bits_v);
                }
                if l > 0.0 {
                    let inv_l = 1.0 / l;
                    for v_slot in acc.iter_mut() {
                        *v_slot *= inv_l;
                    }
                    part_lse[sp] = m + l.ln();
                }
            }

            // Stage 2: Exact Split-K LSE reduction in R_v-rotated space
            let mut m_tot = f32::NEG_INFINITY;
            for &ls in &part_lse {
                m_tot = m_tot.max(ls);
            }
            if !m_tot.is_finite() {
                o_dst.fill(0.0);
                lse_dst[0] = f32::NEG_INFINITY;
                return;
            }
            let mut sum_w = 0.0f32;
            o_dst.fill(0.0);
            for sp in 0..num_splits {
                let ls = part_lse[sp];
                if !ls.is_finite() {
                    continue;
                }
                let w = (ls - m_tot).exp();
                sum_w += w;
                let po = &part_o[sp * head_dim..(sp + 1) * head_dim];
                for d in 0..head_dim {
                    o_dst[d] += w * po[d];
                }
            }
            let inv_sum = 1.0 / sum_w.max(1e-30);
            for v in &mut o_dst[..head_dim] {
                *v *= inv_sum;
            }
            // ONE single inverse rotation R_v^T after softmax + Split-K merge!
            rotate_inverse(o_dst, cfg.seed_v);
            lse_dst[0] = m_tot + sum_w.ln();
        },
    );
    Ok(())
}

/// CPU dequantization of physical TurboQuant KV slots (for parity/distortion inspection).
#[allow(clippy::too_many_arguments)]
pub fn cpu_turboquant_dequantize_slots(
    _cpu: &CpuDevice,
    slot_mapping: &DenseTensor,
    k_packed: &DenseTensor,
    v_packed: &DenseTensor,
    k_norms: &DenseTensor,
    v_norms: &DenseTensor,
    head_dim: usize,
    cfg: &TurboQuantConfig,
    k_out: &mut DenseTensor,
    v_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let slots = read_i32_vec(slot_mapping)?;
    let h_kv = k_packed.dims()[2];
    let pk = k_packed.dims()[3];
    let pv = v_packed.dims()[3];
    let max_slots = k_packed.dims()[0] * k_packed.dims()[1];
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();

    let kp = k_packed.as_host_bytes()?;
    let vp = v_packed.as_host_bytes()?;
    let kn = k_norms.as_host_f32()?;
    let vn = v_norms.as_host_f32()?;
    let ko = k_out.as_host_f32_mut()?;
    let vo = v_out.as_host_f32_mut()?;

    let unpack_into = |packed: &[u8], dst: &mut [f32], scale: f32, bits: TurboQuantBits| {
        match bits {
            TurboQuantBits::Bits2 => {
                for (bi, &byte) in packed.iter().enumerate() {
                    let base = bi << 2;
                    dst[base] = dequant_centroid(byte & 3, bits) * scale;
                    dst[base + 1] = dequant_centroid((byte >> 2) & 3, bits) * scale;
                    dst[base + 2] = dequant_centroid((byte >> 4) & 3, bits) * scale;
                    dst[base + 3] = dequant_centroid((byte >> 6) & 3, bits) * scale;
                }
            }
            TurboQuantBits::Bits3 => {
                for (gi, chunk) in packed.chunks_exact(3).enumerate() {
                    let v = (chunk[0] as u32) | ((chunk[1] as u32) << 8) | ((chunk[2] as u32) << 16);
                    let base = gi << 3;
                    for k in 0..8usize {
                        dst[base + k] = dequant_centroid(((v >> (3 * k)) & 7) as u8, bits) * scale;
                    }
                }
            }
            TurboQuantBits::Bits4 => {
                for (bi, &byte) in packed.iter().enumerate() {
                    let base = bi << 1;
                    dst[base] = dequant_centroid(byte & 0xF, bits) * scale;
                    dst[base + 1] = dequant_centroid((byte >> 4) & 0xF, bits) * scale;
                }
            }
        }
    };

    for (i, &slot_i32) in slots.iter().enumerate() {
        if slot_i32 < 0 || (slot_i32 as usize) >= max_slots {
            continue;
        }
        let slot = slot_i32 as usize;
        for hi in 0..h_kv {
            let meta_idx = slot * h_kv + hi;
            let dst_off = (i * h_kv + hi) * head_dim;
            let k_dst = &mut ko[dst_off..dst_off + head_dim];
            unpack_into(&kp[meta_idx * pk..(meta_idx + 1) * pk], k_dst, kn[meta_idx] * inv_sqrt_d, cfg.bits_k);
            rotate_inverse(k_dst, cfg.seed_k);

            let v_dst = &mut vo[dst_off..dst_off + head_dim];
            unpack_into(&vp[meta_idx * pv..(meta_idx + 1) * pv], v_dst, vn[meta_idx] * inv_sqrt_d, cfg.bits_v);
            rotate_inverse(v_dst, cfg.seed_v);
        }
    }
    Ok(())
}

/// CPU Decoupled Zero-Inverse-Rotation FlashAttention over contiguous TurboQuant KV tensors.
#[allow(clippy::too_many_arguments)]
pub fn cpu_turboquant_flash_attn(
    cpu: &CpuDevice,
    q: &DenseTensor,
    k_tq: &crate::turboquant::TurboQuantCompressedTensor,
    v_tq: &crate::turboquant::TurboQuantCompressedTensor,
    s_kv: usize,
    is_causal: bool,
    scale: f32,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    cfg: &TurboQuantConfig,
    out: &mut DenseTensor,
    lse_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, s_q, h_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let h_kv = k_tq.num_heads;
    let gqa = h_q / h_kv;
    let pk = cfg.bits_k.packed_bytes(head_dim);
    let pv = cfg.bits_v.packed_bytes(head_dim);
    let qjl_bytes = head_dim / 8;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let qjl_const = (std::f32::consts::FRAC_PI_2).sqrt() * inv_sqrt_d;

    let qs = q.as_host_f32()?;
    let kp = k_tq.packed.as_host_bytes()?;
    let vp = v_tq.packed.as_host_bytes()?;
    let knorm = k_tq.norms.as_host_f32()?;
    let vnorm = v_tq.norms.as_host_f32()?;
    let qjl_s = match k_tq.qjl_signs.as_ref() {
        Some(t) => Some(t.as_host_bytes()?),
        None => None,
    };
    let qjl_g = match k_tq.qjl_gammas.as_ref() {
        Some(t) => Some(t.as_host_f32()?),
        None => None,
    };
    let out_s = out.as_host_f32_mut()?;
    let lse_s = lse_out.as_host_f32_mut()?;
    let total_rows = b * s_q * h_q;
    let offset_causal = s_kv.saturating_sub(s_q);

    cpu.pool().parallel_for_2_chunks_mut(
        &mut out_s[..total_rows * head_dim],
        head_dim,
        &mut lse_s[..total_rows],
        1,
        1,
        |row, o_dst, lse_dst| {
            let hi = row % h_q;
            let bs = row / h_q;
            let qi = bs % s_q;
            let bi = bs / s_q;
            let kv_hi = hi / gqa;
            let t_end = if is_causal {
                (offset_causal + qi + 1).min(s_kv)
            } else {
                s_kv
            };
            let t_start = match sliding_window {
                Some(w) if w > 0 => t_end.saturating_sub(w),
                _ => 0,
            };
            if t_end <= t_start {
                o_dst.fill(0.0);
                lse_dst[0] = f32::NEG_INFINITY;
                return;
            }
            let q_vec = &qs[row * head_dim..(row + 1) * head_dim];
            let mut q_rot_k = vec![0.0f32; head_dim];
            rotate_forward(q_vec, &mut q_rot_k, cfg.seed_k);
            let mut q_qjl = Vec::new();
            if cfg.enable_qjl_k {
                q_qjl.resize(head_dim, 0.0f32);
                rotate_forward(&q_rot_k, &mut q_qjl, cfg.seed_qjl);
            }
            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;
            o_dst.fill(0.0);
            for t in t_start..t_end {
                let meta_idx = (bi * s_kv + t) * h_kv + kv_hi;
                let rk = knorm[meta_idx];
                let k_slice = &kp[meta_idx * pk..(meta_idx + 1) * pk];
                let mut dot = dot_packed_centroids(&q_rot_k, k_slice, cfg.bits_k) * (rk * inv_sqrt_d);
                if cfg.enable_qjl_k {
                    if let (Some(qs_bytes), Some(qg_vals)) = (qjl_s, qjl_g) {
                        let gamma = qg_vals[meta_idx];
                        let s_slice = &qs_bytes[meta_idx * qjl_bytes..(meta_idx + 1) * qjl_bytes];
                        dot += qjl_const * rk * gamma * dot_qjl_signs(&q_qjl, s_slice);
                    }
                }
                let mut sc = dot * scale;
                if let Some(cap) = logit_softcap {
                    if cap > 0.0 {
                        sc = (sc / cap).tanh() * cap;
                    }
                }
                let m_new = m.max(sc);
                let alpha = if m.is_finite() { (m - m_new).exp() } else { 0.0 };
                let p = (sc - m_new).exp();
                l = l * alpha + p;
                m = m_new;
                for v_slot in o_dst.iter_mut() {
                    *v_slot *= alpha;
                }
                let v_w = p * vnorm[meta_idx] * inv_sqrt_d;
                let v_slice = &vp[meta_idx * pv..(meta_idx + 1) * pv];
                accum_packed_v(o_dst, v_slice, v_w, cfg.bits_v);
            }
            if l > 0.0 {
                let inv_l = 1.0 / l;
                for v_slot in o_dst.iter_mut() {
                    *v_slot *= inv_l;
                }
                rotate_inverse(o_dst, cfg.seed_v);
                lse_dst[0] = m + l.ln();
            } else {
                o_dst.fill(0.0);
                lse_dst[0] = f32::NEG_INFINITY;
            }
        },
    );
    Ok(())
}
