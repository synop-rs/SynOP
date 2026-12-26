//! Reference CPU implementations for Fused MoE (`moe_topk_router`, `moe_swiglu_ffn`)
//! and Sparse Attention (`DeepSeek NSA`, `dilated_sparse_attention`).

use synop_dtype::ScalarDType;

use crate::kernels::ssm_flex_cuda::FlexScoreMod;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

pub fn cpu_moe_topk_router(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    k: usize,
    norm_weights: bool,
    use_sigmoid: bool,
    router_bias: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let ld = logits.dims();
    let (n, e) = (ld[0], ld[1]);
    let l_owned: Vec<f32>;
    let l_f: &[f32] = if logits.dtype() == ScalarDType::F32 {
        if let Ok(s) = logits.as_host_f32() { s } else { l_owned = logits.to_f32_vec(ctx)?; &l_owned }
    } else {
        l_owned = logits.to_f32_vec(ctx)?;
        &l_owned
    };
    let b_f = match router_bias { Some(x) => Some(x.to_f32_vec(ctx)?), None => None };
    let mut w_t = DenseTensor::allocate(ctx, &[n as i64, k as i64], ScalarDType::F32)?;
    let mut id_t = DenseTensor::allocate(ctx, &[n as i64, k as i64], ScalarDType::I32)?;
    let out_w = w_t.as_host_f32_mut()?;
    let out_id_bytes = id_t.as_host_bytes_mut()?;
    let b_ref = b_f.as_deref();

    // Parallel over tokens using persistent CPU pool (0 per-token heap allocs!)
    let mut out_pairs = vec![(0.0f32, 0i32); n * k];
    crate::kernels::cpu_pool::cpu_parallel_rows_mut(&mut out_pairs, k, 32, |tok0, chunk| {
        let mut probs = vec![0.0f32; e];
        let mut pairs = vec![(0.0f32, 0usize); e];
        let n_toks = chunk.len() / k;
        for local in 0..n_toks {
            let tok = tok0 + local;
            let row = &l_f[tok * e..(tok + 1) * e];
            if use_sigmoid {
                for i in 0..e { probs[i] = 1.0 / (1.0 + (-row[i]).exp()); }
            } else {
                let mut mx = f32::NEG_INFINITY;
                for &v in row { if v > mx { mx = v; } }
                let mut s = 0.0f32;
                for i in 0..e {
                    let ev = (row[i] - mx).exp();
                    probs[i] = ev;
                    s += ev;
                }
                let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
                for p in &mut probs[..e] { *p *= inv_s; }
            }
            if let Some(bf) = b_ref {
                for i in 0..e { pairs[i] = (probs[i] + bf[i], i); }
            } else {
                for i in 0..e { pairs[i] = (probs[i], i); }
            }
            if k < e {
                pairs.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
            pairs[..k].sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut w_sum = 0.0f32;
            let dst = &mut chunk[local * k..(local + 1) * k];
            for ki in 0..k {
                let idx = pairs[ki].1;
                let w = probs[idx];
                dst[ki] = (w, idx as i32);
                w_sum += w;
            }
            if norm_weights && w_sum > 1e-12 {
                let inv_w = 1.0 / w_sum;
                for pair in &mut dst[..k] { pair.0 *= inv_w; }
            }
        }
    });
    for (i, &(w, id)) in out_pairs.iter().enumerate() {
        out_w[i] = w;
        out_id_bytes[i * 4..(i + 1) * 4].copy_from_slice(&id.to_ne_bytes());
    }
    Ok((w_t, id_t))
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_moe_swiglu_ffn(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_gate: &DenseTensor,
    w_up: &DenseTensor,
    w_down: &DenseTensor,
    topk_weights: &DenseTensor,
    topk_ids: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wgd = w_gate.dims();
    let (n, d, inter, k) = (xd[0], xd[1], wgd[1], topk_ids.dims()[1]);
    let x_f = x.to_f32_vec(ctx)?;
    let wg_f = w_gate.to_f32_vec(ctx)?;
    let wu_f = w_up.to_f32_vec(ctx)?;
    let wd_f = w_down.to_f32_vec(ctx)?;
    let tw_f = topk_weights.to_f32_vec(ctx)?;
    let tid_i32 = topk_ids.to_vec::<i32>(ctx)?;

    let mut out = vec![0.0f32; n * d];
    let mut h = vec![0.0f32; inter];
    for tok in 0..n {
        let xr = &x_f[tok * d..(tok + 1) * d];
        for ki in 0..k {
            let ei = tid_i32[tok * k + ki] as usize;
            let w = tw_f[tok * k + ki];
            for (i, h_slot) in h.iter_mut().enumerate() {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                let w_off = (ei * inter + i) * d;
                for j in 0..d {
                    g += xr[j] * wg_f[w_off + j];
                    u += xr[j] * wu_f[w_off + j];
                }
                *h_slot = (g / (1.0 + (-g).exp())) * u;
            }
            for j in 0..d {
                let mut y = 0.0f32;
                let wd_off = (ei * d + j) * inter;
                for i in 0..inter {
                    y += h[i] * wd_f[wd_off + i];
                }
                out[tok * d + j] += w * y;
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &out)?;
    if x.dtype() == ScalarDType::F32 { Ok(out_t) } else { out_t.cast(ctx, x.dtype()) }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_nsa_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    k_cmp: &DenseTensor,
    v_cmp: &DenseTensor,
    branch_gates: &DenseTensor,
    block_size: usize,
    top_n: usize,
    window_size: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let kd = k.dims();
    let kcd = k_cmp.dims();
    let (b, h, s_q, d, s_kv, n_blk) = (qd[0], qd[1], qd[2], qd[3], kd[2], kcd[2]);
    let q_f = q.to_f32_vec(ctx)?;
    let k_f = k.to_f32_vec(ctx)?;
    let v_f = v.to_f32_vec(ctx)?;
    let kc_f = k_cmp.to_f32_vec(ctx)?;
    let vc_f = v_cmp.to_f32_vec(ctx)?;
    let g_f = branch_gates.to_f32_vec(ctx)?;

    let o_win_t = crate::kernels::ssm_flex_cpu::cpu_flex_attention_fwd(
        ctx, q, k, v, FlexScoreMod::SlidingWindow, window_size, scale, 50.0, None, None, None,
    )?;
    let o_win = o_win_t.to_f32_vec(ctx)?;

    let mut out = vec![0.0f32; b * h * s_q * d];
    for bh in 0..(b * h) {
        for qi in 0..s_q {
            let q_off = (bh * s_q + qi) * d;
            // 1. Compressed attention + top_n selection
            let mut sc = vec![0.0f32; n_blk];
            let mut max_s = f32::NEG_INFINITY;
            for bi in 0..n_blk {
                let mut dot = 0.0f32;
                for di in 0..d { dot += q_f[q_off + di] * kc_f[(bh * n_blk + bi) * d + di]; }
                sc[bi] = dot * scale;
                if sc[bi] > max_s { max_s = sc[bi]; }
            }
            let max_valid_blk = qi / block_size;
            let mut rank_v: Vec<(f32, usize)> = (0..n_blk)
                .filter(|&bi| bi <= max_valid_blk)
                .map(|bi| (sc[bi], bi))
                .collect();
            rank_v.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            rank_v.truncate(top_n);

            let mut sum_c = 0.0f32;
            let mut wc = vec![0.0f32; n_blk];
            for bi in 0..n_blk { wc[bi] = (sc[bi] - max_s).exp(); sum_c += wc[bi]; }
            let mut o_cmp = vec![0.0f32; d];
            for bi in 0..n_blk {
                let w = wc[bi] / sum_c;
                for di in 0..d { o_cmp[di] += w * vc_f[(bh * n_blk + bi) * d + di]; }
            }

            // 2. Selected fine-grained attention
            let mut o_slc = vec![0.0f32; d];
            let mut slc_idx = Vec::new();
            let mut slc_sc = Vec::new();
            let mut max_slc = f32::NEG_INFINITY;
            for &(_, blk) in &rank_v {
                let ks = blk * block_size;
                let ke = (ks + block_size).min(qi + 1).min(s_kv);
                for ki in ks..ke {
                    let mut dot = 0.0f32;
                    for di in 0..d { dot += q_f[q_off + di] * k_f[(bh * s_kv + ki) * d + di]; }
                    let v_s = dot * scale;
                    if v_s > max_slc { max_slc = v_s; }
                    slc_idx.push(ki);
                    slc_sc.push(v_s);
                }
            }
            if !slc_idx.is_empty() {
                let mut sum_s = 0.0f32;
                for s in &mut slc_sc { *s = (*s - max_slc).exp(); sum_s += *s; }
                for (m, &ki) in slc_idx.iter().enumerate() {
                    let w = slc_sc[m] / sum_s;
                    for di in 0..d { o_slc[di] += w * v_f[(bh * s_kv + ki) * d + di]; }
                }
            }

            let row = bh * s_q + qi;
            let (g0, g1, g2) = (g_f[row * 3], g_f[row * 3 + 1], g_f[row * 3 + 2]);
            for di in 0..d {
                out[q_off + di] = g0 * o_cmp[di] + g1 * o_slc[di] + g2 * o_win[q_off + di];
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, s_q as i64, d as i64], &out)?;
    if q.dtype() == ScalarDType::F32 { Ok(out_t) } else { out_t.cast(ctx, q.dtype()) }
}

pub fn cpu_dilated_sparse_attn_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    dilation: usize,
    is_causal: bool,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    if dilation == 0 {
        return Err(ComputeError::InvalidArgument("dilation must be >= 1"));
    }
    let qd = q.dims();
    let kd = k.dims();
    let (b, h, s_q, d, s_kv) = (qd[0], qd[1], qd[2], qd[3], kd[2]);
    let q_f = q.to_f32_vec(ctx)?;
    let k_f = k.to_f32_vec(ctx)?;
    let v_f = v.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; b * h * s_q * d];
    for bh in 0..(b * h) {
        for qi in 0..s_q {
            let lim = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
            let q_off = (bh * s_q + qi) * d;
            let mut ks = Vec::new();
            let mut sc = Vec::new();
            let mut max_s = f32::NEG_INFINITY;
            let mut ki = 0usize;
            while ki < lim {
                let mut dot = 0.0f32;
                for di in 0..d { dot += q_f[q_off + di] * k_f[(bh * s_kv + ki) * d + di]; }
                let s = dot * scale;
                if s > max_s { max_s = s; }
                ks.push(ki);
                sc.push(s);
                ki += dilation;
            }
            let mut sum_e = 0.0f32;
            for s in &mut sc { *s = (*s - max_s).exp(); sum_e += *s; }
            for (m, &k_i) in ks.iter().enumerate() {
                let w = sc[m] / sum_e;
                for di in 0..d { out[q_off + di] += w * v_f[(bh * s_kv + k_i) * d + di]; }
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, s_q as i64, d as i64], &out)?;
    if q.dtype() == ScalarDType::F32 { Ok(out_t) } else { out_t.cast(ctx, q.dtype()) }
}

/// CPU reference for DeepSeek-V4 HCA (Heavily Compressed Attention) & CSA (Compressed Sparse Attention).
#[allow(clippy::too_many_arguments)]
pub fn cpu_hca_csa_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    compress_ratio: usize,
    top_k: Option<usize>,
    window_size: usize,
    local_gate: f32,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h, s_q, d, s_kv) = (qd[0], qd[1], qd[2], qd[3], kd[2]);
    let r = compress_ratio.max(1);
    let s_cmp = s_kv.div_ceil(r);
    let q_f = q.to_f32_vec(ctx)?;
    let k_f = k.to_f32_vec(ctx)?;
    let v_f = v.to_f32_vec(ctx)?;

    let o_loc_t = crate::kernels::ssm_flex_cpu::cpu_flex_attention_fwd(
        ctx, q, k, v, FlexScoreMod::SlidingWindow, window_size, scale, 50.0, None, None, None,
    )?;
    let o_loc = o_loc_t.to_f32_vec(ctx)?;

    let mut out = vec![0.0f32; b * h * s_q * d];
    for bh in 0..(b * h) {
        let mut kc = vec![0.0f32; s_cmp * d];
        let mut vc = vec![0.0f32; s_cmp * d];
        for c in 0..s_cmp {
            let s0 = c * r;
            let s1 = (s0 + r).min(s_kv);
            let inv = 1.0 / ((s1 - s0) as f32);
            for s in s0..s1 {
                for di in 0..d {
                    kc[c * d + di] += k_f[(bh * s_kv + s) * d + di] * inv;
                    vc[c * d + di] += v_f[(bh * s_kv + s) * d + di] * inv;
                }
            }
        }
        for qi in 0..s_q {
            let valid = (qi / r + 1).min(s_cmp);
            let q_off = (bh * s_q + qi) * d;
            let mut pairs: Vec<(f32, usize)> = (0..valid)
                .map(|c| {
                    let mut dot = 0.0f32;
                    for di in 0..d { dot += q_f[q_off + di] * kc[c * d + di]; }
                    (dot * scale, c)
                })
                .collect();
            if let Some(tk) = top_k {
                if tk < pairs.len() {
                    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    pairs.truncate(tk);
                }
            }
            let max_s = pairs.iter().map(|x| x.0).fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = pairs.iter().map(|x| (x.0 - max_s).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            let inv_e = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
            let mut o_g = vec![0.0f32; d];
            for (m, &(_, c)) in pairs.iter().enumerate() {
                let w = exps[m] * inv_e;
                for di in 0..d { o_g[di] += w * vc[c * d + di]; }
            }
            let wg = 1.0 - local_gate;
            for di in 0..d {
                out[q_off + di] = wg * o_g[di] + local_gate * o_loc[q_off + di];
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, s_q as i64, d as i64], &out)?;
    if q.dtype() == ScalarDType::F32 { Ok(out_t) } else { out_t.cast(ctx, q.dtype()) }
}

/// CPU reference for Motif 3 GDLA (Grouped Differential Latent Attention).
#[allow(clippy::too_many_arguments)]
pub fn cpu_gdla_attention_fwd(
    ctx: &ComputeContext,
    q1: &DenseTensor,
    q2: &DenseTensor,
    c_kv: &DenseTensor,
    lambda_val: f32,
    out_gate: Option<&DenseTensor>,
    is_causal: bool,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q1.dims();
    let cd = c_kv.dims();
    let (b, h, s_q, d_c, s_kv) = (qd[0], qd[1], qd[2], qd[3], cd[1]);
    let q1_f = q1.to_f32_vec(ctx)?;
    let q2_f = q2.to_f32_vec(ctx)?;
    let c_f = c_kv.to_f32_vec(ctx)?;
    let g_f = match out_gate { Some(g) => Some(g.to_f32_vec(ctx)?), None => None };
    let mut out = vec![0.0f32; b * h * s_q * d_c];

    for bi in 0..b {
        for hi in 0..h {
            let bh = bi * h + hi;
            for qi in 0..s_q {
                let lim = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
                let q_off = (bh * s_q + qi) * d_c;
                let mut sc1 = vec![0.0f32; lim];
                let mut sc2 = vec![0.0f32; lim];
                let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for ki in 0..lim {
                    let c_off = (bi * s_kv + ki) * d_c;
                    let (mut d1, mut d2) = (0.0f32, 0.0f32);
                    for d in 0..d_c {
                        let cv = c_f[c_off + d];
                        d1 += q1_f[q_off + d] * cv;
                        d2 += q2_f[q_off + d] * cv;
                    }
                    sc1[ki] = d1 * scale;
                    sc2[ki] = d2 * scale;
                    if sc1[ki] > m1 { m1 = sc1[ki]; }
                    if sc2[ki] > m2 { m2 = sc2[ki]; }
                }
                let (mut s1, mut s2) = (0.0f32, 0.0f32);
                for ki in 0..lim {
                    sc1[ki] = (sc1[ki] - m1).exp(); s1 += sc1[ki];
                    sc2[ki] = (sc2[ki] - m2).exp(); s2 += sc2[ki];
                }
                for ki in 0..lim {
                    let w = sc1[ki] / s1 - lambda_val * (sc2[ki] / s2);
                    let c_off = (bi * s_kv + ki) * d_c;
                    for d in 0..d_c { out[q_off + d] += w * c_f[c_off + d]; }
                }
                if let Some(gf) = &g_f {
                    for d in 0..d_c { out[q_off + d] *= gf[q_off + d]; }
                }
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, s_q as i64, d_c as i64], &out)?;
    if q1.dtype() == ScalarDType::F32 { Ok(out_t) } else { out_t.cast(ctx, q1.dtype()) }
}

/// Switch Transformer Auxiliary Load-Balancing Loss: `alpha * E * sum_e (f_e * P_e)`.
/// Returns `(aux_loss_scalar, expert_counts [E] I32)`.
pub fn moe_load_balance_loss(
    ctx: &ComputeContext,
    router_probs: &DenseTensor,
    topk_ids: &DenseTensor,
    num_experts: usize,
    alpha: f32,
) -> ComputeResult<(f32, DenseTensor)> {
    let pd = router_probs.dims();
    let (n, e) = (pd[0], num_experts);
    let probs_f = router_probs.to_f32_vec(ctx)?;
    let ids = topk_ids.to_vec::<i32>(ctx)?;
    let total_assignments = ids.len().max(1) as f32;
    let mut counts = vec![0i32; e];
    for &ei in &ids {
        if ei >= 0 && (ei as usize) < e {
            counts[ei as usize] += 1;
        }
    }
    let mut p_mean = vec![0.0f32; e];
    for tok in 0..n {
        for ei in 0..e {
            p_mean[ei] += probs_f[tok * e + ei];
        }
    }
    let inv_n = 1.0 / (n.max(1) as f32);
    let mut loss = 0.0f32;
    for ei in 0..e {
        let f_e = (counts[ei] as f32) / total_assignments;
        let p_e = p_mean[ei] * inv_n;
        loss += f_e * p_e;
    }
    loss *= alpha * (e as f32);
    let cnt_t = DenseTensor::from_slice(ctx, &[e as i64], &counts)?;
    Ok((loss, cnt_t))
}

/// CPU reference for DeepSeek-V3 Aux-Loss-Free Dynamic Router Bias Update.
pub fn cpu_moe_update_router_bias(
    ctx: &ComputeContext,
    router_bias: &DenseTensor,
    topk_ids: &DenseTensor,
    num_experts: usize,
    gamma: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let mut b = router_bias.to_f32_vec(ctx)?;
    let ids = topk_ids.to_vec::<i32>(ctx)?;
    let mut counts = vec![0i32; num_experts];
    for &ei in &ids {
        if ei >= 0 && (ei as usize) < num_experts {
            counts[ei as usize] += 1;
        }
    }
    let mean_c = (ids.len() as f32) / (num_experts.max(1) as f32);
    for ei in 0..num_experts {
        let diff = mean_c - (counts[ei] as f32);
        let sgn = if diff > 0.0 { 1.0 } else if diff < 0.0 { -1.0 } else { 0.0 };
        b[ei] += gamma * sgn;
    }
    let new_b = DenseTensor::from_f32_slice(ctx, &[num_experts as i64], &b)?;
    let cnt_t = DenseTensor::from_slice(ctx, &[num_experts as i64], &counts)?;
    Ok((new_b, cnt_t))
}

/// CPU reference for DeepSeek-V4 mHC (Sinkhorn-Knopp Doubly Stochastic Hyper-Connections).
pub fn cpu_mhc_sinkhorn_residual(
    ctx: &ComputeContext,
    streams: &DenseTensor,
    h_raw: &DenseTensor,
    sinkhorn_iters: usize,
) -> ComputeResult<DenseTensor> {
    let sd = streams.dims();
    let (n, m, d) = (sd[0], sd[1], sd[2]);
    let x_f = streams.to_f32_vec(ctx)?;
    let h_f = h_raw.to_f32_vec(ctx)?;
    let mut h: Vec<f32> = h_f.iter().map(|&v| v.exp()).collect();
    for _ in 0..sinkhorn_iters {
        for r in 0..m {
            let s: f32 = (0..m).map(|c| h[r * m + c]).sum();
            if s > 1e-12 { for c in 0..m { h[r * m + c] /= s; } }
        }
        for c in 0..m {
            let s: f32 = (0..m).map(|r| h[r * m + c]).sum();
            if s > 1e-12 { for r in 0..m { h[r * m + c] /= s; } }
        }
    }
    let mut out = vec![0.0f32; n * m * d];
    for ni in 0..n {
        for i in 0..m {
            for j in 0..m {
                let hij = h[i * m + j];
                for di in 0..d {
                    out[(ni * m + i) * d + di] += hij * x_f[(ni * m + j) * d + di];
                }
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(ctx, &[n as i64, m as i64, d as i64], &out)?;
    if streams.dtype() == ScalarDType::F32 { Ok(out_t) } else { out_t.cast(ctx, streams.dtype()) }
}
