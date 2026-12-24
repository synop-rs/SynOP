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
    let l_f = logits.to_f32_vec(ctx)?;
    let b_f = match router_bias { Some(x) => Some(x.to_f32_vec(ctx)?), None => None };
    let mut out_w = vec![0.0f32; n * k];
    let mut out_id = vec![0i32; n * k];

    for tok in 0..n {
        let row = &l_f[tok * e..(tok + 1) * e];
        let probs: Vec<f32> = if use_sigmoid {
            row.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect()
        } else {
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - mx).exp()).collect();
            let s: f32 = exps.iter().sum();
            exps.into_iter().map(|v| v / s).collect()
        };
        let mut pairs: Vec<(f32, usize)> = probs
            .iter()
            .enumerate()
            .map(|(i, &p)| (b_f.as_ref().map_or(p, |bf| p + bf[i]), i))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut w_sum = 0.0f32;
        for ki in 0..k {
            let idx = pairs[ki].1;
            out_id[tok * k + ki] = idx as i32;
            out_w[tok * k + ki] = probs[idx];
            w_sum += probs[idx];
        }
        if norm_weights && w_sum > 1e-12 {
            for ki in 0..k {
                out_w[tok * k + ki] /= w_sum;
            }
        }
    }
    let w_t = DenseTensor::from_f32_slice(ctx, &[n as i64, k as i64], &out_w)?;
    let id_t = DenseTensor::from_slice(ctx, &[n as i64, k as i64], &out_id)?;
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
            for i in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                let w_off = (ei * inter + i) * d;
                for j in 0..d {
                    g += xr[j] * wg_f[w_off + j];
                    u += xr[j] * wu_f[w_off + j];
                }
                h[i] = (g / (1.0 + (-g).exp())) * u;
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
