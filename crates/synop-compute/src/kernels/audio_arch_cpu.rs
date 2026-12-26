//! Reference CPU implementations for Audio / Speech / Tokenizer architectures:
//! `stft_log_mel`, `rvq_quantize`, `fsq_quantize`, `conformer_conv_module`, `ctc_loss`.

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

pub fn cpu_stft_log_mel(
    ctx: &ComputeContext,
    wav: &DenseTensor,
    mel_fb: &DenseTensor,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> ComputeResult<DenseTensor> {
    let (b, l, n_mels) = (wav.dims()[0], wav.dims()[1], mel_fb.dims()[0]);
    let n_frames = if l >= win_length { (l - win_length) / hop_length + 1 } else { 1 };
    let f_bins = n_fft / 2 + 1;
    let w_f = wav.to_f32_vec(ctx)?;
    let m_f = mel_fb.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; b * n_frames * n_mels];
    let hann: Vec<f32> = (0..win_length)
        .map(|j| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * j as f32 / win_length as f32).cos()))
        .collect();
    let total_frames = b * n_frames;
    let n_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1).min(total_frames.max(1));
    let chunk_frames = total_frames.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (tid, out_chunk) in out.chunks_mut(chunk_frames * n_mels).enumerate() {
            let f_start = tid * chunk_frames;
            let w_ref = &w_f;
            let m_ref = &m_f;
            let h_ref = &hann;
            s.spawn(move || {
                let mut power = vec![0.0f32; f_bins];
                let count = out_chunk.len() / n_mels;
                for local_f in 0..count {
                    let gf = f_start + local_f;
                    let bi = gf / n_frames;
                    let fi = gf % n_frames;
                    for (k, p_slot) in power.iter_mut().enumerate() {
                        let (mut re, mut im) = (0.0f32, 0.0f32);
                        let ang_step = -2.0 * std::f32::consts::PI * (k as f32) / (n_fft as f32);
                        for (j, &hv) in h_ref[..win_length].iter().enumerate() {
                            let pos = fi * hop_length + j;
                            let sv = if pos < l { w_ref[bi * l + pos] * hv } else { 0.0 };
                            let (sn, cs) = (ang_step * j as f32).sin_cos();
                            re += sv * cs;
                            im += sv * sn;
                        }
                        *p_slot = re * re + im * im;
                    }
                    for mi in 0..n_mels {
                        let acc: f32 = (0..f_bins).map(|k| power[k] * m_ref[mi * f_bins + k]).sum();
                        out_chunk[local_f * n_mels + mi] = acc.max(1e-6).ln();
                    }
                }
            });
        }
    });
    DenseTensor::from_f32_slice(ctx, &[b as i64, n_frames as i64, n_mels as i64], &out)
}

pub fn cpu_rvq_quantize(ctx: &ComputeContext, x: &DenseTensor, codebooks: &DenseTensor) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let (n, d, l, c) = (x.dims()[0], x.dims()[1], codebooks.dims()[0], codebooks.dims()[1]);
    let x_f = x.to_f32_vec(ctx)?;
    let cb_f = codebooks.to_f32_vec(ctx)?;
    let mut out_q = vec![0.0f32; n * d];
    let mut out_ids = vec![0i32; n * l];
    for ni in 0..n {
        let mut res = x_f[ni * d..(ni + 1) * d].to_vec();
        for li in 0..l {
            let mut best_d = f32::INFINITY;
            let mut best_c = 0usize;
            for ci in 0..c {
                let off = (li * c + ci) * d;
                let d2: f32 = (0..d).map(|di| { let df = res[di] - cb_f[off + di]; df * df }).sum();
                if d2 < best_d { best_d = d2; best_c = ci; }
            }
            out_ids[ni * l + li] = best_c as i32;
            let off = (li * c + best_c) * d;
            for di in 0..d {
                res[di] -= cb_f[off + di];
                out_q[ni * d + di] += cb_f[off + di];
            }
        }
    }
    Ok((
        DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &out_q)?,
        DenseTensor::from_slice(ctx, &[n as i64, l as i64], &out_ids)?,
    ))
}

pub fn cpu_fsq_quantize(ctx: &ComputeContext, x: &DenseTensor, levels: &DenseTensor) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let (n, d) = (x.dims()[0], x.dims()[1]);
    let x_f = x.to_f32_vec(ctx)?;
    let lv = levels.to_vec::<i32>(ctx)?;
    let mut out_q = vec![0.0f32; n * d];
    let mut out_idx = vec![0i32; n];
    for ni in 0..n {
        let (mut code, mut stride) = (0i32, 1i32);
        for di in 0..d {
            let l_d = lv[di];
            let hw = ((l_d as f32) * 0.5).floor();
            let q_int = (x_f[ni * d + di].tanh() * hw).round().clamp(-hw, (l_d - 1) as f32 - hw);
            out_q[ni * d + di] = if hw > 0.0 { q_int / hw } else { 0.0 };
            code += ((q_int + hw) as i32) * stride;
            stride *= l_d;
        }
        out_idx[ni] = code;
    }
    Ok((
        DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &out_q)?,
        DenseTensor::from_slice(ctx, &[n as i64], &out_idx)?,
    ))
}

pub fn cpu_conformer_conv_module(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pw1_w: &DenseTensor,
    dw_w: &DenseTensor,
    pw2_w: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let (b, t, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let k = dw_w.dims()[1];
    let x_2d = x.reshape(&[(b * t) as i64, d as i64])?;
    let h1 = crate::ops::matmul_ex(ctx, &x_2d, pw1_w, false, true)?;
    let h1_own: Vec<f32>;
    let h1_f: &[f32] = if let Ok(s) = h1.as_host_f32() { s } else { h1_own = h1.to_f32_vec(ctx)?; &h1_own };
    let dw_f = dw_w.to_f32_vec(ctx)?;
    let hk = (k / 2) as isize;
    // 1. Precompute GLU once in parallel (cuts exp() calls by k = 31x!)
    let mut glu = vec![0.0f32; b * t * d];
    crate::kernels::cpu_pool::cpu_parallel_rows_mut(&mut glu, d, 8, |row0, chunk| {
        let n_rows = chunk.len() / d;
        for r in 0..n_rows {
            let src = (row0 + r) * (2 * d);
            let dst = &mut chunk[r * d..(r + 1) * d];
            for di in 0..d {
                let a = h1_f[src + di];
                let g = h1_f[src + d + di];
                dst[di] = a / (1.0 + (-g).exp());
            }
        }
    });
    // 2. Parallel depthwise conv1d + SiLU over (b, t) rows
    let mut h_t = DenseTensor::allocate(ctx, &[(b * t) as i64, d as i64], synop_dtype::ScalarDType::F32)?;
    {
        let h_dw = h_t.as_host_f32_mut()?;
        crate::kernels::cpu_pool::cpu_parallel_rows_mut(h_dw, d, 8, |row0, chunk| {
            let n_rows = chunk.len() / d;
            for r in 0..n_rows {
                let rg = row0 + r;
                let bi = rg / t;
                let ti = rg - bi * t;
                let dst = &mut chunk[r * d..(r + 1) * d];
                dst.fill(0.0);
                for ki in 0..k {
                    let ts = ti as isize + ki as isize - hk;
                    if ts >= 0 && ts < t as isize {
                        let g_row = &glu[(bi * t + ts as usize) * d..(bi * t + ts as usize + 1) * d];
                        for di in 0..d {
                            dst[di] += g_row[di] * dw_f[di * k + ki];
                        }
                    }
                }
                for v in dst.iter_mut() {
                    *v = *v / (1.0 + (-*v).exp());
                }
            }
        });
    }
    let y = crate::ops::matmul_ex(ctx, &h_t, pw2_w, false, true)?;
    y.reshape(&[b as i64, t as i64, d as i64])
}

pub fn cpu_ctc_loss(
    ctx: &ComputeContext,
    log_probs: &DenseTensor,
    targets: &DenseTensor,
    input_lengths: &DenseTensor,
    target_lengths: &DenseTensor,
    blank: usize,
) -> ComputeResult<DenseTensor> {
    let (_, b, v, l_max) = (log_probs.dims()[0], log_probs.dims()[1], log_probs.dims()[2], targets.dims()[1]);
    let lp_own: Vec<f32>;
    let lp: &[f32] = if let Ok(s) = log_probs.as_host_f32() {
        s
    } else {
        lp_own = log_probs.to_f32_vec(ctx)?;
        &lp_own
    };
    let tgt = targets.to_vec::<i32>(ctx)?;
    let in_l = input_lengths.to_vec::<i32>(ctx)?;
    let tg_l = target_lengths.to_vec::<i32>(ctx)?;
    let log_add = |x: f32, y: f32| -> f32 {
        if x <= -1e29 { return y; }
        if y <= -1e29 { return x; }
        let m = x.max(y);
        m + ((x - m).exp() + (y - m).exp()).ln()
    };
    let mut losses = DenseTensor::allocate(ctx, &[b as i64], synop_dtype::ScalarDType::F32)?;
    let losses_s = losses.as_host_f32_mut()?;
    let mut prev = Vec::new();
    let mut curr = Vec::new();
    let mut ext = Vec::new();
    for bi in 0..b {
        let (t_len, l_len) = (in_l[bi] as usize, tg_l[bi] as usize);
        let s_len = 2 * l_len + 1;
        ext.clear();
        ext.extend((0..s_len).map(|i| if i % 2 == 0 { blank } else { tgt[bi * l_max + i / 2] as usize }));
        prev.clear();
        prev.resize(s_len, -1e30f32);
        curr.resize(s_len, -1e30f32);
        prev[0] = lp[bi * v + ext[0]];
        if s_len > 1 { prev[1] = lp[bi * v + ext[1]]; }
        for t in 1..t_len {
            for s in 0..s_len {
                let mut val = prev[s];
                if s >= 1 { val = log_add(val, prev[s - 1]); }
                if s >= 2 && ext[s] != blank && ext[s] != ext[s - 2] { val = log_add(val, prev[s - 2]); }
                curr[s] = val + lp[(t * b + bi) * v + ext[s]];
            }
            core::mem::swap(&mut prev, &mut curr);
        }
        losses_s[bi] = -(if s_len > 1 { log_add(prev[s_len - 1], prev[s_len - 2]) } else { prev[0] });
    }
    Ok(losses)
}

pub fn cpu_conformer_conv_module_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    pw1_w: &DenseTensor,
    dw_w: &DenseTensor,
    pw2_w: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let (b, t, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    let k = dw_w.dims()[1];
    let bt = b * t;
    let dt = x.dtype();
    let to_dt = |tens: DenseTensor| if dt == synop_dtype::ScalarDType::F32 { Ok(tens) } else { tens.cast(ctx, dt) };

    let x_t = x.cast(ctx, synop_dtype::ScalarDType::F32)?.reshape(&[bt as i64, d as i64])?;
    let p1_t = pw1_w.cast(ctx, synop_dtype::ScalarDType::F32)?;
    let dwf = dw_w.to_f32_vec(ctx)?;
    let p2_t = pw2_w.cast(ctx, synop_dtype::ScalarDType::F32)?;
    let go_t = grad_out.cast(ctx, synop_dtype::ScalarDType::F32)?.reshape(&[bt as i64, d as i64])?;

    let h1 = crate::ops::matmul_ex(ctx, &x_t, &p1_t, false, true)?;
    let hk = (k / 2) as isize;
    let mut conv_out = vec![0.0f32; bt * d];
    let mut h_dw_t = DenseTensor::allocate(ctx, &[bt as i64, d as i64], synop_dtype::ScalarDType::F32)?;
    {
        let h1f = h1.as_host_f32()?;
        let h_dw = h_dw_t.as_host_f32_mut()?;
        for bi in 0..b {
            for ti in 0..t {
                for di in 0..d {
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        let ts = ti as isize + ki as isize - hk;
                        if ts >= 0 && ts < t as isize {
                            let base = (bi * t + ts as usize) * (2 * d);
                            let (a, g) = (h1f[base + di], h1f[base + d + di]);
                            acc += (a / (1.0 + (-g).exp())) * dwf[di * k + ki];
                        }
                    }
                    let idx = (bi * t + ti) * d + di;
                    conv_out[idx] = acc;
                    h_dw[idx] = acc / (1.0 + (-acc).exp());
                }
            }
        }
    }
    let d_pw2 = to_dt(crate::ops::matmul_ex(ctx, &go_t, &h_dw_t, true, false)?)?;
    drop(h_dw_t);
    let mut d_conv_t = crate::ops::matmul_ex(ctx, &go_t, &p2_t, false, false)?;
    drop(go_t);
    drop(p2_t);
    {
        let d_conv = d_conv_t.as_host_f32_mut()?;
        for i in 0..(bt * d) {
            let sig = 1.0 / (1.0 + (-conv_out[i]).exp());
            d_conv[i] *= sig * (1.0 + conv_out[i] * (1.0 - sig));
        }
    }
    drop(conv_out);

    let mut dh1_t = DenseTensor::allocate(ctx, &[bt as i64, (2 * d) as i64], synop_dtype::ScalarDType::F32)?;
    let mut ddw_t = DenseTensor::allocate(ctx, &[d as i64, k as i64], synop_dtype::ScalarDType::F32)?;
    {
        let h1f = h1.as_host_f32()?;
        let d_conv = d_conv_t.as_host_f32()?;
        let d_h1 = dh1_t.as_host_f32_mut()?;
        let d_dw = ddw_t.as_host_f32_mut()?;
        d_dw.fill(0.0);
        for bi in 0..b {
            for ti in 0..t {
                for di in 0..d {
                    let mut d_glu = 0.0f32;
                    for ki in 0..k {
                        let to = ti as isize - ki as isize + hk;
                        if to >= 0 && to < t as isize {
                            d_glu += d_conv[(bi * t + to as usize) * d + di] * dwf[di * k + ki];
                        }
                        let ts = ti as isize + ki as isize - hk;
                        if ts >= 0 && ts < t as isize {
                            let base = (bi * t + ts as usize) * (2 * d);
                            let (a, g) = (h1f[base + di], h1f[base + d + di]);
                            d_dw[di * k + ki] += d_conv[(bi * t + ti) * d + di] * (a / (1.0 + (-g).exp()));
                        }
                    }
                    let base = (bi * t + ti) * (2 * d);
                    let (a, g) = (h1f[base + di], h1f[base + d + di]);
                    let sig = 1.0 / (1.0 + (-g).exp());
                    d_h1[base + di] = d_glu * sig;
                    d_h1[base + d + di] = d_glu * a * sig * (1.0 - sig);
                }
            }
        }
    }
    drop(h1);
    drop(d_conv_t);
    drop(dwf);
    let d_dw_out = to_dt(ddw_t)?;
    let d_pw1 = to_dt(crate::ops::matmul_ex(ctx, &dh1_t, &x_t, true, false)?)?;
    drop(x_t);
    let dx = to_dt(crate::ops::matmul_ex(ctx, &dh1_t, &p1_t, false, false)?.reshape(&[b as i64, t as i64, d as i64])?)?;
    Ok((dx, d_pw1, d_dw_out, d_pw2))
}

pub fn cpu_ctc_loss_bwd(
    ctx: &ComputeContext,
    log_probs: &DenseTensor,
    targets: &DenseTensor,
    input_lengths: &DenseTensor,
    target_lengths: &DenseTensor,
    blank: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let (t_max, b, v, l_max) = (log_probs.dims()[0], log_probs.dims()[1], log_probs.dims()[2], targets.dims()[1]);
    let lp_own: Vec<f32>;
    let lp: &[f32] = if let Ok(s) = log_probs.as_host_f32() {
        s
    } else {
        lp_own = log_probs.to_f32_vec(ctx)?;
        &lp_own
    };
    let tgt = targets.to_vec::<i32>(ctx)?;
    let in_l = input_lengths.to_vec::<i32>(ctx)?;
    let tg_l = target_lengths.to_vec::<i32>(ctx)?;
    let log_add = |x: f32, y: f32| -> f32 {
        if x <= -1e29 { return y; }
        if y <= -1e29 { return x; }
        let m = x.max(y);
        m + ((x - m).exp() + (y - m).exp()).ln()
    };
    let mut losses_t = DenseTensor::allocate(ctx, &[b as i64], synop_dtype::ScalarDType::F32)?;
    let mut dlp_t = DenseTensor::allocate(ctx, &[t_max as i64, b as i64, v as i64], synop_dtype::ScalarDType::F32)?;
    {
        let losses = losses_t.as_host_f32_mut()?;
        let dlp = dlp_t.as_host_f32_mut()?;
        dlp.fill(0.0);
        for bi in 0..b {
            let (t_len, l_len) = (in_l[bi] as usize, tg_l[bi] as usize);
            let s_len = 2 * l_len + 1;
            let ext: Vec<usize> = (0..s_len).map(|i| if i % 2 == 0 { blank } else { tgt[bi * l_max + i / 2] as usize }).collect();
            let mut alpha = vec![-1e30f32; t_len * s_len];
            alpha[0] = lp[bi * v + ext[0]];
            if s_len > 1 { alpha[1] = lp[bi * v + ext[1]]; }
            for t in 1..t_len {
                for s in 0..s_len {
                    let mut val = alpha[(t - 1) * s_len + s];
                    if s >= 1 { val = log_add(val, alpha[(t - 1) * s_len + s - 1]); }
                    if s >= 2 && ext[s] != blank && ext[s] != ext[s - 2] { val = log_add(val, alpha[(t - 1) * s_len + s - 2]); }
                    alpha[t * s_len + s] = val + lp[(t * b + bi) * v + ext[s]];
                }
            }
            let total_lp = if s_len > 1 {
                log_add(alpha[(t_len - 1) * s_len + s_len - 1], alpha[(t_len - 1) * s_len + s_len - 2])
            } else {
                alpha[(t_len - 1) * s_len]
            };
            losses[bi] = -total_lp;

            let mut beta = vec![-1e30f32; s_len];
            let mut b_emit = vec![0.0f32; s_len];
            let mut b_prev = vec![-1e30f32; s_len];
            beta[s_len - 1] = 0.0;
            if s_len > 1 { beta[s_len - 2] = 0.0; }
            for t in (0..t_len).rev() {
                for vi in 0..v {
                    let off = (t * b + bi) * v + vi;
                    dlp[off] = lp[off].exp();
                }
                for s in 0..s_len {
                    let ab = alpha[t * s_len + s] + beta[s];
                    if ab > -1e25 {
                        dlp[(t * b + bi) * v + ext[s]] -= (ab - total_lp).exp();
                    }
                }
                if t > 0 {
                    for s in 0..s_len {
                        b_emit[s] = beta[s] + lp[(t * b + bi) * v + ext[s]];
                    }
                    for s in 0..s_len {
                        let mut val = b_emit[s];
                        if s + 1 < s_len { val = log_add(val, b_emit[s + 1]); }
                        if s + 2 < s_len && ext[s] != ext[s + 2] { val = log_add(val, b_emit[s + 2]); }
                        b_prev[s] = val;
                    }
                    core::mem::swap(&mut beta, &mut b_prev);
                }
            }
        }
    }
    Ok((losses_t, dlp_t))
}
