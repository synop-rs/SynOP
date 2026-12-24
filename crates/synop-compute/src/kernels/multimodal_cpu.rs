//! Reference CPU implementations for Multimodal Kernels:
//! `adaln_zero`, `mrope_3d`, `natten_2d`, `stft_log_mel`, `rvq_quantize`, `fsq_quantize`, `knn_3d`, `scatter_add`.

use synop_dtype::ScalarDType;

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

#[allow(clippy::too_many_arguments)]
pub fn cpu_adaln_zero(
    ctx: &ComputeContext,
    x: &DenseTensor,
    shift: &DenseTensor,
    scale: &DenseTensor,
    gate: Option<&DenseTensor>,
    residual: Option<&DenseTensor>,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let d = xd[x.rank() - 1];
    let n = x.numel() / d;
    let x_f = x.to_f32_vec(ctx)?;
    let sh_f = shift.to_f32_vec(ctx)?;
    let sc_f = scale.to_f32_vec(ctx)?;
    let g_f = match gate { Some(t) => Some(t.to_f32_vec(ctx)?), None => None };
    let r_f = match residual { Some(t) => Some(t.to_f32_vec(ctx)?), None => None };
    let bcast = shift.numel() == d;
    let mut out = vec![0.0f32; n * d];
    for row in 0..n {
        let base = row * d;
        let cbase = if bcast { 0 } else { base };
        let mean = x_f[base..base + d].iter().sum::<f32>() / (d as f32);
        let var = x_f[base..base + d].iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..d {
            let mut y = (x_f[base + i] - mean) * inv * (1.0 + sc_f[cbase + i]) + sh_f[cbase + i];
            if let (Some(gf), Some(rf)) = (&g_f, &r_f) {
                y = rf[base + i] + gf[cbase + i] * y;
            }
            out[base + i] = y;
        }
    }
    let out_dims: Vec<i64> = (0..x.rank()).map(|i| xd[i] as i64).collect();
    let t = DenseTensor::from_f32_slice(ctx, &out_dims, &out)?;
    if x.dtype() == ScalarDType::F32 { Ok(t) } else { t.cast(ctx, x.dtype()) }
}

pub fn cpu_mrope_3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pos_t: &DenseTensor,
    pos_h: &DenseTensor,
    pos_w: &DenseTensor,
    theta_base: f32,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let (b, h, s, d) = (xd[0], xd[1], xd[2], xd[3]);
    let half_d = d / 2;
    let pt = half_d / 3;
    let ph = half_d / 3;
    let x_f = x.to_f32_vec(ctx)?;
    let t_f = pos_t.to_f32_vec(ctx)?;
    let h_f = pos_h.to_f32_vec(ctx)?;
    let w_f = pos_w.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; x_f.len()];
    for bi in 0..b {
        for hi in 0..h {
            for si in 0..s {
                let bh = bi * h + hi;
                for p in 0..half_d {
                    let (pos, lp, sp) = if p < pt {
                        (t_f[bi * s + si], p, pt)
                    } else if p < pt + ph {
                        (h_f[bi * s + si], p - pt, ph)
                    } else {
                        (w_f[bi * s + si], p - (pt + ph), half_d - (pt + ph))
                    };
                    let freq = theta_base.powf(-(lp as f32) / (sp.max(1) as f32));
                    let (sa, ca) = (pos * freq).sin_cos();
                    let off = (bh * s + si) * d + 2 * p;
                    let (x0, x1) = (x_f[off], x_f[off + 1]);
                    out[off] = x0 * ca - x1 * sa;
                    out[off + 1] = x0 * sa + x1 * ca;
                }
            }
        }
    }
    let t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, s as i64, d as i64], &out)?;
    if x.dtype() == ScalarDType::F32 { Ok(t) } else { t.cast(ctx, x.dtype()) }
}

pub fn cpu_natten_2d(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    kernel_size: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let (b, h, ht, wt, d) = (qd[0], qd[1], qd[2], qd[3], qd[4]);
    let hw = ht * wt;
    let rad = (kernel_size / 2) as isize;
    let q_f = q.to_f32_vec(ctx)?;
    let k_f = k.to_f32_vec(ctx)?;
    let v_f = v.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; q_f.len()];
    for bh in 0..(b * h) {
        for y in 0..ht {
            for x in 0..wt {
                let pix = y * wt + x;
                let q_off = (bh * hw + pix) * d;
                let y0 = (y as isize - rad).max(0) as usize;
                let y1 = (y as isize + rad).min(ht as isize - 1) as usize;
                let x0 = (x as isize - rad).max(0) as usize;
                let x1 = (x as isize + rad).min(wt as isize - 1) as usize;
                let mut sc = Vec::new();
                let mut coords = Vec::new();
                let mut mx = f32::NEG_INFINITY;
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let k_off = (bh * hw + ny * wt + nx) * d;
                        let mut dot = 0.0f32;
                        for di in 0..d { dot += q_f[q_off + di] * k_f[k_off + di]; }
                        let s = dot * scale;
                        if s > mx { mx = s; }
                        sc.push(s);
                        coords.push(k_off);
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut sc { *s = (*s - mx).exp(); sum_e += *s; }
                for (m, &k_off) in coords.iter().enumerate() {
                    let w = sc[m] / sum_e;
                    for di in 0..d { out[q_off + di] += w * v_f[k_off + di]; }
                }
            }
        }
    }
    let t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, ht as i64, wt as i64, d as i64], &out)?;
    if q.dtype() == ScalarDType::F32 { Ok(t) } else { t.cast(ctx, q.dtype()) }
}

pub fn cpu_stft_log_mel(
    ctx: &ComputeContext,
    wav: &DenseTensor,
    mel_fb: &DenseTensor,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> ComputeResult<DenseTensor> {
    let wd = wav.dims();
    let md = mel_fb.dims();
    let (b, l, n_mels) = (wd[0], wd[1], md[0]);
    let n_frames = if l >= win_length { (l - win_length) / hop_length + 1 } else { 1 };
    let f_bins = n_fft / 2 + 1;
    let w_f = wav.to_f32_vec(ctx)?;
    let m_f = mel_fb.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; b * n_frames * n_mels];
    let hann: Vec<f32> = (0..win_length)
        .map(|j| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * j as f32 / win_length as f32).cos()))
        .collect();
    for bi in 0..b {
        for fi in 0..n_frames {
            let mut power = vec![0.0f32; f_bins];
            for k in 0..f_bins {
                let (mut re, mut im) = (0.0f32, 0.0f32);
                let ang_step = -2.0 * std::f32::consts::PI * (k as f32) / (n_fft as f32);
                for j in 0..win_length {
                    let pos = fi * hop_length + j;
                    let s = if pos < l { w_f[bi * l + pos] * hann[j] } else { 0.0 };
                    let (sn, cs) = (ang_step * j as f32).sin_cos();
                    re += s * cs;
                    im += s * sn;
                }
                power[k] = re * re + im * im;
            }
            for mi in 0..n_mels {
                let mut acc = 0.0f32;
                for k in 0..f_bins { acc += power[k] * m_f[mi * f_bins + k]; }
                out[(bi * n_frames + fi) * n_mels + mi] = acc.max(1e-6).ln();
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[b as i64, n_frames as i64, n_mels as i64], &out)
}

pub fn cpu_rvq_quantize(
    ctx: &ComputeContext,
    x: &DenseTensor,
    codebooks: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let xd = x.dims();
    let cd = codebooks.dims();
    let (n, d, l, c) = (xd[0], xd[1], cd[0], cd[1]);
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
    let qt = DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &out_q)?;
    let it = DenseTensor::from_slice(ctx, &[n as i64, l as i64], &out_ids)?;
    Ok((qt, it))
}

pub fn cpu_fsq_quantize(
    ctx: &ComputeContext,
    x: &DenseTensor,
    levels: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let xd = x.dims();
    let (n, d) = (xd[0], xd[1]);
    let x_f = x.to_f32_vec(ctx)?;
    let lv = levels.to_vec::<i32>(ctx)?;
    let mut out_q = vec![0.0f32; n * d];
    let mut out_idx = vec![0i32; n];
    for ni in 0..n {
        let mut code = 0i32;
        let mut stride = 1i32;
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
    let qt = DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &out_q)?;
    let it = DenseTensor::from_slice(ctx, &[n as i64], &out_idx)?;
    Ok((qt, it))
}

pub fn cpu_knn_3d(
    ctx: &ComputeContext,
    query: &DenseTensor,
    support: &DenseTensor,
    k: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let qd = query.dims();
    let sd = support.dims();
    let (b, n, d, m) = (qd[0], qd[1], qd[2], sd[1]);
    let q_f = query.to_f32_vec(ctx)?;
    let s_f = support.to_f32_vec(ctx)?;
    let mut out_i = vec![0i32; b * n * k];
    let mut out_d = vec![0.0f32; b * n * k];
    for bi in 0..b {
        for ni in 0..n {
            let qo = (bi * n + ni) * d;
            let mut dists: Vec<(f32, usize)> = (0..m)
                .map(|mi| {
                    let so = (bi * m + mi) * d;
                    let d2: f32 = (0..d).map(|di| { let df = q_f[qo + di] - s_f[so + di]; df * df }).sum();
                    (d2, mi)
                })
                .collect();
            dists.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let oo = (bi * n + ni) * k;
            for ki in 0..k {
                out_i[oo + ki] = dists[ki].1 as i32;
                out_d[oo + ki] = dists[ki].0;
            }
        }
    }
    let it = DenseTensor::from_slice(ctx, &[b as i64, n as i64, k as i64], &out_i)?;
    let dt = DenseTensor::from_f32_slice(ctx, &[b as i64, n as i64, k as i64], &out_d)?;
    Ok((it, dt))
}

pub fn cpu_scatter_add(
    ctx: &ComputeContext,
    src: &DenseTensor,
    index: &DenseTensor,
    dim_size: usize,
) -> ComputeResult<DenseTensor> {
    let sd = src.dims();
    let (e, d) = (sd[0], sd[1]);
    let s_f = src.to_f32_vec(ctx)?;
    let idx = index.to_vec::<i32>(ctx)?;
    let mut out = vec![0.0f32; dim_size * d];
    for ei in 0..e {
        let r = idx[ei];
        if r >= 0 && (r as usize) < dim_size {
            for di in 0..d { out[(r as usize) * d + di] += s_f[ei * d + di]; }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[dim_size as i64, d as i64], &out)
}
