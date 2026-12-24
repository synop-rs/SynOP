//! Reference CPU implementations for Extended Architectures:
//! `roi_align_2d`, `nms_2d`, `dino_koleo_loss`, `dino_sinkhorn_knopp`,
//! `causal_conv3d`, `patchify_3d`, `unpatchify_3d`, `video_sta_3d`,
//! `conformer_conv_module`, `ctc_loss`, `fps_3d`, `ball_query_3d`, `gnn_segment_softmax`, `fno2d_spectral_conv`.

use synop_dtype::ScalarDType;

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

pub fn cpu_roi_align_2d(
    ctx: &ComputeContext,
    input: &DenseTensor,
    rois: &DenseTensor,
    oh: usize,
    ow: usize,
    spatial_scale: f32,
    sampling_ratio: usize,
) -> ComputeResult<DenseTensor> {
    let id = input.dims();
    let rd = rois.dims();
    let (c, h, w, m) = (id[1], id[2], id[3], rd[0]);
    let in_f = input.to_f32_vec(ctx)?;
    let r_f = rois.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; m * c * oh * ow];
    for mi in 0..m {
        let bi = r_f[mi * 5] as usize;
        let x1 = r_f[mi * 5 + 1] * spatial_scale - 0.5;
        let y1 = r_f[mi * 5 + 2] * spatial_scale - 0.5;
        let x2 = r_f[mi * 5 + 3] * spatial_scale - 0.5;
        let y2 = r_f[mi * 5 + 4] * spatial_scale - 0.5;
        let bin_w = (x2 - x1).max(0.0) / (ow as f32);
        let bin_h = (y2 - y1).max(0.0) / (oh as f32);
        let sr_h = if sampling_ratio > 0 { sampling_ratio } else { (bin_h.ceil() as usize).max(1) };
        let sr_w = if sampling_ratio > 0 { sampling_ratio } else { (bin_w.ceil() as usize).max(1) };
        for ci in 0..c {
            let feat = &in_f[(bi * c + ci) * h * w..(bi * c + ci + 1) * h * w];
            for ph in 0..oh {
                for pw in 0..ow {
                    let mut acc = 0.0f32;
                    for iy in 0..sr_h {
                        let mut y = y1 + ph as f32 * bin_h + (iy as f32 + 0.5) * bin_h / sr_h as f32;
                        if y < -1.0 || y > h as f32 { continue; }
                        if y <= 0.0 { y = 0.0; }
                        let mut y_lo = y as usize;
                        let mut y_hi = y_lo + 1;
                        if y_lo >= h - 1 { y_lo = h - 1; y_hi = h - 1; y = y_lo as f32; }
                        let ly = y - y_lo as f32;
                        let hy = 1.0 - ly;
                        for ix in 0..sr_w {
                            let mut x = x1 + pw as f32 * bin_w + (ix as f32 + 0.5) * bin_w / sr_w as f32;
                            if x < -1.0 || x > w as f32 { continue; }
                            if x <= 0.0 { x = 0.0; }
                            let mut x_lo = x as usize;
                            let mut x_hi = x_lo + 1;
                            if x_lo >= w - 1 { x_lo = w - 1; x_hi = w - 1; x = x_lo as f32; }
                            let lx = x - x_lo as f32;
                            let hx = 1.0 - lx;
                            acc += hy * hx * feat[y_lo * w + x_lo]
                                 + hy * lx * feat[y_lo * w + x_hi]
                                 + ly * hx * feat[y_hi * w + x_lo]
                                 + ly * lx * feat[y_hi * w + x_hi];
                        }
                    }
                    out[((mi * c + ci) * oh + ph) * ow + pw] = acc / ((sr_h * sr_w) as f32);
                }
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[m as i64, c as i64, oh as i64, ow as i64], &out)
}

/// 2D Non-Maximum Suppression (NMS): boxes `[N, 4]` (`x1, y1, x2, y2`), scores `[N]` -> kept indices `[K]` (I32).
pub fn nms_2d(
    ctx: &ComputeContext,
    boxes: &DenseTensor,
    scores: &DenseTensor,
    iou_threshold: f32,
) -> ComputeResult<DenseTensor> {
    let n = boxes.dims()[0];
    let b_f = boxes.to_f32_vec(ctx)?;
    let s_f = scores.to_f32_vec(ctx)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| s_f[b].total_cmp(&s_f[a]).then_with(|| a.cmp(&b)));
    let mut suppressed = vec![false; n];
    let mut keep = Vec::new();
    for i_idx in 0..n {
        let i = order[i_idx];
        if suppressed[i] { continue; }
        keep.push(i as i32);
        let (ax1, ay1, ax2, ay2) = (b_f[i * 4], b_f[i * 4 + 1], b_f[i * 4 + 2], b_f[i * 4 + 3]);
        let area_a = (ax2 - ax1).max(0.0) * (ay2 - ay1).max(0.0);
        for j_idx in (i_idx + 1)..n {
            let j = order[j_idx];
            if suppressed[j] { continue; }
            let (bx1, by1, bx2, by2) = (b_f[j * 4], b_f[j * 4 + 1], b_f[j * 4 + 2], b_f[j * 4 + 3]);
            let iw = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
            let ih = (ay2.min(by2) - ay1.max(by1)).max(0.0);
            let inter = iw * ih;
            let area_b = (bx2 - bx1).max(0.0) * (by2 - by1).max(0.0);
            let union = area_a + area_b - inter;
            if union > 0.0 && (inter / union) > iou_threshold {
                suppressed[j] = true;
            }
        }
    }
    DenseTensor::from_slice(ctx, &[keep.len() as i64], &keep)
}

pub fn cpu_dino_koleo_loss(ctx: &ComputeContext, x: &DenseTensor, eps: f32) -> ComputeResult<f32> {
    let xd = x.dims();
    let (n, d) = (xd[0], xd[1]);
    let x_f = x.to_f32_vec(ctx)?;
    let mut xn = vec![0.0f32; n * d];
    for i in 0..n {
        let ns: f32 = x_f[i * d..(i + 1) * d].iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ns + 1e-12).sqrt();
        for j in 0..d { xn[i * d + j] = x_f[i * d + j] * inv; }
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let mut min_d2 = f32::INFINITY;
        for j in 0..n {
            if i == j { continue; }
            let dot: f32 = (0..d).map(|k| xn[i * d + k] * xn[j * d + k]).sum();
            let d2 = (2.0 - 2.0 * dot).max(0.0);
            if d2 < min_d2 { min_d2 = d2; }
        }
        sum += -(min_d2.sqrt() + eps).ln();
    }
    Ok(sum / (n.max(1) as f32))
}

pub fn cpu_dino_sinkhorn_knopp(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    temp: f32,
    iters: usize,
) -> ComputeResult<DenseTensor> {
    let ld = logits.dims();
    let (n, k) = (ld[0], ld[1]);
    let l_f = logits.to_f32_vec(ctx)?;
    let mx = l_f.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let inv_t = 1.0 / temp.max(1e-6);
    let mut q: Vec<f32> = l_f.iter().map(|&v| ((v - mx) * inv_t).exp()).collect();
    for _ in 0..iters {
        for c in 0..k {
            let s: f32 = (0..n).map(|r| q[r * k + c]).sum();
            let sc = if s > 1e-12 { (n as f32) / ((k as f32) * s) } else { 0.0 };
            for r in 0..n { q[r * k + c] *= sc; }
        }
        for r in 0..n {
            let s: f32 = (0..k).map(|c| q[r * k + c]).sum();
            let sc = if s > 1e-12 { 1.0 / s } else { 0.0 };
            for c in 0..k { q[r * k + c] *= sc; }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[n as i64, k as i64], &q)
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_causal_conv3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 3],
    spatial_pad: [usize; 2],
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = weight.dims();
    let (n, c, t, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let pad_t = wd[2].saturating_sub(1);
    let (pad_h, pad_w) = (spatial_pad[0], spatial_pad[1]);
    let (ot, oh, ow) = (t + pad_t, h + 2 * pad_h, w + 2 * pad_w);
    let xf = x.to_f32_vec(ctx)?;
    let mut padded = vec![0.0f32; n * c * ot * oh * ow];
    for nc in 0..(n * c) {
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    padded[((nc * ot + ti + pad_t) * oh + hi + pad_h) * ow + wi + pad_w] =
                        xf[((nc * t + ti) * h + hi) * w + wi];
                }
            }
        }
    }
    let x_pad = DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, ot as i64, oh as i64, ow as i64], &padded)?;
    crate::specialized_ops::conv3d(ctx, &x_pad, weight, bias, stride, [0, 0, 0])
}

pub fn cpu_patchify_3d(ctx: &ComputeContext, x: &DenseTensor, pt: usize, ph: usize, pw: usize) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let (n, c, t, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let (nt, nh, nw) = (t / pt, h / ph, w / pw);
    let p_dim = c * pt * ph * pw;
    let xf = x.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; xf.len()];
    for ni in 0..n {
        for ci in 0..c {
            for ti in 0..t {
                for hi in 0..h {
                    for wi in 0..w {
                        let tok = ((ti / pt) * nh + (hi / ph)) * nw + (wi / pw);
                        let inp = ((ci * pt + ti % pt) * ph + hi % ph) * pw + wi % pw;
                        out[(ni * nt * nh * nw + tok) * p_dim + inp] = xf[(((ni * c + ci) * t + ti) * h + hi) * w + wi];
                    }
                }
            }
        }
    }
    let t_out = DenseTensor::from_f32_slice(ctx, &[n as i64, (nt * nh * nw) as i64, p_dim as i64], &out)?;
    if x.dtype() == ScalarDType::F32 { Ok(t_out) } else { t_out.cast(ctx, x.dtype()) }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_unpatchify_3d(ctx: &ComputeContext, tokens: &DenseTensor, t: usize, h: usize, w: usize, pt: usize, ph: usize, pw: usize) -> ComputeResult<DenseTensor> {
    let td = tokens.dims();
    let n = td[0];
    let c = td[2] / (pt * ph * pw);
    let (nt, nh, nw) = (t / pt, h / ph, w / pw);
    let p_dim = td[2];
    let tf = tokens.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; tf.len()];
    for ni in 0..n {
        for ci in 0..c {
            for ti in 0..t {
                for hi in 0..h {
                    for wi in 0..w {
                        let tok = ((ti / pt) * nh + (hi / ph)) * nw + (wi / pw);
                        let inp = ((ci * pt + ti % pt) * ph + hi % ph) * pw + wi % pw;
                        out[(((ni * c + ci) * t + ti) * h + hi) * w + wi] = tf[(ni * nt * nh * nw + tok) * p_dim + inp];
                    }
                }
            }
        }
    }
    let t_out = DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, t as i64, h as i64, w as i64], &out)?;
    if tokens.dtype() == ScalarDType::F32 { Ok(t_out) } else { t_out.cast(ctx, tokens.dtype()) }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_video_sta_3d(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    wt: usize,
    wh: usize,
    ww: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let (b, hh, t, h, w, d) = (qd[0], qd[1], qd[2], qd[3], qd[4], qd[5]);
    let thw = t * h * w;
    let (rt, rh, rw) = ((wt / 2) as isize, (wh / 2) as isize, (ww / 2) as isize);
    let qf = q.to_f32_vec(ctx)?;
    let kf = k.to_f32_vec(ctx)?;
    let vf = v.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; qf.len()];
    for bh in 0..(b * hh) {
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    let vox = (ti * h + hi) * w + wi;
                    let q_off = (bh * thw + vox) * d;
                    let t0 = (ti as isize - rt).max(0) as usize;
                    let t1 = (ti as isize + rt).min(t as isize - 1) as usize;
                    let h0 = (hi as isize - rh).max(0) as usize;
                    let h1 = (hi as isize + rh).min(h as isize - 1) as usize;
                    let w0 = (wi as isize - rw).max(0) as usize;
                    let w1 = (wi as isize + rw).min(w as isize - 1) as usize;
                    let mut sc = Vec::new();
                    let mut offs = Vec::new();
                    let mut mx = f32::NEG_INFINITY;
                    for nt in t0..=t1 {
                        for nh in h0..=h1 {
                            for nw in w0..=w1 {
                                let k_off = (bh * thw + (nt * h + nh) * w + nw) * d;
                                let dot: f32 = (0..d).map(|di| qf[q_off + di] * kf[k_off + di]).sum();
                                let s = dot * scale;
                                if s > mx { mx = s; }
                                sc.push(s);
                                offs.push(k_off);
                            }
                        }
                    }
                    let mut se = 0.0f32;
                    for s in &mut sc { *s = (*s - mx).exp(); se += *s; }
                    for (m, &k_off) in offs.iter().enumerate() {
                        let wt_v = sc[m] / se;
                        for di in 0..d { out[q_off + di] += wt_v * vf[k_off + di]; }
                    }
                }
            }
        }
    }
    let t_out = DenseTensor::from_f32_slice(ctx, &[b as i64, hh as i64, t as i64, h as i64, w as i64, d as i64], &out)?;
    if q.dtype() == ScalarDType::F32 { Ok(t_out) } else { t_out.cast(ctx, q.dtype()) }
}

pub fn cpu_conformer_conv_module(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pw1_w: &DenseTensor,
    dw_w: &DenseTensor,
    pw2_w: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let (b, t, d) = (xd[0], xd[1], xd[2]);
    let k = dw_w.dims()[1];
    let x_2d = x.reshape(&[(b * t) as i64, d as i64])?;
    let h1 = crate::ops::matmul_ex(ctx, &x_2d, pw1_w, false, true)?;
    let h1_f = h1.to_f32_vec(ctx)?;
    let dw_f = dw_w.to_f32_vec(ctx)?;
    let hk = (k / 2) as isize;
    let mut h_dw = vec![0.0f32; b * t * d];
    for bi in 0..b {
        for ti in 0..t {
            for di in 0..d {
                let mut acc = 0.0f32;
                for ki in 0..k {
                    let ts = ti as isize + ki as isize - hk;
                    if ts >= 0 && ts < t as isize {
                        let base = (bi * t + ts as usize) * (2 * d);
                        let a = h1_f[base + di];
                        let g = h1_f[base + d + di];
                        acc += (a / (1.0 + (-g).exp())) * dw_f[di * k + ki];
                    }
                }
                h_dw[(bi * t + ti) * d + di] = acc / (1.0 + (-acc).exp());
            }
        }
    }
    let h_t = DenseTensor::from_f32_slice(ctx, &[(b * t) as i64, d as i64], &h_dw)?;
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
    let ld = log_probs.dims();
    let td = targets.dims();
    let (_, b, v, l_max) = (ld[0], ld[1], ld[2], td[1]);
    let lp = log_probs.to_f32_vec(ctx)?;
    let tgt = targets.to_vec::<i32>(ctx)?;
    let in_l = input_lengths.to_vec::<i32>(ctx)?;
    let tg_l = target_lengths.to_vec::<i32>(ctx)?;
    let log_add = |x: f32, y: f32| -> f32 {
        if x <= -1e29 { return y; }
        if y <= -1e29 { return x; }
        let m = x.max(y);
        m + ((x - m).exp() + (y - m).exp()).ln()
    };
    let mut losses = vec![0.0f32; b];
    for bi in 0..b {
        let t_len = in_l[bi] as usize;
        let l_len = tg_l[bi] as usize;
        let s_len = 2 * l_len + 1;
        let ext: Vec<usize> = (0..s_len).map(|i| if i % 2 == 0 { blank } else { tgt[bi * l_max + i / 2] as usize }).collect();
        let mut prev = vec![-1e30f32; s_len];
        prev[0] = lp[bi * v + ext[0]];
        if s_len > 1 { prev[1] = lp[bi * v + ext[1]]; }
        for t in 1..t_len {
            let mut curr = vec![-1e30f32; s_len];
            for s in 0..s_len {
                let mut val = prev[s];
                if s >= 1 { val = log_add(val, prev[s - 1]); }
                if s >= 2 && ext[s] != blank && ext[s] != ext[s - 2] { val = log_add(val, prev[s - 2]); }
                curr[s] = val + lp[(t * b + bi) * v + ext[s]];
            }
            prev = curr;
        }
        let tot = if s_len > 1 { log_add(prev[s_len - 1], prev[s_len - 2]) } else { prev[0] };
        losses[bi] = -tot;
    }
    DenseTensor::from_f32_slice(ctx, &[b as i64], &losses)
}

pub fn cpu_fps_3d(ctx: &ComputeContext, points: &DenseTensor, n_samples: usize) -> ComputeResult<DenseTensor> {
    let pd = points.dims();
    let (b, n) = (pd[0], pd[1]);
    let pf = points.to_f32_vec(ctx)?;
    let mut out = vec![0i32; b * n_samples];
    for bi in 0..b {
        let pts = &pf[bi * n * 3..(bi + 1) * n * 3];
        let mut md = vec![f32::INFINITY; n];
        let mut last = 0usize;
        out[bi * n_samples] = 0;
        for step in 1..n_samples {
            let (lx, ly, lz) = (pts[last * 3], pts[last * 3 + 1], pts[last * 3 + 2]);
            let mut best_v = -1.0f32;
            let mut best_i = 0usize;
            for i in 0..n {
                let (dx, dy, dz) = (pts[i * 3] - lx, pts[i * 3 + 1] - ly, pts[i * 3 + 2] - lz);
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < md[i] { md[i] = d2; }
                if md[i] > best_v { best_v = md[i]; best_i = i; }
            }
            last = best_i;
            out[bi * n_samples + step] = best_i as i32;
        }
    }
    DenseTensor::from_slice(ctx, &[b as i64, n_samples as i64], &out)
}

pub fn cpu_ball_query_3d(ctx: &ComputeContext, query: &DenseTensor, support: &DenseTensor, radius: f32, max_k: usize) -> ComputeResult<DenseTensor> {
    let qd = query.dims();
    let sd = support.dims();
    let (b, n, m) = (qd[0], qd[1], sd[1]);
    let qf = query.to_f32_vec(ctx)?;
    let sf = support.to_f32_vec(ctx)?;
    let r2 = radius * radius;
    let mut out = vec![0i32; b * n * max_k];
    for bi in 0..b {
        for ni in 0..n {
            let qo = (bi * n + ni) * 3;
            let mut cnt = 0usize;
            let mut first = 0i32;
            for mi in 0..m {
                if cnt >= max_k { break; }
                let so = (bi * m + mi) * 3;
                let d2 = (qf[qo] - sf[so]).powi(2) + (qf[qo + 1] - sf[so + 1]).powi(2) + (qf[qo + 2] - sf[so + 2]).powi(2);
                if d2 <= r2 {
                    if cnt == 0 { first = mi as i32; }
                    out[(bi * n + ni) * max_k + cnt] = mi as i32;
                    cnt += 1;
                }
            }
            while cnt < max_k {
                out[(bi * n + ni) * max_k + cnt] = first;
                cnt += 1;
            }
        }
    }
    DenseTensor::from_slice(ctx, &[b as i64, n as i64, max_k as i64], &out)
}

pub fn cpu_gnn_segment_softmax(ctx: &ComputeContext, src: &DenseTensor, index: &DenseTensor, num_segments: usize) -> ComputeResult<DenseTensor> {
    let e = src.dims()[0];
    let sf = src.to_f32_vec(ctx)?;
    let idx = index.to_vec::<i32>(ctx)?;
    let mut seg_max = vec![f32::NEG_INFINITY; num_segments];
    for i in 0..e {
        let s = idx[i] as usize;
        if s < num_segments && sf[i] > seg_max[s] { seg_max[s] = sf[i]; }
    }
    let mut exp_v = vec![0.0f32; e];
    let mut seg_sum = vec![0.0f32; num_segments];
    for i in 0..e {
        let s = idx[i] as usize;
        if s < num_segments {
            let ev = (sf[i] - seg_max[s]).exp();
            exp_v[i] = ev;
            seg_sum[s] += ev;
        }
    }
    let mut out = vec![0.0f32; e];
    for i in 0..e {
        let s = idx[i] as usize;
        if s < num_segments && seg_sum[s] > 1e-12 { out[i] = exp_v[i] / seg_sum[s]; }
    }
    DenseTensor::from_f32_slice(ctx, &[e as i64], &out)
}

pub fn cpu_fno2d_spectral_conv(ctx: &ComputeContext, x: &DenseTensor, w_re: &DenseTensor, w_im: &DenseTensor) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = w_re.dims();
    let (b, cin, h, w) = (xd[0], xd[1], xd[2], xd[3]);
    let (cout, m1, m2) = (wd[0], wd[2], wd[3]);
    let xf = x.to_f32_vec(ctx)?;
    let wrf = w_re.to_f32_vec(ctx)?;
    let wif = w_im.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; b * cout * h * w];
    let norm = 1.0 / ((h * w) as f32);
    for bi in 0..b {
        // Compute low-frequency 2D DFT modes [Cin, M1, M2]
        let mut x_re = vec![0.0f32; cin * m1 * m2];
        let mut x_im = vec![0.0f32; cin * m1 * m2];
        for ci in 0..cin {
            for u in 0..m1 {
                for v in 0..m2 {
                    let (mut ar, mut ai) = (0.0f32, 0.0f32);
                    for y in 0..h {
                        for x_i in 0..w {
                            let ang = -2.0 * std::f32::consts::PI * ((u * y) as f32 / h as f32 + (v * x_i) as f32 / w as f32);
                            let (sn, cs) = ang.sin_cos();
                            let val = xf[((bi * cin + ci) * h + y) * w + x_i];
                            ar += val * cs;
                            ai += val * sn;
                        }
                    }
                    x_re[(ci * m1 + u) * m2 + v] = ar;
                    x_im[(ci * m1 + u) * m2 + v] = ai;
                }
            }
        }
        // Spectral multiply -> real inverse DFT (Hermitian symmetry: double non-DC/Nyquist v)
        for co in 0..cout {
            let mut y_re = vec![0.0f32; m1 * m2];
            let mut y_im = vec![0.0f32; m1 * m2];
            for u in 0..m1 {
                for v in 0..m2 {
                    let (mut ar, mut ai) = (0.0f32, 0.0f32);
                    for ci in 0..cin {
                        let xo = (ci * m1 + u) * m2 + v;
                        let wo = ((co * cin + ci) * m1 + u) * m2 + v;
                        ar += x_re[xo] * wrf[wo] - x_im[xo] * wif[wo];
                        ai += x_re[xo] * wif[wo] + x_im[xo] * wrf[wo];
                    }
                    y_re[u * m2 + v] = ar;
                    y_im[u * m2 + v] = ai;
                }
            }
            for y in 0..h {
                for x_i in 0..w {
                    let mut sum = 0.0f32;
                    for u in 0..m1 {
                        for v in 0..m2 {
                            let ang = 2.0 * std::f32::consts::PI * ((u * y) as f32 / h as f32 + (v * x_i) as f32 / w as f32);
                            let (sn, cs) = ang.sin_cos();
                            let term = y_re[u * m2 + v] * cs - y_im[u * m2 + v] * sn;
                            let mult = if v == 0 || (w % 2 == 0 && v == w / 2) { 1.0 } else { 2.0 };
                            sum += mult * term;
                        }
                    }
                    out[((bi * cout + co) * h + y) * w + x_i] = sum * norm;
                }
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[b as i64, cout as i64, h as i64, w as i64], &out)
}
