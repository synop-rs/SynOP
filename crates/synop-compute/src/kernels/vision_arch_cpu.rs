//! Reference CPU implementations for Vision / Detection / SAM 2-3 / DINOv2-3:
//! `adaln_zero`, `mrope_3d`, `natten_2d`, `roi_align_2d`, `nms_2d`, `dino_koleo_loss`, `dino_sinkhorn_knopp`.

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
    let (pt, ph) = (half_d / 3, half_d / 3);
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
                let q_off = (bh * hw + y * wt + x) * d;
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
                        let dot: f32 = (0..d).map(|di| q_f[q_off + di] * k_f[k_off + di]).sum();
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
    let (c, h, w, m) = (id[1], id[2], id[3], rois.dims()[0]);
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
                        let (ly, hy) = (y - y_lo as f32, 1.0 - (y - y_lo as f32));
                        for ix in 0..sr_w {
                            let mut x = x1 + pw as f32 * bin_w + (ix as f32 + 0.5) * bin_w / sr_w as f32;
                            if x < -1.0 || x > w as f32 { continue; }
                            if x <= 0.0 { x = 0.0; }
                            let mut x_lo = x as usize;
                            let mut x_hi = x_lo + 1;
                            if x_lo >= w - 1 { x_lo = w - 1; x_hi = w - 1; x = x_lo as f32; }
                            let (lx, hx) = (x - x_lo as f32, 1.0 - (x - x_lo as f32));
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

pub fn nms_2d(ctx: &ComputeContext, boxes: &DenseTensor, scores: &DenseTensor, iou_threshold: f32) -> ComputeResult<DenseTensor> {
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
        for &j in &order[(i_idx + 1)..n] {
            if suppressed[j] { continue; }
            let (bx1, by1, bx2, by2) = (b_f[j * 4], b_f[j * 4 + 1], b_f[j * 4 + 2], b_f[j * 4 + 3]);
            let inter = (ax2.min(bx2) - ax1.max(bx1)).max(0.0) * (ay2.min(by2) - ay1.max(by1)).max(0.0);
            let union = area_a + (bx2 - bx1).max(0.0) * (by2 - by1).max(0.0) - inter;
            if union > 0.0 && (inter / union) > iou_threshold { suppressed[j] = true; }
        }
    }
    DenseTensor::from_slice(ctx, &[keep.len() as i64], &keep)
}

pub fn cpu_dino_koleo_loss(ctx: &ComputeContext, x: &DenseTensor, eps: f32) -> ComputeResult<f32> {
    let (n, d) = (x.dims()[0], x.dims()[1]);
    let x_f = x.to_f32_vec(ctx)?;
    let mut xn = vec![0.0f32; n * d];
    for i in 0..n {
        let ns: f32 = x_f[i * d..(i + 1) * d].iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ns + 1e-12).sqrt();
        for j in 0..d { xn[i * d + j] = x_f[i * d + j] * inv; }
    }
    let mut row_losses = vec![0.0f32; n];
    let n_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1).min(n.max(1));
    let chunk = n.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (tid, out_c) in row_losses.chunks_mut(chunk).enumerate() {
            let i_start = tid * chunk;
            let xn_ref = &xn;
            s.spawn(move || {
                for (off, dst) in out_c.iter_mut().enumerate() {
                    let i = i_start + off;
                    let mut min_d2 = f32::INFINITY;
                    let xi = &xn_ref[i * d..(i + 1) * d];
                    for j in 0..n {
                        if i == j { continue; }
                        let xj = &xn_ref[j * d..(j + 1) * d];
                        let dot: f32 = xi.iter().zip(xj.iter()).map(|(&a, &b)| a * b).sum();
                        let d2 = (2.0 - 2.0 * dot).max(0.0);
                        if d2 < min_d2 { min_d2 = d2; }
                    }
                    *dst = -(min_d2.sqrt() + eps).ln();
                }
            });
        }
    });
    let sum: f32 = row_losses.iter().sum();
    Ok(sum / (n.max(1) as f32))
}

pub fn cpu_dino_sinkhorn_knopp(ctx: &ComputeContext, logits: &DenseTensor, temp: f32, iters: usize) -> ComputeResult<DenseTensor> {
    let (n, k) = (logits.dims()[0], logits.dims()[1]);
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
pub fn cpu_adaln_zero_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    shift: &DenseTensor,
    scale: &DenseTensor,
    gate: Option<&DenseTensor>,
    eps: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let xd = x.dims();
    let d = xd[x.rank() - 1];
    let n = x.numel() / d;
    let go = grad_out.to_f32_vec(ctx)?;
    let xf = x.to_f32_vec(ctx)?;
    let shf = shift.to_f32_vec(ctx)?;
    let scf = scale.to_f32_vec(ctx)?;
    let gf = match gate { Some(g) => Some(g.to_f32_vec(ctx)?), None => None };
    let bcast = shift.numel() == d;
    let c_len = if bcast { d } else { n * d };
    let mut dx = vec![0.0f32; n * d];
    let mut dsh = vec![0.0f32; c_len];
    let mut dsc = vec![0.0f32; c_len];
    let mut dg = if gate.is_some() { Some(vec![0.0f32; c_len]) } else { None };

    for row in 0..n {
        let base = row * d;
        let cbase = if bcast { 0 } else { base };
        let mean = xf[base..base + d].iter().sum::<f32>() / (d as f32);
        let var = xf[base..base + d].iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv = 1.0 / (var + eps).sqrt();
        let (mut m_dxn, mut m_dxn_xn) = (0.0f32, 0.0f32);
        for i in 0..d {
            let xn = (xf[base + i] - mean) * inv;
            let y = xn * (1.0 + scf[cbase + i]) + shf[cbase + i];
            let dy = if let Some(ref gfv) = gf {
                if let Some(ref mut dgv) = dg { dgv[cbase + i] += go[base + i] * y; }
                go[base + i] * gfv[cbase + i]
            } else {
                go[base + i]
            };
            dsh[cbase + i] += dy;
            dsc[cbase + i] += dy * xn;
            let dxn = dy * (1.0 + scf[cbase + i]);
            m_dxn += dxn;
            m_dxn_xn += dxn * xn;
        }
        m_dxn /= d as f32;
        m_dxn_xn /= d as f32;
        for i in 0..d {
            let xn = (xf[base + i] - mean) * inv;
            let dy = if let Some(ref gfv) = gf { go[base + i] * gfv[cbase + i] } else { go[base + i] };
            let dxn = dy * (1.0 + scf[cbase + i]);
            dx[base + i] = (dxn - m_dxn - xn * m_dxn_xn) * inv;
        }
    }
    let out_dims: Vec<i64> = (0..x.rank()).map(|i| xd[i] as i64).collect();
    let cond_dims: Vec<i64> = (0..shift.rank()).map(|i| shift.dims()[i] as i64).collect();
    let to_dt = |t: DenseTensor, dt: ScalarDType| if dt == ScalarDType::F32 { Ok(t) } else { t.cast(ctx, dt) };
    let dx_t = to_dt(DenseTensor::from_f32_slice(ctx, &out_dims, &dx)?, x.dtype())?;
    let dsh_t = to_dt(DenseTensor::from_f32_slice(ctx, &cond_dims, &dsh)?, shift.dtype())?;
    let dsc_t = to_dt(DenseTensor::from_f32_slice(ctx, &cond_dims, &dsc)?, scale.dtype())?;
    let dg_t = match (dg, gate) {
        (Some(v), Some(g)) => Some(to_dt(DenseTensor::from_f32_slice(ctx, &cond_dims, &v)?, g.dtype())?),
        _ => None,
    };
    Ok((dx_t, dsh_t, dsc_t, dg_t))
}

pub fn cpu_mrope_3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    pos_t: &DenseTensor,
    pos_h: &DenseTensor,
    pos_w: &DenseTensor,
    theta_base: f32,
) -> ComputeResult<DenseTensor> {
    let xd = grad_out.dims();
    let (b, h, s, d) = (xd[0], xd[1], xd[2], xd[3]);
    let half_d = d / 2;
    let (pt, ph) = (half_d / 3, half_d / 3);
    let gf = grad_out.to_f32_vec(ctx)?;
    let t_f = pos_t.to_f32_vec(ctx)?;
    let h_f = pos_h.to_f32_vec(ctx)?;
    let w_f = pos_w.to_f32_vec(ctx)?;
    let mut dx = vec![0.0f32; gf.len()];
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
                    let (g0, g1) = (gf[off], gf[off + 1]);
                    dx[off] = g0 * ca + g1 * sa;
                    dx[off + 1] = -g0 * sa + g1 * ca;
                }
            }
        }
    }
    let t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, s as i64, d as i64], &dx)?;
    if grad_out.dtype() == ScalarDType::F32 { Ok(t) } else { t.cast(ctx, grad_out.dtype()) }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_roi_align_2d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    rois: &DenseTensor,
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    spatial_scale: f32,
    sampling_ratio: usize,
) -> ComputeResult<DenseTensor> {
    let gd = grad_out.dims();
    let (m, oh, ow) = (gd[0], gd[2], gd[3]);
    let gf = grad_out.to_f32_vec(ctx)?;
    let rf = rois.to_f32_vec(ctx)?;
    let mut dx = vec![0.0f32; n * c * h * w];
    for mi in 0..m {
        let bi = rf[mi * 5] as usize;
        let x1 = rf[mi * 5 + 1] * spatial_scale - 0.5;
        let y1 = rf[mi * 5 + 2] * spatial_scale - 0.5;
        let x2 = rf[mi * 5 + 3] * spatial_scale - 0.5;
        let y2 = rf[mi * 5 + 4] * spatial_scale - 0.5;
        let bin_w = (x2 - x1).max(0.0) / (ow as f32);
        let bin_h = (y2 - y1).max(0.0) / (oh as f32);
        let sr_h = if sampling_ratio > 0 { sampling_ratio } else { (bin_h.ceil() as usize).max(1) };
        let sr_w = if sampling_ratio > 0 { sampling_ratio } else { (bin_w.ceil() as usize).max(1) };
        let inv_sr = 1.0 / ((sr_h * sr_w) as f32);
        for ci in 0..c {
            let feat_off = (bi * c + ci) * h * w;
            for ph in 0..oh {
                for pw in 0..ow {
                    let gv = gf[((mi * c + ci) * oh + ph) * ow + pw] * inv_sr;
                    for iy in 0..sr_h {
                        let mut y = y1 + ph as f32 * bin_h + (iy as f32 + 0.5) * bin_h / sr_h as f32;
                        if y < -1.0 || y > h as f32 { continue; }
                        if y <= 0.0 { y = 0.0; }
                        let (mut y_lo, mut y_hi) = (y as usize, y as usize + 1);
                        if y_lo >= h - 1 { y_lo = h - 1; y_hi = h - 1; y = y_lo as f32; }
                        let (ly, hy) = (y - y_lo as f32, 1.0 - (y - y_lo as f32));
                        for ix in 0..sr_w {
                            let mut x = x1 + pw as f32 * bin_w + (ix as f32 + 0.5) * bin_w / sr_w as f32;
                            if x < -1.0 || x > w as f32 { continue; }
                            if x <= 0.0 { x = 0.0; }
                            let (mut x_lo, mut x_hi) = (x as usize, x as usize + 1);
                            if x_lo >= w - 1 { x_lo = w - 1; x_hi = w - 1; x = x_lo as f32; }
                            let (lx, hx) = (x - x_lo as f32, 1.0 - (x - x_lo as f32));
                            dx[feat_off + y_lo * w + x_lo] += gv * hy * hx;
                            dx[feat_off + y_lo * w + x_hi] += gv * hy * lx;
                            dx[feat_off + y_hi * w + x_lo] += gv * ly * hx;
                            dx[feat_off + y_hi * w + x_hi] += gv * ly * lx;
                        }
                    }
                }
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, h as i64, w as i64], &dx)
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_natten_2d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    out: &DenseTensor,
    kernel_size: usize,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let qd = q.dims();
    let (b, h, ht, wt, d) = (qd[0], qd[1], qd[2], qd[3], qd[4]);
    let hw = ht * wt;
    let rad = (kernel_size / 2) as isize;
    let qf = q.to_f32_vec(ctx)?;
    let kf = k.to_f32_vec(ctx)?;
    let vf = v.to_f32_vec(ctx)?;
    let of = out.to_f32_vec(ctx)?;
    let dof = grad_out.to_f32_vec(ctx)?;
    let mut dq = vec![0.0f32; qf.len()];
    let mut dk = vec![0.0f32; kf.len()];
    let mut dv = vec![0.0f32; vf.len()];

    for bh in 0..(b * h) {
        for y in 0..ht {
            for x in 0..wt {
                let q_off = (bh * hw + y * wt + x) * d;
                let di_dot: f32 = (0..d).map(|di| of[q_off + di] * dof[q_off + di]).sum();
                let y0 = (y as isize - rad).max(0) as usize;
                let y1 = (y as isize + rad).min(ht as isize - 1) as usize;
                let x0 = (x as isize - rad).max(0) as usize;
                let x1 = (x as isize + rad).min(wt as isize - 1) as usize;
                let mut sc = Vec::new();
                let mut offs = Vec::new();
                let mut mx = f32::NEG_INFINITY;
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let k_off = (bh * hw + ny * wt + nx) * d;
                        let s = (0..d).map(|di| qf[q_off + di] * kf[k_off + di]).sum::<f32>() * scale;
                        if s > mx { mx = s; }
                        sc.push(s);
                        offs.push(k_off);
                    }
                }
                let mut se = 0.0f32;
                for s in &mut sc { *s = (*s - mx).exp(); se += *s; }
                for (m, &k_off) in offs.iter().enumerate() {
                    let p = sc[m] / se;
                    let dp: f32 = (0..d).map(|di| dof[q_off + di] * vf[k_off + di]).sum();
                    let ds = p * (dp - di_dot) * scale;
                    for di in 0..d {
                        dq[q_off + di] += ds * kf[k_off + di];
                        dk[k_off + di] += ds * qf[q_off + di];
                        dv[k_off + di] += p * dof[q_off + di];
                    }
                }
            }
        }
    }
    let sh = [b as i64, h as i64, ht as i64, wt as i64, d as i64];
    let to_dt = |v_in: Vec<f32>| -> ComputeResult<DenseTensor> {
        let t = DenseTensor::from_f32_slice(ctx, &sh, &v_in)?;
        if q.dtype() == ScalarDType::F32 { Ok(t) } else { t.cast(ctx, q.dtype()) }
    };
    Ok((to_dt(dq)?, to_dt(dk)?, to_dt(dv)?))
}
