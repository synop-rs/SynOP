//! Reference CPU implementations for Video / World Models:
//! `causal_conv3d`, `patchify_3d`, `unpatchify_3d`, `video_sta_3d`.

use synop_dtype::ScalarDType;

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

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
    let (n, c, t, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let pad_t = weight.dims()[2].saturating_sub(1);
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
    let w32 = if weight.dtype() == ScalarDType::F32 { weight.clone() } else { weight.cast(ctx, ScalarDType::F32)? };
    let b32 = match bias {
        Some(b) => Some(if b.dtype() == ScalarDType::F32 { b.clone() } else { b.cast(ctx, ScalarDType::F32)? }),
        None => None,
    };
    let out = crate::specialized_ops::conv3d(ctx, &x_pad, &w32, b32.as_ref(), stride, [0, 0, 0])?;
    if x.dtype() == ScalarDType::F32 { Ok(out) } else { out.cast(ctx, x.dtype()) }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_causal_conv3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    has_bias: bool,
    stride: [usize; 3],
    spatial_pad: [usize; 2],
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let xd = x.dims();
    let (n, c, t, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let pad_t = weight.dims()[2].saturating_sub(1);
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
    let go32 = if grad_out.dtype() == ScalarDType::F32 { grad_out.clone() } else { grad_out.cast(ctx, ScalarDType::F32)? };
    let w32 = if weight.dtype() == ScalarDType::F32 { weight.clone() } else { weight.cast(ctx, ScalarDType::F32)? };
    let (dx_pad, dw, db) = crate::specialized_ops::conv3d_bwd(ctx, &go32, &x_pad, &w32, has_bias, stride, [0, 0, 0])?;
    let dxpf = dx_pad.to_f32_vec(ctx)?;
    let mut dx = vec![0.0f32; n * c * t * h * w];
    for nc in 0..(n * c) {
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    dx[((nc * t + ti) * h + hi) * w + wi] =
                        dxpf[((nc * ot + ti + pad_t) * oh + hi + pad_h) * ow + wi + pad_w];
                }
            }
        }
    }
    let dt = x.dtype();
    let to_dt = |tens: DenseTensor| if dt == ScalarDType::F32 { Ok(tens) } else { tens.cast(ctx, dt) };
    let dx_t = to_dt(DenseTensor::from_f32_slice(ctx, &[n as i64, c as i64, t as i64, h as i64, w as i64], &dx)?)?;
    let dw_t = to_dt(dw)?;
    let db_t = match db { Some(b) => Some(to_dt(b)?), None => None };
    Ok((dx_t, dw_t, db_t))
}

pub fn cpu_patchify_3d(ctx: &ComputeContext, x: &DenseTensor, pt: usize, ph: usize, pw: usize) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let (n, c, t, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let (nt, nh, nw) = (t / pt, h / ph, w / pw);
    let p_dim = c * pt * ph * pw;
    let dt = x.dtype();
    let elem_b = dt.byte_size();
    let mut out = DenseTensor::allocate(ctx, &[n as i64, (nt * nh * nw) as i64, p_dim as i64], dt)?;
    if elem_b > 0 {
        if let (Ok(src), Ok(dst)) = (x.as_host_bytes(), out.as_host_bytes_mut()) {
            let n_toks = nt * nh * nw;
            let tok_bytes = p_dim * elem_b;
            let row_stride_w = w * elem_b;
            crate::kernels::cpu_pool::cpu_parallel_rows_mut(dst, tok_bytes, 16, |tok_global0, dst_c| {
                let n_here = dst_c.len() / tok_bytes;
                for local in 0..n_here {
                    let gtok = tok_global0 + local;
                    let ni = gtok / n_toks;
                    let tok = gtok - ni * n_toks;
                    let t_blk = tok / (nh * nw);
                    let rem = tok - t_blk * (nh * nw);
                    let h_blk = rem / nw;
                    let w_blk = rem - h_blk * nw;
                    let out_tok = &mut dst_c[local * tok_bytes..(local + 1) * tok_bytes];
                    let mut out_off = 0usize;
                    for ci in 0..c {
                        let nc_base = (ni * c + ci) * t;
                        for dt_i in 0..pt {
                            let ti = t_blk * pt + dt_i;
                            let nct_base = (nc_base + ti) * h;
                            for dh_i in 0..ph {
                                let hi = h_blk * ph + dh_i;
                                let src_off = ((nct_base + hi) * w + w_blk * pw) * elem_b;
                                let copy_len = pw * elem_b;
                                out_tok[out_off..out_off + copy_len].copy_from_slice(&src[src_off..src_off + copy_len]);
                                out_off += copy_len;
                            }
                        }
                    }
                }
            });
            let _ = row_stride_w;
            return Ok(out);
        }
    }
    let xf = x.to_f32_vec(ctx)?;
    let mut out_v = vec![0.0f32; xf.len()];
    for ni in 0..n {
        for ci in 0..c {
            for ti in 0..t {
                for hi in 0..h {
                    for wi in 0..w {
                        let tok = ((ti / pt) * nh + (hi / ph)) * nw + (wi / pw);
                        let inp = ((ci * pt + ti % pt) * ph + hi % ph) * pw + wi % pw;
                        out_v[(ni * nt * nh * nw + tok) * p_dim + inp] = xf[(((ni * c + ci) * t + ti) * h + hi) * w + wi];
                    }
                }
            }
        }
    }
    let t_out = DenseTensor::from_f32_slice(ctx, &[n as i64, (nt * nh * nw) as i64, p_dim as i64], &out_v)?;
    if dt == ScalarDType::F32 { Ok(t_out) } else { t_out.cast(ctx, dt) }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_unpatchify_3d(
    ctx: &ComputeContext,
    tokens: &DenseTensor,
    t: usize,
    h: usize,
    w: usize,
    pt: usize,
    ph: usize,
    pw: usize,
) -> ComputeResult<DenseTensor> {
    let td = tokens.dims();
    let n = td[0];
    let p_dim = td[2];
    let c = p_dim / (pt * ph * pw);
    let (nt, nh, nw) = (t / pt, h / ph, w / pw);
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
                    let q_off = (bh * thw + (ti * h + hi) * w + wi) * d;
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

#[allow(clippy::too_many_arguments)]
pub fn cpu_video_sta_3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    out: &DenseTensor,
    wt: usize,
    wh: usize,
    ww: usize,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let qd = q.dims();
    let (b, hh, t, h, w, d) = (qd[0], qd[1], qd[2], qd[3], qd[4], qd[5]);
    let thw = t * h * w;
    let (rt, rh, rw) = ((wt / 2) as isize, (wh / 2) as isize, (ww / 2) as isize);
    let qf = q.to_f32_vec(ctx)?;
    let kf = k.to_f32_vec(ctx)?;
    let vf = v.to_f32_vec(ctx)?;
    let of = out.to_f32_vec(ctx)?;
    let dof = grad_out.to_f32_vec(ctx)?;
    let mut dq = vec![0.0f32; qf.len()];
    let mut dk = vec![0.0f32; kf.len()];
    let mut dv = vec![0.0f32; vf.len()];

    for bh in 0..(b * hh) {
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    let q_off = (bh * thw + (ti * h + hi) * w + wi) * d;
                    let di_dot: f32 = (0..d).map(|di| of[q_off + di] * dof[q_off + di]).sum();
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
                                let s = (0..d).map(|di| qf[q_off + di] * kf[k_off + di]).sum::<f32>() * scale;
                                if s > mx { mx = s; }
                                sc.push(s);
                                offs.push(k_off);
                            }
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
    }
    let sh = [b as i64, hh as i64, t as i64, h as i64, w as i64, d as i64];
    let to_dt = |v_in: Vec<f32>| -> ComputeResult<DenseTensor> {
        let t_out = DenseTensor::from_f32_slice(ctx, &sh, &v_in)?;
        if q.dtype() == ScalarDType::F32 { Ok(t_out) } else { t_out.cast(ctx, q.dtype()) }
    };
    Ok((to_dt(dq)?, to_dt(dk)?, to_dt(dv)?))
}
