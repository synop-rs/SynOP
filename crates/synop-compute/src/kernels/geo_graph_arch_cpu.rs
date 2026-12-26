//! Reference CPU implementations for 3D PointCloud / GNN / SciML architectures:
//! `knn_3d`, `fps_3d`, `ball_query_3d`, `scatter_add`, `gnn_segment_softmax`, `fno2d_spectral_conv`.

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

pub fn cpu_knn_3d(ctx: &ComputeContext, query: &DenseTensor, support: &DenseTensor, k: usize) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let (b, n, d, m) = (query.dims()[0], query.dims()[1], query.dims()[2], support.dims()[1]);
    let q_owned: Vec<f32>;
    let q_f: &[f32] = if let Ok(s) = query.as_host_f32() { s } else { q_owned = query.to_f32_vec(ctx)?; &q_owned };
    let s_owned: Vec<f32>;
    let s_f: &[f32] = if let Ok(s) = support.as_host_f32() { s } else { s_owned = support.to_f32_vec(ctx)?; &s_owned };
    let mut out_pairs = vec![(0.0f32, 0i32); b * n * k];
    crate::kernels::cpu_pool::cpu_parallel_rows_mut(&mut out_pairs, k, 16, |q_global0, chunk| {
        let mut dists = vec![(0.0f32, 0usize); m];
        let n_here = chunk.len() / k;
        for local in 0..n_here {
            let qg = q_global0 + local;
            let bi = qg / n;
            let qo = qg * d;
            if d == 3 {
                let (qx, qy, qz) = (q_f[qo], q_f[qo + 1], q_f[qo + 2]);
                let sb = bi * m * 3;
                for mi in 0..m {
                    let dx = qx - s_f[sb + mi * 3];
                    let dy = qy - s_f[sb + mi * 3 + 1];
                    let dz = qz - s_f[sb + mi * 3 + 2];
                    dists[mi] = (dx * dx + dy * dy + dz * dz, mi);
                }
            } else {
                for (mi, dist_slot) in dists[..m].iter_mut().enumerate() {
                    let so = (bi * m + mi) * d;
                    let mut d2 = 0.0f32;
                    for di in 0..d {
                        let df = q_f[qo + di] - s_f[so + di];
                        d2 += df * df;
                    }
                    *dist_slot = (d2, mi);
                }
            }
            if k < m {
                dists.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            }
            dists[..k].sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let dst = &mut chunk[local * k..(local + 1) * k];
            for ki in 0..k {
                dst[ki] = (dists[ki].0, dists[ki].1 as i32);
            }
        }
    });
    let mut out_i = vec![0i32; b * n * k];
    let mut out_d = vec![0.0f32; b * n * k];
    for (idx, &(dist, id)) in out_pairs.iter().enumerate() {
        out_d[idx] = dist;
        out_i[idx] = id;
    }
    Ok((
        DenseTensor::from_slice(ctx, &[b as i64, n as i64, k as i64], &out_i)?,
        DenseTensor::from_f32_slice(ctx, &[b as i64, n as i64, k as i64], &out_d)?,
    ))
}

pub fn cpu_fps_3d(ctx: &ComputeContext, points: &DenseTensor, n_samples: usize) -> ComputeResult<DenseTensor> {
    let (b, n) = (points.dims()[0], points.dims()[1]);
    let pf = points.to_f32_vec(ctx)?;
    let mut out = vec![0i32; b * n_samples];
    for bi in 0..b {
        let pts = &pf[bi * n * 3..(bi + 1) * n * 3];
        let mut md = vec![f32::INFINITY; n];
        let mut last = 0usize;
        out[bi * n_samples] = 0;
        for step in 1..n_samples {
            let (lx, ly, lz) = (pts[last * 3], pts[last * 3 + 1], pts[last * 3 + 2]);
            let (mut best_v, mut best_i) = (-1.0f32, 0usize);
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
    let (b, n, m) = (query.dims()[0], query.dims()[1], support.dims()[1]);
    let qf = query.to_f32_vec(ctx)?;
    let sf = support.to_f32_vec(ctx)?;
    let r2 = radius * radius;
    let mut out = vec![0i32; b * n * max_k];
    for bi in 0..b {
        for ni in 0..n {
            let qo = (bi * n + ni) * 3;
            let (mut cnt, mut first) = (0usize, 0i32);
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
            while cnt < max_k { out[(bi * n + ni) * max_k + cnt] = first; cnt += 1; }
        }
    }
    DenseTensor::from_slice(ctx, &[b as i64, n as i64, max_k as i64], &out)
}

pub fn cpu_scatter_add(ctx: &ComputeContext, src: &DenseTensor, index: &DenseTensor, dim_size: usize) -> ComputeResult<DenseTensor> {
    let (e, d) = (src.dims()[0], src.dims()[1]);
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
    let (b, cin, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let (cout, m1, m2) = (w_re.dims()[0], w_re.dims()[2], w_re.dims()[3]);
    let xf = x.to_f32_vec(ctx)?;
    let wrf = w_re.to_f32_vec(ctx)?;
    let wif = w_im.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; b * cout * h * w];
    let norm = 1.0 / ((h * w) as f32);
    for bi in 0..b {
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

pub fn cpu_gnn_segment_softmax_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    softmax_out: &DenseTensor,
    index: &DenseTensor,
    num_segments: usize,
) -> ComputeResult<DenseTensor> {
    let e = grad_out.dims()[0];
    let gf = grad_out.to_f32_vec(ctx)?;
    let yf = softmax_out.to_f32_vec(ctx)?;
    let idx = index.to_vec::<i32>(ctx)?;
    let mut seg_dot = vec![0.0f32; num_segments];
    for i in 0..e {
        let s = idx[i] as usize;
        if s < num_segments { seg_dot[s] += gf[i] * yf[i]; }
    }
    let mut out = vec![0.0f32; e];
    for i in 0..e {
        let s = idx[i] as usize;
        if s < num_segments { out[i] = yf[i] * (gf[i] - seg_dot[s]); }
    }
    DenseTensor::from_f32_slice(ctx, &[e as i64], &out)
}

pub fn cpu_fno2d_spectral_conv_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    w_re: &DenseTensor,
    w_im: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let (b, cin, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let (cout, m1, m2) = (w_re.dims()[0], w_re.dims()[2], w_re.dims()[3]);
    let xf = x.to_f32_vec(ctx)?;
    let gf = grad_out.to_f32_vec(ctx)?;
    let wrf = w_re.to_f32_vec(ctx)?;
    let wif = w_im.to_f32_vec(ctx)?;
    let mut dx = vec![0.0f32; b * cin * h * w];
    let mut dwr = vec![0.0f32; cout * cin * m1 * m2];
    let mut dwi = vec![0.0f32; cout * cin * m1 * m2];
    let norm = 1.0 / ((h * w) as f32);

    for bi in 0..b {
        let mut x_re = vec![0.0f32; cin * m1 * m2];
        let mut x_im = vec![0.0f32; cin * m1 * m2];
        for ci in 0..cin {
            for u in 0..m1 {
                for v in 0..m2 {
                    let (mut ar, mut ai) = (0.0f32, 0.0f32);
                    for y in 0..h {
                        for xi in 0..w {
                            let (sn, cs) = (-2.0 * std::f32::consts::PI * ((u * y) as f32 / h as f32 + (v * xi) as f32 / w as f32)).sin_cos();
                            let val = xf[((bi * cin + ci) * h + y) * w + xi];
                            ar += val * cs; ai += val * sn;
                        }
                    }
                    x_re[(ci * m1 + u) * m2 + v] = ar;
                    x_im[(ci * m1 + u) * m2 + v] = ai;
                }
            }
        }
        let mut g_re = vec![0.0f32; cout * m1 * m2];
        let mut g_im = vec![0.0f32; cout * m1 * m2];
        for co in 0..cout {
            for u in 0..m1 {
                for v in 0..m2 {
                    let (mut ar, mut ai) = (0.0f32, 0.0f32);
                    for y in 0..h {
                        for xi in 0..w {
                            let (sn, cs) = (-2.0 * std::f32::consts::PI * ((u * y) as f32 / h as f32 + (v * xi) as f32 / w as f32)).sin_cos();
                            let val = gf[((bi * cout + co) * h + y) * w + xi];
                            ar += val * cs; ai += val * sn;
                        }
                    }
                    g_re[(co * m1 + u) * m2 + v] = ar;
                    g_im[(co * m1 + u) * m2 + v] = ai;
                }
            }
        }
        for co in 0..cout {
            for ci in 0..cin {
                for u in 0..m1 {
                    for v in 0..m2 {
                        let mult = if v == 0 || (w % 2 == 0 && v == w / 2) { 1.0 } else { 2.0 };
                        let sc = mult * norm;
                        let xo = (ci * m1 + u) * m2 + v;
                        let go = (co * m1 + u) * m2 + v;
                        let wo = ((co * cin + ci) * m1 + u) * m2 + v;
                        dwr[wo] += sc * (g_re[go] * x_re[xo] + g_im[go] * x_im[xo]);
                        dwi[wo] += sc * (g_im[go] * x_re[xo] - g_re[go] * x_im[xo]);
                    }
                }
            }
        }
        for ci in 0..cin {
            let mut dx_re = vec![0.0f32; m1 * m2];
            let mut dx_im = vec![0.0f32; m1 * m2];
            for u in 0..m1 {
                for v in 0..m2 {
                    let (mut ar, mut ai) = (0.0f32, 0.0f32);
                    for co in 0..cout {
                        let go = (co * m1 + u) * m2 + v;
                        let wo = ((co * cin + ci) * m1 + u) * m2 + v;
                        ar += g_re[go] * wrf[wo] + g_im[go] * wif[wo];
                        ai += g_im[go] * wrf[wo] - g_re[go] * wif[wo];
                    }
                    dx_re[u * m2 + v] = ar;
                    dx_im[u * m2 + v] = ai;
                }
            }
            for y in 0..h {
                for xi in 0..w {
                    let mut sum = 0.0f32;
                    for u in 0..m1 {
                        for v in 0..m2 {
                            let (sn, cs) = (2.0 * std::f32::consts::PI * ((u * y) as f32 / h as f32 + (v * xi) as f32 / w as f32)).sin_cos();
                            let mult = if v == 0 || (w % 2 == 0 && v == w / 2) { 1.0 } else { 2.0 };
                            sum += mult * (dx_re[u * m2 + v] * cs - dx_im[u * m2 + v] * sn);
                        }
                    }
                    dx[((bi * cin + ci) * h + y) * w + xi] = sum * norm;
                }
            }
        }
    }
    Ok((
        DenseTensor::from_f32_slice(ctx, &[b as i64, cin as i64, h as i64, w as i64], &dx)?,
        DenseTensor::from_f32_slice(ctx, &[cout as i64, cin as i64, m1 as i64, m2 as i64], &dwr)?,
        DenseTensor::from_f32_slice(ctx, &[cout as i64, cin as i64, m1 as i64, m2 as i64], &dwi)?,
    ))
}
