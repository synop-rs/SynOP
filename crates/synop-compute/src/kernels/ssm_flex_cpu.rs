//! Reference CPU implementations for Classical & Next-Gen SSMs (`HiPPO`, `LMU`, `S4`, `Mamba-1 S6`, `Mamba-3`)
//! and `FlexAttention`.

use synop_dtype::ScalarDType;

use crate::kernels::ssm_flex_cuda::FlexScoreMod;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Generates canonical HiPPO / LMU continuous-time state-space matrices `(A [N, N], B [N])`.
/// - `"legs"`: HiPPO-LegS (Scaled Legendre, Gu et al. 2020 — S4 foundation)
/// - `"legt"` / `"lmu"`: HiPPO-LegT / Legendre Memory Unit (Voelker & Eliasmith 2019)
pub fn hippo_matrix(ctx: &ComputeContext, n: usize, mode: &str, theta: f32) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let mut a = vec![0.0f32; n * n];
    let mut b = vec![0.0f32; n];
    let inv_theta = if theta > 0.0 { 1.0 / theta } else { 1.0 };
    match mode.trim().to_ascii_lowercase().as_str() {
        "legs" | "hippo_legs" | "s4" => {
            for row in 0..n {
                b[row] = (2 * row + 1) as f32;
                b[row] = b[row].sqrt();
                for col in 0..n {
                    if row > col {
                        a[row * n + col] = -(((2 * row + 1) * (2 * col + 1)) as f32).sqrt();
                    } else if row == col {
                        a[row * n + col] = -((row + 1) as f32);
                    }
                }
            }
        }
        "legt" | "lmu" | "hippo_legt" => {
            for row in 0..n {
                b[row] = ((2 * row + 1) as f32).sqrt() * inv_theta;
                for col in 0..n {
                    let s = (((2 * row + 1) * (2 * col + 1)) as f32).sqrt();
                    a[row * n + col] = if row >= col {
                        -s * inv_theta
                    } else {
                        -s * if (row + col) % 2 == 0 { 1.0 } else { -1.0 } * inv_theta
                    };
                }
            }
        }
        _ => return Err(ComputeError::InvalidArgument("hippo_matrix mode must be 'legs' or 'legt'/'lmu'")),
    }
    let a_t = DenseTensor::from_f32_slice(ctx, &[n as i64, n as i64], &a)?;
    let b_t = DenseTensor::from_f32_slice(ctx, &[n as i64], &b)?;
    Ok((a_t, b_t))
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_mamba1_s6_fwd(
    ctx: &ComputeContext,
    u: &DenseTensor,
    dt_in: &DenseTensor,
    a_mat: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    d_skip: Option<&DenseTensor>,
    z_gate: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    let ud = u.dims();
    let ad = a_mat.dims();
    let (b, t, d, n) = (ud[0], ud[1], ud[2], ad[1]);
    let u_f = u.to_f32_vec(ctx)?;
    let dt_f = dt_in.to_f32_vec(ctx)?;
    let a_f = a_mat.to_f32_vec(ctx)?;
    let b_f = b_in.to_f32_vec(ctx)?;
    let c_f = c_in.to_f32_vec(ctx)?;
    let d_f = match d_skip { Some(x) => Some(x.to_f32_vec(ctx)?), None => None };
    let z_f = match z_gate { Some(x) => Some(x.to_f32_vec(ctx)?), None => None };

    let mut out = vec![0.0f32; b * t * d];
    for bi in 0..b {
        let mut h = vec![0.0f32; d * n];
        for step in 0..t {
            let bc_off = (bi * t + step) * n;
            for di in 0..d {
                let u_off = (bi * t + step) * d + di;
                let uv = u_f[u_off];
                let dtv = dt_f[u_off];
                let dtu = dtv * uv;
                let mut y = d_f.as_ref().map_or(0.0, |v| v[di] * uv);
                for ni in 0..n {
                    let decay = (dtv * a_f[di * n + ni]).exp();
                    let hv = h[di * n + ni] * decay + b_f[bc_off + ni] * dtu;
                    h[di * n + ni] = hv;
                    y += c_f[bc_off + ni] * hv;
                }
                if let Some(zf) = &z_f {
                    let zv = zf[u_off];
                    y *= zv / (1.0 + (-zv).exp());
                }
                out[u_off] = y;
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, t as i64, d as i64], &out)?;
    if u.dtype() == ScalarDType::F32 { Ok(out_t) } else { out_t.cast(ctx, u.dtype()) }
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_mamba3_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dt_in: &DenseTensor,
    a_vec: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    theta: &DenseTensor,
    beta_trap: &DenseTensor,
    gamma_trap: &DenseTensor,
    d_vec: Option<&DenseTensor>,
    init_state: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let xd = x.dims();
    let bd = b_in.dims();
    let (b, h, t, p, r) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let (g, n) = (bd[1], bd[3]);
    let half_n = n / 2;

    let x_f = x.to_f32_vec(ctx)?;
    let dt_f = dt_in.to_f32_vec(ctx)?;
    let a_f = a_vec.to_f32_vec(ctx)?;
    let b_f = b_in.to_f32_vec(ctx)?;
    let c_f = c_in.to_f32_vec(ctx)?;
    let th_f = theta.to_f32_vec(ctx)?;
    let bt_f = beta_trap.to_f32_vec(ctx)?;
    let gt_f = gamma_trap.to_f32_vec(ctx)?;
    let d_f = match d_vec { Some(v) => Some(v.to_f32_vec(ctx)?), None => None };
    let mut state = match init_state { Some(s) => s.to_f32_vec(ctx)?, None => vec![0.0f32; b * h * n * p] };
    let mut out = vec![0.0f32; b * h * t * p * r];

    for bi in 0..b {
        for hi in 0..h {
            let bh = bi * h + hi;
            let gi = hi / (h / g);
            let a_h = a_f[hi];
            let d_h = d_f.as_ref().map_or(0.0, |v| v[hi]);
            let s_base = bh * n * p;
            let mut prev_bx = vec![0.0f32; n * p];
            for step in 0..t {
                let alpha = (dt_f[bh * t + step] * a_h).exp();
                let bt = bt_f[bh * t + step];
                let gt = gt_f[bh * t + step];
                let bc_base = ((bi * g + gi) * t + step) * n * r;
                let th_base = (bh * t + step) * half_n;
                for pi in 0..p {
                    let x_base = ((bh * t + step) * p + pi) * r;
                    let mut cur_bx = vec![0.0f32; n];
                    for ri in 0..r {
                        let xr = x_f[x_base + ri];
                        for ni in 0..n {
                            cur_bx[ni] += b_f[bc_base + ni * r + ri] * xr;
                        }
                    }
                    for pair in 0..half_n {
                        let ang = th_f[th_base + pair];
                        let (s_ang, c_ang) = ang.sin_cos();
                        let sr = state[s_base + (2 * pair) * p + pi];
                        let si = state[s_base + (2 * pair + 1) * p + pi];
                        let rr = alpha * (c_ang * sr - s_ang * si);
                        let ri_v = alpha * (s_ang * sr + c_ang * si);
                        state[s_base + (2 * pair) * p + pi] = rr + bt * prev_bx[(2 * pair) * p + pi] + gt * cur_bx[2 * pair];
                        state[s_base + (2 * pair + 1) * p + pi] = ri_v + bt * prev_bx[(2 * pair + 1) * p + pi] + gt * cur_bx[2 * pair + 1];
                        prev_bx[(2 * pair) * p + pi] = cur_bx[2 * pair];
                        prev_bx[(2 * pair + 1) * p + pi] = cur_bx[2 * pair + 1];
                    }
                    for ri in 0..r {
                        let mut y = d_f.as_ref().map_or(0.0, |_| d_h * x_f[x_base + ri]);
                        for ni in 0..n {
                            y += c_f[bc_base + ni * r + ri] * state[s_base + ni * p + pi];
                        }
                        out[x_base + ri] = y;
                    }
                }
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, p as i64, r as i64], &out)?;
    let out_typed = if x.dtype() == ScalarDType::F32 { out_t } else { out_t.cast(ctx, x.dtype())? };
    let st_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, n as i64, p as i64], &state)?;
    Ok((out_typed, st_t))
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_s4_fwd(
    ctx: &ComputeContext,
    u: &DenseTensor,
    a_re: &DenseTensor,
    a_im: &DenseTensor,
    c_re: &DenseTensor,
    c_im: &DenseTensor,
    dt_vec: &DenseTensor,
    d_skip: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    let ud = u.dims();
    let ad = a_re.dims();
    let (b, h, t, n) = (ud[0], ud[1], ud[2], ad[1]);
    let u_f = u.to_f32_vec(ctx)?;
    let ar_f = a_re.to_f32_vec(ctx)?;
    let ai_f = a_im.to_f32_vec(ctx)?;
    let cr_f = c_re.to_f32_vec(ctx)?;
    let ci_f = c_im.to_f32_vec(ctx)?;
    let dt_f = dt_vec.to_f32_vec(ctx)?;
    let d_f = match d_skip { Some(x) => Some(x.to_f32_vec(ctx)?), None => None };

    let mut k_mat = vec![0.0f32; h * t];
    for hi in 0..h {
        for ti in 0..t {
            let tf = (ti as f32) * dt_f[hi];
            let mut sum = 0.0f32;
            for ni in 0..n {
                let mag = (tf * ar_f[hi * n + ni]).exp();
                let (s_th, c_th) = (tf * ai_f[hi * n + ni]).sin_cos();
                sum += mag * (cr_f[hi * n + ni] * c_th - ci_f[hi * n + ni] * s_th);
            }
            k_mat[hi * t + ti] = sum;
        }
    }

    let mut out = vec![0.0f32; b * h * t];
    for bi in 0..b {
        for hi in 0..h {
            let u_off = (bi * h + hi) * t;
            let k_off = hi * t;
            let dh = d_f.as_ref().map_or(0.0, |v| v[hi]);
            for ti in 0..t {
                let mut acc = if d_f.is_some() { dh * u_f[u_off + ti] } else { 0.0 };
                for tau in 0..=ti {
                    acc += u_f[u_off + tau] * k_mat[k_off + (ti - tau)];
                }
                out[u_off + ti] = acc;
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64], &out)?;
    if u.dtype() == ScalarDType::F32 { Ok(out_t) } else { out_t.cast(ctx, u.dtype()) }
}

pub fn cpu_lmu_fwd(
    ctx: &ComputeContext,
    u: &DenseTensor,
    a_bar: &DenseTensor,
    b_bar: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let ud = u.dims();
    let ad = a_bar.dims();
    let (b, t, d, n) = (ud[0], ud[1], ud[2], ad[0]);
    let u_f = u.to_f32_vec(ctx)?;
    let a_f = a_bar.to_f32_vec(ctx)?;
    let b_f = b_bar.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; b * t * d * n];
    for bi in 0..b {
        for di in 0..d {
            let mut m = vec![0.0f32; n];
            let mut nxt = vec![0.0f32; n];
            for ti in 0..t {
                let ut = u_f[(bi * t + ti) * d + di];
                for r in 0..n {
                    let mut acc = b_f[r] * ut;
                    for c in 0..n {
                        acc += a_f[r * n + c] * m[c];
                    }
                    nxt[r] = acc;
                }
                m.copy_from_slice(&nxt);
                let base = ((bi * t + ti) * d + di) * n;
                out[base..base + n].copy_from_slice(&m);
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[b as i64, t as i64, d as i64, n as i64], &out)
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_flex_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    score_mod: FlexScoreMod,
    window_size: usize,
    scale: f32,
    softcap: f32,
    alibi_slopes: Option<&DenseTensor>,
    doc_ids: Option<&DenseTensor>,
    block_mask: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let kd = k.dims();
    let vd = v.dims();
    let (b, h, s_q, d, s_kv, dv) = (qd[0], qd[1], qd[2], qd[3], kd[2], vd[3]);
    let q_f = q.to_f32_vec(ctx)?;
    let k_f = k.to_f32_vec(ctx)?;
    let v_f = v.to_f32_vec(ctx)?;
    let slopes = match alibi_slopes { Some(x) => Some(x.to_f32_vec(ctx)?), None => None };
    let docs = match doc_ids { Some(x) => Some(x.to_vec::<i32>(ctx)?), None => None };
    let bmask = match block_mask { Some(x) => Some(x.to_vec::<u8>(ctx)?), None => None };
    let n_kb = s_kv.div_ceil(32);

    let is_causal = !matches!(score_mod, FlexScoreMod::None | FlexScoreMod::Softcap);
    let is_win = matches!(score_mod, FlexScoreMod::SlidingWindow | FlexScoreMod::SlidingWindowSoftcap);
    let is_cap = matches!(score_mod, FlexScoreMod::Softcap | FlexScoreMod::CausalSoftcap | FlexScoreMod::SlidingWindowSoftcap);

    let mut out = vec![0.0f32; b * h * s_q * dv];
    let total_bh = b * h;
    let bh_stride = s_q * dv;
    let n_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1).min(total_bh.max(1));
    let chunk_bh = total_bh.div_ceil(n_threads);
    std::thread::scope(|scope| {
        for (tid, out_chunk) in out.chunks_mut(chunk_bh * bh_stride).enumerate() {
            let bh_start = tid * chunk_bh;
            let q_ref = &q_f;
            let k_ref = &k_f;
            let v_ref = &v_f;
            let slopes_ref = &slopes;
            let docs_ref = &docs;
            let bmask_ref = &bmask;
            scope.spawn(move || {
                let mut scores = vec![f32::NEG_INFINITY; s_kv];
                let count = out_chunk.len() / bh_stride;
                for local_bh in 0..count {
                    let bh = bh_start + local_bh;
                    let bi = bh / h;
                    let hi = bh % h;
                    let slope = slopes_ref.as_ref().map_or(0.0, |s| s[hi]);
                    for qi in 0..s_q {
                        let valid_end = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
                        let valid_beg = if is_win && qi >= window_size { qi - window_size + 1 } else { 0 };
                        let q_doc = docs_ref.as_ref().map_or(0, |dd| dd[bi * s_kv + qi]);
                        scores.fill(f32::NEG_INFINITY);
                        let mut max_s = f32::NEG_INFINITY;
                        let q_slice = &q_ref[(bh * s_q + qi) * d..(bh * s_q + qi + 1) * d];
                        for ki in valid_beg..valid_end {
                            if let Some(bm) = bmask_ref {
                                if bm[(qi / 64) * n_kb + (ki / 32)] == 0 { continue; }
                            }
                            if score_mod == FlexScoreMod::DocumentMask {
                                if let Some(dd) = docs_ref {
                                    if dd[bi * s_kv + ki] != q_doc { continue; }
                                }
                            }
                            let k_slice = &k_ref[(bh * s_kv + ki) * d..(bh * s_kv + ki + 1) * d];
                            let dot: f32 = q_slice.iter().zip(k_slice.iter()).map(|(&a, &b)| a * b).sum();
                            let mut sc = dot * scale;
                            if score_mod == FlexScoreMod::Alibi {
                                sc += slope * ((ki as isize - qi as isize) as f32);
                            }
                            if is_cap {
                                sc = softcap * (sc / softcap).tanh();
                            }
                            scores[ki] = sc;
                            if sc > max_s { max_s = sc; }
                        }
                        let mut sum_e = 0.0f32;
                        for s in &mut scores[valid_beg..valid_end] {
                            if s.is_finite() {
                                *s = (*s - max_s).exp();
                                sum_e += *s;
                            } else {
                                *s = 0.0;
                            }
                        }
                        let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                        let out_row = &mut out_chunk[(local_bh * s_q + qi) * dv..(local_bh * s_q + qi + 1) * dv];
                        for ki in valid_beg..valid_end {
                            let w = scores[ki] * inv;
                            if w != 0.0 {
                                let v_slice = &v_ref[(bh * s_kv + ki) * dv..(bh * s_kv + ki + 1) * dv];
                                for (dst, &vv) in out_row.iter_mut().zip(v_slice.iter()) {
                                    *dst += w * vv;
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, s_q as i64, dv as i64], &out)?;
    if q.dtype() == ScalarDType::F32 { Ok(out_t) } else { out_t.cast(ctx, q.dtype()) }
}
