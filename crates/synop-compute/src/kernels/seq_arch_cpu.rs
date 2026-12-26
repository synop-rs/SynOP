//! Reference CPU implementations for Next-Generation Sequence Architectures:
//! - Unified Gated Delta Family (`GLA`, `GatedDeltaNet`, `KDA`, `ComplexKDA`, `SolarDelta`, `Muir`)
//! - `Mamba-2 SSD` (Structured State-Space Duality)
//! - `MLA` (DeepSeek Multi-Head Latent Attention, dense absorbed prefill/training)

use crate::kernels::seq_arch_cuda::DeltaSeqMode;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

#[allow(clippy::too_many_arguments)]
pub fn cpu_delta_seq_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta_erase: Option<&DenseTensor>,
    beta_write: Option<&DenseTensor>,
    readout: Option<&DenseTensor>,
    init_state: Option<&DenseTensor>,
    mode: DeltaSeqMode,
    group_size: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let qd = q.dims();
    let vd = v.dims();
    if q.rank() != 4 || v.rank() != 4 {
        return Err(ComputeError::InvalidArgument("delta_seq_fwd expects 4D [B, H, T, D] tensors"));
    }
    let (b, h, t, dk) = (qd[0], qd[1], qd[2], qd[3]);
    let dv = vd[3];
    let grp = group_size.max(1);
    let n_grp = dk.div_ceil(grp);

    let q_f = q.to_f32_vec(ctx)?;
    let k_f = k.to_f32_vec(ctx)?;
    let v_f = v.to_f32_vec(ctx)?;
    let a_f = alpha.to_f32_vec(ctx)?;
    let be_f = match beta_erase {
        Some(x) => x.to_f32_vec(ctx)?,
        None => Vec::new(),
    };
    let bw_f = match beta_write {
        Some(x) => x.to_f32_vec(ctx)?,
        None => Vec::new(),
    };
    let r_f = match readout {
        Some(x) => x.to_f32_vec(ctx)?,
        None => Vec::new(),
    };

    let mut state = match init_state {
        Some(s) => s.to_f32_vec(ctx)?,
        None => vec![0.0f32; b * h * dk * dv],
    };
    let mut out = vec![0.0f32; b * h * t * dv];

    let a_stride = match mode {
        DeltaSeqMode::GatedDeltaNet => 1,
        DeltaSeqMode::SolarDelta => n_grp,
        _ => dk,
    };

    let s_stride = dk * dv;
    let o_stride = t * dv;
    let bh_total = b * h;
    let n_threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1).min(bh_total.max(1)).min(16);
    let bh_chunk = bh_total.div_ceil(n_threads).max(1);
    let (q_ref, k_ref, v_ref, a_ref, be_ref, bw_ref, r_ref) = (&q_f, &k_f, &v_f, &a_f, &be_f, &bw_f, &r_f);
    std::thread::scope(|s| {
        for (tid, (st_chunk, out_chunk)) in state
            .chunks_mut(bh_chunk * s_stride)
            .zip(out.chunks_mut(bh_chunk * o_stride))
            .enumerate()
        {
            let bh0 = tid * bh_chunk;
            s.spawn(move || {
                let bh_cnt = st_chunk.len() / s_stride;
                for local in 0..bh_cnt {
                    let bh = bh0 + local;
                    let st_bh = &mut st_chunk[local * s_stride..(local + 1) * s_stride];
                    let out_bh = &mut out_chunk[local * o_stride..(local + 1) * o_stride];
                    for step in 0..t {
                        let qk_off = (bh * t + step) * dk;
                        let vo_off = (bh * t + step) * dv;
                        let out_step = step * dv;
                        let a_off = (bh * t + step) * a_stride;
                        let sc_off = bh * t + step;

                        let a_sc = if mode == DeltaSeqMode::GatedDeltaNet { a_ref[a_off] } else { 1.0 };
                        let beta_e = if mode != DeltaSeqMode::Gla { be_ref[sc_off] } else { 0.0 };
                        let beta_w = if mode == DeltaSeqMode::Muir { bw_ref[sc_off] } else { beta_e };

                        for j in 0..dv {
                            let v_val = v_ref[vo_off + j];
                            let mut ks_dot = 0.0f32;
                            for i in 0..dk {
                                let g = match mode {
                                    DeltaSeqMode::GatedDeltaNet => a_sc,
                                    DeltaSeqMode::SolarDelta => a_ref[a_off + i / grp],
                                    _ => a_ref[a_off + i],
                                };
                                let sv = st_bh[i * dv + j] * g;
                                st_bh[i * dv + j] = sv;
                                if mode != DeltaSeqMode::Gla {
                                    ks_dot += k_ref[qk_off + i] * sv;
                                }
                            }
                            let mut o_acc = 0.0f32;
                            if mode == DeltaSeqMode::Gla {
                                for i in 0..dk {
                                    let sv = st_bh[i * dv + j] + k_ref[qk_off + i] * v_val;
                                    st_bh[i * dv + j] = sv;
                                    o_acc += q_ref[qk_off + i] * sv;
                                }
                            } else {
                                let delta = if mode == DeltaSeqMode::Muir {
                                    beta_w * v_val - beta_e * ks_dot
                                } else {
                                    beta_e * (v_val - ks_dot)
                                };
                                for i in 0..dk {
                                    let sv = st_bh[i * dv + j] + k_ref[qk_off + i] * delta;
                                    st_bh[i * dv + j] = sv;
                                    let qv = if mode == DeltaSeqMode::Muir {
                                        q_ref[qk_off + i] * r_ref[qk_off + i]
                                    } else {
                                        q_ref[qk_off + i]
                                    };
                                    o_acc += qv * sv;
                                }
                            }
                            out_bh[out_step + j] = o_acc;
                        }
                    }
                }
            });
        }
    });

    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, dv as i64], &out)?;
    let out_typed = if q.dtype() == synop_dtype::ScalarDType::F32 {
        out_t
    } else {
        out_t.cast(ctx, q.dtype())?
    };
    let st_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, dk as i64, dv as i64], &state)?;
    Ok((out_typed, st_t))
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_mamba2_ssd_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dt_in: &DenseTensor,
    a_vec: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    d_vec: Option<&DenseTensor>,
    init_state: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let xd = x.dims();
    let bd = b_in.dims();
    let (b, h, t, p) = (xd[0], xd[1], xd[2], xd[3]);
    let (g, n) = (bd[1], bd[3]);

    let x_f = x.to_f32_vec(ctx)?;
    let dt_f = dt_in.to_f32_vec(ctx)?;
    let a_f = a_vec.to_f32_vec(ctx)?;
    let b_f = b_in.to_f32_vec(ctx)?;
    let c_f = c_in.to_f32_vec(ctx)?;
    let d_f = match d_vec {
        Some(d) => Some(d.to_f32_vec(ctx)?),
        None => None,
    };
    let mut state = match init_state {
        Some(s) => s.to_f32_vec(ctx)?,
        None => vec![0.0f32; b * h * n * p],
    };
    let mut out = vec![0.0f32; b * h * t * p];

    for bi in 0..b {
        for hi in 0..h {
            let bh = bi * h + hi;
            let gi = hi / (h / g);
            let a_h = a_f[hi];
            let d_h = d_f.as_ref().map_or(0.0, |v| v[hi]);
            let s_base = bh * n * p;
            for step in 0..t {
                let dt_val = dt_f[bh * t + step];
                let decay = (dt_val * a_h).exp();
                let bc_off = ((bi * g + gi) * t + step) * n;
                let xo_off = (bh * t + step) * p;
                for pj in 0..p {
                    let xv = x_f[xo_off + pj];
                    let dx = dt_val * xv;
                    let mut y = 0.0f32;
                    for ni in 0..n {
                        let sv = state[s_base + ni * p + pj] * decay + b_f[bc_off + ni] * dx;
                        state[s_base + ni * p + pj] = sv;
                        y += c_f[bc_off + ni] * sv;
                    }
                    out[xo_off + pj] = if d_f.is_some() { y + d_h * xv } else { y };
                }
            }
        }
    }

    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, p as i64], &out)?;
    let out_typed = if x.dtype() == synop_dtype::ScalarDType::F32 {
        out_t
    } else {
        out_t.cast(ctx, x.dtype())?
    };
    let st_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, n as i64, p as i64], &state)?;
    Ok((out_typed, st_t))
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_mla_dense_fwd(
    ctx: &ComputeContext,
    q_nope: &DenseTensor,
    q_pe: &DenseTensor,
    c_kv: &DenseTensor,
    k_pe: &DenseTensor,
    is_causal: bool,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qnd = q_nope.dims();
    let qpd = q_pe.dims();
    let ckvd = c_kv.dims();
    let (b, h, s_q, d_c) = (qnd[0], qnd[1], qnd[2], qnd[3]);
    let s_kv = ckvd[1];
    let d_r = qpd[3];

    let qn_f = q_nope.to_f32_vec(ctx)?;
    let qp_f = q_pe.to_f32_vec(ctx)?;
    let ckv_f = c_kv.to_f32_vec(ctx)?;
    let kpe_f = k_pe.to_f32_vec(ctx)?;
    let mut out = vec![0.0f32; b * h * s_q * d_c];

    for bi in 0..b {
        for hi in 0..h {
            let bh = bi * h + hi;
            for qi in 0..s_q {
                let kv_lim = if is_causal { (qi + 1).min(s_kv) } else { s_kv };
                let qn_off = (bh * s_q + qi) * d_c;
                let qp_off = (bh * s_q + qi) * d_r;
                let mut scores = vec![0.0f32; kv_lim];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, score_slot) in scores.iter_mut().enumerate() {
                    let c_off = (bi * s_kv + ki) * d_c;
                    let r_off = (bi * s_kv + ki) * d_r;
                    let mut dot = 0.0f32;
                    for d in 0..d_c {
                        dot += qn_f[qn_off + d] * ckv_f[c_off + d];
                    }
                    for d in 0..d_r {
                        dot += qp_f[qp_off + d] * kpe_f[r_off + d];
                    }
                    let sc = dot * scale;
                    *score_slot = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                let o_off = (bh * s_q + qi) * d_c;
                for (ki, &score_val) in scores.iter().enumerate() {
                    let w = score_val * inv;
                    let c_off = (bi * s_kv + ki) * d_c;
                    for d in 0..d_c {
                        out[o_off + d] += w * ckv_f[c_off + d];
                    }
                }
            }
        }
    }

    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, s_q as i64, d_c as i64], &out)?;
    if q_nope.dtype() == synop_dtype::ScalarDType::F32 {
        Ok(out_t)
    } else {
        out_t.cast(ctx, q_nope.dtype())
    }
}

/// CPU reference for Gated Delta Product (GDP Linear-Attention):
///   S <- alpha_t * S; for j in 0..NH: S <- S + beta_{t,j} * k_{t,j} * (v_{t,j} - k_{t,j}^T S)^T; o_t = q_t^T S
#[allow(clippy::too_many_arguments)]
pub fn cpu_gdp_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
    init_state: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let qd = q.dims();
    let kd = k.dims();
    let vd = v.dims();
    if q.rank() != 4 || k.rank() != 5 || v.rank() != 5 {
        return Err(ComputeError::InvalidArgument("gdp_fwd expects Q [B,H,T,DK] and K/V [B,H,T,NH,D]"));
    }
    let (b, h, t, dk, nh, dv) = (qd[0], qd[1], qd[2], qd[3], kd[3], vd[4]);
    let is_ch_alpha = alpha.rank() == 4;
    let q_f = q.to_f32_vec(ctx)?;
    let k_f = k.to_f32_vec(ctx)?;
    let v_f = v.to_f32_vec(ctx)?;
    let a_f = alpha.to_f32_vec(ctx)?;
    let b_f = beta.to_f32_vec(ctx)?;
    let mut state = match init_state {
        Some(s) => s.to_f32_vec(ctx)?,
        None => vec![0.0f32; b * h * dk * dv],
    };
    let mut out = vec![0.0f32; b * h * t * dv];

    for bh in 0..(b * h) {
        let s_base = bh * dk * dv;
        for step in 0..t {
            if is_ch_alpha {
                let a_off = (bh * t + step) * dk;
                for i in 0..dk {
                    let g = a_f[a_off + i];
                    for d in 0..dv {
                        state[s_base + i * dv + d] *= g;
                    }
                }
            } else {
                let g = a_f[bh * t + step];
                for x in &mut state[s_base..s_base + dk * dv] {
                    *x *= g;
                }
            }
            for j in 0..nh {
                let s_idx = (bh * t + step) * nh + j;
                let k_off = s_idx * dk;
                let v_off = s_idx * dv;
                let b_tj = b_f[s_idx];
                for d in 0..dv {
                    let mut ks = 0.0f32;
                    for i in 0..dk {
                        ks += k_f[k_off + i] * state[s_base + i * dv + d];
                    }
                    let delta = b_tj * (v_f[v_off + d] - ks);
                    for i in 0..dk {
                        state[s_base + i * dv + d] += k_f[k_off + i] * delta;
                    }
                }
            }
            let q_off = (bh * t + step) * dk;
            let o_off = (bh * t + step) * dv;
            for d in 0..dv {
                let mut acc = 0.0f32;
                for i in 0..dk {
                    acc += q_f[q_off + i] * state[s_base + i * dv + d];
                }
                out[o_off + d] = acc;
            }
        }
    }

    let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, dv as i64], &out)?;
    let out_typed = if q.dtype() == synop_dtype::ScalarDType::F32 { out_t } else { out_t.cast(ctx, q.dtype())? };
    let st_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, dk as i64, dv as i64], &state)?;
    Ok((out_typed, st_t))
}

pub fn cpu_gla_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    g: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let (b, h, t, dk) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let dv = v.dims()[3];
    let qf = q.to_f32_vec(ctx)?;
    let kf = k.to_f32_vec(ctx)?;
    let vf = v.to_f32_vec(ctx)?;
    let gf = g.to_f32_vec(ctx)?;
    let dof = grad_out.to_f32_vec(ctx)?;
    let mut dq = vec![0.0f32; qf.len()];
    let mut dk_v = vec![0.0f32; kf.len()];
    let mut dv_v = vec![0.0f32; vf.len()];
    let mut dg = vec![0.0f32; gf.len()];

    for bh in 0..(b * h) {
        let mut s_hist = vec![0.0f32; t * dk * dv];
        for step in 0..t {
            let qk_off = (bh * t + step) * dk;
            let vo_off = (bh * t + step) * dv;
            for i in 0..dk {
                let gv = gf[qk_off + i];
                let kv = kf[qk_off + i];
                for j in 0..dv {
                    let prev = if step > 0 { s_hist[((step - 1) * dk + i) * dv + j] } else { 0.0 };
                    s_hist[(step * dk + i) * dv + j] = prev * gv + kv * vf[vo_off + j];
                }
            }
        }
        let mut ds = vec![0.0f32; dk * dv];
        for step in (0..t).rev() {
            let qk_off = (bh * t + step) * dk;
            let vo_off = (bh * t + step) * dv;
            for i in 0..dk {
                let (qv, kv, gv) = (qf[qk_off + i], kf[qk_off + i], gf[qk_off + i]);
                for j in 0..dv {
                    let dov = dof[vo_off + j];
                    let st = s_hist[(step * dk + i) * dv + j];
                    let sp = if step > 0 { s_hist[((step - 1) * dk + i) * dv + j] } else { 0.0 };
                    let ds_cur = ds[i * dv + j] + qv * dov;
                    dq[qk_off + i] += st * dov;
                    dk_v[qk_off + i] += ds_cur * vf[vo_off + j];
                    dg[qk_off + i] += ds_cur * sp;
                    dv_v[vo_off + j] += ds_cur * kv;
                    ds[i * dv + j] = ds_cur * gv;
                }
            }
        }
    }
    let dt = q.dtype();
    let to_dt = |t_in: DenseTensor| if dt == synop_dtype::ScalarDType::F32 { Ok(t_in) } else { t_in.cast(ctx, dt) };
    Ok((
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, dk as i64], &dq)?)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, dk as i64], &dk_v)?)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, dv as i64], &dv_v)?)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, dk as i64], &dg)?)?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_gated_deltanet_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let (b, h, t, dk) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let dv = v.dims()[3];
    let qf = q.to_f32_vec(ctx)?;
    let kf = k.to_f32_vec(ctx)?;
    let vf = v.to_f32_vec(ctx)?;
    let af = alpha.to_f32_vec(ctx)?;
    let bf = beta.to_f32_vec(ctx)?;
    let dof = grad_out.to_f32_vec(ctx)?;
    let mut dq = vec![0.0f32; qf.len()];
    let mut dk_v = vec![0.0f32; kf.len()];
    let mut dv_v = vec![0.0f32; vf.len()];
    let mut da = vec![0.0f32; af.len()];
    let mut db = vec![0.0f32; bf.len()];

    for bh in 0..(b * h) {
        let mut s_hist = vec![0.0f32; t * dk * dv];
        for step in 0..t {
            let qk_off = (bh * t + step) * dk;
            let vo_off = (bh * t + step) * dv;
            let (av, bv) = (af[bh * t + step], bf[bh * t + step]);
            for j in 0..dv {
                let mut ks = 0.0f32;
                for i in 0..dk {
                    let prev = if step > 0 { s_hist[((step - 1) * dk + i) * dv + j] } else { 0.0 };
                    let st = prev * av;
                    s_hist[(step * dk + i) * dv + j] = st;
                    ks += kf[qk_off + i] * st;
                }
                let delta = bv * (vf[vo_off + j] - ks);
                for i in 0..dk {
                    s_hist[(step * dk + i) * dv + j] += kf[qk_off + i] * delta;
                }
            }
        }
        let mut ds = vec![0.0f32; dk * dv];
        for step in (0..t).rev() {
            let qk_off = (bh * t + step) * dk;
            let vo_off = (bh * t + step) * dv;
            let sc_off = bh * t + step;
            let (av, bv) = (af[sc_off], bf[sc_off]);
            for j in 0..dv {
                let (vv, dov) = (vf[vo_off + j], dof[vo_off + j]);
                let (mut ks, mut c_val) = (0.0f32, 0.0f32);
                let mut ds_cur = vec![0.0f32; dk];
                for i in 0..dk {
                    let sp = if step > 0 { s_hist[((step - 1) * dk + i) * dv + j] } else { 0.0 };
                    let st = s_hist[(step * dk + i) * dv + j];
                    ks += kf[qk_off + i] * (av * sp);
                    ds_cur[i] = ds[i * dv + j] + qf[qk_off + i] * dov;
                    c_val += ds_cur[i] * kf[qk_off + i];
                    dq[qk_off + i] += st * dov;
                }
                let delta = bv * (vv - ks);
                let dp = -bv * c_val;
                dv_v[vo_off + j] = bv * c_val;
                db[sc_off] += c_val * (vv - ks);
                for i in 0..dk {
                    let sp = if step > 0 { s_hist[((step - 1) * dk + i) * dv + j] } else { 0.0 };
                    dk_v[qk_off + i] += ds_cur[i] * delta + dp * (av * sp);
                    let d_stilde = ds_cur[i] + dp * kf[qk_off + i];
                    da[sc_off] += d_stilde * sp;
                    ds[i * dv + j] = av * d_stilde;
                }
            }
        }
    }
    let dt = q.dtype();
    let to_dt = |t_in: DenseTensor| if dt == synop_dtype::ScalarDType::F32 { Ok(t_in) } else { t_in.cast(ctx, dt) };
    Ok((
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, dk as i64], &dq)?)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, dk as i64], &dk_v)?)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, dv as i64], &dv_v)?)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64], &da)?)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64], &db)?)?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_mamba2_ssd_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    dt_in: &DenseTensor,
    a_vec: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    d_vec: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let (b, h, t, p) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let (g, n) = (b_in.dims()[1], b_in.dims()[3]);
    let xf = x.to_f32_vec(ctx)?;
    let dtf = dt_in.to_f32_vec(ctx)?;
    let af = a_vec.to_f32_vec(ctx)?;
    let bf = b_in.to_f32_vec(ctx)?;
    let cf = c_in.to_f32_vec(ctx)?;
    let df = match d_vec { Some(d) => Some(d.to_f32_vec(ctx)?), None => None };
    let dyf = grad_out.to_f32_vec(ctx)?;

    let mut dx = vec![0.0f32; xf.len()];
    let mut ddt = vec![0.0f32; dtf.len()];
    let mut da = vec![0.0f32; h];
    let mut db = vec![0.0f32; bf.len()];
    let mut dc = vec![0.0f32; cf.len()];
    let mut dd = df.as_ref().map(|_| vec![0.0f32; h]);

    for bi in 0..b {
        for hi in 0..h {
            let bh = bi * h + hi;
            let gi = hi / (h / g);
            let a_h = af[hi];
            let d_h = df.as_ref().map_or(0.0, |v| v[hi]);
            let mut s_hist = vec![0.0f32; t * n * p];
            for step in 0..t {
                let dtv = dtf[bh * t + step];
                let decay = (dtv * a_h).exp();
                let bc_off = ((bi * g + gi) * t + step) * n;
                let xo_off = (bh * t + step) * p;
                for ni in 0..n {
                    for pj in 0..p {
                        let prev = if step > 0 { s_hist[((step - 1) * n + ni) * p + pj] } else { 0.0 };
                        s_hist[(step * n + ni) * p + pj] = prev * decay + bf[bc_off + ni] * (dtv * xf[xo_off + pj]);
                    }
                }
            }
            let mut ds = vec![0.0f32; n * p];
            for step in (0..t).rev() {
                let dtv = dtf[bh * t + step];
                let decay = (dtv * a_h).exp();
                let bc_off = ((bi * g + gi) * t + step) * n;
                let xo_off = (bh * t + step) * p;
                for pj in 0..p {
                    let (xv, dyv) = (xf[xo_off + pj], dyf[xo_off + pj]);
                    if let Some(ref mut ddv) = dd { ddv[hi] += xv * dyv; }
                    let (mut u_acc, mut dgam_acc) = (0.0f32, 0.0f32);
                    for ni in 0..n {
                        let st = s_hist[(step * n + ni) * p + pj];
                        let sp = if step > 0 { s_hist[((step - 1) * n + ni) * p + pj] } else { 0.0 };
                        let ds_cur = ds[ni * p + pj] + cf[bc_off + ni] * dyv;
                        dc[bc_off + ni] += st * dyv;
                        db[bc_off + ni] += ds_cur * dtv * xv;
                        u_acc += ds_cur * bf[bc_off + ni];
                        dgam_acc += ds_cur * sp;
                        ds[ni * p + pj] = ds_cur * decay;
                    }
                    dx[xo_off + pj] = dtv * u_acc + if df.is_some() { d_h * dyv } else { 0.0 };
                    ddt[bh * t + step] += xv * u_acc + dgam_acc * decay * a_h;
                    da[hi] += dgam_acc * decay * dtv;
                }
            }
        }
    }
    let dt = x.dtype();
    let to_dt = |t_in: DenseTensor| if dt == synop_dtype::ScalarDType::F32 { Ok(t_in) } else { t_in.cast(ctx, dt) };
    let dd_t = match dd { Some(v) => Some(DenseTensor::from_f32_slice(ctx, &[h as i64], &v)?), None => None };
    Ok((
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64, p as i64], &dx)?)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, h as i64, t as i64], &ddt)?)?,
        DenseTensor::from_f32_slice(ctx, &[h as i64], &da)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, g as i64, t as i64, n as i64], &db)?)?,
        to_dt(DenseTensor::from_f32_slice(ctx, &[b as i64, g as i64, t as i64, n as i64], &dc)?)?,
        dd_t,
    ))
}
