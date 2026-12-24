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

    for bh in 0..(b * h) {
        let s_base = bh * dk * dv;
        for step in 0..t {
            let qk_off = (bh * t + step) * dk;
            let vo_off = (bh * t + step) * dv;
            let a_off = (bh * t + step) * a_stride;
            let sc_off = bh * t + step;

            let a_sc = if mode == DeltaSeqMode::GatedDeltaNet { a_f[a_off] } else { 1.0 };
            let beta_e = if mode != DeltaSeqMode::Gla { be_f[sc_off] } else { 0.0 };
            let beta_w = if mode == DeltaSeqMode::Muir { bw_f[sc_off] } else { beta_e };

            for j in 0..dv {
                let v_val = v_f[vo_off + j];
                let mut ks_dot = 0.0f32;
                for i in 0..dk {
                    let g = match mode {
                        DeltaSeqMode::GatedDeltaNet => a_sc,
                        DeltaSeqMode::SolarDelta => a_f[a_off + i / grp],
                        _ => a_f[a_off + i],
                    };
                    let sv = state[s_base + i * dv + j] * g;
                    state[s_base + i * dv + j] = sv;
                    if mode != DeltaSeqMode::Gla {
                        ks_dot += k_f[qk_off + i] * sv;
                    }
                }
                let mut o_acc = 0.0f32;
                if mode == DeltaSeqMode::Gla {
                    for i in 0..dk {
                        let sv = state[s_base + i * dv + j] + k_f[qk_off + i] * v_val;
                        state[s_base + i * dv + j] = sv;
                        o_acc += q_f[qk_off + i] * sv;
                    }
                } else {
                    let delta = if mode == DeltaSeqMode::Muir {
                        beta_w * v_val - beta_e * ks_dot
                    } else {
                        beta_e * (v_val - ks_dot)
                    };
                    for i in 0..dk {
                        let sv = state[s_base + i * dv + j] + k_f[qk_off + i] * delta;
                        state[s_base + i * dv + j] = sv;
                        let qv = if mode == DeltaSeqMode::Muir {
                            q_f[qk_off + i] * r_f[qk_off + i]
                        } else {
                            q_f[qk_off + i]
                        };
                        o_acc += qv * sv;
                    }
                }
                out[vo_off + j] = o_acc;
            }
        }
    }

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
                for ki in 0..kv_lim {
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
                    scores[ki] = sc;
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
                for ki in 0..kv_lim {
                    let w = scores[ki] * inv;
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
