//! Temporal parallel associative scan, log-semiring DP scan, and TTT-Linear inner step.

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use super::cuda_src::SPECIAL_DOMAIN_CUDA_SRC;
use super::{is_cuda_ctx, tensor_dims, to_i64_dims};

// ============================================================================
// 3. Temporal Scan, Log-Semiring DP & Test-Time Training (TTT-Linear) Kernels
// ============================================================================

/// Blelloch work-efficient tree-parallel associative scan for linear recurrences:
/// `h[t] = a[t] * h[t-1] + b[t]` over shape `[B, T, D]` with associative composition
/// `(a2, b2) ∘ (a1, b1) = (a2 * a1, a2 * b1 + b2)`.
pub fn parallel_associative_scan(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, a, b);
    let ad = tensor_dims(a);
    if ad != tensor_dims(b) || ad.len() != 3 {
        return Err(ComputeError::InvalidArgument(
            "parallel_associative_scan: expected matching 3D [B, T, D] tensors",
        ));
    }
    let (bsz, t_len, d) = (ad[0], ad[1], ad[2]);
    if t_len == 0 {
        return DenseTensor::zeros_f32(ctx, &to_i64_dims(&ad));
    }
    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &to_i64_dims(&ad), ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_parallel_assoc_scan_f32",
            "synop_parallel_assoc_scan_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            SPECIAL_DOMAIN_CUDA_SRC.as_bytes(),
        )?;
        let lanes = bsz * d;
        let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(lanes.div_ceil(128) as u32, 128),
                &bufs,
                &[bsz as u64, t_len as u64, d as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }
    let a_h = a.to_vec::<f32>(ctx)?;
    let b_h = b.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; bsz * t_len * d];

    let p2 = t_len.next_power_of_two();
    let mut pa = vec![1.0f64; p2];
    let mut pb = vec![0.0f64; p2];

    for bi in 0..bsz {
        for di in 0..d {
            for t in 0..t_len {
                let idx = (bi * t_len + t) * d + di;
                pa[t] = a_h[idx] as f64;
                pb[t] = b_h[idx] as f64;
            }
            for t in t_len..p2 {
                pa[t] = 1.0;
                pb[t] = 0.0;
            }
            let mut offset = 1usize;
            while offset < p2 {
                let step = offset << 1;
                let mut i = step - 1;
                while i < p2 {
                    let left = i - offset;
                    let a_l = pa[left];
                    let b_l = pb[left];
                    let a_r = pa[i];
                    let b_r = pb[i];
                    pa[i] = a_r * a_l;
                    pb[i] = a_r * b_l + b_r;
                    i += step;
                }
                offset = step;
            }
            let mut ea = pa.clone();
            let mut eb = pb.clone();
            ea[p2 - 1] = 1.0;
            eb[p2 - 1] = 0.0;
            let mut step = p2;
            while step > 1 {
                let half = step >> 1;
                let mut i = step - 1;
                while i < p2 {
                    let left = i - half;
                    let old_l_a = ea[left];
                    let old_l_b = eb[left];
                    let cur_a = ea[i];
                    let cur_b = eb[i];
                    ea[left] = cur_a;
                    eb[left] = cur_b;
                    ea[i] = old_l_a * cur_a;
                    eb[i] = old_l_a * cur_b + old_l_b;
                    i += step;
                }
                step = half;
            }
            for t in 0..t_len {
                let idx = (bi * t_len + t) * d + di;
                let h_prev = eb[t];
                let h_t = (a_h[idx] as f64) * h_prev + (b_h[idx] as f64);
                out[idx] = h_t as f32;
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &to_i64_dims(&ad), &out)
}

/// Exact reverse-mode associative scan backward for [`parallel_associative_scan`].
/// Returns `(da, db)`.
pub fn parallel_associative_scan_bwd(
    ctx: &ComputeContext,
    a: &DenseTensor,
    h: &DenseTensor,
    dh: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, a, h, dh);
    let ad = tensor_dims(a);
    let (bsz, t_len, d) = (ad[0], ad[1], ad[2]);
    let a_h = a.to_vec::<f32>(ctx)?;
    let h_h = h.to_vec::<f32>(ctx)?;
    let dh_h = dh.to_vec::<f32>(ctx)?;
    let mut da = vec![0.0f32; a_h.len()];
    let mut db = vec![0.0f32; a_h.len()];

    for bi in 0..bsz {
        for di in 0..d {
            let mut g_next = 0.0f64;
            for t in (0..t_len).rev() {
                let idx = (bi * t_len + t) * d + di;
                let g = (dh_h[idx] as f64) + g_next;
                db[idx] = g as f32;
                let h_prev = if t > 0 {
                    h_h[(bi * t_len + (t - 1)) * d + di] as f64
                } else {
                    0.0
                };
                da[idx] = (g * h_prev) as f32;
                g_next = g * (a_h[idx] as f64);
            }
        }
    }
    let i64_d = to_i64_dims(&ad);
    Ok((
        DenseTensor::from_f32_slice(ctx, &i64_d, &da)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &db)?,
    ))
}

/// Semiring reduction mode for dynamic programming sequence alignment (`log_semiring_dp_scan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogSemiringMode {
    /// Forward algorithm (CTC / HMM / CRF log-partition): `logsumexp(prev + trans) + emit`.
    LogSumExp,
    /// Viterbi decoding (MAP path): `max(prev + trans) + emit`.
    MaxPlus,
}

/// Log-semiring dynamic programming scan over emissions `[T, S]` and transition matrix `[S, S]`.
///
/// Returns `(dp_table [T, S], backpointers [T, S])` (backpointers hold argmax parent state for Viterbi).
pub fn log_semiring_dp_scan(
    emissions: &[f32],
    transitions: &[f32],
    init_scores: &[f32],
    t_len: usize,
    num_states: usize,
    mode: LogSemiringMode,
) -> ComputeResult<(Vec<f32>, Vec<usize>)> {
    if t_len == 0
        || num_states == 0
        || emissions.len() != t_len * num_states
        || transitions.len() != num_states * num_states
        || init_scores.len() != num_states
    {
        return Err(ComputeError::InvalidArgument(
            "log_semiring_dp_scan: invalid dimensions",
        ));
    }
    let mut dp = vec![f32::NEG_INFINITY; t_len * num_states];
    let mut bp = vec![0usize; t_len * num_states];
    for s in 0..num_states {
        dp[s] = init_scores[s] + emissions[s];
    }
    for t in 1..t_len {
        let prev = (t - 1) * num_states;
        let cur = t * num_states;
        for s_to in 0..num_states {
            let mut max_val = f64::NEG_INFINITY;
            let mut best_from = 0usize;
            for s_from in 0..num_states {
                let cand =
                    (dp[prev + s_from] as f64) + (transitions[s_from * num_states + s_to] as f64);
                if cand > max_val {
                    max_val = cand;
                    best_from = s_from;
                }
            }
            bp[cur + s_to] = best_from;
            let agg = match mode {
                LogSemiringMode::MaxPlus => max_val,
                LogSemiringMode::LogSumExp => {
                    if !max_val.is_finite() {
                        f64::NEG_INFINITY
                    } else {
                        let mut sum_exp = 0.0f64;
                        for s_from in 0..num_states {
                            let cand = (dp[prev + s_from] as f64)
                                + (transitions[s_from * num_states + s_to] as f64);
                            sum_exp += (cand - max_val).exp();
                        }
                        max_val + sum_exp.ln()
                    }
                }
            };
            dp[cur + s_to] = (agg + emissions[cur + s_to] as f64) as f32;
        }
    }
    Ok((dp, bp))
}

/// Test-Time Training (`TTT-Linear` / Titans fast-weight) inner-loop gradient step.
///
/// Returns `(output [M, D], w_fast_next [D, D], b_fast_next [D])`.
#[allow(clippy::too_many_arguments)]
pub fn ttt_linear_inner_step(
    ctx: &ComputeContext,
    xk: &DenseTensor,
    xv: &DenseTensor,
    xq: &DenseTensor,
    w_fast: &DenseTensor,
    b_fast: &DenseTensor,
    eta: &[f32],
    eps: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, xk, xv, xq, w_fast, b_fast);
    let xs = tensor_dims(xk);
    if xs.len() != 2 || tensor_dims(xv) != xs || tensor_dims(xq) != xs {
        return Err(ComputeError::InvalidArgument(
            "ttt_linear_inner_step: xk, xv, xq must all have shape [M, D]",
        ));
    }
    let (m, d) = (xs[0], xs[1]);
    if tensor_dims(w_fast) != [d, d] || tensor_dims(b_fast) != [d] || eta.len() != m {
        return Err(ComputeError::InvalidArgument(
            "ttt_linear_inner_step: w_fast [D,D], b_fast [D], eta [M] mismatch",
        ));
    }
    if is_cuda_ctx(ctx) {
        let eta_t = DenseTensor::from_f32_slice(ctx, &[m as i64], eta)?;
        let w_next = DenseTensor::allocate(ctx, &[d as i64, d as i64], ScalarDType::F32)?;
        let b_next = DenseTensor::allocate(ctx, &[d as i64], ScalarDType::F32)?;
        let out = DenseTensor::allocate(ctx, &[m as i64, d as i64], ScalarDType::F32)?;
        let k_upd = ctx.get_or_compile_source(
            "synop_ttt_fast_weight_update_f32",
            "synop_ttt_fast_weight_update_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            SPECIAL_DOMAIN_CUDA_SRC.as_bytes(),
        )?;
        let bufs1: [&dyn DeviceBuffer; 7] = [
            xk.buffer(),
            xv.buffer(),
            w_fast.buffer(),
            b_fast.buffer(),
            eta_t.buffer(),
            w_next.buffer(),
            b_next.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_upd.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d((d * d + d).div_ceil(128) as u32, 128),
                &bufs1,
                &[m as u64, d as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        let k_q = ctx.get_or_compile_source(
            "synop_ttt_query_ln_residual_f32",
            "synop_ttt_query_ln_residual_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            SPECIAL_DOMAIN_CUDA_SRC.as_bytes(),
        )?;
        let bufs2: [&dyn DeviceBuffer; 4] = [xq.buffer(), w_next.buffer(), b_next.buffer(), out.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_q.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(m.div_ceil(64) as u32, 64),
                &bufs2,
                &[m as u64, d as u64, eps.to_bits() as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((out, w_next, b_next));
    }
    let xk_h = xk.to_vec::<f32>(ctx)?;
    let xv_h = xv.to_vec::<f32>(ctx)?;
    let xq_h = xq.to_vec::<f32>(ctx)?;
    let mut w_next = w_fast.to_vec::<f32>(ctx)?;
    let mut b_next = b_fast.to_vec::<f32>(ctx)?;

    let mut err = vec![0.0f64; m * d];
    for r in 0..m {
        for c in 0..d {
            let mut acc = b_next[c] as f64;
            for k in 0..d {
                acc += (xk_h[r * d + k] as f64) * (w_next[k * d + c] as f64);
            }
            err[r * d + c] = acc - (xv_h[r * d + c] as f64);
        }
    }

    let inv_m = 1.0 / (m.max(1) as f64);
    for c in 0..d {
        let mut db = 0.0f64;
        for r in 0..m {
            db += (eta[r] as f64) * err[r * d + c];
        }
        b_next[c] -= (db * inv_m) as f32;
    }
    for k in 0..d {
        for c in 0..d {
            let mut dw = 0.0f64;
            for r in 0..m {
                dw += (xk_h[r * d + k] as f64) * (eta[r] as f64) * err[r * d + c];
            }
            w_next[k * d + c] -= (dw * inv_m) as f32;
        }
    }

    let mut out = vec![0.0f32; m * d];
    let mut row_tmp = vec![0.0f64; d];
    for r in 0..m {
        let mut mean = 0.0f64;
        for c in 0..d {
            let mut acc = b_next[c] as f64;
            for k in 0..d {
                acc += (xq_h[r * d + k] as f64) * (w_next[k * d + c] as f64);
            }
            row_tmp[c] = acc;
            mean += acc;
        }
        mean /= d as f64;
        let mut var = 0.0f64;
        for &v in &row_tmp {
            let diff = v - mean;
            var += diff * diff;
        }
        let inv_std = 1.0 / (var / (d as f64) + eps as f64).sqrt();
        for c in 0..d {
            let normed = (row_tmp[c] - mean) * inv_std;
            out[r * d + c] = xq_h[r * d + c] + normed as f32;
        }
    }

    Ok((
        DenseTensor::from_f32_slice(ctx, &[m as i64, d as i64], &out)?,
        DenseTensor::from_f32_slice(ctx, &[d as i64, d as i64], &w_next)?,
        DenseTensor::from_f32_slice(ctx, &[d as i64], &b_next)?,
    ))
}
