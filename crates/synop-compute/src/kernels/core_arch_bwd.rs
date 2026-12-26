//! Backward kernels for Core LLM/MoE/Vision architectures:
//! 1. `flex_attention_bwd` (delegates causal/none to fused FA2 `sdpa_bwd` on GPU; exact VJP for sliding_window/softcap/alibi)
//! 2. `moe_swiglu_ffn_bwd` (exact SwiGLU + Top-K weighted routing VJP)
//! 3. `mhc_sinkhorn_residual_bwd` (exact unrolled Sinkhorn-Knopp doubly-stochastic VJP)
//! 4. `dino_koleo_loss_bwd` (exact nearest-neighbor L2-normalized KoLeo regularizer VJP)

use std::sync::OnceLock;

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, LaunchGrid};

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::kernels::cuda_common::{compile_cuda_with_common, launch_1d, launch_grid};
use crate::kernels::ssm_flex_cuda::FlexScoreMod;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const CORE_ARCH_BWD_CU: &str = include_str!("shaders/core_arch_bwd.cu");
static CORE_ARCH_BWD_SRC: OnceLock<String> = OnceLock::new();

fn compile_bwd(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    compile_cuda_with_common(ctx, &CORE_ARCH_BWD_SRC, CORE_ARCH_BWD_CU, entry)
}

/// 1. FlexAttention Backward (`dQ, dK, dV`).
#[allow(clippy::too_many_arguments)]
pub fn flex_attention_bwd(
    ctx: &ComputeContext,
    go: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    score_mod: FlexScoreMod,
    window_size: usize,
    scale: f32,
    softcap: f32,
    alibi_slopes: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_kv) = (kd[1], kd[2]);
    let io_dt = q.dtype();

    // Fast path: standard causal or full (none) attention on CUDA delegates to fused FA2 `sdpa_bwd`!
    let default_scale = 1.0f32 / (d as f32).sqrt();
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(score_mod, FlexScoreMod::Causal | FlexScoreMod::None)
        && (scale - default_scale).abs() < 1e-5
    {
        let is_causal = score_mod == FlexScoreMod::Causal;
        let mut o_tmp = DenseTensor::allocate(ctx, &[b as i64, h_q as i64, s_q as i64, d as i64], io_dt)?;
        let mut lse = DenseTensor::allocate(ctx, &[b as i64, h_q as i64, s_q as i64], ScalarDType::F32)?;
        crate::kernels::cuda::cuda_flash_sdpa_f32_strided(
            ctx,
            q,
            k,
            v,
            s_kv,
            is_causal,
            scale,
            &mut o_tmp,
            Some(&mut lse),
        )?;
        return crate::ops::sdpa_bwd(ctx, go, q, k, v, &o_tmp, &lse, is_causal);
    }

    // General exact VJP for all score_mods (Causal, None, SlidingWindow, Softcap, Alibi, CPU)
    let q_f = q.to_f32_vec(ctx)?;
    let k_f = k.to_f32_vec(ctx)?;
    let v_f = v.to_f32_vec(ctx)?;
    let go_f = go.to_f32_vec(ctx)?;
    let slopes_f = match alibi_slopes {
        Some(s) => Some(s.to_f32_vec(ctx)?),
        None => None,
    };

    let mut dq = vec![0.0f32; b * h_q * s_q * d];
    let mut dk = vec![0.0f32; b * h_kv * s_kv * d];
    let mut dv = vec![0.0f32; b * h_kv * s_kv * d];
    let gqa = h_q / h_kv;
    let causal_off = s_kv.saturating_sub(s_q);

    for bi in 0..b {
        for hq in 0..h_q {
            let hkv = hq / gqa;
            let slope = slopes_f.as_ref().map(|s| s[hq % s.len()]).unwrap_or(0.0);
            for qi in 0..s_q {
                let q_off = ((bi * h_q + hq) * s_q + qi) * d;
                let mut scores = vec![f32::NEG_INFINITY; s_kv];
                let mut raw_pre_cap = vec![0.0f32; s_kv];
                let mut mx = f32::NEG_INFINITY;
                for kj in 0..s_kv {
                    let allowed = match score_mod {
                        FlexScoreMod::None | FlexScoreMod::Softcap | FlexScoreMod::Alibi => true,
                        FlexScoreMod::Causal | FlexScoreMod::CausalSoftcap | FlexScoreMod::DocumentMask => {
                            kj <= qi + causal_off
                        }
                        FlexScoreMod::SlidingWindow | FlexScoreMod::SlidingWindowSoftcap => {
                            kj <= qi + causal_off && (qi + causal_off - kj) < window_size
                        }
                    };
                    if !allowed {
                        continue;
                    }
                    let k_off = ((bi * h_kv + hkv) * s_kv + kj) * d;
                    let mut dot = 0.0f32;
                    for di in 0..d {
                        dot += q_f[q_off + di] * k_f[k_off + di];
                    }
                    let mut s = dot * scale;
                    if score_mod == FlexScoreMod::Alibi {
                        s += slope * (kj as f32 - (qi + causal_off) as f32);
                    }
                    if matches!(
                        score_mod,
                        FlexScoreMod::Softcap
                            | FlexScoreMod::CausalSoftcap
                            | FlexScoreMod::SlidingWindowSoftcap
                    ) && softcap > 0.0
                    {
                        raw_pre_cap[kj] = s / softcap;
                        s = softcap * raw_pre_cap[kj].tanh();
                    }
                    scores[kj] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                if !mx.is_finite() {
                    continue;
                }
                let mut probs = vec![0.0f32; s_kv];
                let mut denom = 0.0f32;
                for kj in 0..s_kv {
                    if scores[kj].is_finite() {
                        let e = (scores[kj] - mx).exp();
                        probs[kj] = e;
                        denom += e;
                    }
                }
                let inv_d = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for p in &mut probs {
                    *p *= inv_d;
                }

                // dP[kj] = <go[qi], v[kj]>, dV[kj] += P[kj] * go[qi]
                let mut dp = vec![0.0f32; s_kv];
                let mut dot_p_dp = 0.0f32;
                for kj in 0..s_kv {
                    let p = probs[kj];
                    if p == 0.0 {
                        continue;
                    }
                    let v_off = ((bi * h_kv + hkv) * s_kv + kj) * d;
                    let mut g = 0.0f32;
                    for di in 0..d {
                        g += go_f[q_off + di] * v_f[v_off + di];
                        dv[v_off + di] += p * go_f[q_off + di];
                    }
                    dp[kj] = g;
                    dot_p_dp += p * g;
                }

                // dS[kj] = P[kj] * (dP[kj] - sum(P * dP))
                for kj in 0..s_kv {
                    let p = probs[kj];
                    if p == 0.0 {
                        continue;
                    }
                    let mut ds = p * (dp[kj] - dot_p_dp);
                    if matches!(
                        score_mod,
                        FlexScoreMod::Softcap
                            | FlexScoreMod::CausalSoftcap
                            | FlexScoreMod::SlidingWindowSoftcap
                    ) && softcap > 0.0
                    {
                        let th = raw_pre_cap[kj].tanh();
                        ds *= 1.0 - th * th;
                    }
                    let ds_sc = ds * scale;
                    let k_off = ((bi * h_kv + hkv) * s_kv + kj) * d;
                    for di in 0..d {
                        dq[q_off + di] += ds_sc * k_f[k_off + di];
                        dk[k_off + di] += ds_sc * q_f[q_off + di];
                    }
                }
            }
        }
    }

    let dq_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h_q as i64, s_q as i64, d as i64], &dq)?;
    let dk_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h_kv as i64, s_kv as i64, d as i64], &dk)?;
    let dv_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h_kv as i64, s_kv as i64, d as i64], &dv)?;
    if io_dt == ScalarDType::F32 {
        Ok((dq_t, dk_t, dv_t))
    } else {
        Ok((dq_t.cast(ctx, io_dt)?, dk_t.cast(ctx, io_dt)?, dv_t.cast(ctx, io_dt)?))
    }
}

/// 2. MoE SwiGLU FFN Backward (`dx, dw_gate, dw_up, dw_down, dtopk_weights`).
#[allow(clippy::too_many_arguments)]
pub fn moe_swiglu_ffn_bwd(
    ctx: &ComputeContext,
    go: &DenseTensor,
    x: &DenseTensor,
    w_gate: &DenseTensor,
    w_up: &DenseTensor,
    w_down: &DenseTensor,
    topk_weights: &DenseTensor,
    topk_ids: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let xd = x.dims();
    let wgd = w_gate.dims();
    let (n, d, num_experts, inter, k) = (xd[0], xd[1], wgd[0], wgd[1], topk_ids.dims()[1]);
    let io_dt = x.dtype();

    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda && (inter * 4 * 4) <= 49_152 {
        let go32 = if go.dtype() == ScalarDType::F32 { go.clone() } else { go.cast(ctx, ScalarDType::F32)? };
        let x32 = if io_dt == ScalarDType::F32 { x.clone() } else { x.cast(ctx, ScalarDType::F32)? };
        let wg32 = if w_gate.dtype() == ScalarDType::F32 { w_gate.clone() } else { w_gate.cast(ctx, ScalarDType::F32)? };
        let wu32 = if w_up.dtype() == ScalarDType::F32 { w_up.clone() } else { w_up.cast(ctx, ScalarDType::F32)? };
        let wd32 = if w_down.dtype() == ScalarDType::F32 { w_down.clone() } else { w_down.cast(ctx, ScalarDType::F32)? };
        let tw32 = if topk_weights.dtype() == ScalarDType::F32 { topk_weights.clone() } else { topk_weights.cast(ctx, ScalarDType::F32)? };

        let dx_t = DenseTensor::zeros(ctx, &[n as i64, d as i64], ScalarDType::F32)?;
        let dwg_t = DenseTensor::zeros(ctx, &[num_experts as i64, inter as i64, d as i64], ScalarDType::F32)?;
        let dwu_t = DenseTensor::zeros(ctx, &[num_experts as i64, inter as i64, d as i64], ScalarDType::F32)?;
        let dwd_t = DenseTensor::zeros(ctx, &[num_experts as i64, d as i64, inter as i64], ScalarDType::F32)?;
        let dtw_t = DenseTensor::zeros(ctx, &[n as i64, k as i64], ScalarDType::F32)?;

        let kern = compile_bwd(ctx, "synop_moe_swiglu_bwd_f32")?;
        let bufs: [&dyn DeviceBuffer; 12] = [
            go32.buffer(),
            x32.buffer(),
            wg32.buffer(),
            wu32.buffer(),
            wd32.buffer(),
            tw32.buffer(),
            topk_ids.buffer(),
            dx_t.buffer(),
            dwg_t.buffer(),
            dwu_t.buffer(),
            dwd_t.buffer(),
            dtw_t.buffer(),
        ];
        let scalars = [n as u64, d as u64, inter as u64, k as u64];
        let smem = (inter * 4 * 4) as u32;
        let grid = LaunchGrid::new_3d([(n * k) as u32, 1, 1], [128, 1, 1], smem);
        launch_grid(ctx, &kern, grid, &bufs, &scalars)?;
        return if io_dt == ScalarDType::F32 {
            Ok((dx_t, dwg_t, dwu_t, dwd_t, dtw_t))
        } else {
            Ok((
                dx_t.cast(ctx, io_dt)?,
                dwg_t.cast(ctx, io_dt)?,
                dwu_t.cast(ctx, io_dt)?,
                dwd_t.cast(ctx, io_dt)?,
                dtw_t.cast(ctx, topk_weights.dtype())?,
            ))
        };
    }

    let go_f = go.to_f32_vec(ctx)?;
    let x_f = x.to_f32_vec(ctx)?;
    let wg_f = w_gate.to_f32_vec(ctx)?;
    let wu_f = w_up.to_f32_vec(ctx)?;
    let wd_f = w_down.to_f32_vec(ctx)?;
    let tw_f = topk_weights.to_f32_vec(ctx)?;
    let tid_i32 = topk_ids.to_vec::<i32>(ctx)?;

    let mut dx = vec![0.0f32; n * d];
    let mut dwg = vec![0.0f32; num_experts * inter * d];
    let mut dwu = vec![0.0f32; num_experts * inter * d];
    let mut dwd = vec![0.0f32; num_experts * d * inter];
    let mut dtw = vec![0.0f32; n * k];

    let mut g_vec = vec![0.0f32; inter];
    let mut u_vec = vec![0.0f32; inter];
    let mut h_vec = vec![0.0f32; inter];
    let mut dh_vec = vec![0.0f32; inter];

    for tok in 0..n {
        let xr = &x_f[tok * d..(tok + 1) * d];
        let gor = &go_f[tok * d..(tok + 1) * d];
        for ki in 0..k {
            let ei = tid_i32[tok * k + ki] as usize;
            let w = tw_f[tok * k + ki];
            // Forward recompute g, u, h = silu(g) * u
            for i in 0..inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                let w_off = (ei * inter + i) * d;
                for j in 0..d {
                    g += xr[j] * wg_f[w_off + j];
                    u += xr[j] * wu_f[w_off + j];
                }
                g_vec[i] = g;
                u_vec[i] = u;
                let sig = 1.0 / (1.0 + (-g).exp());
                h_vec[i] = (g * sig) * u;
            }
            // y[j] = sum_i h[i] * wd[ei, j, i]; out += w * y
            let mut dw_acc = 0.0f32;
            dh_vec.fill(0.0);
            for (j, &go_j) in gor[..d].iter().enumerate() {
                let wd_off = (ei * d + j) * inter;
                let mut yj = 0.0f32;
                for i in 0..inter {
                    yj += h_vec[i] * wd_f[wd_off + i];
                }
                let dyj = go_j * w;
                dw_acc += go_j * yj;
                for i in 0..inter {
                    dwd[wd_off + i] += dyj * h_vec[i];
                    dh_vec[i] += dyj * wd_f[wd_off + i];
                }
            }
            dtw[tok * k + ki] = dw_acc;

            // SwiGLU backward: h = silu(g) * u
            for i in 0..inter {
                let g = g_vec[i];
                let u = u_vec[i];
                let sig = 1.0 / (1.0 + (-g).exp());
                let silu_g = g * sig;
                let dsilu_dg = sig * (1.0 + g * (1.0 - sig));
                let dg = dh_vec[i] * u * dsilu_dg;
                let du = dh_vec[i] * silu_g;
                let w_off = (ei * inter + i) * d;
                for j in 0..d {
                    dwg[w_off + j] += dg * xr[j];
                    dwu[w_off + j] += du * xr[j];
                    dx[tok * d + j] += dg * wg_f[w_off + j] + du * wu_f[w_off + j];
                }
            }
        }
    }

    let dx_t = DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &dx)?;
    let dwg_t = DenseTensor::from_f32_slice(ctx, &[num_experts as i64, inter as i64, d as i64], &dwg)?;
    let dwu_t = DenseTensor::from_f32_slice(ctx, &[num_experts as i64, inter as i64, d as i64], &dwu)?;
    let dwd_t = DenseTensor::from_f32_slice(ctx, &[num_experts as i64, d as i64, inter as i64], &dwd)?;
    let dtw_t = DenseTensor::from_f32_slice(ctx, &[n as i64, k as i64], &dtw)?;
    if io_dt == ScalarDType::F32 {
        Ok((dx_t, dwg_t, dwu_t, dwd_t, dtw_t))
    } else {
        Ok((
            dx_t.cast(ctx, io_dt)?,
            dwg_t.cast(ctx, io_dt)?,
            dwu_t.cast(ctx, io_dt)?,
            dwd_t.cast(ctx, io_dt)?,
            dtw_t.cast(ctx, topk_weights.dtype())?,
        ))
    }
}

/// 3. DeepSeek-V4 mHC Sinkhorn-Knopp Residual Backward (`dstreams, dh_raw`).
pub fn mhc_sinkhorn_residual_bwd(
    ctx: &ComputeContext,
    go: &DenseTensor,
    streams: &DenseTensor,
    h_raw: &DenseTensor,
    sinkhorn_iters: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let sd = streams.dims();
    let (n, m, d) = (sd[0], sd[1], sd[2]);
    let io_dt = streams.dtype();

    let h_f = h_raw.to_f32_vec(ctx)?;

    // Forward Sinkhorn trajectory (tiny M x M, e.g. 4x4)
    let h0: Vec<f32> = h_f.iter().map(|&v| v.exp()).collect();
    let mut row_states: Vec<Vec<f32>> = Vec::with_capacity(sinkhorn_iters);
    let mut col_states: Vec<Vec<f32>> = Vec::with_capacity(sinkhorn_iters);
    let mut h = h0.clone();
    for _ in 0..sinkhorn_iters {
        row_states.push(h.clone());
        for r in 0..m {
            let s: f32 = (0..m).map(|c| h[r * m + c]).sum();
            if s > 1e-12 {
                for c in 0..m {
                    h[r * m + c] /= s;
                }
            }
        }
        col_states.push(h.clone());
        for c in 0..m {
            let s: f32 = (0..m).map(|r| h[r * m + c]).sum();
            if s > 1e-12 {
                for r in 0..m {
                    h[r * m + c] /= s;
                }
            }
        }
    }

    let (dx_t_gpu, mut dh) = if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        let go32 = if go.dtype() == ScalarDType::F32 { go.clone() } else { go.cast(ctx, ScalarDType::F32)? };
        let st32 = if io_dt == ScalarDType::F32 { streams.clone() } else { streams.cast(ctx, ScalarDType::F32)? };
        let h_dev = DenseTensor::from_f32_slice(ctx, &[m as i64, m as i64], &h)?;
        let dx_dev = DenseTensor::allocate(ctx, &[n as i64, m as i64, d as i64], ScalarDType::F32)?;
        let dh_dev = DenseTensor::allocate(ctx, &[m as i64, m as i64], ScalarDType::F32)?;

        let k_dx = compile_bwd(ctx, "synop_mhc_bwd_dx_f32")?;
        let bufs_dx: [&dyn DeviceBuffer; 3] = [go32.buffer(), h_dev.buffer(), dx_dev.buffer()];
        launch_1d(ctx, &k_dx, (n * m * d) as u64, 256, &bufs_dx, &[n as u64, m as u64, d as u64])?;

        let k_dh = compile_bwd(ctx, "synop_mhc_bwd_dh_f32")?;
        let bufs_dh: [&dyn DeviceBuffer; 3] = [go32.buffer(), st32.buffer(), dh_dev.buffer()];
        launch_grid(
            ctx,
            &k_dh,
            LaunchGrid::new_1d((m * m) as u32, 256),
            &bufs_dh,
            &[n as u64, m as u64, d as u64],
        )?;
        let dh_host = dh_dev.to_f32_vec(ctx)?;
        (Some(dx_dev), dh_host)
    } else {
        let x_f = streams.to_f32_vec(ctx)?;
        let go_f = go.to_f32_vec(ctx)?;
        let mut dx = vec![0.0f32; n * m * d];
        let mut dh = vec![0.0f32; m * m];
        for ni in 0..n {
            for i in 0..m {
                for j in 0..m {
                    let hij = h[i * m + j];
                    let mut acc = 0.0f32;
                    let go_off = (ni * m + i) * d;
                    let x_off = (ni * m + j) * d;
                    for di in 0..d {
                        let gv = go_f[go_off + di];
                        dx[x_off + di] += hij * gv;
                        acc += gv * x_f[x_off + di];
                    }
                    dh[i * m + j] += acc;
                }
            }
        }
        (Some(DenseTensor::from_f32_slice(ctx, &[n as i64, m as i64, d as i64], &dx)?), dh)
    };

    // Reverse Sinkhorn VJP through `sinkhorn_iters`
    for it in (0..sinkhorn_iters).rev() {
        // Col norm VJP: y[r,c] = a[r,c] / s_c => da[r,c] = (dy[r,c] - sum_k dy[k,c] * y[k,c]) / s_c
        let a_col = &col_states[it];
        let mut d_prev = vec![0.0f32; m * m];
        for c in 0..m {
            let s: f32 = (0..m).map(|r| a_col[r * m + c]).sum();
            if s > 1e-12 {
                let dot: f32 = (0..m).map(|r| dh[r * m + c] * (a_col[r * m + c] / s)).sum();
                for r in 0..m {
                    d_prev[r * m + c] = (dh[r * m + c] - dot) / s;
                }
            } else {
                for r in 0..m {
                    d_prev[r * m + c] = dh[r * m + c];
                }
            }
        }
        dh = d_prev;

        // Row norm VJP
        let a_row = &row_states[it];
        let mut d_prev2 = vec![0.0f32; m * m];
        for r in 0..m {
            let s: f32 = (0..m).map(|c| a_row[r * m + c]).sum();
            if s > 1e-12 {
                let dot: f32 = (0..m).map(|c| dh[r * m + c] * (a_row[r * m + c] / s)).sum();
                for c in 0..m {
                    d_prev2[r * m + c] = (dh[r * m + c] - dot) / s;
                }
            } else {
                for c in 0..m {
                    d_prev2[r * m + c] = dh[r * m + c];
                }
            }
        }
        dh = d_prev2;
    }

    // exp VJP: dh_raw = dh * exp(h_raw)
    let dh_raw: Vec<f32> = dh.iter().zip(h0.iter()).map(|(&g, &e)| g * e).collect();
    let dx_t = dx_t_gpu.expect("dx_t_gpu always populated");
    let dh_t = DenseTensor::from_f32_slice(ctx, &[m as i64, m as i64], &dh_raw)?;
    if io_dt == ScalarDType::F32 {
        Ok((dx_t, dh_t))
    } else {
        Ok((dx_t.cast(ctx, io_dt)?, dh_t.cast(ctx, h_raw.dtype())?))
    }
}

/// 4. DINOv2 / DINOv3 KoLeo Regularizer Backward (`(loss_f32, dx)`).
pub fn dino_koleo_loss_bwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    eps: f32,
) -> ComputeResult<(f32, DenseTensor)> {
    let (n, d) = (x.dims()[0], x.dims()[1]);
    if n < 2 {
        return Err(ComputeError::InvalidArgument("dino_koleo_loss_bwd requires N >= 2"));
    }
    let io_dt = x.dtype();
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda {
        let x32 = if io_dt == ScalarDType::F32 { x.clone() } else { x.cast(ctx, ScalarDType::F32)? };
        let u = DenseTensor::allocate(ctx, &[n as i64, d as i64], ScalarDType::F32)?;
        let inv_norm = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F32)?;
        let du = DenseTensor::zeros(ctx, &[n as i64, d as i64], ScalarDType::F32)?;
        let loss_rows = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F32)?;
        let dx_t = DenseTensor::allocate(ctx, &[n as i64, d as i64], ScalarDType::F32)?;

        let k_norm = compile_bwd(ctx, "synop_koleo_norm_f32")?;
        launch_grid(
            ctx,
            &k_norm,
            LaunchGrid::new_1d(n as u32, 256),
            &[x32.buffer(), u.buffer(), inv_norm.buffer()],
            &[n as u64, d as u64],
        )?;

        let k_du = compile_bwd(ctx, "synop_koleo_bwd_du_f32")?;
        launch_grid(
            ctx,
            &k_du,
            LaunchGrid::new_1d(n as u32, 256),
            &[u.buffer(), du.buffer(), loss_rows.buffer()],
            &[n as u64, d as u64, eps.to_bits() as u64],
        )?;

        let k_dx = compile_bwd(ctx, "synop_koleo_bwd_dx_f32")?;
        launch_grid(
            ctx,
            &k_dx,
            LaunchGrid::new_1d(n as u32, 256),
            &[u.buffer(), du.buffer(), inv_norm.buffer(), dx_t.buffer()],
            &[n as u64, d as u64],
        )?;

        let l_sum: f32 = loss_rows.to_f32_vec(ctx)?.into_iter().sum();
        let dx_out = if io_dt == ScalarDType::F32 { dx_t } else { dx_t.cast(ctx, io_dt)? };
        return Ok((l_sum, dx_out));
    }

    let x_f = x.to_f32_vec(ctx)?;
    let mut u = vec![0.0f32; n * d];
    let mut inv_norm = vec![0.0f32; n];
    for i in 0..n {
        let ns: f32 = x_f[i * d..(i + 1) * d].iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ns + 1e-12).sqrt();
        inv_norm[i] = inv;
        for j in 0..d {
            u[i * d + j] = x_f[i * d + j] * inv;
        }
    }

    let mut du = vec![0.0f32; n * d];
    let mut loss_sum = 0.0f32;
    let inv_n = 1.0 / (n as f32);

    for i in 0..n {
        let mut min_d2 = f32::INFINITY;
        let mut best_j = 0usize;
        let ui = &u[i * d..(i + 1) * d];
        for j in 0..n {
            if i == j {
                continue;
            }
            let uj = &u[j * d..(j + 1) * d];
            let dot: f32 = ui.iter().zip(uj.iter()).map(|(&a, &b)| a * b).sum();
            let d2 = (2.0 - 2.0 * dot).max(0.0);
            if d2 < min_d2 {
                min_d2 = d2;
                best_j = j;
            }
        }
        let dist = min_d2.sqrt();
        loss_sum += -(dist + eps).ln();
        // dL/d(dist) = -1 / (N * (dist + eps)); d(dist)/d(dot) = -1 / max(dist, 1e-12)
        // => dL/d(dot) = +1 / (N * (dist + eps) * max(dist, 1e-12))
        if min_d2 > 0.0 {
            let coeff = inv_n / ((dist + eps) * dist.max(1e-12));
            for k in 0..d {
                let uik = u[i * d + k];
                let ujk = u[best_j * d + k];
                du[i * d + k] += coeff * ujk;
                du[best_j * d + k] += coeff * uik;
            }
        }
    }

    // L2-norm VJP: dx_i = (du_i - <du_i, u_i> * u_i) * inv_norm[i]
    let mut dx = vec![0.0f32; n * d];
    for i in 0..n {
        let dot: f32 = (0..d).map(|k| du[i * d + k] * u[i * d + k]).sum();
        let inv = inv_norm[i];
        for k in 0..d {
            dx[i * d + k] = (du[i * d + k] - dot * u[i * d + k]) * inv;
        }
    }

    let dx_t = DenseTensor::from_f32_slice(ctx, &[n as i64, d as i64], &dx)?;
    let dx_out = if io_dt == ScalarDType::F32 {
        dx_t
    } else {
        dx_t.cast(ctx, io_dt)?
    };
    Ok((loss_sum * inv_n, dx_out))
}
