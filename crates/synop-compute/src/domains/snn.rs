//! L1 Neuromorphic SNN Domain Ops (AELIF AdEx).

#![allow(unused_imports)]
use core::f64::consts::PI;

use synop_dtype::{PhiloxKey, RngDomain, ScalarDType};
use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::rng::PhiloxSampler;
use crate::special_domain_ops::{istft, stft, SurrogateGradKind, WindowKind};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Native CUDA NVRTC kernels for AELIF, RNN-T, RoIAlign2D, GridSample2D, 3DGS Rasterize, HashGrid.
use super::cuda_src::{
    is_cuda_ctx, log_add_exp_f64, parallel_for_ctx, tensor_dims, to_i64_dims,
    AUDIO_VISION_3D_CUDA_SRC,
};

// ============================================================================
// 1. SNN AELIF (Adaptive Exponential LIF / AdEx, Brette & Gerstner 2005)
// ============================================================================

/// Parameters for the Adaptive Exponential Leaky Integrate-and-Fire (AELIF / AdEx) neuron model:
/// `C dV/dt = -g_L (V - E_L) + g_L * Delta_T * exp((V - V_T) / Delta_T) - w + I`
/// `tau_w dw/dt = a (V - E_L) - w`; spike at `V >= V_peak` => `V <- V_reset, w <- w + b`.
#[derive(Debug, Clone, Copy)]
pub struct AelifParams {
    pub c_mem: f32,
    pub g_leak: f32,
    pub e_leak: f32,
    pub v_thresh: f32,
    pub delta_t: f32,
    pub v_peak: f32,
    pub v_reset: f32,
    pub tau_w: f32,
    pub a_subthresh: f32,
    pub b_spike_adapt: f32,
    pub dt: f32,
    pub exp_clamp: f32,
}

impl Default for AelifParams {
    fn default() -> Self {
        Self {
            c_mem: 1.0,
            g_leak: 0.2,
            e_leak: 0.0,
            v_thresh: 0.8,
            delta_t: 0.25,
            v_peak: 1.2,
            v_reset: 0.0,
            tau_w: 5.0,
            a_subthresh: 0.1,
            b_spike_adapt: 0.25,
            dt: 0.5,
            exp_clamp: 8.0,
        }
    }
}

impl AelifParams {
    pub fn adapting() -> Self {
        Self::default()
    }

    pub fn bursting() -> Self {
        Self {
            v_reset: 0.45,
            b_spike_adapt: 0.35,
            tau_w: 6.0,
            ..Self::default()
        }
    }

    pub fn tonic() -> Self {
        Self {
            a_subthresh: 0.02,
            b_spike_adapt: 0.02,
            tau_w: 4.0,
            ..Self::default()
        }
    }
}

/// Executes one AELIF (AdEx) step `(current, v_prev, w_prev) -> (spikes, v_next, w_next, v_pre)`.
/// Runs natively via NVRTC CUDA kernel on CUDA devices and scalar loop on CPU.
pub fn aelif_step(
    ctx: &ComputeContext,
    current: &DenseTensor,
    v_prev: &DenseTensor,
    w_prev: &DenseTensor,
    params: AelifParams,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let n = current.numel();
    if v_prev.numel() != n || w_prev.numel() != n {
        return Err(ComputeError::InvalidArgument("aelif_step: current, v_prev, w_prev numel mismatch"));
    }
    if params.c_mem <= 0.0 || params.delta_t <= 0.0 || params.tau_w <= 0.0 || params.dt <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "aelif_step: c_mem, delta_t, tau_w, dt must be positive",
        ));
    }
    let dims = tensor_dims(current);
    let i64_d = to_i64_dims(&dims);

    if is_cuda_ctx(ctx) {
        let p_vec = [
            params.c_mem,
            params.g_leak,
            params.e_leak,
            params.v_thresh,
            params.delta_t,
            params.v_peak,
            params.v_reset,
            params.tau_w,
            params.a_subthresh,
            params.b_spike_adapt,
            params.dt,
            params.exp_clamp,
        ];
        let p_t = DenseTensor::from_f32_slice(ctx, &[12], &p_vec)?;
        let out_s = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let out_vn = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let out_wn = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let out_vp = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;

        let kern = ctx.get_or_compile_source(
            "synop_aelif_step_f32",
            "synop_aelif_step_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 8] = [
            current.buffer(),
            v_prev.buffer(),
            w_prev.buffer(),
            p_t.buffer(),
            out_s.buffer(),
            out_vn.buffer(),
            out_wn.buffer(),
            out_vp.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n.div_ceil(256).max(1) as u32, 256),
                &bufs,
                &[n as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((out_s, out_vn, out_wn, out_vp));
    }

    let xh = current.to_vec::<f32>(ctx)?;
    let vh = v_prev.to_vec::<f32>(ctx)?;
    let wh = w_prev.to_vec::<f32>(ctx)?;
    let mut spikes = vec![0.0f32; n];
    let mut v_next = vec![0.0f32; n];
    let mut w_next = vec![0.0f32; n];
    let mut v_pre_out = vec![0.0f32; n];

    let sp_ptr = spikes.as_mut_ptr() as usize;
    let vn_ptr = v_next.as_mut_ptr() as usize;
    let wn_ptr = w_next.as_mut_ptr() as usize;
    let vp_ptr = v_pre_out.as_mut_ptr() as usize;
    parallel_for_ctx(ctx, n, 2048, |i0, i1| {
        let sp = sp_ptr as *mut f32;
        let vn = vn_ptr as *mut f32;
        let wn = wn_ptr as *mut f32;
        let vpo = vp_ptr as *mut f32;
        for i in i0..i1 {
            let v = vh[i];
            let w = wh[i];
            let exp_arg = ((v - params.v_thresh) / params.delta_t).clamp(-20.0, params.exp_clamp);
            let exp_term = params.g_leak * params.delta_t * exp_arg.exp();
            let dv = (-params.g_leak * (v - params.e_leak) + exp_term - w + xh[i]) / params.c_mem;
            let vp = v + params.dt * dv;
            let dw = (params.a_subthresh * (v - params.e_leak) - w) / params.tau_w;
            let wp = w + params.dt * dw;
            let spk = if vp >= params.v_peak { 1.0 } else { 0.0 };
            // SAFETY: disjoint element indices `i in i0..i1`.
            unsafe {
                *vpo.add(i) = vp;
                *sp.add(i) = spk;
                *vn.add(i) = if spk > 0.5 { params.v_reset } else { vp };
                *wn.add(i) = wp + spk * params.b_spike_adapt;
            }
        }
    });

    Ok((
        DenseTensor::from_f32_slice(ctx, &i64_d, &spikes)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &v_next)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &w_next)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &v_pre_out)?,
    ))
}

/// Exact analytical surrogate-gradient backward pass for [`aelif_step`].
/// Runs natively via NVRTC CUDA kernel on CUDA devices and multi-threaded `parallel_for_ctx` on CPU.
/// Returns `(d_current, d_v_prev, d_w_prev)`.
#[allow(clippy::too_many_arguments)]
pub fn aelif_step_bwd(
    ctx: &ComputeContext,
    d_spikes: &DenseTensor,
    d_v_next: &DenseTensor,
    d_w_next: &DenseTensor,
    v_prev: &DenseTensor,
    v_pre: &DenseTensor,
    params: AelifParams,
    surrogate: SurrogateGradKind,
    surrogate_alpha: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let n = d_spikes.numel();
    let dims = tensor_dims(d_spikes);
    let i64_d = to_i64_dims(&dims);

    if is_cuda_ctx(ctx) {
        let p_vec = [
            params.c_mem,
            params.g_leak,
            params.e_leak,
            params.v_thresh,
            params.delta_t,
            params.v_peak,
            params.v_reset,
            params.tau_w,
            params.a_subthresh,
            params.b_spike_adapt,
            params.dt,
            params.exp_clamp,
        ];
        let p_t = DenseTensor::from_f32_slice(ctx, &[12], &p_vec)?;
        let out_dc = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let out_dvp = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let out_dwp = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let sk_code: u64 = match surrogate {
            SurrogateGradKind::FastSigmoid => 0,
            SurrogateGradKind::Atan => 1,
            SurrogateGradKind::SuperSpike => 2,
            SurrogateGradKind::Triangular => 3,
        };
        let kern = ctx.get_or_compile_source(
            "synop_aelif_step_bwd_f32",
            "synop_aelif_step_bwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 9] = [
            d_spikes.buffer(),
            d_v_next.buffer(),
            d_w_next.buffer(),
            v_prev.buffer(),
            v_pre.buffer(),
            p_t.buffer(),
            out_dc.buffer(),
            out_dvp.buffer(),
            out_dwp.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n.div_ceil(256).max(1) as u32, 256),
                &bufs,
                &[n as u64, sk_code, surrogate_alpha.to_bits() as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((out_dc, out_dvp, out_dwp));
    }

    let ds = d_spikes.to_vec::<f32>(ctx)?;
    let dvn = d_v_next.to_vec::<f32>(ctx)?;
    let dwn = d_w_next.to_vec::<f32>(ctx)?;
    let vp_prev = v_prev.to_vec::<f32>(ctx)?;
    let vpre = v_pre.to_vec::<f32>(ctx)?;

    let mut d_curr = vec![0.0f32; n];
    let mut d_vp = vec![0.0f32; n];
    let mut d_wp = vec![0.0f32; n];

    let dt_over_c = params.dt / params.c_mem;
    let dt_over_tau = params.dt / params.tau_w;

    let dc_ptr = d_curr.as_mut_ptr() as usize;
    let dvp_ptr = d_vp.as_mut_ptr() as usize;
    let dwp_ptr = d_wp.as_mut_ptr() as usize;
    parallel_for_ctx(ctx, n, 2048, |i0, i1| {
        let dc = dc_ptr as *mut f32;
        let dvp = dvp_ptr as *mut f32;
        let dwp = dwp_ptr as *mut f32;
        for i in i0..i1 {
            let v = vp_prev[i];
            let vp = vpre[i];
            let spk = if vp >= params.v_peak { 1.0f32 } else { 0.0f32 };
            let ds_dvpre = surrogate.derivative(vp - params.v_peak, surrogate_alpha);

            let d_s_total = ds[i] + dvn[i] * (params.v_reset - vp) + dwn[i] * params.b_spike_adapt;
            let d_vpre = d_s_total * ds_dvpre + dvn[i] * (1.0 - spk);
            let d_wpre = dwn[i];

            let raw_arg = (v - params.v_thresh) / params.delta_t;
            let d_exp_dv = if raw_arg >= -20.0 && raw_arg <= params.exp_clamp {
                params.g_leak * raw_arg.exp()
            } else {
                0.0
            };
            let dvpre_dv = 1.0 + dt_over_c * (-params.g_leak + d_exp_dv);
            let dvpre_dw = -dt_over_c;
            let dwpre_dv = dt_over_tau * params.a_subthresh;
            let dwpre_dw = 1.0 - dt_over_tau;

            // SAFETY: disjoint element indices `i in i0..i1`.
            unsafe {
                *dc.add(i) = d_vpre * dt_over_c;
                *dvp.add(i) = d_vpre * dvpre_dv + d_wpre * dwpre_dv;
                *dwp.add(i) = d_vpre * dvpre_dw + d_wpre * dwpre_dw;
            }
        }
    });

    Ok((
        DenseTensor::from_f32_slice(ctx, &i64_d, &d_curr)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &d_vp)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &d_wp)?,
    ))
}

