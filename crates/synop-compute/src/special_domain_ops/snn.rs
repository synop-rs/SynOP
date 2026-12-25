//! SNN event-driven kernels (`BitPacked1` spike matmul, 4-surrogate LIF, e-prop/STDP).

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use super::cuda_src::SPECIAL_DOMAIN_CUDA_SRC;
use super::{is_cuda_ctx, tensor_dims, to_i64_dims};

// ============================================================================
// 1. SNN Event-Driven Kernels (BitPacked1 SpikeMatMul, 4-Surrogate LIF, e-prop)
// ============================================================================

/// Surrogate gradient shaping functions for non-differentiable Heaviside spike emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurrogateGradKind {
    /// `alpha / (2 * (1 + alpha * |u|)^2)` (Fast Sigmoid, Zenke & Ganguli 2018).
    FastSigmoid,
    /// `alpha / (2 * (1 + (pi/2 * alpha * u)^2))` (Arctangent, SpikingJelly default).
    Atan,
    /// `1 / (1 + alpha * |u|)^2` (SuperSpike, Zenke & Ganguli 2018).
    SuperSpike,
    /// `max(0, 1 - alpha * |u|) * alpha` (Piecewise linear triangular, Bellec et al. 2018).
    Triangular,
}

impl SurrogateGradKind {
    #[inline]
    pub fn derivative(self, u: f32, alpha: f32) -> f32 {
        let a = alpha.max(1e-4);
        match self {
            Self::FastSigmoid => {
                let d = 1.0 + a * u.abs();
                0.5 * a / (d * d)
            }
            Self::Atan => {
                let z = core::f32::consts::FRAC_PI_2 * a * u;
                0.5 * a / (1.0 + z * z)
            }
            Self::SuperSpike => {
                let d = 1.0 + a * u.abs();
                1.0 / (d * d)
            }
            Self::Triangular => {
                let v = 1.0 - a * u.abs();
                if v > 0.0 { v * a } else { 0.0 }
            }
        }
    }
}

/// Membrane potential reset mode after spike emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpikeResetMode {
    /// Reset-by-subtraction: `v_next = v_pre - s * threshold` (preserves excess charge).
    SubtractSoft,
    /// Reset-to-zero: `v_next = v_pre * (1 - s)`.
    ZeroHard,
}

/// Packs binary spikes (`> 0.5`) of shape `[rows, cols]` into 64-bit `BitPacked1` words
/// (`[rows, (cols + 63) / 64]`), yielding 32x memory compression over FP32.
pub fn pack_spikes_bitpacked1(spikes: &[f32], rows: usize, cols: usize) -> ComputeResult<Vec<u64>> {
    if spikes.len() != rows * cols {
        return Err(ComputeError::InvalidArgument(
            "pack_spikes_bitpacked1: input length mismatch",
        ));
    }
    let words_per_row = cols.div_ceil(64);
    let mut packed = vec![0u64; rows * words_per_row];
    for r in 0..rows {
        let row = &spikes[r * cols..(r + 1) * cols];
        let out_row = &mut packed[r * words_per_row..(r + 1) * words_per_row];
        for (c, &v) in row.iter().enumerate() {
            if v > 0.5 {
                out_row[c >> 6] |= 1u64 << (c & 63);
            }
        }
    }
    Ok(packed)
}

/// Unpacks 64-bit `BitPacked1` spike words back into dense FP32 `{0.0, 1.0}` of shape `[rows, cols]`.
pub fn unpack_spikes_bitpacked1(packed: &[u64], rows: usize, cols: usize) -> ComputeResult<Vec<f32>> {
    let words_per_row = cols.div_ceil(64);
    if packed.len() != rows * words_per_row {
        return Err(ComputeError::InvalidArgument(
            "unpack_spikes_bitpacked1: packed word count mismatch",
        ));
    }
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let w_row = &packed[r * words_per_row..(r + 1) * words_per_row];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (wi, &word) in w_row.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let col = base + tz;
                if col < cols {
                    dst[col] = 1.0;
                }
                w &= w - 1;
            }
        }
    }
    Ok(out)
}

/// Event-driven `BitPacked1` sparse spike matrix multiplication: `Y = S_bits @ W` (`[M, K] @ [K, N] -> [M, N]`).
///
/// Uses `trailing_zeros` / `w &= w - 1` bit scanning so silent (zero) presynaptic spikes incur
/// **zero floating-point multiplications or memory reads of their weight rows** (add-only MAC).
/// Returns `(output_tensor, active_spike_count)`.
pub fn bitpacked_spike_matmul(
    ctx: &ComputeContext,
    packed_spikes: &[u64],
    m: usize,
    k: usize,
    weight: &DenseTensor,
) -> ComputeResult<(DenseTensor, usize)> {
    ensure_contiguous!(ctx, weight);
    let w_shape = tensor_dims(weight);
    if w_shape.len() != 2 || w_shape[0] != k {
        return Err(ComputeError::InvalidArgument(
            "bitpacked_spike_matmul: weight must have shape [K, N]",
        ));
    }
    let n = w_shape[1];
    let words_per_row = k.div_ceil(64);
    if packed_spikes.len() != m * words_per_row {
        return Err(ComputeError::InvalidArgument(
            "bitpacked_spike_matmul: packed_spikes length mismatch",
        ));
    }
    if is_cuda_ctx(ctx) {
        let mut active_spikes = 0usize;
        for r in 0..m {
            let row = &packed_spikes[r * words_per_row..(r + 1) * words_per_row];
            for (wi, &word) in row.iter().enumerate() {
                let valid_bits = k.saturating_sub(wi << 6).min(64);
                let mask = if valid_bits == 64 { u64::MAX } else { (1u64 << valid_bits) - 1 };
                active_spikes += (word & mask).count_ones() as usize;
            }
        }
        let packed_t = DenseTensor::from_slice::<u64>(ctx, &[packed_spikes.len() as i64], packed_spikes)?;
        let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_bitpacked_spike_matmul_f32",
            "synop_bitpacked_spike_matmul_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            SPECIAL_DOMAIN_CUDA_SRC.as_bytes(),
        )?;
        let mut grid = LaunchGrid::new_1d(n.div_ceil(128) as u32, 128);
        grid.grid[1] = m as u32;
        let bufs: [&dyn DeviceBuffer; 3] = [packed_t.buffer(), weight.buffer(), out.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &[m as u64, k as u64, n as u64, words_per_row as u64]),
            &ctx.exec_ctx(),
        )?;
        return Ok((out, active_spikes));
    }
    let w_host = weight.to_vec::<f32>(ctx)?;
    let mut out = vec![0.0f32; m * n];
    let mut active_spikes = 0usize;

    for r in 0..m {
        let w_row_bits = &packed_spikes[r * words_per_row..(r + 1) * words_per_row];
        let y_row = &mut out[r * n..(r + 1) * n];
        for (wi, &word) in w_row_bits.iter().enumerate() {
            let mut w = word;
            let base = wi << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let col = base + tz;
                if col < k {
                    active_spikes += 1;
                    let weight_row = &w_host[col * n..(col + 1) * n];
                    for j in 0..n {
                        y_row[j] += weight_row[j];
                    }
                }
                w &= w - 1;
            }
        }
    }

    Ok((
        DenseTensor::from_f32_slice(ctx, &[m as i64, n as i64], &out)?,
        active_spikes,
    ))
}

/// Extended LIF step supporting per-neuron or scalar `beta`/`threshold` and Soft/Hard reset.
///
/// Returns `(spikes, v_next, v_pre)` where `v_pre = beta * v_prev + x`.
pub fn lif_step_ex(
    ctx: &ComputeContext,
    x: &DenseTensor,
    v_prev: &DenseTensor,
    beta_per_neuron: &[f32],
    threshold_per_neuron: &[f32],
    reset_mode: SpikeResetMode,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, x, v_prev);
    let xd = tensor_dims(x);
    if xd != tensor_dims(v_prev) {
        return Err(ComputeError::InvalidArgument(
            "lif_step_ex: x and v_prev shapes must match",
        ));
    }
    let x_h = x.to_vec::<f32>(ctx)?;
    let v_h = v_prev.to_vec::<f32>(ctx)?;
    let n = x_h.len();
    let last_dim = *xd.last().unwrap_or(&1);
    if beta_per_neuron.len() != 1 && beta_per_neuron.len() != last_dim {
        return Err(ComputeError::InvalidArgument(
            "lif_step_ex: beta_per_neuron must have len 1 or last_dim",
        ));
    }
    if threshold_per_neuron.len() != 1 && threshold_per_neuron.len() != last_dim {
        return Err(ComputeError::InvalidArgument(
            "lif_step_ex: threshold_per_neuron must have len 1 or last_dim",
        ));
    }
    let i64_d = to_i64_dims(&xd);
    if is_cuda_ctx(ctx) {
        let total = x.numel();
        let beta_t = DenseTensor::from_f32_slice(ctx, &[beta_per_neuron.len() as i64], beta_per_neuron)?;
        let th_t = DenseTensor::from_f32_slice(ctx, &[threshold_per_neuron.len() as i64], threshold_per_neuron)?;
        let s_out = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let vn_out = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let vp_out = DenseTensor::allocate(ctx, &i64_d, ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_lif_step_ex_f32",
            "synop_lif_step_ex_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            SPECIAL_DOMAIN_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 7] = [
            x.buffer(),
            v_prev.buffer(),
            beta_t.buffer(),
            th_t.buffer(),
            s_out.buffer(),
            vn_out.buffer(),
            vp_out.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[
                    total as u64,
                    last_dim as u64,
                    beta_per_neuron.len() as u64,
                    threshold_per_neuron.len() as u64,
                    u64::from(matches!(reset_mode, SpikeResetMode::ZeroHard)),
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok((s_out, vn_out, vp_out));
    }

    let mut spikes = vec![0.0f32; n];
    let mut v_next = vec![0.0f32; n];
    let mut v_pre = vec![0.0f32; n];

    for i in 0..n {
        let j = i % last_dim;
        let b = if beta_per_neuron.len() == 1 { beta_per_neuron[0] } else { beta_per_neuron[j] };
        let th = if threshold_per_neuron.len() == 1 {
            threshold_per_neuron[0]
        } else {
            threshold_per_neuron[j]
        };
        let vp = b * v_h[i] + x_h[i];
        let s = if vp >= th { 1.0f32 } else { 0.0f32 };
        let vn = match reset_mode {
            SpikeResetMode::SubtractSoft => vp - s * th,
            SpikeResetMode::ZeroHard => vp * (1.0 - s),
        };
        v_pre[i] = vp;
        spikes[i] = s;
        v_next[i] = vn;
    }

    let i64_d = to_i64_dims(&xd);
    Ok((
        DenseTensor::from_f32_slice(ctx, &i64_d, &spikes)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &v_next)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &v_pre)?,
    ))
}

/// Surrogate backward pass for [`lif_step_ex`] returning `(dx, dv_prev, dbeta_accum)`.
#[allow(clippy::too_many_arguments)]
pub fn lif_step_ex_bwd(
    ctx: &ComputeContext,
    ds: &DenseTensor,
    dv_next: &DenseTensor,
    v_prev: &DenseTensor,
    v_pre: &DenseTensor,
    beta_per_neuron: &[f32],
    threshold_per_neuron: &[f32],
    surrogate: SurrogateGradKind,
    surrogate_alpha: f32,
    reset_mode: SpikeResetMode,
) -> ComputeResult<(DenseTensor, DenseTensor, Vec<f32>)> {
    ensure_contiguous!(ctx, ds, dv_next, v_prev, v_pre);
    let xd = tensor_dims(ds);
    let ds_h = ds.to_vec::<f32>(ctx)?;
    let dvn_h = dv_next.to_vec::<f32>(ctx)?;
    let vp_prev_h = v_prev.to_vec::<f32>(ctx)?;
    let v_pre_h = v_pre.to_vec::<f32>(ctx)?;
    let n = ds_h.len();
    let last_dim = *xd.last().unwrap_or(&1);

    let mut dx = vec![0.0f32; n];
    let mut dv_prev = vec![0.0f32; n];
    let mut dbeta = vec![0.0f32; beta_per_neuron.len()];

    for i in 0..n {
        let j = i % last_dim;
        let b_idx = if beta_per_neuron.len() == 1 { 0 } else { j };
        let b = beta_per_neuron[b_idx];
        let th = if threshold_per_neuron.len() == 1 {
            threshold_per_neuron[0]
        } else {
            threshold_per_neuron[j]
        };
        let u = v_pre_h[i] - th;
        let sg = surrogate.derivative(u, surrogate_alpha);
        let s = if v_pre_h[i] >= th { 1.0f32 } else { 0.0f32 };

        let dv_pre = match reset_mode {
            SpikeResetMode::SubtractSoft => ds_h[i] * sg + dvn_h[i] * (1.0 - th * sg),
            SpikeResetMode::ZeroHard => ds_h[i] * sg + dvn_h[i] * ((1.0 - s) - v_pre_h[i] * sg),
        };
        dx[i] = dv_pre;
        dv_prev[i] = dv_pre * b;
        dbeta[b_idx] += dv_pre * vp_prev_h[i];
    }

    let i64_d = to_i64_dims(&xd);
    Ok((
        DenseTensor::from_f32_slice(ctx, &i64_d, &dx)?,
        DenseTensor::from_f32_slice(ctx, &i64_d, &dv_prev)?,
        dbeta,
    ))
}

/// Local 3-factor e-prop eligibility trace update (Bellec et al., Nature Comms 2020):
/// - Presynaptic filtered spike trace: `e_pre_new[i] = decay_pre * e_pre[i] + x_pre[i]`
/// - Eligibility matrix (`[in_dim, out_dim]`):
///   `elig_new[i, j] = decay_elig * elig[i, j] + pseudo_deriv[j] * e_pre_new[i]`
/// - Weight gradient accumulation (`[in_dim, out_dim]`):
///   `dw[i, j] += learning_signal[j] * elig_new[i, j]`
///
/// Enables online biologically plausible SNN training with O(1) time-memory (zero BPTT unroll).
#[allow(clippy::too_many_arguments)]
pub fn eligibility_trace_update(
    e_pre: &mut [f32],
    elig: &mut [f32],
    dw_accum: &mut [f32],
    x_pre: &[f32],
    pseudo_deriv_post: &[f32],
    learning_signal_post: &[f32],
    decay_pre: f32,
    decay_elig: f32,
) -> ComputeResult<()> {
    let in_dim = x_pre.len();
    let out_dim = pseudo_deriv_post.len();
    if e_pre.len() != in_dim
        || learning_signal_post.len() != out_dim
        || elig.len() != in_dim * out_dim
        || dw_accum.len() != in_dim * out_dim
    {
        return Err(ComputeError::InvalidArgument(
            "eligibility_trace_update: dimension mismatch",
        ));
    }
    for i in 0..in_dim {
        let ep = decay_pre * e_pre[i] + x_pre[i];
        e_pre[i] = ep;
        let row = i * out_dim;
        for j in 0..out_dim {
            let e_ij = decay_elig * elig[row + j] + pseudo_deriv_post[j] * ep;
            elig[row + j] = e_ij;
            dw_accum[row + j] += learning_signal_post[j] * e_ij;
        }
    }
    Ok(())
}
