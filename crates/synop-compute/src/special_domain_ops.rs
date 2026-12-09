//! L1 Special-Domain Compute Primitives (`synop-compute::special_domain_ops`).
//!
//! Fills the L1 compute gap between `synop-opschema` domain specifications and L3 special models:
//! 1. **SNN Event-Driven**: `BitPacked1` skip-zero `bitpacked_spike_matmul`, 4-surrogate
//!    `lif_step_ex`/`lif_step_ex_bwd` (Hard/Soft reset + learnable beta), and e-prop/STDP
//!    `eligibility_trace_update`.
//! 2. **Spectral & Audio**: Arbitrary-N Cooley-Tukey/Bluestein `fft_1d`/`ifft_1d`, separable
//!    `fft_2d`/`ifft_2d`, `spectral_conv2d_fwd`/`bwd` (2D FNO), `stft`/`istft` (Hann/Hamming/
//!    Blackman COLA overlap-add), and `mel_filterbank_matrix`/`log_mel_spectrogram`.
//! 3. **Temporal Scan, DP & TTT**: Blelloch tree-parallel `parallel_associative_scan` (+ backward),
//!    `log_semiring_dp_scan` (LogSumExp / MaxPlus Viterbi), and `ttt_linear_inner_step` (TTT/Titans).
//!
//! Zero external crates; all ops work seamlessly on CPU and accept device tensors via canonical
//! host-bridge when CUDA kernels are queued in `CUDA_UNVERIFIED_DEBT.txt`.

use core::f64::consts::PI;

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Native CUDA NVRTC kernels for L1 Special-Domain Ops (D1 SNN, D2 2D FNO, D3 Scan & TTT).
pub const SPECIAL_DOMAIN_CUDA_SRC: &str = r#"
extern "C" {

// D1-a: Event-driven BitPacked1 skip-zero sparse spike GEMM: Y[M, N] = S_bits[M, words] @ W[K, N]
__global__ void synop_bitpacked_spike_matmul_f32(
    const unsigned long long* __restrict__ packed_spikes,
    const float* __restrict__ weight,
    float* __restrict__ out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long words_per_row
) {
    unsigned long long col = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row = (unsigned long long)blockIdx.y;
    if (row >= m || col >= n) return;
    float acc = 0.0f;
    const unsigned long long* row_bits = packed_spikes + row * words_per_row;
    for (unsigned long long wi = 0ULL; wi < words_per_row; ++wi) {
        unsigned long long w = row_bits[wi];
        unsigned long long base = wi << 6;
        while (w != 0ULL) {
            int bit = __ffsll((long long)w) - 1;
            unsigned long long k_idx = base + (unsigned long long)bit;
            if (k_idx < k) {
                acc += weight[k_idx * n + col];
            }
            w &= (w - 1ULL);
        }
    }
    out[row * n + col] = acc;
}

// D1-b: Extended LIF step (per-neuron or scalar beta/threshold, Soft/Hard reset)
__global__ void synop_lif_step_ex_f32(
    const float* __restrict__ x,
    const float* __restrict__ v_prev,
    const float* __restrict__ beta_arr,
    const float* __restrict__ thresh_arr,
    float* __restrict__ spikes,
    float* __restrict__ v_next,
    float* __restrict__ v_pre,
    unsigned long long total_n,
    unsigned long long last_dim,
    unsigned long long beta_len,
    unsigned long long thresh_len,
    unsigned long long hard_reset
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_n) return;
    unsigned long long j = i % last_dim;
    float b = (beta_len == 1ULL) ? beta_arr[0] : beta_arr[j];
    float th = (thresh_len == 1ULL) ? thresh_arr[0] : thresh_arr[j];
    float vp = fmaf(b, v_prev[i], x[i]);
    float s = (vp >= th) ? 1.0f : 0.0f;
    float vn = hard_reset ? (vp * (1.0f - s)) : (vp - s * th);
    v_pre[i] = vp;
    spikes[i] = s;
    v_next[i] = vn;
}

// D2: 2D FNO Spectral Convolution Forward on GPU VRAM (exact 2D mode-truncated DFT -> complex multiply -> 2D IDFT)
__global__ void synop_spectral_conv2d_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w_re,
    const float* __restrict__ w_im,
    float* __restrict__ out,
    unsigned long long bsz,
    unsigned long long c_in,
    unsigned long long c_out,
    unsigned long long h,
    unsigned long long w,
    unsigned long long modes_h,
    unsigned long long modes_w
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long hw = h * w;
    unsigned long long total = bsz * c_out * hw;
    if (tid >= total) return;
    unsigned long long pos = tid % hw;
    unsigned long long tmp = tid / hw;
    unsigned long long co = tmp % c_out;
    unsigned long long bi = tmp / c_out;
    unsigned long long oh = pos / w;
    unsigned long long ow = pos % w;

    const double TWO_PI = 6.283185307179586476925286766559;
    double inv_hw = 1.0 / (double)hw;
    double spatial_re = 0.0;

    for (unsigned long long mh = 0ULL; mh < modes_h; ++mh) {
        double ang_oh = TWO_PI * (double)(mh * oh) / (double)h;
        for (unsigned long long mw = 0ULL; mw < modes_w; ++mw) {
            double ang_out = ang_oh + TWO_PI * (double)(mw * ow) / (double)w;
            double cos_out = cos(ang_out);
            double sin_out = sin(ang_out);

            double yk_re = 0.0;
            double yk_im = 0.0;
            for (unsigned long long ci = 0ULL; ci < c_in; ++ci) {
                unsigned long long x_base = (bi * c_in + ci) * hw;
                double xk_re = 0.0;
                double xk_im = 0.0;
                for (unsigned long long ih = 0ULL; ih < h; ++ih) {
                    double ang_ih = -TWO_PI * (double)(mh * ih) / (double)h;
                    for (unsigned long long iw = 0ULL; iw < w; ++iw) {
                        double ang_in = ang_ih - TWO_PI * (double)(mw * iw) / (double)w;
                        double xv = (double)x[x_base + ih * w + iw];
                        xk_re += xv * cos(ang_in);
                        xk_im += xv * sin(ang_in);
                    }
                }
                unsigned long long w_idx = ((ci * c_out + co) * modes_h + mh) * modes_w + mw;
                double wr = (double)w_re[w_idx];
                double wi = (double)w_im[w_idx];
                yk_re += xk_re * wr - xk_im * wi;
                yk_im += xk_re * wi + xk_im * wr;
            }
            spatial_re += (yk_re * cos_out - yk_im * sin_out) * inv_hw;
        }
    }
    out[tid] = (float)spatial_re;
}

// D3-a: Parallel Associative Linear Recurrence Scan on GPU (`h[t] = a[t] * h[t-1] + b[t]`)
__global__ void synop_parallel_assoc_scan_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long bsz,
    unsigned long long t_len,
    unsigned long long d
) {
    unsigned long long lane = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= bsz * d) return;
    unsigned long long bi = lane / d;
    unsigned long long di = lane % d;
    double h_prev = 0.0;
    for (unsigned long long t = 0ULL; t < t_len; ++t) {
        unsigned long long idx = (bi * t_len + t) * d + di;
        double h_t = (double)a[idx] * h_prev + (double)b[idx];
        out[idx] = (float)h_t;
        h_prev = h_t;
    }
}

// D3-b: Fused TTT-Linear Fast-Weight Inner Step (Stage 1: W_next, b_next update; Stage 2: Query + LN + Residual)
__global__ void synop_ttt_fast_weight_update_f32(
    const float* __restrict__ xk,
    const float* __restrict__ xv,
    const float* __restrict__ w_fast,
    const float* __restrict__ b_fast,
    const float* __restrict__ eta,
    float* __restrict__ w_next,
    float* __restrict__ b_next,
    unsigned long long m,
    unsigned long long d
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= d * d + d) return;
    double inv_m = 1.0 / (double)(m > 0ULL ? m : 1ULL);
    if (tid < d) {
        unsigned long long c = tid;
        double db = 0.0;
        for (unsigned long long r = 0ULL; r < m; ++r) {
            double pred = (double)b_fast[c];
            for (unsigned long long k = 0ULL; k < d; ++k) {
                pred += (double)xk[r * d + k] * (double)w_fast[k * d + c];
            }
            db += (double)eta[r] * (pred - (double)xv[r * d + c]);
        }
        b_next[c] = b_fast[c] - (float)(db * inv_m);
    } else {
        unsigned long long idx = tid - d;
        unsigned long long k_row = idx / d;
        unsigned long long c = idx % d;
        double dw = 0.0;
        for (unsigned long long r = 0ULL; r < m; ++r) {
            double pred = (double)b_fast[c];
            for (unsigned long long k = 0ULL; k < d; ++k) {
                pred += (double)xk[r * d + k] * (double)w_fast[k * d + c];
            }
            dw += (double)xk[r * d + k_row] * (double)eta[r] * (pred - (double)xv[r * d + c]);
        }
        w_next[idx] = w_fast[idx] - (float)(dw * inv_m);
    }
}

__global__ void synop_ttt_query_ln_residual_f32(
    const float* __restrict__ xq,
    const float* __restrict__ w_next,
    const float* __restrict__ b_next,
    float* __restrict__ out,
    unsigned long long m,
    unsigned long long d,
    unsigned long long eps_bits
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    float eps = __uint_as_float((unsigned int)eps_bits);
    double mean = 0.0;
    for (unsigned long long c = 0ULL; c < d; ++c) {
        double acc = (double)b_next[c];
        for (unsigned long long k = 0ULL; k < d; ++k) {
            acc += (double)xq[r * d + k] * (double)w_next[k * d + c];
        }
        out[r * d + c] = (float)acc;
        mean += acc;
    }
    mean /= (double)d;
    double var = 0.0;
    for (unsigned long long c = 0ULL; c < d; ++c) {
        double diff = (double)out[r * d + c] - mean;
        var += diff * diff;
    }
    double inv_std = 1.0 / sqrt(var / (double)d + (double)eps);
    for (unsigned long long c = 0ULL; c < d; ++c) {
        double normed = ((double)out[r * d + c] - mean) * inv_std;
        out[r * d + c] = xq[r * d + c] + (float)normed;
    }
}

} // extern "C"
"#;

#[inline]
fn is_cuda_ctx(ctx: &ComputeContext) -> bool {
    ctx.device().handle().kind == DeviceKind::CUDA
}

#[inline]
fn tensor_dims(t: &DenseTensor) -> Vec<usize> {
    let r = t.rank();
    let d = t.dims();
    d[..r].to_vec()
}

#[inline]
fn to_i64_dims(dims: &[usize]) -> Vec<i64> {
    dims.iter().map(|&d| d as i64).collect()
}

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

// ============================================================================
// 2. Spectral & Audio Kernels (1D/2D FFT, 2D FNO, STFT/iSTFT, Log-Mel)
// ============================================================================

/// Complex double-precision sample `(re, im)` used internally for accurate spectral transforms.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Iterative in-place radix-2 Cooley-Tukey FFT (`inverse = false` for forward, `true` for 1/N inverse).
fn fft_radix2_inplace(buf: &mut [C64], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / (len as f64);
        let wlen = C64::new(ang.cos(), ang.sin());
        let mut i = 0usize;
        while i < n {
            let mut w = C64::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half].mul(w);
                buf[i + k] = u.add(v);
                buf[i + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            *c = c.scale(inv_n);
        }
    }
}

/// General arbitrary-length 1D FFT (Cooley-Tukey radix-2 for powers of two, Bluestein chirp-z
/// O(N log N) for arbitrary sizes).
pub fn fft_1d(input: &[C64], inverse: bool) -> Vec<C64> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    if n.is_power_of_two() {
        let mut buf = input.to_vec();
        fft_radix2_inplace(&mut buf, inverse);
        return buf;
    }
    let m = (2 * n - 1).next_power_of_two();
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        let angle = sign * PI * ((k * k) as f64) / (n as f64);
        chirp.push(C64::new(angle.cos(), angle.sin()));
    }
    let mut a = vec![C64::default(); m];
    let mut b = vec![C64::default(); m];
    for k in 0..n {
        a[k] = input[k].mul(chirp[k]);
        b[k] = C64::new(chirp[k].re, -chirp[k].im);
    }
    for k in 1..n {
        b[m - k] = b[k];
    }
    fft_radix2_inplace(&mut a, false);
    fft_radix2_inplace(&mut b, false);
    for i in 0..m {
        a[i] = a[i].mul(b[i]);
    }
    fft_radix2_inplace(&mut a, true);
    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        out.push(a[k].mul(chirp[k]).scale(scale));
    }
    out
}

/// Separable 2D complex FFT / IFFT on a `[rows, cols]` row-major grid.
pub fn fft_2d(input: &[C64], rows: usize, cols: usize, inverse: bool) -> ComputeResult<Vec<C64>> {
    if input.len() != rows * cols {
        return Err(ComputeError::InvalidArgument(
            "fft_2d: input length != rows * cols",
        ));
    }
    let mut row_pass = vec![C64::default(); rows * cols];
    for r in 0..rows {
        let transformed = fft_1d(&input[r * cols..(r + 1) * cols], inverse);
        row_pass[r * cols..(r + 1) * cols].copy_from_slice(&transformed);
    }
    let mut out = vec![C64::default(); rows * cols];
    let mut col_buf = vec![C64::default(); rows];
    for c in 0..cols {
        for r in 0..rows {
            col_buf[r] = row_pass[r * cols + c];
        }
        let transformed = fft_1d(&col_buf, inverse);
        for r in 0..rows {
            out[r * cols + c] = transformed[r];
        }
    }
    Ok(out)
}

/// 2D Fourier Neural Operator spectral convolution forward:
/// `x`: `[B, C_in, H, W]`, `w_re`/`w_im`: `[C_in, C_out, modes_h, modes_w]`, returns `[B, C_out, H, W]`.
pub fn spectral_conv2d_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_re: &DenseTensor,
    w_im: &DenseTensor,
    modes_h: usize,
    modes_w: usize,
) -> ComputeResult<DenseTensor> {
    let xs = tensor_dims(x);
    let ws = tensor_dims(w_re);
    if xs.len() != 4 || ws.len() != 4 || tensor_dims(w_im) != ws {
        return Err(ComputeError::InvalidArgument(
            "spectral_conv2d_fwd: expected x [B,C_in,H,W] and weights [C_in,C_out,M_h,M_w]",
        ));
    }
    let (b, c_in, h, w) = (xs[0], xs[1], xs[2], xs[3]);
    let c_out = ws[1];
    if ws[0] != c_in || ws[2] != modes_h || ws[3] != modes_w || modes_h > h || modes_w > w {
        return Err(ComputeError::InvalidArgument(
            "spectral_conv2d_fwd: mode or channel mismatch",
        ));
    }
    if is_cuda_ctx(ctx) {
        let out = DenseTensor::allocate(ctx, &[b as i64, c_out as i64, h as i64, w as i64], ScalarDType::F32)?;
        let total = b * c_out * h * w;
        let kern = ctx.get_or_compile_source(
            "synop_spectral_conv2d_fwd_f32",
            "synop_spectral_conv2d_fwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            SPECIAL_DOMAIN_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w_re.buffer(), w_im.buffer(), out.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(128) as u32, 128),
                &bufs,
                &[b as u64, c_in as u64, c_out as u64, h as u64, w as u64, modes_h as u64, modes_w as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }
    let x_h = x.to_vec::<f32>(ctx)?;
    let wr_h = w_re.to_vec::<f32>(ctx)?;
    let wi_h = w_im.to_vec::<f32>(ctx)?;

    let hw = h * w;
    let mut out = vec![0.0f32; b * c_out * hw];
    let mut in_spec = vec![C64::default(); c_in * hw];
    let mut out_spec = vec![C64::default(); c_out * hw];

    for bi in 0..b {
        for ci in 0..c_in {
            let base = (bi * c_in + ci) * hw;
            let c_in_grid: Vec<C64> = x_h[base..base + hw]
                .iter()
                .map(|&v| C64::new(v as f64, 0.0))
                .collect();
            let f = fft_2d(&c_in_grid, h, w, false)?;
            in_spec[ci * hw..(ci + 1) * hw].copy_from_slice(&f);
        }

        out_spec.fill(C64::default());
        for co in 0..c_out {
            let out_base = co * hw;
            for ci in 0..c_in {
                let in_base = ci * hw;
                let w_base = (ci * c_out + co) * modes_h * modes_w;
                for mh in 0..modes_h {
                    for mw in 0..modes_w {
                        let w_idx = w_base + mh * modes_w + mw;
                        let wt = C64::new(wr_h[w_idx] as f64, wi_h[w_idx] as f64);
                        let pos = mh * w + mw;
                        out_spec[out_base + pos] =
                            out_spec[out_base + pos].add(in_spec[in_base + pos].mul(wt));
                    }
                }
            }
            let spatial = fft_2d(&out_spec[out_base..out_base + hw], h, w, true)?;
            let dst = (bi * c_out + co) * hw;
            for i in 0..hw {
                out[dst + i] = spatial[i].re as f32;
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[b as i64, c_out as i64, h as i64, w as i64], &out)
}

/// Exact Wirtinger backward pass for [`spectral_conv2d_fwd`], returning `(dx, dw_re, dw_im)`.
pub fn spectral_conv2d_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w_re: &DenseTensor,
    w_im: &DenseTensor,
    modes_h: usize,
    modes_w: usize,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let xs = tensor_dims(x);
    let ws = tensor_dims(w_re);
    let (b, c_in, h, w) = (xs[0], xs[1], xs[2], xs[3]);
    let c_out = ws[1];
    let hw = h * w;

    let dy_h = dy.to_vec::<f32>(ctx)?;
    let x_h = x.to_vec::<f32>(ctx)?;
    let wr_h = w_re.to_vec::<f32>(ctx)?;
    let wi_h = w_im.to_vec::<f32>(ctx)?;

    let mut dx = vec![0.0f32; b * c_in * hw];
    let mut dwr = vec![0.0f64; wr_h.len()];
    let mut dwi = vec![0.0f64; wi_h.len()];
    let inv_hw = 1.0 / (hw as f64);

    let mut x_spec = vec![C64::default(); c_in * hw];
    let mut dy_spec = vec![C64::default(); c_out * hw];
    let mut dx_spec = vec![C64::default(); c_in * hw];

    for bi in 0..b {
        for ci in 0..c_in {
            let base = (bi * c_in + ci) * hw;
            let grid: Vec<C64> = x_h[base..base + hw]
                .iter()
                .map(|&v| C64::new(v as f64, 0.0))
                .collect();
            let f = fft_2d(&grid, h, w, false)?;
            x_spec[ci * hw..(ci + 1) * hw].copy_from_slice(&f);
        }
        for co in 0..c_out {
            let base = (bi * c_out + co) * hw;
            let grid: Vec<C64> = dy_h[base..base + hw]
                .iter()
                .map(|&v| C64::new(v as f64, 0.0))
                .collect();
            let f = fft_2d(&grid, h, w, false)?;
            for i in 0..hw {
                dy_spec[co * hw + i] = C64::new(f[i].re * inv_hw, f[i].im * inv_hw);
            }
        }

        dx_spec.fill(C64::default());
        for ci in 0..c_in {
            let in_base = ci * hw;
            for co in 0..c_out {
                let out_base = co * hw;
                let w_base = (ci * c_out + co) * modes_h * modes_w;
                for mh in 0..modes_h {
                    for mw in 0..modes_w {
                        let pos = mh * w + mw;
                        let w_idx = w_base + mh * modes_w + mw;
                        let g_re = dy_spec[out_base + pos].re;
                        let g_im = dy_spec[out_base + pos].im;
                        let xv = x_spec[in_base + pos];
                        let wr = wr_h[w_idx] as f64;
                        let wi = wi_h[w_idx] as f64;
                        dwr[w_idx] += g_re * xv.re + g_im * xv.im;
                        dwi[w_idx] += -g_re * xv.im + g_im * xv.re;
                        dx_spec[in_base + pos].re += g_re * wr + g_im * wi;
                        dx_spec[in_base + pos].im += -g_re * wi + g_im * wr;
                    }
                }
            }
            let spatial = fft_2d(&dx_spec[in_base..in_base + hw], h, w, true)?;
            let dst = (bi * c_in + ci) * hw;
            for i in 0..hw {
                dx[dst + i] = (spatial[i].re * (hw as f64)) as f32;
            }
        }
    }

    let dwr_f32: Vec<f32> = dwr.into_iter().map(|v| v as f32).collect();
    let dwi_f32: Vec<f32> = dwi.into_iter().map(|v| v as f32).collect();
    Ok((
        DenseTensor::from_f32_slice(ctx, &to_i64_dims(&xs), &dx)?,
        DenseTensor::from_f32_slice(ctx, &to_i64_dims(&ws), &dwr_f32)?,
        DenseTensor::from_f32_slice(ctx, &to_i64_dims(&ws), &dwi_f32)?,
    ))
}

/// Window functions for Short-Time Fourier Transform (`stft`/`istft`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowKind {
    Hann,
    Hamming,
    Blackman,
    Rectangular,
}

pub fn make_window(kind: WindowKind, win_length: usize) -> Vec<f64> {
    if win_length == 0 {
        return Vec::new();
    }
    let n = win_length as f64;
    (0..win_length)
        .map(|i| {
            let x = 2.0 * PI * (i as f64) / n;
            match kind {
                WindowKind::Hann => 0.5 * (1.0 - x.cos()),
                WindowKind::Hamming => 0.54 - 0.46 * x.cos(),
                WindowKind::Blackman => 0.42 - 0.5 * x.cos() + 0.08 * (2.0 * x).cos(),
                WindowKind::Rectangular => 1.0,
            }
        })
        .collect()
}

/// Short-Time Fourier Transform returning `(num_frames, n_freq = n_fft/2 + 1, complex_frames)`.
pub fn stft(
    signal: &[f32],
    n_fft: usize,
    hop_length: usize,
    window: WindowKind,
) -> ComputeResult<(usize, usize, Vec<C64>)> {
    if n_fft == 0 || hop_length == 0 || signal.len() < n_fft {
        return Err(ComputeError::InvalidArgument(
            "stft: require n_fft > 0, hop_length > 0, signal.len() >= n_fft",
        ));
    }
    let win = make_window(window, n_fft);
    let num_frames = (signal.len() - n_fft) / hop_length + 1;
    let n_freq = n_fft / 2 + 1;
    let mut out = Vec::with_capacity(num_frames * n_freq);
    let mut frame = vec![C64::default(); n_fft];

    for f in 0..num_frames {
        let start = f * hop_length;
        for i in 0..n_fft {
            frame[i] = C64::new((signal[start + i] as f64) * win[i], 0.0);
        }
        let spec = fft_1d(&frame, false);
        out.extend_from_slice(&spec[..n_freq]);
    }
    Ok((num_frames, n_freq, out))
}

/// Inverse STFT with exact COLA squared-window overlap-add normalization.
pub fn istft(
    spec: &[C64],
    num_frames: usize,
    n_fft: usize,
    hop_length: usize,
    window: WindowKind,
) -> ComputeResult<Vec<f32>> {
    let n_freq = n_fft / 2 + 1;
    if spec.len() != num_frames * n_freq || n_fft == 0 || hop_length == 0 {
        return Err(ComputeError::InvalidArgument(
            "istft: invalid spectrogram dimensions",
        ));
    }
    let win = make_window(window, n_fft);
    let out_len = (num_frames - 1) * hop_length + n_fft;
    let mut acc = vec![0.0f64; out_len];
    let mut norm = vec![0.0f64; out_len];
    let mut full = vec![C64::default(); n_fft];

    for f in 0..num_frames {
        let row = &spec[f * n_freq..(f + 1) * n_freq];
        full[..n_freq].copy_from_slice(row);
        for k in 1..(n_fft - n_freq + 1) {
            let src = row[n_fft - (n_freq - 1 + k)];
            full[n_freq - 1 + k] = C64::new(src.re, -src.im);
        }
        let time_frame = fft_1d(&full, true);
        let start = f * hop_length;
        for i in 0..n_fft {
            acc[start + i] += time_frame[i].re * win[i];
            norm[start + i] += win[i] * win[i];
        }
    }

    Ok(acc
        .into_iter()
        .zip(norm)
        .map(|(a, d)| if d > 1e-12 { (a / d) as f32 } else { 0.0 })
        .collect())
}

/// Builds a Slaney-style triangular Mel filterbank matrix of shape `[n_mels, n_fft/2 + 1]`.
pub fn mel_filterbank_matrix(
    sample_rate: f64,
    n_fft: usize,
    n_mels: usize,
    f_min: f64,
    f_max: f64,
) -> ComputeResult<Vec<f32>> {
    if n_fft == 0 || n_mels == 0 || sample_rate <= 0.0 || f_max <= f_min {
        return Err(ComputeError::InvalidArgument(
            "mel_filterbank_matrix: invalid parameters",
        ));
    }
    let hz_to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10.0f64.powf(m / 2595.0) - 1.0);

    let n_freq = n_fft / 2 + 1;
    let m_min = hz_to_mel(f_min);
    let m_max = hz_to_mel(f_max.min(sample_rate * 0.5));
    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let frac = (i as f64) / ((n_mels + 1) as f64);
        mel_pts.push(mel_to_hz(m_min + frac * (m_max - m_min)));
    }
    let fft_freqs: Vec<f64> = (0..n_freq)
        .map(|k| (k as f64) * sample_rate / (n_fft as f64))
        .collect();

    let mut fb = vec![0.0f32; n_mels * n_freq];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-12);
        for (k, &fk) in fft_freqs.iter().enumerate() {
            let val = if fk >= f_left && fk <= f_center {
                (fk - f_left) / (f_center - f_left).max(1e-12)
            } else if fk > f_center && fk <= f_right {
                (f_right - fk) / (f_right - f_center).max(1e-12)
            } else {
                0.0
            };
            fb[m * n_freq + k] = (val * enorm) as f32;
        }
    }
    Ok(fb)
}

/// Computes a Log-Mel Spectrogram `[num_frames, n_mels]` directly from raw mono audio PCM.
pub fn log_mel_spectrogram(
    ctx: &ComputeContext,
    signal: &[f32],
    sample_rate: f64,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    let (num_frames, n_freq, spec) = stft(signal, n_fft, hop_length, WindowKind::Hann)?;
    let fb = mel_filterbank_matrix(sample_rate, n_fft, n_mels, 0.0, sample_rate * 0.5)?;
    let mut out = vec![0.0f32; num_frames * n_mels];
    for f in 0..num_frames {
        let row = &spec[f * n_freq..(f + 1) * n_freq];
        for m in 0..n_mels {
            let fb_row = &fb[m * n_freq..(m + 1) * n_freq];
            let mut power = 0.0f64;
            for k in 0..n_freq {
                power += row[k].norm_sq() * (fb_row[k] as f64);
            }
            out[f * n_mels + m] = (power as f32 + eps.max(1e-10)).ln();
        }
    }
    DenseTensor::from_f32_slice(ctx, &[num_frames as i64, n_mels as i64], &out)
}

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
