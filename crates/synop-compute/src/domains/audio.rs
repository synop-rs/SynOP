//! L1 Audio & Speech Domain Ops (`torchaudio` DSP + Warp-RNNT).

#![allow(unused_imports)]
use core::f64::consts::PI;

use synop_dtype::{PhiloxKey, RngDomain, ScalarDType};
use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::rng::PhiloxSampler;
use crate::special_domain_ops::{istft, stft, SurrogateGradKind, WindowKind};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Native CUDA NVRTC kernels for AELIF, RNN-T, RoIAlign2D, GridSample2D, 3DGS Rasterize, HashGrid.
use super::cuda_src::{
    is_cuda_ctx, log_add_exp_f64, parallel_for_range, tensor_dims, to_i64_dims,
    AUDIO_VISION_3D_CUDA_SRC,
};

// ============================================================================
// 2. torchaudio Primitives & RNN-T Loss (Warp-RNNT)
// ============================================================================

/// Mel frequency scale convention (`torchaudio.functional.melscale_fbanks`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MelScaleKind {
    Htk,
    Slaney,
}

#[inline]
fn hz_to_mel(hz: f64, scale: MelScaleKind) -> f64 {
    match scale {
        MelScaleKind::Htk => 2595.0 * (1.0 + hz / 700.0).log10(),
        MelScaleKind::Slaney => {
            let f_sp = 200.0 / 3.0;
            let min_log_hz = 1000.0;
            let min_log_mel = min_log_hz / f_sp;
            let logstep = (6.4f64).ln() / 27.0;
            if hz >= min_log_hz {
                min_log_mel + (hz / min_log_hz).ln() / logstep
            } else {
                hz / f_sp
            }
        }
    }
}

#[inline]
fn mel_to_hz(mel: f64, scale: MelScaleKind) -> f64 {
    match scale {
        MelScaleKind::Htk => 700.0 * (10.0f64.powf(mel / 2595.0) - 1.0),
        MelScaleKind::Slaney => {
            let f_sp = 200.0 / 3.0;
            let min_log_hz = 1000.0;
            let min_log_mel = min_log_hz / f_sp;
            let logstep = (6.4f64).ln() / 27.0;
            if mel >= min_log_mel {
                min_log_hz * (logstep * (mel - min_log_mel)).exp()
            } else {
                mel * f_sp
            }
        }
    }
}

/// Builds a `[n_mels, n_fft / 2 + 1]` Mel filterbank matching `torchaudio.functional.melscale_fbanks`.
pub fn mel_filterbank_ex(
    sample_rate: f32,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
    scale: MelScaleKind,
    slaney_norm: bool,
) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let fmax = if f_max <= 0.0 { sample_rate * 0.5 } else { f_max };
    let m_min = hz_to_mel(f_min as f64, scale);
    let m_max = hz_to_mel(fmax as f64, scale);
    let mut f_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64);
        f_pts.push(mel_to_hz(m, scale));
    }
    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let fl = f_pts[m];
        let fc = f_pts[m + 1];
        let fr = f_pts[m + 2];
        let enorm = if slaney_norm { 2.0 / (fr - fl).max(1e-9) } else { 1.0 };
        for k in 0..n_freqs {
            let f = (k as f64) * (sample_rate as f64) / (n_fft as f64);
            let w = if f >= fl && f <= fc {
                (f - fl) / (fc - fl).max(1e-9)
            } else if f > fc && f <= fr {
                (fr - f) / (fr - fc).max(1e-9)
            } else {
                0.0
            };
            fb[m * n_freqs + k] = (w * enorm) as f32;
        }
    }
    fb
}

/// AmplitudeToDB scale mode (`torchaudio.transforms.AmplitudeToDB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DbScaleKind {
    Power,
    Magnitude,
}

/// Converts power (`10*log10`) or magnitude (`20*log10`) spectrogram to decibels with optional `top_db` clamp.
pub fn amplitude_to_db(data: &[f32], kind: DbScaleKind, amin: f32, top_db: Option<f32>) -> Vec<f32> {
    let mult = match kind {
        DbScaleKind::Power => 10.0f32,
        DbScaleKind::Magnitude => 20.0f32,
    };
    let floor = amin.max(1e-12);
    let mut out: Vec<f32> = data.iter().map(|&v| mult * v.max(floor).log10()).collect();
    if let Some(tdb) = top_db {
        let max_v = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_v - tdb.abs();
        for v in &mut out {
            if *v < cutoff {
                *v = cutoff;
            }
        }
    }
    out
}

/// Orthonormal Type-II DCT matrix `[n_mfcc, n_mels]` (`torchaudio.functional.create_dct(..., norm="ortho")`).
pub fn dct_ii_matrix(n_mfcc: usize, n_mels: usize) -> Vec<f32> {
    let mut mat = vec![0.0f32; n_mfcc * n_mels];
    let s0 = (1.0 / (n_mels as f64)).sqrt();
    let sk = (2.0 / (n_mels as f64)).sqrt();
    for k in 0..n_mfcc {
        let scale = if k == 0 { s0 } else { sk };
        for n in 0..n_mels {
            let angle = PI * (k as f64) * ((n as f64) + 0.5) / (n_mels as f64);
            mat[k * n_mels + n] = (scale * angle.cos()) as f32;
        }
    }
    mat
}

/// Computes MFCC features `[n_frames, n_mfcc]` from raw 1D waveform (STFT power -> Mel -> dB -> DCT-II).
#[allow(clippy::too_many_arguments)]
pub fn mfcc(
    signal: &[f32],
    sample_rate: f32,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    n_mfcc: usize,
    f_min: f32,
    f_max: f32,
    scale: MelScaleKind,
    top_db: Option<f32>,
) -> ComputeResult<(Vec<f32>, usize)> {
    if n_mfcc == 0 || n_mfcc > n_mels {
        return Err(ComputeError::InvalidArgument("mfcc: require 1 <= n_mfcc <= n_mels"));
    }
    let (n_frames, n_bins, spec) = stft(signal, n_fft, hop_length, WindowKind::Hann)?;
    let fb = mel_filterbank_ex(sample_rate, n_fft, n_mels, f_min, f_max, scale, true);
    let dct = dct_ii_matrix(n_mfcc, n_mels);

    let mut mel_pow = vec![0.0f32; n_frames * n_mels];
    let mp_ptr = mel_pow.as_mut_ptr() as usize;
    parallel_for_range(n_frames, 16, |t0, t1| {
        let dst = mp_ptr as *mut f32;
        for t in t0..t1 {
            for m in 0..n_mels {
                let mut acc = 0.0f32;
                for k in 0..n_bins {
                    let c = spec[t * n_bins + k];
                    let p = (c.re * c.re + c.im * c.im) as f32;
                    acc += fb[m * n_bins + k] * p;
                }
                unsafe {
                    *dst.add(t * n_mels + m) = acc;
                }
            }
        }
    });
    let mel_db = amplitude_to_db(&mel_pow, DbScaleKind::Power, 1e-10, top_db);
    let mut out = vec![0.0f32; n_frames * n_mfcc];
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_for_range(n_frames, 16, |t0, t1| {
        let dst = out_ptr as *mut f32;
        for t in t0..t1 {
            for k in 0..n_mfcc {
                let mut acc = 0.0f32;
                for m in 0..n_mels {
                    acc += dct[k * n_mels + m] * mel_db[t * n_mels + m];
                }
                unsafe {
                    *dst.add(t * n_mfcc + k) = acc;
                }
            }
        }
    });
    Ok((out, n_frames))
}

/// Computes linear-regression delta features (`torchaudio.functional.compute_deltas`) on `[n_frames, feat_dim]`.
pub fn compute_deltas(feats: &[f32], n_frames: usize, feat_dim: usize, win_length: usize) -> Vec<f32> {
    let n = (win_length.max(3) - 1) / 2;
    let denom: f32 = 2.0 * (1..=n).map(|k| (k * k) as f32).sum::<f32>().max(1.0);
    let mut out = vec![0.0f32; n_frames * feat_dim];
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_for_range(n_frames, 32, |t0, t1| {
        let dst = out_ptr as *mut f32;
        for t in t0..t1 {
            for f in 0..feat_dim {
                let mut acc = 0.0f32;
                for k in 1..=n {
                    let tp = (t + k).min(n_frames - 1);
                    let tm = t.saturating_sub(k);
                    acc += (k as f32) * (feats[tp * feat_dim + f] - feats[tm * feat_dim + f]);
                }
                unsafe {
                    *dst.add(t * feat_dim + f) = acc / denom;
                }
            }
        }
    });
    out
}

/// Iterative momentum Griffin-Lim phase reconstruction (`torchaudio.transforms.GriffinLim`).
pub fn griffin_lim(
    magnitude: &[f32],
    n_frames: usize,
    n_fft: usize,
    hop_length: usize,
    n_iter: usize,
    momentum: f32,
    seed: u64,
) -> ComputeResult<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    if magnitude.len() != n_frames * n_bins {
        return Err(ComputeError::InvalidArgument("griffin_lim: magnitude length mismatch"));
    }
    let mut sampler = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DIFFUSION_INIT));
    let mut cur: Vec<crate::special_domain_ops::C64> = magnitude
        .iter()
        .map(|&m| {
            let ang = sampler.next_unit_f64() * 2.0 * PI;
            crate::special_domain_ops::C64::new(m as f64 * ang.cos(), m as f64 * ang.sin())
        })
        .collect();
    let mut prev = cur.clone();
    let mom = (momentum as f64).clamp(0.0, 0.99);
    let mut wav = istft(&cur, n_frames, n_fft, hop_length, WindowKind::Hann)?;

    for _ in 0..n_iter.max(1) {
        let (rf, rb, rebuilt) = stft(&wav, n_fft, hop_length, WindowKind::Hann)?;
        let use_frames = rf.min(n_frames);
        let mut next = vec![crate::special_domain_ops::C64::default(); n_frames * n_bins];
        for t in 0..use_frames {
            for k in 0..n_bins.min(rb) {
                let idx = t * n_bins + k;
                let r = rebuilt[t * rb + k];
                let extrapolated = crate::special_domain_ops::C64::new(
                    r.re - mom * prev[idx].re / (1.0 + mom),
                    r.im - mom * prev[idx].im / (1.0 + mom),
                );
                let norm = (extrapolated.re * extrapolated.re + extrapolated.im * extrapolated.im)
                    .sqrt()
                    .max(1e-12);
                let mag = magnitude[idx] as f64;
                next[idx] = crate::special_domain_ops::C64::new(
                    mag * extrapolated.re / norm,
                    mag * extrapolated.im / norm,
                );
                prev[idx] = r;
            }
        }
        cur = next;
        wav = istft(&cur, n_frames, n_fft, hop_length, WindowKind::Hann)?;
    }
    Ok(wav)
}

#[inline]
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half_x = 0.5 * x;
    for k in 1..25 {
        let kf = k as f64;
        term *= (half_x * half_x) / (kf * kf);
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

/// Windowed Kaiser-Bessel sinc resampler (`torchaudio.transforms.Resample`) with anti-aliasing cutoff.
pub fn resample_sinc(
    signal: &[f32],
    orig_freq: u32,
    new_freq: u32,
    lowpass_filter_width: usize,
    rolloff: f32,
    kaiser_beta: f32,
) -> ComputeResult<Vec<f32>> {
    if orig_freq == 0 || new_freq == 0 {
        return Err(ComputeError::InvalidArgument("resample_sinc: frequencies must be > 0"));
    }
    if signal.is_empty() || orig_freq == new_freq {
        return Ok(signal.to_vec());
    }
    let ratio = (new_freq as f64) / (orig_freq as f64);
    let out_len = ((signal.len() as f64) * ratio).ceil() as usize;
    let cutoff = (rolloff as f64).clamp(0.1, 1.0) * ratio.min(1.0);
    let half_width = (lowpass_filter_width.max(2) as f64) / cutoff.max(1e-3);
    let inv_i0_beta = 1.0 / bessel_i0(kaiser_beta as f64);

    let mut out = vec![0.0f32; out_len];
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_for_range(out_len, 512, |o0, o1| {
        let dst = out_ptr as *mut f32;
        for o in o0..o1 {
            let center = (o as f64) / ratio;
            let left = (center - half_width).floor() as isize;
            let right = (center + half_width).ceil() as isize;
            let mut acc = 0.0f64;
            let mut w_sum = 0.0f64;
            for idx in left..=right {
                if idx < 0 || (idx as usize) >= signal.len() {
                    continue;
                }
                let d = center - (idx as f64);
                let norm_pos = d / half_width;
                if norm_pos.abs() >= 1.0 {
                    continue;
                }
                let win = bessel_i0(
                    (kaiser_beta as f64) * (1.0 - norm_pos * norm_pos).max(0.0).sqrt(),
                ) * inv_i0_beta;
                let x = PI * cutoff * d;
                let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                let w = cutoff * sinc * win;
                acc += (signal[idx as usize] as f64) * w;
                w_sum += w;
            }
            unsafe {
                *dst.add(o) = if w_sum.abs() > 1e-12 { (acc / w_sum) as f32 } else { 0.0 };
            }
        }
    });
    Ok(out)
}

/// First-order high-pass preemphasis filter `y[n] = x[n] - coeff * x[n-1]`.
pub fn preemphasis(signal: &[f32], coeff: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(signal.len());
    let mut prev = 0.0f32;
    for &x in signal {
        out.push(x - coeff * prev);
        prev = x;
    }
    out
}

/// ITU-T G.711 Mu-Law companding encoder (`torchaudio.transforms.MuLawEncoding`).
pub fn mu_law_encode(signal: &[f32], quantization_channels: usize) -> Vec<u32> {
    let mu = (quantization_channels.max(2) - 1) as f32;
    let inv_ln = 1.0 / (1.0 + mu).ln();
    signal
        .iter()
        .map(|&x| {
            let xc = x.clamp(-1.0, 1.0);
            let comp = xc.signum() * (1.0 + mu * xc.abs()).ln() * inv_ln;
            (((comp + 1.0) * 0.5 * mu).round()).clamp(0.0, mu) as u32
        })
        .collect()
}

/// ITU-T G.711 Mu-Law decoder (`torchaudio.transforms.MuLawDecoding`).
pub fn mu_law_decode(codes: &[u32], quantization_channels: usize) -> Vec<f32> {
    let mu = (quantization_channels.max(2) - 1) as f32;
    codes
        .iter()
        .map(|&q| {
            let y = (q as f32) / mu * 2.0 - 1.0;
            y.signum() * ((1.0 + mu).powf(y.abs()) - 1.0) / mu
        })
        .collect()
}

/// Deterministic Philox-seeded SpecAugment (`FrequencyMasking` + `TimeMasking`) on `[n_frames, n_bins]`.
#[allow(clippy::too_many_arguments)]
pub fn spec_augment(
    spec: &[f32],
    n_frames: usize,
    n_bins: usize,
    freq_mask_param: usize,
    num_freq_masks: usize,
    time_mask_param: usize,
    num_time_masks: usize,
    mask_value: f32,
    seed: u64,
) -> Vec<f32> {
    let mut out = spec.to_vec();
    let mut sampler = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(seed, RngDomain::DROPOUT));
    let fmax = freq_mask_param.min(n_bins);
    for _ in 0..num_freq_masks {
        if fmax == 0 {
            break;
        }
        let f = sampler.next_bounded_u64((fmax + 1) as u64) as usize;
        let f0 = sampler.next_bounded_u64((n_bins - f).max(1) as u64) as usize;
        for t in 0..n_frames {
            for k in f0..(f0 + f).min(n_bins) {
                out[t * n_bins + k] = mask_value;
            }
        }
    }
    let tmax = time_mask_param.min(n_frames);
    for _ in 0..num_time_masks {
        if tmax == 0 {
            break;
        }
        let tw = sampler.next_bounded_u64((tmax + 1) as u64) as usize;
        let t0 = sampler.next_bounded_u64((n_frames - tw).max(1) as u64) as usize;
        for t in t0..(t0 + tw).min(n_frames) {
            for k in 0..n_bins {
                out[t * n_bins + k] = mask_value;
            }
        }
    }
    out
}

/// Exact RNN-Transducer (Warp-RNNT / `torchaudio.functional.rnnt_loss`) forward-backward DP & gradients.
/// Runs natively via NVRTC CUDA kernel on CUDA devices and CPU reference path.
pub fn rnnt_loss_fwd_bwd(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &[i32],
    logit_lens: &[i32],
    target_lens: &[i32],
    blank_id: i32,
) -> ComputeResult<(f32, DenseTensor)> {
    if logits.rank() != 4 {
        return Err(ComputeError::InvalidArgument("rnnt_loss_fwd_bwd: logits must be 4D [B, T, U, V]"));
    }
    let d = logits.dims();
    let (batch, t_max, u_max, vocab) = (d[0], d[1], d[2], d[3]);
    if u_max < 1 || batch == 0 || logit_lens.len() != batch || target_lens.len() != batch {
        return Err(ComputeError::InvalidArgument("rnnt_loss_fwd_bwd: batch/len mismatch"));
    }
    if targets.len() != batch * (u_max - 1) {
        return Err(ComputeError::InvalidArgument("rnnt_loss_fwd_bwd: targets length mismatch"));
    }
    if blank_id < 0 || (blank_id as usize) >= vocab {
        return Err(ComputeError::InvalidArgument("rnnt_loss_fwd_bwd: invalid blank_id"));
    }

    let i64_d = [batch as i64, t_max as i64, u_max as i64, vocab as i64];

    if is_cuda_ctx(ctx) {
        let grad = DenseTensor::zeros_f32(ctx, &i64_d)?;
        let losses_dev = DenseTensor::zeros_f32(ctx, &[batch as i64])?;
        let targets_safe: &[i32] = if targets.is_empty() { &[0i32] } else { targets };
        let d_targets = DenseTensor::from_slice::<i32>(ctx, &[targets_safe.len() as i64], targets_safe)?;
        let d_tlens = DenseTensor::from_slice::<i32>(ctx, &[batch as i64], logit_lens)?;
        let d_ulens = DenseTensor::from_slice::<i32>(ctx, &[batch as i64], target_lens)?;
        let d_alpha = DenseTensor::allocate(ctx, &[(batch * t_max * u_max) as i64], ScalarDType::F64)?;
        let d_beta = DenseTensor::allocate(ctx, &[(batch * t_max * u_max) as i64], ScalarDType::F64)?;

        let kern = ctx.get_or_compile_source(
            "synop_rnnt_fwd_bwd_f32",
            "synop_rnnt_fwd_bwd_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            AUDIO_VISION_3D_CUDA_SRC.as_bytes(),
        )?;
        let bufs: [&dyn DeviceBuffer; 8] = [
            logits.buffer(),
            d_targets.buffer(),
            d_tlens.buffer(),
            d_ulens.buffer(),
            grad.buffer(),
            losses_dev.buffer(),
            d_alpha.buffer(),
            d_beta.buffer(),
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(batch.div_ceil(32).max(1) as u32, 32),
                &bufs,
                &[
                    batch as u64,
                    t_max as u64,
                    u_max as u64,
                    vocab as u64,
                    blank_id as u64,
                ],
            ),
            &ctx.exec_ctx(),
        )?;
        let losses = losses_dev.to_vec::<f32>(ctx)?;
        let mean_loss = losses.iter().copied().sum::<f32>() / (batch as f32);
        return Ok((mean_loss, grad));
    }

    let lh = logits.to_vec::<f32>(ctx)?;
    let mut grad = vec![0.0f32; lh.len()];
    let mut total_loss = 0.0f64;
    let inv_b = 1.0 / (batch as f64);

    for b in 0..batch {
        let t_len = logit_lens[b] as usize;
        let u_len = target_lens[b] as usize;
        let u_states = u_len + 1;
        let tgt = &targets[b * (u_max - 1)..(b + 1) * (u_max - 1)];

        let mut log_probs = vec![0.0f64; t_len * u_states * vocab];
        for t in 0..t_len {
            for u in 0..u_states {
                let off = ((b * t_max + t) * u_max + u) * vocab;
                let max_v = lh[off..off + vocab].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_e: f64 = lh[off..off + vocab]
                    .iter()
                    .map(|&x| ((x - max_v) as f64).exp())
                    .sum();
                let lse = (max_v as f64) + sum_e.ln();
                let dst_off = (t * u_states + u) * vocab;
                for v in 0..vocab {
                    log_probs[dst_off + v] = (lh[off + v] as f64) - lse;
                }
            }
        }

        let neg_inf = -1e30f64;
        let mut alpha = vec![neg_inf; t_len * u_states];
        alpha[0] = 0.0;
        for t in 0..t_len {
            for u in 0..u_states {
                if t == 0 && u == 0 {
                    continue;
                }
                let mut acc = neg_inf;
                if t > 0 {
                    let lp_b = log_probs[((t - 1) * u_states + u) * vocab + (blank_id as usize)];
                    acc = log_add_exp_f64(acc, alpha[(t - 1) * u_states + u] + lp_b);
                }
                if u > 0 {
                    let y_tok = tgt[u - 1] as usize;
                    let lp_y = log_probs[(t * u_states + (u - 1)) * vocab + y_tok];
                    acc = log_add_exp_f64(acc, alpha[t * u_states + (u - 1)] + lp_y);
                }
                alpha[t * u_states + u] = acc;
            }
        }

        let term_blank_lp = log_probs[((t_len - 1) * u_states + u_len) * vocab + (blank_id as usize)];
        let log_p_total = alpha[(t_len - 1) * u_states + u_len] + term_blank_lp;
        total_loss += -log_p_total;

        let mut beta = vec![neg_inf; t_len * u_states];
        beta[(t_len - 1) * u_states + u_len] = term_blank_lp;
        for t in (0..t_len).rev() {
            for u in (0..u_states).rev() {
                if t == t_len - 1 && u == u_len {
                    continue;
                }
                let mut acc = neg_inf;
                if t + 1 < t_len {
                    let lp_b = log_probs[(t * u_states + u) * vocab + (blank_id as usize)];
                    acc = log_add_exp_f64(acc, beta[(t + 1) * u_states + u] + lp_b);
                }
                if u + 1 < u_states {
                    let y_tok = tgt[u] as usize;
                    let lp_y = log_probs[(t * u_states + u) * vocab + y_tok];
                    acc = log_add_exp_f64(acc, beta[t * u_states + (u + 1)] + lp_y);
                }
                beta[t * u_states + u] = acc;
            }
        }

        for t in 0..t_len {
            for u in 0..u_states {
                let off = ((b * t_max + t) * u_max + u) * vocab;
                let lp_off = (t * u_states + u) * vocab;
                let a_tu = alpha[t * u_states + u];
                let b_tu = beta[t * u_states + u];
                let node_occ = (a_tu + b_tu - log_p_total).exp();

                let blank_occ = if t + 1 < t_len {
                    (a_tu + log_probs[lp_off + (blank_id as usize)] + beta[(t + 1) * u_states + u] - log_p_total).exp()
                } else if t == t_len - 1 && u == u_len {
                    (a_tu + log_probs[lp_off + (blank_id as usize)] - log_p_total).exp()
                } else {
                    0.0
                };

                let (y_tok, y_occ) = if u + 1 < u_states {
                    let yt = tgt[u] as usize;
                    let occ = (a_tu + log_probs[lp_off + yt] + beta[t * u_states + (u + 1)] - log_p_total).exp();
                    (Some(yt), occ)
                } else {
                    (None, 0.0)
                };

                for v in 0..vocab {
                    let p_v = log_probs[lp_off + v].exp();
                    let mut g = node_occ * p_v;
                    if v == (blank_id as usize) {
                        g -= blank_occ;
                    }
                    if y_tok == Some(v) {
                        g -= y_occ;
                    }
                    grad[off + v] = (g * inv_b) as f32;
                }
            }
        }
    }

    Ok((
        (total_loss * inv_b) as f32,
        DenseTensor::from_f32_slice(ctx, &i64_d, &grad)?,
    ))
}

// ============================================================================
// 2B. Spectrogram Controls: Center-Padded STFT/iSTFT, Batch STFT, Phase Vocoder
//     TimeStretch, PitchShift, TimeWarping SpecAugment, and CMVN
// ============================================================================

/// Padding mode for centered STFT (`torchaudio.transforms.Spectrogram`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StftPadMode {
    Reflect,
    ConstantZero,
}

/// Full spectrogram configuration matching `torchaudio.transforms.Spectrogram`.
#[derive(Debug, Clone, Copy)]
pub struct StftConfig {
    pub n_fft: usize,
    pub hop_length: usize,
    pub window: WindowKind,
    pub center: bool,
    pub pad_mode: StftPadMode,
    pub normalized: bool,
}

impl Default for StftConfig {
    fn default() -> Self {
        Self {
            n_fft: 512,
            hop_length: 128,
            window: WindowKind::Hann,
            center: true,
            pad_mode: StftPadMode::Reflect,
            normalized: false,
        }
    }
}

fn pad_1d_signal(signal: &[f32], pad: usize, mode: StftPadMode) -> Vec<f32> {
    if pad == 0 || signal.is_empty() {
        return signal.to_vec();
    }
    let n = signal.len();
    let mut out = vec![0.0f32; n + 2 * pad];
    out[pad..pad + n].copy_from_slice(signal);
    if mode == StftPadMode::Reflect && n > 1 {
        let span = (n - 1) as isize;
        let period = 2 * span;
        let reflect_idx = |pos: isize| -> usize {
            let mut m = pos % period;
            if m < 0 {
                m += period;
            }
            if m > span {
                m = period - m;
            }
            m as usize
        };
        for i in 0..pad {
            out[i] = signal[reflect_idx(i as isize - pad as isize)];
            out[pad + n + i] = signal[reflect_idx((n + i) as isize)];
        }
    }
    out
}

/// Centered/normalized STFT (`torchaudio.functional.spectrogram` complex mode).
/// Returns `(n_frames, n_bins, complex_spec)`.
pub fn stft_ex(
    signal: &[f32],
    cfg: StftConfig,
) -> ComputeResult<(usize, usize, Vec<crate::special_domain_ops::C64>)> {
    if cfg.n_fft == 0 || cfg.hop_length == 0 {
        return Err(ComputeError::InvalidArgument("stft_ex: n_fft and hop_length must be > 0"));
    }
    let pad = if cfg.center { cfg.n_fft / 2 } else { 0 };
    let padded = pad_1d_signal(signal, pad, cfg.pad_mode);
    let (n_frames, n_bins, mut spec) = stft(&padded, cfg.n_fft, cfg.hop_length, cfg.window)?;
    if cfg.normalized {
        let inv_sqrt = 1.0 / (cfg.n_fft as f64).sqrt();
        for c in &mut spec {
            c.re *= inv_sqrt;
            c.im *= inv_sqrt;
        }
    }
    Ok((n_frames, n_bins, spec))
}

/// Inverse of [`stft_ex`] with exact center-pad trimming to `orig_len` (COLA reconstruction).
pub fn istft_ex(
    spec: &[crate::special_domain_ops::C64],
    n_frames: usize,
    cfg: StftConfig,
    orig_len: Option<usize>,
) -> ComputeResult<Vec<f32>> {
    let mut scaled: Vec<crate::special_domain_ops::C64>;
    let input = if cfg.normalized {
        let s = (cfg.n_fft as f64).sqrt();
        scaled = spec.to_vec();
        for c in &mut scaled {
            c.re *= s;
            c.im *= s;
        }
        &scaled[..]
    } else {
        spec
    };
    let mut wav = istft(input, n_frames, cfg.n_fft, cfg.hop_length, cfg.window)?;
    if cfg.center {
        let pad = cfg.n_fft / 2;
        if wav.len() > 2 * pad {
            let end = match orig_len {
                Some(l) => (pad + l).min(wav.len()),
                None => wav.len() - pad,
            };
            wav = wav[pad..end].to_vec();
        }
    } else if let Some(l) = orig_len {
        wav.truncate(l);
    }
    Ok(wav)
}

/// CPU-parallel batched STFT over `[batch, sig_len]` waveforms.
/// Returns `(n_frames, n_bins, flat_complex [batch * n_frames * n_bins])`.
pub fn stft_batch(
    signals: &[f32],
    batch: usize,
    sig_len: usize,
    cfg: StftConfig,
) -> ComputeResult<(usize, usize, Vec<crate::special_domain_ops::C64>)> {
    if batch == 0 || signals.len() != batch * sig_len {
        return Err(ComputeError::InvalidArgument("stft_batch: signals length mismatch"));
    }
    // Probe first item to determine exact `(n_frames, n_bins)`
    let (n_frames, n_bins, first) = stft_ex(&signals[..sig_len], cfg)?;
    let stride = n_frames * n_bins;
    let mut out = vec![crate::special_domain_ops::C64::default(); batch * stride];
    out[..stride].copy_from_slice(&first);
    if batch > 1 {
        let out_ptr = out.as_mut_ptr() as usize;
        parallel_for_range(batch - 1, 1, |bi0, bi1| {
            let dst = out_ptr as *mut crate::special_domain_ops::C64;
            for offset in bi0..bi1 {
                let b = offset + 1;
                if let Ok((_, _, sp)) = stft_ex(&signals[b * sig_len..(b + 1) * sig_len], cfg) {
                    unsafe {
                        core::ptr::copy_nonoverlapping(sp.as_ptr(), dst.add(b * stride), stride);
                    }
                }
            }
        });
    }
    Ok((n_frames, n_bins, out))
}

/// CPU-parallel batched iSTFT over `[batch, n_frames, n_bins]` complex spectrograms.
pub fn istft_batch(
    specs: &[crate::special_domain_ops::C64],
    batch: usize,
    n_frames: usize,
    cfg: StftConfig,
    orig_len: usize,
) -> ComputeResult<Vec<f32>> {
    let n_bins = cfg.n_fft / 2 + 1;
    let stride = n_frames * n_bins;
    if batch == 0 || specs.len() != batch * stride {
        return Err(ComputeError::InvalidArgument("istft_batch: specs length mismatch"));
    }
    let mut out = vec![0.0f32; batch * orig_len];
    let out_ptr = out.as_mut_ptr() as usize;
    parallel_for_range(batch, 1, |b0, b1| {
        let dst = out_ptr as *mut f32;
        for b in b0..b1 {
            if let Ok(wav) = istft_ex(&specs[b * stride..(b + 1) * stride], n_frames, cfg, Some(orig_len)) {
                let copy_n = wav.len().min(orig_len);
                unsafe {
                    core::ptr::copy_nonoverlapping(wav.as_ptr(), dst.add(b * orig_len), copy_n);
                }
            }
        }
    });
    Ok(out)
}

/// Phase Vocoder time-stretch (`torchaudio.functional.phase_vocoder`) on complex STFT `[n_frames, n_bins]`.
/// `rate > 1.0` speeds up (fewer frames), `rate < 1.0` slows down (more frames), while preserving pitch.
pub fn time_stretch_complex(
    spec: &[crate::special_domain_ops::C64],
    n_frames: usize,
    n_bins: usize,
    hop_length: usize,
    rate: f32,
) -> ComputeResult<(usize, Vec<crate::special_domain_ops::C64>)> {
    if n_frames < 2 || n_bins < 2 || rate <= 0.0 || !rate.is_finite() {
        return Err(ComputeError::InvalidArgument(
            "time_stretch_complex: require n_frames >= 2, n_bins >= 2, rate > 0",
        ));
    }
    if spec.len() != n_frames * n_bins {
        return Err(ComputeError::InvalidArgument("time_stretch_complex: spec length mismatch"));
    }
    let n_fft = (n_bins - 1) * 2;
    let rate64 = rate as f64;
    let out_frames = ((n_frames as f64) / rate64).ceil().max(1.0) as usize;
    let mut out = vec![crate::special_domain_ops::C64::default(); out_frames * n_bins];
    let out_ptr = out.as_mut_ptr() as usize;
    let two_pi = 2.0 * PI;

    // Parallelize across independent frequency bins `k in 0..n_bins`
    parallel_for_range(n_bins, 8, |k0, k1| {
        let dst = out_ptr as *mut crate::special_domain_ops::C64;
        for k in k0..k1 {
            let phase_advance = two_pi * (k as f64) * (hop_length as f64) / (n_fft as f64);
            let mut phase_acc = spec[k].im.atan2(spec[k].re);
            for ot in 0..out_frames {
                let t_pos = (ot as f64) * rate64;
                let t0 = (t_pos.floor() as usize).min(n_frames - 1);
                let t1 = (t0 + 1).min(n_frames - 1);
                let alpha = (t_pos - (t0 as f64)).clamp(0.0, 1.0);

                let c0 = spec[t0 * n_bins + k];
                let c1 = spec[t1 * n_bins + k];
                let m0 = (c0.re * c0.re + c0.im * c0.im).sqrt();
                let m1 = (c1.re * c1.re + c1.im * c1.im).sqrt();
                let mag = (1.0 - alpha) * m0 + alpha * m1;

                unsafe {
                    *dst.add(ot * n_bins + k) = crate::special_domain_ops::C64::new(
                        mag * phase_acc.cos(),
                        mag * phase_acc.sin(),
                    );
                }

                let p0 = c0.im.atan2(c0.re);
                let p1 = c1.im.atan2(c1.re);
                let mut dphase = (p1 - p0) - phase_advance;
                // Wrap principal phase difference into (-pi, pi]
                dphase -= two_pi * (dphase / two_pi).round();
                phase_acc += phase_advance + dphase;
            }
        }
    });
    Ok((out_frames, out))
}

/// Pitch-shifts a 1D waveform by `n_steps` semitones (e.g. `+12.0` = +1 octave) while keeping duration
/// using Phase Vocoder time-stretch + Kaiser-windowed sinc resampling.
pub fn pitch_shift_waveform(
    signal: &[f32],
    sample_rate: u32,
    n_steps: f32,
    cfg: StftConfig,
) -> ComputeResult<Vec<f32>> {
    if signal.is_empty() || n_steps.abs() < 1e-6 {
        return Ok(signal.to_vec());
    }
    let ratio = 2.0f64.powf((n_steps as f64) / 12.0);
    // Stretch time by `1 / ratio` (pitch unchanged), then resample by `1 / ratio` (shifts pitch by `ratio` & restores duration)
    let stretch_rate = (1.0 / ratio) as f32;
    let (nf, nb, spec) = stft_ex(signal, cfg)?;
    let (nf_s, spec_s) = time_stretch_complex(&spec, nf, nb, cfg.hop_length, stretch_rate)?;
    let stretched_len = ((signal.len() as f64) * ratio).round().max(1.0) as usize;
    let stretched = istft_ex(&spec_s, nf_s, cfg, Some(stretched_len))?;

    let new_freq = ((sample_rate as f64) / ratio).round().max(1.0) as u32;
    let mut shifted = resample_sinc(&stretched, sample_rate, new_freq, 8, 0.99, 14.769_656)?;
    shifted.resize(signal.len(), 0.0);
    Ok(shifted)
}

/// CPU-parallel batched SpecAugment (`[B, T, F]`) with TimeWarping + FrequencyMasking + TimeMasking.
#[allow(clippy::too_many_arguments)]
pub fn spec_augment_batch(
    specs: &[f32],
    batch: usize,
    n_frames: usize,
    n_bins: usize,
    time_warp_w: usize,
    freq_mask_param: usize,
    num_freq_masks: usize,
    time_mask_param: usize,
    num_time_masks: usize,
    mask_value: f32,
    seed: u64,
) -> ComputeResult<Vec<f32>> {
    let stride = n_frames * n_bins;
    if batch == 0 || specs.len() != batch * stride {
        return Err(ComputeError::InvalidArgument("spec_augment_batch: length mismatch"));
    }
    let mut out = vec![0.0f32; specs.len()];
    let out_ptr = out.as_mut_ptr() as usize;

    parallel_for_range(batch, 1, |b0, b1| {
        let dst = out_ptr as *mut f32;
        for b in b0..b1 {
            let sub_seed = seed.wrapping_add((b as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = PhiloxSampler::from_key(PhiloxKey::from_seed_domain(sub_seed, RngDomain::DROPOUT));
            let src_slice = &specs[b * stride..(b + 1) * stride];

            // 1. Optional TimeWarping (piecewise-linear warp of time axis around anchor t0 -> t0 + delta)
            let warped = if time_warp_w > 0 && n_frames > 2 * time_warp_w + 1 {
                let t0 = time_warp_w
                    + rng.next_bounded_u64((n_frames - 2 * time_warp_w) as u64) as usize;
                let delta = (rng.next_bounded_u64((2 * time_warp_w + 1) as u64) as isize)
                    - (time_warp_w as isize);
                let t_dst = ((t0 as isize) + delta).clamp(1, (n_frames - 2) as isize) as f32;
                let t0_f = t0 as f32;
                let max_t = (n_frames - 1) as f32;
                let mut w_buf = vec![0.0f32; stride];
                for t in 0..n_frames {
                    let tf = t as f32;
                    let src_t = if tf <= t_dst {
                        (tf / t_dst.max(1e-6)) * t0_f
                    } else {
                        t0_f + ((tf - t_dst) / (max_t - t_dst).max(1e-6)) * (max_t - t0_f)
                    }
                    .clamp(0.0, max_t);
                    let tl = src_t.floor() as usize;
                    let th = (tl + 1).min(n_frames - 1);
                    let alpha = src_t - (tl as f32);
                    for f in 0..n_bins {
                        w_buf[t * n_bins + f] = (1.0 - alpha) * src_slice[tl * n_bins + f]
                            + alpha * src_slice[th * n_bins + f];
                    }
                }
                w_buf
            } else {
                src_slice.to_vec()
            };

            // 2. Frequency & Time Masking
            let masked = spec_augment(
                &warped,
                n_frames,
                n_bins,
                freq_mask_param,
                num_freq_masks,
                time_mask_param,
                num_time_masks,
                mask_value,
                sub_seed ^ 0xA5A5_5A5A,
            );
            unsafe {
                core::ptr::copy_nonoverlapping(masked.as_ptr(), dst.add(b * stride), stride);
            }
        }
    });
    Ok(out)
}

/// Per-utterance Cepstral Mean-Variance Normalization (CMVN) on `[batch, n_frames, feat_dim]`.
/// Normalizes each feature dimension across time frames to mean `0` and unit variance (if `norm_var`).
pub fn cmvn_normalize(
    feats: &[f32],
    batch: usize,
    n_frames: usize,
    feat_dim: usize,
    norm_var: bool,
    eps: f32,
) -> ComputeResult<Vec<f32>> {
    let stride = n_frames * feat_dim;
    if batch == 0 || n_frames == 0 || feat_dim == 0 || feats.len() != batch * stride {
        return Err(ComputeError::InvalidArgument("cmvn_normalize: shape mismatch"));
    }
    let mut out = vec![0.0f32; feats.len()];
    let out_ptr = out.as_mut_ptr() as usize;
    let eps64 = eps.max(1e-12) as f64;

    parallel_for_range(batch * feat_dim, 8, |bf0, bf1| {
        let dst = out_ptr as *mut f32;
        for bf in bf0..bf1 {
            let b = bf / feat_dim;
            let f = bf % feat_dim;
            let base = b * stride;
            let mut mean = 0.0f64;
            for t in 0..n_frames {
                mean += feats[base + t * feat_dim + f] as f64;
            }
            mean /= n_frames as f64;
            let inv_std = if norm_var {
                let mut var = 0.0f64;
                for t in 0..n_frames {
                    let d = (feats[base + t * feat_dim + f] as f64) - mean;
                    var += d * d;
                }
                var /= n_frames as f64;
                1.0 / (var + eps64).sqrt()
            } else {
                1.0
            };
            for t in 0..n_frames {
                let v = (((feats[base + t * feat_dim + f] as f64) - mean) * inv_std) as f32;
                unsafe {
                    *dst.add(base + t * feat_dim + f) = v;
                }
            }
        }
    });
    Ok(out)
}

