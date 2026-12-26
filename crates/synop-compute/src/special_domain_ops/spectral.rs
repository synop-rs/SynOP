//! Spectral & audio kernels (1D/2D FFT, 2D FNO spectral conv, STFT/iSTFT, Log-Mel).

use core::f64::consts::PI;

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use super::cuda_src::SPECIAL_DOMAIN_CUDA_SRC;
use super::{is_cuda_ctx, tensor_dims, to_i64_dims};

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
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

impl core::ops::Add for C64 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}

impl core::ops::Sub for C64 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}

impl core::ops::Mul for C64 {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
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
                let v = buf[i + k + half] * w;
                buf[i + k] = u + v;
                buf[i + k + half] = u - v;
                w = w * wlen;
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
        a[k] = input[k] * chirp[k];
        b[k] = C64::new(chirp[k].re, -chirp[k].im);
    }
    for k in 1..n {
        b[m - k] = b[k];
    }
    fft_radix2_inplace(&mut a, false);
    fft_radix2_inplace(&mut b, false);
    for i in 0..m {
        a[i] = a[i] * b[i];
    }
    fft_radix2_inplace(&mut a, true);
    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        out.push((a[k] * chirp[k]).scale(scale));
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
    ensure_contiguous!(ctx, x, w_re, w_im);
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
                            out_spec[out_base + pos] + in_spec[in_base + pos] * wt;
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
    ensure_contiguous!(ctx, dy, x, w_re, w_im);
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
