//! CPU SpectralConv1d (FNO), selective SSM scan, and FP64 log-space CTC loss kernels.

use synop_hal::CpuDevice;

use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

// ============================================================================
// 4. SpectralConv1d (Fourier Neural Operator — O(L log L) Radix-2 FFT + Direct Fallback)
// ============================================================================

#[inline]
fn rfft_mode_scale(k: usize, len: usize) -> f64 {
    if k == 0 || (len % 2 == 0 && k == len / 2) {
        1.0
    } else {
        2.0
    }
}

/// Exact iterative Radix-2 Cooley-Tukey `O(N log N)` Complex FFT (`inverse == false` -> exp(-i 2pi k t / N),
/// `inverse == true` -> unnormalized exp(+i 2pi k t / N)). Requires `re.len() == im.len()` power of two.
fn radix2_fft_inplace(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * core::f64::consts::PI / (len as f64);
        let (wlen_r, wlen_i) = (ang.cos(), ang.sin());
        let mut i = 0usize;
        while i < n {
            let (mut wr, mut wi) = (1.0f64, 0.0f64);
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
}

pub fn cpu_spectral_conv1d_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w_real.dims();
    let (b, c_in, len) = (xd[0], xd[1], xd[2]);
    let (c_out, modes) = (wd[0], wd[2]);
    let xs = x.as_host_f32()?;
    let wr = w_real.as_host_f32()?;
    let wi = w_imag.as_host_f32()?;
    let ys = out.as_host_f32_mut()?;
    let two_pi_over_l = 2.0 * core::f64::consts::PI / (len as f64);
    let use_fft = len.is_power_of_two() && len >= 4;
    let out_b_len = c_out * len;

    cpu.pool()
        .parallel_for_chunks_mut(&mut ys[..b * out_b_len], out_b_len, 1, |bi, y_batch| {
            let mut xr = vec![0.0f64; c_in * modes];
            let mut xi = vec![0.0f64; c_in * modes];
            let mut yr = vec![0.0f64; c_out * modes];
            let mut yi = vec![0.0f64; c_out * modes];
            let mut fft_r = if use_fft { vec![0.0f64; len] } else { Vec::new() };
            let mut fft_i = if use_fft { vec![0.0f64; len] } else { Vec::new() };

            // 1. O(L log L) Radix-2 FFT (or direct DFT for non-power-of-two L)
            for ic in 0..c_in {
                let x_row = &xs[(bi * c_in + ic) * len..(bi * c_in + ic + 1) * len];
                if use_fft {
                    for t in 0..len {
                        fft_r[t] = x_row[t] as f64;
                        fft_i[t] = 0.0;
                    }
                    radix2_fft_inplace(&mut fft_r, &mut fft_i, false);
                    for k in 0..modes {
                        xr[ic * modes + k] = fft_r[k];
                        xi[ic * modes + k] = fft_i[k];
                    }
                } else {
                    for k in 0..modes {
                        let (mut sr, mut si) = (0.0f64, 0.0f64);
                        for (t, &xv_f32) in x_row[..len].iter().enumerate() {
                            let ang = two_pi_over_l * (k as f64) * (t as f64);
                            let xv = xv_f32 as f64;
                            sr += xv * ang.cos();
                            si -= xv * ang.sin();
                        }
                        xr[ic * modes + k] = sr;
                        xi[ic * modes + k] = si;
                    }
                }
            }
            // 2. Complex spectral multiplication
            for oc in 0..c_out {
                for k in 0..modes {
                    let (mut ar, mut ai) = (0.0f64, 0.0f64);
                    for ic in 0..c_in {
                        let w_idx = (oc * c_in + ic) * modes + k;
                        let r = xr[ic * modes + k];
                        let im = xi[ic * modes + k];
                        let wrv = wr[w_idx] as f64;
                        let wiv = wi[w_idx] as f64;
                        ar += r * wrv - im * wiv;
                        ai += r * wiv + im * wrv;
                    }
                    yr[oc * modes + k] = ar;
                    yi[oc * modes + k] = ai;
                }
            }
            // 3. O(L log L) Hermitian IFFT back to real signal
            let inv_l = 1.0 / (len as f64);
            for oc in 0..c_out {
                let y_oc = &mut y_batch[oc * len..(oc + 1) * len];
                if use_fft {
                    fft_r.fill(0.0);
                    fft_i.fill(0.0);
                    for k in 0..modes {
                        let ck = rfft_mode_scale(k, len);
                        fft_r[k] = yr[oc * modes + k] * ck;
                        fft_i[k] = yi[oc * modes + k] * ck;
                    }
                    radix2_fft_inplace(&mut fft_r, &mut fft_i, true);
                    for t in 0..len {
                        y_oc[t] = (fft_r[t] * inv_l) as f32;
                    }
                } else {
                    for (t, y_slot) in y_oc[..len].iter_mut().enumerate() {
                        let mut acc = 0.0f64;
                        for k in 0..modes {
                            let ang = two_pi_over_l * (k as f64) * (t as f64);
                            let ck = rfft_mode_scale(k, len);
                            acc += ck
                                * (yr[oc * modes + k] * ang.cos() - yi[oc * modes + k] * ang.sin());
                        }
                        *y_slot = (acc * inv_l) as f32;
                    }
                }
            }
        });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_spectral_conv1d_bwd_f32(
    _cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
    dx: &mut DenseTensor,
    dw_real: &mut DenseTensor,
    dw_imag: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w_real.dims();
    let (b, c_in, len) = (xd[0], xd[1], xd[2]);
    let (c_out, modes) = (wd[0], wd[2]);

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let wr = w_real.as_host_f32()?;
    let wi = w_imag.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dwr = dw_real.as_host_f32_mut()?;
    let dwi = dw_imag.as_host_f32_mut()?;
    dwr.fill(0.0);
    dwi.fill(0.0);

    let two_pi_over_l = 2.0 * core::f64::consts::PI / (len as f64);
    let inv_l = 1.0 / (len as f64);
    let use_fft = len.is_power_of_two() && len >= 4;

    let mut xr = vec![0.0f64; c_in * modes];
    let mut xi = vec![0.0f64; c_in * modes];
    let mut dyr = vec![0.0f64; c_out * modes];
    let mut dyi = vec![0.0f64; c_out * modes];
    let mut dxr = vec![0.0f64; c_in * modes];
    let mut dxi = vec![0.0f64; c_in * modes];
    let mut fft_r = if use_fft { vec![0.0f64; len] } else { Vec::new() };
    let mut fft_i = if use_fft { vec![0.0f64; len] } else { Vec::new() };

    for bi in 0..b {
        for ic in 0..c_in {
            let x_row = &xs[(bi * c_in + ic) * len..(bi * c_in + ic + 1) * len];
            if use_fft {
                for t in 0..len {
                    fft_r[t] = x_row[t] as f64;
                    fft_i[t] = 0.0;
                }
                radix2_fft_inplace(&mut fft_r, &mut fft_i, false);
                for k in 0..modes {
                    xr[ic * modes + k] = fft_r[k];
                    xi[ic * modes + k] = fft_i[k];
                }
            } else {
                for k in 0..modes {
                    let (mut sr, mut si) = (0.0f64, 0.0f64);
                    for (t, &xv_f32) in x_row[..len].iter().enumerate() {
                        let ang = two_pi_over_l * (k as f64) * (t as f64);
                        let xv = xv_f32 as f64;
                        sr += xv * ang.cos();
                        si -= xv * ang.sin();
                    }
                    xr[ic * modes + k] = sr;
                    xi[ic * modes + k] = si;
                }
            }
        }
        for oc in 0..c_out {
            let dy_row = &dys[(bi * c_out + oc) * len..(bi * c_out + oc + 1) * len];
            if use_fft {
                for t in 0..len {
                    fft_r[t] = dy_row[t] as f64;
                    fft_i[t] = 0.0;
                }
                radix2_fft_inplace(&mut fft_r, &mut fft_i, false);
                for k in 0..modes {
                    let ck = rfft_mode_scale(k, len) * inv_l;
                    dyr[oc * modes + k] = fft_r[k] * ck;
                    dyi[oc * modes + k] = fft_i[k] * ck;
                }
            } else {
                for k in 0..modes {
                    let ck = rfft_mode_scale(k, len) * inv_l;
                    let (mut sr, mut si) = (0.0f64, 0.0f64);
                    for (t, &gv_f32) in dy_row[..len].iter().enumerate() {
                        let ang = two_pi_over_l * (k as f64) * (t as f64);
                        let gv = gv_f32 as f64;
                        sr += gv * ang.cos();
                        si -= gv * ang.sin();
                    }
                    dyr[oc * modes + k] = sr * ck;
                    dyi[oc * modes + k] = si * ck;
                }
            }
        }
        dxr.fill(0.0);
        dxi.fill(0.0);
        for oc in 0..c_out {
            for ic in 0..c_in {
                for k in 0..modes {
                    let w_idx = (oc * c_in + ic) * modes + k;
                    let gr = dyr[oc * modes + k];
                    let gi = dyi[oc * modes + k];
                    let r = xr[ic * modes + k];
                    let im = xi[ic * modes + k];
                    dwr[w_idx] += (gr * r + gi * im) as f32;
                    dwi[w_idx] += (-gr * im + gi * r) as f32;
                    let wrv = wr[w_idx] as f64;
                    let wiv = wi[w_idx] as f64;
                    dxr[ic * modes + k] += gr * wrv + gi * wiv;
                    dxi[ic * modes + k] += -gr * wiv + gi * wrv;
                }
            }
        }
        for ic in 0..c_in {
            let dx_base = (bi * c_in + ic) * len;
            if use_fft {
                fft_r.fill(0.0);
                fft_i.fill(0.0);
                for k in 0..modes {
                    fft_r[k] = dxr[ic * modes + k];
                    fft_i[k] = dxi[ic * modes + k];
                }
                radix2_fft_inplace(&mut fft_r, &mut fft_i, true);
                for t in 0..len {
                    dxs[dx_base + t] = fft_r[t] as f32;
                }
            } else {
                for t in 0..len {
                    let mut acc = 0.0f64;
                    for k in 0..modes {
                        let ang = two_pi_over_l * (k as f64) * (t as f64);
                        acc += dxr[ic * modes + k] * ang.cos() - dxi[ic * modes + k] * ang.sin();
                    }
                    dxs[dx_base + t] = acc as f32;
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 5. Selective State Space Scan (`SsmScan`: Mamba2-style Recurrence Forward + Reverse Adjoint)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn cpu_ssm_scan_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
    y_out: &mut DenseTensor,
    h_states: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (b, t_len, d) = (xd[0], xd[1], xd[2]);
    let n_state = b_in.dims()[2];

    let xs = x.as_host_f32()?;
    let as_ = a.as_host_f32()?;
    let bs = b_in.as_host_f32()?;
    let cs = c_out.as_host_f32()?;
    let ys = y_out.as_host_f32_mut()?;
    let hs = h_states.as_host_f32_mut()?;
    let y_b_len = t_len * d;
    let h_b_len = t_len * d * n_state;

    cpu.pool().parallel_for_2_chunks_mut(
        &mut ys[..b * y_b_len],
        y_b_len,
        &mut hs[..b * h_b_len],
        h_b_len,
        1,
        |bi, y_b, h_b| {
            let mut h = vec![0.0f32; n_state];
            for di in 0..d {
                h.fill(0.0);
                for t in 0..t_len {
                    let local_td = t * d + di;
                    let x_idx = bi * y_b_len + local_td;
                    let xv = xs[x_idx];
                    let av = as_[x_idx];
                    let bc_base = (bi * t_len + t) * n_state;
                    let h_local = local_td * n_state;
                    let mut yv = 0.0f32;
                    for n in 0..n_state {
                        let hn = av * h[n] + bs[bc_base + n] * xv;
                        h[n] = hn;
                        h_b[h_local + n] = hn;
                        yv += cs[bc_base + n] * hn;
                    }
                    y_b[local_td] = yv;
                }
            }
        },
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cpu_ssm_scan_bwd_f32(
    _cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
    h_states: &DenseTensor,
    dx: &mut DenseTensor,
    da: &mut DenseTensor,
    db: &mut DenseTensor,
    dc: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (b, t_len, d) = (xd[0], xd[1], xd[2]);
    let n_state = b_in.dims()[2];

    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let as_ = a.as_host_f32()?;
    let bs = b_in.as_host_f32()?;
    let cs = c_out.as_host_f32()?;
    let hs = h_states.as_host_f32()?;

    let dxs = dx.as_host_f32_mut()?;
    let das = da.as_host_f32_mut()?;
    let dbs = db.as_host_f32_mut()?;
    let dcs = dc.as_host_f32_mut()?;
    dbs.fill(0.0);
    dcs.fill(0.0);

    let mut dh_next = vec![0.0f32; n_state];
    for bi in 0..b {
        for di in 0..d {
            dh_next.fill(0.0);
            for t in (0..t_len).rev() {
                let x_idx = (bi * t_len + t) * d + di;
                let go = dys[x_idx];
                let xv = xs[x_idx];
                let av = as_[x_idx];
                let bc_base = (bi * t_len + t) * n_state;
                let h_base = ((bi * t_len + t) * d + di) * n_state;

                let mut dx_acc = 0.0f32;
                let mut da_acc = 0.0f32;
                for n in 0..n_state {
                    let hn = hs[h_base + n];
                    let h_prev = if t > 0 {
                        hs[((bi * t_len + (t - 1)) * d + di) * n_state + n]
                    } else {
                        0.0
                    };
                    dcs[bc_base + n] += go * hn;
                    let dh = dh_next[n] + go * cs[bc_base + n];
                    dbs[bc_base + n] += dh * xv;
                    dx_acc += dh * bs[bc_base + n];
                    da_acc += dh * h_prev;
                    dh_next[n] = dh * av;
                }
                dxs[x_idx] = dx_acc;
                das[x_idx] = da_acc;
            }
        }
    }
    Ok(())
}

// ============================================================================
// 6. CTC Loss (Exact FP64 Log-Space Forward-Backward DP — Zero cuDNN/warp-ctc)
// ============================================================================

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Computes exact CTC loss + gradient w.r.t. unnormalized `logits[T, B, V]` on host slices.
pub fn compute_ctc_loss_host(
    logits: &[f32],
    t_len: usize,
    batch: usize,
    vocab: usize,
    targets: &[Vec<u32>],
    blank: u32,
) -> ComputeResult<(f32, Vec<f32>)> {
    if targets.len() != batch {
        return Err(ComputeError::InvalidArgument("CTC targets batch mismatch"));
    }
    let mut dlogits = vec![0.0f32; t_len * batch * vocab];
    let mut total_loss = 0.0f64;

    for (bi, tgt) in targets.iter().enumerate() {
        let l = tgt.len();
        let sp = 2 * l + 1;
        let mut ext = vec![blank as usize; sp];
        for (i, &tok) in tgt.iter().enumerate() {
            ext[2 * i + 1] = tok as usize;
        }

        // Compute log_softmax & softmax per timestep t
        let mut log_p = vec![0.0f64; t_len * vocab];
        let mut probs = vec![0.0f64; t_len * vocab];
        for t in 0..t_len {
            let base = (t * batch + bi) * vocab;
            let mut mx = f64::NEG_INFINITY;
            for v in 0..vocab {
                mx = mx.max(logits[base + v] as f64);
            }
            let mut sum_e = 0.0f64;
            for v in 0..vocab {
                sum_e += ((logits[base + v] as f64) - mx).exp();
            }
            let lse = mx + sum_e.ln();
            for v in 0..vocab {
                let lp = (logits[base + v] as f64) - lse;
                log_p[t * vocab + v] = lp;
                probs[t * vocab + v] = lp.exp();
            }
        }

        // Forward alpha[T, S']
        let mut alpha = vec![f64::NEG_INFINITY; t_len * sp];
        alpha[0] = log_p[ext[0]];
        if sp > 1 {
            alpha[1] = log_p[ext[1]];
        }
        for t in 1..t_len {
            for s in 0..sp {
                let mut acc = alpha[(t - 1) * sp + s];
                if s >= 1 {
                    acc = log_add_exp(acc, alpha[(t - 1) * sp + (s - 1)]);
                }
                if s >= 2 && ext[s] != blank as usize && ext[s] != ext[s - 2] {
                    acc = log_add_exp(acc, alpha[(t - 1) * sp + (s - 2)]);
                }
                alpha[t * sp + s] = acc + log_p[t * vocab + ext[s]];
            }
        }
        let log_lik = if sp > 1 {
            log_add_exp(alpha[(t_len - 1) * sp + (sp - 1)], alpha[(t_len - 1) * sp + (sp - 2)])
        } else {
            alpha[(t_len - 1) * sp]
        };

        // Backward beta[T, S'] (exclusive of emission at t)
        let mut beta = vec![f64::NEG_INFINITY; t_len * sp];
        beta[(t_len - 1) * sp + (sp - 1)] = 0.0;
        if sp > 1 {
            beta[(t_len - 1) * sp + (sp - 2)] = 0.0;
        }
        for t in (0..t_len - 1).rev() {
            for s in 0..sp {
                let mut acc = beta[(t + 1) * sp + s] + log_p[(t + 1) * vocab + ext[s]];
                if s + 1 < sp {
                    acc = log_add_exp(
                        acc,
                        beta[(t + 1) * sp + (s + 1)] + log_p[(t + 1) * vocab + ext[s + 1]],
                    );
                }
                if s + 2 < sp && ext[s + 2] != blank as usize && ext[s + 2] != ext[s] {
                    acc = log_add_exp(
                        acc,
                        beta[(t + 1) * sp + (s + 2)] + log_p[(t + 1) * vocab + ext[s + 2]],
                    );
                }
                beta[t * sp + s] = acc;
            }
        }

        let norm = (batch as f64) * (l.max(1) as f64);
        total_loss += -log_lik / norm;

        // Exact gradient: dlogits[t, bi, v] = (prob[t, v] - sum_{s: ext[s]==v} exp(alpha+beta-log_lik)) / norm
        let mut post = vec![0.0f64; vocab];
        for t in 0..t_len {
            post.fill(0.0);
            for s in 0..sp {
                let ab = alpha[t * sp + s] + beta[t * sp + s];
                if ab.is_finite() && log_lik.is_finite() {
                    post[ext[s]] += (ab - log_lik).exp();
                }
            }
            let base = (t * batch + bi) * vocab;
            for v in 0..vocab {
                dlogits[base + v] = ((probs[t * vocab + v] - post[v]) / norm) as f32;
            }
        }
    }

    Ok((total_loss as f32, dlogits))
}
