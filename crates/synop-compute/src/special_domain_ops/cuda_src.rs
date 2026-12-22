//! Native CUDA NVRTC kernel sources for L1 Special-Domain Ops.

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
