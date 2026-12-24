// Audio / Speech / Tokenizer GPU Kernels (Whisper / Conformer / EnCodec / Mimi / MagViT-2):
//   - STFT Hann Framing + Power Spectrum + In-place Log-Mel
//   - Residual Vector Quantization (RVQ)
//   - Finite Scalar Quantization (FSQ)
//   - Conformer Fused GLU + Depthwise Conv1d + SiLU
//   - GPU CTC Forward Loss (log-domain DP)
//
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1a. STFT Hann-Windowed Framing: wav [B, L] -> frames [B * N_frames, n_fft] (F32)
__global__ void synop_stft_frame_hann(
    const float* __restrict__ wav,
    float* __restrict__ frames,
    unsigned long long B_sz,
    unsigned long long L,
    unsigned long long n_frames,
    unsigned long long n_fft,
    unsigned long long hop,
    unsigned long long win_len
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long total = B_sz * n_frames * n_fft;
    if (idx >= total) return;
    unsigned long long j = idx % n_fft;
    unsigned long long tmp = idx / n_fft;
    unsigned long long fi = tmp % n_frames;
    unsigned long long bi = tmp / n_frames;

    if (j >= win_len) { frames[idx] = 0.0f; return; }
    unsigned long long pos = fi * hop + j;
    float sample = (pos < L) ? wav[bi * L + pos] : 0.0f;
    float w = 0.5f * (1.0f - cosf(6.283185307179586f * (float)j / (float)win_len));
    frames[idx] = sample * w;
}

// 1b. Power Spectrum: spec_c [rows, F_bins, 2] -> power [rows, F_bins]
__global__ void synop_fft_power_spec(
    const float* __restrict__ spec_c,
    float* __restrict__ power,
    unsigned long long total_bins
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= total_bins) return;
    float re = spec_c[2ULL * idx];
    float im = spec_c[2ULL * idx + 1ULL];
    power[idx] = re * re + im * im;
}

// 1c. In-place Log-Mel clamp: x[i] = logf(fmaxf(x[i], 1e-6f))
__global__ void synop_log_mel_inplace(float* __restrict__ mel, unsigned long long total) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= total) return;
    mel[idx] = logf(fmaxf(mel[idx], 1e-6f));
}

// 2. Residual Vector Quantization (RVQ — EnCodec / Mimi / DAC)
__global__ void synop_rvq_quantize(
    const float* __restrict__ x,
    const float* __restrict__ codebooks,
    float* __restrict__ out_q,
    int* __restrict__ out_ids,
    unsigned long long N,
    unsigned long long L,
    unsigned long long C,
    unsigned long long D
) {
    unsigned long long ni = (unsigned long long)blockIdx.x;
    if (ni >= N) return;
    unsigned int lane = threadIdx.x;
    unsigned int d_dim = (unsigned int)D;

    float res[4], qacc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        res[e] = (di < d_dim) ? x[ni * D + di] : 0.0f;
        qacc[e] = 0.0f;
    }

    for (unsigned long long li = 0ULL; li < L; ++li) {
        float best_dist = 3.402823466e+38f;
        int best_c = 0;
        unsigned long long cb_base = li * C * D;

        for (unsigned long long ci = 0ULL; ci < C; ++ci) {
            float d2 = 0.0f;
            unsigned long long c_off = cb_base + ci * D;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int di = lane + (unsigned int)(e * 32);
                if (di < d_dim) {
                    float diff = res[e] - codebooks[c_off + di];
                    d2 = fmaf(diff, diff, d2);
                }
            }
            d2 = warp_reduce_sum(d2);
            d2 = __shfl_sync(0xFFFFFFFFu, d2, 0);
            if (d2 < best_dist) { best_dist = d2; best_c = (int)ci; }
        }
        if (lane == 0u) out_ids[ni * L + li] = best_c;
        unsigned long long win_off = cb_base + (unsigned long long)best_c * D;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int di = lane + (unsigned int)(e * 32);
            if (di < d_dim) {
                float cv = codebooks[win_off + di];
                res[e] -= cv;
                qacc[e] += cv;
            }
        }
    }

    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        if (di < d_dim) out_q[ni * D + di] = qacc[e];
    }
}

// 3. Finite Scalar Quantization (FSQ — MagViT-2 / Cosmos)
__global__ void synop_fsq_quantize(
    const float* __restrict__ x,
    const int* __restrict__ levels,
    float* __restrict__ out_q,
    int* __restrict__ out_idx,
    unsigned long long N,
    unsigned long long D
) {
    unsigned long long ni = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (ni >= N) return;
    int code = 0, stride = 1;
    for (unsigned long long d = 0ULL; d < D; ++d) {
        int lv = levels[d];
        float half_w = floorf((float)lv * 0.5f);
        float q_int = rintf(tanhf(x[ni * D + d]) * half_w);
        if (q_int < -half_w) q_int = -half_w;
        if (q_int > (float)(lv - 1) - half_w) q_int = (float)(lv - 1) - half_w;
        out_q[ni * D + d] = (half_w > 0.0f) ? (q_int / half_w) : 0.0f;
        code += (int)(q_int + half_w) * stride;
        stride *= lv;
    }
    out_idx[ni] = code;
}

// 4. Conformer Fused GLU + Depthwise Conv1d + SiLU
__global__ void synop_conformer_glu_dwconv_silu(
    const void* __restrict__ x_2d,
    const void* __restrict__ dw_w,
    void* __restrict__ out,
    unsigned long long B_sz,
    unsigned long long T,
    unsigned long long D,
    unsigned long long K,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= B_sz * T * D) return;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned long long d = idx % D;
    unsigned long long tmp = idx / D;
    unsigned long long t = tmp % T;
    unsigned long long bi = tmp / T;
    long long half_k = (long long)(K >> 1);

    float acc = 0.0f;
    for (unsigned long long ki = 0ULL; ki < K; ++ki) {
        long long ts = (long long)t + (long long)ki - half_k;
        if (ts >= 0 && ts < (long long)T) {
            unsigned long long base = (bi * T + (unsigned long long)ts) * (2ULL * D);
            float a = synop_load_typed(x_2d, base + d, dt);
            float g = synop_load_typed(x_2d, base + D + d, dt);
            float glu = a / (1.0f + __expf(-g));
            acc = fmaf(glu, synop_load_typed(dw_w, d * K + ki, dt), acc);
        }
    }
    synop_store_typed(out, idx, acc / (1.0f + __expf(-acc)), dt);
}

// 5. GPU CTC Forward Loss (log-domain DP, S_ext = 2*L + 1 <= 256)
__device__ __forceinline__ float synop_ctc_log_add(float x, float y) {
    if (x <= -1e29f) return y;
    if (y <= -1e29f) return x;
    float m = fmaxf(x, y);
    return m + logf(__expf(x - m) + __expf(y - m));
}

__global__ void synop_ctc_loss_fwd(
    const float* __restrict__ log_probs,
    const int* __restrict__ targets,
    const int* __restrict__ in_lens,
    const int* __restrict__ tgt_lens,
    float* __restrict__ out_losses,
    unsigned long long T_max,
    unsigned long long B_sz,
    unsigned long long V,
    unsigned long long L_max,
    unsigned long long blank_id
) {
    unsigned long long bi = (unsigned long long)blockIdx.x;
    if (bi >= B_sz) return;
    unsigned int tid = threadIdx.x;

    int T = in_lens[bi], L = tgt_lens[bi], S = 2 * L + 1;
    const float NEG_INF = -1e30f;

    __shared__ float a_prev[256];
    __shared__ float a_curr[256];
    __shared__ int ext_lbl[256];

    if (tid < (unsigned int)S) {
        ext_lbl[tid] = ((tid & 1u) == 0u) ? (int)blank_id : targets[bi * L_max + (unsigned long long)(tid >> 1)];
        a_prev[tid] = NEG_INF;
    }
    __syncthreads();
    if (tid == 0u) {
        a_prev[0] = log_probs[(0ULL * B_sz + bi) * V + (unsigned long long)ext_lbl[0]];
        if (S > 1) a_prev[1] = log_probs[(0ULL * B_sz + bi) * V + (unsigned long long)ext_lbl[1]];
    }
    __syncthreads();

    for (int t = 1; t < T; ++t) {
        if (tid < (unsigned int)S) {
            float v = a_prev[tid];
            if (tid >= 1u) v = synop_ctc_log_add(v, a_prev[tid - 1u]);
            if (tid >= 2u && ext_lbl[tid] != (int)blank_id && ext_lbl[tid] != ext_lbl[tid - 2u]) {
                v = synop_ctc_log_add(v, a_prev[tid - 2u]);
            }
            a_curr[tid] = v + log_probs[((unsigned long long)t * B_sz + bi) * V + (unsigned long long)ext_lbl[tid]];
        }
        __syncthreads();
        if (tid < (unsigned int)S) a_prev[tid] = a_curr[tid];
        __syncthreads();
    }
    if (tid == 0u) {
        float total_lp = (S > 1) ? synop_ctc_log_add(a_prev[S - 1], a_prev[S - 2]) : a_prev[0];
        out_losses[bi] = -total_lp;
    }
}

// ============================================================================
// Backward Kernels (Audio / Conformer / CTC)
// ============================================================================

// B1a. Conformer SiLU Backward: given h1 [B, T, 2D], dw_w [D, K], d_hdw [B, T, D] -> d_conv_out [B, T, D]
__global__ void synop_conformer_silu_bwd(
    const void* __restrict__ h1,
    const void* __restrict__ dw_w,
    const void* __restrict__ d_hdw,
    float* __restrict__ d_conv_out,
    unsigned long long B_sz,
    unsigned long long T,
    unsigned long long D,
    unsigned long long K,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= B_sz * T * D) return;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned long long d = idx % D;
    unsigned long long tmp = idx / D;
    unsigned long long t = tmp % T;
    unsigned long long bi = tmp / T;
    long long half_k = (long long)(K >> 1);

    float acc = 0.0f;
    for (unsigned long long ki = 0ULL; ki < K; ++ki) {
        long long ts = (long long)t + (long long)ki - half_k;
        if (ts >= 0 && ts < (long long)T) {
            unsigned long long base = (bi * T + (unsigned long long)ts) * (2ULL * D);
            float a = synop_load_typed(h1, base + d, dt);
            float g = synop_load_typed(h1, base + D + d, dt);
            float glu = a / (1.0f + __expf(-g));
            acc = fmaf(glu, synop_load_typed(dw_w, d * K + ki, dt), acc);
        }
    }
    float sig = 1.0f / (1.0f + __expf(-acc));
    float silu_grad = sig * (1.0f + acc * (1.0f - sig));
    d_conv_out[idx] = synop_load_typed(d_hdw, idx, dt) * silu_grad;
}

// B1b. Conformer DWConv1d + GLU Backward: produces d_h1 [B, T, 2D]
__global__ void synop_conformer_dw_glu_bwd_dh1(
    const void* __restrict__ h1,
    const void* __restrict__ dw_w,
    const float* __restrict__ d_conv_out,
    void* __restrict__ d_h1,
    unsigned long long B_sz,
    unsigned long long T,
    unsigned long long D,
    unsigned long long K,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= B_sz * T * D) return;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned long long d = idx % D;
    unsigned long long tmp = idx / D;
    unsigned long long t = tmp % T;
    unsigned long long bi = tmp / T;
    long long half_k = (long long)(K >> 1);

    float d_glu = 0.0f;
    for (unsigned long long ki = 0ULL; ki < K; ++ki) {
        long long to = (long long)t - (long long)ki + half_k;
        if (to >= 0 && to < (long long)T) {
            d_glu = fmaf(d_conv_out[(bi * T + (unsigned long long)to) * D + d], synop_load_typed(dw_w, d * K + ki, dt), d_glu);
        }
    }
    unsigned long long base = (bi * T + t) * (2ULL * D);
    float a = synop_load_typed(h1, base + d, dt);
    float g = synop_load_typed(h1, base + D + d, dt);
    float sig = 1.0f / (1.0f + __expf(-g));
    synop_store_typed(d_h1, base + d,     d_glu * sig, dt);
    synop_store_typed(d_h1, base + D + d, d_glu * a * sig * (1.0f - sig), dt);
}

// B1c. Conformer DWConv1d Weight Gradient: d_dw_w [D, K]
__global__ void synop_conformer_dw_bwd_dw(
    const void* __restrict__ h1,
    const float* __restrict__ d_conv_out,
    void* __restrict__ d_dw_w,
    unsigned long long B_sz,
    unsigned long long T,
    unsigned long long D,
    unsigned long long K,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= D * K) return;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned long long d = idx / K;
    unsigned long long ki = idx % K;
    long long half_k = (long long)(K >> 1);

    float acc = 0.0f;
    for (unsigned long long bi = 0ULL; bi < B_sz; ++bi) {
        for (unsigned long long t = 0ULL; t < T; ++t) {
            long long ts = (long long)t + (long long)ki - half_k;
            if (ts >= 0 && ts < (long long)T) {
                unsigned long long base = (bi * T + (unsigned long long)ts) * (2ULL * D);
                float a = synop_load_typed(h1, base + d, dt);
                float g = synop_load_typed(h1, base + D + d, dt);
                float glu = a / (1.0f + __expf(-g));
                acc = fmaf(d_conv_out[(bi * T + t) * D + d], glu, acc);
            }
        }
    }
    synop_store_typed(d_dw_w, idx, acc, dt);
}

// B2. GPU CTC Forward-Backward Loss & Gradient w.r.t. log_probs [T_max, B, V]
//     Stores alpha [B, T_max, S_max] in scratch buffer; runs backward beta DP to compute exact d_log_probs!
__global__ void synop_ctc_loss_fwd_bwd(
    const float* __restrict__ log_probs,
    const int* __restrict__ targets,
    const int* __restrict__ in_lens,
    const int* __restrict__ tgt_lens,
    float* __restrict__ alpha_buf,
    float* __restrict__ out_losses,
    float* __restrict__ d_log_probs,
    unsigned long long T_max,
    unsigned long long B_sz,
    unsigned long long V,
    unsigned long long L_max,
    unsigned long long blank_id
) {
    unsigned long long bi = (unsigned long long)blockIdx.x;
    if (bi >= B_sz) return;
    unsigned int tid = threadIdx.x;

    int T = in_lens[bi], L = tgt_lens[bi], S = 2 * L + 1;
    unsigned long long S_max = 2ULL * L_max + 1ULL;
    const float NEG_INF = -1e30f;

    __shared__ float a_prev[256];
    __shared__ float a_curr[256];
    __shared__ int ext_lbl[256];
    __shared__ float sh_total_lp;

    if (tid < (unsigned int)S) {
        ext_lbl[tid] = ((tid & 1u) == 0u) ? (int)blank_id : targets[bi * L_max + (unsigned long long)(tid >> 1)];
        a_prev[tid] = NEG_INF;
    }
    __syncthreads();
    if (tid == 0u) {
        a_prev[0] = log_probs[(0ULL * B_sz + bi) * V + (unsigned long long)ext_lbl[0]];
        if (S > 1) a_prev[1] = log_probs[(0ULL * B_sz + bi) * V + (unsigned long long)ext_lbl[1]];
    }
    __syncthreads();
    if (tid < (unsigned int)S) {
        alpha_buf[(bi * T_max + 0ULL) * S_max + (unsigned long long)tid] = a_prev[tid];
    }
    __syncthreads();

    for (int t = 1; t < T; ++t) {
        if (tid < (unsigned int)S) {
            float v = a_prev[tid];
            if (tid >= 1u) v = synop_ctc_log_add(v, a_prev[tid - 1u]);
            if (tid >= 2u && ext_lbl[tid] != (int)blank_id && ext_lbl[tid] != ext_lbl[tid - 2u]) {
                v = synop_ctc_log_add(v, a_prev[tid - 2u]);
            }
            float lp = log_probs[((unsigned long long)t * B_sz + bi) * V + (unsigned long long)ext_lbl[tid]];
            a_curr[tid] = v + lp;
            alpha_buf[(bi * T_max + (unsigned long long)t) * S_max + (unsigned long long)tid] = a_curr[tid];
        }
        __syncthreads();
        if (tid < (unsigned int)S) a_prev[tid] = a_curr[tid];
        __syncthreads();
    }

    if (tid == 0u) {
        float total_lp = (S > 1) ? synop_ctc_log_add(a_prev[S - 1], a_prev[S - 2]) : a_prev[0];
        sh_total_lp = total_lp;
        out_losses[bi] = -total_lp;
    }
    __syncthreads();
    float total_lp = sh_total_lp;

    // Backward pass: b_next holds beta(t+1, s) WITHOUT emission at t+1 (i.e. already includes log_probs[t+1])
    if (tid < (unsigned int)S) {
        a_prev[tid] = (tid == (unsigned int)(S - 1) || (S > 1 && tid == (unsigned int)(S - 2))) ? 0.0f : NEG_INF;
    }
    __syncthreads();

    for (int t = T - 1; t >= 0; --t) {
        // Initialize d_log_probs[t, bi, v] = exp(log_probs[t, bi, v])
        for (unsigned long long v = tid; v < V; v += 256ULL) {
            unsigned long long off = ((unsigned long long)t * B_sz + bi) * V + v;
            d_log_probs[off] = __expf(log_probs[off]);
        }
        __syncthreads();

        // Subtract posterior prob for each active state s
        if (tid < (unsigned int)S) {
            float ab = alpha_buf[(bi * T_max + (unsigned long long)t) * S_max + (unsigned long long)tid] + a_prev[tid];
            if (ab > -1e25f) {
                float post = __expf(ab - total_lp);
                unsigned long long off = ((unsigned long long)t * B_sz + bi) * V + (unsigned long long)ext_lbl[tid];
                atomicAdd(&d_log_probs[off], -post);
            }
        }
        __syncthreads();

        if (t > 0) {
            if (tid < (unsigned int)S) {
                float b_emit = a_prev[tid] + log_probs[((unsigned long long)t * B_sz + bi) * V + (unsigned long long)ext_lbl[tid]];
                a_curr[tid] = b_emit;
            }
            __syncthreads();
            if (tid < (unsigned int)S) {
                float v = a_curr[tid];
                if ((int)tid + 1 < S) v = synop_ctc_log_add(v, a_curr[tid + 1u]);
                if ((int)tid + 2 < S && ext_lbl[tid] != ext_lbl[tid + 2u]) {
                    v = synop_ctc_log_add(v, a_curr[tid + 2u]);
                }
                a_prev[tid] = v;
            }
            __syncthreads();
        }
    }
}

} // extern "C"
