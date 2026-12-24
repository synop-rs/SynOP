// Classical & Next-Gen SSM Family + FlexAttention CUDA Kernels:
//   1. `synop_mamba1_s6_fwd`: Mamba-1 (S6) Selective Scan with optional SiLU gate fusion
//   2. `synop_mamba3_fwd`:    Mamba-3 (ICLR 2026) Exponential-Trapezoidal + Complex RoPE State + MIMO
//   3. `synop_s4_kernel_gen`: S4 diagonal complex SSM impulse-response kernel K[H, T] (paired with cuFFT)
//   4. `synop_lmu_fwd`:       Legendre Memory Unit (LMU) recurrent memory kernel (A_bar, B_bar)
//   5. `synop_flex_score_mod_softmax`: FlexAttention fused score_mod (Causal, SlidingWindow, ALiBi,
//      Softcap, DocumentMask, BlockMask) + 1-pass register softmax -> BF16/F16/F32 P for cuBLASLt!
//
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1. Mamba-1 (S6) Selective Scan Forward
// Shapes:
//   u: [B, T, D], dt: [B, T, D], A: [D, N] (F32), B_in: [B, T, N], C_in: [B, T, N]
//   D_skip: [D] (F32, optional), z: [B, T, D] (optional SiLU gate), out: [B, T, D]
// Grid: (B, ceil(D / 128)), Block: 128 — state h[N] lives 100% in registers (N <= 64)!
__global__ void synop_mamba1_s6_fwd(
    const void* __restrict__ u,
    const void* __restrict__ dt_in,
    const float* __restrict__ A_mat,
    const void* __restrict__ B_in,
    const void* __restrict__ C_in,
    const float* __restrict__ D_skip,
    const void* __restrict__ z_gate,
    void* __restrict__ out,
    unsigned long long B_sz,
    unsigned long long T,
    unsigned long long D,
    unsigned long long N,
    unsigned long long has_d,
    unsigned long long has_z,
    unsigned long long dt_u64
) {
    unsigned long long bi = (unsigned long long)blockIdx.x;
    unsigned long long di = (unsigned long long)blockIdx.y * 128ULL + (unsigned long long)threadIdx.x;
    if (bi >= B_sz) return;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned int n_dim = (unsigned int)N;

    __shared__ float sm_b[64];
    __shared__ float sm_c[64];

    float a_reg[64];
    float h_reg[64];
    float d_val = (has_d && di < D) ? D_skip[di] : 0.0f;
    if (di < D) {
        #pragma unroll 4
        for (unsigned int i = 0; i < n_dim; ++i) {
            a_reg[i] = A_mat[di * N + i];
            h_reg[i] = 0.0f;
        }
    }

    for (unsigned long long t = 0ULL; t < T; ++t) {
        unsigned long long bc_off = (bi * T + t) * N;
        if (threadIdx.x < n_dim) {
            sm_b[threadIdx.x] = synop_load_typed(B_in, bc_off + threadIdx.x, dt);
            sm_c[threadIdx.x] = synop_load_typed(C_in, bc_off + threadIdx.x, dt);
        }
        __syncthreads();

        if (di < D) {
            unsigned long long u_off = (bi * T + t) * D + di;
            float u_val  = synop_load_typed(u, u_off, dt);
            float dt_val = synop_load_typed(dt_in, u_off, dt);
            float dtu    = dt_val * u_val;
            float y = has_d ? (d_val * u_val) : 0.0f;
            #pragma unroll 4
            for (unsigned int i = 0; i < n_dim; ++i) {
                float decay = __expf(dt_val * a_reg[i]);
                float hv = fmaf(sm_b[i], dtu, h_reg[i] * decay);
                h_reg[i] = hv;
                y = fmaf(sm_c[i], hv, y);
            }
            if (has_z) {
                float zv = synop_load_typed(z_gate, u_off, dt);
                y *= zv / (1.0f + __expf(-zv));
            }
            synop_store_typed(out, u_off, y, dt);
        }
        __syncthreads();
    }
}

// 2. Mamba-3 (ICLR 2026): Exponential-Trapezoidal + Complex RoPE State + MIMO Forward
// Shapes:
//   X: [B, H, T, P, R], dt: [B, H, T], A: [H] (F32)
//   B_in: [B, G, T, N, R], C_in: [B, G, T, N, R] (N must be even for RoPE complex pairs!)
//   theta: [B, H, T, N/2] (rotation angles per complex pair)
//   beta_trap: [B, H, T], gamma_trap: [B, H, T] (trapezoidal weights)
//   D_skip: [H] (F32, optional), init_state: [B, H, N, P] (F32, optional)
//   O: [B, H, T, P, R], final_state: [B, H, N, P] (F32)
// Grid: (B * H, P), Block: 32 — 1 warp per (bh, p), N <= 128 (64 complex pairs, 2 pairs/lane)!
__global__ void synop_mamba3_fwd(
    const void* __restrict__ X,
    const void* __restrict__ dt_in,
    const float* __restrict__ A_vec,
    const void* __restrict__ B_in,
    const void* __restrict__ C_in,
    const void* __restrict__ theta,
    const void* __restrict__ beta_trap,
    const void* __restrict__ gamma_trap,
    const float* __restrict__ D_vec,
    const float* __restrict__ init_state,
    void* __restrict__ O,
    float* __restrict__ final_state,
    unsigned long long B_sz,
    unsigned long long H,
    unsigned long long G,
    unsigned long long T,
    unsigned long long P,
    unsigned long long N,
    unsigned long long R,
    unsigned long long has_d,
    unsigned long long has_init,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    unsigned long long p_idx = (unsigned long long)blockIdx.y;
    if (bh >= B_sz * H || p_idx >= P) return;
    unsigned long long b_idx = bh / H;
    unsigned long long h_idx = bh % H;
    unsigned long long g_idx = h_idx / (H / G);
    unsigned int lane = threadIdx.x;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned int half_n = (unsigned int)(N >> 1);
    unsigned int r_dim = (unsigned int)R;

    float a_h = A_vec[h_idx];
    float d_h = has_d ? D_vec[h_idx] : 0.0f;

    // Up to 2 complex pairs per lane (64 pairs = N=128) purely in registers!
    float sr[2], si[2];
    float prev_bx_r[2], prev_bx_i[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        sr[e] = 0.0f; si[e] = 0.0f;
        prev_bx_r[e] = 0.0f; prev_bx_i[e] = 0.0f;
    }

    unsigned long long state_base = bh * N * P;
    if (has_init) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            unsigned int pair = lane + (unsigned int)(e * 32);
            if (pair < half_n) {
                sr[e] = init_state[state_base + (unsigned long long)(2u * pair) * P + p_idx];
                si[e] = init_state[state_base + (unsigned long long)(2u * pair + 1u) * P + p_idx];
            }
        }
    }

    for (unsigned long long t = 0ULL; t < T; ++t) {
        float dt_val = synop_load_typed(dt_in, bh * T + t, dt);
        float alpha  = __expf(dt_val * a_h);
        float beta_t = synop_load_typed(beta_trap, bh * T + t, dt);
        float gamma_t = synop_load_typed(gamma_trap, bh * T + t, dt);

        unsigned long long x_base = ((bh * T + t) * P + p_idx) * R;
        unsigned long long bc_base = ((b_idx * G + g_idx) * T + t) * N * R;
        unsigned long long th_base = (bh * T + t) * (N >> 1);

        // Compute current MIMO input projection cur_bx[n] = sum_r B[t, n, r] * x[t, p, r]
        float cur_bx_r[2] = {0.0f, 0.0f};
        float cur_bx_i[2] = {0.0f, 0.0f};
        for (unsigned int r = 0u; r < r_dim; ++r) {
            float xr = synop_load_typed(X, x_base + r, dt);
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                unsigned int pair = lane + (unsigned int)(e * 32);
                if (pair < half_n) {
                    float br = synop_load_typed(B_in, bc_base + (unsigned long long)(2u * pair) * R + r, dt);
                    float bi_v = synop_load_typed(B_in, bc_base + (unsigned long long)(2u * pair + 1u) * R + r, dt);
                    cur_bx_r[e] = fmaf(br, xr, cur_bx_r[e]);
                    cur_bx_i[e] = fmaf(bi_v, xr, cur_bx_i[e]);
                }
            }
        }

        // Exponential-Trapezoidal + Complex RoPE rotation update:
        // h_t = alpha_t * Rot(theta_t) * h_{t-1} + beta_t * (B_{t-1} x_{t-1}) + gamma_t * (B_t x_t)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            unsigned int pair = lane + (unsigned int)(e * 32);
            if (pair < half_n) {
                float ang = synop_load_typed(theta, th_base + pair, dt);
                float c_ang, s_ang;
                __sincosf(ang, &s_ang, &c_ang);
                float rot_r = alpha * (c_ang * sr[e] - s_ang * si[e]);
                float rot_i = alpha * (s_ang * sr[e] + c_ang * si[e]);
                sr[e] = fmaf(gamma_t, cur_bx_r[e], fmaf(beta_t, prev_bx_r[e], rot_r));
                si[e] = fmaf(gamma_t, cur_bx_i[e], fmaf(beta_t, prev_bx_i[e], rot_i));
                prev_bx_r[e] = cur_bx_r[e];
                prev_bx_i[e] = cur_bx_i[e];
            }
        }

        // MIMO Readout: O[t, p, r] = sum_n C[t, n, r] * h_t[n, p] + D_h * X[t, p, r]
        for (unsigned int r = 0u; r < r_dim; ++r) {
            float y = 0.0f;
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                unsigned int pair = lane + (unsigned int)(e * 32);
                if (pair < half_n) {
                    float cr = synop_load_typed(C_in, bc_base + (unsigned long long)(2u * pair) * R + r, dt);
                    float ci = synop_load_typed(C_in, bc_base + (unsigned long long)(2u * pair + 1u) * R + r, dt);
                    y = fmaf(cr, sr[e], fmaf(ci, si[e], y));
                }
            }
            y = warp_reduce_sum(y);
            if (lane == 0u) {
                if (has_d) y = fmaf(d_h, synop_load_typed(X, x_base + r, dt), y);
                synop_store_typed(O, x_base + r, y, dt);
            }
        }
    }

    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        unsigned int pair = lane + (unsigned int)(e * 32);
        if (pair < half_n) {
            final_state[state_base + (unsigned long long)(2u * pair) * P + p_idx] = sr[e];
            final_state[state_base + (unsigned long long)(2u * pair + 1u) * P + p_idx] = si[e];
        }
    }
}

// 3. S4 Diagonal Complex SSM Impulse-Response Kernel Generator:
//    K[h, t] = Re( sum_{n=0}^{N-1} C_bar[h,n] * exp(t * dt[h] * A[h,n]) )
//    Paired with cuFFT rfft/irfft for O(T log T) global convolution!
// Grid: (H, ceil(T / 256)), Block: 256
__global__ void synop_s4_kernel_gen(
    const float* __restrict__ a_re,
    const float* __restrict__ a_im,
    const float* __restrict__ c_re,
    const float* __restrict__ c_im,
    const float* __restrict__ dt_vec,
    float* __restrict__ k_out,
    unsigned long long H,
    unsigned long long N,
    unsigned long long T
) {
    unsigned long long hi = (unsigned long long)blockIdx.x;
    unsigned long long ti = (unsigned long long)blockIdx.y * 256ULL + (unsigned long long)threadIdx.x;
    if (hi >= H || ti >= T) return;

    float dt_h = dt_vec[hi];
    float tf = (float)ti * dt_h;
    float sum = 0.0f;
    unsigned long long base = hi * N;
    for (unsigned long long n = 0ULL; n < N; ++n) {
        float ar = a_re[base + n];
        float ai = a_im[base + n];
        float cr = c_re[base + n];
        float ci = c_im[base + n];
        float mag = __expf(tf * ar);
        float c_th, s_th;
        __sincosf(tf * ai, &s_th, &c_th);
        // Re((cr + i*ci) * mag * (c_th + i*s_th)) = mag * (cr*c_th - ci*s_th)
        sum = fmaf(mag, cr * c_th - ci * s_th, sum);
    }
    k_out[hi * T + ti] = sum;
}

// 3b. S4 Spectral Pointwise Complex Multiply: Y_fft[b, h, f] = U_fft[b, h, f] * K_fft[h, f]
// Inputs are interleaved complex f32 pairs [..., F, 2]
__global__ void synop_s4_spectral_mul(
    const float* __restrict__ u_fft,
    const float* __restrict__ k_fft,
    float* __restrict__ y_fft,
    unsigned long long B_sz,
    unsigned long long H,
    unsigned long long F_bins
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long total = B_sz * H * F_bins;
    if (idx >= total) return;
    unsigned long long hf = idx % (H * F_bins);
    float ur = u_fft[2ULL * idx];
    float ui = u_fft[2ULL * idx + 1ULL];
    float kr = k_fft[2ULL * hf];
    float ki = k_fft[2ULL * hf + 1ULL];
    y_fft[2ULL * idx]      = ur * kr - ui * ki;
    y_fft[2ULL * idx + 1ULL] = ur * ki + ui * kr;
}

__global__ void synop_s4_pad_to_fft(
    const void* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long rows,
    unsigned long long T,
    unsigned long long fft_len,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= rows * fft_len) return;
    unsigned long long r = idx / fft_len;
    unsigned long long c = idx % fft_len;
    dst[idx] = (c < T) ? synop_load_typed(src, r * T + c, (unsigned int)dt_u64) : 0.0f;
}

__global__ void synop_s4_slice_skip(
    const float* __restrict__ y_full,
    const void* __restrict__ u_in,
    const float* __restrict__ d_skip,
    void* __restrict__ out,
    unsigned long long B_sz,
    unsigned long long H,
    unsigned long long T,
    unsigned long long fft_len,
    unsigned long long has_d,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long total = B_sz * H * T;
    if (idx >= total) return;
    unsigned long long bh = idx / T;
    unsigned long long ti = idx % T;
    unsigned long long hi = bh % H;
    unsigned int dt = (unsigned int)dt_u64;
    float val = y_full[bh * fft_len + ti];
    if (has_d) val = fmaf(d_skip[hi], synop_load_typed(u_in, idx, dt), val);
    synop_store_typed(out, idx, val, dt);
}

// 4. LMU (Legendre Memory Unit) Forward Kernel:
//    m_t = A_bar @ m_{t-1} + B_bar * u_t   (m_t in R^N per channel d)
// Shapes: u: [B, T, D], A_bar: [N, N] (F32), B_bar: [N] (F32), m_out: [B, T, D, N] (F32)
// Grid: (B * D), Block: 32 (supports N <= 128 in SMEM/regs)
__global__ void synop_lmu_fwd(
    const float* __restrict__ u,
    const float* __restrict__ a_bar,
    const float* __restrict__ b_bar,
    float* __restrict__ m_out,
    unsigned long long B_sz,
    unsigned long long T,
    unsigned long long D,
    unsigned long long N
) {
    unsigned long long bd = (unsigned long long)blockIdx.x;
    if (bd >= B_sz * D) return;
    unsigned long long bi = bd / D;
    unsigned long long di = bd % D;
    unsigned int lane = threadIdx.x;
    unsigned int n_dim = (unsigned int)N;

    __shared__ float sm_m[128];
    __shared__ float sm_b[128];
    for (unsigned int i = lane; i < n_dim; i += 32u) {
        sm_m[i] = 0.0f;
        sm_b[i] = b_bar[i];
    }
    __syncwarp();

    for (unsigned long long t = 0ULL; t < T; ++t) {
        float ut = u[(bi * T + t) * D + di];
        float next_v[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int row = lane + (unsigned int)(e * 32);
            if (row < n_dim) {
                float acc = sm_b[row] * ut;
                const float* a_row = a_bar + (unsigned long long)row * N;
                for (unsigned int k = 0u; k < n_dim; ++k) {
                    acc = fmaf(a_row[k], sm_m[k], acc);
                }
                next_v[e] = acc;
            }
        }
        __syncwarp();
        unsigned long long out_base = ((bi * T + t) * D + di) * N;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int row = lane + (unsigned int)(e * 32);
            if (row < n_dim) {
                sm_m[row] = next_v[e];
                m_out[out_base + row] = next_v[e];
            }
        }
        __syncwarp();
    }
}

// 5. FlexAttention Fused score_mod + BlockMask + 1-Pass Softmax -> Typed P (BF16/F16/F32)
// score_mod_kind:
//   0 = None, 1 = Causal, 2 = SlidingWindow(window_size), 3 = ALiBi(slopes[H]),
//   4 = Softcap(cap), 5 = Causal+Softcap, 6 = SlidingWindow+Softcap, 7 = DocumentMask(doc_ids[B, S_kv])
// Grid: (B * H * S_q), Block: 256
__global__ void synop_flex_score_mod_softmax(
    const void* __restrict__ S_in,
    void* __restrict__ P_out,
    const float* __restrict__ alibi_slopes,
    const int* __restrict__ doc_ids,
    const unsigned char* __restrict__ block_mask,
    unsigned long long B_sz,
    unsigned long long H,
    unsigned long long S_q,
    unsigned long long S_kv,
    unsigned long long score_mod_kind,
    unsigned long long window_size,
    unsigned long long scale_bits,
    unsigned long long softcap_bits,
    unsigned long long has_block_mask,
    unsigned long long dt_u64
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    unsigned long long total_rows = B_sz * H * S_q;
    if (row >= total_rows) return;
    unsigned long long bh = row / S_q;
    unsigned long long bi = bh / H;
    unsigned long long hi = bh % H;
    unsigned long long qi = row % S_q;
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int dt = (unsigned int)dt_u64;
    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);
    float slope = (score_mod_kind == 3ULL) ? alibi_slopes[hi] : 0.0f;
    int q_doc = (score_mod_kind == 7ULL) ? doc_ids[bi * S_kv + qi] : 0;

    unsigned long long n_kb = (S_kv + 31ULL) >> 5;
    unsigned long long qb = qi >> 6;
    unsigned long long bm_row = qb * n_kb;

    bool is_causal = (score_mod_kind == 1ULL || score_mod_kind == 2ULL || score_mod_kind == 3ULL
                      || score_mod_kind == 5ULL || score_mod_kind == 6ULL || score_mod_kind == 7ULL);
    bool is_win    = (score_mod_kind == 2ULL || score_mod_kind == 6ULL);
    bool is_cap    = (score_mod_kind == 4ULL || score_mod_kind == 5ULL || score_mod_kind == 6ULL);
    unsigned long long valid_end = is_causal ? ((qi + 1ULL < S_kv) ? (qi + 1ULL) : S_kv) : S_kv;
    unsigned long long valid_beg = (is_win && qi >= window_size) ? (qi - window_size + 1ULL) : 0ULL;

    __shared__ float sm[8];
    unsigned long long base = row * S_kv;

    if (S_kv <= 2048ULL) {
        float vals[8];
        unsigned char keep[8];
        float lmax = -3.402823466e+38f;
        int idx = 0;
        for (unsigned long long j = tid; j < S_kv; j += 256ULL, ++idx) {
            bool ok = (j >= valid_beg && j < valid_end);
            if (ok && has_block_mask) ok = (block_mask[bm_row + (j >> 5)] != 0u);
            if (ok && score_mod_kind == 7ULL) ok = (doc_ids[bi * S_kv + j] == q_doc);
            keep[idx] = ok ? 1u : 0u;
            if (ok) {
                float v = synop_load_typed(S_in, base + j, dt) * scale;
                if (score_mod_kind == 3ULL) v += slope * (float)((long long)j - (long long)qi);
                if (is_cap) v = softcap * tanhf(v / softcap);
                vals[idx] = v;
                lmax = fmaxf(lmax, v);
            } else {
                vals[idx] = -3.402823466e+38f;
            }
        }
        lmax = warp_reduce_max(lmax);
        if (lane == 0u) sm[wid] = lmax;
        __syncthreads();
        if (wid == 0u) {
            float m = (lane < 8u) ? sm[lane] : -3.402823466e+38f;
            m = warp_reduce_max(m);
            if (lane == 0u) sm[0] = m;
        }
        __syncthreads();
        float rmax = sm[0];
        float lsum = 0.0f;
        for (int i = 0; i < idx; ++i) {
            if (keep[i]) {
                float e = __expf(vals[i] - rmax);
                vals[i] = e;
                lsum += e;
            } else {
                vals[i] = 0.0f;
            }
        }
        lsum = warp_reduce_sum(lsum);
        if (lane == 0u) sm[wid] = lsum;
        __syncthreads();
        if (wid == 0u) {
            float s = (lane < 8u) ? sm[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0u) sm[0] = s;
        }
        __syncthreads();
        float inv = (sm[0] > 0.0f) ? (1.0f / sm[0]) : 0.0f;
        int w_i = 0;
        for (unsigned long long j = tid; j < S_kv; j += 256ULL, ++w_i) {
            synop_store_typed(P_out, base + j, vals[w_i] * inv, dt);
        }
    } else {
        float lmax = -3.402823466e+38f;
        for (unsigned long long j = tid; j < S_kv; j += 256ULL) {
            bool ok = (j >= valid_beg && j < valid_end);
            if (ok && has_block_mask) ok = (block_mask[bm_row + (j >> 5)] != 0u);
            if (ok && score_mod_kind == 7ULL) ok = (doc_ids[bi * S_kv + j] == q_doc);
            if (ok) {
                float v = synop_load_typed(S_in, base + j, dt) * scale;
                if (score_mod_kind == 3ULL) v += slope * (float)((long long)j - (long long)qi);
                if (is_cap) v = softcap * tanhf(v / softcap);
                lmax = fmaxf(lmax, v);
            }
        }
        lmax = warp_reduce_max(lmax);
        if (lane == 0u) sm[wid] = lmax;
        __syncthreads();
        if (wid == 0u) {
            float m = (lane < 8u) ? sm[lane] : -3.402823466e+38f;
            m = warp_reduce_max(m);
            if (lane == 0u) sm[0] = m;
        }
        __syncthreads();
        float rmax = sm[0];
        float lsum = 0.0f;
        for (unsigned long long j = tid; j < S_kv; j += 256ULL) {
            bool ok = (j >= valid_beg && j < valid_end);
            if (ok && has_block_mask) ok = (block_mask[bm_row + (j >> 5)] != 0u);
            if (ok && score_mod_kind == 7ULL) ok = (doc_ids[bi * S_kv + j] == q_doc);
            if (ok) {
                float v = synop_load_typed(S_in, base + j, dt) * scale;
                if (score_mod_kind == 3ULL) v += slope * (float)((long long)j - (long long)qi);
                if (is_cap) v = softcap * tanhf(v / softcap);
                lsum += __expf(v - rmax);
            }
        }
        lsum = warp_reduce_sum(lsum);
        if (lane == 0u) sm[wid] = lsum;
        __syncthreads();
        if (wid == 0u) {
            float s = (lane < 8u) ? sm[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0u) sm[0] = s;
        }
        __syncthreads();
        float inv = (sm[0] > 0.0f) ? (1.0f / sm[0]) : 0.0f;
        for (unsigned long long j = tid; j < S_kv; j += 256ULL) {
            float p = 0.0f;
            bool ok = (j >= valid_beg && j < valid_end);
            if (ok && has_block_mask) ok = (block_mask[bm_row + (j >> 5)] != 0u);
            if (ok && score_mod_kind == 7ULL) ok = (doc_ids[bi * S_kv + j] == q_doc);
            if (ok) {
                float v = synop_load_typed(S_in, base + j, dt) * scale;
                if (score_mod_kind == 3ULL) v += slope * (float)((long long)j - (long long)qi);
                if (is_cap) v = softcap * tanhf(v / softcap);
                p = __expf(v - rmax) * inv;
            }
            synop_store_typed(P_out, base + j, p, dt);
        }
    }
}

} // extern "C"
