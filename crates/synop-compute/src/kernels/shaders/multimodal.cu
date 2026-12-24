// Multimodal GPU Kernels: Vision/Video (AdaLN-Zero, 3D mRoPE, 2D NATTEN),
// Audio/Tokenizers (STFT Framing + Power + Log-Mel, RVQ, FSQ), 3D PointCloud (kNN), and GNN (Scatter-Add).
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1. AdaLN-Zero (DiT / Flux / SD3):
//    y = LayerNorm(x, eps) * (1 + scale) + shift
//    Optional residual+gate fusion: out = residual + gate * y
// Shapes: x [N, D], shift [N, D] (or [1, D]), scale [N, D] (or [1, D]), gate/residual optional [N, D]
// Grid: (N), Block: 256
__global__ void synop_adaln_zero(
    const void* __restrict__ x,
    const void* __restrict__ shift,
    const void* __restrict__ scale,
    const void* __restrict__ gate,
    const void* __restrict__ residual,
    void* __restrict__ out,
    unsigned long long N,
    unsigned long long D,
    unsigned long long eps_bits,
    unsigned long long has_gate_res,
    unsigned long long bcast_cond,
    unsigned long long dt_u64
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= N) return;
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int dt = (unsigned int)dt_u64;
    float eps = __uint_as_float((unsigned int)eps_bits);
    unsigned long long base = row * D;
    unsigned long long cond_base = bcast_cond ? 0ULL : base;

    __shared__ float sm[8];
    float sum = 0.0f;
    for (unsigned long long d = tid; d < D; d += 256ULL) {
        sum += synop_load_typed(x, base + d, dt);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0u) sm[wid] = sum;
    __syncthreads();
    if (wid == 0u) {
        float t = warp_reduce_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = t / (float)D;
    }
    __syncthreads();
    float mean = sm[0];

    float var = 0.0f;
    for (unsigned long long d = tid; d < D; d += 256ULL) {
        float diff = synop_load_typed(x, base + d, dt) - mean;
        var = fmaf(diff, diff, var);
    }
    var = warp_reduce_sum(var);
    if (lane == 0u) sm[wid] = var;
    __syncthreads();
    if (wid == 0u) {
        float t = warp_reduce_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv_std = sm[0];

    for (unsigned long long d = tid; d < D; d += 256ULL) {
        float xn = (synop_load_typed(x, base + d, dt) - mean) * inv_std;
        float sc = synop_load_typed(scale, cond_base + d, dt);
        float sh = synop_load_typed(shift, cond_base + d, dt);
        float y = fmaf(xn, 1.0f + sc, sh);
        if (has_gate_res) {
            float g = synop_load_typed(gate, cond_base + d, dt);
            float r = synop_load_typed(residual, base + d, dt);
            y = fmaf(g, y, r);
        }
        synop_store_typed(out, base + d, y, dt);
    }
}

// 2. 3D Axial Multi-Modal RoPE (mRoPE — Qwen2.5-VL / Flux / Wan2.1):
//    Splits head_dim pairs (D/2) into 3 contiguous axial sections [pairs_t, pairs_h, pairs_w]
//    and rotates each pair using its corresponding (pos_t, pos_h, pos_w) coordinate!
// Shapes: x [B, H, S, D], pos_t/pos_h/pos_w [B, S] (F32)
__global__ void synop_mrope_3d(
    const void* __restrict__ x,
    const float* __restrict__ pos_t,
    const float* __restrict__ pos_h,
    const float* __restrict__ pos_w,
    void* __restrict__ out,
    unsigned long long B_sz,
    unsigned long long H,
    unsigned long long S,
    unsigned long long D,
    unsigned long long pairs_t,
    unsigned long long pairs_h,
    unsigned long long theta_bits,
    unsigned long long dt_u64
) {
    unsigned long long half_d = D >> 1;
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long total = B_sz * H * S * half_d;
    if (idx >= total) return;

    unsigned long long p = idx % half_d;
    unsigned long long tmp = idx / half_d;
    unsigned long long s = tmp % S;
    unsigned long long bh = tmp / S;
    unsigned long long bi = bh / H;
    unsigned int dt = (unsigned int)dt_u64;
    float theta_base = __uint_as_float((unsigned int)theta_bits);

    float pos;
    unsigned long long local_p;
    unsigned long long sec_pairs;
    if (p < pairs_t) {
        pos = pos_t[bi * S + s];
        local_p = p;
        sec_pairs = pairs_t;
    } else if (p < pairs_t + pairs_h) {
        pos = pos_h[bi * S + s];
        local_p = p - pairs_t;
        sec_pairs = pairs_h;
    } else {
        pos = pos_w[bi * S + s];
        local_p = p - (pairs_t + pairs_h);
        sec_pairs = half_d - (pairs_t + pairs_h);
    }

    float freq = powf(theta_base, -((float)local_p / (float)(sec_pairs > 0ULL ? sec_pairs : 1ULL)));
    float ang = pos * freq;
    float s_a, c_a;
    __sincosf(ang, &s_a, &c_a);

    unsigned long long elem0 = (bh * S + s) * D + (p << 1);
    float x0 = synop_load_typed(x, elem0, dt);
    float x1 = synop_load_typed(x, elem0 + 1ULL, dt);
    synop_store_typed(out, elem0,      x0 * c_a - x1 * s_a, dt);
    synop_store_typed(out, elem0 + 1ULL, x0 * s_a + x1 * c_a, dt);
}

// 3. 2D Neighborhood Attention (NATTEN / Swin Local Window):
//    Shapes: Q, K, V, O: [B, H, Ht, Wt, D] (D <= 128)
//    Grid: (B * H, ceil(Ht * Wt / 4)), Block: (32, 4) — 1 warp per spatial pixel!
__global__ void synop_natten_2d_fwd(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    void* __restrict__ O,
    unsigned long long bh_total,
    unsigned long long Ht,
    unsigned long long Wt,
    unsigned long long D,
    unsigned long long kernel_size,
    unsigned long long scale_bits,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= bh_total) return;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned long long pix = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    unsigned long long hw = Ht * Wt;
    if (pix >= hw) return;

    long long y = (long long)(pix / Wt);
    long long x = (long long)(pix % Wt);
    long long rad = (long long)(kernel_size >> 1);
    unsigned int dt = (unsigned int)dt_u64;
    unsigned int d_dim = (unsigned int)D;
    float scale = __uint_as_float((unsigned int)scale_bits);

    unsigned long long q_off = (bh * hw + pix) * D;
    float qv[4], acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        qv[e] = (di < d_dim) ? synop_load_typed(Q, q_off + di, dt) : 0.0f;
        acc[e] = 0.0f;
    }

    long long y0 = y - rad; if (y0 < 0) y0 = 0;
    long long y1 = y + rad; if (y1 >= (long long)Ht) y1 = (long long)Ht - 1;
    long long x0 = x - rad; if (x0 < 0) x0 = 0;
    long long x1 = x + rad; if (x1 >= (long long)Wt) x1 = (long long)Wt - 1;

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;
    unsigned long long bh_off = bh * hw * D;

    for (long long ny = y0; ny <= y1; ++ny) {
        for (long long nx = x0; nx <= x1; ++nx) {
            unsigned long long k_off = bh_off + ((unsigned long long)ny * Wt + (unsigned long long)nx) * D;
            float dot = 0.0f;
            float vv[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int di = lane + (unsigned int)(e * 32);
                if (di < d_dim) {
                    dot = fmaf(qv[e], synop_load_typed(K, k_off + di, dt), dot);
                    vv[e] = synop_load_typed(V, k_off + di, dt);
                } else {
                    vv[e] = 0.0f;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float sc = dot * scale;
            float m_new = fmaxf(m_i, sc);
            float am = __expf(m_i - m_new);
            float pv = __expf(sc - m_new);
            l_i = l_i * am + pv;
            m_i = m_new;
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[e] = fmaf(pv, vv[e], acc[e] * am);
        }
    }
    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        if (di < d_dim) synop_store_typed(O, q_off + di, acc[e] * inv, dt);
    }
}

// 4a. Audio STFT Hann-Windowed Framing: wav [B, L] -> frames [B * N_frames, n_fft] (F32)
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

    if (j >= win_len) {
        frames[idx] = 0.0f;
        return;
    }
    unsigned long long pos = fi * hop + j;
    float sample = (pos < L) ? wav[bi * L + pos] : 0.0f;
    float w = 0.5f * (1.0f - cosf(6.283185307179586f * (float)j / (float)win_len));
    frames[idx] = sample * w;
}

// 4b. Power Spectrum from cuFFT rfft output [rows, F_bins, 2] -> power [rows, F_bins]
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

// 4c. In-place Log-Mel clamp: x[i] = logf(fmaxf(x[i], 1e-6f))
__global__ void synop_log_mel_inplace(
    float* __restrict__ mel,
    unsigned long long total
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= total) return;
    mel[idx] = logf(fmaxf(mel[idx], 1e-6f));
}

// 5. Residual Vector Quantization (RVQ — EnCodec / Mimi / DAC):
//    Quantizes each vector x[n, :] across L codebooks [L, C, D] sequentially in registers!
//    Grid: (N), Block: 32 (supports D <= 128)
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
            if (d2 < best_dist) {
                best_dist = d2;
                best_c = (int)ci;
            }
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

// 6. Finite Scalar Quantization (FSQ — MagViT-2 / Cosmos):
//    z_q = round(floor(L_d / 2) * tanh(z_d)) / floor(L_d / 2), plus mixed-radix code index!
// Shapes: x [N, D], levels [D] (I32) -> out_q [N, D] (F32), out_idx [N] (I32)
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
    int code = 0;
    int stride = 1;
    for (unsigned long long d = 0ULL; d < D; ++d) {
        int lv = levels[d];
        float half_w = floorf((float)lv * 0.5f);
        float v = tanhf(x[ni * D + d]) * half_w;
        float q_int = rintf(v);
        if (q_int < -half_w) q_int = -half_w;
        if (q_int > (float)(lv - 1) - half_w) q_int = (float)(lv - 1) - half_w;
        out_q[ni * D + d] = (half_w > 0.0f) ? (q_int / half_w) : 0.0f;
        int digit = (int)(q_int + half_w);
        code += digit * stride;
        stride *= lv;
    }
    out_idx[ni] = code;
}

// 7. 3D/N-D PointCloud K-Nearest Neighbors (kNN — PointNet++ / PointTransformer):
//    Shapes: query [B, N, D], support [B, M, D] -> out_idx [B, N, K] (I32), out_dist [B, N, K] (F32)
//    Grid: (B, ceil(N / 64)), Block: 64 (supports K <= 32 in registers!)
__global__ void synop_knn_nd(
    const float* __restrict__ query,
    const float* __restrict__ support,
    int* __restrict__ out_idx,
    float* __restrict__ out_dist,
    unsigned long long B_sz,
    unsigned long long N,
    unsigned long long M,
    unsigned long long D,
    unsigned long long K
) {
    unsigned long long bi = (unsigned long long)blockIdx.x;
    unsigned long long ni = (unsigned long long)blockIdx.y * 64ULL + (unsigned long long)threadIdx.x;
    if (bi >= B_sz || ni >= N) return;

    float best_d[32];
    int best_i[32];
    for (unsigned long long ki = 0ULL; ki < K; ++ki) {
        best_d[ki] = 3.402823466e+38f;
        best_i[ki] = -1;
    }

    const float* q_ptr = query + (bi * N + ni) * D;
    const float* s_base = support + bi * M * D;

    for (unsigned long long mi = 0ULL; mi < M; ++mi) {
        const float* s_ptr = s_base + mi * D;
        float d2 = 0.0f;
        for (unsigned long long d = 0ULL; d < D; ++d) {
            float diff = q_ptr[d] - s_ptr[d];
            d2 = fmaf(diff, diff, d2);
        }
        if (d2 < best_d[K - 1ULL]) {
            // Insertion sort into top-K registers
            unsigned long long pos = K - 1ULL;
            while (pos > 0ULL && d2 < best_d[pos - 1ULL]) {
                best_d[pos] = best_d[pos - 1ULL];
                best_i[pos] = best_i[pos - 1ULL];
                --pos;
            }
            best_d[pos] = d2;
            best_i[pos] = (int)mi;
        }
    }

    unsigned long long o_base = (bi * N + ni) * K;
    for (unsigned long long ki = 0ULL; ki < K; ++ki) {
        out_idx[o_base + ki] = best_i[ki];
        out_dist[o_base + ki] = best_d[ki];
    }
}

// 8. GNN Message-Passing Scatter-Add: out[index[e], d] += src[e, d]
//    Shapes: src [E, D] (F32), index [E] (I32), out [N_nodes, D] (F32, zero-initialized)
__global__ void synop_scatter_add_f32(
    const float* __restrict__ src,
    const int* __restrict__ index,
    float* __restrict__ out,
    unsigned long long E,
    unsigned long long D,
    unsigned long long dim_size
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= E * D) return;
    unsigned long long e = idx / D;
    unsigned long long d = idx % D;
    int dst_row = index[e];
    if (dst_row >= 0 && (unsigned long long)dst_row < dim_size) {
        atomicAdd(&out[(unsigned long long)dst_row * D + d], src[idx]);
    }
}

} // extern "C"
