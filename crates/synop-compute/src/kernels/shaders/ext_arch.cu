// Extended Architecture GPU Kernels:
//   - Vision / SAM 2-3 / DINOv2-3: RoIAlign2D, NMS2D, DINO KoLeo Loss, DINO Sinkhorn-Knopp
//   - Video / World Models: Causal 3D Pad, 3D Patchify/Unpatchify, 3D Video Sliding Tile Attention (STA)
//   - Audio / Speech: Conformer GLU + Depthwise Conv1d + SiLU, GPU CTC Forward Loss
//   - 3D / GNN / SciML: Farthest Point Sampling (FPS), 3D Ball Query, GNN Segment-Softmax, 2D FNO Spectral Mul
//
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1. RoIAlign 2D (Bilinear interpolation over sampling_ratio x sampling_ratio grid per bin)
// Shapes: input [N, C, H, W], rois [M, 5] (batch_idx, x1, y1, x2, y2), out [M, C, OH, OW]
__global__ void synop_roi_align_2d(
    const float* __restrict__ input,
    const float* __restrict__ rois,
    float* __restrict__ out,
    unsigned long long M,
    unsigned long long C,
    unsigned long long H,
    unsigned long long W,
    unsigned long long OH,
    unsigned long long OW,
    unsigned long long spatial_scale_bits,
    unsigned long long sampling_ratio
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long total = M * C * OH * OW;
    if (idx >= total) return;

    unsigned long long pw = idx % OW;
    unsigned long long tmp = idx / OW;
    unsigned long long ph = tmp % OH;
    tmp /= OH;
    unsigned long long c = tmp % C;
    unsigned long long m = tmp / C;

    float sc = __uint_as_float((unsigned int)spatial_scale_bits);
    const float* roi = rois + m * 5ULL;
    int bi = (int)roi[0];
    float x1 = roi[1] * sc - 0.5f;
    float y1 = roi[2] * sc - 0.5f;
    float x2 = roi[3] * sc - 0.5f;
    float y2 = roi[4] * sc - 0.5f;

    float roi_w = fmaxf(x2 - x1, 0.0f);
    float roi_h = fmaxf(y2 - y1, 0.0f);
    float bin_w = roi_w / (float)OW;
    float bin_h = roi_h / (float)OH;
    int sr_h = (sampling_ratio > 0ULL) ? (int)sampling_ratio : (int)ceilf(bin_h);
    int sr_w = (sampling_ratio > 0ULL) ? (int)sampling_ratio : (int)ceilf(bin_w);
    if (sr_h < 1) sr_h = 1;
    if (sr_w < 1) sr_w = 1;

    const float* feat = input + ((unsigned long long)bi * C + c) * H * W;
    float acc = 0.0f;
    for (int iy = 0; iy < sr_h; ++iy) {
        float y = y1 + (float)ph * bin_h + ((float)iy + 0.5f) * bin_h / (float)sr_h;
        if (y < -1.0f || y > (float)H) continue;
        if (y <= 0.0f) y = 0.0f;
        int y_lo = (int)y;
        int y_hi = y_lo + 1;
        if (y_lo >= (int)H - 1) { y_lo = y_hi = (int)H - 1; y = (float)y_lo; }
        float ly = y - (float)y_lo;
        float hy = 1.0f - ly;

        for (int ix = 0; ix < sr_w; ++ix) {
            float x = x1 + (float)pw * bin_w + ((float)ix + 0.5f) * bin_w / (float)sr_w;
            if (x < -1.0f || x > (float)W) continue;
            if (x <= 0.0f) x = 0.0f;
            int x_lo = (int)x;
            int x_hi = x_lo + 1;
            if (x_lo >= (int)W - 1) { x_lo = x_hi = (int)W - 1; x = (float)x_lo; }
            float lx = x - (float)x_lo;
            float hx = 1.0f - lx;

            float v1 = feat[(unsigned long long)y_lo * W + (unsigned long long)x_lo];
            float v2 = feat[(unsigned long long)y_lo * W + (unsigned long long)x_hi];
            float v3 = feat[(unsigned long long)y_hi * W + (unsigned long long)x_lo];
            float v4 = feat[(unsigned long long)y_hi * W + (unsigned long long)x_hi];
            acc += hy * hx * v1 + hy * lx * v2 + ly * hx * v3 + ly * lx * v4;
        }
    }
    out[idx] = acc / (float)(sr_h * sr_w);
}

// 2. DINOv2/v3 KoLeo Regularizer:
//    For L2-normalized features x [N, D], computes per-row -log(min_{j != i} ||x_i - x_j||_2 + eps)
// Grid: (N), Block: 32 (supports D <= 256)
__global__ void synop_dino_koleo_per_row(
    const float* __restrict__ x,
    float* __restrict__ out_row_loss,
    unsigned long long N,
    unsigned long long D,
    unsigned long long eps_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x;
    if (i >= N) return;
    unsigned int lane = threadIdx.x;
    unsigned int d_dim = (unsigned int)D;
    float eps = __uint_as_float((unsigned int)eps_bits);

    // L2-normalize x[i] in registers
    float xi[8];
    float norm_sq = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        float v = (di < d_dim) ? x[i * D + di] : 0.0f;
        xi[e] = v;
        norm_sq = fmaf(v, v, norm_sq);
    }
    norm_sq = warp_reduce_sum(norm_sq);
    norm_sq = __shfl_sync(0xFFFFFFFFu, norm_sq, 0);
    float inv_ni = rsqrtf(norm_sq + 1e-12f);
    #pragma unroll
    for (int e = 0; e < 8; ++e) xi[e] *= inv_ni;

    float min_d2 = 3.402823466e+38f;
    for (unsigned long long j = 0ULL; j < N; ++j) {
        if (j == i) continue;
        float nj_sq = 0.0f, dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int di = lane + (unsigned int)(e * 32);
            if (di < d_dim) {
                float vj = x[j * D + di];
                nj_sq = fmaf(vj, vj, nj_sq);
                dot = fmaf(xi[e], vj, dot);
            }
        }
        nj_sq = warp_reduce_sum(nj_sq);
        dot = warp_reduce_sum(dot);
        nj_sq = __shfl_sync(0xFFFFFFFFu, nj_sq, 0);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float cos_sim = dot * rsqrtf(nj_sq + 1e-12f);
        float d2 = fmaxf(2.0f - 2.0f * cos_sim, 0.0f);
        if (d2 < min_d2) min_d2 = d2;
    }
    if (lane == 0u) {
        out_row_loss[i] = -logf(sqrtf(min_d2) + eps);
    }
}

// 3. DINOv2/v3 Sinkhorn-Knopp Online Prototype Centering:
//    Q = exp(logits / temp); iteratively normalize columns (sum=1/K) and rows (sum=1/N) -> Q * N
//    Split into 2 lightweight kernels for arbitrary N, K:
__global__ void synop_dino_sk_init(
    const float* __restrict__ logits,
    float* __restrict__ q_mat,
    unsigned long long N,
    unsigned long long K,
    unsigned long long inv_temp_bits,
    unsigned long long max_val_bits
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= N * K) return;
    float inv_t = __uint_as_float((unsigned int)inv_temp_bits);
    float mx    = __uint_as_float((unsigned int)max_val_bits);
    q_mat[idx] = __expf((logits[idx] - mx) * inv_t);
}

__global__ void synop_dino_sk_norm_rows(float* __restrict__ q_mat, unsigned long long N, unsigned long long K) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= N) return;
    unsigned int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    __shared__ float sm[8];
    float s = 0.0f;
    for (unsigned long long c = tid; c < K; c += 256ULL) s += q_mat[r * K + c];
    s = warp_reduce_sum(s);
    if (lane == 0u) sm[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float t = warp_reduce_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = (t > 1e-12f) ? (1.0f / t) : 0.0f;
    }
    __syncthreads();
    float inv = sm[0];
    for (unsigned long long c = tid; c < K; c += 256ULL) q_mat[r * K + c] *= inv;
}

__global__ void synop_dino_sk_norm_cols(float* __restrict__ q_mat, unsigned long long N, unsigned long long K) {
    unsigned long long c = (unsigned long long)blockIdx.x;
    if (c >= K) return;
    unsigned int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    __shared__ float sm[8];
    float s = 0.0f;
    for (unsigned long long r = tid; r < N; r += 256ULL) s += q_mat[r * K + c];
    s = warp_reduce_sum(s);
    if (lane == 0u) sm[wid] = s;
    __syncthreads();
    if (wid == 0u) {
        float t = warp_reduce_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = (t > 1e-12f) ? ((float)N / ((float)K * t)) : 0.0f;
    }
    __syncthreads();
    float scale = sm[0];
    for (unsigned long long r = tid; r < N; r += 256ULL) q_mat[r * K + c] *= scale;
}

// 4. Causal 3D Left-Temporal Pad for Video VAE Causal Conv3d:
//    in [N, C, T, H, W] -> out [N, C, T + pad_t, H + 2*pad_h, W + 2*pad_w]
__global__ void synop_causal_pad_3d(
    const void* __restrict__ src,
    void* __restrict__ dst,
    unsigned long long N,
    unsigned long long C,
    unsigned long long T,
    unsigned long long H,
    unsigned long long W,
    unsigned long long pad_t,
    unsigned long long pad_h,
    unsigned long long pad_w,
    unsigned long long dt_u64
) {
    unsigned long long OT = T + pad_t;
    unsigned long long OH = H + 2ULL * pad_h;
    unsigned long long OW = W + 2ULL * pad_w;
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= N * C * OT * OH * OW) return;
    unsigned int dt = (unsigned int)dt_u64;

    unsigned long long w = idx % OW;
    unsigned long long tmp = idx / OW;
    unsigned long long h = tmp % OH;
    tmp /= OH;
    unsigned long long t = tmp % OT;
    tmp /= OT;
    unsigned long long nc = tmp;

    if (t < pad_t || h < pad_h || h >= H + pad_h || w < pad_w || w >= W + pad_w) {
        synop_store_typed(dst, idx, 0.0f, dt);
    } else {
        unsigned long long s_idx = (((nc * T + (t - pad_t)) * H + (h - pad_h)) * W + (w - pad_w));
        synop_store_typed(dst, idx, synop_load_typed(src, s_idx, dt), dt);
    }
}

// 5. 3D Video Patchify / Unpatchify (Sora / Wan2.1 / CogVideoX):
//    Patchify: [N, C, T, H, W] -> [N, (T/pt)*(H/ph)*(W/pw), C*pt*ph*pw]
__global__ void synop_patchify_3d(
    const void* __restrict__ src,
    void* __restrict__ dst,
    unsigned long long N,
    unsigned long long C,
    unsigned long long T,
    unsigned long long H,
    unsigned long long W,
    unsigned long long pt,
    unsigned long long ph,
    unsigned long long pw,
    unsigned long long is_unpatchify,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long total = N * C * T * H * W;
    if (idx >= total) return;
    unsigned int dt = (unsigned int)dt_u64;

    unsigned long long nt = T / pt, nh = H / ph, nw = W / pw;
    unsigned long long patch_dim = C * pt * ph * pw;

    unsigned long long wi = idx % W;
    unsigned long long tmp = idx / W;
    unsigned long long hi = tmp % H;
    tmp /= H;
    unsigned long long ti = tmp % T;
    tmp /= T;
    unsigned long long ci = tmp % C;
    unsigned long long ni = tmp / C;

    unsigned long long tok = ((ti / pt) * nh + (hi / ph)) * nw + (wi / pw);
    unsigned long long in_p = (((ci * pt + (ti % pt)) * ph + (hi % ph)) * pw + (wi % pw));
    unsigned long long p_idx = (ni * (nt * nh * nw) + tok) * patch_dim + in_p;

    if (!is_unpatchify) {
        synop_store_typed(dst, p_idx, synop_load_typed(src, idx, dt), dt);
    } else {
        synop_store_typed(dst, idx, synop_load_typed(src, p_idx, dt), dt);
    }
}

// 6. 3D Video Sliding Tile Attention (STA — 3D (T, H, W) Local Sparse Attention):
//    Shapes: Q, K, V, O: [BH, T, H, W, D] (D <= 128)
//    Grid: (BH, ceil(T*H*W / 4)), Block: (32, 4)
__global__ void synop_video_sta_3d_fwd(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    void* __restrict__ O,
    unsigned long long bh_total,
    unsigned long long T,
    unsigned long long H,
    unsigned long long W,
    unsigned long long D,
    unsigned long long wt_sz,
    unsigned long long wh_sz,
    unsigned long long ww_sz,
    unsigned long long scale_bits,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= bh_total) return;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned long long vox = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    unsigned long long thw = T * H * W;
    if (vox >= thw) return;

    long long ti = (long long)(vox / (H * W));
    long long rem = (long long)(vox % (H * W));
    long long hi = rem / (long long)W;
    long long wi = rem % (long long)W;

    long long rt = (long long)(wt_sz >> 1);
    long long rh = (long long)(wh_sz >> 1);
    long long rw = (long long)(ww_sz >> 1);
    long long t0 = ti - rt; if (t0 < 0) t0 = 0;
    long long t1 = ti + rt; if (t1 >= (long long)T) t1 = (long long)T - 1;
    long long h0 = hi - rh; if (h0 < 0) h0 = 0;
    long long h1 = hi + rh; if (h1 >= (long long)H) h1 = (long long)H - 1;
    long long w0 = wi - rw; if (w0 < 0) w0 = 0;
    long long w1 = wi + rw; if (w1 >= (long long)W) w1 = (long long)W - 1;

    unsigned int dt = (unsigned int)dt_u64;
    unsigned int d_dim = (unsigned int)D;
    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned long long q_off = (bh * thw + vox) * D;
    float qv[4], acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        qv[e] = (di < d_dim) ? synop_load_typed(Q, q_off + di, dt) : 0.0f;
        acc[e] = 0.0f;
    }

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;
    unsigned long long bh_off = bh * thw * D;

    for (long long nt = t0; nt <= t1; ++nt) {
        for (long long nh = h0; nh <= h1; ++nh) {
            for (long long nw = w0; nw <= w1; ++nw) {
                unsigned long long k_off = bh_off + (((unsigned long long)nt * H + (unsigned long long)nh) * W + (unsigned long long)nw) * D;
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
    }
    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        if (di < d_dim) synop_store_typed(O, q_off + di, acc[e] * inv, dt);
    }
}

// 7. Conformer Fused GLU + Depthwise Conv1d + SiLU:
//    in_2d: [B, T, 2*D] (post pointwise-1) -> GLU -> dw_w [D, K] -> SiLU -> out [B, T, D]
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
    unsigned long long d = idx % D;
    unsigned long long tmp = idx / D;
    unsigned long long t = tmp % T;
    unsigned long long bi = tmp / T;
    unsigned int dt = (unsigned int)dt_u64;
    long long half_k = (long long)(K >> 1);

    float acc = 0.0f;
    for (unsigned long long ki = 0ULL; ki < K; ++ki) {
        long long ts = (long long)t + (long long)ki - half_k;
        if (ts >= 0 && ts < (long long)T) {
            unsigned long long base = (bi * T + (unsigned long long)ts) * (2ULL * D);
            float a = synop_load_typed(x_2d, base + d, dt);
            float g = synop_load_typed(x_2d, base + D + d, dt);
            float glu = a / (1.0f + __expf(-g));
            float w = synop_load_typed(dw_w, d * K + ki, dt);
            acc = fmaf(glu, w, acc);
        }
    }
    float silu = acc / (1.0f + __expf(-acc));
    synop_store_typed(out, idx, silu, dt);
}

// 8. GPU CTC Forward Loss (1 thread-block per batch item, log-domain DP, S_ext = 2*L + 1 <= 256)
//    log_probs: [T, B, V], targets: [B, L_max] (I32), in_lens: [B] (I32), tgt_lens: [B] (I32)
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

    int T = in_lens[bi];
    int L = tgt_lens[bi];
    int S = 2 * L + 1;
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
            float lp = log_probs[((unsigned long long)t * B_sz + bi) * V + (unsigned long long)ext_lbl[tid]];
            a_curr[tid] = v + lp;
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

// 9. 3D PointCloud Farthest Point Sampling (FPS — PointNet++):
//    points: [B, N, 3] -> out_idx: [B, M] (I32)
//    Grid: (B), Block: 256
__global__ void synop_fps_3d(
    const float* __restrict__ points,
    int* __restrict__ out_idx,
    float* __restrict__ min_dists,
    unsigned long long B_sz,
    unsigned long long N,
    unsigned long long M
) {
    unsigned long long bi = (unsigned long long)blockIdx.x;
    if (bi >= B_sz) return;
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    const float* pts = points + bi * N * 3ULL;
    float* md = min_dists + bi * N;

    for (unsigned long long i = tid; i < N; i += 256ULL) md[i] = 3.402823466e+38f;
    __syncthreads();

    __shared__ int cur_best;
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    if (tid == 0u) {
        cur_best = 0;
        out_idx[bi * M] = 0;
    }
    __syncthreads();

    for (unsigned long long step = 1ULL; step < M; ++step) {
        int last = cur_best;
        float lx = pts[(unsigned long long)last * 3ULL + 0ULL];
        float ly = pts[(unsigned long long)last * 3ULL + 1ULL];
        float lz = pts[(unsigned long long)last * 3ULL + 2ULL];

        float bv = -1.0f;
        int bi_idx = 0;
        for (unsigned long long i = tid; i < N; i += 256ULL) {
            float dx = pts[i * 3ULL + 0ULL] - lx;
            float dy = pts[i * 3ULL + 1ULL] - ly;
            float dz = pts[i * 3ULL + 2ULL] - lz;
            float d2 = dx * dx + dy * dy + dz * dz;
            float cur = fminf(md[i], d2);
            md[i] = cur;
            if (cur > bv) { bv = cur; bi_idx = (int)i; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int oi   = __shfl_xor_sync(0xFFFFFFFFu, bi_idx, off);
            if (ov > bv || (ov == bv && oi < bi_idx)) { bv = ov; bi_idx = oi; }
        }
        if (lane == 0u) { sm_val[wid] = bv; sm_idx[wid] = bi_idx; }
        __syncthreads();
        if (tid == 0u) {
            float best_v = -1.0f;
            int best_i = 0;
            for (int w = 0; w < 8; ++w) {
                if (sm_val[w] > best_v || (sm_val[w] == best_v && sm_idx[w] < best_i)) {
                    best_v = sm_val[w]; best_i = sm_idx[w];
                }
            }
            cur_best = best_i;
            out_idx[bi * M + step] = best_i;
        }
        __syncthreads();
    }
}

// 10. 3D Ball Query (PointNet++): finds up to max_k points within radius^2
__global__ void synop_ball_query_3d(
    const float* __restrict__ query,
    const float* __restrict__ support,
    int* __restrict__ out_idx,
    unsigned long long B_sz,
    unsigned long long N,
    unsigned long long M,
    unsigned long long radius_sq_bits,
    unsigned long long max_k
) {
    unsigned long long bi = (unsigned long long)blockIdx.x;
    unsigned long long ni = (unsigned long long)blockIdx.y * 64ULL + (unsigned long long)threadIdx.x;
    if (bi >= B_sz || ni >= N) return;
    float r2 = __uint_as_float((unsigned int)radius_sq_bits);
    const float* q = query + (bi * N + ni) * 3ULL;
    const float* s = support + bi * M * 3ULL;
    int* o = out_idx + (bi * N + ni) * max_k;

    unsigned long long cnt = 0ULL;
    int first = 0;
    for (unsigned long long mi = 0ULL; mi < M && cnt < max_k; ++mi) {
        float dx = q[0] - s[mi * 3ULL + 0ULL];
        float dy = q[1] - s[mi * 3ULL + 1ULL];
        float dz = q[2] - s[mi * 3ULL + 2ULL];
        if (dx * dx + dy * dy + dz * dz <= r2) {
            if (cnt == 0ULL) first = (int)mi;
            o[cnt++] = (int)mi;
        }
    }
    while (cnt < max_k) o[cnt++] = first;
}

// 11. GNN Segment-Softmax (GAT / GraphTransformer):
//     3-pass atomic-safe segment max -> exp-sum -> normalize over src [E], index [E] -> out [E]
__global__ void synop_seg_max_f32(const float* __restrict__ src, const int* __restrict__ idx, int* __restrict__ seg_max_bits, unsigned long long E, unsigned long long S) {
    unsigned long long e = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (e >= E) return;
    int seg = idx[e];
    if (seg < 0 || (unsigned long long)seg >= S) return;
    float v = src[e];
    int* addr = &seg_max_bits[seg];
    int old = *addr, assumed;
    do {
        assumed = old;
        float cur = __int_as_float(assumed);
        if (cur >= v) break;
        old = atomicCAS(addr, assumed, __float_as_int(v));
    } while (assumed != old);
}

__global__ void synop_seg_exp_sum_f32(const float* __restrict__ src, const int* __restrict__ idx, const int* __restrict__ seg_max_bits, float* __restrict__ exp_buf, float* __restrict__ seg_sum, unsigned long long E, unsigned long long S) {
    unsigned long long e = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (e >= E) return;
    int seg = idx[e];
    if (seg < 0 || (unsigned long long)seg >= S) { exp_buf[e] = 0.0f; return; }
    float mx = __int_as_float(seg_max_bits[seg]);
    float ev = __expf(src[e] - mx);
    exp_buf[e] = ev;
    atomicAdd(&seg_sum[seg], ev);
}

__global__ void synop_seg_div_f32(const float* __restrict__ exp_buf, const int* __restrict__ idx, const float* __restrict__ seg_sum, float* __restrict__ out, unsigned long long E, unsigned long long S) {
    unsigned long long e = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (e >= E) return;
    int seg = idx[e];
    if (seg < 0 || (unsigned long long)seg >= S) { out[e] = 0.0f; return; }
    float s = seg_sum[seg];
    out[e] = (s > 1e-12f) ? (exp_buf[e] / s) : 0.0f;
}

// 12. 2D FNO Spectral Mode Complex Multiply:
//     x_ft: [B, Cin, H, W_f, 2], w_re/w_im: [Cout, Cin, M1, M2] -> y_ft: [B, Cout, H, W_f, 2]
__global__ void synop_fno2d_spectral_mul(
    const float* __restrict__ x_ft,
    const float* __restrict__ w_re,
    const float* __restrict__ w_im,
    float* __restrict__ y_ft,
    unsigned long long B_sz,
    unsigned long long Cin,
    unsigned long long Cout,
    unsigned long long H,
    unsigned long long W_f,
    unsigned long long M1,
    unsigned long long M2
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long total = B_sz * Cout * M1 * M2;
    if (idx >= total) return;
    unsigned long long m2 = idx % M2;
    unsigned long long tmp = idx / M2;
    unsigned long long m1 = tmp % M1;
    tmp /= M1;
    unsigned long long co = tmp % Cout;
    unsigned long long bi = tmp / Cout;

    float ar = 0.0f, ai = 0.0f;
    for (unsigned long long ci = 0ULL; ci < Cin; ++ci) {
        unsigned long long x_off = (((bi * Cin + ci) * H + m1) * W_f + m2) * 2ULL;
        unsigned long long w_off = (((co * Cin + ci) * M1 + m1) * M2 + m2);
        float xr = x_ft[x_off], xi = x_ft[x_off + 1ULL];
        float wr = w_re[w_off], wi = w_im[w_off];
        ar = fmaf(xr, wr, fmaf(-xi, wi, ar));
        ai = fmaf(xr, wi, fmaf(xi, wr, ai));
    }
    unsigned long long y_off = (((bi * Cout + co) * H + m1) * W_f + m2) * 2ULL;
    y_ft[y_off] = ar;
    y_ft[y_off + 1ULL] = ai;
}

} // extern "C"
