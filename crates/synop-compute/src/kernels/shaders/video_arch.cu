// Video / World Models GPU Kernels (Sora / Wan2.1 / CogVideoX / V-JEPA):
//   - Causal 3D Left-Temporal Pad
//   - 3D Patchify / Unpatchify
//   - 3D Video Sliding Tile Attention (STA)
//
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1. Causal 3D Left-Temporal Pad: in [N, C, T, H, W] -> out [N, C, T + pad_t, H + 2*pad_h, W + 2*pad_w]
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
    unsigned long long nc = tmp / OT;

    if (t < pad_t || h < pad_h || h >= H + pad_h || w < pad_w || w >= W + pad_w) {
        synop_store_typed(dst, idx, 0.0f, dt);
    } else {
        unsigned long long s_idx = (((nc * T + (t - pad_t)) * H + (h - pad_h)) * W + (w - pad_w));
        synop_store_typed(dst, idx, synop_load_typed(src, s_idx, dt), dt);
    }
}

// 1b. Causal 3D Unpad (Backward adjoint of causal_pad_3d):
//     src [N, C, T + pad_t, H + 2*pad_h, W + 2*pad_w] -> dst [N, C, T, H, W]
__global__ void synop_causal_unpad_3d(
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
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= N * C * T * H * W) return;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned long long OT = T + pad_t, OH = H + 2ULL * pad_h, OW = W + 2ULL * pad_w;

    unsigned long long w = idx % W;
    unsigned long long tmp = idx / W;
    unsigned long long h = tmp % H;
    tmp /= H;
    unsigned long long t = tmp % T;
    unsigned long long nc = tmp / T;
    unsigned long long s_idx = (((nc * OT + (t + pad_t)) * OH + (h + pad_h)) * OW + (w + pad_w));
    synop_store_typed(dst, idx, synop_load_typed(src, s_idx, dt), dt);
}

// 2. 3D Video Patchify / Unpatchify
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

// 3. 3D Video Sliding Tile Attention (STA — 3D (T, H, W) Local Sparse Attention)
//    Shapes: Q, K, V, O: [BH, T, H, W, D] (D <= 128), Grid: (BH, ceil(T*H*W / 4)), Block: (32, 4)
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

    long long t0 = ti - rt; if (t0 < 0) t0 = 0;
    long long t1 = ti + rt; if (t1 >= (long long)T) t1 = (long long)T - 1;
    long long h0 = hi - rh; if (h0 < 0) h0 = 0;
    long long h1 = hi + rh; if (h1 >= (long long)H) h1 = (long long)H - 1;
    long long w0 = wi - rw; if (w0 < 0) w0 = 0;
    long long w1 = wi + rw; if (w1 >= (long long)W) w1 = (long long)W - 1;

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
                dot = warp_reduce_sum(dot);
                dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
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

} // extern "C"
