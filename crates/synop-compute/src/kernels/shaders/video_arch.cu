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

// 3b. 3D Video STA Backward Pass 1: dQ, LSE, D_dot
__global__ void synop_video_sta_3d_bwd_dq(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const void* __restrict__ O,
    const void* __restrict__ dO,
    void* __restrict__ dQ,
    float* __restrict__ LSE,
    float* __restrict__ D_dot,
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
    unsigned int lane = threadIdx.x, wid = threadIdx.y;
    unsigned long long vox = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    unsigned long long thw = T * H * W;
    if (vox >= thw) return;

    long long ti = (long long)(vox / (H * W));
    long long rem = (long long)(vox % (H * W));
    long long hi = rem / (long long)W, wi = rem % (long long)W;
    long long rt = (long long)(wt_sz >> 1), rh = (long long)(wh_sz >> 1), rw = (long long)(ww_sz >> 1);
    unsigned int dt = (unsigned int)dt_u64, d_dim = (unsigned int)D;
    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned long long q_off = (bh * thw + vox) * D;

    float qv[4], dov[4], dq_acc[4];
    float di_dot = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        qv[e] = (di < d_dim) ? synop_load_typed(Q, q_off + di, dt) : 0.0f;
        dov[e] = (di < d_dim) ? synop_load_typed(dO, q_off + di, dt) : 0.0f;
        float ov = (di < d_dim) ? synop_load_typed(O, q_off + di, dt) : 0.0f;
        di_dot = fmaf(ov, dov[e], di_dot);
        dq_acc[e] = 0.0f;
    }
    di_dot = warp_reduce_sum(di_dot);
    di_dot = __shfl_sync(0xFFFFFFFFu, di_dot, 0);

    long long t0 = (ti - rt < 0) ? 0 : (ti - rt), t1 = (ti + rt >= (long long)T) ? ((long long)T - 1) : (ti + rt);
    long long h0 = (hi - rh < 0) ? 0 : (hi - rh), h1 = (hi + rh >= (long long)H) ? ((long long)H - 1) : (hi + rh);
    long long w0 = (wi - rw < 0) ? 0 : (wi - rw), w1 = (wi + rw >= (long long)W) ? ((long long)W - 1) : (wi + rw);
    unsigned long long bh_off = bh * thw * D;

    float m_i = -3.402823466e+38f, l_i = 0.0f;
    for (long long nt = t0; nt <= t1; ++nt) {
        for (long long nh = h0; nh <= h1; ++nh) {
            for (long long nw = w0; nw <= w1; ++nw) {
                unsigned long long k_off = bh_off + (((unsigned long long)nt * H + (unsigned long long)nh) * W + (unsigned long long)nw) * D;
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    unsigned int di = lane + (unsigned int)(e * 32);
                    if (di < d_dim) dot = fmaf(qv[e], synop_load_typed(K, k_off + di, dt), dot);
                }
                dot = warp_reduce_sum(dot);
                dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
                float sc = dot * scale;
                float m_new = fmaxf(m_i, sc);
                l_i = l_i * __expf(m_i - m_new) + __expf(sc - m_new);
                m_i = m_new;
            }
        }
    }
    float lse = m_i + logf(fmaxf(l_i, 1e-20f));
    if (lane == 0u) { LSE[bh * thw + vox] = lse; D_dot[bh * thw + vox] = di_dot; }

    for (long long nt = t0; nt <= t1; ++nt) {
        for (long long nh = h0; nh <= h1; ++nh) {
            for (long long nw = w0; nw <= w1; ++nw) {
                unsigned long long k_off = bh_off + (((unsigned long long)nt * H + (unsigned long long)nh) * W + (unsigned long long)nw) * D;
                float qk = 0.0f, dp = 0.0f;
                float kv[4];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    unsigned int di = lane + (unsigned int)(e * 32);
                    if (di < d_dim) {
                        kv[e] = synop_load_typed(K, k_off + di, dt);
                        qk = fmaf(qv[e], kv[e], qk);
                        dp = fmaf(dov[e], synop_load_typed(V, k_off + di, dt), dp);
                    } else { kv[e] = 0.0f; }
                }
                qk = warp_reduce_sum(qk); dp = warp_reduce_sum(dp);
                qk = __shfl_sync(0xFFFFFFFFu, qk, 0);
                dp = __shfl_sync(0xFFFFFFFFu, dp, 0);
                float p_val = __expf(qk * scale - lse);
                float ds = p_val * (dp - di_dot) * scale;
                #pragma unroll
                for (int e = 0; e < 4; ++e) dq_acc[e] = fmaf(ds, kv[e], dq_acc[e]);
            }
        }
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        if (di < d_dim) synop_store_typed(dQ, q_off + di, dq_acc[e], dt);
    }
}

// 3c. 3D Video STA Backward Pass 2 (Zero-atomicAdd symmetric reverse window): dK, dV
__global__ void synop_video_sta_3d_bwd_dkv(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const void* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_dot,
    void* __restrict__ dK,
    void* __restrict__ dV,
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
    unsigned int lane = threadIdx.x, wid = threadIdx.y;
    unsigned long long kvox = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    unsigned long long thw = T * H * W;
    if (kvox >= thw) return;

    long long kt = (long long)(kvox / (H * W));
    long long rem = (long long)(kvox % (H * W));
    long long kh = rem / (long long)W, kw = rem % (long long)W;
    long long rt = (long long)(wt_sz >> 1), rh = (long long)(wh_sz >> 1), rw = (long long)(ww_sz >> 1);
    unsigned int dt = (unsigned int)dt_u64, d_dim = (unsigned int)D;
    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned long long k_off = (bh * thw + kvox) * D;

    float kv[4], vv[4], dk_acc[4], dv_acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        kv[e] = (di < d_dim) ? synop_load_typed(K, k_off + di, dt) : 0.0f;
        vv[e] = (di < d_dim) ? synop_load_typed(V, k_off + di, dt) : 0.0f;
        dk_acc[e] = 0.0f; dv_acc[e] = 0.0f;
    }

    long long t0 = (kt - rt < 0) ? 0 : (kt - rt), t1 = (kt + rt >= (long long)T) ? ((long long)T - 1) : (kt + rt);
    long long h0 = (kh - rh < 0) ? 0 : (kh - rh), h1 = (kh + rh >= (long long)H) ? ((long long)H - 1) : (kh + rh);
    long long w0 = (kw - rw < 0) ? 0 : (kw - rw), w1 = (kw + rw >= (long long)W) ? ((long long)W - 1) : (kw + rw);
    unsigned long long bh_off = bh * thw * D;

    for (long long qt = t0; qt <= t1; ++qt) {
        for (long long qh = h0; qh <= h1; ++qh) {
            for (long long qw = w0; qw <= w1; ++qw) {
                unsigned long long qvox = ((unsigned long long)qt * H + (unsigned long long)qh) * W + (unsigned long long)qw;
                unsigned long long q_off = bh_off + qvox * D;
                float qk = 0.0f, dp = 0.0f;
                float qv[4], dov[4];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    unsigned int di = lane + (unsigned int)(e * 32);
                    if (di < d_dim) {
                        qv[e] = synop_load_typed(Q, q_off + di, dt);
                        dov[e] = synop_load_typed(dO, q_off + di, dt);
                        qk = fmaf(qv[e], kv[e], qk);
                        dp = fmaf(dov[e], vv[e], dp);
                    } else { qv[e] = 0.0f; dov[e] = 0.0f; }
                }
                qk = warp_reduce_sum(qk); dp = warp_reduce_sum(dp);
                qk = __shfl_sync(0xFFFFFFFFu, qk, 0);
                dp = __shfl_sync(0xFFFFFFFFu, dp, 0);
                float p_val = __expf(qk * scale - LSE[bh * thw + qvox]);
                float ds = p_val * (dp - D_dot[bh * thw + qvox]) * scale;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    dv_acc[e] = fmaf(p_val, dov[e], dv_acc[e]);
                    dk_acc[e] = fmaf(ds, qv[e], dk_acc[e]);
                }
            }
        }
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        if (di < d_dim) {
            synop_store_typed(dK, k_off + di, dk_acc[e], dt);
            synop_store_typed(dV, k_off + di, dv_acc[e], dt);
        }
    }
}

} // extern "C"
