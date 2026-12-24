// Vision / Detection / SAM 2-3 / DINOv2-3 GPU Kernels:
//   - AdaLN-Zero (DiT / Flux / SD3)
//   - 3D Axial Multi-Modal RoPE (mRoPE — Qwen2.5-VL / Flux / Wan2.1)
//   - 2D Neighborhood Attention (NATTEN / Swin Local Window)
//   - RoIAlign 2D (Faster R-CNN / Mask R-CNN / SAM Mask Decoder)
//   - DINOv2/v3 KoLeo Regularizer (2-stage L2-norm + fast dot product, arbitrary D)
//   - DINOv2/v3 Sinkhorn-Knopp (100% GPU, zero host sync via GPU max-reduction)
//
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1. AdaLN-Zero (DiT / Flux / SD3)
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

// 2. 3D Axial Multi-Modal RoPE (mRoPE)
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
    unsigned long long local_p, sec_pairs;
    if (p < pairs_t) {
        pos = pos_t[bi * S + s]; local_p = p; sec_pairs = pairs_t;
    } else if (p < pairs_t + pairs_h) {
        pos = pos_h[bi * S + s]; local_p = p - pairs_t; sec_pairs = pairs_h;
    } else {
        pos = pos_w[bi * S + s]; local_p = p - (pairs_t + pairs_h); sec_pairs = half_d - (pairs_t + pairs_h);
    }

    float freq = powf(theta_base, -((float)local_p / (float)(sec_pairs > 0ULL ? sec_pairs : 1ULL)));
    float s_a, c_a;
    __sincosf(pos * freq, &s_a, &c_a);

    unsigned long long elem0 = (bh * S + s) * D + (p << 1);
    float x0 = synop_load_typed(x, elem0, dt);
    float x1 = synop_load_typed(x, elem0 + 1ULL, dt);
    synop_store_typed(out, elem0,        x0 * c_a - x1 * s_a, dt);
    synop_store_typed(out, elem0 + 1ULL, x0 * s_a + x1 * c_a, dt);
}

// 3. 2D Neighborhood Attention (NATTEN / Swin Local Window)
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
    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        if (di < d_dim) synop_store_typed(O, q_off + di, acc[e] * inv, dt);
    }
}

// 4. RoIAlign 2D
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

    float bin_w = fmaxf(x2 - x1, 0.0f) / (float)OW;
    float bin_h = fmaxf(y2 - y1, 0.0f) / (float)OH;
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
        int y_lo = (int)y, y_hi = y_lo + 1;
        if (y_lo >= (int)H - 1) { y_lo = y_hi = (int)H - 1; y = (float)y_lo; }
        float ly = y - (float)y_lo, hy = 1.0f - ly;

        for (int ix = 0; ix < sr_w; ++ix) {
            float x = x1 + (float)pw * bin_w + ((float)ix + 0.5f) * bin_w / (float)sr_w;
            if (x < -1.0f || x > (float)W) continue;
            if (x <= 0.0f) x = 0.0f;
            int x_lo = (int)x, x_hi = x_lo + 1;
            if (x_lo >= (int)W - 1) { x_lo = x_hi = (int)W - 1; x = (float)x_lo; }
            float lx = x - (float)x_lo, hx = 1.0f - lx;

            acc += hy * hx * feat[(unsigned long long)y_lo * W + (unsigned long long)x_lo]
                 + hy * lx * feat[(unsigned long long)y_lo * W + (unsigned long long)x_hi]
                 + ly * hx * feat[(unsigned long long)y_hi * W + (unsigned long long)x_lo]
                 + ly * lx * feat[(unsigned long long)y_hi * W + (unsigned long long)x_hi];
        }
    }
    out[idx] = acc / (float)(sr_h * sr_w);
}

// 5a. Row L2-Normalize for KoLeo (eliminates redundant O(N^2) norm calculations; supports arbitrary D)
__global__ void synop_l2_normalize_rows_f32(
    const float* __restrict__ x,
    float* __restrict__ xn,
    unsigned long long N,
    unsigned long long D
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= N) return;
    unsigned int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    __shared__ float sm[8];
    float ns = 0.0f;
    for (unsigned long long d = tid; d < D; d += 256ULL) {
        float v = x[r * D + d];
        ns = fmaf(v, v, ns);
    }
    ns = warp_reduce_sum(ns);
    if (lane == 0u) sm[wid] = ns;
    __syncthreads();
    if (wid == 0u) {
        float t = warp_reduce_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = rsqrtf(t + 1e-12f);
    }
    __syncthreads();
    float inv = sm[0];
    for (unsigned long long d = tid; d < D; d += 256ULL) xn[r * D + d] = x[r * D + d] * inv;
}

// 5b. DINOv2/v3 KoLeo per-row loss over pre-normalized Gram matrix G = Xn @ Xn^T ([N, N])
__global__ void synop_dino_koleo_from_gram(
    const float* __restrict__ gram,
    float* __restrict__ out_row_loss,
    unsigned long long N,
    unsigned long long eps_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x;
    if (i >= N) return;
    unsigned int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    float eps = __uint_as_float((unsigned int)eps_bits);
    __shared__ float sm[8];

    float max_cos = -2.0f;
    for (unsigned long long j = tid; j < N; j += 256ULL) {
        if (j != i) {
            float c = gram[i * N + j];
            if (c > max_cos) max_cos = c;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) max_cos = fmaxf(max_cos, __shfl_xor_sync(0xFFFFFFFFu, max_cos, off));
    if (lane == 0u) sm[wid] = max_cos;
    __syncthreads();
    if (wid == 0u) {
        float t = (lane < 8u) ? sm[lane] : -2.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, off));
        if (lane == 0u) {
            float min_d2 = fmaxf(2.0f - 2.0f * t, 0.0f);
            out_row_loss[i] = -logf(sqrtf(min_d2) + eps);
        }
    }
}

// 6a. GPU Global Max Reduction (1 block, 256 threads) — removes host sync from Sinkhorn-Knopp!
__global__ void synop_global_max_f32(
    const float* __restrict__ x,
    float* __restrict__ out_max,
    unsigned long long total
) {
    unsigned int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    __shared__ float sm[8];
    float mx = -3.402823466e+38f;
    for (unsigned long long i = tid; i < total; i += 256ULL) {
        float v = x[i];
        if (v > mx) mx = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0u) sm[wid] = mx;
    __syncthreads();
    if (wid == 0u) {
        float t = (lane < 8u) ? sm[lane] : -3.402823466e+38f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, off));
        if (lane == 0u) out_max[0] = t;
    }
}

// 6b. DINOv2/v3 Sinkhorn-Knopp Init reading max directly from GPU scalar buffer (zero host sync!)
__global__ void synop_dino_sk_init(
    const float* __restrict__ logits,
    const float* __restrict__ max_buf,
    float* __restrict__ q_mat,
    unsigned long long N,
    unsigned long long K,
    unsigned long long inv_temp_bits
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= N * K) return;
    float inv_t = __uint_as_float((unsigned int)inv_temp_bits);
    float mx    = max_buf[0];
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

// ============================================================================
// Backward Kernels (Vision / DiT / SAM / Detection)
// ============================================================================

// B1. AdaLN-Zero Backward:
//     y = LN(x) * (1 + scale) + shift; out = has_gate ? (res + gate * y) : y
//     Grid: (N), Block: 256. Accumulates dshift/dscale/dgate via atomicAdd when bcast_cond=1.
__global__ void synop_adaln_zero_bwd(
    const void* __restrict__ grad_out,
    const void* __restrict__ x,
    const void* __restrict__ shift,
    const void* __restrict__ scale,
    const void* __restrict__ gate,
    void* __restrict__ dx,
    void* __restrict__ dshift,
    void* __restrict__ dscale,
    void* __restrict__ dgate,
    unsigned long long N,
    unsigned long long D,
    unsigned long long eps_bits,
    unsigned long long has_gate,
    unsigned long long bcast_cond,
    unsigned long long dt_u64
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= N) return;
    unsigned int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    unsigned int dt = (unsigned int)dt_u64;
    float eps = __uint_as_float((unsigned int)eps_bits);
    unsigned long long base = row * D;
    unsigned long long cbase = bcast_cond ? 0ULL : base;

    __shared__ float sm[8];
    float sum = 0.0f;
    for (unsigned long long d = tid; d < D; d += 256ULL) sum += synop_load_typed(x, base + d, dt);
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
        float df = synop_load_typed(x, base + d, dt) - mean;
        var = fmaf(df, df, var);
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

    float sum_dxn = 0.0f, sum_dxn_xn = 0.0f;
    for (unsigned long long d = tid; d < D; d += 256ULL) {
        float go = synop_load_typed(grad_out, base + d, dt);
        float xn = (synop_load_typed(x, base + d, dt) - mean) * inv_std;
        float sc = synop_load_typed(scale, cbase + d, dt);
        float sh = synop_load_typed(shift, cbase + d, dt);
        float y = fmaf(xn, 1.0f + sc, sh);
        float dy = go;
        if (has_gate) {
            float g = synop_load_typed(gate, cbase + d, dt);
            dy = go * g;
            float dg = go * y;
            if (bcast_cond) atomicAdd(&((float*)dgate)[d], dg);
            else synop_store_typed(dgate, base + d, dg, dt);
        }
        if (bcast_cond) {
            atomicAdd(&((float*)dshift)[d], dy);
            atomicAdd(&((float*)dscale)[d], dy * xn);
        } else {
            synop_store_typed(dshift, base + d, dy, dt);
            synop_store_typed(dscale, base + d, dy * xn, dt);
        }
        float dxn = dy * (1.0f + sc);
        sum_dxn += dxn;
        sum_dxn_xn = fmaf(dxn, xn, sum_dxn_xn);
    }
    sum_dxn = warp_reduce_sum(sum_dxn);
    if (lane == 0u) sm[wid] = sum_dxn;
    __syncthreads();
    if (wid == 0u) {
        float t = warp_reduce_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = t / (float)D;
    }
    __syncthreads();
    float m_dxn = sm[0];

    sum_dxn_xn = warp_reduce_sum(sum_dxn_xn);
    if (lane == 0u) sm[wid] = sum_dxn_xn;
    __syncthreads();
    if (wid == 0u) {
        float t = warp_reduce_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) sm[0] = t / (float)D;
    }
    __syncthreads();
    float m_dxn_xn = sm[0];

    for (unsigned long long d = tid; d < D; d += 256ULL) {
        float go = synop_load_typed(grad_out, base + d, dt);
        float xn = (synop_load_typed(x, base + d, dt) - mean) * inv_std;
        float sc = synop_load_typed(scale, cbase + d, dt);
        float dy = has_gate ? (go * synop_load_typed(gate, cbase + d, dt)) : go;
        float dxn = dy * (1.0f + sc);
        float dx_val = (dxn - m_dxn - xn * m_dxn_xn) * inv_std;
        synop_store_typed(dx, base + d, dx_val, dt);
    }
}

// B2. 3D mRoPE Backward (inverse rotation R(-theta) = R(theta)^T)
__global__ void synop_mrope_3d_bwd(
    const void* __restrict__ grad_out,
    const float* __restrict__ pos_t,
    const float* __restrict__ pos_h,
    const float* __restrict__ pos_w,
    void* __restrict__ dx,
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
    if (idx >= B_sz * H * S * half_d) return;

    unsigned long long p = idx % half_d;
    unsigned long long tmp = idx / half_d;
    unsigned long long s = tmp % S;
    unsigned long long bh = tmp / S;
    unsigned long long bi = bh / H;
    unsigned int dt = (unsigned int)dt_u64;
    float theta_base = __uint_as_float((unsigned int)theta_bits);

    float pos;
    unsigned long long local_p, sec_pairs;
    if (p < pairs_t) {
        pos = pos_t[bi * S + s]; local_p = p; sec_pairs = pairs_t;
    } else if (p < pairs_t + pairs_h) {
        pos = pos_h[bi * S + s]; local_p = p - pairs_t; sec_pairs = pairs_h;
    } else {
        pos = pos_w[bi * S + s]; local_p = p - (pairs_t + pairs_h); sec_pairs = half_d - (pairs_t + pairs_h);
    }
    float freq = powf(theta_base, -((float)local_p / (float)(sec_pairs > 0ULL ? sec_pairs : 1ULL)));
    float s_a, c_a;
    __sincosf(pos * freq, &s_a, &c_a);

    unsigned long long elem0 = (bh * S + s) * D + (p << 1);
    float g0 = synop_load_typed(grad_out, elem0, dt);
    float g1 = synop_load_typed(grad_out, elem0 + 1ULL, dt);
    synop_store_typed(dx, elem0,        g0 * c_a + g1 * s_a, dt);
    synop_store_typed(dx, elem0 + 1ULL, -g0 * s_a + g1 * c_a, dt);
}

// B3. RoIAlign 2D Backward (atomicAdd bilinear scatter to grad_input)
__global__ void synop_roi_align_2d_bwd(
    const float* __restrict__ grad_out,
    const float* __restrict__ rois,
    float* __restrict__ grad_in,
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
    if (idx >= M * C * OH * OW) return;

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

    float bin_w = fmaxf(x2 - x1, 0.0f) / (float)OW;
    float bin_h = fmaxf(y2 - y1, 0.0f) / (float)OH;
    int sr_h = (sampling_ratio > 0ULL) ? (int)sampling_ratio : (int)ceilf(bin_h);
    int sr_w = (sampling_ratio > 0ULL) ? (int)sampling_ratio : (int)ceilf(bin_w);
    if (sr_h < 1) sr_h = 1;
    if (sr_w < 1) sr_w = 1;

    float g_val = grad_out[idx] / (float)(sr_h * sr_w);
    float* g_feat = grad_in + ((unsigned long long)bi * C + c) * H * W;
    for (int iy = 0; iy < sr_h; ++iy) {
        float y = y1 + (float)ph * bin_h + ((float)iy + 0.5f) * bin_h / (float)sr_h;
        if (y < -1.0f || y > (float)H) continue;
        if (y <= 0.0f) y = 0.0f;
        int y_lo = (int)y, y_hi = y_lo + 1;
        if (y_lo >= (int)H - 1) { y_lo = y_hi = (int)H - 1; y = (float)y_lo; }
        float ly = y - (float)y_lo, hy = 1.0f - ly;
        for (int ix = 0; ix < sr_w; ++ix) {
            float x = x1 + (float)pw * bin_w + ((float)ix + 0.5f) * bin_w / (float)sr_w;
            if (x < -1.0f || x > (float)W) continue;
            if (x <= 0.0f) x = 0.0f;
            int x_lo = (int)x, x_hi = x_lo + 1;
            if (x_lo >= (int)W - 1) { x_lo = x_hi = (int)W - 1; x = (float)x_lo; }
            float lx = x - (float)x_lo, hx = 1.0f - lx;
            atomicAdd(&g_feat[(unsigned long long)y_lo * W + (unsigned long long)x_lo], g_val * hy * hx);
            atomicAdd(&g_feat[(unsigned long long)y_lo * W + (unsigned long long)x_hi], g_val * hy * lx);
            atomicAdd(&g_feat[(unsigned long long)y_hi * W + (unsigned long long)x_lo], g_val * ly * hx);
            atomicAdd(&g_feat[(unsigned long long)y_hi * W + (unsigned long long)x_hi], g_val * ly * lx);
        }
    }
}

// B4a. 2D NATTEN Backward Pass 1: computes dQ [BH, Ht, Wt, D], LSE [BH, HW], D_dot [BH, HW]
//      Grid: (BH, ceil(HW / 4)), Block: (32, 4)
__global__ void synop_natten_2d_bwd_dq(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const void* __restrict__ O,
    const void* __restrict__ dO,
    void* __restrict__ dQ,
    float* __restrict__ LSE,
    float* __restrict__ D_dot,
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
    unsigned int lane = threadIdx.x, wid = threadIdx.y;
    unsigned long long pix = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    unsigned long long hw = Ht * Wt;
    if (pix >= hw) return;

    long long y = (long long)(pix / Wt), x = (long long)(pix % Wt);
    long long rad = (long long)(kernel_size >> 1);
    unsigned int dt = (unsigned int)dt_u64, d_dim = (unsigned int)D;
    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned long long q_off = (bh * hw + pix) * D;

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

    long long y0 = (y - rad < 0) ? 0 : (y - rad);
    long long y1 = (y + rad >= (long long)Ht) ? ((long long)Ht - 1) : (y + rad);
    long long x0 = (x - rad < 0) ? 0 : (x - rad);
    long long x1 = (x + rad >= (long long)Wt) ? ((long long)Wt - 1) : (x + rad);
    unsigned long long bh_off = bh * hw * D;

    // Pass 1: compute LSE
    float m_i = -3.402823466e+38f, l_i = 0.0f;
    for (long long ny = y0; ny <= y1; ++ny) {
        for (long long nx = x0; nx <= x1; ++nx) {
            unsigned long long k_off = bh_off + ((unsigned long long)ny * Wt + (unsigned long long)nx) * D;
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
    float lse = m_i + logf(fmaxf(l_i, 1e-20f));
    if (lane == 0u) {
        LSE[bh * hw + pix] = lse;
        D_dot[bh * hw + pix] = di_dot;
    }

    // Pass 2: accumulate dQ
    for (long long ny = y0; ny <= y1; ++ny) {
        for (long long nx = x0; nx <= x1; ++nx) {
            unsigned long long k_off = bh_off + ((unsigned long long)ny * Wt + (unsigned long long)nx) * D;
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
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        if (di < d_dim) synop_store_typed(dQ, q_off + di, dq_acc[e], dt);
    }
}

// B4b. 2D NATTEN Backward Pass 2 (Zero-atomicAdd symmetric reverse window): computes dK, dV
__global__ void synop_natten_2d_bwd_dkv(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const void* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_dot,
    void* __restrict__ dK,
    void* __restrict__ dV,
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
    unsigned int lane = threadIdx.x, wid = threadIdx.y;
    unsigned long long kpix = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    unsigned long long hw = Ht * Wt;
    if (kpix >= hw) return;

    long long ky = (long long)(kpix / Wt), kx = (long long)(kpix % Wt);
    long long rad = (long long)(kernel_size >> 1);
    unsigned int dt = (unsigned int)dt_u64, d_dim = (unsigned int)D;
    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned long long k_off = (bh * hw + kpix) * D;

    float kv[4], vv[4], dk_acc[4], dv_acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        kv[e] = (di < d_dim) ? synop_load_typed(K, k_off + di, dt) : 0.0f;
        vv[e] = (di < d_dim) ? synop_load_typed(V, k_off + di, dt) : 0.0f;
        dk_acc[e] = 0.0f;
        dv_acc[e] = 0.0f;
    }

    long long y0 = (ky - rad < 0) ? 0 : (ky - rad);
    long long y1 = (ky + rad >= (long long)Ht) ? ((long long)Ht - 1) : (ky + rad);
    long long x0 = (kx - rad < 0) ? 0 : (kx - rad);
    long long x1 = (kx + rad >= (long long)Wt) ? ((long long)Wt - 1) : (kx + rad);
    unsigned long long bh_off = bh * hw * D;

    for (long long qy = y0; qy <= y1; ++qy) {
        for (long long qx = x0; qx <= x1; ++qx) {
            unsigned long long qpix = (unsigned long long)qy * Wt + (unsigned long long)qx;
            unsigned long long q_off = bh_off + qpix * D;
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
            float p_val = __expf(qk * scale - LSE[bh * hw + qpix]);
            float ds = p_val * (dp - D_dot[bh * hw + qpix]) * scale;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                dv_acc[e] = fmaf(p_val, dov[e], dv_acc[e]);
                dk_acc[e] = fmaf(ds, qv[e], dk_acc[e]);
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
