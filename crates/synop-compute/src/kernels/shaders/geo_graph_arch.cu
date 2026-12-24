// 3D PointCloud / GNN / SciML GPU Kernels (PointNet++ / PyG / FNO2D):
//   - 3D/N-D K-Nearest Neighbors (kNN)
//   - 3D Farthest Point Sampling (FPS)
//   - 3D Ball Query
//   - GNN Message-Passing Scatter-Add
//   - GNN Segment-Softmax (in-place exp/div, zero extra edge buffer)
//   - 2D FNO Spectral Mode Complex Multiply
//
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1a. Warp-Parallel 3D/N-D kNN (1 warp = 32 lanes per query point, M <= 1024, K <= 32)
//     Grid: (B, ceil(N / 4)), Block: (32, 4) — saturates all SMs + 32-way parallel distance & warp-argmin!
__global__ void synop_knn_warp_fast(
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
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned long long ni = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    if (bi >= B_sz || ni >= N) return;

    const float* q_ptr = query + (bi * N + ni) * D;
    const float* s_base = support + bi * M * D;

    float d_reg[32];
    int n_local = 0;
    if (D == 3ULL) {
        float qx = q_ptr[0], qy = q_ptr[1], qz = q_ptr[2];
        for (unsigned long long mi = (unsigned long long)lane; mi < M; mi += 32ULL) {
            float dx = qx - s_base[mi * 3ULL + 0ULL];
            float dy = qy - s_base[mi * 3ULL + 1ULL];
            float dz = qz - s_base[mi * 3ULL + 2ULL];
            d_reg[n_local++] = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
        }
    } else {
        for (unsigned long long mi = (unsigned long long)lane; mi < M; mi += 32ULL) {
            const float* s_ptr = s_base + mi * D;
            float d2 = 0.0f;
            for (unsigned long long d = 0ULL; d < D; ++d) {
                float diff = q_ptr[d] - s_ptr[d];
                d2 = fmaf(diff, diff, d2);
            }
            d_reg[n_local++] = d2;
        }
    }

    unsigned long long o_base = (bi * N + ni) * K;
    for (unsigned long long ki = 0ULL; ki < K; ++ki) {
        float best_d = 3.402823466e+38f;
        int best_slot = -1;
        for (int s = 0; s < n_local; ++s) {
            if (d_reg[s] < best_d) {
                best_d = d_reg[s];
                best_slot = s;
            }
        }
        int best_mi = (best_slot >= 0) ? (best_slot * 32 + (int)lane) : 2147483647;
        float wd = best_d;
        int wmi = best_mi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float od = __shfl_xor_sync(0xFFFFFFFFu, wd, off);
            int omi  = __shfl_xor_sync(0xFFFFFFFFu, wmi, off);
            if (od < wd || (od == wd && omi < wmi)) {
                wd = od;
                wmi = omi;
            }
        }
        if (lane == 0u) {
            out_idx[o_base + ki] = wmi;
            out_dist[o_base + ki] = wd;
        }
        if (best_mi == wmi && best_slot >= 0) {
            d_reg[best_slot] = 3.402823466e+38f;
        }
    }
}

// 1b. General 3D/N-D PointCloud K-Nearest Neighbors (fallback for M > 1024, K <= 32)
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
    unsigned int tid = threadIdx.x;
    unsigned long long ni = (unsigned long long)blockIdx.y * 64ULL + (unsigned long long)tid;
    if (bi >= B_sz) return;

    const float* s_base = support + bi * M * D;

    if (D == 3ULL) {
        __shared__ float sm_x[64];
        __shared__ float sm_y[64];
        __shared__ float sm_z[64];

        float qx = 0.0f, qy = 0.0f, qz = 0.0f;
        bool active = (ni < N);
        if (active) {
            const float* q_ptr = query + (bi * N + ni) * 3ULL;
            qx = q_ptr[0]; qy = q_ptr[1]; qz = q_ptr[2];
        }

        float best_d[32];
        int best_i[32];
        for (unsigned long long ki = 0ULL; ki < K; ++ki) {
            best_d[ki] = 3.402823466e+38f;
            best_i[ki] = -1;
        }
        unsigned long long k_last = K - 1ULL;

        for (unsigned long long m0 = 0ULL; m0 < M; m0 += 64ULL) {
            unsigned long long m_idx = m0 + (unsigned long long)tid;
            if (m_idx < M) {
                sm_x[tid] = s_base[m_idx * 3ULL + 0ULL];
                sm_y[tid] = s_base[m_idx * 3ULL + 1ULL];
                sm_z[tid] = s_base[m_idx * 3ULL + 2ULL];
            }
            __syncthreads();
            if (active) {
                unsigned long long tile_len = (M - m0 < 64ULL) ? (M - m0) : 64ULL;
                for (unsigned long long t = 0ULL; t < tile_len; ++t) {
                    float dx = qx - sm_x[t];
                    float dy = qy - sm_y[t];
                    float dz = qz - sm_z[t];
                    float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
                    if (d2 < best_d[k_last]) {
                        unsigned long long pos = k_last;
                        while (pos > 0ULL && d2 < best_d[pos - 1ULL]) {
                            best_d[pos] = best_d[pos - 1ULL];
                            best_i[pos] = best_i[pos - 1ULL];
                            --pos;
                        }
                        best_d[pos] = d2;
                        best_i[pos] = (int)(m0 + t);
                    }
                }
            }
            __syncthreads();
        }
        if (active) {
            unsigned long long o_base = (bi * N + ni) * K;
            for (unsigned long long ki = 0ULL; ki < K; ++ki) {
                out_idx[o_base + ki] = best_i[ki];
                out_dist[o_base + ki] = best_d[ki];
            }
        }
        return;
    }

    if (ni >= N) return;
    float best_d[32];
    int best_i[32];
    for (unsigned long long ki = 0ULL; ki < K; ++ki) {
        best_d[ki] = 3.402823466e+38f;
        best_i[ki] = -1;
    }
    const float* q_ptr = query + (bi * N + ni) * D;
    for (unsigned long long mi = 0ULL; mi < M; ++mi) {
        const float* s_ptr = s_base + mi * D;
        float d2 = 0.0f;
        for (unsigned long long d = 0ULL; d < D; ++d) {
            float diff = q_ptr[d] - s_ptr[d];
            d2 = fmaf(diff, diff, d2);
        }
        if (d2 < best_d[K - 1ULL]) {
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

// 2. 3D PointCloud Farthest Point Sampling (FPS)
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
    unsigned int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const float* pts = points + bi * N * 3ULL;
    float* md = min_dists + bi * N;

    for (unsigned long long i = tid; i < N; i += 256ULL) md[i] = 3.402823466e+38f;
    __syncthreads();

    __shared__ int cur_best;
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    if (tid == 0u) { cur_best = 0; out_idx[bi * M] = 0; }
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
            float cur = fminf(md[i], dx * dx + dy * dy + dz * dz);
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

// 3. 3D Ball Query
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

// 4. GNN Message-Passing Scatter-Add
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

// 5. GNN Segment-Softmax (in-place exp -> div on `out`, eliminating extra edge buffer)
__global__ void synop_seg_max_f32(
    const float* __restrict__ src,
    const int* __restrict__ idx,
    int* __restrict__ seg_max_bits,
    unsigned long long E,
    unsigned long long S
) {
    unsigned long long e = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (e >= E) return;
    int seg = idx[e];
    if (seg < 0 || (unsigned long long)seg >= S) return;
    float v = src[e];
    int* addr = &seg_max_bits[seg];
    int old = *addr, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= v) break;
        old = atomicCAS(addr, assumed, __float_as_int(v));
    } while (assumed != old);
}

__global__ void synop_seg_exp_sum_f32(
    const float* __restrict__ src,
    const int* __restrict__ idx,
    const int* __restrict__ seg_max_bits,
    float* __restrict__ out_exp,
    float* __restrict__ seg_sum,
    unsigned long long E,
    unsigned long long S
) {
    unsigned long long e = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (e >= E) return;
    int seg = idx[e];
    if (seg < 0 || (unsigned long long)seg >= S) { out_exp[e] = 0.0f; return; }
    float ev = __expf(src[e] - __int_as_float(seg_max_bits[seg]));
    out_exp[e] = ev;
    atomicAdd(&seg_sum[seg], ev);
}

__global__ void synop_seg_div_inplace_f32(
    float* __restrict__ out_exp,
    const int* __restrict__ idx,
    const float* __restrict__ seg_sum,
    unsigned long long E,
    unsigned long long S
) {
    unsigned long long e = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (e >= E) return;
    int seg = idx[e];
    if (seg < 0 || (unsigned long long)seg >= S) { out_exp[e] = 0.0f; return; }
    float s = seg_sum[seg];
    out_exp[e] = (s > 1e-12f) ? (out_exp[e] / s) : 0.0f;
}

// 6. 2D FNO Spectral Mode Complex Multiply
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

// ============================================================================
// Backward Kernels (GNN Segment-Softmax & FNO2D Spectral Conv)
// ============================================================================

// B1a. GNN Segment-Softmax Backward pass 1: seg_dot[seg] = sum_{e in seg} grad_out[e] * y[e]
__global__ void synop_seg_sm_bwd_dot_f32(
    const float* __restrict__ grad_out,
    const float* __restrict__ y,
    const int* __restrict__ idx,
    float* __restrict__ seg_dot,
    unsigned long long E,
    unsigned long long S
) {
    unsigned long long e = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (e >= E) return;
    int seg = idx[e];
    if (seg >= 0 && (unsigned long long)seg < S) {
        atomicAdd(&seg_dot[seg], grad_out[e] * y[e]);
    }
}

// B1b. GNN Segment-Softmax Backward pass 2: d_src[e] = y[e] * (grad_out[e] - seg_dot[idx[e]])
__global__ void synop_seg_sm_bwd_out_f32(
    const float* __restrict__ grad_out,
    const float* __restrict__ y,
    const int* __restrict__ idx,
    const float* __restrict__ seg_dot,
    float* __restrict__ d_src,
    unsigned long long E,
    unsigned long long S
) {
    unsigned long long e = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (e >= E) return;
    int seg = idx[e];
    if (seg < 0 || (unsigned long long)seg >= S) { d_src[e] = 0.0f; return; }
    d_src[e] = y[e] * (grad_out[e] - seg_dot[seg]);
}

// B2a. FNO2D Spectral Backward w.r.t. x_ft:
//      d_x_ft[b, ci, m1, m2] = sum_co g_ft[b, co, m1, m2] * conj(w[co, ci, m1, m2])
//      (irfft2 adjoint scaling: non-DC/Nyquist v-modes are weighted by 1/2 in rfft2->irfft2 pair,
//       handled cleanly by scaling g_ft with (v==0 || (even_w && v==w/2) ? 1 : 0.5) before conj mul!)
__global__ void synop_fno2d_bwd_dx_ft(
    const float* __restrict__ g_ft,
    const float* __restrict__ w_re,
    const float* __restrict__ w_im,
    float* __restrict__ dx_ft,
    unsigned long long B_sz,
    unsigned long long Cin,
    unsigned long long Cout,
    unsigned long long H,
    unsigned long long W_f,
    unsigned long long M1,
    unsigned long long M2
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= B_sz * Cin * M1 * M2) return;
    unsigned long long m2 = idx % M2;
    unsigned long long tmp = idx / M2;
    unsigned long long m1 = tmp % M1;
    tmp /= M1;
    unsigned long long ci = tmp % Cin;
    unsigned long long bi = tmp / Cin;

    float ar = 0.0f, ai = 0.0f;
    for (unsigned long long co = 0ULL; co < Cout; ++co) {
        unsigned long long g_off = (((bi * Cout + co) * H + m1) * W_f + m2) * 2ULL;
        unsigned long long w_off = (((co * Cin + ci) * M1 + m1) * M2 + m2);
        float gr = g_ft[g_off], gi = g_ft[g_off + 1ULL];
        float wr = w_re[w_off], wi = w_im[w_off];
        // g * conj(w) = (gr + i*gi)(wr - i*wi) = (gr*wr + gi*wi) + i*(gi*wr - gr*wi)
        ar = fmaf(gr, wr, fmaf(gi, wi, ar));
        ai = fmaf(gi, wr, fmaf(-gr, wi, ai));
    }
    unsigned long long x_off = (((bi * Cin + ci) * H + m1) * W_f + m2) * 2ULL;
    dx_ft[x_off] = ar;
    dx_ft[x_off + 1ULL] = ai;
}

// B2b. FNO2D Spectral Backward w.r.t. weights w_re, w_im [Cout, Cin, M1, M2]:
//      For real loss L = sum g_out * irfft2(y_ft):
//      dL/dw_re = mult * Re(conj(x_ft) * g_ft) / (H*W)
//      dL/dw_im = mult * Im(conj(x_ft) * g_ft) / (H*W)  (Wait: y = x*w -> dy/dw_re = x, dy/dw_im = i*x)
//      With Hermitian symmetry weight `mult` (1 for DC/Nyquist v, 2 for interior v):
//      dL/dw_re = sum_b (mult / (H*W)) * (gr*xr + gi*xi)
//      dL/dw_im = sum_b (mult / (H*W)) * (gi*xr - gr*xi)
__global__ void synop_fno2d_bwd_dw(
    const float* __restrict__ x_ft,
    const float* __restrict__ g_ft,
    float* __restrict__ dw_re,
    float* __restrict__ dw_im,
    unsigned long long B_sz,
    unsigned long long Cin,
    unsigned long long Cout,
    unsigned long long H,
    unsigned long long W,
    unsigned long long W_f,
    unsigned long long M1,
    unsigned long long M2
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= Cout * Cin * M1 * M2) return;
    unsigned long long m2 = idx % M2;
    unsigned long long tmp = idx / M2;
    unsigned long long m1 = tmp % M1;
    tmp /= M1;
    unsigned long long ci = tmp % Cin;
    unsigned long long co = tmp / Cin;

    float mult = (m2 == 0ULL || ((W & 1ULL) == 0ULL && m2 == (W >> 1))) ? 1.0f : 2.0f;
    float sc = mult / (float)(H * W);
    float ar = 0.0f, ai = 0.0f;
    for (unsigned long long bi = 0ULL; bi < B_sz; ++bi) {
        unsigned long long x_off = (((bi * Cin + ci) * H + m1) * W_f + m2) * 2ULL;
        unsigned long long g_off = (((bi * Cout + co) * H + m1) * W_f + m2) * 2ULL;
        float xr = x_ft[x_off], xi = x_ft[x_off + 1ULL];
        float gr = g_ft[g_off], gi = g_ft[g_off + 1ULL];
        ar = fmaf(gr, xr, fmaf(gi, xi, ar));
        ai = fmaf(gi, xr, fmaf(-gr, xi, ai));
    }
    dw_re[idx] = ar * sc;
    dw_im[idx] = ai * sc;
}

} // extern "C"
