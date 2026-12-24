// GPU-native CUDA backward kernels for mHC Sinkhorn Residual, DINOv2/3 KoLeo Loss, and MoE SwiGLU FFN.
// Prepended with `common_ptx.cuh` via `cuda_common::compile_cuda_with_common`.

extern "C" {

// 1a. mHC Sinkhorn Backward: dstreams[n, j, d] = sum_i H[i, j] * go[n, i, d]
__global__ void synop_mhc_bwd_dx_f32(
    const float* __restrict__ go,
    const float* __restrict__ H,
    float* __restrict__ dx,
    unsigned long long n,
    unsigned long long m,
    unsigned long long d
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n * m * d;
    if (idx >= total) return;
    unsigned long long di = idx % d;
    unsigned long long tmp = idx / d;
    unsigned long long j = tmp % m;
    unsigned long long ni = tmp / m;
    float acc = 0.0f;
    for (unsigned long long i = 0; i < m; ++i) {
        acc = fmaf(H[i * m + j], go[(ni * m + i) * d + di], acc);
    }
    dx[idx] = acc;
}

// 1b. mHC Sinkhorn Backward: dH[i, j] = sum_{n, d} go[n, i, d] * streams[n, j, d]
// Grid = (m * m, 1, 1), Block = (256, 1, 1)
__global__ void synop_mhc_bwd_dh_f32(
    const float* __restrict__ go,
    const float* __restrict__ streams,
    float* __restrict__ dH,
    unsigned long long n,
    unsigned long long m,
    unsigned long long d
) {
    unsigned long long ij = (unsigned long long)blockIdx.x;
    unsigned long long i = ij / m;
    unsigned long long j = ij % m;
    unsigned long long nd = n * d;
    float acc = 0.0f;
    for (unsigned long long idx = (unsigned long long)threadIdx.x; idx < nd; idx += (unsigned long long)blockDim.x) {
        unsigned long long ni = idx / d;
        unsigned long long di = idx % d;
        acc = fmaf(go[(ni * m + i) * d + di], streams[(ni * m + j) * d + di], acc);
    }
    // Warp + block reduction
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) dH[ij] = v;
    }
}

// 2a. DINO KoLeo Normalize: u[i, k] = x[i, k] / sqrt(sum x^2 + 1e-12), inv_norm[i]
__global__ void synop_koleo_norm_f32(
    const float* __restrict__ x,
    float* __restrict__ u,
    float* __restrict__ inv_norm,
    unsigned long long n,
    unsigned long long d
) {
    unsigned long long i = (unsigned long long)blockIdx.x;
    if (i >= n) return;
    float ns = 0.0f;
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < d; k += (unsigned long long)blockDim.x) {
        float v = x[i * d + k];
        ns = fmaf(v, v, ns);
    }
    for (int off = 16; off > 0; off >>= 1) ns += __shfl_down_sync(0xFFFFFFFFu, ns, off);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = ns;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) smem[0] = rsqrtf(v + 1e-12f);
    }
    __syncthreads();
    float inv = smem[0];
    if (threadIdx.x == 0) inv_norm[i] = inv;
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < d; k += (unsigned long long)blockDim.x) {
        u[i * d + k] = x[i * d + k] * inv;
    }
}

// 2b. DINO KoLeo NN + du accumulation (1 block per row i; finds best_j, computes loss_row[i], scatters du)
__global__ void synop_koleo_bwd_du_f32(
    const float* __restrict__ u,
    float* __restrict__ du,
    float* __restrict__ loss_rows,
    unsigned long long n,
    unsigned long long d,
    unsigned long long eps_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x;
    if (i >= n) return;
    float eps = __uint_as_float((unsigned int)eps_bits);
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ float smem[8];
    __shared__ float best_d2_s;
    __shared__ unsigned long long best_j_s;
    if (tid == 0) {
        best_d2_s = 1e30f;
        best_j_s = 0ULL;
    }
    __syncthreads();

    for (unsigned long long j = 0; j < n; ++j) {
        if (j == i) continue;
        float dot = 0.0f;
        for (unsigned long long k = (unsigned long long)tid; k < d; k += (unsigned long long)blockDim.x) {
            dot = fmaf(u[i * d + k], u[j * d + k], dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0) smem[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) {
                float d2 = fmaxf(2.0f - 2.0f * v, 0.0f);
                if (d2 < best_d2_s) {
                    best_d2_s = d2;
                    best_j_s = j;
                }
            }
        }
        __syncthreads();
    }

    float min_d2 = best_d2_s;
    unsigned long long best_j = best_j_s;
    float dist = sqrtf(min_d2);
    if (tid == 0) {
        loss_rows[i] = -logf(dist + eps) / (float)n;
    }
    if (min_d2 > 0.0f) {
        float coeff = (1.0f / (float)n) / ((dist + eps) * fmaxf(dist, 1e-12f));
        for (unsigned long long k = (unsigned long long)tid; k < d; k += (unsigned long long)blockDim.x) {
            float uik = u[i * d + k];
            float ujk = u[best_j * d + k];
            atomicAdd(&du[i * d + k], coeff * ujk);
            atomicAdd(&du[best_j * d + k], coeff * uik);
        }
    }
}

// 2c. DINO KoLeo L2-norm VJP: dx[i, k] = (du[i, k] - <du_i, u_i> * u[i, k]) * inv_norm[i]
__global__ void synop_koleo_bwd_dx_f32(
    const float* __restrict__ u,
    const float* __restrict__ du,
    const float* __restrict__ inv_norm,
    float* __restrict__ dx,
    unsigned long long n,
    unsigned long long d
) {
    unsigned long long i = (unsigned long long)blockIdx.x;
    if (i >= n) return;
    float dot = 0.0f;
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < d; k += (unsigned long long)blockDim.x) {
        dot = fmaf(du[i * d + k], u[i * d + k], dot);
    }
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float d_val = smem[0];
    float inv = inv_norm[i];
    for (unsigned long long k = (unsigned long long)threadIdx.x; k < d; k += (unsigned long long)blockDim.x) {
        dx[i * d + k] = (du[i * d + k] - d_val * u[i * d + k]) * inv;
    }
}

// 3. MoE SwiGLU FFN Backward (1 block per (tok, ki) active expert assignment)
// Computes exact dx, dw_gate, dw_up, dw_down, dtopk_weights on GPU with zero host round-trip.
__global__ void synop_moe_swiglu_bwd_f32(
    const float* __restrict__ go,
    const float* __restrict__ x,
    const float* __restrict__ w_gate,
    const float* __restrict__ w_up,
    const float* __restrict__ w_down,
    const float* __restrict__ topk_weights,
    const int* __restrict__ topk_ids,
    float* __restrict__ dx,
    float* __restrict__ dw_gate,
    float* __restrict__ dw_up,
    float* __restrict__ dw_down,
    float* __restrict__ dtopk_weights,
    unsigned long long n,
    unsigned long long d,
    unsigned long long inter,
    unsigned long long k_top
) {
    unsigned long long pair_id = (unsigned long long)blockIdx.x;
    unsigned long long tok = pair_id / k_top;
    unsigned long long ki = pair_id % k_top;
    if (tok >= n) return;

    unsigned long long ei = (unsigned long long)topk_ids[pair_id];
    float w = topk_weights[pair_id];
    const float* xr = x + tok * d;
    const float* gor = go + tok * d;

    extern __shared__ float dyn_smem[];
    float* g_s = dyn_smem;                 // [inter]
    float* u_s = dyn_smem + inter;         // [inter]
    float* h_s = dyn_smem + 2 * inter;     // [inter]
    float* dh_s = dyn_smem + 3 * inter;    // [inter]

    // 1. Forward recompute g, u, h = silu(g) * u
    for (unsigned long long i = (unsigned long long)threadIdx.x; i < inter; i += (unsigned long long)blockDim.x) {
        float g = 0.0f, u = 0.0f;
        unsigned long long w_off = (ei * inter + i) * d;
        for (unsigned long long j = 0; j < d; ++j) {
            float xv = xr[j];
            g = fmaf(xv, w_gate[w_off + j], g);
            u = fmaf(xv, w_up[w_off + j], u);
        }
        g_s[i] = g;
        u_s[i] = u;
        float sig = 1.0f / (1.0f + __expf(-g));
        h_s[i] = (g * sig) * u;
        dh_s[i] = 0.0f;
    }
    __syncthreads();

    // 2. dtopk_weights & dw_down & dh
    float dw_local = 0.0f;
    for (unsigned long long j = (unsigned long long)threadIdx.x; j < d; j += (unsigned long long)blockDim.x) {
        unsigned long long wd_off = (ei * d + j) * inter;
        float yj = 0.0f;
        for (unsigned long long i = 0; i < inter; ++i) {
            yj = fmaf(h_s[i], w_down[wd_off + i], yj);
        }
        float gj = gor[j];
        dw_local = fmaf(gj, yj, dw_local);
        float dyj = gj * w;
        for (unsigned long long i = 0; i < inter; ++i) {
            atomicAdd(&dw_down[wd_off + i], dyj * h_s[i]);
            atomicAdd(&dh_s[i], dyj * w_down[wd_off + i]);
        }
    }
    for (int off = 16; off > 0; off >>= 1) dw_local += __shfl_down_sync(0xFFFFFFFFu, dw_local, off);
    __shared__ float r_smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) r_smem[wid] = dw_local;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? r_smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) dtopk_weights[pair_id] = v;
    }
    __syncthreads();

    // 3. SwiGLU backward -> dw_gate, dw_up, dx
    for (unsigned long long i = (unsigned long long)threadIdx.x; i < inter; i += (unsigned long long)blockDim.x) {
        float g = g_s[i];
        float u = u_s[i];
        float sig = 1.0f / (1.0f + __expf(-g));
        float silu_g = g * sig;
        float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
        float dhv = dh_s[i];
        float dg = dhv * u * dsilu_dg;
        float du = dhv * silu_g;
        unsigned long long w_off = (ei * inter + i) * d;
        for (unsigned long long j = 0; j < d; ++j) {
            float xv = xr[j];
            atomicAdd(&dw_gate[w_off + j], dg * xv);
            atomicAdd(&dw_up[w_off + j], du * xv);
            atomicAdd(&dx[tok * d + j], fmaf(dg, w_gate[w_off + j], du * w_up[w_off + j]));
        }
    }
}

} // extern "C"
