// SynOP TileRT: Tile-Level Fused Persistent Decode Megakernels (Zero Intermediate HBM Traffic!)
//
// 1. `synop_tilert_rmsnorm_gemv_bf16`:
//    Fused `RMSNorm(x, w_norm) -> y = x_norm @ W^T (+ residual)` in 1 kernel launch.
//    `x_norm` stays in shared memory (zero HBM write/read between RMSNorm and GEMV!).
//    Grid: (M, ceil(N / 4)), Block: (32, 4) — 4 warps/CTA, each warp computes 1 output channel.
//
// 2. `synop_tilert_rmsnorm_gemv_nvfp4`:
//    Fused `RMSNorm(x, w_norm) -> on-the-fly register E2M1x2+UE4M3 dequant -> y = x_norm @ W_fp4^T (+ residual)`.
//    4x less HBM weight bandwidth than BF16 for decode (M=1..16) on ALL SM 80..120 GPUs!
//
// 3. `synop_tilert_rmsnorm_swiglu_nvfp4`:
//    Fused `RMSNorm(x, w_norm) -> silu(x_norm @ W_gate^T) * (x_norm @ W_up^T)` in 1 kernel launch
//    with on-the-fly NVFP4 register dequantization (zero intermediate HBM for x_norm, gate, or up!).
//
// Requires `common_ptx.cuh` to be prepended.

__device__ __forceinline__ float tilert_e2m1(unsigned int nib) {
    float mag;
    unsigned int m = nib & 7u;
    if (m == 0u) mag = 0.0f;
    else if (m == 1u) mag = 0.5f;
    else if (m == 2u) mag = 1.0f;
    else if (m == 3u) mag = 1.5f;
    else if (m == 4u) mag = 2.0f;
    else if (m == 5u) mag = 3.0f;
    else if (m == 6u) mag = 4.0f;
    else mag = 6.0f;
    return (nib & 8u) ? -mag : mag;
}

__device__ __forceinline__ float tilert_ue4m3_scale(unsigned char b) {
    unsigned int e = (b >> 3) & 0x0Fu;
    float mant = (float)(b & 0x07u) * 0.125f;
    if (e == 0u) return ldexpf(mant, -6);
    return ldexpf(1.0f + mant, (int)e - 7);
}

extern "C" {

// 1. TileRT Fused RMSNorm + BF16 GEMV (+ optional residual add)
// Grid: (M, ceil(N / 4)), Block: (32, 4), SharedMem: K * sizeof(float)
__global__ void synop_tilert_rmsnorm_gemv_bf16(
    const unsigned short* __restrict__ X,       // [M, K] BF16
    const unsigned short* __restrict__ W_norm,  // [K] BF16
    const unsigned short* __restrict__ W_proj,  // [N, K] BF16
    const unsigned short* __restrict__ Resid,   // [M, N] BF16 (used if has_resid)
    unsigned short* __restrict__ Out,           // [M, N] BF16
    unsigned long long M,
    unsigned long long N,
    unsigned long long K,
    unsigned long long eps_bits,
    unsigned long long has_resid
) {
    unsigned long long m = (unsigned long long)blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned int tid  = wid * 32u + lane;
    unsigned long long n_idx = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    if (m >= M) return;

    extern __shared__ float sm_x[];
    const unsigned short* x_row = X + m * K;

    // Tile-level cooperative RMSNorm into SMEM (0 HBM traffic!)
    float sum_sq = 0.0f;
    for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
        float xv = synop_bf16_to_f32(x_row[k]);
        sm_x[k] = xv;
        sum_sq = fmaf(xv, xv, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float sm_warp[4];
    if (lane == 0u) sm_warp[wid] = sum_sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = sm_warp[0] + sm_warp[1] + sm_warp[2] + sm_warp[3];
        float eps = __uint_as_float((unsigned int)eps_bits);
        sm_warp[0] = rsqrtf(tot / (float)K + eps);
    }
    __syncthreads();
    float rstd = sm_warp[0];
    for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
        sm_x[k] *= rstd * synop_bf16_to_f32(W_norm[k]);
    }
    __syncthreads();

    if (n_idx >= N) return;
    const unsigned short* w_row = W_proj + n_idx * K;
    float acc = 0.0f;
    unsigned long long k = (unsigned long long)lane * 4ULL;
    for (; k + 3ULL < K; k += 128ULL) {
        uint2 w4 = *(const uint2*)(w_row + k);
        float w0 = synop_bf16_to_f32((unsigned short)(w4.x & 0xFFFFu));
        float w1 = synop_bf16_to_f32((unsigned short)(w4.x >> 16));
        float w2 = synop_bf16_to_f32((unsigned short)(w4.y & 0xFFFFu));
        float w3 = synop_bf16_to_f32((unsigned short)(w4.y >> 16));
        float4 x4 = *(const float4*)(sm_x + k);
        acc = fmaf(x4.x, w0, acc);
        acc = fmaf(x4.y, w1, acc);
        acc = fmaf(x4.z, w2, acc);
        acc = fmaf(x4.w, w3, acc);
    }
    for (; k < K; k += 32ULL) {
        acc = fmaf(sm_x[k], synop_bf16_to_f32(w_row[k]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_resid) acc += synop_bf16_to_f32(Resid[m * N + n_idx]);
        Out[m * N + n_idx] = synop_f32_to_bf16_rn(acc);
    }
}

// 2. TileRT Fused RMSNorm + NVFP4 (E2M1x2 + UE4M3 blk=16) Register-Dequant Multi-Token GEMV (+ residual)
// Weight-reuse across up to M <= 8 DFlash tokens in 1 single HBM weight pass (8x less HBM traffic for M=8!)
// Grid: (ceil(M / 8), ceil(N / 4)), Block: (32, 4), SharedMem: m_tile * K * sizeof(float)
__global__ void synop_tilert_rmsnorm_gemv_nvfp4(
    const unsigned short* __restrict__ X,         // [M, K] BF16
    const unsigned short* __restrict__ W_norm,    // [K] BF16
    const unsigned char* __restrict__ W_fp4,      // [N, K/2] packed E2M1x2
    const unsigned char* __restrict__ W_scales,   // [N, K/16] UE4M3 scales
    const unsigned short* __restrict__ Resid,     // [M, N] BF16
    unsigned short* __restrict__ Out,             // [M, N] BF16
    unsigned long long M,
    unsigned long long N,
    unsigned long long K,
    unsigned long long eps_bits,
    unsigned long long has_resid
) {
    unsigned long long m0 = (unsigned long long)blockIdx.x * 8ULL;
    if (m0 >= M) return;
    unsigned int m_cnt = (unsigned int)((M - m0 < 8ULL) ? (M - m0) : 8ULL);
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned int tid  = wid * 32u + lane;
    unsigned long long n_idx = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;

    extern __shared__ float sm_x[]; // [m_cnt, K]
    __shared__ float sm_warp[4];
    float eps = __uint_as_float((unsigned int)eps_bits);

    // Cooperative RMSNorm for all m_cnt tokens into SMEM (0 HBM traffic!)
    for (unsigned int mi = 0u; mi < m_cnt; ++mi) {
        const unsigned short* x_row = X + (m0 + (unsigned long long)mi) * K;
        float* sm_row = sm_x + (unsigned long long)mi * K;
        float sum_sq = 0.0f;
        for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
            float xv = synop_bf16_to_f32(x_row[k]);
            sm_row[k] = xv;
            sum_sq = fmaf(xv, xv, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0u) sm_warp[wid] = sum_sq;
        __syncthreads();
        if (tid == 0u) {
            float tot = sm_warp[0] + sm_warp[1] + sm_warp[2] + sm_warp[3];
            sm_warp[0] = rsqrtf(tot / (float)K + eps);
        }
        __syncthreads();
        float rstd = sm_warp[0];
        for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
            sm_row[k] *= rstd * synop_bf16_to_f32(W_norm[k]);
        }
        __syncthreads();
    }

    if (n_idx >= N) return;
    unsigned long long half_k = K >> 1;
    unsigned long long k_blks = K >> 4;
    const unsigned char* w_row = W_fp4 + n_idx * half_k;
    const unsigned char* s_row = W_scales + n_idx * k_blks;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // Load each 16-element NVFP4 weight block ONCE and reuse across all m_cnt tokens!
    for (unsigned long long blk = (unsigned long long)lane; blk < k_blks; blk += 32ULL) {
        float sc = tilert_ue4m3_scale(s_row[blk]);
        uint2 packed8 = *(const uint2*)(w_row + blk * 8ULL);
        float wv[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int bv = (packed8.x >> (i * 8)) & 0xFFu;
            wv[i * 2]     = tilert_e2m1(bv & 0x0Fu) * sc;
            wv[i * 2 + 1] = tilert_e2m1((bv >> 4) & 0x0Fu) * sc;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int bv = (packed8.y >> (i * 8)) & 0xFFu;
            wv[8 + i * 2]     = tilert_e2m1(bv & 0x0Fu) * sc;
            wv[8 + i * 2 + 1] = tilert_e2m1((bv >> 4) & 0x0Fu) * sc;
        }
        unsigned long long k0 = blk * 16ULL;
        for (unsigned int mi = 0u; mi < m_cnt; ++mi) {
            const float* xr = sm_x + (unsigned long long)mi * K + k0;
            float a = acc[mi];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                a = fmaf(xr[j], wv[j], a);
            }
            acc[mi] = a;
        }
    }
    for (unsigned int mi = 0u; mi < m_cnt; ++mi) {
        float val = warp_reduce_sum(acc[mi]);
        if (lane == 0u) {
            unsigned long long row = m0 + (unsigned long long)mi;
            if (has_resid) val += synop_bf16_to_f32(Resid[row * N + n_idx]);
            Out[row * N + n_idx] = synop_f32_to_bf16_rn(val);
        }
    }
}

// 3. TileRT Fused RMSNorm + Dual NVFP4 Gate/Up + SwiGLU with Multi-Token Weight Reuse (M <= 8 in 1 pass!)
__global__ void synop_tilert_rmsnorm_swiglu_nvfp4(
    const unsigned short* __restrict__ X,          // [M, K] BF16
    const unsigned short* __restrict__ W_norm,     // [K] BF16
    const unsigned char* __restrict__ Wg_fp4,      // [N, K/2]
    const unsigned char* __restrict__ Wg_scales,   // [N, K/16]
    const unsigned char* __restrict__ Wu_fp4,      // [N, K/2]
    const unsigned char* __restrict__ Wu_scales,   // [N, K/16]
    unsigned short* __restrict__ Out,              // [M, N] BF16
    unsigned long long M,
    unsigned long long N,
    unsigned long long K,
    unsigned long long eps_bits
) {
    unsigned long long m0 = (unsigned long long)blockIdx.x * 8ULL;
    if (m0 >= M) return;
    unsigned int m_cnt = (unsigned int)((M - m0 < 8ULL) ? (M - m0) : 8ULL);
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned int tid  = wid * 32u + lane;
    unsigned long long n_idx = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;

    extern __shared__ float sm_x[]; // [m_cnt, K]
    __shared__ float sm_warp[4];
    float eps = __uint_as_float((unsigned int)eps_bits);

    for (unsigned int mi = 0u; mi < m_cnt; ++mi) {
        const unsigned short* x_row = X + (m0 + (unsigned long long)mi) * K;
        float* sm_row = sm_x + (unsigned long long)mi * K;
        float sum_sq = 0.0f;
        for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
            float xv = synop_bf16_to_f32(x_row[k]);
            sm_row[k] = xv;
            sum_sq = fmaf(xv, xv, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0u) sm_warp[wid] = sum_sq;
        __syncthreads();
        if (tid == 0u) {
            float tot = sm_warp[0] + sm_warp[1] + sm_warp[2] + sm_warp[3];
            sm_warp[0] = rsqrtf(tot / (float)K + eps);
        }
        __syncthreads();
        float rstd = sm_warp[0];
        for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
            sm_row[k] *= rstd * synop_bf16_to_f32(W_norm[k]);
        }
        __syncthreads();
    }

    if (n_idx >= N) return;
    unsigned long long half_k = K >> 1;
    unsigned long long k_blks = K >> 4;
    const unsigned char* wg_row = Wg_fp4 + n_idx * half_k;
    const unsigned char* sg_row = Wg_scales + n_idx * k_blks;
    const unsigned char* wu_row = Wu_fp4 + n_idx * half_k;
    const unsigned char* su_row = Wu_scales + n_idx * k_blks;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long blk = (unsigned long long)lane; blk < k_blks; blk += 32ULL) {
        float sc_g = tilert_ue4m3_scale(sg_row[blk]);
        float sc_u = tilert_ue4m3_scale(su_row[blk]);
        uint2 pg = *(const uint2*)(wg_row + blk * 8ULL);
        uint2 pu = *(const uint2*)(wu_row + blk * 8ULL);
        float wg_v[16], wu_v[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int bg_b = (pg.x >> (i * 8)) & 0xFFu;
            unsigned int bu_b = (pu.x >> (i * 8)) & 0xFFu;
            wg_v[i * 2]     = tilert_e2m1(bg_b & 0x0Fu) * sc_g;
            wg_v[i * 2 + 1] = tilert_e2m1((bg_b >> 4) & 0x0Fu) * sc_g;
            wu_v[i * 2]     = tilert_e2m1(bu_b & 0x0Fu) * sc_u;
            wu_v[i * 2 + 1] = tilert_e2m1((bu_b >> 4) & 0x0Fu) * sc_u;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int bg_b = (pg.y >> (i * 8)) & 0xFFu;
            unsigned int bu_b = (pu.y >> (i * 8)) & 0xFFu;
            wg_v[8 + i * 2]     = tilert_e2m1(bg_b & 0x0Fu) * sc_g;
            wg_v[8 + i * 2 + 1] = tilert_e2m1((bg_b >> 4) & 0x0Fu) * sc_g;
            wu_v[8 + i * 2]     = tilert_e2m1(bu_b & 0x0Fu) * sc_u;
            wu_v[8 + i * 2 + 1] = tilert_e2m1((bu_b >> 4) & 0x0Fu) * sc_u;
        }
        unsigned long long k0 = blk * 16ULL;
        for (unsigned int mi = 0u; mi < m_cnt; ++mi) {
            const float* xr = sm_x + (unsigned long long)mi * K + k0;
            float ag = acc_g[mi], au = acc_u[mi];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float xj = xr[j];
                ag = fmaf(xj, wg_v[j], ag);
                au = fmaf(xj, wu_v[j], au);
            }
            acc_g[mi] = ag;
            acc_u[mi] = au;
        }
    }
    for (unsigned int mi = 0u; mi < m_cnt; ++mi) {
        float vg = warp_reduce_sum(acc_g[mi]);
        float vu = warp_reduce_sum(acc_u[mi]);
        if (lane == 0u) {
            float silu_g = vg / (1.0f + __expf(-vg));
            Out[(m0 + (unsigned long long)mi) * N + n_idx] = synop_f32_to_bf16_rn(silu_g * vu);
        }
    }
}

} // extern "C"
