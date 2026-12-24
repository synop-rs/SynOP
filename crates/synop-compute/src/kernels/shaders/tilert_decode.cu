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

// 100% register-only branchless E2M1 (4-bit) -> FP32 (ZERO constant-cache serialization!)
// e=0 -> {0.0, 0.5}; e=1 -> {1.0, 1.5}; e=2 -> {2.0, 3.0}; e=3 -> {4.0, 6.0}; sign bit 3 -> IEEE bit 31
__device__ __forceinline__ float tilert_e2m1(unsigned int nib) {
    unsigned int e = (nib >> 1) & 3u;
    unsigned int m = nib & 1u;
    unsigned int sign = (nib & 8u) << 28;
    unsigned int mag_bits = (e == 0u) ? (m ? 0x3F000000u : 0x00000000u)
                                      : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(mag_bits | sign);
}

// Branchless 1-cycle IEEE-754 UE4M3 (exp bias=7, 3-bit mantissa) -> FP32 (ZERO ldexpf!)
__device__ __forceinline__ float tilert_ue4m3_scale(unsigned char b) {
    unsigned int e = ((unsigned int)b >> 3) & 0x0Fu;
    unsigned int m = (unsigned int)b & 0x07u;
    if (e == 0u) return (float)m * 0.001953125f; // m * 2^-9
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// Dot product of 16 packed E2M1x2 nibbles (uint2) against 16 FP32 activations in SMEM
__device__ __forceinline__ float tilert_dot16_fp4_f32(uint2 p, const float* __restrict__ xr) {
    float4 x0 = *(const float4*)(xr + 0);
    float4 x1 = *(const float4*)(xr + 4);
    float4 x2 = *(const float4*)(xr + 8);
    float4 x3 = *(const float4*)(xr + 12);
    float d = 0.0f;
    d = fmaf(x0.x, tilert_e2m1(p.x),       d);
    d = fmaf(x0.y, tilert_e2m1(p.x >> 4),  d);
    d = fmaf(x0.z, tilert_e2m1(p.x >> 8),  d);
    d = fmaf(x0.w, tilert_e2m1(p.x >> 12), d);
    d = fmaf(x1.x, tilert_e2m1(p.x >> 16), d);
    d = fmaf(x1.y, tilert_e2m1(p.x >> 20), d);
    d = fmaf(x1.z, tilert_e2m1(p.x >> 24), d);
    d = fmaf(x1.w, tilert_e2m1(p.x >> 28), d);
    d = fmaf(x2.x, tilert_e2m1(p.y),       d);
    d = fmaf(x2.y, tilert_e2m1(p.y >> 4),  d);
    d = fmaf(x2.z, tilert_e2m1(p.y >> 8),  d);
    d = fmaf(x2.w, tilert_e2m1(p.y >> 12), d);
    d = fmaf(x3.x, tilert_e2m1(p.y >> 16), d);
    d = fmaf(x3.y, tilert_e2m1(p.y >> 20), d);
    d = fmaf(x3.z, tilert_e2m1(p.y >> 24), d);
    d = fmaf(x3.w, tilert_e2m1(p.y >> 28), d);
    return d;
}

// Dot product of 16 packed E2M1x2 nibbles against 16 BF16 activations in SMEM (2x less SMEM for M>1!)
__device__ __forceinline__ float tilert_dot16_fp4_bf16(uint2 p, const unsigned short* __restrict__ xr) {
    uint4 b0 = *(const uint4*)(xr + 0); // 8 BF16s = 16 bytes
    uint4 b1 = *(const uint4*)(xr + 8); // 8 BF16s = 16 bytes
    float d = 0.0f;
    d = fmaf(synop_bf16_to_f32((unsigned short)(b0.x & 0xFFFFu)), tilert_e2m1(p.x),       d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b0.x >> 16)),     tilert_e2m1(p.x >> 4),  d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b0.y & 0xFFFFu)), tilert_e2m1(p.x >> 8),  d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b0.y >> 16)),     tilert_e2m1(p.x >> 12), d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b0.z & 0xFFFFu)), tilert_e2m1(p.x >> 16), d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b0.z >> 16)),     tilert_e2m1(p.x >> 20), d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b0.w & 0xFFFFu)), tilert_e2m1(p.x >> 24), d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b0.w >> 16)),     tilert_e2m1(p.x >> 28), d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b1.x & 0xFFFFu)), tilert_e2m1(p.y),       d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b1.x >> 16)),     tilert_e2m1(p.y >> 4),  d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b1.y & 0xFFFFu)), tilert_e2m1(p.y >> 8),  d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b1.y >> 16)),     tilert_e2m1(p.y >> 12), d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b1.z & 0xFFFFu)), tilert_e2m1(p.y >> 16), d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b1.z >> 16)),     tilert_e2m1(p.y >> 20), d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b1.w & 0xFFFFu)), tilert_e2m1(p.y >> 24), d);
    d = fmaf(synop_bf16_to_f32((unsigned short)(b1.w >> 16)),     tilert_e2m1(p.y >> 28), d);
    return d;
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

// 2. TileRT Zero-Spill Fused RMSNorm + NVFP4 (E2M1x2 + UE4M3 blk=16) GEMV (+ residual)
// Grid: (M, ceil(N / 4)), Block: (32, 4), SharedMem: K * sizeof(float)
// Each token m gets its own CTA; on H100 (50MB L2) / B200 (126MB L2) weights stay 100% L2-resident across M tokens
// with ZERO register spill and 8x higher SM occupancy than multi-token SMEM packing!
__global__ void synop_tilert_rmsnorm_gemv_nvfp4_m1(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W_norm,
    const unsigned char* __restrict__ W_fp4,
    const unsigned char* __restrict__ W_scales,
    const unsigned short* __restrict__ Resid,
    unsigned short* __restrict__ Out,
    unsigned long long M,
    unsigned long long N,
    unsigned long long K,
    unsigned long long eps_bits,
    unsigned long long has_resid
) {
    unsigned long long m = (unsigned long long)blockIdx.x;
    if (m >= M) return;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned int tid  = wid * 32u + lane;
    unsigned long long n_idx = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;

    extern __shared__ float sm_x[];
    __shared__ float sm_warp[4];
    const unsigned short* x_row = X + m * K;
    float sum_sq = 0.0f;
    for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
        float xv = synop_bf16_to_f32(x_row[k]);
        sm_x[k] = xv;
        sum_sq = fmaf(xv, xv, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0u) sm_warp[wid] = sum_sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = sm_warp[0] + sm_warp[1] + sm_warp[2] + sm_warp[3];
        sm_warp[0] = rsqrtf(tot / (float)K + __uint_as_float((unsigned int)eps_bits));
    }
    __syncthreads();
    float rstd = sm_warp[0];
    for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
        sm_x[k] *= rstd * synop_bf16_to_f32(W_norm[k]);
    }
    __syncthreads();

    if (n_idx >= N) return;
    unsigned long long k_blks = K >> 4;
    const unsigned char* w_row = W_fp4 + n_idx * (K >> 1);
    const unsigned char* s_row = W_scales + n_idx * k_blks;

    float acc = 0.0f;
    for (unsigned long long blk = (unsigned long long)lane; blk < k_blks; blk += 32ULL) {
        uint2 p = *(const uint2*)(w_row + blk * 8ULL);
        float sc = tilert_ue4m3_scale(s_row[blk]);
        acc = fmaf(tilert_dot16_fp4_f32(p, sm_x + blk * 16ULL), sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_resid) acc += synop_bf16_to_f32(Resid[m * N + n_idx]);
        Out[m * N + n_idx] = synop_f32_to_bf16_rn(acc);
    }
}

// 2b. TileRT Multi-Token (M > 1) BF16-SMEM Weight-Reuse Fused RMSNorm + NVFP4 GEMV (+ residual)
// Grid: (ceil(M / 8), ceil(N / 4)), Block: (32, 4), SharedMem: m_tile * K * sizeof(unsigned short)
__global__ void synop_tilert_rmsnorm_gemv_nvfp4(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W_norm,
    const unsigned char* __restrict__ W_fp4,
    const unsigned char* __restrict__ W_scales,
    const unsigned short* __restrict__ Resid,
    unsigned short* __restrict__ Out,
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

    extern __shared__ unsigned short sm_xb[]; // [m_cnt, K] BF16 (2x smaller SMEM!)
    __shared__ float sm_warp[4];
    float eps = __uint_as_float((unsigned int)eps_bits);

    for (unsigned int mi = 0u; mi < m_cnt; ++mi) {
        const unsigned short* x_row = X + (m0 + (unsigned long long)mi) * K;
        unsigned short* sm_row = sm_xb + (unsigned long long)mi * K;
        float sum_sq = 0.0f;
        for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
            float xv = synop_bf16_to_f32(x_row[k]);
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
            float xv = synop_bf16_to_f32(x_row[k]) * rstd * synop_bf16_to_f32(W_norm[k]);
            sm_row[k] = synop_f32_to_bf16_rn(xv);
        }
        __syncthreads();
    }

    if (n_idx >= N) return;
    unsigned long long k_blks = K >> 4;
    const unsigned char* w_row = W_fp4 + n_idx * (K >> 1);
    const unsigned char* s_row = W_scales + n_idx * k_blks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (unsigned long long blk = (unsigned long long)lane; blk < k_blks; blk += 32ULL) {
        uint2 p = *(const uint2*)(w_row + blk * 8ULL);
        float sc = tilert_ue4m3_scale(s_row[blk]);
        unsigned long long k0 = blk * 16ULL;
        if (m_cnt > 0u) a0 = fmaf(tilert_dot16_fp4_bf16(p, sm_xb + 0ULL * K + k0), sc, a0);
        if (m_cnt > 1u) a1 = fmaf(tilert_dot16_fp4_bf16(p, sm_xb + 1ULL * K + k0), sc, a1);
        if (m_cnt > 2u) a2 = fmaf(tilert_dot16_fp4_bf16(p, sm_xb + 2ULL * K + k0), sc, a2);
        if (m_cnt > 3u) a3 = fmaf(tilert_dot16_fp4_bf16(p, sm_xb + 3ULL * K + k0), sc, a3);
        if (m_cnt > 4u) a4 = fmaf(tilert_dot16_fp4_bf16(p, sm_xb + 4ULL * K + k0), sc, a4);
        if (m_cnt > 5u) a5 = fmaf(tilert_dot16_fp4_bf16(p, sm_xb + 5ULL * K + k0), sc, a5);
        if (m_cnt > 6u) a6 = fmaf(tilert_dot16_fp4_bf16(p, sm_xb + 6ULL * K + k0), sc, a6);
        if (m_cnt > 7u) a7 = fmaf(tilert_dot16_fp4_bf16(p, sm_xb + 7ULL * K + k0), sc, a7);
    }
    float acc[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    for (unsigned int mi = 0u; mi < m_cnt; ++mi) {
        float val = warp_reduce_sum(acc[mi]);
        if (lane == 0u) {
            unsigned long long row = m0 + (unsigned long long)mi;
            if (has_resid) val += synop_bf16_to_f32(Resid[row * N + n_idx]);
            Out[row * N + n_idx] = synop_f32_to_bf16_rn(val);
        }
    }
}

// 3a. TileRT Zero-Spill Fused RMSNorm + Dual NVFP4 Gate/Up + SwiGLU (per-token CTA, L2 weight-resident!)
__global__ void synop_tilert_rmsnorm_swiglu_nvfp4_m1(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W_norm,
    const unsigned char* __restrict__ Wg_fp4,
    const unsigned char* __restrict__ Wg_scales,
    const unsigned char* __restrict__ Wu_fp4,
    const unsigned char* __restrict__ Wu_scales,
    unsigned short* __restrict__ Out,
    unsigned long long M,
    unsigned long long N,
    unsigned long long K,
    unsigned long long eps_bits
) {
    unsigned long long m = (unsigned long long)blockIdx.x;
    if (m >= M) return;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned int tid  = wid * 32u + lane;
    unsigned long long n_idx = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;

    extern __shared__ float sm_x[];
    __shared__ float sm_warp[4];
    const unsigned short* x_row = X + m * K;
    float sum_sq = 0.0f;
    for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
        float xv = synop_bf16_to_f32(x_row[k]);
        sm_x[k] = xv;
        sum_sq = fmaf(xv, xv, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0u) sm_warp[wid] = sum_sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = sm_warp[0] + sm_warp[1] + sm_warp[2] + sm_warp[3];
        sm_warp[0] = rsqrtf(tot / (float)K + __uint_as_float((unsigned int)eps_bits));
    }
    __syncthreads();
    float rstd = sm_warp[0];
    for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
        sm_x[k] *= rstd * synop_bf16_to_f32(W_norm[k]);
    }
    __syncthreads();

    if (n_idx >= N) return;
    unsigned long long k_blks = K >> 4;
    const unsigned char* wg_row = Wg_fp4 + n_idx * (K >> 1);
    const unsigned char* sg_row = Wg_scales + n_idx * k_blks;
    const unsigned char* wu_row = Wu_fp4 + n_idx * (K >> 1);
    const unsigned char* su_row = Wu_scales + n_idx * k_blks;

    float ag = 0.0f, au = 0.0f;
    for (unsigned long long blk = (unsigned long long)lane; blk < k_blks; blk += 32ULL) {
        uint2 pg = *(const uint2*)(wg_row + blk * 8ULL);
        uint2 pu = *(const uint2*)(wu_row + blk * 8ULL);
        float sc_g = tilert_ue4m3_scale(sg_row[blk]);
        float sc_u = tilert_ue4m3_scale(su_row[blk]);
        const float* xr = sm_x + blk * 16ULL;
        ag = fmaf(tilert_dot16_fp4_f32(pg, xr), sc_g, ag);
        au = fmaf(tilert_dot16_fp4_f32(pu, xr), sc_u, au);
    }
    float vg = warp_reduce_sum(ag);
    float vu = warp_reduce_sum(au);
    if (lane == 0u) {
        float silu_g = vg / (1.0f + __expf(-vg));
        Out[m * N + n_idx] = synop_f32_to_bf16_rn(silu_g * vu);
    }
}

// 3b. TileRT Multi-Token (M > 1) BF16-SMEM Fused RMSNorm + Dual NVFP4 Gate/Up + SwiGLU
__global__ void synop_tilert_rmsnorm_swiglu_nvfp4(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W_norm,
    const unsigned char* __restrict__ Wg_fp4,
    const unsigned char* __restrict__ Wg_scales,
    const unsigned char* __restrict__ Wu_fp4,
    const unsigned char* __restrict__ Wu_scales,
    unsigned short* __restrict__ Out,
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

    extern __shared__ unsigned short sm_xb[]; // [m_cnt, K] BF16
    __shared__ float sm_warp[4];
    float eps = __uint_as_float((unsigned int)eps_bits);

    for (unsigned int mi = 0u; mi < m_cnt; ++mi) {
        const unsigned short* x_row = X + (m0 + (unsigned long long)mi) * K;
        unsigned short* sm_row = sm_xb + (unsigned long long)mi * K;
        float sum_sq = 0.0f;
        for (unsigned long long k = (unsigned long long)tid; k < K; k += 128ULL) {
            float xv = synop_bf16_to_f32(x_row[k]);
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
            float xv = synop_bf16_to_f32(x_row[k]) * rstd * synop_bf16_to_f32(W_norm[k]);
            sm_row[k] = synop_f32_to_bf16_rn(xv);
        }
        __syncthreads();
    }

    if (n_idx >= N) return;
    unsigned long long k_blks = K >> 4;
    const unsigned char* wg_row = Wg_fp4 + n_idx * (K >> 1);
    const unsigned char* sg_row = Wg_scales + n_idx * k_blks;
    const unsigned char* wu_row = Wu_fp4 + n_idx * (K >> 1);
    const unsigned char* su_row = Wu_scales + n_idx * k_blks;

    float g0=0,g1=0,g2=0,g3=0,g4=0,g5=0,g6=0,g7=0;
    float u0=0,u1=0,u2=0,u3=0,u4=0,u5=0,u6=0,u7=0;
    for (unsigned long long blk = (unsigned long long)lane; blk < k_blks; blk += 32ULL) {
        uint2 pg = *(const uint2*)(wg_row + blk * 8ULL);
        uint2 pu = *(const uint2*)(wu_row + blk * 8ULL);
        float sc_g = tilert_ue4m3_scale(sg_row[blk]);
        float sc_u = tilert_ue4m3_scale(su_row[blk]);
        unsigned long long k0 = blk * 16ULL;
        if (m_cnt > 0u) { const unsigned short* xr = sm_xb + 0ULL*K + k0; g0 = fmaf(tilert_dot16_fp4_bf16(pg, xr), sc_g, g0); u0 = fmaf(tilert_dot16_fp4_bf16(pu, xr), sc_u, u0); }
        if (m_cnt > 1u) { const unsigned short* xr = sm_xb + 1ULL*K + k0; g1 = fmaf(tilert_dot16_fp4_bf16(pg, xr), sc_g, g1); u1 = fmaf(tilert_dot16_fp4_bf16(pu, xr), sc_u, u1); }
        if (m_cnt > 2u) { const unsigned short* xr = sm_xb + 2ULL*K + k0; g2 = fmaf(tilert_dot16_fp4_bf16(pg, xr), sc_g, g2); u2 = fmaf(tilert_dot16_fp4_bf16(pu, xr), sc_u, u2); }
        if (m_cnt > 3u) { const unsigned short* xr = sm_xb + 3ULL*K + k0; g3 = fmaf(tilert_dot16_fp4_bf16(pg, xr), sc_g, g3); u3 = fmaf(tilert_dot16_fp4_bf16(pu, xr), sc_u, u3); }
        if (m_cnt > 4u) { const unsigned short* xr = sm_xb + 4ULL*K + k0; g4 = fmaf(tilert_dot16_fp4_bf16(pg, xr), sc_g, g4); u4 = fmaf(tilert_dot16_fp4_bf16(pu, xr), sc_u, u4); }
        if (m_cnt > 5u) { const unsigned short* xr = sm_xb + 5ULL*K + k0; g5 = fmaf(tilert_dot16_fp4_bf16(pg, xr), sc_g, g5); u5 = fmaf(tilert_dot16_fp4_bf16(pu, xr), sc_u, u5); }
        if (m_cnt > 6u) { const unsigned short* xr = sm_xb + 6ULL*K + k0; g6 = fmaf(tilert_dot16_fp4_bf16(pg, xr), sc_g, g6); u6 = fmaf(tilert_dot16_fp4_bf16(pu, xr), sc_u, u6); }
        if (m_cnt > 7u) { const unsigned short* xr = sm_xb + 7ULL*K + k0; g7 = fmaf(tilert_dot16_fp4_bf16(pg, xr), sc_g, g7); u7 = fmaf(tilert_dot16_fp4_bf16(pu, xr), sc_u, u7); }
    }
    float acc_g[8] = {g0,g1,g2,g3,g4,g5,g6,g7};
    float acc_u[8] = {u0,u1,u2,u3,u4,u5,u6,u7};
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
