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

// 2. TileRT Fused RMSNorm + NVFP4 (E2M1x2 + UE4M3 blk=16) Register-Dequant GEMV (+ optional residual)
// 4x less HBM weight traffic than BF16! Grid: (M, ceil(N / 4)), Block: (32, 4), SharedMem: K * sizeof(float)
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
    unsigned long long m = (unsigned long long)blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned int tid  = wid * 32u + lane;
    unsigned long long n_idx = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    if (m >= M) return;

    extern __shared__ float sm_x[];
    const unsigned short* x_row = X + m * K;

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
    unsigned long long half_k = K >> 1;
    unsigned long long k_blks = K >> 4;
    const unsigned char* w_row = W_fp4 + n_idx * half_k;
    const unsigned char* s_row = W_scales + n_idx * k_blks;

    // Each lane processes 1 full 16-element NVFP4 block per iteration (8 packed bytes = uint2!)
    float acc = 0.0f;
    for (unsigned long long blk = (unsigned long long)lane; blk < k_blks; blk += 32ULL) {
        float sc = tilert_ue4m3_scale(s_row[blk]);
        uint2 packed8 = *(const uint2*)(w_row + blk * 8ULL);
        unsigned long long k0 = blk * 16ULL;
        float b_acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int byte_v = (packed8.x >> (i * 8)) & 0xFFu;
            b_acc = fmaf(sm_x[k0 + (unsigned long long)(i * 2)],     tilert_e2m1(byte_v & 0x0Fu), b_acc);
            b_acc = fmaf(sm_x[k0 + (unsigned long long)(i * 2 + 1)], tilert_e2m1((byte_v >> 4) & 0x0Fu), b_acc);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned int byte_v = (packed8.y >> (i * 8)) & 0xFFu;
            b_acc = fmaf(sm_x[k0 + 8ULL + (unsigned long long)(i * 2)],     tilert_e2m1(byte_v & 0x0Fu), b_acc);
            b_acc = fmaf(sm_x[k0 + 8ULL + (unsigned long long)(i * 2 + 1)], tilert_e2m1((byte_v >> 4) & 0x0Fu), b_acc);
        }
        acc = fmaf(b_acc, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_resid) acc += synop_bf16_to_f32(Resid[m * N + n_idx]);
        Out[m * N + n_idx] = synop_f32_to_bf16_rn(acc);
    }
}

// 3. TileRT Fused RMSNorm + Dual NVFP4 Gate/Up + SwiGLU in 1 Single Kernel Launch!
// Computes `Out[m, n] = silu(x_norm @ W_gate[n]^T) * (x_norm @ W_up[n]^T)` with 0 intermediate HBM!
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
    unsigned long long m = (unsigned long long)blockIdx.x;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned int tid  = wid * 32u + lane;
    unsigned long long n_idx = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    if (m >= M) return;

    extern __shared__ float sm_x[];
    const unsigned short* x_row = X + m * K;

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
    unsigned long long half_k = K >> 1;
    unsigned long long k_blks = K >> 4;
    const unsigned char* wg_row = Wg_fp4 + n_idx * half_k;
    const unsigned char* sg_row = Wg_scales + n_idx * k_blks;
    const unsigned char* wu_row = Wu_fp4 + n_idx * half_k;
    const unsigned char* su_row = Wu_scales + n_idx * k_blks;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (unsigned long long blk = (unsigned long long)lane; blk < k_blks; blk += 32ULL) {
        float sc_g = tilert_ue4m3_scale(sg_row[blk]);
        float sc_u = tilert_ue4m3_scale(su_row[blk]);
        uint2 pg = *(const uint2*)(wg_row + blk * 8ULL);
        uint2 pu = *(const uint2*)(wu_row + blk * 8ULL);
        unsigned long long k0 = blk * 16ULL;
        float bg = 0.0f, bu = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x0 = sm_x[k0 + (unsigned long long)(i * 2)];
            float x1 = sm_x[k0 + (unsigned long long)(i * 2 + 1)];
            unsigned int bg_b = (pg.x >> (i * 8)) & 0xFFu;
            unsigned int bu_b = (pu.x >> (i * 8)) & 0xFFu;
            bg = fmaf(x0, tilert_e2m1(bg_b & 0x0Fu), fmaf(x1, tilert_e2m1((bg_b >> 4) & 0x0Fu), bg));
            bu = fmaf(x0, tilert_e2m1(bu_b & 0x0Fu), fmaf(x1, tilert_e2m1((bu_b >> 4) & 0x0Fu), bu));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x0 = sm_x[k0 + 8ULL + (unsigned long long)(i * 2)];
            float x1 = sm_x[k0 + 8ULL + (unsigned long long)(i * 2 + 1)];
            unsigned int bg_b = (pg.y >> (i * 8)) & 0xFFu;
            unsigned int bu_b = (pu.y >> (i * 8)) & 0xFFu;
            bg = fmaf(x0, tilert_e2m1(bg_b & 0x0Fu), fmaf(x1, tilert_e2m1((bg_b >> 4) & 0x0Fu), bg));
            bu = fmaf(x0, tilert_e2m1(bu_b & 0x0Fu), fmaf(x1, tilert_e2m1((bu_b >> 4) & 0x0Fu), bu));
        }
        acc_g = fmaf(bg, sc_g, acc_g);
        acc_u = fmaf(bu, sc_u, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0u) {
        float silu_g = acc_g / (1.0f + __expf(-acc_g));
        Out[m * N + n_idx] = synop_f32_to_bf16_rn(silu_g * acc_u);
    }
}

} // extern "C"
