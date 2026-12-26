// SynOP Native CUTLASS 3.x CuTe-Swizzled EVT GEMM & SubCubic-LLM (arXiv:2612.40290)
// Strassen-Winograd Fused K1 / Weight-Input-Sums / K4-EVT CUDA NVRTC Shader.
// Self-contained device helpers ensure both standalone `nvcc --ptx` compilation and
// `compile_cuda_with_common` NVRTC assembly with zero symbol collisions or warnings.

static __device__ __forceinline__ unsigned int subcubic_sw_swizzle_offset(
    unsigned int offset,
    unsigned int b_bits,
    unsigned int m_base,
    unsigned int s_shift
) {
    if (b_bits == 0U) {
        return offset;
    }
    unsigned int mask = (1U << b_bits) - 1U;
    return offset ^ (((offset >> (m_base + s_shift)) & mask) << m_base);
}

static __device__ __forceinline__ float subcubic_sw_round_bf16(float x) {
    unsigned int bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        unsigned int q = (bits & 0xFFFF0000U) | 0x00400000U;
        return __uint_as_float(q);
    }
    unsigned int lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return __uint_as_float(bits & 0xFFFF0000U);
}

static __device__ __forceinline__ unsigned char subcubic_sw_f32_to_fp8_e4m3_rn(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned char sign = (unsigned char)((bits >> 24) & 0x80U);
    float ax = fabsf(x);
    if (ax != ax) {
        return (unsigned char)(sign | 0x7FU);
    }
    if (ax >= 448.0f) {
        return (unsigned char)(sign | 0x7EU);
    }
    if (ax < (1.0f / 512.0f)) {
        unsigned int q = (unsigned int)rintf(ax * 512.0f);
        return (unsigned char)(sign | (q & 0x07U));
    }
    unsigned int abs_bits = __float_as_uint(ax);
    int exp = (int)((abs_bits >> 23) & 0xFFU) - 120;
    if (exp <= 0) {
        unsigned int q = (unsigned int)rintf(ax * 512.0f);
        if (q >= 8U) {
            return (unsigned char)(sign | (1U << 3));
        }
        return (unsigned char)(sign | (q & 0x07U));
    }
    unsigned int mant = (abs_bits >> 20) & 0x07U;
    unsigned int rem = abs_bits & 0xFFFFFU;
    unsigned int code = ((unsigned int)exp << 3) | mant;
    if (rem > 0x80000U || (rem == 0x80000U && (code & 1U))) {
        code += 1U;
    }
    if (code > 0x7EU) {
        code = 0x7EU;
    }
    return (unsigned char)(sign | code);
}

static __device__ __forceinline__ float subcubic_sw_fp8_e4m3_to_f32(unsigned char v) {
    unsigned int sign = ((unsigned int)(v & 0x80U)) << 24;
    unsigned int exp = (v >> 3) & 0x0FU;
    unsigned int mant = v & 0x07U;
    if (exp == 0U) {
        if (mant == 0U) {
            return __uint_as_float(sign);
        }
        float f = (float)mant * (1.0f / 512.0f);
        return (sign != 0U) ? -f : f;
    }
    if (exp == 15U && mant == 7U) {
        return __uint_as_float(sign | 0x7FC00000U);
    }
    unsigned int f32_bits = sign | ((exp + 120U) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

static __device__ __forceinline__ float subcubic_sw_quant_fp4_e2m1(float x, float inv_scale) {
    float s = x * inv_scale;
    float ax = fabsf(s);
    float q;
    if (ax < 0.25f) {
        q = 0.0f;
    } else if (ax < 0.75f) {
        q = 0.5f;
    } else if (ax < 1.25f) {
        q = 1.0f;
    } else if (ax < 1.75f) {
        q = 1.5f;
    } else if (ax < 2.5f) {
        q = 2.0f;
    } else if (ax < 3.5f) {
        q = 3.0f;
    } else if (ax < 5.0f) {
        q = 4.0f;
    } else {
        q = 6.0f;
    }
    float signed_q = (s < 0.0f) ? -q : q;
    return signed_q / inv_scale;
}

static __device__ __forceinline__ float subcubic_sw_apply_precision(
    float val,
    unsigned int precision_mode,
    float inv_scale
) {
    if (precision_mode == 1U) {
        return subcubic_sw_round_bf16(val);
    } else if (precision_mode == 2U) {
        unsigned char q = subcubic_sw_f32_to_fp8_e4m3_rn(val * inv_scale);
        return subcubic_sw_fp8_e4m3_to_f32(q) / inv_scale;
    } else if (precision_mode == 3U) {
        return subcubic_sw_quant_fp4_e2m1(val, inv_scale);
    }
    return val;
}

static __device__ __forceinline__ float subcubic_sw_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float subcubic_sw_gelu(float x) {
    float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static __device__ __forceinline__ float subcubic_sw_apply_act(float x, unsigned int act_kind) {
    if (act_kind == 1U) {
        return fmaxf(x, 0.0f);
    } else if (act_kind == 2U) {
        return subcubic_sw_gelu(x);
    } else if (act_kind == 3U) {
        return subcubic_sw_silu(x);
    }
    return x;
}

extern "C" {

// 1. SubCubic-LLM Fused K1 Prologue: extracts A00, A01, A11 and computes all 4 Winograd
//    A-side input sums (S0..S3) with optional row/K permutation & precision quantization
//    in a SINGLE global memory pass.
__global__ void synop_subcubic_k1_input_sums_f32(
    const float* __restrict__ a,
    const unsigned int* __restrict__ row_perm,
    const unsigned int* __restrict__ k_perm,
    float* __restrict__ a00,
    float* __restrict__ a01,
    float* __restrict__ a11,
    float* __restrict__ s0,
    float* __restrict__ s1,
    float* __restrict__ s2,
    float* __restrict__ s3,
    unsigned long long m,
    unsigned long long k,
    unsigned long long half_m,
    unsigned long long half_k,
    unsigned long long use_row_perm,
    unsigned long long use_k_perm,
    unsigned long long precision_mode,
    unsigned long long inv_scale_bits
) {
    unsigned long long total = half_m * half_k;
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
        + (unsigned long long)threadIdx.x;
    if (idx >= total) {
        return;
    }

    unsigned long long r = idx / half_k;
    unsigned long long c = idx % half_k;
    unsigned long long r1 = r + half_m;
    unsigned long long c1 = c + half_k;

    unsigned long long src_r0 = (r < m) ? ((use_row_perm != 0ULL) ? (unsigned long long)row_perm[r] : r) : m;
    unsigned long long src_r1 = (r1 < m) ? ((use_row_perm != 0ULL) ? (unsigned long long)row_perm[r1] : r1) : m;
    unsigned long long src_c0 = (c < k) ? ((use_k_perm != 0ULL) ? (unsigned long long)k_perm[c] : c) : k;
    unsigned long long src_c1 = (c1 < k) ? ((use_k_perm != 0ULL) ? (unsigned long long)k_perm[c1] : c1) : k;

    float v00 = (src_r0 < m && src_c0 < k) ? a[src_r0 * k + src_c0] : 0.0f;
    float v01 = (src_r0 < m && src_c1 < k) ? a[src_r0 * k + src_c1] : 0.0f;
    float v10 = (src_r1 < m && src_c0 < k) ? a[src_r1 * k + src_c0] : 0.0f;
    float v11 = (src_r1 < m && src_c1 < k) ? a[src_r1 * k + src_c1] : 0.0f;

    float vs0 = v10 + v11;
    float vs1 = vs0 - v00;
    float vs2 = v00 - v10;
    float vs3 = v01 - vs1;

    unsigned int pmode = (unsigned int)precision_mode;
    float inv_scale = __uint_as_float((unsigned int)inv_scale_bits);
    if (inv_scale <= 0.0f) {
        inv_scale = 1.0f;
    }

    a00[idx] = subcubic_sw_apply_precision(v00, pmode, inv_scale);
    a01[idx] = subcubic_sw_apply_precision(v01, pmode, inv_scale);
    a11[idx] = subcubic_sw_apply_precision(v11, pmode, inv_scale);
    s0[idx] = subcubic_sw_apply_precision(vs0, pmode, inv_scale);
    s1[idx] = subcubic_sw_apply_precision(vs1, pmode, inv_scale);
    s2[idx] = subcubic_sw_apply_precision(vs2, pmode, inv_scale);
    s3[idx] = subcubic_sw_apply_precision(vs3, pmode, inv_scale);
}

// 2. SubCubic-LLM Fused Weight Input-Sum Precomputation: extracts B00, B10, B11 and
//    computes all 4 Winograd B-side input sums (T0..T3) for PrecomputedWeightInputSums
//    in a SINGLE global memory pass.
__global__ void synop_subcubic_w_input_sums_f32(
    const float* __restrict__ b,
    const unsigned int* __restrict__ k_perm,
    const unsigned int* __restrict__ col_perm,
    float* __restrict__ b00,
    float* __restrict__ b10,
    float* __restrict__ b11,
    float* __restrict__ t0,
    float* __restrict__ t1,
    float* __restrict__ t2,
    float* __restrict__ t3,
    unsigned long long k,
    unsigned long long n,
    unsigned long long half_k,
    unsigned long long half_n,
    unsigned long long use_k_perm,
    unsigned long long use_col_perm,
    unsigned long long precision_mode,
    unsigned long long inv_scale_bits
) {
    unsigned long long total = half_k * half_n;
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
        + (unsigned long long)threadIdx.x;
    if (idx >= total) {
        return;
    }

    unsigned long long r = idx / half_n;
    unsigned long long c = idx % half_n;
    unsigned long long r1 = r + half_k;
    unsigned long long c1 = c + half_n;

    unsigned long long src_r0 = (r < k) ? ((use_k_perm != 0ULL) ? (unsigned long long)k_perm[r] : r) : k;
    unsigned long long src_r1 = (r1 < k) ? ((use_k_perm != 0ULL) ? (unsigned long long)k_perm[r1] : r1) : k;
    unsigned long long src_c0 = (c < n) ? ((use_col_perm != 0ULL) ? (unsigned long long)col_perm[c] : c) : n;
    unsigned long long src_c1 = (c1 < n) ? ((use_col_perm != 0ULL) ? (unsigned long long)col_perm[c1] : c1) : n;

    float v00 = (src_r0 < k && src_c0 < n) ? b[src_r0 * n + src_c0] : 0.0f;
    float v01 = (src_r0 < k && src_c1 < n) ? b[src_r0 * n + src_c1] : 0.0f;
    float v10 = (src_r1 < k && src_c0 < n) ? b[src_r1 * n + src_c0] : 0.0f;
    float v11 = (src_r1 < k && src_c1 < n) ? b[src_r1 * n + src_c1] : 0.0f;

    float vt0 = v01 - v00;
    float vt1 = v11 - vt0;
    float vt2 = v11 - v01;
    float vt3 = v10 - vt1;

    unsigned int pmode = (unsigned int)precision_mode;
    float inv_scale = __uint_as_float((unsigned int)inv_scale_bits);
    if (inv_scale <= 0.0f) {
        inv_scale = 1.0f;
    }

    b00[idx] = subcubic_sw_apply_precision(v00, pmode, inv_scale);
    b10[idx] = subcubic_sw_apply_precision(v10, pmode, inv_scale);
    b11[idx] = subcubic_sw_apply_precision(v11, pmode, inv_scale);
    t0[idx] = subcubic_sw_apply_precision(vt0, pmode, inv_scale);
    t1[idx] = subcubic_sw_apply_precision(vt1, pmode, inv_scale);
    t2[idx] = subcubic_sw_apply_precision(vt2, pmode, inv_scale);
    t3[idx] = subcubic_sw_apply_precision(vt3, pmode, inv_scale);
}

// 3. SubCubic-LLM Fused K4 Output Assembly + EVT Epilogue (ReLU / GeLU / SiLU / BF16 Output
//    Preservation / Register-Fused SwiGluInterleaved + CuTe SwizzleAtom SMEM Staging).
//    Launch 2D grid: block = (16, 16, 1),
//      grid.x = ceil((swiglu ? half_n/2 : half_n) / 16),
//      grid.y = ceil(half_m / 16).
__global__ void synop_subcubic_k4_output_combine_evt_f32(
    const float* __restrict__ m0,
    const float* __restrict__ m1,
    const float* __restrict__ m2,
    const float* __restrict__ m3,
    const float* __restrict__ m4,
    const float* __restrict__ m5,
    const float* __restrict__ m6,
    const unsigned int* __restrict__ row_perm,
    const unsigned int* __restrict__ col_perm,
    float* __restrict__ out,
    unsigned long long m,
    unsigned long long n,
    unsigned long long half_m,
    unsigned long long half_n,
    unsigned long long use_row_perm,
    unsigned long long use_col_perm,
    unsigned long long act_kind,
    unsigned long long round_bf16,
    unsigned long long swiglu_interleaved,
    unsigned long long swizzle_b,
    unsigned long long swizzle_m,
    unsigned long long swizzle_s
) {
    __shared__ float smem_stage[4][256];

    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned int tid = ty * 16U + tx;
    unsigned int swz_idx = subcubic_sw_swizzle_offset(
        tid,
        (unsigned int)swizzle_b,
        (unsigned int)swizzle_m,
        (unsigned int)swizzle_s
    );
    swz_idx &= 255U;

    unsigned long long r = (unsigned long long)blockIdx.y * 16ULL + (unsigned long long)ty;
    unsigned long long c = (unsigned long long)blockIdx.x * 16ULL + (unsigned long long)tx;
    unsigned int ak = (unsigned int)act_kind;
    bool do_bf16 = (round_bf16 != 0ULL);

    if (swiglu_interleaved != 0ULL) {
        unsigned long long half_d_ff = half_n / 2ULL;
        unsigned long long d_ff = n / 2ULL;
        float r00 = 0.0f;
        float r01 = 0.0f;
        float r10 = 0.0f;
        float r11 = 0.0f;

        if (r < half_m && c < half_d_ff) {
            unsigned long long idx_up = r * half_n + 2ULL * c;
            unsigned long long idx_gt = idx_up + 1ULL;

            float u_m0 = m0[idx_up], u_m1 = m1[idx_up], u_m2 = m2[idx_up], u_m3 = m3[idx_up];
            float u_m4 = m4[idx_up], u_m5 = m5[idx_up], u_m6 = m6[idx_up];
            float u_u1 = u_m0 + u_m1;
            float u_u2 = u_m0 + u_m3;
            float u_u3 = u_u2 + u_m4;
            float u_u4 = u_u3 + u_m6;
            float u_u5 = u_u3 + u_m2;
            float u_u6 = u_u2 + u_m2;
            float u_u7 = u_u6 + u_m5;

            float g_m0 = m0[idx_gt], g_m1 = m1[idx_gt], g_m2 = m2[idx_gt], g_m3 = m3[idx_gt];
            float g_m4 = m4[idx_gt], g_m5 = m5[idx_gt], g_m6 = m6[idx_gt];
            float g_u1 = g_m0 + g_m1;
            float g_u2 = g_m0 + g_m3;
            float g_u3 = g_u2 + g_m4;
            float g_u4 = g_u3 + g_m6;
            float g_u5 = g_u3 + g_m2;
            float g_u6 = g_u2 + g_m2;
            float g_u7 = g_u6 + g_m5;

            r00 = subcubic_sw_silu(g_u1) * u_u1;
            r01 = subcubic_sw_silu(g_u7) * u_u7;
            r10 = subcubic_sw_silu(g_u4) * u_u4;
            r11 = subcubic_sw_silu(g_u5) * u_u5;

            if (do_bf16) {
                r00 = subcubic_sw_round_bf16(r00);
                r01 = subcubic_sw_round_bf16(r01);
                r10 = subcubic_sw_round_bf16(r10);
                r11 = subcubic_sw_round_bf16(r11);
            }
        }

        smem_stage[0][swz_idx] = r00;
        smem_stage[1][swz_idx] = r01;
        smem_stage[2][swz_idx] = r10;
        smem_stage[3][swz_idx] = r11;
        __syncthreads();

        if (r < half_m && c < half_d_ff) {
            float v00 = smem_stage[0][swz_idx];
            float v01 = smem_stage[1][swz_idx];
            float v10 = smem_stage[2][swz_idx];
            float v11 = smem_stage[3][swz_idx];

            unsigned long long r1 = r + half_m;
            unsigned long long c1 = c + half_d_ff;
            unsigned long long dst_r0 = (r < m) ? ((use_row_perm != 0ULL) ? (unsigned long long)row_perm[r] : r) : m;
            unsigned long long dst_r1 = (r1 < m) ? ((use_row_perm != 0ULL) ? (unsigned long long)row_perm[r1] : r1) : m;
            unsigned long long dst_c0 = (c < d_ff) ? ((use_col_perm != 0ULL) ? (unsigned long long)col_perm[c] : c) : d_ff;
            unsigned long long dst_c1 = (c1 < d_ff) ? ((use_col_perm != 0ULL) ? (unsigned long long)col_perm[c1] : c1) : d_ff;

            if (dst_r0 < m && dst_c0 < d_ff) out[dst_r0 * d_ff + dst_c0] = v00;
            if (dst_r0 < m && dst_c1 < d_ff) out[dst_r0 * d_ff + dst_c1] = v01;
            if (dst_r1 < m && dst_c0 < d_ff) out[dst_r1 * d_ff + dst_c0] = v10;
            if (dst_r1 < m && dst_c1 < d_ff) out[dst_r1 * d_ff + dst_c1] = v11;
        }
        return;
    }

    float v00 = 0.0f;
    float v01 = 0.0f;
    float v10 = 0.0f;
    float v11 = 0.0f;

    if (r < half_m && c < half_n) {
        unsigned long long idx = r * half_n + c;
        float vm0 = m0[idx], vm1 = m1[idx], vm2 = m2[idx], vm3 = m3[idx];
        float vm4 = m4[idx], vm5 = m5[idx], vm6 = m6[idx];

        float u1 = vm0 + vm1;
        float u2 = vm0 + vm3;
        float u3 = u2 + vm4;
        float u4 = u3 + vm6;
        float u5 = u3 + vm2;
        float u6 = u2 + vm2;
        float u7 = u6 + vm5;

        v00 = subcubic_sw_apply_act(u1, ak);
        v01 = subcubic_sw_apply_act(u7, ak);
        v10 = subcubic_sw_apply_act(u4, ak);
        v11 = subcubic_sw_apply_act(u5, ak);

        if (do_bf16) {
            v00 = subcubic_sw_round_bf16(v00);
            v01 = subcubic_sw_round_bf16(v01);
            v10 = subcubic_sw_round_bf16(v10);
            v11 = subcubic_sw_round_bf16(v11);
        }
    }

    smem_stage[0][swz_idx] = v00;
    smem_stage[1][swz_idx] = v01;
    smem_stage[2][swz_idx] = v10;
    smem_stage[3][swz_idx] = v11;
    __syncthreads();

    if (r < half_m && c < half_n) {
        float o00 = smem_stage[0][swz_idx];
        float o01 = smem_stage[1][swz_idx];
        float o10 = smem_stage[2][swz_idx];
        float o11 = smem_stage[3][swz_idx];

        unsigned long long r1 = r + half_m;
        unsigned long long c1 = c + half_n;
        unsigned long long dst_r0 = (r < m) ? ((use_row_perm != 0ULL) ? (unsigned long long)row_perm[r] : r) : m;
        unsigned long long dst_r1 = (r1 < m) ? ((use_row_perm != 0ULL) ? (unsigned long long)row_perm[r1] : r1) : m;
        unsigned long long dst_c0 = (c < n) ? ((use_col_perm != 0ULL) ? (unsigned long long)col_perm[c] : c) : n;
        unsigned long long dst_c1 = (c1 < n) ? ((use_col_perm != 0ULL) ? (unsigned long long)col_perm[c1] : c1) : n;

        if (dst_r0 < m && dst_c0 < n) out[dst_r0 * n + dst_c0] = o00;
        if (dst_r0 < m && dst_c1 < n) out[dst_r0 * n + dst_c1] = o01;
        if (dst_r1 < m && dst_c0 < n) out[dst_r1 * n + dst_c0] = o10;
        if (dst_r1 < m && dst_c1 < n) out[dst_r1 * n + dst_c1] = o11;
    }
}

// 4. General CuTe-Swizzled Shared-Memory Tiled GEMM with Fused EVT Epilogue
//    (LinearComb + Bias Broadcast + Residual Aux + ReLU/GeLU/SiLU + Register-Fused
//    SwiGluInterleaved via warp shuffle + BF16/FP8 Output Quantization).
//    Launch 2D grid: block = (16, 16, 1), grid = (ceil(N/16), ceil(M/16), 1).
__global__ void synop_evt_tiled_gemm_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long transpose_b,
    unsigned long long has_bias,
    unsigned long long has_residual,
    unsigned long long alpha_bits,
    unsigned long long beta_bits,
    unsigned long long act_kind,
    unsigned long long swiglu_interleaved,
    unsigned long long out_quant_mode,
    unsigned long long inv_scale_bits
) {
    // 16x16 tiles swizzled with Swizzle<2, 2, 2> (exact involution over 256 elements)
    __shared__ float tile_a[256];
    __shared__ float tile_b[256];

    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned long long row = (unsigned long long)blockIdx.y * 16ULL + (unsigned long long)ty;
    unsigned long long col = (unsigned long long)blockIdx.x * 16ULL + (unsigned long long)tx;

    float acc = 0.0f;
    unsigned long long num_tiles = (k + 15ULL) / 16ULL;

    for (unsigned long long t = 0ULL; t < num_tiles; ++t) {
        unsigned long long a_col = t * 16ULL + (unsigned long long)tx;
        unsigned long long b_row = t * 16ULL + (unsigned long long)ty;

        float a_val = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        float b_val = 0.0f;
        if (b_row < k && col < n) {
            b_val = (transpose_b != 0ULL) ? b[col * k + b_row] : b[b_row * n + col];
        }

        unsigned int a_smem_idx = subcubic_sw_swizzle_offset(ty * 16U + tx, 2U, 2U, 2U) & 255U;
        unsigned int b_smem_idx = subcubic_sw_swizzle_offset(ty * 16U + tx, 2U, 2U, 2U) & 255U;
        tile_a[a_smem_idx] = a_val;
        tile_b[b_smem_idx] = b_val;
        __syncthreads();

        #pragma unroll
        for (unsigned int kk = 0U; kk < 16U; ++kk) {
            unsigned int ai = subcubic_sw_swizzle_offset(ty * 16U + kk, 2U, 2U, 2U) & 255U;
            unsigned int bi = subcubic_sw_swizzle_offset(kk * 16U + tx, 2U, 2U, 2U) & 255U;
            acc = fmaf(tile_a[ai], tile_b[bi], acc);
        }
        __syncthreads();
    }

    float alpha = __uint_as_float((unsigned int)alpha_bits);
    float beta = __uint_as_float((unsigned int)beta_bits);
    float inv_scale = __uint_as_float((unsigned int)inv_scale_bits);
    if (inv_scale <= 0.0f) {
        inv_scale = 1.0f;
    }

    float val = alpha * acc;
    if (has_bias != 0ULL && col < n) {
        val += bias[col];
    }

    if (swiglu_interleaved != 0ULL) {
        // Adjacent even/odd threads (tx = 2p, 2p+1) reside in the same warp:
        // fuse silu(gate) * up purely in registers via warp XOR shuffle!
        float partner = __shfl_xor_sync(0xffffffffU, val, 1);
        if ((tx & 1U) == 0U && row < m && (col + 1ULL) < n) {
            unsigned long long d_ff = n / 2ULL;
            unsigned long long out_col = col / 2ULL;
            float res = subcubic_sw_silu(partner) * val;
            if (has_residual != 0ULL) {
                res += beta * residual[row * d_ff + out_col];
            }
            res = subcubic_sw_apply_act(res, (unsigned int)act_kind);
            res = subcubic_sw_apply_precision(res, (unsigned int)out_quant_mode, inv_scale);
            out[row * d_ff + out_col] = res;
        }
        return;
    }

    if (row < m && col < n) {
        if (has_residual != 0ULL) {
            val += beta * residual[row * n + col];
        }
        val = subcubic_sw_apply_act(val, (unsigned int)act_kind);
        val = subcubic_sw_apply_precision(val, (unsigned int)out_quant_mode, inv_scale);
        out[row * n + col] = val;
    }
}

} // extern "C"
