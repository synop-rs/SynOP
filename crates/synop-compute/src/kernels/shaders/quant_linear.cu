// Unified Quantized Block Linear CUDA Kernels (GGUF Q4_0 / Q8_0 / Q4_K / Q6_K + Group-INT4).
// Requires `common_ptx.cuh` to be prepended (warp_reduce_sum, synop_f16_to_f32,
// synop_bf16_to_f32, synop_load_typed, synop_store_typed).
//
// Grid layouts:
//   Single-row decode GEMV (`M < 4`):
//     blockDim = (128, 1, 1) -> 4 warps (32 lanes each) per threadblock
//     gridDim  = (ceil(out_features / 4), m_rows, 1)
//     Each warp computes one output element y[tok_row, out_col].
//   Multi-row register-tiled prefill GEMM (`TILE_M = 8`, `M >= 4`):
//     blockDim = (128, 1, 1) -> 4 warps (32 lanes each) per threadblock
//     gridDim  = (ceil(out_features / 4), ceil(m_rows / 8), 1)
//     Each warp dequantizes every weight block ONCE into registers and accumulates
//     up to 8 activation rows (`float acc[8]`) simultaneously (up to 8x less HBM weight traffic).
// Supports F32 (0), BF16 (1), and F16 (2) activations & outputs with optional fused bias epilogue.

__device__ __forceinline__ float synop_q_load_f32_bf16_f16(
    const void* __restrict__ ptr,
    unsigned long long idx,
    unsigned int dtype_code
) {
    if (dtype_code == 0u) {
        return ((const float*)ptr)[idx];
    } else if (dtype_code == 1u) {
        return synop_bf16_to_f32(((const unsigned short*)ptr)[idx]);
    } else {
        return synop_f16_to_f32(((const unsigned short*)ptr)[idx]);
    }
}

template <int X_DT>
__device__ __forceinline__ float synop_q_load_x(
    const void* __restrict__ ptr,
    unsigned long long idx
) {
    if (X_DT == 0) {
        return ((const float*)ptr)[idx];
    } else if (X_DT == 1) {
        return synop_bf16_to_f32(((const unsigned short*)ptr)[idx]);
    } else {
        return synop_f16_to_f32(((const unsigned short*)ptr)[idx]);
    }
}

template <int X_DT>
__device__ __forceinline__ void synop_q4_0_tile8_accum(
    const unsigned char* __restrict__ row_ptr,
    const void* __restrict__ x,
    unsigned long long x_base0,
    unsigned long long k_dim,
    unsigned long long blocks_per_row,
    unsigned int lane,
    unsigned int m_cnt,
    float (&acc)[8]
) {
    unsigned int lane_half = lane & 15u;
    unsigned int is_hi = lane >> 4;
    #pragma unroll 1
    for (unsigned long long b = 0ULL; b < blocks_per_row; ++b) {
        const unsigned char* bp = row_ptr + b * 18ULL;
        unsigned short d_bits = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
        float d = synop_f16_to_f32(d_bits);
        unsigned char byte_val = bp[2u + lane_half];
        int q = is_hi ? ((int)((byte_val >> 4) & 0x0Fu) - 8) : ((int)(byte_val & 0x0Fu) - 8);
        float w = d * (float)q;
        unsigned long long xb = x_base0 + b * 32ULL + (unsigned long long)lane;

        if (m_cnt == 8u) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r] = fmaf(w, synop_q_load_x<X_DT>(x, xb + (unsigned long long)r * k_dim), acc[r]);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if ((unsigned int)r < m_cnt) {
                    acc[r] = fmaf(w, synop_q_load_x<X_DT>(x, xb + (unsigned long long)r * k_dim), acc[r]);
                }
            }
        }
    }
}

template <int X_DT>
__device__ __forceinline__ void synop_q8_0_tile8_accum(
    const unsigned char* __restrict__ row_ptr,
    const void* __restrict__ x,
    unsigned long long x_base0,
    unsigned long long k_dim,
    unsigned long long blocks_per_row,
    unsigned int lane,
    unsigned int m_cnt,
    float (&acc)[8]
) {
    #pragma unroll 1
    for (unsigned long long b = 0ULL; b < blocks_per_row; ++b) {
        const unsigned char* bp = row_ptr + b * 34ULL;
        unsigned short d_bits = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
        float d = synop_f16_to_f32(d_bits);
        int q = (int)((signed char)bp[2u + lane]);
        float w = d * (float)q;
        unsigned long long xb = x_base0 + b * 32ULL + (unsigned long long)lane;

        if (m_cnt == 8u) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r] = fmaf(w, synop_q_load_x<X_DT>(x, xb + (unsigned long long)r * k_dim), acc[r]);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if ((unsigned int)r < m_cnt) {
                    acc[r] = fmaf(w, synop_q_load_x<X_DT>(x, xb + (unsigned long long)r * k_dim), acc[r]);
                }
            }
        }
    }
}

template <int X_DT>
__device__ __forceinline__ void synop_q4_k_tile8_accum(
    const unsigned char* __restrict__ row_ptr,
    const void* __restrict__ x,
    unsigned long long x_base0,
    unsigned long long k_dim,
    unsigned long long blocks_per_row,
    unsigned int lane,
    unsigned int m_cnt,
    float (&acc)[8]
) {
    #pragma unroll 1
    for (unsigned long long b = 0ULL; b < blocks_per_row; ++b) {
        const unsigned char* bp = row_ptr + b * 144ULL;
        unsigned short d_bits = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
        unsigned short dmin_bits = (unsigned short)bp[2] | ((unsigned short)bp[3] << 8);
        float d = synop_f16_to_f32(d_bits);
        float dmin = synop_f16_to_f32(dmin_bits);
        const unsigned char* sc_p = bp + 4;
        const unsigned char* qs = bp + 16;
        unsigned long long xb = x_base0 + b * 256ULL;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int j0 = g * 2;
            int j1 = g * 2 + 1;
            unsigned int sc0, min0, sc1, min1;
            if (j0 < 4) {
                sc0  = (unsigned int)(sc_p[j0] & 63u);
                min0 = (unsigned int)(sc_p[j0 + 4] & 63u);
                sc1  = (unsigned int)(sc_p[j1] & 63u);
                min1 = (unsigned int)(sc_p[j1 + 4] & 63u);
            } else {
                sc0  = (unsigned int)((sc_p[j0 + 4] & 0x0Fu) | ((sc_p[j0 - 4] >> 6) << 4));
                min0 = (unsigned int)((sc_p[j0 + 4] >> 4)    | ((sc_p[j0] >> 6) << 4));
                sc1  = (unsigned int)((sc_p[j1 + 4] & 0x0Fu) | ((sc_p[j1 - 4] >> 6) << 4));
                min1 = (unsigned int)((sc_p[j1 + 4] >> 4)    | ((sc_p[j1] >> 6) << 4));
            }
            unsigned char q = qs[g * 32 + (int)lane];
            float v0 = fmaf(d * (float)sc0, (float)(q & 0x0Fu), -(dmin * (float)min0));
            float v1 = fmaf(d * (float)sc1, (float)((q >> 4) & 0x0Fu), -(dmin * (float)min1));
            unsigned long long xb0 = xb + (unsigned long long)(g * 64) + (unsigned long long)lane;
            unsigned long long xb1 = xb0 + 32ULL;

            if (m_cnt == 8u) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    unsigned long long roff = (unsigned long long)r * k_dim;
                    acc[r] = fmaf(v0, synop_q_load_x<X_DT>(x, xb0 + roff), acc[r]);
                    acc[r] = fmaf(v1, synop_q_load_x<X_DT>(x, xb1 + roff), acc[r]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if ((unsigned int)r < m_cnt) {
                        unsigned long long roff = (unsigned long long)r * k_dim;
                        acc[r] = fmaf(v0, synop_q_load_x<X_DT>(x, xb0 + roff), acc[r]);
                        acc[r] = fmaf(v1, synop_q_load_x<X_DT>(x, xb1 + roff), acc[r]);
                    }
                }
            }
        }
    }
}

template <int X_DT>
__device__ __forceinline__ void synop_q6_k_tile8_accum(
    const unsigned char* __restrict__ row_ptr,
    const void* __restrict__ x,
    unsigned long long x_base0,
    unsigned long long k_dim,
    unsigned long long blocks_per_row,
    unsigned int lane,
    unsigned int m_cnt,
    float (&acc)[8]
) {
    unsigned int is = lane >> 4; // 0 for lane 0..15, 1 for lane 16..31
    #pragma unroll 1
    for (unsigned long long b = 0ULL; b < blocks_per_row; ++b) {
        const unsigned char* bp = row_ptr + b * 210ULL;
        unsigned short d_bits = (unsigned short)bp[208] | ((unsigned short)bp[209] << 8);
        float d = synop_f16_to_f32(d_bits);
        unsigned long long xb = x_base0 + b * 256ULL;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned int y_base = (unsigned int)half * 128u;
            unsigned int ql_base = (unsigned int)half * 64u;
            unsigned int qh_base = 128u + (unsigned int)half * 32u;
            unsigned int sc_base = 192u + (unsigned int)half * 8u;

            unsigned char ql0 = bp[ql_base + lane];
            unsigned char ql1 = bp[ql_base + 32u + lane];
            unsigned char qh  = bp[qh_base + lane];

            int q1 = (int)((ql0 & 0x0Fu) | ((qh & 0x03u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qh >> 2) & 0x03u) << 4)) - 32;
            int q3 = (int)(((ql0 >> 4) & 0x0Fu) | (((qh >> 4) & 0x03u) << 4)) - 32;
            int q4 = (int)(((ql1 >> 4) & 0x0Fu) | (((qh >> 6) & 0x03u) << 4)) - 32;

            int s1 = (int)((signed char)bp[sc_base + is]);
            int s2 = (int)((signed char)bp[sc_base + is + 2u]);
            int s3 = (int)((signed char)bp[sc_base + is + 4u]);
            int s4 = (int)((signed char)bp[sc_base + is + 6u]);

            float w1 = d * (float)(s1 * q1);
            float w2 = d * (float)(s2 * q2);
            float w3 = d * (float)(s3 * q3);
            float w4 = d * (float)(s4 * q4);

            unsigned long long xb0 = xb + (unsigned long long)(y_base + lane);
            if (m_cnt == 8u) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    unsigned long long xr = xb0 + (unsigned long long)r * k_dim;
                    acc[r] = fmaf(w1, synop_q_load_x<X_DT>(x, xr), acc[r]);
                    acc[r] = fmaf(w2, synop_q_load_x<X_DT>(x, xr + 32ULL), acc[r]);
                    acc[r] = fmaf(w3, synop_q_load_x<X_DT>(x, xr + 64ULL), acc[r]);
                    acc[r] = fmaf(w4, synop_q_load_x<X_DT>(x, xr + 96ULL), acc[r]);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if ((unsigned int)r < m_cnt) {
                        unsigned long long xr = xb0 + (unsigned long long)r * k_dim;
                        acc[r] = fmaf(w1, synop_q_load_x<X_DT>(x, xr), acc[r]);
                        acc[r] = fmaf(w2, synop_q_load_x<X_DT>(x, xr + 32ULL), acc[r]);
                        acc[r] = fmaf(w3, synop_q_load_x<X_DT>(x, xr + 64ULL), acc[r]);
                        acc[r] = fmaf(w4, synop_q_load_x<X_DT>(x, xr + 96ULL), acc[r]);
                    }
                }
            }
        }
    }
}

template <int X_DT>
__device__ __forceinline__ float synop_q_dot4_row(
    const void* __restrict__ x,
    unsigned long long xr,
    bool aligned16,
    float w0, float w1, float w2, float w3,
    float acc
) {
    if (X_DT == 0) {
        if (aligned16) {
            float4 a = ((const float4*)x)[xr >> 2];
            acc = fmaf(w0, a.x, acc);
            acc = fmaf(w1, a.y, acc);
            acc = fmaf(w2, a.z, acc);
            acc = fmaf(w3, a.w, acc);
            return acc;
        }
        const float* xp = ((const float*)x) + xr;
        acc = fmaf(w0, xp[0], acc);
        acc = fmaf(w1, xp[1], acc);
        acc = fmaf(w2, xp[2], acc);
        acc = fmaf(w3, xp[3], acc);
        return acc;
    } else if (X_DT == 1) {
        if (aligned16) {
            uint2 v = ((const uint2*)x)[xr >> 2];
            acc = fmaf(w0, synop_bf16_to_f32((unsigned short)(v.x & 0xFFFFu)), acc);
            acc = fmaf(w1, synop_bf16_to_f32((unsigned short)(v.x >> 16)), acc);
            acc = fmaf(w2, synop_bf16_to_f32((unsigned short)(v.y & 0xFFFFu)), acc);
            acc = fmaf(w3, synop_bf16_to_f32((unsigned short)(v.y >> 16)), acc);
            return acc;
        }
        const unsigned short* xp = ((const unsigned short*)x) + xr;
        acc = fmaf(w0, synop_bf16_to_f32(xp[0]), acc);
        acc = fmaf(w1, synop_bf16_to_f32(xp[1]), acc);
        acc = fmaf(w2, synop_bf16_to_f32(xp[2]), acc);
        acc = fmaf(w3, synop_bf16_to_f32(xp[3]), acc);
        return acc;
    } else {
        if (aligned16) {
            uint2 v = ((const uint2*)x)[xr >> 2];
            acc = fmaf(w0, synop_f16_to_f32((unsigned short)(v.x & 0xFFFFu)), acc);
            acc = fmaf(w1, synop_f16_to_f32((unsigned short)(v.x >> 16)), acc);
            acc = fmaf(w2, synop_f16_to_f32((unsigned short)(v.y & 0xFFFFu)), acc);
            acc = fmaf(w3, synop_f16_to_f32((unsigned short)(v.y >> 16)), acc);
            return acc;
        }
        const unsigned short* xp = ((const unsigned short*)x) + xr;
        acc = fmaf(w0, synop_f16_to_f32(xp[0]), acc);
        acc = fmaf(w1, synop_f16_to_f32(xp[1]), acc);
        acc = fmaf(w2, synop_f16_to_f32(xp[2]), acc);
        acc = fmaf(w3, synop_f16_to_f32(xp[3]), acc);
        return acc;
    }
}

template <int X_DT>
__device__ __forceinline__ void synop_group_int4_tile8_accum(
    const unsigned int* __restrict__ qw_row,
    const void* __restrict__ scales,
    const unsigned int* __restrict__ qz_row,
    const void* __restrict__ x,
    unsigned long long sc_row_off,
    unsigned long long x_base0,
    unsigned long long words_per_row,
    unsigned long long in_features,
    unsigned long long group_size,
    unsigned int sc_code,
    unsigned long long has_qzeros,
    bool aligned16,
    unsigned int lane,
    unsigned int m_cnt,
    float (&acc)[8]
) {
    unsigned int words_per_group = (unsigned int)(group_size >> 3);
    #pragma unroll 1
    for (unsigned long long w = (unsigned long long)lane; w < words_per_row; w += 32ULL) {
        unsigned int packed = qw_row[w];
        unsigned long long k0 = w << 3;
        unsigned long long g = (unsigned long long)((unsigned int)w / words_per_group);
        float sc = synop_q_load_f32_bf16_f16(scales, sc_row_off + g, sc_code);
        float zp = 8.0f;
        if (has_qzeros) {
            unsigned int zw = qz_row[g >> 3];
            zp = (float)((zw >> ((unsigned int)(g & 7ULL) * 4u)) & 0x0Fu);
        }

        unsigned long long x_k0 = x_base0 + k0;
        #pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            unsigned int p4 = (half == 0) ? packed : (packed >> 16);
            float w0 = ((float)((p4 >>  0) & 0x0Fu) - zp) * sc;
            float w1 = ((float)((p4 >>  4) & 0x0Fu) - zp) * sc;
            float w2 = ((float)((p4 >>  8) & 0x0Fu) - zp) * sc;
            float w3 = ((float)((p4 >> 12) & 0x0Fu) - zp) * sc;
            unsigned long long xh = x_k0 + (unsigned long long)(half * 4);
            if (m_cnt == 8u) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[r] = synop_q_dot4_row<X_DT>(
                        x, xh + (unsigned long long)r * in_features, aligned16,
                        w0, w1, w2, w3, acc[r]
                    );
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if ((unsigned int)r < m_cnt) {
                        acc[r] = synop_q_dot4_row<X_DT>(
                            x, xh + (unsigned long long)r * in_features, aligned16,
                            w0, w1, w2, w3, acc[r]
                        );
                    }
                }
            }
        }
    }
}

extern "C" {

// ============================================================================
// 1. GGUF Q4_0 Linear (32 elements / 18 bytes: f16 d [2B] + qs[16] [16B])
//    Low nibble qs[j] & 0xF -> j (0..15); High nibble (qs[j] >> 4) & 0xF -> j + 16 (16..31)
// ============================================================================
__global__ void synop_gguf_q4_0_linear(
    const unsigned char* __restrict__ w_raw,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long blocks_per_row,
    unsigned long long x_dc,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long tok_row = (unsigned long long)blockIdx.y;
    if (out_col >= out_features || tok_row >= m_rows) return;

    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long row_bytes = blocks_per_row * 18ULL;
    const unsigned char* row_ptr = w_raw + out_col * row_bytes;
    unsigned long long x_base = tok_row * (blocks_per_row * 32ULL);

    unsigned int lane_half = lane & 15u;
    unsigned int is_hi = lane >> 4;
    float acc = 0.0f;

    for (unsigned long long b = 0ULL; b < blocks_per_row; ++b) {
        const unsigned char* bp = row_ptr + b * 18ULL;
        unsigned short d_bits = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
        float d = synop_f16_to_f32(d_bits);
        unsigned char byte_val = bp[2u + lane_half];
        int q = is_hi ? ((int)((byte_val >> 4) & 0x0Fu) - 8) : ((int)(byte_val & 0x0Fu) - 8);
        float xv = synop_load_typed(x, x_base + b * 32ULL + (unsigned long long)lane, x_code);
        acc = fmaf(d * (float)q, xv, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_bias) {
            acc += synop_load_typed(bias, out_col, (unsigned int)bias_dc);
        }
        synop_store_typed(y, tok_row * out_features + out_col, acc, x_code);
    }
}

// ============================================================================
// 2. GGUF Q8_0 Linear (32 elements / 34 bytes: f16 d [2B] + qs[32] i8 [32B])
// ============================================================================
__global__ void synop_gguf_q8_0_linear(
    const unsigned char* __restrict__ w_raw,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long blocks_per_row,
    unsigned long long x_dc,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long tok_row = (unsigned long long)blockIdx.y;
    if (out_col >= out_features || tok_row >= m_rows) return;

    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long row_bytes = blocks_per_row * 34ULL;
    const unsigned char* row_ptr = w_raw + out_col * row_bytes;
    unsigned long long x_base = tok_row * (blocks_per_row * 32ULL);

    float acc = 0.0f;
    for (unsigned long long b = 0ULL; b < blocks_per_row; ++b) {
        const unsigned char* bp = row_ptr + b * 34ULL;
        unsigned short d_bits = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
        float d = synop_f16_to_f32(d_bits);
        int q = (int)((signed char)bp[2u + lane]);
        float xv = synop_load_typed(x, x_base + b * 32ULL + (unsigned long long)lane, x_code);
        acc = fmaf(d * (float)q, xv, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_bias) {
            acc += synop_load_typed(bias, out_col, (unsigned int)bias_dc);
        }
        synop_store_typed(y, tok_row * out_features + out_col, acc, x_code);
    }
}

// ============================================================================
// 3. GGUF Q4_K Linear (256 elements / 144 bytes: f16 d [2B], f16 dmin [2B],
//    scales[12] [12B] 6-bit packed scale & min, qs[128] [128B])
// ============================================================================
__global__ void synop_gguf_q4_k_linear(
    const unsigned char* __restrict__ w_raw,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long blocks_per_row,
    unsigned long long x_dc,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long tok_row = (unsigned long long)blockIdx.y;
    if (out_col >= out_features || tok_row >= m_rows) return;

    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long row_bytes = blocks_per_row * 144ULL;
    const unsigned char* row_ptr = w_raw + out_col * row_bytes;
    unsigned long long x_base = tok_row * (blocks_per_row * 256ULL);

    float acc = 0.0f;
    for (unsigned long long b = 0ULL; b < blocks_per_row; ++b) {
        const unsigned char* bp = row_ptr + b * 144ULL;
        unsigned short d_bits = (unsigned short)bp[0] | ((unsigned short)bp[1] << 8);
        unsigned short dmin_bits = (unsigned short)bp[2] | ((unsigned short)bp[3] << 8);
        float d = synop_f16_to_f32(d_bits);
        float dmin = synop_f16_to_f32(dmin_bits);
        const unsigned char* sc_p = bp + 4;
        const unsigned char* qs = bp + 16;
        unsigned long long xb = x_base + b * 256ULL;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int j0 = g * 2;
            int j1 = g * 2 + 1;
            unsigned int sc0, m0, sc1, m1;
            if (j0 < 4) {
                sc0 = (unsigned int)(sc_p[j0] & 63u);
                m0  = (unsigned int)(sc_p[j0 + 4] & 63u);
                sc1 = (unsigned int)(sc_p[j1] & 63u);
                m1  = (unsigned int)(sc_p[j1 + 4] & 63u);
            } else {
                sc0 = (unsigned int)((sc_p[j0 + 4] & 0x0Fu) | ((sc_p[j0 - 4] >> 6) << 4));
                m0  = (unsigned int)((sc_p[j0 + 4] >> 4)    | ((sc_p[j0] >> 6) << 4));
                sc1 = (unsigned int)((sc_p[j1 + 4] & 0x0Fu) | ((sc_p[j1 - 4] >> 6) << 4));
                m1  = (unsigned int)((sc_p[j1 + 4] >> 4)    | ((sc_p[j1] >> 6) << 4));
            }
            unsigned char q = qs[g * 32 + (int)lane];
            float v0 = fmaf(d * (float)sc0, (float)(q & 0x0Fu), -(dmin * (float)m0));
            float v1 = fmaf(d * (float)sc1, (float)((q >> 4) & 0x0Fu), -(dmin * (float)m1));
            float x0 = synop_load_typed(x, xb + (unsigned long long)(g * 64) + (unsigned long long)lane, x_code);
            float x1 = synop_load_typed(x, xb + (unsigned long long)(g * 64 + 32) + (unsigned long long)lane, x_code);
            acc = fmaf(v0, x0, acc);
            acc = fmaf(v1, x1, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_bias) {
            acc += synop_load_typed(bias, out_col, (unsigned int)bias_dc);
        }
        synop_store_typed(y, tok_row * out_features + out_col, acc, x_code);
    }
}

// ============================================================================
// 4. GGUF Q6_K Linear (256 elements / 210 bytes: ql[128] [0..128],
//    qh[64] [128..192], scales[16] i8 [192..208], trailing f16 d [208..210])
// ============================================================================
__global__ void synop_gguf_q6_k_linear(
    const unsigned char* __restrict__ w_raw,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long blocks_per_row,
    unsigned long long x_dc,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long tok_row = (unsigned long long)blockIdx.y;
    if (out_col >= out_features || tok_row >= m_rows) return;

    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long row_bytes = blocks_per_row * 210ULL;
    const unsigned char* row_ptr = w_raw + out_col * row_bytes;
    unsigned long long x_base = tok_row * (blocks_per_row * 256ULL);
    unsigned int is = lane >> 4; // 0 for lane 0..15, 1 for lane 16..31

    float acc = 0.0f;
    for (unsigned long long b = 0ULL; b < blocks_per_row; ++b) {
        const unsigned char* bp = row_ptr + b * 210ULL;
        unsigned short d_bits = (unsigned short)bp[208] | ((unsigned short)bp[209] << 8);
        float d = synop_f16_to_f32(d_bits);
        unsigned long long xb = x_base + b * 256ULL;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned int y_base = (unsigned int)half * 128u;
            unsigned int ql_base = (unsigned int)half * 64u;
            unsigned int qh_base = 128u + (unsigned int)half * 32u;
            unsigned int sc_base = 192u + (unsigned int)half * 8u;

            unsigned char ql0 = bp[ql_base + lane];
            unsigned char ql1 = bp[ql_base + 32u + lane];
            unsigned char qh  = bp[qh_base + lane];

            int q1 = (int)((ql0 & 0x0Fu) | ((qh & 0x03u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qh >> 2) & 0x03u) << 4)) - 32;
            int q3 = (int)(((ql0 >> 4) & 0x0Fu) | (((qh >> 4) & 0x03u) << 4)) - 32;
            int q4 = (int)(((ql1 >> 4) & 0x0Fu) | (((qh >> 6) & 0x03u) << 4)) - 32;

            float s1 = (float)((signed char)bp[sc_base + is]);
            float s2 = (float)((signed char)bp[sc_base + is + 2u]);
            float s3 = (float)((signed char)bp[sc_base + is + 4u]);
            float s4 = (float)((signed char)bp[sc_base + is + 6u]);

            float x1 = synop_load_typed(x, xb + (unsigned long long)(y_base + lane), x_code);
            float x2 = synop_load_typed(x, xb + (unsigned long long)(y_base + lane + 32u), x_code);
            float x3 = synop_load_typed(x, xb + (unsigned long long)(y_base + lane + 64u), x_code);
            float x4 = synop_load_typed(x, xb + (unsigned long long)(y_base + lane + 96u), x_code);

            float local = 0.0f;
            local = fmaf(s1 * (float)q1, x1, local);
            local = fmaf(s2 * (float)q2, x2, local);
            local = fmaf(s3 * (float)q3, x3, local);
            local = fmaf(s4 * (float)q4, x4, local);
            acc = fmaf(d, local, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_bias) {
            acc += synop_load_typed(bias, out_col, (unsigned int)bias_dc);
        }
        synop_store_typed(y, tok_row * out_features + out_col, acc, x_code);
    }
}

// ============================================================================
// 5. Group-INT4 Canonical N-Major Linear
//    qweight_u32: [N, K / 8] U32 (8 nibbles LSB-first along K)
//    scales:      [N, K / group_size] (F32/BF16/F16)
//    qzeros_u32:  optional [N, ceil((K / group_size) / 8)] U32 (if absent, zero = 8)
// ============================================================================
__global__ void synop_group_int4_linear(
    const unsigned int* __restrict__ qweight,
    const void* __restrict__ scales,
    const unsigned int* __restrict__ qzeros,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long in_features,
    unsigned long long group_size,
    unsigned long long x_dc,
    unsigned long long scales_dc,
    unsigned long long has_qzeros,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long tok_row = (unsigned long long)blockIdx.y;
    if (out_col >= out_features || tok_row >= m_rows) return;

    unsigned int x_code = (unsigned int)x_dc;
    unsigned int sc_code = (unsigned int)scales_dc;
    unsigned long long words_per_row = in_features >> 3;
    unsigned long long num_groups = in_features / group_size;
    unsigned long long qz_words = (num_groups + 7ULL) >> 3;

    const unsigned int* qw_row = qweight + out_col * words_per_row;
    const unsigned int* qz_row = qzeros + out_col * qz_words;
    unsigned long long sc_row_off = out_col * num_groups;
    unsigned long long x_base = tok_row * in_features;

    float acc = 0.0f;
    for (unsigned long long w = (unsigned long long)lane; w < words_per_row; w += 32ULL) {
        unsigned int packed = qw_row[w];
        unsigned long long k0 = w << 3;
        unsigned long long g = k0 / group_size;
        float sc = synop_load_typed(scales, sc_row_off + g, sc_code);
        float zp = 8.0f;
        if (has_qzeros) {
            unsigned int zw = qz_row[g >> 3];
            zp = (float)((zw >> ((unsigned int)(g & 7ULL) * 4u)) & 0x0Fu);
        }

        float local = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float q = (float)((packed >> (i * 4)) & 0x0Fu);
            float xv = synop_load_typed(x, x_base + k0 + (unsigned long long)i, x_code);
            local = fmaf(q - zp, xv, local);
        }
        acc = fmaf(sc, local, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        if (has_bias) {
            acc += synop_load_typed(bias, out_col, (unsigned int)bias_dc);
        }
        synop_store_typed(y, tok_row * out_features + out_col, acc, x_code);
    }
}

// ============================================================================
// 6. Multi-Row Register-Tiled Prefill GEMM (`TILE_M = 8`) — GGUF Q4_0
//    gridDim = (ceil(out_features / 4), ceil(m_rows / 8), 1), blockDim = (128, 1, 1)
//    Loads & dequantizes each Q4_0 block ONCE into registers, then accumulates
//    across up to 8 input rows simultaneously (`float acc[8]`).
// ============================================================================
__global__ void synop_gguf_q4_0_linear_tile8(
    const unsigned char* __restrict__ w_raw,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long blocks_per_row,
    unsigned long long x_dc,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long row0 = (unsigned long long)blockIdx.y * 8ULL;
    if (out_col >= out_features || row0 >= m_rows) return;

    unsigned long long rem = m_rows - row0;
    unsigned int m_cnt = (rem < 8ULL) ? (unsigned int)rem : 8u;
    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long k_dim = blocks_per_row * 32ULL;
    unsigned long long row_bytes = blocks_per_row * 18ULL;
    const unsigned char* row_ptr = w_raw + out_col * row_bytes;
    unsigned long long x_base0 = row0 * k_dim;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (x_code == 0u) {
        synop_q4_0_tile8_accum<0>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    } else if (x_code == 1u) {
        synop_q4_0_tile8_accum<1>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    } else {
        synop_q4_0_tile8_accum<2>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    }

    float bias_val = 0.0f;
    if (lane == 0u && has_bias) {
        bias_val = synop_q_load_f32_bf16_f16(bias, out_col, (unsigned int)bias_dc);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((unsigned int)r < m_cnt) {
            float sum = warp_reduce_sum(acc[r]);
            if (lane == 0u) {
                synop_store_typed(y, (row0 + (unsigned long long)r) * out_features + out_col, sum + bias_val, x_code);
            }
        }
    }
}

// ============================================================================
// 7. Multi-Row Register-Tiled Prefill GEMM (`TILE_M = 8`) — GGUF Q8_0
// ============================================================================
__global__ void synop_gguf_q8_0_linear_tile8(
    const unsigned char* __restrict__ w_raw,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long blocks_per_row,
    unsigned long long x_dc,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long row0 = (unsigned long long)blockIdx.y * 8ULL;
    if (out_col >= out_features || row0 >= m_rows) return;

    unsigned long long rem = m_rows - row0;
    unsigned int m_cnt = (rem < 8ULL) ? (unsigned int)rem : 8u;
    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long k_dim = blocks_per_row * 32ULL;
    unsigned long long row_bytes = blocks_per_row * 34ULL;
    const unsigned char* row_ptr = w_raw + out_col * row_bytes;
    unsigned long long x_base0 = row0 * k_dim;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (x_code == 0u) {
        synop_q8_0_tile8_accum<0>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    } else if (x_code == 1u) {
        synop_q8_0_tile8_accum<1>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    } else {
        synop_q8_0_tile8_accum<2>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    }

    float bias_val = 0.0f;
    if (lane == 0u && has_bias) {
        bias_val = synop_q_load_f32_bf16_f16(bias, out_col, (unsigned int)bias_dc);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((unsigned int)r < m_cnt) {
            float sum = warp_reduce_sum(acc[r]);
            if (lane == 0u) {
                synop_store_typed(y, (row0 + (unsigned long long)r) * out_features + out_col, sum + bias_val, x_code);
            }
        }
    }
}

// ============================================================================
// 8. Multi-Row Register-Tiled Prefill GEMM (`TILE_M = 8`) — GGUF Q4_K
// ============================================================================
__global__ void synop_gguf_q4_k_linear_tile8(
    const unsigned char* __restrict__ w_raw,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long blocks_per_row,
    unsigned long long x_dc,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long row0 = (unsigned long long)blockIdx.y * 8ULL;
    if (out_col >= out_features || row0 >= m_rows) return;

    unsigned long long rem = m_rows - row0;
    unsigned int m_cnt = (rem < 8ULL) ? (unsigned int)rem : 8u;
    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long k_dim = blocks_per_row * 256ULL;
    unsigned long long row_bytes = blocks_per_row * 144ULL;
    const unsigned char* row_ptr = w_raw + out_col * row_bytes;
    unsigned long long x_base0 = row0 * k_dim;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (x_code == 0u) {
        synop_q4_k_tile8_accum<0>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    } else if (x_code == 1u) {
        synop_q4_k_tile8_accum<1>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    } else {
        synop_q4_k_tile8_accum<2>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    }

    float bias_val = 0.0f;
    if (lane == 0u && has_bias) {
        bias_val = synop_q_load_f32_bf16_f16(bias, out_col, (unsigned int)bias_dc);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((unsigned int)r < m_cnt) {
            float sum = warp_reduce_sum(acc[r]);
            if (lane == 0u) {
                synop_store_typed(y, (row0 + (unsigned long long)r) * out_features + out_col, sum + bias_val, x_code);
            }
        }
    }
}

// ============================================================================
// 9. Multi-Row Register-Tiled Prefill GEMM (`TILE_M = 8`) — GGUF Q6_K
// ============================================================================
__global__ void __launch_bounds__(128, 8) synop_gguf_q6_k_linear_tile8(
    const unsigned char* __restrict__ w_raw,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long blocks_per_row,
    unsigned long long x_dc,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long row0 = (unsigned long long)blockIdx.y * 8ULL;
    if (out_col >= out_features || row0 >= m_rows) return;

    unsigned long long rem = m_rows - row0;
    unsigned int m_cnt = (rem < 8ULL) ? (unsigned int)rem : 8u;
    unsigned int x_code = (unsigned int)x_dc;
    unsigned long long k_dim = blocks_per_row * 256ULL;
    unsigned long long row_bytes = blocks_per_row * 210ULL;
    const unsigned char* row_ptr = w_raw + out_col * row_bytes;
    unsigned long long x_base0 = row0 * k_dim;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (x_code == 0u) {
        synop_q6_k_tile8_accum<0>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    } else if (x_code == 1u) {
        synop_q6_k_tile8_accum<1>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    } else {
        synop_q6_k_tile8_accum<2>(row_ptr, x, x_base0, k_dim, blocks_per_row, lane, m_cnt, acc);
    }

    float bias_val = 0.0f;
    if (lane == 0u && has_bias) {
        bias_val = synop_q_load_f32_bf16_f16(bias, out_col, (unsigned int)bias_dc);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((unsigned int)r < m_cnt) {
            float sum = warp_reduce_sum(acc[r]);
            if (lane == 0u) {
                synop_store_typed(y, (row0 + (unsigned long long)r) * out_features + out_col, sum + bias_val, x_code);
            }
        }
    }
}

// ============================================================================
// 10. Multi-Row Register-Tiled Prefill GEMM (`TILE_M = 8`) — Group-INT4
//     Loads & dequantizes each 8-nibble U32 weight word ONCE into registers,
//     then accumulates across up to 8 input rows using vectorized activation loads.
// ============================================================================
__global__ void __launch_bounds__(128, 8) synop_group_int4_linear_tile8(
    const unsigned int* __restrict__ qweight,
    const void* __restrict__ scales,
    const unsigned int* __restrict__ qzeros,
    const void* __restrict__ x,
    const void* __restrict__ bias,
    void* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long in_features,
    unsigned long long group_size,
    unsigned long long x_dc,
    unsigned long long scales_dc,
    unsigned long long has_qzeros,
    unsigned long long has_bias,
    unsigned long long bias_dc
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)warp_id;
    unsigned long long row0 = (unsigned long long)blockIdx.y * 8ULL;
    if (out_col >= out_features || row0 >= m_rows) return;

    unsigned long long rem = m_rows - row0;
    unsigned int m_cnt = (rem < 8ULL) ? (unsigned int)rem : 8u;
    unsigned int x_code = (unsigned int)x_dc;
    unsigned int sc_code = (unsigned int)scales_dc;
    unsigned long long words_per_row = in_features >> 3;
    unsigned long long num_groups = in_features / group_size;
    unsigned long long qz_words = (num_groups + 7ULL) >> 3;

    const unsigned int* qw_row = qweight + out_col * words_per_row;
    const unsigned int* qz_row = qzeros + out_col * qz_words;
    unsigned long long sc_row_off = out_col * num_groups;
    unsigned long long x_base0 = row0 * in_features;
    bool aligned16 = ((((unsigned long long)x) & 15ULL) == 0ULL);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (x_code == 0u) {
        synop_group_int4_tile8_accum<0>(
            qw_row, scales, qz_row, x, sc_row_off, x_base0,
            words_per_row, in_features, group_size, sc_code, has_qzeros, aligned16, lane, m_cnt, acc
        );
    } else if (x_code == 1u) {
        synop_group_int4_tile8_accum<1>(
            qw_row, scales, qz_row, x, sc_row_off, x_base0,
            words_per_row, in_features, group_size, sc_code, has_qzeros, aligned16, lane, m_cnt, acc
        );
    } else {
        synop_group_int4_tile8_accum<2>(
            qw_row, scales, qz_row, x, sc_row_off, x_base0,
            words_per_row, in_features, group_size, sc_code, has_qzeros, aligned16, lane, m_cnt, acc
        );
    }

    float bias_val = 0.0f;
    if (lane == 0u && has_bias) {
        bias_val = synop_q_load_f32_bf16_f16(bias, out_col, (unsigned int)bias_dc);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((unsigned int)r < m_cnt) {
            float sum = warp_reduce_sum(acc[r]);
            if (lane == 0u) {
                synop_store_typed(y, (row0 + (unsigned long long)r) * out_features + out_col, sum + bias_val, x_code);
            }
        }
    }
}

} // extern "C"
