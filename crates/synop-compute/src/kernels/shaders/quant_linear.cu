// Unified Quantized Block Linear CUDA Kernels (GGUF Q4_0 / Q8_0 / Q4_K / Q6_K + Group-INT4).
// Requires `common_ptx.cuh` to be prepended (warp_reduce_sum, synop_f16_to_f32,
// synop_load_typed, synop_store_typed).
//
// Grid layout for all kernels:
//   blockDim = (128, 1, 1) -> 4 warps (32 lanes each) per threadblock
//   gridDim  = (ceil(out_features / 4), m_rows, 1)
// Each warp computes one output element y[tok_row, out_col] cooperatively across K
// using __shfl_down_sync warp reduction. Supports F32 (0), BF16 (1), and F16 (2)
// activations & outputs directly in registers with optional fused bias epilogue.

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

} // extern "C"
