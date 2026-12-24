// FlashAttention-2 (BF16/F16/FP8) & FlashAttention-3 (E4M3 Tensor Core) Forward Kernels.
// Requires `common_ptx.cuh` + `l1_fa_ptx.cuh` to be prepended.

template <bool IS_F16>
__device__ __forceinline__ unsigned int synop_pack_half2_t(float a, float b) {
    return IS_F16 ? synop_pack_f16x2(a, b) : synop_pack_bf16x2(a, b);
}

template <bool IS_F16>
__device__ __forceinline__ void synop_mma_m16n8k16_t(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
    if (IS_F16) {
        synop_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
    } else {
        synop_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
    }
}

__device__ __forceinline__ unsigned int synop_fp8x2_to_bf16x2(unsigned short packed_fp8) {
    unsigned char b0 = (unsigned char)(packed_fp8 & 0xFFU);
    unsigned char b1 = (unsigned char)(packed_fp8 >> 8);
    auto dec_bf16 = [](unsigned char v) -> unsigned int {
        unsigned int sign = ((unsigned int)(v & 0x80U)) << 8;
        unsigned int exp = (v >> 3) & 0x0FU;
        unsigned int mant = v & 0x07U;
        if (exp == 0U) {
            if (mant == 0U) return sign;
            float f = (float)mant * (1.0f / 512.0f);
            unsigned int u = __float_as_uint(sign ? -f : f);
            return (u >> 16) & 0xFFFFU;
        }
        if (exp == 15U && mant == 7U) return sign | 0x7FC0U;
        return sign | ((exp + 120U) << 7) | (mant << 4);
    };
    return dec_bf16(b0) | (dec_bf16(b1) << 16);
}

__device__ __forceinline__ unsigned short synop_pack_fp8x2(float a, float b) {
    auto enc = [](float x) -> unsigned char {
        unsigned int bits = __float_as_uint(x);
        unsigned char sign = (unsigned char)((bits >> 24) & 0x80U);
        float ax = fabsf(x);
        if (ax != ax) return (unsigned char)(sign | 0x7FU);
        if (ax >= 448.0f) return (unsigned char)(sign | 0x7EU);
        if (ax < (1.0f / 512.0f)) return (unsigned char)(sign | ((unsigned int)rintf(ax * 512.0f) & 0x07U));
        unsigned int ab = __float_as_uint(ax);
        int exp = (int)((ab >> 23) & 0xFFU) - 120;
        if (exp <= 0) {
            unsigned int q = (unsigned int)rintf(ax * 512.0f);
            return (q >= 8U) ? (unsigned char)(sign | (1U << 3)) : (unsigned char)(sign | (q & 0x07U));
        }
        unsigned int mant = (ab >> 20) & 0x07U;
        unsigned int rem = ab & 0xFFFFFU;
        unsigned int code = ((unsigned int)exp << 3) | mant;
        if (rem > 0x80000U || (rem == 0x80000U && (code & 1U))) code += 1U;
        if (code > 0x7EU) code = 0x7EU;
        return (unsigned char)(sign | code);
    };
    return (unsigned short)enc(a) | ((unsigned short)enc(b) << 8);
}

__device__ __forceinline__ void synop_unpack_fp8x8_to_smem_bf16(uint4* smem_dst, const uint2* gmem_src, bool ok) {
    if (!ok) {
        *smem_dst = make_uint4(0U, 0U, 0U, 0U);
        return;
    }
    uint2 raw = *gmem_src;
    uint4 out;
    out.x = synop_fp8x2_to_bf16x2((unsigned short)(raw.x & 0xFFFFU));
    out.y = synop_fp8x2_to_bf16x2((unsigned short)(raw.x >> 16));
    out.z = synop_fp8x2_to_bf16x2((unsigned short)(raw.y & 0xFFFFU));
    out.w = synop_fp8x2_to_bf16x2((unsigned short)(raw.y >> 16));
    *smem_dst = out;
}

template <int HEAD_DIM, bool EXACT_D, bool IS_F16 = false, bool IS_FP8 = false, bool HAS_FLEX = false, bool SPLIT_KV = false>
__device__ void synop_fa2_mma_bf16_impl(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long kv_stride,
    unsigned long long valid_kv_len,
    unsigned long long is_causal,
    unsigned long long has_lse,
    unsigned long long scale_bits,
    unsigned long long actual_d,
    unsigned long long flex_mode = 0ULL,
    unsigned long long window_size = 0ULL,
    unsigned long long softcap_bits = 0ULL,
    const float* __restrict__ alibi_slopes = nullptr,
    const int* __restrict__ doc_ids = nullptr,
    unsigned long long num_splits = 1ULL,
    float* __restrict__ O_part = nullptr
) {
    constexpr int D_PAD = HEAD_DIM + 8;
    constexpr int K_STEPS = HEAD_DIM / 16;
    constexpr int D_TILES = HEAD_DIM / 8;
    unsigned long long d_stride = EXACT_D ? (unsigned long long)HEAD_DIM : actual_d;
    int actual_d_i = EXACT_D ? HEAD_DIM : (int)actual_d;
    int actual_vecs = EXACT_D ? (HEAD_DIM / 8) : (int)(actual_d >> 3);

    extern __shared__ unsigned short smem[];
    // For HEAD_DIM <= 128: 2-stage K/V double buffering (<= 34.8 KiB -> >= 2 blocks/SM).
    // For HEAD_DIM == 256: 1-stage K/V overlapped pipelining (33.8 KiB instead of 67.6 KiB -> 2 blocks/SM = 8 warps/SM!).
    constexpr bool TWO_STAGE_KV = (HEAD_DIM <= 128);
    unsigned short* sm_k0 = smem;
    unsigned short* sm_k1 = TWO_STAGE_KV ? (sm_k0 + 32 * D_PAD) : sm_k0;
    unsigned short* sm_v0 = TWO_STAGE_KV ? (sm_k1 + 32 * D_PAD) : (sm_k0 + 32 * D_PAD);
    unsigned short* sm_v1 = TWO_STAGE_KV ? (sm_v0 + 32 * D_PAD) : sm_v0;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_g = lane & 3;
    int ld_row = lane & 15;
    int ld_col = (lane >> 4) * 8;

    unsigned long long q_block_idx = is_causal
        ? ((unsigned long long)(gridDim.x - 1U) - (unsigned long long)blockIdx.x)
        : (unsigned long long)blockIdx.x;
    unsigned long long q_block_start = q_block_idx * 64ULL;
    unsigned long long bh = (unsigned long long)blockIdx.y;
    if (bh >= b * h_q || q_block_start >= s_q) return;

    unsigned long long bi = bh / h_q;
    unsigned long long hq = bh % h_q;
    unsigned long long gqa = h_q / h_kv;
    unsigned long long bh_kv = bi * h_kv + (hq / gqa);

    const unsigned short* q_head = Q + bh * s_q * d_stride;
    const unsigned short* k_head = K + bh_kv * kv_stride * d_stride;
    const unsigned short* v_head = V + bh_kv * kv_stride * d_stride;
    unsigned short* o_head = O + bh * s_q * d_stride;
    const unsigned char* q_head_fp8 = ((const unsigned char*)Q) + bh * s_q * d_stride;
    const unsigned char* k_head_fp8 = ((const unsigned char*)K) + bh_kv * kv_stride * d_stride;
    const unsigned char* v_head_fp8 = ((const unsigned char*)V) + bh_kv * kv_stride * d_stride;
    unsigned char* o_head_fp8 = ((unsigned char*)O) + bh * s_q * d_stride;
    float* lse_head = LSE + bh * s_q;

    float scale = __uint_as_float((unsigned int)scale_bits);
    float scale_log2 = scale * 1.4426950408889634f; // 1 / ln(2) for single-instruction exp2f!
    unsigned long long causal_offset = (valid_kv_len > s_q) ? (valid_kv_len - s_q) : 0ULL;

    unsigned long long q_warp_base = q_block_start + (unsigned long long)(warp_id * 16);
    unsigned long long row0 = q_warp_base + (unsigned long long)group_id;
    unsigned long long row1 = row0 + 8ULL;

    // 1. Load Q[16, HEAD_DIM] directly into registers once (never reloaded!)
    unsigned int q_reg[K_STEPS][4];
    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        int c0 = ks * 16 + t_in_g * 2;
        int c8 = c0 + 8;
        bool ok_c0 = EXACT_D || (c0 < actual_d_i);
        bool ok_c8 = EXACT_D || (c8 < actual_d_i);
        if (row0 < s_q) {
            if (IS_FP8) {
                const unsigned char* qr0 = q_head_fp8 + row0 * d_stride;
                q_reg[ks][0] = ok_c0 ? synop_fp8x2_to_bf16x2(*(const unsigned short*)(qr0 + c0)) : 0U;
                q_reg[ks][2] = ok_c8 ? synop_fp8x2_to_bf16x2(*(const unsigned short*)(qr0 + c8)) : 0U;
            } else {
                const unsigned short* qr0 = q_head + row0 * d_stride;
                q_reg[ks][0] = ok_c0 ? *(const unsigned int*)(qr0 + c0) : 0U;
                q_reg[ks][2] = ok_c8 ? *(const unsigned int*)(qr0 + c8) : 0U;
            }
        } else {
            q_reg[ks][0] = 0U;
            q_reg[ks][2] = 0U;
        }
        if (row1 < s_q) {
            if (IS_FP8) {
                const unsigned char* qr1 = q_head_fp8 + row1 * d_stride;
                q_reg[ks][1] = ok_c0 ? synop_fp8x2_to_bf16x2(*(const unsigned short*)(qr1 + c0)) : 0U;
                q_reg[ks][3] = ok_c8 ? synop_fp8x2_to_bf16x2(*(const unsigned short*)(qr1 + c8)) : 0U;
            } else {
                const unsigned short* qr1 = q_head + row1 * d_stride;
                q_reg[ks][1] = ok_c0 ? *(const unsigned int*)(qr1 + c0) : 0U;
                q_reg[ks][3] = ok_c8 ? *(const unsigned int*)(qr1 + c8) : 0U;
            }
        } else {
            q_reg[ks][1] = 0U;
            q_reg[ks][3] = 0U;
        }
    }

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    // Track running max in log2 domain (scaled by scale_log2) for single-instruction exp2f!
    float m0 = -3.402823466e+38f;
    float l0 = 0.0f;
    float m1 = -3.402823466e+38f;
    float l1 = 0.0f;

    unsigned long long max_kv = valid_kv_len;
    if (is_causal) {
        unsigned long long causal_lim = causal_offset + q_block_start + 64ULL;
        if (causal_lim < max_kv) max_kv = causal_lim;
    }

    constexpr int VEC_PER_ROW = HEAD_DIM / 8; // 8 shorts = 16 bytes = uint4
    constexpr int TOTAL_VECS = 32 * VEC_PER_ROW;

    auto issue_k_tile = [&](unsigned long long tile_kv_start, unsigned short* dst_k) {
        #pragma unroll
        for (int v = tid; v < TOTAL_VECS; v += 128) {
            int r = v / VEC_PER_ROW;
            int cv = v % VEC_PER_ROW;
            unsigned long long g_kv = tile_kv_start + (unsigned long long)r;
            bool ok = (g_kv < valid_kv_len) && (EXACT_D || cv < actual_vecs);
            if (IS_FP8) {
                const uint2* kp8 = (const uint2*)(k_head_fp8 + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
                synop_unpack_fp8x8_to_smem_bf16(((uint4*)(dst_k + r * D_PAD)) + cv, kp8, ok);
            } else {
                const uint4* kp = (const uint4*)(k_head + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
                synop_cp_async_cg_16(((uint4*)(dst_k + r * D_PAD)) + cv, kp, ok);
            }
        }
        if (!IS_FP8) synop_cp_async_commit();
    };
    auto issue_v_tile = [&](unsigned long long tile_kv_start, unsigned short* dst_v) {
        #pragma unroll
        for (int v = tid; v < TOTAL_VECS; v += 128) {
            int r = v / VEC_PER_ROW;
            int cv = v % VEC_PER_ROW;
            unsigned long long g_kv = tile_kv_start + (unsigned long long)r;
            bool ok = (g_kv < valid_kv_len) && (EXACT_D || cv < actual_vecs);
            if (IS_FP8) {
                const uint2* vp8 = (const uint2*)(v_head_fp8 + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
                synop_unpack_fp8x8_to_smem_bf16(((uint4*)(dst_v + r * D_PAD)) + cv, vp8, ok);
            } else {
                const uint4* vp = (const uint4*)(v_head + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
                synop_cp_async_cg_16(((uint4*)(dst_v + r * D_PAD)) + cv, vp, ok);
            }
        }
        if (!IS_FP8) synop_cp_async_commit();
    };
    auto issue_kv_tile = [&](unsigned long long tile_kv_start, int stg) {
        unsigned short* sm_k_stg = (stg == 0) ? sm_k0 : sm_k1;
        unsigned short* sm_v_stg = (stg == 0) ? sm_v0 : sm_v1;
        #pragma unroll
        for (int v = tid; v < TOTAL_VECS; v += 128) {
            int r = v / VEC_PER_ROW;
            int cv = v % VEC_PER_ROW;
            unsigned long long g_kv = tile_kv_start + (unsigned long long)r;
            bool ok = (g_kv < valid_kv_len) && (EXACT_D || cv < actual_vecs);
            if (IS_FP8) {
                const uint2* kp8 = (const uint2*)(k_head_fp8 + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
                const uint2* vp8 = (const uint2*)(v_head_fp8 + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
                synop_unpack_fp8x8_to_smem_bf16(((uint4*)(sm_k_stg + r * D_PAD)) + cv, kp8, ok);
                synop_unpack_fp8x8_to_smem_bf16(((uint4*)(sm_v_stg + r * D_PAD)) + cv, vp8, ok);
            } else {
                const uint4* kp = (const uint4*)(k_head + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
                const uint4* vp = (const uint4*)(v_head + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
                synop_cp_async_cg_16(((uint4*)(sm_k_stg + r * D_PAD)) + cv, kp, ok);
                synop_cp_async_cg_16(((uint4*)(sm_v_stg + r * D_PAD)) + cv, vp, ok);
            }
        }
        if (!IS_FP8) synop_cp_async_commit();
    };

    // 2. Main FlashAttention-2 KV Tile Loop (Bc = 32)
    // For FlexAttention SlidingWindow (flex_mode 2 or 6), skip all KV tiles strictly before the window!
    unsigned long long kv_begin = 0ULL;
    if (HAS_FLEX && (flex_mode == 2ULL || flex_mode == 6ULL) && window_size > 0ULL && q_block_start >= window_size) {
        kv_begin = ((q_block_start - window_size + 1ULL) >> 5) << 5;
    }
    if (SPLIT_KV) {
        unsigned long long sp = (unsigned long long)blockIdx.z;
        unsigned long long total_tiles = (max_kv + 31ULL) >> 5;
        unsigned long long tiles_per_sp = (total_tiles + num_splits - 1ULL) / num_splits;
        kv_begin = sp * tiles_per_sp * 32ULL;
        unsigned long long sp_end = (sp + 1ULL) * tiles_per_sp * 32ULL;
        if (sp_end < max_kv) max_kv = sp_end;
    }
    int stage = 0;
    if (kv_begin < max_kv) {
        if (TWO_STAGE_KV) {
            issue_kv_tile(kv_begin, 0);
        } else {
            issue_k_tile(kv_begin, sm_k0);
        }
        synop_cp_async_wait0();
        __syncthreads();
    }
    for (unsigned long long kv_start = kv_begin; kv_start < max_kv; kv_start += 32ULL) {
        unsigned long long next_kv = kv_start + 32ULL;
        int next_stage = stage ^ 1;
        if (TWO_STAGE_KV) {
            if (next_kv < max_kv) {
                issue_kv_tile(next_kv, next_stage);
            }
        } else {
            // 1-stage overlap: prefetch V_cur while Score GEMM (Q @ K^T) + Softmax runs!
            issue_v_tile(kv_start, sm_v0);
        }

        // 2b. Score GEMM: S[16, 32] = Q_reg[16, HEAD_DIM] @ sm_k[stage]^T via vectorized ldmatrix.x4!
        unsigned short* sm_k_cur = (stage == 0) ? sm_k0 : sm_k1;
        unsigned short* sm_v_cur = (stage == 0) ? sm_v0 : sm_v1;
        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int col_off = ks * 16 + ld_col;
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                int kr = pair * 16 + ld_row;
                int nt0 = pair * 2;
                int nt1 = nt0 + 1;
                unsigned int kb0, kb1, kb2, kb3;
                synop_ldmatrix_x4(kb0, kb1, kb2, kb3, &sm_k_cur[kr * D_PAD + col_off]);
                synop_mma_m16n8k16_t<IS_F16>(
                    s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    kb0, kb2,
                    s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3]
                );
                synop_mma_m16n8k16_t<IS_F16>(
                    s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    kb1, kb3,
                    s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3]
                );
            }
        }

        // 2c. Online Softmax in log2 domain: branchless fast path for ~95% interior unmasked tiles!
        bool need_mask = HAS_FLEX ||
                         (kv_start + 32ULL > valid_kv_len) ||
                         (is_causal && (kv_start + 32ULL > q_warp_base + causal_offset));
        float tile_m0 = -3.402823466e+38f;
        float tile_m1 = -3.402823466e+38f;
        if (!need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 2));
            tile_m0 *= scale_log2;
            tile_m1 *= scale_log2;
        } else if (HAS_FLEX) {
            float flex_cap = __uint_as_float((unsigned int)softcap_bits);
            float inv_cap = (flex_cap > 0.0f) ? (1.0f / flex_cap) : 0.0f;
            float slope = (flex_mode == 3ULL) ? alibi_slopes[hq] : 0.0f;
            int doc_r0 = (flex_mode == 7ULL && row0 < s_q) ? doc_ids[bi * valid_kv_len + row0] : 0;
            int doc_r1 = (flex_mode == 7ULL && row1 < s_q) ? doc_ids[bi * valid_kv_len + row1] : 0;
            bool is_win = (flex_mode == 2ULL || flex_mode == 6ULL);
            bool is_cap = (flex_mode == 4ULL || flex_mode == 5ULL || flex_mode == 6ULL);
            const float LOG2E = 1.4426950408889634f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                unsigned long long col0 = kv_start + (unsigned long long)(nt * 8 + t_in_g * 2);
                unsigned long long col1 = col0 + 1ULL;
                float v00 = s_acc[nt][0] * scale;
                float v01 = s_acc[nt][1] * scale;
                float v10 = s_acc[nt][2] * scale;
                float v11 = s_acc[nt][3] * scale;
                if (flex_mode == 3ULL) {
                    v00 += slope * (float)((long long)col0 - (long long)row0);
                    v01 += slope * (float)((long long)col1 - (long long)row0);
                    v10 += slope * (float)((long long)col0 - (long long)row1);
                    v11 += slope * (float)((long long)col1 - (long long)row1);
                }
                if (is_cap) {
                    v00 = flex_cap * tanhf(v00 * inv_cap);
                    v01 = flex_cap * tanhf(v01 * inv_cap);
                    v10 = flex_cap * tanhf(v10 * inv_cap);
                    v11 = flex_cap * tanhf(v11 * inv_cap);
                }
                v00 *= LOG2E; v01 *= LOG2E; v10 *= LOG2E; v11 *= LOG2E;
                bool m00 = (col0 >= valid_kv_len) || (is_causal && col0 > row0 + causal_offset) || (is_win && row0 >= window_size && col0 + window_size <= row0);
                bool m01 = (col1 >= valid_kv_len) || (is_causal && col1 > row0 + causal_offset) || (is_win && row0 >= window_size && col1 + window_size <= row0);
                bool m10 = (col0 >= valid_kv_len) || (is_causal && col0 > row1 + causal_offset) || (is_win && row1 >= window_size && col0 + window_size <= row1);
                bool m11 = (col1 >= valid_kv_len) || (is_causal && col1 > row1 + causal_offset) || (is_win && row1 >= window_size && col1 + window_size <= row1);
                if (flex_mode == 7ULL) {
                    if (!m00 && doc_ids[bi * valid_kv_len + col0] != doc_r0) m00 = true;
                    if (!m01 && doc_ids[bi * valid_kv_len + col1] != doc_r0) m01 = true;
                    if (!m10 && doc_ids[bi * valid_kv_len + col0] != doc_r1) m10 = true;
                    if (!m11 && doc_ids[bi * valid_kv_len + col1] != doc_r1) m11 = true;
                }
                if (m00) v00 = -3.402823466e+38f;
                if (m01) v01 = -3.402823466e+38f;
                if (m10) v10 = -3.402823466e+38f;
                if (m11) v11 = -3.402823466e+38f;
                s_acc[nt][0] = v00; s_acc[nt][1] = v01; s_acc[nt][2] = v10; s_acc[nt][3] = v11;
                tile_m0 = fmaxf(tile_m0, fmaxf(v00, v01));
                tile_m1 = fmaxf(tile_m1, fmaxf(v10, v11));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 2));
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                unsigned long long col0 = kv_start + (unsigned long long)(nt * 8 + t_in_g * 2);
                unsigned long long col1 = col0 + 1ULL;
                float v00 = s_acc[nt][0] * scale_log2;
                float v01 = s_acc[nt][1] * scale_log2;
                float v10 = s_acc[nt][2] * scale_log2;
                float v11 = s_acc[nt][3] * scale_log2;
                if (col0 >= valid_kv_len || (is_causal && col0 > row0 + causal_offset)) v00 = -3.402823466e+38f;
                if (col1 >= valid_kv_len || (is_causal && col1 > row0 + causal_offset)) v01 = -3.402823466e+38f;
                if (col0 >= valid_kv_len || (is_causal && col0 > row1 + causal_offset)) v10 = -3.402823466e+38f;
                if (col1 >= valid_kv_len || (is_causal && col1 > row1 + causal_offset)) v11 = -3.402823466e+38f;
                s_acc[nt][0] = v00;
                s_acc[nt][1] = v01;
                s_acc[nt][2] = v10;
                s_acc[nt][3] = v11;
                tile_m0 = fmaxf(tile_m0, fmaxf(v00, v01));
                tile_m1 = fmaxf(tile_m1, fmaxf(v10, v11));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 2));
        }

        float m0_new = fmaxf(m0, tile_m0);
        float m1_new = fmaxf(m1, tile_m1);
        float alpha0 = (m0_new > -3.0e+38f && m0 > -3.0e+38f) ? synop_ex2_approx(m0 - m0_new) : 0.0f;
        float alpha1 = (m1_new > -3.0e+38f && m1 > -3.0e+38f) ? synop_ex2_approx(m1 - m1_new) : 0.0f;

        if (alpha0 != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
            }
            l0 *= alpha0;
        }
        if (alpha1 != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }
            l1 *= alpha1;
        }
        m0 = m0_new;
        m1 = m1_new;

        // 2d. Single-cycle PTX ex2.approx.ftz.f32 + fused FFMA + cvt.rn.bf16x2 packing!
        float p_sum0 = 0.0f;
        float p_sum1 = 0.0f;
        unsigned int p_reg[2][4];
        if (!need_mask) {
            float neg_m0 = -m0;
            float neg_m1 = -m1;
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int n0 = step * 2;
                int n1 = n0 + 1;
                float e00 = synop_ex2_approx(fmaf(s_acc[n0][0], scale_log2, neg_m0));
                float e01 = synop_ex2_approx(fmaf(s_acc[n0][1], scale_log2, neg_m0));
                float e10 = synop_ex2_approx(fmaf(s_acc[n0][2], scale_log2, neg_m1));
                float e11 = synop_ex2_approx(fmaf(s_acc[n0][3], scale_log2, neg_m1));

                float f00 = synop_ex2_approx(fmaf(s_acc[n1][0], scale_log2, neg_m0));
                float f01 = synop_ex2_approx(fmaf(s_acc[n1][1], scale_log2, neg_m0));
                float f10 = synop_ex2_approx(fmaf(s_acc[n1][2], scale_log2, neg_m1));
                float f11 = synop_ex2_approx(fmaf(s_acc[n1][3], scale_log2, neg_m1));

                p_sum0 += (e00 + e01 + f00 + f01);
                p_sum1 += (e10 + e11 + f10 + f11);

                p_reg[step][0] = synop_pack_half2_t<IS_F16>(e00, e01);
                p_reg[step][1] = synop_pack_half2_t<IS_F16>(e10, e11);
                p_reg[step][2] = synop_pack_half2_t<IS_F16>(f00, f01);
                p_reg[step][3] = synop_pack_half2_t<IS_F16>(f10, f11);
            }
        } else {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int n0 = step * 2;
                int n1 = n0 + 1;
                float e00 = (s_acc[n0][0] > -3.0e+38f) ? synop_ex2_approx(s_acc[n0][0] - m0) : 0.0f;
                float e01 = (s_acc[n0][1] > -3.0e+38f) ? synop_ex2_approx(s_acc[n0][1] - m0) : 0.0f;
                float e10 = (s_acc[n0][2] > -3.0e+38f) ? synop_ex2_approx(s_acc[n0][2] - m1) : 0.0f;
                float e11 = (s_acc[n0][3] > -3.0e+38f) ? synop_ex2_approx(s_acc[n0][3] - m1) : 0.0f;

                float f00 = (s_acc[n1][0] > -3.0e+38f) ? synop_ex2_approx(s_acc[n1][0] - m0) : 0.0f;
                float f01 = (s_acc[n1][1] > -3.0e+38f) ? synop_ex2_approx(s_acc[n1][1] - m0) : 0.0f;
                float f10 = (s_acc[n1][2] > -3.0e+38f) ? synop_ex2_approx(s_acc[n1][2] - m1) : 0.0f;
                float f11 = (s_acc[n1][3] > -3.0e+38f) ? synop_ex2_approx(s_acc[n1][3] - m1) : 0.0f;

                p_sum0 += (e00 + e01 + f00 + f01);
                p_sum1 += (e10 + e11 + f10 + f11);

                p_reg[step][0] = synop_pack_half2_t<IS_F16>(e00, e01);
                p_reg[step][1] = synop_pack_half2_t<IS_F16>(e10, e11);
                p_reg[step][2] = synop_pack_half2_t<IS_F16>(f00, f01);
                p_reg[step][3] = synop_pack_half2_t<IS_F16>(f10, f11);
            }
        }
        p_sum0 += __shfl_xor_sync(0xffffffffU, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffffU, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffffU, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffffU, p_sum1, 2);
        l0 += p_sum0;
        l1 += p_sum1;

        if (!TWO_STAGE_KV) {
            // Wait for V_cur (already arrived during Score GEMM + Softmax), then prefetch K_next during Output GEMM!
            synop_cp_async_wait0();
            __syncthreads();
            if (next_kv < max_kv) {
                issue_k_tile(next_kv, sm_k0);
            }
        }

        // 2e. Output GEMM: O_acc[16, HEAD_DIM] += P_reg[16, 32] @ sm_v[stage] via ldmatrix.x4.trans + mma.sync!
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int sm_v_row = step * 16 + ld_row;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; dt += 2) {
                unsigned int b0, b1, b2, b3;
                synop_ldmatrix_x4_trans(b0, b1, b2, b3, &sm_v_cur[sm_v_row * D_PAD + dt * 8 + ld_col]);
                synop_mma_m16n8k16_t<IS_F16>(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    p_reg[step][0], p_reg[step][1], p_reg[step][2], p_reg[step][3],
                    b0, b1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]
                );
                synop_mma_m16n8k16_t<IS_F16>(
                    o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3],
                    p_reg[step][0], p_reg[step][1], p_reg[step][2], p_reg[step][3],
                    b2, b3,
                    o_acc[dt + 1][0], o_acc[dt + 1][1], o_acc[dt + 1][2], o_acc[dt + 1][3]
                );
            }
        }
        if (next_kv < max_kv) {
            synop_cp_async_wait0();
            __syncthreads();
            if (TWO_STAGE_KV) {
                stage = next_stage;
            }
        }
    }

    // 3. Normalize O and store output + F32 ln-LSE (convert m from log2 back to ln!)
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const float LN2 = 0.6931471805599453f;
    if (SPLIT_KV) {
        unsigned long long sp = (unsigned long long)blockIdx.z;
        unsigned short* op_head = ((unsigned short*)O_part) + (bh * num_splits + sp) * s_q * d_stride;
        float* lp_head = LSE + (bh * num_splits + sp) * s_q;
        if (row0 < s_q) {
            unsigned short* out0 = op_head + row0 * d_stride;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c = dt * 8 + t_in_g * 2;
                if (EXACT_D || c < actual_d_i) {
                    *(unsigned int*)(out0 + c) = synop_pack_half2_t<IS_F16>(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
                }
            }
            if (t_in_g == 0) {
                lp_head[row0] = (l0 > 0.0f) ? (m0 * LN2 + logf(l0)) : -3.402823466e+38f;
            }
        }
        if (row1 < s_q) {
            unsigned short* out1 = op_head + row1 * d_stride;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c = dt * 8 + t_in_g * 2;
                if (EXACT_D || c < actual_d_i) {
                    *(unsigned int*)(out1 + c) = synop_pack_half2_t<IS_F16>(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
                }
            }
            if (t_in_g == 0) {
                lp_head[row1] = (l1 > 0.0f) ? (m1 * LN2 + logf(l1)) : -3.402823466e+38f;
            }
        }
        return;
    }
    if (row0 < s_q) {
        unsigned short* out0 = o_head + row0 * d_stride;
        unsigned char* out0_fp8 = o_head_fp8 + row0 * d_stride;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c = dt * 8 + t_in_g * 2;
            if (EXACT_D || c < actual_d_i) {
                if (IS_FP8) {
                    *(unsigned short*)(out0_fp8 + c) = synop_pack_fp8x2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
                } else {
                    unsigned int packed = synop_pack_half2_t<IS_F16>(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
                    *(unsigned int*)(out0 + c) = packed;
                }
            }
        }
        if (has_lse && t_in_g == 0) {
            lse_head[row0] = (l0 > 0.0f) ? (m0 * LN2 + logf(l0)) : -3.402823466e+38f;
        }
    }
    if (row1 < s_q) {
        unsigned short* out1 = o_head + row1 * d_stride;
        unsigned char* out1_fp8 = o_head_fp8 + row1 * d_stride;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c = dt * 8 + t_in_g * 2;
            if (EXACT_D || c < actual_d_i) {
                if (IS_FP8) {
                    *(unsigned short*)(out1_fp8 + c) = synop_pack_fp8x2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
                } else {
                    unsigned int packed = synop_pack_half2_t<IS_F16>(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
                    *(unsigned int*)(out1 + c) = packed;
                }
            }
        }
        if (has_lse && t_in_g == 0) {
            lse_head[row1] = (l1 > 0.0f) ? (m1 * LN2 + logf(l1)) : -3.402823466e+38f;
        }
    }
}

extern "C" {
__global__ void synop_fa2_mma_bf16_d32_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<32, true>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d32_pad_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<32, false>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d64_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<64, true>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d64_splitkv_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    float* __restrict__ O_part,
    float* __restrict__ LSE_part,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d, unsigned long long num_splits
) {
    synop_fa2_mma_bf16_impl<64, true, false, false, false, true>(
        Q, K, V, nullptr, LSE_part, b, h_q, h_kv, s_q, kv_stride, valid_kv_len,
        is_causal, has_lse, scale_bits, actual_d, 0ULL, 0ULL, 0ULL, nullptr, nullptr, num_splits, O_part
    );
}

__global__ void synop_fa2_mma_f16_d64_splitkv_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    float* __restrict__ O_part,
    float* __restrict__ LSE_part,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d, unsigned long long num_splits
) {
    synop_fa2_mma_bf16_impl<64, true, true, false, false, true>(
        Q, K, V, nullptr, LSE_part, b, h_q, h_kv, s_q, kv_stride, valid_kv_len,
        is_causal, has_lse, scale_bits, actual_d, 0ULL, 0ULL, 0ULL, nullptr, nullptr, num_splits, O_part
    );
}

// Fast FlashDecoding Split-KV combine kernel: Grid = (BH * s_q), Block = (D/2 = 32 threads for D=64)
__global__ void synop_fa2_splitkv_combine_fwd(
    const float* __restrict__ O_part,
    const float* __restrict__ LSE_part,
    unsigned short* __restrict__ O_out,
    float* __restrict__ LSE_out,
    unsigned long long bh_total,
    unsigned long long s_q,
    unsigned long long d,
    unsigned long long num_splits,
    unsigned long long has_lse,
    unsigned long long is_f16
) {
    unsigned long long row_global = (unsigned long long)blockIdx.x;
    unsigned long long total_rows = bh_total * s_q;
    if (row_global >= total_rows) return;
    unsigned long long bh = row_global / s_q;
    unsigned long long r = row_global - bh * s_q;
    unsigned int tid = threadIdx.x;
    unsigned long long c = (unsigned long long)(tid * 2U);
    if (c >= d) return;

    float max_lse = -3.402823466e+38f;
    for (unsigned long long sp = 0ULL; sp < num_splits; ++sp) {
        float lv = LSE_part[(bh * num_splits + sp) * s_q + r];
        if (lv > max_lse) max_lse = lv;
    }
    float sum_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (unsigned long long sp = 0ULL; sp < num_splits; ++sp) {
        float lv = LSE_part[(bh * num_splits + sp) * s_q + r];
        float w = (lv > -1.0e30f) ? __expf(lv - max_lse) : 0.0f;
        sum_w += w;
        unsigned int raw = *(const unsigned int*)(((const unsigned short*)O_part) + ((bh * num_splits + sp) * s_q + r) * d + c);
        unsigned short h0 = (unsigned short)(raw & 0xFFFFu);
        unsigned short h1 = (unsigned short)(raw >> 16);
        float ox = is_f16 ? synop_f16_to_f32(h0) : synop_bf16_to_f32(h0);
        float oy = is_f16 ? synop_f16_to_f32(h1) : synop_bf16_to_f32(h1);
        acc0 = fmaf(w, ox, acc0);
        acc1 = fmaf(w, oy, acc1);
    }
    float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
    unsigned int packed = is_f16
        ? synop_pack_half2_t<true>(acc0 * inv_w, acc1 * inv_w)
        : synop_pack_half2_t<false>(acc0 * inv_w, acc1 * inv_w);
    *(unsigned int*)(O_out + row_global * d + c) = packed;
    if (has_lse && tid == 0U) {
        LSE_out[row_global] = (sum_w > 0.0f) ? (max_lse + logf(sum_w)) : -3.402823466e+38f;
    }
}

__global__ void synop_fa2_mma_bf16_d96_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<96, true>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d96_pad_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<96, false>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d128_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<128, true>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d64_pad_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<64, false>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d128_pad_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<128, false>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d256_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<256, true>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d256_pad_fwd(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits,
    unsigned long long actual_d
) {
    synop_fa2_mma_bf16_impl<256, false, false>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d);
}

// Native F16 Tensor Core FlashAttention instantiations (`mma.sync.m16n8k16.f32.f16.f16.f32`)
#define SYNOP_FA2_F16_KERNEL(NAME, HD, EXACT) \
__global__ void NAME( \
    const unsigned short* __restrict__ Q, \
    const unsigned short* __restrict__ K, \
    const unsigned short* __restrict__ V, \
    unsigned short* __restrict__ O, \
    float* __restrict__ LSE, \
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv, \
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len, \
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits, \
    unsigned long long actual_d \
) { \
    synop_fa2_mma_bf16_impl<HD, EXACT, true>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d); \
}

SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d32_fwd, 32, true)
SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d32_pad_fwd, 32, false)
SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d64_fwd, 64, true)
SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d64_pad_fwd, 64, false)
SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d96_fwd, 96, true)
SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d96_pad_fwd, 96, false)
SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d128_fwd, 128, true)
SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d128_pad_fwd, 128, false)
SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d256_fwd, 256, true)
SYNOP_FA2_F16_KERNEL(synop_fa2_mma_f16_d256_pad_fwd, 256, false)
#undef SYNOP_FA2_F16_KERNEL

} // extern "C"

// True FA3/FA4 8-bit FP8 E4M3FN Tensor Core FlashAttention (`mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32`)
// with 2-stage `cp.async.cg` double buffering directly on 1-byte FP8 tiles (1/2 HBM, 1/2 SMEM, 2x TFLOPS!).
__device__ __forceinline__ unsigned short synop_cvt_f32x2_to_e4m3x2(float a, float b) {
#if __CUDA_ARCH__ >= 890
    unsigned short out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    return synop_pack_fp8x2(a, b);
#endif
}

__device__ __forceinline__ void synop_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
#if __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

template <int HEAD_DIM>
__device__ void synop_fa3_e4m3_tensorcore_impl(
    const unsigned char* __restrict__ Q,
    const unsigned char* __restrict__ K,
    const unsigned char* __restrict__ V,
    unsigned char* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long kv_stride,
    unsigned long long valid_kv_len,
    unsigned long long is_causal,
    unsigned long long has_lse,
    unsigned long long scale_bits
) {
    constexpr int D_PAD = HEAD_DIM + 16; // 16-byte aligned + bank-conflict free
    constexpr int K_STEPS = HEAD_DIM / 32;
    constexpr int D_TILES = HEAD_DIM / 8;

    extern __shared__ unsigned char smem_fp8[];
    unsigned char* sm_k0 = smem_fp8;
    unsigned char* sm_k1 = sm_k0 + 32 * D_PAD;
    unsigned char* sm_v0 = sm_k1 + 32 * D_PAD;
    unsigned char* sm_v1 = sm_v0 + 32 * D_PAD;
    unsigned char* sm_p_all = sm_v1 + 32 * D_PAD; // 4 warps * 16 * 32 = 2048 bytes

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_g = lane & 3;
    unsigned char* sm_p = sm_p_all + warp_id * 512;

    unsigned long long q_block_idx = is_causal
        ? ((unsigned long long)(gridDim.x - 1U) - (unsigned long long)blockIdx.x)
        : (unsigned long long)blockIdx.x;
    unsigned long long q_block_start = q_block_idx * 64ULL;
    unsigned long long bh = (unsigned long long)blockIdx.y;
    if (bh >= b * h_q || q_block_start >= s_q) return;

    unsigned long long bi = bh / h_q;
    unsigned long long hq = bh % h_q;
    unsigned long long gqa = h_q / h_kv;
    unsigned long long bh_kv = bi * h_kv + (hq / gqa);

    const unsigned char* q_head = Q + bh * s_q * (unsigned long long)HEAD_DIM;
    const unsigned char* k_head = K + bh_kv * kv_stride * (unsigned long long)HEAD_DIM;
    const unsigned char* v_head = V + bh_kv * kv_stride * (unsigned long long)HEAD_DIM;
    unsigned char* o_head = O + bh * s_q * (unsigned long long)HEAD_DIM;
    float* lse_head = LSE + bh * s_q;

    float scale = __uint_as_float((unsigned int)scale_bits);
    float scale_log2 = scale * 1.4426950408889634f;
    unsigned long long causal_offset = (valid_kv_len > s_q) ? (valid_kv_len - s_q) : 0ULL;
    unsigned long long q_warp_base = q_block_start + (unsigned long long)(warp_id * 16);
    unsigned long long row0 = q_warp_base + (unsigned long long)group_id;
    unsigned long long row1 = row0 + 8ULL;

    // 1. Load Q[16, HEAD_DIM] (1-byte FP8) directly into registers (a0,a1,a2,a3 per k=32 step)
    unsigned int q_reg[K_STEPS][4];
    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        int c0 = ks * 32 + t_in_g * 4;
        int c16 = c0 + 16;
        if (row0 < s_q) {
            const unsigned char* qr0 = q_head + row0 * (unsigned long long)HEAD_DIM;
            q_reg[ks][0] = *(const unsigned int*)(qr0 + c0);
            q_reg[ks][2] = *(const unsigned int*)(qr0 + c16);
        } else {
            q_reg[ks][0] = 0U; q_reg[ks][2] = 0U;
        }
        if (row1 < s_q) {
            const unsigned char* qr1 = q_head + row1 * (unsigned long long)HEAD_DIM;
            q_reg[ks][1] = *(const unsigned int*)(qr1 + c0);
            q_reg[ks][3] = *(const unsigned int*)(qr1 + c16);
        } else {
            q_reg[ks][1] = 0U; q_reg[ks][3] = 0U;
        }
    }

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;

    unsigned long long max_kv = valid_kv_len;
    if (is_causal) {
        unsigned long long causal_lim = causal_offset + q_block_start + 64ULL;
        if (causal_lim < max_kv) max_kv = causal_lim;
    }

    constexpr int VEC_PER_ROW = HEAD_DIM / 16; // 16 bytes = 16 FP8 elems = uint4
    constexpr int TOTAL_VECS = 32 * VEC_PER_ROW;
    auto issue_kv_tile = [&](unsigned long long tile_kv_start, int stg) {
        unsigned char* sm_k_stg = (stg == 0) ? sm_k0 : sm_k1;
        unsigned char* sm_v_stg = (stg == 0) ? sm_v0 : sm_v1;
        #pragma unroll
        for (int v = tid; v < TOTAL_VECS; v += 128) {
            int r = v / VEC_PER_ROW;
            int cv = v % VEC_PER_ROW;
            unsigned long long g_kv = tile_kv_start + (unsigned long long)r;
            bool ok = (g_kv < valid_kv_len);
            const uint4* kp = (const uint4*)(k_head + (ok ? g_kv : 0ULL) * (unsigned long long)HEAD_DIM) + cv;
            const uint4* vp = (const uint4*)(v_head + (ok ? g_kv : 0ULL) * (unsigned long long)HEAD_DIM) + cv;
            synop_cp_async_cg_16(((uint4*)(sm_k_stg + r * D_PAD)) + cv, kp, ok);
            synop_cp_async_cg_16(((uint4*)(sm_v_stg + r * D_PAD)) + cv, vp, ok);
        }
        synop_cp_async_commit();
    };

    int stage = 0;
    if (max_kv > 0ULL) {
        issue_kv_tile(0ULL, 0);
        synop_cp_async_wait0();
        __syncthreads();
    }

    for (unsigned long long kv_start = 0ULL; kv_start < max_kv; kv_start += 32ULL) {
        unsigned long long next_kv = kv_start + 32ULL;
        int next_stage = stage ^ 1;
        if (next_kv < max_kv) {
            issue_kv_tile(next_kv, next_stage);
        }
        const unsigned char* sm_k_cur = (stage == 0) ? sm_k0 : sm_k1;
        const unsigned char* sm_v_cur = (stage == 0) ? sm_v0 : sm_v1;

        // 2a. Score GEMM: S[16, 32] = Q[16, D] @ K[32, D]^T via mma.sync.m16n8k32.e4m3!
        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int k_off = ks * 32 + t_in_g * 4;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kr = nt * 8 + group_id;
                unsigned int kb0 = *(const unsigned int*)(sm_k_cur + kr * D_PAD + k_off);
                unsigned int kb1 = *(const unsigned int*)(sm_k_cur + kr * D_PAD + k_off + 16);
                synop_mma_m16n8k32_e4m3(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    kb0, kb1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]
                );
            }
        }

        // 2b. Online Softmax in log2 domain
        bool need_mask = (kv_start + 32ULL > valid_kv_len) ||
                         (is_causal && (kv_start + 32ULL > q_warp_base + causal_offset));
        float tile_m0 = -3.402823466e+38f;
        float tile_m1 = -3.402823466e+38f;
        if (!need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
            tile_m0 *= scale_log2;
            tile_m1 *= scale_log2;
        } else {
            unsigned long long c_lim0 = causal_offset + row0;
            unsigned long long c_lim1 = causal_offset + row1;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                unsigned long long c0 = kv_start + (unsigned long long)(nt * 8 + t_in_g * 2);
                unsigned long long c1 = c0 + 1ULL;
                bool ok00 = (c0 < valid_kv_len) && (!is_causal || c0 <= c_lim0);
                bool ok01 = (c1 < valid_kv_len) && (!is_causal || c1 <= c_lim0);
                bool ok10 = (c0 < valid_kv_len) && (!is_causal || c0 <= c_lim1);
                bool ok11 = (c1 < valid_kv_len) && (!is_causal || c1 <= c_lim1);
                s_acc[nt][0] = ok00 ? (s_acc[nt][0] * scale_log2) : -3.402823466e+38f;
                s_acc[nt][1] = ok01 ? (s_acc[nt][1] * scale_log2) : -3.402823466e+38f;
                s_acc[nt][2] = ok10 ? (s_acc[nt][2] * scale_log2) : -3.402823466e+38f;
                s_acc[nt][3] = ok11 ? (s_acc[nt][3] * scale_log2) : -3.402823466e+38f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
        }
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 1));
        tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 2));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 1));
        tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 2));

        float new_m0 = fmaxf(m0, tile_m0);
        float new_m1 = fmaxf(m1, tile_m1);
        float alpha0 = (m0 > -3.0e+38f) ? synop_ex2_approx(m0 - new_m0) : 0.0f;
        float alpha1 = (m1 > -3.0e+38f) ? synop_ex2_approx(m1 - new_m1) : 0.0f;
        l0 *= alpha0; l1 *= alpha1;
        m0 = new_m0;  m1 = new_m1;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }

        // Pack P[16, 32] into 512B/warp SMEM as FP8 E4M3 via hardware cvt.rn.satfinite.e4m3x2.f32
        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        float neg_m0 = -m0, neg_m1 = -m1;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float e00, e01, e10, e11;
            if (!need_mask) {
                e00 = synop_ex2_approx(fmaf(s_acc[nt][0], scale_log2, neg_m0));
                e01 = synop_ex2_approx(fmaf(s_acc[nt][1], scale_log2, neg_m0));
                e10 = synop_ex2_approx(fmaf(s_acc[nt][2], scale_log2, neg_m1));
                e11 = synop_ex2_approx(fmaf(s_acc[nt][3], scale_log2, neg_m1));
            } else {
                e00 = (s_acc[nt][0] > -3.0e+38f) ? synop_ex2_approx(s_acc[nt][0] - m0) : 0.0f;
                e01 = (s_acc[nt][1] > -3.0e+38f) ? synop_ex2_approx(s_acc[nt][1] - m0) : 0.0f;
                e10 = (s_acc[nt][2] > -3.0e+38f) ? synop_ex2_approx(s_acc[nt][2] - m1) : 0.0f;
                e11 = (s_acc[nt][3] > -3.0e+38f) ? synop_ex2_approx(s_acc[nt][3] - m1) : 0.0f;
            }
            p_sum0 += (e00 + e01);
            p_sum1 += (e10 + e11);
            int p_col = nt * 8 + t_in_g * 2;
            *(unsigned short*)(sm_p + group_id * 32 + p_col) = synop_cvt_f32x2_to_e4m3x2(e00, e01);
            *(unsigned short*)(sm_p + (group_id + 8) * 32 + p_col) = synop_cvt_f32x2_to_e4m3x2(e10, e11);
        }
        p_sum0 += __shfl_xor_sync(0xffffffffU, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffffU, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffffU, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffffU, p_sum1, 2);
        l0 += p_sum0; l1 += p_sum1;
        __syncwarp();

        // Load P_reg (m=16, k=32) for mma.sync.m16n8k32.e4m3
        unsigned int pa0 = *(const unsigned int*)(sm_p + group_id * 32 + t_in_g * 4);
        unsigned int pa1 = *(const unsigned int*)(sm_p + (group_id + 8) * 32 + t_in_g * 4);
        unsigned int pa2 = *(const unsigned int*)(sm_p + group_id * 32 + 16 + t_in_g * 4);
        unsigned int pa3 = *(const unsigned int*)(sm_p + (group_id + 8) * 32 + 16 + t_in_g * 4);

        // 2c. Output GEMM: O_acc[16, HEAD_DIM] += P[16, 32] @ V[32, HEAD_DIM] via mma.sync.m16n8k32.e4m3!
        int vr0 = t_in_g * 4;
        int vr1 = vr0 + 16;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int vc = dt * 8 + group_id;
            unsigned int vb0 = ((unsigned int)sm_v_cur[(vr0 + 0) * D_PAD + vc])
                             | (((unsigned int)sm_v_cur[(vr0 + 1) * D_PAD + vc]) << 8)
                             | (((unsigned int)sm_v_cur[(vr0 + 2) * D_PAD + vc]) << 16)
                             | (((unsigned int)sm_v_cur[(vr0 + 3) * D_PAD + vc]) << 24);
            unsigned int vb1 = ((unsigned int)sm_v_cur[(vr1 + 0) * D_PAD + vc])
                             | (((unsigned int)sm_v_cur[(vr1 + 1) * D_PAD + vc]) << 8)
                             | (((unsigned int)sm_v_cur[(vr1 + 2) * D_PAD + vc]) << 16)
                             | (((unsigned int)sm_v_cur[(vr1 + 3) * D_PAD + vc]) << 24);
            synop_mma_m16n8k32_e4m3(
                o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                pa0, pa1, pa2, pa3,
                vb0, vb1,
                o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]
            );
        }

        if (next_kv < max_kv) {
            synop_cp_async_wait0();
            __syncthreads();
            stage = next_stage;
        }
    }

    // 3. Normalize O and store FP8 E4M3FN output via hardware cvt.rn.satfinite.e4m3x2.f32
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const float LN2 = 0.6931471805599453f;
    if (row0 < s_q) {
        unsigned char* out0 = o_head + row0 * (unsigned long long)HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c = dt * 8 + t_in_g * 2;
            *(unsigned short*)(out0 + c) = synop_cvt_f32x2_to_e4m3x2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
        if (has_lse && t_in_g == 0) {
            lse_head[row0] = (l0 > 0.0f) ? (m0 * LN2 + logf(l0)) : -3.402823466e+38f;
        }
    }
    if (row1 < s_q) {
        unsigned char* out1 = o_head + row1 * (unsigned long long)HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            int c = dt * 8 + t_in_g * 2;
            *(unsigned short*)(out1 + c) = synop_cvt_f32x2_to_e4m3x2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
        if (has_lse && t_in_g == 0) {
            lse_head[row1] = (l1 > 0.0f) ? (m1 * LN2 + logf(l1)) : -3.402823466e+38f;
        }
    }
}

extern "C" {

#define SYNOP_FA3_E4M3_TC_KERNEL(NAME, HD) \
__global__ void NAME( \
    const unsigned char* __restrict__ Q, \
    const unsigned char* __restrict__ K, \
    const unsigned char* __restrict__ V, \
    unsigned char* __restrict__ O, \
    float* __restrict__ LSE, \
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv, \
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len, \
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits, \
    unsigned long long actual_d \
) { \
    (void)actual_d; \
    synop_fa3_e4m3_tensorcore_impl<HD>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits); \
}

SYNOP_FA3_E4M3_TC_KERNEL(synop_fa3_e4m3_tc_d32_fwd, 32)
SYNOP_FA3_E4M3_TC_KERNEL(synop_fa3_e4m3_tc_d64_fwd, 64)
SYNOP_FA3_E4M3_TC_KERNEL(synop_fa3_e4m3_tc_d96_fwd, 96)
SYNOP_FA3_E4M3_TC_KERNEL(synop_fa3_e4m3_tc_d128_fwd, 128)
SYNOP_FA3_E4M3_TC_KERNEL(synop_fa3_e4m3_tc_d256_fwd, 256)
#undef SYNOP_FA3_E4M3_TC_KERNEL

// Fused FP8 E4M3FN pad fallback for non-multiple-of-32 head dims
#define SYNOP_FA3_FP8_KERNEL(NAME, HD, EXACT) \
__global__ void NAME( \
    const unsigned short* __restrict__ Q, \
    const unsigned short* __restrict__ K, \
    const unsigned short* __restrict__ V, \
    unsigned short* __restrict__ O, \
    float* __restrict__ LSE, \
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv, \
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len, \
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits, \
    unsigned long long actual_d \
) { \
    synop_fa2_mma_bf16_impl<HD, EXACT, false, true>(Q, K, V, O, LSE, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, has_lse, scale_bits, actual_d); \
}

SYNOP_FA3_FP8_KERNEL(synop_fa3_mma_fp8_d32_pad_fwd, 32, false)
SYNOP_FA3_FP8_KERNEL(synop_fa3_mma_fp8_d64_pad_fwd, 64, false)
SYNOP_FA3_FP8_KERNEL(synop_fa3_mma_fp8_d96_pad_fwd, 96, false)
SYNOP_FA3_FP8_KERNEL(synop_fa3_mma_fp8_d128_pad_fwd, 128, false)
SYNOP_FA3_FP8_KERNEL(synop_fa3_mma_fp8_d256_pad_fwd, 256, false)
#undef SYNOP_FA3_FP8_KERNEL

// Fused FA2 Warp-MMA FlexAttention (0-byte HBM score scratch + SlidingWindow tile-skip + inline ALiBi/Softcap/DocMask!)
#define SYNOP_FA2_FLEX_KERNEL(NAME, HD, IS_F16_FLAG) \
__global__ void NAME( \
    const unsigned short* __restrict__ Q, \
    const unsigned short* __restrict__ K, \
    const unsigned short* __restrict__ V, \
    unsigned short* __restrict__ O, \
    const float* __restrict__ alibi_slopes, \
    const int* __restrict__ doc_ids, \
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv, \
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len, \
    unsigned long long is_causal, unsigned long long scale_bits, \
    unsigned long long flex_mode, unsigned long long window_size, unsigned long long softcap_bits \
) { \
    synop_fa2_mma_bf16_impl<HD, true, IS_F16_FLAG, false, true>( \
        Q, K, V, O, nullptr, b, h_q, h_kv, s_q, kv_stride, valid_kv_len, is_causal, 0ULL, scale_bits, (unsigned long long)HD, \
        flex_mode, window_size, softcap_bits, alibi_slopes, doc_ids); \
}

SYNOP_FA2_FLEX_KERNEL(synop_fa2_flex_bf16_d64_fwd, 64, false)
SYNOP_FA2_FLEX_KERNEL(synop_fa2_flex_bf16_d128_fwd, 128, false)
SYNOP_FA2_FLEX_KERNEL(synop_fa2_flex_f16_d64_fwd, 64, true)
SYNOP_FA2_FLEX_KERNEL(synop_fa2_flex_f16_d128_fwd, 128, true)
#undef SYNOP_FA2_FLEX_KERNEL

// Single-pass shared-memory tiled IEEE-754 F32 FlashAttention-2 (D=64, BR=32, BC=32, 128 threads).
// Zero global HBM score buffer; 4 threads per Q-row (16 floats/thread = 4x float4); online softmax
// rescaling once per BC=32 KV tile; causal upper-triangle tile skip.
__global__ void synop_fa2_f32_d64_fwd(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits
) {
    const int tid = (int)threadIdx.x;        // 0..127
    const int row_local = tid >> 2;          // 0..31 (32 Q rows per CTA)
    const int sub = tid & 3;                 // 0..3  (4 threads per Q row, 16 dims each)
    const int d_off = sub * 16;

    const unsigned long long bh = (unsigned long long)blockIdx.y;
    const unsigned long long bi = bh / h_q;
    const unsigned long long hq = bh % h_q;
    const unsigned long long gqa = h_q / h_kv;
    const unsigned long long bh_kv = bi * h_kv + (hq / gqa);

    const unsigned long long q_block_start = (unsigned long long)blockIdx.x * 32ULL;
    const unsigned long long q_idx = q_block_start + (unsigned long long)row_local;
    const bool q_valid = q_idx < s_q;

    const float scale = __uint_as_float((unsigned int)scale_bits);
    const unsigned long long causal_offset = (valid_kv_len >= s_q) ? (valid_kv_len - s_q) : 0ULL;
    const unsigned long long max_kv_for_block = is_causal
        ? ((q_block_start + 31ULL + causal_offset + 1ULL < valid_kv_len)
            ? (q_block_start + 31ULL + causal_offset + 1ULL)
            : valid_kv_len)
        : valid_kv_len;
    const unsigned long long max_kv_for_row = is_causal
        ? (q_idx + causal_offset + 1ULL)
        : valid_kv_len;

    const float* q_base = Q + (bh * s_q + q_idx) * 64ULL;
    const float* k_head = K + (bh_kv * kv_stride) * 64ULL;
    const float* v_head = V + (bh_kv * kv_stride) * 64ULL;

    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_reg[i] = 0.0f;

    if (q_valid) {
        const float4* q4 = reinterpret_cast<const float4*>(q_base + d_off);
        float4 a0 = q4[0], a1 = q4[1], a2 = q4[2], a3 = q4[3];
        q_reg[0]  = a0.x * scale; q_reg[1]  = a0.y * scale; q_reg[2]  = a0.z * scale; q_reg[3]  = a0.w * scale;
        q_reg[4]  = a1.x * scale; q_reg[5]  = a1.y * scale; q_reg[6]  = a1.z * scale; q_reg[7]  = a1.w * scale;
        q_reg[8]  = a2.x * scale; q_reg[9]  = a2.y * scale; q_reg[10] = a2.z * scale; q_reg[11] = a2.w * scale;
        q_reg[12] = a3.x * scale; q_reg[13] = a3.y * scale; q_reg[14] = a3.z * scale; q_reg[15] = a3.w * scale;
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) q_reg[i] = 0.0f;
    }

    // Shared memory: K_smem[32][68] + V_smem[32][68] + S_smem[32][33] (~21.6 KB, 0 local-mem spill)
    __shared__ float k_smem[32][68];
    __shared__ float v_smem[32][68];
    __shared__ float s_smem[32][33];

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (unsigned long long kv_start = 0ULL; kv_start < max_kv_for_block; kv_start += 32ULL) {
        // Coalesced float4 load of 32x64 K and V tiles (4 float4s per thread)
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int vec_idx = tid + iter * 128; // 0..511
            int r = vec_idx >> 4;           // 0..31
            int c4 = (vec_idx & 15) * 4;    // 0,4,..,60
            unsigned long long g_kv = kv_start + (unsigned long long)r;
            if (g_kv < valid_kv_len) {
                float4 kv = *reinterpret_cast<const float4*>(k_head + g_kv * 64ULL + c4);
                float4 vv = *reinterpret_cast<const float4*>(v_head + g_kv * 64ULL + c4);
                *reinterpret_cast<float4*>(&k_smem[r][c4]) = kv;
                *reinterpret_cast<float4*>(&v_smem[r][c4]) = vv;
            } else {
                float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&k_smem[r][c4]) = z;
                *reinterpret_cast<float4*>(&v_smem[r][c4]) = z;
            }
        }
        __syncthreads();

        const int tile_len = (kv_start + 32ULL <= valid_kv_len) ? 32 : (int)(valid_kv_len - kv_start);
        float tile_max = -1e30f;

        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const float* kp = &k_smem[j][d_off];
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                dot = fmaf(q_reg[k], kp[k], dot);
            }
            // Unconditional full-warp 4-lane reduction (zero warp divergence / zero deadlock)
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            bool active = (j < tile_len) && (!is_causal || (kv_start + (unsigned long long)j) < max_kv_for_row);
            float sv = active ? dot : -1e30f;
            if (sub == 0) s_smem[row_local][j] = sv;
            tile_max = fmaxf(tile_max, sv);
        }
        __syncwarp();

        if (tile_max > -1e29f) {
            float m_new = fmaxf(m_i, tile_max);
            float alpha = __expf(m_i - m_new);
            #pragma unroll
            for (int k = 0; k < 16; ++k) o_reg[k] *= alpha;
            float l_tile = 0.0f;

            #pragma unroll 4
            for (int j = 0; j < 32; ++j) {
                float sv = s_smem[row_local][j];
                if (sv > -1e29f) {
                    float p = __expf(sv - m_new);
                    l_tile += p;
                    const float* vp = &v_smem[j][d_off];
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        o_reg[k] = fmaf(p, vp[k], o_reg[k]);
                    }
                }
            }
            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float4* o4 = reinterpret_cast<float4*>(O + (bh * s_q + q_idx) * 64ULL + d_off);
        o4[0] = make_float4(o_reg[0] * inv_l, o_reg[1] * inv_l, o_reg[2] * inv_l, o_reg[3] * inv_l);
        o4[1] = make_float4(o_reg[4] * inv_l, o_reg[5] * inv_l, o_reg[6] * inv_l, o_reg[7] * inv_l);
        o4[2] = make_float4(o_reg[8] * inv_l, o_reg[9] * inv_l, o_reg[10] * inv_l, o_reg[11] * inv_l);
        o4[3] = make_float4(o_reg[12] * inv_l, o_reg[13] * inv_l, o_reg[14] * inv_l, o_reg[15] * inv_l);
        if (has_lse && sub == 0) {
            LSE[bh * s_q + q_idx] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -1e30f;
        }
    }
}

// TF32 Tensor-Core helper: round F32 -> TF32 bits (`cvt.rna.tf32.f32`, SM80+)
// Note: `synop_mma_m16n8k8_tf32` is already provided by `common_ptx.cuh`.
__device__ __forceinline__ unsigned int synop_f32_to_tf32(float v) {
    unsigned int out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(v));
    return out;
}

// Single-pass TF32 Tensor-Core FlashAttention-2 (D=64, BR=64, BC=32, 128 threads, 4 warps).
// Zero global HBM score scratch; 1 kernel launch; SM80..SM120 Ampere/Ada/Hopper/Blackwell.
__global__ void synop_fa2_tf32_d64_fwd(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long kv_stride, unsigned long long valid_kv_len,
    unsigned long long is_causal, unsigned long long has_lse, unsigned long long scale_bits
) {
    const int tid = (int)threadIdx.x;     // 0..127
    const int warp_id = tid >> 5;         // 0..3 (each warp owns 16 Q rows)
    const int lane = tid & 31;            // 0..31
    const int g_id = lane >> 2;           // 0..7
    const int t_in_g = lane & 3;          // 0..3

    const unsigned long long bh = (unsigned long long)blockIdx.y;
    const unsigned long long bi = bh / h_q;
    const unsigned long long hq = bh % h_q;
    const unsigned long long gqa = h_q / h_kv;
    const unsigned long long bh_kv = bi * h_kv + (hq / gqa);

    const unsigned long long q_block_start = (unsigned long long)blockIdx.x * 64ULL;
    const unsigned long long row0 = q_block_start + (unsigned long long)(warp_id * 16 + g_id);
    const unsigned long long row1 = row0 + 8ULL;

    const float scale = __uint_as_float((unsigned int)scale_bits);
    const float scale_log2 = scale * 1.4426950408889634f;
    const unsigned long long causal_offset = (valid_kv_len >= s_q) ? (valid_kv_len - s_q) : 0ULL;

    unsigned long long max_kv = valid_kv_len;
    if (is_causal) {
        unsigned long long lim = q_block_start + 64ULL + causal_offset;
        if (lim < max_kv) max_kv = lim;
    }

    const float* q_head = Q + (bh * s_q) * 64ULL;
    const float* k_head = K + (bh_kv * kv_stride) * 64ULL;
    const float* v_head = V + (bh_kv * kv_stride) * 64ULL;

    // Pre-load Q[16, 64] per warp into TF32 registers (8 k-steps of 8 dims each)
    unsigned int q_reg[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int c0 = ks * 8 + t_in_g;
        int c4 = c0 + 4;
        if (row0 < s_q) {
            const float* qr0 = q_head + row0 * 64ULL;
            q_reg[ks][0] = synop_f32_to_tf32(qr0[c0]);
            q_reg[ks][2] = synop_f32_to_tf32(qr0[c4]);
        } else {
            q_reg[ks][0] = 0U;
            q_reg[ks][2] = 0U;
        }
        if (row1 < s_q) {
            const float* qr1 = q_head + row1 * 64ULL;
            q_reg[ks][1] = synop_f32_to_tf32(qr1[c0]);
            q_reg[ks][3] = synop_f32_to_tf32(qr1[c4]);
        } else {
            q_reg[ks][1] = 0U;
            q_reg[ks][3] = 0U;
        }
    }

    float o_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    // Shared memory: K_smem[32][68] + V_smem[32][68] + P_smem[64][36] (~26.6 KB)
    __shared__ unsigned int k_smem[32][68];
    __shared__ unsigned int v_smem[32][68];
    __shared__ unsigned int p_smem[64][36];

    for (unsigned long long kv_start = 0ULL; kv_start < max_kv; kv_start += 32ULL) {
        // Coalesced float4 load + TF32 conversion into shared memory (4 float4s per thread)
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int vec_idx = tid + iter * 128; // 0..511
            int r = vec_idx >> 4;           // 0..31
            int c4 = (vec_idx & 15) * 4;    // 0,4,..,60
            unsigned long long g_kv = kv_start + (unsigned long long)r;
            if (g_kv < valid_kv_len) {
                float4 kv = *reinterpret_cast<const float4*>(k_head + g_kv * 64ULL + c4);
                float4 vv = *reinterpret_cast<const float4*>(v_head + g_kv * 64ULL + c4);
                k_smem[r][c4 + 0] = synop_f32_to_tf32(kv.x);
                k_smem[r][c4 + 1] = synop_f32_to_tf32(kv.y);
                k_smem[r][c4 + 2] = synop_f32_to_tf32(kv.z);
                k_smem[r][c4 + 3] = synop_f32_to_tf32(kv.w);
                v_smem[r][c4 + 0] = synop_f32_to_tf32(vv.x);
                v_smem[r][c4 + 1] = synop_f32_to_tf32(vv.y);
                v_smem[r][c4 + 2] = synop_f32_to_tf32(vv.z);
                v_smem[r][c4 + 3] = synop_f32_to_tf32(vv.w);
            } else {
                k_smem[r][c4 + 0] = 0U; k_smem[r][c4 + 1] = 0U; k_smem[r][c4 + 2] = 0U; k_smem[r][c4 + 3] = 0U;
                v_smem[r][c4 + 0] = 0U; v_smem[r][c4 + 1] = 0U; v_smem[r][c4 + 2] = 0U; v_smem[r][c4 + 3] = 0U;
            }
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 64] @ K[32, 64]^T via 4 n-tiles x 8 k-steps of TF32 MMA
        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            int kr = nt * 8 + g_id;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int kc = ks * 8 + t_in_g;
                unsigned int b0 = k_smem[kr][kc];
                unsigned int b1 = k_smem[kr][kc + 4];
                synop_mma_m16n8k8_tf32(
                    c0, c1, c2, c3,
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b0, b1,
                    c0, c1, c2, c3
                );
            }
            s_acc[nt][0] = c0 * scale_log2;
            s_acc[nt][1] = c1 * scale_log2;
            s_acc[nt][2] = c2 * scale_log2;
            s_acc[nt][3] = c3 * scale_log2;
        }

        // 2. Causal / valid_kv_len masking + online softmax in log2 domain
        float row0_max = -1e30f;
        float row1_max = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            unsigned long long col0 = kv_start + (unsigned long long)(nt * 8 + t_in_g * 2);
            unsigned long long col1 = col0 + 1ULL;
            bool ok00 = (col0 < valid_kv_len) && (!is_causal || col0 <= row0 + causal_offset);
            bool ok01 = (col1 < valid_kv_len) && (!is_causal || col1 <= row0 + causal_offset);
            bool ok10 = (col0 < valid_kv_len) && (!is_causal || col0 <= row1 + causal_offset);
            bool ok11 = (col1 < valid_kv_len) && (!is_causal || col1 <= row1 + causal_offset);
            if (!ok00) s_acc[nt][0] = -1e30f;
            if (!ok01) s_acc[nt][1] = -1e30f;
            if (!ok10) s_acc[nt][2] = -1e30f;
            if (!ok11) s_acc[nt][3] = -1e30f;
            row0_max = fmaxf(row0_max, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            row1_max = fmaxf(row1_max, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        row0_max = fmaxf(row0_max, __shfl_xor_sync(0xFFFFFFFFu, row0_max, 1));
        row0_max = fmaxf(row0_max, __shfl_xor_sync(0xFFFFFFFFu, row0_max, 2));
        row1_max = fmaxf(row1_max, __shfl_xor_sync(0xFFFFFFFFu, row1_max, 1));
        row1_max = fmaxf(row1_max, __shfl_xor_sync(0xFFFFFFFFu, row1_max, 2));

        float m0_new = fmaxf(m0, row0_max);
        float m1_new = fmaxf(m1, row1_max);
        float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
        float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        float l0_tile = 0.0f, l1_tile = 0.0f;
        int p_r0 = warp_id * 16 + g_id;
        int p_r1 = p_r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p00 = (s_acc[nt][0] > -1e29f) ? exp2f(s_acc[nt][0] - m0_new) : 0.0f;
            float p01 = (s_acc[nt][1] > -1e29f) ? exp2f(s_acc[nt][1] - m0_new) : 0.0f;
            float p10 = (s_acc[nt][2] > -1e29f) ? exp2f(s_acc[nt][2] - m1_new) : 0.0f;
            float p11 = (s_acc[nt][3] > -1e29f) ? exp2f(s_acc[nt][3] - m1_new) : 0.0f;
            l0_tile += p00 + p01;
            l1_tile += p10 + p11;
            int pc = nt * 8 + t_in_g * 2;
            p_smem[p_r0][pc + 0] = synop_f32_to_tf32(p00);
            p_smem[p_r0][pc + 1] = synop_f32_to_tf32(p01);
            p_smem[p_r1][pc + 0] = synop_f32_to_tf32(p10);
            p_smem[p_r1][pc + 1] = synop_f32_to_tf32(p11);
        }
        l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xFFFFFFFFu, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xFFFFFFFFu, l1_tile, 2);
        l0 = l0 * alpha0 + l0_tile;
        l1 = l1 * alpha1 + l1_tile;
        m0 = m0_new;
        m1 = m1_new;
        __syncwarp();

        // 3. O[16, 64] += P[16, 32] @ V[32, 64] via 4 k-steps x 8 d-tiles of TF32 MMA
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int pk = ks * 8 + t_in_g;
            unsigned int a0 = p_smem[p_r0][pk];
            unsigned int a1 = p_smem[p_r1][pk];
            unsigned int a2 = p_smem[p_r0][pk + 4];
            unsigned int a3 = p_smem[p_r1][pk + 4];
            int vr0 = ks * 8 + t_in_g;
            int vr1 = vr0 + 4;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int vc = dt * 8 + g_id;
                unsigned int b0 = v_smem[vr0][vc];
                unsigned int b1 = v_smem[vr1][vc];
                synop_mma_m16n8k8_tf32(
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                    a0, a1, a2, a3,
                    b0, b1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]
                );
            }
        }
        __syncthreads();
    }

    // 4. Normalize and store O[16, 64]
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    float* o_head = O + (bh * s_q) * 64ULL;
    if (row0 < s_q) {
        float* or0 = o_head + row0 * 64ULL;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int c = dt * 8 + t_in_g * 2;
            or0[c + 0] = o_acc[dt][0] * inv_l0;
            or0[c + 1] = o_acc[dt][1] * inv_l0;
        }
        if (has_lse && t_in_g == 0) {
            LSE[bh * s_q + row0] = (l0 > 0.0f) ? (m0 * 0.6931471805599453f + logf(l0)) : -1e30f;
        }
    }
    if (row1 < s_q) {
        float* or1 = o_head + row1 * 64ULL;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int c = dt * 8 + t_in_g * 2;
            or1[c + 0] = o_acc[dt][2] * inv_l1;
            or1[c + 1] = o_acc[dt][3] * inv_l1;
        }
        if (has_lse && t_in_g == 0) {
            LSE[bh * s_q + row1] = (l1 > 0.0f) ? (m1 * 0.6931471805599453f + logf(l1)) : -1e30f;
        }
    }
}

} // extern "C"
