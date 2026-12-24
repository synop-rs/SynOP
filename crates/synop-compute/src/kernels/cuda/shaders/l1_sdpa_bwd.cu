// FlashAttention-2 BF16 Warp-MMA Backward & F32 SDPA Backward Kernels.
// Requires `common_ptx.cuh` + `l1_fa_ptx.cuh` to be prepended.

extern "C" {

// 3e-bwd. Fused Single-Kernel FlashAttention-2 BF16 Warp-MMA Backward (0 B O(N^2) HBM scratch!)
//         Preprocess: D[row] = sum_d (bf16_to_f32(dO[row, d]) * bf16_to_f32(O[row, d]))
//         AND fused zero-init of dQ_f32[row, d] = 0.0f (eliminates separate cuda_zero_f32 launch!).
__global__ void synop_cast_f32_to_bf16_vec4(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned long long n_vec4
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= n_vec4) return;
    float4 v = ((const float4*)src)[idx];
    uint2 out;
    out.x = synop_pack_bf16x2(v.x, v.y);
    out.y = synop_pack_bf16x2(v.z, v.w);
    ((uint2*)dst)[idx] = out;
}

__global__ void synop_sdpa_bwd_row_dot_bf16(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ O,
    float* __restrict__ D_out,
    float* __restrict__ dQ_f32,
    unsigned long long total_rows,
    unsigned long long d
) {
    unsigned long long row = (unsigned long long)blockIdx.x * 4ULL + (unsigned long long)(threadIdx.x >> 5);
    if (row >= total_rows) return;
    int lane = threadIdx.x & 31;
    const unsigned short* do_r = dO + row * d;
    const unsigned short* o_r = O + row * d;
    float* dq_r = dQ_f32 + row * d;
    float sum = 0.0f;
    if (d == 64ULL) {
        unsigned int do2 = ((const unsigned int*)do_r)[lane];
        unsigned int o2 = ((const unsigned int*)o_r)[lane];
        sum = __uint_as_float((do2 & 0xFFFFU) << 16) * __uint_as_float((o2 & 0xFFFFU) << 16)
            + __uint_as_float(do2 & 0xFFFF0000U) * __uint_as_float(o2 & 0xFFFF0000U);
        ((float2*)dq_r)[lane] = make_float2(0.0f, 0.0f);
    } else if (d == 128ULL) {
        uint2 do4 = ((const uint2*)do_r)[lane];
        uint2 o4 = ((const uint2*)o_r)[lane];
        sum = __uint_as_float((do4.x & 0xFFFFU) << 16) * __uint_as_float((o4.x & 0xFFFFU) << 16)
            + __uint_as_float(do4.x & 0xFFFF0000U) * __uint_as_float(o4.x & 0xFFFF0000U)
            + __uint_as_float((do4.y & 0xFFFFU) << 16) * __uint_as_float((o4.y & 0xFFFFU) << 16)
            + __uint_as_float(do4.y & 0xFFFF0000U) * __uint_as_float(o4.y & 0xFFFF0000U);
        ((float4*)dq_r)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        for (unsigned long long j = (unsigned long long)lane; j < d; j += 32ULL) {
            sum += __uint_as_float(((unsigned int)do_r[j]) << 16) * __uint_as_float(((unsigned int)o_r[j]) << 16);
            dq_r[j] = 0.0f;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) D_out[row] = sum;
}

} // extern "C" (C++ template helper for FA2 BF16 Backward)
// 8-warp (256-thread) FlashAttention-2 BF16 Warp-MMA Backward with 2-barrier full Q+dO prefetch:
// - D=64:  BC=64,  BR=64 (4 KV x 2 Q, 46,592 B SMEM -> 2 blocks = 16 warps/SM)
// - D=128: BC=128, BR=32 (8 KV warps, 97,536 B SMEM -> 50% less Q/dO HBM, 50% fewer dQ atomics, 0 dK/dV reduction!)
template <int HEAD_DIM, bool EXACT_D, bool IS_GQA>
__device__ void synop_fa2_mma_bf16_bwd_impl(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long is_causal,
    unsigned long long scale_bits,
    unsigned long long actual_d
) {
    constexpr int D_PAD = HEAD_DIM + 8;
    constexpr int K_STEPS = HEAD_DIM / 16;
    constexpr int D_TILES = HEAD_DIM / 8;
    constexpr int BC = (HEAD_DIM <= 96) ? 64 : 128;
    constexpr int BR = (HEAD_DIM <= 96) ? 64 : 32;
    constexpr int DS_T_PAD = BR + 8; // 72 (D<=96) or 40 (D=128): both 0-conflict for ldmatrix.x4.trans!
    constexpr int DS_K_STEPS = BC / 16;
    constexpr int DQ_D_TILES = (HEAD_DIM <= 96) ? (D_TILES / 2) : (D_TILES / 4); // D=32:2, D=64:4, D=96:6, D=128:4 (all even!)
    unsigned long long d_stride = EXACT_D ? (unsigned long long)HEAD_DIM : actual_d;
    int actual_d_i = EXACT_D ? HEAD_DIM : (int)actual_d;
    int actual_vecs = EXACT_D ? (HEAD_DIM / 8) : (int)(actual_d >> 3);

    extern __shared__ unsigned short smem[];
    unsigned short* sm_k = smem;
    unsigned short* sm_v = sm_k + BC * D_PAD;
    unsigned short* sm_q = sm_v + BC * D_PAD;
    unsigned short* sm_do = sm_q + BR * D_PAD;
    // Dedicated sm_ds_t[BC * DS_T_PAD]: 2 barriers/tile & overlaps BOTH Q+dO loads with MMA 5!
    unsigned short* sm_ds_t = sm_do + BR * D_PAD;
    float* sm_lse = (float*)(sm_ds_t + BC * DS_T_PAD);
    float* sm_d = sm_lse + BR;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_g = lane & 3;
    int ld_row = lane & 15;
    int ld_col = (lane >> 4) * 8;

    // L2-swizzled LPT (Longest-Processing-Time-first) scheduling over KV heads:
    unsigned long long eff_h_kv = IS_GQA ? h_kv : h_q;
    unsigned long long total_kv_heads = b * eff_h_kv;
    unsigned long long n_kv_blocks = (s_kv + (unsigned long long)(BC - 1)) / (unsigned long long)BC;
    constexpr unsigned long long HEAD_GROUP = 8ULL;
    unsigned long long linear_bid = (unsigned long long)blockIdx.x;
    unsigned long long blocks_per_full_group = HEAD_GROUP * n_kv_blocks;
    unsigned long long grp = linear_bid / blocks_per_full_group;
    unsigned long long rem = linear_bid - grp * blocks_per_full_group;
    unsigned long long bh_start = grp * HEAD_GROUP;
    unsigned long long grp_heads = (total_kv_heads - bh_start < HEAD_GROUP) ? (total_kv_heads - bh_start) : HEAD_GROUP;
    unsigned long long kv_block_idx = rem / grp_heads;
    unsigned long long bh_kv = bh_start + (rem - kv_block_idx * grp_heads);
    unsigned long long kv_block_start = kv_block_idx * (unsigned long long)BC;
    if (bh_kv >= total_kv_heads || kv_block_start >= s_kv) return;

    float scale = __uint_as_float((unsigned int)scale_bits);
    float scale_log2 = scale * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;
    unsigned long long causal_offset = (s_kv > s_q) ? (s_kv - s_q) : 0ULL;

    // 1. Load K[BC, D] and V[BC, D] ONCE into SMEM (reused across all GQA query heads & Q tiles!)
    constexpr int VEC_PER_ROW = HEAD_DIM / 8;
    constexpr int KV_TOTAL_VECS = BC * VEC_PER_ROW;
    {
        const unsigned short* k_head = K + bh_kv * s_kv * d_stride;
        const unsigned short* v_head = V + bh_kv * s_kv * d_stride;
        #pragma unroll
        for (int v = tid; v < KV_TOTAL_VECS; v += 256) {
            int r = v / VEC_PER_ROW;
            int cv = v % VEC_PER_ROW;
            unsigned long long g_kv = kv_block_start + (unsigned long long)r;
            bool ok = (g_kv < s_kv) && (EXACT_D || cv < actual_vecs);
            const uint4* kp = (const uint4*)(k_head + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
            const uint4* vp = (const uint4*)(v_head + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
            synop_cp_async_cg_16(((uint4*)(sm_k + r * D_PAD)) + cv, kp, ok);
            synop_cp_async_cg_16(((uint4*)(sm_v + r * D_PAD)) + cv, vp, ok);
        }
    }
    synop_cp_async_commit();
    synop_cp_async_wait0();
    __syncthreads();

    // 2. Register accumulators for dK[16, D] and dV[16, D] owned by this warp (0 atomics even for GQA!)
    float dk_acc[D_TILES][4];
    float dv_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;
        dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;
    }

    int kv_w = (HEAD_DIM <= 96) ? (warp_id & 3) : warp_id;
    int q_w = (HEAD_DIM <= 96) ? (warp_id >> 2) : 0;
    int kv_warp_local = kv_w * 16;
    int q_sub = q_w * 32;
    unsigned long long kv_r0 = kv_block_start + (unsigned long long)(kv_warp_local + group_id);
    unsigned long long kv_r1 = kv_r0 + 8ULL;

    unsigned long long q_loop_start = 0ULL;
    if (is_causal && kv_block_start > causal_offset) {
        q_loop_start = (kv_block_start - causal_offset) & ~((unsigned long long)(BR - 1));
    }

    constexpr int Q_TOTAL_VECS = BR * VEC_PER_ROW;
    int dq_q_row_base = (HEAD_DIM <= 96) ? ((warp_id & 3) * 16) : ((warp_id & 1) * 16);
    int dq_d_tile_base = (HEAD_DIM <= 96) ? ((warp_id >> 2) * DQ_D_TILES) : ((warp_id >> 1) * DQ_D_TILES);
    unsigned long long n_q_tiles = (s_q > q_loop_start) ? ((s_q - q_loop_start + (unsigned long long)(BR - 1)) / (unsigned long long)BR) : 0ULL;

    unsigned long long gqa = IS_GQA ? (h_q / h_kv) : 1ULL;
    unsigned long long bi_kv = IS_GQA ? (bh_kv / h_kv) : 0ULL;
    unsigned long long hkv_idx = IS_GQA ? (bh_kv % h_kv) : 0ULL;
    int k_loc0 = kv_warp_local + group_id;
    int k_loc1 = k_loc0 + 8;

    for (unsigned long long g_idx = 0ULL; g_idx < gqa; ++g_idx) {
        unsigned long long bh_q = IS_GQA ? (bi_kv * h_q + hkv_idx * gqa + g_idx) : bh_kv;
        const unsigned short* do_head = dO + bh_q * s_q * d_stride;
        const unsigned short* q_head = Q + bh_q * s_q * d_stride;
        const float* lse_head = LSE + bh_q * s_q;
        const float* d_head = D_vec + bh_q * s_q;
        float* dq_head = dQ_f32 + bh_q * s_q * d_stride;

        // Prologue: prefetch BOTH Q and dO (+ LSE, D) for first Q-tile (step_idx = 0)
        if (n_q_tiles > 0ULL) {
            unsigned long long t0 = kv_block_idx % n_q_tiles;
            unsigned long long q0_start = q_loop_start + t0 * (unsigned long long)BR;
            #pragma unroll
            for (int v = tid; v < Q_TOTAL_VECS; v += 256) {
                int r = v / VEC_PER_ROW;
                int cv = v % VEC_PER_ROW;
                unsigned long long g_q = q0_start + (unsigned long long)r;
                bool ok = (g_q < s_q) && (EXACT_D || cv < actual_vecs);
                const uint4* qp = (const uint4*)(q_head + (ok ? g_q : 0ULL) * d_stride) + (ok ? cv : 0);
                const uint4* dop = (const uint4*)(do_head + (ok ? g_q : 0ULL) * d_stride) + (ok ? cv : 0);
                synop_cp_async_cg_16(((uint4*)(sm_q + r * D_PAD)) + cv, qp, ok);
                synop_cp_async_cg_16(((uint4*)(sm_do + r * D_PAD)) + cv, dop, ok);
            }
            if (tid < BR) {
                unsigned long long g_q = q0_start + (unsigned long long)tid;
                sm_lse[tid] = (g_q < s_q) ? (lse_head[g_q] * LOG2E) : 0.0f;
                sm_d[tid] = (g_q < s_q) ? d_head[g_q] : 0.0f;
            }
            synop_cp_async_commit();
            synop_cp_async_wait0();
            __syncthreads();
        }

        // 3. Main Q-Tile Loop: ONLY 2 __syncthreads() per tile with full Q+dO prefetch overlapped with MMA 5!
        for (unsigned long long step_idx = 0ULL; step_idx < n_q_tiles; ++step_idx) {
            unsigned long long t_cur = (step_idx + kv_block_idx) % n_q_tiles;
            unsigned long long q_tile_start = q_loop_start + t_cur * (unsigned long long)BR;

        unsigned long long q_start = q_tile_start + (unsigned long long)q_sub;
        bool need_mask = (kv_block_start + (unsigned long long)BC > s_kv) || (q_start + 32ULL > s_q) ||
                         (is_causal && (kv_block_start + (unsigned long long)BC > q_start + causal_offset));

        // 3a. MMA 1 ONLY: S^T = K @ Q^T, then immediately convert to packed BF16 P^T (frees s_t before MMA 3!)
        unsigned int p_reg[2][4];
        {
            float s_t[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_t[nt][0] = 0.0f; s_t[nt][1] = 0.0f; s_t[nt][2] = 0.0f; s_t[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                int col_off = ks * 16 + ld_col;
                unsigned int ka0, ka1, ka2, ka3;
                synop_ldmatrix_x4(ka0, ka1, ka2, ka3, &sm_k[(kv_warp_local + ld_row) * D_PAD + col_off]);
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    int qr = q_sub + pair * 16 + ld_row;
                    int nt0 = pair * 2;
                    int nt1 = nt0 + 1;
                    unsigned int qb0, qb1, qb2, qb3;
                    synop_ldmatrix_x4(qb0, qb1, qb2, qb3, &sm_q[qr * D_PAD + col_off]);
                    synop_mma_m16n8k16_bf16(
                        s_t[nt0][0], s_t[nt0][1], s_t[nt0][2], s_t[nt0][3],
                        ka0, ka1, ka2, ka3, qb0, qb2,
                        s_t[nt0][0], s_t[nt0][1], s_t[nt0][2], s_t[nt0][3]
                    );
                    synop_mma_m16n8k16_bf16(
                        s_t[nt1][0], s_t[nt1][1], s_t[nt1][2], s_t[nt1][3],
                        ka0, ka1, ka2, ka3, qb1, qb3,
                        s_t[nt1][0], s_t[nt1][1], s_t[nt1][2], s_t[nt1][3]
                    );
                }
            }

            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int n0 = step * 2;
                int n1 = n0 + 1;
                int qc0 = q_sub + n0 * 8 + t_in_g * 2;
                int qc1 = qc0 + 1;
                int qc2 = q_sub + n1 * 8 + t_in_g * 2;
                int qc3 = qc2 + 1;

                float lse0 = sm_lse[qc0];
                float lse1 = sm_lse[qc1];
                float lse2 = sm_lse[qc2];
                float lse3 = sm_lse[qc3];

                float p00, p01, p02, p03, p10, p11, p12, p13;
                if (!need_mask) {
                    p00 = synop_ex2_approx(s_t[n0][0] * scale_log2 - lse0);
                    p01 = synop_ex2_approx(s_t[n0][1] * scale_log2 - lse1);
                    p02 = synop_ex2_approx(s_t[n1][0] * scale_log2 - lse2);
                    p03 = synop_ex2_approx(s_t[n1][1] * scale_log2 - lse3);
                    p10 = synop_ex2_approx(s_t[n0][2] * scale_log2 - lse0);
                    p11 = synop_ex2_approx(s_t[n0][3] * scale_log2 - lse1);
                    p12 = synop_ex2_approx(s_t[n1][2] * scale_log2 - lse2);
                    p13 = synop_ex2_approx(s_t[n1][3] * scale_log2 - lse3);
                } else {
                    unsigned long long gq0 = q_tile_start + (unsigned long long)qc0;
                    unsigned long long gq1 = q_tile_start + (unsigned long long)qc1;
                    unsigned long long gq2 = q_tile_start + (unsigned long long)qc2;
                    unsigned long long gq3 = q_tile_start + (unsigned long long)qc3;
                    bool ok00 = (kv_r0 < s_kv) && (gq0 < s_q) && (!is_causal || kv_r0 <= gq0 + causal_offset);
                    bool ok01 = (kv_r0 < s_kv) && (gq1 < s_q) && (!is_causal || kv_r0 <= gq1 + causal_offset);
                    bool ok02 = (kv_r0 < s_kv) && (gq2 < s_q) && (!is_causal || kv_r0 <= gq2 + causal_offset);
                    bool ok03 = (kv_r0 < s_kv) && (gq3 < s_q) && (!is_causal || kv_r0 <= gq3 + causal_offset);
                    bool ok10 = (kv_r1 < s_kv) && (gq0 < s_q) && (!is_causal || kv_r1 <= gq0 + causal_offset);
                    bool ok11 = (kv_r1 < s_kv) && (gq1 < s_q) && (!is_causal || kv_r1 <= gq1 + causal_offset);
                    bool ok12 = (kv_r1 < s_kv) && (gq2 < s_q) && (!is_causal || kv_r1 <= gq2 + causal_offset);
                    bool ok13 = (kv_r1 < s_kv) && (gq3 < s_q) && (!is_causal || kv_r1 <= gq3 + causal_offset);
                    p00 = ok00 ? synop_ex2_approx(s_t[n0][0] * scale_log2 - lse0) : 0.0f;
                    p01 = ok01 ? synop_ex2_approx(s_t[n0][1] * scale_log2 - lse1) : 0.0f;
                    p02 = ok02 ? synop_ex2_approx(s_t[n1][0] * scale_log2 - lse2) : 0.0f;
                    p03 = ok03 ? synop_ex2_approx(s_t[n1][1] * scale_log2 - lse3) : 0.0f;
                    p10 = ok10 ? synop_ex2_approx(s_t[n0][2] * scale_log2 - lse0) : 0.0f;
                    p11 = ok11 ? synop_ex2_approx(s_t[n0][3] * scale_log2 - lse1) : 0.0f;
                    p12 = ok12 ? synop_ex2_approx(s_t[n1][2] * scale_log2 - lse2) : 0.0f;
                    p13 = ok13 ? synop_ex2_approx(s_t[n1][3] * scale_log2 - lse3) : 0.0f;
                }
                p_reg[step][0] = synop_pack_bf16x2(p00, p01);
                p_reg[step][1] = synop_pack_bf16x2(p10, p11);
                p_reg[step][2] = synop_pack_bf16x2(p02, p03);
                p_reg[step][3] = synop_pack_bf16x2(p12, p13);
            }
        }

        // 3b. MMA 2: dV += P^T @ dO (sm_do is already resident!)
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int sm_row = q_sub + step * 16 + ld_row;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; dt += 2) {
                int col_off = dt * 8 + ld_col;
                unsigned int dob0, dob1, dob2, dob3;
                synop_ldmatrix_x4_trans(dob0, dob1, dob2, dob3, &sm_do[sm_row * D_PAD + col_off]);
                synop_mma_m16n8k16_bf16(
                    dv_acc[dt][0], dv_acc[dt][1], dv_acc[dt][2], dv_acc[dt][3],
                    p_reg[step][0], p_reg[step][1], p_reg[step][2], p_reg[step][3],
                    dob0, dob1,
                    dv_acc[dt][0], dv_acc[dt][1], dv_acc[dt][2], dv_acc[dt][3]
                );
                synop_mma_m16n8k16_bf16(
                    dv_acc[dt + 1][0], dv_acc[dt + 1][1], dv_acc[dt + 1][2], dv_acc[dt + 1][3],
                    p_reg[step][0], p_reg[step][1], p_reg[step][2], p_reg[step][3],
                    dob2, dob3,
                    dv_acc[dt + 1][0], dv_acc[dt + 1][1], dv_acc[dt + 1][2], dv_acc[dt + 1][3]
                );
            }
        }

        // 3c. MMA 3: dP^T = V @ dO^T -> compute dS^T = scale * P^T * (dP^T - D)
        unsigned int ds_reg[2][4];
        {
            float dp_t[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                dp_t[nt][0] = 0.0f; dp_t[nt][1] = 0.0f; dp_t[nt][2] = 0.0f; dp_t[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < K_STEPS; ++ks) {
                int col_off = ks * 16 + ld_col;
                unsigned int va0, va1, va2, va3;
                synop_ldmatrix_x4(va0, va1, va2, va3, &sm_v[(kv_warp_local + ld_row) * D_PAD + col_off]);
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    int qr = q_sub + pair * 16 + ld_row;
                    int nt0 = pair * 2;
                    int nt1 = nt0 + 1;
                    unsigned int dob0, dob1, dob2, dob3;
                    synop_ldmatrix_x4(dob0, dob1, dob2, dob3, &sm_do[qr * D_PAD + col_off]);
                    synop_mma_m16n8k16_bf16(
                        dp_t[nt0][0], dp_t[nt0][1], dp_t[nt0][2], dp_t[nt0][3],
                        va0, va1, va2, va3, dob0, dob2,
                        dp_t[nt0][0], dp_t[nt0][1], dp_t[nt0][2], dp_t[nt0][3]
                    );
                    synop_mma_m16n8k16_bf16(
                        dp_t[nt1][0], dp_t[nt1][1], dp_t[nt1][2], dp_t[nt1][3],
                        va0, va1, va2, va3, dob1, dob3,
                        dp_t[nt1][0], dp_t[nt1][1], dp_t[nt1][2], dp_t[nt1][3]
                    );
                }
            }

            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int n0 = step * 2;
                int n1 = n0 + 1;
                int qc0 = q_sub + n0 * 8 + t_in_g * 2;
                int qc1 = qc0 + 1;
                int qc2 = q_sub + n1 * 8 + t_in_g * 2;
                int qc3 = qc2 + 1;

                float d0 = sm_d[qc0];
                float d1 = sm_d[qc1];
                float d2 = sm_d[qc2];
                float d3 = sm_d[qc3];

                float p00 = __uint_as_float((p_reg[step][0] & 0xFFFFU) << 16);
                float p01 = __uint_as_float(p_reg[step][0] & 0xFFFF0000U);
                float p10 = __uint_as_float((p_reg[step][1] & 0xFFFFU) << 16);
                float p11 = __uint_as_float(p_reg[step][1] & 0xFFFF0000U);
                float p02 = __uint_as_float((p_reg[step][2] & 0xFFFFU) << 16);
                float p03 = __uint_as_float(p_reg[step][2] & 0xFFFF0000U);
                float p12 = __uint_as_float((p_reg[step][3] & 0xFFFFU) << 16);
                float p13 = __uint_as_float(p_reg[step][3] & 0xFFFF0000U);

                ds_reg[step][0] = synop_pack_bf16x2(scale * p00 * (dp_t[n0][0] - d0), scale * p01 * (dp_t[n0][1] - d1));
                ds_reg[step][1] = synop_pack_bf16x2(scale * p10 * (dp_t[n0][2] - d0), scale * p11 * (dp_t[n0][3] - d1));
                ds_reg[step][2] = synop_pack_bf16x2(scale * p02 * (dp_t[n1][0] - d2), scale * p03 * (dp_t[n1][1] - d3));
                ds_reg[step][3] = synop_pack_bf16x2(scale * p12 * (dp_t[n1][2] - d2), scale * p13 * (dp_t[n1][3] - d3));

                // Immediately store ds_reg -> dedicated sm_ds_t (overlaps with MMA 4, no barrier needed!)
                *(unsigned int*)(sm_ds_t + k_loc0 * DS_T_PAD + qc0) = ds_reg[step][0];
                *(unsigned int*)(sm_ds_t + k_loc1 * DS_T_PAD + qc0) = ds_reg[step][1];
                *(unsigned int*)(sm_ds_t + k_loc0 * DS_T_PAD + qc2) = ds_reg[step][2];
                *(unsigned int*)(sm_ds_t + k_loc1 * DS_T_PAD + qc2) = ds_reg[step][3];
            }
        }

        // 3d. MMA 4: dK += dS^T @ Q
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int sm_row = q_sub + step * 16 + ld_row;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; dt += 2) {
                int col_off = dt * 8 + ld_col;
                unsigned int qb0, qb1, qb2, qb3;
                synop_ldmatrix_x4_trans(qb0, qb1, qb2, qb3, &sm_q[sm_row * D_PAD + col_off]);
                synop_mma_m16n8k16_bf16(
                    dk_acc[dt][0], dk_acc[dt][1], dk_acc[dt][2], dk_acc[dt][3],
                    ds_reg[step][0], ds_reg[step][1], ds_reg[step][2], ds_reg[step][3],
                    qb0, qb1,
                    dk_acc[dt][0], dk_acc[dt][1], dk_acc[dt][2], dk_acc[dt][3]
                );
                synop_mma_m16n8k16_bf16(
                    dk_acc[dt + 1][0], dk_acc[dt + 1][1], dk_acc[dt + 1][2], dk_acc[dt + 1][3],
                    ds_reg[step][0], ds_reg[step][1], ds_reg[step][2], ds_reg[step][3],
                    qb2, qb3,
                    dk_acc[dt + 1][0], dk_acc[dt + 1][1], dk_acc[dt + 1][2], dk_acc[dt + 1][3]
                );
            }
        }
        // Barrier #1: sm_q, sm_do, sm_lse, sm_d are dead AND sm_ds_t is complete!
        __syncthreads();

        // Prefetch BOTH Q_next and dO_next (+ LSE, D) — overlaps 100% with MMA 5 + dQ atomics!
        if (step_idx + 1ULL < n_q_tiles) {
            unsigned long long t_next = (step_idx + 1ULL + kv_block_idx) % n_q_tiles;
            unsigned long long q_next_start = q_loop_start + t_next * (unsigned long long)BR;
            #pragma unroll
            for (int v = tid; v < Q_TOTAL_VECS; v += 256) {
                int r = v / VEC_PER_ROW;
                int cv = v % VEC_PER_ROW;
                unsigned long long g_q = q_next_start + (unsigned long long)r;
                bool ok = (g_q < s_q) && (EXACT_D || cv < actual_vecs);
                const uint4* qp = (const uint4*)(q_head + (ok ? g_q : 0ULL) * d_stride) + (ok ? cv : 0);
                const uint4* dop = (const uint4*)(do_head + (ok ? g_q : 0ULL) * d_stride) + (ok ? cv : 0);
                synop_cp_async_cg_16(((uint4*)(sm_q + r * D_PAD)) + cv, qp, ok);
                synop_cp_async_cg_16(((uint4*)(sm_do + r * D_PAD)) + cv, dop, ok);
            }
            if (tid < BR) {
                unsigned long long g_q = q_next_start + (unsigned long long)tid;
                sm_lse[tid] = (g_q < s_q) ? (lse_head[g_q] * LOG2E) : 0.0f;
                sm_d[tid] = (g_q < s_q) ? d_head[g_q] : 0.0f;
            }
            synop_cp_async_commit();
        }

        // 3e. MMA 5: dQ_tile[BR, D] += dS[BR, BC] @ K[BC, D] via ldmatrix.x4.trans on sm_ds_t and sm_k!
        float dq_acc[DQ_D_TILES][4];
        #pragma unroll
        for (int dt = 0; dt < DQ_D_TILES; ++dt) {
            dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < DS_K_STEPS; ++ks) {
            unsigned int a0, a1, a2, a3;
            // Transposed load from sm_ds_t[K, Q] -> A[Q, K]: sub-matrices (0, 1, 2, 3) map to (a0, a2, a1, a3)!
            synop_ldmatrix_x4_trans(a0, a2, a1, a3, &sm_ds_t[(ks * 16 + ld_row) * DS_T_PAD + dq_q_row_base + ld_col]);
            int sm_k_row = ks * 16 + ld_row;
            #pragma unroll
            for (int dt = 0; dt < DQ_D_TILES; dt += 2) {
                unsigned int kb0, kb1, kb2, kb3;
                synop_ldmatrix_x4_trans(kb0, kb1, kb2, kb3, &sm_k[sm_k_row * D_PAD + (dq_d_tile_base + dt) * 8 + ld_col]);
                synop_mma_m16n8k16_bf16(
                    dq_acc[dt][0], dq_acc[dt][1], dq_acc[dt][2], dq_acc[dt][3],
                    a0, a1, a2, a3, kb0, kb1,
                    dq_acc[dt][0], dq_acc[dt][1], dq_acc[dt][2], dq_acc[dt][3]
                );
                synop_mma_m16n8k16_bf16(
                    dq_acc[dt + 1][0], dq_acc[dt + 1][1], dq_acc[dt + 1][2], dq_acc[dt + 1][3],
                    a0, a1, a2, a3, kb2, kb3,
                    dq_acc[dt + 1][0], dq_acc[dt + 1][1], dq_acc[dt + 1][2], dq_acc[dt + 1][3]
                );
            }
        }

        // Atomic-accumulate dQ_tile into global dQ_f32
        unsigned long long dq_r0 = q_tile_start + (unsigned long long)(dq_q_row_base + group_id);
        unsigned long long dq_r1 = dq_r0 + 8ULL;
        if (dq_r0 < s_q) {
            float* dst0 = dq_head + dq_r0 * d_stride;
            #pragma unroll
            for (int dt = 0; dt < DQ_D_TILES; ++dt) {
                int c = (dq_d_tile_base + dt) * 8 + t_in_g * 2;
                if (EXACT_D || c < actual_d_i) {
                    atomicAdd(dst0 + c, dq_acc[dt][0]);
                    atomicAdd(dst0 + c + 1, dq_acc[dt][1]);
                }
            }
        }
        if (dq_r1 < s_q) {
            float* dst1 = dq_head + dq_r1 * d_stride;
            #pragma unroll
            for (int dt = 0; dt < DQ_D_TILES; ++dt) {
                int c = (dq_d_tile_base + dt) * 8 + t_in_g * 2;
                if (EXACT_D || c < actual_d_i) {
                    atomicAdd(dst1 + c, dq_acc[dt][2]);
                    atomicAdd(dst1 + c + 1, dq_acc[dt][3]);
                }
            }
        }
        // Barrier #2: wait for Q_next + dO_next prefetch (already arrived during MMA 5 + atomics!)
        if (step_idx + 1ULL < n_q_tiles) {
            synop_cp_async_wait0();
        }
        __syncthreads();
        } // end step_idx loop
    } // end GQA g_idx loop

    // 4. Write dK and dV directly as BF16 (0 atomics!).
    //    - D=64 (4 KV x 2 Q): reduce partial dk_acc/dv_acc from q_w=1 into q_w=0 via sm_q+sm_do.
    //    - D=128 (8 KV warps): direct store, ZERO SMEM reduction!
    unsigned short* dk_head = dK + bh_kv * s_kv * d_stride;
    unsigned short* dv_head = dV + bh_kv * s_kv * d_stride;
    if (HEAD_DIM <= 96) {
        float* sm_red = (float*)sm_q;
        int r0_loc = kv_warp_local + group_id;
        int r1_loc = r0_loc + 8;
        if (q_w == 1) {
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c = dt * 8 + t_in_g * 2;
                sm_red[r0_loc * HEAD_DIM + c] = dk_acc[dt][0];
                sm_red[r0_loc * HEAD_DIM + c + 1] = dk_acc[dt][1];
                sm_red[r1_loc * HEAD_DIM + c] = dk_acc[dt][2];
                sm_red[r1_loc * HEAD_DIM + c + 1] = dk_acc[dt][3];
            }
        }
        __syncthreads();
        if (q_w == 0) {
            if (kv_r0 < s_kv) {
                unsigned short* dko0 = dk_head + kv_r0 * d_stride;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    int c = dt * 8 + t_in_g * 2;
                    if (EXACT_D || c < actual_d_i) {
                        float k0 = dk_acc[dt][0] + sm_red[r0_loc * HEAD_DIM + c];
                        float k1 = dk_acc[dt][1] + sm_red[r0_loc * HEAD_DIM + c + 1];
                        *(unsigned int*)(dko0 + c) = synop_pack_bf16x2(k0, k1);
                    }
                }
            }
            if (kv_r1 < s_kv) {
                unsigned short* dko1 = dk_head + kv_r1 * d_stride;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    int c = dt * 8 + t_in_g * 2;
                    if (EXACT_D || c < actual_d_i) {
                        float k2 = dk_acc[dt][2] + sm_red[r1_loc * HEAD_DIM + c];
                        float k3 = dk_acc[dt][3] + sm_red[r1_loc * HEAD_DIM + c + 1];
                        *(unsigned int*)(dko1 + c) = synop_pack_bf16x2(k2, k3);
                    }
                }
            }
        }
        __syncthreads();
        if (q_w == 1) {
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c = dt * 8 + t_in_g * 2;
                sm_red[r0_loc * HEAD_DIM + c] = dv_acc[dt][0];
                sm_red[r0_loc * HEAD_DIM + c + 1] = dv_acc[dt][1];
                sm_red[r1_loc * HEAD_DIM + c] = dv_acc[dt][2];
                sm_red[r1_loc * HEAD_DIM + c + 1] = dv_acc[dt][3];
            }
        }
        __syncthreads();
        if (q_w == 0) {
            if (kv_r0 < s_kv) {
                unsigned short* dvo0 = dv_head + kv_r0 * d_stride;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    int c = dt * 8 + t_in_g * 2;
                    if (EXACT_D || c < actual_d_i) {
                        float v0 = dv_acc[dt][0] + sm_red[r0_loc * HEAD_DIM + c];
                        float v1 = dv_acc[dt][1] + sm_red[r0_loc * HEAD_DIM + c + 1];
                        *(unsigned int*)(dvo0 + c) = synop_pack_bf16x2(v0, v1);
                    }
                }
            }
            if (kv_r1 < s_kv) {
                unsigned short* dvo1 = dv_head + kv_r1 * d_stride;
                #pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    int c = dt * 8 + t_in_g * 2;
                    if (EXACT_D || c < actual_d_i) {
                        float v2 = dv_acc[dt][2] + sm_red[r1_loc * HEAD_DIM + c];
                        float v3 = dv_acc[dt][3] + sm_red[r1_loc * HEAD_DIM + c + 1];
                        *(unsigned int*)(dvo1 + c) = synop_pack_bf16x2(v2, v3);
                    }
                }
            }
        }
    } else {
        if (kv_r0 < s_kv) {
            unsigned short* dko0 = dk_head + kv_r0 * d_stride;
            unsigned short* dvo0 = dv_head + kv_r0 * d_stride;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c = dt * 8 + t_in_g * 2;
                if (EXACT_D || c < actual_d_i) {
                    *(unsigned int*)(dko0 + c) = synop_pack_bf16x2(dk_acc[dt][0], dk_acc[dt][1]);
                    *(unsigned int*)(dvo0 + c) = synop_pack_bf16x2(dv_acc[dt][0], dv_acc[dt][1]);
                }
            }
        }
        if (kv_r1 < s_kv) {
            unsigned short* dko1 = dk_head + kv_r1 * d_stride;
            unsigned short* dvo1 = dv_head + kv_r1 * d_stride;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c = dt * 8 + t_in_g * 2;
                if (EXACT_D || c < actual_d_i) {
                    *(unsigned int*)(dko1 + c) = synop_pack_bf16x2(dk_acc[dt][2], dk_acc[dt][3]);
                    *(unsigned int*)(dvo1 + c) = synop_pack_bf16x2(dv_acc[dt][2], dv_acc[dt][3]);
                }
            }
        }
    }
}

// 4-warp (128-thread, 2 KV-row x 2 D-half) FlashAttention-2 BF16 Warp-MMA Backward for 128 < D <= 256 (Gemma-2!):
// - BC=32, BR=32, D_PAD=264 -> 77,056 B dynamic SMEM (< 99 KiB), 0 B O(N^2) HBM scratch, 0 redundant FLOPs!
// - Each warp owns 16 KV rows x 128 columns (16 D-tiles -> dk_acc + dv_acc = 128 regs, 0 register spills!)
template <bool EXACT_D, bool IS_GQA>
__device__ void synop_fa2_mma_bf16_d256_bwd_impl(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long is_causal,
    unsigned long long scale_bits,
    unsigned long long actual_d
) {
    constexpr int HEAD_DIM = 256;
    constexpr int D_PAD = 264;
    constexpr int HALF_K_STEPS = 8; // 128 / 16
    constexpr int HALF_D_TILES = 16; // 128 / 8
    constexpr int BC = 32;
    constexpr int BR = 32;
    constexpr int DS_T_PAD = 40; // 32 + 8 (0-conflict for ldmatrix.x4.trans!)
    unsigned long long d_stride = EXACT_D ? 256ULL : actual_d;
    int actual_d_i = EXACT_D ? 256 : (int)actual_d;
    int actual_vecs = EXACT_D ? 32 : (int)(actual_d >> 3);

    extern __shared__ unsigned short smem[];
    unsigned short* sm_k = smem;                       // 32 * 264 * 2 = 16,896 B
    unsigned short* sm_v = sm_k + BC * D_PAD;          // 16,896 B
    unsigned short* sm_q = sm_v + BC * D_PAD;          // 16,896 B
    unsigned short* sm_do = sm_q + BR * D_PAD;         // 16,896 B
    unsigned short* sm_ds_t = sm_do + BR * D_PAD;      // 32 * 40 * 2 = 2,560 B
    unsigned short* sm_p_t = sm_ds_t + BC * DS_T_PAD;  // 32 * 40 * 2 = 2,560 B
    float* sm_part = (float*)(sm_p_t + BC * DS_T_PAD); // 32 * 32 * 4 = 4,096 B
    float* sm_lse = sm_part + 32 * 32;                 // 128 B
    float* sm_d = sm_lse + BR;                         // 128 B (Total = 77,056 B!)

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_g = lane & 3;
    int ld_row = lane & 15;
    int ld_col = (lane >> 4) * 8;

    int kv_w = warp_id & 1; // 0..1 (16 KV rows each -> 32 KV rows)
    int d_w = warp_id >> 1; // 0..1 (128 cols each -> 256 cols)
    int kv_warp_local = kv_w * 16;
    int d_col_base = d_w * 128;
    int d_tile_base = d_w * 16;

    unsigned long long eff_h_kv = IS_GQA ? h_kv : h_q;
    unsigned long long total_kv_heads = b * eff_h_kv;
    unsigned long long n_kv_blocks = (s_kv + 31ULL) / 32ULL;
    constexpr unsigned long long HEAD_GROUP = 8ULL;
    unsigned long long linear_bid = (unsigned long long)blockIdx.x;
    unsigned long long blocks_per_full_group = HEAD_GROUP * n_kv_blocks;
    unsigned long long grp = linear_bid / blocks_per_full_group;
    unsigned long long rem = linear_bid - grp * blocks_per_full_group;
    unsigned long long bh_start = grp * HEAD_GROUP;
    unsigned long long grp_heads = (total_kv_heads - bh_start < HEAD_GROUP) ? (total_kv_heads - bh_start) : HEAD_GROUP;
    unsigned long long kv_block_idx = rem / grp_heads;
    unsigned long long bh_kv = bh_start + (rem - kv_block_idx * grp_heads);
    unsigned long long kv_block_start = kv_block_idx * 32ULL;
    if (bh_kv >= total_kv_heads || kv_block_start >= s_kv) return;

    float scale = __uint_as_float((unsigned int)scale_bits);
    float scale_log2 = scale * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;
    unsigned long long causal_offset = (s_kv > s_q) ? (s_kv - s_q) : 0ULL;

    constexpr int VEC_PER_ROW = 32; // 256 / 8
    constexpr int KV_TOTAL_VECS = 32 * VEC_PER_ROW;
    {
        const unsigned short* k_head = K + bh_kv * s_kv * d_stride;
        const unsigned short* v_head = V + bh_kv * s_kv * d_stride;
        #pragma unroll
        for (int v = tid; v < KV_TOTAL_VECS; v += 128) {
            int r = v / VEC_PER_ROW;
            int cv = v % VEC_PER_ROW;
            unsigned long long g_kv = kv_block_start + (unsigned long long)r;
            bool ok = (g_kv < s_kv) && (EXACT_D || cv < actual_vecs);
            const uint4* kp = (const uint4*)(k_head + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
            const uint4* vp = (const uint4*)(v_head + (ok ? g_kv : 0ULL) * d_stride) + (ok ? cv : 0);
            synop_cp_async_cg_16(((uint4*)(sm_k + r * D_PAD)) + cv, kp, ok);
            synop_cp_async_cg_16(((uint4*)(sm_v + r * D_PAD)) + cv, vp, ok);
        }
    }
    synop_cp_async_commit();
    synop_cp_async_wait0();
    __syncthreads();

    float dk_acc[HALF_D_TILES][4];
    float dv_acc[HALF_D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < HALF_D_TILES; ++dt) {
        dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;
        dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;
    }

    unsigned long long kv_r0 = kv_block_start + (unsigned long long)(kv_warp_local + group_id);
    unsigned long long kv_r1 = kv_r0 + 8ULL;
    unsigned long long q_loop_start = 0ULL;
    if (is_causal && kv_block_start > causal_offset) {
        q_loop_start = (kv_block_start - causal_offset) & ~31ULL;
    }
    unsigned long long n_q_tiles = (s_q > q_loop_start) ? ((s_q - q_loop_start + 31ULL) / 32ULL) : 0ULL;

    unsigned long long gqa = IS_GQA ? (h_q / h_kv) : 1ULL;
    unsigned long long bi_kv = IS_GQA ? (bh_kv / h_kv) : 0ULL;
    unsigned long long hkv_idx = IS_GQA ? (bh_kv % h_kv) : 0ULL;
    int k_loc0 = kv_warp_local + group_id;
    int k_loc1 = k_loc0 + 8;

    for (unsigned long long g_idx = 0ULL; g_idx < gqa; ++g_idx) {
        unsigned long long bh_q = IS_GQA ? (bi_kv * h_q + hkv_idx * gqa + g_idx) : bh_kv;
        const unsigned short* do_head = dO + bh_q * s_q * d_stride;
        const unsigned short* q_head = Q + bh_q * s_q * d_stride;
        const float* lse_head = LSE + bh_q * s_q;
        const float* d_head = D_vec + bh_q * s_q;
        float* dq_head = dQ_f32 + bh_q * s_q * d_stride;

        if (n_q_tiles > 0ULL) {
            unsigned long long t0 = kv_block_idx % n_q_tiles;
            unsigned long long q0_start = q_loop_start + t0 * 32ULL;
            #pragma unroll
            for (int v = tid; v < KV_TOTAL_VECS; v += 128) {
                int r = v / VEC_PER_ROW;
                int cv = v % VEC_PER_ROW;
                unsigned long long g_q = q0_start + (unsigned long long)r;
                bool ok = (g_q < s_q) && (EXACT_D || cv < actual_vecs);
                const uint4* qp = (const uint4*)(q_head + (ok ? g_q : 0ULL) * d_stride) + (ok ? cv : 0);
                const uint4* dop = (const uint4*)(do_head + (ok ? g_q : 0ULL) * d_stride) + (ok ? cv : 0);
                synop_cp_async_cg_16(((uint4*)(sm_q + r * D_PAD)) + cv, qp, ok);
                synop_cp_async_cg_16(((uint4*)(sm_do + r * D_PAD)) + cv, dop, ok);
            }
            if (tid < BR) {
                unsigned long long g_q = q0_start + (unsigned long long)tid;
                sm_lse[tid] = (g_q < s_q) ? (lse_head[g_q] * LOG2E) : 0.0f;
                sm_d[tid] = (g_q < s_q) ? d_head[g_q] : 0.0f;
            }
            synop_cp_async_commit();
            synop_cp_async_wait0();
            __syncthreads();
        }

        for (unsigned long long step_idx = 0ULL; step_idx < n_q_tiles; ++step_idx) {
            unsigned long long t_cur = (step_idx + kv_block_idx) % n_q_tiles;
            unsigned long long q_tile_start = q_loop_start + t_cur * 32ULL;
            bool need_mask = (kv_block_start + 32ULL > s_kv) || (q_tile_start + 32ULL > s_q) ||
                             (is_causal && (kv_block_start + 32ULL > q_tile_start + causal_offset));

            // 3a. MMA 1: each d_w computes half of S^T (8 K-steps), reduce via sm_part[32x32], then broadcast P^T via sm_p_t!
            unsigned int p_reg[2][4];
            {
                float s_t[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s_t[nt][0] = 0.0f; s_t[nt][1] = 0.0f; s_t[nt][2] = 0.0f; s_t[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < HALF_K_STEPS; ++ks) {
                    int col_off = d_col_base + ks * 16 + ld_col;
                    unsigned int ka0, ka1, ka2, ka3;
                    synop_ldmatrix_x4(ka0, ka1, ka2, ka3, &sm_k[(kv_warp_local + ld_row) * D_PAD + col_off]);
                    #pragma unroll
                    for (int pair = 0; pair < 2; ++pair) {
                        int qr = pair * 16 + ld_row;
                        int nt0 = pair * 2;
                        int nt1 = nt0 + 1;
                        unsigned int qb0, qb1, qb2, qb3;
                        synop_ldmatrix_x4(qb0, qb1, qb2, qb3, &sm_q[qr * D_PAD + col_off]);
                        synop_mma_m16n8k16_bf16(
                            s_t[nt0][0], s_t[nt0][1], s_t[nt0][2], s_t[nt0][3],
                            ka0, ka1, ka2, ka3, qb0, qb2,
                            s_t[nt0][0], s_t[nt0][1], s_t[nt0][2], s_t[nt0][3]
                        );
                        synop_mma_m16n8k16_bf16(
                            s_t[nt1][0], s_t[nt1][1], s_t[nt1][2], s_t[nt1][3],
                            ka0, ka1, ka2, ka3, qb1, qb3,
                            s_t[nt1][0], s_t[nt1][1], s_t[nt1][2], s_t[nt1][3]
                        );
                    }
                }
                if (d_w == 1) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int qc = nt * 8 + t_in_g * 2;
                        sm_part[k_loc0 * 32 + qc] = s_t[nt][0];
                        sm_part[k_loc0 * 32 + qc + 1] = s_t[nt][1];
                        sm_part[k_loc1 * 32 + qc] = s_t[nt][2];
                        sm_part[k_loc1 * 32 + qc + 1] = s_t[nt][3];
                    }
                }
                __syncthreads();
                if (d_w == 0) {
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        int n0 = step * 2;
                        int n1 = n0 + 1;
                        int qc0 = n0 * 8 + t_in_g * 2;
                        int qc1 = qc0 + 1;
                        int qc2 = n1 * 8 + t_in_g * 2;
                        int qc3 = qc2 + 1;
                        float s00 = s_t[n0][0] + sm_part[k_loc0 * 32 + qc0];
                        float s01 = s_t[n0][1] + sm_part[k_loc0 * 32 + qc1];
                        float s02 = s_t[n1][0] + sm_part[k_loc0 * 32 + qc2];
                        float s03 = s_t[n1][1] + sm_part[k_loc0 * 32 + qc3];
                        float s10 = s_t[n0][2] + sm_part[k_loc1 * 32 + qc0];
                        float s11 = s_t[n0][3] + sm_part[k_loc1 * 32 + qc1];
                        float s12 = s_t[n1][2] + sm_part[k_loc1 * 32 + qc2];
                        float s13 = s_t[n1][3] + sm_part[k_loc1 * 32 + qc3];
                        float lse0 = sm_lse[qc0], lse1 = sm_lse[qc1], lse2 = sm_lse[qc2], lse3 = sm_lse[qc3];
                        float p00, p01, p02, p03, p10, p11, p12, p13;
                        if (!need_mask) {
                            p00 = synop_ex2_approx(s00 * scale_log2 - lse0);
                            p01 = synop_ex2_approx(s01 * scale_log2 - lse1);
                            p02 = synop_ex2_approx(s02 * scale_log2 - lse2);
                            p03 = synop_ex2_approx(s03 * scale_log2 - lse3);
                            p10 = synop_ex2_approx(s10 * scale_log2 - lse0);
                            p11 = synop_ex2_approx(s11 * scale_log2 - lse1);
                            p12 = synop_ex2_approx(s12 * scale_log2 - lse2);
                            p13 = synop_ex2_approx(s13 * scale_log2 - lse3);
                        } else {
                            unsigned long long gq0 = q_tile_start + (unsigned long long)qc0;
                            unsigned long long gq1 = q_tile_start + (unsigned long long)qc1;
                            unsigned long long gq2 = q_tile_start + (unsigned long long)qc2;
                            unsigned long long gq3 = q_tile_start + (unsigned long long)qc3;
                            p00 = ((kv_r0 < s_kv) && (gq0 < s_q) && (!is_causal || kv_r0 <= gq0 + causal_offset)) ? synop_ex2_approx(s00 * scale_log2 - lse0) : 0.0f;
                            p01 = ((kv_r0 < s_kv) && (gq1 < s_q) && (!is_causal || kv_r0 <= gq1 + causal_offset)) ? synop_ex2_approx(s01 * scale_log2 - lse1) : 0.0f;
                            p02 = ((kv_r0 < s_kv) && (gq2 < s_q) && (!is_causal || kv_r0 <= gq2 + causal_offset)) ? synop_ex2_approx(s02 * scale_log2 - lse2) : 0.0f;
                            p03 = ((kv_r0 < s_kv) && (gq3 < s_q) && (!is_causal || kv_r0 <= gq3 + causal_offset)) ? synop_ex2_approx(s03 * scale_log2 - lse3) : 0.0f;
                            p10 = ((kv_r1 < s_kv) && (gq0 < s_q) && (!is_causal || kv_r1 <= gq0 + causal_offset)) ? synop_ex2_approx(s10 * scale_log2 - lse0) : 0.0f;
                            p11 = ((kv_r1 < s_kv) && (gq1 < s_q) && (!is_causal || kv_r1 <= gq1 + causal_offset)) ? synop_ex2_approx(s11 * scale_log2 - lse1) : 0.0f;
                            p12 = ((kv_r1 < s_kv) && (gq2 < s_q) && (!is_causal || kv_r1 <= gq2 + causal_offset)) ? synop_ex2_approx(s12 * scale_log2 - lse2) : 0.0f;
                            p13 = ((kv_r1 < s_kv) && (gq3 < s_q) && (!is_causal || kv_r1 <= gq3 + causal_offset)) ? synop_ex2_approx(s13 * scale_log2 - lse3) : 0.0f;
                        }
                        p_reg[step][0] = synop_pack_bf16x2(p00, p01);
                        p_reg[step][1] = synop_pack_bf16x2(p10, p11);
                        p_reg[step][2] = synop_pack_bf16x2(p02, p03);
                        p_reg[step][3] = synop_pack_bf16x2(p12, p13);
                        *(unsigned int*)(sm_p_t + k_loc0 * DS_T_PAD + qc0) = p_reg[step][0];
                        *(unsigned int*)(sm_p_t + k_loc1 * DS_T_PAD + qc0) = p_reg[step][1];
                        *(unsigned int*)(sm_p_t + k_loc0 * DS_T_PAD + qc2) = p_reg[step][2];
                        *(unsigned int*)(sm_p_t + k_loc1 * DS_T_PAD + qc2) = p_reg[step][3];
                    }
                }
                __syncthreads();
                if (d_w == 1) {
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        int qc0 = step * 16 + t_in_g * 2;
                        int qc2 = qc0 + 8;
                        p_reg[step][0] = *(const unsigned int*)(sm_p_t + k_loc0 * DS_T_PAD + qc0);
                        p_reg[step][1] = *(const unsigned int*)(sm_p_t + k_loc1 * DS_T_PAD + qc0);
                        p_reg[step][2] = *(const unsigned int*)(sm_p_t + k_loc0 * DS_T_PAD + qc2);
                        p_reg[step][3] = *(const unsigned int*)(sm_p_t + k_loc1 * DS_T_PAD + qc2);
                    }
                }
            }

            // 3b. MMA 2: dV_half += P^T @ dO_half (both d_w=0,1 in parallel!)
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int sm_row = step * 16 + ld_row;
                #pragma unroll
                for (int dt = 0; dt < HALF_D_TILES; dt += 2) {
                    int col_off = d_col_base + dt * 8 + ld_col;
                    unsigned int dob0, dob1, dob2, dob3;
                    synop_ldmatrix_x4_trans(dob0, dob1, dob2, dob3, &sm_do[sm_row * D_PAD + col_off]);
                    synop_mma_m16n8k16_bf16(
                        dv_acc[dt][0], dv_acc[dt][1], dv_acc[dt][2], dv_acc[dt][3],
                        p_reg[step][0], p_reg[step][1], p_reg[step][2], p_reg[step][3],
                        dob0, dob1,
                        dv_acc[dt][0], dv_acc[dt][1], dv_acc[dt][2], dv_acc[dt][3]
                    );
                    synop_mma_m16n8k16_bf16(
                        dv_acc[dt + 1][0], dv_acc[dt + 1][1], dv_acc[dt + 1][2], dv_acc[dt + 1][3],
                        p_reg[step][0], p_reg[step][1], p_reg[step][2], p_reg[step][3],
                        dob2, dob3,
                        dv_acc[dt + 1][0], dv_acc[dt + 1][1], dv_acc[dt + 1][2], dv_acc[dt + 1][3]
                    );
                }
            }

            // 3c. MMA 3: each d_w computes half of dP^T (8 K-steps), reduce via sm_part, store dS^T -> sm_ds_t!
            unsigned int ds_reg[2][4];
            {
                float dp_t[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    dp_t[nt][0] = 0.0f; dp_t[nt][1] = 0.0f; dp_t[nt][2] = 0.0f; dp_t[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < HALF_K_STEPS; ++ks) {
                    int col_off = d_col_base + ks * 16 + ld_col;
                    unsigned int va0, va1, va2, va3;
                    synop_ldmatrix_x4(va0, va1, va2, va3, &sm_v[(kv_warp_local + ld_row) * D_PAD + col_off]);
                    #pragma unroll
                    for (int pair = 0; pair < 2; ++pair) {
                        int qr = pair * 16 + ld_row;
                        int nt0 = pair * 2;
                        int nt1 = nt0 + 1;
                        unsigned int dob0, dob1, dob2, dob3;
                        synop_ldmatrix_x4(dob0, dob1, dob2, dob3, &sm_do[qr * D_PAD + col_off]);
                        synop_mma_m16n8k16_bf16(
                            dp_t[nt0][0], dp_t[nt0][1], dp_t[nt0][2], dp_t[nt0][3],
                            va0, va1, va2, va3, dob0, dob2,
                            dp_t[nt0][0], dp_t[nt0][1], dp_t[nt0][2], dp_t[nt0][3]
                        );
                        synop_mma_m16n8k16_bf16(
                            dp_t[nt1][0], dp_t[nt1][1], dp_t[nt1][2], dp_t[nt1][3],
                            va0, va1, va2, va3, dob1, dob3,
                            dp_t[nt1][0], dp_t[nt1][1], dp_t[nt1][2], dp_t[nt1][3]
                        );
                    }
                }
                if (d_w == 1) {
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        int qc = nt * 8 + t_in_g * 2;
                        sm_part[k_loc0 * 32 + qc] = dp_t[nt][0];
                        sm_part[k_loc0 * 32 + qc + 1] = dp_t[nt][1];
                        sm_part[k_loc1 * 32 + qc] = dp_t[nt][2];
                        sm_part[k_loc1 * 32 + qc + 1] = dp_t[nt][3];
                    }
                }
                __syncthreads();
                if (d_w == 0) {
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        int n0 = step * 2;
                        int n1 = n0 + 1;
                        int qc0 = n0 * 8 + t_in_g * 2;
                        int qc1 = qc0 + 1;
                        int qc2 = n1 * 8 + t_in_g * 2;
                        int qc3 = qc2 + 1;
                        float d0 = sm_d[qc0], d1 = sm_d[qc1], d2 = sm_d[qc2], d3 = sm_d[qc3];
                        float p00 = __uint_as_float((p_reg[step][0] & 0xFFFFU) << 16);
                        float p01 = __uint_as_float(p_reg[step][0] & 0xFFFF0000U);
                        float p10 = __uint_as_float((p_reg[step][1] & 0xFFFFU) << 16);
                        float p11 = __uint_as_float(p_reg[step][1] & 0xFFFF0000U);
                        float p02 = __uint_as_float((p_reg[step][2] & 0xFFFFU) << 16);
                        float p03 = __uint_as_float(p_reg[step][2] & 0xFFFF0000U);
                        float p12 = __uint_as_float((p_reg[step][3] & 0xFFFFU) << 16);
                        float p13 = __uint_as_float(p_reg[step][3] & 0xFFFF0000U);

                        ds_reg[step][0] = synop_pack_bf16x2(
                            scale * p00 * ((dp_t[n0][0] + sm_part[k_loc0 * 32 + qc0]) - d0),
                            scale * p01 * ((dp_t[n0][1] + sm_part[k_loc0 * 32 + qc1]) - d1)
                        );
                        ds_reg[step][1] = synop_pack_bf16x2(
                            scale * p10 * ((dp_t[n0][2] + sm_part[k_loc1 * 32 + qc0]) - d0),
                            scale * p11 * ((dp_t[n0][3] + sm_part[k_loc1 * 32 + qc1]) - d1)
                        );
                        ds_reg[step][2] = synop_pack_bf16x2(
                            scale * p02 * ((dp_t[n1][0] + sm_part[k_loc0 * 32 + qc2]) - d2),
                            scale * p03 * ((dp_t[n1][1] + sm_part[k_loc0 * 32 + qc3]) - d3)
                        );
                        ds_reg[step][3] = synop_pack_bf16x2(
                            scale * p12 * ((dp_t[n1][2] + sm_part[k_loc1 * 32 + qc2]) - d2),
                            scale * p13 * ((dp_t[n1][3] + sm_part[k_loc1 * 32 + qc3]) - d3)
                        );
                        *(unsigned int*)(sm_ds_t + k_loc0 * DS_T_PAD + qc0) = ds_reg[step][0];
                        *(unsigned int*)(sm_ds_t + k_loc1 * DS_T_PAD + qc0) = ds_reg[step][1];
                        *(unsigned int*)(sm_ds_t + k_loc0 * DS_T_PAD + qc2) = ds_reg[step][2];
                        *(unsigned int*)(sm_ds_t + k_loc1 * DS_T_PAD + qc2) = ds_reg[step][3];
                    }
                }
                __syncthreads();
                if (d_w == 1) {
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        int qc0 = step * 16 + t_in_g * 2;
                        int qc2 = qc0 + 8;
                        ds_reg[step][0] = *(const unsigned int*)(sm_ds_t + k_loc0 * DS_T_PAD + qc0);
                        ds_reg[step][1] = *(const unsigned int*)(sm_ds_t + k_loc1 * DS_T_PAD + qc0);
                        ds_reg[step][2] = *(const unsigned int*)(sm_ds_t + k_loc0 * DS_T_PAD + qc2);
                        ds_reg[step][3] = *(const unsigned int*)(sm_ds_t + k_loc1 * DS_T_PAD + qc2);
                    }
                }
            }

            // 3d. MMA 4: dK_half += dS^T @ Q_half
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int sm_row = step * 16 + ld_row;
                #pragma unroll
                for (int dt = 0; dt < HALF_D_TILES; dt += 2) {
                    int col_off = d_col_base + dt * 8 + ld_col;
                    unsigned int qb0, qb1, qb2, qb3;
                    synop_ldmatrix_x4_trans(qb0, qb1, qb2, qb3, &sm_q[sm_row * D_PAD + col_off]);
                    synop_mma_m16n8k16_bf16(
                        dk_acc[dt][0], dk_acc[dt][1], dk_acc[dt][2], dk_acc[dt][3],
                        ds_reg[step][0], ds_reg[step][1], ds_reg[step][2], ds_reg[step][3],
                        qb0, qb1,
                        dk_acc[dt][0], dk_acc[dt][1], dk_acc[dt][2], dk_acc[dt][3]
                    );
                    synop_mma_m16n8k16_bf16(
                        dk_acc[dt + 1][0], dk_acc[dt + 1][1], dk_acc[dt + 1][2], dk_acc[dt + 1][3],
                        ds_reg[step][0], ds_reg[step][1], ds_reg[step][2], ds_reg[step][3],
                        qb2, qb3,
                        dk_acc[dt + 1][0], dk_acc[dt + 1][1], dk_acc[dt + 1][2], dk_acc[dt + 1][3]
                    );
                }
            }
            __syncthreads();

            // Prefetch Q_next + dO_next overlapped with MMA 5 + dQ atomics!
            if (step_idx + 1ULL < n_q_tiles) {
                unsigned long long t_next = (step_idx + 1ULL + kv_block_idx) % n_q_tiles;
                unsigned long long q_next_start = q_loop_start + t_next * 32ULL;
                #pragma unroll
                for (int v = tid; v < KV_TOTAL_VECS; v += 128) {
                    int r = v / VEC_PER_ROW;
                    int cv = v % VEC_PER_ROW;
                    unsigned long long g_q = q_next_start + (unsigned long long)r;
                    bool ok = (g_q < s_q) && (EXACT_D || cv < actual_vecs);
                    const uint4* qp = (const uint4*)(q_head + (ok ? g_q : 0ULL) * d_stride) + (ok ? cv : 0);
                    const uint4* dop = (const uint4*)(do_head + (ok ? g_q : 0ULL) * d_stride) + (ok ? cv : 0);
                    synop_cp_async_cg_16(((uint4*)(sm_q + r * D_PAD)) + cv, qp, ok);
                    synop_cp_async_cg_16(((uint4*)(sm_do + r * D_PAD)) + cv, dop, ok);
                }
                if (tid < BR) {
                    unsigned long long g_q = q_next_start + (unsigned long long)tid;
                    sm_lse[tid] = (g_q < s_q) ? (lse_head[g_q] * LOG2E) : 0.0f;
                    sm_d[tid] = (g_q < s_q) ? d_head[g_q] : 0.0f;
                }
                synop_cp_async_commit();
            }

            // 3e. MMA 5: dQ[32, 256] += dS[32, 32] @ K[32, 256] in 2 sub-halves of 8 D-tiles (keeps regs <= 230!)
            int dq_q_row_base = kv_w * 16;
            unsigned long long dq_r0 = q_tile_start + (unsigned long long)(dq_q_row_base + group_id);
            unsigned long long dq_r1 = dq_r0 + 8ULL;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float dq_acc[8][4];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
                }
                int sub_tile_base = d_tile_base + sub * 8;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    unsigned int a0, a1, a2, a3;
                    synop_ldmatrix_x4_trans(a0, a2, a1, a3, &sm_ds_t[(ks * 16 + ld_row) * DS_T_PAD + dq_q_row_base + ld_col]);
                    int sm_k_row = ks * 16 + ld_row;
                    #pragma unroll
                    for (int dt = 0; dt < 8; dt += 2) {
                        unsigned int kb0, kb1, kb2, kb3;
                        synop_ldmatrix_x4_trans(kb0, kb1, kb2, kb3, &sm_k[sm_k_row * D_PAD + (sub_tile_base + dt) * 8 + ld_col]);
                        synop_mma_m16n8k16_bf16(
                            dq_acc[dt][0], dq_acc[dt][1], dq_acc[dt][2], dq_acc[dt][3],
                            a0, a1, a2, a3, kb0, kb1,
                            dq_acc[dt][0], dq_acc[dt][1], dq_acc[dt][2], dq_acc[dt][3]
                        );
                        synop_mma_m16n8k16_bf16(
                            dq_acc[dt + 1][0], dq_acc[dt + 1][1], dq_acc[dt + 1][2], dq_acc[dt + 1][3],
                            a0, a1, a2, a3, kb2, kb3,
                            dq_acc[dt + 1][0], dq_acc[dt + 1][1], dq_acc[dt + 1][2], dq_acc[dt + 1][3]
                        );
                    }
                }
                if (dq_r0 < s_q) {
                    float* dst0 = dq_head + dq_r0 * d_stride;
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        int c = (sub_tile_base + dt) * 8 + t_in_g * 2;
                        if (EXACT_D || c < actual_d_i) {
                            atomicAdd(dst0 + c, dq_acc[dt][0]);
                            atomicAdd(dst0 + c + 1, dq_acc[dt][1]);
                        }
                    }
                }
                if (dq_r1 < s_q) {
                    float* dst1 = dq_head + dq_r1 * d_stride;
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        int c = (sub_tile_base + dt) * 8 + t_in_g * 2;
                        if (EXACT_D || c < actual_d_i) {
                            atomicAdd(dst1 + c, dq_acc[dt][2]);
                            atomicAdd(dst1 + c + 1, dq_acc[dt][3]);
                        }
                    }
                }
            }
            if (step_idx + 1ULL < n_q_tiles) {
                synop_cp_async_wait0();
            }
            __syncthreads();
        }
    }

    // 4. Direct BF16 store of dK and dV (0 atomics, 0 epilogue SMEM reduction!)
    unsigned short* dk_head = dK + bh_kv * s_kv * d_stride;
    unsigned short* dv_head = dV + bh_kv * s_kv * d_stride;
    if (kv_r0 < s_kv) {
        unsigned short* dko0 = dk_head + kv_r0 * d_stride;
        unsigned short* dvo0 = dv_head + kv_r0 * d_stride;
        #pragma unroll
        for (int dt = 0; dt < HALF_D_TILES; ++dt) {
            int c = (d_tile_base + dt) * 8 + t_in_g * 2;
            if (EXACT_D || c < actual_d_i) {
                *(unsigned int*)(dko0 + c) = synop_pack_bf16x2(dk_acc[dt][0], dk_acc[dt][1]);
                *(unsigned int*)(dvo0 + c) = synop_pack_bf16x2(dv_acc[dt][0], dv_acc[dt][1]);
            }
        }
    }
    if (kv_r1 < s_kv) {
        unsigned short* dko1 = dk_head + kv_r1 * d_stride;
        unsigned short* dvo1 = dv_head + kv_r1 * d_stride;
        #pragma unroll
        for (int dt = 0; dt < HALF_D_TILES; ++dt) {
            int c = (d_tile_base + dt) * 8 + t_in_g * 2;
            if (EXACT_D || c < actual_d_i) {
                *(unsigned int*)(dko1 + c) = synop_pack_bf16x2(dk_acc[dt][2], dk_acc[dt][3]);
                *(unsigned int*)(dvo1 + c) = synop_pack_bf16x2(dv_acc[dt][2], dv_acc[dt][3]);
            }
        }
    }
}

extern "C" {
__global__ void synop_fa2_mma_bf16_d256_bwd(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_kv,
    unsigned long long is_causal, unsigned long long scale_bits, unsigned long long actual_d
) {
    synop_fa2_mma_bf16_d256_bwd_impl<true, false>(dO, Q, K, V, LSE, D_vec, dQ_f32, dK, dV, b, h_q, h_kv, s_q, s_kv, is_causal, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d256_gen_bwd(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_kv,
    unsigned long long is_causal, unsigned long long scale_bits, unsigned long long actual_d
) {
    synop_fa2_mma_bf16_d256_bwd_impl<false, true>(dO, Q, K, V, LSE, D_vec, dQ_f32, dK, dV, b, h_q, h_kv, s_q, s_kv, is_causal, scale_bits, actual_d);
}

__global__ void __launch_bounds__(256, 2) synop_fa2_mma_bf16_d32_gen_bwd(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_kv,
    unsigned long long is_causal, unsigned long long scale_bits, unsigned long long actual_d
) {
    synop_fa2_mma_bf16_bwd_impl<32, false, true>(dO, Q, K, V, LSE, D_vec, dQ_f32, dK, dV, b, h_q, h_kv, s_q, s_kv, is_causal, scale_bits, actual_d);
}

__global__ void __launch_bounds__(256, 2) synop_fa2_mma_bf16_d64_bwd(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_kv,
    unsigned long long is_causal, unsigned long long scale_bits, unsigned long long actual_d
) {
    synop_fa2_mma_bf16_bwd_impl<64, true, false>(dO, Q, K, V, LSE, D_vec, dQ_f32, dK, dV, b, h_q, h_kv, s_q, s_kv, is_causal, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d128_bwd(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_kv,
    unsigned long long is_causal, unsigned long long scale_bits, unsigned long long actual_d
) {
    synop_fa2_mma_bf16_bwd_impl<128, true, false>(dO, Q, K, V, LSE, D_vec, dQ_f32, dK, dV, b, h_q, h_kv, s_q, s_kv, is_causal, scale_bits, actual_d);
}

__global__ void __launch_bounds__(256, 2) synop_fa2_mma_bf16_d64_gen_bwd(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_kv,
    unsigned long long is_causal, unsigned long long scale_bits, unsigned long long actual_d
) {
    synop_fa2_mma_bf16_bwd_impl<64, false, true>(dO, Q, K, V, LSE, D_vec, dQ_f32, dK, dV, b, h_q, h_kv, s_q, s_kv, is_causal, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d96_gen_bwd(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_kv,
    unsigned long long is_causal, unsigned long long scale_bits, unsigned long long actual_d
) {
    synop_fa2_mma_bf16_bwd_impl<96, false, true>(dO, Q, K, V, LSE, D_vec, dQ_f32, dK, dV, b, h_q, h_kv, s_q, s_kv, is_causal, scale_bits, actual_d);
}

__global__ void synop_fa2_mma_bf16_d128_gen_bwd(
    const unsigned short* __restrict__ dO,
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    float* __restrict__ dQ_f32,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_kv,
    unsigned long long is_causal, unsigned long long scale_bits, unsigned long long actual_d
) {
    synop_fa2_mma_bf16_bwd_impl<128, false, true>(dO, Q, K, V, LSE, D_vec, dQ_f32, dK, dV, b, h_q, h_kv, s_q, s_kv, is_causal, scale_bits, actual_d);
}

// 3f. Hardware-BLAS SDPA Backward helpers:
//     (1) D[row] = sum_d (dO[row, d] * O[row, d])
//     (2) P[idx] = masked expf(S[idx] - LSE[row])
//     (3) dS[idx] = scale * P[idx] * (dP[idx] - D[row])
__global__ void synop_sdpa_bwd_row_dot_f32(
    const float* __restrict__ dO,
    const float* __restrict__ O,
    float* __restrict__ D_out,
    unsigned long long total_rows,
    unsigned long long d
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= total_rows) return;
    int lane = threadIdx.x & 31;
    const float* do_r = dO + row * d;
    const float* o_r = O + row * d;
    float sum = 0.0f;
    for (unsigned long long j = (unsigned long long)lane; j < d; j += 32ULL) {
        sum += do_r[j] * o_r[j];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) D_out[row] = sum;
}

__global__ void synop_sdpa_bwd_exp_mask_f32(
    float* __restrict__ S,
    const float* __restrict__ LSE,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long causal_offset,
    unsigned long long is_causal,
    unsigned long long lse_row_offset,
    unsigned long long batch_h,
    unsigned long long lse_head_stride
) {
    unsigned long long total = batch_h * s_q * s_kv;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned long long row = idx / s_kv;
    unsigned long long col = idx % s_kv;
    unsigned long long h_local = row / s_q;
    unsigned long long qi = row % s_q;
    if (is_causal && col > qi + causal_offset) {
        S[idx] = 0.0f;
    } else {
        S[idx] = expf(S[idx] - LSE[lse_row_offset + h_local * lse_head_stride + qi]);
    }
}

__global__ void synop_sdpa_bwd_ds_f32(
    const float* __restrict__ P,
    float* __restrict__ dP,
    const float* __restrict__ D_vec,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long scale_bits,
    unsigned long long d_row_offset,
    unsigned long long total_elems,
    unsigned long long d_head_stride
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    unsigned long long row = idx / s_kv;
    unsigned long long h_local = row / s_q;
    unsigned long long qi = row % s_q;
    float scale = __uint_as_float((unsigned int)scale_bits);
    dP[idx] = scale * P[idx] * (dP[idx] - D_vec[d_row_offset + h_local * d_head_stride + qi]);
}

} // extern "C"
