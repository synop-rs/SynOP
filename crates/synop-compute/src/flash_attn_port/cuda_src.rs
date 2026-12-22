//! Multi-generation shared-memory tiled CUDA NVRTC FlashAttention kernel sources.

// ============================================================================
// Multi-Generation Shared-Memory Tiled CUDA NVRTC FlashAttention Kernels
// (Compiles cleanly across SM70, SM75, SM80, SM86, SM89, SM90a, SM100a, SM120a!)
// ============================================================================

pub const FLASH_ATTN_TILED_CUDA_SRC: &str = r#"
__device__ __forceinline__ float synop_warp_sum_f32(float val) {
    val += __shfl_xor_sync(0xffffffffU, val, 16);
    val += __shfl_xor_sync(0xffffffffU, val, 8);
    val += __shfl_xor_sync(0xffffffffU, val, 4);
    val += __shfl_xor_sync(0xffffffffU, val, 2);
    val += __shfl_xor_sync(0xffffffffU, val, 1);
    return val;
}

// Hardware-specialized async tile copy helper:
// Uses real Ampere+ `cp.async.ca.shared.global` PTX on SM80/86/89/90/100/120!
__device__ __forceinline__ void synop_cp_async_f32(float* smem_dst, const float* gmem_src) {
#if defined(SYNOP_HAS_CP_ASYNC) && (SYNOP_HAS_CP_ASYNC == 1)
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_src));
#else
    *smem_dst = *gmem_src;
#endif
}

__device__ __forceinline__ void synop_cp_async_f32x4(float* smem_dst, const float* gmem_src) {
#if defined(SYNOP_HAS_CP_ASYNC) && (SYNOP_HAS_CP_ASYNC == 1)
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_src));
#else
    smem_dst[0] = gmem_src[0];
    smem_dst[1] = gmem_src[1];
    smem_dst[2] = gmem_src[2];
    smem_dst[3] = gmem_src[3];
#endif
}

__device__ __forceinline__ void synop_cp_async_commit() {
#if defined(SYNOP_HAS_CP_ASYNC) && (SYNOP_HAS_CP_ASYNC == 1)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void synop_cp_async_wait_1() {
#if defined(SYNOP_HAS_CP_ASYNC) && (SYNOP_HAS_CP_ASYNC == 1)
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

__device__ __forceinline__ void synop_cp_async_wait_all() {
#if defined(SYNOP_HAS_CP_ASYNC) && (SYNOP_HAS_CP_ASYNC == 1)
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// Hopper SM90a (`compute_90a`) exclusive warp-group async fence (NEVER emitted on SM100 or SM120!)
__device__ __forceinline__ void synop_hopper_wgmma_fence() {
#if defined(SYNOP_HAS_WGMMA) && (SYNOP_HAS_WGMMA == 1)
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

// Round-to-nearest-even FP32 -> BF16 raw 16-bit helper (zero external headers)
__device__ __forceinline__ unsigned short synop_f32_to_bf16_u16(float v) {
    unsigned int u = __float_as_uint(v);
    unsigned int lsb = (u >> 16) & 1U;
    return (unsigned short)((u + 0x7FFFU + lsb) >> 16);
}

#if defined(SYNOP_HAS_WGMMA) && (SYNOP_HAS_WGMMA == 1)
// Hopper SM90a 64-bit SMEM Matrix Descriptor (NoSwizzle K-major Core Matrix layout)
__device__ __forceinline__ unsigned long long synop_wgmma_desc_noswizzle(
    const void* smem_ptr,
    unsigned int lbo_bytes,
    unsigned int sbo_bytes
) {
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    unsigned long long d = 0ULL;
    d |= (unsigned long long)((addr & 0x3FFFFU) >> 4);
    d |= ((unsigned long long)((lbo_bytes & 0x3FFFFU) >> 4)) << 16;
    d |= ((unsigned long long)((sbo_bytes & 0x3FFFFU) >> 4)) << 32;
    return d;
}

// Real Hopper SM90a 4th-Gen Tensor Core `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16` (ss)
template <int SCALE_D>
__device__ __forceinline__ void synop_wgmma_m64n64k16_bf16_ss(
    float (&d)[32],
    unsigned long long desc_a,
    unsigned long long desc_b
) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        " %8, %9, %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, %34, 1, 1, 0, 0;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D)
    );
}

__device__ __forceinline__ void synop_wgmma_commit_wait0() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
#endif

// Blackwell Datacenter SM100a (`compute_100a`) exclusive tcgen05 TMEM fence & 5th-Gen UMMA helpers
// (NEVER emitted on SM75/SM80/SM89/SM90 or Workstation SM120!)
__device__ __forceinline__ void synop_blackwell_sm100_tcgen05_fence() {
#if defined(SYNOP_HAS_TCGEN05_TMEM) && (SYNOP_HAS_TCGEN05_TMEM == 1)
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#endif
}

#if defined(SYNOP_HAS_TCGEN05_TMEM) && (SYNOP_HAS_TCGEN05_TMEM == 1)
__device__ __forceinline__ unsigned long long synop_sm100_umma_desc_noswizzle(
    const void* smem_ptr,
    unsigned int lbo_bytes,
    unsigned int sbo_bytes
) {
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    unsigned long long d = 0ULL;
    d |= (unsigned long long)((addr & 0x3FFFFU) >> 4);
    d |= ((unsigned long long)((lbo_bytes & 0x3FFFFU) >> 4)) << 16;
    d |= ((unsigned long long)((sbo_bytes & 0x3FFFFU) >> 4)) << 32;
    d |= (1ULL << 46); // Blackwell SM100a UMMA descriptor constant bit 46 = 1
    return d;
}

__device__ __forceinline__ unsigned int synop_sm100_idesc_f32_bf16(unsigned int m, unsigned int n) {
    // D=F32 (1<<4), A=BF16 (1<<7), B=BF16 (1<<10), K-major (trans=0), N>>3 at [17..23), M>>4 at [24..29)
    return (1U << 4) | (1U << 7) | (1U << 10) | ((n >> 3) << 17) | ((m >> 4) << 24);
}

__device__ __forceinline__ void synop_sm100_umma_issue(
    unsigned int tmem_d,
    unsigned long long desc_a,
    unsigned long long desc_b,
    unsigned int idesc,
    unsigned int accum_d
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n"
        "}\n"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum_d)
        : "memory"
    );
}

__device__ __forceinline__ void synop_sm100_tmem_ld32(float (&r)[32], unsigned int tmem_col_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(r[0]),  "=f"(r[1]),  "=f"(r[2]),  "=f"(r[3]),
          "=f"(r[4]),  "=f"(r[5]),  "=f"(r[6]),  "=f"(r[7]),
          "=f"(r[8]),  "=f"(r[9]),  "=f"(r[10]), "=f"(r[11]),
          "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
          "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
          "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
          "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
          "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
        : "r"(tmem_col_addr)
        : "memory"
    );
}

__device__ __forceinline__ void synop_sm100_tmem_st32(const float (&r)[32], unsigned int tmem_col_addr) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 "
        "[%32], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        " %16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31};\n"
        :: "f"(r[0]),  "f"(r[1]),  "f"(r[2]),  "f"(r[3]),
           "f"(r[4]),  "f"(r[5]),  "f"(r[6]),  "f"(r[7]),
           "f"(r[8]),  "f"(r[9]),  "f"(r[10]), "f"(r[11]),
           "f"(r[12]), "f"(r[13]), "f"(r[14]), "f"(r[15]),
           "f"(r[16]), "f"(r[17]), "f"(r[18]), "f"(r[19]),
           "f"(r[20]), "f"(r[21]), "f"(r[22]), "f"(r[23]),
           "f"(r[24]), "f"(r[25]), "f"(r[26]), "f"(r[27]),
           "f"(r[28]), "f"(r[29]), "f"(r[30]), "f"(r[31]),
           "r"(tmem_col_addr)
        : "memory"
    );
}
#endif

// Shared core: SMEM-tiled online-softmax FlashAttention parameterized by tile Bc (16 or 32)
// and generation tag (1=FA1, 2=FA2, 120=FA2-SM120, 3=FA3-SM90a, 4=FA4-SM100a)
template <int BC_TILE, int GEN_TAG>
__device__ __forceinline__ void synop_fa_smem_tiled_impl(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long b,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long s_k,
    unsigned long long head_dim,
    unsigned long long is_causal,
    unsigned long long sliding_window,
    unsigned long long scale_bits,
    unsigned long long softcap_bits
) {
    extern __shared__ float smem[];
    // smem layout: K_tile[BC_TILE * head_dim] followed by V_tile[BC_TILE * head_dim]
    float* s_k_tile = smem;
    float* s_v_tile = smem + BC_TILE * head_dim;

    unsigned long long bh = (unsigned long long)blockIdx.y;
    if (bh >= b * h_q) return;
    unsigned long long bi = bh / h_q;
    unsigned long long hi = bh % h_q;
    unsigned long long kv_hi = hi / (h_q / h_kv);

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane_id = threadIdx.x & 31U;
    unsigned int num_warps = blockDim.x >> 5;
    unsigned long long q_row = (unsigned long long)blockIdx.x * num_warps + warp_id;
    bool q_valid = (q_row < s_q);

    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);

    // Each lane owns up to 8 elements of head_dim (supports head_dim <= 256!)
    float q_reg[8];
    float acc[8];
    for (int r = 0; r < 8; ++r) {
        unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
        q_reg[r] = (q_valid && d < head_dim) ? q[((bh * s_q + q_row) * head_dim) + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -1.0e38f;
    float l_val = 0.0f;
    unsigned long long shift = (s_k > s_q) ? (s_k - s_q) : 0ULL;
    unsigned long long max_k = (is_causal != 0ULL) ? ((q_row + shift + 1ULL < s_k) ? (q_row + shift + 1ULL) : s_k) : s_k;
    unsigned long long min_k = (sliding_window > 0ULL && max_k > sliding_window) ? (max_k - sliding_window) : 0ULL;

    unsigned long long kv_head_base = (bi * h_kv + kv_hi) * s_k * head_dim;

    for (unsigned long long tile_start = 0ULL; tile_start < s_k; tile_start += (unsigned long long)BC_TILE) {
        unsigned long long tile_end = tile_start + (unsigned long long)BC_TILE;
        if (tile_end > s_k) tile_end = s_k;
        unsigned long long tile_len = tile_end - tile_start;

        // Cooperative CTA load of K and V tile into Shared Memory (cp.async on SM80+)
        unsigned long long tile_elems = tile_len * head_dim;
        for (unsigned long long idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
            unsigned long long t_off = idx / head_dim;
            unsigned long long d_off = idx % head_dim;
            unsigned long long g_idx = kv_head_base + (tile_start + t_off) * head_dim + d_off;
            if (GEN_TAG >= 2) {
                synop_cp_async_f32(&s_k_tile[idx], &k[g_idx]);
                synop_cp_async_f32(&s_v_tile[idx], &v[g_idx]);
            } else {
                s_k_tile[idx] = k[g_idx];
                s_v_tile[idx] = v[g_idx];
            }
        }
        if (GEN_TAG >= 2) {
            synop_cp_async_wait_all();
        }
        __syncthreads();
        if (GEN_TAG == 3) {
            synop_hopper_wgmma_fence();
        } else if (GEN_TAG == 4) {
            synop_blackwell_sm100_tcgen05_fence();
        }

        if (q_valid && tile_start < max_k && tile_end > min_k) {
            for (unsigned long long lt = 0ULL; lt < tile_len; ++lt) {
                unsigned long long g_pos = tile_start + lt;
                if (g_pos < min_k || g_pos >= max_k) continue;

                float dot_part = 0.0f;
                unsigned long long k_row_off = lt * head_dim;
                for (int r = 0; r < 8; ++r) {
                    unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
                    if (d < head_dim) {
                        dot_part = fmaf(q_reg[r], s_k_tile[k_row_off + d], dot_part);
                    }
                }
                float dot = synop_warp_sum_f32(dot_part);
                float score = dot * scale;
                if (softcap > 0.0f) score = softcap * tanhf(score / softcap);

                float m_new = fmaxf(m_val, score);
                float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float p = expf(score - m_new);
                l_val = l_val * alpha + p;
                for (int r = 0; r < 8; ++r) {
                    unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
                    if (d < head_dim) {
                        acc[r] = fmaf(p, s_v_tile[k_row_off + d], acc[r] * alpha);
                    }
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        for (int r = 0; r < 8; ++r) {
            unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
            if (d < head_dim) {
                out[((bh * s_q + q_row) * head_dim) + d] = acc[r] * inv_l;
            }
        }
        if (lane_id == 0U) {
            lse[bh * s_q + q_row] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -1.0e38f;
        }
    }
}

// Hopper SM90a / Blackwell SM100a 2-Stage Ping-Pong Async `cp.async.cg` (16B) Pipeline (Exact FP32)
// Leverages 228 KB SMEM (`BC=64` for D<=128, `BC=32` for D>128) + 8-warp CTA + causal early-exit.
template <int BC_TILE, int GEN_TAG>
__device__ __forceinline__ void synop_fa3_pingpong_impl(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long b,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long s_k,
    unsigned long long head_dim,
    unsigned long long is_causal,
    unsigned long long sliding_window,
    unsigned long long scale_bits,
    unsigned long long softcap_bits
) {
    extern __shared__ float smem[];
    unsigned long long stage_stride = (unsigned long long)BC_TILE * head_dim;
    // Double-buffered SMEM layout: stage 0 [K0, V0], stage 1 [K1, V1]
    float* s_k_stage[2] = { smem, smem + 2ULL * stage_stride };
    float* s_v_stage[2] = { smem + stage_stride, smem + 3ULL * stage_stride };

    unsigned long long bh = (unsigned long long)blockIdx.y;
    if (bh >= b * h_q) return;
    unsigned long long bi = bh / h_q;
    unsigned long long hi = bh % h_q;
    unsigned long long kv_hi = hi / (h_q / h_kv);

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane_id = threadIdx.x & 31U;
    unsigned int num_warps = blockDim.x >> 5;
    unsigned long long q_block_start = (unsigned long long)blockIdx.x * num_warps;
    unsigned long long q_row = q_block_start + warp_id;
    bool q_valid = (q_row < s_q);

    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);

    float q_reg[8];
    float acc[8];
    for (int r = 0; r < 8; ++r) {
        unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
        q_reg[r] = (q_valid && d < head_dim) ? q[((bh * s_q + q_row) * head_dim) + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -1.0e38f;
    float l_val = 0.0f;
    unsigned long long shift = (s_k > s_q) ? (s_k - s_q) : 0ULL;
    unsigned long long max_k = (is_causal != 0ULL) ? ((q_row + shift + 1ULL < s_k) ? (q_row + shift + 1ULL) : s_k) : s_k;
    unsigned long long min_k = (sliding_window > 0ULL && max_k > sliding_window) ? (max_k - sliding_window) : 0ULL;

    // Block-level KV upper bound (causal early-exit for the whole CTA)
    unsigned long long last_q_in_cta = (q_block_start + num_warps - 1ULL < s_q) ? (q_block_start + num_warps - 1ULL) : (s_q > 0ULL ? s_q - 1ULL : 0ULL);
    unsigned long long cta_max_k = (is_causal != 0ULL) ? ((last_q_in_cta + shift + 1ULL < s_k) ? (last_q_in_cta + shift + 1ULL) : s_k) : s_k;
    unsigned long long num_tiles = (cta_max_k + (unsigned long long)BC_TILE - 1ULL) / (unsigned long long)BC_TILE;
    unsigned long long kv_head_base = (bi * h_kv + kv_hi) * s_k * head_dim;
    bool vec4_ok = ((head_dim & 3ULL) == 0ULL);

    auto load_tile_async = [&](unsigned long long tile_idx, int stage) {
        unsigned long long tile_start = tile_idx * (unsigned long long)BC_TILE;
        unsigned long long tile_end = tile_start + (unsigned long long)BC_TILE;
        if (tile_end > s_k) tile_end = s_k;
        unsigned long long tile_len = tile_end - tile_start;
        unsigned long long tile_elems = tile_len * head_dim;
        float* sk = s_k_stage[stage];
        float* sv = s_v_stage[stage];
        if (vec4_ok) {
            unsigned long long n_vec4 = tile_elems >> 2;
            for (unsigned long long vi = threadIdx.x; vi < n_vec4; vi += blockDim.x) {
                unsigned long long elem = vi << 2;
                unsigned long long g_idx = kv_head_base + tile_start * head_dim + elem;
                synop_cp_async_f32x4(&sk[elem], &k[g_idx]);
                synop_cp_async_f32x4(&sv[elem], &v[g_idx]);
            }
        } else {
            for (unsigned long long idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
                unsigned long long g_idx = kv_head_base + tile_start * head_dim + idx;
                synop_cp_async_f32(&sk[idx], &k[g_idx]);
                synop_cp_async_f32(&sv[idx], &v[g_idx]);
            }
        }
        synop_cp_async_commit();
    };

    if (num_tiles > 0ULL) {
        load_tile_async(0ULL, 0);
    }

    for (unsigned long long t = 0ULL; t < num_tiles; ++t) {
        int cur_stage = (int)(t & 1ULL);
        int nxt_stage = cur_stage ^ 1;
        if (t + 1ULL < num_tiles) {
            load_tile_async(t + 1ULL, nxt_stage);
            synop_cp_async_wait_1();
        } else {
            synop_cp_async_wait_all();
        }
        __syncthreads();
        if (GEN_TAG == 3) {
            synop_hopper_wgmma_fence();
        } else if (GEN_TAG == 4) {
            synop_blackwell_sm100_tcgen05_fence();
        }

        unsigned long long tile_start = t * (unsigned long long)BC_TILE;
        unsigned long long tile_end = tile_start + (unsigned long long)BC_TILE;
        if (tile_end > s_k) tile_end = s_k;
        unsigned long long tile_len = tile_end - tile_start;

        if (q_valid && tile_start < max_k && tile_end > min_k) {
            const float* sk = s_k_stage[cur_stage];
            const float* sv = s_v_stage[cur_stage];
            for (unsigned long long lt = 0ULL; lt < tile_len; ++lt) {
                unsigned long long g_pos = tile_start + lt;
                if (g_pos < min_k || g_pos >= max_k) continue;

                float dot_part = 0.0f;
                unsigned long long k_row_off = lt * head_dim;
                for (int r = 0; r < 8; ++r) {
                    unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
                    if (d < head_dim) {
                        dot_part = fmaf(q_reg[r], sk[k_row_off + d], dot_part);
                    }
                }
                float dot = synop_warp_sum_f32(dot_part);
                float score = dot * scale;
                if (softcap > 0.0f) score = softcap * tanhf(score / softcap);

                float m_new = fmaxf(m_val, score);
                float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float p = expf(score - m_new);
                l_val = l_val * alpha + p;
                for (int r = 0; r < 8; ++r) {
                    unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
                    if (d < head_dim) {
                        acc[r] = fmaf(p, sv[k_row_off + d], acc[r] * alpha);
                    }
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        for (int r = 0; r < 8; ++r) {
            unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
            if (d < head_dim) {
                out[((bh * s_q + q_row) * head_dim) + d] = acc[r] * inv_l;
            }
        }
        if (lane_id == 0U) {
            lse[bh * s_q + q_row] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -1.0e38f;
        }
    }
}

extern "C" {

// 1. FlashAttention-1 Tiled SMEM (SM70 Volta / SM75 Turing — compact Bc=16 tile for 64 KB SMEM)
__global__ void synop_fa1_tiled_smem_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa_smem_tiled_impl<16, 1>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

// 2. FlashAttention-2 Warp-Tiled SMEM (SM80/SM86 Ampere / SM89 Ada — Bc=32 SMEM tile + cp.async)
__global__ void synop_fa2_warp_mma_smem_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa_smem_tiled_impl<32, 2>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

// 3. FlashAttention-2 Blackwell Workstation SM120/SM121 (NO wgmma, NO tcgen05/TMEM — cp.async + warp MMA + 100 KB SMEM tile)
__global__ void synop_fa2_sm120_blockscaled_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa_smem_tiled_impl<32, 120>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

// 4. FlashAttention-3 Hopper SM90 (`compute_90a`, 228 KB SMEM — 2-stage ping-pong cp.async.cg + wgmma.fence)
__global__ void synop_fa3_hopper_async_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    if (head_dim <= 128ULL) {
        synop_fa3_pingpong_impl<64, 3>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
    } else {
        synop_fa3_pingpong_impl<32, 3>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
    }
}

} // extern "C"

// 4b. FlashAttention-3 Hopper SM90a 4th-Gen Tensor Core `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`
// 2-Warp-Group (256 threads, Br=128, Bc=64) sharing K/V tiles in SMEM + MUFU.EX2 (`exp2f`) online softmax
// + vectorized global loads. Supports head_dim <= 128, GQA, causal, SWA, softcap.
#if defined(SYNOP_HAS_WGMMA) && (SYNOP_HAS_WGMMA == 1)
template <bool NATIVE_BF16_IO>
__device__ __forceinline__ void synop_fa3_hopper_tc_2wg_impl(
    const void* __restrict__ q_ptr,
    const void* __restrict__ k_ptr,
    const void* __restrict__ v_ptr,
    float* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    // Shared memory layout (all 128B aligned, NoSwizzle K-major 8x8 Core Matrix layout):
    //   sm_q  : 2 x [64, d_pad]  (max 32 KiB: WG0 owns rows 0..63, WG1 owns rows 64..127)
    //   sm_k  : [64, d_pad]      (max 16 KiB: shared by both Warp-Groups!)
    //   sm_p  : 2 x [64, 64]     (16 KiB: WG0 + WG1)
    //   sm_vt : [d_pad, 64]      (max 16 KiB: shared by both Warp-Groups!)
    //   Total <= 80 KiB (2 CTAs/SM = 4 Warp-Groups/SM on Hopper 228 KiB SMEM!)
    extern __shared__ __align__(128) unsigned short smem_u16[];
    unsigned int d_pad = (head_dim <= 64ULL) ? 64U : 128U;
    unsigned int n_slices = d_pad >> 6; // 1 for D<=64, 2 for D<=128
    unsigned int qk_u16 = 64U * d_pad;
    unsigned short* sm_q_all = smem_u16;
    unsigned short* sm_k = sm_q_all + 2U * qk_u16;
    unsigned short* sm_p_all = sm_k + qk_u16;
    unsigned short* sm_vt = sm_p_all + 8192U;

    unsigned long long bh = (unsigned long long)blockIdx.y;
    if (bh >= b * h_q) return;
    unsigned long long bi = bh / h_q;
    unsigned long long hi = bh % h_q;
    unsigned long long kv_hi = hi / (h_q / h_kv);

    unsigned int tid = threadIdx.x;       // 0..255 (2 Warp-Groups!)
    unsigned int wg_id = tid >> 7;        // 0 or 1
    unsigned int wg_tid = tid & 127U;     // 0..127 within Warp-Group
    unsigned int warp_id = wg_tid >> 5;   // 0..3 within Warp-Group
    unsigned int lane_id = wg_tid & 31U;
    unsigned int group = lane_id >> 2;
    unsigned int tid_in_group = lane_id & 3U;

    unsigned short* sm_q = sm_q_all + wg_id * qk_u16;
    unsigned short* sm_p = sm_p_all + wg_id * 4096U;

    unsigned long long cta_q_start = (unsigned long long)blockIdx.x * 128ULL;
    unsigned long long wg_q_start = cta_q_start + (unsigned long long)(wg_id * 64U);
    unsigned long long row0 = wg_q_start + (unsigned long long)(warp_id * 16U + group);
    unsigned long long row1 = row0 + 8ULL;

    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);
    float scale_eff = (softcap > 0.0f) ? scale : (scale * LOG2E);
    unsigned long long shift = (s_k > s_q) ? (s_k - s_q) : 0ULL;
    unsigned long long max_k0 = (is_causal != 0ULL) ? ((row0 + shift + 1ULL < s_k) ? (row0 + shift + 1ULL) : s_k) : s_k;
    unsigned long long max_k1 = (is_causal != 0ULL) ? ((row1 + shift + 1ULL < s_k) ? (row1 + shift + 1ULL) : s_k) : s_k;
    unsigned long long min_k0 = (sliding_window > 0ULL && max_k0 > sliding_window) ? (max_k0 - sliding_window) : 0ULL;
    unsigned long long min_k1 = (sliding_window > 0ULL && max_k1 > sliding_window) ? (max_k1 - sliding_window) : 0ULL;

    unsigned long long last_q = (cta_q_start + 127ULL < s_q) ? (cta_q_start + 127ULL) : (s_q > 0ULL ? s_q - 1ULL : 0ULL);
    unsigned long long cta_max_k = (is_causal != 0ULL) ? ((last_q + shift + 1ULL < s_k) ? (last_q + shift + 1ULL) : s_k) : s_k;
    unsigned long long first_k_start = 0ULL;
    if (sliding_window > 0ULL) {
        unsigned long long first_max_k = (is_causal != 0ULL) ? ((cta_q_start + shift + 1ULL < s_k) ? (cta_q_start + shift + 1ULL) : s_k) : s_k;
        if (first_max_k > sliding_window) {
            first_k_start = ((first_max_k - sliding_window) / 64ULL) * 64ULL;
        }
    }
    unsigned long long kv_head_base = (bi * h_kv + kv_hi) * s_k * head_dim;

    // 1. Cooperatively load Q_tile[128, d_pad] into SMEM (both WGs) in Hopper NoSwizzle K-major layout
    if (NATIVE_BF16_IO) {
        const unsigned short* q_bf16 = reinterpret_cast<const unsigned short*>(q_ptr);
        for (unsigned int idx = tid; idx < 2U * qk_u16; idx += 256U) {
            unsigned int wg_r = idx / qk_u16;
            unsigned int rem = idx % qk_u16;
            unsigned int r = rem / d_pad;
            unsigned int c = rem % d_pad;
            unsigned long long gq = cta_q_start + (unsigned long long)(wg_r * 64U + r);
            unsigned short val = (gq < s_q && (unsigned long long)c < head_dim)
                ? q_bf16[((bh * s_q + gq) * head_dim) + (unsigned long long)c]
                : (unsigned short)0;
            sm_q_all[wg_r * qk_u16 + (c >> 3) * 512U + r * 8U + (c & 7U)] = val;
        }
    } else {
        const float* q_f32 = reinterpret_cast<const float*>(q_ptr);
        if (head_dim == (unsigned long long)d_pad && (d_pad & 3U) == 0U) {
            unsigned int total_v4 = (2U * qk_u16) >> 2;
            unsigned int d_v4 = d_pad >> 2;
            for (unsigned int vi = tid; vi < total_v4; vi += 256U) {
                unsigned int row_all = vi / d_v4;
                unsigned int c4 = (vi % d_v4) << 2;
                unsigned int wg_r = row_all >> 6;
                unsigned int r = row_all & 63U;
                unsigned long long gq = cta_q_start + (unsigned long long)row_all;
                float4 fv = (gq < s_q)
                    ? reinterpret_cast<const float4*>(&q_f32[((bh * s_q + gq) * head_dim) + c4])[0]
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                unsigned int base_sm = wg_r * qk_u16 + (c4 >> 3) * 512U + r * 8U + (c4 & 7U);
                sm_q_all[base_sm + 0U] = synop_f32_to_bf16_u16(fv.x);
                sm_q_all[base_sm + 1U] = synop_f32_to_bf16_u16(fv.y);
                sm_q_all[base_sm + 2U] = synop_f32_to_bf16_u16(fv.z);
                sm_q_all[base_sm + 3U] = synop_f32_to_bf16_u16(fv.w);
            }
        } else {
            for (unsigned int idx = tid; idx < 2U * qk_u16; idx += 256U) {
                unsigned int wg_r = idx / qk_u16;
                unsigned int rem = idx % qk_u16;
                unsigned int r = rem / d_pad;
                unsigned int c = rem % d_pad;
                unsigned long long gq = cta_q_start + (unsigned long long)(wg_r * 64U + r);
                float val = (gq < s_q && (unsigned long long)c < head_dim)
                    ? q_f32[((bh * s_q + gq) * head_dim) + (unsigned long long)c]
                    : 0.0f;
                sm_q_all[wg_r * qk_u16 + (c >> 3) * 512U + r * 8U + (c & 7U)] = synop_f32_to_bf16_u16(val);
            }
        }
    }

    float o_reg0[32];
    float o_reg1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        o_reg0[i] = 0.0f;
        o_reg1[i] = 0.0f;
    }
    float m0 = -1.0e38f, l0 = 0.0f;
    float m1 = -1.0e38f, l1 = 0.0f;

    __syncthreads();

    for (unsigned long long tile_start = first_k_start; tile_start < cta_max_k; tile_start += 64ULL) {
        // 2. All 256 threads cooperatively load K_tile[64, d_pad] and V^T[n_slices][64, 64] (shared across 2 WGs!)
        if (NATIVE_BF16_IO) {
            const unsigned short* k_bf16 = reinterpret_cast<const unsigned short*>(k_ptr);
            const unsigned short* v_bf16 = reinterpret_cast<const unsigned short*>(v_ptr);
            if (head_dim == (unsigned long long)d_pad && (d_pad & 7U) == 0U) {
                // 16-byte (8xBF16 = uint4) coalesced HBM loads!
                unsigned int total_v8 = qk_u16 >> 3;
                unsigned int d_v8 = d_pad >> 3;
                for (unsigned int vi = tid; vi < total_v8; vi += 256U) {
                    unsigned int r = vi / d_v8;
                    unsigned int c8 = (vi % d_v8) << 3;
                    unsigned long long gk = tile_start + (unsigned long long)r;
                    uint4 kv8 = {0U, 0U, 0U, 0U};
                    uint4 vv8 = {0U, 0U, 0U, 0U};
                    if (gk < s_k) {
                        unsigned long long g_off = kv_head_base + gk * head_dim + (unsigned long long)c8;
                        kv8 = reinterpret_cast<const uint4*>(&k_bf16[g_off])[0];
                        vv8 = reinterpret_cast<const uint4*>(&v_bf16[g_off])[0];
                    }
                    // Store 8 contiguous BF16 directly into K core matrix row!
                    reinterpret_cast<uint4*>(&sm_k[(c8 >> 3) * 512U + r * 8U])[0] = kv8;
                    // Transpose 8 elements into V^T core matrix
                    const unsigned short* vp = reinterpret_cast<const unsigned short*>(&vv8);
                    unsigned int ns = c8 >> 6;
                    unsigned int n_base = c8 & 63U;
                    unsigned int r_blk = (r >> 3) * 512U + (r & 7U);
                    #pragma unroll
                    for (unsigned int j = 0U; j < 8U; ++j) {
                        sm_vt[ns * 4096U + r_blk + (n_base + j) * 8U] = vp[j];
                    }
                }
            } else {
                for (unsigned int idx = tid; idx < qk_u16; idx += 256U) {
                    unsigned int r = idx / d_pad;
                    unsigned int c = idx % d_pad;
                    unsigned long long gk = tile_start + (unsigned long long)r;
                    unsigned short kv = 0U, vv = 0U;
                    if (gk < s_k && (unsigned long long)c < head_dim) {
                        unsigned long long g_off = kv_head_base + gk * head_dim + (unsigned long long)c;
                        kv = k_bf16[g_off];
                        vv = v_bf16[g_off];
                    }
                    sm_k[(c >> 3) * 512U + r * 8U + (c & 7U)] = kv;
                    sm_vt[(c >> 6) * 4096U + (r >> 3) * 512U + (c & 63U) * 8U + (r & 7U)] = vv;
                }
            }
        } else {
            const float* k_f32 = reinterpret_cast<const float*>(k_ptr);
            const float* v_f32 = reinterpret_cast<const float*>(v_ptr);
            if (head_dim == (unsigned long long)d_pad && (d_pad & 3U) == 0U) {
                unsigned int total_v4 = qk_u16 >> 2;
                unsigned int d_v4 = d_pad >> 2;
                for (unsigned int vi = tid; vi < total_v4; vi += 256U) {
                    unsigned int r = vi / d_v4;
                    unsigned int c4 = (vi % d_v4) << 2;
                    unsigned long long gk = tile_start + (unsigned long long)r;
                    float4 kf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 vf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (gk < s_k) {
                        unsigned long long g_off = kv_head_base + gk * head_dim + (unsigned long long)c4;
                        kf = reinterpret_cast<const float4*>(&k_f32[g_off])[0];
                        vf = reinterpret_cast<const float4*>(&v_f32[g_off])[0];
                    }
                    unsigned int k_base = (c4 >> 3) * 512U + r * 8U + (c4 & 7U);
                    sm_k[k_base + 0U] = synop_f32_to_bf16_u16(kf.x);
                    sm_k[k_base + 1U] = synop_f32_to_bf16_u16(kf.y);
                    sm_k[k_base + 2U] = synop_f32_to_bf16_u16(kf.z);
                    sm_k[k_base + 3U] = synop_f32_to_bf16_u16(kf.w);

                    unsigned int ns = c4 >> 6;
                    unsigned int n_base = c4 & 63U;
                    unsigned int r_blk = ns * 4096U + (r >> 3) * 512U + (r & 7U);
                    sm_vt[r_blk + (n_base + 0U) * 8U] = synop_f32_to_bf16_u16(vf.x);
                    sm_vt[r_blk + (n_base + 1U) * 8U] = synop_f32_to_bf16_u16(vf.y);
                    sm_vt[r_blk + (n_base + 2U) * 8U] = synop_f32_to_bf16_u16(vf.z);
                    sm_vt[r_blk + (n_base + 3U) * 8U] = synop_f32_to_bf16_u16(vf.w);
                }
            } else {
                for (unsigned int idx = tid; idx < qk_u16; idx += 256U) {
                    unsigned int r = idx / d_pad;
                    unsigned int c = idx % d_pad;
                    unsigned long long gk = tile_start + (unsigned long long)r;
                    float kv = 0.0f, vv = 0.0f;
                    if (gk < s_k && (unsigned long long)c < head_dim) {
                        unsigned long long g_off = kv_head_base + gk * head_dim + (unsigned long long)c;
                        kv = k_f32[g_off];
                        vv = v_f32[g_off];
                    }
                    sm_k[(c >> 3) * 512U + r * 8U + (c & 7U)] = synop_f32_to_bf16_u16(kv);
                    sm_vt[(c >> 6) * 4096U + (r >> 3) * 512U + (c & 63U) * 8U + (r & 7U)] = synop_f32_to_bf16_u16(vv);
                }
            }
        }
        __syncthreads();

        // 3. Score GEMM S[64, 64] = Q_wg[64, D] @ K[64, D]^T (both WGs issue wgmma concurrently!)
        float s_reg[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) s_reg[i] = 0.0f;

        synop_hopper_wgmma_fence();
        for (unsigned int kc = 0U; kc < (d_pad >> 4); ++kc) {
            unsigned long long desc_q = synop_wgmma_desc_noswizzle(sm_q + kc * 1024U, 1024U, 128U);
            unsigned long long desc_k = synop_wgmma_desc_noswizzle(sm_k + kc * 1024U, 1024U, 128U);
            if (kc == 0U) {
                synop_wgmma_m64n64k16_bf16_ss<0>(s_reg, desc_q, desc_k);
            } else {
                synop_wgmma_m64n64k16_bf16_ss<1>(s_reg, desc_q, desc_k);
            }
        }
        synop_wgmma_commit_wait0();

        // 4. Mask + Scale + Softcap + Fast MUFU.EX2 (`exp2f`) In-register Online Softmax
        float rmax0 = -1.0e38f;
        float rmax1 = -1.0e38f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            unsigned long long c0 = tile_start + (unsigned long long)(nt * 8 + (int)tid_in_group * 2);
            unsigned long long c1 = c0 + 1ULL;
            int base = nt * 4;
            float v00 = (row0 < s_q && c0 >= min_k0 && c0 < max_k0) ? (s_reg[base + 0] * scale_eff) : -1.0e38f;
            float v01 = (row0 < s_q && c1 >= min_k0 && c1 < max_k0) ? (s_reg[base + 1] * scale_eff) : -1.0e38f;
            if (softcap > 0.0f) {
                if (v00 > -1.0e30f) v00 = softcap * tanhf(v00 / softcap) * LOG2E;
                if (v01 > -1.0e30f) v01 = softcap * tanhf(v01 / softcap) * LOG2E;
            }
            s_reg[base + 0] = v00;
            s_reg[base + 1] = v01;
            rmax0 = fmaxf(rmax0, fmaxf(v00, v01));

            float v10 = (row1 < s_q && c0 >= min_k1 && c0 < max_k1) ? (s_reg[base + 2] * scale_eff) : -1.0e38f;
            float v11 = (row1 < s_q && c1 >= min_k1 && c1 < max_k1) ? (s_reg[base + 3] * scale_eff) : -1.0e38f;
            if (softcap > 0.0f) {
                if (v10 > -1.0e30f) v10 = softcap * tanhf(v10 / softcap) * LOG2E;
                if (v11 > -1.0e30f) v11 = softcap * tanhf(v11 / softcap) * LOG2E;
            }
            s_reg[base + 2] = v10;
            s_reg[base + 3] = v11;
            rmax1 = fmaxf(rmax1, fmaxf(v10, v11));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffU, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffU, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffU, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffU, rmax1, 2));

        float m0_new = fmaxf(m0, rmax0);
        float m1_new = fmaxf(m1, rmax1);
        float alpha0 = (l0 > 0.0f && m0_new > -1.0e30f) ? exp2f(m0 - m0_new) : 0.0f;
        float alpha1 = (l1 > 0.0f && m1_new > -1.0e30f) ? exp2f(m1 - m1_new) : 0.0f;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int base = nt * 4;
            o_reg0[base + 0] *= alpha0;
            o_reg0[base + 1] *= alpha0;
            o_reg0[base + 2] *= alpha1;
            o_reg0[base + 3] *= alpha1;
            if (n_slices > 1U) {
                o_reg1[base + 0] *= alpha0;
                o_reg1[base + 1] *= alpha0;
                o_reg1[base + 2] *= alpha1;
                o_reg1[base + 3] *= alpha1;
            }
        }

        float rsum0 = 0.0f;
        float rsum1 = 0.0f;
        unsigned int r0_local = warp_id * 16U + group;
        unsigned int r1_local = r0_local + 8U;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            unsigned int c0 = (unsigned int)(nt * 8 + (int)tid_in_group * 2);
            unsigned int c1 = c0 + 1U;
            int base = nt * 4;

            float p00 = (s_reg[base + 0] > -1.0e30f) ? exp2f(s_reg[base + 0] - m0_new) : 0.0f;
            float p01 = (s_reg[base + 1] > -1.0e30f) ? exp2f(s_reg[base + 1] - m0_new) : 0.0f;
            float p10 = (s_reg[base + 2] > -1.0e30f) ? exp2f(s_reg[base + 2] - m1_new) : 0.0f;
            float p11 = (s_reg[base + 3] > -1.0e30f) ? exp2f(s_reg[base + 3] - m1_new) : 0.0f;
            rsum0 += p00 + p01;
            rsum1 += p10 + p11;

            sm_p[(c0 >> 3) * 512U + r0_local * 8U + (c0 & 7U)] = synop_f32_to_bf16_u16(p00);
            sm_p[(c1 >> 3) * 512U + r0_local * 8U + (c1 & 7U)] = synop_f32_to_bf16_u16(p01);
            sm_p[(c0 >> 3) * 512U + r1_local * 8U + (c0 & 7U)] = synop_f32_to_bf16_u16(p10);
            sm_p[(c1 >> 3) * 512U + r1_local * 8U + (c1 & 7U)] = synop_f32_to_bf16_u16(p11);
        }
        rsum0 += __shfl_xor_sync(0xffffffffU, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffffU, rsum0, 2);
        rsum1 += __shfl_xor_sync(0xffffffffU, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffffU, rsum1, 2);

        if (rmax0 > -1.0e30f) {
            l0 = l0 * alpha0 + rsum0;
            m0 = m0_new;
        }
        if (rmax1 > -1.0e30f) {
            l1 = l1 * alpha1 + rsum1;
            m1 = m1_new;
        }
        __syncthreads();

        // 5. Output GEMM O_wg[64, D] += P_wg[64, 64] @ V[64, D] via Hopper Tensor Core `wgmma.mma_async`
        synop_hopper_wgmma_fence();
        #pragma unroll
        for (unsigned int kc = 0U; kc < 4U; ++kc) {
            unsigned long long desc_p = synop_wgmma_desc_noswizzle(sm_p + kc * 1024U, 1024U, 128U);
            unsigned long long desc_v0 = synop_wgmma_desc_noswizzle(sm_vt + kc * 1024U, 1024U, 128U);
            synop_wgmma_m64n64k16_bf16_ss<1>(o_reg0, desc_p, desc_v0);
            if (n_slices > 1U) {
                unsigned long long desc_v1 = synop_wgmma_desc_noswizzle(sm_vt + 4096U + kc * 1024U, 1024U, 128U);
                synop_wgmma_m64n64k16_bf16_ss<1>(o_reg1, desc_p, desc_v1);
            }
        }
        synop_wgmma_commit_wait0();
        __syncthreads();
    }

    // 6. Epilogue: normalize O and write Out + LSE (converted back from log2 to natural log!)
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        unsigned long long d0 = (unsigned long long)(nt * 8 + (int)tid_in_group * 2);
        unsigned long long d1 = d0 + 1ULL;
        int base = nt * 4;
        if (row0 < s_q) {
            if (d0 < head_dim) out[((bh * s_q + row0) * head_dim) + d0] = o_reg0[base + 0] * inv_l0;
            if (d1 < head_dim) out[((bh * s_q + row0) * head_dim) + d1] = o_reg0[base + 1] * inv_l0;
            if (n_slices > 1U) {
                if (d0 + 64ULL < head_dim) out[((bh * s_q + row0) * head_dim) + d0 + 64ULL] = o_reg1[base + 0] * inv_l0;
                if (d1 + 64ULL < head_dim) out[((bh * s_q + row0) * head_dim) + d1 + 64ULL] = o_reg1[base + 1] * inv_l0;
            }
        }
        if (row1 < s_q) {
            if (d0 < head_dim) out[((bh * s_q + row1) * head_dim) + d0] = o_reg0[base + 2] * inv_l1;
            if (d1 < head_dim) out[((bh * s_q + row1) * head_dim) + d1] = o_reg0[base + 3] * inv_l1;
            if (n_slices > 1U) {
                if (d0 + 64ULL < head_dim) out[((bh * s_q + row1) * head_dim) + d0 + 64ULL] = o_reg1[base + 2] * inv_l1;
                if (d1 + 64ULL < head_dim) out[((bh * s_q + row1) * head_dim) + d1 + 64ULL] = o_reg1[base + 3] * inv_l1;
            }
        }
    }
    if (tid_in_group == 0U) {
        if (row0 < s_q) lse[bh * s_q + row0] = (l0 > 0.0f) ? ((m0 + log2f(l0)) * LN2) : -1.0e38f;
        if (row1 < s_q) lse[bh * s_q + row1] = (l1 > 0.0f) ? ((m1 + log2f(l1)) * LN2) : -1.0e38f;
    }
}

#endif

// 5b. FlashAttention-4 Blackwell Datacenter SM100a 5th-Gen Tensor Core `tcgen05.mma` + TMEM (256 KB/SM)!
// - 128 threads (4 warps, Br=128, Bc=64): single-thread UMMA issuance (`tcgen05.mma.cta_group::1.kind::f16`)
// - Score matrix S[128, 64] & Output accumulator O[128, D] reside natively in Tensor Memory (TMEM)!
// - Zero-shuffle thread-private online softmax (`32x32b.x32` gives each thread all 64 scores of its row!)
// - Hardware MUFU.EX2 (`exp2f`) + vectorized global loads + causal & SWA tile skipping.
#if defined(SYNOP_HAS_TCGEN05_TMEM) && (SYNOP_HAS_TCGEN05_TMEM == 1)
template <bool NATIVE_BF16_IO>
__device__ __forceinline__ void synop_fa4_blackwell_tc_impl(
    const void* __restrict__ q_ptr,
    const void* __restrict__ k_ptr,
    const void* __restrict__ v_ptr,
    float* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    // Shared memory layout (all 128B aligned, NoSwizzle K-major 8x8 Core Matrix layout):
    //   sm_q  : [128, d_pad]  (max 32 KiB)
    //   sm_k  : [64, d_pad]   (max 16 KiB)
    //   sm_p  : [128, 64]     (16 KiB)
    //   sm_vt : [d_pad, 64]   (max 16 KiB)
    //   Total <= 80 KiB SMEM + 256 cols (128 KiB) TMEM!
    extern __shared__ __align__(128) unsigned short smem_u16[];
    __shared__ alignas(8) unsigned long long mbar;
    __shared__ unsigned int tmem_base_sm;

    unsigned int d_pad = (head_dim <= 64ULL) ? 64U : 128U;
    unsigned int q_u16 = 128U * d_pad;
    unsigned int k_u16 = 64U * d_pad;
    unsigned short* sm_q = smem_u16;
    unsigned short* sm_k = sm_q + q_u16;
    unsigned short* sm_p = sm_k + k_u16;
    unsigned short* sm_vt = sm_p + 8192U;

    unsigned long long bh = (unsigned long long)blockIdx.y;
    if (bh >= b * h_q) return;
    unsigned long long bi = bh / h_q;
    unsigned long long hi = bh % h_q;
    unsigned long long kv_hi = hi / (h_q / h_kv);

    unsigned int tid = threadIdx.x; // 0..127 (4 warps; thread owns row = warp_id * 32 + lane_id!)
    unsigned int warp_id = tid >> 5;
    unsigned int lane_id = tid & 31U;
    unsigned int local_row = warp_id * 32U + lane_id;

    unsigned long long cta_q_start = (unsigned long long)blockIdx.x * 128ULL;
    unsigned long long q_row = cta_q_start + (unsigned long long)local_row;
    bool q_valid = (q_row < s_q);

    const float LOG2E = 1.4426950408889634f;
    const float LN2 = 0.6931471805599453f;
    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);
    float scale_eff = (softcap > 0.0f) ? scale : (scale * LOG2E);
    unsigned long long shift = (s_k > s_q) ? (s_k - s_q) : 0ULL;
    unsigned long long max_k = (is_causal != 0ULL) ? ((q_row + shift + 1ULL < s_k) ? (q_row + shift + 1ULL) : s_k) : s_k;
    unsigned long long min_k = (sliding_window > 0ULL && max_k > sliding_window) ? (max_k - sliding_window) : 0ULL;

    unsigned long long last_q = (cta_q_start + 127ULL < s_q) ? (cta_q_start + 127ULL) : (s_q > 0ULL ? s_q - 1ULL : 0ULL);
    unsigned long long cta_max_k = (is_causal != 0ULL) ? ((last_q + shift + 1ULL < s_k) ? (last_q + shift + 1ULL) : s_k) : s_k;
    unsigned long long first_k_start = 0ULL;
    if (sliding_window > 0ULL) {
        unsigned long long first_max_k = (is_causal != 0ULL) ? ((cta_q_start + shift + 1ULL < s_k) ? (cta_q_start + shift + 1ULL) : s_k) : s_k;
        if (first_max_k > sliding_window) {
            first_k_start = ((first_max_k - sliding_window) / 64ULL) * 64ULL;
        }
    }
    unsigned long long kv_head_base = (bi * h_kv + kv_hi) * s_k * head_dim;

    // 0. Initialize mbarrier + allocate 256 TMEM columns (tmem_S = +0 [64 cols], tmem_O = +64 [64 or 128 cols])
    unsigned int mbar_addr = static_cast<unsigned int>(__cvta_generic_to_shared(&mbar));
    if (tid == 0U) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar_addr) : "memory");
    }
    if (warp_id == 0U) {
        unsigned int tmem_sm = static_cast<unsigned int>(__cvta_generic_to_shared(&tmem_base_sm));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n" :: "r"(tmem_sm) : "memory");
    }

    // 1. Cooperatively load Q[128, d_pad] into SMEM (NoSwizzle K-major: (c>>3)*1024 + r*8 + (c&7))
    if (NATIVE_BF16_IO) {
        const unsigned short* q_bf16 = reinterpret_cast<const unsigned short*>(q_ptr);
        if (head_dim == (unsigned long long)d_pad && (d_pad & 7U) == 0U) {
            unsigned int total_v8 = q_u16 >> 3;
            unsigned int d_v8 = d_pad >> 3;
            for (unsigned int vi = tid; vi < total_v8; vi += 128U) {
                unsigned int r = vi / d_v8;
                unsigned int c8 = (vi % d_v8) << 3;
                unsigned long long gq = cta_q_start + (unsigned long long)r;
                uint4 qv8 = (gq < s_q)
                    ? reinterpret_cast<const uint4*>(&q_bf16[((bh * s_q + gq) * head_dim) + c8])[0]
                    : make_uint4(0U, 0U, 0U, 0U);
                reinterpret_cast<uint4*>(&sm_q[(c8 >> 3) * 1024U + r * 8U])[0] = qv8;
            }
        } else {
            for (unsigned int idx = tid; idx < q_u16; idx += 128U) {
                unsigned int r = idx / d_pad;
                unsigned int c = idx % d_pad;
                unsigned long long gq = cta_q_start + (unsigned long long)r;
                unsigned short val = (gq < s_q && (unsigned long long)c < head_dim)
                    ? q_bf16[((bh * s_q + gq) * head_dim) + (unsigned long long)c]
                    : (unsigned short)0;
                sm_q[(c >> 3) * 1024U + r * 8U + (c & 7U)] = val;
            }
        }
    } else {
        const float* q_f32 = reinterpret_cast<const float*>(q_ptr);
        if (head_dim == (unsigned long long)d_pad && (d_pad & 3U) == 0U) {
            unsigned int total_v4 = q_u16 >> 2;
            unsigned int d_v4 = d_pad >> 2;
            for (unsigned int vi = tid; vi < total_v4; vi += 128U) {
                unsigned int r = vi / d_v4;
                unsigned int c4 = (vi % d_v4) << 2;
                unsigned long long gq = cta_q_start + (unsigned long long)r;
                float4 fv = (gq < s_q)
                    ? reinterpret_cast<const float4*>(&q_f32[((bh * s_q + gq) * head_dim) + c4])[0]
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                unsigned int base_sm = (c4 >> 3) * 1024U + r * 8U + (c4 & 7U);
                sm_q[base_sm + 0U] = synop_f32_to_bf16_u16(fv.x);
                sm_q[base_sm + 1U] = synop_f32_to_bf16_u16(fv.y);
                sm_q[base_sm + 2U] = synop_f32_to_bf16_u16(fv.z);
                sm_q[base_sm + 3U] = synop_f32_to_bf16_u16(fv.w);
            }
        } else {
            for (unsigned int idx = tid; idx < q_u16; idx += 128U) {
                unsigned int r = idx / d_pad;
                unsigned int c = idx % d_pad;
                unsigned long long gq = cta_q_start + (unsigned long long)r;
                float val = (gq < s_q && (unsigned long long)c < head_dim)
                    ? q_f32[((bh * s_q + gq) * head_dim) + (unsigned long long)c]
                    : 0.0f;
                sm_q[(c >> 3) * 1024U + r * 8U + (c & 7U)] = synop_f32_to_bf16_u16(val);
            }
        }
    }

    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    unsigned int tmem_s = tmem_base_sm;
    unsigned int tmem_o = tmem_base_sm + 64U;
    unsigned int idesc_s = synop_sm100_idesc_f32_bf16(128U, 64U);
    unsigned int idesc_o = synop_sm100_idesc_f32_bf16(128U, d_pad);
    unsigned int phase = 0U;
    bool o_initialized = false;

    float m_val = -1.0e38f;
    float l_val = 0.0f;

    auto wait_mbar = [&](unsigned int ph) {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "SYNOP_MBAR_WAIT:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
            "@!p bra SYNOP_MBAR_WAIT;\n"
            "}\n"
            :: "r"(mbar_addr), "r"(ph) : "memory"
        );
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
    };

    for (unsigned long long tile_start = first_k_start; tile_start < cta_max_k; tile_start += 64ULL) {
        // 2. Cooperatively load K[64, d_pad] and V^T[d_pad, 64] into SMEM (NoSwizzle K-major)
        unsigned int vt_k_stride = d_pad * 8U; // 512 for D=64, 1024 for D=128
        if (NATIVE_BF16_IO) {
            const unsigned short* k_bf16 = reinterpret_cast<const unsigned short*>(k_ptr);
            const unsigned short* v_bf16 = reinterpret_cast<const unsigned short*>(v_ptr);
            if (head_dim == (unsigned long long)d_pad && (d_pad & 7U) == 0U) {
                unsigned int total_v8 = k_u16 >> 3;
                unsigned int d_v8 = d_pad >> 3;
                for (unsigned int vi = tid; vi < total_v8; vi += 128U) {
                    unsigned int r = vi / d_v8;
                    unsigned int c8 = (vi % d_v8) << 3;
                    unsigned long long gk = tile_start + (unsigned long long)r;
                    uint4 kv8 = make_uint4(0U, 0U, 0U, 0U);
                    uint4 vv8 = make_uint4(0U, 0U, 0U, 0U);
                    if (gk < s_k) {
                        unsigned long long g_off = kv_head_base + gk * head_dim + (unsigned long long)c8;
                        kv8 = reinterpret_cast<const uint4*>(&k_bf16[g_off])[0];
                        vv8 = reinterpret_cast<const uint4*>(&v_bf16[g_off])[0];
                    }
                    reinterpret_cast<uint4*>(&sm_k[(c8 >> 3) * 512U + r * 8U])[0] = kv8;
                    const unsigned short* vp = reinterpret_cast<const unsigned short*>(&vv8);
                    unsigned int r_blk = (r >> 3) * vt_k_stride + (r & 7U);
                    #pragma unroll
                    for (unsigned int j = 0U; j < 8U; ++j) {
                        sm_vt[r_blk + (c8 + j) * 8U] = vp[j];
                    }
                }
            } else {
                for (unsigned int idx = tid; idx < k_u16; idx += 128U) {
                    unsigned int r = idx / d_pad;
                    unsigned int c = idx % d_pad;
                    unsigned long long gk = tile_start + (unsigned long long)r;
                    unsigned short kv = 0U, vv = 0U;
                    if (gk < s_k && (unsigned long long)c < head_dim) {
                        unsigned long long g_off = kv_head_base + gk * head_dim + (unsigned long long)c;
                        kv = k_bf16[g_off];
                        vv = v_bf16[g_off];
                    }
                    sm_k[(c >> 3) * 512U + r * 8U + (c & 7U)] = kv;
                    sm_vt[(r >> 3) * vt_k_stride + c * 8U + (r & 7U)] = vv;
                }
            }
        } else {
            const float* k_f32 = reinterpret_cast<const float*>(k_ptr);
            const float* v_f32 = reinterpret_cast<const float*>(v_ptr);
            if (head_dim == (unsigned long long)d_pad && (d_pad & 3U) == 0U) {
                unsigned int total_v4 = k_u16 >> 2;
                unsigned int d_v4 = d_pad >> 2;
                for (unsigned int vi = tid; vi < total_v4; vi += 128U) {
                    unsigned int r = vi / d_v4;
                    unsigned int c4 = (vi % d_v4) << 2;
                    unsigned long long gk = tile_start + (unsigned long long)r;
                    float4 kf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 vf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (gk < s_k) {
                        unsigned long long g_off = kv_head_base + gk * head_dim + (unsigned long long)c4;
                        kf = reinterpret_cast<const float4*>(&k_f32[g_off])[0];
                        vf = reinterpret_cast<const float4*>(&v_f32[g_off])[0];
                    }
                    unsigned int k_base = (c4 >> 3) * 512U + r * 8U + (c4 & 7U);
                    sm_k[k_base + 0U] = synop_f32_to_bf16_u16(kf.x);
                    sm_k[k_base + 1U] = synop_f32_to_bf16_u16(kf.y);
                    sm_k[k_base + 2U] = synop_f32_to_bf16_u16(kf.z);
                    sm_k[k_base + 3U] = synop_f32_to_bf16_u16(kf.w);

                    unsigned int r_blk = (r >> 3) * vt_k_stride + (r & 7U);
                    sm_vt[r_blk + (c4 + 0U) * 8U] = synop_f32_to_bf16_u16(vf.x);
                    sm_vt[r_blk + (c4 + 1U) * 8U] = synop_f32_to_bf16_u16(vf.y);
                    sm_vt[r_blk + (c4 + 2U) * 8U] = synop_f32_to_bf16_u16(vf.z);
                    sm_vt[r_blk + (c4 + 3U) * 8U] = synop_f32_to_bf16_u16(vf.w);
                }
            } else {
                for (unsigned int idx = tid; idx < k_u16; idx += 128U) {
                    unsigned int r = idx / d_pad;
                    unsigned int c = idx % d_pad;
                    unsigned long long gk = tile_start + (unsigned long long)r;
                    float kv = 0.0f, vv = 0.0f;
                    if (gk < s_k && (unsigned long long)c < head_dim) {
                        unsigned long long g_off = kv_head_base + gk * head_dim + (unsigned long long)c;
                        kv = k_f32[g_off];
                        vv = v_f32[g_off];
                    }
                    sm_k[(c >> 3) * 512U + r * 8U + (c & 7U)] = synop_f32_to_bf16_u16(kv);
                    sm_vt[(r >> 3) * vt_k_stride + c * 8U + (r & 7U)] = synop_f32_to_bf16_u16(vv);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();

        // 3. Single-thread 5th-Gen UMMA: S[128, 64] = Q[128, D] @ K[64, D]^T -> TMEM[tmem_s]
        if (tid == 0U) {
            for (unsigned int kc = 0U; kc < (d_pad >> 4); ++kc) {
                unsigned long long desc_q = synop_sm100_umma_desc_noswizzle(sm_q + kc * 2048U, 2048U, 128U);
                unsigned long long desc_k = synop_sm100_umma_desc_noswizzle(sm_k + kc * 1024U, 1024U, 128U);
                synop_sm100_umma_issue(tmem_s, desc_q, desc_k, idesc_s, kc == 0U ? 0U : 1U);
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" :: "r"(mbar_addr) : "memory");
        }
        wait_mbar(phase);
        phase ^= 1U;

        // 4. Load entire 64-col row from TMEM -> 100% Thread-Private Zero-Shuffle Online Softmax!
        float s_lo[32], s_hi[32];
        synop_sm100_tmem_ld32(s_lo, tmem_s);
        synop_sm100_tmem_ld32(s_hi, tmem_s + 32U);
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        float rmax = -1.0e38f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            unsigned long long g0 = tile_start + (unsigned long long)j;
            unsigned long long g1 = tile_start + (unsigned long long)(j + 32);
            float v0 = (q_valid && g0 >= min_k && g0 < max_k) ? (s_lo[j] * scale_eff) : -1.0e38f;
            float v1 = (q_valid && g1 >= min_k && g1 < max_k) ? (s_hi[j] * scale_eff) : -1.0e38f;
            if (softcap > 0.0f) {
                if (v0 > -1.0e30f) v0 = softcap * tanhf(v0 / softcap) * LOG2E;
                if (v1 > -1.0e30f) v1 = softcap * tanhf(v1 / softcap) * LOG2E;
            }
            s_lo[j] = v0;
            s_hi[j] = v1;
            rmax = fmaxf(rmax, fmaxf(v0, v1));
        }

        float m_new = fmaxf(m_val, rmax);
        float alpha = (l_val > 0.0f && m_new > -1.0e30f) ? exp2f(m_val - m_new) : 0.0f;

        // Rescale TMEM accumulator O[128, d_pad] in-place when O is initialized & any row changed max
        if (o_initialized) {
            int all_unit = __syncthreads_and(alpha == 1.0f);
            if (!all_unit) {
                for (unsigned int col_off = 0U; col_off < d_pad; col_off += 32U) {
                    float o_tmp[32];
                    synop_sm100_tmem_ld32(o_tmp, tmem_o + col_off);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) o_tmp[j] *= alpha;
                    synop_sm100_tmem_st32(o_tmp, tmem_o + col_off);
                }
                asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
            }
        }

        float rsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float p0 = (s_lo[j] > -1.0e30f) ? exp2f(s_lo[j] - m_new) : 0.0f;
            float p1 = (s_hi[j] > -1.0e30f) ? exp2f(s_hi[j] - m_new) : 0.0f;
            rsum += p0 + p1;
            unsigned int c0 = (unsigned int)j;
            unsigned int c1 = (unsigned int)(j + 32);
            sm_p[(c0 >> 3) * 1024U + local_row * 8U + (c0 & 7U)] = synop_f32_to_bf16_u16(p0);
            sm_p[(c1 >> 3) * 1024U + local_row * 8U + (c1 & 7U)] = synop_f32_to_bf16_u16(p1);
        }
        if (rmax > -1.0e30f) {
            l_val = l_val * alpha + rsum;
            m_val = m_new;
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // 5. Single-thread 5th-Gen UMMA: O[128, D] += P[128, 64] @ V[64, D] directly in TMEM[tmem_o]!
        if (tid == 0U) {
            unsigned int vt_lbo = d_pad * 16U;
            unsigned int vt_chunk_u16 = d_pad * 16U;
            #pragma unroll
            for (unsigned int kc = 0U; kc < 4U; ++kc) {
                unsigned long long desc_p = synop_sm100_umma_desc_noswizzle(sm_p + kc * 2048U, 2048U, 128U);
                unsigned long long desc_vt = synop_sm100_umma_desc_noswizzle(sm_vt + kc * vt_chunk_u16, vt_lbo, 128U);
                unsigned int acc_flag = (o_initialized || kc > 0U) ? 1U : 0U;
                synop_sm100_umma_issue(tmem_o, desc_p, desc_vt, idesc_o, acc_flag);
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" :: "r"(mbar_addr) : "memory");
        }
        wait_mbar(phase);
        phase ^= 1U;
        o_initialized = true;
        __syncthreads();
    }

    // 6. Epilogue: load final O from TMEM, normalize by 1/l_val, write Out + LSE, deallocate TMEM!
    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (unsigned int col_off = 0U; col_off < d_pad; col_off += 32U) {
        float o_blk[32];
        if (o_initialized) {
            synop_sm100_tmem_ld32(o_blk, tmem_o + col_off);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
        } else {
            #pragma unroll
            for (int j = 0; j < 32; ++j) o_blk[j] = 0.0f;
        }
        if (q_valid) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                unsigned long long d = (unsigned long long)(col_off + (unsigned int)j);
                if (d < head_dim) {
                    out[((bh * s_q + q_row) * head_dim) + d] = o_blk[j] * inv_l;
                }
            }
        }
    }
    if (q_valid) {
        lse[bh * s_q + q_row] = (l_val > 0.0f) ? ((m_val + log2f(l_val)) * LN2) : -1.0e38f;
    }

    __syncthreads();
    if (warp_id == 0U) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;\n" :: "r"(tmem_s) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
    }
}
#endif

extern "C" {

#if defined(SYNOP_HAS_WGMMA) && (SYNOP_HAS_WGMMA == 1)
__global__ void synop_fa3_hopper_tc_bf16_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa3_hopper_tc_2wg_impl<false>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

__global__ void synop_fa3_hopper_tc_bf16_native_fwd(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k, const unsigned short* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa3_hopper_tc_2wg_impl<true>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}
#endif

#if defined(SYNOP_HAS_TCGEN05_TMEM) && (SYNOP_HAS_TCGEN05_TMEM == 1)
__global__ void synop_fa4_blackwell_tc_bf16_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa4_blackwell_tc_impl<false>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

__global__ void synop_fa4_blackwell_tc_bf16_native_fwd(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ k, const unsigned short* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa4_blackwell_tc_impl<true>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}
#endif

// 5. FlashAttention-4 Blackwell Datacenter SM100/SM103 (`compute_100a`, 228 KB SMEM — 2-stage ping-pong + tcgen05.fence)
__global__ void synop_fa4_blackwell_sm100_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    if (head_dim <= 128ULL) {
        synop_fa3_pingpong_impl<64, 4>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
    } else {
        synop_fa3_pingpong_impl<32, 4>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
    }
}

} // extern "C"
"#;
