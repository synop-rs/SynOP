extern "C" {

// Exact Max-Lloyd N(0,1) centroids & thresholds (identical to CPU `turboquant.rs`)
__device__ __constant__ float SYNOP_TQ_C2[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
__device__ __constant__ float SYNOP_TQ_T2[3] = {
    -0.9815988f, 0.0f, 0.9815988f
};
__device__ __constant__ float SYNOP_TQ_C3[8] = {
    -2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519457f
};
__device__ __constant__ float SYNOP_TQ_T3[7] = {
    -1.7479275f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479275f
};
__device__ __constant__ float SYNOP_TQ_C4[16] = {
    -2.732578f, -2.069015f, -1.618049f, -1.256235f,
    -0.942343f, -0.656756f, -0.388049f, -0.128397f,
     0.128397f,  0.388049f,  0.656756f,  0.942343f,
     1.256235f,  1.618049f,  2.069015f,  2.732578f
};
__device__ __constant__ float SYNOP_TQ_T4[15] = {
    -2.4007965f, -1.843532f, -1.437142f, -1.099289f,
    -0.7995495f, -0.5224025f, -0.258223f, 0.0f,
     0.258223f,  0.5224025f,  0.7995495f, 1.099289f,
     1.437142f,  1.843532f,  2.4007965f
};

__device__ __forceinline__ float synop_tq_rademacher_sign(unsigned long long seed, unsigned int idx) {
    unsigned long long z = seed + (unsigned long long)idx * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return ((z & 1ULL) == 0ULL) ? 1.0f : -1.0f;
}

// Block-cooperative O(D log D) in-place Fast Walsh-Hadamard Transform in shared memory.
// Requires `blockDim.x == head_dim` (power of 2 <= 512).
__device__ __forceinline__ void synop_tq_fwht_block(float* sdata, unsigned int tid, unsigned int d) {
    for (unsigned int h = 1u; h < d; h <<= 1u) {
        __syncthreads();
        unsigned int partner = tid ^ h;
        float a = sdata[tid];
        float b = sdata[partner];
        float res = ((tid & h) == 0u) ? (a + b) : (b - a);
        __syncthreads();
        sdata[tid] = res;
    }
    __syncthreads();
}

__device__ __forceinline__ unsigned int synop_tq_quant_code(float z, unsigned int bits, float* cent_out) {
    if (bits == 2u) {
        unsigned int c = (z < SYNOP_TQ_T2[1])
            ? ((z < SYNOP_TQ_T2[0]) ? 0u : 1u)
            : ((z < SYNOP_TQ_T2[2]) ? 2u : 3u);
        *cent_out = SYNOP_TQ_C2[c];
        return c;
    }
    if (bits == 3u) {
        unsigned int c;
        if (z < SYNOP_TQ_T3[3]) {
            if (z < SYNOP_TQ_T3[1]) c = (z < SYNOP_TQ_T3[0]) ? 0u : 1u;
            else c = (z < SYNOP_TQ_T3[2]) ? 2u : 3u;
        } else {
            if (z < SYNOP_TQ_T3[5]) c = (z < SYNOP_TQ_T3[4]) ? 4u : 5u;
            else c = (z < SYNOP_TQ_T3[6]) ? 6u : 7u;
        }
        *cent_out = SYNOP_TQ_C3[c];
        return c;
    }
    unsigned int lo = 0u, hi = 15u;
    while (lo < hi) {
        unsigned int mid = (lo + hi) >> 1u;
        if (z < SYNOP_TQ_T4[mid]) hi = mid; else lo = mid + 1u;
    }
    *cent_out = SYNOP_TQ_C4[lo];
    return lo;
}

__device__ __forceinline__ float synop_tq_unpack_centroid(
    const unsigned char* packed,
    unsigned int d_idx,
    unsigned int bits
) {
    if (bits == 2u) {
        unsigned char b = packed[d_idx >> 2u];
        unsigned int c = (b >> ((d_idx & 3u) << 1u)) & 3u;
        return SYNOP_TQ_C2[c];
    }
    if (bits == 3u) {
        unsigned int grp = d_idx >> 3u;
        unsigned int sub = d_idx & 7u;
        unsigned int v = (unsigned int)packed[grp * 3u]
            | ((unsigned int)packed[grp * 3u + 1u] << 8u)
            | ((unsigned int)packed[grp * 3u + 2u] << 16u);
        return SYNOP_TQ_C3[(v >> (sub * 3u)) & 7u];
    }
    unsigned char b = packed[d_idx >> 1u];
    unsigned int c = ((d_idx & 1u) == 0u) ? (b & 0xFu) : ((b >> 4u) & 0xFu);
    return SYNOP_TQ_C4[c];
}

__device__ __forceinline__ float synop_tq_block_sum(float* red, unsigned int tid, unsigned int d) {
    for (unsigned int s = d >> 1u; s > 0u; s >>= 1u) {
        __syncthreads();
        if (tid < s) red[tid] += red[tid + s];
    }
    __syncthreads();
    float val = red[0];
    __syncthreads();
    return val;
}

// 1. Fused TurboQuant Paged KV Scatter (1 block of `head_dim` threads per `(token, kv_head)`)
__global__ void synop_tq_paged_kv_scatter(
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    const int* __restrict__ slot_mapping,
    unsigned char* __restrict__ k_packed,
    unsigned char* __restrict__ v_packed,
    float* __restrict__ k_norms,
    float* __restrict__ v_norms,
    unsigned char* __restrict__ k_qjl_signs,
    float* __restrict__ k_qjl_gammas,
    unsigned long long num_tokens,
    unsigned long long h_kv,
    unsigned long long head_dim,
    unsigned long long max_slots,
    unsigned long long bits_k_u64,
    unsigned long long bits_v_u64,
    unsigned long long enable_qjl_k,
    unsigned long long seed_k,
    unsigned long long seed_v,
    unsigned long long seed_qjl
) {
    unsigned long long th = (unsigned long long)blockIdx.x;
    if (th >= num_tokens * h_kv) return;
    unsigned int tid = threadIdx.x;
    unsigned int d = (unsigned int)head_dim;
    if (tid >= d) return;

    unsigned long long tok = th / h_kv;
    unsigned long long hi  = th % h_kv;
    int slot = slot_mapping[tok];
    if (slot < 0 || (unsigned long long)slot >= max_slots) return;

    unsigned int bits_k = (unsigned int)bits_k_u64;
    unsigned int bits_v = (unsigned int)bits_v_u64;
    unsigned long long meta_idx = (unsigned long long)slot * h_kv + hi;
    unsigned long long src_off  = th * head_dim;
    float sqrt_d = sqrtf((float)d);
    float inv_sqrt_d = 1.0f / sqrt_d;

    __shared__ float s_buf[512];
    __shared__ float s_red[512];
    __shared__ unsigned char s_codes[512];

    // --- Quantize K ---
    float kv = k_new[src_off + tid];
    s_red[tid] = kv * kv;
    float rk = sqrtf(synop_tq_block_sum(s_red, tid, d));
    if (tid == 0u) k_norms[meta_idx] = rk;
    float inv_rk = (rk > 1e-12f) ? (1.0f / rk) : 0.0f;

    s_buf[tid] = (kv * inv_rk) * synop_tq_rademacher_sign(seed_k, tid);
    synop_tq_fwht_block(s_buf, tid, d);
    float u_k = s_buf[tid] * inv_sqrt_d;
    float cent_k = 0.0f;
    unsigned int code_k = synop_tq_quant_code(u_k * sqrt_d, bits_k, &cent_k);
    s_codes[tid] = (unsigned char)code_k;
    float err_k = u_k - cent_k * inv_sqrt_d;
    __syncthreads();

    unsigned long long pk = (head_dim * bits_k_u64) >> 3ULL;
    unsigned char* kp_dst = k_packed + meta_idx * pk;
    if (bits_k == 2u) {
        if ((tid & 3u) == 0u) {
            kp_dst[tid >> 2u] = (s_codes[tid] & 3u)
                | ((s_codes[tid + 1u] & 3u) << 2u)
                | ((s_codes[tid + 2u] & 3u) << 4u)
                | ((s_codes[tid + 3u] & 3u) << 6u);
        }
    } else if (bits_k == 3u) {
        if ((tid & 7u) == 0u) {
            unsigned int v = (unsigned int)(s_codes[tid] & 7u)
                | ((unsigned int)(s_codes[tid + 1u] & 7u) << 3u)
                | ((unsigned int)(s_codes[tid + 2u] & 7u) << 6u)
                | ((unsigned int)(s_codes[tid + 3u] & 7u) << 9u)
                | ((unsigned int)(s_codes[tid + 4u] & 7u) << 12u)
                | ((unsigned int)(s_codes[tid + 5u] & 7u) << 15u)
                | ((unsigned int)(s_codes[tid + 6u] & 7u) << 18u)
                | ((unsigned int)(s_codes[tid + 7u] & 7u) << 21u);
            unsigned int g = (tid >> 3u) * 3u;
            kp_dst[g]      = (unsigned char)(v & 0xFFu);
            kp_dst[g + 1u] = (unsigned char)((v >> 8u) & 0xFFu);
            kp_dst[g + 2u] = (unsigned char)((v >> 16u) & 0xFFu);
        }
    } else {
        if ((tid & 1u) == 0u) {
            kp_dst[tid >> 1u] = (s_codes[tid] & 0xFu) | ((s_codes[tid + 1u] & 0xFu) << 4u);
        }
    }

    if (enable_qjl_k != 0ULL) {
        s_red[tid] = err_k * err_k;
        float gamma = sqrtf(synop_tq_block_sum(s_red, tid, d));
        if (tid == 0u) k_qjl_gammas[meta_idx] = gamma;

        s_buf[tid] = err_k * synop_tq_rademacher_sign(seed_qjl, tid);
        synop_tq_fwht_block(s_buf, tid, d);
        s_codes[tid] = (s_buf[tid] * inv_sqrt_d >= 0.0f) ? 1u : 0u;
        __syncthreads();
        if ((tid & 7u) == 0u) {
            unsigned char sb = 0u;
            for (unsigned int k = 0u; k < 8u; ++k) {
                if (s_codes[tid + k] != 0u) sb |= (unsigned char)(1u << k);
            }
            k_qjl_signs[meta_idx * (head_dim >> 3ULL) + (tid >> 3u)] = sb;
        }
    }
    __syncthreads();

    // --- Quantize V ---
    float vv = v_new[src_off + tid];
    s_red[tid] = vv * vv;
    float rv = sqrtf(synop_tq_block_sum(s_red, tid, d));
    if (tid == 0u) v_norms[meta_idx] = rv;
    float inv_rv = (rv > 1e-12f) ? (1.0f / rv) : 0.0f;

    s_buf[tid] = (vv * inv_rv) * synop_tq_rademacher_sign(seed_v, tid);
    synop_tq_fwht_block(s_buf, tid, d);
    float u_v = s_buf[tid] * inv_sqrt_d;
    float cent_v = 0.0f;
    unsigned int code_v = synop_tq_quant_code(u_v * sqrt_d, bits_v, &cent_v);
    s_codes[tid] = (unsigned char)code_v;
    __syncthreads();

    unsigned long long pv = (head_dim * bits_v_u64) >> 3ULL;
    unsigned char* vp_dst = v_packed + meta_idx * pv;
    if (bits_v == 2u) {
        if ((tid & 3u) == 0u) {
            vp_dst[tid >> 2u] = (s_codes[tid] & 3u)
                | ((s_codes[tid + 1u] & 3u) << 2u)
                | ((s_codes[tid + 2u] & 3u) << 4u)
                | ((s_codes[tid + 3u] & 3u) << 6u);
        }
    } else if (bits_v == 3u) {
        if ((tid & 7u) == 0u) {
            unsigned int v = (unsigned int)(s_codes[tid] & 7u)
                | ((unsigned int)(s_codes[tid + 1u] & 7u) << 3u)
                | ((unsigned int)(s_codes[tid + 2u] & 7u) << 6u)
                | ((unsigned int)(s_codes[tid + 3u] & 7u) << 9u)
                | ((unsigned int)(s_codes[tid + 4u] & 7u) << 12u)
                | ((unsigned int)(s_codes[tid + 5u] & 7u) << 15u)
                | ((unsigned int)(s_codes[tid + 6u] & 7u) << 18u)
                | ((unsigned int)(s_codes[tid + 7u] & 7u) << 21u);
            unsigned int g = (tid >> 3u) * 3u;
            vp_dst[g]      = (unsigned char)(v & 0xFFu);
            vp_dst[g + 1u] = (unsigned char)((v >> 8u) & 0xFFu);
            vp_dst[g + 2u] = (unsigned char)((v >> 16u) & 0xFFu);
        }
    } else {
        if ((tid & 1u) == 0u) {
            vp_dst[tid >> 1u] = (s_codes[tid] & 0xFu) | ((s_codes[tid + 1u] & 0xFu) << 4u);
        }
    }
}

// 2. Fused TurboQuant PagedAttention Split-K Stage 1
//    1 block of `head_dim` threads per `(batch, head_q, split)`.
//    Rotates `q` ONCE in shared memory, scores & accumulates V directly in rotated space!
__global__ void synop_tq_paged_attn_splitk_stage1(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_packed,
    const unsigned char* __restrict__ v_packed,
    const float* __restrict__ k_norms,
    const float* __restrict__ v_norms,
    const unsigned char* __restrict__ k_qjl_signs,
    const float* __restrict__ k_qjl_gammas,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    float* __restrict__ partial_o,
    float* __restrict__ partial_lse,
    unsigned long long b,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long head_dim,
    unsigned long long block_size,
    unsigned long long max_blocks,
    unsigned long long num_splits,
    unsigned long long bits_k_u64,
    unsigned long long bits_v_u64,
    unsigned long long enable_qjl_k,
    unsigned long long sliding_window,
    unsigned long long num_sink_tokens,
    unsigned long long scale_bits,
    unsigned long long softcap_bits,
    unsigned long long seed_k,
    unsigned long long seed_qjl
) {
    unsigned long long bid = (unsigned long long)blockIdx.x;
    unsigned long long total = b * h_q * num_splits;
    if (bid >= total) return;
    unsigned int tid = threadIdx.x;
    unsigned int d = (unsigned int)head_dim;
    if (tid >= d) return;

    unsigned long long sp = bid % num_splits;
    unsigned long long bh = bid / num_splits;
    unsigned long long bi = bh / h_q;
    unsigned long long hi = bh % h_q;
    unsigned long long kv_hi = hi / (h_q / h_kv);

    int clen_i = context_lens[bi];
    unsigned long long ctx_len = (clen_i > 0) ? (unsigned long long)clen_i : 0ULL;
    unsigned long long win_start = (sliding_window > 0ULL && ctx_len > sliding_window)
        ? (ctx_len - sliding_window) : 0ULL;
    unsigned long long sink_n = (num_sink_tokens < win_start) ? num_sink_tokens : win_start;
    unsigned long long active = sink_n + ((ctx_len > win_start) ? (ctx_len - win_start) : 0ULL);
    unsigned long long split_size = (active + num_splits - 1ULL) / num_splits;
    unsigned long long v_lo = sp * split_size;
    unsigned long long v_hi = v_lo + split_size;
    if (v_hi > active) v_hi = active;

    if (v_lo >= v_hi) {
        partial_o[bid * head_dim + tid] = 0.0f;
        if (tid == 0u) partial_lse[bid] = -3.402823466e38f;
        return;
    }

    unsigned int bits_k = (unsigned int)bits_k_u64;
    unsigned int bits_v = (unsigned int)bits_v_u64;
    unsigned long long pk = (head_dim * bits_k_u64) >> 3ULL;
    unsigned long long pv = (head_dim * bits_v_u64) >> 3ULL;
    unsigned long long qjl_bytes = head_dim >> 3ULL;
    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);
    float inv_sqrt_d = rsqrtf((float)d);
    float qjl_const = 1.2533141373f * inv_sqrt_d; // sqrt(pi / 2) / sqrt(D)

    __shared__ float s_qrot[512];
    __shared__ float s_qqjl[512];
    __shared__ float s_red[512];

    // Rotate query ONCE into R_k space (and S * R_k space if QJL enabled)
    s_qrot[tid] = q[bh * head_dim + tid] * synop_tq_rademacher_sign(seed_k, tid);
    synop_tq_fwht_block(s_qrot, tid, d);
    float q_rot_val = s_qrot[tid] * inv_sqrt_d;
    float q_qjl_val = 0.0f;
    if (enable_qjl_k != 0ULL) {
        s_qqjl[tid] = q_rot_val * synop_tq_rademacher_sign(seed_qjl, tid);
        synop_tq_fwht_block(s_qqjl, tid, d);
        q_qjl_val = s_qqjl[tid] * inv_sqrt_d;
    }

    float m = -3.402823466e38f;
    float l = 0.0f;
    float acc_v = 0.0f;

    for (unsigned long long v_idx = v_lo; v_idx < v_hi; ++v_idx) {
        unsigned long long t = (v_idx < sink_n) ? v_idx : (win_start + (v_idx - sink_n));
        unsigned long long logical_blk = t / block_size;
        unsigned long long blk_off     = t % block_size;
        int phys_blk = block_tables[bi * max_blocks + logical_blk];
        if (phys_blk < 0) continue;
        unsigned long long slot = (unsigned long long)phys_blk * block_size + blk_off;
        unsigned long long meta_idx = slot * h_kv + kv_hi;

        float rk = k_norms[meta_idx];
        float k_cent = synop_tq_unpack_centroid(k_packed + meta_idx * pk, tid, bits_k);
        float term = q_rot_val * k_cent * (rk * inv_sqrt_d);

        if (enable_qjl_k != 0ULL) {
            unsigned char sb = k_qjl_signs[meta_idx * qjl_bytes + (tid >> 3u)];
            float sgn = (((sb >> (tid & 7u)) & 1u) != 0u) ? 1.0f : -1.0f;
            term += qjl_const * rk * k_qjl_gammas[meta_idx] * q_qjl_val * sgn;
        }
        s_red[tid] = term;
        float dot = synop_tq_block_sum(s_red, tid, d);

        float sc = dot * scale;
        if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
        float m_new = fmaxf(m, sc);
        float alpha = (m > -1e37f) ? expf(m - m_new) : 0.0f;
        float p = expf(sc - m_new);
        l = l * alpha + p;
        m = m_new;

        float v_cent = synop_tq_unpack_centroid(v_packed + meta_idx * pv, tid, bits_v);
        acc_v = acc_v * alpha + (p * v_norms[meta_idx] * inv_sqrt_d) * v_cent;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    partial_o[bid * head_dim + tid] = acc_v * inv_l;
    if (tid == 0u) {
        partial_lse[bid] = (l > 0.0f) ? (m + logf(l)) : -3.402823466e38f;
    }
}

// 3. Fused TurboQuant PagedAttention Split-K Stage 2 Reduce + ONE Inverse WHT Rotation `R_v^T`!
//    1 block of `head_dim` threads per `(batch, head_q)`.
__global__ void synop_tq_paged_attn_splitk_reduce(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    float* __restrict__ out,
    float* __restrict__ lse_out,
    unsigned long long bh_total,
    unsigned long long num_splits,
    unsigned long long head_dim,
    unsigned long long seed_v
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= bh_total) return;
    unsigned int tid = threadIdx.x;
    unsigned int d = (unsigned int)head_dim;
    if (tid >= d) return;

    float m_tot = -3.402823466e38f;
    for (unsigned long long sp = 0; sp < num_splits; ++sp) {
        float ls = partial_lse[bh * num_splits + sp];
        if (ls > m_tot) m_tot = ls;
    }
    if (m_tot <= -1e37f) {
        out[bh * head_dim + tid] = 0.0f;
        if (tid == 0u) lse_out[bh] = -3.402823466e38f;
        return;
    }

    float sum_w = 0.0f;
    float acc = 0.0f;
    for (unsigned long long sp = 0; sp < num_splits; ++sp) {
        float ls = partial_lse[bh * num_splits + sp];
        if (ls <= -1e37f) continue;
        float w = expf(ls - m_tot);
        sum_w += w;
        acc += w * partial_o[(bh * num_splits + sp) * head_dim + tid];
    }

    __shared__ float s_out[512];
    s_out[tid] = acc / fmaxf(sum_w, 1e-30f);
    // ONE single inverse rotation R_v^T = D_sign * (1/sqrt(D)) * H_D
    synop_tq_fwht_block(s_out, tid, d);
    float inv_sqrt_d = rsqrtf((float)d);
    out[bh * head_dim + tid] = s_out[tid] * inv_sqrt_d * synop_tq_rademacher_sign(seed_v, tid);
    if (tid == 0u) {
        lse_out[bh] = m_tot + logf(fmaxf(sum_w, 1e-30f));
    }
}

// 4. Diagnostic GPU-native TurboQuant slot dequantization (1 block of `head_dim` threads per `(tok, kv_head)`)
__global__ void synop_tq_dequantize_slots(
    const int* __restrict__ slot_mapping,
    const unsigned char* __restrict__ k_packed,
    const unsigned char* __restrict__ v_packed,
    const float* __restrict__ k_norms,
    const float* __restrict__ v_norms,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    unsigned long long num_tokens,
    unsigned long long h_kv,
    unsigned long long head_dim,
    unsigned long long max_slots,
    unsigned long long bits_k_u64,
    unsigned long long bits_v_u64,
    unsigned long long seed_k,
    unsigned long long seed_v
) {
    unsigned long long th = (unsigned long long)blockIdx.x;
    if (th >= num_tokens * h_kv) return;
    unsigned int tid = threadIdx.x;
    unsigned int d = (unsigned int)head_dim;
    if (tid >= d) return;

    unsigned long long tok = th / h_kv;
    unsigned long long hi  = th % h_kv;
    int slot = slot_mapping[tok];
    if (slot < 0 || (unsigned long long)slot >= max_slots) return;

    unsigned long long meta_idx = (unsigned long long)slot * h_kv + hi;
    unsigned long long dst_off  = th * head_dim;
    unsigned long long pk = (head_dim * bits_k_u64) >> 3ULL;
    unsigned long long pv = (head_dim * bits_v_u64) >> 3ULL;
    float inv_sqrt_d = rsqrtf((float)d);

    __shared__ float s_buf[512];
    s_buf[tid] = synop_tq_unpack_centroid(k_packed + meta_idx * pk, tid, (unsigned int)bits_k_u64) * (k_norms[meta_idx] * inv_sqrt_d);
    synop_tq_fwht_block(s_buf, tid, d);
    k_out[dst_off + tid] = s_buf[tid] * inv_sqrt_d * synop_tq_rademacher_sign(seed_k, tid);

    __syncthreads();
    s_buf[tid] = synop_tq_unpack_centroid(v_packed + meta_idx * pv, tid, (unsigned int)bits_v_u64) * (v_norms[meta_idx] * inv_sqrt_d);
    synop_tq_fwht_block(s_buf, tid, d);
    v_out[dst_off + tid] = s_buf[tid] * inv_sqrt_d * synop_tq_rademacher_sign(seed_v, tid);
}

// 5. Decoupled Zero-Inverse-Rotation TurboQuant FlashAttention (1 block of `head_dim` threads per `(b, s_q, h_q)`).
//    Streams directly over contiguous packed KV `[B * S_kv, H_kv, P]` with ZERO page-table indirection.
__global__ void synop_tq_flash_attn_fwd(
    const float* __restrict__ q,
    const unsigned char* __restrict__ k_packed,
    const unsigned char* __restrict__ v_packed,
    const float* __restrict__ k_norms,
    const float* __restrict__ v_norms,
    const unsigned char* __restrict__ k_qjl_signs,
    const float* __restrict__ k_qjl_gammas,
    float* __restrict__ out,
    float* __restrict__ lse_out,
    unsigned long long b,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long head_dim,
    unsigned long long bits_k_u64,
    unsigned long long bits_v_u64,
    unsigned long long enable_qjl_k,
    unsigned long long is_causal,
    unsigned long long scale_bits,
    unsigned long long sliding_window,
    unsigned long long softcap_bits,
    unsigned long long seed_k,
    unsigned long long seed_v,
    unsigned long long seed_qjl
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    unsigned long long total_rows = b * s_q * h_q;
    if (row >= total_rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int d = (unsigned int)head_dim;
    if (tid >= d) return;

    unsigned long long hi = row % h_q;
    unsigned long long bs = row / h_q;
    unsigned long long qi = bs % s_q;
    unsigned long long bi = bs / s_q;
    unsigned long long kv_hi = hi / (h_q / h_kv);
    unsigned long long offset_causal = (s_kv > s_q) ? (s_kv - s_q) : 0ULL;
    unsigned long long t_end = (is_causal != 0ULL) ? (offset_causal + qi + 1ULL) : s_kv;
    if (t_end > s_kv) t_end = s_kv;
    unsigned long long t_start = (sliding_window > 0ULL && t_end > sliding_window) ? (t_end - sliding_window) : 0ULL;

    if (t_end <= t_start) {
        out[row * head_dim + tid] = 0.0f;
        if (tid == 0u) lse_out[row] = -3.402823466e38f;
        return;
    }

    unsigned int bits_k = (unsigned int)bits_k_u64;
    unsigned int bits_v = (unsigned int)bits_v_u64;
    unsigned long long pk = (head_dim * bits_k_u64) >> 3ULL;
    unsigned long long pv = (head_dim * bits_v_u64) >> 3ULL;
    unsigned long long qjl_bytes = head_dim >> 3ULL;
    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);
    float inv_sqrt_d = rsqrtf((float)d);
    float qjl_const = 1.2533141373f * inv_sqrt_d;

    __shared__ float s_qrot[512];
    __shared__ float s_qqjl[512];
    __shared__ float s_red[512];

    s_qrot[tid] = q[row * head_dim + tid] * synop_tq_rademacher_sign(seed_k, tid);
    synop_tq_fwht_block(s_qrot, tid, d);
    float q_rot_val = s_qrot[tid] * inv_sqrt_d;
    float q_qjl_val = 0.0f;
    if (enable_qjl_k != 0ULL) {
        s_qqjl[tid] = q_rot_val * synop_tq_rademacher_sign(seed_qjl, tid);
        synop_tq_fwht_block(s_qqjl, tid, d);
        q_qjl_val = s_qqjl[tid] * inv_sqrt_d;
    }

    float m = -3.402823466e38f;
    float l = 0.0f;
    float acc_v = 0.0f;

    for (unsigned long long t = t_start; t < t_end; ++t) {
        unsigned long long meta_idx = (bi * s_kv + t) * h_kv + kv_hi;
        float rk = k_norms[meta_idx];
        float k_cent = synop_tq_unpack_centroid(k_packed + meta_idx * pk, tid, bits_k);
        float term = q_rot_val * k_cent * (rk * inv_sqrt_d);
        if (enable_qjl_k != 0ULL) {
            unsigned char sb = k_qjl_signs[meta_idx * qjl_bytes + (tid >> 3u)];
            float sgn = (((sb >> (tid & 7u)) & 1u) != 0u) ? 1.0f : -1.0f;
            term += qjl_const * rk * k_qjl_gammas[meta_idx] * q_qjl_val * sgn;
        }
        s_red[tid] = term;
        float dot = synop_tq_block_sum(s_red, tid, d);
        float sc = dot * scale;
        if (softcap > 0.0f) {
            sc = tanhf(sc / softcap) * softcap;
        }
        float m_new = fmaxf(m, sc);
        float alpha = (m > -1e37f) ? expf(m - m_new) : 0.0f;
        float p = expf(sc - m_new);
        l = l * alpha + p;
        m = m_new;
        float v_cent = synop_tq_unpack_centroid(v_packed + meta_idx * pv, tid, bits_v);
        acc_v = acc_v * alpha + (p * v_norms[meta_idx] * inv_sqrt_d) * v_cent;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    // Reuse s_qrot for ONE inverse WHT rotation R_v^T
    s_qrot[tid] = acc_v * inv_l;
    synop_tq_fwht_block(s_qrot, tid, d);
    out[row * head_dim + tid] = s_qrot[tid] * inv_sqrt_d * synop_tq_rademacher_sign(seed_v, tid);
    if (tid == 0u) {
        lse_out[row] = (l > 0.0f) ? (m + logf(l)) : -3.402823466e38f;
    }
}

} // extern "C"
