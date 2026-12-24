// Fused Mixture-of-Experts (MoE) & Sparse Attention (DeepSeek NSA, Dilated Sparse) CUDA Kernels.
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1. Fused MoE Top-K Router (Supports Softmax & DeepSeek-V3 Sigmoid + Aux-Loss-Free Router Bias!)
// Shapes:
//   logits: [N, E], router_bias: [E] (F32, optional)
//   out_weights: [N, K] (F32), out_ids: [N, K] (I32)
// Grid: (N), Block: 32 — 1 warp per token, supports E <= 256 in registers!
__global__ void synop_moe_topk_router(
    const void* __restrict__ logits,
    const float* __restrict__ router_bias,
    float* __restrict__ out_weights,
    int* __restrict__ out_ids,
    unsigned long long N,
    unsigned long long E,
    unsigned long long K,
    unsigned long long use_sigmoid,
    unsigned long long norm_weights,
    unsigned long long has_bias,
    unsigned long long dt_u64
) {
    unsigned long long tok = (unsigned long long)blockIdx.x;
    if (tok >= N) return;
    unsigned int lane = threadIdx.x;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned int e_dim = (unsigned int)E;
    unsigned int k_dim = (unsigned int)K;

    float vals[8];
    float sel_vals[8];
    float lmax = -3.402823466e+38f;
    unsigned long long row_off = tok * E;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int ei = lane + (unsigned int)(i * 32);
        if (ei < e_dim) {
            float v = synop_load_typed(logits, row_off + ei, dt);
            vals[i] = v;
            lmax = fmaxf(lmax, v);
        } else {
            vals[i] = -3.402823466e+38f;
        }
    }

    if (use_sigmoid) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int ei = lane + (unsigned int)(i * 32);
            if (ei < e_dim) {
                float p = 1.0f / (1.0f + __expf(-vals[i]));
                vals[i] = p;
                sel_vals[i] = has_bias ? (p + router_bias[ei]) : p;
            } else {
                vals[i] = 0.0f;
                sel_vals[i] = -3.402823466e+38f;
            }
        }
    } else {
        float rmax = warp_reduce_max(lmax);
        rmax = __shfl_sync(0xFFFFFFFFu, rmax, 0);
        float lsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int ei = lane + (unsigned int)(i * 32);
            if (ei < e_dim) {
                float e = __expf(vals[i] - rmax);
                vals[i] = e;
                lsum += e;
            } else {
                vals[i] = 0.0f;
            }
        }
        float rsum = warp_reduce_sum(lsum);
        rsum = __shfl_sync(0xFFFFFFFFu, rsum, 0);
        float inv = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int ei = lane + (unsigned int)(i * 32);
            if (ei < e_dim) {
                float p = vals[i] * inv;
                vals[i] = p;
                sel_vals[i] = has_bias ? (p + router_bias[ei]) : p;
            } else {
                sel_vals[i] = -3.402823466e+38f;
            }
        }
    }

    // Iterative warp-max Top-K extraction (K is typically 1..8)
    float w_sum = 0.0f;
    float chosen_w[16];
    int chosen_id[16];
    for (unsigned int ki = 0u; ki < k_dim; ++ki) {
        float best_s = -3.402823466e+38f;
        float best_w = 0.0f;
        int best_id = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int ei = lane + (unsigned int)(i * 32);
            if (ei < e_dim && sel_vals[i] > best_s) {
                best_s = sel_vals[i];
                best_w = vals[i];
                best_id = (int)ei;
            }
        }
        // Warp-wide argmax
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            float ow = __shfl_xor_sync(0xFFFFFFFFu, best_w, off);
            int oid  = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            if (os > best_s || (os == best_s && oid >= 0 && (best_id < 0 || oid < best_id))) {
                best_s = os;
                best_w = ow;
                best_id = oid;
            }
        }
        if (lane == 0u) {
            chosen_w[ki] = best_w;
            chosen_id[ki] = best_id;
            w_sum += best_w;
        }
        // Mask out chosen expert so next iteration picks the next largest
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int ei = lane + (unsigned int)(i * 32);
            if ((int)ei == best_id) sel_vals[i] = -3.402823466e+38f;
        }
    }

    if (lane == 0u) {
        float inv_w = (norm_weights && w_sum > 1e-12f) ? (1.0f / w_sum) : 1.0f;
        for (unsigned int ki = 0u; ki < k_dim; ++ki) {
            out_weights[tok * K + ki] = chosen_w[ki] * inv_w;
            out_ids[tok * K + ki] = chosen_id[ki];
        }
    }
}

// 2. MoE Token Scatter (permutes x[tok, d] -> x_perm[slot, d] for grouped expert GEMM)
__global__ void synop_moe_scatter_tokens(
    const void* __restrict__ x,
    const int* __restrict__ slot_to_tok,
    void* __restrict__ x_perm,
    unsigned long long total_slots,
    unsigned long long D,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= total_slots * D) return;
    unsigned long long slot = idx / D;
    unsigned long long d    = idx % D;
    unsigned int dt = (unsigned int)dt_u64;
    int tok = slot_to_tok[slot];
    float v = synop_load_typed(x, (unsigned long long)tok * D + d, dt);
    synop_store_typed(x_perm, idx, v, dt);
}

// 3. MoE Fused SwiGLU (typed F32/BF16/F16): out[i] = silu(gate[i]) * up[i]
__global__ void synop_moe_swiglu_typed(
    const void* __restrict__ gate,
    const void* __restrict__ up,
    void* __restrict__ out,
    unsigned long long n_elems,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= n_elems) return;
    unsigned int dt = (unsigned int)dt_u64;
    float g = synop_load_typed(gate, idx, dt);
    float u = synop_load_typed(up, idx, dt);
    float silu_g = g / (1.0f + __expf(-g));
    synop_store_typed(out, idx, silu_g * u, dt);
}

// 4. MoE Deterministic Weighted Combine (Zero atomics!):
//    out[tok, d] = sum_{k=0}^{K-1} topk_weights[tok, k] * y_perm[tok_k_to_slot[tok, k], d]
__global__ void synop_moe_combine_weighted(
    const void* __restrict__ y_perm,
    const float* __restrict__ topk_weights,
    const int* __restrict__ tok_k_to_slot,
    void* __restrict__ out,
    unsigned long long N,
    unsigned long long K,
    unsigned long long D,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= N * D) return;
    unsigned long long tok = idx / D;
    unsigned long long d   = idx % D;
    unsigned int dt = (unsigned int)dt_u64;
    float acc = 0.0f;
    for (unsigned long long ki = 0ULL; ki < K; ++ki) {
        int slot = tok_k_to_slot[tok * K + ki];
        float w  = topk_weights[tok * K + ki];
        float yv = synop_load_typed(y_perm, (unsigned long long)slot * D + d, dt);
        acc = fmaf(w, yv, acc);
    }
    synop_store_typed(out, idx, acc, dt);
}

// 5. DeepSeek NSA: Compression-Guided Top-N Block Selection
//    Computes causal block importance from compressed scores S_cmp [B, H, S_q, N_blk]
//    and selects top_n block indices [B, H, S_q, top_n] per query row.
// Grid: (B * H * S_q), Block: 32 (supports N_blk <= 256)
__global__ void synop_nsa_select_topk_blocks(
    const void* __restrict__ s_cmp,
    int* __restrict__ sel_blocks,
    unsigned long long total_rows,
    unsigned long long S_q,
    unsigned long long N_blk,
    unsigned long long block_size,
    unsigned long long top_n,
    unsigned long long dt_u64
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= total_rows) return;
    unsigned long long qi = row % S_q;
    unsigned int lane = threadIdx.x;
    unsigned int dt = (unsigned int)dt_u64;
    unsigned int nb = (unsigned int)N_blk;
    unsigned long long max_valid_blk = qi / block_size;

    float scores[8];
    unsigned long long base = row * N_blk;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int bi = lane + (unsigned int)(i * 32);
        if (bi < nb && (unsigned long long)bi <= max_valid_blk) {
            scores[i] = synop_load_typed(s_cmp, base + bi, dt);
        } else {
            scores[i] = -3.402823466e+38f;
        }
    }

    for (unsigned long long ki = 0ULL; ki < top_n; ++ki) {
        float best_s = -3.402823466e+38f;
        int best_id = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int bi = lane + (unsigned int)(i * 32);
            if (bi < nb && scores[i] > best_s) {
                best_s = scores[i];
                best_id = (int)bi;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            int oid  = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            if (os > best_s || (os == best_s && oid >= 0 && (best_id < 0 || oid < best_id))) {
                best_s = os;
                best_id = oid;
            }
        }
        if (lane == 0u) {
            sel_blocks[row * top_n + ki] = best_id;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int bi = lane + (unsigned int)(i * 32);
            if ((int)bi == best_id) scores[i] = -3.402823466e+38f;
        }
    }
}

// 6. DeepSeek NSA: Fine-Grained Selected-Blocks Online Softmax Attention
//    Attends ONLY over tokens in `sel_blocks[bh, qi, 0..top_n]` (each block has `block_size` tokens).
// Grid: (B * H, ceil(S_q / 4)), Block: (32, 4) — 1 warp per query token, D <= 128 in registers!
__global__ void synop_nsa_selected_attn_fwd(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    const int* __restrict__ sel_blocks,
    void* __restrict__ O_slc,
    unsigned long long bh_total,
    unsigned long long S_q,
    unsigned long long S_kv,
    unsigned long long D,
    unsigned long long block_size,
    unsigned long long top_n,
    unsigned long long scale_bits,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= bh_total) return;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned long long qi = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    if (qi >= S_q) return;

    unsigned int dt = (unsigned int)dt_u64;
    unsigned int d_dim = (unsigned int)D;
    float scale = __uint_as_float((unsigned int)scale_bits);

    float qv[4], acc[4];
    unsigned long long q_off = (bh * S_q + qi) * D;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        qv[e] = (di < d_dim) ? synop_load_typed(Q, q_off + di, dt) : 0.0f;
        acc[e] = 0.0f;
    }

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;
    unsigned long long row_idx = bh * S_q + qi;
    unsigned long long kv_base = bh * S_kv * D;

    for (unsigned long long bi = 0ULL; bi < top_n; ++bi) {
        int blk_id = sel_blocks[row_idx * top_n + bi];
        if (blk_id < 0) continue;
        unsigned long long k_start = (unsigned long long)blk_id * block_size;
        unsigned long long k_end = k_start + block_size;
        if (k_end > qi + 1ULL) k_end = qi + 1ULL;
        if (k_end > S_kv) k_end = S_kv;

        for (unsigned long long ki = k_start; ki < k_end; ++ki) {
            unsigned long long k_off = kv_base + ki * D;
            float dot = 0.0f;
            float vv[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned int di = lane + (unsigned int)(e * 32);
                if (di < d_dim) {
                    dot = fmaf(qv[e], synop_load_typed(K, k_off + di, dt), dot);
                    vv[e] = synop_load_typed(V, k_off + di, dt);
                } else {
                    vv[e] = 0.0f;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            float sc = dot * scale;
            float m_new = fmaxf(m_i, sc);
            float am = __expf(m_i - m_new);
            float pv = __expf(sc - m_new);
            l_i = l_i * am + pv;
            m_i = m_new;
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[e] = fmaf(pv, vv[e], acc[e] * am);
        }
    }

    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        if (di < d_dim) synop_store_typed(O_slc, q_off + di, acc[e] * inv, dt);
    }
}

// 7. DeepSeek NSA: Fused 3-Branch Gated Combine:
//    O[bh, q, d] = g_cmp * O_cmp + g_slc * O_slc + g_win * O_win
//    branch_gates: [B, H, S_q, 3]
__global__ void synop_nsa_gate_combine(
    const void* __restrict__ o_cmp,
    const void* __restrict__ o_slc,
    const void* __restrict__ o_win,
    const void* __restrict__ gates,
    void* __restrict__ out,
    unsigned long long total_rows,
    unsigned long long D,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= total_rows * D) return;
    unsigned long long row = idx / D;
    unsigned int dt = (unsigned int)dt_u64;
    float g0 = synop_load_typed(gates, row * 3ULL + 0ULL, dt);
    float g1 = synop_load_typed(gates, row * 3ULL + 1ULL, dt);
    float g2 = synop_load_typed(gates, row * 3ULL + 2ULL, dt);
    float v = g0 * synop_load_typed(o_cmp, idx, dt)
            + g1 * synop_load_typed(o_slc, idx, dt)
            + g2 * synop_load_typed(o_win, idx, dt);
    synop_store_typed(out, idx, v, dt);
}

// 8. Dilated / Strided Sparse Attention (LongNet-style): attends only at ki % dilation == 0
// Grid: (B * H, ceil(S_q / 4)), Block: (32, 4), D <= 128
__global__ void synop_dilated_sparse_attn_fwd(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    void* __restrict__ O,
    unsigned long long bh_total,
    unsigned long long S_q,
    unsigned long long S_kv,
    unsigned long long D,
    unsigned long long dilation,
    unsigned long long is_causal,
    unsigned long long scale_bits,
    unsigned long long dt_u64
) {
    unsigned long long bh = (unsigned long long)blockIdx.x;
    if (bh >= bh_total) return;
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned long long qi = (unsigned long long)blockIdx.y * 4ULL + (unsigned long long)wid;
    if (qi >= S_q) return;

    unsigned int dt = (unsigned int)dt_u64;
    unsigned int d_dim = (unsigned int)D;
    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned long long q_off = (bh * S_q + qi) * D;

    float qv[4], acc[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        qv[e] = (di < d_dim) ? synop_load_typed(Q, q_off + di, dt) : 0.0f;
        acc[e] = 0.0f;
    }

    unsigned long long kv_lim = is_causal ? ((qi + 1ULL < S_kv) ? (qi + 1ULL) : S_kv) : S_kv;
    unsigned long long kv_base = bh * S_kv * D;
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    for (unsigned long long ki = 0ULL; ki < kv_lim; ki += dilation) {
        unsigned long long k_off = kv_base + ki * D;
        float dot = 0.0f;
        float vv[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            unsigned int di = lane + (unsigned int)(e * 32);
            if (di < d_dim) {
                dot = fmaf(qv[e], synop_load_typed(K, k_off + di, dt), dot);
                vv[e] = synop_load_typed(V, k_off + di, dt);
            } else {
                vv[e] = 0.0f;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float sc = dot * scale;
        float m_new = fmaxf(m_i, sc);
        float am = __expf(m_i - m_new);
        float pv = __expf(sc - m_new);
        l_i = l_i * am + pv;
        m_i = m_new;
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = fmaf(pv, vv[e], acc[e] * am);
    }
    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        unsigned int di = lane + (unsigned int)(e * 32);
        if (di < d_dim) synop_store_typed(O, q_off + di, acc[e] * inv, dt);
    }
}

// 9. Sequence-Axis Block Mean Compressor for DeepSeek-V4 HCA & CSA:
//    in [BH, S, D] -> out [BH, ceil(S / R), D]
__global__ void synop_seq_compress_mean(
    const void* __restrict__ src,
    void* __restrict__ dst,
    unsigned long long bh_total,
    unsigned long long S,
    unsigned long long D,
    unsigned long long R,
    unsigned long long S_cmp,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    unsigned long long total = bh_total * S_cmp * D;
    if (idx >= total) return;
    unsigned long long d = idx % D;
    unsigned long long tmp = idx / D;
    unsigned long long c = tmp % S_cmp;
    unsigned long long bh = tmp / S_cmp;
    unsigned int dt = (unsigned int)dt_u64;

    unsigned long long s0 = c * R;
    unsigned long long s1 = s0 + R;
    if (s1 > S) s1 = S;
    float sum = 0.0f;
    unsigned long long base = bh * S * D;
    for (unsigned long long s = s0; s < s1; ++s) {
        sum += synop_load_typed(src, base + s * D + d, dt);
    }
    float inv = (s1 > s0) ? (1.0f / (float)(s1 - s0)) : 0.0f;
    synop_store_typed(dst, idx, sum * inv, dt);
}

// 10. DeepSeek-V4 CSA In-Place Causal Top-K Softmax over Compressed Scores S_csa [BH*S_q, S_cmp]:
//     Keeps only the top-K causal compressed blocks per query row (zeros all others), then softmaxes!
// Grid: (BH * S_q), Block: 256
__global__ void synop_csa_topk_softmax_inplace(
    void* __restrict__ S_inout,
    unsigned long long total_rows,
    unsigned long long S_q,
    unsigned long long S_cmp,
    unsigned long long R,
    unsigned long long top_k,
    unsigned long long scale_bits,
    unsigned long long dt_u64
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= total_rows) return;
    unsigned long long qi = row % S_q;
    unsigned long long valid = (qi / R) + 1ULL;
    if (valid > S_cmp) valid = S_cmp;
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int dt = (unsigned int)dt_u64;
    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned long long base = row * S_cmp;

    __shared__ float sm_scores[512];
    __shared__ float sm_red[8];

    // Load & scale valid compressed scores into SMEM (supports S_cmp <= 512)
    float lmax = -3.402823466e+38f;
    for (unsigned long long j = tid; j < S_cmp; j += 256ULL) {
        float v = (j < valid) ? (synop_load_typed(S_inout, base + j, dt) * scale) : -3.402823466e+38f;
        if (j < 512ULL) sm_scores[j] = v;
        lmax = fmaxf(lmax, v);
    }
    __syncthreads();

    // Find top-K threshold if top_k < valid (fast threshold estimation via iterative max on warp 0 or full if small)
    if (top_k < valid && S_cmp <= 512ULL) {
        // Mark selected entries in-place: negate/keep selected, zero others via simple K-pass argmax
        __shared__ unsigned char keep_mask[512];
        for (unsigned long long j = tid; j < S_cmp; j += 256ULL) keep_mask[j] = 0u;
        __syncthreads();

        for (unsigned long long ki = 0ULL; ki < top_k; ++ki) {
            float best_v = -3.402823466e+38f;
            int best_j = -1;
            for (unsigned long long j = tid; j < valid; j += 256ULL) {
                if (!keep_mask[j] && sm_scores[j] > best_v) {
                    best_v = sm_scores[j];
                    best_j = (int)j;
                }
            }
            // Warp reduce
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                int oj   = __shfl_xor_sync(0xFFFFFFFFu, best_j, off);
                if (ov > best_v || (ov == best_v && oj >= 0 && (best_j < 0 || oj < best_j))) {
                    best_v = ov; best_j = oj;
                }
            }
            __shared__ float w_best_v[8];
            __shared__ int w_best_j[8];
            if (lane == 0u) { w_best_v[wid] = best_v; w_best_j[wid] = best_j; }
            __syncthreads();
            if (tid == 0u) {
                float bv = -3.402823466e+38f;
                int bj = -1;
                for (int w = 0; w < 8; ++w) {
                    if (w_best_v[w] > bv || (w_best_v[w] == bv && w_best_j[w] >= 0 && (bj < 0 || w_best_j[w] < bj))) {
                        bv = w_best_v[w]; bj = w_best_j[w];
                    }
                }
                if (bj >= 0) keep_mask[bj] = 1u;
            }
            __syncthreads();
        }
        for (unsigned long long j = tid; j < S_cmp; j += 256ULL) {
            if (!keep_mask[j]) sm_scores[j] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    // Softmax over kept entries
    lmax = -3.402823466e+38f;
    for (unsigned long long j = tid; j < S_cmp; j += 256ULL) {
        if (j < 512ULL) lmax = fmaxf(lmax, sm_scores[j]);
    }
    lmax = warp_reduce_max(lmax);
    if (lane == 0u) sm_red[wid] = lmax;
    __syncthreads();
    if (wid == 0u) {
        float m = (lane < 8u) ? sm_red[lane] : -3.402823466e+38f;
        m = warp_reduce_max(m);
        if (lane == 0u) sm_red[0] = m;
    }
    __syncthreads();
    float rmax = sm_red[0];

    float lsum = 0.0f;
    for (unsigned long long j = tid; j < S_cmp; j += 256ULL) {
        float e = (j < 512ULL && sm_scores[j] > -3.0e+38f) ? __expf(sm_scores[j] - rmax) : 0.0f;
        if (j < 512ULL) sm_scores[j] = e;
        lsum += e;
    }
    lsum = warp_reduce_sum(lsum);
    if (lane == 0u) sm_red[wid] = lsum;
    __syncthreads();
    if (wid == 0u) {
        float s = (lane < 8u) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0u) sm_red[0] = s;
    }
    __syncthreads();
    float inv = (sm_red[0] > 0.0f) ? (1.0f / sm_red[0]) : 0.0f;
    for (unsigned long long j = tid; j < S_cmp; j += 256ULL) {
        float p = (j < 512ULL) ? (sm_scores[j] * inv) : 0.0f;
        synop_store_typed(S_inout, base + j, p, dt);
    }
}

// 11. Two-branch linear blend: out = (1 - w_local) * a + w_local * b
__global__ void synop_blend2_typed(
    const void* __restrict__ a,
    const void* __restrict__ b,
    void* __restrict__ out,
    unsigned long long n_elems,
    unsigned long long w_local_bits,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= n_elems) return;
    unsigned int dt = (unsigned int)dt_u64;
    float wl = __uint_as_float((unsigned int)w_local_bits);
    float wg = 1.0f - wl;
    float v = wg * synop_load_typed(a, idx, dt) + wl * synop_load_typed(b, idx, dt);
    synop_store_typed(out, idx, v, dt);
}

// 12. Strided KV compact gather for Tensor Core Dilated Sparse Attention:
//     dst[bh, j, d] = src[bh, j * dilation, d]
__global__ void synop_gather_strided_kv(
    const void* __restrict__ src,
    void* __restrict__ dst,
    unsigned long long bh_total,
    unsigned long long S_kv,
    unsigned long long S_sub,
    unsigned long long D,
    unsigned long long dilation,
    unsigned long long dt_u64
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (idx >= bh_total * S_sub * D) return;
    unsigned long long d = idx % D;
    unsigned long long tmp = idx / D;
    unsigned long long j = tmp % S_sub;
    unsigned long long bh = tmp / S_sub;
    unsigned int dt = (unsigned int)dt_u64;
    float v = synop_load_typed(src, (bh * S_kv + j * dilation) * D + d, dt);
    synop_store_typed(dst, idx, v, dt);
}

// 13. In-place dilated causal softmax: keeps j where j * dilation <= qi
__global__ void synop_dilated_causal_softmax_inplace(
    void* __restrict__ S_inout,
    unsigned long long total_rows,
    unsigned long long S_q,
    unsigned long long S_sub,
    unsigned long long dilation,
    unsigned long long is_causal,
    unsigned long long scale_bits,
    unsigned long long dt_u64
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= total_rows) return;
    unsigned long long qi = row % S_q;
    unsigned long long valid = is_causal ? ((qi / dilation) + 1ULL) : S_sub;
    if (valid > S_sub) valid = S_sub;
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int dt = (unsigned int)dt_u64;
    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned long long base = row * S_sub;

    __shared__ float sm[8];
    float vals[8];
    int cnt = 0;
    float lmax = -3.402823466e+38f;
    for (unsigned long long j = tid; j < valid; j += 256ULL) {
        float v = synop_load_typed(S_inout, base + j, dt) * scale;
        if (cnt < 8) vals[cnt++] = v;
        lmax = fmaxf(lmax, v);
    }
    lmax = warp_reduce_max(lmax);
    if (lane == 0u) sm[wid] = lmax;
    __syncthreads();
    if (wid == 0u) {
        float m = (lane < 8u) ? sm[lane] : -3.402823466e+38f;
        m = warp_reduce_max(m);
        if (lane == 0u) sm[0] = m;
    }
    __syncthreads();
    float rmax = sm[0];
    float lsum = 0.0f;
    for (int i = 0; i < cnt; ++i) {
        float e = __expf(vals[i] - rmax);
        vals[i] = e;
        lsum += e;
    }
    lsum = warp_reduce_sum(lsum);
    if (lane == 0u) sm[wid] = lsum;
    __syncthreads();
    if (wid == 0u) {
        float s = (lane < 8u) ? sm[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0u) sm[0] = s;
    }
    __syncthreads();
    float inv = (sm[0] > 0.0f) ? (1.0f / sm[0]) : 0.0f;
    int idx = 0;
    for (unsigned long long j = tid; j < S_sub; j += 256ULL) {
        float p = (j < valid && idx < cnt) ? (vals[idx++] * inv) : 0.0f;
        synop_store_typed(S_inout, base + j, p, dt);
    }
}

} // extern "C"
