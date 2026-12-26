extern "C" {

// 0a. Zero-fill F32 buffer
__global__ void synop_kv_zero_f32(
    float* __restrict__ dst,
    unsigned long long n
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = 0.0f;
    }
}

// 0b. Clamp F32 buffer to [0.0, 1.0]
__global__ void synop_kv_clamp_01_f32(
    float* __restrict__ dst,
    unsigned long long n
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = dst[idx];
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        dst[idx] = v;
    }
}

// 1. Observation-window causal attention importance scores
//    q: [S, H_q, D], k: [S, H_kv, D] -> out: [H_kv, S] (pre-zeroed)
//    1 block (256 threads) per (h_q_idx, w_idx) in [0..H_q) x [0..W_obs).
__global__ void synop_obs_window_attn_scores(
    const float* __restrict__ q,
    const float* __restrict__ k,
    float* __restrict__ out,
    unsigned long long s_len,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long d_dim,
    unsigned long long w_obs,
    unsigned long long scale_bits,
    unsigned long long softcap_bits
) {
    unsigned long long bid = (unsigned long long)blockIdx.x;
    if (bid >= h_q * w_obs) return;

    unsigned int tid = threadIdx.x;
    unsigned long long hq_idx = bid / w_obs;
    unsigned long long w_idx = bid % w_obs;
    unsigned long long group = h_q / h_kv;
    unsigned long long hkv_idx = hq_idx / group;
    unsigned long long tq = (s_len - w_obs) + w_idx;
    unsigned long long q_off = (tq * h_q + hq_idx) * d_dim;

    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);

    __shared__ float s_q[512];
    if (d_dim <= 512ULL) {
        for (unsigned long long d = (unsigned long long)tid; d < d_dim; d += (unsigned long long)blockDim.x) {
            s_q[d] = q[q_off + d];
        }
        __syncthreads();
    }

    // Pass 1: exact online (max, sum_exp) reduction over causal keys 0..=tq
    float local_m = 0.0f;
    float local_l = 0.0f;
    for (unsigned long long tk = (unsigned long long)tid; tk <= tq; tk += (unsigned long long)blockDim.x) {
        unsigned long long k_off = (tk * h_kv + hkv_idx) * d_dim;
        float dot = 0.0f;
        if (d_dim <= 512ULL) {
            for (unsigned long long d = 0; d < d_dim; ++d) {
                dot = fmaf(s_q[d], k[k_off + d], dot);
            }
        } else {
            for (unsigned long long d = 0; d < d_dim; ++d) {
                dot = fmaf(q[q_off + d], k[k_off + d], dot);
            }
        }
        float sc = dot * scale;
        if (softcap > 0.0f) {
            sc = softcap * tanhf(sc / softcap);
        }
        if (local_l == 0.0f) {
            local_m = sc;
            local_l = 1.0f;
        } else {
            float m_new = fmaxf(local_m, sc);
            local_l = local_l * expf(local_m - m_new) + expf(sc - m_new);
            local_m = m_new;
        }
    }

    __shared__ float sm_m[256];
    __shared__ float sm_l[256];
    sm_m[tid] = local_m;
    sm_l[tid] = local_l;
    __syncthreads();

    for (unsigned int stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ma = sm_m[tid];
            float la = sm_l[tid];
            float mb = sm_m[tid + stride];
            float lb = sm_l[tid + stride];
            if (la == 0.0f) {
                sm_m[tid] = mb;
                sm_l[tid] = lb;
            } else if (lb > 0.0f) {
                float mm = fmaxf(ma, mb);
                sm_m[tid] = mm;
                sm_l[tid] = la * expf(ma - mm) + lb * expf(mb - mm);
            }
        }
        __syncthreads();
    }

    float row_m = sm_m[0];
    float row_l = sm_l[0];
    if (row_l <= 0.0f) return;

    // Pass 2: accumulate normalized attention probabilities into out[hkv_idx, tk]
    float inv_denom = 1.0f / (row_l * (float)(w_obs * group));
    unsigned long long out_row_off = hkv_idx * s_len;
    for (unsigned long long tk = (unsigned long long)tid; tk <= tq; tk += (unsigned long long)blockDim.x) {
        unsigned long long k_off = (tk * h_kv + hkv_idx) * d_dim;
        float dot = 0.0f;
        if (d_dim <= 512ULL) {
            for (unsigned long long d = 0; d < d_dim; ++d) {
                dot = fmaf(s_q[d], k[k_off + d], dot);
            }
        } else {
            for (unsigned long long d = 0; d < d_dim; ++d) {
                dot = fmaf(q[q_off + d], k[k_off + d], dot);
            }
        }
        float sc = dot * scale;
        if (softcap > 0.0f) {
            sc = softcap * tanhf(sc / softcap);
        }
        float p_scaled = expf(sc - row_m) * inv_denom;
        atomicAdd(&out[out_row_off + tk], p_scaled);
    }
}

// 2. 1D symmetric pooling on importance scores [H, S] (pool_kind: 0 = Max, 1 = Avg)
__global__ void synop_pool1d_importance_scores(
    const float* __restrict__ scores,
    float* __restrict__ out,
    unsigned long long h_dim,
    unsigned long long s_len,
    unsigned long long pool_kernel,
    unsigned long long pool_kind
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= h_dim * s_len) return;

    unsigned long long hi = idx / s_len;
    unsigned long long pos = idx % s_len;
    const float* row = scores + hi * s_len;
    long long pad = (long long)(pool_kernel >> 1ULL);
    long long center = (long long)pos;
    long long s_i = (long long)s_len;

    if (pool_kind == 0ULL) {
        bool has_val = false;
        float best = 0.0f;
        for (unsigned long long j = 0; j < pool_kernel; ++j) {
            long long sp = center + (long long)j - pad;
            if (sp >= 0LL && sp < s_i) {
                float v = row[sp];
                if (!has_val || v > best) {
                    best = v;
                    has_val = true;
                }
            }
        }
        out[idx] = best;
    } else {
        float sum = 0.0f;
        for (unsigned long long j = 0; j < pool_kernel; ++j) {
            long long sp = center + (long long)j - pad;
            if (sp >= 0LL && sp < s_i) {
                sum += row[sp];
            }
        }
        out[idx] = sum / (float)pool_kernel;
    }
}

// 3. Gather KV tensor [S, H_kv, D] by shared 1D [K] or per-head 2D [H_kv, K] U32 indices -> [K, H_kv, D]
__global__ void synop_gather_kv_by_head_indices(
    const float* __restrict__ x,
    const unsigned int* __restrict__ indices,
    float* __restrict__ out,
    unsigned long long s_len,
    unsigned long long h_kv,
    unsigned long long d_dim,
    unsigned long long k_keep,
    unsigned long long per_head
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= k_keep * h_kv * d_dim) return;

    unsigned long long di = idx % d_dim;
    unsigned long long jh = idx / d_dim;
    unsigned long long hi = jh % h_kv;
    unsigned long long ji = jh / h_kv;

    unsigned int src_t = (per_head != 0ULL) ? indices[hi * k_keep + ji] : indices[ji];
    if ((unsigned long long)src_t < s_len) {
        out[idx] = x[((unsigned long long)src_t * h_kv + hi) * d_dim + di];
    } else {
        out[idx] = 0.0f;
    }
}

// 4. RoPE with arbitrary I32 position IDs on [B, H, S, D]
//    Supports full or partial rope_dim (tail pass-through), split-half or even/odd interleaved,
//    and 1D [S] or 2D [B, S] pos_ids with zero host roundtrip.
__global__ void synop_rope_with_pos_ids(
    const float* __restrict__ x,
    const int* __restrict__ pos_ids,
    float* __restrict__ out,
    unsigned long long b_dim,
    unsigned long long h_dim,
    unsigned long long s_len,
    unsigned long long d_dim,
    unsigned long long rope_dim,
    unsigned long long theta_bits,
    unsigned long long interleaved,
    unsigned long long pos_batched
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b_dim * h_dim * s_len * d_dim) return;

    unsigned long long di = idx % d_dim;
    if (di >= rope_dim) {
        out[idx] = x[idx];
        return;
    }

    unsigned long long row = idx / d_dim;
    unsigned long long si = row % s_len;
    unsigned long long bh = row / s_len;
    unsigned long long bi = bh / h_dim;
    unsigned long long pos_idx = (pos_batched != 0ULL) ? (bi * s_len + si) : si;

    float pos_v = (float)pos_ids[pos_idx];
    float theta = __uint_as_float((unsigned int)theta_bits);
    unsigned long long base = row * d_dim;

    if (interleaved != 0ULL) {
        unsigned long long p = di >> 1ULL;
        float inv_freq = 1.0f / powf(theta, (float)(2ULL * p) / (float)rope_dim);
        float ang = pos_v * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = x[base + 2ULL * p];
        float x1 = x[base + 2ULL * p + 1ULL];
        out[idx] = ((di & 1ULL) == 0ULL) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    } else {
        unsigned long long half = rope_dim >> 1ULL;
        unsigned long long p = (di < half) ? di : (di - half);
        float inv_freq = 1.0f / powf(theta, (float)(2ULL * p) / (float)rope_dim);
        float ang = pos_v * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = x[base + p];
        float x1 = x[base + p + half];
        out[idx] = (di < half) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
}

// 5. Head retrieval-vs-streaming calibration score over middle attention mass
//    q: [S, H_q, D], k: [S, H_kv, D] -> out: [H_kv] (pre-zeroed)
//    Accumulates attention mass in [sink_tokens, t_q.saturating_sub(recent_window)) averaged over W_obs * group.
__global__ void synop_head_retrieval_scores(
    const float* __restrict__ q,
    const float* __restrict__ k,
    float* __restrict__ out,
    unsigned long long s_len,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long d_dim,
    unsigned long long w_obs,
    unsigned long long sink_tokens,
    unsigned long long recent_window,
    unsigned long long scale_bits,
    unsigned long long softcap_bits
) {
    unsigned long long bid = (unsigned long long)blockIdx.x;
    if (bid >= h_q * w_obs) return;

    unsigned int tid = threadIdx.x;
    unsigned long long hq_idx = bid / w_obs;
    unsigned long long w_idx = bid % w_obs;
    unsigned long long group = h_q / h_kv;
    unsigned long long hkv_idx = hq_idx / group;
    unsigned long long tq = (s_len - w_obs) + w_idx;
    unsigned long long mid_end = (tq > recent_window) ? (tq - recent_window) : 0ULL;
    if (mid_end <= sink_tokens) return;

    unsigned long long q_off = (tq * h_q + hq_idx) * d_dim;
    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);

    __shared__ float s_q[512];
    if (d_dim <= 512ULL) {
        for (unsigned long long d = (unsigned long long)tid; d < d_dim; d += (unsigned long long)blockDim.x) {
            s_q[d] = q[q_off + d];
        }
        __syncthreads();
    }

    // Pass 1: exact online (max, sum_exp) across all causal keys 0..=tq
    float local_m = 0.0f;
    float local_l = 0.0f;
    for (unsigned long long tk = (unsigned long long)tid; tk <= tq; tk += (unsigned long long)blockDim.x) {
        unsigned long long k_off = (tk * h_kv + hkv_idx) * d_dim;
        float dot = 0.0f;
        if (d_dim <= 512ULL) {
            for (unsigned long long d = 0; d < d_dim; ++d) {
                dot = fmaf(s_q[d], k[k_off + d], dot);
            }
        } else {
            for (unsigned long long d = 0; d < d_dim; ++d) {
                dot = fmaf(q[q_off + d], k[k_off + d], dot);
            }
        }
        float sc = dot * scale;
        if (softcap > 0.0f) {
            sc = softcap * tanhf(sc / softcap);
        }
        if (local_l == 0.0f) {
            local_m = sc;
            local_l = 1.0f;
        } else {
            float m_new = fmaxf(local_m, sc);
            local_l = local_l * expf(local_m - m_new) + expf(sc - m_new);
            local_m = m_new;
        }
    }

    __shared__ float sm_m[256];
    __shared__ float sm_l[256];
    sm_m[tid] = local_m;
    sm_l[tid] = local_l;
    __syncthreads();

    for (unsigned int stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float ma = sm_m[tid];
            float la = sm_l[tid];
            float mb = sm_m[tid + stride];
            float lb = sm_l[tid + stride];
            if (la == 0.0f) {
                sm_m[tid] = mb;
                sm_l[tid] = lb;
            } else if (lb > 0.0f) {
                float mm = fmaxf(ma, mb);
                sm_m[tid] = mm;
                sm_l[tid] = la * expf(ma - mm) + lb * expf(mb - mm);
            }
        }
        __syncthreads();
    }

    float row_m = sm_m[0];
    float row_l = sm_l[0];
    __syncthreads();
    if (row_l <= 0.0f) return;

    // Pass 2: sum unnormalized exp weights strictly over middle range [sink_tokens, mid_end)
    float local_mid = 0.0f;
    for (unsigned long long tk = sink_tokens + (unsigned long long)tid; tk < mid_end; tk += (unsigned long long)blockDim.x) {
        unsigned long long k_off = (tk * h_kv + hkv_idx) * d_dim;
        float dot = 0.0f;
        if (d_dim <= 512ULL) {
            for (unsigned long long d = 0; d < d_dim; ++d) {
                dot = fmaf(s_q[d], k[k_off + d], dot);
            }
        } else {
            for (unsigned long long d = 0; d < d_dim; ++d) {
                dot = fmaf(q[q_off + d], k[k_off + d], dot);
            }
        }
        float sc = dot * scale;
        if (softcap > 0.0f) {
            sc = softcap * tanhf(sc / softcap);
        }
        local_mid += expf(sc - row_m);
    }

    sm_l[tid] = local_mid;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sm_l[tid] += sm_l[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float frac = (sm_l[0] / row_l) / (float)(w_obs * group);
        atomicAdd(&out[hkv_idx], frac);
    }
}

// Lock-free F32 atomic min/max via 32-bit atomicCAS (skips NaN safely).
__device__ __forceinline__ void atomic_min_f32(float* addr, float val) {
    if ((__float_as_uint(val) & 0x7FFFFFFFU) > 0x7F800000U) return;
    unsigned int* addr_as_ui = (unsigned int*)addr;
    unsigned int old = *addr_as_ui;
    unsigned int assumed;
    unsigned int new_bits = __float_as_uint(val);
    do {
        assumed = old;
        float old_f = __uint_as_float(assumed);
        if (old_f <= val) return;
        old = atomicCAS(addr_as_ui, assumed, new_bits);
    } while (assumed != old);
}

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
    if ((__float_as_uint(val) & 0x7FFFFFFFU) > 0x7F800000U) return;
    unsigned int* addr_as_ui = (unsigned int*)addr;
    unsigned int old = *addr_as_ui;
    unsigned int assumed;
    unsigned int new_bits = __float_as_uint(val);
    do {
        assumed = old;
        float old_f = __uint_as_float(assumed);
        if (old_f >= val) return;
        old = atomicCAS(addr_as_ui, assumed, new_bits);
    } while (assumed != old);
}

__device__ __forceinline__ float kv_warp_reduce_sum_f32(float val) {
    val += __shfl_down_sync(0xffffffffU, val, 16);
    val += __shfl_down_sync(0xffffffffU, val, 8);
    val += __shfl_down_sync(0xffffffffU, val, 4);
    val += __shfl_down_sync(0xffffffffU, val, 2);
    val += __shfl_down_sync(0xffffffffU, val, 1);
    return val;
}

// 6. Reset physical KV-block bounding boxes [num_blocks, H_kv, D] to (+FLT_MAX, -FLT_MAX)
//    for each valid non-negative physical block ID in block_ids[num_reset].
__global__ void synop_paged_kv_block_minmax_reset(
    const int* __restrict__ block_ids,
    float* __restrict__ k_block_min,
    float* __restrict__ k_block_max,
    unsigned long long num_reset,
    unsigned long long num_blocks,
    unsigned long long h_kv,
    unsigned long long d_dim
) {
    unsigned long long stride = h_kv * d_dim;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_reset * stride;
    if (idx >= total) return;

    unsigned long long r = idx / stride;
    unsigned long long elem = idx % stride;
    int raw_bid = block_ids[r];
    if (raw_bid < 0) return;
    unsigned long long bid = (unsigned long long)raw_bid;
    if (bid >= num_blocks) return;

    unsigned long long dst_off = bid * stride + elem;
    k_block_min[dst_off] = 3.402823466e+38f;
    k_block_max[dst_off] = -3.402823466e+38f;
}

// 7. Lock-free parallel update of physical KV-block bounding boxes [num_blocks, H_kv, D]
//    from k_new[num_tokens, H_kv, D] via slot_mapping[num_tokens] (bid = slot / block_size).
__global__ void synop_paged_kv_block_minmax_update(
    const float* __restrict__ k_new,
    const int* __restrict__ slot_mapping,
    float* __restrict__ k_block_min,
    float* __restrict__ k_block_max,
    unsigned long long num_tokens,
    unsigned long long h_kv,
    unsigned long long d_dim,
    unsigned long long block_size,
    unsigned long long num_blocks
) {
    unsigned long long stride = h_kv * d_dim;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = num_tokens * stride;
    if (idx >= total) return;

    unsigned long long n = idx / stride;
    unsigned long long elem = idx % stride;
    int slot = slot_mapping[n];
    if (slot < 0) return;
    unsigned long long bid = (unsigned long long)slot / block_size;
    if (bid >= num_blocks) return;

    float v = k_new[idx];
    if ((__float_as_uint(v) & 0x7FFFFFFFU) > 0x7F800000U) return;

    unsigned long long dst_off = bid * stride + elem;
    atomic_min_f32(&k_block_min[dst_off], v);
    atomic_max_f32(&k_block_max[dst_off], v);
}

// 8. Dynamic Block-Sparse PagedAttention bounding-box upper-bound scoring:
//    q_bhd: [B, H_q, D], k_block_min/max: [num_blocks, H_kv, D],
//    block_tables: [B, max_blocks], num_blocks_per_seq: [B] -> out: [B, H_kv, max_blocks].
//    1 warp (32 lanes) per (b, h_kv, j) output entry for fully coalesced D-axis loads.
__global__ void synop_quest_block_sparse_scores(
    const float* __restrict__ q_bhd,
    const float* __restrict__ k_block_min,
    const float* __restrict__ k_block_max,
    const int* __restrict__ block_tables,
    const int* __restrict__ num_blocks_per_seq,
    float* __restrict__ out,
    unsigned long long b_dim,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long d_dim,
    unsigned long long num_blocks,
    unsigned long long max_blocks,
    unsigned long long scale_bits
) {
    unsigned long long tid_global = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long warp_id = tid_global >> 5ULL;
    unsigned int lane = threadIdx.x & 31U;
    unsigned long long total_items = b_dim * h_kv * max_blocks;
    if (warp_id >= total_items) return;

    unsigned long long j = warp_id % max_blocks;
    unsigned long long bh = warp_id / max_blocks;
    unsigned long long hkv = bh % h_kv;
    unsigned long long bi = bh / h_kv;

    int valid_blocks = num_blocks_per_seq[bi];
    if (valid_blocks <= 0 || j >= (unsigned long long)valid_blocks) {
        if (lane == 0U) {
            out[warp_id] = -1.0e30f;
        }
        return;
    }

    int raw_bid = block_tables[bi * max_blocks + j];
    if (raw_bid < 0 || (unsigned long long)raw_bid >= num_blocks) {
        if (lane == 0U) {
            out[warp_id] = -1.0e30f;
        }
        return;
    }

    unsigned long long bid = (unsigned long long)raw_bid;
    unsigned long long kb_off = (bid * h_kv + hkv) * d_dim;
    if (k_block_min[kb_off] > k_block_max[kb_off]) {
        if (lane == 0U) {
            out[warp_id] = 1.0e30f;
        }
        return;
    }

    float scale = __uint_as_float((unsigned int)scale_bits);
    unsigned long long group = h_q / h_kv;
    float best_s = 0.0f;

    for (unsigned long long g = 0; g < group; ++g) {
        unsigned long long hq = hkv * group + g;
        unsigned long long q_off = (bi * h_q + hq) * d_dim;
        float partial = 0.0f;
        for (unsigned long long d = (unsigned long long)lane; d < d_dim; d += 32ULL) {
            float qv = q_bhd[q_off + d];
            float p0 = qv * k_block_min[kb_off + d];
            float p1 = qv * k_block_max[kb_off + d];
            partial += fmaxf(p0, p1);
        }
        float sum_d = kv_warp_reduce_sum_f32(partial);
        if (lane == 0U) {
            float s_hq = sum_d * scale;
            if (g == 0ULL || s_hq > best_s) {
                best_s = s_hq;
            }
        }
    }

    if (lane == 0U) {
        out[warp_id] = best_s;
    }
}

} // extern "C"
