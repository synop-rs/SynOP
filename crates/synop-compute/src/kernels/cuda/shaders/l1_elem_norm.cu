// L1 Core Elementwise, Normalization, Softmax, RoPE, BMM, Optimizer, Embedding, Q4_0, and RK4 Kernels.
// Requires `common_ptx.cuh` to be prepended.

extern "C" {

// 1. Fused RMSNorm: 1 block per row (256 threads), warp-shuffle + shared reduction.
__global__ void synop_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    float* __restrict__ rstd,
    unsigned long long rows,
    unsigned long long hidden,
    unsigned long long eps_bits,
    unsigned long long has_rstd
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= rows) return;
    float eps = __uint_as_float((unsigned int)eps_bits);
    const float* xrow = x + r * hidden;
    float* yrow = out + r * hidden;

    float local_ss = 0.0f;
    for (unsigned long long j = threadIdx.x; j < hidden; j += blockDim.x) {
        float v = xrow[j];
        local_ss += v * v;
    }
    local_ss = warp_reduce_sum(local_ss);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_ss;
    __syncthreads();
    float total_ss = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        total_ss = warp_reduce_sum(total_ss);
        if (lane == 0) {
            float inv = rsqrtf(total_ss / (float)hidden + eps);
            smem[0] = inv;
            if (has_rstd) rstd[r] = inv;
        }
    }
    __syncthreads();
    float inv = smem[0];
    for (unsigned long long j = threadIdx.x; j < hidden; j += blockDim.x) {
        yrow[j] = xrow[j] * inv * w[j];
    }
}

// 2. NeoX half-split Rotary Positional Embedding on [B, H, S, D].
__global__ void synop_rope_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long total_vecs,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long theta_bits,
    unsigned long long pos_offset
) {
    unsigned long long half = head_dim >> 1;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_pairs = total_vecs * half;
    if (idx >= total_pairs) return;
    unsigned long long v = idx / half;
    unsigned long long i = idx % half;
    unsigned long long pos = (v % seq_len) + pos_offset;
    float theta = __uint_as_float((unsigned int)theta_bits);
    float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
    float angle = (float)pos * freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    unsigned long long base = v * head_dim;
    float x0 = x[base + i];
    float x1 = x[base + i + half];
    out[base + i]        = x0 * cs - x1 * sn;
    out[base + i + half] = x0 * sn + x1 * cs;
}

static __device__ __forceinline__ float synop_softplus_f32(float u) {
    if (u <= 0.0f) return log1pf(expf(u));
    return u + log1pf(expf(-u));
}

// 3. Collapse-free warp-shuffle Softmax (Barron et al., arXiv:2610.31642): 1 block per row (256 threads).
__global__ void synop_softmax_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= rows) return;
    const float* xrow = x + r * cols;
    float* yrow = out + r * cols;
    __shared__ float smem[8];
    __shared__ unsigned long long smem_idx[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;

    float local_max = -3.402823466e+38f;
    unsigned long long local_idx = cols;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = xrow[j];
        if (v > local_max || (v == local_max && j < local_idx)) {
            local_max = v;
            local_idx = j;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, local_max, offset);
        unsigned long long oi = __shfl_down_sync(0xFFFFFFFFu, local_idx, offset);
        if (ov > local_max || (ov == local_max && oi < local_idx)) {
            local_max = ov;
            local_idx = oi;
        }
    }
    if (lane == 0) {
        smem[wid] = local_max;
        smem_idx[wid] = local_idx;
    }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : -3.402823466e+38f;
        unsigned long long idx = (lane < nwarps) ? smem_idx[lane] : cols;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            unsigned long long oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            smem[0] = v;
            smem_idx[0] = idx;
        }
    }
    __syncthreads();
    float row_max = smem[0];
    unsigned long long i_max = smem_idx[0];

    // Second-max over j != i_max so logsumexp(others) never underflows or overflows.
    float local_m2 = -3.402823466e+38f;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        if (j != i_max) {
            local_m2 = fmaxf(local_m2, xrow[j] - row_max);
        }
    }
    local_m2 = warp_reduce_max(local_m2);
    if (lane == 0) smem[wid] = local_m2;
    __syncthreads();
    float m_other = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : -3.402823466e+38f;
    if (wid == 0) {
        m_other = warp_reduce_max(m_other);
        if (lane == 0) smem[0] = m_other;
    }
    __syncthreads();
    m_other = smem[0];

    float local_sum = 0.0f;
    if (cols > 1 && m_other > -3.0e38f) {
        for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
            if (j != i_max) {
                local_sum += expf((xrow[j] - row_max) - m_other);
            }
        }
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[wid] = local_sum;
    __syncthreads();
    float sum_other = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        sum_other = warp_reduce_sum(sum_other);
        if (lane == 0) {
            smem[0] = (cols > 1 && sum_other > 0.0f) ? synop_softplus_f32(m_other + logf(sum_other)) : 0.0f;
        }
    }
    __syncthreads();
    float sp = smem[0];
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float shifted = (j == i_max) ? 0.0f : (xrow[j] - row_max);
        yrow[j] = expf(shifted - sp);
    }
}

// 4. Fused SwiGLU: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i].
__global__ void synop_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// 5. Residual Add: out[i] = a[i] + b[i].
__global__ void synop_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// 6. Fused Online-Softmax FlashAttention SDPA (zero-copy GQA, zero-copy KV-Cache striding,
//    bottom-right causal mask for chunked prefill & decode, and FP32 ln LSE).
//    1 warp (32 threads) per (batch, head_q, q_pos) row; threads cooperate along head_dim D!
__global__ void synop_flash_sdpa_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ LSE,
    unsigned long long b_size,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long kv_stride,
    unsigned long long head_dim,
    unsigned long long scale_bits,
    unsigned long long is_causal,
    unsigned long long has_lse
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    unsigned long long total_rows = b_size * h_q * s_q;
    if (row >= total_rows) return;
    int lane = threadIdx.x; // 0..31

    unsigned long long qi = row % s_q;
    unsigned long long bh = row / s_q;
    unsigned long long hq = bh % h_q;
    unsigned long long bi = bh / h_q;
    unsigned long long gqa = h_q / h_kv;
    unsigned long long hkv = hq / gqa;
    float scale = __uint_as_float((unsigned int)scale_bits);

    const float* q_ptr = Q + ((bi * h_q + hq) * s_q + qi) * head_dim;
    const float* k_head = K + (bi * h_kv + hkv) * kv_stride * head_dim;
    const float* v_head = V + (bi * h_kv + hkv) * kv_stride * head_dim;
    float* o_ptr = O + ((bi * h_q + hq) * s_q + qi) * head_dim;

    unsigned long long causal_offset = (s_kv >= s_q) ? (s_kv - s_q) : 0ULL;
    unsigned long long max_kv = is_causal ? ((qi + 1 + causal_offset < s_kv) ? (qi + 1 + causal_offset) : s_kv) : s_kv;

    // Support head_dim up to 256 (8 registers per lane in a 32-thread warp!).
    float q_reg[8];
    float acc[8];
    int steps = (int)((head_dim + 31) / 32);
    for (int s = 0; s < steps; s++) {
        unsigned long long d_idx = (unsigned long long)s * 32 + lane;
        q_reg[s] = (d_idx < head_dim) ? q_ptr[d_idx] : 0.0f;
        acc[s] = 0.0f;
    }

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    for (unsigned long long kj = 0; kj < max_kv; kj++) {
        const float* k_ptr = k_head + kj * head_dim;
        float partial = 0.0f;
        for (int s = 0; s < steps; s++) {
            unsigned long long d_idx = (unsigned long long)s * 32 + lane;
            if (d_idx < head_dim) partial += q_reg[s] * k_ptr[d_idx];
        }
        float dot = warp_reduce_sum(partial);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float score = dot * scale;
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1.0e37f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);

        const float* v_ptr = v_head + kj * head_dim;
        for (int s = 0; s < steps; s++) {
            unsigned long long d_idx = (unsigned long long)s * 32 + lane;
            if (d_idx < head_dim) {
                acc[s] = acc[s] * alpha + p * v_ptr[d_idx];
            }
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int s = 0; s < steps; s++) {
        unsigned long long d_idx = (unsigned long long)s * 32 + lane;
        if (d_idx < head_dim) o_ptr[d_idx] = acc[s] * inv_l;
    }
    if (has_lse && lane == 0) {
        LSE[row] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -3.402823466e+38f;
    }
}

// 3c. In-place row-wise Causal-Masked Softmax + LSE for Batched BLAS SDPA scores S[batch_h, s_q, s_kv].
//     1 block (256 threads) per (head_in_chunk, qi) row; writes probabilities in-place into S and ln-LSE into LSE.
__global__ void synop_sdpa_masked_softmax_f32(
    float* __restrict__ S,
    float* __restrict__ LSE,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long causal_offset,
    unsigned long long is_causal,
    unsigned long long has_lse,
    unsigned long long lse_row_offset,
    unsigned long long batch_h,
    unsigned long long lse_head_stride
) {
    unsigned long long global_row = (unsigned long long)blockIdx.x;
    if (global_row >= batch_h * s_q) return;
    unsigned long long h_local = global_row / s_q;
    unsigned long long qi = global_row % s_q;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem[8];

    float* row = S + global_row * s_kv;
    unsigned long long valid_cols = is_causal
        ? ((qi + 1ULL + causal_offset < s_kv) ? (qi + 1ULL + causal_offset) : s_kv)
        : s_kv;

    // Fast 1-pass register-cached path for s_kv <= 2048 (8 floats/thread -> 1 HBM read + 1 HBM write!)
    if (s_kv <= 2048ULL) {
        float vals[8];
        int count = 0;
        float local_max = -3.402823466e+38f;
        for (unsigned long long j = (unsigned long long)tid; j < valid_cols; j += 256ULL) {
            float v = row[j];
            vals[count++] = v;
            if (v > local_max) local_max = v;
        }
        local_max = warp_reduce_max(local_max);
        if (lane == 0) smem[warp_id] = local_max;
        __syncthreads();
        if (warp_id == 0) {
            float m = (lane < 8) ? smem[lane] : -3.402823466e+38f;
            m = warp_reduce_max(m);
            if (lane == 0) smem[0] = m;
        }
        __syncthreads();
        float row_max = smem[0];

        float local_sum = 0.0f;
        for (int c = 0; c < count; c++) {
            float e = __expf(vals[c] - row_max);
            vals[c] = e;
            local_sum += e;
        }
        local_sum = warp_reduce_sum(local_sum);
        if (lane == 0) smem[warp_id] = local_sum;
        __syncthreads();
        if (warp_id == 0) {
            float s = (lane < 8) ? smem[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem[0] = s;
        }
        __syncthreads();
        float row_sum = smem[0];
        float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

        int c = 0;
        for (unsigned long long j = (unsigned long long)tid; j < s_kv; j += 256ULL) {
            row[j] = (j < valid_cols) ? (vals[c++] * inv_sum) : 0.0f;
        }
        if (has_lse && tid == 0) {
            LSE[lse_row_offset + h_local * lse_head_stride + qi] = (row_sum > 0.0f) ? (row_max + logf(row_sum)) : -3.402823466e+38f;
        }
        return;
    }

    // Pass 1: row max over valid_cols
    float local_max = -3.402823466e+38f;
    for (unsigned long long j = (unsigned long long)tid; j < valid_cols; j += 256ULL) {
        float v = row[j];
        if (v > local_max) local_max = v;
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float m = (lane < 8) ? smem[lane] : -3.402823466e+38f;
        m = warp_reduce_max(m);
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();
    float row_max = smem[0];

    // Pass 2: exp(x - row_max) over valid_cols, zero out masked cols, accumulate sum
    float local_sum = 0.0f;
    for (unsigned long long j = (unsigned long long)tid; j < s_kv; j += 256ULL) {
        if (j < valid_cols) {
            float e = expf(row[j] - row_max);
            row[j] = e;
            local_sum += e;
        } else {
            row[j] = 0.0f;
        }
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[warp_id] = local_sum;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    float row_sum = smem[0];
    float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    // Pass 3: normalize valid_cols in-place
    for (unsigned long long j = (unsigned long long)tid; j < valid_cols; j += 256ULL) {
        row[j] *= inv_sum;
    }
    if (has_lse && tid == 0) {
        LSE[lse_row_offset + h_local * lse_head_stride + qi] = (row_sum > 0.0f) ? (row_max + logf(row_sum)) : -3.402823466e+38f;
    }
}

// 3c-fast. Zero-barrier Warp-per-Row Causal-Masked Softmax for s_kv <= 64 (8 rows/block, 0 __syncthreads!).
__global__ void synop_sdpa_masked_softmax_warp_f32(
    float* __restrict__ S,
    float* __restrict__ LSE,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long causal_offset,
    unsigned long long is_causal,
    unsigned long long has_lse,
    unsigned long long lse_row_offset,
    unsigned long long batch_h,
    unsigned long long lse_head_stride
) {
    unsigned int lane = threadIdx.x;
    unsigned int wid  = threadIdx.y;
    unsigned long long global_row = (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)wid;
    if (global_row >= batch_h * s_q) return;
    unsigned long long h_local = global_row / s_q;
    unsigned long long qi = global_row % s_q;

    float* row = S + global_row * s_kv;
    unsigned long long valid_cols = is_causal
        ? ((qi + 1ULL + causal_offset < s_kv) ? (qi + 1ULL + causal_offset) : s_kv)
        : s_kv;

    float v0 = ((unsigned long long)lane < valid_cols) ? row[lane] : -3.402823466e+38f;
    float v1 = ((unsigned long long)(lane + 32u) < valid_cols) ? row[lane + 32u] : -3.402823466e+38f;
    float mx = fmaxf(v0, v1);
    mx = warp_reduce_max(mx);
    mx = __shfl_sync(0xFFFFFFFFu, mx, 0);

    float e0 = ((unsigned long long)lane < valid_cols) ? __expf(v0 - mx) : 0.0f;
    float e1 = ((unsigned long long)(lane + 32u) < valid_cols) ? __expf(v1 - mx) : 0.0f;
    float sum = warp_reduce_sum(e0 + e1);
    sum = __shfl_sync(0xFFFFFFFFu, sum, 0);
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    if ((unsigned long long)lane < s_kv) {
        row[lane] = ((unsigned long long)lane < valid_cols) ? (e0 * inv) : 0.0f;
    }
    if ((unsigned long long)(lane + 32u) < s_kv) {
        row[lane + 32u] = ((unsigned long long)(lane + 32u) < valid_cols) ? (e1 * inv) : 0.0f;
    }
    if (has_lse && lane == 0u) {
        LSE[lse_row_offset + h_local * lse_head_stride + qi] = (sum > 0.0f) ? (mx + logf(sum)) : -3.402823466e+38f;
    }
}


// 3d. Causal-Masked Softmax (F32 scores -> exact F32 softmax in registers -> BF16 P output + F32 LSE).
//     Cuts P HBM write traffic in half and feeds 48+ TFLOPS BF16 Tensor Cores directly for P@V!
__global__ void synop_sdpa_masked_softmax_f32_to_bf16(
    const float* __restrict__ S,
    unsigned short* __restrict__ P_bf16,
    float* __restrict__ LSE,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long causal_offset,
    unsigned long long is_causal,
    unsigned long long has_lse,
    unsigned long long lse_row_offset,
    unsigned long long batch_h,
    unsigned long long lse_head_stride
) {
    unsigned long long global_row = (unsigned long long)blockIdx.x;
    if (global_row >= batch_h * s_q) return;
    unsigned long long h_local = global_row / s_q;
    unsigned long long qi = global_row % s_q;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem[8];

    const float* row = S + global_row * s_kv;
    unsigned short* out_row = P_bf16 + global_row * s_kv;
    unsigned long long valid_cols = is_causal
        ? ((qi + 1ULL + causal_offset < s_kv) ? (qi + 1ULL + causal_offset) : s_kv)
        : s_kv;

    // Fast 1-pass register-cached path for s_kv <= 2048
    if (s_kv <= 2048ULL) {
        float vals[8];
        int count = 0;
        float local_max = -3.402823466e+38f;
        for (unsigned long long j = (unsigned long long)tid; j < valid_cols; j += 256ULL) {
            float v = row[j];
            vals[count++] = v;
            if (v > local_max) local_max = v;
        }
        local_max = warp_reduce_max(local_max);
        if (lane == 0) smem[warp_id] = local_max;
        __syncthreads();
        if (warp_id == 0) {
            float m = (lane < 8) ? smem[lane] : -3.402823466e+38f;
            m = warp_reduce_max(m);
            if (lane == 0) smem[0] = m;
        }
        __syncthreads();
        float row_max = smem[0];

        float local_sum = 0.0f;
        for (int c = 0; c < count; c++) {
            float e = __expf(vals[c] - row_max);
            vals[c] = e;
            local_sum += e;
        }
        local_sum = warp_reduce_sum(local_sum);
        if (lane == 0) smem[warp_id] = local_sum;
        __syncthreads();
        if (warp_id == 0) {
            float s = (lane < 8) ? smem[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) smem[0] = s;
        }
        __syncthreads();
        float row_sum = smem[0];
        float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

        int c = 0;
        for (unsigned long long j = (unsigned long long)tid; j < s_kv; j += 256ULL) {
            out_row[j] = (j < valid_cols) ? synop_f32_to_bf16_rn(vals[c++] * inv_sum) : (unsigned short)0;
        }
        if (has_lse && tid == 0) {
            LSE[lse_row_offset + h_local * lse_head_stride + qi] = (row_sum > 0.0f) ? (row_max + logf(row_sum)) : -3.402823466e+38f;
        }
        return;
    }

    // Fallback for s_kv > 2048
    float local_max = -3.402823466e+38f;
    for (unsigned long long j = (unsigned long long)tid; j < valid_cols; j += 256ULL) {
        float v = row[j];
        if (v > local_max) local_max = v;
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float m = (lane < 8) ? smem[lane] : -3.402823466e+38f;
        m = warp_reduce_max(m);
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();
    float row_max = smem[0];

    float local_sum = 0.0f;
    for (unsigned long long j = (unsigned long long)tid; j < valid_cols; j += 256ULL) {
        local_sum += expf(row[j] - row_max);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[warp_id] = local_sum;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    float row_sum = smem[0];
    float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

    for (unsigned long long j = (unsigned long long)tid; j < s_kv; j += 256ULL) {
        out_row[j] = (j < valid_cols) ? synop_f32_to_bf16_rn(expf(row[j] - row_max) * inv_sum) : (unsigned short)0;
    }
    if (has_lse && tid == 0) {
        LSE[lse_row_offset + h_local * lse_head_stride + qi] = (row_sum > 0.0f) ? (row_max + logf(row_sum)) : -3.402823466e+38f;
    }
}

__global__ void synop_rmsnorm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    float* __restrict__ rstd_out,
    unsigned long long rows,
    unsigned long long hidden,
    unsigned long long eps_bits,
    unsigned long long has_rstd
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    __shared__ float smem[8];

    const unsigned short* xr = x + row * hidden;
    unsigned short* yr = out + row * hidden;
    float local_ss = 0.0f;
    for (unsigned long long j = (unsigned long long)tid; j < hidden; j += 256ULL) {
        float v = synop_bf16_to_f32(xr[j]);
        local_ss += v * v;
    }
    local_ss = warp_reduce_sum(local_ss);
    if (lane == 0) smem[warp_id] = local_ss;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = s;
    }
    __syncthreads();
    float eps = __uint_as_float((unsigned int)eps_bits);
    float inv_rms = rsqrtf(smem[0] / (float)hidden + eps);
    if (has_rstd && tid == 0) rstd_out[row] = inv_rms;
    for (unsigned long long j = (unsigned long long)tid; j < hidden; j += 256ULL) {
        float v = synop_bf16_to_f32(xr[j]) * inv_rms * synop_bf16_to_f32(w[j]);
        yr[j] = synop_f32_to_bf16_rn(v);
    }
}

// 3h. Fused 1-Launch QKV Split + Head Transpose: [B, S, 3, H, D] -> Q, K, V each [B, H, S, D]
__global__ void synop_qkv_split_transpose_u16(
    const unsigned short* __restrict__ qkv,
    unsigned short* __restrict__ q_out,
    unsigned short* __restrict__ k_out,
    unsigned short* __restrict__ v_out,
    unsigned long long b,
    unsigned long long s,
    unsigned long long h,
    unsigned long long d
) {
    unsigned long long e = h * d;
    unsigned long long total = b * h * s * d;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned long long di = idx % d;
    unsigned long long tmp = idx / d;
    unsigned long long si = tmp % s;
    tmp /= s;
    unsigned long long hi = tmp % h;
    unsigned long long bi = tmp / h;
    unsigned long long base = ((bi * s + si) * 3ULL) * e + hi * d + di;
    q_out[idx] = qkv[base];
    k_out[idx] = qkv[base + e];
    v_out[idx] = qkv[base + 2ULL * e];
}

__global__ void synop_qkv_split_transpose_f32(
    const float* __restrict__ qkv,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    unsigned long long b,
    unsigned long long s,
    unsigned long long h,
    unsigned long long d
) {
    unsigned long long e = h * d;
    unsigned long long total = b * h * s * d;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned long long di = idx % d;
    unsigned long long tmp = idx / d;
    unsigned long long si = tmp % s;
    tmp /= s;
    unsigned long long hi = tmp % h;
    unsigned long long bi = tmp / h;
    unsigned long long base = ((bi * s + si) * 3ULL) * e + hi * d + di;
    q_out[idx] = qkv[base];
    k_out[idx] = qkv[base + e];
    v_out[idx] = qkv[base + 2ULL * e];
}


// 7. 4D axis 1<->2 transpose: [B, D1, D2, D3] -> [B, D2, D1, D3].
__global__ void synop_transpose_12_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long b,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long d3
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = b * d1 * d2 * d3;
    if (idx >= total) return;
    unsigned long long j3 = idx % d3;
    unsigned long long t = idx / d3;
    unsigned long long j2 = t % d2;
    t /= d2;
    unsigned long long j1 = t % d1;
    unsigned long long bi = t / d1;
    unsigned long long dst = (((bi * d2 + j2) * d1 + j1) * d3) + j3;
    out[dst] = x[idx];
}

// 8. Round-to-nearest-even F32 -> BF16 cast on GPU.
__global__ void synop_f32_to_bf16(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int bits = __float_as_uint(src[i]);
    unsigned int exp = bits & 0x7F800000u;
    if (exp == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        dst[i] = (unsigned short)((bits >> 16) | 0x0040u);
    } else {
        unsigned int lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        dst[i] = (unsigned short)(bits >> 16);
    }
}

// 9. Exact BF16 -> F32 cast on GPU.
__global__ void synop_bf16_to_f32(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __uint_as_float(((unsigned int)src[i]) << 16);
}

// 10. General Tiled 16x16 Batched GEMM supporting arbitrary (transpose_a, transpose_b) & 3D/4D batches.
__global__ void synop_bmm_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    unsigned long long batch_out,
    unsigned long long batch_a,
    unsigned long long batch_b,
    unsigned long long M,
    unsigned long long N,
    unsigned long long K,
    unsigned long long trans_a,
    unsigned long long trans_b
) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    unsigned long long bi = (unsigned long long)blockIdx.z;
    if (bi >= batch_out) return;
    unsigned long long row = (unsigned long long)blockIdx.y * 16 + threadIdx.y;
    unsigned long long col = (unsigned long long)blockIdx.x * 16 + threadIdx.x;

    const float* A_b = A + (bi % batch_a) * M * K;
    const float* B_b = B + (bi % batch_b) * K * N;
    float* C_b = C + bi * M * N;

    float acc = 0.0f;
    unsigned long long tiles = (K + 15) / 16;
    for (unsigned long long t = 0; t < tiles; t++) {
        unsigned long long k_a = t * 16 + threadIdx.x;
        unsigned long long k_b = t * 16 + threadIdx.y;
        float aval = 0.0f;
        if (row < M && k_a < K) {
            aval = trans_a ? A_b[k_a * M + row] : A_b[row * K + k_a];
        }
        float bval = 0.0f;
        if (k_b < K && col < N) {
            bval = trans_b ? B_b[col * K + k_b] : B_b[k_b * N + col];
        }
        As[threadIdx.y][threadIdx.x] = aval;
        Bs[threadIdx.y][threadIdx.x] = bval;
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 16; p++) {
            acc += As[threadIdx.y][p] * Bs[p][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C_b[row * N + col] = acc;
    }
}

// 11. RMSNorm Backward dx (1 block per row, warp-shuffle reduction).
__global__ void synop_rmsnorm_bwd_dx_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ rstd,
    float* __restrict__ dx,
    unsigned long long rows,
    unsigned long long hidden
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= rows) return;
    unsigned long long base = r * hidden;
    float inv = rstd[r];
    float inv2 = inv * inv;

    float local_dot = 0.0f;
    for (unsigned long long j = threadIdx.x; j < hidden; j += blockDim.x) {
        local_dot += (dy[base + j] * w[j]) * x[base + j];
    }
    local_dot = warp_reduce_sum(local_dot);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_dot;
    __syncthreads();
    float tot = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = tot / (float)hidden;
    }
    __syncthreads();
    float c = smem[0];
    for (unsigned long long j = threadIdx.x; j < hidden; j += blockDim.x) {
        dx[base + j] = inv * (dy[base + j] * w[j] - inv2 * c * x[base + j]);
    }
}

// 12. RMSNorm Backward dweight (1 block per hidden column, warp-shuffle reduction over rows).
__global__ void synop_rmsnorm_bwd_dw_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ rstd,
    float* __restrict__ dw,
    unsigned long long rows,
    unsigned long long hidden
) {
    unsigned long long j = (unsigned long long)blockIdx.x;
    if (j >= hidden) return;
    float local_acc = 0.0f;
    for (unsigned long long r = threadIdx.x; r < rows; r += blockDim.x) {
        unsigned long long idx = r * hidden + j;
        local_acc += dy[idx] * x[idx] * rstd[r];
    }
    local_acc = warp_reduce_sum(local_acc);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_acc;
    __syncthreads();
    float tot = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        tot = warp_reduce_sum(tot);
        if (lane == 0) dw[j] = tot;
    }
}

// 13. RoPE Backward (inverse rotation -angle).
__global__ void synop_rope_bwd_f32(
    const float* __restrict__ dy,
    float* __restrict__ dx,
    unsigned long long total_vecs,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long theta_bits,
    unsigned long long pos_offset
) {
    unsigned long long half = head_dim >> 1;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vecs * half) return;
    unsigned long long v = idx / half;
    unsigned long long i = idx % half;
    unsigned long long pos = (v % seq_len) + pos_offset;
    float theta = __uint_as_float((unsigned int)theta_bits);
    float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
    float angle = (float)pos * freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    unsigned long long base = v * head_dim;
    float g0 = dy[base + i];
    float g1 = dy[base + i + half];
    dx[base + i]        =  g0 * cs + g1 * sn;
    dx[base + i + half] = -g0 * sn + g1 * cs;
}

// 14. Collapse-free Softmax Backward (Barron et al., arXiv:2610.31642):
// Pivot around a = argmax_j y_j with c = sum_{k != a} y_k * (dy_a - dy_k),
// dx_a = y_a * c, dx_j = y_j * ((dy_j - dy_a) + c). Never collapses even when y_a == 1.0f.
__global__ void synop_softmax_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ y,
    float* __restrict__ dx,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= rows || cols == 0) return;
    unsigned long long base = r * cols;
    __shared__ float smem[8];
    __shared__ unsigned long long smem_idx[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;

    float local_max = -3.402823466e+38f;
    unsigned long long local_idx = cols;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = y[base + j];
        if (v > local_max || (v == local_max && j < local_idx)) {
            local_max = v;
            local_idx = j;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, local_max, offset);
        unsigned long long oi = __shfl_down_sync(0xFFFFFFFFu, local_idx, offset);
        if (ov > local_max || (ov == local_max && oi < local_idx)) {
            local_max = ov;
            local_idx = oi;
        }
    }
    if (lane == 0) {
        smem[wid] = local_max;
        smem_idx[wid] = local_idx;
    }
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        float v = (lane < nwarps) ? smem[lane] : -3.402823466e+38f;
        unsigned long long idx = (lane < nwarps) ? smem_idx[lane] : cols;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            unsigned long long oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            smem_idx[0] = idx;
        }
    }
    __syncthreads();
    unsigned long long a = smem_idx[0];
    float dy_a = dy[base + a];

    float local_c = 0.0f;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        if (j != a) {
            local_c += y[base + j] * (dy_a - dy[base + j]);
        }
    }
    local_c = warp_reduce_sum(local_c);
    if (lane == 0) smem[wid] = local_c;
    __syncthreads();
    float c = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        c = warp_reduce_sum(c);
        if (lane == 0) smem[0] = c;
    }
    __syncthreads();
    c = smem[0];
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float diff = (j == a) ? c : ((dy[base + j] - dy_a) + c);
        dx[base + j] = y[base + j] * diff;
    }
}

// 15. SwiGLU Backward: (dy, gate, up) -> (dgate, dup).
__global__ void synop_swiglu_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    float go = dy[i];
    dgate[i] = go * up[i] * dsilu;
    dup[i] = go * silu;
}

// 16a. FlashAttention-2 Backward dQ (1 warp per (b, h_q, qi) row, zero atomics).
__global__ void synop_flash_sdpa_bwd_dq_f32(
    const float* __restrict__ dO,
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ O,
    const float* __restrict__ LSE,
    float* __restrict__ dQ,
    unsigned long long b_size,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long head_dim,
    unsigned long long scale_bits,
    unsigned long long is_causal
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= b_size * h_q * s_q) return;
    int lane = threadIdx.x;
    unsigned long long qi = row % s_q;
    unsigned long long bh = row / s_q;
    unsigned long long hq = bh % h_q;
    unsigned long long bi = bh / h_q;
    unsigned long long hkv = hq / (h_q / h_kv);
    float scale = __uint_as_float((unsigned int)scale_bits);
    float lse_i = LSE[row];

    const float* q_ptr = Q + row * head_dim;
    const float* do_ptr = dO + row * head_dim;
    const float* o_ptr = O + row * head_dim;
    float* dq_ptr = dQ + row * head_dim;
    const float* k_head = K + (bi * h_kv + hkv) * s_kv * head_dim;
    const float* v_head = V + (bi * h_kv + hkv) * s_kv * head_dim;

    int steps = (int)((head_dim + 31) / 32);
    float q_reg[8], do_reg[8], dq_acc[8];
    float d_partial = 0.0f;
    for (int s = 0; s < steps; s++) {
        unsigned long long idx = (unsigned long long)s * 32 + lane;
        q_reg[s] = (idx < head_dim) ? q_ptr[idx] : 0.0f;
        do_reg[s] = (idx < head_dim) ? do_ptr[idx] : 0.0f;
        float ov = (idx < head_dim) ? o_ptr[idx] : 0.0f;
        d_partial += do_reg[s] * ov;
        dq_acc[s] = 0.0f;
    }
    float d_i = warp_reduce_sum(d_partial);
    d_i = __shfl_sync(0xFFFFFFFFu, d_i, 0);

    unsigned long long causal_offset = (s_kv >= s_q) ? (s_kv - s_q) : 0ULL;
    unsigned long long max_kv = is_causal ? ((qi + 1 + causal_offset < s_kv) ? (qi + 1 + causal_offset) : s_kv) : s_kv;
    for (unsigned long long kj = 0; kj < max_kv; kj++) {
        const float* k_ptr = k_head + kj * head_dim;
        const float* v_ptr = v_head + kj * head_dim;
        float dot_p = 0.0f;
        float dp_p = 0.0f;
        for (int s = 0; s < steps; s++) {
            unsigned long long idx = (unsigned long long)s * 32 + lane;
            if (idx < head_dim) {
                dot_p += q_reg[s] * k_ptr[idx];
                dp_p += do_reg[s] * v_ptr[idx];
            }
        }
        float dot = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot_p), 0);
        float dp = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dp_p), 0);
        float p = expf(dot * scale - lse_i);
        float ds = scale * p * (dp - d_i);
        for (int s = 0; s < steps; s++) {
            unsigned long long idx = (unsigned long long)s * 32 + lane;
            if (idx < head_dim) dq_acc[s] += ds * k_ptr[idx];
        }
    }
    for (int s = 0; s < steps; s++) {
        unsigned long long idx = (unsigned long long)s * 32 + lane;
        if (idx < head_dim) dq_ptr[idx] = dq_acc[s];
    }
}

// 16b. FlashAttention-2 Backward dK & dV (1 warp per (b, h_kv, kj), accumulates across GQA group, zero atomics!).
__global__ void synop_flash_sdpa_bwd_dkv_f32(
    const float* __restrict__ dO,
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ O,
    const float* __restrict__ LSE,
    float* __restrict__ dK,
    float* __restrict__ dV,
    unsigned long long b_size,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long s_kv,
    unsigned long long head_dim,
    unsigned long long scale_bits,
    unsigned long long is_causal
) {
    unsigned long long kv_row = (unsigned long long)blockIdx.x;
    if (kv_row >= b_size * h_kv * s_kv) return;
    int lane = threadIdx.x;
    unsigned long long kj = kv_row % s_kv;
    unsigned long long bhkv = kv_row / s_kv;
    unsigned long long hkv = bhkv % h_kv;
    unsigned long long bi = bhkv / h_kv;
    unsigned long long gqa = h_q / h_kv;
    float scale = __uint_as_float((unsigned int)scale_bits);

    const float* k_ptr = K + kv_row * head_dim;
    const float* v_ptr = V + kv_row * head_dim;
    float* dk_ptr = dK + kv_row * head_dim;
    float* dv_ptr = dV + kv_row * head_dim;

    int steps = (int)((head_dim + 31) / 32);
    float k_reg[8], v_reg[8], dk_acc[8], dv_acc[8];
    for (int s = 0; s < steps; s++) {
        unsigned long long idx = (unsigned long long)s * 32 + lane;
        k_reg[s] = (idx < head_dim) ? k_ptr[idx] : 0.0f;
        v_reg[s] = (idx < head_dim) ? v_ptr[idx] : 0.0f;
        dk_acc[s] = 0.0f;
        dv_acc[s] = 0.0f;
    }

    unsigned long long causal_offset = (s_kv >= s_q) ? (s_kv - s_q) : 0ULL;
    unsigned long long q_start = is_causal ? ((kj > causal_offset) ? (kj - causal_offset) : 0ULL) : 0ULL;
    for (unsigned long long g = 0; g < gqa; g++) {
        unsigned long long hq = hkv * gqa + g;
        unsigned long long bhq = bi * h_q + hq;
        for (unsigned long long qi = q_start; qi < s_q; qi++) {
            unsigned long long q_row = bhq * s_q + qi;
            const float* q_ptr = Q + q_row * head_dim;
            const float* do_ptr = dO + q_row * head_dim;
            const float* o_ptr = O + q_row * head_dim;
            float lse_i = LSE[q_row];

            float dot_p = 0.0f, dp_p = 0.0f, d_p = 0.0f;
            for (int s = 0; s < steps; s++) {
                unsigned long long idx = (unsigned long long)s * 32 + lane;
                if (idx < head_dim) {
                    float qv = q_ptr[idx];
                    float dov = do_ptr[idx];
                    dot_p += qv * k_reg[s];
                    dp_p += dov * v_reg[s];
                    d_p += dov * o_ptr[idx];
                }
            }
            float dot = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dot_p), 0);
            float dp = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(dp_p), 0);
            float d_i = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(d_p), 0);
            float p = expf(dot * scale - lse_i);
            float ds = scale * p * (dp - d_i);

            for (int s = 0; s < steps; s++) {
                unsigned long long idx = (unsigned long long)s * 32 + lane;
                if (idx < head_dim) {
                    dk_acc[s] += ds * q_ptr[idx];
                    dv_acc[s] += p * do_ptr[idx];
                }
            }
        }
    }
    for (int s = 0; s < steps; s++) {
        unsigned long long idx = (unsigned long long)s * 32 + lane;
        if (idx < head_dim) {
            dk_ptr[idx] = dk_acc[s];
            dv_ptr[idx] = dv_acc[s];
        }
    }
}

// 17. Collapse-free Fused Cross-Entropy Forward + Backward (Barron et al., arXiv:2610.31642):
// Excludes target from logsumexp -> loss = softplus(lse_others), g_j = exp((z_j - z_t) - loss) / N,
// and g_t = -sum_{j != t} g_j so target gradient never collapses and sum_j g_j == 0.
__global__ void synop_cross_entropy_fwd_bwd_f32(
    const float* __restrict__ logits,
    const unsigned int* __restrict__ targets,
    float* __restrict__ dlogits,
    float* __restrict__ row_losses,
    unsigned long long rows,
    unsigned long long vocab
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= rows) return;
    unsigned long long base = r * vocab;
    const float* xrow = logits + base;
    float* grow = dlogits + base;
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    unsigned long long tgt = (unsigned long long)targets[r];
    if (tgt >= vocab) {
        for (unsigned long long j = threadIdx.x; j < vocab; j += blockDim.x) grow[j] = 0.0f;
        if (threadIdx.x == 0) row_losses[r] = 0.0f;
        return;
    }
    float z_t = xrow[tgt];

    float local_m = -3.402823466e+38f;
    for (unsigned long long j = threadIdx.x; j < vocab; j += blockDim.x) {
        if (j != tgt) {
            local_m = fmaxf(local_m, xrow[j] - z_t);
        }
    }
    local_m = warp_reduce_max(local_m);
    if (lane == 0) smem[wid] = local_m;
    __syncthreads();
    float m_other = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : -3.402823466e+38f;
    if (wid == 0) {
        m_other = warp_reduce_max(m_other);
        if (lane == 0) smem[0] = m_other;
    }
    __syncthreads();
    m_other = smem[0];

    float local_sum = 0.0f;
    if (vocab > 1 && m_other > -3.0e38f) {
        for (unsigned long long j = threadIdx.x; j < vocab; j += blockDim.x) {
            if (j != tgt) {
                local_sum += expf((xrow[j] - z_t) - m_other);
            }
        }
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[wid] = local_sum;
    __syncthreads();
    float sum_other = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        sum_other = warp_reduce_sum(sum_other);
        if (lane == 0) {
            float loss = (vocab > 1 && sum_other > 0.0f) ? synop_softplus_f32(m_other + logf(sum_other)) : 0.0f;
            smem[0] = loss;
            row_losses[r] = loss;
        }
    }
    __syncthreads();
    float loss = smem[0];
    float inv_n = 1.0f / (float)rows;

    float local_p_other = 0.0f;
    for (unsigned long long j = threadIdx.x; j < vocab; j += blockDim.x) {
        if (j != tgt) {
            float p_j = expf((xrow[j] - z_t) - loss);
            local_p_other += p_j;
            grow[j] = p_j * inv_n;
        }
    }
    local_p_other = warp_reduce_sum(local_p_other);
    if (lane == 0) smem[wid] = local_p_other;
    __syncthreads();
    float total_p_other = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        total_p_other = warp_reduce_sum(total_p_other);
        if (lane == 0) {
            grow[tgt] = -total_p_other * inv_n;
        }
    }
}

// 18. Fused Decoupled Weight-Decay AdamW Parameter Update (in-place on GPU).
__global__ void synop_adamw_step_f32(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    unsigned long long n,
    unsigned long long lr_bits,
    unsigned long long b1_bits,
    unsigned long long b2_bits,
    unsigned long long eps_bits,
    unsigned long long bc1_bits,
    unsigned long long bc2_bits,
    unsigned long long decay_mul_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_bits);
    float b1 = __uint_as_float((unsigned int)b1_bits);
    float b2 = __uint_as_float((unsigned int)b2_bits);
    float eps = __uint_as_float((unsigned int)eps_bits);
    float bc1 = __uint_as_float((unsigned int)bc1_bits);
    float bc2 = __uint_as_float((unsigned int)bc2_bits);
    float decay_mul = __uint_as_float((unsigned int)decay_mul_bits);

    float g = grad[i];
    float m_new = b1 * m[i] + (1.0f - b1) * g;
    float v_new = b2 * v[i] + (1.0f - b2) * g * g;
    m[i] = m_new;
    v[i] = v_new;
    float m_hat = m_new / bc1;
    float v_hat = v_new / bc2;
    param[i] = param[i] * decay_mul - lr * m_hat / (sqrtf(v_hat) + eps);
}

// 19. Embedding lookup: table[V, D], ids[N] -> out[N, D].
__global__ void synop_embedding_f32(
    const float* __restrict__ table,
    const unsigned int* __restrict__ ids,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long d
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d) return;
    unsigned long long i = idx / d;
    unsigned long long j = idx % d;
    unsigned long long tok = (unsigned long long)ids[i];
    out[idx] = table[tok * d + j];
}

// 20. Embedding backward scatter-add: dout[N, D], ids[N] -> dtable[V, D] (pre-zeroed).
__global__ void synop_embedding_bwd_f32(
    const float* __restrict__ dout,
    const unsigned int* __restrict__ ids,
    float* __restrict__ dtable,
    unsigned long long n,
    unsigned long long d
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * d) return;
    unsigned long long i = idx / d;
    unsigned long long j = idx % d;
    unsigned long long tok = (unsigned long long)ids[i];
    atomicAdd(&dtable[tok * d + j], dout[idx]);
}

// 21. In-place KV-Cache update: cache[B, H_kv, MaxSeq, D][:, :, pos_offset..pos_offset+S_new, :] = new_kv.
__global__ void synop_kv_cache_update_f32(
    float* __restrict__ cache,
    const float* __restrict__ new_kv,
    unsigned long long bh_total,
    unsigned long long max_seq,
    unsigned long long s_new,
    unsigned long long head_dim,
    unsigned long long pos_offset
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = bh_total * s_new * head_dim;
    if (idx >= total) return;
    unsigned long long d = idx % head_dim;
    unsigned long long t = idx / head_dim;
    unsigned long long si = t % s_new;
    unsigned long long bh = t / s_new;
    unsigned long long dst_idx = ((bh * max_seq + pos_offset + si) * head_dim) + d;
    cache[dst_idx] = new_kv[idx];
}

// 22. Contiguous KV-Cache prefix slice: out[B, H_kv, valid_len, D] = cache[:, :, 0..valid_len, :].
__global__ void synop_kv_cache_slice_f32(
    const float* __restrict__ cache,
    float* __restrict__ out,
    unsigned long long bh_total,
    unsigned long long max_seq,
    unsigned long long valid_len,
    unsigned long long head_dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = bh_total * valid_len * head_dim;
    if (idx >= total) return;
    unsigned long long d = idx % head_dim;
    unsigned long long t = idx / head_dim;
    unsigned long long si = t % valid_len;
    unsigned long long bh = t / valid_len;
    unsigned long long src_idx = ((bh * max_seq + si) * head_dim) + d;
    out[idx] = cache[src_idx];
}

// 23. Device-side Zero Fill (eliminates H2D copy + stream sync on GPU).
__global__ void synop_zero_f32(float* __restrict__ dst, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

// 24. In-place Tensor Scaling (for GPU-resident clip_grad_norm_ & micro-batch averaging).
__global__ void synop_scale_inplace_f32(
    float* __restrict__ dst,
    unsigned long long n,
    unsigned long long scale_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= __uint_as_float((unsigned int)scale_bits);
}

__global__ void synop_add_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// 25. Partial Sum-of-Squares Block Reduction (for GPU-resident L2 norm).
__global__ void synop_sum_sq_f32(
    const float* __restrict__ src,
    float* __restrict__ partial,
    unsigned long long n
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    float local = 0.0f;
    for (unsigned long long i = tid; i < n; i += stride) {
        float v = src[i];
        local = fmaf(v, v, local);
    }
    local = warp_reduce_sum(local);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local;
    __syncthreads();
    float tot = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        tot = warp_reduce_sum(tot);
        if (lane == 0) partial[blockIdx.x] = tot;
    }
}

// 26. Batched Weight-Only GGUF Q4_0 Linear: y[m_rows, out_features] = x[m_rows, K] @ W_q4[out_features, K]^T.
__global__ void synop_gemm_q4_0_f32(
    const unsigned char* __restrict__ w_q4,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned long long m_rows,
    unsigned long long out_features,
    unsigned long long blocks_per_row
) {
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long out_col = (unsigned long long)blockIdx.x * 4ULL + warp_id;
    unsigned long long tok_row = (unsigned long long)blockIdx.y;
    if (out_col >= out_features || tok_row >= m_rows) return;

    const unsigned char* row_ptr = w_q4 + out_col * blocks_per_row * 18ULL;
    const float* x_row = x + tok_row * blocks_per_row * 32ULL;
    float acc = 0.0f;
    for (unsigned long long b = lane; b < blocks_per_row; b += 32ULL) {
        const unsigned char* bp = row_ptr + b * 18ULL;
        float d = synop_f16_to_f32((unsigned short)(bp[0]) | ((unsigned short)(bp[1]) << 8));
        const float* xp = x_row + b * 32ULL;
        float local = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            unsigned char byte = bp[2 + j];
            float q0 = (float)((int)(byte & 0x0Fu) - 8);
            float q1 = (float)((int)((byte >> 4) & 0x0Fu) - 8);
            local = fmaf(q0, xp[j], local);
            local = fmaf(q1, xp[j + 16], local);
        }
        acc = fmaf(d, local, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) y[tok_row * out_features + out_col] = acc;
}

// 27. Out-of-place single-pass F32 scale: out[i] = x[i] * scale (zero D2D CoW copy).
__global__ void synop_scale_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long scale_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = __uint_as_float((unsigned int)scale_bits);
    out[i] = x[i] * s;
}

// 28. Fused out-of-place AXPY: out[i] = y[i] + alpha * x[i].
__global__ void synop_axpy_out_f32(
    const float* __restrict__ y,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long alpha_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float alpha = __uint_as_float((unsigned int)alpha_bits);
    out[i] = fmaf(alpha, x[i], y[i]);
}

// 29. Fused in-place RK4 step combine: y[i] += sixth_h * (k1[i] + 2*(k2[i] + k3[i]) + k4[i]).
__global__ void synop_rk4_combine_inplace_f32(
    float* __restrict__ y,
    const float* __restrict__ k1,
    const float* __restrict__ k2,
    const float* __restrict__ k3,
    const float* __restrict__ k4,
    unsigned long long n,
    unsigned long long sixth_h_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = __uint_as_float((unsigned int)sixth_h_bits);
    float sum_k = k1[i] + 2.0f * (k2[i] + k3[i]) + k4[i];
    y[i] = fmaf(s, sum_k, y[i]);
}


// 30. All-DType device finiteness & MaskSafe validator (covers all 33 ScalarDTypes on GPU
//     with only 8 bytes D2H fault readback: fault[0] = {0:OK, 1:NaN, 2:+Inf, 3:-Inf}, fault[1] = idx).
static __device__ __forceinline__ unsigned int synop_classify_f16_u16(unsigned short bits) {
    if ((bits & 0x7C00u) != 0x7C00u) return 0u;
    if ((bits & 0x03FFu) != 0u) return 1u;
    return ((bits & 0x8000u) == 0u) ? 2u : 3u;
}
static __device__ __forceinline__ unsigned int synop_classify_bf16_u16(unsigned short bits) {
    if ((bits & 0x7F80u) != 0x7F80u) return 0u;
    if ((bits & 0x007Fu) != 0u) return 1u;
    return ((bits & 0x8000u) == 0u) ? 2u : 3u;
}
static __device__ __forceinline__ unsigned int synop_classify_f32_u32(unsigned int bits) {
    if ((bits & 0x7F800000u) != 0x7F800000u) return 0u;
    if ((bits & 0x007FFFFFu) != 0u) return 1u;
    return ((bits & 0x80000000u) == 0u) ? 2u : 3u;
}
static __device__ __forceinline__ unsigned int synop_classify_f64_u64(unsigned long long bits) {
    if ((bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL) return 0u;
    if ((bits & 0x000FFFFFFFFFFFFFULL) != 0ULL) return 1u;
    return ((bits & 0x8000000000000000ULL) == 0ULL) ? 2u : 3u;
}
static __device__ __forceinline__ unsigned int synop_classify_f128_u64pair(unsigned long long lo, unsigned long long hi) {
    unsigned long long exp = (hi >> 48) & 0x7FFFULL;
    if (exp != 0x7FFFULL) return 0u;
    if (lo != 0ULL || (hi & 0x0000FFFFFFFFFFFFULL) != 0ULL) return 1u;
    return ((hi >> 63) == 0ULL) ? 2u : 3u;
}
static __device__ __forceinline__ unsigned int synop_classify_fp8_u8(unsigned int dtype_tag, unsigned char b) {
    unsigned char a = b & 0x7Fu;
    if (dtype_tag == 32u) return (a == 0x7Fu) ? 1u : 0u; // F8E4M3FN
    if (dtype_tag == 33u) { // F8E5M2
        if (a > 0x7Cu) return 1u;
        if (b == 0x7Cu) return 2u;
        if (b == 0xFCu) return 3u;
        return 0u;
    }
    if (dtype_tag == 34u || dtype_tag == 35u || dtype_tag == 40u) return (b == 0x80u) ? 1u : 0u; // FNUZ
    if (dtype_tag == 36u || dtype_tag == 37u) return (b == 0xFFu) ? 1u : 0u; // F8E8M0FNU / F8E5M3FNU
    if (dtype_tag == 38u) { // F8E3M4
        if (a > 0x70u) return 1u;
        if (b == 0x70u) return 2u;
        if (b == 0xF0u) return 3u;
        return 0u;
    }
    if (dtype_tag == 39u) { // F8E4M3
        if (a > 0x78u) return 1u;
        if (b == 0x78u) return 2u;
        if (b == 0xF8u) return 3u;
        return 0u;
    }
    return 0u;
}

__global__ void synop_check_finite_dense(
    const unsigned char* __restrict__ data,
    unsigned int* __restrict__ fault_out,
    unsigned long long numel,
    unsigned long long dtype_tag,
    unsigned long long allow_neg_inf
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    unsigned int tag = (unsigned int)dtype_tag;
    unsigned int kind = 0u;
    if (tag == 16u) { // F16
        unsigned short bits = ((const unsigned short*)data)[i];
        kind = synop_classify_f16_u16(bits);
    } else if (tag == 17u) { // BF16
        unsigned short bits = ((const unsigned short*)data)[i];
        kind = synop_classify_bf16_u16(bits);
    } else if (tag == 18u || tag == 19u) { // TF32 / F32
        unsigned int bits = ((const unsigned int*)data)[i];
        kind = synop_classify_f32_u32(bits);
    } else if (tag == 20u) { // F64
        unsigned long long bits = ((const unsigned long long*)data)[i];
        kind = synop_classify_f64_u64(bits);
    } else if (tag == 21u) { // F128
        const unsigned long long* p = ((const unsigned long long*)data) + i * 2ULL;
        kind = synop_classify_f128_u64pair(p[0], p[1]);
    } else if (tag >= 32u && tag <= 40u) { // All 9 FP8 variants
        kind = synop_classify_fp8_u8(tag, data[i]);
    } else if (tag == 46u) { // BC32 (2x BF16)
        const unsigned short* p = ((const unsigned short*)data) + i * 2ULL;
        kind = synop_classify_bf16_u16(p[0]);
        if (kind == 0u) kind = synop_classify_bf16_u16(p[1]);
    } else if (tag == 47u) { // C32 (2x F16)
        const unsigned short* p = ((const unsigned short*)data) + i * 2ULL;
        kind = synop_classify_f16_u16(p[0]);
        if (kind == 0u) kind = synop_classify_f16_u16(p[1]);
    } else if (tag == 48u) { // C64 (2x F32)
        const unsigned int* p = ((const unsigned int*)data) + i * 2ULL;
        kind = synop_classify_f32_u32(p[0]);
        if (kind == 0u) kind = synop_classify_f32_u32(p[1]);
    } else if (tag == 49u) { // C128 (2x F64)
        const unsigned long long* p = ((const unsigned long long*)data) + i * 2ULL;
        kind = synop_classify_f64_u64(p[0]);
        if (kind == 0u) kind = synop_classify_f64_u64(p[1]);
    } else if (tag == 50u) { // C256 (2x F128)
        const unsigned long long* p = ((const unsigned long long*)data) + i * 4ULL;
        kind = synop_classify_f128_u64pair(p[0], p[1]);
        if (kind == 0u) kind = synop_classify_f128_u64pair(p[2], p[3]);
    }
    if (kind != 0u && !(allow_neg_inf != 0ULL && kind == 3u)) {
        if (atomicCAS(&fault_out[0], 0u, kind) == 0u) {
            fault_out[1] = (unsigned int)i;
        }
    }
}

} // extern "C"
