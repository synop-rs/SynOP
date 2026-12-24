//! L1 fused CUDA NVRTC kernel source string.

pub(super) const CUDA_L1_KERNELS_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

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

// 3. Numerically stable warp-shuffle Softmax: 1 block per row (256 threads).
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
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;

    float local_max = -3.402823466e+38f;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        local_max = fmaxf(local_max, xrow[j]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    float row_max = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : -3.402823466e+38f;
    if (wid == 0) {
        row_max = warp_reduce_max(row_max);
        if (lane == 0) smem[0] = row_max;
    }
    __syncthreads();
    row_max = smem[0];

    float local_sum = 0.0f;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float e = expf(xrow[j] - row_max);
        yrow[j] = e;
        local_sum += e;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[wid] = local_sum;
    __syncthreads();
    float row_sum = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        row_sum = warp_reduce_sum(row_sum);
        if (lane == 0) smem[0] = 1.0f / row_sum;
    }
    __syncthreads();
    float inv_sum = smem[0];
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        yrow[j] *= inv_sum;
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
            float e = expf(vals[c] - row_max);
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

__device__ __forceinline__ unsigned short synop_f32_to_bf16_rn(float v) {
    unsigned int u = __float_as_uint(v);
    unsigned int lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return (unsigned short)(u >> 16);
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
            float e = expf(vals[c] - row_max);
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

__device__ __forceinline__ unsigned int synop_pack_bf16x2(float a, float b) {
#if __CUDA_ARCH__ >= 800
    unsigned int out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    unsigned int lo = (unsigned int)synop_f32_to_bf16_rn(a);
    unsigned int hi = (unsigned int)synop_f32_to_bf16_rn(b);
    return lo | (hi << 16);
#endif
}

__device__ __forceinline__ unsigned int synop_pack_f16x2(float a, float b) {
#if __CUDA_ARCH__ >= 530
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    unsigned short lo, hi;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lo) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(b));
    return ((unsigned int)lo) | (((unsigned int)hi) << 16);
#endif
}

__device__ __forceinline__ float synop_ex2_approx(float x) {
#if __CUDA_ARCH__ >= 800
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ void synop_ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr
) {
#if __CUDA_ARCH__ >= 800
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    r0 = 0U; r1 = 0U; r2 = 0U; r3 = 0U;
#endif
}

__device__ __forceinline__ void synop_ldmatrix_x4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr
) {
#if __CUDA_ARCH__ >= 800
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    r0 = 0U; r1 = 0U; r2 = 0U; r3 = 0U;
#endif
}

__device__ __forceinline__ void synop_ldmatrix_x2_trans(
    unsigned int& r0, unsigned int& r1, const void* smem_ptr
) {
#if __CUDA_ARCH__ >= 800
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
#else
    r0 = 0U; r1 = 0U;
#endif
}

__device__ __forceinline__ void synop_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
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

__device__ __forceinline__ void synop_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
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

__device__ __forceinline__ void synop_cp_async_cg_16(void* smem_dst, const void* gmem_src, bool valid) {
#if __CUDA_ARCH__ >= 800
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_dst));
    int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory"
    );
#else
    if (valid) {
        *(uint4*)smem_dst = *(const uint4*)gmem_src;
    } else {
        *(uint4*)smem_dst = make_uint4(0U, 0U, 0U, 0U);
    }
#endif
}

__device__ __forceinline__ void synop_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void synop_cp_async_wait0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void synop_cp_async_wait1() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

// 3e. Fused Single-Kernel FlashAttention-2/FA4 BF16 & F16 Warp-MMA with 2-Stage cp.async.cg Double Buffering!
//     CTA = 4 warps (128 threads), Br = 64 Q rows (16/warp), Bc = 32 KV rows, Q resident in registers.
} // extern "C" (C++ template helper)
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

template <int HEAD_DIM, bool EXACT_D, bool IS_F16 = false, bool IS_FP8 = false>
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
    unsigned long long actual_d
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
    int stage = 0;
    if (max_kv > 0ULL) {
        if (TWO_STAGE_KV) {
            issue_kv_tile(0ULL, 0);
        } else {
            issue_k_tile(0ULL, sm_k0);
        }
        synop_cp_async_wait0();
        __syncthreads();
    }
    for (unsigned long long kv_start = 0ULL; kv_start < max_kv; kv_start += 32ULL) {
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
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffU, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffU, tile_m1, 2));
            tile_m0 *= scale_log2;
            tile_m1 *= scale_log2;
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

    // 3. Normalize O and store BF16 output + F32 ln-LSE (convert m from log2 back to ln!)
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const float LN2 = 0.6931471805599453f;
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

// 3g. Native BF16 RMSNorm (exact FP32 variance in registers, BF16 I/O -> 0 cast overhead, 2x less HBM!)
__device__ __forceinline__ float synop_bf16_bits_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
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
        float v = synop_bf16_bits_to_f32(xr[j]);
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
        float v = synop_bf16_bits_to_f32(xr[j]) * inv_rms * synop_bf16_bits_to_f32(w[j]);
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

// 3b. Shared-Memory Tiled FlashAttention-2 Forward (BQ=8 warps = 256 threads, BK=32 KV tile, D<=128).
//     8 warps share each 32xD K/V tile in SMEM (8x HBM traffic reduction) and rescale online softmax
//     only ONCE per 32-key tile instead of every key!
__global__ void synop_flash_sdpa_tiled_f32(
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
    __shared__ float smem_k[32 * 128];
    __shared__ float smem_v[32 * 128];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..7 (BQ = 8 Q-rows per block)
    int lane = tid & 31;      // 0..31

    unsigned long long q_tiles = (s_q + 7ULL) / 8ULL;
    unsigned long long bh = (unsigned long long)blockIdx.x / q_tiles;
    unsigned long long q_tile_idx = (unsigned long long)blockIdx.x % q_tiles;
    if (bh >= b_size * h_q) return;

    unsigned long long hq = bh % h_q;
    unsigned long long bi = bh / h_q;
    unsigned long long gqa = h_q / h_kv;
    unsigned long long hkv = hq / gqa;
    float scale = __uint_as_float((unsigned int)scale_bits);

    unsigned long long q_tile_start = q_tile_idx * 8ULL;
    unsigned long long qi = q_tile_start + (unsigned long long)warp_id;
    bool q_valid = (qi < s_q);

    const float* q_ptr = Q + ((bi * h_q + hq) * s_q + (q_valid ? qi : 0ULL)) * head_dim;
    const float* k_head = K + (bi * h_kv + hkv) * kv_stride * head_dim;
    const float* v_head = V + (bi * h_kv + hkv) * kv_stride * head_dim;
    float* o_ptr = O + ((bi * h_q + hq) * s_q + (q_valid ? qi : 0ULL)) * head_dim;

    unsigned long long causal_offset = (s_kv >= s_q) ? (s_kv - s_q) : 0ULL;
    unsigned long long max_q_in_block = (q_tile_start + 7ULL < s_q) ? (q_tile_start + 7ULL) : (s_q - 1ULL);
    unsigned long long block_max_kv = is_causal
        ? ((max_q_in_block + 1ULL + causal_offset < s_kv) ? (max_q_in_block + 1ULL + causal_offset) : s_kv)
        : s_kv;
    unsigned long long my_max_kv = is_causal
        ? ((qi + 1ULL + causal_offset < s_kv) ? (qi + 1ULL + causal_offset) : s_kv)
        : s_kv;

    int steps = (int)((head_dim + 31ULL) / 32ULL); // <= 4 for head_dim <= 128
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_valid) {
        for (int s = 0; s < steps; s++) {
            unsigned long long d_idx = (unsigned long long)s * 32ULL + (unsigned long long)lane;
            if (d_idx < head_dim) q_reg[s] = q_ptr[d_idx];
        }
    }

    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    for (unsigned long long kv_start = 0; kv_start < block_max_kv; kv_start += 32ULL) {
        unsigned long long tile_len = (kv_start + 32ULL <= block_max_kv) ? 32ULL : (block_max_kv - kv_start);
        unsigned long long total_tile_elems = tile_len * head_dim;
        for (unsigned long long idx = (unsigned long long)tid; idx < total_tile_elems; idx += 256ULL) {
            unsigned long long t = idx / head_dim;
            unsigned long long d = idx % head_dim;
            unsigned long long src_off = (kv_start + t) * head_dim + d;
            smem_k[t * 128ULL + d] = k_head[src_off];
            smem_v[t * 128ULL + d] = v_head[src_off];
        }
        __syncthreads();

        if (q_valid && kv_start < my_max_kv) {
            unsigned long long my_tile_len = (kv_start + tile_len <= my_max_kv) ? tile_len : (my_max_kv - kv_start);
            float scores[32];
            float m_tile = -3.402823466e+38f;
            for (unsigned long long t = 0; t < my_tile_len; t++) {
                const float* k_row = &smem_k[t * 128ULL];
                float partial = 0.0f;
                for (int s = 0; s < steps; s++) {
                    unsigned long long d_idx = (unsigned long long)s * 32ULL + (unsigned long long)lane;
                    if (d_idx < head_dim) partial += q_reg[s] * k_row[d_idx];
                }
                float dot = warp_reduce_sum(partial);
                dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
                float sc = dot * scale;
                scores[t] = sc;
                m_tile = fmaxf(m_tile, sc);
            }
            float m_new = fmaxf(m_i, m_tile);
            float alpha = (m_i > -1.0e37f) ? expf(m_i - m_new) : 0.0f;
            for (int s = 0; s < steps; s++) {
                acc[s] *= alpha;
            }
            float l_tile = 0.0f;
            for (unsigned long long t = 0; t < my_tile_len; t++) {
                float p = expf(scores[t] - m_new);
                l_tile += p;
                const float* v_row = &smem_v[t * 128ULL];
                for (int s = 0; s < steps; s++) {
                    unsigned long long d_idx = (unsigned long long)s * 32ULL + (unsigned long long)lane;
                    if (d_idx < head_dim) acc[s] += p * v_row[d_idx];
                }
            }
            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int s = 0; s < steps; s++) {
            unsigned long long d_idx = (unsigned long long)s * 32ULL + (unsigned long long)lane;
            if (d_idx < head_dim) o_ptr[d_idx] = acc[s] * inv_l;
        }
        if (has_lse && lane == 0) {
            unsigned long long row = bh * s_q + qi;
            LSE[row] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -3.402823466e+38f;
        }
    }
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

// 14. Softmax Backward: dx = y * (dy - dot(dy, y)).
__global__ void synop_softmax_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ y,
    float* __restrict__ dx,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= rows) return;
    unsigned long long base = r * cols;
    float local_dot = 0.0f;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        local_dot += dy[base + j] * y[base + j];
    }
    local_dot = warp_reduce_sum(local_dot);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_dot;
    __syncthreads();
    float dot = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        dot = warp_reduce_sum(dot);
        if (lane == 0) smem[0] = dot;
    }
    __syncthreads();
    dot = smem[0];
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        dx[base + j] = y[base + j] * (dy[base + j] - dot);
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

// 17. Fused Cross-Entropy Forward + Backward: 1 block per row (256 threads).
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

    float local_max = -3.402823466e+38f;
    for (unsigned long long j = threadIdx.x; j < vocab; j += blockDim.x) {
        local_max = fmaxf(local_max, xrow[j]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    float rmax = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : -3.402823466e+38f;
    if (wid == 0) {
        rmax = warp_reduce_max(rmax);
        if (lane == 0) smem[0] = rmax;
    }
    __syncthreads();
    rmax = smem[0];

    float local_sum = 0.0f;
    for (unsigned long long j = threadIdx.x; j < vocab; j += blockDim.x) {
        float e = expf(xrow[j] - rmax);
        grow[j] = e;
        local_sum += e;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[wid] = local_sum;
    __syncthreads();
    float rsum = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    unsigned int tgt = targets[r];
    if (wid == 0) {
        rsum = warp_reduce_sum(rsum);
        if (lane == 0) {
            smem[0] = 1.0f / rsum;
            row_losses[r] = -(xrow[tgt] - rmax - logf(rsum));
        }
    }
    __syncthreads();
    float inv_sum = smem[0];
    float inv_n = 1.0f / (float)rows;
    for (unsigned long long j = threadIdx.x; j < vocab; j += blockDim.x) {
        float g = grow[j] * inv_sum;
        if (j == (unsigned long long)tgt) g -= 1.0f;
        grow[j] = g * inv_n;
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

__device__ __forceinline__ float decode_f16_le_q4(unsigned char lo, unsigned char hi) {
    unsigned int bits = (unsigned int)lo | ((unsigned int)hi << 8);
    unsigned int sign32 = (bits & 0x8000u) << 16;
    unsigned int exp16 = (bits >> 10) & 0x1Fu;
    unsigned int mant16 = bits & 0x03FFu;
    if (exp16 != 0u && exp16 != 31u) {
        return __int_as_float(sign32 | ((exp16 + 112u) << 23) | (mant16 << 13));
    }
    if (exp16 == 0u) {
        if (mant16 == 0u) return __int_as_float(sign32);
        unsigned int lz = __clz(mant16) - 21u;
        return __int_as_float(sign32 | ((113u - lz) << 23) | ((mant16 << (lz + 13u)) & 0x007FFFFFu));
    }
    if (mant16 == 0u) return __int_as_float(sign32 | 0x7F800000u);
    return __int_as_float(0x7FC00000u);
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
        float d = decode_f16_le_q4(bp[0], bp[1]);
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

} // extern "C"
"#;
