//! Fused NVIDIA CUDA C++ kernels compiled via NVRTC (`libnvrtc.so.12`) for exact target SM
//! + `cuBLASLt` Tensor Core GEMM dispatch.

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const CUDA_L1_KERNELS_SRC: &str = r#"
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

} // extern "C"
"#;

fn compile_cuda_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_kernel(entry, |dev| {
        let spec = KernelSpec::new(
            entry,
            entry,
            DeviceKind::CUDA,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            CUDA_L1_KERNELS_SRC.as_bytes(),
        );
        dev.compile_kernel(&spec)
    })
}

pub fn cuda_rmsnorm_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    out: &mut DenseTensor,
    rstd_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let hidden = x.dims()[x.rank() - 1];
    let rows = x.numel() / hidden;
    let kern = compile_cuda_fn(ctx, "synop_rmsnorm_f32")?;
    let (rstd_buf, has_rstd): (&dyn DeviceBuffer, u64) = match rstd_out {
        Some(rt) => (rt.buffer(), 1),
        None => (out.buffer(), 0),
    };
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), weight.buffer(), out.buffer(), rstd_buf];
    let scalars = [
        rows as u64,
        hidden as u64,
        eps.to_bits() as u64,
        has_rstd,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_rope_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    theta: f32,
    pos_offset: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let dims = x.dims();
    let (b, h, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    if d % 2 != 0 {
        return Err(ComputeError::InvalidArgument("RoPE head_dim must be even"));
    }
    let total_vecs = b * h * s;
    let total_pairs = total_vecs * (d / 2);
    let kern = compile_cuda_fn(ctx, "synop_rope_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [
        total_vecs as u64,
        s as u64,
        d as u64,
        theta.to_bits() as u64,
        pos_offset as u64,
    ];
    let grid = total_pairs.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_softmax_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = x.dims()[x.rank() - 1];
    let rows = x.numel() / cols;
    let kern = compile_cuda_fn(ctx, "synop_softmax_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [rows as u64, cols as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_swiglu_f32(
    ctx: &ComputeContext,
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let kern = compile_cuda_fn(ctx, "synop_swiglu_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [gate.buffer(), up.buffer(), out.buffer()];
    let scalars = [n as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_add_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let kern = compile_cuda_fn(ctx, "synop_add_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
    let scalars = [n as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

/// GPU MatMul powered by `cuBLASLt` (`libcublasLt.so.12`).
/// Supports 2D `[M, K] x [K, N]` and Transformer linear `[B..., M, K] x [K, N]` (or transposed `[N, K]`).
pub fn cuda_matmul_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let blas = ctx
        .cuda_blas()
        .ok_or(ComputeError::InvalidArgument("cuBLASLt unavailable on CUDA context"))?;
    let ra = a.rank();
    let rb = b.rank();
    let ad = a.dims();
    let bd = b.dims();
    let k = ad[ra - 1];
    let n = if transpose_b { bd[rb - 2] } else { bd[rb - 1] };
    if rb != 2 {
        return Err(ComputeError::InvalidArgument(
            "cuda_matmul_f32 currently requires 2D weight B (flattened batch M*B x K supported)",
        ));
    }
    let m_total = a.numel() / k;
    blas.gemm_row_major(
        ctx.stream().as_ref(),
        m_total,
        n,
        k,
        ScalarDType::F32,
        ScalarDType::F32,
        ScalarDType::F32,
        transpose_b,
        false, // strict IEEE FP32 so CPU & GPU match to < 1e-4
        1.0,
        a.buffer(),
        b.buffer(),
        0.0,
        out.buffer(),
        None,
        None,
    )?;
    Ok(())
}

/// Fused GPU FlashAttention Online-Softmax SDPA with zero-copy GQA, zero-copy KV-Cache striding,
/// bottom-right causal mask for chunked prefill & decode, and FP32 `ln` LSE.
#[allow(clippy::too_many_arguments)]
pub fn cuda_flash_sdpa_f32_strided(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    valid_kv_len: usize,
    is_causal: bool,
    scale: f32,
    out: &mut DenseTensor,
    lse_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, kv_stride) = (kd[1], kd[2]);
    if valid_kv_len > kv_stride {
        return Err(ComputeError::InvalidArgument("valid_kv_len exceeds KV cache stride"));
    }
    if d > 256 {
        return Err(ComputeError::InvalidArgument(
            "cuda_flash_sdpa_f32 supports head_dim <= 256",
        ));
    }
    let kern = compile_cuda_fn(ctx, "synop_flash_sdpa_f32")?;
    let (lse_buf, has_lse): (&dyn DeviceBuffer, u64) = match lse_out {
        Some(lt) => (lt.buffer(), 1),
        None => (out.buffer(), 0),
    };
    let bufs: [&dyn DeviceBuffer; 5] = [
        q.buffer(),
        k.buffer(),
        v.buffer(),
        out.buffer(),
        lse_buf,
    ];
    let scalars = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        s_q as u64,
        valid_kv_len as u64,
        kv_stride as u64,
        d as u64,
        scale.to_bits() as u64,
        if is_causal { 1 } else { 0 },
        has_lse,
    ];
    let total_rows = (b * h_q * s_q) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(total_rows, 32), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}


pub fn cuda_transpose_12_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims();
    let (b, d1, d2, d3) = (d[0], d[1], d[2], d[3]);
    let kern = compile_cuda_fn(ctx, "synop_transpose_12_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [b as u64, d1 as u64, d2 as u64, d3 as u64];
    let grid = x.numel().div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}


pub fn cuda_cast_f32_to_bf16(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &mut DenseTensor,
) -> ComputeResult<()> {
    let kern = compile_cuda_fn(ctx, "synop_f32_to_bf16")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [src.numel() as u64];
    let grid = src.numel().div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_cast_bf16_to_f32(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &mut DenseTensor,
) -> ComputeResult<()> {
    let kern = compile_cuda_fn(ctx, "synop_bf16_to_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [src.numel() as u64];
    let grid = src.numel().div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

/// General GPU MatMul:
/// - 2D/Linear (`b.rank() == 2 && !transpose_a`): uses `cuBLASLt` Tensor Core (`F32` & `BF16`!).
/// - 3D/4D batched or `transpose_a == true`: uses tiled 16×16 shared-mem `synop_bmm_f32` kernel!
pub fn cuda_matmul_general(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_a: bool,
    transpose_b: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let ra = a.rank();
    let rb = b.rank();
    let ad = a.dims();
    let bd = b.dims();
    let (m, k) = if transpose_a {
        (ad[ra - 1], ad[ra - 2])
    } else {
        (ad[ra - 2], ad[ra - 1])
    };
    let n = if transpose_b { bd[rb - 2] } else { bd[rb - 1] };

    // Fast path: cuBLASLt Tensor Core GEMM for 2D/linear F32 or BF16 when `!transpose_a`.
    if rb == 2 && !transpose_a {
        if let Some(blas) = ctx.cuda_blas() {
            let m_total = a.numel() / k;
            blas.gemm_row_major(
                ctx.stream().as_ref(),
                m_total,
                n,
                k,
                a.dtype(),
                b.dtype(),
                out.dtype(),
                transpose_b,
                false,
                1.0,
                a.buffer(),
                b.buffer(),
                0.0,
                out.buffer(),
                None,
                None,
            )?;
            return Ok(());
        }
    }

    if a.dtype() != ScalarDType::F32 || b.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(
            "3D/4D batched or transpose_a GPU matmul currently requires F32",
        ));
    }
    let batch_a = a.numel() / (m * k);
    let batch_b = b.numel() / (k * n);
    let batch_out = out.numel() / (m * n);
    let kern = compile_cuda_fn(ctx, "synop_bmm_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
    let scalars = [
        batch_out as u64,
        batch_a as u64,
        batch_b as u64,
        m as u64,
        n as u64,
        k as u64,
        if transpose_a { 1 } else { 0 },
        if transpose_b { 1 } else { 0 },
    ];
    let grid = LaunchGrid {
        grid: [n.div_ceil(16) as u32, m.div_ceil(16) as u32, batch_out as u32],
        block: [16, 16, 1],
        cluster_dims: [1, 1, 1],
        shared_mem_bytes: 0,
        flags: 0,
    };
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_rmsnorm_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dweight: &mut DenseTensor,
) -> ComputeResult<()> {
    let hidden = x.dims()[x.rank() - 1];
    let rows = x.numel() / hidden;

    let k_dx = compile_cuda_fn(ctx, "synop_rmsnorm_bwd_dx_f32")?;
    let bufs_dx: [&dyn DeviceBuffer; 5] = [
        dy.buffer(),
        x.buffer(),
        weight.buffer(),
        rstd.buffer(),
        dx.buffer(),
    ];
    let sc = [rows as u64, hidden as u64];
    let args_dx = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs_dx, &sc);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dx.as_ref(), &args_dx, &ctx.exec_ctx())?;

    let k_dw = compile_cuda_fn(ctx, "synop_rmsnorm_bwd_dw_f32")?;
    let bufs_dw: [&dyn DeviceBuffer; 4] = [dy.buffer(), x.buffer(), rstd.buffer(), dweight.buffer()];
    let args_dw = KernelArgs::new(LaunchGrid::new_1d(hidden as u32, 256), &bufs_dw, &sc);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dw.as_ref(), &args_dw, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_rope_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    theta: f32,
    pos_offset: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dims = dy.dims();
    let (b, h, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    let total_vecs = b * h * s;
    let total_pairs = total_vecs * (d / 2);
    let kern = compile_cuda_fn(ctx, "synop_rope_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dx.buffer()];
    let scalars = [
        total_vecs as u64,
        s as u64,
        d as u64,
        theta.to_bits() as u64,
        pos_offset as u64,
    ];
    let grid = total_pairs.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_softmax_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    y: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = y.dims()[y.rank() - 1];
    let rows = y.numel() / cols;
    let kern = compile_cuda_fn(ctx, "synop_softmax_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), y.buffer(), dx.buffer()];
    let scalars = [rows as u64, cols as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_swiglu_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
    dgate: &mut DenseTensor,
    dup: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let kern = compile_cuda_fn(ctx, "synop_swiglu_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        dy.buffer(),
        gate.buffer(),
        up.buffer(),
        dgate.buffer(),
        dup.buffer(),
    ];
    let scalars = [n as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_flash_sdpa_bwd_f32(
    ctx: &ComputeContext,
    do_t: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    o: &DenseTensor,
    lse: &DenseTensor,
    is_causal: bool,
    scale: f32,
    dq: &mut DenseTensor,
    dk: &mut DenseTensor,
    dv: &mut DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_kv) = (kd[1], kd[2]);
    let scalars = [
        b as u64,
        h_q as u64,
        h_kv as u64,
        s_q as u64,
        s_kv as u64,
        d as u64,
        scale.to_bits() as u64,
        if is_causal { 1 } else { 0 },
    ];

    let k_dq = compile_cuda_fn(ctx, "synop_flash_sdpa_bwd_dq_f32")?;
    let bufs_dq: [&dyn DeviceBuffer; 7] = [
        do_t.buffer(),
        q.buffer(),
        k.buffer(),
        v.buffer(),
        o.buffer(),
        lse.buffer(),
        dq.buffer(),
    ];
    let args_dq = KernelArgs::new(
        LaunchGrid::new_1d((b * h_q * s_q) as u32, 32),
        &bufs_dq,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dq.as_ref(), &args_dq, &ctx.exec_ctx())?;

    let k_dkv = compile_cuda_fn(ctx, "synop_flash_sdpa_bwd_dkv_f32")?;
    let bufs_dkv: [&dyn DeviceBuffer; 8] = [
        do_t.buffer(),
        q.buffer(),
        k.buffer(),
        v.buffer(),
        o.buffer(),
        lse.buffer(),
        dk.buffer(),
        dv.buffer(),
    ];
    let args_dkv = KernelArgs::new(
        LaunchGrid::new_1d((b * h_kv * s_kv) as u32, 32),
        &bufs_dkv,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dkv.as_ref(), &args_dkv, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_cross_entropy_fwd_bwd_f32(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &DenseTensor,
    dlogits: &mut DenseTensor,
) -> ComputeResult<f32> {
    let dims = logits.dims();
    let (rows, vocab) = (dims[0], dims[1]);
    let row_losses = DenseTensor::allocate(ctx, &[rows as i64], ScalarDType::F32)?;
    let kern = compile_cuda_fn(ctx, "synop_cross_entropy_fwd_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        logits.buffer(),
        targets.buffer(),
        dlogits.buffer(),
        row_losses.buffer(),
    ];
    let scalars = [rows as u64, vocab as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    let host_losses = row_losses.to_f32_vec(ctx)?;
    Ok(host_losses.iter().sum::<f32>() / (rows as f32))
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adamw_step_f32(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> ComputeResult<()> {
    let n = param.numel();
    let bc1 = 1.0f32 - beta1.powi(step as i32);
    let bc2 = 1.0f32 - beta2.powi(step as i32);
    let decay_mul = 1.0f32 - lr * weight_decay;

    let kern = compile_cuda_fn(ctx, "synop_adamw_step_f32")?;
    let bufs: [&dyn DeviceBuffer; 4] = [param.buffer(), grad.buffer(), m.buffer(), v.buffer()];
    let scalars = [
        n as u64,
        lr.to_bits() as u64,
        beta1.to_bits() as u64,
        beta2.to_bits() as u64,
        eps.to_bits() as u64,
        bc1.to_bits() as u64,
        bc2.to_bits() as u64,
        decay_mul.to_bits() as u64,
    ];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}


pub fn cuda_embedding_f32(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = ids.numel();
    let d = table.dims()[1];
    let kern = compile_cuda_fn(ctx, "synop_embedding_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [table.buffer(), ids.buffer(), out.buffer()];
    let scalars = [n as u64, d as u64];
    let grid = (n * d).div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_embedding_bwd_f32(
    ctx: &ComputeContext,
    dout: &DenseTensor,
    ids: &DenseTensor,
    dtable: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = ids.numel();
    let d = dtable.dims()[1];
    let kern = compile_cuda_fn(ctx, "synop_embedding_bwd_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dout.buffer(), ids.buffer(), dtable.buffer()];
    let scalars = [n as u64, d as u64];
    let grid = (n * d).div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_kv_cache_update_f32(
    ctx: &ComputeContext,
    cache: &mut DenseTensor,
    new_kv: &DenseTensor,
    pos_offset: usize,
) -> ComputeResult<()> {
    let cd = cache.dims();
    let nd = new_kv.dims();
    let (b, h_kv, max_s, d) = (cd[0], cd[1], cd[2], cd[3]);
    let s_new = nd[2];
    if pos_offset + s_new > max_s {
        return Err(ComputeError::InvalidArgument("KV cache overflow"));
    }
    let bh = b * h_kv;
    let kern = compile_cuda_fn(ctx, "synop_kv_cache_update_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [cache.buffer(), new_kv.buffer()];
    let scalars = [
        bh as u64,
        max_s as u64,
        s_new as u64,
        d as u64,
        pos_offset as u64,
    ];
    let grid = (bh * s_new * d).div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_kv_cache_slice_f32(
    ctx: &ComputeContext,
    cache: &DenseTensor,
    valid_len: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cd = cache.dims();
    let (b, h_kv, max_s, d) = (cd[0], cd[1], cd[2], cd[3]);
    let bh = b * h_kv;
    let kern = compile_cuda_fn(ctx, "synop_kv_cache_slice_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [cache.buffer(), out.buffer()];
    let scalars = [bh as u64, max_s as u64, valid_len as u64, d as u64];
    let grid = (bh * valid_len * d).div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_zero_f32(ctx: &ComputeContext, dst: &mut DenseTensor) -> ComputeResult<()> {
    let n = dst.numel();
    let kern = compile_cuda_fn(ctx, "synop_zero_f32")?;
    let bufs: [&dyn DeviceBuffer; 1] = [dst.buffer()];
    let scalars = [n as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_scale_inplace_f32(
    ctx: &ComputeContext,
    dst: &mut DenseTensor,
    scale: f32,
) -> ComputeResult<()> {
    let n = dst.numel();
    let kern = compile_cuda_fn(ctx, "synop_scale_inplace_f32")?;
    let bufs: [&dyn DeviceBuffer; 1] = [dst.buffer()];
    let scalars = [n as u64, scale.to_bits() as u64];
    let grid = n.div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_l2_norm_sq_f32(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<f64> {
    let n = x.numel();
    if n == 0 {
        return Ok(0.0);
    }
    let blocks = n.div_ceil(256).min(64);
    let partial = DenseTensor::allocate(ctx, &[blocks as i64], synop_dtype::ScalarDType::F32)?;
    let kern = compile_cuda_fn(ctx, "synop_sum_sq_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), partial.buffer()];
    let scalars = [n as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(blocks as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    let host = partial.to_f32_vec(ctx)?;
    Ok(host.into_iter().map(|v| v as f64).sum())
}

pub fn cuda_quantized_linear_q4_0(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &crate::tensor::QuantizedTensorQ4_0,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = w.in_features();
    let n = w.out_features();
    let m_rows = x.numel() / k;
    let blocks_per_row = k / 32;
    let kern = compile_cuda_fn(ctx, "synop_gemm_q4_0_f32")?;
    let bufs: [&dyn DeviceBuffer; 3] = [w.buffer(), x.buffer(), out.buffer()];
    let scalars = [m_rows as u64, n as u64, blocks_per_row as u64];
    let grid = LaunchGrid {
        grid: [n.div_ceil(4) as u32, m_rows as u32, 1],
        block: [128, 1, 1],
        cluster_dims: [1, 1, 1],
        shared_mem_bytes: 0,
        flags: 0,
    };
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
