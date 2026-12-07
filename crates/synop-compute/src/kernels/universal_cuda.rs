//! Universal CUDA NVRTC Kernels (Forward + Backward) matching `universal_cpu.rs` bit-for-bit
//! on NVIDIA GPUs (RTX 6000 Ada SM 8.9+), with zero host fallbacks.

use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::universal_cpu::ActivationOp;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const CUDA_UNIVERSAL_KERNELS_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    v = warp_sum(v);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (wid == 0) {
        tot = warp_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

// 1. Universal 18-Activation Family Forward
__global__ void synop_u_act_fwd(
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned long long n,
    unsigned long long op,
    unsigned long long p1_bits,
    unsigned long long p2_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float p1 = __uint_as_float((unsigned int)p1_bits);
    float p2 = __uint_as_float((unsigned int)p2_bits);
    if (op == 0ULL) { y[i] = (v > 0.0f) ? v : 0.0f; }
    else if (op == 1ULL) {
        const float K = 0.7978845608f;
        y[i] = 0.5f * v * (1.0f + tanhf(K * (v + 0.044715f * v * v * v)));
    } else if (op == 2ULL) { y[i] = v / (1.0f + expf(-v)); }
    else if (op == 3ULL) { y[i] = 1.0f / (1.0f + expf(-v)); }
    else if (op == 4ULL) { y[i] = tanhf(v); }
    else if (op == 5ULL) { y[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f)); }
    else if (op == 6ULL) { y[i] = (v >= 0.0f) ? v : p1 * v; }
    else if (op == 7ULL) { y[i] = (v > 0.0f) ? v : p1 * (expf(v) - 1.0f); }
    else if (op == 8ULL) { y[i] = 1.050700987f * ((v > 0.0f) ? v : 1.673263242f * (expf(v) - 1.0f)); }
    else if (op == 9ULL) { y[i] = (v > 0.0f) ? v : p1 * (expf(v / p1) - 1.0f); }
    else if (op == 10ULL) { y[i] = fminf(fmaxf(v, 0.0f), 6.0f); }
    else if (op == 11ULL) { y[i] = (v <= -3.0f) ? 0.0f : ((v >= 3.0f) ? v : v * (v + 3.0f) / 6.0f); }
    else if (op == 12ULL) { y[i] = fminf(fmaxf((v + 3.0f) / 6.0f, 0.0f), 1.0f); }
    else if (op == 13ULL) { y[i] = fminf(fmaxf(v, p1), p2); }
    else if (op == 14ULL) {
        float sp = (v > 20.0f) ? v : logf(1.0f + expf(v));
        y[i] = v * tanhf(sp);
    } else if (op == 15ULL) {
        float bx = p1 * v;
        y[i] = (bx > p2) ? v : logf(1.0f + expf(bx)) / p1;
    } else if (op == 16ULL) { y[i] = v / (1.0f + fabsf(v)); }
    else { y[i] = (v >= 0.0f) ? -logf(1.0f + expf(-v)) : (v - logf(1.0f + expf(v))); }
}

// 2. Universal 18-Activation Family Backward
__global__ void synop_u_act_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dx,
    unsigned long long n,
    unsigned long long op,
    unsigned long long p1_bits,
    unsigned long long p2_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i], g = dy[i];
    float p1 = __uint_as_float((unsigned int)p1_bits);
    float p2 = __uint_as_float((unsigned int)p2_bits);
    if (op == 0ULL) { dx[i] = (v > 0.0f) ? g : 0.0f; }
    else if (op == 1ULL) {
        const float K = 0.7978845608f;
        float v2 = v * v;
        float th = tanhf(K * (v + 0.044715f * v2 * v));
        float dinner = K * (1.0f + 3.0f * 0.044715f * v2);
        dx[i] = g * (0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * dinner);
    } else if (op == 2ULL) {
        float s = 1.0f / (1.0f + expf(-v));
        dx[i] = g * s * (1.0f + v * (1.0f - s));
    } else if (op == 3ULL) {
        float s = 1.0f / (1.0f + expf(-v));
        dx[i] = g * s * (1.0f - s);
    } else if (op == 4ULL) {
        float t = tanhf(v);
        dx[i] = g * (1.0f - t * t);
    } else if (op == 5ULL) {
        float cdf = 0.5f * (1.0f + erff(v * 0.7071067811865475f));
        float pdf = 0.3989422804f * expf(-0.5f * v * v);
        dx[i] = g * (cdf + v * pdf);
    } else if (op == 6ULL) { dx[i] = (v >= 0.0f) ? g : g * p1; }
    else if (op == 7ULL) { dx[i] = (v > 0.0f) ? g : g * p1 * expf(v); }
    else if (op == 8ULL) { dx[i] = g * 1.050700987f * ((v > 0.0f) ? 1.0f : 1.673263242f * expf(v)); }
    else if (op == 9ULL) { dx[i] = (v > 0.0f) ? g : g * expf(v / p1); }
    else if (op == 10ULL) { dx[i] = (v > 0.0f && v < 6.0f) ? g : 0.0f; }
    else if (op == 11ULL) { dx[i] = (v <= -3.0f) ? 0.0f : ((v >= 3.0f) ? g : g * (2.0f * v + 3.0f) / 6.0f); }
    else if (op == 12ULL) { dx[i] = (v > -3.0f && v < 3.0f) ? (g / 6.0f) : 0.0f; }
    else if (op == 13ULL) { dx[i] = (v > p1 && v < p2) ? g : 0.0f; }
    else if (op == 14ULL) {
        float sp = (v > 20.0f) ? v : logf(1.0f + expf(v));
        float tsp = tanhf(sp);
        float sig = 1.0f / (1.0f + expf(-v));
        dx[i] = g * (tsp + v * (1.0f - tsp * tsp) * sig);
    } else if (op == 15ULL) {
        float bx = p1 * v;
        dx[i] = (bx > p2) ? g : g / (1.0f + expf(-bx));
    } else if (op == 16ULL) {
        float d = 1.0f + fabsf(v);
        dx[i] = g / (d * d);
    } else { dx[i] = g / (1.0f + expf(v)); }
}

__global__ void synop_u_sub(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}

__global__ void synop_u_mul(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

__global__ void synop_u_add_bias(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long c_dim,
    unsigned long long spatial_stride
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long c = (i / spatial_stride) % c_dim;
    out[i] = x[i] + bias[c];
}

__global__ void synop_u_bias_bwd(
    const float* __restrict__ dy,
    float* __restrict__ dbias,
    unsigned long long outer,
    unsigned long long c_dim,
    unsigned long long spatial_stride
) {
    unsigned long long c = (unsigned long long)blockIdx.x;
    if (c >= c_dim) return;
    unsigned long long total = outer * spatial_stride;
    float acc = 0.0f;
    for (unsigned long long t = threadIdx.x; t < total; t += blockDim.x) {
        unsigned long long o = t / spatial_stride;
        unsigned long long s = t % spatial_stride;
        acc += dy[(o * c_dim + c) * spatial_stride + s];
    }
    float tot = block_sum(acc);
    if (threadIdx.x == 0) dbias[c] = tot;
}

// Stateless Philox4x32-10 Dropout (bit-exact match to synop_dtype::Philox4x32::sample_unit_f32!)
__device__ __forceinline__ float philox_u01(unsigned long long seed, unsigned long long elem_idx) {
    unsigned int k0 = (unsigned int)(seed & 0xFFFFFFFFULL);
    unsigned int k1 = (unsigned int)(seed >> 32);
    unsigned long long blk_idx = elem_idx >> 2;
    unsigned int c0 = (unsigned int)(blk_idx & 0xFFFFFFFFULL);
    unsigned int c1 = (unsigned int)(blk_idx >> 32);
    unsigned int c2 = 0xD00DF00Du;
    unsigned int c3 = 0u;
    const unsigned int M0 = 0xD2511F53u;
    const unsigned int M1 = 0xCD9E8D57u;
    const unsigned int W0 = 0x9E3779B9u;
    const unsigned int W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        unsigned long long p0 = (unsigned long long)M0 * (unsigned long long)c0;
        unsigned long long p1 = (unsigned long long)M1 * (unsigned long long)c2;
        unsigned int nc0 = (unsigned int)(p1 >> 32) ^ c1 ^ k0;
        unsigned int nc1 = (unsigned int)p1;
        unsigned int nc2 = (unsigned int)(p0 >> 32) ^ c3 ^ k1;
        unsigned int nc3 = (unsigned int)p0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0; k1 += W1;
    }
    unsigned int lane = (unsigned int)(elem_idx & 3ULL);
    unsigned int word = (lane == 0u) ? c0 : ((lane == 1u) ? c1 : ((lane == 2u) ? c2 : c3));
    return ((float)(word >> 8)) * (1.0f / 16777216.0f);
}

__global__ void synop_u_dropout(
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned long long n,
    unsigned long long p_bits,
    unsigned long long seed
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float p = __uint_as_float((unsigned int)p_bits);
    float scale = (p < 1.0f) ? (1.0f / (1.0f - p)) : 0.0f;
    float u = philox_u01(seed, i);
    y[i] = (u >= p) ? (x[i] * scale) : 0.0f;
}

// 3. LayerNorm Forward & Backward
__global__ void synop_u_layernorm_fwd(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    unsigned long long rows,
    unsigned long long d,
    unsigned long long eps_bits
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= rows) return;
    unsigned long long base = r * d;
    float eps = __uint_as_float((unsigned int)eps_bits);
    float lsum = 0.0f;
    for (unsigned long long j = threadIdx.x; j < d; j += blockDim.x) lsum += x[base + j];
    float mean = block_sum(lsum) / (float)d;
    float lvar = 0.0f;
    for (unsigned long long j = threadIdx.x; j < d; j += blockDim.x) {
        float diff = x[base + j] - mean;
        lvar += diff * diff;
    }
    float rstd = rsqrtf(block_sum(lvar) / (float)d + eps);
    if (threadIdx.x == 0) { mean_out[r] = mean; rstd_out[r] = rstd; }
    for (unsigned long long j = threadIdx.x; j < d; j += blockDim.x) {
        y[base + j] = ((x[base + j] - mean) * rstd) * gamma[j] + beta[j];
    }
}

__global__ void synop_u_layernorm_bwd_dx(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float* __restrict__ dx,
    unsigned long long rows,
    unsigned long long d
) {
    unsigned long long r = (unsigned long long)blockIdx.x;
    if (r >= rows) return;
    unsigned long long base = r * d;
    float m = mean[r], inv = rstd[r];
    float s1 = 0.0f, s2 = 0.0f;
    for (unsigned long long j = threadIdx.x; j < d; j += blockDim.x) {
        float dy_g = dy[base + j] * gamma[j];
        float xhat = (x[base + j] - m) * inv;
        s1 += dy_g;
        s2 += dy_g * xhat;
    }
    float c1 = block_sum(s1) / (float)d;
    float c2 = block_sum(s2) / (float)d;
    for (unsigned long long j = threadIdx.x; j < d; j += blockDim.x) {
        float dy_g = dy[base + j] * gamma[j];
        float xhat = (x[base + j] - m) * inv;
        dx[base + j] = inv * (dy_g - c1 - xhat * c2);
    }
}

__global__ void synop_u_layernorm_bwd_dgb(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    unsigned long long rows,
    unsigned long long d
) {
    unsigned long long j = (unsigned long long)blockIdx.x;
    if (j >= d) return;
    float lg = 0.0f, lb = 0.0f;
    for (unsigned long long r = threadIdx.x; r < rows; r += blockDim.x) {
        unsigned long long idx = r * d + j;
        float xhat = (x[idx] - mean[r]) * rstd[r];
        lg += dy[idx] * xhat;
        lb += dy[idx];
    }
    float tg = block_sum(lg);
    float tb = block_sum(lb);
    if (threadIdx.x == 0) { dgamma[j] = tg; dbeta[j] = tb; }
}

// 4. GroupNorm Forward & Backward
__global__ void synop_u_groupnorm_fwd(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    unsigned long long n,
    unsigned long long c,
    unsigned long long spatial,
    unsigned long long num_groups,
    unsigned long long eps_bits
) {
    unsigned long long ng = (unsigned long long)blockIdx.x;
    if (ng >= n * num_groups) return;
    unsigned long long ni = ng / num_groups;
    unsigned long long gi = ng % num_groups;
    unsigned long long cpg = c / num_groups;
    unsigned long long ge = cpg * spatial;
    unsigned long long c_start = gi * cpg;
    float eps = __uint_as_float((unsigned int)eps_bits);

    float lsum = 0.0f;
    for (unsigned long long t = threadIdx.x; t < ge; t += blockDim.x) {
        unsigned long long ci = t / spatial;
        unsigned long long s = t % spatial;
        lsum += x[(ni * c + c_start + ci) * spatial + s];
    }
    float mean = block_sum(lsum) / (float)ge;
    float lvar = 0.0f;
    for (unsigned long long t = threadIdx.x; t < ge; t += blockDim.x) {
        unsigned long long ci = t / spatial;
        unsigned long long s = t % spatial;
        float diff = x[(ni * c + c_start + ci) * spatial + s] - mean;
        lvar += diff * diff;
    }
    float rstd = rsqrtf(block_sum(lvar) / (float)ge + eps);
    if (threadIdx.x == 0) { mean_out[ng] = mean; rstd_out[ng] = rstd; }
    for (unsigned long long t = threadIdx.x; t < ge; t += blockDim.x) {
        unsigned long long ci = t / spatial;
        unsigned long long s = t % spatial;
        unsigned long long ch = c_start + ci;
        unsigned long long idx = (ni * c + ch) * spatial + s;
        y[idx] = ((x[idx] - mean) * rstd) * gamma[ch] + beta[ch];
    }
}

__global__ void synop_u_groupnorm_bwd_dx(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float* __restrict__ dx,
    unsigned long long n,
    unsigned long long c,
    unsigned long long spatial,
    unsigned long long num_groups
) {
    unsigned long long ng = (unsigned long long)blockIdx.x;
    if (ng >= n * num_groups) return;
    unsigned long long ni = ng / num_groups;
    unsigned long long gi = ng % num_groups;
    unsigned long long cpg = c / num_groups;
    unsigned long long ge = cpg * spatial;
    unsigned long long c_start = gi * cpg;
    float m = mean[ng], inv = rstd[ng];

    float s1 = 0.0f, s2 = 0.0f;
    for (unsigned long long t = threadIdx.x; t < ge; t += blockDim.x) {
        unsigned long long ci = t / spatial;
        unsigned long long s = t % spatial;
        unsigned long long ch = c_start + ci;
        unsigned long long idx = (ni * c + ch) * spatial + s;
        float dy_g = dy[idx] * gamma[ch];
        float xhat = (x[idx] - m) * inv;
        s1 += dy_g;
        s2 += dy_g * xhat;
    }
    float c1 = block_sum(s1) / (float)ge;
    float c2 = block_sum(s2) / (float)ge;
    for (unsigned long long t = threadIdx.x; t < ge; t += blockDim.x) {
        unsigned long long ci = t / spatial;
        unsigned long long s = t % spatial;
        unsigned long long ch = c_start + ci;
        unsigned long long idx = (ni * c + ch) * spatial + s;
        float dy_g = dy[idx] * gamma[ch];
        float xhat = (x[idx] - m) * inv;
        dx[idx] = inv * (dy_g - c1 - xhat * c2);
    }
}

__global__ void synop_u_groupnorm_bwd_dgb(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    unsigned long long n,
    unsigned long long c,
    unsigned long long spatial,
    unsigned long long num_groups
) {
    unsigned long long ch = (unsigned long long)blockIdx.x;
    if (ch >= c) return;
    unsigned long long gi = ch / (c / num_groups);
    unsigned long long total = n * spatial;
    float lg = 0.0f, lb = 0.0f;
    for (unsigned long long t = threadIdx.x; t < total; t += blockDim.x) {
        unsigned long long ni = t / spatial;
        unsigned long long s = t % spatial;
        unsigned long long ng = ni * num_groups + gi;
        unsigned long long idx = (ni * c + ch) * spatial + s;
        float xhat = (x[idx] - mean[ng]) * rstd[ng];
        lg += dy[idx] * xhat;
        lb += dy[idx];
    }
    float tg = block_sum(lg);
    float tb = block_sum(lb);
    if (threadIdx.x == 0) { dgamma[ch] = tg; dbeta[ch] = tb; }
}

// 5. Pure-Functional BatchNorm2d Forward & Backward (1 block per channel C)
__global__ void synop_u_batchnorm2d_fwd(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ running_mean,
    const float* __restrict__ running_var,
    float* __restrict__ y,
    float* __restrict__ save_mean,
    float* __restrict__ save_rstd,
    float* __restrict__ new_rm,
    float* __restrict__ new_rv,
    unsigned long long n,
    unsigned long long c,
    unsigned long long hw,
    unsigned long long is_train,
    unsigned long long mom_bits,
    unsigned long long eps_bits
) {
    unsigned long long ch = (unsigned long long)blockIdx.x;
    if (ch >= c) return;
    unsigned long long m_elems = n * hw;
    float mom = __uint_as_float((unsigned int)mom_bits);
    float eps = __uint_as_float((unsigned int)eps_bits);
    float mean, rstd;
    if (is_train) {
        float lsum = 0.0f;
        for (unsigned long long t = threadIdx.x; t < m_elems; t += blockDim.x) {
            unsigned long long ni = t / hw, s = t % hw;
            lsum += x[(ni * c + ch) * hw + s];
        }
        mean = block_sum(lsum) / (float)m_elems;
        float lvar = 0.0f;
        for (unsigned long long t = threadIdx.x; t < m_elems; t += blockDim.x) {
            unsigned long long ni = t / hw, s = t % hw;
            float diff = x[(ni * c + ch) * hw + s] - mean;
            lvar += diff * diff;
        }
        float vsum = block_sum(lvar);
        float var = vsum / (float)m_elems;
        float unbiased = (m_elems > 1ULL) ? (vsum / (float)(m_elems - 1ULL)) : var;
        rstd = rsqrtf(var + eps);
        if (threadIdx.x == 0) {
            save_mean[ch] = mean;
            save_rstd[ch] = rstd;
            new_rm[ch] = (1.0f - mom) * running_mean[ch] + mom * mean;
            new_rv[ch] = (1.0f - mom) * running_var[ch] + mom * unbiased;
        }
    } else {
        mean = running_mean[ch];
        rstd = rsqrtf(running_var[ch] + eps);
        if (threadIdx.x == 0) {
            save_mean[ch] = mean;
            save_rstd[ch] = rstd;
            new_rm[ch] = running_mean[ch];
            new_rv[ch] = running_var[ch];
        }
    }
    float g = gamma[ch], b = beta[ch];
    for (unsigned long long t = threadIdx.x; t < m_elems; t += blockDim.x) {
        unsigned long long ni = t / hw, s = t % hw;
        unsigned long long idx = (ni * c + ch) * hw + s;
        y[idx] = ((x[idx] - mean) * rstd) * g + b;
    }
}

__global__ void synop_u_batchnorm2d_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ save_mean,
    const float* __restrict__ save_rstd,
    float* __restrict__ dx,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    unsigned long long n,
    unsigned long long c,
    unsigned long long hw
) {
    unsigned long long ch = (unsigned long long)blockIdx.x;
    if (ch >= c) return;
    unsigned long long m_elems = n * hw;
    float m = save_mean[ch], inv = save_rstd[ch], g = gamma[ch];
    float s1 = 0.0f, s2 = 0.0f;
    for (unsigned long long t = threadIdx.x; t < m_elems; t += blockDim.x) {
        unsigned long long ni = t / hw, s = t % hw;
        unsigned long long idx = (ni * c + ch) * hw + s;
        float d = dy[idx];
        float xhat = (x[idx] - m) * inv;
        s1 += d;
        s2 += d * xhat;
    }
    float sum_dy = block_sum(s1);
    float sum_dy_xhat = block_sum(s2);
    if (threadIdx.x == 0) {
        dgamma[ch] = sum_dy_xhat;
        dbeta[ch] = sum_dy;
    }
    float c1 = sum_dy / (float)m_elems;
    float c2 = sum_dy_xhat / (float)m_elems;
    for (unsigned long long t = threadIdx.x; t < m_elems; t += blockDim.x) {
        unsigned long long ni = t / hw, s = t % hw;
        unsigned long long idx = (ni * c + ch) * hw + s;
        float xhat = (x[idx] - m) * inv;
        dx[idx] = g * inv * (dy[idx] - c1 - xhat * c2);
    }
}

// 6. General Conv2d Forward & Backward (dX, dW)
__global__ void synop_u_conv2d_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long c_in,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long c_out,
    unsigned long long kh,
    unsigned long long kw,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long sh,
    unsigned long long sw,
    unsigned long long ph,
    unsigned long long pw,
    unsigned long long dh,
    unsigned long long dw,
    unsigned long long groups,
    unsigned long long has_bias
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n * c_out * h_out * w_out;
    if (idx >= total) return;
    unsigned long long ow = idx % w_out;
    unsigned long long t = idx / w_out;
    unsigned long long oh = t % h_out;
    t /= h_out;
    unsigned long long oc = t % c_out;
    unsigned long long ni = t / c_out;

    unsigned long long c_in_g = c_in / groups;
    unsigned long long c_out_g = c_out / groups;
    unsigned long long grp = oc / c_out_g;
    unsigned long long ic_base = grp * c_in_g;

    float acc = has_bias ? bias[oc] : 0.0f;
    for (unsigned long long ic = 0; ic < c_in_g; ++ic) {
        unsigned long long x_ic = (ni * c_in + ic_base + ic) * h_in * w_in;
        unsigned long long w_ic = (oc * c_in_g + ic) * kh * kw;
        for (unsigned long long r = 0; r < kh; ++r) {
            long long ih = (long long)(oh * sh + r * dh) - (long long)ph;
            if (ih < 0 || ih >= (long long)h_in) continue;
            for (unsigned long long s = 0; s < kw; ++s) {
                long long iw = (long long)(ow * sw + s * dw) - (long long)pw;
                if (iw < 0 || iw >= (long long)w_in) continue;
                acc = fmaf(x[x_ic + (unsigned long long)ih * w_in + (unsigned long long)iw], w[w_ic + r * kw + s], acc);
            }
        }
    }
    out[idx] = acc;
}

__global__ void synop_u_conv2d_bwd_dx(
    const float* __restrict__ dy,
    const float* __restrict__ w,
    float* __restrict__ dx,
    unsigned long long n,
    unsigned long long c_in,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long c_out,
    unsigned long long kh,
    unsigned long long kw,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long sh,
    unsigned long long sw,
    unsigned long long ph,
    unsigned long long pw,
    unsigned long long dh,
    unsigned long long dw,
    unsigned long long groups
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n * c_in * h_in * w_in;
    if (idx >= total) return;
    unsigned long long iw = idx % w_in;
    unsigned long long t = idx / w_in;
    unsigned long long ih = t % h_in;
    t /= h_in;
    unsigned long long ic_abs = t % c_in;
    unsigned long long ni = t / c_in;

    unsigned long long c_in_g = c_in / groups;
    unsigned long long c_out_g = c_out / groups;
    unsigned long long grp = ic_abs / c_in_g;
    unsigned long long ic = ic_abs % c_in_g;
    unsigned long long oc_base = grp * c_out_g;

    float acc = 0.0f;
    for (unsigned long long oco = 0; oco < c_out_g; ++oco) {
        unsigned long long oc = oc_base + oco;
        unsigned long long dy_b = (ni * c_out + oc) * h_out * w_out;
        unsigned long long w_b = (oc * c_in_g + ic) * kh * kw;
        for (unsigned long long r = 0; r < kh; ++r) {
            long long num_h = (long long)ih + (long long)ph - (long long)(r * dh);
            if (num_h < 0 || (num_h % (long long)sh) != 0) continue;
            unsigned long long oh = (unsigned long long)(num_h / (long long)sh);
            if (oh >= h_out) continue;
            for (unsigned long long s = 0; s < kw; ++s) {
                long long num_w = (long long)iw + (long long)pw - (long long)(s * dw);
                if (num_w < 0 || (num_w % (long long)sw) != 0) continue;
                unsigned long long ow = (unsigned long long)(num_w / (long long)sw);
                if (ow >= w_out) continue;
                acc = fmaf(dy[dy_b + oh * w_out + ow], w[w_b + r * kw + s], acc);
            }
        }
    }
    dx[idx] = acc;
}

__global__ void synop_u_conv2d_bwd_dw(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dw_out,
    unsigned long long n,
    unsigned long long c_in,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long c_out,
    unsigned long long kh,
    unsigned long long kw,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long sh,
    unsigned long long sw,
    unsigned long long ph,
    unsigned long long pw,
    unsigned long long dh,
    unsigned long long dw,
    unsigned long long groups
) {
    unsigned long long c_in_g = c_in / groups;
    unsigned long long c_out_g = c_out / groups;
    unsigned long long w_idx = (unsigned long long)blockIdx.x;
    unsigned long long total_w = c_out * c_in_g * kh * kw;
    if (w_idx >= total_w) return;
    unsigned long long s = w_idx % kw;
    unsigned long long t = w_idx / kw;
    unsigned long long r = t % kh;
    t /= kh;
    unsigned long long ic = t % c_in_g;
    unsigned long long oc = t / c_in_g;
    unsigned long long ic_abs = (oc / c_out_g) * c_in_g + ic;

    unsigned long long spatial_n = n * h_out * w_out;
    float acc = 0.0f;
    for (unsigned long long p = threadIdx.x; p < spatial_n; p += blockDim.x) {
        unsigned long long ow = p % w_out;
        unsigned long long tt = p / w_out;
        unsigned long long oh = tt % h_out;
        unsigned long long ni = tt / h_out;
        long long ih = (long long)(oh * sh + r * dh) - (long long)ph;
        long long iw = (long long)(ow * sw + s * dw) - (long long)pw;
        if (ih >= 0 && ih < (long long)h_in && iw >= 0 && iw < (long long)w_in) {
            float g = dy[((ni * c_out + oc) * h_out + oh) * w_out + ow];
            float xv = x[((ni * c_in + ic_abs) * h_in + (unsigned long long)ih) * w_in + (unsigned long long)iw];
            acc = fmaf(g, xv, acc);
        }
    }
    float tot = block_sum(acc);
    if (threadIdx.x == 0) dw_out[w_idx] = tot;
}

// 7. MaxPool2d & AvgPool2d / AdaptiveAvgPool2d Forward & Backward
__global__ void synop_u_maxpool2d_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int* __restrict__ argmax,
    unsigned long long nc_total,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long kh,
    unsigned long long kw,
    unsigned long long sh,
    unsigned long long sw,
    unsigned long long ph,
    unsigned long long pw
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = nc_total * h_out * w_out;
    if (idx >= total) return;
    unsigned long long ow = idx % w_out;
    unsigned long long t = idx / w_out;
    unsigned long long oh = t % h_out;
    unsigned long long nc = t / h_out;
    unsigned long long x_base = nc * h_in * w_in;
    float best = -3.402823466e+38f;
    unsigned int best_idx = 0u;
    for (unsigned long long r = 0; r < kh; ++r) {
        long long ih = (long long)(oh * sh + r) - (long long)ph;
        if (ih < 0 || ih >= (long long)h_in) continue;
        for (unsigned long long s = 0; s < kw; ++s) {
            long long iw = (long long)(ow * sw + s) - (long long)pw;
            if (iw < 0 || iw >= (long long)w_in) continue;
            unsigned int hw_idx = (unsigned int)((unsigned long long)ih * w_in + (unsigned long long)iw);
            float v = x[x_base + hw_idx];
            if (v > best) { best = v; best_idx = hw_idx; }
        }
    }
    out[idx] = best;
    argmax[idx] = best_idx;
}

__global__ void synop_u_maxpool2d_bwd(
    const float* __restrict__ dy,
    const unsigned int* __restrict__ argmax,
    float* __restrict__ dx,
    unsigned long long nc_total,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long h_out,
    unsigned long long w_out
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = nc_total * h_out * w_out;
    if (idx >= total) return;
    unsigned long long nc = idx / (h_out * w_out);
    unsigned int hw_idx = argmax[idx];
    atomicAdd(&dx[nc * h_in * w_in + hw_idx], dy[idx]);
}

__global__ void synop_u_avgpool2d_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long nc_total,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long kh,
    unsigned long long kw,
    unsigned long long sh,
    unsigned long long sw,
    unsigned long long ph,
    unsigned long long pw,
    unsigned long long adaptive
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = nc_total * h_out * w_out;
    if (idx >= total) return;
    unsigned long long ow = idx % w_out;
    unsigned long long t = idx / w_out;
    unsigned long long oh = t % h_out;
    unsigned long long nc = t / h_out;
    unsigned long long x_base = nc * h_in * w_in;

    unsigned long long h0, h1, w0, w1;
    if (adaptive) {
        h0 = (oh * h_in) / h_out;
        h1 = ((oh + 1ULL) * h_in + h_out - 1ULL) / h_out;
        w0 = (ow * w_in) / w_out;
        w1 = ((ow + 1ULL) * w_in + w_out - 1ULL) / w_out;
    } else {
        long long hs = (long long)(oh * sh) - (long long)ph;
        long long he = hs + (long long)kh;
        long long ws = (long long)(ow * sw) - (long long)pw;
        long long we = ws + (long long)kw;
        h0 = (unsigned long long)(hs > 0 ? hs : 0);
        h1 = (unsigned long long)(he < (long long)h_in ? (he > 0 ? he : 0) : (long long)h_in);
        w0 = (unsigned long long)(ws > 0 ? ws : 0);
        w1 = (unsigned long long)(we < (long long)w_in ? (we > 0 ? we : 0) : (long long)w_in);
    }
    float acc = 0.0f;
    unsigned long long cnt = 0ULL;
    for (unsigned long long ih = h0; ih < h1; ++ih) {
        for (unsigned long long iw = w0; iw < w1; ++iw) {
            acc += x[x_base + ih * w_in + iw];
            cnt++;
        }
    }
    out[idx] = (cnt > 0ULL) ? (acc / (float)cnt) : 0.0f;
}

__global__ void synop_u_avgpool2d_bwd(
    const float* __restrict__ dy,
    float* __restrict__ dx,
    unsigned long long nc_total,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long kh,
    unsigned long long kw,
    unsigned long long sh,
    unsigned long long sw,
    unsigned long long ph,
    unsigned long long pw,
    unsigned long long adaptive
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = nc_total * h_out * w_out;
    if (idx >= total) return;
    unsigned long long ow = idx % w_out;
    unsigned long long t = idx / w_out;
    unsigned long long oh = t % h_out;
    unsigned long long nc = t / h_out;
    unsigned long long x_base = nc * h_in * w_in;

    unsigned long long h0, h1, w0, w1;
    if (adaptive) {
        h0 = (oh * h_in) / h_out;
        h1 = ((oh + 1ULL) * h_in + h_out - 1ULL) / h_out;
        w0 = (ow * w_in) / w_out;
        w1 = ((ow + 1ULL) * w_in + w_out - 1ULL) / w_out;
    } else {
        long long hs = (long long)(oh * sh) - (long long)ph;
        long long he = hs + (long long)kh;
        long long ws = (long long)(ow * sw) - (long long)pw;
        long long we = ws + (long long)kw;
        h0 = (unsigned long long)(hs > 0 ? hs : 0);
        h1 = (unsigned long long)(he < (long long)h_in ? (he > 0 ? he : 0) : (long long)h_in);
        w0 = (unsigned long long)(ws > 0 ? ws : 0);
        w1 = (unsigned long long)(we < (long long)w_in ? (we > 0 ? we : 0) : (long long)w_in);
    }
    unsigned long long cnt = (h1 > h0 ? h1 - h0 : 0ULL) * (w1 > w0 ? w1 - w0 : 0ULL);
    if (cnt == 0ULL) return;
    float g = dy[idx] / (float)cnt;
    for (unsigned long long ih = h0; ih < h1; ++ih) {
        for (unsigned long long iw = w0; iw < w1; ++iw) {
            atomicAdd(&dx[x_base + ih * w_in + iw], g);
        }
    }
}

// 8. Fused Losses (0=MSE, 1=L1, 2=Huber, 3=BCEWithLogits, 4=KLDiv)
__global__ void synop_u_loss_fwd_bwd(
    const float* __restrict__ pred,
    const float* __restrict__ target,
    float* __restrict__ dpred,
    float* __restrict__ partial_loss,
    unsigned long long n,
    unsigned long long norm_denom,
    unsigned long long loss_kind,
    unsigned long long param_bits
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    float inv = 1.0f / (float)norm_denom;
    float delta = __uint_as_float((unsigned int)param_bits);
    float local = 0.0f;
    for (unsigned long long i = tid; i < n; i += stride) {
        float p = pred[i];
        float t = target[i];
        if (loss_kind == 0ULL) {
            float d = p - t;
            local += d * d;
            dpred[i] = 2.0f * d * inv;
        } else if (loss_kind == 1ULL) {
            float d = p - t;
            local += fabsf(d);
            dpred[i] = (d > 0.0f) ? inv : ((d < 0.0f) ? -inv : 0.0f);
        } else if (loss_kind == 2ULL) {
            float d = p - t;
            float ad = fabsf(d);
            if (ad <= delta) {
                local += 0.5f * d * d;
                dpred[i] = d * inv;
            } else {
                local += delta * (ad - 0.5f * delta);
                dpred[i] = delta * ((d >= 0.0f) ? 1.0f : -1.0f) * inv;
            }
        } else if (loss_kind == 3ULL) {
            float mx = (p > 0.0f) ? p : 0.0f;
            local += mx - p * t + log1pf(expf(-fabsf(p)));
            float sig = 1.0f / (1.0f + expf(-p));
            dpred[i] = (sig - t) * inv;
        } else {
            if (t > 0.0f) local += t * (logf(t) - p);
            dpred[i] = -t * inv;
        }
    }
    float tot = block_sum(local);
    if (threadIdx.x == 0) partial_loss[blockIdx.x] = tot;
}

// 9. GCN Sparse COO Message Aggregation Forward & Backward (atomicAdd)
__global__ void synop_u_gcn_agg(
    const float* __restrict__ src_feat,
    const unsigned int* __restrict__ from_idx,
    const unsigned int* __restrict__ to_idx,
    const float* __restrict__ edge_w,
    float* __restrict__ dst_feat,
    unsigned long long e_cnt,
    unsigned long long d
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= e_cnt * d) return;
    unsigned long long e = idx / d;
    unsigned long long j = idx % d;
    unsigned long long s = (unsigned long long)from_idx[e];
    unsigned long long t = (unsigned long long)to_idx[e];
    atomicAdd(&dst_feat[t * d + j], edge_w[e] * src_feat[s * d + j]);
}

// 10. LIF Spiking Neuron Forward & FastSigmoid Surrogate Backward
__global__ void synop_u_lif_fwd(
    const float* __restrict__ x,
    const float* __restrict__ v_prev,
    float* __restrict__ spikes,
    float* __restrict__ v_next,
    float* __restrict__ v_pre,
    unsigned long long n,
    unsigned long long beta_bits,
    unsigned long long th_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float beta = __uint_as_float((unsigned int)beta_bits);
    float th = __uint_as_float((unsigned int)th_bits);
    float u = beta * v_prev[i] + x[i];
    float s = (u >= th) ? 1.0f : 0.0f;
    v_pre[i] = u;
    spikes[i] = s;
    v_next[i] = u - s * th;
}

__global__ void synop_u_lif_bwd(
    const float* __restrict__ dspikes,
    const float* __restrict__ dv_next,
    const float* __restrict__ v_pre,
    float* __restrict__ dx,
    float* __restrict__ dv_prev,
    unsigned long long n,
    unsigned long long beta_bits,
    unsigned long long th_bits,
    unsigned long long alpha_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float beta = __uint_as_float((unsigned int)beta_bits);
    float th = __uint_as_float((unsigned int)th_bits);
    float alpha = __uint_as_float((unsigned int)alpha_bits);
    float denom = 1.0f + alpha * fabsf(v_pre[i] - th);
    float surr = 1.0f / (denom * denom);
    float du = dv_next[i] + (dspikes[i] - dv_next[i] * th) * surr;
    dx[i] = du;
    dv_prev[i] = du * beta;
}

} // extern "C"
"#;

fn compile_u_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_kernel(entry, |dev| {
        let spec = KernelSpec::new(
            entry,
            entry,
            DeviceKind::CUDA,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            CUDA_UNIVERSAL_KERNELS_SRC.as_bytes(),
        );
        dev.compile_kernel(&spec)
    })
}

pub fn cuda_activation_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    op: ActivationOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let (tag, p1, p2) = op.tag_and_params();
    let kern = compile_u_fn(ctx, "synop_u_act_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [n as u64, tag as u64, p1.to_bits() as u64, p2.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_activation_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: ActivationOp,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let (tag, p1, p2) = op.tag_and_params();
    let kern = compile_u_fn(ctx, "synop_u_act_bwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dx.buffer()];
    let scalars = [n as u64, tag as u64, p1.to_bits() as u64, p2.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_sub_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let kern = compile_u_fn(ctx, "synop_u_sub")?;
    let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
    let scalars = [n as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_mul_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let kern = compile_u_fn(ctx, "synop_u_mul")?;
    let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
    let scalars = [n as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_add_bias_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    bias: &DenseTensor,
    channel_dim: usize,
    spatial_stride: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let kern = compile_u_fn(ctx, "synop_u_add_bias")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), bias.buffer(), out.buffer()];
    let scalars = [n as u64, channel_dim as u64, spatial_stride as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_bias_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    channel_dim: usize,
    spatial_stride: usize,
    dbias: &mut DenseTensor,
) -> ComputeResult<()> {
    let outer = dy.numel() / (channel_dim * spatial_stride);
    let kern = compile_u_fn(ctx, "synop_u_bias_bwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dbias.buffer()];
    let scalars = [outer as u64, channel_dim as u64, spatial_stride as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(channel_dim as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_dropout_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    p: f32,
    seed: u64,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let kern = compile_u_fn(ctx, "synop_u_dropout")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [n as u64, p.to_bits() as u64, seed];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_layernorm_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    eps: f32,
    y: &mut DenseTensor,
    mean_out: &mut DenseTensor,
    rstd_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims()[x.rank() - 1];
    let rows = x.numel() / d;
    let kern = compile_u_fn(ctx, "synop_u_layernorm_fwd")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        x.buffer(),
        gamma.buffer(),
        beta.buffer(),
        y.buffer(),
        mean_out.buffer(),
        rstd_out.buffer(),
    ];
    let scalars = [rows as u64, d as u64, eps.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_layernorm_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    mean: &DenseTensor,
    rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dgamma: &mut DenseTensor,
    dbeta: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims()[x.rank() - 1];
    let rows = x.numel() / d;
    let scalars = [rows as u64, d as u64];
    let k_dx = compile_u_fn(ctx, "synop_u_layernorm_bwd_dx")?;
    let bufs_dx: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        x.buffer(),
        gamma.buffer(),
        mean.buffer(),
        rstd.buffer(),
        dx.buffer(),
    ];
    let args_dx = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs_dx, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dx.as_ref(), &args_dx, &ctx.exec_ctx())?;

    let k_dgb = compile_u_fn(ctx, "synop_u_layernorm_bwd_dgb")?;
    let bufs_dgb: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        x.buffer(),
        mean.buffer(),
        rstd.buffer(),
        dgamma.buffer(),
        dbeta.buffer(),
    ];
    let args_dgb = KernelArgs::new(LaunchGrid::new_1d(d as u32, 256), &bufs_dgb, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dgb.as_ref(), &args_dgb, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_groupnorm_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    num_groups: usize,
    eps: f32,
    y: &mut DenseTensor,
    mean_out: &mut DenseTensor,
    rstd_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c) = (xd[0], xd[1]);
    let spatial = x.numel() / (n * c);
    let kern = compile_u_fn(ctx, "synop_u_groupnorm_fwd")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        x.buffer(),
        gamma.buffer(),
        beta.buffer(),
        y.buffer(),
        mean_out.buffer(),
        rstd_out.buffer(),
    ];
    let scalars = [
        n as u64,
        c as u64,
        spatial as u64,
        num_groups as u64,
        eps.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d((n * num_groups) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_groupnorm_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    mean: &DenseTensor,
    rstd: &DenseTensor,
    num_groups: usize,
    dx: &mut DenseTensor,
    dgamma: &mut DenseTensor,
    dbeta: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c) = (xd[0], xd[1]);
    let spatial = x.numel() / (n * c);
    let scalars = [n as u64, c as u64, spatial as u64, num_groups as u64];

    let k_dx = compile_u_fn(ctx, "synop_u_groupnorm_bwd_dx")?;
    let bufs_dx: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        x.buffer(),
        gamma.buffer(),
        mean.buffer(),
        rstd.buffer(),
        dx.buffer(),
    ];
    let args_dx = KernelArgs::new(
        LaunchGrid::new_1d((n * num_groups) as u32, 256),
        &bufs_dx,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dx.as_ref(), &args_dx, &ctx.exec_ctx())?;

    let k_dgb = compile_u_fn(ctx, "synop_u_groupnorm_bwd_dgb")?;
    let bufs_dgb: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        x.buffer(),
        mean.buffer(),
        rstd.buffer(),
        dgamma.buffer(),
        dbeta.buffer(),
    ];
    let args_dgb = KernelArgs::new(LaunchGrid::new_1d(c as u32, 256), &bufs_dgb, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dgb.as_ref(), &args_dgb, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_batchnorm2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    running_mean: &DenseTensor,
    running_var: &DenseTensor,
    is_train: bool,
    momentum: f32,
    eps: f32,
    y: &mut DenseTensor,
    save_mean: &mut DenseTensor,
    save_rstd: &mut DenseTensor,
    new_rm: &mut DenseTensor,
    new_rv: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c, hw) = (xd[0], xd[1], xd[2] * xd[3]);
    let kern = compile_u_fn(ctx, "synop_u_batchnorm2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 10] = [
        x.buffer(),
        gamma.buffer(),
        beta.buffer(),
        running_mean.buffer(),
        running_var.buffer(),
        y.buffer(),
        save_mean.buffer(),
        save_rstd.buffer(),
        new_rm.buffer(),
        new_rv.buffer(),
    ];
    let scalars = [
        n as u64,
        c as u64,
        hw as u64,
        if is_train { 1 } else { 0 },
        momentum.to_bits() as u64,
        eps.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(c as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_batchnorm2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    save_mean: &DenseTensor,
    save_rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dgamma: &mut DenseTensor,
    dbeta: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c, hw) = (xd[0], xd[1], xd[2] * xd[3]);
    let kern = compile_u_fn(ctx, "synop_u_batchnorm2d_bwd")?;
    let bufs: [&dyn DeviceBuffer; 8] = [
        dy.buffer(),
        x.buffer(),
        gamma.buffer(),
        save_mean.buffer(),
        save_rstd.buffer(),
        dx.buffer(),
        dgamma.buffer(),
        dbeta.buffer(),
    ];
    let scalars = [n as u64, c as u64, hw as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(c as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (b_buf, has_bias): (&dyn DeviceBuffer, u64) = match bias {
        Some(b) => (b.buffer(), 1),
        None => (w.buffer(), 0),
    };
    let kern = compile_u_fn(ctx, "synop_u_conv2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w.buffer(), b_buf, out.buffer()];
    let scalars = [
        xd[0] as u64,
        xd[1] as u64,
        xd[2] as u64,
        xd[3] as u64,
        wd[0] as u64,
        wd[2] as u64,
        wd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
        dilation[0] as u64,
        dilation[1] as u64,
        groups as u64,
        has_bias,
    ];
    let grid = out.numel().div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let scalars = [
        xd[0] as u64,
        xd[1] as u64,
        xd[2] as u64,
        xd[3] as u64,
        wd[0] as u64,
        wd[2] as u64,
        wd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
        dilation[0] as u64,
        dilation[1] as u64,
        groups as u64,
    ];

    let k_dx = compile_u_fn(ctx, "synop_u_conv2d_bwd_dx")?;
    let bufs_dx: [&dyn DeviceBuffer; 3] = [dy.buffer(), w.buffer(), dx.buffer()];
    let args_dx = KernelArgs::new(
        LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256),
        &bufs_dx,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dx.as_ref(), &args_dx, &ctx.exec_ctx())?;

    let k_dw = compile_u_fn(ctx, "synop_u_conv2d_bwd_dw")?;
    let bufs_dw: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dw.buffer()];
    let args_dw = KernelArgs::new(
        LaunchGrid::new_1d(dw.numel() as u32, 256),
        &bufs_dw,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dw.as_ref(), &args_dw, &ctx.exec_ctx())?;

    if let Some(db) = dbias {
        cuda_bias_bwd_f32(ctx, dy, wd[0], od[2] * od[3], db)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_max_pool2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    out: &mut DenseTensor,
    argmax: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let kern = compile_u_fn(ctx, "synop_u_maxpool2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), out.buffer(), argmax.buffer()];
    let scalars = [
        (xd[0] * xd[1]) as u64,
        xd[2] as u64,
        xd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        kernel[0] as u64,
        kernel[1] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
    ];
    let args = KernelArgs::new(
        LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_max_pool2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    argmax: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    crate::kernels::cuda::cuda_zero_f32(ctx, dx)?;
    let xd = dx.dims();
    let od = dy.dims();
    let kern = compile_u_fn(ctx, "synop_u_maxpool2d_bwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), argmax.buffer(), dx.buffer()];
    let scalars = [
        (xd[0] * xd[1]) as u64,
        xd[2] as u64,
        xd[3] as u64,
        od[2] as u64,
        od[3] as u64,
    ];
    let args = KernelArgs::new(
        LaunchGrid::new_1d(dy.numel().div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_avg_pool2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    adaptive: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let kern = compile_u_fn(ctx, "synop_u_avgpool2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [
        (xd[0] * xd[1]) as u64,
        xd[2] as u64,
        xd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        kernel[0] as u64,
        kernel[1] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
        if adaptive { 1 } else { 0 },
    ];
    let args = KernelArgs::new(
        LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_avg_pool2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    adaptive: bool,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    crate::kernels::cuda::cuda_zero_f32(ctx, dx)?;
    let xd = dx.dims();
    let od = dy.dims();
    let kern = compile_u_fn(ctx, "synop_u_avgpool2d_bwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dx.buffer()];
    let scalars = [
        (xd[0] * xd[1]) as u64,
        xd[2] as u64,
        xd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        kernel[0] as u64,
        kernel[1] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
        if adaptive { 1 } else { 0 },
    ];
    let args = KernelArgs::new(
        LaunchGrid::new_1d(dy.numel().div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_loss_fwd_bwd_f32(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
    norm_denom: usize,
    loss_kind: u64,
    param: f32,
    dpred: &mut DenseTensor,
) -> ComputeResult<f32> {
    let n = pred.numel();
    let blocks = n.div_ceil(256).min(64);
    let partial = DenseTensor::allocate(ctx, &[blocks as i64], synop_dtype::ScalarDType::F32)?;
    let kern = compile_u_fn(ctx, "synop_u_loss_fwd_bwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        pred.buffer(),
        target.buffer(),
        dpred.buffer(),
        partial.buffer(),
    ];
    let scalars = [
        n as u64,
        norm_denom as u64,
        loss_kind,
        param.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(blocks as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    let host = partial.to_f32_vec(ctx)?;
    let sum: f64 = host.into_iter().map(|v| v as f64).sum();
    Ok((sum / norm_denom as f64) as f32)
}

pub fn cuda_gcn_agg_f32(
    ctx: &ComputeContext,
    src_feat: &DenseTensor,
    from_idx: &DenseTensor,
    to_idx: &DenseTensor,
    edge_weight: &DenseTensor,
    dst_feat: &mut DenseTensor,
) -> ComputeResult<()> {
    crate::kernels::cuda::cuda_zero_f32(ctx, dst_feat)?;
    let e_cnt = from_idx.numel();
    let d = dst_feat.dims()[1];
    let kern = compile_u_fn(ctx, "synop_u_gcn_agg")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        src_feat.buffer(),
        from_idx.buffer(),
        to_idx.buffer(),
        edge_weight.buffer(),
        dst_feat.buffer(),
    ];
    let scalars = [e_cnt as u64, d as u64];
    let args = KernelArgs::new(
        LaunchGrid::new_1d((e_cnt * d).div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_lif_step_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    v_prev: &DenseTensor,
    beta: f32,
    threshold: f32,
    spikes: &mut DenseTensor,
    v_next: &mut DenseTensor,
    v_pre: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let kern = compile_u_fn(ctx, "synop_u_lif_fwd")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        x.buffer(),
        v_prev.buffer(),
        spikes.buffer(),
        v_next.buffer(),
        v_pre.buffer(),
    ];
    let scalars = [n as u64, beta.to_bits() as u64, threshold.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_lif_step_bwd_f32(
    ctx: &ComputeContext,
    dspikes: &DenseTensor,
    dv_next: &DenseTensor,
    v_pre: &DenseTensor,
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
    dx: &mut DenseTensor,
    dv_prev: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = v_pre.numel();
    let kern = compile_u_fn(ctx, "synop_u_lif_bwd")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        dspikes.buffer(),
        dv_next.buffer(),
        v_pre.buffer(),
        dx.buffer(),
        dv_prev.buffer(),
    ];
    let scalars = [
        n as u64,
        beta.to_bits() as u64,
        threshold.to_bits() as u64,
        surrogate_alpha.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
