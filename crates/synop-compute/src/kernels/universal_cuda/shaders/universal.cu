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
__device__ __forceinline__ float synop_u_act_eval(float v, unsigned long long op, float p1, float p2) {
    if (op == 0ULL) return (v > 0.0f) ? v : 0.0f;
    if (op == 1ULL) {
        const float K = 0.7978845608f;
        return 0.5f * v * (1.0f + tanhf(K * (v + 0.044715f * v * v * v)));
    }
    if (op == 2ULL) return v / (1.0f + __expf(-v));
    if (op == 3ULL) return 1.0f / (1.0f + __expf(-v));
    if (op == 4ULL) return tanhf(v);
    if (op == 5ULL) return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    if (op == 6ULL) return (v >= 0.0f) ? v : p1 * v;
    if (op == 7ULL) return (v > 0.0f) ? v : p1 * (__expf(v) - 1.0f);
    if (op == 8ULL) return 1.050700987f * ((v > 0.0f) ? v : 1.673263242f * (__expf(v) - 1.0f));
    if (op == 9ULL) return (v > 0.0f) ? v : p1 * (__expf(v / p1) - 1.0f);
    if (op == 10ULL) return fminf(fmaxf(v, 0.0f), 6.0f);
    if (op == 11ULL) return (v <= -3.0f) ? 0.0f : ((v >= 3.0f) ? v : v * (v + 3.0f) / 6.0f);
    if (op == 12ULL) return fminf(fmaxf((v + 3.0f) / 6.0f, 0.0f), 1.0f);
    if (op == 13ULL) return fminf(fmaxf(v, p1), p2);
    if (op == 14ULL) {
        float sp = (v > 20.0f) ? v : logf(1.0f + __expf(v));
        return v * tanhf(sp);
    }
    if (op == 15ULL) {
        float bx = p1 * v;
        return (bx > p2) ? v : logf(1.0f + __expf(bx)) / p1;
    }
    if (op == 16ULL) return v / (1.0f + fabsf(v));
    return (v >= 0.0f) ? -logf(1.0f + __expf(-v)) : (v - logf(1.0f + __expf(v)));
}

__device__ __forceinline__ float bf16_bits_to_f32_u(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16_bits_u(float v) {
    unsigned int u = __float_as_uint(v);
    unsigned int lsb = (u >> 16) & 1u;
    return (unsigned short)((u + 0x7FFFu + lsb) >> 16);
}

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
    float p1 = __uint_as_float((unsigned int)p1_bits);
    float p2 = __uint_as_float((unsigned int)p2_bits);
    y[i] = synop_u_act_eval(x[i], op, p1, p2);
}

// Native BF16 16B-vectorized (8 elems/thread) Universal Activation Forward (zero F32 cast traffic)
__global__ void synop_u_act_fwd_bf16_vec8(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ y,
    unsigned long long n8,
    unsigned long long op,
    unsigned long long p1_bits,
    unsigned long long p2_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    float p1 = __uint_as_float((unsigned int)p1_bits);
    float p2 = __uint_as_float((unsigned int)p2_bits);
    uint4 in4 = reinterpret_cast<const uint4*>(x)[i];
    uint4 out4;
    unsigned int ws[4] = {in4.x, in4.y, in4.z, in4.w};
    unsigned int os[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned short h0 = (unsigned short)(ws[k] & 0xFFFFu);
        unsigned short h1 = (unsigned short)(ws[k] >> 16);
        unsigned short r0 = f32_to_bf16_bits_u(synop_u_act_eval(bf16_bits_to_f32_u(h0), op, p1, p2));
        unsigned short r1 = f32_to_bf16_bits_u(synop_u_act_eval(bf16_bits_to_f32_u(h1), op, p1, p2));
        os[k] = (unsigned int)r0 | (((unsigned int)r1) << 16);
    }
    out4.x = os[0]; out4.y = os[1]; out4.z = os[2]; out4.w = os[3];
    reinterpret_cast<uint4*>(y)[i] = out4;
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

__global__ void synop_u_im2col_batched_f32(
    const float* __restrict__ x_chunk,
    float* __restrict__ col_chunk,
    unsigned long long batch_chunk,
    unsigned long long c_in,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long kh,
    unsigned long long kw,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long sh,
    unsigned long long sw,
    unsigned long long ph,
    unsigned long long pw,
    unsigned long long dh,
    unsigned long long dw
) {
    unsigned long long hw_out = h_out * w_out;
    unsigned long long k_rows = c_in * kh * kw;
    unsigned long long elems_per_batch = k_rows * hw_out;
    unsigned long long total = batch_chunk * elems_per_batch;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    unsigned long long bi = idx / elems_per_batch;
    unsigned long long rem = idx % elems_per_batch;
    unsigned long long hw_i = rem % hw_out;
    unsigned long long k_idx = rem / hw_out;

    unsigned long long oh = hw_i / w_out;
    unsigned long long ow = hw_i % w_out;

    unsigned long long kw_i = k_idx % kw;
    unsigned long long tmp = k_idx / kw;
    unsigned long long kh_i = tmp % kh;
    unsigned long long ci = tmp / kh;

    long long ih = (long long)(oh * sh + kh_i * dh) - (long long)ph;
    long long iw = (long long)(ow * sw + kw_i * dw) - (long long)pw;
    float val = 0.0f;
    if (ih >= 0 && ih < (long long)h_in && iw >= 0 && iw < (long long)w_in) {
        val = x_chunk[((bi * c_in + ci) * h_in + (unsigned long long)ih) * w_in + (unsigned long long)iw];
    }
    col_chunk[idx] = val;
}

// Atomic-free deterministic batched col2im gather: dCol[chunk, C_in*KH*KW, H_out*W_out] -> dX[chunk, C_in, H_in, W_in]
__global__ void synop_u_col2im_batched_f32(
    const float* __restrict__ col_chunk,
    float* __restrict__ dx_chunk,
    unsigned long long batch_chunk,
    unsigned long long c_in,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long kh,
    unsigned long long kw,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long sh,
    unsigned long long sw,
    unsigned long long ph,
    unsigned long long pw,
    unsigned long long dh,
    unsigned long long dw
) {
    unsigned long long hw_in = h_in * w_in;
    unsigned long long total = batch_chunk * c_in * hw_in;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    unsigned long long iw = idx % w_in;
    unsigned long long tmp = idx / w_in;
    unsigned long long ih = tmp % h_in;
    tmp /= h_in;
    unsigned long long ci = tmp % c_in;
    unsigned long long bi = tmp / c_in;

    unsigned long long hw_out = h_out * w_out;
    unsigned long long k_rows = c_in * kh * kw;
    const float* col_b = col_chunk + bi * (k_rows * hw_out);

    float acc = 0.0f;
    for (unsigned long long kh_i = 0; kh_i < kh; ++kh_i) {
        long long num_h = (long long)ih + (long long)ph - (long long)(kh_i * dh);
        if (num_h < 0 || (num_h % (long long)sh) != 0) continue;
        unsigned long long oh = (unsigned long long)(num_h / (long long)sh);
        if (oh >= h_out) continue;
        for (unsigned long long kw_i = 0; kw_i < kw; ++kw_i) {
            long long num_w = (long long)iw + (long long)pw - (long long)(kw_i * dw);
            if (num_w < 0 || (num_w % (long long)sw) != 0) continue;
            unsigned long long ow = (unsigned long long)(num_w / (long long)sw);
            if (ow >= w_out) continue;
            unsigned long long k_idx = (ci * kh + kh_i) * kw + kw_i;
            acc += col_b[k_idx * hw_out + oh * w_out + ow];
        }
    }
    dx_chunk[idx] = acc;
}

__global__ void synop_u_add_channel_bias_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ bias,
    unsigned long long n_batch,
    unsigned long long c_out,
    unsigned long long hw_out
) {
    unsigned long long total = n_batch * c_out * hw_out;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned long long co = (idx / hw_out) % c_out;
    dst[idx] += bias[co];
}

// Winograd F(2x2, 3x3) Filter Transform: U = G * g * G^T -> U[16, C_out, C_in]
__global__ void synop_u_winograd_filter_3x3_f32(
    const float* __restrict__ w,
    float* __restrict__ u,
    unsigned long long c_out,
    unsigned long long c_in
) {
    unsigned long long total = c_out * c_in;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float* g = w + idx * 9ULL;
    float g00 = g[0], g01 = g[1], g02 = g[2];
    float g10 = g[3], g11 = g[4], g12 = g[5];
    float g20 = g[6], g21 = g[7], g22 = g[8];

    // t = G * g (4x3)
    float t00 = g00, t01 = g01, t02 = g02;
    float t10 = 0.5f * (g00 + g10 + g20);
    float t11 = 0.5f * (g01 + g11 + g21);
    float t12 = 0.5f * (g02 + g12 + g22);
    float t20 = 0.5f * (g00 - g10 + g20);
    float t21 = 0.5f * (g01 - g11 + g21);
    float t22 = 0.5f * (g02 - g12 + g22);
    float t30 = g20, t31 = g21, t32 = g22;

    // u = t * G^T (4x4), stored as U[alpha * total + idx]
    float out_v[16];
    out_v[0]  = t00; out_v[1]  = 0.5f * (t00 + t01 + t02); out_v[2]  = 0.5f * (t00 - t01 + t02); out_v[3]  = t02;
    out_v[4]  = t10; out_v[5]  = 0.5f * (t10 + t11 + t12); out_v[6]  = 0.5f * (t10 - t11 + t12); out_v[7]  = t12;
    out_v[8]  = t20; out_v[9]  = 0.5f * (t20 + t21 + t22); out_v[10] = 0.5f * (t20 - t21 + t22); out_v[11] = t22;
    out_v[12] = t30; out_v[13] = 0.5f * (t30 + t31 + t32); out_v[14] = 0.5f * (t30 - t31 + t32); out_v[15] = t32;

    #pragma unroll
    for (int a = 0; a < 16; ++a) {
        u[(unsigned long long)a * total + idx] = out_v[a];
    }
}

// Winograd F(2x2, 3x3) Input Tile Transform: V = B^T * d * B -> V[16, C_in, P_chunk]
// Thread mapping: (n_local, ci, ty, tx) with tx fastest -> coalesced reads & coalesced writes.
__global__ void synop_u_winograd_input_4x4_f32(
    const float* __restrict__ x_chunk,
    float* __restrict__ v_chunk,
    unsigned long long chunk,
    unsigned long long c_in,
    unsigned long long h_in,
    unsigned long long w_in,
    unsigned long long pad_h,
    unsigned long long pad_w,
    unsigned long long n_ty,
    unsigned long long n_tx
) {
    unsigned int n_ty32 = (unsigned int)n_ty;
    unsigned int n_tx32 = (unsigned int)n_tx;
    unsigned int chunk32 = (unsigned int)chunk;
    unsigned int tiles_per_img = n_ty32 * n_tx32;
    unsigned int p_chunk = chunk32 * tiles_per_img;
    unsigned long long total = c_in * (unsigned long long)p_chunk;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((unsigned long long)idx >= total) return;

    unsigned int tx = idx % n_tx32;
    unsigned int tmp = idx / n_tx32;
    unsigned int ty = tmp % n_ty32;
    tmp /= n_ty32;
    unsigned int n_local = tmp % chunk32;
    unsigned int ci = tmp / chunk32;

    unsigned long long p = (unsigned long long)((n_local * n_ty32 + ty) * n_tx32 + tx);
    const float* x_plane = x_chunk + ((unsigned long long)n_local * c_in + (unsigned long long)ci) * (h_in * w_in);
    int r0 = (int)(ty * 2U) - (int)pad_h;
    int c0 = (int)(tx * 2U) - (int)pad_w;

    float d[4][4];
    if (r0 >= 0 && r0 + 3 < (long long)h_in && c0 >= 0 && c0 + 3 < (long long)w_in) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float* x_row = x_plane + (unsigned long long)(r0 + r) * w_in + (unsigned long long)c0;
            d[r][0] = x_row[0]; d[r][1] = x_row[1]; d[r][2] = x_row[2]; d[r][3] = x_row[3];
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            long long ih = r0 + r;
            bool rok = (ih >= 0 && ih < (long long)h_in);
            const float* x_row = rok ? (x_plane + (unsigned long long)ih * w_in) : x_plane;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                long long iw = c0 + c;
                d[r][c] = (rok && iw >= 0 && iw < (long long)w_in) ? x_row[(unsigned long long)iw] : 0.0f;
            }
        }
    }

    // t = B^T * d
    float t[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        t[0][j] = d[0][j] - d[2][j];
        t[1][j] = d[1][j] + d[2][j];
        t[2][j] = d[2][j] - d[1][j];
        t[3][j] = d[1][j] - d[3][j];
    }

    // v = t * B, stored at V[alpha * (c_in * p_chunk) + ci * p_chunk + p]
    unsigned long long base = ci * p_chunk + p;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v0 = t[i][0] - t[i][2];
        float v1 = t[i][1] + t[i][2];
        float v2 = t[i][2] - t[i][1];
        float v3 = t[i][1] - t[i][3];
        v_chunk[(unsigned long long)(i * 4 + 0) * total + base] = v0;
        v_chunk[(unsigned long long)(i * 4 + 1) * total + base] = v1;
        v_chunk[(unsigned long long)(i * 4 + 2) * total + base] = v2;
        v_chunk[(unsigned long long)(i * 4 + 3) * total + base] = v3;
    }
}

// Winograd F(2x2, 3x3) Output Inverse Transform (+ fused optional bias): Y = A^T * M * A -> Out[chunk, C_out, H_out, W_out]
__global__ void synop_u_winograd_output_2x2_f32(
    const float* __restrict__ m_chunk,
    const float* __restrict__ bias,
    float* __restrict__ out_chunk,
    unsigned long long chunk,
    unsigned long long c_out,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long n_ty,
    unsigned long long n_tx,
    unsigned long long has_bias
) {
    unsigned int n_ty32 = (unsigned int)n_ty;
    unsigned int n_tx32 = (unsigned int)n_tx;
    unsigned int chunk32 = (unsigned int)chunk;
    unsigned int tiles_per_img = n_ty32 * n_tx32;
    unsigned int p_chunk = chunk32 * tiles_per_img;
    unsigned long long total = c_out * (unsigned long long)p_chunk;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((unsigned long long)idx >= total) return;

    unsigned int tx = idx % n_tx32;
    unsigned int tmp = idx / n_tx32;
    unsigned int ty = tmp % n_ty32;
    tmp /= n_ty32;
    unsigned int n_local = tmp % chunk32;
    unsigned int co = tmp / chunk32;

    unsigned long long p = (unsigned long long)((n_local * n_ty32 + ty) * n_tx32 + tx);
    unsigned long long base = (unsigned long long)co * (unsigned long long)p_chunk + p;

    float m[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            m[i][j] = m_chunk[(unsigned long long)(i * 4 + j) * total + base];
        }
    }

    // t = A^T * m (2x4)
    float t0[4], t1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        t0[j] = m[0][j] + m[1][j] + m[2][j];
        t1[j] = m[1][j] - m[2][j] - m[3][j];
    }

    float bval = has_bias ? bias[co] : 0.0f;
    float y00 = t0[0] + t0[1] + t0[2] + bval;
    float y01 = t0[1] - t0[2] - t0[3] + bval;
    float y10 = t1[0] + t1[1] + t1[2] + bval;
    float y11 = t1[1] - t1[2] - t1[3] + bval;

    unsigned long long oh0 = ty * 2ULL;
    unsigned long long ow0 = tx * 2ULL;
    float* out_plane = out_chunk + (n_local * c_out + co) * (h_out * w_out);
    if (oh0 + 1ULL < h_out && ow0 + 1ULL < w_out && ((w_out & 1ULL) == 0ULL)) {
        *(float2*)(out_plane + oh0 * w_out + ow0) = make_float2(y00, y01);
        *(float2*)(out_plane + (oh0 + 1ULL) * w_out + ow0) = make_float2(y10, y11);
    } else {
        if (oh0 < h_out) {
            if (ow0 < w_out) out_plane[oh0 * w_out + ow0] = y00;
            if (ow0 + 1ULL < w_out) out_plane[oh0 * w_out + ow0 + 1ULL] = y01;
        }
        if (oh0 + 1ULL < h_out) {
            if (ow0 < w_out) out_plane[(oh0 + 1ULL) * w_out + ow0] = y10;
            if (ow0 + 1ULL < w_out) out_plane[(oh0 + 1ULL) * w_out + ow0 + 1ULL] = y11;
        }
    }
}

// Winograd F(2x2, 3x3) Backward Helper 1: Flip 3x3 filter 180° and transpose (C_out, C_in) -> (C_in, C_out) for dX
__global__ void synop_u_flip180_transpose_3x3_f32(
    const float* __restrict__ w,
    float* __restrict__ w_flip,
    unsigned long long c_out,
    unsigned long long c_in
) {
    unsigned long long total = c_out * c_in;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned long long ci = idx % c_in;
    unsigned long long co = idx / c_in;
    const float* src = w + idx * 9ULL;
    float* dst = w_flip + (ci * c_out + co) * 9ULL;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        dst[k] = src[8 - k];
    }
}

// Winograd F(2x2, 3x3) Backward Helper 2: Transform dY 2x2 tiles -> dM = A * dY * A^T -> dM[16, C_out, P_chunk]
__global__ void synop_u_winograd_dy_2x2_f32(
    const float* __restrict__ dy_chunk,
    float* __restrict__ dm_chunk,
    unsigned long long chunk,
    unsigned long long c_out,
    unsigned long long h_out,
    unsigned long long w_out,
    unsigned long long n_ty,
    unsigned long long n_tx
) {
    unsigned long long tiles_per_img = n_ty * n_tx;
    unsigned long long p_chunk = chunk * tiles_per_img;
    unsigned long long total = c_out * p_chunk;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    unsigned long long tx = idx % n_tx;
    unsigned long long tmp = idx / n_tx;
    unsigned long long ty = tmp % n_ty;
    tmp /= n_ty;
    unsigned long long n_local = tmp % chunk;
    unsigned long long co = tmp / chunk;

    unsigned long long p = (n_local * n_ty + ty) * n_tx + tx;
    unsigned long long oh0 = ty * 2ULL;
    unsigned long long ow0 = tx * 2ULL;
    const float* dy_plane = dy_chunk + (n_local * c_out + co) * (h_out * w_out);

    float y00 = (oh0 < h_out && ow0 < w_out) ? dy_plane[oh0 * w_out + ow0] : 0.0f;
    float y01 = (oh0 < h_out && ow0 + 1ULL < w_out) ? dy_plane[oh0 * w_out + ow0 + 1ULL] : 0.0f;
    float y10 = (oh0 + 1ULL < h_out && ow0 < w_out) ? dy_plane[(oh0 + 1ULL) * w_out + ow0] : 0.0f;
    float y11 = (oh0 + 1ULL < h_out && ow0 + 1ULL < w_out) ? dy_plane[(oh0 + 1ULL) * w_out + ow0 + 1ULL] : 0.0f;

    // t = A * dY (4x2)
    float t[4][2];
    t[0][0] = y00;        t[0][1] = y01;
    t[1][0] = y00 + y10;  t[1][1] = y01 + y11;
    t[2][0] = y00 - y10;  t[2][1] = y01 - y11;
    t[3][0] = -y10;       t[3][1] = -y11;

    // dm = t * A^T (4x4), stored as dM[alpha * total + co * p_chunk + p]
    unsigned long long base = co * p_chunk + p;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dm_chunk[(unsigned long long)(i * 4 + 0) * total + base] = t[i][0];
        dm_chunk[(unsigned long long)(i * 4 + 1) * total + base] = t[i][0] + t[i][1];
        dm_chunk[(unsigned long long)(i * 4 + 2) * total + base] = t[i][0] - t[i][1];
        dm_chunk[(unsigned long long)(i * 4 + 3) * total + base] = -t[i][1];
    }
}

// Winograd F(2x2, 3x3) Backward Helper 3: Inverse Filter Transform dW = G^T * dU * G -> dW[C_out, C_in, 3, 3]
__global__ void synop_u_winograd_dw_3x3_f32(
    const float* __restrict__ du,
    float* __restrict__ dw,
    unsigned long long c_out,
    unsigned long long c_in
) {
    unsigned long long total = c_out * c_in;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    float m[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            m[i][j] = du[(unsigned long long)(i * 4 + j) * total + idx];
        }
    }

    // t = G^T * dU (3x4)
    float t[3][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float s12 = 0.5f * (m[1][j] + m[2][j]);
        t[0][j] = m[0][j] + s12;
        t[1][j] = 0.5f * (m[1][j] - m[2][j]);
        t[2][j] = s12 + m[3][j];
    }

    // dg = t * G (3x3)
    float* out_g = dw + idx * 9ULL;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float s12 = 0.5f * (t[i][1] + t[i][2]);
        out_g[i * 3 + 0] = t[i][0] + s12;
        out_g[i * 3 + 1] = 0.5f * (t[i][1] - t[i][2]);
        out_g[i * 3 + 2] = s12 + t[i][3];
    }
}

} // extern "C"
