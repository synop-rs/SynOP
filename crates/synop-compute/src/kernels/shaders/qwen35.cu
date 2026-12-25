extern "C" {

// 1. Qwen3.5 Zero-Centered RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1.0 + w)
//    1 block of 256 threads per row.
__global__ void synop_qwen35_rmsnorm_zc(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long d,
    unsigned long long eps_bits
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;
    float eps = __uint_as_float((unsigned int)eps_bits);
    const float* xr = x + row * d;
    float* yr = out + row * d;

    float sq = 0.0f;
    for (unsigned long long i = tid; i < d; i += bdim) {
        float v = xr[i];
        sq += v * v;
    }
    __shared__ float s_red[256];
    s_red[tid] = sq;
    for (unsigned int s = bdim >> 1u; s > 0u; s >>= 1u) {
        __syncthreads();
        if (tid < s) s_red[tid] += s_red[tid + s];
    }
    __syncthreads();
    float rstd = rsqrtf(s_red[0] / (float)d + eps);
    for (unsigned long long i = tid; i < d; i += bdim) {
        yr[i] = xr[i] * rstd * (1.0f + w[i]);
    }
}

// 2. Qwen3.5 SiLU-Gated RMSNorm: y = (x * rsqrt(mean(x^2) + eps) * w) * silu(gate)
__global__ void synop_qwen35_rmsnorm_gated(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long d,
    unsigned long long eps_bits
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;
    float eps = __uint_as_float((unsigned int)eps_bits);
    const float* xr = x + row * d;
    const float* gr = gate + row * d;
    float* yr = out + row * d;

    float sq = 0.0f;
    for (unsigned long long i = tid; i < d; i += bdim) {
        float v = xr[i];
        sq += v * v;
    }
    __shared__ float s_red[256];
    s_red[tid] = sq;
    for (unsigned int s = bdim >> 1u; s > 0u; s >>= 1u) {
        __syncthreads();
        if (tid < s) s_red[tid] += s_red[tid + s];
    }
    __syncthreads();
    float rstd = rsqrtf(s_red[0] / (float)d + eps);
    for (unsigned long long i = tid; i < d; i += bdim) {
        float g = gr[i];
        float silu_g = g / (1.0f + expf(-g));
        yr[i] = (xr[i] * rstd * w[i]) * silu_g;
    }
}

// 3. Qwen3.5 Partial Interleaved 3D MRoPE for one tensor `[B, H, S, D]`
__global__ void synop_qwen35_partial_mrope_one(
    const float* __restrict__ inp,
    const int* __restrict__ pos_thw,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long n_heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long rotary_dim,
    unsigned long long theta_bits,
    unsigned long long sec_h,
    unsigned long long sec_w
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = batch * n_heads * seq_len * head_dim;
    if (idx >= total) return;

    unsigned long long d_i = idx % head_dim;
    unsigned long long row = idx / head_dim;
    unsigned long long half = rotary_dim >> 1ULL;

    if (d_i >= rotary_dim) {
        out[idx] = inp[idx];
        return;
    }

    unsigned long long si = row % seq_len;
    unsigned long long bh = row / seq_len;
    unsigned long long bi = bh / n_heads;
    unsigned long long bs = batch * seq_len;
    unsigned long long p_off = bi * seq_len + si;

    unsigned long long f = (d_i < half) ? d_i : (d_i - half);
    unsigned long long axis = 0ULL;
    if ((f % 3ULL) == 1ULL && f < sec_h * 3ULL) axis = 1ULL;
    else if ((f % 3ULL) == 2ULL && f < sec_w * 3ULL) axis = 2ULL;

    float pos_v = (float)pos_thw[axis * bs + p_off];
    float theta = __uint_as_float((unsigned int)theta_bits);
    float inv_freq = 1.0f / powf(theta, (float)(2ULL * f) / (float)rotary_dim);
    float ang = pos_v * inv_freq;
    float c = cosf(ang);
    float s = sinf(ang);

    unsigned long long row_base = row * head_dim;
    float x0 = inp[row_base + f];
    float x1 = inp[row_base + f + half];
    out[idx] = (d_i < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
}

// 4. Unified Causal Depthwise Conv1d + SiLU with in-place `[B, C, K-1]` state update
//    1 thread per `(batch, channel)`.
__global__ void synop_qwen35_causal_conv1d_silu(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ conv_state,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long channels,
    unsigned long long seq_len,
    unsigned long long k
) {
    unsigned long long bc = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (bc >= batch * channels) return;
    unsigned long long ch = bc % channels;
    unsigned long long km1 = k - 1ULL;

    const float* x_seq = x + bc * seq_len;
    const float* w_k = w + ch * k;
    float* st = conv_state + bc * km1;
    float* o_seq = out + bc * seq_len;

    for (unsigned long long t = 0; t < seq_len; ++t) {
        float acc = 0.0f;
        for (unsigned long long j = 0; j < k; ++j) {
            long long pos = (long long)t - (long long)km1 + (long long)j;
            float v = (pos < 0) ? st[(unsigned long long)((long long)km1 + pos)] : x_seq[(unsigned long long)pos];
            acc += w_k[j] * v;
        }
        o_seq[t] = acc / (1.0f + expf(-acc));
    }

    // Update ring buffer in-place
    if (seq_len >= km1) {
        for (unsigned long long i = 0; i < km1; ++i) {
            st[i] = x_seq[seq_len - km1 + i];
        }
    } else {
        unsigned long long keep = km1 - seq_len;
        for (unsigned long long i = 0; i < keep; ++i) {
            st[i] = st[i + seq_len];
        }
        for (unsigned long long i = 0; i < seq_len; ++i) {
            st[keep + i] = x_seq[i];
        }
    }
}

// 5. Fused Qwen3.5 Gated DeltaNet Recurrence (1 block of `d_v` threads per `(batch, h_v)`!)
//    Each thread `dv` owns column `S[0..d_k, dv]` with coalesced loads/stores and ZERO bank conflicts!
__global__ void synop_qwen35_gated_deltanet_recurrence(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ out,
    unsigned long long batch,
    unsigned long long seq_len,
    unsigned long long h_k,
    unsigned long long h_v,
    unsigned long long d_k,
    unsigned long long d_v
) {
    unsigned long long bhv = (unsigned long long)blockIdx.x;
    if (bhv >= batch * h_v) return;
    unsigned int dv = threadIdx.x;
    if ((unsigned long long)dv >= d_v) return;

    unsigned long long bi = bhv / h_v;
    unsigned long long hv = bhv % h_v;
    unsigned long long hk = hv / (h_v / h_k);

    float neg_exp_a = -expf(a_log[hv]);
    float dtb = dt_bias[hv];
    float q_scale = rsqrtf((float)d_k);
    float* s_mat = state + bhv * d_k * d_v;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_qsq;
    __shared__ float s_ksq;

    for (unsigned long long t = 0; t < seq_len; ++t) {
        unsigned long long qk_off = ((bi * seq_len + t) * h_k + hk) * d_k;
        unsigned long long v_off  = ((bi * seq_len + t) * h_v + hv) * d_v;
        unsigned long long ab_off = (bi * seq_len + t) * h_v + hv;

        if ((unsigned long long)dv < d_k) {
            s_q[dv] = q[qk_off + dv];
            s_k[dv] = k[qk_off + dv];
        }
        __syncthreads();
        if (dv == 0u) {
            float qsq = 0.0f, ksq = 0.0f;
            for (unsigned long long i = 0; i < d_k; ++i) {
                qsq += s_q[i] * s_q[i];
                ksq += s_k[i] * s_k[i];
            }
            s_qsq = q_scale * rsqrtf(qsq + 1e-6f);
            s_ksq = rsqrtf(ksq + 1e-6f);
        }
        __syncthreads();
        if ((unsigned long long)dv < d_k) {
            s_q[dv] *= s_qsq;
            s_k[dv] *= s_ksq;
        }
        __syncthreads();

        if ((unsigned long long)dv < d_v) {
            float b_val = b[ab_off];
            float beta = 1.0f / (1.0f + expf(-b_val));
            float a_plus = a[ab_off] + dtb;
            float sp = (a_plus > 20.0f) ? a_plus : ((a_plus < -20.0f) ? expf(a_plus) : log1pf(expf(a_plus)));
            float decay = expf(neg_exp_a * sp);

            // Pass 1: decay S[:, dv] and compute kv_mem[dv] = sum_dk S[dk, dv] * k[dk]
            float kv_mem = 0.0f;
            for (unsigned long long dk = 0; dk < d_k; ++dk) {
                float sd = s_mat[dk * d_v + dv] * decay;
                s_mat[dk * d_v + dv] = sd;
                kv_mem += sd * s_k[dk];
            }

            // Delta rule update & output projection
            float delta_dv = (v[v_off + dv] - kv_mem) * beta;
            float out_dv = 0.0f;
            for (unsigned long long dk = 0; dk < d_k; ++dk) {
                float upd = s_mat[dk * d_v + dv] + s_k[dk] * delta_dv;
                s_mat[dk * d_v + dv] = upd;
                out_dv += upd * s_q[dk];
            }
            out[v_off + dv] = out_dv;
        }
        __syncthreads();
    }
}

// =========================================================================
// 6. Native BF16 / F32 Embedding Gather -> F32 `[N, H]` (Zero Full-Table Cast)
// =========================================================================
__global__ void synop_qwen35_embedding_bf16_to_f32(
    const unsigned short* __restrict__ table_bf16,
    const unsigned int* __restrict__ ids,
    float* __restrict__ out,
    unsigned long long n_tokens,
    unsigned long long vocab,
    unsigned long long hidden
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n_tokens * hidden;
    if (idx >= total) return;
    unsigned long long tok_i = idx / hidden;
    unsigned long long col = idx % hidden;
    unsigned int tid = ids[tok_i];
    if ((unsigned long long)tid >= vocab) {
        out[idx] = 0.0f;
        return;
    }
    unsigned int bits = ((unsigned int)table_bf16[(unsigned long long)tid * hidden + col]) << 16;
    out[idx] = __uint_as_float(bits);
}

__global__ void synop_qwen35_embedding_f32(
    const float* __restrict__ table_f32,
    const unsigned int* __restrict__ ids,
    float* __restrict__ out,
    unsigned long long n_tokens,
    unsigned long long vocab,
    unsigned long long hidden
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = n_tokens * hidden;
    if (idx >= total) return;
    unsigned long long tok_i = idx / hidden;
    unsigned long long col = idx % hidden;
    unsigned int tid = ids[tok_i];
    if ((unsigned long long)tid >= vocab) {
        out[idx] = 0.0f;
        return;
    }
    out[idx] = table_f32[(unsigned long long)tid * hidden + col];
}

} // extern "C"
