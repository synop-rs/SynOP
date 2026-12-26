extern "C" {

// 1. Zero-Centered RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1.0 + w)
//    1 block of 256 threads per row.
__global__ void synop_rmsnorm_zc(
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

// 2. SiLU-Gated RMSNorm: y = (x * rsqrt(mean(x^2) + eps) * w) * silu(gate)
__global__ void synop_rmsnorm_gated(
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

// 3. Partial Interleaved 3D MRoPE for one tensor `[B, H, S, D]`
__global__ void synop_partial_mrope_one(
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
__global__ void synop_causal_conv1d_silu(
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

// 5. Fused Gated DeltaNet Recurrence (1 block of `d_v` threads per `(batch, h_v)`!)
//    Each thread `dv` owns column `S[0..d_k, dv]` with coalesced loads/stores and ZERO bank conflicts!
__global__ void synop_gated_deltanet_recurrence(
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
__global__ void synop_embedding_bf16_to_f32(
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

__global__ void synop_embedding_f32(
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

// =========================================================================
// 7. Fused Gated DeltaProduct Recurrence (n_h Householder micro-steps/token)
//    1 block per `(batch, h_v)`, `blockDim.x = clamp(max(d_v, d_k), 1, 1024)`.
//    Zero divergent barriers; handles arbitrary `(d_k, d_v)` with fast shared
//    memory for `d_k <= 256` and L1-cached fallback for `d_k > 256`.
// =========================================================================
__global__ void synop_gated_deltaproduct_recurrence(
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
    unsigned long long n_h,
    unsigned long long h_k,
    unsigned long long h_v,
    unsigned long long d_k,
    unsigned long long d_v,
    unsigned long long allow_neg_eigval
) {
    unsigned long long bhv = (unsigned long long)blockIdx.x;
    if (bhv >= batch * h_v) return;

    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;

    unsigned long long bi = bhv / h_v;
    unsigned long long hv = bhv % h_v;
    unsigned long long hk = hv / (h_v / h_k);

    float neg_exp_a = -expf(a_log[hv]);
    float dtb = dt_bias[hv];
    float q_scale = rsqrtf((float)d_k);
    float beta_scale = (allow_neg_eigval != 0ULL) ? 2.0f : 1.0f;
    float* s_mat = state + bhv * d_k * d_v;

    __shared__ float s_vec[256];
    __shared__ float s_inv_norm;

    for (unsigned long long t = 0; t < seq_len; ++t) {
        unsigned long long bt = bi * seq_len + t;
        unsigned long long a_off = bt * h_v + hv;
        float a_plus = a[a_off] + dtb;
        float sp = (a_plus > 20.0f) ? a_plus : ((a_plus < -20.0f) ? expf(a_plus) : log1pf(expf(a_plus)));
        float decay = expf(neg_exp_a * sp);

        // 1. Decay state: S *= decay
        for (unsigned long long dv = tid; dv < d_v; dv += bdim) {
            for (unsigned long long dk = 0; dk < d_k; ++dk) {
                s_mat[dk * d_v + dv] *= decay;
            }
        }
        __syncthreads();

        // 2. Sequential Householder micro-steps j = 0..n_h
        for (unsigned long long j = 0; j < n_h; ++j) {
            unsigned long long btj = bt * n_h + j;
            unsigned long long k_off = (btj * h_k + hk) * d_k;
            unsigned long long v_off = (btj * h_v + hv) * d_v;
            unsigned long long b_off = btj * h_v + hv;

            if (d_k <= 256ULL) {
                for (unsigned long long dk = tid; dk < d_k; dk += bdim) {
                    s_vec[dk] = k[k_off + dk];
                }
                __syncthreads();
                if (tid == 0u) {
                    float ksq = 0.0f;
                    for (unsigned long long dk = 0; dk < d_k; ++dk) {
                        ksq += s_vec[dk] * s_vec[dk];
                    }
                    s_inv_norm = rsqrtf(ksq + 1e-6f);
                }
                __syncthreads();
                float inv_k = s_inv_norm;
                for (unsigned long long dk = tid; dk < d_k; dk += bdim) {
                    s_vec[dk] *= inv_k;
                }
                __syncthreads();
            } else {
                if (tid == 0u) {
                    float ksq = 0.0f;
                    for (unsigned long long dk = 0; dk < d_k; ++dk) {
                        float kv = k[k_off + dk];
                        ksq += kv * kv;
                    }
                    s_inv_norm = rsqrtf(ksq + 1e-6f);
                }
                __syncthreads();
            }

            float inv_k = s_inv_norm;
            float b_val = b[b_off];
            float beta = (1.0f / (1.0f + expf(-b_val))) * beta_scale;

            for (unsigned long long dv = tid; dv < d_v; dv += bdim) {
                float kv_mem = 0.0f;
                if (d_k <= 256ULL) {
                    for (unsigned long long dk = 0; dk < d_k; ++dk) {
                        kv_mem += s_mat[dk * d_v + dv] * s_vec[dk];
                    }
                } else {
                    for (unsigned long long dk = 0; dk < d_k; ++dk) {
                        kv_mem += s_mat[dk * d_v + dv] * (k[k_off + dk] * inv_k);
                    }
                }
                float delta_dv = (v[v_off + dv] - kv_mem) * beta;
                if (d_k <= 256ULL) {
                    for (unsigned long long dk = 0; dk < d_k; ++dk) {
                        s_mat[dk * d_v + dv] += s_vec[dk] * delta_dv;
                    }
                } else {
                    for (unsigned long long dk = 0; dk < d_k; ++dk) {
                        s_mat[dk * d_v + dv] += (k[k_off + dk] * inv_k) * delta_dv;
                    }
                }
            }
            __syncthreads();
        }

        // 3. L2-normalize q * (1 / sqrt(d_k)) and read output
        unsigned long long q_off = (bt * h_k + hk) * d_k;
        unsigned long long o_off = (bt * h_v + hv) * d_v;
        if (d_k <= 256ULL) {
            for (unsigned long long dk = tid; dk < d_k; dk += bdim) {
                s_vec[dk] = q[q_off + dk];
            }
            __syncthreads();
            if (tid == 0u) {
                float qsq = 0.0f;
                for (unsigned long long dk = 0; dk < d_k; ++dk) {
                    qsq += s_vec[dk] * s_vec[dk];
                }
                s_inv_norm = q_scale * rsqrtf(qsq + 1e-6f);
            }
            __syncthreads();
            float inv_q = s_inv_norm;
            for (unsigned long long dk = tid; dk < d_k; dk += bdim) {
                s_vec[dk] *= inv_q;
            }
            __syncthreads();
        } else {
            if (tid == 0u) {
                float qsq = 0.0f;
                for (unsigned long long dk = 0; dk < d_k; ++dk) {
                    float qv = q[q_off + dk];
                    qsq += qv * qv;
                }
                s_inv_norm = q_scale * rsqrtf(qsq + 1e-6f);
            }
            __syncthreads();
        }

        float inv_q = s_inv_norm;
        for (unsigned long long dv = tid; dv < d_v; dv += bdim) {
            float out_dv = 0.0f;
            if (d_k <= 256ULL) {
                for (unsigned long long dk = 0; dk < d_k; ++dk) {
                    out_dv += s_mat[dk * d_v + dv] * s_vec[dk];
                }
            } else {
                for (unsigned long long dk = 0; dk < d_k; ++dk) {
                    out_dv += s_mat[dk * d_v + dv] * (q[q_off + dk] * inv_q);
                }
            }
            out[o_off + dv] = out_dv;
        }
        __syncthreads();
    }
}

// =========================================================================
// 8. AdaLN-Modulated RMSNorm:
//    y = (x * rsqrt(mean(x^2, -1) + eps) * w) * (1.0 + scale) + shift
//    1 block of 256 threads per row; scale and shift independently support
//    1D `[D]` broadcast (`*_per_row == 0`) or per-row `[rows, D]` (`!= 0`).
// =========================================================================
__global__ void synop_adaln_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ scale,
    const float* __restrict__ shift,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long d,
    unsigned long long eps_bits,
    unsigned long long scale_per_row,
    unsigned long long shift_per_row
) {
    unsigned long long row = (unsigned long long)blockIdx.x;
    if (row >= rows) return;
    unsigned int tid = threadIdx.x;
    unsigned int bdim = blockDim.x;
    float eps = __uint_as_float((unsigned int)eps_bits);
    const float* xr = x + row * d;
    const float* scr = (scale_per_row != 0ULL) ? (scale + row * d) : scale;
    const float* shr = (shift_per_row != 0ULL) ? (shift + row * d) : shift;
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
        yr[i] = (xr[i] * rstd * w[i]) * (1.0f + scr[i]) + shr[i];
    }
}

// =========================================================================
// 9. Adaptive Delta State Update:
//    out = state + sigmoid(gate_logits) * softplus(base_alpha_raw) * (proposal - state)
// =========================================================================
__global__ void synop_adaptive_delta_update(
    const float* __restrict__ state,
    const float* __restrict__ proposal,
    const float* __restrict__ gate_logits,
    const float* __restrict__ base_alpha_raw,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long d,
    unsigned long long gate_per_elem,
    unsigned long long alpha_per_dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = rows * d;
    if (idx >= total) return;

    unsigned long long row = idx / d;
    unsigned long long col = idx % d;

    float g_val = (gate_per_elem != 0ULL) ? gate_logits[idx] : gate_logits[row];
    float gate = 1.0f / (1.0f + expf(-g_val));

    float a_raw = (alpha_per_dim != 0ULL) ? base_alpha_raw[col] : base_alpha_raw[0];
    float alpha = (a_raw > 20.0f) ? a_raw : ((a_raw < -20.0f) ? expf(a_raw) : log1pf(expf(a_raw)));

    float st = state[idx];
    out[idx] = st + gate * alpha * (proposal[idx] - st);
}

} // extern "C"
