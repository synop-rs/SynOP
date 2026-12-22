pub(super) const CUDA_GRAPH_KERNELS_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float g_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, o);
    }
    return v;
}

__device__ __forceinline__ float g_block_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = g_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? smem[lane] : 0.0f;
    if (wid == 0) v = g_warp_sum(v);
    __shared__ float tot;
    if (threadIdx.x == 0) tot = v;
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float g_apply_act(float v, unsigned long long op) {
    if (op == 0) return (v > 0.0f) ? v : 0.0f; // ReLU
    if (op == 1) { // GELU (tanh approx matching synop-compute)
        const float k = 0.7978845608028654f;
        float t = tanhf(k * (v + 0.044715f * v * v * v));
        return 0.5f * v * (1.0f + t);
    }
    if (op == 2) return v / (1.0f + expf(-v)); // SiLU
    if (op == 3) return 1.0f / (1.0f + expf(-v)); // Sigmoid
    return tanhf(v); // Tanh
}

__device__ __forceinline__ float g_apply_act_deriv(float v, unsigned long long op) {
    if (op == 0) return (v > 0.0f) ? 1.0f : 0.0f; // ReLU
    if (op == 1) { // GELU (tanh approx exact derivative)
        const float k = 0.7978845608028654f;
        float x2 = v * v;
        float inner = k * (v + 0.044715f * v * x2);
        float t = tanhf(inner);
        float sech2 = 1.0f - t * t;
        float d_inner = k * (1.0f + 3.0f * 0.044715f * x2);
        return 0.5f * (1.0f + t) + 0.5f * v * sech2 * d_inner;
    }
    if (op == 2) { // SiLU
        float s = 1.0f / (1.0f + expf(-v));
        return s + v * s * (1.0f - s);
    }
    if (op == 3) { // Sigmoid
        float s = 1.0f / (1.0f + expf(-v));
        return s * (1.0f - s);
    }
    float t = tanhf(v); // Tanh
    return 1.0f - t * t;
}

__global__ void synop_g_zero(float* __restrict__ out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 0.0f;
}

__global__ void synop_g_add(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void synop_g_sub(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}

__global__ void synop_g_mul(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

__global__ void synop_g_scale(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long factor_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float factor = __uint_as_float((unsigned int)factor_bits);
        out[i] = x[i] * factor;
    }
}

__global__ void synop_g_act(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long op
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = g_apply_act(x[i], op);
}

__global__ void synop_g_act_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long op
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = dy[i] * g_apply_act_deriv(x[i], op);
}

__global__ void synop_g_add_bias(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long dim,
    unsigned long long inner
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned long long c = (i / inner) % dim;
        out[i] = x[i] + bias[c];
    }
}

__global__ void synop_g_bias_bwd(
    const float* __restrict__ dy,
    float* __restrict__ db,
    unsigned long long outer,
    unsigned long long dim,
    unsigned long long inner
) {
    unsigned long long c = blockIdx.x;
    if (c >= dim) return;
    unsigned long long total = outer * inner;
    float acc = 0.0f;
    for (unsigned long long idx = threadIdx.x; idx < total; idx += blockDim.x) {
        unsigned long long o = idx / inner;
        unsigned long long in_i = idx % inner;
        acc += dy[(o * dim + c) * inner + in_i];
    }
    float tot = g_block_sum(acc);
    if (threadIdx.x == 0) db[c] = tot;
}

__global__ void synop_g_fused_bias_act(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long dim,
    unsigned long long inner,
    unsigned long long op
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned long long c = (i / inner) % dim;
        out[i] = g_apply_act(x[i] + bias[c], op);
    }
}

__global__ void synop_g_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long eps_bits
) {
    unsigned long long r = blockIdx.x;
    if (r >= rows) return;
    float eps = __uint_as_float((unsigned int)eps_bits);
    unsigned long long base = r * cols;
    float ss = 0.0f;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = x[base + j];
        ss = fmaf(v, v, ss);
    }
    float rstd = rsqrtf(g_block_sum(ss) / (float)cols + eps);
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        out[base + j] = x[base + j] * rstd * w[j];
    }
}

__global__ void synop_g_rmsnorm_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ dx,
    float* __restrict__ dw,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long eps_bits
) {
    unsigned long long r = blockIdx.x;
    if (r >= rows) return;
    float eps = __uint_as_float((unsigned int)eps_bits);
    unsigned long long base = r * cols;
    float ss = 0.0f;
    float dot = 0.0f;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float xv = x[base + j];
        ss = fmaf(xv, xv, ss);
        dot = fmaf(dy[base + j] * w[j], xv, dot);
    }
    float rstd = rsqrtf(g_block_sum(ss) / (float)cols + eps);
    float sum_dot = g_block_sum(dot);
    float coeff = sum_dot * (rstd * rstd * rstd) / (float)cols;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float xv = x[base + j];
        float g = dy[base + j];
        dx[base + j] = g * w[j] * rstd - xv * coeff;
        atomicAdd(&dw[j], g * xv * rstd);
    }
}

// TRUE SINGLE-PASS FUSED RESIDUAL-ADD + RMSNORM:
// Reads `a`, `b`, and `w` ONCE; writes both `out_res = a + b` and `out_norm = rmsnorm(a + b, w, eps)`.
__global__ void synop_g_fused_add_rmsnorm(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ w,
    float* __restrict__ out_res,
    float* __restrict__ out_norm,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long eps_bits
) {
    unsigned long long r = blockIdx.x;
    if (r >= rows) return;
    float eps = __uint_as_float((unsigned int)eps_bits);
    unsigned long long base = r * cols;
    float ss = 0.0f;
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = a[base + j] + b[base + j];
        out_res[base + j] = v;
        ss = fmaf(v, v, ss);
    }
    float rstd = rsqrtf(g_block_sum(ss) / (float)cols + eps);
    for (unsigned long long j = threadIdx.x; j < cols; j += blockDim.x) {
        out_norm[base + j] = out_res[base + j] * rstd * w[j];
    }
}

__global__ void synop_g_swiglu(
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

__global__ void synop_g_swiglu_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float u = up[i];
        float go = dy[i];
        float s = 1.0f / (1.0f + expf(-g));
        float silu_g = g * s;
        float dsilu_g = s + g * s * (1.0f - s);
        dgate[i] = go * u * dsilu_g;
        dup[i] = go * silu_g;
    }
}

__global__ void synop_g_mse_loss_grad(
    const float* __restrict__ pred,
    const float* __restrict__ target,
    float* __restrict__ out_loss,
    float* __restrict__ out_dpred,
    unsigned long long n
) {
    float inv_n = 1.0f / (float)n;
    float two_inv_n = 2.0f * inv_n;
    float sq = 0.0f;
    for (unsigned long long i = threadIdx.x; i < n; i += blockDim.x) {
        float d = pred[i] - target[i];
        out_dpred[i] = two_inv_n * d;
        sq = fmaf(d, d, sq);
    }
    float tot = g_block_sum(sq);
    if (threadIdx.x == 0) out_loss[0] = tot * inv_n;
}

// Shared-memory 16x16 tiled MatMul for `transpose_a == true`:
// Computes C[M, N] = A[K, M]^T @ op(B) with zero dynamic scratch buffers (CUgraphExec-safe!).
__global__ void synop_g_matmul_ta(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long trans_b
) {
    __shared__ float tile_a[16][16];
    __shared__ float tile_b[16][16];
    unsigned long long tiles_n = (n + 15) >> 4;
    unsigned long long tile_id = blockIdx.x;
    unsigned long long ty = threadIdx.x >> 4;
    unsigned long long tx = threadIdx.x & 15;
    unsigned long long row = (tile_id / tiles_n) * 16 + ty;
    unsigned long long col = (tile_id % tiles_n) * 16 + tx;
    float acc = 0.0f;
    for (unsigned long long tk = 0; tk < k; tk += 16) {
        unsigned long long ka = tk + tx;
        tile_a[ty][tx] = (row < m && ka < k) ? a[ka * m + row] : 0.0f;
        unsigned long long kb = tk + ty;
        if (col < n && kb < k) {
            tile_b[ty][tx] = trans_b ? b[col * k + kb] : b[kb * n + col];
        } else {
            tile_b[ty][tx] = 0.0f;
        }
        __syncthreads();
        for (int p = 0; p < 16; ++p) {
            acc = fmaf(tile_a[ty][p], tile_b[p][tx], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}

// ---------- Priority 3C: Full LLM + In-Graph AdamW Kernels (CUgraphExec-Safe!) ----------

__global__ void synop_g_embedding(
    const float* __restrict__ table,
    const unsigned int* __restrict__ ids,
    float* __restrict__ out,
    unsigned long long seq, unsigned long long dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq * dim) return;
    unsigned long long s = idx / dim;
    unsigned long long d = idx % dim;
    unsigned long long tok = (unsigned long long)ids[s];
    out[idx] = table[tok * dim + d];
}

__global__ void synop_g_embedding_bwd(
    const float* __restrict__ dy,
    const unsigned int* __restrict__ ids,
    float* __restrict__ dtable,
    unsigned long long seq, unsigned long long dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq * dim) return;
    unsigned long long s = idx / dim;
    unsigned long long d = idx % dim;
    unsigned long long tok = (unsigned long long)ids[s];
    atomicAdd(&dtable[tok * dim + d], dy[idx]);
}

__global__ void synop_g_rope(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long seq, unsigned long long n_heads, unsigned long long head_dim,
    unsigned long long theta_bits, unsigned long long inverse
) {
    unsigned long long half = head_dim >> 1;
    unsigned long long total = seq * n_heads * half;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned long long p = idx % half;
    unsigned long long h = (idx / half) % n_heads;
    unsigned long long s = idx / (n_heads * half);
    float theta = __uint_as_float((unsigned int)theta_bits);
    float freq = 1.0f / powf(theta, (float)(2ULL * p) / (float)head_dim);
    float ang = (float)s * freq;
    float c = cosf(ang), sn = sinf(ang);
    if (inverse) sn = -sn;
    unsigned long long base = (s * n_heads + h) * head_dim;
    float x0 = x[base + p];
    float x1 = x[base + p + half];
    out[base + p]        = x0 * c - x1 * sn;
    out[base + p + half] = x0 * sn + x1 * c;
}

__global__ void synop_g_causal_sdpa_fwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    unsigned long long seq, unsigned long long n_heads, unsigned long long head_dim
) {
    unsigned long long hs = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (hs >= n_heads * seq) return;
    unsigned long long h = hs / seq;
    unsigned long long i = hs % seq;
    unsigned long long stride = n_heads * head_dim;
    float scale = rsqrtf((float)head_dim);
    float mx = -3.402823466e+38f;
    for (unsigned long long j = 0; j <= i; ++j) {
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) {
            dot = fmaf(q[i * stride + h * head_dim + d], k[j * stride + h * head_dim + d], dot);
        }
        dot *= scale;
        if (dot > mx) mx = dot;
    }
    float se = 0.0f;
    for (unsigned long long j = 0; j <= i; ++j) {
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) {
            dot = fmaf(q[i * stride + h * head_dim + d], k[j * stride + h * head_dim + d], dot);
        }
        se += expf(dot * scale - mx);
    }
    float inv_se = 1.0f / se;
    for (unsigned long long d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (unsigned long long j = 0; j <= i; ++j) {
            float dot = 0.0f;
            for (unsigned long long dd = 0; dd < head_dim; ++dd) {
                dot = fmaf(q[i * stride + h * head_dim + dd], k[j * stride + h * head_dim + dd], dot);
            }
            float p = expf(dot * scale - mx) * inv_se;
            acc = fmaf(p, v[j * stride + h * head_dim + d], acc);
        }
        out[i * stride + h * head_dim + d] = acc;
    }
}

__global__ void synop_g_causal_sdpa_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ o,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    unsigned long long seq, unsigned long long n_heads, unsigned long long head_dim
) {
    unsigned long long hs = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (hs >= n_heads * seq) return;
    unsigned long long h = hs / seq;
    unsigned long long i = hs % seq;
    unsigned long long stride = n_heads * head_dim;
    float scale = rsqrtf((float)head_dim);

    float d_i = 0.0f;
    for (unsigned long long d = 0; d < head_dim; ++d) {
        d_i = fmaf(dy[i * stride + h * head_dim + d], o[i * stride + h * head_dim + d], d_i);
    }
    float mx = -3.402823466e+38f;
    for (unsigned long long j = 0; j <= i; ++j) {
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) {
            dot = fmaf(q[i * stride + h * head_dim + d], k[j * stride + h * head_dim + d], dot);
        }
        dot *= scale;
        if (dot > mx) mx = dot;
    }
    float se = 0.0f;
    for (unsigned long long j = 0; j <= i; ++j) {
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) {
            dot = fmaf(q[i * stride + h * head_dim + d], k[j * stride + h * head_dim + d], dot);
        }
        se += expf(dot * scale - mx);
    }
    float inv_se = 1.0f / se;

    for (unsigned long long d = 0; d < head_dim; ++d) {
        dq[i * stride + h * head_dim + d] = 0.0f;
    }
    for (unsigned long long j = 0; j <= i; ++j) {
        float dot = 0.0f, dp = 0.0f;
        for (unsigned long long d = 0; d < head_dim; ++d) {
            dot = fmaf(q[i * stride + h * head_dim + d], k[j * stride + h * head_dim + d], dot);
            dp = fmaf(dy[i * stride + h * head_dim + d], v[j * stride + h * head_dim + d], dp);
        }
        float p = expf(dot * scale - mx) * inv_se;
        float ds = p * (dp - d_i) * scale;
        for (unsigned long long d = 0; d < head_dim; ++d) {
            unsigned long long iq = i * stride + h * head_dim + d;
            unsigned long long ik = j * stride + h * head_dim + d;
            dq[iq] += ds * k[ik];
            atomicAdd(&dk[ik], ds * q[iq]);
            atomicAdd(&dv[ik], p * dy[iq]);
        }
    }
}

__global__ void synop_g_ce_loss_grad(
    const float* __restrict__ logits,
    const unsigned int* __restrict__ targets,
    float* __restrict__ out_loss,
    float* __restrict__ dlogits,
    unsigned long long rows, unsigned long long vocab
) {
    float inv_r = 1.0f / (float)rows;
    float sum_l = 0.0f;
    for (unsigned long long r = threadIdx.x; r < rows; r += blockDim.x) {
        unsigned long long base = r * vocab;
        unsigned long long tgt = (unsigned long long)targets[r];
        float mx = -3.402823466e+38f;
        for (unsigned long long c = 0; c < vocab; ++c) {
            if (logits[base + c] > mx) mx = logits[base + c];
        }
        float se = 0.0f;
        for (unsigned long long c = 0; c < vocab; ++c) se += expf(logits[base + c] - mx);
        float lse = mx + logf(se);
        sum_l += -(logits[base + tgt] - lse);
        for (unsigned long long c = 0; c < vocab; ++c) {
            float p = expf(logits[base + c] - lse);
            dlogits[base + c] = (p - ((c == tgt) ? 1.0f : 0.0f)) * inv_r;
        }
    }
    float tot = g_block_sum(sum_l);
    if (threadIdx.x == 0) out_loss[0] = tot * inv_r;
}

__global__ void synop_g_inc_u32(unsigned int* __restrict__ counter) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        counter[0] += 1u;
    }
}

__global__ void synop_g_adamw_in_graph(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    const unsigned int* __restrict__ step_buf,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long b1_b, unsigned long long b2_b,
    unsigned long long eps_b, unsigned long long wd_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float b1 = __uint_as_float((unsigned int)b1_b);
    float b2 = __uint_as_float((unsigned int)b2_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float step = (float)step_buf[0];
    float bc1 = 1.0f - powf(b1, step);
    float bc2 = 1.0f - powf(b2, step);
    float pv = p[i] * (1.0f - lr * wd);
    float gv = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gv;
    float vi = b2 * v[i] + (1.0f - b2) * gv * gv;
    m[i] = mi;
    v[i] = vi;
    p[i] = pv - lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
}

} // extern "C"
"#;
