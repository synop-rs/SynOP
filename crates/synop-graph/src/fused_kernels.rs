//! Zero-Allocation Static-Buffer CPU & CUDA Kernels for `synop-graph`:
//! - Forward & Fused: `FusedAddRmsNorm`, `FusedBiasAct`, `Add`, `Sub`, `Mul`, `Scale`,
//!   `Activation`, `AddBias`, `RmsNorm`, `SwiGlu`, `MatMul` (cuBLASLt / BLIS)
//! - Backward & Loss: `ActivationBwd`, `BiasBwd`, `RmsNormBwd`, `SwiGluBwd`, `MseLossGrad`,
//!   and tiled `MatMul` with `transpose_a = true` — all with ZERO runtime allocations so the
//!   entire forward + rematerialization + backward graph captures cleanly into `CUgraphExec`!

use synop_compute::{
    ActivationOp, ComputeContext, ComputeError, ComputeResult, DenseTensor, DomainDispatchMode,
};
use synop_dtype::ScalarDType;
use synop_hal::{CopyEndpoint, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid, blis_gemm_f32};

use crate::backend_compiler::resolve_graph_dispatch_mode;

const CUDA_GRAPH_KERNELS_SRC: &str = r#"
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

fn compile_g_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        CUDA_GRAPH_KERNELS_SRC.as_bytes(),
    )
}

fn act_code(op: ActivationOp) -> u64 {
    op.tag_and_params().0 as u64
}

#[inline]
fn cpu_apply_act(v: f32, op: ActivationOp) -> f32 {
    op.eval_fwd(v)
}

#[inline]
fn cpu_apply_act_deriv(v: f32, op: ActivationOp) -> f32 {
    op.eval_bwd(v, 1.0)
}

#[inline]
fn cpu_f32_ref(t: &DenseTensor, numel: usize) -> ComputeResult<&[f32]> {
    let s = t.as_host_f32()?;
    Ok(&s[..numel])
}

#[inline]
fn write_cpu_f32(ctx: &ComputeContext, out: &DenseTensor, data: &[f32]) -> ComputeResult<()> {
    if out.buffer().as_host_slice().is_none() {
        return Err(ComputeError::InvalidArgument(
            "expected host-accessible output tensor",
        ));
    }
    if data.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    ctx.device().copy_async(
        ctx.stream().as_ref(),
        CopyEndpoint::host_slice(&bytes, false),
        CopyEndpoint::device_buf(out.buffer(), 0),
        bytes.len(),
    )?;
    Ok(())
}

#[inline]
fn write_cpu_u32(ctx: &ComputeContext, out: &DenseTensor, data: &[u32]) -> ComputeResult<()> {
    if out.buffer().as_host_slice().is_none() {
        return Err(ComputeError::InvalidArgument(
            "expected host-accessible output tensor",
        ));
    }
    if data.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    ctx.device().copy_async(
        ctx.stream().as_ref(),
        CopyEndpoint::host_slice(&bytes, false),
        CopyEndpoint::device_buf(out.buffer(), 0),
        bytes.len(),
    )?;
    Ok(())
}

pub fn add_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, numel)?;
            let bs_ = cpu_f32_ref(b, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = as_[i] + bs_[i];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_add")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn sub_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, numel)?;
            let bs_ = cpu_f32_ref(b, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = as_[i] - bs_[i];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_sub")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn mul_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, numel)?;
            let bs_ = cpu_f32_ref(b, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = as_[i] * bs_[i];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_mul")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn scale_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    factor_bits: u32,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let factor = f32::from_bits(factor_bits);
            let xs = cpu_f32_ref(x, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = xs[i] * factor;
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_scale")?;
            let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, factor_bits as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn activation_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    op: ActivationOp,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = cpu_apply_act(xs[i], op);
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_act")?;
            let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, act_code(op)],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn activation_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: ActivationOp,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, numel)?;
            let xs = cpu_f32_ref(x, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = dys[i] * cpu_apply_act_deriv(xs[i], op);
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_act_bwd")?;
            let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, act_code(op)],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn add_bias_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    bias: &DenseTensor,
    dims: &[i64],
    axis: usize,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let dim = dims[axis] as usize;
    let inner: usize = dims[axis + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let numel: usize = dims.iter().map(|&d| d as usize).product();
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, numel)?;
            let bs = cpu_f32_ref(bias, dim)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = xs[i] + bs[(i / inner) % dim];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_add_bias")?;
            let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), bias.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, dim as u64, inner as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn bias_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    dy_dims: &[i64],
    axis: usize,
    dim: usize,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let outer: usize = dy_dims[..axis].iter().map(|&d| d as usize).product::<usize>().max(1);
    let inner: usize = dy_dims[axis + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let numel = outer * dim * inner;
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, numel)?;
            let mut os = vec![0.0f32; dim];
            for o in 0..outer {
                for c in 0..dim {
                    let base = (o * dim + c) * inner;
                    let mut acc = 0.0f32;
                    for i in 0..inner {
                        acc += dys[base + i];
                    }
                    os[c] += acc;
                }
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_bias_bwd")?;
            let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(dim as u32, 256),
                    &bufs,
                    &[outer as u64, dim as u64, inner as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

/// Real single-pass Fused Bias + Activation kernel (`act(x + bias)`).
#[allow(clippy::too_many_arguments)]
pub fn fused_bias_act_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    bias: &DenseTensor,
    dims: &[i64],
    axis: usize,
    op: ActivationOp,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let dim = dims[axis] as usize;
    let inner: usize = dims[axis + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let numel: usize = dims.iter().map(|&d| d as usize).product();
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, numel)?;
            let bs = cpu_f32_ref(bias, dim)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                os[i] = cpu_apply_act(xs[i] + bs[(i / inner) % dim], op);
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_fused_bias_act")?;
            let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), bias.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[numel as u64, dim as u64, inner as u64, act_code(op)],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn rmsnorm_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    rows: usize,
    cols: usize,
    eps_bits: u32,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let eps = f32::from_bits(eps_bits);
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, rows * cols)?;
            let ws = cpu_f32_ref(w, cols)?;
            let mut os = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let base = r * cols;
                let mut ss = 0.0f32;
                for j in 0..cols {
                    let v = xs[base + j];
                    ss += v * v;
                }
                let rstd = 1.0f32 / (ss / cols as f32 + eps).sqrt();
                for j in 0..cols {
                    os[base + j] = xs[base + j] * rstd * ws[j];
                }
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_rmsnorm")?;
            let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), w.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(rows as u32, 256),
                    &bufs,
                    &[rows as u64, cols as u64, eps_bits as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    rows: usize,
    cols: usize,
    eps_bits: u32,
    out_dx: &DenseTensor,
    out_dw: &DenseTensor,
) -> ComputeResult<()> {
    let eps = f32::from_bits(eps_bits);
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, rows * cols)?;
            let xs = cpu_f32_ref(x, rows * cols)?;
            let ws = cpu_f32_ref(w, cols)?;
            let mut dxs = vec![0.0f32; rows * cols];
            let mut dws = vec![0.0f32; cols];
            for r in 0..rows {
                let base = r * cols;
                let mut ss = 0.0f32;
                let mut dot = 0.0f32;
                for j in 0..cols {
                    let xv = xs[base + j];
                    ss += xv * xv;
                    dot += dys[base + j] * ws[j] * xv;
                }
                let rstd = 1.0f32 / (ss / cols as f32 + eps).sqrt();
                let coeff = dot * (rstd * rstd * rstd) / cols as f32;
                for j in 0..cols {
                    let xv = xs[base + j];
                    let g = dys[base + j];
                    dxs[base + j] = g * ws[j] * rstd - xv * coeff;
                    dws[j] += g * xv * rstd;
                }
            }
            write_cpu_f32(ctx, out_dx, &dxs)?;
            write_cpu_f32(ctx, out_dw, &dws)?;
        }
        DomainDispatchMode::NativeCuda => {
            let kz = compile_g_fn(ctx, "synop_g_zero")?;
            ctx.device().launch(
                ctx.stream().as_ref(),
                kz.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(cols.div_ceil(256) as u32, 256),
                    &[out_dw.buffer()],
                    &[cols as u64],
                ),
                &ctx.exec_ctx(),
            )?;
            let k = compile_g_fn(ctx, "synop_g_rmsnorm_bwd")?;
            let bufs: [&dyn DeviceBuffer; 5] = [
                dy.buffer(),
                x.buffer(),
                w.buffer(),
                out_dx.buffer(),
                out_dw.buffer(),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(rows as u32, 256),
                    &bufs,
                    &[rows as u64, cols as u64, eps_bits as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

/// Real single-pass Fused Residual-Add + RMSNorm (`(a + b, rmsnorm(a + b, w, eps))`).
#[allow(clippy::too_many_arguments)]
pub fn fused_add_rmsnorm_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    w: &DenseTensor,
    rows: usize,
    cols: usize,
    eps_bits: u32,
    out_res: &DenseTensor,
    out_norm: &DenseTensor,
) -> ComputeResult<()> {
    let eps = f32::from_bits(eps_bits);
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, rows * cols)?;
            let bs_ = cpu_f32_ref(b, rows * cols)?;
            let ws = cpu_f32_ref(w, cols)?;
            let mut res = vec![0.0f32; rows * cols];
            let mut norm = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let base = r * cols;
                let mut ss = 0.0f32;
                for j in 0..cols {
                    let v = as_[base + j] + bs_[base + j];
                    res[base + j] = v;
                    ss += v * v;
                }
                let rstd = 1.0f32 / (ss / cols as f32 + eps).sqrt();
                for j in 0..cols {
                    norm[base + j] = res[base + j] * rstd * ws[j];
                }
            }
            write_cpu_f32(ctx, out_res, &res)?;
            write_cpu_f32(ctx, out_norm, &norm)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_fused_add_rmsnorm")?;
            let bufs: [&dyn DeviceBuffer; 5] = [
                a.buffer(),
                b.buffer(),
                w.buffer(),
                out_res.buffer(),
                out_norm.buffer(),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(rows as u32, 256),
                    &bufs,
                    &[rows as u64, cols as u64, eps_bits as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn swiglu_into(
    ctx: &ComputeContext,
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let gs = cpu_f32_ref(gate, numel)?;
            let us = cpu_f32_ref(up, numel)?;
            let mut os = vec![0.0f32; numel];
            for i in 0..numel {
                let g = gs[i];
                os[i] = (g / (1.0 + (-g).exp())) * us[i];
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_swiglu")?;
            let bufs: [&dyn DeviceBuffer; 3] = [gate.buffer(), up.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn swiglu_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
    out_dgate: &DenseTensor,
    out_dup: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, numel)?;
            let gs = cpu_f32_ref(gate, numel)?;
            let us = cpu_f32_ref(up, numel)?;
            let mut dg = vec![0.0f32; numel];
            let mut du = vec![0.0f32; numel];
            for i in 0..numel {
                let g = gs[i];
                let u = us[i];
                let go = dys[i];
                let s = 1.0f32 / (1.0 + (-g).exp());
                let silu_g = g * s;
                let dsilu_g = s + g * s * (1.0 - s);
                dg[i] = go * u * dsilu_g;
                du[i] = go * silu_g;
            }
            write_cpu_f32(ctx, out_dgate, &dg)?;
            write_cpu_f32(ctx, out_dup, &du)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_swiglu_bwd")?;
            let bufs: [&dyn DeviceBuffer; 5] = [
                dy.buffer(),
                gate.buffer(),
                up.buffer(),
                out_dgate.buffer(),
                out_dup.buffer(),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn mse_loss_grad_into(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
    out_loss: &DenseTensor,
    out_dpred: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let ps = cpu_f32_ref(pred, numel)?;
            let ts = cpu_f32_ref(target, numel)?;
            let mut dp = vec![0.0f32; numel];
            let inv_n = 1.0f32 / numel as f32;
            let two_inv_n = 2.0f32 * inv_n;
            let mut sq = 0.0f64;
            for i in 0..numel {
                let d = ps[i] - ts[i];
                dp[i] = two_inv_n * d;
                sq += (d as f64) * (d as f64);
            }
            let loss = (sq / numel as f64) as f32;
            write_cpu_f32(ctx, out_loss, &[loss])?;
            write_cpu_f32(ctx, out_dpred, &dp)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_mse_loss_grad")?;
            let bufs: [&dyn DeviceBuffer; 4] = [
                pred.buffer(),
                target.buffer(),
                out_loss.buffer(),
                out_dpred.buffer(),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(1, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn matmul_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    m: usize,
    n: usize,
    k: usize,
    transpose_a: bool,
    transpose_b: bool,
    out: &DenseTensor,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let as_ = cpu_f32_ref(a, m * k)?;
            let bs_ = cpu_f32_ref(b, n * k)?;
            let mut os = vec![0.0f32; m * n];
            if !transpose_a && !transpose_b {
                blis_gemm_f32(m, n, k, 1.0, as_, k, bs_, n, 0.0, &mut os, n);
            } else {
                let cpu = ctx
                    .service::<synop_hal::CpuDevice>()
                    .ok_or(ComputeError::InvalidArgument("CpuDevice service required for CPU graph matmul"))?;
                cpu.pool().parallel_for_chunks_mut(&mut os, n, 4, |r, out_row| {
                    for c in 0..n {
                        let mut acc = 0.0f32;
                        for p in 0..k {
                            let av = if transpose_a { as_[p * m + r] } else { as_[r * k + p] };
                            let bv = if transpose_b { bs_[c * k + p] } else { bs_[p * n + c] };
                            acc += av * bv;
                        }
                        out_row[c] = acc;
                    }
                });
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            if !transpose_a {
                let blas = ctx
                    .service::<synop_hal::CudaBlasService>()
                    .ok_or(ComputeError::InvalidArgument("CudaBlasService required for graph matmul"))?;
                blas.gemm_row_major(
                    ctx.stream().as_ref(),
                    m,
                    n,
                    k,
                    ScalarDType::F32,
                    ScalarDType::F32,
                    ScalarDType::F32,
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
            } else {
                let kern = compile_g_fn(ctx, "synop_g_matmul_ta")?;
                let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
                let tiles = m.div_ceil(16) * n.div_ceil(16);
                ctx.device().launch(
                    ctx.stream().as_ref(),
                    kern.as_ref(),
                    &KernelArgs::new(
                        LaunchGrid::new_1d(tiles as u32, 256),
                        &bufs,
                        &[m as u64, n as u64, k as u64, transpose_b as u64],
                    ),
                    &ctx.exec_ctx(),
                )?;
            }
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

// ============================================================================
// Priority 3C: Full LLM + In-Graph AdamW Static-Buffer Dispatch
// ============================================================================

pub fn embedding_into(
    ctx: &ComputeContext,
    table: &DenseTensor,
    ids: &DenseTensor,
    seq: usize,
    dim: usize,
    out: &DenseTensor,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let ts = table.as_host_f32()?;
            let is = ids.as_host_u32()?;
            let mut os = vec![0.0f32; seq * dim];
            for s in 0..seq {
                let tok = is[s] as usize;
                os[s * dim..(s + 1) * dim].copy_from_slice(&ts[tok * dim..(tok + 1) * dim]);
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_embedding")?;
            let bufs: [&dyn DeviceBuffer; 3] = [table.buffer(), ids.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d((seq * dim).div_ceil(256) as u32, 256), &bufs, &[seq as u64, dim as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn embedding_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    ids: &DenseTensor,
    seq: usize,
    vocab: usize,
    dim: usize,
    dtable: &DenseTensor,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, seq * dim)?;
            let is = ids.as_host_u32()?;
            let mut dt = vec![0.0f32; vocab * dim];
            for s in 0..seq {
                let tok = is[s] as usize;
                for d in 0..dim {
                    dt[tok * dim + d] += dys[s * dim + d];
                }
            }
            write_cpu_f32(ctx, dtable, &dt)?;
        }
        DomainDispatchMode::NativeCuda => {
            let kz = compile_g_fn(ctx, "synop_g_zero")?;
            ctx.device().launch(
                ctx.stream().as_ref(),
                kz.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d((vocab * dim).div_ceil(256) as u32, 256), &[dtable.buffer()], &[(vocab * dim) as u64]),
                &ctx.exec_ctx(),
            )?;
            let k = compile_g_fn(ctx, "synop_g_embedding_bwd")?;
            let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), ids.buffer(), dtable.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d((seq * dim).div_ceil(256) as u32, 256), &bufs, &[seq as u64, dim as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn rope_into(
    ctx: &ComputeContext,
    x: &DenseTensor,
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    theta_bits: u32,
    inverse: bool,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let half = head_dim / 2;
    let theta = f32::from_bits(theta_bits);
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let xs = cpu_f32_ref(x, seq * n_heads * head_dim)?;
            let mut os = vec![0.0f32; seq * n_heads * head_dim];
            for s in 0..seq {
                for h in 0..n_heads {
                    let base = (s * n_heads + h) * head_dim;
                    for p in 0..half {
                        let freq = 1.0f32 / theta.powf((2 * p) as f32 / head_dim as f32);
                        let ang = (s as f32) * freq;
                        let c = ang.cos();
                        let sn = if inverse { -ang.sin() } else { ang.sin() };
                        let x0 = xs[base + p];
                        let x1 = xs[base + p + half];
                        os[base + p] = x0 * c - x1 * sn;
                        os[base + p + half] = x0 * sn + x1 * c;
                    }
                }
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_rope")?;
            let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
            let total = seq * n_heads * half;
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                    &bufs,
                    &[seq as u64, n_heads as u64, head_dim as u64, theta_bits as u64, inverse as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn causal_sdpa_into(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_t: &DenseTensor,
    v: &DenseTensor,
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let stride = n_heads * head_dim;
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let qs = cpu_f32_ref(q, seq * stride)?;
            let ks = cpu_f32_ref(k_t, seq * stride)?;
            let vs = cpu_f32_ref(v, seq * stride)?;
            let mut os = vec![0.0f32; seq * stride];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            for h in 0..n_heads {
                for i in 0..seq {
                    let mut mx = f32::NEG_INFINITY;
                    let mut scores = vec![0.0f32; i + 1];
                    for j in 0..=i {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += qs[i * stride + h * head_dim + d] * ks[j * stride + h * head_dim + d];
                        }
                        let sc = dot * scale;
                        scores[j] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut se = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - mx).exp();
                        se += *sc;
                    }
                    let inv_se = 1.0 / se;
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for j in 0..=i {
                            acc += (scores[j] * inv_se) * vs[j * stride + h * head_dim + d];
                        }
                        os[i * stride + h * head_dim + d] = acc;
                    }
                }
            }
            write_cpu_f32(ctx, out, &os)?;
        }
        DomainDispatchMode::NativeCuda => {
            let kern = compile_g_fn(ctx, "synop_g_causal_sdpa_fwd")?;
            let bufs: [&dyn DeviceBuffer; 4] = [q.buffer(), k_t.buffer(), v.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d((n_heads * seq).div_ceil(128) as u32, 128),
                    &bufs,
                    &[seq as u64, n_heads as u64, head_dim as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn causal_sdpa_bwd_into(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    q: &DenseTensor,
    k_t: &DenseTensor,
    v: &DenseTensor,
    o: &DenseTensor,
    seq: usize,
    n_heads: usize,
    head_dim: usize,
    dq: &DenseTensor,
    dk: &DenseTensor,
    dv: &DenseTensor,
) -> ComputeResult<()> {
    let stride = n_heads * head_dim;
    let total = seq * stride;
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let dys = cpu_f32_ref(dy, total)?;
            let qs = cpu_f32_ref(q, total)?;
            let ks = cpu_f32_ref(k_t, total)?;
            let vs = cpu_f32_ref(v, total)?;
            let os = cpu_f32_ref(o, total)?;
            let mut dqs = vec![0.0f32; total];
            let mut dks = vec![0.0f32; total];
            let mut dvs = vec![0.0f32; total];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            for h in 0..n_heads {
                for i in 0..seq {
                    let mut d_i = 0.0f32;
                    for d in 0..head_dim {
                        d_i += dys[i * stride + h * head_dim + d] * os[i * stride + h * head_dim + d];
                    }
                    let mut mx = f32::NEG_INFINITY;
                    let mut scores = vec![0.0f32; i + 1];
                    for j in 0..=i {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += qs[i * stride + h * head_dim + d] * ks[j * stride + h * head_dim + d];
                        }
                        let sc = dot * scale;
                        scores[j] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut se = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - mx).exp();
                        se += *sc;
                    }
                    let inv_se = 1.0 / se;
                    for j in 0..=i {
                        let p = scores[j] * inv_se;
                        let mut dp = 0.0f32;
                        for d in 0..head_dim {
                            dp += dys[i * stride + h * head_dim + d] * vs[j * stride + h * head_dim + d];
                        }
                        let ds = p * (dp - d_i) * scale;
                        for d in 0..head_dim {
                            let iq = i * stride + h * head_dim + d;
                            let ik = j * stride + h * head_dim + d;
                            dqs[iq] += ds * ks[ik];
                            dks[ik] += ds * qs[iq];
                            dvs[ik] += p * dys[iq];
                        }
                    }
                }
            }
            write_cpu_f32(ctx, dq, &dqs)?;
            write_cpu_f32(ctx, dk, &dks)?;
            write_cpu_f32(ctx, dv, &dvs)?;
        }
        DomainDispatchMode::NativeCuda => {
            let kz = compile_g_fn(ctx, "synop_g_zero")?;
            for buf in [dk.buffer(), dv.buffer()] {
                ctx.device().launch(
                    ctx.stream().as_ref(),
                    kz.as_ref(),
                    &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &[buf], &[total as u64]),
                    &ctx.exec_ctx(),
                )?;
            }
            let kern = compile_g_fn(ctx, "synop_g_causal_sdpa_bwd")?;
            let bufs: [&dyn DeviceBuffer; 8] = [
                dy.buffer(), q.buffer(), k_t.buffer(), v.buffer(), o.buffer(),
                dq.buffer(), dk.buffer(), dv.buffer(),
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d((n_heads * seq).div_ceil(128) as u32, 128),
                    &bufs,
                    &[seq as u64, n_heads as u64, head_dim as u64],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn ce_loss_grad_into(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    targets: &DenseTensor,
    rows: usize,
    vocab: usize,
    out_loss: &DenseTensor,
    dlogits: &DenseTensor,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let ls = cpu_f32_ref(logits, rows * vocab)?;
            let ts = targets.as_host_u32()?;
            let mut dl = vec![0.0f32; rows * vocab];
            let inv_r = 1.0f64 / rows as f64;
            let mut sum_l = 0.0f64;
            for r in 0..rows {
                let base = r * vocab;
                let tgt = ts[r] as usize;
                let mut mx = f64::NEG_INFINITY;
                for c in 0..vocab { mx = mx.max(ls[base + c] as f64); }
                let mut se = 0.0f64;
                for c in 0..vocab { se += (ls[base + c] as f64 - mx).exp(); }
                let lse = mx + se.ln();
                sum_l += -(ls[base + tgt] as f64 - lse);
                for c in 0..vocab {
                    let p = (ls[base + c] as f64 - lse).exp();
                    dl[base + c] = ((p - if c == tgt { 1.0 } else { 0.0 }) * inv_r) as f32;
                }
            }
            let loss = (sum_l * inv_r) as f32;
            write_cpu_f32(ctx, out_loss, &[loss])?;
            write_cpu_f32(ctx, dlogits, &dl)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_ce_loss_grad")?;
            let bufs: [&dyn DeviceBuffer; 4] = [logits.buffer(), targets.buffer(), out_loss.buffer(), dlogits.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(1, 256), &bufs, &[rows as u64, vocab as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

pub fn inc_u32_into(ctx: &ComputeContext, counter: &DenseTensor) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let next = counter.as_host_u32()?[0] + 1;
            write_cpu_u32(ctx, counter, &[next])?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_inc_u32")?;
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(1, 1), &[counter.buffer()], &[]),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn adamw_in_graph_into(
    ctx: &ComputeContext,
    param: &DenseTensor,
    grad: &DenseTensor,
    m: &DenseTensor,
    v: &DenseTensor,
    step_buf: &DenseTensor,
    numel: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
) -> ComputeResult<()> {
    match resolve_graph_dispatch_mode(ctx.device_kind())? {
        DomainDispatchMode::NativeCpu => {
            let step = step_buf.as_host_u32()?[0] as i32;
            let bc1 = 1.0 - beta1.powi(step);
            let bc2 = 1.0 - beta2.powi(step);
            let mut ps = cpu_f32_ref(param, numel)?.to_vec();
            let mut ms = cpu_f32_ref(m, numel)?.to_vec();
            let mut vs = cpu_f32_ref(v, numel)?.to_vec();
            {
                let gs = cpu_f32_ref(grad, numel)?;
                for i in 0..numel {
                    let pv = ps[i] * (1.0 - lr * weight_decay);
                    let gv = gs[i];
                    let mi = beta1 * ms[i] + (1.0 - beta1) * gv;
                    let vi = beta2 * vs[i] + (1.0 - beta2) * gv * gv;
                    ms[i] = mi;
                    vs[i] = vi;
                    ps[i] = pv - lr * (mi / bc1) / ((vi / bc2).sqrt() + eps);
                }
            }
            write_cpu_f32(ctx, m, &ms)?;
            write_cpu_f32(ctx, v, &vs)?;
            write_cpu_f32(ctx, param, &ps)?;
        }
        DomainDispatchMode::NativeCuda => {
            let k = compile_g_fn(ctx, "synop_g_adamw_in_graph")?;
            let bufs: [&dyn DeviceBuffer; 5] = [param.buffer(), grad.buffer(), m.buffer(), v.buffer(), step_buf.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
                    &bufs,
                    &[
                        numel as u64,
                        lr.to_bits() as u64,
                        beta1.to_bits() as u64,
                        beta2.to_bits() as u64,
                        eps.to_bits() as u64,
                        weight_decay.to_bits() as u64,
                    ],
                ),
                &ctx.exec_ctx(),
            )?;
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}
