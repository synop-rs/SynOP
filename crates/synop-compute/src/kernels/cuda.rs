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

// 6. Fused Online-Softmax FlashAttention SDPA (zero-copy GQA + causal mask + ln LSE).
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
    const float* k_head = K + (bi * h_kv + hkv) * s_kv * head_dim;
    const float* v_head = V + (bi * h_kv + hkv) * s_kv * head_dim;
    float* o_ptr = O + ((bi * h_q + hq) * s_q + qi) * head_dim;

    unsigned long long max_kv = is_causal ? ((qi + 1 < s_kv) ? (qi + 1) : s_kv) : s_kv;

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

/// Fused GPU FlashAttention Online-Softmax SDPA with zero-copy GQA, causal mask, and FP32 `ln` LSE.
pub fn cuda_flash_sdpa_f32(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    is_causal: bool,
    scale: f32,
    out: &mut DenseTensor,
    lse_out: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let (b, h_q, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_kv) = (kd[1], kd[2]);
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
        s_kv as u64,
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
