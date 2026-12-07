//! Zero-Allocation Static-Buffer CPU & CUDA Kernels for `synop-graph`:
//! - Forward & Fused: `FusedAddRmsNorm`, `FusedBiasAct`, `Add`, `Sub`, `Mul`, `Scale`,
//!   `Activation`, `AddBias`, `RmsNorm`, `SwiGlu`, `MatMul` (cuBLASLt / BLIS)
//! - Backward & Loss: `ActivationBwd`, `BiasBwd`, `RmsNormBwd`, `SwiGluBwd`, `MseLossGrad`,
//!   and tiled `MatMul` with `transpose_a = true` — all with ZERO runtime allocations so the
//!   entire forward + rematerialization + backward graph captures cleanly into `CUgraphExec`!

use synop_compute::{ActivationOp, ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid, blis_gemm_f32};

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

} // extern "C"
"#;

fn compile_g_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_kernel(entry, |dev| {
        let spec = KernelSpec::new(
            entry,
            entry,
            DeviceKind::CUDA,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            CUDA_GRAPH_KERNELS_SRC.as_bytes(),
        );
        dev.compile_kernel(&spec)
    })
}

fn act_code(op: ActivationOp) -> u64 {
    match op {
        ActivationOp::Relu => 0,
        ActivationOp::Gelu => 1,
        ActivationOp::Silu => 2,
        ActivationOp::Sigmoid => 3,
        ActivationOp::Tanh => 4,
    }
}

#[inline]
fn cpu_apply_act(v: f32, op: ActivationOp) -> f32 {
    match op {
        ActivationOp::Relu => v.max(0.0),
        ActivationOp::Gelu => {
            let k = 0.797_884_56_f32;
            0.5 * v * (1.0 + (k * (v + 0.044_715 * v * v * v)).tanh())
        }
        ActivationOp::Silu => v / (1.0 + (-v).exp()),
        ActivationOp::Sigmoid => 1.0 / (1.0 + (-v).exp()),
        ActivationOp::Tanh => v.tanh(),
    }
}

#[inline]
fn cpu_apply_act_deriv(v: f32, op: ActivationOp) -> f32 {
    match op {
        ActivationOp::Relu => if v > 0.0 { 1.0 } else { 0.0 },
        ActivationOp::Gelu => {
            let k = 0.797_884_56_f32;
            let x2 = v * v;
            let inner = k * (v + 0.044_715 * v * x2);
            let t = inner.tanh();
            let sech2 = 1.0 - t * t;
            let d_inner = k * (1.0 + 3.0 * 0.044_715 * x2);
            0.5 * (1.0 + t) + 0.5 * v * sech2 * d_inner
        }
        ActivationOp::Silu => {
            let s = 1.0 / (1.0 + (-v).exp());
            s + v * s * (1.0 - s)
        }
        ActivationOp::Sigmoid => {
            let s = 1.0 / (1.0 + (-v).exp());
            s * (1.0 - s)
        }
        ActivationOp::Tanh => {
            let t = v.tanh();
            1.0 - t * t
        }
    }
}

/// SAFETY helper: returns mutable slice over the first `numel` f32 elements of a CPU `DenseTensor`.
/// Caller (`GraphExecutor`) guarantees via `MemoryPlanner` liveness intervals that output buffers
/// are strictly disjoint from all input buffers of the current node.
#[inline]
unsafe fn cpu_f32_mut(t: &DenseTensor, numel: usize) -> &'static mut [f32] {
    debug_assert!(t.buffer().byte_len() >= numel * 4);
    std::slice::from_raw_parts_mut(t.buffer().raw_ptr() as *mut f32, numel)
}

#[inline]
fn cpu_f32_ref(t: &DenseTensor, numel: usize) -> ComputeResult<&[f32]> {
    let s = t.as_host_f32()?;
    Ok(&s[..numel])
}

pub fn add_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &DenseTensor,
    numel: usize,
) -> ComputeResult<()> {
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let as_ = cpu_f32_ref(a, numel)?;
            let bs_ = cpu_f32_ref(b, numel)?;
            let os = unsafe { cpu_f32_mut(out, numel) };
            for i in 0..numel {
                os[i] = as_[i] + bs_[i];
            }
        }
        DeviceKind::CUDA => {
            let k = compile_g_fn(ctx, "synop_g_add")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let as_ = cpu_f32_ref(a, numel)?;
            let bs_ = cpu_f32_ref(b, numel)?;
            let os = unsafe { cpu_f32_mut(out, numel) };
            for i in 0..numel {
                os[i] = as_[i] - bs_[i];
            }
        }
        DeviceKind::CUDA => {
            let k = compile_g_fn(ctx, "synop_g_sub")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let as_ = cpu_f32_ref(a, numel)?;
            let bs_ = cpu_f32_ref(b, numel)?;
            let os = unsafe { cpu_f32_mut(out, numel) };
            for i in 0..numel {
                os[i] = as_[i] * bs_[i];
            }
        }
        DeviceKind::CUDA => {
            let k = compile_g_fn(ctx, "synop_g_mul")?;
            let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let factor = f32::from_bits(factor_bits);
            let xs = cpu_f32_ref(x, numel)?;
            let os = unsafe { cpu_f32_mut(out, numel) };
            for i in 0..numel {
                os[i] = xs[i] * factor;
            }
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let xs = cpu_f32_ref(x, numel)?;
            let os = unsafe { cpu_f32_mut(out, numel) };
            for i in 0..numel {
                os[i] = cpu_apply_act(xs[i], op);
            }
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let dys = cpu_f32_ref(dy, numel)?;
            let xs = cpu_f32_ref(x, numel)?;
            let os = unsafe { cpu_f32_mut(out, numel) };
            for i in 0..numel {
                os[i] = dys[i] * cpu_apply_act_deriv(xs[i], op);
            }
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let xs = cpu_f32_ref(x, numel)?;
            let bs = cpu_f32_ref(bias, dim)?;
            let os = unsafe { cpu_f32_mut(out, numel) };
            for i in 0..numel {
                os[i] = xs[i] + bs[(i / inner) % dim];
            }
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let dys = cpu_f32_ref(dy, numel)?;
            let os = unsafe { cpu_f32_mut(out, dim) };
            os.fill(0.0);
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
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let xs = cpu_f32_ref(x, numel)?;
            let bs = cpu_f32_ref(bias, dim)?;
            let os = unsafe { cpu_f32_mut(out, numel) };
            for i in 0..numel {
                os[i] = cpu_apply_act(xs[i] + bs[(i / inner) % dim], op);
            }
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let xs = cpu_f32_ref(x, rows * cols)?;
            let ws = cpu_f32_ref(w, cols)?;
            let os = unsafe { cpu_f32_mut(out, rows * cols) };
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
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let dys = cpu_f32_ref(dy, rows * cols)?;
            let xs = cpu_f32_ref(x, rows * cols)?;
            let ws = cpu_f32_ref(w, cols)?;
            let dxs = unsafe { cpu_f32_mut(out_dx, rows * cols) };
            let dws = unsafe { cpu_f32_mut(out_dw, cols) };
            dws.fill(0.0);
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
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let as_ = cpu_f32_ref(a, rows * cols)?;
            let bs_ = cpu_f32_ref(b, rows * cols)?;
            let ws = cpu_f32_ref(w, cols)?;
            let res = unsafe { cpu_f32_mut(out_res, rows * cols) };
            let norm = unsafe { cpu_f32_mut(out_norm, rows * cols) };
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
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let gs = cpu_f32_ref(gate, numel)?;
            let us = cpu_f32_ref(up, numel)?;
            let os = unsafe { cpu_f32_mut(out, numel) };
            for i in 0..numel {
                let g = gs[i];
                os[i] = (g / (1.0 + (-g).exp())) * us[i];
            }
        }
        DeviceKind::CUDA => {
            let k = compile_g_fn(ctx, "synop_g_swiglu")?;
            let bufs: [&dyn DeviceBuffer; 3] = [gate.buffer(), up.buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &[numel as u64]),
                &ctx.exec_ctx(),
            )?;
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let dys = cpu_f32_ref(dy, numel)?;
            let gs = cpu_f32_ref(gate, numel)?;
            let us = cpu_f32_ref(up, numel)?;
            let dg = unsafe { cpu_f32_mut(out_dgate, numel) };
            let du = unsafe { cpu_f32_mut(out_dup, numel) };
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
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let ps = cpu_f32_ref(pred, numel)?;
            let ts = cpu_f32_ref(target, numel)?;
            let ls = unsafe { cpu_f32_mut(out_loss, 1) };
            let dp = unsafe { cpu_f32_mut(out_dpred, numel) };
            let inv_n = 1.0f32 / numel as f32;
            let two_inv_n = 2.0f32 * inv_n;
            let mut sq = 0.0f64;
            for i in 0..numel {
                let d = ps[i] - ts[i];
                dp[i] = two_inv_n * d;
                sq += (d as f64) * (d as f64);
            }
            ls[0] = (sq / numel as f64) as f32;
        }
        DeviceKind::CUDA => {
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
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
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let as_ = cpu_f32_ref(a, m * k)?;
            let bs_ = cpu_f32_ref(b, n * k)?;
            let os = unsafe { cpu_f32_mut(out, m * n) };
            if !transpose_a && !transpose_b {
                blis_gemm_f32(m, n, k, 1.0, as_, k, bs_, n, 0.0, os, n);
            } else {
                let cpu = ctx.cpu_device().unwrap();
                let op = os.as_mut_ptr() as usize;
                cpu.pool().parallel_for(m, 4, move |r0, r1| {
                    for r in r0..r1 {
                        for c in 0..n {
                            let mut acc = 0.0f32;
                            for p in 0..k {
                                let av = if transpose_a { as_[p * m + r] } else { as_[r * k + p] };
                                let bv = if transpose_b { bs_[c * k + p] } else { bs_[p * n + c] };
                                acc += av * bv;
                            }
                            unsafe { *(op as *mut f32).add(r * n + c) = acc };
                        }
                    }
                });
            }
        }
        DeviceKind::CUDA => {
            if !transpose_a {
                let blas = ctx
                    .cuda_blas()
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
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}
