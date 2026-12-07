//! Zero-Allocation Static-Buffer CPU & CUDA Kernels for `synop-graph`:
//! - Real single-pass `FusedAddRmsNorm` (`a + b -> (residual, rmsnorm(a+b, w, eps))`)
//! - Real single-pass `FusedBiasAct` (`act(x + bias)`)
//! - Static-slot `add_into`, `mul_into`, `activation_into`, `rmsnorm_into`, `add_bias_into`,
//!   `swiglu_into`, and `matmul_into` (cuBLASLt on CUDA, BLIS/multi-core on CPU) — zero allocations
//!   at execution time so the entire graph captures cleanly into `CUgraphExec`!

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

__global__ void synop_g_add(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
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

__global__ void synop_g_act(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long op
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = g_apply_act(x[i], op);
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

#[allow(clippy::too_many_arguments)]
pub fn matmul_into(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    m: usize,
    n: usize,
    k: usize,
    transpose_b: bool,
    out: &DenseTensor,
) -> ComputeResult<()> {
    match ctx.device_kind() {
        DeviceKind::CPU => {
            let as_ = cpu_f32_ref(a, m * k)?;
            let bs_ = cpu_f32_ref(b, n * k)?;
            let os = unsafe { cpu_f32_mut(out, m * n) };
            if !transpose_b {
                blis_gemm_f32(m, n, k, 1.0, as_, k, bs_, n, 0.0, os, n);
            } else {
                let cpu = ctx.cpu_device().unwrap();
                let op = os.as_mut_ptr() as usize;
                cpu.pool().parallel_for(m, 4, move |r0, r1| {
                    for r in r0..r1 {
                        let a_row = &as_[r * k..(r + 1) * k];
                        for c in 0..n {
                            let b_row = &bs_[c * k..(c + 1) * k];
                            let mut acc = 0.0f32;
                            for p in 0..k {
                                acc += a_row[p] * b_row[p];
                            }
                            unsafe { *(op as *mut f32).add(r * n + c) = acc };
                        }
                    }
                });
            }
        }
        DeviceKind::CUDA => {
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
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported device in synop-graph")),
    }
    Ok(())
}
