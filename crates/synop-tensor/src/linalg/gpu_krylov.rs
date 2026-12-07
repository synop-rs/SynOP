//! GPU-Resident Krylov Vector Kernels & Iterative Solvers (`CG`, `PCG`, `GMRES(m)`, `BiCGSTAB`, `MINRES`).
//!
//! All Krylov vectors (`x, r, p, z, v_basis, w_curr, ...`) stay 100% resident in GPU VRAM across every
//! iteration — ZERO full-vector GPU <-> Host roundtrips!
//! - 6 cached per-device NVRTC CUDA kernels (`axpy`, `axpby`, `sub`, `scale_copy`, `lincomb3`, `dot_partial`)
//! - All vector updates accumulate in `double` precision before storing `float` for high numerical stability.
//! - `dot_partial` uses a grid-stride loop (`<= 256` blocks) with `__shared__ double` tree reduction,
//!   transferring at most `<= 2 KiB` of partial FP64 sums to Host regardless of vector length `N`!

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::{
    CompiledKernel, CopyEndpoint, DeviceBuffer, DeviceHandle, DeviceKind, ExecutionContext,
    KernelArgs, KernelSpec, LaunchGrid,
};

use crate::linalg::exact::{KrylovIterativeSolver, LinearOperator};
use crate::meta::{Tensor, TensorError, TensorResult};

static GPU_KRYLOV_KERNEL_LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// Returns total number of GPU-resident Krylov vector kernel launches executed in this process.
pub fn gpu_krylov_kernel_launches() -> u64 {
    GPU_KRYLOV_KERNEL_LAUNCHES.load(Ordering::Relaxed)
}

const CUDA_KRYLOV_AXPY_SRC: &str = r#"
extern "C" __global__ void synop_krylov_axpy_f32(
    float* y,
    const float* x,
    double alpha,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = (float)(alpha * (double)x[i] + (double)y[i]);
    }
}
"#;

const CUDA_KRYLOV_AXPBY_SRC: &str = r#"
extern "C" __global__ void synop_krylov_axpby_f32(
    float* y,
    const float* x,
    double alpha,
    double beta,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = (float)(alpha * (double)x[i] + beta * (double)y[i]);
    }
}
"#;

const CUDA_KRYLOV_SUB_SRC: &str = r#"
extern "C" __global__ void synop_krylov_sub_f32(
    float* out,
    const float* a,
    const float* b,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = (float)((double)a[i] - (double)b[i]);
    }
}
"#;

const CUDA_KRYLOV_SCALE_COPY_SRC: &str = r#"
extern "C" __global__ void synop_krylov_scale_copy_f32(
    float* out,
    const float* x,
    double alpha,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = (float)(alpha * (double)x[i]);
    }
}
"#;

// Buffers MUST precede scalars to match `synop_hal::KernelArgs::new(grid, &bufs, &scalars)`.
// No `__restrict__` so in-place aliasing (`out == a` or `out == b`) is strictly UB-free!
const CUDA_KRYLOV_LINCOMB3_SRC: &str = r#"
extern "C" __global__ void synop_krylov_lincomb3_f32(
    float* out,
    const float* a,
    const float* b,
    const float* c,
    double alpha,
    double beta,
    double gamma,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = (float)(alpha * (double)a[i] + beta * (double)b[i] + gamma * (double)c[i]);
    }
}
"#;

const CUDA_KRYLOV_DOT_PARTIAL_SRC: &str = r#"
extern "C" __global__ void synop_krylov_dot_partial_f32(
    const float* a,
    const float* b,
    double* partial,
    int n
) {
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    double acc = 0.0;
    for (int i = idx; i < n; i += stride) {
        acc += (double)a[i] * (double)b[i];
    }
    sdata[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial[blockIdx.x] = sdata[0];
    }
}
"#;

fn get_or_compile_krylov_kernel(
    ctx: &ComputeContext,
    name: &'static str,
    src: &'static str,
) -> TensorResult<Arc<dyn CompiledKernel>> {
    static CACHE: OnceLock<RwLock<HashMap<(DeviceHandle, &'static str), Arc<dyn CompiledKernel>>>> =
        OnceLock::new();
    let map = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let key = (ctx.device().handle(), name);
    if let Some(hit) = map.read().unwrap().get(&key).cloned() {
        return Ok(hit);
    }
    let spec = KernelSpec::new(
        name,
        name,
        DeviceKind::CUDA,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        src.as_bytes(),
    );
    let compiled: Arc<dyn CompiledKernel> = Arc::from(
        ctx.device()
            .compile_kernel(&spec)
            .map_err(|e| TensorError::Compute(format!("krylov NVRTC compile {name}: {e:?}")))?,
    );
    map.write().unwrap().insert(key, Arc::clone(&compiled));
    Ok(compiled)
}

fn clone_gpu_vec(ctx: &ComputeContext, src: &Tensor) -> TensorResult<Tensor> {
    let d = src.as_dense();
    let shape: Vec<i64> = d.dims()[..d.rank()].iter().map(|&x| x as i64).collect();
    let dst = DenseTensor::allocate(ctx, &shape, d.dtype())?;
    if d.byte_len() > 0 {
        ctx.device()
            .copy_async(
                ctx.stream().as_ref(),
                CopyEndpoint::device_buf(d.buffer(), 0),
                CopyEndpoint::device_buf(dst.buffer(), 0),
                d.byte_len(),
            )
            .map_err(|e| TensorError::Compute(format!("krylov D2D copy: {e:?}")))?;
    }
    Ok(Tensor::from_dense(dst))
}

#[inline]
fn grid_1d_for(n: usize) -> LaunchGrid {
    let blocks = ((n as u32) + 255) / 256;
    LaunchGrid::new_1d(blocks.max(1), 256)
}

/// GPU-resident `y += alpha * x` (`F32`, zero host roundtrip).
pub fn gpu_axpy_f32(ctx: &ComputeContext, y: &Tensor, x: &Tensor, alpha: f64) -> TensorResult<()> {
    let n = y.numel();
    if n == 0 || alpha == 0.0 {
        return Ok(());
    }
    let kern = get_or_compile_krylov_kernel(ctx, "synop_krylov_axpy_f32", CUDA_KRYLOV_AXPY_SRC)?;
    let bufs: [&dyn DeviceBuffer; 2] = [y.as_dense().buffer(), x.as_dense().buffer()];
    let scalars = [alpha.to_bits(), n as u64];
    let args = KernelArgs::new(grid_1d_for(n), &bufs, &scalars);
    ctx.device()
        .launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &args,
            &ExecutionContext::default(),
        )
        .map_err(|e| TensorError::Compute(format!("gpu_axpy_f32 launch: {e:?}")))?;
    GPU_KRYLOV_KERNEL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// GPU-resident `y = alpha * x + beta * y` (`F32`, zero host roundtrip).
pub fn gpu_axpby_f32(
    ctx: &ComputeContext,
    y: &Tensor,
    x: &Tensor,
    alpha: f64,
    beta: f64,
) -> TensorResult<()> {
    let n = y.numel();
    if n == 0 {
        return Ok(());
    }
    let kern = get_or_compile_krylov_kernel(ctx, "synop_krylov_axpby_f32", CUDA_KRYLOV_AXPBY_SRC)?;
    let bufs: [&dyn DeviceBuffer; 2] = [y.as_dense().buffer(), x.as_dense().buffer()];
    let scalars = [alpha.to_bits(), beta.to_bits(), n as u64];
    let args = KernelArgs::new(grid_1d_for(n), &bufs, &scalars);
    ctx.device()
        .launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &args,
            &ExecutionContext::default(),
        )
        .map_err(|e| TensorError::Compute(format!("gpu_axpby_f32 launch: {e:?}")))?;
    GPU_KRYLOV_KERNEL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// GPU-resident `out = a - b` (`F32`).
pub fn gpu_sub_f32(ctx: &ComputeContext, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
    let n = a.numel();
    let out = Tensor::from_dense(DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F32)?);
    if n == 0 {
        return Ok(out);
    }
    let kern = get_or_compile_krylov_kernel(ctx, "synop_krylov_sub_f32", CUDA_KRYLOV_SUB_SRC)?;
    let bufs: [&dyn DeviceBuffer; 3] = [
        out.as_dense().buffer(),
        a.as_dense().buffer(),
        b.as_dense().buffer(),
    ];
    let scalars = [n as u64];
    let args = KernelArgs::new(grid_1d_for(n), &bufs, &scalars);
    ctx.device()
        .launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &args,
            &ExecutionContext::default(),
        )
        .map_err(|e| TensorError::Compute(format!("gpu_sub_f32 launch: {e:?}")))?;
    GPU_KRYLOV_KERNEL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

/// GPU-resident `out = alpha * x` (`F32`).
pub fn gpu_scale_copy_f32(ctx: &ComputeContext, x: &Tensor, alpha: f64) -> TensorResult<Tensor> {
    let n = x.numel();
    let out = Tensor::from_dense(DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F32)?);
    if n == 0 {
        return Ok(out);
    }
    let kern = get_or_compile_krylov_kernel(
        ctx,
        "synop_krylov_scale_copy_f32",
        CUDA_KRYLOV_SCALE_COPY_SRC,
    )?;
    let bufs: [&dyn DeviceBuffer; 2] = [out.as_dense().buffer(), x.as_dense().buffer()];
    let scalars = [alpha.to_bits(), n as u64];
    let args = KernelArgs::new(grid_1d_for(n), &bufs, &scalars);
    ctx.device()
        .launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &args,
            &ExecutionContext::default(),
        )
        .map_err(|e| TensorError::Compute(format!("gpu_scale_copy_f32 launch: {e:?}")))?;
    GPU_KRYLOV_KERNEL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

/// Fused 1-pass GPU-resident 3-vector linear combination: `out = alpha*a + beta*b + gamma*c`.
pub fn gpu_lincomb3_f32(
    ctx: &ComputeContext,
    out: &Tensor,
    a: &Tensor,
    alpha: f64,
    b: &Tensor,
    beta: f64,
    c: &Tensor,
    gamma: f64,
) -> TensorResult<()> {
    let n = out.numel();
    if n == 0 {
        return Ok(());
    }
    let kern =
        get_or_compile_krylov_kernel(ctx, "synop_krylov_lincomb3_f32", CUDA_KRYLOV_LINCOMB3_SRC)?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        out.as_dense().buffer(),
        a.as_dense().buffer(),
        b.as_dense().buffer(),
        c.as_dense().buffer(),
    ];
    let scalars = [alpha.to_bits(), beta.to_bits(), gamma.to_bits(), n as u64];
    let args = KernelArgs::new(grid_1d_for(n), &bufs, &scalars);
    ctx.device()
        .launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &args,
            &ExecutionContext::default(),
        )
        .map_err(|e| TensorError::Compute(format!("gpu_lincomb3_f32 launch: {e:?}")))?;
    GPU_KRYLOV_KERNEL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// GPU-resident FP64-accumulated dot product: transfers at most `<= 256` partial `f64` sums (`<= 2 KiB`)!
pub fn gpu_dot_f32(
    ctx: &ComputeContext,
    a: &Tensor,
    b: &Tensor,
    partial_scratch: &DenseTensor,
) -> TensorResult<f64> {
    let n = a.numel();
    if n == 0 {
        return Ok(0.0);
    }
    let blocks = ((n + 255) / 256).min(256) as u32;
    let kern = get_or_compile_krylov_kernel(
        ctx,
        "synop_krylov_dot_partial_f32",
        CUDA_KRYLOV_DOT_PARTIAL_SRC,
    )?;
    let bufs: [&dyn DeviceBuffer; 3] = [
        a.as_dense().buffer(),
        b.as_dense().buffer(),
        partial_scratch.buffer(),
    ];
    let scalars = [n as u64];
    let grid = LaunchGrid::new_1d(blocks.max(1), 256);
    let args = KernelArgs::new(grid, &bufs, &scalars);
    ctx.device()
        .launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &args,
            &ExecutionContext::default(),
        )
        .map_err(|e| TensorError::Compute(format!("gpu_dot_f32 launch: {e:?}")))?;
    GPU_KRYLOV_KERNEL_LAUNCHES.fetch_add(1, Ordering::Relaxed);

    // Copy ONLY `blocks * 8` bytes (<= 2 KiB, even for multi-million element vectors!)
    let nbytes = (blocks as usize) * 8;
    let mut host_bytes = vec![0u8; nbytes];
    ctx.device()
        .copy_async(
            ctx.stream().as_ref(),
            CopyEndpoint::device_buf(partial_scratch.buffer(), 0),
            CopyEndpoint::host_slice_mut(&mut host_bytes, false),
            nbytes,
        )
        .map_err(|e| TensorError::Compute(format!("gpu_dot_f32 partial D2H: {e:?}")))?;
    ctx.synchronize()?;
    let mut sum = 0.0f64;
    for chunk in host_bytes.chunks_exact(8) {
        sum += f64::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok(sum)
}

fn gpu_norm_f32(ctx: &ComputeContext, a: &Tensor, scratch: &DenseTensor) -> TensorResult<f64> {
    Ok(gpu_dot_f32(ctx, a, a, scratch)?.max(0.0).sqrt())
}

fn alloc_dot_scratch(ctx: &ComputeContext) -> TensorResult<DenseTensor> {
    Ok(DenseTensor::allocate(ctx, &[256], ScalarDType::F64)?)
}

// ============================================================================
// GPU-Resident Krylov Solvers (Zero Full-Vector GPU <-> Host Roundtrips!)
// ============================================================================

impl KrylovIterativeSolver {
    pub(crate) fn solve_cg_gpu(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
    ) -> TensorResult<(Tensor, u32, f64)> {
        let (n, _) = op.shape();
        let scratch = alloc_dot_scratch(ctx)?;
        let b_norm = gpu_norm_f32(ctx, rhs, &scratch)?.max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);

        let x = match x0 {
            Some(t) => clone_gpu_vec(ctx, t)?,
            None => Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?,
        };
        let ax = op.matvec(ctx, &x)?;
        let r = gpu_sub_f32(ctx, rhs, &ax)?;
        let p = clone_gpu_vec(ctx, &r)?;
        let mut rs_old = gpu_dot_f32(ctx, &r, &r, &scratch)?;
        let mut res = rs_old.max(0.0).sqrt();
        if res <= tol {
            return Ok((x, 0, res / b_norm));
        }

        for iter in 1..=self.max_iters {
            let ap = op.matvec(ctx, &p)?;
            let denom = gpu_dot_f32(ctx, &p, &ap, &scratch)?;
            if denom.abs() < 1e-30 {
                break;
            }
            let alpha = rs_old / denom;
            gpu_axpy_f32(ctx, &x, &p, alpha)?;
            gpu_axpy_f32(ctx, &r, &ap, -alpha)?;
            let rs_new = gpu_dot_f32(ctx, &r, &r, &scratch)?;
            res = rs_new.max(0.0).sqrt();
            if res <= tol {
                ctx.synchronize()?;
                return Ok((x, iter, res / b_norm));
            }
            let beta = rs_new / rs_old;
            gpu_axpby_f32(ctx, &p, &r, 1.0, beta)?;
            rs_old = rs_new;
        }
        Err(TensorError::ConvergenceFailed {
            iters: self.max_iters,
            residual: res / b_norm,
        })
    }

    pub(crate) fn solve_pcg_gpu(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
        m_inv: &dyn LinearOperator,
    ) -> TensorResult<(Tensor, u32, f64)> {
        let (n, _) = op.shape();
        let scratch = alloc_dot_scratch(ctx)?;
        let b_norm = gpu_norm_f32(ctx, rhs, &scratch)?.max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);

        let x = match x0 {
            Some(t) => clone_gpu_vec(ctx, t)?,
            None => Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?,
        };
        let ax = op.matvec(ctx, &x)?;
        let r = gpu_sub_f32(ctx, rhs, &ax)?;
        let mut res = gpu_norm_f32(ctx, &r, &scratch)?;
        if res <= tol {
            return Ok((x, 0, res / b_norm));
        }
        let mut z = m_inv.matvec(ctx, &r)?;
        let p = clone_gpu_vec(ctx, &z)?;
        let mut rz_old = gpu_dot_f32(ctx, &r, &z, &scratch)?;

        for iter in 1..=self.max_iters {
            let ap = op.matvec(ctx, &p)?;
            let denom = gpu_dot_f32(ctx, &p, &ap, &scratch)?;
            if denom.abs() < 1e-30 {
                break;
            }
            let alpha = rz_old / denom;
            gpu_axpy_f32(ctx, &x, &p, alpha)?;
            gpu_axpy_f32(ctx, &r, &ap, -alpha)?;
            res = gpu_norm_f32(ctx, &r, &scratch)?;
            if res <= tol {
                ctx.synchronize()?;
                return Ok((x, iter, res / b_norm));
            }
            z = m_inv.matvec(ctx, &r)?;
            let rz_new = gpu_dot_f32(ctx, &r, &z, &scratch)?;
            let beta = rz_new / rz_old.max(1e-30);
            gpu_axpby_f32(ctx, &p, &z, 1.0, beta)?;
            rz_old = rz_new;
        }
        Err(TensorError::ConvergenceFailed {
            iters: self.max_iters,
            residual: res / b_norm,
        })
    }

    pub(crate) fn solve_gmres_gpu(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
    ) -> TensorResult<(Tensor, u32, f64)> {
        let (n, _) = op.shape();
        let scratch = alloc_dot_scratch(ctx)?;
        let b_norm = gpu_norm_f32(ctx, rhs, &scratch)?.max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);
        let x = match x0 {
            Some(t) => clone_gpu_vec(ctx, t)?,
            None => Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?,
        };
        let m = (self.restart_m as usize).clamp(1, n);
        let mut total_iters = 0u32;
        let mut rel_res = 1.0f64;

        while total_iters < self.max_iters {
            let ax = op.matvec(ctx, &x)?;
            let r0 = gpu_sub_f32(ctx, rhs, &ax)?;
            let beta = gpu_norm_f32(ctx, &r0, &scratch)?;
            rel_res = beta / b_norm;
            if beta <= tol {
                ctx.synchronize()?;
                return Ok((x, total_iters, rel_res));
            }

            let mut v_basis: Vec<Tensor> = Vec::with_capacity(m + 1);
            v_basis.push(gpu_scale_copy_f32(ctx, &r0, 1.0 / beta)?);
            let mut h = vec![vec![0.0f64; m]; m + 1];
            let mut cs = vec![0.0f64; m];
            let mut sn = vec![0.0f64; m];
            let mut g = vec![0.0f64; m + 1];
            g[0] = beta;

            let mut k_done = 0usize;
            for j in 0..m {
                if total_iters >= self.max_iters {
                    break;
                }
                total_iters += 1;
                let w = op.matvec(ctx, &v_basis[j])?;

                // GPU-resident double Modified Gram-Schmidt reorthogonalization
                for _reorth in 0..2 {
                    for i in 0..=j {
                        let hij = gpu_dot_f32(ctx, &w, &v_basis[i], &scratch)?;
                        h[i][j] += hij;
                        gpu_axpy_f32(ctx, &w, &v_basis[i], -hij)?;
                    }
                }
                let h_next = gpu_norm_f32(ctx, &w, &scratch)?;
                h[j + 1][j] = h_next;
                if h_next > 1e-14 {
                    v_basis.push(gpu_scale_copy_f32(ctx, &w, 1.0 / h_next)?);
                } else {
                    v_basis.push(Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?);
                }

                // Small scalar Givens rotations on Host in FP64
                for i in 0..j {
                    let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                    h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                    h[i][j] = tmp;
                }
                let denom = (h[j][j] * h[j][j] + h[j + 1][j] * h[j + 1][j]).sqrt();
                if denom > 1e-30 {
                    cs[j] = h[j][j] / denom;
                    sn[j] = h[j + 1][j] / denom;
                } else {
                    cs[j] = 1.0;
                    sn[j] = 0.0;
                }
                h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j];
                h[j + 1][j] = 0.0;
                let g_next = -sn[j] * g[j];
                g[j] = cs[j] * g[j];
                g[j + 1] = g_next;
                k_done = j + 1;

                rel_res = g[j + 1].abs() / b_norm;
                if g[j + 1].abs() <= tol || h_next <= 1e-14 {
                    break;
                }
            }

            let mut y = vec![0.0f64; k_done];
            for i in (0..k_done).rev() {
                let mut sum = g[i];
                for j in (i + 1)..k_done {
                    sum -= h[i][j] * y[j];
                }
                y[i] = if h[i][i].abs() > 1e-30 {
                    sum / h[i][i]
                } else {
                    0.0
                };
            }
            for j in 0..k_done {
                gpu_axpy_f32(ctx, &x, &v_basis[j], y[j])?;
            }
            if rel_res * b_norm <= tol {
                ctx.synchronize()?;
                return Ok((x, total_iters, rel_res));
            }
        }
        Err(TensorError::ConvergenceFailed {
            iters: total_iters,
            residual: rel_res,
        })
    }

    pub(crate) fn solve_bicgstab_gpu(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
    ) -> TensorResult<(Tensor, u32, f64)> {
        let (n, _) = op.shape();
        let scratch = alloc_dot_scratch(ctx)?;
        let b_norm = gpu_norm_f32(ctx, rhs, &scratch)?.max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);

        let x = match x0 {
            Some(t) => clone_gpu_vec(ctx, t)?,
            None => Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?,
        };
        let ax = op.matvec(ctx, &x)?;
        let r = gpu_sub_f32(ctx, rhs, &ax)?;
        let r_hat = clone_gpu_vec(ctx, &r)?;
        let mut v = Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?;
        let p = Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?;
        let s = Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?;
        let mut rho_old = 1.0f64;
        let mut alpha = 1.0f64;
        let mut omega = 1.0f64;
        let mut res = gpu_norm_f32(ctx, &r, &scratch)?;
        if res <= tol {
            return Ok((x, 0, res / b_norm));
        }

        for iter in 1..=self.max_iters {
            let rho = gpu_dot_f32(ctx, &r_hat, &r, &scratch)?;
            if rho.abs() < 1e-30 {
                break;
            }
            let beta = (rho / rho_old) * (alpha / omega);
            // Fused 1-pass: p = 1.0 * r + beta * p + (-beta * omega) * v
            gpu_lincomb3_f32(ctx, &p, &r, 1.0, &p, beta, &v, -beta * omega)?;
            v = op.matvec(ctx, &p)?;
            let denom = gpu_dot_f32(ctx, &r_hat, &v, &scratch)?;
            if denom.abs() < 1e-30 {
                break;
            }
            alpha = rho / denom;
            // s = r - alpha * v
            gpu_lincomb3_f32(ctx, &s, &r, 1.0, &v, -alpha, &p, 0.0)?;
            let s_norm = gpu_norm_f32(ctx, &s, &scratch)?;
            if s_norm <= tol {
                gpu_axpy_f32(ctx, &x, &p, alpha)?;
                ctx.synchronize()?;
                return Ok((x, iter, s_norm / b_norm));
            }
            let t = op.matvec(ctx, &s)?;
            let tt = gpu_dot_f32(ctx, &t, &t, &scratch)?;
            omega = if tt > 1e-30 {
                gpu_dot_f32(ctx, &t, &s, &scratch)? / tt
            } else {
                0.0
            };
            // Fused x += alpha * p + omega * s
            gpu_lincomb3_f32(ctx, &x, &x, 1.0, &p, alpha, &s, omega)?;
            // r = s - omega * t
            gpu_lincomb3_f32(ctx, &r, &s, 1.0, &t, -omega, &p, 0.0)?;
            res = gpu_norm_f32(ctx, &r, &scratch)?;
            if res <= tol {
                ctx.synchronize()?;
                return Ok((x, iter, res / b_norm));
            }
            rho_old = rho;
            if omega.abs() < 1e-30 {
                break;
            }
        }
        Err(TensorError::ConvergenceFailed {
            iters: self.max_iters,
            residual: res / b_norm,
        })
    }

    pub(crate) fn solve_minres_gpu(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
    ) -> TensorResult<(Tensor, u32, f64)> {
        let (n, _) = op.shape();
        let scratch = alloc_dot_scratch(ctx)?;
        let b_norm = gpu_norm_f32(ctx, rhs, &scratch)?.max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);

        let x = match x0 {
            Some(t) => clone_gpu_vec(ctx, t)?,
            None => Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?,
        };
        let ax = op.matvec(ctx, &x)?;
        let r0 = gpu_sub_f32(ctx, rhs, &ax)?;
        let beta1 = gpu_norm_f32(ctx, &r0, &scratch)?;
        if beta1 <= tol {
            return Ok((x, 0, beta1 / b_norm));
        }

        let mut v_prev = Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?;
        let mut v_curr = gpu_scale_copy_f32(ctx, &r0, 1.0 / beta1)?;
        let mut w_prev2 = Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?;
        let mut w_prev1 = Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?;
        let v_next = Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?;
        let mut beta_prev = 0.0f64;
        let mut c_prev = 1.0f64;
        let mut s_prev = 0.0f64;
        let mut c_prev2 = 1.0f64;
        let mut s_prev2 = 0.0f64;
        let mut phi_bar = beta1;

        for iter in 1..=self.max_iters {
            let av = op.matvec(ctx, &v_curr)?;
            let alpha = gpu_dot_f32(ctx, &v_curr, &av, &scratch)?;
            // Fused Lanczos 3-term recurrence: v_next = av - alpha * v_curr - beta_prev * v_prev
            gpu_lincomb3_f32(ctx, &v_next, &av, 1.0, &v_curr, -alpha, &v_prev, -beta_prev)?;
            let beta_next = gpu_norm_f32(ctx, &v_next, &scratch)?;

            let delta1 = s_prev2 * beta_prev;
            let eps_l = c_prev2 * beta_prev;
            let delta2 = c_prev * eps_l + s_prev * alpha;
            let gamma_bar = -s_prev * eps_l + c_prev * alpha;

            let gamma = (gamma_bar * gamma_bar + beta_next * beta_next).sqrt();
            let (c_curr, s_curr) = if gamma > 1e-30 {
                (gamma_bar / gamma, beta_next / gamma)
            } else {
                (1.0, 0.0)
            };

            let phi = c_curr * phi_bar;
            phi_bar = -s_curr * phi_bar;

            let inv_g = if gamma > 1e-30 { 1.0 / gamma } else { 0.0 };
            let w_curr = Tensor::zeros(ctx, &[n as i64], ScalarDType::F32)?;
            // Fused w_curr = inv_g * v_curr - (delta2 * inv_g) * w_prev1 - (delta1 * inv_g) * w_prev2
            gpu_lincomb3_f32(
                ctx,
                &w_curr,
                &v_curr,
                inv_g,
                &w_prev1,
                -delta2 * inv_g,
                &w_prev2,
                -delta1 * inv_g,
            )?;
            gpu_axpy_f32(ctx, &x, &w_curr, phi)?;

            let res = phi_bar.abs();
            if res <= tol || beta_next <= 1e-14 {
                ctx.synchronize()?;
                return Ok((x, iter, res / b_norm));
            }

            v_prev = v_curr;
            v_curr = gpu_scale_copy_f32(ctx, &v_next, 1.0 / beta_next)?;
            beta_prev = beta_next;
            w_prev2 = w_prev1;
            w_prev1 = w_curr;
            c_prev2 = c_prev;
            s_prev2 = s_prev;
            c_prev = c_curr;
            s_prev = s_curr;
        }
        Err(TensorError::ConvergenceFailed {
            iters: self.max_iters,
            residual: phi_bar.abs() / b_norm,
        })
    }
}
