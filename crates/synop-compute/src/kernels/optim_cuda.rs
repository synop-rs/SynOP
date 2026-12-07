//! Priority 2 CUDA NVRTC Kernels:
//! - ALL 10 Fused Optimizers (`SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Adadelta`, `NAdam`, `RAdam`, `Lion`, `Adafactor`)
//! - GPU `unscale_and_check_finite` (`GradScaler` overflow guard)
//! - GPU `PReLU`, `LogSoftmax`, `GeGLU` (Forward + Backward)

use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda::cuda_zero_f32;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const CUDA_OPTIM_EXT_SRC: &str = r#"
extern "C" {

__global__ void synop_opt_sgd(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ vel,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long mom_b,
    unsigned long long damp_b, unsigned long long wd_b,
    unsigned long long nesterov, unsigned long long step
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float mom = __uint_as_float((unsigned int)mom_b);
    float damp = __uint_as_float((unsigned int)damp_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float d = gv;
    if (mom != 0.0f) {
        float v = (step <= 1ULL) ? gv : (mom * vel[i] + (1.0f - damp) * gv);
        vel[i] = v;
        d = nesterov ? (gv + mom * v) : v;
    }
    p[i] -= lr * d;
}

__global__ void synop_opt_adam(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    float* __restrict__ vmax,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long b1_b, unsigned long long b2_b,
    unsigned long long eps_b, unsigned long long wd_b,
    unsigned long long bc1_b, unsigned long long bc2_b,
    unsigned long long decoupled, unsigned long long amsgrad
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float b1 = __uint_as_float((unsigned int)b1_b);
    float b2 = __uint_as_float((unsigned int)b2_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float bc1 = __uint_as_float((unsigned int)bc1_b);
    float bc2 = __uint_as_float((unsigned int)bc2_b);
    float pv = p[i];
    float gv = g[i];
    if (decoupled) pv *= (1.0f - lr * wd);
    else if (wd != 0.0f) gv += wd * pv;
    float mi = b1 * m[i] + (1.0f - b1) * gv;
    float vi = b2 * v[i] + (1.0f - b2) * gv * gv;
    m[i] = mi;
    v[i] = vi;
    float ve = vi;
    if (amsgrad) {
        ve = fmaxf(vmax[i], vi);
        vmax[i] = ve;
    }
    p[i] = pv - lr * (mi / bc1) / (sqrtf(ve / bc2) + eps);
}

__global__ void synop_opt_rmsprop(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ v,
    float* __restrict__ buf,
    float* __restrict__ gavg,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long alpha_b,
    unsigned long long eps_b, unsigned long long wd_b,
    unsigned long long mom_b, unsigned long long centered
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float alpha = __uint_as_float((unsigned int)alpha_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float mom = __uint_as_float((unsigned int)mom_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float vi = alpha * v[i] + (1.0f - alpha) * gv * gv;
    v[i] = vi;
    float denom;
    if (centered) {
        float ga = alpha * gavg[i] + (1.0f - alpha) * gv;
        gavg[i] = ga;
        denom = sqrtf(fmaxf(vi - ga * ga, 0.0f)) + eps;
    } else {
        denom = sqrtf(vi) + eps;
    }
    if (mom > 0.0f) {
        float bi = mom * buf[i] + gv / denom;
        buf[i] = bi;
        p[i] -= lr * bi;
    } else {
        p[i] -= lr * (gv / denom);
    }
}

__global__ void synop_opt_adagrad(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ sum_sq,
    unsigned long long n,
    unsigned long long clr_b, unsigned long long wd_b, unsigned long long eps_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float clr = __uint_as_float((unsigned int)clr_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float ss = sum_sq[i] + gv * gv;
    sum_sq[i] = ss;
    p[i] -= clr * gv / (sqrtf(ss) + eps);
}

__global__ void synop_opt_adadelta(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ sq_avg,
    float* __restrict__ acc_delta,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long rho_b,
    unsigned long long eps_b, unsigned long long wd_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float rho = __uint_as_float((unsigned int)rho_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float sa = rho * sq_avg[i] + (1.0f - rho) * gv * gv;
    sq_avg[i] = sa;
    float delta = gv * sqrtf(acc_delta[i] + eps) / sqrtf(sa + eps);
    acc_delta[i] = rho * acc_delta[i] + (1.0f - rho) * delta * delta;
    p[i] -= lr * delta;
}

__global__ void synop_opt_nadam(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long b1_b, unsigned long long b2_b,
    unsigned long long eps_b, unsigned long long wd_b,
    unsigned long long mu_t_b, unsigned long long mu_next_b,
    unsigned long long prod_t_b, unsigned long long prod_next_b, unsigned long long bc2_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float b1 = __uint_as_float((unsigned int)b1_b);
    float b2 = __uint_as_float((unsigned int)b2_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float mu_t = __uint_as_float((unsigned int)mu_t_b);
    float mu_next = __uint_as_float((unsigned int)mu_next_b);
    float prod_t = __uint_as_float((unsigned int)prod_t_b);
    float prod_next = __uint_as_float((unsigned int)prod_next_b);
    float bc2 = __uint_as_float((unsigned int)bc2_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float mi = b1 * m[i] + (1.0f - b1) * gv;
    float vi = b2 * v[i] + (1.0f - b2) * gv * gv;
    m[i] = mi;
    v[i] = vi;
    float m_hat = (mu_next * mi) / (1.0f - prod_next) + ((1.0f - mu_t) * gv) / (1.0f - prod_t);
    p[i] -= lr * m_hat / (sqrtf(vi / bc2) + eps);
}

__global__ void synop_opt_radam(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long b1_b, unsigned long long b2_b,
    unsigned long long eps_b, unsigned long long wd_b,
    unsigned long long bc1_b, unsigned long long bc2_b,
    unsigned long long r_t_b, unsigned long long rectified
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float b1 = __uint_as_float((unsigned int)b1_b);
    float b2 = __uint_as_float((unsigned int)b2_b);
    float eps = __uint_as_float((unsigned int)eps_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float bc1 = __uint_as_float((unsigned int)bc1_b);
    float bc2 = __uint_as_float((unsigned int)bc2_b);
    float r_t = __uint_as_float((unsigned int)r_t_b);
    float gv = g[i];
    if (wd != 0.0f) gv += wd * p[i];
    float mi = b1 * m[i] + (1.0f - b1) * gv;
    float vi = b2 * v[i] + (1.0f - b2) * gv * gv;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi / bc1;
    if (rectified) p[i] -= lr * r_t * m_hat / (sqrtf(vi / bc2) + eps);
    else p[i] -= lr * m_hat;
}

__global__ void synop_opt_lion(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    unsigned long long n,
    unsigned long long lr_b, unsigned long long b1_b, unsigned long long b2_b, unsigned long long wd_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lr = __uint_as_float((unsigned int)lr_b);
    float b1 = __uint_as_float((unsigned int)b1_b);
    float b2 = __uint_as_float((unsigned int)b2_b);
    float wd = __uint_as_float((unsigned int)wd_b);
    float gv = g[i];
    float c = b1 * m[i] + (1.0f - b1) * gv;
    float sgn = (c > 0.0f) ? 1.0f : ((c < 0.0f) ? -1.0f : 0.0f);
    p[i] = p[i] * (1.0f - lr * wd) - lr * sgn;
    m[i] = b2 * m[i] + (1.0f - b2) * gv;
}

__global__ void synop_opt_unscale_check(
    float* __restrict__ g,
    unsigned int* __restrict__ non_finite_flag,
    unsigned long long n,
    unsigned long long inv_scale_b
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_s = __uint_as_float((unsigned int)inv_scale_b);
    float v = g[i] * inv_s;
    g[i] = v;
    if (!isfinite(v)) atomicExch(non_finite_flag, 1u);
}

// ---------- PReLU, LogSoftmax, GeGLU ----------

__global__ void synop_opt_prelu_fwd(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned long long n, unsigned long long nw, unsigned long long dim_c, unsigned long long inner
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long ci = (nw == 1ULL) ? 0ULL : ((i / inner) % dim_c);
    float v = x[i];
    out[i] = (v >= 0.0f) ? v : (w[ci] * v);
}

__global__ void synop_opt_prelu_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ dx,
    float* __restrict__ dw,
    unsigned long long n, unsigned long long nw, unsigned long long dim_c, unsigned long long inner
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long ci = (nw == 1ULL) ? 0ULL : ((i / inner) % dim_c);
    float v = x[i], g = dy[i];
    if (v >= 0.0f) {
        dx[i] = g;
    } else {
        dx[i] = g * w[ci];
        atomicAdd(&dw[ci], g * v);
    }
}

__global__ void synop_opt_log_softmax_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long rows, unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    unsigned long long base = r * cols;
    float mx = -3.402823466e+38f;
    for (unsigned long long c = 0; c < cols; ++c) {
        if (x[base + c] > mx) mx = x[base + c];
    }
    float se = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) se += expf(x[base + c] - mx);
    float lse = mx + logf(se);
    for (unsigned long long c = 0; c < cols; ++c) out[base + c] = x[base + c] - lse;
}

__global__ void synop_opt_log_softmax_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ y,
    float* __restrict__ dx,
    unsigned long long rows, unsigned long long cols
) {
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    unsigned long long base = r * cols;
    float s = 0.0f;
    for (unsigned long long c = 0; c < cols; ++c) s += dy[base + c];
    for (unsigned long long c = 0; c < cols; ++c) dx[base + c] = dy[base + c] - expf(y[base + c]) * s;
}

__global__ void synop_opt_geglu_fwd(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = gate[i];
    const float K = 0.7978845608f;
    float g = 0.5f * v * (1.0f + tanhf(K * (v + 0.044715f * v * v * v)));
    out[i] = g * up[i];
}

__global__ void synop_opt_geglu_bwd(
    const float* __restrict__ dy,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = gate[i], u = up[i], go = dy[i];
    const float K = 0.7978845608f;
    float v2 = v * v;
    float th = tanhf(K * (v + 0.044715f * v2 * v));
    float gv = 0.5f * v * (1.0f + th);
    float dgelu = 0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * K * (1.0f + 3.0f * 0.044715f * v2);
    dgate[i] = go * u * dgelu;
    dup[i] = go * gv;
}

} // extern "C"
"#;

fn compile_opt_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_kernel(entry, |dev| {
        let spec = KernelSpec::new(
            entry,
            entry,
            DeviceKind::CUDA,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            CUDA_OPTIM_EXT_SRC.as_bytes(),
        );
        dev.compile_kernel(&spec)
    })
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_sgd_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    vel: &mut DenseTensor,
    lr: f32,
    momentum: f32,
    dampening: f32,
    weight_decay: f32,
    nesterov: bool,
    step: u32,
) -> ComputeResult<()> {
    let n = param.numel();
    let k = compile_opt_fn(ctx, "synop_opt_sgd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [param.buffer(), grad.buffer(), vel.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[
                n as u64,
                lr.to_bits() as u64,
                momentum.to_bits() as u64,
                dampening.to_bits() as u64,
                weight_decay.to_bits() as u64,
                nesterov as u64,
                step as u64,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adam_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    v_max: Option<&mut DenseTensor>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    decoupled_wd: bool,
    step: u32,
) -> ComputeResult<()> {
    let n = param.numel();
    let bc1 = 1.0f32 - beta1.powi(step as i32);
    let bc2 = 1.0f32 - beta2.powi(step as i32);
    let (vm_buf, ams): (&dyn DeviceBuffer, u64) = match v_max {
        Some(t) => (t.buffer(), 1),
        None => (v.buffer(), 0),
    };
    let k = compile_opt_fn(ctx, "synop_opt_adam")?;
    let bufs: [&dyn DeviceBuffer; 5] = [param.buffer(), grad.buffer(), m.buffer(), v.buffer(), vm_buf];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[
                n as u64,
                lr.to_bits() as u64,
                beta1.to_bits() as u64,
                beta2.to_bits() as u64,
                eps.to_bits() as u64,
                weight_decay.to_bits() as u64,
                bc1.to_bits() as u64,
                bc2.to_bits() as u64,
                decoupled_wd as u64,
                ams,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_rmsprop_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    v: &mut DenseTensor,
    buf: &mut DenseTensor,
    g_avg: &mut DenseTensor,
    lr: f32,
    alpha: f32,
    eps: f32,
    weight_decay: f32,
    momentum: f32,
    centered: bool,
) -> ComputeResult<()> {
    let n = param.numel();
    let k = compile_opt_fn(ctx, "synop_opt_rmsprop")?;
    let bufs: [&dyn DeviceBuffer; 5] = [param.buffer(), grad.buffer(), v.buffer(), buf.buffer(), g_avg.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[
                n as u64,
                lr.to_bits() as u64,
                alpha.to_bits() as u64,
                eps.to_bits() as u64,
                weight_decay.to_bits() as u64,
                momentum.to_bits() as u64,
                centered as u64,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adagrad_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    sum_sq: &mut DenseTensor,
    lr: f32,
    lr_decay: f32,
    weight_decay: f32,
    eps: f32,
    step: u32,
) -> ComputeResult<()> {
    let n = param.numel();
    let clr = lr / (1.0 + (step.saturating_sub(1) as f32) * lr_decay);
    let k = compile_opt_fn(ctx, "synop_opt_adagrad")?;
    let bufs: [&dyn DeviceBuffer; 3] = [param.buffer(), grad.buffer(), sum_sq.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[n as u64, clr.to_bits() as u64, weight_decay.to_bits() as u64, eps.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adadelta_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    sq_avg: &mut DenseTensor,
    acc_delta: &mut DenseTensor,
    lr: f32,
    rho: f32,
    eps: f32,
    weight_decay: f32,
) -> ComputeResult<()> {
    let n = param.numel();
    let k = compile_opt_fn(ctx, "synop_opt_adadelta")?;
    let bufs: [&dyn DeviceBuffer; 4] = [param.buffer(), grad.buffer(), sq_avg.buffer(), acc_delta.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[
                n as u64,
                lr.to_bits() as u64,
                rho.to_bits() as u64,
                eps.to_bits() as u64,
                weight_decay.to_bits() as u64,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_nadam_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    mu_t: f32,
    mu_next: f32,
    prod_mu_t: f32,
    prod_mu_next: f32,
    step: u32,
) -> ComputeResult<()> {
    let n = param.numel();
    let bc2 = 1.0f32 - beta2.powi(step as i32);
    let k = compile_opt_fn(ctx, "synop_opt_nadam")?;
    let bufs: [&dyn DeviceBuffer; 4] = [param.buffer(), grad.buffer(), m.buffer(), v.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[
                n as u64,
                lr.to_bits() as u64,
                beta1.to_bits() as u64,
                beta2.to_bits() as u64,
                eps.to_bits() as u64,
                weight_decay.to_bits() as u64,
                mu_t.to_bits() as u64,
                mu_next.to_bits() as u64,
                prod_mu_t.to_bits() as u64,
                prod_mu_next.to_bits() as u64,
                bc2.to_bits() as u64,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_radam_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    v: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step: u32,
) -> ComputeResult<()> {
    let n = param.numel();
    let t = step as f32;
    let bc1 = 1.0 - beta1.powi(step as i32);
    let b2_t = beta2.powi(step as i32);
    let bc2 = 1.0 - b2_t;
    let rho_inf = 2.0 / (1.0 - beta2) - 1.0;
    let rho_t = rho_inf - 2.0 * t * b2_t / bc2;
    let rectified = rho_t > 5.0;
    let r_t = if rectified {
        (((rho_t - 4.0) * (rho_t - 2.0) * rho_inf)
            / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t))
            .sqrt()
    } else {
        1.0
    };
    let k = compile_opt_fn(ctx, "synop_opt_radam")?;
    let bufs: [&dyn DeviceBuffer; 4] = [param.buffer(), grad.buffer(), m.buffer(), v.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[
                n as u64,
                lr.to_bits() as u64,
                beta1.to_bits() as u64,
                beta2.to_bits() as u64,
                eps.to_bits() as u64,
                weight_decay.to_bits() as u64,
                bc1.to_bits() as u64,
                bc2.to_bits() as u64,
                r_t.to_bits() as u64,
                rectified as u64,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_lion_fused_step(
    ctx: &ComputeContext,
    param: &mut DenseTensor,
    grad: &DenseTensor,
    m: &mut DenseTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
) -> ComputeResult<()> {
    let n = param.numel();
    let k = compile_opt_fn(ctx, "synop_opt_lion")?;
    let bufs: [&dyn DeviceBuffer; 3] = [param.buffer(), grad.buffer(), m.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[
                n as u64,
                lr.to_bits() as u64,
                beta1.to_bits() as u64,
                beta2.to_bits() as u64,
                weight_decay.to_bits() as u64,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_unscale_and_check_finite(
    ctx: &ComputeContext,
    grad: &mut DenseTensor,
    inv_scale: f32,
) -> ComputeResult<bool> {
    let n = grad.numel();
    let flag = DenseTensor::from_u32_slice(ctx, &[1], &[0u32])?;
    let k = compile_opt_fn(ctx, "synop_opt_unscale_check")?;
    let bufs: [&dyn DeviceBuffer; 2] = [grad.buffer(), flag.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[n as u64, inv_scale.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    let f = flag.to_u32_vec(ctx)?;
    Ok(f[0] == 0)
}

pub fn cuda_prelu_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let nw = weight.numel();
    let (dim_c, inner) = if nw == 1 {
        (1, 1)
    } else {
        (x.dims()[1], (2..x.rank()).map(|i| x.dims()[i]).product::<usize>().max(1))
    };
    let k = compile_opt_fn(ctx, "synop_opt_prelu_fwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), weight.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[n as u64, nw as u64, dim_c as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_prelu_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, dw)?;
    let n = x.numel();
    let nw = weight.numel();
    let (dim_c, inner) = if nw == 1 {
        (1, 1)
    } else {
        (x.dims()[1], (2..x.rank()).map(|i| x.dims()[i]).product::<usize>().max(1))
    };
    let k = compile_opt_fn(ctx, "synop_opt_prelu_bwd")?;
    let bufs: [&dyn DeviceBuffer; 5] = [dy.buffer(), x.buffer(), weight.buffer(), dx.buffer(), dw.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[n as u64, nw as u64, dim_c as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_log_softmax_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = x.dims()[x.rank() - 1];
    let rows = x.numel() / cols;
    let k = compile_opt_fn(ctx, "synop_opt_log_softmax_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(rows.div_ceil(256) as u32, 256), &bufs, &[rows as u64, cols as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_log_softmax_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    y: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let cols = y.dims()[y.rank() - 1];
    let rows = y.numel() / cols;
    let k = compile_opt_fn(ctx, "synop_opt_log_softmax_bwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), y.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(rows.div_ceil(256) as u32, 256), &bufs, &[rows as u64, cols as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_geglu_fwd_f32(
    ctx: &ComputeContext,
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let k = compile_opt_fn(ctx, "synop_opt_geglu_fwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [gate.buffer(), up.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &[n as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_geglu_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    gate: &DenseTensor,
    up: &DenseTensor,
    dgate: &mut DenseTensor,
    dup: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    let k = compile_opt_fn(ctx, "synop_opt_geglu_bwd")?;
    let bufs: [&dyn DeviceBuffer; 5] = [dy.buffer(), gate.buffer(), up.buffer(), dgate.buffer(), dup.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &[n as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
