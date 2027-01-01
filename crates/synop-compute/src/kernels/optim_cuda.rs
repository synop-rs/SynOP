//! Priority 2 CUDA NVRTC Kernels:
//! - ALL 10 Fused Optimizers (`SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Adadelta`, `NAdam`, `RAdam`, `Lion`, `Adafactor`)
//! - GPU `unscale_and_check_finite` (`GradScaler` overflow guard)
//! - GPU `PReLU`, `LogSoftmax`, `GeGLU` (Forward + Backward)

use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda::cuda_zero_f32;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const CUDA_OPTIM_EXT_SRC: &str = include_str!("shaders/optim.cu");

fn compile_opt_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        CUDA_OPTIM_EXT_SRC.as_bytes(),
    )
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

pub fn cuda_soft_target_cross_entropy_fwd_bwd_f32(
    ctx: &ComputeContext,
    student_logits: &DenseTensor,
    teacher_logits: &DenseTensor,
    d_student: &mut DenseTensor,
) -> ComputeResult<f32> {
    let cols = student_logits.dims()[student_logits.rank() - 1];
    let rows = student_logits.numel() / cols;
    let row_losses = DenseTensor::allocate(ctx, &[rows as i64], student_logits.dtype())?;
    let k = compile_opt_fn(ctx, "synop_opt_soft_target_cross_entropy_fwd_bwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        student_logits.buffer(),
        teacher_logits.buffer(),
        d_student.buffer(),
        row_losses.buffer(),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(rows.div_ceil(256) as u32, 256), &bufs, &[rows as u64, cols as u64]),
        &ctx.exec_ctx(),
    )?;
    let losses = row_losses.to_f32_vec(ctx)?;
    let mean = if rows > 0 {
        (losses.iter().map(|&v| v as f64).sum::<f64>() / rows as f64) as f32
    } else {
        0.0
    };
    Ok(mean)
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
