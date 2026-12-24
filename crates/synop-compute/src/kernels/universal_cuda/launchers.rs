//! Host launchers for universal CUDA NVRTC kernels.

use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::universal_cpu::ActivationOp;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

use super::cuda_src::CUDA_UNIVERSAL_KERNELS_SRC;

fn compile_u_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        CUDA_UNIVERSAL_KERNELS_SRC.as_bytes(),
    )
}

pub fn cuda_activation_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    op: ActivationOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let (tag, p1, p2) = op.tag_and_params();
    let kern = compile_u_fn(ctx, "synop_u_act_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [n as u64, tag as u64, p1.to_bits() as u64, p2.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_activation_fwd_bf16_vec8(
    ctx: &ComputeContext,
    x: &DenseTensor,
    op: ActivationOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n8 = x.numel() / 8;
    if n8 == 0 {
        return Ok(());
    }
    let (tag, p1, p2) = op.tag_and_params();
    let kern = compile_u_fn(ctx, "synop_u_act_fwd_bf16_vec8")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [n8 as u64, tag as u64, p1.to_bits() as u64, p2.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n8.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_activation_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: ActivationOp,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let (tag, p1, p2) = op.tag_and_params();
    let kern = compile_u_fn(ctx, "synop_u_act_bwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dx.buffer()];
    let scalars = [n as u64, tag as u64, p1.to_bits() as u64, p2.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_sub_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let kern = compile_u_fn(ctx, "synop_u_sub")?;
    let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
    let scalars = [n as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_mul_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = a.numel();
    let kern = compile_u_fn(ctx, "synop_u_mul")?;
    let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
    let scalars = [n as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_add_bias_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    bias: &DenseTensor,
    channel_dim: usize,
    spatial_stride: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let kern = compile_u_fn(ctx, "synop_u_add_bias")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), bias.buffer(), out.buffer()];
    let scalars = [n as u64, channel_dim as u64, spatial_stride as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_bias_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    channel_dim: usize,
    spatial_stride: usize,
    dbias: &mut DenseTensor,
) -> ComputeResult<()> {
    let outer = dy.numel() / (channel_dim * spatial_stride);
    let kern = compile_u_fn(ctx, "synop_u_bias_bwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dbias.buffer()];
    let scalars = [outer as u64, channel_dim as u64, spatial_stride as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(channel_dim as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_dropout_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    p: f32,
    seed: u64,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let kern = compile_u_fn(ctx, "synop_u_dropout")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [n as u64, p.to_bits() as u64, seed];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_layernorm_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    eps: f32,
    y: &mut DenseTensor,
    mean_out: &mut DenseTensor,
    rstd_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims()[x.rank() - 1];
    let rows = x.numel() / d;
    let kern = compile_u_fn(ctx, "synop_u_layernorm_fwd")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        x.buffer(),
        gamma.buffer(),
        beta.buffer(),
        y.buffer(),
        mean_out.buffer(),
        rstd_out.buffer(),
    ];
    let scalars = [rows as u64, d as u64, eps.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_layernorm_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    mean: &DenseTensor,
    rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dgamma: &mut DenseTensor,
    dbeta: &mut DenseTensor,
) -> ComputeResult<()> {
    let d = x.dims()[x.rank() - 1];
    let rows = x.numel() / d;
    let scalars = [rows as u64, d as u64];
    let k_dx = compile_u_fn(ctx, "synop_u_layernorm_bwd_dx")?;
    let bufs_dx: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        x.buffer(),
        gamma.buffer(),
        mean.buffer(),
        rstd.buffer(),
        dx.buffer(),
    ];
    let args_dx = KernelArgs::new(LaunchGrid::new_1d(rows as u32, 256), &bufs_dx, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dx.as_ref(), &args_dx, &ctx.exec_ctx())?;

    let k_dgb = compile_u_fn(ctx, "synop_u_layernorm_bwd_dgb")?;
    let bufs_dgb: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        x.buffer(),
        mean.buffer(),
        rstd.buffer(),
        dgamma.buffer(),
        dbeta.buffer(),
    ];
    let args_dgb = KernelArgs::new(LaunchGrid::new_1d(d as u32, 256), &bufs_dgb, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dgb.as_ref(), &args_dgb, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_groupnorm_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    num_groups: usize,
    eps: f32,
    y: &mut DenseTensor,
    mean_out: &mut DenseTensor,
    rstd_out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c) = (xd[0], xd[1]);
    let spatial = x.numel() / (n * c);
    let kern = compile_u_fn(ctx, "synop_u_groupnorm_fwd")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        x.buffer(),
        gamma.buffer(),
        beta.buffer(),
        y.buffer(),
        mean_out.buffer(),
        rstd_out.buffer(),
    ];
    let scalars = [
        n as u64,
        c as u64,
        spatial as u64,
        num_groups as u64,
        eps.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d((n * num_groups) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_groupnorm_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    mean: &DenseTensor,
    rstd: &DenseTensor,
    num_groups: usize,
    dx: &mut DenseTensor,
    dgamma: &mut DenseTensor,
    dbeta: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c) = (xd[0], xd[1]);
    let spatial = x.numel() / (n * c);
    let scalars = [n as u64, c as u64, spatial as u64, num_groups as u64];

    let k_dx = compile_u_fn(ctx, "synop_u_groupnorm_bwd_dx")?;
    let bufs_dx: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        x.buffer(),
        gamma.buffer(),
        mean.buffer(),
        rstd.buffer(),
        dx.buffer(),
    ];
    let args_dx = KernelArgs::new(
        LaunchGrid::new_1d((n * num_groups) as u32, 256),
        &bufs_dx,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dx.as_ref(), &args_dx, &ctx.exec_ctx())?;

    let k_dgb = compile_u_fn(ctx, "synop_u_groupnorm_bwd_dgb")?;
    let bufs_dgb: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        x.buffer(),
        mean.buffer(),
        rstd.buffer(),
        dgamma.buffer(),
        dbeta.buffer(),
    ];
    let args_dgb = KernelArgs::new(LaunchGrid::new_1d(c as u32, 256), &bufs_dgb, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dgb.as_ref(), &args_dgb, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_batchnorm2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    gamma: &DenseTensor,
    beta: &DenseTensor,
    running_mean: &DenseTensor,
    running_var: &DenseTensor,
    is_train: bool,
    momentum: f32,
    eps: f32,
    y: &mut DenseTensor,
    save_mean: &mut DenseTensor,
    save_rstd: &mut DenseTensor,
    new_rm: &mut DenseTensor,
    new_rv: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c, hw) = (xd[0], xd[1], xd[2] * xd[3]);
    let kern = compile_u_fn(ctx, "synop_u_batchnorm2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 10] = [
        x.buffer(),
        gamma.buffer(),
        beta.buffer(),
        running_mean.buffer(),
        running_var.buffer(),
        y.buffer(),
        save_mean.buffer(),
        save_rstd.buffer(),
        new_rm.buffer(),
        new_rv.buffer(),
    ];
    let scalars = [
        n as u64,
        c as u64,
        hw as u64,
        if is_train { 1 } else { 0 },
        momentum.to_bits() as u64,
        eps.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(c as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_batchnorm2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    gamma: &DenseTensor,
    save_mean: &DenseTensor,
    save_rstd: &DenseTensor,
    dx: &mut DenseTensor,
    dgamma: &mut DenseTensor,
    dbeta: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (n, c, hw) = (xd[0], xd[1], xd[2] * xd[3]);
    let kern = compile_u_fn(ctx, "synop_u_batchnorm2d_bwd")?;
    let bufs: [&dyn DeviceBuffer; 8] = [
        dy.buffer(),
        x.buffer(),
        gamma.buffer(),
        save_mean.buffer(),
        save_rstd.buffer(),
        dx.buffer(),
        dgamma.buffer(),
        dbeta.buffer(),
    ];
    let scalars = [n as u64, c as u64, hw as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(c as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

/// Declarative Conv2d algorithm selector (separates dispatch policy from kernel execution).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conv2dAlgorithm {
    /// Winograd F(2x2, 3x3) minimal-filtering transform + 16-batch hardware BLAS GEMM (2.25x fewer FLOPs, L2-resident).
    WinogradF2x3,
    /// L2-chunked batched `im2col` + direct-to-NCHW hardware BLAS GEMM.
    StreamingIm2colBlas,
    /// Direct spatial nested kernel (depthwise/grouped or small spatial outputs).
    Direct,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn select_conv2d_algorithm(
    ctx: &ComputeContext,
    groups: usize,
    kh: usize,
    kw: usize,
    stride: [usize; 2],
    dilation: [usize; 2],
    c_in: usize,
    c_out: usize,
    h_out: usize,
    w_out: usize,
) -> Conv2dAlgorithm {
    let hw_out = h_out * w_out;
    if groups == 1 && ctx.blas_epilogue_service().is_some() {
        if kh == 3
            && kw == 3
            && stride == [1, 1]
            && dilation == [1, 1]
            && h_out >= 4
            && w_out >= 4
            && c_in >= 16
            && c_out >= 16
        {
            Conv2dAlgorithm::WinogradF2x3
        } else if hw_out >= 16 {
            Conv2dAlgorithm::StreamingIm2colBlas
        } else {
            Conv2dAlgorithm::Direct
        }
    } else {
        Conv2dAlgorithm::Direct
    }
}

const WINOGRAD_L2_SCRATCH_BYTES: usize = 24 * 1024 * 1024;
const IM2COL_L2_SCRATCH_BYTES: usize = 16 * 1024 * 1024;

#[inline]
fn compute_l2_batch_chunk(per_img_bytes: usize, budget_bytes: usize, n_batch: usize) -> usize {
    (budget_bytes / per_img_bytes.max(1)).clamp(1, n_batch)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (n_batch, c_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, kh, kw) = (wd[0], wd[2], wd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let hw_out = h_out * w_out;
    if n_batch == 0 || c_out == 0 || hw_out == 0 {
        return Ok(());
    }

    let algo = select_conv2d_algorithm(
        ctx, groups, kh, kw, stride, dilation, c_in, c_out, h_out, w_out,
    );

    if algo == Conv2dAlgorithm::WinogradF2x3 {
        let blas = ctx
            .blas_epilogue_service()
            .expect("WinogradF2x3 requires BlasEpilogueService");
        let n_ty = h_out.div_ceil(2);
        let n_tx = w_out.div_ceil(2);
        let tiles_per_img = n_ty * n_tx;

        // 1. Transform 3x3 weights once: U[16, C_out, C_in]
        let u_buf = DenseTensor::allocate(
            ctx,
            &[16, c_out as i64, c_in as i64],
            synop_dtype::ScalarDType::F32,
        )?;
        let k_flt = compile_u_fn(ctx, "synop_u_winograd_filter_3x3_f32")?;
        let bufs_f: [&dyn DeviceBuffer; 2] = [w.buffer(), u_buf.buffer()];
        let sc_f = [c_out as u64, c_in as u64];
        let grid_f = (c_out * c_in).div_ceil(256) as u32;
        let args_f = KernelArgs::new(LaunchGrid::new_1d(grid_f, 256), &bufs_f, &sc_f);
        ctx.device().launch(ctx.stream().as_ref(), k_flt.as_ref(), &args_f, &ctx.exec_ctx())?;

        // 2. Cap V + M scratch to <= 24 MiB (keeps working set strictly inside 32 MiB L2 with room for U/X/Out)
        let per_img_vm_bytes = (16 * (c_in + c_out) * tiles_per_img * 4).max(1);
        let max_chunk = compute_l2_batch_chunk(per_img_vm_bytes, WINOGRAD_L2_SCRATCH_BYTES, n_batch);
        let max_p = max_chunk * tiles_per_img;
        let v_buf = DenseTensor::allocate(
            ctx,
            &[16, c_in as i64, max_p as i64],
            synop_dtype::ScalarDType::F32,
        )?;
        let m_buf = DenseTensor::allocate(
            ctx,
            &[16, c_out as i64, max_p as i64],
            synop_dtype::ScalarDType::F32,
        )?;

        let k_in = compile_u_fn(ctx, "synop_u_winograd_input_4x4_f32")?;
        let k_out = compile_u_fn(ctx, "synop_u_winograd_output_2x2_f32")?;
        let (bias_buf, has_bias): (&dyn DeviceBuffer, u64) = match bias {
            Some(b) => (b.buffer(), 1),
            None => (w.buffer(), 0),
        };
        let x_batch_bytes = c_in * h_in * w_in * 4;
        let out_batch_bytes = c_out * hw_out * 4;
        let u_stride = c_out * c_in;
        let allow_tf32 = ctx.exec_ctx().allow_tf32();

        let mut ni = 0usize;
        while ni < n_batch {
            let chunk = (n_batch - ni).min(max_chunk);
            let p_chunk = chunk * tiles_per_img;
            let x_view = synop_hal::SubBufferView::from_buffer(
                x.buffer(),
                ni * x_batch_bytes,
                chunk * x_batch_bytes,
            )?;
            let v_view = synop_hal::SubBufferView::from_buffer(
                v_buf.buffer(),
                0,
                16 * c_in * p_chunk * 4,
            )?;
            let m_view = synop_hal::SubBufferView::from_buffer(
                m_buf.buffer(),
                0,
                16 * c_out * p_chunk * 4,
            )?;
            let out_view = synop_hal::SubBufferView::from_buffer(
                out.buffer(),
                ni * out_batch_bytes,
                chunk * out_batch_bytes,
            )?;

            // 2a. Input tile transform: V[16, C_in, P_chunk]
            let bufs_in: [&dyn DeviceBuffer; 2] = [&x_view, &v_view];
            let sc_in = [
                chunk as u64,
                c_in as u64,
                h_in as u64,
                w_in as u64,
                padding[0] as u64,
                padding[1] as u64,
                n_ty as u64,
                n_tx as u64,
            ];
            let grid_in = (c_in * p_chunk).div_ceil(256) as u32;
            let args_in = KernelArgs::new(LaunchGrid::new_1d(grid_in, 256), &bufs_in, &sc_in);
            ctx.device().launch(ctx.stream().as_ref(), k_in.as_ref(), &args_in, &ctx.exec_ctx())?;

            // 2b. Single-launch 16-batch hardware BLAS GEMM: M[alpha] = U[alpha] @ V[alpha]
            blas.gemm_strided_batched(
                ctx.stream().as_ref(),
                16,
                c_out,
                p_chunk,
                c_in,
                synop_dtype::ScalarDType::F32,
                synop_dtype::ScalarDType::F32,
                synop_dtype::ScalarDType::F32,
                false,
                false,
                allow_tf32,
                1.0,
                u_buf.buffer(),
                u_stride,
                &v_view,
                c_in * p_chunk,
                0.0,
                &m_view,
                c_out * p_chunk,
            )?;

            // 2c. Output inverse transform (+ fused optional bias): Out[chunk, C_out, H_out, W_out]
            let bufs_out: [&dyn DeviceBuffer; 3] = [&m_view, bias_buf, &out_view];
            let sc_out = [
                chunk as u64,
                c_out as u64,
                h_out as u64,
                w_out as u64,
                n_ty as u64,
                n_tx as u64,
                has_bias,
            ];
            let grid_out = (c_out * p_chunk).div_ceil(256) as u32;
            let args_out = KernelArgs::new(LaunchGrid::new_1d(grid_out, 256), &bufs_out, &sc_out);
            ctx.device().launch(ctx.stream().as_ref(), k_out.as_ref(), &args_out, &ctx.exec_ctx())?;

            ni += chunk;
        }
        return Ok(());
    }

    if algo == Conv2dAlgorithm::StreamingIm2colBlas {
        let blas = ctx
            .blas_epilogue_service()
            .expect("StreamingIm2colBlas requires BlasEpilogueService");
        let k_rows = c_in * kh * kw;
        let col_batch_elems = k_rows * hw_out;
        let col_batch_bytes = (col_batch_elems * 4).max(1);
        // Cap im2col scratch to <= 16 MiB (L2-cache resident) while batching multiple N via W broadcast!
        let max_chunk = compute_l2_batch_chunk(col_batch_bytes, IM2COL_L2_SCRATCH_BYTES, n_batch);
        let col_buf = DenseTensor::allocate(
            ctx,
            &[max_chunk as i64, k_rows as i64, hw_out as i64],
            synop_dtype::ScalarDType::F32,
        )?;
        let k_im2col = compile_u_fn(ctx, "synop_u_im2col_batched_f32")?;
        let x_batch_bytes = c_in * h_in * w_in * 4;
        let out_batch_elems = c_out * hw_out;
        let out_batch_bytes = out_batch_elems * 4;
        let allow_tf32 = ctx.exec_ctx().allow_tf32();

        let mut ni = 0usize;
        while ni < n_batch {
            let chunk = (n_batch - ni).min(max_chunk);
            let x_view = synop_hal::SubBufferView::from_buffer(
                x.buffer(),
                ni * x_batch_bytes,
                chunk * x_batch_bytes,
            )?;
            let col_view = synop_hal::SubBufferView::from_buffer(
                col_buf.buffer(),
                0,
                chunk * col_batch_elems * 4,
            )?;
            let out_view = synop_hal::SubBufferView::from_buffer(
                out.buffer(),
                ni * out_batch_bytes,
                chunk * out_batch_bytes,
            )?;

            let sc_im2col = [
                chunk as u64,
                c_in as u64,
                h_in as u64,
                w_in as u64,
                kh as u64,
                kw as u64,
                h_out as u64,
                w_out as u64,
                stride[0] as u64,
                stride[1] as u64,
                padding[0] as u64,
                padding[1] as u64,
                dilation[0] as u64,
                dilation[1] as u64,
            ];
            let grid_im2col = (chunk * col_batch_elems).div_ceil(256) as u32;
            let bufs_im2col: [&dyn DeviceBuffer; 2] = [&x_view, &col_view];
            let args_im2col =
                KernelArgs::new(LaunchGrid::new_1d(grid_im2col, 256), &bufs_im2col, &sc_im2col);
            ctx.device().launch(
                ctx.stream().as_ref(),
                k_im2col.as_ref(),
                &args_im2col,
                &ctx.exec_ctx(),
            )?;

            // Batched direct-to-NCHW GEMM with W broadcast (stride_a = 0)!
            blas.gemm_strided_batched(
                ctx.stream().as_ref(),
                chunk,
                c_out,
                hw_out,
                k_rows,
                synop_dtype::ScalarDType::F32,
                synop_dtype::ScalarDType::F32,
                synop_dtype::ScalarDType::F32,
                false,
                false,
                allow_tf32,
                1.0,
                w.buffer(),
                0,
                &col_view,
                col_batch_elems,
                0.0,
                &out_view,
                out_batch_elems,
            )?;

            ni += chunk;
        }

        if let Some(b) = bias {
            let k_bias = compile_u_fn(ctx, "synop_u_add_channel_bias_inplace_f32")?;
            let bufs_b: [&dyn DeviceBuffer; 2] = [out.buffer(), b.buffer()];
            let sc_b = [n_batch as u64, c_out as u64, hw_out as u64];
            let grid_b = out.numel().div_ceil(256) as u32;
            let args_b = KernelArgs::new(LaunchGrid::new_1d(grid_b, 256), &bufs_b, &sc_b);
            ctx.device().launch(
                ctx.stream().as_ref(),
                k_bias.as_ref(),
                &args_b,
                &ctx.exec_ctx(),
            )?;
        }
        return Ok(());
    }

    let (b_buf, has_bias): (&dyn DeviceBuffer, u64) = match bias {
        Some(b) => (b.buffer(), 1),
        None => (w.buffer(), 0),
    };
    let kern = compile_u_fn(ctx, "synop_u_conv2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w.buffer(), b_buf, out.buffer()];
    let scalars = [
        xd[0] as u64,
        xd[1] as u64,
        xd[2] as u64,
        xd[3] as u64,
        wd[0] as u64,
        wd[2] as u64,
        wd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
        dilation[0] as u64,
        dilation[1] as u64,
        groups as u64,
        has_bias,
    ];
    let grid = out.numel().div_ceil(256) as u32;
    let args = KernelArgs::new(LaunchGrid::new_1d(grid, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let (n_batch, c_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
    let (c_out, kh, kw) = (wd[0], wd[2], wd[3]);
    let (h_out, w_out) = (od[2], od[3]);
    let hw_out = h_out * w_out;
    if n_batch == 0 || c_out == 0 || hw_out == 0 {
        return Ok(());
    }

    // Winograd F(2x2, 3x3) Backward (2.25x fewer FLOPs for both dX & dW, L2-resident!)
    if select_conv2d_algorithm(
        ctx, groups, kh, kw, stride, dilation, c_in, c_out, h_out, w_out,
    ) == Conv2dAlgorithm::WinogradF2x3
        && padding[0] <= 2
        && padding[1] <= 2
    {
        let blas = ctx
            .blas_epilogue_service()
            .expect("WinogradF2x3 backward requires BlasEpilogueService");
        let allow_tf32 = ctx.exec_ctx().allow_tf32();

        // 1. dX = WinogradF2x3(dY, flip180_transpose(W), padding = 2 - pad)
        let w_flip = DenseTensor::allocate(
            ctx,
            &[c_in as i64, c_out as i64, 3, 3],
            synop_dtype::ScalarDType::F32,
        )?;
        let k_flip = compile_u_fn(ctx, "synop_u_flip180_transpose_3x3_f32")?;
        let bufs_flip: [&dyn DeviceBuffer; 2] = [w.buffer(), w_flip.buffer()];
        let sc_flip = [c_out as u64, c_in as u64];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_flip.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d((c_out * c_in).div_ceil(256) as u32, 256), &bufs_flip, &sc_flip),
            &ctx.exec_ctx(),
        )?;
        cuda_conv2d_fwd_f32(
            ctx,
            dy,
            &w_flip,
            None,
            [1, 1],
            [2 - padding[0], 2 - padding[1]],
            [1, 1],
            1,
            dx,
        )?;

        // 2. dW = G^T (sum_chunks dM @ V^T) G via L2-resident 16-batch BLAS GEMM!
        let n_ty = h_out.div_ceil(2);
        let n_tx = w_out.div_ceil(2);
        let tiles_per_img = n_ty * n_tx;
        let per_img_bytes = (16 * (c_in + c_out) * tiles_per_img * 4).max(1);
        let max_chunk = compute_l2_batch_chunk(per_img_bytes, WINOGRAD_L2_SCRATCH_BYTES, n_batch);
        let max_p = max_chunk * tiles_per_img;

        let du_buf = DenseTensor::allocate(
            ctx,
            &[16, c_out as i64, c_in as i64],
            synop_dtype::ScalarDType::F32,
        )?;
        let v_buf = DenseTensor::allocate(
            ctx,
            &[16, c_in as i64, max_p as i64],
            synop_dtype::ScalarDType::F32,
        )?;
        let dm_buf = DenseTensor::allocate(
            ctx,
            &[16, c_out as i64, max_p as i64],
            synop_dtype::ScalarDType::F32,
        )?;
        let k_in = compile_u_fn(ctx, "synop_u_winograd_input_4x4_f32")?;
        let k_dy = compile_u_fn(ctx, "synop_u_winograd_dy_2x2_f32")?;
        let k_dw = compile_u_fn(ctx, "synop_u_winograd_dw_3x3_f32")?;

        let x_batch_bytes = c_in * h_in * w_in * 4;
        let dy_batch_bytes = c_out * hw_out * 4;
        let du_stride = c_out * c_in;

        let mut ni = 0usize;
        while ni < n_batch {
            let chunk = (n_batch - ni).min(max_chunk);
            let p_chunk = chunk * tiles_per_img;
            let x_view = synop_hal::SubBufferView::from_buffer(x.buffer(), ni * x_batch_bytes, chunk * x_batch_bytes)?;
            let dy_view = synop_hal::SubBufferView::from_buffer(dy.buffer(), ni * dy_batch_bytes, chunk * dy_batch_bytes)?;
            let v_view = synop_hal::SubBufferView::from_buffer(v_buf.buffer(), 0, 16 * c_in * p_chunk * 4)?;
            let dm_view = synop_hal::SubBufferView::from_buffer(dm_buf.buffer(), 0, 16 * c_out * p_chunk * 4)?;

            let sc_in = [chunk as u64, c_in as u64, h_in as u64, w_in as u64, padding[0] as u64, padding[1] as u64, n_ty as u64, n_tx as u64];
            let bufs_in: [&dyn DeviceBuffer; 2] = [&x_view, &v_view];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k_in.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d((c_in * p_chunk).div_ceil(256) as u32, 256), &bufs_in, &sc_in),
                &ctx.exec_ctx(),
            )?;

            let sc_dy = [chunk as u64, c_out as u64, h_out as u64, w_out as u64, n_ty as u64, n_tx as u64];
            let bufs_dy: [&dyn DeviceBuffer; 2] = [&dy_view, &dm_view];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k_dy.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d((c_out * p_chunk).div_ceil(256) as u32, 256), &bufs_dy, &sc_dy),
                &ctx.exec_ctx(),
            )?;

            // Single-launch 16-batch GEMM: dU[alpha] += dM[alpha] @ V[alpha]^T
            let beta = if ni == 0 { 0.0 } else { 1.0 };
            blas.gemm_strided_batched(
                ctx.stream().as_ref(),
                16,
                c_out,
                c_in,
                p_chunk,
                synop_dtype::ScalarDType::F32,
                synop_dtype::ScalarDType::F32,
                synop_dtype::ScalarDType::F32,
                false,
                true,
                allow_tf32,
                1.0,
                &dm_view,
                c_out * p_chunk,
                &v_view,
                c_in * p_chunk,
                beta,
                du_buf.buffer(),
                du_stride,
            )?;

            ni += chunk;
        }

        let bufs_dw: [&dyn DeviceBuffer; 2] = [du_buf.buffer(), dw.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_dw.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d((c_out * c_in).div_ceil(256) as u32, 256), &bufs_dw, &sc_flip),
            &ctx.exec_ctx(),
        )?;

        if let Some(db) = dbias {
            cuda_bias_bwd_f32(ctx, dy, c_out, hw_out, db)?;
        }
        return Ok(());
    }

    if groups == 1 && hw_out >= 16 {
        if let Some(blas) = ctx.blas_epilogue_service() {
            let k_rows = c_in * kh * kw;
            let col_batch_elems = k_rows * hw_out;
            let col_batch_bytes = (col_batch_elems * 4).max(1);
            let max_chunk = compute_l2_batch_chunk(col_batch_bytes, IM2COL_L2_SCRATCH_BYTES, n_batch);
            let col_buf = DenseTensor::allocate(
                ctx,
                &[max_chunk as i64, k_rows as i64, hw_out as i64],
                synop_dtype::ScalarDType::F32,
            )?;
            let k_im2col = compile_u_fn(ctx, "synop_u_im2col_batched_f32")?;
            let k_col2im = compile_u_fn(ctx, "synop_u_col2im_batched_f32")?;
            let x_batch_bytes = c_in * h_in * w_in * 4;
            let dy_batch_elems = c_out * hw_out;
            let dy_batch_bytes = dy_batch_elems * 4;
            let allow_tf32 = ctx.exec_ctx().allow_tf32();

            let mut ni = 0usize;
            while ni < n_batch {
                let chunk = (n_batch - ni).min(max_chunk);
                let x_view = synop_hal::SubBufferView::from_buffer(
                    x.buffer(),
                    ni * x_batch_bytes,
                    chunk * x_batch_bytes,
                )?;
                let dy_view = synop_hal::SubBufferView::from_buffer(
                    dy.buffer(),
                    ni * dy_batch_bytes,
                    chunk * dy_batch_bytes,
                )?;
                let dx_view = synop_hal::SubBufferView::from_buffer(
                    dx.buffer(),
                    ni * x_batch_bytes,
                    chunk * x_batch_bytes,
                )?;
                let col_view = synop_hal::SubBufferView::from_buffer(
                    col_buf.buffer(),
                    0,
                    chunk * col_batch_elems * 4,
                )?;

                // 1. dW += sum_b dY[b] @ im2col(X[b])^T via Hardware BLAS GEMM
                let sc_spatial = [
                    chunk as u64,
                    c_in as u64,
                    h_in as u64,
                    w_in as u64,
                    kh as u64,
                    kw as u64,
                    h_out as u64,
                    w_out as u64,
                    stride[0] as u64,
                    stride[1] as u64,
                    padding[0] as u64,
                    padding[1] as u64,
                    dilation[0] as u64,
                    dilation[1] as u64,
                ];
                let grid_im2col = (chunk * col_batch_elems).div_ceil(256) as u32;
                let bufs_im2col: [&dyn DeviceBuffer; 2] = [&x_view, &col_view];
                let args_im2col = KernelArgs::new(
                    LaunchGrid::new_1d(grid_im2col, 256),
                    &bufs_im2col,
                    &sc_spatial,
                );
                ctx.device().launch(
                    ctx.stream().as_ref(),
                    k_im2col.as_ref(),
                    &args_im2col,
                    &ctx.exec_ctx(),
                )?;

                for b_local in 0..chunk {
                    let dy_b = synop_hal::SubBufferView::from_buffer(
                        dy.buffer(),
                        (ni + b_local) * dy_batch_bytes,
                        dy_batch_bytes,
                    )?;
                    let col_b = synop_hal::SubBufferView::from_buffer(
                        col_buf.buffer(),
                        b_local * col_batch_elems * 4,
                        col_batch_elems * 4,
                    )?;
                    let beta = if ni == 0 && b_local == 0 { 0.0 } else { 1.0 };
                    blas.gemm_row_major_epilogue(
                        ctx.stream().as_ref(),
                        c_out,
                        k_rows,
                        hw_out,
                        synop_dtype::ScalarDType::F32,
                        synop_dtype::ScalarDType::F32,
                        synop_dtype::ScalarDType::F32,
                        false,
                        true,
                        allow_tf32,
                        1.0,
                        &dy_b,
                        &col_b,
                        beta,
                        dw.buffer(),
                        synop_hal::GemmEpilogue::Default,
                        None,
                    )?;
                }

                // 2. dCol[chunk] = W^T @ dY[chunk] (single-launch W-broadcast batched GEMM, reuses col_buf!)
                blas.gemm_strided_batched(
                    ctx.stream().as_ref(),
                    chunk,
                    k_rows,
                    hw_out,
                    c_out,
                    synop_dtype::ScalarDType::F32,
                    synop_dtype::ScalarDType::F32,
                    synop_dtype::ScalarDType::F32,
                    true,
                    false,
                    allow_tf32,
                    1.0,
                    w.buffer(),
                    0,
                    &dy_view,
                    dy_batch_elems,
                    0.0,
                    &col_view,
                    col_batch_elems,
                )?;

                // 3. Deterministic atomic-free col2im gather -> dX[chunk]
                let grid_col2im = (chunk * c_in * h_in * w_in).div_ceil(256) as u32;
                let bufs_col2im: [&dyn DeviceBuffer; 2] = [&col_view, &dx_view];
                let args_col2im = KernelArgs::new(
                    LaunchGrid::new_1d(grid_col2im, 256),
                    &bufs_col2im,
                    &sc_spatial,
                );
                ctx.device().launch(
                    ctx.stream().as_ref(),
                    k_col2im.as_ref(),
                    &args_col2im,
                    &ctx.exec_ctx(),
                )?;

                ni += chunk;
            }

            if let Some(db) = dbias {
                cuda_bias_bwd_f32(ctx, dy, c_out, hw_out, db)?;
            }
            return Ok(());
        }
    }

    let scalars = [
        xd[0] as u64,
        xd[1] as u64,
        xd[2] as u64,
        xd[3] as u64,
        wd[0] as u64,
        wd[2] as u64,
        wd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
        dilation[0] as u64,
        dilation[1] as u64,
        groups as u64,
    ];

    let k_dx = compile_u_fn(ctx, "synop_u_conv2d_bwd_dx")?;
    let bufs_dx: [&dyn DeviceBuffer; 3] = [dy.buffer(), w.buffer(), dx.buffer()];
    let args_dx = KernelArgs::new(
        LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256),
        &bufs_dx,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dx.as_ref(), &args_dx, &ctx.exec_ctx())?;

    let k_dw = compile_u_fn(ctx, "synop_u_conv2d_bwd_dw")?;
    let bufs_dw: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dw.buffer()];
    let args_dw = KernelArgs::new(
        LaunchGrid::new_1d(dw.numel() as u32, 256),
        &bufs_dw,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), k_dw.as_ref(), &args_dw, &ctx.exec_ctx())?;

    if let Some(db) = dbias {
        cuda_bias_bwd_f32(ctx, dy, wd[0], od[2] * od[3], db)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_max_pool2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    out: &mut DenseTensor,
    argmax: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let kern = compile_u_fn(ctx, "synop_u_maxpool2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), out.buffer(), argmax.buffer()];
    let scalars = [
        (xd[0] * xd[1]) as u64,
        xd[2] as u64,
        xd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        kernel[0] as u64,
        kernel[1] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
    ];
    let args = KernelArgs::new(
        LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_max_pool2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    argmax: &DenseTensor,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    crate::kernels::cuda::cuda_zero_f32(ctx, dx)?;
    let xd = dx.dims();
    let od = dy.dims();
    let kern = compile_u_fn(ctx, "synop_u_maxpool2d_bwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), argmax.buffer(), dx.buffer()];
    let scalars = [
        (xd[0] * xd[1]) as u64,
        xd[2] as u64,
        xd[3] as u64,
        od[2] as u64,
        od[3] as u64,
    ];
    let args = KernelArgs::new(
        LaunchGrid::new_1d(dy.numel().div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_avg_pool2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    adaptive: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let kern = compile_u_fn(ctx, "synop_u_avgpool2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [
        (xd[0] * xd[1]) as u64,
        xd[2] as u64,
        xd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        kernel[0] as u64,
        kernel[1] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
        if adaptive { 1 } else { 0 },
    ];
    let args = KernelArgs::new(
        LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_avg_pool2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    adaptive: bool,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    crate::kernels::cuda::cuda_zero_f32(ctx, dx)?;
    let xd = dx.dims();
    let od = dy.dims();
    let kern = compile_u_fn(ctx, "synop_u_avgpool2d_bwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dx.buffer()];
    let scalars = [
        (xd[0] * xd[1]) as u64,
        xd[2] as u64,
        xd[3] as u64,
        od[2] as u64,
        od[3] as u64,
        kernel[0] as u64,
        kernel[1] as u64,
        stride[0] as u64,
        stride[1] as u64,
        padding[0] as u64,
        padding[1] as u64,
        if adaptive { 1 } else { 0 },
    ];
    let args = KernelArgs::new(
        LaunchGrid::new_1d(dy.numel().div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_loss_fwd_bwd_f32(
    ctx: &ComputeContext,
    pred: &DenseTensor,
    target: &DenseTensor,
    norm_denom: usize,
    loss_kind: u64,
    param: f32,
    dpred: &mut DenseTensor,
) -> ComputeResult<f32> {
    let n = pred.numel();
    let blocks = n.div_ceil(256).min(64);
    let partial = DenseTensor::allocate(ctx, &[blocks as i64], synop_dtype::ScalarDType::F32)?;
    let kern = compile_u_fn(ctx, "synop_u_loss_fwd_bwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        pred.buffer(),
        target.buffer(),
        dpred.buffer(),
        partial.buffer(),
    ];
    let scalars = [
        n as u64,
        norm_denom as u64,
        loss_kind,
        param.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(blocks as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    let host = partial.to_f32_vec(ctx)?;
    let sum: f64 = host.into_iter().map(|v| v as f64).sum();
    Ok((sum / norm_denom as f64) as f32)
}

pub fn cuda_gcn_agg_f32(
    ctx: &ComputeContext,
    src_feat: &DenseTensor,
    from_idx: &DenseTensor,
    to_idx: &DenseTensor,
    edge_weight: &DenseTensor,
    dst_feat: &mut DenseTensor,
) -> ComputeResult<()> {
    crate::kernels::cuda::cuda_zero_f32(ctx, dst_feat)?;
    let e_cnt = from_idx.numel();
    let d = dst_feat.dims()[1];
    let kern = compile_u_fn(ctx, "synop_u_gcn_agg")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        src_feat.buffer(),
        from_idx.buffer(),
        to_idx.buffer(),
        edge_weight.buffer(),
        dst_feat.buffer(),
    ];
    let scalars = [e_cnt as u64, d as u64];
    let args = KernelArgs::new(
        LaunchGrid::new_1d((e_cnt * d).div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_lif_step_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    v_prev: &DenseTensor,
    beta: f32,
    threshold: f32,
    spikes: &mut DenseTensor,
    v_next: &mut DenseTensor,
    v_pre: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let kern = compile_u_fn(ctx, "synop_u_lif_fwd")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        x.buffer(),
        v_prev.buffer(),
        spikes.buffer(),
        v_next.buffer(),
        v_pre.buffer(),
    ];
    let scalars = [n as u64, beta.to_bits() as u64, threshold.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_lif_step_bwd_f32(
    ctx: &ComputeContext,
    dspikes: &DenseTensor,
    dv_next: &DenseTensor,
    v_pre: &DenseTensor,
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
    dx: &mut DenseTensor,
    dv_prev: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = v_pre.numel();
    let kern = compile_u_fn(ctx, "synop_u_lif_bwd")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        dspikes.buffer(),
        dv_next.buffer(),
        v_pre.buffer(),
        dx.buffer(),
        dv_prev.buffer(),
    ];
    let scalars = [
        n as u64,
        beta.to_bits() as u64,
        threshold.to_bits() as u64,
        surrogate_alpha.to_bits() as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
