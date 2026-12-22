//! CUDA launchers for SSM scan, TripletMarginLoss, E(3) spherical harmonics / CG tensor product,
//! SparseConv3d, and linear attention recurrence.

use synop_hal::{DeviceBuffer, KernelArgs, LaunchGrid};

use crate::kernels::cuda::cuda_zero_f32;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

use super::cuda_src::compile_s_fn;

#[allow(clippy::too_many_arguments)]
pub fn cuda_ssm_scan_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
    y_out: &mut DenseTensor,
    h_states: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let (b, t_len, d) = (xd[0], xd[1], xd[2]);
    let n_state = b_in.dims()[2];
    let kern = compile_s_fn(ctx, "synop_s_ssm_fwd")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        x.buffer(), a.buffer(), b_in.buffer(), c_out.buffer(), y_out.buffer(), h_states.buffer(),
    ];
    let scalars = [b as u64, t_len as u64, d as u64, n_state as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d((b * d).div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_ssm_scan_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    a: &DenseTensor,
    b_in: &DenseTensor,
    c_out: &DenseTensor,
    h_states: &DenseTensor,
    dx: &mut DenseTensor,
    da: &mut DenseTensor,
    db: &mut DenseTensor,
    dc: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, db)?;
    cuda_zero_f32(ctx, dc)?;
    let xd = x.dims();
    let (b, t_len, d) = (xd[0], xd[1], xd[2]);
    let n_state = b_in.dims()[2];
    let kern = compile_s_fn(ctx, "synop_s_ssm_bwd")?;
    let bufs: [&dyn DeviceBuffer; 10] = [
        dy.buffer(), x.buffer(), a.buffer(), b_in.buffer(), c_out.buffer(), h_states.buffer(),
        dx.buffer(), da.buffer(), db.buffer(), dc.buffer(),
    ];
    let scalars = [b as u64, t_len as u64, d as u64, n_state as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d((b * d).div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_triplet_margin_fwd_bwd_f32(
    ctx: &ComputeContext,
    anchor: &DenseTensor,
    positive: &DenseTensor,
    negative: &DenseTensor,
    margin: f32,
    eps: f32,
    da: &mut DenseTensor,
    dp: &mut DenseTensor,
    dn: &mut DenseTensor,
) -> ComputeResult<f32> {
    let (b, d) = (anchor.dims()[0], anchor.dims()[1]);
    let row_losses = DenseTensor::allocate(ctx, &[b as i64], anchor.dtype())?;
    let kern = compile_s_fn(ctx, "synop_s_triplet_fwd_bwd")?;
    let bufs: [&dyn DeviceBuffer; 7] = [
        anchor.buffer(), positive.buffer(), negative.buffer(),
        da.buffer(), dp.buffer(), dn.buffer(), row_losses.buffer(),
    ];
    let scalars = [b as u64, d as u64, margin.to_bits() as u64, eps.to_bits() as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(b as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    let host = row_losses.to_f32_vec(ctx)?;
    Ok((host.into_iter().map(|v| v as f64).sum::<f64>() / b as f64) as f32)
}

pub fn cuda_spherical_harmonics_l012_f32(
    ctx: &ComputeContext,
    coords: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = coords.dims()[0];
    let kern = compile_s_fn(ctx, "synop_s_sh_l012")?;
    let bufs: [&dyn DeviceBuffer; 2] = [coords.buffer(), out.buffer()];
    let scalars = [n as u64];
    let args = KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_e3_cg_tp_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = w.dims()[0];
    let kern = compile_s_fn(ctx, "synop_s_e3_cg_tp_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), y_sh.buffer(), w.buffer(), out.buffer()];
    let scalars = [n as u64, c_in as u64, c_out as u64];
    let args = KernelArgs::new(
        LaunchGrid::new_1d((n * c_out).div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_e3_cg_tp_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    y_sh: &DenseTensor,
    w: &DenseTensor,
    dx: &mut DenseTensor,
    dy_sh: &mut DenseTensor,
    dw: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = w.dims()[0];
    let scalars = [n as u64, c_in as u64, c_out as u64];

    let k_dx = compile_s_fn(ctx, "synop_s_e3_cg_tp_bwd_dx")?;
    let b_dx: [&dyn DeviceBuffer; 4] = [dy.buffer(), y_sh.buffer(), w.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dx.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d((n * c_in).div_ceil(256) as u32, 256), &b_dx, &scalars),
        &ctx.exec_ctx(),
    )?;

    let k_dy = compile_s_fn(ctx, "synop_s_e3_cg_tp_bwd_dysh")?;
    let b_dy: [&dyn DeviceBuffer; 4] = [dy.buffer(), x.buffer(), w.buffer(), dy_sh.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dy.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &b_dy, &scalars),
        &ctx.exec_ctx(),
    )?;

    let k_dw = compile_s_fn(ctx, "synop_s_e3_cg_tp_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 4] = [dy.buffer(), x.buffer(), y_sh.buffer(), dw.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dw.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((c_out * c_in).div_ceil(256) as u32, 256),
            &b_dw,
            &scalars,
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_sparse_conv3d_fwd_f32(
    ctx: &ComputeContext,
    feats: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    out_ptr: &DenseTensor,
    out_in: &DenseTensor,
    out_tap: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n_active = feats.dims()[0];
    let c_in = feats.dims()[1];
    let c_out = weight.dims()[2];
    let (b_buf, hb): (&dyn DeviceBuffer, u64) = match bias {
        Some(b) => (b.buffer(), 1),
        None => (weight.buffer(), 0),
    };
    let kern = compile_s_fn(ctx, "synop_s_spconv3d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 7] = [
        feats.buffer(),
        weight.buffer(),
        b_buf,
        out_ptr.buffer(),
        out_in.buffer(),
        out_tap.buffer(),
        out.buffer(),
    ];
    let scalars = [n_active as u64, c_in as u64, c_out as u64, hb];
    let args = KernelArgs::new(
        LaunchGrid::new_1d((n_active * c_out).div_ceil(256) as u32, 256),
        &bufs,
        &scalars,
    );
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_sparse_conv3d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    feats: &DenseTensor,
    weight: &DenseTensor,
    in_ptr: &DenseTensor,
    in_out: &DenseTensor,
    in_tap: &DenseTensor,
    tap_ptr: &DenseTensor,
    tap_in: &DenseTensor,
    tap_out: &DenseTensor,
    dfeats: &mut DenseTensor,
    dweight: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let n_active = feats.dims()[0];
    let k_vol = weight.dims()[0];
    let c_in = weight.dims()[1];
    let c_out = weight.dims()[2];

    let k_df = compile_s_fn(ctx, "synop_s_spconv3d_bwd_df")?;
    let b_df: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        weight.buffer(),
        in_ptr.buffer(),
        in_out.buffer(),
        in_tap.buffer(),
        dfeats.buffer(),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_df.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((n_active * c_in).div_ceil(256) as u32, 256),
            &b_df,
            &[n_active as u64, c_in as u64, c_out as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    let k_dw = compile_s_fn(ctx, "synop_s_spconv3d_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        feats.buffer(),
        tap_ptr.buffer(),
        tap_in.buffer(),
        tap_out.buffer(),
        dweight.buffer(),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dw.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((k_vol * c_in * c_out).div_ceil(256) as u32, 256),
            &b_dw,
            &[k_vol as u64, c_in as u64, c_out as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    if let Some(db) = dbias {
        let k_db = compile_s_fn(ctx, "synop_s_spconv3d_bwd_db")?;
        let b_db: [&dyn DeviceBuffer; 2] = [dy.buffer(), db.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_db.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(c_out as u32, 256),
                &b_db,
                &[n_active as u64, c_out as u64],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(())
}

/// Launches fused NVRTC CUDA kernel `synop_s_linear_attn_fwd` for Linear Attention / GLA /
/// Mamba-2 SSD / DeltaNet / GDN / GDN-2 / KDA.
#[allow(clippy::too_many_arguments)]
pub fn cuda_linear_attn_recurrence_fwd_f32(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    k_erase: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
    init_state: Option<&DenseTensor>,
    y_out: &mut DenseTensor,
    final_state: &mut DenseTensor,
    decay_is_vec: bool,
    use_delta: bool,
) -> ComputeResult<()> {
    let qd = q.dims();
    let (b, h, t_len, d_k) = (qd[0], qd[1], qd[2], qd[3]);
    let d_v = v.dims()[3];
    let kern = compile_s_fn(ctx, "synop_s_linear_attn_fwd")?;
    let state_in_buf: &dyn DeviceBuffer = match init_state {
        Some(st) => st.buffer(),
        None => final_state.buffer(), // unread when has_init == 0
    };
    let bufs: [&dyn DeviceBuffer; 9] = [
        q.buffer(),
        k.buffer(),
        k_erase.buffer(),
        v.buffer(),
        alpha.buffer(),
        beta.buffer(),
        state_in_buf,
        y_out.buffer(),
        final_state.buffer(),
    ];
    let scalars = [
        b as u64,
        h as u64,
        t_len as u64,
        d_k as u64,
        d_v as u64,
        if decay_is_vec { 1u64 } else { 0u64 },
        if use_delta { 1u64 } else { 0u64 },
        if init_state.is_some() { 1u64 } else { 0u64 },
    ];
    let total = b * h * d_v;
    let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(128) as u32, 128), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
