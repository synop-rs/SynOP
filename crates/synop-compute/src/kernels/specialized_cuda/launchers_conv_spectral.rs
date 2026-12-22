//! CUDA launchers for Conv3d, ConvTranspose2d, DeformConv2d, and SpectralConv1d.

use synop_hal::{DeviceBuffer, KernelArgs, LaunchGrid};

use crate::kernels::cuda::cuda_zero_f32;
use crate::kernels::universal_cuda::cuda_bias_bwd_f32;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

use super::cuda_src::compile_s_fn;

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv3d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 3],
    padding: [usize; 3],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (b_buf, hb): (&dyn DeviceBuffer, u64) = match bias {
        Some(b) => (b.buffer(), 1),
        None => (w.buffer(), 0),
    };
    let kern = compile_s_fn(ctx, "synop_s_conv3d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w.buffer(), b_buf, out.buffer()];
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64, xd[4] as u64,
        wd[0] as u64, wd[2] as u64, wd[3] as u64, wd[4] as u64,
        od[2] as u64, od[3] as u64, od[4] as u64,
        stride[0] as u64, stride[1] as u64, stride[2] as u64,
        padding[0] as u64, padding[1] as u64, padding[2] as u64,
        hb,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv3d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    stride: [usize; 3],
    padding: [usize; 3],
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64, xd[4] as u64,
        wd[0] as u64, wd[2] as u64, wd[3] as u64, wd[4] as u64,
        od[2] as u64, od[3] as u64, od[4] as u64,
        stride[0] as u64, stride[1] as u64, stride[2] as u64,
        padding[0] as u64, padding[1] as u64, padding[2] as u64,
    ];
    let k_dx = compile_s_fn(ctx, "synop_s_conv3d_bwd_dx")?;
    let b_dx: [&dyn DeviceBuffer; 3] = [dy.buffer(), w.buffer(), dx.buffer()];
    let a_dx = KernelArgs::new(LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256), &b_dx, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), k_dx.as_ref(), &a_dx, &ctx.exec_ctx())?;

    let k_dw = compile_s_fn(ctx, "synop_s_conv3d_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dw.buffer()];
    let a_dw = KernelArgs::new(LaunchGrid::new_1d(dw.numel() as u32, 256), &b_dw, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), k_dw.as_ref(), &a_dw, &ctx.exec_ctx())?;

    if let Some(db) = dbias {
        cuda_bias_bwd_f32(ctx, dy, wd[0], od[2] * od[3] * od[4], db)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv_transpose2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 2],
    padding: [usize; 2],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let (b_buf, hb): (&dyn DeviceBuffer, u64) = match bias {
        Some(b) => (b.buffer(), 1),
        None => (w.buffer(), 0),
    };
    let kern = compile_s_fn(ctx, "synop_s_convt2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x.buffer(), w.buffer(), b_buf, out.buffer()];
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64,
        wd[1] as u64, wd[2] as u64, wd[3] as u64,
        od[2] as u64, od[3] as u64,
        stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
        hb,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_conv_transpose2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    dbias: Option<&mut DenseTensor>,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64,
        wd[1] as u64, wd[2] as u64, wd[3] as u64,
        od[2] as u64, od[3] as u64,
        stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
    ];
    let k_dx = compile_s_fn(ctx, "synop_s_convt2d_bwd_dx")?;
    let b_dx: [&dyn DeviceBuffer; 3] = [dy.buffer(), w.buffer(), dx.buffer()];
    let a_dx = KernelArgs::new(LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256), &b_dx, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), k_dx.as_ref(), &a_dx, &ctx.exec_ctx())?;

    let k_dw = compile_s_fn(ctx, "synop_s_convt2d_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dw.buffer()];
    let a_dw = KernelArgs::new(LaunchGrid::new_1d(dw.numel() as u32, 256), &b_dw, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), k_dw.as_ref(), &a_dw, &ctx.exec_ctx())?;

    if let Some(db) = dbias {
        cuda_bias_bwd_f32(ctx, dy, wd[1], od[2] * od[3], db)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_deform_conv2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w: &DenseTensor,
    offset: &DenseTensor,
    mask: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w.dims();
    let od = out.dims();
    let kern = compile_s_fn(ctx, "synop_s_dcnv2_fwd")?;
    let bufs: [&dyn DeviceBuffer; 5] = [x.buffer(), w.buffer(), offset.buffer(), mask.buffer(), out.buffer()];
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64,
        wd[0] as u64, wd[2] as u64, wd[3] as u64,
        od[2] as u64, od[3] as u64,
        stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
    ];
    let args = KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_deform_conv2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w: &DenseTensor,
    offset: &DenseTensor,
    mask: &DenseTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dx: &mut DenseTensor,
    dw: &mut DenseTensor,
    doffset: &mut DenseTensor,
    dmask: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, dx)?;
    cuda_zero_f32(ctx, dw)?;
    let xd = x.dims();
    let wd = w.dims();
    let od = dy.dims();
    let kern = compile_s_fn(ctx, "synop_s_dcnv2_bwd_all")?;
    let bufs: [&dyn DeviceBuffer; 9] = [
        dy.buffer(), x.buffer(), w.buffer(), offset.buffer(), mask.buffer(),
        dx.buffer(), dw.buffer(), doffset.buffer(), dmask.buffer(),
    ];
    let scalars = [
        xd[0] as u64, xd[1] as u64, xd[2] as u64, xd[3] as u64,
        wd[0] as u64, wd[2] as u64, wd[3] as u64,
        od[2] as u64, od[3] as u64,
        stride[0] as u64, stride[1] as u64, padding[0] as u64, padding[1] as u64,
    ];
    let total = xd[0] * wd[2] * wd[3] * od[2] * od[3];
    let args = KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_spectral_conv1d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w_real.dims();
    let (b, c_in, len) = (xd[0], xd[1], xd[2]);
    let (c_out, modes) = (wd[0], wd[2]);

    // Fast O(L log L) path using cached `CudaFftService` (`libcufft.so.11`)!
    if let Some(fft) = ctx.cuda_fft() {
        let x_c64 = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let x_fft = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let mut y_fft = DenseTensor::allocate(ctx, &[(b * c_out * len * 2) as i64], x.dtype())?;
        let y_c64 = DenseTensor::allocate(ctx, &[(b * c_out * len * 2) as i64], x.dtype())?;

        let k_pack = compile_s_fn(ctx, "synop_s_pack_r2c")?;
        let n_in = b * c_in * len;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_pack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_in.div_ceil(256) as u32, 256),
                &[x.buffer(), x_c64.buffer()],
                &[n_in as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_in, false, x_c64.buffer(), x_fft.buffer())?;

        cuda_zero_f32(ctx, &mut y_fft)?;
        let k_cmul = compile_s_fn(ctx, "synop_s_cufft_fno_cmul_fwd")?;
        let n_m = b * c_out * modes;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_cmul.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_m.div_ceil(256) as u32, 256),
                &[x_fft.buffer(), w_real.buffer(), w_imag.buffer(), y_fft.buffer()],
                &[b as u64, c_in as u64, c_out as u64, len as u64, modes as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_out, true, y_fft.buffer(), y_c64.buffer())?;

        let k_unpack = compile_s_fn(ctx, "synop_s_unpack_c2r_scale")?;
        let n_out = b * c_out * len;
        let inv_l = 1.0f32 / (len as f32);
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_unpack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_out.div_ceil(256) as u32, 256),
                &[y_c64.buffer(), out.buffer()],
                &[n_out as u64, inv_l.to_bits() as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    let xr = DenseTensor::allocate(ctx, &[b as i64, c_in as i64, modes as i64], x.dtype())?;
    let xi = DenseTensor::allocate(ctx, &[b as i64, c_in as i64, modes as i64], x.dtype())?;

    let k_rfft = compile_s_fn(ctx, "synop_s_fno1d_rfft")?;
    let b_rfft: [&dyn DeviceBuffer; 3] = [x.buffer(), xr.buffer(), xi.buffer()];
    let s_rfft = [b as u64, c_in as u64, len as u64, modes as u64, 0u64];
    let a_rfft = KernelArgs::new(LaunchGrid::new_1d((b * c_in * modes).div_ceil(256) as u32, 256), &b_rfft, &s_rfft);
    ctx.device().launch(ctx.stream().as_ref(), k_rfft.as_ref(), &a_rfft, &ctx.exec_ctx())?;

    let k_out = compile_s_fn(ctx, "synop_s_fno1d_cmul_irfft")?;
    let b_out: [&dyn DeviceBuffer; 5] = [xr.buffer(), xi.buffer(), w_real.buffer(), w_imag.buffer(), out.buffer()];
    let s_out = [b as u64, c_in as u64, c_out as u64, len as u64, modes as u64];
    let a_out = KernelArgs::new(LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256), &b_out, &s_out);
    ctx.device().launch(ctx.stream().as_ref(), k_out.as_ref(), &a_out, &ctx.exec_ctx())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_spectral_conv1d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    w_real: &DenseTensor,
    w_imag: &DenseTensor,
    dx: &mut DenseTensor,
    dw_real: &mut DenseTensor,
    dw_imag: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let wd = w_real.dims();
    let (b, c_in, len) = (xd[0], xd[1], xd[2]);
    let (c_out, modes) = (wd[0], wd[2]);

    // Fast O(L log L) Wirtinger backward path using cached `CudaFftService`!
    if let Some(fft) = ctx.cuda_fft() {
        let x_c64 = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let x_fft = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let dy_c64 = DenseTensor::allocate(ctx, &[(b * c_out * len * 2) as i64], x.dtype())?;
        let dy_fft = DenseTensor::allocate(ctx, &[(b * c_out * len * 2) as i64], x.dtype())?;
        let mut dx_fft = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;
        let dx_c64 = DenseTensor::allocate(ctx, &[(b * c_in * len * 2) as i64], x.dtype())?;

        let k_pack = compile_s_fn(ctx, "synop_s_pack_r2c")?;
        let n_in = b * c_in * len;
        let n_out = b * c_out * len;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_pack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_in.div_ceil(256) as u32, 256),
                &[x.buffer(), x_c64.buffer()],
                &[n_in as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_pack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_out.div_ceil(256) as u32, 256),
                &[dy.buffer(), dy_c64.buffer()],
                &[n_out as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_in, false, x_c64.buffer(), x_fft.buffer())?;
        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_out, false, dy_c64.buffer(), dy_fft.buffer())?;

        let k_dw = compile_s_fn(ctx, "synop_s_cufft_fno_bwd_dw")?;
        let n_w = c_out * c_in * modes;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_dw.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_w.div_ceil(256) as u32, 256),
                &[dy_fft.buffer(), x_fft.buffer(), dw_real.buffer(), dw_imag.buffer()],
                &[b as u64, c_in as u64, c_out as u64, len as u64, modes as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        cuda_zero_f32(ctx, &mut dx_fft)?;
        let k_dx_s = compile_s_fn(ctx, "synop_s_cufft_fno_bwd_dx_spec")?;
        let n_m = b * c_in * modes;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_dx_s.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_m.div_ceil(256) as u32, 256),
                &[dy_fft.buffer(), w_real.buffer(), w_imag.buffer(), dx_fft.buffer()],
                &[b as u64, c_in as u64, c_out as u64, len as u64, modes as u64],
            ),
            &ctx.exec_ctx(),
        )?;

        fft.exec_c2c_1d(ctx.stream().as_ref(), len, b * c_in, true, dx_fft.buffer(), dx_c64.buffer())?;

        let k_unpack = compile_s_fn(ctx, "synop_s_unpack_c2r_scale")?;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_unpack.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n_in.div_ceil(256) as u32, 256),
                &[dx_c64.buffer(), dx.buffer()],
                &[n_in as u64, 1.0f32.to_bits() as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    let xr = DenseTensor::allocate(ctx, &[b as i64, c_in as i64, modes as i64], x.dtype())?;
    let xi = DenseTensor::allocate(ctx, &[b as i64, c_in as i64, modes as i64], x.dtype())?;
    let dyr = DenseTensor::allocate(ctx, &[b as i64, c_out as i64, modes as i64], x.dtype())?;
    let dyi = DenseTensor::allocate(ctx, &[b as i64, c_out as i64, modes as i64], x.dtype())?;

    let k_rfft = compile_s_fn(ctx, "synop_s_fno1d_rfft")?;
    let b1: [&dyn DeviceBuffer; 3] = [x.buffer(), xr.buffer(), xi.buffer()];
    let s1 = [b as u64, c_in as u64, len as u64, modes as u64, 0u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_rfft.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d((b * c_in * modes).div_ceil(256) as u32, 256), &b1, &s1),
        &ctx.exec_ctx(),
    )?;

    let b2: [&dyn DeviceBuffer; 3] = [dy.buffer(), dyr.buffer(), dyi.buffer()];
    let s2 = [b as u64, c_out as u64, len as u64, modes as u64, 1u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_rfft.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d((b * c_out * modes).div_ceil(256) as u32, 256), &b2, &s2),
        &ctx.exec_ctx(),
    )?;

    let k_dw = compile_s_fn(ctx, "synop_s_fno1d_bwd_dw")?;
    let b_dw: [&dyn DeviceBuffer; 6] = [dyr.buffer(), dyi.buffer(), xr.buffer(), xi.buffer(), dw_real.buffer(), dw_imag.buffer()];
    let s_dw = [b as u64, c_in as u64, c_out as u64, modes as u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dw.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d((c_out * c_in * modes).div_ceil(256) as u32, 256), &b_dw, &s_dw),
        &ctx.exec_ctx(),
    )?;

    let k_dx = compile_s_fn(ctx, "synop_s_fno1d_bwd_dx")?;
    let b_dx: [&dyn DeviceBuffer; 5] = [dyr.buffer(), dyi.buffer(), w_real.buffer(), w_imag.buffer(), dx.buffer()];
    let s_dx = [b as u64, c_in as u64, c_out as u64, len as u64, modes as u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_dx.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(dx.numel().div_ceil(256) as u32, 256), &b_dx, &s_dx),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
