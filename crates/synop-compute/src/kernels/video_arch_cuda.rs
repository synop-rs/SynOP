//! CUDA launchers for Video / World Model architectures (Sora / Wan2.1 / CogVideoX / V-JEPA):
//! `causal_conv3d`, `patchify_3d`, `unpatchify_3d`, `video_sta_3d`.

use std::sync::{Arc, OnceLock};

use synop_hal::{CompiledKernel, LaunchGrid};

use crate::kernels::cuda_common::{compile_cuda_with_common, float_dtype_code, launch_1d, launch_grid};
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const VIDEO_ARCH_CUDA_BODY: &str = include_str!("shaders/video_arch.cu");

fn compile_video(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &SRC, VIDEO_ARCH_CUDA_BODY, entry)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_causal_conv3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    weight: &DenseTensor,
    bias: Option<&DenseTensor>,
    stride: [usize; 3],
    spatial_pad: [usize; 2],
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = weight.dims();
    let (n, c, t, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let pad_t = wd[2].saturating_sub(1);
    let (pad_h, pad_w) = (spatial_pad[0], spatial_pad[1]);
    let dt_code = float_dtype_code(x.dtype())?;
    let (ot, oh, ow) = (t + pad_t, h + 2 * pad_h, w + 2 * pad_w);
    let x_pad = DenseTensor::allocate(ctx, &[n as i64, c as i64, ot as i64, oh as i64, ow as i64], x.dtype())?;
    let kern = compile_video(ctx, "synop_causal_pad_3d")?;
    launch_1d(
        ctx,
        &kern,
        (n * c * ot * oh * ow) as u64,
        256,
        &[x.buffer(), x_pad.buffer()],
        &[n as u64, c as u64, t as u64, h as u64, w as u64, pad_t as u64, pad_h as u64, pad_w as u64, dt_code],
    )?;
    crate::specialized_ops::conv3d(ctx, &x_pad, weight, bias, stride, [0, 0, 0])
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_causal_conv3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    weight: &DenseTensor,
    has_bias: bool,
    stride: [usize; 3],
    spatial_pad: [usize; 2],
) -> ComputeResult<(DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let xd = x.dims();
    let wd = weight.dims();
    let (n, c, t, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let pad_t = wd[2].saturating_sub(1);
    let (pad_h, pad_w) = (spatial_pad[0], spatial_pad[1]);
    let dt_code = float_dtype_code(x.dtype())?;
    let (ot, oh, ow) = (t + pad_t, h + 2 * pad_h, w + 2 * pad_w);
    let x_pad = DenseTensor::allocate(ctx, &[n as i64, c as i64, ot as i64, oh as i64, ow as i64], x.dtype())?;
    let k_pad = compile_video(ctx, "synop_causal_pad_3d")?;
    launch_1d(
        ctx,
        &k_pad,
        (n * c * ot * oh * ow) as u64,
        256,
        &[x.buffer(), x_pad.buffer()],
        &[n as u64, c as u64, t as u64, h as u64, w as u64, pad_t as u64, pad_h as u64, pad_w as u64, dt_code],
    )?;
    let (dx_pad, dw, db) = crate::specialized_ops::conv3d_bwd(ctx, grad_out, &x_pad, weight, has_bias, stride, [0, 0, 0])?;
    let dx = DenseTensor::allocate(ctx, &[n as i64, c as i64, t as i64, h as i64, w as i64], x.dtype())?;
    let k_unpad = compile_video(ctx, "synop_causal_unpad_3d")?;
    launch_1d(
        ctx,
        &k_unpad,
        (n * c * t * h * w) as u64,
        256,
        &[dx_pad.buffer(), dx.buffer()],
        &[n as u64, c as u64, t as u64, h as u64, w as u64, pad_t as u64, pad_h as u64, pad_w as u64, dt_code],
    )?;
    Ok((dx, dw, db))
}

pub fn cuda_patchify_3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pt: usize,
    ph: usize,
    pw: usize,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let (n, c, t, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let n_tok = (t / pt) * (h / ph) * (w / pw);
    let p_dim = c * pt * ph * pw;
    let dt_code = float_dtype_code(x.dtype())?;
    let out = DenseTensor::allocate(ctx, &[n as i64, n_tok as i64, p_dim as i64], x.dtype())?;
    let kern = compile_video(ctx, "synop_patchify_3d")?;
    launch_1d(
        ctx,
        &kern,
        (n * c * t * h * w) as u64,
        256,
        &[x.buffer(), out.buffer()],
        &[n as u64, c as u64, t as u64, h as u64, w as u64, pt as u64, ph as u64, pw as u64, 0u64, dt_code],
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_unpatchify_3d(
    ctx: &ComputeContext,
    tokens: &DenseTensor,
    t: usize,
    h: usize,
    w: usize,
    pt: usize,
    ph: usize,
    pw: usize,
) -> ComputeResult<DenseTensor> {
    let td = tokens.dims();
    let n = td[0];
    let c = td[2] / (pt * ph * pw);
    let dt_code = float_dtype_code(tokens.dtype())?;
    let out = DenseTensor::allocate(ctx, &[n as i64, c as i64, t as i64, h as i64, w as i64], tokens.dtype())?;
    let kern = compile_video(ctx, "synop_patchify_3d")?;
    launch_1d(
        ctx,
        &kern,
        (n * c * t * h * w) as u64,
        256,
        &[tokens.buffer(), out.buffer()],
        &[n as u64, c as u64, t as u64, h as u64, w as u64, pt as u64, ph as u64, pw as u64, 1u64, dt_code],
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_video_sta_3d(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    wt: usize,
    wh: usize,
    ww: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let (b, h_heads, t, h, w, d) = (qd[0], qd[1], qd[2], qd[3], qd[4], qd[5]);
    let bh = b * h_heads;
    let dt_code = float_dtype_code(q.dtype())?;
    let out = DenseTensor::allocate(ctx, &[b as i64, h_heads as i64, t as i64, h as i64, w as i64, d as i64], q.dtype())?;
    let kern = compile_video(ctx, "synop_video_sta_3d_fwd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [bh as u32, (t * h * w).div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    launch_grid(
        ctx,
        &kern,
        grid,
        &[q.buffer(), k.buffer(), v.buffer(), out.buffer()],
        &[bh as u64, t as u64, h as u64, w as u64, d as u64, wt as u64, wh as u64, ww as u64, scale.to_bits() as u64, dt_code],
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_video_sta_3d_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    out: &DenseTensor,
    wt: usize,
    wh: usize,
    ww: usize,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let qd = q.dims();
    let (b, hh, t, h, w, d) = (qd[0], qd[1], qd[2], qd[3], qd[4], qd[5]);
    let bh = b * hh;
    let thw = t * h * w;
    let dt_code = float_dtype_code(q.dtype())?;
    let shape = [b as i64, hh as i64, t as i64, h as i64, w as i64, d as i64];
    let dq = DenseTensor::allocate(ctx, &shape, q.dtype())?;
    let dk = DenseTensor::allocate(ctx, &shape, q.dtype())?;
    let dv = DenseTensor::allocate(ctx, &shape, q.dtype())?;
    let lse = DenseTensor::allocate(ctx, &[bh as i64, thw as i64], synop_dtype::ScalarDType::F32)?;
    let d_dot = DenseTensor::allocate(ctx, &[bh as i64, thw as i64], synop_dtype::ScalarDType::F32)?;

    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [bh as u32, thw.div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    let sc = [bh as u64, t as u64, h as u64, w as u64, d as u64, wt as u64, wh as u64, ww as u64, scale.to_bits() as u64, dt_code];

    let k_dq = compile_video(ctx, "synop_video_sta_3d_bwd_dq")?;
    launch_grid(ctx, &k_dq, grid, &[q.buffer(), k.buffer(), v.buffer(), out.buffer(), grad_out.buffer(), dq.buffer(), lse.buffer(), d_dot.buffer()], &sc)?;

    let k_dkv = compile_video(ctx, "synop_video_sta_3d_bwd_dkv")?;
    launch_grid(ctx, &k_dkv, grid, &[q.buffer(), k.buffer(), v.buffer(), grad_out.buffer(), lse.buffer(), d_dot.buffer(), dk.buffer(), dv.buffer()], &sc)?;
    Ok((dq, dk, dv))
}
