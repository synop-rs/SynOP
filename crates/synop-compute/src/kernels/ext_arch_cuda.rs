//! CUDA launchers for Extended Architecture Kernels:
//! - Vision / SAM 2-3 / DINOv2-3: `roi_align_2d`, `dino_koleo_loss`, `dino_sinkhorn_knopp`, `sam_memory_attention`
//! - Video / World Models: `causal_conv3d`, `patchify_3d`, `unpatchify_3d`, `video_sta_3d`
//! - Audio / Speech: `conformer_conv_module`, `ctc_loss_gpu`
//! - 3D / GNN / SciML: `farthest_point_sampling`, `ball_query_3d`, `gnn_segment_softmax`, `fno2d_spectral_conv`

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const EXT_ARCH_CUDA_BODY: &str = include_str!("shaders/ext_arch.cu");

fn compile_ext_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    let src = FULL_SRC.get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{EXT_ARCH_CUDA_BODY}"));
    ctx.get_or_compile_source(entry, entry, KernelSpec::FMT_CUDA_NVRTC_SRC, src.as_bytes())
}

#[inline]
fn ext_dtype_code(dt: ScalarDType) -> ComputeResult<u64> {
    match dt {
        ScalarDType::F32 => Ok(0),
        ScalarDType::BF16 => Ok(1),
        ScalarDType::F16 => Ok(2),
        _ => Err(ComputeError::InvalidArgument("ext_arch CUDA kernel supports F32, BF16, F16")),
    }
}

pub fn cuda_roi_align_2d(
    ctx: &ComputeContext,
    input: &DenseTensor,
    rois: &DenseTensor,
    oh: usize,
    ow: usize,
    spatial_scale: f32,
    sampling_ratio: usize,
) -> ComputeResult<DenseTensor> {
    let id = input.dims();
    let rd = rois.dims();
    let (c, h, w, m) = (id[1], id[2], id[3], rd[0]);
    let out = DenseTensor::allocate(ctx, &[m as i64, c as i64, oh as i64, ow as i64], ScalarDType::F32)?;
    let kern = compile_ext_fn(ctx, "synop_roi_align_2d")?;
    let tot = (m * c * oh * ow) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256),
            &[input.buffer(), rois.buffer(), out.buffer()],
            &[m as u64, c as u64, h as u64, w as u64, oh as u64, ow as u64, spatial_scale.to_bits() as u64, sampling_ratio as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

pub fn cuda_dino_koleo_loss(ctx: &ComputeContext, x: &DenseTensor, eps: f32) -> ComputeResult<f32> {
    let xd = x.dims();
    let (n, d) = (xd[0], xd[1]);
    let row_loss = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::F32)?;
    let kern = compile_ext_fn(ctx, "synop_dino_koleo_per_row")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n as u32, 32),
            &[x.buffer(), row_loss.buffer()],
            &[n as u64, d as u64, eps.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    let vals = row_loss.to_f32_vec(ctx)?;
    Ok(vals.iter().sum::<f32>() / (n.max(1) as f32))
}

pub fn cuda_dino_sinkhorn_knopp(
    ctx: &ComputeContext,
    logits: &DenseTensor,
    temp: f32,
    iters: usize,
) -> ComputeResult<DenseTensor> {
    let ld = logits.dims();
    let (n, k) = (ld[0], ld[1]);
    let q = DenseTensor::allocate(ctx, &[n as i64, k as i64], ScalarDType::F32)?;
    let vals = logits.to_f32_vec(ctx)?;
    let mx = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let inv_t = 1.0f32 / temp.max(1e-6);

    let k_init = compile_ext_fn(ctx, "synop_dino_sk_init")?;
    let tot = (n * k) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_init.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256),
            &[logits.buffer(), q.buffer()],
            &[n as u64, k as u64, inv_t.to_bits() as u64, mx.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    let k_col = compile_ext_fn(ctx, "synop_dino_sk_norm_cols")?;
    let k_row = compile_ext_fn(ctx, "synop_dino_sk_norm_rows")?;
    for _ in 0..iters {
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_col.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(k as u32, 256), &[q.buffer()], &[n as u64, k as u64]),
            &ctx.exec_ctx(),
        )?;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_row.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(n as u32, 256), &[q.buffer()], &[n as u64, k as u64]),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(q)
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
    let pad_h = spatial_pad[0];
    let pad_w = spatial_pad[1];
    let dt_code = ext_dtype_code(x.dtype())?;
    let ot = t + pad_t;
    let oh = h + 2 * pad_h;
    let ow = w + 2 * pad_w;
    let x_pad = DenseTensor::allocate(ctx, &[n as i64, c as i64, ot as i64, oh as i64, ow as i64], x.dtype())?;
    let kern = compile_ext_fn(ctx, "synop_causal_pad_3d")?;
    let tot = (n * c * ot * oh * ow) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256),
            &[x.buffer(), x_pad.buffer()],
            &[n as u64, c as u64, t as u64, h as u64, w as u64, pad_t as u64, pad_h as u64, pad_w as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    crate::specialized_ops::conv3d(ctx, &x_pad, weight, bias, stride, [0, 0, 0])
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
    let dt_code = ext_dtype_code(x.dtype())?;
    let out = DenseTensor::allocate(ctx, &[n as i64, n_tok as i64, p_dim as i64], x.dtype())?;
    let kern = compile_ext_fn(ctx, "synop_patchify_3d")?;
    let tot = (n * c * t * h * w) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256),
            &[x.buffer(), out.buffer()],
            &[n as u64, c as u64, t as u64, h as u64, w as u64, pt as u64, ph as u64, pw as u64, 0u64, dt_code],
        ),
        &ctx.exec_ctx(),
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
    let dt_code = ext_dtype_code(tokens.dtype())?;
    let out = DenseTensor::allocate(ctx, &[n as i64, c as i64, t as i64, h as i64, w as i64], tokens.dtype())?;
    let kern = compile_ext_fn(ctx, "synop_patchify_3d")?;
    let tot = (n * c * t * h * w) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256),
            &[tokens.buffer(), out.buffer()],
            &[n as u64, c as u64, t as u64, h as u64, w as u64, pt as u64, ph as u64, pw as u64, 1u64, dt_code],
        ),
        &ctx.exec_ctx(),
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
    let dt_code = ext_dtype_code(q.dtype())?;
    let out = DenseTensor::allocate(ctx, &[b as i64, h_heads as i64, t as i64, h as i64, w as i64, d as i64], q.dtype())?;
    let kern = compile_ext_fn(ctx, "synop_video_sta_3d_fwd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [bh as u32, (t * h * w).div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            grid,
            &[q.buffer(), k.buffer(), v.buffer(), out.buffer()],
            &[bh as u64, t as u64, h as u64, w as u64, d as u64, wt as u64, wh as u64, ww as u64, scale.to_bits() as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

pub fn cuda_conformer_conv_module(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pw1_w: &DenseTensor,
    dw_w: &DenseTensor,
    pw2_w: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let (b, t, d) = (xd[0], xd[1], xd[2]);
    let k = dw_w.dims()[1];
    let dt_code = ext_dtype_code(x.dtype())?;
    let x_2d = x.reshape(&[(b * t) as i64, d as i64])?;
    let h1 = crate::ops::matmul_ex(ctx, &x_2d, pw1_w, false, true)?;
    let h_dw = DenseTensor::allocate(ctx, &[b as i64, t as i64, d as i64], x.dtype())?;
    let kern = compile_ext_fn(ctx, "synop_conformer_glu_dwconv_silu")?;
    let tot = (b * t * d) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256),
            &[h1.buffer(), dw_w.buffer(), h_dw.buffer()],
            &[b as u64, t as u64, d as u64, k as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    let h_dw2 = h_dw.reshape(&[(b * t) as i64, d as i64])?;
    let y = crate::ops::matmul_ex(ctx, &h_dw2, pw2_w, false, true)?;
    y.reshape(&[b as i64, t as i64, d as i64])
}

pub fn cuda_ctc_loss_gpu(
    ctx: &ComputeContext,
    log_probs: &DenseTensor,
    targets: &DenseTensor,
    input_lengths: &DenseTensor,
    target_lengths: &DenseTensor,
    blank: usize,
) -> ComputeResult<DenseTensor> {
    let ld = log_probs.dims();
    let td = targets.dims();
    let (t_max, b, v, l_max) = (ld[0], ld[1], ld[2], td[1]);
    let out = DenseTensor::allocate(ctx, &[b as i64], ScalarDType::F32)?;
    let kern = compile_ext_fn(ctx, "synop_ctc_loss_fwd")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(b as u32, 256),
            &[log_probs.buffer(), targets.buffer(), input_lengths.buffer(), target_lengths.buffer(), out.buffer()],
            &[t_max as u64, b as u64, v as u64, l_max as u64, blank as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

pub fn cuda_fps_3d(ctx: &ComputeContext, points: &DenseTensor, n_samples: usize) -> ComputeResult<DenseTensor> {
    let pd = points.dims();
    let (b, n) = (pd[0], pd[1]);
    let out = DenseTensor::allocate(ctx, &[b as i64, n_samples as i64], ScalarDType::I32)?;
    let min_d = DenseTensor::allocate(ctx, &[b as i64, n as i64], ScalarDType::F32)?;
    let kern = compile_ext_fn(ctx, "synop_fps_3d")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(b as u32, 256),
            &[points.buffer(), out.buffer(), min_d.buffer()],
            &[b as u64, n as u64, n_samples as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

pub fn cuda_ball_query_3d(
    ctx: &ComputeContext,
    query: &DenseTensor,
    support: &DenseTensor,
    radius: f32,
    max_neighbors: usize,
) -> ComputeResult<DenseTensor> {
    let qd = query.dims();
    let sd = support.dims();
    let (b, n, m) = (qd[0], qd[1], sd[1]);
    let out = DenseTensor::allocate(ctx, &[b as i64, n as i64, max_neighbors as i64], ScalarDType::I32)?;
    let kern = compile_ext_fn(ctx, "synop_ball_query_3d")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [b as u32, n.div_ceil(64) as u32, 1];
    grid.block = [64, 1, 1];
    let r2 = radius * radius;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            grid,
            &[query.buffer(), support.buffer(), out.buffer()],
            &[b as u64, n as u64, m as u64, r2.to_bits() as u64, max_neighbors as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

pub fn cuda_gnn_segment_softmax(
    ctx: &ComputeContext,
    src: &DenseTensor,
    index: &DenseTensor,
    num_segments: usize,
) -> ComputeResult<DenseTensor> {
    let e = src.dims()[0];
    let init_neg = vec![f32::NEG_INFINITY.to_bits() as i32; num_segments];
    let seg_max = DenseTensor::from_slice(ctx, &[num_segments as i64], &init_neg)?;
    let seg_sum = DenseTensor::zeros(ctx, &[num_segments as i64], ScalarDType::F32)?;
    let exp_buf = DenseTensor::allocate(ctx, &[e as i64], ScalarDType::F32)?;
    let out = DenseTensor::allocate(ctx, &[e as i64], ScalarDType::F32)?;

    let k_max = compile_ext_fn(ctx, "synop_seg_max_f32")?;
    let k_sum = compile_ext_fn(ctx, "synop_seg_exp_sum_f32")?;
    let k_div = compile_ext_fn(ctx, "synop_seg_div_f32")?;
    let grid = LaunchGrid::new_1d((e as u64).div_ceil(256) as u32, 256);

    ctx.device().launch(ctx.stream().as_ref(), k_max.as_ref(), &KernelArgs::new(grid, &[src.buffer(), index.buffer(), seg_max.buffer()], &[e as u64, num_segments as u64]), &ctx.exec_ctx())?;
    ctx.device().launch(ctx.stream().as_ref(), k_sum.as_ref(), &KernelArgs::new(grid, &[src.buffer(), index.buffer(), seg_max.buffer(), exp_buf.buffer(), seg_sum.buffer()], &[e as u64, num_segments as u64]), &ctx.exec_ctx())?;
    ctx.device().launch(ctx.stream().as_ref(), k_div.as_ref(), &KernelArgs::new(grid, &[exp_buf.buffer(), index.buffer(), seg_sum.buffer(), out.buffer()], &[e as u64, num_segments as u64]), &ctx.exec_ctx())?;
    Ok(out)
}

/// 2D Fourier Neural Operator (FNO2D) Spectral Convolution via cuFFT 2D (`rfft2` -> mode mul -> `irfft2`).
pub fn cuda_fno2d_spectral_conv(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_re: &DenseTensor,
    w_im: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let wd = w_re.dims();
    let (b, cin, h, w) = (xd[0], xd[1], xd[2], xd[3]);
    let (cout, m1, m2) = (wd[0], wd[2], wd[3]);
    let w_f = w / 2 + 1;

    let x_ft = DenseTensor::allocate(ctx, &[b as i64, cin as i64, h as i64, w_f as i64, 2], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_rfft_2d(ctx, x, &x_ft, b * cin, h, w)?;

    let y_ft = DenseTensor::zeros(ctx, &[b as i64, cout as i64, h as i64, w_f as i64, 2], ScalarDType::F32)?;
    let kern = compile_ext_fn(ctx, "synop_fno2d_spectral_mul")?;
    let tot = (b * cout * m1 * m2) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256),
            &[x_ft.buffer(), w_re.buffer(), w_im.buffer(), y_ft.buffer()],
            &[b as u64, cin as u64, cout as u64, h as u64, w_f as u64, m1 as u64, m2 as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    let out = DenseTensor::allocate(ctx, &[b as i64, cout as i64, h as i64, w as i64], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_irfft_2d(ctx, &y_ft, &out, b * cout, h, w)?;
    Ok(out)
}
