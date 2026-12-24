//! CUDA launchers for 3D PointCloud / GNN / SciML architectures:
//! `knn_3d`, `fps_3d`, `ball_query_3d`, `scatter_add`, `gnn_segment_softmax`, `fno2d_spectral_conv`.

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, LaunchGrid};

use crate::kernels::cuda_common::{compile_cuda_with_common, launch_1d, launch_grid};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const GEO_GRAPH_CUDA_BODY: &str = include_str!("shaders/geo_graph_arch.cu");

fn compile_geo(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &SRC, GEO_GRAPH_CUDA_BODY, entry)
}

pub fn cuda_knn_3d(
    ctx: &ComputeContext,
    query: &DenseTensor,
    support: &DenseTensor,
    k: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    if query.rank() != 3 || support.rank() != 3 || k == 0 || k > 32 {
        return Err(ComputeError::InvalidArgument("knn_3d expects query [B,N,D], support [B,M,D], 1 <= K <= 32"));
    }
    let (b, n, d, m) = (query.dims()[0], query.dims()[1], query.dims()[2], support.dims()[1]);
    let out_idx = DenseTensor::allocate(ctx, &[b as i64, n as i64, k as i64], ScalarDType::I32)?;
    let out_dist = DenseTensor::allocate(ctx, &[b as i64, n as i64, k as i64], ScalarDType::F32)?;
    if m <= 1024 {
        let kern = compile_geo(ctx, "synop_knn_warp_fast")?;
        let mut grid = LaunchGrid::new_1d(1, 1);
        grid.grid = [b as u32, n.div_ceil(4) as u32, 1];
        grid.block = [32, 4, 1];
        launch_grid(
            ctx,
            &kern,
            grid,
            &[query.buffer(), support.buffer(), out_idx.buffer(), out_dist.buffer()],
            &[b as u64, n as u64, m as u64, d as u64, k as u64],
        )?;
        return Ok((out_idx, out_dist));
    }
    let kern = compile_geo(ctx, "synop_knn_nd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [b as u32, n.div_ceil(64) as u32, 1];
    grid.block = [64, 1, 1];
    launch_grid(
        ctx,
        &kern,
        grid,
        &[query.buffer(), support.buffer(), out_idx.buffer(), out_dist.buffer()],
        &[b as u64, n as u64, m as u64, d as u64, k as u64],
    )?;
    Ok((out_idx, out_dist))
}

pub fn cuda_fps_3d(ctx: &ComputeContext, points: &DenseTensor, n_samples: usize) -> ComputeResult<DenseTensor> {
    let (b, n) = (points.dims()[0], points.dims()[1]);
    let out = DenseTensor::allocate(ctx, &[b as i64, n_samples as i64], ScalarDType::I32)?;
    let min_d = DenseTensor::allocate(ctx, &[b as i64, n as i64], ScalarDType::F32)?;
    let kern = compile_geo(ctx, "synop_fps_3d")?;
    launch_grid(
        ctx,
        &kern,
        LaunchGrid::new_1d(b as u32, 256),
        &[points.buffer(), out.buffer(), min_d.buffer()],
        &[b as u64, n as u64, n_samples as u64],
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
    let (b, n, m) = (query.dims()[0], query.dims()[1], support.dims()[1]);
    let out = DenseTensor::allocate(ctx, &[b as i64, n as i64, max_neighbors as i64], ScalarDType::I32)?;
    let kern = compile_geo(ctx, "synop_ball_query_3d")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [b as u32, n.div_ceil(64) as u32, 1];
    grid.block = [64, 1, 1];
    launch_grid(
        ctx,
        &kern,
        grid,
        &[query.buffer(), support.buffer(), out.buffer()],
        &[b as u64, n as u64, m as u64, (radius * radius).to_bits() as u64, max_neighbors as u64],
    )?;
    Ok(out)
}

pub fn cuda_scatter_add(
    ctx: &ComputeContext,
    src: &DenseTensor,
    index: &DenseTensor,
    dim_size: usize,
) -> ComputeResult<DenseTensor> {
    if src.rank() != 2 || index.rank() != 1 {
        return Err(ComputeError::InvalidArgument("scatter_add expects src [E, D] and index [E]"));
    }
    let (e, d) = (src.dims()[0], src.dims()[1]);
    let out = DenseTensor::zeros(ctx, &[dim_size as i64, d as i64], ScalarDType::F32)?;
    let kern = compile_geo(ctx, "synop_scatter_add_f32")?;
    launch_1d(
        ctx,
        &kern,
        (e * d) as u64,
        256,
        &[src.buffer(), index.buffer(), out.buffer()],
        &[e as u64, d as u64, dim_size as u64],
    )?;
    Ok(out)
}

/// Resource-optimized GNN Segment Softmax: writes `exp` directly into `out` and normalizes in-place.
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
    let out = DenseTensor::allocate(ctx, &[e as i64], ScalarDType::F32)?;

    let k_max = compile_geo(ctx, "synop_seg_max_f32")?;
    let k_sum = compile_geo(ctx, "synop_seg_exp_sum_f32")?;
    let k_div = compile_geo(ctx, "synop_seg_div_inplace_f32")?;
    let sc = [e as u64, num_segments as u64];

    launch_1d(ctx, &k_max, e as u64, 256, &[src.buffer(), index.buffer(), seg_max.buffer()], &sc)?;
    launch_1d(ctx, &k_sum, e as u64, 256, &[src.buffer(), index.buffer(), seg_max.buffer(), out.buffer(), seg_sum.buffer()], &sc)?;
    launch_1d(ctx, &k_div, e as u64, 256, &[out.buffer(), index.buffer(), seg_sum.buffer()], &sc)?;
    Ok(out)
}

/// 2D FNO Spectral Convolution via ping-pong 2D cuFFT (`rfft2` -> mode mul -> `irfft2`).
pub fn cuda_fno2d_spectral_conv(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_re: &DenseTensor,
    w_im: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let (b, cin, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let (cout, m1, m2) = (w_re.dims()[0], w_re.dims()[2], w_re.dims()[3]);
    let w_f = w / 2 + 1;

    let x_ft = DenseTensor::allocate(ctx, &[b as i64, cin as i64, h as i64, w_f as i64, 2], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_rfft_2d(ctx, x, &x_ft, b * cin, h, w)?;

    let y_ft = DenseTensor::zeros(ctx, &[b as i64, cout as i64, h as i64, w_f as i64, 2], ScalarDType::F32)?;
    let kern = compile_geo(ctx, "synop_fno2d_spectral_mul")?;
    launch_1d(
        ctx,
        &kern,
        (b * cout * m1 * m2) as u64,
        256,
        &[x_ft.buffer(), w_re.buffer(), w_im.buffer(), y_ft.buffer()],
        &[b as u64, cin as u64, cout as u64, h as u64, w_f as u64, m1 as u64, m2 as u64],
    )?;
    drop(x_ft);

    let out = DenseTensor::allocate(ctx, &[b as i64, cout as i64, h as i64, w as i64], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_irfft_2d(ctx, &y_ft, &out, b * cout, h, w)?;
    Ok(out)
}

pub fn cuda_gnn_segment_softmax_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    softmax_out: &DenseTensor,
    index: &DenseTensor,
    num_segments: usize,
) -> ComputeResult<DenseTensor> {
    let e = grad_out.dims()[0];
    let seg_dot = DenseTensor::zeros(ctx, &[num_segments as i64], ScalarDType::F32)?;
    let d_src = DenseTensor::allocate(ctx, &[e as i64], ScalarDType::F32)?;
    let k_dot = compile_geo(ctx, "synop_seg_sm_bwd_dot_f32")?;
    let k_out = compile_geo(ctx, "synop_seg_sm_bwd_out_f32")?;
    let sc = [e as u64, num_segments as u64];
    launch_1d(ctx, &k_dot, e as u64, 256, &[grad_out.buffer(), softmax_out.buffer(), index.buffer(), seg_dot.buffer()], &sc)?;
    launch_1d(ctx, &k_out, e as u64, 256, &[grad_out.buffer(), softmax_out.buffer(), index.buffer(), seg_dot.buffer(), d_src.buffer()], &sc)?;
    Ok(d_src)
}

pub fn cuda_fno2d_spectral_conv_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    w_re: &DenseTensor,
    w_im: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    let (b, cin, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let (cout, m1, m2) = (w_re.dims()[0], w_re.dims()[2], w_re.dims()[3]);
    let w_f = w / 2 + 1;

    let x_ft = DenseTensor::allocate(ctx, &[b as i64, cin as i64, h as i64, w_f as i64, 2], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_rfft_2d(ctx, x, &x_ft, b * cin, h, w)?;

    let g_ft = DenseTensor::allocate(ctx, &[b as i64, cout as i64, h as i64, w_f as i64, 2], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_rfft_2d(ctx, grad_out, &g_ft, b * cout, h, w)?;

    let dx_ft = DenseTensor::zeros(ctx, &[b as i64, cin as i64, h as i64, w_f as i64, 2], ScalarDType::F32)?;
    let k_dx = compile_geo(ctx, "synop_fno2d_bwd_dx_ft")?;
    launch_1d(
        ctx,
        &k_dx,
        (b * cin * m1 * m2) as u64,
        256,
        &[g_ft.buffer(), w_re.buffer(), w_im.buffer(), dx_ft.buffer()],
        &[b as u64, cin as u64, cout as u64, h as u64, w_f as u64, m1 as u64, m2 as u64],
    )?;

    let dx = DenseTensor::allocate(ctx, &[b as i64, cin as i64, h as i64, w as i64], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_irfft_2d(ctx, &dx_ft, &dx, b * cin, h, w)?;

    let dw_re = DenseTensor::allocate(ctx, &[cout as i64, cin as i64, m1 as i64, m2 as i64], ScalarDType::F32)?;
    let dw_im = DenseTensor::allocate(ctx, &[cout as i64, cin as i64, m1 as i64, m2 as i64], ScalarDType::F32)?;
    let k_dw = compile_geo(ctx, "synop_fno2d_bwd_dw")?;
    launch_1d(
        ctx,
        &k_dw,
        (cout * cin * m1 * m2) as u64,
        256,
        &[x_ft.buffer(), g_ft.buffer(), dw_re.buffer(), dw_im.buffer()],
        &[b as u64, cin as u64, cout as u64, h as u64, w as u64, w_f as u64, m1 as u64, m2 as u64],
    )?;
    Ok((dx, dw_re, dw_im))
}
