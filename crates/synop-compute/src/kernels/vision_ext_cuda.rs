//! Priority 3A CUDA NVRTC Kernels for Vision Extensions (`interpolate_2d`, `pad_2d`, `grouped_dropout`).

use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda::cuda_zero_f32;
use crate::kernels::vision_ext_cpu::{InterpolateMode, PadMode};
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const CUDA_VISION_EXT_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float v_bilin_coord(unsigned long long o, unsigned long long in_s, unsigned long long out_s, unsigned long long align) {
    if (align) {
        if (out_s <= 1ULL) return 0.0f;
        return (float)o * (float)(in_s - 1ULL) / (float)(out_s - 1ULL);
    } else {
        float sc = (float)in_s / (float)out_s;
        float v = ((float)o + 0.5f) * sc - 0.5f;
        return fminf(fmaxf(v, 0.0f), (float)(in_s - 1ULL));
    }
}

__global__ void synop_v_interp2d_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long nc, unsigned long long ih, unsigned long long iw,
    unsigned long long oh, unsigned long long ow,
    unsigned long long mode, unsigned long long align
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * oh * ow) return;
    unsigned long long ox = idx % ow;
    unsigned long long oy = (idx / ow) % oh;
    unsigned long long c = idx / (oh * ow);
    unsigned long long in_b = c * ih * iw;
    if (mode == 0ULL) {
        unsigned long long sy = (oy * ih) / oh; if (sy >= ih) sy = ih - 1ULL;
        unsigned long long sx = (ox * iw) / ow; if (sx >= iw) sx = iw - 1ULL;
        out[idx] = x[in_b + sy * iw + sx];
    } else {
        float fy = v_bilin_coord(oy, ih, oh, align);
        float fx = v_bilin_coord(ox, iw, ow, align);
        unsigned long long y0 = (unsigned long long)floorf(fy); if (y0 >= ih) y0 = ih - 1ULL;
        unsigned long long y1 = (y0 + 1ULL < ih) ? (y0 + 1ULL) : (ih - 1ULL);
        unsigned long long x0 = (unsigned long long)floorf(fx); if (x0 >= iw) x0 = iw - 1ULL;
        unsigned long long x1 = (x0 + 1ULL < iw) ? (x0 + 1ULL) : (iw - 1ULL);
        float wy = fy - (float)y0;
        float wx = fx - (float)x0;
        float v00 = x[in_b + y0 * iw + x0];
        float v01 = x[in_b + y0 * iw + x1];
        float v10 = x[in_b + y1 * iw + x0];
        float v11 = x[in_b + y1 * iw + x1];
        float top = v00 * (1.0f - wx) + v01 * wx;
        float bot = v10 * (1.0f - wx) + v11 * wx;
        out[idx] = top * (1.0f - wy) + bot * wy;
    }
}

__global__ void synop_v_interp2d_bwd(
    const float* __restrict__ dy,
    float* __restrict__ dx,
    unsigned long long nc, unsigned long long ih, unsigned long long iw,
    unsigned long long oh, unsigned long long ow,
    unsigned long long mode, unsigned long long align
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * oh * ow) return;
    unsigned long long ox = idx % ow;
    unsigned long long oy = (idx / ow) % oh;
    unsigned long long c = idx / (oh * ow);
    unsigned long long in_b = c * ih * iw;
    float g = dy[idx];
    if (mode == 0ULL) {
        unsigned long long sy = (oy * ih) / oh; if (sy >= ih) sy = ih - 1ULL;
        unsigned long long sx = (ox * iw) / ow; if (sx >= iw) sx = iw - 1ULL;
        atomicAdd(&dx[in_b + sy * iw + sx], g);
    } else {
        float fy = v_bilin_coord(oy, ih, oh, align);
        float fx = v_bilin_coord(ox, iw, ow, align);
        unsigned long long y0 = (unsigned long long)floorf(fy); if (y0 >= ih) y0 = ih - 1ULL;
        unsigned long long y1 = (y0 + 1ULL < ih) ? (y0 + 1ULL) : (ih - 1ULL);
        unsigned long long x0 = (unsigned long long)floorf(fx); if (x0 >= iw) x0 = iw - 1ULL;
        unsigned long long x1 = (x0 + 1ULL < iw) ? (x0 + 1ULL) : (iw - 1ULL);
        float wy = fy - (float)y0;
        float wx = fx - (float)x0;
        atomicAdd(&dx[in_b + y0 * iw + x0], g * (1.0f - wy) * (1.0f - wx));
        atomicAdd(&dx[in_b + y0 * iw + x1], g * (1.0f - wy) * wx);
        atomicAdd(&dx[in_b + y1 * iw + x0], g * wy * (1.0f - wx));
        atomicAdd(&dx[in_b + y1 * iw + x1], g * wy * wx);
    }
}

__device__ __forceinline__ int v_map_pad(int c, int size, unsigned long long mode) {
    if (c >= 0 && c < size) return c;
    if (mode == 0ULL) return -1;
    if (mode == 2ULL) return (c < 0) ? 0 : (size - 1);
    if (size <= 1) return 0;
    int r = c;
    while (r < 0 || r >= size) {
        if (r < 0) r = -r;
        if (r >= size) r = 2 * (size - 1) - r;
    }
    return r;
}

__global__ void synop_v_pad2d_fwd(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long nc, unsigned long long ih, unsigned long long iw,
    unsigned long long oh, unsigned long long ow,
    unsigned long long pad_l, unsigned long long pad_t, unsigned long long mode
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * oh * ow) return;
    unsigned long long ox = idx % ow;
    unsigned long long oy = (idx / ow) % oh;
    unsigned long long c = idx / (oh * ow);
    int sy = v_map_pad((int)oy - (int)pad_t, (int)ih, mode);
    int sx = v_map_pad((int)ox - (int)pad_l, (int)iw, mode);
    out[idx] = (sy >= 0 && sx >= 0) ? x[c * ih * iw + (unsigned long long)sy * iw + (unsigned long long)sx] : 0.0f;
}

__global__ void synop_v_pad2d_bwd(
    const float* __restrict__ dy,
    float* __restrict__ dx,
    unsigned long long nc, unsigned long long ih, unsigned long long iw,
    unsigned long long oh, unsigned long long ow,
    unsigned long long pad_l, unsigned long long pad_t, unsigned long long mode
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * oh * ow) return;
    unsigned long long ox = idx % ow;
    unsigned long long oy = (idx / ow) % oh;
    unsigned long long c = idx / (oh * ow);
    int sy = v_map_pad((int)oy - (int)pad_t, (int)ih, mode);
    int sx = v_map_pad((int)ox - (int)pad_l, (int)iw, mode);
    if (sy >= 0 && sx >= 0) {
        atomicAdd(&dx[c * ih * iw + (unsigned long long)sy * iw + (unsigned long long)sx], dy[idx]);
    }
}

__device__ __forceinline__ float v_philox_u01(unsigned long long g, unsigned long long seed) {
    unsigned int k0 = (unsigned int)(seed & 0xFFFFFFFFULL);
    unsigned int k1 = (unsigned int)(seed >> 32);
    unsigned long long blk = g >> 2;
    unsigned int c0 = (unsigned int)(blk & 0xFFFFFFFFULL);
    unsigned int c1 = (unsigned int)(blk >> 32);
    unsigned int c2 = 0xD20B5DA7u;
    unsigned int c3 = 0u;
    const unsigned int M0 = 0xD2511F53u;
    const unsigned int M1 = 0xCD9E8D57u;
    const unsigned int W0 = 0x9E3779B9u;
    const unsigned int W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        unsigned long long p0 = (unsigned long long)M0 * (unsigned long long)c0;
        unsigned long long p1 = (unsigned long long)M1 * (unsigned long long)c2;
        unsigned int hi0 = (unsigned int)(p0 >> 32), lo0 = (unsigned int)p0;
        unsigned int hi1 = (unsigned int)(p1 >> 32), lo1 = (unsigned int)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    unsigned int lane = (unsigned int)(g & 3ULL);
    unsigned int word = (lane == 0u) ? c0 : ((lane == 1u) ? c1 : ((lane == 2u) ? c2 : c3));
    return (float)(word >> 8) * (1.0f / 16777216.0f);
}

__global__ void synop_v_grouped_dropout(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long n, unsigned long long group_size,
    unsigned long long p_bits, unsigned long long seed
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float p = __uint_as_float((unsigned int)p_bits);
    float scale = (p < 1.0f) ? (1.0f / (1.0f - p)) : 0.0f;
    unsigned long long g = i / group_size;
    float u = v_philox_u01(g, seed);
    out[i] = (u >= p) ? (x[i] * scale) : 0.0f;
}

} // extern "C"
"#;

fn compile_v_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_kernel(entry, |dev| {
        let spec = KernelSpec::new(
            entry,
            entry,
            DeviceKind::CUDA,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            CUDA_VISION_EXT_SRC.as_bytes(),
        );
        dev.compile_kernel(&spec)
    })
}

pub fn cuda_interpolate_2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    mode: InterpolateMode,
    align_corners: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let nc = xd[0] * xd[1];
    let k = compile_v_fn(ctx, "synop_v_interp2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
            &bufs,
            &[nc as u64, xd[2] as u64, xd[3] as u64, od[2] as u64, od[3] as u64, mode as u64, align_corners as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_interpolate_2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    mode: InterpolateMode,
    align_corners: bool,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, dx)?;
    let xd = dx.dims();
    let od = dy.dims();
    let nc = xd[0] * xd[1];
    let k = compile_v_fn(ctx, "synop_v_interp2d_bwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(dy.numel().div_ceil(256) as u32, 256),
            &bufs,
            &[nc as u64, xd[2] as u64, xd[3] as u64, od[2] as u64, od[3] as u64, mode as u64, align_corners as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_pad_2d_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pad: [usize; 4],
    mode: PadMode,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let od = out.dims();
    let nc = xd[0] * xd[1];
    let k = compile_v_fn(ctx, "synop_v_pad2d_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
            &bufs,
            &[nc as u64, xd[2] as u64, xd[3] as u64, od[2] as u64, od[3] as u64, pad[0] as u64, pad[2] as u64, mode as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_pad_2d_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    pad: [usize; 4],
    mode: PadMode,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, dx)?;
    let xd = dx.dims();
    let od = dy.dims();
    let nc = xd[0] * xd[1];
    let k = compile_v_fn(ctx, "synop_v_pad2d_bwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(dy.numel().div_ceil(256) as u32, 256),
            &bufs,
            &[nc as u64, xd[2] as u64, xd[3] as u64, od[2] as u64, od[3] as u64, pad[0] as u64, pad[2] as u64, mode as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_grouped_dropout_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    group_size: usize,
    p: f32,
    seed: u64,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = x.numel();
    let k = compile_v_fn(ctx, "synop_v_grouped_dropout")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &bufs,
            &[n as u64, group_size as u64, p.to_bits() as u64, seed],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
