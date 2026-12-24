//! Clean cuFFT-delegated CUDA FFT launchers (`libcufft.so.11` via `ctx.cuda_fft()`).
//!
//! Replaces 595 lines of hand-rolled Cooley-Tukey / Stockham / DFT kernels with NVIDIA's
//! official `cuFFT` service + minimal coalesced pack/unpack/transpose helpers.

use std::sync::Arc;

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const FFT_HELPER_CUDA_SRC: &str = r#"
extern "C" {

__global__ void synop_fft_pack_r2c(const float* __restrict__ src, float2* __restrict__ dst, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = make_float2(src[i], 0.0f);
}

__global__ void synop_fft_slice_rfft(
    const float2* __restrict__ full,
    float2* __restrict__ out,
    unsigned long long batch,
    unsigned long long n,
    unsigned long long freq_n
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * freq_n) return;
    unsigned long long b = idx / freq_n;
    unsigned long long k = idx - b * freq_n;
    out[idx] = full[b * n + k];
}

__global__ void synop_fft_hermitian_expand(
    const float2* __restrict__ half_spec,
    float2* __restrict__ full,
    unsigned long long batch,
    unsigned long long n,
    unsigned long long freq_n
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * n) return;
    unsigned long long b = idx / n;
    unsigned long long k = idx - b * n;
    if (k < freq_n) {
        full[idx] = half_spec[b * freq_n + k];
    } else {
        float2 v = half_spec[b * freq_n + (n - k)];
        full[idx] = make_float2(v.x, -v.y);
    }
}

__global__ void synop_fft_scale_inplace_f32(
    float* __restrict__ data,
    unsigned long long total,
    unsigned long long scale_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * 256ULL + (unsigned long long)threadIdx.x;
    if (i < total) {
        data[i] *= __uint_as_float((unsigned int)scale_bits);
    }
}

__global__ void synop_fft_unpack_c2r_scale(
    const float2* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long n,
    unsigned long long scale_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i].x * __uint_as_float((unsigned int)scale_bits);
}

__global__ void synop_fft_scale_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long n,
    unsigned long long scale_bits
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * __uint_as_float((unsigned int)scale_bits);
}

__global__ void synop_fft_transpose_c64_hw(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch,
    unsigned long long h,
    unsigned long long w
) {
    __shared__ float2 tile[32][33];
    unsigned long long b = blockIdx.z;
    if (b >= batch) return;
    unsigned long long x = (unsigned long long)blockIdx.x * 32ULL + threadIdx.x;
    unsigned long long y = (unsigned long long)blockIdx.y * 32ULL + threadIdx.y;
    const float2* s_b = src + b * h * w;
    float2* d_b = dst + b * h * w;
    if (x < w && y < h) tile[threadIdx.y][threadIdx.x] = s_b[y * w + x];
    __syncthreads();
    unsigned long long ox = (unsigned long long)blockIdx.y * 32ULL + threadIdx.x;
    unsigned long long oy = (unsigned long long)blockIdx.x * 32ULL + threadIdx.y;
    if (ox < h && oy < w) d_b[oy * h + ox] = tile[threadIdx.x][threadIdx.y];
}

__global__ void synop_fft_rfft_bwd_weight(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch,
    unsigned long long freq_n,
    unsigned long long full_n,
    unsigned long long interior_bits,
    unsigned long long global_bits
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * freq_n) return;
    unsigned long long k = idx % freq_n;
    float interior = __uint_as_float((unsigned int)interior_bits);
    float gscale = __uint_as_float((unsigned int)global_bits);
    bool is_nyq = ((full_n & 1ULL) == 0ULL) && (k == freq_n - 1ULL);
    float w = (k == 0ULL || is_nyq) ? gscale : (interior * gscale);
    float2 v = src[idx];
    dst[idx] = make_float2(v.x * w, v.y * w);
}

}
"#;

fn compile_fft_helper(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(entry, entry, KernelSpec::FMT_CUDA_NVRTC_SRC, FFT_HELPER_CUDA_SRC.as_bytes())
}

fn require_cufft(ctx: &ComputeContext) -> ComputeResult<&Arc<synop_hal::CudaFftService>> {
    ctx.cuda_fft().ok_or(ComputeError::InvalidArgument(
        "cuda_fft: libcufft.so.11 unavailable on this CUDA context",
    ))
}

pub fn cuda_fft_1d_c64(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    batch: usize,
    n: usize,
    inverse: bool,
) -> ComputeResult<()> {
    if batch == 0 || n == 0 {
        return Ok(());
    }
    let fft = require_cufft(ctx)?;
    fft.exec_c2c_1d(ctx.stream().as_ref(), n, batch, inverse, src.buffer(), dst.buffer())?;
    if inverse {
        cuda_fft_scale(ctx, dst, dst, 1.0 / (n as f32))?;
    }
    Ok(())
}

pub fn cuda_rfft_1d(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    batch: usize,
    n: usize,
) -> ComputeResult<()> {
    if batch == 0 || n == 0 {
        return Ok(());
    }
    let fft = require_cufft(ctx)?;
    // Fast zero-scratch native R2C cuFFT path (1 kernel launch, 0 intermediate VRAM)
    if fft.exec_r2c_1d(ctx.stream().as_ref(), n, batch, src.buffer(), dst.buffer()).is_ok() {
        return Ok(());
    }
    let total = batch * n;
    let freq_n = n / 2 + 1;
    let c_in = DenseTensor::allocate(ctx, &[(total * 2) as i64], ScalarDType::F32)?;
    let c_out = DenseTensor::allocate(ctx, &[(total * 2) as i64], ScalarDType::F32)?;

    let k_pack = compile_fft_helper(ctx, "synop_fft_pack_r2c")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_pack.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &[src.buffer(), c_in.buffer()], &[total as u64]),
        &ctx.exec_ctx(),
    )?;

    fft.exec_c2c_1d(ctx.stream().as_ref(), n, batch, false, c_in.buffer(), c_out.buffer())?;

    let k_slice = compile_fft_helper(ctx, "synop_fft_slice_rfft")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_slice.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((batch * freq_n).div_ceil(256) as u32, 256),
            &[c_out.buffer(), dst.buffer()],
            &[batch as u64, n as u64, freq_n as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_irfft_1d(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    batch: usize,
    full_n: usize,
) -> ComputeResult<()> {
    if batch == 0 || full_n == 0 {
        return Ok(());
    }
    let fft = require_cufft(ctx)?;
    let freq_n = full_n / 2 + 1;
    let total = batch * full_n;
    // Fast zero-scratch native C2R cuFFT path (eliminates 4x C2C scratch buffers!)
    if fft.exec_c2r_1d(ctx.stream().as_ref(), full_n, batch, src.buffer(), dst.buffer()).is_ok() {
        let k_sc = compile_fft_helper(ctx, "synop_fft_scale_inplace_f32")?;
        let inv_n = 1.0f32 / (full_n as f32);
        ctx.device().launch(
            ctx.stream().as_ref(),
            k_sc.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &[dst.buffer()],
                &[total as u64, inv_n.to_bits() as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    let c_in = DenseTensor::allocate(ctx, &[(total * 2) as i64], ScalarDType::F32)?;
    let c_out = DenseTensor::allocate(ctx, &[(total * 2) as i64], ScalarDType::F32)?;

    let k_exp = compile_fft_helper(ctx, "synop_fft_hermitian_expand")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_exp.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
            &[src.buffer(), c_in.buffer()],
            &[batch as u64, full_n as u64, freq_n as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    fft.exec_c2c_1d(ctx.stream().as_ref(), full_n, batch, true, c_in.buffer(), c_out.buffer())?;

    let k_unpack = compile_fft_helper(ctx, "synop_fft_unpack_c2r_scale")?;
    let inv_n = 1.0f32 / (full_n as f32);
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_unpack.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
            &[c_out.buffer(), dst.buffer()],
            &[total as u64, inv_n.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_transpose_c64_hw(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    batch: usize,
    h: usize,
    w: usize,
) -> ComputeResult<()> {
    if batch == 0 || h == 0 || w == 0 {
        return Ok(());
    }
    let k = compile_fft_helper(ctx, "synop_fft_transpose_c64_hw")?;
    let grid = LaunchGrid::new_3d([w.div_ceil(32) as u32, h.div_ceil(32) as u32, batch as u32], [32, 32, 1], 0);
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(grid, &[src.buffer(), dst.buffer()], &[batch as u64, h as u64, w as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_fft_scale(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    scale: f32,
) -> ComputeResult<()> {
    let n = src.numel();
    if n == 0 {
        return Ok(());
    }
    let k = compile_fft_helper(ctx, "synop_fft_scale_f32")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
            &[src.buffer(), dst.buffer()],
            &[n as u64, scale.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_rfft_bwd_weight(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    batch: usize,
    freq_n: usize,
    full_n: usize,
    interior_scale: f32,
    global_scale: f32,
) -> ComputeResult<()> {
    let total = batch * freq_n;
    if total == 0 {
        return Ok(());
    }
    let k = compile_fft_helper(ctx, "synop_fft_rfft_bwd_weight")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
            &[src.buffer(), dst.buffer()],
            &[
                batch as u64,
                freq_n as u64,
                full_n as u64,
                interior_scale.to_bits() as u64,
                global_scale.to_bits() as u64,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

/// 2D Real-to-Complex FFT (`rfft2`) via cuFFT 1D RFFT + C2C + shared-memory transpose.
/// Uses 2 ping-pong buffers (33% less peak VRAM than 3 separate intermediates).
/// `src`: `[batch, h, w]` (F32), `dst`: `[batch, h, w/2+1, 2]` (F32 interleaved complex).
pub fn cuda_rfft_2d(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    batch: usize,
    h: usize,
    w: usize,
) -> ComputeResult<()> {
    if batch == 0 || h == 0 || w == 0 {
        return Ok(());
    }
    let w_f = w / 2 + 1;
    let buf_a = DenseTensor::allocate(ctx, &[batch as i64, h as i64, w_f as i64, 2], ScalarDType::F32)?;
    let buf_b = DenseTensor::allocate(ctx, &[batch as i64, w_f as i64, h as i64, 2], ScalarDType::F32)?;
    cuda_rfft_1d(ctx, src, &buf_a, batch * h, w)?;
    cuda_transpose_c64_hw(ctx, &buf_a, &buf_b, batch, h, w_f)?;
    cuda_fft_1d_c64(ctx, &buf_b, &buf_a, batch * w_f, h, false)?;
    cuda_transpose_c64_hw(ctx, &buf_a, dst, batch, w_f, h)?;
    Ok(())
}

/// 2D Complex-to-Real Inverse FFT (`irfft2`) via cuFFT 1D IFFT + IRFFT + shared-memory transpose.
/// Uses 2 ping-pong buffers (33% less peak VRAM than 3 separate intermediates).
/// `src`: `[batch, h, w/2+1, 2]` (F32), `dst`: `[batch, h, w]` (F32).
pub fn cuda_irfft_2d(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    batch: usize,
    h: usize,
    w: usize,
) -> ComputeResult<()> {
    if batch == 0 || h == 0 || w == 0 {
        return Ok(());
    }
    let w_f = w / 2 + 1;
    let buf_a = DenseTensor::allocate(ctx, &[batch as i64, w_f as i64, h as i64, 2], ScalarDType::F32)?;
    let buf_b = DenseTensor::allocate(ctx, &[batch as i64, h as i64, w_f as i64, 2], ScalarDType::F32)?;
    cuda_transpose_c64_hw(ctx, src, &buf_a, batch, h, w_f)?;
    cuda_fft_1d_c64(ctx, &buf_a, &buf_b, batch * w_f, h, true)?;
    cuda_transpose_c64_hw(ctx, &buf_b, &buf_a, batch, w_f, h)?;
    cuda_irfft_1d(ctx, &buf_a, dst, batch * h, w)?;
    Ok(())
}
