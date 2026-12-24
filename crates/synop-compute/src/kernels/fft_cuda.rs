//! GPU-native CUDA NVRTC FFT kernels:
//! - Single-launch shared-memory Radix-2 Cooley-Tukey (`N <= 4096`, power-of-2) for `fft`, `ifft`, `rfft`, `irfft`
//! - Multi-stage global Stockham Radix-2 (`N > 4096`, power-of-2)
//! - Direct GPU DFT fallback for arbitrary non-power-of-2 `N`
//! - Complex `[B, H, W, 2]` transpose kernel for 100% GPU-native 2D FFT (`fft2`, `ifft2`, `rfft2`, `irfft2`).

use std::sync::Arc;

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const FFT_CUDA_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ unsigned int bit_reverse_u32(unsigned int x, int log2n) {
    unsigned int r = __brev(x);
    return r >> (32 - log2n);
}

// 1. Single-launch Shared-Memory Radix-2 FFT / IFFT (power-of-2 N <= 4096)
//    input/output: float2[batch * N], dynamic SMEM = N * sizeof(float2)
__global__ void synop_fft_smem_radix2_f32(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch_u,
    unsigned long long n_u,
    unsigned long long log2n_u,
    unsigned long long inverse_u
) {
    extern __shared__ float2 sm[];
    unsigned int b = blockIdx.x;
    if (b >= (unsigned int)batch_u) return;
    unsigned int n = (unsigned int)n_u;
    int log2n = (int)log2n_u;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const float2* row_in = src + (unsigned long long)b * (unsigned long long)n;
    float2* row_out = dst + (unsigned long long)b * (unsigned long long)n;

    for (unsigned int i = (unsigned int)tid; i < n; i += (unsigned int)bdim) {
        unsigned int rev = bit_reverse_u32(i, log2n);
        sm[rev] = row_in[i];
    }
    __syncthreads();

    float sign = inverse_u ? 1.0f : -1.0f;
    unsigned int half_n = n >> 1;
    for (int s = 0; s < log2n; ++s) {
        unsigned int m = 1U << (s + 1);
        unsigned int half_m = 1U << s;
        float theta_step = sign * 6.2831853071795864769f / (float)m;
        for (unsigned int idx = (unsigned int)tid; idx < half_n; idx += (unsigned int)bdim) {
            unsigned int grp = idx >> s;
            unsigned int j = idx & (half_m - 1U);
            unsigned int i0 = grp * m + j;
            unsigned int i1 = i0 + half_m;
            float angle = theta_step * (float)j;
            float s_a, c_a;
            __sincosf(angle, &s_a, &c_a);
            float2 u = sm[i0];
            float2 v = sm[i1];
            float2 t = make_float2(v.x * c_a - v.y * s_a, v.x * s_a + v.y * c_a);
            sm[i0] = make_float2(u.x + t.x, u.y + t.y);
            sm[i1] = make_float2(u.x - t.x, u.y - t.y);
        }
        __syncthreads();
    }

    float scale = inverse_u ? (1.0f / (float)n) : 1.0f;
    for (unsigned int i = (unsigned int)tid; i < n; i += (unsigned int)bdim) {
        float2 v = sm[i];
        row_out[i] = make_float2(v.x * scale, v.y * scale);
    }
}

// 2. Single-launch Shared-Memory RFFT (real[batch, N] -> complex[batch, N/2 + 1])
__global__ void synop_rfft_smem_radix2_f32(
    const float* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch_u,
    unsigned long long n_u,
    unsigned long long log2n_u
) {
    extern __shared__ float2 sm[];
    unsigned int b = blockIdx.x;
    if (b >= (unsigned int)batch_u) return;
    unsigned int n = (unsigned int)n_u;
    int log2n = (int)log2n_u;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const float* row_in = src + (unsigned long long)b * (unsigned long long)n;
    unsigned int out_n = (n >> 1) + 1U;
    float2* row_out = dst + (unsigned long long)b * (unsigned long long)out_n;

    for (unsigned int i = (unsigned int)tid; i < n; i += (unsigned int)bdim) {
        unsigned int rev = bit_reverse_u32(i, log2n);
        sm[rev] = make_float2(row_in[i], 0.0f);
    }
    __syncthreads();

    unsigned int half_n = n >> 1;
    for (int s = 0; s < log2n; ++s) {
        unsigned int m = 1U << (s + 1);
        unsigned int half_m = 1U << s;
        float theta_step = -6.2831853071795864769f / (float)m;
        for (unsigned int idx = (unsigned int)tid; idx < half_n; idx += (unsigned int)bdim) {
            unsigned int grp = idx >> s;
            unsigned int j = idx & (half_m - 1U);
            unsigned int i0 = grp * m + j;
            unsigned int i1 = i0 + half_m;
            float s_a, c_a;
            __sincosf(theta_step * (float)j, &s_a, &c_a);
            float2 u = sm[i0];
            float2 v = sm[i1];
            float2 t = make_float2(v.x * c_a - v.y * s_a, v.x * s_a + v.y * c_a);
            sm[i0] = make_float2(u.x + t.x, u.y + t.y);
            sm[i1] = make_float2(u.x - t.x, u.y - t.y);
        }
        __syncthreads();
    }

    for (unsigned int i = (unsigned int)tid; i < out_n; i += (unsigned int)bdim) {
        row_out[i] = sm[i];
    }
}

// 3. Single-launch Shared-Memory IRFFT (complex[batch, N/2 + 1] -> real[batch, N])
__global__ void synop_irfft_smem_radix2_f32(
    const float2* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long batch_u,
    unsigned long long n_u,
    unsigned long long log2n_u
) {
    extern __shared__ float2 sm[];
    unsigned int b = blockIdx.x;
    if (b >= (unsigned int)batch_u) return;
    unsigned int n = (unsigned int)n_u;
    unsigned int in_n = (n >> 1) + 1U;
    int log2n = (int)log2n_u;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const float2* row_in = src + (unsigned long long)b * (unsigned long long)in_n;
    float* row_out = dst + (unsigned long long)b * (unsigned long long)n;

    for (unsigned int i = (unsigned int)tid; i < n; i += (unsigned int)bdim) {
        float2 val;
        if (i < in_n) {
            val = row_in[i];
        } else {
            float2 c = row_in[n - i];
            val = make_float2(c.x, -c.y);
        }
        unsigned int rev = bit_reverse_u32(i, log2n);
        sm[rev] = val;
    }
    __syncthreads();

    unsigned int half_n = n >> 1;
    for (int s = 0; s < log2n; ++s) {
        unsigned int m = 1U << (s + 1);
        unsigned int half_m = 1U << s;
        float theta_step = 6.2831853071795864769f / (float)m;
        for (unsigned int idx = (unsigned int)tid; idx < half_n; idx += (unsigned int)bdim) {
            unsigned int grp = idx >> s;
            unsigned int j = idx & (half_m - 1U);
            unsigned int i0 = grp * m + j;
            unsigned int i1 = i0 + half_m;
            float s_a, c_a;
            __sincosf(theta_step * (float)j, &s_a, &c_a);
            float2 u = sm[i0];
            float2 v = sm[i1];
            float2 t = make_float2(v.x * c_a - v.y * s_a, v.x * s_a + v.y * c_a);
            sm[i0] = make_float2(u.x + t.x, u.y + t.y);
            sm[i1] = make_float2(u.x - t.x, u.y - t.y);
        }
        __syncthreads();
    }

    float scale = 1.0f / (float)n;
    for (unsigned int i = (unsigned int)tid; i < n; i += (unsigned int)bdim) {
        row_out[i] = sm[i].x * scale;
    }
}

// 4. Global Stockham Radix-2 single stage (for large power-of-2 N > 4096)
__global__ void synop_fft_stockham_stage_f32(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch_u,
    unsigned long long n_u,
    unsigned long long half_m_u,
    unsigned long long inverse_u
) {
    unsigned int n = (unsigned int)n_u;
    unsigned int half_n = n >> 1;
    unsigned int total = (unsigned int)batch_u * half_n;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned int b = gid / half_n;
    unsigned int idx = gid - b * half_n;
    unsigned int half_m = (unsigned int)half_m_u;
    unsigned int j = idx & (half_m - 1U);
    unsigned int k = idx / half_m;

    const float2* row_in = src + (unsigned long long)b * (unsigned long long)n;
    float2* row_out = dst + (unsigned long long)b * (unsigned long long)n;

    float2 u = row_in[k * half_m + j];
    float2 v = row_in[k * half_m + j + half_n];
    float sign = inverse_u ? 1.0f : -1.0f;
    float angle = sign * 3.14159265358979323846f * (float)j / (float)half_m;
    float s_a, c_a;
    __sincosf(angle, &s_a, &c_a);
    float2 t = make_float2(v.x * c_a - v.y * s_a, v.x * s_a + v.y * c_a);
    unsigned int out_base = k * (half_m << 1) + j;
    row_out[out_base] = make_float2(u.x + t.x, u.y + t.y);
    row_out[out_base + half_m] = make_float2(u.x - t.x, u.y - t.y);
}

// 5. Direct GPU DFT fallback for arbitrary non-power-of-2 N
__global__ void synop_dft_1d_f32(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch_u,
    unsigned long long n_u,
    unsigned long long inverse_u
) {
    unsigned int n = (unsigned int)n_u;
    unsigned int total = (unsigned int)batch_u * n;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    unsigned int b = gid / n;
    unsigned int k = gid - b * n;
    const float2* row_in = src + (unsigned long long)b * (unsigned long long)n;

    float sign = inverse_u ? 1.0f : -1.0f;
    float base_theta = sign * 6.2831853071795864769f * (float)k / (float)n;
    float acc_r = 0.0f, acc_i = 0.0f;
    for (unsigned int t = 0U; t < n; ++t) {
        float s_a, c_a;
        __sincosf(base_theta * (float)t, &s_a, &c_a);
        float2 v = row_in[t];
        acc_r += v.x * c_a - v.y * s_a;
        acc_i += v.x * s_a + v.y * c_a;
    }
    float scale = inverse_u ? (1.0f / (float)n) : 1.0f;
    dst[gid] = make_float2(acc_r * scale, acc_i * scale);
}

// 6. Batched complex [B, H, W, 2] -> [B, W, H, 2] transpose (32x32 SMEM coalesced!)
__global__ void synop_transpose_c64_hw_f32(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch_u,
    unsigned long long h_u,
    unsigned long long w_u
) {
    __shared__ float2 tile[32][33];
    unsigned int b = blockIdx.z;
    unsigned int h = (unsigned int)h_u;
    unsigned int w = (unsigned int)w_u;
    if (b >= (unsigned int)batch_u) return;

    unsigned int x = blockIdx.x * 32U + threadIdx.x;
    unsigned int y = blockIdx.y * 32U + threadIdx.y;
    const float2* s_mat = src + (unsigned long long)b * (unsigned long long)(h * w);
    float2* d_mat = dst + (unsigned long long)b * (unsigned long long)(h * w);

    #pragma unroll
    for (unsigned int k = 0U; k < 32U; k += 8U) {
        if (x < w && (y + k) < h) {
            tile[threadIdx.y + k][threadIdx.x] = s_mat[(y + k) * w + x];
        }
    }
    __syncthreads();

    unsigned int ox = blockIdx.y * 32U + threadIdx.x;
    unsigned int oy = blockIdx.x * 32U + threadIdx.y;
    #pragma unroll
    for (unsigned int k = 0U; k < 32U; k += 8U) {
        if (ox < h && (oy + k) < w) {
            d_mat[(oy + k) * h + ox] = tile[threadIdx.x][threadIdx.y + k];
        }
    }
}

// 7. Helper: scale complex array in-place or out-of-place, and real<->complex pack/unpack
__global__ void synop_fft_scale_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long numel_u,
    unsigned long long scale_bits
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    dst[idx] = src[idx] * __uint_as_float((unsigned int)scale_bits);
}

__global__ void synop_real_to_complex_f32(
    const float* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long numel_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    dst[idx] = make_float2(src[idx], 0.0f);
}

__global__ void synop_hermitian_expand_f32(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch_u,
    unsigned long long n_u
) {
    unsigned int n = (unsigned int)n_u;
    unsigned int in_n = (n >> 1) + 1U;
    unsigned int total = (unsigned int)batch_u * n;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    unsigned int b = gid / n;
    unsigned int i = gid - b * n;
    const float2* row = src + (unsigned long long)b * (unsigned long long)in_n;
    if (i < in_n) {
        dst[gid] = row[i];
    } else {
        float2 c = row[n - i];
        dst[gid] = make_float2(c.x, -c.y);
    }
}

__global__ void synop_complex_slice_rfft_f32(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch_u,
    unsigned long long n_u
) {
    unsigned int n = (unsigned int)n_u;
    unsigned int out_n = (n >> 1) + 1U;
    unsigned int total = (unsigned int)batch_u * out_n;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    unsigned int b = gid / out_n;
    unsigned int i = gid - b * out_n;
    dst[gid] = src[(unsigned long long)b * (unsigned long long)n + (unsigned long long)i];
}

__global__ void synop_complex_to_real_f32(
    const float2* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long numel_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    dst[idx] = src[idx].x;
}

// Scale interior frequency bins 1..(n-1)/2 for exact rfft/irfft Wirtinger backward
__global__ void synop_rfft_bwd_weight_f32(
    const float2* __restrict__ src,
    float2* __restrict__ dst,
    unsigned long long batch_u,
    unsigned long long freq_n_u,
    unsigned long long full_n_u,
    unsigned long long interior_scale_bits,
    unsigned long long global_scale_bits
) {
    unsigned int fn = (unsigned int)freq_n_u;
    unsigned int full_n = (unsigned int)full_n_u;
    unsigned int total = (unsigned int)batch_u * fn;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    unsigned int k = gid % fn;
    bool is_interior = (k > 0U) && ((full_n & 1U) != 0U || k < (fn - 1U));
    float s = __uint_as_float((unsigned int)global_scale_bits)
        * (is_interior ? __uint_as_float((unsigned int)interior_scale_bits) : 1.0f);
    float2 v = src[gid];
    dst[gid] = make_float2(v.x * s, v.y * s);
}

} // extern "C"
"#;

fn compile_fft_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        FFT_CUDA_SRC.as_bytes(),
    )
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
    if n.is_power_of_two() && n <= 4096 {
        let log2n = n.trailing_zeros() as u64;
        let threads = (n / 2).clamp(1, 512) as u32;
        let smem = (n * 8) as u32;
        let kern = compile_fft_fn(ctx, "synop_fft_smem_radix2_f32")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
        let scalars = [batch as u64, n as u64, log2n, u64::from(inverse)];
        let grid = LaunchGrid::new_3d([batch as u32, 1, 1], [threads, 1, 1], smem);
        ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(grid, &bufs, &scalars), &ctx.exec_ctx())?;
        return Ok(());
    }
    if n.is_power_of_two() {
        let log2n = n.trailing_zeros() as usize;
        let tmp = DenseTensor::allocate(ctx, &[batch as i64, n as i64, 2], ScalarDType::F32)?;
        let kern = compile_fft_fn(ctx, "synop_fft_stockham_stage_f32")?;
        let total = batch * (n / 2);
        let grid = LaunchGrid::new_1d(total.div_ceil(256) as u32, 256);
        // Ensure final stage lands in `dst`
        let start_in_tmp = log2n % 2 == 0;
        let mut cur_src: &dyn DeviceBuffer = src.buffer();
        let mut cur_dst: &dyn DeviceBuffer = if start_in_tmp { tmp.buffer() } else { dst.buffer() };
        for s in 0..log2n {
            let half_m = 1u64 << s;
            let bufs: [&dyn DeviceBuffer; 2] = [cur_src, cur_dst];
            let scalars = [batch as u64, n as u64, half_m, u64::from(inverse)];
            ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(grid, &bufs, &scalars), &ctx.exec_ctx())?;
            cur_src = cur_dst;
            cur_dst = if std::ptr::eq(cur_src, tmp.buffer()) { dst.buffer() } else { tmp.buffer() };
        }
        if inverse {
            let k_sc = compile_fft_fn(ctx, "synop_fft_scale_f32")?;
            let bufs: [&dyn DeviceBuffer; 2] = [dst.buffer(), dst.buffer()];
            let numel = (batch * n * 2) as u64;
            let scalars = [numel, (1.0f32 / (n as f32)).to_bits() as u64];
            ctx.device().launch(ctx.stream().as_ref(), k_sc.as_ref(), &KernelArgs::new(LaunchGrid::new_1d((numel as usize).div_ceil(256) as u32, 256), &bufs, &scalars), &ctx.exec_ctx())?;
        }
        return Ok(());
    }
    let kern = compile_fft_fn(ctx, "synop_dft_1d_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [batch as u64, n as u64, u64::from(inverse)];
    let total = batch * n;
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars), &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_rfft_1d(
    ctx: &ComputeContext,
    src_real: &DenseTensor,
    dst_c64: &DenseTensor,
    batch: usize,
    n: usize,
) -> ComputeResult<()> {
    if batch == 0 || n == 0 {
        return Ok(());
    }
    if n.is_power_of_two() && n <= 4096 {
        let log2n = n.trailing_zeros() as u64;
        let threads = (n / 2).clamp(1, 512) as u32;
        let smem = (n * 8) as u32;
        let kern = compile_fft_fn(ctx, "synop_rfft_smem_radix2_f32")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src_real.buffer(), dst_c64.buffer()];
        let scalars = [batch as u64, n as u64, log2n];
        let grid = LaunchGrid::new_3d([batch as u32, 1, 1], [threads, 1, 1], smem);
        ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(grid, &bufs, &scalars), &ctx.exec_ctx())?;
        return Ok(());
    }
    let c_in = DenseTensor::allocate(ctx, &[batch as i64, n as i64, 2], ScalarDType::F32)?;
    let c_out = DenseTensor::allocate(ctx, &[batch as i64, n as i64, 2], ScalarDType::F32)?;
    let k_pack = compile_fft_fn(ctx, "synop_real_to_complex_f32")?;
    let total = batch * n;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_pack.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &[src_real.buffer(), c_in.buffer()], &[total as u64]),
        &ctx.exec_ctx(),
    )?;
    cuda_fft_1d_c64(ctx, &c_in, &c_out, batch, n, false)?;
    let k_slice = compile_fft_fn(ctx, "synop_complex_slice_rfft_f32")?;
    let out_total = batch * (n / 2 + 1);
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_slice.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(out_total.div_ceil(256) as u32, 256), &[c_out.buffer(), dst_c64.buffer()], &[batch as u64, n as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_irfft_1d(
    ctx: &ComputeContext,
    src_c64: &DenseTensor,
    dst_real: &DenseTensor,
    batch: usize,
    n: usize,
) -> ComputeResult<()> {
    if batch == 0 || n == 0 {
        return Ok(());
    }
    if n.is_power_of_two() && n <= 4096 {
        let log2n = n.trailing_zeros() as u64;
        let threads = (n / 2).clamp(1, 512) as u32;
        let smem = (n * 8) as u32;
        let kern = compile_fft_fn(ctx, "synop_irfft_smem_radix2_f32")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src_c64.buffer(), dst_real.buffer()];
        let scalars = [batch as u64, n as u64, log2n];
        let grid = LaunchGrid::new_3d([batch as u32, 1, 1], [threads, 1, 1], smem);
        ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(grid, &bufs, &scalars), &ctx.exec_ctx())?;
        return Ok(());
    }
    let c_in = DenseTensor::allocate(ctx, &[batch as i64, n as i64, 2], ScalarDType::F32)?;
    let c_out = DenseTensor::allocate(ctx, &[batch as i64, n as i64, 2], ScalarDType::F32)?;
    let k_exp = compile_fft_fn(ctx, "synop_hermitian_expand_f32")?;
    let total = batch * n;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_exp.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &[src_c64.buffer(), c_in.buffer()], &[batch as u64, n as u64]),
        &ctx.exec_ctx(),
    )?;
    cuda_fft_1d_c64(ctx, &c_in, &c_out, batch, n, true)?;
    let k_real = compile_fft_fn(ctx, "synop_complex_to_real_f32")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k_real.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &[c_out.buffer(), dst_real.buffer()], &[total as u64]),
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
    let kern = compile_fft_fn(ctx, "synop_transpose_c64_hw_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [batch as u64, h as u64, w as u64];
    let grid = LaunchGrid::new_3d([w.div_ceil(32) as u32, h.div_ceil(32) as u32, batch as u32], [32, 8, 1], 0);
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(grid, &bufs, &scalars), &ctx.exec_ctx())?;
    Ok(())
}

pub fn cuda_fft_scale(ctx: &ComputeContext, src: &DenseTensor, dst: &DenseTensor, scale: f32) -> ComputeResult<()> {
    let numel = src.numel();
    if numel == 0 {
        return Ok(());
    }
    let kern = compile_fft_fn(ctx, "synop_fft_scale_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [numel as u64, scale.to_bits() as u64];
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars), &ctx.exec_ctx())?;
    Ok(())
}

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
    let kern = compile_fft_fn(ctx, "synop_rfft_bwd_weight_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [
        batch as u64,
        freq_n as u64,
        full_n as u64,
        interior_scale.to_bits() as u64,
        global_scale.to_bits() as u64,
    ];
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars), &ctx.exec_ctx())?;
    Ok(())
}
