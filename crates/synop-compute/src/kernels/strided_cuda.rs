//! CUDA NVRTC kernels and launchers for non-contiguous strided views
//! (`make_contiguous` and zero-copy `strided_binary_op`).

use std::sync::Arc;

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const STRIDED_CUDA_SRC: &str = r#"
extern "C" {

__device__ __forceinline__ float st_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short st_f32_to_bf16_rn(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return (unsigned short)(bits >> 16);
}

// 1. General N-D strided-to-contiguous copy (rank 1..8, supports 0-stride expand & arbitrary offset)
__global__ void synop_strided_copy_nd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long rank,
    unsigned long long numel,
    unsigned long long offset,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long d4, unsigned long long d5, unsigned long long d6, unsigned long long d7,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long s4, unsigned long long s5, unsigned long long s6, unsigned long long s7
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= numel) return;
    unsigned long long dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    long long strides[8] = {
        (long long)s0, (long long)s1, (long long)s2, (long long)s3,
        (long long)s4, (long long)s5, (long long)s6, (long long)s7
    };
    unsigned long long rem = idx;
    long long src_off = (long long)offset;
    for (int i = (int)rank - 1; i >= 0; --i) {
        unsigned long long dim = dims[i];
        unsigned long long c = rem % dim;
        rem /= dim;
        src_off += (long long)c * strides[i];
    }
    dst[idx] = src[src_off];
}

__global__ void synop_strided_copy_nd_bf16(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned long long rank,
    unsigned long long numel,
    unsigned long long offset,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long d4, unsigned long long d5, unsigned long long d6, unsigned long long d7,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long s4, unsigned long long s5, unsigned long long s6, unsigned long long s7
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= numel) return;
    unsigned long long dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    long long strides[8] = {
        (long long)s0, (long long)s1, (long long)s2, (long long)s3,
        (long long)s4, (long long)s5, (long long)s6, (long long)s7
    };
    unsigned long long rem = idx;
    long long src_off = (long long)offset;
    for (int i = (int)rank - 1; i >= 0; --i) {
        unsigned long long dim = dims[i];
        unsigned long long c = rem % dim;
        rem /= dim;
        src_off += (long long)c * strides[i];
    }
    dst[idx] = src[src_off];
}

// 2. Fast 32-bit strided binary elementwise (rank 1..4, op: 0=add, 1=sub, 2=mul, 3=div)
__global__ void synop_strided_binary_4d_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long rank_u,
    unsigned long long numel_u,
    unsigned long long op_code,
    unsigned long long off_a,
    unsigned long long off_b,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long sa0, unsigned long long sa1, unsigned long long sa2, unsigned long long sa3,
    unsigned long long sb0, unsigned long long sb1, unsigned long long sb2, unsigned long long sb3
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int numel = (unsigned int)numel_u;
    if (idx >= numel) return;
    unsigned int dims[4] = {(unsigned int)d0, (unsigned int)d1, (unsigned int)d2, (unsigned int)d3};
    int sa[4] = {(int)sa0, (int)sa1, (int)sa2, (int)sa3};
    int sb[4] = {(int)sb0, (int)sb1, (int)sb2, (int)sb3};
    unsigned int rem = idx;
    int ia = (int)off_a;
    int ib = (int)off_b;
    for (int i = (int)rank_u - 1; i >= 0; --i) {
        unsigned int dim = dims[i];
        unsigned int q = rem / dim;
        unsigned int c = rem - q * dim;
        rem = q;
        ia += (int)c * sa[i];
        ib += (int)c * sb[i];
    }
    float va = a[ia];
    float vb = b[ib];
    float res = (op_code == 0ULL) ? (va + vb) : (op_code == 1ULL) ? (va - vb) : (op_code == 2ULL) ? (va * vb) : (va / vb);
    out[idx] = res;
}

// 2b. Vectorized float4 2D row-broadcast / contiguous-last-dim strided binary
__global__ void synop_strided_binary_2d_vec4_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long rows_u,
    unsigned long long cols_vec4_u,
    unsigned long long op_code,
    unsigned long long off_a,
    unsigned long long off_b,
    unsigned long long sa0_u,
    unsigned long long sb0_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int cols_v4 = (unsigned int)cols_vec4_u;
    unsigned int total = (unsigned int)rows_u * cols_v4;
    if (idx >= total) return;
    unsigned int r = idx / cols_v4;
    unsigned int cv = idx - r * cols_v4;
    float4 va = ((const float4*)(a + off_a + (long long)r * (long long)sa0_u))[cv];
    float4 vb = ((const float4*)(b + off_b + (long long)r * (long long)sb0_u))[cv];
    float4 res;
    if (op_code == 0ULL) {
        res = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    } else if (op_code == 1ULL) {
        res = make_float4(va.x - vb.x, va.y - vb.y, va.z - vb.z, va.w - vb.w);
    } else if (op_code == 2ULL) {
        res = make_float4(va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w);
    } else {
        res = make_float4(va.x / vb.x, va.y / vb.y, va.z / vb.z, va.w / vb.w);
    }
    ((float4*)out)[idx] = res;
}

// 2c. 32x32 SMEM-tiled coalesced transpose-binary (A.T op B)
__global__ void synop_strided_binary_2d_trans_a_f32(
    const float* __restrict__ a_base,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long rows_u,
    unsigned long long cols_u,
    unsigned long long op_code,
    unsigned long long off_a,
    unsigned long long off_b
) {
    __shared__ float tile[32][33];
    unsigned int rows = (unsigned int)rows_u;
    unsigned int cols = (unsigned int)cols_u;
    unsigned int bx = blockIdx.x * 32U;
    unsigned int by = blockIdx.y * 32U;
    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;

    #pragma unroll
    for (unsigned int k = 0; k < 32U; k += 8U) {
        unsigned int ar = bx + ty + k;
        unsigned int ac = by + tx;
        if (ar < cols && ac < rows) {
            tile[ty + k][tx] = a_base[off_a + (unsigned long long)ar * (unsigned long long)rows + (unsigned long long)ac];
        }
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int k = 0; k < 32U; k += 8U) {
        unsigned int orow = by + ty + k;
        unsigned int ocol = bx + tx;
        if (orow < rows && ocol < cols) {
            unsigned long long oidx = (unsigned long long)orow * (unsigned long long)cols + (unsigned long long)ocol;
            float va = tile[tx][ty + k];
            float vb = b[off_b + oidx];
            float res = (op_code == 0ULL) ? (va + vb) : (op_code == 1ULL) ? (va - vb) : (op_code == 2ULL) ? (va * vb) : (va / vb);
            out[oidx] = res;
        }
    }
}

__global__ void synop_strided_binary_4d_bf16(
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    unsigned short* __restrict__ out,
    unsigned long long rank,
    unsigned long long numel,
    unsigned long long op_code,
    unsigned long long off_a,
    unsigned long long off_b,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long sa0, unsigned long long sa1, unsigned long long sa2, unsigned long long sa3,
    unsigned long long sb0, unsigned long long sb1, unsigned long long sb2, unsigned long long sb3
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    if (idx >= numel) return;
    unsigned long long dims[4] = {d0, d1, d2, d3};
    long long sa[4] = {(long long)sa0, (long long)sa1, (long long)sa2, (long long)sa3};
    long long sb[4] = {(long long)sb0, (long long)sb1, (long long)sb2, (long long)sb3};
    unsigned long long rem = idx;
    long long ia = (long long)off_a;
    long long ib = (long long)off_b;
    for (int i = (int)rank - 1; i >= 0; --i) {
        unsigned long long dim = dims[i];
        unsigned long long c = rem % dim;
        rem /= dim;
        ia += (long long)c * sa[i];
        ib += (long long)c * sb[i];
    }
    float va = st_bf16_to_f32(a[ia]);
    float vb = st_bf16_to_f32(b[ib]);
    float res = (op_code == 0ULL) ? (va + vb) : (op_code == 1ULL) ? (va - vb) : (op_code == 2ULL) ? (va * vb) : (va / vb);
    out[idx] = st_f32_to_bf16_rn(res);
}

} // extern "C"
"#;

fn compile_strided_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        STRIDED_CUDA_SRC.as_bytes(),
    )
}

pub fn cuda_strided_copy_nd(ctx: &ComputeContext, x: &DenseTensor, out: &DenseTensor) -> ComputeResult<()> {
    let rank = x.rank();
    let dims = x.dims();
    let strides = x.strides_slice();
    let numel = x.numel();
    let entry = if x.dtype() == ScalarDType::F32 {
        "synop_strided_copy_nd_f32"
    } else {
        "synop_strided_copy_nd_bf16"
    };
    let kern = compile_strided_fn(ctx, entry)?;
    let mut d_arr = [1u64; 8];
    let mut s_arr = [0u64; 8];
    for i in 0..rank {
        d_arr[i] = dims[i] as u64;
        s_arr[i] = strides[i] as u64;
    }
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    let scalars = [
        rank as u64, numel as u64, x.storage_offset() as u64,
        d_arr[0], d_arr[1], d_arr[2], d_arr[3], d_arr[4], d_arr[5], d_arr[6], d_arr[7],
        s_arr[0], s_arr[1], s_arr[2], s_arr[3], s_arr[4], s_arr[5], s_arr[6], s_arr[7],
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_strided_binary_op(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    out: &DenseTensor,
    op_code: u64,
) -> ComputeResult<()> {
    let rank = a.rank();
    let dims = a.dims();
    let a_st = a.strides_slice();
    let b_st = b.strides_slice();
    let numel = a.numel();

    if a.dtype() == ScalarDType::F32
        && rank == 2
        && a_st[1] == 1
        && b_st[1] == 1
        && dims[1] % 4 == 0
        && a.storage_offset() % 4 == 0
        && b.storage_offset() % 4 == 0
        && a_st[0] % 4 == 0
        && b_st[0] % 4 == 0
    {
        let cols_v4 = dims[1] / 4;
        let total_v4 = dims[0] * cols_v4;
        let kern = compile_strided_fn(ctx, "synop_strided_binary_2d_vec4_f32")?;
        let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
        let scalars = [
            dims[0] as u64, cols_v4 as u64, op_code,
            a.storage_offset() as u64, b.storage_offset() as u64,
            a_st[0] as u64, b_st[0] as u64,
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(total_v4.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    if a.dtype() == ScalarDType::F32
        && rank == 2
        && a_st[0] == 1
        && a_st[1] == dims[0] as i64
        && b_st[0] == dims[1] as i64
        && b_st[1] == 1
    {
        let kern = compile_strided_fn(ctx, "synop_strided_binary_2d_trans_a_f32")?;
        let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
        let scalars = [
            dims[0] as u64, dims[1] as u64, op_code,
            a.storage_offset() as u64, b.storage_offset() as u64,
        ];
        let grid = LaunchGrid::new_3d(
            [dims[1].div_ceil(32) as u32, dims[0].div_ceil(32) as u32, 1],
            [32, 8, 1],
            0,
        );
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }

    let entry = if a.dtype() == ScalarDType::F32 {
        "synop_strided_binary_4d_f32"
    } else {
        "synop_strided_binary_4d_bf16"
    };
    let kern = compile_strided_fn(ctx, entry)?;
    let mut d_arr = [1u64; 4];
    let mut sa = [0u64; 4];
    let mut sb = [0u64; 4];
    for i in 0..rank {
        d_arr[i] = dims[i] as u64;
        sa[i] = a_st[i] as u64;
        sb[i] = b_st[i] as u64;
    }
    let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
    let scalars = [
        rank as u64, numel as u64, op_code,
        a.storage_offset() as u64, b.storage_offset() as u64,
        d_arr[0], d_arr[1], d_arr[2], d_arr[3],
        sa[0], sa[1], sa[2], sa[3],
        sb[0], sb[1], sb[2], sb[3],
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
