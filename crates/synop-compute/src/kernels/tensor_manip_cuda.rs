//! CUDA NVRTC kernels and launchers for general N-D tensor manipulation (`flip`, `roll`, `pad_nd`).

use std::sync::Arc;

use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const TENSOR_MANIP_CUDA_SRC: &str = r#"
extern "C" {

// 1. Flip N-D (32-bit div/mod)
__global__ void synop_flip_nd_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long rank_u,
    unsigned long long numel_u,
    unsigned long long flip_mask,
    unsigned long long d0, unsigned long long d1, unsigned long long d2, unsigned long long d3,
    unsigned long long d4, unsigned long long d5, unsigned long long d6, unsigned long long d7
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    unsigned int dims[8] = {(unsigned int)d0, (unsigned int)d1, (unsigned int)d2, (unsigned int)d3,
                            (unsigned int)d4, (unsigned int)d5, (unsigned int)d6, (unsigned int)d7};
    unsigned int rem = idx;
    unsigned int src_idx = 0U;
    unsigned int stride = 1U;
    for (int i = (int)rank_u - 1; i >= 0; --i) {
        unsigned int dim = dims[i];
        unsigned int q = rem / dim;
        unsigned int c = rem - q * dim;
        rem = q;
        if ((flip_mask >> i) & 1ULL) c = (dim - 1U) - c;
        src_idx += c * stride;
        stride *= dim;
    }
    dst[idx] = src[src_idx];
}

// 2. Roll along a single dim (32-bit div/mod)
__global__ void synop_roll_dim_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long numel_u,
    unsigned long long inner_u,
    unsigned long long dim_len_u,
    unsigned long long shift_pos_u
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)numel_u) return;
    unsigned int inner = (unsigned int)inner_u;
    unsigned int dim_len = (unsigned int)dim_len_u;
    unsigned int tmp = idx / inner;
    unsigned int in_off = idx - tmp * inner;
    unsigned int outer = tmp / dim_len;
    unsigned int c = tmp - outer * dim_len;
    unsigned int src_c = (c + dim_len - (unsigned int)shift_pos_u) % dim_len;
    dst[idx] = src[(outer * dim_len + src_c) * inner + in_off];
}

// 3a. Zero-division 3D-grid spatial NCHW pad
__global__ void synop_pad_nchw_3d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long nc_u,
    unsigned long long ih_u, unsigned long long iw_u,
    unsigned long long oh_u, unsigned long long ow_u,
    unsigned long long pt_u, unsigned long long pl_u,
    unsigned long long val_bits
) {
    unsigned int ow = (unsigned int)ow_u, oh = (unsigned int)oh_u;
    unsigned int ox = blockIdx.x * 32U + threadIdx.x;
    unsigned int oy = blockIdx.y * 8U + threadIdx.y;
    unsigned int ch = blockIdx.z;
    if (ox >= ow || oy >= oh || ch >= (unsigned int)nc_u) return;
    unsigned int iw = (unsigned int)iw_u, ih = (unsigned int)ih_u;
    unsigned int pl = (unsigned int)pl_u, pt = (unsigned int)pt_u;
    unsigned int rx = ox - pl;
    unsigned int ry = oy - pt;
    float v = (ox >= pl && rx < iw && oy >= pt && ry < ih)
        ? src[((unsigned long long)ch * (unsigned long long)ih + (unsigned long long)ry) * (unsigned long long)iw + (unsigned long long)rx]
        : __uint_as_float((unsigned int)val_bits);
    dst[((unsigned long long)ch * (unsigned long long)oh + (unsigned long long)oy) * (unsigned long long)ow + (unsigned long long)ox] = v;
}

// 3b. Constant N-D pad (up to 4D, 32-bit div/mod)
__global__ void synop_pad_4d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long rank_u,
    unsigned long long out_numel_u,
    unsigned long long val_bits,
    unsigned long long id0, unsigned long long id1, unsigned long long id2, unsigned long long id3,
    unsigned long long od0, unsigned long long od1, unsigned long long od2, unsigned long long od3,
    unsigned long long pb0, unsigned long long pb1, unsigned long long pb2, unsigned long long pb3
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)out_numel_u) return;
    unsigned int in_d[4] = {(unsigned int)id0, (unsigned int)id1, (unsigned int)id2, (unsigned int)id3};
    unsigned int out_d[4] = {(unsigned int)od0, (unsigned int)od1, (unsigned int)od2, (unsigned int)od3};
    unsigned int pb[4] = {(unsigned int)pb0, (unsigned int)pb1, (unsigned int)pb2, (unsigned int)pb3};
    unsigned int rem = idx;
    unsigned int src_idx = 0U;
    unsigned int src_stride = 1U;
    bool in_bounds = true;
    for (int i = (int)rank_u - 1; i >= 0; --i) {
        unsigned int q = rem / out_d[i];
        unsigned int c = rem - q * out_d[i];
        rem = q;
        unsigned int rel = c - pb[i];
        if (c < pb[i] || rel >= in_d[i]) {
            in_bounds = false;
        } else {
            src_idx += rel * src_stride;
        }
        src_stride *= in_d[i];
    }
    dst[idx] = in_bounds ? src[src_idx] : __uint_as_float((unsigned int)val_bits);
}

} // extern "C"
"#;

fn compile_manip_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        TENSOR_MANIP_CUDA_SRC.as_bytes(),
    )
}

pub fn cuda_flip_nd_f32(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    flip_mask: u64,
) -> ComputeResult<()> {
    let rank = src.rank();
    let shape = src.dims();
    let numel = src.numel();
    let kern = compile_manip_fn(ctx, "synop_flip_nd_f32")?;
    let mut d_arr = [1u64; 8];
    for i in 0..rank {
        d_arr[i] = shape[i] as u64;
    }
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [
        rank as u64, numel as u64, flip_mask,
        d_arr[0], d_arr[1], d_arr[2], d_arr[3], d_arr[4], d_arr[5], d_arr[6], d_arr[7],
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_roll_dim_f32(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    inner: usize,
    dim_len: usize,
    shift_pos: usize,
) -> ComputeResult<()> {
    let numel = src.numel();
    let kern = compile_manip_fn(ctx, "synop_roll_dim_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [numel as u64, inner as u64, dim_len as u64, shift_pos as u64];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_pad_nd_f32(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    id: [usize; 4],
    od: [usize; 4],
    pb: [usize; 4],
    value: f32,
) -> ComputeResult<()> {
    let rank = src.rank();
    let out_numel = dst.numel();
    if rank == 4 && pb[0] == 0 && pb[1] == 0 && od[0] == id[0] && od[1] == id[1] {
        let nc = id[0] * id[1];
        let kern = compile_manip_fn(ctx, "synop_pad_nchw_3d_f32")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
        let scalars = [
            nc as u64, id[2] as u64, id[3] as u64, od[2] as u64, od[3] as u64,
            pb[2] as u64, pb[3] as u64, value.to_bits() as u64,
        ];
        let grid = LaunchGrid::new_3d(
            [od[3].div_ceil(32) as u32, od[2].div_ceil(8) as u32, nc as u32],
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
    let kern = compile_manip_fn(ctx, "synop_pad_4d_f32")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [
        rank as u64, out_numel as u64, value.to_bits() as u64,
        id[0] as u64, id[1] as u64, id[2] as u64, id[3] as u64,
        od[0] as u64, od[1] as u64, od[2] as u64, od[3] as u64,
        pb[0] as u64, pb[1] as u64, pb[2] as u64, pb[3] as u64,
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(out_numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
