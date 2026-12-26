//! CUDA NVRTC kernels and launchers for general N-D tensor manipulation (`flip`, `roll`, `pad_nd`).

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const TENSOR_MANIP_CUDA_SRC: &str = include_str!("shaders/tensor_manip.cu");

fn manip_cuda_src() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{TENSOR_MANIP_CUDA_SRC}"))
}

#[inline]
fn dtype_code(dt: ScalarDType) -> ComputeResult<u64> {
    match dt {
        ScalarDType::F32 => Ok(0),
        ScalarDType::BF16 => Ok(1),
        ScalarDType::F16 => Ok(2),
        ScalarDType::F8E4M3FN => Ok(3),
        ScalarDType::F64 => Ok(4),
        ScalarDType::I64 => Ok(5),
        ScalarDType::I32 => Ok(6),
        ScalarDType::I16 => Ok(7),
        ScalarDType::I8 => Ok(8),
        ScalarDType::U8 => Ok(9),
        ScalarDType::Bool => Ok(10),
        ScalarDType::U16 => Ok(11),
        ScalarDType::U32 => Ok(12),
        ScalarDType::U64 => Ok(13),
        ScalarDType::C32 => Ok(19),
        ScalarDType::BC32 => Ok(20),
        ScalarDType::C64 => Ok(21),
        ScalarDType::C128 => Ok(22),
        _ => Err(ComputeError::InvalidArgument("tensor_manip_cuda: unsupported dtype")),
    }
}

pub fn cuda_reduce_all_any(
    ctx: &ComputeContext,
    src: &DenseTensor,
    is_all: bool,
) -> ComputeResult<bool> {
    let numel = src.numel();
    if numel == 0 {
        return Ok(is_all);
    }
    let eb = src.dtype().byte_size() as u64;
    if !matches!(eb, 1 | 2 | 4 | 8) {
        return Err(ComputeError::InvalidArgument("cuda_reduce_all_any: unsupported byte size"));
    }
    let flag = DenseTensor::zeros(ctx, &[1], ScalarDType::U32)?;
    let kern = compile_manip_fn(ctx, "synop_reduce_all_any_gpu")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), flag.buffer()];
    let blocks = numel.div_ceil(256).min(1024) as u32;
    let scalars = [numel as u64, eb, u64::from(is_all)];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(blocks, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    let host_flag = flag.to_vec::<u32>(ctx)?;
    let hit = host_flag[0] != 0;
    Ok(if is_all { !hit } else { hit })
}

fn compile_manip_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        manip_cuda_src().as_bytes(),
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

pub fn cuda_scalar_op_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    op_code: u64,
    scalar: f32,
) -> ComputeResult<()> {
    let numel = src.numel();
    if numel == 0 {
        return Ok(());
    }
    let dt = dtype_code(src.dtype())?;
    let elem_bytes = src.dtype().byte_size();
    let total_bytes = numel * elem_bytes;
    if total_bytes % 16 == 0 && total_bytes >= 1024 {
        let n_vec = total_bytes / 16;
        let kern = compile_manip_fn(ctx, "synop_scalar_op_vec16")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
        let scalars = [n_vec as u64, op_code, scalar.to_bits() as u64, dt];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(n_vec.div_ceil(256) as u32, 256), &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    let kern = compile_manip_fn(ctx, "synop_scalar_op_typed")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [numel as u64, op_code, scalar.to_bits() as u64, dt];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_repeat_nd_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    in_d: [usize; 6],
    out_d: [usize; 6],
) -> ComputeResult<()> {
    let out_numel = dst.numel();
    if out_numel == 0 {
        return Ok(());
    }
    let elem_bytes = src.dtype().byte_size() as u64;
    if !matches!(elem_bytes, 1 | 2 | 4 | 8 | 16) {
        return Err(ComputeError::InvalidArgument("cuda_repeat_nd_typed: expected 1-, 2-, 4-, 8-, or 16-byte dtype"));
    }
    if src.rank() == 2 && (in_d[1] * elem_bytes as usize) % 16 == 0 {
        let in_w_vec = (in_d[1] * elem_bytes as usize) / 16;
        let out_w_vec = (out_d[1] * elem_bytes as usize) / 16;
        let kern = compile_manip_fn(ctx, "synop_repeat_2d_vec16")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
        let scalars = [in_d[0] as u64, in_w_vec as u64, out_d[0] as u64, out_w_vec as u64];
        let mut grid = LaunchGrid::new_1d(1, 1);
        grid.grid = [out_w_vec.div_ceil(32) as u32, out_d[0].div_ceil(8) as u32, 1];
        grid.block = [32, 8, 1];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    let kern = compile_manip_fn(ctx, "synop_repeat_nd_typed")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [
        src.rank() as u64, out_numel as u64,
        in_d[0] as u64, in_d[1] as u64, in_d[2] as u64, in_d[3] as u64, in_d[4] as u64, in_d[5] as u64,
        out_d[0] as u64, out_d[1] as u64, out_d[2] as u64, out_d[3] as u64, out_d[4] as u64, out_d[5] as u64,
        elem_bytes,
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(out_numel.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_prod_dim_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    outer: usize,
    dim_len: usize,
    inner: usize,
) -> ComputeResult<()> {
    let total = outer * inner;
    if total == 0 {
        return Ok(());
    }
    let dt = dtype_code(src.dtype())?;
    let kern = compile_manip_fn(ctx, "synop_prod_dim_typed")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [outer as u64, dim_len as u64, inner as u64, dt];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_argmin_dim_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst: &DenseTensor,
    outer: usize,
    dim_len: usize,
    inner: usize,
) -> ComputeResult<()> {
    let total = outer * inner;
    if total == 0 {
        return Ok(());
    }
    let dt = dtype_code(src.dtype())?;
    let kern = compile_manip_fn(ctx, "synop_argmin_dim_typed")?;
    let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), dst.buffer()];
    let scalars = [outer as u64, dim_len as u64, inner as u64, dt];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total.div_ceil(256) as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_sort_bitonic_typed(
    ctx: &ComputeContext,
    src: &DenseTensor,
    dst_vals: &DenseTensor,
    dst_idxs: &DenseTensor,
    outer: usize,
    dim_len: usize,
    inner: usize,
    descending: bool,
) -> ComputeResult<()> {
    let total_slices = outer * inner;
    if total_slices == 0 || dim_len == 0 {
        return Ok(());
    }
    let dt = dtype_code(src.dtype())?;
    let pad_n = dim_len.next_power_of_two().max(32);
    let threads = pad_n.min(1024) as u32;
    let smem = (pad_n * 8) as u32;
    let kern = compile_manip_fn(ctx, "synop_sort_bitonic_warp")?;
    let bufs: [&dyn DeviceBuffer; 3] = [src.buffer(), dst_vals.buffer(), dst_idxs.buffer()];
    let scalars = [
        outer as u64, dim_len as u64, inner as u64, pad_n as u64, u64::from(descending), dt,
    ];
    let grid = LaunchGrid::new_3d([total_slices as u32, 1, 1], [threads, 1, 1], smem);
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
