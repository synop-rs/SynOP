//! Priority 1 CUDA NVRTC Kernels for Universal PyTorch Tensor Core (NVIDIA RTX 6000 Ada SM 8.9):
//! N-D Broadcasting (up to 8D), Unary Math (10 ops), Comparisons, `where`, `masked_fill`,
//! `tril`/`triu`, Axis Reductions (`sum`/`mean`/`max`/`min`/`var`/`logsumexp`/`cumsum`/`topk`),
//! and N-D `permute`, `cat`, `slice`, `gather`, `scatter_add`, `index_select` (Forward + Backward).

use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda::cuda_zero_f32;
use crate::kernels::tensor_core_cpu::{BinaryBroadcastOp, BroadcastPlan, CmpOp, UnaryMathOp};
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const CUDA_TENSOR_CORE_SRC: &str = include_str!("shaders/tensor_core.cu");

fn compile_tc_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(
        entry,
        entry,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        CUDA_TENSOR_CORE_SRC.as_bytes(),
    )
}

fn upload_bcast_meta(ctx: &ComputeContext, plan: &BroadcastPlan) -> ComputeResult<DenseTensor> {
    let mut meta = [0u32; 24];
    for d in 0..8 {
        meta[d] = plan.out_shape[d] as u32;
        meta[8 + d] = plan.a_strides[d] as u32;
        meta[16 + d] = plan.b_strides[d] as u32;
    }
    DenseTensor::from_u32_slice(ctx, &[24], &meta)
}

pub fn cuda_binary_bcast_fwd_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    plan: &BroadcastPlan,
    op: BinaryBroadcastOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let meta = upload_bcast_meta(ctx, plan)?;
    let k = compile_tc_fn(ctx, "synop_tc_bcast_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [a.buffer(), b.buffer(), meta.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(plan.numel.div_ceil(256) as u32, 256),
            &bufs,
            &[plan.numel as u64, plan.rank as u64, op as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_binary_bcast_bwd_full_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    a: &DenseTensor,
    b: &DenseTensor,
    plan: &BroadcastPlan,
    op: BinaryBroadcastOp,
    da_full: &mut DenseTensor,
    db_full: &mut DenseTensor,
) -> ComputeResult<()> {
    let meta = upload_bcast_meta(ctx, plan)?;
    let k = compile_tc_fn(ctx, "synop_tc_bcast_bwd_full")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        dy.buffer(),
        a.buffer(),
        b.buffer(),
        meta.buffer(),
        da_full.buffer(),
        db_full.buffer(),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(plan.numel.div_ceil(256) as u32, 256),
            &bufs,
            &[plan.numel as u64, plan.rank as u64, op as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_cmp_bcast_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    plan: &BroadcastPlan,
    op: CmpOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let meta = upload_bcast_meta(ctx, plan)?;
    let k = compile_tc_fn(ctx, "synop_tc_cmp_bcast")?;
    let bufs: [&dyn DeviceBuffer; 4] = [a.buffer(), b.buffer(), meta.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(plan.numel.div_ceil(256) as u32, 256),
            &bufs,
            &[plan.numel as u64, plan.rank as u64, op as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_unary_math_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    op: UnaryMathOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let (tag, p1, p2) = op.tag_and_params();
    let k = compile_tc_fn(ctx, "synop_tc_unary_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(x.numel().div_ceil(256) as u32, 256),
            &bufs,
            &[x.numel() as u64, tag as u64, p1.to_bits() as u64, p2.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_unary_math_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: UnaryMathOp,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let (tag, p1, p2) = op.tag_and_params();
    let k = compile_tc_fn(ctx, "synop_tc_unary_bwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(x.numel().div_ceil(256) as u32, 256),
            &bufs,
            &[x.numel() as u64, tag as u64, p1.to_bits() as u64, p2.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_where_select_f32(
    ctx: &ComputeContext,
    mask: &DenseTensor,
    x: &DenseTensor,
    y: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = out.numel();
    let bufs: [&dyn DeviceBuffer; 4] = [mask.buffer(), x.buffer(), y.buffer(), out.buffer()];
    if matches!(mask.dtype(), synop_dtype::ScalarDType::Bool | synop_dtype::ScalarDType::U8) {
        if n % 4 == 0 {
            let n4 = n / 4;
            let k = compile_tc_fn(ctx, "synop_tc_where_bool_f32_vec4")?;
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(n4.div_ceil(256) as u32, 256), &bufs, &[n4 as u64]),
                &ctx.exec_ctx(),
            )?;
            return Ok(());
        }
        let k = compile_tc_fn(ctx, "synop_tc_where_bool_f32_scalar")?;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &[n as u64]),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    let k = compile_tc_fn(ctx, "synop_tc_where_fwd")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(n.div_ceil(256) as u32, 256), &bufs, &[n as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_where_select_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    mask: &DenseTensor,
    dx: &mut DenseTensor,
    dy_in: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_where_bwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [dy.buffer(), mask.buffer(), dx.buffer(), dy_in.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(dy.numel().div_ceil(256) as u32, 256), &bufs, &[dy.numel() as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_masked_fill_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    mask: &DenseTensor,
    value: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_masked_fill")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), mask.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
            &bufs,
            &[out.numel() as u64, value.to_bits() as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_tril_triu_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    diagonal: i32,
    upper: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let r = x.rank();
    let rows = x.dims()[r - 2];
    let cols = x.dims()[r - 1];
    let batches = x.numel() / (rows * cols);
    let k = compile_tc_fn(ctx, "synop_tc_tril_triu")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
            &bufs,
            &[batches as u64, rows as u64, cols as u64, (diagonal as i64) as u64, upper as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_reduce_sum_mean_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    is_mean: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_reduce_sum_mean")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64, is_mean as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_reduce_sum_mean_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    is_mean: bool,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_reduce_sum_mean_bwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * dim_size * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64, is_mean as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_reduce_max_min_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    is_max: bool,
    vals: &mut DenseTensor,
    indices: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_reduce_max_min")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), vals.buffer(), indices.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64, is_max as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_reduce_max_min_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, dx)?;
    let k = compile_tc_fn(ctx, "synop_tc_reduce_max_min_bwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), indices.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_var_dim_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    unbiased: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_var_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64, unbiased as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_var_dim_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    unbiased: bool,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_var_bwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), x.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64, unbiased as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_logsumexp_dim_fwd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_lse_fwd")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_logsumexp_dim_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    lse: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_lse_bwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [dy.buffer(), x.buffer(), lse.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * dim_size * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_cumsum_dim_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    reverse: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_cumsum")?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64, reverse as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_topk_dim_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    k_val: usize,
    largest: bool,
    vals: &mut DenseTensor,
    indices: &mut DenseTensor,
) -> ComputeResult<()> {
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), vals.buffer(), indices.buffer()];
    // Fast 128-thread/row SMEM warp-reduce path for inner == 1 and SMEM-resident rows (<= 4096 floats = 16 KiB).
    if inner == 1 && dim_size >= 32 && dim_size <= 4096 && k_val <= 128 {
        let k = compile_tc_fn(ctx, "synop_tc_topk_block_smem")?;
        let smem_bytes = (dim_size * 4) as u32;
        ctx.device().launch(
            ctx.stream().as_ref(),
            k.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_3d([outer as u32, 1, 1], [128, 1, 1], smem_bytes),
                &bufs,
                &[outer as u64, dim_size as u64, k_val as u64, largest as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    let k = compile_tc_fn(ctx, "synop_tc_topk")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, dim_size as u64, inner as u64, k_val as u64, largest as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_permute_nd_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    perm: &[usize],
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let rank = perm.len();
    let in_dims = x.dims();
    let out_dims = out.dims();
    let mut in_strides = [1usize; 8];
    let mut s = 1usize;
    for d in (0..rank).rev() {
        in_strides[d] = s;
        s *= in_dims[d];
    }
    let mut meta = [0u32; 16];
    for d in 0..rank {
        meta[d] = out_dims[d] as u32;
        meta[8 + d] = in_strides[perm[d]] as u32;
    }
    let meta_t = DenseTensor::from_u32_slice(ctx, &[16], &meta)?;
    let entry = match x.dtype().byte_size() {
        1 => "synop_tc_permute_nd_u8",
        2 => "synop_tc_permute_nd_u16",
        _ => "synop_tc_permute_nd",
    };
    let k = compile_tc_fn(ctx, entry)?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), meta_t.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(out.numel().div_ceil(256) as u32, 256),
            &bufs,
            &[out.numel() as u64, rank as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_cat_dim_f32(
    ctx: &ComputeContext,
    tensors: &[&DenseTensor],
    outer: usize,
    total_dim: usize,
    inner: usize,
    dim: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    // Fast single-launch 128-bit vectorized path for 2 contiguous F32 tensors along dim 0 (outer == 1).
    if outer == 1 && tensors.len() == 2 && out.dtype().byte_size() == 4 {
        let n0 = tensors[0].numel();
        let n1 = tensors[1].numel();
        if n0 % 4 == 0 && n1 % 4 == 0 {
            let n4_a = n0 / 4;
            let n4_tot = (n0 + n1) / 4;
            let k = compile_tc_fn(ctx, "synop_tc_cat2_contig_f4")?;
            let bufs: [&dyn DeviceBuffer; 3] = [tensors[0].buffer(), tensors[1].buffer(), out.buffer()];
            ctx.device().launch(
                ctx.stream().as_ref(),
                k.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(n4_tot.div_ceil(256) as u32, 256),
                    &bufs,
                    &[n4_a as u64, n4_tot as u64],
                ),
                &ctx.exec_ctx(),
            )?;
            return Ok(());
        }
    }
    let k = compile_tc_fn(ctx, "synop_tc_cat_copy")?;
    let mut offset = 0usize;
    for t in tensors {
        let d_len = t.dims()[dim];
        let n = outer * d_len * inner;
        let bufs: [&dyn DeviceBuffer; 2] = [t.buffer(), out.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
                &bufs,
                &[outer as u64, d_len as u64, total_dim as u64, offset as u64, inner as u64],
            ),
            &ctx.exec_ctx(),
        )?;
        offset += d_len;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_slice_dim_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    outer: usize,
    in_dim: usize,
    inner: usize,
    start: usize,
    len: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let entry = match x.dtype().byte_size() {
        1 => "synop_tc_slice_fwd_u8",
        2 => "synop_tc_slice_fwd_u16",
        _ => "synop_tc_slice_fwd",
    };
    let k = compile_tc_fn(ctx, entry)?;
    let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * len * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, in_dim as u64, len as u64, start as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_slice_dim_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    outer: usize,
    in_dim: usize,
    inner: usize,
    start: usize,
    len: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, dx)?;
    let k = compile_tc_fn(ctx, "synop_tc_cat_copy")?;
    let bufs: [&dyn DeviceBuffer; 2] = [dy.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * len * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, len as u64, in_dim as u64, start as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_gather_dim_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    x_dim: usize,
    idx_dim: usize,
    inner: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let k = compile_tc_fn(ctx, "synop_tc_gather")?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), indices.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * idx_dim * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, x_dim as u64, idx_dim as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_scatter_add_dim_f32(
    ctx: &ComputeContext,
    src: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    out_dim: usize,
    idx_dim: usize,
    inner: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, out)?;
    let k = compile_tc_fn(ctx, "synop_tc_scatter_add")?;
    let bufs: [&dyn DeviceBuffer; 3] = [src.buffer(), indices.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * idx_dim * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, out_dim as u64, idx_dim as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_index_select_f32(
    ctx: &ComputeContext,
    x: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    x_dim: usize,
    n_idx: usize,
    inner: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let elem_bytes = x.dtype().byte_size();
    let (entry, inner_units) = match elem_bytes {
        4 => ("synop_tc_index_select", inner),
        2 => ("synop_tc_index_select_u16", inner),
        8 => ("synop_tc_index_select_u64", inner),
        1 => ("synop_tc_index_select_u8", inner),
        other => ("synop_tc_index_select_u8", inner * other),
    };
    let total = outer * n_idx * inner_units;
    if total == 0 {
        return Ok(());
    }
    let k = compile_tc_fn(ctx, entry)?;
    let bufs: [&dyn DeviceBuffer; 3] = [x.buffer(), indices.buffer(), out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, x_dim as u64, n_idx as u64, inner_units as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_index_select_bwd_f32(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    x_dim: usize,
    n_idx: usize,
    inner: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    cuda_zero_f32(ctx, dx)?;
    let k = compile_tc_fn(ctx, "synop_tc_index_select_bwd")?;
    let bufs: [&dyn DeviceBuffer; 3] = [dy.buffer(), indices.buffer(), dx.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        k.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((outer * n_idx * inner).div_ceil(256) as u32, 256),
            &bufs,
            &[outer as u64, x_dim as u64, n_idx as u64, inner as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
