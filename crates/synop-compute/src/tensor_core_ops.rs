//! Unified CPU/CUDA L1 Dispatch for Priority 1 Universal PyTorch Tensor Core:
//! N-D Broadcasting, Unary Math (10 ops), Comparisons & Masking, Axis Reductions/TopK/CumSum,
//! and General N-D Views/Concat/Slice/Gather/ScatterAdd/IndexSelect.

use synop_dtype::ScalarDType;
use crate::backend::{
    resolve_dispatch_mode, shared_cpu_bridge_ctx, BackendRegistry, DomainDispatchMode,
};

pub use crate::kernels::tensor_core_cpu::CmpOp;
use crate::kernels::tensor_core_cpu::{
    self as tcpu, BinaryBroadcastOp, BroadcastPlan, UnaryMathOp,
};
use crate::kernels::tensor_core_cuda as tcuda;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

fn dims_slice(t: &DenseTensor) -> Vec<usize> {
    (0..t.rank()).map(|i| t.dims()[i]).collect()
}

fn dims_i64(t: &DenseTensor) -> Vec<i64> {
    (0..t.rank()).map(|i| t.dims()[i] as i64).collect()
}

fn outer_dim_inner(t: &DenseTensor, dim: usize) -> ComputeResult<(usize, usize, usize)> {
    if dim >= t.rank() {
        return Err(ComputeError::InvalidArgument("dim out of range"));
    }
    let d = t.dims();
    let outer: usize = (0..dim).map(|i| d[i]).product::<usize>().max(1);
    let dim_size = d[dim];
    let inner: usize = (dim + 1..t.rank()).map(|i| d[i]).product::<usize>().max(1);
    Ok((outer, dim_size, inner))
}

fn reduced_dims(t: &DenseTensor, dim: usize, keepdim: bool) -> Vec<i64> {
    let mut out = Vec::new();
    for i in 0..t.rank() {
        if i == dim {
            if keepdim {
                out.push(1);
            }
        } else {
            out.push(t.dims()[i] as i64);
        }
    }
    if out.is_empty() {
        out.push(1);
    }
    out
}

/// Reduces a gradient tensor in broadcasted `out_shape` back down to `target_dims` via exact axis summation.
pub fn unbroadcast_grad(
    ctx: &ComputeContext,
    grad: &DenseTensor,
    target_dims: &[i64],
) -> ComputeResult<DenseTensor> {
    let mut cur = grad.contiguous(ctx)?;
    let g_rank = cur.rank();
    let t_rank = target_dims.len();
    let lead = g_rank.saturating_sub(t_rank);
    // Sum over leading prepended dimensions.
    for _ in 0..lead {
        cur = sum_dim(ctx, &cur, 0, false)?;
    }
    // Sum over any size-1 broadcasted dimensions (keeping dim=1).
    for (ax, &td) in target_dims.iter().enumerate() {
        if td == 1 && cur.dims()[ax] > 1 {
            cur = sum_dim(ctx, &cur, ax, true)?;
        }
    }
    cur.reshape(target_dims)
}

// ============================================================================
// N-D Broadcasting Binary Ops & Comparisons
// ============================================================================

pub fn binary_broadcast(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    op: BinaryBroadcastOp,
) -> ComputeResult<DenseTensor> {
    let a = a.as_contiguous(ctx)?;
    let b = b.as_contiguous(ctx)?;
    BackendRegistry::global()
        .get(ctx.device_kind())?
        .binary_broadcast_typed(ctx, a.as_ref(), b.as_ref(), op)
}

pub fn binary_broadcast_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    a: &DenseTensor,
    b: &DenseTensor,
    op: BinaryBroadcastOp,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let dy = dy.as_contiguous(ctx)?;
    let a = a.as_contiguous(ctx)?;
    let b = b.as_contiguous(ctx)?;
    let (dy, a, b) = (dy.as_ref(), a.as_ref(), b.as_ref());
    let plan = BroadcastPlan::compute(&dims_slice(a), &dims_slice(b))?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut da_full = DenseTensor::allocate(ctx, &plan.out_dims, a.dtype())?;
            let mut db_full = DenseTensor::allocate(ctx, &plan.out_dims, b.dtype())?;
            tcpu::cpu_binary_bcast_bwd_full_f32(
                ctx.require_cpu_device()?,
                dy,
                a,
                b,
                &plan,
                op,
                &mut da_full,
                &mut db_full,
            )?;
            let da = unbroadcast_grad(ctx, &da_full, &dims_i64(a))?;
            let db = unbroadcast_grad(ctx, &db_full, &dims_i64(b))?;
            Ok((da, db))
        }
        DomainDispatchMode::NativeCuda => {
            let mut da_full = DenseTensor::allocate(ctx, &plan.out_dims, a.dtype())?;
            let mut db_full = DenseTensor::allocate(ctx, &plan.out_dims, b.dtype())?;
            tcuda::cuda_binary_bcast_bwd_full_f32(ctx, dy, a, b, &plan, op, &mut da_full, &mut db_full)?;
            let da = unbroadcast_grad(ctx, &da_full, &dims_i64(a))?;
            let db = unbroadcast_grad(ctx, &db_full, &dims_i64(b))?;
            Ok((da, db))
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let (dah, dbh) = binary_broadcast_bwd(
                &cpu,
                &dy.to_device(ctx, &cpu)?,
                &a.to_device(ctx, &cpu)?,
                &b.to_device(ctx, &cpu)?,
                op,
            )?;
            Ok((dah.to_device(&cpu, ctx)?, dbh.to_device(&cpu, ctx)?))
        }
    }
}

pub fn cmp_broadcast(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    op: CmpOp,
) -> ComputeResult<DenseTensor> {
    let a = a.as_contiguous(ctx)?;
    let b = b.as_contiguous(ctx)?;
    let (a, b) = (a.as_ref(), b.as_ref());
    let plan = BroadcastPlan::compute(&dims_slice(a), &dims_slice(b))?;
    let mut out = DenseTensor::allocate(ctx, &plan.out_dims, ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_cmp_bcast_f32(ctx.require_cpu_device()?, a, b, &plan, op, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_cmp_bcast_f32(ctx, a, b, &plan, op, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for cmp_broadcast")),
    }
    Ok(out)
}

// ============================================================================
// Unary Math, Conditional Selection, MaskedFill & Tril/Triu
// ============================================================================

pub fn unary_math(
    ctx: &ComputeContext,
    x: &DenseTensor,
    op: UnaryMathOp,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let mut out = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_unary_math_fwd_f32(ctx.require_cpu_device()?, x, op, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_unary_math_fwd_f32(ctx, x, op, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for unary_math")),
    }
    Ok(out)
}

pub fn unary_math_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: UnaryMathOp,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let (dy, x) = (dy.as_ref(), x.as_ref());
    let mut dx = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_unary_math_bwd_f32(ctx.require_cpu_device()?, dy, x, op, &mut dx)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_unary_math_bwd_f32(ctx, dy, x, op, &mut dx)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for unary_math_bwd")),
    }
    Ok(dx)
}

pub fn where_select(
    ctx: &ComputeContext,
    mask: &DenseTensor,
    x: &DenseTensor,
    y: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let mask = mask.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let y = y.as_contiguous(ctx)?;
    let (mask, x, y) = (mask.as_ref(), x.as_ref(), y.as_ref());
    let mut out = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_where_select_f32(mask, x, y, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_where_select_f32(ctx, mask, x, y, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for where_select")),
    }
    Ok(out)
}

pub fn where_select_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    mask: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let dy = dy.as_contiguous(ctx)?;
    let mask = mask.as_contiguous(ctx)?;
    let (dy, mask) = (dy.as_ref(), mask.as_ref());
    let mut dx = DenseTensor::allocate(ctx, &dims_i64(dy), dy.dtype())?;
    let mut dy_in = DenseTensor::allocate(ctx, &dims_i64(dy), dy.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_where_select_bwd_f32(dy, mask, &mut dx, &mut dy_in)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_where_select_bwd_f32(ctx, dy, mask, &mut dx, &mut dy_in)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for where_select_bwd")),
    }
    Ok((dx, dy_in))
}

pub fn masked_fill(
    ctx: &ComputeContext,
    x: &DenseTensor,
    mask: &DenseTensor,
    value: f32,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let mask = mask.as_contiguous(ctx)?;
    let (x, mask) = (x.as_ref(), mask.as_ref());
    let mut out = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_masked_fill_f32(x, mask, value, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_masked_fill_f32(ctx, x, mask, value, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for masked_fill")),
    }
    Ok(out)
}

pub fn tril_triu(
    ctx: &ComputeContext,
    x: &DenseTensor,
    diagonal: i32,
    upper: bool,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    if x.rank() < 2 {
        return Err(ComputeError::InvalidArgument("tril_triu expects rank >= 2"));
    }
    let mut out = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_tril_triu_f32(x, diagonal, upper, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_tril_triu_f32(ctx, x, diagonal, upper, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for tril_triu")),
    }
    Ok(out)
}

// ============================================================================
// Axis Reductions, Var, LogSumExp, CumSum & TopK
// ============================================================================

pub fn sum_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    keepdim: bool,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    BackendRegistry::global()
        .get(ctx.device_kind())?
        .reduce_axis_typed(ctx, x.as_ref(), dim, keepdim, false)
}

pub fn mean_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    keepdim: bool,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    BackendRegistry::global()
        .get(ctx.device_kind())?
        .reduce_axis_typed(ctx, x.as_ref(), dim, keepdim, true)
}

pub fn sum_mean_dim_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    in_dims: &[i64],
    dim: usize,
    is_mean: bool,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let dy = dy.as_ref();
    let outer: usize = in_dims[..dim].iter().map(|&d| d as usize).product::<usize>().max(1);
    let dim_size = in_dims[dim] as usize;
    let inner: usize = in_dims[dim + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
            tcpu::cpu_reduce_sum_mean_bwd_f32(dy, outer, dim_size, inner, is_mean, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::NativeCuda => {
            let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
            tcuda::cuda_reduce_sum_mean_bwd_f32(ctx, dy, outer, dim_size, inner, is_mean, &mut dx)?;
            Ok(dx)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            sum_mean_dim_bwd(&cpu, &dy.to_device(ctx, &cpu)?, in_dims, dim, is_mean)?
                .to_device(&cpu, ctx)
        }
    }
}

pub fn max_min_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    is_max: bool,
    keepdim: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let (outer, dim_size, inner) = outer_dim_inner(x, dim)?;
    let od = reduced_dims(x, dim, keepdim);
    let mut vals = DenseTensor::allocate(ctx, &od, x.dtype())?;
    let mut indices = DenseTensor::allocate(ctx, &od, ScalarDType::U32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            tcpu::cpu_reduce_max_min_f32(x, outer, dim_size, inner, is_max, &mut vals, &mut indices)?
        }
        DomainDispatchMode::NativeCuda => {
            tcuda::cuda_reduce_max_min_f32(ctx, x, outer, dim_size, inner, is_max, &mut vals, &mut indices)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for max_min_dim")),
    }
    Ok((vals, indices))
}

pub fn max_min_dim_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    indices: &DenseTensor,
    in_dims: &[i64],
    dim: usize,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let indices = indices.as_contiguous(ctx)?;
    let (dy, indices) = (dy.as_ref(), indices.as_ref());
    let outer: usize = in_dims[..dim].iter().map(|&d| d as usize).product::<usize>().max(1);
    let dim_size = in_dims[dim] as usize;
    let inner: usize = in_dims[dim + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_reduce_max_min_bwd_f32(dy, indices, outer, dim_size, inner, &mut dx)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_reduce_max_min_bwd_f32(ctx, dy, indices, outer, dim_size, inner, &mut dx)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for max_min_dim_bwd")),
    }
    Ok(dx)
}

pub fn argmax_dim(ctx: &ComputeContext, x: &DenseTensor, dim: usize) -> ComputeResult<DenseTensor> {
    let (_, idx) = max_min_dim(ctx, x, dim, true, false)?;
    Ok(idx)
}

pub fn var_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    unbiased: bool,
    keepdim: bool,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let (outer, dim_size, inner) = outer_dim_inner(x, dim)?;
    let mut out = DenseTensor::allocate(ctx, &reduced_dims(x, dim, keepdim), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_var_dim_fwd_f32(x, outer, dim_size, inner, unbiased, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_var_dim_fwd_f32(ctx, x, outer, dim_size, inner, unbiased, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for var_dim")),
    }
    Ok(out)
}

pub fn var_dim_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    dim: usize,
    unbiased: bool,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let (dy, x) = (dy.as_ref(), x.as_ref());
    let (outer, dim_size, inner) = outer_dim_inner(x, dim)?;
    let mut dx = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_var_dim_bwd_f32(dy, x, outer, dim_size, inner, unbiased, &mut dx)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_var_dim_bwd_f32(ctx, dy, x, outer, dim_size, inner, unbiased, &mut dx)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for var_dim_bwd")),
    }
    Ok(dx)
}

pub fn logsumexp_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    keepdim: bool,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let (outer, dim_size, inner) = outer_dim_inner(x, dim)?;
    let mut out = DenseTensor::allocate(ctx, &reduced_dims(x, dim, keepdim), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_logsumexp_dim_fwd_f32(x, outer, dim_size, inner, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_logsumexp_dim_fwd_f32(ctx, x, outer, dim_size, inner, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for logsumexp_dim")),
    }
    Ok(out)
}

pub fn logsumexp_dim_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    x: &DenseTensor,
    lse: &DenseTensor,
    dim: usize,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let x = x.as_contiguous(ctx)?;
    let lse = lse.as_contiguous(ctx)?;
    let (dy, x, lse) = (dy.as_ref(), x.as_ref(), lse.as_ref());
    let (outer, dim_size, inner) = outer_dim_inner(x, dim)?;
    let mut dx = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_logsumexp_dim_bwd_f32(dy, x, lse, outer, dim_size, inner, &mut dx)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_logsumexp_dim_bwd_f32(ctx, dy, x, lse, outer, dim_size, inner, &mut dx)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for logsumexp_dim_bwd")),
    }
    Ok(dx)
}

pub fn cumsum_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    reverse: bool,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let (outer, dim_size, inner) = outer_dim_inner(x, dim)?;
    let mut out = DenseTensor::allocate(ctx, &dims_i64(x), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_cumsum_dim_f32(x, outer, dim_size, inner, reverse, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_cumsum_dim_f32(ctx, x, outer, dim_size, inner, reverse, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for cumsum_dim")),
    }
    Ok(out)
}

pub fn topk_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    k: usize,
    dim: usize,
    largest: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let (outer, dim_size, inner) = outer_dim_inner(x, dim)?;
    if k == 0 || k > dim_size {
        return Err(ComputeError::InvalidArgument("topk k out of bounds"));
    }
    let mut od = dims_i64(x);
    od[dim] = k as i64;
    let mut vals = DenseTensor::allocate(ctx, &od, x.dtype())?;
    let mut indices = DenseTensor::allocate(ctx, &od, ScalarDType::U32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            tcpu::cpu_topk_dim_f32(x, outer, dim_size, inner, k, largest, &mut vals, &mut indices)?
        }
        DomainDispatchMode::NativeCuda => {
            tcuda::cuda_topk_dim_f32(ctx, x, outer, dim_size, inner, k, largest, &mut vals, &mut indices)?
        }
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for topk_dim")),
    }
    Ok((vals, indices))
}

// ============================================================================
// N-D Permute, Cat, Stack, Slice, Gather, ScatterAdd & IndexSelect
// ============================================================================

pub fn permute_nd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    perm: &[usize],
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    if perm.len() != x.rank() || perm.len() > 8 {
        return Err(ComputeError::InvalidArgument("permute_nd rank mismatch"));
    }
    let od: Vec<i64> = perm.iter().map(|&p| x.dims()[p] as i64).collect();
    let mut out = DenseTensor::allocate(ctx, &od, x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_permute_nd_f32(ctx.require_cpu_device()?, x, perm, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_permute_nd_f32(ctx, x, perm, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for permute_nd")),
    }
    Ok(out)
}

pub fn cat_dim(
    ctx: &ComputeContext,
    tensors: &[&DenseTensor],
    dim: usize,
) -> ComputeResult<DenseTensor> {
    if tensors.is_empty() {
        return Err(ComputeError::InvalidArgument("cat_dim requires at least 1 tensor"));
    }
    let contig: Vec<std::borrow::Cow<'_, DenseTensor>> = tensors
        .iter()
        .map(|t| t.as_contiguous(ctx))
        .collect::<ComputeResult<Vec<_>>>()?;
    let tensors: Vec<&DenseTensor> = contig.iter().map(|c| c.as_ref()).collect();
    let tensors = tensors.as_slice();
    let first = tensors[0];
    let (outer, _, inner) = outer_dim_inner(first, dim)?;
    let total_dim: usize = tensors.iter().map(|t| t.dims()[dim]).sum();
    let mut od = dims_i64(first);
    od[dim] = total_dim as i64;
    let mut out = DenseTensor::allocate(ctx, &od, first.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_cat_dim_f32(tensors, outer, total_dim, inner, dim, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_cat_dim_f32(ctx, tensors, outer, total_dim, inner, dim, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for cat_dim")),
    }
    Ok(out)
}

pub fn stack_dim(
    ctx: &ComputeContext,
    tensors: &[&DenseTensor],
    dim: usize,
) -> ComputeResult<DenseTensor> {
    if tensors.is_empty() {
        return Err(ComputeError::InvalidArgument("stack_dim requires at least 1 tensor"));
    }
    let mut unsqueezed = Vec::with_capacity(tensors.len());
    for t in tensors {
        let tc = t.as_contiguous(ctx)?;
        let mut d = dims_i64(tc.as_ref());
        if dim > d.len() {
            return Err(ComputeError::InvalidArgument("stack_dim out of range"));
        }
        d.insert(dim, 1);
        unsqueezed.push(tc.reshape(&d)?);
    }
    let refs: Vec<&DenseTensor> = unsqueezed.iter().collect();
    cat_dim(ctx, &refs, dim)
}

pub fn slice_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    start: usize,
    end: usize,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let x = x.as_ref();
    let (outer, in_dim, inner) = outer_dim_inner(x, dim)?;
    if start >= end || end > in_dim {
        return Err(ComputeError::InvalidArgument("slice_dim invalid [start, end)"));
    }
    let len = end - start;
    let mut od = dims_i64(x);
    od[dim] = len as i64;
    let mut out = DenseTensor::allocate(ctx, &od, x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_slice_dim_f32(x, outer, in_dim, inner, start, len, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_slice_dim_f32(ctx, x, outer, in_dim, inner, start, len, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for slice_dim")),
    }
    Ok(out)
}

pub fn slice_dim_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    in_dims: &[i64],
    dim: usize,
    start: usize,
    end: usize,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let dy = dy.as_ref();
    let outer: usize = in_dims[..dim].iter().map(|&d| d as usize).product::<usize>().max(1);
    let in_dim = in_dims[dim] as usize;
    let inner: usize = in_dims[dim + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let len = end - start;
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_slice_dim_bwd_f32(dy, outer, in_dim, inner, start, len, &mut dx)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_slice_dim_bwd_f32(ctx, dy, outer, in_dim, inner, start, len, &mut dx)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for slice_dim_bwd")),
    }
    Ok(dx)
}

pub fn gather_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    indices: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let indices = indices.as_contiguous(ctx)?;
    let (x, indices) = (x.as_ref(), indices.as_ref());
    let (outer, x_dim, inner) = outer_dim_inner(x, dim)?;
    let idx_dim = indices.dims()[dim];
    let mut out = DenseTensor::allocate(ctx, &dims_i64(indices), x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_gather_dim_f32(x, indices, outer, x_dim, idx_dim, inner, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_gather_dim_f32(ctx, x, indices, outer, x_dim, idx_dim, inner, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for gather_dim")),
    }
    Ok(out)
}

pub fn scatter_add_dim(
    ctx: &ComputeContext,
    out_dims: &[i64],
    dim: usize,
    indices: &DenseTensor,
    src: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let indices = indices.as_contiguous(ctx)?;
    let src = src.as_contiguous(ctx)?;
    let (indices, src) = (indices.as_ref(), src.as_ref());
    let outer: usize = out_dims[..dim].iter().map(|&d| d as usize).product::<usize>().max(1);
    let out_dim = out_dims[dim] as usize;
    let inner: usize = out_dims[dim + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let idx_dim = indices.dims()[dim];
    let mut out = DenseTensor::allocate(ctx, out_dims, src.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_scatter_add_dim_f32(src, indices, outer, out_dim, idx_dim, inner, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_scatter_add_dim_f32(ctx, src, indices, outer, out_dim, idx_dim, inner, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for scatter_add_dim")),
    }
    Ok(out)
}

pub fn index_select(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    indices: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let x = x.as_contiguous(ctx)?;
    let indices = indices.as_contiguous(ctx)?;
    let (x, indices) = (x.as_ref(), indices.as_ref());
    let (outer, x_dim, inner) = outer_dim_inner(x, dim)?;
    let n_idx = indices.numel();
    let mut od = dims_i64(x);
    od[dim] = n_idx as i64;
    let mut out = DenseTensor::allocate(ctx, &od, x.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_index_select_f32(x, indices, outer, x_dim, n_idx, inner, &mut out)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_index_select_f32(ctx, x, indices, outer, x_dim, n_idx, inner, &mut out)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for index_select")),
    }
    Ok(out)
}

pub fn index_select_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    indices: &DenseTensor,
    in_dims: &[i64],
    dim: usize,
) -> ComputeResult<DenseTensor> {
    let dy = dy.as_contiguous(ctx)?;
    let indices = indices.as_contiguous(ctx)?;
    let (dy, indices) = (dy.as_ref(), indices.as_ref());
    let io_dtype = dy.dtype();
    if io_dtype != synop_dtype::ScalarDType::F32 {
        return index_select_bwd(ctx, &dy.cast(ctx, synop_dtype::ScalarDType::F32)?, indices, in_dims, dim)?
            .cast(ctx, io_dtype);
    }
    let outer: usize = in_dims[..dim].iter().map(|&d| d as usize).product::<usize>().max(1);
    let x_dim = in_dims[dim] as usize;
    let inner: usize = in_dims[dim + 1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let n_idx = indices.numel();
    let mut dx = DenseTensor::allocate(ctx, in_dims, dy.dtype())?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => tcpu::cpu_index_select_bwd_f32(dy, indices, outer, x_dim, n_idx, inner, &mut dx)?,
        DomainDispatchMode::NativeCuda => tcuda::cuda_index_select_bwd_f32(ctx, dy, indices, outer, x_dim, n_idx, inner, &mut dx)?,
        DomainDispatchMode::HostBridged => return Err(ComputeError::InvalidArgument("unsupported device for index_select_bwd")),
    }
    Ok(dx)
}

/// Reverses the order of elements along the specified `dims` (native CUDA + parallel CPU).
pub fn flip(ctx: &ComputeContext, x: &DenseTensor, dims: &[usize]) -> ComputeResult<DenseTensor> {
    let xc = x.contiguous(ctx)?;
    let io_dtype = xc.dtype();
    if io_dtype != synop_dtype::ScalarDType::F32 {
        return flip(ctx, &xc.cast(ctx, synop_dtype::ScalarDType::F32)?, dims)?.cast(ctx, io_dtype);
    }
    let rank = xc.rank();
    let mut flip_mask = 0u64;
    for &d in dims {
        if d >= rank {
            return Err(ComputeError::InvalidArgument("flip: dim out of range"));
        }
        flip_mask ^= 1u64 << d;
    }
    let shape = xc.dims();
    let out_dims: Vec<i64> = (0..rank).map(|i| shape[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &out_dims, synop_dtype::ScalarDType::F32)?;
    let numel = xc.numel();
    if numel == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            crate::kernels::tensor_manip_cuda::cuda_flip_nd_f32(ctx, &xc, &out, flip_mask)?;
            return Ok(out);
        }
        DomainDispatchMode::HostBridged => {
            let cpu = crate::backend::shared_cpu_bridge_ctx()?;
            let xh = xc.to_device(ctx, &cpu)?;
            return flip(&cpu, &xh, dims)?.to_device(&cpu, ctx);
        }
        DomainDispatchMode::NativeCpu => {}
    }

    let s_ptr = xc.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    let mut d_arr = [1usize; 8];
    for i in 0..rank {
        d_arr[i] = shape[i];
    }
    crate::domains::parallel_for_ctx(ctx, numel, 256, move |start, end| {
        for idx in start..end {
            let mut rem = idx;
            let mut src_idx = 0usize;
            let mut stride = 1usize;
            for i in (0..rank).rev() {
                let dim = d_arr[i];
                let mut c = rem % dim;
                rem /= dim;
                if ((flip_mask >> i) & 1) != 0 {
                    c = (dim - 1) - c;
                }
                src_idx += c * stride;
                stride *= dim;
            }
            unsafe { *(d_ptr as *mut f32).add(idx) = *(s_ptr as *const f32).add(src_idx) };
        }
    });
    Ok(out)
}

/// Cyclically shifts elements along `dim` by `shift` (positive or negative).
pub fn roll(ctx: &ComputeContext, x: &DenseTensor, shift: isize, dim: usize) -> ComputeResult<DenseTensor> {
    let xc = x.contiguous(ctx)?;
    let io_dtype = xc.dtype();
    if io_dtype != synop_dtype::ScalarDType::F32 {
        return roll(ctx, &xc.cast(ctx, synop_dtype::ScalarDType::F32)?, shift, dim)?.cast(ctx, io_dtype);
    }
    let rank = xc.rank();
    if dim >= rank {
        return Err(ComputeError::InvalidArgument("roll: dim out of range"));
    }
    let shape = xc.dims();
    let out_dims: Vec<i64> = (0..rank).map(|i| shape[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &out_dims, synop_dtype::ScalarDType::F32)?;
    let numel = xc.numel();
    let dim_len = shape[dim];
    if numel == 0 || dim_len == 0 {
        return Ok(out);
    }
    let inner: usize = shape[dim + 1..rank].iter().product();
    let shift_pos = shift.rem_euclid(dim_len as isize) as usize;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            crate::kernels::tensor_manip_cuda::cuda_roll_dim_f32(ctx, &xc, &out, inner, dim_len, shift_pos)?;
            return Ok(out);
        }
        DomainDispatchMode::HostBridged => {
            let cpu = crate::backend::shared_cpu_bridge_ctx()?;
            let xh = xc.to_device(ctx, &cpu)?;
            return roll(&cpu, &xh, shift, dim)?.to_device(&cpu, ctx);
        }
        DomainDispatchMode::NativeCpu => {}
    }

    let s_ptr = xc.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    crate::domains::parallel_for_ctx(ctx, numel, 256, move |start, end| {
        for idx in start..end {
            let in_off = idx % inner;
            let tmp = idx / inner;
            let c = tmp % dim_len;
            let outer = tmp / dim_len;
            let src_c = (c + dim_len - shift_pos) % dim_len;
            unsafe { *(d_ptr as *mut f32).add(idx) = *(s_ptr as *const f32).add((outer * dim_len + src_c) * inner + in_off) };
        }
    });
    Ok(out)
}

/// Constant N-D padding (PyTorch `F.pad` convention: `pad` pairs from last dim backwards).
pub fn pad_nd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pad: &[usize],
    value: f32,
) -> ComputeResult<DenseTensor> {
    if pad.len() % 2 != 0 {
        return Err(ComputeError::InvalidArgument("pad_nd: pad length must be even"));
    }
    let xc = x.contiguous(ctx)?;
    let io_dtype = xc.dtype();
    if io_dtype != synop_dtype::ScalarDType::F32 {
        return pad_nd(ctx, &xc.cast(ctx, synop_dtype::ScalarDType::F32)?, pad, value)?.cast(ctx, io_dtype);
    }
    let rank = xc.rank();
    let n_pad_dims = pad.len() / 2;
    if n_pad_dims > rank || rank > 4 {
        return Err(ComputeError::InvalidArgument("pad_nd: supports rank <= 4 and pad pairs <= rank"));
    }
    let in_dims = xc.dims();
    let mut pb = [0usize; 4];
    let mut od = [1usize; 4];
    let mut id = [1usize; 4];
    for i in 0..rank {
        id[i] = in_dims[i];
        od[i] = in_dims[i];
    }
    for p in 0..n_pad_dims {
        let d = rank - 1 - p;
        let left = pad[p * 2];
        let right = pad[p * 2 + 1];
        pb[d] = left;
        od[d] = in_dims[d] + left + right;
    }
    let out_dims: Vec<i64> = (0..rank).map(|i| od[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &out_dims, synop_dtype::ScalarDType::F32)?;
    let out_numel = out.numel();
    if out_numel == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            crate::kernels::tensor_manip_cuda::cuda_pad_nd_f32(ctx, &xc, &out, id, od, pb, value)?;
            return Ok(out);
        }
        DomainDispatchMode::HostBridged => {
            let cpu = crate::backend::shared_cpu_bridge_ctx()?;
            let xh = xc.to_device(ctx, &cpu)?;
            return pad_nd(&cpu, &xh, pad, value)?.to_device(&cpu, ctx);
        }
        DomainDispatchMode::NativeCpu => {}
    }

    let s_ptr = xc.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    crate::domains::parallel_for_ctx(ctx, out_numel, 256, move |start, end| {
        for idx in start..end {
            let mut rem = idx;
            let mut src_idx = 0usize;
            let mut src_stride = 1usize;
            let mut in_bounds = true;
            for i in (0..rank).rev() {
                let c = rem % od[i];
                rem /= od[i];
                if c < pb[i] || c >= pb[i] + id[i] {
                    in_bounds = false;
                } else {
                    src_idx += (c - pb[i]) * src_stride;
                }
                src_stride *= id[i];
            }
            let v = if in_bounds {
                unsafe { *(s_ptr as *const f32).add(src_idx) }
            } else {
                value
            };
            unsafe { *(d_ptr as *mut f32).add(idx) = v };
        }
    });
    Ok(out)
}

/// Scalar elementwise op (`op_code`: `0=add, 1=sub, 2=rsub, 3=mul, 4=div, 5=rdiv, 6=pow`).
/// Natively executes `F32`, `BF16`, and `F16` on GPU with zero F32-cast scratch.
pub fn scalar_op(ctx: &ComputeContext, x: &DenseTensor, op_code: u64, scalar: f32) -> ComputeResult<DenseTensor> {
    let xc = x.contiguous(ctx)?;
    let io_dtype = xc.dtype();
    let mode = resolve_dispatch_mode(ctx)?;
    if mode == DomainDispatchMode::NativeCuda
        && matches!(
            io_dtype,
            ScalarDType::F32
                | ScalarDType::BF16
                | ScalarDType::F16
                | ScalarDType::F8E4M3FN
                | ScalarDType::F64
                | ScalarDType::I64
                | ScalarDType::I32
                | ScalarDType::I16
                | ScalarDType::I8
                | ScalarDType::U8
                | ScalarDType::U16
                | ScalarDType::U32
                | ScalarDType::U64
                | ScalarDType::Bool
                | ScalarDType::C32
                | ScalarDType::BC32
                | ScalarDType::C64
                | ScalarDType::C128
        )
    {
        let out_dims = dims_i64(&xc);
        let out = DenseTensor::allocate(ctx, &out_dims, io_dtype)?;
        if out.numel() > 0 {
            crate::kernels::tensor_manip_cuda::cuda_scalar_op_typed(ctx, &xc, &out, op_code, scalar)?;
        }
        return Ok(out);
    }
    if io_dtype != ScalarDType::F32 {
        return scalar_op(ctx, &xc.cast(ctx, ScalarDType::F32)?, op_code, scalar)?.cast(ctx, io_dtype);
    }
    let out_dims = dims_i64(&xc);
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if out.numel() == 0 {
        return Ok(out);
    }
    if mode == DomainDispatchMode::HostBridged {
        let cpu = crate::backend::shared_cpu_bridge_ctx()?;
        let xh = xc.to_device(ctx, &cpu)?;
        return scalar_op(&cpu, &xh, op_code, scalar)?.to_device(&cpu, ctx);
    }
    let s_ptr = xc.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    crate::domains::parallel_for_ctx(ctx, xc.numel(), 256, move |start, end| {
        for i in start..end {
            let v = unsafe { *(s_ptr as *const f32).add(i) };
            let r = match op_code {
                0 => v + scalar,
                1 => v - scalar,
                2 => scalar - v,
                3 => v * scalar,
                4 => v / scalar,
                5 => scalar / v,
                _ => v.powf(scalar),
            };
            unsafe { *(d_ptr as *mut f32).add(i) = r };
        }
    });
    Ok(out)
}

/// Repeats tensor along each dimension (`repeats.len() == x.rank()`).
/// Natively executes 2-byte (`BF16`/`F16`/`U16`/`I16`) and 4-byte (`F32`/`U32`/`I32`) dtypes on GPU.
pub fn repeat_nd(ctx: &ComputeContext, x: &DenseTensor, repeats: &[usize]) -> ComputeResult<DenseTensor> {
    let xc = x.contiguous(ctx)?;
    let rank = xc.rank();
    if repeats.len() != rank || rank > 6 {
        return Err(ComputeError::InvalidArgument("repeat_nd: repeats.len() must match rank (<= 6)"));
    }
    let io_dtype = xc.dtype();
    let dims = xc.dims();
    let mut in_d = [1usize; 6];
    let mut out_d = [1usize; 6];
    let mut out_dims = Vec::with_capacity(rank);
    for i in 0..rank {
        in_d[i] = dims[i];
        out_d[i] = dims[i] * repeats[i];
        out_dims.push(out_d[i] as i64);
    }
    let mode = resolve_dispatch_mode(ctx)?;
    if mode == DomainDispatchMode::NativeCuda && matches!(io_dtype.byte_size(), 1 | 2 | 4 | 8 | 16) {
        let out = DenseTensor::allocate(ctx, &out_dims, io_dtype)?;
        if out.numel() > 0 {
            crate::kernels::tensor_manip_cuda::cuda_repeat_nd_typed(ctx, &xc, &out, in_d, out_d)?;
        }
        return Ok(out);
    }
    if io_dtype != ScalarDType::F32 {
        return repeat_nd(ctx, &xc.cast(ctx, ScalarDType::F32)?, repeats)?.cast(ctx, io_dtype);
    }
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if out.numel() == 0 {
        return Ok(out);
    }
    if mode == DomainDispatchMode::HostBridged {
        let cpu = crate::backend::shared_cpu_bridge_ctx()?;
        let xh = xc.to_device(ctx, &cpu)?;
        return repeat_nd(&cpu, &xh, repeats)?.to_device(&cpu, ctx);
    }
    let s_ptr = xc.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    crate::domains::parallel_for_ctx(ctx, out.numel(), 256, move |start, end| {
        for idx in start..end {
            let mut rem = idx;
            let mut src_idx = 0usize;
            let mut src_stride = 1usize;
            for i in (0..rank).rev() {
                let c = rem % out_d[i];
                rem /= out_d[i];
                src_idx += (c % in_d[i]) * src_stride;
                src_stride *= in_d[i];
            }
            unsafe { *(d_ptr as *mut f32).add(idx) = *(s_ptr as *const f32).add(src_idx) };
        }
    });
    Ok(out)
}

/// Product reduction along `dim` (`F32`, `BF16`, `F16` native on GPU with FP32 accumulation).
pub fn prod_dim(ctx: &ComputeContext, x: &DenseTensor, dim: usize, keepdim: bool) -> ComputeResult<DenseTensor> {
    let xc = x.contiguous(ctx)?;
    let io_dtype = xc.dtype();
    let mode = resolve_dispatch_mode(ctx)?;
    if mode == DomainDispatchMode::NativeCuda
        && matches!(
            io_dtype,
            ScalarDType::F32
                | ScalarDType::BF16
                | ScalarDType::F16
                | ScalarDType::F8E4M3FN
                | ScalarDType::F64
                | ScalarDType::I64
                | ScalarDType::I32
                | ScalarDType::I16
                | ScalarDType::I8
                | ScalarDType::U8
                | ScalarDType::U16
                | ScalarDType::U32
                | ScalarDType::U64
                | ScalarDType::Bool
                | ScalarDType::C32
                | ScalarDType::BC32
                | ScalarDType::C64
                | ScalarDType::C128
        )
    {
        let (outer, dim_len, inner) = outer_dim_inner(&xc, dim)?;
        let out_dims = reduced_dims(&xc, dim, keepdim);
        let out = DenseTensor::allocate(ctx, &out_dims, io_dtype)?;
        if out.numel() > 0 {
            crate::kernels::tensor_manip_cuda::cuda_prod_dim_typed(ctx, &xc, &out, outer, dim_len, inner)?;
        }
        return Ok(out);
    }
    if io_dtype != ScalarDType::F32 {
        return prod_dim(ctx, &xc.cast(ctx, ScalarDType::F32)?, dim, keepdim)?.cast(ctx, io_dtype);
    }
    let (outer, dim_len, inner) = outer_dim_inner(&xc, dim)?;
    let out_dims = reduced_dims(&xc, dim, keepdim);
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if out.numel() == 0 {
        return Ok(out);
    }
    if mode == DomainDispatchMode::HostBridged {
        let cpu = crate::backend::shared_cpu_bridge_ctx()?;
        let xh = xc.to_device(ctx, &cpu)?;
        return prod_dim(&cpu, &xh, dim, keepdim)?.to_device(&cpu, ctx);
    }
    let s_ptr = xc.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    crate::domains::parallel_for_ctx(ctx, outer * inner, 64, move |start, end| {
        for gid in start..end {
            let o = gid / inner;
            let in_i = gid - o * inner;
            let base = o * dim_len * inner + in_i;
            let mut p = 1.0f32;
            for k in 0..dim_len {
                p *= unsafe { *(s_ptr as *const f32).add(base + k * inner) };
            }
            unsafe { *(d_ptr as *mut f32).add(gid) = p };
        }
    });
    Ok(out)
}

/// Argmin along `dim` (`F32`, `BF16`, `F16` native on GPU).
pub fn argmin_dim(ctx: &ComputeContext, x: &DenseTensor, dim: usize) -> ComputeResult<DenseTensor> {
    let xc = x.contiguous(ctx)?;
    let mode = resolve_dispatch_mode(ctx)?;
    if mode == DomainDispatchMode::NativeCuda
        && matches!(xc.dtype(), ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16)
    {
        let (outer, dim_len, inner) = outer_dim_inner(&xc, dim)?;
        let out_dims = reduced_dims(&xc, dim, false);
        let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
        if out.numel() > 0 {
            crate::kernels::tensor_manip_cuda::cuda_argmin_dim_typed(ctx, &xc, &out, outer, dim_len, inner)?;
        }
        return Ok(out);
    }
    let x32 = if xc.dtype() != ScalarDType::F32 {
        xc.cast(ctx, ScalarDType::F32)?
    } else {
        xc
    };
    let (outer, dim_len, inner) = outer_dim_inner(&x32, dim)?;
    let out_dims = reduced_dims(&x32, dim, false);
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if out.numel() == 0 {
        return Ok(out);
    }
    if mode == DomainDispatchMode::HostBridged {
        let cpu = crate::backend::shared_cpu_bridge_ctx()?;
        let xh = x32.to_device(ctx, &cpu)?;
        return argmin_dim(&cpu, &xh, dim)?.to_device(&cpu, ctx);
    }
    let s_ptr = x32.buffer().raw_ptr() as usize;
    let d_ptr = out.buffer().raw_ptr() as usize;
    crate::domains::parallel_for_ctx(ctx, outer * inner, 64, move |start, end| {
        for gid in start..end {
            let o = gid / inner;
            let in_i = gid - o * inner;
            let base = o * dim_len * inner + in_i;
            let mut best_v = unsafe { *(s_ptr as *const f32).add(base) };
            let mut best_k = 0usize;
            for k in 1..dim_len {
                let v = unsafe { *(s_ptr as *const f32).add(base + k * inner) };
                if v < best_v {
                    best_v = v;
                    best_k = k;
                }
            }
            unsafe { *(d_ptr as *mut f32).add(gid) = best_k as f32 };
        }
    });
    Ok(out)
}

/// Sorts elements along `dim`, returning `(sorted_values, indices)`.
/// Uses native `F32`/`BF16`/`F16` GPU SMEM bitonic sort for `dim_len <= 2048` and parallel CPU sort otherwise.
pub fn sort_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    descending: bool,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let xc = x.contiguous(ctx)?;
    let io_dtype = xc.dtype();
    let (outer, dim_len, inner) = outer_dim_inner(&xc, dim)?;
    let mode = resolve_dispatch_mode(ctx)?;
    if mode == DomainDispatchMode::NativeCuda
        && dim_len <= 2048
        && matches!(
            io_dtype,
            ScalarDType::F32
                | ScalarDType::BF16
                | ScalarDType::F16
                | ScalarDType::F8E4M3FN
                | ScalarDType::I32
                | ScalarDType::I16
                | ScalarDType::I8
                | ScalarDType::U8
                | ScalarDType::U16
                | ScalarDType::U32
                | ScalarDType::Bool
        )
    {
        let out_dims = dims_i64(&xc);
        let out_vals = DenseTensor::allocate(ctx, &out_dims, io_dtype)?;
        let out_idxs = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
        if out_vals.numel() > 0 {
            crate::kernels::tensor_manip_cuda::cuda_sort_bitonic_typed(
                ctx, &xc, &out_vals, &out_idxs, outer, dim_len, inner, descending,
            )?;
        }
        return Ok((out_vals, out_idxs));
    }
    if io_dtype != ScalarDType::F32 {
        let (v, i) = sort_dim(ctx, &xc.cast(ctx, ScalarDType::F32)?, dim, descending)?;
        return Ok((v.cast(ctx, io_dtype)?, i));
    }
    let out_dims = dims_i64(&xc);
    let out_vals = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    let out_idxs = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if out_vals.numel() == 0 {
        return Ok((out_vals, out_idxs));
    }
    if mode != DomainDispatchMode::NativeCpu {
        let cpu = crate::backend::shared_cpu_bridge_ctx()?;
        let xh = xc.to_device(ctx, &cpu)?;
        let (vh, ih) = sort_dim(&cpu, &xh, dim, descending)?;
        return Ok((vh.to_device(&cpu, ctx)?, ih.to_device(&cpu, ctx)?));
    }
    let s_ptr = xc.buffer().raw_ptr() as usize;
    let dv_ptr = out_vals.buffer().raw_ptr() as usize;
    let di_ptr = out_idxs.buffer().raw_ptr() as usize;
    crate::domains::parallel_for_ctx(ctx, outer * inner, 16, move |start, end| {
        let mut pairs: Vec<(f32, usize)> = Vec::with_capacity(dim_len);
        for slice_id in start..end {
            let o = slice_id / inner;
            let in_i = slice_id - o * inner;
            let base = o * dim_len * inner + in_i;
            pairs.clear();
            for k in 0..dim_len {
                let v = unsafe { *(s_ptr as *const f32).add(base + k * inner) };
                pairs.push((v, k));
            }
            if descending {
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            } else {
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
            for (k, &(v, idx)) in pairs.iter().enumerate() {
                let off = base + k * inner;
                unsafe {
                    *(dv_ptr as *mut f32).add(off) = v;
                    *(di_ptr as *mut f32).add(off) = idx as f32;
                }
            }
        }
    });
    Ok((out_vals, out_idxs))
}

/// GPU-native & CPU `all()` (`is_all=true`) or `any()` (`is_all=false`) reduction across all dtypes.
pub fn reduce_all_any(ctx: &ComputeContext, x: &DenseTensor, is_all: bool) -> ComputeResult<bool> {
    let xc = x.contiguous(ctx)?;
    if xc.numel() == 0 {
        return Ok(is_all);
    }
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && matches!(xc.dtype().byte_size(), 1 | 2 | 4 | 8)
    {
        return crate::kernels::tensor_manip_cuda::cuda_reduce_all_any(ctx, &xc, is_all);
    }
    let vals = xc.cast(ctx, ScalarDType::F32)?.to_f32_vec(ctx)?;
    Ok(if is_all {
        vals.iter().all(|&v| v != 0.0)
    } else {
        vals.iter().any(|&v| v != 0.0)
    })
}
