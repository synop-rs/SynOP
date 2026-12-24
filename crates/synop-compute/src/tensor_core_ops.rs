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
    let mut cur = grad.clone();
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
    BackendRegistry::global()
        .get(ctx.device_kind())?
        .binary_broadcast_typed(ctx, a, b, op)
}

pub fn binary_broadcast_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    a: &DenseTensor,
    b: &DenseTensor,
    op: BinaryBroadcastOp,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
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
    BackendRegistry::global()
        .get(ctx.device_kind())?
        .reduce_axis_typed(ctx, x, dim, keepdim, false)
}

pub fn mean_dim(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    keepdim: bool,
) -> ComputeResult<DenseTensor> {
    BackendRegistry::global()
        .get(ctx.device_kind())?
        .reduce_axis_typed(ctx, x, dim, keepdim, true)
}

pub fn sum_mean_dim_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    in_dims: &[i64],
    dim: usize,
    is_mean: bool,
) -> ComputeResult<DenseTensor> {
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
        let mut d = dims_i64(t);
        if dim > d.len() {
            return Err(ComputeError::InvalidArgument("stack_dim out of range"));
        }
        d.insert(dim, 1);
        unsqueezed.push(t.reshape(&d)?);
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
