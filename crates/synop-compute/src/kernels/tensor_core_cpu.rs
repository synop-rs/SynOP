//! Priority 1 Multi-Core CPU Kernels for Universal PyTorch Tensor Core:
//! - N-D Broadcasting (`Add`/`Sub`/`Mul`/`Div`/`Max`/`Min`, up to 8D) + unbroadcasting
//! - Unary Math (`Exp`/`Log`/`Sqrt`/`Rsqrt`/`Abs`/`Neg`/`Sin`/`Cos`/`PowScalar`/`Clamp`) + backward
//! - Comparisons (`Eq`/`Ne`/`Lt`/`Le`/`Gt`/`Ge`), `where_select`, `masked_fill`, `tril`/`triu`
//! - Axis Reductions & Scan/Sort (`sum`, `mean`, `max`, `min`, `var`, `logsumexp`, `cumsum`, `topk`) + backward
//! - N-D `permute`, `cat`, `slice`, `gather`, `scatter_add`, `index_select` + backward

use synop_hal::CpuDevice;

use crate::tensor::{ComputeError, ComputeResult, DenseTensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BinaryBroadcastOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Max = 4,
    Min = 5,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnaryMathOp {
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Abs,
    Neg,
    Sin,
    Cos,
    PowScalar(f32),
    Clamp(f32, f32),
}

impl UnaryMathOp {
    pub fn tag_and_params(self) -> (u32, f32, f32) {
        match self {
            Self::Exp => (0, 0.0, 0.0),
            Self::Log => (1, 0.0, 0.0),
            Self::Sqrt => (2, 0.0, 0.0),
            Self::Rsqrt => (3, 0.0, 0.0),
            Self::Abs => (4, 0.0, 0.0),
            Self::Neg => (5, 0.0, 0.0),
            Self::Sin => (6, 0.0, 0.0),
            Self::Cos => (7, 0.0, 0.0),
            Self::PowScalar(p) => (8, p, 0.0),
            Self::Clamp(lo, hi) => (9, lo, hi),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CmpOp {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Le = 3,
    Gt = 4,
    Ge = 5,
}

/// Precomputed NumPy/PyTorch N-D broadcasting layout (up to 8 dimensions).
#[derive(Clone, Debug)]
pub struct BroadcastPlan {
    pub rank: usize,
    pub out_dims: Vec<i64>,
    pub out_shape: [usize; 8],
    pub a_strides: [usize; 8],
    pub b_strides: [usize; 8],
    pub numel: usize,
}

impl BroadcastPlan {
    pub fn compute(a_dims: &[usize], b_dims: &[usize]) -> ComputeResult<Self> {
        let rank = a_dims.len().max(b_dims.len());
        if rank == 0 || rank > 8 {
            return Err(ComputeError::InvalidArgument("broadcast rank must be in 1..=8"));
        }
        let mut a_pad = [1usize; 8];
        let mut b_pad = [1usize; 8];
        for (i, &d) in a_dims.iter().enumerate() {
            a_pad[rank - a_dims.len() + i] = d;
        }
        for (i, &d) in b_dims.iter().enumerate() {
            b_pad[rank - b_dims.len() + i] = d;
        }

        let mut out_shape = [1usize; 8];
        let mut out_dims = Vec::with_capacity(rank);
        let mut numel = 1usize;
        for d in 0..rank {
            let da = a_pad[d];
            let db = b_pad[d];
            if da != db && da != 1 && db != 1 {
                return Err(ComputeError::InvalidArgument("incompatible shapes for broadcasting"));
            }
            let o = da.max(db);
            out_shape[d] = o;
            out_dims.push(o as i64);
            numel *= o;
        }

        let mut a_raw = [0usize; 8];
        let mut b_raw = [0usize; 8];
        let mut sa = 1usize;
        let mut sb = 1usize;
        for d in (0..rank).rev() {
            a_raw[d] = sa;
            b_raw[d] = sb;
            sa *= a_pad[d];
            sb *= b_pad[d];
        }
        let mut a_strides = [0usize; 8];
        let mut b_strides = [0usize; 8];
        for d in 0..rank {
            a_strides[d] = if a_pad[d] == 1 { 0 } else { a_raw[d] };
            b_strides[d] = if b_pad[d] == 1 { 0 } else { b_raw[d] };
        }

        Ok(Self {
            rank,
            out_dims,
            out_shape,
            a_strides,
            b_strides,
            numel,
        })
    }
}

#[inline]
fn map_bcast_idx(mut linear: usize, plan: &BroadcastPlan) -> (usize, usize) {
    let mut ia = 0usize;
    let mut ib = 0usize;
    for d in (0..plan.rank).rev() {
        let dim = plan.out_shape[d];
        let coord = linear % dim;
        linear /= dim;
        ia += coord * plan.a_strides[d];
        ib += coord * plan.b_strides[d];
    }
    (ia, ib)
}

pub fn cpu_binary_bcast_fwd_f32(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    plan: &BroadcastPlan,
    op: BinaryBroadcastOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let as_ = a.as_host_f32()?;
    let bs_ = b.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    cpu.pool().parallel_for_slice_mut(&mut os[..plan.numel], 1024, |i0, out_chunk| {
        for (k, dst) in out_chunk.iter_mut().enumerate() {
            let (ia, ib) = map_bcast_idx(i0 + k, plan);
            let av = as_[ia];
            let bv = bs_[ib];
            *dst = match op {
                BinaryBroadcastOp::Add => av + bv,
                BinaryBroadcastOp::Sub => av - bv,
                BinaryBroadcastOp::Mul => av * bv,
                BinaryBroadcastOp::Div => av / bv,
                BinaryBroadcastOp::Max => av.max(bv),
                BinaryBroadcastOp::Min => av.min(bv),
            };
        }
    });
    Ok(())
}

pub fn cpu_binary_bcast_bwd_full_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    a: &DenseTensor,
    b: &DenseTensor,
    plan: &BroadcastPlan,
    op: BinaryBroadcastOp,
    da_full: &mut DenseTensor,
    db_full: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let as_ = a.as_host_f32()?;
    let bs_ = b.as_host_f32()?;
    let das = da_full.as_host_f32_mut()?;
    let dbs = db_full.as_host_f32_mut()?;
    cpu.pool().parallel_for_2_chunks_mut(
        &mut das[..plan.numel],
        1,
        &mut dbs[..plan.numel],
        1,
        1024,
        |i, da_slot, db_slot| {
            let (ia, ib) = map_bcast_idx(i, plan);
            let g = dys[i];
            let av = as_[ia];
            let bv = bs_[ib];
            let (ga, gb) = match op {
                BinaryBroadcastOp::Add => (g, g),
                BinaryBroadcastOp::Sub => (g, -g),
                BinaryBroadcastOp::Mul => (g * bv, g * av),
                BinaryBroadcastOp::Div => (g / bv, -g * av / (bv * bv)),
                BinaryBroadcastOp::Max => {
                    if av > bv {
                        (g, 0.0)
                    } else if bv > av {
                        (0.0, g)
                    } else {
                        (0.5 * g, 0.5 * g)
                    }
                }
                BinaryBroadcastOp::Min => {
                    if av < bv {
                        (g, 0.0)
                    } else if bv < av {
                        (0.0, g)
                    } else {
                        (0.5 * g, 0.5 * g)
                    }
                }
            };
            da_slot[0] = ga;
            db_slot[0] = gb;
        },
    );
    Ok(())
}

pub fn cpu_cmp_bcast_f32(
    cpu: &CpuDevice,
    a: &DenseTensor,
    b: &DenseTensor,
    plan: &BroadcastPlan,
    op: CmpOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let as_ = a.as_host_f32()?;
    let bs_ = b.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    cpu.pool().parallel_for_slice_mut(&mut os[..plan.numel], 1024, |i0, out_chunk| {
        for (k, dst) in out_chunk.iter_mut().enumerate() {
            let (ia, ib) = map_bcast_idx(i0 + k, plan);
            let av = as_[ia];
            let bv = bs_[ib];
            let cond = match op {
                CmpOp::Eq => av == bv,
                CmpOp::Ne => av != bv,
                CmpOp::Lt => av < bv,
                CmpOp::Le => av <= bv,
                CmpOp::Gt => av > bv,
                CmpOp::Ge => av >= bv,
            };
            *dst = if cond { 1.0 } else { 0.0 };
        }
    });
    Ok(())
}

pub fn cpu_unary_math_fwd_f32(
    cpu: &CpuDevice,
    x: &DenseTensor,
    op: UnaryMathOp,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let n = xs.len();
    cpu.pool().parallel_for_slice_mut(&mut os[..n], 1024, |i0, out_chunk| {
        for (k, dst) in out_chunk.iter_mut().enumerate() {
            let v = xs[i0 + k];
            *dst = match op {
                UnaryMathOp::Exp => v.exp(),
                UnaryMathOp::Log => v.ln(),
                UnaryMathOp::Sqrt => v.sqrt(),
                UnaryMathOp::Rsqrt => 1.0f32 / v.sqrt(),
                UnaryMathOp::Abs => v.abs(),
                UnaryMathOp::Neg => -v,
                UnaryMathOp::Sin => v.sin(),
                UnaryMathOp::Cos => v.cos(),
                UnaryMathOp::PowScalar(p) => v.powf(p),
                UnaryMathOp::Clamp(lo, hi) => v.clamp(lo, hi),
            };
        }
    });
    Ok(())
}

pub fn cpu_unary_math_bwd_f32(
    cpu: &CpuDevice,
    dy: &DenseTensor,
    x: &DenseTensor,
    op: UnaryMathOp,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let n = xs.len();
    cpu.pool().parallel_for_slice_mut(&mut dxs[..n], 1024, |i0, dx_chunk| {
        for (k, dst) in dx_chunk.iter_mut().enumerate() {
            let i = i0 + k;
            let g = dys[i];
            let v = xs[i];
            *dst = match op {
                UnaryMathOp::Exp => g * v.exp(),
                UnaryMathOp::Log => g / v,
                UnaryMathOp::Sqrt => g / (2.0 * v.sqrt()),
                UnaryMathOp::Rsqrt => -0.5 * g / (v * v.sqrt()),
                UnaryMathOp::Abs => {
                    if v > 0.0 {
                        g
                    } else if v < 0.0 {
                        -g
                    } else {
                        0.0
                    }
                }
                UnaryMathOp::Neg => -g,
                UnaryMathOp::Sin => g * v.cos(),
                UnaryMathOp::Cos => -g * v.sin(),
                UnaryMathOp::PowScalar(p) => g * p * v.powf(p - 1.0),
                UnaryMathOp::Clamp(lo, hi) => {
                    if v >= lo && v <= hi {
                        g
                    } else {
                        0.0
                    }
                }
            };
        }
    });
    Ok(())
}

pub fn cpu_where_select_f32(
    mask: &DenseTensor,
    x: &DenseTensor,
    y: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let ys = y.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let n = os.len();
    let n_threads = if n >= 32_768 {
        std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1).clamp(1, 16)
    } else {
        1
    };
    let chunk = n.div_ceil(n_threads).max(1);
    if matches!(mask.dtype(), synop_dtype::ScalarDType::Bool | synop_dtype::ScalarDType::U8) {
        let mb = mask.as_host_bytes()?;
        std::thread::scope(|s| {
            for (((mc, xc), yc), oc) in mb.chunks(chunk).zip(xs.chunks(chunk)).zip(ys.chunks(chunk)).zip(os.chunks_mut(chunk)) {
                s.spawn(move || {
                    for i in 0..oc.len() {
                        oc[i] = if mc[i] != 0 { xc[i] } else { yc[i] };
                    }
                });
            }
        });
        return Ok(());
    }
    let ms = mask.as_host_f32()?;
    std::thread::scope(|s| {
        for (((mc, xc), yc), oc) in ms.chunks(chunk).zip(xs.chunks(chunk)).zip(ys.chunks(chunk)).zip(os.chunks_mut(chunk)) {
            s.spawn(move || {
                for i in 0..oc.len() {
                    oc[i] = if mc[i] != 0.0 { xc[i] } else { yc[i] };
                }
            });
        }
    });
    Ok(())
}

pub fn cpu_where_select_bwd_f32(
    dy: &DenseTensor,
    mask: &DenseTensor,
    dx: &mut DenseTensor,
    dy_in: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let ms = mask.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let dyis = dy_in.as_host_f32_mut()?;
    for i in 0..dys.len() {
        if ms[i] != 0.0 {
            dxs[i] = dys[i];
            dyis[i] = 0.0;
        } else {
            dxs[i] = 0.0;
            dyis[i] = dys[i];
        }
    }
    Ok(())
}

pub fn cpu_masked_fill_f32(
    x: &DenseTensor,
    mask: &DenseTensor,
    value: f32,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let ms = mask.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    for i in 0..os.len() {
        os[i] = if ms[i] != 0.0 { value } else { xs[i] };
    }
    Ok(())
}

pub fn cpu_tril_triu_f32(
    x: &DenseTensor,
    diagonal: i32,
    upper: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let r = x.rank();
    let rows = x.dims()[r - 2];
    let cols = x.dims()[r - 1];
    let batches = x.numel() / (rows * cols);
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    for b in 0..batches {
        let base = b * rows * cols;
        for i in 0..rows {
            for j in 0..cols {
                let diff = (j as i32) - (i as i32);
                let keep = if upper { diff >= diagonal } else { diff <= diagonal };
                os[base + i * cols + j] = if keep { xs[base + i * cols + j] } else { 0.0 };
            }
        }
    }
    Ok(())
}

// ============================================================================
// Axis Reductions, Var, LogSumExp, CumSum & TopK
// ============================================================================

pub fn cpu_reduce_sum_mean_f32(
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    is_mean: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let inv = if is_mean { 1.0f64 / dim_size as f64 } else { 1.0f64 };
    for o in 0..outer {
        for i in 0..inner {
            let mut acc = 0.0f64;
            for d in 0..dim_size {
                acc += xs[(o * dim_size + d) * inner + i] as f64;
            }
            os[o * inner + i] = (acc * inv) as f32;
        }
    }
    Ok(())
}

pub fn cpu_reduce_sum_mean_bwd_f32(
    dy: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    is_mean: bool,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let scale = if is_mean { 1.0f32 / dim_size as f32 } else { 1.0f32 };
    for o in 0..outer {
        for d in 0..dim_size {
            let base = (o * dim_size + d) * inner;
            for i in 0..inner {
                dxs[base + i] = dys[o * inner + i] * scale;
            }
        }
    }
    Ok(())
}

pub fn cpu_reduce_max_min_f32(
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    is_max: bool,
    vals: &mut DenseTensor,
    indices: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let vs = vals.as_host_f32_mut()?;
    let idxs = indices.as_host_u32_mut()?;
    for o in 0..outer {
        for i in 0..inner {
            let mut best_v = xs[(o * dim_size) * inner + i];
            let mut best_d = 0u32;
            for d in 1..dim_size {
                let v = xs[(o * dim_size + d) * inner + i];
                let better = if is_max { v > best_v } else { v < best_v };
                if better {
                    best_v = v;
                    best_d = d as u32;
                }
            }
            vs[o * inner + i] = best_v;
            idxs[o * inner + i] = best_d;
        }
    }
    Ok(())
}

pub fn cpu_reduce_max_min_bwd_f32(
    dy: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let idxs = indices.as_host_u32()?;
    let dxs = dx.as_host_f32_mut()?;
    dxs.fill(0.0);
    for o in 0..outer {
        for i in 0..inner {
            let d = idxs[o * inner + i] as usize;
            dxs[(o * dim_size + d) * inner + i] = dys[o * inner + i];
        }
    }
    Ok(())
}

pub fn cpu_var_dim_fwd_f32(
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    unbiased: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    let denom = if unbiased && dim_size > 1 {
        (dim_size - 1) as f64
    } else {
        dim_size as f64
    };
    for o in 0..outer {
        for i in 0..inner {
            let mut mean = 0.0f64;
            for d in 0..dim_size {
                mean += xs[(o * dim_size + d) * inner + i] as f64;
            }
            mean /= dim_size as f64;
            let mut sq = 0.0f64;
            for d in 0..dim_size {
                let diff = xs[(o * dim_size + d) * inner + i] as f64 - mean;
                sq += diff * diff;
            }
            os[o * inner + i] = (sq / denom) as f32;
        }
    }
    Ok(())
}

pub fn cpu_var_dim_bwd_f32(
    dy: &DenseTensor,
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    unbiased: bool,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    let denom = if unbiased && dim_size > 1 {
        (dim_size - 1) as f64
    } else {
        dim_size as f64
    };
    for o in 0..outer {
        for i in 0..inner {
            let mut mean = 0.0f64;
            for d in 0..dim_size {
                mean += xs[(o * dim_size + d) * inner + i] as f64;
            }
            mean /= dim_size as f64;
            let g = dys[o * inner + i] as f64 * (2.0 / denom);
            for d in 0..dim_size {
                let idx = (o * dim_size + d) * inner + i;
                dxs[idx] = (g * (xs[idx] as f64 - mean)) as f32;
            }
        }
    }
    Ok(())
}

pub fn cpu_logsumexp_dim_fwd_f32(
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    for o in 0..outer {
        for i in 0..inner {
            let mut mx = f64::NEG_INFINITY;
            for d in 0..dim_size {
                mx = mx.max(xs[(o * dim_size + d) * inner + i] as f64);
            }
            if mx == f64::NEG_INFINITY {
                os[o * inner + i] = f32::NEG_INFINITY;
                continue;
            }
            let mut se = 0.0f64;
            for d in 0..dim_size {
                se += ((xs[(o * dim_size + d) * inner + i] as f64) - mx).exp();
            }
            os[o * inner + i] = (mx + se.ln()) as f32;
        }
    }
    Ok(())
}

pub fn cpu_logsumexp_dim_bwd_f32(
    dy: &DenseTensor,
    x: &DenseTensor,
    lse: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let xs = x.as_host_f32()?;
    let lses = lse.as_host_f32()?;
    let dxs = dx.as_host_f32_mut()?;
    for o in 0..outer {
        for i in 0..inner {
            let g = dys[o * inner + i] as f64;
            let l = lses[o * inner + i] as f64;
            for d in 0..dim_size {
                let idx = (o * dim_size + d) * inner + i;
                dxs[idx] = (g * ((xs[idx] as f64) - l).exp()) as f32;
            }
        }
    }
    Ok(())
}

pub fn cpu_cumsum_dim_f32(
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    reverse: bool,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let os = out.as_host_f32_mut()?;
    for o in 0..outer {
        for i in 0..inner {
            let mut acc = 0.0f64;
            if !reverse {
                for d in 0..dim_size {
                    let idx = (o * dim_size + d) * inner + i;
                    acc += xs[idx] as f64;
                    os[idx] = acc as f32;
                }
            } else {
                for d in (0..dim_size).rev() {
                    let idx = (o * dim_size + d) * inner + i;
                    acc += xs[idx] as f64;
                    os[idx] = acc as f32;
                }
            }
        }
    }
    Ok(())
}

pub fn cpu_topk_dim_f32(
    x: &DenseTensor,
    outer: usize,
    dim_size: usize,
    inner: usize,
    k: usize,
    largest: bool,
    vals: &mut DenseTensor,
    indices: &mut DenseTensor,
) -> ComputeResult<()> {
    let xs = x.as_host_f32()?;
    let vs = vals.as_host_f32_mut()?;
    let idxs = indices.as_host_u32_mut()?;
    let mut pairs: Vec<(f32, u32)> = Vec::with_capacity(dim_size);
    for o in 0..outer {
        for i in 0..inner {
            pairs.clear();
            for d in 0..dim_size {
                pairs.push((xs[(o * dim_size + d) * inner + i], d as u32));
            }
            if largest {
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            } else {
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            }
            for j in 0..k {
                let dst = (o * k + j) * inner + i;
                vs[dst] = pairs[j].0;
                idxs[dst] = pairs[j].1;
            }
        }
    }
    Ok(())
}

// ============================================================================
// N-D Permute, Cat, Slice, Gather, ScatterAdd, IndexSelect
// ============================================================================

pub fn cpu_permute_nd_f32(
    cpu: &CpuDevice,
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
    let mut mapped_strides = [0usize; 8];
    let mut out_shape = [1usize; 8];
    for d in 0..rank {
        mapped_strides[d] = in_strides[perm[d]];
        out_shape[d] = out_dims[d];
    }
    let elem_bytes = x.dtype().byte_size();
    let n = out.numel();
    let xs = x.as_host_bytes()?;
    let os = out.as_host_bytes_mut()?;
    cpu.pool()
        .parallel_for_chunks_mut(&mut os[..n * elem_bytes], elem_bytes, 1024, |i, dst_elem| {
            let mut rem = i;
            let mut src_idx = 0usize;
            for d in (0..rank).rev() {
                let c = rem % out_shape[d];
                rem /= out_shape[d];
                src_idx += c * mapped_strides[d];
            }
            let sb = src_idx * elem_bytes;
            dst_elem.copy_from_slice(&xs[sb..sb + elem_bytes]);
        });
    Ok(())
}

pub fn cpu_cat_dim_f32(
    tensors: &[&DenseTensor],
    outer: usize,
    total_dim: usize,
    inner: usize,
    dim: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let elem_bytes = out.dtype().byte_size();
    let os = out.as_host_bytes_mut()?;
    let mut offset = 0usize;
    for t in tensors {
        let d_len = t.dims()[dim];
        let ts = t.as_host_bytes()?;
        let row_bytes = d_len * inner * elem_bytes;
        for o in 0..outer {
            let src_base = o * row_bytes;
            let dst_base = (o * total_dim + offset) * inner * elem_bytes;
            os[dst_base..dst_base + row_bytes].copy_from_slice(&ts[src_base..src_base + row_bytes]);
        }
        offset += d_len;
    }
    Ok(())
}

pub fn cpu_slice_dim_f32(
    x: &DenseTensor,
    outer: usize,
    in_dim: usize,
    inner: usize,
    start: usize,
    len: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let elem_bytes = x.dtype().byte_size();
    let xs = x.as_host_bytes()?;
    let os = out.as_host_bytes_mut()?;
    let chunk_bytes = len * inner * elem_bytes;
    for o in 0..outer {
        let src_base = (o * in_dim + start) * inner * elem_bytes;
        let dst_base = o * chunk_bytes;
        os[dst_base..dst_base + chunk_bytes]
            .copy_from_slice(&xs[src_base..src_base + chunk_bytes]);
    }
    Ok(())
}

pub fn cpu_slice_dim_bwd_f32(
    dy: &DenseTensor,
    outer: usize,
    in_dim: usize,
    inner: usize,
    start: usize,
    len: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let elem_bytes = dy.dtype().byte_size();
    let dys = dy.as_host_bytes()?;
    let dxs = dx.as_host_bytes_mut()?;
    dxs.fill(0);
    let chunk_bytes = len * inner * elem_bytes;
    for o in 0..outer {
        let src_base = o * chunk_bytes;
        let dst_base = (o * in_dim + start) * inner * elem_bytes;
        dxs[dst_base..dst_base + chunk_bytes]
            .copy_from_slice(&dys[src_base..src_base + chunk_bytes]);
    }
    Ok(())
}

pub fn cpu_gather_dim_f32(
    x: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    x_dim: usize,
    idx_dim: usize,
    inner: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let elem_bytes = x.dtype().byte_size();
    let xs = x.as_host_bytes()?;
    let idxs = indices.as_host_u32()?;
    let os = out.as_host_bytes_mut()?;
    for o in 0..outer {
        for d in 0..idx_dim {
            for i in 0..inner {
                let p = (o * idx_dim + d) * inner + i;
                let g = idxs[p] as usize;
                let sb = ((o * x_dim + g) * inner + i) * elem_bytes;
                let db = p * elem_bytes;
                os[db..db + elem_bytes].copy_from_slice(&xs[sb..sb + elem_bytes]);
            }
        }
    }
    Ok(())
}

pub fn cpu_scatter_add_dim_f32(
    src: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    out_dim: usize,
    idx_dim: usize,
    inner: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let ss = src.as_host_f32()?;
    let idxs = indices.as_host_u32()?;
    let os = out.as_host_f32_mut()?;
    os.fill(0.0);
    for o in 0..outer {
        for d in 0..idx_dim {
            for i in 0..inner {
                let p = (o * idx_dim + d) * inner + i;
                let dst_d = idxs[p] as usize;
                os[(o * out_dim + dst_d) * inner + i] += ss[p];
            }
        }
    }
    Ok(())
}

pub fn cpu_index_select_f32(
    x: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    x_dim: usize,
    n_idx: usize,
    inner: usize,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let elem_bytes = x.dtype().byte_size();
    let xs = x.as_host_bytes()?;
    let idxs = indices.as_host_u32()?;
    let os = out.as_host_bytes_mut()?;
    let row_bytes = inner * elem_bytes;
    for o in 0..outer {
        for j in 0..n_idx {
            let src_d = idxs[j] as usize;
            let src_base = (o * x_dim + src_d) * row_bytes;
            let dst_base = (o * n_idx + j) * row_bytes;
            os[dst_base..dst_base + row_bytes]
                .copy_from_slice(&xs[src_base..src_base + row_bytes]);
        }
    }
    Ok(())
}

pub fn cpu_index_select_bwd_f32(
    dy: &DenseTensor,
    indices: &DenseTensor,
    outer: usize,
    x_dim: usize,
    n_idx: usize,
    inner: usize,
    dx: &mut DenseTensor,
) -> ComputeResult<()> {
    let dys = dy.as_host_f32()?;
    let idxs = indices.as_host_u32()?;
    let dxs = dx.as_host_f32_mut()?;
    dxs.fill(0.0);
    for o in 0..outer {
        for j in 0..n_idx {
            let dst_d = idxs[j] as usize;
            let src_base = (o * n_idx + j) * inner;
            let dst_base = (o * x_dim + dst_d) * inner;
            for i in 0..inner {
                dxs[dst_base + i] += dys[src_base + i];
            }
        }
    }
    Ok(())
}
