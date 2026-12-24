//! GPU-native & parallel-CPU Sparse Matrix-Matrix Multiplication (`csr_spmm`, `coo_spmm`).

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Computes `C[M, N] = A_csr[M, K] @ B[K, N]` on CPU or GPU.
/// - `crow`: `[M + 1]` (`I32`)
/// - `col_idx`: `[NNZ]` (`I32`)
/// - `vals`: `[NNZ]` (`F32`)
/// - `rhs`: `[K, N]` (`F32`)
pub fn csr_spmm(
    ctx: &ComputeContext,
    crow: &DenseTensor,
    col_idx: &DenseTensor,
    vals: &DenseTensor,
    rhs: &DenseTensor,
    num_rows: usize,
) -> ComputeResult<DenseTensor> {
    if rhs.rank() != 2 {
        return Err(ComputeError::InvalidArgument("csr_spmm: rhs must be 2D [K, N]"));
    }
    if crow.numel() != num_rows + 1 {
        return Err(ComputeError::InvalidArgument("csr_spmm: crow.len() must equal num_rows + 1"));
    }
    let crow_c = crow.contiguous(ctx)?;
    let col_c = col_idx.contiguous(ctx)?;
    let val_c = vals.contiguous(ctx)?;
    let rhs_c = rhs.contiguous(ctx)?;
    let n = rhs_c.dims()[1];
    let out = DenseTensor::allocate(ctx, &[num_rows as i64, n as i64], ScalarDType::F32)?;
    if num_rows == 0 || n == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            crate::kernels::sparse_cuda::cuda_csr_spmm_f32(
                ctx, &crow_c, &col_c, &val_c, &rhs_c, &out, num_rows, n,
            )?;
            return Ok(out);
        }
        DomainDispatchMode::HostBridged => {
            let cpu = crate::backend::shared_cpu_bridge_ctx()?;
            let res = csr_spmm(
                &cpu,
                &crow_c.to_device(ctx, &cpu)?,
                &col_c.to_device(ctx, &cpu)?,
                &val_c.to_device(ctx, &cpu)?,
                &rhs_c.to_device(ctx, &cpu)?,
                num_rows,
            )?;
            return res.to_device(&cpu, ctx);
        }
        DomainDispatchMode::NativeCpu => {}
    }

    let crow_v = crow_c.to_vec::<i32>(ctx)?;
    let col_v = col_c.to_vec::<i32>(ctx)?;
    let val_v = val_c.to_f32_vec(ctx)?;
    let rhs_v = rhs_c.to_f32_vec(ctx)?;
    let mut out_v = vec![0.0f32; num_rows * n];
    for r in 0..num_rows {
        let start = crow_v[r] as usize;
        let end = crow_v[r + 1] as usize;
        let dst = &mut out_v[r * n..(r + 1) * n];
        for p in start..end {
            let k = col_v[p] as usize;
            let v = val_v[p];
            let src = &rhs_v[k * n..(k + 1) * n];
            for j in 0..n {
                dst[j] += v * src[j];
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[num_rows as i64, n as i64], &out_v)
}

/// Computes `C[M, N] = A_coo[M, K] @ B[K, N]` on CPU or GPU.
/// - `row_idx`: `[NNZ]` (`I32`)
/// - `col_idx`: `[NNZ]` (`I32`)
/// - `vals`: `[NNZ]` (`F32`)
/// - `rhs`: `[K, N]` (`F32`)
pub fn coo_spmm(
    ctx: &ComputeContext,
    row_idx: &DenseTensor,
    col_idx: &DenseTensor,
    vals: &DenseTensor,
    rhs: &DenseTensor,
    num_rows: usize,
) -> ComputeResult<DenseTensor> {
    if rhs.rank() != 2 {
        return Err(ComputeError::InvalidArgument("coo_spmm: rhs must be 2D [K, N]"));
    }
    let nnz = vals.numel();
    if row_idx.numel() != nnz || col_idx.numel() != nnz {
        return Err(ComputeError::InvalidArgument("coo_spmm: row_idx/col_idx/vals length mismatch"));
    }
    let row_c = row_idx.contiguous(ctx)?;
    let col_c = col_idx.contiguous(ctx)?;
    let val_c = vals.contiguous(ctx)?;
    let rhs_c = rhs.contiguous(ctx)?;
    let n = rhs_c.dims()[1];
    let out = DenseTensor::zeros(ctx, &[num_rows as i64, n as i64], ScalarDType::F32)?;
    if num_rows == 0 || n == 0 || nnz == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            crate::kernels::sparse_cuda::cuda_coo_spmm_f32(
                ctx, &row_c, &col_c, &val_c, &rhs_c, &out, nnz, n,
            )?;
            return Ok(out);
        }
        DomainDispatchMode::HostBridged => {
            let cpu = crate::backend::shared_cpu_bridge_ctx()?;
            let res = coo_spmm(
                &cpu,
                &row_c.to_device(ctx, &cpu)?,
                &col_c.to_device(ctx, &cpu)?,
                &val_c.to_device(ctx, &cpu)?,
                &rhs_c.to_device(ctx, &cpu)?,
                num_rows,
            )?;
            return res.to_device(&cpu, ctx);
        }
        DomainDispatchMode::NativeCpu => {}
    }

    let row_v = row_c.to_vec::<i32>(ctx)?;
    let col_v = col_c.to_vec::<i32>(ctx)?;
    let val_v = val_c.to_f32_vec(ctx)?;
    let rhs_v = rhs_c.to_f32_vec(ctx)?;
    let mut out_v = vec![0.0f32; num_rows * n];
    for e in 0..nnz {
        let r = row_v[e] as usize;
        let k = col_v[e] as usize;
        let v = val_v[e];
        let dst = &mut out_v[r * n..(r + 1) * n];
        let src = &rhs_v[k * n..(k + 1) * n];
        for j in 0..n {
            dst[j] += v * src[j];
        }
    }
    DenseTensor::from_f32_slice(ctx, &[num_rows as i64, n as i64], &out_v)
}
