//! GPU-native & parallel-CPU Sparse Matrix-Matrix Multiplication (`csr_spmm`, `coo_spmm`)
//! supporting native `F32`, `BF16`, and `F16` (with FP32 accumulation).

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Computes `C[M, N] = A_csr[M, K] @ B[K, N]` on CPU or GPU (`F32`, `BF16`, `F16` native on GPU).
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
    let rhs_c = rhs.contiguous(ctx)?;
    let io_dtype = rhs_c.dtype();
    let val_c = if vals.dtype() == io_dtype {
        vals.contiguous(ctx)?
    } else {
        vals.contiguous(ctx)?.cast(ctx, io_dtype)?
    };
    let n = rhs_c.dims()[1];
    let out_dt = if matches!(io_dtype, ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16 | ScalarDType::F8E4M3FN) {
        io_dtype
    } else {
        ScalarDType::F32
    };
    let out = DenseTensor::allocate(ctx, &[num_rows as i64, n as i64], out_dt)?;
    if num_rows == 0 || n == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            if matches!(io_dtype, ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16 | ScalarDType::F8E4M3FN) {
                crate::kernels::sparse_cuda::cuda_csr_spmm_typed(
                    ctx, &crow_c, &col_c, &val_c, &rhs_c, &out, num_rows, n,
                )?;
                return Ok(out);
            }
            let v32 = val_c.cast(ctx, ScalarDType::F32)?;
            let r32 = rhs_c.cast(ctx, ScalarDType::F32)?;
            let o32 = DenseTensor::allocate(ctx, &[num_rows as i64, n as i64], ScalarDType::F32)?;
            crate::kernels::sparse_cuda::cuda_csr_spmm_typed(
                ctx, &crow_c, &col_c, &v32, &r32, &o32, num_rows, n,
            )?;
            return o32.cast(ctx, io_dtype);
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
    let val_v = val_c.cast(ctx, ScalarDType::F32)?.to_f32_vec(ctx)?;
    let rhs_v = rhs_c.cast(ctx, ScalarDType::F32)?.to_f32_vec(ctx)?;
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
    let res_f32 = DenseTensor::from_f32_slice(ctx, &[num_rows as i64, n as i64], &out_v)?;
    if io_dtype == ScalarDType::F32 {
        Ok(res_f32)
    } else {
        res_f32.cast(ctx, io_dtype)
    }
}

/// Computes `C[M, N] = A_coo[M, K] @ B[K, N]` on CPU or GPU (`F32`, `BF16`, `F16` native on GPU).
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
    let rhs_c = rhs.contiguous(ctx)?;
    let io_dtype = rhs_c.dtype();
    let val_c = if vals.dtype() == io_dtype {
        vals.contiguous(ctx)?
    } else {
        vals.contiguous(ctx)?.cast(ctx, io_dtype)?
    };
    let n = rhs_c.dims()[1];
    let out_f32 = DenseTensor::zeros(ctx, &[num_rows as i64, n as i64], ScalarDType::F32)?;
    if num_rows == 0 || n == 0 || nnz == 0 {
        return if io_dtype == ScalarDType::F32 {
            Ok(out_f32)
        } else {
            out_f32.cast(ctx, io_dtype)
        };
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let (v_use, r_use) = if matches!(io_dtype, ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::F16 | ScalarDType::F8E4M3FN) {
                (val_c, rhs_c)
            } else {
                (val_c.cast(ctx, ScalarDType::F32)?, rhs_c.cast(ctx, ScalarDType::F32)?)
            };
            crate::kernels::sparse_cuda::cuda_coo_spmm_typed_to_f32(
                ctx, &row_c, &col_c, &v_use, &r_use, &out_f32, nnz, n,
            )?;
            return if io_dtype == ScalarDType::F32 {
                Ok(out_f32)
            } else {
                out_f32.cast(ctx, io_dtype)
            };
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
    let val_v = val_c.cast(ctx, ScalarDType::F32)?.to_f32_vec(ctx)?;
    let rhs_v = rhs_c.cast(ctx, ScalarDType::F32)?.to_f32_vec(ctx)?;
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
    let res_f32 = DenseTensor::from_f32_slice(ctx, &[num_rows as i64, n as i64], &out_v)?;
    if io_dtype == ScalarDType::F32 {
        Ok(res_f32)
    } else {
        res_f32.cast(ctx, io_dtype)
    }
}
