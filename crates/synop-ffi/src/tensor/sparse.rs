//! Sparse matrix C99 ABI (`CSR`, `COO`, `CSC`, `BSR`).

use core::ptr::NonNull;
use synop_tensor::{BsrMatrix, CooMatrix, CsrMatrix};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, SynopStatus,
    SYNOP_ERR_INVALID_ARG,
};
use crate::{cpu_ctx, SynopTensorHandle};

use super::types::{
    SynopBsrMatrixHandle, SynopCooMatrixHandle, SynopCscMatrixHandle, SynopCsrMatrixHandle,
    from_l2, map_tensor_err, to_l2,
};

// ============================================================================
// 4. Sparse Matrices (`CSR`, `COO`, `CSC`, `BSR`)
// ============================================================================

/// Builds a `SynopCsrMatrixHandle` from a 2D dense tensor, pruning entries with `|x| <= eps`.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_from_dense(
    dense: *const SynopTensorHandle,
    eps: f32,
    out_handle: *mut *mut SynopCsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hd = require_non_null(dense, "dense")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !eps.is_finite() || eps < 0.0 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("csr_from_dense eps must be finite and >= 0, got {eps}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let csr = CsrMatrix::from_dense(&ctx, &to_l2(hd), eps).map_err(map_tensor_err)?;
        *out_slot = SynopCsrMatrixHandle::into_raw(csr);
        Ok(())
    })
}

/// Frees a `SynopCsrMatrixHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_sparse_csr_free(handle: *mut SynopCsrMatrixHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopCsrMatrixHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries `(rows, cols)` of a CSR matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_shape(
    handle: *const SynopCsrMatrixHandle,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null_mut(out_rows, "out_rows")?;
        let c = require_non_null_mut(out_cols, "out_cols")?;
        *r = h.inner.rows;
        *c = h.inner.cols;
        Ok(())
    })
}

/// Queries the stored nonzero count (`nnz`) of a CSR matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_nnz(
    handle: *const SynopCsrMatrixHandle,
    out_nnz: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_nnz, "out_nnz")?;
        *out = h.inner.nnz();
        Ok(())
    })
}

/// Returns the transpose `A^T` as a newly allocated CSR matrix handle.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_transpose(
    handle: *const SynopCsrMatrixHandle,
    out_handle: *mut *mut SynopCsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopCsrMatrixHandle::into_raw(h.inner.transpose());
        Ok(())
    })
}

/// Converts a CSR matrix into a newly allocated CSC matrix handle.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_to_csc(
    handle: *const SynopCsrMatrixHandle,
    out_handle: *mut *mut SynopCscMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopCscMatrixHandle::into_raw(h.inner.to_csc());
        Ok(())
    })
}

/// Computes Sparse-Dense Matrix Multiply `Y = A_csr @ rhs`.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_spmm(
    handle: *const SynopCsrMatrixHandle,
    rhs: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hr = require_non_null(rhs, "rhs")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.spmm(&ctx, &to_l2(hr)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Computes Sparse-Dense Matrix-Vector product `y = A_csr @ x`.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_spmv(
    handle: *const SynopCsrMatrixHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.spmv(&ctx, &to_l2(hx)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Computes Sampled Dense-Dense Matrix Multiplication `S = A_pattern * (lhs @ rhs^T)`.
#[no_mangle]
pub extern "C" fn synop_sparse_csr_sddmm(
    handle: *const SynopCsrMatrixHandle,
    lhs: *const SynopTensorHandle,
    rhs: *const SynopTensorHandle,
    out_handle: *mut *mut SynopCsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hl = require_non_null(lhs, "lhs")?;
        let hr = require_non_null(rhs, "rhs")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .sddmm(&ctx, &to_l2(hl), &to_l2(hr))
            .map_err(map_tensor_err)?;
        *out_slot = SynopCsrMatrixHandle::into_raw(out);
        Ok(())
    })
}

/// Creates a `SynopCooMatrixHandle` from coordinate triplets `(row_indices, col_indices, values)`.
#[no_mangle]
pub extern "C" fn synop_sparse_coo_new(
    rows: usize,
    cols: usize,
    row_indices: *const i32,
    col_indices: *const i32,
    values: *const f32,
    nnz: usize,
    out_handle: *mut *mut SynopCooMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let r_idx = require_slice(row_indices, nnz, "row_indices")?;
        let c_idx = require_slice(col_indices, nnz, "col_indices")?;
        let vals = require_slice(values, nnz, "values")?;
        let coo = CooMatrix::new(rows, cols, r_idx.to_vec(), c_idx.to_vec(), vals.to_vec())
            .map_err(map_tensor_err)?;
        *out_slot = SynopCooMatrixHandle::into_raw(coo);
        Ok(())
    })
}

/// Frees a `SynopCooMatrixHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_sparse_coo_free(handle: *mut SynopCooMatrixHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopCooMatrixHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries `(rows, cols)` of a COO matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_coo_shape(
    handle: *const SynopCooMatrixHandle,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null_mut(out_rows, "out_rows")?;
        let c = require_non_null_mut(out_cols, "out_cols")?;
        *r = h.inner.rows;
        *c = h.inner.cols;
        Ok(())
    })
}

/// Queries the nonzero count (`nnz`) of a COO matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_coo_nnz(
    handle: *const SynopCooMatrixHandle,
    out_nnz: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_nnz, "out_nnz")?;
        *out = h.inner.nnz();
        Ok(())
    })
}

/// Converts a COO matrix into a newly allocated CSR matrix handle.
#[no_mangle]
pub extern "C" fn synop_sparse_coo_to_csr(
    handle: *const SynopCooMatrixHandle,
    out_handle: *mut *mut SynopCsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopCsrMatrixHandle::into_raw(h.inner.to_csr());
        Ok(())
    })
}

/// Constructs a CSC matrix handle from an existing CSR matrix handle.
#[no_mangle]
pub extern "C" fn synop_sparse_csc_from_csr(
    csr: *const SynopCsrMatrixHandle,
    out_handle: *mut *mut SynopCscMatrixHandle,
) -> SynopStatus {
    synop_sparse_csr_to_csc(csr, out_handle)
}

/// Frees a `SynopCscMatrixHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_sparse_csc_free(handle: *mut SynopCscMatrixHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopCscMatrixHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries `(nrows, ncols)` of a CSC matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_csc_shape(
    handle: *const SynopCscMatrixHandle,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null_mut(out_rows, "out_rows")?;
        let c = require_non_null_mut(out_cols, "out_cols")?;
        *r = h.inner.nrows;
        *c = h.inner.ncols;
        Ok(())
    })
}

/// Queries the nonzero count (`nnz`) of a CSC matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_csc_nnz(
    handle: *const SynopCscMatrixHandle,
    out_nnz: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_nnz, "out_nnz")?;
        *out = h.inner.nnz();
        Ok(())
    })
}

/// Computes `Y = A_csc @ x`.
#[no_mangle]
pub extern "C" fn synop_sparse_csc_spmm(
    handle: *const SynopCscMatrixHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.spmm(&ctx, &to_l2(hx)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Constructs a Block Sparse Row (`BSR`) matrix handle.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_sparse_bsr_new(
    block_rows: usize,
    block_cols: usize,
    block_r: usize,
    block_c: usize,
    row_ptr: *const u32,
    row_ptr_len: usize,
    col_idx: *const u32,
    col_idx_len: usize,
    blocks: *const f32,
    blocks_len: usize,
    out_handle: *mut *mut SynopBsrMatrixHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let rp = require_slice(row_ptr, row_ptr_len, "row_ptr")?;
        let ci = require_slice(col_idx, col_idx_len, "col_idx")?;
        let bl = require_slice(blocks, blocks_len, "blocks")?;
        let rp_usize: Vec<usize> = rp.iter().map(|&v| v as usize).collect();
        let ci_usize: Vec<usize> = ci.iter().map(|&v| v as usize).collect();
        let bsr = BsrMatrix::new(
            block_rows,
            block_cols,
            block_r,
            block_c,
            rp_usize,
            ci_usize,
            bl.to_vec(),
        )
        .map_err(map_tensor_err)?;
        *out_slot = SynopBsrMatrixHandle::into_raw(bsr);
        Ok(())
    })
}

/// Frees a `SynopBsrMatrixHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_sparse_bsr_free(handle: *mut SynopBsrMatrixHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopBsrMatrixHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries logical dense shape `(block_rows * block_r, block_cols * block_c)` of a BSR matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_bsr_shape(
    handle: *const SynopBsrMatrixHandle,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let r = require_non_null_mut(out_rows, "out_rows")?;
        let c = require_non_null_mut(out_cols, "out_cols")?;
        *r = h.inner.block_rows * h.inner.block_r;
        *c = h.inner.block_cols * h.inner.block_c;
        Ok(())
    })
}

/// Queries the total stored scalar count (`num_blocks * block_r * block_c`) of a BSR matrix.
#[no_mangle]
pub extern "C" fn synop_sparse_bsr_nnz(
    handle: *const SynopBsrMatrixHandle,
    out_nnz: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_nnz, "out_nnz")?;
        *out = h.inner.blocks.len();
        Ok(())
    })
}

/// Computes Block-Sparse Matrix Multiply `Y = A_bsr @ x`.
#[no_mangle]
pub extern "C" fn synop_sparse_bsr_spmm(
    handle: *const SynopBsrMatrixHandle,
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.spmm(&ctx, &to_l2(hx)).map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}
