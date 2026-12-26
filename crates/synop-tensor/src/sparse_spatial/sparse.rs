use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::{DeviceBuffer, DeviceHandle, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::linalg::exact::LinearOperator;
use crate::meta::{Tensor, TensorError, TensorResult};

use super::backend::{SparseSpatialBackendRegistry, L2_SPARSE_GRAPH_CUDA_SRC};

fn to_i32_bytes(v: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// Device-resident CSR index/value tensors cached once per [`DeviceHandle`] (0 per-call H2D copies!).
pub struct CsrDeviceBuffers {
    pub crow_t: DenseTensor,
    pub col_t: DenseTensor,
    pub val_t: DenseTensor,
}

/// Coordinate-list (COO) sparse matrix (`[rows, cols]`).
#[derive(Debug, Clone)]
pub struct CooMatrix {
    pub rows: usize,
    pub cols: usize,
    pub row_indices: Vec<i32>,
    pub col_indices: Vec<i32>,
    pub values: Vec<f32>,
}

impl CooMatrix {
    pub fn new(
        rows: usize,
        cols: usize,
        row_indices: Vec<i32>,
        col_indices: Vec<i32>,
        values: Vec<f32>,
    ) -> TensorResult<Self> {
        if row_indices.len() != col_indices.len() || row_indices.len() != values.len() {
            return Err(TensorError::InvalidArgument("COO index/value length mismatch"));
        }
        for (&r, &c) in row_indices.iter().zip(col_indices.iter()) {
            if r < 0 || (r as usize) >= rows || c < 0 || (c as usize) >= cols {
                return Err(TensorError::InvalidArgument("COO index out of bounds"));
            }
        }
        Ok(Self {
            rows,
            cols,
            row_indices,
            col_indices,
            values,
        })
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Converts COO -> canonical sorted CSR (merging duplicate `(r, c)` entries by summation).
    pub fn to_csr(&self) -> CsrMatrix {
        let mut triples: Vec<(usize, usize, f32)> = self
            .row_indices
            .iter()
            .zip(self.col_indices.iter())
            .zip(self.values.iter())
            .map(|((&r, &c), &v)| (r as usize, c as usize, v))
            .collect();
        triples.sort_by_key(|&(r, c, _)| (r, c));

        let mut crow = vec![0i32; self.rows + 1];
        let mut col_indices = Vec::with_capacity(triples.len());
        let mut values = Vec::with_capacity(triples.len());
        let mut prev: Option<(usize, usize)> = None;
        for (r, c, v) in triples {
            if prev == Some((r, c)) {
                if let Some(last) = values.last_mut() {
                    *last += v;
                }
            } else {
                col_indices.push(c as i32);
                values.push(v);
                crow[r + 1] += 1;
                prev = Some((r, c));
            }
        }
        for r in 0..self.rows {
            crow[r + 1] += crow[r];
        }
        CsrMatrix::from_parts(
            self.rows,
            self.cols,
            crow,
            col_indices,
            values,
            DeviceHandle::cpu(0),
        )
    }
}

/// Compressed Sparse Row (CSR) matrix with per-device cached GPU buffers (`0` per-iteration H2D uploads!),
/// [`SparseSpatialBackend`] SPI routing, and `impl LinearOperator`.
#[derive(Clone)]
pub struct CsrMatrix {
    pub rows: usize,
    pub cols: usize,
    pub crow_indices: Vec<i32>,
    pub col_indices: Vec<i32>,
    pub values: Vec<f32>,
    pub device: DeviceHandle,
    device_cache: Arc<RwLock<HashMap<DeviceHandle, Arc<CsrDeviceBuffers>>>>,
    upload_count: Arc<AtomicU64>,
}

impl fmt::Debug for CsrMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CsrMatrix")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("nnz", &self.values.len())
            .field("device", &self.device)
            .field("device_uploads", &self.device_uploads())
            .finish()
    }
}

impl CsrMatrix {
    pub fn from_parts(
        rows: usize,
        cols: usize,
        crow_indices: Vec<i32>,
        col_indices: Vec<i32>,
        values: Vec<f32>,
        device: DeviceHandle,
    ) -> Self {
        Self {
            rows,
            cols,
            crow_indices,
            col_indices,
            values,
            device,
            device_cache: Arc::new(RwLock::new(HashMap::new())),
            upload_count: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn from_dense(ctx: &ComputeContext, dense: &Tensor, eps: f32) -> TensorResult<Self> {
        let shp = dense.shape();
        if shp.len() != 2 {
            return Err(TensorError::ShapeMismatch("CsrMatrix::from_dense requires 2D tensor".into()));
        }
        let (rows, cols) = (shp[0], shp[1]);
        let v = dense.to_f32_vec(ctx)?;
        let mut crow = Vec::with_capacity(rows + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();
        crow.push(0i32);
        for r in 0..rows {
            for c in 0..cols {
                let x = v[r * cols + c];
                if x.abs() > eps {
                    col_indices.push(c as i32);
                    values.push(x);
                }
            }
            crow.push(values.len() as i32);
        }
        Ok(Self::from_parts(
            rows,
            cols,
            crow,
            col_indices,
            values,
            dense.device(),
        ))
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Number of times CSR buffers were uploaded to a device cache (proves 1x upload reuse across Sparse-CG!).
    pub fn device_uploads(&self) -> u64 {
        self.upload_count.load(Ordering::Relaxed)
    }

    /// Returns (uploading once lazily) device-resident `crow`/`col`/`val` tensors for `ctx`.
    pub fn ensure_device_buffers(&self, ctx: &ComputeContext) -> TensorResult<Arc<CsrDeviceBuffers>> {
        let dev = ctx.device().handle();
        if let Some(hit) = self
            .device_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&dev)
            .cloned()
        {
            return Ok(hit);
        }
        let crow_t = DenseTensor::from_raw_bytes(
            ctx,
            &[self.crow_indices.len() as i64],
            StorageFormat::Dense(ScalarDType::I32),
            &to_i32_bytes(&self.crow_indices),
        )?;
        let nnz_safe = self.col_indices.len().max(1);
        let col_src = if self.col_indices.is_empty() {
            vec![0i32]
        } else {
            self.col_indices.clone()
        };
        let val_src = if self.values.is_empty() {
            vec![0.0f32]
        } else {
            self.values.clone()
        };
        let col_t = DenseTensor::from_raw_bytes(
            ctx,
            &[nnz_safe as i64],
            StorageFormat::Dense(ScalarDType::I32),
            &to_i32_bytes(&col_src),
        )?;
        let val_t = DenseTensor::from_f32_slice(ctx, &[nnz_safe as i64], &val_src)?;
        let built = Arc::new(CsrDeviceBuffers {
            crow_t,
            col_t,
            val_t,
        });
        let mut guard = self.device_cache.write().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(dev).or_insert_with(|| {
            self.upload_count.fetch_add(1, Ordering::Relaxed);
            Arc::clone(&built)
        });
        Ok(Arc::clone(entry))
    }

    /// Pre-uploads CSR buffers onto `ctx`'s device and returns a handle bound to `ctx.device()`.
    pub fn to_device(&self, ctx: &ComputeContext) -> TensorResult<Self> {
        let _ = self.ensure_device_buffers(ctx)?;
        let mut cloned = self.clone();
        cloned.device = ctx.device().handle();
        Ok(cloned)
    }

    pub fn to_coo(&self) -> CooMatrix {
        let mut row_indices = Vec::with_capacity(self.values.len());
        for r in 0..self.rows {
            let cnt = (self.crow_indices[r + 1] - self.crow_indices[r]) as usize;
            for _ in 0..cnt {
                row_indices.push(r as i32);
            }
        }
        CooMatrix {
            rows: self.rows,
            cols: self.cols,
            row_indices,
            col_indices: self.col_indices.clone(),
            values: self.values.clone(),
        }
    }

    pub fn transpose(&self) -> Self {
        let coo = self.to_coo();
        let t_coo = CooMatrix {
            rows: self.cols,
            cols: self.rows,
            row_indices: coo.col_indices,
            col_indices: coo.row_indices,
            values: coo.values,
        };
        let mut t = t_coo.to_csr();
        t.device = self.device;
        t
    }

    /// Sparse-Dense Matrix Multiplication `Y = A_csr @ X_dense` routed via [`SparseSpatialBackendRegistry`].
    pub fn spmm(&self, ctx: &ComputeContext, rhs: &Tensor) -> TensorResult<Tensor> {
        let shp = rhs.shape();
        if shp.len() != 2 || shp[0] != self.cols {
            return Err(TensorError::ShapeMismatch(format!(
                "CsrMatrix::spmm shape mismatch: ({}, {}) @ {:?}",
                self.rows, self.cols, shp
            )));
        }
        if let Some(backend) = SparseSpatialBackendRegistry::global().get(ctx.device_kind()) {
            if let Some(res) = backend.csr_spmm(ctx, self, rhs)? {
                return Ok(res);
            }
        }
        let k = shp[1];
        if rhs.dtype() == ScalarDType::F64 {
            let x = rhs.to_f64_vec(ctx)?;
            let mut out = vec![0.0f64; self.rows * k];
            for r in 0..self.rows {
                let start = self.crow_indices[r] as usize;
                let end = self.crow_indices[r + 1] as usize;
                for idx in start..end {
                    let c = self.col_indices[idx] as usize;
                    let a_val = self.values[idx] as f64;
                    let x_row = &x[c * k..(c + 1) * k];
                    let o_row = &mut out[r * k..(r + 1) * k];
                    for j in 0..k {
                        o_row[j] += a_val * x_row[j];
                    }
                }
            }
            return Tensor::from_f64(ctx, &[self.rows as i64, k as i64], &out);
        }
        let x = rhs.to_f32_vec(ctx)?;
        let mut out = vec![0.0f32; self.rows * k];
        for r in 0..self.rows {
            let start = self.crow_indices[r] as usize;
            let end = self.crow_indices[r + 1] as usize;
            for idx in start..end {
                let c = self.col_indices[idx] as usize;
                let a_val = self.values[idx];
                let x_row = &x[c * k..(c + 1) * k];
                let o_row = &mut out[r * k..(r + 1) * k];
                for j in 0..k {
                    o_row[j] += a_val * x_row[j];
                }
            }
        }
        Tensor::from_f32(ctx, &[self.rows as i64, k as i64], &out)
    }

    pub fn spmv(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        let x2 = x.reshape(&[self.cols as i64, 1])?;
        let y2 = self.spmm(ctx, &x2)?;
        y2.reshape(&[self.rows as i64])
    }

    /// Sampled Dense-Dense Matrix Multiplication (`SDDMM`) routed via [`SparseSpatialBackendRegistry`].
    pub fn sddmm(&self, ctx: &ComputeContext, lhs: &Tensor, rhs: &Tensor) -> TensorResult<Self> {
        let sl = lhs.shape();
        let sr = rhs.shape();
        if sl.len() != 2 || sr.len() != 2 || sl[0] != self.rows || sr[0] != self.cols || sl[1] != sr[1]
        {
            return Err(TensorError::ShapeMismatch("SDDMM shape mismatch".into()));
        }
        if let Some(backend) = SparseSpatialBackendRegistry::global().get(ctx.device_kind()) {
            if let Some(res) = backend.csr_sddmm(ctx, self, lhs, rhs)? {
                return Ok(res);
            }
        }
        let d = sl[1];
        let lv = lhs.to_f32_vec(ctx)?;
        let rv = rhs.to_f32_vec(ctx)?;
        let mut out_vals = Vec::with_capacity(self.values.len());
        for r in 0..self.rows {
            let start = self.crow_indices[r] as usize;
            let end = self.crow_indices[r + 1] as usize;
            let l_row = &lv[r * d..(r + 1) * d];
            for &col in &self.col_indices[start..end] {
                let c = col as usize;
                let r_row = &rv[c * d..(c + 1) * d];
                let dot: f32 = l_row.iter().zip(r_row.iter()).map(|(a, b)| a * b).sum();
                out_vals.push(dot);
            }
        }
        Ok(Self::from_parts(
            self.rows,
            self.cols,
            self.crow_indices.clone(),
            self.col_indices.clone(),
            out_vals,
            self.device,
        ))
    }
}

impl LinearOperator for CsrMatrix {
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    fn dtype(&self) -> ScalarDType {
        ScalarDType::F32
    }
    fn device(&self) -> DeviceHandle {
        self.device
    }
    fn matvec(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        self.spmv(ctx, x)
    }
    fn rmatvec(&self, ctx: &ComputeContext, y: &Tensor) -> TensorResult<Tensor> {
        self.transpose().spmv(ctx, y)
    }
    fn matmat(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        self.spmm(ctx, x)
    }
    fn rmatmat(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        self.transpose().spmm(ctx, x)
    }
}

// ============================================================================
// L2 Sparse & Graph Extensions: CSC, BSR, Scatter-Reduce/Softmax, BallQuery, FPS
// ============================================================================

/// Compressed Sparse Column (`CSC`) matrix representation for column-sliced graph & linear ops.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<f32>,
}

impl CsrMatrix {
    /// Converts this CSR matrix into CSC format in O(nnz + ncols).
    pub fn to_csc(&self) -> CscMatrix {
        let mut col_counts = vec![0usize; self.cols];
        for &c in &self.col_indices {
            col_counts[c as usize] += 1;
        }
        let mut col_ptr = vec![0usize; self.cols + 1];
        for c in 0..self.cols {
            col_ptr[c + 1] = col_ptr[c] + col_counts[c];
        }
        let nnz = self.values.len();
        let mut row_idx = vec![0usize; nnz];
        let mut values = vec![0.0f32; nnz];
        let mut cursor = col_ptr[..self.cols].to_vec();
        for r in 0..self.rows {
            let start = self.crow_indices[r] as usize;
            let end = self.crow_indices[r + 1] as usize;
            for idx in start..end {
                let c = self.col_indices[idx] as usize;
                let dst = cursor[c];
                row_idx[dst] = r;
                values[dst] = self.values[idx];
                cursor[c] += 1;
            }
        }
        CscMatrix {
            nrows: self.rows,
            ncols: self.cols,
            col_ptr,
            row_idx,
            values,
        }
    }
}

impl CscMatrix {
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Computes `Y = A_csc @ X` where `A` is `[nrows, ncols]` and `X` is `[ncols, k]`.
    pub fn spmm(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        let xs = x.shape();
        if xs.len() != 2 || xs[0] != self.ncols {
            return Err(TensorError::ShapeMismatch(format!(
                "CscMatrix::spmm expected X [{}, K], got {xs:?}",
                self.ncols
            )));
        }
        let k = xs[1];
        let xh = x.to_f32_vec(ctx)?;
        let mut out = vec![0.0f32; self.nrows * k];
        for c in 0..self.ncols {
            let x_row = &xh[c * k..(c + 1) * k];
            for idx in self.col_ptr[c]..self.col_ptr[c + 1] {
                let r = self.row_idx[idx];
                let v = self.values[idx];
                let y_row = &mut out[r * k..(r + 1) * k];
                for j in 0..k {
                    y_row[j] += v * x_row[j];
                }
            }
        }
        Tensor::from_f32(ctx, &[self.nrows as i64, k as i64], &out)
    }
}

/// Block Sparse Row (`BSR`) matrix with dense `block_r x block_c` tiles for block-sparse
/// attention & structured sparsity.
#[derive(Debug, Clone)]
pub struct BsrMatrix {
    pub block_rows: usize,
    pub block_cols: usize,
    pub block_r: usize,
    pub block_c: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    /// Row-major packed dense blocks of length `num_blocks * block_r * block_c`.
    pub blocks: Vec<f32>,
}

impl BsrMatrix {
    pub fn new(
        block_rows: usize,
        block_cols: usize,
        block_r: usize,
        block_c: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        blocks: Vec<f32>,
    ) -> TensorResult<Self> {
        if block_r == 0 || block_c == 0 || row_ptr.len() != block_rows + 1 {
            return Err(TensorError::InvalidArgument("BsrMatrix: invalid block geometry"));
        }
        let num_blocks = col_idx.len();
        if blocks.len() != num_blocks * block_r * block_c || row_ptr[block_rows] != num_blocks {
            return Err(TensorError::ShapeMismatch(
                "BsrMatrix: blocks/row_ptr length mismatch".into(),
            ));
        }
        Ok(Self {
            block_rows,
            block_cols,
            block_r,
            block_c,
            row_ptr,
            col_idx,
            blocks,
        })
    }

    pub fn spmm(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        let nrows = self.block_rows * self.block_r;
        let ncols = self.block_cols * self.block_c;
        let xs = x.shape();
        if xs.len() != 2 || xs[0] != ncols {
            return Err(TensorError::ShapeMismatch(format!(
                "BsrMatrix::spmm expected X [{ncols}, K], got {xs:?}"
            )));
        }
        let k = xs[1];
        if ctx.device().handle().kind == DeviceKind::CUDA {
            let rp_i32: Vec<i32> = self.row_ptr.iter().map(|&v| v as i32).collect();
            let ci_i32: Vec<i32> = self.col_idx.iter().map(|&v| v as i32).collect();
            let rp_t = DenseTensor::from_slice::<i32>(ctx, &[rp_i32.len() as i64], &rp_i32)?;
            let ci_t = DenseTensor::from_slice::<i32>(
                ctx,
                &[ci_i32.len().max(1) as i64],
                if ci_i32.is_empty() { &[0i32][..] } else { &ci_i32 },
            )?;
            let blk_t = DenseTensor::from_f32_slice(
                ctx,
                &[self.blocks.len().max(1) as i64],
                if self.blocks.is_empty() { &[0.0f32][..] } else { &self.blocks },
            )?;
            let out_d = DenseTensor::allocate(ctx, &[nrows as i64, k as i64], ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_l2_bsr_spmm_f32",
                "synop_l2_bsr_spmm_f32",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                L2_SPARSE_GRAPH_CUDA_SRC.as_bytes(),
            )?;
            let total = nrows * k;
            let bufs: [&dyn DeviceBuffer; 5] = [
                rp_t.buffer(),
                ci_t.buffer(),
                blk_t.buffer(),
                x.as_dense().buffer(),
                out_d.buffer(),
            ];
            ctx.device()
                .launch(
                    ctx.stream().as_ref(),
                    kern.as_ref(),
                    &KernelArgs::new(
                        LaunchGrid::new_1d(total.div_ceil(128) as u32, 128),
                        &bufs,
                        &[
                            self.block_rows as u64,
                            self.block_r as u64,
                            self.block_c as u64,
                            k as u64,
                        ],
                    ),
                    &ctx.exec_ctx(),
                )
                .map_err(synop_compute::ComputeError::Hal)?;
            return Ok(Tensor::from_dense(out_d));
        }
        let xh = x.to_f32_vec(ctx)?;
        let mut out = vec![0.0f32; nrows * k];
        let blk_size = self.block_r * self.block_c;

        for br in 0..self.block_rows {
            let r0 = br * self.block_r;
            for b_idx in self.row_ptr[br]..self.row_ptr[br + 1] {
                let bc = self.col_idx[b_idx];
                let c0 = bc * self.block_c;
                let blk = &self.blocks[b_idx * blk_size..(b_idx + 1) * blk_size];
                for i in 0..self.block_r {
                    let y_row = &mut out[(r0 + i) * k..(r0 + i + 1) * k];
                    for j in 0..self.block_c {
                        let a = blk[i * self.block_c + j];
                        let x_row = &xh[(c0 + j) * k..(c0 + j + 1) * k];
                        for col in 0..k {
                            y_row[col] += a * x_row[col];
                        }
                    }
                }
            }
        }
        Tensor::from_f32(ctx, &[nrows as i64, k as i64], &out)
    }
}
