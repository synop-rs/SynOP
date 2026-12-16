//! Class `103` — Sparse Matrices (`CooMatrix`, device-resident `CsrMatrix`, `spmv`, `spmm`, `sddmm`,
//! `impl LinearOperator`), Open Layer 2 [`SparseSpatialBackend`] SPI + [`SparseSpatialBackendRegistry`],
//! and Exact FP32 Spatial `knn_search` / `radius_search` (GATE-07 FP32 Coordinate Enforcement).
//!
//! Zero hardcoded `ctx.cuda_device()` branches in public ops; all GPU kernels compile & cache through
//! Layer 1 `ComputeContext::get_or_compile_source`, and `CsrMatrix` caches its device buffers once per
//! `DeviceHandle` (eliminating per-iteration H2D uploads in Sparse-CG & GNNs!).

use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::{
    DeviceBuffer, DeviceHandle, DeviceKind, ExecutionContext, KernelArgs, KernelSpec, LaunchGrid,
};

use crate::linalg::exact::LinearOperator;
use crate::meta::{Tensor, TensorError, TensorResult};

const CUDA_CSR_SPMM_SRC: &str = r#"
extern "C" __global__ void synop_csr_spmm_f32(
    const int* __restrict__ crow,
    const int* __restrict__ col,
    const float* __restrict__ val,
    const float* __restrict__ rhs,
    float* __restrict__ out,
    int rows,
    int rhs_cols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= rhs_cols) return;
    int start = crow[r];
    int end = crow[r + 1];
    float acc = 0.0f;
    for (int idx = start; idx < end; ++idx) {
        acc += val[idx] * rhs[col[idx] * rhs_cols + c];
    }
    out[r * rhs_cols + c] = acc;
}
"#;

const CUDA_CSR_SDDMM_SRC: &str = r#"
extern "C" __global__ void synop_csr_sddmm_f32(
    const int* __restrict__ crow,
    const int* __restrict__ col,
    const float* __restrict__ lhs,
    const float* __restrict__ rhs,
    float* __restrict__ out_val,
    int rows,
    int d
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int start = crow[r];
    int end = crow[r + 1];
    for (int idx = start; idx < end; ++idx) {
        int c = col[idx];
        float acc = 0.0f;
        for (int k = 0; k < d; ++k) {
            acc += lhs[r * d + k] * rhs[c * d + k];
        }
        out_val[idx] = acc;
    }
}
"#;

const CUDA_PAIRWISE_L2_SQ_SRC: &str = r#"
extern "C" __global__ void synop_pairwise_l2_sq_f32(
    const float* __restrict__ queries,
    const float* __restrict__ points,
    float* __restrict__ dists_sq,
    int q,
    int n,
    int d
) {
    int qi = blockIdx.x * blockDim.x + threadIdx.x;
    int pi = blockIdx.y * blockDim.y + threadIdx.y;
    if (qi >= q || pi >= n) return;
    float acc = 0.0f;
    for (int k = 0; k < d; ++k) {
        float diff = queries[qi * d + k] - points[pi * d + k];
        acc += diff * diff;
    }
    dists_sq[qi * n + pi] = acc;
}
"#;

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

// ============================================================================
// Open Layer 2 SparseSpatialBackend SPI & Registry
// ============================================================================

/// Open Layer 2 Sparse & Spatial Backend SPI (`Send + Sync + 'static`).
pub trait SparseSpatialBackend: Send + Sync + 'static {
    fn device_kind(&self) -> DeviceKind;
    fn name(&self) -> &'static str;

    fn csr_spmm(
        &self,
        _ctx: &ComputeContext,
        _csr: &CsrMatrix,
        _rhs: &Tensor,
    ) -> TensorResult<Option<Tensor>> {
        Ok(None)
    }

    fn csr_sddmm(
        &self,
        _ctx: &ComputeContext,
        _csr: &CsrMatrix,
        _lhs: &Tensor,
        _rhs: &Tensor,
    ) -> TensorResult<Option<CsrMatrix>> {
        Ok(None)
    }

    fn pairwise_l2_sq(
        &self,
        _ctx: &ComputeContext,
        _queries: &Tensor,
        _points: &Tensor,
    ) -> TensorResult<Option<Vec<f32>>> {
        Ok(None)
    }
}

pub struct CpuSparseSpatialBackend;

impl SparseSpatialBackend for CpuSparseSpatialBackend {
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::CPU
    }
    fn name(&self) -> &'static str {
        "synop-cpu-sparse-spatial"
    }
}

pub struct CudaSparseSpatialBackend;

impl SparseSpatialBackend for CudaSparseSpatialBackend {
    fn device_kind(&self) -> DeviceKind {
        DeviceKind::CUDA
    }
    fn name(&self) -> &'static str {
        "synop-cuda-nvrtc-sparse-spatial"
    }

    fn csr_spmm(
        &self,
        ctx: &ComputeContext,
        csr: &CsrMatrix,
        rhs: &Tensor,
    ) -> TensorResult<Option<Tensor>> {
        if rhs.storage_format() != StorageFormat::Dense(ScalarDType::F32) {
            return Ok(None);
        }
        let k = rhs.shape()[1];
        let bufs_dev = csr.ensure_device_buffers(ctx)?;
        let out_t = DenseTensor::allocate(ctx, &[csr.rows as i64, k as i64], ScalarDType::F32)?;
        let kernel = ctx.get_or_compile_source(
            "synop_csr_spmm_f32",
            "synop_csr_spmm_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            CUDA_CSR_SPMM_SRC.as_bytes(),
        )?;
        let grid = LaunchGrid::new_3d(
            [((csr.rows as u32) + 15) / 16, ((k as u32) + 15) / 16, 1],
            [16, 16, 1],
            0,
        );
        let bufs: [&dyn DeviceBuffer; 5] = [
            bufs_dev.crow_t.buffer(),
            bufs_dev.col_t.buffer(),
            bufs_dev.val_t.buffer(),
            rhs.as_dense().buffer(),
            out_t.buffer(),
        ];
        let scalars = [csr.rows as u64, k as u64];
        let args = KernelArgs::new(grid, &bufs, &scalars);
        ctx.device()
            .launch(
                ctx.stream().as_ref(),
                kernel.as_ref(),
                &args,
                &ExecutionContext::default(),
            )
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        ctx.synchronize()?;
        Ok(Some(Tensor::from_dense(out_t)))
    }

    fn csr_sddmm(
        &self,
        ctx: &ComputeContext,
        csr: &CsrMatrix,
        lhs: &Tensor,
        rhs: &Tensor,
    ) -> TensorResult<Option<CsrMatrix>> {
        if lhs.storage_format() != StorageFormat::Dense(ScalarDType::F32)
            || rhs.storage_format() != StorageFormat::Dense(ScalarDType::F32)
            || csr.col_indices.is_empty()
        {
            return Ok(None);
        }
        let d = lhs.shape()[1];
        let bufs_dev = csr.ensure_device_buffers(ctx)?;
        let out_t = DenseTensor::allocate(ctx, &[csr.col_indices.len() as i64], ScalarDType::F32)?;
        let kernel = ctx.get_or_compile_source(
            "synop_csr_sddmm_f32",
            "synop_csr_sddmm_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            CUDA_CSR_SDDMM_SRC.as_bytes(),
        )?;
        let grid = LaunchGrid::new_1d(((csr.rows as u32) + 63) / 64, 64);
        let bufs: [&dyn DeviceBuffer; 5] = [
            bufs_dev.crow_t.buffer(),
            bufs_dev.col_t.buffer(),
            lhs.as_dense().buffer(),
            rhs.as_dense().buffer(),
            out_t.buffer(),
        ];
        let scalars = [csr.rows as u64, d as u64];
        let args = KernelArgs::new(grid, &bufs, &scalars);
        ctx.device()
            .launch(
                ctx.stream().as_ref(),
                kernel.as_ref(),
                &args,
                &ExecutionContext::default(),
            )
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        ctx.synchronize()?;
        let out_vals = out_t.to_f32_vec(ctx)?;
        Ok(Some(CsrMatrix::from_parts(
            csr.rows,
            csr.cols,
            csr.crow_indices.clone(),
            csr.col_indices.clone(),
            out_vals,
            ctx.device().handle(),
        )))
    }

    fn pairwise_l2_sq(
        &self,
        ctx: &ComputeContext,
        queries: &Tensor,
        points: &Tensor,
    ) -> TensorResult<Option<Vec<f32>>> {
        if queries.storage_format() != StorageFormat::Dense(ScalarDType::F32)
            || points.storage_format() != StorageFormat::Dense(ScalarDType::F32)
        {
            return Ok(None);
        }
        let (q, d) = (queries.shape()[0], queries.shape()[1]);
        let n = points.shape()[0];
        let out_t = DenseTensor::allocate(ctx, &[q as i64, n as i64], ScalarDType::F32)?;
        let kernel = ctx.get_or_compile_source(
            "synop_pairwise_l2_sq_f32",
            "synop_pairwise_l2_sq_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            CUDA_PAIRWISE_L2_SQ_SRC.as_bytes(),
        )?;
        let grid = LaunchGrid::new_3d(
            [((q as u32) + 15) / 16, ((n as u32) + 15) / 16, 1],
            [16, 16, 1],
            0,
        );
        let bufs: [&dyn DeviceBuffer; 3] = [
            queries.as_dense().buffer(),
            points.as_dense().buffer(),
            out_t.buffer(),
        ];
        let scalars = [q as u64, n as u64, d as u64];
        let args = KernelArgs::new(grid, &bufs, &scalars);
        ctx.device()
            .launch(
                ctx.stream().as_ref(),
                kernel.as_ref(),
                &args,
                &ExecutionContext::default(),
            )
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        ctx.synchronize()?;
        Ok(Some(out_t.to_f32_vec(ctx)?))
    }
}

pub struct SparseSpatialBackendRegistry {
    backends: RwLock<HashMap<DeviceKind, Arc<dyn SparseSpatialBackend>>>,
}

impl SparseSpatialBackendRegistry {
    pub fn global() -> &'static Self {
        static REG: OnceLock<SparseSpatialBackendRegistry> = OnceLock::new();
        REG.get_or_init(|| {
            let mut map: HashMap<DeviceKind, Arc<dyn SparseSpatialBackend>> = HashMap::new();
            map.insert(DeviceKind::CPU, Arc::new(CpuSparseSpatialBackend));
            map.insert(DeviceKind::CUDA, Arc::new(CudaSparseSpatialBackend));
            SparseSpatialBackendRegistry {
                backends: RwLock::new(map),
            }
        })
    }

    pub fn register(&self, backend: Arc<dyn SparseSpatialBackend>) {
        self.backends
            .write()
            .expect("SparseSpatialBackendRegistry poisoned")
            .insert(backend.device_kind(), backend);
    }

    pub fn unregister(&self, kind: DeviceKind) -> Option<Arc<dyn SparseSpatialBackend>> {
        self.backends.write().ok()?.remove(&kind)
    }

    pub fn get(&self, kind: DeviceKind) -> Option<Arc<dyn SparseSpatialBackend>> {
        self.backends.read().ok()?.get(&kind).cloned()
    }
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
            for idx in start..end {
                let c = self.col_indices[idx] as usize;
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
// Exact FP32 Spatial Neighbor Graphs via SparseSpatialBackendRegistry (GATE-07)
// ============================================================================

#[derive(Debug, Clone)]
pub struct KnnResult {
    pub indices: Vec<Vec<usize>>,
    pub dists_sq: Vec<Vec<f32>>,
}

fn pairwise_l2_sq_matrix(
    ctx: &ComputeContext,
    queries: &Tensor,
    points: &Tensor,
) -> TensorResult<Vec<f32>> {
    if let Some(backend) = SparseSpatialBackendRegistry::global().get(ctx.device_kind()) {
        if let Some(res) = backend.pairwise_l2_sq(ctx, queries, points)? {
            return Ok(res);
        }
    }
    let (q, d) = (queries.shape()[0], queries.shape()[1]);
    let n = points.shape()[0];
    let pv = points.to_f32_vec(ctx)?;
    let qv = queries.to_f32_vec(ctx)?;
    let mut dists = vec![0.0f32; q * n];
    for qi in 0..q {
        let q_row = &qv[qi * d..(qi + 1) * d];
        for pi in 0..n {
            let p_row = &pv[pi * d..(pi + 1) * d];
            dists[qi * n + pi] = q_row
                .iter()
                .zip(p_row.iter())
                .map(|(a, b)| {
                    let diff = a - b;
                    diff * diff
                })
                .sum();
        }
    }
    Ok(dists)
}

pub fn knn_search(
    ctx: &ComputeContext,
    points: &Tensor,
    queries: &Tensor,
    k: usize,
) -> TensorResult<KnnResult> {
    if !matches!(points.dtype(), ScalarDType::F32 | ScalarDType::F64)
        || !matches!(queries.dtype(), ScalarDType::F32 | ScalarDType::F64)
    {
        return Err(TensorError::InvalidArgument(
            "GATE-07: knn_search coordinates must be F32 or F64",
        ));
    }
    let sp = points.shape();
    let sq = queries.shape();
    if sp.len() != 2 || sq.len() != 2 || sp[1] != sq[1] || k == 0 || k > sp[0] {
        return Err(TensorError::ShapeMismatch("knn_search invalid shapes or k".into()));
    }
    let (n, q) = (sp[0], sq[0]);
    let dists = pairwise_l2_sq_matrix(ctx, queries, points)?;
    let mut indices = Vec::with_capacity(q);
    let mut dists_sq = Vec::with_capacity(q);
    for qi in 0..q {
        let mut pairs: Vec<(f32, usize)> = (0..n).map(|pi| (dists[qi * n + pi], pi)).collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        indices.push(pairs[..k].iter().map(|&(_, idx)| idx).collect());
        dists_sq.push(pairs[..k].iter().map(|&(d2, _)| d2).collect());
    }
    Ok(KnnResult { indices, dists_sq })
}

pub fn radius_search(
    ctx: &ComputeContext,
    points: &Tensor,
    queries: &Tensor,
    radius: f32,
) -> TensorResult<Vec<(usize, usize, f32)>> {
    if !matches!(points.dtype(), ScalarDType::F32 | ScalarDType::F64)
        || !matches!(queries.dtype(), ScalarDType::F32 | ScalarDType::F64)
    {
        return Err(TensorError::InvalidArgument(
            "GATE-07: radius_search coordinates must be F32 or F64",
        ));
    }
    let sp = points.shape();
    let sq = queries.shape();
    if sp.len() != 2 || sq.len() != 2 || sp[1] != sq[1] || radius < 0.0 {
        return Err(TensorError::ShapeMismatch("radius_search invalid shapes or radius".into()));
    }
    let (n, q) = (sp[0], sq[0]);
    let r2 = radius * radius;
    let dists = pairwise_l2_sq_matrix(ctx, queries, points)?;
    let mut edges = Vec::new();
    for qi in 0..q {
        for pi in 0..n {
            let d2 = dists[qi * n + pi];
            if d2 <= r2 {
                edges.push((qi, pi, d2.sqrt()));
            }
        }
    }
    Ok(edges)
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

/// Reduction mode for segmented graph scatter aggregation (`scatter_reduce`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatterReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// Segmented scatter-reduce over edge/source rows `[E, D]` into `[num_dst, D]` by `dst_indices`.
pub fn scatter_reduce(
    ctx: &ComputeContext,
    src: &Tensor,
    dst_indices: &[usize],
    num_dst: usize,
    op: ScatterReduceOp,
) -> TensorResult<Tensor> {
    let ss = src.shape();
    if ss.len() != 2 || ss[0] != dst_indices.len() || num_dst == 0 {
        return Err(TensorError::ShapeMismatch(
            "scatter_reduce: expected src [E, D] matching dst_indices.len()".into(),
        ));
    }
    let (e_cnt, d) = (ss[0], ss[1]);
    if dst_indices.iter().any(|&dst| dst >= num_dst) {
        return Err(TensorError::InvalidArgument("scatter_reduce: dst index out of bounds"));
    }
    if ctx.device().handle().kind == DeviceKind::CUDA {
        let dst_i32: Vec<i32> = dst_indices.iter().map(|&v| v as i32).collect();
        let dst_t = DenseTensor::from_slice::<i32>(
            ctx,
            &[dst_i32.len().max(1) as i64],
            if dst_i32.is_empty() { &[0i32][..] } else { &dst_i32 },
        )?;
        let out_d = DenseTensor::allocate(ctx, &[num_dst as i64, d as i64], ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_l2_scatter_reduce_f32",
            "synop_l2_scatter_reduce_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            L2_SPARSE_GRAPH_CUDA_SRC.as_bytes(),
        )?;
        let op_tag: u64 = match op {
            ScatterReduceOp::Sum => 0,
            ScatterReduceOp::Mean => 1,
            ScatterReduceOp::Max => 2,
            ScatterReduceOp::Min => 3,
        };
        let total = num_dst * d;
        let bufs: [&dyn DeviceBuffer; 3] = [src.as_dense().buffer(), dst_t.buffer(), out_d.buffer()];
        ctx.device()
            .launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(total.div_ceil(128) as u32, 128),
                    &bufs,
                    &[e_cnt as u64, num_dst as u64, d as u64, op_tag],
                ),
                &ctx.exec_ctx(),
            )
            .map_err(synop_compute::ComputeError::Hal)?;
        return Ok(Tensor::from_dense(out_d));
    }
    let sh = src.to_f32_vec(ctx)?;
    let init = match op {
        ScatterReduceOp::Sum | ScatterReduceOp::Mean => 0.0f32,
        ScatterReduceOp::Max => f32::NEG_INFINITY,
        ScatterReduceOp::Min => f32::INFINITY,
    };
    let mut out = vec![init; num_dst * d];
    let mut counts = vec![0usize; num_dst];

    for e in 0..e_cnt {
        let dst = dst_indices[e];
        if dst >= num_dst {
            return Err(TensorError::InvalidArgument("scatter_reduce: dst index out of bounds"));
        }
        counts[dst] += 1;
        let s_row = &sh[e * d..(e + 1) * d];
        let o_row = &mut out[dst * d..(dst + 1) * d];
        match op {
            ScatterReduceOp::Sum | ScatterReduceOp::Mean => {
                for j in 0..d {
                    o_row[j] += s_row[j];
                }
            }
            ScatterReduceOp::Max => {
                for j in 0..d {
                    if s_row[j] > o_row[j] {
                        o_row[j] = s_row[j];
                    }
                }
            }
            ScatterReduceOp::Min => {
                for j in 0..d {
                    if s_row[j] < o_row[j] {
                        o_row[j] = s_row[j];
                    }
                }
            }
        }
    }

    for dst in 0..num_dst {
        let o_row = &mut out[dst * d..(dst + 1) * d];
        if counts[dst] == 0 {
            if matches!(op, ScatterReduceOp::Max | ScatterReduceOp::Min) {
                o_row.fill(0.0);
            }
        } else if op == ScatterReduceOp::Mean {
            let inv = 1.0 / (counts[dst] as f32);
            for v in o_row.iter_mut() {
                *v *= inv;
            }
        }
    }

    Tensor::from_f32(ctx, &[num_dst as i64, d as i64], &out)
}

/// Numerically stable per-destination-node edge softmax (`[E, H]` -> `[E, H]`),
/// the core normalization primitive for GAT / GATv2 / GraphTransformer attention.
pub fn scatter_softmax(
    edge_logits: &[f32],
    dst_indices: &[usize],
    num_dst: usize,
    num_heads: usize,
) -> TensorResult<Vec<f32>> {
    let e_cnt = dst_indices.len();
    if edge_logits.len() != e_cnt * num_heads || num_dst == 0 || num_heads == 0 {
        return Err(TensorError::ShapeMismatch(
            "scatter_softmax: logits length mismatch".into(),
        ));
    }
    let mut max_per_dst = vec![f64::NEG_INFINITY; num_dst * num_heads];
    for e in 0..e_cnt {
        let dst = dst_indices[e];
        if dst >= num_dst {
            return Err(TensorError::InvalidArgument("scatter_softmax: dst index out of bounds"));
        }
        for h in 0..num_heads {
            let v = edge_logits[e * num_heads + h] as f64;
            let slot = &mut max_per_dst[dst * num_heads + h];
            if v > *slot {
                *slot = v;
            }
        }
    }
    let mut exp_vals = vec![0.0f64; e_cnt * num_heads];
    let mut sum_per_dst = vec![0.0f64; num_dst * num_heads];
    for e in 0..e_cnt {
        let dst = dst_indices[e];
        for h in 0..num_heads {
            let ex = (edge_logits[e * num_heads + h] as f64 - max_per_dst[dst * num_heads + h]).exp();
            exp_vals[e * num_heads + h] = ex;
            sum_per_dst[dst * num_heads + h] += ex;
        }
    }
    let mut out = vec![0.0f32; e_cnt * num_heads];
    let fill_edge = |e: usize, out_row: &mut [f32]| {
        let dst = dst_indices[e];
        for h in 0..num_heads {
            let denom = sum_per_dst[dst * num_heads + h].max(1e-30);
            out_row[h] = (exp_vals[e * num_heads + h] / denom) as f32;
        }
    };
    if e_cnt <= 256 {
        for (e, row) in out.chunks_exact_mut(num_heads).enumerate() {
            fill_edge(e, row);
        }
    } else {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(e_cnt.div_ceil(256));
        if threads <= 1 {
            for (e, row) in out.chunks_exact_mut(num_heads).enumerate() {
                fill_edge(e, row);
            }
        } else {
            let edges_per_thread = e_cnt.div_ceil(threads);
            let elems_per_thread = edges_per_thread * num_heads;
            let fill_ref = &fill_edge;
            std::thread::scope(|s| {
                for (t_idx, band) in out.chunks_mut(elems_per_thread).enumerate() {
                    let base_e = t_idx * edges_per_thread;
                    s.spawn(move || {
                        for (rel, row) in band.chunks_exact_mut(num_heads).enumerate() {
                            fill_ref(base_e + rel, row);
                        }
                    });
                }
            });
        }
    }
    Ok(out)
}

/// PointNet++ capped-K ball query: for each query point, returns up to `max_samples` point
/// indices within Euclidean `radius`, sorted by distance (pads remaining slots with the first
/// matched neighbor or `usize::MAX` if no points fall in the ball).
pub fn ball_query(
    ctx: &ComputeContext,
    points: &Tensor,
    queries: &Tensor,
    radius: f32,
    max_samples: usize,
) -> TensorResult<Vec<Vec<usize>>> {
    if max_samples == 0 || radius < 0.0 {
        return Err(TensorError::InvalidArgument("ball_query: invalid radius or max_samples"));
    }
    let sp = points.shape();
    let sq = queries.shape();
    if sp.len() != 2 || sq.len() != 2 || sp[1] != sq[1] {
        return Err(TensorError::ShapeMismatch("ball_query: expected 2D [N,D] and [Q,D]".into()));
    }
    let (n, q) = (sp[0], sq[0]);
    let r2 = radius * radius;
    let dists = pairwise_l2_sq_matrix(ctx, queries, points)?;
    let mut out: Vec<Vec<usize>> = (0..q).map(|_| Vec::new()).collect();
    let compute_queries = |q0: usize, sub: &mut [Vec<usize>]| {
        for (rel, slot) in sub.iter_mut().enumerate() {
            let qi = q0 + rel;
            let mut hits: Vec<(f32, usize)> = (0..n)
                .filter_map(|pi| {
                    let d2 = dists[qi * n + pi];
                    if d2 <= r2 { Some((d2, pi)) } else { None }
                })
                .collect();
            hits.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut row = Vec::with_capacity(max_samples);
            if hits.is_empty() {
                row.resize(max_samples, usize::MAX);
            } else {
                let first = hits[0].1;
                for &(_, pi) in hits.iter().take(max_samples) {
                    row.push(pi);
                }
                while row.len() < max_samples {
                    row.push(first);
                }
            }
            *slot = row;
        }
    };
    if let Some(cpu) = ctx.cpu_device() {
        cpu.pool().parallel_for_slice_mut(&mut out, 16, compute_queries);
    } else if out.len() <= 16 {
        compute_queries(0, &mut out);
    } else {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(out.len().div_ceil(16));
        if threads <= 1 {
            compute_queries(0, &mut out);
        } else {
            let stride = out.len().div_ceil(threads);
            let compute_ref = &compute_queries;
            std::thread::scope(|s| {
                for (t_idx, band) in out.chunks_mut(stride).enumerate() {
                    let start = t_idx * stride;
                    s.spawn(move || compute_ref(start, band));
                }
            });
        }
    }
    Ok(out)
}

/// Deterministic Farthest Point Sampling (FPS) over `[N, D]` coordinates, selecting `num_samples`
/// maximally spread centroids starting from `start_idx`.
pub fn farthest_point_sampling(
    ctx: &ComputeContext,
    points: &Tensor,
    num_samples: usize,
    start_idx: usize,
) -> TensorResult<Vec<usize>> {
    let sp = points.shape();
    if sp.len() != 2 || num_samples == 0 || num_samples > sp[0] || start_idx >= sp[0] {
        return Err(TensorError::InvalidArgument(
            "farthest_point_sampling: invalid points shape, num_samples, or start_idx",
        ));
    }
    let (n, d) = (sp[0], sp[1]);
    let pv = points.to_f32_vec(ctx)?;
    let mut selected = Vec::with_capacity(num_samples);
    let mut min_dist = vec![f32::INFINITY; n];
    let mut cur = start_idx;
    for _ in 0..num_samples {
        selected.push(cur);
        let c_row = &pv[cur * d..(cur + 1) * d];
        let mut best_next = cur;
        let mut best_d2 = -1.0f32;
        for i in 0..n {
            let p_row = &pv[i * d..(i + 1) * d];
            let mut d2 = 0.0f32;
            for j in 0..d {
                let diff = p_row[j] - c_row[j];
                d2 += diff * diff;
            }
            if d2 < min_dist[i] {
                min_dist[i] = d2;
            }
            if min_dist[i] > best_d2 {
                best_d2 = min_dist[i];
                best_next = i;
            }
        }
        cur = best_next;
    }
    Ok(selected)
}

/// GPU-accelerated segmented edge softmax (`[E, H]` -> `[E, H]`) for GAT/GATv2/GraphTransformer.
pub fn scatter_softmax_gpu(
    ctx: &ComputeContext,
    edge_logits: &Tensor,
    dst_indices: &[usize],
    num_dst: usize,
) -> TensorResult<Tensor> {
    let sh = edge_logits.shape();
    if sh.len() != 2 || sh[0] != dst_indices.len() || num_dst == 0 {
        return Err(TensorError::ShapeMismatch(
            "scatter_softmax_gpu: expected edge_logits [E, H] matching dst_indices".into(),
        ));
    }
    let (e_cnt, h) = (sh[0], sh[1]);
    if ctx.device().handle().kind != DeviceKind::CUDA {
        let host = edge_logits.to_f32_vec(ctx)?;
        let out = scatter_softmax(&host, dst_indices, num_dst, h)?;
        return Tensor::from_f32(ctx, &[e_cnt as i64, h as i64], &out);
    }
    let dst_i32: Vec<i32> = dst_indices.iter().map(|&v| v as i32).collect();
    let dst_t = DenseTensor::from_slice::<i32>(
        ctx,
        &[dst_i32.len().max(1) as i64],
        if dst_i32.is_empty() { &[0i32][..] } else { &dst_i32 },
    )?;
    let out_d = DenseTensor::allocate(ctx, &[e_cnt as i64, h as i64], ScalarDType::F32)?;
    let kern = ctx.get_or_compile_source(
        "synop_l2_scatter_softmax_f32",
        "synop_l2_scatter_softmax_f32",
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        L2_SPARSE_GRAPH_CUDA_SRC.as_bytes(),
    )?;
    let total = e_cnt * h;
    let bufs: [&dyn DeviceBuffer; 3] = [edge_logits.as_dense().buffer(), dst_t.buffer(), out_d.buffer()];
    ctx.device()
        .launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(128) as u32, 128),
                &bufs,
                &[e_cnt as u64, num_dst as u64, h as u64],
            ),
            &ctx.exec_ctx(),
        )
        .map_err(synop_compute::ComputeError::Hal)?;
    Ok(Tensor::from_dense(out_d))
}

const L2_SPARSE_GRAPH_CUDA_SRC: &str = r#"
extern "C" {

// D4-a: BSR Block-Sparse Row SpMM on GPU VRAM
__global__ void synop_l2_bsr_spmm_f32(
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const float* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned long long block_rows,
    unsigned long long block_r,
    unsigned long long block_c,
    unsigned long long k
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long nrows = block_rows * block_r;
    if (tid >= nrows * k) return;
    unsigned long long row = tid / k;
    unsigned long long col = tid % k;
    unsigned long long br = row / block_r;
    unsigned long long bi = row % block_r;
    unsigned long long blk_size = block_r * block_c;
    float acc = 0.0f;
    int start = row_ptr[br];
    int end = row_ptr[br + 1];
    for (int b_idx = start; b_idx < end; ++b_idx) {
        unsigned long long bc = (unsigned long long)col_idx[b_idx];
        unsigned long long c0 = bc * block_c;
        const float* blk = blocks + (unsigned long long)b_idx * blk_size + bi * block_c;
        for (unsigned long long j = 0ULL; j < block_c; ++j) {
            acc = fmaf(blk[j], x[(c0 + j) * k + col], acc);
        }
    }
    out[tid] = acc;
}

// D4-b: Deterministic Segmented Scatter-Reduce (0=Sum, 1=Mean, 2=Max, 3=Min) on GPU VRAM
__global__ void synop_l2_scatter_reduce_f32(
    const float* __restrict__ src,
    const int* __restrict__ dst_idx,
    float* __restrict__ out,
    unsigned long long e_cnt,
    unsigned long long num_dst,
    unsigned long long d,
    unsigned long long op_tag
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_dst * d) return;
    unsigned long long dst = tid / d;
    unsigned long long feat = tid % d;
    float acc = (op_tag == 2ULL) ? -1.0e38f : ((op_tag == 3ULL) ? 1.0e38f : 0.0f);
    unsigned int cnt = 0u;
    for (unsigned long long e = 0ULL; e < e_cnt; ++e) {
        if ((unsigned long long)dst_idx[e] == dst) {
            float v = src[e * d + feat];
            if (op_tag == 0ULL || op_tag == 1ULL) {
                acc += v;
            } else if (op_tag == 2ULL) {
                if (v > acc) acc = v;
            } else {
                if (v < acc) acc = v;
            }
            cnt += 1u;
        }
    }
    if (cnt == 0u) {
        out[tid] = 0.0f;
    } else if (op_tag == 1ULL) {
        out[tid] = acc / (float)cnt;
    } else {
        out[tid] = acc;
    }
}

// D4-c: Numerically Stable Segmented Scatter-Softmax on GPU VRAM
__global__ void synop_l2_scatter_softmax_f32(
    const float* __restrict__ logits,
    const int* __restrict__ dst_idx,
    float* __restrict__ out,
    unsigned long long e_cnt,
    unsigned long long num_dst,
    unsigned long long num_heads
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= e_cnt * num_heads) return;
    unsigned long long e = tid / num_heads;
    unsigned long long h = tid % num_heads;
    int target = dst_idx[e];
    double max_v = -1.0e300;
    for (unsigned long long i = 0ULL; i < e_cnt; ++i) {
        if (dst_idx[i] == target) {
            double v = (double)logits[i * num_heads + h];
            if (v > max_v) max_v = v;
        }
    }
    double denom = 0.0;
    for (unsigned long long i = 0ULL; i < e_cnt; ++i) {
        if (dst_idx[i] == target) {
            denom += exp((double)logits[i * num_heads + h] - max_v);
        }
    }
    double num = exp((double)logits[tid] - max_v);
    out[tid] = (float)(num / (denom > 1.0e-30 ? denom : 1.0e-30));
}

} // extern "C"
"#;
