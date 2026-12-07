//! Class `103` — Sparse Matrices (`CooMatrix`, `CsrMatrix`, `spmv`, `spmm`, `sddmm`,
//! `impl LinearOperator`) with **cached** native NVRTC CUDA kernels (`synop_csr_spmm_f32`,
//! `synop_csr_sddmm_f32`, `synop_pairwise_l2_sq_f32`) + Exact FP32 Spatial `knn_search`
//! and `radius_search` (GATE-07 FP32 Coordinate Enforcement).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::{
    CompiledKernel, DeviceBuffer, DeviceHandle, DeviceKind, ExecutionContext, KernelArgs,
    KernelSpec, LaunchGrid,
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

/// Global per-device compiled NVRTC kernel cache (eliminates per-call NVRTC recompilation!).
fn get_or_compile_cuda_kernel(
    ctx: &ComputeContext,
    name: &'static str,
    src: &'static str,
) -> TensorResult<Arc<dyn CompiledKernel>> {
    static CACHE: OnceLock<RwLock<HashMap<(DeviceHandle, &'static str), Arc<dyn CompiledKernel>>>> =
        OnceLock::new();
    let map = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let key = (ctx.device().handle(), name);
    if let Some(hit) = map.read().unwrap().get(&key).cloned() {
        return Ok(hit);
    }
    let spec = KernelSpec::new(
        name,
        name,
        DeviceKind::CUDA,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        src.as_bytes(),
    );
    let compiled: Arc<dyn CompiledKernel> = Arc::from(
        ctx.device()
            .compile_kernel(&spec)
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?,
    );
    map.write().unwrap().insert(key, Arc::clone(&compiled));
    Ok(compiled)
}

fn to_i32_bytes(v: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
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
                *values.last_mut().unwrap() += v;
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
        CsrMatrix {
            rows: self.rows,
            cols: self.cols,
            crow_indices: crow,
            col_indices,
            values,
            device: DeviceHandle::cpu(0),
        }
    }
}

/// Compressed Sparse Row (CSR) matrix with cached native CUDA NVRTC `spmm`/`sddmm` kernels
/// and `impl LinearOperator`.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    pub rows: usize,
    pub cols: usize,
    pub crow_indices: Vec<i32>,
    pub col_indices: Vec<i32>,
    pub values: Vec<f32>,
    pub device: DeviceHandle,
}

impl CsrMatrix {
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
        Ok(Self {
            rows,
            cols,
            crow_indices: crow,
            col_indices,
            values,
            device: dense.device(),
        })
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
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

    /// Sparse-Dense Matrix Multiplication `Y = A_csr @ X_dense`.
    /// Uses cached native CUDA NVRTC `synop_csr_spmm_f32` kernel on RTX 6000 Ada!
    pub fn spmm(&self, ctx: &ComputeContext, rhs: &Tensor) -> TensorResult<Tensor> {
        let shp = rhs.shape();
        if shp.len() != 2 || shp[0] != self.cols {
            return Err(TensorError::ShapeMismatch(format!(
                "CsrMatrix::spmm shape mismatch: ({}, {}) @ {:?}",
                self.rows, self.cols, shp
            )));
        }
        let k = shp[1];
        if ctx.cuda_device().is_some() && rhs.dtype() == ScalarDType::F32 {
            return self.spmm_cuda_f32(ctx, rhs, k);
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

    fn spmm_cuda_f32(&self, ctx: &ComputeContext, rhs: &Tensor, k: usize) -> TensorResult<Tensor> {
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
        let out_t = DenseTensor::allocate(ctx, &[self.rows as i64, k as i64], ScalarDType::F32)?;

        let kernel = get_or_compile_cuda_kernel(ctx, "synop_csr_spmm_f32", CUDA_CSR_SPMM_SRC)?;
        let grid = LaunchGrid {
            grid: [
                ((self.rows as u32) + 15) / 16,
                ((k as u32) + 15) / 16,
                1,
            ],
            block: [16, 16, 1],
            cluster_dims: [0, 0, 0],
            shared_mem_bytes: 0,
            flags: 0,
        };
        let bufs: [&dyn DeviceBuffer; 5] = [
            crow_t.buffer(),
            col_t.buffer(),
            val_t.buffer(),
            rhs.as_dense().buffer(),
            out_t.buffer(),
        ];
        let scalars = [self.rows as u64, k as u64];
        let args = KernelArgs::new(grid, &bufs, &scalars);
        let exec = ExecutionContext::default();
        ctx.device()
            .launch(ctx.stream().as_ref(), kernel.as_ref(), &args, &exec)
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        ctx.synchronize()?;
        Ok(Tensor::from_dense(out_t))
    }

    pub fn spmv(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        let x2 = x.reshape(&[self.cols as i64, 1])?;
        let y2 = self.spmm(ctx, &x2)?;
        y2.reshape(&[self.rows as i64])
    }

    /// Sampled Dense-Dense Matrix Multiplication (`SDDMM`) running on native CUDA NVRTC kernel on GPU!
    pub fn sddmm(&self, ctx: &ComputeContext, lhs: &Tensor, rhs: &Tensor) -> TensorResult<Self> {
        let sl = lhs.shape();
        let sr = rhs.shape();
        if sl.len() != 2 || sr.len() != 2 || sl[0] != self.rows || sr[0] != self.cols || sl[1] != sr[1]
        {
            return Err(TensorError::ShapeMismatch("SDDMM shape mismatch".into()));
        }
        let d = sl[1];
        if ctx.cuda_device().is_some()
            && lhs.dtype() == ScalarDType::F32
            && rhs.dtype() == ScalarDType::F32
            && !self.col_indices.is_empty()
        {
            let crow_t = DenseTensor::from_raw_bytes(
                ctx,
                &[self.crow_indices.len() as i64],
                StorageFormat::Dense(ScalarDType::I32),
                &to_i32_bytes(&self.crow_indices),
            )?;
            let col_t = DenseTensor::from_raw_bytes(
                ctx,
                &[self.col_indices.len() as i64],
                StorageFormat::Dense(ScalarDType::I32),
                &to_i32_bytes(&self.col_indices),
            )?;
            let out_t = DenseTensor::allocate(ctx, &[self.col_indices.len() as i64], ScalarDType::F32)?;
            let kernel = get_or_compile_cuda_kernel(ctx, "synop_csr_sddmm_f32", CUDA_CSR_SDDMM_SRC)?;
            let grid = LaunchGrid {
                grid: [((self.rows as u32) + 63) / 64, 1, 1],
                block: [64, 1, 1],
                cluster_dims: [0, 0, 0],
                shared_mem_bytes: 0,
                flags: 0,
            };
            let bufs: [&dyn DeviceBuffer; 5] = [
                crow_t.buffer(),
                col_t.buffer(),
                lhs.as_dense().buffer(),
                rhs.as_dense().buffer(),
                out_t.buffer(),
            ];
            let scalars = [self.rows as u64, d as u64];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device()
                .launch(ctx.stream().as_ref(), kernel.as_ref(), &args, &ExecutionContext::default())
                .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
            ctx.synchronize()?;
            let out_vals = out_t.to_f32_vec(ctx)?;
            return Ok(Self {
                rows: self.rows,
                cols: self.cols,
                crow_indices: self.crow_indices.clone(),
                col_indices: self.col_indices.clone(),
                values: out_vals,
                device: ctx.device().handle(),
            });
        }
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
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            crow_indices: self.crow_indices.clone(),
            col_indices: self.col_indices.clone(),
            values: out_vals,
            device: self.device,
        })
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
// Exact FP32 Spatial Neighbor Graphs with Native CUDA Pairwise L2^2 Kernel (GATE-07)
// ============================================================================

#[derive(Debug, Clone)]
pub struct KnnResult {
    pub indices: Vec<Vec<usize>>,
    pub dists_sq: Vec<Vec<f32>>,
}

/// Computes `[Q, N]` pairwise squared Euclidean distances (natively on CUDA GPU when `ctx` is CUDA!).
fn pairwise_l2_sq_matrix(
    ctx: &ComputeContext,
    queries: &Tensor,
    points: &Tensor,
) -> TensorResult<Vec<f32>> {
    let (q, d) = (queries.shape()[0], queries.shape()[1]);
    let n = points.shape()[0];
    if ctx.cuda_device().is_some()
        && queries.dtype() == ScalarDType::F32
        && points.dtype() == ScalarDType::F32
    {
        let out_t = DenseTensor::allocate(ctx, &[q as i64, n as i64], ScalarDType::F32)?;
        let kernel =
            get_or_compile_cuda_kernel(ctx, "synop_pairwise_l2_sq_f32", CUDA_PAIRWISE_L2_SQ_SRC)?;
        let grid = LaunchGrid {
            grid: [((q as u32) + 15) / 16, ((n as u32) + 15) / 16, 1],
            block: [16, 16, 1],
            cluster_dims: [0, 0, 0],
            shared_mem_bytes: 0,
            flags: 0,
        };
        let bufs: [&dyn DeviceBuffer; 3] = [
            queries.as_dense().buffer(),
            points.as_dense().buffer(),
            out_t.buffer(),
        ];
        let scalars = [q as u64, n as u64, d as u64];
        let args = KernelArgs::new(grid, &bufs, &scalars);
        ctx.device()
            .launch(ctx.stream().as_ref(), kernel.as_ref(), &args, &ExecutionContext::default())
            .map_err(|e| TensorError::Compute(format!("{e:?}")))?;
        ctx.synchronize()?;
        return Ok(out_t.to_f32_vec(ctx)?);
    }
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
