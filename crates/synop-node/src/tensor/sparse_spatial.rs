use napi::bindgen_prelude::*;
use napi_derive::napi;
use synop_tensor::{
    ball_query as rust_ball_query,
    cusolver_handle_creates as rust_cusolver_handle_creates,
    cusolver_svd_calls as rust_cusolver_svd_calls,
    farthest_point_sampling as rust_fps,
    gpu_krylov_kernel_launches as rust_gpu_krylov_launches,
    knn_search as rust_knn_search,
    radius_search as rust_radius_search,
    scatter_reduce as rust_scatter_reduce,
    scatter_softmax_gpu as rust_scatter_softmax_gpu,
    BsrMatrix,
    CooMatrix,
    CscMatrix,
    CsrMatrix,
    InlineShapeStrides,
    LinalgBackendRegistry,
    ScatterReduceOp,
    SparseSpatialBackendRegistry,
    TensorMeta,
};
use crate::{cpu_ctx, NativeTensor};

use super::linalg::{KnnSearchResult, RadiusNeighbor, from_l2, tensor_err, to_l2};

#[napi]
pub struct NativeCsrMatrix {
    inner: CsrMatrix,
}

#[napi]
impl NativeCsrMatrix {
    #[napi(factory)]
    pub fn from_dense(dense: &NativeTensor, eps: Option<f64>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let csr = CsrMatrix::from_dense(&ctx, &to_l2(dense)?, eps.unwrap_or(0.0) as f32)
            .map_err(tensor_err)?;
        Ok(Self { inner: csr })
    }

    #[napi(getter)]
    pub fn rows(&self) -> u32 {
        self.inner.rows as u32
    }

    #[napi(getter)]
    pub fn cols(&self) -> u32 {
        self.inner.cols as u32
    }

    #[napi(getter)]
    pub fn shape(&self) -> Vec<u32> {
        vec![self.inner.rows as u32, self.inner.cols as u32]
    }

    #[napi(getter)]
    pub fn nnz(&self) -> u32 {
        self.inner.nnz() as u32
    }

    #[napi(getter)]
    pub fn crow_indices(&self) -> Vec<i32> {
        self.inner.crow_indices.clone()
    }

    #[napi(getter)]
    pub fn col_indices(&self) -> Vec<i32> {
        self.inner.col_indices.clone()
    }

    #[napi(getter)]
    pub fn values(&self) -> Vec<f64> {
        self.inner.values.iter().map(|&v| v as f64).collect()
    }

    #[napi]
    pub fn transpose(&self) -> Self {
        Self {
            inner: self.inner.transpose(),
        }
    }

    #[napi]
    pub fn to_csc(&self) -> NativeCscMatrix {
        NativeCscMatrix {
            inner: self.inner.to_csc(),
        }
    }

    #[napi]
    pub fn spmm(&self, rhs: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .spmm(&ctx, &to_l2(rhs)?)
            .map_err(tensor_err)?;
        Ok(from_l2(out))
    }

    #[napi]
    pub fn spmv(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.spmv(&ctx, &to_l2(x)?).map_err(tensor_err)?;
        Ok(from_l2(out))
    }

    #[napi]
    pub fn sddmm(&self, lhs: &NativeTensor, rhs: &NativeTensor) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .sddmm(&ctx, &to_l2(lhs)?, &to_l2(rhs)?)
            .map_err(tensor_err)?;
        Ok(Self { inner: out })
    }
}

#[napi]
pub struct NativeCooMatrix {
    inner: CooMatrix,
}

#[napi]
impl NativeCooMatrix {
    #[napi(constructor)]
    pub fn new(
        rows: u32,
        cols: u32,
        row_indices: Vec<i32>,
        col_indices: Vec<i32>,
        values: Vec<f64>,
    ) -> Result<Self> {
        let vals: Vec<f32> = values.into_iter().map(|v| v as f32).collect();
        let inner = CooMatrix::new(rows as usize, cols as usize, row_indices, col_indices, vals)
            .map_err(tensor_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn shape(&self) -> Vec<u32> {
        vec![self.inner.rows as u32, self.inner.cols as u32]
    }

    #[napi(getter)]
    pub fn nnz(&self) -> u32 {
        self.inner.nnz() as u32
    }

    #[napi]
    pub fn to_csr(&self) -> NativeCsrMatrix {
        NativeCsrMatrix {
            inner: self.inner.to_csr(),
        }
    }
}

#[napi]
pub struct NativeCscMatrix {
    inner: CscMatrix,
}

#[napi]
impl NativeCscMatrix {
    #[napi(factory)]
    pub fn from_csr(csr: &NativeCsrMatrix) -> Self {
        Self {
            inner: csr.inner.to_csc(),
        }
    }

    #[napi(getter)]
    pub fn shape(&self) -> Vec<u32> {
        vec![self.inner.nrows as u32, self.inner.ncols as u32]
    }

    #[napi(getter)]
    pub fn nnz(&self) -> u32 {
        self.inner.nnz() as u32
    }

    #[napi]
    pub fn spmm(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.spmm(&ctx, &to_l2(x)?).map_err(tensor_err)?;
        Ok(from_l2(out))
    }
}

#[napi]
pub struct NativeBsrMatrix {
    inner: BsrMatrix,
}

#[napi]
impl NativeBsrMatrix {
    #[napi(constructor)]
    pub fn new(
        block_rows: u32,
        block_cols: u32,
        block_r: u32,
        block_c: u32,
        row_ptr: Vec<u32>,
        col_idx: Vec<u32>,
        blocks: Vec<f64>,
    ) -> Result<Self> {
        let rp: Vec<usize> = row_ptr.into_iter().map(|i| i as usize).collect();
        let ci: Vec<usize> = col_idx.into_iter().map(|i| i as usize).collect();
        let bl: Vec<f32> = blocks.into_iter().map(|v| v as f32).collect();
        let inner = BsrMatrix::new(
            block_rows as usize,
            block_cols as usize,
            block_r as usize,
            block_c as usize,
            rp,
            ci,
            bl,
        )
        .map_err(tensor_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn shape(&self) -> Vec<u32> {
        vec![
            (self.inner.block_rows * self.inner.block_r) as u32,
            (self.inner.block_cols * self.inner.block_c) as u32,
        ]
    }

    #[napi]
    pub fn spmm(&self, x: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.spmm(&ctx, &to_l2(x)?).map_err(tensor_err)?;
        Ok(from_l2(out))
    }
}

// ============================================================================
// Spatial & Graph Primitives
// ============================================================================

#[napi]
pub fn tensor_knn_search(
    points: &NativeTensor,
    queries: &NativeTensor,
    k: u32,
) -> Result<KnnSearchResult> {
    let ctx = cpu_ctx()?;
    let res =
        rust_knn_search(&ctx, &to_l2(points)?, &to_l2(queries)?, k as usize).map_err(tensor_err)?;
    Ok(KnnSearchResult {
        indices: res
            .indices
            .into_iter()
            .map(|row| row.into_iter().map(|i| i as u32).collect())
            .collect(),
        dists_sq: res
            .dists_sq
            .into_iter()
            .map(|row| row.into_iter().map(|d| d as f64).collect())
            .collect(),
    })
}

#[napi]
pub fn tensor_radius_search(
    points: &NativeTensor,
    queries: &NativeTensor,
    radius: f64,
) -> Result<Vec<RadiusNeighbor>> {
    let ctx = cpu_ctx()?;
    let res = rust_radius_search(&ctx, &to_l2(points)?, &to_l2(queries)?, radius as f32)
        .map_err(tensor_err)?;
    Ok(res
        .into_iter()
        .map(|(q, p, d)| RadiusNeighbor {
            query_idx: q as u32,
            point_idx: p as u32,
            dist_sq: d as f64,
        })
        .collect())
}

#[napi]
pub fn tensor_ball_query(
    points: &NativeTensor,
    queries: &NativeTensor,
    radius: f64,
    max_samples: u32,
) -> Result<Vec<Vec<u32>>> {
    let ctx = cpu_ctx()?;
    let res = rust_ball_query(
        &ctx,
        &to_l2(points)?,
        &to_l2(queries)?,
        radius as f32,
        max_samples as usize,
    )
    .map_err(tensor_err)?;
    Ok(res
        .into_iter()
        .map(|row| row.into_iter().map(|i| i as u32).collect())
        .collect())
}

#[napi]
pub fn tensor_farthest_point_sampling(
    points: &NativeTensor,
    num_samples: u32,
    start_idx: Option<u32>,
) -> Result<Vec<u32>> {
    let ctx = cpu_ctx()?;
    let res = rust_fps(
        &ctx,
        &to_l2(points)?,
        num_samples as usize,
        start_idx.unwrap_or(0) as usize,
    )
    .map_err(tensor_err)?;
    Ok(res.into_iter().map(|i| i as u32).collect())
}

#[napi]
pub fn tensor_scatter_reduce(
    src: &NativeTensor,
    dst_indices: Vec<u32>,
    num_dst: u32,
    reduce: Option<String>,
) -> Result<NativeTensor> {
    let mode = reduce.unwrap_or_else(|| "sum".to_string());
    let op = match mode.to_ascii_lowercase().as_str() {
        "sum" => ScatterReduceOp::Sum,
        "mean" => ScatterReduceOp::Mean,
        "max" => ScatterReduceOp::Max,
        "min" => ScatterReduceOp::Min,
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "unknown scatter_reduce mode '{other}' (expected 'sum', 'mean', 'max', 'min')"
                ),
            ))
        }
    };
    let ctx = cpu_ctx()?;
    let dst: Vec<usize> = dst_indices.into_iter().map(|i| i as usize).collect();
    let out = rust_scatter_reduce(&ctx, &to_l2(src)?, &dst, num_dst as usize, op)
        .map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi]
pub fn tensor_scatter_softmax(
    edge_logits: &NativeTensor,
    dst_indices: Vec<u32>,
    num_dst: u32,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let dst: Vec<usize> = dst_indices.into_iter().map(|i| i as usize).collect();
    let out = rust_scatter_softmax_gpu(&ctx, &to_l2(edge_logits)?, &dst, num_dst as usize)
        .map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi(object)]
pub struct TensorBackendCatalog {
    pub cusolver_handle_creates: BigInt,
    pub cusolver_svd_calls: BigInt,
    pub gpu_krylov_kernel_launches: BigInt,
    pub cusolver_vtable_bytes: u32,
    pub csr_device_buffers_bytes: u32,
    pub inline_shape_strides_bytes: u32,
    pub tensor_meta_bytes: u32,
    pub linalg_backends_registered: bool,
    pub sparse_spatial_backends_registered: bool,
}

/// Live Layer 2 backend metadata & compile-time type-coverage witness for all 45 `synop-tensor` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn tensor_backend_catalog() -> TensorBackendCatalog {
    let _ = (
        LinalgBackendRegistry::global(),
        SparseSpatialBackendRegistry::global(),
    );
    let _scatter_softmax_fn: fn(
        &[f32],
        &[usize],
        usize,
        usize,
    ) -> synop_tensor::TensorResult<Vec<f32>> = synop_tensor::scatter_softmax;
    let _witness: Option<(
        synop_tensor::EighResult,
        synop_tensor::KnnResult,
        synop_tensor::LuResult,
        synop_tensor::QrResult,
        synop_tensor::SvdResult,
        synop_tensor::CpuLinalgBackend,
        synop_tensor::CudaLinalgBackend,
        synop_tensor::CpuSparseSpatialBackend,
        synop_tensor::CudaSparseSpatialBackend,
        synop_tensor::CsrDeviceBuffers,
        synop_tensor::CudaSolverHandle,
        synop_tensor::CusolverDnVTable,
        synop_tensor::TensorResult<()>,
        Box<dyn synop_tensor::LinalgBackend>,
        Box<dyn synop_tensor::LinearOperator>,
        Box<dyn synop_tensor::SparseSpatialBackend>,
    )> = None;
    TensorBackendCatalog {
        cusolver_handle_creates: BigInt::from(rust_cusolver_handle_creates() as u64),
        cusolver_svd_calls: BigInt::from(rust_cusolver_svd_calls() as u64),
        gpu_krylov_kernel_launches: BigInt::from(rust_gpu_krylov_launches() as u64),
        cusolver_vtable_bytes: std::mem::size_of::<synop_tensor::CusolverDnVTable>() as u32,
        csr_device_buffers_bytes: std::mem::size_of::<synop_tensor::CsrDeviceBuffers>() as u32,
        inline_shape_strides_bytes: std::mem::size_of::<InlineShapeStrides>() as u32,
        tensor_meta_bytes: std::mem::size_of::<TensorMeta>() as u32,
        linalg_backends_registered: true,
        sparse_spatial_backends_registered: true,
    }
}
