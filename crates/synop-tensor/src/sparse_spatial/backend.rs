use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::{
    DeviceBuffer, DeviceKind, ExecutionContext, KernelArgs, KernelSpec, LaunchGrid,
};

use crate::meta::{Tensor, TensorError, TensorResult};

use super::sparse::CsrMatrix;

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
            [(csr.rows as u32).div_ceil(16), (k as u32).div_ceil(16), 1],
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
        let grid = LaunchGrid::new_1d((csr.rows as u32).div_ceil(64), 64);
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
            [(q as u32).div_ceil(16), (n as u32).div_ceil(16), 1],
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

pub(super) const L2_SPARSE_GRAPH_CUDA_SRC: &str = r#"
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
