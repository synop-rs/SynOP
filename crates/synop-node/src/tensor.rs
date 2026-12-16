//! Layer 2 (`synop-tensor`) Node-API v9 bindings:
//! - Generalized `einsum` contraction & `EinsumSpec` parser
//! - Shape/stride & `TensorMeta` inspection
//! - Exact linear algebra (`cholesky`, `lu`, `qr`, `eigh`, `svd`, `solve`, `triangular_solve`,
//!   `inv`, `pinv`, `det`, `slogdet`, `matrix_norm`, `nuclear_norm`, `cond`, `matrix_exp`,
//!   `matrix_sqrt_spd`, `newton_schulz_orthogonalize`)
//! - Krylov iterative solvers (`solve_cg`, `solve_gmres`) & randomized spectral ops
//!   (`randomized_svd`, `hutchinson_trace`), `scaled_mm`, `grouped_mm`
//! - Sparse matrices (`CsrMatrix`, `CooMatrix`, `CscMatrix`, `BsrMatrix`)
//! - Spatial & graph primitives (`knn_search`, `radius_search`, `ball_query`,
//!   `farthest_point_sampling`, `scatter_reduce`, `scatter_softmax`)

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dtype::ScalarDType;
use synop_tensor::{
    ball_query as rust_ball_query, cusolver_handle_creates as rust_cusolver_handle_creates,
    cusolver_svd_calls as rust_cusolver_svd_calls, einsum as rust_einsum,
    farthest_point_sampling as rust_fps, gpu_krylov_kernel_launches as rust_gpu_krylov_launches,
    grouped_mm as rust_grouped_mm, knn_search as rust_knn_search,
    radius_search as rust_radius_search, scaled_mm as rust_scaled_mm,
    scatter_reduce as rust_scatter_reduce, scatter_softmax_gpu as rust_scatter_softmax_gpu,
    BsrMatrix, CooMatrix, CscMatrix, CsrMatrix, DenseLinearOperator, EinsumSpec,
    ExactDecompositionEngine, InlineShapeStrides, KrylovIterativeSolver, LinalgBackendRegistry,
    RandomizedSpectralEngine, ScatterReduceOp, SparseSpatialBackendRegistry, Tensor as L2Tensor,
    TensorError, TensorMeta,
};

use crate::{cpu_ctx, NativeTensor};

fn tensor_err(e: TensorError) -> Error {
    match e {
        TensorError::InvalidArgument(_)
        | TensorError::InvalidArgumentDetail(_)
        | TensorError::ShapeMismatch(_) => Error::new(Status::InvalidArg, e.to_string()),
        _ => Error::new(Status::GenericFailure, e.to_string()),
    }
}

fn to_l2(t: &NativeTensor) -> Result<L2Tensor> {
    Ok(L2Tensor::from_dense(t.tensor_ref()?.clone()))
}

fn from_l2(t: L2Tensor) -> NativeTensor {
    NativeTensor::from_inner(t.into_dense())
}

fn parse_dtype(name: &str) -> Result<ScalarDType> {
    match name.to_ascii_lowercase().as_str() {
        "f32" | "float32" => Ok(ScalarDType::F32),
        "f64" | "float64" => Ok(ScalarDType::F64),
        "f16" | "float16" => Ok(ScalarDType::F16),
        "bf16" | "bfloat16" => Ok(ScalarDType::BF16),
        "i32" | "int32" => Ok(ScalarDType::I32),
        "i64" | "int64" => Ok(ScalarDType::I64),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown dtype '{other}'"),
        )),
    }
}

// ============================================================================
// Compound Result Handles
// ============================================================================

#[napi]
pub struct NativeLuResult {
    p: Vec<u32>,
    l: synop_compute::DenseTensor,
    u: synop_compute::DenseTensor,
    sign: f64,
}

#[napi]
impl NativeLuResult {
    #[napi(getter)]
    pub fn p(&self) -> Vec<u32> {
        self.p.clone()
    }
    #[napi]
    pub fn l(&self) -> NativeTensor {
        NativeTensor::from_inner(self.l.clone())
    }
    #[napi]
    pub fn u(&self) -> NativeTensor {
        NativeTensor::from_inner(self.u.clone())
    }
    #[napi(getter)]
    pub fn sign(&self) -> f64 {
        self.sign
    }
}

#[napi]
pub struct NativeQrResult {
    q: synop_compute::DenseTensor,
    r: synop_compute::DenseTensor,
}

#[napi]
impl NativeQrResult {
    #[napi]
    pub fn q(&self) -> NativeTensor {
        NativeTensor::from_inner(self.q.clone())
    }
    #[napi]
    pub fn r(&self) -> NativeTensor {
        NativeTensor::from_inner(self.r.clone())
    }
}

#[napi]
pub struct NativeEighResult {
    eigenvalues: synop_compute::DenseTensor,
    eigenvectors: synop_compute::DenseTensor,
}

#[napi]
impl NativeEighResult {
    #[napi]
    pub fn eigenvalues(&self) -> NativeTensor {
        NativeTensor::from_inner(self.eigenvalues.clone())
    }
    #[napi]
    pub fn eigenvectors(&self) -> NativeTensor {
        NativeTensor::from_inner(self.eigenvectors.clone())
    }
}

#[napi]
pub struct NativeSvdResult {
    u: synop_compute::DenseTensor,
    s: synop_compute::DenseTensor,
    vt: synop_compute::DenseTensor,
}

#[napi]
impl NativeSvdResult {
    #[napi]
    pub fn u(&self) -> NativeTensor {
        NativeTensor::from_inner(self.u.clone())
    }
    #[napi]
    pub fn s(&self) -> NativeTensor {
        NativeTensor::from_inner(self.s.clone())
    }
    #[napi]
    pub fn vt(&self) -> NativeTensor {
        NativeTensor::from_inner(self.vt.clone())
    }
}

#[napi]
pub struct NativeMatrixSqrtResult {
    sqrt: synop_compute::DenseTensor,
    inv_sqrt: synop_compute::DenseTensor,
}

#[napi]
impl NativeMatrixSqrtResult {
    #[napi]
    pub fn sqrt(&self) -> NativeTensor {
        NativeTensor::from_inner(self.sqrt.clone())
    }
    #[napi]
    pub fn inv_sqrt(&self) -> NativeTensor {
        NativeTensor::from_inner(self.inv_sqrt.clone())
    }
}

#[napi]
pub struct NativeKrylovResult {
    solution: synop_compute::DenseTensor,
    iterations: u32,
    rel_residual: f64,
}

#[napi]
impl NativeKrylovResult {
    #[napi]
    pub fn solution(&self) -> NativeTensor {
        NativeTensor::from_inner(self.solution.clone())
    }
    #[napi(getter)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
    #[napi(getter)]
    pub fn rel_residual(&self) -> f64 {
        self.rel_residual
    }
}

#[napi(object)]
pub struct SlogdetResult {
    pub sign: f64,
    pub logabsdet: f64,
}

#[napi(object)]
pub struct EinsumSpecInfo {
    pub inputs: Vec<String>,
    pub output: String,
}

#[napi(object)]
pub struct ShapeStridesInfo {
    pub dims: Vec<i64>,
    pub strides: Vec<i64>,
}

#[napi(object)]
pub struct TensorMetaInfo {
    pub rank: u32,
    pub numel: i64,
    pub byte_len: i64,
    pub is_contiguous: bool,
    pub dims: Vec<i64>,
    pub strides: Vec<i64>,
    pub storage_format: String,
}

#[napi(object)]
pub struct LinalgTelemetryInfo {
    pub cusolver_handle_creates: BigInt,
    pub cusolver_svd_calls: BigInt,
    pub gpu_krylov_kernel_launches: BigInt,
}

#[napi(object)]
pub struct KnnSearchResult {
    pub indices: Vec<Vec<u32>>,
    pub dists_sq: Vec<Vec<f64>>,
}

#[napi(object)]
pub struct RadiusNeighbor {
    pub query_idx: u32,
    pub point_idx: u32,
    pub dist_sq: f64,
}

// ============================================================================
// Generalized Einsum & Meta
// ============================================================================

#[napi]
pub fn tensor_einsum(equation: String, operands: Vec<&NativeTensor>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let mut owned = Vec::with_capacity(operands.len());
    for op in operands {
        owned.push(to_l2(op)?);
    }
    let refs: Vec<&L2Tensor> = owned.iter().collect();
    let out = rust_einsum(&ctx, &equation, &refs).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi]
pub fn tensor_parse_einsum_spec(
    equation: String,
    operand_ranks: Vec<u32>,
) -> Result<EinsumSpecInfo> {
    let ranks: Vec<usize> = operand_ranks.into_iter().map(|r| r as usize).collect();
    let spec = EinsumSpec::parse(&equation, &ranks).map_err(tensor_err)?;
    Ok(EinsumSpecInfo {
        inputs: spec.inputs.iter().map(|v| v.iter().collect()).collect(),
        output: spec.output.iter().collect(),
    })
}

#[napi]
pub fn tensor_contiguous_shape_strides(shape: Vec<i64>) -> Result<ShapeStridesInfo> {
    let s = InlineShapeStrides::contiguous(&shape).map_err(tensor_err)?;
    let r = shape.len();
    Ok(ShapeStridesInfo {
        dims: s.dims[..r].to_vec(),
        strides: s.strides[..r].to_vec(),
    })
}

#[napi]
pub fn tensor_meta(x: &NativeTensor) -> Result<TensorMetaInfo> {
    let l2 = to_l2(x)?;
    let m: TensorMeta = l2.meta().map_err(tensor_err)?;
    let r = m.rank as usize;
    Ok(TensorMetaInfo {
        rank: m.rank as u32,
        numel: m.numel as i64,
        byte_len: m.byte_len as i64,
        is_contiguous: m.is_contiguous,
        dims: m.inline.dims[..r].to_vec(),
        strides: m.inline.strides[..r].to_vec(),
        storage_format: format!("{:?}", m.storage_format),
    })
}

#[napi]
pub fn tensor_linalg_telemetry_counters() -> LinalgTelemetryInfo {
    let _ = (
        LinalgBackendRegistry::global(),
        SparseSpatialBackendRegistry::global(),
    );
    LinalgTelemetryInfo {
        cusolver_handle_creates: BigInt::from(rust_cusolver_handle_creates() as u64),
        cusolver_svd_calls: BigInt::from(rust_cusolver_svd_calls() as u64),
        gpu_krylov_kernel_launches: BigInt::from(rust_gpu_krylov_launches() as u64),
    }
}

// ============================================================================
// Exact Linear Algebra
// ============================================================================

#[napi]
pub fn tensor_cholesky(a: &NativeTensor, upper: Option<bool>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng
        .cholesky(&ctx, &to_l2(a)?, upper.unwrap_or(false))
        .map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi]
pub fn tensor_lu(a: &NativeTensor) -> Result<NativeLuResult> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let res = eng.lu(&ctx, &to_l2(a)?).map_err(tensor_err)?;
    Ok(NativeLuResult {
        p: res.p.into_iter().map(|i| i as u32).collect(),
        l: res.l.into_dense(),
        u: res.u.into_dense(),
        sign: res.sign,
    })
}

#[napi]
pub fn tensor_qr(a: &NativeTensor, full_matrices: Option<bool>) -> Result<NativeQrResult> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let res = eng
        .qr(&ctx, &to_l2(a)?, full_matrices.unwrap_or(false))
        .map_err(tensor_err)?;
    Ok(NativeQrResult {
        q: res.q.into_dense(),
        r: res.r.into_dense(),
    })
}

#[napi]
pub fn tensor_eigh(a: &NativeTensor) -> Result<NativeEighResult> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let res = eng.eigh(&ctx, &to_l2(a)?).map_err(tensor_err)?;
    Ok(NativeEighResult {
        eigenvalues: res.eigenvalues.into_dense(),
        eigenvectors: res.eigenvectors.into_dense(),
    })
}

#[napi]
pub fn tensor_svd(a: &NativeTensor, full_matrices: Option<bool>) -> Result<NativeSvdResult> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let res = eng
        .svd(&ctx, &to_l2(a)?, full_matrices.unwrap_or(false))
        .map_err(tensor_err)?;
    Ok(NativeSvdResult {
        u: res.u.into_dense(),
        s: res.s.into_dense(),
        vt: res.vt.into_dense(),
    })
}

#[napi]
pub fn tensor_solve(a: &NativeTensor, b: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng.solve(&ctx, &to_l2(a)?, &to_l2(b)?).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi]
pub fn tensor_triangular_solve(
    a: &NativeTensor,
    b: &NativeTensor,
    upper: Option<bool>,
    unit_diagonal: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng
        .triangular_solve(
            &ctx,
            &to_l2(a)?,
            &to_l2(b)?,
            upper.unwrap_or(false),
            unit_diagonal.unwrap_or(false),
        )
        .map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi]
pub fn tensor_inv(a: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng.inv(&ctx, &to_l2(a)?).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi]
pub fn tensor_pinv(a: &NativeTensor, rcond: Option<f64>) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng
        .pinv(&ctx, &to_l2(a)?, rcond.unwrap_or(1e-6))
        .map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi]
pub fn tensor_det(a: &NativeTensor) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    eng.det(&ctx, &to_l2(a)?).map_err(tensor_err)
}

#[napi]
pub fn tensor_slogdet(a: &NativeTensor) -> Result<SlogdetResult> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let (sign, logabsdet) = eng.slogdet(&ctx, &to_l2(a)?).map_err(tensor_err)?;
    Ok(SlogdetResult { sign, logabsdet })
}

#[napi]
pub fn tensor_matrix_norm(a: &NativeTensor, ord: Option<f64>) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    eng.matrix_norm(&ctx, &to_l2(a)?, ord).map_err(tensor_err)
}

#[napi]
pub fn tensor_nuclear_norm(a: &NativeTensor) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    eng.nuclear_norm(&ctx, &to_l2(a)?).map_err(tensor_err)
}

#[napi]
pub fn tensor_cond(a: &NativeTensor) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    eng.cond(&ctx, &to_l2(a)?).map_err(tensor_err)
}

#[napi]
pub fn tensor_matrix_exp(a: &NativeTensor) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng.matrix_exp(&ctx, &to_l2(a)?).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi]
pub fn tensor_matrix_sqrt_spd(
    a: &NativeTensor,
    eps: Option<f64>,
) -> Result<NativeMatrixSqrtResult> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let (s, is) = eng
        .matrix_sqrt_spd(&ctx, &to_l2(a)?, eps.unwrap_or(1e-12))
        .map_err(tensor_err)?;
    Ok(NativeMatrixSqrtResult {
        sqrt: s.into_dense(),
        inv_sqrt: is.into_dense(),
    })
}

#[napi]
pub fn tensor_newton_schulz_orthogonalize(
    g: &NativeTensor,
    steps: Option<u32>,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = ExactDecompositionEngine::newton_schulz_orthogonalize_tensor(
        &ctx,
        &to_l2(g)?,
        steps.unwrap_or(5) as usize,
        eps.unwrap_or(1e-7),
    )
    .map_err(tensor_err)?;
    Ok(from_l2(out))
}

// ============================================================================
// Krylov Iterative, Randomized Spectral, Scaled/Grouped GEMM
// ============================================================================

#[napi]
pub fn tensor_solve_cg(
    a: &NativeTensor,
    b: &NativeTensor,
    max_iters: Option<u32>,
    rtol: Option<f64>,
    atol: Option<f64>,
) -> Result<NativeKrylovResult> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(a)?, true, true).map_err(tensor_err)?;
    let solver = KrylovIterativeSolver::new(
        max_iters.unwrap_or(200),
        rtol.unwrap_or(1e-6),
        atol.unwrap_or(1e-8),
    );
    let (x, iterations, rel_residual) = solver
        .solve_cg(&ctx, &op, &to_l2(b)?, None)
        .map_err(tensor_err)?;
    Ok(NativeKrylovResult {
        solution: x.into_dense(),
        iterations,
        rel_residual,
    })
}

#[napi]
pub fn tensor_solve_gmres(
    a: &NativeTensor,
    b: &NativeTensor,
    restart_m: Option<u32>,
    max_iters: Option<u32>,
    rtol: Option<f64>,
) -> Result<NativeKrylovResult> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(a)?, false, false).map_err(tensor_err)?;
    let solver = KrylovIterativeSolver::for_deq_gmres(
        restart_m.unwrap_or(32) as u16,
        max_iters.unwrap_or(200),
        rtol.unwrap_or(1e-6),
    );
    let (x, iterations, rel_residual) = solver
        .solve_gmres(&ctx, &op, &to_l2(b)?, None)
        .map_err(tensor_err)?;
    Ok(NativeKrylovResult {
        solution: x.into_dense(),
        iterations,
        rel_residual,
    })
}

#[napi]
pub fn tensor_randomized_svd(
    a: &NativeTensor,
    target_rank: u32,
    oversampling: Option<u32>,
    power_iterations: Option<u32>,
    seed: Option<BigInt>,
) -> Result<NativeSvdResult> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(a)?, false, false).map_err(tensor_err)?;
    let s_u64 = seed.map_or(42u64, |b| b.get_u64().1);
    let eng = RandomizedSpectralEngine::new(
        oversampling.unwrap_or(8) as usize,
        power_iterations.unwrap_or(2) as usize,
        s_u64,
    );
    let res = eng
        .randomized_svd(&ctx, &op, target_rank as usize)
        .map_err(tensor_err)?;
    Ok(NativeSvdResult {
        u: res.u.into_dense(),
        s: res.s.into_dense(),
        vt: res.vt.into_dense(),
    })
}

#[napi]
pub fn tensor_hutchinson_trace(
    a: &NativeTensor,
    num_samples: Option<u32>,
    seed: Option<BigInt>,
) -> Result<f64> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(a)?, false, false).map_err(tensor_err)?;
    let s_u64 = seed.map_or(42u64, |b| b.get_u64().1);
    let eng = RandomizedSpectralEngine::new(8, 2, s_u64);
    eng.hutchinson_trace(&ctx, &op, num_samples.unwrap_or(64) as usize)
        .map_err(tensor_err)
}

#[napi]
pub fn tensor_scaled_mm(
    a: &NativeTensor,
    b: &NativeTensor,
    scale_a: Option<f64>,
    scale_b: Option<f64>,
    out_dtype: Option<String>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let dt = match out_dtype {
        Some(name) => parse_dtype(&name)?,
        None => ScalarDType::F32,
    };
    let out = rust_scaled_mm(
        &ctx,
        &to_l2(a)?,
        &to_l2(b)?,
        scale_a.unwrap_or(1.0) as f32,
        scale_b.unwrap_or(1.0) as f32,
        dt,
    )
    .map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[napi]
pub fn tensor_grouped_mm(
    x_packed: &NativeTensor,
    expert_weights: Vec<&NativeTensor>,
    group_ends: Vec<u32>,
    transpose_w: Option<bool>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let mut owned = Vec::with_capacity(expert_weights.len());
    for w in expert_weights {
        owned.push(to_l2(w)?);
    }
    let refs: Vec<&L2Tensor> = owned.iter().collect();
    let ends: Vec<usize> = group_ends.into_iter().map(|e| e as usize).collect();
    let out = rust_grouped_mm(
        &ctx,
        &to_l2(x_packed)?,
        &refs,
        &ends,
        transpose_w.unwrap_or(false),
    )
    .map_err(tensor_err)?;
    Ok(from_l2(out))
}

// ============================================================================
// Sparse Matrices (CSR / COO / CSC / BSR)
// ============================================================================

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
