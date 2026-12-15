//! Layer 2 (`synop-tensor`) PyO3 bindings exposed as `synop._core.tensor`:
//! - Generalized `einsum` contraction
//! - Exact linear algebra (`cholesky`, `lu`, `qr`, `eigh`, `svd`, `solve`, `triangular_solve`,
//!   `inv`, `pinv`, `det`, `slogdet`, `matrix_norm`, `nuclear_norm`, `cond`, `matrix_exp`,
//!   `matrix_sqrt_spd`, `newton_schulz_orthogonalize`)
//! - Krylov iterative solvers (`solve_cg`, `solve_gmres`) & randomized spectral ops
//!   (`randomized_svd`, `hutchinson_trace`)
//! - Sparse CSR (`CsrMatrix`) & spatial/graph primitives (`knn_search`, `radius_search`,
//!   `ball_query`, `farthest_point_sampling`, `scatter_reduce`, `scatter_softmax`)

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_dtype::ScalarDType;
use synop_tensor::{
    ball_query as rust_ball_query, cusolver_handle_creates as rust_cusolver_handle_creates,
    cusolver_svd_calls as rust_cusolver_svd_calls, einsum as rust_einsum,
    farthest_point_sampling as rust_fps, gpu_krylov_kernel_launches as rust_gpu_krylov_launches,
    grouped_mm as rust_grouped_mm, knn_search as rust_knn_search,
    radius_search as rust_radius_search, scaled_mm as rust_scaled_mm,
    scatter_reduce as rust_scatter_reduce, scatter_softmax_gpu as rust_scatter_softmax_gpu,
    BsrMatrix, CooMatrix, CscMatrix, CsrMatrix, DenseLinearOperator, EighResult, EinsumSpec,
    ExactDecompositionEngine, InlineShapeStrides, KnnResult, KrylovIterativeSolver,
    LinalgBackendRegistry, LuResult, QrResult, RandomizedSpectralEngine, ScatterReduceOp,
    SparseSpatialBackendRegistry, SvdResult, Tensor as L2Tensor, TensorError, TensorMeta,
};

use super::foundation::PyDType;
use super::{cpu_ctx, PyTensor};

fn tensor_err(e: TensorError) -> PyErr {
    match e {
        TensorError::InvalidArgument(_)
        | TensorError::InvalidArgumentDetail(_)
        | TensorError::ShapeMismatch(_) => PyValueError::new_err(e.to_string()),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn to_l2(t: &PyTensor) -> L2Tensor {
    L2Tensor::from_dense(t.inner.clone())
}

fn from_l2(t: L2Tensor) -> PyTensor {
    PyTensor {
        inner: t.into_dense(),
    }
}

// ============================================================================
// Generalized Einsum
// ============================================================================

#[pyfunction]
fn einsum(equation: &str, operands: Vec<PyRef<'_, PyTensor>>) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let owned: Vec<L2Tensor> = operands.iter().map(|t| to_l2(t)).collect();
    let refs: Vec<&L2Tensor> = owned.iter().collect();
    let out = rust_einsum(&ctx, equation, &refs).map_err(tensor_err)?;
    Ok(from_l2(out))
}

// ============================================================================
// Exact Linear Algebra (ExactDecompositionEngine)
// ============================================================================

#[pyfunction]
#[pyo3(signature = (a, upper=false))]
fn cholesky(a: &PyTensor, upper: bool) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng.cholesky(&ctx, &to_l2(a), upper).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyfunction]
fn lu(a: &PyTensor) -> PyResult<(Vec<usize>, PyTensor, PyTensor, f64)> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let res = eng.lu(&ctx, &to_l2(a)).map_err(tensor_err)?;
    Ok((res.p, from_l2(res.l), from_l2(res.u), res.sign))
}

#[pyfunction]
#[pyo3(signature = (a, full_matrices=false))]
fn qr(a: &PyTensor, full_matrices: bool) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let res = eng.qr(&ctx, &to_l2(a), full_matrices).map_err(tensor_err)?;
    Ok((from_l2(res.q), from_l2(res.r)))
}

#[pyfunction]
fn eigh(a: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let res = eng.eigh(&ctx, &to_l2(a)).map_err(tensor_err)?;
    Ok((from_l2(res.eigenvalues), from_l2(res.eigenvectors)))
}

#[pyfunction]
#[pyo3(signature = (a, full_matrices=false))]
fn svd(a: &PyTensor, full_matrices: bool) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let res = eng.svd(&ctx, &to_l2(a), full_matrices).map_err(tensor_err)?;
    Ok((from_l2(res.u), from_l2(res.s), from_l2(res.vt)))
}

#[pyfunction]
fn solve(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng.solve(&ctx, &to_l2(a), &to_l2(b)).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyfunction]
#[pyo3(signature = (a, b, upper=false, unit_diagonal=false))]
fn triangular_solve(
    a: &PyTensor,
    b: &PyTensor,
    upper: bool,
    unit_diagonal: bool,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng
        .triangular_solve(&ctx, &to_l2(a), &to_l2(b), upper, unit_diagonal)
        .map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyfunction]
fn inv(a: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng.inv(&ctx, &to_l2(a)).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyfunction]
#[pyo3(signature = (a, rcond=1e-6))]
fn pinv(a: &PyTensor, rcond: f64) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng.pinv(&ctx, &to_l2(a), rcond).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyfunction]
fn det(a: &PyTensor) -> PyResult<f64> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    eng.det(&ctx, &to_l2(a)).map_err(tensor_err)
}

#[pyfunction]
fn slogdet(a: &PyTensor) -> PyResult<(f64, f64)> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    eng.slogdet(&ctx, &to_l2(a)).map_err(tensor_err)
}

#[pyfunction]
#[pyo3(signature = (a, ord=None))]
fn matrix_norm(a: &PyTensor, ord: Option<f64>) -> PyResult<f64> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    eng.matrix_norm(&ctx, &to_l2(a), ord).map_err(tensor_err)
}

#[pyfunction]
fn nuclear_norm(a: &PyTensor) -> PyResult<f64> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    eng.nuclear_norm(&ctx, &to_l2(a)).map_err(tensor_err)
}

#[pyfunction]
fn cond(a: &PyTensor) -> PyResult<f64> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    eng.cond(&ctx, &to_l2(a)).map_err(tensor_err)
}

#[pyfunction]
fn matrix_exp(a: &PyTensor) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let out = eng.matrix_exp(&ctx, &to_l2(a)).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyfunction]
#[pyo3(signature = (a, eps=1e-12))]
fn matrix_sqrt_spd(a: &PyTensor, eps: f64) -> PyResult<(PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let eng = ExactDecompositionEngine::new();
    let (s, is) = eng.matrix_sqrt_spd(&ctx, &to_l2(a), eps).map_err(tensor_err)?;
    Ok((from_l2(s), from_l2(is)))
}

#[pyfunction]
#[pyo3(signature = (g, steps=5, eps=1e-7))]
fn newton_schulz_orthogonalize(g: &PyTensor, steps: usize, eps: f64) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = ExactDecompositionEngine::newton_schulz_orthogonalize_tensor(
        &ctx,
        &to_l2(g),
        steps,
        eps,
    )
    .map_err(tensor_err)?;
    Ok(from_l2(out))
}

// ============================================================================
// Krylov Iterative & Randomized Spectral Solvers
// ============================================================================

#[pyfunction]
#[pyo3(signature = (a, b, max_iters=200, rtol=1e-6, atol=1e-8))]
fn solve_cg(
    a: &PyTensor,
    b: &PyTensor,
    max_iters: u32,
    rtol: f64,
    atol: f64,
) -> PyResult<(PyTensor, u32, f64)> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(a), true, true).map_err(tensor_err)?;
    let solver = KrylovIterativeSolver::new(max_iters, rtol, atol);
    let (x, iters, rel_res) = solver
        .solve_cg(&ctx, &op, &to_l2(b), None)
        .map_err(tensor_err)?;
    Ok((from_l2(x), iters, rel_res))
}

#[pyfunction]
#[pyo3(signature = (a, b, restart_m=32, max_iters=200, rtol=1e-6))]
fn solve_gmres(
    a: &PyTensor,
    b: &PyTensor,
    restart_m: u16,
    max_iters: u32,
    rtol: f64,
) -> PyResult<(PyTensor, u32, f64)> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(a), false, false).map_err(tensor_err)?;
    let solver = KrylovIterativeSolver::for_deq_gmres(restart_m, max_iters, rtol);
    let (x, iters, rel_res) = solver
        .solve_gmres(&ctx, &op, &to_l2(b), None)
        .map_err(tensor_err)?;
    Ok((from_l2(x), iters, rel_res))
}

#[pyfunction]
#[pyo3(signature = (a, target_rank, oversampling=8, power_iterations=2, seed=42))]
fn randomized_svd(
    a: &PyTensor,
    target_rank: usize,
    oversampling: usize,
    power_iterations: usize,
    seed: u64,
) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(a), false, false).map_err(tensor_err)?;
    let eng = RandomizedSpectralEngine::new(oversampling, power_iterations, seed);
    let res = eng
        .randomized_svd(&ctx, &op, target_rank)
        .map_err(tensor_err)?;
    Ok((from_l2(res.u), from_l2(res.s), from_l2(res.vt)))
}

#[pyfunction]
#[pyo3(signature = (a, num_samples=64, seed=42))]
fn hutchinson_trace(a: &PyTensor, num_samples: usize, seed: u64) -> PyResult<f64> {
    let ctx = cpu_ctx()?;
    let op = DenseLinearOperator::new(to_l2(a), false, false).map_err(tensor_err)?;
    let eng = RandomizedSpectralEngine::new(8, 2, seed);
    eng.hutchinson_trace(&ctx, &op, num_samples)
        .map_err(tensor_err)
}

// ============================================================================
// Sparse CSR Matrix & Spatial/Graph Primitives
// ============================================================================

#[pyclass(name = "CsrMatrix")]
#[derive(Clone)]
pub struct PyCsrMatrix {
    inner: CsrMatrix,
}

#[pymethods]
impl PyCsrMatrix {
    #[staticmethod]
    #[pyo3(signature = (dense, eps=0.0))]
    fn from_dense(dense: &PyTensor, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let csr = CsrMatrix::from_dense(&ctx, &to_l2(dense), eps).map_err(tensor_err)?;
        Ok(Self { inner: csr })
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows
    }

    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.rows, self.inner.cols)
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    #[getter]
    fn crow_indices(&self) -> Vec<i32> {
        self.inner.crow_indices.clone()
    }

    #[getter]
    fn col_indices(&self) -> Vec<i32> {
        self.inner.col_indices.clone()
    }

    #[getter]
    fn values(&self) -> Vec<f32> {
        self.inner.values.clone()
    }

    fn transpose(&self) -> Self {
        Self {
            inner: self.inner.transpose(),
        }
    }

    fn spmm(&self, rhs: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.spmm(&ctx, &to_l2(rhs)).map_err(tensor_err)?;
        Ok(from_l2(out))
    }

    fn spmv(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.spmv(&ctx, &to_l2(x)).map_err(tensor_err)?;
        Ok(from_l2(out))
    }

    fn sddmm(&self, lhs: &PyTensor, rhs: &PyTensor) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .sddmm(&ctx, &to_l2(lhs), &to_l2(rhs))
            .map_err(tensor_err)?;
        Ok(Self { inner: out })
    }

    fn __repr__(&self) -> String {
        format!(
            "CsrMatrix(shape=({}, {}), nnz={})",
            self.inner.rows,
            self.inner.cols,
            self.inner.nnz()
        )
    }
}

#[pyfunction]
fn knn_search(
    points: &PyTensor,
    queries: &PyTensor,
    k: usize,
) -> PyResult<(Vec<Vec<usize>>, Vec<Vec<f32>>)> {
    let ctx = cpu_ctx()?;
    let res = rust_knn_search(&ctx, &to_l2(points), &to_l2(queries), k).map_err(tensor_err)?;
    Ok((res.indices, res.dists_sq))
}

#[pyfunction]
fn radius_search(
    points: &PyTensor,
    queries: &PyTensor,
    radius: f32,
) -> PyResult<Vec<(usize, usize, f32)>> {
    let ctx = cpu_ctx()?;
    rust_radius_search(&ctx, &to_l2(points), &to_l2(queries), radius).map_err(tensor_err)
}

#[pyfunction]
fn ball_query(
    points: &PyTensor,
    queries: &PyTensor,
    radius: f32,
    max_samples: usize,
) -> PyResult<Vec<Vec<usize>>> {
    let ctx = cpu_ctx()?;
    rust_ball_query(&ctx, &to_l2(points), &to_l2(queries), radius, max_samples).map_err(tensor_err)
}

#[pyfunction]
#[pyo3(signature = (points, num_samples, start_idx=0))]
fn farthest_point_sampling(
    points: &PyTensor,
    num_samples: usize,
    start_idx: usize,
) -> PyResult<Vec<usize>> {
    let ctx = cpu_ctx()?;
    rust_fps(&ctx, &to_l2(points), num_samples, start_idx).map_err(tensor_err)
}

#[pyfunction]
#[pyo3(signature = (src, dst_indices, num_dst, reduce="sum"))]
fn scatter_reduce(
    src: &PyTensor,
    dst_indices: Vec<usize>,
    num_dst: usize,
    reduce: &str,
) -> PyResult<PyTensor> {
    let op = match reduce.to_ascii_lowercase().as_str() {
        "sum" => ScatterReduceOp::Sum,
        "mean" => ScatterReduceOp::Mean,
        "max" => ScatterReduceOp::Max,
        "min" => ScatterReduceOp::Min,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown scatter_reduce mode '{other}' (expected 'sum', 'mean', 'max', 'min')"
            )))
        }
    };
    let ctx = cpu_ctx()?;
    let out = rust_scatter_reduce(&ctx, &to_l2(src), &dst_indices, num_dst, op).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyfunction]
fn scatter_softmax(
    edge_logits: &PyTensor,
    dst_indices: Vec<usize>,
    num_dst: usize,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let out = rust_scatter_softmax_gpu(&ctx, &to_l2(edge_logits), &dst_indices, num_dst)
        .map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyfunction]
#[pyo3(signature = (a, b, scale_a=1.0, scale_b=1.0, out_dtype=None))]
fn scaled_mm(
    a: &PyTensor,
    b: &PyTensor,
    scale_a: f32,
    scale_b: f32,
    out_dtype: Option<&PyDType>,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let dt = out_dtype.map_or(ScalarDType::F32, |d| d.inner);
    let out = rust_scaled_mm(&ctx, &to_l2(a), &to_l2(b), scale_a, scale_b, dt).map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyfunction]
#[pyo3(signature = (x_packed, expert_weights, group_ends, transpose_w=false))]
fn grouped_mm(
    x_packed: &PyTensor,
    expert_weights: Vec<PyRef<'_, PyTensor>>,
    group_ends: Vec<usize>,
    transpose_w: bool,
) -> PyResult<PyTensor> {
    let ctx = cpu_ctx()?;
    let owned: Vec<L2Tensor> = expert_weights.iter().map(|w| to_l2(w)).collect();
    let refs: Vec<&L2Tensor> = owned.iter().collect();
    let out = rust_grouped_mm(&ctx, &to_l2(x_packed), &refs, &group_ends, transpose_w)
        .map_err(tensor_err)?;
    Ok(from_l2(out))
}

#[pyclass(name = "CooMatrix")]
#[derive(Clone)]
pub struct PyCooMatrix {
    inner: CooMatrix,
}

#[pymethods]
impl PyCooMatrix {
    #[new]
    fn new(
        rows: usize,
        cols: usize,
        row_indices: Vec<i32>,
        col_indices: Vec<i32>,
        values: Vec<f32>,
    ) -> PyResult<Self> {
        let inner = CooMatrix::new(rows, cols, row_indices, col_indices, values).map_err(tensor_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.rows, self.inner.cols)
    }
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }
    fn to_csr(&self) -> PyCsrMatrix {
        PyCsrMatrix {
            inner: self.inner.to_csr(),
        }
    }
}

#[pyclass(name = "CscMatrix")]
#[derive(Clone)]
pub struct PyCscMatrix {
    inner: CscMatrix,
}

#[pymethods]
impl PyCscMatrix {
    #[staticmethod]
    fn from_csr(csr: &PyCsrMatrix) -> Self {
        Self {
            inner: csr.inner.to_csc(),
        }
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.nrows, self.inner.ncols)
    }
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }
    fn spmm(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(from_l2(self.inner.spmm(&ctx, &to_l2(x)).map_err(tensor_err)?))
    }
}

#[pyclass(name = "BsrMatrix")]
#[derive(Clone)]
pub struct PyBsrMatrix {
    inner: BsrMatrix,
}

#[pymethods]
impl PyBsrMatrix {
    #[new]
    fn new(
        block_rows: usize,
        block_cols: usize,
        block_r: usize,
        block_c: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        blocks: Vec<f32>,
    ) -> PyResult<Self> {
        let inner = BsrMatrix::new(block_rows, block_cols, block_r, block_c, row_ptr, col_idx, blocks)
            .map_err(tensor_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (
            self.inner.block_rows * self.inner.block_r,
            self.inner.block_cols * self.inner.block_c,
        )
    }

    fn spmm(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(from_l2(self.inner.spmm(&ctx, &to_l2(x)).map_err(tensor_err)?))
    }
}

#[pyclass(name = "EinsumSpec", frozen)]
pub struct PyEinsumSpec {
    inner: EinsumSpec,
}

#[pymethods]
impl PyEinsumSpec {
    #[staticmethod]
    fn parse(equation: &str, operand_ranks: Vec<usize>) -> PyResult<Self> {
        let inner = EinsumSpec::parse(equation, &operand_ranks).map_err(tensor_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn inputs(&self) -> Vec<String> {
        self.inner
            .inputs
            .iter()
            .map(|v| v.iter().collect())
            .collect()
    }

    #[getter]
    fn output(&self) -> String {
        self.inner.output.iter().collect()
    }
}

#[pyfunction]
fn contiguous_shape_strides(shape: Vec<i64>) -> PyResult<(Vec<i64>, Vec<i64>)> {
    let s = InlineShapeStrides::contiguous(&shape).map_err(tensor_err)?;
    let r = shape.len();
    Ok((s.dims[..r].to_vec(), s.strides[..r].to_vec()))
}

#[pyfunction]
fn tensor_meta<'py>(py: Python<'py>, x: &PyTensor) -> PyResult<Bound<'py, PyDict>> {
    let l2 = to_l2(x);
    let m: TensorMeta = l2.meta().map_err(tensor_err)?;
    let r = m.rank as usize;
    let d = PyDict::new(py);
    d.set_item("rank", m.rank)?;
    d.set_item("numel", m.numel)?;
    d.set_item("byte_len", m.byte_len)?;
    d.set_item("is_contiguous", m.is_contiguous)?;
    d.set_item("dims", m.inline.dims[..r].to_vec())?;
    d.set_item("strides", m.inline.strides[..r].to_vec())?;
    d.set_item("storage_format", format!("{:?}", m.storage_format))?;
    Ok(d)
}

#[pyfunction]
fn linalg_telemetry_counters<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let _ = (
        LinalgBackendRegistry::global(),
        SparseSpatialBackendRegistry::global(),
    );
    let _: Option<(
        EighResult,
        KnnResult,
        LuResult,
        QrResult,
        SvdResult,
        synop_tensor::CpuLinalgBackend,
        synop_tensor::CudaLinalgBackend,
        synop_tensor::CpuSparseSpatialBackend,
        synop_tensor::CudaSparseSpatialBackend,
        synop_tensor::CsrDeviceBuffers,
        synop_tensor::CudaSolverHandle,
        synop_tensor::CusolverDnVTable,
        synop_tensor::TensorResult<()>,
        Box<dyn synop_tensor::LinalgBackend>,
        Box<dyn synop_tensor::SparseSpatialBackend>,
    )> = None;
    let d = PyDict::new(py);
    d.set_item("cusolver_handle_creates", rust_cusolver_handle_creates())?;
    d.set_item("cusolver_svd_calls", rust_cusolver_svd_calls())?;
    d.set_item("gpu_krylov_kernel_launches", rust_gpu_krylov_launches())?;
    Ok(d)
}

pub fn register_tensor_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "tensor")?;
    m.add_class::<PyCsrMatrix>()?;
    m.add_class::<PyCooMatrix>()?;
    m.add_class::<PyCscMatrix>()?;
    m.add_class::<PyBsrMatrix>()?;
    m.add_class::<PyEinsumSpec>()?;
    m.add_function(wrap_pyfunction!(contiguous_shape_strides, &m)?)?;
    m.add_function(wrap_pyfunction!(tensor_meta, &m)?)?;
    m.add_function(wrap_pyfunction!(linalg_telemetry_counters, &m)?)?;
    m.add_function(wrap_pyfunction!(einsum, &m)?)?;
    m.add_function(wrap_pyfunction!(scaled_mm, &m)?)?;
    m.add_function(wrap_pyfunction!(grouped_mm, &m)?)?;
    m.add_function(wrap_pyfunction!(cholesky, &m)?)?;
    m.add_function(wrap_pyfunction!(lu, &m)?)?;
    m.add_function(wrap_pyfunction!(qr, &m)?)?;
    m.add_function(wrap_pyfunction!(eigh, &m)?)?;
    m.add_function(wrap_pyfunction!(svd, &m)?)?;
    m.add_function(wrap_pyfunction!(solve, &m)?)?;
    m.add_function(wrap_pyfunction!(triangular_solve, &m)?)?;
    m.add_function(wrap_pyfunction!(inv, &m)?)?;
    m.add_function(wrap_pyfunction!(pinv, &m)?)?;
    m.add_function(wrap_pyfunction!(det, &m)?)?;
    m.add_function(wrap_pyfunction!(slogdet, &m)?)?;
    m.add_function(wrap_pyfunction!(matrix_norm, &m)?)?;
    m.add_function(wrap_pyfunction!(nuclear_norm, &m)?)?;
    m.add_function(wrap_pyfunction!(cond, &m)?)?;
    m.add_function(wrap_pyfunction!(matrix_exp, &m)?)?;
    m.add_function(wrap_pyfunction!(matrix_sqrt_spd, &m)?)?;
    m.add_function(wrap_pyfunction!(newton_schulz_orthogonalize, &m)?)?;
    m.add_function(wrap_pyfunction!(solve_cg, &m)?)?;
    m.add_function(wrap_pyfunction!(solve_gmres, &m)?)?;
    m.add_function(wrap_pyfunction!(randomized_svd, &m)?)?;
    m.add_function(wrap_pyfunction!(hutchinson_trace, &m)?)?;
    m.add_function(wrap_pyfunction!(knn_search, &m)?)?;
    m.add_function(wrap_pyfunction!(radius_search, &m)?)?;
    m.add_function(wrap_pyfunction!(ball_query, &m)?)?;
    m.add_function(wrap_pyfunction!(farthest_point_sampling, &m)?)?;
    m.add_function(wrap_pyfunction!(scatter_reduce, &m)?)?;
    m.add_function(wrap_pyfunction!(scatter_softmax, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
