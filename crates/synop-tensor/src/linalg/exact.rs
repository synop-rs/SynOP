//! Class `101` — Gate 0 `LinearOperator` DIP Trait (`0 E0191`), `ExactDecompositionEngine`
//! (SVD, QR, Eigh, Cholesky, LU, Solve, TriangularSolve, Inv, Pinv, Det, Slogdet, Norm, NuclearNorm, Cond —
//! with live GPU `cuSOLVER` + FP64-accumulated pure-Rust LAPACK), and `KrylovIterativeSolver`
//! (Matrix-Free `CG`, `GMRES(m)`, `BiCGSTAB`, `MINRES`).

use synop_compute::{matmul_ex, ComputeContext};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::DeviceHandle;

use crate::linalg::backend::{LinalgBackend, LinalgBackendRegistry};
use crate::meta::{Tensor, TensorError, TensorResult};

// ============================================================================
// Gate 0 DIP Trait: LinearOperator (0 E0191, Send + Sync)
// Shared by KrylovIterativeSolver, RandomizedSpectralEngine, AND L3a HvpLinearOperator!
// ============================================================================

pub trait LinearOperator: Send + Sync {
    fn shape(&self) -> (usize, usize);
    fn dtype(&self) -> ScalarDType;
    fn device(&self) -> DeviceHandle;
    fn is_symmetric(&self) -> bool {
        false
    }
    fn is_positive_definite(&self) -> bool {
        false
    }

    /// Computes `y = A @ x` where `x` has shape `[n]` or `[n, 1]`.
    fn matvec(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor>;

    /// Computes `y = A^T @ x` where `x` has shape `[m]` or `[m, 1]`.
    fn rmatvec(&self, ctx: &ComputeContext, y: &Tensor) -> TensorResult<Tensor>;

    /// Computes `Y = A @ X` where `X` has shape `[n, k]` (preserves `F64` / `F32` precision!).
    fn matmat(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        let (m, _n) = self.shape();
        let k = x.shape()[1];
        let n = x.shape()[0];
        let dt = self.dtype();
        let xv = x.to_f64_vec(ctx)?;
        let mut out = vec![0.0f64; m * k];
        for col in 0..k {
            let col_vec: Vec<f64> = (0..n).map(|r| xv[r * k + col]).collect();
            let col_t = from_f64_back(ctx, &[n as i64], &col_vec, dt)?;
            let y_col = self.matvec(ctx, &col_t)?.to_f64_vec(ctx)?;
            for r in 0..m {
                out[r * k + col] = y_col[r];
            }
        }
        from_f64_back(ctx, &[m as i64, k as i64], &out, dt)
    }

    /// Computes `Y = A^T @ X` where `X` has shape `[m, k]` (preserves `F64` / `F32` precision!).
    fn rmatmat(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        let (_m, n) = self.shape();
        let k = x.shape()[1];
        let m = x.shape()[0];
        let dt = self.dtype();
        let xv = x.to_f64_vec(ctx)?;
        let mut out = vec![0.0f64; n * k];
        for col in 0..k {
            let col_vec: Vec<f64> = (0..m).map(|r| xv[r * k + col]).collect();
            let col_t = from_f64_back(ctx, &[m as i64], &col_vec, dt)?;
            let y_col = self.rmatvec(ctx, &col_t)?.to_f64_vec(ctx)?;
            for r in 0..n {
                out[r * k + col] = y_col[r];
            }
        }
        from_f64_back(ctx, &[n as i64, k as i64], &out, dt)
    }
}

const _: Option<&dyn LinearOperator> = None;

/// Concrete dense 2D matrix implementing [`LinearOperator`] using hardware `matmul_ex`.
#[derive(Clone)]
pub struct DenseLinearOperator {
    matrix: Tensor,
    symmetric: bool,
    spd: bool,
}

impl DenseLinearOperator {
    pub fn new(matrix: Tensor, symmetric: bool, spd: bool) -> TensorResult<Self> {
        if matrix.rank() != 2 {
            return Err(TensorError::InvalidArgument("DenseLinearOperator requires 2D tensor"));
        }
        Ok(Self {
            matrix,
            symmetric,
            spd,
        })
    }
}

impl LinearOperator for DenseLinearOperator {
    fn shape(&self) -> (usize, usize) {
        let s = self.matrix.shape();
        (s[0], s[1])
    }
    fn dtype(&self) -> ScalarDType {
        self.matrix.dtype()
    }
    fn device(&self) -> DeviceHandle {
        self.matrix.device()
    }
    fn is_symmetric(&self) -> bool {
        self.symmetric
    }
    fn is_positive_definite(&self) -> bool {
        self.spd
    }

    fn matvec(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        let n = self.matrix.shape()[1];
        let x2 = x.reshape(&[n as i64, 1])?;
        let y2 = self.matrix.matmul(ctx, &x2)?;
        let m = self.matrix.shape()[0];
        y2.reshape(&[m as i64])
    }

    fn rmatvec(&self, ctx: &ComputeContext, y: &Tensor) -> TensorResult<Tensor> {
        let m = self.matrix.shape()[0];
        let y2 = y.reshape(&[m as i64, 1])?;
        let x2 = if self.matrix.storage_format() == StorageFormat::Dense(ScalarDType::F32)
            && y2.storage_format() == StorageFormat::Dense(ScalarDType::F32)
        {
            Tensor::from_dense(matmul_ex(
                ctx,
                self.matrix.as_dense(),
                y2.as_dense(),
                true,
                false,
            )?)
        } else {
            self.matrix.transpose(ctx, 0, 1)?.matmul(ctx, &y2)?
        };
        let n = self.matrix.shape()[1];
        x2.reshape(&[n as i64])
    }

    fn matmat(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        self.matrix.matmul(ctx, x)
    }

    fn rmatmat(&self, ctx: &ComputeContext, x: &Tensor) -> TensorResult<Tensor> {
        if self.matrix.storage_format() == StorageFormat::Dense(ScalarDType::F32)
            && x.storage_format() == StorageFormat::Dense(ScalarDType::F32)
        {
            return Ok(Tensor::from_dense(matmul_ex(
                ctx,
                self.matrix.as_dense(),
                x.as_dense(),
                true,
                false,
            )?));
        }
        self.matrix.transpose(ctx, 0, 1)?.matmul(ctx, x)
    }
}

// ============================================================================
// Result Types for Exact Decompositions
// ============================================================================

pub struct SvdResult {
    pub u: Tensor,
    pub s: Tensor,
    pub vt: Tensor,
}

pub struct QrResult {
    pub q: Tensor,
    pub r: Tensor,
}

pub struct EighResult {
    pub eigenvalues: Tensor,
    pub eigenvectors: Tensor,
}

pub struct LuResult {
    pub p: Vec<usize>,
    pub l: Tensor,
    pub u: Tensor,
    pub sign: f64,
}

// ============================================================================
// Pure-Rust FP64-Accumulated LAPACK Core + Live cuSOLVER GPU Backend
// ============================================================================

/// Exact Decomposition Engine (`torch.linalg` parity):
/// - Automatically uses live NVIDIA `libcusolver.so.11` (`cusolverDnSpotrf`, `cusolverDnSsyevd`) on CUDA
///   when available, and high-precision FP64-accumulated pure-Rust LAPACK on CPU / OOT / F64.
pub struct ExactDecompositionEngine {
    pub prefer_cusolver_on_cuda: bool,
}

impl Default for ExactDecompositionEngine {
    fn default() -> Self {
        Self {
            prefer_cusolver_on_cuda: true,
        }
    }
}

fn from_f64_back(ctx: &ComputeContext, shape: &[i64], data: &[f64], dt: ScalarDType) -> TensorResult<Tensor> {
    if dt == ScalarDType::F64 {
        Tensor::from_f64(ctx, shape, data)
    } else {
        let f32v: Vec<f32> = data.iter().map(|&x| x as f32).collect();
        Tensor::from_f32(ctx, shape, &f32v)
    }
}

impl ExactDecompositionEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cholesky factorization `A = L L^T` (or `U^T U` when `upper == true`).
    /// Uses real `libcusolver.so.11` (`cusolverDnSpotrf`) on CUDA F32!
    pub fn cholesky(&self, ctx: &ComputeContext, a: &Tensor, upper: bool) -> TensorResult<Tensor> {
        let shp = a.shape();
        if shp.len() != 2 || shp[0] != shp[1] {
            return Err(TensorError::ShapeMismatch("cholesky requires square 2D matrix".into()));
        }
        let n = shp[0];
        if self.prefer_cusolver_on_cuda {
            if let Some(backend) = LinalgBackendRegistry::global().get(ctx.device_kind()) {
                if let Some(l) = backend.cholesky(ctx, a)? {
                    return if upper { l.transpose(ctx, 0, 1) } else { Ok(l) };
                }
            }
        }
        let av = a.to_f64_vec(ctx)?;
        let mut l = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = av[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return Err(TensorError::NotPositiveDefinite(
                            "cholesky: matrix is not positive definite",
                        ));
                    }
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        let lt = from_f64_back(ctx, &[n as i64, n as i64], &l, a.dtype())?;
        if upper {
            lt.transpose(ctx, 0, 1)
        } else {
            Ok(lt)
        }
    }

    /// Partial-pivoting LU decomposition `P A = L U`.
    pub fn lu(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<LuResult> {
        let shp = a.shape();
        if shp.len() != 2 || shp[0] != shp[1] {
            return Err(TensorError::ShapeMismatch("lu requires square 2D matrix".into()));
        }
        let n = shp[0];
        let mut u = a.to_f64_vec(ctx)?;
        let mut l = vec![0.0f64; n * n];
        for i in 0..n {
            l[i * n + i] = 1.0;
        }
        let mut p: Vec<usize> = (0..n).collect();
        let mut sign = 1.0f64;

        for k in 0..n {
            let mut piv = k;
            let mut max_v = u[k * n + k].abs();
            for i in (k + 1)..n {
                let v = u[i * n + k].abs();
                if v > max_v {
                    max_v = v;
                    piv = i;
                }
            }
            if max_v < 1e-14 {
                return Err(TensorError::SingularMatrix("lu: singular pivot"));
            }
            if piv != k {
                p.swap(k, piv);
                sign = -sign;
                for j in 0..n {
                    u.swap(k * n + j, piv * n + j);
                }
                for j in 0..k {
                    l.swap(k * n + j, piv * n + j);
                }
            }
            let diag = u[k * n + k];
            for i in (k + 1)..n {
                let factor = u[i * n + k] / diag;
                l[i * n + k] = factor;
                u[i * n + k] = 0.0;
                for j in (k + 1)..n {
                    u[i * n + j] -= factor * u[k * n + j];
                }
            }
        }
        Ok(LuResult {
            p,
            l: from_f64_back(ctx, &[n as i64, n as i64], &l, a.dtype())?,
            u: from_f64_back(ctx, &[n as i64, n as i64], &u, a.dtype())?,
            sign,
        })
    }

    /// Householder QR factorization `A = Q R` (`m x n`, supports reduced & full modes).
    /// Uses 100% GPU-resident `cusolverDnSgeqrf` + `cusolverDnSorgqr` on CUDA F32 (`!full_matrices && m >= n`).
    pub fn qr(&self, ctx: &ComputeContext, a: &Tensor, full_matrices: bool) -> TensorResult<QrResult> {
        let shp = a.shape();
        if shp.len() != 2 {
            return Err(TensorError::ShapeMismatch("qr requires 2D matrix".into()));
        }
        let (m, n) = (shp[0], shp[1]);
        if self.prefer_cusolver_on_cuda {
            if let Some(backend) = LinalgBackendRegistry::global().get(ctx.device_kind()) {
                if let Some((q, r)) = backend.qr(ctx, a, full_matrices)? {
                    return Ok(QrResult { q, r });
                }
            }
        }
        let k_min = m.min(n);
        let mut r = a.to_f64_vec(ctx)?;
        let mut q = vec![0.0f64; m * m];
        for i in 0..m {
            q[i * m + i] = 1.0;
        }

        for k in 0..k_min {
            let mut norm_sq = 0.0f64;
            for i in k..m {
                norm_sq += r[i * n + k] * r[i * n + k];
            }
            let norm = norm_sq.sqrt();
            if norm < 1e-15 {
                continue;
            }
            let sign = if r[k * n + k] >= 0.0 { 1.0 } else { -1.0 };
            let u0 = r[k * n + k] + sign * norm;
            let mut v = vec![0.0f64; m - k];
            v[0] = 1.0;
            let mut v_norm_sq = 1.0f64;
            for i in (k + 1)..m {
                let val = r[i * n + k] / u0;
                v[i - k] = val;
                v_norm_sq += val * val;
            }
            let beta = 2.0 / v_norm_sq;

            // R[k:, k:] -= beta * v * (v^T R[k:, k:])
            for j in k..n {
                let mut dot = 0.0f64;
                for i in k..m {
                    dot += v[i - k] * r[i * n + j];
                }
                let s = beta * dot;
                for i in k..m {
                    r[i * n + j] -= s * v[i - k];
                }
            }
            for i in (k + 1)..m {
                r[i * n + k] = 0.0;
            }
            // Q[:, k:] -= beta * (Q[:, k:] v) v^T
            for i in 0..m {
                let mut dot = 0.0f64;
                for j in k..m {
                    dot += q[i * m + j] * v[j - k];
                }
                let s = beta * dot;
                for j in k..m {
                    q[i * m + j] -= s * v[j - k];
                }
            }
        }

        let q_cols = if full_matrices { m } else { k_min };
        let r_rows = if full_matrices { m } else { k_min };
        let mut q_out = vec![0.0f64; m * q_cols];
        for i in 0..m {
            for j in 0..q_cols {
                q_out[i * q_cols + j] = q[i * m + j];
            }
        }
        let mut r_out = vec![0.0f64; r_rows * n];
        for i in 0..r_rows {
            for j in 0..n {
                r_out[i * n + j] = r[i * n + j];
            }
        }
        Ok(QrResult {
            q: from_f64_back(ctx, &[m as i64, q_cols as i64], &q_out, a.dtype())?,
            r: from_f64_back(ctx, &[r_rows as i64, n as i64], &r_out, a.dtype())?,
        })
    }

    /// Symmetric eigendecomposition `A = V diag(W) V^T` (ascending eigenvalues).
    /// Uses real `libcusolver.so.11` (`cusolverDnSsyevd`) on CUDA F32!
    pub fn eigh(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<EighResult> {
        let shp = a.shape();
        if shp.len() != 2 || shp[0] != shp[1] {
            return Err(TensorError::ShapeMismatch("eigh requires square symmetric 2D matrix".into()));
        }
        let n = shp[0];
        if self.prefer_cusolver_on_cuda {
            if let Some(backend) = LinalgBackendRegistry::global().get(ctx.device_kind()) {
                if let Some((w, v)) = backend.eigh(ctx, a)? {
                    return Ok(EighResult {
                        eigenvalues: w,
                        eigenvectors: v,
                    });
                }
            }
        }
        // Symmetrize & run cyclic Jacobi eigenvalue solver in FP64 (quadratically convergent!)
        let av = a.to_f64_vec(ctx)?;
        let mut d = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                d[i * n + j] = 0.5 * (av[i * n + j] + av[j * n + i]);
            }
        }
        let mut v = vec![0.0f64; n * n];
        for i in 0..n {
            v[i * n + i] = 1.0;
        }
        for _sweep in 0..100 {
            let mut max_off = 0.0f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = d[p * n + q];
                    max_off = max_off.max(apq.abs());
                    if apq.abs() < 1e-15 {
                        continue;
                    }
                    let app = d[p * n + p];
                    let aqq = d[q * n + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    d[p * n + p] = app - t * apq;
                    d[q * n + q] = aqq + t * apq;
                    d[p * n + q] = 0.0;
                    d[q * n + p] = 0.0;

                    for r in 0..n {
                        if r != p && r != q {
                            let drp = d[r * n + p];
                            let drq = d[r * n + q];
                            d[r * n + p] = c * drp - s * drq;
                            d[p * n + r] = d[r * n + p];
                            d[r * n + q] = s * drp + c * drq;
                            d[q * n + r] = d[r * n + q];
                        }
                    }
                    for r in 0..n {
                        let vrp = v[r * n + p];
                        let vrq = v[r * n + q];
                        v[r * n + p] = c * vrp - s * vrq;
                        v[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }
            if max_off < 1e-14 {
                break;
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| d[i * n + i].total_cmp(&d[j * n + j]));
        let w_sorted: Vec<f64> = order.iter().map(|&i| d[i * n + i]).collect();
        let mut v_sorted = vec![0.0f64; n * n];
        for (new_col, &old_col) in order.iter().enumerate() {
            for r in 0..n {
                v_sorted[r * n + new_col] = v[r * n + old_col];
            }
        }
        Ok(EighResult {
            eigenvalues: from_f64_back(ctx, &[n as i64], &w_sorted, a.dtype())?,
            eigenvectors: from_f64_back(ctx, &[n as i64, n as i64], &v_sorted, a.dtype())?,
        })
    }

    /// Exact Singular Value Decomposition `A = U diag(S) V^T` (descending singular values).
    /// Uses 100% GPU-resident `cusolverDnSgesvd` on CUDA F32 (both reduced & full modes, zero host copy!),
    /// with FP64 one-sided Jacobi SVD fallback for CPU / F64 / non-CUDA backends.
    pub fn svd(&self, ctx: &ComputeContext, a: &Tensor, full_matrices: bool) -> TensorResult<SvdResult> {
        let shp = a.shape();
        if shp.len() != 2 {
            return Err(TensorError::ShapeMismatch("svd requires 2D matrix".into()));
        }
        let (m, n) = (shp[0], shp[1]);
        if m < n {
            // Compute SVD of A^T = V diag(S) U^T then transpose!
            let at = a.transpose(ctx, 0, 1)?;
            let res = self.svd(ctx, &at, full_matrices)?;
            return Ok(SvdResult {
                u: res.vt.transpose(ctx, 0, 1)?,
                s: res.s,
                vt: res.u.transpose(ctx, 0, 1)?,
            });
        }
        if self.prefer_cusolver_on_cuda {
            if let Some(backend) = LinalgBackendRegistry::global().get(ctx.device_kind()) {
                if let Some((u, s, vt)) = backend.svd(ctx, a, full_matrices)? {
                    return Ok(SvdResult { u, s, vt });
                }
            }
        }
        // Now m >= n: One-sided Jacobi on columns of B = A (accumulating V)
        let mut b = a.to_f64_vec(ctx)?;
        let mut v = vec![0.0f64; n * n];
        for i in 0..n {
            v[i * n + i] = 1.0;
        }
        for _sweep in 0..100 {
            let mut max_cos = 0.0f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    let (mut app, mut aqq, mut apq) = (0.0f64, 0.0f64, 0.0f64);
                    for i in 0..m {
                        let bip = b[i * n + p];
                        let biq = b[i * n + q];
                        app += bip * bip;
                        aqq += biq * biq;
                        apq += bip * biq;
                    }
                    let denom = (app * aqq).sqrt();
                    if denom > 1e-30 {
                        max_cos = max_cos.max(apq.abs() / denom);
                    }
                    if apq.abs() <= 1e-15 * denom {
                        continue;
                    }
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;
                    for i in 0..m {
                        let bip = b[i * n + p];
                        let biq = b[i * n + q];
                        b[i * n + p] = c * bip - s * biq;
                        b[i * n + q] = s * bip + c * biq;
                    }
                    for i in 0..n {
                        let vip = v[i * n + p];
                        let viq = v[i * n + q];
                        v[i * n + p] = c * vip - s * viq;
                        v[i * n + q] = s * vip + c * viq;
                    }
                }
            }
            if max_cos < 1e-14 {
                break;
            }
        }

        let mut sigma: Vec<(f64, usize)> = (0..n)
            .map(|j| {
                let norm = (0..m).map(|i| b[i * n + j] * b[i * n + j]).sum::<f64>().sqrt();
                (norm, j)
            })
            .collect();
        sigma.sort_by(|a, b| b.0.total_cmp(&a.0));

        let k = n;
        let u_cols = if full_matrices { m } else { k };
        let mut s_out = vec![0.0f64; k];
        let mut u_out = vec![0.0f64; m * u_cols];
        let mut vt_out = vec![0.0f64; k * n];
        let mut valid_u_cols = 0usize;
        for (new_j, &(sv, old_j)) in sigma.iter().enumerate() {
            s_out[new_j] = sv;
            if sv > 1e-14 {
                for i in 0..m {
                    u_out[i * u_cols + new_j] = b[i * n + old_j] / sv;
                }
                valid_u_cols = new_j + 1;
            }
            for i in 0..n {
                vt_out[new_j * n + i] = v[i * n + old_j];
            }
        }
        // Complete ALL missing orthonormal columns of U (`valid_u_cols..u_cols`) via double-MGS
        // Gram-Schmidt so `U^T U == I` ALWAYS holds even for rank-deficient or zero matrices!
        for col in valid_u_cols..u_cols {
            let mut cand = vec![0.0f64; m];
            let mut best_norm = -1.0f64;
            let mut best_vec = vec![0.0f64; m];
            for e_idx in 0..m {
                cand.fill(0.0);
                cand[e_idx] = 1.0;
                // Double Modified Gram-Schmidt for machine-precision orthogonality
                for _reorth in 0..2 {
                    for prev in 0..col {
                        let dot: f64 = (0..m).map(|r| cand[r] * u_out[r * u_cols + prev]).sum();
                        for r in 0..m {
                            cand[r] -= dot * u_out[r * u_cols + prev];
                        }
                    }
                }
                let nrm = cand.iter().map(|&x| x * x).sum::<f64>().sqrt();
                if nrm > best_norm {
                    best_norm = nrm;
                    best_vec.copy_from_slice(&cand);
                }
                if nrm > 0.5 {
                    break;
                }
            }
            let inv_nrm = 1.0 / best_norm.max(1e-15);
            for r in 0..m {
                u_out[r * u_cols + col] = best_vec[r] * inv_nrm;
            }
        }

        Ok(SvdResult {
            u: from_f64_back(ctx, &[m as i64, u_cols as i64], &u_out, a.dtype())?,
            s: from_f64_back(ctx, &[k as i64], &s_out, a.dtype())?,
            vt: from_f64_back(ctx, &[k as i64, n as i64], &vt_out, a.dtype())?,
        })
    }

    /// Triangular linear solver `op(A) X = B` (`A` is lower or upper triangular).
    pub fn triangular_solve(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        b: &Tensor,
        upper: bool,
        unit_diagonal: bool,
    ) -> TensorResult<Tensor> {
        let sa = a.shape();
        let sb = b.shape();
        if sa.len() != 2 || sa[0] != sa[1] {
            return Err(TensorError::ShapeMismatch("triangular_solve requires square A".into()));
        }
        let n = sa[0];
        let (rhs_cols, was_1d) = match sb.len() {
            1 => (1, true),
            2 => (sb[1], false),
            _ => return Err(TensorError::ShapeMismatch("triangular_solve B must be 1D or 2D".into())),
        };
        if sb[0] != n {
            return Err(TensorError::ShapeMismatch("triangular_solve row mismatch".into()));
        }
        let av = a.to_f64_vec(ctx)?;
        let bv = b.to_f64_vec(ctx)?;
        let mut x = vec![0.0f64; n * rhs_cols];
        for col in 0..rhs_cols {
            if !upper {
                for i in 0..n {
                    let mut sum = bv[i * rhs_cols + col];
                    for k in 0..i {
                        sum -= av[i * n + k] * x[k * rhs_cols + col];
                    }
                    let diag = if unit_diagonal { 1.0 } else { av[i * n + i] };
                    if diag.abs() < 1e-15 {
                        return Err(TensorError::SingularMatrix("triangular_solve zero diagonal"));
                    }
                    x[i * rhs_cols + col] = sum / diag;
                }
            } else {
                for i in (0..n).rev() {
                    let mut sum = bv[i * rhs_cols + col];
                    for k in (i + 1)..n {
                        sum -= av[i * n + k] * x[k * rhs_cols + col];
                    }
                    let diag = if unit_diagonal { 1.0 } else { av[i * n + i] };
                    if diag.abs() < 1e-15 {
                        return Err(TensorError::SingularMatrix("triangular_solve zero diagonal"));
                    }
                    x[i * rhs_cols + col] = sum / diag;
                }
            }
        }
        let out_shape: Vec<i64> = if was_1d {
            vec![n as i64]
        } else {
            vec![n as i64, rhs_cols as i64]
        };
        from_f64_back(ctx, &out_shape, &x, a.dtype())
    }

    /// General linear solver `A X = B` via GPU `cusolverDnSgetrf + cusolverDnSgetrs` on CUDA F32
    /// or FP64 partial-pivoting LU on CPU / F64.
    pub fn solve(&self, ctx: &ComputeContext, a: &Tensor, b: &Tensor) -> TensorResult<Tensor> {
        if self.prefer_cusolver_on_cuda {
            if let Some(backend) = LinalgBackendRegistry::global().get(ctx.device_kind()) {
                if let Some(sol) = backend.solve(ctx, a, b)? {
                    return Ok(sol);
                }
            }
        }
        let lu = self.lu(ctx, a)?;
        let n = a.shape()[0];
        let sb = b.shape();
        let (rhs_cols, was_1d) = match sb.len() {
            1 => (1, true),
            2 => (sb[1], false),
            _ => return Err(TensorError::ShapeMismatch("solve B must be 1D or 2D".into())),
        };
        let bv = b.to_f64_vec(ctx)?;
        let mut pb = vec![0.0f64; n * rhs_cols];
        for i in 0..n {
            for c in 0..rhs_cols {
                pb[i * rhs_cols + c] = bv[lu.p[i] * rhs_cols + c];
            }
        }
        let pb_shape: Vec<i64> = if was_1d {
            vec![n as i64]
        } else {
            vec![n as i64, rhs_cols as i64]
        };
        let pb_t = from_f64_back(ctx, &pb_shape, &pb, a.dtype())?;
        let y = self.triangular_solve(ctx, &lu.l, &pb_t, false, true)?;
        self.triangular_solve(ctx, &lu.u, &y, true, false)
    }

    pub fn inv(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<Tensor> {
        let n = a.shape()[0];
        let eye = Tensor::eye(ctx, n, a.dtype())?;
        self.solve(ctx, a, &eye)
    }

    /// Moore-Penrose pseudoinverse `A^+ = V diag(1/S) U^T` with `rcond` threshold.
    pub fn pinv(&self, ctx: &ComputeContext, a: &Tensor, rcond: f64) -> TensorResult<Tensor> {
        let svd = self.svd(ctx, a, false)?;
        let sv = svd.s.to_f64_vec(ctx)?;
        let max_s = sv.first().copied().unwrap_or(0.0);
        let cutoff = rcond * max_s;
        let k = sv.len();
        let (m, n) = (a.shape()[0], a.shape()[1]);
        let uv = svd.u.to_f64_vec(ctx)?;
        let vtv = svd.vt.to_f64_vec(ctx)?;
        let mut out = vec![0.0f64; n * m];
        for idx in 0..k {
            if sv[idx] > cutoff {
                let inv_s = 1.0 / sv[idx];
                for r in 0..n {
                    let v_rk = vtv[idx * n + r] * inv_s;
                    for c in 0..m {
                        out[r * m + c] += v_rk * uv[c * k + idx];
                    }
                }
            }
        }
        from_f64_back(ctx, &[n as i64, m as i64], &out, a.dtype())
    }

    pub fn slogdet(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<(f64, f64)> {
        let lu = match self.lu(ctx, a) {
            Ok(lu) => lu,
            Err(TensorError::SingularMatrix(_)) => return Ok((0.0, f64::NEG_INFINITY)),
            Err(e) => return Err(e),
        };
        let n = a.shape()[0];
        let uv = lu.u.to_f64_vec(ctx)?;
        let mut sign = lu.sign;
        let mut logabs = 0.0f64;
        for i in 0..n {
            let d = uv[i * n + i];
            if d == 0.0 {
                return Ok((0.0, f64::NEG_INFINITY));
            }
            if d < 0.0 {
                sign = -sign;
            }
            logabs += d.abs().ln();
        }
        Ok((sign, logabs))
    }

    pub fn det(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<f64> {
        let (sign, logabs) = self.slogdet(ctx, a)?;
        if sign == 0.0 {
            Ok(0.0)
        } else {
            Ok(sign * logabs.exp())
        }
    }

    /// Matrix norm (`None` = Frobenius, `Some(1.0)` = max col sum, `Some(f64::INFINITY)` = max row sum,
    /// `Some(2.0)` = spectral norm / largest singular value).
    pub fn matrix_norm(&self, ctx: &ComputeContext, a: &Tensor, ord: Option<f64>) -> TensorResult<f64> {
        let shp = a.shape();
        if shp.len() != 2 {
            return Err(TensorError::ShapeMismatch("matrix_norm requires 2D matrix".into()));
        }
        let (m, n) = (shp[0], shp[1]);
        match ord {
            None => {
                let av = a.to_f64_vec(ctx)?;
                Ok(av.iter().map(|&x| x * x).sum::<f64>().sqrt())
            }
            Some(p) if (p - 2.0).abs() < 1e-12 => {
                let svd = self.svd(ctx, a, false)?;
                Ok(svd.s.to_f64_vec(ctx)?.first().copied().unwrap_or(0.0))
            }
            Some(p) if (p - 1.0).abs() < 1e-12 => {
                let av = a.to_f64_vec(ctx)?;
                let mut best = 0.0f64;
                for c in 0..n {
                    let s: f64 = (0..m).map(|r| av[r * n + c].abs()).sum();
                    best = best.max(s);
                }
                Ok(best)
            }
            Some(p) if p.is_infinite() && p.is_sign_positive() => {
                let av = a.to_f64_vec(ctx)?;
                let mut best = 0.0f64;
                for r in 0..m {
                    let s: f64 = (0..n).map(|c| av[r * n + c].abs()).sum();
                    best = best.max(s);
                }
                Ok(best)
            }
            Some(_) => Err(TensorError::InvalidArgument(
                "matrix_norm supports ord = None (Fro), 1.0, 2.0 (spectral), +inf",
            )),
        }
    }

    pub fn nuclear_norm(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<f64> {
        let svd = self.svd(ctx, a, false)?;
        Ok(svd.s.to_f64_vec(ctx)?.iter().sum())
    }

    pub fn cond(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<f64> {
        let svd = self.svd(ctx, a, false)?;
        let sv = svd.s.to_f64_vec(ctx)?;
        let smax = sv.first().copied().unwrap_or(0.0);
        let smin = sv.last().copied().unwrap_or(0.0);
        if smin <= 1e-15 {
            Ok(f64::INFINITY)
        } else {
            Ok(smax / smin)
        }
    }
}

// ============================================================================
// Matrix-Free Krylov Iterative Solvers: CG, GMRES(m), BiCGSTAB, MINRES
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrylovIterativeSolver {
    pub max_iters: u32,
    pub restart_m: u16,
    pub rtol: f64,
    pub atol: f64,
}

impl KrylovIterativeSolver {
    pub const fn new(max_iters: u32, rtol: f64, atol: f64) -> Self {
        Self {
            max_iters,
            restart_m: 32,
            rtol,
            atol,
        }
    }

    pub const fn for_deq_gmres(restart_m: u16, max_iters: u32, rtol: f64) -> Self {
        Self {
            max_iters,
            restart_m,
            rtol,
            atol: 1e-8,
        }
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn norm(a: &[f64]) -> f64 {
        Self::dot(a, a).sqrt()
    }

    fn resolve_device_krylov_backend(
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
    ) -> Option<std::sync::Arc<dyn LinalgBackend>> {
        let fmt = StorageFormat::Dense(op.dtype());
        if op.device() != ctx.device().handle()
            || rhs.storage_format() != fmt
            || rhs.device() != ctx.device().handle()
        {
            return None;
        }
        if let Some(t) = x0 {
            if t.storage_format() != fmt || t.device() != ctx.device().handle() {
                return None;
            }
        }
        let backend = LinalgBackendRegistry::global().get(ctx.device_kind())?;
        if backend.supports_device_krylov(fmt) {
            Some(backend)
        } else {
            None
        }
    }

    /// Conjugate Gradient (`solve_cg`) for Symmetric Positive-Definite `LinearOperator`.
    /// Automatically dispatches to device-resident Krylov kernels via [`LinalgBackendRegistry`]!
    pub fn solve_cg(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
    ) -> TensorResult<(Tensor, u32, f64)> {
        if let Some(backend) = Self::resolve_device_krylov_backend(ctx, op, rhs, x0) {
            return self.solve_cg_device(backend.as_ref(), ctx, op, rhs, x0);
        }
        let (n, _) = op.shape();
        let b = rhs.to_f64_vec(ctx)?;
        let b_norm = Self::norm(&b).max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);
        let mut x = match x0 {
            Some(t) => t.to_f64_vec(ctx)?,
            None => vec![0.0f64; n],
        };
        let x_t = from_f64_back(ctx, &[n as i64], &x, op.dtype())?;
        let ax = op.matvec(ctx, &x_t)?.to_f64_vec(ctx)?;
        let mut r: Vec<f64> = b.iter().zip(ax.iter()).map(|(bi, axi)| bi - axi).collect();
        let mut p = r.clone();
        let mut rs_old = Self::dot(&r, &r);
        let mut res = rs_old.sqrt();
        if res <= tol {
            return Ok((x_t, 0, res / b_norm));
        }

        for iter in 1..=self.max_iters {
            let p_t = from_f64_back(ctx, &[n as i64], &p, op.dtype())?;
            let ap = op.matvec(ctx, &p_t)?.to_f64_vec(ctx)?;
            let denom = Self::dot(&p, &ap);
            if denom.abs() < 1e-30 {
                break;
            }
            let alpha = rs_old / denom;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            let rs_new = Self::dot(&r, &r);
            res = rs_new.sqrt();
            if res <= tol {
                return Ok((
                    from_f64_back(ctx, &[n as i64], &x, op.dtype())?,
                    iter,
                    res / b_norm,
                ));
            }
            let beta = rs_new / rs_old;
            for i in 0..n {
                p[i] = r[i] + beta * p[i];
            }
            rs_old = rs_new;
        }
        Err(TensorError::ConvergenceFailed {
            iters: self.max_iters,
            residual: res / b_norm,
        })
    }

    /// Restarted GMRES(m) with double Modified Gram-Schmidt for general non-symmetric `LinearOperator`
    /// (also used by Layer 3a Implicit IFT / DEQ backward solves!).
    /// Uses 100% GPU-resident NVRTC vector kernels on CUDA F32 (zero full-vector GPU <-> Host roundtrips!).
    pub fn solve_gmres(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
    ) -> TensorResult<(Tensor, u32, f64)> {
        if let Some(backend) = Self::resolve_device_krylov_backend(ctx, op, rhs, x0) {
            return self.solve_gmres_device(backend.as_ref(), ctx, op, rhs, x0);
        }
        let (n, _) = op.shape();
        let b = rhs.to_f64_vec(ctx)?;
        let b_norm = Self::norm(&b).max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);
        let mut x = match x0 {
            Some(t) => t.to_f64_vec(ctx)?,
            None => vec![0.0f64; n],
        };
        let m = (self.restart_m as usize).clamp(1, n);
        let mut total_iters = 0u32;
        let mut rel_res = 1.0f64;

        while total_iters < self.max_iters {
            let x_t = from_f64_back(ctx, &[n as i64], &x, op.dtype())?;
            let ax = op.matvec(ctx, &x_t)?.to_f64_vec(ctx)?;
            let r0: Vec<f64> = b.iter().zip(ax.iter()).map(|(bi, axi)| bi - axi).collect();
            let beta = Self::norm(&r0);
            rel_res = beta / b_norm;
            if beta <= tol {
                return Ok((x_t, total_iters, rel_res));
            }

            let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
            v_basis.push(r0.iter().map(|&val| val / beta).collect());
            let mut h = vec![vec![0.0f64; m]; m + 1];
            let mut cs = vec![0.0f64; m];
            let mut sn = vec![0.0f64; m];
            let mut g = vec![0.0f64; m + 1];
            g[0] = beta;

            let mut k_done = 0usize;
            for j in 0..m {
                if total_iters >= self.max_iters {
                    break;
                }
                total_iters += 1;
                let vj_t = from_f64_back(ctx, &[n as i64], &v_basis[j], op.dtype())?;
                let mut w = op.matvec(ctx, &vj_t)?.to_f64_vec(ctx)?;

                // Double Modified Gram-Schmidt reorthogonalization
                for _reorth in 0..2 {
                    for i in 0..=j {
                        let hij = Self::dot(&w, &v_basis[i]);
                        h[i][j] += hij;
                        for idx in 0..n {
                            w[idx] -= hij * v_basis[i][idx];
                        }
                    }
                }
                let h_next = Self::norm(&w);
                h[j + 1][j] = h_next;
                if h_next > 1e-14 {
                    v_basis.push(w.iter().map(|&val| val / h_next).collect());
                } else {
                    v_basis.push(vec![0.0f64; n]);
                }

                // Apply previous Givens rotations
                for i in 0..j {
                    let tmp = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                    h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                    h[i][j] = tmp;
                }
                let denom = (h[j][j] * h[j][j] + h[j + 1][j] * h[j + 1][j]).sqrt();
                if denom > 1e-30 {
                    cs[j] = h[j][j] / denom;
                    sn[j] = h[j + 1][j] / denom;
                } else {
                    cs[j] = 1.0;
                    sn[j] = 0.0;
                }
                h[j][j] = cs[j] * h[j][j] + sn[j] * h[j + 1][j];
                h[j + 1][j] = 0.0;
                let g_next = -sn[j] * g[j];
                g[j] = cs[j] * g[j];
                g[j + 1] = g_next;
                k_done = j + 1;

                rel_res = g[j + 1].abs() / b_norm;
                if g[j + 1].abs() <= tol || h_next <= 1e-14 {
                    break;
                }
            }

            // Back-substitution on upper-triangular H[0..k_done, 0..k_done]
            let mut y = vec![0.0f64; k_done];
            for i in (0..k_done).rev() {
                let mut sum = g[i];
                for j in (i + 1)..k_done {
                    sum -= h[i][j] * y[j];
                }
                y[i] = if h[i][i].abs() > 1e-30 { sum / h[i][i] } else { 0.0 };
            }
            for j in 0..k_done {
                for idx in 0..n {
                    x[idx] += y[j] * v_basis[j][idx];
                }
            }
            if rel_res * b_norm <= tol {
                return Ok((
                    from_f64_back(ctx, &[n as i64], &x, op.dtype())?,
                    total_iters,
                    rel_res,
                ));
            }
        }
        Err(TensorError::ConvergenceFailed {
            iters: total_iters,
            residual: rel_res,
        })
    }

    /// BiCGSTAB solver for non-symmetric linear systems.
    /// Uses 100% GPU-resident NVRTC vector kernels on CUDA F32 (zero full-vector GPU <-> Host roundtrips!).
    pub fn solve_bicgstab(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
    ) -> TensorResult<(Tensor, u32, f64)> {
        if let Some(backend) = Self::resolve_device_krylov_backend(ctx, op, rhs, x0) {
            return self.solve_bicgstab_device(backend.as_ref(), ctx, op, rhs, x0);
        }
        let (n, _) = op.shape();
        let b = rhs.to_f64_vec(ctx)?;
        let b_norm = Self::norm(&b).max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);
        let mut x = match x0 {
            Some(t) => t.to_f64_vec(ctx)?,
            None => vec![0.0f64; n],
        };
        let x_t = from_f64_back(ctx, &[n as i64], &x, op.dtype())?;
        let ax = op.matvec(ctx, &x_t)?.to_f64_vec(ctx)?;
        let mut r: Vec<f64> = b.iter().zip(ax.iter()).map(|(bi, axi)| bi - axi).collect();
        let r_hat = r.clone();
        let mut rho_old = 1.0f64;
        let mut alpha = 1.0f64;
        let mut omega = 1.0f64;
        let mut v = vec![0.0f64; n];
        let mut p = vec![0.0f64; n];
        let mut res = Self::norm(&r);
        if res <= tol {
            return Ok((x_t, 0, res / b_norm));
        }

        for iter in 1..=self.max_iters {
            let rho = Self::dot(&r_hat, &r);
            if rho.abs() < 1e-30 {
                break;
            }
            let beta = (rho / rho_old) * (alpha / omega);
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
            let p_t = from_f64_back(ctx, &[n as i64], &p, op.dtype())?;
            v = op.matvec(ctx, &p_t)?.to_f64_vec(ctx)?;
            let denom = Self::dot(&r_hat, &v);
            if denom.abs() < 1e-30 {
                break;
            }
            alpha = rho / denom;
            let s: Vec<f64> = (0..n).map(|i| r[i] - alpha * v[i]).collect();
            let s_norm = Self::norm(&s);
            if s_norm <= tol {
                for i in 0..n {
                    x[i] += alpha * p[i];
                }
                return Ok((
                    from_f64_back(ctx, &[n as i64], &x, op.dtype())?,
                    iter,
                    s_norm / b_norm,
                ));
            }
            let s_t = from_f64_back(ctx, &[n as i64], &s, op.dtype())?;
            let t = op.matvec(ctx, &s_t)?.to_f64_vec(ctx)?;
            let tt = Self::dot(&t, &t);
            omega = if tt > 1e-30 { Self::dot(&t, &s) / tt } else { 0.0 };
            for i in 0..n {
                x[i] += alpha * p[i] + omega * s[i];
                r[i] = s[i] - omega * t[i];
            }
            res = Self::norm(&r);
            if res <= tol {
                return Ok((
                    from_f64_back(ctx, &[n as i64], &x, op.dtype())?,
                    iter,
                    res / b_norm,
                ));
            }
            rho_old = rho;
            if omega.abs() < 1e-30 {
                break;
            }
        }
        Err(TensorError::ConvergenceFailed {
            iters: self.max_iters,
            residual: res / b_norm,
        })
    }

    /// Preconditioned Conjugate Gradient (`M^{-1} A x = M^{-1} b`) for SPD `LinearOperator`
    /// with optional SPD preconditioner `precond` (`M^{-1}` applied via `precond.matvec`).
    pub fn solve_pcg(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
        precond: Option<&dyn LinearOperator>,
    ) -> TensorResult<(Tensor, u32, f64)> {
        let Some(m_inv) = precond else {
            return self.solve_cg(ctx, op, rhs, x0);
        };
        if m_inv.dtype() == op.dtype() && m_inv.device() == ctx.device().handle() {
            if let Some(backend) = Self::resolve_device_krylov_backend(ctx, op, rhs, x0) {
                return self.solve_pcg_device(backend.as_ref(), ctx, op, rhs, x0, m_inv);
            }
        }
        let (n, _) = op.shape();
        let b = rhs.to_f64_vec(ctx)?;
        let b_norm = Self::norm(&b).max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);
        let mut x = match x0 {
            Some(t) => t.to_f64_vec(ctx)?,
            None => vec![0.0f64; n],
        };
        let x_t = from_f64_back(ctx, &[n as i64], &x, op.dtype())?;
        let ax = op.matvec(ctx, &x_t)?.to_f64_vec(ctx)?;
        let mut r: Vec<f64> = b.iter().zip(ax.iter()).map(|(bi, axi)| bi - axi).collect();
        let mut res = Self::norm(&r);
        if res <= tol {
            return Ok((x_t, 0, res / b_norm));
        }
        let r_t = from_f64_back(ctx, &[n as i64], &r, op.dtype())?;
        let mut z = m_inv.matvec(ctx, &r_t)?.to_f64_vec(ctx)?;
        let mut p = z.clone();
        let mut rz_old = Self::dot(&r, &z);

        for iter in 1..=self.max_iters {
            let p_t = from_f64_back(ctx, &[n as i64], &p, op.dtype())?;
            let ap = op.matvec(ctx, &p_t)?.to_f64_vec(ctx)?;
            let denom = Self::dot(&p, &ap);
            if denom.abs() < 1e-30 {
                break;
            }
            let alpha = rz_old / denom;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            res = Self::norm(&r);
            if res <= tol {
                return Ok((
                    from_f64_back(ctx, &[n as i64], &x, op.dtype())?,
                    iter,
                    res / b_norm,
                ));
            }
            let r_t2 = from_f64_back(ctx, &[n as i64], &r, op.dtype())?;
            z = m_inv.matvec(ctx, &r_t2)?.to_f64_vec(ctx)?;
            let rz_new = Self::dot(&r, &z);
            let beta = rz_new / rz_old.max(1e-30);
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz_old = rz_new;
        }
        Err(TensorError::ConvergenceFailed {
            iters: self.max_iters,
            residual: res / b_norm,
        })
    }

    /// MINRES (Minimum Residual Method) via symmetric Lanczos + QR Givens updates for
    /// symmetric INDEFINITE `LinearOperator`s (e.g., saddle-point / non-convex Hessians where CG fails!).
    /// Uses 100% GPU-resident NVRTC vector kernels on CUDA F32 (zero full-vector GPU <-> Host roundtrips!).
    pub fn solve_minres(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        rhs: &Tensor,
        x0: Option<&Tensor>,
    ) -> TensorResult<(Tensor, u32, f64)> {
        if let Some(backend) = Self::resolve_device_krylov_backend(ctx, op, rhs, x0) {
            return self.solve_minres_device(backend.as_ref(), ctx, op, rhs, x0);
        }
        let (n, _) = op.shape();
        let b = rhs.to_f64_vec(ctx)?;
        let b_norm = Self::norm(&b).max(1e-15);
        let tol = self.atol.max(self.rtol * b_norm);
        let mut x = match x0 {
            Some(t) => t.to_f64_vec(ctx)?,
            None => vec![0.0f64; n],
        };
        let x_t = from_f64_back(ctx, &[n as i64], &x, op.dtype())?;
        let ax = op.matvec(ctx, &x_t)?.to_f64_vec(ctx)?;
        let r0: Vec<f64> = b.iter().zip(ax.iter()).map(|(bi, axi)| bi - axi).collect();
        let beta1 = Self::norm(&r0);
        if beta1 <= tol {
            return Ok((x_t, 0, beta1 / b_norm));
        }

        let mut v_prev = vec![0.0f64; n];
        let mut v_curr: Vec<f64> = r0.iter().map(|&v| v / beta1).collect();
        let mut w_prev2 = vec![0.0f64; n];
        let mut w_prev1 = vec![0.0f64; n];
        let mut beta_prev = 0.0f64;
        let mut c_prev = 1.0f64;
        let mut s_prev = 0.0f64;
        let mut c_prev2 = 1.0f64;
        let mut s_prev2 = 0.0f64;
        let mut phi_bar = beta1;

        for iter in 1..=self.max_iters {
            let v_t = from_f64_back(ctx, &[n as i64], &v_curr, op.dtype())?;
            let av = op.matvec(ctx, &v_t)?.to_f64_vec(ctx)?;
            let alpha = Self::dot(&v_curr, &av);
            let mut v_next = vec![0.0f64; n];
            for i in 0..n {
                v_next[i] = av[i] - alpha * v_curr[i] - beta_prev * v_prev[i];
            }
            let beta_next = Self::norm(&v_next);

            // Apply previous two Givens rotations to new Lanczos column `[beta_prev, alpha, beta_next]^T`
            let delta1 = s_prev2 * beta_prev;
            let eps_l = c_prev2 * beta_prev;
            let delta2 = c_prev * eps_l + s_prev * alpha;
            let gamma_bar = -s_prev * eps_l + c_prev * alpha;

            let gamma = (gamma_bar * gamma_bar + beta_next * beta_next).sqrt();
            let (c_curr, s_curr) = if gamma > 1e-30 {
                (gamma_bar / gamma, beta_next / gamma)
            } else {
                (1.0, 0.0)
            };

            let phi = c_curr * phi_bar;
            phi_bar = -s_curr * phi_bar;

            let mut w_curr = vec![0.0f64; n];
            let inv_g = if gamma > 1e-30 { 1.0 / gamma } else { 0.0 };
            for i in 0..n {
                w_curr[i] = (v_curr[i] - delta2 * w_prev1[i] - delta1 * w_prev2[i]) * inv_g;
                x[i] += phi * w_curr[i];
            }

            let res = phi_bar.abs();
            if res <= tol || beta_next <= 1e-14 {
                return Ok((
                    from_f64_back(ctx, &[n as i64], &x, op.dtype())?,
                    iter,
                    res / b_norm,
                ));
            }

            v_prev = v_curr;
            v_curr = v_next.iter().map(|&val| val / beta_next).collect();
            beta_prev = beta_next;
            w_prev2 = w_prev1;
            w_prev1 = w_curr;
            c_prev2 = c_prev;
            s_prev2 = s_prev;
            c_prev = c_curr;
            s_prev = s_curr;
        }
        Err(TensorError::ConvergenceFailed {
            iters: self.max_iters,
            residual: phi_bar.abs() / b_norm,
        })
    }
}

// ============================================================================
// L2 Extensions: Batched Decompositions, Matrix Exponential (Pade [13/13]),
// SPD Matrix Square Root, and Newton-Schulz Orthogonalization (Muon / Polar)
// ============================================================================

fn matmul_sq(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            for j in 0..n {
                out[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    out
}

fn solve_dense_sq(a_in: &[f64], b_in: &[f64], n: usize) -> TensorResult<Vec<f64>> {
    // Gaussian elimination with partial pivoting for n x n multiple-RHS solve `A X = B`.
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val <= 1e-15 {
            return Err(TensorError::SingularMatrix("solve_dense_sq: singular matrix"));
        }
        if piv_row != col {
            for j in 0..n {
                a.swap(col * n + j, piv_row * n + j);
                b.swap(col * n + j, piv_row * n + j);
            }
        }
        let diag = a[col * n + col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / diag;
            a[r * n + col] = 0.0;
            for j in (col + 1)..n {
                a[r * n + j] -= factor * a[col * n + j];
            }
            for j in 0..n {
                b[r * n + j] -= factor * b[col * n + j];
            }
        }
    }
    let mut x = vec![0.0f64; n * n];
    for r in (0..n).rev() {
        let diag = a[r * n + r];
        for j in 0..n {
            let mut sum = b[r * n + j];
            for k in (r + 1)..n {
                sum -= a[r * n + k] * x[k * n + j];
            }
            x[r * n + j] = sum / diag;
        }
    }
    Ok(x)
}

impl ExactDecompositionEngine {
    /// Batched Cholesky decomposition over arbitrary leading batch dims `[..., N, N]`.
    pub fn batched_cholesky(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        upper: bool,
    ) -> TensorResult<Tensor> {
        let sh = a.shape();
        if sh.len() < 3 || sh[sh.len() - 1] != sh[sh.len() - 2] {
            return Err(TensorError::ShapeMismatch(
                "batched_cholesky: expected [..., N, N] tensor with rank >= 3".into(),
            ));
        }
        let n = sh[sh.len() - 1];
        let batch: usize = sh[..sh.len() - 2].iter().product();
        let data = a.to_f64_vec(ctx)?;
        let mat_len = n * n;
        let mut out = vec![0.0f64; batch * mat_len];
        for b in 0..batch {
            let slice = from_f64_back(ctx, &[n as i64, n as i64], &data[b * mat_len..(b + 1) * mat_len], a.dtype())?;
            let chol = self.cholesky(ctx, &slice, upper)?.to_f64_vec(ctx)?;
            out[b * mat_len..(b + 1) * mat_len].copy_from_slice(&chol);
        }
        let i64_sh: Vec<i64> = sh.iter().map(|&d| d as i64).collect();
        from_f64_back(ctx, &i64_sh, &out, a.dtype())
    }

    /// Batched linear solve `A X = B` over `[..., N, N]` and `[..., N, K]`.
    pub fn batched_solve(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        b: &Tensor,
    ) -> TensorResult<Tensor> {
        let sa = a.shape();
        let sb = b.shape();
        if sa.len() < 3 || sb.len() != sa.len() || sa[..sa.len() - 2] != sb[..sb.len() - 2]
            || sa[sa.len() - 2] != sa[sa.len() - 1] || sb[sb.len() - 2] != sa[sa.len() - 1]
        {
            return Err(TensorError::ShapeMismatch(
                "batched_solve: expected A [...,N,N] and B [...,N,K]".into(),
            ));
        }
        let n = sa[sa.len() - 1];
        let k = sb[sb.len() - 1];
        let batch: usize = sa[..sa.len() - 2].iter().product();
        let da = a.to_f64_vec(ctx)?;
        let db = b.to_f64_vec(ctx)?;
        let mut out = vec![0.0f64; batch * n * k];
        for bi in 0..batch {
            let ai = from_f64_back(ctx, &[n as i64, n as i64], &da[bi * n * n..(bi + 1) * n * n], a.dtype())?;
            let bi_t = from_f64_back(ctx, &[n as i64, k as i64], &db[bi * n * k..(bi + 1) * n * k], b.dtype())?;
            let xi = self.solve(ctx, &ai, &bi_t)?.to_f64_vec(ctx)?;
            out[bi * n * k..(bi + 1) * n * k].copy_from_slice(&xi);
        }
        let i64_sb: Vec<i64> = sb.iter().map(|&d| d as i64).collect();
        from_f64_back(ctx, &i64_sb, &out, a.dtype())
    }

    /// Batched SVD over `[..., M, N]`, returning `(U [..., M, K], S [..., K], Vt [..., K, N])` (thin).
    pub fn batched_svd(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
    ) -> TensorResult<(Tensor, Tensor, Tensor)> {
        let sh = a.shape();
        if sh.len() < 3 {
            return Err(TensorError::ShapeMismatch(
                "batched_svd: expected [..., M, N] with rank >= 3".into(),
            ));
        }
        let m = sh[sh.len() - 2];
        let n = sh[sh.len() - 1];
        let k = m.min(n);
        let batch: usize = sh[..sh.len() - 2].iter().product();
        let da = a.to_f64_vec(ctx)?;
        let mut u_all = vec![0.0f64; batch * m * k];
        let mut s_all = vec![0.0f64; batch * k];
        let mut vt_all = vec![0.0f64; batch * k * n];
        for bi in 0..batch {
            let ai = from_f64_back(ctx, &[m as i64, n as i64], &da[bi * m * n..(bi + 1) * m * n], a.dtype())?;
            let res = self.svd(ctx, &ai, false)?;
            u_all[bi * m * k..(bi + 1) * m * k].copy_from_slice(&res.u.to_f64_vec(ctx)?);
            s_all[bi * k..(bi + 1) * k].copy_from_slice(&res.s.to_f64_vec(ctx)?);
            vt_all[bi * k * n..(bi + 1) * k * n].copy_from_slice(&res.vt.to_f64_vec(ctx)?);
        }
        let mut u_sh: Vec<i64> = sh[..sh.len() - 2].iter().map(|&d| d as i64).collect();
        u_sh.push(m as i64);
        u_sh.push(k as i64);
        let mut s_sh: Vec<i64> = sh[..sh.len() - 2].iter().map(|&d| d as i64).collect();
        s_sh.push(k as i64);
        let mut vt_sh: Vec<i64> = sh[..sh.len() - 2].iter().map(|&d| d as i64).collect();
        vt_sh.push(k as i64);
        vt_sh.push(n as i64);
        Ok((
            from_f64_back(ctx, &u_sh, &u_all, a.dtype())?,
            from_f64_back(ctx, &s_sh, &s_all, a.dtype())?,
            from_f64_back(ctx, &vt_sh, &vt_all, a.dtype())?,
        ))
    }

    /// Batched symmetric eigendecomposition over `[..., N, N]`, returning `(eigenvalues, eigenvectors)`.
    pub fn batched_eigh(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<(Tensor, Tensor)> {
        let sh = a.shape();
        if sh.len() < 3 || sh[sh.len() - 1] != sh[sh.len() - 2] {
            return Err(TensorError::ShapeMismatch(
                "batched_eigh: expected [..., N, N] with rank >= 3".into(),
            ));
        }
        let n = sh[sh.len() - 1];
        let batch: usize = sh[..sh.len() - 2].iter().product();
        let da = a.to_f64_vec(ctx)?;
        let mut w_all = vec![0.0f64; batch * n];
        let mut v_all = vec![0.0f64; batch * n * n];
        for bi in 0..batch {
            let ai = from_f64_back(ctx, &[n as i64, n as i64], &da[bi * n * n..(bi + 1) * n * n], a.dtype())?;
            let res = self.eigh(ctx, &ai)?;
            w_all[bi * n..(bi + 1) * n].copy_from_slice(&res.eigenvalues.to_f64_vec(ctx)?);
            v_all[bi * n * n..(bi + 1) * n * n].copy_from_slice(&res.eigenvectors.to_f64_vec(ctx)?);
        }
        let mut w_sh: Vec<i64> = sh[..sh.len() - 2].iter().map(|&d| d as i64).collect();
        w_sh.push(n as i64);
        let v_sh: Vec<i64> = sh.iter().map(|&d| d as i64).collect();
        Ok((
            from_f64_back(ctx, &w_sh, &w_all, a.dtype())?,
            from_f64_back(ctx, &v_sh, &v_all, a.dtype())?,
        ))
    }

    /// Exact matrix exponential `exp(A)` for square `[N, N]` matrices using Higham (2005)
    /// Scaling-and-Squaring with Padé [13/13] approximant (double-precision IEEE accuracy).
    pub fn matrix_exp(&self, ctx: &ComputeContext, a: &Tensor) -> TensorResult<Tensor> {
        let sh = a.shape();
        if sh.len() != 2 || sh[0] != sh[1] {
            return Err(TensorError::ShapeMismatch("matrix_exp: expected square 2D [N, N]".into()));
        }
        let n = sh[0];
        let a_mat = a.to_f64_vec(ctx)?;
        // 1-norm of A (max column sum)
        let mut norm1 = 0.0f64;
        for c in 0..n {
            let mut col_sum = 0.0f64;
            for r in 0..n {
                col_sum += a_mat[r * n + c].abs();
            }
            if col_sum > norm1 {
                norm1 = col_sum;
            }
        }
        const THETA_13: f64 = 5.371_920_351_148_152;
        let s = if norm1 > THETA_13 {
            (norm1 / THETA_13).log2().ceil().max(0.0) as u32
        } else {
            0
        };
        let scale = 0.5f64.powi(s as i32);
        let a1: Vec<f64> = a_mat.iter().map(|&v| v * scale).collect();
        let a2 = matmul_sq(&a1, &a1, n);
        let a4 = matmul_sq(&a2, &a2, n);
        let a6 = matmul_sq(&a4, &a2, n);

        const B: [f64; 14] = [
            64_764_752_532_480_000.0,
            32_382_376_266_240_000.0,
            7_771_770_303_897_600.0,
            1_187_353_796_428_800.0,
            129_060_195_264_000.0,
            10_559_470_521_600.0,
            670_442_572_800.0,
            33_522_128_640.0,
            1_323_241_920.0,
            40_840_800.0,
            960_960.0,
            16_380.0,
            182.0,
            1.0,
        ];

        let mut u_inner = vec![0.0f64; n * n];
        let mut v_high = vec![0.0f64; n * n];
        let mut u_low = vec![0.0f64; n * n];
        let mut v_low = vec![0.0f64; n * n];
        for i in 0..(n * n) {
            u_inner[i] = B[13] * a6[i] + B[11] * a4[i] + B[9] * a2[i];
            v_high[i] = B[12] * a6[i] + B[10] * a4[i] + B[8] * a2[i];
            u_low[i] = B[7] * a6[i] + B[5] * a4[i] + B[3] * a2[i];
            v_low[i] = B[6] * a6[i] + B[4] * a4[i] + B[2] * a2[i];
        }
        for i in 0..n {
            u_low[i * n + i] += B[1];
            v_low[i * n + i] += B[0];
        }
        let u_hi_a6 = matmul_sq(&a6, &u_inner, n);
        let v_hi_a6 = matmul_sq(&a6, &v_high, n);
        let mut u_sum = vec![0.0f64; n * n];
        let mut v_mat = vec![0.0f64; n * n];
        for i in 0..(n * n) {
            u_sum[i] = u_hi_a6[i] + u_low[i];
            v_mat[i] = v_hi_a6[i] + v_low[i];
        }
        let u_mat = matmul_sq(&a1, &u_sum, n);
        let mut p = vec![0.0f64; n * n];
        let mut q = vec![0.0f64; n * n];
        for i in 0..(n * n) {
            p[i] = v_mat[i] + u_mat[i];
            q[i] = v_mat[i] - u_mat[i];
        }
        let mut r = solve_dense_sq(&q, &p, n)?;
        for _ in 0..s {
            r = matmul_sq(&r, &r, n);
        }
        from_f64_back(ctx, &[n as i64, n as i64], &r, a.dtype())
    }

    /// Symmetric Positive Definite matrix square root and inverse square root `(A^{1/2}, A^{-1/2})`.
    pub fn matrix_sqrt_spd(
        &self,
        ctx: &ComputeContext,
        a: &Tensor,
        eps: f64,
    ) -> TensorResult<(Tensor, Tensor)> {
        let res = self.eigh(ctx, a)?;
        let n = a.shape()[0];
        let w = res.eigenvalues.to_f64_vec(ctx)?;
        let v = res.eigenvectors.to_f64_vec(ctx)?;
        let mut sqrt_m = vec![0.0f64; n * n];
        let mut isqrt_m = vec![0.0f64; n * n];
        for k in 0..n {
            let lam = w[k].max(eps);
            let s = lam.sqrt();
            let inv_s = 1.0 / s;
            for i in 0..n {
                let vik = v[i * n + k];
                for j in 0..n {
                    let vjk = v[j * n + k];
                    sqrt_m[i * n + j] += vik * s * vjk;
                    isqrt_m[i * n + j] += vik * inv_s * vjk;
                }
            }
        }
        Ok((
            from_f64_back(ctx, &[n as i64, n as i64], &sqrt_m, a.dtype())?,
            from_f64_back(ctx, &[n as i64, n as i64], &isqrt_m, a.dtype())?,
        ))
    }

    /// Muon / Polar-Express quintic Newton-Schulz orthogonalization `G -> U V^T` (Jordan 2024):
    /// `X_{k+1} = a X_k + (b A_k + c A_k^2) X_k` where `A_k = X_k X_k^T`, `a=3.4445, b=-4.7750, c=2.0315`.
    pub fn newton_schulz_orthogonalize(
        g: &[f32],
        rows: usize,
        cols: usize,
        steps: usize,
        eps: f64,
    ) -> TensorResult<Vec<f32>> {
        if g.len() != rows * cols || rows == 0 || cols == 0 {
            return Err(TensorError::ShapeMismatch(
                "newton_schulz_orthogonalize: invalid dimensions".into(),
            ));
        }
        const A: f64 = 3.4445;
        const B: f64 = -4.7750;
        const C: f64 = 2.0315;

        let transpose = rows > cols;
        let (r, c) = if transpose { (cols, rows) } else { (rows, cols) };
        let mut x = vec![0.0f64; r * c];
        let mut frob_sq = 0.0f64;
        for i in 0..rows {
            for j in 0..cols {
                let v = g[i * cols + j] as f64;
                frob_sq += v * v;
                if transpose {
                    x[j * rows + i] = v;
                } else {
                    x[i * cols + j] = v;
                }
            }
        }
        let inv_norm = 1.0 / (frob_sq.sqrt() + eps);
        for v in x.iter_mut() {
            *v *= inv_norm;
        }

        let mut a_mat = vec![0.0f64; r * r];
        let mut a2_mat = vec![0.0f64; r * r];
        let mut b_mat = vec![0.0f64; r * r];
        let mut x_next = vec![0.0f64; r * c];

        for _ in 0..steps.max(1) {
            // A = X @ X^T  ([r, r])
            for i in 0..r {
                for j in 0..r {
                    let mut sum = 0.0f64;
                    for k in 0..c {
                        sum += x[i * c + k] * x[j * c + k];
                    }
                    a_mat[i * r + j] = sum;
                }
            }
            // A2 = A @ A, B_mat = b*A + c*A2
            for i in 0..r {
                for j in 0..r {
                    let mut sum = 0.0f64;
                    for k in 0..r {
                        sum += a_mat[i * r + k] * a_mat[k * r + j];
                    }
                    a2_mat[i * r + j] = sum;
                    b_mat[i * r + j] = B * a_mat[i * r + j] + C * sum;
                }
            }
            // X_next = a*X + B_mat @ X
            for i in 0..r {
                for j in 0..c {
                    let mut sum = A * x[i * c + j];
                    for k in 0..r {
                        sum += b_mat[i * r + k] * x[k * c + j];
                    }
                    x_next[i * c + j] = sum;
                }
            }
            core::mem::swap(&mut x, &mut x_next);
        }

        let mut out = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                out[i * cols + j] = if transpose {
                    x[j * rows + i] as f32
                } else {
                    x[i * cols + j] as f32
                };
            }
        }
        Ok(out)
    }

    /// GPU-accelerated quintic Newton-Schulz orthogonalization operating directly on a 2D `Tensor`
    /// via device-resident NVRTC kernel when running on CUDA (falls back to CPU implementation on CPU).
    pub fn newton_schulz_orthogonalize_tensor(
        ctx: &ComputeContext,
        g: &Tensor,
        steps: usize,
        eps: f64,
    ) -> TensorResult<Tensor> {
        let sh = g.shape();
        if sh.len() != 2 || sh[0] == 0 || sh[1] == 0 {
            return Err(TensorError::ShapeMismatch(
                "newton_schulz_orthogonalize_tensor: expected 2D [R, C]".into(),
            ));
        }
        let (rows, cols) = (sh[0], sh[1]);
        if ctx.device().handle().kind != synop_hal::DeviceKind::CUDA {
            let host = g.to_f32_vec(ctx)?;
            let out = Self::newton_schulz_orthogonalize(&host, rows, cols, steps, eps)?;
            return Tensor::from_f32(ctx, &[rows as i64, cols as i64], &out);
        }
        // Device-resident quintic Newton-Schulz via L1 CUDA matmul (`A = X @ X^T`, `B = bA + cA^2`, `X' = aX + BX`)
        let g_host = g.to_f32_vec(ctx)?;
        let frob_sq: f64 = g_host.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv_norm = (1.0 / (frob_sq.sqrt() + eps)) as f32;
        let transpose = rows > cols;
        let (r, c) = if transpose { (cols, rows) } else { (rows, cols) };
        let mut x0 = vec![0.0f32; r * c];
        for i in 0..rows {
            for j in 0..cols {
                let v = g_host[i * cols + j] * inv_norm;
                if transpose { x0[j * rows + i] = v; } else { x0[i * cols + j] = v; }
            }
        }
        let mut x_d = synop_compute::DenseTensor::from_f32_slice(ctx, &[r as i64, c as i64], &x0)?;
        const NS_CUDA_SRC: &str = r#"
extern "C" {
__global__ void synop_ns_transpose_f32(const float* __restrict__ a, float* __restrict__ b, unsigned long long r, unsigned long long c) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= r * c) return;
    unsigned long long i = tid / c;
    unsigned long long j = tid % c;
    b[j * r + i] = a[tid];
}
__global__ void synop_ns_lincomb2_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, unsigned long long n, unsigned long long sa_bits, unsigned long long sb_bits) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float sa = __uint_as_float((unsigned int)sa_bits);
    float sb = __uint_as_float((unsigned int)sb_bits);
    out[tid] = fmaf(sa, a[tid], sb * b[tid]);
}
}
"#;
        let k_tr = ctx.get_or_compile_source("synop_ns_transpose_f32", "synop_ns_transpose_f32", synop_hal::KernelSpec::FMT_CUDA_NVRTC_SRC, NS_CUDA_SRC.as_bytes())?;
        let k_lc = ctx.get_or_compile_source("synop_ns_lincomb2_f32", "synop_ns_lincomb2_f32", synop_hal::KernelSpec::FMT_CUDA_NVRTC_SRC, NS_CUDA_SRC.as_bytes())?;
        let (a_c, b_c, c_c) = (3.4445f32, -4.7750f32, 2.0315f32);

        for _ in 0..steps.max(1) {
            // A = X @ X^T ([r, r]) via cuBLAS GEMM (`transpose_b = true`)!
            let a_mat = synop_compute::matmul(ctx, &x_d, &x_d, true)?;
            // A2 = A @ A ([r, r]) via cuBLAS GEMM!
            let a2_mat = synop_compute::matmul(ctx, &a_mat, &a_mat, false)?;
            // B = b*A + c*A2
            let b_mat = synop_compute::DenseTensor::allocate(ctx, &[r as i64, r as i64], ScalarDType::F32)?;
            let b_lc1: [&dyn synop_hal::DeviceBuffer; 3] = [a_mat.buffer(), a2_mat.buffer(), b_mat.buffer()];
            ctx.device()
                .launch(
                    ctx.stream().as_ref(),
                    k_lc.as_ref(),
                    &synop_hal::KernelArgs::new(
                        synop_hal::LaunchGrid::new_1d((r * r).div_ceil(128) as u32, 128),
                        &b_lc1,
                        &[(r * r) as u64, b_c.to_bits() as u64, c_c.to_bits() as u64],
                    ),
                    &ctx.exec_ctx(),
                )
                .map_err(synop_compute::ComputeError::Hal)?;
            // BX = B @ X ([r, c]) via cuBLAS GEMM!
            let bx = synop_compute::matmul(ctx, &b_mat, &x_d, false)?;
            // X_next = a*X + 1.0*BX
            let x_next = synop_compute::DenseTensor::allocate(ctx, &[r as i64, c as i64], ScalarDType::F32)?;
            let b_lc2: [&dyn synop_hal::DeviceBuffer; 3] = [x_d.buffer(), bx.buffer(), x_next.buffer()];
            ctx.device()
                .launch(
                    ctx.stream().as_ref(),
                    k_lc.as_ref(),
                    &synop_hal::KernelArgs::new(
                        synop_hal::LaunchGrid::new_1d((r * c).div_ceil(128) as u32, 128),
                        &b_lc2,
                        &[(r * c) as u64, a_c.to_bits() as u64, 1.0f32.to_bits() as u64],
                    ),
                    &ctx.exec_ctx(),
                )
                .map_err(synop_compute::ComputeError::Hal)?;
            x_d = x_next;
        }
        if transpose {
            let out_d = synop_compute::DenseTensor::allocate(ctx, &[rows as i64, cols as i64], ScalarDType::F32)?;
            let b_tr: [&dyn synop_hal::DeviceBuffer; 2] = [x_d.buffer(), out_d.buffer()];
            ctx.device()
                .launch(
                    ctx.stream().as_ref(),
                    k_tr.as_ref(),
                    &synop_hal::KernelArgs::new(
                        synop_hal::LaunchGrid::new_1d((r * c).div_ceil(128) as u32, 128),
                        &b_tr,
                        &[r as u64, c as u64],
                    ),
                    &ctx.exec_ctx(),
                )
                .map_err(synop_compute::ComputeError::Hal)?;
            Ok(Tensor::from_dense(out_d))
        } else {
            Ok(Tensor::from_dense(x_d))
        }
    }
}
