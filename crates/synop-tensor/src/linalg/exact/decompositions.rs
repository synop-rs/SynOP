use synop_compute::ComputeContext;

use crate::linalg::backend::LinalgBackendRegistry;
use crate::meta::{Tensor, TensorError, TensorResult};

use super::from_f64_back;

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
