use synop_compute::{matmul_ex, ComputeContext};
use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::DeviceHandle;

use crate::linalg::backend::{LinalgBackend, LinalgBackendRegistry};
use crate::meta::{Tensor, TensorError, TensorResult};

use super::from_f64_back;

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
