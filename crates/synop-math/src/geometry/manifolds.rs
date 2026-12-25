//! Smooth & constrained manifolds for intrinsic Riemannian optimization:
//! - [`Manifold`]: `Euclidean`, `Sphere`, `Simplex`, `Birkhoff`
//! - [`PoincareBall`]: Hyperbolic Poincaré ball $\mathbb{B}_c^d$ (Möbius addition, exact `exp_map`/`log_map`, geodesic distance, Riemannian gradient descent)
//! - [`StiefelManifold`]: Orthogonal Stiefel manifold $\mathrm{St}(n, p) = \{X \in \mathbb{R}^{n \times p} : X^T X = I_p\}$ (Householder QR retraction)

use synop_compute::{ComputeError, ComputeResult};

use crate::algebra::householder_qr;

use super::{check_finite, check_finite_slice};

/// Exact $O(d \log d)$ Euclidean projection onto the probability simplex $\Delta^{d-1}$ (Duchi et al., 2008).
pub(crate) fn project_simplex_duchi(v: &[f64]) -> ComputeResult<Vec<f64>> {
    check_finite_slice(v, "Simplex::project")?;
    if v.is_empty() {
        return Err(ComputeError::InvalidArgument(
            "Simplex dimension must be >= 1",
        ));
    }
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let mut cssv = 0.0f64;
    let mut rho = 0usize;
    for (j, &val) in u.iter().enumerate() {
        cssv += val;
        let t = (cssv - 1.0) / ((j + 1) as f64);
        if val > t {
            rho = j;
        }
    }
    let sum_rho: f64 = u[..=rho].iter().sum();
    let theta = (sum_rho - 1.0) / ((rho + 1) as f64);
    Ok(v.iter().map(|&x| (x - theta).max(0.0)).collect())
}

fn sinkhorn_project(x: &[f64], n: usize, iters: usize) -> ComputeResult<Vec<f64>> {
    if x.len() != n * n || n == 0 {
        return Err(ComputeError::InvalidArgument(
            "Manifold::Birkhoff: slice length must equal n * n with n >= 1",
        ));
    }
    check_finite_slice(x, "Manifold::Birkhoff::project")?;
    let mut m: Vec<f64> = x.iter().map(|&v| v.max(1e-12)).collect();
    for _ in 0..iters.max(1) {
        for r in 0..n {
            let row_sum: f64 = m[r * n..(r + 1) * n].iter().sum();
            let inv = 1.0 / row_sum.max(1e-15);
            for c in 0..n {
                m[r * n + c] *= inv;
            }
        }
        for c in 0..n {
            let mut col_sum = 0.0f64;
            for r in 0..n {
                col_sum += m[r * n + c];
            }
            let inv = 1.0 / col_sum.max(1e-15);
            for r in 0..n {
                m[r * n + c] *= inv;
            }
        }
    }
    Ok(m)
}

/// Riemannian / constrained manifolds supporting intrinsic optimization (`retract`, `tangent_project`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Manifold {
    Euclidean,
    /// Unit sphere $S^{n-1} = \{x : \|x\|_2 = 1\}$.
    Sphere,
    /// Probability simplex $\Delta^{n-1}$ with exponentiated (mirror) retraction.
    Simplex,
    /// Birkhoff polytope of $n \times n$ doubly stochastic matrices (row-major length $n^2$).
    Birkhoff { n: usize, sinkhorn_iters: usize },
}

impl Manifold {
    /// Checks whether `x` lies on this manifold within `tol`.
    pub fn contains(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        check_finite_slice(x, "Manifold::contains")?;
        check_finite(tol, "Manifold::contains", 0)?;
        if x.is_empty() {
            return Ok(false);
        }
        match self {
            Self::Euclidean => Ok(true),
            Self::Sphere => {
                let nrm = crate::analysis::vector_norm(x, crate::analysis::NormKind::L2)?;
                Ok((nrm - 1.0).abs() <= tol)
            }
            Self::Simplex => {
                let non_neg = x.iter().all(|&v| v >= -tol);
                let sum: f64 = x.iter().sum();
                Ok(non_neg && (sum - 1.0).abs() <= tol)
            }
            Self::Birkhoff { n, .. } => {
                if x.len() != n * n {
                    return Ok(false);
                }
                let non_neg = x.iter().all(|&v| v >= -tol);
                let rows_ok = (0..*n)
                    .all(|r| (x[r * n..(r + 1) * n].iter().sum::<f64>() - 1.0).abs() <= tol);
                let cols_ok = (0..*n).all(|c| {
                    let s: f64 = (0..*n).map(|r| x[r * n + c]).sum();
                    (s - 1.0).abs() <= tol
                });
                Ok(non_neg && rows_ok && cols_ok)
            }
        }
    }

    /// Projects an ambient point `x` onto the manifold.
    pub fn project(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice(x, "Manifold::project")?;
        if x.is_empty() {
            return Err(ComputeError::InvalidArgument("Manifold::project: empty vector"));
        }
        match self {
            Self::Euclidean => Ok(x.to_vec()),
            Self::Sphere => {
                let nrm = crate::analysis::vector_norm(x, crate::analysis::NormKind::L2)?;
                if nrm == 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "Manifold::Sphere::project: zero vector cannot be normalized",
                    ));
                }
                Ok(x.iter().map(|&v| v / nrm).collect())
            }
            Self::Simplex => project_simplex_duchi(x),
            Self::Birkhoff { n, sinkhorn_iters } => sinkhorn_project(x, *n, *sinkhorn_iters),
        }
    }

    /// Projects an ambient Euclidean gradient `g` onto the tangent space $T_x \mathcal{M}$.
    pub fn tangent_project(&self, x: &[f64], g: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice(x, "Manifold::tangent_project")?;
        check_finite_slice(g, "Manifold::tangent_project")?;
        if x.len() != g.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Manifold::tangent_project: non-empty matching x and g required",
            ));
        }
        match self {
            Self::Euclidean => Ok(g.to_vec()),
            Self::Sphere => {
                let dot: f64 = x.iter().zip(g.iter()).map(|(&a, &b)| a * b).sum();
                Ok(g.iter().zip(x.iter()).map(|(&gi, &xi)| gi - dot * xi).collect())
            }
            Self::Simplex => {
                let mean = g.iter().sum::<f64>() / (g.len() as f64);
                Ok(g.iter().map(|&gi| gi - mean).collect())
            }
            Self::Birkhoff { n, .. } => {
                if x.len() != n * n {
                    return Err(ComputeError::InvalidArgument(
                        "Manifold::Birkhoff::tangent_project: length must equal n * n",
                    ));
                }
                let mut out = g.to_vec();
                let nf = *n as f64;
                for r in 0..*n {
                    let rm: f64 = out[r * n..(r + 1) * n].iter().sum::<f64>() / nf;
                    for c in 0..*n {
                        out[r * n + c] -= rm;
                    }
                }
                for c in 0..*n {
                    let mut cs = 0.0f64;
                    for r in 0..*n {
                        cs += out[r * n + c];
                    }
                    let cm = cs / nf;
                    for r in 0..*n {
                        out[r * n + c] -= cm;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Retracts a tangent step `v` from point `x` back onto the manifold: $\text{Retr}_x(v)$.
    pub fn retract(&self, x: &[f64], v: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice(x, "Manifold::retract")?;
        check_finite_slice(v, "Manifold::retract")?;
        if x.len() != v.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Manifold::retract: length mismatch",
            ));
        }
        match self {
            Self::Euclidean => Ok(x.iter().zip(v.iter()).map(|(&a, &b)| a + b).collect()),
            Self::Sphere => {
                let moved: Vec<f64> = x.iter().zip(v.iter()).map(|(&a, &b)| a + b).collect();
                self.project(&moved)
            }
            Self::Simplex => {
                let max_v = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let unnorm: Vec<f64> = x
                    .iter()
                    .zip(v.iter())
                    .map(|(&xi, &vi)| xi.max(1e-15) * (vi - max_v).exp())
                    .collect();
                let sum: f64 = unnorm.iter().sum();
                Ok(unnorm.into_iter().map(|u| u / sum.max(1e-15)).collect())
            }
            Self::Birkhoff { n, sinkhorn_iters } => {
                let max_v = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let shifted: Vec<f64> = x
                    .iter()
                    .zip(v.iter())
                    .map(|(&xi, &vi)| xi.max(1e-12) * (vi - max_v).exp())
                    .collect();
                sinkhorn_project(&shifted, *n, *sinkhorn_iters)
            }
        }
    }

    /// Intrinsic geodesic (or ambient Euclidean) distance between `x` and `y`.
    pub fn geodesic_dist(&self, x: &[f64], y: &[f64]) -> ComputeResult<f64> {
        check_finite_slice(x, "Manifold::geodesic_dist")?;
        check_finite_slice(y, "Manifold::geodesic_dist")?;
        if x.len() != y.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Manifold::geodesic_dist: length mismatch",
            ));
        }
        match self {
            Self::Sphere => {
                let dot: f64 = x.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();
                Ok(dot.clamp(-1.0, 1.0).acos())
            }
            Self::Simplex => {
                let bc: f64 = x
                    .iter()
                    .zip(y.iter())
                    .map(|(&a, &b)| (a.max(0.0) * b.max(0.0)).sqrt())
                    .sum();
                Ok(2.0 * bc.clamp(-1.0, 1.0).acos())
            }
            Self::Euclidean | Self::Birkhoff { .. } => {
                let d2: f64 = x.iter().zip(y.iter()).map(|(&a, &b)| (a - b) * (a - b)).sum();
                Ok(d2.sqrt())
            }
        }
    }

    /// Vector transport of tangent vector `v` to the tangent space at `x_next` ($T_{x_{\text{next}}}\mathcal{M}$).
    pub fn vector_transport(&self, x_next: &[f64], v: &[f64]) -> ComputeResult<Vec<f64>> {
        self.tangent_project(x_next, v)
    }

    /// Performs a single Riemannian gradient descent step: $\text{Retr}_x(-\eta\,\text{proj}_{T_x}(g))$.
    pub fn riemannian_step(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>> {
        check_finite(lr, "Manifold::riemannian_step", 0)?;
        let rgrad = self.tangent_project(x, euclid_grad)?;
        let step: Vec<f64> = rgrad.into_iter().map(|g| -lr * g).collect();
        self.retract(x, &step)
    }
}

// ============================================================================
// Poincaré Ball Hyperbolic Manifold B_c^d (constant negative curvature K = -c)
// ============================================================================

/// Hyperbolic Poincaré ball $\mathbb{B}_c^d = \{x \in \mathbb{R}^d : c \|x\|_2^2 < 1\}$
/// of constant negative sectional curvature $-c$ ($c > 0$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoincareBall {
    c: f64,
}

impl PoincareBall {
    /// Constructs a Poincaré ball with positive curvature magnitude `c > 0` (curvature $K = -c$).
    pub fn new(c: f64) -> ComputeResult<Self> {
        check_finite(c, "PoincareBall::new", 0)?;
        if c <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "PoincareBall::new: curvature magnitude c must be > 0",
            ));
        }
        Ok(Self { c })
    }

    pub const fn curvature(&self) -> f64 {
        self.c
    }

    /// Conformal factor $\lambda_x^c = \frac{2}{1 - c\|x\|^2}$.
    pub fn conformal_factor(&self, x: &[f64]) -> ComputeResult<f64> {
        check_finite_slice(x, "PoincareBall::conformal_factor")?;
        let n2: f64 = x.iter().map(|&v| v * v).sum();
        let denom = 1.0 - self.c * n2;
        if denom <= 1e-12 {
            return Err(ComputeError::InvalidArgument(
                "PoincareBall::conformal_factor: point outside open ball c||x||^2 < 1",
            ));
        }
        Ok(2.0 / denom)
    }

    /// Checks whether $c \|x\|_2^2 < 1 + \text{tol}$.
    pub fn contains(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        check_finite_slice(x, "PoincareBall::contains")?;
        if x.is_empty() {
            return Ok(false);
        }
        let n2: f64 = x.iter().map(|&v| v * v).sum();
        Ok(self.c * n2 < 1.0 + tol)
    }

    /// Projects `x` strictly inside the open ball with radius $(1 - 10^{-6})/\sqrt{c}$.
    pub fn project(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice(x, "PoincareBall::project")?;
        if x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "PoincareBall::project: empty vector",
            ));
        }
        let max_norm = (1.0 - 1e-6) / self.c.sqrt();
        let nrm = crate::analysis::vector_norm(x, crate::analysis::NormKind::L2)?;
        if nrm <= max_norm {
            Ok(x.to_vec())
        } else {
            let scale = max_norm / nrm;
            Ok(x.iter().map(|&v| v * scale).collect())
        }
    }

    /// Möbius gyrovector addition $x \oplus_c y$.
    pub fn mobius_add(&self, x: &[f64], y: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice(x, "PoincareBall::mobius_add")?;
        check_finite_slice(y, "PoincareBall::mobius_add")?;
        if x.len() != y.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "PoincareBall::mobius_add: non-empty equal-length vectors required",
            ));
        }
        let c = self.c;
        let x2: f64 = x.iter().map(|&v| v * v).sum();
        let y2: f64 = y.iter().map(|&v| v * v).sum();
        let xy: f64 = x.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();

        let num_x = 1.0 + 2.0 * c * xy + c * y2;
        let num_y = 1.0 - c * x2;
        let denom = (1.0 + 2.0 * c * xy + c * c * x2 * y2).max(1e-15);

        let out: Vec<f64> = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| (num_x * xi + num_y * yi) / denom)
            .collect();
        check_finite_slice(&out, "PoincareBall::mobius_add")?;
        Ok(out)
    }

    /// Exact Riemannian exponential map $\exp_x^c(v)$ on $\mathbb{B}_c^d$.
    pub fn exp_map(&self, x: &[f64], v: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice(x, "PoincareBall::exp_map")?;
        check_finite_slice(v, "PoincareBall::exp_map")?;
        if x.len() != v.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "PoincareBall::exp_map: length mismatch",
            ));
        }
        let v_norm = crate::analysis::vector_norm(v, crate::analysis::NormKind::L2)?;
        if v_norm < 1e-15 {
            return Ok(x.to_vec());
        }
        let sc = self.c.sqrt();
        let lam = self.conformal_factor(x)?;
        let scale = (0.5 * sc * lam * v_norm).tanh() / (sc * v_norm);
        let scaled_v: Vec<f64> = v.iter().map(|&vi| vi * scale).collect();
        let raw = self.mobius_add(x, &scaled_v)?;
        self.project(&raw)
    }

    /// Exact Riemannian logarithm map $\log_x^c(y) \in T_x \mathbb{B}_c^d$.
    pub fn log_map(&self, x: &[f64], y: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice(x, "PoincareBall::log_map")?;
        check_finite_slice(y, "PoincareBall::log_map")?;
        if x.len() != y.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "PoincareBall::log_map: length mismatch",
            ));
        }
        let neg_x: Vec<f64> = x.iter().map(|&xi| -xi).collect();
        let diff = self.mobius_add(&neg_x, y)?;
        let diff_norm = crate::analysis::vector_norm(&diff, crate::analysis::NormKind::L2)?;
        if diff_norm < 1e-15 {
            return Ok(vec![0.0; x.len()]);
        }
        let sc = self.c.sqrt();
        let lam = self.conformal_factor(x)?;
        let arg = (sc * diff_norm).min(1.0 - 1e-12);
        let scale = (2.0 / (sc * lam)) * arg.atanh() / diff_norm;
        Ok(diff.into_iter().map(|d| d * scale).collect())
    }

    /// Exact hyperbolic geodesic distance $d_c(x, y) = \frac{2}{\sqrt{c}}\operatorname{artanh}(\sqrt{c}\|-x \oplus_c y\|)$.
    pub fn geodesic_dist(&self, x: &[f64], y: &[f64]) -> ComputeResult<f64> {
        check_finite_slice(x, "PoincareBall::geodesic_dist")?;
        check_finite_slice(y, "PoincareBall::geodesic_dist")?;
        if x.len() != y.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "PoincareBall::geodesic_dist: length mismatch",
            ));
        }
        let neg_x: Vec<f64> = x.iter().map(|&xi| -xi).collect();
        let diff = self.mobius_add(&neg_x, y)?;
        let diff_norm = crate::analysis::vector_norm(&diff, crate::analysis::NormKind::L2)?;
        let sc = self.c.sqrt();
        let arg = (sc * diff_norm).min(1.0 - 1e-15);
        check_finite((2.0 / sc) * arg.atanh(), "PoincareBall::geodesic_dist", 0)
    }

    /// Converts an ambient Euclidean gradient into the Riemannian gradient $g_x^{-1}\nabla f = (\lambda_x^c)^{-2}\nabla f$.
    pub fn riemannian_grad(&self, x: &[f64], euclid_grad: &[f64]) -> ComputeResult<Vec<f64>> {
        if x.len() != euclid_grad.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "PoincareBall::riemannian_grad: length mismatch",
            ));
        }
        let lam = self.conformal_factor(x)?;
        let inv_lam2 = 1.0 / (lam * lam);
        Ok(euclid_grad.iter().map(|&g| g * inv_lam2).collect())
    }

    /// Single Riemannian gradient descent step $\exp_x^c(-\eta\, \mathrm{grad}_R f(x))$.
    pub fn riemannian_step(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>> {
        check_finite(lr, "PoincareBall::riemannian_step", 0)?;
        let rgrad = self.riemannian_grad(x, euclid_grad)?;
        let step: Vec<f64> = rgrad.into_iter().map(|g| -lr * g).collect();
        self.exp_map(x, &step)
    }
}

// ============================================================================
// Stiefel Orthogonal Manifold St(n, p) = { X in R^{n x p} : X^T X = I_p }
// ============================================================================

/// Stiefel manifold of $n \times p$ matrices with orthonormal columns ($X^T X = I_p$, $n \ge p \ge 1$),
/// stored in row-major order of length `rows * cols`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StiefelManifold {
    pub rows: usize,
    pub cols: usize,
}

impl StiefelManifold {
    pub fn new(rows: usize, cols: usize) -> ComputeResult<Self> {
        if rows == 0 || cols == 0 || cols > rows {
            return Err(ComputeError::InvalidArgument(
                "StiefelManifold::new: require rows >= cols >= 1",
            ));
        }
        Ok(Self { rows, cols })
    }

    fn check_matrix(&self, x: &[f64], op: &'static str) -> ComputeResult<()> {
        if x.len() != self.rows * self.cols {
            return Err(ComputeError::InvalidArgument(
                "StiefelManifold: matrix length must equal rows * cols",
            ));
        }
        check_finite_slice(x, op)
    }

    /// Checks whether $\|X^T X - I_p\|_\infty \le \text{tol}$.
    pub fn contains(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        if x.len() != self.rows * self.cols {
            return Ok(false);
        }
        check_finite_slice(x, "StiefelManifold::contains")?;
        let (n, p) = (self.rows, self.cols);
        for i in 0..p {
            for j in 0..p {
                let mut dot = 0.0f64;
                for r in 0..n {
                    dot += x[r * p + i] * x[r * p + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                if (dot - expected).abs() > tol {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Projects a full-rank $n \times p$ matrix onto $\mathrm{St}(n, p)$ via Householder QR
    /// with positive diagonal sign normalization on $R$.
    pub fn project(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        self.check_matrix(x, "StiefelManifold::project")?;
        let (n, p) = (self.rows, self.cols);
        let qr = householder_qr(x, n, p)?;
        // Take first p columns of Q and flip sign where R[j,j] < 0 for unique retraction
        let mut out = vec![0.0f64; n * p];
        for j in 0..p {
            let r_jj = qr.r[j * p + j];
            if r_jj.abs() < 1e-13 {
                return Err(ComputeError::InvalidArgument(
                    "StiefelManifold::project: rank-deficient matrix cannot be orthogonalized",
                ));
            }
            let sign = if r_jj < 0.0 { -1.0 } else { 1.0 };
            for i in 0..n {
                out[i * p + j] = sign * qr.q[i * p + j];
            }
        }
        Ok(out)
    }

    /// Orthogonal projection onto the tangent space $T_X \mathrm{St}(n, p)$:
    /// $\mathrm{proj}_{T_X}(G) = G - X\,\mathrm{sym}(X^T G)$.
    pub fn tangent_project(&self, x: &[f64], g: &[f64]) -> ComputeResult<Vec<f64>> {
        self.check_matrix(x, "StiefelManifold::tangent_project")?;
        self.check_matrix(g, "StiefelManifold::tangent_project")?;
        let (n, p) = (self.rows, self.cols);
        // Compute M = X^T G (p x p)
        let mut xtg = vec![0.0f64; p * p];
        for i in 0..p {
            for j in 0..p {
                let mut s = 0.0f64;
                for r in 0..n {
                    s += x[r * p + i] * g[r * p + j];
                }
                xtg[i * p + j] = s;
            }
        }
        // Symmetrize: S = 0.5 * (M + M^T)
        let mut sym = vec![0.0f64; p * p];
        for i in 0..p {
            for j in 0..p {
                sym[i * p + j] = 0.5 * (xtg[i * p + j] + xtg[j * p + i]);
            }
        }
        // out = G - X * S
        let mut out = g.to_vec();
        for r in 0..n {
            for j in 0..p {
                let mut xs = 0.0f64;
                for k in 0..p {
                    xs += x[r * p + k] * sym[k * p + j];
                }
                out[r * p + j] -= xs;
            }
        }
        Ok(out)
    }

    /// QR-based retraction $\mathrm{Retr}_X(V) = \mathrm{qf}(X + V)$.
    pub fn retract(&self, x: &[f64], v: &[f64]) -> ComputeResult<Vec<f64>> {
        self.check_matrix(x, "StiefelManifold::retract")?;
        self.check_matrix(v, "StiefelManifold::retract")?;
        let moved: Vec<f64> = x.iter().zip(v.iter()).map(|(&a, &b)| a + b).collect();
        self.project(&moved)
    }

    /// Single Riemannian gradient descent step on $\mathrm{St}(n, p)$.
    pub fn riemannian_step(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>> {
        check_finite(lr, "StiefelManifold::riemannian_step", 0)?;
        let rgrad = self.tangent_project(x, euclid_grad)?;
        let step: Vec<f64> = rgrad.into_iter().map(|g| -lr * g).collect();
        self.retract(x, &step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poincare_ball_exp_log_roundtrip_and_geodesic_dist() {
        let ball = PoincareBall::new(1.0).unwrap();
        let x = [0.2, -0.15, 0.1];
        let y = [-0.1, 0.35, -0.2];
        assert!(ball.contains(&x, 0.0).unwrap());

        let v = ball.log_map(&x, &y).unwrap();
        let y_rec = ball.exp_map(&x, &v).unwrap();
        for i in 0..3 {
            assert!((y[i] - y_rec[i]).abs() < 1e-10, "exp(log) mismatch at {i}");
        }

        // ||log_x(y)||_g = lambda_x * ||v||_2 == d_c(x, y)
        let lam = ball.conformal_factor(&x).unwrap();
        let v_len = lam * v.iter().map(|a| a * a).sum::<f64>().sqrt();
        let dist = ball.geodesic_dist(&x, &y).unwrap();
        assert!((v_len - dist).abs() < 1e-10, "v_len={v_len} vs dist={dist}");

        // Riemannian step stays inside open ball
        let next = ball.riemannian_step(&x, &[3.0, -4.0, 2.0], 0.5).unwrap();
        assert!(ball.contains(&next, 0.0).unwrap());
    }

    #[test]
    fn stiefel_manifold_qr_retraction_and_tangent_orthogonality() {
        let st = StiefelManifold::new(4, 2).unwrap();
        let raw = [1.0, 2.0, 0.5, -1.0, -0.5, 1.5, 2.0, 0.3];
        let x = st.project(&raw).unwrap();
        assert!(st.contains(&x, 1e-12).unwrap());

        // Tangent vector V satisfies X^T V + V^T X = 0
        let grad = [0.3, -0.7, 1.2, 0.4, -0.5, 0.8, 0.1, -0.9];
        let v = st.tangent_project(&x, &grad).unwrap();
        let mut xtv = [0.0f64; 4];
        for i in 0..2 {
            for j in 0..2 {
                let mut s = 0.0;
                for r in 0..4 {
                    s += x[r * 2 + i] * v[r * 2 + j];
                }
                xtv[i * 2 + j] = s;
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                assert!((xtv[i * 2 + j] + xtv[j * 2 + i]).abs() < 1e-12);
            }
        }

        // Riemannian step stays on St(4, 2)
        let x_next = st.riemannian_step(&x, &grad, 0.2).unwrap();
        assert!(st.contains(&x_next, 1e-12).unwrap());
    }
}
