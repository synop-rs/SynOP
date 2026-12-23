//! Metric tensor $g_{ij}$, index variance (Einstein convention), signature, and positive-definiteness.

use synop_compute::{ComputeError, ComputeResult};

use crate::algebra::{cholesky_decomp, jacobi_symmetric_eigen};

use super::{check_finite, check_finite_slice};

/// Gaussian elimination with partial pivoting returning `(det, inverse)` for an $n \times n$ matrix.
fn invert_and_det(n: usize, mat: &[f64]) -> ComputeResult<(f64, Vec<f64>)> {
    if n == 0 || mat.len() != n * n {
        return Err(ComputeError::InvalidArgument(
            "MetricTensor: non-empty n*n matrix required",
        ));
    }
    check_finite_slice(mat, "MetricTensor::invert")?;
    let mut a = mat.to_vec();
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    let mut det = 1.0f64;

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }
        if max_abs < 1e-14 {
            return Err(ComputeError::InvalidArgument(
                "MetricTensor: singular metric matrix (det == 0)",
            ));
        }
        if pivot_row != col {
            det = -det;
            for k in 0..n {
                a.swap(col * n + k, pivot_row * n + k);
                inv.swap(col * n + k, pivot_row * n + k);
            }
        }
        let piv = a[col * n + col];
        det *= piv;
        let inv_piv = 1.0 / piv;
        for k in 0..n {
            a[col * n + k] *= inv_piv;
            inv[col * n + k] *= inv_piv;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row * n + col];
            if factor != 0.0 {
                for k in 0..n {
                    a[row * n + k] -= factor * a[col * n + k];
                    inv[row * n + k] -= factor * inv[col * n + k];
                }
            }
        }
    }
    check_finite(det, "MetricTensor::det", 0)?;
    check_finite_slice(&inv, "MetricTensor::invert")?;
    Ok((det, inv))
}

/// Tensor index variance (Einstein summation convention).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexVariance {
    /// Lower index $v_i$ (covector / 1-form).
    Covariant,
    /// Upper index $v^i$ (tangent vector).
    Contravariant,
}

/// Riemannian / pseudo-Riemannian metric tensor $g_{ij}$ with cached inverse $g^{ij}$ and $\det(g)$.
#[derive(Clone, Debug)]
pub struct MetricTensor {
    dim: usize,
    g: Vec<f64>,
    g_inv: Vec<f64>,
    det: f64,
}

impl MetricTensor {
    pub fn new(dim: usize, g: Vec<f64>) -> ComputeResult<Self> {
        if dim == 0 || g.len() != dim * dim {
            return Err(ComputeError::InvalidArgument(
                "MetricTensor::new: expected dim*dim entries",
            ));
        }
        check_finite_slice(&g, "MetricTensor::new")?;
        for i in 0..dim {
            for j in (i + 1)..dim {
                if (g[i * dim + j] - g[j * dim + i]).abs() > 1e-8 {
                    return Err(ComputeError::InvalidArgument(
                        "MetricTensor::new: metric tensor g_ij must be symmetric",
                    ));
                }
            }
        }
        let (det, g_inv) = invert_and_det(dim, &g)?;
        Ok(Self { dim, g, g_inv, det })
    }

    pub fn euclidean(dim: usize) -> ComputeResult<Self> {
        let mut g = vec![0.0f64; dim * dim];
        for i in 0..dim {
            g[i * dim + i] = 1.0;
        }
        Self::new(dim, g)
    }

    /// Creates a Minkowski Lorentzian metric $\mathrm{diag}(-1, +1, \dots, +1)$ of dimension `dim >= 2`.
    pub fn minkowski(dim: usize) -> ComputeResult<Self> {
        if dim < 2 {
            return Err(ComputeError::InvalidArgument(
                "MetricTensor::minkowski: dim must be >= 2",
            ));
        }
        let mut g = vec![0.0f64; dim * dim];
        g[0] = -1.0;
        for i in 1..dim {
            g[i * dim + i] = 1.0;
        }
        Self::new(dim, g)
    }

    pub const fn dim(&self) -> usize {
        self.dim
    }

    pub fn components(&self) -> &[f64] {
        &self.g
    }

    pub fn inverse_components(&self) -> &[f64] {
        &self.g_inv
    }

    pub const fn det(&self) -> f64 {
        self.det
    }

    /// Riemannian volume density $\sqrt{|\det g|}$.
    pub fn volume_element(&self) -> f64 {
        self.det.abs().sqrt()
    }

    /// Returns `true` iff $g_{ij}$ is strictly positive-definite (Riemannian), tested via Cholesky.
    pub fn is_positive_definite(&self) -> bool {
        cholesky_decomp(&self.g, self.dim).is_ok()
    }

    /// Returns the metric signature `(n_positive, n_negative)` via Jacobi symmetric eigendecomposition.
    pub fn signature(&self) -> ComputeResult<(usize, usize)> {
        let eig = jacobi_symmetric_eigen(&self.g, self.dim, 1e-12, 200)?;
        let mut pos = 0usize;
        let mut neg = 0usize;
        for &ev in &eig.eigenvalues {
            if ev > 1e-12 {
                pos += 1;
            } else if ev < -1e-12 {
                neg += 1;
            }
        }
        Ok((pos, neg))
    }

    /// Inner product $\langle u, v \rangle_g = g_{ij} u^i v^j$.
    pub fn inner_product(&self, u: &[f64], v: &[f64]) -> ComputeResult<f64> {
        if u.len() != self.dim || v.len() != self.dim {
            return Err(ComputeError::InvalidArgument(
                "MetricTensor::inner_product: dim mismatch",
            ));
        }
        check_finite_slice(u, "MetricTensor::inner_product")?;
        check_finite_slice(v, "MetricTensor::inner_product")?;
        let mut acc = 0.0f64;
        for i in 0..self.dim {
            for j in 0..self.dim {
                acc += self.g[i * self.dim + j] * u[i] * v[j];
            }
        }
        check_finite(acc, "MetricTensor::inner_product", 0)
    }

    /// Riemannian norm $\|v\|_g = \sqrt{\langle v, v \rangle_g}$ (rejects negative squared norm).
    pub fn norm(&self, v: &[f64]) -> ComputeResult<f64> {
        let sq = self.inner_product(v, v)?;
        if sq < -1e-12 {
            return Err(ComputeError::InvalidArgument(
                "MetricTensor::norm: negative squared norm (spacelike/timelike indefinite metric)",
            ));
        }
        Ok(sq.max(0.0).sqrt())
    }

    /// Angle $\theta = \arccos(\langle u, v \rangle_g / (\|u\|_g \|v\|_g)) \in [0, \pi]$.
    pub fn angle(&self, u: &[f64], v: &[f64]) -> ComputeResult<f64> {
        let nu = self.norm(u)?;
        let nv = self.norm(v)?;
        if nu < 1e-15 || nv < 1e-15 {
            return Err(ComputeError::InvalidArgument(
                "MetricTensor::angle: zero-norm vector has undefined angle",
            ));
        }
        let cos_t = (self.inner_product(u, v)? / (nu * nv)).clamp(-1.0, 1.0);
        Ok(cos_t.acos())
    }

    /// Lowers a contravariant index: $v_i = g_{ij} v^j$.
    pub fn lower_index(&self, v_contra: &[f64]) -> ComputeResult<Vec<f64>> {
        if v_contra.len() != self.dim {
            return Err(ComputeError::InvalidArgument(
                "MetricTensor::lower_index: dim mismatch",
            ));
        }
        check_finite_slice(v_contra, "MetricTensor::lower_index")?;
        let mut out = vec![0.0f64; self.dim];
        for i in 0..self.dim {
            let mut s = 0.0f64;
            for j in 0..self.dim {
                s += self.g[i * self.dim + j] * v_contra[j];
            }
            out[i] = s;
        }
        Ok(out)
    }

    /// Raises a covariant index: $v^i = g^{ij} v_j$.
    pub fn raise_index(&self, v_cov: &[f64]) -> ComputeResult<Vec<f64>> {
        if v_cov.len() != self.dim {
            return Err(ComputeError::InvalidArgument(
                "MetricTensor::raise_index: dim mismatch",
            ));
        }
        check_finite_slice(v_cov, "MetricTensor::raise_index")?;
        let mut out = vec![0.0f64; self.dim];
        for i in 0..self.dim {
            let mut s = 0.0f64;
            for j in 0..self.dim {
                s += self.g_inv[i * self.dim + j] * v_cov[j];
            }
            out[i] = s;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_pd_signature_and_angle() {
        let euclid = MetricTensor::euclidean(3).unwrap();
        assert!(euclid.is_positive_definite());
        assert_eq!(euclid.signature().unwrap(), (3, 0));
        let ang = euclid.angle(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]).unwrap();
        assert!((ang - core::f64::consts::FRAC_PI_2).abs() < 1e-12);

        let mink = MetricTensor::minkowski(4).unwrap();
        assert!(!mink.is_positive_definite());
        assert_eq!(mink.signature().unwrap(), (3, 1));
        assert!((mink.det() + 1.0).abs() < 1e-12);
        assert!(mink.norm(&[2.0, 0.0, 0.0, 0.0]).is_err());
    }
}
