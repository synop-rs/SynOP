//! Layer 2 Tensor Geometry module (depends ONLY on `algebra` and `synop-compute`/`synop-dtype`,
//! zero dependency on `analysis` — enforces strict `algebra -> geometry -> analysis` DAG):
//! - `IndexVariance` (`Covariant` / `Contravariant`)
//! - `MetricTensor` ($g_{ij}$: `inner_product`, `lower_index`, `raise_index`, `det`, `volume_element`)
//! - `christoffel_symbols` ($\Gamma^k_{ij}$), `ricci_and_scalar_curvature` ($R_{ij}, R$)
//! - `wedge_product` ($u \wedge v$)

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::NonFiniteError;

fn check_finite(v: f64, op: &'static str, idx: usize) -> ComputeResult<f64> {
    if let Some(kind) = NonFiniteError::classify_f64(v) {
        return Err(ComputeError::NonFinite { op, index: idx, kind });
    }
    Ok(v)
}

fn check_finite_slice(xs: &[f64], op: &'static str) -> ComputeResult<()> {
    for (i, &v) in xs.iter().enumerate() {
        check_finite(v, op, i)?;
    }
    Ok(())
}

/// Gaussian elimination with partial pivoting returning `(det, inverse)` for an $n \times n$ matrix.
fn invert_and_det(n: usize, mat: &[f64]) -> ComputeResult<(f64, Vec<f64>)> {
    if n == 0 || mat.len() != n * n {
        return Err(ComputeError::InvalidArgument("MetricTensor: non-empty n*n matrix required"));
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
            return Err(ComputeError::InvalidArgument("MetricTensor::new: expected dim*dim entries"));
        }
        check_finite_slice(&g, "MetricTensor::new")?;
        // Check symmetry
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

    /// Inner product $\langle u, v \rangle_g = g_{ij} u^i v^j$.
    pub fn inner_product(&self, u: &[f64], v: &[f64]) -> ComputeResult<f64> {
        if u.len() != self.dim || v.len() != self.dim {
            return Err(ComputeError::InvalidArgument("MetricTensor::inner_product: dim mismatch"));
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

    /// Lowers a contravariant index: $v_i = g_{ij} v^j$.
    pub fn lower_index(&self, v_contra: &[f64]) -> ComputeResult<Vec<f64>> {
        if v_contra.len() != self.dim {
            return Err(ComputeError::InvalidArgument("MetricTensor::lower_index: dim mismatch"));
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
            return Err(ComputeError::InvalidArgument("MetricTensor::raise_index: dim mismatch"));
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

/// Computes Levi-Civita Christoffel symbols $\Gamma^k_{ij}(x)$ as a flat `dim * dim * dim` array
/// indexed by `k * dim * dim + i * dim + j`.
pub fn christoffel_symbols<F>(
    metric_fn: &F,
    x: &[f64],
    h: f64,
) -> ComputeResult<Vec<f64>>
where
    F: Fn(&[f64]) -> ComputeResult<MetricTensor>,
{
    let d = x.len();
    if d == 0 || !h.is_finite() || h <= 0.0 {
        return Err(ComputeError::InvalidArgument("christoffel_symbols: non-empty x and h > 0 required"));
    }
    let m0 = metric_fn(x)?;
    if m0.dim() != d {
        return Err(ComputeError::InvalidArgument("christoffel_symbols: metric dim != x.len()"));
    }

    // dg[l * d * d + i * d + j] = ∂_l g_{ij}
    let mut dg = vec![0.0f64; d * d * d];
    let mut pt = x.to_vec();
    let inv_2h = 0.5 / h;
    for l in 0..d {
        let orig = pt[l];
        pt[l] = orig + h;
        let mp = metric_fn(&pt)?;
        pt[l] = orig - h;
        let mm = metric_fn(&pt)?;
        pt[l] = orig;
        for i in 0..d {
            for j in 0..d {
                let idx = i * d + j;
                dg[l * d * d + idx] = (mp.components()[idx] - mm.components()[idx]) * inv_2h;
            }
        }
    }

    let g_inv = m0.inverse_components();
    let mut gamma = vec![0.0f64; d * d * d];
    for k in 0..d {
        for i in 0..d {
            for j in 0..d {
                let mut sum = 0.0f64;
                for l in 0..d {
                    let term = dg[i * d * d + j * d + l]
                        + dg[j * d * d + i * d + l]
                        - dg[l * d * d + i * d + j];
                    sum += 0.5 * g_inv[k * d + l] * term;
                }
                gamma[k * d * d + i * d + j] = sum;
            }
        }
    }
    check_finite_slice(&gamma, "geometry::christoffel_symbols")?;
    Ok(gamma)
}

/// Computes Ricci curvature tensor $R_{ij}(x)$ (flat `d*d`) and scalar curvature $R(x) = g^{ij} R_{ij}$.
pub fn ricci_and_scalar_curvature<F>(
    metric_fn: &F,
    x: &[f64],
    h: f64,
) -> ComputeResult<(Vec<f64>, f64)>
where
    F: Fn(&[f64]) -> ComputeResult<MetricTensor>,
{
    let d = x.len();
    let m0 = metric_fn(x)?;
    let gamma0 = christoffel_symbols(metric_fn, x, h)?;

    // dgamma[a][k*d*d + i*d + j] = ∂_a Γ^k_{ij}
    let mut dgamma = vec![vec![0.0f64; d * d * d]; d];
    let mut pt = x.to_vec();
    let inv_2h = 0.5 / h;
    for a in 0..d {
        let orig = pt[a];
        pt[a] = orig + h;
        let gp = christoffel_symbols(metric_fn, &pt, h)?;
        pt[a] = orig - h;
        let gm = christoffel_symbols(metric_fn, &pt, h)?;
        pt[a] = orig;
        for idx in 0..(d * d * d) {
            dgamma[a][idx] = (gp[idx] - gm[idx]) * inv_2h;
        }
    }

    let g_idx = |k: usize, i: usize, j: usize| k * d * d + i * d + j;
    let mut ricci = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut r_ij = 0.0f64;
            for k in 0..d {
                r_ij += dgamma[k][g_idx(k, i, j)] - dgamma[j][g_idx(k, i, k)];
                for l in 0..d {
                    r_ij += gamma0[g_idx(k, k, l)] * gamma0[g_idx(l, i, j)]
                        - gamma0[g_idx(k, j, l)] * gamma0[g_idx(l, i, k)];
                }
            }
            ricci[i * d + j] = r_ij;
        }
    }

    let g_inv = m0.inverse_components();
    let mut scalar = 0.0f64;
    for i in 0..d {
        for j in 0..d {
            scalar += g_inv[i * d + j] * ricci[i * d + j];
        }
    }
    check_finite_slice(&ricci, "geometry::ricci")?;
    check_finite(scalar, "geometry::scalar_curvature", 0)?;
    Ok((ricci, scalar))
}

/// Antisymmetric exterior wedge product $(u \wedge v)_{ij} = u_i v_j - u_j v_i$ (flat `d*d`).
pub fn wedge_product(u: &[f64], v: &[f64]) -> ComputeResult<Vec<f64>> {
    if u.len() != v.len() || u.is_empty() {
        return Err(ComputeError::InvalidArgument("wedge_product: non-empty equal-length vectors required"));
    }
    check_finite_slice(u, "geometry::wedge_product")?;
    check_finite_slice(v, "geometry::wedge_product")?;
    let d = u.len();
    let mut out = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            out[i * d + j] = u[i] * v[j] - u[j] * v[i];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_raise_lower_and_unit_sphere_curvature() {
        // Unit 2-sphere metric: g(theta, phi) = diag(1, sin^2(theta))
        let sphere_metric = |pt: &[f64]| -> ComputeResult<MetricTensor> {
            let s = pt[0].sin();
            MetricTensor::new(2, vec![1.0, 0.0, 0.0, s * s])
        };

        let theta = 1.0f64;
        let m = sphere_metric(&[theta, 0.5]).expect("metric");
        let v = [2.0, 3.0];
        let v_low = m.lower_index(&v).expect("lower");
        let v_back = m.raise_index(&v_low).expect("raise");
        assert!((v[0] - v_back[0]).abs() < 1e-12);
        assert!((v[1] - v_back[1]).abs() < 1e-12);

        // Exact Christoffel: Γ^theta_{phi,phi} = -sin(theta)*cos(theta)
        let gamma = christoffel_symbols(&sphere_metric, &[theta, 0.5], 1e-5).expect("christoffel");
        let expected_g011 = -theta.sin() * theta.cos();
        assert!((gamma[0 * 4 + 1 * 2 + 1] - expected_g011).abs() < 1e-7);

        // Exact scalar curvature of unit 2-sphere: R = 2K = 2.0!
        let (_ricci, scalar) =
            ricci_and_scalar_curvature(&sphere_metric, &[theta, 0.5], 1e-4).expect("ricci");
        assert!((scalar - 2.0).abs() < 1e-4, "expected R=2.0 on S^2, got {scalar}");
    }

    #[test]
    fn wedge_product_is_antisymmetric() {
        let w = wedge_product(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).expect("wedge");
        for i in 0..3 {
            assert_eq!(w[i * 3 + i], 0.0);
            for j in 0..3 {
                assert!((w[i * 3 + j] + w[j * 3 + i]).abs() < 1e-12);
            }
        }
    }
}
