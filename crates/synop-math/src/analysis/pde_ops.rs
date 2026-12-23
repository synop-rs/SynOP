//! Vector calculus & PDE differential operators (high-order finite differences):
//! - `gradient_fd`: $\nabla f(x)$ (4th-order central difference)
//! - `jacobian_fd`: $J_F(x)$ (4th-order central difference, flat `out_dim * in_dim`)
//! - `hessian_fd`: $H_f(x)$ (symmetric `d * d` matrix)
//! - `curl_3d`: $\nabla \times F(x) \in \mathbb{R}^3$
//! - `AnalysisEngine::laplacian_fd`, `AnalysisEngine::divergence_fd`, plus engine wrappers

use synop_compute::{ComputeError, ComputeResult};

use crate::engine::AnalysisEngine;

use super::{check_finite_f64, check_finite_slice_f64};

/// Computes the 4th-order central-difference gradient $\nabla f(x)$ of a scalar field $f: \mathbb{R}^d \to \mathbb{R}$.
pub fn gradient_fd<F>(mut f: F, x: &[f64], h: f64) -> ComputeResult<Vec<f64>>
where
    F: FnMut(&[f64]) -> ComputeResult<f64>,
{
    check_finite_slice_f64(x, "analysis::gradient_fd")?;
    check_finite_f64(h, "analysis::gradient_fd", 0)?;
    if x.is_empty() || h <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "gradient_fd: non-empty x and h > 0 required",
        ));
    }
    let mut pt = x.to_vec();
    let inv_12h = 1.0 / (12.0 * h);
    let mut grad = vec![0.0f64; x.len()];
    for i in 0..x.len() {
        let orig = pt[i];
        pt[i] = orig + 2.0 * h;
        let fp2 = check_finite_f64(f(&pt)?, "analysis::gradient_fd", i)?;
        pt[i] = orig + h;
        let fp1 = check_finite_f64(f(&pt)?, "analysis::gradient_fd", i)?;
        pt[i] = orig - h;
        let fm1 = check_finite_f64(f(&pt)?, "analysis::gradient_fd", i)?;
        pt[i] = orig - 2.0 * h;
        let fm2 = check_finite_f64(f(&pt)?, "analysis::gradient_fd", i)?;
        pt[i] = orig;
        grad[i] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) * inv_12h;
    }
    check_finite_slice_f64(&grad, "analysis::gradient_fd")?;
    Ok(grad)
}

/// Computes the 4th-order central-difference Jacobian $J_F(x)$ ($J_{ij} = \partial F_i / \partial x_j$)
/// as a row-major flat `out_dim * in_dim` vector.
pub fn jacobian_fd<F>(mut field: F, x: &[f64], h: f64) -> ComputeResult<(Vec<f64>, usize, usize)>
where
    F: FnMut(&[f64]) -> ComputeResult<Vec<f64>>,
{
    check_finite_slice_f64(x, "analysis::jacobian_fd")?;
    check_finite_f64(h, "analysis::jacobian_fd", 0)?;
    if x.is_empty() || h <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "jacobian_fd: non-empty x and h > 0 required",
        ));
    }
    let in_dim = x.len();
    let f0 = field(x)?;
    let out_dim = f0.len();
    if out_dim == 0 {
        return Err(ComputeError::InvalidArgument(
            "jacobian_fd: field output must be non-empty",
        ));
    }

    let mut jac = vec![0.0f64; out_dim * in_dim];
    let mut pt = x.to_vec();
    let inv_12h = 1.0 / (12.0 * h);
    for j in 0..in_dim {
        let orig = pt[j];
        pt[j] = orig + 2.0 * h;
        let fp2 = field(&pt)?;
        pt[j] = orig + h;
        let fp1 = field(&pt)?;
        pt[j] = orig - h;
        let fm1 = field(&pt)?;
        pt[j] = orig - 2.0 * h;
        let fm2 = field(&pt)?;
        pt[j] = orig;
        if fp2.len() != out_dim || fp1.len() != out_dim || fm1.len() != out_dim || fm2.len() != out_dim {
            return Err(ComputeError::InvalidArgument(
                "jacobian_fd: inconsistent vector field output dimension",
            ));
        }
        for i in 0..out_dim {
            jac[i * in_dim + j] = (-fp2[i] + 8.0 * fp1[i] - 8.0 * fm1[i] + fm2[i]) * inv_12h;
        }
    }
    check_finite_slice_f64(&jac, "analysis::jacobian_fd")?;
    Ok((jac, out_dim, in_dim))
}

/// Computes the symmetric Hessian matrix $H_{ij}(x) = \frac{\partial^2 f}{\partial x_i \partial x_j}$
/// as a flat `d * d` row-major vector.
pub fn hessian_fd<F>(mut f: F, x: &[f64], h: f64) -> ComputeResult<Vec<f64>>
where
    F: FnMut(&[f64]) -> ComputeResult<f64>,
{
    check_finite_slice_f64(x, "analysis::hessian_fd")?;
    check_finite_f64(h, "analysis::hessian_fd", 0)?;
    let d = x.len();
    if d == 0 || h <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "hessian_fd: non-empty x and h > 0 required",
        ));
    }
    let fx = check_finite_f64(f(x)?, "analysis::hessian_fd", 0)?;
    let mut pt = x.to_vec();
    let mut hess = vec![0.0f64; d * d];
    let inv_h2 = 1.0 / (h * h);
    let inv_4h2 = 0.25 * inv_h2;

    for i in 0..d {
        let orig_i = pt[i];
        pt[i] = orig_i + h;
        let fp = check_finite_f64(f(&pt)?, "analysis::hessian_fd", i)?;
        pt[i] = orig_i - h;
        let fm = check_finite_f64(f(&pt)?, "analysis::hessian_fd", i)?;
        pt[i] = orig_i;
        hess[i * d + i] = (fp - 2.0 * fx + fm) * inv_h2;

        for j in (i + 1)..d {
            let orig_j = pt[j];
            pt[i] = orig_i + h;
            pt[j] = orig_j + h;
            let fpp = check_finite_f64(f(&pt)?, "analysis::hessian_fd", i * d + j)?;
            pt[j] = orig_j - h;
            let fpm = check_finite_f64(f(&pt)?, "analysis::hessian_fd", i * d + j)?;
            pt[i] = orig_i - h;
            pt[j] = orig_j + h;
            let fmp = check_finite_f64(f(&pt)?, "analysis::hessian_fd", i * d + j)?;
            pt[j] = orig_j - h;
            let fmm = check_finite_f64(f(&pt)?, "analysis::hessian_fd", i * d + j)?;
            pt[i] = orig_i;
            pt[j] = orig_j;
            let hij = (fpp - fpm - fmp + fmm) * inv_4h2;
            hess[i * d + j] = hij;
            hess[j * d + i] = hij;
        }
    }
    check_finite_slice_f64(&hess, "analysis::hessian_fd")?;
    Ok(hess)
}

/// Computes the 3D curl $\nabla \times F(x) = [\partial_y F_z - \partial_z F_y,\; \partial_z F_x - \partial_x F_z,\; \partial_x F_y - \partial_y F_x]$.
pub fn curl_3d<F>(field: F, x: &[f64; 3], h: f64) -> ComputeResult<[f64; 3]>
where
    F: FnMut(&[f64]) -> ComputeResult<Vec<f64>>,
{
    let (jac, out_dim, in_dim) = jacobian_fd(field, x, h)?;
    if out_dim != 3 || in_dim != 3 {
        return Err(ComputeError::InvalidArgument(
            "curl_3d: vector field must map R^3 -> R^3",
        ));
    }
    // J[i * 3 + j] = ∂F_i / ∂x_j
    let cx = jac[2 * 3 + 1] - jac[1 * 3 + 2];
    let cy = jac[0 * 3 + 2] - jac[2 * 3 + 0];
    let cz = jac[1 * 3 + 0] - jac[0 * 3 + 1];
    Ok([cx, cy, cz])
}

impl AnalysisEngine {
    /// Computes central-difference Laplacian $\Delta f(x) = \sum_i \partial^2 f / \partial x_i^2$.
    pub fn laplacian_fd<F>(&self, mut f: F, x: &[f64], h: f64) -> ComputeResult<f64>
    where
        F: FnMut(&[f64]) -> ComputeResult<f64>,
    {
        check_finite_slice_f64(x, "AnalysisEngine::laplacian_fd")?;
        check_finite_f64(h, "AnalysisEngine::laplacian_fd", 0)?;
        if x.is_empty() || h <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "laplacian_fd: non-empty x and h > 0 required",
            ));
        }
        let fx = check_finite_f64(f(x)?, "AnalysisEngine::laplacian_fd", 0)?;
        let mut pt = x.to_vec();
        let inv_h2 = 1.0 / (h * h);
        let mut lap = 0.0f64;
        for i in 0..x.len() {
            let orig = pt[i];
            pt[i] = orig + h;
            let fp = check_finite_f64(f(&pt)?, "AnalysisEngine::laplacian_fd", i)?;
            pt[i] = orig - h;
            let fm = check_finite_f64(f(&pt)?, "AnalysisEngine::laplacian_fd", i)?;
            pt[i] = orig;
            lap += (fp - 2.0 * fx + fm) * inv_h2;
        }
        check_finite_f64(lap, "AnalysisEngine::laplacian_fd", 0)
    }

    /// Computes central-difference divergence $\nabla \cdot F(x) = \sum_i \partial F_i / \partial x_i$.
    pub fn divergence_fd<F>(&self, mut field: F, x: &[f64], h: f64) -> ComputeResult<f64>
    where
        F: FnMut(&[f64]) -> ComputeResult<Vec<f64>>,
    {
        check_finite_slice_f64(x, "AnalysisEngine::divergence_fd")?;
        check_finite_f64(h, "AnalysisEngine::divergence_fd", 0)?;
        if x.is_empty() || h <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "divergence_fd: non-empty x and h > 0 required",
            ));
        }
        let mut pt = x.to_vec();
        let inv_2h = 0.5 / h;
        let mut div = 0.0f64;
        for i in 0..x.len() {
            let orig = pt[i];
            pt[i] = orig + h;
            let fp = field(&pt)?;
            pt[i] = orig - h;
            let fm = field(&pt)?;
            pt[i] = orig;
            if fp.len() != x.len() || fm.len() != x.len() {
                return Err(ComputeError::InvalidArgument(
                    "divergence_fd: vector field output dimension must match x",
                ));
            }
            let d = (check_finite_f64(fp[i], "AnalysisEngine::divergence_fd", i)?
                - check_finite_f64(fm[i], "AnalysisEngine::divergence_fd", i)?)
                * inv_2h;
            div += d;
        }
        check_finite_f64(div, "AnalysisEngine::divergence_fd", 0)
    }

    pub fn gradient_fd<F>(&self, f: F, x: &[f64], h: f64) -> ComputeResult<Vec<f64>>
    where
        F: FnMut(&[f64]) -> ComputeResult<f64>,
    {
        gradient_fd(f, x, h)
    }

    pub fn jacobian_fd<F>(&self, field: F, x: &[f64], h: f64) -> ComputeResult<(Vec<f64>, usize, usize)>
    where
        F: FnMut(&[f64]) -> ComputeResult<Vec<f64>>,
    {
        jacobian_fd(field, x, h)
    }

    pub fn hessian_fd<F>(&self, f: F, x: &[f64], h: f64) -> ComputeResult<Vec<f64>>
    where
        F: FnMut(&[f64]) -> ComputeResult<f64>,
    {
        hessian_fd(f, x, h)
    }

    pub fn curl_3d<F>(&self, field: F, x: &[f64; 3], h: f64) -> ComputeResult<[f64; 3]>
    where
        F: FnMut(&[f64]) -> ComputeResult<Vec<f64>>,
    {
        curl_3d(field, x, h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_jacobian_hessian_and_curl_3d_exact() {
        // f(x, y) = x^3 + 2 x y^2 => grad = [3x^2 + 2y^2, 4xy], H = [[6x, 4y], [4y, 4x]]
        let f = |p: &[f64]| Ok(p[0].powi(3) + 2.0 * p[0] * p[1].powi(2));
        let pt = [2.0, -3.0];
        let g = gradient_fd(f, &pt, 1e-4).unwrap();
        assert!((g[0] - (12.0 + 18.0)).abs() < 1e-9);
        assert!((g[1] - (-24.0)).abs() < 1e-9);

        let h = hessian_fd(f, &pt, 1e-4).unwrap();
        assert!((h[0] - 12.0).abs() < 1e-5);
        assert!((h[1] - (-12.0)).abs() < 1e-5);
        assert!((h[2] - (-12.0)).abs() < 1e-5);
        assert!((h[3] - 8.0).abs() < 1e-5);

        // Rigid rotation field F(x, y, z) = (-y, x, 0) => curl F = (0, 0, 2)
        let curl = curl_3d(|p| Ok(vec![-p[1], p[0], 0.0]), &[1.0, 2.0, 3.0], 1e-4).unwrap();
        assert!(curl[0].abs() < 1e-10);
        assert!(curl[1].abs() < 1e-10);
        assert!((curl[2] - 2.0).abs() < 1e-10);
    }
}
