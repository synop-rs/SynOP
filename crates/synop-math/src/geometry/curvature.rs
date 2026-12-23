//! Riemannian connection and curvature tensors:
//! - `christoffel_symbols`: Levi-Civita connection $\Gamma^k_{ij}$ (4th-order central difference)
//! - `riemann_curvature_tensor`: full 4-index Riemann tensor $R^l{}_{ijk}$
//! - `ricci_and_scalar_curvature`: Ricci tensor $R_{ij} = R^k{}_{ikj}$ and scalar curvature $R = g^{ij} R_{ij}$
//! - `sectional_curvature`: $K(u, v) = R(u, v, u, v) / (\|u\|_g^2 \|v\|_g^2 - \langle u, v \rangle_g^2)$

use synop_compute::{ComputeError, ComputeResult};

use super::metric::MetricTensor;
use super::{check_finite, check_finite_slice};

/// Computes Levi-Civita Christoffel symbols $\Gamma^k_{ij}(x)$ as a flat `dim * dim * dim` array
/// indexed by `k * dim * dim + i * dim + j`, using 4th-order central differences ($O(h^4)$).
pub fn christoffel_symbols<F>(metric_fn: &F, x: &[f64], h: f64) -> ComputeResult<Vec<f64>>
where
    F: Fn(&[f64]) -> ComputeResult<MetricTensor>,
{
    let d = x.len();
    if d == 0 || !h.is_finite() || h <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "christoffel_symbols: non-empty x and h > 0 required",
        ));
    }
    let m0 = metric_fn(x)?;
    if m0.dim() != d {
        return Err(ComputeError::InvalidArgument(
            "christoffel_symbols: metric dim != x.len()",
        ));
    }

    // dg[l * d * d + i * d + j] = ∂_l g_{ij}
    let mut dg = vec![0.0f64; d * d * d];
    let mut pt = x.to_vec();
    let inv_12h = 1.0 / (12.0 * h);
    let inv_2h = 0.5 / h;
    for l in 0..d {
        let orig = pt[l];
        pt[l] = orig + h;
        let mp1 = metric_fn(&pt)?;
        pt[l] = orig - h;
        let mm1 = metric_fn(&pt)?;
        // Attempt 4th-order stencil; gracefully fall back to 2nd-order near coordinate boundaries.
        pt[l] = orig + 2.0 * h;
        let mp2_res = metric_fn(&pt);
        pt[l] = orig - 2.0 * h;
        let mm2_res = metric_fn(&pt);
        pt[l] = orig;

        if let (Ok(mp2), Ok(mm2)) = (mp2_res, mm2_res) {
            for i in 0..d {
                for j in 0..d {
                    let idx = i * d + j;
                    dg[l * d * d + idx] = (-mp2.components()[idx]
                        + 8.0 * mp1.components()[idx]
                        - 8.0 * mm1.components()[idx]
                        + mm2.components()[idx])
                        * inv_12h;
                }
            }
        } else {
            for i in 0..d {
                for j in 0..d {
                    let idx = i * d + j;
                    dg[l * d * d + idx] =
                        (mp1.components()[idx] - mm1.components()[idx]) * inv_2h;
                }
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

/// Computes the full 4-index Riemann curvature tensor
/// $R^l{}_{ijk} = \partial_j \Gamma^l_{ik} - \partial_k \Gamma^l_{ij} + \Gamma^l_{jm}\Gamma^m_{ik} - \Gamma^l_{km}\Gamma^m_{ij}$
/// as a flat `d^4` array indexed by `((l * d + i) * d + j) * d + k`.
pub fn riemann_curvature_tensor<F>(metric_fn: &F, x: &[f64], h: f64) -> ComputeResult<Vec<f64>>
where
    F: Fn(&[f64]) -> ComputeResult<MetricTensor>,
{
    let d = x.len();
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
    let r_idx = |l: usize, i: usize, j: usize, k: usize| ((l * d + i) * d + j) * d + k;

    let mut riem = vec![0.0f64; d * d * d * d];
    for l in 0..d {
        for i in 0..d {
            for j in 0..d {
                for k in 0..d {
                    let mut val = dgamma[j][g_idx(l, i, k)] - dgamma[k][g_idx(l, i, j)];
                    for m in 0..d {
                        val += gamma0[g_idx(l, j, m)] * gamma0[g_idx(m, i, k)]
                            - gamma0[g_idx(l, k, m)] * gamma0[g_idx(m, i, j)];
                    }
                    riem[r_idx(l, i, j, k)] = val;
                }
            }
        }
    }
    check_finite_slice(&riem, "geometry::riemann_curvature_tensor")?;
    Ok(riem)
}

/// Computes Ricci curvature tensor $R_{ij}(x) = \sum_k R^k{}_{ikj}$ (flat `d*d`)
/// and scalar curvature $R(x) = g^{ij} R_{ij}$.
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
    let riem = riemann_curvature_tensor(metric_fn, x, h)?;
    let r_idx = |l: usize, i: usize, j: usize, k: usize| ((l * d + i) * d + j) * d + k;

    let mut ricci = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut r_ij = 0.0f64;
            for k in 0..d {
                r_ij += riem[r_idx(k, i, k, j)];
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

/// Computes the sectional curvature $K(u, v)$ of the 2-plane spanned by tangent vectors `u, v` at `x`:
/// $$K(u, v) = \frac{g_{lm} R^m{}_{ijk} u^l v^i u^j v^k}{\|u\|_g^2 \|v\|_g^2 - \langle u, v \rangle_g^2}.$$
pub fn sectional_curvature<F>(
    metric_fn: &F,
    x: &[f64],
    u: &[f64],
    v: &[f64],
    h: f64,
) -> ComputeResult<f64>
where
    F: Fn(&[f64]) -> ComputeResult<MetricTensor>,
{
    let d = x.len();
    if u.len() != d || v.len() != d {
        return Err(ComputeError::InvalidArgument(
            "sectional_curvature: u and v must match coordinate dimension",
        ));
    }
    let m0 = metric_fn(x)?;
    let uu = m0.inner_product(u, u)?;
    let vv = m0.inner_product(v, v)?;
    let uv = m0.inner_product(u, v)?;
    let denom = uu * vv - uv * uv;
    if denom.abs() < 1e-14 {
        return Err(ComputeError::InvalidArgument(
            "sectional_curvature: tangent vectors u and v must be linearly independent",
        ));
    }

    let riem = riemann_curvature_tensor(metric_fn, x, h)?;
    let g = m0.components();
    let r_idx = |m: usize, i: usize, j: usize, k: usize| ((m * d + i) * d + j) * d + k;

    let mut num = 0.0f64;
    for l in 0..d {
        for i in 0..d {
            for j in 0..d {
                for k in 0..d {
                    let mut r_lijk = 0.0f64;
                    for m in 0..d {
                        r_lijk += g[l * d + m] * riem[r_idx(m, i, j, k)];
                    }
                    num += r_lijk * u[l] * v[i] * u[j] * v[k];
                }
            }
        }
    }
    check_finite(num / denom, "geometry::sectional_curvature", 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_christoffel_riemann_ricci_and_sectional_curvature() {
        // 2-sphere of radius r = 2.0: g(theta, phi) = diag(r^2, r^2 sin^2(theta))
        // Exact K = 1/r^2 = 0.25, scalar R = 2K = 0.5.
        let r = 2.0f64;
        let sphere_metric = |pt: &[f64]| -> ComputeResult<MetricTensor> {
            let s = pt[0].sin();
            MetricTensor::new(2, vec![r * r, 0.0, 0.0, r * r * s * s])
        };

        let theta = 1.0f64;
        let pt = [theta, 0.5];

        // Exact Christoffel: Γ^theta_{phi,phi} = -sin(theta)*cos(theta) (radius-independent)
        let gamma = christoffel_symbols(&sphere_metric, &pt, 1e-4).unwrap();
        let expected_g011 = -theta.sin() * theta.cos();
        assert!((gamma[0 * 4 + 1 * 2 + 1] - expected_g011).abs() < 1e-10);

        // Scalar curvature R = 2 / r^2 = 0.5
        let (_ricci, scalar) = ricci_and_scalar_curvature(&sphere_metric, &pt, 1e-4).unwrap();
        assert!((scalar - 0.5).abs() < 1e-5, "expected R=0.5, got {scalar}");

        // Sectional curvature K(e_theta, e_phi) = 1 / r^2 = 0.25
        let k_sec =
            sectional_curvature(&sphere_metric, &pt, &[1.0, 0.0], &[0.0, 1.0], 1e-4).unwrap();
        assert!((k_sec - 0.25).abs() < 1e-5, "expected K=0.25, got {k_sec}");

        // Verify antisymmetry in last two indices: R^l_{ijk} == -R^l_{ikj}
        let riem = riemann_curvature_tensor(&sphere_metric, &pt, 1e-4).unwrap();
        for l in 0..2 {
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..2 {
                        let a = riem[((l * 2 + i) * 2 + j) * 2 + k];
                        let b = riem[((l * 2 + i) * 2 + k) * 2 + j];
                        assert!((a + b).abs() < 1e-10);
                    }
                }
            }
        }
    }

    #[test]
    fn poincare_half_plane_has_constant_negative_sectional_curvature() {
        // Hyperbolic half-plane: g(x, y) = (1 / y^2) * I_2 => K = -1, R = -2
        let hyp_metric = |pt: &[f64]| -> ComputeResult<MetricTensor> {
            let inv_y2 = 1.0 / (pt[1] * pt[1]);
            MetricTensor::new(2, vec![inv_y2, 0.0, 0.0, inv_y2])
        };
        let pt = [0.3, 1.5];
        let k_sec = sectional_curvature(&hyp_metric, &pt, &[1.0, 0.0], &[0.0, 1.0], 1e-4).unwrap();
        assert!((k_sec + 1.0).abs() < 1e-5, "expected K=-1.0, got {k_sec}");
        let (_ricci, scalar) = ricci_and_scalar_curvature(&hyp_metric, &pt, 1e-4).unwrap();
        assert!((scalar + 2.0).abs() < 1e-5, "expected R=-2.0, got {scalar}");
    }
}
