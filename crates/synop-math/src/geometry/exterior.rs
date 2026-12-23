//! Exterior algebra (Grassmann / differential forms):
//! - `wedge_product`: $(u \wedge v)_{ij} = u_i v_j - u_j v_i$
//! - `hodge_dual_3d`: $\star \omega \in \mathbb{R}^3$ for a 3D 2-form ($\star(u \wedge v) = u \times v$)
//! - `two_form_norm`: $\|\omega\| = \sqrt{\frac{1}{2}\sum_{i,j} \omega_{ij}^2}$
//! - `interior_product`: $(\iota_v \omega)_j = \sum_i v^i \omega_{ij}$

use synop_compute::{ComputeError, ComputeResult};

use super::{check_finite, check_finite_slice};

/// Antisymmetric exterior wedge product $(u \wedge v)_{ij} = u_i v_j - u_j v_i$ (flat `d*d`).
pub fn wedge_product(u: &[f64], v: &[f64]) -> ComputeResult<Vec<f64>> {
    if u.len() != v.len() || u.is_empty() {
        return Err(ComputeError::InvalidArgument(
            "wedge_product: non-empty equal-length vectors required",
        ));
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

/// Hodge star dual $\star \omega$ mapping an antisymmetric 3x3 2-form $\omega_{ij}$ into its
/// axial 1-form / vector in $\mathbb{R}^3$: $(\star \omega) = [\omega_{12}, \omega_{20}, \omega_{01}]$.
///
/// Satisfies $\star(u \wedge v) = u \times v$ for all $u, v \in \mathbb{R}^3$.
pub fn hodge_dual_3d(two_form: &[f64]) -> ComputeResult<[f64; 3]> {
    if two_form.len() != 9 {
        return Err(ComputeError::InvalidArgument(
            "hodge_dual_3d: expected 3x3 (length 9) antisymmetric 2-form",
        ));
    }
    check_finite_slice(two_form, "geometry::hodge_dual_3d")?;
    for i in 0..3 {
        if two_form[i * 3 + i].abs() > 1e-8 {
            return Err(ComputeError::InvalidArgument(
                "hodge_dual_3d: 2-form diagonal entries must be zero",
            ));
        }
        for j in (i + 1)..3 {
            if (two_form[i * 3 + j] + two_form[j * 3 + i]).abs() > 1e-8 {
                return Err(ComputeError::InvalidArgument(
                    "hodge_dual_3d: 2-form must be antisymmetric (w_ij = -w_ji)",
                ));
            }
        }
    }
    Ok([two_form[1 * 3 + 2], two_form[2 * 3 + 0], two_form[0 * 3 + 1]])
}

/// Canonical norm of a 2-form $\|\omega\| = \sqrt{\frac{1}{2}\sum_{i,j} \omega_{ij}^2}$.
///
/// For a simple bivector $u \wedge v$, equals the parallelogram area $\|u\|\|v\|\sin\theta$.
pub fn two_form_norm(two_form: &[f64], dim: usize) -> ComputeResult<f64> {
    if dim == 0 || two_form.len() != dim * dim {
        return Err(ComputeError::InvalidArgument(
            "two_form_norm: expected dim*dim 2-form",
        ));
    }
    check_finite_slice(two_form, "geometry::two_form_norm")?;
    let sum_sq: f64 = two_form.iter().map(|&w| w * w).sum();
    check_finite((0.5 * sum_sq).sqrt(), "geometry::two_form_norm", 0)
}

/// Interior product (contraction) $(\iota_v \omega)_j = \sum_i v^i \omega_{ij}$ of a vector `v`
/// with a 2-form `two_form` (flat `d*d`).
pub fn interior_product(v: &[f64], two_form: &[f64]) -> ComputeResult<Vec<f64>> {
    let d = v.len();
    if d == 0 || two_form.len() != d * d {
        return Err(ComputeError::InvalidArgument(
            "interior_product: expected matching vector len d and d*d 2-form",
        ));
    }
    check_finite_slice(v, "geometry::interior_product")?;
    check_finite_slice(two_form, "geometry::interior_product")?;
    let mut out = vec![0.0f64; d];
    for j in 0..d {
        let mut acc = 0.0f64;
        for i in 0..d {
            acc += v[i] * two_form[i * d + j];
        }
        out[j] = acc;
    }
    check_finite_slice(&out, "geometry::interior_product")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wedge_hodge_dual_norm_and_interior_product() {
        let u = [1.0, 2.0, 3.0];
        let v = [4.0, 5.0, 6.0];
        let w = wedge_product(&u, &v).unwrap();
        for i in 0..3 {
            assert_eq!(w[i * 3 + i], 0.0);
            for j in 0..3 {
                assert!((w[i * 3 + j] + w[j * 3 + i]).abs() < 1e-12);
            }
        }
        // *(u ^ v) == u x v = (-3, 6, -3)
        let dual = hodge_dual_3d(&w).unwrap();
        assert!((dual[0] + 3.0).abs() < 1e-12);
        assert!((dual[1] - 6.0).abs() < 1e-12);
        assert!((dual[2] + 3.0).abs() < 1e-12);

        // ||u ^ v|| == ||u x v|| = sqrt(9 + 36 + 9) = sqrt(54)
        let nrm = two_form_norm(&w, 3).unwrap();
        assert!((nrm - 54.0_f64.sqrt()).abs() < 1e-12);

        // Cartan identity: iota_u(u ^ v) = ||u||^2 v - (u.v) u
        let contracted = interior_product(&u, &w).unwrap();
        let u2: f64 = u.iter().map(|x| x * x).sum();
        let uv: f64 = u.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        for j in 0..3 {
            let expected = u2 * v[j] - uv * u[j];
            assert!((contracted[j] - expected).abs() < 1e-12);
        }
    }
}
