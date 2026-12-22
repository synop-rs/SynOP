use crate::session::{InspectError, InspectResult};

use super::numerics::{
    build_spectrum_report, symmetric_jacobi_eigenvalues, validate_dims, validate_vector_slice,
};
use super::{JacobianLens, JacobianLensConfig, JacobianSpectrumReport};

impl JacobianLens {
    /// Creates a new [`JacobianLens`] after validating `config`.
    pub fn new(config: JacobianLensConfig) -> InspectResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the active [`JacobianLensConfig`].
    #[inline]
    pub const fn config(&self) -> &JacobianLensConfig {
        &self.config
    }

    /// Materializes the exact row-major `out_dim × in_dim` Jacobian by probing `jvp_fn` with
    /// each standard input basis vector $e_j \in \mathbb{R}^{\text{in\_dim}}$.
    pub fn exact_jacobian_from_jvp<F>(
        in_dim: usize,
        out_dim: usize,
        mut jvp_fn: F,
    ) -> InspectResult<Vec<f64>>
    where
        F: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
    {
        let total = validate_dims(out_dim, in_dim)?;
        let mut jac = vec![0.0f64; total];
        let mut basis = vec![0.0f64; in_dim];

        for j in 0..in_dim {
            basis[j] = 1.0;
            let col = jvp_fn(&basis)?;
            basis[j] = 0.0;

            validate_vector_slice(&col, out_dim, "jvp_fn output")?;
            for (i, &val) in col.iter().enumerate() {
                jac[i * in_dim + j] = val;
            }
        }
        Ok(jac)
    }

    /// Materializes the exact row-major `out_dim × in_dim` Jacobian by probing `vjp_fn` with
    /// each standard output basis vector $e_i \in \mathbb{R}^{\text{out\_dim}}$.
    pub fn exact_jacobian_from_vjp<F>(
        in_dim: usize,
        out_dim: usize,
        mut vjp_fn: F,
    ) -> InspectResult<Vec<f64>>
    where
        F: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
    {
        let total = validate_dims(out_dim, in_dim)?;
        let mut jac = vec![0.0f64; total];
        let mut basis = vec![0.0f64; out_dim];

        for i in 0..out_dim {
            basis[i] = 1.0;
            let row = vjp_fn(&basis)?;
            basis[i] = 0.0;

            validate_vector_slice(&row, in_dim, "vjp_fn output")?;
            let dst = &mut jac[i * in_dim..(i + 1) * in_dim];
            dst.copy_from_slice(&row);
        }
        Ok(jac)
    }

    /// Estimates the exact row-major `out_dim × in_dim` Jacobian via 2nd-order central finite
    /// differences: $J_{i,j} = (f_i(x + h e_j) - f_i(x - h e_j)) / (2h)$.
    pub fn exact_jacobian_from_fd<F>(x: &[f64], h: f64, mut f: F) -> InspectResult<Vec<f64>>
    where
        F: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
    {
        if x.is_empty() {
            return Err(InspectError::InvalidArgument(
                "exact_jacobian_from_fd requires non-empty input x",
            ));
        }
        if !h.is_finite() || h <= 0.0 {
            return Err(InspectError::InvalidArgument(
                "exact_jacobian_from_fd requires finite step h > 0",
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(InspectError::InvalidArgument(
                "exact_jacobian_from_fd input x contains non-finite values",
            ));
        }

        let in_dim = x.len();
        let inv_2h = 1.0 / (2.0 * h);
        if !inv_2h.is_finite() {
            return Err(InspectError::InvalidArgument(
                "exact_jacobian_from_fd step h underflows 1/(2h)",
            ));
        }

        let mut x_pert = x.to_vec();
        let mut out_dim: Option<usize> = None;
        let mut jac: Vec<f64> = Vec::new();

        for j in 0..in_dim {
            let orig = x[j];
            x_pert[j] = orig + h;
            let y_plus = f(&x_pert)?;
            x_pert[j] = orig - h;
            let y_minus = f(&x_pert)?;
            x_pert[j] = orig;

            if y_plus.is_empty() {
                return Err(InspectError::InvalidArgument(
                    "exact_jacobian_from_fd callback returned empty output",
                ));
            }
            if y_plus.len() != y_minus.len() {
                return Err(InspectError::InvalidArgumentDetail(format!(
                    "exact_jacobian_from_fd output length mismatch: plus={} minus={}",
                    y_plus.len(),
                    y_minus.len()
                )));
            }

            let m = match out_dim {
                Some(existing) => {
                    if y_plus.len() != existing {
                        return Err(InspectError::InvalidArgumentDetail(format!(
                            "exact_jacobian_from_fd output length changed from {existing} to {}",
                            y_plus.len()
                        )));
                    }
                    existing
                }
                None => {
                    let m = y_plus.len();
                    let total = validate_dims(m, in_dim)?;
                    jac = vec![0.0f64; total];
                    out_dim = Some(m);
                    m
                }
            };

            validate_vector_slice(&y_plus, m, "finite-diff f(x+h)")?;
            validate_vector_slice(&y_minus, m, "finite-diff f(x-h)")?;

            for i in 0..m {
                let deriv = (y_plus[i] - y_minus[i]) * inv_2h;
                if !deriv.is_finite() {
                    return Err(InspectError::InvalidArgument(
                        "exact_jacobian_from_fd produced non-finite derivative",
                    ));
                }
                jac[i * in_dim + j] = deriv;
            }
        }

        Ok(jac)
    }

    /// Computes exact singular values and spectral diagnostics of a row-major `out_dim × in_dim`
    /// Jacobian using a pure-Rust `f64` cyclic Jacobi eigensolver on the smaller Gram matrix
    /// ($J^T J$ if `in_dim <= out_dim`, else $J J^T$).
    pub fn analyze_exact_matrix(
        jac_row_major: &[f64],
        out_dim: usize,
        in_dim: usize,
    ) -> InspectResult<JacobianSpectrumReport> {
        let total = validate_dims(out_dim, in_dim)?;
        if jac_row_major.len() != total {
            return Err(InspectError::InvalidArgumentDetail(format!(
                "Jacobian slice length {} does not match out_dim({out_dim}) * in_dim({in_dim}) = {total}",
                jac_row_major.len()
            )));
        }

        let mut max_abs = 0.0f64;
        for &v in jac_row_major {
            if !v.is_finite() {
                return Err(InspectError::InvalidArgument(
                    "Jacobian matrix contains non-finite value (NaN or Inf)",
                ));
            }
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }

        let min_dim = in_dim.min(out_dim);
        if max_abs == 0.0 {
            return Ok(build_spectrum_report(
                in_dim,
                out_dim,
                vec![0.0f64; min_dim],
                0.0,
                true,
            ));
        }

        // Scale entries by 1/max_abs before forming the Gram matrix to eliminate overflow/underflow.
        let inv_scale = 1.0 / max_abs;
        let mut fro_sq_scaled = 0.0f64;
        for &v in jac_row_major {
            let s = v * inv_scale;
            fro_sq_scaled += s * s;
        }
        let frobenius_norm = fro_sq_scaled.sqrt() * max_abs;
        let frobenius_norm_sq = frobenius_norm * frobenius_norm;
        if !frobenius_norm_sq.is_finite() {
            return Err(InspectError::InvalidArgument(
                "Jacobian Frobenius norm squared overflowed f64",
            ));
        }

        // Build smaller symmetric Gram matrix G of size min_dim × min_dim.
        let mut gram = vec![0.0f64; min_dim * min_dim];
        if in_dim <= out_dim {
            // G = J_tilde^T * J_tilde (in_dim × in_dim)
            for r in 0..out_dim {
                let row = &jac_row_major[r * in_dim..(r + 1) * in_dim];
                for a in 0..in_dim {
                    let va = row[a] * inv_scale;
                    if va == 0.0 {
                        continue;
                    }
                    let g_row = a * in_dim;
                    for b in a..in_dim {
                        gram[g_row + b] += va * (row[b] * inv_scale);
                    }
                }
            }
        } else {
            // G = J_tilde * J_tilde^T (out_dim × out_dim)
            for a in 0..out_dim {
                let row_a = &jac_row_major[a * in_dim..(a + 1) * in_dim];
                for b in a..out_dim {
                    let row_b = &jac_row_major[b * in_dim..(b + 1) * in_dim];
                    let mut sum = 0.0f64;
                    for (&va, &vb) in row_a.iter().zip(row_b.iter()) {
                        sum += (va * inv_scale) * (vb * inv_scale);
                    }
                    gram[a * out_dim + b] = sum;
                }
            }
        }
        // Symmetrize lower triangle
        for a in 0..min_dim {
            for b in (a + 1)..min_dim {
                gram[b * min_dim + a] = gram[a * min_dim + b];
            }
        }

        let eigs = symmetric_jacobi_eigenvalues(&mut gram, min_dim)?;
        let mut singular_values: Vec<f64> = eigs
            .into_iter()
            .map(|lam| lam.max(0.0).sqrt() * max_abs)
            .collect();
        singular_values.sort_by(|a, b| b.total_cmp(a));

        Ok(build_spectrum_report(
            in_dim,
            out_dim,
            singular_values,
            frobenius_norm_sq,
            true,
        ))
    }

    /// Materializes the exact Jacobian via [`Self::exact_jacobian_from_jvp`] and runs
    /// [`Self::analyze_exact_matrix`].
    pub fn analyze_exact_from_jvp<F>(
        in_dim: usize,
        out_dim: usize,
        jvp_fn: F,
    ) -> InspectResult<JacobianSpectrumReport>
    where
        F: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
    {
        let jac = Self::exact_jacobian_from_jvp(in_dim, out_dim, jvp_fn)?;
        Self::analyze_exact_matrix(&jac, out_dim, in_dim)
    }
}
