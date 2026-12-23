//! Exact high-precision `f64` linear algebra decompositions (`#![forbid(unsafe_code)]`, zero deps):
//! - Cholesky factorization $A = L L^\top$ for symmetric positive-definite matrices
//! - Partial-pivoting LU linear solver $A x = b$ & exact determinant $\det(A)$
//! - Householder QR factorization $A = Q R$ ($m \ge n$, orthogonal $Q^\top Q = I$)
//! - Jacobi symmetric eigendecomposition $A = Q \Lambda Q^\top$ (sorted eigenvalues + eigenvectors)

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::NonFiniteError;

fn check_finite_slice(xs: &[f64], op: &'static str) -> ComputeResult<()> {
    for (i, &v) in xs.iter().enumerate() {
        if let Some(kind) = NonFiniteError::classify_f64(v) {
            return Err(ComputeError::NonFinite { op, index: i, kind });
        }
    }
    Ok(())
}

/// Cholesky decomposition $A = L L^\top$ for an $n \times n$ row-major SPD matrix.
/// Returns lower-triangular $L$ (row-major $n \times n$).
pub fn cholesky_decomp(a: &[f64], n: usize) -> ComputeResult<Vec<f64>> {
    if n == 0 || a.len() != n * n {
        return Err(ComputeError::InvalidArgument(
            "cholesky_decomp: expected non-empty n x n matrix",
        ));
    }
    check_finite_slice(a, "cholesky_decomp")?;
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "cholesky_decomp: matrix is not positive definite",
                    ));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Partial-pivoting Gaussian elimination solving $A x = b$ ($n \times n$) and returning `(x, det(A))`.
pub fn lu_solve_and_det(a: &[f64], b: &[f64], n: usize) -> ComputeResult<(Vec<f64>, f64)> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return Err(ComputeError::InvalidArgument(
            "lu_solve_and_det: invalid matrix/vector dimensions",
        ));
    }
    check_finite_slice(a, "lu_solve_and_det")?;
    check_finite_slice(b, "lu_solve_and_det")?;

    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();
    let mut det_sign = 1.0_f64;

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = mat[col * n + col].abs();
        for r in (col + 1)..n {
            let v = mat[r * n + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs < 1e-14 {
            return Err(ComputeError::InvalidArgument(
                "lu_solve_and_det: singular or near-singular matrix",
            ));
        }
        if pivot_row != col {
            for c in 0..n {
                mat.swap(col * n + c, pivot_row * n + c);
            }
            rhs.swap(col, pivot_row);
            det_sign = -det_sign;
        }
        let piv = mat[col * n + col];
        for r in (col + 1)..n {
            let factor = mat[r * n + col] / piv;
            mat[r * n + col] = 0.0;
            for c in (col + 1)..n {
                mat[r * n + c] -= factor * mat[col * n + c];
            }
            rhs[r] -= factor * rhs[col];
        }
    }

    let mut det = det_sign;
    for i in 0..n {
        det *= mat[i * n + i];
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut acc = rhs[i];
        for j in (i + 1)..n {
            acc -= mat[i * n + j] * x[j];
        }
        x[i] = acc / mat[i * n + i];
    }
    Ok((x, det))
}

/// Reduced Householder QR factorization $A = Q R$ ($Q: m \times n$ orthonormal columns, $R: n \times n$ upper triangular).
#[derive(Clone, Debug)]
pub struct QrDecomp {
    pub q: Vec<f64>,
    pub r: Vec<f64>,
    pub m: usize,
    pub n: usize,
}

/// Computes reduced Householder QR decomposition $A = Q R$ for an $m \times n$ ($m \ge n$) matrix.
pub fn householder_qr(a: &[f64], m: usize, n: usize) -> ComputeResult<QrDecomp> {
    if m == 0 || n == 0 || m < n || a.len() != m * n {
        return Err(ComputeError::InvalidArgument(
            "householder_qr: expected m >= n >= 1 with a.len() == m * n",
        ));
    }
    check_finite_slice(a, "householder_qr")?;

    let mut r_full = a.to_vec();
    let mut q_full = vec![0.0_f64; m * m];
    for i in 0..m {
        q_full[i * m + i] = 1.0;
    }

    for k in 0..n {
        let mut norm_sq = 0.0_f64;
        for i in k..m {
            let v = r_full[i * n + k];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-15 {
            continue;
        }
        let x0 = r_full[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let mut v = vec![0.0_f64; m - k];
        v[0] = x0 - alpha;
        for i in (k + 1)..m {
            v[i - k] = r_full[i * n + k];
        }
        let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        if v_norm_sq < 1e-30 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply H = I - beta v v^T to R[k..m, k..n] from the left
        for col in k..n {
            let mut dot = 0.0_f64;
            for i in 0..(m - k) {
                dot += v[i] * r_full[(k + i) * n + col];
            }
            for i in 0..(m - k) {
                r_full[(k + i) * n + col] -= beta * dot * v[i];
            }
        }
        // Accumulate Q <- Q H (apply from the right to Q[:, k..m])
        for row in 0..m {
            let mut dot = 0.0_f64;
            for i in 0..(m - k) {
                dot += q_full[row * m + (k + i)] * v[i];
            }
            for i in 0..(m - k) {
                q_full[row * m + (k + i)] -= beta * dot * v[i];
            }
        }
    }

    let mut q = vec![0.0_f64; m * n];
    for row in 0..m {
        for col in 0..n {
            q[row * n + col] = q_full[row * m + col];
        }
    }
    let mut r = vec![0.0_f64; n * n];
    for row in 0..n {
        for col in row..n {
            r[row * n + col] = r_full[row * n + col];
        }
    }
    Ok(QrDecomp { q, r, m, n })
}

/// Eigendecomposition $A = Q \Lambda Q^\top$ of a real symmetric $n \times n$ matrix.
#[derive(Clone, Debug)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in descending order.
    pub eigenvalues: Vec<f64>,
    /// Row-major $n \times n$ orthogonal matrix whose columns are the unit eigenvectors.
    pub eigenvectors: Vec<f64>,
    pub n: usize,
}

/// Cyclic Jacobi eigensolver for real symmetric $n \times n$ matrices ($A = Q \Lambda Q^\top$).
pub fn jacobi_symmetric_eigen(
    a: &[f64],
    n: usize,
    tol: f64,
    max_sweeps: usize,
) -> ComputeResult<SymmetricEigen> {
    if n == 0 || a.len() != n * n {
        return Err(ComputeError::InvalidArgument(
            "jacobi_symmetric_eigen: expected non-empty n x n matrix",
        ));
    }
    check_finite_slice(a, "jacobi_symmetric_eigen")?;
    for i in 0..n {
        for j in (i + 1)..n {
            if (a[i * n + j] - a[j * n + i]).abs() > 1e-7 {
                return Err(ComputeError::InvalidArgument(
                    "jacobi_symmetric_eigen: matrix must be symmetric",
                ));
            }
        }
    }

    let mut d = a.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _ in 0..max_sweeps.max(1) {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() <= tol {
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

                for k in 0..n {
                    if k != p && k != q {
                        let dkp = d[k * n + p];
                        let dkq = d[k * n + q];
                        let new_kp = c * dkp - s * dkq;
                        let new_kq = s * dkp + c * dkq;
                        d[k * n + p] = new_kp;
                        d[p * n + k] = new_kp;
                        d[k * n + q] = new_kq;
                        d[q * n + k] = new_kq;
                    }
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j * n + j].total_cmp(&d[i * n + i]));
    let eigenvalues: Vec<f64> = order.iter().map(|&i| d[i * n + i]).collect();
    let mut eigenvectors = vec![0.0_f64; n * n];
    for row in 0..n {
        for (new_col, &old_col) in order.iter().enumerate() {
            eigenvectors[row * n + new_col] = v[row * n + old_col];
        }
    }

    Ok(SymmetricEigen {
        eigenvalues,
        eigenvectors,
        n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_linear_algebra_cholesky_lu_qr_and_jacobi_eigen() {
        // 1. Cholesky on 2x2 SPD [[4, 2], [2, 3]] => L = [[2, 0], [1, sqrt(2)]]
        let spd = [4.0, 2.0, 2.0, 3.0];
        let l = cholesky_decomp(&spd, 2).unwrap();
        assert!((l[0] - 2.0).abs() < 1e-12);
        assert!((l[2] - 1.0).abs() < 1e-12);
        assert!((l[3] - 2.0_f64.sqrt()).abs() < 1e-12);

        // 2. LU solve & det: [[4, 2], [2, 3]] x = [8, 7] => x = [1.25, 1.5], det = 8
        let (x, det) = lu_solve_and_det(&spd, &[8.0, 7.0], 2).unwrap();
        assert!((x[0] - 1.25).abs() < 1e-12 && (x[1] - 1.5).abs() < 1e-12);
        assert!((det - 8.0).abs() < 1e-12);

        // 3. Householder QR on 3x2 matrix: Q^T Q = I and Q R = A
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0];
        let qr = householder_qr(&a, 3, 2).unwrap();
        for i in 0..3 {
            for j in 0..2 {
                let prod = qr.q[i * 2] * qr.r[j] + qr.q[i * 2 + 1] * qr.r[2 + j];
                assert!((prod - a[i * 2 + j]).abs() < 1e-12);
            }
        }
        // Orthonormality Q^T Q = I_2
        for c1 in 0..2 {
            for c2 in 0..2 {
                let dot: f64 = (0..3).map(|r| qr.q[r * 2 + c1] * qr.q[r * 2 + c2]).sum();
                let exp = if c1 == c2 { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-12);
            }
        }

        // 4. Jacobi eigendecomposition on [[4, 2], [2, 3]] => trace=7, det=8
        let eig = jacobi_symmetric_eigen(&spd, 2, 1e-13, 50).unwrap();
        assert!((eig.eigenvalues[0] + eig.eigenvalues[1] - 7.0).abs() < 1e-11);
        assert!((eig.eigenvalues[0] * eig.eigenvalues[1] - 8.0).abs() < 1e-11);
    }
}
