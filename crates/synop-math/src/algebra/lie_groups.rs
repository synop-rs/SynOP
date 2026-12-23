//! Continuous 3D Lie Groups `SO3` ($SO(3)$) and `SE3` ($SE(3) = SO(3) \ltimes \mathbb{R}^3$)
//! with singularity-safe Rodrigues `exp_map` / `log_map` (including $\theta \approx \pi$ branch),
//! skew-symmetric `hat`/`vee`, geodesic distance, and full 6D $SE(3)$ twist `exp_map`/`log_map`.

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::NonFiniteError;

fn check_finite(v: f64, op: &'static str, idx: usize) -> ComputeResult<f64> {
    if let Some(kind) = NonFiniteError::classify_f64(v) {
        return Err(ComputeError::NonFinite { op, index: idx, kind });
    }
    Ok(v)
}

/// 3D Special Orthogonal Lie Group $SO(3)$ (row-major $3 \times 3$ rotation matrix).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SO3 {
    pub r: [f64; 9],
}

impl SO3 {
    pub const fn identity() -> Self {
        Self {
            r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Hat operator $\hat{\omega} = [\omega]_\times \in \mathfrak{so}(3)$.
    pub const fn hat(omega: [f64; 3]) -> [f64; 9] {
        [
            0.0, -omega[2], omega[1],
            omega[2], 0.0, -omega[0],
            -omega[1], omega[0], 0.0,
        ]
    }

    /// Vee operator extracting $\omega \in \mathbb{R}^3$ from skew-symmetric $3 \times 3$ matrix.
    pub const fn vee(m: [f64; 9]) -> [f64; 3] {
        [
            0.5 * (m[7] - m[5]),
            0.5 * (m[2] - m[6]),
            0.5 * (m[3] - m[1]),
        ]
    }

    pub fn from_matrix(r: [f64; 9], tol: f64) -> ComputeResult<Self> {
        for (i, &v) in r.iter().enumerate() {
            check_finite(v, "SO3::from_matrix", i)?;
        }
        let s = Self { r };
        if !s.is_valid(tol) {
            return Err(ComputeError::InvalidArgument(
                "SO3::from_matrix: matrix is not in SO(3) (R^T R != I or det(R) != +1)",
            ));
        }
        Ok(s)
    }

    pub fn det(&self) -> f64 {
        let m = &self.r;
        m[0] * (m[4] * m[8] - m[5] * m[7])
            - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6])
    }

    pub fn is_valid(&self, tol: f64) -> bool {
        if (self.det() - 1.0).abs() > tol {
            return false;
        }
        let rt_r = self.inverse().compose(self);
        let id = Self::identity().r;
        rt_r.r
            .iter()
            .zip(id.iter())
            .all(|(&a, &b)| (a - b).abs() <= tol)
    }

    /// Group composition $R_1 R_2$.
    pub fn compose(&self, other: &Self) -> Self {
        let mut out = [0.0f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                out[i * 3 + j] = self.r[i * 3] * other.r[j]
                    + self.r[i * 3 + 1] * other.r[3 + j]
                    + self.r[i * 3 + 2] * other.r[6 + j];
            }
        }
        Self { r: out }
    }

    /// Group inverse $R^{-1} = R^\top$.
    pub const fn inverse(&self) -> Self {
        let m = &self.r;
        Self {
            r: [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]],
        }
    }

    /// Group action on a 3D vector $R v$.
    pub fn act(&self, v: [f64; 3]) -> [f64; 3] {
        let m = &self.r;
        [
            m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
        ]
    }

    /// Geodesic angle distance $\|\log(R_1^\top R_2)\|_2 \in [0, \pi]$.
    pub fn geodesic_distance(&self, other: &Self) -> f64 {
        let rel = self.inverse().compose(other);
        let w = rel.log_map();
        (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt()
    }

    /// Exponential map $\exp: \mathfrak{so}(3) \to SO(3)$ via Rodrigues' formula.
    pub fn exp_map(omega: [f64; 3]) -> ComputeResult<Self> {
        for (i, &w) in omega.iter().enumerate() {
            check_finite(w, "SO3::exp_map", i)?;
        }
        let theta2 = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
        let (a, b) = if theta2 < 1e-12 {
            (1.0 - theta2 / 6.0, 0.5 - theta2 / 24.0)
        } else {
            let theta = theta2.sqrt();
            (theta.sin() / theta, (1.0 - theta.cos()) / theta2)
        };
        let (wx, wy, wz) = (omega[0], omega[1], omega[2]);
        let k = Self::hat(omega);
        let k2 = [
            -(wy * wy + wz * wz), wx * wy, wx * wz,
            wx * wy, -(wx * wx + wz * wz), wy * wz,
            wx * wz, wy * wz, -(wx * wx + wy * wy),
        ];
        let id = Self::identity().r;
        let mut r = [0.0f64; 9];
        for i in 0..9 {
            r[i] = id[i] + a * k[i] + b * k2[i];
        }
        Ok(Self { r })
    }

    /// Singularity-safe logarithm map $\log: SO(3) \to \mathfrak{so}(3)$, handling both
    /// $\theta \to 0$ (Taylor expansion) and $\theta \to \pi$ (eigenvector of $(R + I)/2$).
    pub fn log_map(&self) -> [f64; 3] {
        let m = &self.r;
        let tr = m[0] + m[4] + m[8];
        let cos_t = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
        let theta = cos_t.acos();
        let vee = [m[7] - m[5], m[2] - m[6], m[3] - m[1]];
        if theta < 1e-6 {
            let scale = 0.5 + theta * theta / 12.0;
            [vee[0] * scale, vee[1] * scale, vee[2] * scale]
        } else if core::f64::consts::PI - theta < 1e-4 {
            // Near theta = pi: R ≈ 2 u u^T - I => (R + I)/2 ≈ u u^T.
            let diag = [(m[0] + 1.0) * 0.5, (m[4] + 1.0) * 0.5, (m[8] + 1.0) * 0.5];
            let axis = if diag[0] >= diag[1] && diag[0] >= diag[2] {
                let ux = diag[0].max(0.0).sqrt();
                let inv = if ux > 1e-12 { 0.5 / ux } else { 0.0 };
                [ux, (m[1] + m[3]) * 0.5 * inv, (m[2] + m[6]) * 0.5 * inv]
            } else if diag[1] >= diag[2] {
                let uy = diag[1].max(0.0).sqrt();
                let inv = if uy > 1e-12 { 0.5 / uy } else { 0.0 };
                [(m[1] + m[3]) * 0.5 * inv, uy, (m[5] + m[7]) * 0.5 * inv]
            } else {
                let uz = diag[2].max(0.0).sqrt();
                let inv = if uz > 1e-12 { 0.5 / uz } else { 0.0 };
                [(m[2] + m[6]) * 0.5 * inv, (m[5] + m[7]) * 0.5 * inv, uz]
            };
            let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt().max(1e-15);
            [axis[0] / norm * theta, axis[1] / norm * theta, axis[2] / norm * theta]
        } else {
            let scale = theta / (2.0 * theta.sin());
            [vee[0] * scale, vee[1] * scale, vee[2] * scale]
        }
    }
}

/// Left Jacobian $V(\omega)$ of $SO(3)$ used in exact $SE(3)$ exponential map.
fn left_jacobian_so3(omega: [f64; 3]) -> [f64; 9] {
    let theta2 = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
    let (c1, c2) = if theta2 < 1e-12 {
        (0.5 - theta2 / 24.0, 1.0 / 6.0 - theta2 / 120.0)
    } else {
        let theta = theta2.sqrt();
        ((1.0 - theta.cos()) / theta2, (theta - theta.sin()) / (theta2 * theta))
    };
    let (wx, wy, wz) = (omega[0], omega[1], omega[2]);
    let k = SO3::hat(omega);
    let k2 = [
        -(wy * wy + wz * wz), wx * wy, wx * wz,
        wx * wy, -(wx * wx + wz * wz), wy * wz,
        wx * wz, wy * wz, -(wx * wx + wy * wy),
    ];
    let id = SO3::identity().r;
    let mut v = [0.0f64; 9];
    for i in 0..9 {
        v[i] = id[i] + c1 * k[i] + c2 * k2[i];
    }
    v
}

/// Inverse left Jacobian $V(\omega)^{-1}$ of $SO(3)$ used in exact $SE(3)$ logarithm map.
fn left_jacobian_inv_so3(omega: [f64; 3]) -> [f64; 9] {
    let theta2 = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
    let c2 = if theta2 < 1e-10 {
        1.0 / 12.0 + theta2 / 720.0
    } else {
        let theta = theta2.sqrt();
        let half = 0.5 * theta;
        (1.0 - half / half.tan()) / theta2
    };
    let (wx, wy, wz) = (omega[0], omega[1], omega[2]);
    let k = SO3::hat(omega);
    let k2 = [
        -(wy * wy + wz * wz), wx * wy, wx * wz,
        wx * wy, -(wx * wx + wz * wz), wy * wz,
        wx * wz, wy * wz, -(wx * wx + wy * wy),
    ];
    let id = SO3::identity().r;
    let mut vinv = [0.0f64; 9];
    for i in 0..9 {
        vinv[i] = id[i] - 0.5 * k[i] + c2 * k2[i];
    }
    vinv
}

fn mat3_mul_vec3(m: [f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// 3D Special Euclidean Lie Group $SE(3) = SO(3) \ltimes \mathbb{R}^3$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SE3 {
    pub rot: SO3,
    pub trans: [f64; 3],
}

impl SE3 {
    pub const fn identity() -> Self {
        Self {
            rot: SO3::identity(),
            trans: [0.0, 0.0, 0.0],
        }
    }

    pub fn new(rot: SO3, trans: [f64; 3]) -> ComputeResult<Self> {
        for (i, &t) in trans.iter().enumerate() {
            check_finite(t, "SE3::new", i)?;
        }
        Ok(Self { rot, trans })
    }

    pub fn compose(&self, other: &Self) -> Self {
        let rt = self.rot.act(other.trans);
        Self {
            rot: self.rot.compose(&other.rot),
            trans: [
                self.trans[0] + rt[0],
                self.trans[1] + rt[1],
                self.trans[2] + rt[2],
            ],
        }
    }

    pub fn inverse(&self) -> Self {
        let r_inv = self.rot.inverse();
        let neg_t = r_inv.act([-self.trans[0], -self.trans[1], -self.trans[2]]);
        Self {
            rot: r_inv,
            trans: neg_t,
        }
    }

    pub fn act(&self, p: [f64; 3]) -> [f64; 3] {
        let rp = self.rot.act(p);
        [
            rp[0] + self.trans[0],
            rp[1] + self.trans[1],
            rp[2] + self.trans[2],
        ]
    }

    /// Exact exponential map $\exp: \mathfrak{se}(3) \to SE(3)$ for 6D twist `[omega(3), rho(3)]`.
    pub fn exp_map(twist: [f64; 6]) -> ComputeResult<Self> {
        for (i, &v) in twist.iter().enumerate() {
            check_finite(v, "SE3::exp_map", i)?;
        }
        let omega = [twist[0], twist[1], twist[2]];
        let rho = [twist[3], twist[4], twist[5]];
        let rot = SO3::exp_map(omega)?;
        let trans = mat3_mul_vec3(left_jacobian_so3(omega), rho);
        Ok(Self { rot, trans })
    }

    /// Exact logarithm map $\log: SE(3) \to \mathfrak{se}(3)$ returning `[omega(3), rho(3)]`.
    pub fn log_map(&self) -> [f64; 6] {
        let omega = self.rot.log_map();
        let rho = mat3_mul_vec3(left_jacobian_inv_so3(omega), self.trans);
        [omega[0], omega[1], omega[2], rho[0], rho[1], rho[2]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn so3_and_se3_lie_group_identities_including_pi_and_6d_twist() {
        let omega = [0.3, -0.5, 0.7];
        let r = SO3::exp_map(omega).expect("exp");
        assert!(r.is_valid(1e-12));
        let back = r.log_map();
        for i in 0..3 {
            assert!((omega[i] - back[i]).abs() < 1e-10);
        }

        // Exact pi-radian rotation around z-axis
        let r_pi = SO3::exp_map([0.0, 0.0, core::f64::consts::PI]).expect("pi rot");
        assert!(r_pi.is_valid(1e-12));
        let w_pi = r_pi.log_map();
        assert!((w_pi[2].abs() - core::f64::consts::PI).abs() < 1e-8);
        let r_pi_back = SO3::exp_map(w_pi).unwrap();
        assert!(r_pi.geodesic_distance(&r_pi_back) < 1e-8);

        // SE(3) 6D twist exp/log roundtrip
        let twist = [0.25, -0.4, 0.6, 1.5, -0.75, 2.25];
        let g = SE3::exp_map(twist).expect("se3 exp");
        let twist_back = g.log_map();
        for i in 0..6 {
            assert!((twist[i] - twist_back[i]).abs() < 1e-10, "twist[{i}] mismatch");
        }
        let p = [0.5, 1.5, -0.5];
        let back_p = g.inverse().act(g.act(p));
        for i in 0..3 {
            assert!((p[i] - back_p[i]).abs() < 1e-12);
        }
    }
}
