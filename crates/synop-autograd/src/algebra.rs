//! Layer 1 Algebra module (depends ONLY on `synop-compute` / `synop-dtype`, zero `geometry`/`analysis` dep):
//! - Finite field `PrimeField` ($\mathbb{F}_p = \mathrm{GF}(p)$) & modular ring `ModRing` ($\mathbb{Z}/n\mathbb{Z}$)
//! - Continuous Lie groups `SO3` (3D rotations, Rodrigues `exp_map`/`log_map`) and `SE3` (3D rigid transforms)

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::NonFiniteError;

fn check_finite(v: f64, op: &'static str, idx: usize) -> ComputeResult<f64> {
    if let Some(kind) = NonFiniteError::classify_f64(v) {
        return Err(ComputeError::NonFinite { op, index: idx, kind });
    }
    Ok(v)
}

fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n % 2 == 0 || n % 3 == 0 {
        return false;
    }
    let mut i = 5u64;
    while i.saturating_mul(i) <= n {
        if n % i == 0 || n % (i + 2) == 0 {
            return false;
        }
        i += 6;
    }
    true
}

fn egcd(a: i128, b: i128) -> (i128, i128, i128) {
    if b == 0 {
        (a, 1, 0)
    } else {
        let (g, x, y) = egcd(b, a % b);
        (g, y, x - (a / b) * y)
    }
}

/// Finite prime field $\mathbb{F}_p = \mathrm{GF}(p)$ for prime modulus $p \ge 2$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrimeField {
    p: u64,
}

impl PrimeField {
    pub fn new(p: u64) -> ComputeResult<Self> {
        if !is_prime_u64(p) {
            return Err(ComputeError::InvalidArgument("PrimeField::new: modulus p must be prime"));
        }
        Ok(Self { p })
    }

    pub const fn modulus(&self) -> u64 {
        self.p
    }

    pub fn elem(&self, a: i64) -> u64 {
        (a as i128).rem_euclid(self.p as i128) as u64
    }

    pub fn add(&self, a: u64, b: u64) -> u64 {
        (((a as u128) + (b as u128)) % (self.p as u128)) as u64
    }

    pub fn sub(&self, a: u64, b: u64) -> u64 {
        let p = self.p as u128;
        (((a as u128) % p + p - ((b as u128) % p)) % p) as u64
    }

    pub fn neg(&self, a: u64) -> u64 {
        let r = a % self.p;
        if r == 0 { 0 } else { self.p - r }
    }

    pub fn mul(&self, a: u64, b: u64) -> u64 {
        (((a as u128) * (b as u128)) % (self.p as u128)) as u64
    }

    pub fn pow(&self, base: u64, mut exp: u64) -> u64 {
        let mut res = 1u64 % self.p;
        let mut b = base % self.p;
        while exp > 0 {
            if exp & 1 == 1 {
                res = self.mul(res, b);
            }
            b = self.mul(b, b);
            exp >>= 1;
        }
        res
    }

    pub fn inv(&self, a: u64) -> ComputeResult<u64> {
        let r = a % self.p;
        if r == 0 {
            return Err(ComputeError::InvalidArgument("PrimeField::inv: 0 has no multiplicative inverse"));
        }
        let (g, x, _) = egcd(r as i128, self.p as i128);
        if g != 1 {
            return Err(ComputeError::InvalidArgument("PrimeField::inv: element not invertible"));
        }
        Ok(x.rem_euclid(self.p as i128) as u64)
    }

    pub fn div(&self, a: u64, b: u64) -> ComputeResult<u64> {
        Ok(self.mul(a, self.inv(b)?))
    }
}

/// Modular ring $\mathbb{Z}/n\mathbb{Z}$ for any $n \ge 2$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModRing {
    n: u64,
}

impl ModRing {
    pub fn new(n: u64) -> ComputeResult<Self> {
        if n < 2 {
            return Err(ComputeError::InvalidArgument("ModRing::new: modulus n must be >= 2"));
        }
        Ok(Self { n })
    }

    pub const fn modulus(&self) -> u64 {
        self.n
    }

    pub fn add(&self, a: u64, b: u64) -> u64 {
        (((a as u128) + (b as u128)) % (self.n as u128)) as u64
    }

    pub fn mul(&self, a: u64, b: u64) -> u64 {
        (((a as u128) * (b as u128)) % (self.n as u128)) as u64
    }

    pub fn try_inv(&self, a: u64) -> Option<u64> {
        let r = a % self.n;
        if r == 0 {
            return None;
        }
        let (g, x, _) = egcd(r as i128, self.n as i128);
        if g == 1 {
            Some(x.rem_euclid(self.n as i128) as u64)
        } else {
            None
        }
    }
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

    /// Exponential map $\exp: \mathfrak{so}(3) \to SO(3)$ via Rodrigues' formula.
    pub fn exp_map(omega: [f64; 3]) -> ComputeResult<Self> {
        for (i, &w) in omega.iter().enumerate() {
            check_finite(w, "SO3::exp_map", i)?;
        }
        let theta2 = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
        let (a, b) = if theta2 < 1e-12 {
            // Taylor expansion around 0: sin(t)/t ≈ 1 - t^2/6, (1-cos(t))/t^2 ≈ 1/2 - t^2/24
            (1.0 - theta2 / 6.0, 0.5 - theta2 / 24.0)
        } else {
            let theta = theta2.sqrt();
            (theta.sin() / theta, (1.0 - theta.cos()) / theta2)
        };
        let (wx, wy, wz) = (omega[0], omega[1], omega[2]);
        // K = hat(omega), K^2 = omega omega^T - theta^2 I
        let k = [0.0, -wz, wy, wz, 0.0, -wx, -wy, wx, 0.0];
        let k2 = [
            -(wy * wy + wz * wz),
            wx * wy,
            wx * wz,
            wx * wy,
            -(wx * wx + wz * wz),
            wy * wz,
            wx * wz,
            wy * wz,
            -(wx * wx + wy * wy),
        ];
        let id = Self::identity().r;
        let mut r = [0.0f64; 9];
        for i in 0..9 {
            r[i] = id[i] + a * k[i] + b * k2[i];
        }
        Ok(Self { r })
    }

    /// Logarithm map $\log: SO(3) \to \mathfrak{so}(3)$ (axis-angle vector $\omega$).
    pub fn log_map(&self) -> [f64; 3] {
        let m = &self.r;
        let tr = m[0] + m[4] + m[8];
        let cos_t = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
        let theta = cos_t.acos();
        let vee = [m[7] - m[5], m[2] - m[6], m[3] - m[1]];
        if theta < 1e-6 {
            let scale = 0.5 + theta * theta / 12.0;
            [vee[0] * scale, vee[1] * scale, vee[2] * scale]
        } else {
            let scale = theta / (2.0 * theta.sin());
            [vee[0] * scale, vee[1] * scale, vee[2] * scale]
        }
    }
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prime_field_and_mod_ring_axioms() {
        let gf = PrimeField::new(17).expect("prime");
        for a in 1..17u64 {
            let inv = gf.inv(a).expect("inv");
            assert_eq!(gf.mul(a, inv), 1);
            // Fermat's Little Theorem: a^(p-1) ≡ 1 (mod p)
            assert_eq!(gf.pow(a, 16), 1);
        }
        assert!(PrimeField::new(15).is_err());

        let z12 = ModRing::new(12).expect("z12");
        assert_eq!(z12.try_inv(5), Some(5)); // 5*5 = 25 ≡ 1 mod 12
        assert_eq!(z12.try_inv(6), None);
    }

    #[test]
    fn so3_and_se3_lie_group_identities() {
        let omega = [0.3, -0.5, 0.7];
        let r = SO3::exp_map(omega).expect("exp");
        assert!(r.is_valid(1e-12));
        let back = r.log_map();
        for i in 0..3 {
            assert!((omega[i] - back[i]).abs() < 1e-10);
        }

        let g = SE3::new(r, [1.0, -2.0, 3.0]).expect("se3");
        let p = [0.5, 1.5, -0.5];
        let gp = g.act(p);
        let back_p = g.inverse().act(gp);
        for i in 0..3 {
            assert!((p[i] - back_p[i]).abs() < 1e-12);
        }
    }
}
