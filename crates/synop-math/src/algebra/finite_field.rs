//! Discrete algebraic structures: Finite prime field `PrimeField` ($\mathbb{F}_p$),
//! modular ring `ModRing` ($\mathbb{Z}/n\mathbb{Z}$), Horner polynomial evaluation, and
//! exact Chinese Remainder Theorem (`chinese_remainder_theorem`).

use synop_compute::{ComputeError, ComputeResult};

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

pub(crate) fn egcd(a: i128, b: i128) -> (i128, i128, i128) {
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
            return Err(ComputeError::InvalidArgument(
                "PrimeField::new: modulus p must be prime",
            ));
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
            return Err(ComputeError::InvalidArgument(
                "PrimeField::inv: 0 has no multiplicative inverse",
            ));
        }
        let (g, x, _) = egcd(r as i128, self.p as i128);
        if g != 1 {
            return Err(ComputeError::InvalidArgument(
                "PrimeField::inv: element not invertible",
            ));
        }
        Ok(x.rem_euclid(self.p as i128) as u64)
    }

    pub fn div(&self, a: u64, b: u64) -> ComputeResult<u64> {
        Ok(self.mul(a, self.inv(b)?))
    }

    /// Evaluates polynomial $c_0 + c_1 x + \dots + c_d x^d \pmod p$ via Horner's method.
    pub fn eval_poly(&self, coeffs: &[u64], x: u64) -> u64 {
        let mut acc = 0u64;
        for &c in coeffs.iter().rev() {
            acc = self.add(self.mul(acc, x), c);
        }
        acc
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
            return Err(ComputeError::InvalidArgument(
                "ModRing::new: modulus n must be >= 2",
            ));
        }
        Ok(Self { n })
    }

    pub const fn modulus(&self) -> u64 {
        self.n
    }

    pub fn add(&self, a: u64, b: u64) -> u64 {
        (((a as u128) + (b as u128)) % (self.n as u128)) as u64
    }

    pub fn sub(&self, a: u64, b: u64) -> u64 {
        let m = self.n as u128;
        (((a as u128) % m + m - ((b as u128) % m)) % m) as u64
    }

    pub fn neg(&self, a: u64) -> u64 {
        let r = a % self.n;
        if r == 0 { 0 } else { self.n - r }
    }

    pub fn mul(&self, a: u64, b: u64) -> u64 {
        (((a as u128) * (b as u128)) % (self.n as u128)) as u64
    }

    pub fn pow(&self, base: u64, mut exp: u64) -> u64 {
        let mut res = 1u64 % self.n;
        let mut b = base % self.n;
        while exp > 0 {
            if exp & 1 == 1 {
                res = self.mul(res, b);
            }
            b = self.mul(b, b);
            exp >>= 1;
        }
        res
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

/// Solves a system of congruences $x \equiv r_i \pmod{m_i}$ via the generalized Chinese Remainder
/// Theorem, returning `(x, lcm_modulus)` or an error if the congruences are inconsistent.
pub fn chinese_remainder_theorem(congruences: &[(u64, u64)]) -> ComputeResult<(u64, u64)> {
    if congruences.is_empty() {
        return Err(ComputeError::InvalidArgument(
            "chinese_remainder_theorem: congruence list must be non-empty",
        ));
    }
    let mut r = (congruences[0].0 as i128).rem_euclid(congruences[0].1 as i128);
    let mut m = congruences[0].1 as i128;
    if m < 1 {
        return Err(ComputeError::InvalidArgument(
            "chinese_remainder_theorem: modulus must be >= 1",
        ));
    }
    for &(ri_u, mi_u) in &congruences[1..] {
        if mi_u < 1 {
            return Err(ComputeError::InvalidArgument(
                "chinese_remainder_theorem: modulus must be >= 1",
            ));
        }
        let ri = (ri_u as i128).rem_euclid(mi_u as i128);
        let mi = mi_u as i128;
        let (g, p, _q) = egcd(m, mi);
        let diff = ri - r;
        if diff % g != 0 {
            return Err(ComputeError::InvalidArgument(
                "chinese_remainder_theorem: inconsistent congruence system",
            ));
        }
        let lcm = (m / g).checked_mul(mi).ok_or(ComputeError::InvalidArgument(
            "chinese_remainder_theorem: modulus overflow",
        ))?;
        let step = ((diff / g) * p).rem_euclid(mi / g);
        r = (r + m * step).rem_euclid(lcm);
        m = lcm;
    }
    if m > u64::MAX as i128 {
        return Err(ComputeError::InvalidArgument(
            "chinese_remainder_theorem: combined modulus exceeds u64::MAX",
        ));
    }
    Ok((r as u64, m as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prime_field_mod_ring_and_crt_axioms() {
        let gf = PrimeField::new(17).expect("prime");
        for a in 1..17u64 {
            let inv = gf.inv(a).expect("inv");
            assert_eq!(gf.mul(a, inv), 1);
            assert_eq!(gf.pow(a, 16), 1);
        }
        assert!(PrimeField::new(15).is_err());
        // p(x) = 2 + 3x + 5x^2 at x=4 mod 17 => 2 + 12 + 80 = 94 ≡ 9 (mod 17)
        assert_eq!(gf.eval_poly(&[2, 3, 5], 4), 9);

        let z12 = ModRing::new(12).expect("z12");
        assert_eq!(z12.try_inv(5), Some(5));
        assert_eq!(z12.try_inv(6), None);
        assert_eq!(z12.sub(3, 7), 8);

        // x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7) => x = 23 (mod 105)
        let (x, lcm) = chinese_remainder_theorem(&[(2, 3), (3, 5), (2, 7)]).unwrap();
        assert_eq!((x, lcm), (23, 105));
        // Inconsistent: x ≡ 0 (mod 2), x ≡ 1 (mod 4)
        assert!(chinese_remainder_theorem(&[(0, 2), (1, 4)]).is_err());
    }
}
