//! Mathematical sets/domains on $\mathbb{R}^d$ and conflict-free parameter space contracts (`SpaceSpec`).

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::PhiloxRng;

use crate::geometry::manifolds::{Manifold, project_simplex_duchi};

use super::{check_finite_f64, check_finite_slice_f64};

/// Gamma(n/2 + 1) for closed-form n-ball volume.
fn gamma_half_int(n: usize) -> f64 {
    if n % 2 == 0 {
        let k = n / 2;
        let mut fact = 1.0f64;
        for i in 2..=k {
            fact *= i as f64;
        }
        fact
    } else {
        let k = n.div_ceil(2);
        let mut prod = core::f64::consts::PI.sqrt();
        for i in 0..k {
            prod *= (i as f64) + 0.5;
        }
        prod
    }
}

/// Mathematical set / domain on $\mathbb{R}^d$.
#[derive(Clone, Debug, PartialEq)]
pub enum Domain {
    /// Closed 1D interval `[low, high]`.
    Interval { low: f64, high: f64 },
    /// Axis-aligned $d$-dimensional hyperrectangle $\prod_i [\text{low}_i, \text{high}_i]$.
    Box { low: Vec<f64>, high: Vec<f64> },
    /// Closed Euclidean $L_2$ ball $\{x : \|x - c\|_2 \le r\}$.
    Ball { center: Vec<f64>, radius: f64 },
    /// Probability simplex $\Delta^{d-1} = \{x \ge 0, \sum x_i = 1\}$.
    Simplex { dim: usize },
    /// Strictly positive orthant $\mathbb{R}_{>0}^d$.
    PositiveCone { dim: usize },
}

impl Domain {
    pub fn interval(low: f64, high: f64) -> ComputeResult<Self> {
        check_finite_f64(low, "Domain::interval", 0)?;
        check_finite_f64(high, "Domain::interval", 1)?;
        if low > high {
            return Err(ComputeError::InvalidArgument(
                "Domain::interval: low must be <= high",
            ));
        }
        Ok(Self::Interval { low, high })
    }

    pub fn box_domain(low: Vec<f64>, high: Vec<f64>) -> ComputeResult<Self> {
        if low.is_empty() || low.len() != high.len() {
            return Err(ComputeError::InvalidArgument(
                "Domain::box_domain: non-empty matching low/high required",
            ));
        }
        check_finite_slice_f64(&low, "Domain::box_domain")?;
        check_finite_slice_f64(&high, "Domain::box_domain")?;
        for (&l, &h) in low.iter().zip(high.iter()) {
            if l > h {
                return Err(ComputeError::InvalidArgument(
                    "Domain::box_domain: low[i] must be <= high[i]",
                ));
            }
        }
        Ok(Self::Box { low, high })
    }

    pub fn ball(center: Vec<f64>, radius: f64) -> ComputeResult<Self> {
        if center.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Domain::ball: center must be non-empty",
            ));
        }
        check_finite_slice_f64(&center, "Domain::ball")?;
        check_finite_f64(radius, "Domain::ball", 0)?;
        if radius < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "Domain::ball: radius must be >= 0",
            ));
        }
        Ok(Self::Ball { center, radius })
    }

    pub fn simplex(dim: usize) -> ComputeResult<Self> {
        if dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "Domain::simplex: dim must be >= 1",
            ));
        }
        Ok(Self::Simplex { dim })
    }

    pub fn positive_cone(dim: usize) -> ComputeResult<Self> {
        if dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "Domain::positive_cone: dim must be >= 1",
            ));
        }
        Ok(Self::PositiveCone { dim })
    }

    pub fn dim(&self) -> usize {
        match self {
            Self::Interval { .. } => 1,
            Self::Box { low, .. } => low.len(),
            Self::Ball { center, .. } => center.len(),
            Self::Simplex { dim } | Self::PositiveCone { dim } => *dim,
        }
    }

    /// Checks whether `x` belongs to this set within tolerance `tol >= 0`.
    pub fn contains(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        check_finite_slice_f64(x, "Domain::contains")?;
        check_finite_f64(tol, "Domain::contains", 0)?;
        if x.len() != self.dim() {
            return Err(ComputeError::InvalidArgument(
                "Domain::contains: dimension mismatch",
            ));
        }
        let ok = match self {
            Self::Interval { low, high } => x[0] >= *low - tol && x[0] <= *high + tol,
            Self::Box { low, high } => x
                .iter()
                .zip(low.iter().zip(high.iter()))
                .all(|(&v, (&l, &h))| v >= l - tol && v <= h + tol),
            Self::Ball { center, radius } => {
                let d2: f64 = x
                    .iter()
                    .zip(center.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum();
                d2.sqrt() <= *radius + tol
            }
            Self::Simplex { .. } => {
                let non_neg = x.iter().all(|&v| v >= -tol);
                let sum: f64 = x.iter().sum();
                non_neg && (sum - 1.0).abs() <= tol
            }
            Self::PositiveCone { .. } => x.iter().all(|&v| v > -tol),
        };
        Ok(ok)
    }

    /// Projects `x` onto the nearest point in this domain.
    pub fn project(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice_f64(x, "Domain::project")?;
        if x.len() != self.dim() {
            return Err(ComputeError::InvalidArgument(
                "Domain::project: dimension mismatch",
            ));
        }
        match self {
            Self::Interval { low, high } => Ok(vec![x[0].clamp(*low, *high)]),
            Self::Box { low, high } => Ok(x
                .iter()
                .zip(low.iter().zip(high.iter()))
                .map(|(&v, (&l, &h))| v.clamp(l, h))
                .collect()),
            Self::Ball { center, radius } => {
                let diff: Vec<f64> = x.iter().zip(center.iter()).map(|(&a, &b)| a - b).collect();
                let dist = diff.iter().map(|&d| d * d).sum::<f64>().sqrt();
                if dist <= *radius || dist == 0.0 {
                    Ok(x.to_vec())
                } else {
                    let scale = *radius / dist;
                    Ok(center
                        .iter()
                        .zip(diff.iter())
                        .map(|(&c, &d)| c + d * scale)
                        .collect())
                }
            }
            Self::Simplex { .. } => project_simplex_duchi(x),
            Self::PositiveCone { .. } => Ok(x.iter().map(|&v| v.max(1e-12)).collect()),
        }
    }

    /// Returns the Lebesgue measure (volume) of bounded domains, or `None` for unbounded cones.
    pub fn measure(&self) -> Option<f64> {
        match self {
            Self::Interval { low, high } => Some(high - low),
            Self::Box { low, high } => {
                let mut vol = 1.0f64;
                for (&l, &h) in low.iter().zip(high.iter()) {
                    vol *= h - l;
                }
                Some(vol)
            }
            Self::Ball { center, radius } => {
                let d = center.len();
                let pi_pow = core::f64::consts::PI.powf((d as f64) * 0.5);
                let r_pow = radius.powi(d as i32);
                Some(pi_pow * r_pow / gamma_half_int(d))
            }
            Self::Simplex { dim } => {
                let mut fact = 1.0f64;
                for i in 2..*dim {
                    fact *= i as f64;
                }
                Some((*dim as f64).sqrt() / fact)
            }
            Self::PositiveCone { .. } => None,
        }
    }

    /// Deterministically draws a uniform sample from bounded domains using [`PhiloxRng`].
    pub fn sample_uniform(&self, rng: &mut PhiloxRng) -> ComputeResult<Vec<f64>> {
        match self {
            Self::Interval { low, high } => {
                let u = rng.next_open01_f64();
                Ok(vec![low + u * (high - low)])
            }
            Self::Box { low, high } => Ok(low
                .iter()
                .zip(high.iter())
                .map(|(&l, &h)| l + rng.next_open01_f64() * (h - l))
                .collect()),
            Self::Ball { center, radius } => {
                let d = center.len();
                let mut dir = Vec::with_capacity(d);
                for _ in 0..d {
                    let u1 = rng.next_open01_f64();
                    let u2 = rng.next_open01_f64();
                    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos();
                    dir.push(z);
                }
                let nrm = dir.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
                let r = radius * rng.next_open01_f64().powf(1.0 / (d as f64));
                Ok(center
                    .iter()
                    .zip(dir.iter())
                    .map(|(&c, &v)| c + r * (v / nrm))
                    .collect())
            }
            Self::Simplex { dim } => {
                let mut exps = Vec::with_capacity(*dim);
                let mut sum = 0.0f64;
                for _ in 0..*dim {
                    let e = -rng.next_open01_f64().ln();
                    sum += e;
                    exps.push(e);
                }
                Ok(exps.into_iter().map(|e| e / sum).collect())
            }
            Self::PositiveCone { .. } => Err(ComputeError::InvalidArgument(
                "Domain::sample_uniform: unbounded PositiveCone has no uniform measure",
            )),
        }
    }
}

/// Conflict-free mathematical space contract attached to a `Parameter`:
/// - `Free`: unconstrained Euclidean parameter
/// - `Projected(Domain)`: Euclidean update followed by exact `Domain::project`
/// - `Intrinsic(Manifold)`: Riemannian `tangent_project` + `retract` directly on the manifold
#[derive(Clone, Debug, PartialEq)]
pub enum SpaceSpec {
    Free,
    Projected(Domain),
    Intrinsic(Manifold),
}

impl SpaceSpec {
    /// Checks whether `x` satisfies this parameter's space contract within `tol`.
    pub fn contains(&self, x: &[f64], tol: f64) -> ComputeResult<bool> {
        check_finite_slice_f64(x, "SpaceSpec::contains")?;
        match self {
            Self::Free => Ok(true),
            Self::Projected(domain) => domain.contains(x, tol),
            Self::Intrinsic(manifold) => manifold.contains(x, tol),
        }
    }

    /// Executes a space-aware parameter update respecting the declared contract.
    pub fn apply_step(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>> {
        check_finite_f64(lr, "SpaceSpec::apply_step", 0)?;
        match self {
            Self::Free => Ok(x
                .iter()
                .zip(euclid_grad.iter())
                .map(|(&xi, &gi)| xi - lr * gi)
                .collect()),
            Self::Projected(domain) => {
                let moved: Vec<f64> = x
                    .iter()
                    .zip(euclid_grad.iter())
                    .map(|(&xi, &gi)| xi - lr * gi)
                    .collect();
                domain.project(&moved)
            }
            Self::Intrinsic(manifold) => manifold.riemannian_step(x, euclid_grad, lr),
        }
    }
}

#[cfg(test)]
mod tests {
    use synop_dtype::{PhiloxRng, RngDomain};

    use super::*;
    use crate::analysis::norms::{NormKind, vector_norm};

    #[test]
    fn domains_contains_project_measure_and_sample() {
        let simplex = Domain::simplex(3).expect("simplex");
        let p = simplex.project(&[2.0, 1.0, -1.0]).expect("proj");
        assert!(simplex.contains(&p, 1e-9).expect("contains"));

        let ball = Domain::ball(vec![0.0, 0.0], 2.0).expect("ball");
        let vol = ball.measure().expect("area");
        assert!((vol - 4.0 * core::f64::consts::PI).abs() < 1e-10);
        let bp = ball.project(&[3.0, 4.0]).expect("ball proj");
        assert!((bp[0] - 1.2).abs() < 1e-10 && (bp[1] - 1.6).abs() < 1e-10);

        let mut rng = PhiloxRng::from_seed(42, RngDomain::DATA_SHUFFLE);
        for _ in 0..8 {
            let s = simplex.sample_uniform(&mut rng).expect("sample");
            assert!(simplex.contains(&s, 1e-9).expect("in simplex"));
        }
    }

    #[test]
    fn manifolds_sphere_simplex_birkhoff_stay_on_manifold() {
        let sphere = Manifold::Sphere;
        let x = sphere.project(&[3.0, 4.0]).expect("unit");
        let next = sphere.riemannian_step(&x, &[0.5, -0.2], 0.1).expect("step");
        let nrm = vector_norm(&next, NormKind::L2).expect("norm");
        assert!((nrm - 1.0).abs() < 1e-12);
        let dist = sphere.geodesic_dist(&[1.0, 0.0], &[0.0, 1.0]).expect("dist");
        assert!((dist - core::f64::consts::FRAC_PI_2).abs() < 1e-12);

        let birk = Manifold::Birkhoff { n: 2, sinkhorn_iters: 25 };
        let b = birk.project(&[2.0, 1.0, 1.0, 3.0]).expect("birk");
        assert!(((b[0] + b[1]) - 1.0).abs() < 1e-8);
        assert!(((b[0] + b[2]) - 1.0).abs() < 1e-8);
    }
}
