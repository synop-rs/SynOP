//! Mathematical Analysis primitives for [`AnalysisEngine`]:
//! - **Set / Domain**: `Interval`, `BoxDomain`, `Ball`, `Simplex`, `PositiveCone` (`contains`, `project`, `measure`, `sample_uniform`)
//! - **Riemannian Manifold**: `Euclidean`, `Sphere`, `Simplex`, `Birkhoff` (`project`, `tangent_project`, `retract`, `geodesic_dist`, `riemannian_step`)
//! - **Norm & Measure**: `NormKind` (`L1`, `L2`, `Linf`), `MeasureKind` (`Lebesgue`, `StandardGaussian`, `DiscreteProb`)
//! - **Analysis Operators**: `expectation`, `monte_carlo_integrate`, `laplacian_fd`, `divergence_fd`, `fixed_point`, `newton_1d`

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::{NonFiniteError, PhiloxRng, RngDomain};

use crate::engine::AnalysisEngine;

fn check_finite_f64(v: f64, op: &'static str, index: usize) -> ComputeResult<f64> {
    if let Some(kind) = NonFiniteError::classify_f64(v) {
        return Err(ComputeError::NonFinite { op, index, kind });
    }
    Ok(v)
}

fn check_finite_slice_f64(xs: &[f64], op: &'static str) -> ComputeResult<()> {
    for (i, &v) in xs.iter().enumerate() {
        check_finite_f64(v, op, i)?;
    }
    Ok(())
}

/// Exact $O(d \log d)$ Euclidean projection onto the probability simplex $\Delta^{d-1}$ (Duchi et al., 2008).
fn project_simplex_duchi(v: &[f64]) -> ComputeResult<Vec<f64>> {
    check_finite_slice_f64(v, "Domain::Simplex::project")?;
    if v.is_empty() {
        return Err(ComputeError::InvalidArgument("Simplex dimension must be >= 1"));
    }
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let mut cssv = 0.0f64;
    let mut rho = 0usize;
    for (j, &val) in u.iter().enumerate() {
        cssv += val;
        let t = (cssv - 1.0) / ((j + 1) as f64);
        if val > t {
            rho = j;
        }
    }
    let sum_rho: f64 = u[..=rho].iter().sum();
    let theta = (sum_rho - 1.0) / ((rho + 1) as f64);
    Ok(v.iter().map(|&x| (x - theta).max(0.0)).collect())
}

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
        // Gamma(k + 1/2) = sqrt(pi) * (2k - 1)!! / 2^k, here n/2 + 1 = (n+1)/2 + 1/2
        let k = (n + 1) / 2;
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
            return Err(ComputeError::InvalidArgument("Domain::interval: low must be <= high"));
        }
        Ok(Self::Interval { low, high })
    }

    pub fn box_domain(low: Vec<f64>, high: Vec<f64>) -> ComputeResult<Self> {
        if low.is_empty() || low.len() != high.len() {
            return Err(ComputeError::InvalidArgument("Domain::box_domain: non-empty matching low/high required"));
        }
        check_finite_slice_f64(&low, "Domain::box_domain")?;
        check_finite_slice_f64(&high, "Domain::box_domain")?;
        for (&l, &h) in low.iter().zip(high.iter()) {
            if l > h {
                return Err(ComputeError::InvalidArgument("Domain::box_domain: low[i] must be <= high[i]"));
            }
        }
        Ok(Self::Box { low, high })
    }

    pub fn ball(center: Vec<f64>, radius: f64) -> ComputeResult<Self> {
        if center.is_empty() {
            return Err(ComputeError::InvalidArgument("Domain::ball: center must be non-empty"));
        }
        check_finite_slice_f64(&center, "Domain::ball")?;
        check_finite_f64(radius, "Domain::ball", 0)?;
        if radius < 0.0 {
            return Err(ComputeError::InvalidArgument("Domain::ball: radius must be >= 0"));
        }
        Ok(Self::Ball { center, radius })
    }

    pub fn simplex(dim: usize) -> ComputeResult<Self> {
        if dim == 0 {
            return Err(ComputeError::InvalidArgument("Domain::simplex: dim must be >= 1"));
        }
        Ok(Self::Simplex { dim })
    }

    pub fn positive_cone(dim: usize) -> ComputeResult<Self> {
        if dim == 0 {
            return Err(ComputeError::InvalidArgument("Domain::positive_cone: dim must be >= 1"));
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
            return Err(ComputeError::InvalidArgument("Domain::contains: dimension mismatch"));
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
            return Err(ComputeError::InvalidArgument("Domain::project: dimension mismatch"));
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
                // Volume of standard (d-1)-simplex embedded in R^d is sqrt(d) / (d-1)!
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
                // Dirichlet(1,...,1) via Exp(1) = -ln(u), u in (0, 1) — ln(0) impossible!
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

/// Riemannian / constrained manifolds supporting intrinsic optimization (`retract`, `tangent_project`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Manifold {
    Euclidean,
    /// Unit sphere $S^{n-1} = \{x : \|x\|_2 = 1\}$.
    Sphere,
    /// Probability simplex $\Delta^{n-1}$ with exponentiated (mirror) retraction.
    Simplex,
    /// Birkhoff polytope of $n \times n$ doubly stochastic matrices (row-major length $n^2$).
    Birkhoff { n: usize, sinkhorn_iters: usize },
}

fn sinkhorn_project(x: &[f64], n: usize, iters: usize) -> ComputeResult<Vec<f64>> {
    if x.len() != n * n || n == 0 {
        return Err(ComputeError::InvalidArgument(
            "Manifold::Birkhoff: slice length must equal n * n with n >= 1",
        ));
    }
    check_finite_slice_f64(x, "Manifold::Birkhoff::project")?;
    let mut m: Vec<f64> = x.iter().map(|&v| v.max(1e-12)).collect();
    for _ in 0..iters.max(1) {
        // Row normalize
        for r in 0..n {
            let row_sum: f64 = m[r * n..(r + 1) * n].iter().sum();
            let inv = 1.0 / row_sum.max(1e-15);
            for c in 0..n {
                m[r * n + c] *= inv;
            }
        }
        // Col normalize
        for c in 0..n {
            let mut col_sum = 0.0f64;
            for r in 0..n {
                col_sum += m[r * n + c];
            }
            let inv = 1.0 / col_sum.max(1e-15);
            for r in 0..n {
                m[r * n + c] *= inv;
            }
        }
    }
    Ok(m)
}

impl Manifold {
    /// Projects an ambient point `x` onto the manifold.
    pub fn project(&self, x: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice_f64(x, "Manifold::project")?;
        if x.is_empty() {
            return Err(ComputeError::InvalidArgument("Manifold::project: empty vector"));
        }
        match self {
            Self::Euclidean => Ok(x.to_vec()),
            Self::Sphere => {
                let nrm = x.iter().map(|&v| v * v).sum::<f64>().sqrt();
                if nrm == 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "Manifold::Sphere::project: zero vector cannot be normalized",
                    ));
                }
                Ok(x.iter().map(|&v| v / nrm).collect())
            }
            Self::Simplex => project_simplex_duchi(x),
            Self::Birkhoff { n, sinkhorn_iters } => sinkhorn_project(x, *n, *sinkhorn_iters),
        }
    }

    /// Projects an ambient Euclidean gradient `g` onto the tangent space $T_x \mathcal{M}$.
    pub fn tangent_project(&self, x: &[f64], g: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice_f64(x, "Manifold::tangent_project")?;
        check_finite_slice_f64(g, "Manifold::tangent_project")?;
        if x.len() != g.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Manifold::tangent_project: non-empty matching x and g required",
            ));
        }
        match self {
            Self::Euclidean => Ok(g.to_vec()),
            Self::Sphere => {
                let dot: f64 = x.iter().zip(g.iter()).map(|(&a, &b)| a * b).sum();
                Ok(g.iter().zip(x.iter()).map(|(&gi, &xi)| gi - dot * xi).collect())
            }
            Self::Simplex => {
                let mean = g.iter().sum::<f64>() / (g.len() as f64);
                Ok(g.iter().map(|&gi| gi - mean).collect())
            }
            Self::Birkhoff { n, .. } => {
                if x.len() != n * n {
                    return Err(ComputeError::InvalidArgument(
                        "Manifold::Birkhoff::tangent_project: length must equal n * n",
                    ));
                }
                let mut out = g.to_vec();
                let nf = *n as f64;
                for r in 0..*n {
                    let rm: f64 = out[r * n..(r + 1) * n].iter().sum::<f64>() / nf;
                    for c in 0..*n {
                        out[r * n + c] -= rm;
                    }
                }
                for c in 0..*n {
                    let mut cs = 0.0f64;
                    for r in 0..*n {
                        cs += out[r * n + c];
                    }
                    let cm = cs / nf;
                    for r in 0..*n {
                        out[r * n + c] -= cm;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Retracts a tangent step `v` from point `x` back onto the manifold: $\text{Retr}_x(v)$.
    pub fn retract(&self, x: &[f64], v: &[f64]) -> ComputeResult<Vec<f64>> {
        check_finite_slice_f64(x, "Manifold::retract")?;
        check_finite_slice_f64(v, "Manifold::retract")?;
        if x.len() != v.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument("Manifold::retract: length mismatch"));
        }
        match self {
            Self::Euclidean => Ok(x.iter().zip(v.iter()).map(|(&a, &b)| a + b).collect()),
            Self::Sphere => {
                let moved: Vec<f64> = x.iter().zip(v.iter()).map(|(&a, &b)| a + b).collect();
                self.project(&moved)
            }
            Self::Simplex => {
                let max_v = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let unnorm: Vec<f64> = x
                    .iter()
                    .zip(v.iter())
                    .map(|(&xi, &vi)| xi.max(1e-15) * (vi - max_v).exp())
                    .collect();
                let sum: f64 = unnorm.iter().sum();
                Ok(unnorm.into_iter().map(|u| u / sum.max(1e-15)).collect())
            }
            Self::Birkhoff { n, sinkhorn_iters } => {
                let max_v = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let shifted: Vec<f64> = x
                    .iter()
                    .zip(v.iter())
                    .map(|(&xi, &vi)| xi.max(1e-12) * (vi - max_v).exp())
                    .collect();
                sinkhorn_project(&shifted, *n, *sinkhorn_iters)
            }
        }
    }

    /// Intrinsic geodesic (or ambient Euclidean) distance between `x` and `y`.
    pub fn geodesic_dist(&self, x: &[f64], y: &[f64]) -> ComputeResult<f64> {
        check_finite_slice_f64(x, "Manifold::geodesic_dist")?;
        check_finite_slice_f64(y, "Manifold::geodesic_dist")?;
        if x.len() != y.len() || x.is_empty() {
            return Err(ComputeError::InvalidArgument("Manifold::geodesic_dist: length mismatch"));
        }
        match self {
            Self::Sphere => {
                let dot: f64 = x.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();
                Ok(dot.clamp(-1.0, 1.0).acos())
            }
            Self::Simplex => {
                // Fisher-Rao geodesic distance on the probability simplex: 2 * arccos(sum sqrt(x_i y_i))
                let bc: f64 = x
                    .iter()
                    .zip(y.iter())
                    .map(|(&a, &b)| (a.max(0.0) * b.max(0.0)).sqrt())
                    .sum();
                Ok(2.0 * bc.clamp(-1.0, 1.0).acos())
            }
            Self::Euclidean | Self::Birkhoff { .. } => {
                let d2: f64 = x.iter().zip(y.iter()).map(|(&a, &b)| (a - b) * (a - b)).sum();
                Ok(d2.sqrt())
            }
        }
    }

    /// Vector transport of tangent vector `v` to the tangent space at `x_next` ($T_{x_{\text{next}}}\mathcal{M}$).
    pub fn vector_transport(&self, x_next: &[f64], v: &[f64]) -> ComputeResult<Vec<f64>> {
        self.tangent_project(x_next, v)
    }

    /// Performs a single Riemannian gradient descent step: $\text{Retr}_x(-\eta\,\text{proj}_{T_x}(g))$.
    pub fn riemannian_step(&self, x: &[f64], euclid_grad: &[f64], lr: f64) -> ComputeResult<Vec<f64>> {
        check_finite_f64(lr, "Manifold::riemannian_step", 0)?;
        let rgrad = self.tangent_project(x, euclid_grad)?;
        let step: Vec<f64> = rgrad.into_iter().map(|g| -lr * g).collect();
        self.retract(x, &step)
    }
}

/// Conflict-free mathematical space contract attached to a `Parameter`:
/// - `Free`: unconstrained Euclidean parameter (or reparameterized forward layer guarded on output)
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
            Self::Intrinsic(manifold) => match manifold {
                Manifold::Euclidean => Ok(true),
                Manifold::Sphere => {
                    let nrm = vector_norm(x, NormKind::L2)?;
                    Ok((nrm - 1.0).abs() <= tol)
                }
                Manifold::Simplex => Domain::simplex(x.len())?.contains(x, tol),
                Manifold::Birkhoff { n, .. } => {
                    if x.len() != n * n {
                        return Ok(false);
                    }
                    let non_neg = x.iter().all(|&v| v >= -tol);
                    let rows_ok = (0..*n)
                        .all(|r| (x[r * n..(r + 1) * n].iter().sum::<f64>() - 1.0).abs() <= tol);
                    let cols_ok = (0..*n).all(|c| {
                        let s: f64 = (0..*n).map(|r| x[r * n + c]).sum();
                        (s - 1.0).abs() <= tol
                    });
                    Ok(non_neg && rows_ok && cols_ok)
                }
            },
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

/// Norm kinds for normed vector spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    L1,
    L2,
    Linf,
}

/// Computes `||x||_p` with finite-value validation.
pub fn vector_norm(x: &[f64], kind: NormKind) -> ComputeResult<f64> {
    check_finite_slice_f64(x, "analysis::vector_norm")?;
    let val = match kind {
        NormKind::L1 => x.iter().map(|&v| v.abs()).sum(),
        NormKind::L2 => x.iter().map(|&v| v * v).sum::<f64>().sqrt(),
        NormKind::Linf => x.iter().map(|&v| v.abs()).fold(0.0f64, f64::max),
    };
    check_finite_f64(val, "analysis::vector_norm", 0)
}

/// Computes distance `||x - y||_p` with finite-value validation.
pub fn vector_distance(x: &[f64], y: &[f64], kind: NormKind) -> ComputeResult<f64> {
    if x.len() != y.len() {
        return Err(ComputeError::InvalidArgument("analysis::vector_distance: length mismatch"));
    }
    let diff: Vec<f64> = x.iter().zip(y.iter()).map(|(&a, &b)| a - b).collect();
    vector_norm(&diff, kind)
}

/// Integration / expectation measure $\mu$.
#[derive(Clone, Debug, PartialEq)]
pub enum Measure {
    /// Uniform probability measure on a bounded [`Domain`].
    Uniform(Domain),
    /// Standard isotropic Gaussian $\mathcal{N}(0, I_d)$.
    StandardGaussian { dim: usize },
    /// Discrete probability weights on `0..weights.len()` (must lie on simplex).
    DiscreteProb { weights: Vec<f64> },
}

impl AnalysisEngine {
    /// Computes deterministic `Philox` Monte Carlo expectation $\mathbb{E}_{X \sim \mu}[f(X)]$.
    pub fn expectation<F>(
        &self,
        measure: &Measure,
        mut f: F,
        n_samples: usize,
        seed: u64,
    ) -> ComputeResult<f64>
    where
        F: FnMut(&[f64]) -> ComputeResult<f64>,
    {
        if n_samples == 0 {
            return Err(ComputeError::InvalidArgument("AnalysisEngine::expectation: n_samples must be >= 1"));
        }
        match measure {
            Measure::Uniform(domain) => {
                let mut rng = PhiloxRng::from_seed(seed, RngDomain::DATA_SHUFFLE);
                let mut sum = 0.0f64;
                for i in 0..n_samples {
                    let pt = domain.sample_uniform(&mut rng)?;
                    let v = check_finite_f64(f(&pt)?, "AnalysisEngine::expectation", i)?;
                    sum += v;
                }
                check_finite_f64(sum / (n_samples as f64), "AnalysisEngine::expectation", 0)
            }
            Measure::StandardGaussian { dim } => {
                if *dim == 0 {
                    return Err(ComputeError::InvalidArgument("StandardGaussian dim must be >= 1"));
                }
                let mut rng = PhiloxRng::from_seed(seed, RngDomain::DATA_SHUFFLE);
                let mut sum = 0.0f64;
                let mut pt = vec![0.0f64; *dim];
                for i in 0..n_samples {
                    for slot in pt.iter_mut() {
                        let u1 = rng.next_open01_f64();
                        let u2 = rng.next_open01_f64();
                        *slot = (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos();
                    }
                    let v = check_finite_f64(f(&pt)?, "AnalysisEngine::expectation", i)?;
                    sum += v;
                }
                check_finite_f64(sum / (n_samples as f64), "AnalysisEngine::expectation", 0)
            }
            Measure::DiscreteProb { weights } => {
                let simplex = Domain::simplex(weights.len())?;
                if !simplex.contains(weights, 1e-6)? {
                    return Err(ComputeError::InvalidArgument(
                        "DiscreteProb weights must lie on the probability simplex",
                    ));
                }
                let mut acc = 0.0f64;
                for (i, &w) in weights.iter().enumerate() {
                    let idx_pt = [i as f64];
                    let v = check_finite_f64(f(&idx_pt)?, "AnalysisEngine::expectation", i)?;
                    acc += w * v;
                }
                check_finite_f64(acc, "AnalysisEngine::expectation", 0)
            }
        }
    }

    /// Computes multi-dimensional definite integral $\int_\Omega f(x)\,dx = \text{vol}(\Omega)\,\mathbb{E}_{U(\Omega)}[f]$.
    pub fn monte_carlo_integrate<F>(
        &self,
        domain: &Domain,
        f: F,
        n_samples: usize,
        seed: u64,
    ) -> ComputeResult<f64>
    where
        F: FnMut(&[f64]) -> ComputeResult<f64>,
    {
        let vol = domain.measure().ok_or(ComputeError::InvalidArgument(
            "AnalysisEngine::monte_carlo_integrate: domain must have finite Lebesgue measure",
        ))?;
        let mean = self.expectation(&Measure::Uniform(domain.clone()), f, n_samples, seed)?;
        check_finite_f64(vol * mean, "AnalysisEngine::monte_carlo_integrate", 0)
    }

    /// Computes central-difference Laplacian $\Delta f(x) = \sum_i \partial^2 f / \partial x_i^2$.
    pub fn laplacian_fd<F>(&self, mut f: F, x: &[f64], h: f64) -> ComputeResult<f64>
    where
        F: FnMut(&[f64]) -> ComputeResult<f64>,
    {
        check_finite_slice_f64(x, "AnalysisEngine::laplacian_fd")?;
        check_finite_f64(h, "AnalysisEngine::laplacian_fd", 0)?;
        if x.is_empty() || h <= 0.0 {
            return Err(ComputeError::InvalidArgument("laplacian_fd: non-empty x and h > 0 required"));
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
            return Err(ComputeError::InvalidArgument("divergence_fd: non-empty x and h > 0 required"));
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

    /// Banach fixed-point solver iterating $x_{k+1} = g(x_k)$ until $\|x_{k+1} - x_k\|_2 \le \text{tol}$.
    pub fn fixed_point<F>(
        &self,
        mut g: F,
        x0: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> ComputeResult<(Vec<f64>, usize)>
    where
        F: FnMut(&[f64]) -> ComputeResult<Vec<f64>>,
    {
        check_finite_slice_f64(x0, "AnalysisEngine::fixed_point")?;
        check_finite_f64(tol, "AnalysisEngine::fixed_point", 0)?;
        if x0.is_empty() || tol <= 0.0 || max_iters == 0 {
            return Err(ComputeError::InvalidArgument("fixed_point: invalid x0, tol, or max_iters"));
        }
        let mut cur = x0.to_vec();
        for iter in 1..=max_iters {
            let next = g(&cur)?;
            if next.len() != cur.len() {
                return Err(ComputeError::InvalidArgument("fixed_point: g(x) changed dimension"));
            }
            check_finite_slice_f64(&next, "AnalysisEngine::fixed_point")?;
            let dist = vector_distance(&cur, &next, NormKind::L2)?;
            cur = next;
            if dist <= tol {
                return Ok((cur, iter));
            }
        }
        Ok((cur, max_iters))
    }

    /// 1D Newton-Raphson root finder solving $f(x) = 0$.
    pub fn newton_1d<F, DF>(
        &self,
        mut f: F,
        mut df: DF,
        x0: f64,
        tol: f64,
        max_iters: usize,
    ) -> ComputeResult<(f64, usize)>
    where
        F: FnMut(f64) -> ComputeResult<f64>,
        DF: FnMut(f64) -> ComputeResult<f64>,
    {
        let mut x = check_finite_f64(x0, "AnalysisEngine::newton_1d", 0)?;
        check_finite_f64(tol, "AnalysisEngine::newton_1d", 1)?;
        if tol <= 0.0 || max_iters == 0 {
            return Err(ComputeError::InvalidArgument("newton_1d: tol > 0 and max_iters >= 1 required"));
        }
        for iter in 1..=max_iters {
            let fx = check_finite_f64(f(x)?, "AnalysisEngine::newton_1d", iter)?;
            if fx.abs() <= tol {
                return Ok((x, iter));
            }
            let dfx = check_finite_f64(df(x)?, "AnalysisEngine::newton_1d", iter)?;
            if dfx.abs() < 1e-15 {
                return Err(ComputeError::InvalidArgument("newton_1d: near-zero derivative"));
            }
            let next = check_finite_f64(x - fx / dfx, "AnalysisEngine::newton_1d", iter)?;
            if (next - x).abs() <= tol {
                return Ok((next, iter));
            }
            x = next;
        }
        Ok((x, max_iters))
    }
}

#[cfg(test)]
mod tests {
    use synop_compute::ComputeContext;

    use super::*;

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

    #[test]
    fn analysis_engine_mc_integral_laplacian_divergence_and_solvers() {
        let ctx = ComputeContext::cpu(2).expect("ctx");
        let eng = AnalysisEngine::new(ctx);

        // ∫_[0,1]^2 (x + y) dx dy = 1.0
        let box2 = Domain::box_domain(vec![0.0, 0.0], vec![1.0, 1.0]).expect("box");
        let mc = eng
            .monte_carlo_integrate(&box2, |p| Ok(p[0] + p[1]), 4096, 7)
            .expect("mc");
        assert!((mc - 1.0).abs() < 0.03, "got {mc}");

        // f(x, y) = x^2 + 3 y^2 => Δf = 2 + 6 = 8
        let lap = eng
            .laplacian_fd(|p| Ok(p[0] * p[0] + 3.0 * p[1] * p[1]), &[1.0, -2.0], 1e-4)
            .expect("lap");
        assert!((lap - 8.0).abs() < 1e-5, "got {lap}");

        // F(x, y) = [2x, 5y] => div F = 7
        let div = eng
            .divergence_fd(|p| Ok(vec![2.0 * p[0], 5.0 * p[1]]), &[1.0, 2.0], 1e-4)
            .expect("div");
        assert!((div - 7.0).abs() < 1e-6, "got {div}");

        // Fixed point of cos(x) ≈ 0.7390851332
        let (fp, _) = eng
            .fixed_point(|p| Ok(vec![p[0].cos()]), &[0.5], 1e-10, 200)
            .expect("fp");
        assert!((fp[0] - 0.739_085_133_2).abs() < 1e-8, "got {}", fp[0]);

        // Root of x^2 - 2 = 0 => sqrt(2)
        let (root, _) = eng
            .newton_1d(|x| Ok(x * x - 2.0), |x| Ok(2.0 * x), 1.5, 1e-12, 30)
            .expect("newton");
        assert!((root - core::f64::consts::SQRT_2).abs() < 1e-11, "got {root}");
    }
}
