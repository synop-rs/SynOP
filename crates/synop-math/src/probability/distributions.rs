//! High-precision special functions (`ln_gamma`, `digamma`, `erf_f64`) and probability
//! distributions (`Categorical`, `Normal`, `Dirichlet`) in pure safe Rust (`f64`, zero external crates).

use core::f64::consts::{PI, SQRT_2};
use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::PhiloxRng;

use super::{check_finite_f64, check_finite_slice_f64};

// ============================================================================
// High-Precision Special Functions (machine-precision f64)
// ============================================================================

/// Computes $\ln \Gamma(z)$ for $z > 0$ using the 9-term Lanczos approximation ($g = 7$).
pub fn ln_gamma(z: f64) -> ComputeResult<f64> {
    check_finite_f64(z, "probability::ln_gamma", 0)?;
    if z <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "ln_gamma: z must be strictly positive",
        ));
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let g = 7.0f64;
    if z < 0.5 {
        // Reflection formula: Gamma(z) Gamma(1-z) = pi / sin(pi z)
        let lg1mz = ln_gamma(1.0 - z)?;
        let res = PI.ln() - (PI * z).sin().ln() - lg1mz;
        return check_finite_f64(res, "probability::ln_gamma", 0);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + g + 0.5;
    let res = 0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln();
    check_finite_f64(res, "probability::ln_gamma", 0)
}

/// Computes the digamma function $\psi(z) = \frac{d}{dz}\ln \Gamma(z)$ for $z > 0$
/// via recurrence shifting ($z \ge 8$) and Bernoulli asymptotic series.
pub fn digamma(mut z: f64) -> ComputeResult<f64> {
    check_finite_f64(z, "probability::digamma", 0)?;
    if z <= 0.0 {
        return Err(ComputeError::InvalidArgument(
            "digamma: z must be strictly positive",
        ));
    }
    let mut acc = 0.0f64;
    while z < 8.0 {
        acc -= 1.0 / z;
        z += 1.0;
    }
    let inv_z = 1.0 / z;
    let inv_z2 = inv_z * inv_z;
    // psi(z) = ln(z) - 1/(2z) - 1/(12 z^2) + 1/(120 z^4) - 1/(252 z^6) + 1/(240 z^8) - 1/(132 z^10)
    let asym = z.ln()
        - 0.5 * inv_z
        - inv_z2
            * (1.0 / 12.0
                - inv_z2
                    * (1.0 / 120.0
                        - inv_z2
                            * (1.0 / 252.0 - inv_z2 * (1.0 / 240.0 - inv_z2 / 132.0))));
    check_finite_f64(acc + asym, "probability::digamma", 0)
}

/// Computes the Gauss error function $\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\,dt$
/// to full `f64` precision using a power series for $|x| \le 3.5$ and Lentz continued fraction for $|x| > 3.5$.
pub fn erf_f64(x: f64) -> ComputeResult<f64> {
    check_finite_f64(x, "probability::erf_f64", 0)?;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax == 0.0 {
        return Ok(0.0);
    }
    if ax >= 6.0 {
        return Ok(sign);
    }
    if ax <= 3.5 {
        // erf(x) = (2 / sqrt(pi)) * exp(-x^2) * sum_{k=0}^inf (2^k x^{2k+1}) / (2k+1)!!
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for k in 1..120 {
            term *= (2.0 * x2) / ((2 * k + 1) as f64);
            sum += term;
            if term.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        let val = (2.0 / PI.sqrt()) * (-x2).exp() * sum;
        return Ok(sign * val.clamp(0.0, 1.0));
    }
    // For |x| > 3.5: erfc(x) = (exp(-x^2) / sqrt(pi)) * 1 / (x + (1/2)/(x + 1/(x + (3/2)/...)))
    // Modified Lentz algorithm for b0=0, a1=1, b1=x, a_n = (n-1)/2, b_n = x (n >= 2)
    let tiny = 1e-300;
    let mut f = ax;
    let mut c = f;
    let mut d = 0.0f64;
    for n in 1..64 {
        let a_n = 0.5 * (n as f64);
        d = ax + a_n * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = ax + a_n / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-15 {
            break;
        }
    }
    let erfc_val = (-ax * ax).exp() / (PI.sqrt() * f);
    Ok(sign * (1.0 - erfc_val).clamp(0.0, 1.0))
}

// ============================================================================
// Discrete & Continuous Distributions
// ============================================================================

/// Discrete Categorical distribution over `{0, ..., K-1}` on the probability simplex $\Delta^{K-1}$.
#[derive(Clone, Debug, PartialEq)]
pub struct Categorical {
    probs: Vec<f64>,
}

impl Categorical {
    pub fn new(probs: Vec<f64>) -> ComputeResult<Self> {
        if probs.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Categorical::new: probs must be non-empty",
            ));
        }
        check_finite_slice_f64(&probs, "Categorical::new")?;
        if probs.iter().any(|&p| p < -1e-12) {
            return Err(ComputeError::InvalidArgument(
                "Categorical::new: probabilities must be non-negative",
            ));
        }
        let sum: f64 = probs.iter().sum();
        if (sum - 1.0).abs() > 1e-6 {
            return Err(ComputeError::InvalidArgument(
                "Categorical::new: probabilities must sum to 1",
            ));
        }
        let norm: Vec<f64> = probs.into_iter().map(|p| p.max(0.0) / sum).collect();
        Ok(Self { probs: norm })
    }

    /// Constructs a Categorical distribution from unnormalized log-probabilities via log-sum-exp.
    pub fn from_logits(logits: &[f64]) -> ComputeResult<Self> {
        if logits.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "Categorical::from_logits: logits must be non-empty",
            ));
        }
        check_finite_slice_f64(logits, "Categorical::from_logits")?;
        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum: f64 = exps.iter().sum();
        Ok(Self {
            probs: exps.into_iter().map(|e| e / sum).collect(),
        })
    }

    pub fn probs(&self) -> &[f64] {
        &self.probs
    }

    pub fn dim(&self) -> usize {
        self.probs.len()
    }

    pub fn log_prob(&self, k: usize) -> ComputeResult<f64> {
        let &p = self.probs.get(k).ok_or(ComputeError::InvalidArgument(
            "Categorical::log_prob: index out of bounds",
        ))?;
        if p <= 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        Ok(p.ln())
    }

    pub fn entropy(&self) -> ComputeResult<f64> {
        super::information::shannon_entropy(&self.probs)
    }

    pub fn kl_to(&self, other: &Self) -> ComputeResult<f64> {
        super::information::kl_divergence(&self.probs, &other.probs)
    }

    /// Deterministic inverse-CDF sampling using [`PhiloxRng`].
    pub fn sample(&self, rng: &mut PhiloxRng) -> usize {
        let u = rng.next_open01_f64();
        let mut cdf = 0.0f64;
        for (i, &p) in self.probs.iter().enumerate() {
            cdf += p;
            if u <= cdf {
                return i;
            }
        }
        self.probs.len() - 1
    }
}

/// Univariate Gaussian (Normal) distribution $\mathcal{N}(\mu, \sigma^2)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Normal {
    mean: f64,
    std: f64,
}

impl Normal {
    pub fn new(mean: f64, std: f64) -> ComputeResult<Self> {
        check_finite_f64(mean, "Normal::new", 0)?;
        check_finite_f64(std, "Normal::new", 1)?;
        if std <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "Normal::new: std must be strictly positive",
            ));
        }
        Ok(Self { mean, std })
    }

    pub const fn standard() -> Self {
        Self { mean: 0.0, std: 1.0 }
    }

    pub const fn mean(&self) -> f64 {
        self.mean
    }

    pub const fn std(&self) -> f64 {
        self.std
    }

    pub fn variance(&self) -> f64 {
        self.std * self.std
    }

    pub fn log_pdf(&self, x: f64) -> ComputeResult<f64> {
        check_finite_f64(x, "Normal::log_pdf", 0)?;
        let z = (x - self.mean) / self.std;
        let res = -0.5 * (2.0 * PI).ln() - self.std.ln() - 0.5 * z * z;
        check_finite_f64(res, "Normal::log_pdf", 0)
    }

    pub fn pdf(&self, x: f64) -> ComputeResult<f64> {
        Ok(self.log_pdf(x)?.exp())
    }

    pub fn cdf(&self, x: f64) -> ComputeResult<f64> {
        check_finite_f64(x, "Normal::cdf", 0)?;
        let z = (x - self.mean) / (self.std * SQRT_2);
        Ok(0.5 * (1.0 + erf_f64(z)?))
    }

    /// Differential entropy $H(\mathcal{N}(\mu, \sigma^2)) = \frac{1}{2}\ln(2\pi e \sigma^2)$.
    pub fn entropy(&self) -> f64 {
        0.5 * (2.0 * PI * core::f64::consts::E * self.std * self.std).ln()
    }

    /// Closed-form KL divergence $D_{\mathrm{KL}}(\text{self} \| \text{other})$.
    pub fn kl_to(&self, other: &Self) -> ComputeResult<f64> {
        let s1 = self.std;
        let s2 = other.std;
        let dm = self.mean - other.mean;
        let res = (s2 / s1).ln() + (s1 * s1 + dm * dm) / (2.0 * s2 * s2) - 0.5;
        check_finite_f64(res, "Normal::kl_to", 0)
    }

    /// Deterministic Box-Muller sampling using [`PhiloxRng`].
    pub fn sample(&self, rng: &mut PhiloxRng) -> f64 {
        let u1 = rng.next_open01_f64();
        let u2 = rng.next_open01_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        self.mean + self.std * z
    }
}

/// Dirichlet distribution $\mathrm{Dir}(\alpha_1, \dots, \alpha_K)$ over the open probability simplex.
#[derive(Clone, Debug, PartialEq)]
pub struct Dirichlet {
    alpha: Vec<f64>,
}

impl Dirichlet {
    pub fn new(alpha: Vec<f64>) -> ComputeResult<Self> {
        if alpha.len() < 2 {
            return Err(ComputeError::InvalidArgument(
                "Dirichlet::new: concentration vector alpha must have length >= 2",
            ));
        }
        check_finite_slice_f64(&alpha, "Dirichlet::new")?;
        if alpha.iter().any(|&a| a <= 0.0) {
            return Err(ComputeError::InvalidArgument(
                "Dirichlet::new: all concentration parameters alpha_i must be > 0",
            ));
        }
        Ok(Self { alpha })
    }

    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }

    pub fn dim(&self) -> usize {
        self.alpha.len()
    }

    pub fn mean(&self) -> Vec<f64> {
        let sum: f64 = self.alpha.iter().sum();
        self.alpha.iter().map(|&a| a / sum).collect()
    }

    /// Log-normalizing constant $\ln B(\alpha) = \sum \ln \Gamma(\alpha_i) - \ln \Gamma(\sum \alpha_i)$.
    pub fn ln_beta(&self) -> ComputeResult<f64> {
        let sum_a: f64 = self.alpha.iter().sum();
        let mut s = 0.0f64;
        for &a in &self.alpha {
            s += ln_gamma(a)?;
        }
        Ok(s - ln_gamma(sum_a)?)
    }

    /// Evaluates $\ln p(x \mid \alpha)$ for $x \in \mathrm{int}(\Delta^{K-1})$.
    pub fn log_pdf(&self, x: &[f64]) -> ComputeResult<f64> {
        if x.len() != self.alpha.len() {
            return Err(ComputeError::InvalidArgument(
                "Dirichlet::log_pdf: dimension mismatch",
            ));
        }
        check_finite_slice_f64(x, "Dirichlet::log_pdf")?;
        let sum: f64 = x.iter().sum();
        if x.iter().any(|&v| v <= 0.0) || (sum - 1.0).abs() > 1e-6 {
            return Err(ComputeError::InvalidArgument(
                "Dirichlet::log_pdf: x must lie in the interior of the probability simplex",
            ));
        }
        let mut acc = -self.ln_beta()?;
        for (&a, &xi) in self.alpha.iter().zip(x.iter()) {
            acc += (a - 1.0) * xi.ln();
        }
        check_finite_f64(acc, "Dirichlet::log_pdf", 0)
    }

    /// Exact differential entropy of $\mathrm{Dir}(\alpha)$.
    pub fn entropy(&self) -> ComputeResult<f64> {
        let a0: f64 = self.alpha.iter().sum();
        let k = self.alpha.len() as f64;
        let psi_a0 = digamma(a0)?;
        let mut term = 0.0f64;
        for &ai in &self.alpha {
            term += (ai - 1.0) * digamma(ai)?;
        }
        let res = self.ln_beta()? + (a0 - k) * psi_a0 - term;
        check_finite_f64(res, "Dirichlet::entropy", 0)
    }

    /// Closed-form KL divergence $D_{\mathrm{KL}}(\mathrm{Dir}(\alpha) \| \mathrm{Dir}(\beta))$.
    pub fn kl_to(&self, other: &Self) -> ComputeResult<f64> {
        if self.alpha.len() != other.alpha.len() {
            return Err(ComputeError::InvalidArgument(
                "Dirichlet::kl_to: dimension mismatch",
            ));
        }
        let a0: f64 = self.alpha.iter().sum();
        let psi_a0 = digamma(a0)?;
        let mut acc = other.ln_beta()? - self.ln_beta()?;
        for (&ai, &bi) in self.alpha.iter().zip(other.alpha.iter()) {
            acc += (ai - bi) * (digamma(ai)? - psi_a0);
        }
        check_finite_f64(acc, "Dirichlet::kl_to", 0)
    }
}

#[cfg(test)]
mod tests {
    use synop_dtype::RngDomain;

    use super::*;

    #[test]
    fn special_functions_match_analytic_values() {
        // Gamma(5) = 24 => ln(24), Gamma(1/2) = sqrt(pi)
        assert!((ln_gamma(5.0).unwrap() - 24.0_f64.ln()).abs() < 1e-13);
        assert!((ln_gamma(0.5).unwrap() - 0.5 * PI.ln()).abs() < 1e-13);

        // digamma(1) = -gamma_euler ≈ -0.5772156649015329
        assert!((digamma(1.0).unwrap() + 0.577_215_664_901_532_9).abs() < 1e-12);
        // digamma(2) = 1 - gamma_euler
        assert!((digamma(2.0).unwrap() - (1.0 - 0.577_215_664_901_532_9)).abs() < 1e-12);

        // erf(0) = 0, erf(1) ≈ 0.8427007929497149, erf(4) ≈ 0.9999999845827421
        assert_eq!(erf_f64(0.0).unwrap(), 0.0);
        assert!((erf_f64(1.0).unwrap() - 0.842_700_792_949_714_9).abs() < 1e-12);
        assert!((erf_f64(-1.0).unwrap() + 0.842_700_792_949_714_9).abs() < 1e-12);
        assert!((erf_f64(4.0).unwrap() - 0.999_999_984_582_742_1).abs() < 1e-12);
    }

    #[test]
    fn normal_categorical_and_dirichlet_identities() {
        let std_norm = Normal::standard();
        assert!((std_norm.cdf(0.0).unwrap() - 0.5).abs() < 1e-14);
        assert!((std_norm.cdf(1.959_963_984_540_054).unwrap() - 0.975).abs() < 1e-12);
        assert!(std_norm.kl_to(&std_norm).unwrap().abs() < 1e-14);

        let n2 = Normal::new(1.0, 2.0).unwrap();
        // KL(N(0,1) || N(1,4)) = ln(2) + (1 + 1)/8 - 0.5 = ln(2) - 0.25
        let expected_kl = 2.0_f64.ln() - 0.25;
        assert!((std_norm.kl_to(&n2).unwrap() - expected_kl).abs() < 1e-13);

        let cat = Categorical::from_logits(&[0.0, 0.0, 0.0, 0.0]).unwrap();
        assert!((cat.entropy().unwrap() - 4.0_f64.ln()).abs() < 1e-13);
        let mut rng = PhiloxRng::from_seed(11, RngDomain::DATA_SHUFFLE);
        let k = cat.sample(&mut rng);
        assert!(k < 4);

        // Uniform Dirichlet(1, 1, 1) on 2-simplex has constant density p(x) = 2! = 2 => ln p = ln(2)
        let dir_u = Dirichlet::new(vec![1.0, 1.0, 1.0]).unwrap();
        assert!((dir_u.log_pdf(&[0.2, 0.3, 0.5]).unwrap() - 2.0_f64.ln()).abs() < 1e-12);
        assert!((dir_u.entropy().unwrap() + 2.0_f64.ln()).abs() < 1e-12);
        assert!(dir_u.kl_to(&dir_u).unwrap().abs() < 1e-13);
    }
}
