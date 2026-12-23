//! Measure theory & Monte Carlo integration primitives (`Measure`, `expectation`, `monte_carlo_integrate`).

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::{PhiloxRng, RngDomain};

use crate::engine::AnalysisEngine;

use super::domain::Domain;
use super::check_finite_f64;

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
            return Err(ComputeError::InvalidArgument(
                "AnalysisEngine::expectation: n_samples must be >= 1",
            ));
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
                    return Err(ComputeError::InvalidArgument(
                        "StandardGaussian dim must be >= 1",
                    ));
                }
                let mut rng = PhiloxRng::from_seed(seed, RngDomain::DATA_SHUFFLE);
                let mut sum = 0.0f64;
                let mut pt = vec![0.0f64; *dim];
                for i in 0..n_samples {
                    for slot in pt.iter_mut() {
                        let u1 = rng.next_open01_f64();
                        let u2 = rng.next_open01_f64();
                        *slot =
                            (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos();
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
}
