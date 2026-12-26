//! Advantage and return estimators shared across LLM RLHF/RLVR, Image/Video
//! Diffusion/Flow-GRPO, and General Control RL.

use std::collections::BTreeMap;

use crate::core::config::{FrameworkError, FrameworkResult};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64, ensure_finite_scalar};

/// Group-relative advantage normalizer supporting both standard GRPO and Dr.GRPO.
///
/// - `scale_by_std == true` (standard GRPO / Flow-GRPO / DanceGRPO):
///   `A_i = (r_i - mean(r_g)) / (std(r_g) + eps)`
/// - `scale_by_std == false` (Dr.GRPO, removes difficulty-dependent std bias):
///   `A_i = r_i - mean(r_g)`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrpoGroupNormalizer {
    pub scale_by_std: bool,
    pub eps: f64,
}

impl Default for GrpoGroupNormalizer {
    fn default() -> Self {
        Self {
            scale_by_std: true,
            eps: 1e-6,
        }
    }
}

impl GrpoGroupNormalizer {
    pub fn standard() -> Self {
        Self::default()
    }

    pub fn dr_grpo() -> Self {
        Self {
            scale_by_std: false,
            eps: 1e-6,
        }
    }

    pub fn compute(&self, group_ids: &[u64], rewards: &[f32]) -> FrameworkResult<Vec<f32>> {
        if group_ids.len() != rewards.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} rewards", group_ids.len()),
                actual: format!("{} rewards", rewards.len()),
            });
        }
        if rewards.is_empty() {
            return Err(FrameworkError::EmptyBatch("GrpoGroupNormalizer::compute"));
        }
        ensure_finite_f64("GrpoGroupNormalizer::eps", self.eps)?;
        ensure_finite_f32("GrpoGroupNormalizer::rewards", rewards)?;

        let mut buckets: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in group_ids.iter().enumerate() {
            buckets.entry(gid).or_default().push(i);
        }

        let mut advantages = vec![0.0f32; rewards.len()];
        for indices in buckets.values() {
            let n = indices.len() as f64;
            let mean: f64 = indices.iter().map(|&i| rewards[i] as f64).sum::<f64>() / n;
            if self.scale_by_std {
                let var: f64 = indices
                    .iter()
                    .map(|&i| {
                        let d = (rewards[i] as f64) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / n;
                let denom = var.sqrt() + self.eps;
                for &i in indices {
                    advantages[i] = (((rewards[i] as f64) - mean) / denom) as f32;
                }
            } else {
                for &i in indices {
                    advantages[i] = ((rewards[i] as f64) - mean) as f32;
                }
            }
        }
        ensure_finite_f32("GrpoGroupNormalizer::advantages", &advantages)?;
        Ok(advantages)
    }
}

/// REINFORCE Leave-One-Out (RLOO) estimator.
///
/// For group size `K >= 2`:
/// `A_i = r_i - (1 / (K - 1)) * sum_{j != i} r_j = (K / (K - 1)) * (r_i - mean(r_g))`.
/// For singleton groups (`K == 1`), advantage is `0.0`.
#[derive(Debug, Clone, Copy, Default)]
pub struct RlooEstimator;

impl RlooEstimator {
    pub fn compute(&self, group_ids: &[u64], rewards: &[f32]) -> FrameworkResult<Vec<f32>> {
        if group_ids.len() != rewards.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} rewards", group_ids.len()),
                actual: format!("{} rewards", rewards.len()),
            });
        }
        if rewards.is_empty() {
            return Err(FrameworkError::EmptyBatch("RlooEstimator::compute"));
        }
        ensure_finite_f32("RlooEstimator::rewards", rewards)?;

        let mut buckets: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in group_ids.iter().enumerate() {
            buckets.entry(gid).or_default().push(i);
        }

        let mut advantages = vec![0.0f32; rewards.len()];
        for indices in buckets.values() {
            let k = indices.len();
            if k <= 1 {
                continue;
            }
            let sum: f64 = indices.iter().map(|&i| rewards[i] as f64).sum();
            let denom = (k - 1) as f64;
            for &i in indices {
                let r = rewards[i] as f64;
                let loo_baseline = (sum - r) / denom;
                advantages[i] = (r - loo_baseline) as f32;
            }
        }
        ensure_finite_f32("RlooEstimator::advantages", &advantages)?;
        Ok(advantages)
    }
}

/// Generalized Advantage Estimation (GAE-lambda) for PPO-RLHF and Control PPO.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaeEstimator {
    pub gamma: f64,
    pub lambda: f64,
    pub normalize: bool,
}

impl Default for GaeEstimator {
    fn default() -> Self {
        Self {
            gamma: 0.99,
            lambda: 0.95,
            normalize: true,
        }
    }
}

/// Output of GAE calculation: per-step advantages and target returns `R_t = A_t + V(s_t)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GaeOutput {
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
}

impl GaeEstimator {
    /// Computes GAE over a contiguous trajectory segment of length `T`.
    /// `last_value` is `V(s_T)` (bootstrap value after final step, `0.0` if terminal).
    pub fn compute(
        &self,
        rewards: &[f32],
        values: &[f32],
        dones: &[bool],
        last_value: f32,
    ) -> FrameworkResult<GaeOutput> {
        let n = rewards.len();
        if n == 0 {
            return Err(FrameworkError::EmptyBatch("GaeEstimator::compute"));
        }
        if values.len() != n || dones.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("rewards/values/dones all length {n}"),
                actual: format!("values={}, dones={}", values.len(), dones.len()),
            });
        }
        ensure_finite_f64("GaeEstimator::gamma", self.gamma)?;
        ensure_finite_f64("GaeEstimator::lambda", self.lambda)?;
        ensure_finite_f32("GaeEstimator::rewards", rewards)?;
        ensure_finite_f32("GaeEstimator::values", values)?;
        ensure_finite_scalar("GaeEstimator::last_value", last_value)?;

        let mut advantages = vec![0.0f64; n];
        let mut returns = vec![0.0f32; n];
        let mut gae = 0.0f64;

        for t in (0..n).rev() {
            let non_terminal = if dones[t] { 0.0 } else { 1.0 };
            let next_v = if t + 1 < n {
                values[t + 1] as f64
            } else {
                last_value as f64
            };
            let delta = (rewards[t] as f64) + self.gamma * next_v * non_terminal - (values[t] as f64);
            gae = delta + self.gamma * self.lambda * non_terminal * gae;
            advantages[t] = gae;
            returns[t] = (gae + (values[t] as f64)) as f32;
        }

        let mut adv_f32: Vec<f32> = advantages.iter().map(|&a| a as f32).collect();
        if self.normalize && n > 1 {
            let mean: f64 = advantages.iter().sum::<f64>() / (n as f64);
            let var: f64 = advantages
                .iter()
                .map(|&a| {
                    let d = a - mean;
                    d * d
                })
                .sum::<f64>()
                / (n as f64);
            let denom = var.sqrt() + 1e-8;
            for (dst, &a) in adv_f32.iter_mut().zip(advantages.iter()) {
                *dst = ((a - mean) / denom) as f32;
            }
        }

        ensure_finite_f32("GaeEstimator::advantages", &adv_f32)?;
        ensure_finite_f32("GaeEstimator::returns", &returns)?;
        Ok(GaeOutput {
            advantages: adv_f32,
            returns,
        })
    }
}

/// Discounted Monte-Carlo returns `G_t = r_t + gamma * (1 - done_t) * G_{t+1}`.
pub fn monte_carlo_returns(rewards: &[f32], dones: &[bool], gamma: f64) -> FrameworkResult<Vec<f32>> {
    if rewards.len() != dones.len() {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{} dones", rewards.len()),
            actual: format!("{} dones", dones.len()),
        });
    }
    if rewards.is_empty() {
        return Err(FrameworkError::EmptyBatch("monte_carlo_returns"));
    }
    ensure_finite_f64("monte_carlo_returns::gamma", gamma)?;
    ensure_finite_f32("monte_carlo_returns::rewards", rewards)?;
    let mut out = vec![0.0f32; rewards.len()];
    let mut running = 0.0f64;
    for t in (0..rewards.len()).rev() {
        let mask = if dones[t] { 0.0 } else { 1.0 };
        running = (rewards[t] as f64) + gamma * mask * running;
        out[t] = running as f32;
    }
    ensure_finite_f32("monte_carlo_returns::out", &out)?;
    Ok(out)
}

/// Computes `n`-step bootstrapped TD targets for off-policy RL (DQN / Rainbow / SAC).
pub fn n_step_td_targets(
    rewards: &[f32],
    dones: &[bool],
    bootstrap_values: &[f32],
    gamma: f64,
    n_step: usize,
) -> FrameworkResult<Vec<f32>> {
    let len = rewards.len();
    if len == 0 {
        return Err(FrameworkError::EmptyBatch("n_step_td_targets"));
    }
    if dones.len() != len || bootstrap_values.len() != len {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("all slices length {len}"),
            actual: format!("dones={}, bootstrap={}", dones.len(), bootstrap_values.len()),
        });
    }
    ensure_finite_f64("n_step_td_targets::gamma", gamma)?;
    ensure_finite_f32("n_step_td_targets::rewards", rewards)?;
    ensure_finite_f32("n_step_td_targets::bootstrap_values", bootstrap_values)?;
    let n_step = n_step.max(1);
    let mut targets = vec![0.0f32; len];
    for (t, target) in targets.iter_mut().enumerate() {
        let mut g = 0.0f64;
        let mut discount = 1.0f64;
        let mut terminated_early = false;
        let end = (t + n_step).min(len);
        for k in t..end {
            g += discount * (rewards[k] as f64);
            discount *= gamma;
            if dones[k] {
                terminated_early = true;
                break;
            }
        }
        if !terminated_early {
            let boot_idx = (end - 1).min(len - 1);
            g += discount * (bootstrap_values[boot_idx] as f64);
        }
        *target = g as f32;
    }
    ensure_finite_f32("n_step_td_targets::targets", &targets)?;
    Ok(targets)
}
