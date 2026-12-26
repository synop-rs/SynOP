//! Image & Video Diffusion / Flow-Matching RL Trainer (`FlowGrpoTrainer`):
//! unified DDPO, Flow-GRPO, and DanceGRPO over 5D `[B, T, C, H, W]` latent trajectories
//! (`T == 1` image, `T > 1` video) with optional temporal-consistency step weighting.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::numeric::{
    ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics,
};
use crate::core::trainer::StepSummary;
use crate::rl::advantage::{GrpoGroupNormalizer, RlooEstimator};
use crate::rl::losses::{ddpo_flow_grpo_loss, kl_divergence, KlEstimator, PolicyLossOutput};
use crate::rl::space::RolloutPrompt;
use crate::rl::spi::{PolicyBackend, ReferencePolicy, RewardFn, RolloutBackend, WeightSyncPort};
use crate::rl::trainers::llm::GrpoAdvantageKind;

/// GRPO-Guard configuration for per-timestep log-ratio variance normalization and
/// regulated asymmetric importance-ratio clipping across denoising groups.
///
/// Stabilizes Flow-GRPO / DanceGRPO / Video-GRPO by preventing noisy high-variance
/// denoising timesteps (`sigma_t >> target_std`) from saturating or exploding ratios.
#[derive(Debug, Clone, PartialEq)]
pub struct GrpoGuardConfig {
    /// Target cross-group per-timestep log-ratio standard deviation (`> 0.0`).
    pub target_std: f64,
    /// Stabilization constant added inside `sqrt(var_t + variance_eps)` (`> 0.0`).
    pub variance_eps: f64,
    /// Lower asymmetric clip bound `eps_low in (0, 1)` -> ratio floor `1 - eps_low`.
    pub eps_low: f64,
    /// Upper asymmetric clip bound `eps_high > 0` -> ratio ceiling `1 + eps_high`.
    pub eps_high: f64,
    /// Subtract cross-group mean log-ratio prior to scaling (`false` preserves uniform drift).
    pub center_log_ratios: bool,
    /// If `true`, always rescale to `target_std`; if `false` (default), only dampen noisy
    /// timesteps where `sigma_t > target_std` (`normalization_scale >= 1.0`).
    pub always_normalize: bool,
}

impl Default for GrpoGuardConfig {
    fn default() -> Self {
        Self {
            target_std: 0.2,
            variance_eps: 1e-8,
            eps_low: 0.2,
            eps_high: 0.28,
            center_log_ratios: false,
            always_normalize: false,
        }
    }
}

impl GrpoGuardConfig {
    /// Sets the target cross-group log-ratio standard deviation (`> 0.0`).
    pub fn with_target_std(mut self, target_std: f64) -> Self {
        self.target_std = target_std;
        self
    }

    /// Sets asymmetric clip margins `[1 - eps_low, 1 + eps_high]`.
    pub fn with_clip_bounds(mut self, eps_low: f64, eps_high: f64) -> Self {
        self.eps_low = eps_low;
        self.eps_high = eps_high;
        self
    }

    /// Controls whether group mean is subtracted before variance normalization.
    pub fn with_center_log_ratios(mut self, center: bool) -> Self {
        self.center_log_ratios = center;
        self
    }

    /// Controls whether low-variance timesteps are also rescaled or only high-variance ones are dampened.
    pub fn with_always_normalize(mut self, always: bool) -> Self {
        self.always_normalize = always;
        self
    }

    /// Validates all GRPO-Guard invariants.
    pub fn validate(&self) -> FrameworkResult<()> {
        ensure_finite_f64("GrpoGuardConfig::target_std", self.target_std)?;
        if self.target_std <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "GrpoGuardConfig::target_std must be > 0, got {}",
                self.target_std
            )));
        }
        ensure_finite_f64("GrpoGuardConfig::variance_eps", self.variance_eps)?;
        if self.variance_eps <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "GrpoGuardConfig::variance_eps must be > 0, got {}",
                self.variance_eps
            )));
        }
        ensure_finite_f64("GrpoGuardConfig::eps_low", self.eps_low)?;
        if self.eps_low <= 0.0 || self.eps_low >= 1.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "GrpoGuardConfig::eps_low must be in (0, 1), got {}",
                self.eps_low
            )));
        }
        ensure_finite_f64("GrpoGuardConfig::eps_high", self.eps_high)?;
        if self.eps_high <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "GrpoGuardConfig::eps_high must be > 0, got {}",
                self.eps_high
            )));
        }
        Ok(())
    }
}

/// Output of [`grpo_guard_regulated_ratio`] at a single denoising timestep across a rollout group.
#[derive(Debug, Clone, PartialEq)]
pub struct GrpoGuardRatioOutput {
    /// Raw cross-group log-ratio mean `mu_t`.
    pub raw_mean: f64,
    /// Raw cross-group log-ratio standard deviation `sigma_t`.
    pub raw_std: f64,
    /// Applied variance-regulation divisor `scale_t > 0`.
    pub normalization_scale: f64,
    /// Variance-regulated log-ratios `delta_tilde_i`.
    pub normalized_log_ratios: Vec<f64>,
    /// Unclipped regulated importance ratios `exp(clamp(delta_tilde_i, -20, 20))`.
    pub unclipped_ratios: Vec<f64>,
    /// Asymmetrically clipped importance ratios in `[1 - eps_low, 1 + eps_high]`.
    pub regulated_ratios: Vec<f64>,
    /// Fraction of group entries clipped by `[1 - eps_low, 1 + eps_high]`.
    pub clip_fraction: f64,
}

/// Normalizes per-timestep cross-group log-ratio variance `sigma_t` and applies regulated
/// asymmetric clipping `[1 - eps_low, 1 + eps_high]` (GRPO-Guard).
pub fn grpo_guard_regulated_ratio(
    group_log_ratios: &[f64],
    cfg: &GrpoGuardConfig,
) -> FrameworkResult<GrpoGuardRatioOutput> {
    const CTX: &str = "grpo_guard_regulated_ratio";
    cfg.validate()?;
    let g = group_log_ratios.len();
    if g == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    ensure_finite_f64_slice("grpo_guard_regulated_ratio::group_log_ratios", group_log_ratios)?;

    let inv_g = 1.0 / (g as f64);
    let raw_mean = group_log_ratios.iter().sum::<f64>() * inv_g;
    let raw_var = group_log_ratios
        .iter()
        .map(|&d| {
            let centered = d - raw_mean;
            centered * centered
        })
        .sum::<f64>()
        * inv_g;
    let raw_std = ensure_finite_f64("grpo_guard_regulated_ratio::raw_std", raw_var.sqrt())?;
    let smoothed_std = (raw_var + cfg.variance_eps).sqrt();
    let raw_scale = smoothed_std / cfg.target_std;
    let normalization_scale = if cfg.always_normalize {
        raw_scale.max(1e-12)
    } else {
        raw_scale.max(1.0)
    };
    let normalization_scale = ensure_finite_f64(
        "grpo_guard_regulated_ratio::normalization_scale",
        normalization_scale,
    )?;

    let low = 1.0 - cfg.eps_low;
    let high = 1.0 + cfg.eps_high;

    let mut normalized_log_ratios = Vec::with_capacity(g);
    let mut unclipped_ratios = Vec::with_capacity(g);
    let mut regulated_ratios = Vec::with_capacity(g);
    let mut clipped = 0usize;

    for &delta in group_log_ratios {
        let shifted = if cfg.center_log_ratios {
            delta - raw_mean
        } else {
            delta
        };
        let norm_lr = (shifted / normalization_scale).clamp(-20.0, 20.0);
        let unclipped = norm_lr.exp();
        let reg = unclipped.clamp(low, high);
        if (unclipped - reg).abs() > 1e-12 {
            clipped += 1;
        }
        normalized_log_ratios.push(norm_lr);
        unclipped_ratios.push(unclipped);
        regulated_ratios.push(reg);
    }

    ensure_finite_f64_slice(
        "grpo_guard_regulated_ratio::normalized_log_ratios",
        &normalized_log_ratios,
    )?;
    ensure_finite_f64_slice(
        "grpo_guard_regulated_ratio::unclipped_ratios",
        &unclipped_ratios,
    )?;
    ensure_finite_f64_slice(
        "grpo_guard_regulated_ratio::regulated_ratios",
        &regulated_ratios,
    )?;

    Ok(GrpoGuardRatioOutput {
        raw_mean,
        raw_std,
        normalization_scale,
        normalized_log_ratios,
        unclipped_ratios,
        regulated_ratios,
        clip_fraction: (clipped as f64) * inv_g,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct FlowGrpoConfig {
    pub train: TrainConfig,
    pub group_size: usize,
    pub ppo_epochs: usize,
    pub clip_low: f64,
    pub clip_high: f64,
    pub kl_beta: f64,
    pub kl_estimator: KlEstimator,
    pub advantage_kind: GrpoAdvantageKind,
    /// Optional multiplicative boost applied to video trajectories (`T > 1`) during early-to-mid
    /// denoising steps where global motion & temporal coherence form.
    pub video_early_step_boost: f32,
}

impl Default for FlowGrpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            group_size: 4,
            ppo_epochs: 1,
            clip_low: 0.1,
            clip_high: 0.1,
            kl_beta: 0.02,
            kl_estimator: KlEstimator::K3,
            advantage_kind: GrpoAdvantageKind::StandardGrpo,
            video_early_step_boost: 1.0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn guarded_flow_grpo_sample_loss(
    new_lps: &[f32],
    ref_lps: Option<&[f32]>,
    step_weights: Option<&[f32]>,
    normalized_log_ratios: &[f64],
    unclipped_ratios: &[f64],
    regulated_ratios: &[f64],
    scales: &[f64],
    advantage: f32,
    kl_beta: f64,
    kl_kind: KlEstimator,
) -> FrameworkResult<PolicyLossOutput> {
    let steps = new_lps.len();
    if steps == 0 {
        return Err(FrameworkError::EmptyBatch("guarded_flow_grpo_sample_loss"));
    }
    let weight_sum: f64 = match step_weights {
        Some(w) => w.iter().map(|&v| (v as f64).max(0.0)).sum::<f64>().max(1e-12),
        None => steps as f64,
    };
    let adv = advantage as f64;
    let mut pol_sum = 0.0;
    let mut kl_sum = 0.0;
    let mut approx_kl_sum = 0.0;
    let mut clipped = 0usize;
    let mut grads = vec![0.0f32; steps];

    for t in 0..steps {
        let wt = step_weights.map_or(1.0, |w| (w[t] as f64).max(0.0)) / weight_sum;
        let ratio = unclipped_ratios[t];
        let clipped_ratio = regulated_ratios[t];
        let log_ratio = normalized_log_ratios[t];
        let inv_scale = 1.0 / scales[t].max(1e-12);

        let surr1 = ratio * adv;
        let surr2 = clipped_ratio * adv;
        let use_clipped = surr2 < surr1;
        if (ratio - clipped_ratio).abs() > 1e-12 {
            clipped += 1;
        }
        pol_sum += -wt * surr1.min(surr2);
        approx_kl_sum += wt * ((ratio - 1.0) - log_ratio);

        let mut g = if use_clipped {
            0.0
        } else {
            -wt * ratio * adv * inv_scale
        };
        if let Some(ref_slice) = ref_lps {
            let lp_new = new_lps[t] as f64;
            let lref = ref_slice[t] as f64;
            kl_sum += wt * kl_divergence(lp_new, lref, kl_kind);
            let dkl = match kl_kind {
                KlEstimator::K1 => 1.0,
                KlEstimator::K2 => lp_new - lref,
                KlEstimator::K3 => 1.0 - (lref - lp_new).clamp(-20.0, 20.0).exp(),
            };
            g += wt * kl_beta * dkl;
        }
        grads[t] = g as f32;
    }

    Ok(PolicyLossOutput {
        total_loss: ensure_finite_f64(
            "guarded_flow_grpo_sample_loss::total_loss",
            pol_sum + kl_beta * kl_sum,
        )?,
        policy_loss: ensure_finite_f64("guarded_flow_grpo_sample_loss::policy_loss", pol_sum)?,
        kl_loss: ensure_finite_f64("guarded_flow_grpo_sample_loss::kl_loss", kl_sum)?,
        entropy_bonus: 0.0,
        clip_fraction: (clipped as f64) / (steps as f64),
        approx_kl: ensure_finite_f64("guarded_flow_grpo_sample_loss::approx_kl", approx_kl_sum)?,
        log_prob_grads: grads,
    })
}

pub struct FlowGrpoTrainer<P: PolicyBackend> {
    config: FlowGrpoConfig,
    grpo_guard: Option<GrpoGuardConfig>,
    policy: P,
    rollout: Arc<dyn RolloutBackend>,
    reward_fn: Arc<dyn RewardFn>,
    ref_policy: Option<Arc<dyn ReferencePolicy>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> FlowGrpoTrainer<P> {
    pub fn new(
        config: FlowGrpoConfig,
        policy: P,
        rollout: Arc<dyn RolloutBackend>,
        reward_fn: Arc<dyn RewardFn>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
        if config.group_size == 0 || config.ppo_epochs == 0 {
            return Err(FrameworkError::InvalidConfig(
                "FlowGrpoConfig group_size and ppo_epochs must be >= 1".to_owned(),
            ));
        }
        Ok(Self {
            config,
            grpo_guard: None,
            policy,
            rollout,
            reward_fn,
            ref_policy: None,
            weight_sync: None,
            callbacks: CallbackChain::new(),
            step: 0,
        })
    }

    /// Enables GRPO-Guard per-timestep variance normalization and asymmetric ratio clipping.
    pub fn with_grpo_guard(mut self, guard: GrpoGuardConfig) -> FrameworkResult<Self> {
        guard.validate()?;
        self.grpo_guard = Some(guard);
        Ok(self)
    }

    pub fn with_ref_policy(mut self, rp: Arc<dyn ReferencePolicy>) -> Self {
        self.ref_policy = Some(rp);
        self
    }

    pub fn with_weight_sync(mut self, port: Arc<dyn WeightSyncPort>) -> Self {
        self.weight_sync = Some(port);
        self
    }

    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    pub fn policy(&self) -> &P {
        &self.policy
    }

    pub fn train_step(&mut self, prompts: &[RolloutPrompt]) -> FrameworkResult<StepSummary> {
        if prompts.is_empty() {
            return Err(FrameworkError::EmptyBatch("FlowGrpoTrainer::train_step"));
        }

        let samples = self.rollout.generate(prompts, self.config.group_size)?;
        if samples.is_empty() {
            return Err(FrameworkError::EmptyBatch("FlowGrpoTrainer rollout empty"));
        }

        let outcomes = self.reward_fn.score(&samples)?;
        if outcomes.len() != samples.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} reward outcomes", samples.len()),
                actual: format!("{}", outcomes.len()),
            });
        }

        let group_ids: Vec<u64> = samples.iter().map(|s| s.group_id).collect();
        let rewards: Vec<f32> = outcomes.iter().map(|o| o.score).collect();
        let reward_mean = rewards.iter().map(|&r| r as f64).sum::<f64>() / (rewards.len() as f64);

        let advantages = match self.config.advantage_kind {
            GrpoAdvantageKind::StandardGrpo => {
                GrpoGroupNormalizer::standard().compute(&group_ids, &rewards)?
            }
            GrpoAdvantageKind::DrGrpo => {
                GrpoGroupNormalizer::dr_grpo().compute(&group_ids, &rewards)?
            }
            GrpoAdvantageKind::Rloo => RlooEstimator.compute(&group_ids, &rewards)?,
        };

        let ref_lps = match &self.ref_policy {
            Some(rp) => Some(rp.ref_log_probs(&samples)?),
            None => None,
        };

        let mut video_count = 0usize;
        let mut mean_frames = 0.0;
        for s in &samples {
            let traj = s.as_denoising().ok_or_else(|| {
                FrameworkError::InvalidConfig(
                    "FlowGrpoTrainer requires DenoisingTrajectory samples".to_owned(),
                )
            })?;
            if traj.is_video() {
                video_count += 1;
            }
            mean_frames += traj.num_frames() as f64;
        }
        mean_frames /= samples.len() as f64;

        let mut last_loss = 0.0;
        let mut last_kl = 0.0;
        let mut last_clip = 0.0;
        let mut last_grad_norm = 0.0;
        let mut last_guard_mean_scale: Option<f64> = None;

        for _ in 0..self.config.ppo_epochs {
            let new_lps = self.policy.compute_log_probs(&samples)?;
            let mut loss_acc = 0.0;
            let mut kl_acc = 0.0;
            let mut clip_acc = 0.0;
            let mut sample_grads = Vec::with_capacity(samples.len());

            // Precompute GRPO-Guard per-group, per-timestep regulated ratios when enabled.
            let guard_buffers = if let Some(ref guard_cfg) = self.grpo_guard {
                let mut groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
                for (i, s) in samples.iter().enumerate() {
                    groups.entry(s.group_id).or_default().push(i);
                }
                let mut norm_lrs: Vec<Vec<f64>> = samples
                    .iter()
                    .enumerate()
                    .map(|(i, _)| vec![0.0; new_lps[i].len()])
                    .collect();
                let mut unclipped: Vec<Vec<f64>> = samples
                    .iter()
                    .enumerate()
                    .map(|(i, _)| vec![1.0; new_lps[i].len()])
                    .collect();
                let mut regulated: Vec<Vec<f64>> = samples
                    .iter()
                    .enumerate()
                    .map(|(i, _)| vec![1.0; new_lps[i].len()])
                    .collect();
                let mut scales: Vec<Vec<f64>> = samples
                    .iter()
                    .enumerate()
                    .map(|(i, _)| vec![1.0; new_lps[i].len()])
                    .collect();

                let mut scale_sum = 0.0;
                let mut scale_count = 0usize;

                for idxs in groups.values() {
                    let max_t = idxs
                        .iter()
                        .map(|&i| new_lps[i].len())
                        .max()
                        .unwrap_or(0);
                    for t in 0..max_t {
                        let mut active_members = Vec::new();
                        let mut raw_deltas = Vec::new();
                        for &i in idxs {
                            let traj = samples[i].as_denoising().ok_or_else(|| {
                                FrameworkError::InvalidConfig(
                                    "FlowGrpoTrainer requires DenoisingTrajectory samples"
                                        .to_owned(),
                                )
                            })?;
                            if t < new_lps[i].len() && t < traj.step_log_probs.len() {
                                active_members.push(i);
                                raw_deltas.push(
                                    (new_lps[i][t] as f64) - (traj.step_log_probs[t] as f64),
                                );
                            }
                        }
                        if active_members.is_empty() {
                            continue;
                        }
                        let guard_out = grpo_guard_regulated_ratio(&raw_deltas, guard_cfg)?;
                        scale_sum += guard_out.normalization_scale;
                        scale_count += 1;
                        for (pos, &sample_idx) in active_members.iter().enumerate() {
                            norm_lrs[sample_idx][t] = guard_out.normalized_log_ratios[pos];
                            unclipped[sample_idx][t] = guard_out.unclipped_ratios[pos];
                            regulated[sample_idx][t] = guard_out.regulated_ratios[pos];
                            scales[sample_idx][t] = guard_out.normalization_scale;
                        }
                    }
                }
                if scale_count > 0 {
                    last_guard_mean_scale = Some(scale_sum / (scale_count as f64));
                }
                Some((norm_lrs, unclipped, regulated, scales))
            } else {
                None
            };

            for (i, s) in samples.iter().enumerate() {
                let traj = s.as_denoising().ok_or_else(|| {
                    FrameworkError::InvalidConfig(
                        "FlowGrpoTrainer requires DenoisingTrajectory samples".to_owned(),
                    )
                })?;
                let ref_slice = ref_lps
                    .as_ref()
                    .map(|r| r[i].as_slice())
                    .or(traj.step_ref_log_probs.as_deref());

                // Build effective per-step weights (incorporating video early-step boost if T > 1).
                let computed_weights: Option<Vec<f32>> = if let Some(w) = &traj.step_weights {
                    Some(w.clone())
                } else if traj.is_video() && (self.config.video_early_step_boost - 1.0).abs() > 1e-6
                {
                    let n_steps = traj.step_log_probs.len().max(1);
                    let half = n_steps / 2;
                    Some(
                        (0..n_steps)
                            .map(|t| {
                                if t <= half {
                                    self.config.video_early_step_boost.max(0.0)
                                } else {
                                    1.0
                                }
                            })
                            .collect(),
                    )
                } else {
                    None
                };

                let out = if let Some((ref norm_lrs, ref unclipped, ref regulated, ref scales)) =
                    guard_buffers
                {
                    guarded_flow_grpo_sample_loss(
                        &new_lps[i],
                        ref_slice,
                        computed_weights.as_deref(),
                        &norm_lrs[i],
                        &unclipped[i],
                        &regulated[i],
                        &scales[i],
                        advantages[i],
                        self.config.kl_beta,
                        self.config.kl_estimator,
                    )?
                } else {
                    ddpo_flow_grpo_loss(
                        &new_lps[i],
                        &traj.step_log_probs,
                        ref_slice,
                        computed_weights.as_deref(),
                        advantages[i],
                        self.config.clip_low,
                        self.config.clip_high,
                        self.config.kl_beta,
                        self.config.kl_estimator,
                    )?
                };
                loss_acc += out.total_loss;
                kl_acc += out.kl_loss;
                clip_acc += out.clip_fraction;
                sample_grads.push(out.log_prob_grads);
            }

            let inv_n = 1.0 / (samples.len() as f64);
            last_loss = loss_acc * inv_n;
            last_kl = kl_acc * inv_n;
            last_clip = clip_acc * inv_n;
            for g in &mut sample_grads {
                for v in g.iter_mut() {
                    *v *= inv_n as f32;
                }
            }
            last_grad_norm = ensure_finite_f64(
                "FlowGrpoTrainer::grad_norm",
                self.policy.apply_step(
                    &samples,
                    &sample_grads,
                    self.config.train.learning_rate,
                    self.config.train.max_grad_norm,
                )?,
            )?;
        }

        self.step += 1;
        let mut gen = self.policy.weight_generation();
        if let (Some(every), Some(port)) = (self.config.train.weight_sync_every, &self.weight_sync) {
            if every > 0 && self.step % every == 0 {
                let params = self.policy.snapshot_params()?;
                let receipt = port.sync_weights(gen, &params)?;
                gen = receipt.generation;
                let _ = self.callbacks.emit(TrainEvent::WeightSync {
                    step: self.step,
                    generation: gen,
                })?;
            }
        }

        let mut metrics = MetricMap::new();
        metrics.insert("flow_grpo/loss", last_loss);
        metrics.insert("flow_grpo/kl", last_kl);
        metrics.insert("flow_grpo/clip_fraction", last_clip);
        metrics.insert("flow_grpo/reward_mean", reward_mean);
        metrics.insert("flow_grpo/video_ratio", (video_count as f64) / (samples.len() as f64));
        metrics.insert("flow_grpo/mean_frames", mean_frames);
        if let Some(guard_scale) = last_guard_mean_scale {
            metrics.insert("flow_grpo/grpo_guard_mean_scale", guard_scale);
        }
        metrics.insert("train/grad_norm", last_grad_norm);
        ensure_finite_metrics("FlowGrpoTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: last_loss,
            grad_norm: last_grad_norm,
            weight_generation: gen,
            metrics,
        })
    }
}
