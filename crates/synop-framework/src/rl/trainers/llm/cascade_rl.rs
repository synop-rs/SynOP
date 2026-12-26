//! InternVL3.5 Cascade RL Orchestrator (`CascadeRlOrchestrator`).
//!
//! Orchestrates the two-stage Cascade RL pipeline:
//! - **Stage 1 — Offline Preference Alignment**: optimizes preference pairs via
//!   [`crate::alignment::losses::dpo_loss`] (`Sigmoid` / `IPO` / `cDPO` / `SimPO`) while
//!   tracking reference KL expenditure and preference margins.
//! - **Explicit KL Budget Handoff**: transitions from Stage 1 to Stage 2 once stage
//!   transition criteria (`min_offline_steps` or `target_margin`, or offline KL cap) are met,
//!   recording a [`CascadeKlHandoff`] receipt that transfers remaining KL budget and
//!   calibrates the Stage 2 online KL penalty coefficient `active_online_kl_beta`.
//! - **Stage 2 — Online Group-Relative RL**: runs [`crate::rl::losses::grpo_loss_masked`]
//!   over group-normalized rollouts with adaptive KL budget regulation and unified telemetry.
//!
//! Pure RL multi-stage orchestrator — belongs strictly under `crate::rl::trainers::llm`.

use std::sync::Arc;

use crate::alignment::losses::{dpo_loss, DpoLossKind, PreferenceLossOutput};
use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};
use crate::core::numeric::{ensure_finite_f32, ensure_finite_f64, ensure_finite_metrics};
use crate::rl::advantage::GrpoGroupNormalizer;
use crate::rl::losses::{grpo_loss_masked, kl_divergence, KlEstimator, PolicyLossOutput};

/// Active stage of [`CascadeRlOrchestrator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CascadeRlStage {
    /// Stage 1: Offline Preference Optimization (`dpo_loss`).
    OfflinePreference,
    /// Stage 2: Online Group-Relative RL (`grpo_loss_masked`).
    OnlineGrpo,
}

/// Rule governing how `min_offline_steps` and `target_margin` trigger Stage 1 -> Stage 2 handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CascadeTransitionPolicy {
    /// Transition as soon as `offline_steps >= min_offline_steps` OR
    /// `margin_mean >= target_margin` (or offline KL cap is reached).
    #[default]
    Either,
    /// Require BOTH `offline_steps >= min_offline_steps` AND `margin_mean >= target_margin`
    /// (unless `max_offline_steps` or offline KL cap is reached first).
    Both,
}

/// Configuration for [`CascadeRlOrchestrator`].
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeRlConfig {
    /// Stage 1 DPO temperature `beta > 0.0`.
    pub dpo_beta: f64,
    /// Stage 1 preference loss variant (`Sigmoid`, `Ipo`, `Cdpo`, `SimPo`).
    pub dpo_loss_kind: DpoLossKind,
    /// Minimum Stage 1 offline steps (`>= 1`).
    pub min_offline_steps: usize,
    /// Optional upper bound on Stage 1 offline steps (`>= min_offline_steps`).
    pub max_offline_steps: Option<usize>,
    /// Optional target Stage 1 preference margin (`> 0.0`) triggering transition.
    pub target_margin: Option<f64>,
    /// How `min_offline_steps` and `target_margin` combine for Stage 1 -> Stage 2 handoff.
    pub transition_policy: CascadeTransitionPolicy,
    /// Total cumulative KL budget shared across Stage 1 and Stage 2 (`> 0.0`).
    pub total_kl_budget: f64,
    /// Maximum fraction of `total_kl_budget` allocated to Stage 1 (`in (0, 1)`).
    pub offline_kl_budget_fraction: f64,
    /// Baseline Stage 2 GRPO KL penalty coefficient (`>= 0.0`).
    pub online_kl_beta_initial: f64,
    /// Adaptive Stage 2 GRPO KL penalty ceiling (`>= online_kl_beta_initial`).
    pub online_kl_beta_max: f64,
    /// Stage 2 GRPO lower ratio clip bound (`in (0, 1)`).
    pub clip_low: f64,
    /// Stage 2 GRPO upper ratio clip bound (`> 0.0`).
    pub clip_high: f64,
    /// KL estimator shared for Stage 1 drift accounting and Stage 2 GRPO KL regularization.
    pub kl_estimator: KlEstimator,
    /// Whether Stage 2 uses Dr.GRPO (no group std division) instead of standard GRPO.
    pub use_dr_grpo: bool,
}

impl Default for CascadeRlConfig {
    fn default() -> Self {
        Self {
            dpo_beta: 0.1,
            dpo_loss_kind: DpoLossKind::Sigmoid,
            min_offline_steps: 4,
            max_offline_steps: None,
            target_margin: None,
            transition_policy: CascadeTransitionPolicy::Either,
            total_kl_budget: 1.0,
            offline_kl_budget_fraction: 0.4,
            online_kl_beta_initial: 0.04,
            online_kl_beta_max: 0.5,
            clip_low: 0.2,
            clip_high: 0.28,
            kl_estimator: KlEstimator::K3,
            use_dr_grpo: false,
        }
    }
}

impl CascadeRlConfig {
    /// Sets Stage 1 DPO `beta` and loss family.
    pub fn with_dpo(mut self, beta: f64, kind: DpoLossKind) -> Self {
        self.dpo_beta = beta;
        self.dpo_loss_kind = kind;
        self
    }

    /// Sets `min_offline_steps` for Stage 1 -> Stage 2 transition.
    pub fn with_min_offline_steps(mut self, steps: usize) -> Self {
        self.min_offline_steps = steps;
        self
    }

    /// Sets an optional `target_margin` criterion for Stage 1 -> Stage 2 transition.
    pub fn with_target_margin(mut self, margin: f64) -> Self {
        self.target_margin = Some(margin);
        self
    }

    /// Sets how `min_offline_steps` and `target_margin` combine.
    pub fn with_transition_policy(mut self, policy: CascadeTransitionPolicy) -> Self {
        self.transition_policy = policy;
        self
    }

    /// Sets cumulative KL budget and Stage 1 allocation fraction.
    pub fn with_kl_budget(mut self, total_kl_budget: f64, offline_fraction: f64) -> Self {
        self.total_kl_budget = total_kl_budget;
        self.offline_kl_budget_fraction = offline_fraction;
        self
    }

    /// Sets Stage 2 online KL penalty baseline and ceiling.
    pub fn with_online_kl_beta(mut self, initial: f64, max_beta: f64) -> Self {
        self.online_kl_beta_initial = initial;
        self.online_kl_beta_max = max_beta;
        self
    }

    /// Validates all configuration invariants.
    pub fn validate(&self) -> FrameworkResult<()> {
        ensure_finite_f64("CascadeRlConfig::dpo_beta", self.dpo_beta)?;
        if self.dpo_beta <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CascadeRlConfig::dpo_beta must be > 0, got {}",
                self.dpo_beta
            )));
        }
        match self.dpo_loss_kind {
            DpoLossKind::Sigmoid | DpoLossKind::Ipo => {}
            DpoLossKind::Cdpo { label_smoothing } => {
                ensure_finite_f64("CascadeRlConfig::label_smoothing", label_smoothing)?;
                if !(0.0..0.5).contains(&label_smoothing) {
                    return Err(FrameworkError::InvalidConfig(format!(
                        "CascadeRlConfig::label_smoothing must be in [0, 0.5), got {label_smoothing}"
                    )));
                }
            }
            DpoLossKind::SimPo { gamma } => {
                ensure_finite_f64("CascadeRlConfig::simpo_gamma", gamma)?;
            }
        }
        if self.min_offline_steps == 0 {
            return Err(FrameworkError::InvalidConfig(
                "CascadeRlConfig::min_offline_steps must be >= 1".to_owned(),
            ));
        }
        if let Some(max_s) = self.max_offline_steps {
            if max_s < self.min_offline_steps {
                return Err(FrameworkError::InvalidConfig(format!(
                    "CascadeRlConfig::max_offline_steps ({max_s}) must be >= min_offline_steps ({})",
                    self.min_offline_steps
                )));
            }
        }
        if let Some(m) = self.target_margin {
            ensure_finite_f64("CascadeRlConfig::target_margin", m)?;
            if m <= 0.0 {
                return Err(FrameworkError::InvalidConfig(format!(
                    "CascadeRlConfig::target_margin must be > 0, got {m}"
                )));
            }
        }
        ensure_finite_f64("CascadeRlConfig::total_kl_budget", self.total_kl_budget)?;
        if self.total_kl_budget <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CascadeRlConfig::total_kl_budget must be > 0, got {}",
                self.total_kl_budget
            )));
        }
        ensure_finite_f64(
            "CascadeRlConfig::offline_kl_budget_fraction",
            self.offline_kl_budget_fraction,
        )?;
        if self.offline_kl_budget_fraction <= 0.0 || self.offline_kl_budget_fraction >= 1.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CascadeRlConfig::offline_kl_budget_fraction must be in (0, 1), got {}",
                self.offline_kl_budget_fraction
            )));
        }
        ensure_finite_f64(
            "CascadeRlConfig::online_kl_beta_initial",
            self.online_kl_beta_initial,
        )?;
        ensure_finite_f64("CascadeRlConfig::online_kl_beta_max", self.online_kl_beta_max)?;
        if self.online_kl_beta_initial < 0.0
            || self.online_kl_beta_max < self.online_kl_beta_initial
        {
            return Err(FrameworkError::InvalidConfig(format!(
                "CascadeRlConfig online_kl_beta must satisfy 0 <= initial <= max, got [{}, {}]",
                self.online_kl_beta_initial, self.online_kl_beta_max
            )));
        }
        ensure_finite_f64("CascadeRlConfig::clip_low", self.clip_low)?;
        if self.clip_low <= 0.0 || self.clip_low >= 1.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CascadeRlConfig::clip_low must be in (0, 1), got {}",
                self.clip_low
            )));
        }
        ensure_finite_f64("CascadeRlConfig::clip_high", self.clip_high)?;
        if self.clip_high <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CascadeRlConfig::clip_high must be > 0, got {}",
                self.clip_high
            )));
        }
        Ok(())
    }
}

/// Explicit KL budget handoff receipt emitted when transitioning from Stage 1 to Stage 2.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeKlHandoff {
    /// Number of Stage 1 offline preference steps completed prior to handoff.
    pub offline_steps_completed: usize,
    /// Cumulative KL expended during Stage 1.
    pub offline_kl_spent: f64,
    /// Preference margin recorded on the final Stage 1 step.
    pub offline_final_margin: f64,
    /// Pairwise preference accuracy recorded on the final Stage 1 step.
    pub offline_final_accuracy: f64,
    /// Remaining KL budget transferred into Stage 2 (`(total_kl_budget - offline_kl_spent).max(0)`).
    pub online_kl_budget_allocated: f64,
    /// Initial Stage 2 GRPO KL penalty calibrated from the transferred KL budget.
    pub initial_online_kl_beta: f64,
}

/// Output of one Stage 1 Offline Preference Alignment step.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeOfflineStepOutput {
    /// 1-based unified orchestrator step index.
    pub step: usize,
    /// 1-based Stage 1 step index.
    pub offline_step: usize,
    /// Exact [`PreferenceLossOutput`] returned by `dpo_loss`.
    pub dpo: PreferenceLossOutput,
    /// Estimated non-negative KL expenditure for this offline step.
    pub step_kl: f64,
    /// Whether this step satisfied Stage 1 -> Stage 2 transition criteria and performed handoff.
    pub transitioned_to_online: bool,
    /// Populated when `transitioned_to_online == true`.
    pub handoff: Option<CascadeKlHandoff>,
    /// Structured scalar metrics emitted to callbacks.
    pub metrics: MetricMap,
}

/// Output of one Stage 2 Online Group-Relative RL step.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeOnlineStepOutput {
    /// 1-based unified orchestrator step index.
    pub step: usize,
    /// 1-based Stage 2 step index.
    pub online_step: usize,
    /// Group-normalized advantages assigned to each rollout.
    pub advantages: Vec<f32>,
    /// Per-rollout [`PolicyLossOutput`] returned by `grpo_loss_masked` (gradients scaled by `1 / N`).
    pub rollout_outputs: Vec<PolicyLossOutput>,
    /// Mean total GRPO loss across rollouts.
    pub mean_total_loss: f64,
    /// Mean policy surrogate loss across rollouts.
    pub mean_policy_loss: f64,
    /// Mean KL divergence across rollouts.
    pub mean_kl: f64,
    /// Mean ratio clip fraction across rollouts.
    pub mean_clip_fraction: f64,
    /// Mean raw rollout reward.
    pub mean_reward: f64,
    /// KL penalty coefficient `beta` used on this online step.
    pub active_online_kl_beta: f64,
    /// Remaining cumulative KL budget after this step.
    pub remaining_kl_budget: f64,
    /// Structured scalar metrics emitted to callbacks.
    pub metrics: MetricMap,
}

/// Unified telemetry snapshot across both Stage 1 (Offline) and Stage 2 (Online) of Cascade RL.
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeRlTelemetry {
    pub stage: CascadeRlStage,
    pub total_steps: usize,
    pub offline_steps: usize,
    pub online_steps: usize,
    pub offline_kl_spent: f64,
    pub online_kl_spent: f64,
    pub remaining_total_kl_budget: f64,
    pub active_online_kl_beta: f64,
    pub mean_offline_loss: f64,
    pub mean_offline_margin: f64,
    pub mean_offline_accuracy: f64,
    pub mean_online_loss: f64,
    pub mean_online_reward: f64,
    pub mean_online_kl: f64,
    pub handoff: Option<CascadeKlHandoff>,
}

/// InternVL3.5-style two-stage Cascade RL Orchestrator (`Offline Preference -> Online GRPO`).
pub struct CascadeRlOrchestrator {
    cfg: CascadeRlConfig,
    callbacks: CallbackChain,
    stage: CascadeRlStage,
    offline_steps: usize,
    online_steps: usize,
    offline_kl_spent: f64,
    online_kl_spent: f64,
    active_online_kl_beta: f64,
    mean_offline_loss: f64,
    mean_offline_margin: f64,
    mean_offline_accuracy: f64,
    last_offline_margin: f64,
    last_offline_accuracy: f64,
    mean_online_loss: f64,
    mean_online_reward: f64,
    mean_online_kl: f64,
    handoff: Option<CascadeKlHandoff>,
}

impl CascadeRlOrchestrator {
    /// Creates a new [`CascadeRlOrchestrator`] starting in [`CascadeRlStage::OfflinePreference`].
    pub fn new(cfg: CascadeRlConfig) -> FrameworkResult<Self> {
        cfg.validate()?;
        let initial_beta = cfg.online_kl_beta_initial;
        Ok(Self {
            cfg,
            callbacks: CallbackChain::new(),
            stage: CascadeRlStage::OfflinePreference,
            offline_steps: 0,
            online_steps: 0,
            offline_kl_spent: 0.0,
            online_kl_spent: 0.0,
            active_online_kl_beta: initial_beta,
            mean_offline_loss: 0.0,
            mean_offline_margin: 0.0,
            mean_offline_accuracy: 0.0,
            last_offline_margin: 0.0,
            last_offline_accuracy: 0.0,
            mean_online_loss: 0.0,
            mean_online_reward: 0.0,
            mean_online_kl: 0.0,
            handoff: None,
        })
    }

    /// Attaches a lifecycle callback receiving `TrainEvent::StepEnd` metrics on every step.
    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &CascadeRlConfig {
        &self.cfg
    }

    /// Returns the current stage (`OfflinePreference` or `OnlineGrpo`).
    pub fn stage(&self) -> CascadeRlStage {
        self.stage
    }

    /// Returns the Stage 1 -> Stage 2 KL budget handoff receipt if transition has occurred.
    pub fn handoff(&self) -> Option<&CascadeKlHandoff> {
        self.handoff.as_ref()
    }

    /// Returns a unified telemetry snapshot across Stage 1 and Stage 2.
    pub fn telemetry(&self) -> CascadeRlTelemetry {
        let remaining_total_kl_budget =
            (self.cfg.total_kl_budget - self.offline_kl_spent - self.online_kl_spent).max(0.0);
        CascadeRlTelemetry {
            stage: self.stage,
            total_steps: self.offline_steps + self.online_steps,
            offline_steps: self.offline_steps,
            online_steps: self.online_steps,
            offline_kl_spent: self.offline_kl_spent,
            online_kl_spent: self.online_kl_spent,
            remaining_total_kl_budget,
            active_online_kl_beta: self.active_online_kl_beta,
            mean_offline_loss: self.mean_offline_loss,
            mean_offline_margin: self.mean_offline_margin,
            mean_offline_accuracy: self.mean_offline_accuracy,
            mean_online_loss: self.mean_online_loss,
            mean_online_reward: self.mean_online_reward,
            mean_online_kl: self.mean_online_kl,
            handoff: self.handoff.clone(),
        }
    }

    fn compute_handoff_receipt(
        &self,
        offline_steps_completed: usize,
        offline_kl_spent: f64,
        final_margin: f64,
        final_accuracy: f64,
    ) -> CascadeKlHandoff {
        let online_budget = (self.cfg.total_kl_budget - offline_kl_spent).max(0.0);
        let nominal_online_budget =
            self.cfg.total_kl_budget * (1.0 - self.cfg.offline_kl_budget_fraction);
        let calibrated_beta = if online_budget < nominal_online_budget {
            let tightness = nominal_online_budget / online_budget.max(1e-6);
            (self.cfg.online_kl_beta_initial * tightness).min(self.cfg.online_kl_beta_max)
        } else {
            self.cfg.online_kl_beta_initial
        };
        CascadeKlHandoff {
            offline_steps_completed,
            offline_kl_spent,
            offline_final_margin: final_margin,
            offline_final_accuracy: final_accuracy,
            online_kl_budget_allocated: online_budget,
            initial_online_kl_beta: calibrated_beta,
        }
    }

    /// Manually forces Stage 1 -> Stage 2 handoff using current KL expenditure.
    pub fn force_transition_to_online(&mut self) -> FrameworkResult<CascadeKlHandoff> {
        if self.stage == CascadeRlStage::OnlineGrpo {
            return Err(FrameworkError::InvalidConfig(
                "CascadeRlOrchestrator is already in OnlineGrpo stage".to_owned(),
            ));
        }
        let receipt = self.compute_handoff_receipt(
            self.offline_steps,
            self.offline_kl_spent,
            self.last_offline_margin,
            self.last_offline_accuracy,
        );
        self.active_online_kl_beta = receipt.initial_online_kl_beta;
        self.stage = CascadeRlStage::OnlineGrpo;
        self.handoff = Some(receipt.clone());
        Ok(receipt)
    }

    /// Executes one Stage 1 Offline Preference Alignment step using `dpo_loss`, updates KL
    /// expenditure, and performs explicit KL budget handoff to Stage 2 once transition
    /// criteria (`min_offline_steps`, `target_margin`, or offline KL cap) are met.
    pub fn step_offline_preference(
        &mut self,
        policy_chosen_logp: &[f32],
        policy_rejected_logp: &[f32],
        ref_chosen_logp: Option<&[f32]>,
        ref_rejected_logp: Option<&[f32]>,
    ) -> FrameworkResult<CascadeOfflineStepOutput> {
        const CTX: &str = "CascadeRlOrchestrator::step_offline_preference";
        if self.stage != CascadeRlStage::OfflinePreference {
            return Err(FrameworkError::InvalidConfig(format!(
                "{CTX}: already transitioned to OnlineGrpo stage"
            )));
        }

        let dpo = dpo_loss(
            policy_chosen_logp,
            policy_rejected_logp,
            ref_chosen_logp,
            ref_rejected_logp,
            self.cfg.dpo_beta,
            self.cfg.dpo_loss_kind,
        )?;

        // Compute non-negative KL expenditure when reference log-probs are available.
        let step_kl = if !matches!(self.cfg.dpo_loss_kind, DpoLossKind::SimPo { .. }) {
            if let (Some(rc), Some(rr)) = (ref_chosen_logp, ref_rejected_logp) {
                let n = policy_chosen_logp.len() as f64;
                let mut sum_kl = 0.0;
                for i in 0..policy_chosen_logp.len() {
                    let kl_c = kl_divergence(
                        policy_chosen_logp[i] as f64,
                        rc[i] as f64,
                        self.cfg.kl_estimator,
                    )
                    .max(0.0);
                    let kl_r = kl_divergence(
                        policy_rejected_logp[i] as f64,
                        rr[i] as f64,
                        self.cfg.kl_estimator,
                    )
                    .max(0.0);
                    sum_kl += 0.5 * (kl_c + kl_r);
                }
                ensure_finite_f64("CascadeRlOrchestrator::step_kl", sum_kl / n)?
            } else {
                0.0
            }
        } else {
            0.0
        };

        let next_offline_steps = self.offline_steps + 1;
        let next_total_steps = next_offline_steps + self.online_steps;
        let next_offline_kl_spent = ensure_finite_f64(
            "CascadeRlOrchestrator::offline_kl_spent",
            self.offline_kl_spent + step_kl,
        )?;

        let offline_kl_cap = self.cfg.total_kl_budget * self.cfg.offline_kl_budget_fraction;
        let reached_min = next_offline_steps >= self.cfg.min_offline_steps;
        let reached_max = self
            .cfg
            .max_offline_steps
            .is_some_and(|mx| next_offline_steps >= mx);
        let reached_margin = self
            .cfg
            .target_margin
            .is_some_and(|target| dpo.margin_mean >= target);
        let reached_kl_cap = next_offline_kl_spent >= offline_kl_cap;

        let should_transition = reached_kl_cap
            || reached_max
            || match self.cfg.transition_policy {
                CascadeTransitionPolicy::Either => reached_min || reached_margin,
                CascadeTransitionPolicy::Both => {
                    if self.cfg.target_margin.is_some() {
                        reached_min && reached_margin
                    } else {
                        reached_min
                    }
                }
            };

        let handoff = if should_transition {
            Some(self.compute_handoff_receipt(
                next_offline_steps,
                next_offline_kl_spent,
                dpo.margin_mean,
                dpo.accuracy,
            ))
        } else {
            None
        };

        let remaining_budget =
            (self.cfg.total_kl_budget - next_offline_kl_spent - self.online_kl_spent).max(0.0);

        let mut metrics = MetricMap::new();
        metrics.insert("cascade_rl/stage", 1.0);
        metrics.insert("cascade_rl/offline_loss", dpo.loss);
        metrics.insert("cascade_rl/offline_margin", dpo.margin_mean);
        metrics.insert("cascade_rl/offline_accuracy", dpo.accuracy);
        metrics.insert("cascade_rl/offline_step_kl", step_kl);
        metrics.insert("cascade_rl/offline_kl_spent", next_offline_kl_spent);
        metrics.insert("cascade_rl/remaining_kl_budget", remaining_budget);
        metrics.insert(
            "cascade_rl/transitioned",
            if should_transition { 1.0 } else { 0.0 },
        );
        ensure_finite_metrics(CTX, &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_total_steps,
            metrics: &metrics,
        })?;

        // Commit state atomically.
        self.offline_steps = next_offline_steps;
        self.offline_kl_spent = next_offline_kl_spent;
        let inv_off = 1.0 / (self.offline_steps as f64);
        self.mean_offline_loss += (dpo.loss - self.mean_offline_loss) * inv_off;
        self.mean_offline_margin += (dpo.margin_mean - self.mean_offline_margin) * inv_off;
        self.mean_offline_accuracy += (dpo.accuracy - self.mean_offline_accuracy) * inv_off;
        self.last_offline_margin = dpo.margin_mean;
        self.last_offline_accuracy = dpo.accuracy;

        if let Some(ref receipt) = handoff {
            self.stage = CascadeRlStage::OnlineGrpo;
            self.active_online_kl_beta = receipt.initial_online_kl_beta;
            self.handoff = Some(receipt.clone());
        }

        Ok(CascadeOfflineStepOutput {
            step: next_total_steps,
            offline_step: next_offline_steps,
            dpo,
            step_kl,
            transitioned_to_online: should_transition,
            handoff,
            metrics,
        })
    }

    /// Executes one Stage 2 Online Group-Relative RL step using `grpo_loss_masked`
    /// over group rollouts with adaptive KL budget regulation.
    #[allow(clippy::too_many_arguments)]
    pub fn step_online_grpo(
        &mut self,
        group_ids: &[u64],
        rewards: &[f32],
        new_log_probs: &[&[f32]],
        old_log_probs: &[&[f32]],
        ref_log_probs: Option<&[&[f32]]>,
        loss_masks: Option<&[&[u8]]>,
    ) -> FrameworkResult<CascadeOnlineStepOutput> {
        const CTX: &str = "CascadeRlOrchestrator::step_online_grpo";
        if self.stage != CascadeRlStage::OnlineGrpo {
            return Err(FrameworkError::InvalidConfig(format!(
                "{CTX}: still in OfflinePreference stage (complete Stage 1 or call force_transition_to_online)"
            )));
        }

        let n = group_ids.len();
        if n == 0 {
            return Err(FrameworkError::EmptyBatch(CTX));
        }
        if rewards.len() != n || new_log_probs.len() != n || old_log_probs.len() != n {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{n} group rollouts"),
                actual: format!(
                    "rewards={}, new_lp={}, old_lp={}",
                    rewards.len(),
                    new_log_probs.len(),
                    old_log_probs.len()
                ),
            });
        }
        if let Some(refs) = ref_log_probs {
            if refs.len() != n {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{n} ref_log_probs slices"),
                    actual: format!("{}", refs.len()),
                });
            }
        }
        if let Some(masks) = loss_masks {
            if masks.len() != n {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{n} loss_masks slices"),
                    actual: format!("{}", masks.len()),
                });
            }
        }
        ensure_finite_f32("CascadeRlOrchestrator::rewards", rewards)?;

        let normalizer = if self.cfg.use_dr_grpo {
            GrpoGroupNormalizer::dr_grpo()
        } else {
            GrpoGroupNormalizer::standard()
        };
        let advantages = normalizer.compute(group_ids, rewards)?;

        let beta_used = self.active_online_kl_beta;
        let inv_n = 1.0 / (n as f64);

        let mut rollout_outputs = Vec::with_capacity(n);
        let mut total_loss_acc = 0.0;
        let mut policy_loss_acc = 0.0;
        let mut kl_acc = 0.0;
        let mut clip_acc = 0.0;
        let mut reward_acc = 0.0;

        for i in 0..n {
            let seq_len = new_log_probs[i].len();
            let adv_vec = vec![advantages[i]; seq_len];
            let ref_slice = ref_log_probs.map(|r| r[i]);
            let mask_slice = loss_masks.map(|m| m[i]);

            let mut out = grpo_loss_masked(
                new_log_probs[i],
                old_log_probs[i],
                ref_slice,
                &adv_vec,
                mask_slice,
                self.cfg.clip_low,
                self.cfg.clip_high,
                beta_used,
                self.cfg.kl_estimator,
            )?;

            total_loss_acc += out.total_loss;
            policy_loss_acc += out.policy_loss;
            kl_acc += out.kl_loss;
            clip_acc += out.clip_fraction;
            reward_acc += rewards[i] as f64;

            for g in &mut out.log_prob_grads {
                *g *= inv_n as f32;
            }
            rollout_outputs.push(out);
        }

        let mean_total_loss =
            ensure_finite_f64("CascadeRlOrchestrator::mean_total_loss", total_loss_acc * inv_n)?;
        let mean_policy_loss = ensure_finite_f64(
            "CascadeRlOrchestrator::mean_policy_loss",
            policy_loss_acc * inv_n,
        )?;
        let mean_kl = ensure_finite_f64("CascadeRlOrchestrator::mean_kl", kl_acc * inv_n)?;
        let mean_clip_fraction = ensure_finite_f64(
            "CascadeRlOrchestrator::mean_clip_fraction",
            clip_acc * inv_n,
        )?;
        let mean_reward =
            ensure_finite_f64("CascadeRlOrchestrator::mean_reward", reward_acc * inv_n)?;

        let next_online_steps = self.online_steps + 1;
        let next_total_steps = self.offline_steps + next_online_steps;
        let next_online_kl_spent = ensure_finite_f64(
            "CascadeRlOrchestrator::online_kl_spent",
            self.online_kl_spent + mean_kl.max(0.0),
        )?;
        let remaining_kl_budget =
            (self.cfg.total_kl_budget - self.offline_kl_spent - next_online_kl_spent).max(0.0);

        // Adaptive online KL beta scaling as remaining Stage 2 KL budget tightens.
        let allocated_online = self
            .handoff
            .as_ref()
            .map_or(self.cfg.total_kl_budget, |h| h.online_kl_budget_allocated);
        let next_online_beta = if allocated_online > 1e-9 && remaining_kl_budget < 0.5 * allocated_online
        {
            let ratio = (0.5 * allocated_online) / remaining_kl_budget.max(1e-6);
            let base = self
                .handoff
                .as_ref()
                .map_or(self.cfg.online_kl_beta_initial, |h| h.initial_online_kl_beta);
            (base * ratio).min(self.cfg.online_kl_beta_max)
        } else {
            beta_used
        };

        let mut metrics = MetricMap::new();
        metrics.insert("cascade_rl/stage", 2.0);
        metrics.insert("cascade_rl/online_loss", mean_total_loss);
        metrics.insert("cascade_rl/online_policy_loss", mean_policy_loss);
        metrics.insert("cascade_rl/online_kl", mean_kl);
        metrics.insert("cascade_rl/online_clip_fraction", mean_clip_fraction);
        metrics.insert("cascade_rl/online_reward_mean", mean_reward);
        metrics.insert("cascade_rl/active_online_kl_beta", beta_used);
        metrics.insert("cascade_rl/online_kl_spent", next_online_kl_spent);
        metrics.insert("cascade_rl/remaining_kl_budget", remaining_kl_budget);
        ensure_finite_metrics(CTX, &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_total_steps,
            metrics: &metrics,
        })?;

        // Commit state atomically.
        self.online_steps = next_online_steps;
        self.online_kl_spent = next_online_kl_spent;
        self.active_online_kl_beta = next_online_beta;
        let inv_on = 1.0 / (self.online_steps as f64);
        self.mean_online_loss += (mean_total_loss - self.mean_online_loss) * inv_on;
        self.mean_online_reward += (mean_reward - self.mean_online_reward) * inv_on;
        self.mean_online_kl += (mean_kl - self.mean_online_kl) * inv_on;

        Ok(CascadeOnlineStepOutput {
            step: next_total_steps,
            online_step: next_online_steps,
            advantages,
            rollout_outputs,
            mean_total_loss,
            mean_policy_loss,
            mean_kl,
            mean_clip_fraction,
            mean_reward,
            active_online_kl_beta: beta_used,
            remaining_kl_budget,
            metrics,
        })
    }
}
