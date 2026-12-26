//! On-Policy Distillation / Generalized Knowledge Distillation (`OpdTrainer`).
//!
//! Supports pure On-Policy Distillation (Reverse-KL / Forward-KL / Generalized JSD / Skew-KL)
//! AND hybrid **OPD + RLVR** (combining dense teacher log-ratio supervision with sparse
//! verifier rewards) across text LLMs, image/video trajectories, and audio LMs.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::rl::advantage::GrpoGroupNormalizer;
use crate::core::numeric::ensure_finite_metrics;
use crate::rl::losses::{grpo_loss, KlEstimator};
use crate::distill::losses::{opd_divergence_loss, opd_hybrid_advantage, OpdDivergenceKind};
use crate::rl::space::{RolloutPrompt, SamplePayload};
use crate::rl::spi::{PolicyBackend, RewardFn, RolloutBackend, TeacherPolicy, WeightSyncPort};

#[derive(Debug, Clone, PartialEq)]
pub struct OpdConfig {
    pub train: TrainConfig,
    pub group_size: usize,
    pub divergence: OpdDivergenceKind,
    /// Weight on pure divergence gradient (`d(D(pi_s || pi_t)) / d(log pi_s)`).
    pub distill_weight: f64,
    /// Optional weight on hybrid RLVR/OPD advantage-clipped surrogate (`0.0` = pure OPD).
    pub rl_weight: f64,
    pub clip_range: f64,
}

impl Default for OpdConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            group_size: 2,
            divergence: OpdDivergenceKind::ReverseKl,
            distill_weight: 1.0,
            rl_weight: 0.0,
            clip_range: 0.2,
        }
    }
}

pub struct OpdTrainer<P: PolicyBackend> {
    config: OpdConfig,
    student: P,
    rollout: Arc<dyn RolloutBackend>,
    teacher: Arc<dyn TeacherPolicy>,
    reward_fn: Option<Arc<dyn RewardFn>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> OpdTrainer<P> {
    pub fn new(
        config: OpdConfig,
        student: P,
        rollout: Arc<dyn RolloutBackend>,
        teacher: Arc<dyn TeacherPolicy>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
        if config.group_size == 0 {
            return Err(FrameworkError::InvalidConfig(
                "OpdConfig::group_size must be >= 1".to_owned(),
            ));
        }
        Ok(Self {
            config,
            student,
            rollout,
            teacher,
            reward_fn: None,
            weight_sync: None,
            callbacks: CallbackChain::new(),
            step: 0,
        })
    }

    pub fn with_reward_fn(mut self, rf: Arc<dyn RewardFn>) -> Self {
        self.reward_fn = Some(rf);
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

    pub fn student(&self) -> &P {
        &self.student
    }

    /// Runs one on-policy distillation step:
    /// student rollout -> teacher scoring (+ optional RLVR reward) -> divergence + optional
    /// hybrid clipped update -> optional `WeightSyncPort` cutover.
    pub fn train_step(&mut self, prompts: &[RolloutPrompt]) -> FrameworkResult<StepSummary> {
        if prompts.is_empty() {
            return Err(FrameworkError::EmptyBatch("OpdTrainer::train_step"));
        }

        let samples = self.rollout.generate(prompts, self.config.group_size)?;
        if samples.is_empty() {
            return Err(FrameworkError::EmptyBatch("OpdTrainer rollout empty"));
        }

        let teacher_lps = self.teacher.teacher_log_probs(&samples)?;
        let student_lps = self.student.compute_log_probs(&samples)?;
        if teacher_lps.len() != samples.len() || student_lps.len() != samples.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} log_prob vectors", samples.len()),
                actual: format!(
                    "teacher={}, student={}",
                    teacher_lps.len(),
                    student_lps.len()
                ),
            });
        }

        // Optional RLVR rewards for hybrid OPD + RLVR.
        let (rl_advantages, reward_mean) = if let Some(rf) = &self.reward_fn {
            let outcomes = rf.score(&samples)?;
            let rewards: Vec<f32> = outcomes.iter().map(|o| o.score).collect();
            let gids: Vec<u64> = samples.iter().map(|s| s.group_id).collect();
            let r_mean = rewards.iter().map(|&r| r as f64).sum::<f64>() / (rewards.len() as f64);
            let adv = GrpoGroupNormalizer::standard().compute(&gids, &rewards)?;
            (Some(adv), Some(r_mean))
        } else {
            (None, None)
        };

        let inv_n = 1.0 / (samples.len() as f64);
        let mut distill_loss_acc = 0.0;
        let mut rl_loss_acc = 0.0;
        let mut mean_log_ratio_acc = 0.0;
        let mut sample_grads = Vec::with_capacity(samples.len());

        for (i, sample) in samples.iter().enumerate() {
            let opd_out = opd_divergence_loss(
                &student_lps[i],
                &teacher_lps[i],
                None,
                self.config.divergence,
            )?;
            distill_loss_acc += opd_out.loss;
            mean_log_ratio_acc += opd_out.mean_log_ratio;

            let mut combined_g: Vec<f32> = opd_out
                .student_log_prob_grads
                .into_iter()
                .map(|g| g * (self.config.distill_weight as f32))
                .collect();

            if self.config.rl_weight > 0.0 {
                let rl_adv = rl_advantages.as_ref().map_or(0.0, |a| a[i]);
                let hybrid_adv = opd_hybrid_advantage(
                    &student_lps[i],
                    &teacher_lps[i],
                    rl_adv,
                    self.config.rl_weight,
                    self.config.distill_weight * 0.25,
                )?;
                let old_owned: Vec<f32>;
                let old_lp: &[f32] = match &sample.payload {
                    SamplePayload::Tokens(t) => &t.old_log_probs,
                    SamplePayload::Agentic(ag) => &ag.old_log_probs,
                    SamplePayload::Denoising(d) => &d.step_log_probs,
                    SamplePayload::Video(v) => &v.chunk_log_probs,
                    SamplePayload::AudioLm(a) => {
                        old_owned = a.flatten_old_log_probs();
                        &old_owned
                    }
                    SamplePayload::Control(c) => {
                        old_owned = vec![c.log_prob];
                        &old_owned
                    }
                    SamplePayload::ActionChunk(ac) => {
                        old_owned = vec![ac.log_prob];
                        &old_owned
                    }
                    SamplePayload::WorldImagination(w) => &w.log_probs,
                };
                let grpo_out = grpo_loss(
                    &student_lps[i],
                    old_lp,
                    None,
                    &hybrid_adv,
                    self.config.clip_range,
                    self.config.clip_range,
                    0.0,
                    KlEstimator::K3,
                )?;
                rl_loss_acc += grpo_out.total_loss;
                for (dst, &src) in combined_g.iter_mut().zip(grpo_out.log_prob_grads.iter()) {
                    *dst += (self.config.rl_weight as f32) * src;
                }
            }

            for g in &mut combined_g {
                *g *= inv_n as f32;
            }
            sample_grads.push(combined_g);
        }

        let distill_loss = distill_loss_acc * inv_n;
        let rl_loss = rl_loss_acc * inv_n;
        let total_loss = self.config.distill_weight * distill_loss + self.config.rl_weight * rl_loss;

        let grad_norm = self.student.apply_step(
            &samples,
            &sample_grads,
            self.config.train.learning_rate,
            self.config.train.max_grad_norm,
        )?;
        self.step += 1;

        let mut gen = self.student.weight_generation();
        if let (Some(every), Some(port)) = (self.config.train.weight_sync_every, &self.weight_sync) {
            if every > 0 && self.step % every == 0 {
                let params = self.student.snapshot_params()?;
                let receipt = port.sync_weights(gen, &params)?;
                gen = receipt.generation;
                let _ = self.callbacks.emit(TrainEvent::WeightSync {
                    step: self.step,
                    generation: gen,
                })?;
            }
        }

        let mut metrics = MetricMap::new();
        metrics.insert("opd/loss", total_loss);
        metrics.insert("opd/distill_loss", distill_loss);
        metrics.insert("opd/rl_loss", rl_loss);
        metrics.insert("opd/mean_log_ratio", mean_log_ratio_acc * inv_n);
        if let Some(rm) = reward_mean {
            metrics.insert("opd/reward_mean", rm);
        }
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("OpdTrainer::train_step", &metrics)?;

        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: self.step,
            metrics: &metrics,
        })?;

        Ok(StepSummary {
            step: self.step,
            loss: total_loss,
            grad_norm,
            weight_generation: gen,
            metrics,
        })
    }
}
