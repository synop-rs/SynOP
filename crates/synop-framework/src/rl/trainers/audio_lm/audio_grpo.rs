//! Multi-Codebook Audio Language Model GRPO Trainer (`AudioLmGrpoTrainer`).
//!
//! Designed for Speech LLMs / Codec-LMs / Full-Duplex Omni models combining text
//! tokens + multi-layer RVQ semantic/acoustic codebooks, multi-axis audio rewards (ASR WER/CER, UTMOS,
//! speaker similarity), and duplex audio-text alignment regularization.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::rl::advantage::{GrpoGroupNormalizer, RlooEstimator};
use crate::distill::losses::audio_text_alignment_loss;
use crate::core::numeric::{ensure_finite_f64, ensure_finite_metrics, ensure_finite_scalar};
use crate::rl::losses::{rvq_multi_codebook_grpo_loss, KlEstimator};
use crate::rl::space::{AudioLmRollout, RolloutPrompt};
use crate::rl::spi::{PolicyBackend, ReferencePolicy, RewardFn, RolloutBackend, WeightSyncPort};
use crate::rl::trainers::llm::GrpoAdvantageKind;

#[derive(Debug, Clone, PartialEq)]
pub struct AudioLmGrpoConfig {
    pub train: TrainConfig,
    pub group_size: usize,
    pub ppo_epochs: usize,
    pub clip_low: f64,
    pub clip_high: f64,
    pub kl_beta: f64,
    pub kl_estimator: KlEstimator,
    pub advantage_kind: GrpoAdvantageKind,
    /// Loss weight on the text / transcript token channel.
    pub text_weight: f64,
    /// Per-RVQ-codebook loss weights (e.g. `[1.0, 0.5, 0.25, 0.25]` for semantic + acoustic layers).
    pub codebook_weights: Vec<f64>,
    /// Duplex audio-text speech-rate alignment penalty weight (`0.0` disables).
    pub alignment_penalty_weight: f64,
    pub min_frames_per_tok: f64,
    pub max_frames_per_tok: f64,
}

impl Default for AudioLmGrpoConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            group_size: 4,
            ppo_epochs: 1,
            clip_low: 0.2,
            clip_high: 0.2,
            kl_beta: 0.04,
            kl_estimator: KlEstimator::K3,
            advantage_kind: GrpoAdvantageKind::StandardGrpo,
            text_weight: 1.0,
            codebook_weights: vec![1.0, 0.5, 0.25, 0.25],
            alignment_penalty_weight: 0.05,
            min_frames_per_tok: 1.0,
            max_frames_per_tok: 8.0,
        }
    }
}

/// Exact Levenshtein word edit distance reward `-WER` in `(-inf, 0.0]`.
///
/// Computes `WER = edit_distance(reference_words, hypothesis_words) / max(|reference_words|, 1)`:
/// - Exact match (including both empty) returns `0.0`.
/// - Non-empty hypothesis against empty reference returns `-(hypothesis_words.len() as f64)`.
/// - Substitutions, deletions, and insertions each cost `1`; excess insertions can yield
///   rewards strictly below `-1.0`.
pub fn negative_wer_reward(reference_words: &[&str], hypothesis_words: &[&str]) -> f64 {
    let r_len = reference_words.len();
    let h_len = hypothesis_words.len();
    if r_len == 0 && h_len == 0 {
        return 0.0;
    }
    if r_len == 0 {
        return -(h_len as f64);
    }
    if h_len == 0 {
        return -1.0;
    }

    let mut prev: Vec<usize> = (0..=h_len).collect();
    let mut curr = vec![0usize; h_len + 1];

    for (i, &ref_w) in reference_words.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &hyp_w) in hypothesis_words.iter().enumerate() {
            let sub_cost = usize::from(ref_w != hyp_w);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + sub_cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let edit_dist = prev[h_len];
    if edit_dist == 0 {
        0.0
    } else {
        -((edit_dist as f64) / (r_len as f64))
    }
}

/// Helper to unflatten `[text..., cb0..., cb1..., ...]` back into `(text_slice, Vec<cb_slices>)`.
pub(crate) fn unflatten_audio_log_probs(
    aud: &AudioLmRollout,
    flat: &[f32],
) -> FrameworkResult<(Vec<f32>, Vec<Vec<f32>>)> {
    let text_len = aud.text_old_log_probs.len();
    let cb_lens: Vec<usize> = aud.codebook_old_log_probs.iter().map(Vec::len).collect();
    let expected = text_len + cb_lens.iter().sum::<usize>();
    if flat.len() != expected {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{expected} flattened audio LM log_probs (text={text_len}, cbs={cb_lens:?})"),
            actual: format!("{}", flat.len()),
        });
    }
    let text = flat[..text_len].to_vec();
    let mut cbs = Vec::with_capacity(cb_lens.len());
    let mut offset = text_len;
    for len in cb_lens {
        cbs.push(flat[offset..offset + len].to_vec());
        offset += len;
    }
    Ok((text, cbs))
}

pub struct AudioLmGrpoTrainer<P: PolicyBackend> {
    config: AudioLmGrpoConfig,
    policy: P,
    rollout: Arc<dyn RolloutBackend>,
    reward_fn: Arc<dyn RewardFn>,
    ref_policy: Option<Arc<dyn ReferencePolicy>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> AudioLmGrpoTrainer<P> {
    pub fn new(
        config: AudioLmGrpoConfig,
        policy: P,
        rollout: Arc<dyn RolloutBackend>,
        reward_fn: Arc<dyn RewardFn>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
        if config.group_size == 0 || config.ppo_epochs == 0 {
            return Err(FrameworkError::InvalidConfig(
                "AudioLmGrpoConfig group_size and ppo_epochs must be >= 1".to_owned(),
            ));
        }
        Ok(Self {
            config,
            policy,
            rollout,
            reward_fn,
            ref_policy: None,
            weight_sync: None,
            callbacks: CallbackChain::new(),
            step: 0,
        })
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
            return Err(FrameworkError::EmptyBatch("AudioLmGrpoTrainer::train_step"));
        }

        let samples = self.rollout.generate(prompts, self.config.group_size)?;
        if samples.is_empty() {
            return Err(FrameworkError::EmptyBatch("AudioLmGrpoTrainer rollout empty"));
        }
        let outcomes = self.reward_fn.score(&samples)?;
        if outcomes.len() != samples.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} reward outcomes", samples.len()),
                actual: format!("{}", outcomes.len()),
            });
        }

        let mut group_ids = Vec::with_capacity(samples.len());
        let mut shaped_rewards = Vec::with_capacity(samples.len());
        let mut raw_reward_sum = 0.0;
        let mut align_pen_sum = 0.0;
        let mut mean_duration = 0.0;
        let mut mean_codebooks = 0.0;

        for (s, out) in samples.iter().zip(outcomes.iter()) {
            let aud = s.as_audio_lm().ok_or_else(|| {
                FrameworkError::InvalidConfig(
                    "AudioLmGrpoTrainer requires SamplePayload::AudioLm samples".to_owned(),
                )
            })?;
            let align_pen = ensure_finite_f64(
                "AudioLmGrpoTrainer::align_pen",
                audio_text_alignment_loss(
                    &aud.alignment_spans,
                    self.config.min_frames_per_tok,
                    self.config.max_frames_per_tok,
                ),
            )?;
            let raw_score = ensure_finite_scalar("AudioLmGrpoTrainer::reward", out.score)?;
            let r = (raw_score as f64) - self.config.alignment_penalty_weight * align_pen;
            group_ids.push(s.group_id);
            shaped_rewards.push(r as f32);
            raw_reward_sum += out.score as f64;
            align_pen_sum += align_pen;
            mean_duration += aud.duration_sec() as f64;
            mean_codebooks += aud.num_codebooks() as f64;
        }

        let inv_n = 1.0 / (samples.len() as f64);
        let advantages = match self.config.advantage_kind {
            GrpoAdvantageKind::StandardGrpo => {
                GrpoGroupNormalizer::standard().compute(&group_ids, &shaped_rewards)?
            }
            GrpoAdvantageKind::DrGrpo => {
                GrpoGroupNormalizer::dr_grpo().compute(&group_ids, &shaped_rewards)?
            }
            GrpoAdvantageKind::Rloo => RlooEstimator.compute(&group_ids, &shaped_rewards)?,
        };

        let ref_lps = match &self.ref_policy {
            Some(rp) => Some(rp.ref_log_probs(&samples)?),
            None => None,
        };

        let mut last_loss = 0.0;
        let mut last_kl = 0.0;
        let mut last_clip = 0.0;
        let mut last_grad_norm = 0.0;

        for _ in 0..self.config.ppo_epochs {
            let new_lps = self.policy.compute_log_probs(&samples)?;
            let mut loss_acc = 0.0;
            let mut kl_acc = 0.0;
            let mut clip_acc = 0.0;
            let mut grads = Vec::with_capacity(samples.len());

            for (i, s) in samples.iter().enumerate() {
                let aud = s.as_audio_lm().ok_or_else(|| {
                    FrameworkError::InvalidConfig(
                        "AudioLmGrpoTrainer requires SamplePayload::AudioLm samples".to_owned(),
                    )
                })?;
                let (new_text, new_cbs) = unflatten_audio_log_probs(aud, &new_lps[i])?;
                let (ref_text_opt, ref_cbs_opt) = if let Some(ref_all) = &ref_lps {
                    let (rt, rc) = unflatten_audio_log_probs(aud, &ref_all[i])?;
                    (Some(rt), Some(rc))
                } else {
                    (
                        aud.text_ref_log_probs.clone(),
                        aud.codebook_ref_log_probs.clone(),
                    )
                };

                let out = rvq_multi_codebook_grpo_loss(
                    &new_text,
                    &aud.text_old_log_probs,
                    ref_text_opt.as_deref(),
                    &new_cbs,
                    &aud.codebook_old_log_probs,
                    ref_cbs_opt.as_deref(),
                    self.config.text_weight,
                    &self.config.codebook_weights,
                    advantages[i],
                    self.config.clip_low,
                    self.config.clip_high,
                    self.config.kl_beta,
                    self.config.kl_estimator,
                )?;
                loss_acc += out.total_loss;
                kl_acc += out.kl_loss;
                clip_acc += out.clip_fraction;
                grads.push(out.log_prob_grads);
            }

            last_loss = loss_acc * inv_n;
            last_kl = kl_acc * inv_n;
            last_clip = clip_acc * inv_n;
            for g in &mut grads {
                for v in g.iter_mut() {
                    *v *= inv_n as f32;
                }
            }
            last_grad_norm = ensure_finite_f64(
                "AudioLmGrpoTrainer::grad_norm",
                self.policy.apply_step(
                    &samples,
                    &grads,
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
        metrics.insert("audio_lm_grpo/loss", last_loss);
        metrics.insert("audio_lm_grpo/kl", last_kl);
        metrics.insert("audio_lm_grpo/clip_fraction", last_clip);
        metrics.insert("audio_lm_grpo/raw_reward_mean", raw_reward_sum * inv_n);
        metrics.insert("audio_lm_grpo/alignment_penalty", align_pen_sum * inv_n);
        metrics.insert("audio_lm_grpo/mean_duration_sec", mean_duration * inv_n);
        metrics.insert("audio_lm_grpo/mean_codebooks", mean_codebooks * inv_n);
        metrics.insert("train/grad_norm", last_grad_norm);
        ensure_finite_metrics("AudioLmGrpoTrainer::train_step", &metrics)?;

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
