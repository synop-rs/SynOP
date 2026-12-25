//! On-Policy Distillation Trainer for Audio Language Models (`AudioLmOpdTrainer`).
//!
//! Supports two production Speech/Audio LM distillation regimes:
//! 1. **`SpeechToSpeech`**: distills both text and multi-codebook RVQ audio streams from
//!    a larger teacher Audio LM with per-codebook divergence weighting.
//! 2. **`TextTeacherToAudioStudent`**: cross-modal OPD where a strong **text-only LLM
//!    teacher** supervises the text/semantic channel while an acoustic `ReferencePolicy`
//!    anchors acoustic RVQ codebooks `1..Q-1` to preserve voice naturalness & speaker identity.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap, TrainConfig};
use crate::core::trainer::StepSummary;
use crate::core::numeric::ensure_finite_metrics;
use crate::distill::losses::{opd_divergence_loss, OpdDivergenceKind};
use crate::rl::space::RolloutPrompt;
use crate::rl::spi::{PolicyBackend, ReferencePolicy, RolloutBackend, TeacherPolicy, WeightSyncPort};
use crate::rl::trainers::audio_lm::audio_grpo::unflatten_audio_log_probs;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioLmOpdMode {
    /// Teacher is a full Audio LM providing text + RVQ codebook log-probs.
    #[default]
    SpeechToSpeech,
    /// Cross-modal OPD: text-only LLM teacher scores `text_ids`, while acoustic RVQ
    /// codebooks are anchored to a frozen acoustic `ReferencePolicy` (or `old_log_probs`).
    TextTeacherToAudioStudent,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioLmOpdConfig {
    pub train: TrainConfig,
    pub group_size: usize,
    pub mode: AudioLmOpdMode,
    pub divergence: OpdDivergenceKind,
    pub text_weight: f64,
    pub codebook_weights: Vec<f64>,
    /// Anchor KL weight on acoustic codebooks during `TextTeacherToAudioStudent` cross-modal OPD.
    pub acoustic_anchor_weight: f64,
}

impl Default for AudioLmOpdConfig {
    fn default() -> Self {
        Self {
            train: TrainConfig::default(),
            group_size: 2,
            mode: AudioLmOpdMode::SpeechToSpeech,
            divergence: OpdDivergenceKind::ReverseKl,
            text_weight: 1.0,
            codebook_weights: vec![1.0, 0.5, 0.25, 0.25],
            acoustic_anchor_weight: 0.2,
        }
    }
}

pub struct AudioLmOpdTrainer<P: PolicyBackend> {
    config: AudioLmOpdConfig,
    student: P,
    rollout: Arc<dyn RolloutBackend>,
    teacher: Arc<dyn TeacherPolicy>,
    acoustic_ref: Option<Arc<dyn ReferencePolicy>>,
    weight_sync: Option<Arc<dyn WeightSyncPort>>,
    callbacks: CallbackChain,
    step: usize,
}

impl<P: PolicyBackend> AudioLmOpdTrainer<P> {
    pub fn new(
        config: AudioLmOpdConfig,
        student: P,
        rollout: Arc<dyn RolloutBackend>,
        teacher: Arc<dyn TeacherPolicy>,
    ) -> FrameworkResult<Self> {
        config.train.validate()?;
        Ok(Self {
            config,
            student,
            rollout,
            teacher,
            acoustic_ref: None,
            weight_sync: None,
            callbacks: CallbackChain::new(),
            step: 0,
        })
    }

    pub fn with_acoustic_ref(mut self, rp: Arc<dyn ReferencePolicy>) -> Self {
        self.acoustic_ref = Some(rp);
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

    pub fn train_step(&mut self, prompts: &[RolloutPrompt]) -> FrameworkResult<StepSummary> {
        if prompts.is_empty() {
            return Err(FrameworkError::EmptyBatch("AudioLmOpdTrainer::train_step"));
        }

        let samples = self.rollout.generate(prompts, self.config.group_size.max(1))?;
        let student_lps = self.student.compute_log_probs(&samples)?;
        let teacher_lps = self.teacher.teacher_log_probs(&samples)?;
        let ref_lps = match &self.acoustic_ref {
            Some(rp) => Some(rp.ref_log_probs(&samples)?),
            None => None,
        };

        let inv_n = 1.0 / (samples.len() as f64);
        let mut text_loss_acc = 0.0;
        let mut audio_loss_acc = 0.0;
        let mut total_loss_acc = 0.0;
        let mut grads = Vec::with_capacity(samples.len());

        for (i, s) in samples.iter().enumerate() {
            let aud = s.as_audio_lm().ok_or_else(|| {
                FrameworkError::InvalidConfig(
                    "AudioLmOpdTrainer requires SamplePayload::AudioLm samples".to_owned(),
                )
            })?;
            let (stu_text, stu_cbs) = unflatten_audio_log_probs(aud, &student_lps[i])?;
            let mut flat_g = Vec::with_capacity(student_lps[i].len());

            match self.config.mode {
                AudioLmOpdMode::SpeechToSpeech => {
                    let (tea_text, tea_cbs) = unflatten_audio_log_probs(aud, &teacher_lps[i])?;
                    let mut w_sum = 0.0;
                    let mut l_sum = 0.0;

                    if !stu_text.is_empty() && self.config.text_weight > 0.0 {
                        let out = opd_divergence_loss(
                            &stu_text,
                            &tea_text,
                            None,
                            self.config.divergence,
                        )?;
                        text_loss_acc += out.loss;
                        w_sum += self.config.text_weight;
                        l_sum += self.config.text_weight * out.loss;
                        flat_g.extend(
                            out.student_log_prob_grads
                                .into_iter()
                                .map(|g| g * (self.config.text_weight as f32)),
                        );
                    } else {
                        flat_g.extend(vec![0.0f32; stu_text.len()]);
                    }

                    let mut cb_l = 0.0;
                    let mut cb_w = 0.0;
                    for q in 0..stu_cbs.len() {
                        let wq = self.config.codebook_weights.get(q).copied().unwrap_or(1.0).max(0.0);
                        if !stu_cbs[q].is_empty() && wq > 0.0 {
                            let out = opd_divergence_loss(
                                &stu_cbs[q],
                                &tea_cbs[q],
                                None,
                                self.config.divergence,
                            )?;
                            cb_l += wq * out.loss;
                            cb_w += wq;
                            w_sum += wq;
                            l_sum += wq * out.loss;
                            flat_g.extend(
                                out.student_log_prob_grads
                                    .into_iter()
                                    .map(|g| g * (wq as f32)),
                            );
                        } else {
                            flat_g.extend(vec![0.0f32; stu_cbs[q].len()]);
                        }
                    }
                    if cb_w > 0.0 {
                        audio_loss_acc += cb_l / cb_w;
                    }
                    let inv_w = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 };
                    total_loss_acc += l_sum * inv_w;
                    for g in &mut flat_g {
                        *g *= (inv_w * inv_n) as f32;
                    }
                }
                AudioLmOpdMode::TextTeacherToAudioStudent => {
                    // Teacher returns text-only log-probs (length == text_ids.len()).
                    let tea_text = &teacher_lps[i];
                    let text_out = opd_divergence_loss(
                        &stu_text,
                        tea_text,
                        None,
                        self.config.divergence,
                    )?;
                    text_loss_acc += text_out.loss;
                    flat_g.extend(
                        text_out
                            .student_log_prob_grads
                            .into_iter()
                            .map(|g| g * ((self.config.text_weight * inv_n) as f32)),
                    );

                    // Anchor acoustic codebooks to frozen acoustic reference policy to preserve voice.
                    let ref_cbs: Vec<Vec<f32>> = if let Some(ref_all) = &ref_lps {
                        unflatten_audio_log_probs(aud, &ref_all[i])?.1
                    } else if let Some(cached) = &aud.codebook_ref_log_probs {
                        cached.clone()
                    } else {
                        aud.codebook_old_log_probs.clone()
                    };

                    let mut anc_l = 0.0;
                    for q in 0..stu_cbs.len() {
                        if !stu_cbs[q].is_empty() && self.config.acoustic_anchor_weight > 0.0 {
                            let out = opd_divergence_loss(
                                &stu_cbs[q],
                                &ref_cbs[q],
                                None,
                                OpdDivergenceKind::ReverseKl,
                            )?;
                            anc_l += out.loss / (stu_cbs.len().max(1) as f64);
                            let scale = (self.config.acoustic_anchor_weight
                                / (stu_cbs.len().max(1) as f64)
                                * inv_n) as f32;
                            flat_g.extend(out.student_log_prob_grads.into_iter().map(|g| g * scale));
                        } else {
                            flat_g.extend(vec![0.0f32; stu_cbs[q].len()]);
                        }
                    }
                    audio_loss_acc += anc_l;
                    total_loss_acc += self.config.text_weight * text_out.loss
                        + self.config.acoustic_anchor_weight * anc_l;
                }
            }

            grads.push(flat_g);
        }

        let grad_norm = self.student.apply_step(
            &samples,
            &grads,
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

        let total_loss = total_loss_acc * inv_n;
        let mut metrics = MetricMap::new();
        metrics.insert("audio_lm_opd/loss", total_loss);
        metrics.insert("audio_lm_opd/text_loss", text_loss_acc * inv_n);
        metrics.insert("audio_lm_opd/audio_loss", audio_loss_acc * inv_n);
        metrics.insert("train/grad_norm", grad_norm);
        ensure_finite_metrics("AudioLmOpdTrainer::train_step", &metrics)?;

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
