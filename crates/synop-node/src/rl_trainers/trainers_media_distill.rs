use std::sync::Arc;

use napi::{Env, JsObject};
use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_framework::alignment::{AudioLmDpoConfig, AudioLmDpoTrainer, PreferencePair};
use synop_framework::rl::{AudioLmGrpoConfig, AudioLmGrpoTrainer, AudioLmRollout, ReferencePolicy, RolloutPrompt, VideoGrpoConfig, VideoGrpoTrainer};
use synop_framework::distill::{AudioLmOpdConfig, AudioLmOpdMode, AudioLmOpdTrainer, DmdBatchItem, DmdConfig, DmdTrainer, ScmBatchItem, ScmConfig, ScmTrainer, SelfForcingConfig, SelfForcingVideoItem, SelfForcingVideoTrainer};
use synop_framework::runtime::{CachedRefPolicy, NoOpWeightSync};

use super::adapters_agents::{JsGeneratorBackend, JsScoreCriticBackend};
use super::adapters_core::{
    JsPolicyBackend, JsReferencePolicy, JsRewardFn, JsRolloutBackend, JsTeacherPolicy,
    SampleDomain,
};
use super::bridge::{
    CallbackCollector, JsCallback, dispose_callbacks, make_train_config, parse_adv_kind,
    parse_dpo_kind, parse_kl_kind, parse_opd_kind, run_trainer_op, to_step_summary_obj,
};
use super::configs::{
    AudioLmDpoTrainerConfigObj, AudioLmGrpoTrainerConfigObj, AudioLmOpdTrainerConfigObj,
    DmdTrainerConfigObj, ScmTrainerConfigObj, SelfForcingTrainerConfigObj,
    VideoGrpoTrainerConfigObj,
};
use super::dto::{
    AudioLmPreferencePairObj, DmdBatchItemObj, RlStepSummaryObj, RolloutPromptObj,
    ScmBatchItemObj, SelfForcingVideoItemObj,
};

// --- 14. NativeVideoGrpoTrainer ---

#[napi]
pub struct NativeVideoGrpoTrainer {
    inner: Option<VideoGrpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeVideoGrpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<VideoGrpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let score_cb = reg.require(env, &callbacks, "score")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = VideoGrpoConfig {
            train,
            group_size: cfg.group_size.unwrap_or(4) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(1) as usize,
            clip_low: cfg.clip_low.unwrap_or(0.1),
            clip_high: cfg.clip_high.unwrap_or(0.1),
            kl_beta: cfg.kl_beta.unwrap_or(0.02),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
            advantage_kind: parse_adv_kind(cfg.advantage_kind.as_deref())?,
            temporal_smoothness_penalty: cfg.temporal_smoothness_penalty.unwrap_or(0.1),
            flicker_penalty: cfg.flicker_penalty.unwrap_or(0.2),
            early_chunk_weight: cfg.early_chunk_weight.unwrap_or(1.25) as f32,
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Video,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Video,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::Video,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || {
            VideoGrpoTrainer::new(rust_cfg, policy, rollout, reward_fn)
        })?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Video,
                cb: rcb,
            }));
        } else if cfg.use_cached_ref.unwrap_or(false) {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("VideoGrpoTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 15. NativeSelfForcingVideoTrainer ---

#[napi]
pub struct NativeSelfForcingVideoTrainer {
    inner: Option<SelfForcingVideoTrainer<JsGeneratorBackend, JsScoreCriticBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeSelfForcingVideoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<SelfForcingTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let generate_cb = reg.require(env, &callbacks, "generate")?;
        let apply_step_cb = reg.require(env, &callbacks, "applyGeneratorStep")?;
        let real_score_cb = reg.require(env, &callbacks, "predictRealScore")?;
        let fake_score_cb = reg.require(env, &callbacks, "predictFakeScore")?;
        let update_fake_cb = reg.require(env, &callbacks, "updateFakeScore")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = SelfForcingConfig {
            train,
            fake_score_lr: cfg.fake_score_lr.unwrap_or(1e-4),
            fake_score_steps_per_gen_step: cfg.fake_score_steps_per_gen_step.unwrap_or(2) as usize,
            normalize_dmd_grad: cfg.normalize_dmd_grad.unwrap_or(true),
            boundary_continuity_weight: cfg.boundary_continuity_weight.unwrap_or(0.1),
            grad_horizon_chunks: cfg
                .grad_horizon_chunks
                .filter(|&h| h > 0)
                .map(|h| h as usize),
        };
        let generator = JsGeneratorBackend {
            generate_cb,
            apply_step_cb,
            weight_gen: 0,
        };
        let critic = JsScoreCriticBackend {
            real_score_cb,
            fake_score_cb,
            update_fake_cb,
            gan_logit_cb: None,
            update_gan_cb: None,
        };
        let mut trainer = run_trainer_op(env, || {
            SelfForcingVideoTrainer::new(rust_cfg, generator, critic)
        })?;
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(
        &mut self,
        env: Env,
        batch: Vec<SelfForcingVideoItemObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("SelfForcingVideoTrainer has already been disposed"))?;
        let rust_batch: Vec<SelfForcingVideoItem> = batch
            .into_iter()
            .map(|it| SelfForcingVideoItem {
                chunk_noises: it
                    .chunk_noises
                    .into_iter()
                    .map(|a| a.as_ref().to_vec())
                    .collect(),
                chunk_diff_noises: it
                    .chunk_diff_noises
                    .into_iter()
                    .map(|a| a.as_ref().to_vec())
                    .collect(),
                chunk_timesteps: it.chunk_timesteps.as_ref().to_vec(),
                prompt_conditioning: it.prompt_conditioning.as_ref().to_vec(),
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_batch))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 16. NativeAudioLmGrpoTrainer ---

#[napi]
pub struct NativeAudioLmGrpoTrainer {
    inner: Option<AudioLmGrpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeAudioLmGrpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<AudioLmGrpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let score_cb = reg.require(env, &callbacks, "score")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = AudioLmGrpoConfig {
            train,
            group_size: cfg.group_size.unwrap_or(4) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(1) as usize,
            clip_low: cfg.clip_low.unwrap_or(0.2),
            clip_high: cfg.clip_high.unwrap_or(0.2),
            kl_beta: cfg.kl_beta.unwrap_or(0.04),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
            advantage_kind: parse_adv_kind(cfg.advantage_kind.as_deref())?,
            text_weight: cfg.text_weight.unwrap_or(1.0),
            codebook_weights: cfg
                .codebook_weights
                .unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            alignment_penalty_weight: cfg.alignment_penalty_weight.unwrap_or(0.05),
            min_frames_per_tok: cfg.min_frames_per_tok.unwrap_or(1.0),
            max_frames_per_tok: cfg.max_frames_per_tok.unwrap_or(8.0),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::AudioLm,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::AudioLm,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::AudioLm,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || {
            AudioLmGrpoTrainer::new(rust_cfg, policy, rollout, reward_fn)
        })?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::AudioLm,
                cb: rcb,
            }));
        } else if cfg.use_cached_ref.unwrap_or(false) {
            trainer = trainer.with_ref_policy(Arc::new(CachedRefPolicy));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("AudioLmGrpoTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 17. NativeAudioLmDpoTrainer ---

#[napi]
pub struct NativeAudioLmDpoTrainer {
    inner: Option<AudioLmDpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeAudioLmDpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<AudioLmDpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let rust_cfg = AudioLmDpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            beta: cfg.beta.unwrap_or(0.1),
            loss_kind: parse_dpo_kind(cfg.loss_kind.as_deref(), cfg.label_smoothing, cfg.simpo_gamma)?,
            text_weight: cfg.text_weight.unwrap_or(1.0),
            codebook_weights: cfg
                .codebook_weights
                .unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            length_normalize: cfg.length_normalize.unwrap_or(true),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::AudioLm,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let ref_policy: Option<Arc<dyn ReferencePolicy>> = if let Some(rcb) = ref_cb {
            Some(Arc::new(JsReferencePolicy {
                domain: SampleDomain::AudioLm,
                cb: rcb,
            }))
        } else if cfg.use_cached_ref.unwrap_or(false) {
            Some(Arc::new(CachedRefPolicy))
        } else {
            None
        };
        let trainer = run_trainer_op(env, || AudioLmDpoTrainer::new(rust_cfg, policy, ref_policy))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(
        &mut self,
        env: Env,
        pairs: Vec<AudioLmPreferencePairObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("AudioLmDpoTrainer has already been disposed"))?;
        let rust_pairs: Vec<PreferencePair<AudioLmRollout>> = pairs
            .into_iter()
            .map(|p| PreferencePair {
                prompt_id: p.prompt_id.get_u64().1,
                chosen: p.chosen.into_rust(),
                rejected: p.rejected.into_rust(),
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_pairs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 18. NativeAudioLmOpdTrainer ---

#[napi]
pub struct NativeAudioLmOpdTrainer {
    inner: Option<AudioLmOpdTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeAudioLmOpdTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<AudioLmOpdTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let teacher_cb = reg.require(env, &callbacks, "teacherLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let acoustic_ref_cb = reg.optional(env, &callbacks, "acousticRefLogProbs")?;

        let mode = match cfg
            .mode
            .as_deref()
            .unwrap_or("speech_to_speech")
            .to_ascii_lowercase()
            .as_str()
        {
            "speech_to_speech" | "s2s" => AudioLmOpdMode::SpeechToSpeech,
            "text_to_audio" | "text_teacher_to_audio_student" | "t2a" => {
                AudioLmOpdMode::TextTeacherToAudioStudent
            }
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "unknown AudioLmOpd mode '{other}' (expected 'speech_to_speech' or 'text_to_audio')"
                    ),
                ))
            }
        };

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = AudioLmOpdConfig {
            train,
            group_size: cfg.group_size.unwrap_or(2) as usize,
            mode,
            divergence: parse_opd_kind(cfg.divergence.as_deref(), cfg.jsd_beta, cfg.skew_alpha)?,
            text_weight: cfg.text_weight.unwrap_or(1.0),
            codebook_weights: cfg
                .codebook_weights
                .unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            acoustic_anchor_weight: cfg.acoustic_anchor_weight.unwrap_or(0.2),
        };
        let student = JsPolicyBackend {
            domain: SampleDomain::AudioLm,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::AudioLm,
            cb: gen_cb,
        });
        let teacher = Arc::new(JsTeacherPolicy {
            domain: SampleDomain::AudioLm,
            cb: teacher_cb,
        });
        let mut trainer = run_trainer_op(env, || {
            AudioLmOpdTrainer::new(rust_cfg, student, rollout, teacher)
        })?;
        if let Some(rcb) = acoustic_ref_cb {
            trainer = trainer.with_acoustic_ref(Arc::new(JsReferencePolicy {
                domain: SampleDomain::AudioLm,
                cb: rcb,
            }));
        }
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, prompts: Vec<RolloutPromptObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("AudioLmOpdTrainer has already been disposed"))?;
        let rust_prompts: Vec<RolloutPrompt> = prompts.into_iter().map(RolloutPromptObj::into_rust).collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_prompts))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 19. NativeDmdTrainer ---

#[napi]
pub struct NativeDmdTrainer {
    inner: Option<DmdTrainer<JsGeneratorBackend, JsScoreCriticBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDmdTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DmdTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let generate_cb = reg.require(env, &callbacks, "generate")?;
        let apply_step_cb = reg.require(env, &callbacks, "applyGeneratorStep")?;
        let real_score_cb = reg.require(env, &callbacks, "predictRealScore")?;
        let fake_score_cb = reg.require(env, &callbacks, "predictFakeScore")?;
        let update_fake_cb = reg.require(env, &callbacks, "updateFakeScore")?;
        let gan_logit_cb = reg.optional(env, &callbacks, "ganLogit")?;
        let update_gan_cb = reg.optional(env, &callbacks, "updateGanCritic")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = DmdConfig {
            train,
            fake_score_lr: cfg.fake_score_lr.unwrap_or(1e-4),
            fake_score_steps_per_gen_step: cfg.fake_score_steps_per_gen_step.unwrap_or(2) as usize,
            normalize_dmd_grad: cfg.normalize_dmd_grad.unwrap_or(true),
            gan_weight: cfg.gan_weight.unwrap_or(0.0),
            regression_anchor_weight: cfg.regression_anchor_weight.unwrap_or(0.0),
        };
        let generator = JsGeneratorBackend {
            generate_cb,
            apply_step_cb,
            weight_gen: 0,
        };
        let critic = JsScoreCriticBackend {
            real_score_cb,
            fake_score_cb,
            update_fake_cb,
            gan_logit_cb,
            update_gan_cb,
        };
        let mut trainer = run_trainer_op(env, || DmdTrainer::new(rust_cfg, generator, critic))?;
        if has_sync {
            trainer = trainer.with_weight_sync(Arc::new(NoOpWeightSync));
        }
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, batch: Vec<DmdBatchItemObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DmdTrainer has already been disposed"))?;
        let rust_batch: Vec<DmdBatchItem> = batch
            .into_iter()
            .map(|it| DmdBatchItem {
                noise: it.noise.as_ref().to_vec(),
                conditioning: it.conditioning.as_ref().to_vec(),
                diffusion_noise: it.diffusion_noise.as_ref().to_vec(),
                timestep: it.timestep as f32,
                real_sample: it.real_sample.map(|a| a.as_ref().to_vec()),
                ode_anchor: it.ode_anchor.map(|a| a.as_ref().to_vec()),
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_batch))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}

// --- 20. NativeScmTrainer ---

#[napi]
pub struct NativeScmTrainer {
    inner: Option<ScmTrainer<JsGeneratorBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeScmTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<ScmTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let generate_cb = reg.require(env, &callbacks, "generate")?;
        let apply_step_cb = reg.require(env, &callbacks, "applyGeneratorStep")?;

        let rust_cfg = ScmConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            huber_c: cfg.huber_c.unwrap_or(0.05),
            tangent_warmup_steps: cfg.tangent_warmup_steps.unwrap_or(10) as usize,
        };
        let generator = JsGeneratorBackend {
            generate_cb,
            apply_step_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || ScmTrainer::new(rust_cfg, generator))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, batch: Vec<ScmBatchItemObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("ScmTrainer has already been disposed"))?;
        let rust_batch: Vec<ScmBatchItem> = batch
            .into_iter()
            .map(|it| ScmBatchItem {
                clean_sample: it.clean_sample.as_ref().to_vec(),
                noise: it.noise.as_ref().to_vec(),
                conditioning: it.conditioning.as_ref().to_vec(),
                t_high: it.t_high as f32,
                t_low: it.t_low as f32,
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_batch))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn step_count(&self) -> u32 {
        self.step_count
    }

    #[napi(getter)]
    pub fn is_disposed(&self) -> bool {
        self.inner.is_none()
    }

    #[napi]
    pub fn dispose(&mut self, env: Env) {
        self.inner = None;
        dispose_callbacks(&self.callbacks, env);
    }
}
