use std::sync::Arc;

use napi::{Env, JsObject};
use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_framework::runtime::{CachedRefPolicy, NoOpWeightSync};
use synop_framework::alignment::{DpoConfig, DpoLossKind, DpoTrainer, KtoSample, PreferenceAlgorithm, PreferencePair, RewardConfig, RewardTrainer};
use synop_framework::rl::{GrpoConfig, GrpoTrainer, PpoConfig, PpoTrainer, ReferencePolicy, RolloutPrompt, TokenRollout};
use synop_framework::distill::{OpdConfig, OpdTrainer};
use synop_framework::supervised::{SftConfig, SftSample, SftTrainer};

use super::adapters_core::{
    JsPolicyBackend, JsReferencePolicy, JsRewardFn, JsRolloutBackend, JsTeacherPolicy,
    SampleDomain,
};
use super::bridge::{
    CallbackCollector, JsCallback, dispose_callbacks, make_train_config, parse_adv_kind,
    parse_kl_kind, parse_opd_kind, run_trainer_op, to_step_summary_obj,
};
use super::configs::{
    DpoTrainerConfigObj, GrpoTrainerConfigObj, OpdTrainerConfigObj, PpoTrainerConfigObj,
    RewardTrainerConfigObj, SftTrainerConfigObj,
};
use super::dto::{
    RlStepSummaryObj, RolloutPromptObj, SftSampleObj, TokenKtoSampleObj, TokenPreferencePairObj,
};

// ============================================================================

// --- 1. NativeGrpoTrainer ---

#[napi]
pub struct NativeGrpoTrainer {
    inner: Option<GrpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeGrpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<GrpoTrainerConfigObj>,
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
        let rust_cfg = GrpoConfig {
            train,
            group_size: cfg.group_size.unwrap_or(4) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(1) as usize,
            clip_low: cfg.clip_low.unwrap_or(0.2),
            clip_high: cfg.clip_high.unwrap_or(0.2),
            kl_beta: cfg.kl_beta.unwrap_or(0.04),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
            advantage_kind: parse_adv_kind(cfg.advantage_kind.as_deref())?,
            ..GrpoConfig::default()
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Token,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::Token,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || GrpoTrainer::new(rust_cfg, policy, rollout, reward_fn))?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Token,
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
            .ok_or_else(|| Error::from_reason("GrpoTrainer has already been disposed"))?;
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

// --- 2. NativePpoTrainer ---

#[napi]
pub struct NativePpoTrainer {
    inner: Option<PpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativePpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<PpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let score_cb = reg.require(env, &callbacks, "score")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let val_cb = reg.optional(env, &callbacks, "computeValues")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = PpoConfig {
            train,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(2) as usize,
            gamma: cfg.gamma.unwrap_or(1.0),
            gae_lambda: cfg.gae_lambda.unwrap_or(0.95),
            clip_range: cfg.clip_range.unwrap_or(0.2),
            vf_coef: cfg.vf_coef.unwrap_or(0.5),
            entropy_coef: cfg.entropy_coef.unwrap_or(0.01),
            kl_coef: cfg.kl_coef.unwrap_or(0.05),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: val_cb,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Token,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::Token,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || PpoTrainer::new(rust_cfg, policy, rollout, reward_fn))?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Token,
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
            .ok_or_else(|| Error::from_reason("PpoTrainer has already been disposed"))?;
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

// --- 3. NativeDpoTrainer ---

#[napi]
pub struct NativeDpoTrainer {
    inner: Option<DpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let ref_cb = reg.optional(env, &callbacks, "refLogProbs")?;

        let algorithm = match cfg
            .algorithm
            .as_deref()
            .unwrap_or("sigmoid")
            .to_ascii_lowercase()
            .as_str()
        {
            "sigmoid" | "dpo" => PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid),
            "ipo" => PreferenceAlgorithm::Dpo(DpoLossKind::Ipo),
            "cdpo" => PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo {
                label_smoothing: cfg.label_smoothing.unwrap_or(0.0),
            }),
            "simpo" => PreferenceAlgorithm::Dpo(DpoLossKind::SimPo {
                gamma: cfg.simpo_gamma.unwrap_or(0.5),
            }),
            "orpo" => PreferenceAlgorithm::Orpo {
                lambda: cfg.orpo_lambda.unwrap_or(0.1),
            },
            "kto" => PreferenceAlgorithm::Kto {
                desirable_weight: cfg.kto_desirable_weight.unwrap_or(1.0),
                undesirable_weight: cfg.kto_undesirable_weight.unwrap_or(1.0),
            },
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown DPO algorithm '{other}'"),
                ))
            }
        };

        let rust_cfg = DpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            beta: cfg.beta.unwrap_or(0.1),
            algorithm,
            length_normalize: cfg.length_normalize.unwrap_or(false),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let ref_policy: Option<Arc<dyn ReferencePolicy>> = if let Some(rcb) = ref_cb {
            Some(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Token,
                cb: rcb,
            }))
        } else if cfg.use_cached_ref.unwrap_or(false) {
            Some(Arc::new(CachedRefPolicy))
        } else {
            None
        };
        let trainer = run_trainer_op(env, || DpoTrainer::new(rust_cfg, policy, ref_policy))?;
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
        pairs: Vec<TokenPreferencePairObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DpoTrainer has already been disposed"))?;
        let rust_pairs: Vec<PreferencePair<TokenRollout>> = pairs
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

    #[napi]
    pub fn step_kto(
        &mut self,
        env: Env,
        batch: Vec<TokenKtoSampleObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DpoTrainer has already been disposed"))?;
        let rust_batch: Vec<KtoSample<TokenRollout>> = batch
            .into_iter()
            .map(|s| KtoSample {
                prompt_id: s.prompt_id.get_u64().1,
                sample: s.sample.into_rust(),
                desirable: s.desirable,
            })
            .collect();
        let summary = run_trainer_op(env, || trainer.train_kto_step(&rust_batch))?;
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

// --- 4. NativeSftTrainer ---

#[napi]
pub struct NativeSftTrainer {
    inner: Option<SftTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeSftTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<SftTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;

        let rust_cfg = SftConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            completion_only: cfg.completion_only.unwrap_or(true),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || SftTrainer::new(rust_cfg, policy))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, batch: Vec<SftSampleObj>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("SftTrainer has already been disposed"))?;
        let rust_batch: Vec<SftSample> = batch
            .into_iter()
            .map(|s| SftSample {
                input_ids: s.input_ids,
                target_ids: s.target_ids,
                loss_mask: s.loss_mask,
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

// --- 5. NativeOpdTrainer ---

#[napi]
pub struct NativeOpdTrainer {
    inner: Option<OpdTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeOpdTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<OpdTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let gen_cb = reg.require(env, &callbacks, "generate")?;
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let teacher_cb = reg.require(env, &callbacks, "teacherLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;
        let score_cb = reg.optional(env, &callbacks, "score")?;

        let train = make_train_config(
            cfg.learning_rate,
            cfg.max_grad_norm,
            cfg.seed,
            cfg.weight_sync_every,
        );
        let has_sync = train.weight_sync_every.is_some();
        let rust_cfg = OpdConfig {
            train,
            group_size: cfg.group_size.unwrap_or(2) as usize,
            divergence: parse_opd_kind(cfg.divergence.as_deref(), cfg.jsd_beta, cfg.skew_alpha)?,
            distill_weight: cfg.distill_weight.unwrap_or(1.0),
            rl_weight: cfg.rl_weight.unwrap_or(0.0),
            clip_range: cfg.clip_range.unwrap_or(0.2),
        };
        let student = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Token,
            cb: gen_cb,
        });
        let teacher = Arc::new(JsTeacherPolicy {
            domain: SampleDomain::Token,
            cb: teacher_cb,
        });
        let mut trainer = run_trainer_op(env, || OpdTrainer::new(rust_cfg, student, rollout, teacher))?;
        if let Some(scb) = score_cb {
            trainer = trainer.with_reward_fn(Arc::new(JsRewardFn {
                domain: SampleDomain::Token,
                cb: scb,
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
            .ok_or_else(|| Error::from_reason("OpdTrainer has already been disposed"))?;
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

// --- 6. NativeRewardTrainer ---

#[napi]
pub struct NativeRewardTrainer {
    inner: Option<RewardTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeRewardTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<RewardTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.optional(env, &callbacks, "computeLogProbs")?;
        let val_cb = reg.optional(env, &callbacks, "computeValues")?;
        if lp_cb.is_none() && val_cb.is_none() {
            return Err(Error::new(
                Status::InvalidArg,
                "RewardTrainer requires at least one of 'computeValues' or 'computeLogProbs'",
            ));
        }
        let step_cb = reg.require(env, &callbacks, "applyStep")?;

        let rust_cfg = RewardConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            margin: cfg.margin.unwrap_or(0.0),
        };
        let model = JsPolicyBackend {
            domain: SampleDomain::Token,
            compute_log_probs_cb: lp_cb,
            compute_values_cb: val_cb,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || RewardTrainer::new(rust_cfg, model))?;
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
        pairs: Vec<TokenPreferencePairObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("RewardTrainer has already been disposed"))?;
        let rust_pairs: Vec<PreferencePair<TokenRollout>> = pairs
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
