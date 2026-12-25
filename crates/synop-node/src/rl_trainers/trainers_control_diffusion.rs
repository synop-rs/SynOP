use std::sync::Arc;

use napi::{Env, JsObject};
use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_framework::runtime::{CachedRefPolicy, NoOpWeightSync};
use synop_framework::rl::{DenoisingTrajectory, DqnConfig, DqnTrainer, DreamerConfig, DreamerTrainer, Env as RlEnv, EnvPpoConfig, EnvPpoTrainer, FlowGrpoConfig, FlowGrpoTrainer, RolloutPrompt, SacConfig, SacTrainer, SyncVecEnv};
use synop_framework::alignment::{DiffusionDpoConfig, DiffusionDpoTrainer, PreferencePair};
use synop_framework::distill::{ReflConfig, ReflTrainer};

use super::adapters_agents::{
    JsControlActorCritic, JsDifferentiableReward, JsDqnAgentBackend, JsSacAgentBackend,
    JsWorldModelBackend,
};
use super::adapters_core::{
    JsIndexedEnv, JsPolicyBackend, JsReferencePolicy, JsReplayBuffer, JsRewardFn,
    JsRolloutBackend, JsSingleContinuousEnv, JsSingleDiscreteEnv, SampleDomain,
};
use super::bridge::{
    CallbackCollector, JsCallback, dispose_callbacks, make_train_config, parse_adv_kind,
    parse_kl_kind, run_trainer_op, to_step_summary_obj,
};
use super::configs::{
    DiffusionDpoTrainerConfigObj, DqnTrainerConfigObj, DreamerTrainerConfigObj,
    EnvPpoTrainerConfigObj, FlowGrpoTrainerConfigObj, ReflTrainerConfigObj, SacTrainerConfigObj,
};
use super::dto::{
    DenoisingPreferencePairObj, DenoisingTrajectoryObj, RlStepSummaryObj, RolloutPromptObj,
};

// --- 7. NativeEnvPpoTrainer ---

#[napi]
pub struct NativeEnvPpoTrainer {
    inner: Option<EnvPpoTrainer<JsControlActorCritic, SyncVecEnv>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeEnvPpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<EnvPpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let env_reset_cb = reg.require(env, &callbacks, "envReset")?;
        let env_step_cb = reg.require(env, &callbacks, "envStep")?;
        let act_cb = reg.require(env, &callbacks, "act")?;
        let value_cb = reg.require(env, &callbacks, "value")?;
        let eval_cb = reg.require(env, &callbacks, "evaluate")?;
        let update_cb = reg.require(env, &callbacks, "update")?;

        let obs_dim = cfg.obs_dim.unwrap_or(4).max(1) as usize;
        let action_dim = cfg.action_dim.unwrap_or(2).max(1) as usize;
        let is_discrete = cfg.is_discrete.unwrap_or(false);
        let num_envs = cfg.num_envs.unwrap_or(2).max(1);

        let mut envs: Vec<Box<dyn RlEnv>> = Vec::with_capacity(num_envs as usize);
        for i in 0..num_envs {
            envs.push(Box::new(JsIndexedEnv {
                env_idx: i,
                obs_dim,
                action_dim,
                is_discrete,
                reset_cb: Arc::clone(&env_reset_cb),
                step_cb: Arc::clone(&env_step_cb),
            }));
        }
        let vec_env = SyncVecEnv::new(envs).map_err(|e| Error::new(Status::InvalidArg, e.to_string()))?;

        let rust_cfg = EnvPpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            rollout_steps: cfg.rollout_steps.unwrap_or(8) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(2) as usize,
            gamma: cfg.gamma.unwrap_or(0.99),
            gae_lambda: cfg.gae_lambda.unwrap_or(0.95),
            clip_range: cfg.clip_range.unwrap_or(0.2),
            vf_coef: cfg.vf_coef.unwrap_or(0.5),
            entropy_coef: cfg.entropy_coef.unwrap_or(0.01),
        };
        let agent = JsControlActorCritic {
            action_dim,
            is_discrete,
            act_cb,
            value_cb,
            eval_cb,
            update_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || EnvPpoTrainer::new(rust_cfg, agent, vec_env))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("EnvPpoTrainer has already been disposed"))?;
        let summary = run_trainer_op(env, || trainer.train_step())?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn env_steps_total(&self) -> Result<u32> {
        let trainer = self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("EnvPpoTrainer has already been disposed"))?;
        Ok(trainer.env_steps_total() as u32)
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

// --- 8. NativeSacTrainer ---

#[napi]
pub struct NativeSacTrainer {
    inner: Option<SacTrainer<JsSacAgentBackend, JsSingleContinuousEnv, JsReplayBuffer>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeSacTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<SacTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let env_reset_cb = reg.require(env, &callbacks, "envReset")?;
        let env_step_cb = reg.require(env, &callbacks, "envStep")?;
        let sample_cb = reg.require(env, &callbacks, "sampleAction")?;
        let eval_q_cb = reg.require(env, &callbacks, "evalQPair")?;
        let eval_target_q_cb = reg.require(env, &callbacks, "evalTargetQPair")?;
        let update_critics_cb = reg.require(env, &callbacks, "updateCritics")?;
        let update_actor_cb = reg.require(env, &callbacks, "updateActor")?;
        let soft_update_cb = reg.require(env, &callbacks, "softUpdateTargets")?;

        let obs_dim = cfg.obs_dim.unwrap_or(4).max(1) as usize;
        let action_dim = cfg.action_dim.unwrap_or(2).max(1) as usize;
        let train = make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None);
        let replay = JsReplayBuffer::from_params(
            cfg.replay_capacity,
            cfg.use_prioritized_replay,
            cfg.per_alpha,
            cfg.per_beta,
            train.seed,
        )?;
        let rust_cfg = SacConfig {
            train,
            gamma: cfg.gamma.unwrap_or(0.99),
            tau: cfg.tau.unwrap_or(0.005),
            batch_size: cfg.batch_size.unwrap_or(8) as usize,
            learning_starts: cfg.learning_starts.unwrap_or(8) as usize,
            initial_alpha: cfg.initial_alpha.unwrap_or(0.2),
            auto_alpha: cfg.auto_alpha.unwrap_or(true),
            target_entropy: cfg.target_entropy.unwrap_or(-(action_dim as f64)),
            alpha_lr: cfg.alpha_lr.unwrap_or(3e-4),
        };
        let agent = JsSacAgentBackend {
            sample_cb,
            eval_q_cb,
            eval_target_q_cb,
            update_critics_cb,
            update_actor_cb,
            soft_update_cb,
            weight_gen: 0,
        };
        let rl_env = JsSingleContinuousEnv {
            obs_dim,
            action_dim,
            reset_cb: env_reset_cb,
            step_cb: env_step_cb,
        };
        let trainer = run_trainer_op(env, || SacTrainer::new(rust_cfg, agent, rl_env, replay))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, collect_steps: Option<u32>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("SacTrainer has already been disposed"))?;
        let cs = collect_steps.unwrap_or(1) as usize;
        let summary = run_trainer_op(env, || trainer.train_step(cs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn alpha(&self) -> Result<f64> {
        Ok(self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("SacTrainer has already been disposed"))?
            .alpha())
    }

    #[napi(getter)]
    pub fn replay_len(&self) -> Result<u32> {
        Ok(self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("SacTrainer has already been disposed"))?
            .replay_len() as u32)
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

// --- 9. NativeDqnTrainer ---

#[napi]
pub struct NativeDqnTrainer {
    inner: Option<DqnTrainer<JsDqnAgentBackend, JsSingleDiscreteEnv, JsReplayBuffer>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDqnTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DqnTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let env_reset_cb = reg.require(env, &callbacks, "envReset")?;
        let env_step_cb = reg.require(env, &callbacks, "envStep")?;
        let q_values_cb = reg.require(env, &callbacks, "qValues")?;
        let target_q_values_cb = reg.require(env, &callbacks, "targetQValues")?;
        let update_q_cb = reg.require(env, &callbacks, "updateQNetwork")?;
        let sync_target_cb = reg.require(env, &callbacks, "syncTargetNetwork")?;

        let obs_dim = cfg.obs_dim.unwrap_or(4).max(1) as usize;
        let num_actions = cfg.num_actions.unwrap_or(3).max(1) as usize;
        let train = make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None);
        let replay = JsReplayBuffer::from_params(
            cfg.replay_capacity,
            cfg.use_prioritized_replay,
            cfg.per_alpha,
            cfg.per_beta,
            train.seed,
        )?;
        let rust_cfg = DqnConfig {
            train,
            gamma: cfg.gamma.unwrap_or(0.99),
            batch_size: cfg.batch_size.unwrap_or(8) as usize,
            learning_starts: cfg.learning_starts.unwrap_or(8) as usize,
            target_update_every: cfg.target_update_every.unwrap_or(2) as usize,
            target_tau: cfg.target_tau.unwrap_or(1.0),
            huber_delta: cfg.huber_delta.unwrap_or(1.0),
            eps_start: cfg.eps_start.unwrap_or(1.0),
            eps_end: cfg.eps_end.unwrap_or(0.05),
            eps_decay_steps: cfg.eps_decay_steps.unwrap_or(100) as usize,
        };
        let agent = JsDqnAgentBackend {
            q_values_cb,
            target_q_values_cb,
            update_q_cb,
            sync_target_cb,
            weight_gen: 0,
        };
        let rl_env = JsSingleDiscreteEnv {
            obs_dim,
            num_actions,
            reset_cb: env_reset_cb,
            step_cb: env_step_cb,
        };
        let trainer = run_trainer_op(env, || DqnTrainer::new(rust_cfg, agent, rl_env, replay))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, collect_steps: Option<u32>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DqnTrainer has already been disposed"))?;
        let cs = collect_steps.unwrap_or(1) as usize;
        let summary = run_trainer_op(env, || trainer.train_step(cs))?;
        self.step_count = summary.step as u32;
        Ok(to_step_summary_obj(summary))
    }

    #[napi(getter)]
    pub fn epsilon(&self) -> Result<f64> {
        Ok(self
            .inner
            .as_ref()
            .ok_or_else(|| Error::from_reason("DqnTrainer has already been disposed"))?
            .epsilon())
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

// --- 10. NativeDreamerTrainer ---

#[napi]
pub struct NativeDreamerTrainer {
    inner: Option<DreamerTrainer<JsWorldModelBackend, JsSingleContinuousEnv, JsReplayBuffer>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDreamerTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DreamerTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let env_reset_cb = reg.require(env, &callbacks, "envReset")?;
        let env_step_cb = reg.require(env, &callbacks, "envStep")?;
        let act_real_cb = reg.require(env, &callbacks, "actReal")?;
        let update_wm_cb = reg.require(env, &callbacks, "updateWorldModel")?;
        let imagine_cb = reg.require(env, &callbacks, "imagineRollouts")?;
        let update_ac_cb = reg.require(env, &callbacks, "updateActorCriticImagined")?;

        let obs_dim = cfg.obs_dim.unwrap_or(4).max(1) as usize;
        let action_dim = cfg.action_dim.unwrap_or(2).max(1) as usize;
        let train = make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None);
        let replay = JsReplayBuffer::from_params(
            cfg.replay_capacity,
            cfg.use_prioritized_replay,
            cfg.per_alpha,
            cfg.per_beta,
            train.seed,
        )?;
        let rust_cfg = DreamerConfig {
            train,
            world_model_lr: cfg.world_model_lr.unwrap_or(3e-4),
            batch_size: cfg.batch_size.unwrap_or(4) as usize,
            learning_starts: cfg.learning_starts.unwrap_or(4) as usize,
            imagination_horizon: cfg.imagination_horizon.unwrap_or(4) as usize,
            gamma: cfg.gamma.unwrap_or(0.99),
            lambda: cfg.gae_lambda.unwrap_or(0.95),
        };
        let world = JsWorldModelBackend {
            action_dim,
            update_wm_cb,
            imagine_cb,
            update_ac_cb,
            act_real_cb,
            weight_gen: 0,
        };
        let rl_env = JsSingleContinuousEnv {
            obs_dim,
            action_dim,
            reset_cb: env_reset_cb,
            step_cb: env_step_cb,
        };
        let trainer = run_trainer_op(env, || DreamerTrainer::new(rust_cfg, world, rl_env, replay))?;
        Ok(Self {
            inner: Some(trainer),
            callbacks: reg.finish(),
            step_count: 0,
        })
    }

    #[napi]
    pub fn step(&mut self, env: Env, collect_steps: Option<u32>) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DreamerTrainer has already been disposed"))?;
        let cs = collect_steps.unwrap_or(1) as usize;
        let summary = run_trainer_op(env, || trainer.train_step(cs))?;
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

// --- 11. NativeFlowGrpoTrainer ---

#[napi]
pub struct NativeFlowGrpoTrainer {
    inner: Option<FlowGrpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeFlowGrpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<FlowGrpoTrainerConfigObj>,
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
        let rust_cfg = FlowGrpoConfig {
            train,
            group_size: cfg.group_size.unwrap_or(4) as usize,
            ppo_epochs: cfg.ppo_epochs.unwrap_or(1) as usize,
            clip_low: cfg.clip_low.unwrap_or(0.1),
            clip_high: cfg.clip_high.unwrap_or(0.1),
            kl_beta: cfg.kl_beta.unwrap_or(0.02),
            kl_estimator: parse_kl_kind(cfg.kl_kind.as_deref())?,
            advantage_kind: parse_adv_kind(cfg.advantage_kind.as_deref())?,
            video_early_step_boost: cfg.video_early_step_boost.unwrap_or(1.0) as f32,
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Denoising,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let rollout = Arc::new(JsRolloutBackend {
            domain: SampleDomain::Denoising,
            cb: gen_cb,
        });
        let reward_fn = Arc::new(JsRewardFn {
            domain: SampleDomain::Denoising,
            cb: score_cb,
        });
        let mut trainer = run_trainer_op(env, || {
            FlowGrpoTrainer::new(rust_cfg, policy, rollout, reward_fn)
        })?;
        if let Some(rcb) = ref_cb {
            trainer = trainer.with_ref_policy(Arc::new(JsReferencePolicy {
                domain: SampleDomain::Denoising,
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
            .ok_or_else(|| Error::from_reason("FlowGrpoTrainer has already been disposed"))?;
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

// --- 12. NativeDiffusionDpoTrainer ---

#[napi]
pub struct NativeDiffusionDpoTrainer {
    inner: Option<DiffusionDpoTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeDiffusionDpoTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<DiffusionDpoTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;

        let rust_cfg = DiffusionDpoConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            beta: cfg.beta.unwrap_or(100.0),
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Denoising,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let trainer = run_trainer_op(env, || DiffusionDpoTrainer::new(rust_cfg, policy))?;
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
        pairs: Vec<DenoisingPreferencePairObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("DiffusionDpoTrainer has already been disposed"))?;
        let rust_pairs: Vec<PreferencePair<DenoisingTrajectory>> = pairs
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

// --- 13. NativeReflTrainer ---

#[napi]
pub struct NativeReflTrainer {
    inner: Option<ReflTrainer<JsPolicyBackend>>,
    callbacks: Vec<Arc<JsCallback>>,
    step_count: u32,
}

#[napi]
impl NativeReflTrainer {
    #[napi(constructor)]
    pub fn new(
        env: Env,
        callbacks: JsObject,
        config: Option<ReflTrainerConfigObj>,
    ) -> Result<Self> {
        let cfg = config.unwrap_or_default();
        let mut reg = CallbackCollector::new();
        let lp_cb = reg.require(env, &callbacks, "computeLogProbs")?;
        let diff_rew_cb = reg.require(env, &callbacks, "scoreAndGrad")?;
        let step_cb = reg.require(env, &callbacks, "applyStep")?;

        let rust_cfg = ReflConfig {
            train: make_train_config(cfg.learning_rate, cfg.max_grad_norm, cfg.seed, None),
            reward_scale: cfg.reward_scale.unwrap_or(1.0),
            anchor_weight: cfg.anchor_weight.unwrap_or(0.1),
            trunc_backprop_steps: cfg.trunc_backprop_steps.unwrap_or(1) as usize,
        };
        let policy = JsPolicyBackend {
            domain: SampleDomain::Denoising,
            compute_log_probs_cb: Some(lp_cb),
            compute_values_cb: None,
            apply_step_cb: step_cb,
            weight_gen: 0,
        };
        let diff_reward = Arc::new(JsDifferentiableReward { cb: diff_rew_cb });
        let trainer = run_trainer_op(env, || ReflTrainer::new(rust_cfg, policy, diff_reward))?;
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
        trajectories: Vec<DenoisingTrajectoryObj>,
    ) -> Result<RlStepSummaryObj> {
        let trainer = self
            .inner
            .as_mut()
            .ok_or_else(|| Error::from_reason("ReflTrainer has already been disposed"))?;
        let rust_trajs: Vec<DenoisingTrajectory> = trajectories
            .into_iter()
            .map(DenoisingTrajectoryObj::into_rust)
            .collect();
        let summary = run_trainer_op(env, || trainer.train_step(&rust_trajs))?;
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
