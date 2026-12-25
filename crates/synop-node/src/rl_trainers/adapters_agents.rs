use std::sync::Arc;

use napi::{JsObject, JsUnknown, NapiRaw, ValueType};
use napi::bindgen_prelude::*;

use synop_framework::{FrameworkError, FrameworkResult};
use synop_framework::rl::{Action, ActorCriticAction, ActorCriticEval, ControlActorCritic, DenoisingTrajectory, DqnAgentBackend, EnvTransition, GeneratorBackend, SacActorSample, SacAgentBackend, ScoreCriticBackend, WorldImaginationRollout, WorldModelBackend, WorldModelUpdateStats};
use synop_framework::distill::DifferentiableReward;

use super::adapters_core::denoising_to_view;
use super::bridge::{
    JsCallback, action_to_f32_vec, js_unknown_to_f32_vec, js_unknown_to_q_pair,
    js_unknown_to_step_update,
};
use super::dto::{
    ControlUpdateBatchObj, DqnUpdateBatchObj, DreamerAcUpdateBatchObj,
    DreamerWorldUpdateBatchObj, GanCriticUpdateBatchObj, GeneratorStepBatchObj,
    SacCriticUpdateBatchObj, ScoreCriticUpdateBatchObj, WorldImaginationRolloutObj,
    WorldModelUpdateStatsObj,
};

// --- ControlActorCritic Adapter ---

pub(super) struct JsControlActorCritic {
    pub(super) action_dim: usize,
    pub(super) is_discrete: bool,
    pub(super) act_cb: Arc<JsCallback>,
    pub(super) value_cb: Arc<JsCallback>,
    pub(super) eval_cb: Arc<JsCallback>,
    pub(super) update_cb: Arc<JsCallback>,
    pub(super) weight_gen: u64,
}

impl ControlActorCritic for JsControlActorCritic {
    fn act(&mut self, obs: &[f32]) -> FrameworkResult<ActorCriticAction> {
        let obs_arr = Float32Array::new(obs.to_vec());
        let is_discrete = self.is_discrete;
        let action_dim = self.action_dim;
        self.act_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(obs_arr)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "act callback must return { action, logProb, value }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let act_val: JsUnknown = obj.get_named_property("action")?;
            let action = if is_discrete {
                match act_val.get_type()? {
                    ValueType::Number => {
                        // SAFETY: Verified Number.
                        let idx = unsafe { f64::from_napi_value(raw_env, act_val.raw()) }?;
                        Action::Discrete((idx.max(0.0) as usize).min(action_dim.saturating_sub(1)))
                    }
                    _ => {
                        let v = js_unknown_to_f32_vec(raw_env, act_val)?;
                        let idx = (v.first().copied().unwrap_or(0.0).max(0.0) as usize)
                            .min(action_dim.saturating_sub(1));
                        Action::Discrete(idx)
                    }
                }
            } else {
                Action::Continuous(js_unknown_to_f32_vec(raw_env, act_val)?)
            };
            let log_prob: f64 = obj.get_named_property("logProb")?;
            let value: f64 = obj.get_named_property("value")?;
            Ok(ActorCriticAction {
                action,
                log_prob: log_prob as f32,
                value: value as f32,
            })
        })
    }

    fn value(&self, obs: &[f32]) -> FrameworkResult<f32> {
        let obs_arr = Float32Array::new(obs.to_vec());
        self.value_cb.with_fn(|_, f| {
            let v: f64 = f.call1(obs_arr)?;
            Ok(v as f32)
        })
    }

    fn evaluate(&self, obs: &[f32], action: &Action) -> FrameworkResult<ActorCriticEval> {
        let obs_arr = Float32Array::new(obs.to_vec());
        let act_arr = Float32Array::new(action_to_f32_vec(action, self.is_discrete, self.action_dim));
        self.eval_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(obs_arr, act_arr)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "evaluate callback must return { logProb, value, entropy }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let lp: f64 = obj.get_named_property("logProb")?;
            let val: f64 = obj.get_named_property("value")?;
            let ent: f64 = obj.get_named_property("entropy")?;
            Ok(ActorCriticEval {
                log_prob: lp as f32,
                value: val as f32,
                entropy: ent as f32,
            })
        })
    }

    fn update(
        &mut self,
        transitions: &[EnvTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let obs: Vec<Float32Array> = transitions
            .iter()
            .map(|t| Float32Array::new(t.obs.clone()))
            .collect();
        let actions: Vec<Float32Array> = transitions
            .iter()
            .map(|t| {
                Float32Array::new(action_to_f32_vec(
                    &t.action,
                    self.is_discrete,
                    self.action_dim,
                ))
            })
            .collect();
        let batch = ControlUpdateBatchObj {
            obs,
            actions,
            log_prob_grads: Float32Array::new(log_prob_grads.to_vec()),
            returns: Float32Array::new(returns.to_vec()),
            vf_coef,
            learning_rate,
            max_grad_norm,
        };
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.update_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

// --- SacAgentBackend Adapter ---

pub(super) struct JsSacAgentBackend {
    pub(super) sample_cb: Arc<JsCallback>,
    pub(super) eval_q_cb: Arc<JsCallback>,
    pub(super) eval_target_q_cb: Arc<JsCallback>,
    pub(super) update_critics_cb: Arc<JsCallback>,
    pub(super) update_actor_cb: Arc<JsCallback>,
    pub(super) soft_update_cb: Arc<JsCallback>,
    pub(super) weight_gen: u64,
}

impl SacAgentBackend for JsSacAgentBackend {
    fn sample_action(&mut self, obs: &[f32], deterministic: bool) -> FrameworkResult<SacActorSample> {
        let obs_arr = Float32Array::new(obs.to_vec());
        self.sample_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(obs_arr, deterministic)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "sampleAction callback must return { action, logProb }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let act_val: JsUnknown = obj.get_named_property("action")?;
            let action = js_unknown_to_f32_vec(raw_env, act_val)?;
            let lp: f64 = obj.get_named_property("logProb")?;
            Ok(SacActorSample {
                action,
                log_prob: lp as f32,
            })
        })
    }

    fn eval_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let o = Float32Array::new(obs.to_vec());
        let a = Float32Array::new(action.to_vec());
        self.eval_q_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(o, a)?;
            js_unknown_to_q_pair(raw_env, ret)
        })
    }

    fn eval_target_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let o = Float32Array::new(obs.to_vec());
        let a = Float32Array::new(action.to_vec());
        self.eval_target_q_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(o, a)?;
            js_unknown_to_q_pair(raw_env, ret)
        })
    }

    fn update_critics(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let obs: Vec<Float32Array> = transitions
            .iter()
            .map(|t| Float32Array::new(t.obs.clone()))
            .collect();
        let mut actions = Vec::with_capacity(transitions.len());
        for tr in transitions {
            let a = tr.action.as_continuous().ok_or_else(|| {
                FrameworkError::InvalidConfig("SAC requires Continuous actions".to_owned())
            })?;
            actions.push(Float32Array::new(a.to_vec()));
        }
        let batch = SacCriticUpdateBatchObj {
            obs,
            actions,
            targets: Float32Array::new(targets.to_vec()),
            is_weights: Float32Array::new(is_weights.to_vec()),
            learning_rate,
        };
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.update_critics_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn update_actor(
        &mut self,
        obs_batch: &[Vec<f32>],
        alpha: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let obs: Vec<Float32Array> = obs_batch
            .iter()
            .map(|o| Float32Array::new(o.clone()))
            .collect();
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.update_actor_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(obs, alpha, learning_rate)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn soft_update_targets(&mut self, tau: f64) -> FrameworkResult<()> {
        self.soft_update_cb.with_fn(|_, f| {
            let _: JsUnknown = f.call1(tau)?;
            Ok(())
        })
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

// --- DqnAgentBackend Adapter ---

pub(super) struct JsDqnAgentBackend {
    pub(super) q_values_cb: Arc<JsCallback>,
    pub(super) target_q_values_cb: Arc<JsCallback>,
    pub(super) update_q_cb: Arc<JsCallback>,
    pub(super) sync_target_cb: Arc<JsCallback>,
    pub(super) weight_gen: u64,
}

impl DqnAgentBackend for JsDqnAgentBackend {
    fn q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        let o = Float32Array::new(obs.to_vec());
        self.q_values_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(o)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn target_q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        let o = Float32Array::new(obs.to_vec());
        self.target_q_values_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(o)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn update_q_network(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        huber_delta: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let obs: Vec<Float32Array> = transitions
            .iter()
            .map(|t| Float32Array::new(t.obs.clone()))
            .collect();
        let mut actions = Vec::with_capacity(transitions.len());
        for tr in transitions {
            let a = tr.action.as_discrete().ok_or_else(|| {
                FrameworkError::InvalidConfig("DQN requires Discrete actions".to_owned())
            })?;
            actions.push(a as u32);
        }
        let batch = DqnUpdateBatchObj {
            obs,
            actions,
            targets: Float32Array::new(targets.to_vec()),
            is_weights: Float32Array::new(is_weights.to_vec()),
            huber_delta,
            learning_rate,
        };
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.update_q_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn sync_target_network(&mut self, tau: f64) -> FrameworkResult<()> {
        self.sync_target_cb.with_fn(|_, f| {
            let _: JsUnknown = f.call1(tau)?;
            Ok(())
        })
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

// --- WorldModelBackend Adapter ---

pub(super) struct JsWorldModelBackend {
    pub(super) action_dim: usize,
    pub(super) update_wm_cb: Arc<JsCallback>,
    pub(super) imagine_cb: Arc<JsCallback>,
    pub(super) update_ac_cb: Arc<JsCallback>,
    pub(super) act_real_cb: Arc<JsCallback>,
    pub(super) weight_gen: u64,
}

impl WorldModelBackend for JsWorldModelBackend {
    fn update_world_model(
        &mut self,
        transitions: &[EnvTransition],
        learning_rate: f64,
    ) -> FrameworkResult<WorldModelUpdateStats> {
        let batch = DreamerWorldUpdateBatchObj {
            obs: transitions
                .iter()
                .map(|t| Float32Array::new(t.obs.clone()))
                .collect(),
            actions: transitions
                .iter()
                .map(|t| Float32Array::new(action_to_f32_vec(&t.action, false, self.action_dim)))
                .collect(),
            rewards: Float32Array::new(transitions.iter().map(|t| t.reward).collect()),
            next_obs: transitions
                .iter()
                .map(|t| Float32Array::new(t.next_obs.clone()))
                .collect(),
            terminated: transitions.iter().map(|t| t.terminated).collect(),
            learning_rate,
        };
        let stats: WorldModelUpdateStatsObj = self.update_wm_cb.with_fn(|_, f| f.call1(batch))?;
        Ok(WorldModelUpdateStats {
            dynamics_kl: stats.dynamics_kl,
            recon_loss: stats.recon_loss,
            reward_loss: stats.reward_loss,
            continue_loss: stats.continue_loss,
            grad_norm: stats.grad_norm,
        })
    }

    fn imagine_rollouts(
        &mut self,
        start_obs: &[Vec<f32>],
        horizon: usize,
    ) -> FrameworkResult<Vec<WorldImaginationRollout>> {
        let obs_arrs: Vec<Float32Array> = start_obs
            .iter()
            .map(|o| Float32Array::new(o.clone()))
            .collect();
        let raw_rollouts: Vec<WorldImaginationRolloutObj> = self
            .imagine_cb
            .with_fn(|_, f| f.call2(obs_arrs, horizon as u32))?;
        Ok(raw_rollouts
            .into_iter()
            .map(|r| WorldImaginationRollout {
                latent_states: r
                    .latent_states
                    .into_iter()
                    .map(|a| a.as_ref().to_vec())
                    .collect(),
                actions: r
                    .actions
                    .into_iter()
                    .map(|a| Action::Continuous(a.as_ref().to_vec()))
                    .collect(),
                predicted_rewards: r.predicted_rewards.as_ref().to_vec(),
                predicted_continues: r.predicted_continues.as_ref().to_vec(),
                values: r.values.as_ref().to_vec(),
                log_probs: r.log_probs.as_ref().to_vec(),
            })
            .collect())
    }

    fn update_actor_critic_imagined(
        &mut self,
        imaginations: &[WorldImaginationRollout],
        lambda_returns: &[Vec<f32>],
        advantages: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<(f64, f64, f64)> {
        let im_objs: Vec<WorldImaginationRolloutObj> = imaginations
            .iter()
            .map(|im| WorldImaginationRolloutObj {
                latent_states: im
                    .latent_states
                    .iter()
                    .map(|s| Float32Array::new(s.clone()))
                    .collect(),
                actions: im
                    .actions
                    .iter()
                    .map(|a| Float32Array::new(action_to_f32_vec(a, false, self.action_dim)))
                    .collect(),
                predicted_rewards: Float32Array::new(im.predicted_rewards.clone()),
                predicted_continues: Float32Array::new(im.predicted_continues.clone()),
                values: Float32Array::new(im.values.clone()),
                log_probs: Float32Array::new(im.log_probs.clone()),
            })
            .collect();
        let batch = DreamerAcUpdateBatchObj {
            imaginations: im_objs,
            lambda_returns: lambda_returns
                .iter()
                .map(|r| Float32Array::new(r.clone()))
                .collect(),
            advantages: advantages
                .iter()
                .map(|a| Float32Array::new(a.clone()))
                .collect(),
            learning_rate,
        };
        let prev_gen = self.weight_gen;
        let (a_loss, c_loss, gn, next_gen) = self.update_ac_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "updateActorCriticImagined must return { actorLoss, criticLoss, gradNorm, weightGeneration? }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let al: f64 = obj.get_named_property("actorLoss")?;
            let cl: f64 = obj.get_named_property("criticLoss")?;
            let gn: f64 = obj.get_named_property("gradNorm")?;
            let next_gen = if obj.has_named_property("weightGeneration")? {
                let gv: JsUnknown = obj.get_named_property("weightGeneration")?;
                match gv.get_type()? {
                    ValueType::BigInt => {
                        // SAFETY: Verified BigInt.
                        unsafe { BigInt::from_napi_value(raw_env, gv.raw()) }?.get_u64().1
                    }
                    ValueType::Number => {
                        // SAFETY: Verified Number.
                        let n = unsafe { f64::from_napi_value(raw_env, gv.raw()) }?;
                        n.max(0.0) as u64
                    }
                    _ => prev_gen.saturating_add(1),
                }
            } else {
                prev_gen.saturating_add(1)
            };
            Ok((al, cl, gn, next_gen))
        })?;
        self.weight_gen = next_gen;
        Ok((a_loss, c_loss, gn))
    }

    fn act_real(&mut self, obs: &[f32]) -> FrameworkResult<(Action, f32, f32)> {
        let obs_arr = Float32Array::new(obs.to_vec());
        self.act_real_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(obs_arr)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "actReal callback must return { action, logProb, value }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let act_val: JsUnknown = obj.get_named_property("action")?;
            let act_vec = js_unknown_to_f32_vec(raw_env, act_val)?;
            let lp: f64 = obj.get_named_property("logProb")?;
            let val: f64 = obj.get_named_property("value")?;
            Ok((Action::Continuous(act_vec), lp as f32, val as f32))
        })
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

// --- DifferentiableReward Adapter (ReflTrainer) ---

pub(super) struct JsDifferentiableReward {
    pub(super) cb: Arc<JsCallback>,
}

impl DifferentiableReward for JsDifferentiableReward {
    fn score_and_grad(
        &self,
        traj: &DenoisingTrajectory,
        pred: &[f32],
    ) -> FrameworkResult<(f32, Vec<f32>)> {
        let view = denoising_to_view(0, 0, traj);
        let pred_arr = Float32Array::new(pred.to_vec());
        self.cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(view, pred_arr)?;
            if ret.get_type()? != ValueType::Object {
                return Err(Error::new(
                    Status::InvalidArg,
                    "scoreAndGrad callback must return { reward, grad }",
                ));
            }
            // SAFETY: Verified JS Object.
            let obj = unsafe { JsObject::from_napi_value(raw_env, ret.raw()) }?;
            let reward: f64 = obj.get_named_property("reward")?;
            let grad_val: JsUnknown = obj.get_named_property("grad")?;
            let grad = js_unknown_to_f32_vec(raw_env, grad_val)?;
            Ok((reward as f32, grad))
        })
    }
}

// --- GeneratorBackend & ScoreCriticBackend Adapters (DMD / Self-Forcing / sCM) ---

pub(super) struct JsGeneratorBackend {
    pub(super) generate_cb: Arc<JsCallback>,
    pub(super) apply_step_cb: Arc<JsCallback>,
    pub(super) weight_gen: u64,
}

impl GeneratorBackend for JsGeneratorBackend {
    fn generate(
        &self,
        noise: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let z = Float32Array::new(noise.to_vec());
        let c = Float32Array::new(conditioning.to_vec());
        self.generate_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(z, c, timestep as f64)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn apply_generator_step(
        &mut self,
        noise_batch: &[Vec<f32>],
        conditioning_batch: &[Vec<f32>],
        timesteps: &[f32],
        output_grads: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let batch = GeneratorStepBatchObj {
            noise_batch: noise_batch
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            conditioning_batch: conditioning_batch
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            timesteps: Float32Array::new(timesteps.to_vec()),
            output_grads: output_grads
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            learning_rate,
            max_grad_norm,
        };
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = self.apply_step_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(batch)?;
            js_unknown_to_step_update(raw_env, ret, prev_gen)
        })?;
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

pub(super) struct JsScoreCriticBackend {
    pub(super) real_score_cb: Arc<JsCallback>,
    pub(super) fake_score_cb: Arc<JsCallback>,
    pub(super) update_fake_cb: Arc<JsCallback>,
    pub(super) gan_logit_cb: Option<Arc<JsCallback>>,
    pub(super) update_gan_cb: Option<Arc<JsCallback>>,
}

impl ScoreCriticBackend for JsScoreCriticBackend {
    fn predict_real_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let x = Float32Array::new(noisy_x.to_vec());
        let c = Float32Array::new(conditioning.to_vec());
        self.real_score_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(x, c, timestep as f64)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn predict_fake_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let x = Float32Array::new(noisy_x.to_vec());
        let c = Float32Array::new(conditioning.to_vec());
        self.fake_score_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(x, c, timestep as f64)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn update_fake_score(
        &mut self,
        noisy_batch: &[Vec<f32>],
        conditioning_batch: &[Vec<f32>],
        timesteps: &[f32],
        targets: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let batch = ScoreCriticUpdateBatchObj {
            noisy_batch: noisy_batch
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            conditioning_batch: conditioning_batch
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            timesteps: Float32Array::new(timesteps.to_vec()),
            targets: targets
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            learning_rate,
        };
        self.update_fake_cb.with_fn(|_, f| f.call1(batch))
    }

    fn gan_logit(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Option<f32>> {
        let Some(cb) = &self.gan_logit_cb else {
            return Ok(None);
        };
        let x = Float32Array::new(noisy_x.to_vec());
        let c = Float32Array::new(conditioning.to_vec());
        cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call3(x, c, timestep as f64)?;
            match ret.get_type()? {
                ValueType::Null | ValueType::Undefined => Ok(None),
                ValueType::Number => {
                    // SAFETY: Verified Number.
                    let v = unsafe { f64::from_napi_value(raw_env, ret.raw()) }?;
                    Ok(Some(v as f32))
                }
                _ => Err(Error::new(
                    Status::InvalidArg,
                    "ganLogit callback must return number | null | undefined",
                )),
            }
        })
    }

    fn update_gan_critic(
        &mut self,
        real_noisy: &[Vec<f32>],
        fake_noisy: &[Vec<f32>],
        conditioning: &[Vec<f32>],
        timesteps: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let Some(cb) = &self.update_gan_cb else {
            return Ok(0.0);
        };
        let batch = GanCriticUpdateBatchObj {
            real_noisy: real_noisy
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            fake_noisy: fake_noisy
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            conditioning: conditioning
                .iter()
                .map(|v| Float32Array::new(v.clone()))
                .collect(),
            timesteps: Float32Array::new(timesteps.to_vec()),
            learning_rate,
        };
        cb.with_fn(|_, f| f.call1(batch))
    }
}

// ============================================================================
// 6. All 20 Real Live Callback-Bridged N-API Trainers
