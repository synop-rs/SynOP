use std::sync::Arc;
use synop_framework::{FrameworkError, FrameworkResult};
use synop_framework::rl::{
    Action, ActionSpace, ActorCriticAction, ActorCriticEval, ControlActorCritic, Env, EnvStep,
    EnvTransition, ObservationSpace, PrioritizedReplayBuffer, ReplayBatch, ReplayBuffer,
    SacActorSample, SacAgentBackend, UniformReplayBuffer,
};
use crate::firewall::{FfiResult, SYNOP_OK};
use crate::rl::{
    CxxCallbackOwner, SynopRlEnvResetFn, SynopRlEnvStepFn, cb_status_to_framework_err,
    map_rl_err,
};

use super::callbacks::{
    SynopRlControlActFn, SynopRlControlEvalFn, SynopRlControlUpdateFn, SynopRlControlValueFn,
    SynopRlSacEvalQFn, SynopRlSacSampleFn, SynopRlSacUpdateActorFn, SynopRlSacUpdateCriticsFn,
    SynopRlSoftTargetUpdateFn,
};
use super::types::action_to_stride_vec;

// ============================================================================
// Callback-Bridged Backend Implementations
// ============================================================================

pub(super) enum CxxReplayBuffer {
    Uniform(UniformReplayBuffer),
    Prioritized(PrioritizedReplayBuffer),
}

impl CxxReplayBuffer {
    pub(super) fn from_params(
        capacity: u32,
        use_per: u8,
        per_alpha: f64,
        per_beta: f64,
        seed: u64,
    ) -> FfiResult<Self> {
        let cap = if capacity == 0 { 1024 } else { capacity as usize };
        if use_per != 0 {
            let per = PrioritizedReplayBuffer::new(cap, per_alpha, per_beta, seed)
                .map_err(map_rl_err)?;
            Ok(Self::Prioritized(per))
        } else {
            let uni = UniformReplayBuffer::new(cap, seed).map_err(map_rl_err)?;
            Ok(Self::Uniform(uni))
        }
    }
}

impl ReplayBuffer for CxxReplayBuffer {
    fn capacity(&self) -> usize {
        match self {
            Self::Uniform(b) => b.capacity(),
            Self::Prioritized(b) => b.capacity(),
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Uniform(b) => b.len(),
            Self::Prioritized(b) => b.len(),
        }
    }
    fn push(&mut self, transition: EnvTransition) {
        match self {
            Self::Uniform(b) => b.push(transition),
            Self::Prioritized(b) => b.push(transition),
        }
    }
    fn sample(&mut self, batch_size: usize) -> FrameworkResult<ReplayBatch> {
        match self {
            Self::Uniform(b) => b.sample(batch_size),
            Self::Prioritized(b) => b.sample(batch_size),
        }
    }
    fn update_priorities(&mut self, indices: &[usize], td_errors: &[f32]) -> FrameworkResult<()> {
        match self {
            Self::Uniform(b) => b.update_priorities(indices, td_errors),
            Self::Prioritized(b) => b.update_priorities(indices, td_errors),
        }
    }
}

/// Environment bridge supporting discrete action spaces (for `DqnTrainer` and discrete `EnvPpoTrainer`).
pub(super) struct CxxDiscreteEnv {
    pub(super) env_idx: usize,
    pub(super) obs_dim: usize,
    pub(super) num_actions: usize,
    pub(super) reset_fn: SynopRlEnvResetFn,
    pub(super) step_fn: SynopRlEnvStepFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
}

impl Env for CxxDiscreteEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(self.num_actions)
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let mut obs = vec![0.0f32; self.obs_dim];
        let (has_seed, seed_val) = match seed {
            Some(s) => (true, s),
            None => (false, 0),
        };
        // SAFETY: `obs` has length `obs_dim`; `reset_fn` obeys `SynopRlEnvResetFn`.
        let st = unsafe {
            (self.reset_fn)(
                self.env_idx,
                has_seed,
                seed_val,
                self.owner.ptr(),
                obs.as_mut_ptr(),
                self.obs_dim,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, "CxxDiscreteEnv::reset"));
        }
        Ok(obs)
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let idx = action.as_discrete().ok_or_else(|| {
            FrameworkError::InvalidConfig("CxxDiscreteEnv requires Action::Discrete".to_owned())
        })?;
        let act_f32 = [idx as f32];
        let mut obs = vec![0.0f32; self.obs_dim];
        let mut reward = 0.0f32;
        let mut terminated = false;
        let mut truncated = false;
        // SAFETY: `act_f32` has 1 element, `obs` has `obs_dim` elements, out pointers are valid.
        let st = unsafe {
            (self.step_fn)(
                self.env_idx,
                act_f32.as_ptr(),
                1,
                self.owner.ptr(),
                obs.as_mut_ptr(),
                self.obs_dim,
                &mut reward,
                &mut terminated,
                &mut truncated,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, "CxxDiscreteEnv::step"));
        }
        Ok(EnvStep {
            obs,
            reward,
            terminated,
            truncated,
            info: Default::default(),
        })
    }
}

pub(super) struct CxxControlActorCritic {
    pub(super) obs_dim: usize,
    pub(super) action_dim: usize,
    pub(super) is_discrete: bool,
    pub(super) act_fn: SynopRlControlActFn,
    pub(super) value_fn: SynopRlControlValueFn,
    pub(super) eval_fn: SynopRlControlEvalFn,
    pub(super) update_fn: SynopRlControlUpdateFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) weight_gen: u64,
}

impl ControlActorCritic for CxxControlActorCritic {
    fn act(&mut self, obs: &[f32]) -> FrameworkResult<ActorCriticAction> {
        let stride = if self.is_discrete { 1 } else { self.action_dim };
        let mut act_buf = vec![0.0f32; stride];
        let mut log_prob = 0.0f32;
        let mut value = 0.0f32;
        // SAFETY: `obs` and `act_buf` are valid for their lengths and out ptrs are live.
        let st = unsafe {
            (self.act_fn)(
                obs.as_ptr(),
                obs.len(),
                self.owner.ptr(),
                act_buf.as_mut_ptr(),
                stride,
                &mut log_prob,
                &mut value,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, "CxxControlActorCritic::act"));
        }
        let action = if self.is_discrete {
            let idx = (act_buf[0].max(0.0) as usize).min(self.action_dim.saturating_sub(1));
            Action::Discrete(idx)
        } else {
            Action::Continuous(act_buf)
        };
        Ok(ActorCriticAction {
            action,
            log_prob,
            value,
        })
    }

    fn value(&self, obs: &[f32]) -> FrameworkResult<f32> {
        let mut val = 0.0f32;
        // SAFETY: `obs` and `&mut val` are valid for the duration of the call.
        let st = unsafe { (self.value_fn)(obs.as_ptr(), obs.len(), self.owner.ptr(), &mut val) };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxControlActorCritic::value",
            ));
        }
        Ok(val)
    }

    fn evaluate(&self, obs: &[f32], action: &Action) -> FrameworkResult<ActorCriticEval> {
        let act_vec = action_to_stride_vec(action, self.is_discrete, self.action_dim);
        let mut lp = 0.0f32;
        let mut val = 0.0f32;
        let mut ent = 0.0f32;
        // SAFETY: `obs`, `act_vec`, and out pointers are valid for the call.
        let st = unsafe {
            (self.eval_fn)(
                obs.as_ptr(),
                obs.len(),
                act_vec.as_ptr(),
                act_vec.len(),
                self.owner.ptr(),
                &mut lp,
                &mut val,
                &mut ent,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxControlActorCritic::evaluate",
            ));
        }
        Ok(ActorCriticEval {
            log_prob: lp,
            value: val,
            entropy: ent,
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
        let count = transitions.len();
        let action_stride = if self.is_discrete { 1 } else { self.action_dim };
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut act_flat = Vec::with_capacity(count * action_stride);
        for tr in transitions {
            obs_flat.extend_from_slice(&tr.obs);
            act_flat.extend_from_slice(&action_to_stride_vec(
                &tr.action,
                self.is_discrete,
                self.action_dim,
            ));
        }
        let (has_clip, clip_val) = match max_grad_norm {
            Some(v) => (true, v),
            None => (false, 0.0),
        };
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All flattened buffers and out pointers are valid for the duration of the call.
        let st = unsafe {
            (self.update_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                act_flat.as_ptr(),
                action_stride,
                log_prob_grads.as_ptr(),
                returns.as_ptr(),
                count,
                vf_coef,
                learning_rate,
                has_clip,
                clip_val,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxControlActorCritic::update",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

pub(super) struct CxxSacAgentBackend {
    pub(super) obs_dim: usize,
    pub(super) action_dim: usize,
    pub(super) sample_fn: SynopRlSacSampleFn,
    pub(super) eval_q_fn: SynopRlSacEvalQFn,
    pub(super) eval_target_q_fn: SynopRlSacEvalQFn,
    pub(super) update_critics_fn: SynopRlSacUpdateCriticsFn,
    pub(super) update_actor_fn: SynopRlSacUpdateActorFn,
    pub(super) soft_update_fn: SynopRlSoftTargetUpdateFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) weight_gen: u64,
}

impl SacAgentBackend for CxxSacAgentBackend {
    fn sample_action(&mut self, obs: &[f32], deterministic: bool) -> FrameworkResult<SacActorSample> {
        let mut act = vec![0.0f32; self.action_dim];
        let mut lp = 0.0f32;
        // SAFETY: `obs`, `act`, and `&mut lp` are valid for the call.
        let st = unsafe {
            (self.sample_fn)(
                obs.as_ptr(),
                obs.len(),
                deterministic,
                self.owner.ptr(),
                act.as_mut_ptr(),
                self.action_dim,
                &mut lp,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::sample_action",
            ));
        }
        Ok(SacActorSample {
            action: act,
            log_prob: lp,
        })
    }

    fn eval_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let mut q1 = 0.0f32;
        let mut q2 = 0.0f32;
        // SAFETY: `obs`, `action`, and out pointers are valid.
        let st = unsafe {
            (self.eval_q_fn)(
                obs.as_ptr(),
                obs.len(),
                action.as_ptr(),
                action.len(),
                self.owner.ptr(),
                &mut q1,
                &mut q2,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::eval_q_pair",
            ));
        }
        Ok((q1, q2))
    }

    fn eval_target_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let mut q1 = 0.0f32;
        let mut q2 = 0.0f32;
        // SAFETY: `obs`, `action`, and out pointers are valid.
        let st = unsafe {
            (self.eval_target_q_fn)(
                obs.as_ptr(),
                obs.len(),
                action.as_ptr(),
                action.len(),
                self.owner.ptr(),
                &mut q1,
                &mut q2,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::eval_target_q_pair",
            ));
        }
        Ok((q1, q2))
    }

    fn update_critics(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let count = transitions.len();
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut act_flat = Vec::with_capacity(count * self.action_dim);
        for tr in transitions {
            obs_flat.extend_from_slice(&tr.obs);
            let act = tr.action.as_continuous().ok_or_else(|| {
                FrameworkError::InvalidConfig("SAC requires Continuous actions".to_owned())
            })?;
            act_flat.extend_from_slice(act);
        }
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All flattened buffers and out pointers are valid for the call.
        let st = unsafe {
            (self.update_critics_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                act_flat.as_ptr(),
                self.action_dim,
                targets.as_ptr(),
                is_weights.as_ptr(),
                count,
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::update_critics",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn update_actor(
        &mut self,
        obs_batch: &[Vec<f32>],
        alpha: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let count = obs_batch.len();
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        for o in obs_batch {
            obs_flat.extend_from_slice(o);
        }
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: `obs_flat` and out pointers are valid for the call.
        let st = unsafe {
            (self.update_actor_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                count,
                alpha,
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::update_actor",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn soft_update_targets(&mut self, tau: f64) -> FrameworkResult<()> {
        // SAFETY: `soft_update_fn` obeys `SynopRlSoftTargetUpdateFn`.
        let st = unsafe { (self.soft_update_fn)(tau, self.owner.ptr()) };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxSacAgentBackend::soft_update_targets",
            ));
        }
        Ok(())
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

