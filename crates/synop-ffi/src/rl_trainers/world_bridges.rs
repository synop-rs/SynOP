use std::sync::Arc;
use synop_framework::{FrameworkError, FrameworkResult};
use synop_framework::rl::{
    Action, DqnAgentBackend, EnvTransition, WorldImaginationRollout, WorldModelBackend,
    WorldModelUpdateStats,
};
use crate::firewall::SYNOP_OK;
use crate::rl::{CxxCallbackOwner, cb_status_to_framework_err};

use super::callbacks::{
    SynopRlControlActFn, SynopRlDqnQValuesFn, SynopRlDqnUpdateFn, SynopRlSoftTargetUpdateFn,
    SynopRlWorldImagineFn, SynopRlWorldUpdateAcFn, SynopRlWorldUpdateFn,
};
use super::types::{SynopRlWorldModelUpdateStats, action_to_stride_vec};

pub(super) struct CxxDqnAgentBackend {
    pub(super) obs_dim: usize,
    pub(super) num_actions: usize,
    pub(super) q_values_fn: SynopRlDqnQValuesFn,
    pub(super) target_q_values_fn: SynopRlDqnQValuesFn,
    pub(super) update_q_fn: SynopRlDqnUpdateFn,
    pub(super) sync_target_fn: SynopRlSoftTargetUpdateFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) weight_gen: u64,
}

impl DqnAgentBackend for CxxDqnAgentBackend {
    fn q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        let mut qs = vec![0.0f32; self.num_actions];
        // SAFETY: `obs` and `qs` are valid for their lengths.
        let st = unsafe {
            (self.q_values_fn)(
                obs.as_ptr(),
                obs.len(),
                self.owner.ptr(),
                qs.as_mut_ptr(),
                self.num_actions,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDqnAgentBackend::q_values",
            ));
        }
        Ok(qs)
    }

    fn target_q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        let mut qs = vec![0.0f32; self.num_actions];
        // SAFETY: `obs` and `qs` are valid for their lengths.
        let st = unsafe {
            (self.target_q_values_fn)(
                obs.as_ptr(),
                obs.len(),
                self.owner.ptr(),
                qs.as_mut_ptr(),
                self.num_actions,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDqnAgentBackend::target_q_values",
            ));
        }
        Ok(qs)
    }

    fn update_q_network(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        huber_delta: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let count = transitions.len();
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut actions = Vec::with_capacity(count);
        for tr in transitions {
            obs_flat.extend_from_slice(&tr.obs);
            let a = tr.action.as_discrete().ok_or_else(|| {
                FrameworkError::InvalidConfig("DQN requires Discrete actions".to_owned())
            })?;
            actions.push(a as u32);
        }
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All slices and out pointers are valid for the call.
        let st = unsafe {
            (self.update_q_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                actions.as_ptr(),
                targets.as_ptr(),
                is_weights.as_ptr(),
                count,
                huber_delta,
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDqnAgentBackend::update_q_network",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn sync_target_network(&mut self, tau: f64) -> FrameworkResult<()> {
        // SAFETY: `sync_target_fn` obeys `SynopRlSoftTargetUpdateFn`.
        let st = unsafe { (self.sync_target_fn)(tau, self.owner.ptr()) };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDqnAgentBackend::sync_target_network",
            ));
        }
        Ok(())
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

pub(super) struct CxxWorldModelBackend {
    pub(super) obs_dim: usize,
    pub(super) action_dim: usize,
    pub(super) latent_dim: usize,
    pub(super) update_wm_fn: SynopRlWorldUpdateFn,
    pub(super) imagine_fn: SynopRlWorldImagineFn,
    pub(super) update_ac_fn: SynopRlWorldUpdateAcFn,
    pub(super) act_real_fn: SynopRlControlActFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) weight_gen: u64,
}

impl WorldModelBackend for CxxWorldModelBackend {
    fn update_world_model(
        &mut self,
        transitions: &[EnvTransition],
        learning_rate: f64,
    ) -> FrameworkResult<WorldModelUpdateStats> {
        let count = transitions.len();
        let mut obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut act_flat = Vec::with_capacity(count * self.action_dim);
        let mut rewards = Vec::with_capacity(count);
        let mut next_obs_flat = Vec::with_capacity(count * self.obs_dim);
        let mut terminated = Vec::with_capacity(count);
        for tr in transitions {
            obs_flat.extend_from_slice(&tr.obs);
            act_flat.extend_from_slice(&action_to_stride_vec(
                &tr.action,
                false,
                self.action_dim,
            ));
            rewards.push(tr.reward);
            next_obs_flat.extend_from_slice(&tr.next_obs);
            terminated.push(u8::from(tr.terminated));
        }
        let mut pod = SynopRlWorldModelUpdateStats::default();
        // SAFETY: All flattened arrays and `&mut pod` are valid for the call.
        let st = unsafe {
            (self.update_wm_fn)(
                obs_flat.as_ptr(),
                self.obs_dim,
                act_flat.as_ptr(),
                self.action_dim,
                rewards.as_ptr(),
                next_obs_flat.as_ptr(),
                terminated.as_ptr(),
                count,
                learning_rate,
                self.owner.ptr(),
                &mut pod,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxWorldModelBackend::update_world_model",
            ));
        }
        Ok(WorldModelUpdateStats {
            dynamics_kl: pod.dynamics_kl,
            recon_loss: pod.recon_loss,
            reward_loss: pod.reward_loss,
            continue_loss: pod.continue_loss,
            grad_norm: pod.grad_norm,
        })
    }

    fn imagine_rollouts(
        &mut self,
        start_obs: &[Vec<f32>],
        horizon: usize,
    ) -> FrameworkResult<Vec<WorldImaginationRollout>> {
        let batch_size = start_obs.len();
        let mut start_flat = Vec::with_capacity(batch_size * self.obs_dim);
        for o in start_obs {
            start_flat.extend_from_slice(o);
        }
        let bh = batch_size * horizon;
        let mut latents_flat = vec![0.0f32; bh * self.latent_dim];
        let mut actions_flat = vec![0.0f32; bh * self.action_dim];
        let mut rewards_flat = vec![0.0f32; bh];
        let mut continues_flat = vec![0.0f32; bh];
        let mut values_flat = vec![0.0f32; bh];
        let mut log_probs_flat = vec![0.0f32; bh];

        // SAFETY: All output buffers are sized to `batch_size * horizon * dim`.
        let st = unsafe {
            (self.imagine_fn)(
                start_flat.as_ptr(),
                batch_size,
                self.obs_dim,
                horizon,
                self.latent_dim,
                self.action_dim,
                self.owner.ptr(),
                latents_flat.as_mut_ptr(),
                actions_flat.as_mut_ptr(),
                rewards_flat.as_mut_ptr(),
                continues_flat.as_mut_ptr(),
                values_flat.as_mut_ptr(),
                log_probs_flat.as_mut_ptr(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxWorldModelBackend::imagine_rollouts",
            ));
        }

        let mut out = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let mut latents = Vec::with_capacity(horizon);
            let mut actions = Vec::with_capacity(horizon);
            let base = b * horizon;
            for h in 0..horizon {
                let idx = base + h;
                latents.push(
                    latents_flat[idx * self.latent_dim..(idx + 1) * self.latent_dim].to_vec(),
                );
                actions.push(Action::Continuous(
                    actions_flat[idx * self.action_dim..(idx + 1) * self.action_dim].to_vec(),
                ));
            }
            out.push(WorldImaginationRollout {
                latent_states: latents,
                actions,
                predicted_rewards: rewards_flat[base..base + horizon].to_vec(),
                predicted_continues: continues_flat[base..base + horizon].to_vec(),
                values: values_flat[base..base + horizon].to_vec(),
                log_probs: log_probs_flat[base..base + horizon].to_vec(),
            });
        }
        Ok(out)
    }

    fn update_actor_critic_imagined(
        &mut self,
        imaginations: &[WorldImaginationRollout],
        lambda_returns: &[Vec<f32>],
        advantages: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<(f64, f64, f64)> {
        let batch_size = imaginations.len();
        let horizon = imaginations.first().map_or(0, |im| im.latent_states.len());
        let mut latents_flat = Vec::with_capacity(batch_size * horizon * self.latent_dim);
        let mut rets_flat = Vec::with_capacity(batch_size * horizon);
        let mut advs_flat = Vec::with_capacity(batch_size * horizon);
        for ((im, r), a) in imaginations
            .iter()
            .zip(lambda_returns.iter())
            .zip(advantages.iter())
        {
            for l in &im.latent_states {
                latents_flat.extend_from_slice(l);
            }
            rets_flat.extend_from_slice(r);
            advs_flat.extend_from_slice(a);
        }
        let mut actor_loss = 0.0f64;
        let mut critic_loss = 0.0f64;
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All flattened arrays and out pointers are valid for the call.
        let st = unsafe {
            (self.update_ac_fn)(
                latents_flat.as_ptr(),
                rets_flat.as_ptr(),
                advs_flat.as_ptr(),
                batch_size,
                horizon,
                self.latent_dim,
                learning_rate,
                self.owner.ptr(),
                &mut actor_loss,
                &mut critic_loss,
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxWorldModelBackend::update_actor_critic_imagined",
            ));
        }
        self.weight_gen = next_gen;
        Ok((actor_loss, critic_loss, grad_norm))
    }

    fn act_real(&mut self, obs: &[f32]) -> FrameworkResult<(Action, f32, f32)> {
        let mut act = vec![0.0f32; self.action_dim];
        let mut lp = 0.0f32;
        let mut val = 0.0f32;
        // SAFETY: `obs`, `act`, and out pointers are valid for the call.
        let st = unsafe {
            (self.act_real_fn)(
                obs.as_ptr(),
                obs.len(),
                self.owner.ptr(),
                act.as_mut_ptr(),
                self.action_dim,
                &mut lp,
                &mut val,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxWorldModelBackend::act_real",
            ));
        }
        Ok((Action::Continuous(act), lp, val))
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

