use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use synop_framework::{FrameworkError, FrameworkResult};
use synop_framework::rl::{
    Action, EnvTransition, GeneratorBackend, ScoreCriticBackend, WorldImaginationRollout,
    WorldModelBackend, WorldModelUpdateStats,
};

use super::convert::{
    dict_get, env_transitions_to_py, parse_world_imagination, py_to_action,
    world_imagination_to_py,
};
use super::helpers::{
    callable_max_positional_args, optional_callable_member, py_err_to_framework, read_weight_gen,
    require_callable_member,
};

pub(super) struct PyWorldModelBackend {
    owner: Py<PyAny>,
    update_world_model_fn: Py<PyAny>,
    imagine_rollouts_fn: Py<PyAny>,
    update_actor_critic_fn: Py<PyAny>,
    act_real_fn: Py<PyAny>,
    is_discrete: bool,
    fallback_gen: AtomicU64,
}

impl PyWorldModelBackend {
    pub(super) fn from_py(obj: &Bound<'_, PyAny>, is_discrete: bool) -> PyResult<Self> {
        Ok(Self {
            owner: obj.clone().unbind(),
            update_world_model_fn: require_callable_member(
                obj,
                "update_world_model",
                "world_model",
            )?,
            imagine_rollouts_fn: require_callable_member(obj, "imagine_rollouts", "world_model")?,
            update_actor_critic_fn: require_callable_member(
                obj,
                "update_actor_critic_imagined",
                "world_model",
            )?,
            act_real_fn: require_callable_member(obj, "act_real", "world_model")?,
            is_discrete,
            fallback_gen: AtomicU64::new(0),
        })
    }
}

impl WorldModelBackend for PyWorldModelBackend {
    fn update_world_model(
        &mut self,
        transitions: &[EnvTransition],
        learning_rate: f64,
    ) -> FrameworkResult<WorldModelUpdateStats> {
        Python::with_gil(|py| {
            let py_trs = env_transitions_to_py(py, transitions)
                .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::update_world_model"))?;
            let res = self
                .update_world_model_fn
                .bind(py)
                .call1((py_trs, learning_rate))
                .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::update_world_model"))?;
            if let Ok(d) = res.downcast::<PyDict>() {
                let get_f64 = |k: &str| -> FrameworkResult<f64> {
                    Ok(dict_get(d, k)
                        .map_err(|e| {
                            py_err_to_framework(py, e, "WorldModelBackend::update_world_model")
                        })?
                        .map(|v| v.extract())
                        .transpose()
                        .map_err(|e| {
                            py_err_to_framework(py, e, "WorldModelBackend::update_world_model")
                        })?
                        .unwrap_or(0.0))
                };
                return Ok(WorldModelUpdateStats {
                    dynamics_kl: get_f64("dynamics_kl")?,
                    recon_loss: get_f64("recon_loss")?,
                    reward_loss: get_f64("reward_loss")?,
                    continue_loss: get_f64("continue_loss")?,
                    grad_norm: get_f64("grad_norm")?,
                });
            }
            let (dynamics_kl, recon_loss, reward_loss, continue_loss, grad_norm): (
                f64,
                f64,
                f64,
                f64,
                f64,
            ) = res.extract().map_err(|e| {
                py_err_to_framework(py, e, "WorldModelBackend::update_world_model")
            })?;
            Ok(WorldModelUpdateStats {
                dynamics_kl,
                recon_loss,
                reward_loss,
                continue_loss,
                grad_norm,
            })
        })
    }

    fn imagine_rollouts(
        &mut self,
        start_obs: &[Vec<f32>],
        horizon: usize,
    ) -> FrameworkResult<Vec<WorldImaginationRollout>> {
        Python::with_gil(|py| {
            let res = self
                .imagine_rollouts_fn
                .bind(py)
                .call1((start_obs.to_vec(), horizon))
                .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::imagine_rollouts"))?;
            let iter = res
                .try_iter()
                .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::imagine_rollouts"))?;
            let mut out = Vec::new();
            for item in iter {
                let item = item
                    .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::imagine_rollouts"))?;
                let im = parse_world_imagination(&item, self.is_discrete)
                    .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::imagine_rollouts"))?;
                out.push(im);
            }
            Ok(out)
        })
    }

    fn update_actor_critic_imagined(
        &mut self,
        imaginations: &[WorldImaginationRollout],
        lambda_returns: &[Vec<f32>],
        advantages: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<(f64, f64, f64)> {
        Python::with_gil(|py| {
            let py_im = PyList::empty(py);
            for im in imaginations {
                py_im
                    .append(world_imagination_to_py(py, im).map_err(|e| {
                        py_err_to_framework(py, e, "WorldModelBackend::update_actor_critic_imagined")
                    })?)
                    .map_err(|e| {
                        py_err_to_framework(py, e, "WorldModelBackend::update_actor_critic_imagined")
                    })?;
            }
            let res = self
                .update_actor_critic_fn
                .bind(py)
                .call1((
                    py_im,
                    lambda_returns.to_vec(),
                    advantages.to_vec(),
                    learning_rate,
                ))
                .map_err(|e| {
                    py_err_to_framework(py, e, "WorldModelBackend::update_actor_critic_imagined")
                })?;
            let out: (f64, f64, f64) = res.extract().map_err(|e| {
                py_err_to_framework(py, e, "WorldModelBackend::update_actor_critic_imagined")
            })?;
            self.fallback_gen.fetch_add(1, Ordering::Relaxed);
            Ok(out)
        })
    }

    fn act_real(&mut self, obs: &[f32]) -> FrameworkResult<(Action, f32, f32)> {
        Python::with_gil(|py| {
            let res = self
                .act_real_fn
                .bind(py)
                .call1((obs.to_vec(),))
                .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::act_real"))?;
            let tup = res.downcast::<PyTuple>().map_err(|_| {
                FrameworkError::PolicyError(
                    "WorldModelBackend::act_real must return (action, log_prob, value)".into(),
                )
            })?;
            if tup.len() != 3 {
                return Err(FrameworkError::PolicyError(
                    "WorldModelBackend::act_real must return a 3-tuple".into(),
                ));
            }
            let action = py_to_action(
                &tup.get_item(0)
                    .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::act_real"))?,
                self.is_discrete,
            )
            .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::act_real"))?;
            let lp: f32 = tup
                .get_item(1)
                .and_then(|v| v.extract())
                .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::act_real"))?;
            let val: f32 = tup
                .get_item(2)
                .and_then(|v| v.extract())
                .map_err(|e| py_err_to_framework(py, e, "WorldModelBackend::act_real"))?;
            Ok((action, lp, val))
        })
    }

    fn weight_generation(&self) -> u64 {
        Python::with_gil(|py| read_weight_gen(py, &self.owner, &self.fallback_gen))
    }
}

pub(super) struct PyGeneratorBackend {
    owner: Py<PyAny>,
    generate_fn: Py<PyAny>,
    apply_step_fn: Py<PyAny>,
    apply_accepts_max_grad_norm: bool,
    snapshot_params_fn: Option<Py<PyAny>>,
    fallback_gen: AtomicU64,
}

impl PyGeneratorBackend {
    pub(super) fn from_py(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let generate_fn = require_callable_member(obj, "generate", "generator")?;
        let apply_step_fn = require_callable_member(obj, "apply_generator_step", "generator")?;
        let apply_accepts_max_grad_norm =
            callable_max_positional_args(py, apply_step_fn.bind(py)).map_or(true, |n| n >= 6);
        let snapshot_params_fn = optional_callable_member(obj, "snapshot_params");
        Ok(Self {
            owner: obj.clone().unbind(),
            generate_fn,
            apply_step_fn,
            apply_accepts_max_grad_norm,
            snapshot_params_fn,
            fallback_gen: AtomicU64::new(0),
        })
    }
}

impl GeneratorBackend for PyGeneratorBackend {
    fn generate(
        &self,
        noise: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        Python::with_gil(|py| {
            let res = self
                .generate_fn
                .bind(py)
                .call1((noise.to_vec(), conditioning.to_vec(), timestep))
                .map_err(|e| py_err_to_framework(py, e, "GeneratorBackend::generate"))?;
            res.extract::<Vec<f32>>()
                .map_err(|e| py_err_to_framework(py, e, "GeneratorBackend::generate"))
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
        Python::with_gil(|py| {
            let res = if self.apply_accepts_max_grad_norm {
                self.apply_step_fn.bind(py).call1((
                    noise_batch.to_vec(),
                    conditioning_batch.to_vec(),
                    timesteps.to_vec(),
                    output_grads.to_vec(),
                    learning_rate,
                    max_grad_norm,
                ))
            } else {
                self.apply_step_fn.bind(py).call1((
                    noise_batch.to_vec(),
                    conditioning_batch.to_vec(),
                    timesteps.to_vec(),
                    output_grads.to_vec(),
                    learning_rate,
                ))
            }
            .map_err(|e| py_err_to_framework(py, e, "GeneratorBackend::apply_generator_step"))?;
            let gn: f64 = res
                .extract()
                .map_err(|e| py_err_to_framework(py, e, "GeneratorBackend::apply_generator_step"))?;
            self.fallback_gen.fetch_add(1, Ordering::Relaxed);
            Ok(gn)
        })
    }

    fn weight_generation(&self) -> u64 {
        Python::with_gil(|py| read_weight_gen(py, &self.owner, &self.fallback_gen))
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        let Some(ref f) = self.snapshot_params_fn else {
            return Ok(BTreeMap::new());
        };
        Python::with_gil(|py| {
            let res = f
                .bind(py)
                .call0()
                .map_err(|e| py_err_to_framework(py, e, "GeneratorBackend::snapshot_params"))?;
            res.extract::<BTreeMap<String, Vec<f32>>>()
                .map_err(|e| py_err_to_framework(py, e, "GeneratorBackend::snapshot_params"))
        })
    }
}

pub(super) struct PyScoreCriticBackend {
    predict_real_fn: Py<PyAny>,
    predict_fake_fn: Py<PyAny>,
    update_fake_fn: Py<PyAny>,
    gan_logit_fn: Option<Py<PyAny>>,
    update_gan_critic_fn: Option<Py<PyAny>>,
}

impl PyScoreCriticBackend {
    pub(super) fn from_py(
        obj: &Bound<'_, PyAny>,
        gan_discriminator: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let predict_real_fn = require_callable_member(obj, "predict_real_score", "score_critic")?;
        let predict_fake_fn = require_callable_member(obj, "predict_fake_score", "score_critic")?;
        let update_fake_fn = require_callable_member(obj, "update_fake_score", "score_critic")?;

        let gan_src = gan_discriminator.filter(|g| !g.is_none());
        let gan_logit_fn = gan_src
            .and_then(|g| optional_callable_member(g, "gan_logit"))
            .or_else(|| optional_callable_member(obj, "gan_logit"));
        let update_gan_critic_fn = gan_src
            .and_then(|g| optional_callable_member(g, "update_gan_critic"))
            .or_else(|| optional_callable_member(obj, "update_gan_critic"));

        Ok(Self {
            predict_real_fn,
            predict_fake_fn,
            update_fake_fn,
            gan_logit_fn,
            update_gan_critic_fn,
        })
    }
}

impl ScoreCriticBackend for PyScoreCriticBackend {
    fn predict_real_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        Python::with_gil(|py| {
            let res = self
                .predict_real_fn
                .bind(py)
                .call1((noisy_x.to_vec(), conditioning.to_vec(), timestep))
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::predict_real_score"))?;
            res.extract::<Vec<f32>>()
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::predict_real_score"))
        })
    }

    fn predict_fake_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        Python::with_gil(|py| {
            let res = self
                .predict_fake_fn
                .bind(py)
                .call1((noisy_x.to_vec(), conditioning.to_vec(), timestep))
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::predict_fake_score"))?;
            res.extract::<Vec<f32>>()
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::predict_fake_score"))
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
        Python::with_gil(|py| {
            let res = self
                .update_fake_fn
                .bind(py)
                .call1((
                    noisy_batch.to_vec(),
                    conditioning_batch.to_vec(),
                    timesteps.to_vec(),
                    targets.to_vec(),
                    learning_rate,
                ))
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::update_fake_score"))?;
            res.extract::<f64>()
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::update_fake_score"))
        })
    }

    fn gan_logit(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Option<f32>> {
        let Some(ref f) = self.gan_logit_fn else {
            return Ok(None);
        };
        Python::with_gil(|py| {
            let res = f
                .bind(py)
                .call1((noisy_x.to_vec(), conditioning.to_vec(), timestep))
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::gan_logit"))?;
            if res.is_none() {
                return Ok(None);
            }
            let logit: f32 = res
                .extract()
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::gan_logit"))?;
            Ok(Some(logit))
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
        let Some(ref f) = self.update_gan_critic_fn else {
            return Ok(0.0);
        };
        Python::with_gil(|py| {
            let res = f
                .bind(py)
                .call1((
                    real_noisy.to_vec(),
                    fake_noisy.to_vec(),
                    conditioning.to_vec(),
                    timesteps.to_vec(),
                    learning_rate,
                ))
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::update_gan_critic"))?;
            res.extract::<f64>()
                .map_err(|e| py_err_to_framework(py, e, "ScoreCriticBackend::update_gan_critic"))
        })
    }
}
