use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use synop_framework::{FrameworkError, FrameworkResult, MetricMap};
use synop_framework::rl::{
    Action, ActionSpace, ActorCriticAction, ActorCriticEval, ControlActorCritic, DqnAgentBackend,
    Env, EnvStep, EnvTransition, ObservationSpace, SacActorSample, SacAgentBackend,
};

use super::convert::{action_to_py, dict_get, env_transitions_to_py, py_to_action};
use super::helpers::{
    callable_max_positional_args, fw_err_to_py, py_err_to_framework, read_weight_gen,
    require_callable_member,
};

pub(super) struct PyEnv {
    reset_fn: Py<PyAny>,
    reset_accepts_seed: bool,
    step_fn: Py<PyAny>,
    obs_space: ObservationSpace,
    action_space: ActionSpace,
}

impl PyEnv {
    pub(super) fn from_py(
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
        obs_dim: usize,
        action_space: ActionSpace,
    ) -> PyResult<Self> {
        if obs_dim == 0 {
            return Err(PyValueError::new_err("obs_dim must be >= 1"));
        }
        action_space.validate().map_err(fw_err_to_py)?;
        let reset_fn = require_callable_member(obj, "reset", "env")?;
        let reset_accepts_seed =
            callable_max_positional_args(py, reset_fn.bind(py)).map_or(true, |n| n >= 1);
        let step_fn = require_callable_member(obj, "step", "env")?;
        Ok(Self {
            reset_fn,
            reset_accepts_seed,
            step_fn,
            obs_space: ObservationSpace::Vector(obs_dim),
            action_space,
        })
    }
}

impl Env for PyEnv {
    fn observation_space(&self) -> ObservationSpace {
        self.obs_space.clone()
    }

    fn action_space(&self) -> ActionSpace {
        self.action_space.clone()
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        Python::with_gil(|py| {
            let res = if self.reset_accepts_seed {
                self.reset_fn.bind(py).call1((seed,))
            } else {
                self.reset_fn.bind(py).call0()
            }
            .map_err(|e| py_err_to_framework(py, e, "Env::reset"))?;
            // Support Gymnasium `(obs, info)` tuple as well as direct `obs` list.
            if let Ok(tup) = res.downcast::<PyTuple>() {
                if tup.len() == 2 {
                    if let Ok(second) = tup.get_item(1) {
                        if second.is_instance_of::<PyDict>() {
                            let first = tup
                                .get_item(0)
                                .map_err(|e| py_err_to_framework(py, e, "Env::reset"))?;
                            return first
                                .extract::<Vec<f32>>()
                                .map_err(|e| py_err_to_framework(py, e, "Env::reset"));
                        }
                    }
                }
            }
            res.extract::<Vec<f32>>()
                .map_err(|e| py_err_to_framework(py, e, "Env::reset"))
        })
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        Python::with_gil(|py| {
            let py_act = action_to_py(py, action)
                .map_err(|e| py_err_to_framework(py, e, "Env::step"))?;
            let res = self
                .step_fn
                .bind(py)
                .call1((py_act,))
                .map_err(|e| py_err_to_framework(py, e, "Env::step"))?;

            if let Ok(d) = res.downcast::<PyDict>() {
                let obs: Vec<f32> = dict_get(d, "obs")
                    .map_err(|e| py_err_to_framework(py, e, "Env::step"))?
                    .ok_or_else(|| FrameworkError::EnvError("env step dict missing 'obs'".into()))?
                    .extract()
                    .map_err(|e| py_err_to_framework(py, e, "Env::step"))?;
                let reward: f32 = dict_get(d, "reward")
                    .map_err(|e| py_err_to_framework(py, e, "Env::step"))?
                    .ok_or_else(|| {
                        FrameworkError::EnvError("env step dict missing 'reward'".into())
                    })?
                    .extract()
                    .map_err(|e| py_err_to_framework(py, e, "Env::step"))?;
                let terminated: bool = dict_get(d, "terminated")
                    .map_err(|e| py_err_to_framework(py, e, "Env::step"))?
                    .map(|v| v.extract())
                    .transpose()
                    .map_err(|e| py_err_to_framework(py, e, "Env::step"))?
                    .unwrap_or(false);
                let truncated: bool = dict_get(d, "truncated")
                    .map_err(|e| py_err_to_framework(py, e, "Env::step"))?
                    .map(|v| v.extract())
                    .transpose()
                    .map_err(|e| py_err_to_framework(py, e, "Env::step"))?
                    .unwrap_or(false);
                return Ok(EnvStep {
                    obs,
                    reward,
                    terminated,
                    truncated,
                    info: MetricMap::new(),
                });
            }

            if let Ok(tup) = res.downcast::<PyTuple>() {
                if tup.len() >= 4 {
                    let obs: Vec<f32> = tup
                        .get_item(0)
                        .and_then(|v| v.extract())
                        .map_err(|e| py_err_to_framework(py, e, "Env::step"))?;
                    let reward: f32 = tup
                        .get_item(1)
                        .and_then(|v| v.extract())
                        .map_err(|e| py_err_to_framework(py, e, "Env::step"))?;
                    let terminated: bool = tup
                        .get_item(2)
                        .and_then(|v| v.extract())
                        .map_err(|e| py_err_to_framework(py, e, "Env::step"))?;
                    let truncated: bool = tup
                        .get_item(3)
                        .and_then(|v| v.extract())
                        .map_err(|e| py_err_to_framework(py, e, "Env::step"))?;
                    let mut info = MetricMap::new();
                    if tup.len() >= 5 {
                        if let Ok(info_obj) = tup.get_item(4) {
                            if let Ok(info_dict) = info_obj.downcast::<PyDict>() {
                                for (k, v) in info_dict.iter() {
                                    if let (Ok(ks), Ok(vf)) =
                                        (k.extract::<String>(), v.extract::<f64>())
                                    {
                                        info.insert(ks, vf);
                                    }
                                }
                            }
                        }
                    }
                    return Ok(EnvStep {
                        obs,
                        reward,
                        terminated,
                        truncated,
                        info,
                    });
                }
            }
            Err(FrameworkError::EnvError(
                "Env::step must return (obs, reward, terminated, truncated[, info]) or dict"
                    .to_owned(),
            ))
        })
    }
}

pub(super) struct PyControlActorCritic {
    owner: Py<PyAny>,
    act_fn: Py<PyAny>,
    value_fn: Py<PyAny>,
    evaluate_fn: Py<PyAny>,
    update_fn: Py<PyAny>,
    update_accepts_max_grad_norm: bool,
    is_discrete: bool,
    fallback_gen: AtomicU64,
}

impl PyControlActorCritic {
    pub(super) fn from_py(py: Python<'_>, obj: &Bound<'_, PyAny>, is_discrete: bool) -> PyResult<Self> {
        let act_fn = require_callable_member(obj, "act", "agent")?;
        let value_fn = require_callable_member(obj, "value", "agent")?;
        let evaluate_fn = require_callable_member(obj, "evaluate", "agent")?;
        let update_fn = require_callable_member(obj, "update", "agent")?;
        let update_accepts_max_grad_norm =
            callable_max_positional_args(py, update_fn.bind(py)).map_or(true, |n| n >= 6);
        Ok(Self {
            owner: obj.clone().unbind(),
            act_fn,
            value_fn,
            evaluate_fn,
            update_fn,
            update_accepts_max_grad_norm,
            is_discrete,
            fallback_gen: AtomicU64::new(0),
        })
    }
}

impl ControlActorCritic for PyControlActorCritic {
    fn act(&mut self, obs: &[f32]) -> FrameworkResult<ActorCriticAction> {
        Python::with_gil(|py| {
            let res = self
                .act_fn
                .bind(py)
                .call1((obs.to_vec(),))
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?;
            if let Ok(d) = res.downcast::<PyDict>() {
                let act_obj = dict_get(d, "action")
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?
                    .ok_or_else(|| {
                        FrameworkError::PolicyError("act() dict missing 'action'".into())
                    })?;
                let action = py_to_action(&act_obj, self.is_discrete)
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?;
                let log_prob: f32 = dict_get(d, "log_prob")
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?
                    .ok_or_else(|| {
                        FrameworkError::PolicyError("act() dict missing 'log_prob'".into())
                    })?
                    .extract()
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?;
                let value: f32 = dict_get(d, "value")
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?
                    .ok_or_else(|| {
                        FrameworkError::PolicyError("act() dict missing 'value'".into())
                    })?
                    .extract()
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?;
                return Ok(ActorCriticAction {
                    action,
                    log_prob,
                    value,
                });
            }
            let tup = res
                .downcast::<PyTuple>()
                .map_err(|_| {
                    FrameworkError::PolicyError(
                        "ControlActorCritic::act must return (action, log_prob, value) or dict"
                            .into(),
                    )
                })?;
            if tup.len() != 3 {
                return Err(FrameworkError::PolicyError(
                    "ControlActorCritic::act tuple must have length 3".into(),
                ));
            }
            let action = py_to_action(
                &tup.get_item(0)
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?,
                self.is_discrete,
            )
            .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?;
            let log_prob: f32 = tup
                .get_item(1)
                .and_then(|v| v.extract())
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?;
            let value: f32 = tup
                .get_item(2)
                .and_then(|v| v.extract())
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::act"))?;
            Ok(ActorCriticAction {
                action,
                log_prob,
                value,
            })
        })
    }

    fn value(&self, obs: &[f32]) -> FrameworkResult<f32> {
        Python::with_gil(|py| {
            let res = self
                .value_fn
                .bind(py)
                .call1((obs.to_vec(),))
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::value"))?;
            res.extract::<f32>()
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::value"))
        })
    }

    fn evaluate(&self, obs: &[f32], action: &Action) -> FrameworkResult<ActorCriticEval> {
        Python::with_gil(|py| {
            let py_act = action_to_py(py, action)
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::evaluate"))?;
            let res = self
                .evaluate_fn
                .bind(py)
                .call1((obs.to_vec(), py_act))
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::evaluate"))?;
            if let Ok(d) = res.downcast::<PyDict>() {
                let log_prob: f32 = dict_get(d, "log_prob")
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::evaluate"))?
                    .ok_or_else(|| {
                        FrameworkError::PolicyError("evaluate() dict missing 'log_prob'".into())
                    })?
                    .extract()
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::evaluate"))?;
                let value: f32 = dict_get(d, "value")
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::evaluate"))?
                    .ok_or_else(|| {
                        FrameworkError::PolicyError("evaluate() dict missing 'value'".into())
                    })?
                    .extract()
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::evaluate"))?;
                let entropy: f32 = dict_get(d, "entropy")
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::evaluate"))?
                    .map(|v| v.extract())
                    .transpose()
                    .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::evaluate"))?
                    .unwrap_or(0.0);
                return Ok(ActorCriticEval {
                    log_prob,
                    value,
                    entropy,
                });
            }
            let (log_prob, value, entropy): (f32, f32, f32) = res
                .extract()
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::evaluate"))?;
            Ok(ActorCriticEval {
                log_prob,
                value,
                entropy,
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
        Python::with_gil(|py| {
            let py_trs = env_transitions_to_py(py, transitions)
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::update"))?;
            let res = if self.update_accepts_max_grad_norm {
                self.update_fn.bind(py).call1((
                    py_trs,
                    log_prob_grads.to_vec(),
                    returns.to_vec(),
                    vf_coef,
                    learning_rate,
                    max_grad_norm,
                ))
            } else {
                self.update_fn.bind(py).call1((
                    py_trs,
                    log_prob_grads.to_vec(),
                    returns.to_vec(),
                    vf_coef,
                    learning_rate,
                ))
            }
            .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::update"))?;
            let gn: f64 = res
                .extract()
                .map_err(|e| py_err_to_framework(py, e, "ControlActorCritic::update"))?;
            self.fallback_gen.fetch_add(1, Ordering::Relaxed);
            Ok(gn)
        })
    }

    fn weight_generation(&self) -> u64 {
        Python::with_gil(|py| read_weight_gen(py, &self.owner, &self.fallback_gen))
    }
}

pub(super) struct PySacAgentBackend {
    owner: Py<PyAny>,
    sample_action_fn: Py<PyAny>,
    eval_q_pair_fn: Py<PyAny>,
    eval_target_q_pair_fn: Py<PyAny>,
    update_critics_fn: Py<PyAny>,
    update_actor_fn: Py<PyAny>,
    soft_update_targets_fn: Py<PyAny>,
    fallback_gen: AtomicU64,
}

impl PySacAgentBackend {
    pub(super) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            owner: obj.clone().unbind(),
            sample_action_fn: require_callable_member(obj, "sample_action", "sac_agent")?,
            eval_q_pair_fn: require_callable_member(obj, "eval_q_pair", "sac_agent")?,
            eval_target_q_pair_fn: require_callable_member(
                obj,
                "eval_target_q_pair",
                "sac_agent",
            )?,
            update_critics_fn: require_callable_member(obj, "update_critics", "sac_agent")?,
            update_actor_fn: require_callable_member(obj, "update_actor", "sac_agent")?,
            soft_update_targets_fn: require_callable_member(
                obj,
                "soft_update_targets",
                "sac_agent",
            )?,
            fallback_gen: AtomicU64::new(0),
        })
    }
}

impl SacAgentBackend for PySacAgentBackend {
    fn sample_action(&mut self, obs: &[f32], deterministic: bool) -> FrameworkResult<SacActorSample> {
        Python::with_gil(|py| {
            let res = self
                .sample_action_fn
                .bind(py)
                .call1((obs.to_vec(), deterministic))
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::sample_action"))?;
            if let Ok(d) = res.downcast::<PyDict>() {
                let action: Vec<f32> = dict_get(d, "action")
                    .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::sample_action"))?
                    .ok_or_else(|| {
                        FrameworkError::PolicyError("sample_action dict missing 'action'".into())
                    })?
                    .extract()
                    .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::sample_action"))?;
                let log_prob: f32 = dict_get(d, "log_prob")
                    .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::sample_action"))?
                    .ok_or_else(|| {
                        FrameworkError::PolicyError("sample_action dict missing 'log_prob'".into())
                    })?
                    .extract()
                    .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::sample_action"))?;
                return Ok(SacActorSample { action, log_prob });
            }
            let (action, log_prob): (Vec<f32>, f32) = res
                .extract()
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::sample_action"))?;
            Ok(SacActorSample { action, log_prob })
        })
    }

    fn eval_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        Python::with_gil(|py| {
            let res = self
                .eval_q_pair_fn
                .bind(py)
                .call1((obs.to_vec(), action.to_vec()))
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::eval_q_pair"))?;
            res.extract::<(f32, f32)>()
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::eval_q_pair"))
        })
    }

    fn eval_target_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        Python::with_gil(|py| {
            let res = self
                .eval_target_q_pair_fn
                .bind(py)
                .call1((obs.to_vec(), action.to_vec()))
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::eval_target_q_pair"))?;
            res.extract::<(f32, f32)>()
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::eval_target_q_pair"))
        })
    }

    fn update_critics(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        Python::with_gil(|py| {
            let py_trs = env_transitions_to_py(py, transitions)
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::update_critics"))?;
            let res = self
                .update_critics_fn
                .bind(py)
                .call1((py_trs, targets.to_vec(), is_weights.to_vec(), learning_rate))
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::update_critics"))?;
            res.extract::<f64>()
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::update_critics"))
        })
    }

    fn update_actor(
        &mut self,
        obs_batch: &[Vec<f32>],
        alpha: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        Python::with_gil(|py| {
            let res = self
                .update_actor_fn
                .bind(py)
                .call1((obs_batch.to_vec(), alpha, learning_rate))
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::update_actor"))?;
            let gn: f64 = res
                .extract()
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::update_actor"))?;
            self.fallback_gen.fetch_add(1, Ordering::Relaxed);
            Ok(gn)
        })
    }

    fn soft_update_targets(&mut self, tau: f64) -> FrameworkResult<()> {
        Python::with_gil(|py| {
            self.soft_update_targets_fn
                .bind(py)
                .call1((tau,))
                .map_err(|e| py_err_to_framework(py, e, "SacAgentBackend::soft_update_targets"))?;
            Ok(())
        })
    }

    fn weight_generation(&self) -> u64 {
        Python::with_gil(|py| read_weight_gen(py, &self.owner, &self.fallback_gen))
    }
}

pub(super) struct PyDqnAgentBackend {
    owner: Py<PyAny>,
    q_values_fn: Py<PyAny>,
    target_q_values_fn: Py<PyAny>,
    update_q_network_fn: Py<PyAny>,
    sync_target_network_fn: Py<PyAny>,
    fallback_gen: AtomicU64,
}

impl PyDqnAgentBackend {
    pub(super) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            owner: obj.clone().unbind(),
            q_values_fn: require_callable_member(obj, "q_values", "dqn_agent")?,
            target_q_values_fn: require_callable_member(obj, "target_q_values", "dqn_agent")?,
            update_q_network_fn: require_callable_member(obj, "update_q_network", "dqn_agent")?,
            sync_target_network_fn: require_callable_member(
                obj,
                "sync_target_network",
                "dqn_agent",
            )?,
            fallback_gen: AtomicU64::new(0),
        })
    }
}

impl DqnAgentBackend for PyDqnAgentBackend {
    fn q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        Python::with_gil(|py| {
            let res = self
                .q_values_fn
                .bind(py)
                .call1((obs.to_vec(),))
                .map_err(|e| py_err_to_framework(py, e, "DqnAgentBackend::q_values"))?;
            res.extract::<Vec<f32>>()
                .map_err(|e| py_err_to_framework(py, e, "DqnAgentBackend::q_values"))
        })
    }

    fn target_q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        Python::with_gil(|py| {
            let res = self
                .target_q_values_fn
                .bind(py)
                .call1((obs.to_vec(),))
                .map_err(|e| py_err_to_framework(py, e, "DqnAgentBackend::target_q_values"))?;
            res.extract::<Vec<f32>>()
                .map_err(|e| py_err_to_framework(py, e, "DqnAgentBackend::target_q_values"))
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
        Python::with_gil(|py| {
            let py_trs = env_transitions_to_py(py, transitions)
                .map_err(|e| py_err_to_framework(py, e, "DqnAgentBackend::update_q_network"))?;
            let res = self
                .update_q_network_fn
                .bind(py)
                .call1((
                    py_trs,
                    targets.to_vec(),
                    is_weights.to_vec(),
                    huber_delta,
                    learning_rate,
                ))
                .map_err(|e| py_err_to_framework(py, e, "DqnAgentBackend::update_q_network"))?;
            let gn: f64 = res
                .extract()
                .map_err(|e| py_err_to_framework(py, e, "DqnAgentBackend::update_q_network"))?;
            self.fallback_gen.fetch_add(1, Ordering::Relaxed);
            Ok(gn)
        })
    }

    fn sync_target_network(&mut self, tau: f64) -> FrameworkResult<()> {
        Python::with_gil(|py| {
            self.sync_target_network_fn
                .bind(py)
                .call1((tau,))
                .map_err(|e| py_err_to_framework(py, e, "DqnAgentBackend::sync_target_network"))?;
            Ok(())
        })
    }

    fn weight_generation(&self) -> u64 {
        Python::with_gil(|py| read_weight_gen(py, &self.owner, &self.fallback_gen))
    }
}
