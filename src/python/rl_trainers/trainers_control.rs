use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use synop_framework::rl::{
    ActionSpace, DqnConfig, DqnTrainer, DreamerConfig, DreamerTrainer, Env, EnvPpoConfig,
    EnvPpoTrainer, SacConfig, SacTrainer, SyncVecEnv,
};

use super::bridges_control::{PyControlActorCritic, PyDqnAgentBackend, PyEnv, PySacAgentBackend};
use super::bridges_world_gen::PyWorldModelBackend;
use super::helpers::{
    DynReplayBuffer, callable_max_positional_args, extract_member, fw_err_to_py,
    make_train_config, resolve_replay_buffer, step_summary_to_py,
};

// ============================================================================
// 7..10: Control & World-Model RL Trainers
// ============================================================================

fn build_action_space(action_dim: usize, is_discrete: bool) -> PyResult<ActionSpace> {
    if action_dim == 0 {
        return Err(PyValueError::new_err("action_dim must be >= 1"));
    }
    let space = if is_discrete {
        ActionSpace::Discrete(action_dim)
    } else {
        ActionSpace::Box {
            low: vec![-1.0; action_dim],
            high: vec![1.0; action_dim],
        }
    };
    space.validate().map_err(fw_err_to_py)?;
    Ok(space)
}

#[pyclass(name = "EnvPpoTrainer")]
pub struct PyEnvPpoTrainer {
    inner: Mutex<EnvPpoTrainer<PyControlActorCritic, SyncVecEnv>>,
    step_count: usize,
}

#[pymethods]
impl PyEnvPpoTrainer {
    #[new]
    #[pyo3(signature = (
        agent,
        env,
        *,
        obs_dim=4,
        action_dim=2,
        is_discrete=false,
        num_envs=1,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        rollout_steps=32,
        ppo_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        vf_coef=0.5,
        entropy_coef=0.01,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        agent: &Bound<'_, PyAny>,
        env: &Bound<'_, PyAny>,
        obs_dim: usize,
        action_dim: usize,
        is_discrete: bool,
        num_envs: usize,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        rollout_steps: usize,
        ppo_epochs: usize,
        gamma: f64,
        gae_lambda: f64,
        clip_range: f64,
        vf_coef: f64,
        entropy_coef: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let act_space = build_action_space(action_dim, is_discrete)?;
        let mut envs: Vec<Box<dyn Env>> = Vec::new();
        if let Ok(list) = env.downcast::<PyList>() {
            for item in list.iter() {
                envs.push(Box::new(PyEnv::from_py(
                    py,
                    &item,
                    obs_dim,
                    act_space.clone(),
                )?));
            }
        } else if env.is_callable() && extract_member(env, "step").is_none() {
            if num_envs == 0 {
                return Err(PyValueError::new_err("num_envs must be >= 1"));
            }
            let accepts_idx = callable_max_positional_args(py, env).map_or(true, |n| n >= 1);
            for i in 0..num_envs {
                let inst = if accepts_idx {
                    env.call1((i,))?
                } else {
                    env.call0()?
                };
                envs.push(Box::new(PyEnv::from_py(
                    py,
                    &inst,
                    obs_dim,
                    act_space.clone(),
                )?));
            }
        } else {
            envs.push(Box::new(PyEnv::from_py(py, env, obs_dim, act_space)?));
        }
        let vec_env = SyncVecEnv::new(envs).map_err(fw_err_to_py)?;
        let ac = PyControlActorCritic::from_py(py, agent, is_discrete)?;
        let cfg = EnvPpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            rollout_steps,
            ppo_epochs,
            gamma,
            gae_lambda,
            clip_range,
            vf_coef,
            entropy_coef,
        };
        let trainer = EnvPpoTrainer::new(cfg, ac, vec_env).map_err(fw_err_to_py)?;
        Ok(Self {
            inner: Mutex::new(trainer),
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    #[getter]
    fn env_steps_total(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("EnvPpoTrainer lock poisoned"))?;
        Ok(guard.env_steps_total())
    }

    fn step<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let summary = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("EnvPpoTrainer lock poisoned"))?;
            guard.train_step().map_err(fw_err_to_py)?
        };
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "SacTrainer")]
pub struct PySacTrainer {
    inner: SacTrainer<PySacAgentBackend, PyEnv, DynReplayBuffer>,
    step_count: usize,
}

#[pymethods]
impl PySacTrainer {
    #[new]
    #[pyo3(signature = (
        agent,
        env,
        *,
        replay_buffer=None,
        obs_dim=4,
        action_dim=2,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        gamma=0.99,
        tau=0.005,
        batch_size=32,
        learning_starts=32,
        initial_alpha=0.2,
        auto_alpha=true,
        target_entropy=-1.0,
        alpha_lr=3e-4,
        replay_capacity=10000,
        use_prioritized_replay=false,
        per_alpha=0.6,
        per_beta=0.4,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        agent: &Bound<'_, PyAny>,
        env: &Bound<'_, PyAny>,
        replay_buffer: Option<&Bound<'_, PyAny>>,
        obs_dim: usize,
        action_dim: usize,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        gamma: f64,
        tau: f64,
        batch_size: usize,
        learning_starts: usize,
        initial_alpha: f64,
        auto_alpha: bool,
        target_entropy: f64,
        alpha_lr: f64,
        replay_capacity: usize,
        use_prioritized_replay: bool,
        per_alpha: f64,
        per_beta: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let act_space = build_action_space(action_dim, false)?;
        let py_env = PyEnv::from_py(py, env, obs_dim, act_space)?;
        let sac_agent = PySacAgentBackend::from_py(agent)?;
        let replay = resolve_replay_buffer(
            replay_buffer,
            replay_capacity,
            use_prioritized_replay,
            per_alpha,
            per_beta,
            seed,
        )?;
        let cfg = SacConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            gamma,
            tau,
            batch_size,
            learning_starts,
            initial_alpha,
            auto_alpha,
            target_entropy,
            alpha_lr,
        };
        let trainer = SacTrainer::new(cfg, sac_agent, py_env, replay).map_err(fw_err_to_py)?;
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    #[getter]
    fn replay_len(&self) -> usize {
        self.inner.replay_len()
    }

    #[pyo3(signature = (collect_steps=1))]
    fn step<'py>(&mut self, py: Python<'py>, collect_steps: usize) -> PyResult<Bound<'py, PyDict>> {
        let summary = self
            .inner
            .train_step(collect_steps)
            .map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "DqnTrainer")]
pub struct PyDqnTrainer {
    inner: DqnTrainer<PyDqnAgentBackend, PyEnv, DynReplayBuffer>,
    step_count: usize,
}

#[pymethods]
impl PyDqnTrainer {
    #[new]
    #[pyo3(signature = (
        agent,
        env,
        *,
        replay_buffer=None,
        obs_dim=4,
        num_actions=2,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        gamma=0.99,
        batch_size=32,
        learning_starts=32,
        target_update_every=10,
        target_tau=1.0,
        huber_delta=1.0,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=500,
        replay_capacity=10000,
        use_prioritized_replay=false,
        per_alpha=0.6,
        per_beta=0.4,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        agent: &Bound<'_, PyAny>,
        env: &Bound<'_, PyAny>,
        replay_buffer: Option<&Bound<'_, PyAny>>,
        obs_dim: usize,
        num_actions: usize,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        gamma: f64,
        batch_size: usize,
        learning_starts: usize,
        target_update_every: usize,
        target_tau: f64,
        huber_delta: f64,
        eps_start: f64,
        eps_end: f64,
        eps_decay_steps: usize,
        replay_capacity: usize,
        use_prioritized_replay: bool,
        per_alpha: f64,
        per_beta: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let act_space = build_action_space(num_actions, true)?;
        let py_env = PyEnv::from_py(py, env, obs_dim, act_space)?;
        let dqn_agent = PyDqnAgentBackend::from_py(agent)?;
        let replay = resolve_replay_buffer(
            replay_buffer,
            replay_capacity,
            use_prioritized_replay,
            per_alpha,
            per_beta,
            seed,
        )?;
        let cfg = DqnConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            gamma,
            batch_size,
            learning_starts,
            target_update_every,
            target_tau,
            huber_delta,
            eps_start,
            eps_end,
            eps_decay_steps,
        };
        let trainer = DqnTrainer::new(cfg, dqn_agent, py_env, replay).map_err(fw_err_to_py)?;
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    #[getter]
    fn epsilon(&self) -> f64 {
        self.inner.epsilon()
    }

    #[pyo3(signature = (collect_steps=1))]
    fn step<'py>(&mut self, py: Python<'py>, collect_steps: usize) -> PyResult<Bound<'py, PyDict>> {
        let summary = self
            .inner
            .train_step(collect_steps)
            .map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "DreamerTrainer")]
pub struct PyDreamerTrainer {
    inner: DreamerTrainer<PyWorldModelBackend, PyEnv, DynReplayBuffer>,
    step_count: usize,
}

#[pymethods]
impl PyDreamerTrainer {
    #[new]
    #[pyo3(signature = (
        world_model,
        env,
        *,
        replay_buffer=None,
        obs_dim=4,
        action_dim=2,
        is_discrete=false,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        world_model_lr=3e-4,
        batch_size=16,
        learning_starts=16,
        imagination_horizon=8,
        gamma=0.99,
        gae_lambda=0.95,
        replay_capacity=10000,
        use_prioritized_replay=false,
        per_alpha=0.6,
        per_beta=0.4,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        world_model: &Bound<'_, PyAny>,
        env: &Bound<'_, PyAny>,
        replay_buffer: Option<&Bound<'_, PyAny>>,
        obs_dim: usize,
        action_dim: usize,
        is_discrete: bool,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        world_model_lr: f64,
        batch_size: usize,
        learning_starts: usize,
        imagination_horizon: usize,
        gamma: f64,
        gae_lambda: f64,
        replay_capacity: usize,
        use_prioritized_replay: bool,
        per_alpha: f64,
        per_beta: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let act_space = build_action_space(action_dim, is_discrete)?;
        let py_env = PyEnv::from_py(py, env, obs_dim, act_space)?;
        let wm = PyWorldModelBackend::from_py(world_model, is_discrete)?;
        let replay = resolve_replay_buffer(
            replay_buffer,
            replay_capacity,
            use_prioritized_replay,
            per_alpha,
            per_beta,
            seed,
        )?;
        let cfg = DreamerConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            world_model_lr,
            batch_size,
            learning_starts,
            imagination_horizon,
            gamma,
            lambda: gae_lambda,
        };
        let trainer = DreamerTrainer::new(cfg, wm, py_env, replay).map_err(fw_err_to_py)?;
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    #[pyo3(signature = (collect_steps=1))]
    fn step<'py>(&mut self, py: Python<'py>, collect_steps: usize) -> PyResult<Bound<'py, PyDict>> {
        let summary = self
            .inner
            .train_step(collect_steps)
            .map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}
