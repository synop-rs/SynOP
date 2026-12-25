use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_framework::alignment::{DiffusionDpoConfig, DiffusionDpoTrainer, PreferencePair};
use synop_framework::rl::{FlowGrpoConfig, FlowGrpoTrainer, VideoGrpoConfig, VideoGrpoTrainer};
use synop_framework::distill::{ReflConfig, ReflTrainer, SelfForcingConfig, SelfForcingVideoItem, SelfForcingVideoTrainer};

use super::bridges_llm::{
    PyDifferentiableReward, PyPolicyBackend, PyRewardFn, PyRolloutBackend, resolve_ref_policy,
    resolve_weight_sync,
};
use super::bridges_world_gen::{PyGeneratorBackend, PyScoreCriticBackend};
use super::convert::{DefaultPayloadKind, dict_get, parse_denoising_trajectory, parse_prompts};
use super::helpers::{
    fw_err_to_py, make_train_config, parse_advantage_kind, parse_kl_kind, step_summary_to_py,
};

// ============================================================================
// 11..15: Diffusion / Flow / Video RL Trainers
// ============================================================================

#[pyclass(name = "FlowGrpoTrainer")]
pub struct PyFlowGrpoTrainer {
    inner: FlowGrpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyFlowGrpoTrainer {
    #[new]
    #[pyo3(signature = (
        policy,
        rollout,
        reward_fn,
        *,
        ref_policy=None,
        use_cached_ref=false,
        weight_sync=None,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        group_size=4,
        ppo_epochs=1,
        clip_low=0.1,
        clip_high=0.1,
        kl_beta=0.02,
        kl_kind="k3",
        advantage_kind="standard",
        video_early_step_boost=1.0,
        weight_sync_every=Some(1),
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        rollout: &Bound<'_, PyAny>,
        reward_fn: &Bound<'_, PyAny>,
        ref_policy: Option<&Bound<'_, PyAny>>,
        use_cached_ref: bool,
        weight_sync: Option<&Bound<'_, PyAny>>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        group_size: usize,
        ppo_epochs: usize,
        clip_low: f64,
        clip_high: f64,
        kl_beta: f64,
        kl_kind: &str,
        advantage_kind: &str,
        video_early_step_boost: f32,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = FlowGrpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            group_size,
            ppo_epochs,
            clip_low,
            clip_high,
            kl_beta,
            kl_estimator: parse_kl_kind(kl_kind)?,
            advantage_kind: parse_advantage_kind(advantage_kind)?,
            video_early_step_boost,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let roll = Arc::new(PyRolloutBackend::from_py(
            rollout,
            DefaultPayloadKind::Denoising,
        )?);
        let rew = Arc::new(PyRewardFn::from_py(reward_fn)?);
        let mut trainer = FlowGrpoTrainer::new(cfg, pol, roll, rew).map_err(fw_err_to_py)?;
        if let Some(rp) = resolve_ref_policy(ref_policy, use_cached_ref)? {
            trainer = trainer.with_ref_policy(rp);
        }
        if let Some(ws) = resolve_weight_sync(weight_sync)? {
            trainer = trainer.with_weight_sync(ws);
        }
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        prompts: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let parsed = parse_prompts(prompts, true)?;
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "DiffusionDpoTrainer")]
pub struct PyDiffusionDpoTrainer {
    inner: DiffusionDpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyDiffusionDpoTrainer {
    #[new]
    #[pyo3(signature = (
        policy,
        *,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        beta=100.0,
        seed=42
    ))]
    fn new(
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        beta: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = DiffusionDpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            beta,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let trainer = DiffusionDpoTrainer::new(cfg, pol).map_err(fw_err_to_py)?;
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        pairs: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut parsed = Vec::new();
        for (idx, item) in pairs.try_iter()?.enumerate() {
            let item = item?;
            let d = item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each diffusion preference pair must be a dict"))?;
            let prompt_id: u64 = dict_get(d, "prompt_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(idx as u64);
            let chosen = parse_denoising_trajectory(
                dict_get(d, "chosen")?
                    .ok_or_else(|| PyValueError::new_err("diffusion pair missing 'chosen'"))?
                    .downcast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("'chosen' must be a dict"))?,
            )?;
            let rejected = parse_denoising_trajectory(
                dict_get(d, "rejected")?
                    .ok_or_else(|| PyValueError::new_err("diffusion pair missing 'rejected'"))?
                    .downcast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("'rejected' must be a dict"))?,
            )?;
            parsed.push(PreferencePair {
                prompt_id,
                chosen,
                rejected,
            });
        }
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "ReflTrainer")]
pub struct PyReflTrainer {
    inner: ReflTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyReflTrainer {
    #[new]
    #[pyo3(signature = (
        policy,
        diff_reward,
        *,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        reward_scale=1.0,
        anchor_weight=0.1,
        trunc_backprop_steps=1,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        diff_reward: &Bound<'_, PyAny>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        reward_scale: f64,
        anchor_weight: f64,
        trunc_backprop_steps: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = ReflConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            reward_scale,
            anchor_weight,
            trunc_backprop_steps,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let rew = Arc::new(PyDifferentiableReward::from_py(diff_reward)?);
        let trainer = ReflTrainer::new(cfg, pol, rew).map_err(fw_err_to_py)?;
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        trajectories: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut parsed = Vec::new();
        for item in trajectories.try_iter()? {
            let item = item?;
            let d = item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each denoising trajectory must be a dict"))?;
            parsed.push(parse_denoising_trajectory(d)?);
        }
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "VideoGrpoTrainer")]
pub struct PyVideoGrpoTrainer {
    inner: VideoGrpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyVideoGrpoTrainer {
    #[new]
    #[pyo3(signature = (
        policy,
        rollout,
        reward_fn,
        *,
        ref_policy=None,
        use_cached_ref=false,
        weight_sync=None,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        group_size=4,
        ppo_epochs=1,
        clip_low=0.1,
        clip_high=0.1,
        kl_beta=0.02,
        kl_kind="k3",
        advantage_kind="standard",
        temporal_smoothness_penalty=0.1,
        flicker_penalty=0.2,
        early_chunk_weight=1.25,
        weight_sync_every=Some(1),
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        rollout: &Bound<'_, PyAny>,
        reward_fn: &Bound<'_, PyAny>,
        ref_policy: Option<&Bound<'_, PyAny>>,
        use_cached_ref: bool,
        weight_sync: Option<&Bound<'_, PyAny>>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        group_size: usize,
        ppo_epochs: usize,
        clip_low: f64,
        clip_high: f64,
        kl_beta: f64,
        kl_kind: &str,
        advantage_kind: &str,
        temporal_smoothness_penalty: f64,
        flicker_penalty: f64,
        early_chunk_weight: f32,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = VideoGrpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            group_size,
            ppo_epochs,
            clip_low,
            clip_high,
            kl_beta,
            kl_estimator: parse_kl_kind(kl_kind)?,
            advantage_kind: parse_advantage_kind(advantage_kind)?,
            temporal_smoothness_penalty,
            flicker_penalty,
            early_chunk_weight,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let roll = Arc::new(PyRolloutBackend::from_py(
            rollout,
            DefaultPayloadKind::Video,
        )?);
        let rew = Arc::new(PyRewardFn::from_py(reward_fn)?);
        let mut trainer = VideoGrpoTrainer::new(cfg, pol, roll, rew).map_err(fw_err_to_py)?;
        if let Some(rp) = resolve_ref_policy(ref_policy, use_cached_ref)? {
            trainer = trainer.with_ref_policy(rp);
        }
        if let Some(ws) = resolve_weight_sync(weight_sync)? {
            trainer = trainer.with_weight_sync(ws);
        }
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        prompts: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let parsed = parse_prompts(prompts, true)?;
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "SelfForcingVideoTrainer")]
pub struct PySelfForcingVideoTrainer {
    inner: SelfForcingVideoTrainer<PyGeneratorBackend, PyScoreCriticBackend>,
    step_count: usize,
}

#[pymethods]
impl PySelfForcingVideoTrainer {
    #[new]
    #[pyo3(signature = (
        generator,
        score_critic,
        *,
        weight_sync=None,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        fake_score_lr=1e-4,
        fake_score_steps_per_gen_step=2,
        normalize_dmd_grad=true,
        boundary_continuity_weight=0.1,
        grad_horizon_chunks=None,
        weight_sync_every=Some(1),
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        generator: &Bound<'_, PyAny>,
        score_critic: &Bound<'_, PyAny>,
        weight_sync: Option<&Bound<'_, PyAny>>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        fake_score_lr: f64,
        fake_score_steps_per_gen_step: usize,
        normalize_dmd_grad: bool,
        boundary_continuity_weight: f64,
        grad_horizon_chunks: Option<usize>,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = SelfForcingConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            fake_score_lr,
            fake_score_steps_per_gen_step,
            normalize_dmd_grad,
            boundary_continuity_weight,
            grad_horizon_chunks,
        };
        let gen = PyGeneratorBackend::from_py(py, generator)?;
        let critic = PyScoreCriticBackend::from_py(score_critic, None)?;
        let mut trainer = SelfForcingVideoTrainer::new(cfg, gen, critic).map_err(fw_err_to_py)?;
        if let Some(ws) = resolve_weight_sync(weight_sync)? {
            trainer = trainer.with_weight_sync(ws);
        }
        Ok(Self {
            inner: trainer,
            step_count: 0,
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.step_count
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        batch: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut parsed = Vec::new();
        for item in batch.try_iter()? {
            let item = item?;
            let d = item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each SelfForcing item must be a dict"))?;
            let chunk_noises: Vec<Vec<f32>> = dict_get(d, "chunk_noises")?
                .ok_or_else(|| PyValueError::new_err("SelfForcing item missing 'chunk_noises'"))?
                .extract()?;
            let chunk_diff_noises: Vec<Vec<f32>> = dict_get(d, "chunk_diff_noises")?
                .ok_or_else(|| {
                    PyValueError::new_err("SelfForcing item missing 'chunk_diff_noises'")
                })?
                .extract()?;
            let chunk_timesteps: Vec<f32> = dict_get(d, "chunk_timesteps")?
                .ok_or_else(|| PyValueError::new_err("SelfForcing item missing 'chunk_timesteps'"))?
                .extract()?;
            let prompt_conditioning: Vec<f32> = dict_get(d, "prompt_conditioning")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            parsed.push(SelfForcingVideoItem {
                chunk_noises,
                chunk_diff_noises,
                chunk_timesteps,
                prompt_conditioning,
            });
        }
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}
