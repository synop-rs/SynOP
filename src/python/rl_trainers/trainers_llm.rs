use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_framework::alignment::{DpoConfig, DpoTrainer, KtoSample, PreferencePair, RewardConfig, RewardTrainer};
use synop_framework::rl::{GrpoConfig, GrpoTrainer, PpoConfig, PpoTrainer};
use synop_framework::distill::{OpdConfig, OpdTrainer};
use synop_framework::supervised::{SftConfig, SftSample, SftTrainer};

use super::bridges_llm::{
    PyPolicyBackend, PyRewardFn, PyRolloutBackend, PyTeacherPolicy, resolve_ref_policy,
    resolve_weight_sync,
};
use super::convert::{DefaultPayloadKind, dict_get, parse_prompts, parse_token_rollout};
use super::helpers::{
    fw_err_to_py, make_train_config, parse_advantage_kind, parse_kl_kind, parse_opd_divergence,
    parse_pref_algorithm, step_summary_to_py,
};

// ============================================================================
// 1..6: LLM / Alignment / Reward Trainers
// ============================================================================

#[pyclass(name = "GrpoTrainer")]
pub struct PyGrpoTrainer {
    inner: GrpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyGrpoTrainer {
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
        clip_low=0.2,
        clip_high=0.2,
        kl_beta=0.04,
        kl_kind="k3",
        advantage_kind="standard",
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
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = GrpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            group_size,
            ppo_epochs,
            clip_low,
            clip_high,
            kl_beta,
            kl_estimator: parse_kl_kind(kl_kind)?,
            advantage_kind: parse_advantage_kind(advantage_kind)?,
            ..GrpoConfig::default()
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let roll = Arc::new(PyRolloutBackend::from_py(rollout, DefaultPayloadKind::Tokens)?);
        let rew = Arc::new(PyRewardFn::from_py(reward_fn)?);
        let mut trainer = GrpoTrainer::new(cfg, pol, roll, rew).map_err(fw_err_to_py)?;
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
        let parsed = parse_prompts(prompts, false)?;
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "PpoTrainer")]
pub struct PyPpoTrainer {
    inner: PpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyPpoTrainer {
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
        ppo_epochs=2,
        gamma=1.0,
        gae_lambda=0.95,
        clip_range=0.2,
        vf_coef=0.5,
        entropy_coef=0.01,
        kl_coef=0.05,
        kl_kind="k3",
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
        ppo_epochs: usize,
        gamma: f64,
        gae_lambda: f64,
        clip_range: f64,
        vf_coef: f64,
        entropy_coef: f64,
        kl_coef: f64,
        kl_kind: &str,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = PpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            ppo_epochs,
            gamma,
            gae_lambda,
            clip_range,
            vf_coef,
            entropy_coef,
            kl_coef,
            kl_estimator: parse_kl_kind(kl_kind)?,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let roll = Arc::new(PyRolloutBackend::from_py(rollout, DefaultPayloadKind::Tokens)?);
        let rew = Arc::new(PyRewardFn::from_py(reward_fn)?);
        let mut trainer = PpoTrainer::new(cfg, pol, roll, rew).map_err(fw_err_to_py)?;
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
        let parsed = parse_prompts(prompts, false)?;
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "DpoTrainer")]
pub struct PyDpoTrainer {
    inner: DpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyDpoTrainer {
    #[new]
    #[pyo3(signature = (
        policy,
        *,
        ref_policy=None,
        use_cached_ref=false,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        beta=0.1,
        algorithm="sigmoid",
        label_smoothing=0.0,
        simpo_gamma=0.5,
        orpo_lambda=0.1,
        kto_desirable_weight=1.0,
        kto_undesirable_weight=1.0,
        length_normalize=false,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        ref_policy: Option<&Bound<'_, PyAny>>,
        use_cached_ref: bool,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        beta: f64,
        algorithm: &str,
        label_smoothing: f64,
        simpo_gamma: f64,
        orpo_lambda: f64,
        kto_desirable_weight: f64,
        kto_undesirable_weight: f64,
        length_normalize: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = DpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            beta,
            algorithm: parse_pref_algorithm(
                algorithm,
                label_smoothing,
                simpo_gamma,
                orpo_lambda,
                kto_desirable_weight,
                kto_undesirable_weight,
            )?,
            length_normalize,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let rp = resolve_ref_policy(ref_policy, use_cached_ref)?;
        let trainer = DpoTrainer::new(cfg, pol, rp).map_err(fw_err_to_py)?;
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
                .map_err(|_| PyTypeError::new_err("each preference pair must be a dict"))?;
            let prompt_id: u64 = dict_get(d, "prompt_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(idx as u64);
            let chosen_d = dict_get(d, "chosen")?
                .ok_or_else(|| PyValueError::new_err("preference pair missing 'chosen'"))?;
            let rejected_d = dict_get(d, "rejected")?
                .ok_or_else(|| PyValueError::new_err("preference pair missing 'rejected'"))?;
            let chosen = parse_token_rollout(
                chosen_d
                    .downcast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("'chosen' must be a dict"))?,
            )?;
            let rejected = parse_token_rollout(
                rejected_d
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

    fn step_kto<'py>(
        &mut self,
        py: Python<'py>,
        samples: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut parsed = Vec::new();
        for (idx, item) in samples.try_iter()?.enumerate() {
            let item = item?;
            let d = item
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each KTO sample must be a dict"))?;
            let prompt_id: u64 = dict_get(d, "prompt_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(idx as u64);
            let desirable: bool = dict_get(d, "desirable")?
                .ok_or_else(|| PyValueError::new_err("KTO sample missing 'desirable'"))?
                .extract()?;
            let sample_obj = dict_get(d, "sample")?
                .ok_or_else(|| PyValueError::new_err("KTO sample missing 'sample'"))?;
            let sample = parse_token_rollout(
                sample_obj
                    .downcast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("KTO 'sample' must be a dict"))?,
            )?;
            parsed.push(KtoSample {
                prompt_id,
                sample,
                desirable,
            });
        }
        let summary = self.inner.train_kto_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "SftTrainer")]
pub struct PySftTrainer {
    inner: SftTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PySftTrainer {
    #[new]
    #[pyo3(signature = (
        policy,
        *,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        completion_only=true,
        seed=42
    ))]
    fn new(
        py: Python<'_>,
        policy: &Bound<'_, PyAny>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        completion_only: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = SftConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            completion_only,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let trainer = SftTrainer::new(cfg, pol).map_err(fw_err_to_py)?;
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
                .map_err(|_| PyTypeError::new_err("each SFT sample must be a dict"))?;
            let input_ids: Vec<u32> = dict_get(d, "input_ids")?
                .ok_or_else(|| PyValueError::new_err("SFT sample missing 'input_ids'"))?
                .extract()?;
            let target_ids: Vec<u32> = dict_get(d, "target_ids")?
                .ok_or_else(|| PyValueError::new_err("SFT sample missing 'target_ids'"))?
                .extract()?;
            let loss_mask: Vec<bool> = match dict_get(d, "loss_mask")? {
                Some(v) => v.extract()?,
                None => vec![true; target_ids.len()],
            };
            parsed.push(SftSample {
                input_ids,
                target_ids,
                loss_mask,
            });
        }
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "OpdTrainer")]
pub struct PyOpdTrainer {
    inner: OpdTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyOpdTrainer {
    #[new]
    #[pyo3(signature = (
        student,
        rollout,
        teacher,
        *,
        reward_fn=None,
        weight_sync=None,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        group_size=2,
        divergence="reverse_kl",
        jsd_beta=0.5,
        skew_alpha=0.1,
        distill_weight=1.0,
        rl_weight=0.0,
        clip_range=0.2,
        weight_sync_every=Some(1),
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        student: &Bound<'_, PyAny>,
        rollout: &Bound<'_, PyAny>,
        teacher: &Bound<'_, PyAny>,
        reward_fn: Option<&Bound<'_, PyAny>>,
        weight_sync: Option<&Bound<'_, PyAny>>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        group_size: usize,
        divergence: &str,
        jsd_beta: f64,
        skew_alpha: f64,
        distill_weight: f64,
        rl_weight: f64,
        clip_range: f64,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = OpdConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            group_size,
            divergence: parse_opd_divergence(divergence, jsd_beta, skew_alpha)?,
            distill_weight,
            rl_weight,
            clip_range,
        };
        let stu = PyPolicyBackend::from_py(py, student)?;
        let roll = Arc::new(PyRolloutBackend::from_py(rollout, DefaultPayloadKind::Tokens)?);
        let tea = Arc::new(PyTeacherPolicy::from_py(teacher)?);
        let mut trainer = OpdTrainer::new(cfg, stu, roll, tea).map_err(fw_err_to_py)?;
        if let Some(rf) = reward_fn {
            if !rf.is_none() {
                trainer = trainer.with_reward_fn(Arc::new(PyRewardFn::from_py(rf)?));
            }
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
        let parsed = parse_prompts(prompts, false)?;
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "RewardTrainer")]
pub struct PyRewardTrainer {
    inner: RewardTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyRewardTrainer {
    #[new]
    #[pyo3(signature = (
        model,
        *,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        margin=0.0,
        seed=42
    ))]
    fn new(
        py: Python<'_>,
        model: &Bound<'_, PyAny>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        margin: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = RewardConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            margin,
        };
        let pol = PyPolicyBackend::from_py(py, model)?;
        let trainer = RewardTrainer::new(cfg, pol).map_err(fw_err_to_py)?;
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
                .map_err(|_| PyTypeError::new_err("each preference pair must be a dict"))?;
            let prompt_id: u64 = dict_get(d, "prompt_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(idx as u64);
            let chosen = parse_token_rollout(
                dict_get(d, "chosen")?
                    .ok_or_else(|| PyValueError::new_err("preference pair missing 'chosen'"))?
                    .downcast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("'chosen' must be a dict"))?,
            )?;
            let rejected = parse_token_rollout(
                dict_get(d, "rejected")?
                    .ok_or_else(|| PyValueError::new_err("preference pair missing 'rejected'"))?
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
