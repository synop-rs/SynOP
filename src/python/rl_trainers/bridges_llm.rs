use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use synop_framework::{FrameworkError, FrameworkResult};
use synop_framework::runtime::CachedRefPolicy;
use synop_framework::rl::{DenoisingTrajectory, PolicyBackend, ReferencePolicy, RewardFn, RewardOutcome, RolloutBackend, RolloutPrompt, RolloutSample, TeacherPolicy, WeightSyncPort, WeightSyncReceipt};
use synop_framework::distill::DifferentiableReward;

use super::convert::{
    DefaultPayloadKind, denoising_trajectory_to_py, dict_get, parse_rollout_sample, prompt_to_py,
    rollout_samples_to_py,
};
use super::helpers::{
    callable_max_positional_args, extract_member, optional_callable_member, py_err_to_framework,
    read_weight_gen, require_callable_member,
};

// ============================================================================
// PyO3 Trait Bridges (Live Python Callables -> Real Rust RL Traits)
// ============================================================================

pub(super) struct PyPolicyBackend {
    owner: Py<PyAny>,
    compute_log_probs_fn: Py<PyAny>,
    compute_values_fn: Option<Py<PyAny>>,
    apply_step_fn: Py<PyAny>,
    apply_step_accepts_max_grad_norm: bool,
    snapshot_params_fn: Option<Py<PyAny>>,
    fallback_gen: AtomicU64,
}

impl PyPolicyBackend {
    pub(super) fn from_py(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let compute_log_probs_fn = require_callable_member(obj, "compute_log_probs", "policy")?;
        let apply_step_fn = require_callable_member(obj, "apply_step", "policy")?;
        let apply_step_accepts_max_grad_norm =
            callable_max_positional_args(py, apply_step_fn.bind(py)).map_or(true, |n| n >= 4);
        let compute_values_fn = optional_callable_member(obj, "compute_values");
        let snapshot_params_fn = optional_callable_member(obj, "snapshot_params");
        Ok(Self {
            owner: obj.clone().unbind(),
            compute_log_probs_fn,
            compute_values_fn,
            apply_step_fn,
            apply_step_accepts_max_grad_norm,
            snapshot_params_fn,
            fallback_gen: AtomicU64::new(0),
        })
    }
}

impl PolicyBackend for PyPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        Python::with_gil(|py| {
            let py_samples = rollout_samples_to_py(py, samples)
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::compute_log_probs"))?;
            let res = self
                .compute_log_probs_fn
                .bind(py)
                .call1((py_samples,))
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::compute_log_probs"))?;
            res.extract::<Vec<Vec<f32>>>()
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::compute_log_probs"))
        })
    }

    fn compute_values(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let Some(ref f) = self.compute_values_fn else {
            return Ok(samples.iter().map(|_| Vec::new()).collect());
        };
        Python::with_gil(|py| {
            let py_samples = rollout_samples_to_py(py, samples)
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::compute_values"))?;
            let res = f
                .bind(py)
                .call1((py_samples,))
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::compute_values"))?;
            if let Ok(v) = res.extract::<Vec<Vec<f32>>>() {
                return Ok(v);
            }
            // Allow returning scalar per sample (convenient for RewardTrainer)
            let scalars = res
                .extract::<Vec<f32>>()
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::compute_values"))?;
            Ok(scalars.into_iter().map(|s| vec![s]).collect())
        })
    }

    fn apply_step(
        &mut self,
        samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        Python::with_gil(|py| {
            let py_samples = rollout_samples_to_py(py, samples)
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::apply_step"))?;
            let grads = sample_grad_signals.to_vec();
            let res = if self.apply_step_accepts_max_grad_norm {
                self.apply_step_fn
                    .bind(py)
                    .call1((py_samples, grads, learning_rate, max_grad_norm))
            } else {
                self.apply_step_fn
                    .bind(py)
                    .call1((py_samples, grads, learning_rate))
            }
            .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::apply_step"))?;
            let grad_norm: f64 = res
                .extract()
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::apply_step"))?;
            self.fallback_gen.fetch_add(1, Ordering::Relaxed);
            Ok(grad_norm)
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
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::snapshot_params"))?;
            res.extract::<BTreeMap<String, Vec<f32>>>()
                .map_err(|e| py_err_to_framework(py, e, "PolicyBackend::snapshot_params"))
        })
    }
}

pub(super) struct PyRolloutBackend {
    generate_fn: Py<PyAny>,
    default_kind: DefaultPayloadKind,
}

impl PyRolloutBackend {
    pub(super) fn from_py(obj: &Bound<'_, PyAny>, default_kind: DefaultPayloadKind) -> PyResult<Self> {
        let generate_fn = if let Some(m) = optional_callable_member(obj, "generate") {
            m
        } else if obj.is_callable() {
            obj.clone().unbind()
        } else {
            return Err(PyTypeError::new_err(
                "rollout must be callable or define a callable .generate(prompts, group_size) method",
            ));
        };
        Ok(Self {
            generate_fn,
            default_kind,
        })
    }
}

impl RolloutBackend for PyRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        Python::with_gil(|py| {
            let py_prompts = PyList::empty(py);
            for p in prompts {
                py_prompts
                    .append(
                        prompt_to_py(py, p)
                            .map_err(|e| py_err_to_framework(py, e, "RolloutBackend::generate"))?,
                    )
                    .map_err(|e| py_err_to_framework(py, e, "RolloutBackend::generate"))?;
            }
            let res = self
                .generate_fn
                .bind(py)
                .call1((py_prompts, group_size))
                .map_err(|e| py_err_to_framework(py, e, "RolloutBackend::generate"))?;
            let iter = res
                .try_iter()
                .map_err(|e| py_err_to_framework(py, e, "RolloutBackend::generate"))?;
            let mut out = Vec::new();
            for (idx, item) in iter.enumerate() {
                let item =
                    item.map_err(|e| py_err_to_framework(py, e, "RolloutBackend::generate"))?;
                let sample = parse_rollout_sample(&item, idx, self.default_kind)
                    .map_err(|e| py_err_to_framework(py, e, "RolloutBackend::generate"))?;
                out.push(sample);
            }
            Ok(out)
        })
    }
}

pub(super) struct PyRewardFn {
    name: String,
    score_fn: Py<PyAny>,
}

impl PyRewardFn {
    pub(super) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let name = extract_member(obj, "name")
            .and_then(|v| v.extract::<String>().ok())
            .unwrap_or_else(|| "py_reward".to_owned());
        let score_fn = if let Some(m) = optional_callable_member(obj, "score") {
            m
        } else if obj.is_callable() {
            obj.clone().unbind()
        } else {
            return Err(PyTypeError::new_err(
                "reward_fn must be callable or define a callable .score(samples) method",
            ));
        };
        Ok(Self { name, score_fn })
    }
}

impl RewardFn for PyRewardFn {
    fn name(&self) -> &str {
        &self.name
    }

    fn score(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> {
        Python::with_gil(|py| {
            let py_samples = rollout_samples_to_py(py, samples)
                .map_err(|e| py_err_to_framework(py, e, "RewardFn::score"))?;
            let res = self
                .score_fn
                .bind(py)
                .call1((py_samples,))
                .map_err(|e| py_err_to_framework(py, e, "RewardFn::score"))?;
            let iter = res
                .try_iter()
                .map_err(|e| py_err_to_framework(py, e, "RewardFn::score"))?;
            let mut out = Vec::new();
            for item in iter {
                let item = item.map_err(|e| py_err_to_framework(py, e, "RewardFn::score"))?;
                if let Ok(d) = item.downcast::<PyDict>() {
                    let score: f32 = dict_get(d, "score")
                        .map_err(|e| py_err_to_framework(py, e, "RewardFn::score"))?
                        .ok_or_else(|| {
                            FrameworkError::RewardError("reward outcome dict missing 'score'".into())
                        })?
                        .extract()
                        .map_err(|e| py_err_to_framework(py, e, "RewardFn::score"))?;
                    let breakdown: BTreeMap<String, f32> = dict_get(d, "breakdown")
                        .map_err(|e| py_err_to_framework(py, e, "RewardFn::score"))?
                        .map(|v| v.extract())
                        .transpose()
                        .map_err(|e| py_err_to_framework(py, e, "RewardFn::score"))?
                        .unwrap_or_default();
                    out.push(RewardOutcome { score, breakdown });
                } else {
                    let score: f32 = item
                        .extract()
                        .map_err(|e| py_err_to_framework(py, e, "RewardFn::score"))?;
                    out.push(RewardOutcome::scalar(score));
                }
            }
            Ok(out)
        })
    }
}

struct PyReferencePolicy {
    ref_fn: Py<PyAny>,
}

impl PyReferencePolicy {
    pub(super) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let ref_fn = if let Some(m) = optional_callable_member(obj, "ref_log_probs") {
            m
        } else if let Some(m) = optional_callable_member(obj, "compute_log_probs") {
            m
        } else if obj.is_callable() {
            obj.clone().unbind()
        } else {
            return Err(PyTypeError::new_err(
                "ref_policy must be callable or define .ref_log_probs(samples)",
            ));
        };
        Ok(Self { ref_fn })
    }
}

impl ReferencePolicy for PyReferencePolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        Python::with_gil(|py| {
            let py_samples = rollout_samples_to_py(py, samples)
                .map_err(|e| py_err_to_framework(py, e, "ReferencePolicy::ref_log_probs"))?;
            let res = self
                .ref_fn
                .bind(py)
                .call1((py_samples,))
                .map_err(|e| py_err_to_framework(py, e, "ReferencePolicy::ref_log_probs"))?;
            res.extract::<Vec<Vec<f32>>>()
                .map_err(|e| py_err_to_framework(py, e, "ReferencePolicy::ref_log_probs"))
        })
    }
}

pub(super) fn resolve_ref_policy(
    ref_policy: Option<&Bound<'_, PyAny>>,
    use_cached_ref: bool,
) -> PyResult<Option<Arc<dyn ReferencePolicy>>> {
    if let Some(obj) = ref_policy {
        if !obj.is_none() {
            return Ok(Some(Arc::new(PyReferencePolicy::from_py(obj)?)));
        }
    }
    if use_cached_ref {
        Ok(Some(Arc::new(CachedRefPolicy)))
    } else {
        Ok(None)
    }
}

pub(super) struct PyTeacherPolicy {
    teacher_fn: Py<PyAny>,
}

impl PyTeacherPolicy {
    pub(super) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let teacher_fn = if let Some(m) = optional_callable_member(obj, "teacher_log_probs") {
            m
        } else if let Some(m) = optional_callable_member(obj, "compute_log_probs") {
            m
        } else if obj.is_callable() {
            obj.clone().unbind()
        } else {
            return Err(PyTypeError::new_err(
                "teacher must be callable or define .teacher_log_probs(samples)",
            ));
        };
        Ok(Self { teacher_fn })
    }
}

impl TeacherPolicy for PyTeacherPolicy {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        Python::with_gil(|py| {
            let py_samples = rollout_samples_to_py(py, samples)
                .map_err(|e| py_err_to_framework(py, e, "TeacherPolicy::teacher_log_probs"))?;
            let res = self
                .teacher_fn
                .bind(py)
                .call1((py_samples,))
                .map_err(|e| py_err_to_framework(py, e, "TeacherPolicy::teacher_log_probs"))?;
            res.extract::<Vec<Vec<f32>>>()
                .map_err(|e| py_err_to_framework(py, e, "TeacherPolicy::teacher_log_probs"))
        })
    }
}

struct PyWeightSyncPort {
    sync_fn: Py<PyAny>,
}

impl PyWeightSyncPort {
    pub(super) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let sync_fn = if let Some(m) = optional_callable_member(obj, "sync_weights") {
            m
        } else if obj.is_callable() {
            obj.clone().unbind()
        } else {
            return Err(PyTypeError::new_err(
                "weight_sync must be callable or define .sync_weights(generation, params)",
            ));
        };
        Ok(Self { sync_fn })
    }
}

impl WeightSyncPort for PyWeightSyncPort {
    fn sync_weights(
        &self,
        generation: u64,
        params: &BTreeMap<String, Vec<f32>>,
    ) -> FrameworkResult<WeightSyncReceipt> {
        Python::with_gil(|py| {
            let py_params = PyDict::new(py);
            for (k, v) in params {
                py_params
                    .set_item(k, v.clone())
                    .map_err(|e| py_err_to_framework(py, e, "WeightSyncPort::sync_weights"))?;
            }
            let res = self
                .sync_fn
                .bind(py)
                .call1((generation, py_params))
                .map_err(|e| py_err_to_framework(py, e, "WeightSyncPort::sync_weights"))?;
            if let Ok(d) = res.downcast::<PyDict>() {
                let gen: u64 = dict_get(d, "generation")
                    .map_err(|e| py_err_to_framework(py, e, "WeightSyncPort::sync_weights"))?
                    .map(|v| v.extract())
                    .transpose()
                    .map_err(|e| py_err_to_framework(py, e, "WeightSyncPort::sync_weights"))?
                    .unwrap_or(generation);
                let synced_tensors: usize = dict_get(d, "synced_tensors")
                    .map_err(|e| py_err_to_framework(py, e, "WeightSyncPort::sync_weights"))?
                    .map(|v| v.extract())
                    .transpose()
                    .map_err(|e| py_err_to_framework(py, e, "WeightSyncPort::sync_weights"))?
                    .unwrap_or(params.len());
                let backend_tag: String = dict_get(d, "backend_tag")
                    .map_err(|e| py_err_to_framework(py, e, "WeightSyncPort::sync_weights"))?
                    .map(|v| v.extract())
                    .transpose()
                    .map_err(|e| py_err_to_framework(py, e, "WeightSyncPort::sync_weights"))?
                    .unwrap_or_else(|| "python".to_owned());
                return Ok(WeightSyncReceipt {
                    generation: gen,
                    synced_tensors,
                    backend_tag,
                });
            }
            if let Ok(gen) = res.extract::<u64>() {
                return Ok(WeightSyncReceipt {
                    generation: gen,
                    synced_tensors: params.len(),
                    backend_tag: "python".to_owned(),
                });
            }
            Ok(WeightSyncReceipt {
                generation,
                synced_tensors: params.len(),
                backend_tag: "python".to_owned(),
            })
        })
    }
}

pub(super) fn resolve_weight_sync(
    weight_sync: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Arc<dyn WeightSyncPort>>> {
    if let Some(obj) = weight_sync {
        if !obj.is_none() {
            return Ok(Some(Arc::new(PyWeightSyncPort::from_py(obj)?)));
        }
    }
    Ok(None)
}

pub(super) struct PyDifferentiableReward {
    score_and_grad_fn: Py<PyAny>,
}

impl PyDifferentiableReward {
    pub(super) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let score_and_grad_fn = if let Some(m) = optional_callable_member(obj, "score_and_grad") {
            m
        } else if obj.is_callable() {
            obj.clone().unbind()
        } else {
            return Err(PyTypeError::new_err(
                "diff_reward must be callable or define .score_and_grad(traj, pred)",
            ));
        };
        Ok(Self { score_and_grad_fn })
    }
}

impl DifferentiableReward for PyDifferentiableReward {
    fn score_and_grad(
        &self,
        traj: &DenoisingTrajectory,
        pred: &[f32],
    ) -> FrameworkResult<(f32, Vec<f32>)> {
        Python::with_gil(|py| {
            let py_traj = denoising_trajectory_to_py(py, traj)
                .map_err(|e| py_err_to_framework(py, e, "DifferentiableReward::score_and_grad"))?;
            let res = self
                .score_and_grad_fn
                .bind(py)
                .call1((py_traj, pred.to_vec()))
                .map_err(|e| py_err_to_framework(py, e, "DifferentiableReward::score_and_grad"))?;
            res.extract::<(f32, Vec<f32>)>()
                .map_err(|e| py_err_to_framework(py, e, "DifferentiableReward::score_and_grad"))
        })
    }
}
