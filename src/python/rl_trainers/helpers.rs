use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_framework::{FrameworkError, FrameworkResult, StepSummary, TrainConfig};
use synop_framework::distill::{AudioLmOpdMode, OpdDivergenceKind};
use synop_framework::alignment::{DpoLossKind, PreferenceAlgorithm};
use synop_framework::rl::{EnvTransition, GrpoAdvantageKind, KlEstimator, PrioritizedReplayBuffer, ReplayBatch, ReplayBuffer, UniformReplayBuffer};

use crate::python::rl::{PyPrioritizedReplayBuffer, PyUniformReplayBuffer};

// ============================================================================
// Error Mapping & Config / Summary Helpers
// ============================================================================

pub(super) fn py_err_to_framework(py: Python<'_>, err: PyErr, ctx: &str) -> FrameworkError {
    let kind = if err.is_instance_of::<PyValueError>(py) {
        "ValueError"
    } else if err.is_instance_of::<PyTypeError>(py) {
        "TypeError"
    } else {
        "RuntimeError"
    };
    FrameworkError::ExternalServiceError(format!("{kind} in {ctx}: {err}"))
}

pub(super) fn fw_err_to_py(e: FrameworkError) -> PyErr {
    match e {
        FrameworkError::InvalidConfig(m) => PyValueError::new_err(m),
        FrameworkError::ShapeMismatch { expected, actual } => {
            PyValueError::new_err(format!("shape mismatch: expected {expected}, got {actual}"))
        }
        FrameworkError::EmptyBatch(ctx) => PyValueError::new_err(format!("empty batch in {ctx}")),
        FrameworkError::NumericalError(m) => PyValueError::new_err(format!("numerical error: {m}")),
        FrameworkError::ExternalServiceError(m) => {
            if m.starts_with("ValueError") {
                PyValueError::new_err(m)
            } else if m.starts_with("TypeError") {
                PyTypeError::new_err(m)
            } else {
                PyRuntimeError::new_err(m)
            }
        }
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

pub(super) fn step_summary_to_py<'py>(
    py: Python<'py>,
    summary: &StepSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("step", summary.step)?;
    d.set_item("loss", summary.loss)?;
    d.set_item("grad_norm", summary.grad_norm)?;
    d.set_item("weight_generation", summary.weight_generation)?;
    let metrics = PyDict::new(py);
    for (k, &v) in &summary.metrics.scalars {
        metrics.set_item(k, v)?;
    }
    d.set_item("metrics", metrics)?;
    Ok(d)
}

pub(super) fn make_train_config(
    learning_rate: f64,
    max_grad_norm: Option<f64>,
    weight_sync_every: Option<usize>,
    seed: u64,
) -> TrainConfig {
    TrainConfig {
        learning_rate,
        max_grad_norm,
        weight_sync_every,
        seed,
        ..TrainConfig::default()
    }
}

pub(super) fn parse_kl_kind(kind: &str) -> PyResult<KlEstimator> {
    match kind.to_ascii_lowercase().as_str() {
        "k1" => Ok(KlEstimator::K1),
        "k2" => Ok(KlEstimator::K2),
        "k3" => Ok(KlEstimator::K3),
        other => Err(PyValueError::new_err(format!(
            "unknown kl_kind '{other}' (expected 'k1', 'k2', or 'k3')"
        ))),
    }
}

pub(super) fn parse_advantage_kind(kind: &str) -> PyResult<GrpoAdvantageKind> {
    match kind.to_ascii_lowercase().as_str() {
        "standard" | "standard_grpo" | "grpo" => Ok(GrpoAdvantageKind::StandardGrpo),
        "dr_grpo" | "drgrpo" => Ok(GrpoAdvantageKind::DrGrpo),
        "rloo" => Ok(GrpoAdvantageKind::Rloo),
        other => Err(PyValueError::new_err(format!(
            "unknown advantage_kind '{other}' (expected 'standard', 'dr_grpo', or 'rloo')"
        ))),
    }
}

pub(super) fn parse_dpo_loss_kind(
    kind: &str,
    label_smoothing: f64,
    simpo_gamma: f64,
) -> PyResult<DpoLossKind> {
    match kind.to_ascii_lowercase().as_str() {
        "sigmoid" | "dpo" => Ok(DpoLossKind::Sigmoid),
        "ipo" => Ok(DpoLossKind::Ipo),
        "cdpo" => Ok(DpoLossKind::Cdpo { label_smoothing }),
        "simpo" => Ok(DpoLossKind::SimPo { gamma: simpo_gamma }),
        other => Err(PyValueError::new_err(format!(
            "unknown dpo loss kind '{other}' (expected 'sigmoid', 'ipo', 'cdpo', or 'simpo')"
        ))),
    }
}

pub(super) fn parse_pref_algorithm(
    algorithm: &str,
    label_smoothing: f64,
    simpo_gamma: f64,
    orpo_lambda: f64,
    kto_desirable_weight: f64,
    kto_undesirable_weight: f64,
) -> PyResult<PreferenceAlgorithm> {
    match algorithm.to_ascii_lowercase().as_str() {
        "sigmoid" | "dpo" => Ok(PreferenceAlgorithm::Dpo(DpoLossKind::Sigmoid)),
        "ipo" => Ok(PreferenceAlgorithm::Dpo(DpoLossKind::Ipo)),
        "cdpo" => Ok(PreferenceAlgorithm::Dpo(DpoLossKind::Cdpo {
            label_smoothing,
        })),
        "simpo" => Ok(PreferenceAlgorithm::Dpo(DpoLossKind::SimPo {
            gamma: simpo_gamma,
        })),
        "orpo" => Ok(PreferenceAlgorithm::Orpo {
            lambda: orpo_lambda,
        }),
        "kto" => Ok(PreferenceAlgorithm::Kto {
            desirable_weight: kto_desirable_weight,
            undesirable_weight: kto_undesirable_weight,
        }),
        other => Err(PyValueError::new_err(format!(
            "unknown preference algorithm '{other}' (expected sigmoid/ipo/cdpo/simpo/orpo/kto)"
        ))),
    }
}

pub(super) fn parse_opd_divergence(kind: &str, jsd_beta: f64, skew_alpha: f64) -> PyResult<OpdDivergenceKind> {
    match kind.to_ascii_lowercase().as_str() {
        "reverse_kl" => Ok(OpdDivergenceKind::ReverseKl),
        "forward_kl" => Ok(OpdDivergenceKind::ForwardKl),
        "jsd" | "generalized_jsd" => Ok(OpdDivergenceKind::GeneralizedJsd { beta: jsd_beta }),
        "skew_kl" => Ok(OpdDivergenceKind::SkewKl { alpha: skew_alpha }),
        other => Err(PyValueError::new_err(format!(
            "unknown divergence '{other}' (expected 'reverse_kl', 'forward_kl', 'jsd', or 'skew_kl')"
        ))),
    }
}

pub(super) fn parse_audio_opd_mode(mode: &str) -> PyResult<AudioLmOpdMode> {
    match mode.to_ascii_lowercase().as_str() {
        "speech_to_speech" | "s2s" => Ok(AudioLmOpdMode::SpeechToSpeech),
        "text_teacher_to_audio_student" | "text_to_audio" | "t2a" => {
            Ok(AudioLmOpdMode::TextTeacherToAudioStudent)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown audio OPD mode '{other}' (expected 'speech_to_speech' or 'text_teacher_to_audio_student')"
        ))),
    }
}

pub(super) fn extract_member<'py>(obj: &Bound<'py, PyAny>, name: &str) -> Option<Bound<'py, PyAny>> {
    if let Ok(d) = obj.downcast::<PyDict>() {
        d.get_item(name).ok().flatten()
    } else {
        obj.getattr(name).ok()
    }
}

pub(super) fn require_callable_member<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    owner: &str,
) -> PyResult<Py<PyAny>> {
    let m = extract_member(obj, name)
        .ok_or_else(|| PyTypeError::new_err(format!("{owner} missing required method '{name}'")))?;
    if !m.is_callable() {
        return Err(PyTypeError::new_err(format!(
            "{owner}.{name} must be callable"
        )));
    }
    Ok(m.unbind())
}

pub(super) fn optional_callable_member(obj: &Bound<'_, PyAny>, name: &str) -> Option<Py<PyAny>> {
    let m = extract_member(obj, name)?;
    if m.is_none() || !m.is_callable() {
        return None;
    }
    Some(m.unbind())
}

/// Inspects the maximum number of positional arguments a Python callable accepts.
/// Returns `None` if it accepts `*args` or inspection fails.
pub(super) fn callable_max_positional_args(py: Python<'_>, func: &Bound<'_, PyAny>) -> Option<usize> {
    let inspect = py.import("inspect").ok()?;
    let sig = inspect.call_method1("signature", (func,)).ok()?;
    let params = sig.getattr("parameters").ok()?;
    let values = params.call_method0("values").ok()?;
    let mut count = 0usize;
    for item in values.try_iter().ok()? {
        let p = item.ok()?;
        let kind: i32 = p.getattr("kind").ok()?.extract().ok()?;
        if kind == 2 {
            // VAR_POSITIONAL (*args)
            return None;
        }
        if kind == 0 || kind == 1 {
            // POSITIONAL_ONLY or POSITIONAL_OR_KEYWORD
            count += 1;
        }
    }
    Some(count)
}

pub(super) fn read_weight_gen(
    py: Python<'_>,
    owner: &Py<PyAny>,
    fallback: &AtomicU64,
) -> u64 {
    let bound = owner.bind(py);
    if let Some(m) = extract_member(bound, "weight_generation") {
        if m.is_callable() {
            if let Ok(res) = m.call0() {
                if let Ok(g) = res.extract::<u64>() {
                    return g;
                }
            }
        } else if let Ok(g) = m.extract::<u64>() {
            return g;
        }
    }
    fallback.load(Ordering::Relaxed)
}

// ============================================================================
// Shared Replay Buffer Adapter (`UniformReplayBuffer` / `PrioritizedReplayBuffer`)
// ============================================================================

pub enum DynReplayBuffer {
    Uniform(Arc<Mutex<UniformReplayBuffer>>),
    Prioritized(Arc<Mutex<PrioritizedReplayBuffer>>),
}

impl ReplayBuffer for DynReplayBuffer {
    fn capacity(&self) -> usize {
        match self {
            Self::Uniform(b) => b.lock().unwrap_or_else(|e| e.into_inner()).capacity(),
            Self::Prioritized(b) => b.lock().unwrap_or_else(|e| e.into_inner()).capacity(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Uniform(b) => b.lock().unwrap_or_else(|e| e.into_inner()).len(),
            Self::Prioritized(b) => b.lock().unwrap_or_else(|e| e.into_inner()).len(),
        }
    }

    fn push(&mut self, transition: EnvTransition) {
        match self {
            Self::Uniform(b) => b.lock().unwrap_or_else(|e| e.into_inner()).push(transition),
            Self::Prioritized(b) => b.lock().unwrap_or_else(|e| e.into_inner()).push(transition),
        }
    }

    fn sample(&mut self, batch_size: usize) -> FrameworkResult<ReplayBatch> {
        match self {
            Self::Uniform(b) => b
                .lock()
                .map_err(|_| FrameworkError::ExternalServiceError("replay lock poisoned".into()))?
                .sample(batch_size),
            Self::Prioritized(b) => b
                .lock()
                .map_err(|_| FrameworkError::ExternalServiceError("replay lock poisoned".into()))?
                .sample(batch_size),
        }
    }

    fn update_priorities(&mut self, indices: &[usize], td_errors: &[f32]) -> FrameworkResult<()> {
        match self {
            Self::Uniform(b) => b
                .lock()
                .map_err(|_| FrameworkError::ExternalServiceError("replay lock poisoned".into()))?
                .update_priorities(indices, td_errors),
            Self::Prioritized(b) => b
                .lock()
                .map_err(|_| FrameworkError::ExternalServiceError("replay lock poisoned".into()))?
                .update_priorities(indices, td_errors),
        }
    }
}

pub(super) fn resolve_replay_buffer(
    replay_buffer: Option<&Bound<'_, PyAny>>,
    capacity: usize,
    use_prioritized: bool,
    per_alpha: f64,
    per_beta: f64,
    seed: u64,
) -> PyResult<DynReplayBuffer> {
    if let Some(obj) = replay_buffer {
        if !obj.is_none() {
            if let Ok(u) = obj.extract::<PyRef<'_, PyUniformReplayBuffer>>() {
                return Ok(DynReplayBuffer::Uniform(Arc::clone(&u.inner)));
            }
            if let Ok(p) = obj.extract::<PyRef<'_, PyPrioritizedReplayBuffer>>() {
                return Ok(DynReplayBuffer::Prioritized(Arc::clone(&p.inner)));
            }
            return Err(PyTypeError::new_err(
                "replay_buffer must be UniformReplayBuffer, PrioritizedReplayBuffer, or None",
            ));
        }
    }
    if use_prioritized {
        let buf = PrioritizedReplayBuffer::new(capacity, per_alpha, per_beta, seed)
            .map_err(fw_err_to_py)?;
        Ok(DynReplayBuffer::Prioritized(Arc::new(Mutex::new(buf))))
    } else {
        let buf = UniformReplayBuffer::new(capacity, seed).map_err(fw_err_to_py)?;
        Ok(DynReplayBuffer::Uniform(Arc::new(Mutex::new(buf))))
    }
}
