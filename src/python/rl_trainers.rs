//! Live callback-bridged PyO3 bindings for ALL 20 real Rust RL trainers in `synop_framework::rl`:
//!
//! 1. LLM / Alignment / Reward (6): `GrpoTrainer`, `PpoTrainer`, `DpoTrainer`, `SftTrainer`, `OpdTrainer`, `RewardTrainer`
//! 2. Control & World Model RL (4): `EnvPpoTrainer`, `SacTrainer`, `DqnTrainer`, `DreamerTrainer`
//! 3. Diffusion / Flow / Video RL (5): `FlowGrpoTrainer`, `DiffusionDpoTrainer`, `ReflTrainer`, `VideoGrpoTrainer`, `SelfForcingVideoTrainer`
//! 4. Audio LM & Distillation RL (5): `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`, `DmdTrainer`, `ScmTrainer`
//!
//! Every class instantiates and steps the real Rust trainer struct in `synop_framework::rl` via
//! live Python callback bridges (`Py<PyAny>` invoked under `Python::with_gil`) with zero mocks or stubs.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyTuple};

use synop_framework::rl::{
    Action, ActionSpace, ActorCriticAction, ActorCriticEval, AlignmentSpan, AudioLmDpoConfig,
    AudioLmDpoTrainer, AudioLmGrpoConfig, AudioLmGrpoTrainer, AudioLmOpdConfig, AudioLmOpdMode,
    AudioLmOpdTrainer, AudioLmRollout, CachedRefPolicy, ControlActorCritic, DenoisingTrajectory,
    DifferentiableReward, DiffusionDpoConfig, DiffusionDpoTrainer, DmdBatchItem, DmdConfig,
    DmdTrainer, DpoConfig, DpoLossKind, DpoTrainer, DqnAgentBackend, DqnConfig, DqnTrainer,
    DreamerConfig, DreamerTrainer, Env, EnvPpoConfig, EnvPpoTrainer, EnvStep, EnvTransition,
    FlowGrpoConfig, FlowGrpoTrainer, GeneratorBackend, GrpoAdvantageKind, GrpoConfig, GrpoTrainer,
    KlEstimator, KtoSample, ObservationSpace, OpdConfig, OpdDivergenceKind, OpdTrainer,
    PolicyBackend, PpoConfig, PpoTrainer, PreferenceAlgorithm, PreferencePair,
    PrioritizedReplayBuffer, ReferencePolicy, ReflConfig, ReflTrainer, ReplayBatch, ReplayBuffer,
    RewardConfig, RewardFn, RewardOutcome, RewardTrainer, RolloutBackend, RolloutPrompt,
    RolloutSample, SacActorSample, SacAgentBackend, SacConfig, SacTrainer, SamplePayload,
    ScmBatchItem, ScmConfig, ScmTrainer, ScoreCriticBackend, SelfForcingConfig,
    SelfForcingVideoItem, SelfForcingVideoTrainer, SftConfig, SftSample, SftTrainer, SyncVecEnv,
    TeacherPolicy, TokenRollout, UniformReplayBuffer, VideoGrpoConfig, VideoGrpoTrainer,
    VideoTrajectory, WeightSyncPort, WeightSyncReceipt, WorldImaginationRollout, WorldModelBackend,
    WorldModelUpdateStats,
};
use synop_framework::{FrameworkError, FrameworkResult, MetricMap, StepSummary, TrainConfig};

use super::rl::{PyPrioritizedReplayBuffer, PyUniformReplayBuffer};

// ============================================================================
// Error Mapping & Config / Summary Helpers
// ============================================================================

fn py_err_to_framework(py: Python<'_>, err: PyErr, ctx: &str) -> FrameworkError {
    let kind = if err.is_instance_of::<PyValueError>(py) {
        "ValueError"
    } else if err.is_instance_of::<PyTypeError>(py) {
        "TypeError"
    } else {
        "RuntimeError"
    };
    FrameworkError::ExternalServiceError(format!("{kind} in {ctx}: {err}"))
}

fn fw_err_to_py(e: FrameworkError) -> PyErr {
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

fn step_summary_to_py<'py>(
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

fn make_train_config(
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

fn parse_kl_kind(kind: &str) -> PyResult<KlEstimator> {
    match kind.to_ascii_lowercase().as_str() {
        "k1" => Ok(KlEstimator::K1),
        "k2" => Ok(KlEstimator::K2),
        "k3" => Ok(KlEstimator::K3),
        other => Err(PyValueError::new_err(format!(
            "unknown kl_kind '{other}' (expected 'k1', 'k2', or 'k3')"
        ))),
    }
}

fn parse_advantage_kind(kind: &str) -> PyResult<GrpoAdvantageKind> {
    match kind.to_ascii_lowercase().as_str() {
        "standard" | "standard_grpo" | "grpo" => Ok(GrpoAdvantageKind::StandardGrpo),
        "dr_grpo" | "drgrpo" => Ok(GrpoAdvantageKind::DrGrpo),
        "rloo" => Ok(GrpoAdvantageKind::Rloo),
        other => Err(PyValueError::new_err(format!(
            "unknown advantage_kind '{other}' (expected 'standard', 'dr_grpo', or 'rloo')"
        ))),
    }
}

fn parse_dpo_loss_kind(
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

fn parse_pref_algorithm(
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

fn parse_opd_divergence(kind: &str, jsd_beta: f64, skew_alpha: f64) -> PyResult<OpdDivergenceKind> {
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

fn parse_audio_opd_mode(mode: &str) -> PyResult<AudioLmOpdMode> {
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

fn extract_member<'py>(obj: &Bound<'py, PyAny>, name: &str) -> Option<Bound<'py, PyAny>> {
    if let Ok(d) = obj.downcast::<PyDict>() {
        d.get_item(name).ok().flatten()
    } else {
        obj.getattr(name).ok()
    }
}

fn require_callable_member<'py>(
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

fn optional_callable_member(obj: &Bound<'_, PyAny>, name: &str) -> Option<Py<PyAny>> {
    let m = extract_member(obj, name)?;
    if m.is_none() || !m.is_callable() {
        return None;
    }
    Some(m.unbind())
}

/// Inspects the maximum number of positional arguments a Python callable accepts.
/// Returns `None` if it accepts `*args` or inspection fails.
fn callable_max_positional_args(py: Python<'_>, func: &Bound<'_, PyAny>) -> Option<usize> {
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

fn read_weight_gen(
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
// Python <-> Rust Data Conversions (Prompts, Rollouts, Transitions, Batches)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DefaultPayloadKind {
    Tokens,
    Denoising,
    Video,
    AudioLm,
}

fn dict_get<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v)),
        _ => Ok(None),
    }
}

fn action_to_py<'py>(py: Python<'py>, action: &Action) -> PyResult<Bound<'py, PyAny>> {
    match action {
        Action::Discrete(idx) => Ok((*idx).into_pyobject(py)?.into_any()),
        Action::Continuous(vals) => Ok(vals.clone().into_pyobject(py)?.into_any()),
        Action::Tokens(ids) => Ok(ids.clone().into_pyobject(py)?.into_any()),
    }
}

fn py_to_action(obj: &Bound<'_, PyAny>, force_discrete: bool) -> PyResult<Action> {
    if force_discrete {
        if !obj.is_instance_of::<PyBool>() {
            if let Ok(idx) = obj.extract::<usize>() {
                return Ok(Action::Discrete(idx));
            }
            if let Ok(f) = obj.extract::<f32>() {
                return Ok(Action::Discrete(f.max(0.0) as usize));
            }
        }
        return Err(PyTypeError::new_err(
            "expected integer discrete action index",
        ));
    }
    if !obj.is_instance_of::<PyBool>() {
        if let Ok(idx) = obj.extract::<usize>() {
            return Ok(Action::Discrete(idx));
        }
    }
    let v: Vec<f32> = obj.extract()?;
    Ok(Action::Continuous(v))
}

fn env_transition_to_py<'py>(py: Python<'py>, tr: &EnvTransition) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("obs", tr.obs.clone())?;
    d.set_item("action", action_to_py(py, &tr.action)?)?;
    d.set_item("reward", tr.reward)?;
    d.set_item("next_obs", tr.next_obs.clone())?;
    d.set_item("terminated", tr.terminated)?;
    d.set_item("truncated", tr.truncated)?;
    d.set_item("log_prob", tr.log_prob)?;
    d.set_item("value", tr.value)?;
    Ok(d)
}

fn env_transitions_to_py<'py>(
    py: Python<'py>,
    transitions: &[EnvTransition],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for tr in transitions {
        list.append(env_transition_to_py(py, tr)?)?;
    }
    Ok(list)
}

fn prompt_to_py<'py>(py: Python<'py>, p: &RolloutPrompt) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("prompt_id", p.prompt_id)?;
    d.set_item("token_ids", p.token_ids.clone())?;
    d.set_item("conditioning", p.conditioning.clone())?;
    d.set_item("text", p.text.clone())?;
    d.set_item("ground_truth", p.ground_truth.clone())?;
    let meta = PyDict::new(py);
    for (k, v) in &p.metadata {
        meta.set_item(k, v)?;
    }
    d.set_item("metadata", meta)?;
    Ok(d)
}

fn parse_prompts(
    prompts: &Bound<'_, PyAny>,
    default_conditioning: bool,
) -> PyResult<Vec<RolloutPrompt>> {
    let mut out = Vec::new();
    for (idx, item) in prompts.try_iter()?.enumerate() {
        let item = item?;
        if let Ok(d) = item.downcast::<PyDict>() {
            let prompt_id: u64 = dict_get(d, "prompt_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(idx as u64);
            let token_ids: Vec<u32> = dict_get(d, "token_ids")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let conditioning: Vec<f32> = dict_get(d, "conditioning")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let text: Option<String> = dict_get(d, "text")?.map(|v| v.extract()).transpose()?;
            let ground_truth: Option<String> = dict_get(d, "ground_truth")?
                .map(|v| v.extract())
                .transpose()?;
            let metadata: BTreeMap<String, String> = dict_get(d, "metadata")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            out.push(RolloutPrompt {
                prompt_id,
                text,
                token_ids,
                conditioning,
                ground_truth,
                metadata,
            });
        } else if let Ok(s) = item.extract::<String>() {
            out.push(RolloutPrompt {
                prompt_id: idx as u64,
                text: Some(s),
                token_ids: Vec::new(),
                conditioning: Vec::new(),
                ground_truth: None,
                metadata: BTreeMap::new(),
            });
        } else if default_conditioning {
            let cond: Vec<f32> = item.extract()?;
            out.push(RolloutPrompt::from_conditioning(idx as u64, cond));
        } else {
            let ids: Vec<u32> = item.extract()?;
            out.push(RolloutPrompt::from_tokens(idx as u64, ids));
        }
    }
    Ok(out)
}

fn parse_token_rollout(d: &Bound<'_, PyDict>) -> PyResult<TokenRollout> {
    let prompt_ids: Vec<u32> = dict_get(d, "prompt_ids")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let response_ids: Vec<u32> = dict_get(d, "response_ids")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let old_log_probs: Vec<f32> = match dict_get(d, "old_log_probs")? {
        Some(v) => v.extract()?,
        None => vec![0.0; response_ids.len()],
    };
    let ref_log_probs: Option<Vec<f32>> = dict_get(d, "ref_log_probs")?
        .map(|v| v.extract())
        .transpose()?;
    let values: Option<Vec<f32>> = dict_get(d, "values")?.map(|v| v.extract()).transpose()?;
    let finish_reason: String = dict_get(d, "finish_reason")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_else(|| "stop".to_owned());
    Ok(TokenRollout {
        prompt_ids,
        response_ids,
        old_log_probs,
        ref_log_probs,
        values,
        finish_reason,
    })
}

fn parse_denoising_trajectory(d: &Bound<'_, PyDict>) -> PyResult<DenoisingTrajectory> {
    let timesteps: Vec<f32> = dict_get(d, "timesteps")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let step_log_probs: Vec<f32> = dict_get(d, "step_log_probs")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let step_ref_log_probs: Option<Vec<f32>> = dict_get(d, "step_ref_log_probs")?
        .map(|v| v.extract())
        .transpose()?;
    let step_weights: Option<Vec<f32>> = dict_get(d, "step_weights")?
        .map(|v| v.extract())
        .transpose()?;
    let pred_velocity_or_eps: Vec<f32> = dict_get(d, "pred_velocity_or_eps")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let ref_velocity_or_eps: Option<Vec<f32>> = dict_get(d, "ref_velocity_or_eps")?
        .map(|v| v.extract())
        .transpose()?;
    let target_velocity_or_eps: Vec<f32> = dict_get(d, "target_velocity_or_eps")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let final_sample: Vec<f32> = dict_get(d, "final_sample")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let prompt_embedding: Vec<f32> = dict_get(d, "prompt_embedding")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let latent_shape: [usize; 5] = match dict_get(d, "latent_shape")? {
        Some(v) => {
            let vec: Vec<usize> = v.extract()?;
            if vec.len() != 5 {
                return Err(PyValueError::new_err(format!(
                    "latent_shape must have 5 elements [B, T, C, H, W], got {}",
                    vec.len()
                )));
            }
            [vec[0], vec[1], vec[2], vec[3], vec[4]]
        }
        None => [1, 1, 1, 1, final_sample.len().max(1)],
    };
    Ok(DenoisingTrajectory {
        latent_shape,
        timesteps,
        step_log_probs,
        step_ref_log_probs,
        step_weights,
        pred_velocity_or_eps,
        ref_velocity_or_eps,
        target_velocity_or_eps,
        final_sample,
        prompt_embedding,
    })
}

fn parse_video_trajectory(d: &Bound<'_, PyDict>) -> PyResult<VideoTrajectory> {
    let frame_latents: Vec<Vec<f32>> = dict_get(d, "frame_latents")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let num_frames = frame_latents.len().max(1);
    let latent_dim = frame_latents.first().map_or(1, Vec::len).max(1);
    let latent_shape: [usize; 5] = match dict_get(d, "latent_shape")? {
        Some(v) => {
            let vec: Vec<usize> = v.extract()?;
            if vec.len() != 5 {
                return Err(PyValueError::new_err(format!(
                    "latent_shape must have 5 elements, got {}",
                    vec.len()
                )));
            }
            [vec[0], vec[1], vec[2], vec[3], vec[4]]
        }
        None => [1, num_frames, 1, 1, latent_dim],
    };
    let per_frame_timesteps: Vec<f32> = dict_get(d, "per_frame_timesteps")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_else(|| vec![0.5; latent_shape[1]]);
    let chunk_boundaries: Vec<usize> = dict_get(d, "chunk_boundaries")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_else(|| vec![0, latent_shape[1]]);
    let chunk_log_probs: Vec<f32> = dict_get(d, "chunk_log_probs")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let chunk_ref_log_probs: Option<Vec<f32>> = dict_get(d, "chunk_ref_log_probs")?
        .map(|v| v.extract())
        .transpose()?;
    let motion_magnitudes: Vec<f32> = dict_get(d, "motion_magnitudes")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let conditioning: Vec<f32> = dict_get(d, "conditioning")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let fps: f32 = dict_get(d, "fps")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(24.0);
    Ok(VideoTrajectory {
        latent_shape,
        per_frame_timesteps,
        chunk_boundaries,
        chunk_log_probs,
        chunk_ref_log_probs,
        frame_latents,
        motion_magnitudes,
        conditioning,
        fps,
    })
}

fn parse_alignment_spans(obj: &Bound<'_, PyAny>) -> PyResult<Vec<AlignmentSpan>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        if let Ok(d) = item.downcast::<PyDict>() {
            let text_start: usize = dict_get(d, "text_start")?
                .ok_or_else(|| PyValueError::new_err("alignment span missing text_start"))?
                .extract()?;
            let text_end: usize = dict_get(d, "text_end")?
                .ok_or_else(|| PyValueError::new_err("alignment span missing text_end"))?
                .extract()?;
            let audio_frame_start: usize = dict_get(d, "audio_frame_start")?
                .ok_or_else(|| PyValueError::new_err("alignment span missing audio_frame_start"))?
                .extract()?;
            let audio_frame_end: usize = dict_get(d, "audio_frame_end")?
                .ok_or_else(|| PyValueError::new_err("alignment span missing audio_frame_end"))?
                .extract()?;
            out.push(AlignmentSpan {
                text_start,
                text_end,
                audio_frame_start,
                audio_frame_end,
            });
        } else {
            let (ts, te, afs, afe): (usize, usize, usize, usize) = item.extract()?;
            out.push(AlignmentSpan {
                text_start: ts,
                text_end: te,
                audio_frame_start: afs,
                audio_frame_end: afe,
            });
        }
    }
    Ok(out)
}

fn parse_audio_lm_rollout(d: &Bound<'_, PyDict>) -> PyResult<AudioLmRollout> {
    let text_ids: Vec<u32> = dict_get(d, "text_ids")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let text_old_log_probs: Vec<f32> = match dict_get(d, "text_old_log_probs")? {
        Some(v) => v.extract()?,
        None => vec![0.0; text_ids.len()],
    };
    let text_ref_log_probs: Option<Vec<f32>> = dict_get(d, "text_ref_log_probs")?
        .map(|v| v.extract())
        .transpose()?;
    let codebook_tokens: Vec<Vec<u32>> = dict_get(d, "codebook_tokens")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let codebook_old_log_probs: Vec<Vec<f32>> = match dict_get(d, "codebook_old_log_probs")? {
        Some(v) => v.extract()?,
        None => codebook_tokens
            .iter()
            .map(|cb| vec![0.0; cb.len()])
            .collect(),
    };
    let codebook_ref_log_probs: Option<Vec<Vec<f32>>> = dict_get(d, "codebook_ref_log_probs")?
        .map(|v| v.extract())
        .transpose()?;
    let alignment_spans: Vec<AlignmentSpan> = match dict_get(d, "alignment_spans")? {
        Some(v) => parse_alignment_spans(&v)?,
        None => Vec::new(),
    };
    let sample_rate_hz: u32 = dict_get(d, "sample_rate_hz")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(24_000);
    let frame_rate_hz: f32 = dict_get(d, "frame_rate_hz")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(12.5);
    let transcript: Option<String> = dict_get(d, "transcript")?
        .map(|v| v.extract())
        .transpose()?;
    let speaker_embedding: Vec<f32> = dict_get(d, "speaker_embedding")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    Ok(AudioLmRollout {
        text_ids,
        text_old_log_probs,
        text_ref_log_probs,
        codebook_tokens,
        codebook_old_log_probs,
        codebook_ref_log_probs,
        alignment_spans,
        sample_rate_hz,
        frame_rate_hz,
        transcript,
        speaker_embedding,
    })
}

fn denoising_trajectory_to_py<'py>(
    py: Python<'py>,
    den: &DenoisingTrajectory,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("latent_shape", den.latent_shape.to_vec())?;
    d.set_item("timesteps", den.timesteps.clone())?;
    d.set_item("step_log_probs", den.step_log_probs.clone())?;
    d.set_item("step_ref_log_probs", den.step_ref_log_probs.clone())?;
    d.set_item("step_weights", den.step_weights.clone())?;
    d.set_item("pred_velocity_or_eps", den.pred_velocity_or_eps.clone())?;
    d.set_item("ref_velocity_or_eps", den.ref_velocity_or_eps.clone())?;
    d.set_item("target_velocity_or_eps", den.target_velocity_or_eps.clone())?;
    d.set_item("final_sample", den.final_sample.clone())?;
    d.set_item("prompt_embedding", den.prompt_embedding.clone())?;
    Ok(d)
}

fn rollout_sample_to_py<'py>(py: Python<'py>, s: &RolloutSample) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("sample_id", s.sample_id)?;
    d.set_item("group_id", s.group_id)?;
    let meta = PyDict::new(py);
    for (k, v) in &s.metadata {
        meta.set_item(k, v)?;
    }
    d.set_item("metadata", meta)?;

    match &s.payload {
        SamplePayload::Tokens(tok) => {
            d.set_item("kind", "tokens")?;
            d.set_item("prompt_ids", tok.prompt_ids.clone())?;
            d.set_item("response_ids", tok.response_ids.clone())?;
            d.set_item("old_log_probs", tok.old_log_probs.clone())?;
            d.set_item("ref_log_probs", tok.ref_log_probs.clone())?;
            d.set_item("values", tok.values.clone())?;
            d.set_item("finish_reason", tok.finish_reason.clone())?;
        }
        SamplePayload::Denoising(den) => {
            d.set_item("kind", "denoising")?;
            d.set_item("latent_shape", den.latent_shape.to_vec())?;
            d.set_item("timesteps", den.timesteps.clone())?;
            d.set_item("step_log_probs", den.step_log_probs.clone())?;
            d.set_item("step_ref_log_probs", den.step_ref_log_probs.clone())?;
            d.set_item("step_weights", den.step_weights.clone())?;
            d.set_item("pred_velocity_or_eps", den.pred_velocity_or_eps.clone())?;
            d.set_item("ref_velocity_or_eps", den.ref_velocity_or_eps.clone())?;
            d.set_item("target_velocity_or_eps", den.target_velocity_or_eps.clone())?;
            d.set_item("final_sample", den.final_sample.clone())?;
            d.set_item("prompt_embedding", den.prompt_embedding.clone())?;
        }
        SamplePayload::Video(vid) => {
            d.set_item("kind", "video")?;
            d.set_item("latent_shape", vid.latent_shape.to_vec())?;
            d.set_item("per_frame_timesteps", vid.per_frame_timesteps.clone())?;
            d.set_item("chunk_boundaries", vid.chunk_boundaries.clone())?;
            d.set_item("chunk_log_probs", vid.chunk_log_probs.clone())?;
            d.set_item("chunk_ref_log_probs", vid.chunk_ref_log_probs.clone())?;
            d.set_item("frame_latents", vid.frame_latents.clone())?;
            d.set_item("motion_magnitudes", vid.motion_magnitudes.clone())?;
            d.set_item("conditioning", vid.conditioning.clone())?;
            d.set_item("fps", vid.fps)?;
        }
        SamplePayload::AudioLm(aud) => {
            d.set_item("kind", "audio_lm")?;
            d.set_item("text_ids", aud.text_ids.clone())?;
            d.set_item("text_old_log_probs", aud.text_old_log_probs.clone())?;
            d.set_item("text_ref_log_probs", aud.text_ref_log_probs.clone())?;
            d.set_item("codebook_tokens", aud.codebook_tokens.clone())?;
            d.set_item(
                "codebook_old_log_probs",
                aud.codebook_old_log_probs.clone(),
            )?;
            d.set_item(
                "codebook_ref_log_probs",
                aud.codebook_ref_log_probs.clone(),
            )?;
            let spans: Vec<(usize, usize, usize, usize)> = aud
                .alignment_spans
                .iter()
                .map(|sp| {
                    (
                        sp.text_start,
                        sp.text_end,
                        sp.audio_frame_start,
                        sp.audio_frame_end,
                    )
                })
                .collect();
            d.set_item("alignment_spans", spans)?;
            d.set_item("sample_rate_hz", aud.sample_rate_hz)?;
            d.set_item("frame_rate_hz", aud.frame_rate_hz)?;
            d.set_item("transcript", aud.transcript.clone())?;
            d.set_item("speaker_embedding", aud.speaker_embedding.clone())?;
        }
        SamplePayload::Control(tr) => {
            d.set_item("kind", "control")?;
            d.set_item("obs", tr.obs.clone())?;
            d.set_item("action", action_to_py(py, &tr.action)?)?;
            d.set_item("reward", tr.reward)?;
            d.set_item("next_obs", tr.next_obs.clone())?;
            d.set_item("terminated", tr.terminated)?;
            d.set_item("truncated", tr.truncated)?;
            d.set_item("log_prob", tr.log_prob)?;
            d.set_item("value", tr.value)?;
        }
        SamplePayload::WorldImagination(w) => {
            d.set_item("kind", "world_imagination")?;
            d.set_item("latent_states", w.latent_states.clone())?;
            let acts = PyList::empty(py);
            for a in &w.actions {
                acts.append(action_to_py(py, a)?)?;
            }
            d.set_item("actions", acts)?;
            d.set_item("predicted_rewards", w.predicted_rewards.clone())?;
            d.set_item("predicted_continues", w.predicted_continues.clone())?;
            d.set_item("values", w.values.clone())?;
            d.set_item("log_probs", w.log_probs.clone())?;
        }
    }
    Ok(d)
}

fn rollout_samples_to_py<'py>(
    py: Python<'py>,
    samples: &[RolloutSample],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for s in samples {
        list.append(rollout_sample_to_py(py, s)?)?;
    }
    Ok(list)
}

fn parse_rollout_sample(
    obj: &Bound<'_, PyAny>,
    idx: usize,
    default_kind: DefaultPayloadKind,
) -> PyResult<RolloutSample> {
    let d = obj
        .downcast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("rollout sample must be a dict"))?;
    let sample_id: u64 = dict_get(d, "sample_id")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(idx as u64);
    let group_id: u64 = dict_get(d, "group_id")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(0);
    let metadata: BTreeMap<String, String> = dict_get(d, "metadata")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();

    let kind_str: Option<String> = dict_get(d, "kind")?.map(|v| v.extract()).transpose()?;
    let payload = match kind_str.as_deref() {
        Some("tokens") => SamplePayload::Tokens(parse_token_rollout(d)?),
        Some("denoising") => SamplePayload::Denoising(parse_denoising_trajectory(d)?),
        Some("video") => SamplePayload::Video(parse_video_trajectory(d)?),
        Some("audio_lm") => SamplePayload::AudioLm(parse_audio_lm_rollout(d)?),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unknown sample payload kind '{other}'"
            )));
        }
        None => {
            // Infer from keys if possible, else use trainer's default kind.
            if d.contains("frame_latents")? || d.contains("chunk_log_probs")? {
                SamplePayload::Video(parse_video_trajectory(d)?)
            } else if d.contains("codebook_tokens")? || d.contains("codebook_old_log_probs")? {
                SamplePayload::AudioLm(parse_audio_lm_rollout(d)?)
            } else if d.contains("step_log_probs")?
                || d.contains("timesteps")?
                || d.contains("final_sample")?
            {
                SamplePayload::Denoising(parse_denoising_trajectory(d)?)
            } else {
                match default_kind {
                    DefaultPayloadKind::Tokens => SamplePayload::Tokens(parse_token_rollout(d)?),
                    DefaultPayloadKind::Denoising => {
                        SamplePayload::Denoising(parse_denoising_trajectory(d)?)
                    }
                    DefaultPayloadKind::Video => SamplePayload::Video(parse_video_trajectory(d)?),
                    DefaultPayloadKind::AudioLm => {
                        SamplePayload::AudioLm(parse_audio_lm_rollout(d)?)
                    }
                }
            }
        }
    };

    Ok(RolloutSample {
        sample_id,
        group_id,
        payload,
        metadata,
    })
}

fn world_imagination_to_py<'py>(
    py: Python<'py>,
    w: &WorldImaginationRollout,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("latent_states", w.latent_states.clone())?;
    let acts = PyList::empty(py);
    for a in &w.actions {
        acts.append(action_to_py(py, a)?)?;
    }
    d.set_item("actions", acts)?;
    d.set_item("predicted_rewards", w.predicted_rewards.clone())?;
    d.set_item("predicted_continues", w.predicted_continues.clone())?;
    d.set_item("values", w.values.clone())?;
    d.set_item("log_probs", w.log_probs.clone())?;
    Ok(d)
}

fn parse_world_imagination(
    obj: &Bound<'_, PyAny>,
    is_discrete: bool,
) -> PyResult<WorldImaginationRollout> {
    let d = obj
        .downcast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("imagination rollout must be a dict"))?;
    let latent_states: Vec<Vec<f32>> = dict_get(d, "latent_states")?
        .ok_or_else(|| PyValueError::new_err("imagination rollout missing 'latent_states'"))?
        .extract()?;
    let actions: Vec<Action> = match dict_get(d, "actions")? {
        Some(a_obj) => {
            let mut out = Vec::new();
            for item in a_obj.try_iter()? {
                out.push(py_to_action(&item?, is_discrete)?);
            }
            out
        }
        None => Vec::new(),
    };
    let predicted_rewards: Vec<f32> = match dict_get(d, "predicted_rewards")? {
        Some(v) => v.extract()?,
        None => dict_get(d, "rewards")?
            .ok_or_else(|| PyValueError::new_err("imagination rollout missing 'predicted_rewards'"))?
            .extract()?,
    };
    let predicted_continues: Vec<f32> = match dict_get(d, "predicted_continues")? {
        Some(v) => v.extract()?,
        None => match dict_get(d, "continues")? {
            Some(v) => v.extract()?,
            None => vec![1.0; predicted_rewards.len()],
        },
    };
    let values: Vec<f32> = dict_get(d, "values")?
        .ok_or_else(|| PyValueError::new_err("imagination rollout missing 'values'"))?
        .extract()?;
    let log_probs: Vec<f32> = dict_get(d, "log_probs")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_else(|| vec![0.0; predicted_rewards.len()]);
    Ok(WorldImaginationRollout {
        latent_states,
        actions,
        predicted_rewards,
        predicted_continues,
        values,
        log_probs,
    })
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

fn resolve_replay_buffer(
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

// ============================================================================
// PyO3 Trait Bridges (Live Python Callables -> Real Rust RL Traits)
// ============================================================================

struct PyPolicyBackend {
    owner: Py<PyAny>,
    compute_log_probs_fn: Py<PyAny>,
    compute_values_fn: Option<Py<PyAny>>,
    apply_step_fn: Py<PyAny>,
    apply_step_accepts_max_grad_norm: bool,
    snapshot_params_fn: Option<Py<PyAny>>,
    fallback_gen: AtomicU64,
}

impl PyPolicyBackend {
    fn from_py(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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

struct PyRolloutBackend {
    generate_fn: Py<PyAny>,
    default_kind: DefaultPayloadKind,
}

impl PyRolloutBackend {
    fn from_py(obj: &Bound<'_, PyAny>, default_kind: DefaultPayloadKind) -> PyResult<Self> {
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

struct PyRewardFn {
    name: String,
    score_fn: Py<PyAny>,
}

impl PyRewardFn {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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

fn resolve_ref_policy(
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

struct PyTeacherPolicy {
    teacher_fn: Py<PyAny>,
}

impl PyTeacherPolicy {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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

fn resolve_weight_sync(
    weight_sync: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Arc<dyn WeightSyncPort>>> {
    if let Some(obj) = weight_sync {
        if !obj.is_none() {
            return Ok(Some(Arc::new(PyWeightSyncPort::from_py(obj)?)));
        }
    }
    Ok(None)
}

struct PyDifferentiableReward {
    score_and_grad_fn: Py<PyAny>,
}

impl PyDifferentiableReward {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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

struct PyEnv {
    reset_fn: Py<PyAny>,
    reset_accepts_seed: bool,
    step_fn: Py<PyAny>,
    obs_space: ObservationSpace,
    action_space: ActionSpace,
}

impl PyEnv {
    fn from_py(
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

struct PyControlActorCritic {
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
    fn from_py(py: Python<'_>, obj: &Bound<'_, PyAny>, is_discrete: bool) -> PyResult<Self> {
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

struct PySacAgentBackend {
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
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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

struct PyDqnAgentBackend {
    owner: Py<PyAny>,
    q_values_fn: Py<PyAny>,
    target_q_values_fn: Py<PyAny>,
    update_q_network_fn: Py<PyAny>,
    sync_target_network_fn: Py<PyAny>,
    fallback_gen: AtomicU64,
}

impl PyDqnAgentBackend {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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

struct PyWorldModelBackend {
    owner: Py<PyAny>,
    update_world_model_fn: Py<PyAny>,
    imagine_rollouts_fn: Py<PyAny>,
    update_actor_critic_fn: Py<PyAny>,
    act_real_fn: Py<PyAny>,
    is_discrete: bool,
    fallback_gen: AtomicU64,
}

impl PyWorldModelBackend {
    fn from_py(obj: &Bound<'_, PyAny>, is_discrete: bool) -> PyResult<Self> {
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

struct PyGeneratorBackend {
    owner: Py<PyAny>,
    generate_fn: Py<PyAny>,
    apply_step_fn: Py<PyAny>,
    apply_accepts_max_grad_norm: bool,
    snapshot_params_fn: Option<Py<PyAny>>,
    fallback_gen: AtomicU64,
}

impl PyGeneratorBackend {
    fn from_py(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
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

struct PyScoreCriticBackend {
    predict_real_fn: Py<PyAny>,
    predict_fake_fn: Py<PyAny>,
    update_fake_fn: Py<PyAny>,
    gan_logit_fn: Option<Py<PyAny>>,
    update_gan_critic_fn: Option<Py<PyAny>>,
}

impl PyScoreCriticBackend {
    fn from_py(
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

// ============================================================================
// 16..20: Audio LM & Distillation (DMD / DMD2 / sCM) Trainers
// ============================================================================

#[pyclass(name = "AudioLmGrpoTrainer")]
pub struct PyAudioLmGrpoTrainer {
    inner: AudioLmGrpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyAudioLmGrpoTrainer {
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
        text_weight=1.0,
        codebook_weights=None,
        alignment_penalty_weight=0.05,
        min_frames_per_tok=1.0,
        max_frames_per_tok=8.0,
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
        text_weight: f64,
        codebook_weights: Option<Vec<f64>>,
        alignment_penalty_weight: f64,
        min_frames_per_tok: f64,
        max_frames_per_tok: f64,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = AudioLmGrpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            group_size,
            ppo_epochs,
            clip_low,
            clip_high,
            kl_beta,
            kl_estimator: parse_kl_kind(kl_kind)?,
            advantage_kind: parse_advantage_kind(advantage_kind)?,
            text_weight,
            codebook_weights: codebook_weights.unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            alignment_penalty_weight,
            min_frames_per_tok,
            max_frames_per_tok,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let roll = Arc::new(PyRolloutBackend::from_py(
            rollout,
            DefaultPayloadKind::AudioLm,
        )?);
        let rew = Arc::new(PyRewardFn::from_py(reward_fn)?);
        let mut trainer = AudioLmGrpoTrainer::new(cfg, pol, roll, rew).map_err(fw_err_to_py)?;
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

#[pyclass(name = "AudioLmDpoTrainer")]
pub struct PyAudioLmDpoTrainer {
    inner: AudioLmDpoTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyAudioLmDpoTrainer {
    #[new]
    #[pyo3(signature = (
        policy,
        *,
        ref_policy=None,
        use_cached_ref=false,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        beta=0.1,
        loss_kind="sigmoid",
        label_smoothing=0.0,
        simpo_gamma=0.5,
        text_weight=1.0,
        codebook_weights=None,
        length_normalize=true,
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
        loss_kind: &str,
        label_smoothing: f64,
        simpo_gamma: f64,
        text_weight: f64,
        codebook_weights: Option<Vec<f64>>,
        length_normalize: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = AudioLmDpoConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            beta,
            loss_kind: parse_dpo_loss_kind(loss_kind, label_smoothing, simpo_gamma)?,
            text_weight,
            codebook_weights: codebook_weights.unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            length_normalize,
        };
        let pol = PyPolicyBackend::from_py(py, policy)?;
        let rp = resolve_ref_policy(ref_policy, use_cached_ref)?;
        let trainer = AudioLmDpoTrainer::new(cfg, pol, rp).map_err(fw_err_to_py)?;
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
                .map_err(|_| PyTypeError::new_err("each audio preference pair must be a dict"))?;
            let prompt_id: u64 = dict_get(d, "prompt_id")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(idx as u64);
            let chosen = parse_audio_lm_rollout(
                dict_get(d, "chosen")?
                    .ok_or_else(|| PyValueError::new_err("audio pair missing 'chosen'"))?
                    .downcast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("'chosen' must be a dict"))?,
            )?;
            let rejected = parse_audio_lm_rollout(
                dict_get(d, "rejected")?
                    .ok_or_else(|| PyValueError::new_err("audio pair missing 'rejected'"))?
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

#[pyclass(name = "AudioLmOpdTrainer")]
pub struct PyAudioLmOpdTrainer {
    inner: AudioLmOpdTrainer<PyPolicyBackend>,
    step_count: usize,
}

#[pymethods]
impl PyAudioLmOpdTrainer {
    #[new]
    #[pyo3(signature = (
        student,
        rollout,
        teacher,
        *,
        acoustic_ref=None,
        use_cached_ref=false,
        weight_sync=None,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        group_size=2,
        mode="speech_to_speech",
        divergence="reverse_kl",
        jsd_beta=0.5,
        skew_alpha=0.1,
        text_weight=1.0,
        codebook_weights=None,
        acoustic_anchor_weight=0.2,
        weight_sync_every=Some(1),
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        student: &Bound<'_, PyAny>,
        rollout: &Bound<'_, PyAny>,
        teacher: &Bound<'_, PyAny>,
        acoustic_ref: Option<&Bound<'_, PyAny>>,
        use_cached_ref: bool,
        weight_sync: Option<&Bound<'_, PyAny>>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        group_size: usize,
        mode: &str,
        divergence: &str,
        jsd_beta: f64,
        skew_alpha: f64,
        text_weight: f64,
        codebook_weights: Option<Vec<f64>>,
        acoustic_anchor_weight: f64,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = AudioLmOpdConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            group_size,
            mode: parse_audio_opd_mode(mode)?,
            divergence: parse_opd_divergence(divergence, jsd_beta, skew_alpha)?,
            text_weight,
            codebook_weights: codebook_weights.unwrap_or_else(|| vec![1.0, 0.5, 0.25, 0.25]),
            acoustic_anchor_weight,
        };
        let stu = PyPolicyBackend::from_py(py, student)?;
        let roll = Arc::new(PyRolloutBackend::from_py(
            rollout,
            DefaultPayloadKind::AudioLm,
        )?);
        let tea = Arc::new(PyTeacherPolicy::from_py(teacher)?);
        let mut trainer = AudioLmOpdTrainer::new(cfg, stu, roll, tea).map_err(fw_err_to_py)?;
        if let Some(rp) = resolve_ref_policy(acoustic_ref, use_cached_ref)? {
            trainer = trainer.with_acoustic_ref(rp);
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

#[pyclass(name = "DmdTrainer")]
pub struct PyDmdTrainer {
    inner: DmdTrainer<PyGeneratorBackend, PyScoreCriticBackend>,
    step_count: usize,
}

#[pymethods]
impl PyDmdTrainer {
    #[new]
    #[pyo3(signature = (
        generator,
        score_critic,
        *,
        gan_discriminator=None,
        weight_sync=None,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        fake_score_lr=1e-4,
        fake_score_steps_per_gen_step=2,
        normalize_dmd_grad=true,
        gan_weight=0.0,
        regression_anchor_weight=0.0,
        weight_sync_every=Some(1),
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        generator: &Bound<'_, PyAny>,
        score_critic: &Bound<'_, PyAny>,
        gan_discriminator: Option<&Bound<'_, PyAny>>,
        weight_sync: Option<&Bound<'_, PyAny>>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        fake_score_lr: f64,
        fake_score_steps_per_gen_step: usize,
        normalize_dmd_grad: bool,
        gan_weight: f64,
        regression_anchor_weight: f64,
        weight_sync_every: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = DmdConfig {
            train: make_train_config(learning_rate, max_grad_norm, weight_sync_every, seed),
            fake_score_lr,
            fake_score_steps_per_gen_step,
            normalize_dmd_grad,
            gan_weight,
            regression_anchor_weight,
        };
        let gen = PyGeneratorBackend::from_py(py, generator)?;
        let critic = PyScoreCriticBackend::from_py(score_critic, gan_discriminator)?;
        let mut trainer = DmdTrainer::new(cfg, gen, critic).map_err(fw_err_to_py)?;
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
                .map_err(|_| PyTypeError::new_err("each DMD batch item must be a dict"))?;
            let noise: Vec<f32> = dict_get(d, "noise")?
                .ok_or_else(|| PyValueError::new_err("DMD item missing 'noise'"))?
                .extract()?;
            let conditioning: Vec<f32> = dict_get(d, "conditioning")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let diffusion_noise: Vec<f32> = dict_get(d, "diffusion_noise")?
                .ok_or_else(|| PyValueError::new_err("DMD item missing 'diffusion_noise'"))?
                .extract()?;
            let timestep: f32 = dict_get(d, "timestep")?
                .ok_or_else(|| PyValueError::new_err("DMD item missing 'timestep'"))?
                .extract()?;
            let real_sample: Option<Vec<f32>> = dict_get(d, "real_sample")?
                .map(|v| v.extract())
                .transpose()?;
            let ode_anchor: Option<Vec<f32>> = dict_get(d, "ode_anchor")?
                .map(|v| v.extract())
                .transpose()?;
            parsed.push(DmdBatchItem {
                noise,
                conditioning,
                diffusion_noise,
                timestep,
                real_sample,
                ode_anchor,
            });
        }
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

#[pyclass(name = "ScmTrainer")]
pub struct PyScmTrainer {
    inner: ScmTrainer<PyGeneratorBackend>,
    step_count: usize,
}

#[pymethods]
impl PyScmTrainer {
    #[new]
    #[pyo3(signature = (
        generator,
        *,
        learning_rate=1e-4,
        max_grad_norm=Some(1.0),
        huber_c=0.05,
        tangent_warmup_steps=10,
        seed=42
    ))]
    fn new(
        py: Python<'_>,
        generator: &Bound<'_, PyAny>,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
        huber_c: f64,
        tangent_warmup_steps: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = ScmConfig {
            train: make_train_config(learning_rate, max_grad_norm, None, seed),
            huber_c,
            tangent_warmup_steps,
        };
        let gen = PyGeneratorBackend::from_py(py, generator)?;
        let trainer = ScmTrainer::new(cfg, gen).map_err(fw_err_to_py)?;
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
                .map_err(|_| PyTypeError::new_err("each sCM batch item must be a dict"))?;
            let clean_sample: Vec<f32> = dict_get(d, "clean_sample")?
                .ok_or_else(|| PyValueError::new_err("sCM item missing 'clean_sample'"))?
                .extract()?;
            let noise: Vec<f32> = dict_get(d, "noise")?
                .ok_or_else(|| PyValueError::new_err("sCM item missing 'noise'"))?
                .extract()?;
            let conditioning: Vec<f32> = dict_get(d, "conditioning")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            let t_high: f32 = dict_get(d, "t_high")?
                .ok_or_else(|| PyValueError::new_err("sCM item missing 't_high'"))?
                .extract()?;
            let t_low: f32 = dict_get(d, "t_low")?
                .ok_or_else(|| PyValueError::new_err("sCM item missing 't_low'"))?
                .extract()?;
            parsed.push(ScmBatchItem {
                clean_sample,
                noise,
                conditioning,
                t_high,
                t_low,
            });
        }
        let summary = self.inner.train_step(&parsed).map_err(fw_err_to_py)?;
        self.step_count = summary.step;
        step_summary_to_py(py, &summary)
    }
}

// ============================================================================
// Registration (All 20 Real RL Trainers)
// ============================================================================

pub fn register_rl_trainers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGrpoTrainer>()?;
    m.add_class::<PyPpoTrainer>()?;
    m.add_class::<PyDpoTrainer>()?;
    m.add_class::<PySftTrainer>()?;
    m.add_class::<PyOpdTrainer>()?;
    m.add_class::<PyRewardTrainer>()?;
    m.add_class::<PyEnvPpoTrainer>()?;
    m.add_class::<PySacTrainer>()?;
    m.add_class::<PyDqnTrainer>()?;
    m.add_class::<PyDreamerTrainer>()?;
    m.add_class::<PyFlowGrpoTrainer>()?;
    m.add_class::<PyDiffusionDpoTrainer>()?;
    m.add_class::<PyReflTrainer>()?;
    m.add_class::<PyVideoGrpoTrainer>()?;
    m.add_class::<PySelfForcingVideoTrainer>()?;
    m.add_class::<PyAudioLmGrpoTrainer>()?;
    m.add_class::<PyAudioLmDpoTrainer>()?;
    m.add_class::<PyAudioLmOpdTrainer>()?;
    m.add_class::<PyDmdTrainer>()?;
    m.add_class::<PyScmTrainer>()?;
    Ok(())
}
