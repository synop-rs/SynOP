use std::collections::BTreeMap;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};

use synop_framework::rl::{Action, AlignmentSpan, AudioLmRollout, DenoisingTrajectory, EnvTransition, RolloutPrompt, RolloutSample, SamplePayload, TokenRollout, VideoTrajectory, WorldImaginationRollout};

// ============================================================================
// Python <-> Rust Data Conversions (Prompts, Rollouts, Transitions, Batches)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DefaultPayloadKind {
    Tokens,
    Denoising,
    Video,
    AudioLm,
}

pub(super) fn dict_get<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    match d.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v)),
        _ => Ok(None),
    }
}

pub(super) fn action_to_py<'py>(py: Python<'py>, action: &Action) -> PyResult<Bound<'py, PyAny>> {
    match action {
        Action::Discrete(idx) => Ok((*idx).into_pyobject(py)?.into_any()),
        Action::Continuous(vals) => Ok(vals.clone().into_pyobject(py)?.into_any()),
        Action::Tokens(ids) => Ok(ids.clone().into_pyobject(py)?.into_any()),
    }
}

pub(super) fn py_to_action(obj: &Bound<'_, PyAny>, force_discrete: bool) -> PyResult<Action> {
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

pub(super) fn env_transitions_to_py<'py>(
    py: Python<'py>,
    transitions: &[EnvTransition],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for tr in transitions {
        list.append(env_transition_to_py(py, tr)?)?;
    }
    Ok(list)
}

pub(super) fn prompt_to_py<'py>(py: Python<'py>, p: &RolloutPrompt) -> PyResult<Bound<'py, PyDict>> {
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

pub(super) fn parse_prompts(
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

pub(super) fn parse_token_rollout(d: &Bound<'_, PyDict>) -> PyResult<TokenRollout> {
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

pub(super) fn parse_denoising_trajectory(d: &Bound<'_, PyDict>) -> PyResult<DenoisingTrajectory> {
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

pub(super) fn parse_audio_lm_rollout(d: &Bound<'_, PyDict>) -> PyResult<AudioLmRollout> {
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

pub(super) fn denoising_trajectory_to_py<'py>(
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
        SamplePayload::Agentic(ag) => {
            d.set_item("kind", "agentic")?;
            d.set_item("prompt_ids", ag.prompt_ids.clone())?;
            d.set_item("response_ids", ag.response_ids.clone())?;
            d.set_item("old_log_probs", ag.old_log_probs.clone())?;
            d.set_item("ref_log_probs", ag.ref_log_probs.clone())?;
            d.set_item("values", ag.values.clone())?;
            d.set_item("loss_mask", ag.loss_mask.clone())?;
            d.set_item("turn_boundaries", ag.turn_boundaries.clone())?;
            d.set_item("turn_rewards", ag.turn_rewards.clone())?;
            d.set_item("agent_roles", ag.agent_roles.clone())?;
            d.set_item("policy_generation", ag.policy_generation)?;
            d.set_item("finish_reason", ag.finish_reason.clone())?;
        }
        SamplePayload::ActionChunk(ac) => {
            d.set_item("kind", "action_chunk")?;
            d.set_item("obs", ac.obs.clone())?;
            d.set_item("action_chunk", ac.action_chunk.clone())?;
            d.set_item("horizon", ac.horizon)?;
            d.set_item("action_dim", ac.action_dim)?;
            d.set_item("reward", ac.reward)?;
            d.set_item("next_obs", ac.next_obs.clone())?;
            d.set_item("terminated", ac.terminated)?;
            d.set_item("truncated", ac.truncated)?;
            d.set_item("log_prob", ac.log_prob)?;
            d.set_item("ref_log_prob", ac.ref_log_prob)?;
            d.set_item("value", ac.value)?;
            d.set_item("safety_violations", ac.safety_violations)?;
            d.set_item("is_imagined", ac.is_imagined)?;
        }
    }
    Ok(d)
}

pub(super) fn rollout_samples_to_py<'py>(
    py: Python<'py>,
    samples: &[RolloutSample],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for s in samples {
        list.append(rollout_sample_to_py(py, s)?)?;
    }
    Ok(list)
}

pub(super) fn parse_rollout_sample(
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

pub(super) fn world_imagination_to_py<'py>(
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

pub(super) fn parse_world_imagination(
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
