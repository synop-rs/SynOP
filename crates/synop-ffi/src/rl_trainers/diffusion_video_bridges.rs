use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use synop_framework::{FrameworkError, FrameworkResult};
use synop_framework::rl::{DenoisingTrajectory, FnReward, PolicyBackend, ReferencePolicy, RewardFn, RewardOutcome, RolloutBackend, RolloutPrompt, RolloutSample, VideoTrajectory};
use synop_framework::distill::DifferentiableReward;
use crate::firewall::SYNOP_OK;
use crate::rl::{CxxCallbackOwner, SynopRlApplyStepFn, cb_status_to_framework_err};

use super::callbacks::{
    SynopRlDenoisingRewardFn, SynopRlDenoisingRolloutFn, SynopRlDenoisingVecFn,
    SynopRlDiffRewardFn, SynopRlVideoRewardFn, SynopRlVideoRolloutFn, SynopRlVideoVecFn,
};
use super::types::flatten_vecs_f32;

// ============================================================================
// Denoising / Video / AudioLM / Generator / ScoreCritic Bridges
// ============================================================================

#[derive(Clone, Copy)]
pub(super) enum DenoisingEvalMode {
    StepLogProbs,
    PredVelocity,
}

fn eval_denoising_vec_cb(
    cb: SynopRlDenoisingVecFn,
    user_data: *mut c_void,
    samples: &[RolloutSample],
    mode: DenoisingEvalMode,
    ctx: &str,
) -> FrameworkResult<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        let traj = s.as_denoising().ok_or_else(|| {
            FrameworkError::InvalidConfig(format!("{ctx}: expected DenoisingTrajectory sample"))
        })?;
        let target_len = match mode {
            DenoisingEvalMode::StepLogProbs => traj.step_log_probs.len(),
            DenoisingEvalMode::PredVelocity => traj.pred_velocity_or_eps.len(),
        };
        if target_len == 0 {
            out.push(Vec::new());
            continue;
        }
        let mut buf = vec![0.0f32; target_len];
        // SAFETY: All slice pointers and `buf` are valid for their lengths.
        let st = unsafe {
            cb(
                s.sample_id,
                s.group_id,
                traj.timesteps.as_ptr(),
                traj.timesteps.len(),
                traj.step_log_probs.as_ptr(),
                traj.final_sample.as_ptr(),
                traj.final_sample.len(),
                traj.prompt_embedding.as_ptr(),
                traj.prompt_embedding.len(),
                user_data,
                buf.as_mut_ptr(),
                target_len,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, ctx));
        }
        out.push(buf);
    }
    Ok(out)
}

pub(super) fn call_apply_step_cb(
    apply_fn: SynopRlApplyStepFn,
    user_data: *mut c_void,
    sample_grad_signals: &[Vec<f32>],
    learning_rate: f64,
    max_grad_norm: Option<f64>,
    weight_gen: &mut u64,
    ctx: &str,
) -> FrameworkResult<f64> {
    let (flat, lens) = flatten_vecs_f32(sample_grad_signals);
    let mut grad_norm = 0.0f64;
    let mut next_gen = weight_gen.saturating_add(1);
    let (has_clip, clip_val) = match max_grad_norm {
        Some(v) => (true, v),
        None => (false, 0.0),
    };
    // SAFETY: `flat`, `lens`, `grad_norm`, and `next_gen` are valid for the call.
    let st = unsafe {
        apply_fn(
            flat.as_ptr(),
            lens.as_ptr(),
            lens.len(),
            learning_rate,
            has_clip,
            clip_val,
            user_data,
            &mut grad_norm,
            &mut next_gen,
        )
    };
    if st != SYNOP_OK {
        return Err(cb_status_to_framework_err(st, ctx));
    }
    if !grad_norm.is_finite() {
        return Err(FrameworkError::NumericalError(format!(
            "{ctx} returned non-finite grad_norm {grad_norm}"
        )));
    }
    *weight_gen = next_gen;
    Ok(grad_norm)
}

pub(super) struct CxxDenoisingPolicyBackend {
    pub(super) eval_fn: SynopRlDenoisingVecFn,
    pub(super) apply_step_fn: SynopRlApplyStepFn,
    pub(super) mode: DenoisingEvalMode,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) weight_gen: u64,
}

impl PolicyBackend for CxxDenoisingPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_denoising_vec_cb(
            self.eval_fn,
            self.owner.ptr(),
            samples,
            self.mode,
            "CxxDenoisingPolicyBackend::compute_log_probs",
        )
    }

    fn apply_step(
        &mut self,
        _samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        call_apply_step_cb(
            self.apply_step_fn,
            self.owner.ptr(),
            sample_grad_signals,
            learning_rate,
            max_grad_norm,
            &mut self.weight_gen,
            "CxxDenoisingPolicyBackend::apply_step",
        )
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

pub(super) struct CxxDenoisingRefPolicy {
    pub(super) ref_fn: SynopRlDenoisingVecFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
}

impl ReferencePolicy for CxxDenoisingRefPolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_denoising_vec_cb(
            self.ref_fn,
            self.owner.ptr(),
            samples,
            DenoisingEvalMode::StepLogProbs,
            "CxxDenoisingRefPolicy::ref_log_probs",
        )
    }
}

pub(super) struct CxxDenoisingRolloutBackend {
    pub(super) rollout_fn: SynopRlDenoisingRolloutFn,
    pub(super) max_steps: usize,
    pub(super) max_sample_len: usize,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) next_sample_id: AtomicU64,
}

impl RolloutBackend for CxxDenoisingRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch(
                "CxxDenoisingRolloutBackend::generate",
            ));
        }
        let mut samples = Vec::with_capacity(prompts.len() * group_size);
        for p in prompts {
            for g in 0..group_size {
                let mut shape = [1usize, 1, 1, 1, 1];
                let mut timesteps = vec![0.0f32; self.max_steps];
                let mut step_lps = vec![0.0f32; self.max_steps];
                let mut step_ref_lps = vec![0.0f32; self.max_steps];
                let mut final_sample = vec![0.0f32; self.max_sample_len];
                let mut out_steps = 0usize;
                let mut has_ref = false;
                let mut out_sample_len = 0usize;
                // SAFETY: All pre-allocated buffers match `max_steps` / `max_sample_len` / 5.
                let st = unsafe {
                    (self.rollout_fn)(
                        p.prompt_id,
                        p.conditioning.as_ptr(),
                        p.conditioning.len(),
                        g,
                        self.owner.ptr(),
                        shape.as_mut_ptr(),
                        timesteps.as_mut_ptr(),
                        step_lps.as_mut_ptr(),
                        step_ref_lps.as_mut_ptr(),
                        self.max_steps,
                        &mut out_steps,
                        &mut has_ref,
                        final_sample.as_mut_ptr(),
                        self.max_sample_len,
                        &mut out_sample_len,
                    )
                };
                if st != SYNOP_OK {
                    return Err(cb_status_to_framework_err(
                        st,
                        "CxxDenoisingRolloutBackend::generate",
                    ));
                }
                if out_steps == 0 || out_steps > self.max_steps {
                    return Err(FrameworkError::RolloutError(format!(
                        "denoising rollout returned invalid num_steps {out_steps} (max {})",
                        self.max_steps
                    )));
                }
                if out_sample_len > self.max_sample_len {
                    return Err(FrameworkError::RolloutError(format!(
                        "denoising rollout returned invalid sample_len {out_sample_len} (max {})",
                        self.max_sample_len
                    )));
                }
                timesteps.truncate(out_steps);
                step_lps.truncate(out_steps);
                final_sample.truncate(out_sample_len);
                let ref_opt = if has_ref {
                    step_ref_lps.truncate(out_steps);
                    Some(step_ref_lps)
                } else {
                    None
                };
                let sid = self.next_sample_id.fetch_add(1, Ordering::Relaxed);
                samples.push(RolloutSample::denoising(
                    sid,
                    p.prompt_id,
                    DenoisingTrajectory {
                        latent_shape: shape,
                        timesteps,
                        step_log_probs: step_lps,
                        step_ref_log_probs: ref_opt,
                        step_weights: None,
                        pred_velocity_or_eps: Vec::new(),
                        ref_velocity_or_eps: None,
                        target_velocity_or_eps: Vec::new(),
                        final_sample,
                        prompt_embedding: p.conditioning.clone(),
                    },
                ));
            }
        }
        Ok(samples)
    }
}

pub(super) fn make_cxx_denoising_reward_fn(
    name: String,
    cb: SynopRlDenoisingRewardFn,
    owner: Arc<CxxCallbackOwner>,
) -> Arc<dyn RewardFn> {
    Arc::new(FnReward::new(name, move |samples: &[RolloutSample]| {
        let mut outcomes = Vec::with_capacity(samples.len());
        for s in samples {
            let traj = s.as_denoising().ok_or_else(|| {
                FrameworkError::RewardError(
                    "CxxDenoisingRewardFn expected DenoisingTrajectory".to_owned(),
                )
            })?;
            let mut score = 0.0f32;
            // SAFETY: Slice pointers and `&mut score` are valid for the call.
            let st = unsafe {
                cb(
                    s.sample_id,
                    s.group_id,
                    traj.final_sample.as_ptr(),
                    traj.final_sample.len(),
                    traj.prompt_embedding.as_ptr(),
                    traj.prompt_embedding.len(),
                    owner.ptr(),
                    &mut score,
                )
            };
            if st != SYNOP_OK {
                return Err(cb_status_to_framework_err(st, "CxxDenoisingRewardFn::score"));
            }
            outcomes.push(RewardOutcome::scalar(score));
        }
        Ok(outcomes)
    }))
}

pub(super) struct CxxDiffReward {
    pub(super) cb: SynopRlDiffRewardFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
}

impl DifferentiableReward for CxxDiffReward {
    fn score_and_grad(
        &self,
        traj: &DenoisingTrajectory,
        pred: &[f32],
    ) -> FrameworkResult<(f32, Vec<f32>)> {
        let mut reward = 0.0f32;
        let mut grad = vec![0.0f32; pred.len()];
        // SAFETY: All slices, `&mut reward`, and `grad` are valid for their lengths.
        let st = unsafe {
            (self.cb)(
                pred.as_ptr(),
                pred.len(),
                traj.final_sample.as_ptr(),
                traj.final_sample.len(),
                traj.prompt_embedding.as_ptr(),
                traj.prompt_embedding.len(),
                self.owner.ptr(),
                &mut reward,
                grad.as_mut_ptr(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxDiffReward::score_and_grad",
            ));
        }
        Ok((reward, grad))
    }
}

fn eval_video_vec_cb(
    cb: SynopRlVideoVecFn,
    user_data: *mut c_void,
    samples: &[RolloutSample],
    ctx: &str,
) -> FrameworkResult<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        let vid = s.as_video().ok_or_else(|| {
            FrameworkError::InvalidConfig(format!("{ctx}: expected VideoTrajectory sample"))
        })?;
        let target_len = vid.chunk_log_probs.len();
        if target_len == 0 {
            out.push(Vec::new());
            continue;
        }
        let num_frames = vid.frame_latents.len();
        let frame_dim = vid.frame_latents.first().map_or(0, Vec::len);
        let mut frames_flat = Vec::with_capacity(num_frames * frame_dim);
        for f in &vid.frame_latents {
            frames_flat.extend_from_slice(f);
        }
        let mut buf = vec![0.0f32; target_len];
        // SAFETY: All slice pointers and `buf` are valid for their lengths.
        let st = unsafe {
            cb(
                s.sample_id,
                s.group_id,
                vid.chunk_log_probs.as_ptr(),
                target_len,
                frames_flat.as_ptr(),
                num_frames,
                frame_dim,
                vid.conditioning.as_ptr(),
                vid.conditioning.len(),
                user_data,
                buf.as_mut_ptr(),
                target_len,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(st, ctx));
        }
        out.push(buf);
    }
    Ok(out)
}

pub(super) struct CxxVideoPolicyBackend {
    pub(super) log_probs_fn: SynopRlVideoVecFn,
    pub(super) apply_step_fn: SynopRlApplyStepFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) weight_gen: u64,
}

impl PolicyBackend for CxxVideoPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_video_vec_cb(
            self.log_probs_fn,
            self.owner.ptr(),
            samples,
            "CxxVideoPolicyBackend::compute_log_probs",
        )
    }

    fn apply_step(
        &mut self,
        _samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        call_apply_step_cb(
            self.apply_step_fn,
            self.owner.ptr(),
            sample_grad_signals,
            learning_rate,
            max_grad_norm,
            &mut self.weight_gen,
            "CxxVideoPolicyBackend::apply_step",
        )
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

pub(super) struct CxxVideoRefPolicy {
    pub(super) ref_fn: SynopRlVideoVecFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
}

impl ReferencePolicy for CxxVideoRefPolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_video_vec_cb(
            self.ref_fn,
            self.owner.ptr(),
            samples,
            "CxxVideoRefPolicy::ref_log_probs",
        )
    }
}

pub(super) struct CxxVideoRolloutBackend {
    pub(super) rollout_fn: SynopRlVideoRolloutFn,
    pub(super) max_chunks: usize,
    pub(super) max_frames: usize,
    pub(super) frame_latent_dim: usize,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) next_sample_id: AtomicU64,
}

impl RolloutBackend for CxxVideoRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch("CxxVideoRolloutBackend::generate"));
        }
        let mut samples = Vec::with_capacity(prompts.len() * group_size);
        for p in prompts {
            for g in 0..group_size {
                let mut shape = [1usize, 1, 1, 1, 1];
                let mut chunk_lps = vec![0.0f32; self.max_chunks];
                let mut chunk_ref_lps = vec![0.0f32; self.max_chunks];
                let mut frames_flat = vec![0.0f32; self.max_frames * self.frame_latent_dim];
                let mut out_chunks = 0usize;
                let mut has_ref = false;
                let mut out_frames = 0usize;
                let mut out_fps = 24.0f32;
                // SAFETY: All pre-allocated buffers match their respective capacities.
                let st = unsafe {
                    (self.rollout_fn)(
                        p.prompt_id,
                        p.conditioning.as_ptr(),
                        p.conditioning.len(),
                        g,
                        self.owner.ptr(),
                        shape.as_mut_ptr(),
                        chunk_lps.as_mut_ptr(),
                        chunk_ref_lps.as_mut_ptr(),
                        self.max_chunks,
                        &mut out_chunks,
                        &mut has_ref,
                        frames_flat.as_mut_ptr(),
                        self.max_frames,
                        self.frame_latent_dim,
                        &mut out_frames,
                        &mut out_fps,
                    )
                };
                if st != SYNOP_OK {
                    return Err(cb_status_to_framework_err(
                        st,
                        "CxxVideoRolloutBackend::generate",
                    ));
                }
                if out_chunks == 0 || out_chunks > self.max_chunks {
                    return Err(FrameworkError::RolloutError(format!(
                        "video rollout returned invalid num_chunks {out_chunks} (max {})",
                        self.max_chunks
                    )));
                }
                if out_frames == 0 || out_frames > self.max_frames {
                    return Err(FrameworkError::RolloutError(format!(
                        "video rollout returned invalid num_frames {out_frames} (max {})",
                        self.max_frames
                    )));
                }
                chunk_lps.truncate(out_chunks);
                let ref_opt = if has_ref {
                    chunk_ref_lps.truncate(out_chunks);
                    Some(chunk_ref_lps)
                } else {
                    None
                };
                let mut frame_latents = Vec::with_capacity(out_frames);
                for f in 0..out_frames {
                    frame_latents.push(
                        frames_flat[f * self.frame_latent_dim..(f + 1) * self.frame_latent_dim]
                            .to_vec(),
                    );
                }
                let per_frame_timesteps: Vec<f32> = (0..out_frames)
                    .map(|f| (f as f32 + 1.0) / (out_frames as f32))
                    .collect();
                let mut chunk_boundaries = Vec::with_capacity(out_chunks + 1);
                for c in 0..=out_chunks {
                    chunk_boundaries.push((c * out_frames) / out_chunks);
                }
                if shape[1] == 0 {
                    shape[1] = out_frames;
                }
                let sid = self.next_sample_id.fetch_add(1, Ordering::Relaxed);
                samples.push(RolloutSample::video(
                    sid,
                    p.prompt_id,
                    VideoTrajectory {
                        latent_shape: shape,
                        per_frame_timesteps,
                        chunk_boundaries,
                        chunk_log_probs: chunk_lps,
                        chunk_ref_log_probs: ref_opt,
                        frame_latents,
                        motion_magnitudes: Vec::new(),
                        conditioning: p.conditioning.clone(),
                        fps: out_fps,
                    },
                ));
            }
        }
        Ok(samples)
    }
}

pub(super) fn make_cxx_video_reward_fn(
    name: String,
    cb: SynopRlVideoRewardFn,
    owner: Arc<CxxCallbackOwner>,
) -> Arc<dyn RewardFn> {
    Arc::new(FnReward::new(name, move |samples: &[RolloutSample]| {
        let mut outcomes = Vec::with_capacity(samples.len());
        for s in samples {
            let vid = s.as_video().ok_or_else(|| {
                FrameworkError::RewardError("CxxVideoRewardFn expected VideoTrajectory".to_owned())
            })?;
            let num_frames = vid.frame_latents.len();
            let frame_dim = vid.frame_latents.first().map_or(0, Vec::len);
            let mut frames_flat = Vec::with_capacity(num_frames * frame_dim);
            for f in &vid.frame_latents {
                frames_flat.extend_from_slice(f);
            }
            let mut score = 0.0f32;
            // SAFETY: All slice pointers and `&mut score` are valid for the call.
            let st = unsafe {
                cb(
                    s.sample_id,
                    s.group_id,
                    frames_flat.as_ptr(),
                    num_frames,
                    frame_dim,
                    vid.conditioning.as_ptr(),
                    vid.conditioning.len(),
                    vid.fps,
                    owner.ptr(),
                    &mut score,
                )
            };
            if st != SYNOP_OK {
                return Err(cb_status_to_framework_err(st, "CxxVideoRewardFn::score"));
            }
            outcomes.push(RewardOutcome::scalar(score));
        }
        Ok(outcomes)
    }))
}

