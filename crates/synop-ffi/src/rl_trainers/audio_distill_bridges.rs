use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use synop_framework::{FrameworkError, FrameworkResult};
use synop_framework::rl::{
    AudioLmRollout, FnReward, GeneratorBackend, PolicyBackend, ReferencePolicy, RewardFn,
    RewardOutcome, RolloutBackend, RolloutPrompt, RolloutSample, ScoreCriticBackend,
    TeacherPolicy,
};
use crate::firewall::SYNOP_OK;
use crate::rl::{CxxCallbackOwner, SynopRlApplyStepFn, cb_status_to_framework_err};

use super::callbacks::{
    SynopRlAudioLmRewardFn, SynopRlAudioLmRolloutFn, SynopRlAudioLmVecFn, SynopRlGanLogitFn,
    SynopRlGanUpdateFn, SynopRlGeneratorApplyStepFn, SynopRlGeneratorFn,
    SynopRlScoreCriticUpdateFn,
};
use super::diffusion_video_bridges::call_apply_step_cb;
use super::types::flatten_vecs_f32;

fn eval_audio_lm_vec_cb(
    cb: SynopRlAudioLmVecFn,
    user_data: *mut c_void,
    samples: &[RolloutSample],
    text_only: bool,
    ctx: &str,
) -> FrameworkResult<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        let aud = s.as_audio_lm().ok_or_else(|| {
            FrameworkError::InvalidConfig(format!("{ctx}: expected AudioLmRollout sample"))
        })?;
        let text_len = aud.text_ids.len();
        let num_cbs = aud.codebook_tokens.len();
        let audio_frames = aud.num_audio_frames();
        let target_len = if text_only {
            text_len
        } else {
            text_len + aud.codebook_tokens.iter().map(Vec::len).sum::<usize>()
        };
        if target_len == 0 {
            out.push(Vec::new());
            continue;
        }
        let mut cb_flat = Vec::with_capacity(num_cbs * audio_frames);
        for cb_vec in &aud.codebook_tokens {
            cb_flat.extend_from_slice(cb_vec);
        }
        let mut buf = vec![0.0f32; target_len];
        // SAFETY: All slice pointers and `buf` are valid for their lengths.
        let st = unsafe {
            cb(
                s.sample_id,
                s.group_id,
                aud.text_ids.as_ptr(),
                text_len,
                cb_flat.as_ptr(),
                num_cbs,
                audio_frames,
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

pub(super) struct CxxAudioLmPolicyBackend {
    pub(super) log_probs_fn: SynopRlAudioLmVecFn,
    pub(super) apply_step_fn: SynopRlApplyStepFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) weight_gen: u64,
}

impl PolicyBackend for CxxAudioLmPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_audio_lm_vec_cb(
            self.log_probs_fn,
            self.owner.ptr(),
            samples,
            false,
            "CxxAudioLmPolicyBackend::compute_log_probs",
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
            "CxxAudioLmPolicyBackend::apply_step",
        )
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

pub(super) struct CxxAudioLmRefPolicy {
    pub(super) ref_fn: SynopRlAudioLmVecFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
}

impl ReferencePolicy for CxxAudioLmRefPolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_audio_lm_vec_cb(
            self.ref_fn,
            self.owner.ptr(),
            samples,
            false,
            "CxxAudioLmRefPolicy::ref_log_probs",
        )
    }
}

pub(super) struct CxxAudioLmTeacherPolicy {
    pub(super) teacher_fn: SynopRlAudioLmVecFn,
    pub(super) text_only: bool,
    pub(super) owner: Arc<CxxCallbackOwner>,
}

impl TeacherPolicy for CxxAudioLmTeacherPolicy {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        eval_audio_lm_vec_cb(
            self.teacher_fn,
            self.owner.ptr(),
            samples,
            self.text_only,
            "CxxAudioLmTeacherPolicy::teacher_log_probs",
        )
    }
}

pub(super) struct CxxAudioLmRolloutBackend {
    pub(super) rollout_fn: SynopRlAudioLmRolloutFn,
    pub(super) num_codebooks: usize,
    pub(super) max_text_len: usize,
    pub(super) max_audio_frames: usize,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) next_sample_id: AtomicU64,
}

impl RolloutBackend for CxxAudioLmRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        if prompts.is_empty() || group_size == 0 {
            return Err(FrameworkError::EmptyBatch(
                "CxxAudioLmRolloutBackend::generate",
            ));
        }
        let mut samples = Vec::with_capacity(prompts.len() * group_size);
        for p in prompts {
            for g in 0..group_size {
                let mut text_ids = vec![0u32; self.max_text_len];
                let mut text_old_lps = vec![0.0f32; self.max_text_len];
                let mut text_ref_lps = vec![0.0f32; self.max_text_len];
                let mut cb_tokens_flat = vec![0u32; self.num_codebooks * self.max_audio_frames];
                let mut cb_old_lps_flat = vec![0.0f32; self.num_codebooks * self.max_audio_frames];
                let mut cb_ref_lps_flat = vec![0.0f32; self.num_codebooks * self.max_audio_frames];
                let mut out_text_len = 0usize;
                let mut out_audio_frames = 0usize;
                let mut has_ref = false;
                let mut sample_rate_hz = 24_000u32;
                let mut frame_rate_hz = 25.0f32;

                // SAFETY: All pre-allocated buffers match their capacity parameters.
                let st = unsafe {
                    (self.rollout_fn)(
                        p.prompt_id,
                        p.token_ids.as_ptr(),
                        p.token_ids.len(),
                        g,
                        self.owner.ptr(),
                        text_ids.as_mut_ptr(),
                        text_old_lps.as_mut_ptr(),
                        text_ref_lps.as_mut_ptr(),
                        self.max_text_len,
                        &mut out_text_len,
                        cb_tokens_flat.as_mut_ptr(),
                        cb_old_lps_flat.as_mut_ptr(),
                        cb_ref_lps_flat.as_mut_ptr(),
                        self.num_codebooks,
                        self.max_audio_frames,
                        &mut out_audio_frames,
                        &mut has_ref,
                        &mut sample_rate_hz,
                        &mut frame_rate_hz,
                    )
                };
                if st != SYNOP_OK {
                    return Err(cb_status_to_framework_err(
                        st,
                        "CxxAudioLmRolloutBackend::generate",
                    ));
                }
                if out_text_len > self.max_text_len || out_audio_frames > self.max_audio_frames {
                    return Err(FrameworkError::RolloutError(format!(
                        "audio_lm rollout out of bounds: text={out_text_len}/{}, frames={out_audio_frames}/{}",
                        self.max_text_len, self.max_audio_frames
                    )));
                }
                if out_text_len == 0 && out_audio_frames == 0 {
                    return Err(FrameworkError::RolloutError(
                        "audio_lm rollout produced empty text and empty audio".to_owned(),
                    ));
                }
                text_ids.truncate(out_text_len);
                text_old_lps.truncate(out_text_len);
                let text_ref_opt = if has_ref {
                    text_ref_lps.truncate(out_text_len);
                    Some(text_ref_lps)
                } else {
                    None
                };
                let mut codebook_tokens = Vec::with_capacity(self.num_codebooks);
                let mut codebook_old_log_probs = Vec::with_capacity(self.num_codebooks);
                let mut codebook_ref_vec = Vec::with_capacity(self.num_codebooks);
                for q in 0..self.num_codebooks {
                    let row_start = q * self.max_audio_frames;
                    codebook_tokens
                        .push(cb_tokens_flat[row_start..row_start + out_audio_frames].to_vec());
                    codebook_old_log_probs
                        .push(cb_old_lps_flat[row_start..row_start + out_audio_frames].to_vec());
                    if has_ref {
                        codebook_ref_vec
                            .push(cb_ref_lps_flat[row_start..row_start + out_audio_frames].to_vec());
                    }
                }
                let sid = self.next_sample_id.fetch_add(1, Ordering::Relaxed);
                samples.push(RolloutSample::audio_lm(
                    sid,
                    p.prompt_id,
                    AudioLmRollout {
                        text_ids,
                        text_old_log_probs: text_old_lps,
                        text_ref_log_probs: text_ref_opt,
                        codebook_tokens,
                        codebook_old_log_probs,
                        codebook_ref_log_probs: if has_ref { Some(codebook_ref_vec) } else { None },
                        alignment_spans: Vec::new(),
                        sample_rate_hz,
                        frame_rate_hz,
                        transcript: None,
                        speaker_embedding: Vec::new(),
                    },
                ));
            }
        }
        Ok(samples)
    }
}

pub(super) fn make_cxx_audio_lm_reward_fn(
    name: String,
    cb: SynopRlAudioLmRewardFn,
    owner: Arc<CxxCallbackOwner>,
) -> Arc<dyn RewardFn> {
    Arc::new(FnReward::new(name, move |samples: &[RolloutSample]| {
        let mut outcomes = Vec::with_capacity(samples.len());
        for s in samples {
            let aud = s.as_audio_lm().ok_or_else(|| {
                FrameworkError::RewardError(
                    "CxxAudioLmRewardFn expected AudioLmRollout".to_owned(),
                )
            })?;
            let num_cbs = aud.codebook_tokens.len();
            let frames = aud.num_audio_frames();
            let mut cb_flat = Vec::with_capacity(num_cbs * frames);
            for cb_vec in &aud.codebook_tokens {
                cb_flat.extend_from_slice(cb_vec);
            }
            let mut score = 0.0f32;
            // SAFETY: All slice pointers and `&mut score` are valid for the call.
            let st = unsafe {
                cb(
                    s.sample_id,
                    s.group_id,
                    aud.text_ids.as_ptr(),
                    aud.text_ids.len(),
                    cb_flat.as_ptr(),
                    num_cbs,
                    frames,
                    aud.sample_rate_hz,
                    aud.frame_rate_hz,
                    owner.ptr(),
                    &mut score,
                )
            };
            if st != SYNOP_OK {
                return Err(cb_status_to_framework_err(st, "CxxAudioLmRewardFn::score"));
            }
            outcomes.push(RewardOutcome::scalar(score));
        }
        Ok(outcomes)
    }))
}

pub(super) struct CxxGeneratorBackend {
    pub(super) generate_fn: SynopRlGeneratorFn,
    pub(super) apply_step_fn: SynopRlGeneratorApplyStepFn,
    pub(super) owner: Arc<CxxCallbackOwner>,
    pub(super) weight_gen: u64,
}

impl GeneratorBackend for CxxGeneratorBackend {
    fn generate(
        &self,
        noise: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let mut out = vec![0.0f32; noise.len()];
        // SAFETY: `noise`, `conditioning`, and `out` are valid for their lengths.
        let st = unsafe {
            (self.generate_fn)(
                noise.as_ptr(),
                noise.len(),
                conditioning.as_ptr(),
                conditioning.len(),
                timestep,
                self.owner.ptr(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxGeneratorBackend::generate",
            ));
        }
        Ok(out)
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
        let (noise_flat, noise_lens) = flatten_vecs_f32(noise_batch);
        let (conds_flat, cond_lens) = flatten_vecs_f32(conditioning_batch);
        let (grads_flat, grad_lens) = flatten_vecs_f32(output_grads);
        let (has_clip, clip_val) = match max_grad_norm {
            Some(v) => (true, v),
            None => (false, 0.0),
        };
        let mut grad_norm = 0.0f64;
        let mut next_gen = self.weight_gen.saturating_add(1);
        // SAFETY: All flattened vectors and out pointers are valid for the call.
        let st = unsafe {
            (self.apply_step_fn)(
                noise_flat.as_ptr(),
                noise_lens.as_ptr(),
                conds_flat.as_ptr(),
                cond_lens.as_ptr(),
                timesteps.as_ptr(),
                grads_flat.as_ptr(),
                grad_lens.as_ptr(),
                noise_batch.len(),
                learning_rate,
                has_clip,
                clip_val,
                self.owner.ptr(),
                &mut grad_norm,
                &mut next_gen,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxGeneratorBackend::apply_generator_step",
            ));
        }
        self.weight_gen = next_gen;
        Ok(grad_norm)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }
}

pub(super) struct CxxScoreCriticBackend {
    pub(super) real_score_fn: SynopRlGeneratorFn,
    pub(super) fake_score_fn: SynopRlGeneratorFn,
    pub(super) update_fake_fn: SynopRlScoreCriticUpdateFn,
    pub(super) gan_logit_fn: Option<SynopRlGanLogitFn>,
    pub(super) update_gan_fn: Option<SynopRlGanUpdateFn>,
    pub(super) owner: Arc<CxxCallbackOwner>,
}

impl ScoreCriticBackend for CxxScoreCriticBackend {
    fn predict_real_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let mut out = vec![0.0f32; noisy_x.len()];
        // SAFETY: `noisy_x`, `conditioning`, and `out` are valid for their lengths.
        let st = unsafe {
            (self.real_score_fn)(
                noisy_x.as_ptr(),
                noisy_x.len(),
                conditioning.as_ptr(),
                conditioning.len(),
                timestep,
                self.owner.ptr(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::predict_real_score",
            ));
        }
        Ok(out)
    }

    fn predict_fake_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        let mut out = vec![0.0f32; noisy_x.len()];
        // SAFETY: `noisy_x`, `conditioning`, and `out` are valid for their lengths.
        let st = unsafe {
            (self.fake_score_fn)(
                noisy_x.as_ptr(),
                noisy_x.len(),
                conditioning.as_ptr(),
                conditioning.len(),
                timestep,
                self.owner.ptr(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::predict_fake_score",
            ));
        }
        Ok(out)
    }

    fn update_fake_score(
        &mut self,
        noisy_batch: &[Vec<f32>],
        conditioning_batch: &[Vec<f32>],
        timesteps: &[f32],
        targets: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let (noisy_flat, noisy_lens) = flatten_vecs_f32(noisy_batch);
        let (conds_flat, cond_lens) = flatten_vecs_f32(conditioning_batch);
        let (targets_flat, _) = flatten_vecs_f32(targets);
        let mut grad_norm = 0.0f64;
        // SAFETY: All flattened vectors and `&mut grad_norm` are valid for the call.
        let st = unsafe {
            (self.update_fake_fn)(
                noisy_flat.as_ptr(),
                noisy_lens.as_ptr(),
                conds_flat.as_ptr(),
                cond_lens.as_ptr(),
                timesteps.as_ptr(),
                targets_flat.as_ptr(),
                noisy_batch.len(),
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::update_fake_score",
            ));
        }
        Ok(grad_norm)
    }

    fn gan_logit(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Option<f32>> {
        let Some(cb) = self.gan_logit_fn else {
            return Ok(None);
        };
        let mut logit = 0.0f32;
        // SAFETY: `noisy_x`, `conditioning`, and `&mut logit` are valid.
        let st = unsafe {
            cb(
                noisy_x.as_ptr(),
                noisy_x.len(),
                conditioning.as_ptr(),
                conditioning.len(),
                timestep,
                self.owner.ptr(),
                &mut logit,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::gan_logit",
            ));
        }
        Ok(Some(logit))
    }

    fn update_gan_critic(
        &mut self,
        real_noisy: &[Vec<f32>],
        fake_noisy: &[Vec<f32>],
        conditioning: &[Vec<f32>],
        timesteps: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let Some(cb) = self.update_gan_fn else {
            return Ok(0.0);
        };
        let (real_flat, latent_lens) = flatten_vecs_f32(real_noisy);
        let (fake_flat, _) = flatten_vecs_f32(fake_noisy);
        let (conds_flat, cond_lens) = flatten_vecs_f32(conditioning);
        let mut grad_norm = 0.0f64;
        // SAFETY: All flattened vectors and `&mut grad_norm` are valid.
        let st = unsafe {
            cb(
                real_flat.as_ptr(),
                fake_flat.as_ptr(),
                latent_lens.as_ptr(),
                conds_flat.as_ptr(),
                cond_lens.as_ptr(),
                timesteps.as_ptr(),
                real_noisy.len(),
                learning_rate,
                self.owner.ptr(),
                &mut grad_norm,
            )
        };
        if st != SYNOP_OK {
            return Err(cb_status_to_framework_err(
                st,
                "CxxScoreCriticBackend::update_gan_critic",
            ));
        }
        Ok(grad_norm)
    }
}

