use std::collections::BTreeMap;
use std::sync::Arc;

use napi::{JsObject, JsUnknown, NapiRaw, ValueType};
use napi::bindgen_prelude::*;

use synop_framework::{FrameworkError, FrameworkResult};
use synop_framework::rl::{
    Action, ActionSpace, DenoisingTrajectory, Env as RlEnv, EnvStep, EnvTransition,
    ObservationSpace, PolicyBackend, PrioritizedReplayBuffer, ReferencePolicy, ReplayBatch,
    ReplayBuffer, RewardFn, RewardOutcome, RolloutBackend, RolloutPrompt, RolloutSample,
    TeacherPolicy, UniformReplayBuffer,
};

use super::bridge::{
    JsCallback, action_to_f32_vec, js_unknown_to_f32_vec, js_unknown_to_step_update,
};
use super::dto::{
    AudioLmRolloutObj, AudioLmSampleViewObj, DenoisingSampleViewObj, DenoisingTrajectoryObj,
    TokenRolloutObj, TokenSampleViewObj, VideoSampleViewObj, VideoTrajectoryObj, prompt_to_obj,
};

// ============================================================================
// 4. Domain Sample View Conversion Helpers
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub(super) enum SampleDomain {
    Token,
    Denoising,
    Video,
    AudioLm,
}

fn sample_to_token_view(s: &RolloutSample) -> FrameworkResult<TokenSampleViewObj> {
    let t = s.as_tokens().ok_or_else(|| {
        FrameworkError::InvalidConfig("expected SamplePayload::Tokens".to_owned())
    })?;
    Ok(TokenSampleViewObj {
        sample_id: BigInt::from(s.sample_id),
        group_id: BigInt::from(s.group_id),
        prompt_ids: t.prompt_ids.clone(),
        response_ids: t.response_ids.clone(),
        old_log_probs: Float32Array::new(t.old_log_probs.clone()),
        ref_log_probs: t
            .ref_log_probs
            .as_ref()
            .map(|v| Float32Array::new(v.clone())),
        values: t.values.as_ref().map(|v| Float32Array::new(v.clone())),
    })
}

fn sample_to_denoising_view(s: &RolloutSample) -> FrameworkResult<DenoisingSampleViewObj> {
    let d = s.as_denoising().ok_or_else(|| {
        FrameworkError::InvalidConfig("expected SamplePayload::Denoising".to_owned())
    })?;
    Ok(denoising_to_view(s.sample_id, s.group_id, d))
}

pub(super) fn denoising_to_view(sample_id: u64, group_id: u64, d: &DenoisingTrajectory) -> DenoisingSampleViewObj {
    DenoisingSampleViewObj {
        sample_id: BigInt::from(sample_id),
        group_id: BigInt::from(group_id),
        latent_shape: d.latent_shape.iter().map(|&x| x as u32).collect(),
        timesteps: Float32Array::new(d.timesteps.clone()),
        step_log_probs: Float32Array::new(d.step_log_probs.clone()),
        pred_velocity_or_eps: Float32Array::new(d.pred_velocity_or_eps.clone()),
        target_velocity_or_eps: Float32Array::new(d.target_velocity_or_eps.clone()),
        final_sample: Float32Array::new(d.final_sample.clone()),
        prompt_embedding: Float32Array::new(d.prompt_embedding.clone()),
    }
}

fn sample_to_video_view(s: &RolloutSample) -> FrameworkResult<VideoSampleViewObj> {
    let v = s.as_video().ok_or_else(|| {
        FrameworkError::InvalidConfig("expected SamplePayload::Video".to_owned())
    })?;
    Ok(VideoSampleViewObj {
        sample_id: BigInt::from(s.sample_id),
        group_id: BigInt::from(s.group_id),
        latent_shape: v.latent_shape.iter().map(|&x| x as u32).collect(),
        chunk_log_probs: Float32Array::new(v.chunk_log_probs.clone()),
        frame_latents: v
            .frame_latents
            .iter()
            .map(|f| Float32Array::new(f.clone()))
            .collect(),
        conditioning: Float32Array::new(v.conditioning.clone()),
        fps: v.fps as f64,
    })
}

fn sample_to_audio_view(s: &RolloutSample) -> FrameworkResult<AudioLmSampleViewObj> {
    let a = s.as_audio_lm().ok_or_else(|| {
        FrameworkError::InvalidConfig("expected SamplePayload::AudioLm".to_owned())
    })?;
    Ok(AudioLmSampleViewObj {
        sample_id: BigInt::from(s.sample_id),
        group_id: BigInt::from(s.group_id),
        text_ids: a.text_ids.clone(),
        text_old_log_probs: Float32Array::new(a.text_old_log_probs.clone()),
        codebook_tokens: a.codebook_tokens.clone(),
        codebook_old_log_probs: a
            .codebook_old_log_probs
            .iter()
            .map(|c| Float32Array::new(c.clone()))
            .collect(),
        sample_rate_hz: a.sample_rate_hz,
        frame_rate_hz: a.frame_rate_hz as f64,
    })
}

fn call_sample_vec_cb(
    cb: &JsCallback,
    domain: SampleDomain,
    sample: &RolloutSample,
) -> FrameworkResult<Vec<f32>> {
    match domain {
        SampleDomain::Token => {
            let view = sample_to_token_view(sample)?;
            cb.with_fn(|raw_env, f| {
                let ret: JsUnknown = f.call1(view)?;
                js_unknown_to_f32_vec(raw_env, ret)
            })
        }
        SampleDomain::Denoising => {
            let view = sample_to_denoising_view(sample)?;
            cb.with_fn(|raw_env, f| {
                let ret: JsUnknown = f.call1(view)?;
                js_unknown_to_f32_vec(raw_env, ret)
            })
        }
        SampleDomain::Video => {
            let view = sample_to_video_view(sample)?;
            cb.with_fn(|raw_env, f| {
                let ret: JsUnknown = f.call1(view)?;
                js_unknown_to_f32_vec(raw_env, ret)
            })
        }
        SampleDomain::AudioLm => {
            let view = sample_to_audio_view(sample)?;
            cb.with_fn(|raw_env, f| {
                let ret: JsUnknown = f.call1(view)?;
                js_unknown_to_f32_vec(raw_env, ret)
            })
        }
    }
}

fn call_sample_score_cb(
    cb: &JsCallback,
    domain: SampleDomain,
    sample: &RolloutSample,
) -> FrameworkResult<f32> {
    match domain {
        SampleDomain::Token => {
            let view = sample_to_token_view(sample)?;
            cb.with_fn(|_, f| {
                let score: f64 = f.call1(view)?;
                Ok(score as f32)
            })
        }
        SampleDomain::Denoising => {
            let view = sample_to_denoising_view(sample)?;
            cb.with_fn(|_, f| {
                let score: f64 = f.call1(view)?;
                Ok(score as f32)
            })
        }
        SampleDomain::Video => {
            let view = sample_to_video_view(sample)?;
            cb.with_fn(|_, f| {
                let score: f64 = f.call1(view)?;
                Ok(score as f32)
            })
        }
        SampleDomain::AudioLm => {
            let view = sample_to_audio_view(sample)?;
            cb.with_fn(|_, f| {
                let score: f64 = f.call1(view)?;
                Ok(score as f32)
            })
        }
    }
}

// ============================================================================
// 5. Real Rust SPI Adapters Backed by Synchronous JS Callbacks
// ============================================================================

pub(super) struct JsPolicyBackend {
    pub(super) domain: SampleDomain,
    pub(super) compute_log_probs_cb: Option<Arc<JsCallback>>,
    pub(super) compute_values_cb: Option<Arc<JsCallback>>,
    pub(super) apply_step_cb: Arc<JsCallback>,
    pub(super) weight_gen: u64,
}

impl PolicyBackend for JsPolicyBackend {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let cb = self.compute_log_probs_cb.as_ref().ok_or_else(|| {
            FrameworkError::PolicyError("computeLogProbs callback was not provided".to_owned())
        })?;
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            out.push(call_sample_vec_cb(cb, self.domain, s)?);
        }
        Ok(out)
    }

    fn compute_values(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let Some(cb) = &self.compute_values_cb else {
            return Ok(samples.iter().map(|_| Vec::new()).collect());
        };
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            out.push(call_sample_vec_cb(cb, self.domain, s)?);
        }
        Ok(out)
    }

    fn apply_step(
        &mut self,
        samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let grads: Vec<Float32Array> = sample_grad_signals
            .iter()
            .map(|g| Float32Array::new(g.clone()))
            .collect();
        let prev_gen = self.weight_gen;
        let (gn, next_gen) = match self.domain {
            SampleDomain::Token => {
                let views: Vec<TokenSampleViewObj> = samples
                    .iter()
                    .map(sample_to_token_view)
                    .collect::<FrameworkResult<_>>()?;
                self.apply_step_cb.with_fn(|raw_env, f| {
                    let ret: JsUnknown = f.call4(views, grads, learning_rate, max_grad_norm)?;
                    js_unknown_to_step_update(raw_env, ret, prev_gen)
                })?
            }
            SampleDomain::Denoising => {
                let views: Vec<DenoisingSampleViewObj> = samples
                    .iter()
                    .map(sample_to_denoising_view)
                    .collect::<FrameworkResult<_>>()?;
                self.apply_step_cb.with_fn(|raw_env, f| {
                    let ret: JsUnknown = f.call4(views, grads, learning_rate, max_grad_norm)?;
                    js_unknown_to_step_update(raw_env, ret, prev_gen)
                })?
            }
            SampleDomain::Video => {
                let views: Vec<VideoSampleViewObj> = samples
                    .iter()
                    .map(sample_to_video_view)
                    .collect::<FrameworkResult<_>>()?;
                self.apply_step_cb.with_fn(|raw_env, f| {
                    let ret: JsUnknown = f.call4(views, grads, learning_rate, max_grad_norm)?;
                    js_unknown_to_step_update(raw_env, ret, prev_gen)
                })?
            }
            SampleDomain::AudioLm => {
                let views: Vec<AudioLmSampleViewObj> = samples
                    .iter()
                    .map(sample_to_audio_view)
                    .collect::<FrameworkResult<_>>()?;
                self.apply_step_cb.with_fn(|raw_env, f| {
                    let ret: JsUnknown = f.call4(views, grads, learning_rate, max_grad_norm)?;
                    js_unknown_to_step_update(raw_env, ret, prev_gen)
                })?
            }
        };
        self.weight_gen = next_gen;
        Ok(gn)
    }

    fn weight_generation(&self) -> u64 {
        self.weight_gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

pub(super) struct JsReferencePolicy {
    pub(super) domain: SampleDomain,
    pub(super) cb: Arc<JsCallback>,
}

impl ReferencePolicy for JsReferencePolicy {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            out.push(call_sample_vec_cb(&self.cb, self.domain, s)?);
        }
        Ok(out)
    }
}

pub(super) struct JsTeacherPolicy {
    pub(super) domain: SampleDomain,
    pub(super) cb: Arc<JsCallback>,
}

impl TeacherPolicy for JsTeacherPolicy {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            out.push(call_sample_vec_cb(&self.cb, self.domain, s)?);
        }
        Ok(out)
    }
}

pub(super) struct JsRewardFn {
    pub(super) domain: SampleDomain,
    pub(super) cb: Arc<JsCallback>,
}

impl RewardFn for JsRewardFn {
    fn name(&self) -> &str {
        "js_reward"
    }

    fn score(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> {
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            let score = call_sample_score_cb(&self.cb, self.domain, s)?;
            out.push(RewardOutcome::scalar(score));
        }
        Ok(out)
    }
}

pub(super) struct JsRolloutBackend {
    pub(super) domain: SampleDomain,
    pub(super) cb: Arc<JsCallback>,
}

impl RolloutBackend for JsRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        let mut out = Vec::with_capacity(prompts.len() * group_size);
        let mut next_id = 0u64;
        for prompt in prompts {
            for member_idx in 0..group_size {
                let p_obj = prompt_to_obj(prompt);
                let sample = match self.domain {
                    SampleDomain::Token => {
                        let tok: TokenRolloutObj = self.cb.with_fn(|_, f| {
                            f.call2(p_obj, member_idx as u32)
                        })?;
                        RolloutSample::tokens(next_id, prompt.prompt_id, tok.into_rust())
                    }
                    SampleDomain::Denoising => {
                        let traj: DenoisingTrajectoryObj = self.cb.with_fn(|_, f| {
                            f.call2(p_obj, member_idx as u32)
                        })?;
                        RolloutSample::denoising(next_id, prompt.prompt_id, traj.into_rust())
                    }
                    SampleDomain::Video => {
                        let vid: VideoTrajectoryObj = self.cb.with_fn(|_, f| {
                            f.call2(p_obj, member_idx as u32)
                        })?;
                        RolloutSample::video(next_id, prompt.prompt_id, vid.into_rust())
                    }
                    SampleDomain::AudioLm => {
                        let aud: AudioLmRolloutObj = self.cb.with_fn(|_, f| {
                            f.call2(p_obj, member_idx as u32)
                        })?;
                        RolloutSample::audio_lm(next_id, prompt.prompt_id, aud.into_rust())
                    }
                };
                next_id += 1;
                out.push(sample);
            }
        }
        Ok(out)
    }
}

// --- Replay Buffer Enum (Uniform / Prioritized) ---

pub(super) enum JsReplayBuffer {
    Uniform(UniformReplayBuffer),
    Prioritized(PrioritizedReplayBuffer),
}

impl JsReplayBuffer {
    pub(super) fn from_params(
        capacity: Option<u32>,
        use_per: Option<bool>,
        per_alpha: Option<f64>,
        per_beta: Option<f64>,
        seed: u64,
    ) -> Result<Self> {
        let cap = capacity.unwrap_or(1024).max(1) as usize;
        if use_per.unwrap_or(false) {
            let per = PrioritizedReplayBuffer::new(
                cap,
                per_alpha.unwrap_or(0.6),
                per_beta.unwrap_or(0.4),
                seed,
            )
            .map_err(|e| Error::new(Status::InvalidArg, e.to_string()))?;
            Ok(Self::Prioritized(per))
        } else {
            let uni = UniformReplayBuffer::new(cap, seed)
                .map_err(|e| Error::new(Status::InvalidArg, e.to_string()))?;
            Ok(Self::Uniform(uni))
        }
    }
}

impl ReplayBuffer for JsReplayBuffer {
    fn capacity(&self) -> usize {
        match self {
            Self::Uniform(b) => b.capacity(),
            Self::Prioritized(b) => b.capacity(),
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Uniform(b) => b.len(),
            Self::Prioritized(b) => b.len(),
        }
    }
    fn push(&mut self, transition: EnvTransition) {
        match self {
            Self::Uniform(b) => b.push(transition),
            Self::Prioritized(b) => b.push(transition),
        }
    }
    fn sample(&mut self, batch_size: usize) -> FrameworkResult<ReplayBatch> {
        match self {
            Self::Uniform(b) => b.sample(batch_size),
            Self::Prioritized(b) => b.sample(batch_size),
        }
    }
    fn update_priorities(&mut self, indices: &[usize], td_errors: &[f32]) -> FrameworkResult<()> {
        match self {
            Self::Uniform(b) => b.update_priorities(indices, td_errors),
            Self::Prioritized(b) => b.update_priorities(indices, td_errors),
        }
    }
}

// --- Environment Adapters ---

fn parse_env_step_result(raw_env: napi::sys::napi_env, val: JsUnknown) -> Result<EnvStep> {
    if val.get_type()? != ValueType::Object {
        return Err(Error::new(
            Status::InvalidArg,
            "envStep callback must return { obs, reward, terminated, truncated? }",
        ));
    }
    // SAFETY: Verified JS Object.
    let obj = unsafe { JsObject::from_napi_value(raw_env, val.raw()) }?;
    let obs_val: JsUnknown = obj.get_named_property("obs")?;
    let obs = js_unknown_to_f32_vec(raw_env, obs_val)?;
    let reward: f64 = obj.get_named_property("reward")?;
    let terminated: bool = obj.get_named_property("terminated")?;
    let truncated = if obj.has_named_property("truncated")? {
        let tv: JsUnknown = obj.get_named_property("truncated")?;
        if matches!(tv.get_type()?, ValueType::Undefined | ValueType::Null) {
            false
        } else {
            // SAFETY: Present non-null property.
            unsafe { bool::from_napi_value(raw_env, tv.raw()) }?
        }
    } else {
        false
    };
    Ok(EnvStep {
        obs,
        reward: reward as f32,
        terminated,
        truncated,
        info: Default::default(),
    })
}

pub(super) struct JsIndexedEnv {
    pub(super) env_idx: u32,
    pub(super) obs_dim: usize,
    pub(super) action_dim: usize,
    pub(super) is_discrete: bool,
    pub(super) reset_cb: Arc<JsCallback>,
    pub(super) step_cb: Arc<JsCallback>,
}

impl RlEnv for JsIndexedEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        if self.is_discrete {
            ActionSpace::Discrete(self.action_dim)
        } else {
            ActionSpace::Box {
                low: vec![-1.0; self.action_dim],
                high: vec![1.0; self.action_dim],
            }
        }
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let idx = self.env_idx;
        let seed_arg = seed.map(BigInt::from);
        self.reset_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(idx, seed_arg)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let idx = self.env_idx;
        let act = Float32Array::new(action_to_f32_vec(action, self.is_discrete, self.action_dim));
        self.step_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call2(idx, act)?;
            parse_env_step_result(raw_env, ret)
        })
    }
}

pub(super) struct JsSingleContinuousEnv {
    pub(super) obs_dim: usize,
    pub(super) action_dim: usize,
    pub(super) reset_cb: Arc<JsCallback>,
    pub(super) step_cb: Arc<JsCallback>,
}

impl RlEnv for JsSingleContinuousEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Box {
            low: vec![-1.0; self.action_dim],
            high: vec![1.0; self.action_dim],
        }
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let seed_arg = seed.map(BigInt::from);
        self.reset_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(seed_arg)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let act = Float32Array::new(action_to_f32_vec(action, false, self.action_dim));
        self.step_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(act)?;
            parse_env_step_result(raw_env, ret)
        })
    }
}

pub(super) struct JsSingleDiscreteEnv {
    pub(super) obs_dim: usize,
    pub(super) num_actions: usize,
    pub(super) reset_cb: Arc<JsCallback>,
    pub(super) step_cb: Arc<JsCallback>,
}

impl RlEnv for JsSingleDiscreteEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(self.obs_dim)
    }

    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(self.num_actions)
    }

    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let seed_arg = seed.map(BigInt::from);
        self.reset_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(seed_arg)?;
            js_unknown_to_f32_vec(raw_env, ret)
        })
    }

    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let idx = action.as_discrete().ok_or_else(|| {
            FrameworkError::InvalidConfig("JsSingleDiscreteEnv requires Action::Discrete".to_owned())
        })?;
        self.step_cb.with_fn(|raw_env, f| {
            let ret: JsUnknown = f.call1(idx as u32)?;
            parse_env_step_result(raw_env, ret)
        })
    }
}
