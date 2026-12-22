use std::collections::{BTreeMap, HashMap};

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_framework::rl::{
    AlignmentSpan, AudioLmRollout, DenoisingTrajectory, RolloutPrompt, TokenRollout,
    VideoTrajectory,
};

use crate::rl::AlignmentSpanInput;

use super::bridge::to_latent_shape;

// ============================================================================
// 3. N-API Object Types (Inputs, Views, Summaries, Configs)
// ============================================================================

#[napi(object)]
pub struct RlStepSummaryObj {
    pub step: u32,
    pub loss: f64,
    pub grad_norm: f64,
    pub weight_generation: BigInt,
    pub metrics: HashMap<String, f64>,
}

#[napi(object)]
pub struct RolloutPromptObj {
    pub prompt_id: BigInt,
    pub token_ids: Option<Vec<u32>>,
    pub conditioning: Option<Float32Array>,
    pub text: Option<String>,
    pub ground_truth: Option<String>,
}

impl RolloutPromptObj {
    pub(super) fn into_rust(self) -> RolloutPrompt {
        RolloutPrompt {
            prompt_id: self.prompt_id.get_u64().1,
            text: self.text,
            token_ids: self.token_ids.unwrap_or_default(),
            conditioning: self
                .conditioning
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            ground_truth: self.ground_truth,
            metadata: BTreeMap::new(),
        }
    }
}

pub(super) fn prompt_to_obj(p: &RolloutPrompt) -> RolloutPromptObj {
    RolloutPromptObj {
        prompt_id: BigInt::from(p.prompt_id),
        token_ids: Some(p.token_ids.clone()),
        conditioning: Some(Float32Array::new(p.conditioning.clone())),
        text: p.text.clone(),
        ground_truth: p.ground_truth.clone(),
    }
}

#[napi(object)]
pub struct TokenRolloutObj {
    pub prompt_ids: Vec<u32>,
    pub response_ids: Vec<u32>,
    pub old_log_probs: Float32Array,
    pub ref_log_probs: Option<Float32Array>,
    pub values: Option<Float32Array>,
    pub finish_reason: Option<String>,
}

impl TokenRolloutObj {
    pub(super) fn into_rust(self) -> TokenRollout {
        TokenRollout {
            prompt_ids: self.prompt_ids,
            response_ids: self.response_ids,
            old_log_probs: self.old_log_probs.as_ref().to_vec(),
            ref_log_probs: self.ref_log_probs.map(|a| a.as_ref().to_vec()),
            values: self.values.map(|a| a.as_ref().to_vec()),
            finish_reason: self.finish_reason.unwrap_or_else(|| "stop".to_owned()),
        }
    }
}

#[napi(object)]
pub struct TokenSampleViewObj {
    pub sample_id: BigInt,
    pub group_id: BigInt,
    pub prompt_ids: Vec<u32>,
    pub response_ids: Vec<u32>,
    pub old_log_probs: Float32Array,
    pub ref_log_probs: Option<Float32Array>,
    pub values: Option<Float32Array>,
}

#[napi(object)]
pub struct TokenPreferencePairObj {
    pub prompt_id: BigInt,
    pub chosen: TokenRolloutObj,
    pub rejected: TokenRolloutObj,
}

#[napi(object)]
pub struct TokenKtoSampleObj {
    pub prompt_id: BigInt,
    pub sample: TokenRolloutObj,
    pub desirable: bool,
}

#[napi(object)]
pub struct SftSampleObj {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    pub loss_mask: Vec<bool>,
}

#[napi(object)]
pub struct DenoisingTrajectoryObj {
    pub latent_shape: Option<Vec<u32>>,
    pub timesteps: Float32Array,
    pub step_log_probs: Float32Array,
    pub step_ref_log_probs: Option<Float32Array>,
    pub step_weights: Option<Float32Array>,
    pub pred_velocity_or_eps: Option<Float32Array>,
    pub ref_velocity_or_eps: Option<Float32Array>,
    pub target_velocity_or_eps: Option<Float32Array>,
    pub final_sample: Float32Array,
    pub prompt_embedding: Option<Float32Array>,
}

impl DenoisingTrajectoryObj {
    pub(super) fn into_rust(self) -> DenoisingTrajectory {
        let final_sample = self.final_sample.as_ref().to_vec();
        let latent_shape = to_latent_shape(self.latent_shape.as_deref(), final_sample.len());
        DenoisingTrajectory {
            latent_shape,
            timesteps: self.timesteps.as_ref().to_vec(),
            step_log_probs: self.step_log_probs.as_ref().to_vec(),
            step_ref_log_probs: self.step_ref_log_probs.map(|a| a.as_ref().to_vec()),
            step_weights: self.step_weights.map(|a| a.as_ref().to_vec()),
            pred_velocity_or_eps: self
                .pred_velocity_or_eps
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            ref_velocity_or_eps: self.ref_velocity_or_eps.map(|a| a.as_ref().to_vec()),
            target_velocity_or_eps: self
                .target_velocity_or_eps
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            final_sample,
            prompt_embedding: self
                .prompt_embedding
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
        }
    }
}

#[napi(object)]
pub struct DenoisingSampleViewObj {
    pub sample_id: BigInt,
    pub group_id: BigInt,
    pub latent_shape: Vec<u32>,
    pub timesteps: Float32Array,
    pub step_log_probs: Float32Array,
    pub pred_velocity_or_eps: Float32Array,
    pub target_velocity_or_eps: Float32Array,
    pub final_sample: Float32Array,
    pub prompt_embedding: Float32Array,
}

#[napi(object)]
pub struct DenoisingPreferencePairObj {
    pub prompt_id: BigInt,
    pub chosen: DenoisingTrajectoryObj,
    pub rejected: DenoisingTrajectoryObj,
}

#[napi(object)]
pub struct VideoTrajectoryObj {
    pub latent_shape: Option<Vec<u32>>,
    pub per_frame_timesteps: Option<Float32Array>,
    pub chunk_boundaries: Option<Vec<u32>>,
    pub chunk_log_probs: Float32Array,
    pub chunk_ref_log_probs: Option<Float32Array>,
    pub frame_latents: Vec<Float32Array>,
    pub motion_magnitudes: Option<Float32Array>,
    pub conditioning: Option<Float32Array>,
    pub fps: Option<f64>,
}

impl VideoTrajectoryObj {
    pub(super) fn into_rust(self) -> VideoTrajectory {
        let frames: Vec<Vec<f32>> = self
            .frame_latents
            .into_iter()
            .map(|a| a.as_ref().to_vec())
            .collect();
        let n_frames = frames.len().max(1);
        let d_frame = frames.first().map_or(1, Vec::len).max(1);
        let latent_shape = match self.latent_shape.as_deref() {
            Some(s) if s.len() == 5 => to_latent_shape(Some(s), d_frame),
            _ => [1, n_frames, 1, 1, d_frame],
        };
        let chunk_log_probs = self.chunk_log_probs.as_ref().to_vec();
        let per_frame_timesteps = self
            .per_frame_timesteps
            .map(|a| a.as_ref().to_vec())
            .unwrap_or_else(|| vec![0.5f32; n_frames]);
        let chunk_boundaries = self
            .chunk_boundaries
            .map(|b| b.into_iter().map(|x| x as usize).collect())
            .unwrap_or_else(|| {
                let n_chunks = chunk_log_probs.len().max(1);
                (0..=n_chunks).collect()
            });
        VideoTrajectory {
            latent_shape,
            per_frame_timesteps,
            chunk_boundaries,
            chunk_log_probs,
            chunk_ref_log_probs: self.chunk_ref_log_probs.map(|a| a.as_ref().to_vec()),
            frame_latents: frames,
            motion_magnitudes: self
                .motion_magnitudes
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            conditioning: self
                .conditioning
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
            fps: self.fps.unwrap_or(24.0) as f32,
        }
    }
}

#[napi(object)]
pub struct VideoSampleViewObj {
    pub sample_id: BigInt,
    pub group_id: BigInt,
    pub latent_shape: Vec<u32>,
    pub chunk_log_probs: Float32Array,
    pub frame_latents: Vec<Float32Array>,
    pub conditioning: Float32Array,
    pub fps: f64,
}

#[napi(object)]
pub struct AudioLmRolloutObj {
    pub text_ids: Vec<u32>,
    pub text_old_log_probs: Float32Array,
    pub text_ref_log_probs: Option<Float32Array>,
    pub codebook_tokens: Vec<Vec<u32>>,
    pub codebook_old_log_probs: Vec<Float32Array>,
    pub codebook_ref_log_probs: Option<Vec<Float32Array>>,
    pub alignment_spans: Option<Vec<AlignmentSpanInput>>,
    pub sample_rate_hz: Option<u32>,
    pub frame_rate_hz: Option<f64>,
    pub transcript: Option<String>,
    pub speaker_embedding: Option<Float32Array>,
}

impl AudioLmRolloutObj {
    pub(super) fn into_rust(self) -> AudioLmRollout {
        AudioLmRollout {
            text_ids: self.text_ids,
            text_old_log_probs: self.text_old_log_probs.as_ref().to_vec(),
            text_ref_log_probs: self.text_ref_log_probs.map(|a| a.as_ref().to_vec()),
            codebook_tokens: self.codebook_tokens,
            codebook_old_log_probs: self
                .codebook_old_log_probs
                .into_iter()
                .map(|a| a.as_ref().to_vec())
                .collect(),
            codebook_ref_log_probs: self
                .codebook_ref_log_probs
                .map(|v| v.into_iter().map(|a| a.as_ref().to_vec()).collect()),
            alignment_spans: self
                .alignment_spans
                .unwrap_or_default()
                .into_iter()
                .map(|s| AlignmentSpan {
                    text_start: s.text_start as usize,
                    text_end: s.text_end as usize,
                    audio_frame_start: s.audio_frame_start as usize,
                    audio_frame_end: s.audio_frame_end as usize,
                })
                .collect(),
            sample_rate_hz: self.sample_rate_hz.unwrap_or(24_000),
            frame_rate_hz: self.frame_rate_hz.unwrap_or(25.0) as f32,
            transcript: self.transcript,
            speaker_embedding: self
                .speaker_embedding
                .map(|a| a.as_ref().to_vec())
                .unwrap_or_default(),
        }
    }
}

#[napi(object)]
pub struct AudioLmSampleViewObj {
    pub sample_id: BigInt,
    pub group_id: BigInt,
    pub text_ids: Vec<u32>,
    pub text_old_log_probs: Float32Array,
    pub codebook_tokens: Vec<Vec<u32>>,
    pub codebook_old_log_probs: Vec<Float32Array>,
    pub sample_rate_hz: u32,
    pub frame_rate_hz: f64,
}

#[napi(object)]
pub struct AudioLmPreferencePairObj {
    pub prompt_id: BigInt,
    pub chosen: AudioLmRolloutObj,
    pub rejected: AudioLmRolloutObj,
}

#[napi(object)]
pub struct SelfForcingVideoItemObj {
    pub chunk_noises: Vec<Float32Array>,
    pub chunk_diff_noises: Vec<Float32Array>,
    pub chunk_timesteps: Float32Array,
    pub prompt_conditioning: Float32Array,
}

#[napi(object)]
pub struct DmdBatchItemObj {
    pub noise: Float32Array,
    pub conditioning: Float32Array,
    pub diffusion_noise: Float32Array,
    pub timestep: f64,
    pub real_sample: Option<Float32Array>,
    pub ode_anchor: Option<Float32Array>,
}

#[napi(object)]
pub struct ScmBatchItemObj {
    pub clean_sample: Float32Array,
    pub noise: Float32Array,
    pub conditioning: Float32Array,
    pub t_high: f64,
    pub t_low: f64,
}

// --- Callback Payload Objects (Control, World, Generator, ScoreCritic) ---

#[napi(object)]
pub struct ControlUpdateBatchObj {
    pub obs: Vec<Float32Array>,
    pub actions: Vec<Float32Array>,
    pub log_prob_grads: Float32Array,
    pub returns: Float32Array,
    pub vf_coef: f64,
    pub learning_rate: f64,
    pub max_grad_norm: Option<f64>,
}

#[napi(object)]
pub struct SacCriticUpdateBatchObj {
    pub obs: Vec<Float32Array>,
    pub actions: Vec<Float32Array>,
    pub targets: Float32Array,
    pub is_weights: Float32Array,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct DqnUpdateBatchObj {
    pub obs: Vec<Float32Array>,
    pub actions: Vec<u32>,
    pub targets: Float32Array,
    pub is_weights: Float32Array,
    pub huber_delta: f64,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct DreamerWorldUpdateBatchObj {
    pub obs: Vec<Float32Array>,
    pub actions: Vec<Float32Array>,
    pub rewards: Float32Array,
    pub next_obs: Vec<Float32Array>,
    pub terminated: Vec<bool>,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct WorldModelUpdateStatsObj {
    pub dynamics_kl: f64,
    pub recon_loss: f64,
    pub reward_loss: f64,
    pub continue_loss: f64,
    pub grad_norm: f64,
}

#[napi(object)]
pub struct WorldImaginationRolloutObj {
    pub latent_states: Vec<Float32Array>,
    pub actions: Vec<Float32Array>,
    pub predicted_rewards: Float32Array,
    pub predicted_continues: Float32Array,
    pub values: Float32Array,
    pub log_probs: Float32Array,
}

#[napi(object)]
pub struct DreamerAcUpdateBatchObj {
    pub imaginations: Vec<WorldImaginationRolloutObj>,
    pub lambda_returns: Vec<Float32Array>,
    pub advantages: Vec<Float32Array>,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct GeneratorStepBatchObj {
    pub noise_batch: Vec<Float32Array>,
    pub conditioning_batch: Vec<Float32Array>,
    pub timesteps: Float32Array,
    pub output_grads: Vec<Float32Array>,
    pub learning_rate: f64,
    pub max_grad_norm: Option<f64>,
}

#[napi(object)]
pub struct ScoreCriticUpdateBatchObj {
    pub noisy_batch: Vec<Float32Array>,
    pub conditioning_batch: Vec<Float32Array>,
    pub timesteps: Float32Array,
    pub targets: Vec<Float32Array>,
    pub learning_rate: f64,
}

#[napi(object)]
pub struct GanCriticUpdateBatchObj {
    pub real_noisy: Vec<Float32Array>,
    pub fake_noisy: Vec<Float32Array>,
    pub conditioning: Vec<Float32Array>,
    pub timesteps: Float32Array,
    pub learning_rate: f64,
}
