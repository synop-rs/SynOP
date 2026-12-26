//! Universal RL spaces and domain-agnostic trajectory / sample payloads.
//!
//! Designed so a single `synop::rl` abstraction covers:
//! 1. **LLM / Multimodal RLHF & RLVR** (`TokenSequence` + `TokenRollout` / `AgenticTrajectory`)
//! 2. **Image & Video Diffusion / Flow RL** (`LatentTensor([B, T, C, H, W])` + `DenoisingTrajectory`)
//! 3. **General On/Off-Policy Control, MARL & Robotics RL** (`Discrete` / `Box` + `EnvTransition` / `MultiAgentTransition` / `ActionChunkTransition`)

use std::collections::BTreeMap;

use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};

/// Unified action space across control, LLM generation, and diffusion/flow synthesis.
#[derive(Debug, Clone, PartialEq)]
pub enum ActionSpace {
    /// Finite discrete action set `{0, ..., n - 1}`.
    Discrete(usize),
    /// Bounded continuous box `low[i] <= a[i] <= high[i]`.
    Box { low: Vec<f32>, high: Vec<f32> },
    /// Autoregressive or masked discrete token sequence.
    TokenSequence { vocab_size: usize, max_len: usize },
    /// Latent tensor trajectory `[B, T, C, H, W]` (`T == 1` image, `T > 1` video).
    LatentTensor { shape: [usize; 5] },
}

impl ActionSpace {
    pub fn validate(&self) -> FrameworkResult<()> {
        match self {
            Self::Discrete(n) if *n == 0 => Err(FrameworkError::InvalidConfig(
                "Discrete action space size must be >= 1".to_owned(),
            )),
            Self::Box { low, high } => {
                if low.is_empty() || low.len() != high.len() {
                    return Err(FrameworkError::InvalidConfig(
                        "Box action space low/high must be non-empty and equal length".to_owned(),
                    ));
                }
                for (i, (&lo, &hi)) in low.iter().zip(high.iter()).enumerate() {
                    if !lo.is_finite() || !hi.is_finite() || lo > hi {
                        return Err(FrameworkError::InvalidConfig(format!(
                            "Box action space invalid bounds at dim {i}: [{lo}, {hi}]"
                        )));
                    }
                }
                Ok(())
            }
            Self::TokenSequence {
                vocab_size,
                max_len,
            } if *vocab_size == 0 || *max_len == 0 => Err(FrameworkError::InvalidConfig(
                "TokenSequence vocab_size and max_len must be >= 1".to_owned(),
            )),
            Self::LatentTensor { shape } if shape.contains(&0) => {
                Err(FrameworkError::InvalidConfig(format!(
                    "LatentTensor shape must have non-zero dims, got {shape:?}"
                )))
            }
            _ => Ok(()),
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            Self::Discrete(n) => *n,
            Self::Box { low, .. } => low.len(),
            Self::TokenSequence { max_len, .. } => *max_len,
            Self::LatentTensor { shape } => shape.iter().product(),
        }
    }
}

/// Unified observation space across vector control, vision/video, tokens, and multimodal hybrids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservationSpace {
    Vector(usize),
    /// `[C, H, W]` image observation.
    Image([usize; 3]),
    /// `[T, C, H, W]` video observation.
    Video([usize; 4]),
    Tokens { max_len: usize },
    /// Named multimodal keys (e.g. `["rgb", "proprio", "instruction"]`).
    Hybrid(Vec<String>),
}

impl ObservationSpace {
    pub fn flat_dim(&self) -> Option<usize> {
        match self {
            Self::Vector(d) => Some(*d),
            Self::Image([c, h, w]) => Some(c * h * w),
            Self::Video([t, c, h, w]) => Some(t * c * h * w),
            Self::Tokens { max_len } => Some(*max_len),
            Self::Hybrid(_) => None,
        }
    }
}

/// Concrete action taken by a policy.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Discrete(usize),
    Continuous(Vec<f32>),
    Tokens(Vec<u32>),
}

impl Action {
    pub fn as_discrete(&self) -> Option<usize> {
        match self {
            Self::Discrete(a) => Some(*a),
            _ => None,
        }
    }

    pub fn as_continuous(&self) -> Option<&[f32]> {
        match self {
            Self::Continuous(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_tokens(&self) -> Option<&[u32]> {
        match self {
            Self::Tokens(t) => Some(t.as_slice()),
            _ => None,
        }
    }
}

/// Prompt or conditioning input passed to a `RolloutBackend`.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutPrompt {
    pub prompt_id: u64,
    pub text: Option<String>,
    pub token_ids: Vec<u32>,
    /// Optional conditioning vector (e.g., CLIP/T5/UMT5 pooled or projected prompt embedding).
    pub conditioning: Vec<f32>,
    /// Optional reference ground truth (for verifiable RLVR rewards, math/code verifiers, etc.).
    pub ground_truth: Option<String>,
    pub metadata: BTreeMap<String, String>,
}

impl RolloutPrompt {
    pub fn from_tokens(prompt_id: u64, token_ids: Vec<u32>) -> Self {
        Self {
            prompt_id,
            text: None,
            token_ids,
            conditioning: Vec::new(),
            ground_truth: None,
            metadata: BTreeMap::new(),
        }
    }

    pub fn from_conditioning(prompt_id: u64, conditioning: Vec<f32>) -> Self {
        Self {
            prompt_id,
            text: None,
            token_ids: Vec::new(),
            conditioning,
            ground_truth: None,
            metadata: BTreeMap::new(),
        }
    }
}

/// LLM / Multimodal token rollout payload (TRL GRPO / PPO / RLVR).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenRollout {
    pub prompt_ids: Vec<u32>,
    pub response_ids: Vec<u32>,
    /// Behavior policy per-token log-probabilities `log pi_old(a_t | s_t)`.
    pub old_log_probs: Vec<f32>,
    /// Optional reference policy per-token log-probabilities `log pi_ref(a_t | s_t)`.
    pub ref_log_probs: Option<Vec<f32>>,
    /// Optional critic per-token value estimates `V(s_t)` (for PPO-RLHF).
    pub values: Option<Vec<f32>>,
    pub finish_reason: String,
}

/// Multi-turn tool-use / multi-agent role-graph trajectory with explicit token-level
/// loss masking, turn boundaries, per-turn process rewards, role tags, and rollout
/// policy generation metadata for staleness control.
#[derive(Debug, Clone, PartialEq)]
pub struct AgenticTrajectory {
    pub prompt_ids: Vec<u32>,
    pub response_ids: Vec<u32>,
    /// Behavior policy per-token log-probabilities `log pi_old(a_t | s_t)`.
    pub old_log_probs: Vec<f32>,
    /// Optional reference policy per-token log-probabilities `log pi_ref(a_t | s_t)`.
    pub ref_log_probs: Option<Vec<f32>>,
    /// Optional critic per-token value estimates `V(s_t)`.
    pub values: Option<Vec<f32>>,
    /// Token-level loss mask aligned with `response_ids`:
    /// `1` = trainable agent/assistant token, `0` = masked environment/tool-response token.
    pub loss_mask: Vec<u8>,
    /// Token indices into `response_ids` delineating turn boundaries.
    /// Accepts either full fenceposts `[0, t1, ..., len]`, turn end indices `[t1, ..., len]`,
    /// or turn start indices `[0, t1, ...]`; empty defaults to a single turn `[0..len)`.
    pub turn_boundaries: Vec<usize>,
    /// Optional per-turn process rewards aligned with turns defined by `turn_boundaries`.
    pub turn_rewards: Vec<f32>,
    /// Per-turn or per-node agent role labels (e.g., `["planner", "worker", "verifier"]`).
    pub agent_roles: Vec<String>,
    /// Policy weight generation that produced this rollout (used for staleness / lag checks).
    pub policy_generation: u64,
    pub finish_reason: String,
}

impl AgenticTrajectory {
    /// Number of trainable (`loss_mask[t] != 0`) tokens in this trajectory.
    pub fn active_token_count(&self) -> usize {
        self.loss_mask.iter().filter(|&&m| m != 0).count()
    }

    /// Number of masked (`loss_mask[t] == 0`) environment/tool tokens in this trajectory.
    pub fn masked_token_count(&self) -> usize {
        self.loss_mask.len().saturating_sub(self.active_token_count())
    }

    /// Resolves half-open `[start, end)` token index spans for each turn in `response_ids`.
    pub fn turn_spans(&self) -> Vec<(usize, usize)> {
        let len = self.response_ids.len();
        if len == 0 {
            return Vec::new();
        }
        if self.turn_boundaries.is_empty() {
            return vec![(0, len)];
        }
        let mut pts = Vec::with_capacity(self.turn_boundaries.len() + 2);
        pts.push(0);
        for &b in &self.turn_boundaries {
            pts.push(b.min(len));
        }
        pts.push(len);
        pts.sort_unstable();
        pts.dedup();
        pts.windows(2)
            .filter_map(|w| if w[0] < w[1] { Some((w[0], w[1])) } else { None })
            .collect()
    }

    /// Number of turns represented in this trajectory.
    pub fn num_turns(&self) -> usize {
        self.turn_spans().len()
    }
}

/// Image (`T = 1`) and Video (`T > 1`) diffusion / flow-matching denoising trajectory.
///
/// Supports DDPO, Flow-GRPO, DanceGRPO, Diffusion-DPO, Flow-DPO, and ReFL / DRaFT.
#[derive(Debug, Clone, PartialEq)]
pub struct DenoisingTrajectory {
    /// 5D latent tensor shape `[B, T, C, H, W]` (`T == 1` image, `T > 1` video).
    pub latent_shape: [usize; 5],
    /// Monotone denoising schedule timesteps (length = `num_steps`).
    pub timesteps: Vec<f32>,
    /// Per-step SDE/ODE transition log-probabilities under the rollout policy `pi_old`.
    pub step_log_probs: Vec<f32>,
    /// Optional per-step reference policy log-probabilities `pi_ref`.
    pub step_ref_log_probs: Option<Vec<f32>>,
    /// Optional per-step temporal consistency / importance weights (length = `num_steps`).
    pub step_weights: Option<Vec<f32>>,
    /// Predicted velocity (`v_theta`, flow matching) or noise (`eps_theta`, DDPM).
    pub pred_velocity_or_eps: Vec<f32>,
    /// Reference/frozen model prediction for Diffusion-DPO / Flow-DPO / anchor KL.
    pub ref_velocity_or_eps: Option<Vec<f32>>,
    /// Ground-truth target velocity `x_1 - x_0` or injected noise `eps`.
    pub target_velocity_or_eps: Vec<f32>,
    /// Final decoded or latent sample tensor (flattened `[B, T, C, H, W]`).
    pub final_sample: Vec<f32>,
    /// Optional prompt / text conditioning embedding.
    pub prompt_embedding: Vec<f32>,
}

impl DenoisingTrajectory {
    pub fn is_video(&self) -> bool {
        self.latent_shape[1] > 1
    }

    pub fn num_frames(&self) -> usize {
        self.latent_shape[1]
    }

    pub fn num_steps(&self) -> usize {
        self.timesteps.len()
    }
}

/// Single control / robotics / world-model environment transition `(s, a, r, s', done)`.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvTransition {
    pub obs: Vec<f32>,
    pub action: Action,
    pub reward: f32,
    pub next_obs: Vec<f32>,
    pub terminated: bool,
    pub truncated: bool,
    pub log_prob: f32,
    pub value: f32,
}

impl EnvTransition {
    pub fn done(&self) -> bool {
        self.terminated || self.truncated
    }
}

/// Simultaneous multi-agent environment step output (CTDE / cooperative / mixed-motive MARL).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiAgentStep {
    pub obs_per_agent: Vec<Vec<f32>>,
    pub global_state: Vec<f32>,
    pub rewards_per_agent: Vec<f32>,
    pub team_reward: f32,
    pub terminated_per_agent: Vec<bool>,
    pub truncated: bool,
    pub info: MetricMap,
}

impl MultiAgentStep {
    pub fn all_done(&self) -> bool {
        self.truncated
            || (!self.terminated_per_agent.is_empty()
                && self.terminated_per_agent.iter().all(|&t| t))
    }

    pub fn any_done(&self) -> bool {
        self.truncated || self.terminated_per_agent.iter().any(|&t| t)
    }
}

/// Single agent's CTDE transition carrying both local observation and centralized global state.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiAgentTransition {
    pub agent_idx: usize,
    pub obs: Vec<f32>,
    pub global_state: Vec<f32>,
    pub action: Action,
    pub reward: f32,
    pub next_obs: Vec<f32>,
    pub next_global_state: Vec<f32>,
    pub terminated: bool,
    pub truncated: bool,
    pub log_prob: f32,
    pub value: f32,
}

impl MultiAgentTransition {
    pub fn done(&self) -> bool {
        self.terminated || self.truncated
    }
}

/// Robotics / VLA receding-horizon action-chunk transition with safety & imagination metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionChunkTransition {
    pub obs: Vec<f32>,
    /// Executed action chunk flattened `[horizon * action_dim]`.
    pub action_chunk: Vec<f32>,
    pub horizon: usize,
    pub action_dim: usize,
    pub reward: f32,
    pub next_obs: Vec<f32>,
    pub terminated: bool,
    pub truncated: bool,
    pub log_prob: f32,
    pub ref_log_prob: Option<f32>,
    pub value: f32,
    pub safety_violations: u32,
    pub is_imagined: bool,
}

impl ActionChunkTransition {
    pub fn done(&self) -> bool {
        self.terminated || self.truncated
    }
}

/// Video-native generative / world-model trajectory supporting Diffusion Forcing
/// (per-frame independent timesteps), causal chunked rollouts (CausVid / Self-Forcing),
/// and spatio-temporal quality / motion / flicker evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoTrajectory {
    /// 5D video latent shape `[B, T, C, H, W]` (`T >= 1`).
    pub latent_shape: [usize; 5],
    /// Per-frame noise/flow timesteps (length == `T` for Diffusion Forcing / CausVid).
    pub per_frame_timesteps: Vec<f32>,
    /// Causal chunk boundaries in frame coordinates (e.g. `[0, 4, 8, 12]`).
    pub chunk_boundaries: Vec<usize>,
    /// Per-chunk or per-step denoising log-probabilities under rollout policy `pi_old`.
    pub chunk_log_probs: Vec<f32>,
    /// Optional reference / teacher log-probabilities aligned with `chunk_log_probs`.
    pub chunk_ref_log_probs: Option<Vec<f32>>,
    /// Per-frame latent feature vectors `[T][D]` for temporal consistency & flicker penalties.
    pub frame_latents: Vec<Vec<f32>>,
    /// Optional per-frame motion vectors / optical-flow magnitudes `[T - 1]`.
    pub motion_magnitudes: Vec<f32>,
    /// Optional prompt / camera / action conditioning vector.
    pub conditioning: Vec<f32>,
    pub fps: f32,
}

impl VideoTrajectory {
    pub fn num_frames(&self) -> usize {
        self.latent_shape[1]
    }

    pub fn num_chunks(&self) -> usize {
        self.chunk_boundaries.len().saturating_sub(1).max(1)
    }
}

/// Duplex text-to-audio temporal alignment span for Speech / Audio Language Models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignmentSpan {
    pub text_start: usize,
    pub text_end: usize,
    pub audio_frame_start: usize,
    pub audio_frame_end: usize,
}

/// Audio Language Model (Speech LM / Codec-LM / Full-Duplex Omni) rollout payload.
///
/// Represents interleaved or parallel text + multi-codebook RVQ audio streams:
/// codebook `0` typically carries semantic tokens while codebooks `1..Q-1` carry
/// fine acoustic detail for speech/codec omni language models.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioLmRollout {
    /// Text stream token IDs (transcript / assistant text / duplex text channel).
    pub text_ids: Vec<u32>,
    /// Per-token behavior policy log-probabilities for the text channel.
    pub text_old_log_probs: Vec<f32>,
    /// Optional reference or text-teacher log-probabilities for the text channel.
    pub text_ref_log_probs: Option<Vec<f32>>,
    /// Multi-codebook RVQ audio tokens `[num_codebooks][audio_frames]`.
    pub codebook_tokens: Vec<Vec<u32>>,
    /// Per-codebook behavior policy log-probabilities `[num_codebooks][audio_frames]`.
    pub codebook_old_log_probs: Vec<Vec<f32>>,
    /// Optional per-codebook reference / teacher log-probabilities `[num_codebooks][audio_frames]`.
    pub codebook_ref_log_probs: Option<Vec<Vec<f32>>>,
    /// Optional duplex text-audio alignment spans.
    pub alignment_spans: Vec<AlignmentSpan>,
    /// Target audio sample rate in Hz (e.g., 16_000 or 24_000).
    pub sample_rate_hz: u32,
    /// Acoustic codec frame rate in Hz (e.g., 12.5, 25.0, 50.0).
    pub frame_rate_hz: f32,
    /// Optional transcript text for external ASR / WER / semantic verifiers.
    pub transcript: Option<String>,
    /// Optional target speaker embedding for speaker-similarity rewards.
    pub speaker_embedding: Vec<f32>,
}

impl AudioLmRollout {
    pub fn num_codebooks(&self) -> usize {
        self.codebook_tokens.len()
    }

    pub fn num_audio_frames(&self) -> usize {
        self.codebook_tokens.first().map_or(0, Vec::len)
    }

    pub fn duration_sec(&self) -> f32 {
        if self.frame_rate_hz > 0.0 {
            (self.num_audio_frames() as f32) / self.frame_rate_hz
        } else {
            0.0
        }
    }

    /// Flattens text + all codebook behavior log-probs in deterministic order
    /// (`[text..., cb0..., cb1..., ...]`) for generic `PolicyBackend` adapters.
    pub fn flatten_old_log_probs(&self) -> Vec<f32> {
        let mut flat = Vec::with_capacity(
            self.text_old_log_probs.len()
                + self.codebook_old_log_probs.iter().map(Vec::len).sum::<usize>(),
        );
        flat.extend_from_slice(&self.text_old_log_probs);
        for cb in &self.codebook_old_log_probs {
            flat.extend_from_slice(cb);
        }
        flat
    }

    /// Flattens text + all codebook reference log-probs if present.
    pub fn flatten_ref_log_probs(&self) -> Option<Vec<f32>> {
        let text_ref = self.text_ref_log_probs.as_ref()?;
        let cb_ref = self.codebook_ref_log_probs.as_ref()?;
        let mut flat = Vec::with_capacity(
            text_ref.len() + cb_ref.iter().map(Vec::len).sum::<usize>(),
        );
        flat.extend_from_slice(text_ref);
        for cb in cb_ref {
            flat.extend_from_slice(cb);
        }
        Some(flat)
    }
}

/// Latent imagination trajectory produced by a World Model (Dreamer / Dyna).
#[derive(Debug, Clone, PartialEq)]
pub struct WorldImaginationRollout {
    pub latent_states: Vec<Vec<f32>>,
    pub actions: Vec<Action>,
    pub predicted_rewards: Vec<f32>,
    /// Predicted continuation probabilities `c_t in [0, 1]` (`1 - terminal_prob`).
    pub predicted_continues: Vec<f32>,
    pub values: Vec<f32>,
    pub log_probs: Vec<f32>,
}

/// Domain-polymorphic payload carried inside `RolloutSample`.
#[derive(Debug, Clone, PartialEq)]
pub enum SamplePayload {
    Tokens(TokenRollout),
    Agentic(AgenticTrajectory),
    Denoising(DenoisingTrajectory),
    Video(VideoTrajectory),
    AudioLm(AudioLmRollout),
    Control(EnvTransition),
    ActionChunk(ActionChunkTransition),
    WorldImagination(WorldImaginationRollout),
}

/// Unified rollout unit exchanged between `RolloutBackend`, `RewardFn`, `ReferencePolicy`,
/// `TeacherPolicy`, and `PolicyBackend`.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutSample {
    pub sample_id: u64,
    /// Shared group identifier (same prompt for GRPO / Flow-GRPO / RLOO, or episode ID).
    pub group_id: u64,
    pub payload: SamplePayload,
    pub metadata: BTreeMap<String, String>,
}

impl RolloutSample {
    pub fn tokens(sample_id: u64, group_id: u64, rollout: TokenRollout) -> Self {
        Self {
            sample_id,
            group_id,
            payload: SamplePayload::Tokens(rollout),
            metadata: BTreeMap::new(),
        }
    }

    pub fn agentic(sample_id: u64, group_id: u64, traj: AgenticTrajectory) -> Self {
        Self {
            sample_id,
            group_id,
            payload: SamplePayload::Agentic(traj),
            metadata: BTreeMap::new(),
        }
    }

    pub fn denoising(sample_id: u64, group_id: u64, traj: DenoisingTrajectory) -> Self {
        Self {
            sample_id,
            group_id,
            payload: SamplePayload::Denoising(traj),
            metadata: BTreeMap::new(),
        }
    }

    pub fn video(sample_id: u64, group_id: u64, traj: VideoTrajectory) -> Self {
        Self {
            sample_id,
            group_id,
            payload: SamplePayload::Video(traj),
            metadata: BTreeMap::new(),
        }
    }

    pub fn audio_lm(sample_id: u64, group_id: u64, rollout: AudioLmRollout) -> Self {
        Self {
            sample_id,
            group_id,
            payload: SamplePayload::AudioLm(rollout),
            metadata: BTreeMap::new(),
        }
    }

    pub fn control(sample_id: u64, group_id: u64, transition: EnvTransition) -> Self {
        Self {
            sample_id,
            group_id,
            payload: SamplePayload::Control(transition),
            metadata: BTreeMap::new(),
        }
    }

    pub fn action_chunk(
        sample_id: u64,
        group_id: u64,
        transition: ActionChunkTransition,
    ) -> Self {
        Self {
            sample_id,
            group_id,
            payload: SamplePayload::ActionChunk(transition),
            metadata: BTreeMap::new(),
        }
    }

    pub fn world_imagination(
        sample_id: u64,
        group_id: u64,
        rollout: WorldImaginationRollout,
    ) -> Self {
        Self {
            sample_id,
            group_id,
            payload: SamplePayload::WorldImagination(rollout),
            metadata: BTreeMap::new(),
        }
    }

    pub fn as_tokens(&self) -> Option<&TokenRollout> {
        match &self.payload {
            SamplePayload::Tokens(t) => Some(t),
            _ => None,
        }
    }

    pub fn as_agentic(&self) -> Option<&AgenticTrajectory> {
        match &self.payload {
            SamplePayload::Agentic(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_denoising(&self) -> Option<&DenoisingTrajectory> {
        match &self.payload {
            SamplePayload::Denoising(d) => Some(d),
            _ => None,
        }
    }

    pub fn as_video(&self) -> Option<&VideoTrajectory> {
        match &self.payload {
            SamplePayload::Video(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_audio_lm(&self) -> Option<&AudioLmRollout> {
        match &self.payload {
            SamplePayload::AudioLm(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_control(&self) -> Option<&EnvTransition> {
        match &self.payload {
            SamplePayload::Control(c) => Some(c),
            _ => None,
        }
    }

    pub fn as_action_chunk(&self) -> Option<&ActionChunkTransition> {
        match &self.payload {
            SamplePayload::ActionChunk(ac) => Some(ac),
            _ => None,
        }
    }

    pub fn as_world_imagination(&self) -> Option<&WorldImaginationRollout> {
        match &self.payload {
            SamplePayload::WorldImagination(w) => Some(w),
            _ => None,
        }
    }
}

/// Pairwise preference sample `(chosen > rejected)` used by DPO, IPO, SimPO, ORPO,
/// Bradley-Terry Reward Modeling, and Diffusion-DPO / Flow-DPO.
#[derive(Debug, Clone, PartialEq)]
pub struct PreferencePair<T> {
    pub prompt_id: u64,
    pub chosen: T,
    pub rejected: T,
}

/// Unpaired binary-feedback sample used by KTO (desirable vs undesirable).
#[derive(Debug, Clone, PartialEq)]
pub struct KtoSample<T> {
    pub prompt_id: u64,
    pub sample: T,
    pub desirable: bool,
}

/// Supervised fine-tuning sample with explicit completion-only loss mask.
#[derive(Debug, Clone, PartialEq)]
pub struct SftSample {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
    /// `true` on completion tokens included in cross-entropy loss, `false` on prompt/pad.
    pub loss_mask: Vec<bool>,
}
