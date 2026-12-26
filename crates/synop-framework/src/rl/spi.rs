//! Service Provider Interfaces (SPIs) for open, composable RL training.
//!
//! External libraries and live production services (remote vLLM/SGLang samplers,
//! HTTP/gRPC reward servers, CLIP/PickScore/VideoAlign aesthetics evaluators,
//! Gymnasium/MuJoCo/IsaacLab simulators, W&B/OTel telemetry, S3/NFS stores)
//! integrate by implementing these narrow traits without coupling to SynOP internals.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};
use crate::rl::space::{
    Action, ActionChunkTransition, ActionSpace, EnvTransition, MultiAgentStep,
    MultiAgentTransition, ObservationSpace, RolloutPrompt, RolloutSample, WorldImaginationRollout,
};

/// Result of scoring a single `RolloutSample` via a `RewardFn`.
#[derive(Debug, Clone, PartialEq)]
pub struct RewardOutcome {
    pub score: f32,
    pub breakdown: BTreeMap<String, f32>,
}

impl RewardOutcome {
    pub fn scalar(score: f32) -> Self {
        Self {
            score,
            breakdown: BTreeMap::new(),
        }
    }
}

/// Open SPI for reward functions (local verifiers, neural reward models, CLIP/aesthetic
/// scorers, video temporal consistency judges, or remote HTTP/gRPC reward servers).
pub trait RewardFn: Send + Sync {
    fn name(&self) -> &str;
    fn score(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>>;
}

/// TRL-style weighted composition of multiple `RewardFn` implementations.
#[derive(Default)]
pub struct CompositeReward {
    entries: Vec<(f32, Arc<dyn RewardFn>)>,
}

impl CompositeReward {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, weight: f32, reward_fn: Arc<dyn RewardFn>) -> FrameworkResult<&mut Self> {
        if !weight.is_finite() {
            return Err(FrameworkError::InvalidConfig(
                "reward weight must be finite".to_owned(),
            ));
        }
        self.entries.push((weight, reward_fn));
        Ok(self)
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

impl RewardFn for CompositeReward {
    fn name(&self) -> &str {
        "composite_reward"
    }

    fn score(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> {
        if self.entries.is_empty() {
            return Err(FrameworkError::InvalidConfig(
                "CompositeReward has no registered reward functions".to_owned(),
            ));
        }
        let n = samples.len();
        let mut combined: Vec<RewardOutcome> = (0..n).map(|_| RewardOutcome::scalar(0.0)).collect();

        for (weight, rf) in &self.entries {
            let sub = rf.score(samples)?;
            if sub.len() != n {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{n} reward outcomes from '{}'", rf.name()),
                    actual: format!("{} outcomes", sub.len()),
                });
            }
            for (dst, src) in combined.iter_mut().zip(sub) {
                if !src.score.is_finite() {
                    return Err(FrameworkError::NumericalError(format!(
                        "non-finite reward {} from '{}'",
                        src.score,
                        rf.name()
                    )));
                }
                dst.score += *weight * src.score;
                dst.breakdown.insert(rf.name().to_owned(), src.score);
                for (k, v) in src.breakdown {
                    dst.breakdown.insert(format!("{}.{k}", rf.name()), v);
                }
            }
        }
        Ok(combined)
    }
}

/// Open SPI for generating rollouts (local `synop-serve::ServingEngine`, remote
/// vLLM/SGLang/TGI cluster, diffusion/flow sampler, or external rollout service).
pub trait RolloutBackend: Send + Sync {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>>;
}

/// Open SPI for computing frozen reference policy log-probabilities `log pi_ref`
/// (separate ref server, LoRA-disabled base model, or cached offline log-probs).
pub trait ReferencePolicy: Send + Sync {
    fn ref_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>>;
}

/// Receipt returned by a `WeightSyncPort` after publishing updated policy weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightSyncReceipt {
    pub generation: u64,
    pub synced_tensors: usize,
    pub backend_tag: String,
}

/// Open SPI for pushing updated trainer weights to inference / rollout engines
/// (e.g., local `synop-serve::WeightHotSwapCoordinator`, NCCL broadcast, HTTP/gRPC).
pub trait WeightSyncPort: Send + Sync {
    fn sync_weights(
        &self,
        generation: u64,
        params: &BTreeMap<String, Vec<f32>>,
    ) -> FrameworkResult<WeightSyncReceipt>;
}

/// Domain-agnostic policy evaluation & optimization backend SPI.
///
/// Trainers delegate forward log-prob/value evaluation and gradient step application
/// here, allowing SynOP models, LoRA adapters, custom PyTorch/FFI bridges, or
/// distributed FSDP/DDP trainers to plug in uniformly.
pub trait PolicyBackend: Send + Sync {
    /// Evaluates current policy per-token or per-denoising-step log-probabilities.
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>>;

    /// Evaluates optional critic values `V(s)` aligned with each sample.
    fn compute_values(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        Ok(samples.iter().map(|_| Vec::new()).collect())
    }

    /// Applies one optimization step given scalar loss and per-sample gradient signals
    /// (e.g., `dL / d(log_prob)` or surrogate weights), returning post-clip grad norm.
    fn apply_step(
        &mut self,
        samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64>;

    /// Monotonically increasing weight generation counter (for `WeightSyncPort`).
    fn weight_generation(&self) -> u64;

    /// Exports named f32 parameter snapshots for checkpointing or weight synchronization.
    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>>;
}

/// Step output from a single `Env` instance (Gymnasium / MuJoCo / IsaacLab semantics).
#[derive(Debug, Clone, PartialEq)]
pub struct EnvStep {
    pub obs: Vec<f32>,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub info: MetricMap,
}

impl EnvStep {
    pub fn done(&self) -> bool {
        self.terminated || self.truncated
    }
}

/// Single-instance RL environment SPI.
pub trait Env: Send {
    fn observation_space(&self) -> ObservationSpace;
    fn action_space(&self) -> ActionSpace;
    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>>;
    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep>;
}

/// Vectorized RL environment SPI (runs `num_envs` parallel instances with auto-reset).
pub trait VecEnv: Send {
    fn num_envs(&self) -> usize;
    fn observation_space(&self) -> ObservationSpace;
    fn action_space(&self) -> ActionSpace;
    fn reset_all(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<Vec<f32>>>;
    fn step_all(&mut self, actions: &[Action]) -> FrameworkResult<Vec<EnvStep>>;
}

/// Adapter that lifts `Vec<Box<dyn Env>>` into a `VecEnv` with automatic episode reset.
pub struct SyncVecEnv {
    envs: Vec<Box<dyn Env>>,
    obs_space: ObservationSpace,
    act_space: ActionSpace,
    reset_counter: u64,
}

impl SyncVecEnv {
    pub fn new(envs: Vec<Box<dyn Env>>) -> FrameworkResult<Self> {
        if envs.is_empty() {
            return Err(FrameworkError::InvalidConfig(
                "SyncVecEnv requires at least 1 environment".to_owned(),
            ));
        }
        let obs_space = envs[0].observation_space();
        let act_space = envs[0].action_space();
        Ok(Self {
            envs,
            obs_space,
            act_space,
            reset_counter: 0,
        })
    }
}

impl VecEnv for SyncVecEnv {
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    fn observation_space(&self) -> ObservationSpace {
        self.obs_space.clone()
    }

    fn action_space(&self) -> ActionSpace {
        self.act_space.clone()
    }

    fn reset_all(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(self.envs.len());
        for (i, env) in self.envs.iter_mut().enumerate() {
            let s = seed.map(|base| base.wrapping_add(i as u64));
            out.push(env.reset(s)?);
        }
        Ok(out)
    }

    fn step_all(&mut self, actions: &[Action]) -> FrameworkResult<Vec<EnvStep>> {
        if actions.len() != self.envs.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} actions", self.envs.len()),
                actual: format!("{} actions", actions.len()),
            });
        }
        let mut out = Vec::with_capacity(self.envs.len());
        for (env, act) in self.envs.iter_mut().zip(actions.iter()) {
            let mut step = env.step(act)?;
            if step.done() {
                self.reset_counter = self.reset_counter.wrapping_add(1);
                let _next_obs = env.reset(Some(self.reset_counter))?;
                // Keep terminal next_obs in step.obs for exact bootstrapping; caller resets
                // tracked observation on done, or uses `info` / next reset.
                step.info.insert("episode_done", 1.0);
            }
            out.push(step);
        }
        Ok(out)
    }
}

/// Sampled batch returned by a `ReplayBuffer`, including indices and importance weights.
#[derive(Debug, Clone)]
pub struct ReplayBatch {
    pub indices: Vec<usize>,
    pub transitions: Vec<EnvTransition>,
    pub weights: Vec<f32>,
}

/// Open SPI for off-policy replay buffers (uniform, PER, HER, disk-backed, or distributed).
pub trait ReplayBuffer: Send + Sync {
    fn capacity(&self) -> usize;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn push(&mut self, transition: EnvTransition);
    fn sample(&mut self, batch_size: usize) -> FrameworkResult<ReplayBatch>;
    fn update_priorities(&mut self, _indices: &[usize], _td_errors: &[f32]) -> FrameworkResult<()> {
        Ok(())
    }
}

/// Deterministic PRNG backed by L0 [`synop_dtype::PhiloxRng`].
#[derive(Debug, Clone)]
pub(crate) struct DeterministicRng {
    inner: synop_dtype::PhiloxRng,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self {
            inner: synop_dtype::PhiloxRng::from_seed(seed, synop_dtype::RngDomain::DATA_SHUFFLE),
        }
    }

    pub fn next_f64(&mut self) -> f64 {
        self.inner.next_unit_f64()
    }

    pub fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        self.inner.next_bounded_u64(upper as u64) as usize
    }
}

/// Fixed-capacity ring-buffer uniform replay memory.
#[derive(Debug, Clone)]
pub struct UniformReplayBuffer {
    capacity: usize,
    storage: Vec<EnvTransition>,
    cursor: usize,
    rng: DeterministicRng,
}

impl UniformReplayBuffer {
    pub fn new(capacity: usize, seed: u64) -> FrameworkResult<Self> {
        if capacity == 0 {
            return Err(FrameworkError::InvalidConfig(
                "replay buffer capacity must be >= 1".to_owned(),
            ));
        }
        Ok(Self {
            capacity,
            storage: Vec::with_capacity(capacity.min(1024)),
            cursor: 0,
            rng: DeterministicRng::new(seed),
        })
    }
}

impl ReplayBuffer for UniformReplayBuffer {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn len(&self) -> usize {
        self.storage.len()
    }

    fn push(&mut self, transition: EnvTransition) {
        if self.storage.len() < self.capacity {
            self.storage.push(transition);
        } else {
            self.storage[self.cursor] = transition;
        }
        self.cursor = (self.cursor + 1) % self.capacity;
    }

    fn sample(&mut self, batch_size: usize) -> FrameworkResult<ReplayBatch> {
        if self.storage.is_empty() || batch_size == 0 {
            return Err(FrameworkError::EmptyBatch("UniformReplayBuffer::sample"));
        }
        let n = self.storage.len();
        let mut indices = Vec::with_capacity(batch_size);
        let mut transitions = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let idx = self.rng.next_usize(n);
            indices.push(idx);
            transitions.push(self.storage[idx].clone());
        }
        Ok(ReplayBatch {
            indices,
            transitions,
            weights: vec![1.0; batch_size],
        })
    }
}

/// Proportional Prioritized Experience Replay (PER) buffer with importance-sampling weights.
#[derive(Debug, Clone)]
pub struct PrioritizedReplayBuffer {
    capacity: usize,
    alpha: f64,
    beta: f64,
    eps: f64,
    storage: Vec<EnvTransition>,
    priorities: Vec<f64>,
    max_priority: f64,
    cursor: usize,
    rng: DeterministicRng,
}

impl PrioritizedReplayBuffer {
    pub fn new(capacity: usize, alpha: f64, beta: f64, seed: u64) -> FrameworkResult<Self> {
        if capacity == 0 {
            return Err(FrameworkError::InvalidConfig(
                "PER capacity must be >= 1".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&alpha) || !(0.0..=1.0).contains(&beta) {
            return Err(FrameworkError::InvalidConfig(
                "PER alpha and beta must lie in [0, 1]".to_owned(),
            ));
        }
        Ok(Self {
            capacity,
            alpha,
            beta,
            eps: 1e-5,
            storage: Vec::with_capacity(capacity.min(1024)),
            priorities: Vec::with_capacity(capacity.min(1024)),
            max_priority: 1.0,
            cursor: 0,
            rng: DeterministicRng::new(seed),
        })
    }

    pub fn set_beta(&mut self, beta: f64) {
        self.beta = beta.clamp(0.0, 1.0);
    }
}

impl ReplayBuffer for PrioritizedReplayBuffer {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn len(&self) -> usize {
        self.storage.len()
    }

    fn push(&mut self, transition: EnvTransition) {
        let p = self.max_priority.powf(self.alpha).max(self.eps);
        if self.storage.len() < self.capacity {
            self.storage.push(transition);
            self.priorities.push(p);
        } else {
            self.storage[self.cursor] = transition;
            self.priorities[self.cursor] = p;
        }
        self.cursor = (self.cursor + 1) % self.capacity;
    }

    fn sample(&mut self, batch_size: usize) -> FrameworkResult<ReplayBatch> {
        if self.storage.is_empty() || batch_size == 0 {
            return Err(FrameworkError::EmptyBatch("PrioritizedReplayBuffer::sample"));
        }
        let n = self.storage.len();
        let total_p: f64 = self.priorities.iter().sum::<f64>().max(self.eps);
        let segment = total_p / (batch_size as f64);

        let mut indices = Vec::with_capacity(batch_size);
        let mut transitions = Vec::with_capacity(batch_size);
        let mut raw_weights = Vec::with_capacity(batch_size);

        let mut max_w = 0.0f64;
        for b in 0..batch_size {
            let target = segment * (b as f64 + self.rng.next_f64());
            let mut acc = 0.0;
            let mut chosen = n - 1;
            for (i, &p) in self.priorities.iter().enumerate() {
                acc += p;
                if acc >= target {
                    chosen = i;
                    break;
                }
            }
            let prob = (self.priorities[chosen] / total_p).max(1e-12);
            let w = ((n as f64) * prob).powf(-self.beta);
            if w > max_w {
                max_w = w;
            }
            indices.push(chosen);
            transitions.push(self.storage[chosen].clone());
            raw_weights.push(w);
        }

        let norm = max_w.max(1e-12);
        let weights = raw_weights.into_iter().map(|w| (w / norm) as f32).collect();
        Ok(ReplayBatch {
            indices,
            transitions,
            weights,
        })
    }

    fn update_priorities(&mut self, indices: &[usize], td_errors: &[f32]) -> FrameworkResult<()> {
        if indices.len() != td_errors.len() {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} td_errors", indices.len()),
                actual: format!("{} td_errors", td_errors.len()),
            });
        }
        for (&idx, &err) in indices.iter().zip(td_errors.iter()) {
            if idx < self.priorities.len() {
                let raw = (err.abs() as f64) + self.eps;
                if raw > self.max_priority {
                    self.max_priority = raw;
                }
                self.priorities[idx] = raw.powf(self.alpha);
            }
        }
        Ok(())
    }
}

// ============================================================================
// Distillation (OPD / DMD / DMD2 / sCM) & World Model (Dreamer / Dyna) SPIs
// ============================================================================

/// Open SPI for an external or local Teacher policy used by On-Policy Distillation (OPD / GKD),
/// Self-Forcing OPD, and Audio LM cross-modal distillation.
pub trait TeacherPolicy: Send + Sync {
    /// Returns per-token, per-denoising-step, per-chunk, or flattened text+codebook
    /// log-probabilities under the frozen teacher distribution `log pi_teacher`.
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>>;
}

/// Student generator SPI for 1-step / few-step Distribution Matching Distillation (DMD / DMD2),
/// Self-Forcing causal video distillation, and Continuous-Time Consistency Models (sCM).
pub trait GeneratorBackend: Send + Sync {
    /// Generates clean latent / sample tensor `x_fake = G_theta(z, cond, t)` from noise `z`.
    fn generate(
        &self,
        noise: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>>;

    /// Applies one generator optimization step given `dL / d(x_fake)` upstream gradients;
    /// returns gradient norm.
    fn apply_generator_step(
        &mut self,
        noise_batch: &[Vec<f32>],
        conditioning_batch: &[Vec<f32>],
        timesteps: &[f32],
        output_grads: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64>;

    fn weight_generation(&self) -> u64;

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

/// Dual-score critic SPI for DMD / DMD2:
/// wraps the frozen pretrained `real_score` teacher and the online-trained `fake_score`
/// critic (plus optional DMD2 GAN discriminator logits).
pub trait ScoreCriticBackend: Send + Sync {
    /// Frozen pretrained real score / denoised prediction `s_real(x_t, cond, t)`.
    fn predict_real_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>>;

    /// Online fake score critic prediction `s_fake_phi(x_t, cond, t)`.
    fn predict_fake_score(
        &self,
        noisy_x: &[f32],
        conditioning: &[f32],
        timestep: f32,
    ) -> FrameworkResult<Vec<f32>>;

    /// Updates `fake_score` critic parameters against denoising targets `target` at `(noisy_x, t)`.
    fn update_fake_score(
        &mut self,
        noisy_batch: &[Vec<f32>],
        conditioning_batch: &[Vec<f32>],
        timesteps: &[f32],
        targets: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<f64>;

    /// Optional DMD2 GAN discriminator logit on real/fake noisy features (`None` disables GAN head).
    fn gan_logit(
        &self,
        _noisy_x: &[f32],
        _conditioning: &[f32],
        _timestep: f32,
    ) -> FrameworkResult<Option<f32>> {
        Ok(None)
    }

    /// Optional DMD2 GAN discriminator update on real vs fake batches.
    fn update_gan_critic(
        &mut self,
        _real_noisy: &[Vec<f32>],
        _fake_noisy: &[Vec<f32>],
        _conditioning: &[Vec<f32>],
        _timesteps: &[f32],
        _learning_rate: f64,
    ) -> FrameworkResult<f64> {
        Ok(0.0)
    }
}

/// Metrics returned by a single World Model dynamics/decoder update step.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WorldModelUpdateStats {
    pub dynamics_kl: f64,
    pub recon_loss: f64,
    pub reward_loss: f64,
    pub continue_loss: f64,
    pub grad_norm: f64,
}

/// Open SPI for latent World Model + Actor-Critic (DreamerV3 / Dyna / TD-MPC2).
pub trait WorldModelBackend: Send + Sync {
    /// Updates encoder, RSSM/transformer dynamics, reward, and continuation heads on replay data.
    fn update_world_model(
        &mut self,
        transitions: &[EnvTransition],
        learning_rate: f64,
    ) -> FrameworkResult<WorldModelUpdateStats>;

    /// Imagines latent rollouts of length `horizon` starting from observed states in `start_obs`.
    fn imagine_rollouts(
        &mut self,
        start_obs: &[Vec<f32>],
        horizon: usize,
    ) -> FrameworkResult<Vec<WorldImaginationRollout>>;

    /// Updates actor & critic purely inside imagined trajectories using lambda-returns.
    fn update_actor_critic_imagined(
        &mut self,
        imaginations: &[WorldImaginationRollout],
        lambda_returns: &[Vec<f32>],
        advantages: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<(f64, f64, f64)>;

    /// Acts in the real environment using the world model encoder + actor.
    fn act_real(&mut self, obs: &[f32]) -> FrameworkResult<(Action, f32, f32)>;

    fn weight_generation(&self) -> u64;
}

// ============================================================================
// Multi-Agent RL (CTDE: MAPPO / IPPO / HAPPO) & Robotics Action-Chunking SPIs
// ============================================================================

/// Open SPI for Multi-Agent RL environments (decentralized per-agent observations
/// paired with a centralized global state for CTDE critics).
pub trait MultiAgentEnv: Send {
    fn num_agents(&self) -> usize;
    fn observation_space(&self, agent_idx: usize) -> ObservationSpace;
    fn action_space(&self, agent_idx: usize) -> ActionSpace;
    fn global_state_dim(&self) -> usize;
    /// Resets the environment and returns `(obs_per_agent, global_state)`.
    fn reset_multi(&mut self, seed: Option<u64>) -> FrameworkResult<(Vec<Vec<f32>>, Vec<f32>)>;
    fn step_multi(&mut self, actions: &[Action]) -> FrameworkResult<MultiAgentStep>;
}

/// Open SPI for Centralized Training, Decentralized Execution (CTDE) Multi-Agent
/// Actor-Critic networks (supporting both parameter-shared MAPPO via `update_batch`
/// and heterogeneous per-agent updates via `update_agent`).
pub trait MultiAgentActorCritic: Send + Sync {
    /// Decentralized actor query returning `(action, log_prob)` from local observation only.
    fn act(&mut self, agent_idx: usize, obs: &[f32]) -> FrameworkResult<(Action, f32)>;

    /// Centralized critic value estimate `V_i(s_global)` conditioned on global state.
    fn central_value(&self, global_state: &[f32], agent_idx: usize) -> FrameworkResult<f32>;

    /// Joint policy/critic evaluation returning `(log_prob, central_value, entropy)`.
    fn evaluate(
        &self,
        agent_idx: usize,
        obs: &[f32],
        global_state: &[f32],
        action: &Action,
    ) -> FrameworkResult<(f32, f32, f32)>;

    /// Applies one joint batch update across multi-agent transitions, returning grad norm.
    #[allow(clippy::too_many_arguments)]
    fn update_batch(
        &mut self,
        transitions: &[MultiAgentTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64>;

    /// Applies one agent-scoped update; defaults to filtering `transitions` by `agent_idx`
    /// and delegating to [`Self::update_batch`].
    #[allow(clippy::too_many_arguments)]
    fn update_agent(
        &mut self,
        agent_idx: usize,
        transitions: &[MultiAgentTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let mut filtered_t = Vec::new();
        let mut filtered_g = Vec::new();
        let mut filtered_r = Vec::new();
        for ((t, &g), &r) in transitions
            .iter()
            .zip(log_prob_grads.iter())
            .zip(returns.iter())
        {
            if t.agent_idx == agent_idx {
                filtered_t.push(t.clone());
                filtered_g.push(g);
                filtered_r.push(r);
            }
        }
        if filtered_t.is_empty() {
            return Ok(0.0);
        }
        self.update_batch(
            &filtered_t,
            &filtered_g,
            &filtered_r,
            vf_coef,
            learning_rate,
            max_grad_norm,
        )
    }

    fn weight_generation(&self) -> u64;

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        Ok(BTreeMap::new())
    }
}

/// Open SPI for robotics / VLA action-chunking environments with joint limits and
/// optional slew-rate (`max_action_delta`) constraints.
pub trait ActionChunkEnv: Send {
    fn obs_dim(&self) -> usize;
    fn action_dim(&self) -> usize;
    fn chunk_horizon(&self) -> usize;
    /// Joint low/high bounds `(low, high)`, each of length `action_dim`.
    fn action_bounds(&self) -> (Vec<f32>, Vec<f32>);
    /// Optional per-step maximum joint delta (slew-rate safety bound).
    fn max_action_delta(&self) -> Option<f32>;
    fn reset_chunk(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>>;
    fn step_chunk(&mut self, chunk: &[f32]) -> FrameworkResult<EnvStep>;
}

/// Open SPI for action-chunking continuous control / VLA policies.
pub trait ActionChunkPolicy: Send + Sync {
    /// Samples an action chunk flattened `[horizon * action_dim]`, returning
    /// `(chunk, log_prob, ref_log_prob, value)`.
    fn act_chunk(
        &mut self,
        obs: &[f32],
        horizon: usize,
        action_dim: usize,
    ) -> FrameworkResult<(Vec<f32>, f32, Option<f32>, f32)>;

    fn value(&self, obs: &[f32]) -> FrameworkResult<f32>;

    /// Evaluates `(log_prob, ref_log_prob, value, entropy)` for `(obs, chunk)`.
    fn evaluate_chunk(
        &self,
        obs: &[f32],
        chunk: &[f32],
    ) -> FrameworkResult<(f32, Option<f32>, f32, f32)>;

    /// Applies one policy & critic optimization step over action-chunk transitions,
    /// returning the post-clip gradient norm.
    #[allow(clippy::too_many_arguments)]
    fn update_chunk_policy(
        &mut self,
        transitions: &[ActionChunkTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64>;

    fn weight_generation(&self) -> u64;

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>>;
}

/// Open SPI for Dyna / World-Action-Model (WAM) synthetic action-chunk rollouts.
pub trait ChunkWorldImaginer: Send + Sync {
    fn imagine_chunk_transitions(
        &mut self,
        start_obs: &[Vec<f32>],
        horizon_steps: usize,
        policy: &mut dyn ActionChunkPolicy,
    ) -> FrameworkResult<Vec<ActionChunkTransition>>;
}

/// Closure-backed `RewardFn` for rapid custom verifier / heuristic / API integration.
pub struct FnReward<F>
where
    F: Fn(&[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> + Send + Sync,
{
    name: String,
    func: F,
}

impl<F> FnReward<F>
where
    F: Fn(&[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> + Send + Sync,
{
    pub fn new(name: impl Into<String>, func: F) -> Self {
        Self {
            name: name.into(),
            func,
        }
    }
}

impl<F> RewardFn for FnReward<F>
where
    F: Fn(&[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> + Send + Sync,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn score(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<RewardOutcome>> {
        (self.func)(samples)
    }
}

#[cfg(test)]
mod spi_tests {
    use super::*;

    #[test]
    fn multi_agent_and_robotics_spis_are_object_safe() {
        fn _assert_object_safe(
            _ma_env: Option<&dyn MultiAgentEnv>,
            _ma_ac: Option<&dyn MultiAgentActorCritic>,
            _chunk_env: Option<&dyn ActionChunkEnv>,
            _chunk_pol: Option<&dyn ActionChunkPolicy>,
            _imaginer: Option<&dyn ChunkWorldImaginer>,
        ) {
        }
        _assert_object_safe(None, None, None, None, None);
    }
}
