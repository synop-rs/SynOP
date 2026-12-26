//! End-to-End Verification Suite for:
//! 1. CTDE Multi-Agent PPO (`MappoTrainer`) + IPPO mode + `SynopPolicyWeightBus`
//! 2. Robotics Action-Chunk Online PPO (`RoboticsChunkPpoTrainer`) with joint/slew-rate safety
//!    clamping, pretrained BC/VLA KL anchor, and Dyna/WAM `ChunkWorldImaginer`
//! 3. Full Layer 4 (`WeightBank` / `AdapterBank` / `StateBank`) -> Layer 5 (`UnifiedRuntimeHub`)
//!    -> Layer 6 (`AgenticGrpoTrainer` + `UnifiedHubRolloutBackend` + `UnifiedHubRefPolicy` +
//!    `UnifiedHubWeightSync`) closed loop with CoW branching, `<tool_response>` zero-gradient
//!    masking, DAPO/CISPO/GSPO surrogates, and atomic L4+L5 adapter hot-swap.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{PhiloxRng, RngDomain, ScalarDType};
use synop_framework::core::{
    clip_grad_norm_l2, Callback, FrameworkError, FrameworkResult, HistoryCallback, MetricMap,
    TrainConfig,
};
use synop_framework::rl::{
    clamp_action_chunk_safe, Action, ActionChunkEnv, ActionChunkPolicy, ActionChunkTransition,
    ActionSpace, AgenticGrpoConfig, AgenticGrpoTrainer, ChunkWorldImaginer, EnvStep, FnReward,
    KlEstimator, MappoConfig, MappoTrainer, MultiAgentActorCritic, MultiAgentEnv, MultiAgentStep,
    MultiAgentTransition, ObservationSpace, PolicyBackend, RewardOutcome, RoboticsChunkPpoConfig,
    RoboticsChunkPpoTrainer, RolloutPrompt, RolloutSample, SurrogateObjective, WeightSyncPort,
};
use synop_framework::runtime::{
    SynopPolicyWeightBus, UnifiedHubRefPolicy, UnifiedHubRolloutBackend, UnifiedHubWeightSync,
};
use synop_model::{
    AdapterBank, AdapterKind, AdapterLayerWeights, AdapterSlot, AdapterSlotId, AdapterWeightSpec,
    ModelConfig, ModelGraphBuilder, ModelStateSlot, ModelStateSlotKind, NetRole, ParamPathId,
    SsmRecurrentState, StateBank, StateBranchId, StateSlotId, StateSlotKey, WeightBufferBinder,
};
use synop_nn::Linear;
use synop_serve::{
    CapabilityInvokeOutput, CapabilityInvokeRequest, CapabilityKind, CapabilityMetadata,
    CoWBranchCoordinator, PolicySlotCoordinator, ServeResult, ServingCapabilityProvider,
    UnifiedRuntimeHub,
};

fn sample_standard_normal(rng: &mut PhiloxRng) -> f64 {
    let u1 = rng.next_unit_f64().clamp(1e-12, 1.0 - 1e-12);
    let u2 = rng.next_unit_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

// ============================================================================
// 1. CTDE Multi-Agent PPO (MAPPO & IPPO) End-to-End Test
// ============================================================================

struct CooperativeTargetTrackingEnv {
    num_agents: usize,
    positions: Vec<f32>,
    target: f32,
    step_in_ep: usize,
    max_ep_steps: usize,
}

impl CooperativeTargetTrackingEnv {
    fn new(num_agents: usize) -> Self {
        Self {
            num_agents,
            positions: vec![-1.0; num_agents],
            target: 1.0,
            step_in_ep: 0,
            max_ep_steps: 16,
        }
    }

    fn build_obs_and_global(&self) -> (Vec<Vec<f32>>, Vec<f32>) {
        let obs_per_agent: Vec<Vec<f32>> = self
            .positions
            .iter()
            .map(|&p| vec![p, self.target - p])
            .collect();
        let mean_p = self.positions.iter().sum::<f32>() / (self.num_agents as f32);
        let spread = self
            .positions
            .iter()
            .map(|&p| (p - mean_p).abs())
            .sum::<f32>()
            / (self.num_agents as f32);
        let mut global = self.positions.clone();
        global.push(self.target - mean_p);
        global.push(spread);
        global.push(
            (self.max_ep_steps.saturating_sub(self.step_in_ep) as f32)
                / (self.max_ep_steps as f32),
        );
        (obs_per_agent, global)
    }
}

impl MultiAgentEnv for CooperativeTargetTrackingEnv {
    fn num_agents(&self) -> usize {
        self.num_agents
    }

    fn observation_space(&self, _agent_idx: usize) -> ObservationSpace {
        ObservationSpace::Vector(2)
    }

    fn action_space(&self, _agent_idx: usize) -> ActionSpace {
        ActionSpace::Box {
            low: vec![-0.5],
            high: vec![0.5],
        }
    }

    fn global_state_dim(&self) -> usize {
        self.num_agents + 3
    }

    fn reset_multi(&mut self, seed: Option<u64>) -> FrameworkResult<(Vec<Vec<f32>>, Vec<f32>)> {
        let mut rng = PhiloxRng::from_seed(seed.unwrap_or(7), RngDomain::DATA_SHUFFLE);
        self.positions = (0..self.num_agents)
            .map(|i| {
                let jitter = (rng.next_unit_f64() as f32 - 0.5) * 0.3;
                -0.7 + 0.15 * (i as f32) + jitter
            })
            .collect();
        self.step_in_ep = 0;
        Ok(self.build_obs_and_global())
    }

    fn step_multi(&mut self, actions: &[Action]) -> FrameworkResult<MultiAgentStep> {
        if actions.len() != self.num_agents {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{} actions", self.num_agents),
                actual: format!("{}", actions.len()),
            });
        }
        let mut rewards_per_agent = Vec::with_capacity(self.num_agents);
        for (i, act) in actions.iter().enumerate() {
            let prev_dist = (self.positions[i] - self.target).abs();
            let v = act.as_continuous().and_then(|s| s.first().copied()).unwrap_or(0.0);
            let applied = v.clamp(-0.5, 0.5);
            self.positions[i] = (self.positions[i] + 0.35 * applied).clamp(-5.0, 5.0);
            let new_dist = (self.positions[i] - self.target).abs();
            let progress = prev_dist - new_dist;
            let closeness = 1.0 - 0.5 * new_dist;
            rewards_per_agent.push(2.0 * progress + closeness);
        }
        self.step_in_ep += 1;
        let mean_p = self.positions.iter().sum::<f32>() / (self.num_agents as f32);
        let spread = self
            .positions
            .iter()
            .map(|&p| (p - mean_p).abs())
            .sum::<f32>()
            / (self.num_agents as f32);
        let mean_r = rewards_per_agent.iter().sum::<f32>() / (self.num_agents as f32);
        let team_reward = mean_r - 0.2 * spread;
        let truncated = self.step_in_ep >= self.max_ep_steps;
        let (obs_per_agent, global_state) = self.build_obs_and_global();

        Ok(MultiAgentStep {
            obs_per_agent,
            global_state,
            rewards_per_agent,
            team_reward,
            terminated_per_agent: vec![false; self.num_agents],
            truncated,
            info: MetricMap::new(),
        })
    }
}

/// Real linear-Gaussian CTDE actor-critic with parameter-shared decentralized actors
/// (`mu = w_actor . obs + b_actor`) and centralized critic (`V = w_critic . state + b_critic`).
struct LinearGaussianCtdeActorCritic {
    actor_w: Vec<f32>,
    actor_b: f32,
    critic_w: Vec<f32>,
    critic_b: f32,
    sigma: f32,
    rng: PhiloxRng,
    generation: u64,
}

impl LinearGaussianCtdeActorCritic {
    fn new(obs_dim: usize, critic_dim: usize, seed: u64) -> Self {
        Self {
            actor_w: vec![0.0; obs_dim],
            actor_b: -0.25,
            critic_w: vec![0.0; critic_dim],
            critic_b: 0.0,
            sigma: 0.25,
            rng: PhiloxRng::from_seed(seed, RngDomain::DATA_SHUFFLE),
            generation: 0,
        }
    }

    fn actor_mean(&self, obs: &[f32]) -> f32 {
        let mut s = self.actor_b;
        for (&w, &x) in self.actor_w.iter().zip(obs.iter()) {
            s += w * x;
        }
        s
    }

    fn critic_pred(&self, state: &[f32]) -> f32 {
        let mut s = self.critic_b;
        for (&w, &x) in self.critic_w.iter().zip(state.iter()) {
            s += w * x;
        }
        s
    }

    fn gaussian_log_prob(&self, a: f32, mu: f32) -> f32 {
        let z = ((a - mu) / self.sigma) as f64;
        let lp = -0.5 * z * z - (self.sigma as f64).ln() - 0.5 * (2.0 * PI).ln();
        lp as f32
    }

    fn gaussian_entropy(&self) -> f32 {
        (0.5 * (1.0 + (2.0 * PI * (self.sigma as f64).powi(2)).ln())) as f32
    }
}

impl MultiAgentActorCritic for LinearGaussianCtdeActorCritic {
    fn act(&mut self, _agent_idx: usize, obs: &[f32]) -> FrameworkResult<(Action, f32)> {
        let mu = self.actor_mean(obs);
        let noise = sample_standard_normal(&mut self.rng) as f32;
        let a = mu + self.sigma * noise;
        let lp = self.gaussian_log_prob(a, mu);
        Ok((Action::Continuous(vec![a]), lp))
    }

    fn central_value(&self, global_state: &[f32], _agent_idx: usize) -> FrameworkResult<f32> {
        Ok(self.critic_pred(global_state))
    }

    fn evaluate(
        &self,
        _agent_idx: usize,
        obs: &[f32],
        global_state: &[f32],
        action: &Action,
    ) -> FrameworkResult<(f32, f32, f32)> {
        let a = action
            .as_continuous()
            .and_then(|s| s.first().copied())
            .ok_or_else(|| FrameworkError::PolicyError("expected continuous action".to_owned()))?;
        let mu = self.actor_mean(obs);
        let lp = self.gaussian_log_prob(a, mu);
        let v = self.critic_pred(global_state);
        let ent = self.gaussian_entropy();
        Ok((lp, v, ent))
    }

    fn update_batch(
        &mut self,
        transitions: &[MultiAgentTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let n = transitions.len();
        if n == 0 {
            return Ok(0.0);
        }
        let obs_dim = self.actor_w.len();
        let critic_dim = self.critic_w.len();
        let mut grad_aw = vec![0.0f32; obs_dim];
        let mut grad_ab = 0.0f32;
        let mut grad_cw = vec![0.0f32; critic_dim];
        let mut grad_cb = 0.0f32;

        let inv_sigma_sq = 1.0 / (self.sigma * self.sigma);
        let vf_scale = (vf_coef / (n as f64)) as f32;

        for ((tr, &g_lp), &ret) in transitions
            .iter()
            .zip(log_prob_grads.iter())
            .zip(returns.iter())
        {
            let a = tr.action.as_continuous().unwrap()[0];
            let mu = self.actor_mean(&tr.obs);
            let d_loss_d_mu = g_lp * (a - mu) * inv_sigma_sq;
            for j in 0..obs_dim {
                grad_aw[j] += d_loss_d_mu * tr.obs[j];
            }
            grad_ab += d_loss_d_mu;

            let v = self.critic_pred(&tr.global_state);
            let d_vf = vf_scale * (v - ret);
            for j in 0..critic_dim {
                grad_cw[j] += d_vf * tr.global_state[j];
            }
            grad_cb += d_vf;
        }

        let mut actor_flat = Vec::with_capacity(obs_dim + 1);
        actor_flat.extend_from_slice(&grad_aw);
        actor_flat.push(grad_ab);

        let mut critic_flat = Vec::with_capacity(critic_dim + 1);
        critic_flat.extend_from_slice(&grad_cw);
        critic_flat.push(grad_cb);

        let (actor_norm, critic_norm) = if let Some(max_n) = max_grad_norm {
            (
                clip_grad_norm_l2(&mut actor_flat, max_n),
                clip_grad_norm_l2(&mut critic_flat, max_n),
            )
        } else {
            (
                actor_flat
                    .iter()
                    .map(|&g| (g as f64) * (g as f64))
                    .sum::<f64>()
                    .sqrt(),
                critic_flat
                    .iter()
                    .map(|&g| (g as f64) * (g as f64))
                    .sum::<f64>()
                    .sqrt(),
            )
        };
        let grad_norm = (actor_norm * actor_norm + critic_norm * critic_norm).sqrt();

        let lr = learning_rate as f32;
        for j in 0..obs_dim {
            self.actor_w[j] -= lr * actor_flat[j];
        }
        self.actor_b -= lr * actor_flat[obs_dim];
        for j in 0..critic_dim {
            self.critic_w[j] -= lr * critic_flat[j];
        }
        self.critic_b -= lr * critic_flat[critic_dim];
        self.generation += 1;

        Ok(grad_norm)
    }

    fn weight_generation(&self) -> u64 {
        self.generation
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        let mut params = BTreeMap::new();
        params.insert("mappo.actor_w".to_owned(), self.actor_w.clone());
        params.insert("mappo.actor_b".to_owned(), vec![self.actor_b]);
        params.insert("mappo.critic_w".to_owned(), self.critic_w.clone());
        params.insert("mappo.critic_b".to_owned(), vec![self.critic_b]);
        Ok(params)
    }
}

#[test]
fn ctde_mappo_3_agent_cooperative_target_tracking_improves_team_reward() {
    let env = CooperativeTargetTrackingEnv::new(3);
    let ac = LinearGaussianCtdeActorCritic::new(2, env.global_state_dim(), 101);
    let weight_bus = Arc::new(SynopPolicyWeightBus::new());
    let history = HistoryCallback::new();

    let cfg = MappoConfig {
        train: TrainConfig {
            learning_rate: 0.08,
            max_grad_norm: Some(1.0),
            seed: 42,
            weight_sync_every: Some(1),
            ..TrainConfig::default()
        },
        rollout_steps: 32,
        ppo_epochs: 4,
        gamma: 0.95,
        gae_lambda: 0.92,
        clip_range: 0.2,
        vf_coef: 0.5,
        entropy_coef: 0.005,
        individual_reward_weight: 0.25,
        normalize_advantages: true,
        use_centralized_critic: true,
    };

    let mut trainer = MappoTrainer::new(cfg, ac, env)
        .unwrap()
        .with_weight_sync(Arc::clone(&weight_bus) as Arc<dyn WeightSyncPort>)
        .with_callback(Arc::clone(&history) as Arc<dyn Callback>);

    let mut team_rewards = Vec::new();
    for step_idx in 1..=15 {
        let summary = trainer.train_step().unwrap();
        assert_eq!(summary.step, step_idx);
        assert!(summary.loss.is_finite());
        assert!(summary.grad_norm.is_finite() && summary.grad_norm > 0.0);

        let team_r = summary.metrics.get("mappo/team_reward_mean").unwrap();
        let agent_r = summary.metrics.get("mappo/agent_reward_mean").unwrap();
        let ent = summary.metrics.get("mappo/entropy").unwrap();
        assert!(team_r.is_finite() && agent_r.is_finite());
        assert!(ent.is_finite() && ent > 0.0);
        assert!(summary.metrics.get("mappo/policy_loss").unwrap().is_finite());
        assert!(summary.metrics.get("mappo/value_loss").unwrap().is_finite());
        assert!(summary.metrics.get("mappo/clip_fraction").unwrap().is_finite());
        assert!(summary.metrics.get("mappo/grad_norm").unwrap().is_finite());
        assert_eq!(
            summary.metrics.get("mappo/env_steps_total").unwrap(),
            (step_idx * 32) as f64
        );
        team_rewards.push(team_r);
    }

    let early_reward: f64 = team_rewards[..3].iter().sum::<f64>() / 3.0;
    let late_reward: f64 = team_rewards[12..].iter().sum::<f64>() / 3.0;
    assert!(
        late_reward > early_reward + 0.15,
        "CTDE MAPPO should measurably improve cooperative team reward: early={early_reward:.4}, late={late_reward:.4}"
    );
    assert_eq!(trainer.env_steps_total(), 15 * 32);
    assert_eq!(weight_bus.sync_count(), 15);
    assert_eq!(weight_bus.latest_generation(), 15 * 4);
    assert!(weight_bus.latest_snapshot().contains_key("mappo.actor_w"));
    assert_eq!(history.step_history().len(), 15);
    assert_eq!(history.sync_history().len(), 15);

    // Also verify IPPO mode (`use_centralized_critic = false`, critic receives local obs dim = 2).
    let ippo_env = CooperativeTargetTrackingEnv::new(3);
    let ippo_ac = LinearGaussianCtdeActorCritic::new(2, 2, 202);
    let ippo_cfg = MappoConfig {
        train: TrainConfig {
            learning_rate: 0.05,
            seed: 99,
            ..TrainConfig::default()
        },
        rollout_steps: 16,
        ppo_epochs: 2,
        use_centralized_critic: false,
        ..MappoConfig::default()
    };
    let mut ippo_trainer = MappoTrainer::new(ippo_cfg, ippo_ac, ippo_env).unwrap();
    let ippo_summary = ippo_trainer.train_step().unwrap();
    assert!(ippo_summary.loss.is_finite());
    assert!(ippo_summary.grad_norm.is_finite() && ippo_summary.grad_norm > 0.0);
}

// ============================================================================
// 2. Robotics Action-Chunk PPO + Safety Bounds + BC/KL Anchor + Dyna WAM Test
// ============================================================================

struct TwoDofRobotReachChunkEnv {
    q: [f32; 2],
    q_goal: [f32; 2],
    horizon: usize,
    low: Vec<f32>,
    high: Vec<f32>,
    max_delta: f32,
    step_in_ep: usize,
    max_ep_chunks: usize,
}

impl TwoDofRobotReachChunkEnv {
    fn new() -> Self {
        Self {
            q: [0.0, 0.0],
            q_goal: [0.8, -0.6],
            horizon: 4,
            low: vec![-0.4, -0.4],
            high: vec![0.4, 0.4],
            max_delta: 0.25,
            step_in_ep: 0,
            max_ep_chunks: 8,
        }
    }

    fn obs(&self) -> Vec<f32> {
        vec![
            self.q[0],
            self.q[1],
            self.q_goal[0] - self.q[0],
            self.q_goal[1] - self.q[1],
        ]
    }
}

impl ActionChunkEnv for TwoDofRobotReachChunkEnv {
    fn obs_dim(&self) -> usize {
        4
    }

    fn action_dim(&self) -> usize {
        2
    }

    fn chunk_horizon(&self) -> usize {
        self.horizon
    }

    fn action_bounds(&self) -> (Vec<f32>, Vec<f32>) {
        (self.low.clone(), self.high.clone())
    }

    fn max_action_delta(&self) -> Option<f32> {
        Some(self.max_delta)
    }

    fn reset_chunk(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        let mut rng = PhiloxRng::from_seed(seed.unwrap_or(11), RngDomain::DATA_SHUFFLE);
        self.q = [
            -0.5 + (rng.next_unit_f64() as f32 - 0.5) * 0.2,
            0.5 + (rng.next_unit_f64() as f32 - 0.5) * 0.2,
        ];
        self.step_in_ep = 0;
        Ok(self.obs())
    }

    fn step_chunk(&mut self, chunk: &[f32]) -> FrameworkResult<EnvStep> {
        assert_eq!(chunk.len(), self.horizon * 2);
        let prev_dx = self.q[0] - self.q_goal[0];
        let prev_dy = self.q[1] - self.q_goal[1];
        let prev_dist = (prev_dx * prev_dx + prev_dy * prev_dy).sqrt();

        // Strictly enforce safety bounds invariant inside the robot plant itself!
        for t in 0..self.horizon {
            for d in 0..2 {
                let a = chunk[t * 2 + d];
                assert!(
                    a >= self.low[d] - 1e-6 && a <= self.high[d] + 1e-6,
                    "safety bound violated at t={t}, d={d}: {a}"
                );
                if t > 0 {
                    let prev = chunk[(t - 1) * 2 + d];
                    assert!(
                        (a - prev).abs() <= self.max_delta + 1e-5,
                        "slew-rate bound violated at t={t}, d={d}: |{a} - {prev}| > {}",
                        self.max_delta
                    );
                }
            }
            self.q[0] = (self.q[0] + 0.25 * chunk[t * 2]).clamp(-1.5, 1.5);
            self.q[1] = (self.q[1] + 0.25 * chunk[t * 2 + 1]).clamp(-1.5, 1.5);
        }

        self.step_in_ep += 1;
        let dx = self.q[0] - self.q_goal[0];
        let dy = self.q[1] - self.q_goal[1];
        let dist = (dx * dx + dy * dy).sqrt();
        let reward = 3.0 * (prev_dist - dist) + 0.5 * (1.0 - 0.5 * dist);
        let truncated = self.step_in_ep >= self.max_ep_chunks;

        Ok(EnvStep {
            obs: self.obs(),
            reward,
            terminated: false,
            truncated,
            info: MetricMap::new(),
        })
    }
}

struct GaussianActionChunkPolicy {
    obs_dim: usize,
    chunk_dim: usize,
    w: Vec<f32>,     // [chunk_dim * obs_dim]
    b: Vec<f32>,     // [chunk_dim]
    ref_w: Vec<f32>, // frozen pretrained BC/VLA prior
    ref_b: Vec<f32>,
    critic_w: Vec<f32>,
    critic_b: f32,
    sigma: f32,
    rng: PhiloxRng,
    generation: u64,
}

impl GaussianActionChunkPolicy {
    fn new(obs_dim: usize, chunk_dim: usize, seed: u64) -> Self {
        // Initialize bias near bounds with alternating sign across timesteps so exploration
        // exercises both joint-limit and slew-rate safety clamping while keeping mean gradients
        // well-aligned with the safe feasible region.
        let mut init_b = vec![0.0f32; chunk_dim];
        for (i, v) in init_b.iter_mut().enumerate() {
            let t = i / 2;
            let d = i % 2;
            *v = match (t % 2, d) {
                (0, 0) => -0.35,
                (0, 1) => 0.35,
                (1, 0) => 0.25,
                _ => -0.25,
            };
        }
        Self {
            obs_dim,
            chunk_dim,
            w: vec![0.0; chunk_dim * obs_dim],
            b: init_b,
            ref_w: vec![0.0; chunk_dim * obs_dim],
            ref_b: vec![0.0; chunk_dim],
            critic_w: vec![0.0; obs_dim],
            critic_b: 0.0,
            sigma: 0.22,
            rng: PhiloxRng::from_seed(seed, RngDomain::DATA_SHUFFLE),
            generation: 0,
        }
    }

    fn mean_with(&self, w: &[f32], b: &[f32], obs: &[f32]) -> Vec<f32> {
        let mut mu = Vec::with_capacity(self.chunk_dim);
        for c in 0..self.chunk_dim {
            let mut s = b[c];
            let row = c * self.obs_dim;
            for j in 0..self.obs_dim {
                s += w[row + j] * obs[j];
            }
            mu.push(s);
        }
        mu
    }

    fn log_prob_from_mean(&self, chunk: &[f32], mu: &[f32]) -> f32 {
        let mut acc = 0.0f64;
        let inv_s = 1.0 / (self.sigma as f64);
        let c = -(self.sigma as f64).ln() - 0.5 * (2.0 * PI).ln();
        for (&a, &m) in chunk.iter().zip(mu.iter()) {
            let z = ((a - m) as f64) * inv_s;
            acc += -0.5 * z * z + c;
        }
        acc as f32
    }

    fn critic_pred(&self, obs: &[f32]) -> f32 {
        let mut s = self.critic_b;
        for (&w, &x) in self.critic_w.iter().zip(obs.iter()) {
            s += w * x;
        }
        s
    }
}

impl ActionChunkPolicy for GaussianActionChunkPolicy {
    fn act_chunk(
        &mut self,
        obs: &[f32],
        horizon: usize,
        action_dim: usize,
    ) -> FrameworkResult<(Vec<f32>, f32, Option<f32>, f32)> {
        assert_eq!(horizon * action_dim, self.chunk_dim);
        let mu = self.mean_with(&self.w, &self.b, obs);
        let ref_mu = self.mean_with(&self.ref_w, &self.ref_b, obs);
        let mut chunk = Vec::with_capacity(self.chunk_dim);
        for &m in &mu {
            let z = sample_standard_normal(&mut self.rng) as f32;
            chunk.push(m + self.sigma * z);
        }
        let lp = self.log_prob_from_mean(&chunk, &mu);
        let ref_lp = self.log_prob_from_mean(&chunk, &ref_mu);
        let v = self.critic_pred(obs);
        Ok((chunk, lp, Some(ref_lp), v))
    }

    fn value(&self, obs: &[f32]) -> FrameworkResult<f32> {
        Ok(self.critic_pred(obs))
    }

    fn evaluate_chunk(
        &self,
        obs: &[f32],
        chunk: &[f32],
    ) -> FrameworkResult<(f32, Option<f32>, f32, f32)> {
        let mu = self.mean_with(&self.w, &self.b, obs);
        let ref_mu = self.mean_with(&self.ref_w, &self.ref_b, obs);
        let lp = self.log_prob_from_mean(chunk, &mu);
        let ref_lp = self.log_prob_from_mean(chunk, &ref_mu);
        let v = self.critic_pred(obs);
        let ent = (self.chunk_dim as f64
            * 0.5
            * (1.0 + (2.0 * PI * (self.sigma as f64).powi(2)).ln())) as f32;
        Ok((lp, Some(ref_lp), v, ent))
    }

    fn update_chunk_policy(
        &mut self,
        transitions: &[ActionChunkTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let n = transitions.len();
        if n == 0 {
            return Ok(0.0);
        }
        let mut grad_w = vec![0.0f32; self.w.len()];
        let mut grad_b = vec![0.0f32; self.b.len()];
        let mut grad_cw = vec![0.0f32; self.critic_w.len()];
        let mut grad_cb = 0.0f32;

        let inv_sigma_sq = 1.0 / (self.sigma * self.sigma);
        let vf_scale = (vf_coef / (n as f64)) as f32;

        for ((tr, &g_lp), &ret) in transitions
            .iter()
            .zip(log_prob_grads.iter())
            .zip(returns.iter())
        {
            let mu = self.mean_with(&self.w, &self.b, &tr.obs);
            for c in 0..self.chunk_dim {
                let d_mu = g_lp * (tr.action_chunk[c] - mu[c]) * inv_sigma_sq;
                grad_b[c] += d_mu;
                let row = c * self.obs_dim;
                for j in 0..self.obs_dim {
                    grad_w[row + j] += d_mu * tr.obs[j];
                }
            }
            let v = self.critic_pred(&tr.obs);
            let d_vf = vf_scale * (v - ret);
            for j in 0..self.obs_dim {
                grad_cw[j] += d_vf * tr.obs[j];
            }
            grad_cb += d_vf;
        }

        let w_len = grad_w.len();
        let b_len = grad_b.len();
        let cw_len = grad_cw.len();
        let mut actor_flat = Vec::with_capacity(w_len + b_len);
        actor_flat.extend_from_slice(&grad_w);
        actor_flat.extend_from_slice(&grad_b);

        let mut critic_flat = Vec::with_capacity(cw_len + 1);
        critic_flat.extend_from_slice(&grad_cw);
        critic_flat.push(grad_cb);

        let (actor_norm, critic_norm) = if let Some(max_n) = max_grad_norm {
            (
                clip_grad_norm_l2(&mut actor_flat, max_n),
                clip_grad_norm_l2(&mut critic_flat, max_n),
            )
        } else {
            (
                actor_flat
                    .iter()
                    .map(|&g| (g as f64) * (g as f64))
                    .sum::<f64>()
                    .sqrt(),
                critic_flat
                    .iter()
                    .map(|&g| (g as f64) * (g as f64))
                    .sum::<f64>()
                    .sqrt(),
            )
        };
        let grad_norm = (actor_norm * actor_norm + critic_norm * critic_norm).sqrt();

        let lr = learning_rate as f32;
        for i in 0..w_len {
            self.w[i] -= lr * actor_flat[i];
        }
        for i in 0..b_len {
            self.b[i] -= lr * actor_flat[w_len + i];
        }
        for i in 0..cw_len {
            self.critic_w[i] -= lr * critic_flat[i];
        }
        self.critic_b -= lr * critic_flat[cw_len];
        self.generation += 1;

        Ok(grad_norm)
    }

    fn weight_generation(&self) -> u64 {
        self.generation
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        let mut m = BTreeMap::new();
        m.insert("robotics.chunk_w".to_owned(), self.w.clone());
        m.insert("robotics.chunk_b".to_owned(), self.b.clone());
        Ok(m)
    }
}

/// Dyna / World-Action-Model synthetic action-chunk imaginer for the 2-DoF arm.
struct PlanarArmChunkWorldImaginer {
    horizon: usize,
    action_dim: usize,
    low: Vec<f32>,
    high: Vec<f32>,
    max_delta: f32,
    q_goal: [f32; 2],
}

impl ChunkWorldImaginer for PlanarArmChunkWorldImaginer {
    fn imagine_chunk_transitions(
        &mut self,
        start_obs: &[Vec<f32>],
        horizon_steps: usize,
        policy: &mut dyn ActionChunkPolicy,
    ) -> FrameworkResult<Vec<ActionChunkTransition>> {
        let mut out = Vec::with_capacity(start_obs.len() * horizon_steps);
        for obs0 in start_obs {
            let mut cur_obs = obs0.clone();
            let mut q = [cur_obs[0], cur_obs[1]];
            for _ in 0..horizon_steps {
                let (raw_chunk, raw_lp, raw_ref_lp, value) =
                    policy.act_chunk(&cur_obs, self.horizon, self.action_dim)?;
                let (safe_chunk, violations) = clamp_action_chunk_safe(
                    &raw_chunk,
                    self.horizon,
                    self.action_dim,
                    &self.low,
                    &self.high,
                    Some(self.max_delta),
                )?;
                let (exec_lp, exec_ref_lp) = if violations > 0 {
                    let (lp, rlp, _, _) = policy.evaluate_chunk(&cur_obs, &safe_chunk)?;
                    (lp, rlp.or(raw_ref_lp))
                } else {
                    (raw_lp, raw_ref_lp)
                };

                let prev_dx = q[0] - self.q_goal[0];
                let prev_dy = q[1] - self.q_goal[1];
                let prev_dist = (prev_dx * prev_dx + prev_dy * prev_dy).sqrt();
                for t in 0..self.horizon {
                    q[0] = (q[0] + 0.25 * safe_chunk[t * 2]).clamp(-1.5, 1.5);
                    q[1] = (q[1] + 0.25 * safe_chunk[t * 2 + 1]).clamp(-1.5, 1.5);
                }
                let next_obs = vec![q[0], q[1], self.q_goal[0] - q[0], self.q_goal[1] - q[1]];
                let dx = q[0] - self.q_goal[0];
                let dy = q[1] - self.q_goal[1];
                let dist = (dx * dx + dy * dy).sqrt();
                let pred_reward =
                    3.0 * (prev_dist - dist) + 0.5 * (1.0 - 0.5 * dist) - 0.1 * (violations as f32);

                out.push(ActionChunkTransition {
                    obs: cur_obs,
                    action_chunk: safe_chunk,
                    horizon: self.horizon,
                    action_dim: self.action_dim,
                    reward: pred_reward,
                    next_obs: next_obs.clone(),
                    terminated: false,
                    truncated: false,
                    log_prob: exec_lp,
                    ref_log_prob: exec_ref_lp,
                    value,
                    safety_violations: violations,
                    is_imagined: true,
                });
                cur_obs = next_obs;
            }
        }
        Ok(out)
    }
}

#[test]
fn robotics_chunk_ppo_enforces_safety_kl_anchor_and_dyna_wam_improves_return() {
    // 1. Verify clamp_action_chunk_safe rejects NaN/Inf cleanly.
    let nan_res = clamp_action_chunk_safe(
        &[0.0, f32::NAN, 0.1, 0.2],
        2,
        2,
        &[-0.4, -0.4],
        &[0.4, 0.4],
        Some(0.25),
    );
    assert!(matches!(nan_res, Err(FrameworkError::NumericalError(_))));

    // 2. Full RoboticsChunkPpoTrainer loop with safety bounds + BC/KL anchor + Dyna WAM.
    let env = TwoDofRobotReachChunkEnv::new();
    let policy = GaussianActionChunkPolicy::new(env.obs_dim(), env.chunk_horizon() * env.action_dim(), 303);
    let imaginer = PlanarArmChunkWorldImaginer {
        horizon: env.chunk_horizon(),
        action_dim: env.action_dim(),
        low: vec![-0.4, -0.4],
        high: vec![0.4, 0.4],
        max_delta: 0.25,
        q_goal: [0.8, -0.6],
    };
    let weight_bus = Arc::new(SynopPolicyWeightBus::new());
    let history = HistoryCallback::new();

    let cfg = RoboticsChunkPpoConfig {
        train: TrainConfig {
            learning_rate: 0.06,
            max_grad_norm: Some(1.0),
            seed: 77,
            weight_sync_every: Some(1),
            ..TrainConfig::default()
        },
        rollout_chunks: 16,
        ppo_epochs: 4,
        gamma: 0.96,
        gae_lambda: 0.92,
        clip_range: 0.2,
        vf_coef: 0.5,
        entropy_coef: 0.005,
        kl_beta: 0.02,
        kl_estimator: KlEstimator::K3,
        safety_penalty_coef: 0.1,
        enforce_safety_bounds: true,
        imagination_horizon: 2,
        imagined_loss_weight: 0.5,
    };

    let mut trainer = RoboticsChunkPpoTrainer::new(cfg, policy, env)
        .unwrap()
        .with_imaginer(Box::new(imaginer))
        .with_weight_sync(Arc::clone(&weight_bus) as Arc<dyn WeightSyncPort>)
        .with_callback(Arc::clone(&history) as Arc<dyn Callback>);

    let mut rewards = Vec::new();
    let mut total_violations = 0.0;
    let mut max_kl = 0.0f64;

    for step_idx in 1..=15 {
        let summary = trainer.train_step().unwrap();
        assert_eq!(summary.step, step_idx);
        assert!(summary.loss.is_finite());
        assert!(summary.grad_norm.is_finite() && summary.grad_norm > 0.0);

        let rew = summary.metrics.get("robotics/reward_mean").unwrap();
        let shaped = summary.metrics.get("robotics/shaped_reward_mean").unwrap();
        let viols = summary.metrics.get("robotics/safety_violations").unwrap();
        let real_c = summary.metrics.get("robotics/real_chunks").unwrap();
        let imag_c = summary.metrics.get("robotics/imagined_chunks").unwrap();
        let kl = summary.metrics.get("robotics/kl_anchor").unwrap();

        assert!(rew.is_finite() && shaped.is_finite());
        assert!(shaped <= rew + 1e-9);
        assert_eq!(real_c, 16.0);
        assert_eq!(imag_c, 32.0); // 16 seeds x horizon 2
        assert!(kl.is_finite() && kl >= 0.0);
        assert!(summary.metrics.get("robotics/policy_loss").unwrap().is_finite());
        assert!(summary.metrics.get("robotics/value_loss").unwrap().is_finite());
        assert!(summary.metrics.get("robotics/clip_fraction").unwrap().is_finite());
        assert!(summary.metrics.get("robotics/grad_norm").unwrap().is_finite());

        total_violations += viols;
        if kl > max_kl {
            max_kl = kl;
        }
        rewards.push(rew);
    }

    assert!(
        total_violations > 0.0,
        "safety bounds clamping must trigger on out-of-bounds initial chunks"
    );
    assert!(
        max_kl > 0.0 && max_kl.is_finite(),
        "pretrained BC/KL anchor must report strictly positive finite KL divergence"
    );
    let early_reward: f64 = rewards[..3].iter().sum::<f64>() / 3.0;
    let late_reward: f64 = rewards[12..].iter().sum::<f64>() / 3.0;
    assert!(
        late_reward > early_reward + 0.10,
        "RoboticsChunkPpoTrainer + Dyna WAM must improve robot reaching return: early={early_reward:.4}, late={late_reward:.4}"
    );
    assert_eq!(trainer.chunk_steps_total(), 15 * 16);
    assert_eq!(weight_bus.sync_count(), 15);
    assert_eq!(history.step_history().len(), 15);
}

// ============================================================================
// 3. Full L4 -> L5 (`UnifiedRuntimeHub`) -> L6 (`AgenticGrpoTrainer`) Loop Test
// ============================================================================

fn build_l45_hub_fixture() -> (
    Arc<ComputeContext>,
    Arc<UnifiedRuntimeHub>,
    ParamPathId,
    StateBranchId,
) {
    let ctx = ComputeContext::cpu(2).expect("CPU ComputeContext should initialize");
    let cfg = ModelConfig::simple_decoder(16, 16, 2, 2);

    let base_w = DenseTensor::from_f32_slice(
        &ctx,
        &[8, 16],
        &(0..128).map(|i| -0.8 - 0.002 * (i as f32)).collect::<Vec<_>>(),
    )
    .unwrap();
    let base_b = DenseTensor::from_f32_slice(&ctx, &[8], &[-1.0; 8]).unwrap();
    let lin = Arc::new(Linear {
        weight: base_w.clone(),
        bias: Some(base_b),
        in_features: 16,
        out_features: 8,
    });

    let inst = Arc::new(
        ModelGraphBuilder::new(cfg, ctx.device().handle())
            .unwrap()
            .add_unary_subnet(NetRole::BACKBONE, lin)
            .unwrap()
            .build()
            .unwrap(),
    );
    let weight_path_id = inst.unified_paths().id_of("backbone::weight").unwrap();

    let wb = Arc::new(
        WeightBufferBinder::new(Arc::clone(inst.registry()))
            .with_full_coverage(false)
            .bind_batch_tensors(&[(weight_path_id, base_w)], Vec::new(), 1)
            .unwrap(),
    );
    let adapter_bank =
        Arc::new(AdapterBank::new(Arc::clone(inst.registry()), wb, None, 16).unwrap());

    // Attach a real L4 CoW StateBank slot so branch fork/discard exercises O(1) CoW cloning.
    let ssm_tensor = DenseTensor::from_f32_slice(&ctx, &[1, 8], &[0.5; 8]).unwrap();
    let ssm_slot = ModelStateSlot::SsmRecurrent(SsmRecurrentState {
        hidden_state: ssm_tensor,
        conv_state: None,
        step_index: 0,
    });
    let state_bank = StateBank::empty(Arc::clone(inst.registry()))
        .with_slot(
            StateSlotKey::new(
                NetRole::BACKBONE,
                StateSlotId::new(1).unwrap(),
                ModelStateSlotKind::SsmRecurrent,
            ),
            ssm_slot,
        )
        .unwrap();

    let policy_coord = Arc::new(
        PolicySlotCoordinator::new(ctx.device().handle(), Arc::clone(&adapter_bank), None).unwrap(),
    );
    let cow_coord = Arc::new(CoWBranchCoordinator::new(state_bank));
    let hub = Arc::new(UnifiedRuntimeHub::new(policy_coord, cow_coord));

    let init_slot = build_adapter_slot_from_logits(&ctx, 1, weight_path_id, &[-1.0; 8]).unwrap();
    hub.policy_slots()
        .register_role_slot("tool_agent", init_slot)
        .unwrap();

    let root_branch = hub.create_root_branch("agentic_root").unwrap();
    (ctx, hub, weight_path_id, root_branch)
}

/// Encodes 8 per-token logit parameters directly into the first column of LoRA matrix `B` (`[8, 2]`)
/// with `A = [[1, 0, ...], [0, 0, ...]]` and `alpha = rank` (scaling 1.0), so the L4 `AdapterBank`
/// stores live trainable policy weights as real `DenseTensor`s.
fn build_adapter_slot_from_logits(
    ctx: &ComputeContext,
    slot_id_raw: u32,
    path_id: ParamPathId,
    token_weights: &[f32],
) -> FrameworkResult<AdapterSlot> {
    assert_eq!(token_weights.len(), 8);
    let id = AdapterSlotId::new(slot_id_raw)
        .ok_or_else(|| FrameworkError::WeightSyncError("invalid adapter slot id".to_owned()))?;
    let mut a_vals = vec![0.0f32; 2 * 16];
    a_vals[0] = 1.0;
    let mut b_vals = vec![0.0f32; 8 * 2];
    for r in 0..8 {
        b_vals[r * 2] = token_weights[r];
    }
    let a = DenseTensor::from_f32_slice(ctx, &[2, 16], &a_vals)
        .map_err(|e| FrameworkError::WeightSyncError(format!("A tensor: {e:?}")))?;
    let b = DenseTensor::from_f32_slice(ctx, &[8, 2], &b_vals)
        .map_err(|e| FrameworkError::WeightSyncError(format!("B tensor: {e:?}")))?;
    let lw = AdapterLayerWeights::new_lora(
        AdapterWeightSpec::lora(path_id, 2, 16, 8, 2.0, ScalarDType::F32),
        a,
        b,
    )
    .map_err(|e| FrameworkError::WeightSyncError(format!("AdapterLayerWeights: {e:?}")))?;
    AdapterSlot::new(
        id,
        "tool_agent_policy",
        AdapterKind::LoRa,
        NetRole::BACKBONE,
        vec![lw],
    )
    .map_err(|e| FrameworkError::WeightSyncError(format!("AdapterSlot: {e:?}")))
}

struct AgenticL45Provider {
    meta: CapabilityMetadata,
    adapter_bank: Arc<AdapterBank>,
    weight_path_id: ParamPathId,
    current_epoch: AtomicU64,
    fork_count: AtomicU64,
    discard_count: AtomicU64,
    ref_score_calls: AtomicU64,
    slot_updates: Mutex<Vec<(AdapterSlotId, u64)>>,
    seen_rollout_slots: Mutex<Vec<Option<AdapterSlotId>>>,
    seen_ref_slots: Mutex<Vec<Option<AdapterSlotId>>>,
}

impl AgenticL45Provider {
    fn new(adapter_bank: Arc<AdapterBank>, weight_path_id: ParamPathId) -> Arc<Self> {
        let meta = CapabilityMetadata::new("tool_agent_cap", CapabilityKind::ToolAgent)
            .with_policy_adapters(true)
            .with_cow_branching(true);
        Arc::new(Self {
            meta,
            adapter_bank,
            weight_path_id,
            current_epoch: AtomicU64::new(0),
            fork_count: AtomicU64::new(0),
            discard_count: AtomicU64::new(0),
            ref_score_calls: AtomicU64::new(0),
            slot_updates: Mutex::new(Vec::new()),
            seen_rollout_slots: Mutex::new(Vec::new()),
            seen_ref_slots: Mutex::new(Vec::new()),
        })
    }

    fn read_slot_token_weights(&self, ctx: &ComputeContext, slot_id: AdapterSlotId) -> Vec<f32> {
        let snap = self.adapter_bank.load_snapshot();
        let slot = snap.adapter(slot_id).expect("adapter slot must be resident");
        let lw = slot.layer(self.weight_path_id).expect("layer must exist");
        let b_vals = lw.lora_b.as_ref().expect("lora_b").to_f32_vec(ctx).unwrap();
        (0..8).map(|r| b_vals[r * 2]).collect()
    }

    fn read_frozen_base_token_weights(&self, ctx: &ComputeContext) -> Vec<f32> {
        let base_bank = self.adapter_bank.base_weights();
        let view = base_bank.get(self.weight_path_id).expect("base weight");
        let vals = view.to_f32_vec(ctx).unwrap();
        // First column of frozen base weight [8, 16] acts as 0-byte immutable reference logits.
        (0..8).map(|r| vals[r * 16]).collect()
    }
}

impl ServingCapabilityProvider for AgenticL45Provider {
    fn metadata(&self) -> &CapabilityMetadata {
        &self.meta
    }

    fn invoke(
        &self,
        ctx: &ComputeContext,
        req: &CapabilityInvokeRequest,
    ) -> ServeResult<CapabilityInvokeOutput> {
        if req.metadata.get("mode").map(String::as_str) == Some("score_ref") {
            assert!(
                req.policy_slot.is_none() && req.role_tag.is_none(),
                "score_ref MUST use 0-byte frozen base WeightBank (policy_slot=None, role_tag=None)"
            );
            self.ref_score_calls.fetch_add(1, Ordering::SeqCst);
            self.seen_ref_slots.lock().unwrap().push(req.policy_slot);
            let base_w = self.read_frozen_base_token_weights(ctx);
            let lps: Vec<f32> = req
                .token_ids
                .iter()
                .map(|&tid| base_w[(tid as usize) % base_w.len()])
                .collect();
            return Ok(CapabilityInvokeOutput {
                token_ids: req.token_ids.clone(),
                token_log_probs: lps,
                token_loss_mask: vec![1u8; req.token_ids.len()],
                continuous_output: Vec::new(),
                value_estimate: None,
                policy_epoch: 0,
                safety_clamped: false,
                metrics: BTreeMap::new(),
            });
        }

        // Rollout path: must arrive with resolved adapter slot + forked CoW branch.
        self.seen_rollout_slots.lock().unwrap().push(req.policy_slot);
        let slot_id = req.policy_slot.expect("role_tag must resolve to AdapterSlotId");
        assert!(req.branch_id.is_some(), "CoW branch_id must be attached to rollout");
        let w = self.read_slot_token_weights(ctx, slot_id);

        let group_idx: usize = req
            .metadata
            .get("group_index")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        // Tokens:
        // [0, 1] = Turn 0 assistant tokens (trainable: mask = 1)
        // [6, 7] = <tool_response> environment tokens (MASKED: mask = 0 -> exact 0.0 grad!)
        // [2, 3] or [4, 5] = Turn 1 assistant final answer (trainable: mask = 1)
        let response_ids = if group_idx % 2 == 0 {
            vec![0u32, 1, 6, 7, 2, 3]
        } else {
            vec![0u32, 1, 6, 7, 4, 5]
        };
        let token_log_probs: Vec<f32> = response_ids
            .iter()
            .map(|&tid| w[(tid as usize) % w.len()])
            .collect();
        let token_loss_mask = vec![1u8, 1, 0, 0, 1, 1];

        Ok(CapabilityInvokeOutput {
            token_ids: response_ids,
            token_log_probs,
            token_loss_mask,
            continuous_output: Vec::new(),
            value_estimate: None,
            policy_epoch: self.current_epoch.load(Ordering::Acquire),
            safety_clamped: false,
            metrics: BTreeMap::new(),
        })
    }

    fn on_policy_slot_updated(&self, slot_id: AdapterSlotId, new_epoch: u64) -> ServeResult<()> {
        self.current_epoch.store(new_epoch, Ordering::Release);
        self.slot_updates.lock().unwrap().push((slot_id, new_epoch));
        Ok(())
    }

    fn on_branch_fork(&self, _src: StateBranchId, _dst: StateBranchId) -> ServeResult<()> {
        self.fork_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn on_branch_discard(&self, _branch: StateBranchId) -> ServeResult<()> {
        self.discard_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct TabularAgenticPolicy {
    weights: Vec<f32>,
    generation: u64,
    last_grads: Vec<Vec<f32>>,
}

impl TabularAgenticPolicy {
    fn new() -> Self {
        Self {
            weights: vec![-1.0; 8],
            generation: 0,
            last_grads: Vec::new(),
        }
    }
}

impl PolicyBackend for TabularAgenticPolicy {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        Ok(samples
            .iter()
            .map(|s| {
                let ag = s.as_agentic().expect("agentic sample");
                ag.response_ids
                    .iter()
                    .map(|&tid| self.weights[(tid as usize) % self.weights.len()])
                    .collect()
            })
            .collect())
    }

    fn apply_step(
        &mut self,
        samples: &[RolloutSample],
        sample_grad_signals: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        self.last_grads = sample_grad_signals.to_vec();
        let mut grads = vec![0.0f32; self.weights.len()];
        for (s, sig) in samples.iter().zip(sample_grad_signals.iter()) {
            let ag = s.as_agentic().expect("agentic sample");
            for (&tid, &g) in ag.response_ids.iter().zip(sig.iter()) {
                grads[(tid as usize) % self.weights.len()] += g;
            }
        }
        let norm = if let Some(max_n) = max_grad_norm {
            clip_grad_norm_l2(&mut grads, max_n)
        } else {
            grads.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt()
        };
        for (w, g) in self.weights.iter_mut().zip(grads.iter()) {
            *w -= (learning_rate as f32) * *g;
        }
        self.generation += 1;
        Ok(norm)
    }

    fn weight_generation(&self) -> u64 {
        self.generation
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        let mut m = BTreeMap::new();
        m.insert("tool_agent.token_weights".to_owned(), self.weights.clone());
        Ok(m)
    }
}

#[test]
fn full_l4_l5_unified_hub_to_l6_agentic_grpo_closed_loop() {
    let (ctx, hub, weight_path_id, root_branch) = build_l45_hub_fixture();
    let provider = AgenticL45Provider::new(Arc::clone(hub.adapter_bank()), weight_path_id);
    hub.register_capability(
        "tool_agent_cap",
        Arc::clone(&provider) as Arc<dyn ServingCapabilityProvider>,
    )
    .unwrap();

    let rollout_backend = Arc::new(
        UnifiedHubRolloutBackend::new(Arc::clone(&hub), Arc::clone(&ctx), "tool_agent_cap")
            .with_role_tag("tool_agent")
            .with_root_branch(root_branch)
            .with_max_steps(16),
    );
    let ref_policy = Arc::new(UnifiedHubRefPolicy::new(
        Arc::clone(&hub),
        Arc::clone(&ctx),
        "tool_agent_cap",
    ));

    let sync_ctx = Arc::clone(&ctx);
    let weight_sync = Arc::new(UnifiedHubWeightSync::new(
        Arc::clone(&hub),
        "tool_agent",
        move |params, _gen| {
            let w = params
                .get("tool_agent.token_weights")
                .ok_or_else(|| FrameworkError::WeightSyncError("missing token_weights".to_owned()))?;
            build_adapter_slot_from_logits(&sync_ctx, 1, weight_path_id, w)
        },
    ));

    // Prompt 100 has mixed rewards (kept by DAPO); Prompt 200 has constant reward (dropped by DAPO).
    let reward_fn = Arc::new(FnReward::new("tool_verifier", |samples| {
        Ok(samples
            .iter()
            .map(|s| {
                if s.group_id == 200 {
                    RewardOutcome::scalar(1.0)
                } else {
                    let ag = s.as_agentic().unwrap();
                    let score = if ag.response_ids[4] == 2 { 1.0 } else { 0.0 };
                    RewardOutcome::scalar(score)
                }
            })
            .collect())
    }));

    let prompts = vec![
        RolloutPrompt::from_tokens(100, vec![10, 11]),
        RolloutPrompt::from_tokens(200, vec![12, 13]),
    ];

    // Part A: Run 3 closed-loop iterations with DAPO + CISPO + KL + atomic L4+L5 hot-swap.
    let cfg = AgenticGrpoConfig {
        train: TrainConfig {
            learning_rate: 0.25,
            max_grad_norm: Some(2.0),
            weight_sync_every: Some(1),
            ..TrainConfig::default()
        },
        group_size: 4,
        ppo_epochs: 1,
        clip_low: 0.2,
        clip_high: 0.28,
        kl_beta: 0.05,
        kl_estimator: KlEstimator::K3,
        surrogate: SurrogateObjective::Cispo,
        drop_zero_std_groups: true,
        ..AgenticGrpoConfig::default()
    };

    let mut trainer = AgenticGrpoTrainer::new(
        cfg,
        TabularAgenticPolicy::new(),
        rollout_backend.clone(),
        reward_fn.clone(),
    )
    .unwrap()
    .with_ref_policy(ref_policy.clone())
    .with_weight_sync(Arc::clone(&weight_sync) as Arc<dyn WeightSyncPort>);

    for iter in 1u64..=3 {
        let summary = trainer.train_step(&prompts).unwrap();
        assert_eq!(summary.step, iter as usize);
        assert_eq!(summary.weight_generation, iter);
        assert!(summary.loss.is_finite());
        assert!(summary.grad_norm.is_finite() && summary.grad_norm > 0.0);

        // DAPO kept group 100 and dropped zero-std group 200.
        assert_eq!(summary.metrics.get("agentic/active_groups"), Some(1.0));
        assert_eq!(
            summary.metrics.get("agentic/dropped_zero_std_groups"),
            Some(1.0)
        );
        // 4 samples in active group x 2 masked <tool_response> tokens = 8 masked tokens.
        assert_eq!(summary.metrics.get("agentic/masked_tokens"), Some(8.0));
        assert!(summary.metrics.get("rl/kl").unwrap().is_finite());

        // Strict <tool_response> zero-gradient enforcement:
        for sig in &trainer.policy().last_grads {
            assert_eq!(sig[2], 0.0, "masked <tool_response> token index 2 must have 0.0 grad");
            assert_eq!(sig[3], 0.0, "masked <tool_response> token index 3 must have 0.0 grad");
        }
        assert_eq!(trainer.policy().weights[6], -1.0, "tool token 6 weight must never move");
        assert_eq!(trainer.policy().weights[7], -1.0, "tool token 7 weight must never move");

        // Positive reward tokens [2, 3] move UP relative to negative reward tokens [4, 5].
        assert!(trainer.policy().weights[2] > trainer.policy().weights[4]);
        assert!(trainer.policy().weights[3] > trainer.policy().weights[5]);

        // Atomic L4+L5 hot-swap advanced both PolicySlotCoordinator and provider epoch!
        assert_eq!(hub.policy_slots().role_epoch("tool_agent"), Some(iter));
        assert_eq!(weight_sync.current_role_epoch(), Some(iter));
        assert_eq!(provider.current_epoch.load(Ordering::Acquire), iter);

        // Live L4 AdapterBank weights now match the trainer's updated weights!
        let live_w = provider.read_slot_token_weights(&ctx, AdapterSlotId::new(1).unwrap());
        for (a, b) in live_w.iter().zip(trainer.policy().weights.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    // Verify CoW branch fork & cleanup lifecycle (3 iters * 2 prompts * 4 group = 24 forks/discards).
    assert_eq!(provider.fork_count.load(Ordering::SeqCst), 24);
    assert_eq!(provider.discard_count.load(Ordering::SeqCst), 24);
    assert_eq!(
        hub.cow_branches().active_branches(),
        1,
        "only root branch should remain after rollout discard cleanup"
    );

    // Verify UnifiedHubRefPolicy invoked 0-byte frozen base WeightBank (4 active samples x 3 iters = 12).
    assert_eq!(provider.ref_score_calls.load(Ordering::SeqCst), 12);
    assert!(provider.seen_ref_slots.lock().unwrap().iter().all(Option::is_none));
    assert!(provider.seen_rollout_slots.lock().unwrap().iter().all(Option::is_some));
    assert_eq!(provider.slot_updates.lock().unwrap().len(), 3);

    // Part B: Verify GSPO surrogate also runs seamlessly over the same L4+L5 UnifiedRuntimeHub!
    let mut gspo_policy = TabularAgenticPolicy::new();
    gspo_policy.generation = 3; // Continue monotonic generation from epoch 3 -> 4.
    let gspo_cfg = AgenticGrpoConfig {
        train: TrainConfig {
            learning_rate: 0.2,
            weight_sync_every: Some(1),
            ..TrainConfig::default()
        },
        group_size: 4,
        surrogate: SurrogateObjective::Gspo,
        drop_zero_std_groups: true,
        ..AgenticGrpoConfig::default()
    };
    let mut gspo_trainer =
        AgenticGrpoTrainer::new(gspo_cfg, gspo_policy, rollout_backend, reward_fn)
            .unwrap()
            .with_ref_policy(ref_policy)
            .with_weight_sync(weight_sync);

    let gspo_summary = gspo_trainer.train_step(&prompts).unwrap();
    assert_eq!(gspo_summary.weight_generation, 4);
    assert_eq!(provider.current_epoch.load(Ordering::Acquire), 4);
    assert_eq!(gspo_trainer.policy().weights[6], -1.0);
    assert_eq!(gspo_trainer.policy().weights[7], -1.0);
    assert_eq!(hub.cow_branches().active_branches(), 1);
}
