//! End-to-end tests for Layer 6 `synop-framework` & `synop::rl` covering:
//! 1. All RL advantage estimators & loss kernels (LLM, Diffusion/Flow, Control, Offline RL)
//! 2. LLM TRL trainers (SFT, Reward, DPO/SimPO/ORPO/KTO, GRPO/Dr.GRPO/RLOO, PPO-RLHF)
//! 3. Live Layer 4/5 integration (`HotSwapWeightSync` -> `WeightHotSwapCoordinator` + `AdapterBank`)
//! 4. Image (`T=1`) & Video (`T>1`) Diffusion/Flow trainers (`FlowGrpoTrainer`, `DiffusionDpoTrainer`, `ReflTrainer`)
//! 5. General Control RL trainers (`EnvPpoTrainer`, `SacTrainer`, `DqnTrainer`)

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_framework::alignment::*;
use synop_framework::distill::*;
use synop_framework::rl::*;
use synop_framework::runtime::*;
use synop_framework::supervised::*;
use synop_framework::{
    clip_grad_norm_l2, CheckpointPort, FrameworkResult, GradAccumController, HistoryCallback,
    InMemoryCheckpointStore, MetricMap,
};
use synop_model::{
    AdapterBank, ModelConfig, ModelGraphBuilder, NetRole, WeightBufferBinder,
};
use synop_nn::{Linear, SplitMix64};
use synop_serve::WeightHotSwapCoordinator;

// ============================================================================
// Lightweight Learnable PolicyBackend for LLM & Diffusion/Flow E2E Tests
// ============================================================================

struct LinearLogProbPolicy {
    /// Per-token-id or per-slot learnable bias parameter (for deterministic gradient updates).
    weights: Vec<f32>,
    value_bias: f32,
    gen: u64,
    param_name: String,
}

impl LinearLogProbPolicy {
    fn new(size: usize, init: f32, param_name: &str) -> Self {
        Self {
            weights: vec![init; size],
            value_bias: 0.0,
            gen: 0,
            param_name: param_name.to_owned(),
        }
    }
}

impl PolicyBackend for LinearLogProbPolicy {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            match &s.payload {
                SamplePayload::Tokens(tok) => {
                    let lps = tok
                        .response_ids
                        .iter()
                        .map(|&tid| {
                            let idx = (tid as usize) % self.weights.len();
                            // Keep negative log-prob range for ORPO/SFT realism when weights <= 0
                            self.weights[idx]
                        })
                        .collect();
                    out.push(lps);
                }
                SamplePayload::Agentic(ag) => {
                    let lps = ag
                        .response_ids
                        .iter()
                        .map(|&tid| self.weights[(tid as usize) % self.weights.len()])
                        .collect();
                    out.push(lps);
                }
                SamplePayload::Denoising(den) => {
                    if !den.pred_velocity_or_eps.is_empty()
                        && den.step_log_probs.is_empty()
                    {
                        // Velocity/noise prediction mode (Diffusion-DPO / ReFL)
                        let pred = den
                            .pred_velocity_or_eps
                            .iter()
                            .enumerate()
                            .map(|(i, &base)| base + self.weights[i % self.weights.len()])
                            .collect();
                        out.push(pred);
                    } else {
                        // Step log-prob mode (Flow-GRPO / DDPO)
                        let lps = den
                            .step_log_probs
                            .iter()
                            .enumerate()
                            .map(|(t, &old)| old + self.weights[t % self.weights.len()])
                            .collect();
                        out.push(lps);
                    }
                }
                SamplePayload::Control(tr) => out.push(vec![tr.log_prob + self.weights[0]]),
                SamplePayload::ActionChunk(ac) => out.push(vec![ac.log_prob + self.weights[0]]),
                SamplePayload::Video(v) => out.push(
                    v.chunk_log_probs
                        .iter()
                        .enumerate()
                        .map(|(i, &lp)| lp + self.weights[i % self.weights.len()])
                        .collect(),
                ),
                SamplePayload::AudioLm(a) => out.push(
                    a.flatten_old_log_probs()
                        .iter()
                        .enumerate()
                        .map(|(i, &lp)| lp + self.weights[i % self.weights.len()])
                        .collect(),
                ),
                SamplePayload::WorldImagination(w) => out.push(w.log_probs.clone()),
            }
        }
        Ok(out)
    }

    fn compute_values(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(samples.len());
        for s in samples {
            match &s.payload {
                SamplePayload::Tokens(tok) => {
                    let vals = tok
                        .response_ids
                        .iter()
                        .map(|&tid| self.weights[(tid as usize) % self.weights.len()] + self.value_bias)
                        .collect();
                    out.push(vals);
                }
                _ => out.push(Vec::new()),
            }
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
        let mut grads = vec![0.0f32; self.weights.len()];
        for (s, sig) in samples.iter().zip(sample_grad_signals.iter()) {
            match &s.payload {
                SamplePayload::Tokens(tok) => {
                    for (&tid, &g) in tok.response_ids.iter().zip(sig.iter()) {
                        grads[(tid as usize) % self.weights.len()] += g;
                    }
                }
                SamplePayload::Agentic(ag) => {
                    for (&tid, &g) in ag.response_ids.iter().zip(sig.iter()) {
                        grads[(tid as usize) % self.weights.len()] += g;
                    }
                }
                SamplePayload::Denoising(_) => {
                    for (i, &g) in sig.iter().enumerate() {
                        grads[i % self.weights.len()] += g;
                    }
                }
                SamplePayload::Control(_)
                | SamplePayload::ActionChunk(_)
                | SamplePayload::WorldImagination(_) => {
                    if let Some(&g) = sig.first() {
                        grads[0] += g;
                    }
                }
                SamplePayload::Video(_) | SamplePayload::AudioLm(_) => {
                    for (i, &g) in sig.iter().enumerate() {
                        grads[i % self.weights.len()] += g;
                    }
                }
            }
        }
        let norm = if let Some(max_n) = max_grad_norm {
            clip_grad_norm_l2(&mut grads, max_n)
        } else {
            grads.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>().sqrt()
        };
        let lr = learning_rate as f32;
        for (w, g) in self.weights.iter_mut().zip(grads.iter()) {
            *w -= lr * *g;
        }
        self.gen += 1;
        Ok(norm)
    }

    fn weight_generation(&self) -> u64 {
        self.gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        let mut map = BTreeMap::new();
        map.insert(self.param_name.clone(), self.weights.clone());
        Ok(map)
    }
}

// ============================================================================
// 1. Advantage Estimators & Loss Kernels Unit Suite
// ============================================================================

#[test]
fn all_advantage_estimators_and_loss_kernels_are_finite_and_accurate() {
    // GRPO vs Dr.GRPO vs RLOO
    let gids = [10, 10, 10, 10, 20, 20];
    let rewards = [1.0, 0.0, 0.0, 0.0, 0.8, 0.2];
    let a_grpo = GrpoGroupNormalizer::standard().compute(&gids, &rewards).unwrap();
    let a_dr = GrpoGroupNormalizer::dr_grpo().compute(&gids, &rewards).unwrap();
    let a_rloo = RlooEstimator.compute(&gids, &rewards).unwrap();
    assert!(a_grpo[0] > 0.0 && a_grpo[1] < 0.0);
    assert!((a_dr[0] - 0.75).abs() < 1e-5);
    assert!((a_rloo[0] - 1.0).abs() < 1e-5); // 1.0 - (0+0+0)/3 = 1.0

    // GAE + MC + n-step TD
    let gae = GaeEstimator::default()
        .compute(&[1.0, 0.0, 2.0], &[0.5, 0.4, 0.3], &[false, false, true], 0.0)
        .unwrap();
    assert_eq!(gae.advantages.len(), 3);
    assert!(gae.returns.iter().all(|v| v.is_finite()));
    let mc = monte_carlo_returns(&[1.0, 1.0, 1.0], &[false, false, true], 0.5).unwrap();
    assert!((mc[0] - 1.75).abs() < 1e-5);
    let td2 = n_step_td_targets(&[1.0, 2.0, 3.0], &[false, false, true], &[10.0, 10.0, 10.0], 0.5, 2)
        .unwrap();
    assert!((td2[0] - (1.0 + 0.5 * 2.0 + 0.25 * 10.0)).abs() < 1e-5);

    // Schulman KL K3 >= 0
    assert!(kl_divergence(-1.2, -0.7, KlEstimator::K3) >= 0.0);
    assert!(kl_divergence(-0.7, -1.2, KlEstimator::K3) >= 0.0);
    assert!(kl_divergence(-1.0, -1.0, KlEstimator::K3).abs() < 1e-12);

    // DPO variants: Sigmoid, IPO, cDPO, SimPO, ORPO, KTO, Bradley-Terry
    for kind in [
        DpoLossKind::Sigmoid,
        DpoLossKind::Ipo,
        DpoLossKind::Cdpo { label_smoothing: 0.1 },
        DpoLossKind::SimPo { gamma: 0.5 },
    ] {
        let out = dpo_loss(
            &[-0.4, -0.5],
            &[-1.5, -1.2],
            Some(&[-0.8, -0.8]),
            Some(&[-0.9, -0.9]),
            0.2,
            kind,
        )
        .unwrap();
        assert!(out.loss.is_finite() && out.accuracy == 1.0);
    }
    let orpo = orpo_loss(&[-0.3, -0.4], &[-1.8, -1.5], 0.2).unwrap();
    assert!(orpo.loss.is_finite() && orpo.accuracy == 1.0);
    let (kto_l, kto_g) = kto_loss(&[-0.5, -1.5], &[-0.9, -0.9], &[true, false], 0.1, 1.0, 1.0).unwrap();
    assert!(kto_l.is_finite() && kto_g.len() == 2);
    let bt = bradley_terry_reward_loss(&[2.0, 1.0], &[0.5, -0.5], 0.1).unwrap();
    assert!(bt.loss.is_finite() && bt.accuracy == 1.0);

    // Offline RL: CQL & IQL + TD3
    let cql = cql_conservative_penalty(&[vec![1.0, 2.0, 0.5], vec![0.2, 0.1]], &[1.0, 0.2], 0.5).unwrap();
    assert!(cql.is_finite() && cql > 0.0);
    let iql = iql_expectile_loss(&[2.0, 0.5], &[1.0, 1.0], 0.7).unwrap();
    assert!(iql.is_finite() && iql > 0.0);
    assert!(td3_actor_loss(&[1.0, 3.0]).unwrap() == -2.0);

    // GradAccumController sanity
    let mut ga = GradAccumController::new(3);
    assert!(!ga.record_micro_step());
    assert!(!ga.record_micro_step());
    assert!(ga.record_micro_step());
    assert_eq!(ga.optimizer_step(), 1);
}

// ============================================================================
// 2. LLM TRL Trainers (SFT, Reward, DPO/ORPO/KTO, GRPO, PPO) + L5 HotSwap
// ============================================================================

struct ToyTokenRolloutBackend;

impl RolloutBackend for ToyTokenRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        let mut out = Vec::new();
        let mut sid = 1u64;
        for p in prompts {
            for g in 0..group_size {
                // Good completions emit token 1, bad completions emit token 2
                let resp = if g % 2 == 0 { vec![1, 1, 1] } else { vec![2, 2, 2] };
                out.push(RolloutSample::tokens(
                    sid,
                    p.prompt_id,
                    TokenRollout {
                        prompt_ids: p.token_ids.clone(),
                        response_ids: resp,
                        old_log_probs: vec![-1.0, -1.0, -1.0],
                        ref_log_probs: Some(vec![-1.0, -1.0, -1.0]),
                        values: Some(vec![0.0, 0.0, 0.0]),
                        finish_reason: "eos".to_owned(),
                    },
                ));
                sid += 1;
            }
        }
        Ok(out)
    }
}

#[test]
fn llm_sft_reward_dpo_grpo_ppo_and_l5_hotswap_e2e() {
    // --- A. SFT Trainer with Checkpointing & Callbacks ---
    let hist = HistoryCallback::new();
    let ckpt = InMemoryCheckpointStore::new();
    let mut sft_cfg = SftConfig::default();
    sft_cfg.train.learning_rate = 0.2;
    sft_cfg.train.checkpoint_every = Some(2);
    let mut sft = SftTrainer::new(sft_cfg, LinearLogProbPolicy::new(4, -2.0, "lm.bias"))
        .unwrap()
        .with_callback(hist.clone())
        .with_checkpoint_port(ckpt.clone());

    let sft_batch = vec![SftSample {
        input_ids: vec![0, 1, 2],
        target_ids: vec![0, 1, 2],
        loss_mask: vec![false, true, true],
    }];
    let s1 = sft.train_step(&sft_batch).unwrap();
    let s2 = sft.train_step(&sft_batch).unwrap();
    assert!(s2.loss < s1.loss, "SFT masked CE loss must decrease");
    assert_eq!(ckpt.list_tags().unwrap(), vec!["sft_step_2"]);
    assert_eq!(hist.step_history().len(), 2);

    // --- B. Reward Model Trainer (Bradley-Terry) ---
    let mut rm_cfg = RewardConfig::default();
    rm_cfg.train.learning_rate = 0.3;
    let mut rm = RewardTrainer::new(rm_cfg, LinearLogProbPolicy::new(4, 0.0, "rm.bias")).unwrap();
    let pairs = vec![PreferencePair {
        prompt_id: 1,
        chosen: TokenRollout {
            prompt_ids: vec![0],
            response_ids: vec![1, 1],
            old_log_probs: vec![-1.0, -1.0],
            ref_log_probs: None,
            values: None,
            finish_reason: "eos".to_owned(),
        },
        rejected: TokenRollout {
            prompt_ids: vec![0],
            response_ids: vec![2, 2],
            old_log_probs: vec![-1.0, -1.0],
            ref_log_probs: None,
            values: None,
            finish_reason: "eos".to_owned(),
        },
    }];
    let r1 = rm.train_step(&pairs).unwrap();
    let r2 = rm.train_step(&pairs).unwrap();
    assert!(r2.loss < r1.loss, "Bradley-Terry RM loss must decrease");
    assert!(r2.metrics.get("rm/margin").unwrap() > r1.metrics.get("rm/margin").unwrap());

    // --- C. DPO + KTO Trainer ---
    let mut dpo_cfg = DpoConfig::default();
    dpo_cfg.train.learning_rate = 0.5;
    dpo_cfg.beta = 0.5;
    let mut dpo = DpoTrainer::new(
        dpo_cfg,
        LinearLogProbPolicy::new(4, -1.0, "dpo.bias"),
        Some(Arc::new(CachedRefPolicy)),
    )
    .unwrap();
    let d1 = dpo.train_step(&pairs).unwrap();
    let d2 = dpo.train_step(&pairs).unwrap();
    assert!(d2.loss < d1.loss, "DPO loss must decrease");
    assert!(d2.metrics.get("dpo/margin").unwrap() > 0.0);

    let kto_batch = vec![
        KtoSample { prompt_id: 1, sample: pairs[0].chosen.clone(), desirable: true },
        KtoSample { prompt_id: 1, sample: pairs[0].rejected.clone(), desirable: false },
    ];
    let kto_sum = dpo.train_kto_step(&kto_batch).unwrap();
    assert!(kto_sum.loss.is_finite());

    // --- D. GRPO Trainer + CompositeReward + REAL L3/L4/L5 WeightHotSwapCoordinator ---
    let ctx = ComputeContext::cpu(1).unwrap();
    let mut rng = SplitMix64::new(42);
    let linear = Arc::new(Linear::new_with_bias(&ctx, 4, 4, &mut rng).unwrap());
    let model_cfg = ModelConfig::simple_decoder(16, 4, 1, 1);
    let inst = ModelGraphBuilder::new(model_cfg, ctx.device().handle())
        .unwrap()
        .add_unary_subnet(NetRole::BACKBONE, linear)
        .unwrap()
        .build()
        .unwrap();
    let registry = Arc::clone(inst.registry());
    let path_reg = registry.path_registry();
    let mut initial_bindings = Vec::new();
    let mut bias_param_name = String::new();
    for desc in path_reg.params() {
        let vals = vec![-1.0f32; desc.numel];
        let t = DenseTensor::from_f32_slice(&ctx, &desc.shape, &vals).unwrap();
        if desc.numel == 4 {
            bias_param_name = desc.canonical_path.to_string();
        }
        initial_bindings.push((desc.id, t));
    }
    assert!(!bias_param_name.is_empty(), "Linear layer must expose 4-elem bias param");
    let bank = Arc::new(
        WeightBufferBinder::new(Arc::clone(&registry))
            .with_freeze_readonly(false)
            .bind_batch_tensors(&initial_bindings, Vec::new(), 1)
            .unwrap(),
    );
    let adapter_bank = Arc::new(AdapterBank::new(Arc::clone(&registry), bank, None, 4).unwrap());
    let hot_swap_coord = WeightHotSwapCoordinator::new(ctx.device().handle(), Arc::clone(&adapter_bank), None);
    let initial_serve_gen = hot_swap_coord.current_weight_gen();
    let weight_sync = Arc::new(HotSwapWeightSync::new(
        Arc::clone(&hot_swap_coord),
        Arc::clone(&adapter_bank),
        Arc::clone(&ctx),
    ));

    let mut comp_reward = CompositeReward::new();
    comp_reward
        .add(
            1.0,
            Arc::new(FnReward::new("token_verifier", |samples| {
                Ok(samples
                    .iter()
                    .map(|s| {
                        let score = if s.as_tokens().unwrap().response_ids[0] == 1 {
                            1.0
                        } else {
                            0.0
                        };
                        RewardOutcome::scalar(score)
                    })
                    .collect())
            })),
        )
        .unwrap();

    let mut grpo_cfg = GrpoConfig::default();
    grpo_cfg.train.learning_rate = 0.2;
    grpo_cfg.group_size = 4;
    let grpo_hist = HistoryCallback::new();
    let mut grpo = GrpoTrainer::new(
        grpo_cfg,
        LinearLogProbPolicy::new(4, -1.0, &bias_param_name),
        Arc::new(ToyTokenRolloutBackend),
        Arc::new(comp_reward),
    )
    .unwrap()
    .with_ref_policy(Arc::new(CachedRefPolicy))
    .with_weight_sync(weight_sync)
    .with_callback(grpo_hist.clone());

    let prompts = vec![RolloutPrompt::from_tokens(1, vec![10, 11])];
    let g_step = grpo.train_step(&prompts).unwrap();
    assert!(g_step.loss.is_finite());
    assert!(
        hot_swap_coord.current_weight_gen() > initial_serve_gen,
        "L5 WeightHotSwapCoordinator generation must advance after GRPO sync"
    );
    assert_eq!(grpo_hist.sync_history().len(), 1);
    // Token 1 (reward 1.0) log-prob bias must increase relative to Token 2 (reward 0.0)!
    assert!(grpo.policy().weights[1] > grpo.policy().weights[2]);

    // --- E. PPO-RLHF Trainer ---
    let ppo_reward = Arc::new(FnReward::new("scalar_rm", |samples| {
        Ok(samples.iter().map(|_| RewardOutcome::scalar(1.0)).collect())
    }));
    let mut ppo = PpoTrainer::new(
        PpoConfig::default(),
        LinearLogProbPolicy::new(4, -1.0, "ppo.bias"),
        Arc::new(ToyTokenRolloutBackend),
        ppo_reward,
    )
    .unwrap()
    .with_ref_policy(Arc::new(CachedRefPolicy))
    .with_weight_sync(Arc::new(NoOpWeightSync));
    let ppo_sum = ppo.train_step(&prompts).unwrap();
    assert!(ppo_sum.loss.is_finite());
}

// ============================================================================
// 3. Image (T=1) & Video (T>1) Diffusion / Flow RL Trainers E2E
// ============================================================================

struct ToyDiffusionRollout {
    num_frames: usize,
}

impl RolloutBackend for ToyDiffusionRollout {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        let mut out = Vec::new();
        let mut sid = 1u64;
        for p in prompts {
            for g in 0..group_size {
                let quality = if g % 2 == 0 { 1.0 } else { -1.0 };
                let traj = DenoisingTrajectory {
                    latent_shape: [1, self.num_frames, 4, 8, 8],
                    timesteps: vec![1.0, 0.75, 0.5, 0.25],
                    step_log_probs: vec![-0.8, -0.7, -0.6, -0.5],
                    step_ref_log_probs: Some(vec![-0.8, -0.7, -0.6, -0.5]),
                    step_weights: None,
                    pred_velocity_or_eps: Vec::new(),
                    ref_velocity_or_eps: None,
                    target_velocity_or_eps: Vec::new(),
                    final_sample: vec![quality; self.num_frames * 4],
                    prompt_embedding: p.conditioning.clone(),
                };
                out.push(RolloutSample::denoising(sid, p.prompt_id, traj));
                sid += 1;
            }
        }
        Ok(out)
    }
}

struct ToyDiffReward;

impl DifferentiableReward for ToyDiffReward {
    fn score_and_grad(
        &self,
        _traj: &DenoisingTrajectory,
        pred: &[f32],
    ) -> FrameworkResult<(f32, Vec<f32>)> {
        // Reward = -0.5 * ||pred - 1.0||^2  =>  d(reward)/d(pred) = -(pred - 1.0)
        let mut r = 0.0f32;
        let mut g = Vec::with_capacity(pred.len());
        for &x in pred {
            let d = x - 1.0;
            r += -0.5 * d * d;
            g.push(-d);
        }
        Ok((r / (pred.len() as f32), g.into_iter().map(|v| v / (pred.len() as f32)).collect()))
    }
}

#[test]
fn image_and_video_diffusion_flow_grpo_dpo_refl_e2e() {
    // --- A. Flow-GRPO on Image (T=1) and Video (T=4) ---
    let aesthetic_reward: Arc<dyn RewardFn> = Arc::new(FnReward::new("aesthetic_and_motion", |samples| {
        Ok(samples
            .iter()
            .map(|s| {
                let d = s.as_denoising().unwrap();
                let mean = d.final_sample.iter().sum::<f32>() / (d.final_sample.len() as f32);
                RewardOutcome::scalar(mean)
            })
            .collect())
    }));

    for (num_frames, expected_video_ratio) in [(1usize, 0.0), (4usize, 1.0)] {
        let mut cfg = FlowGrpoConfig::default();
        cfg.video_early_step_boost = 1.5;
        let mut trainer = FlowGrpoTrainer::new(
            cfg,
            LinearLogProbPolicy::new(4, 0.0, "dit.step_bias"),
            Arc::new(ToyDiffusionRollout { num_frames }),
            Arc::clone(&aesthetic_reward),
        )
        .unwrap()
        .with_ref_policy(Arc::new(CachedRefPolicy));

        let prompts = vec![RolloutPrompt::from_conditioning(1, vec![0.1, 0.2, 0.3])];
        let step = trainer.train_step(&prompts).unwrap();
        assert!(step.loss.is_finite());
        assert_eq!(step.metrics.get("flow_grpo/video_ratio").unwrap(), expected_video_ratio);
        assert_eq!(step.metrics.get("flow_grpo/mean_frames").unwrap(), num_frames as f64);
    }

    // --- B. Diffusion-DPO / Flow-DPO on Video Latent Pairs ---
    let mut ddpo_cfg = DiffusionDpoConfig::default();
    ddpo_cfg.train.learning_rate = 0.2;
    ddpo_cfg.beta = 5.0;
    let mut ddpo = DiffusionDpoTrainer::new(
        ddpo_cfg,
        LinearLogProbPolicy::new(4, 0.0, "video_dit.vel_bias"),
    )
    .unwrap();
    let video_pair = PreferencePair {
        prompt_id: 1,
        chosen: DenoisingTrajectory {
            latent_shape: [1, 4, 2, 2, 2],
            timesteps: vec![0.5],
            step_log_probs: Vec::new(),
            step_ref_log_probs: None,
            step_weights: None,
            pred_velocity_or_eps: vec![0.0, 0.0, 0.0, 0.0],
            ref_velocity_or_eps: Some(vec![0.0, 0.0, 0.0, 0.0]),
            target_velocity_or_eps: vec![1.0, 1.0, 1.0, 1.0],
            final_sample: Vec::new(),
            prompt_embedding: Vec::new(),
        },
        rejected: DenoisingTrajectory {
            latent_shape: [1, 4, 2, 2, 2],
            timesteps: vec![0.5],
            step_log_probs: Vec::new(),
            step_ref_log_probs: None,
            step_weights: None,
            pred_velocity_or_eps: vec![0.0, 0.0, 0.0, 0.0],
            ref_velocity_or_eps: Some(vec![0.0, 0.0, 0.0, 0.0]),
            target_velocity_or_eps: vec![-1.0, -1.0, -1.0, -1.0],
            final_sample: Vec::new(),
            prompt_embedding: Vec::new(),
        },
    };
    let s1 = ddpo.train_step(&[video_pair.clone()]).unwrap();
    let s2 = ddpo.train_step(&[video_pair]).unwrap();
    assert!(s2.loss < s1.loss, "Diffusion-DPO loss must decrease");
    assert!(s2.metrics.get("diffusion_dpo/margin").unwrap() > 0.0);

    // --- C. ReFL Direct Differentiable Reward Optimization ---
    let mut refl_cfg = ReflConfig::default();
    refl_cfg.train.learning_rate = 0.5;
    refl_cfg.anchor_weight = 0.05;
    let mut refl = ReflTrainer::new(
        refl_cfg,
        LinearLogProbPolicy::new(4, 0.0, "dit.refl_bias"),
        Arc::new(ToyDiffReward),
    )
    .unwrap();
    let traj = DenoisingTrajectory {
        latent_shape: [1, 1, 4, 4, 4],
        timesteps: vec![0.1],
        step_log_probs: Vec::new(),
        step_ref_log_probs: None,
        step_weights: None,
        pred_velocity_or_eps: vec![0.0; 4],
        ref_velocity_or_eps: Some(vec![0.0; 4]),
        target_velocity_or_eps: vec![1.0; 4],
        final_sample: vec![0.0; 4],
        prompt_embedding: Vec::new(),
    };
    let r1 = refl.train_step(&[traj.clone()]).unwrap();
    let r2 = refl.train_step(&[traj]).unwrap();
    assert!(
        r2.metrics.get("refl/reward_mean").unwrap() > r1.metrics.get("refl/reward_mean").unwrap(),
        "ReFL must increase differentiable reward"
    );
}

// ============================================================================
// 4. General Control RL Trainers (EnvPPO, SAC, Double-DQN) E2E
// ============================================================================

/// 2-action contextual bandit env: obs = [sign], reward = +1 if action matches (sign > 0 ? 1 : 0).
struct ContextualSignEnv {
    sign: f32,
    steps: usize,
}

impl ContextualSignEnv {
    fn new() -> Self {
        Self { sign: 1.0, steps: 0 }
    }
}

impl Env for ContextualSignEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(1)
    }
    fn action_space(&self) -> ActionSpace {
        ActionSpace::Discrete(2)
    }
    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        self.steps = 0;
        self.sign = if seed.unwrap_or(0) % 2 == 0 { 1.0 } else { -1.0 };
        Ok(vec![self.sign])
    }
    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let a = action.as_discrete().unwrap();
        let target = if self.sign > 0.0 { 1 } else { 0 };
        let reward = if a == target { 1.0 } else { -1.0 };
        self.steps += 1;
        self.sign = -self.sign;
        Ok(EnvStep {
            obs: vec![self.sign],
            reward,
            terminated: self.steps >= 8,
            truncated: false,
            info: MetricMap::new(),
        })
    }
}

/// Linear softmax actor-critic for ContextualSignEnv.
struct ToyDiscreteActorCritic {
    theta: [f32; 2], // logits = [obs[0] * theta[0], obs[0] * theta[1]]
    v_w: f32,
    rng_state: u64,
    gen: u64,
}

impl ToyDiscreteActorCritic {
    fn new() -> Self {
        Self {
            theta: [0.0, 0.0],
            v_w: 0.0,
            rng_state: 12345,
            gen: 0,
        }
    }

    fn probs(&self, x: f32) -> [f32; 2] {
        let l0 = (x * self.theta[0]) as f64;
        let l1 = (x * self.theta[1]) as f64;
        let m = l0.max(l1);
        let e0 = (l0 - m).exp();
        let e1 = (l1 - m).exp();
        let s = e0 + e1;
        [(e0 / s) as f32, (e1 / s) as f32]
    }
}

impl ControlActorCritic for ToyDiscreteActorCritic {
    fn act(&mut self, obs: &[f32]) -> FrameworkResult<ActorCriticAction> {
        let p = self.probs(obs[0]);
        self.rng_state = self.rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((self.rng_state >> 33) as f32) / ((1u32 << 31) as f32);
        let a = if u < p[0] { 0 } else { 1 };
        Ok(ActorCriticAction {
            action: Action::Discrete(a),
            log_prob: p[a].max(1e-7).ln(),
            value: self.v_w * obs[0],
        })
    }

    fn value(&self, obs: &[f32]) -> FrameworkResult<f32> {
        Ok(self.v_w * obs[0])
    }

    fn evaluate(&self, obs: &[f32], action: &Action) -> FrameworkResult<ActorCriticEval> {
        let a = action.as_discrete().unwrap();
        let p = self.probs(obs[0]);
        let ent = -(p[0].max(1e-7) * p[0].max(1e-7).ln() + p[1].max(1e-7) * p[1].max(1e-7).ln());
        Ok(ActorCriticEval {
            log_prob: p[a].max(1e-7).ln(),
            value: self.v_w * obs[0],
            entropy: ent,
        })
    }

    fn update(
        &mut self,
        transitions: &[EnvTransition],
        log_prob_grads: &[f32],
        returns: &[f32],
        vf_coef: f64,
        learning_rate: f64,
        _max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let mut g_theta = [0.0f64; 2];
        let mut g_v = 0.0f64;
        let inv_n = 1.0 / (transitions.len().max(1) as f64);
        for ((tr, &g_lp), &ret) in transitions
            .iter()
            .zip(log_prob_grads.iter())
            .zip(returns.iter())
        {
            let x = tr.obs[0] as f64;
            let a = tr.action.as_discrete().unwrap();
            let p = self.probs(tr.obs[0]);
            // d(log p_a) / d(theta_k) = ((k == a) - p_k) * x
            for k in 0..2 {
                let ind = if k == a { 1.0 } else { 0.0 };
                g_theta[k] += (g_lp as f64) * (ind - (p[k] as f64)) * x;
            }
            let v_pred = (self.v_w as f64) * x;
            g_v += vf_coef * (v_pred - (ret as f64)) * x * inv_n;
        }
        self.theta[0] -= (learning_rate * g_theta[0]) as f32;
        self.theta[1] -= (learning_rate * g_theta[1]) as f32;
        self.v_w -= (learning_rate * g_v) as f32;
        self.gen += 1;
        Ok((g_theta[0].powi(2) + g_theta[1].powi(2) + g_v.powi(2)).sqrt())
    }

    fn weight_generation(&self) -> u64 {
        self.gen
    }
}

/// 1D Continuous target tracking env: reward = -(a - obs[0])^2.
struct ContinuousTrackEnv {
    target: f32,
    steps: usize,
}

impl Env for ContinuousTrackEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(1)
    }
    fn action_space(&self) -> ActionSpace {
        ActionSpace::Box { low: vec![-2.0], high: vec![2.0] }
    }
    fn reset(&mut self, seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        self.steps = 0;
        self.target = if seed.unwrap_or(0) % 2 == 0 { 0.5 } else { -0.5 };
        Ok(vec![self.target])
    }
    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let a = action.as_continuous().unwrap()[0];
        let diff = a - self.target;
        self.steps += 1;
        Ok(EnvStep {
            obs: vec![self.target],
            reward: -(diff * diff),
            terminated: self.steps >= 5,
            truncated: false,
            info: MetricMap::new(),
        })
    }
}

struct ToySacAgent {
    actor_w: f32,
    q1_w: f32,
    q2_w: f32,
    tq1_w: f32,
    tq2_w: f32,
    gen: u64,
}

impl ToySacAgent {
    fn new() -> Self {
        Self {
            actor_w: 0.0,
            q1_w: 0.1,
            q2_w: 0.1,
            tq1_w: 0.1,
            tq2_w: 0.1,
            gen: 0,
        }
    }
}

impl SacAgentBackend for ToySacAgent {
    fn sample_action(&mut self, obs: &[f32], _deterministic: bool) -> FrameworkResult<SacActorSample> {
        let a = (self.actor_w * obs[0]).clamp(-2.0, 2.0);
        Ok(SacActorSample {
            action: vec![a],
            log_prob: -0.5,
        })
    }
    fn eval_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let feat = -(action[0] - obs[0]).powi(2);
        Ok((self.q1_w * feat, self.q2_w * feat))
    }
    fn eval_target_q_pair(&self, obs: &[f32], action: &[f32]) -> FrameworkResult<(f32, f32)> {
        let feat = -(action[0] - obs[0]).powi(2);
        Ok((self.tq1_w * feat, self.tq2_w * feat))
    }
    fn update_critics(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let mut g1 = 0.0f64;
        let mut g2 = 0.0f64;
        let inv_n = 1.0 / (transitions.len().max(1) as f64);
        for ((tr, &tgt), &w) in transitions.iter().zip(targets.iter()).zip(is_weights.iter()) {
            let feat = -(tr.action.as_continuous().unwrap()[0] - tr.obs[0]).powi(2) as f64;
            g1 += (w as f64) * ((self.q1_w as f64) * feat - (tgt as f64)) * feat * inv_n;
            g2 += (w as f64) * ((self.q2_w as f64) * feat - (tgt as f64)) * feat * inv_n;
        }
        self.q1_w -= (learning_rate * g1) as f32;
        self.q2_w -= (learning_rate * g2) as f32;
        self.gen += 1;
        Ok((g1 * g1 + g2 * g2).sqrt())
    }
    fn update_actor(
        &mut self,
        obs_batch: &[Vec<f32>],
        _alpha: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let mut g = 0.0f64;
        let inv_n = 1.0 / (obs_batch.len().max(1) as f64);
        let q_scale = (self.q1_w.min(self.q2_w)).max(0.1) as f64;
        for obs in obs_batch {
            let x = obs[0] as f64;
            let a = (self.actor_w as f64) * x;
            // d(-(q_scale * -(a - x)^2)) / d(actor_w) = 2 * q_scale * (a - x) * x
            g += 2.0 * q_scale * (a - x) * x * inv_n;
        }
        self.actor_w -= (learning_rate * g) as f32;
        Ok(g.abs())
    }
    fn soft_update_targets(&mut self, tau: f64) -> FrameworkResult<()> {
        let t = tau as f32;
        self.tq1_w = t * self.q1_w + (1.0 - t) * self.tq1_w;
        self.tq2_w = t * self.q2_w + (1.0 - t) * self.tq2_w;
        Ok(())
    }
    fn weight_generation(&self) -> u64 {
        self.gen
    }
}

struct ToyDqnAgent {
    w: [f32; 2],
    target_w: [f32; 2],
    gen: u64,
}

impl ToyDqnAgent {
    fn new() -> Self {
        Self {
            w: [0.0, 0.0],
            target_w: [0.0, 0.0],
            gen: 0,
        }
    }
}

impl DqnAgentBackend for ToyDqnAgent {
    fn q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        Ok(vec![self.w[0] * obs[0], self.w[1] * obs[0]])
    }
    fn target_q_values(&self, obs: &[f32]) -> FrameworkResult<Vec<f32>> {
        Ok(vec![self.target_w[0] * obs[0], self.target_w[1] * obs[0]])
    }
    fn update_q_network(
        &mut self,
        transitions: &[EnvTransition],
        targets: &[f32],
        is_weights: &[f32],
        _huber_delta: f64,
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let mut g = [0.0f64; 2];
        let inv_n = 1.0 / (transitions.len().max(1) as f64);
        for ((tr, &tgt), &w) in transitions.iter().zip(targets.iter()).zip(is_weights.iter()) {
            let a = tr.action.as_discrete().unwrap();
            let x = tr.obs[0] as f64;
            let pred = (self.w[a] as f64) * x;
            g[a] += (w as f64) * (pred - (tgt as f64)) * x * inv_n;
        }
        self.w[0] -= (learning_rate * g[0]) as f32;
        self.w[1] -= (learning_rate * g[1]) as f32;
        self.gen += 1;
        Ok((g[0] * g[0] + g[1] * g[1]).sqrt())
    }
    fn sync_target_network(&mut self, tau: f64) -> FrameworkResult<()> {
        let t = tau as f32;
        for k in 0..2 {
            self.target_w[k] = t * self.w[k] + (1.0 - t) * self.target_w[k];
        }
        Ok(())
    }
    fn weight_generation(&self) -> u64 {
        self.gen
    }
}

#[test]
fn general_control_env_ppo_sac_and_double_dqn_learn_on_real_envs() {
    // --- A. EnvPpoTrainer on 2x SyncVecEnv ---
    let vec_env = SyncVecEnv::new(vec![
        Box::new(ContextualSignEnv::new()),
        Box::new(ContextualSignEnv::new()),
    ])
    .unwrap();
    let mut ppo_cfg = EnvPpoConfig::default();
    ppo_cfg.train.learning_rate = 0.5;
    ppo_cfg.rollout_steps = 16;
    ppo_cfg.ppo_epochs = 2;
    let mut env_ppo = EnvPpoTrainer::new(ppo_cfg, ToyDiscreteActorCritic::new(), vec_env).unwrap();
    let mut last_reward = -1.0;
    for _ in 0..10 {
        let s = env_ppo.train_step().unwrap();
        assert!(s.loss.is_finite());
        last_reward = s.metrics.get("env_ppo/mean_step_reward").unwrap();
    }
    assert!(
        env_ppo.agent().theta[1] > env_ppo.agent().theta[0],
        "EnvPPO should learn positive logit for action 1 when obs > 0 (reward={last_reward})"
    );

    // --- B. SacTrainer with Auto-Alpha + UniformReplayBuffer ---
    let mut sac_cfg = SacConfig::default();
    sac_cfg.train.learning_rate = 0.25;
    sac_cfg.batch_size = 8;
    sac_cfg.learning_starts = 8;
    sac_cfg.auto_alpha = true;
    sac_cfg.target_entropy = -1.0;
    let replay = UniformReplayBuffer::new(128, 7).unwrap();
    let mut sac = SacTrainer::new(
        sac_cfg,
        ToySacAgent::new(),
        ContinuousTrackEnv { target: 0.5, steps: 0 },
        replay,
    )
    .unwrap();
    let init_alpha = sac.alpha();
    for _ in 0..35 {
        let s = sac.train_step(4).unwrap();
        assert!(s.loss.is_finite());
    }
    assert!(
        sac.agent().actor_w > 0.3,
        "SAC actor_w should converge toward 1.0, got {}",
        sac.agent().actor_w
    );
    assert!(
        (sac.alpha() - init_alpha).abs() > 1e-6,
        "SAC auto-alpha must adapt"
    );

    // --- C. DqnTrainer with PrioritizedReplayBuffer (PER) + Double-DQN ---
    let mut dqn_cfg = DqnConfig::default();
    dqn_cfg.train.learning_rate = 0.1;
    dqn_cfg.batch_size = 8;
    dqn_cfg.learning_starts = 8;
    dqn_cfg.target_update_every = 5;
    dqn_cfg.eps_decay_steps = 40;
    let per = PrioritizedReplayBuffer::new(128, 0.6, 0.4, 9).unwrap();
    let mut dqn = DqnTrainer::new(dqn_cfg, ToyDqnAgent::new(), ContextualSignEnv::new(), per).unwrap();
    let init_eps = dqn.epsilon();
    for _ in 0..20 {
        let s = dqn.train_step(4).unwrap();
        assert!(s.loss.is_finite());
    }
    assert!(dqn.epsilon() < init_eps, "DQN epsilon must decay");
    assert!(
        dqn.agent().w[1] > dqn.agent().w[0],
        "Double-DQN must learn higher Q for action 1 on obs=+1 (w={:?})",
        dqn.agent().w
    );
}
