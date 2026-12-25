//! End-to-end convergence & contract tests for:
//! 1. On-Policy Distillation (`OpdTrainer`: Reverse-KL, Forward-KL, JSD, Skew-KL, Hybrid OPD+RLVR)
//! 2. Distribution Matching Distillation (`DmdTrainer`: DMD & DMD2 with two-time-scale Fake Score + GAN)
//! 3. Continuous-Time Consistency Distillation (`ScmTrainer`: TrigFlow + Pseudo-Huber + tangent warmup)
//! 4. Video-Native RL (`VideoGrpoTrainer` & `SelfForcingVideoTrainer` CausVid causal chunk DMD)
//! 5. Audio Language Model RL (`AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer` S2S + Cross-Modal)
//! 6. World Model RL (`DreamerTrainer`: Dyna/DreamerV3 latent imagination + lambda returns)

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_framework::alignment::*;
use synop_framework::distill::*;
use synop_framework::rl::*;
use synop_framework::runtime::*;
use synop_framework::{clip_grad_norm_l2, FrameworkResult, MetricMap};
use synop_math::{symexp, symlog};

// ============================================================================
// 1. OPD / GKD + Hybrid OPD+RLVR E2E Test
// ============================================================================

struct LearnableTokenPolicy {
    /// Per-token-id learnable log-prob value.
    logp_table: Vec<f32>,
    gen: u64,
}

impl LearnableTokenPolicy {
    fn new(logp_table: Vec<f32>) -> Self {
        Self { logp_table, gen: 0 }
    }
}

impl PolicyBackend for LearnableTokenPolicy {
    fn compute_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        Ok(samples
            .iter()
            .map(|s| match &s.payload {
                SamplePayload::Tokens(t) => t
                    .response_ids
                    .iter()
                    .map(|&id| self.logp_table[(id as usize) % self.logp_table.len()])
                    .collect(),
                SamplePayload::Video(v) => (0..v.chunk_log_probs.len())
                    .map(|i| self.logp_table[i % self.logp_table.len()])
                    .collect(),
                SamplePayload::AudioLm(a) => {
                    let mut flat = Vec::new();
                    for &tid in &a.text_ids {
                        flat.push(self.logp_table[(tid as usize) % self.logp_table.len()]);
                    }
                    for (q, cb) in a.codebook_tokens.iter().enumerate() {
                        for &cid in cb {
                            let idx = (4 + q * 4 + (cid as usize % 4)) % self.logp_table.len();
                            flat.push(self.logp_table[idx]);
                        }
                    }
                    flat
                }
                _ => Vec::new(),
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
        let mut grads = vec![0.0f32; self.logp_table.len()];
        for (s, sig) in samples.iter().zip(sample_grad_signals.iter()) {
            match &s.payload {
                SamplePayload::Tokens(t) => {
                    for (&tid, &g) in t.response_ids.iter().zip(sig.iter()) {
                        grads[(tid as usize) % self.logp_table.len()] += g;
                    }
                }
                SamplePayload::Video(_) => {
                    for (i, &g) in sig.iter().enumerate() {
                        grads[i % self.logp_table.len()] += g;
                    }
                }
                SamplePayload::AudioLm(a) => {
                    let mut off = 0;
                    for &tid in &a.text_ids {
                        grads[(tid as usize) % self.logp_table.len()] += sig[off];
                        off += 1;
                    }
                    for (q, cb) in a.codebook_tokens.iter().enumerate() {
                        for &cid in cb {
                            let idx = (4 + q * 4 + (cid as usize % 4)) % self.logp_table.len();
                            grads[idx] += sig[off];
                            off += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        let norm = if let Some(max_n) = max_grad_norm {
            clip_grad_norm_l2(&mut grads, max_n)
        } else {
            grads.iter().map(|&g| (g as f64).powi(2)).sum::<f64>().sqrt()
        };
        for (w, g) in self.logp_table.iter_mut().zip(grads.iter()) {
            *w -= (learning_rate as f32) * *g;
        }
        self.gen += 1;
        Ok(norm)
    }

    fn weight_generation(&self) -> u64 {
        self.gen
    }

    fn snapshot_params(&self) -> FrameworkResult<BTreeMap<String, Vec<f32>>> {
        let mut m = BTreeMap::new();
        m.insert("table".to_owned(), self.logp_table.clone());
        Ok(m)
    }
}

struct FixedTokenRollout;
impl RolloutBackend for FixedTokenRollout {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        let mut out = Vec::new();
        let mut sid = 1u64;
        for p in prompts {
            for g in 0..group_size {
                let ids = if g % 2 == 0 { vec![0, 1] } else { vec![2, 3] };
                out.push(RolloutSample::tokens(
                    sid,
                    p.prompt_id,
                    TokenRollout {
                        prompt_ids: p.token_ids.clone(),
                        response_ids: ids,
                        old_log_probs: vec![-1.5, -1.5],
                        ref_log_probs: None,
                        values: None,
                        finish_reason: "eos".to_owned(),
                    },
                ));
                sid += 1;
            }
        }
        Ok(out)
    }
}

struct TargetTeacher {
    target_table: Vec<f32>,
}

impl TeacherPolicy for TargetTeacher {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        Ok(samples
            .iter()
            .map(|s| {
                s.as_tokens()
                    .unwrap()
                    .response_ids
                    .iter()
                    .map(|&id| self.target_table[(id as usize) % self.target_table.len()])
                    .collect()
            })
            .collect())
    }
}

#[test]
fn opd_all_divergences_and_hybrid_rlvr_converge_to_teacher() {
    let teacher = Arc::new(TargetTeacher {
        target_table: vec![-0.4, -0.6, -2.0, -2.2],
    });
    let prompts = vec![RolloutPrompt::from_tokens(1, vec![10])];

    for div in [
        OpdDivergenceKind::ReverseKl,
        OpdDivergenceKind::ForwardKl,
        OpdDivergenceKind::GeneralizedJsd { beta: 0.5 },
        OpdDivergenceKind::SkewKl { alpha: 0.2 },
    ] {
        let mut cfg = OpdConfig::default();
        cfg.train.learning_rate = 0.2;
        cfg.divergence = div;
        let mut trainer = OpdTrainer::new(
            cfg,
            LearnableTokenPolicy::new(vec![-1.5, -1.5, -1.5, -1.5]),
            Arc::new(FixedTokenRollout),
            teacher.clone(),
        )
        .unwrap();

        let first = trainer.train_step(&prompts).unwrap();
        let mut last = first.clone();
        for _ in 0..8 {
            last = trainer.train_step(&prompts).unwrap();
        }
        assert!(
            last.loss < first.loss,
            "OPD ({div:?}) loss must decrease: first={}, last={}",
            first.loss,
            last.loss
        );
    }

    // Hybrid OPD + RLVR
    let mut hybrid_cfg = OpdConfig::default();
    hybrid_cfg.train.learning_rate = 0.15;
    hybrid_cfg.rl_weight = 0.5;
    let verifier = Arc::new(FnReward::new("math_verifier", |samples| {
        Ok(samples
            .iter()
            .map(|s| {
                let good = s.as_tokens().unwrap().response_ids[0] == 0;
                RewardOutcome::scalar(if good { 1.0 } else { 0.0 })
            })
            .collect())
    }));
    let mut hybrid = OpdTrainer::new(
        hybrid_cfg,
        LearnableTokenPolicy::new(vec![-1.5; 4]),
        Arc::new(FixedTokenRollout),
        teacher,
    )
    .unwrap()
    .with_reward_fn(verifier)
    .with_weight_sync(Arc::new(NoOpWeightSync));

    let s = hybrid.train_step(&prompts).unwrap();
    assert!(s.loss.is_finite());
    assert!(s.metrics.get("opd/reward_mean").is_some());
    assert!(hybrid.student().logp_table[0] > hybrid.student().logp_table[2]);
}

// ============================================================================
// 2. DMD / DMD2 & sCM Distillation E2E Tests
// ============================================================================

struct LinearGenerator {
    /// Generates `x_fake[i] = bias[i] + 0.1 * noise[i]`.
    bias: Vec<f32>,
    gen: u64,
}

impl LinearGenerator {
    fn new(dim: usize, init: f32) -> Self {
        Self {
            bias: vec![init; dim],
            gen: 0,
        }
    }
}

impl GeneratorBackend for LinearGenerator {
    fn generate(
        &self,
        noise: &[f32],
        _conditioning: &[f32],
        _timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        Ok(self
            .bias
            .iter()
            .zip(noise.iter())
            .map(|(&b, &z)| b + 0.1 * z)
            .collect())
    }

    fn apply_generator_step(
        &mut self,
        _noise_batch: &[Vec<f32>],
        _conditioning_batch: &[Vec<f32>],
        _timesteps: &[f32],
        output_grads: &[Vec<f32>],
        learning_rate: f64,
        max_grad_norm: Option<f64>,
    ) -> FrameworkResult<f64> {
        let mut grads = vec![0.0f32; self.bias.len()];
        for g_vec in output_grads {
            for (dst, &src) in grads.iter_mut().zip(g_vec.iter()) {
                *dst += src;
            }
        }
        let norm = if let Some(mn) = max_grad_norm {
            clip_grad_norm_l2(&mut grads, mn)
        } else {
            grads.iter().map(|&g| (g as f64).powi(2)).sum::<f64>().sqrt()
        };
        for (b, g) in self.bias.iter_mut().zip(grads.iter()) {
            *b -= (learning_rate as f32) * *g;
        }
        self.gen += 1;
        Ok(norm)
    }

    fn weight_generation(&self) -> u64 {
        self.gen
    }
}

struct ToyScoreCritic {
    /// Target real distribution mean (frozen teacher score center).
    real_center: Vec<f32>,
    /// Online fake score critic center tracking `p_fake`.
    fake_center: Vec<f32>,
    /// Simple DMD2 GAN linear discriminator weight.
    gan_w: f32,
}

impl ScoreCriticBackend for ToyScoreCritic {
    fn predict_real_score(
        &self,
        _noisy_x: &[f32],
        _conditioning: &[f32],
        _timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        Ok(self.real_center.clone())
    }

    fn predict_fake_score(
        &self,
        _noisy_x: &[f32],
        _conditioning: &[f32],
        _timestep: f32,
    ) -> FrameworkResult<Vec<f32>> {
        Ok(self.fake_center.clone())
    }

    fn update_fake_score(
        &mut self,
        _noisy_batch: &[Vec<f32>],
        _conditioning_batch: &[Vec<f32>],
        _timesteps: &[f32],
        targets: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let mut g = vec![0.0f64; self.fake_center.len()];
        let inv_n = 1.0 / (targets.len().max(1) as f64);
        for tgt in targets {
            for i in 0..self.fake_center.len() {
                g[i] += 2.0 * ((self.fake_center[i] as f64) - (tgt[i] as f64)) * inv_n;
            }
        }
        for i in 0..self.fake_center.len() {
            self.fake_center[i] -= (learning_rate * g[i]) as f32;
        }
        Ok(g.iter().map(|v| v * v).sum::<f64>().sqrt())
    }

    fn gan_logit(
        &self,
        noisy_x: &[f32],
        _conditioning: &[f32],
        _timestep: f32,
    ) -> FrameworkResult<Option<f32>> {
        let mean = noisy_x.iter().sum::<f32>() / (noisy_x.len().max(1) as f32);
        Ok(Some(self.gan_w * mean))
    }

    fn update_gan_critic(
        &mut self,
        real_noisy: &[Vec<f32>],
        fake_noisy: &[Vec<f32>],
        _conditioning: &[Vec<f32>],
        _timesteps: &[f32],
        learning_rate: f64,
    ) -> FrameworkResult<f64> {
        let r_mean: f32 = real_noisy.iter().flatten().sum::<f32>() / (real_noisy.len().max(1) as f32);
        let f_mean: f32 = fake_noisy.iter().flatten().sum::<f32>() / (fake_noisy.len().max(1) as f32);
        let grad = (f_mean - r_mean) as f64;
        self.gan_w -= (learning_rate * grad) as f32;
        Ok(grad.abs())
    }
}

#[test]
fn dmd2_and_scm_generators_converge_to_real_distribution() {
    // --- A. DMD2 (Fake Score Critic + Real Score Matching + GAN + Regression Anchor) ---
    let mut dmd_cfg = DmdConfig::default();
    dmd_cfg.train.learning_rate = 0.25;
    dmd_cfg.fake_score_lr = 0.4;
    dmd_cfg.fake_score_steps_per_gen_step = 3;
    dmd_cfg.gan_weight = 0.1;
    dmd_cfg.regression_anchor_weight = 0.1;

    let mut dmd = DmdTrainer::new(
        dmd_cfg,
        LinearGenerator::new(4, -1.0),
        ToyScoreCritic {
            real_center: vec![1.0; 4],
            fake_center: vec![-1.0; 4],
            gan_w: 0.5,
        },
    )
    .unwrap()
    .with_weight_sync(Arc::new(NoOpWeightSync));

    let batch = vec![DmdBatchItem {
        noise: vec![0.1, -0.1, 0.2, -0.2],
        conditioning: vec![1.0],
        diffusion_noise: vec![0.05; 4],
        timestep: 0.5,
        real_sample: Some(vec![1.0; 4]),
        ode_anchor: Some(vec![1.0; 4]),
    }];

    let s0 = dmd.train_step(&batch).unwrap();
    let mut s_last = s0.clone();
    for _ in 0..25 {
        s_last = dmd.train_step(&batch).unwrap();
    }
    assert!(
        s_last.metrics.get("dmd/score_matching_loss").unwrap()
            < s0.metrics.get("dmd/score_matching_loss").unwrap(),
        "DMD2 score matching loss must decrease"
    );
    assert!(
        dmd.generator().bias[0] > 0.5,
        "DMD2 generator should move from -1.0 toward real_center=1.0, got {}",
        dmd.generator().bias[0]
    );

    // --- B. sCM Continuous-Time Consistency Distillation ---
    let mut scm_cfg = ScmConfig::default();
    scm_cfg.train.learning_rate = 0.4;
    scm_cfg.tangent_warmup_steps = 3;
    let mut scm = ScmTrainer::new(scm_cfg, LinearGenerator::new(4, -1.0)).unwrap();
    let scm_batch = vec![ScmBatchItem {
        clean_sample: vec![1.0; 4],
        noise: vec![0.0; 4],
        conditioning: vec![0.5],
        t_high: 0.5,
        t_low: 0.0,
    }];
    let c0 = scm.train_step(&scm_batch).unwrap();
    let mut c_last = c0.clone();
    for _ in 0..10 {
        c_last = scm.train_step(&scm_batch).unwrap();
    }
    assert!(scm.generator().bias[0] > -0.2, "sCM must converge toward clean_sample=1.0");
    assert!(c_last.loss.is_finite());
}

// ============================================================================
// 3. Video-Native RL (VideoGrpoTrainer + SelfForcingVideoTrainer) E2E Test
// ============================================================================

struct ToyVideoRollout;
impl RolloutBackend for ToyVideoRollout {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        let mut out = Vec::new();
        let mut sid = 1u64;
        for p in prompts {
            for g in 0..group_size {
                // Smooth video (g even) vs flickering video (g odd)
                let frame_latents = if g % 2 == 0 {
                    vec![vec![0.5, 0.5], vec![0.52, 0.51], vec![0.54, 0.52], vec![0.56, 0.53]]
                } else {
                    vec![vec![0.0, 0.0], vec![2.0, -2.0], vec![-2.0, 2.0], vec![2.0, -2.0]]
                };
                let vid = VideoTrajectory {
                    latent_shape: [1, 4, 2, 4, 4],
                    per_frame_timesteps: vec![0.2, 0.4, 0.6, 0.8], // Diffusion Forcing!
                    chunk_boundaries: vec![0, 2, 4],
                    chunk_log_probs: vec![-1.0, -1.0],
                    chunk_ref_log_probs: Some(vec![-1.0, -1.0]),
                    frame_latents,
                    motion_magnitudes: vec![0.1, 0.1, 0.1],
                    conditioning: p.conditioning.clone(),
                    fps: 24.0,
                };
                out.push(RolloutSample::video(sid, p.prompt_id, vid));
                sid += 1;
            }
        }
        Ok(out)
    }
}

#[test]
fn video_grpo_and_self_forcing_causal_video_distillation_e2e() {
    // --- A. VideoGrpoTrainer (temporal smoothness + flicker penalty differentiates smooth vs flickery videos) ---
    let mut v_cfg = VideoGrpoConfig::default();
    v_cfg.train.learning_rate = 0.2;
    v_cfg.group_size = 4;
    let constant_vqa = Arc::new(FnReward::new("vqa_quality", |samples| {
        Ok(samples.iter().map(|_| RewardOutcome::scalar(1.0)).collect())
    }));
    let mut v_grpo = VideoGrpoTrainer::new(
        v_cfg,
        LearnableTokenPolicy::new(vec![-1.0; 4]),
        Arc::new(ToyVideoRollout),
        constant_vqa,
    )
    .unwrap()
    .with_ref_policy(Arc::new(CachedRefPolicy));

    let prompts = vec![RolloutPrompt::from_conditioning(1, vec![0.5, 0.5])];
    let step = v_grpo.train_step(&prompts).unwrap();
    assert!(step.loss.is_finite());
    assert!(step.metrics.get("video_grpo/temporal_penalty_mean").unwrap() > 0.0);
    assert_eq!(step.metrics.get("video_grpo/mean_frames").unwrap(), 4.0);
    assert_eq!(step.metrics.get("video_grpo/mean_chunks").unwrap(), 2.0);

    // --- B. SelfForcingVideoTrainer (CausVid 3-chunk autoregressive self-rollout + DMD + seam continuity) ---
    let mut sf_cfg = SelfForcingConfig::default();
    sf_cfg.train.learning_rate = 0.25;
    sf_cfg.fake_score_lr = 0.4;
    sf_cfg.fake_score_steps_per_gen_step = 2;
    sf_cfg.boundary_continuity_weight = 0.1;

    let mut sf = SelfForcingVideoTrainer::new(
        sf_cfg,
        LinearGenerator::new(4, -1.0),
        ToyScoreCritic {
            real_center: vec![1.0; 4],
            fake_center: vec![-1.0; 4],
            gan_w: 0.0,
        },
    )
    .unwrap()
    .with_weight_sync(Arc::new(NoOpWeightSync));

    let video_item = SelfForcingVideoItem {
        chunk_noises: vec![vec![0.1; 4], vec![0.2; 4], vec![0.3; 4]],
        chunk_diff_noises: vec![vec![0.05; 4]; 3],
        chunk_timesteps: vec![0.3, 0.5, 0.7],
        prompt_conditioning: vec![1.0, 0.0],
    };

    let sf0 = sf.train_step(&[video_item.clone()]).unwrap();
    let mut sf_last = sf0.clone();
    for _ in 0..12 {
        sf_last = sf.train_step(&[video_item.clone()]).unwrap();
    }
    assert_eq!(sf_last.metrics.get("self_forcing/total_chunks").unwrap(), 3.0);
    assert!(
        sf_last.metrics.get("self_forcing/dmd_loss").unwrap()
            < sf0.metrics.get("self_forcing/dmd_loss").unwrap(),
        "Self-Forcing causal video DMD loss must decrease"
    );
}

// ============================================================================
// 4. Audio Language Model RL (Multi-Codebook RVQ GRPO, DPO, S2S & Cross-Modal OPD)
// ============================================================================

fn make_audio_rollout(good: bool) -> AudioLmRollout {
    let text_ids = if good { vec![0, 1] } else { vec![2, 3] };
    let cb0 = if good { vec![0, 0, 1, 1] } else { vec![2, 2, 3, 3] };
    let cb1 = if good { vec![1, 1, 0, 0] } else { vec![3, 3, 2, 2] };
    AudioLmRollout {
        text_ids,
        text_old_log_probs: vec![-1.2, -1.2],
        text_ref_log_probs: Some(vec![-1.2, -1.2]),
        codebook_tokens: vec![cb0, cb1],
        codebook_old_log_probs: vec![vec![-1.2; 4], vec![-1.2; 4]],
        codebook_ref_log_probs: Some(vec![vec![-1.2; 4], vec![-1.2; 4]]),
        alignment_spans: vec![AlignmentSpan {
            text_start: 0,
            text_end: 2,
            audio_frame_start: 0,
            audio_frame_end: 4,
        }],
        sample_rate_hz: 24_000,
        frame_rate_hz: 12.5,
        transcript: Some(if good { "clear speech".into() } else { "garbled".into() }),
        speaker_embedding: vec![0.5, 0.5],
    }
}

struct ToyAudioRolloutBackend;
impl RolloutBackend for ToyAudioRolloutBackend {
    fn generate(
        &self,
        prompts: &[RolloutPrompt],
        group_size: usize,
    ) -> FrameworkResult<Vec<RolloutSample>> {
        let mut out = Vec::new();
        let mut sid = 1u64;
        for p in prompts {
            for g in 0..group_size {
                out.push(RolloutSample::audio_lm(
                    sid,
                    p.prompt_id,
                    make_audio_rollout(g % 2 == 0),
                ));
                sid += 1;
            }
        }
        Ok(out)
    }
}

struct AudioS2STeacher;
impl TeacherPolicy for AudioS2STeacher {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        Ok(samples
            .iter()
            .map(|s| {
                let a = s.as_audio_lm().unwrap();
                let mut flat = vec![-0.4; a.text_ids.len()];
                for cb in &a.codebook_tokens {
                    flat.extend(vec![-0.5; cb.len()]);
                }
                flat
            })
            .collect())
    }
}

struct TextOnlyTeacherForAudio;
impl TeacherPolicy for TextOnlyTeacherForAudio {
    fn teacher_log_probs(&self, samples: &[RolloutSample]) -> FrameworkResult<Vec<Vec<f32>>> {
        Ok(samples
            .iter()
            .map(|s| vec![-0.3; s.as_audio_lm().unwrap().text_ids.len()])
            .collect())
    }
}

#[test]
fn audio_lm_grpo_dpo_and_cross_modal_opd_e2e() {
    let prompts = vec![RolloutPrompt::from_tokens(1, vec![5, 6])];

    // --- A. Multi-Axis AudioLmGrpoTrainer (ASR-WER + UTMOS + Alignment) ---
    let mut audio_rewards = CompositeReward::new();
    audio_rewards
        .add(
            0.6,
            Arc::new(FnReward::new("asr_wer_inverse", |samples| {
                Ok(samples
                    .iter()
                    .map(|s| {
                        let ok = s.as_audio_lm().unwrap().transcript.as_deref() == Some("clear speech");
                        RewardOutcome::scalar(if ok { 1.0 } else { 0.1 })
                    })
                    .collect())
            })),
        )
        .unwrap();
    audio_rewards
        .add(
            0.4,
            Arc::new(FnReward::new("utmos_quality", |samples| {
                Ok(samples
                    .iter()
                    .map(|s| {
                        let ok = s.as_audio_lm().unwrap().codebook_tokens[0][0] == 0;
                        RewardOutcome::scalar(if ok { 4.2 } else { 2.0 })
                    })
                    .collect())
            })),
        )
        .unwrap();

    let mut grpo_cfg = AudioLmGrpoConfig::default();
    grpo_cfg.train.learning_rate = 0.2;
    grpo_cfg.group_size = 4;
    let mut audio_grpo = AudioLmGrpoTrainer::new(
        grpo_cfg,
        LearnableTokenPolicy::new(vec![-1.2; 16]),
        Arc::new(ToyAudioRolloutBackend),
        Arc::new(audio_rewards),
    )
    .unwrap()
    .with_ref_policy(Arc::new(CachedRefPolicy));

    let g_step = audio_grpo.train_step(&prompts).unwrap();
    assert!(g_step.loss.is_finite());
    assert_eq!(g_step.metrics.get("audio_lm_grpo/mean_codebooks").unwrap(), 2.0);
    // Good text token 0 & good semantic RVQ token (index 4) must increase over bad tokens
    assert!(audio_grpo.policy().logp_table[0] > audio_grpo.policy().logp_table[2]);
    assert!(audio_grpo.policy().logp_table[4] > audio_grpo.policy().logp_table[6]);

    // --- B. AudioLmDpoTrainer ---
    let mut dpo_cfg = AudioLmDpoConfig::default();
    dpo_cfg.train.learning_rate = 0.5;
    dpo_cfg.beta = 0.5;
    let mut audio_dpo = AudioLmDpoTrainer::new(
        dpo_cfg,
        LearnableTokenPolicy::new(vec![-1.2; 16]),
        Some(Arc::new(CachedRefPolicy)),
    )
    .unwrap();
    let pairs = vec![PreferencePair {
        prompt_id: 1,
        chosen: make_audio_rollout(true),
        rejected: make_audio_rollout(false),
    }];
    let d1 = audio_dpo.train_step(&pairs).unwrap();
    let d2 = audio_dpo.train_step(&pairs).unwrap();
    assert!(d2.loss < d1.loss, "AudioLmDpo loss must decrease");

    // --- C. AudioLmOpdTrainer (Speech-to-Speech & Cross-Modal Text-Teacher -> Audio-Student) ---
    for (mode, teacher) in [
        (
            AudioLmOpdMode::SpeechToSpeech,
            Arc::new(AudioS2STeacher) as Arc<dyn TeacherPolicy>,
        ),
        (
            AudioLmOpdMode::TextTeacherToAudioStudent,
            Arc::new(TextOnlyTeacherForAudio) as Arc<dyn TeacherPolicy>,
        ),
    ] {
        let mut opd_cfg = AudioLmOpdConfig::default();
        opd_cfg.train.learning_rate = 0.25;
        opd_cfg.mode = mode;
        let mut audio_opd = AudioLmOpdTrainer::new(
            opd_cfg,
            LearnableTokenPolicy::new(vec![-1.5; 16]),
            Arc::new(ToyAudioRolloutBackend),
            teacher,
        )
        .unwrap()
        .with_acoustic_ref(Arc::new(CachedRefPolicy));

        let o1 = audio_opd.train_step(&prompts).unwrap();
        let mut o_last = o1.clone();
        for _ in 0..6 {
            o_last = audio_opd.train_step(&prompts).unwrap();
        }
        assert!(
            o_last.loss < o1.loss,
            "AudioLmOpd ({mode:?}) loss must decrease: o1={}, last={}",
            o1.loss,
            o_last.loss
        );
    }
}

// ============================================================================
// 5. World Model RL (DreamerTrainer / Dyna) E2E Test
// ============================================================================

struct SimpleRewardEnv {
    step_idx: usize,
}

impl Env for SimpleRewardEnv {
    fn observation_space(&self) -> ObservationSpace {
        ObservationSpace::Vector(1)
    }
    fn action_space(&self) -> ActionSpace {
        ActionSpace::Box { low: vec![-1.0], high: vec![1.0] }
    }
    fn reset(&mut self, _seed: Option<u64>) -> FrameworkResult<Vec<f32>> {
        self.step_idx = 0;
        Ok(vec![1.0])
    }
    fn step(&mut self, action: &Action) -> FrameworkResult<EnvStep> {
        let a = action.as_continuous().unwrap()[0];
        self.step_idx += 1;
        Ok(EnvStep {
            obs: vec![1.0],
            reward: -(a - 1.0).powi(2),
            terminated: self.step_idx >= 6,
            truncated: false,
            info: MetricMap::new(),
        })
    }
}

struct ToyDreamerWorld {
    reward_model_w: f32,
    actor_a: f32,
    critic_v: f32,
    gen: u64,
}

impl WorldModelBackend for ToyDreamerWorld {
    fn update_world_model(
        &mut self,
        transitions: &[EnvTransition],
        learning_rate: f64,
    ) -> FrameworkResult<WorldModelUpdateStats> {
        // Fit `r_pred = -reward_model_w * (a - 1)^2` (true w = 1.0)
        let mut g = 0.0f64;
        let mut loss = 0.0f64;
        let inv_n = 1.0 / (transitions.len().max(1) as f64);
        for tr in transitions {
            let a = tr.action.as_continuous().unwrap()[0] as f64;
            let feat = -(a - 1.0).powi(2);
            let pred = (self.reward_model_w as f64) * feat;
            let diff = pred - (tr.reward as f64);
            loss += 0.5 * diff * diff * inv_n;
            g += diff * feat * inv_n;
        }
        self.reward_model_w -= (learning_rate * g) as f32;
        let dyn_kl = world_dynamics_kl_loss(&[-0.5, -0.9], &[-0.7, -0.7], 0.01)?;
        Ok(WorldModelUpdateStats {
            dynamics_kl: dyn_kl,
            recon_loss: 0.01,
            reward_loss: loss,
            continue_loss: 0.01,
            grad_norm: g.abs(),
        })
    }

    fn imagine_rollouts(
        &mut self,
        start_obs: &[Vec<f32>],
        horizon: usize,
    ) -> FrameworkResult<Vec<WorldImaginationRollout>> {
        let mut out = Vec::with_capacity(start_obs.len());
        for obs in start_obs {
            let mut states = Vec::with_capacity(horizon);
            let mut actions = Vec::with_capacity(horizon);
            let mut rewards = Vec::with_capacity(horizon);
            let mut continues = Vec::with_capacity(horizon);
            let mut values = Vec::with_capacity(horizon);
            let mut lps = Vec::with_capacity(horizon);
            for _ in 0..horizon {
                states.push(obs.clone());
                let a = self.actor_a.clamp(-1.0, 1.0);
                actions.push(Action::Continuous(vec![a]));
                let r_hat = -self.reward_model_w.max(0.1) * (a - 1.0).powi(2);
                rewards.push(r_hat);
                continues.push(0.95);
                values.push(self.critic_v);
                lps.push(-0.5);
            }
            out.push(WorldImaginationRollout {
                latent_states: states,
                actions,
                predicted_rewards: rewards,
                predicted_continues: continues,
                values,
                log_probs: lps,
            });
        }
        Ok(out)
    }

    fn update_actor_critic_imagined(
        &mut self,
        _imaginations: &[WorldImaginationRollout],
        lambda_returns: &[Vec<f32>],
        _advantages: &[Vec<f32>],
        learning_rate: f64,
    ) -> FrameworkResult<(f64, f64, f64)> {
        // Critic matches mean lambda return; actor ascends imagined reward gradient toward a = 1.0
        let all_rets: Vec<f32> = lambda_returns.iter().flatten().copied().collect();
        let mean_ret = all_rets.iter().map(|&v| v as f64).sum::<f64>() / (all_rets.len().max(1) as f64);
        let c_diff = (self.critic_v as f64) - mean_ret;
        self.critic_v -= (learning_rate * c_diff) as f32;

        let a_grad = 2.0 * (self.reward_model_w.max(0.1) as f64) * ((self.actor_a as f64) - 1.0);
        self.actor_a = (self.actor_a - (learning_rate * a_grad) as f32).clamp(-1.0, 1.0);
        self.gen += 1;
        Ok((a_grad.abs(), 0.5 * c_diff * c_diff, (a_grad.powi(2) + c_diff.powi(2)).sqrt()))
    }

    fn act_real(&mut self, _obs: &[f32]) -> FrameworkResult<(Action, f32, f32)> {
        Ok((Action::Continuous(vec![self.actor_a]), -0.5, self.critic_v))
    }

    fn weight_generation(&self) -> u64 {
        self.gen
    }
}

#[test]
fn dreamer_world_model_learns_dynamics_and_imagination_policy() {
    // Check symlog/symexp round-trip
    assert!((symexp(symlog(-12.5)) - (-12.5)).abs() < 1e-6);

    let mut cfg = DreamerConfig::default();
    cfg.train.learning_rate = 0.2;
    cfg.world_model_lr = 0.2;
    cfg.batch_size = 8;
    cfg.learning_starts = 8;
    cfg.imagination_horizon = 5;

    let replay = UniformReplayBuffer::new(128, 11).unwrap();
    let mut dreamer = DreamerTrainer::new(
        cfg,
        ToyDreamerWorld {
            reward_model_w: 0.2,
            actor_a: -0.5,
            critic_v: 0.0,
            gen: 0,
        },
        SimpleRewardEnv { step_idx: 0 },
        replay,
    )
    .unwrap();

    for _ in 0..15 {
        let s = dreamer.train_step(4).unwrap();
        assert!(s.loss.is_finite());
    }
    assert!(
        dreamer.world().actor_a > 0.5,
        "Dreamer actor should converge toward optimal action 1.0 via imagination, got {}",
        dreamer.world().actor_a
    );
}
