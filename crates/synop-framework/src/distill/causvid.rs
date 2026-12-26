//! CausVid / Vid2World Bidirectional-to-Causal World Model Distillation (`CausVidWorldDistillTrainer`).
//!
//! Distills a bidirectional non-causal video diffusion teacher into an autoregressive
//! causal action-conditioned world-model student via:
//!
//! 1. Frame-weighted score-matching / DMD distillation:
//!    - Without fake-score critic: `l_sm(f) = (1 / D) * ||s_student[f] - s_teacher[f]||_2^2`
//!    - With online fake-score critic `s_fake[f]`: effective DMD target
//!      `s_eff[f] = s_teacher[f] - dmd_weight * (s_fake[f] - s_teacher[f]) / norm_f`,
//!      yielding exact gradient `(2 / D) * ((s_student - s_teacher) + dmd_weight * (s_fake - s_teacher) / norm_f)`.
//! 2. Action-guidance conditioning consistency loss (`action_guidance_weight`):
//!    aligns student's action-induced score shift `(s_student - s_student_uncond)` to
//!    the scaled teacher action shift `action_guidance_scale * (s_teacher - s_teacher_uncond)`.
//!
//! Pure non-RL video/world-model distillation — belongs strictly under `crate::distill`.

use std::sync::Arc;

use crate::core::callback::{Callback, CallbackChain, TrainEvent};
use crate::core::config::{FrameworkError, FrameworkResult, MetricMap};
use crate::core::numeric::{ensure_finite_f64, ensure_finite_f64_slice, ensure_finite_metrics};

/// Configuration for [`CausVidWorldDistillTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct CausVidConfig {
    /// Weight on per-frame score-matching / DMD distillation loss (`>= 0.0`).
    pub score_matching_weight: f64,
    /// Strength of the DMD fake-vs-teacher score difference shift when `fake_critic_scores`
    /// is provided (`>= 0.0`; `0.0` reduces to pure bidirectional-to-causal score matching).
    pub dmd_weight: f64,
    /// Whether to normalize `(s_fake - s_teacher)` by per-frame `mean(|s_fake - s_teacher|).max(1e-4)`.
    pub normalize_dmd: bool,
    /// Weight on action-guidance conditioning consistency loss (`>= 0.0`).
    pub action_guidance_weight: f64,
    /// Classifier-free / action-guidance scale `gamma_a >= 0.0` applied to teacher's action delta.
    pub action_guidance_scale: f64,
    /// Geometric per-frame weight factor `gamma_f > 0.0` used when explicit `frame_weights`
    /// are not provided (`w_f = frame_weight_decay^f`, normalized to sum to 1).
    pub frame_weight_decay: f64,
}

impl Default for CausVidConfig {
    fn default() -> Self {
        Self {
            score_matching_weight: 1.0,
            dmd_weight: 0.5,
            normalize_dmd: true,
            action_guidance_weight: 0.25,
            action_guidance_scale: 1.0,
            frame_weight_decay: 1.0,
        }
    }
}

impl CausVidConfig {
    /// Sets the score-matching / DMD weight (`>= 0.0`).
    pub fn with_score_matching_weight(mut self, w: f64) -> Self {
        self.score_matching_weight = w;
        self
    }

    /// Sets the DMD fake-score shift strength (`>= 0.0`).
    pub fn with_dmd_weight(mut self, w: f64) -> Self {
        self.dmd_weight = w;
        self
    }

    /// Controls DMD normalization by per-frame mean absolute score delta.
    pub fn with_normalize_dmd(mut self, normalize: bool) -> Self {
        self.normalize_dmd = normalize;
        self
    }

    /// Sets the action-guidance conditioning consistency loss weight (`>= 0.0`).
    pub fn with_action_guidance_weight(mut self, w: f64) -> Self {
        self.action_guidance_weight = w;
        self
    }

    /// Sets the action-guidance scale applied to the teacher's action delta (`>= 0.0`).
    pub fn with_action_guidance_scale(mut self, scale: f64) -> Self {
        self.action_guidance_scale = scale;
        self
    }

    /// Sets the default geometric per-frame weight decay (`> 0.0`).
    pub fn with_frame_weight_decay(mut self, decay: f64) -> Self {
        self.frame_weight_decay = decay;
        self
    }

    /// Validates all configuration invariants.
    pub fn validate(&self) -> FrameworkResult<()> {
        ensure_finite_f64(
            "CausVidConfig::score_matching_weight",
            self.score_matching_weight,
        )?;
        if self.score_matching_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CausVidConfig::score_matching_weight must be >= 0, got {}",
                self.score_matching_weight
            )));
        }
        ensure_finite_f64("CausVidConfig::dmd_weight", self.dmd_weight)?;
        if self.dmd_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CausVidConfig::dmd_weight must be >= 0, got {}",
                self.dmd_weight
            )));
        }
        ensure_finite_f64(
            "CausVidConfig::action_guidance_weight",
            self.action_guidance_weight,
        )?;
        if self.action_guidance_weight < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CausVidConfig::action_guidance_weight must be >= 0, got {}",
                self.action_guidance_weight
            )));
        }
        ensure_finite_f64(
            "CausVidConfig::action_guidance_scale",
            self.action_guidance_scale,
        )?;
        if self.action_guidance_scale < 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CausVidConfig::action_guidance_scale must be >= 0, got {}",
                self.action_guidance_scale
            )));
        }
        ensure_finite_f64("CausVidConfig::frame_weight_decay", self.frame_weight_decay)?;
        if self.frame_weight_decay <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "CausVidConfig::frame_weight_decay must be > 0, got {}",
                self.frame_weight_decay
            )));
        }
        Ok(())
    }
}

/// Optional unconditioned (null-action) student and teacher score pairs used to enforce
/// action-guidance conditioning consistency in Vid2World / CausVid distillation.
#[derive(Debug, Clone, Copy)]
pub struct ActionGuidanceScores<'a> {
    /// Causal student scores predicted under null action `[num_frames][score_dim]`.
    pub student_uncond_scores: &'a [&'a [f64]],
    /// Frozen bidirectional teacher scores predicted under null action `[num_frames][score_dim]`.
    pub teacher_uncond_scores: &'a [&'a [f64]],
}

/// Output of a single CausVid / Vid2World bidirectional-to-causal distillation step.
#[derive(Debug, Clone, PartialEq)]
pub struct CausVidStepOutput {
    /// Combined weighted loss per frame (`score_matching_weight * l_sm + action_guidance_weight * l_act`).
    pub per_frame_losses: Vec<f64>,
    /// Unweighted per-frame score-matching / DMD loss `l_sm(f)`.
    pub per_frame_score_losses: Vec<f64>,
    /// Unweighted per-frame action-guidance consistency loss `l_act(f)`.
    pub per_frame_action_losses: Vec<f64>,
    /// Normalized per-frame weights summing to `1.0`.
    pub normalized_frame_weights: Vec<f64>,
    /// Frame-weighted mean score-matching / DMD loss.
    pub score_loss: f64,
    /// Frame-weighted mean action-guidance consistency loss.
    pub action_guidance_loss: f64,
    /// Total frame-weighted distillation loss.
    pub total_loss: f64,
    /// Exact analytical gradient `d(total_loss) / d(student_scores[frame][dim])`.
    pub d_student_score: Vec<Vec<f64>>,
    /// Exact analytical gradient `d(total_loss) / d(student_uncond_scores[frame][dim])` when
    /// `action_guidance` is provided.
    pub d_student_uncond_score: Option<Vec<Vec<f64>>>,
    /// Structured scalar metrics emitted for this step.
    pub metrics: MetricMap,
}

/// Evaluates one CausVid / Vid2World bidirectional-to-causal distillation step across `T` frames.
pub fn causvid_world_distill_step(
    student_scores: &[&[f64]],
    teacher_scores: &[&[f64]],
    fake_critic_scores: Option<&[&[f64]]>,
    action_guidance: Option<ActionGuidanceScores<'_>>,
    frame_weights: Option<&[f64]>,
    cfg: &CausVidConfig,
) -> FrameworkResult<CausVidStepOutput> {
    const CTX: &str = "causvid_world_distill_step";
    cfg.validate()?;

    let num_frames = student_scores.len();
    if num_frames == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }
    if teacher_scores.len() != num_frames {
        return Err(FrameworkError::ShapeMismatch {
            expected: format!("{num_frames} teacher_scores frames"),
            actual: format!("{}", teacher_scores.len()),
        });
    }
    if let Some(fake) = fake_critic_scores {
        if fake.len() != num_frames {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{num_frames} fake_critic_scores frames"),
                actual: format!("{}", fake.len()),
            });
        }
    }
    if let Some(ag) = action_guidance {
        if ag.student_uncond_scores.len() != num_frames
            || ag.teacher_uncond_scores.len() != num_frames
        {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{num_frames} action_guidance frames"),
                actual: format!(
                    "student_uncond={}, teacher_uncond={}",
                    ag.student_uncond_scores.len(),
                    ag.teacher_uncond_scores.len()
                ),
            });
        }
    }

    let dim = student_scores[0].len();
    if dim == 0 {
        return Err(FrameworkError::EmptyBatch(CTX));
    }

    for f in 0..num_frames {
        if student_scores[f].len() != dim || teacher_scores[f].len() != dim {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{dim} score dims at frame {f}"),
                actual: format!(
                    "student={}, teacher={}",
                    student_scores[f].len(),
                    teacher_scores[f].len()
                ),
            });
        }
        ensure_finite_f64_slice("causvid::student_scores", student_scores[f])?;
        ensure_finite_f64_slice("causvid::teacher_scores", teacher_scores[f])?;
        if let Some(fake) = fake_critic_scores {
            if fake[f].len() != dim {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{dim} fake_critic_scores dims at frame {f}"),
                    actual: format!("{}", fake[f].len()),
                });
            }
            ensure_finite_f64_slice("causvid::fake_critic_scores", fake[f])?;
        }
        if let Some(ag) = action_guidance {
            if ag.student_uncond_scores[f].len() != dim
                || ag.teacher_uncond_scores[f].len() != dim
            {
                return Err(FrameworkError::ShapeMismatch {
                    expected: format!("{dim} action_guidance dims at frame {f}"),
                    actual: format!(
                        "student_uncond={}, teacher_uncond={}",
                        ag.student_uncond_scores[f].len(),
                        ag.teacher_uncond_scores[f].len()
                    ),
                });
            }
            ensure_finite_f64_slice("causvid::student_uncond_scores", ag.student_uncond_scores[f])?;
            ensure_finite_f64_slice("causvid::teacher_uncond_scores", ag.teacher_uncond_scores[f])?;
        }
    }

    // Build and normalize per-frame weights.
    let raw_weights: Vec<f64> = if let Some(fw) = frame_weights {
        if fw.len() != num_frames {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("{num_frames} frame_weights"),
                actual: format!("{}", fw.len()),
            });
        }
        ensure_finite_f64_slice("causvid::frame_weights", fw)?;
        for (idx, &w) in fw.iter().enumerate() {
            if w < 0.0 {
                return Err(FrameworkError::InvalidConfig(format!(
                    "{CTX}: frame_weights[{idx}] must be >= 0, got {w}"
                )));
            }
        }
        fw.to_vec()
    } else {
        let mut ws = Vec::with_capacity(num_frames);
        let mut cur = 1.0;
        for _ in 0..num_frames {
            ws.push(cur);
            cur *= cfg.frame_weight_decay;
        }
        ensure_finite_f64_slice("causvid::default_frame_weights", &ws)?;
        ws
    };

    let weight_sum: f64 = raw_weights.iter().sum();
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return Err(FrameworkError::InvalidConfig(format!(
            "{CTX}: sum of frame_weights must be finite and > 0, got {weight_sum}"
        )));
    }
    let normalized_frame_weights: Vec<f64> = raw_weights.iter().map(|&w| w / weight_sum).collect();

    let inv_dim = 1.0 / (dim as f64);
    let mut per_frame_score_losses = Vec::with_capacity(num_frames);
    let mut per_frame_action_losses = Vec::with_capacity(num_frames);
    let mut per_frame_losses = Vec::with_capacity(num_frames);
    let mut d_student_score = vec![vec![0.0; dim]; num_frames];
    let mut d_student_uncond_score = action_guidance.map(|_| vec![vec![0.0; dim]; num_frames]);

    let mut score_loss_acc = 0.0;
    let mut action_loss_acc = 0.0;

    for f in 0..num_frames {
        let wf = normalized_frame_weights[f];
        let s_stud = student_scores[f];
        let s_teach = teacher_scores[f];

        // 1. Score-matching / DMD loss on frame f.
        let dmd_norm = if let Some(fake) = fake_critic_scores {
            if cfg.normalize_dmd && cfg.dmd_weight > 0.0 {
                let mean_abs: f64 = fake[f]
                    .iter()
                    .zip(s_teach.iter())
                    .map(|(&sf, &st)| (sf - st).abs())
                    .sum::<f64>()
                    * inv_dim;
                mean_abs.max(1e-4)
            } else {
                1.0
            }
        } else {
            1.0
        };

        let mut sm_sq_sum = 0.0;
        let sm_grad_scale = wf * cfg.score_matching_weight * 2.0 * inv_dim;
        for j in 0..dim {
            let dmd_shift = match fake_critic_scores {
                Some(fake) if cfg.dmd_weight > 0.0 => {
                    cfg.dmd_weight * (fake[f][j] - s_teach[j]) / dmd_norm
                }
                _ => 0.0,
            };
            let s_eff = s_teach[j] - dmd_shift;
            let diff = s_stud[j] - s_eff;
            sm_sq_sum += diff * diff;
            d_student_score[f][j] += sm_grad_scale * diff;
        }
        let l_sm = ensure_finite_f64("causvid::frame_score_loss", sm_sq_sum * inv_dim)?;
        per_frame_score_losses.push(l_sm);
        score_loss_acc += wf * l_sm;

        // 2. Optional action-guidance conditioning consistency loss on frame f.
        let l_act = if let Some(ag) = action_guidance {
            let s_u = ag.student_uncond_scores[f];
            let t_u = ag.teacher_uncond_scores[f];
            let mut act_sq_sum = 0.0;
            let act_grad_scale = wf * cfg.action_guidance_weight * 2.0 * inv_dim;
            for j in 0..dim {
                let delta_student = s_stud[j] - s_u[j];
                let delta_teacher = s_teach[j] - t_u[j];
                let diff = delta_student - cfg.action_guidance_scale * delta_teacher;
                act_sq_sum += diff * diff;
                let g = act_grad_scale * diff;
                d_student_score[f][j] += g;
                if let Some(ref mut du) = d_student_uncond_score {
                    du[f][j] -= g;
                }
            }
            ensure_finite_f64("causvid::frame_action_loss", act_sq_sum * inv_dim)?
        } else {
            0.0
        };
        per_frame_action_losses.push(l_act);
        action_loss_acc += wf * l_act;

        let frame_total = ensure_finite_f64(
            "causvid::frame_total_loss",
            cfg.score_matching_weight * l_sm + cfg.action_guidance_weight * l_act,
        )?;
        per_frame_losses.push(frame_total);

        ensure_finite_f64_slice("causvid::d_student_score", &d_student_score[f])?;
        if let Some(ref du) = d_student_uncond_score {
            ensure_finite_f64_slice("causvid::d_student_uncond_score", &du[f])?;
        }
    }

    let score_loss = ensure_finite_f64("causvid::score_loss", score_loss_acc)?;
    let action_guidance_loss = ensure_finite_f64("causvid::action_guidance_loss", action_loss_acc)?;
    let total_loss = ensure_finite_f64(
        "causvid::total_loss",
        cfg.score_matching_weight * score_loss + cfg.action_guidance_weight * action_guidance_loss,
    )?;

    let mut metrics = MetricMap::new();
    metrics.insert("causvid/total_loss", total_loss);
    metrics.insert("causvid/score_loss", score_loss);
    metrics.insert("causvid/action_guidance_loss", action_guidance_loss);
    metrics.insert("causvid/num_frames", num_frames as f64);
    ensure_finite_metrics(CTX, &metrics)?;

    Ok(CausVidStepOutput {
        per_frame_losses,
        per_frame_score_losses,
        per_frame_action_losses,
        normalized_frame_weights,
        score_loss,
        action_guidance_loss,
        total_loss,
        d_student_score,
        d_student_uncond_score,
        metrics,
    })
}

/// Stateful CausVid / Vid2World bidirectional-to-causal distillation trainer tracking
/// running score-matching loss, action-guidance loss, frame totals, and callbacks.
pub struct CausVidWorldDistillTrainer {
    cfg: CausVidConfig,
    callbacks: CallbackChain,
    total_steps: usize,
    total_frames: usize,
    mean_total_loss: f64,
    mean_score_loss: f64,
    mean_action_guidance_loss: f64,
    last_total_loss: f64,
}

impl CausVidWorldDistillTrainer {
    /// Creates a new [`CausVidWorldDistillTrainer`] after validating `cfg`.
    pub fn new(cfg: CausVidConfig) -> FrameworkResult<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            callbacks: CallbackChain::new(),
            total_steps: 0,
            total_frames: 0,
            mean_total_loss: 0.0,
            mean_score_loss: 0.0,
            mean_action_guidance_loss: 0.0,
            last_total_loss: 0.0,
        })
    }

    /// Attaches a lifecycle callback receiving `TrainEvent::StepEnd` metrics.
    pub fn with_callback(mut self, cb: Arc<dyn Callback>) -> Self {
        self.callbacks.push(cb);
        self
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &CausVidConfig {
        &self.cfg
    }

    /// Total number of completed steps.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Cumulative frames distilled across all steps.
    pub fn total_frames(&self) -> usize {
        self.total_frames
    }

    /// Running mean total loss across steps.
    pub fn mean_total_loss(&self) -> f64 {
        self.mean_total_loss
    }

    /// Running mean score-matching / DMD loss across steps.
    pub fn mean_score_loss(&self) -> f64 {
        self.mean_score_loss
    }

    /// Running mean action-guidance consistency loss across steps.
    pub fn mean_action_guidance_loss(&self) -> f64 {
        self.mean_action_guidance_loss
    }

    /// Total loss recorded on the most recent step.
    pub fn last_total_loss(&self) -> f64 {
        self.last_total_loss
    }

    /// Resets running telemetry accumulators without changing configuration or callbacks.
    pub fn reset_telemetry(&mut self) {
        self.total_steps = 0;
        self.total_frames = 0;
        self.mean_total_loss = 0.0;
        self.mean_score_loss = 0.0;
        self.mean_action_guidance_loss = 0.0;
        self.last_total_loss = 0.0;
    }

    /// Executes one CausVid / Vid2World distillation step, emits callbacks, and atomically
    /// updates trainer telemetry.
    pub fn step_world_distill(
        &mut self,
        student_scores: &[&[f64]],
        teacher_scores: &[&[f64]],
        fake_critic_scores: Option<&[&[f64]]>,
        action_guidance: Option<ActionGuidanceScores<'_>>,
        frame_weights: Option<&[f64]>,
    ) -> FrameworkResult<CausVidStepOutput> {
        let out = causvid_world_distill_step(
            student_scores,
            teacher_scores,
            fake_critic_scores,
            action_guidance,
            frame_weights,
            &self.cfg,
        )?;

        let next_step = self.total_steps + 1;
        let _ = self.callbacks.emit(TrainEvent::StepEnd {
            step: next_step,
            metrics: &out.metrics,
        })?;

        self.total_steps = next_step;
        self.total_frames += out.per_frame_losses.len();
        let inv_steps = 1.0 / (self.total_steps as f64);
        self.mean_total_loss += (out.total_loss - self.mean_total_loss) * inv_steps;
        self.mean_score_loss += (out.score_loss - self.mean_score_loss) * inv_steps;
        self.mean_action_guidance_loss +=
            (out.action_guidance_loss - self.mean_action_guidance_loss) * inv_steps;
        self.last_total_loss = out.total_loss;

        Ok(out)
    }
}
