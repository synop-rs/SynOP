//! Minimal shared training loop utilities: gradient accumulation, L2 grad clipping,
//! and step/run summaries.

use crate::core::config::MetricMap;

/// Tracks micro-batch gradient accumulation boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradAccumController {
    accum_steps: usize,
    micro_step: usize,
    optimizer_step: usize,
}

impl GradAccumController {
    pub fn new(accum_steps: usize) -> Self {
        Self {
            accum_steps: accum_steps.max(1),
            micro_step: 0,
            optimizer_step: 0,
        }
    }

    /// Records one micro-batch and returns `true` when an optimizer step should fire.
    pub fn record_micro_step(&mut self) -> bool {
        self.micro_step += 1;
        if self.micro_step >= self.accum_steps {
            self.micro_step = 0;
            self.optimizer_step += 1;
            true
        } else {
            false
        }
    }

    pub fn optimizer_step(&self) -> usize {
        self.optimizer_step
    }

    pub fn accum_scale(&self) -> f32 {
        1.0 / (self.accum_steps as f32)
    }
}

/// In-place global L2 gradient norm clipping delegating to overflow-safe `synop_math::vector_norm`.
pub fn clip_grad_norm_l2(grads: &mut [f32], max_norm: f64) -> f64 {
    let grads_f64: Vec<f64> = grads.iter().map(|&g| g as f64).collect();
    let norm = synop_math::vector_norm(&grads_f64, synop_math::NormKind::L2).unwrap_or(0.0);
    if norm > max_norm && norm > 0.0 {
        let scale = (max_norm / norm) as f32;
        for g in grads.iter_mut() {
            *g *= scale;
        }
    }
    norm
}

/// Summary returned by a single trainer step.
#[derive(Debug, Clone, PartialEq)]
pub struct StepSummary {
    pub step: usize,
    pub loss: f64,
    pub grad_norm: f64,
    pub weight_generation: u64,
    pub metrics: MetricMap,
}

/// Summary returned after running a multi-step training loop.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainRunSummary {
    pub total_steps: usize,
    pub stopped_early: bool,
    pub final_loss: f64,
    pub final_weight_generation: u64,
    pub last_metrics: MetricMap,
}
