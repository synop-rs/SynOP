//! Thin callback SPI for external telemetry, logging, and lifecycle hooks
//! (e.g., W&B, TensorBoard, OpenTelemetry, HTTP/gRPC webhooks, JSONL sinks).

use std::sync::{Arc, Mutex};

use crate::core::config::{FrameworkResult, MetricMap};

/// Lifecycle events emitted by Layer 6 trainers.
#[derive(Debug, Clone, PartialEq)]
pub enum TrainEvent<'a> {
    TrainStart { max_steps: usize },
    RolloutEnd { step: usize, sample_count: usize, metrics: &'a MetricMap },
    StepEnd { step: usize, metrics: &'a MetricMap },
    WeightSync { step: usize, generation: u64 },
    EvalEnd { step: usize, metrics: &'a MetricMap },
    CheckpointSaved { step: usize, tag: &'a str },
    TrainEnd { total_steps: usize },
}

/// Action a callback may request from the training loop (e.g., early stopping).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CallbackAction {
    #[default]
    Continue,
    StopTraining,
}

/// Open SPI for external logging, monitoring, or orchestration systems.
pub trait Callback: Send + Sync {
    fn on_event(&self, event: TrainEvent<'_>) -> FrameworkResult<CallbackAction>;
}

/// Composable fan-out chain of zero or more callbacks.
#[derive(Default)]
pub struct CallbackChain {
    callbacks: Vec<Arc<dyn Callback>>,
}

impl CallbackChain {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, cb: Arc<dyn Callback>) -> &mut Self {
        self.callbacks.push(cb);
        self
    }

    pub fn is_empty(&self) -> bool {
        self.callbacks.is_empty()
    }

    pub fn emit(&self, event: TrainEvent<'_>) -> FrameworkResult<CallbackAction> {
        let mut action = CallbackAction::Continue;
        for cb in &self.callbacks {
            if cb.on_event(event.clone())? == CallbackAction::StopTraining {
                action = CallbackAction::StopTraining;
            }
        }
        Ok(action)
    }
}

/// Built-in in-memory metric history recorder (useful for tests & programmatic inspection).
#[derive(Debug, Default)]
pub struct HistoryCallback {
    steps: Mutex<Vec<(usize, MetricMap)>>,
    rollouts: Mutex<Vec<(usize, usize, MetricMap)>>,
    syncs: Mutex<Vec<(usize, u64)>>,
    checkpoints: Mutex<Vec<(usize, String)>>,
}

impl HistoryCallback {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn step_history(&self) -> Vec<(usize, MetricMap)> {
        self.steps.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn rollout_history(&self) -> Vec<(usize, usize, MetricMap)> {
        self.rollouts.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn sync_history(&self) -> Vec<(usize, u64)> {
        self.syncs.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn checkpoint_history(&self) -> Vec<(usize, String)> {
        self.checkpoints.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl Callback for HistoryCallback {
    fn on_event(&self, event: TrainEvent<'_>) -> FrameworkResult<CallbackAction> {
        match event {
            TrainEvent::StepEnd { step, metrics } => {
                self.steps.lock().unwrap_or_else(|e| e.into_inner()).push((step, metrics.clone()));
            }
            TrainEvent::RolloutEnd {
                step,
                sample_count,
                metrics,
            } => {
                self.rollouts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((step, sample_count, metrics.clone()));
            }
            TrainEvent::WeightSync { step, generation } => {
                self.syncs.lock().unwrap_or_else(|e| e.into_inner()).push((step, generation));
            }
            TrainEvent::CheckpointSaved { step, tag } => {
                self.checkpoints
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((step, tag.to_owned()));
            }
            _ => {}
        }
        Ok(CallbackAction::Continue)
    }
}
