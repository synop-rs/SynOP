//! Thin callback SPI for external telemetry, logging, and lifecycle hooks
//! (e.g., W&B, TensorBoard, OpenTelemetry, HTTP/gRPC webhooks, JSONL sinks).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use synop_inspect::{
    DiagnosticsSnapshot, InspectReport, OnlineWelfordState, SeverityLevel,
};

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

/// Optional user hook invoked every `every_n_steps` inside [`DiagnosticsCallback`] to attach
/// full Jacobian Lens, GradientChecker, or NormChecker snapshots to the training loop.
pub type DiagnosticsProbeFn =
    dyn Fn(usize, &MetricMap) -> Option<DiagnosticsSnapshot> + Send + Sync;

/// Configuration for [`DiagnosticsCallback`].
#[derive(Debug, Clone)]
pub struct DiagnosticsCallbackConfig {
    pub model_name: String,
    pub every_n_steps: usize,
    pub max_history: usize,
    pub spike_z_threshold: f64,
    pub stop_on_critical: bool,
}

impl Default for DiagnosticsCallbackConfig {
    fn default() -> Self {
        Self {
            model_name: "synop_model".to_owned(),
            every_n_steps: 1,
            max_history: 128,
            spike_z_threshold: 4.5,
            stop_on_critical: false,
        }
    }
}

struct DiagnosticsCallbackState {
    loss_welford: OnlineWelfordState,
    grad_welford: OnlineWelfordState,
    snapshots: VecDeque<DiagnosticsSnapshot>,
}

/// Drop-in training & RL diagnostics callback bridging Layer 6 trainers (`CallbackChain`)
/// directly to `synop-inspect`'s `DiagnosticsSnapshot` (JSON / Markdown / HTML exporters),
/// Welford spike detection, and optional early-stop-on-critical guard.
pub struct DiagnosticsCallback {
    config: DiagnosticsCallbackConfig,
    probe: Option<Arc<DiagnosticsProbeFn>>,
    state: Mutex<DiagnosticsCallbackState>,
}

impl DiagnosticsCallback {
    pub fn new(config: DiagnosticsCallbackConfig) -> Arc<Self> {
        let cap = config.max_history.max(1);
        Arc::new(Self {
            config,
            probe: None,
            state: Mutex::new(DiagnosticsCallbackState {
                loss_welford: OnlineWelfordState::default(),
                grad_welford: OnlineWelfordState::default(),
                snapshots: VecDeque::with_capacity(cap.min(256)),
            }),
        })
    }

    pub fn with_probe(
        config: DiagnosticsCallbackConfig,
        probe: Arc<DiagnosticsProbeFn>,
    ) -> Arc<Self> {
        let cap = config.max_history.max(1);
        Arc::new(Self {
            config,
            probe: Some(probe),
            state: Mutex::new(DiagnosticsCallbackState {
                loss_welford: OnlineWelfordState::default(),
                grad_welford: OnlineWelfordState::default(),
                snapshots: VecDeque::with_capacity(cap.min(256)),
            }),
        })
    }

    pub fn latest_snapshot(&self) -> Option<DiagnosticsSnapshot> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshots
            .back()
            .cloned()
    }

    pub fn snapshot_history(&self) -> Vec<DiagnosticsSnapshot> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshots
            .iter()
            .cloned()
            .collect()
    }

    pub fn export_latest_json(&self) -> Option<String> {
        self.latest_snapshot().map(|s| s.to_json())
    }

    pub fn export_latest_markdown(&self) -> Option<String> {
        self.latest_snapshot().map(|s| s.to_markdown())
    }

    pub fn export_latest_html(&self) -> Option<String> {
        self.latest_snapshot().map(|s| s.to_html())
    }
}

impl Callback for DiagnosticsCallback {
    fn on_event(&self, event: TrainEvent<'_>) -> FrameworkResult<CallbackAction> {
        let TrainEvent::StepEnd { step, metrics } = event else {
            return Ok(CallbackAction::Continue);
        };
        let stride = self.config.every_n_steps.max(1);
        if step % stride != 0 {
            return Ok(CallbackAction::Continue);
        }

        let mut report = InspectReport::new(step as u64);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());

        for (k, &v) in metrics.scalars.iter() {
            if !v.is_finite() {
                report.push_finding(
                    SeverityLevel::Critical,
                    "metric_non_finite",
                    0,
                    format!("step {step}: metric `{k}` became non-finite ({v})"),
                );
            }
        }

        if let Some(loss) = metrics.get("loss") {
            if loss.is_finite() {
                if st.loss_welford.count >= 5 {
                    let std = st.loss_welford.variance().max(0.0).sqrt();
                    if std > 1e-12 {
                        let z = (loss - st.loss_welford.mean).abs() / std;
                        if z > self.config.spike_z_threshold {
                            report.push_finding(
                                SeverityLevel::Warn,
                                "loss_spike",
                                0,
                                format!(
                                    "step {step}: loss={loss:.6} deviates {z:.2}σ from running mean {:.6}",
                                    st.loss_welford.mean
                                ),
                            );
                        }
                    }
                }
                st.loss_welford.update_slice(&[loss as f32]);
            }
        }

        if let Some(gn) = metrics.get("grad_norm") {
            if gn.is_finite() {
                if st.grad_welford.count >= 5 {
                    let std = st.grad_welford.variance().max(0.0).sqrt();
                    if std > 1e-12 {
                        let z = (gn - st.grad_welford.mean).abs() / std;
                        if z > self.config.spike_z_threshold {
                            report.push_finding(
                                SeverityLevel::Warn,
                                "grad_norm_spike",
                                0,
                                format!(
                                    "step {step}: grad_norm={gn:.6} deviates {z:.2}σ from running mean {:.6}",
                                    st.grad_welford.mean
                                ),
                            );
                        }
                    }
                }
                st.grad_welford.update_slice(&[gn as f32]);
            }
        }

        let mut snapshot = match &self.probe {
            Some(p) => p(step, metrics)
                .unwrap_or_else(|| DiagnosticsSnapshot::new(step as u64, &self.config.model_name)),
            None => DiagnosticsSnapshot::new(step as u64, &self.config.model_name),
        };
        snapshot.findings.extend(report.findings);

        let has_critical = snapshot.has_critical();
        let max_hist = self.config.max_history.max(1);
        if st.snapshots.len() >= max_hist {
            st.snapshots.pop_front();
        }
        st.snapshots.push_back(snapshot);

        if self.config.stop_on_critical && has_critical {
            Ok(CallbackAction::StopTraining)
        } else {
            Ok(CallbackAction::Continue)
        }
    }
}

#[cfg(test)]
mod diagnostics_callback_tests {
    use super::*;

    #[test]
    fn detects_non_finite_metric_and_requests_stop_on_critical() {
        let cb = DiagnosticsCallback::new(DiagnosticsCallbackConfig {
            model_name: "policy_rl".to_owned(),
            every_n_steps: 1,
            max_history: 16,
            spike_z_threshold: 3.0,
            stop_on_critical: true,
        });
        let mut chain = CallbackChain::new();
        chain.push(Arc::clone(&cb) as Arc<dyn Callback>);

        for step in 1..=6 {
            let mut m = MetricMap::new();
            m.insert("loss", 1.0 + 0.01 * (step as f64));
            m.insert("grad_norm", 0.5 + 0.005 * (step as f64));
            let act = chain.emit(TrainEvent::StepEnd { step, metrics: &m }).unwrap();
            assert_eq!(act, CallbackAction::Continue);
        }

        // Inject a huge spike -> Warn (still Continue)
        let mut spike_m = MetricMap::new();
        spike_m.insert("loss", 50.0);
        spike_m.insert("grad_norm", 0.5);
        assert_eq!(
            chain.emit(TrainEvent::StepEnd { step: 7, metrics: &spike_m }).unwrap(),
            CallbackAction::Continue
        );
        let snap7 = cb.latest_snapshot().unwrap();
        assert!(snap7.findings.iter().any(|f| f.category == "loss_spike"));

        // Inject NaN -> Critical -> StopTraining
        let mut nan_m = MetricMap::new();
        nan_m.insert("loss", f64::NAN);
        assert_eq!(
            chain.emit(TrainEvent::StepEnd { step: 8, metrics: &nan_m }).unwrap(),
            CallbackAction::StopTraining
        );
        assert!(cb.export_latest_json().unwrap().contains("metric_non_finite"));
        assert!(cb.export_latest_markdown().unwrap().contains("policy_rl"));
        let html = cb.export_latest_html().unwrap();
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("metric_non_finite"));
    }
}
