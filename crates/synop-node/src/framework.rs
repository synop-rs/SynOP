//! Layer 6 (`synop-framework::core`) Node-API v9 bindings (100% Rust `pub use` & Python parity):
//! - `NativeTrainConfig`, `NativeGradAccumController`, `framework_clip_grad_norm_l2`
//! - `NativeInMemoryCheckpointStore`, `NativeHistoryCallback`, `NativeCallbackChain`
//! - `NativeStepSummary`, `NativeTrainRunSummary`, `framework_runtime_catalog`

use std::collections::BTreeMap;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_framework::distill::OpdDivergenceKind;
use synop_framework::{
    clip_grad_norm_l2 as rust_clip_grad_norm_l2, depth_distillation_step, depth_ladder_schedule,
    mean_flow_step, shortcut_scfm_step, Callback, CallbackAction, CallbackChain, CheckpointMeta,
    CheckpointPort, CheckpointSnapshot, DepthDistillationConfig, DepthDistillationMode,
    DiagnosticsCallback, DiagnosticsCallbackConfig, FrameworkError, GradAccumController,
    HistoryCallback, InMemoryCheckpointStore, MeanFlowConfig, MetricMap, ShortcutScfmConfig,
    StepSummary, TrainConfig, TrainEvent, TrainRunSummary,
};

fn fw_err(e: FrameworkError) -> Error {
    Error::new(Status::InvalidArg, e.to_string())
}

#[napi]
pub struct NativeTrainConfig {
    inner: TrainConfig,
}

#[napi]
impl NativeTrainConfig {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        max_steps: Option<u32>,
        grad_accum_steps: Option<u32>,
        learning_rate: Option<f64>,
        max_grad_norm: Option<f64>,
        seed: Option<BigInt>,
        log_every: Option<u32>,
        eval_every: Option<u32>,
        checkpoint_every: Option<u32>,
        weight_sync_every: Option<u32>,
    ) -> Result<Self> {
        let inner = TrainConfig {
            max_steps: max_steps.unwrap_or(100) as usize,
            grad_accum_steps: grad_accum_steps.unwrap_or(1) as usize,
            learning_rate: learning_rate.unwrap_or(1e-4),
            max_grad_norm,
            seed: seed.map_or(42u64, |b| b.get_u64().1),
            log_every: log_every.unwrap_or(1) as usize,
            eval_every: eval_every.map(|v| v as usize),
            checkpoint_every: checkpoint_every.map(|v| v as usize),
            weight_sync_every: weight_sync_every.map(|v| v as usize),
        };
        inner.validate().map_err(fw_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn max_steps(&self) -> u32 {
        self.inner.max_steps as u32
    }
    #[napi(getter)]
    pub fn grad_accum_steps(&self) -> u32 {
        self.inner.grad_accum_steps as u32
    }
    #[napi(getter)]
    pub fn learning_rate(&self) -> f64 {
        self.inner.learning_rate
    }
    #[napi(getter)]
    pub fn max_grad_norm(&self) -> Option<f64> {
        self.inner.max_grad_norm
    }
    #[napi(getter)]
    pub fn seed(&self) -> BigInt {
        BigInt::from(self.inner.seed)
    }
    #[napi(getter)]
    pub fn log_every(&self) -> u32 {
        self.inner.log_every as u32
    }
    #[napi(getter)]
    pub fn eval_every(&self) -> Option<u32> {
        self.inner.eval_every.map(|v| v as u32)
    }
    #[napi(getter)]
    pub fn checkpoint_every(&self) -> Option<u32> {
        self.inner.checkpoint_every.map(|v| v as u32)
    }
    #[napi(getter)]
    pub fn weight_sync_every(&self) -> Option<u32> {
        self.inner.weight_sync_every.map(|v| v as u32)
    }
    #[napi]
    pub fn validate(&self) -> Result<()> {
        self.inner.validate().map_err(fw_err)
    }
}

#[napi]
pub struct NativeGradAccumController {
    inner: GradAccumController,
}

#[napi]
impl NativeGradAccumController {
    #[napi(constructor)]
    pub fn new(accum_steps: u32) -> Self {
        Self {
            inner: GradAccumController::new(accum_steps as usize),
        }
    }
    #[napi]
    pub fn record_micro_step(&mut self) -> bool {
        self.inner.record_micro_step()
    }
    #[napi(getter)]
    pub fn optimizer_step(&self) -> u32 {
        self.inner.optimizer_step() as u32
    }
    #[napi(getter)]
    pub fn accum_scale(&self) -> f64 {
        self.inner.accum_scale() as f64
    }
}

#[napi(object)]
pub struct ClipL2Result {
    pub norm: f64,
    pub grads: Float32Array,
}

#[napi]
pub fn framework_clip_grad_norm_l2(grads: Float32Array, max_norm: f64) -> ClipL2Result {
    let mut g = grads.as_ref().to_vec();
    let norm = rust_clip_grad_norm_l2(&mut g, max_norm);
    ClipL2Result {
        norm,
        grads: Float32Array::new(g),
    }
}

#[napi(object)]
pub struct CheckpointParamEntry {
    pub name: String,
    pub values: Float32Array,
}

#[napi(object)]
pub struct CheckpointMetricEntry {
    pub key: String,
    pub value: f64,
}

#[napi(object)]
pub struct CheckpointSnapshotObj {
    pub tag: String,
    pub step: u32,
    pub weight_generation: BigInt,
    pub params: Vec<CheckpointParamEntry>,
    pub metrics: Vec<CheckpointMetricEntry>,
}

#[napi]
pub struct NativeInMemoryCheckpointStore {
    inner: Arc<InMemoryCheckpointStore>,
}

#[napi]
impl NativeInMemoryCheckpointStore {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: InMemoryCheckpointStore::new(),
        }
    }

    #[napi]
    pub fn save(
        &self,
        tag: String,
        step: u32,
        weight_generation: BigInt,
        param_names: Vec<String>,
        param_values: Vec<Float32Array>,
        metric_keys: Option<Vec<String>>,
        metric_vals: Option<Vec<f64>>,
    ) -> Result<String> {
        if param_names.len() != param_values.len() {
            return Err(Error::new(
                Status::InvalidArg,
                "paramNames and paramValues length mismatch",
            ));
        }
        let mut params = BTreeMap::new();
        for (k, v) in param_names.into_iter().zip(param_values) {
            params.insert(k, v.as_ref().to_vec());
        }
        let mut mm = MetricMap::new();
        if let (Some(ks), Some(vs)) = (metric_keys, metric_vals) {
            for (k, v) in ks.into_iter().zip(vs) {
                mm.insert(k, v);
            }
        }
        let snap = CheckpointSnapshot {
            meta: CheckpointMeta {
                step: step as usize,
                tag,
                weight_generation: weight_generation.get_u64().1,
                metrics: mm,
            },
            params,
            extras: BTreeMap::new(),
        };
        self.inner.save(&snap).map_err(fw_err)
    }

    #[napi]
    pub fn load(&self, tag: String) -> Result<CheckpointSnapshotObj> {
        let snap = self.inner.load(&tag).map_err(fw_err)?;
        Ok(CheckpointSnapshotObj {
            tag: snap.meta.tag,
            step: snap.meta.step as u32,
            weight_generation: BigInt::from(snap.meta.weight_generation),
            params: snap
                .params
                .into_iter()
                .map(|(name, vals)| CheckpointParamEntry {
                    name,
                    values: Float32Array::new(vals),
                })
                .collect(),
            metrics: snap
                .meta
                .metrics
                .scalars
                .into_iter()
                .map(|(key, value)| CheckpointMetricEntry { key, value })
                .collect(),
        })
    }

    #[napi]
    pub fn list_tags(&self) -> Result<Vec<String>> {
        self.inner.list_tags().map_err(fw_err)
    }
}

impl Default for NativeInMemoryCheckpointStore {
    fn default() -> Self {
        Self::new()
    }
}

#[napi(object)]
pub struct StepHistoryItem {
    pub step: u32,
    pub metrics: Vec<CheckpointMetricEntry>,
}

#[napi]
pub struct NativeHistoryCallback {
    inner: Arc<HistoryCallback>,
}

#[napi]
impl NativeHistoryCallback {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: HistoryCallback::new(),
        }
    }

    #[napi]
    pub fn record_step(
        &self,
        step: u32,
        loss: f64,
        metric_keys: Option<Vec<String>>,
        metric_vals: Option<Vec<f64>>,
    ) -> Result<()> {
        let mut mm = MetricMap::new();
        mm.insert("loss", loss);
        if let (Some(ks), Some(vs)) = (metric_keys, metric_vals) {
            for (k, v) in ks.into_iter().zip(vs) {
                mm.insert(k, v);
            }
        }
        let _ = self
            .inner
            .on_event(TrainEvent::StepEnd {
                step: step as usize,
                metrics: &mm,
            })
            .map_err(fw_err)?;
        Ok(())
    }

    #[napi]
    pub fn step_history(&self) -> Vec<StepHistoryItem> {
        self.inner
            .step_history()
            .into_iter()
            .map(|(s, m)| StepHistoryItem {
                step: s as u32,
                metrics: m
                    .scalars
                    .into_iter()
                    .map(|(key, value)| CheckpointMetricEntry { key, value })
                    .collect(),
            })
            .collect()
    }
}

impl Default for NativeHistoryCallback {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
pub struct NativeCallbackChain {
    inner: CallbackChain,
}

#[napi]
impl NativeCallbackChain {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: CallbackChain::new(),
        }
    }
    #[napi]
    pub fn push_history(&mut self, hist: &NativeHistoryCallback) {
        self.inner.push(Arc::clone(&hist.inner) as Arc<dyn Callback>);
    }
    #[napi(getter)]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    #[napi]
    pub fn emit_step_end(
        &self,
        step: u32,
        loss: f64,
        metric_keys: Option<Vec<String>>,
        metric_vals: Option<Vec<f64>>,
    ) -> Result<String> {
        let mut mm = MetricMap::new();
        mm.insert("loss", loss);
        if let (Some(ks), Some(vs)) = (metric_keys, metric_vals) {
            for (k, v) in ks.into_iter().zip(vs) {
                mm.insert(k, v);
            }
        }
        let act = self
            .inner
            .emit(TrainEvent::StepEnd {
                step: step as usize,
                metrics: &mm,
            })
            .map_err(fw_err)?;
        Ok(match act {
            CallbackAction::Continue => "continue".to_string(),
            CallbackAction::StopTraining => "stop".to_string(),
        })
    }
}

impl Default for NativeCallbackChain {
    fn default() -> Self {
        Self::new()
    }
}

#[napi(object)]
pub struct StepSummaryInfo {
    pub step: u32,
    pub loss: f64,
    pub grad_norm: f64,
    pub weight_generation: BigInt,
    pub metrics: Vec<CheckpointMetricEntry>,
}

#[napi]
pub struct NativeStepSummary {
    inner: StepSummary,
}

#[napi]
impl NativeStepSummary {
    #[napi(constructor)]
    pub fn new(
        step: u32,
        loss: f64,
        grad_norm: Option<f64>,
        weight_generation: Option<BigInt>,
        metric_keys: Option<Vec<String>>,
        metric_vals: Option<Vec<f64>>,
    ) -> Self {
        let mut mm = MetricMap::new();
        if let (Some(ks), Some(vs)) = (metric_keys, metric_vals) {
            for (k, v) in ks.into_iter().zip(vs) {
                mm.insert(k, v);
            }
        }
        Self {
            inner: StepSummary {
                step: step as usize,
                loss,
                grad_norm: grad_norm.unwrap_or(0.0),
                weight_generation: weight_generation.map_or(0u64, |b| b.get_u64().1),
                metrics: mm,
            },
        }
    }

    #[napi(getter)]
    pub fn step(&self) -> u32 {
        self.inner.step as u32
    }
    #[napi(getter)]
    pub fn loss(&self) -> f64 {
        self.inner.loss
    }
    #[napi(getter)]
    pub fn grad_norm(&self) -> f64 {
        self.inner.grad_norm
    }
    #[napi(getter)]
    pub fn weight_generation(&self) -> BigInt {
        BigInt::from(self.inner.weight_generation)
    }
    #[napi(getter)]
    pub fn metrics(&self) -> Vec<CheckpointMetricEntry> {
        self.inner
            .metrics
            .scalars
            .iter()
            .map(|(key, &value)| CheckpointMetricEntry {
                key: key.clone(),
                value,
            })
            .collect()
    }
    #[napi]
    pub fn to_info(&self) -> StepSummaryInfo {
        StepSummaryInfo {
            step: self.inner.step as u32,
            loss: self.inner.loss,
            grad_norm: self.inner.grad_norm,
            weight_generation: BigInt::from(self.inner.weight_generation),
            metrics: self.metrics(),
        }
    }
}

#[napi(object)]
pub struct TrainRunSummaryInfo {
    pub total_steps: u32,
    pub stopped_early: bool,
    pub final_loss: f64,
    pub final_weight_generation: BigInt,
    pub last_metrics: Vec<CheckpointMetricEntry>,
}

#[napi]
pub struct NativeTrainRunSummary {
    inner: TrainRunSummary,
}

#[napi]
impl NativeTrainRunSummary {
    #[napi(constructor)]
    pub fn new(
        total_steps: u32,
        stopped_early: bool,
        final_loss: f64,
        final_weight_generation: Option<BigInt>,
        metric_keys: Option<Vec<String>>,
        metric_vals: Option<Vec<f64>>,
    ) -> Self {
        let mut mm = MetricMap::new();
        if let (Some(ks), Some(vs)) = (metric_keys, metric_vals) {
            for (k, v) in ks.into_iter().zip(vs) {
                mm.insert(k, v);
            }
        }
        Self {
            inner: TrainRunSummary {
                total_steps: total_steps as usize,
                stopped_early,
                final_loss,
                final_weight_generation: final_weight_generation.map_or(0u64, |b| b.get_u64().1),
                last_metrics: mm,
            },
        }
    }

    #[napi(getter)]
    pub fn total_steps(&self) -> u32 {
        self.inner.total_steps as u32
    }
    #[napi(getter)]
    pub fn stopped_early(&self) -> bool {
        self.inner.stopped_early
    }
    #[napi(getter)]
    pub fn final_loss(&self) -> f64 {
        self.inner.final_loss
    }
    #[napi(getter)]
    pub fn final_weight_generation(&self) -> BigInt {
        BigInt::from(self.inner.final_weight_generation)
    }
    #[napi(getter)]
    pub fn last_metrics(&self) -> Vec<CheckpointMetricEntry> {
        self.inner
            .last_metrics
            .scalars
            .iter()
            .map(|(key, &value)| CheckpointMetricEntry {
                key: key.clone(),
                value,
            })
            .collect()
    }
    #[napi]
    pub fn to_info(&self) -> TrainRunSummaryInfo {
        TrainRunSummaryInfo {
            total_steps: self.inner.total_steps as u32,
            stopped_early: self.inner.stopped_early,
            final_loss: self.inner.final_loss,
            final_weight_generation: BigInt::from(self.inner.final_weight_generation),
            last_metrics: self.last_metrics(),
        }
    }
}

#[napi]
pub struct NativeDiagnosticsCallback {
    inner: Arc<DiagnosticsCallback>,
}

#[napi]
impl NativeDiagnosticsCallback {
    #[napi(constructor)]
    pub fn new(
        model_name: Option<String>,
        every_n_steps: Option<u32>,
        max_history: Option<u32>,
        spike_z_threshold: Option<f64>,
        stop_on_critical: Option<bool>,
    ) -> Self {
        let cfg = DiagnosticsCallbackConfig {
            model_name: model_name.unwrap_or_else(|| "synop_model".to_owned()),
            every_n_steps: every_n_steps.unwrap_or(1).max(1) as usize,
            max_history: max_history.unwrap_or(128).max(1) as usize,
            spike_z_threshold: spike_z_threshold.unwrap_or(4.5),
            stop_on_critical: stop_on_critical.unwrap_or(false),
        };
        Self { inner: DiagnosticsCallback::new(cfg) }
    }

    #[napi]
    pub fn on_step_end(&self, step: u32, metric_keys: Vec<String>, metric_vals: Vec<f64>) -> Result<String> {
        let mut mm = MetricMap::new();
        for (k, v) in metric_keys.into_iter().zip(metric_vals) {
            mm.insert(k, v);
        }
        let act = self
            .inner
            .on_event(TrainEvent::StepEnd { step: step as usize, metrics: &mm })
            .map_err(fw_err)?;
        Ok(match act {
            CallbackAction::Continue => "continue".to_owned(),
            CallbackAction::StopTraining => "stop".to_owned(),
        })
    }

    #[napi(getter)]
    pub fn snapshot_count(&self) -> u32 {
        self.inner.snapshot_history().len() as u32
    }

    #[napi]
    pub fn export_latest_json(&self) -> Option<String> {
        self.inner.export_latest_json()
    }

    #[napi]
    pub fn export_latest_markdown(&self) -> Option<String> {
        self.inner.export_latest_markdown()
    }

    #[napi]
    pub fn export_latest_html(&self) -> Option<String> {
        self.inner.export_latest_html()
    }
}

#[napi(object)]
pub struct FrameworkRuntimeCatalogInfo {
    pub callback_actions: Vec<String>,
    pub train_event_kinds: Vec<String>,
    pub exported_symbol_count: u32,
}

/// Enumerates `synop-framework` core runtime types.
#[napi]
#[allow(clippy::type_complexity)]
pub fn framework_runtime_catalog() -> FrameworkRuntimeCatalogInfo {
    FrameworkRuntimeCatalogInfo {
        callback_actions: vec![
            format!("{:?}", CallbackAction::Continue),
            format!("{:?}", CallbackAction::StopTraining),
        ],
        train_event_kinds: vec![
            "TrainStart".to_string(),
            "StepStart".to_string(),
            "StepEnd".to_string(),
            "EvalEnd".to_string(),
            "CheckpointSaved".to_string(),
            "WeightsSynced".to_string(),
            "TrainEnd".to_string(),
        ],
        exported_symbol_count: 17,
    }
}

fn parse_depth_distillation_mode(mode: &str) -> Result<DepthDistillationMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "ladder" => Ok(DepthDistillationMode::Ladder),
        "top_teacher" | "top-teacher" | "topteacher" => Ok(DepthDistillationMode::TopTeacher),
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unknown depth distillation mode '{other}' (expected 'ladder' or 'top_teacher')"
            ),
        )),
    }
}

fn parse_depth_divergence(
    kind: &str,
    jsd_beta: Option<f64>,
    skew_alpha: Option<f64>,
) -> Result<OpdDivergenceKind> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "forward_kl" | "forward-kl" => Ok(OpdDivergenceKind::ForwardKl),
        "reverse_kl" | "reverse-kl" => Ok(OpdDivergenceKind::ReverseKl),
        "jsd" | "generalized_jsd" | "generalized-jsd" => Ok(OpdDivergenceKind::GeneralizedJsd {
            beta: jsd_beta.unwrap_or(0.5),
        }),
        "skew_kl" | "skew-kl" => Ok(OpdDivergenceKind::SkewKl {
            alpha: skew_alpha.unwrap_or(0.1),
        }),
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unknown depth distillation divergence '{other}' (expected 'forward_kl', 'reverse_kl', 'jsd', or 'skew_kl')"
            ),
        )),
    }
}

#[napi(object)]
pub struct DepthDistillationStepResult {
    pub student_depth: u32,
    pub teacher_depth: u32,
    pub kl_loss: f64,
    pub ce_loss: f64,
    pub anchor_kl_loss: f64,
    pub total_loss: f64,
    #[napi(js_name = "teacherStudentTop1Match")]
    pub teacher_student_top1_match: bool,
    pub self_spec_accept_prob: f64,
    pub d_student_logits: Vec<f64>,
}

/// Returns the canonical `(studentDepth, teacherDepth)` schedule pairs for `1..maxLoops` under
/// `'ladder'` (`[(1, 2), (2, 3), ...]`) or `'top_teacher'` (`[(1, K), (2, K), ...]`).
#[napi(js_name = "frameworkDepthLadderSchedule")]
pub fn framework_depth_ladder_schedule(
    max_loops: u32,
    mode: Option<String>,
) -> Result<Vec<Vec<u32>>> {
    let parsed_mode = parse_depth_distillation_mode(mode.as_deref().unwrap_or("ladder"))?;
    let pairs = depth_ladder_schedule(max_loops as usize, parsed_mode).map_err(fw_err)?;
    Ok(pairs
        .into_iter()
        .map(|(s, t)| vec![s as u32, t as u32])
        .collect())
}

/// Evaluates one model-agnostic elastic depth distillation step between `studentLogits` and frozen
/// `teacherLogits`, returning losses, top-1 match, exact 1-token self-speculative acceptance
/// probability, and exact analytical gradients `dStudentLogits`.
#[napi(js_name = "frameworkDepthDistillationStep")]
#[allow(clippy::too_many_arguments)]
pub fn framework_depth_distillation_step(
    student_logits: Vec<f64>,
    teacher_logits: Vec<f64>,
    student_depth: Option<u32>,
    teacher_depth: Option<u32>,
    max_loops: Option<u32>,
    temperature: Option<f64>,
    mode: Option<String>,
    divergence: Option<String>,
    jsd_beta: Option<f64>,
    skew_alpha: Option<f64>,
    kl_weight: Option<f64>,
    ce_weight: Option<f64>,
    anchor_kl_weight: Option<f64>,
    anchor_logits: Option<Vec<f64>>,
    target_token: Option<u32>,
) -> Result<DepthDistillationStepResult> {
    let parsed_mode = parse_depth_distillation_mode(mode.as_deref().unwrap_or("ladder"))?;
    let parsed_div = parse_depth_divergence(
        divergence.as_deref().unwrap_or("forward_kl"),
        jsd_beta,
        skew_alpha,
    )?;

    let s_depth = student_depth.unwrap_or(1) as usize;
    let t_depth = match teacher_depth {
        Some(t) => t as usize,
        None => match parsed_mode {
            DepthDistillationMode::Ladder => s_depth.saturating_add(1),
            DepthDistillationMode::TopTeacher => max_loops
                .map(|m| m as usize)
                .unwrap_or_else(|| s_depth.saturating_add(1).max(4)),
        },
    };
    let effective_max_loops = match max_loops {
        Some(m) => m as usize,
        None => t_depth.max(s_depth).max(4),
    };

    let cfg = DepthDistillationConfig {
        max_loops: effective_max_loops,
        temperature: temperature.unwrap_or(1.0),
        mode: parsed_mode,
        divergence: parsed_div,
        kl_weight: kl_weight.unwrap_or(1.0),
        ce_weight: ce_weight.unwrap_or(0.0),
        anchor_kl_weight: anchor_kl_weight.unwrap_or(0.05),
    };

    let out = depth_distillation_step(
        &student_logits,
        &teacher_logits,
        anchor_logits.as_deref(),
        target_token.map(|t| t as usize),
        s_depth,
        t_depth,
        &cfg,
    )
    .map_err(fw_err)?;

    Ok(DepthDistillationStepResult {
        student_depth: out.student_depth as u32,
        teacher_depth: out.teacher_depth as u32,
        kl_loss: out.kl_loss,
        ce_loss: out.ce_loss,
        anchor_kl_loss: out.anchor_kl_loss,
        total_loss: out.total_loss,
        teacher_student_top1_match: out.teacher_student_top1_match,
        self_spec_accept_prob: out.self_spec_accept_prob,
        d_student_logits: out.d_student_logits,
    })
}

// ============================================================================
// MeanFlow & Shortcut/SCFM Diffusion/Flow Velocity Distillation
// ============================================================================

#[napi(object)]
pub struct MeanFlowStepResult {
    pub r: f64,
    pub t: f64,
    pub interval_span: f64,
    pub u_target: Vec<f64>,
    pub adaptive_weight: f64,
    pub mse_loss: f64,
    pub loss: f64,
    pub effective_potential_loss: f64,
    pub one_step_nfe_residual: f64,
    #[napi(js_name = "dUPred")]
    pub d_u_pred: Vec<f64>,
}

/// Evaluates the exact MeanFlow average-velocity loss and analytical gradient `dUPred`
/// over continuous interval `[r, t]` (`0 <= r <= t <= 1`).
#[napi(js_name = "frameworkMeanFlowStep")]
#[allow(clippy::too_many_arguments)]
pub fn framework_mean_flow_step(
    u_pred: Vec<f64>,
    v_t: Vec<f64>,
    jvp_du_dt: Vec<f64>,
    r: f64,
    t: f64,
    adaptive_p: Option<f64>,
    adaptive_c: Option<f64>,
    jvp_clip_norm: Option<f64>,
) -> Result<MeanFlowStepResult> {
    let defaults = MeanFlowConfig::default();
    let cfg = MeanFlowConfig {
        adaptive_p: adaptive_p.unwrap_or(defaults.adaptive_p),
        adaptive_c: adaptive_c.unwrap_or(defaults.adaptive_c),
        jvp_clip_norm,
    };
    let out = mean_flow_step(&u_pred, &v_t, &jvp_du_dt, r, t, &cfg).map_err(fw_err)?;
    Ok(MeanFlowStepResult {
        r: out.r,
        t: out.t,
        interval_span: out.interval_span,
        u_target: out.u_target,
        adaptive_weight: out.adaptive_weight,
        mse_loss: out.mse_loss,
        loss: out.loss,
        effective_potential_loss: out.effective_potential_loss,
        one_step_nfe_residual: out.one_step_nfe_residual,
        d_u_pred: out.d_u_pred,
    })
}

#[napi(object)]
pub struct ShortcutScfmStepResult {
    pub t: f64,
    pub step_size_d: f64,
    pub s_target: Vec<f64>,
    pub sc_loss: f64,
    pub fm_loss: f64,
    pub cumulative_loss: f64,
    pub total_loss: f64,
    #[napi(js_name = "dS2d")]
    pub d_s_2d: Vec<f64>,
    #[napi(js_name = "dSBase")]
    pub d_s_base: Option<Vec<f64>>,
}

/// Evaluates one Shortcut Models / Self-Consistent Flow Matching (SCFM) distillation step
/// with exact analytical gradients `dS2d` (and optional `dSBase`).
#[napi(js_name = "frameworkShortcutScfmStep")]
#[allow(clippy::too_many_arguments)]
pub fn framework_shortcut_scfm_step(
    s_2d: Vec<f64>,
    s_1: Vec<f64>,
    s_2: Vec<f64>,
    t: f64,
    step_size_d: f64,
    s_base: Option<Vec<f64>>,
    v_true: Option<Vec<f64>>,
    cumulative_target: Option<Vec<f64>>,
    sc_weight: Option<f64>,
    fm_weight: Option<f64>,
    cumulative_weight: Option<f64>,
) -> Result<ShortcutScfmStepResult> {
    let fm_anchor = match (&s_base, &v_true) {
        (Some(sb), Some(vt)) => Some((sb.as_slice(), vt.as_slice())),
        (None, None) => None,
        _ => {
            return Err(Error::new(
                Status::InvalidArg,
                "shortcutScfmStep requires both sBase and vTrue when providing fmAnchor",
            ));
        }
    };
    let defaults = ShortcutScfmConfig::default();
    let cfg = ShortcutScfmConfig {
        sc_weight: sc_weight.unwrap_or(defaults.sc_weight),
        fm_weight: fm_weight.unwrap_or(defaults.fm_weight),
        cumulative_weight: cumulative_weight.unwrap_or(defaults.cumulative_weight),
    };
    let out = shortcut_scfm_step(
        &s_2d,
        &s_1,
        &s_2,
        t,
        step_size_d,
        fm_anchor,
        cumulative_target.as_deref(),
        &cfg,
    )
    .map_err(fw_err)?;
    Ok(ShortcutScfmStepResult {
        t: out.t,
        step_size_d: out.step_size_d,
        s_target: out.s_target,
        sc_loss: out.sc_loss,
        fm_loss: out.fm_loss,
        cumulative_loss: out.cumulative_loss,
        total_loss: out.total_loss,
        d_s_2d: out.d_s_2d,
        d_s_base: out.d_s_base,
    })
}
