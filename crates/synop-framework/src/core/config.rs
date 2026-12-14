//! Core training configuration, errors, and structured metric maps.

use std::collections::BTreeMap;
use std::fmt;

/// Unified error type for Layer 6 `synop-framework` and `synop::rl`.
#[derive(Debug, Clone, PartialEq)]
pub enum FrameworkError {
    InvalidConfig(String),
    ShapeMismatch { expected: String, actual: String },
    EmptyBatch(&'static str),
    RolloutError(String),
    RewardError(String),
    PolicyError(String),
    EnvError(String),
    WeightSyncError(String),
    CheckpointError(String),
    NumericalError(String),
    ExternalServiceError(String),
}

impl fmt::Display for FrameworkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid config: {m}"),
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "shape mismatch: expected {expected}, got {actual}")
            }
            Self::EmptyBatch(ctx) => write!(f, "empty batch in {ctx}"),
            Self::RolloutError(m) => write!(f, "rollout error: {m}"),
            Self::RewardError(m) => write!(f, "reward error: {m}"),
            Self::PolicyError(m) => write!(f, "policy error: {m}"),
            Self::EnvError(m) => write!(f, "environment error: {m}"),
            Self::WeightSyncError(m) => write!(f, "weight sync error: {m}"),
            Self::CheckpointError(m) => write!(f, "checkpoint error: {m}"),
            Self::NumericalError(m) => write!(f, "numerical error: {m}"),
            Self::ExternalServiceError(m) => write!(f, "external service error: {m}"),
        }
    }
}

impl std::error::Error for FrameworkError {}

pub type FrameworkResult<T> = Result<T, FrameworkError>;

/// Deterministic, ordered scalar metrics map emitted per training/rollout/eval step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MetricMap {
    pub scalars: BTreeMap<String, f64>,
}

impl MetricMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: impl Into<String>, value: f64) -> &mut Self {
        self.scalars.insert(key.into(), value);
        self
    }

    pub fn get(&self, key: &str) -> Option<f64> {
        self.scalars.get(key).copied()
    }

    pub fn extend_with_prefix(&mut self, prefix: &str, other: &MetricMap) {
        for (k, &v) in &other.scalars {
            self.scalars.insert(format!("{prefix}{k}"), v);
        }
    }

    pub fn len(&self) -> usize {
        self.scalars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.scalars.is_empty()
    }
}

/// Minimal, domain-agnostic training loop configuration (TRL `TrainingArguments` spirit,
/// stripped down so external orchestrators and libraries stay in control).
#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    pub max_steps: usize,
    pub grad_accum_steps: usize,
    pub learning_rate: f64,
    pub max_grad_norm: Option<f64>,
    pub seed: u64,
    pub log_every: usize,
    pub eval_every: Option<usize>,
    pub checkpoint_every: Option<usize>,
    pub weight_sync_every: Option<usize>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            max_steps: 100,
            grad_accum_steps: 1,
            learning_rate: 1e-4,
            max_grad_norm: Some(1.0),
            seed: 42,
            log_every: 1,
            eval_every: None,
            checkpoint_every: None,
            weight_sync_every: Some(1),
        }
    }
}

impl TrainConfig {
    pub fn validate(&self) -> FrameworkResult<()> {
        if self.grad_accum_steps == 0 {
            return Err(FrameworkError::InvalidConfig(
                "grad_accum_steps must be >= 1".to_owned(),
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(FrameworkError::InvalidConfig(
                "learning_rate must be finite and > 0".to_owned(),
            ));
        }
        if let Some(clip) = self.max_grad_norm {
            if !clip.is_finite() || clip <= 0.0 {
                return Err(FrameworkError::InvalidConfig(
                    "max_grad_norm must be finite and > 0".to_owned(),
                ));
            }
        }
        Ok(())
    }
}
