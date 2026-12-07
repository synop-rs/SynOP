//! # `synop-autograd`
//!
//! SynOP v1.3 L2/L3a Reverse-Mode Automatic Differentiation (`Tape`, `TrackedTensor`, `GradStore`)
//! and Fused Device-Resident `AdamW` Optimizer (zero external crates).

pub mod optim;
pub mod tape;

pub use optim::{
    AdamW, AdamWConfig, CosineWarmupScheduler, GradAccumulator, Sgd, SgdConfig, clip_grad_norm_,
};
pub use tape::{GradStore, NodeId, Tape, TrackedTensor};
