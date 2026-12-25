//! Shared Layer-6 training runtime infrastructure: distributed weight-sync resharding
//! (`synop-dist`) and serving/reference-policy adapters (`synop-model`, `synop-serve`).
//!
//! Shared across [`crate::supervised`], [`crate::alignment`], [`crate::distill`], and [`crate::rl`].

pub mod adapters;
pub mod reshard;

pub use adapters::{
    CachedRefPolicy, HotSwapWeightSync, LocalServeRollout, LoraDisableRef, NoOpWeightSync,
};
pub use reshard::WeightSyncResharder;
