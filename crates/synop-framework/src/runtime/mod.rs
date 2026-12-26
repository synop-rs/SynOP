//! Shared Layer-6 training runtime infrastructure: distributed weight-sync resharding
//! (`synop-dist`), serving/reference-policy adapters, and the open Layer 4+5
//! `UnifiedRuntimeHub` bridge (`synop-model`, `synop-serve`).
//!
//! Shared across [`crate::supervised`], [`crate::alignment`], [`crate::distill`], and [`crate::rl`].

pub mod adapters;
pub mod l45_bridge;
pub mod reshard;

pub use adapters::{
    CachedRefPolicy, HotSwapWeightSync, LocalServeRollout, LoraDisableRef, NoOpWeightSync,
};
pub use l45_bridge::{
    SynopPolicyWeightBus, UnifiedHubRefPolicy, UnifiedHubRolloutBackend, UnifiedHubWeightSync,
};
pub use reshard::WeightSyncResharder;
