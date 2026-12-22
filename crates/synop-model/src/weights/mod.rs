//! Class 156 — `crates/synop-model/src/weights`:
//! Strict 3-Way Split Pillar #2 (Zero-Copy WeightBank, 48B WeightShardEntry, ZIP-Slip Guarded
//! ShardedWeightManifest, 0B ZST AliasGroupVerifier, and 0-E0191 WeightSource DIP).

mod bank;
mod manifest;
mod sources;

pub use bank::{
    AliasGroupVerifier, BoundWeightView, WeightBank, WeightBufferBinder, WeightBufferView,
};
pub use manifest::{ParamOverlayResolver, ShardedWeightManifest, WeightShardEntry};
pub use sources::{
    GgufWeightSource, QuantizedMemoryWeightSource, SafetensorsWeightSource, WeightSource,
    WeightSourceLoader, WeightSourceRegistry,
};
