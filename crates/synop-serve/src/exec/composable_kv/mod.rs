//! Layer 5 Model-Agnostic Composable Serving Stack (`synop_serve::exec::composable_kv`).
//!
//! Decouples **KV Compression Codec** (`F32`, `INT8`, `FP8_E4M3FN`, `TurboQuant 2/3/4-bit ± 1-bit QJL`)
//! from **Attention Execution & Cache Layout** (`FlashAttention`, `PagedAttention`, `AttentionSink`
//! StreamingLLM ring buffer, `PagedAttentionSink`, `CascadePrefixPaged`), plus a model-agnostic
//! [`RecurrentStatePool`] with stream-ordered CoW snapshot/rollback for DeltaNet/Mamba2/GLA/RWKV layers.
//!
//! External serving engines (e.g., `SynOP-Serve`) compose these primitives freely without embedding
//! any model-specific code inside SynOP's core library crates.

pub mod cache;
mod duo_cache;
pub mod mla_cache;
pub mod policy;
pub mod recurrent_pool;
pub mod spec;

pub use cache::{ComposableKvCache, ComposableKvStats, OffloadedKvSequence};
pub use mla_cache::{MlaLatentKvCache, MlaLatentKvStats, OffloadedMlaSequence};
pub use policy::{
    BlockSparseConfig, DuoHeadProfile, DuoLayerHeadSpec, FastKvTspConfig, KvPruningPolicy,
    KvScorePoolMode, SnapKvConfig,
};
pub use recurrent_pool::{
    OffloadedRecurrentSequence, RecurrentLayerState, RecurrentSeqSnapshot, RecurrentStatePool,
};
pub use spec::{
    AttentionExecutionMode, KvCompressionCodec, LayerKvConfig, RecurrentKvCacheMode,
    ServingComboSpec,
};
