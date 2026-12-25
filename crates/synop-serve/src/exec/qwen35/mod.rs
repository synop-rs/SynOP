//! Layer 5 Production Qwen3.5-4B Hybrid Serving Engine (`TurboQuant × PagedAttention` + `Gated DeltaNet`).
//!
//! Combines:
//! - [`HybridTurboPagedCache`]: Physical PagedAttention KV pools ONLY for the 8 Full-Attention layers
//!   (+ optional 1 MTP layer) with selectable [`HybridKvMode`] (`F32Paged`, `Int8Paged`, `Fp8Paged`,
//!   `TurboQuant2BitQjl`, `TurboQuant3BitFast`, `TurboQuant3BitQjl`, `TurboQuant4BitFast`,
//!   `TurboQuant4BitQjl`), paired with O(1) recurrent state slots ONLY for the 24 Gated DeltaNet layers.
//! - [`Qwen35ServingEngine`]: End-to-end multimodal & text serving engine supporting sharded Safetensors
//!   checkpoints, Vision encoding, continuous-batching decode (`decode_step_batch`), lossless 1-step MTP
//!   speculative decoding with dual KV/DeltaNet rollback (`decode_step_mtp`), and telemetry reporting.

pub mod cache;
pub mod engine;

pub use cache::{
    DeltaNetLayerState, DeltaNetSeqSnapshot, HybridKvMode, HybridKvPoolLayer, HybridMemoryStats,
    HybridTurboPagedCache,
};
pub use engine::{
    Qwen35EngineConfig, Qwen35GenTelemetry, Qwen35SamplingConfig, Qwen35ServingEngine,
};
