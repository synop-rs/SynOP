//! Native Rust Qwen3.5-4B Hybrid Multimodal & Text Implementation (`synop_nn::qwen35`).
//!
//! Full coverage of `Qwen/Qwen3.5-4B` (738 tensors):
//! - 32-layer 3:1 Hybrid Text Backbone (24 Gated DeltaNet + 8 Gated Full Attention w/ Partial MRoPE)
//! - 24-layer Multimodal Vision Encoder (`Qwen35VisionModel` + 2D Vision RoPE + PatchMerger)
//! - 1-step Multi-Token Prediction Speculative Drafting Head (`Qwen35MtpHead`)
//! - Zero-copy sharded Safetensors loader (`Qwen35Model::from_hf_dir`)

pub mod config;
pub mod layers;
pub mod model;
pub mod mtp;
pub mod vision;

pub use config::{Qwen35Config, Qwen35LayerType, Qwen35TextConfig, Qwen35VisionConfig};
pub use layers::{
    qwen35_embed_lookup, qwen35_linear, Qwen35DecoderLayer, Qwen35GatedAttention,
    Qwen35GatedDeltaNet, Qwen35Mlp, Qwen35ProjectedQkv, Qwen35TokenMixer,
};
pub use model::Qwen35Model;
pub use mtp::Qwen35MtpHead;
pub use vision::{Qwen35VisionBlock, Qwen35VisionModel};
