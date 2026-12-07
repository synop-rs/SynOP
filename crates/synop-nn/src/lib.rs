//! # `synop-nn`
//!
//! SynOP v1.3 L4 Neural Network Modules, Pre-Allocated KV-Cache, and Complete `LlamaForCausalLM`
//! with FP32 / `MixedBf16` AMP training, `Safetensors` v1 checkpointing, and incremental decode
//! (zero external crates).

pub mod kv_cache;
pub mod layers;
pub mod llama;
pub mod quantized_llama;

pub use kv_cache::{KvCache, LayerKvCache};
pub use layers::{Embedding, Linear, RmsNorm, SplitMix64};
pub use llama::{LlamaBlock, LlamaConfig, LlamaForCausalLM};
pub use quantized_llama::{QuantizedLinearQ4_0, QuantizedLlamaBlock, QuantizedLlamaForCausalLM};
