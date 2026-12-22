//! Phase 2 Universal Attention Block (`UniversalAttention`) covering the entire HuggingFace
//! Language, Multilingual, Multimodal/Omni, Diffusion, World Model, and Physical AI/VLA spectrum:
//! - MHA / GQA / MQA (`AttentionProjectionKind::StandardGqa`)
//! - DeepSeek-V2/V3/R1 Multi-Head Latent Attention (`AttentionProjectionKind::MultiHeadLatent`)
//! - Causal, Bidirectional, Sliding-Window (Mistral/Gemma2), and Cross-Attention (T5/Whisper/DiT/VLA)
//! - Positional Encodings: None, 1D RoPE, 3D Multimodal M-RoPE (Qwen2-VL/Video-DiT), ALiBi (BLOOM/MPT)
//! - Qwen3/Gemma3/Flux QK-RMSNorm + Gemma2/3 Logit Soft-Capping + Additive Padding Mask
//! - Full Layer 3 `PortModule` SPI + `ParamOverlay` (LoRA/Quant/Adapter) support, zero HAL leaks.

mod config;
mod forward;

pub use config::{
    AttentionMaskMode, AttentionProjectionKind, PositionEncodingKind, UniversalAttention,
    UniversalAttentionConfig,
};
pub(crate) use forward::{gated_residual, modulate_adaln};
