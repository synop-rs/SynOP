//! Unified Linear Attention Architecture (`LinearAttention`: StandardLinear, RetNet, GLA,
//! Mamba-2 SSD, DeltaNet, GDN, GDN-2, KDA) + Class-Equivalence `SequenceMixer` SPI across
//! Softmax Attention (`UniversalAttention`), Linear Attention (`LinearAttention`), and
//! State Space Models (`SsmBlock`).
//!
//! Dispatches the core recurrent update directly to Layer 1 `linear_attention_recurrence`
//! (multi-core CPU + fused CUDA NVRTC kernel `synop_s_linear_attn_fwd`), with O(1) recurrent
//! state carryover (`init_state -> final_state`), full Layer 3 `PortModule` SPI, and
//! `ParamOverlay` (LoRA/Adapter/Quant) propagation.

mod mixer;
mod layer;

pub use mixer::{HybridSequenceBlock, LinearAttentionVariant, SequenceMixer, SequenceMixerKind};
pub use layer::{LinearAttention, LinearAttentionConfig};
