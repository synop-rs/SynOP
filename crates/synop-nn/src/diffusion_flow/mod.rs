//! Phase 2 Diffusion & Flow Matching Building Blocks (`NoiseFlowScheduler` + `ConditionedDiTBlock`):
//! - `NoiseFlowScheduler`: Counter-based stateless Gaussian sampling via Layer 0 `synop_dtype::Philox4x32`
//!   (bit-identical across CPU, GPU, and distributed workers), sinusoidal timestep embeddings,
//!   forward noising (`add_noise`), and reverse stepping for DDPM, DDIM, and Rectified Flow
//!   (SD3 / Flux / Wan / Sora / Pi0 VLA Flow Matching).
//! - `ConditionedDiTBlock`: AdaLN-Zero Diffusion Transformer block (`shift/scale/gate` for MSA & MLP
//!   zero-initialized so residual path starts as exact identity), supporting self-attention, optional
//!   text/multimodal cross-attention, SwiGLU or GELU FFN, full Layer 3 `PortModule` SPI, and
//!   `ParamOverlay` (LoRA / Quant) propagation.

mod scheduler;
mod dit;

pub use scheduler::{
    integrate_schedule_curve, DiffusionStepOptions, FlowChurnConfig, NoiseFlowScheduler,
    NoiseInjectionConfig, NoiseScheduleKind, PredictionType, VarianceType,
};
pub use dit::{ConditionedDiTBlock, ConditionedDiTConfig};
