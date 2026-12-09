//! L1 Domain-Organized Compute Primitives (`synop-compute::domains`).
//!
//! Cleanly separates domain-specific CUDA NVRTC & CPU compute primitives:
//! - [`snn`]: Neuromorphic SNN ops (`AELIF` AdEx)
//! - [`audio`]: `torchaudio` DSP & Warp-RNNT loss
//! - [`vision`]: `torchvision` & `timm` spatial/detection/window ops
//! - [`rendering`]: 3D Gaussian Splatting, Instant-NGP HashGrid, and NeRF volume rendering

pub mod audio;
pub mod cuda_src;
pub mod rendering;
pub mod snn;
pub mod vision;

pub use audio::*;
pub use cuda_src::{parallel_for_ctx, parallel_for_range, AUDIO_VISION_3D_CUDA_SRC};
pub use rendering::*;
pub use snn::*;
pub use vision::*;
