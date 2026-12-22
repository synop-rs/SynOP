//! Step 2 — Multi-Generation FlashAttention Version Architecture (FA1 / FA2 / FA2-SM120 / FA3 / FA4 / SDPA),
//! SM-Specific Tile Tuning (SM70..SM121), Shared-Memory Tiled NVRTC Kernels, and Open
//! `ExternalFlashAttnPort` + `DynamicLibFlashAttnPort` C-ABI Porting SPI (Zero External Crates).

mod cuda_src;
mod dispatch;
mod port;

pub use cuda_src::FLASH_ATTN_TILED_CUDA_SRC;
pub use dispatch::{
    flash_attn_dispatch, flash_attn_fa3_hopper_wgmma_bf16, flash_attn_fa4_blackwell_tcgen05_bf16,
    resolve_flash_attention_version,
};
pub use port::{
    DynamicLibFlashAttnPort, ExternalFlashAttnCFn, ExternalFlashAttnPort,
    FlashAttnBackendRegistry, FlashAttnCallDesc, FlashAttnExecReceipt, FlashAttnTileConfig,
};
