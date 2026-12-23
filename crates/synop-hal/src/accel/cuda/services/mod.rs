//! Module `058`: Runtime-loaded `libcublasLt.so.12` Tensor Core GEMM (`F32`/`F16`/`BF16`/`FP8 E4M3FN`),
//! CUDA Graph Capture/Replay (`CudaGraphService`, `CudaGraphExec`), VMM expandable segments,
//! runtime-loaded `libcufft.so.11`, and CUDA 12.4+ GreenContext SM partitioning.

mod blas;
mod fft;
mod graph;
mod green_ctx;
mod vmm;

pub use blas::{CublasLtApiVTable, CublasLtEpilogue, CublasLtScaleMode, CudaBlasService};
pub use fft::{CudaFftService, CufftApiVTable};
pub use graph::{CudaGraphExec, CudaGraphService};
pub use green_ctx::CudaGreenContextCarveout;
pub use vmm::{CudaVmmService, VmmPhysHandle, VmmVaRange};
