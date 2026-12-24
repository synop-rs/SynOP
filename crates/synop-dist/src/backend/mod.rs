//! Pluggable Multi-GPU / Multi-Device Collective Communication SPI (`CollectiveBackend`):
//! - [`NcclCollectiveBackend`]: Real NVIDIA NCCL 2.x multi-GPU collectives (`ncclAllReduce`,
//!   `ncclAllGather`, `ncclReduceScatter`, `ncclBroadcast`, `ncclCommSplit`, `ncclSend`/`ncclRecv`
//!   for `AllToAll` & `Ring` P2P) executing directly on GPU VRAM & dedicated `CUstream`s with
//!   `HalEventToken` compute↔comm stream handshakes (zero host stall on async overlap paths).
//! - [`InProcessCollectiveBackend`]: Device-agnostic reference collective backend supporting CPU,
//!   single-GPU, and external OOT accelerators across all dense [`ScalarDType`]s.
//! - [`CommStreamPool`] & [`CommWorkHandle`]: Dedicated high-priority `all_gather` / `reduce_scatter`
//!   communication streams and non-blocking event handles for FSDP2 forward prefetch and backward
//!   compute↔communication overlap.

mod in_process;
mod nccl;
mod nccl_spmd;
mod spi;

pub use in_process::InProcessCollectiveBackend;
pub use nccl::NcclCollectiveBackend;
pub use nccl_spmd::{NcclSpmdCommunicator, SpmdWorkHandle};
pub(crate) use spi::{clone_device_tensor, copy_d2d_on_stream, upload_raw_bytes};
pub use spi::{CollectiveBackend, CommStreamPool, CommWorkHandle, ReduceOp};
