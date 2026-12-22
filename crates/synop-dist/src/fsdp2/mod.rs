//! PyTorch 2.x FSDP2 / 2D HSDP (`fully_shard`) Engine over [`DeviceMesh`] & Async [`CollectiveBackend`]:
//! - **1D FSDP2** (`mesh = [shard]`) and **2D HSDP** (`mesh = [replicate, shard]`):
//!   intra-node `shard` axis `AllGather`/`ReduceScatter` + inter-node `replicate` axis `AllReduce(Avg)`.
//! - **Device-Resident Zero-Host-Stall Overlap**: all compute (`MlpBlockUnit` via `synop-compute`
//!   CUDA/CPU kernels), coalesced D2D bucket pack/unpack, forward next-unit `AllGather` prefetch,
//!   backward prev-unit `AllGather` prefetch + current-unit `ReduceScatter` overlap, HSDP `AllReduce`,
//!   and sharded `AdamW` execute 100% on-device with zero D2H/H2D roundtrips when `CpuOffloadPolicy::Disabled`.
//! - **MixedPrecisionPolicy**: `param_dtype` (e.g. `BF16` / `F8E4M3FN` / `F32`) for `AllGather` &
//!   compute, `reduce_dtype` (e.g. `F32` / `BF16`) for gradient `ReduceScatter` & HSDP `AllReduce`,
//!   FP32 sharded master weights & AdamW moments `(m, v)`.
//! - **ReshardAfterForwardPolicy**: `Always` (ZeRO-3) vs `Never` (ZeRO-2 — skips backward `AllGather`).
//! - **CpuOffloadPolicy**: offloads permanent sharded weights & AdamW states to host memory (zero
//!   permanent device VRAM between steps).
//! - **`no_sync` Gradient Accumulation**: accumulates sharded gradients on-device and defers HSDP
//!   `replicate`-axis `AllReduce` across micro-batches.

mod model;
mod state;
mod step;
mod unit;

pub use model::{fully_shard, FullyShardedModel};
pub use state::Fsdp2UnitState;
pub use unit::{
    CpuOffloadPolicy, Fsdp2StepTelemetry, FullyShardConfig, MixedPrecisionPolicy, MlpBlockUnit,
    ReshardAfterForwardPolicy, ShardableUnit, UnitParamSpec, UnitSavedCtx,
};
