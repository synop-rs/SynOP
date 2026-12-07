//! # `synop-dist`
//!
//! SynOP L1.5 Multi-GPU Distributed Collectives, DDP & ZeRO-3 FSDP:
//! - [`nccl_sys`]: Zero-compile-time-link runtime `libnccl.so.2` dynamic loader (RFC 1857 drop order)
//! - [`backend`]: Pluggable [`CollectiveBackend`] SPI (`NcclCollectiveBackend` + `InProcessCollectiveBackend`)
//! - [`ddp`]: Multi-GPU [`DdpGroup`] weight broadcast & gradient AllReduce
//! - [`fsdp`]: Multi-GPU ZeRO-3 [`FsdpShardedParam`] (`AllGather` + `ReduceScatter` + sharded `AdamW`)

pub mod backend;
pub mod ddp;
pub mod fsdp;
pub mod nccl_sys;

pub use backend::{
    CollectiveBackend, InProcessCollectiveBackend, NcclCollectiveBackend, ReduceOp,
};
pub use ddp::DdpGroup;
pub use fsdp::FsdpShardedParam;
pub use nccl_sys::{NcclApiVTable, NcclDataType, NcclRedOp, NcclUniqueId};
