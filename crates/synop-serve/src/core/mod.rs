//! Layer 5 Core Serving Engine (`161`–`165`):
//! - [`sched`] (`161`): Pure intra-crate leaf — `EngineCoreQueue`, `ContinuousBatchScheduler`, 48B `TokenBudgetPlanner`, `PreemptionCoordinator`, `ServeError`
//! - [`kv`] (`162`): Real CPU/GPU `DenseTensor`-backed `PagedKvPool` & `KvCacheManager`, RAII `PageLeaseGuard`, 64B `SeqLayerReady`, 48B `KvBlockQuantDesc`, 32B `KvRewindReceipt`
//! - [`prefix_radix`] (`163`): Collision-proof 4-tuple `RadixEdgeKey` (with L4 32B `ModalityHash`), `PrefixRadixCache`, `RadixEvictionGuard`, 64B `PrefixCacheMetrics`
//! - [`state_and_online`] (`164`): `PagedStatePool` wrapping L4 `ModelStateSlot` (SSM/SNN CoW), `OnlineSequenceStateTable`, `OnlineSubgraphRecSysHook` (L2 `CsrMatrix` + L4)
//! - [`decode`] (`165`): Stateless L0 `Philox4x32` sampler, L0 `BitPackedWord` 1-bit `GrammarBitmaskFsm`, `LogitProcessorChain`, `StopCriteriaEvaluator`, pure-Rust UTF-8 `StreamingDetokenizer`

pub mod decode;
pub mod kv;
pub mod prefix_radix;
pub mod sched;
pub mod state_and_online;
