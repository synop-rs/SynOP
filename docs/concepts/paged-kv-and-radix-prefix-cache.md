# `PagedKvPool` and `PrefixRadixCache`

:::tldr
- **Problem Solved** | When an LLM or multimodal inference server preallocates contiguous KV caches sized to the maximum context length per request, unused reservations and external fragmentation waste 60–80% of VRAM. Servers also suffer redundant prefills of identical system prompts, cross-contamination across LoRA/multimodal/quantized requests, and use-after-free crashes when evicting pages mid-DMA.
- **Unified Design** | `synop-serve` separates the physical block pool (`PagedKvPool`, OOM priority `48`) from the logical page table (`PagedKvBlockTable`, 16B `KvPageEntry`), and pairs them with a 4-tuple isolated `PrefixRadixCache` (OOM priority `8`) and a hybrid recurrent state pool (`PagedStatePool`) to deliver zero-copy CoW sharing and DMA-safe eviction.
- **Runtime & Language Support** | Scoped to inference serving (`synop-serve`), supporting 9 KV layouts across `FP8` / `INT4` / `MLA` / **TurboQuant (3/4-bit orthogonal rotation + QJL)**, speculative-decoding rollback (`KvRewindReceipt`), disaggregated Prefill-Decode transfer (`DisaggregatedKvTransferPort`), and equal support across **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. Key Terms to Know First

- **KV Cache (Key-Value Cache)**: The GPU buffer holding Key and Value vectors from previous tokens during autoregressive decoding so attention does not recompute them. Under long contexts and large batches, the KV cache often consumes more VRAM than the model weights themselves.
- **Internal / External Fragmentation**: Preallocating a contiguous `max_seq_len` buffer per request wastes unused tail capacity (**internal fragmentation**) and leaves non-contiguous gaps as requests finish at different times (**external fragmentation**), triggering OOM far below actual memory demand.
- **Paged KV Memory (PagedAttention Style)**: Like OS virtual memory pages, logical token order is mapped non-contiguously onto fixed-size **physical blocks (`PagedBlockId`)**. Blocks are allocated one at a time only as a sequence grows, eliminating external fragmentation.
- **Radix Prefix Cache**: Indexes shared prefixes across requests (system prompts, shared RAG documents) in a radix tree, reusing KV blocks via reference-counted **Copy-on-Write leases** instead of copying bytes.
- **DMA Pin (`dma_pin_count`)**: A counter pinning a physical block so LRU eviction or rollback cannot free it while hardware is directly reading the block during Prefill-Decode transfer (RDMA/NVLink) or host offload.
- **Hybrid Recurrent State (`PagedStatePool`)**: Mamba/SSM and linear-attention models keep fixed-size recurrent hidden states rather than per-token KVs. Supporting speculative-decoding rollback or beam/tree branching requires snapshot and CoW-fork semantics on those states as well.

---

## 2. The Problem and SynOP's Approach

Production inference serving typically breaks KV management in four places:

1. **60–80% VRAM waste from contiguous preallocation**: Reserving a 32K-token buffer for a request that emits 128 tokens sharply slashes concurrent batch capacity.
2. **Redundant prefill of shared system prompts**: Recomputing the same instructions and tool schemas from scratch for hundreds of users inflates TTFT (time to first token).
3. **Cross-contamination in token-only prefix caches**: Even when two requests share identical text token IDs, differing LoRA adapters, image/audio inputs (`ModalityHash`), or KV quantization formats (`FP8`/`INT4`/`MLA`/`TurboQuant3Bit`/`TurboQuant4Bit`) yield completely different attention states. Matching on tokens alone causes **silent answer corruption**.
4. **Use-after-free during async transfers or rollbacks**: Reclaiming blocks without checking DMA pins while a Prefill worker streams KV pages to a Decode worker—or while speculative decoding discards draft tokens (`truncate_to_tokens`)—leads to invalid reads or crashes.

SynOP solves all four with a four-layer mechanism in `synop-serve`:
- **Logical/physical separation**: Lazily allocates fixed-size pages through 16-byte `KvPageEntry` tables backed by `PagedKvPool`.
- **4-tuple `RadixEdgeKey` isolation**: If any component of `(page_tokens, adapter_slot_id, 32B ModalityHash, quant_fingerprint)` differs, prefix matching stops immediately, preventing cross-contamination.
- **Two-tier OOM reclamation priority**: Under memory pressure, idle `PrefixRadixCache` entries (`OOM_PRIORITY = 8`) are evicted first, protecting active sequences in `PagedKvPool` (`OOM_PRIORITY = 48`) until last.
- **RAII DMA pins + deferred rewind**: `RadixEvictionGuard` and `dma_pin_count` lock in-flight blocks; if a rollback hits a pinned block, it marks `FLAG_DEFERRED_REWIND` and reclaims the block only once the DMA transfer completes.

---

## 3. Core Architecture

:::cards
- **`PagedKvPool` (`core/kv.rs`)** | Physical page pool keyed by 4B `PagedBlockId` (`OOM_PRIORITY = 48`). Manages 9 KV layouts (`UnquantizedDense`, `FP8(E4M3/E5M2/FNUZ)`, `INT4(Sym/Asym)`, `MlaCompressedLatent`, **`TurboQuant3Bit` · `TurboQuant4Bit`**) along with `dma_pin_count` and `ref_count`
- **`PagedKvBlockTable` & `KvPageEntry`** | 16B `#[repr(C)]` logical-to-physical table entry. Supports zero-copy `cow_fork()` and speculative-decoding `truncate_to_tokens()` returning a 32B `KvRewindReceipt`
- **`PrefixRadixCache` (`core/prefix_radix.rs`)** | Shared prefix tree keyed by 4-tuple `RadixEdgeKey` (`OOM_PRIORITY = 8`). Provides O(1) CoW lease forking per page, `RadixEvictionGuard`, and 64B `PrefixCacheMetrics`
- **Extended Serving Layers (`state_and_online.rs`, `disagg.rs`, `offload_kv.rs`)** | Integrates `PagedStatePool` for hybrid SSMs, `DisaggregatedKvTransferPort` for Prefill-Decode disaggregation, `OffloadedSparseKvPrefetcher` for host offload prefetching, and `MultiLoraBatchDispatcher`
:::

```mermaid
flowchart TD
    R1["Request A (adapter 0, shared system prompt)"]:::copper
    R2["Request B (adapter 0, shared system prompt)"]:::copper
    R3["Request C (adapter 7 LoRA, identical text)"]:::copper
    KEY["4-tuple RadixEdgeKey: tokens + adapter_id + mm_hash + quant_fp"]:::teal
    ROOT["Shared node (adapter 0)"]:::teal
    ISO["Isolated node (adapter 7)"]:::slate
    B0["Physical block #12 (ref_count = 2 shared)"]:::copper
    B1["Physical block #19 (Request A private)"]:::slate
    B2["Physical block #24 (Request B private)"]:::slate
    B3["Physical block #31 (Request C LoRA isolated)"]:::slate

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY --> ROOT
    KEY --> ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
```

---

## 4. Comparison with Conventional Approaches

:::compare
- **Contiguous Preallocation / Token-Only Prefix Cache** | Reserving `max_seq_len` per request wastes 60–80% of VRAM. Servers either recompute system prompts on every request or risk leaking KV states across differing LoRA adapters, modalities, and precisions when hashing token IDs alone.
- **`PagedKvPool` + `PrefixRadixCache`** | Allocates fixed-size blocks strictly as sequences grow, eliminating external fragmentation. The 4-tuple `RadixEdgeKey` enforces tenant, modality, and quantization isolation, while `dma_pin_count` and two-tier OOM priority (`8` vs `48`) guarantee safe eviction and rollback.
:::

---

## 5. Execution Flow and 6-Language Mapping

:::steps
1. **Validate quantization layout and fingerprint**: `KvBlockQuantDesc` (48B) verifies that `page_size_tokens` is a power of two and computes the 32-bit `quant_fingerprint()`. Choosing `KvBlockQuantDesc::turboquant_3bit()` / `turboquant_4bit()` also enforces the power-of-two `head_dim` constraint and assigns a dedicated fingerprint with zero per-block min/max metadata (`13,824 B` / `17,920 B` per page for `16×8×128`, or `~4.74×` / `~3.66×` compression vs. FP16), ensuring TurboQuant pages never mix with FP16/FP8 prefix pages.
2. **Lookup prefix and zero-copy fork**: `PrefixRadixCache::match_prefix_and_fork()` walks the tree using the 4-tuple `RadixEdgeKey`, bumping `PagedBlockLease` reference counts with zero KV copy and tagging matched pages `FLAG_SHARED_PREFIX`.
3. **Allocate and commit new suffix pages**: Only the cache-miss suffix calls `PagedKvPool::alloc_block()` for prefill/decode; once a page fills completely, `insert_committed_prefix()` registers it in the radix tree.
4. **Rollback, disaggregated transfer, and OOM eviction**: On speculative draft rejection, `truncate_to_tokens()` reclaims tail blocks immediately (or defers reclaim while pinned). In disaggregated Prefill-Decode setups, `DisaggregatedKvTransferPort` holds `dma_pin_count` during transfer. Under OOM pressure, `PrefixRadixCache` (`OOM_PRIORITY = 8`) evicts idle leaf pages with zero pins first.
5. **Call identically from all 6 development languages**: `PagedKvPool`, `PrefixRadixCache`, `PagedKvBlockTable`, `KvBlockQuantDesc`, and `ContinuousBatchScheduler` are exposed over the C99 ABI (`synop_c_serve.h`) in **Rust · Python (`synop.serve`) · TypeScript (`synop-node`) · C99/C++20 (`synop/serve.hpp`) · C#/Unity (`SynOP.Serve`) · Java 23 (`rs.synop.serve`)**.
:::

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant_fp)
    alt Prefix hit (matching 4-tuple RadixEdgeKey)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else Cache miss (new suffix)
        Sched->>Pool: alloc_block()
        Pool-->>Table: append_private_leases(new_leases)
    end
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes) [OOM priority 8]
    alt active_seq_refs == 0 and dma_pin_count == 0
        Radix->>Pool: Release PagedBlockLease (return to free pool)
    else DMA pin held
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 6. Current Limitations and Caveats

- **Page-boundary alignment**: `PrefixRadixCache` commits and shares strictly at fixed **complete-page (`page_size_tokens`) boundaries**. Any trailing partial page remains unshared in each request's private block.
- **Disaggregated transfer backend**: The default `InProcessKvTransferBackend` in `exec/disagg.rs` validates cross-pool transfer within a single machine/process. Production multi-node RDMA or NVLink-over-IB transport plugs into the same `KvTransferBackend` trait.
- **Host offload latency**: Pages evicted to CPU host memory via `OffloadedSparseKvPrefetcher` expose PCIe transfer latency on the next attention step unless pulled ahead with `schedule_lookahead_prefetch()`.

---

:::details Implementation Specification (Fixed-Layout PODs, Constants, and Core Type Matrix)

| Symbol | Size / Value | Purpose & Layout Guarantee |
| :--- | :--- | :--- |
| `PagedBlockId` | `4B` | `#[repr(transparent)]` `u32` physical page identifier inside `PagedKvPool` |
| `PageLeaseKind` / `KvQuantKind` | `1B` each | `#[repr(u8)]` DMA direction and 9 KV quantization discriminants (`Dense` / 3 `FP8` / 2 `INT4` / `MLA` / `TurboQuant3Bit` / `TurboQuant4Bit`) |
| `KvPageEntry` | `16B` | `#[repr(C)]` page-table entry (`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`) |
| `KvRewindReceipt` | `32B` | Speculative rollback receipt tracking immediately freed and `FLAG_DEFERRED_REWIND` pinned pages |
| `KvBlockQuantDesc` | `48B` | `#[repr(C)]` layout and quantization descriptor producing `quant_fingerprint()` (including `turboquant_3bit` / `turboquant_4bit` constructors) |
| `SeqLayerReady` | `64B` | Pure C99 `#[repr(C)]` POD notification delivered to `ContinuousBatchScheduler` |
| `PrefixCacheMetrics` | `64B` (`align 8`) | Snapshot of lookup count, hit/miss tokens, evictions, and DMA-pin-blocked counts |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | Reclaims idle prefix pages first on the OOM recovery ladder |
| `PagedKvPool::OOM_PRIORITY` | `48` | Shields active sequence blocks until prefix reclamation is exhausted |
| `PagedStatePool` | — | CoW snapshot, rollback, and fork management for hybrid SSM/linear-attention recurrent states |
:::
