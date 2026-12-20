# `PagedKvPool` and `PrefixRadixCache`

:::tldr
- **Goal** | Understand why contiguous KV pre-allocation wastes 60–80% of VRAM and how SynOP combines `PagedKvPool` with `PrefixRadixCache` to share system prompts safely across concurrent requests.
- **Pipeline** | `AdmissionRequest` -> `PrefixRadixCache::match_prefix_and_fork` -> `PagedKvBlockTable` (O(1) CoW lease) -> `PagedKvPool` -> `evict_lru_pages` (OOM priority `8`)
- **Guarantee** | Pure inference (`synop-serve`, INV-5), collision-proof 4-tuple `RadixEdgeKey`, RAII DMA-pin sealing (`PageLeaseGuard` / `RadixEvictionGuard`), and fixed-layout POD receipts (`16B`/`32B`/`48B`/`64B`).
:::

---

## 1. Block-Paged KV Memory and Shared Prefixes

Autoregressive serving stores past key and value vectors for every active sequence. Reserving one contiguous buffer sized for `max_seq_len` forces the allocator to leave most of VRAM empty or trapped in external fragmentation.

In `synop-serve`, SynOP splits physical KV storage from logical sequence order. `PagedKvPool` manages fixed-size physical blocks, and `PrefixRadixCache` indexes reusable prompt blocks so concurrent requests share identical system prompts without copying memory.

:::cards
@card [POOL] `PagedKvPool` (`core/kv.rs`)
Manages real CPU/GPU `DenseTensor`-backed fixed-token blocks identified by 4-byte `PagedBlockId`. Supports `KvQuantKind` (`UnquantizedDense`, `Fp8E4M3Fn`, `Fp8E5M2`, `Fp8E4M3Fnuz`, `Int4SymmetricGroup`, `Int4AsymmetricGroup`, `MlaCompressedLatent`) and OOM ladder priority `48`.

@card [TABLE] `PagedKvBlockTable` &amp; `KvPageEntry`
Maps each sequence's logical token pages to physical blocks using exact 16-byte `#[repr(C)]` `KvPageEntry` records. Supports zero-copy `cow_fork()` and speculative rollback via `truncate_to_tokens()`, returning a 32-byte `KvRewindReceipt`.

@card [RADIX] `PrefixRadixCache` (`core/prefix_radix.rs`)
Indexes committed KV page blocks in a radix tree for cross-request prefix reuse and O(1)/page CoW lease forking. Runs at OOM recovery ladder priority `8` (reclaimed first before `PagedKvPool` priority `48`).

@card [ISOLATION] `RadixEdgeKey` &amp; Guards
Keys every edge on a 4-tuple: `(page_tokens, adapter_slot_id, mm_hash, quant_fingerprint)`. Blocks eviction of in-flight DMA pages using `PageLeaseGuard` and RAII `RadixEvictionGuard`, while exposing a 64-byte `PrefixCacheMetrics` snapshot.
:::

```mermaid
flowchart TD
    subgraph REQ["Concurrent Requests (Same System Prompt)"]
        R1["Request A<br/>adapter 0 + System + User A"]:::copper
        R2["Request B<br/>adapter 0 + System + User B"]:::copper
        R3["Request C<br/>adapter 7 (LoRA) + System + User C"]:::copper
    end

    subgraph RADIX["PrefixRadixCache (OOM Priority 8)"]
        KEY["4-Tuple RadixEdgeKey<br/>tokens + adapter_slot_id + 32B ModalityHash + quant_fingerprint"]:::teal
        ROOT["Shared Prefix Node<br/>adapter 0 + System Blocks"]:::teal
        ISO["Isolated Node<br/>adapter 7 + System Blocks"]:::teal
        MET["PrefixCacheMetrics (64B POD)<br/>hit/miss tokens + evicted + dma_pin blocks"]:::teal
    end

    subgraph POOL["PagedKvPool (OOM Priority 48)"]
        B0["Physical Block #12<br/>ref_count = 2 (Shared)"]
        B1["Physical Block #19<br/>Private Tail (Req A)"]
        B2["Physical Block #24<br/>Private Tail (Req B)"]
        B3["Physical Block #31<br/>Isolated LoRA Block (Req C)"]
    end

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY -->|"adapter 0 hit"| ROOT
    KEY -->|"adapter 7 isolated"| ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
    RADIX --> MET
```

---

## 2. Why Contiguous Pre-Allocation Wastes 60–80% of VRAM

Static serving engines size each request buffer to the model's maximum context length (for example, 4K or 32K tokens) up front. Real traffic mixes short queries, medium turns, and occasional long prompts, so most reserved slots stay zero-filled until the request finishes.

Even when a dynamic allocator requests exact sizes on arrival, variable completion times punch non-contiguous holes across VRAM. Those gaps cannot serve a new long sequence, causing combined internal and external waste of 60–80%.

:::compare
@col bad Contiguous Per-Sequence Pre-Allocation
- Reserves `max_seq_len` bytes per request even if generation stops after 128 tokens.
- Suffers 60–80% VRAM waste from unused tail reservations and variable-length fragmentation.
- Recomputes identical system prompts separately for every concurrent user request.
- Risks cross-tenant or cross-precision corruption if prefix caches hash only token IDs.

@col good `PagedKvPool` + `PrefixRadixCache`
- Allocates physical `PagedBlockId` pages lazily as tokens grow, eliminating external fragmentation.
- Shares system prompts across requests via O(1)/page `match_prefix_and_fork()` CoW leases.
- Isolates edges with 4-tuple `RadixEdgeKey` (`tokens`, `adapter_slot_id`, 32B `ModalityHash`, `quant_fingerprint`).
- Respects `dma_pin_count` during eviction and marks pinned rewinds deferred via `FLAG_DEFERRED_REWIND`.
:::

---

## 3. Lifecycle: Prefix Hit, CoW Fork, Commit, and DMA-Safe Eviction

When a request arrives, `PrefixRadixCache::match_prefix_and_fork()` walks the radix tree one full token page at a time. Each matched edge increments reference counts and returns a `PagedBlockLease` without copying KV bytes.

If an incoming request carries a different LoRA `adapter_slot_id`, a different multimodal `ModalityHash`, or a different `KvBlockQuantDesc::quant_fingerprint()`, matching stops at the boundary. That guarantees zero cross-LoRA, cross-multimodal, or cross-precision KV poisoning.

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant)
    alt Prefix Hit (same 4-tuple RadixEdgeKey)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else Cache Miss (new suffix page)
        Sched->>Pool: alloc_block() -&gt; PagedBlockLease
        Pool-->>Table: append_private_leases(new_leases)
    end
    Note over Radix,Pool: After prefill/decode commits a full page:
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Note over Radix,Pool: On memory pressure (OOM Priority 8 first):
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes)
    Radix->>Pool: can_evict_prefix_block(block_id)?
    alt active_seq_refs == 0 and dma_pin_count == 0
        Radix->>Pool: Drop PagedBlockLease (returns block to free pool)
    else DMA pinned
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 4. Operational Guarantees and Eviction Order

:::steps
#### 1. Validate quantization layout before caching
`KvBlockQuantDesc::dense_f32` enforces power-of-two `page_size_tokens` and non-zero heads, head dimension, and layers. Its 32-bit `quant_fingerprint()` feeds directly into `RadixEdgeKey`.

#### 2. Share read-only prefix blocks with CoW leases
`PagedKvBlockTable::attach_prefix_leases()` records `KvPageEntry::FLAG_SHARED_PREFIX` on shared entries. Calling `cow_fork()` clones leases for branching sequences without duplicating VRAM pages.

#### 3. Protect active DMA transfers from eviction
`PagedBlockLease::acquire_dma_pin()` raises `dma_pin_count` for the duration of a host swap or disaggregated transfer. `evict_lru_pages()` skips any node sealed by `RadixEvictionGuard` or with a non-zero `dma_pin_count`.

#### 4. Reclaim prefix cache before touching active pools
Under OOM pressure, `PrefixRadixCache` (`OOM_PRIORITY = 8`) evicts idle LRU leaf pages first. Active `PagedKvPool` allocations (`OOM_PRIORITY = 48`) are only pressured after prefix recovery finishes.
:::

---

## 5. Fixed-Layout POD and Constant Reference

:::details `synop-serve` KV Pool and Prefix Cache Matrix
| Symbol | Size / Value | Purpose / Layout Guarantee |
| :--- | :--- | :--- |
| `PagedBlockId` | `4` bytes | `#[repr(transparent)]` `u32` physical page identifier in `PagedKvPool`. |
| `PageLeaseKind` / `KvQuantKind` | `1` byte each | `#[repr(u8)]` DMA direction and KV precision discriminators. |
| `KvPageEntry` | `16` bytes | `#[repr(C)]` page-table entry (`block_id`, `alloc_gen`, `filled_tokens`, `flags`, `swap_slot_id`). |
| `KvRewindReceipt` | `32` bytes | `#[repr(C)]` speculative rollback receipt tracking immediate vs. deferred pinned pages. |
| `KvBlockQuantDesc` | `48` bytes | `#[repr(C)]` layout and quantization descriptor producing `quant_fingerprint()`. |
| `SeqLayerReady` | `64` bytes | `#[repr(C)]` Pure C99 POD notification delivered to `ContinuousBatchScheduler`. |
| `PrefixCacheMetrics` | `64` bytes (`align 8`) | `#[repr(C)]` lock-safe snapshot of lookups, hit/miss tokens, evictions, and DMA-pin blocks. |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | First eviction tier in the 8-tier OOM recovery ladder. |
| `PagedKvPool::OOM_PRIORITY` | `48` | Later recovery tier protected until idle prefix cache pages are reclaimed. |
:::
