# `PagedKvPool` 与 `PrefixRadixCache`

:::tldr
- **目标** | 理解为何连续 KV 预分配会浪费 60–80% 显存，以及 SynOP 如何结合 `PagedKvPool` 与 `PrefixRadixCache` 在并发请求间安全共享系统提示词。
- **路径** | `AdmissionRequest` -> `PrefixRadixCache::match_prefix_and_fork` -> `PagedKvBlockTable`（O(1) CoW 租约）-> `PagedKvPool` -> `evict_lru_pages`（OOM 优先级 `8`）
- **保证** | 纯推理隔离（`synop-serve`，INV-5）、防碰撞四元组 `RadixEdgeKey`、RAII DMA 钉选封存（`PageLeaseGuard` / `RadixEvictionGuard`）以及固定布局 POD 回执（`16B`/`32B`/`48B`/`64B`）。
:::

---

## 1. 分块分页 KV 内存与共享前缀

自回归推理服务为每个活跃序列保存过去的键和值向量。按 `max_seq_len` 预留连续缓冲区会迫使分配器让大部分显存保持闲置，或陷入外部碎片。

在 `synop-serve` 中，SynOP 将物理 KV 存储与逻辑序列顺序解耦。`PagedKvPool` 管理定长物理块，`PrefixRadixCache` 则索引可复用的提示词块，使并发请求无需复制显存即可共享相同的系统提示词。

:::cards
@card [内存池] `PagedKvPool`（`core/kv.rs`）
管理由真实 CPU/GPU `DenseTensor` 支撑、以 4 字节 `PagedBlockId` 标识的定长 Token 块。支持 `KvQuantKind`（`UnquantizedDense`、`Fp8E4M3Fn`、`Fp8E5M2`、`Fp8E4M3Fnuz`、`Int4SymmetricGroup`、`Int4AsymmetricGroup`、`MlaCompressedLatent`），OOM 阶梯优先级为 `48`。

@card [页表] `PagedKvBlockTable` &amp; `KvPageEntry`
使用精确 16 字节 `#[repr(C)]` `KvPageEntry` 记录将每个序列的逻辑 Token 页映射至物理块。支持零拷贝 `cow_fork()` 与通过 `truncate_to_tokens()` 执行投机回滚，并返回 32 字节 `KvRewindReceipt`。

@card [基数树] `PrefixRadixCache`（`core/prefix_radix.rs`）
在基数树中索引已提交的 KV 分页块，实现跨请求前缀复用与 O(1)/页 CoW 租约分叉。运行在 OOM 回收阶梯优先级 `8`（先于优先级 `48` 的 `PagedKvPool` 回收）。

@card [隔离] `RadixEdgeKey` &amp; 守卫
每条边以四元组为键：`(page_tokens, adapter_slot_id, mm_hash, quant_fingerprint)`。通过 `PageLeaseGuard` 与 RAII `RadixEvictionGuard` 阻止驱逐传输中的 DMA 分页，并暴露 64 字节 `PrefixCacheMetrics` 快照。
:::

```mermaid
flowchart TD
    subgraph REQ["并发请求（相同系统提示词）"]
        R1["请求 A<br/>adapter 0 + System + User A"]:::copper
        R2["请求 B<br/>adapter 0 + System + User B"]:::copper
        R3["请求 C<br/>adapter 7 (LoRA) + System + User C"]:::copper
    end

    subgraph RADIX["PrefixRadixCache（OOM 优先级 8）"]
        KEY["四元组 RadixEdgeKey<br/>tokens + adapter_slot_id + 32B ModalityHash + quant_fingerprint"]:::teal
        ROOT["共享前缀节点<br/>adapter 0 + System 块"]:::teal
        ISO["隔离节点<br/>adapter 7 + System 块"]:::teal
        MET["PrefixCacheMetrics（64B POD）<br/>命中/未命中 Token + 驱逐 + dma_pin 块"]:::teal
    end

    subgraph POOL["PagedKvPool（OOM 优先级 48）"]
        B0["物理块 #12<br/>ref_count = 2（共享）"]
        B1["物理块 #19<br/>私有尾部（请求 A）"]
        B2["物理块 #24<br/>私有尾部（请求 B）"]
        B3["物理块 #31<br/>隔离 LoRA 块（请求 C）"]
    end

    R1 --> KEY
    R2 --> KEY
    R3 --> KEY
    KEY -->|"adapter 0 命中"| ROOT
    KEY -->|"adapter 7 隔离"| ISO
    ROOT --> B0
    R1 --> B1
    R2 --> B2
    ISO --> B3
    RADIX --> MET
```

---

## 2. 为何连续预分配会浪费 60–80% 显存

静态推理引擎会预先按模型的最大上下文长度（例如 4K 或 32K Token）为每个请求分配缓冲区。真实流量混合了短查询、中等对话与偶发长提示词，因此大多数预留槽位直到请求结束都保持全零闲置。

即便动态分配器在到达时按精确长度申请，不同的完成时间也会在显存中切出不连续空洞。这些碎片无法满足新的长序列请求，导致内部与外部浪费合计高达 60–80%。

:::compare
@col bad 逐序列连续预分配
- 即使生成在 128 个 Token 后停止，仍为每个请求预留 `max_seq_len` 字节。
- 因尾部闲置预留与变长碎片造成 60–80% 显存浪费。
- 为每个并发用户请求重复计算相同的系统提示词。
- 若前缀缓存仅对 Token ID 做哈希，存在跨租户或跨精度数值污染风险。

@col good `PagedKvPool` + `PrefixRadixCache`
- 随 Token 增长按需懒分配物理 `PagedBlockId` 分页，彻底消除外部碎片。
- 通过 O(1)/页 `match_prefix_and_fork()` CoW 租约在请求间共享系统提示词。
- 使用四元组 `RadixEdgeKey`（`tokens`、`adapter_slot_id`、32B `ModalityHash`、`quant_fingerprint`）严格隔离树边。
- 驱逐时尊重 `dma_pin_count`，并通过 `FLAG_DEFERRED_REWIND` 标记已钉选的延迟回滚。
:::

---

## 3. 生命周期：前缀命中、CoW 分叉、提交与 DMA 安全驱逐

请求到达时，`PrefixRadixCache::match_prefix_and_fork()` 按完整 Token 页逐页遍历基数树。每条命中的边都会递增引用计数并返回 `PagedBlockLease`，全程不复制任何 KV 字节。

如果新请求携带不同的 LoRA `adapter_slot_id`、不同的多模态 `ModalityHash` 或不同的 `KvBlockQuantDesc::quant_fingerprint()`，匹配将在边界处立即停止。这确保了零跨 LoRA、零跨模态、零跨精度的 KV 污染。

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant)
    alt 前缀命中（相同四元组 RadixEdgeKey）
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else 缓存未命中（新后缀页）
        Sched->>Pool: alloc_block() -&gt; PagedBlockLease
        Pool-->>Table: append_private_leases(new_leases)
    end
    Note over Radix,Pool: 当 prefill/decode 提交完整分页后：
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Note over Radix,Pool: 显存承压时（优先回收 OOM 优先级 8）：
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes)
    Radix->>Pool: can_evict_prefix_block(block_id)?
    alt active_seq_refs == 0 且 dma_pin_count == 0
        Radix->>Pool: 释放 PagedBlockLease（块归还空闲池）
    else DMA 钉选中
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 4. 运行保障与驱逐顺序

:::steps
#### 1. 缓存前校验量化布局
`KvBlockQuantDesc::dense_f32` 强制要求 `page_size_tokens` 为 2 的幂次且头数、头维度与层数非零。其 32 位 `quant_fingerprint()` 直接输入 `RadixEdgeKey`。

#### 2. 用 CoW 租约共享只读前缀块
`PagedKvBlockTable::attach_prefix_leases()` 会在共享条目上记录 `KvPageEntry::FLAG_SHARED_PREFIX`。调用 `cow_fork()` 可为分支序列克隆租约，而无需复制显存分页。

#### 3. 保护活跃 DMA 传输不被驱逐
`PagedBlockLease::acquire_dma_pin()` 在主机换出或分离式传输期间提升 `dma_pin_count`。`evict_lru_pages()` 会跳过任何被 `RadixEvictionGuard` 封存或 `dma_pin_count` 非零的节点。

#### 4. 先回收前缀缓存再触碰活跃内存池
在 OOM 压力下，`PrefixRadixCache`（`OOM_PRIORITY = 8`）最先驱逐空闲 LRU 叶子页。活跃的 `PagedKvPool` 分配（`OOM_PRIORITY = 48`）只有在前缀回收完成后才会承压。
:::

---

## 5. 固定布局 POD 与常量参考

:::details `synop-serve` KV 内存池与前缀缓存矩阵
| 符号 | 大小 / 值 | 用途 / 布局保证 |
| :--- | :--- | :--- |
| `PagedBlockId` | `4` 字节 | `PagedKvPool` 中 `#[repr(transparent)]` `u32` 物理页标识。 |
| `PageLeaseKind` / `KvQuantKind` | 各 `1` 字节 | `#[repr(u8)]` DMA 方向与 KV 精度判别枚举。 |
| `KvPageEntry` | `16` 字节 | `#[repr(C)]` 页表项（`block_id`、`alloc_gen`、`filled_tokens`、`flags`、`swap_slot_id`）。 |
| `KvRewindReceipt` | `32` 字节 | `#[repr(C)]` 投机回滚回执，区分立即释放与延迟钉选页。 |
| `KvBlockQuantDesc` | `48` 字节 | `#[repr(C)]` 布局与量化描述符，生成 `quant_fingerprint()`。 |
| `SeqLayerReady` | `64` 字节 | 投递给 `ContinuousBatchScheduler` 的纯 C99 POD 通知。 |
| `PrefixCacheMetrics` | `64` 字节（`align 8`） | `#[repr(C)]` 锁安全快照，记录查找、命中/未命中 Token、驱逐与 DMA 钉选块。 |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | 8 级 OOM 回收阶梯中的最优先驱逐层。 |
| `PagedKvPool::OOM_PRIORITY` | `48` | 较后回收层，受保护直至空闲前缀缓存页完成回收。 |
:::
