# `PagedKvPool` 与 `PrefixRadixCache`

:::tldr
- **解决的问题** | LLM 与多模态推理服务若为每个请求按最大上下文长度预分配连续 KV 缓存，未使用的预留空间与外部碎片会导致 60%~80% 的显存浪费；此外还会出现相同系统提示词重复预填充、LoRA/多模态/量化间缓存串染以及 DMA 传输途中驱逐页面引发崩溃等问题。
- **统一设计** | `synop-serve` 将物理块池（`PagedKvPool`，OOM 优先级 `48`）与逻辑页表（`PagedKvBlockTable`，16B `KvPageEntry`）解耦，并结合基于四元组隔离键（`RadixEdgeKey`）的 `PrefixRadixCache`（OOM 优先级 `8`）与混合循环状态池（`PagedStatePool`），保证零拷贝 CoW 共享与 DMA 安全驱逐。
- **运行时与语言支持** | 面向推理专用边界（`synop-serve`），支持 `FP8` / `INT4` / `MLA` / **TurboQuant（3/4-bit 正交旋转 + QJL）** 共 9 种 KV 布局、投机解码回滚（`KvRewindReceipt`）、Prefill-Decode 分离传输（`DisaggregatedKvTransferPort`），并在 **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6 种编程语言间对等暴露。
:::

---

## 1. 预备核心术语

- **KV 缓存（Key-Value Cache）**：自回归解码期间保存在 GPU 显存中的缓冲区，用于缓存历史 Token 的注意力 Key 与 Value 向量以避免重复计算。在长上下文与大批量场景下，KV 缓存占用的显存往往超过模型权重本身。
- **内部/外部碎片化（Fragmentation）**：按 `max_seq_len` 为每个请求预分配连续缓冲区时，短请求留下的未用尾部空间（**内部碎片**）以及各请求结束时间不同造成的非连续空洞（**外部碎片**），会令显存远早于实际用量耗尽。
- **分页 KV 内存（PagedAttention 模式）**：类似操作系统虚拟内存页，将逻辑 Token 序列非连续地映射到固定大小的**物理块（`PagedBlockId`）**。只有序列增长时才逐块分配，从而消除外部碎片。
- **基数树前缀缓存（Radix Prefix Cache）**：将多个请求共享的开头部分（如系统提示词、RAG 公共文档）索引为树结构；命中时无需复制 KV，仅递增引用计数（**Copy-on-Write 租约**）即可复用。
- **DMA 引脚计数（`dma_pin_count`）**：在 Prefill-Decode 分离传输（RDMA/NVLink）或宿主机卸载过程中，当硬件正在直接读取某些物理块时，用于锁定这些块防止被 LRU 驱逐或回滚释放的计数器。
- **混合循环状态（`PagedStatePool`）**：Mamba/SSM 或线性注意力模型不维护按 Token 增长的 KV，而是保留固定大小的隐状态（recurrent state）。为支持投机解码回滚与分支（beam/tree），这类循环状态同样需要快照与 CoW 分叉能力。

---

## 2. 常见问题与 SynOP 的解决思路

生产级推理服务的 KV 缓存管理通常在以下 4 个环节出问题：

1. **连续预分配造成 60%~80% 显存浪费**：即便某个请求最终只生成 128 个 Token，也占用 32K Token 的连续缓冲区，导致并发批大小急剧缩水。
2. **相同系统提示词被重复预填充（Prefill）**：数百个用户携带相同指令与工具 Schema 发起请求时，前端 Prefill 不断从头重算，显著恶化首 Token 延迟（TTFT）。
3. **仅对 Token ID 做哈希引发前缀缓存串染**：即便两份请求的文本 Token 完全相同，只要 LoRA 适配器、图像/音频输入（`ModalityHash`）或 KV 量化格式（`FP8`/`INT4`/`MLA`/`TurboQuant3Bit`/`TurboQuant4Bit`）不同，计算结果就截然不同。只按 Token 复用会造成**静默结果污染**。
4. **异步传输与回滚中的 Use-After-Free**：在 Prefill Worker 向 Decode Worker DMA 传输 KV 页时，或在投机解码（Speculative Decoding）丢弃草稿 Token（`truncate_to_tokens`）时，若不检查引脚计数就直接回收物理块，会读取非法内存或直接崩溃。

SynOP 在 `synop-serve` 中通过四重机制解决这些问题：
- **逻辑与物理分离**：通过 16 字节 `KvPageEntry` 页表和 `PagedKvPool` 按需延迟分配固定大小页面。
- **四元组 `RadixEdgeKey` 严格隔离**：只要 `(page_tokens, adapter_slot_id, 32B ModalityHash, quant_fingerprint)` 中任意一项不同，立即切断前缀匹配，从源头杜绝串染。
- **两级 OOM 回收优先级**：内存吃紧时优先回收空闲的 `PrefixRadixCache`（`OOM_PRIORITY = 8`），最后才动用活跃序列正在使用的 `PagedKvPool`（`OOM_PRIORITY = 48`）。
- **RAII DMA 引脚 + 延迟回滚**：利用 `RadixEvictionGuard` 与 `dma_pin_count` 锁定传输中的物理块；若带引脚块遭遇回滚，不立即释放，而是打上 `FLAG_DEFERRED_REWIND` 标记，待传输完成后再安全回收。

---

## 3. 核心架构

:::cards
- **`PagedKvPool`（`core/kv.rs`）** | 基于 4B `PagedBlockId` 的物理页池（`OOM_PRIORITY = 48`）。管理 `UnquantizedDense`、`FP8(E4M3/E5M2/FNUZ)`、`INT4(Sym/Asym)`、`MlaCompressedLatent`、**`TurboQuant3Bit` · `TurboQuant4Bit`** 共 9 种 `KvQuantKind` 布局以及 `dma_pin_count`·`ref_count`
- **`PagedKvBlockTable` 与 `KvPageEntry`** | 16B `#[repr(C)]` 逻辑→物理映射表项。支持零拷贝 `cow_fork()` 以及面向投机解码的 `truncate_to_tokens()`（返回 32B `KvRewindReceipt`）
- **`PrefixRadixCache`（`core/prefix_radix.rs`）** | 基于四元组 `RadixEdgeKey` 的共享前缀树（`OOM_PRIORITY = 8`）。提供每页 O(1) 的 CoW 租约分叉、`RadixEvictionGuard` 与 64B `PrefixCacheMetrics`
- **扩展服务层（`state_and_online.rs`, `disagg.rs`, `offload_kv.rs`）** | 联动混合 SSM 专用的 `PagedStatePool`、Prefill-Decode 分离传输（`DisaggregatedKvTransferPort`）、宿主机卸载预取器（`OffloadedSparseKvPrefetcher`）与多 LoRA 调度器（`MultiLoraBatchDispatcher`）
:::

```mermaid
flowchart TD
    R1["请求 A (adapter 0, 相同系统提示词)"]:::copper
    R2["请求 B (adapter 0, 相同系统提示词)"]:::copper
    R3["请求 C (adapter 7 LoRA, 相同文本)"]:::copper
    KEY["四元组 RadixEdgeKey: tokens + adapter_id + mm_hash + quant_fp"]:::teal
    ROOT["共享节点 (adapter 0)"]:::teal
    ISO["隔离节点 (adapter 7)"]:::slate
    B0["物理块 #12 (ref_count = 2 共享)"]:::copper
    B1["物理块 #19 (请求 A 独占)"]:::slate
    B2["物理块 #24 (请求 B 独占)"]:::slate
    B3["物理块 #31 (请求 C LoRA 隔离)"]:::slate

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

## 4. 与传统方案的差异

:::compare
- **连续预分配 / 简单 Token 哈希缓存** | 每个请求预留 `max_seq_len` 导致 60%~80% 显存浪费；系统提示词重复计算，或因仅对比 Token ID 而让不同 LoRA/多模态/精度的请求发生 KV 串染。
- **`PagedKvPool` + `PrefixRadixCache`** | 仅按实际生成长度分配固定大小物理块，彻底消除外部碎片；借由四元组 `RadixEdgeKey` 严守租户、模态与量化边界，并配合 `dma_pin_count` 与两级 OOM 优先级（`8` vs `48`）保障安全驱逐与回滚。
:::

---

## 5. 执行流程与 6 种开发语言映射

:::steps
1. **校验量化布局并生成指纹**：`KvBlockQuantDesc`（48B）校验 `page_size_tokens` 是否为 2 的幂次，并计算 32 位 `quant_fingerprint()`。若选用 `KvBlockQuantDesc::turboquant_3bit()` / `turboquant_4bit()`，还会同步校验 `head_dim` 的 2 的幂次约束，在零分块 min/max 元数据下（按 `16×8×128` 计，每页 `13,824 B` / `17,920 B`，相对 FP16 约 `4.74×` / `3.66×` 压缩）赋予专用指纹，通过 `quant_fingerprint()` 隔离确保绝不与既有 FP16/FP8 前缀页混用。
2. **前缀查询与零拷贝分叉**：`PrefixRadixCache::match_prefix_and_fork()` 按四元组 `RadixEdgeKey` 逐层检索基数树，对命中的页面不拷贝 KV，只增加 `PagedBlockLease` 引用计数并以 `FLAG_SHARED_PREFIX` 挂载。
3. **分配新页并提交前缀**：仅对缓存未命中的后缀区间调用 `PagedKvPool::alloc_block()` 分配新块执行预填充/解码；当页面填满时调用 `insert_committed_prefix()` 注册回基数树。
4. **回滚 · 分离传输 · OOM 驱逐**：投机解码校验失败时，通过 `truncate_to_tokens()` 立即（或待引脚释放后延迟）回收尾部物理块。在 Prefill-Decode 分离场景下，`DisaggregatedKvTransferPort` 在持有 `dma_pin_count` 期间完成传输；遭遇 OOM 压力时，`PrefixRadixCache`（`OOM_PRIORITY = 8`）从引脚为 0 的空闲叶页开始驱逐。
5. **6 种开发语言对等调用**：`PagedKvPool`、`PrefixRadixCache`、`PagedKvBlockTable`、`KvBlockQuantDesc`、`ContinuousBatchScheduler` 等组件均通过 C99 ABI（`synop_c_serve.h`）向 **Rust · Python（`synop.serve`） · TypeScript（`synop-node`） · C99/C++20（`synop/serve.hpp`） · C#/Unity（`SynOP.Serve`） · Java 23（`rs.synop.serve`）** 暴露一致的控制接口。
:::

```mermaid
sequenceDiagram
    autonumber
    participant Sched as ContinuousBatchScheduler
    participant Radix as PrefixRadixCache
    participant Table as PagedKvBlockTable
    participant Pool as PagedKvPool

    Sched->>Radix: match_prefix_and_fork(tokens, adapter_id, mm_hash, quant_fp)
    alt 前缀命中 (四元组 RadixEdgeKey 一致)
        Radix-->>Sched: PrefixMatchResult (matched_leases + node_id)
        Sched->>Table: attach_prefix_leases(matched_leases)
    else 缓存未命中 (新后缀)
        Sched->>Pool: alloc_block()
        Pool-->>Table: append_private_leases(new_leases)
    end
    Sched->>Radix: insert_committed_prefix(page_key, lease)
    Radix->>Pool: mark_prefix_cached(block_id, true)
    Pool-->>Radix: try_reclaim_oom_bytes(target_bytes) [OOM 优先级 8]
    alt active_seq_refs == 0 and dma_pin_count == 0
        Radix->>Pool: 释放 PagedBlockLease (归还空闲池)
    else DMA 引脚仍处于锁定状态
        Radix-->>Radix: eviction_blocked_by_dma_pin_total += 1
    end
```

---

## 6. 当前限制与注意事项

- **页边界对齐限制**：`PrefixRadixCache` 仅以固定大小的**完整页面（`page_size_tokens`）**为单位提交与共享。末尾尚未填满一页的零散（tail）Token 区间不会被共享，而是保留在各请求的私有块中。
- **分离传输后端**：`exec/disagg.rs` 中的默认实现 `InProcessKvTransferBackend` 仅用于单机/进程内跨池传输验证。真实多节点 RDMA / NVLink-over-IB KV 传输需接入实现相同 `KvTransferBackend` trait 的生产后端。
- **宿主机卸载延迟**：通过 `OffloadedSparseKvPrefetcher` 卸载到 CPU 内存的页面，若未提前调用 `schedule_lookahead_prefetch()` 预取回显存，下一步注意力计算将直接暴露 PCIe 传输延迟。

---

:::details 实现规范（固定布局 POD · 常量 · 核心类型矩阵）

| 符号 | 大小 / 取值 | 用途与布局保证 |
| :--- | :--- | :--- |
| `PagedBlockId` | `4B` | `PagedKvPool` 内的 `#[repr(transparent)]` `u32` 物理页标识符 |
| `PageLeaseKind` / `KvQuantKind` | 各 `1B` | `#[repr(u8)]` DMA 方向与 9 种 KV 量化判别枚举（`Dense` / `FP8` 3 种 / `INT4` 2 种 / `MLA` / `TurboQuant3Bit` / `TurboQuant4Bit`） |
| `KvPageEntry` | `16B` | `#[repr(C)]` 页表项（`block_id`、`alloc_gen`、`filled_tokens`、`flags`、`swap_slot_id`） |
| `KvRewindReceipt` | `32B` | 追踪立即回收与 `FLAG_DEFERRED_REWIND` 延迟引脚页面的投机回滚凭证 |
| `KvBlockQuantDesc` | `48B` | 生成 `quant_fingerprint()` 的 `#[repr(C)]` 布局与量化描述符（含 `turboquant_3bit` / `turboquant_4bit` 构造器） |
| `SeqLayerReady` | `64B` | 传递给 `ContinuousBatchScheduler` 的 `#[repr(C)]` 纯 C99 POD 通知 |
| `PrefixCacheMetrics` | `64B`（`align 8`） | 记录查询次数、命中/未命中 Token、驱逐数及 DMA 引脚拦截次数的快照 |
| `PrefixRadixCache::OOM_PRIORITY` | `8` | OOM 恢复阶梯中优先回收空闲前缀页 |
| `PagedKvPool::OOM_PRIORITY` | `48` | 在前缀回收完成前保护活跃序列物理块 |
| `PagedStatePool` | — | 管理混合 SSM/线性注意力循环状态的 CoW 快照、回滚与分叉 |
:::
