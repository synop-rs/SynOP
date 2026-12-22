# `DenseTensor` 与缓存分配器（`CachingAllocator`）

:::tldr
- **解决的问题** | 每步反复调用 `malloc`/`cuMemAlloc` 带来的驱动同步与缺页中断开销，以及张量变形时不必要的内存拷贝成本。
- **执行路径** | `DenseTensor::allocate` -> 查询 `2` 的幂次分桶 -> `PooledBuffer`（`RAII` 自动归还）-> `reshape` 时基于 `Arc` 的零拷贝视图
- **运行时开销** | 分桶最小尺寸与对齐 `256 B`，每个分桶缓存上限 `256` 个；`reshape`/`clone` 发生 `0` 次内存分配与字节拷贝。
:::

---

## 1. 需先了解的核心术语

首先明确本文涉及的内存与张量术语的确切含义。

- **内存分配器（Allocator）**：在程序需要时向操作系统（`malloc`/`mmap`）或 GPU 驱动（`cuMemAlloc`）申请内存、并在使用完毕后归还的层。若在 GPU 上直接反复分配与释放，会造成命令流串行化，吞吐量急剧下降。
- **分桶池化（Bucket Pooling）**：不按原始请求大小直接分配，而是向上取整到固定大小类别（在 SynOP 中为不小于 `256 B` 的 `2` 的幂次：`256`、`512`、`1024`、...），按类别列表保存与复用的技术。
- **内存碎片（Fragmentation）**：空闲内存总和虽然充足，但被切碎成大小不一的块，导致无法为大张量找到连续空间的现象。
- **缺页中断（Page Fault）与 `TLB`**：**缺页中断**是指首次写入新申请的虚拟地址时，操作系统为绑定真实物理页而产生的停顿开销。**`TLB`（Translation Lookaside Buffer，转译后备缓冲器）**是缓存虚拟地址到物理地址转换的 CPU 硬件；每次分配新缓冲再释放会拉低 `TLB` 命中率。
- **内存对齐（Alignment）**：将缓冲区起始地址对齐到 `256` 字节等倍数的规则。GPU DMA 与 SIMD/TensorCore 内核只有在满足对齐时才能发挥最大带宽。
- **步幅（Stride）与零拷贝视图（Zero-Copy View）**：**步幅**表示沿张量每一维度前进到下一个元素时需要跨越的元素数量。**零拷贝视图**不复制实际数据，只重新计算形状（`shape`）与步幅，并指向同一物理缓冲区。
- **`RAII` 与引用计数（`Arc`）**：**`RAII`** 是在对象生命周期结束时（`Drop`）自动回收资源的模式。**`Arc`（Atomic Reference Counted，原子引用计数）**让多个张量线程安全地共享同一物理缓冲并统计持有数，仅当最后一个持有者释放时才归还缓冲区。

---

## 2. 面临的问题与 SynOP 的解决思路

训练或推理的每一个步骤都会创建并销毁数十个临时激活张量。若每个张量都直接向操作系统或 GPU 驱动申请与释放，内存管理开销（缺页中断、`TLB` 换入换出、驱动同步、碎片化）甚至可能超过内核计算本身。

SynOP 在 `synop-compute` 中将设备所有权（`ComputeContext`）、内存池（`CachingAllocator`）、自动回收封装（`PooledBuffer`）和张量元数据（`DenseTensor`）拆分为四个层次：

1. **预热后消除驱动调用**：直接从 `2` 的幂次分桶空闲链表取出已释放缓冲并复用。
2. **内存上限与显式回收**：将每个分桶的空闲缓冲数限制为 `256` 个，并可在需要时调用 `empty_cache()` 归还驱动。
3. **变形时消除拷贝**：将 `DenseTensor` 的物理缓冲（`Arc<PooledBuffer>`）与逻辑元数据（`shape`、`strides`）分离，使 `reshape()` 与 `clone()` 做到零字节拷贝。

---

## 3. 核心结构

:::cards
@card [上下文] `ComputeContext`
持有设备句柄、专用执行流（`ExecutionStream`）、`CachingAllocator`、已编译内核缓存以及 `4 B` 故障标志（`DeviceNumericStatus`）。厂商专属服务隔离在以 `TypeId` 为键的映射中，使张量核心不依赖特定 SDK。

@card [内存池] `CachingAllocator`
在所有 `Arc<dyn HardwareDevice>` 之上管理按 `2` 的幂次划分的空闲链表，并通过原子计数器统计 `cache_hits`、`cache_misses`、`live_bytes`、`cached_bytes`。

@card [自动归还封装] `PooledBuffer`
同时记录真实的 `DeviceBuffer`、调用方请求的 `logical_len` 以及向上取整后的 `bucket_len`。`Drop` 时不调用驱动释放 API，而是按 `bucket_len` 归还至对应分桶。

@card [张量] `DenseTensor`
将形状信息、固定 `8` 维 `strides: [i64; 8]`、数据类型（`ScalarDType`）、存储格式（`StorageFormat`）与 `storage: Arc<PooledBuffer>` 绑定。同时为 `NVFP4`、`MXFP4`、`NF4`、`AWQ` 等量化格式保留可选的 `quant_scales` 缓冲。
:::

```mermaid
flowchart TD
    subgraph API["张量与算子层 (synop-compute)"]
        CTX["ComputeContext<br/>流 · 内核缓存 · 服务映射"]:::copper
        TENS["DenseTensor<br/>shape · strides[8] · Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>零拷贝视图（共享缓冲）"]:::copper
    end

    subgraph POOL["缓存块分配器 (allocator.rs)"]
        BUCKET["分桶大小计算<br/>max(bytes, 256) 的下一个 2 的幂次"]:::teal
        FREELIST["free_buckets 空闲链表<br/>每桶上限 256 个"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len / bucket_len · Drop 时归还"]:::teal
    end

    subgraph HAL["synop-hal 设备边界"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU · CUDA · ROCm · Metal · Vulkan · TPU"]
        STAT["DeviceNumericStatus<br/>4 B NaN / +Inf / -Inf 故障标志"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"命中（复用）"| PB
    FREELIST -->|"未命中（新分配）"| DEV --> PB
    PB -->|"Drop 时自动回收"| FREELIST
    CTX --> STAT
```

---

## 4. 与传统方案的差异

:::compare
@col bad 每步直接调用 `malloc` / `cuMemAlloc`
- 每个临时激活张量都会反复触发缺页中断或 GPU 驱动同步。
- 大小不一的请求在长时间运行后会造成严重内存碎片。
- 张量一释放就归还驱动，下一步又再次申请同样大小的内存。
- 若直接依赖厂商内存 API，难以迁移至其他硬件后端。

@col good SynOP `CachingAllocator` + `PooledBuffer`
- 将请求向上取整为 `bytes.max(256).next_power_of_two()`，并保证 `align.max(256)` 对齐。
- 从哈希映射中以 O(1) 取出已释放块复用，并通过原子计数器追踪命中与未命中。
- 每个分桶设有 `256` 个上限，需要时可通过 `empty_cache()` 将空闲内存归还驱动。
- 在统一 `DeviceBuffer` 接口之上，CPU、CUDA、ROCm、Metal、Vulkan、TPU 行为完全一致。
:::

---

## 5. 缓冲生命周期与零拷贝视图流程

当 `DenseTensor::allocate` 请求字节数时，`CachingAllocator` 计算 `bucket_size`，仅在访问对应分桶时加锁。若分桶为空，则向设备请求一次分配，并向调用方返回仅暴露原始请求长度（`logical_len`）的 `PooledBuffer`。

```mermaid
sequenceDiagram
    autonumber
    participant Op as 内核 / 网络层算子
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bucket_size)
    alt 缓存未命中（初始预热）
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else 缓存命中（稳态运行）
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: 共享 Arc 的新 DenseTensor（分配 · 拷贝 0 次）
    Note over Op,Pool: 当最后一个 Arc&lt;PooledBuffer&gt; 释放时:
    Op->>Alloc: PooledBuffer::drop() -> recycle(bucket_len, buf)
    Alloc->>Pool: 缓存数 < 256 则 push（超出则归还驱动）
```

:::steps
#### 1. 维度与字节大小溢出校验
通过 `TensorShapeSpec::from_concrete(dims)` 拒绝非法形状，并使用带检查的乘法拦截元素总数（`numel`）及字节数计算中的溢出。

#### 2. 计算 `2` 的幂次分桶与 `256 B` 对齐
将所有请求向上取整到不小于 `256 B` 的 `2` 的幂次，起始地址对齐也统一调整为 `align.max(256)`。

#### 3. 零拷贝视图与克隆共享底层存储
`reshape()` 验证 `numel` 不变后仅计算新的连续步幅，并共享 `Arc::clone(&self.storage)` 与 `quant_scales`，保持 `0` 次分配与拷贝。

#### 4. 最后一处引用释放时自动回收
当 `Arc` 引用计数归 `0` 时，`PooledBuffer::drop()` 按 `bucket_len` 将内存块放回对应分桶。
:::

---

## 6. 当前限制与注意事项

- **内部碎片（Internal Fragmentation）**：由于请求会向上取整到 `2` 的幂次，例如申请 `1.1 MB` 会占用 `2 MB` 分桶（开销小于 2 倍）。
- **空闲内存归还时机**：已释放的缓冲在每个分桶中最多保留 `256` 个；若需立即将 GPU 显存让给其他进程，必须显式调用 `empty_cache()`。
- **最大维度数**：`DenseTensor` 的定长 `strides` 数组为 `[i64; 8]`，因此最多表达 `8` 维张量。

---

:::details 实现规范（`CachingAllocator` · `PooledBuffer` · `ComputeContext` · `DenseTensor`）
| 符号 | 位置 | 核心规则 / 字段 |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | 最小分桶尺寸类别与对齐基准（`256` 字节）。 |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | 每个尺寸类别的空闲缓冲缓存上限（`256` 个）。 |
| `CachingAllocator::empty_cache()` | `allocator.rs` | 清空 `free_buckets` 并将 `cached_bytes` 归 `0`，归还给驱动。 |
| `PooledBuffer` | `allocator.rs` | 对外暴露 `logical_len`，`Drop` 时按 `bucket_len` 回收。 |
| `ComputeContext::init_services` | `tensor.rs` | 基于 `TypeId` 键的不可变 `HashMap`，无锁查询厂商/OOT 服务。 |
| `ComputeContext::kernel_cache` | `tensor.rs` | 面向 NVRTC/HIPRTC/MSL/SPIR-V 的 `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>`。 |
| `DeviceNumericStatus` | `tensor.rs` | `4 B` `AtomicU32` 故障标志（第 31 位 `NaN`，第 30 位 `+Inf`，第 29 位 `-Inf`，第 0..28 位 `op_tag`）。 |
| `DenseTensor::reshape()` | `tensor.rs` | 验证 `numel == self.numel` 后返回共享 `Arc<PooledBuffer>` 的零拷贝视图。 |
| `DenseTensor::quant_scales` | `tensor.rs` | 分块量化格式的独立缩放缓冲（`Option<Arc<PooledBuffer>>`）。 |
:::
