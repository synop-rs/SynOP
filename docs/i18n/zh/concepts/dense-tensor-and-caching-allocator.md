# 什么是 `DenseTensor` 与缓存分配器？

:::tldr
- **目标** | 理解 `ComputeContext`、`DenseTensor`、`CachingAllocator` 与 `PooledBuffer` 如何消除逐帧分配停顿并实现零拷贝视图。
- **路径** | `DenseTensor::allocate` -> `CachingAllocator::allocate` -> `PooledBuffer`（2 的幂次桶）-> `Drop::drop` -> `recycle`
- **保证** | 256 字节最小分桶与对齐、有界空闲链表缓存（`MAX_CACHED_PER_BUCKET = 256`）、跨任意 `Arc<dyn HardwareDevice>` 的 RAII 复用，以及无锁 `DeviceNumericStatus` 锁存。
:::

---

## 1. `synop-compute` 中的核心内存栈

每个训练或推理步都会创建并销毁数十个短生命周期的激活张量。若为每个张量都调用操作系统（`mmap`/`malloc`）或 GPU 驱动（`cuMemAlloc`/`cuMemFree`），内存管理就会迅速成为主要瓶颈。

SynOP 将设备所有权、块池化与张量元数据拆分为四个协同工作的类型。它们共同保证热循环在 CPU、CUDA、ROCm、Metal、Vulkan 与 TPU 后端上免于驱动级内存分配。

:::cards
@card [上下文] `ComputeContext`
持有设备句柄、专用 `ExecutionStream`、`CachingAllocator`、多 IR `kernel_cache` 以及无锁 `DeviceNumericStatus` 锁存器。厂商专属服务存储在以 `TypeId` 为键的开放式 `ServiceInitMap` 中，结构体本身不绑定任何厂商字段。

@card [内存池] `CachingAllocator`
在任意 `Arc<dyn HardwareDevice>` 之上维护按 2 的幂次大小分桶的空闲链表（`HashMap<usize, Vec<Box<dyn DeviceBuffer>>>`）。使用 relaxed 原子变量追踪 `cache_hits`、`cache_misses`、`live_bytes` 与 `cached_bytes`。

@card [RAII] `PooledBuffer`
将已分配的 `Box<dyn DeviceBuffer>` 与其 `logical_len`、向上取整后的 `bucket_len` 及 `Arc<CachingAllocator>` 封装在一起。在 `Drop` 时，它将物理块归还给空闲链表，而非调用驱动释放接口。

@card [张量] `DenseTensor`
将 `TensorMetaSpec`、8 通道 `strides: [i64; 8]`、`ScalarDType` 与 `StorageFormat` 同 `storage: Arc<PooledBuffer>` 配对。支持可选的设备端 `quant_scales` 缓冲区，用于 `NVFP4`、`MXFP4`、`NF4`、`AWQ` 等分块量化格式。
:::

```mermaid
flowchart TD
    subgraph API["张量与算子层（synop-compute）"]
        CTX["ComputeContext<br/>stream + kernel_cache + ServiceInitMap"]:::copper
        TENS["DenseTensor<br/>meta + strides[8] + Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>零拷贝 Arc::clone(&amp;storage)"]:::copper
    end

    subgraph POOL["L1 缓存块分配器（allocator.rs）"]
        BUCKET["bucket_size(bytes)<br/>bytes.max(256).next_power_of_two()"]:::teal
        FREELIST["free_buckets HashMap&lt;usize, Vec&lt;Box&lt;dyn DeviceBuffer&gt;&gt;&gt;<br/>上限：每桶 256 个块"]:::teal
        PB["PooledBuffer（RAII）<br/>logical_len + bucket_len + Drop 时回收"]:::teal
    end

    subgraph HAL["synop-hal 设备边界"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU / CUDA / ROCm / Metal / Vulkan / TPU"]
        STAT["DeviceNumericStatus<br/>4B AtomicU32 NaN / +Inf / -Inf 锁存器"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"缓存命中"| PB
    FREELIST -->|"缓存未命中"| DEV --> PB
    PB -->|"Drop::drop"| FREELIST
    CTX --> STAT
```

---

## 2. 为何逐帧 `malloc` 与 `cudaMalloc` 会扼杀吞吐量

驱动级分配器面向低频、粗粒度的内存请求。在 GPU 上，`cuMemAlloc` 与 `cuMemFree` 经常序列化命令流或触发内核态页表更新。

即便在 CPU 上，每步分配数 MB 的缓冲区也会造成缺页异常和 TLB 抖动。按 2 的幂次分桶的缓存池在预热阶段一次性支付驱动分配成本，后续步骤仅需一次弹桶即可完成服务。

:::compare
@col bad 每步直接调用 `malloc` / `cuMemAlloc`
- 对每个临时激活张量触发 OS 缺页异常或 GPU 驱动同步。
- 变长张量形状会在长时间运行中将设备显存碎片化为不可用空洞。
- 丢弃张量会立即将显存归还驱动，迫使下一步重新分配。
- 硬编码厂商分配器将张量代码绑定在单一 GPU SDK 上。

@col good SynOP `CachingAllocator` + `PooledBuffer`
- 对所有请求执行 `bytes.max(256).next_power_of_two()` 取整，并强制 `align.max(256)` 对齐。
- 以 O(1) 哈希表弹出操作复用已释放块，并通过 relaxed 原子计数器统计命中与未命中。
- 缓存上限为 `MAX_CACHED_PER_BUCKET = 256`；`empty_cache()` 可按需将显存归还驱动。
- 通过 `DeviceBuffer` Trait 在任意 `Arc<dyn HardwareDevice>` 上保持一致行为。
:::

---

## 3. 生命周期：命中、未命中、零拷贝视图与回收

当 `DenseTensor::allocate` 请求 `bytes` 字节时，`CachingAllocator` 计算目标桶大小，并仅在弹出内存块的瞬间锁定 `free_buckets`。若桶为空，则一次性调用 `device.allocate(bucket, eff_align, AllocHint::device_local())`。

`PooledBuffer` 通过 `byte_len()`、`as_host_slice()` 与 `as_host_slice_mut()` 仅向调用方暴露 `logical_len`。同时内部保留 `bucket_len`，使 `recycle()` 能把块准确归还到原先的大小类别中。

```mermaid
sequenceDiagram
    autonumber
    participant Op as 内核 / 层算子
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bytes.max(256).next_power_of_two())
    alt 缓存未命中（预热）
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else 缓存命中（稳态）
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: 共享 Arc&lt;PooledBuffer&gt; 的新 DenseTensor（0 次分配）
    Note over Op,Pool: 当最后一个 Arc&lt;PooledBuffer&gt; 释放时：
    Op->>Alloc: PooledBuffer::drop() -&gt; recycle(bucket_len, buf)
    Alloc->>Pool: 若 len &lt; 256 则 push(buf)（否则释放回驱动）
```

---

## 4. 步长、零拷贝视图与内存布局

张量的逻辑形状与物理缓冲区彼此解耦。`DenseTensor` 在引用计数的 `storage: Arc<PooledBuffer>` 旁保存 `meta: TensorMetaSpec` 和定长数组 `strides: [i64; 8]`。

调用 `reshape(&self, new_dims)` 会校验元素总数与 `self.numel` 是否一致并计算新的连续步长。它返回的新 `DenseTensor` 持有 `Arc::clone(&self.storage)` 并克隆可选的 `quant_scales` 句柄，期间执行零次设备分配和零字节拷贝。

:::steps
#### 1. 校验维度与字节大小
`TensorShapeSpec::from_concrete(dims)` 拒绝非法形状，带溢出检查的乘法防止 `numel` 与 `byte_len` 溢出。

#### 2. 计算 2 的幂次桶与有效对齐
`CachingAllocator::bucket_size` 将每个请求映射为至少 `256` 字节并通过 `next_power_of_two()` 向上取整，同时设置 `eff_align = align.max(256)`。

#### 3. 共享存储以实现零拷贝视图与克隆
`DenseTensor::clone()` 与 `DenseTensor::reshape()` 都只递增 `Arc<PooledBuffer>` 引用计数，而非复制设备内存。

#### 4. 通过 RAII 与步锁存器实现确定性回收
最后一个视图释放时会自动回收内存块而不会阻塞执行。与此同时，`DeviceNumericStatus` 将 `NaN`/`+Inf`/`-Inf` 记录进单个 4 字节 `AtomicU32` 锁存器，并在每步通过 `check_and_clear` 检查一次。
:::

---

## 5. 关键常量与类型参考

:::details `CachingAllocator`、`PooledBuffer`、`ComputeContext` 与 `DenseTensor` 矩阵
| 符号 | 位置 | 关键规则 / 字段 |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | 所有池化分配的最小分桶大小（`256` 字节）。 |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | 每个 2 的幂次桶最多保留 `256` 个空闲缓冲区。 |
| `CachingAllocator::empty_cache()` | `allocator.rs` | 清空 `free_buckets` 并将 `cached_bytes` 重置为 `0`，将内存归还驱动。 |
| `PooledBuffer` | `allocator.rs` | 实现 `DeviceBuffer`；对外暴露 `logical_len`，在 `Drop` 时按 `bucket_len` 回收。 |
| `ComputeContext::init_services` | `tensor.rs` | 以 `TypeId` 为键的不可变 `HashMap`，用于热路径零锁访问厂商/OOT 服务。 |
| `ComputeContext::kernel_cache` | `tensor.rs` | `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>`，缓存 NVRTC、HIPRTC、MSL、SPIR-V 内核。 |
| `DeviceNumericStatus` | `tensor.rs` | 4 字节 `AtomicU32` 锁存器：第 31 位 `NaN`、第 30 位 `+Inf`、第 29 位 `-Inf`、第 0..28 位 `op_tag`。 |
| `DenseTensor::reshape()` | `tensor.rs` | 校验 `numel == self.numel` 并共享 `Arc<PooledBuffer>` 的零拷贝视图。 |
| `DenseTensor::quant_scales` | `tensor.rs` | 可选 `Option<Arc<PooledBuffer>>`，保存分块量化格式的分离缩放因子。 |
:::
