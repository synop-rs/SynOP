# What Are `DenseTensor` and the Caching Allocator?

:::tldr
- **Goal** | Understand how `ComputeContext`, `DenseTensor`, `CachingAllocator`, and `PooledBuffer` eliminate per-step allocator stalls while enabling zero-copy views.
- **Pipeline** | `DenseTensor::allocate` -> `CachingAllocator::allocate` -> `PooledBuffer` (power-of-two bucket) -> `Drop::drop` -> `recycle`
- **Guarantee** | 256-byte minimum bucket & alignment, bounded free-list cache (`MAX_CACHED_PER_BUCKET = 256`), RAII reuse across any `Arc<dyn HardwareDevice>`, and lock-free `DeviceNumericStatus` latching.
:::

---

## 1. The Core Memory Stack in `synop-compute`

Every training or inference step creates and destroys dozens of short-lived activation tensors. Calling the OS (`mmap`/`malloc`) or GPU driver (`cuMemAlloc`/`cuMemFree`) for each tensor turns memory management into the dominant bottleneck.

SynOP separates device ownership, block pooling, and tensor metadata into four cooperating types. Together, they keep hot loops free of driver-level allocations across CPU, CUDA, ROCm, Metal, Vulkan, and TPU backends.

:::cards
@card [CONTEXT] `ComputeContext`
Owns the device handle, dedicated `ExecutionStream`, `CachingAllocator`, multi-IR `kernel_cache`, and lock-free `DeviceNumericStatus` latch. Stores vendor services in an open `TypeId`-keyed `ServiceInitMap` with zero vendor-locked struct fields.

@card [POOL] `CachingAllocator`
Maintains power-of-two size-class free lists (`HashMap<usize, Vec<Box<dyn DeviceBuffer>>>`) over any `Arc<dyn HardwareDevice>`. Tracks `cache_hits`, `cache_misses`, `live_bytes`, and `cached_bytes` with relaxed atomics.

@card [RAII] `PooledBuffer`
Wraps an allocated `Box<dyn DeviceBuffer>` alongside its `logical_len`, rounded `bucket_len`, and `Arc<CachingAllocator>`. On `Drop`, it returns the physical block to the free list instead of calling the driver free API.

@card [TENSOR] `DenseTensor`
Pairs `TensorMetaSpec`, 8-lane `strides: [i64; 8]`, `ScalarDType`, and `StorageFormat` with `storage: Arc<PooledBuffer>`. Supports optional device-resident `quant_scales` buffers for block-quantized formats like `NVFP4`, `MXFP4`, `NF4`, and `AWQ`.
:::

```mermaid
flowchart TD
    subgraph API["Tensor &amp; Op Layer (synop-compute)"]
        CTX["ComputeContext<br/>stream + kernel_cache + ServiceInitMap"]:::copper
        TENS["DenseTensor<br/>meta + strides[8] + Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>Zero-Copy Arc::clone(&amp;storage)"]:::copper
    end

    subgraph POOL["L1 Caching Block Allocator (allocator.rs)"]
        BUCKET["bucket_size(bytes)<br/>bytes.max(256).next_power_of_two()"]:::teal
        FREELIST["free_buckets HashMap&lt;usize, Vec&lt;Box&lt;dyn DeviceBuffer&gt;&gt;&gt;<br/>Cap: 256 blocks per bucket"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len + bucket_len + recycle on Drop"]:::teal
    end

    subgraph HAL["synop-hal Device Boundary"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU / CUDA / ROCm / Metal / Vulkan / TPU"]
        STAT["DeviceNumericStatus<br/>4B AtomicU32 NaN / +Inf / -Inf latch"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"Cache Hit"| PB
    FREELIST -->|"Cache Miss"| DEV --> PB
    PB -->|"Drop::drop"| FREELIST
    CTX --> STAT
```

---

## 2. Why Per-Step `malloc` and `cudaMalloc` Kill Throughput

Driver allocators are built for infrequent, coarse-grained requests. On GPUs, `cuMemAlloc` and `cuMemFree` often serialize command streams or trigger kernel-mode page-table updates.

Even on CPU, allocating multi-megabyte buffers per step causes page faults and TLB churn. A power-of-two caching pool pays that driver cost once during warmup and serves later steps with a single bucket pop.

:::compare
@col bad Direct `malloc` / `cuMemAlloc` Per Step
- Invokes OS page faults or GPU driver synchronization on every temporary activation tensor.
- Variable tensor shapes fragment device memory into unusable gaps over long runs.
- Dropping a tensor immediately surrenders VRAM back to the driver, forcing reallocation next step.
- Hard-coding vendor allocators binds tensor code to a single GPU SDK.

@col good SynOP `CachingAllocator` + `PooledBuffer`
- Rounds every request with `bytes.max(256).next_power_of_two()` and enforces `align.max(256)`.
- Reuses freed blocks in O(1) hash-map pop time with relaxed atomic hit/miss counters.
- Caps retention at `MAX_CACHED_PER_BUCKET = 256`; `empty_cache()` releases VRAM on demand.
- Works identically over any `Arc<dyn HardwareDevice>` through the `DeviceBuffer` trait.
:::

---

## 3. Lifecycle: Hit, Miss, Zero-Copy View, and Recycle

When `DenseTensor::allocate` requests `bytes`, `CachingAllocator` computes the target bucket size and locks `free_buckets` only long enough to pop a block. If the bucket is empty, it calls `device.allocate(bucket, eff_align, AllocHint::device_local())` once.

`PooledBuffer` exposes only `logical_len` to callers through `byte_len()`, `as_host_slice()`, and `as_host_slice_mut()`. Meanwhile, `bucket_len` stays recorded so `recycle()` returns the block to the exact size class it came from.

```mermaid
sequenceDiagram
    autonumber
    participant Op as Kernel / Layer Op
    participant Tensor as DenseTensor
    participant Alloc as CachingAllocator
    participant Pool as free_buckets[bucket]
    participant Dev as HardwareDevice

    Op->>Tensor: DenseTensor::allocate(ctx, dims, dtype)
    Tensor->>Alloc: allocate(byte_len, 256)
    Alloc->>Pool: pop(bytes.max(256).next_power_of_two())
    alt Cache Miss (warmup)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else Cache Hit (steady state)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: New DenseTensor sharing Arc&lt;PooledBuffer&gt; (0 allocs)
    Note over Op,Pool: When last Arc&lt;PooledBuffer&gt; drops:
    Op->>Alloc: PooledBuffer::drop() -&gt; recycle(bucket_len, buf)
    Alloc->>Pool: push(buf) if len &lt; 256 (else drop to driver)
```

---

## 4. Strides, Zero-Copy Views, and Memory Layout

A tensor's logical shape and physical buffer are decoupled. `DenseTensor` stores `meta: TensorMetaSpec` and a fixed-size `strides: [i64; 8]` array beside its reference-counted `storage: Arc<PooledBuffer>`.

Calling `reshape(&self, new_dims)` checks that the element count matches `self.numel` and computes new contiguous strides. It returns a new `DenseTensor` holding `Arc::clone(&self.storage)` and cloning any `quant_scales` handle, executing zero device allocations and zero byte copies.

:::steps
#### 1. Validate dimensions and byte size
`TensorShapeSpec::from_concrete(dims)` rejects invalid shapes, and checked multiplication guards against `numel` and `byte_len` overflow.

#### 2. Compute power-of-two bucket and effective alignment
`CachingAllocator::bucket_size` maps every request to at least `256` bytes and rounds up via `next_power_of_two()`, with `eff_align = align.max(256)`.

#### 3. Share storage for zero-copy views and clones
Both `DenseTensor::clone()` and `DenseTensor::reshape()` increment the `Arc<PooledBuffer>` reference count instead of duplicating device memory.

#### 4. Reclaim deterministically with RAII and step latches
Dropping the final view recycles the block automatically without blocking execution. Separately, `DeviceNumericStatus` records `NaN`/`+Inf`/`-Inf` into one 4-byte `AtomicU32` latch inspected once per step via `check_and_clear`.
:::

---

## 5. Key Constants and Type Reference

:::details `CachingAllocator`, `PooledBuffer`, `ComputeContext`, and `DenseTensor` Matrix
| Symbol | Location | Key Rule / Field |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | `256` bytes minimum size class for all pooled allocations. |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | `256` maximum idle buffers retained per power-of-two bucket. |
| `CachingAllocator::empty_cache()` | `allocator.rs` | Clears `free_buckets` and resets `cached_bytes` to `0`, releasing memory to the driver. |
| `PooledBuffer` | `allocator.rs` | Implements `DeviceBuffer`; exposes `logical_len` while recycling `bucket_len` on `Drop`. |
| `ComputeContext::init_services` | `tensor.rs` | Immutable `TypeId`-keyed `HashMap` for 0-lock hot-path vendor/OOT services. |
| `ComputeContext::kernel_cache` | `tensor.rs` | `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>` for NVRTC, HIPRTC, MSL, SPIR-V. |
| `DeviceNumericStatus` | `tensor.rs` | 4-byte `AtomicU32` latch: bit 31 `NaN`, bit 30 `+Inf`, bit 29 `-Inf`, bits 0..28 `op_tag`. |
| `DenseTensor::reshape()` | `tensor.rs` | Zero-copy view validating `numel == self.numel` and sharing `Arc<PooledBuffer>`. |
| `DenseTensor::quant_scales` | `tensor.rs` | Optional `Option<Arc<PooledBuffer>>` holding split scales for block-quantized formats. |
:::
