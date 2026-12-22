# `DenseTensor` and the Caching Allocator (`CachingAllocator`)

:::tldr
- **Problem Solved** | Driver synchronization and page-fault overhead from calling `malloc`/`cuMemAlloc` on every step, plus wasted memory copies during tensor shape changes.
- **Execution Path** | `DenseTensor::allocate` -> Power-of-two bucket lookup -> `PooledBuffer` (`RAII` auto-return) -> `Arc`-backed zero-copy view on `reshape`
- **Runtime Cost** | Minimum bucket size and alignment `256 B`, cap of `256` cached buffers per bucket; `reshape`/`clone` perform `0` allocations and `0` byte copies.
:::

---

## 1. Core Terms to Know First

This section defines the memory and tensor terms used throughout this primer.

- **Memory Allocator**: The layer that requests memory from the OS (`malloc`/`mmap`) or GPU driver (`cuMemAlloc`) and returns it when finished. Repeated direct allocations and frees on a GPU serialize the command stream and sharply reduce throughput.
- **Bucket Pooling**: Instead of requesting exact arbitrary sizes, requests are rounded up to predefined size classes (in SynOP, powers of two starting at `256 B`: `256`, `512`, `1024`, ...) and kept in per-size free lists for reuse.
- **Memory Fragmentation**: A state where total free memory is large enough, yet split into awkwardly sized holes so that no contiguous region can hold a large tensor.
- **Page Fault and `TLB`**: A **page fault** is the stall incurred when the OS maps physical RAM on the first write to a newly allocated virtual address. The **`TLB` (Translation Lookaside Buffer)** caches virtual-to-physical address translations in CPU hardware; constantly allocating and freeing new buffers lowers `TLB` hit rates.
- **Memory Alignment**: Placing a buffer's starting address on a multiple of a boundary such as `256` bytes. GPU DMA engines and SIMD/TensorCore kernels achieve peak bandwidth when alignments match.
- **Stride and Zero-Copy View**: **Strides** form an array telling you how many elements to skip in memory to advance by one along each tensor dimension. A **zero-copy view** points at the same physical buffer while only recomputing `shape` and `strides`, copying zero bytes.
- **`RAII` and Reference Counting (`Arc`)**: **`RAII`** automatically releases a resource when an object goes out of scope (`Drop`). **`Arc` (Atomic Reference Counted)** lets multiple tensors share one physical buffer with thread-safe counting, returning the buffer only when the last user drops.

---

## 2. The Problem and SynOP's Approach

Every training or inference step creates and destroys dozens of temporary activation tensors. Requesting memory directly from the OS or GPU driver for each tensor can make memory management (page faults, `TLB` churn, driver sync, fragmentation) cost more than the compute kernels themselves.

In `synop-compute`, SynOP separates four concerns: device ownership (`ComputeContext`), memory pooling (`CachingAllocator`), automatic recycling (`PooledBuffer`), and tensor metadata (`DenseTensor`).

1. **Eliminate driver calls after warmup**: Freed buffers are popped immediately from power-of-two bucket free lists and reused.
2. **Bounded cache and explicit reclamation**: Idle buffers are capped at `256` per bucket and can be returned to the driver at any time with `empty_cache()`.
3. **Zero-copy shape changes**: Separating physical storage (`Arc<PooledBuffer>`) from logical metadata (`shape`, `strides`) eliminates byte copies in `reshape()` and `clone()`.

---

## 3. Core Architecture

:::cards
@card [Context] `ComputeContext`
Owns the device handle, dedicated `ExecutionStream`, `CachingAllocator`, compiled kernel cache, and `4 B` fault flag (`DeviceNumericStatus`). Vendor-specific services live in a `TypeId`-keyed map so the tensor core has no hard dependency on any SDK.

@card [Memory Pool] `CachingAllocator`
Manages power-of-two free lists over any `Arc<dyn HardwareDevice>`. Tracks `cache_hits`, `cache_misses`, `live_bytes`, and `cached_bytes` with atomic counters.

@card [Auto-Return Wrapper] `PooledBuffer`
Stores the underlying `DeviceBuffer` alongside the caller's `logical_len` and rounded `bucket_len`. On `Drop`, it returns the buffer to its `bucket_len` free list instead of calling the driver free API.

@card [Tensor] `DenseTensor`
Pairs shape metadata, fixed `8`-axis `strides: [i64; 8]`, `ScalarDType`, and `StorageFormat` with `storage: Arc<PooledBuffer>`. Also holds an optional `quant_scales` buffer for block-quantized formats such as `NVFP4`, `MXFP4`, `NF4`, and `AWQ`.
:::

```mermaid
flowchart TD
    subgraph API["Tensor & Op Layer (synop-compute)"]
        CTX["ComputeContext<br/>Stream · Kernel Cache · Service Map"]:::copper
        TENS["DenseTensor<br/>shape · strides[8] · Arc&lt;PooledBuffer&gt;"]:::copper
        VIEW["DenseTensor::reshape()<br/>Zero-Copy View (Shared Buffer)"]:::copper
    end

    subgraph POOL["Caching Block Allocator (allocator.rs)"]
        BUCKET["Bucket Sizing<br/>Next power of two of max(bytes, 256)"]:::teal
        FREELIST["free_buckets Free Lists<br/>Cap: 256 per bucket"]:::teal
        PB["PooledBuffer (RAII)<br/>logical_len / bucket_len · Auto-recycle on Drop"]:::teal
    end

    subgraph HAL["synop-hal Device Boundary"]
        DEV["Arc&lt;dyn HardwareDevice&gt;<br/>CPU · CUDA · ROCm · Metal · Vulkan · TPU"]
        STAT["DeviceNumericStatus<br/>4 B NaN / +Inf / -Inf Fault Flag"]
    end

    CTX --> TENS
    TENS --> VIEW
    TENS --> BUCKET --> FREELIST
    FREELIST -->|"Hit (Reuse)"| PB
    FREELIST -->|"Miss (Allocate)"| DEV --> PB
    PB -->|"Auto-recycle on Drop"| FREELIST
    CTX --> STAT
```

---

## 4. Comparison with Traditional Approaches

:::compare
@col bad Per-Step Direct `malloc` / `cuMemAlloc`
- Repeats page faults or GPU driver synchronization for every temporary activation tensor.
- Irregular request sizes fragment memory during long runs.
- Hands buffers back to the driver only to request the exact same size on the next step.
- Tight coupling to one vendor's memory API makes porting to other backends difficult.

@col good SynOP `CachingAllocator` + `PooledBuffer`
- Rounds requests to `bytes.max(256).next_power_of_two()` and enforces `align.max(256)`.
- Pops freed blocks from a hash map in O(1) and tracks hits/misses with atomic counters.
- Caps each bucket at `256` buffers and returns idle memory to the driver via `empty_cache()`.
- Works identically across CPU, CUDA, ROCm, Metal, Vulkan, and TPU over the shared `DeviceBuffer` interface.
:::

---

## 5. Buffer Lifecycle and Zero-Copy View Flow

When `DenseTensor::allocate` requests a byte size, `CachingAllocator` computes `bucket_size` and acquires the lock only to pop from that bucket. If empty, it allocates once from the device and returns a `PooledBuffer` exposing only the requested `logical_len`.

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
    Alloc->>Pool: pop(bucket_size)
    alt Cache Miss (Initial Warmup)
        Pool-->>Alloc: None
        Alloc->>Dev: allocate(bucket, eff_align, device_local)
        Dev-->>Alloc: Box&lt;dyn DeviceBuffer&gt;
    else Cache Hit (Steady State)
        Pool-->>Alloc: Some(Box&lt;dyn DeviceBuffer&gt;)
    end
    Alloc-->>Tensor: Arc&lt;PooledBuffer&gt; (live_bytes += bucket)
    Op->>Tensor: t.reshape(new_dims)
    Tensor-->>Op: New DenseTensor sharing Arc (0 allocs · 0 copies)
    Note over Op,Pool: When the last Arc&lt;PooledBuffer&gt; drops:
    Op->>Alloc: PooledBuffer::drop() -> recycle(bucket_len, buf)
    Alloc->>Pool: Push if count &lt; 256 (else return to driver)
```

:::steps
#### 1. Validate Shape and Byte-Size Overflow
`TensorShapeSpec::from_concrete(dims)` rejects invalid shapes, and checked multiplication blocks overflow while computing `numel` and byte length.

#### 2. Compute Power-of-Two Bucket and `256 B` Alignment
Every request is rounded up to a power of two at least `256 B`, with starting alignment raised to `align.max(256)`.

#### 3. Share Storage on Zero-Copy Views and Clones
`reshape()` checks that `numel` matches, computes new contiguous strides, and shares `Arc::clone(&self.storage)` and `quant_scales` with `0` allocations and `0` copies.

#### 4. Auto-Recycle When the Last Reference Drops
When the `Arc` reference count reaches `0`, `PooledBuffer::drop()` returns the block to the `bucket_len` free list.
:::

---

## 6. Current Limitations and Caveats

- **Internal Fragmentation**: Because sizes are rounded up to powers of two, requesting `1.1 MB` occupies a `2 MB` bucket (under 2× overhead in the worst case).
- **Idle Memory Release Timing**: Up to `256` freed buffers per bucket stay cached in the pool. Call `empty_cache()` explicitly when another process immediately needs GPU memory.
- **Maximum Rank**: `DenseTensor`'s fixed `strides` array is `[i64; 8]`, supporting tensors up to `8` dimensions.

---

:::details Implementation Reference (`CachingAllocator` · `PooledBuffer` · `ComputeContext` · `DenseTensor`)
| Symbol | Location | Key Rule / Field |
| :--- | :--- | :--- |
| `MIN_BUCKET_BYTES` | `allocator.rs` | Minimum bucket size class and alignment (`256` bytes). |
| `MAX_CACHED_PER_BUCKET` | `allocator.rs` | Maximum idle buffers retained per size class (`256`). |
| `CachingAllocator::empty_cache()` | `allocator.rs` | Clears `free_buckets` and resets `cached_bytes` to `0`, returning memory to the driver. |
| `PooledBuffer` | `allocator.rs` | Exposes `logical_len` externally and recycles under `bucket_len` on `Drop`. |
| `ComputeContext::init_services` | `tensor.rs` | Lock-free lookup of vendor/OOT services via a `TypeId`-keyed immutable `HashMap`. |
| `ComputeContext::kernel_cache` | `tensor.rs` | `RwLock<HashMap<(&'static str, u8), Arc<dyn CompiledKernel>>>` for NVRTC/HIPRTC/MSL/SPIR-V. |
| `DeviceNumericStatus` | `tensor.rs` | `4 B` `AtomicU32` fault flag (bit 31 `NaN`, bit 30 `+Inf`, bit 29 `-Inf`, bits 0..28 `op_tag`). |
| `DenseTensor::reshape()` | `tensor.rs` | Checks `numel == self.numel` and returns a zero-copy view sharing `Arc<PooledBuffer>`. |
| `DenseTensor::quant_scales` | `tensor.rs` | Separate scale buffer for block-quantized formats (`Option<Arc<PooledBuffer>>`). |
:::
