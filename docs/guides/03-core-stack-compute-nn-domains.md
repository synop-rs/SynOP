# 03 — Core Stack: HAL, Compute, Distributed, JIT, Autograd, NN & Domains

This manual walks you bottom-up through **Foundation through Layer 3** of the SynOP workspace — the pure-Rust numerical, hardware, compiler, neural network, and scientific-AI core. Every crate from `synop-dtype` up to `synop-3d` compiles with **zero external runtime dependencies** and enforces `#![forbid(unsafe_code)]` everywhere above the hardware boundary.

---

## 1. Why a Strictly Acyclic Layered Stack?

Most ML frameworks grow into a tangled dependency graph where optimizers import distributed hooks, models call raw CUDA APIs, and serialization pulls in Python pickle. SynOP enforces a **strictly acyclic directed graph (DAG)** across six bottom-up tiers:

```
Foundation (no_std, 0 crates):  synop-dtype  ──▶  synop-opschema (+ synop-xtask codegen)
                                      │
Layer 0 (Hardware & OS PAL):     synop-hal  (CPU SIMD, CUDA, ROCm, Metal, Vulkan, TPU, OOT)
                                      │
Layer 1 (Kernels & Allocator):   synop-compute  (CachingAllocator, DenseTensor, Fused Ops)
                                      │
Layer 1.5 (Scale & Compile):     synop-dist (Mesh/DTensor/FSDP2)   │   synop-graph (SSA JIT/AOT)
                                      │                                       │
Layer 2 (Math & Safe IO):        synop-tensor (Linalg/Sparse)      │   synop-io (Safetensors/GGUF)
                                      │
Layer 3 (Differentiation & NN):  synop-autograd ──▶ synop-nn ──▶ synop-vision / synop-audio / synop-3d
```

Three engineering invariants pay off immediately from this rule:

1. **Zero circular rebuilds & fast CI**: Changing a Transformer block in `synop-nn` never recompiles `synop-hal` or `synop-compute`.
2. **Embedded & `#![no_std]` portability**: `synop-dtype` and `synop-opschema` run on bare-metal microcontrollers, WebAssembly, and game engines without a heap allocator or `libm`.
3. **Compile-time safety boundaries**: Hardware `unsafe` is quarantined inside `synop-hal` and low-level kernel launch bridges, while numeric types, autograd tapes, optimizers, and layers are 100% safe Rust.

---

## 2. Foundation (`synop-dtype` & `synop-opschema`)

### 2.1 `synop-dtype`: 33 `ScalarDType`s & `StorageFormat`

`synop-dtype` separates **logical element representation** from **physical buffer packing**. Every tensor carries an 8-byte `StorageFormat` enum (`Dense(ScalarDType)`, `BlockQuantized(QuantScheme)`, `PackedSubByte(CompactFloatSpec)`, `BitPacked1`, `CustomFloat`, or `CustomQuant(CustomQuantId)` for out-of-tree formats in `0x8000..=0xFFFF`).

#### The 33 Byte-Addressable `ScalarDType`s (1-Byte NonZero-Niche Enum)

| Group | Concrete Variants | Byte Width | Primary Use Case |
| :--- | :--- | :---: | :--- |
| **Standard & Extended Floats** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | `BF16` for LLM activations/weights; `F32` for master weights, accumulations & 3D coordinates (`GATE-07`); `F64`/`F128` for stiff ODEs & scientific PDEs. |
| **Complex Numbers** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | Spectral convolutions (`SpectralConv1d`/`2d`), FFT/STFT audio frontends, and Fourier Neural Operators (`Fno2dBlock`). |
| **9× FP8 Formats** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Hopper/Blackwell/MI300 FP8 Tensor Cores, delayed-amax scaling, and OCP Microscaling block exponents. |
| **Boolean & Integers** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | Masks, token IDs, CSR/COO sparse indices, Philox counters, and quantized payloads. |
| **Affine Quantized Ints** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | Classic per-tensor/per-channel INT8 inference and INT32 accumulator staging. |
| **Sub-Byte & Packed** *(via `StorageFormat`)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1` | 0.5B / 1 bit | Blackwell NVFP4/MXFP4 weights (2 elems/byte) and 64-bit word-packed `BitPackedWord` SNN spike trains (8 bytes per 64 spikes). |

#### Choosing the Right FP8 Format in Practice

- **`F8E4M3FN`** (4 exponent bits, 3 mantissa bits, max `448.0`, no Inf): **Default for forward activations and weights** on NVIDIA Hopper/Blackwell — higher mantissa precision preserves model perplexity.
- **`F8E5M2`** (5 exponent bits, 2 mantissa bits, max `57344.0`, IEEE Inf/NaN): **Default for backward gradients** (`dY`, `dX`), where dynamic range spans many orders of magnitude and underflow hurts convergence more than 1 bit of mantissa.
- **`F8E8M0FNU`** (8 unsigned exponent bits, 0 mantissa bits, pure power-of-two scale `2^(e-127)`): **Shared block exponent** for OCP Microscaling (`MXFP4`, `MXFP6`, `MXFP8`) — multiplying by `E8M0` is a shift-only exponent add in hardware.
- **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`**: Negative-zero-free variants required by AMD CDNA3 (MI300) and Graphcore/Gaudi FP8 units (`Fp8Codec` ships branchless 8-lane SWAR NaN checks for all 9 formats).

#### The 26 Block Quantization Schemes (`QuantScheme`) & Memory Math

SynOP ships **26 first-class `QuantScheme`s** organized into three families, each backed by a compile-time `QuantBlockSpec` and `BlockAlignmentGuard` (so unaligned slices fail fast instead of reading past block boundaries):

| Family | Schemes (`QuantScheme`) | Block Geometry (`elems → bytes`) | Effective Bits/Weight | 7B Params RAM | 70B Params RAM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF Inline** (13) | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18B (`F16` scale)<br>`Q4_K`: 256 → 144B (`F16`+6b)<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B (`F16` scale) | `Q4_0`: 4.50 bpw<br>`Q4_K`: 4.50 bpw<br>`Q6_K`: 6.56 bpw<br>`Q8_0`: 8.50 bpw | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX & NVFP4** (6) | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + `F32` tensor scale | `MXFP4`: 4.25 bpw<br>`NVFP4`: 4.50 bpw<br>`MXFP6`: 6.25 bpw | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **Weight-Only & Ternary** (7) | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32B (2-level scale)<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B (ternary) | `NF4`: ~4.13 bpw<br>`AWQ/GPTQ`: ~4.25 bpw<br>`BitNet158`: ~2.25 bpw | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |

> **Formula**: `Total Bytes = (NumParams / block_elements) * (data_block_bytes + per_block_scale_bytes)`. Calling `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)` performs overflow-checked, alignment-verified sizing at zero runtime cost.

`synop-dtype` also provides deterministic counter-based **`PhiloxRng` / `Philox4x32`** (identical streams across CPU threads and GPU warps) and zero-cost domain newtypes (**`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`**) that reject `NaN`/`Inf` at API boundaries.

### 2.2 `synop-opschema` & 6-Language SSOT Codegen

`synop-opschema` pins all **63 core operators** across 14 hex-banded domains inside a 64-byte cache-line-aligned `.rodata` table (`CORE_OP_TABLE`) plus a 7 KiB O(1) lookup table (`CORE_OP_SLOTS`) with **zero heap allocation and zero `.init_array` startup cost**. Every `OpDescriptor` declares:
- Fixed-bit **`OpFlags(u64)`** (`PURE`, `POINTWISE`, `FP32_COORD_REQUIRED`, etc.), compile-time verified to contain zero unknown bits.
- **`FiveAxisNumericPolicy`** (accumulation dtype, precision stance, denormal mode, SDPA backend preference, and coordinate FP32 pinning).
- Stack-backed **`infer_meta_fn`** shape/dtype/layout inference using ARM64 TBI/MTE-safe `SymDim`.

Because `CORE_OP_TABLE` is the Single Source of Truth (SSOT), **`synop-xtask codegen`** generates synchronized operator tables, opcodes, and flag bitmasks for **6 languages** (Rust, Python, TypeScript, C99/C++20, C#, Java/Kotlin) under `generated/`. Verify zero drift before every PR:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

---

## 3. Layer 0 — Hardware & OS Abstraction (`synop-hal`)

`synop-hal` turns every CPU, GPU, TPU, and custom accelerator into a uniform trait surface (`HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel`) with **zero compile-time vendor SDK linkage** — all drivers (`libcuda.so`, `libamdhip64.so`, `libtpu.so`, Metal, Vulkan) are probed dynamically at runtime via `DynamicLib`.

### 3.1 The 13-Row Cross-Platform OS PAL (`synop-hal::pal`)

SynOP enforces a strict firewall: **zero `#[cfg(target_os)]` attributes exist outside `synop-hal::pal`**. Every operating-system difference across Linux, Windows, and macOS is collapsed into a 13-row Platform Abstraction Layer (`OsPal`) so higher layers remain 100% OS-blind:

| PAL Row | Abstraction | Linux / macOS / Windows Guarantees |
| :--- | :--- | :--- |
| **1–2. Virtual Memory & `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | Page-aligned reserve/commit and zero-copy read-only file mapping for Safetensors/GGUF weights. |
| **3. Huge Pages / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | Advises transparent huge pages (`MADV_HUGEPAGE` / large pages) to cut TLB misses on multi-GB buffers. |
| **4. W^X JIT Pages** | `WxCodeBuffer` | Allocates `RW`, writes machine code, flushes I-cache, then flips to `RX` — never simultaneously writable and executable (required by macOS Apple Silicon & hardened Linux). |
| **5. Thread Affinity & NUMA** | `NumaNodeId`, `NumaSlabAllocator` | Pins worker threads and slabs to local NUMA sockets to avoid cross-socket QPI/UPI stalls. |
| **6. Dynamic Driver Loader** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | Runtime `dlopen`/`LoadLibraryW` with sanitized search paths — zero compile-time CUDA/ROCm/TPU linkage. |
| **7. Symbol Resolution** | `SymbolResolver`, `RawSymbolPtr` | Type-safe vtable loading for `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64`, and `libtpu`. |
| **8. Fork Safety** | `ForkEpochStamp` (`ForkGuard`) | Records process PID + fork generation; detects POSIX `fork()` so child processes fail fast instead of corrupting inherited GPU contexts or mutexes. |
| **9. Monotonic Clocks** | `monotonic_now_ns` | Cross-platform nanosecond monotonic clock for SLA tracking and profiling. |
| **10. IPC Handle Transfer** | `OsPal` IPC primitives | Passes CUDA/Vulkan/SHM memory handles across worker processes for disaggregated serving & multi-GPU collectives. |
| **11. Path Security** | `PathNormalizer` | Rejects `..` traversal, symlink escapes, and absolute overrides (ZIP-slip firewall for sharded checkpoints). |
| **12–13. Hardware & Env Probes** | `IsaCapabilityProbe`, `OsPal` env guards | Safe CPUID / sysctl feature detection and thread-safe environment variable inspection. |

### 3.2 Parallel-CPU Backend (Zero OpenMP)

Rather than linking `libgomp` or `libiomp5` (which notoriously deadlock across `fork()` or conflict with Python wheels), `synop-hal::cpu` implements:
- **`CpuWorkStealingPool`**: Persistent lock-free Chase-Lev `WorkStealingDeque` threadpool with zero OpenMP runtime dependency.
- **`IsaCapabilityProbe` & `SimdKernelVTable`**: Runtime CPU feature detection dispatching explicit **AVX2+FMA+F16C**, **AVX-512**, **ARM NEON**, or **Scalar** microkernels, plus multi-core **BLIS 6×16 `blis_gemm_f32`** and quantized GEMV.
- **`DenormalGuard`**: RAII MXCSR FTZ/DAZ guard preventing 100× subnormal-float slowdowns during long training runs.
- **`NumaSlabAllocator`**: NUMA-pinned slab allocator with transparent huge-page promotion above `THP_THRESHOLD_BYTES`.

### 3.3 Accelerator Profiles & Unified 24-Byte `HalEventToken`

| Backend | Hardware Coverage | Key Capabilities in `synop-hal::accel` |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta, Ampere, Ada, Hopper, Blackwell DC `SM100`, Blackwell Workstation `SM120`) | Runtime `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft`; Hopper **`wgmma`** & Blackwell **`tcgen05` + TMEM** profiles (`GpuArchProfile`); **`CudaGraphService`** with private pool VA isolation (prevents allocator aliasing during capture); **`CudaVmmService`** virtual memory & **`CudaGreenContextCarveout`** SM partitioning. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | Dynamic `libamdhip64` + `libhiprtc` JIT compilation (`HiprtcCompiler`), FNUZ FP8 native support. |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | **UMA 4-tier zero-copy** host/GPU shared buffers, 3-tier AOT Metallib caching, `MTLSharedEvent` synchronization. |
| **Vulkan 1.3 Compute** | Cross-vendor desktop, Android, embedded GPUs | SPIR-V compute shaders, storage buffers, **`VkFence` & Timeline Semaphores** for fine-grained async queues. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | Direct OpenXLA **PJRT C API** (`libtpu.so` / `PJRT_PLUGIN_PATH`) — compiles and executes `PjrtProgram` buffers natively. |
| **Edge NPU & OOT** | Custom NPUs, neuromorphic chips | Open **`HalDeviceRegistry`** (`DeviceKind::OOT_BASE`) lets external vendors register devices without modifying SynOP core. |

Cross-device synchronization uses **`HalEventToken`** — an exact **24-byte zero-padding POD** carrying `(device, stream_id, stream_gen, event_id, flags)` so a CUDA stream, a Metal queue, and a CPU worker can hand off buffer ownership safely without mutexes.

---

## 4. Layer 1 & Layer 1.5 — Compute, Distributed & Graph JIT

### 4.1 `synop-compute`: Attention, Quantized GEMM & Temporal Scans

`ComputeContext` bundles an `ExecutionStream`, a device-agnostic power-of-two **`CachingAllocator`** (returning RAII `PooledBuffer`s), cached `CudaBlasService` handles, and an NVRTC kernel cache.

#### Attention Kernel Catalog

| Kernel Entrypoint | Best For | Mechanics |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | Standard training & prefill | Auto-selects FA1/FA2 tiled, FA3 Hopper `wgmma` (`flash_attn_fa3_hopper_wgmma_bf16`), or FA4 Blackwell `tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) via `resolve_flash_attention_version`. |
| `flash_attn_varlen` | Packed ragged batches | Zero-padding variable-length attention via cumulative `cu_seqlens` offsets. |
| `paged_attention_splitk` | Long-context decode | Splits long KV sequences across threadblocks over non-contiguous physical pages, eliminating KV fragmentation. |
| `absorbed_mla_paged_attention` | DeepSeek V2/V3/V4 MLA | Absorbs `W_UK`/`W_UV` into Q/O projections and attends directly over compressed latent `c_KV` pages (4–16× less KV memory). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | Supports causal-prefix + bidirectional-block masks (`BlockDiffMaskTag`) in a single pass. |
| `msa2_shared_kv_sparse_attn_fwd` | Ultra-long sparse context | Two-stage top-k block selection (`msa2_exp_free_block_score_topk`) over shared compressed KV pages. |
| `cascade_merge_lse` | Prefix caching & Ring CP | Exact log-sum-exp (`LSE`) attention output merge across shared prefix + unique suffix or distributed chunks. |

#### Quantized GEMM & Core Primitives
- Native Tensor Core paths: `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul` (all 26 `QuantScheme`s), and `quantized_linear_q4_0`.
- Complete elementwise, broadcast, norm, and activation suite: `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.

#### Temporal & Sequence Scans
1. **Sequential Fused Scan (`ssm_scan` / `ssm_scan_bwd`)**: Supports Binomial Revolve activation checkpointing (`O(log T)` memory for ultra-long sequences).
2. **Work-Efficient `parallel_associative_scan`**: Powers linear-time sequence models — **Mamba-2 SSD**, **Gated DeltaNet**, **RWKV-7**, `linear_attention_recurrence`, and test-time-training **`ttt_linear_inner_step`**.
3. **`log_semiring_dp_scan`**: Numerically stable log-space dynamic programming for CTC, RNN-T, and CRF alignment losses.

### 4.2 `synop-dist`: `DeviceMesh`, `DTensor` & Composable N-D Parallelism

`synop-dist` loads `libnccl.so.2` dynamically at runtime (`NcclCollectiveBackend`, with an `InProcessCollectiveBackend` for deterministic single-host testing) and exposes PyTorch 2.x-style **N-D `DeviceMesh`** (`init_device_mesh`, `submesh`, `flatten`) and **`DTensor`** (`Placement::Shard(dim)`, `Placement::Replicate`, `Placement::Partial`).

#### Which Parallelism Strategy Should I Use?

| Strategy | SynOP Primitive | Shards What? | Comm Pattern | When to Choose It |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | Weights, grads & optimizer states across all GPUs | AllGather (fwd) + ReduceScatter (bwd), 3-lane overlapped | Default starting point for 7B–70B models on 1–8 nodes when each layer fits on 1 GPU. |
| **HSDP (2D)** | `fully_shard` on 2D `("replicate", "shard")` mesh | Shards intra-node, replicates inter-node | Fast NVLink AllGather/RS + periodic inter-node AllReduce | Multi-node clusters where inter-node InfiniBand/Ethernet is slower than intra-node NVLink. |
| **Tensor Parallel (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | Hidden dim of each matrix multiply | 2× AllReduce per Transformer layer (high bandwidth) | When a single layer or KV cache exceeds 1 GPU, or low-latency serving requires splitting decode across NVLink GPUs. |
| **Sequence Parallel (SP)** | Composed with TP on norm/dropout | Sequence dim outside TP matmuls | Replaces TP AllReduce with ReduceScatter + AllGather | Always pair with TP during training to eliminate replicated activation memory. |
| **Context Parallel (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | Sequence dim across attention | Ring KV P2P or head-to-seq AllToAll (or clipped sparse fragments) | Long-context training (`32k–1M+` tokens) where activations blow up even with FlashAttention. |
| **Expert Parallel (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | MoE experts across ranks | Token AllToAll dispatch/combine | Sparse MoE models (DeepSeek V3/V4, Mixtral, Qwen3-MoE) with 64–256 experts. |
| **Pipeline Parallel (PP)** | `PipelineSchedule1F1B` | Layers (stages) across nodes | Point-to-point activation/grad send/recv | 100B+ models spanning many nodes; low inter-node bandwidth; pair with micro-batching to shrink bubble overhead. |

All collectives attach a **flight recorder ring buffer** (for instant hang forensics) and **SWAR NaN checks** on payloads so a single corrupt rank never silently poisons an all-reduce.

#### Quick `DeviceMesh` + `DTensor` Sharding Example (Python)

```python
import synop
from synop import dist

# Create a 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across the "tp" axis -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```

### 4.3 `synop-graph`: SSA IR, Fusion & `SYNPAOT3` Binary Cache

`synop-graph` turns dynamic traces (`GraphTracer`) into an arena-allocated **SSA IR (`IrGraph`)** and executes a deterministic 4-stage optimization pipeline:

1. **Cleanup (`dce_pass` & epoch-scoped `cse_pass`)**: Removes dead nodes and deduplicates pure subexpressions without ever merging across activation-checkpoint epochs.
2. **Operator Fusion (`fusion_pass` & `general_fusion_pass`)**: Collapses memory-bandwidth-bound chains (`FusedAddRmsNorm`, `FusedBiasAct`, and general `FusedRegionIr` micro-op DAGs) into a single kernel launch, keeping intermediate activations in registers/SRAM.
3. **Static Memory Planning (`MemoryPlanner` + `PointsToAliasDb`)**: Assigns every SSA `ValueId` to a recycled physical `StorageLoc::Slot(i)` via linear-scan best-fit allocation, then proves **zero WAW/WAR slot-overlap hazards** (`PointsToAliasDb::verify_hazard_free()`).
4. **Tiered Execution & `SYNPAOT3` Caching (`TieredJitEngine`)**:
   - **Tier 0 / Tier 1**: Interpreted eager execution and traced SSA replay with `GuardKey7Layer` shape/dtype/device guards (`SymbolicGuardCache`).
   - **Tier 2 (Compiled JIT)**: Emits fused CUDA NVRTC kernels + `CudaGraphService` capture/replay (`GraphExecutor`), or native x86_64 AVX2 W^X JIT machine code (`emit_x86_64_avx2_kernel`).
   - **Tier 3 (`JitTier::Tier3AotFrozen`)**: Exports/loads self-verifying **`SYNPAOT3`** binary bundles (magic `SYNPAOT3` + checksum + serialized `IrGraph` + pre-compiled target artifacts) so production processes boot with **zero JIT warmup latency**.

---

## 5. Layer 2 — Standalone Tensor Math & Zero-Pickle IO

### 5.1 `synop-tensor`: Batched Linear Algebra & Sparse Formats

`synop-tensor` sits cleanly below autograd and NN so scientific solvers and data pipelines can use dense/sparse linear algebra without pulling in training code:
- **Dense BLAS & Einsum**: `einsum` (`EinsumSpec`), FP8/MX `scaled_mm`, and MoE `grouped_mm`.
- **Batched Linear Algebra** (`ExactDecompositionEngine`, `KrylovIterativeSolver`, `RandomizedSpectralEngine` on CPU & `cuSOLVER`): **Cholesky**, **SVD**, symmetric **`eigh`**, **LU / QR / triangular `solve`**, matrix exponential (**`expm`**), and 5-step **Newton-Schulz orthogonalization** (`muon_newton_schulz_5` backing the `Muon` optimizer).

#### Sparse Format Selection Guide

| Format | Struct | Best Workload | Key Operations |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | Row-sliced SpMV/SpMM, GNN message passing, online subgraph lookup | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU & GPU) |
| **CSC** | `CscMatrix` | Column-major sparse solves & transpose views of CSR graphs | Column gather, sparse LU/Cholesky factors |
| **COO** | `CooMatrix` | Incremental graph construction & edge-list ingestion | Fast sort/coalesce into CSR/CSC, `SDDMM` |
| **BSR** | `BsrMatrix` | Block-sparse attention & 2:4 / 16×16 Tensor Core structured pruning | Block-tiled `SpMM` & `SDDMM` |

`synop-tensor::sparse_spatial` also delivers spatial indexing primitives (**`knn_search`**, **`ball_query`**, **`radius_search`**, **`farthest_point_sampling`**) used directly by `synop-3d` and geometric GNNs.

### 5.2 `synop-io`: Zero-Pickle Checkpoints & Deadlock-Free DataLoader

**Why Pickle is Strictly Forbidden**: PyTorch `.pt`/`.pth` files execute arbitrary Python bytecode via `pickle.loads()` during deserialization — a critical supply-chain RCE vector and a non-starter for Rust/C++/mobile runtimes. `synop-io` supports **only pure binary, header-verified formats** backed by zero-copy **`MmapFile`**:
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`): Bounds-checked header parsing, exact byte-offset validation, and optional finiteness checks.
- **GGUF v3** (`GgufFile`, `GgufWriter`): Native reader/writer supporting `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and `IQ2_XXS` directly from mmap without intermediate dequantization copies.
- **Deadlock-Free DataLoader (`ParallelDataLoader` / `BatchPrefetchIter`)**: Deterministic epoch shuffling (`SamplerKind`), bounded lock-free prefetch queue, and clean drop semantics that never hang worker threads on early loop exit or `Ctrl-C`.

---

## 6. Layer 3 — Autograd, Optimizers, Neural Blocks & Scientific Domains

### 6.1 `synop-autograd`: Choosing Among All 4 Differentiation Modes

| Mode | API Entrypoint | Cost Profile | When to Pick It |
| :--- | :--- | :--- | :--- |
| **1. Reverse-Mode Tape** | `Tape`, `TrackedTensor`, `GradStore` | `O(1)` backward pass for scalar loss w.r.t. `N` params | Standard deep learning (`N ≫ 1` inputs, 1 scalar loss); pair with `synop-graph` activation checkpointing for deep nets. |
| **2. Forward-Mode Dual / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | `O(1)` per input direction; exact second-order `H·v` without forming `N×N` Hessian | Few inputs / many outputs, exact Hessian-Vector Products for Newton-CG/natural gradients, and `k`-th directional derivatives. |
| **3. Implicit Function Theorem (IFT)** | `ImplicitIftSolver` | `O(1)` memory independent of forward solver iterations | Deep Equilibrium Models (DEQ), differentiable convex/QP layers, and fixed-point physics solvers (`f(x*, θ) = 0`). |
| **4. Continuous-Time Neural ODE Adjoint** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | `O(1)` memory over continuous time `[t0, t1]` | Continuous normalizing flows, flow-matching trajectories, irregular time series, and Physics-Informed Neural Networks (PINNs). |

### 6.2 All 12 Built-in Optimizers (With `VerifiedGrads` Safety)

Every optimizer implements `Optimizer` and supports **`step_verified(VerifiedGrads<'_>)`**, which refuses to corrupt parameters if any gradient contains `NaN` or `Inf` (complemented by `GradScaler`, `GradAccumulator`, `clip_grad_norm_`, and 9 LR schedulers including `CosineWarmupScheduler` and `OneCycleLR`).

| Optimizer | Memory / Param | Key Mechanism | Best Used For |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (momentum) | Heavy-ball / Nesterov momentum | Vision CNNs (ResNet/ConvNeXt), RL policy baselines, sharp generalization. |
| **`Adam`** | 2× (`m`, `v`) | Adaptive 1st & 2nd moments (coupled L2) | Small models, quick prototyping, RL critics. |
| **`AdamW`** | 2× (`m`, `v`) | Decoupled weight decay | **Universal default** for Transformers, embeddings, biases, and norms. |
| **`Muon`** | 1× (momentum) | 5-step Newton-Schulz spectral orthogonalization (`muon_newton_schulz_5`) | **2D hidden weight matrices** in LLM/ViT pretraining (faster convergence & lower memory than AdamW; pair with AdamW on 1D norms/embeddings). |
| **`Lion`** | 1× (`m`) | Sign-based momentum update | Large-batch vision/diffusion training; cuts optimizer state RAM in half. |
| **`Lbfgs`** | `2m` history | Quasi-Newton limited-memory curvature | PINNs, implicit physics layers, small-parameter scientific fitting. |
| **`Adafactor`** | `O(√N)` factored | Row/col factored second moments | Ultra-memory-constrained LLM fine-tuning on single GPUs. |
| **`RMSprop`** | 1× (`v`) | Exponential moving average of squared grads | RNNs, non-stationary online RL value heads. |
| **`Adagrad`** | 1× (`v`) | Cumulative squared gradient scaling | Sparse embeddings and recommendation tables. |
| **`Adadelta`** | 2× | Unit-consistent moving-window updates | Learning-rate-free legacy sequence models. |
| **`RAdam`** | 2× (`m`, `v`) | Variance-rectified early steps | Warmup-free Transformer runs where schedule tuning is costly. |
| **`NAdam`** | 2× (`m`, `v`) | Nesterov lookahead combined with Adam | Faster convergence on smooth tabular/NLP tasks. |

#### Concrete Training Step — Python (`synop.autograd` + `synop.nn`)

```python
import synop
from synop import autograd, nn

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])
layer = nn.Linear(3, 2, bias=True, seed=123)
w, b = layer.weight, layer.bias

opt = autograd.AdamW([w, b], lr=0.05, weight_decay=0.01)
sched = autograd.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

for step in range(10):
    opt.set_lr(sched.lr_at(step))
    layer.set_weight(w); layer.set_bias(b)
    tape = autograd.Tape()
    tx = tape.leaf(x, requires_grad=False)
    ty, leaves = layer.forward_train(tape, tx)
    loss, loss_id = tape.mse_loss(ty, target)
    grads = tape.backward_from_loss(loss_id)
    _, clipped = autograd.clip_grad_norm([grads.get(leaves[0]), grads.get(leaves[1])], max_norm=1.0)
    w, b = opt.step([w, b], clipped)
```

#### Concrete Training Step — Rust (`synop_autograd` + `synop_nn`)

```rust
use synop_autograd::{AdamW, AdamWConfig, Optimizer, Tape, VerifiedGrads};
use synop_compute::ComputeContext;
use synop_nn::Linear;

fn train_step(ctx: &ComputeContext, layer: &mut Linear, opt: &mut AdamW, x: &DenseTensor, y: &DenseTensor) {
    let mut tape = Tape::new();
    let tx = tape.leaf(x.clone(), false);
    let (pred, param_leaves) = layer.forward_train(ctx, &mut tape, &tx).unwrap();
    let (_loss, loss_id) = tape.mse_loss(ctx, &pred, y).unwrap();
    let grads = tape.backward_from_loss(ctx, loss_id).unwrap();
    let raw_grads: Vec<_> = param_leaves.iter().map(|id| grads.get(*id).unwrap().clone()).collect();
    // VerifiedGrads guarantees zero NaN/Inf gradients ever reach parameter memory
    let verified = VerifiedGrads::try_from_slice(&raw_grads).expect("non-finite gradient!");
    opt.step_verified(ctx, layer.params_mut(), verified).unwrap();
}
```

### 6.3 `synop-nn` Frontier Blocks, SNN, GNN & Multimodal Domain Crates

#### Modern Sequence, MoE & Residual Highway Blocks (`synop-nn`)
- **Core & Attention**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention` (MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock` (with `AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor`), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock`, and `KvCache`.
- **Mixture-of-Experts**: `MoeLayer` and `UniversalMoeBlock` supporting `SharedExpertBranch`, `SwiGluExpertBank`, DeepSeek-style **`AuxLossFreeBiasState`** (balances expert loads without an auxiliary loss distorting gradients), and `LatentBottleneckProjector`.
- **Manifold Residual Highways**: `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection`, and **`ManifoldHyperConnection`** backed by **`RaonHelmertRadialProjector`** (closed-form doubly stochastic Birkhoff polytope projection in O(1) with zero Sinkhorn iterations) or `SinkhornKnoppProjector`.
- **Frontier Memory & Speculation**: **`EngramMemoryBlock`** (multi-head N-gram LUT memory), **`HNetBlock`** (dynamic ragged chunking via `DynamicChunkRouter`), and speculative drafters (**`DSparkConfidenceDrafter`**, **`DFlashBlockDiffusionDrafter`**, **`MtpDepthHead` / `MtpModuleChain`**).

#### Spiking Neural Networks (SNN) Full-Stack (`synop-nn::snn`)
SynOP treats event-driven neuromorphic computing as a first-class citizen rather than an afterthought:
- **Neuron Dynamics**:
  - **`LifNeuron`** (Leaky Integrate-and-Fire) & **`PlifNeuron`** (learnable membrane decay `beta` per channel).
  - **`AlifNeuron`** (adaptive firing threshold) & **`AelifNeuron` / `AelifSpikingBlock`** (adaptive exponential LIF with fused CPU/CUDA `aelif_step`/`aelif_step_bwd`).
  - **`IzhikevichNeuron`** (2-variable biophysical bursting dynamics).
- **Zero-Multiplication Inference & Local Plasticity**:
  - **`BitPackedSpikeLinear`**: Packs binary spikes into 64-bit `BitPackedWord`s (`StorageFormat::BitPacked1`) and executes add-only `bitpacked_spike_matmul` — skipping inactive bits via `ActiveBitIter` with zero floating-point multiplications.
  - **`SpikformerBlock`**: Spike-driven Transformer attention without softmax exponentiation.
  - **`EpropLinear`** (online eligibility-trace training in `O(1)` memory without Backprop-Through-Time) and **`StdpSynapse`** (biologically local Spike-Timing-Dependent Plasticity).

```python
import synop
from synop import nn

# Step a Parametric LIF neuron with fast-sigmoid surrogate gradients & soft reset
plif = nn.PlifNeuron(4, init_beta=0.8, threshold=1.0, surrogate="fast_sigmoid", reset_mode="soft")
current_in = synop.Tensor.from_list([1.5, 0.2, 2.0, 0.0], [1, 4])
v_mem = synop.Tensor.zeros([1, 4])
spikes, v_next, _ = plif.step(current_in, v_mem)
assert spikes.tolist() == [1.0, 0.0, 1.0, 0.0]
```

#### Graph Neural Networks (GNN) & E(3)/SE(3) Scientific Layers
- **Message-Passing Zoo (`synop-nn::gnn`)**: **`GcnConv`**, **`GatV2Conv`**, **`GraphSageConv`**, **`GinConv`**, **`MpnnEdgeConv`**, **`RGcnConv`** (relational multi-edge graphs), **`GlobalGraphPool`**, and **`GraphTransformerGpsBlock`** operating over CSR-backed `GraphBatch`es.
- **Equivariant & Spectral PDE Operators (`synop-nn::specialized`, `scientific`)**:
  - **`EquivariantTpLayer`**: Builds E(3)/SE(3) rotation- and translation-equivariant tensor products using `spherical_harmonics_l012` and `e3_cg_tp` (Clebsch-Gordan contractions) for molecular dynamics and protein folding.
  - **`Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`**: Complex-valued Fourier Neural Operators (`C64`) for Navier-Stokes fluid flow and climate PDEs.

#### Multimodal Domain Crates (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`** (`torchvision` + `timm` equivalent): `VisionTransforms` / `VisionPipeline` (crop, flip, jitter, normalize, Mixup/CutMix), `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, Swin `window_partition_2d`/`window_reverse_2d`, plus `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork`, and `DeformConv2d` (`DCNv2–v4`).
- **`synop-audio`** (`torchaudio` equivalent): Pure-Rust DSP (`stft`/`istft`, Slaney/HTK `LogMelFrontend`, `MfccFrontend` + Δ/ΔΔ, `GriffinLimVocoder`, Kaiser `SincResampler`, `MuLawCodec`, `SpecAugmentTransform`, `rnnt_loss_fwd_bwd`) plus neural speech blocks (**`ConformerBlock`**, **`RnntTransducerModel`**, **`ResidualVectorQuantizer` (RVQ)**, and **`FsqQuantizer` (FSQ)**).
- **`synop-3d`** (3D & Neural Rendering): Differentiable **3D Gaussian Splatting** (`GaussianSplat3dScene`, EWA splat projection + tile rasterizer fwd/bwd), **Instant-NGP** multi-resolution **`HashGrid`** NeRF (`InstantNgpNerfModel`, `nerf_volume_render_fwd`/`bwd`), **`PointNet2SetAbstraction`** (backed by `ball_query` & `farthest_point_sampling`), and **`VoxelRulebook` / `SubmanifoldSparseConv3d`** for sparse LiDAR perception (all spatial coordinates strictly pinned to FP32 under `GATE-07`).

---

## 7. Quick Verification Checklist (Foundation → Layer 3)

Run these CPU-isolated commands anytime you modify core dtypes, kernels, autograd, or domain crates:

```bash
# 1. Verify SSOT 6-language OpSchema codegen & no_std dtype invariants
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-opschema

# 2. Verify HAL PAL, compute kernels, graph JIT/SYNPAOT3, and autograd/NN
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal -p synop-compute -p synop-graph -p synop-autograd -p synop-nn

# 3. Verify Python E2E parity for Layers 0–3
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_foundation.py tests/python/test_hal.py \
  tests/python/test_layer1.py tests/python/test_layer2.py tests/python/test_layer3.py
```

---

**Next**: Continue to [04 — Models & High-Throughput Serving](04-models-and-serving.md) to assemble these Layer 3 blocks into 31+ full model architectures and serve them with continuous batching, paged KV caches, prefix radix trees, and speculative decoding.
