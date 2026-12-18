# 03 — Core Stack: HAL, Compute, Distributed, JIT, Autograd, NN & Domains

This guide documents **Foundation through Layer 3** of the SynOP workspace — the pure-Rust numerical, hardware, compiler, neural network, and scientific-AI core.

---

## 1. Foundation (`no_std`, Zero External Crates)

### `synop-dtype`
- **33 `ScalarDType`s**: `F64`, `F32`, `F16`, `BF16`, `F128`, `C64`, `C128`, `C256`, **9× FP8 formats** (`E4M3FN`, `E4M3FNUZ`, `E5M2`, `E5M2FNUZ`, `E4M3B11FNUZ`, `E8M0`, etc.), `FP4`/`MXFP4`/`NVFP4`, signed/unsigned integers (`I8`..`I64`, `U8`..`U64`), `Bool`, and `BitPacked1` (1-bit spikes for SNNs).
- **26 Block Quantization Schemes**: GGUF `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2`/`IQ3`/`IQ4`, `NF4`, `MXFP4`, `NVFP4`, `FP8` blockwise scales, plus alignment-checked `QuantLayoutDescriptor`.
- **Counter-based `PhiloxRng`** and **domain numeric newtypes** (`FiniteF32`, `PositiveF32`, `LogProbF32`).

### `synop-opschema` & `synop-xtask`
- **63 Core Ops** pinned in `.rodata` (`CORE_OP_TABLE`) with zero heap allocation, fixed-bit `OpFlags(u64)`, and a 5-axis numeric safety policy.
- **`synop-xtask codegen`**: Emits synchronized operator schema bindings across **6 languages** (Rust, Python, TypeScript, C99/C++20, C#, Java, Kotlin) under `generated/`. Verify parity at any time via `cargo run -p synop-xtask -- codegen --check`.

---

## 2. Layer 0 — Hardware & OS Abstraction (`synop-hal`)

- **13-Row Cross-Platform OS PAL (`synop-hal::pal`)**: Isolates Linux, Windows, and macOS differences (virtual memory, `mmap`, W^X JIT memory, thread affinity/NUMA, dynamic library loading, IPC handle transfer, `ForkGuard`) behind a single platform abstraction layer with zero `#[cfg(target_os)]` outside PAL.
- **Parallel-CPU Backend**: Zero-OpenMP NUMA-aware thread pool with lock-free barriers, SIMD dispatch (AVX2/AVX-512/NEON), and W^X JIT execution support.
- **Accelerator Profiles**:
  - **NVIDIA CUDA (`SM70`..`SM121`)**: Volta/Ampere, Hopper `wgmma`, Blackwell Datacenter (`tcgen05` + TMEM), Blackwell Workstation (`SM120`), CUDA Graph capture with private pool VA isolation.
  - **AMD ROCm**, **Apple Metal** (UMA 4-tier zero-copy + 3-tier AOT Metallib), **Vulkan** (Timeline Semaphores), **Google TPU** (`PJRT`), **Edge NPU**, and **Out-of-Tree (OOT) Neuromorphic/Custom Devices**.
- Unified 24-byte `HalEventToken` synchronizes completion across heterogeneous accelerators.

---

## 3. Layer 1 & 1.5 — Compute, Distributed & Graph JIT

### `synop-compute`
- **Attention Kernels**: FlashAttention 1–4 dispatch, Variable-Length FlashAttention, Paged Attention Split-K, Absorbed MLA Paged Attention, Block Diffusion Attention, Sparse MSA-2 Attention, and Cascade LSE Merge.
- **Quantized & Low-Precision GEMM**: Native `FP8`, `NVFP4`, `MXFP4`, `NF4`, and `Q4_0` matmul kernels alongside `f32`/`bf16`/`f16` matmul and unary/binary/broadcast/reduction kernels (`sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`, `softmax`, `log_softmax`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `swiglu`, `geglu`).
- **Temporal & Sequence Scans**: Sequential fused scan (with Binomial Revolve checkpointing), `parallel_associative_scan` (Mamba SSD / Gated DeltaNet / RWKV-7 / TTT), and Log-Semiring DP scan.
- **Scientific & Domain Kernels**: 1D/2D FFT (`SpectralOps`), Deformable Conv2d (`DCNv2–v4`), Spiking Neuron kernels (`LIF`/`PLIF`/`ALIF`/`AELIF`/`Izhikevich`), `BitPacked1` add-only `bitpacked_spike_matmul`, GNN sparse aggregation, E(3)/SE(3) spherical harmonics & Clebsch-Gordan tensor products (`e3_cg_tp`), and 3D volume rendering / point cloud ops.

### `synop-dist`
- **N-D `DeviceMesh` & `DTensor`**: Strided/orthogonal sharding specifications (`Shard`, `Replicate`, `Partial`).
- **Parallelism Strategies**: FSDP2 / HSDP (fixed arena slots, 3-lane stream overlap), Tensor Parallelism (TP), Sequence Parallelism (SP), Context Parallelism (CP / `MagiSparse`), and Pipeline Parallelism (PP-1F1B).
- **Collective Health**: Flight recorder ring buffer and SWAR NaN checks on collective payloads.

### `synop-graph`
- **SSA IR & Fusion Compiler**: Operator fusion, dead-code elimination, memory planning, and Tiered JIT / AOT binary caching (`SYNPAOT3` format).

---

## 4. Layer 2 — Standalone Tensor & Zero-Pickle IO

### `synop-tensor`
- **Batched Linear Algebra**: Cholesky, SVD, symmetric eigendecomposition (`eigh`), triangular & linear `solve`, matrix exponential (`expm`), and Newton-Schulz orthogonalization (backing the `Muon` optimizer).
- **Sparse Tensors**: `CSR`, `CSC`, `COO`, and `BSR` layouts with sparse-dense GEMM (`SpMM`) and sampled dense-dense matmul (`SDDMM`).

### `synop-io`
- **Zero-Pickle Model Formats**: Memory-mapped **Safetensors** and **GGUF v3** readers/writers with strict bounds and finite-value checks — zero arbitrary code execution risk.
- **Parallel DataLoader**: Lock-free prefetch pipeline (`BatchPrefetchIter`) with deterministic epoch shuffling and deadlock-free drop semantics.

---

## 5. Layer 3 — Autograd, Neural Networks & Multimodal Domains

### `synop-autograd`
- **4 Differentiation Modes**:
  1. **Reverse-Mode Tape** (standard backprop with checkpointing)
  2. **Forward-Mode Dual Numbers / JVP** & **Hessian-Vector Products (HVP)**
  3. **Implicit Function Theorem (IFT)** fixed-point differentiation
  4. **Continuous-Time Neural ODE Adjoint** & $k$-th order PINN derivatives

### `synop-nn`
- **12 Optimizers**: `SGD` (momentum/Nesterov), `Adam`, `AdamW`, `Muon` (Newton-Schulz spectral orthogonalization), `Lion`, `L-BFGS`, `Adagrad`, `Adadelta`, `RMSprop`, `RAdam`, `NAdam`, `Adafactor` — all supporting `step_verified(VerifiedGrads<'_>)`.
- **Modern Sequence & Transformer Blocks**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv1d/2d/3d`, `DeformConv2d`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention`, `LinearAttention`, `SsmBlock` (Mamba), `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `MoeLayer` / `UniversalMoeBlock` (with `AuxLossFreeBiasState`), `HyperConnection` / `ManifoldHyperConnection` (`mHC-Raon`), `EngramMemoryBlock`, `HNetBlock`, `ConditionedDiTBlock`, `KvCache`.
- **Speculative Decoding Drafters**: `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead`, `MtpModuleChain`.
- **Spiking Neural Networks (SNN) Full-Stack**: `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`, `AelifSpikingBlock`, `IzhikevichNeuron`, `SpikformerBlock`, `BitPackedSpikeLinear`, `EpropLinear`, `StdpSynapse`.
- **Graph Neural Networks (GNN) & Equivariant Layers**: `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `EquivariantTpLayer`, `Fno2dBlock` (Fourier Neural Operator).

### Domain Crates (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`**: Image transforms, RoI Align, NMS, PatchEmbed, ViT/ConvNeXt/UNet/DiT vision building blocks, multi-scale deformable attention.
- **`synop-audio`**: `STFT` / `iSTFT`, `LogMelSpectrogram`, `MFCC`, `Conformer`, `RNN-T` transducer loss, Residual Vector Quantization (`RVQ`), Finite Scalar Quantization (`FSQ`), Whisper/Codec-LM frontends.
- **`synop-3d`**: 3D Gaussian Splatting (`3DGS`) tile rasterizer, Instant-NGP multi-resolution `HashGrid` NeRF, `PointNet++`, Ball Query, Farthest Point Sampling (`FPS`), and `VoxelRulebook` submanifold 3D sparse convolutions.
