# 03 — Kern-Stack: HAL, Compute, Distributed, JIT, Autograd, NN & Domänen

Dieser Leitfaden dokumentiert **Foundation bis Layer 3** des SynOP-Workspaces — den rein in Rust implementierten Kern für Numerik, Hardware-Abstraktion, Compiler, neuronale Netze und Scientific AI.

---

## 1. Foundation (`no_std`, null externe Crates)

### `synop-dtype`
- **33 `ScalarDType`s**: `F64`, `F32`, `F16`, `BF16`, `F128`, `C64`, `C128`, `C256`, **9× FP8-Formate** (`E4M3FN`, `E4M3FNUZ`, `E5M2`, `E5M2FNUZ`, `E4M3B11FNUZ`, `E8M0` usw.), `FP4`/`MXFP4`/`NVFP4`, vorzeichenbehaftete und vorzeichenlose Ganzzahlen (`I8`..`I64`, `U8`..`U64`), `Bool` sowie `BitPacked1` (1-Bit-Spikes für SNNs).
- **26 Block-Quantisierungsschemata**: GGUF `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2`/`IQ3`/`IQ4`, `NF4`, `MXFP4`, `NVFP4`, blockweise `FP8`-Skalen sowie der ausrichtungsgeprüfte `QuantLayoutDescriptor`.
- **Zählerbasierter `PhiloxRng`** und **domänenspezifische numerische Newtypes** (`FiniteF32`, `PositiveF32`, `LogProbF32`).

### `synop-opschema` & `synop-xtask`
- **63 Core Ops**, ohne Heap-Allokation fest in `.rodata` (`CORE_OP_TABLE`) verankert, mit Bitfeld `OpFlags(u64)` und einer 5-Achsen-Richtlinie für numerische Sicherheit.
- **`synop-xtask codegen`**: Erzeugt synchronisierte Operator-Schema-Bindings über **6 Sprachen** hinweg (Rust, Python, TypeScript, C99/C++20, C#, Java, Kotlin) unter `generated/`. Die Parität lässt sich jederzeit über `cargo run -p synop-xtask -- codegen --check` überprüfen.

---

## 2. Layer 0 — Hardware- & OS-Abstraktion (`synop-hal`)

- **13-Zeilen-Cross-Platform-OS-PAL (`synop-hal::pal`)**: Kapselt Unterschiede zwischen Linux, Windows und macOS (virtueller Speicher, `mmap`, W^X-JIT-Speicher, Thread-Affinität/NUMA, dynamisches Laden von Bibliotheken, IPC-Handle-Transfer, `ForkGuard`) hinter einer einzigen Plattform-Abstraktionsschicht — mit null `#[cfg(target_os)]` außerhalb von PAL.
- **Parallel-CPU-Backend**: OpenMP-freier, NUMA-bewusster Thread-Pool mit Lock-Free-Barrieren, SIMD-Dispatch (AVX2/AVX-512/NEON) und Unterstützung für W^X-JIT-Ausführung.
- **Beschleuniger-Profile**:
  - **NVIDIA CUDA (`SM70`..`SM121`)**: Volta/Ampere, Hopper `wgmma`, Blackwell Datacenter (`tcgen05` + TMEM), Blackwell Workstation (`SM120`), CUDA-Graph-Erfassung mit privater Pool-VA-Isolation.
  - **AMD ROCm**, **Apple Metal** (4-stufiges UMA-Zero-Copy + 3-stufige AOT-Metallib), **Vulkan** (Timeline Semaphores), **Google TPU** (`PJRT`), **Edge NPU** sowie **Out-of-Tree (OOT) Neuromorphic/Custom Devices**.
- Ein einheitliches 24-Byte-`HalEventToken` synchronisiert den Abschluss von Operationen über heterogene Beschleuniger hinweg.

---

## 3. Layer 1 & 1.5 — Compute, Distributed & Graph-JIT

### `synop-compute`
- **Attention-Kernel**: FlashAttention 1–4 Dispatch, Variable-Length FlashAttention, Paged Attention Split-K, Absorbed MLA Paged Attention, Block Diffusion Attention, Sparse MSA-2 Attention und Cascade LSE Merge.
- **Quantisierte & Low-Precision-GEMM**: Native `FP8`-, `NVFP4`-, `MXFP4`-, `NF4`- und `Q4_0`-Matmul-Kernel neben `f32`/`bf16`/`f16`-Matmul sowie unären, binären, Broadcast- und Reduktions-Kerneln (`sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`, `softmax`, `log_softmax`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `swiglu`, `geglu`).
- **Zeitliche & Sequenz-Scans**: Sequenzieller fusionierter Scan (mit Binomial-Revolve-Checkpointing), `parallel_associative_scan` (Mamba SSD / Gated DeltaNet / RWKV-7 / TTT) sowie Log-Semiring-DP-Scan.
- **Wissenschaftliche & Domänen-Kernel**: 1D/2D-FFT (`SpectralOps`), Deformable Conv2d (`DCNv2–v4`), Spiking-Neuron-Kernel (`LIF`/`PLIF`/`ALIF`/`AELIF`/`Izhikevich`), rein additive `BitPacked1`-`bitpacked_spike_matmul`, spärliche GNN-Aggregation, E(3)/SE(3)-Kugelflächenfunktionen & Clebsch-Gordan-Tensorprodukte (`e3_cg_tp`) sowie 3D-Volumenrendering- und Punktwolken-Operationen.

### `synop-dist`
- **N-D `DeviceMesh` & `DTensor`**: Strided- und orthogonale Sharding-Spezifikationen (`Shard`, `Replicate`, `Partial`).
- **Parallelisierungsstrategien**: FSDP2 / HSDP (feste Arena-Slots, 3-Lane-Stream-Overlap), Tensor Parallelism (TP), Sequence Parallelism (SP), Context Parallelism (CP / `MagiSparse`) und Pipeline Parallelism (PP-1F1B).
- **Collective-Gesundheit**: Flight-Recorder-Ringpuffer und SWAR-NaN-Prüfungen auf kollektiven Nutzdaten.

### `synop-graph`
- **SSA-IR & Fusion-Compiler**: Operator-Fusion, Dead-Code-Elimination, Speicherplanung und gestuftes JIT-/AOT-Binär-Caching (Format `SYNPAOT3`).

---

## 4. Layer 2 — Eigenständige Tensoren & Zero-Pickle-IO

### `synop-tensor`
- **Batched Lineare Algebra**: Cholesky-Zerlegung, SVD, symmetrische Eigenwertzerlegung (`eigh`), Dreiecks- und lineare Gleichungssysteme (`solve`), Matrixexponential (`expm`) und Newton-Schulz-Orthogonalisierung (Basis des `Muon`-Optimierers).
- **Spärliche Tensoren**: `CSR`-, `CSC`-, `COO`- und `BSR`-Layouts mit Sparse-Dense-GEMM (`SpMM`) und Sampled-Dense-Dense-Matmul (`SDDMM`).

### `synop-io`
- **Zero-Pickle-Modellformate**: Speicherabgebildete (`mmap`) **Safetensors**- und **GGUF v3**-Reader/Writer mit strikten Bereichs- und Endlichkeitsprüfungen — ohne jedes Risiko beliebiger Codeausführung.
- **Paralleler DataLoader**: Lock-Free-Prefetch-Pipeline (`BatchPrefetchIter`) mit deterministischem Epochen-Shuffling und Deadlock-freier Drop-Semantik.

---

## 5. Layer 3 — Autograd, neuronale Netze & multimodale Domänen

### `synop-autograd`
- **4 Differenzierungsmodi**:
  1. **Reverse-Mode-Tape** (klassisches Backprop mit Checkpointing)
  2. **Forward-Mode Dual Numbers / JVP** & **Hessian-Vector Products (HVP)**
  3. **Implicit Function Theorem (IFT)** für Fixpunkt-Differenzierung
  4. **Continuous-Time Neural ODE Adjoint** & PINN-Ableitungen $k$-ter Ordnung

### `synop-nn`
- **12 Optimierer**: `SGD` (Momentum/Nesterov), `Adam`, `AdamW`, `Muon` (spektrale Newton-Schulz-Orthogonalisierung), `Lion`, `L-BFGS`, `Adagrad`, `Adadelta`, `RMSprop`, `RAdam`, `NAdam`, `Adafactor` — sämtlich mit Unterstützung für `step_verified(VerifiedGrads<'_>)`.
- **Moderne Sequenz- & Transformer-Blöcke**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv1d/2d/3d`, `DeformConv2d`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention`, `LinearAttention`, `SsmBlock` (Mamba), `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `MoeLayer` / `UniversalMoeBlock` (mit `AuxLossFreeBiasState`), `HyperConnection` / `ManifoldHyperConnection` (`mHC-Raon`), `EngramMemoryBlock`, `HNetBlock`, `ConditionedDiTBlock`, `KvCache`.
- **Speculative-Decoding-Drafter**: `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead`, `MtpModuleChain`.
- **Spiking Neural Networks (SNN) Full-Stack**: `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`, `AelifSpikingBlock`, `IzhikevichNeuron`, `SpikformerBlock`, `BitPackedSpikeLinear`, `EpropLinear`, `StdpSynapse`.
- **Graph Neural Networks (GNN) & äquivariante Layer**: `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `EquivariantTpLayer`, `Fno2dBlock` (Fourier Neural Operator).

### Domänen-Crates (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`**: Bildtransformationen, RoI Align, NMS, PatchEmbed, ViT/ConvNeXt/UNet/DiT-Vision-Bausteine, Multi-Scale Deformable Attention.
- **`synop-audio`**: `STFT` / `iSTFT`, `LogMelSpectrogram`, `MFCC`, `Conformer`, `RNN-T`-Transducer-Loss, Residual Vector Quantization (`RVQ`), Finite Scalar Quantization (`FSQ`), Whisper-/Codec-LM-Frontends.
- **`synop-3d`**: 3D-Gaussian-Splatting-(`3DGS`)-Tile-Rasterizer, Instant-NGP-Multi-Resolution-`HashGrid`-NeRF, `PointNet++`, Ball Query, Farthest Point Sampling (`FPS`) sowie `VoxelRulebook` für spärliche 3D-Submanifold-Faltungen.
