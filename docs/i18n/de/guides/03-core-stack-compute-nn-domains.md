# 03 — Core-Stack: HAL, Compute, Distributed, JIT, Autograd, NN & Domänen

Dieses Handbuch führt Sie von unten nach oben durch **Fundament bis Schicht 3** des SynOP-Workspace — den rein Rust-nativen Kern für Numerik, Hardware, Compiler, neuronale Netze und wissenschaftliche KI. Jedes Crate von `synop-dtype` bis `synop-3d` kompiliert mit **null externen Laufzeitabhängigkeiten** und erzwingt oberhalb der Hardwaregrenze überall `#![forbid(unsafe_code)]`.

---

## 1. Warum ein strikt azyklisch geschichteter Stack?

Die meisten ML-Frameworks wachsen zu einem verworrenen Abhängigkeitsgraphen heran, in dem Optimizer verteilte Hooks importieren, Modelle rohe CUDA-APIs aufrufen und die Serialisierung Python-`pickle` hereinzieht. SynOP erzwingt einen **strikt azyklischen gerichteten Graphen (DAG)** über sechs von unten nach oben aufbauende Ebenen:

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

Drei Engineering-Invarianten zahlen sich durch diese Regel sofort aus:

1. **Keine zirkulären Rebuilds & schnelle CI**: Eine Änderung an einem Transformer-Block in `synop-nn` kompiliert niemals `synop-hal` oder `synop-compute` neu.
2. **Embedded- & `#![no_std]`-Portabilität**: `synop-dtype` und `synop-opschema` laufen auf Bare-Metal-Mikrocontrollern, WebAssembly und Game-Engines ganz ohne Heap-Allokator oder `libm`.
3. **Kompilierzeit-Sicherheitsgrenzen**: Hardware-`unsafe` wird innerhalb von `synop-hal` und Low-Level-Kernel-Launch-Brücken in Quarantäne gehalten, während numerische Typen, Autograd-Tapes, Optimizer und Schichten zu 100 % sicheres Rust sind.

---

## 2. Fundament (`synop-dtype` & `synop-opschema`)

### 2.1 `synop-dtype`: 33 `ScalarDType`s & `StorageFormat`

`synop-dtype` trennt **logische Elementrepräsentation** von **physischer Pufferpackung**. Jeder Tensor trägt ein 8-Byte-`StorageFormat`-Enum (`Dense(ScalarDType)`, `BlockQuantized(QuantScheme)`, `PackedSubByte(CompactFloatSpec)`, `BitPacked1`, `CustomFloat` oder `CustomQuant(CustomQuantId)` für Out-of-Tree-Formate im Bereich `0x8000..=0xFFFF`).

#### Die 33 byte-adressierbaren `ScalarDType`s (1-Byte NonZero-Niche-Enum)

| Gruppe | Konkrete Varianten | Byte-Breite | Primärer Anwendungsfall |
| :--- | :--- | :---: | :--- |
| **Standard- & erweiterte Floats** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | `BF16` für LLM-Aktivierungen/-Gewichte; `F32` für Master-Gewichte, Akkumulationen & 3D-Koordinaten (`GATE-07`); `F64`/`F128` für steife ODEs & wissenschaftliche PDEs. |
| **Komplexe Zahlen** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | Spektrale Faltungen (`SpectralConv1d`/`2d`), FFT-/STFT-Audio-Frontends und Fourier Neural Operators (`Fno2dBlock`). |
| **9× FP8-Formate** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Hopper/Blackwell/MI300 FP8 Tensor Cores, Delayed-Amax-Skalierung und OCP-Microscaling-Blockexponenten. |
| **Boolean & Ganzzahlen** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | Masken, Token-IDs, CSR-/COO-Sparse-Indizes, Philox-Zähler und quantisierte Nutzdaten. |
| **Affin quantisierte Ints** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | Klassische Per-Tensor-/Per-Channel-INT8-Inferenz und INT32-Akkumulator-Staging. |
| **Sub-Byte & Gepackt** *(über `StorageFormat`)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1` | 0,5B / 1 Bit | Blackwell-NVFP4-/MXFP4-Gewichte (2 Elemente/Byte) und in 64-Bit-Wörter gepackte `BitPackedWord`-SNN-Spike-Trains (8 Byte pro 64 Spikes). |

#### Das richtige FP8-Format in der Praxis wählen

- **`F8E4M3FN`** (4 Exponentenbits, 3 Mantissenbits, Max. `448.0`, kein Inf): **Standard für Vorwärts-Aktivierungen und Gewichte** auf NVIDIA Hopper/Blackwell — höhere Mantissenpräzision bewahrt die Modell-Perplexität.
- **`F8E5M2`** (5 Exponentenbits, 2 Mantissenbits, Max. `57344.0`, IEEE Inf/NaN): **Standard für Rückwärts-Gradienten** (`dY`, `dX`), bei denen der Dynamikumfang viele Größenordnungen überspannt und Underflow der Konvergenz stärker schadet als 1 Mantissenbit.
- **`F8E8M0FNU`** (8 vorzeichenlose Exponentenbits, 0 Mantissenbits, reine Zweierpotenz-Skala `2^(e-127)`): **Geteilter Blockexponent** für OCP Microscaling (`MXFP4`, `MXFP6`, `MXFP8`) — Multiplikation mit `E8M0` ist in Hardware eine reine Shift-Exponentenaddition.
- **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`**: Varianten ohne negative Null für AMD CDNA3 (MI300) sowie Graphcore-/Gaudi-FP8-Einheiten (`Fp8Codec` liefert verzweigungsfreie 8-Lane-SWAR-NaN-Prüfungen für alle 9 Formate).

#### Die 26 Block-Quantisierungsschemata (`QuantScheme`) & Speicherberechnung

SynOP bietet **26 erstklassige `QuantScheme`s** in drei Familien, jeweils abgesichert durch ein Kompilierzeit-`QuantBlockSpec` und einen `BlockAlignmentGuard` (sodass unausgerichtete Slices sofort fehlschlagen, statt über Blockgrenzen hinauszulesen):

| Familie | Schemata (`QuantScheme`) | Blockgeometrie (`elems → bytes`) | Effektive Bits/Gewicht | RAM 7B-Params | RAM 70B-Params |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF Inline** (13) | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18B (`F16`-Skala)<br>`Q4_K`: 256 → 144B (`F16`+6b)<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B (`F16`-Skala) | `Q4_0`: 4,50 bpw<br>`Q4_K`: 4,50 bpw<br>`Q6_K`: 6,56 bpw<br>`Q8_0`: 8,50 bpw | 3,94 GB<br>3,94 GB<br>5,74 GB<br>7,44 GB | 39,4 GB<br>39,4 GB<br>57,4 GB<br>74,4 GB |
| **OCP MX & NVFP4** (6) | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + `F32`-Tensorskalierung | `MXFP4`: 4,25 bpw<br>`NVFP4`: 4,50 bpw<br>`MXFP6`: 6,25 bpw | 3,72 GB<br>3,94 GB<br>5,47 GB | 37,2 GB<br>39,4 GB<br>54,7 GB |
| **Weight-Only & Ternär** (7) | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32B (2-stufige Skala)<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B (ternär) | `NF4`: ~4,13 bpw<br>`AWQ/GPTQ`: ~4,25 bpw<br>`BitNet158`: ~2,25 bpw | 3,61 GB<br>3,72 GB<br>1,97 GB | 36,1 GB<br>37,2 GB<br>19,7 GB |

> **Formel**: `Total Bytes = (NumParams / block_elements) * (data_block_bytes + per_block_scale_bytes)`. Der Aufruf von `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)` berechnet die Größe überlaufgeprüft und ausrichtungsverifiziert ohne Laufzeitkosten.

`synop-dtype` stellt außerdem den deterministischen zählerbasierten **`PhiloxRng` / `Philox4x32`** (identische Ströme über CPU-Threads und GPU-Warps hinweg) sowie kostenfreie Domänen-Newtypes (**`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`**) bereit, die `NaN`/`Inf` an API-Grenzen abweisen.

### 2.2 `synop-opschema` & 6-Sprachen-SSOT-Codegen

`synop-opschema` verankert alle **63 Kernoperatoren** über 14 hex-gebandete Domänen hinweg in einer 64-Byte-Cacheline-ausgerichteten `.rodata`-Tabelle (`CORE_OP_TABLE`) samt einer 7-KiB-O(1)-Lookup-Tabelle (`CORE_OP_SLOTS`) mit **null Heap-Allokation und null `.init_array`-Startkosten**. Jeder `OpDescriptor` deklariert:
- Festbreitige **`OpFlags(u64)`** (`PURE`, `POINTWISE`, `FP32_COORD_REQUIRED` usw.), zur Kompilierzeit auf null unbekannte Bits geprüft.
- **`FiveAxisNumericPolicy`** (Akkumulations-Dtype, Präzisionshaltung, Denormal-Modus, SDPA-Backend-Präferenz und Koordinaten-FP32-Fixierung).
- Stack-gestützte **`infer_meta_fn`**-Shape-/Dtype-/Layout-Inferenz auf Basis von ARM64-TBI/MTE-sicherem `SymDim`.

Da `CORE_OP_TABLE` die Single Source of Truth (SSOT) bildet, erzeugt **`synop-xtask codegen`** synchronisierte Operatortabellen, Opcodes und Flag-Bitmasken für **6 Sprachen** (Rust, Python, TypeScript, C99/C++20, C#, Java/Kotlin) unter `generated/`. Prüfen Sie vor jedem PR auf Null-Drift:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

---

## 3. Schicht 0 — Hardware- & OS-Abstraktion (`synop-hal`)

`synop-hal` überführt jede CPU, GPU, TPU und jeden benutzerdefinierten Beschleuniger in eine einheitliche Trait-Oberfläche (`HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel`) mit **null Kompilierzeit-Verknüpfung zu Hersteller-SDKs** — alle Treiber (`libcuda.so`, `libamdhip64.so`, `libtpu.so`, Metal, Vulkan) werden dynamisch zur Laufzeit via `DynamicLib` erkannt.

### 3.1 Der 13-Zeilen-Cross-Platform-OS-PAL (`synop-hal::pal`)

SynOP erzwingt eine strikte Firewall: **Außerhalb von `synop-hal::pal` existieren null `#[cfg(target_os)]`-Attribute**. Jeder Betriebssystemunterschied zwischen Linux, Windows und macOS wird in einen 13-zeiligen Platform Abstraction Layer (`OsPal`) gebündelt, sodass höhere Schichten zu 100 % OS-blind bleiben:

| PAL-Zeile | Abstraktion | Garantien für Linux / macOS / Windows |
| :--- | :--- | :--- |
| **1–2. Virtueller Speicher & `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | Seitenausgerichtetes Reserve/Commit und Zero-Copy-Read-Only-Dateimapping für Safetensors-/GGUF-Gewichte. |
| **3. Huge Pages / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | Empfiehlt Transparent Huge Pages (`MADV_HUGEPAGE` / Large Pages) zur Reduktion von TLB-Misses bei Multi-GB-Puffern. |
| **4. W^X-JIT-Seiten** | `WxCodeBuffer` | Allokiert `RW`, schreibt Maschinencode, leert den I-Cache und schaltet dann auf `RX` um — niemals gleichzeitig beschreibbar und ausführbar (erforderlich für macOS Apple Silicon & gehärtetes Linux). |
| **5. Thread-Affinität & NUMA** | `NumaNodeId`, `NumaSlabAllocator` | Pinnt Worker-Threads und Slabs auf lokale NUMA-Sockets, um Socket-übergreifende QPI-/UPI-Stalls zu vermeiden. |
| **6. Dynamischer Treiberloader** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | Laufzeit-`dlopen`/`LoadLibraryW` mit bereinigten Suchpfaden — keine Kompilierzeit-Verknüpfung mit CUDA/ROCm/TPU. |
| **7. Symbolauflösung** | `SymbolResolver`, `RawSymbolPtr` | Typsicheres Vtable-Laden für `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64` und `libtpu`. |
| **8. Fork-Sicherheit** | `ForkEpochStamp` (`ForkGuard`) | Zeichnet Prozess-PID + Fork-Generation auf; erkennt POSIX-`fork()`, sodass Kindprozesse sofort abbrechen, statt geerbte GPU-Kontexte oder Mutexe zu korrumpieren. |
| **9. Monotone Uhren** | `monotonic_now_ns` | Plattformübergreifende monotone Nanosekunden-Uhr für SLA-Tracking und Profiling. |
| **10. IPC-Handle-Transfer** | `OsPal`-IPC-Primitive | Reicht CUDA-/Vulkan-/SHM-Speicherhandles über Worker-Prozesse für disaggregiertes Serving & Multi-GPU-Kollektive weiter. |
| **11. Pfadsicherheit** | `PathNormalizer` | Lehnt `..`-Traversal, Symlink-Ausbrüche und absolute Überschreibungen ab (ZIP-Slip-Firewall für geshardete Checkpoints). |
| **12–13. Hardware- & Env-Sonden** | `IsaCapabilityProbe`, `OsPal`-Env-Guards | Sichere CPUID-/sysctl-Feature-Erkennung und threadsichere Umgebungsvariablen-Prüfung. |

### 3.2 Paralleles CPU-Backend (ohne OpenMP)

Statt `libgomp` oder `libiomp5` einzubinden (die berüchtigt für Deadlocks nach `fork()` oder Konflikte mit Python-Wheels sind), implementiert `synop-hal::cpu`:
- **`CpuWorkStealingPool`**: Persistenter lock-freier Chase-Lev-`WorkStealingDeque`-Threadpool ohne OpenMP-Laufzeitabhängigkeit.
- **`IsaCapabilityProbe` & `SimdKernelVTable`**: Laufzeit-CPU-Feature-Erkennung mit Dispatch auf explizite **AVX2+FMA+F16C**-, **AVX-512**-, **ARM-NEON**- oder **Scalar**-Mikrokernel sowie Multi-Core-**BLIS-6×16-`blis_gemm_f32`** und quantisiertes GEMV.
- **`DenormalGuard`**: RAII-MXCSR-FTZ/DAZ-Guard zur Vermeidung 100-facher Verlangsamungen durch subnormale Gleitkommazahlen während langer Trainingsläufe.
- **`NumaSlabAllocator`**: NUMA-gepinnter Slab-Allokator mit Transparent-Huge-Page-Promotion oberhalb von `THP_THRESHOLD_BYTES`.

### 3.3 Beschleunigerprofile & einheitliches 24-Byte-`HalEventToken`

| Backend | Hardwareabdeckung | Zentrale Fähigkeiten in `synop-hal::accel` |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta, Ampere, Ada, Hopper, Blackwell DC `SM100`, Blackwell Workstation `SM120`) | Laufzeit-`libcuda`/`libnvrtc`/`libcublasLt`/`libcufft`; Hopper-**`wgmma`**- & Blackwell-**`tcgen05` + TMEM**-Profile (`GpuArchProfile`); **`CudaGraphService`** mit privater Pool-VA-Isolation (verhindert Allokator-Aliasing während Capture); **`CudaVmmService`** virtueller Speicher & **`CudaGreenContextCarveout`**-SM-Partitionierung. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | Dynamische `libamdhip64`- + `libhiprtc`-JIT-Kompilierung (`HiprtcCompiler`), native FNUZ-FP8-Unterstützung. |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | **UMA-4-Stufen-Zero-Copy**-Host/GPU-Shared-Buffer, 3-stufiges AOT-Metallib-Caching, `MTLSharedEvent`-Synchronisation. |
| **Vulkan 1.3 Compute** | Herstellerübergreifende Desktop-, Android- und Embedded-GPUs | SPIR-V-Compute-Shader, Storage-Buffer, **`VkFence` & Timeline-Semaphore** für feingranulare asynchrone Queues. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | Direkte OpenXLA-**PJRT-C-API** (`libtpu.so` / `PJRT_PLUGIN_PATH`) — kompiliert und führt `PjrtProgram`-Puffer nativ aus. |
| **Edge-NPU & OOT** | Kundenspezifische NPUs, neuromorphe Chips | Offene **`HalDeviceRegistry`** (`DeviceKind::OOT_BASE`) erlaubt externen Herstellern die Geräteregistrierung ohne Änderung am SynOP-Kern. |

Die geräteübergreifende Synchronisation nutzt **`HalEventToken`** — ein exaktes **24-Byte-Zero-Padding-POD** mit `(device, stream_id, stream_gen, event_id, flags)`, sodass ein CUDA-Stream, eine Metal-Queue und ein CPU-Worker Puffereigentum sicher und ohne Mutexe übergeben können.

---

## 4. Schicht 1 & Schicht 1.5 — Compute, Distributed & Graph-JIT

### 4.1 `synop-compute`: Attention, quantisiertes GEMM & zeitliche Scans

`ComputeContext` bündelt einen `ExecutionStream`, einen geräteunabhängigen Zweierpotenz-**`CachingAllocator`** (der RAII-`PooledBuffer` ausgibt), zwischengespeicherte `CudaBlasService`-Handles und einen NVRTC-Kernel-Cache.

#### Attention-Kernel-Katalog

| Kernel-Einstiegspunkt | Optimal für | Mechanik |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | Standard-Training & Prefill | Wählt automatisch FA1/FA2-Tiled, FA3-Hopper-`wgmma` (`flash_attn_fa3_hopper_wgmma_bf16`) oder FA4-Blackwell-`tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) via `resolve_flash_attention_version`. |
| `flash_attn_varlen` | Gepackte Ragged-Batches | Padding-freie Attention variabler Länge über kumulative `cu_seqlens`-Offsets. |
| `paged_attention_splitk` | Long-Context-Decode | Zerlegt lange KV-Sequenzen über Threadblocks auf nicht-zusammenhängenden physischen Seiten und eliminiert KV-Fragmentierung. |
| `absorbed_mla_paged_attention` | DeepSeek V2/V3/V4 MLA | Absorbiert `W_UK`/`W_UV` in Q-/O-Projektionen und berechnet Attention direkt über komprimierten latenten `c_KV`-Seiten (4–16× weniger KV-Speicher). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | Unterstützt kausales Präfix + bidirektionale Blockmasken (`BlockDiffMaskTag`) in einem einzigen Durchlauf. |
| `msa2_shared_kv_sparse_attn_fwd` | Ultralanger Sparse-Kontext | Zweistufige Top-k-Blockauswahl (`msa2_exp_free_block_score_topk`) über geteilte komprimierte KV-Seiten. |
| `cascade_merge_lse` | Prefix-Caching & Ring-CP | Exaktes Log-Sum-Exp-(`LSE`)-Zusammenführen von Attention-Ausgaben über geteiltes Präfix + individuelles Suffix oder verteilte Chunks. |

#### Quantisiertes GEMM & Kernprimitive
- Native Tensor-Core-Pfade: `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul` (alle 26 `QuantScheme`s) und `quantized_linear_q4_0`.
- Vollständige Suite für elementweise Operationen, Broadcasts, Normen und Aktivierungen: `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.

#### Zeitliche & Sequenz-Scans
1. **Sequenzieller fusionierter Scan (`ssm_scan` / `ssm_scan_bwd`)**: Unterstützt Binomial-Revolve-Aktivierungs-Checkpointing (`O(log T)` Speicher für ultralange Sequenzen).
2. **Arbeitseffizienter `parallel_associative_scan`**: Treibt lineare Sequenzmodelle an — **Mamba-2 SSD**, **Gated DeltaNet**, **RWKV-7**, `linear_attention_recurrence` und Test-Time-Training **`ttt_linear_inner_step`**.
3. **`log_semiring_dp_scan`**: Numerisch stabile dynamische Programmierung im Log-Raum für CTC-, RNN-T- und CRF-Alignment-Verluste.

### 4.2 `synop-dist`: `DeviceMesh`, `DTensor` & komponierbare N-D-Parallelität

`synop-dist` lädt `libnccl.so.2` dynamisch zur Laufzeit (`NcclCollectiveBackend`, ergänzt um ein `InProcessCollectiveBackend` für deterministische Single-Host-Tests) und bietet **N-D `DeviceMesh`** im PyTorch-2.x-Stil (`init_device_mesh`, `submesh`, `flatten`) sowie **`DTensor`** (`Placement::Shard(dim)`, `Placement::Replicate`, `Placement::Partial`).

#### Welche Parallelisierungsstrategie sollte ich verwenden?

| Strategie | SynOP-Primitiv | Was wird geshardet? | Kommunikationsmuster | Wann wählen? |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | Gewichte, Gradienten & Optimizer-Zustände über alle GPUs | AllGather (Fwd) + ReduceScatter (Bwd), 3-fach überlappt | Standard-Ausgangspunkt für 7B–70B-Modelle auf 1–8 Knoten, solange jede Schicht auf 1 GPU passt. |
| **HSDP (2D)** | `fully_shard` auf 2D-`("replicate", "shard")`-Mesh | Shardet innerhalb des Knotens, repliziert knotenübergreifend | Schnelles NVLink-AllGather/RS + periodisches Inter-Node-AllReduce | Multi-Node-Cluster, bei denen Inter-Node-InfiniBand/Ethernet langsamer als Intra-Node-NVLink ist. |
| **Tensor Parallel (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | Hidden-Dimension jeder Matrixmultiplikation | 2× AllReduce pro Transformer-Schicht (hohe Bandbreite) | Wenn eine einzelne Schicht oder der KV-Cache 1 GPU sprengt oder latenzarmes Serving das Decode über NVLink-GPUs aufteilen muss. |
| **Sequence Parallel (SP)** | Kombiniert mit TP auf Norm/Dropout | Sequenzdimension außerhalb der TP-Matmuls | Ersetzt TP-AllReduce durch ReduceScatter + AllGather | Im Training stets mit TP kombinieren, um replizierten Aktivierungsspeicher zu eliminieren. |
| **Context Parallel (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | Sequenzdimension über die Attention | Ring-KV-P2P oder Head-to-Seq-AllToAll (oder geclippte Sparse-Fragmente) | Long-Context-Training (`32k–1M+` Tokens), bei dem Aktivierungen selbst mit FlashAttention explodieren. |
| **Expert Parallel (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | MoE-Experten über Ranks | Token-AllToAll Dispatch/Combine | Sparse-MoE-Modelle (DeepSeek V3/V4, Mixtral, Qwen3-MoE) mit 64–256 Experten. |
| **Pipeline Parallel (PP)** | `PipelineSchedule1F1B` | Schichten (Stages) über Knoten | Punkt-zu-Punkt-Senden/-Empfangen von Aktivierungen/Gradienten | 100B+-Modelle über viele Knoten; geringe Inter-Node-Bandbreite; mit Micro-Batching paaren, um Bubble-Overhead zu minimieren. |

Alle Kollektive hängen einen **Flight-Recorder-Ringpuffer** (für sofortige Hang-Forensik) sowie **SWAR-NaN-Prüfungen** an Nutzdaten, damit ein einzelner korrupter Rank niemals stillschweigend ein AllReduce vergiftet.

#### Kurzes `DeviceMesh`- + `DTensor`-Sharding-Beispiel (Python)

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

### 4.3 `synop-graph`: SSA-IR, Fusion & `SYNPAOT3`-Binärcache

`synop-graph` überführt dynamische Traces (`GraphTracer`) in eine Arena-allokierte **SSA-IR (`IrGraph`)** und durchläuft eine deterministische 4-stufige Optimierungspipeline:

1. **Bereinigung (`dce_pass` & epochenbezogener `cse_pass`)**: Entfernt tote Knoten und dedupliziert reine Teilausdrücke, ohne jemals über Aktivierungs-Checkpoint-Epochen hinweg zu verschmelzen.
2. **Operator-Fusion (`fusion_pass` & `general_fusion_pass`)**: Verdichtet speicherbandbreitenbegrenzte Ketten (`FusedAddRmsNorm`, `FusedBiasAct` sowie allgemeine `FusedRegionIr`-Mikro-Op-DAGs) zu einem einzigen Kernel-Launch und hält Zwischenaktivierungen in Registern/SRAM.
3. **Statische Speicherplanung (`MemoryPlanner` + `PointsToAliasDb`)**: Weist jede SSA-`ValueId` per Linear-Scan-Best-Fit-Allokation einem wiederverwendeten physischen `StorageLoc::Slot(i)` zu und beweist anschließend **null WAW-/WAR-Slot-Überlappungsgefahren** (`PointsToAliasDb::verify_hazard_free()`).
4. **Mehrstufige Ausführung & `SYNPAOT3`-Caching (`TieredJitEngine`)**:
   - **Tier 0 / Tier 1**: Interpretierte Eager-Ausführung und aufgezeichnete SSA-Wiedergabe mit `GuardKey7Layer`-Shape-/Dtype-/Device-Guards (`SymbolicGuardCache`).
   - **Tier 2 (Kompiliertes JIT)**: Erzeugt fusionierte CUDA-NVRTC-Kernel + `CudaGraphService`-Capture/-Replay (`GraphExecutor`) oder nativen x86_64-AVX2-W^X-JIT-Maschinencode (`emit_x86_64_avx2_kernel`).
   - **Tier 3 (`JitTier::Tier3AotFrozen`)**: Exportiert/lädt selbstverifizierende **`SYNPAOT3`**-Binärpakete (Magic `SYNPAOT3` + Prüfsumme + serialisiertes `IrGraph` + vorkompilierte Zielartefakte), sodass Produktionsprozesse mit **null JIT-Aufwärmlatenz** starten.

---

## 5. Schicht 2 — Eigenständige Tensormathematik & Zero-Pickle-IO

### 5.1 `synop-tensor`: Gebatchte lineare Algebra & Sparse-Formate

`synop-tensor` liegt sauber unterhalb von Autograd und NN, sodass wissenschaftliche Solver und Datenpipelines dichte wie dünnbesetzte lineare Algebra nutzen können, ohne Trainingscode einzubinden:
- **Dichtes BLAS & Einsum**: `einsum` (`EinsumSpec`), FP8-/MX-`scaled_mm` und MoE-`grouped_mm`.
- **Gebatchte lineare Algebra** (`ExactDecompositionEngine`, `KrylovIterativeSolver`, `RandomizedSpectralEngine` auf CPU & `cuSOLVER`): **Cholesky**, **SVD**, symmetrisches **`eigh`**, **LU / QR / Dreiecks-`solve`**, Matrixexponential (**`expm`**) sowie 5-stufige **Newton-Schulz-Orthogonalisierung** (`muon_newton_schulz_5` als Unterbau für den `Muon`-Optimizer).

#### Auswahlhilfe für Sparse-Formate

| Format | Struct | Beste Arbeitslast | Zentrale Operationen |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | Zeilenweise SpMV/SpMM, GNN-Message-Passing, Online-Subgraph-Lookup | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU & GPU) |
| **CSC** | `CscMatrix` | Spaltenorientierte Sparse-Solves & transponierte Views von CSR-Graphen | Spalten-Gather, Sparse-LU-/Cholesky-Faktoren |
| **COO** | `CooMatrix` | Inkrementeller Graphaufbau & Einlesen von Kantenlisten | Schnelles Sortieren/Koaleszieren nach CSR/CSC, `SDDMM` |
| **BSR** | `BsrMatrix` | Block-Sparse-Attention & strukturiertes 2:4- / 16×16-Tensor-Core-Pruning | Block-gekacheltes `SpMM` & `SDDMM` |

`synop-tensor::sparse_spatial` liefert zudem räumliche Indexierungsprimitive (**`knn_search`**, **`ball_query`**, **`radius_search`**, **`farthest_point_sampling`**), die direkt von `synop-3d` und geometrischen GNNs verwendet werden.

### 5.2 `synop-io`: Zero-Pickle-Checkpoints & deadlock-freier DataLoader

**Warum Pickle strikt verboten ist**: PyTorch-`.pt`/`.pth`-Dateien führen beim Deserialisieren über `pickle.loads()` beliebigen Python-Bytecode aus — ein kritischer Supply-Chain-RCE-Vektor und für Rust-/C++-/Mobile-Runtimes unbrauchbar. `synop-io` unterstützt **ausschließlich reine binäre, header-verifizierte Formate** auf Basis von Zero-Copy-**`MmapFile`**:
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`): Bereichsgeprüftes Header-Parsing, exakte Byte-Offset-Validierung und optionale Endlichkeitsprüfungen.
- **GGUF v3** (`GgufFile`, `GgufWriter`): Nativer Reader/Writer mit Unterstützung für `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` und `IQ2_XXS` direkt aus `mmap` ohne zwischengeschaltete Dequantisierungskopien.
- **Deadlock-freier DataLoader (`ParallelDataLoader` / `BatchPrefetchIter`)**: Deterministisches Epochen-Shuffling (`SamplerKind`), begrenzte lock-freie Prefetch-Queue und saubere Drop-Semantik, bei der Worker-Threads bei vorzeitigem Schleifenabbruch oder `Ctrl-C` niemals hängen bleiben.

---

## 6. Schicht 3 — Autograd, Optimizer, neuronale Blöcke & wissenschaftliche Domänen

### 6.1 `synop-autograd`: Auswahl unter allen 4 Differenzierungsmodi

| Modus | API-Einstiegspunkt | Kostenprofil | Wann wählen? |
| :--- | :--- | :--- | :--- |
| **1. Reverse-Mode-Tape** | `Tape`, `TrackedTensor`, `GradStore` | `O(1)` Backward-Pass für skalaren Loss bzgl. `N` Parametern | Standard-Deep-Learning (`N ≫ 1` Eingaben, 1 skalarer Loss); für tiefe Netze mit `synop-graph`-Aktivierungs-Checkpointing kombinieren. |
| **2. Forward-Mode Dual / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | `O(1)` pro Eingaberichtung; exaktes zweiter-Ordnung-`H·v` ohne Aufbau der `N×N`-Hesse-Matrix | Wenige Eingaben / viele Ausgaben, exakte Hesse-Vektor-Produkte für Newton-CG/Natural Gradients und `k`-te Richtungsableitungen. |
| **3. Impliziter Funktionensatz (IFT)** | `ImplicitIftSolver` | `O(1)` Speicher unabhängig von Vorwärts-Solver-Iterationen | Deep Equilibrium Models (DEQ), differenzierbare konvexe/QP-Schichten und Fixpunkt-Physik-Solver (`f(x*, θ) = 0`). |
| **4. Zeitkontinuierlicher Neural-ODE-Adjoint** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | `O(1)` Speicher über kontinuierliche Zeit `[t0, t1]` | Continuous Normalizing Flows, Flow-Matching-Trajektorien, unregelmäßige Zeitreihen und Physics-Informed Neural Networks (PINNs). |

### 6.2 Alle 12 integrierten Optimizer (mit `VerifiedGrads`-Sicherheit)

Jeder Optimizer implementiert `Optimizer` und unterstützt **`step_verified(VerifiedGrads<'_>)`**, was eine Parameterkorruption strikt verweigert, falls irgendein Gradient `NaN` oder `Inf` enthält (ergänzt durch `GradScaler`, `GradAccumulator`, `clip_grad_norm_` und 9 LR-Scheduler einschließlich `CosineWarmupScheduler` und `OneCycleLR`).

| Optimizer | Speicher / Param | Kernmechanismus | Optimal für |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (Momentum) | Heavy-Ball- / Nesterov-Momentum | Vision-CNNs (ResNet/ConvNeXt), RL-Policy-Baselines, scharfe Generalisierung. |
| **`Adam`** | 2× (`m`, `v`) | Adaptive 1. & 2. Momente (gekoppeltes L2) | Kleine Modelle, schnelles Prototyping, RL-Critics. |
| **`AdamW`** | 2× (`m`, `v`) | Entkoppeltes Weight Decay | **Universeller Standard** für Transformer, Embeddings, Biases und Normen. |
| **`Muon`** | 1× (Momentum) | 5-stufige spektrale Newton-Schulz-Orthogonalisierung (`muon_newton_schulz_5`) | **2D-Hidden-Gewichtsmatrizen** im LLM-/ViT-Pretraining (schnellere Konvergenz & weniger Speicher als AdamW; auf 1D-Normen/Embeddings mit AdamW paaren). |
| **`Lion`** | 1× (`m`) | Vorzeichenbasiertes Momentum-Update | Large-Batch-Vision-/Diffusions-Training; halbiert den Optimizer-Zustandsspeicher. |
| **`Lbfgs`** | `2m`-Historie | Quasi-Newton-Krümmung mit begrenztem Speicher | PINNs, implizite Physikschichten, wissenschaftliches Fitting mit wenigen Parametern. |
| **`Adafactor`** | `O(√N)` faktorisiert | Zeilen-/spaltenfaktorisierte zweite Momente | Extrem speicherbegrenztes LLM-Fine-Tuning auf Einzel-GPUs. |
| **`RMSprop`** | 1× (`v`) | Exponentiell gleitender Mittelwert quadrierter Gradienten | RNNs, nicht-stationäre Online-RL-Value-Heads. |
| **`Adagrad`** | 1× (`v`) | Kumulierte Skalierung quadrierter Gradienten | Dünnbesetzte Embeddings und Empfehlungstabellen. |
| **`Adadelta`** | 2× | Einheitenkonsistente gleitende Fenster-Updates | Legacy-Sequenzmodelle ohne explizite Lernrate. |
| **`RAdam`** | 2× (`m`, `v`) | Varianzkorrigierte Anfangsschritte | Warmup-freie Transformer-Läufe, wenn Schedule-Tuning teuer ist. |
| **`NAdam`** | 2× (`m`, `v`) | Nesterov-Lookahead kombiniert mit Adam | Schnellere Konvergenz auf glatten Tabular-/NLP-Aufgaben. |

#### Konkreter Trainingsschritt — Python (`synop.autograd` + `synop.nn`)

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

#### Konkreter Trainingsschritt — Rust (`synop_autograd` + `synop_nn`)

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

### 6.3 Frontier-Blöcke in `synop-nn`, SNN, GNN & multimodale Domänen-Crates

#### Moderne Sequenz-, MoE- & Residual-Highway-Blöcke (`synop-nn`)
- **Kern & Attention**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention` (MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock` (mit `AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor`), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock` und `KvCache`.
- **Mixture-of-Experts**: `MoeLayer` und `UniversalMoeBlock` mit Unterstützung für `SharedExpertBranch`, `SwiGluExpertBank`, DeepSeek-artigem **`AuxLossFreeBiasState`** (balanciert Expertenlasten ohne verzerrenden Hilfsverlust auf den Gradienten) und `LatentBottleneckProjector`.
- **Manifold-Residual-Highways**: `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection` und **`ManifoldHyperConnection`** auf Basis von **`RaonHelmertRadialProjector`** (geschlossene doppelt-stochastische Birkhoff-Polytop-Projektion in O(1) ohne Sinkhorn-Iterationen) oder `SinkhornKnoppProjector`.
- **Frontier-Speicher & Spekulation**: **`EngramMemoryBlock`** (Multi-Head-N-Gramm-LUT-Speicher), **`HNetBlock`** (dynamisches Ragged-Chunking über `DynamicChunkRouter`) und spekulative Drafter (**`DSparkConfidenceDrafter`**, **`DFlashBlockDiffusionDrafter`**, **`MtpDepthHead` / `MtpModuleChain`**).

#### Spiking Neural Networks (SNN) Full-Stack (`synop-nn::snn`)
SynOP behandelt ereignisgesteuertes neuromorphes Rechnen als erstklassigen Bestandteil statt als nachträgliche Ergänzung:
- **Neuronendynamik**:
  - **`LifNeuron`** (Leaky Integrate-and-Fire) & **`PlifNeuron`** (lernbarer Membranzerfall `beta` pro Kanal).
  - **`AlifNeuron`** (adaptiver Feuerschwellenwert) & **`AelifNeuron` / `AelifSpikingBlock`** (adaptives exponentielles LIF mit fusioniertem CPU-/CUDA-`aelif_step`/`aelif_step_bwd`).
  - **`IzhikevichNeuron`** (biophysikalische 2-Variablen-Bursting-Dynamik).
- **Multiplikationsfreie Inferenz & lokale Plastizität**:
  - **`BitPackedSpikeLinear`**: Packt binäre Spikes in 64-Bit-`BitPackedWord`s (`StorageFormat::BitPacked1`) und führt rein additives `bitpacked_spike_matmul` aus — überspringt inaktive Bits via `ActiveBitIter` bei null Gleitkommamultiplikationen.
  - **`SpikformerBlock`**: Spike-getriebene Transformer-Attention ohne Softmax-Exponentiation.
  - **`EpropLinear`** (Online-Eligibility-Trace-Training in `O(1)` Speicher ohne Backprop-Through-Time) und **`StdpSynapse`** (biologisch lokale Spike-Timing-Dependent Plasticity).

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

#### Graph Neural Networks (GNN) & E(3)/SE(3)-Wissenschaftsschichten
- **Message-Passing-Zoo (`synop-nn::gnn`)**: **`GcnConv`**, **`GatV2Conv`**, **`GraphSageConv`**, **`GinConv`**, **`MpnnEdgeConv`**, **`RGcnConv`** (relationale Multi-Edge-Graphen), **`GlobalGraphPool`** und **`GraphTransformerGpsBlock`** auf CSR-gestützten `GraphBatch`es.
- **Äquivariante & spektrale PDE-Operatoren (`synop-nn::specialized`, `scientific`)**:
  - **`EquivariantTpLayer`**: Erstellt E(3)/SE(3)-rotations- und translationsäquivariante Tensorprodukte mittels `spherical_harmonics_l012` und `e3_cg_tp` (Clebsch-Gordan-Kontraktionen) für Molekulardynamik und Proteinfaltung.
  - **`Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`**: Komplexwertige Fourier Neural Operators (`C64`) für Navier-Stokes-Strömungen und Klima-PDEs.

#### Multimodale Domänen-Crates (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`** (`torchvision`- + `timm`-Äquivalent): `VisionTransforms` / `VisionPipeline` (Crop, Flip, Jitter, Normalize, Mixup/CutMix), `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, Swin-`window_partition_2d`/`window_reverse_2d` sowie `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork` und `DeformConv2d` (`DCNv2–v4`).
- **`synop-audio`** (`torchaudio`-Äquivalent): Reines Rust-DSP (`stft`/`istft`, Slaney-/HTK-`LogMelFrontend`, `MfccFrontend` + Δ/ΔΔ, `GriffinLimVocoder`, Kaiser-`SincResampler`, `MuLawCodec`, `SpecAugmentTransform`, `rnnt_loss_fwd_bwd`) plus neuronale Sprachblöcke (**`ConformerBlock`**, **`RnntTransducerModel`**, **`ResidualVectorQuantizer` (RVQ)** und **`FsqQuantizer` (FSQ)**).
- **`synop-3d`** (3D & Neural Rendering): Differenzierbares **3D Gaussian Splatting** (`GaussianSplat3dScene`, EWA-Splat-Projektion + Tile-Rasterizer Fwd/Bwd), **Instant-NGP**-Multiresolutions-**`HashGrid`**-NeRF (`InstantNgpNerfModel`, `nerf_volume_render_fwd`/`bwd`), **`PointNet2SetAbstraction`** (gestützt durch `ball_query` & `farthest_point_sampling`) sowie **`VoxelRulebook` / `SubmanifoldSparseConv3d`** für dünnbesetzte LiDAR-Wahrnehmung (sämtliche Raumkoordinaten sind unter `GATE-07` strikt auf FP32 fixiert).

---

## 7. Schnelle Verifikations-Checkliste (Fundament → Schicht 3)

Führen Sie diese CPU-isolierten Befehle immer dann aus, wenn Sie Kern-Dtypes, Kernel, Autograd oder Domänen-Crates ändern:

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

**Weiter**: Fahren Sie mit [04 — Modelle & Hochdurchsatz-Serving](04-models-and-serving.md) fort, um diese Schicht-3-Blöcke zu 31+ vollständigen Modellarchitekturen zusammenzusetzen und mit Continuous Batching, Paged-KV-Caches, Prefix-Radix-Bäumen und spekulativem Decoding auszuliefern.
