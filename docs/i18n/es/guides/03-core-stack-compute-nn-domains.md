# 03 — Pila central: HAL, cómputo, distribuido, JIT, Autograd, NN y dominios

Esta guía documenta desde **Foundation hasta la Capa 3** del workspace de SynOP: el núcleo en Rust puro para cálculo numérico, abstracción de hardware, compilación, redes neuronales e IA científica.

---

## 1. Foundation (`no_std`, cero crates externos)

### `synop-dtype`
- **33 `ScalarDType`**: `F64`, `F32`, `F16`, `BF16`, `F128`, `C64`, `C128`, `C256`, **9 formatos FP8** (`E4M3FN`, `E4M3FNUZ`, `E5M2`, `E5M2FNUZ`, `E4M3B11FNUZ`, `E8M0`, etc.), `FP4`/`MXFP4`/`NVFP4`, enteros con y sin signo (`I8`..`I64`, `U8`..`U64`), `Bool` y `BitPacked1` (impulsos de 1 bit para SNN).
- **26 esquemas de cuantización por bloques**: GGUF `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2`/`IQ3`/`IQ4`, `NF4`, `MXFP4`, `NVFP4`, escalas por bloques `FP8` y `QuantLayoutDescriptor` con verificación de alineación.
- **`PhiloxRng` basado en contadores** y **newtypes numéricos de dominio** (`FiniteF32`, `PositiveF32`, `LogProbF32`).

### `synop-opschema` y `synop-xtask`
- **63 operadores centrales** fijados en `.rodata` (`CORE_OP_TABLE`) sin asignaciones en el heap, banderas de bits fijas `OpFlags(u64)` y una política de seguridad numérica en 5 ejes.
- **`synop-xtask codegen`**: emite enlaces sincronizados del esquema de operadores para **6 lenguajes** (Rust, Python, TypeScript, C99/C++20, C#, Java, Kotlin) bajo `generated/`. La paridad puede comprobarse en cualquier momento con `cargo run -p synop-xtask -- codegen --check`.

---

## 2. Capa 0 — Abstracción de hardware y sistema operativo (`synop-hal`)

- **PAL multiplataforma de 13 filas (`synop-hal::pal`)**: aísla las diferencias entre Linux, Windows y macOS (memoria virtual, `mmap`, memoria JIT W^X, afinidad de hilos/NUMA, carga dinámica de bibliotecas, transferencia de identificadores IPC, `ForkGuard`) tras una única capa de abstracción de plataforma con cero `#[cfg(target_os)]` fuera de PAL.
- **Backend de CPU en paralelo**: grupo de hilos consciente de NUMA sin OpenMP, barreras libres de bloqueos, despacho SIMD (AVX2/AVX-512/NEON) y soporte de ejecución JIT W^X.
- **Perfiles de aceleradores**:
  - **NVIDIA CUDA (`SM70`..`SM121`)**: Volta/Ampere, Hopper `wgmma`, Blackwell Datacenter (`tcgen05` + TMEM), Blackwell Workstation (`SM120`) y captura de CUDA Graph con aislamiento de espacio virtual en pool privado.
  - **AMD ROCm**, **Apple Metal** (copia cero UMA en 4 niveles + Metallib AOT en 3 niveles), **Vulkan** (Timeline Semaphores), **Google TPU** (`PJRT`), **Edge NPU** y **dispositivos neuromórficos/personalizados Out-of-Tree (OOT)**.
- Un `HalEventToken` unificado de 24 bytes sincroniza la finalización entre aceleradores heterogéneos.

---

## 3. Capas 1 y 1.5 — Cómputo, distribuido y JIT de grafos

### `synop-compute`
- **Kernels de atención**: despacho de FlashAttention 1–4, FlashAttention de longitud variable, Paged Attention Split-K, Absorbed MLA Paged Attention, Block Diffusion Attention, Sparse MSA-2 Attention y Cascade LSE Merge.
- **GEMM cuantizado y de baja precisión**: kernels nativos de multiplicación matricial `FP8`, `NVFP4`, `MXFP4`, `NF4` y `Q4_0` junto con matmul en `f32`/`bf16`/`f16` y kernels unarios, binarios, de difusión y reducción (`sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`, `softmax`, `log_softmax`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `swiglu`, `geglu`).
- **Barridos temporales y secuenciales**: barrido secuencial fusionado (con checkpointing Binomial Revolve), `parallel_associative_scan` (Mamba SSD / Gated DeltaNet / RWKV-7 / TTT) y barrido DP en semianillo logarítmico.
- **Kernels científicos y de dominio**: FFT 1D/2D (`SpectralOps`), convolución deformable 2D (`DCNv2–v4`), kernels de neuronas de impulsos (`LIF`/`PLIF`/`ALIF`/`AELIF`/`Izhikevich`), `bitpacked_spike_matmul` de solo suma sobre `BitPacked1`, agregación dispersa para GNN, armónicos esféricos E(3)/SE(3) y productos tensoriales de Clebsch-Gordan (`e3_cg_tp`), así como renderizado volumétrico 3D y operaciones sobre nubes de puntos.

### `synop-dist`
- **`DeviceMesh` N-dimensional y `DTensor`**: especificaciones de particionado con paso u ortogonal (`Shard`, `Replicate`, `Partial`).
- **Estrategias de paralelismo**: FSDP2 / HSDP (ranuras de arena fijas, solapamiento de flujos en 3 carriles), paralelismo tensorial (TP), paralelismo de secuencia (SP), paralelismo de contexto (CP / `MagiSparse`) y paralelismo de pipeline (PP-1F1B).
- **Salud de colectivos**: búfer circular de registro de vuelo (flight recorder) y comprobaciones SWAR de NaN sobre las cargas útiles de operaciones colectivas.

### `synop-graph`
- **IR SSA y compilador de fusión**: fusión de operadores, eliminación de código muerto, planificación de memoria y almacenamiento en caché binario JIT por niveles / AOT (formato `SYNPAOT3`).

---

## 4. Capa 2 — Tensor independiente y E/S sin Pickle

### `synop-tensor`
- **Álgebra lineal por lotes**: Cholesky, SVD, descomposición espectral simétrica (`eigh`), resolución triangular y lineal (`solve`), exponencial matricial (`expm`) y ortogonalización de Newton-Schulz (base del optimizador `Muon`).
- **Tensores dispersos**: formatos `CSR`, `CSC`, `COO` y `BSR` con GEMM disperso-denso (`SpMM`) y producto matricial denso-denso muestreado (`SDDMM`).

### `synop-io`
- **Formatos de modelo sin Pickle**: lectores y escritores mapeados en memoria de **Safetensors** y **GGUF v3** con comprobaciones estrictas de límites y finitud — cero riesgo de ejecución arbitraria de código.
- **DataLoader paralelo**: pipeline de precarga libre de bloqueos (`BatchPrefetchIter`) con mezclado determinista por época y semántica de descarte libre de interbloqueos.

---

## 5. Capa 3 — Autograd, redes neuronales y dominios multimodales

### `synop-autograd`
- **4 modos de diferenciación**:
  1. **Cinta en modo inverso** (retropropagación estándar con checkpointing)
  2. **Números duales en modo directo / JVP** y **productos Hessiano-vector (HVP)**
  3. **Diferenciación de punto fijo mediante el Teorema de la Función Implícita (IFT)**
  4. **Adjunto de Neural ODE en tiempo continuo** y derivadas PINN de orden $k$

### `synop-nn`
- **12 optimizadores**: `SGD` (momento/Nesterov), `Adam`, `AdamW`, `Muon` (ortogonalización espectral de Newton-Schulz), `Lion`, `L-BFGS`, `Adagrad`, `Adadelta`, `RMSprop`, `RAdam`, `NAdam`, `Adafactor` — todos compatibles con `step_verified(VerifiedGrads<'_>)`.
- **Bloques modernos de secuencia y Transformer**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv1d/2d/3d`, `DeformConv2d`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention`, `LinearAttention`, `SsmBlock` (Mamba), `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `MoeLayer` / `UniversalMoeBlock` (con `AuxLossFreeBiasState`), `HyperConnection` / `ManifoldHyperConnection` (`mHC-Raon`), `EngramMemoryBlock`, `HNetBlock`, `ConditionedDiTBlock`, `KvCache`.
- **Generadores de borradores para decodificación especulativa**: `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead`, `MtpModuleChain`.
- **Pila completa de redes neuronales de impulsos (SNN)**: `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`, `AelifSpikingBlock`, `IzhikevichNeuron`, `SpikformerBlock`, `BitPackedSpikeLinear`, `EpropLinear`, `StdpSynapse`.
- **Redes neuronales de grafos (GNN) y capas equivariantes**: `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `EquivariantTpLayer`, `Fno2dBlock` (operador neuronal de Fourier).

### Crates de dominio (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`**: transformaciones de imagen, RoI Align, NMS, PatchEmbed, bloques de visión ViT/ConvNeXt/UNet/DiT y atención deformable multiescala.
- **`synop-audio`**: `STFT` / `iSTFT`, `LogMelSpectrogram`, `MFCC`, `Conformer`, pérdida transductora `RNN-T`, cuantización vectorial residual (`RVQ`), cuantización escalar finita (`FSQ`) y frontends Whisper/Codec-LM.
- **`synop-3d`**: rasterizador por mosaicos de 3D Gaussian Splatting (`3DGS`), NeRF con `HashGrid` multirresolución Instant-NGP, `PointNet++`, Ball Query, muestreo del punto más lejano (`FPS`) y convoluciones dispersas 3D subvariedad con `VoxelRulebook`.
