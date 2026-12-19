# 03 — Pila central: HAL, cómputo, distribuido, JIT, Autograd, NN y dominios

Este manual te guía de abajo hacia arriba desde **Base hasta la Capa 3** del workspace de SynOP: el núcleo en Rust puro para matemática numérica, hardware, compilación, redes neuronales e IA científica. Cada crate desde `synop-dtype` hasta `synop-3d` compila con **cero dependencias externas en tiempo de ejecución** e impone `#![forbid(unsafe_code)]` en todas partes por encima de la frontera de hardware.

---

## 1. Por qué una pila en capas estrictamente acíclica

La mayoría de los frameworks de ML acaban convertidos en un grafo de dependencias enmarañado donde los optimizadores importan ganchos distribuidos, los modelos llaman directamente a APIs CUDA en bruto y la serialización arrastra pickle de Python. SynOP impone un **grafo acíclico dirigido (DAG) estricto** en seis niveles ascendentes:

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

Tres invariantes de ingeniería producen beneficios inmediatos a partir de esta regla:

1. **Cero recompilaciones circulares y CI veloz**: Modificar un bloque Transformer en `synop-nn` nunca recompila `synop-hal` ni `synop-compute`.
2. **Portabilidad embebida y `#![no_std]`**: `synop-dtype` y `synop-opschema` se ejecutan en microcontroladores bare-metal, WebAssembly y motores de videojuegos sin asignador de heap ni `libm`.
3. **Fronteras de seguridad en tiempo de compilación**: El código `unsafe` de hardware queda en cuarentena dentro de `synop-hal` y puentes de lanzamiento de kernels de bajo nivel, mientras que los tipos numéricos, las cintas de autograd, los optimizadores y las capas son 100% Rust seguro.

---

## 2. Base (`synop-dtype` y `synop-opschema`)

### 2.1 `synop-dtype`: 33 `ScalarDType` y `StorageFormat`

`synop-dtype` separa la **representación lógica de los elementos** del **empaquetado físico del búfer**. Cada tensor lleva un enum `StorageFormat` de 8 bytes (`Dense(ScalarDType)`, `BlockQuantized(QuantScheme)`, `PackedSubByte(CompactFloatSpec)`, `BitPacked1`, `CustomFloat` o `CustomQuant(CustomQuantId)` para formatos fuera del árbol en `0x8000..=0xFFFF`).

#### Los 33 `ScalarDType` direccionables por byte (enum de 1 byte con nicho `NonZero`)

| Grupo | Variantes concretas | Ancho en bytes | Caso de uso principal |
| :--- | :--- | :---: | :--- |
| **Flotantes estándar y extendidos** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | `BF16` para activaciones/pesos de LLM; `F32` para pesos maestros, acumulaciones y coordenadas 3D (`GATE-07`); `F64`/`F128` para EDOs rígidas y EDPs científicas. |
| **Números complejos** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | Convoluciones espectrales (`SpectralConv1d`/`2d`), frontends de audio FFT/STFT y operadores neuronales de Fourier (`Fno2dBlock`). |
| **9× formatos FP8** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Tensor Cores FP8 de Hopper/Blackwell/MI300, escalado delayed-amax y exponentes de bloque OCP Microscaling. |
| **Booleanos y enteros** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | Máscaras, IDs de tokens, índices dispersos CSR/COO, contadores Philox y cargas cuantizadas. |
| **Enteros cuantizados afines** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | Inferencia clásica INT8 por tensor/por canal y acumulación intermedia en INT32. |
| **Sub-byte y empaquetados** *(mediante `StorageFormat`)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1` | 0.5B / 1 bit | Pesos Blackwell NVFP4/MXFP4 (2 elem/byte) y trenes de disparos SNN `BitPackedWord` empaquetados en palabras de 64 bits (8 bytes por 64 disparos). |

#### Elegir el formato FP8 adecuado en la práctica

- **`F8E4M3FN`** (4 bits de exponente, 3 bits de mantisa, máx `448.0`, sin Inf): **Opción predeterminada para activaciones y pesos en forward** en NVIDIA Hopper/Blackwell; una mayor precisión de mantisa preserva la perplejidad del modelo.
- **`F8E5M2`** (5 bits de exponente, 2 bits de mantisa, máx `57344.0`, Inf/NaN IEEE): **Opción predeterminada para gradientes en backward** (`dY`, `dX`), donde el rango dinámico abarca muchos órdenes de magnitud y el subdesbordamiento (underflow) perjudica la convergencia más que 1 bit de mantisa.
- **`F8E8M0FNU`** (8 bits de exponente sin signo, 0 bits de mantisa, escala pura potencia de dos `2^(e-127)`): **Exponente compartido por bloque** para OCP Microscaling (`MXFP4`, `MXFP6`, `MXFP8`); multiplicar por `E8M0` se reduce en hardware a una suma de exponentes por desplazamiento.
- **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`**: Variantes sin cero negativo requeridas por las unidades FP8 de AMD CDNA3 (MI300) y Graphcore/Gaudi (`Fp8Codec` incluye comprobaciones NaN SWAR sin ramas de 8 carriles para los 9 formatos).

#### Los 26 esquemas de cuantización por bloques (`QuantScheme`) y cálculo de memoria

SynOP incluye **26 `QuantScheme` de primera clase** organizados en tres familias, cada uno respaldado por un `QuantBlockSpec` en tiempo de compilación y un `BlockAlignmentGuard` (de modo que las porciones desalineadas fallan rápidamente en lugar de leer más allá de los límites del bloque):

| Familia | Esquemas (`QuantScheme`) | Geometría del bloque (`elems → bytes`) | Bits efectivos/peso | RAM para 7B parám. | RAM para 70B parám. |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF en línea** (13) | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18B (escala `F16`)<br>`Q4_K`: 256 → 144B (`F16`+6b)<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B (escala `F16`) | `Q4_0`: 4.50 bpw<br>`Q4_K`: 4.50 bpw<br>`Q6_K`: 6.56 bpw<br>`Q8_0`: 8.50 bpw | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX y NVFP4** (6) | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + escala tensor `F32` | `MXFP4`: 4.25 bpw<br>`NVFP4`: 4.50 bpw<br>`MXFP6`: 6.25 bpw | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **Solo pesos y ternarios** (7) | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32B (escala 2 niveles)<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B (ternario) | `NF4`: ~4.13 bpw<br>`AWQ/GPTQ`: ~4.25 bpw<br>`BitNet158`: ~2.25 bpw | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |

> **Fórmula**: `Total Bytes = (NumParams / block_elements) * (data_block_bytes + per_block_scale_bytes)`. Invocar `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)` realiza el cálculo de tamaño verificado contra desbordamiento y alineación sin coste en tiempo de ejecución.

`synop-dtype` también proporciona **`PhiloxRng` / `Philox4x32`** determinista basado en contadores (flujos idénticos entre hilos de CPU y warps de GPU) y newtypes de dominio sin coste (**`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`**) que rechazan `NaN`/`Inf` en las fronteras de la API.

### 2.2 `synop-opschema` y generación de código SSOT en 6 lenguajes

`synop-opschema` fija los **63 operadores centrales** a lo largo de 14 dominios con bandas hexadecimales dentro de una tabla `.rodata` alineada a líneas de caché de 64 bytes (`CORE_OP_TABLE`) más una tabla de búsqueda O(1) de 7 KiB (`CORE_OP_SLOTS`) con **cero asignaciones en el heap y cero coste de arranque en `.init_array`**. Cada `OpDescriptor` declara:
- **`OpFlags(u64)`** de bits fijos (`PURE`, `POINTWISE`, `FP32_COORD_REQUIRED`, etc.), verificados en tiempo de compilación para garantizar cero bits desconocidos.
- **`FiveAxisNumericPolicy`** (dtype de acumulación, postura de precisión, modo de subnormales, preferencia de backend SDPA y fijación de coordenadas en FP32).
- Inferencia de forma/dtype/disposición respaldada en pila **`infer_meta_fn`** usando `SymDim` seguro frente a ARM64 TBI/MTE.

Dado que `CORE_OP_TABLE` es la Fuente Única de Verdad (SSOT), **`synop-xtask codegen`** genera tablas de operadores, opcodes y máscaras de bits de banderas sincronizados para **6 lenguajes** (Rust, Python, TypeScript, C99/C++20, C#, Java/Kotlin) bajo `generated/`. Verifica cero deriva antes de cada PR:

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

---

## 3. Capa 0 — Abstracción de hardware y SO (`synop-hal`)

`synop-hal` convierte cada CPU, GPU, TPU y acelerador personalizado en una superficie de traits uniforme (`HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel`) con **cero enlazado en tiempo de compilación contra SDKs de fabricantes**: todos los controladores (`libcuda.so`, `libamdhip64.so`, `libtpu.so`, Metal, Vulkan) se sondean dinámicamente en tiempo de ejecución mediante `DynamicLib`.

### 3.1 La PAL del SO multiplataforma de 13 filas (`synop-hal::pal`)

SynOP aplica un cortafuegos estricto: **no existe ningún atributo `#[cfg(target_os)]` fuera de `synop-hal::pal`**. Cada diferencia de sistema operativo entre Linux, Windows y macOS se concentra en una capa de abstracción de plataforma de 13 filas (`OsPal`) para que las capas superiores permanezcan 100% independientes del SO:

| Fila PAL | Abstracción | Garantías en Linux / macOS / Windows |
| :--- | :--- | :--- |
| **1–2. Memoria virtual y `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | Reserva/compromiso alineado a página y mapeo de archivos de solo lectura sin copias para pesos Safetensors/GGUF. |
| **3. Páginas grandes / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | Recomienda páginas grandes transparentes (`MADV_HUGEPAGE` / páginas grandes) para reducir fallos de TLB en búferes de varios GB. |
| **4. Páginas JIT W^X** | `WxCodeBuffer` | Asigna `RW`, escribe código máquina, vacía la caché de instrucciones y luego cambia a `RX`; nunca es escribible y ejecutable simultáneamente (exigido por macOS Apple Silicon y Linux endurecido). |
| **5. Afinidad de hilos y NUMA** | `NumaNodeId`, `NumaSlabAllocator` | Fija hilos worker y slabs a sockets NUMA locales para evitar bloqueos entre sockets QPI/UPI. |
| **6. Cargador dinámico de controladores** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | `dlopen`/`LoadLibraryW` en tiempo de ejecución con rutas de búsqueda saneadas; cero enlazado CUDA/ROCm/TPU en compilación. |
| **7. Resolución de símbolos** | `SymbolResolver`, `RawSymbolPtr` | Carga de vtables con seguridad de tipos para `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64` y `libtpu`. |
| **8. Seguridad ante `fork`** | `ForkEpochStamp` (`ForkGuard`) | Registra el PID del proceso + generación de fork; detecta `fork()` POSIX para que los procesos hijos fallen rápido en lugar de corromper contextos GPU o mutex heredados. |
| **9. Relojes monotónicos** | `monotonic_now_ns` | Reloj monotónico multiplataforma en nanosegundos para seguimiento de SLA y perfilado. |
| **10. Transferencia de handles IPC** | Primitivas IPC de `OsPal` | Transfiere handles de memoria CUDA/Vulkan/SHM entre procesos worker para servicio desagregado y colectivas multi-GPU. |
| **11. Seguridad de rutas** | `PathNormalizer` | Rechaza recorridos `..`, escapes de enlaces simbólicos y sobrescrituras absolutas (cortafuegos ZIP-slip para checkpoints fragmentados). |
| **12–13. Sondas de hardware y entorno** | `IsaCapabilityProbe`, guardas de entorno de `OsPal` | Detección segura de características mediante CPUID / sysctl e inspección de variables de entorno segura entre hilos. |

### 3.2 Backend paralelo en CPU (cero OpenMP)

En lugar de enlazar `libgomp` o `libiomp5` (que notoriamente provocan interbloqueos tras `fork()` o conflictos con wheels de Python), `synop-hal::cpu` implementa:
- **`CpuWorkStealingPool`**: Pool de hilos persistente sin bloqueos con colas Chase-Lev `WorkStealingDeque` y cero dependencia de runtime OpenMP.
- **`IsaCapabilityProbe` y `SimdKernelVTable`**: Detección de características de CPU en tiempo de ejecución que despacha microkernels explícitos **AVX2+FMA+F16C**, **AVX-512**, **ARM NEON** o **Scalar**, además de **BLIS 6×16 `blis_gemm_f32`** multinúcleo y GEMV cuantizado.
- **`DenormalGuard`**: Guarda RAII MXCSR FTZ/DAZ que previene ralentizaciones de 100× por flotantes subnormales durante entrenamientos largos.
- **`NumaSlabAllocator`**: Asignador slab fijado a NUMA con promoción a páginas grandes transparentes por encima de `THP_THRESHOLD_BYTES`.

### 3.3 Perfiles de aceleradores y `HalEventToken` unificado de 24 bytes

| Backend | Cobertura de hardware | Capacidades clave en `synop-hal::accel` |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta, Ampere, Ada, Hopper, Blackwell DC `SM100`, Blackwell Workstation `SM120`) | `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft` en tiempo de ejecución; perfiles Hopper **`wgmma`** y Blackwell **`tcgen05` + TMEM** (`GpuArchProfile`); **`CudaGraphService`** con aislamiento VA de pool privado (impide aliasing del asignador durante la captura); memoria virtual **`CudaVmmService`** y particionamiento SM **`CudaGreenContextCarveout`**. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | `libamdhip64` dinámico + compilación JIT `libhiprtc` (`HiprtcCompiler`), soporte nativo FP8 FNUZ. |
| **Apple Metal** | Apple Silicon M1/M2/M3/M4 | Búferes compartidos host/GPU **UMA sin copias de 4 niveles**, caché Metallib AOT de 3 niveles, sincronización `MTLSharedEvent`. |
| **Vulkan 1.3 Compute** | GPUs de escritorio multifabricante, Android y embebidas | Shaders de cómputo SPIR-V, búferes de almacenamiento, **`VkFence` y semáforos de línea de tiempo (Timeline Semaphores)** para colas asíncronas de grano fino. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | API C directa de OpenXLA **PJRT** (`libtpu.so` / `PJRT_PLUGIN_PATH`): compila y ejecuta búferes `PjrtProgram` de forma nativa. |
| **Edge NPU y OOT** | NPUs personalizadas, chips neuromórficos | **`HalDeviceRegistry`** abierto (`DeviceKind::OOT_BASE`) permite a fabricantes externos registrar dispositivos sin modificar el núcleo de SynOP. |

La sincronización entre dispositivos utiliza **`HalEventToken`**, un POD exacto de **24 bytes sin relleno** que transporta `(device, stream_id, stream_gen, event_id, flags)` para que un stream CUDA, una cola Metal y un worker de CPU transfieran la propiedad de búferes de forma segura sin mutexes.

---

## 4. Capa 1 y Capa 1.5 — Cómputo, distribuido y grafo JIT

### 4.1 `synop-compute`: Atención, GEMM cuantizado y escaneos temporales

`ComputeContext` agrupa un `ExecutionStream`, un **`CachingAllocator`** independiente del dispositivo basado en potencias de dos (que devuelve `PooledBuffer` RAII), handles cacheados de `CudaBlasService` y una caché de kernels NVRTC.

#### Catálogo de kernels de atención

| Punto de entrada del kernel | Ideal para | Mecánica |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | Entrenamiento y prefill estándar | Selecciona automáticamente FA1/FA2 en mosaicos, FA3 Hopper `wgmma` (`flash_attn_fa3_hopper_wgmma_bf16`) o FA4 Blackwell `tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) mediante `resolve_flash_attention_version`. |
| `flash_attn_varlen` | Lotes irregulares empaquetados | Atención de longitud variable sin relleno mediante desplazamientos acumulativos `cu_seqlens`. |
| `paged_attention_splitk` | Decodificación de contexto largo | Divide secuencias KV largas entre bloques de hilos sobre páginas físicas no contiguas, eliminando la fragmentación del KV. |
| `absorbed_mla_paged_attention` | MLA de DeepSeek V2/V3/V4 | Absorbe `W_UK`/`W_UV` en las proyecciones Q/O y atiende directamente sobre páginas latentes comprimidas `c_KV` (4–16× menos memoria KV). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | Admite máscaras de prefijo causal + bloque bidireccional (`BlockDiffMaskTag`) en una sola pasada. |
| `msa2_shared_kv_sparse_attn_fwd` | Contexto disperso ultralargo | Selección de bloques top-k en dos etapas (`msa2_exp_free_block_score_topk`) sobre páginas KV comprimidas compartidas. |
| `cascade_merge_lse` | Caché de prefijos y Ring CP | Fusión exacta log-sum-exp (`LSE`) de salidas de atención entre prefijo compartido + sufijo único o fragmentos distribuidos. |

#### GEMM cuantizado y primitivas centrales
- Rutas nativas de Tensor Core: `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul` (los 26 `QuantScheme`) y `quantized_linear_q4_0`.
- Suite completa de operaciones elemento a elemento, broadcast, normas y activaciones: `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.

#### Escaneos temporales y de secuencias
1. **Escaneo secuencial fusionado (`ssm_scan` / `ssm_scan_bwd`)**: Admite checkpointing de activaciones Binomial Revolve (memoria `O(log T)` para secuencias ultralargas).
2. **`parallel_associative_scan` eficiente en trabajo**: Impulsa modelos de secuencia en tiempo lineal: **Mamba-2 SSD**, **Gated DeltaNet**, **RWKV-7**, `linear_attention_recurrence` y **`ttt_linear_inner_step`** de entrenamiento en tiempo de prueba.
3. **`log_semiring_dp_scan`**: Programación dinámica numéricamente estable en espacio logarítmico para pérdidas de alineamiento CTC, RNN-T y CRF.

### 4.2 `synop-dist`: `DeviceMesh`, `DTensor` y paralelismo N-D componible

`synop-dist` carga `libnccl.so.2` dinámicamente en tiempo de ejecución (`NcclCollectiveBackend`, junto con un `InProcessCollectiveBackend` para pruebas deterministas en un solo host) y expone **`DeviceMesh` N-D** al estilo PyTorch 2.x (`init_device_mesh`, `submesh`, `flatten`) y **`DTensor`** (`Placement::Shard(dim)`, `Placement::Replicate`, `Placement::Partial`).

#### ¿Qué estrategia de paralelismo debo usar?

| Estrategia | Primitiva de SynOP | ¿Qué fragmenta? | Patrón de comunicación | Cuándo elegirla |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | Pesos, gradientes y estados del optimizador entre todas las GPUs | AllGather (fwd) + ReduceScatter (bwd), solapado en 3 carriles | Punto de partida predeterminado para modelos de 7B–70B en 1–8 nodos cuando cada capa cabe en 1 GPU. |
| **HSDP (2D)** | `fully_shard` sobre malla 2D `("replicate", "shard")` | Fragmenta intra-nodo, replica inter-nodo | AllGather/RS rápido por NVLink + AllReduce periódico inter-nodo | Clústeres multinodo donde InfiniBand/Ethernet entre nodos es más lento que NVLink interno. |
| **Tensor Parallel (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | Dimensión oculta de cada multiplicación matricial | 2× AllReduce por capa Transformer (alto ancho de banda) | Cuando una sola capa o caché KV supera 1 GPU, o el servicio de baja latencia requiere dividir el decode entre GPUs NVLink. |
| **Sequence Parallel (SP)** | Compuesto con TP en norma/dropout | Dimensión de secuencia fuera de las matmuls TP | Reemplaza AllReduce de TP por ReduceScatter + AllGather | Combínalo siempre con TP durante el entrenamiento para eliminar la memoria de activación replicada. |
| **Context Parallel (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | Dimensión de secuencia a lo largo de la atención | Ring KV P2P o AllToAll cabeza-a-secuencia (o fragmentos dispersos recortados) | Entrenamiento de contexto largo (`32k–1M+` tokens) donde las activaciones explotan incluso con FlashAttention. |
| **Expert Parallel (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | Expertos MoE entre rangos | Despacho/combinación AllToAll de tokens | Modelos MoE dispersos (DeepSeek V3/V4, Mixtral, Qwen3-MoE) con 64–256 expertos. |
| **Pipeline Parallel (PP)** | `PipelineSchedule1F1B` | Capas (etapas) entre nodos | Envío/recepción punto a punto de activaciones/gradientes | Modelos de 100B+ que abarcan muchos nodos con bajo ancho de banda entre nodos; combínalo con microlotes para reducir la burbuja. |

Todas las operaciones colectivas incorporan un **búfer circular grabador de vuelo (flight recorder)** (para análisis forense instantáneo de bloqueos) y **comprobaciones NaN SWAR** en las cargas útiles para que un rango corrupto nunca envenene silenciosamente un all-reduce.

#### Ejemplo rápido de fragmentación `DeviceMesh` + `DTensor` (Python)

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

### 4.3 `synop-graph`: IR SSA, fusión y caché binaria `SYNPAOT3`

`synop-graph` convierte trazas dinámicas (`GraphTracer`) en un **IR SSA (`IrGraph`)** asignado en arena y ejecuta un pipeline de optimización determinista de 4 etapas:

1. **Limpieza (`dce_pass` y `cse_pass` por época)**: Elimina nodos muertos y deduplica subexpresiones puras sin fusionar jamás a través de épocas de checkpointing de activaciones.
2. **Fusión de operadores (`fusion_pass` y `general_fusion_pass`)**: Colapsa cadenas limitadas por ancho de banda de memoria (`FusedAddRmsNorm`, `FusedBiasAct` y DAGs generales de micro-operaciones `FusedRegionIr`) en un único lanzamiento de kernel, manteniendo las activaciones intermedias en registros/SRAM.
3. **Planificación estática de memoria (`MemoryPlanner` + `PointsToAliasDb`)**: Asigna cada `ValueId` SSA a un `StorageLoc::Slot(i)` físico reciclado mediante asignación best-fit de barrido lineal, y luego demuestra **cero riesgos de solapamiento WAW/WAR** (`PointsToAliasDb::verify_hazard_free()`).
4. **Ejecución por niveles y caché `SYNPAOT3` (`TieredJitEngine`)**:
   - **Nivel 0 / Nivel 1**: Ejecución eager interpretada y reproducción SSA trazada con guardas de forma/dtype/dispositivo `GuardKey7Layer` (`SymbolicGuardCache`).
   - **Nivel 2 (JIT compilado)**: Emite kernels CUDA NVRTC fusionados + captura/reproducción de `CudaGraphService` (`GraphExecutor`), o código máquina nativo JIT W^X AVX2 x86_64 (`emit_x86_64_avx2_kernel`).
   - **Nivel 3 (`JitTier::Tier3AotFrozen`)**: Exporta y carga paquetes binarios autoverificables **`SYNPAOT3`** (firma mágica `SYNPAOT3` + suma de comprobación + `IrGraph` serializado + artefactos destino precompilados) para que los procesos de producción arranquen con **cero latencia de calentamiento JIT**.

---

## 5. Capa 2 — Matemática tensorial independiente y E/S sin pickle

### 5.1 `synop-tensor`: Álgebra lineal por lotes y formatos dispersos

`synop-tensor` se sitúa limpiamente debajo de autograd y NN para que los solucionadores científicos y pipelines de datos puedan emplear álgebra lineal densa/dispersa sin arrastrar código de entrenamiento:
- **BLAS denso y Einsum**: `einsum` (`EinsumSpec`), `scaled_mm` FP8/MX y `grouped_mm` para MoE.
- **Álgebra lineal por lotes** (`ExactDecompositionEngine`, `KrylovIterativeSolver`, `RandomizedSpectralEngine` en CPU y `cuSOLVER`): **Cholesky**, **SVD**, **`eigh`** simétrica, **LU / QR / `solve` triangular**, exponencial matricial (**`expm`**) y **ortogonalización Newton-Schulz de 5 pasos** (`muon_newton_schulz_5` que respalda al optimizador `Muon`).

#### Guía de selección de formatos dispersos

| Formato | Estructura | Mejor carga de trabajo | Operaciones clave |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | SpMV/SpMM por filas, paso de mensajes en GNN, consultas en línea de subgrafos | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU y GPU) |
| **CSC** | `CscMatrix` | Resoluciones dispersas por columnas y vistas transpuestas de grafos CSR | Recolección por columnas, factores LU/Cholesky dispersos |
| **COO** | `CooMatrix` | Construcción incremental de grafos e ingestión de listas de aristas | Ordenación/coalescencia rápida a CSR/CSC, `SDDMM` |
| **BSR** | `BsrMatrix` | Atención dispersa por bloques y poda estructurada 2:4 / 16×16 en Tensor Cores | `SpMM` y `SDDMM` en mosaicos de bloques |

`synop-tensor::sparse_spatial` también entrega primitivas de indexación espacial (**`knn_search`**, **`ball_query`**, **`radius_search`**, **`farthest_point_sampling`**) usadas directamente por `synop-3d` y GNNs geométricas.

### 5.2 `synop-io`: Checkpoints sin pickle y DataLoader libre de interbloqueos

**Por qué pickle está estrictamente prohibido**: Los archivos `.pt`/`.pth` de PyTorch ejecutan bytecode arbitrario de Python mediante `pickle.loads()` durante la deserialización, lo que representa un vector crítico de RCE en la cadena de suministro y resulta inviable para runtimes en Rust/C++/móvil. `synop-io` soporta **únicamente formatos binarios puros con cabecera verificada** respaldados por **`MmapFile`** sin copias:
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`): Análisis de cabecera con comprobación de límites, validación exacta de desplazamientos en bytes y comprobaciones opcionales de finitud.
- **GGUF v3** (`GgufFile`, `GgufWriter`): Lector/escritor nativo compatible con `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` e `IQ2_XXS` directamente desde mmap sin copias intermedias de descuantización.
- **DataLoader libre de interbloqueos (`ParallelDataLoader` / `BatchPrefetchIter`)**: Barajado determinista por época (`SamplerKind`), cola de precarga acotada sin bloqueos y semántica de liberación limpia que nunca bloquea los hilos worker al salir anticipadamente del bucle o pulsar `Ctrl-C`.

---

## 6. Capa 3 — Autograd, optimizadores, bloques neuronales y dominios científicos

### 6.1 `synop-autograd`: Elección entre los 4 modos de diferenciación

| Modo | Punto de entrada API | Perfil de coste | Cuándo elegirlo |
| :--- | :--- | :--- | :--- |
| **1. Cinta en modo inverso** | `Tape`, `TrackedTensor`, `GradStore` | Pase backward `O(1)` para pérdida escalar respecto a `N` parám. | Aprendizaje profundo estándar (`N ≫ 1` entradas, 1 pérdida escalar); combínalo con checkpointing de activaciones de `synop-graph` en redes profundas. |
| **2. Dual en modo directo / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | `O(1)` por dirección de entrada; `H·v` de segundo orden exacto sin formar el hessiano `N×N` | Pocas entradas / muchas salidas, productos hessiano-vector exactos para Newton-CG o gradientes naturales, y derivadas direccionales de orden `k`. |
| **3. Teorema de la función implícita (IFT)** | `ImplicitIftSolver` | Memoria `O(1)` independiente de las iteraciones del solucionador forward | Modelos de equilibrio profundo (DEQ), capas diferenciables convexas/QP y solucionadores físicos de punto fijo (`f(x*, θ) = 0`). |
| **4. Adjunto Neural ODE en tiempo continuo** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | Memoria `O(1)` sobre tiempo continuo `[t0, t1]` | Flujos normalizadores continuos, trayectorias de flow-matching, series temporales irregulares y redes neuronales informadas por física (PINNs). |

### 6.2 Los 12 optimizadores integrados (con seguridad `VerifiedGrads`)

Cada optimizador implementa `Optimizer` y soporta **`step_verified(VerifiedGrads<'_>)`**, que rechaza corromper los parámetros si cualquier gradiente contiene `NaN` o `Inf` (complementado por `GradScaler`, `GradAccumulator`, `clip_grad_norm_` y 9 planificadores de LR incluidos `CosineWarmupScheduler` y `OneCycleLR`).

| Optimizador | Memoria / parám. | Mecanismo clave | Mejor uso |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (momento) | Momento heavy-ball / Nesterov | CNNs de visión (ResNet/ConvNeXt), líneas base de políticas RL, generalización aguda. |
| **`Adam`** | 2× (`m`, `v`) | Momentos adaptativos 1.º y 2.º (L2 acoplado) | Modelos pequeños, prototipado rápido, críticos RL. |
| **`AdamW`** | 2× (`m`, `v`) | Decaimiento de pesos desacoplado | **Opción predeterminada universal** para Transformers, embeddings, sesgos y normas. |
| **`Muon`** | 1× (momento) | Ortogonalización espectral Newton-Schulz de 5 pasos (`muon_newton_schulz_5`) | **Matrices de pesos ocultos 2D** en preentrenamiento LLM/ViT (convergencia más rápida y menor memoria que AdamW; combínalo con AdamW en normas/embeddings 1D). |
| **`Lion`** | 1× (`m`) | Actualización de momento basada en signo | Entrenamiento de visión/difusión con lotes grandes; reduce a la mitad la RAM del estado del optimizador. |
| **`Lbfgs`** | historial `2m` | Curvatura cuasi-Newton de memoria limitada | PINNs, capas físicas implícitas, ajuste científico con pocos parámetros. |
| **`Adafactor`** | factorizado `O(√N)` | Segundos momentos factorizados por fila/columna | Ajuste fino de LLMs bajo restricciones extremas de memoria en una sola GPU. |
| **`RMSprop`** | 1× (`v`) | Media móvil exponencial de gradientes al cuadrado | RNNs, cabezas de valor en RL en línea no estacionario. |
| **`Adagrad`** | 1× (`v`) | Escalado acumulativo de gradientes al cuadrado | Embeddings dispersos y tablas de recomendación. |
| **`Adadelta`** | 2× | Actualizaciones de ventana móvil consistentes en unidades | Modelos secuenciales heredados sin tasa de aprendizaje manual. |
| **`RAdam`** | 2× (`m`, `v`) | Pasos iniciales con varianza rectificada | Ejecuciones de Transformers sin warmup donde ajustar el planificador es costoso. |
| **`NAdam`** | 2× (`m`, `v`) | Anticipación de Nesterov combinada con Adam | Convergencia más rápida en tareas tabulares o de PLN suaves. |

#### Paso de entrenamiento concreto — Python (`synop.autograd` + `synop.nn`)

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

#### Paso de entrenamiento concreto — Rust (`synop_autograd` + `synop_nn`)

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

### 6.3 Bloques de frontera en `synop-nn`, SNN, GNN y crates de dominio multimodal

#### Bloques modernos de secuencia, MoE y autopistas residuales (`synop-nn`)
- **Núcleo y atención**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention` (MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock` (con `AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor`), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock` y `KvCache`.
- **Mixture-of-Experts**: `MoeLayer` y `UniversalMoeBlock` con soporte para `SharedExpertBranch`, `SwiGluExpertBank`, **`AuxLossFreeBiasState`** al estilo DeepSeek (equilibra las cargas de expertos sin una pérdida auxiliar que distorsione los gradientes) y `LatentBottleneckProjector`.
- **Autopistas residuales en variedades (Manifold Residual Highways)**: `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection` y **`ManifoldHyperConnection`** respaldada por **`RaonHelmertRadialProjector`** (proyección cerrada sobre el politopo doblemente estocástico de Birkhoff en O(1) sin iteraciones Sinkhorn) o `SinkhornKnoppProjector`.
- **Memoria de frontera y especulación**: **`EngramMemoryBlock`** (memoria LUT N-gram multicabeza), **`HNetBlock`** (fragmentación irregular dinámica mediante `DynamicChunkRouter`) y borradores especulativos (**`DSparkConfidenceDrafter`**, **`DFlashBlockDiffusionDrafter`**, **`MtpDepthHead` / `MtpModuleChain`**).

#### Pila completa de redes neuronales de impulsos (SNN) (`synop-nn::snn`)
SynOP trata la computación neuromórfica dirigida por eventos como un ciudadano de primera clase y no como un añadido secundario:
- **Dinámica neuronal**:
  - **`LifNeuron`** (Leaky Integrate-and-Fire) y **`PlifNeuron`** (decaimiento de membrana `beta` entrenable por canal).
  - **`AlifNeuron`** (umbral de disparo adaptativo) y **`AelifNeuron` / `AelifSpikingBlock`** (LIF exponencial adaptativo con `aelif_step`/`aelif_step_bwd` fusionados en CPU/CUDA).
  - **`IzhikevichNeuron`** (dinámica biofísica de ráfagas de 2 variables).
- **Inferencia sin multiplicaciones y plasticidad local**:
  - **`BitPackedSpikeLinear`**: Empaqueta disparos binarios en palabras de 64 bits `BitPackedWord` (`StorageFormat::BitPacked1`) y ejecuta `bitpacked_spike_matmul` basado solo en sumas, omitiendo bits inactivos mediante `ActiveBitIter` con cero multiplicaciones en punto flotante.
  - **`SpikformerBlock`**: Atención Transformer dirigida por impulsos sin exponenciación softmax.
  - **`EpropLinear`** (entrenamiento en línea mediante trazas de elegibilidad en memoria `O(1)` sin Backprop-Through-Time) y **`StdpSynapse`** (plasticidad biológicamente local dependiente del tiempo de disparo, STDP).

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

#### Redes neuronales de grafos (GNN) y capas científicas E(3)/SE(3)
- **Zoológico de paso de mensajes (`synop-nn::gnn`)**: **`GcnConv`**, **`GatV2Conv`**, **`GraphSageConv`**, **`GinConv`**, **`MpnnEdgeConv`**, **`RGcnConv`** (grafos relacionales multiarista), **`GlobalGraphPool`** y **`GraphTransformerGpsBlock`** operando sobre `GraphBatch` respaldados por CSR.
- **Operadores equivariantes y espectrales de EDP (`synop-nn::specialized`, `scientific`)**:
  - **`EquivariantTpLayer`**: Construye productos tensoriales equivariantes a rotaciones y traslaciones E(3)/SE(3) usando `spherical_harmonics_l012` y `e3_cg_tp` (contracciones de Clebsch-Gordan) para dinámica molecular y plegamiento de proteínas.
  - **`Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`**: Operadores neuronales de Fourier en valores complejos (`C64`) para flujo de fluidos Navier-Stokes y EDPs climáticas.

#### Crates de dominio multimodal (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`** (equivalente a `torchvision` + `timm`): `VisionTransforms` / `VisionPipeline` (recorte, volteo, jitter, normalización, Mixup/CutMix), `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, `window_partition_2d`/`window_reverse_2d` de Swin, más `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork` y `DeformConv2d` (`DCNv2–v4`).
- **`synop-audio`** (equivalente a `torchaudio`): DSP en Rust puro (`stft`/`istft`, `LogMelFrontend` Slaney/HTK, `MfccFrontend` + Δ/ΔΔ, `GriffinLimVocoder`, `SincResampler` Kaiser, `MuLawCodec`, `SpecAugmentTransform`, `rnnt_loss_fwd_bwd`) más bloques neuronales de voz (**`ConformerBlock`**, **`RnntTransducerModel`**, **`ResidualVectorQuantizer` (RVQ)** y **`FsqQuantizer` (FSQ)**).
- **`synop-3d`** (3D y renderizado neuronal): **3D Gaussian Splatting** diferenciable (`GaussianSplat3dScene`, proyección EWA de splats + rasterizador por mosaicos fwd/bwd), NeRF **`HashGrid`** multirresolución **Instant-NGP** (`InstantNgpNerfModel`, `nerf_volume_render_fwd`/`bwd`), **`PointNet2SetAbstraction`** (respaldado por `ball_query` y `farthest_point_sampling`) y **`VoxelRulebook` / `SubmanifoldSparseConv3d`** para percepción LiDAR dispersa (todas las coordenadas espaciales fijadas estrictamente a FP32 bajo `GATE-07`).

---

## 7. Lista de verificación rápida (Base → Capa 3)

Ejecuta estos comandos aislados en CPU siempre que modifiques tipos de datos centrales, kernels, autograd o crates de dominio:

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

**Siguiente**: Continúa con [04 — Modelos y servicio de alto rendimiento](04-models-and-serving.md) para ensamblar estos bloques de Capa 3 en más de 31 arquitecturas completas de modelos y servirlos con continuous batching, cachés KV paginadas, árboles radix de prefijos y decodificación especulativa.
