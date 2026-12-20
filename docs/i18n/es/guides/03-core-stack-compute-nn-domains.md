# 03 — Stack central: HAL, Cómputo, Autograd, NN y Dominios

:::tldr
- **Objetivo** | Recorrer el núcleo numérico en Rust puro de SynOP desde `synop-dtype` hasta el PAL de hardware, kernels de cómputo, particionado distribuido, JIT SSA, autograd y crates de dominio.
- **Orden** | DAG acíclico: Base (`synop-dtype`, `synop-opschema`) → Capa 0 (`synop-hal`) → Capas 1/1.5 (`synop-compute`, `synop-dist`, `synop-graph`) → Capa 2 (`synop-tensor`, `synop-io`) → Capa 3 (`synop-autograd`, `synop-nn`, `vision`/`audio`/`3d`).
- **Garantía** | Cero crates externos en tiempo de ejecución, `#![forbid(unsafe_code)]` por encima de las fronteras de hardware y cero recompilaciones circulares.
:::

---

## 1. Stack de ejecución central

SynOP impone un DAG de crates estrictamente acíclico desde tipos escalares `#![no_std]` hasta capas neuronales multimodales. El `unsafe` de hardware permanece aislado en `synop-hal` y puentes de kernels de bajo nivel, de modo que editar una capa en `synop-nn` nunca recompila niveles inferiores.

```mermaid
flowchart TD
    subgraph FND["Base y PAL de hardware"]
        DTYPE["synop-dtype<br/>33 DTypes &amp; 26 Quant"]
        SCHEMA["synop-opschema<br/>63 Ops centrales SSOT"]
        HAL["synop-hal<br/>PAL 13 filas &amp; 6 backends"]
        DTYPE --> HAL
        SCHEMA --> HAL
    end

    subgraph COMP_AUTO["Cómputo, escala y autograd"]
        COMP["synop-compute<br/>Asignador, FlashAttn, Scans"]
        DIST["synop-dist &amp; synop-graph<br/>DTensor/FSDP2 &amp; JIT SSA"]
        TIO["synop-tensor &amp; synop-io<br/>Linalg/Disperso &amp; Mmap IO"]
        AUTO["synop-autograd<br/>4 modos diff &amp; 12 optims"]
        COMP --> TIO
        COMP --> AUTO
        DIST --> AUTO
        TIO --> AUTO
    end

    subgraph NN_DOM["NN y dominios"]
        NN["synop-nn<br/>LLM, MoE, SNN &amp; GNN"]
        VIS["synop-vision<br/>ViT, Swin, RoIAlign"]
        AUD["synop-audio<br/>STFT, Conformer, RVQ"]
        D3["synop-3d<br/>3DGS, HashGrid NeRF"]
        NN --> VIS
        NN --> AUD
        NN --> D3
    end

    HAL --> COMP
    HAL --> DIST
    AUTO --> NN
```

:::cards
@card [DTYPE] Almacenamiento lógico vs. físico
`synop-dtype` separa los elementos lógicos (33 `ScalarDType`) del empaquetado `StorageFormat` de 8 bytes (`Dense`, `BlockQuantized`, `PackedSubByte`, `BitPacked1`, `CustomFloat`, `CustomQuant`). Incluye `PhiloxRng`/`Philox4x32` deterministas y newtypes que rechazan `NaN` (`FiniteF32`..`LogProbF32`).

@card [SSOT] 63 ops centrales y codegen para 6 lenguajes
`synop-opschema` fija 63 operadores en 14 dominios por bandas hexadecimales en `CORE_OP_TABLE` alineada a 64B en `.rodata` + `CORE_OP_SLOTS` $O(1)$ de 7 KiB con `OpFlags(u64)`, `FiveAxisNumericPolicy` y `SymDim` seguro para ARM64. `synop-xtask codegen` sincroniza Rust, Python, TS, C99/C++20, C# y Java/Kotlin.

@card [PAL] Cortafuegos de SO de 13 filas y cero OpenMP
No existe ningún `#[cfg(target_os)]` fuera de `synop-hal::pal`. Carga dinámica de drivers (`DynamicLib`), páginas JIT W^X (`WxCodeBuffer`), `ForkGuard`, `CpuWorkStealingPool` sin bloqueos (sin `libgomp`/`libiomp5`), `DenormalGuard` y `HalEventToken` de 24B aíslan cada SO y acelerador.

@card [KERNELS] FlashAttn 1–4, cuantización y scans
`ComputeContext` combina un `ExecutionStream` con un `CachingAllocator` en potencias de dos (`PooledBuffer`), despacho automático de FlashAttention 1–4 (`wgmma`/`tcgen05`), atención paginada MLA absorbida, matmuls cuantizados en 26 esquemas y scans asociativos/SSM en tiempo lineal.
:::

---

## 2. Flujo de paso forward-backward de entrenamiento

Cada paso de entrenamiento atraviesa `DenseTensor`, kernels con pool, `Tape` en modo inverso y `VerifiedGrads`, impidiendo que un solo gradiente `NaN` o `Inf` corrompa los momentos del optimizador.

```mermaid
sequenceDiagram
    autonumber
    participant User as Código de usuario
    participant Tensor as DenseTensor
    participant Alloc as Asignador / Kernel
    participant Tape as AutogradTape
    participant VGrads as VerifiedGrads
    participant Opt as Optimizador

    User->>Tensor: Construir tensores de entrada y hojas
    User->>Tape: tape.leaf(x) &amp; forward_train()
    Tape->>Alloc: Lanzar kernel fusionado (PooledBuffer)
    Alloc-->>Tape: Tensor de salida + contexto VJP
    User->>Tape: mse_loss() &amp; backward_from_loss()
    Tape-->>VGrads: GradStore hacia try_from_slice()
    Note over VGrads: Bloquea todo NaN / Inf antes de actualizar pesos
    VGrads->>Opt: step_verified(params_mut, verified)
    Opt-->>User: Parámetros actualizados
```

:::steps
#### 1. Asignar tensores y registrar hojas
Construya búferes `DenseTensor` desde el `CachingAllocator` en potencias de dos independiente del dispositivo (`PooledBuffer` RAII) y adjunte entradas/parámetros a una `Tape` nueva mediante `tape.leaf(...)`.

#### 2. Ejecutar kernels forward y registrar el grafo VJP
Llame a `layer.forward_train(...)` para despachar kernels fusionados de `synop-compute` (`flash_attn_dispatch`, `rmsnorm`, `rope`, `swiglu`, `ssm_scan`) mientras registra cierres backward ligeros en `Tape`.

#### 3. Calcular pérdida y diferenciar
Evalúe el objetivo escalar (`tape.mse_loss`) e invoque `tape.backward_from_loss(loss_id)` para poblar `GradStore`. Recorte normas con `clip_grad_norm_` o escale pérdidas de precisión mixta con `GradScaler` y `GradAccumulator`.

#### 4. Validar con `VerifiedGrads` y aplicar optimizador
Envuelva los gradientes brutos en `VerifiedGrads::try_from_slice(&raw_grads)` y llame a `opt.step_verified(...)` (con cualquiera de los 12 optimizadores y 9 planificadores de LR como `CosineWarmupScheduler` o `OneCycleLR`).
:::

:::tabs group=lang
@tab [py] Python (synop.autograd + synop.nn)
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

@tab [rs] Rust (synop_autograd + synop_nn)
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
:::

---

## 3. Compromisos entre ejecución eager, grafo compilado y precisión

Elija ejecución eager con cinta para flujo de control dinámico y depuración, o reduzca trazas críticas con `synop-graph` para obtener kernels fusionados, planificación estática libre de riesgos y paquetes AOT sin calentamiento.

:::compare
@col a Cinta eager (`synop-autograd`)
- **Ejecución**: Despacho directo `Tier 0` vía `ComputeContext`; soporta ramificación dinámica, lotes irregulares y enrutado H-Net sin fallos de guarda.
- **4 modos de diferenciación**: Inverso `Tape`/`TrackedTensor`, directo `DualTensor`/`jvp`/`HvpLinearOperator`/`kth_directional_derivative`, implícito `ImplicitIftSolver` (memoria $O(1)$ para DEQs/QPs) y `NeuralOdeAdjoint`/`pinn_pde_derivatives`.
- **Control de memoria**: Se combina con checkpointing de activaciones Binomial Revolve (memoria $O(\log T)$ en scans secuenciales largos).

@col b Grafo estático SSA (`synop-graph`)
- **Pipeline de 4 etapas**: `GraphTracer` → `IrGraph` SSA en arena → `dce_pass` y `cse_pass` por época → `fusion_pass`/`general_fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`, `FusedRegionIr`) → `MemoryPlanner` (`StorageLoc::Slot(i)` + `PointsToAliasDb::verify_hazard_free()` demostrando cero solapamiento WAW/WAR).
- **JIT por niveles (`TieredJitEngine`)**: Nivel 1 reproducción trazada (`GuardKey7Layer` / `SymbolicGuardCache`); Nivel 2 NVRTC + `CudaGraphService` (`GraphExecutor`) o JIT x86_64 AVX2 W^X (`emit_x86_64_avx2_kernel`).
- **AOT sin calentamiento**: Nivel 3 (`JitTier::Tier3AotFrozen`) exporta y carga paquetes binarios `SYNPAOT3` con suma de verificación y artefactos precompilados.
:::

### Selección de precisión FP8 y cuantización por bloques

| Formato FP8 | Bits (E/M) y rango | Rol por defecto | Nota de hardware / códec |
| :--- | :--- | :--- | :--- |
| **`F8E4M3FN`** | 4E / 3M, máx `448.0`, sin Inf | Activaciones y pesos forward | Estándar en NVIDIA Hopper/Blackwell; la mantisa extra preserva la perplejidad. |
| **`F8E5M2`** | 5E / 2M, máx `57344.0`, Inf/NaN IEEE | Gradientes backward (`dY`, `dX`) | Su amplio rango dinámico evita subdesbordamiento de gradientes al entrenar. |
| **`F8E8M0FNU`** | 8E / 0M, escala pura $2^{e-127}$ | Exponente de bloque compartido (`MXFP4`/`6`/`8`) | Suma de exponentes por desplazamiento en hardware OCP Microscaling. |
| **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`** | Variantes sin cero negativo | AMD CDNA3 (MI300), Graphcore/Gaudi | `Fp8Codec` incluye comprobaciones NaN SWAR sin ramas en 8 carriles para los 9 formatos FP8. |

El dimensionamiento de búferes cuantizados por bloques verifica desbordamiento y alineación sin coste en runtime mediante `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)` (respaldado por `QuantBlockSpec` y `BlockAlignmentGuard`):

$$
\text{Total Bytes} = \frac{N_{\text{params}}}{\text{block\_elements}} \times \left(\text{data\_block\_bytes} + \text{per\_block\_scale\_bytes}\right)
$$

---

## 4. Módulos de dominio (`synop-nn`, `vision`, `audio`, `3d`)

Cambie de pestaña para explorar los bloques neuronales de Capa 3 en secuencias/LLM/SNN/GNN, visión por computador, DSP de audio y renderizado neuronal 3D.

:::tabs group=domain
@tab [nn] NN central, LLM, SNN y GNN
- **Atención y secuencias**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention` (MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock` (`AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor`), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock`, `KvCache`.
- **MoE y autopistas de variedades**: `MoeLayer`, `UniversalMoeBlock` (`SharedExpertBranch`, `SwiGluExpertBank`, `AuxLossFreeBiasState` estilo DeepSeek, `LatentBottleneckProjector`); `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection`, `ManifoldHyperConnection` (`RaonHelmertRadialProjector` $O(1)$ o `SinkhornKnoppProjector`).
- **Memoria y especulación**: `EngramMemoryBlock` (LUT N-grama multi-cabeza), `HNetBlock` (`DynamicChunkRouter`), `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead` / `MtpModuleChain`.
- **Redes neuronales de impulsos (`synop-nn::snn`)**: `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`/`AelifSpikingBlock` (`aelif_step`/`aelif_step_bwd` fusionados), `IzhikevichNeuron`, `BitPackedSpikeLinear` sin multiplicaciones (`BitPackedWord` + `ActiveBitIter` + `bitpacked_spike_matmul`), `SpikformerBlock`, `EpropLinear` en memoria $O(1)$ y `StdpSynapse` local.
- **GNN y científico (`synop-nn::gnn`, `specialized`, `scientific`)**: `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GlobalGraphPool`, `GraphTransformerGpsBlock` (sobre `GraphBatch` CSR); `EquivariantTpLayer` E(3)/SE(3) (`spherical_harmonics_l012` + `e3_cg_tp`); `Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d` complejos `C64`.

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

@tab [vision] Visión (synop-vision)
Equivalente en Rust puro a `torchvision` + `timm` sin dependencias externas de procesamiento de imágenes.

| Categoría | Primitivas y bloques |
| :--- | :--- |
| **Pipelines de aumento** | `VisionTransforms`, `VisionPipeline` (recorte, volteo, color jitter, normalización, Mixup, CutMix) |
| **Detección y ops espaciales** | `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, Swin `window_partition_2d` / `window_reverse_2d` |
| **Backbones y cuellos** | `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork`, `DeformConv2d` (`DCNv2–v4`) |

@tab [audio] DSP de audio (synop-audio)
Equivalente en Rust puro a `torchaudio` que combina procesamiento espectral frontal con capas neuronales de voz y códecs.

| Categoría | Primitivas y bloques |
| :--- | :--- |
| **DSP espectral y de onda** | `stft` / `istft`, `LogMelFrontend` Slaney y HTK, `MfccFrontend` (+ $\Delta$/$\Delta\Delta$), `GriffinLimVocoder`, `SincResampler` Kaiser, `MuLawCodec`, `SpecAugmentTransform` |
| **Alineación y modelos de voz** | `rnnt_loss_fwd_bwd` (respaldado por `log_semiring_dp_scan`), `ConformerBlock`, `RnntTransducerModel` |
| **Códecs neuronales de audio** | `ResidualVectorQuantizer` (RVQ), `FsqQuantizer` (FSQ) |

@tab [3d] 3D / 3DGS / NeRF (synop-3d)
Renderizado neuronal diferenciable, nubes de puntos y convoluciones dispersas LiDAR con todas las coordenadas espaciales fijadas estrictamente en `F32` bajo `GATE-07`.

| Dominio | Estructuras y kernels principales |
| :--- | :--- |
| **3D Gaussian Splatting** | `GaussianSplat3dScene`, proyección EWA diferenciable + rasterizador por tiles (fwd/bwd) |
| **Instant-NGP NeRF** | `InstantNgpNerfModel`, `HashGrid` multirresolución, `nerf_volume_render_fwd` / `nerf_volume_render_bwd` |
| **Nubes de puntos** | `PointNet2SetAbstraction` sobre `synop-tensor::sparse_spatial` (`ball_query`, `farthest_point_sampling`, `knn_search`, `radius_search`) |
| **Vóxeles 3D dispersos** | `VoxelRulebook`, `SubmanifoldSparseConv3d` para percepción LiDAR |
:::

---

## 5. Referencia técnica

:::details 26 formatos de cuantización, 33 ScalarDTypes y tabla FP8
### 33 `ScalarDType` direccionables por byte (enum de 1 byte con nicho NonZero)

| Grupo | Variantes concretas | Ancho en bytes | Caso de uso principal |
| :--- | :--- | :---: | :--- |
| **Flotantes estándar y extendidos** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | Pesos/activaciones LLM en `BF16`; pesos maestros, acumuladores y coords 3D `GATE-07` en `F32`; ODEs/PDEs rígidas en `F64`/`F128`. |
| **Números complejos** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | `SpectralConv1d`/`2d`, frontends FFT/STFT de audio, `Fno2dBlock`. |
| **9× formatos FP8** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Tensor Cores FP8 de Hopper/Blackwell/MI300, escalado delayed-amax, exponentes de bloque OCP MX. |
| **Booleanos y enteros** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | Máscaras, IDs de token, índices CSR/COO, contadores Philox, cargas cuantizadas. |
| **Enteros cuantizados afines** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | Inferencia INT8 por tensor/canal y acumulación intermedia en INT32. |
| **Sub-byte y empaquetados** *(vía `StorageFormat`)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1`, `CustomQuant(CustomQuantId)` (`0x8000..=0xFFFF`) | 0.5B / 1 bit | Blackwell NVFP4/MXFP4 (2 elems/byte), trenes de impulsos SNN `BitPackedWord` de 64 bits (8B por 64 impulsos) y formatos externos. |

### 26 `QuantScheme` de primera clase y consumo de memoria

| Familia | Esquemas (`QuantScheme`) | Geometría de bloque (`elems → bytes`) | bpw efectivo | RAM 7B | RAM 70B |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF en línea (13)** | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18B (escala `F16`)<br>`Q4_K`: 256 → 144B (`F16`+6b)<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B (escala `F16`) | `Q4_0`: 4.50<br>`Q4_K`: 4.50<br>`Q6_K`: 6.56<br>`Q8_0`: 8.50 | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX y NVFP4 (6)** | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + escala `F32` | `MXFP4`: 4.25<br>`NVFP4`: 4.50<br>`MXFP6`: 6.25 | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **Solo pesos y ternarios (7)** | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32B (escala 2 niveles)<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B (ternario) | `NF4`: ~4.13<br>`AWQ/GPTQ`: ~4.25<br>`BitNet158`: ~2.25 | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |
:::

:::details 12 optimizadores fusionados, 4 modos autograd y distribuido (`synop-dist`)
### 4 modos de diferenciación (`synop-autograd`)

| Modo | Punto de entrada API | Perfil de coste | Cuándo elegirlo |
| :--- | :--- | :--- | :--- |
| **1. Cinta modo inverso** | `Tape`, `TrackedTensor`, `GradStore` | Pasada backward $O(1)$ para pérdida escalar respecto a $N$ params | Deep learning estándar ($N \gg 1$ entradas, 1 pérdida escalar); combínelo con checkpointing de `synop-graph`. |
| **2. Modo directo Dual / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | $O(1)$ por dirección de entrada; $H \cdot v$ exacto sin Hessiana $N \times N$ | Pocas entradas / muchas salidas, Newton-CG/gradientes naturales, derivadas direccionales de orden $k$. |
| **3. Teorema de la función implícita (IFT)** | `ImplicitIftSolver` | Memoria $O(1)$ independiente de las iteraciones del solver forward | DEQs, capas convexas/QP diferenciables, solvers de punto fijo físico ($f(x^*, \theta) = 0$). |
| **4. Adjunto Neural ODE en tiempo continuo** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | Memoria $O(1)$ en tiempo continuo $[t_0, t_1]$ | Flujos normalizadores continuos, trayectorias flow-matching, series irregulares, PINNs. |

### Los 12 optimizadores integrados (con `step_verified(VerifiedGrads<'_>)`)

| Optimizador | Estado / Param | Mecanismo clave | Mejor caso de uso |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (momento) | Momento Heavy-ball / Nesterov | CNNs de visión (ResNet/ConvNeXt), baselines de políticas RL. |
| **`Adam`** | 2× (`m`, `v`) | 1.º y 2.º momento adaptativos (L2 acoplado) | Modelos pequeños, prototipado rápido, críticos RL. |
| **`AdamW`** | 2× (`m`, `v`) | Weight decay desacoplado | Estándar universal para Transformers, embeddings, sesgos y normas. |
| **`Muon`** | 1× (momento) | Ortogonalización Newton-Schulz en 5 pasos (`muon_newton_schulz_5`) | Matrices ocultas 2D en preentrenamiento LLM/ViT (combinado con `AdamW` en params 1D). |
| **`Lion`** | 1× (`m`) | Actualización de momento basada en signo | Visión/difusión con lotes grandes; reduce a la mitad la RAM del estado del optimizador. |
| **`Lbfgs`** | historial $2m$ | Curvatura quasi-Newton de memoria limitada | PINNs, capas físicas implícitas, ajustes científicos pequeños. |
| **`Adafactor`** | $O(\sqrt{N})$ factorizado | Segundos momentos factorizados por fila/columna | Ajuste fino de LLMs en una sola GPU con memoria limitada. |
| **`RMSprop`** | 1× (`v`) | EMA de gradientes al cuadrado | RNNs, cabezas de valor en RL en línea no estacionario. |
| **`Adagrad`** | 1× (`v`) | Escalado acumulado de gradientes al cuadrado | Embeddings dispersos y tablas de recomendación. |
| **`Adadelta`** | 2× | Actualizaciones por ventana móvil consistentes en unidades | Modelos secuenciales clásicos sin tasa de aprendizaje manual. |
| **`RAdam`** | 2× (`m`, `v`) | Rectificación de varianza en pasos iniciales | Entrenamientos Transformer sin calentamiento. |
| **`NAdam`** | 2× (`m`, `v`) | Anticipación Nesterov + Adam | Convergencia suave en datos tabulares/NLP. |

### Paralelismo N-D componible (`synop-dist`)

`synop-dist` carga dinámicamente `libnccl.so.2` (`NcclCollectiveBackend`, más `InProcessCollectiveBackend` para pruebas deterministas) y expone `DeviceMesh` (`init_device_mesh`, `submesh`, `flatten`) y `DTensor` (`Placement::Shard(dim)`, `Replicate`, `Partial`). Cada colectivo adjunta un búfer circular flight-recorder y comprobaciones SWAR de NaN.

| Estrategia | Primitiva SynOP | Qué particiona | Patrón de comunicación | Cuándo elegirla |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | Pesos, gradientes, estados del optimizador | AllGather + ReduceScatter solapados en 3 carriles | Estándar para 7B–70B cuando 1 capa cabe en 1 GPU. |
| **HSDP (2D)** | `fully_shard` sobre `("replicate", "shard")` | Particiona intra-nodo, replica inter-nodo | AG/RS por NVLink + AllReduce inter-nodo periódico | Clústeres multi-nodo con IB/Ethernet más lento que NVLink. |
| **Tensor Parallel (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | Dimensión oculta de matmuls | 2× AllReduce por capa | Cuando 1 capa/KV excede 1 GPU o en decodificación NVLink de baja latencia. |
| **Sequence Parallel (SP)** | Compuesto con TP en norm/dropout | Dimensión de secuencia fuera de matmuls TP | ReduceScatter + AllGather | Combinar siempre con TP en entrenamiento para recortar activaciones replicadas. |
| **Context Parallel (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | Dimensión de secuencia en la atención | Ring KV P2P / AllToAll cabeza-a-secuencia / clips dispersos | Entrenamiento de contexto largo (`32k–1M+` tokens). |
| **Expert Parallel (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | Expertos MoE entre rangos | Despacho/combinación AllToAll de tokens | MoE disperso (DeepSeek V3/V4, Mixtral, Qwen3-MoE, 64–256 expertos). |
| **Pipeline Parallel (PP)** | `PipelineSchedule1F1B` | Capas entre nodos | Envío/recepción P2P de activaciones/gradientes | Modelos de 100B+ en múltiples nodos con micro-lotes. |

```python
import synop
from synop import dist

# 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across "tp" -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```
:::

:::details Kernels de atención, scans, álgebra lineal, disperso y E/S (`synop-compute`, `synop-tensor`, `synop-io`)
### Catálogo de kernels de atención (`synop-compute`)

| Punto de entrada | Ideal para | Mecánica |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | Entrenamiento y prefill | Selecciona automáticamente FA1/FA2 por tiles, FA3 Hopper `wgmma` (`flash_attn_fa3_hopper_wgmma_bf16`) o FA4 Blackwell `tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) vía `resolve_flash_attention_version`. |
| `flash_attn_varlen` | Lotes irregulares empaquetados | Atención de longitud variable sin relleno mediante desplazamientos acumulados `cu_seqlens`. |
| `paged_attention_splitk` | Decodificación de contexto largo | Divide secuencias KV largas entre bloques de hilos sobre páginas físicas no contiguas. |
| `absorbed_mla_paged_attention` | DeepSeek V2/V3/V4 MLA | Absorbe $W_{UK}$/$W_{UV}$ en Q/O y atiende directamente sobre páginas latentes comprimidas $c_{KV}$ (4–16× menos RAM KV). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | Máscaras en una sola pasada de prefijo causal + bloque bidireccional (`BlockDiffMaskTag`). |
| `msa2_shared_kv_sparse_attn_fwd` | Contexto disperso ultralargo | Selección de bloques top-$k$ en dos etapas (`msa2_exp_free_block_score_topk`) sobre páginas KV comprimidas compartidas. |
| `cascade_merge_lse` | Caché de prefijos y Ring CP | Fusión exacta log-sum-exp (`LSE`) entre prefijo compartido + sufijo o fragmentos distribuidos. |

- **GEMM cuantizado y primitivas base**: `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul` (los 26 `QuantScheme`), `quantized_linear_q4_0`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.
- **Scans temporales y de secuencia**: `ssm_scan`/`ssm_scan_bwd` secuencial fusionado (checkpointing Binomial Revolve $O(\log T)$), `parallel_associative_scan` eficiente en trabajo (Mamba-2 SSD, Gated DeltaNet, RWKV-7, `linear_attention_recurrence`, `ttt_linear_inner_step`) y `log_semiring_dp_scan` (CTC, RNN-T, CRF).

### Álgebra lineal y formatos dispersos (`synop-tensor`)

- **BLAS denso y solvers**: `einsum` (`EinsumSpec`), `scaled_mm` FP8/MX, `grouped_mm` MoE, `ExactDecompositionEngine` por lotes, `KrylovIterativeSolver` y `RandomizedSpectralEngine` (CPU y `cuSOLVER`: Cholesky, SVD, `eigh`, `solve` LU/QR/triangular, `expm`, `muon_newton_schulz_5`).
- **Indexación espacial (`synop-tensor::sparse_spatial`)**: `knn_search`, `ball_query`, `radius_search`, `farthest_point_sampling`.

| Formato | Estructura | Carga óptima | Operaciones clave |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | SpMV/SpMM por filas, paso de mensajes GNN | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU y GPU) |
| **CSC** | `CscMatrix` | Solvers dispersos por columnas y transpuestas CSR | Recolección por columna, factores LU/Cholesky dispersos |
| **COO** | `CooMatrix` | Construcción incremental de grafos e ingesta de listas de aristas | Ordenación/fusión rápida hacia CSR/CSC, `SDDMM` |
| **BSR** | `BsrMatrix` | Atención dispersa por bloques y poda 2:4 / 16×16 | `SpMM` y `SDDMM` por tiles de bloque |

### Checkpoints sin Pickle y DataLoader (`synop-io`)

Pickle (`.pt`/`.pth`) ejecuta bytecode Python arbitrario al cargar y está prohibido. `synop-io` solo lee formatos binarios con verificación de límites sobre `MmapFile` sin copia:
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`): Validación exacta de desplazamientos en bytes y comprobaciones opcionales de finitud.
- **GGUF v3** (`GgufFile`, `GgufWriter`): Acceso mmap directo para `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` e `IQ2_XXS` sin copias de descuantización anticipadas.
- **DataLoader libre de interbloqueos** (`ParallelDataLoader` / `BatchPrefetchIter`): Barajado determinista por época (`SamplerKind`), cola de precarga acotada sin bloqueos y liberación limpia ante salida temprana o `Ctrl-C`.
:::

:::details PAL de SO de 13 filas y 6 backends de aceleradores (`synop-hal`)
### PAL multiplataforma de 13 filas (`synop-hal::pal`)

| Fila PAL | Abstracción | Garantías en Linux / macOS / Windows |
| :--- | :--- | :--- |
| **1–2. VM y `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | Reserva/compromiso alineado a página y mapeo de pesos de solo lectura sin copia. |
| **3. Huge Pages / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | Sugiere THP (`MADV_HUGEPAGE` / páginas grandes) para reducir fallos TLB. |
| **4. Páginas JIT W^X** | `WxCodeBuffer` | Asigna `RW`, escribe código, vacía I-cache y cambia a `RX` (nunca `RWX`). |
| **5. Afinidad y NUMA** | `NumaNodeId`, `NumaSlabAllocator` | Fija hilos worker y slabs a sockets NUMA locales. |
| **6. Cargador de drivers** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | `dlopen`/`LoadLibraryW` en runtime con rutas saneadas; cero enlazado de fabricante al compilar. |
| **7. Resolvedor de símbolos** | `SymbolResolver`, `RawSymbolPtr` | Carga de vtables con tipado seguro para `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64`, `libtpu`. |
| **8. Seguridad ante fork** | `ForkEpochStamp` (`ForkGuard`) | Rastrea PID + generación de fork para fallar rápido tras `fork()` POSIX. |
| **9. Relojes monotónicos** | `monotonic_now_ns` | Reloj monotónico en nanosegundos para control SLA y perfilado. |
| **10. Handles IPC** | Primitivas IPC `OsPal` | Transferencia entre procesos de handles CUDA/Vulkan/SHM para serving desagregado y colectivos. |
| **11. Seguridad de rutas** | `PathNormalizer` | Bloquea recorridos `..`, escapes por symlink y rutas absolutas (cortafuegos ZIP-slip). |
| **12–13. Sondeos** | `IsaCapabilityProbe`, guardas de entorno `OsPal` | Detección segura de características CPUID/sysctl e inspección de entorno thread-safe. |

### Perfiles de CPU paralela y aceleradores (`synop-hal::cpu`, `synop-hal::accel`)

- **CPU paralela (cero OpenMP)**: `CpuWorkStealingPool` (`WorkStealingDeque` Chase-Lev), `IsaCapabilityProbe` + `SimdKernelVTable` (AVX2+FMA+F16C, AVX-512, ARM NEON, Escalar, BLIS 6×16 `blis_gemm_f32`), `DenormalGuard` MXCSR RAII y `NumaSlabAllocator`.
- **Sincronización entre dispositivos**: POD `HalEventToken` de 24 bytes sin relleno `(device, stream_id, stream_gen, event_id, flags)` transfiere búferes entre streams CUDA, Metal y CPU sin mutex.

| Backend | Cobertura de hardware | Capacidades clave |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell DC `SM100` / WS `SM120`) | `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft` en runtime; Hopper `wgmma` y Blackwell `tcgen05`+TMEM (`GpuArchProfile`); `CudaGraphService` con pool privado; `CudaVmmService`; `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | `libamdhip64` + `libhiprtc` dinámicos (`HiprtcCompiler`), FP8 FNUZ nativo. |
| **Apple Metal** | Apple Silicon M1/M2/M3/M4 | Búferes UMA sin copia en 4 niveles host/GPU, caché Metallib AOT de 3 niveles, `MTLSharedEvent`. |
| **Vulkan 1.3** | Escritorio, Android, GPUs embebidas | Shaders de cómputo SPIR-V, búferes de almacenamiento, `VkFence` y Timeline Semaphores. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | API C OpenXLA PJRT directa (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **Edge NPU y OOT** | NPUs a medida, chips neuromórficos | `HalDeviceRegistry` abierto (`DeviceKind::OOT_BASE`) para dispositivos externos al árbol. |
:::

:::details Lista rápida de verificación (Base → Capa 3)
Ejecute estos comandos aislados en CPU tras modificar dtypes, kernels, autograd o crates de dominio:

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
:::

---

**Siguiente**: Continúe en [04 — Modelos y serving de alto rendimiento](04-models-and-serving.md) para ensamblar bloques de Capa 3 en más de 31 arquitecturas y desplegar batching continuo, cachés KV paginados, árboles radix de prefijos y decodificación especulativa.
