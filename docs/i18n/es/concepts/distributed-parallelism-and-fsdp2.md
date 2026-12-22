# Paralelismo distribuido con `DeviceMesh` y `FSDP2`

:::tldr
- **Problema que resuelve** | El límite de memoria al entrenar o inferir modelos gigantes, contextos ultralargos y MoE dispersos que exceden la `VRAM` de una sola GPU, junto con la complejidad de enredar grupos de comunicación y fragmentación tensorial en cada estrategia (`DP`/`FSDP`/`TP`/`CP`/`EP`/`PP`).
- **Diseño unificado** | `synop-dist` combina ortogonalmente por ejes **FSDP2/HSDP**, **paralelismo de tensores y secuencias (TP/SP)**, **Ring y Ulysses Context Parallel** (0-D2H), **MoE Expert Parallel**, **Pipeline Parallel 1F1B** y **MagiSparse CP** sobre la malla N-dimensional **`DeviceMesh`** y la especificación distribuida **`DTensor`** (`Shard` · `Replicate` · `Partial`).
- **Ejecución y lenguajes** | Carga `libnccl.so.2` por `dlopen` en ejecución sin enlazar SDK del proveedor (`NcclCollectiveBackend`) y hace *fallback* automático a `InProcessCollectiveBackend` en CPU o pruebas; todo se controla con la misma API desde **6 lenguajes de desarrollo (Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23)**.
:::

---

## 1. Términos clave que conviene conocer

- **Comunicación colectiva (*Collective Communication*)**: primitivas para intercambiar y agregar tensores entre múltiples GPU (*ranks*).
  - **`AllReduce`**: suma (o promedia) los tensores de todos los *ranks* y entrega el resultado idéntico a todos (`DDP`, `Rowwise TP`).
  - **`AllGather`**: reúne los fragmentos (*shards*) de cada *rank* para reconstruir el tensor completo (justo antes del *forward* en `FSDP2`, recuperación de entrada en `SP`).
  - **`ReduceScatter`**: suma los tensores de todos los *ranks* y reparte simultáneamente el resultado en fragmentos por *rank* (división de gradientes en el *backward* de `FSDP2`).
  - **`AllToAll`**: cada *rank* envía datos distintos punto a punto hacia cada *rank* destino (`Ulysses CP`, `MoE EP`).
  - **`Send / Recv (P2P)`**: transferencia punto a punto de activaciones o bloques KV entre *ranks* vecinos (`Ring Attention CP`, `1F1B Pipeline`).
- **`DeviceMesh` y `DTensor`**:
  - **`DeviceMesh`**: organiza el conjunto de GPU en una **malla N-dimensional** como `(dp, tp)` o `(dp_replicate, dp_shard, cp, tp)` y crea un grupo de comunicación independiente (`MeshAxisGroup`) por cada eje.
  - **`DTensor`**: declara cómo se ubica un tensor global sobre cada eje de `DeviceMesh` mediante **`Placement::Shard(dim)`**, **`Placement::Replicate`** o **`Placement::Partial`**, y genera automáticamente la comunicación de cambio de disposición al llamar a `redistribute()`.
- **Los 5 ejes de paralelismo (`5D Parallelism`)**:
  - **`DP` / `FSDP2` / `HSDP`**: divide los datos; **`FSDP2`** (ZeRO-3) fragmenta además parámetros, gradientes y estado del optimizador entre los $N$ *ranks* y hace `AllGather` justo antes de computar. **`HSDP`** es un híbrido 2D que fragmenta dentro del nodo (`dp_shard`) y replica entre nodos (`dp_replicate`).
  - **`TP` (Tensor Parallel) y `SP` (Sequence Parallel)**: divide las columnas de salida (`Colwise`) o filas de entrada (`Rowwise`) de las multiplicaciones de matrices entre GPU, y segmenta las activaciones de LayerNorm/Dropout en el eje de secuencia para evitar memoria duplicada.
  - **`CP` (Context Parallel)**: reparte secuencias ultralargas entre GPU para ejecutar atención. **`RingAttentionCp`** rota bloques KV en anillo fusionándolos con `LSE`, mientras que **`UlyssesAllToAllCp`** invierte la partición de secuencia a partición de cabezas mediante `AllToAll` para ejecutar FlashAttention local.
  - **`EP` (Expert Parallel)**: distribuye los expertos de un modelo MoE en distintas GPU y enruta los tokens mediante `AllToAll`.
  - **`PP` (Pipeline Parallel, `1F1B`)**: divide las capas en etapas y, mediante la planificación `1 Forward – 1 Backward`, acota el número de microlotes residentes simultáneamente en memoria a lo sumo al número de etapas $P$.

---

## 2. El problema y el diseño distribuido N-dimensional de SynOP

Implementar estrategias paralelas por separado provoca dos cuellos de botella:
1. **Explosión combinatoria**: al activar simultáneamente `FSDP2`, `TP`, `Ring CP` y `MoE EP`, calcular manualmente `world_rank` y dividir comunicadores NCCL en cada módulo multiplica los errores.
2. **Paradas por paso a host**: bajar tensores a CPU (`.to_f32_vec`) para empaquetar, desempaquetar o fusionar atención anula el ancho de banda NVLink entre GPU y el solapamiento entre cómputo y comunicación.

En `synop-dist`, todas las primitivas referencian únicamente el **nombre del eje de `DeviceMesh` (`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`)**, y las rutas de dispositivo de `RingAttentionCp`, `UlyssesAllToAllCp` y `FSDP2` se ejecutan con **operaciones residentes en dispositivo 0-D2H (`sdpa` · `cascade_merge_lse` · `permute_nd`)**.

| Eje de paralelismo | Tipos clave en SynOP (`synop-dist`) | Comunicación principal | Ahorro de memoria / efecto |
| :--- | :--- | :--- | :--- |
| **Malla · tensor distribuido** | `DeviceMesh`, `DTensor`, `Placement` | `redistribute()` | Agrupación automática N-dimensional y transiciones automáticas `Shard`/`Replicate`/`Partial` |
| **Datos · fragmentado (`dp`)** | `DdpGroup`, `FullyShardedModel` (`fully_shard`, `FSDP2`/`HSDP`) | `AllGather` + `ReduceScatter` | Parámetros, gradientes y estado del optimizador $1/N_{\text{shard}}$; soporta `ReshardAfterForward` y `CpuOffloadPolicy` |
| **Tensores · secuencia (`tp`)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | `AllReduce` o `AllGather`/`ReduceScatter` (SP) | Fragmentación de pesos y activaciones de una sola capa |
| **Contexto (`cp`)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | `send_recv_ring` o `AllToAll` | **Residente en dispositivo 0-D2H** (`sdpa` + `cascade_merge_lse` + `permute_nd`); omite bloques KV futuros con máscara causal |
| **Expertos (`ep`)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | `AllToAll` (Dispatch + Combine) | Distribuye pesos de expertos y reduce la comunicación hasta 4× en EP latente comprimido (`LatentMoE`) |
| **Pipeline (`pp`)** | `PipelineSchedule1F1B` (`Warmup → Steady 1F1B → Cooldown`) | Entrega P2P entre etapas | Garantiza un máximo de activaciones residentes $\le P$ |

---

## 3. Arquitectura principal

:::cards
@card [Malla N-dimensional y `DTensor`] `mesh.rs` · `dtensor.rs`
`DeviceMesh` construye mallas de procesos de dimensión arbitraria como `(dp_replicate, dp_shard, cp, tp)` junto con subgrupos por eje, y `DTensor` valida y ejecuta cualquier transición de `Placement`, incluyendo fragmentación desigual (*uneven sharding*).

@card [Motor FSDP2 · HSDP] `fsdp2.rs`
Provee `FullyShardedModel`, equivalente al modelo `fully_shard` de PyTorch 2.x. Soporta precisión mixta (`MixedPrecisionPolicy`), refragmentación tras *forward* (`ReshardAfterForwardPolicy`), solapamiento asíncrono con `CommStreamPool`, coalescencia de cubetas de gradientes, acumulación `no_sync` y `CpuOffloadPolicy` opcional.

@card [CP · TP · EP · PP residentes en dispositivo] `parallel.rs` · `magisparse.rs`
Ofrece de forma componible `RingAttentionCp` (rotación de KV en anillo + `sdpa` + `cascade_merge_lse`), `UlyssesAllToAllCp` (`permute_nd` de rango 5 + `AllToAll` + `sdpa`), `Colwise/RowwiseParallelLinear`, `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher`, `PipelineSchedule1F1B` y `MagiSparseCpEngine`.

@card [NCCL dinámico sin SDK] `nccl_sys.rs` · `backend.rs`
Sin cabeceras ni enlazado estático de NCCL al compilar, abre `libnccl.so.2` en ejecución mediante `dlopen` para rellenar `NcclApiVTable`. En entornos locales o de CI sin multi-GPU, `InProcessCollectiveBackend` bajo la misma interfaz `CollectiveBackend` verifica exactitud bit a bit.
:::

```mermaid
flowchart TD
    subgraph MESH["1. Malla N-dimensional y especificación tensorial"]
        DM["DeviceMesh<br/>(dp_replicate × dp_shard × cp × tp × ep × pp)"]:::copper
        DT["DTensor (Placement: Shard · Replicate · Partial)"]:::copper
    end

    subgraph STRAT["2. Módulos componibles de paralelismo distribuido (synop-dist)"]
        FSDP["FSDP2 / HSDP (fully_shard)<br/>AllGather · ReduceScatter · Prefetch"]:::teal
        TP["Tensor / Sequence Parallel<br/>Colwise · Rowwise · SP"]:::teal
        CP["Context Parallel (0 D2H)<br/>RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
        EP["Expert & Pipeline Parallel<br/>MoEAllToAll · LatentMoE · 1F1B PP"]:::teal
    end

    subgraph BACK["3. Backend dinámico de comunicación colectiva (Zero-SDK)"]
        NCCL["NcclCollectiveBackend<br/>dlopen(libnccl.so.2) en ejecución + CommStreamPool"]:::copper
        INP["InProcessCollectiveBackend<br/>Verificación de paridad local/CPU en un nodo"]:::copper
    end

    DM --> DT --> FSDP & TP & CP & EP
    FSDP & TP & CP & EP --> NCCL & INP
```

---

## 4. Diferencia frente al enfoque tradicional

:::compare
@col bad Gestión manual de grupos + dependencia estática de NCCL al compilar
- Cada vez que se combinan `DDP`/`FSDP`/`TP`/`CP`, el cálculo de *ranks* y la división de grupos se dispersan por todo el código del modelo.
- Sin CUDA y NCCL instalados en la máquina de compilación, fallan la compilación cruzada y las pruebas solo CPU.
- Si los envoltorios distribuidos bajan tensores a CPU para empaquetar o calcular atención, la eficiencia multi-GPU se desploma.

@col good SynOP: `DeviceMesh` + paralelismo componible 0-D2H + NCCL dinámico
- Todos los módulos se combinan ortogonalmente mediante nombres de eje de `DeviceMesh` (`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`).
- Descubre `libnccl.so.2` por `dlopen` en ejecución para preservar el **binario único sin SDK del proveedor**, y verifica paridad numérica de todas las estrategias en CPU local usando `InProcessCollectiveBackend`.
- `RingAttentionCp`, `UlyssesAllToAllCp` y `FSDP2` (ruta de dispositivo) se ejecutan residentes en dispositivo con `sdpa`, `cascade_merge_lse` y `permute_nd` **sin ida y vuelta al host**.
:::

---

## 5. Flujo de ejecución e integración en 6 lenguajes

:::steps
#### 1. Crear `DeviceMesh` y nombrar los ejes
Inicializa `DeviceMesh` sobre el conjunto de GPU disponibles (o *ranks* locales de prueba), por ejemplo con `mesh_shape = [2, 2]` y `dim_names = ["dp_shard", "cp"]`.

#### 2. Asignar disposiciones `DTensor` o acoplar `fully_shard` / módulos paralelos
Conecta mediante el nombre del eje correspondiente `FullyShardedModel` (`fully_shard`) para fragmentado de datos, `ColwiseParallelLinear`/`RowwiseParallelLinear` para capas lineales grandes, `RingAttentionCp` o `UlyssesAllToAllCp` para secuencias ultralargas y `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher` para MoE.

#### 3. Solapamiento en flujos asíncronos y ejecución del paso
Usa `CommStreamPool` para solapar el `AllGather` de la siguiente unidad con el cómputo de la actual y actualiza el optimizador con los gradientes fragmentados recibidos tras `ReduceScatter`. Si hace falta, acumula varios microlotes con `no_sync` y sincroniza solo al final.

#### 4. Control con la misma ABI desde 6 lenguajes de desarrollo
A través de la ABI C99 (`synop_c_dist.h`), `DeviceMesh`, `DTensor`, `FullyShardedModel` (FSDP2/HSDP), `MagiSparseDispatchPlan`, `ZigZagRingAttentionCp`, `ZeroBubblePpSchedule`, `DualPipeSchedule` y `AutoShardingPropagator` son invocables de forma idéntica desde **Rust · Python (`synop.dist`) · TypeScript (`synop-node`) · C99/C++20 (`synop/dist.hpp`) · C#/Unity (`SynOP.Dist`) · Java 23 (`rs.synop.dist`)**.
:::

---

## 6. Paralelismo especializado más allá de LLM y fragmentado automático

Además del 5D clásico orientado a lenguaje (DP/TP/PP/CP/EP), `synop-dist` incluye estrategias para generación multimodal, visión, plegamiento de proteínas, *serving* a gran escala y distribución automática.

- **Entrenamiento y *serving* LLM de nueva generación (`llm_parallel.rs`, `spmd.rs`)**:
  - **`ZigZagRingAttentionCp` y `HybridUlyssesRingCp` (0 D2H)**: ofrece un anillo simétrico `(i, 2P-1-i)` que equilibra a `1.0x` el desequilibrio de FLOP de la máscara causal, y un CP híbrido 2D (USP) que combina `Ulysses` intranodo (NVLink) × `Ring` internodo (IB).
  - **`Interleaved1F1BSchedule` · `ZeroBubblePpSchedule` (`ZB-H1/H2`) · `DualPipeSchedule`**: divide el *backward* en gradiente de entrada (`B`) y de pesos (`W`) para rellenar la burbuja del *pipeline*, o solapa F y B en *pipelines* bidireccionales.
  - **`AsyncTensorParallelLinear` (0 D2H)**: solapa `all_reduce_async` en `CommStreamPool` con GEMM por mosaicos de salida.
  - **`PdDisaggregationCoordinator` y `DpAttnEpFfnRouter`**: soporta separación de pools de *ranks* Prefill/Decode (transferencia de KV paginado) y enrutamiento híbrido Attention-DP + MoE-EP.
  - **`SpmdEnv`, `TcpStore` y `librccl.so` de AMD**: analiza variables de entorno `torchrun`/SLURM, provee *rendezvous* TCP clave-valor en Rust puro (`barrier`, intercambio `NcclUniqueId` de 128 B) y carga dinámica tanto de NVIDIA `libnccl.so.2` como de AMD `librccl.so`.
- **Paralelismo específico para dominios no-LLM (`domain_parallel.rs`, todo 0 D2H)**:
  - **Generación por difusión, vídeo y audio**: `CfgParallelExecutor` (ejecución paralela en 2 *ranks* para ramas condicionada y no condicionada) y `DistriFusionPatchCache` (reutiliza caché del paso de *denoising* previo solapando `all_gather_async` en segundo plano).
  - **Visión, VAE 3D de vídeo y PDE científicas**: `SpatialHaloExchange` (intercambia en anillo P2P únicamente las franjas de borde `halo_width` de los mosaicos espaciales, con relleno 0 en bordes globales).
  - **Plegamiento de proteínas (pares `[B, L, L, C]`)**: `DynamicAxialParallelPair` (alterna fragmentado por filas ↔ por columnas con `AllToAll` para reducir la memoria $O(L^2)$ a $1/P$).
  - **Multimodal y RLVR**: `ModalityMeshPlanner` (submallas asimétricas por modalidad) y `RolloutLearnerResharder` (refragmentado directo mediante `DTensor::redistribute` entre *learner* y trabajadores de *rollout*).
- **Propagación automática de fragmentado en grafos (`auto_parallel.rs`)**: `AutoShardingPropagator` junto con `InterconnectCostModel` (modelo de ancho de banda y latencia NVLink vs. IB) propaga automáticamente `Placement` sobre nodos SSA (`MatMul`, `Elementwise`, `Softmax`, `LayerNorm`, `Attention`, `ConvSpatial`) e inserta `AllGather`/`AllReduce`/`ReduceScatter`/`AllToAll`/`HaloExchange` únicamente en los puntos de mínima comunicación.

---

## 7. Limitaciones y precauciones actuales

- **Ruta de retorno de `PipelineSchedule1F1B::execute_1f1b`**: `RingAttentionCp`, `ZigZagRingAttentionCp`, `HybridUlyssesRingCp`, `UlyssesAllToAllCp`, `MoEAllToAllDispatcher`, `AsyncTensorParallelLinear`, la ruta de dispositivo de `FSDP2`, `CfgParallelExecutor`, `DistriFusionPatchCache`, `SpatialHaloExchange` y `DynamicAxialParallelPair` soportan ejecución residente en dispositivo 0-D2H. Sin embargo, el retorno host `Vec<Vec<Vec<f32>>>` de `PipelineSchedule1F1B::execute_1f1b` y la ruta `CpuOffloadPolicy::PinnedHost` de `FSDP2` pasan intencionalmente por memoria de host.
- **Requisitos para validación física NCCL/RCCL multi-GPU**: las pruebas de consistencia de 4 *ranks* basadas en `InProcessCollectiveBackend` (21 suites) se verifican también en entorno CPU, pero la verificación real de comunicación NVLink/PCIe y multinodo con `NcclCollectiveBackend` requiere al menos 2 GPU físicas y `libnccl.so.2` (o `librccl.so`) en el host.

---

:::details Especificación de implementación (comunicación · complejidad de memoria · ciclo de vida de `FSDP2`)
**1. Perfil de memoria y comunicación por estrategia distribuida** (parámetros $\Psi$, longitud de secuencia $S$, dimensión oculta $D$, lote $B$, tamaño de eje $N$):

| Estrategia | Memoria de parámetros | Memoria de activación/KV | Comunicación principal por capa/paso |
| :--- | :--- | :--- | :--- |
| **`DDP`** | $\Psi$ (replicado) | $O(B/N)$ | `AllReduce` por paso: $2\Psi$ |
| **`FSDP2` (ZeRO-3)** | $\Psi / N$ | $O(B/N)$ | `AllGather` + `ReduceScatter` por paso: $3\Psi$ (con refragmentado) |
| **`TP` + `SP` / `AsyncTP`** | $\Psi / N$ | $O(S/N)$ | `AllGather` + `ReduceScatter` por capa: $4 B S D$ (solapado por mosaico en `AsyncTP`) |
| **`ZigZagRing` / `2D Hybrid CP`** | — | KV $O(S/N)$ | Carga causal balanceada 1.0x / `Ulysses` intranodo × `Ring` internodo |
| **`MoE EP` (0 D2H)** | expertos $\Psi_E / N$ | tokens Top-$k$ | `AllToAll` Dispatch + Combine: $2 k B S D$ (ahorro factor $r/D$ en `LatentMoE`) |
| **`ZeroBubble` / `DualPipe PP`** | $\Psi / P$ | $\le P$ microlotes residentes | División `B`/`W` o solapamiento bidireccional minimizando la burbuja |
| **`CFG` / `DistriFusion` / `Halo` / `DAP`** | variable según dominio | mosaico/par $1/N$ | Franja `halo` de borde o 1× `AllToAll`/`AllGather` |

**2. Ciclo de vida de 1 paso en `FSDP2` (`FullyShardedModel`)**:
1. **Prefetch `AllGather`**: reconstruye los parámetros de la siguiente unidad fragmentada en `CommStreamPool` (maestro FP32 → conversión al dtype de cómputo de `MixedPrecisionPolicy`).
2. **Forward**: ejecuta el *forward* de la unidad con los pesos reconstruidos; si `ReshardAfterForwardPolicy::Always`, libera de inmediato para recuperar VRAM.
3. **Backward + `ReduceScatter`**: re-`AllGather` si es necesario antes del *backward* → cálculo de gradientes locales → `ReduceScatter` para que cada *rank* reciba solo los gradientes de su fragmento.
4. **Paso de optimizador fragmentado**: en `ShardStorage::Device` ejecuta `adamw_step` residente en GPU; en `ShardStorage::HostOffload` actualiza el maestro FP32 sobre el fragmento en CPU de host.
:::
