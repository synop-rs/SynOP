# Paralelismo distribuido, DeviceMesh y FSDP2

:::tldr
- **Objetivo** | Componer de forma ortogonal entrenamiento distribuido N-D e inferencia de contexto largo (`FSDP2`/`HSDP`, `TP`/`SP`, paralelismo de contexto `Ring` y `Ulysses`, paralelismo de expertos `MoE`, pipeline `1F1B`, `MagiSparse` CP) sobre una única abstracción `DeviceMesh` + `DTensor`.
- **Flujo** | `DeviceMesh` -> `DTensor` (`Shard` / `Replicate` / `Partial`) -> `FullyShardedModel` (`fully_shard`) / `RingAttentionCp` / `UlyssesAllToAllCp` / `MoEAllToAllDispatcher` / `PipelineSchedule1F1B` -> `NcclCollectiveBackend` (`dlopen("libnccl.so.2")` dinámico) o `InProcessCollectiveBackend`
- **Garantía** | Cero dependencia del SDK NCCL en compilación, rutas residentes en dispositivo con 0 D2H para `RingAttentionCp`, `UlyssesAllToAllCp` y almacenamiento en dispositivo `FSDP2`, además de paridad completa en 6 lenguajes de programación (`Rust`, `Python`, `TypeScript`, `C99/C++20`, `C#/Unity`, `Java 23`).
:::

---

## 1. Terminología clave

- **Comunicación colectiva**: primitivas de sincronización multi-rango — `AllReduce` (reducción global), `AllGather` (reunión de fragmentos en un tensor completo), `ReduceScatter` (reducción y particionado), `AllToAll` (transposición todos a todos) y `Send/Recv` punto a punto.
- **`DeviceMesh` y `DTensor`**: `DeviceMesh` organiza las GPU en una malla N-D (p. ej., `[dp_replicate, dp_shard, cp, tp]`) con grupos de comunicadores por eje (`MeshAxisGroup`). `DTensor` rastrea el `Placement` por eje (`Shard(dim)`, `Replicate`, `Partial`) y automatiza `redistribute()`.
- **Paralelismo 5D**:
  - **`FSDP2` / `HSDP`**: particiona parámetros, gradientes y estados del optimizador por $1/N_{\text{shard}}$ (`fully_shard`), reuniéndolos justo a tiempo para el cómputo.
  - **`TP` / `SP`**: divide las capas lineales por columnas o filas (`ColwiseParallelLinear`, `RowwiseParallelLinear`) y particiona las activaciones de normalización/dropout a lo largo de la secuencia.
  - **`CP` (Context Parallel)**: divide secuencias largas entre GPU mediante `RingAttentionCp` (rotación en anillo KV + `sdpa` + `cascade_merge_lse`) o `UlyssesAllToAllCp` (transposición secuencia↔cabezas con `AllToAll` + `sdpa`).
  - **`EP` (Expert Parallel)** y **`1F1B PP`**: distribuye expertos MoE mediante `AllToAll` (`MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher`) y acota los microlotes en vuelo del pipeline a $\le P$ (`PipelineSchedule1F1B`).

---

## 2. Arquitectura y ejecución

```mermaid
flowchart TD
    DM["DeviceMesh (grupos de ejes N-D)"]:::copper --> DT["DTensor (Shard / Replicate / Partial)"]:::copper
    DT --> FSDP["FSDP2 / HSDP (fully_shard)"]:::teal
    DT --> TP["TP / SP (Colwise · Rowwise)"]:::teal
    DT --> CP["CP (0 D2H): RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
    DT --> EP["EP y PP: MoEAllToAll · LatentMoE · 1F1B"]:::teal
    FSDP & TP & CP & EP --> BACK["NcclCollectiveBackend (dlopen) / InProcessCollectiveBackend"]:::copper
```

## 3. Restricciones actuales

- `RingAttentionCp`, `UlyssesAllToAllCp`, el almacenamiento en dispositivo `FSDP2` y `TP` operan con 0 D2H en dispositivo; el empaquetado de paquetes de `MoEAllToAllDispatcher` y la acumulación de gradientes de `PipelineSchedule1F1B` aún atraviesan búferes del host.
- La validación real con NCCL multi-GPU requiere $\ge 2$ GPU CUDA físicas y `libnccl.so.2` en el host; las pruebas de paridad CPU en una sola máquina se ejecutan sobre `InProcessCollectiveBackend`.
