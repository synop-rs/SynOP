# Verteilte Parallelität, DeviceMesh und FSDP2

:::tldr
- **Ziel** | N-D-verteiltes Training und Langkontext-Inferenz (`FSDP2`/`HSDP`, `TP`/`SP`, `Ring`- & `Ulysses`-Kontextparallelität, `MoE`-Expertenparallelität, `1F1B`-Pipeline-Parallelität, `MagiSparse` CP) orthogonal über eine einzige `DeviceMesh`- + `DTensor`-Abstraktion kombinieren.
- **Pipeline** | `DeviceMesh` -> `DTensor` (`Shard` / `Replicate` / `Partial`) -> `FullyShardedModel` (`fully_shard`) / `RingAttentionCp` / `UlyssesAllToAllCp` / `MoEAllToAllDispatcher` / `PipelineSchedule1F1B` -> `NcclCollectiveBackend` (dynamisches `dlopen("libnccl.so.2")`) oder `InProcessCollectiveBackend`
- **Garantie** | Keine NCCL-SDK-Abhängigkeit zur Kompilierzeit, geräteresidente 0-D2H-Pfade für `RingAttentionCp`, `UlyssesAllToAllCp` und `FSDP2`-Gerätespeicher sowie volle Parität über 6 Programmiersprachen (`Rust`, `Python`, `TypeScript`, `C99/C++20`, `C#/Unity`, `Java 23`).
:::

---

## 1. Schlüsselbegriffe

- **Kollektive Kommunikation**: Multi-Rank-Synchronisationsprimitive — `AllReduce` (globale Reduktion), `AllGather` (Zusammenführen von Shards zum vollständigen Tensor), `ReduceScatter` (Reduktion und Partitionierung), `AllToAll` (All-to-All-Transposition) sowie Punkt-zu-Punkt-`Send/Recv`.
- **`DeviceMesh` & `DTensor`**: `DeviceMesh` organisiert GPUs in einem N-D-Gitter (z. B. `[dp_replicate, dp_shard, cp, tp]`) mit achsenweisen Kommunikatorgruppen (`MeshAxisGroup`). `DTensor` verfolgt das `Placement` je Achse (`Shard(dim)`, `Replicate`, `Partial`) und automatisiert `redistribute()`.
- **5D-Parallelität**:
  - **`FSDP2` / `HSDP`**: Partitioniert Parameter, Gradienten und Optimiererzustände um den Faktor $1/N_{\text{shard}}$ (`fully_shard`) und führt sie erst unmittelbar vor der Berechnung zusammen.
  - **`TP` / `SP`**: Teilt lineare Schichten spalten- bzw. zeilenweise (`ColwiseParallelLinear`, `RowwiseParallelLinear`) und partitioniert Norm-/Dropout-Aktivierungen entlang der Sequenzlänge.
  - **`CP` (Context Parallel)**: Verteilt lange Sequenzen über GPUs mittels `RingAttentionCp` (KV-Ringrotation + `sdpa` + `cascade_merge_lse`) oder `UlyssesAllToAllCp` (`AllToAll`-Transposition Sequenz↔Köpfe + `sdpa`).
  - **`EP` (Expert Parallel)** & **`1F1B PP`**: Verteilt MoE-Experten über `AllToAll` (`MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher`) und begrenzt gleichzeitige Pipeline-Mikrobatches auf $\le P$ (`PipelineSchedule1F1B`).

---

## 2. Architektur & Ausführung

```mermaid
flowchart TD
    DM["DeviceMesh (N-D-Achsengruppen)"]:::copper --> DT["DTensor (Shard / Replicate / Partial)"]:::copper
    DT --> FSDP["FSDP2 / HSDP (fully_shard)"]:::teal
    DT --> TP["TP / SP (Colwise · Rowwise)"]:::teal
    DT --> CP["CP (0 D2H): RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
    DT --> EP["EP & PP: MoEAllToAll · LatentMoE · 1F1B"]:::teal
    FSDP & TP & CP & EP --> BACK["NcclCollectiveBackend (dlopen) / InProcessCollectiveBackend"]:::copper
```

## 3. Aktuelle Einschränkungen

- `RingAttentionCp`, `UlyssesAllToAllCp`, `FSDP2`-Gerätespeicher und `TP` laufen mit 0 D2H direkt auf dem Gerät; die Paketverpackung von `MoEAllToAllDispatcher` und die Gradientenakkumulation von `PipelineSchedule1F1B` durchlaufen derzeit noch Host-Puffer.
- Eine reale Multi-GPU-NCCL-Validierung erfordert $\ge 2$ physische CUDA-GPUs und `libnccl.so.2` auf dem Host; CPU-Paritätstests auf einer Maschine laufen auf `InProcessCollectiveBackend`.
