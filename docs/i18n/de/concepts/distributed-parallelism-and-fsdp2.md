# Verteilte Parallelisierung mit `DeviceMesh` und `FSDP2`

:::tldr
- **Gelöstes Problem** | Speichergrenzen beim Training und bei der Inferenz von riesigen Modellen, ultralangen Kontexten und spärlichen MoE-Netzen über dem `VRAM` einer einzelnen GPU sowie die Komplexität, Kommunikationsgruppen und Tensoraufteilungen je Parallelisierungsstrategie (`DP`/`FSDP`/`TP`/`CP`/`EP`/`PP`) manuell zu verheddern.
- **Integriertes Design** | `synop-dist` kombiniert auf einem N-dimensionalen Prozessgitter **`DeviceMesh`** und verteilten Platzierungsspezifikationen **`DTensor`** (`Shard`·`Replicate`·`Partial`) orthogonal **FSDP2/HSDP**, **Tensor/Sequence Parallel**, **Ring & Ulysses Context Parallel** (0-D2H), **MoE Expert Parallel**, **1F1B Pipeline Parallel** und **MagiSparse CP** nach Achsen.
- **Laufzeit · Sprachunterstützung** | Lädt `libnccl.so.2` ohne Hersteller-SDK-Linking per Laufzeit-`dlopen` (`NcclCollectiveBackend`), fällt in CPU-/Testumgebungen automatisch auf `InProcessCollectiveBackend` zurück und lässt sich über dieselbe API aus **6 Host-Sprachen (Rust·Python·TypeScript·C99/C++20·C#/Unity·Java 23)** steuern.
:::

---

## 1. Wichtige Grundbegriffe vorab

- **Kollektive Kommunikation (Collective Communication)**: Grundlegende Kommunikationsoperationen zum Austauschen und Reduzieren von Tensoren zwischen mehreren GPUs (Ranks).
  - **`AllReduce`**: Summiert (oder mittelt) Tensoren aller Ranks und liefert allen dasselbe Ergebnis (`DDP`, `Rowwise TP`).
  - **`AllGather`**: Sammelt Shards aller Ranks ein, um den vollständigen Tensor wiederherzustellen (`FSDP2` vor dem Forward, `SP`-Eingabewiederherstellung).
  - **`ReduceScatter`**: Summiert Tensoren über alle Ranks und verteilt das Ergebnis zugleich wieder als Shards an jeden Rank (`FSDP2`-Gradientenaufteilung im Backward).
  - **`AllToAll`**: Überträgt zwischen jedem Rank-Paar unterschiedliche Datenblöcke 1:1 über Kreuz (`Ulysses CP`, `MoE EP`).
  - **`Send / Recv (P2P)`**: Punkt-zu-Punkt-Übertragung von Aktivierungen oder KV-Blöcken zwischen benachbarten Ranks (`Ring Attention CP`, `1F1B Pipeline`).
- **`DeviceMesh` und `DTensor`**:
  - **`DeviceMesh`**: Ordnet eine GPU-Menge als **N-dimensionales Gitter** wie `(dp, tp)` oder `(dp_replicate, dp_shard, cp, tp)` an und legt für jede Achse (`axis`) eine eigene Kommunikationsgruppe (`MeshAxisGroup`) an.
  - **`DTensor`**: Deklariert über **`Placement::Shard(dim)`**, **`Placement::Replicate`** oder **`Placement::Partial`**, wie ein globaler Tensor auf den Achsen des `DeviceMesh` verteilt liegt; `redistribute()` erzeugt die nötige Übergangskommunikation automatisch.
- **Die 5 Parallelisierungsachsen (`5D Parallelism`)**:
  - **`DP` / `FSDP2` / `HSDP`**: Verteilt Daten; **`FSDP2`** (ZeRO-3) zerlegt zusätzlich Parameter, Gradienten und Optimizer-Zustand durch die Rank-Anzahl $N$ und ruft erst unmittelbar vor der Berechnung `AllGather` auf. **`HSDP`** ist ein 2D-Hybrid mit Sharding innerhalb eines Knotens (`dp_shard`) und Replikation zwischen Knoten (`dp_replicate`).
  - **`TP` (Tensor Parallel) & `SP` (Sequence Parallel)**: Teilt Ausgabespalten (`Colwise`) bzw. Eingabezeilen (`Rowwise`) von Matrixmultiplikationen über GPUs auf; in LayerNorm-/Dropout-Abschnitten werden Aktivierungen entlang der Sequenzachse gesplittet, um Duplikate zu vermeiden.
  - **`CP` (Context Parallel)**: Verteilt ultralange Sequenzen für die Attention auf mehrere GPUs. **`RingAttentionCp`** rotiert KV-Blöcke im Ring und kombiniert sie per `LSE`; **`UlyssesAllToAllCp`** tauscht per `AllToAll` Sequenz- gegen Head-Sharding für lokale FlashAttention.
  - **`EP` (Expert Parallel)**: Verteilt die Experten eines MoE-Modells auf verschiedene GPUs und sendet Token per `AllToAll` zur zuständigen GPU.
  - **`PP` (Pipeline Parallel, `1F1B`)**: Teilt Modellschichten auf Pipeline-Stages auf; der Ablauf `1 Forward – 1 Backward` begrenzt die gleichzeitig im Speicher gehaltenen Microbatches auf höchstens die Anzahl der Stages $P$.

---

## 2. Das Problem und das N-dimensionale Design von SynOP

Einzelimplementierungen von Parallelisierungsstrategien führen typischerweise zu zwei Engpässen:
1. **Kombinatorische Komplexität**: Wenn `FSDP2`, `TP`, `Ring CP` und `MoE EP` gleichzeitig laufen, werden manuelle `world_rank`-Berechnungen und NCCL-Kommunikator-Splits schnell fehleranfällig.
2. **Stalls durch Host-Umwege**: Werden Tensoren vor oder nach der Kommunikation zum Packen oder Mergen auf die CPU geholt (`.to_f32_vec`), verpuffen NVLink-Bandbreite und Überlappung von Berechnung und Kommunikation.

In `synop-dist` referenziert jedes Parallelisierungsmodul ausschließlich **Achsennamen des `DeviceMesh` (`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`)**; zudem laufen `RingAttentionCp`, `UlyssesAllToAllCp` und der Device-Pfad von `FSDP2` komplett **0-D2H Device-resident** über `sdpa`, `cascade_merge_lse` und `permute_nd`.

| Parallelisierungsachse | Zentrale Typen (`synop-dist`) | Hauptkommunikation | Speichereinsparung / Wirkung |
| :--- | :--- | :--- | :--- |
| **Gitter · verteilter Tensor** | `DeviceMesh`, `DTensor`, `Placement` | `redistribute()` | Automatische N-dimensionale Gruppenbildung und Übergänge zwischen `Shard`/`Replicate`/`Partial` |
| **Daten · Sharding (`dp`)** | `DdpGroup`, `FullyShardedModel` (`fully_shard`, `FSDP2`/`HSDP`) | `AllGather` + `ReduceScatter` | Parameter, Gradienten und Optimizer-Zustand $1/N_{\text{shard}}$; unterstützt `ReshardAfterForward` · `CpuOffloadPolicy` |
| **Tensor · Sequenz (`tp`)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | `AllReduce` oder `AllGather`/`ReduceScatter` (SP) | Teilt Gewichte und Aktivierungen einzelner Schichten auf |
| **Kontext (`cp`)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | `send_recv_ring` oder `AllToAll` | **0-D2H Device-resident** (`sdpa` + `cascade_merge_lse` + `permute_nd`); überspringt zukünftige KV-Blöcke bei kausaler Maskierung |
| **Experten (`ep`)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | `AllToAll` (Dispatch + Combine) | Verteilt Expertengewichte; komprimiertes Latent-EP (`LatentMoE`) senkt das Kommunikationsvolumen bis um Faktor 4 |
| **Pipeline (`pp`)** | `PipelineSchedule1F1B` (`Warmup → Steady 1F1B → Cooldown`) | P2P-Stage-Übergabe | Garantiert höchstens $\le P$ gleichzeitig residente Aktivierungen |

---

## 3. Kernarchitektur

:::cards
@card [N-dimensionales Gitter · `DTensor`] `mesh.rs` · `dtensor.rs`
`DeviceMesh` erzeugt Prozessgitter beliebiger Dimensionalität wie `(dp_replicate, dp_shard, cp, tp)` inklusive Subgruppen je Achse; `DTensor` prüft und vollzieht sämtliche `Placement`-Wechsel inklusive ungleichmäßigem Sharding.

@card [FSDP2- & HSDP-Engine] `fsdp2.rs`
Stellt mit `FullyShardedModel` das Äquivalent zu PyTorch 2.x `fully_shard` bereit. Unterstützt `MixedPrecisionPolicy`, `ReshardAfterForwardPolicy`, asynchrone Überlappung per `CommStreamPool`, Gradient-Bucket-Coalescing, `no_sync`-Akkumulation und optionales `CpuOffloadPolicy`.

@card [Device-residentes CP · TP · EP · PP] `parallel.rs` · `magisparse.rs`
Liefert `RingAttentionCp` (Ring-KV-Rotation + `sdpa` + `cascade_merge_lse`), `UlyssesAllToAllCp` (Rank-5 `permute_nd` + `AllToAll` + `sdpa`), `Colwise/RowwiseParallelLinear`, `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher`, `PipelineSchedule1F1B` und `MagiSparseCpEngine` als frei kombinierbare Bausteine.

@card [Dynamisches NCCL · Zero-SDK-Backend] `nccl_sys.rs` · `backend.rs`
Lädt `libnccl.so.2` ohne NCCL-Header oder statisches Linken erst zur Laufzeit per `dlopen` in `NcclApiVTable`. In lokalen/CI-Umgebungen ohne mehrere GPUs sichert `InProcessCollectiveBackend` hinter derselben `CollectiveBackend`-Schnittstelle die bitgenaue Korrektheit ab.
:::

```mermaid
flowchart TD
    subgraph MESH["1. N-dimensionales Gitter und Tensor-Spezifikation"]
        DM["DeviceMesh<br/>(dp_replicate × dp_shard × cp × tp × ep × pp)"]:::copper
        DT["DTensor (Placement: Shard · Replicate · Partial)"]:::copper
    end

    subgraph STRAT["2. Kombinierbare Parallelisierungsmodule (synop-dist)"]
        FSDP["FSDP2 / HSDP (fully_shard)<br/>AllGather · ReduceScatter · Prefetch"]:::teal
        TP["Tensor / Sequence Parallel<br/>Colwise · Rowwise · SP"]:::teal
        CP["Context Parallel (0 D2H)<br/>RingAttentionCp · UlyssesAllToAllCp · MagiSparse"]:::teal
        EP["Expert & Pipeline Parallel<br/>MoEAllToAll · LatentMoE · 1F1B PP"]:::teal
    end

    subgraph BACK["3. Dynamisches Collective-Backend (Zero-SDK)"]
        NCCL["NcclCollectiveBackend<br/>Laufzeit-dlopen(libnccl.so.2) + CommStreamPool"]:::copper
        INP["InProcessCollectiveBackend<br/>Lokale CPU-Paritätsprüfung"]:::copper
    end

    DM --> DT --> FSDP & TP & CP & EP
    FSDP & TP & CP & EP --> NCCL & INP
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
@col bad Manuelle Kommunikationsgruppen + statische NCCL-Build-Abhängigkeit
- Jede Kombination aus `DDP`/`FSDP`/`TP`/`CP` verstreut Rank-Berechnungen und Prozessgruppen-Splits quer durch den Modellcode.
- Fehlt das CUDA-/NCCL-SDK auf dem Build-Rechner, scheitern Cross-Compiles oder reine CPU-Testbuilds.
- Zieht der verteilte Wrapper Tensoren zum Packen oder für Attention über die CPU, bricht die Multi-GPU-Skalierung ein.

@col good SynOP `DeviceMesh` + 0-D2H-Komposition + dynamisches NCCL
- Alle Parallelisierungsmodule werden orthogonal über Achsennamen des `DeviceMesh` (`"dp_shard"`, `"tp"`, `"cp"`, `"ep"`, `"pp"`) kombiniert.
- Das Laden von `libnccl.so.2` per Laufzeit-`dlopen` bewahrt das Prinzip **ein Binary, 0 Hersteller-SDKs**; gleichzeitig prüft `InProcessCollectiveBackend` die numerische Parität aller Strategien lokal auf der CPU.
- `RingAttentionCp`, `UlyssesAllToAllCp` und `FSDP2` (Device-Pfad) laufen über `sdpa`, `cascade_merge_lse` und `permute_nd` **ohne Host-Umweg** direkt auf dem Gerät.
:::

---

## 5. Ausführungsablauf und Integration in 6 Host-Sprachen

:::steps
#### 1. `DeviceMesh` erstellen und Achsen benennen
Für die verfügbaren GPUs (oder lokalen Test-Ranks) wird ein `DeviceMesh` beispielsweise mit `mesh_shape = [2, 2]` und `dim_names = ["dp_shard", "cp"]` initialisiert.

#### 2. `DTensor`-Platzierung oder `fully_shard` / Parallelisierungsmodule anhängen
Über die jeweiligen Achsennamen werden `FullyShardedModel` (`fully_shard`) für Daten-Sharding, `ColwiseParallelLinear`/`RowwiseParallelLinear` für große lineare Schichten, `RingAttentionCp` oder `UlyssesAllToAllCp` für ultralange Sequenzen sowie `MoEAllToAllDispatcher`/`LatentMoEAllToAllDispatcher` für MoE angebunden.

#### 3. Asynchrone Stream-Überlappung und Schrittausführung
`CommStreamPool` überlappt das `AllGather` der nächsten Einheit mit der Berechnung der aktuellen; nach dem Backward aktualisiert der Optimizer nur den per `ReduceScatter` empfangenen Gradienten-Shard. Bei Bedarf akkumuliert `no_sync` mehrere Microbatches vor einer abschließenden Synchronisierung.

#### 4. Einheitliche Steuerung über die ABI in 6 Host-Sprachen
`DeviceMesh`, `DTensor`, `FullyShardedModel` (FSDP2/HSDP), `MagiSparseDispatchPlan`, `ZigZagRingAttentionCp`, `ZeroBubblePpSchedule`, `DualPipeSchedule`, `AutoShardingPropagator` und weitere APIs von `synop-dist` lassen sich über die C99-ABI (`synop_c_dist.h`) identisch in **Rust · Python (`synop.dist`) · TypeScript (`synop-node`) · C99/C++20 (`synop/dist.hpp`) · C#/Unity (`SynOP.Dist`) · Java 23 (`rs.synop.dist`)** verwenden.
:::

---

## 6. Domänenspezifische Parallelisierung jenseits von LLMs und Auto-Sharding

Zusätzlich zum klassischen 5D-Schema (DP/TP/PP/CP/EP) bietet `synop-dist` Strategien für multimodale Generierung, Vision, Proteinfaltung, Groß-Serving und automatische Verteilung.

- **LLM-Training und -Serving der nächsten Generation (`llm_parallel.rs`, `spmd.rs`)**:
  - **`ZigZagRingAttentionCp` & `HybridUlyssesRingCp` (0 D2H)**: Der symmetrische ZigZag-Ring `(i, 2P-1-i)` gleicht das FLOP-Ungleichgewicht kausaler Masken auf `1.0x` aus; 2D-Hybrid-CP (USP) koppelt knoteninternes `Ulysses` (NVLink) mit knotenübergreifendem `Ring` (IB).
  - **`Interleaved1F1BSchedule` · `ZeroBubblePpSchedule` (`ZB-H1/H2`) · `DualPipeSchedule`**: Zerlegt den Backward-Pass in Eingabe- (`B`) und Gewichtsgradienten (`W`), um Pipeline-Bubbles zu füllen, oder überlappt F&B in einer bidirektionalen Pipeline.
  - **`AsyncTensorParallelLinear` (0 D2H)**: Überlappt `all_reduce_async` aus `CommStreamPool` tileweise mit dem GEMM.
  - **`PdDisaggregationCoordinator` & `DpAttnEpFfnRouter`**: Unterstützt getrennte Prefill-/Decode-Pools beim Serving (Übergabe von Paged KV) sowie hybrides Attention-DP + MoE-EP-Routing.
  - **`SpmdEnv` & `TcpStore` + AMD `librccl.so`**: Liest `torchrun`/SLURM-Umgebungsvariablen ein, bietet ein reines Rust-TCP-Key-Value-Rendezvous (`barrier`, Austausch der `128 B` `NcclUniqueId`) und lädt dynamisch NVIDIA `libnccl.so.2` sowie AMD `librccl.so`.
- **Domänenspezifische Parallelisierung abseits von LLMs (`domain_parallel.rs`, komplett 0 D2H)**:
  - **Diffusion-, Video- und Audiogenerierung**: `CfgParallelExecutor` (parallele 2-Rank-Ausführung von conditional/unconditional) und `DistriFusionPatchCache` (Wiederverwendung des vorherigen Denoising-Schritts mit Hintergrund-`all_gather_async`).
  - **Vision, 3D-Video-VAE und wissenschaftliche PDEs**: `SpatialHaloExchange` tauscht nur die `halo_width`-Ränder benachbarter Tiles per P2P-Ring aus und polstert globale Ränder mit 0.
  - **Proteinfaltung (`[B, L, L, C]`-Pair)**: `DynamicAxialParallelPair` schaltet per `AllToAll` zwischen Zeilen- und Spalten-Sharding um und reduziert den $O(L^2)$-Speicher auf $1/P$.
  - **Multimodal & RLVR**: `ModalityMeshPlanner` (asymmetrische Submeshes je Modalität) sowie `RolloutLearnerResharder` (direktes Re-Sharding per `DTensor::redistribute` zwischen Learner und Rollout-Workern).
- **Automatisches Graph-Sharding (`auto_parallel.rs`)**: `AutoShardingPropagator` und `InterconnectCostModel` (NVLink- vs. IB-Bandbreiten- und Latenzmodell) propagieren `Placement` automatisch über SSA-Knoten (`MatMul`, `Elementwise`, `Softmax`, `LayerNorm`, `Attention`, `ConvSpatial`) und fügen `AllGather`/`AllReduce`/`ReduceScatter`/`AllToAll`/`HaloExchange` nur an kommunikationsminimalen Stellen ein.

---

## 7. Aktuelle Einschränkungen und Hinweise

- **Host-Pfad von `PipelineSchedule1F1B::execute_1f1b`**: `RingAttentionCp`, `ZigZagRingAttentionCp`, `HybridUlyssesRingCp`, `UlyssesAllToAllCp`, `MoEAllToAllDispatcher`, `AsyncTensorParallelLinear`, der Device-Pfad von `FSDP2`, `CfgParallelExecutor`, `DistriFusionPatchCache`, `SpatialHaloExchange` und `DynamicAxialParallelPair` laufen vollständig 0-D2H Device-resident. Der Rückgabepfad `Vec<Vec<Vec<f32>>>` von `PipelineSchedule1F1B::execute_1f1b` sowie `CpuOffloadPolicy::PinnedHost` in `FSDP2` nutzen hingegen bewusst den Host-Speicher.
- **Hardwarevoraussetzungen für NCCL-/RCCL-Tests**: Die 4-Rank-Paritätstests (21 Suites) auf Basis von `InProcessCollectiveBackend` laufen vollständig auf der CPU. Für echte Multi-GPU- oder Multi-Node-Kommunikationstests mit `NcclCollectiveBackend` über NVLink/PCIe werden mindestens zwei physische GPUs und eine installierte `libnccl.so.2` (bzw. `librccl.so`) benötigt.

---

:::details Implementierungsspezifikation (Kommunikationsvolumen · Speicherkomplexität · `FSDP2`-Lebenszyklus)
**1. Speicher- und Kommunikationsprofil je Strategie** (Parameterzahl $\Psi$, Sequenzlänge $S$, Hidden-Dimension $D$, Batch $B$, Achsgröße $N$):

| Strategie | Parameterspeicher | Aktivierungs-/KV-Speicher | Hauptkommunikation je Layer/Schritt |
| :--- | :--- | :--- | :--- |
| **`DDP`** | $\Psi$ (repliziert) | $O(B/N)$ | `AllReduce` pro Schritt: $2\Psi$ |
| **`FSDP2` (ZeRO-3)** | $\Psi / N$ | $O(B/N)$ | `AllGather` + `ReduceScatter` pro Schritt: $3\Psi$ (bei Resharding) |
| **`TP` + `SP` / `AsyncTP`** | $\Psi / N$ | $O(S/N)$ | `AllGather` + `ReduceScatter` pro Layer: $4 B S D$ (`AsyncTP` überlappt per Tile) |
| **`ZigZagRing` / `2D Hybrid CP`** | — | KV $O(S/N)$ | `1.0x`-kausaler Lastausgleich / knoteninternes `Ulysses` × knotenübergreifendes `Ring` |
| **`MoE EP` (0 D2H)** | Experten $\Psi_E / N$ | Top-$k$-Token | Dispatch + Combine `AllToAll`: $2 k B S D$ (`LatentMoE` reduziert um Faktor $r/D$) |
| **`ZeroBubble` / `DualPipe PP`** | $\Psi / P$ | $\le P$ residente Microbatches | Minimiert Pipeline-Bubbles über `B`/`W`-Trennung oder bidirektionale Überlappung |
| **`CFG` / `DistriFusion` / `Halo` / `DAP`** | domänenabhängig | $1/N$ Tile/Pair | Rand-`halo`-Slices oder einmaliges `AllToAll`/`AllGather` |

**2. Lebenszyklus eines `FSDP2`-Schritts (`FullyShardedModel`)**:
1. **Prefetch-`AllGather`**: Rekonstruiert die Parameter der nächsten Shard-Einheit über `CommStreamPool` (FP32-Master → Rechen-dtype laut `MixedPrecisionPolicy`).
2. **Forward**: Führt die Einheit mit den rekonstruierten Gewichten aus; bei `ReshardAfterForwardPolicy::Always` werden sie sofort wieder freigegeben, um VRAM zu sparen.
3. **Backward + `ReduceScatter`**: Falls nötig erneutes `AllGather` vor dem Backward → lokale Gradienten berechnen → `ReduceScatter` liefert jedem Rank nur den Gradienten für seinen eigenen Shard.
4. **Sharded Optimizer Step**: `ShardStorage::Device` führt `adamw_step` direkt auf der GPU aus; `ShardStorage::HostOffload` aktualisiert den FP32-Master-Shard auf der CPU.
:::
