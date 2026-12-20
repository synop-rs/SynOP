# Eager `Tape` vs. statischer SSA-`IrGraph`

:::tldr
- **Ziel** | Dynamische Reverse-Mode-`Tape`/VJP-Ausführung in `synop-autograd` mit der kompilierten statischen SSA-`IrGraph`-Ausführung in `synop-graph` vergleichen.
- **Pipeline** | `GraphTracer` -> `IrGraph` -> `dce_pass` -> `cse_pass` -> `fusion_pass` -> `MemoryPlanner` -> `GraphExecutor` (`capture_cuda_graph` / `replay_cuda_graph`)
- **Garantie** | `#![forbid(unsafe_code)]` in ganz `synop-graph`, gierige Best-Fit-Wiederverwendung statischer Slots ohne Allokationen pro Schritt und Single-Launch-`CUgraphExec`-Replay.
:::

---

## 1. Zwei Ausführungsmodelle in SynOP

Dynamisches Reverse-Mode-Autodiff zeichnet Operationen während ihrer Ausführung auf, was Debugging im Python-Stil und beliebigen Kontrollfluss einfach macht. Kompilierte statische Graphen frieren die Berechnung in einem Arena-basierten SSA-DAG ein, bevor Optimierungspässe, Speicherplanung und Kernel-Fusion laufen.

SynOP führt beide Engines als gleichwertige Schichten. Nutzen Sie `Tape` beim Prototyping unregelmäßigen Kontrollflusses und kompilieren Sie stationäre Trainings- oder Inferenzschleifen anschließend in `IrGraph` und `GraphExecutor`.

:::cards
@card [EAGER] `Tape` &amp; `TrackedTensor` (`synop-autograd`)
Zeichnet `TapeNode`-Einträge dynamisch im Forward-Durchlauf auf und durchläuft sie per `backward_from_loss()` oder `backward()` rückwärts, um `GradStore` zu befüllen. Unterstützt dynamische Verzweigungen und implizite VJPs (`implicit_vjp`) ohne Kompilierungsschritt.

@card [STATISCHE IR] `IrGraph` (`synop-graph/src/ir.rs`)
Speichert eine dichte Arena aus `ValueId`, `NodeId`, `ValueMeta` und `IrOp` mit Checkpoint-Gruppen und Rematerialisierungsepochen. Wird direkt mit `GraphBuilder` erstellt oder über `GraphTracer` und `TracedTensor` aufgezeichnet.

@card [PASSES] Compiler-Pipeline (`passes.rs`)
`optimize_graph` führt `DCE -> CSE -> Fusion -> DCE` (`dce_pass`, `cse_pass`, `fusion_pass`) aus. `optimize_graph_general` setzt stattdessen `general_fusion_pass` mit `FusionPolicy` ein, um `FusedRegionIr`-Teilgraphen zu erzeugen.

@card [RUNTIME] `GraphExecutor` (`executor.rs`)
Führt `MemoryPlanner::plan` einmalig in `compile()` oder `compile_jit()` aus, um `input_buffers`, `slot_buffers` und `output_buffers` vorab zu allozieren. Bettet optional `InGraphAdamWState` ein und wiederholt den gesamten Schritt über `capture_cuda_graph()` und `replay_cuda_graph()`.
:::

```mermaid
flowchart TD
    subgraph EAGER["Dynamischer Reverse-Mode (synop-autograd)"]
        FWD["Forward-Op-Ausführung<br/>TrackedTensor"]:::copper
        TAPE["Tape (Vec&lt;TapeNode&gt;)<br/>Pro Schritt aufgezeichnet"]:::copper
        BWD["backward_from_loss() / backward()<br/>GradStore-VJP-Durchlauf"]:::copper
    end

    subgraph STATIC["Kompilierter statischer SSA-Graph (synop-graph)"]
        TR["GraphBuilder / GraphTracer<br/>IrGraph (ValueId + NodeId + IrOp)"]:::teal
        AD["Statisches Graph-Autodiff<br/>build_ce_backward_graph() / build_mse_backward_graph()"]:::teal
        OPT["optimize_graph()<br/>DCE -&gt; CSE -&gt; Fusion -&gt; DCE"]:::teal
        MEM["MemoryPlanner::plan()<br/>Best-Fit Linear-Scan-Slots"]:::teal
        EXEC["GraphExecutor<br/>Vorallozierte Puffer + CudaGraphExec"]:::teal
    end

    FWD --> TAPE --> BWD
    TR --> AD --> OPT --> MEM --> EXEC
    EXEC -->|"replay_cuda_graph()"| EXEC
```

---

## 2. Dynamisches `Tape` vs. kompilierter `IrGraph`

Ein Eager-`Tape` zahlt Dispatch-, Allokations- und Launch-Overhead bei jeder Operation jedes Schritts. Da die Engine künftige Knoten vor der Ausführung des aktuellen nicht einsehen kann, lässt sich weder `Add + RmsNorm` verschmelzen noch ein Zwischenpuffer statisch wiederverwenden.

Ein statischer `IrGraph` überblickt den gesamten DAG vorab. Er entfernt tote Knoten, dedupliziert reine Ausdrücke, verschmilzt speicherlimitierte Sequenzen zu einzelnen Fused-Kerneln und packt Zwischentensoren in wiederverwendbare Slots, bevor der erste Schritt startet.

:::compare
@col bad Dynamisches Reverse-Mode-`Tape` (Eager)
- Alloziert in jedem Forward-Schritt `TapeNode`-Einträge und Zwischenpuffer neu.
- Startet jeden Kernel einzeln vom Host aus und macht Launch-Latenz bei kleinen Tensoren sichtbar.
- Kann Lebensdauern über Operationen hinweg nicht global beweisen; der Spitzen-Aktivierungsspeicher liegt nahe der Summe aller gespeicherten Tensoren.
- Interpretiert dieselbe Op-Sequenz in jeder Iteration erneut ohne Fusion oder Graph-Replay.

@col good Statischer SSA-`IrGraph` + `GraphExecutor`
- Führt `dce_pass` (Reverse-DFS ab `graph.outputs`), epochenbegrenztes `cse_pass` und `fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`) aus.
- Berechnet `[def_step, last_use_step]`-Intervalle im `MemoryPlanner`, um `SlotSpec`-Puffer ohne Allokationen pro Schritt wiederzuverwenden.
- Erstellt statische Backward-Graphen (`build_ce_backward_graph`, `build_mse_backward_graph`) mit Checkpoint-Rematerialisierung vor der Optimierung.
- Zeichnet Forward, Backward und optionales In-Graph-`AdamW` in ein einziges `CudaGraphExec` auf, gestartet durch `cuGraphLaunch`.
:::

---

## 3. Vom Tracing bis zum Single-Launch-CUDA-Graph-Replay

`GraphExecutor::compile()` friert die Graphstruktur ein und führt `optimize_graph` aus, sofern `optimize` aktiviert ist. Für CPU-Workloads nutzt `compile_jit()` `optimize_graph_general` und paart `FusedRegionIr`-Knoten mit `PointsToAliasDb`-Prüfung und nativer `x86_64`-AVX2+FMA-JIT-Ausgabe.

:::steps
#### 1. SSA-Graph aufzeichnen oder aufbauen
Zeichnen Sie Operationen über `GraphTracer` und `TracedTensor` auf oder erzeugen Sie `IrOp`-Knoten direkt über `GraphBuilder`. Eingaben werden auf `StorageLoc::Input(slot)` abgebildet, trainierbare Gewichte auf `StorageLoc::Param(param_idx)`.

#### 2. Statischen Backward-Graph und Checkpoint-Epochen anhängen
Rufen Sie `build_ce_backward_graph` oder `build_mse_backward_graph` auf, um statische VJP-Knoten direkt innerhalb desselben `IrGraph` zu erzeugen. Epochen für Aktivierungs-Rematerialisierung tauschen zusätzliche Rechenzeit gegen begrenzten Speicher, bevor Pässe laufen.

#### 3. DCE-, CSE- und Fusion-Pässe ausführen
`optimize_graph` führt `dce_pass`, `cse_pass`, `fusion_pass` und einen abschließenden `dce_pass` aus. Redundante `Add + RmsNorm`-Paare kollabieren zu `FusedAddRmsNorm`, und `AddBias + Activation` kollabiert zu `FusedBiasAct`.

#### 4. Statische Pufferslots per Linear-Scan-Färbung planen
`MemoryPlanner::plan` fixiert Eingaben, Parameter und Ausgaben und verfolgt dann `[def_step, last_use_step]` über alle aktiven Rechenknoten in topologischer Reihenfolge. Jedes Zwischenergebnis erhält den kleinsten freien `SlotSpec` mit passendem `ScalarDType`, dessen `slot_free_after < my_def` gilt.

#### 5. Vorab allozieren und optional als CUDA-Graph aufzeichnen
`GraphExecutor` alloziert `input_buffers`, `slot_buffers` und `output_buffers` einmalig während der Kompilierung. Ein Aufruf von `enable_in_graph_adamw()` zieht Optimizer-Updates in den Graphen, und `capture_cuda_graph()` zeichnet ein `CudaGraphExec` für wiederholte `replay_cuda_graph()`-Aufrufe auf.
:::

---

## 4. Referenz für Compiler-Pässe und Typen

:::details Matrix der Kernsymbole in `synop-autograd` und `synop-graph`
| Symbol | Crate / Modul | Rolle / Zentrale Invariante |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` | `synop-autograd/src/tape.rs` | Dynamisches Reverse-Mode-Tape für `TapeNode`-Einträge; befüllt `GradStore`. |
| `IrGraph` / `GraphBuilder` | `synop-graph/src/ir.rs` | Dichte Arena-SSA-IR, indiziert über `ValueId(u32)` und `NodeId(u32)`. |
| `dce_pass` | `synop-graph/src/passes.rs` | Markiert unerreichbare Nicht-Quellknoten per Reverse-DFS ab `graph.outputs` als tot. |
| `cse_pass` | `synop-graph/src/passes.rs` | Kommutative, epochenbegrenzte Deduplizierung über `CseKey`. |
| `fusion_pass` | `synop-graph/src/passes.rs` | Schreibt `Add + RmsNorm -> FusedAddRmsNorm` und `AddBias + Act -> FusedBiasAct` um. |
| `general_fusion_pass` | `synop-graph/src/fusion.rs` | Richtliniengesteuerte DAG-Teilgraphen-Fusion mit Ausgabe von `FusedRegionIr`. |
| `MemoryPlanner::plan` | `synop-graph/src/passes.rs` | Gierige Best-Fit-Linear-Scan-Färbung mit Rückgabe von `naive_intermediate_bytes` vs. `planned_intermediate_bytes`. |
| `GraphExecutor::compile` | `synop-graph/src/executor.rs` | Führt `optimize_graph` aus, baut den `MemoryPlan` und alloziert statische Puffer einmalig vor. |
| `GraphExecutor::compile_jit` | `synop-graph/src/executor.rs` | Führt `optimize_graph_general`, `PointsToAliasDb`-Prüfungen und `x86_64`-AVX2+FMA-W^X-JIT-Vorbereitung aus. |
| `capture_cuda_graph` | `synop-graph/src/executor.rs` | Zeichnet die Stream-Ausführung in `CudaGraphExec` für `cuGraphLaunch`-Replay auf. |
| `InGraphAdamWState` | `synop-graph/src/executor.rs` | Hält `m_bufs`, `v_bufs` und `step_counter` in `GraphExecutor` für verschmolzene Trainingsschritte. |
:::
