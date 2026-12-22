# Eager-`Tape` vs. statischer SSA-`IrGraph`

:::tldr
- **Gelöstes Problem** | Eager-Autodiff im PyTorch-Stil eignet sich hervorragend für dynamische Verzweigungen und Debugging, verursacht jedoch in jedem Schritt erneut Kernel-Launch-Latenz, Reallokationen temporärer Puffer und Speicher-Roundtrips zwischen Kerneln (HBM-Engpass). Rein statische Graphen sind hingegen empfindlich gegenüber dynamischen Formen (variable Sequenzlängen, Verzweigungen).
- **Integriertes Design** | SynOP lässt die Eager-Engine von `synop-autograd` (Reverse-Mode-`Tape`, Forward-Mode-`DualTensor`, implizites Differenzieren über `ImplicitIftSolver` und `NeuralOdeAdjoint`) und den statischen SSA-Compiler von `synop-graph` (`IrGraph` → `DCE`/`CSE`/`Fusion` → `MemoryPlanner` → `SymbolicJitExecutor`, `TieredJitEngine`, `CudaGraphExec`) auf einem einzigen `DenseTensor` koexistieren.
- **Laufzeit- & Sprachunterstützung** | Durchgehend `#![forbid(unsafe_code)]` für IR, Pässe und Speicherplaner in `synop-graph`, statische Slot-Wiederverwendung mit 0 dynamischen Allokationen pro Schritt, Cache für variable Formen auf Basis von `GuardKey7Layer` sowie gleichwertige Unterstützung in **6 Entwicklersprachen: Rust, Python, TypeScript, C99/C++20, C#/Unity und Java 23**.
:::

---

## 1. Wie bestehende Frameworks Differenzierung umsetzen

Das Autodiff-Design von Deep-Learning-Frameworks hat sich entlang der Achse **„Wird der Graph zur Laufzeit aufgebaut oder vor der Ausführung fixiert?“** entwickelt.

- **PyTorch (dynamisches Autograd → optionale Graph-Kompilierung)**:
  - In der Standardausführung erstellt die C++-`Autograd`-Engine bei jedem Tensor-Operator sofort einen dynamischen Rückwärts-DAG aus `grad_fn`-Knoten und Kanten (Define-by-Run). Python-`if`/`for`-Verzweigungen und Debugger funktionieren unverändert, doch nach `loss.backward()` wird der Graph verworfen, sodass Kernel-Launch-Latenz und Pufferallokationen in jedem Schritt wieder anfallen.
  - Um dies auszugleichen, extrahiert `torch.compile` (TorchDynamo + AOTAutograd + Inductor) Vorwärts- und Rückwärtsdurchlauf gemeinsam für Kernel-Fusion und statische Puffer-Wiederverwendung. Dynamische Formen oder Python-Seiteneffekte führen jedoch zu Graph-Breaks und Rekompilierungs-Overhead.

```mermaid
flowchart LR
    PT1["Vorwärts-Op aufrufen"]:::copper
    PT2["Kernel sofort ausführen"]:::copper
    PT3["Dynamischen grad_fn-DAG aufzeichnen"]:::copper
    PT4["loss.backward() rückwärts ausführen"]:::teal
    PT5["DAG verwerfen & Parameter aktualisieren"]:::slate
    PT6["torch.compile: Dynamo/AOTAutograd-Fusion"]:::teal

    PT1 --> PT2
    PT2 --> PT3
    PT3 --> PT4
    PT4 --> PT5
    PT1 --> PT6
    PT6 --> PT5
```

- **TensorFlow (statischer Graph → Eager-Tape + AutoGraph)**:
  - TensorFlow 1.x deklarierte zunächst einen Berechnungsgraphen (`tf.Graph`) und fügte Rückwärtsoperationen statisch in denselben Graphen ein (Define-and-Run). Das war stark für Deployment und Optimierung, aber umständlich bei dynamischem Kontrollfluss und Debugging.
  - TensorFlow 2.x wechselte zu Eager-Ausführung und `tf.GradientTape` als Standard, während leistungskritische Bereiche über `@tf.function` + AutoGraph in statische Graphen für die XLA-Kompilierung übersetzt werden.

```mermaid
flowchart LR
    TF1["v2: GradientTape betreten"]:::copper
    TF2["Sofort ausführen & auf Tape aufzeichnen"]:::copper
    TF3["tape.gradient() rückverfolgen"]:::teal
    TF4["apply_gradients() aktualisieren"]:::slate
    TF0["v1 / @tf.function"]:::slate
    TF5["Statischen tf.Graph tracen"]:::teal
    TF6["XLA-Kompilierung & Batch-Ausführung"]:::teal

    TF1 --> TF2
    TF2 --> TF3
    TF3 --> TF4
    TF0 --> TF5
    TF5 --> TF6
    TF6 --> TF4
```

- **JAX (funktionales Tracing + `jvp`/`vjp`/`transpose`-Transformationen)**:
  - Zustandslose reine Funktionen werden mit abstrakten Werten (Tracern) durchlaufen, um eine SSA-Zwischenrepräsentation (`Jaxpr`) zu extrahieren. Programmtransformationen wie Forward-Mode (`jvp`), Reverse-Mode (`vjp`) und `transpose` lassen sich für höhere Ableitungen und XLA-Kompilierung frei kombinieren.
  - Im Gegenzug müssen Seiteneffekte, veränderlicher Zustand und datenabhängiger Kontrollfluss über spezielle Primitive wie `lax.cond`/`lax.scan` ausgedrückt werden.

```mermaid
flowchart LR
    JX1["Reine Funktion + Tracer-Eingabe"]:::copper
    JX2["Jaxpr-SSA-IR extrahieren"]:::copper
    JX3["jvp / vjp / transpose-Transformation"]:::teal
    JX4["XLA-HLO-Optimierung & Fusion"]:::teal
    JX5["Kompiliertes Executable aufrufen"]:::slate
    JX6["Neuen Parameter-Baum zurückgeben"]:::slate

    JX1 --> JX2
    JX2 --> JX3
    JX3 --> JX4
    JX4 --> JX5
    JX5 --> JX6
```

| Framework | Standard-Differenzierungsmodell | Zeitpunkt von Graphbau / Differenzierung | Stärken | Typische Kompromisse |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch** | Dynamischer `grad_fn`-DAG (+ `AOTAutograd`) | Laufzeit-Aufzeichnung (Vorab-Extraktion bei `torch.compile`) | Natürliche Verzweigungen & Debugging, Ökosystem | Launch-/Allokationskosten je Schritt, Graph-Breaks bei dynamischen Zweigen |
| **TensorFlow** | `tf.GradientTape` (+ `@tf.function`) | v1 statisch / v2 Laufzeit-Tape & XLA | Statische Produktionsoptimierung, Deployment-Tools | Verhaltensunterschiede zwischen Tape- und `@tf.function`-Pfad |
| **JAX** | `Jaxpr`-Funktionstransformation (`jvp`, `vjp`, `grad`) | Tracing, dann Kompilierung (XLA) | Komposition höherer & Forward-Mode-Ableitungen, starke Fusion | Einschränkung auf reine Funktionen, Rekompilierung bei Formänderung |
| **SynOP** | `Tape`, `DualTensor`, `IFT/ODE` + statischer `IrGraph` | Wahl je nach Einsatzzweck (gemeinsamer `DenseTensor`) | Koexistenz von Eager, statischem Compiler, Forward-Mode & impliziter Differenzierung | Statischer `IrGraph`-Backward-Builder fokussiert auf CE/MSE |

SynOP trennt die Stärken dieser Linien sauber auf und erlaubt den nahtlosen Wechsel zwischen PyTorch-kompatibler dynamischer Forschung bzw. Spezialdifferenzierung (`Tape`, `DualTensor`, `IFT/ODE`) und statischer SSA-Kompilierung mit 0 Allokationen (`IrGraph` + `MemoryPlanner` + `CudaGraphExec`) auf derselben Tensor-Repräsentation.

```mermaid
flowchart LR
    SY1["Einzelner DenseTensor"]:::copper
    SY2["Eager-Pfad: Tape / Dual / IFT"]:::copper
    SY3["Aktualisieren nach VerifiedGrads-Prüfung"]:::slate
    SY4["Statischer Pfad: IrGraph + Bwd-Bau"]:::teal
    SY5["DCE/CSE/Fusion + Slot-Planung"]:::teal
    SY6["CUDA Graph / JIT gebündelt abspielen"]:::slate

    SY1 --> SY2
    SY2 --> SY3
    SY1 --> SY4
    SY4 --> SY5
    SY5 --> SY6
```

---

## 2. Zentrale Begriffe vorab

- **Eager-Autodiff (Define-by-Run)**: Jeder Operator führt seinen Kernel sofort aus und hängt parallel die für den Rückwärtsdurchlauf nötigen Metadaten (`TapeNode`) an ein Tape an. Modelle mit Python-`if`/`for`-Zweigen oder datenabhängiger Struktur lassen sich direkt differenzieren.
- **Reverse-Mode VJP (`Tape`) vs. Forward-Mode JVP (`DualTensor`)**:
  - **Reverse-Mode (VJP)**: Differenziert von einem skalaren Verlust $L$ rückwärts zu allen Parametern (optimal für $\mathbb{R}^N \to \mathbb{R}^1$, Standard im Deep-Learning-Training).
  - **Forward-Mode (JVP)**: Propagiert Wert und Tangentenvektor als Paar $(x, \dot{x})$ (`DualTensor`) gemeinsam vorwärts (unverzichtbar für $\mathbb{R}^1 \to \mathbb{R}^M$, Jacobian-Vektor-Produkte, höhere Ableitungen und physikalische PDEs in PINNs).
- **SSA-IR (Static Single Assignment)**: Eine Zwischenrepräsentation, in der jeder Wert (`ValueId`) genau einmal definiert wird und anschließend unveränderlich ist. Da keine Werte überschrieben werden, lassen sich Dead Code Elimination (`DCE`), Common Subexpression Elimination (`CSE`) und Puffer-Wiederverwendung über Lebensintervalle (`[def_step, last_use_step]`) mathematisch sicher beweisen.
- **Kernel-Fusion**: Fasst aufeinanderfolgende speicherlimitierte Operatoren wie `Add` gefolgt von `RmsNorm` zu einem einzigen Kernel (`FusedAddRmsNorm`, `FusedRegionIr`) zusammen, sodass Zwischentensoren nicht unnötig in den HBM (VRAM) geschrieben und wieder eingelesen werden.
- **Activation Checkpointing / Recomputation**: Speichert im Vorwärtsdurchlauf nicht alle Zwischenaktivierungen, sondern nur Abschnittsgrenzen, und berechnet die Abschnitte im Rückwärtsdurchlauf neu (`begin_checkpoint`/`end_checkpoint`), um den VRAM-Bedarf zu senken.
- **CUDA Graph (`CUgraphExec`)**: Zeichnet Hunderte einzelner GPU-Kernel-Launches einmalig in einem Stream auf (`capture_cuda_graph`) und spielt den gesamten Schritt danach mit einem einzigen `cuGraphLaunch` (`replay_cuda_graph`) ab, wodurch der CPU-Dispatch-Overhead entfällt.

---

## 3. Auftretende Probleme und Lösungsansatz von SynOP

Deep-Learning-Frameworks geraten stets zwischen zwei gegensätzliche Anforderungen:

1. **Engpässe bei reinem Eager-Betrieb (`Tape`)**:
   - Bei kleinen Batches oder Decoding-Schritten übersteigt die CPU-Launch-Latenz die eigentliche GPU-Rechenzeit.
   - Elementweise Operatoren wie `Add → RmsNorm` oder `Bias → GELU` verursachen wiederholte HBM-Zugriffe.
   - Da der nachfolgende Graph bis zum Ausführungsende unbekannt ist, lassen sich Zwischenpuffer nicht global wiederverwenden.
2. **Grenzen rein statischer Graphen**:
   - Bei bedingten Verzweigungen, variablen Sequenzlängen oder Fixpunkt-Iterationen (DEQ/Neural ODE) kommt es bei jeder Formänderung zu einem Rekompilierungssturm.

SynOP löst dies durch **duale Ausführung plus symbolische Wächter-Schicht**:
- Für **Exploration, dynamischen Kontrollfluss und SciML-Differenzierung** stehen `Tape` (Reverse-Mode), `DualTensor` (Forward-Mode & höhere Ableitungen), `ImplicitIftSolver` (implizite Fixpunkt-Differenzierung) und `NeuralOdeAdjoint` (kontinuierliche Rückpropagation) direkt in `synop-autograd` bereit.
- Für **wiederholte Trainings- und Hochdurchsatz-Inferenzschleifen** fixiert `GraphTracer` oder `GraphBuilder` einen SSA-`IrGraph`, der über `optimize_graph` → `MemoryPlanner` → `GraphExecutor` zu **0 Allokationen je Schritt + fusionierten Kerneln + In-Graph-`AdamW` + einzelnem `CUgraphExec`-Replay** kompiliert wird.
- Für **variable Sequenzlängen, Präzisionswechsel und LoRA-Adaptertausch** cachen `SymEngine`, `GuardKey7Layer` (`SymbolicGuardCache`) und `SymbolicJitExecutor` anhand von symbolischen Dimensionen, Präzisions-Epoche und Adapter-Tag, um unnötige Rekompilierungen zu unterbinden.

---

## 4. Wie der Rückwärtsdurchlauf intern tatsächlich verarbeitet wird

Beide Engines setzen dieselbe Kettenregel um, unterscheiden sich aber grundlegend darin, **wann und in welchen Datenstrukturen Gradienten berechnet, akkumuliert und gespeichert werden**.

### 4-1. Laufzeit-Rückwärtsdurchlauf des dynamischen `Tape` (`synop-autograd/src/tape.rs`)
1. **Aufzeichnung im Vorwärtsdurchlauf (`OpRecord`)**: Aufrufe wie `tape.matmul(&a, &b)` oder `tape.sdpa(...)` führen den Kernel sofort aus und hängen `(requires_grad, OpRecord)` an `Tape.nodes: Vec<TapeNode>` an. `OpRecord` speichert nicht den gesamten Graphen, sondern nur die minimal nötigen Eingangs-`NodeId`s und Hilfsstatistiken (z. B. `rstd` bei `RmsNorm` oder `lse` und `o` bei `SDPA`).
2. **Einmaliger VJP-Durchlauf in umgekehrter Reihenfolge**: `backward_from_loss(loss_id)` legt ein `GradStore { grads: Vec<Option<DenseTensor>> }` in Knotenanzahl an, platziert `1.0` am Loss-Knoten und durchläuft `nodes` genau einmal rückwärts (`(0..len).rev()`).
3. **Lokale VJP-Ausführung & Fan-out-Akkumulation**:
   - Liegt am aktuellen Knoten ein Upstream-Gradient $dY$ vor, wird der lokale VJP-Kernel des `OpRecord` sofort ausgeführt (z. B. $dA = dY \cdot B$, $dB = dY^T \cdot A$ für $Y = A B^T$).
   - Wird ein Tensor wie bei Residual-Verbindungen (`x + f(x)`) oder geteilten Gewichten von mehreren Operatoren konsumiert, summiert `GradStore::accumulate()` per `add(ctx, &existing, &grad)` in `grads[target]` auf oder speichert direkt.
4. **Numerisches Sicherheitsgatter**: Nach Abschluss prüft `VerifiedGrads::verify()` über ein 4-Byte-Geräte-Latch auf `NaN`/`Inf`, bevor die Gradienten an `AdamW::step` übergeben werden, sodass beschädigte Gradienten die Gewichte nicht verderben.

### 4-2. Compile-Time-Rückwärtsdurchlauf des statischen SSA-`IrGraph` (`synop-graph/src/autodiff.rs`)
1. **Rückwärtsdurchlauf als SSA-Knoten**: `build_ce_backward_graph` / `build_mse_backward_graph` führen die Differenzierung nicht zur Laufzeit aus, sondern hängen **zur Kompilierzeit Rückwärts-`IrOp`-Knoten (`RmsNormBwd`, `SwiGluBwd`, `CausalSdpaBwd`, `EmbeddingBwd` usw.) direkt hinter den Vorwärts-`IrGraph` an und erzeugen einen gemeinsamen Graphen (`joint: IrGraph`)**.
2. **Statische `grad_map` und explizite `Add`-Knoten**: In umgekehrter topologischer Reihenfolge (`(0..fwd_node_count).rev()`) ordnet `grad_map: HashMap<ValueId, ValueId>` jedem Wert seine Gradienten-`ValueId` zu. Bei Fan-out wird ein expliziter `IrOp::Add`-Knoten in den Graphen eingefügt.
3. **Prinzip der Rekomputations-Epoche (`epoch = g + 1`) beim Checkpointing**:
   - Ist `enable_checkpointing == true`, klont der Rückwärtsdurchlauf beim ersten Betreten eines Checkpoint-Abschnitts `g` dessen Vorwärtsknoten ausgehend von den Grenzwerten (`ValueId`) unter einer neuen Epochennummer (`epoch = g + 1`) in `val_remat_map` und fügt sie unmittelbar vor den Rückwärtsknoten ein.
   - **Warum getrennte Epochen entscheidend sind**: Würde ein nachgelagerter `cse_pass` Vorwärtsdurchlauf (`epoch = 0`) und Neuberechnung (`epoch = g + 1`) zusammenlegen, blieben die Vorwärtsaktivierungen bis zum Ende des Rückwärtsdurchlaufs lebendig und die Speicherersparnis ginge vollständig verloren. SynOPs `cse_pass` dedupliziert **ausschließlich innerhalb derselben Epoche**, sodass Vorwärts-Zwischentensoren früh sterben und der `MemoryPlanner` ihre Slots sofort neu vergibt.
4. **Einheitliche DAG-Optimierung über Forward + Backward + Optimizer**: Da alles in einem einzigen `IrGraph` liegt, entfernt `dce_pass` unbenutzte Zweige vollständig, und `fusion_pass` sowie `MemoryPlanner` nutzen abgelaufene Vorwärts-Slots direkt als Rückwärts-Gradientenpuffer weiter.

### 4-3. Spezielle Differenzierungspfade ohne Tape (`DualTensor`, `IFT`, `Neural ODE`)
- **Forward-Mode `DualTensor`**: Berechnet ohne Rückwärtstape in einem einzigen Vorwärtsdurchlauf sowohl den Wert $y$ als auch die Tangente $\dot{y} = J_f(x)\dot{x}$ (mit `DiffLevelId`-Verschachtelung auch für Ableitungen 2. und höherer Ordnung).
- **Implizite Differenzierung (`ImplicitIftSolver`, `NeuralOdeAdjoint`)**: Das Aufzeichnen sämtlicher Fixpunkt-Iterationen $z^* = f_\theta(z^*, x)$ oder kompletter ODE-Trajektorien würde den Speicher linear zur Schrittzahl sprengen. SynOP löst am Konvergenzpunkt $z^*$ das lineare System des Satzes über implizite Funktionen (IFT) bzw. integriert die kontinuierliche Adjoint-Gleichung rückwärts und erreicht so exakte Gradienten mit $O(1)$-Speicher.

---

## 5. Kernarchitektur

:::cards
- **Eager-Autodiff (`synop-autograd`)** | Reverse-Mode (`Tape`, `TrackedTensor`, `GradStore`, `VerifiedGrads`), Forward-Mode (`DualTensor` mit `DiffLevelId`-Verschachtelung) sowie implizite Differenzierung (`ImplicitIftSolver`, `NeuralOdeAdjoint`, `pinn_pde_derivatives`)
- **Statische SSA-IR & Pässe (`synop-graph`)** | Dichte Arena `IrGraph` (`ValueId`, `NodeId`, `IrOp`), statischer Rückwärtsdurchlauf (`build_ce_backward_graph`, `build_mse_backward_graph`), `DCE → CSE (epochenbegrenzt) → Fusion → DCE`, richtlinienbasierter `general_fusion_pass` (`FusedRegionIr`)
- **Speicherplaner & Aliasing-Prüfung** | `MemoryPlanner::plan` erzielt über Best-Fit-Coloring per linearem Scan auf `[def_step, last_use_step]` genau 0 dynamische Allokationen pro Schritt; `PointsToAliasDb::verify_hazard_free` verhindert Puffer-Überschreibungsfehler vorab
- **Tiered JIT, AOT & CUDA Graph** | `SymbolicJitExecutor` + `GuardKey7Layer` (symbolische Formen, Präzisions-Epoche, LoRA-Tag), `TieredJitEngine` (`x86_64` AVX2+FMA-JIT / PTX- & SPIR-V-Codegen / `SynopModelContainer` AOT v3), `GraphExecutor::capture_cuda_graph` + `InGraphAdamWState`
:::

```mermaid
flowchart TD
    subgraph EAGER["Eager-Engine (synop-autograd)"]
        FWD["Vorwärtsausführung<br/>TrackedTensor / DualTensor"]:::copper
        TAPE["Dynamische Aufzeichnung<br/>Tape(VJP) · ForwardDual(JVP) · IFT/ODE"]:::copper
        BWD["Rückwärtsdurchlauf & Prüfung<br/>GradStore -> VerifiedGrads"]:::copper
    end

    subgraph STATIC["Statischer SSA-Compiler (synop-graph)"]
        TR["Graph-Erstellung<br/>GraphTracer / GraphBuilder -> IrGraph"]:::teal
        AD["Statisches Autodiff & Checkpointing<br/>build_ce/mse_backward_graph + Rekomp.-Epoche"]:::teal
        OPT["Optimierungspässe<br/>DCE -> CSE -> Fusion(FusedRegionIr) -> DCE"]:::teal
        MEM["Speicher & Sicherheitsprüfung<br/>MemoryPlanner(linearer Scan) + PointsToAliasDb"]:::teal
        EXEC["Ausführungs-Backends<br/>GraphExecutor · SymbolicJitExecutor · CudaGraphExec"]:::teal
    end

    FWD --> TAPE
    TAPE --> BWD
    TR --> AD
    AD --> OPT
    OPT --> MEM
    MEM --> EXEC
    EXEC -->|"replay_cuda_graph() / GuardKey7Layer-Cache-Treffer"| EXEC
```

---

## 6. Unterschied zu herkömmlichen Ansätzen

:::compare
- **Reines Eager-`Tape`** | Allokiert in jedem Schritt neue `TapeNode`s und Zwischenpuffer. Da globale Lebensintervalle unbekannt sind, ist der Spitzen-Aktivierungsspeicher hoch; Kernel-Fusion (`Add + RmsNorm`) und ein einzelnes `cuGraphLaunch`-Replay sind nicht möglich.
- **Statischer SSA-`IrGraph` + `SymbolicJitExecutor`** | Führt `optimize_graph` und `MemoryPlanner::plan` einmalig beim Kompilieren aus und reserviert `SlotSpec`-Puffer vorab für 0 dynamische Allokationen je Schritt. Vorwärts-, Rückwärtsdurchlauf und `InGraphAdamWState` werden in einem `CudaGraphExec` gebündelt, während variable Formen durch den symbolischen `GuardKey7Layer`-Cache mit minimaler Rekompilierung abgefangen werden.
:::

---

## 7. Ausführungsablauf und Zuordnung auf 6 Entwicklersprachen

:::steps
1. **Ausführungsmodus wählen**: Für datenabhängigen Kontrollfluss, höhere Ableitungen und PINN/ODE-Forschung werden `Tape`, `DualTensor` oder `ImplicitIftSolver` aus `synop-autograd` direkt ausgeführt.
2. **SSA-Graphen erfassen und statischen Rückwärtsdurchlauf erzeugen**: Für feste Trainings- und Inferenzblöcke erstellt `GraphTracer` (oder `GraphBuilder`) einen `IrGraph`, optional erweitert um `checkpoint`-Grenzen sowie `build_ce_backward_graph`/`build_mse_backward_graph`.
3. **Pässe optimieren und statische Slots planen**: `GraphExecutor::compile()` (oder `compile_jit()` für CPU-Fusion) führt `DCE → CSE → Fusion → DCE` und `MemoryPlanner::plan` aus, allokiert `input_buffers`, `slot_buffers` und `output_buffers` einmalig vorab und prüft Speicher-Hazards über `PointsToAliasDb`.
4. **In-Graph-Optimizer & CUDA-Graph-Replay**: In Trainingsschleifen integriert `enable_in_graph_adamw()` auch den Optimizer-Schritt in den Graphen, sodass `capture_cuda_graph()` → `replay_cuda_graph()` wiederholt ausgeführt werden kann. Für das Deployment friert `TieredJitEngine::freeze_to_aot_v3_bytes()` den Graphen in `SynopModelContainer` ein.
5. **Gleichwertiger Aufruf aus 6 Programmiersprachen**: `Tape`, `AdamW`, `GraphBuilder`, `IrGraph`, `GraphExecutor` und `SymbolicJitExecutor` sind über die C99-ABI (`synop_c_autograd.h`, `synop_c_graph.h`) in **Rust, Python (`synop.autograd`, `synop.graph`), TypeScript (`synop-node`), C99/C++20 (`synop/graph.hpp`), C#/Unity (`SynOP.Graph`) und Java 23 (`rs.synop.graph`)** mit identischer Semantik verfügbar.
:::

---

## 8. Aktuelle Einschränkungen und Hinweise

- **Umfang des statischen Rückwärts-Builders**: Der interne Generator in `synop-graph/src/autodiff.rs` stellt aktuell `build_ce_backward_graph` und `build_mse_backward_graph` bereit. Beliebige benutzerdefinierte Loss-Funktionen oder datenabhängige Verzweigungen (`if loss > threshold`) nutzen den `Tape`-Pfad in `synop-autograd`.
- **Architekturbedingung für nativen CPU-JIT**: Der AVX2+FMA-W^X-JIT-Compiler in `x86_jit.rs` ist nur auf `x86_64`-Hosts aktiv; auf Nicht-x86-CPUs (z. B. `aarch64`) erfolgt automatisch der Fallback auf den sicheren Interpreter-Pfad `FusedRegionIr::eval_cpu_tensors`.
- **Einschränkungen bei CUDA-Graph-Capture**: Innerhalb des aufgezeichneten Abschnitts von `capture_cuda_graph()` dürfen keine Host-Synchronisationen (D2H-Kopien oder dynamische Speicherallokationen) stattfinden. Formänderungen müssen entweder innerhalb der Obergrenze `slot_capacity_rows` von `SymbolicJitExecutor` gepaddet oder über `GuardKey7Layer` neu aufgezeichnet werden.

---

:::details Implementierungsspezifikation (Kernsymbole von `synop-autograd` und `synop-graph`)

| Symbol | Crate / Modul | Aufgabe und zentrale Invariante |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` / `GradStore` | `synop-autograd/src/tape.rs` | Dynamisches Reverse-Mode-Autodiff-Tape; `VerifiedGrads` blockiert NaN/Inf-Ausbreitung |
| `DualTensor` / `ForwardDualGuard` | `synop-autograd/src/forward_dual.rs` | Forward-Mode-JVP und höhere Ableitungen mit `DiffLevelId`-Verschachtelung |
| `ImplicitIftSolver` / `NeuralOdeAdjoint` | `synop-autograd/src/implicit.rs` | Implizite Fixpunkt-Differenzierung (IFT-VJP), kontinuierlicher RK4-Adjoint, PINN-PDE-Ableitungen |
| `IrGraph` / `GraphBuilder` / `GraphTracer` | `synop-graph/src/ir.rs`, `tracer.rs` | Dichte Arena-SSA-IR mit `ValueId(u32)`/`NodeId(u32)` sowie Checkpoint-Epochen |
| `dce_pass` / `cse_pass` / `fusion_pass` | `synop-graph/src/passes.rs` | Rückwärts-DFS-DCE, epochenbegrenzte kommutative CSE, `FusedAddRmsNorm`/`FusedBiasAct` |
| `general_fusion_pass` / `FusedRegionIr` | `synop-graph/src/fusion.rs` | `FusionPolicy`-gesteuerte DAG-Subgraph-Fusion und Strukturfingerabdruck (`structural_fingerprint`) |
| `MemoryPlanner::plan` / `PointsToAliasDb` | `synop-graph/src/passes.rs`, `alias_guard_aot.rs` | Best-Fit-Slot-Coloring auf `[def_step, last_use_step]` (0 Allokationen) + Hazard-Prüfung |
| `SymEngine` / `GuardKey7Layer` / `SymbolicJitExecutor` | `synop-graph/src/sym_engine.rs`, `tiered_jit.rs` | Symbolische Dimensionsbeweise, Cache mit Invalidierung nach Präzisions-Epoche & LoRA-Adapter |
| `GraphExecutor` / `InGraphAdamWState` | `synop-graph/src/executor.rs` | Statische Puffer-Voraballokation, In-Graph-`AdamW`, `capture_cuda_graph` / `replay_cuda_graph` |
| `TieredJitEngine` / `SynopModelContainer` | `synop-graph/src/tiered_jit.rs`, `x86_jit.rs` | `x86_64` AVX2+FMA-JIT, PTX/SPIR-V-Codegen, Einfrieren/Laden von AOT v3 |
:::
