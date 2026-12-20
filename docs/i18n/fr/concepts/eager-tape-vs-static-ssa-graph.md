# `Tape` eager vs. `IrGraph` SSA statique

:::tldr
- **Objectif** | Comparer l'exécution dynamique en mode inverse `Tape`/VJP dans `synop-autograd` à l'exécution compilée du graphe SSA statique `IrGraph` dans `synop-graph`.
- **Pipeline** | `GraphTracer` -> `IrGraph` -> `dce_pass` -> `cse_pass` -> `fusion_pass` -> `MemoryPlanner` -> `GraphExecutor` (`capture_cuda_graph` / `replay_cuda_graph`)
- **Garantie** | `#![forbid(unsafe_code)]` dans tout `synop-graph`, réutilisation gloutonne au plus juste de slots statiques avec zéro allocation par pas, et rejeu `CUgraphExec` en un seul lancement.
:::

---

## 1. Deux modèles d'exécution dans SynOP

La différenciation automatique dynamique en mode inverse enregistre les opérations au fil de leur exécution, ce qui facilite le débogage de style Python et les flux de contrôle arbitraires. Les graphes statiques compilés figent le calcul dans un DAG SSA stocké en arène avant d'exécuter les passes d'optimisation, la planification mémoire et la fusion de kernels.

SynOP conserve les deux moteurs comme couches de premier ordre. Utilisez `Tape` lors du prototypage de flux de contrôle irréguliers, puis compilez les boucles d'entraînement ou d'inférence en régime permanent dans `IrGraph` et `GraphExecutor`.

:::cards
@card [EAGER] `Tape` &amp; `TrackedTensor` (`synop-autograd`)
Enregistre dynamiquement les entrées `TapeNode` pendant l'exécution forward et les parcourt en sens inverse via `backward_from_loss()` ou `backward()` pour remplir `GradStore`. Prend en charge les branchements dynamiques et les VJP implicites (`implicit_vjp`) sans aucune étape de compilation.

@card [STATIC IR] `IrGraph` (`synop-graph/src/ir.rs`)
Stocke une arène dense d'entrées `ValueId`, `NodeId`, `ValueMeta` et `IrOp` avec groupes de checkpoint et époques de rematérialisation. Construit directement via `GraphBuilder` ou capturé via `GraphTracer` et `TracedTensor`.

@card [PASSES] Pipeline compilateur (`passes.rs`)
`optimize_graph` exécute `DCE -> CSE -> Fusion -> DCE` (`dce_pass`, `cse_pass`, `fusion_pass`). `optimize_graph_general` substitue `general_fusion_pass` à l'aide de `FusionPolicy` pour émettre des sous-graphes `FusedRegionIr`.

@card [RUNTIME] `GraphExecutor` (`executor.rs`)
Exécute `MemoryPlanner::plan` une fois lors de `compile()` ou `compile_jit()` pour pré-allouer `input_buffers`, `slot_buffers` et `output_buffers`. Intègre optionnellement `InGraphAdamWState` et rejoue l'intégralité du pas via `capture_cuda_graph()` et `replay_cuda_graph()`.
:::

```mermaid
flowchart TD
    subgraph EAGER["Mode inverse dynamique (synop-autograd)"]
        FWD["Exécution op forward<br/>TrackedTensor"]:::copper
        TAPE["Tape (Vec&lt;TapeNode&gt;)<br/>Enregistré à chaque pas"]:::copper
        BWD["backward_from_loss() / backward()<br/>Parcours VJP GradStore"]:::copper
    end

    subgraph STATIC["Graphe SSA statique compilé (synop-graph)"]
        TR["GraphBuilder / GraphTracer<br/>IrGraph (ValueId + NodeId + IrOp)"]:::teal
        AD["Autodiff de graphe statique<br/>build_ce_backward_graph() / build_mse_backward_graph()"]:::teal
        OPT["optimize_graph()<br/>DCE -&gt; CSE -&gt; Fusion -&gt; DCE"]:::teal
        MEM["MemoryPlanner::plan()<br/>Slots best-fit par balayage linéaire"]:::teal
        EXEC["GraphExecutor<br/>Tampons pré-alloués + CudaGraphExec"]:::teal
    end

    FWD --> TAPE --> BWD
    TR --> AD --> OPT --> MEM --> EXEC
    EXEC -->|"replay_cuda_graph()"| EXEC
```

---

## 2. `Tape` dynamique vs. `IrGraph` compilé

Un `Tape` eager paie un surcoût de dispatch, d'allocation et de lancement sur chaque opération de chaque pas. Comme le moteur ne peut pas inspecter les nœuds futurs avant d'exécuter le nœud courant, il ne peut ni fusionner `Add + RmsNorm` ni recycler statiquement les tampons intermédiaires.

Un `IrGraph` statique voit l'intégralité du DAG dès le départ. Il élimine les nœuds morts, déduplique les expressions pures, regroupe les séquences limitées par la mémoire en kernels fusionnés uniques et compacte les tenseurs intermédiaires dans des slots réutilisables avant même l'exécution du premier pas.

:::compare
@col bad `Tape` dynamique en mode inverse (Eager)
- Alloue des enregistrements `TapeNode` et des tampons intermédiaires à chaque pas forward.
- Dispatche chaque kernel individuellement depuis l'hôte, exposant la latence de lancement sur les petits tenseurs.
- Ne peut pas prouver globalement la durée de vie entre opérations, si bien que la mémoire d'activation de pic reste proche de la somme des tenseurs sauvegardés.
- Réinterprète la même séquence d'opérations à chaque itération sans fusion ni rejeu de graphe.

@col good `IrGraph` SSA statique + `GraphExecutor`
- Exécute `dce_pass` (DFS inverse depuis `graph.outputs`), `cse_pass` borné par époque, et `fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`).
- Calcule les intervalles `[def_step, last_use_step]` dans `MemoryPlanner` pour réutiliser les tampons `SlotSpec` avec zéro allocation par pas.
- Construit des graphes backward statiques (`build_ce_backward_graph`, `build_mse_backward_graph`) avec rematérialisation de checkpoints avant l'optimisation.
- Capture le forward, le backward et l'`AdamW` optionnel intégré au graphe dans un unique `CudaGraphExec` lancé par `cuGraphLaunch`.
:::

---

## 3. Du traçage au rejeu CUDA Graph en un seul lancement

`GraphExecutor::compile()` fige la structure du graphe et exécute `optimize_graph` lorsque `optimize` est activé. Pour les charges CPU, `compile_jit()` exécute `optimize_graph_general` et associe les nœuds `FusedRegionIr` à la vérification `PointsToAliasDb` ainsi qu'à l'émission JIT native `x86_64` AVX2+FMA.

:::steps
#### 1. Capturer ou construire le graphe SSA
Enregistrez les opérations via `GraphTracer` et `TracedTensor` ou émettez directement des nœuds `IrOp` avec `GraphBuilder`. Les entrées sont mappées sur `StorageLoc::Input(slot)` et les poids entraînables sur `StorageLoc::Param(param_idx)`.

#### 2. Ajouter le backward statique et les époques de checkpoint
Appelez `build_ce_backward_graph` ou `build_mse_backward_graph` pour émettre les nœuds VJP statiques directement dans le même `IrGraph`. Les époques de rematérialisation des activations échangent du calcul supplémentaire contre une mémoire bornée avant l'exécution des passes.

#### 3. Exécuter les passes DCE, CSE et de fusion
`optimize_graph` exécute `dce_pass`, `cse_pass`, `fusion_pass`, puis un `dce_pass` final. Les paires redondantes `Add + RmsNorm` se condensent en `FusedAddRmsNorm`, et `AddBias + Activation` se condense en `FusedBiasAct`.

#### 4. Planifier les slots de tampon statiques par coloration linéaire
`MemoryPlanner::plan` fige les entrées, paramètres et sorties, puis suit `[def_step, last_use_step]` sur les nœuds de calcul vivants dans l'ordre topologique. Chaque intermédiaire reçoit le plus petit `SlotSpec` libre ayant le même `ScalarDType` et dont `slot_free_after < my_def`.

#### 5. Pré-allouer et capturer optionnellement un CUDA Graph
`GraphExecutor` alloue `input_buffers`, `slot_buffers` et `output_buffers` une seule fois à la compilation. Appeler `enable_in_graph_adamw()` intègre les mises à jour de l'optimiseur dans le graphe, et `capture_cuda_graph()` enregistre un unique `CudaGraphExec` pour des appels répétés à `replay_cuda_graph()`.
:::

---

## 4. Référence des passes compilateur et des types

:::details Matrice des symboles cœur de `synop-autograd` et `synop-graph`
| Symbole | Crate / Module | Rôle / Invariant clé |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` | `synop-autograd/src/tape.rs` | Bande dynamique en mode inverse stockant des enregistrements `TapeNode` ; remplit `GradStore`. |
| `IrGraph` / `GraphBuilder` | `synop-graph/src/ir.rs` | IR SSA en arène dense indexée par `ValueId(u32)` et `NodeId(u32)`. |
| `dce_pass` | `synop-graph/src/passes.rs` | Marque morts les nœuds non-sources inatteignables via un DFS inverse depuis `graph.outputs`. |
| `cse_pass` | `synop-graph/src/passes.rs` | Déduplication commutative bornée par époque et indexée par `CseKey`. |
| `fusion_pass` | `synop-graph/src/passes.rs` | Réécrit `Add + RmsNorm -> FusedAddRmsNorm` et `AddBias + Act -> FusedBiasAct`. |
| `general_fusion_pass` | `synop-graph/src/fusion.rs` | Fusion de sous-graphes DAG pilotée par politique émettant `FusedRegionIr`. |
| `MemoryPlanner::plan` | `synop-graph/src/passes.rs` | Coloration linéaire gloutonne au plus juste retournant `naive_intermediate_bytes` vs `planned_intermediate_bytes`. |
| `GraphExecutor::compile` | `synop-graph/src/executor.rs` | Exécute `optimize_graph`, construit `MemoryPlan` et pré-alloue les tampons statiques une fois. |
| `GraphExecutor::compile_jit` | `synop-graph/src/executor.rs` | Exécute `optimize_graph_general`, les vérifications `PointsToAliasDb` et la préparation JIT W^X `x86_64` AVX2+FMA. |
| `capture_cuda_graph` | `synop-graph/src/executor.rs` | Capture l'exécution du flux dans `CudaGraphExec` pour un rejeu via `cuGraphLaunch`. |
| `InGraphAdamWState` | `synop-graph/src/executor.rs` | Détient `m_bufs`, `v_bufs` et `step_counter` dans `GraphExecutor` pour des pas d'entraînement fusionnés. |
:::
