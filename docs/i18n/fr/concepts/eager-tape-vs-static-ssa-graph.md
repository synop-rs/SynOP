# Exécution immédiate `Tape` vs graphe SSA statique `IrGraph`

:::tldr
- **Problème résolu** | La différentiation automatique en exécution immédiate (eager) de style PyTorch excelle pour les branchements dynamiques et le débogage, mais répète à chaque étape la latence de lancement des noyaux, la réallocation des tampons temporaires et les allers-retours mémoire (goulot HBM). À l'inverse, un graphe purement statique supporte mal les formes dynamiques (longueurs de séquence variables, branchements conditionnels).
- **Architecture unifiée** | SynOP fait coexister sur un même `DenseTensor` le moteur d'exécution immédiate de `synop-autograd` (`Tape` en mode inverse, `DualTensor` en mode direct, `ImplicitIftSolver` et `NeuralOdeAdjoint` pour la différentiation implicite) et le compilateur SSA statique de `synop-graph` (`IrGraph` → `DCE`/`CSE`/`Fusion` → `MemoryPlanner` → `SymbolicJitExecutor`, `TieredJitEngine`, `CudaGraphExec`).
- **Support runtime et langages** | IR, passes et planificateur mémoire de `synop-graph` sous `#![forbid(unsafe_code)]`, réutilisation statique de créneaux à zéro allocation dynamique par étape, cache de formes variables fondé sur `GuardKey7Layer` et parité sur les 6 langages de développement : **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. Comment les frameworks existants gèrent-ils la différentiation ?

L'architecture de différentiation automatique des frameworks de deep learning s'est structurée autour d'une question centrale : **faut-il construire le graphe à l'exécution ou le figer avant l'exécution ?**

- **PyTorch (autograd dynamique → compilation de graphe optionnelle)** :
  - Par défaut, chaque opération tensorielle déclenche la construction immédiate d'un DAG dynamique de rétropropagation composé de nœuds `grad_fn` et d'arêtes dans le moteur C++ `Autograd` (*Define-by-Run*). Cela permet d'utiliser naturellement les `if`/`for` Python et le débogueur, mais le graphe est détruit après `loss.backward()`, répétant latence de lancement et allocations temporaires à chaque pas.
  - Pour compenser, `torch.compile` (TorchDynamo + AOTAutograd + Inductor) capture conjointement les passes avant et arrière afin d'effectuer la fusion de noyaux et la réutilisation statique de tampons. Toutefois, les formes dynamiques ou effets de bord Python provoquent des ruptures de graphe (*graph breaks*) et des surcoûts de recompilation.

```mermaid
flowchart LR
    PT1["Appel d'opération avant"]:::copper
    PT2["Exécution immédiate du noyau"]:::copper
    PT3["Enregistrement du DAG dynamique grad_fn"]:::copper
    PT4["Exécution inverse loss.backward()"]:::teal
    PT5["Destruction du DAG et mise à jour des paramètres"]:::slate
    PT6["torch.compile : fusion Dynamo/AOTAutograd"]:::teal
    PT1 --> PT2 --> PT3 --> PT4 --> PT5
    PT1 --> PT6 --> PT5
```

- **TensorFlow (graphe statique → bande d'enregistrement immédiate + AutoGraph)** :
  - TensorFlow 1.x suivait une approche *Define-and-Run* : on déclarait d'abord le graphe de calcul (`tf.Graph`) puis les opérations de rétropropagation y étaient insérées statiquement. Très favorable à l'optimisation et au déploiement, ce modèle compliquait le contrôle de flux dynamique et le débogage.
  - TensorFlow 2.x a adopté l'exécution immédiate avec `tf.GradientTape` par défaut, tout en conservant `@tf.function` + AutoGraph pour compiler les portions critiques en graphe statique XLA.

```mermaid
flowchart LR
    TF1["v2 : entrée dans GradientTape"]:::copper
    TF2["Exécution immédiate et enregistrement sur bande"]:::copper
    TF3["Rétro-parcours tape.gradient()"]:::teal
    TF4["Mise à jour apply_gradients()"]:::slate
    TF0["v1 / @tf.function"]:::slate
    TF5["Traçage du tf.Graph statique"]:::teal
    TF6["Compilation XLA et exécution groupée"]:::teal
    TF1 --> TF2 --> TF3 --> TF4
    TF0 --> TF5 --> TF6 --> TF4
```

- **JAX (traçage fonctionnel + transformations `jvp`/`vjp`/`transpose`)** :
  - En faisant traverser une fonction pure (sans état mutable) par des valeurs abstraites (*tracers*), JAX extrait une représentation intermédiaire SSA (`Jaxpr`) puis compose des transformations de programmes (`jvp`, `vjp`, `transpose`) pour unifier différentiation d'ordre supérieur et compilation XLA.
  - Cette élégance mathématique et la puissance de fusion XLA imposent en contrepartie de contourner effets de bord, états mutables et boucles dépendantes des données via des primitives dédiées comme `lax.cond` et `lax.scan`.

```mermaid
flowchart LR
    JX1["Fonction pure + entrées Tracer"]:::copper
    JX2["Extraction IR SSA Jaxpr"]:::copper
    JX3["Transformations jvp / vjp / transpose"]:::teal
    JX4["Optimisation et fusion XLA HLO"]:::teal
    JX5["Appel de l'exécutable compilé"]:::slate
    JX6["Retour d'un nouvel arbre de paramètres"]:::slate
    JX1 --> JX2 --> JX3 --> JX4 --> JX5 --> JX6
```

| Framework | Modèle de différentiation par défaut | Moment de création du graphe | Point fort | Compromis principal |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch** | DAG `grad_fn` dynamique (+ `AOTAutograd`) | Enregistrement à l'exécution (capture préalable via `torch.compile`) | Branchements et débogage naturels, écosystème | Coût lancement/allocation par pas, *graph breaks* dynamiques |
| **TensorFlow** | `tf.GradientTape` (+ `@tf.function`) | Statique en v1 / bande runtime + XLA en v2 | Optimisation statique et outils de production | Écarts de comportement entre chemin bande et `@tf.function` |
| **JAX** | Transformations fonctionnelles `Jaxpr` (`jvp`, `vjp`, `grad`) | Après traçage, compilation XLA | Composition mode direct / ordre supérieur, forte fusion | Contrainte de pureté, recompilation lors d'un changement de forme |
| **SynOP** | `Tape`, `DualTensor`, `IFT/ODE` + `IrGraph` statique | Sélection par usage (partage d'un `DenseTensor` unique) | Coexistence eager, compilation statique, mode direct et implicite | Constructeurs de rétropropagation statique `IrGraph` centrés sur CE/MSE |

SynOP réunit les atouts de ces trois lignées sur une même représentation tensorielle, permettant de basculer à volonté entre recherche dynamique / différentiation spécialisée (`Tape`, `DualTensor`, `IFT/ODE`) et compilation SSA statique à zéro allocation (`IrGraph` + `MemoryPlanner` + `CudaGraphExec`).

```mermaid
flowchart LR
    SY1["DenseTensor unique"]:::copper
    SY2["Chemin immédiat : Tape / Dual / IFT"]:::copper
    SY3["Mise à jour après vérification VerifiedGrads"]:::slate
    SY4["Chemin statique : IrGraph + génération Bwd"]:::teal
    SY5["DCE/CSE/Fusion + planification de créneaux"]:::teal
    SY6["Relecture groupée CUDA Graph / JIT"]:::slate
    SY1 --> SY2 --> SY3
    SY1 --> SY4 --> SY5 --> SY6
```

---

## 2. Terminologie essentielle

- **Autograd immédiat (Eager / Define-by-Run)** : modèle où chaque appel exécute immédiatement le noyau tout en empilant sur une bande l'enregistrement nécessaire à la rétropropagation (`TapeNode`). Les branchements `if`/`for` et structures dépendantes des données se différentient sans transformation préalable.
- **Mode inverse VJP (`Tape`) vs mode direct JVP (`DualTensor`)** :
  - **Mode inverse (Reverse-Mode, VJP)** : différentie une perte scalaire $L$ vers tous les paramètres (optimal pour $\mathbb{R}^N \to \mathbb{R}^1$, base de l'entraînement deep learning standard).
  - **Mode direct (Forward-Mode, JVP)** : propage simultanément valeur et vecteur tangent $(x, \dot{x})$ sous forme de paire `DualTensor` (essentiel pour $\mathbb{R}^1 \to \mathbb{R}^M$, produits jacobien-vecteur, dérivées d'ordre supérieur et EDP physiques PINN).
- **IR SSA (Static Single Assignment)** : représentation intermédiaire dans laquelle chaque valeur (`ValueId`) est définie exactement une fois et reste immuable. L'absence d'écrasement permet de prouver mathématiquement la sûreté de l'élimination de code mort (`DCE`), de l'élimination de sous-expressions communes (`CSE`) et de la réutilisation de tampons par intervalle de vie `[def_step, last_use_step]`.
- **Fusion de noyaux (Kernel Fusion)** : regroupement d'opérations consécutives limitées par la bande passante mémoire — comme `Add` suivi de `RmsNorm` — en un seul noyau (`FusedAddRmsNorm`, `FusedRegionIr`) afin d'éliminer les allers-retours intermédiaires vers la HBM (VRAM).
- **Checkpointing d'activations (Recomputation)** : au lieu de conserver toutes les activations intermédiaires de la passe avant, seules les frontières de segments sont gardées puis chaque segment est recalculé lors de la rétropropagation (`begin_checkpoint`/`end_checkpoint`) pour abaisser le plafond VRAM.
- **CUDA Graph (`CUgraphExec`)** : enregistrement unique d'une centaine de lancements de noyaux GPU sur un stream (`capture_cuda_graph`), puis relecture en un seul appel `cuGraphLaunch` (`replay_cuda_graph`) pour supprimer la latence de dispatch CPU à chaque étape.

---

## 3. Problèmes rencontrés et approche de SynOP

Les frameworks de deep learning arbitrent constamment entre deux exigences opposées :

1. **Goulots d'étranglement de l'exécution immédiate (`Tape`) seule** :
   - Sur petits lots ou en décodage, la latence de lancement CPU dépasse le temps de calcul GPU.
   - Chaque opération élémentaire (`Add → RmsNorm`, `Bias → GELU`) entraîne un cycle complet lecture/écriture HBM.
   - Le graphe aval n'étant pas connu avant la fin de la passe avant, la réutilisation globale des tampons d'activation reste impossible.
2. **Limites du graphe purement statique** :
   - En présence de branchements conditionnels, de longueurs de séquence variables ou d'itérations de point fixe (DEQ/Neural ODE), tout changement de forme provoque une tempête de recompilations (*recompilation storm*).

SynOP résout ce compromis par une **exécution duale complétée d'une couche de gardes symboliques** :
- **Exploration, contrôle dynamique et ML scientifique** : utilisation directe de `Tape` (mode inverse), `DualTensor` (mode direct / ordre supérieur), `ImplicitIftSolver` (différentiation implicite de point fixe) et `NeuralOdeAdjoint` (rétropropagation en temps continu) dans `synop-autograd`.
- **Boucles répétitives d'entraînement et d'inférence à haut débit** : figer l'`IrGraph` SSA avec `GraphTracer` ou `GraphBuilder`, puis compiler via `optimize_graph` → `MemoryPlanner` → `GraphExecutor` pour obtenir **0 allocation par pas + noyaux fusionnés + `AdamW` intégré au graphe + relecture unique `CUgraphExec`**.
- **Longueurs de séquence variables, changements de précision et bascules d'adaptateurs LoRA** : `SymEngine` + `GuardKey7Layer` (`SymbolicGuardCache`) + `SymbolicJitExecutor` indexent le cache sur les dimensions symboliques, l'époque de précision et l'étiquette d'adaptateur afin d'éviter les recompilations inutiles.

---

## 4. Fonctionnement interne de la rétropropagation dans les deux moteurs

Les deux moteurs appliquent la même règle de dérivation en chaîne, mais diffèrent profondément quant au **moment et aux structures de données** servant à calculer, accumuler et stocker les gradients.

### 4-1. Rétropropagation à l'exécution sur `Tape` dynamique (`synop-autograd/src/tape.rs`)
1. **Enregistrement avant (`OpRecord`)** : lors d'un appel `tape.matmul(&a, &b)` ou `tape.sdpa(...)`, le noyau s'exécute immédiatement puis `(requires_grad, OpRecord)` est ajouté à `Tape.nodes: Vec<TapeNode>`. `OpRecord` ne conserve que les identifiants d'entrée (`NodeId`) et statistiques auxiliaires indispensables à la formule arrière (`rstd` pour `RmsNorm`, `lse` et `o` pour `SDPA`).
2. **Parcours VJP en un seul passage inverse** : `backward_from_loss(loss_id)` alloue `GradStore { grads: Vec<Option<DenseTensor>> }` de la taille de `nodes`, initialise le gradient amont de la perte à `1.0` et balaie `nodes` une seule fois en ordre inverse (`(0..len).rev()`).
3. **VJP local et accumulation multi-consommateurs (*fan-out*)** :
   - Dès qu'un gradient amont $dY$ est présent sur un nœud, le noyau VJP local de son `OpRecord` est exécuté (par exemple, pour $Y = A B^T$ : $dA = dY \cdot B$ et $dB = dY^T \cdot A$).
   - Lorsqu'un tenseur alimente plusieurs consommateurs (connexion résiduelle `x + f(x)`, poids partagés), `GradStore::accumulate()` additionne avec `add(ctx, &existing, &grad)` si un gradient existe déjà, sinon l'enregistre directement.
4. **Barrière de sûreté numérique** : en fin de rétropropagation, `VerifiedGrads::verify()` vérifie via un verrou matériel de 4 octets l'absence de `NaN`/`Inf` avant de transmettre les gradients à `AdamW::step`, empêchant toute contamination des poids.

### 4-2. Rétropropagation à la compilation sur `IrGraph` SSA statique (`synop-graph/src/autodiff.rs`)
1. **Matérialisation du graphe arrière en nœuds SSA** : `build_ce_backward_graph` / `build_mse_backward_graph` ne calculent rien à l'exécution ; **à la compilation, ils ajoutent les nœuds `IrOp` inverses (`RmsNormBwd`, `SwiGluBwd`, `CausalSdpaBwd`, `EmbeddingBwd`, etc.) à la suite de l'`IrGraph` avant pour former un graphe conjoint (`joint: IrGraph`)**.
2. **Table statique `grad_map` et nœuds `Add` explicites** : en parcourant les nœuds avant dans l'ordre topologique inverse (`(0..fwd_node_count).rev()`), `grad_map: HashMap<ValueId, ValueId>` associe chaque valeur au `ValueId` de son gradient. Les fan-outs deviennent des nœuds `IrOp::Add` explicites dans le graphe.
3. **Époques de recomputation pour le checkpointing (`epoch = g + 1`)** :
   - Lorsque `enable_checkpointing == true`, à la première entrée dans le segment de checkpoint `g` pendant la passe arrière, les nœuds avant du segment `g` sont dupliqués à partir de leurs entrées frontières (`ValueId`) sous un nouveau numéro d'époque (`epoch = g + 1`) via `val_remat_map`, juste avant les nœuds de rétropropagation.
   - **Pourquoi isoler les époques ?** Si la passe `cse_pass` suivante fusionnait la passe avant (`epoch = 0`) et la recomputation (`epoch = g + 1`), les activations resteraient vivantes jusqu'à la fin de la rétropropagation et annuleraient tout gain mémoire. Dans SynOP, `cse_pass` élimine les doublons **uniquement à l'intérieur d'une même époque** : les tenseurs intermédiaires avant expirent tôt et `MemoryPlanner` réaffecte aussitôt leurs créneaux mémoire.
4. **Optimisation globale avant + arrière + optimiseur en un seul DAG** : comme tout réside dans le même `IrGraph`, `dce_pass` supprime les branches non différentiées, tandis que `fusion_pass` et `MemoryPlanner` réutilisent directement les tampons expirés de la passe avant pour stocker les gradients de la passe arrière.

### 4-3. Chemins de différentiation spécialisés sans bande (`DualTensor`, `IFT`, `Neural ODE`)
- **Mode direct `DualTensor`** : sans créer de bande arrière, une seule passe avant calcule conjointement la valeur $y$ et le vecteur tangent $\dot{y} = J_f(x)\dot{x}$ (l'imbrication de `DiffLevelId` autorise la différentiation d'ordre 2 et plus).
- **Différentiation implicite (`ImplicitIftSolver`, `NeuralOdeAdjoint`)** : stocker la trajectoire complète d'un point fixe $z^* = f_\theta(z^*, x)$ ou d'une intégration ODE ferait exploser la mémoire proportionnellement au nombre d'itérations. SynOP résout le système linéaire du théorème des fonctions implicites (IFT) au point de convergence $z^*$ ou intègre l'équation adjointe à rebours pour obtenir des gradients exacts en mémoire $O(1)$.

---

## 5. Architecture principale

:::cards
- **Autograd immédiat (`synop-autograd`)** | Mode inverse (`Tape`, `TrackedTensor`, `GradStore`, `VerifiedGrads`), mode direct (`DualTensor` avec imbrication `DiffLevelId`), différentiation implicite (`ImplicitIftSolver`, `NeuralOdeAdjoint`, `pinn_pde_derivatives`)
- **IR SSA statique et passes (`synop-graph`)** | Arène dense `IrGraph` (`ValueId`, `NodeId`, `IrOp`), rétropropagation statique (`build_ce_backward_graph`, `build_mse_backward_graph`), `DCE → CSE (portée d'époque) → Fusion → DCE`, `general_fusion_pass` pilotée par politique (`FusedRegionIr`)
- **Planificateur mémoire et contrôle d'aliasing** | `MemoryPlanner::plan` applique un coloriage best-fit par balayage linéaire sur `[def_step, last_use_step]` pour 0 allocation dynamique par pas ; `PointsToAliasDb::verify_hazard_free` bloque tout risque d'écrasement mémoire
- **JIT multi-niveaux · AOT · CUDA Graph** | `SymbolicJitExecutor` + `GuardKey7Layer` (formes symboliques, époque de précision, étiquette LoRA), `TieredJitEngine` (JIT natif `x86_64` AVX2+FMA / génération PTX·SPIR-V / AOT v3 `SynopModelContainer`), `GraphExecutor::capture_cuda_graph` + `InGraphAdamWState`
:::

```mermaid
flowchart TD
    subgraph EAGER["Moteur immédiat (synop-autograd)"]
        FWD["Exécution avant<br/>TrackedTensor / DualTensor"]:::copper
        TAPE["Enregistrement dynamique<br/>Tape(VJP) · ForwardDual(JVP) · IFT/ODE"]:::copper
        BWD["Rétropropagation et vérification<br/>GradStore -> VerifiedGrads"]:::copper
    end

    subgraph STATIC["Compilateur SSA statique (synop-graph)"]
        TR["Construction du graphe<br/>GraphTracer / GraphBuilder -> IrGraph"]:::teal
        AD["Autodiff statique et checkpointing<br/>build_ce/mse_backward_graph + époque de recomputation"]:::teal
        OPT["Passes d'optimisation<br/>DCE -> CSE -> Fusion(FusedRegionIr) -> DCE"]:::teal
        MEM["Mémoire et vérification de sûreté<br/>MemoryPlanner(balayage linéaire) + PointsToAliasDb"]:::teal
        EXEC["Backend d'exécution<br/>GraphExecutor · SymbolicJitExecutor · CudaGraphExec"]:::teal
    end

    FWD --> TAPE --> BWD
    TR --> AD --> OPT --> MEM --> EXEC
    EXEC -->|"replay_cuda_graph() / succès cache GuardKey7Layer"| EXEC
```

---

## 6. Différences par rapport à l'approche classique

:::compare
- **`Tape` immédiat seul** | Alloue de nouveaux `TapeNode` et tampons intermédiaires à chaque étape. Faute de visibilité globale sur les durées de vie, le pic de mémoire d'activation augmente et ni la fusion `Add + RmsNorm` ni la relecture unique `cuGraphLaunch` ne sont possibles.
- **`IrGraph` SSA statique + `SymbolicJitExecutor`** | Exécute une seule fois à la compilation `optimize_graph` et `MemoryPlanner::plan` afin de préallouer les créneaux `SlotSpec` (0 allocation dynamique par pas). Regroupe passe avant, rétropropagation et `InGraphAdamWState` dans un seul `CudaGraphExec`, tandis que `GuardKey7Layer` limite les recompilations sur formes variables.
:::

---

## 7. Flux d'exécution et correspondance sur 6 langages

:::steps
1. **Choix du mode d'exécution** : pour le contrôle de flux dépendant des données, les dérivées d'ordre supérieur ou la recherche PINN/ODE, exécutez immédiatement via `Tape`, `DualTensor` ou `ImplicitIftSolver` dans `synop-autograd`.
2. **Capture SSA et génération arrière statique** : pour les blocs d'entraînement ou d'inférence réguliers, construisez `IrGraph` via `GraphTracer` (ou `GraphBuilder`), puis attachez au besoin des frontières `checkpoint` et `build_ce_backward_graph`/`build_mse_backward_graph`.
3. **Optimisation et planification statique des créneaux** : `GraphExecutor::compile()` (ou `compile_jit()` pour la fusion CPU) exécute `DCE → CSE → Fusion → DCE` et `MemoryPlanner::plan`, préalloue une fois `input_buffers`, `slot_buffers` et `output_buffers`, et vérifie l'absence de hasard mémoire via `PointsToAliasDb`.
4. **Optimiseur intégré et relecture CUDA Graph** : dans la boucle d'entraînement, `enable_in_graph_adamw()` intègre le pas de mise à jour au graphe, suivi de `capture_cuda_graph()` puis de relectures `replay_cuda_graph()`. Pour le déploiement, `TieredJitEngine::freeze_to_aot_v3_bytes()` fige le graphe dans `SynopModelContainer`.
5. **Appels équivalents dans 6 langages** : `Tape`, `AdamW`, `GraphBuilder`, `IrGraph`, `GraphExecutor` et `SymbolicJitExecutor` sont exposés avec la même sémantique via l'ABI C99 (`synop_c_autograd.h`, `synop_c_graph.h`) en **Rust · Python (`synop.autograd`, `synop.graph`) · TypeScript (`synop-node`) · C99/C++20 (`synop/graph.hpp`) · C#/Unity (`SynOP.Graph`) · Java 23 (`rs.synop.graph`)**.
:::

---

## 8. Limites actuelles et points d'attention

- **Périmètre des constructeurs de rétropropagation statique** : `autodiff.rs` dans `IrGraph` fournit actuellement `build_ce_backward_graph` et `build_mse_backward_graph`. Les fonctions de perte arbitraires ou branchements dépendants des données (`if loss > threshold`) doivent utiliser le chemin `Tape` de `synop-autograd`.
- **Architecture requise pour le JIT CPU natif** : le compilateur JIT natif AVX2+FMA W^X de `x86_jit.rs` n'est activé que sur les hôtes `x86_64`. Sur `aarch64` et autres CPU non-x86, l'exécution bascule automatiquement sur l'interpréteur sûr `FusedRegionIr::eval_cpu_tensors`.
- **Contraintes de capture CUDA Graph** : `capture_cuda_graph()` interdit toute synchronisation hôte (copie D2H ou allocation mémoire dynamique) à l'intérieur de la zone capturée. Lorsque les dimensions d'entrée varient, il faut soit remplir (*padder*) dans la limite `slot_capacity_rows` de `SymbolicJitExecutor`, soit recapturer via `GuardKey7Layer`.

---

:::details Spécification d'implémentation (matrice des symboles clés `synop-autograd` et `synop-graph`)

| Symbole | Crate / Module | Rôle et invariant principal |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` / `GradStore` | `synop-autograd/src/tape.rs` | Bande d'autograd dynamique inverse ; `VerifiedGrads` bloque la propagation de NaN/Inf |
| `DualTensor` / `ForwardDualGuard` | `synop-autograd/src/forward_dual.rs` | Moteur JVP mode direct et ordre supérieur à imbrication `DiffLevelId` |
| `ImplicitIftSolver` / `NeuralOdeAdjoint` | `synop-autograd/src/implicit.rs` | Différentiation implicite (IFT VJP), adjoint continu RK4 et EDP PINN |
| `IrGraph` / `GraphBuilder` / `GraphTracer` | `synop-graph/src/ir.rs`, `tracer.rs` | IR SSA en arène dense `ValueId(u32)`/`NodeId(u32)` et époques de checkpoint |
| `dce_pass` / `cse_pass` / `fusion_pass` | `synop-graph/src/passes.rs` | DCE par DFS inverse, CSE commutatif par époque, `FusedAddRmsNorm`/`FusedBiasAct` |
| `general_fusion_pass` / `FusedRegionIr` | `synop-graph/src/fusion.rs` | Fusion générale de sous-graphes DAG guidée par `FusionPolicy` et `structural_fingerprint` |
| `MemoryPlanner::plan` / `PointsToAliasDb` | `synop-graph/src/passes.rs`, `alias_guard_aot.rs` | Coloriage best-fit `[def_step, last_use_step]` (0 alloc) + validation sans hasard mémoire |
| `SymEngine` / `GuardKey7Layer` / `SymbolicJitExecutor` | `synop-graph/src/sym_engine.rs`, `tiered_jit.rs` | Preuve dimensionnelle symbolique, invalidation de cache par précision et LoRA |
| `GraphExecutor` / `InGraphAdamWState` | `synop-graph/src/executor.rs` | Préallocation statique, `AdamW` intégré, `capture_cuda_graph` / `replay_cuda_graph` |
| `TieredJitEngine` / `SynopModelContainer` | `synop-graph/src/tiered_jit.rs`, `x86_jit.rs` | JIT `x86_64` AVX2+FMA, génération PTX/SPIR-V, gel/chargement AOT v3 |
:::
