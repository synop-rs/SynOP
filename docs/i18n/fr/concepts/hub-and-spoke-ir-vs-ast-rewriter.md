# IR en étoile (Hub-and-Spoke) vs. réécrivain AST chirurgical

:::tldr
- **Objectif** | Remplacer $N(N-1) = 42$ ponts fragiles entre paires de frameworks par $2N = 14$ rayons autour du hub SynOP, tout en préservant le flux de contrôle dynamique de l'hôte.
- **Pipeline** | `transpile_code(mode="auto")` -> `has_dynamic_control_flow()` -> IR canonique statique (`DialectVerifier` + `WeightTranslator` + `HubOracle`) ou `SourceRewriter` chirurgical (`RewriteRegistry`, 58 `CanonicalOpKey`).
- **Garantie** | `#![forbid(unsafe_code)]` dans tout `synop-translate`, zéro corruption silencieuse in-place ou RNG, et correspondance de symboles à source unique de vérité sur les 7 variantes de `FrameworkDialect`.
:::

---

## 1. Pourquoi `N -> SynOP -> N` surpasse les ponts par paires

Connecter directement `PyTorch`, `HuggingFace`, `JAX/Flax Linen`, `JAX/Flax NNX`, `Pure JAX`, `SynOP Python` et `SynOP Rust` exige $N(N-1) = 42$ traducteurs sur mesure pour $N = 7$ dialectes. Chaque nouvelle opération, règle de disposition ou convention RNG multiplie la maintenance sur toute la matrice.

SynOP route chaque traduction par un hub canonique unique (`2N = 14` rayons). Chaque dialecte n'implémente que l'ingestion vers le hub et l'émission en sortie de celui-ci.

:::cards
@card [HUB DIALECTS] 7 variantes `FrameworkDialect` (`ir.rs`)
Unifie `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx` et `JaxPure`. Ajouter un huitième dialecte ajoute 2 rayons au lieu de 14 arêtes par paires.

@card [STATIC PATH] IR canonique (`verifier.rs`, `weights.rs`, `oracle.rs`)
Abaisse les graphes feed-forward purs vers `SynopCanonicalModel`. Exécute `DialectVerifier` pour purifier les ops in-place et lever le RNG avec état, `WeightTranslator` pour le remappage exact des dispositions, et `HubOracle` pour la certification CPU accumulée en `f64`.

@card [DYNAMIC PATH] `SourceRewriter` chirurgical (`rewriter.rs`, `source_rewriter.py`)
Préserve `if`/`elif`/`else`, `for`, `while`, `ModuleList`, les branches de KV-cache et les retours `tuple`/`dict` de l'hôte directement dans l'AST source. Ne réécrit que les symboles de framework via la SSOT Rust `RewriteRegistry`.

@card [REGISTRY] 58 entrées `CanonicalOpKey` (`rewriter.rs`)
Associe couches, activations, ops mathématiques, réductions, ops de forme, `OpSdpa`/`OpEinsum`, RNG avec état (`OpRandn`/`OpRand`) et mutations in-place (`InPlaceAdd`..`InPlaceSigmoid`) sous des clés stables `synop::<category>::<name>`.
:::

```mermaid
flowchart TD
    subgraph IN["Dialectes source (N = 7 rayons entrants)"]
        SRC_PT["PyTorch / HuggingFace"]:::copper
        SRC_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
        SRC_SY["SynOP Python / SynOP Rust"]:::copper
    end

    subgraph HUB["Hub central SynOP (synop-translate)"]
        MODE{"mode=&quot;auto&quot;<br/>has_dynamic_control_flow()"}:::teal
        IR["IR canonique statique<br/>SynopCanonicalModel"]:::teal
        VER["DialectVerifier<br/>Purification in-place + levée RNG"]:::teal
        WT["WeightTranslator<br/>Plan exact de remappage de disposition"]:::teal
        ORA["HubOracle<br/>PhiloxRng + certif. dorée f64"]:::teal
        RW["SourceRewriter + RewriteRegistry<br/>58 règles CanonicalOpKey"]:::copper
    end

    subgraph OUT["Dialectes cible (N = 7 rayons sortants)"]
        TGT["N'importe laquelle des 7 cibles FrameworkDialect<br/>+ script de remappage des poids"]:::teal
    end

    SRC_PT --> MODE
    SRC_JX --> MODE
    SRC_SY --> MODE

    MODE -->|"False (DAG statique)"| IR
    IR --> VER --> WT --> ORA --> TGT
    MODE -->|"True (if/for/while/ModuleList)"| RW --> TGT
```

---

## 2. Ponts par paires vs. `mode="auto"` en étoile

Les convertisseurs directs `A -> B` dupliquent les règles sémantiques de broadcasting, de transposition des poids et de passage de clés PRNG sur chaque paire. Pire encore, forcer des modèles dynamiques dotés de branches KV-cache ou de routage MoE dans un graphe statique plat détruit le flux de contrôle de l'hôte.

`mode="auto"` résout les deux problèmes à la frontière. Les modules statiques s'abaissent en IR canonique pour une vérification SSA complète et une exécution oracle ; les modules dynamiques subissent une réécriture AST chirurgicale qui laisse le flux de contrôle intact.

:::compare
@col bad Ponts `N(N-1)` par paires / aplatissement forcé
- Exige `42` convertisseurs distincts pour `7` dialectes ; chaque nouveau dialecte nécessite `14` nouveaux ponts.
- Duplique les corrections de mutations in-place, la plomberie des clés RNG et les transpositions de disposition entre paires.
- Aplatir `if`/`for`/`while` ou le routage MoE dans un DAG statique détruit la structure des branches et les méthodes auxiliaires.
- N'offre aucune référence dorée canonique partagée pour vérifier l'équivalence numérique entre frameworks.

@col good Hub SynOP `2N` rayons + `mode="auto"`
- Maintient `14` rayons de hub (`7` ingestions + `7` émissions) régis par un seul `SynopCanonicalModel` et `RewriteRegistry`.
- `DialectVerifier::purify_and_verify` purifie automatiquement les ops in-place et lève le RNG avec état une seule fois au hub.
- `has_dynamic_control_flow` oriente les AST complexes (`if`, `for`, `while`, `ModuleList`, retours multiples) vers `SourceRewriter`.
- `HubOracle::certify_model_hub` exécute des vérifications dorées en Rust pur accumulées en `f64` avec `NormChecker` et `GradientChecker`.
:::

---

## 3. Comment `mode="auto"` dispatche chaque chemin

`transpile_code` analyse l'AST du source Python et l'inspecte via `has_dynamic_control_flow`. Toute présence de `If`, `For`, `While`, `IfExp`, `Try`, `Break`, `Continue`, compréhensions, `ModuleList`/`Sequential`, ou retours `tuple`/`dict`/`list` bascule l'exécution vers `rewrite`.

Dans le cas contraire, il choisit `canonical`, abaisse le module en JSON `SynopCanonicalModel` et exécute le pipeline du hub Rust. Les appelants peuvent toujours forcer explicitement l'un ou l'autre chemin avec `mode="canonical"` ou `mode="rewrite"`.

```mermaid
sequenceDiagram
    autonumber
    participant User as Appelant
    participant Facade as transpile_code(mode="auto")
    participant AST as has_dynamic_control_flow()
    participant Hub as Hub Rust (synop-translate)
    participant RW as SourceRewriter (AST)

    User->>Facade: transpile_code(source, target, mode="auto")
    Facade->>AST: ast.parse(source)
    alt DAG statique (aucun flux de contrôle dynamique)
        AST-->>Facade: False -&gt; selected_mode = "canonical"
        Facade->>Hub: ingest_python_source_json() -&gt; transpile_ir_json()
        Hub->>Hub: DialectVerifier::purify_and_verify()
        Hub->>Hub: WeightTranslator::build_remap_plan()
        opt certify_hub = True
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: Code cible + JSON IR + WeightRemapPlan
    else Flux de contrôle dynamique détecté
        AST-->>Facade: True -&gt; selected_mode = "rewrite"
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: Requête RewriteRegistry (58 règles CanonicalOpKey)
        Hub-->>RW: TargetRewriteRule + kwargs + purification
        RW-->>Facade: Code réécrit + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

:::steps
#### 1. Analyser et classifier le flux de contrôle source
`transpile_code` accepte `"auto"`, `"canonical"` ou `"rewrite"`. Sous `"auto"`, `has_dynamic_control_flow(source)` parcourt `ast.parse(source)` pour détecter les branches, boucles, compréhensions, modules conteneurs ou retours à valeurs multiples.

#### 2. Chemin canonique : abaisser vers `SynopCanonicalModel`
Les modules statiques appellent `ingest_python_source_json` et passent le graphe JSON canonique à `_core_translate.transpile_ir_json`. Chaque opération et chaque forme vivent dans une IR neutre vis-à-vis des dialectes.

#### 3. Purifier, remapper les poids et certifier
`DialectVerifier::purify_and_verify` convertit les nœuds `GraphOp::InPlaceFlagged` en SSA pur et lève le RNG avec état. `WeightTranslator::build_remap_plan` calcule les transpositions et remappages de clés à formes vérifiées, et `HubOracle` certifie les sorties via l'initialisation `PhiloxRng`.

#### 4. Chemin de réécriture : remplacement AST chirurgical via `RewriteRegistry`
Les modules dynamiques passent par `SourceRewriter`, qui laisse intacts le flux de contrôle de l'hôte, les méthodes de classe et les tuples de retour. Chaque appel de framework ou méthode tensorielle in-place se résout vers un `CanonicalOpKey` au sein du `RewriteRegistry` Rust avant d'émettre l'appel dans le dialecte cible.

#### 5. Émettre un `MigrationReceipt` unifié
Les deux chemins retournent un `MigrationReceipt` contenant le code cible, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, des avertissements et les métadonnées de vérification. Le chemin de réécriture enregistre en plus un `diff` unifié et un `rewrite_log` par site.
:::

---

## 4. Catégories `RewriteRegistry` et symboles cœur

:::details 58 catégories `CanonicalOpKey` (`crates/synop-translate/src/rewriter.rs`)
| Catégorie | Nombre | Variantes `CanonicalOpKey` représentatives |
| :--- | :--- | :--- |
| Couches / Conteneurs | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| Activations | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| Arithmétique &amp; élément par élément | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| Réductions | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| Forme &amp; construction de tenseurs | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| Attention / Contraction | 2 | `OpSdpa`, `OpEinsum` |
| RNG avec état (levé) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| Mutations in-place (purifiées) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **Total** | **58** | `ALL_CANONICAL_REWRITE_OPS` (`synop::<category>::<name>`) |
:::

:::details Matrice des symboles cœur de `synop-translate`
| Symbole | Module | Rôle / Garantie |
| :--- | :--- | :--- |
| `FrameworkDialect` | `crates/synop-translate/src/ir.rs` | Énumération des 7 dialectes source/cible gravitant autour du hub. |
| `DialectVerifier` | `crates/synop-translate/src/verifier.rs` | Purifie automatiquement les ops in-place en SSA, lève les clés RNG et vérifie les invariants IR. |
| `WeightTranslator` | `crates/synop-translate/src/weights.rs` | Construit et exécute un `WeightRemapPlan` vérifié contre les débordements avec gardes de finitude. |
| `HubOracle` | `crates/synop-translate/src/oracle.rs` | Oracle forward doré en Rust pur accumulé en `f64` et certificateur `NormChecker`/`GradientChecker`. |
| `EquivalenceVerifier` | `crates/synop-translate/src/oracle.rs` | Vérification inter-frameworks élément par élément `(rtol, atol)` et par similarité cosinus. |
| `RewriteRegistry` | `crates/synop-translate/src/rewriter.rs` | SSOT Rust associant les 58 `CanonicalOpKey` à chacun des 7 dialectes cibles. |
| `has_dynamic_control_flow` | `python/synop/translate/source_rewriter.py` | Classificateur AST pilotant `mode="auto"` entre l'IR canonique et la réécriture. |
| `transpile_code` | `python/synop/translate/transpiler.py` | Façade publique retournant un `MigrationReceipt` pour les deux modes. |
:::
