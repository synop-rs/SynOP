# IR en étoile (Hub-and-Spoke) vs réécrivain AST chirurgical

:::tldr
- **Problème résolu** | Relier directement $N = 7$ dialectes (PyTorch, HuggingFace, JAX Flax Linen/NNX/Pure, SynOP) nécessiterait $N(N-1) = 42$ ponts dédiés. De plus, aplatir de force en graphe statique du code dynamique contenant branchements KV-cache, routage MoE ou boucles `for`/`while` fait disparaître son contrôle de flux d'origine.
- **Architecture unifiée** | `synop-translate` fait passer toutes les conversions par un hub central (`2N = 14` rayons) et `transpile_code(mode="auto")` aiguille automatiquement les DAG statiques vers l'**IR canonique (`SynopCanonicalModel` + `DialectVerifier` + `WeightTranslator` + `HubOracle`)** et le code à contrôle dynamique vers le **réécrivain chirurgical `SourceRewriter` (`RewriteRegistry`, 58 `CanonicalOpKey`)**.
- **Support runtime et langages** | `#![forbid(unsafe_code)]` sur tout `synop-translate`, prise en charge de 20 familles HuggingFace (`HfIngest`), certification par oracle `f64` en Rust pur et parité sur 6 langages : **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. Terminologie essentielle

- **Traduction en étoile (Hub-and-Spoke)** : au lieu de relier directement chaque framework $A \to B$, tous les dialectes d'entrée montent vers une **représentation intermédiaire neutre unique (Hub : `SynopCanonicalModel`)** avant d'être émis vers le dialecte cible. Ajouter un nouveau dialecte ne requiert que **2 rayons (1 entrant + 1 sortant)**.
- **Dialecte (`FrameworkDialect`)** : ensemble de règles syntaxiques et conventions d'un framework représentant un même modèle. SynOP traite comme dialectes de premier rang `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx` et `JaxPure`.
- **Purification des mutations en place (*In-Place Purification*)** : les opérations écrasant un tampon existant comme `x.add_(y)` ou `relu_(x)` en PyTorch entrent en conflit avec les graphes fonctionnels (JAX) et SSA. `DialectVerifier` les convertit automatiquement en opérations SSA pures retournant une nouvelle valeur (`purified`).
- **Relèvement du RNG (*Stateful RNG Lifting*)** : transformation élevant l'état aléatoire global implicite de PyTorch (`torch.randn`) vers la convention à clé explicite de JAX/SynOP (`PhiloxRng` / `PRNGKey`) pour préserver la reproductibilité déterministe.
- **Réécrivain AST chirurgical (*Surgical AST Rewriter*)** : au lieu d'aplatir tout le fichier en graphe statique puis de le régénérer, cette approche préserve intacte la structure AST d'origine (`if`/`for`/`while`, méthodes utilitaires, tuples de retour) et ne **remplace localement que les symboles et conventions d'arguments du framework**.

---

## 2. Problèmes rencontrés et approche de SynOP

La migration de modèles entre frameworks échoue habituellement pour 3 raisons :

1. **Explosion de maintenance en $O(N^2)$** : relier 7 dialectes paire à paire impose 42 traducteurs et duplique partout les règles de transposition de poids (`OIHW ↔ HWIO`), de séparation `fused QKV` et de conversion `RoPE` entrelacé/semi-rotatif.
2. **Perte du contrôle de flux dynamique** : tracer de force en DAG purement statique un vrai fichier contenant gestion du KV-cache, routage MoE, boucles `ModuleList` ou retours multiples `tuple`/`dict` fait disparaître toute la logique conditionnelle.
3. **Incohérences numériques non vérifiées** : même si le code produit semble syntaxiquement correct, la moindre erreur de transposition ou de règle in-place/RNG fausse silencieusement les sorties.

SynOP répond par un **double chemin assorti d'une certification oracle centrale** dans `synop-translate` :
- **Modèles statiques et configurations HuggingFace** : ingestion dans le hub `SynopCanonicalModel`, passage unique par `DialectVerifier` (purification in-place + relèvement RNG) → `WeightTranslator` (`WeightRemapPlan` : `OIHW↔HWIO`, split/fusion `QKV`, conversion `RoPE`) → `HubOracle` (validation golden `PhiloxRng` avec accumulation `f64`).
- **Modèles à contrôle dynamique** : lorsque `has_dynamic_control_flow()` détecte branchements, boucles, compréhensions, `ModuleList` ou retours multiples, `SourceRewriter` préserve la structure AST et ne réécrit que les symboles selon le `RewriteRegistry` Rust (SSOT de 58 `CanonicalOpKey`).

---

## 3. Architecture principale

:::cards
- **7 `FrameworkDialect` (`ir.rs`)** | Unifie `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx` et `JaxPure`, complétés par `HfIngest` (ingestion `config.json` de 20 familles HF)
- **Pipeline hub statique (`verifier.rs`, `weights.rs`, `oracle.rs`)** | `DialectVerifier::purify_and_verify`, `WeightTranslator::build_remap_plan` (transposition, split QKV, RoPE) et `HubOracle::certify_model_hub` (accumulation `f64` Rust pur + `NormChecker`/`GradientChecker`)
- **`SourceRewriter` chirurgical (`rewriter.rs`)** | Préserve intégralement `if`/`elif`/`else`/`for`/`while`/`ModuleList` et retours multiples, ne substituant que symboles et arguments nommés (`KwargProjection`) via les 58 `CanonicalOpKey`
- **`SynopTranslationHub::weave_all`** | Génère simultanément à partir d'un seul modèle canonique ou `config.json` HF le code vers plusieurs dialectes cibles, le script de remapping des poids (`to_python_script`) et le reçu `HubTranslationReceipt`
:::

```mermaid
flowchart TD
    IN_PT["PyTorch / HuggingFace (20 config)"]:::copper
    IN_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
    IN_SY["SynOP Python / SynOP Rust"]:::copper
    MODE["mode=auto : has_dynamic_control_flow()"]:::teal
    IR["Hub statique : SynopCanonicalModel"]:::teal
    VER["DialectVerifier : purification in-place + relèvement RNG"]:::teal
    WT["WeightTranslator : remapping OIHW/QKV/RoPE"]:::teal
    ORA["HubOracle : certification oracle golden f64"]:::teal
    RW["SourceRewriter + RewriteRegistry (SSOT 58 ops)"]:::copper
    OUT["Code vers 7 dialectes cibles + WeightRemapPlan"]:::slate

    IN_PT --> MODE
    IN_JX --> MODE
    IN_SY --> MODE
    MODE --> IR
    MODE --> RW
    IR --> VER --> WT --> ORA --> OUT
    RW --> OUT
```

---

## 4. Différences par rapport à l'approche classique

:::compare
- **Ponts directs `N(N-1)` / aplatissement forcé** | Maintenir 7 dialectes impose 42 traducteurs, et chaque nouveau dialecte oblige à ajouter 14 ponts. Aplatir de force boucles et branchements supprime méthodes utilitaires et contrôle de flux.
- **Hub SynOP à `2N` rayons + `mode="auto"`** | Ne maintient que 14 rayons (7 entrants + 7 sortants). Les DAG statiques bénéficient de l'IR canonique et de la certification `HubOracle`, tandis que le code dynamique garde son AST intact via `SourceRewriter`.
:::

---

## 5. Flux d'exécution et correspondance sur 6 langages

:::steps
1. **Détection du mode** : `transpile_code(source, target, mode="auto")` appelle `ast.parse(source)` puis `has_dynamic_control_flow()` pour rechercher `If`, `For`, `While`, `IfExp`, `Try`, `ModuleList`, compréhensions et retours multiples.
2. **Chemin statique (`canonical`)** : en l'absence de contrôle dynamique, la source est convertie en `SynopCanonicalModel`, puis passe par `DialectVerifier::purify_and_verify()` → `WeightTranslator::build_remap_plan()` → `HubOracle::certify_model_hub()` (optionnel) avant l'émission par `CodeEmitter`.
3. **Chemin dynamique (`rewrite`)** : si un contrôle dynamique est détecté, `SourceRewriter` interroge `RewriteRegistry` (58 `CanonicalOpKey`) afin de ne réécrire que les appels et méthodes in-place dans l'AST d'origine, puis produit un `diff` unifié et `rewrite_log`.
4. **Retour du reçu** : les deux chemins renvoient un `MigrationReceipt` contenant le code cible, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, les avertissements et les métriques de vérification.
5. **Appels équivalents dans 6 langages** : `SynopTranslationHub`, `HfIngest`, `RewriteRegistry`, `WeightTranslator` et `HubOracle` sont accessibles via l'ABI C99 (`synop_c_translate.h`) en **Rust · Python (`synop.translate`) · TypeScript (`synop-node`) · C99/C++20 (`synop/translate.hpp`) · C#/Unity (`SynOP.Translate`) · Java 23 (`rs.synop.translate`)**.
:::

```mermaid
sequenceDiagram
    autonumber
    participant User as Appelant
    participant Facade as transpile_code(mode=auto)
    participant AST as has_dynamic_control_flow
    participant Hub as Hub Rust (synop-translate)
    participant RW as SourceRewriter

    User->>Facade: transpile_code(source, target, mode=auto)
    Facade->>AST: ast.parse(source)
    alt DAG statique
        AST-->>Facade: False (canonical)
        Facade->>Hub: ingest -> purify_and_verify -> build_remap_plan
        opt certify_hub
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: Code cible + JSON IR + WeightRemapPlan
    else Contrôle de flux dynamique détecté
        AST-->>Facade: True (rewrite)
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: Interrogation RewriteRegistry (58 CanonicalOpKey)
        Hub-->>RW: TargetRewriteRule + règles de purification
        RW-->>Facade: Code réécrit + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

---

## 6. Limites actuelles et points d'attention

- **Langage d'entrée du réécrivain AST** : `has_dynamic_control_flow()` et `SourceRewriter` opèrent actuellement sur du code source fondé sur l'**AST Python**. Les modèles en Rust pur entrent et sortent via l'IR canonique `SynopCanonicalModel` (`emitter.rs`).
- **Opérateurs personnalisés non enregistrés** : les extensions C++/CUDA personnalisées absentes des 58 `CanonicalOpKey` de `RewriteRegistry` ne sont pas remplacées automatiquement ; l'appel d'origine est conservé et consigné dans les avertissements du `MigrationReceipt`.
- **Portée de `HubOracle`** : le chemin IR canonique certifie directement l'équivalence numérique via `EquivalenceVerifier`/`HubOracle` avec accumulation `f64` en Rust pur ; sur le chemin de réécriture AST dynamique, il convient d'exécuter les deux frameworks après traduction pour comparer leurs sorties.

---

:::details Spécification d'implémentation (58 `CanonicalOpKey` et symboles clés `synop-translate`)

| Catégorie | Nombre | Principales entrées `CanonicalOpKey` (`rewriter.rs`) |
| :--- | :---: | :--- |
| Couches / Conteneurs | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| Fonctions d'activation | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| Arithmétique et élément par élément | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| Réductions | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| Formes et création de tenseurs | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| Attention / Contraction | 2 | `OpSdpa`, `OpEinsum` |
| RNG à état (relèvement) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| Mutations in-place (purification) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **Total** | **58** | SSOT `synop::<category>::<name>` |

| Symbole clé | Module | Rôle et garanties |
| :--- | :--- | :--- |
| `FrameworkDialect` / `SynopCanonicalModel` | `ir.rs` | 7 dialectes et IR canonique indépendante du framework |
| `HfIngest` | `hf_ingest.rs` | Ingestion `config.json` de 20 familles de modèles HuggingFace |
| `DialectVerifier` | `verifier.rs` | Purification SSA in-place, relèvement des clés RNG et contrôle d'invariants IR |
| `WeightTranslator` | `weights.rs` | Remapping `OIHW↔HWIO`, split/fusion `QKV` et conversion de disposition `RoPE` |
| `HubOracle` / `EquivalenceVerifier` | `oracle.rs` | Oracle d'accumulation `f64` Rust pur et validation `(rtol, atol)` / similarité cosinus |
| `RewriteRegistry` | `rewriter.rs` | SSOT `CanonicalOpKey` (58) → `TargetRewriteRule` pour 7 dialectes |
| `SynopTranslationHub::weave_all` | `lib.rs` | Génération simultanée multi-dialectes à partir d'une source unique |
:::
