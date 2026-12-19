# 07 — Transpileur central Hub SynOP et réécrivain chirurgical de code source (`synop-translate`)

`synop-translate` (**Axe d'interopérabilité 1**, `#![forbid(unsafe_code)]`, **0 crate externe**) fait de **SynOP le hub central obligatoire** pour la conversion autonome de code inter-frameworks, la traduction de disposition des poids et la certification d'équivalence numérique entre **7 dialectes** :

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

Plutôt que d'écrire des traducteurs fragiles deux à deux en $N \times N$, **chaque source transite par le Hub central SynOP** (`N -> SynOP Hub -> N`), garantissant une purification uniforme, une algèbre exacte des dispositions de tenseurs et une vérification numérique systématique.

---

## 1. Architecture bimode en étoile (Hub-and-Spoke)

Le code ML réel relève de deux catégories : les **modèles architecturaux statiques** (LLM/ViT pilotés par configuration, MLP résiduels, blocs standards) et les **modèles à logique hôte dynamique** (`if use_cache:`, `for layer in self.layers:`, découpage de KV-cache, routage MoE, retours multi-tuples).

SynOP traite **les deux** via une API unifiée unique (`mode="auto" | "canonical" | "rewrite"`) :

```mermaid
flowchart TD
    SRC["Entrée source<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>ou HuggingFace config.json"] --> DET{"mode='auto'<br/>Flux de contrôle dynamique ?"}

    DET -->|"Non (Modèle statique / Config HF)"| CAN["Mode canonique<br/>Ingestion AST / HF -> IR SynopCanonicalModel"]
    CAN --> VER["DialectVerifier<br/>in-place -> SSA<br/>RNG à état -> PhiloxRng<br/>Audit MaskSafe &amp; Hyperparamètres"]
    VER --> ORA["HubOracle + synop-inspect<br/>Poids PhiloxRng + Oracle d'or f64<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>Split/Fuse QKV, Permutation RoPE"]
    ORA & WT --> EMI["CodeEmitter 7 cibles<br/>(Une source canonique -> les 7 cibles)"]

    DET -->|"Oui (if / for / while / KV-Cache / ModuleList)"| SRW["Surgical AST SourceRewriter<br/>Préserve flux de contrôle et logique hôte"]
    SRW <-->|"Chaque requête de symbole et kwarg"| REG["Rust Hub RewriteRegistry (SSOT)<br/>58 CanonicalOpKeys<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["Code cible réécrit + Diff unifié<br/>+ Script remappage poids + Alertes JAX JIT"]
```

---

## 2. Mode 1 — Hub IR canonique et tissage vers 7 cibles (`mode="canonical"`)

### Composants Rust cœur (`crates/synop-translate/src/`)

| Module | Responsabilité |
| :--- | :--- |
| `ir.rs` | IR `SynopCanonicalModel` (`CANONICAL_IR_SCHEMA_VERSION = 1`), 7 `FrameworkDialect`, 15 `LayerKind` (`Linear`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv2d`, `MultiHeadAttention`, `MlaAttention`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `SsmMamba`, `TransformerBlock`, `Dropout`, `Custom`), 20 `GraphOp` SSA, aller-retour JSON RFC 8259 sans dépendance. |
| `verifier.rs` | `DialectVerifier::purify_and_verify` — purifie automatiquement `InPlaceFlagged` (`+=`, `relu_`, etc.) en SSA pur, élève automatiquement les clés `RandomNormal` vides en `synop_philox_key_*`, vérifie la définition avant usage en SSA acyclique, valide les hyperparamètres et les alias de poids `tied_to`, suit la propagation `MaskSafe` et rapporte un `Warn` explicite + `coverage_pct` pour toute opération `Custom`. |
| `hf_ingest.rs` | Analyse **11 familles `config.json` HuggingFace** (`llama`, `qwen2`/`qwen3`, `mistral`, `gemma`/`gemma2`/`gemma3`, `deepseek_v2`/`deepseek_v3` MLA+MoE, `mixtral`, `mamba`/`mamba2`, `gpt2`/`gpt_neox`, `vit`/`dinov2`/`siglip`, `whisper`, `dit`/`flux`). |
| `weights.rs` | `WeightTranslator` — transformations exactes et vérifiées de disposition tensorielle (`OutIn <-> InOut`, `OIHW <-> HWIO`, `SplitFusedQkv` / `FuseQkv`, `RopeInterleavedToHalf` / `RopeHalfToInterleaved`, `TiedAlias`), export de plan JSON et génération d'un script exécutable autonome NumPy/Safetensors de remappage. |
| `oracle.rs` | `HubOracle` — initialisation déterministe des poids via `PhiloxRng`, exécution directe canonique en Rust pur accumulée en `f64`, `verify_numerical_equivalence` et certification multi-lots `certify_model_hub` adossée à `synop-inspect::NormChecker` + `GradientChecker`. |
| `emitter.rs` | `CodeEmitter` — projette un unique `SynopCanonicalModel` vérifié vers les **7 cibles** (`synop_rust`, `synop_python`, `pytorch`, `huggingface` + `config.json` compagnon, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`), tout en préservant une parité mathématique exacte entre frameworks (notamment PyTorch `F.gelu(..., approximate="tanh")` aligné sur JAX/SynOP). |

### Exemple : tisser un modèle vers les 7 cibles et certifier en direct

```python
from synop import translate as st

# 1. Translate Flax NNX -> SynOP Hub -> PyTorch with full Hub Certification & Live PyTorch Equivalence
receipt = st.transpile_code(
    flax_nnx_source,
    target="pytorch",
    certify_hub=True,         # Rust HubOracle + NormChecker + GradientChecker across batch={1,2,4}
    verify_live_torch=True,   # Compiles & runs emitted PyTorch live vs Rust HubOracle
    batch_dims=(1, 2, 4),
)
print(receipt.to_markdown())
print(receipt.code)
print(receipt.weight_remap_script)

# 2. Weave ONE SynOP / PyTorch / HF config source into ALL 7 targets at once
woven = st.weave_all_targets(llama_config_json, is_hf_config=True)
rust_code = woven["synop_rust"].code
flax_code = woven["jax_flax_linen"].code
hf_code   = woven["huggingface"].code
hf_config = woven["huggingface"].extra_files["config.json"]
```

---

## 3. Mode 2 — Réécrivain chirurgical hybride de code source (`mode="rewrite"` / `"auto"`)

Lorsqu'un modèle contient un flux de contrôle hôte dynamique (`if`, `for`, `while`, `ModuleList`, découpage de KV-cache, routage MoE, retours dict/tuple), `has_dynamic_control_flow(source)` renvoie `True` et `mode="auto"` active automatiquement le **Surgical AST Source Rewriter** (`python/synop/translate/source_rewriter.py`) :

- **Moteur de règles SSOT en Rust (`crates/synop-translate/src/rewriter.rs`)** : chaque couche, opération, méthode et argument nommé est traduit à travers **58 `CanonicalOpKey`** (`N -> SynOP Canonical -> N`).
  - `torch.cat([h, x], dim=-1)` → `synop::op::concat` → JAX `jnp.concatenate([h, x], axis=-1)` / SynOP Python `sc.cat_dim([h, x], dim=-1)`
  - `h.mean(dim=-1, keepdim=True)` → `synop::op::mean` → JAX `jnp.mean(h, axis=-1, keepdims=True)` / SynOP Python `sc.mean_dim(h, dim=-1, keepdim=True)`
  - `nn.Linear(in, out, bias=True)` → `synop::layer::linear` → Flax Linen `nn.Dense(out, use_bias=True)` / Flax NNX `nnx.Linear(in, out, use_bias=True, rngs=rngs)` / SynOP Python `snn.Linear(in, out, bias=True)`
- **Purification in-place et RNG au sein des boucles** :
  - `h += delta` et `delta.relu_()` dans des blocs `for`/`if` sont purifiés sur place en SSA pur (`h = h + delta`, `delta = jnn.relu(delta)`).
  - Un `torch.randn_like(h)` à état implicite dans des branches dynamiques est converti en `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)` (avec injection automatique de `rng_key=None` dans la signature de méthode) ou en `sc.randn_like(..., seed=...)` SynOP.
- **Avertissements de sûreté JAX JIT** : les conditions dépendantes des données telles que `if h.sum() > 0:` sont préservées et explicitement annotées par `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]`.
- **Piste d'audit complète** : renvoie `receipt.diff` (correctif unifié), `receipt.rewrite_log`, `receipt.warnings` ainsi qu'un `weight_remap_script` généré par Rust.

### Exemple : réécrire un modèle dynamique avec KV-Cache / boucles

```python
from synop import translate as st

# Automatically detects `for` / `if use_cache:` and uses surgical hub-backed rewriting
receipt = st.transpile_code(dynamic_pytorch_source, target="jax_flax_nnx", mode="auto")
assert receipt.mode == "rewrite"
print(receipt.diff)       # Unified diff of exact changes
print(receipt.code)       # Runnable Flax NNX preserving every `if`/`for`/KV-cache branch
print(receipt.warnings)   # Includes any JAX JIT data-dependent branch notices

# Or rewrite directly to live SynOP Python (runs natively on Rust `snn`/`sc` kernels!)
synop_rw = st.rewrite_source(dynamic_pytorch_source, target="synop_python")
```

---

## 4. Périmètre transparent et limites de vérification

- **Vérifié de bout en bout en direct dans les 6 langages** :
  - **Rust** : `synop-translate` **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`) + `synop-ffi` **5 / 5 PASS** (20 symboles C99 + `synop_string_free`, 2 POD à disposition fixe `48B`/`32B`).
  - **Python** : **102 / 102** PASS dans `.venv` sans dépendance + **17 / 17** exécutions en direct avec `torch 2.10.0` + `transformers 4.57.6` + noyaux Rust SynOP (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`), tant pour les modèles statiques canoniques que pour les modèles dynamiques multi-branches `if`/`for`/`ModuleList`.
  - **TypeScript (`@synop-rs/synop`, Node-API v9)** : **80 / 80** tests Node 20 PASS (22 opérations N-API translate, `tsc --noEmit` strict).
  - **C99 & C++20 (`-fno-exceptions -fno-rtti`)** : **14 / 14** CTest PASS (dont C99 strict `-pedantic`, `synop_translate_test` et `synop_translate_no_except_test`).
  - **C# / Unity (`netstandard2.1` + `net8.0`)** : **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` vérifié `48B`/`32B`).
  - **Java 23 Panama FFM + Kotlin Multiplatform** : **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS).
- **Syntaxe et algèbre vérifiées (exécution runtime optionnelle)** :
  - Les cibles générées `jax_flax_linen`, `jax_flax_nnx` et `jax_pure` sont vérifiées par `ast.parse` + `compile` et par les calculs exacts de transposition de poids en Rust (`OutIn <-> InOut`, `OIHW <-> HWIO`, QKV, RoPE) ; l'exécution complète du runtime JAX requiert l'installation de `jax` et `flax` dans votre environnement Python.
- **Python dynamique → Rust (`synop_rust`)** :
  - Les modèles statiques produisent des structures et fonctions `forward` Rust complètes et compilables. Les réécritures de flux de contrôle Python dynamique vers `synop_rust` émettent des squelettes structurels `struct` + `if`/`for` accompagnés de marqueurs explicites `// TODO(synop-hub)` partout où des expressions Python requièrent des annotations de type Rust statiques.
