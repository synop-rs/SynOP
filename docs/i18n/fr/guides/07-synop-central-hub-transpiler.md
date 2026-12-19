# 07 — Transpileur central Hub SynOP et réécrivain chirurgical de source (`synop-translate`)

`synop-translate` (**Axe d'interopérabilité 1**, `#![forbid(unsafe_code)]`, **0 crate externe**, zéro `.unwrap()` dans les chemins de production) fait de **SynOP le hub central obligatoire** pour la conversion autonome de code inter-frameworks, la traduction bidirectionnelle de disposition des poids et la certification d'équivalence numérique en direct sur **7 dialectes ML** :

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

Que vous convertissiez un `config.json` de LLM HuggingFace vers JAX Flax NNX, que vous portiez un prototype de recherche PyTorch doté de branches dynamiques de cache KV vers SynOP Rust/Python, ou que vous certifiiez que des poids remappés produisent des activations numériquement identiques d'un framework à l'autre, chaque artefact passe par un unique hub Rust auditable.

---

## 1. Pourquoi l'architecture en étoile (`N -> SynOP -> N`) surpasse les traducteurs par paires (`N × N`)

Les convertisseurs inter-frameworks naïfs écrivent des ponts directs entre chaque paire de frameworks (`PyTorch -> Flax Linen`, `Flax Linen -> PyTorch`, `PyTorch -> Flax NNX`, `HF -> Pure JAX`, …). Pour $N = 7$ dialectes, un maillage complet exige $N(N - 1) = 42$ traducteurs indépendants :

- **Dérive quadratique** : Corriger un bogue de permutation de lignes RoPE ou une divergence d'approximation GELU dans `PyTorch -> Flax Linen` laisse `HF -> Flax NNX`, `Flax NNX -> PyTorch` et `PyTorch -> Pure JAX` silencieusement désynchronisés.
- **Vérifications de sûreté dupliquées** : La détection des mutations en place, l'élévation des RNG à état, le marquage des masques causaux et les règles de disposition Conv2d 4D sont réimplémentés de manière incohérente dans chaque paire.
- **Aucun oracle numérique partagé** : Sans unique implémentation canonique de référence, chaque pont par paire doit inventer son propre banc d'équivalence ad hoc — et les bogues partagés par deux frameworks passent inaperçus.

SynOP remplace les ponts par paires $N \times N$ par une **architecture en étoile (Hub-and-Spoke)** ($2N = 14$ rayons orbitant autour d'une unique Source de Vérité Rust) :

1. **Ingérer** n'importe quelle source prise en charge (AST Python, `config.json` HuggingFace ou JSON d'IR canonique) dans le hub.
2. **Purifier, vérifier et certifier** une seule fois en Rust pur (`DialectVerifier` + `WeightTranslator` + `HubOracle`).
3. **Projeter** proprement vers n'importe quel dialecte cible — ou les 7 simultanément — avec une parité mathématique exacte, un `MigrationReceipt` auditable et un script autonome de remappage de poids safetensors.

### Architecture en étoile bimode

Le code ML du monde réel se répartit en deux catégories distinctes : les **modèles architecturaux statiques** (LLM/ViT pilotés par configuration, MLP résiduels, blocs encodeur/décodeur standard) et les **modèles à logique hôte dynamique** (`if use_cache:`, `for layer in self.layers:`, `while`, découpage de cache KV, routage MoE, retours multi-tuples/dictionnaires). SynOP traite les deux de manière transparente via une seule API unifiée (`mode="auto" | "canonical" | "rewrite"`) :

```mermaid
flowchart TD
    SRC["Entrée source<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>ou HuggingFace config.json"] --> DET{"mode='auto'<br/>Flux de contrôle dynamique ?"}

    DET -->|"Non (Modèle statique / Config HF)"| CAN["Mode canonique<br/>Ingestion AST / HF -> IR SynopCanonicalModel"]
    CAN --> VER["DialectVerifier<br/>en place -> SSA<br/>RNG à état -> PhiloxRng<br/>Audit MaskSafe &amp; hyperparamètres"]
    VER --> ORA["HubOracle + synop-inspect<br/>Poids PhiloxRng + Oracle d'or f64<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>Split/Fuse QKV, Permute RoPE"]
    ORA & WT --> EMI["CodeEmitter 7 cibles<br/>(Une source canonique -> les 7 cibles)"]

    DET -->|"Oui (if / for / while / Cache KV / ModuleList)"| SRW["Réécrivain chirurgical AST SourceRewriter<br/>Préserve le flux de contrôle et la logique hôte"]
    SRW <-->|"Chaque requête de symbole et kwarg"| REG["Hub Rust RewriteRegistry (SSOT)<br/>58 CanonicalOpKey<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["Source cible réécrite + Diff unifié<br/>+ Script de remappage de poids + Avertissements JAX JIT"]
```

### Choisir le bon mode

| Mode | Règle de sélection | Idéal pour | Sorties clés |
| :--- | :--- | :--- | :--- |
| `mode="auto"` *(par défaut)* | Appelle `has_dynamic_control_flow(source)` | Pipelines de migration généralistes | Sélectionne automatiquement `canonical` ou `rewrite` |
| `mode="canonical"` | Conversion IR statique explicite ou tout `config.json` HF | Tissage vers 7 cibles, certification `HubOracle`, équivalence PyTorch/HF en direct | JSON IR vérifié, code cible, `WeightRemapPlan`, `HubCertificationReport` |
| `mode="rewrite"` | Préservation à l'identique du flux de contrôle Python hôte | Décodeurs à cache KV, boucles `nn.ModuleList`, portage MoE, retours tuple/dict | Source réécrite, `diff` unifié, `rewrite_log`, avertissements JAX JIT, script de poids |

---

## 2. Mode 1 — Exploration étape par étape du Hub IR canonique (`mode="canonical"`)

### Étape 2.1 : Anatomie de l'IR `SynopCanonicalModel` (`crates/synop-translate/src/ir.rs`)

Au centre du Mode 1 repose `SynopCanonicalModel` (`CANONICAL_IR_SCHEMA_VERSION = 1`), une IR en Rust pur sans dépendance offrant un aller-retour JSON RFC 8259 strict (`SynopCanonicalModel::to_json()` / `from_json()`).

Chaque modèle canonique capture cinq sections structurées :
- **Dialectes et ports typés** : `source_dialect` (l'une des 7 variantes `FrameworkDialect` : `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, `inputs` et `outputs` typés (`TensorPort { name, shape, dtype }` sur `F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`) et `metadata`.
- **15 `LayerKind` de haut niveau** (`layers: Vec<LayerSpec>`) :
  - Projections cœur et embeddings : `Linear`, `Embedding`, `Conv2d`, `Dropout`
  - Normalisation : `RmsNorm`, `LayerNorm`, `GroupNorm`
  - Attention et séquences : `MultiHeadAttention` (MHA/GQA/MQA + RoPE), `MlaAttention` (Multi-Head Latent Attention), `SsmMamba`
  - Feed-Forward et routage : `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`
  - Échappatoire honnête : `Custom { op_name, attrs }` (jamais ignoré en silence ; toujours signalé par `DialectVerifier`)
- **20 `GraphOp` SSA purs** (`nodes: Vec<IrNode>`) :
  - `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **Inventaire canonique des paramètres** (`params: Vec<ParamSpec>`) :
  - Chaque paramètre est normalisé dans la disposition canonique SynOP (`OutIn` pour les poids linéaires `[out, in]`, `Oihw` pour Conv2d `[O, I, kH, kW]`, Q/K/V non fusionnés), étiqueté avec `ParamRole` (`Weight | Bias | Buffer | TiedAlias`) et un `tied_to: Option<String>` optionnel.
- **Piste d'audit de purification** (`rewrites: Vec<RewriteRecord>`) :
  - Consigne chaque purification automatique appliquée par le hub (`kind`, `location`, `detail`).

```json
{
  "schema_version": 1,
  "name": "ResidualMlp",
  "source_dialect": "pytorch",
  "architecture_family": "mlp",
  "inputs":  [{ "name": "x", "shape": [-1, 32], "dtype": "f32" }],
  "outputs": [{ "name": "n3", "shape": [-1, 32], "dtype": "f32" }],
  "layers": [
    { "name": "norm", "kind": { "type": "RmsNorm", "dim": 32, "eps": 1e-6 } },
    { "name": "fc1",  "kind": { "type": "Linear", "in_features": 32, "out_features": 32, "bias": true } }
  ],
  "nodes": [
    { "id": "n1", "op": { "type": "CallLayer", "layer_name": "norm" }, "inputs": ["x"], "mask_safe": false },
    { "id": "n2", "op": { "type": "CallLayer", "layer_name": "fc1" },  "inputs": ["n1"], "mask_safe": false },
    { "id": "n3", "op": { "type": "Add" }, "inputs": ["x", "n2"], "mask_safe": false }
  ],
  "params": [
    { "name": "fc1.weight", "shape": [32, 32], "dtype": "f32", "role": "weight", "layout": "out_in", "tied_to": null }
  ],
  "rewrites": [
    { "kind": "inplace_to_ssa", "location": "node:n3", "detail": "purified in-place op `+=` on node `n3` to pure SSA `Add`" }
  ]
}
```

### Étape 2.2 : `DialectVerifier` — Purification automatique et audit structurel (`verifier.rs`)

Avant toute émission de code cible ou de plan de poids, `DialectVerifier::purify_and_verify(&mut model)` exécute sept passes déterministes et produit un `VerificationReport` adossé à `synop-inspect::InspectReport` :

1. **Purification des mutations en place (`inplace_to_ssa`)** : Tout `GraphOp::InPlaceFlagged` capturé lors de l'ingestion AST PyTorch est automatiquement réécrit en SSA pur et enregistré dans `model.rewrites` :
   - `+=` / `add_` → `GraphOp::Add`
   - `-=` / `sub_` → `GraphOp::Sub`
   - `*=` / `mul_` → `GraphOp::Mul`
   - `relu_` → `GraphOp::Relu` · `silu_` → `GraphOp::Silu` · `gelu_` → `GraphOp::Gelu` · `tanh_` → `GraphOp::Tanh` · `sigmoid_` → `GraphOp::Sigmoid`
   - Toute opération en place inconnue ne peut être purifiée de façon sûre et émet un constat `SeverityLevel::Critical` (`inplace_unpurifiable`) qui bloque l'émission de code.
2. **Élévation des RNG à état (`stateful_rng_to_philox`)** : Tout `GraphOp::RandomNormal` ayant un `prng_key` vide est élevé automatiquement vers un flux déterministe à clé (`synop_philox_key_{idx}`), garantissant la pureté JAX et la reproductibilité inter-frameworks.
3. **Ordre SSA acyclique définition-avant-utilisation** : Vérifie l'unicité des identifiants de couches/nœuds/entrées, l'ordre topologique définition-avant-utilisation et la validité des références `CallLayer`.
4. **Invariants d'hyperparamètres** : Rejette les dimensions non positives (`dim == 0`), les `eps` non finis ou non positifs, la divisibilité GQA invalide (`num_heads % num_kv_heads != 0`), les probabilités de dropout invalides (`p < 0` ou `p >= 1`) et tout `Scale::factor` non fini.
5. **Propagation de marque `MaskSafe`** : Suit l'introduction des masques causaux `-inf` (`GraphOp::CausalMask`) à travers les nœuds suivants et vérifie la purification Softmax (`MaskSafe -> Finite`) afin que les logits masqués ne laissent jamais fuiter `-inf` dans les couches finies en aval.
6. **Synthèse des paramètres canoniques et audit des alias `tied_to`** : Synthétise les `ParamSpec` manquants en disposition canonique et confirme que chaque cible `tied_to` existe dans `model.params`.
7. **Avertissements honnêtes sur les ops `Custom` et `coverage_pct`** : Tout `LayerKind::Custom` ou `GraphOp::CustomOp` émet un `SeverityLevel::Warn` explicite et met à jour `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)` — zéro substitut silencieux.

### Étape 2.3 : `HfIngest` — 11 familles d'architectures HuggingFace (20 `model_type`) (`hf_ingest.rs`)

`ingest_hf_config_json(config_json, model_name_override)` analyse directement les fichiers HuggingFace `config.json` en Rust pur (zéro `serde_json`), lit automatiquement les sous-configurations multimodales imbriquées (`text_config` pour Gemma, `vision_config` pour ViT/DINOv2/SigLIP) et déploie proprement jusqu'à `DEFAULT_MAX_EXPANDED_LAYERS = 64` blocs :

| # | Famille | Chaînes `model_type` | Couches canoniques déployées dans `SynopCanonicalModel` |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` final + `Linear` (`lm_head`, `tied_to` optionnel) |
| 2 | **Qwen** | `qwen2`, `qwen3` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + métadonnées biais QKV / QK-norm] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` final + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + métadonnées fenêtre glissante + RoPE] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` final + `lm_head` |
| 4 | **Gemma** | `gemma`, `gemma2`, `gemma3` | `Embedding` (lit `text_config` imbriqué) + $L \times$ (`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`) + `RmsNorm` final + `lm_head` lié |
| 5 | **DeepSeek** | `deepseek_v2`, `deepseek_v3` | `Embedding` + $L \times$ (`RmsNorm` + `MlaAttention` [rangs LoRA KV/Q + dim tête RoPE] + `RmsNorm` + `SwiGluMlp` dense ou `MoeBlock` creux) + `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]) + `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`, `mamba2` | `Embedding` + $L \times$ (`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]) + `RmsNorm` final + `lm_head` |
| 8 | **GPT** | `gpt2`, `gpt_neox` | `Embedding` + $L \times$ (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + `LayerNorm` final + `lm_head` |
| 9 | **Vision Transformer** | `vit`, `dinov2`, `siglip` | Embedding de patch `Conv2d` (lit `vision_config` imbriqué) + $L \times$ (`LayerNorm` + `MultiHeadAttention` [non causal] + `LayerNorm` + `GeluMlp`) + `LayerNorm` final |
| 10 | **Whisper** | `whisper` | Tronc de caractéristiques audio `Conv2d` à 2 couches + $L \times$ blocs encodeur (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + `LayerNorm` final |
| 11 | **Diffusion Transformer** | `dit`, `flux` | Projection `Linear` patch/latent + $L \times$ (`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [non causal] + `GeluMlp`/`SwiGluMlp`) + projection `Linear` finale |

Lors de l'émission vers `target="huggingface"`, `CodeEmitter` produit à la fois le module Python exécutable `PretrainedConfig` + `PreTrainedModel` (`receipt.code`) **et** un fichier compagnon `receipt.extra_files["config.json"]` prêt pour `AutoConfig.from_pretrained(...)`.

### Étape 2.4 : `WeightTranslator` — Algèbre exacte de disposition bidirectionnelle (`weights.rs`)

Parce que chaque paramètre de `SynopCanonicalModel` vit dans une unique disposition mémoire canonique (`OutIn`, `Oihw`, Q/K/V non fusionnés), `WeightTranslator` construit un `WeightRemapPlan` (JSON) auditable et génère un **script Python 3 autonome exécutable de remappage safetensors** avec calculs d'indices vérifiés contre les débordements :

| Variante `WeightTransform` | Frontière de frameworks | Permutation mathématique exacte | Noyau Rust / Python / C99 |
| :--- | :--- | :--- | :--- |
| `Identity` | Copies de même disposition (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ ↔ Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` → Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` → PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | `c_attn` / `qkv_proj` fusionnés ↔ `q_proj`, `k_proj`, `v_proj` séparés | Découpage/concaténation de lignes sur `[q_dim + k_dim + v_dim, in_dim]` | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama entrelacé `(re₀, im₀, …)` → HuggingFace demi-coupé | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace demi-coupé → Meta Llama entrelacé | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | `lm_head.weight` lié ↔ `embed_tokens.weight` | Copie le tenseur source canonique et valide la finitude | `TiedAlias { source_key }` |

#### Exécuter le script de remappage de poids émis

Chaque `MigrationReceipt` embarque `receipt.weight_remap_script` — un script Python 3 autonome utilisant `numpy` et `safetensors.numpy` muni d'un garde `_check_finite(...)` intégré qui rejette `NaN`/`Inf` avant d'écrire le checkpoint de destination :

```bash
# 1. Extract the emitted weight remapping script from a MigrationReceipt
python -c '
from synop import translate as st
receipt = st.transpile_hf_config(open("config.json").read(), target="jax_flax_nnx")
open("remap_to_flax.py", "w").write(receipt.weight_remap_script)
'

# 2. Convert a PyTorch/HF safetensors checkpoint into Flax NNX layout
python remap_to_flax.py model_pytorch.safetensors model_flax_nnx.safetensors
```

### Étape 2.5 : `HubOracle` et certification d'équivalence en direct (`oracle.rs` + `transpiler.py`)

Traduire la syntaxe ne suffit pas — une seule transposée manquante ou un `eps` discordant dégrade silencieusement la qualité du modèle. SynOP fournit un pipeline de vérification à deux niveaux :

1. **`HubOracle` en Rust pur (`certify_hub=True`)** :
   - Initialise de manière déterministe chaque paramètre canonique via `PhiloxRng` (`init_deterministic_params(model, seed)`).
   - Exécute le graphe canonique en Rust pur à l'aide de **produits scalaires et réductions accumulés en `f64`** (`execute_canonical_f32`) pour éliminer l'annulation catastrophique.
   - Exécute `certify_model_hub` sur plusieurs tailles de lots (`batch_dims=(1, 2, 4)`), invoquant `synop-inspect::NormChecker` (détectant les normes de paramètres ou d'activations explosives/évanescentes) et `synop-inspect::GradientChecker` (vérification par différences finies centrées jusqu'à 64 coordonnées).
2. **Exécution inter-frameworks en direct (`verify_live_torch=True` / `verify_huggingface_live`)** :
   - `verify_pytorch_equivalence` compile le module PyTorch émis en mémoire, charge les poids `PhiloxRng` exacts, exécute à la fois le modèle PyTorch en direct et le `HubOracle` Rust sur des entrées de sonde déterministes pour `batch_dims=(1, 2, 4)`, et vérifie `max_abs_err`, `max_rel_err`, `cosine_similarity` et `non_finite_count`.
   - `verify_huggingface_live` compile le code émis `PretrainedConfig` + `PreTrainedModel` et exécute une passe avant réelle `transformers` + `torch` pour vérifier des logits finis et des formes de sortie exactes.

```python
from synop import translate as st

# Full Hub Certification + Live PyTorch vs Rust HubOracle verification
receipt = st.transpile_code(
    flax_nnx_source,
    target="pytorch",
    certify_hub=True,         # PhiloxRng + f64 HubOracle + NormChecker + GradientChecker
    verify_live_torch=True,   # Compiles & runs emitted PyTorch live vs Rust HubOracle
    batch_dims=(1, 2, 4),
    seed=42,
)
print(receipt.to_markdown())
assert receipt.certification["certified"] is True
assert receipt.live_equivalence["all_passed"] is True
assert receipt.live_equivalence["worst_max_abs_err"] < 1e-5

# Weave ONE HuggingFace config.json into ALL 7 targets at once, then verify HF live
woven = st.weave_all_targets(llama_config_json, is_hf_config=True)
hf_check = st.verify_huggingface_live(
    woven["huggingface"].code,
    woven["huggingface"].extra_files["config.json"],
    batch_size=2,
    seq_len=4,
)
assert hf_check["all_finite"] is True
```

> **Étude de cas réelle de parité numérique — PyTorch `F.gelu(x)` (`erf` exact) vs `approximate="tanh"` (JAX et SynOP)**
>
> Un bogue numérique silencieux bien connu frappe dès qu'un modèle GELU est converti entre PyTorch et JAX/Flax :
> - **Par défaut dans PyTorch**, `F.gelu(x)` évalue la fonction de répartition gaussienne exacte via $\operatorname{erf}(x / \sqrt{2})$.
> - **Par défaut dans JAX**, `jax.nn.gelu(x)` (`approximate=True`) et **SynOP** évaluent l'approximation tanh de Hendrycks & Gimpel :
>   $$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$
>
> Autour de $x \approx \pm 0.8$, ces deux courbes diffèrent d'environ `~2.1e-4` **par couche** — sur un Transformer à 24 couches, cet écart s'accumule au-delà de `1e-3` et rompt la parité des logits. SynOP élimine cette divergence dès le hub : `CodeEmitter` (Mode 1) comme `RewriteRegistry` (Mode 2) émettent explicitement `F.gelu(x, approximate="tanh")` pour PyTorch et `jax.nn.gelu(x, approximate=True)` pour JAX/Flax, atteignant systématiquement `max_abs_err < 1e-5` et `cosine_similarity > 0.999999`.

---

## 3. Mode 2 — Exploration étape par étape de la réécriture chirurgicale de source (`mode="rewrite"` / `"auto"`)

### Pourquoi ne pas aplatir le flux de contrôle dynamique

Le traçage de graphe statique se brise dès qu'un modèle contient une véritable logique d'inférence ou d'entraînement :
- Branches de cache KV autorégressif (`if use_cache:` / `if past_key_value is not None:`)
- Boucles `nn.ModuleList` (`for idx, block in enumerate(self.layers):`)
- Boucles `while` dynamiques, routage Mixture-of-Experts ou méthodes auxiliaires renvoyant des tuples/dictionnaires (`return logits, new_cache`)

Les aplatir en un unique DAG statique supprime des branches ou fige en dur un seul chemin d'exécution. Dès que `has_dynamic_control_flow(source)` détecte l'une de ces constructions, `mode="auto"` active automatiquement le **réécrivain chirurgical AST (`SourceRewriter`)** (`python/synop/translate/source_rewriter.py`).

### Le SSOT Rust `RewriteRegistry` à 58 opérateurs (`crates/synop-translate/src/rewriter.rs`)

Même en Mode 2, **aucun raccourci framework-vers-framework n'est autorisé**. Chaque couche AST, opérateur tensoriel, appel de méthode et argument nommé transite par le `RewriteRegistry` Rust via `N -> CanonicalOpKey -> N` :

- **58 `CanonicalOpKey` répartis en 8 catégories** :
  - **10 Couches / Conteneurs** : `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential`
  - **7 Activations** : `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax`
  - **11 Arithmétique et élément par élément** : `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip`
  - **4 Réductions** : `sum`, `mean`, `max`, `argmax`
  - **13 Forme et construction** : `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like`
  - **2 Attention / Contraction** : `sdpa`, `einsum`
  - **3 RNG à état** : `randn`, `randn_like`, `rand`
  - **8 Mutations en place** : `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid`

#### Projections de symboles et d'arguments nommés du Hub (`dim↔axis`, `keepdim↔keepdims`, `bias↔use_bias`, `eps↔epsilon`)

| Expression source (PyTorch) | Clé Hub SynOP | Projetée `jax_flax_nnx` | Projetée `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |

> **Étude de cas réelle de piège d'aliasing PyTorch — Pourquoi `h = x; h += delta` corrompt silencieusement `x`**
>
> Considérons une boucle résiduelle courante écrite en PyTorch :
> ```python
> h = x
> for layer in self.layers:
>     delta = layer(h)
>     delta.relu_()
>     h += delta  # <-- BUG: mutates caller's `x` in place through alias `h`!
> ```
> Dans PyTorch, `h = x` lie un second nom exactement au même stockage sous-jacent. Exécuter `h += delta` écrase silencieusement `x` — corrompant les connexions résiduelles, les tenseurs de cache KV ou déclenchant `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`. Sous JAX, la mutation en place est tout bonnement interdite.
>
> Le `SourceRewriter` de SynOP purifie les deux mutations à l'intérieur de la boucle en SSA pur tout en laissant la boucle `for` intacte :
> ```python
> delta = jnn.relu(delta)
> h = h + delta
> ```
> `x` n'est jamais muté, chaque tenseur intermédiaire est en SSA immuable et le module réécrit est à la fois pur pour JAX et sûr pour l'autograd PyTorch.

### Élévation RNG à état, avertissements JAX JIT, diffs et squelettes `synop_rust`

- **Élévation `jax.random.split`** : Au sein des branches ou boucles dynamiques, `torch.randn_like(h)` est réécrit en :
  ```python
  rng_key, _synop_subkey_1 = jax.random.split(rng_key)
  noise = jax.random.normal(_synop_subkey_1, h.shape)
  ```
  et `SourceRewriter` injecte automatiquement `rng_key=None` dans la signature de la méthode englobante (tandis que `synop_python` le réécrit en `sc.randn_like(h, seed=...)` déterministe).
- **Avertissements de branchement dépendant des données JAX JIT** : Lorsque vous ciblez JAX/Flax, les conditions lisant des réductions tensorielles (`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`) sont préservées sans casser la logique hôte, annotées en ligne avec `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` et listées dans `receipt.warnings`.
- **Piste d'audit complète** : Chaque réécriture renvoie `receipt.diff` (patch unifié standard), `receipt.rewrite_log` (journal structuré de règles par nœud), `receipt.warnings` et un `receipt.weight_remap_script` généré par Rust.
- **Squelettes structurels Python dynamique → `synop_rust`** : Les modèles statiques émettent des structures Rust complètes et compilables avec leurs méthodes forward. Les réécritures de flux de contrôle Python dynamique ciblant `synop_rust` émettent des squelettes structurels Rust `struct` + `if`/`for` munis de marqueurs explicites `// TODO(synop-hub)` partout où des expressions Python dynamiques requièrent des annotations de types Rust statiques.

```python
from synop import translate as st

receipt = st.transpile_code(dynamic_kv_cache_pytorch, target="jax_flax_nnx", mode="auto")
assert receipt.mode == "rewrite"
print(receipt.diff)          # Exact unified diff of surgical rewrites
print(receipt.warnings)      # JAX JIT data-dependent branch notices (if any)
print(receipt.rewrite_log)   # Every CanonicalOpKey applied

# Or target SynOP Python directly (runs natively on Rust `snn`/`sc` kernels!)
synop_rw = st.rewrite_source(dynamic_kv_cache_pytorch, target="synop_python")
```

---

## 4. Appeler `synop-translate` dans les 6 langages

Parce que `synop-translate` est exporté via `crates/synop-ffi` (**20 symboles C99 purs** + **2 POD à disposition fixe** : `SynopEquivalenceReport` `48B`, `SynopHubCertSummary` `32B`) et `crates/synop-node` (**22 ops N-API**), chaque langage hôte appelle exactement le même hub Rust.

### 1. Python (`synop.translate`)
```python
from synop import translate as st

receipt = st.transpile_hf_config(llama_cfg_json, target="jax_flax_linen", certify_hub=True)
w_flax = st.transpose_2d_f32(w_pytorch_out_in, rows=64, cols=32)
```

### 2. Rust (`synop_translate`)
```rust
use synop_translate::{FrameworkDialect, HubOracle, SynopTranslationHub};

let receipt = SynopTranslationHub::transpile_hf_config(
    llama_cfg_json,
    FrameworkDialect::JaxFlaxNnx,
    Some("TinyLlama"),
)?;
let cert = HubOracle::certify_model_hub(&receipt.canonical_model, &[1, 2, 4], 42)?;
assert!(cert.is_certified());
```

### 3. TypeScript (`@synop-rs/synop`, `SynopTranslateHub`)
```ts
import { translate } from "@synop-rs/synop";

const receipt = translate.SynopTranslateHub.transpileHfConfig(llamaCfg, "jax_flax_nnx");
const wFlax: Float32Array = translate.SynopTranslateHub.transpose2dF32(wTorch, 64, 32);
const rule = translate.SynopTranslateHub.translateSymbolThroughHub("pytorch", "torch.cat", "jax_flax_nnx");
console.log(receipt.weight_entry_count, rule?.target_symbol);
```

### 4. C++20 (`synop/translate.hpp`, `-fno-exceptions -fno-rtti`)
```cpp
#include "synop/translate.hpp"

auto receipt = synop::translate::transpile_hf_config(llama_cfg_json, "pytorch", "TinyLlama");
if (!receipt) {
    std::fprintf(stderr, "translate failed: %.*s\n",
                 static_cast<int>(receipt.error().len), receipt.error().message);
    return 1;
}
auto plan = synop::translate::build_weight_plan(ir_json, "jax_flax_linen");
```

### 5. C# / .NET / Unity (`SynOP.Translate.SynopTranslationHub`)
```csharp
using SynOP.Translate;

var receipt = SynopTranslationHub.TranspileHfConfig(llamaCfgJson, "jax_flax_nnx", "TinyLlama");
if (!receipt.IsOk) throw new InvalidOperationException(receipt.Error.Message);
var hwio = SynopTranslationHub.TransposeOihwToHwioF32(oihwWeights, o: 16, i: 3, kh: 3, kw: 3);
```

### 6. Java 23 Panama FFM (`SynopTranslate`) et Kotlin Multiplatform (`SynopTranslateKmp`)
```java
// Java 23 (jvm/synop-java) — confined Arena + automatic synop_string_free in finally
SynopResult<String> receiptJson = SynopTranslate.transpileHfConfig(llamaCfgJson, "pytorch", "TinyLlama");
if (!receiptJson.isOk()) throw new IllegalStateException(receiptJson.error().message());
```
```kotlin
// Kotlin Multiplatform commonMain (jvm/synop-kmp) — runs on JVM, Android, and iOS
val receipt = SynopTranslateKmp.transpileHfConfig(llamaCfgJson, targetDialect = "jax_flax_nnx")
val plan = SynopTranslateKmp.buildWeightPlan(irJson, targetDialect = "jax_flax_nnx")
```

---

## 5. Périmètre, matrice de vérification et limites honnêtes

### Matrice de vérification en direct de bout en bout

| Langage / Cible | Crate / Suite | Couverture vérifiée |
| :--- | :--- | :--- |
| **Cœur Rust** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 0 crate externe) |
| **FFI C99 pur** | `crates/synop-ffi` | **5 / 5 PASS** (20 symboles C99 + `synop_string_free`, POD vérifiés statiquement `48B`/`32B`) |
| **Python (Zéro-dép + ML en direct)** | `python/synop/translate` | **102 / 102** `.venv` zéro-dép PASS + **17 / 17** `torch 2.10.0` + `transformers 4.57.6` en direct + exécution réelle de noyaux Rust SynOP (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) pour les modèles statiques canoniques et dynamiques `if`/`for`/`ModuleList` |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | **80 / 80** tests Node 20 PASS (22 ops N-API translate, `tsc --noEmit` strict) |
| **C99 & C++20** | `cpp/` (CTest) | **14 / 14** CTest PASS (C99 strict `-pedantic`, `synop_translate_test`, `synop_translate_no_except_test` sous `-fno-exceptions -fno-rtti`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` vérifié `48B`/`32B`) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

### Limites honnêtes et conseils pratiques

- **L'exécution runtime JAX est optionnelle** : Les cibles générées `jax_flax_linen`, `jax_flax_nnx` et `jax_pure` sont vérifiées avec `ast.parse` + `compile` et l'algèbre exacte de transposition de poids Rust (`OutIn <-> InOut`, `OIHW <-> HWIO`, découpage/fusion QKV, permutation RoPE). L'exécution JAX en direct nécessite d'installer `jax` et `flax` dans votre environnement Python.
- **Python dynamique → `synop_rust`** : Les modèles statiques canoniques émettent des structures Rust complètes et compilables avec fonctions forward. Les réécritures de flux de contrôle Python dynamique ciblant `synop_rust` émettent des squelettes structurels `struct` + `if`/`for` avec marqueurs explicites `// TODO(synop-hub)` partout où des expressions Python dynamiques nécessitent des annotations de types Rust statiques.
- **Les ops personnalisés ne sont jamais ignorés en silence** : Les couches ou opérateurs non reconnus demeurent explicites en tant que `LayerKind::Custom` / `GraphOp::CustomOp`, émettent un `SeverityLevel::Warn` et abaissent honnêtement `verification.coverage_pct` afin que vous puissiez inspecter chaque écart avant déploiement.
- **Vérifiez toujours `receipt.warnings` avant de déployer sur JAX** : Passez en revue chaque annotation `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` avant d'envelopper le code réécrit dans `@jax.jit`.
