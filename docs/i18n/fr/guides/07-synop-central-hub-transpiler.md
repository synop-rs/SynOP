# 07 — Transpileur Central Hub SynOP & réécrivain chirurgical de sources (`synop-translate`)

:::tldr
- **Objectif** | Convertir modèles ML, poids et code Python dynamique entre 7 dialectes (`synop_rust`, `synop_python`, `pytorch`, `huggingface`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`) via un unique hub pure-Rust.
- **Ordre** | Choisir le mode (`auto` / `canonical` / `rewrite`) -> ingérer & purifier (7 passes) -> remapper les poids -> certifier via `HubOracle` / runtime en direct -> émettre 1 ou les 7 cibles.
- **Garantie** | `#![forbid(unsafe_code)]`, 0 crate externe, zéro `.unwrap()` en production, `max_abs_err < 1e-5` et `cosine_similarity > 0.999999` sur les portes d'équivalence PyTorch/HF en direct.
:::

## 1. Architecture en étoile & choix du mode

`synop-translate` (**Axe Interop 1**) remplace $N(N - 1) = 42$ ponts deux-à-deux pour $N = 7$ dialectes par $2N = 14$ rayons autour d'une unique source de vérité Rust.

:::compare
@col bad Maillage deux-à-deux ($N \times N = 42$ traducteurs)
- **Dérive quadratique** : Corriger une permutation RoPE ou l'approximation GELU dans `PyTorch -> Flax Linen` laisse `HF -> Flax NNX` et `PyTorch -> Pure JAX` désynchronisés.
- **Contrôles de sûreté dupliqués** : Purification SSA sur place, remontée RNG, marquage `MaskSafe` et règles de layout Conv2d divergent d'une paire à l'autre.
- **Aucun oracle partagé** : Les bugs communs à deux frameworks restent invisibles sans référence canonique.

@col good Hub-and-Spoke SynOP ($2N = 14$ rayons)
- **Passe de vérification unique** : `DialectVerifier`, `WeightTranslator` et `HubOracle` s'exécutent une seule fois en pure Rust.
- **Algèbre de layout exacte** : Chaque paramètre se normalise en `OutIn` / `Oihw` / QKV séparé avant projection cible.
- **Sortie auditable** : Chaque conversion produit le code cible, un `MigrationReceipt` et un script autonome de remappage safetensors.
:::

`transpile_code(..., mode="auto")` analyse l'entrée avec `has_dynamic_control_flow(source)` et dirige les graphes statiques vers le **Hub IR canonique**, et le contrôle de flux Python dynamique (`if`, `for`, `while`, cache KV, `nn.ModuleList`) vers le **SourceRewriter AST chirurgical**.

```mermaid
flowchart TD
    SRC["Entrée source<br/>PyTorch / HF / Flax / SynOP"]:::copper --> DET{"mode='auto'<br/>Flux de contrôle dynamique ?"}

    subgraph CAN_LANE["Mode 1 : Hub IR canonique"]
        CAN["Ingestion IR canonique<br/>AST / HF -&gt; SynopCanonicalModel"]
        VER["DialectVerifier + WeightTranslator<br/>7 passes SSA · Algèbre layout"]
        ORA["HubOracle + Émetteur 7 cibles<br/>Référence f64 · Tous les 7 dialectes"]
    end

    subgraph SRW_LANE["Mode 2 : Réécrivain AST chirurgical"]
        SRW["Surgical SourceRewriter<br/>Préserve if / for / cache KV"]
        REG["RewriteRegistry 58 ops (SSOT)<br/>N -&gt; CanonicalOpKey -&gt; N"]
        DIFF["Source réécrite + Diff<br/>Alertes JIT + Script poids"]
    end

    REC["MigrationReceipt<br/>Code · Plan poids · Journal d'audit"]:::safe

    DET -->|"Statique / Config HF"| CAN
    CAN --> VER
    VER --> ORA
    ORA --> REC

    DET -->|"Logique hôte dynamique"| SRW
    SRW <-->|"Requête symbole &amp; kwarg"| REG
    REG --> DIFF
    DIFF --> REC
```

:::compare
@col a Mode 1 : Hub IR canonique
- Analyse un AST Python statique, un `config.json` HuggingFace ou un JSON IR canonique en `SynopCanonicalModel` (`schema_version = 1`).
- Exécute les 7 passes `DialectVerifier`, la certification `PhiloxRng` + `HubOracle` `f64` et le tissage 1-vers-7 (`weave_all_targets`).
- Émet du code complet et compilable pour les 7 cibles ainsi que `extra_files["config.json"]` pour `target="huggingface"`.

@col b Mode 2 : Réécrivain AST chirurgical
- Préserve mot pour mot `if use_cache:`, `for layer in self.layers:`, `while`, le routage MoE et les retours tuple/dict.
- Interroge le `RewriteRegistry` Rust de 58 opérateurs (`N -> CanonicalOpKey -> N`) pour chaque couche, opérateur tenseur, méthode et kwarg (`dim<->axis`, `bias<->use_bias`, `eps<->epsilon`).
- Produit la source réécrite, un `diff` unifié, `rewrite_log`, les avertissements de branches dépendantes des données JAX JIT et un script de remappage des poids.
:::

:::cards
@card [DÉFAUT] `mode="auto"`
Appelle `has_dynamic_control_flow(source)` pour choisir `canonical` sur les modèles statiques / configs HF et `rewrite` sur le contrôle de flux Python dynamique.

@card [STATIQUE / CERTIF] `mode="canonical"`
Force l'émission IR `SynopCanonicalModel`, le tissage 7 cibles, la certification `HubOracle` `f64` et les tests d'équivalence PyTorch / HuggingFace en direct.

@card [AST DYNAMIQUE] `mode="rewrite"`
Préserve le contrôle de flux Python hôte tout en purifiant l'aliasing sur place (`+=`, `relu_`) en SSA et en remontant le RNG à état vers `jax.random.split` ou `sc.randn_like` déterministe.
:::

---

## 2. Séquence de certification canonique

Toute migration en Mode 1 suit un pipeline déterministe, de l'ingestion source à l'émission cible en passant par la certification pure-Rust.

```mermaid
sequenceDiagram
    autonumber
    participant Source as Source / Config HF
    participant Ingest as Ingestion
    participant Verifier as DialectVerifier
    participant Oracle as HubOracle
    participant Weights as WeightTranslator
    participant Emitter as CodeEmitter

    Source->>Ingest: AST Python ou config.json
    Ingest->>Verifier: IR SynopCanonicalModel
    Verifier->>Verifier: 7 passes (SSA, Philox, MaskSafe)
    Verifier->>Oracle: IR vérifiée + InspectReport
    Oracle->>Oracle: PhiloxRng + référence f64 + Norm/Grad
    Verifier->>Weights: ParamSpecs canoniques (OutIn / OIHW)
    Weights->>Emitter: WeightRemapPlan + script safetensors
    Oracle-->>Emitter: HubCertificationReport
    Emitter-->>Source: Code cible (1 ou 7) + MigrationReceipt
```

:::steps
#### 1. Ingérer la source ou le `config.json` HF
Analysez un AST Python (`transpile_code`), un `config.json` HuggingFace (`ingest_hf_config_json`, couvrant 11 familles / 20 `model_type` et les sous-blocs `text_config` / `vision_config`) ou un JSON IR existant (`SynopCanonicalModel::from_json`) dans un graphe canonique unique.

#### 2. Purifier et vérifier (7 passes déterministes)
`DialectVerifier::purify_and_verify(&mut model)` produit un `VerificationReport` adossé à `synop-inspect::InspectReport` :
1. **`inplace_to_ssa`** : Réécrit `+=`/`add_`, `-=`/`sub_`, `*=`/`mul_`, `relu_`, `silu_`, `gelu_`, `tanh_`, `sigmoid_` en nœuds SSA purs ; tout opérateur sur place inconnu émet `SeverityLevel::Critical` (`inplace_unpurifiable`) et bloque l'émission.
2. **`stateful_rng_to_philox`** : Convertit les nœuds `GraphOp::RandomNormal` sans `prng_key` en flux déterministes `synop_philox_key_{idx}`.
3. **SSA acyclique Def-Before-Use** : Vérifie l'unicité des IDs de couche/nœud/entrée, l'ordre topologique et la validité des cibles `CallLayer`.
4. **Invariants d'hyperparamètres** : Rejette `dim == 0`, `eps` non fini/non positif, `num_heads % num_kv_heads != 0`, dropout `p < 0` ou `p >= 1` et `Scale::factor` non fini.
5. **Propagation de teinte `MaskSafe`** : Suit `-inf` depuis `GraphOp::CausalMask` et impose la purification Softmax (`MaskSafe -> Finite`).
6. **Synthèse des paramètres & audit `tied_to`** : Synthétise les `ParamSpec` canoniques et vérifie l'existence de chaque alias `tied_to` dans `model.params`.
7. **Comptabilité honnête des ops `Custom`** : Émet `SeverityLevel::Warn` pour `LayerKind::Custom` / `GraphOp::CustomOp` et calcule `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`.

#### 3. Remapper les poids entre layouts
`WeightTranslator` compile les `ParamSpec` canoniques (`OutIn`, `Oihw`, Q/K/V séparés) en un `WeightRemapPlan` JSON et embarque un script Python 3 safetensors autonome (`receipt.weight_remap_script`) protégé par `_check_finite(...)` contre `NaN`/`Inf`.

```bash
python -c '
from synop import translate as st
receipt = st.transpile_hf_config(open("config.json").read(), target="jax_flax_nnx")
open("remap_to_flax.py", "w").write(receipt.weight_remap_script)
'
python remap_to_flax.py model_pytorch.safetensors model_flax_nnx.safetensors
```

#### 4. Certifier l'équivalence numérique
`HubOracle::certify_model_hub` initialise les paramètres via `PhiloxRng` (`init_deterministic_params`), exécute le calcul de référence accumulé en `f64` (`execute_canonical_f32`) sur `batch_dims=(1, 2, 4)` et lance `NormChecker` + `GradientChecker` (jusqu'à 64 coordonnées par différences finies). Activer `verify_live_torch=True` ou appeler `verify_huggingface_live` compile et exécute le modèle émis face à l'oracle de référence Rust.

```python
from synop import translate as st

receipt = st.transpile_code(
    flax_nnx_source,
    target="pytorch",
    certify_hub=True,         # PhiloxRng + f64 HubOracle + NormChecker + GradientChecker
    verify_live_torch=True,   # Live PyTorch forward pass vs Rust HubOracle
    batch_dims=(1, 2, 4),
    seed=42,
)
assert receipt.certification["certified"] is True
assert receipt.live_equivalence["all_passed"] is True
assert receipt.live_equivalence["worst_max_abs_err"] < 1e-5
```

> **Garde de parité GELU** : Par défaut, `F.gelu(x)` de PyTorch utilise $\operatorname{erf}(x/\sqrt{2})$ exact alors que JAX (`approximate=True`) et SynOP utilisent l'approximation tanh — un écart de `~2.1e-4` par couche près de $x \approx \pm 0.8$ qui dépasse `1e-3` sur 24 couches. `CodeEmitter` et `RewriteRegistry` émettent explicitement `F.gelu(x, approximate="tanh")` et `jax.nn.gelu(x, approximate=True)`.

$$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$

#### 5. Émettre 1 ou les 7 cibles (ou réécrire l'AST chirurgicalement)
Tissez un modèle statique ou un `config.json` HF vers les 7 cibles en une passe, ou réécrivez chirurgicalement du code PyTorch dynamique tout en conservant `if`/`for`/`ModuleList`.

```python
from synop import translate as st

# Static / HF: weave all 7 targets and run live HuggingFace check
woven = st.weave_all_targets(llama_config_json, is_hf_config=True)
hf_check = st.verify_huggingface_live(
    woven["huggingface"].code,
    woven["huggingface"].extra_files["config.json"],
    batch_size=2,
    seq_len=4,
)
assert hf_check["all_finite"] is True

# Dynamic control flow: surgical AST rewrite preserving host logic
rw = st.transpile_code(dynamic_kv_cache_pytorch, target="jax_flax_nnx", mode="auto")
assert rw.mode == "rewrite"
print(rw.diff, rw.warnings, rw.rewrite_log)
synop_rw = st.rewrite_source(dynamic_kv_cache_pytorch, target="synop_python")
```
:::

### Garde-fous du réécrivain chirurgical (Mode 2)

:::compare
@col bad Bug d'aliasing sur place PyTorch
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta.relu_()
    h += delta  # Mutates caller's `x` in place!
```
Écrase les entrées résiduelles ou tenseurs KV en cache, casse l'autograd et est interdit dans JAX.

@col good SSA purifié (boucle préservée)
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta = jnn.relu(delta)
    h = h + delta
```
Conserve la boucle `for` intacte tout en gardant `x` immuable et pur JAX.
:::

- **Remontée du RNG à état** : Réécrit `torch.randn_like(h)` en `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)` et injecte `rng_key=None` dans la signature (ou émet `sc.randn_like(h, seed=...)` déterministe pour `synop_python`).
- **Avertissements de branche JAX JIT** : Les conditions dépendantes des données (`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`) restent intactes avec annotations `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` et entrées dans `receipt.warnings`.
- **Python dynamique -> `synop_rust`** : Émet un squelette Rust structurel `struct` + `if`/`for` ponctué de marqueurs `// TODO(synop-hub)` partout où des expressions Python dynamiques exigent un typage Rust statique.

---

## 3. Appeler le Hub depuis les 6 langages

`synop-translate` exporte **20 symboles C99 purs** + **2 structures POD à layout fixe** (`SynopEquivalenceReport` `48 o`, `SynopHubCertSummary` `32 o`) via `crates/synop-ffi` et **22 ops N-API** via `crates/synop-node`.

:::tabs group=lang
@tab [py] Python
```python
from synop import translate as st

receipt = st.transpile_hf_config(llama_cfg_json, target="jax_flax_linen", certify_hub=True)
w_flax = st.transpose_2d_f32(w_pytorch_out_in, rows=64, cols=32)
print(receipt.to_markdown())
```

@tab [rs] Rust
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

@tab [ts] TypeScript
```ts
import { translate } from "@synop-rs/synop";

const receipt = translate.SynopTranslateHub.transpileHfConfig(llamaCfg, "jax_flax_nnx");
const wFlax: Float32Array = translate.SynopTranslateHub.transpose2dF32(wTorch, 64, 32);
const rule = translate.SynopTranslateHub.translateSymbolThroughHub("pytorch", "torch.cat", "jax_flax_nnx");
console.log(receipt.weight_entry_count, rule?.target_symbol);
```

@tab [cpp] C++20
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

@tab [cs] C# / Unity
```csharp
using SynOP.Translate;

var receipt = SynopTranslationHub.TranspileHfConfig(llamaCfgJson, "jax_flax_nnx", "TinyLlama");
if (!receipt.IsOk) throw new InvalidOperationException(receipt.Error.Message);
var hwio = SynopTranslationHub.TransposeOihwToHwioF32(oihwWeights, o: 16, i: 3, kh: 3, kw: 3);
```

@tab [java] Java 23 / KMP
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
:::

---

## 4. Référence approfondie

:::details Schéma IR SynopCanonicalModel & exemple JSON
`SynopCanonicalModel` (`crates/synop-translate/src/ir.rs`, `CANONICAL_IR_SCHEMA_VERSION = 1`) sérialise et relit du JSON RFC 8259 strict via `to_json()` / `from_json()` sans dépendance externe.

- **Dialectes & ports typés** : `FrameworkDialect` (`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, `metadata` et `TensorPort { name, shape, dtype }` (`F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`).
- **15 `LayerKind`** : `Linear`, `Embedding`, `Conv2d`, `Dropout`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention`, `MlaAttention`, `SsmMamba`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`, `Custom { op_name, attrs }`.
- **20 `GraphOp` SSA purs** : `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **Paramètres & piste d'audit** : `params: Vec<ParamSpec>` (canonique `OutIn`, `Oihw`, Q/K/V séparés, `ParamRole` : `Weight | Bias | Buffer | TiedAlias`, `tied_to: Option<String>`) et `rewrites: Vec<RewriteRecord>` (`kind`, `location`, `detail`).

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
:::

:::details 11 familles HuggingFace (20 model_types)
`ingest_hf_config_json(config_json, model_name_override)` (`crates/synop-translate/src/hf_ingest.rs`) analyse le JSON en pure Rust (zéro `serde_json`), lit les blocs imbriqués `text_config` (Gemma) et `vision_config` (ViT/DINOv2/SigLIP) et déploie jusqu'à `DEFAULT_MAX_EXPANDED_LAYERS = 64` blocs. L'émission vers `target="huggingface"` génère à la fois `PretrainedConfig` + `PreTrainedModel` (`receipt.code`) et `receipt.extra_files["config.json"]` pour `AutoConfig.from_pretrained(...)`.

| # | Famille | Chaînes `model_type` | Couches canoniques déployées dans `SynopCanonicalModel` |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` finale + `Linear` (`lm_head`, `tied_to` optionnel) |
| 2 | **Qwen** | `qwen2`, `qwen3` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + métadonnées biais QKV / QK-norm] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` finale + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + métadonnées fenêtre glissante + RoPE] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` finale + `lm_head` |
| 4 | **Gemma** | `gemma`, `gemma2`, `gemma3` | `Embedding` (lit `text_config` imbriqué) + $L \times$ (`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`) + `RmsNorm` finale + `lm_head` liée |
| 5 | **DeepSeek** | `deepseek_v2`, `deepseek_v3` | `Embedding` + $L \times$ (`RmsNorm` + `MlaAttention` [rangs LoRA KV/Q + dim tête RoPE] + `RmsNorm` + `SwiGluMlp` dense ou `MoeBlock` creux) + `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]) + `RmsNorm` finale + `lm_head` |
| 7 | **Mamba** | `mamba`, `mamba2` | `Embedding` + $L \times$ (`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]) + `RmsNorm` finale + `lm_head` |
| 8 | **GPT** | `gpt2`, `gpt_neox` | `Embedding` + $L \times$ (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + `LayerNorm` finale + `lm_head` |
| 9 | **Vision Transformer** | `vit`, `dinov2`, `siglip` | Patch embedding `Conv2d` (lit `vision_config` imbriqué) + $L \times$ (`LayerNorm` + `MultiHeadAttention` [non causale] + `LayerNorm` + `GeluMlp`) + `LayerNorm` finale |
| 10 | **Whisper** | `whisper` | Tronc audio `Conv2d` 2 couches + $L \times$ blocs encodeur (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + `LayerNorm` finale |
| 11 | **Diffusion Transformer** | `dit`, `flux` | Projection `Linear` patch/latent + $L \times$ (`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [non causale] + `GeluMlp`/`SwiGluMlp`) + `Linear` finale |
:::

:::details Permutations de layout WeightTranslator & script de remappage
`WeightTranslator` (`crates/synop-translate/src/weights.rs`) utilise une arithmétique d'indices protégée contre le débordement pour générer le `WeightRemapPlan` JSON et des scripts Python 3 autonomes (`numpy` + `safetensors.numpy`) dotés de la validation `_check_finite(...)`.

| Variante `WeightTransform` | Frontière de framework | Permutation mathématique exacte | Noyau Rust / Python / C99 |
| :--- | :--- | :--- | :--- |
| `Identity` | Copies à layout identique (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ <-> Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` -> Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` -> PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | `c_attn` / `qkv_proj` fusionné <-> `q_proj`, `k_proj`, `v_proj` séparés | Découpage / concaténation par lignes sur `[q_dim + k_dim + v_dim, in_dim]` | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama entrelacé `(re0, im0, ...)` -> HuggingFace demi-coupé | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace demi-coupé -> Meta Llama entrelacé | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | `lm_head.weight` liée <-> `embed_tokens.weight` | Copie le tenseur source canonique et vérifie sa finitude | `TiedAlias { source_key }` |
:::

:::details RewriteRegistry 58 opérateurs & règles de projection
`crates/synop-translate/src/rewriter.rs` définit 58 `CanonicalOpKey` répartis en 8 catégories (interrogés par `python/synop/translate/source_rewriter.py`) :

| Catégorie | Nb | Membres `CanonicalOpKey` |
| :--- | :-: | :--- |
| **Couches / conteneurs** | 10 | `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential` |
| **Activations** | 7 | `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax` |
| **Arithmétique & élémentaire** | 11 | `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip` |
| **Réductions** | 4 | `sum`, `mean`, `max`, `argmax` |
| **Formes & construction** | 13 | `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like` |
| **Attention / contraction** | 2 | `sdpa`, `einsum` |
| **RNG à état** | 3 | `randn`, `randn_like`, `rand` |
| **Mutations sur place** | 8 | `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid` |

Exemples de projections de symboles et d'arguments nommés (`dim<->axis`, `keepdim<->keepdims`, `bias<->use_bias`, `eps<->epsilon`) :

| Expression source (PyTorch) | Clé Hub SynOP | Projection `jax_flax_nnx` | Projection `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |
:::

:::details Matrice de vérification en direct & limites explicites
| Langage / cible | Crate / suite | Couverture vérifiée |
| :--- | :--- | :--- |
| **Cœur Rust** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 0 crate externe) |
| **FFI C99 pure** | `crates/synop-ffi` | **5 / 5 PASS** (20 symboles C99 + `synop_string_free`, PODs `48 o`/`32 o` vérifiés statiquement) |
| **Python (Zéro-dep + ML live)** | `python/synop/translate` | **102 / 102** `.venv` zéro-dep PASS + **17 / 17** en direct `torch 2.10.0` + `transformers 4.57.6` + noyaux Rust SynOP (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) pour modèles statiques et dynamiques `if`/`for`/`ModuleList` |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | **80 / 80** tests Node 20 PASS (22 ops translate N-API, `tsc --noEmit` strict) |
| **C99 & C++20** | `cpp/` (CTest) | **14 / 14** CTest PASS (C99 strict `-pedantic`, `synop_translate_test`, `synop_translate_no_except_test` sous `-fno-exceptions -fno-rtti`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` vérifié `48 o`/`32 o`) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

**Limites explicites** :
- **Runtime JAX optionnel** : Les cibles émises `jax_flax_linen`, `jax_flax_nnx` et `jax_pure` passent `ast.parse` + `compile` et les tests Rust de transposition de poids ; l'exécution en direct requiert `jax` et `flax` installés.
- **Python dynamique -> `synop_rust`** : Les modèles canoniques statiques produisent des structures Rust et fonctions forward compilables ; les réécritures dynamiques produisent un squelette `struct` + `if`/`for` avec marqueurs `// TODO(synop-hub)`.
- **Aucun abandon silencieux** : Les couches ou opérateurs inconnus restent `LayerKind::Custom` / `GraphOp::CustomOp`, émettent `SeverityLevel::Warn` et abaissent `verification.coverage_pct`.
- **Inspecter les alertes JAX JIT** : Passez en revue chaque entrée `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` dans `receipt.warnings` avant d'envelopper le code dans `@jax.jit`.
:::
