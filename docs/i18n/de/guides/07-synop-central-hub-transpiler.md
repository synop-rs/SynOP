# 07 — SynOP Central Hub Transpiler & Chirurgischer Source-Rewriter (`synop-translate`)

:::tldr
- **Ziel** | ML-Modelle, Gewichte und dynamischen Python-Code über 7 Dialekte (`synop_rust`, `synop_python`, `pytorch`, `huggingface`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`) durch einen reinen Rust-Hub konvertieren.
- **Reihenfolge** | Modus wählen (`auto` / `canonical` / `rewrite`) -> einlesen & bereinigen (7 Pässe) -> Gewichte umordnen -> mit `HubOracle` / Live-Runtime zertifizieren -> 1 oder alle 7 Ziele ausgeben.
- **Garantie** | `#![forbid(unsafe_code)]`, 0 externe Crates, null `.unwrap()` in Produktivpfaden, `max_abs_err < 1e-5` und `cosine_similarity > 0.999999` auf Live-PyTorch/HF-Äquivalenz-Gates.
:::

## 1. Hub-and-Spoke-Architektur & Moduswahl

`synop-translate` (**Interop-Achse 1**) ersetzt $N(N - 1) = 42$ paarweise Brücken für $N = 7$ Dialekte durch $2N = 14$ Speichen rund um eine einzige Rust-Single-Source-of-Truth.

:::compare
@col bad Paarweises Netz ($N \times N = 42$ Übersetzer)
- **Quadratischer Drift**: Korrekturen an RoPE-Permutation oder GELU-Approximation in `PyTorch -> Flax Linen` lassen `HF -> Flax NNX` und `PyTorch -> Pure JAX` auseinanderlaufen.
- **Duplizierte Sicherheitsprüfungen**: In-Place-SSA-Bereinigung, RNG-Lifting, `MaskSafe`-Tainting und Conv2d-Layoutregeln driften zwischen Paaren.
- **Kein gemeinsames Orakel**: Gemeinsame Fehler zweier Frameworks bleiben ohne kanonische Referenz unentdeckt.

@col good SynOP Hub-and-Spoke ($2N = 14$ Speichen)
- **Ein einziger Prüfpass**: `DialectVerifier`, `WeightTranslator` und `HubOracle` laufen einmalig in reinem Rust.
- **Exakte Layout-Algebra**: Jeder Parameter wird vor der Zielprojektion auf kanonisches `OutIn` / `Oihw` / unverschmolzenes QKV normalisiert.
- **Auditierbare Ausgabe**: Jede Konvertierung liefert Zielcode, einen `MigrationReceipt` und ein eigenständiges Safetensors-Remap-Skript.
:::

`transpile_code(..., mode="auto")` prüft die Eingabe mit `has_dynamic_control_flow(source)` und leitet statische Graphen in den **Canonical IR Hub** sowie dynamischen Python-Kontrollfluss (`if`, `for`, `while`, KV-Cache, `nn.ModuleList`) in den **chirurgischen AST-SourceRewriter**.

```mermaid
flowchart TD
    SRC["Quell-Eingabe<br/>PyTorch / HF / Flax / SynOP"]:::copper --> DET{"mode='auto'<br/>Dynamischer Kontrollfluss?"}

    subgraph CAN_LANE["Modus 1: Canonical IR Hub"]
        CAN["Canonical-IR-Einlesen<br/>AST / HF -&gt; SynopCanonicalModel"]
        VER["DialectVerifier + WeightTranslator<br/>7 SSA-Pässe · Layout-Algebra"]
        ORA["HubOracle + 7-Ziel-Emitter<br/>f64-Golden · Alle 7 Dialekte"]
    end

    subgraph SRW_LANE["Modus 2: Chirurgischer AST-Rewriter"]
        SRW["Chirurgischer SourceRewriter<br/>Erhält if / for / KV-Cache"]
        REG["58-Op RewriteRegistry (SSOT)<br/>N -&gt; CanonicalOpKey -&gt; N"]
        DIFF["Umgeschriebener Code + Diff<br/>JIT-Warnungen + Gewichts-Skript"]
    end

    REC["MigrationReceipt<br/>Code · Gewichtsplan · Audit-Log"]:::safe

    DET -->|"Statisch / HF-Config"| CAN
    CAN --> VER
    VER --> ORA
    ORA --> REC

    DET -->|"Dynamische Host-Logik"| SRW
    SRW <-->|"Symbol- &amp; Kwarg-Abfrage"| REG
    REG --> DIFF
    DIFF --> REC
```

:::compare
@col a Modus 1: Canonical IR Hub
- Parst statischen Python-AST, HuggingFace-`config.json` oder kanonisches IR-JSON in `SynopCanonicalModel` (`schema_version = 1`).
- Führt alle 7 `DialectVerifier`-Pässe, `PhiloxRng`- + `f64`-`HubOracle`-Zertifizierung und 1-zu-7-Zielerzeugung (`weave_all_targets`) aus.
- Erzeugt vollständigen, kompilierbaren Code für alle 7 Ziele plus begleitende `extra_files["config.json"]` für `target="huggingface"`.

@col b Modus 2: Chirurgischer AST-Rewriter
- Bewahrt Host-`if use_cache:`, `for layer in self.layers:`, `while`, MoE-Routing und Tupel-/Dict-Rückgaben unverändert.
- Fragt Rusts 58-Op-`RewriteRegistry` (`N -> CanonicalOpKey -> N`) für jede Schicht, Tensor-Op, Methode und jedes Kwarg (`dim<->axis`, `bias<->use_bias`, `eps<->epsilon`) ab.
- Liefert umgeschriebenen Quellcode, Unified-`diff`, `rewrite_log`, JAX-JIT-Warnungen bei datenabhängigen Verzweigungen und ein Gewichts-Remap-Skript.
:::

:::cards
@card [DEFAULT] `mode="auto"`
Ruft `has_dynamic_control_flow(source)` auf, um `canonical` für statische Modelle / HF-Configs und `rewrite` für dynamischen Python-Kontrollfluss zu wählen.

@card [STATIC / CERTIFY] `mode="canonical"`
Erzwingt `SynopCanonicalModel`-IR-Ausgabe, 7-Ziel-Weaving, `HubOracle`-`f64`-Zertifizierung und Live-Äquivalenzprüfungen gegen PyTorch / HuggingFace.

@card [DYNAMIC AST] `mode="rewrite"`
Erhält den Python-Kontrollfluss, bereinigt aber In-Place-Aliasing (`+=`, `relu_`) nach SSA und hebt zustandsbehaftetes RNG nach `jax.random.split` oder deterministischem `sc.randn_like` an.
:::

---

## 2. Kanonische Zertifizierungssequenz

Jede Modus-1-Migration durchläuft eine deterministische Pipeline vom Einlesen über die reine Rust-Zertifizierung bis zur Zielcode-Erzeugung.

```mermaid
sequenceDiagram
    autonumber
    participant Source as Quelle / HF-Config
    participant Ingest as Ingest
    participant Verifier as DialectVerifier
    participant Oracle as HubOracle
    participant Weights as WeightTranslator
    participant Emitter as CodeEmitter

    Source->>Ingest: Python-AST oder config.json
    Ingest->>Verifier: SynopCanonicalModel-IR
    Verifier->>Verifier: 7 Pässe (SSA, Philox, MaskSafe)
    Verifier->>Oracle: Verifizierte IR + InspectReport
    Oracle->>Oracle: PhiloxRng + f64-Golden + Norm/Grad
    Verifier->>Weights: Kanonische ParamSpecs (OutIn / OIHW)
    Weights->>Emitter: WeightRemapPlan + Safetensors-Skript
    Oracle-->>Emitter: HubCertificationReport
    Emitter-->>Source: Zielcode (1 oder 7) + MigrationReceipt
```

:::steps
#### 1. Quelle oder HF-Config einlesen
Parsen Sie Python-AST (`transpile_code`), HuggingFace-`config.json` (`ingest_hf_config_json` mit 11 Familien / 20 `model_type`s sowie verschachtelter `text_config` / `vision_config`) oder vorhandenes IR-JSON (`SynopCanonicalModel::from_json`) in einen kanonischen Graphen.

#### 2. Bereinigen & verifizieren (7 deterministische Pässe)
`DialectVerifier::purify_and_verify(&mut model)` erstellt einen `VerificationReport` auf Basis von `synop-inspect::InspectReport`:
1. **`inplace_to_ssa`**: Schreibt `+=`/`add_`, `-=`/`sub_`, `*=`/`mul_`, `relu_`, `silu_`, `gelu_`, `tanh_`, `sigmoid_` in reine SSA-Knoten um; unbekannte In-Place-Ops melden `SeverityLevel::Critical` (`inplace_unpurifiable`) und blockieren die Ausgabe.
2. **`stateful_rng_to_philox`**: Hebt `GraphOp::RandomNormal`-Knoten mit leerem `prng_key` in deterministische `synop_philox_key_{idx}`-Streams an.
3. **Azyklisches SSA Def-Before-Use**: Prüft eindeutige Layer-/Knoten-/Input-IDs, topologische Ordnung und gültige `CallLayer`-Ziele.
4. **Hyperparameter-Invarianten**: Lehnt `dim == 0`, nicht-endliches/nicht-positives `eps`, `num_heads % num_kv_heads != 0`, Dropout `p < 0` oder `p >= 1` sowie nicht-endliches `Scale::factor` ab.
5. **`MaskSafe`-Taint-Propagation**: Verfolgt `-inf` ab `GraphOp::CausalMask` und erzwingt Softmax-Bereinigung (`MaskSafe -> Finite`).
6. **Parameter-Synthese & `tied_to`-Audit**: Synthetisiert kanonische `ParamSpec`s und prüft, dass jeder `tied_to`-Alias in `model.params` existiert.
7. **Ehrliche `Custom`-Op-Abrechnung**: Meldet `SeverityLevel::Warn` für `LayerKind::Custom` / `GraphOp::CustomOp` und berechnet `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`.

#### 3. Gewichte zwischen Layouts umordnen
`WeightTranslator` kompiliert kanonische `ParamSpec`s (`OutIn`, `Oihw`, unverschmolzenes Q/K/V) in einen JSON-`WeightRemapPlan` und bettet ein eigenständiges Python-3-Safetensors-Remap-Skript (`receipt.weight_remap_script`) mit `_check_finite(...)`-Schutz gegen `NaN`/`Inf` ein.

```bash
python -c '
from synop import translate as st
receipt = st.transpile_hf_config(open("config.json").read(), target="jax_flax_nnx")
open("remap_to_flax.py", "w").write(receipt.weight_remap_script)
'
python remap_to_flax.py model_pytorch.safetensors model_flax_nnx.safetensors
```

#### 4. Numerische Äquivalenz zertifizieren
`HubOracle::certify_model_hub` initialisiert Parameter per `PhiloxRng` (`init_deterministic_params`), führt `f64`-akkumulierte Referenzmathematik (`execute_canonical_f32`) über `batch_dims=(1, 2, 4)` aus und prüft mit `NormChecker` + `GradientChecker` (bis zu 64 Finite-Differenzen-Koordinaten). Mit `verify_live_torch=True` oder `verify_huggingface_live` wird das erzeugte Modell direkt kompiliert und gegen das Rust-Golden-Orakel verglichen.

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

> **GELU-Paritäts-Guard**: PyTorchs Standard-`F.gelu(x)` nutzt exaktes $\operatorname{erf}(x/\sqrt{2})$, während JAX (`approximate=True`) und SynOP die Tanh-Approximation verwenden — eine Abweichung von `~2.1e-4` pro Schicht nahe $x \approx \pm 0.8$, die über 24 Schichten über `1e-3` hinauswächst. Sowohl `CodeEmitter` als auch `RewriteRegistry` geben daher explizit `F.gelu(x, approximate="tanh")` und `jax.nn.gelu(x, approximate=True)` aus.

$$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$

#### 5. 1 oder alle 7 Ziele ausgeben (oder chirurgisch umschreiben)
Erzeugen Sie aus einem statischen Modell oder einer HF-`config.json` alle 7 Ziele auf einmal, oder schreiben Sie dynamischen PyTorch-Code unter Erhalt von `if`/`for`/`ModuleList` chirurgisch um.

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

### Schutzmechanismen des chirurgischen Rewriters (Modus 2)

:::compare
@col bad PyTorch-In-Place-Aliasing-Fehler
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta.relu_()
    h += delta  # Mutates caller's `x` in place!
```
Überschreibt Residual-Eingaben / gecachte KV-Tensoren, zerstört Autograd und ist in JAX unzulässig.

@col good Bereinigtes SSA (Schleife erhalten)
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta = jnn.relu(delta)
    h = h + delta
```
Belässt die `for`-Schleife unverändert, hält `x` aber unveränderlich und JAX-rein.
:::

- **Zustandsbehaftetes RNG-Lifting**: Wandelt `torch.randn_like(h)` in `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)` um und ergänzt `rng_key=None` in der Methodensignatur (oder erzeugt deterministisches `sc.randn_like(h, seed=...)` für `synop_python`).
- **JAX-JIT-Verzweigungswarnungen**: Datenabhängige Bedingungen (`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`) bleiben mit Inline-Hinweis `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` und Einträgen in `receipt.warnings` erhalten.
- **Dynamisches Python -> `synop_rust`**: Erzeugt strukturelle Rust-`struct`- + `if`/`for`-Skelette mit expliziten `// TODO(synop-hub)`-Markierungen überall dort, wo dynamische Python-Ausdrücke statische Rust-Typen erfordern.

---

## 3. Aufruf des Hubs in allen 6 Sprachen

`synop-translate` exportiert **20 reine C99-Symbole** + **2 PODs mit festem Layout** (`SynopEquivalenceReport` `48B`, `SynopHubCertSummary` `32B`) über `crates/synop-ffi` sowie **22 N-API-Ops** über `crates/synop-node`.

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

## 4. Detailreferenz

:::details SynopCanonicalModel-IR-Schema & Beispiel-JSON
`SynopCanonicalModel` (`crates/synop-translate/src/ir.rs`, `CANONICAL_IR_SCHEMA_VERSION = 1`) serialisiert und parst striktes RFC-8259-JSON via `to_json()` / `from_json()` ohne Abhängigkeiten.

- **Dialekte & typisierte Ports**: `FrameworkDialect` (`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, `metadata` und `TensorPort { name, shape, dtype }` (`F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`).
- **15 `LayerKind`s**: `Linear`, `Embedding`, `Conv2d`, `Dropout`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention`, `MlaAttention`, `SsmMamba`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`, `Custom { op_name, attrs }`.
- **20 reine SSA-`GraphOp`s**: `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **Parameter & Audit-Spur**: `params: Vec<ParamSpec>` (kanonisches `OutIn`, `Oihw`, unverschmolzenes Q/K/V, `ParamRole`: `Weight | Bias | Buffer | TiedAlias`, `tied_to: Option<String>`) und `rewrites: Vec<RewriteRecord>` (`kind`, `location`, `detail`).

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

:::details 11 HuggingFace-Familien (20 model_types)
`ingest_hf_config_json(config_json, model_name_override)` (`crates/synop-translate/src/hf_ingest.rs`) parst JSON in reinem Rust (ohne `serde_json`), liest verschachtelte `text_config` (Gemma) und `vision_config` (ViT/DINOv2/SigLIP) und expandiert bis zu `DEFAULT_MAX_EXPANDED_LAYERS = 64` Blöcke. Die Ausgabe für `target="huggingface"` erzeugt sowohl `PretrainedConfig` + `PreTrainedModel` (`receipt.code`) als auch `receipt.extra_files["config.json"]` für `AutoConfig.from_pretrained(...)`.

| # | Familie | `model_type`-Strings | Expandierte kanonische Schichten in `SynopCanonicalModel` |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`) + finales `RmsNorm` + `Linear` (`lm_head`, optional `tied_to`) |
| 2 | **Qwen** | `qwen2`, `qwen3` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + QKV-Bias / QK-Norm-Metadaten] + `RmsNorm` + `SwiGluMlp`) + finales `RmsNorm` + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + Sliding-Window-Metadaten + RoPE] + `RmsNorm` + `SwiGluMlp`) + finales `RmsNorm` + `lm_head` |
| 4 | **Gemma** | `gemma`, `gemma2`, `gemma3` | `Embedding` (liest verschachtelte `text_config`) + $L \times$ (`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`) + finales `RmsNorm` + gekoppeltes `lm_head` |
| 5 | **DeepSeek** | `deepseek_v2`, `deepseek_v3` | `Embedding` + $L \times$ (`RmsNorm` + `MlaAttention` [KV/Q-LoRA-Ränge + RoPE-Head-Dim] + `RmsNorm` + dichtes `SwiGluMlp` oder spärliches `MoeBlock`) + `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]) + `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`, `mamba2` | `Embedding` + $L \times$ (`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]) + finales `RmsNorm` + `lm_head` |
| 8 | **GPT** | `gpt2`, `gpt_neox` | `Embedding` + $L \times$ (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + finales `LayerNorm` + `lm_head` |
| 9 | **Vision Transformer** | `vit`, `dinov2`, `siglip` | `Conv2d`-Patch-Embedding (liest verschachtelte `vision_config`) + $L \times$ (`LayerNorm` + `MultiHeadAttention` [nicht-kausal] + `LayerNorm` + `GeluMlp`) + finales `LayerNorm` |
| 10 | **Whisper** | `whisper` | 2-Schicht-`Conv2d`-Audio-Stem + $L \times$ Encoder-Blöcke (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + finales `LayerNorm` |
| 11 | **Diffusion Transformer** | `dit`, `flux` | Patch-/Latent-`Linear`-Projektion + $L \times$ (`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [nicht-kausal] + `GeluMlp`/`SwiGluMlp`) + finale Projektion `Linear` |
:::

:::details WeightTranslator-Layout-Permutationen & Remap-Skript
`WeightTranslator` (`crates/synop-translate/src/weights.rs`) nutzt überlaufgeprüfte Indexarithmetik, um `WeightRemapPlan`-JSON und eigenständige Python-3-Skripte (`numpy` + `safetensors.numpy`) mit `_check_finite(...)`-Validierung zu erzeugen.

| `WeightTransform`-Variante | Framework-Grenze | Exakte mathematische Permutation | Rust- / Python- / C99-Kernel |
| :--- | :--- | :--- | :--- |
| `Identity` | Gleiches Layout (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ <-> Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` -> Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` -> PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | Verschmolzenes `c_attn` / `qkv_proj` <-> getrenntes `q_proj`, `k_proj`, `v_proj` | Zeilen-Slice / Zeilen-Concat entlang `[q_dim + k_dim + v_dim, in_dim]` | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta-Llama verschachtelt `(re0, im0, ...)` -> HuggingFace Split-Half | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace Split-Half -> Meta-Llama verschachtelt | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | Gekoppeltes `lm_head.weight` <-> `embed_tokens.weight` | Kopiert kanonischen Quelltensor und prüft Endlichkeit | `TiedAlias { source_key }` |
:::

:::details 58-Op-RewriteRegistry & Projektionsregeln
`crates/synop-translate/src/rewriter.rs` definiert 58 `CanonicalOpKey`s in 8 Kategorien (abgefragt durch `python/synop/translate/source_rewriter.py`):

| Kategorie | Anzahl | `CanonicalOpKey`-Einträge |
| :--- | :-: | :--- |
| **Schichten / Container** | 10 | `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential` |
| **Aktivierungen** | 7 | `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax` |
| **Arithmetik & elementweise** | 11 | `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip` |
| **Reduktionen** | 4 | `sum`, `mean`, `max`, `argmax` |
| **Shape & Konstruktion** | 13 | `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like` |
| **Attention / Kontraktion** | 2 | `sdpa`, `einsum` |
| **Zustandsbehaftetes RNG** | 3 | `randn`, `randn_like`, `rand` |
| **In-Place-Mutationen** | 8 | `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid` |

Beispiel-Projektionen für Symbole und Schlüsselwortargumente (`dim<->axis`, `keepdim<->keepdims`, `bias<->use_bias`, `eps<->epsilon`):

| Quellausdruck (PyTorch) | SynOP-Hub-Key | Projiziertes `jax_flax_nnx` | Projiziertes `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |
:::

:::details Live-Verifikationsmatrix & ehrliche Grenzen
| Sprache / Ziel | Crate / Suite | Verifizierte Abdeckung |
| :--- | :--- | :--- |
| **Rust Core** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 0 externe Crates) |
| **Reine C99-FFI** | `crates/synop-ffi` | **5 / 5 PASS** (20 C99-Symbole + `synop_string_free`, statisch geprüfte `48B`/`32B`-PODs) |
| **Python (Zero-Dep + Live-ML)** | `python/synop/translate` | **102 / 102** Zero-Dep-`.venv` PASS + **17 / 17** Live-`torch 2.10.0` + `transformers 4.57.6` + echte SynOP-Rust-Kernel-Ausführung (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) für statische und dynamische `if`/`for`/`ModuleList`-Modelle |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | **80 / 80** Node-20-Tests PASS (22 N-API-Translate-Ops, striktes `tsc --noEmit`) |
| **C99 & C++20** | `cpp/` (CTest) | **14 / 14** CTest PASS (striktes C99 `-pedantic`, `synop_translate_test`, `synop_translate_no_except_test` unter `-fno-exceptions -fno-rtti`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` bestätigt `48B`/`32B`) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle-JUnit-5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

**Ehrliche Grenzen**:
- **JAX-Runtime ist optional**: Erzeugte `jax_flax_linen`-, `jax_flax_nnx`- und `jax_pure`-Ziele bestehen `ast.parse` + `compile` sowie Rust-Gewichtstranspositionstests; für Live-Ausführung müssen `jax` und `flax` installiert sein.
- **Dynamisches Python -> `synop_rust`**: Statische kanonische Modelle erzeugen kompilierbare Rust-Structs und Forward-Funktionen; dynamische Rewrites liefern strukturelle `struct`- + `if`/`for`-Skelette mit `// TODO(synop-hub)`-Markierungen.
- **Keine stillen Auslassungen**: Unbekannte Schichten oder Ops bleiben `LayerKind::Custom` / `GraphOp::CustomOp`, erzeugen `SeverityLevel::Warn` und senken `verification.coverage_pct`.
- **JAX-JIT-Warnungen prüfen**: Prüfen Sie jeden Eintrag `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` in `receipt.warnings`, bevor Sie Code in `@jax.jit` einwickeln.
:::
