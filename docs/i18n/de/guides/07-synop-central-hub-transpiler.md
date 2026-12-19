# 07 — SynOP Central Hub Transpiler & Chirurgischer Source-Rewriter (`synop-translate`)

`synop-translate` (**Interop-Achse 1**, `#![forbid(unsafe_code)]`, **0 externe Crates**, null `.unwrap()` in Produktivpfaden) macht **SynOP zum verpflichtenden zentralen Hub** für autonome frameworkübergreifende Code-Konvertierung, bidirektionale Gewichtslayout-Übersetzung und Live-Zertifizierung numerischer Äquivalenz über **7 ML-Dialekte** hinweg:

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

Ob Sie eine HuggingFace-LLM-`config.json` nach JAX Flax NNX konvertieren, einen PyTorch-Forschungsprototyp mit dynamischen KV-Cache-Verzweigungen nach SynOP Rust/Python portieren oder zertifizieren, dass neu abgebildete Gewichte über Frameworks hinweg numerisch identische Aktivierungen erzeugen — jedes Artefakt durchläuft einen einzigen auditierbaren Rust-Hub.

---

## 1. Warum Hub-and-Spoke (`N -> SynOP -> N`) paarweise (`N × N`) Übersetzer schlägt

Naive frameworkübergreifende Konverter schreiben direkte Brücken zwischen jedem Framework-Paar (`PyTorch -> Flax Linen`, `Flax Linen -> PyTorch`, `PyTorch -> Flax NNX`, `HF -> Pure JAX`, …). Für $N = 7$ Dialekte erfordert ein vollständiges Netz $N(N - 1) = 42$ unabhängige Übersetzer:

- **Quadratischer Drift**: Behebt man einen RoPE-Zeilenpermutationsfehler oder eine GELU-Approximationsabweichung in `PyTorch -> Flax Linen`, geraten `HF -> Flax NNX`, `Flax NNX -> PyTorch` und `PyTorch -> Pure JAX` stillschweigend außer Tritt.
- **Duplizierte Sicherheitsprüfungen**: Erkennung von In-Place-Mutationen, Anheben zustandsbehafteter RNGs, Causal-Mask-Tainting und 4D-Conv2d-Layout-Regeln werden für jedes Paar inkonsistent neu implementiert.
- **Kein gemeinsames numerisches Orakel**: Ohne eine einzige kanonische Referenzimplementierung muss jede paarweise Brücke ein eigenes Ad-hoc-Äquivalenz-Harness erfinden — und gemeinsame Fehler zweier Frameworks bleiben unentdeckt.

SynOP ersetzt $N \times N$ paarweise Brücken durch eine **Hub-and-Spoke-Architektur** ($2N = 14$ Speichen um eine einzige Rust Single Source of Truth):

1. **Einlesen (Ingest)** jeder unterstützten Quelle (Python-AST, HuggingFace-`config.json` oder kanonisches IR-JSON) in den Hub.
2. **Einmaliges Bereinigen, Verifizieren und Zertifizieren** in reinem Rust (`DialectVerifier` + `WeightTranslator` + `HubOracle`).
3. **Saubere Projektion** in beliebige — oder alle 7 — Zieldialekte mit exakter mathematischer Parität, einer auditierbaren `MigrationReceipt` und einem eigenständigen Safetensors-Gewichts-Remapping-Skript.

### Dual-Mode-Hub-and-Spoke-Architektur

ML-Code aus der Praxis fällt in zwei klar getrennte Kategorien: **statische Architekturmodelle** (konfigurationsgesteuerte LLMs/ViTs, Residual-MLPs, Standard-Encoder/Decoder-Blöcke) und **Modelle mit dynamischer Host-Logik** (`if use_cache:`, `for layer in self.layers:`, `while`, KV-Cache-Slicing, MoE-Routing, Multi-Tupel-/Dict-Rückgaben). SynOP beherrscht beide nahtlos über eine einheitliche API (`mode="auto" | "canonical" | "rewrite"`):

```mermaid
flowchart TD
    SRC["Quelleingabe<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>oder HuggingFace config.json"] --> DET{"mode='auto'<br/>Dynamischer Kontrollfluss?"}

    DET -->|"Nein (Statisches Modell / HF-Config)"| CAN["Kanonischer Modus<br/>AST-Ingest / HF-Ingest -> SynopCanonicalModel IR"]
    CAN --> VER["DialectVerifier<br/>in-place -> SSA<br/>stateful RNG -> PhiloxRng<br/>MaskSafe &amp; Hyperparam-Audit"]
    VER --> ORA["HubOracle + synop-inspect<br/>PhiloxRng-Gewichte + f64-Golden-Oracle<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>QKV Split/Fuse, RoPE-Permutation"]
    ORA & WT --> EMI["7-Ziel-CodeEmitter<br/>(Eine kanonische Quelle -> Alle 7 Ziele)"]

    DET -->|"Ja (if / for / while / KV-Cache / ModuleList)"| SRW["Chirurgischer AST-SourceRewriter<br/>Bewahrt Host-Kontrollfluss &amp; Logik"]
    SRW <-->|"Jede Symbol- &amp; Kwarg-Abfrage"| REG["Rust Hub RewriteRegistry (SSOT)<br/>58 CanonicalOpKeys<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["Umgeschriebener Zielcode + Unified Diff<br/>+ Gewichts-Remap-Skript + JAX-JIT-Warnungen"]
```

### Den passenden Modus wählen

| Modus | Auswahlregel | Optimal für | Zentrale Ausgaben |
| :--- | :--- | :--- | :--- |
| `mode="auto"` *(Standard)* | Ruft `has_dynamic_control_flow(source)` auf | Allgemeine Migrationspipelines | Wählt automatisch `canonical` oder `rewrite` |
| `mode="canonical"` | Explizite statische IR-Konvertierung oder jede HF-`config.json` | 7-Ziel-Weaving, `HubOracle`-Zertifizierung, Live-PyTorch/HF-Äquivalenz | Verifiziertes IR-JSON, Zielcode, `WeightRemapPlan`, `HubCertificationReport` |
| `mode="rewrite"` | Wortgetreuer Erhalt des Python-Host-Kontrollflusses | KV-Cache-Decoder, `nn.ModuleList`-Schleifen, MoE-Gating, Tupel-/Dict-Rückgaben | Umgeschriebener Code, Unified `diff`, `rewrite_log`, JAX-JIT-Warnungen, Gewichtsskript |

---

## 2. Modus 1 — Schritt-für-Schritt-Vertiefung in den kanonischen IR-Hub (`mode="canonical"`)

### Schritt 2.1: Anatomie der `SynopCanonicalModel`-IR (`crates/synop-translate/src/ir.rs`)

Im Zentrum von Modus 1 steht `SynopCanonicalModel` (`CANONICAL_IR_SCHEMA_VERSION = 1`), eine rein Rust-basierte, abhängigkeitsfreie IR mit striktem RFC-8259-JSON-Round-Tripping (`SynopCanonicalModel::to_json()` / `from_json()`).

Jedes kanonische Modell erfasst fünf strukturierte Abschnitte:
- **Dialekte & typisierte Ports**: `source_dialect` (eine der 7 `FrameworkDialect`-Varianten: `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, typisierte `inputs` und `outputs` (`TensorPort { name, shape, dtype }` über `F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`) sowie `metadata`.
- **15 High-Level-`LayerKind`s** (`layers: Vec<LayerSpec>`):
  - Kernprojektionen & Embeddings: `Linear`, `Embedding`, `Conv2d`, `Dropout`
  - Normalisierung: `RmsNorm`, `LayerNorm`, `GroupNorm`
  - Attention & Sequenz: `MultiHeadAttention` (MHA/GQA/MQA + RoPE), `MlaAttention` (Multi-Head Latent Attention), `SsmMamba`
  - Feed-Forward & Routing: `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`
  - Ehrlicher Ausweg: `Custom { op_name, attrs }` (wird niemals stillschweigend verworfen; vom `DialectVerifier` stets ausgewiesen)
- **20 reine SSA-`GraphOp`s** (`nodes: Vec<IrNode>`):
  - `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **Kanonisches Parameterinventar** (`params: Vec<ParamSpec>`):
  - Jeder Parameter ist in das kanonische SynOP-Layout normalisiert (`OutIn` für lineare Gewichte `[out, in]`, `Oihw` für Conv2d `[O, I, kH, kW]`, unverschmolzenes Q/K/V), markiert mit `ParamRole` (`Weight | Bias | Buffer | TiedAlias`) und optionalem `tied_to: Option<String>`.
- **Bereinigungs-Audit-Trail** (`rewrites: Vec<RewriteRecord>`):
  - Protokolliert jede vom Hub automatisch angewandte Bereinigung (`kind`, `location`, `detail`).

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

### Schritt 2.2: `DialectVerifier` — Automatische Bereinigung & Strukturaudit (`verifier.rs`)

Bevor Zielcode oder ein Gewichtsplatzierungsplan erzeugt wird, führt `DialectVerifier::purify_and_verify(&mut model)` sieben deterministische Durchläufe aus und liefert einen `VerificationReport` auf Basis von `synop-inspect::InspectReport`:

1. **Bereinigung von In-Place-Mutationen (`inplace_to_ssa`)**: Jedes aus dem PyTorch-AST-Ingest erfasste `GraphOp::InPlaceFlagged` wird automatisch in reine SSA umgeschrieben und in `model.rewrites` vermerkt:
   - `+=` / `add_` → `GraphOp::Add`
   - `-=` / `sub_` → `GraphOp::Sub`
   - `*=` / `mul_` → `GraphOp::Mul`
   - `relu_` → `GraphOp::Relu` · `silu_` → `GraphOp::Silu` · `gelu_` → `GraphOp::Gelu` · `tanh_` → `GraphOp::Tanh` · `sigmoid_` → `GraphOp::Sigmoid`
   - Unbekannte In-Place-Operationen lassen sich nicht sicher bereinigen und erzeugen einen `SeverityLevel::Critical`-Befund (`inplace_unpurifiable`), der die Code-Emission blockiert.
2. **Anheben zustandsbehafteter RNGs (`stateful_rng_to_philox`)**: Jedes `GraphOp::RandomNormal` mit leerem `prng_key` wird automatisch in einen deterministischen Schlüsselstrom (`synop_philox_key_{idx}`) angehoben — das garantiert JAX-Reinheit und frameworkübergreifende Reproduzierbarkeit.
3. **Azyklisches SSA Def-Before-Use**: Prüft eindeutige Layer-/Knoten-/Eingabe-IDs, topologische Def-Before-Use-Reihenfolge und gültige `CallLayer`-Referenzen.
4. **Hyperparameter-Invarianten**: Lehnt nicht-positive Dimensionen (`dim == 0`), nicht-endliches oder nicht-positives `eps`, ungültige GQA-Teilbarkeit (`num_heads % num_kv_heads != 0`), ungültige Dropout-Wahrscheinlichkeit (`p < 0` oder `p >= 1`) und nicht-endlichen `Scale::factor` ab.
5. **`MaskSafe`-Taint-Propagation**: Verfolgt die Einführung kausaler `-inf`-Masken (`GraphOp::CausalMask`) über nachfolgende Knoten hinweg und prüft die Softmax-Bereinigung (`MaskSafe -> Finite`), sodass maskierte Logits niemals `-inf` in nachgelagerte endliche Schichten lecken.
6. **Kanonische Parametersynthese & `tied_to`-Alias-Audit**: Synthetisiert fehlende `ParamSpec`s im kanonischen Layout und bestätigt, dass jedes `tied_to`-Ziel in `model.params` existiert.
7. **Ehrliche `Custom`-Op-Warnungen & `coverage_pct`**: Jedes `LayerKind::Custom` oder `GraphOp::CustomOp` erzeugt eine explizite `SeverityLevel::Warn`-Meldung und aktualisiert `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)` — null stille Platzhalter.

### Schritt 2.3: `HfIngest` — 11 HuggingFace-Architekturfamilien (20 `model_type`s) (`hf_ingest.rs`)

`ingest_hf_config_json(config_json, model_name_override)` parst HuggingFace-`config.json`-Dateien direkt in reinem Rust (ohne `serde_json`), liest automatisch verschachtelte multimodale Sub-Configs (`text_config` für Gemma, `vision_config` für ViT/DINOv2/SigLIP) und expandiert sauber bis zu `DEFAULT_MAX_EXPANDED_LAYERS = 64` Blöcke:

| # | Familie | `model_type`-Strings | Expandierte kanonische Schichten in `SynopCanonicalModel` |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`) + abschließendes `RmsNorm` + `Linear` (`lm_head`, optional `tied_to`) |
| 2 | **Qwen** | `qwen2`, `qwen3` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + QKV-Bias / QK-Norm-Metadaten] + `RmsNorm` + `SwiGluMlp`) + abschließendes `RmsNorm` + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + Sliding-Window-Metadaten + RoPE] + `RmsNorm` + `SwiGluMlp`) + abschließendes `RmsNorm` + `lm_head` |
| 4 | **Gemma** | `gemma`, `gemma2`, `gemma3` | `Embedding` (liest verschachtelte `text_config`) + $L \times$ (`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`) + abschließendes `RmsNorm` + geteiltes `lm_head` |
| 5 | **DeepSeek** | `deepseek_v2`, `deepseek_v3` | `Embedding` + $L \times$ (`RmsNorm` + `MlaAttention` [KV/Q-LoRA-Ränge + RoPE-Head-Dim] + `RmsNorm` + dichtes `SwiGluMlp` oder dünnbesetztes `MoeBlock`) + `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]) + `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`, `mamba2` | `Embedding` + $L \times$ (`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]) + abschließendes `RmsNorm` + `lm_head` |
| 8 | **GPT** | `gpt2`, `gpt_neox` | `Embedding` + $L \times$ (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + abschließendes `LayerNorm` + `lm_head` |
| 9 | **Vision Transformer** | `vit`, `dinov2`, `siglip` | `Conv2d`-Patch-Embedding (liest verschachtelte `vision_config`) + $L \times$ (`LayerNorm` + `MultiHeadAttention` [nicht-kausal] + `LayerNorm` + `GeluMlp`) + abschließendes `LayerNorm` |
| 10 | **Whisper** | `whisper` | 2-Schichten-`Conv2d`-Audio-Feature-Stem + $L \times$ Encoder-Blöcke (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + abschließendes `LayerNorm` |
| 11 | **Diffusion Transformer** | `dit`, `flux` | Lineare Patch-/Latent-Projektion `Linear` + $L \times$ (`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [nicht-kausal] + `GeluMlp`/`SwiGluMlp`) + abschließende Projektion `Linear` |

Bei der Ausgabe nach `target="huggingface"` erzeugt `CodeEmitter` sowohl das ausführbare Python-Modul mit `PretrainedConfig` + `PreTrainedModel` (`receipt.code`) **als auch** eine zugehörige `receipt.extra_files["config.json"]`, direkt einsatzbereit für `AutoConfig.from_pretrained(...)`.

### Schritt 2.4: `WeightTranslator` — Exakte bidirektionale Layout-Algebra (`weights.rs`)

Da jeder Parameter in `SynopCanonicalModel` in genau einem kanonischen Speicherlayout lebt (`OutIn`, `Oihw`, unverschmolzenes Q/K/V), erstellt `WeightTranslator` einen auditierbaren `WeightRemapPlan` (JSON) und generiert ein **eigenständiges ausführbares Python-3-Safetensors-Remapping-Skript** mit überlaufgeprüfter Indexarithmetik:

| `WeightTransform`-Variante | Framework-Grenze | Exakte mathematische Permutation | Rust- / Python- / C99-Kernel |
| :--- | :--- | :--- | :--- |
| `Identity` | Kopien im selben Layout (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ ↔ Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` → Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` → PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | Verschmolzenes `c_attn` / `qkv_proj` ↔ getrennte `q_proj`, `k_proj`, `v_proj` | Zeilen-Slice / Zeilen-Konkatenation entlang `[q_dim + k_dim + v_dim, in_dim]` | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta-Llama-Interleaved `(re₀, im₀, …)` → HuggingFace Split-Half | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace Split-Half → Meta-Llama-Interleaved | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | Geteiltes `lm_head.weight` ↔ `embed_tokens.weight` | Kopiert kanonischen Quelltensor und validiert Endlichkeit | `TiedAlias { source_key }` |

#### Das generierte Gewichts-Remapping-Skript ausführen

Jede `MigrationReceipt` bettet `receipt.weight_remap_script` ein — ein eigenständiges Python-3-Skript auf Basis von `numpy` und `safetensors.numpy` mit eingebautem `_check_finite(...)`-Guard, der `NaN`/`Inf` abweist, bevor der Ziel-Checkpoint geschrieben wird:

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

### Schritt 2.5: `HubOracle` & Live-Äquivalenzzertifizierung (`oracle.rs` + `transpiler.py`)

Syntax allein zu übersetzen reicht nicht — eine einzige vergessene Transponierung oder ein abweichendes `eps` verschlechtert die Modellqualität stillschweigend. SynOP bietet eine zweistufige Verifikationspipeline:

1. **Reines Rust-`HubOracle` (`certify_hub=True`)**:
   - Initialisiert jeden kanonischen Parameter deterministisch über `PhiloxRng` (`init_deterministic_params(model, seed)`).
   - Führt den kanonischen Graphen in reinem Rust mit **`f64`-akkumulierten Skalarprodukten und Reduktionen** (`execute_canonical_f32`) aus, um katastrophale Auslöschung zu vermeiden.
   - Führt `certify_model_hub` über mehrere Batchgrößen (`batch_dims=(1, 2, 4)`) aus und ruft `synop-inspect::NormChecker` (erkennt explodierende/verschwindende Parameter- oder Aktivierungsnormen) sowie `synop-inspect::GradientChecker` (zentrale Finite-Differenzen-Prüfung bis zu 64 Koordinaten) auf.
2. **Live-Ausführung über Frameworks hinweg (`verify_live_torch=True` / `verify_huggingface_live`)**:
   - `verify_pytorch_equivalence` kompiliert das erzeugte PyTorch-Modul im Speicher, lädt exakt dieselben `PhiloxRng`-Gewichte, führt sowohl das Live-PyTorch-Modell als auch das Rust-`HubOracle` auf deterministischen Sondeneingaben über `batch_dims=(1, 2, 4)` aus und prüft `max_abs_err`, `max_rel_err`, `cosine_similarity` sowie `non_finite_count`.
   - `verify_huggingface_live` kompiliert erzeugten `PretrainedConfig`- + `PreTrainedModel`-Code und führt einen Live-Vorwärtspass mit `transformers` + `torch` aus, um endliche Logits und exakte Ausgabe-Shapes zu verifizieren.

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

> **Praxis-Fallstudie zur numerischen Parität — PyTorch `F.gelu(x)` (exaktes `erf`) vs. `approximate="tanh"` (JAX & SynOP)**
>
> Ein berüchtigter stiller Numerikfehler schlägt zu, sobald ein GELU-Modell zwischen PyTorch und JAX/Flax konvertiert wird:
> - **PyTorch-Standard** `F.gelu(x)` wertet die exakte Gaußsche Verteilungsfunktion mittels $\operatorname{erf}(x / \sqrt{2})$ aus.
> - **JAX-Standard** `jax.nn.gelu(x)` (`approximate=True`) und **SynOP** werten die Tanh-Approximation nach Hendrycks & Gimpel aus:
>   $$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$
>
> Um $x \approx \pm 0.8$ weichen beide Kurven um `~2.1e-4` **pro Schicht** voneinander ab — über einen 24-Schichten-Transformer addiert sich diese Abweichung über `1e-3` hinaus und zerstört die Logit-Parität. SynOP beseitigt diese Diskrepanz direkt am Hub: Sowohl `CodeEmitter` (Modus 1) als auch `RewriteRegistry` (Modus 2) geben explizit `F.gelu(x, approximate="tanh")` für PyTorch und `jax.nn.gelu(x, approximate=True)` für JAX/Flax aus und erreichen so durchgehend `max_abs_err < 1e-5` sowie `cosine_similarity > 0.999999`.

---

## 3. Modus 2 — Schritt-für-Schritt-Vertiefung in chirurgisches Source-Rewriting (`mode="rewrite"` / `"auto"`)

### Warum dynamischer Kontrollfluss nicht flachgeklopft werden sollte

Statisches Graph-Tracing bricht zusammen, sobald ein Modell echte Inferenz- oder Trainingslogik enthält:
- Autoregressive KV-Cache-Verzweigungen (`if use_cache:` / `if past_key_value is not None:`)
- `nn.ModuleList`-Schleifen (`for idx, block in enumerate(self.layers):`)
- Dynamische `while`-Schleifen, Mixture-of-Experts-Routing oder Hilfsmethoden mit Tupel-/Dict-Rückgaben (`return logits, new_cache`)

Das Flachklopfen in einen einzelnen statischen DAG verwirft entweder Zweige oder verdrahtet genau einen Trace-Pfad fest. Erkennt `has_dynamic_control_flow(source)` eines dieser Konstrukte, schaltet `mode="auto"` automatisch den **chirurgischen AST-Source-Rewriter** (`python/synop/translate/source_rewriter.py`) ein.

### Die 58-Op-Rust-`RewriteRegistry` als SSOT (`crates/synop-translate/src/rewriter.rs`)

Selbst in Modus 2 ist **keine direkte Framework-zu-Framework-Abkürzung zulässig**. Jede AST-Schicht, jeder Tensor-Op, jeder Methodenaufruf und jedes Schlüsselwortargument durchläuft Rusts `RewriteRegistry` über `N -> CanonicalOpKey -> N`:

- **58 `CanonicalOpKey`s in 8 Kategorien**:
  - **10 Schichten / Container**: `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential`
  - **7 Aktivierungen**: `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax`
  - **11 Arithmetik & Elementweise**: `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip`
  - **4 Reduktionen**: `sum`, `mean`, `max`, `argmax`
  - **13 Shape & Konstruktion**: `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like`
  - **2 Attention / Kontraktion**: `sdpa`, `einsum`
  - **3 Zustandsbehafteter RNG**: `randn`, `randn_like`, `rand`
  - **8 In-Place-Mutationen**: `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid`

#### Hub-Symbol- & Schlüsselwortargument-Projektionen (`dim↔axis`, `keepdim↔keepdims`, `bias↔use_bias`, `eps↔epsilon`)

| Quellausdruck (PyTorch) | SynOP-Hub-Schlüssel | Projiziert nach `jax_flax_nnx` | Projiziert nach `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |

> **Praxis-Fallstudie zur PyTorch-Aliasing-Falle — Warum `h = x; h += delta` stillschweigend `x` korrumpiert**
>
> Betrachten wir eine typische Residual-Schleife in PyTorch:
> ```python
> h = x
> for layer in self.layers:
>     delta = layer(h)
>     delta.relu_()
>     h += delta  # <-- BUG: mutates caller's `x` in place through alias `h`!
> ```
> In PyTorch bindet `h = x` einen zweiten Namen an exakt denselben zugrunde liegenden Speicher. `h += delta` überschreibt stillschweigend `x` — was Residual-Skip-Verbindungen oder zwischengespeicherte KV-Tensoren korrumpiert oder `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation` auslöst. Unter JAX sind In-Place-Mutationen grundsätzlich verboten.
>
> SynOPs `SourceRewriter` bereinigt beide Mutationen innerhalb der Schleife in reine SSA, während die `for`-Schleife unberührt bleibt:
> ```python
> delta = jnn.relu(delta)
> h = h + delta
> ```
> `x` wird niemals mutiert, jeder Zwischentensor ist unveränderliche SSA, und das umgeschriebene Modul ist sowohl JAX-rein als auch PyTorch-Autograd-sicher.

### Anheben zustandsbehafteter RNGs, JAX-JIT-Warnungen, Diffs & `synop_rust`-Skelette

- **`jax.random.split`-Lifting**: Innerhalb dynamischer Verzweigungen oder Schleifen wird `torch.randn_like(h)` umgeschrieben zu:
  ```python
  rng_key, _synop_subkey_1 = jax.random.split(rng_key)
  noise = jax.random.normal(_synop_subkey_1, h.shape)
  ```
  und `SourceRewriter` fügt `rng_key=None` automatisch in die umgebende Methodensignatur ein (während `synop_python` es deterministisch zu `sc.randn_like(h, seed=...)` umschreibt).
- **JAX-JIT-Warnungen bei datenabhängigen Verzweigungen**: Bei Zielen in JAX/Flax bleiben Bedingungen erhalten, die Tensorreduktionen lesen (`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`), ohne die Host-Logik zu brechen; sie werden inline mit `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` annotiert und in `receipt.warnings` gelistet.
- **Vollständiger Audit-Trail**: Jeder Rewrite liefert `receipt.diff` (Standard-Unified-Patch), `receipt.rewrite_log` (strukturiertes Regelprotokoll pro Knoten), `receipt.warnings` sowie ein in Rust erzeugtes `receipt.weight_remap_script`.
- **Strukturelle Skelette für dynamisches Python → `synop_rust`**: Statische Modelle erzeugen vollständige, kompilierbare Rust-Structs und Forward-Methoden. Dynamische Python-Kontrollfluss-Rewrites mit Ziel `synop_rust` erzeugen strukturelle Rust-`struct`- + `if`/`for`-Skelette mit expliziten `// TODO(synop-hub)`-Markierungen überall dort, wo dynamische Python-Ausdrücke statische Rust-Typannotationen erfordern.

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

## 4. `synop-translate` aus allen 6 Sprachen aufrufen

Da `synop-translate` über `crates/synop-ffi` (**20 reine C99-Symbole** + **2 PODs mit festem Layout**: `SynopEquivalenceReport` `48B`, `SynopHubCertSummary` `32B`) und `crates/synop-node` (**22 N-API-Ops**) exportiert wird, ruft jede Host-Sprache exakt denselben Rust-Hub auf.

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

### 6. Java 23 Panama FFM (`SynopTranslate`) & Kotlin Multiplatform (`SynopTranslateKmp`)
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

## 5. Umfang, Verifikationsmatrix & ehrliche Grenzen

### Live-End-to-End-Verifikationsmatrix

| Sprache / Ziel | Crate / Suite | Verifizierte Abdeckung |
| :--- | :--- | :--- |
| **Rust Core** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 0 externe Crates) |
| **Reines C99-FFI** | `crates/synop-ffi` | **5 / 5 PASS** (20 C99-Symbole + `synop_string_free`, `48B`/`32B` statisch geprüfte PODs) |
| **Python (Zero-Dep + Live ML)** | `python/synop/translate` | **102 / 102** Zero-Dep-`.venv` PASS + **17 / 17** Live-`torch 2.10.0` + `transformers 4.57.6` + Live-Ausführung von SynOP-Rust-Kerneln (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) sowohl für kanonische statische Modelle als auch für dynamische `if`/`for`/`ModuleList`-Modelle |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | **80 / 80** Node-20-Tests PASS (22 N-API-Translate-Ops, striktes `tsc --noEmit`) |
| **C99 & C++20** | `cpp/` (CTest) | **14 / 14** CTest PASS (striktes C99 `-pedantic`, `synop_translate_test`, `synop_translate_no_except_test` unter `-fno-exceptions -fno-rtti`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` verifiziert `48B`/`32B`) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

### Ehrliche Grenzen & Praxistipps

- **JAX-Laufzeitausführung ist optional**: Generierte Ziele `jax_flax_linen`, `jax_flax_nnx` und `jax_pure` werden per `ast.parse` + `compile` sowie exakter Rust-Gewichtstranspositions-Algebra (`OutIn <-> InOut`, `OIHW <-> HWIO`, QKV Split/Fuse, RoPE-Permutation) verifiziert. Für die Live-Ausführung von JAX müssen `jax` und `flax` in Ihrer Python-Umgebung installiert sein.
- **Dynamisches Python → `synop_rust`**: Statische kanonische Modelle erzeugen vollständige, kompilierbare Rust-Structs und Forward-Funktionen. Dynamische Python-Kontrollfluss-Rewrites mit Ziel `synop_rust` erzeugen strukturelle `struct`- + `if`/`for`-Skelette mit expliziten `// TODO(synop-hub)`-Markierungen überall dort, wo dynamische Python-Ausdrücke statische Rust-Typannotationen erfordern.
- **Benutzerdefinierte Ops werden niemals stillschweigend verworfen**: Unerkannte Schichten oder Ops bleiben explizit als `LayerKind::Custom` / `GraphOp::CustomOp` erhalten, geben ein `SeverityLevel::Warn` aus und senken `verification.coverage_pct` ehrlich ab, sodass Sie vor dem Deployment jede Lücke prüfen können.
- **Vor dem JAX-Deployment immer `receipt.warnings` prüfen**: Prüfen Sie jede Annotation `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]`, bevor Sie umgeschriebenen Code in `@jax.jit` einpacken.
