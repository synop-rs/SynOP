# 07 — SynOP Central Hub Transpiler & Chirurgischer Source Rewriter (`synop-translate`)

`synop-translate` (**Interop-Achse 1**, `#![forbid(unsafe_code)]`, **0 externe Crates**) macht **SynOP zum verpflichtenden zentralen Hub** für autonome frameworkübergreifende Codekonvertierung, Gewichtslayout-Übersetzung und Zertifizierung numerischer Äquivalenz über **7 Dialekte** hinweg:

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

Statt fehleranfällige paarweise $N \times N$-Übersetzer zu pflegen, durchläuft **jede Quelle den SynOP Central Hub** (`N -> SynOP Hub -> N`) — und garantiert so einheitliche Purifizierung, Layout-Algebra und numerische Verifikation.

---

## 1. Hub-and-Spoke-Dual-Mode-Architektur

Praxisnaher ML-Code zerfällt in zwei Kategorien: **statische Architekturmodelle** (konfigurationsgesteuerte LLMs/ViTs, Residual-MLPs, Standardblöcke) und **Modelle mit dynamischer Host-Logik** (`if use_cache:`, `for layer in self.layers:`, KV-Cache-Slicing, MoE-Routing, Multi-Tupel-Rückgaben).

SynOP deckt **beide** über eine einzige einheitliche API ab (`mode="auto" | "canonical" | "rewrite"`):

```mermaid
flowchart TD
    SRC["Quell-Eingabe<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>oder HuggingFace config.json"] --> DET{"mode='auto'<br/>Dynamischer Kontrollfluss?"}

    DET -->|"Nein (Statisches Modell / HF-Konfig)"| CAN["Kanonischer Modus<br/>AST Ingest / HF Ingest -> SynopCanonicalModel IR"]
    CAN --> VER["DialectVerifier<br/>in-place -> SSA<br/>stateful RNG -> PhiloxRng<br/>MaskSafe- &amp; Hyperparam-Audit"]
    VER --> ORA["HubOracle + synop-inspect<br/>PhiloxRng-Gewichte + f64-Golden-Oracle<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>QKV Split/Fuse, RoPE Permute"]
    ORA & WT --> EMI["7-Ziel-CodeEmitter<br/>(Eine kanonische Quelle -> Alle 7 Ziele)"]

    DET -->|"Ja (if / for / while / KV-Cache / ModuleList)"| SRW["Chirurgischer AST SourceRewriter<br/>Erhält Host-Kontrollfluss &amp; Logik"]
    SRW <-->|"Jede Symbol- &amp; Kwarg-Abfrage"| REG["Rust Hub RewriteRegistry (SSOT)<br/>58 CanonicalOpKeys<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["Umgeschriebener Zielcode + Unified Diff<br/>+ Weight-Remap-Skript + JAX-JIT-Warnungen"]
```

---

## 2. Modus 1 — Kanonischer IR-Hub & 7-Ziel-Weaving (`mode="canonical"`)

### Zentrale Rust-Komponenten (`crates/synop-translate/src/`)

| Modul | Zuständigkeit |
| :--- | :--- |
| `ir.rs` | `SynopCanonicalModel`-IR (`CANONICAL_IR_SCHEMA_VERSION = 1`), 7 `FrameworkDialect`s, 15 `LayerKind`s (`Linear`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv2d`, `MultiHeadAttention`, `MlaAttention`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `SsmMamba`, `TransformerBlock`, `Dropout`, `Custom`), 20 SSA-`GraphOp`s, abhängigkeitsfreier RFC-8259-JSON-Roundtrip. |
| `verifier.rs` | `DialectVerifier::purify_and_verify` — purifiziert `InPlaceFlagged` (`+=`, `relu_` usw.) automatisch in reine SSA, hebt leere `RandomNormal`-Schlüssel automatisch auf `synop_philox_key_*` an, prüft azyklische SSA-Def-before-Use-Beziehungen, validiert Hyperparameter & `tied_to`-Gewichtsaliase, verfolgt die `MaskSafe`-Propagierung und meldet explizites `Warn` + `coverage_pct` für jede `Custom`-Operation. |
| `hf_ingest.rs` | Parst **11 HuggingFace-`config.json`-Familien** (`llama`, `qwen2`/`qwen3`, `mistral`, `gemma`/`gemma2`/`gemma3`, `deepseek_v2`/`deepseek_v3` MLA+MoE, `mixtral`, `mamba`/`mamba2`, `gpt2`/`gpt_neox`, `vit`/`dinov2`/`siglip`, `whisper`, `dit`/`flux`). |
| `weights.rs` | `WeightTranslator` — exakte geprüfte Tensor-Layout-Transformationen (`OutIn <-> InOut`, `OIHW <-> HWIO`, `SplitFusedQkv` / `FuseQkv`, `RopeInterleavedToHalf` / `RopeHalfToInterleaved`, `TiedAlias`), JSON-Planexport sowie Generierung eigenständiger ausführbarer NumPy-/Safetensors-Remapping-Skripte. |
| `oracle.rs` | `HubOracle` — deterministische `PhiloxRng`-Gewichtsinitialisierung, rein in Rust ausgeführter kanonischer Forward-Pass mit `f64`-Akkumulation, `verify_numerical_equivalence` sowie Multi-Batch-`certify_model_hub` gestützt auf `synop-inspect::NormChecker` + `GradientChecker`. |
| `emitter.rs` | `CodeEmitter` — projiziert ein einziges verifiziertes `SynopCanonicalModel` in alle **7 Ziele** (`synop_rust`, `synop_python`, `pytorch`, `huggingface` + zugehörige `config.json`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`) bei exakter mathematischer Parität über Frameworks hinweg (einschließlich PyTorch `F.gelu(..., approximate="tanh")` passend zu JAX/SynOP). |

### Beispiel: Ein Modell in alle 7 Ziele ausgeben & live zertifizieren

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

## 3. Modus 2 — Hybrider chirurgischer Source Rewriter (`mode="rewrite"` / `"auto"`)

Enthält ein Modell dynamischen Host-Kontrollfluss (`if`, `for`, `while`, `ModuleList`, KV-Cache-Slicing, MoE-Routing, Dict-/Tupel-Rückgaben), liefert `has_dynamic_control_flow(source)` `True` und `mode="auto"` schaltet automatisch auf den **chirurgischen AST Source Rewriter** (`python/synop/translate/source_rewriter.py`) um:

- **Rust-SSOT-Regel-Engine (`crates/synop-translate/src/rewriter.rs`)**: Jeder Layer, jede Operation, jede Methode und jedes Schlüsselwortargument wird über **58 `CanonicalOpKey`s** (`N -> SynOP Canonical -> N`) übersetzt.
  - `torch.cat([h, x], dim=-1)` → `synop::op::concat` → JAX `jnp.concatenate([h, x], axis=-1)` / SynOP Python `sc.cat_dim([h, x], dim=-1)`
  - `h.mean(dim=-1, keepdim=True)` → `synop::op::mean` → JAX `jnp.mean(h, axis=-1, keepdims=True)` / SynOP Python `sc.mean_dim(h, dim=-1, keepdim=True)`
  - `nn.Linear(in, out, bias=True)` → `synop::layer::linear` → Flax Linen `nn.Dense(out, use_bias=True)` / Flax NNX `nnx.Linear(in, out, use_bias=True, rngs=rngs)` / SynOP Python `snn.Linear(in, out, bias=True)`
- **In-Place- & RNG-Purifizierung innerhalb von Schleifen**:
  - `h += delta` und `delta.relu_()` innerhalb von `for`-/`if`-Blöcken werden direkt an Ort und Stelle in reine SSA überführt (`h = h + delta`, `delta = jnn.relu(delta)`).
  - Zustandsbehaftetes `torch.randn_like(h)` in dynamischen Zweigen wird zu `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)` (mit automatischer Injektion von `rng_key=None` in die Methodensignatur) oder SynOP `sc.randn_like(..., seed=...)` angehoben.
- **JAX-JIT-Sicherheitswarnungen**: Datenabhängige Bedingungen wie `if h.sum() > 0:` bleiben erhalten und werden explizit mit `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` annotiert.
- **Vollständiger Audit-Trail**: Gibt `receipt.diff` (Unified Patch), `receipt.rewrite_log`, `receipt.warnings` sowie ein von Rust generiertes `weight_remap_script` zurück.

### Beispiel: Dynamisches KV-Cache-/Schleifen-Modell umschreiben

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

## 4. Ehrlicher Funktionsumfang & Verifikationsgrenzen

- **Ende-zu-Ende live über alle 6 Sprachen verifiziert**:
  - **Rust**: `synop-translate` **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`) + `synop-ffi` **5 / 5 PASS** (20 C99-Symbole + `synop_string_free`, 2 Fixed-Layout-PODs `48B`/`32B`).
  - **Python**: **102 / 102** abhängigkeitsfreie `.venv`-Tests PASS + **17 / 17** Live-Tests mit `torch 2.10.0` + `transformers 4.57.6` + nativer SynOP-Rust-Kernel-Ausführung (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) sowohl für kanonische statische Modelle als auch für mehrzweigige dynamische `if`/`for`/`ModuleList`-Modelle.
  - **TypeScript (`@synop-rs/synop`, Node-API v9)**: **80 / 80** Node-20-Tests PASS (22 N-API-Translate-Ops, `tsc --noEmit` strict).
  - **C99 & C++20 (`-fno-exceptions -fno-rtti`)**: **14 / 14** CTest PASS (inkl. striktem C99 `-pedantic`, `synop_translate_test` und `synop_translate_no_except_test`).
  - **C# / Unity (`netstandard2.1` + `net8.0`)**: **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` verifiziert `48B`/`32B`).
  - **Java 23 Panama FFM + Kotlin Multiplatform**: **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS).
- **Syntax & Algebra verifiziert (Laufzeit optional)**:
  - Generierte Ziele `jax_flax_linen`, `jax_flax_nnx` und `jax_pure` sind über `ast.parse` + `compile` sowie exakte Rust-Gewichtstranspositions-Mathematik (`OutIn <-> InOut`, `OIHW <-> HWIO`, QKV, RoPE) verifiziert; die vollständige JAX-Laufzeitausführung erfordert die Installation von `jax` und `flax` in Ihrer Python-Umgebung.
- **Dynamisches Python → Rust (`synop_rust`)**:
  - Statische Modelle erzeugen vollständig kompilierbare Rust-Structs und Forward-Funktionen. Rewrites dynamischer Python-Kontrollflüsse nach `synop_rust` erzeugen strukturelle `struct`- und `if`/`for`-Skelette mit expliziten `// TODO(synop-hub)`-Markierungen überall dort, wo Python-Ausdrücke statische Rust-Typannotationen erfordern.
