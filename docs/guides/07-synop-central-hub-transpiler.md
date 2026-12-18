# 07 — SynOP Central Hub Transpiler & Surgical Source Rewriter (`synop-translate`)

`synop-translate` (**Interop Axis 1**, `#![forbid(unsafe_code)]`, **0 external crates**) makes **SynOP the mandatory central hub** for autonomous cross-framework code conversion, weight layout translation, and numerical equivalence certification across **7 dialects**:

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

Rather than writing fragile $N \times N$ pairwise translators, **every source passes through the SynOP Central Hub** (`N -> SynOP Hub -> N`), guaranteeing uniform purification, layout algebra, and numerical verification.

---

## 1. Hub-and-Spoke Dual-Mode Architecture

Real-world ML code falls into two categories: **static architectural models** (config-driven LLMs/ViTs, residual MLPs, standard blocks) and **dynamic host-logic models** (`if use_cache:`, `for layer in self.layers:`, KV-cache slicing, MoE routing, multi-tuple returns).

SynOP handles **both** through a single unified API (`mode="auto" | "canonical" | "rewrite"`):

```mermaid
flowchart TD
    SRC["Source Input<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>or HuggingFace config.json"] --> DET{"mode='auto'<br/>Dynamic Control Flow?"}

    DET -->|"No (Static Model / HF Config)"| CAN["Canonical Mode<br/>AST Ingest / HF Ingest -> SynopCanonicalModel IR"]
    CAN --> VER["DialectVerifier<br/>in-place -> SSA<br/>stateful RNG -> PhiloxRng<br/>MaskSafe &amp; Hyperparam Audit"]
    VER --> ORA["HubOracle + synop-inspect<br/>PhiloxRng Weights + f64 Golden Oracle<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>QKV Split/Fuse, RoPE Permute"]
    ORA & WT --> EMI["7-Target CodeEmitter<br/>(One Canonical Source -> All 7 Targets)"]

    DET -->|"Yes (if / for / while / KV-Cache / ModuleList)"| SRW["Surgical AST SourceRewriter<br/>Preserves Host Control Flow &amp; Logic"]
    SRW <-->|"Every Symbol &amp; Kwarg Query"| REG["Rust Hub RewriteRegistry (SSOT)<br/>58 CanonicalOpKeys<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["Rewritten Target Source + Unified Diff<br/>+ Weight Remap Script + JAX JIT Warnings"]
```

---

## 2. Mode 1 — Canonical IR Hub & 7-Target Weaving (`mode="canonical"`)

### Core Rust Components (`crates/synop-translate/src/`)

| Module | Responsibility |
| :--- | :--- |
| `ir.rs` | `SynopCanonicalModel` IR (`CANONICAL_IR_SCHEMA_VERSION = 1`), 7 `FrameworkDialect`s, 15 `LayerKind`s (`Linear`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv2d`, `MultiHeadAttention`, `MlaAttention`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `SsmMamba`, `TransformerBlock`, `Dropout`, `Custom`), 20 SSA `GraphOp`s, zero-dep RFC 8259 JSON round-trip. |
| `verifier.rs` | `DialectVerifier::purify_and_verify` — auto-purifies `InPlaceFlagged` (`+=`, `relu_`, etc.) into pure SSA, auto-lifts empty `RandomNormal` keys to `synop_philox_key_*`, checks acyclic SSA def-before-use, validates hyperparameters & `tied_to` weight aliases, tracks `MaskSafe` propagation, and reports explicit `Warn` + `coverage_pct` for any `Custom` op. |
| `hf_ingest.rs` | Parses **11 HuggingFace `config.json` families** (`llama`, `qwen2`/`qwen3`, `mistral`, `gemma`/`gemma2`/`gemma3`, `deepseek_v2`/`deepseek_v3` MLA+MoE, `mixtral`, `mamba`/`mamba2`, `gpt2`/`gpt_neox`, `vit`/`dinov2`/`siglip`, `whisper`, `dit`/`flux`). |
| `weights.rs` | `WeightTranslator` — exact checked tensor layout transformations (`OutIn <-> InOut`, `OIHW <-> HWIO`, `SplitFusedQkv` / `FuseQkv`, `RopeInterleavedToHalf` / `RopeHalfToInterleaved`, `TiedAlias`), JSON plan export, and standalone executable NumPy/Safetensors remapping script generation. |
| `oracle.rs` | `HubOracle` — deterministic `PhiloxRng` weight initialization, pure-Rust `f64`-accumulated canonical forward execution, `verify_numerical_equivalence`, and multi-batch `certify_model_hub` backed by `synop-inspect::NormChecker` + `GradientChecker`. |
| `emitter.rs` | `CodeEmitter` — projects one verified `SynopCanonicalModel` into all **7 targets** (`synop_rust`, `synop_python`, `pytorch`, `huggingface` + companion `config.json`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`), preserving exact cross-framework math parity (including PyTorch `F.gelu(..., approximate="tanh")` matching JAX/SynOP). |

### Example: Weave One Model to All 7 Targets & Certify Live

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

## 3. Mode 2 — Hybrid Surgical Source Rewriter (`mode="rewrite"` / `"auto"`)

When a model contains dynamic host control flow (`if`, `for`, `while`, `ModuleList`, KV-cache slicing, MoE routing, dict/tuple returns), `has_dynamic_control_flow(source)` returns `True` and `mode="auto"` automatically engages the **Surgical AST Source Rewriter** (`python/synop/translate/source_rewriter.py`):

- **Rust SSOT Rule Engine (`crates/synop-translate/src/rewriter.rs`)**: Every layer, op, method, and keyword argument is translated through **58 `CanonicalOpKey`s** (`N -> SynOP Canonical -> N`).
  - `torch.cat([h, x], dim=-1)` → `synop::op::concat` → JAX `jnp.concatenate([h, x], axis=-1)` / SynOP Python `sc.cat_dim([h, x], dim=-1)`
  - `h.mean(dim=-1, keepdim=True)` → `synop::op::mean` → JAX `jnp.mean(h, axis=-1, keepdims=True)` / SynOP Python `sc.mean_dim(h, dim=-1, keepdim=True)`
  - `nn.Linear(in, out, bias=True)` → `synop::layer::linear` → Flax Linen `nn.Dense(out, use_bias=True)` / Flax NNX `nnx.Linear(in, out, use_bias=True, rngs=rngs)` / SynOP Python `snn.Linear(in, out, bias=True)`
- **In-Place & RNG Purification Inside Loops**:
  - `h += delta` and `delta.relu_()` inside `for`/`if` blocks are purified in place to pure SSA (`h = h + delta`, `delta = jnn.relu(delta)`).
  - Stateful `torch.randn_like(h)` inside dynamic branches is lifted to `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)` (with automatic `rng_key=None` method signature injection) or SynOP `sc.randn_like(..., seed=...)`.
- **JAX JIT Safety Warnings**: Data-dependent conditions such as `if h.sum() > 0:` are preserved and explicitly annotated with `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]`.
- **Full Audit Trail**: Returns `receipt.diff` (unified patch), `receipt.rewrite_log`, `receipt.warnings`, and a Rust-generated `weight_remap_script`.

### Example: Rewrite Dynamic KV-Cache / Loop Model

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

## 4. Honest Scope & Verification Boundaries

- **Verified Live End-to-End Across All 6 Languages**:
  - **Rust**: `synop-translate` **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`) + `synop-ffi` **5 / 5 PASS** (20 C99 symbols + `synop_string_free`, 2 fixed-layout PODs `48B`/`32B`).
  - **Python**: **102 / 102** zero-dep `.venv` PASS + **17 / 17** live `torch 2.10.0` + `transformers 4.57.6` + live SynOP Rust kernel execution (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) for both canonical static models and multi-branch dynamic `if`/`for`/`ModuleList` models.
  - **TypeScript (`@synop-rs/synop`, Node-API v9)**: **80 / 80** Node 20 tests PASS (22 N-API translate ops, `tsc --noEmit` strict).
  - **C99 & C++20 (`-fno-exceptions -fno-rtti`)**: **14 / 14** CTest PASS (incl. strict C99 `-pedantic`, `synop_translate_test`, and `synop_translate_no_except_test`).
  - **C# / Unity (`netstandard2.1` + `net8.0`)**: **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` verified `48B`/`32B`).
  - **Java 23 Panama FFM + Kotlin Multiplatform**: **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS).
- **Syntax & Algebra Verified (Runtime Optional)**:
  - Generated `jax_flax_linen`, `jax_flax_nnx`, and `jax_pure` targets are verified with `ast.parse` + `compile` and exact Rust weight-transposition math (`OutIn <-> InOut`, `OIHW <-> HWIO`, QKV, RoPE); full JAX runtime execution requires installing `jax` and `flax` in your Python environment.
- **Dynamic Python → Rust (`synop_rust`)**:
  - Static models emit complete compilable Rust structs/forward functions. Dynamic Python control-flow rewrites to `synop_rust` emit structural `struct` + `if`/`for` skeletons with explicit `// TODO(synop-hub)` markers wherever Python expressions require static Rust type annotations.
