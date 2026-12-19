# 07 — SynOP Central Hub Transpiler & Surgical Source Rewriter (`synop-translate`)

`synop-translate` (**Interop Axis 1**, `#![forbid(unsafe_code)]`, **0 external crates**, zero `.unwrap()` in production paths) makes **SynOP the mandatory central hub** for autonomous cross-framework code conversion, bidirectional weight layout translation, and live numerical equivalence certification across **7 ML dialects**:

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

Whether you are converting a HuggingFace LLM `config.json` into JAX Flax NNX, porting a PyTorch research prototype with dynamic KV-cache branches into SynOP Rust/Python, or certifying that remapped weights produce numerically identical activations across frameworks, every artifact passes through one auditable Rust hub.

---

## 1. Why Hub-and-Spoke (`N -> SynOP -> N`) Beats Pairwise (`N × N`) Translators

Naive cross-framework converters write direct bridges between every pair of frameworks (`PyTorch -> Flax Linen`, `Flax Linen -> PyTorch`, `PyTorch -> Flax NNX`, `HF -> Pure JAX`, …). For $N = 7$ dialects, a full mesh requires $N(N - 1) = 42$ independent translators:

- **Quadratic drift**: Fixing a RoPE row-permutation bug or a GELU approximation mismatch in `PyTorch -> Flax Linen` leaves `HF -> Flax NNX`, `Flax NNX -> PyTorch`, and `PyTorch -> Pure JAX` silently out of sync.
- **Duplicated safety checks**: In-place mutation detection, stateful RNG lifting, causal mask tainting, and 4D Conv2d layout rules get re-implemented inconsistently across every pair.
- **No shared numerical oracle**: Without a single canonical reference implementation, every pairwise bridge has to invent its own ad-hoc equivalence harness—and bugs shared by two frameworks go undetected.

SynOP replaces $N \times N$ pairwise bridges with a **Hub-and-Spoke architecture** ($2N = 14$ spokes orbiting one Rust Single Source of Truth):

1. **Ingest** any supported source (Python AST, HuggingFace `config.json`, or canonical IR JSON) into the hub.
2. **Purify, verify, and certify** once inside pure Rust (`DialectVerifier` + `WeightTranslator` + `HubOracle`).
3. **Project** cleanly into any—or all 7—target dialects with exact math parity, an auditable `MigrationReceipt`, and a standalone safetensors weight remapping script.

### Dual-Mode Hub-and-Spoke Architecture

Real-world ML code falls into two distinct categories: **static architectural models** (config-driven LLMs/ViTs, residual MLPs, standard encoder/decoder blocks) and **dynamic host-logic models** (`if use_cache:`, `for layer in self.layers:`, `while`, KV-cache slicing, MoE routing, multi-tuple/dict returns). SynOP handles both seamlessly through one unified API (`mode="auto" | "canonical" | "rewrite"`):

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

### Choosing the Right Mode

| Mode | Selection Rule | Best For | Key Outputs |
| :--- | :--- | :--- | :--- |
| `mode="auto"` *(default)* | Calls `has_dynamic_control_flow(source)` | General-purpose migration pipelines | Automatically selects `canonical` or `rewrite` |
| `mode="canonical"` | Explicit static IR conversion or any HF `config.json` | 7-target weaving, `HubOracle` certification, live PyTorch/HF equivalence | Verified IR JSON, target code, `WeightRemapPlan`, `HubCertificationReport` |
| `mode="rewrite"` | Preserving host Python control flow verbatim | KV-cache decoders, `nn.ModuleList` loops, MoE gating, tuple/dict returns | Rewritten source, unified `diff`, `rewrite_log`, JAX JIT warnings, weight script |

---

## 2. Mode 1 — Step-by-Step Deep Dive into the Canonical IR Hub (`mode="canonical"`)

### Step 2.1: `SynopCanonicalModel` IR Anatomy (`crates/synop-translate/src/ir.rs`)

At the center of Mode 1 sits `SynopCanonicalModel` (`CANONICAL_IR_SCHEMA_VERSION = 1`), a pure-Rust, zero-dependency IR with strict RFC 8259 JSON round-tripping (`SynopCanonicalModel::to_json()` / `from_json()`).

Every canonical model captures five structured sections:
- **Dialects & Typed Ports**: `source_dialect` (one of the 7 `FrameworkDialect` variants: `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, typed `inputs` and `outputs` (`TensorPort { name, shape, dtype }` across `F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`), and `metadata`.
- **15 High-Level `LayerKind`s** (`layers: Vec<LayerSpec>`):
  - Core projections & embeddings: `Linear`, `Embedding`, `Conv2d`, `Dropout`
  - Normalization: `RmsNorm`, `LayerNorm`, `GroupNorm`
  - Attention & Sequence: `MultiHeadAttention` (MHA/GQA/MQA + RoPE), `MlaAttention` (Multi-Head Latent Attention), `SsmMamba`
  - Feed-Forward & Routing: `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`
  - Honest escape hatch: `Custom { op_name, attrs }` (never silently dropped; always surfaced by `DialectVerifier`)
- **20 Pure SSA `GraphOp`s** (`nodes: Vec<IrNode>`):
  - `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **Canonical Parameter Inventory** (`params: Vec<ParamSpec>`):
  - Every parameter is normalized into SynOP canonical layout (`OutIn` for linear weights `[out, in]`, `Oihw` for Conv2d `[O, I, kH, kW]`, unfused Q/K/V), tagged with `ParamRole` (`Weight | Bias | Buffer | TiedAlias`) and optional `tied_to: Option<String>`.
- **Purification Audit Trail** (`rewrites: Vec<RewriteRecord>`):
  - Logs every automatic purification applied by the hub (`kind`, `location`, `detail`).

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

### Step 2.2: `DialectVerifier` — Automatic Purification & Structural Audit (`verifier.rs`)

Before any target code or weight plan is emitted, `DialectVerifier::purify_and_verify(&mut model)` runs seven deterministic passes and produces a `VerificationReport` backed by `synop-inspect::InspectReport`:

1. **In-Place Mutation Purification (`inplace_to_ssa`)**: Any `GraphOp::InPlaceFlagged` captured from PyTorch AST ingestion is automatically rewritten into pure SSA and recorded in `model.rewrites`:
   - `+=` / `add_` → `GraphOp::Add`
   - `-=` / `sub_` → `GraphOp::Sub`
   - `*=` / `mul_` → `GraphOp::Mul`
   - `relu_` → `GraphOp::Relu` · `silu_` → `GraphOp::Silu` · `gelu_` → `GraphOp::Gelu` · `tanh_` → `GraphOp::Tanh` · `sigmoid_` → `GraphOp::Sigmoid`
   - Any unknown in-place op cannot be purified safely and emits a `SeverityLevel::Critical` (`inplace_unpurifiable`) finding that blocks code emission.
2. **Stateful RNG Lifting (`stateful_rng_to_philox`)**: Any `GraphOp::RandomNormal` with an empty `prng_key` is auto-lifted to a deterministic keyed stream (`synop_philox_key_{idx}`), guaranteeing JAX purity and cross-framework reproducibility.
3. **Acyclic SSA Def-Before-Use**: Verifies unique layer/node/input IDs, topological def-before-use ordering, and valid `CallLayer` references.
4. **Hyperparameter Invariants**: Rejects non-positive dimensions (`dim == 0`), non-finite or non-positive `eps`, invalid GQA divisibility (`num_heads % num_kv_heads != 0`), invalid dropout probability (`p < 0` or `p >= 1`), and non-finite `Scale::factor`.
5. **`MaskSafe` Taint Propagation**: Tracks `-inf` causal mask introduction (`GraphOp::CausalMask`) through subsequent nodes and verifies Softmax purification (`MaskSafe -> Finite`) so masked logits never leak `-inf` into downstream finite layers.
6. **Canonical Parameter Synthesis & `tied_to` Alias Audit**: Synthesizes missing `ParamSpec`s in canonical layout and confirms every `tied_to` target exists in `model.params`.
7. **Honest `Custom` Op Warnings & `coverage_pct`**: Any `LayerKind::Custom` or `GraphOp::CustomOp` emits an explicit `SeverityLevel::Warn` and updates `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`—zero silent placeholders.

### Step 2.3: `HfIngest` — 11 HuggingFace Architecture Families (20 `model_type`s) (`hf_ingest.rs`)

`ingest_hf_config_json(config_json, model_name_override)` parses HuggingFace `config.json` files directly in pure Rust (zero `serde_json`), automatically reads nested multimodal sub-configs (`text_config` for Gemma, `vision_config` for ViT/DINOv2/SigLIP), and expands up to `DEFAULT_MAX_EXPANDED_LAYERS = 64` blocks cleanly:

| # | Family | `model_type` Strings | Expanded Canonical Layers in `SynopCanonicalModel` |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`) + final `RmsNorm` + `Linear` (`lm_head`, optional `tied_to`) |
| 2 | **Qwen** | `qwen2`, `qwen3` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + QKV bias / QK-norm metadata] + `RmsNorm` + `SwiGluMlp`) + final `RmsNorm` + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + sliding-window metadata + RoPE] + `RmsNorm` + `SwiGluMlp`) + final `RmsNorm` + `lm_head` |
| 4 | **Gemma** | `gemma`, `gemma2`, `gemma3` | `Embedding` (reads nested `text_config`) + $L \times$ (`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`) + final `RmsNorm` + tied `lm_head` |
| 5 | **DeepSeek** | `deepseek_v2`, `deepseek_v3` | `Embedding` + $L \times$ (`RmsNorm` + `MlaAttention` [KV/Q LoRA ranks + RoPE head dim] + `RmsNorm` + dense `SwiGluMlp` or sparse `MoeBlock`) + `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]) + `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`, `mamba2` | `Embedding` + $L \times$ (`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]) + final `RmsNorm` + `lm_head` |
| 8 | **GPT** | `gpt2`, `gpt_neox` | `Embedding` + $L \times$ (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + final `LayerNorm` + `lm_head` |
| 9 | **Vision Transformer** | `vit`, `dinov2`, `siglip` | `Conv2d` patch embedding (reads nested `vision_config`) + $L \times$ (`LayerNorm` + `MultiHeadAttention` [non-causal] + `LayerNorm` + `GeluMlp`) + final `LayerNorm` |
| 10 | **Whisper** | `whisper` | 2-layer `Conv2d` audio feature stem + $L \times$ encoder blocks (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + final `LayerNorm` |
| 11 | **Diffusion Transformer** | `dit`, `flux` | Patch/latent `Linear` projection + $L \times$ (`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [non-causal] + `GeluMlp`/`SwiGluMlp`) + final projection `Linear` |

When emitting to `target="huggingface"`, `CodeEmitter` produces both the runnable `PretrainedConfig` + `PreTrainedModel` Python module (`receipt.code`) **and** a companion `receipt.extra_files["config.json"]` ready for `AutoConfig.from_pretrained(...)`.

### Step 2.4: `WeightTranslator` — Exact Bidirectional Layout Algebra (`weights.rs`)

Because every parameter in `SynopCanonicalModel` lives in one canonical memory layout (`OutIn`, `Oihw`, unfused Q/K/V), `WeightTranslator` builds an auditable `WeightRemapPlan` (JSON) and generates a **standalone executable Python 3 safetensors remapping script** with overflow-checked index math:

| `WeightTransform` Variant | Framework Boundary | Exact Mathematical Permutation | Rust / Python / C99 Kernel |
| :--- | :--- | :--- | :--- |
| `Identity` | Same-layout copies (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ ↔ Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` → Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` → PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | Fused `c_attn` / `qkv_proj` ↔ separate `q_proj`, `k_proj`, `v_proj` | Row-slice / row-concat along `[q_dim + k_dim + v_dim, in_dim]` | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama interleaved `(re₀, im₀, …)` → HuggingFace split-half | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace split-half → Meta Llama interleaved | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | Tied `lm_head.weight` ↔ `embed_tokens.weight` | Copies canonical source tensor and validates finiteness | `TiedAlias { source_key }` |

#### Running the Emitted Weight Remapping Script

Every `MigrationReceipt` embeds `receipt.weight_remap_script`—a standalone Python 3 script using `numpy` and `safetensors.numpy` with a built-in `_check_finite(...)` guard that rejects `NaN`/`Inf` before writing the destination checkpoint:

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

### Step 2.5: `HubOracle` & Live Equivalence Certification (`oracle.rs` + `transpiler.py`)

Translating syntax alone is not enough—one missing transpose or mismatched `eps` silently degrades model quality. SynOP provides a two-tier verification pipeline:

1. **Pure-Rust `HubOracle` (`certify_hub=True`)**:
   - Deterministically initializes every canonical parameter via `PhiloxRng` (`init_deterministic_params(model, seed)`).
   - Executes the canonical graph in pure Rust using **`f64`-accumulated dot products and reductions** (`execute_canonical_f32`) to eliminate catastrophic cancellation.
   - Runs `certify_model_hub` across multiple batch sizes (`batch_dims=(1, 2, 4)`), invoking `synop-inspect::NormChecker` (detecting exploding/vanishing parameter or activation norms) and `synop-inspect::GradientChecker` (central finite-difference verification up to 64 coordinates).
2. **Live Cross-Framework Execution (`verify_live_torch=True` / `verify_huggingface_live`)**:
   - `verify_pytorch_equivalence` compiles the emitted PyTorch module in memory, loads the exact `PhiloxRng` weights, runs both the live PyTorch model and the Rust `HubOracle` on deterministic probe inputs across `batch_dims=(1, 2, 4)`, and verifies `max_abs_err`, `max_rel_err`, `cosine_similarity`, and `non_finite_count`.
   - `verify_huggingface_live` compiles emitted `PretrainedConfig` + `PreTrainedModel` code and runs a live `transformers` + `torch` forward pass to verify finite logits and exact output shapes.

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

> **Real-World Numerical Parity Case Study — PyTorch `F.gelu(x)` (Exact `erf`) vs `approximate="tanh"` (JAX & SynOP)**
>
> A notorious silent numerical bug strikes whenever a GELU model is converted between PyTorch and JAX/Flax:
> - **PyTorch default** `F.gelu(x)` evaluates the exact Gaussian CDF using $\operatorname{erf}(x / \sqrt{2})$.
> - **JAX default** `jax.nn.gelu(x)` (`approximate=True`) and **SynOP** evaluate the Hendrycks & Gimpel tanh approximation:
>   $$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$
>
> Around $x \approx \pm 0.8$, these two curves differ by `~2.1e-4` **per layer**—across a 24-layer Transformer, that mismatch compounds past `1e-3` and breaks logit parity. SynOP eliminates this discrepancy at the hub: both `CodeEmitter` (Mode 1) and `RewriteRegistry` (Mode 2) explicitly emit `F.gelu(x, approximate="tanh")` for PyTorch and `jax.nn.gelu(x, approximate=True)` for JAX/Flax, consistently achieving `max_abs_err < 1e-5` and `cosine_similarity > 0.999999`.

---

## 3. Mode 2 — Step-by-Step Deep Dive into Surgical Source Rewriting (`mode="rewrite"` / `"auto"`)

### Why Dynamic Control Flow Should Not Be Flattened

Static graph tracing breaks down as soon as a model contains real inference or training logic:
- Autoregressive KV-cache branches (`if use_cache:` / `if past_key_value is not None:`)
- `nn.ModuleList` loops (`for idx, block in enumerate(self.layers):`)
- Dynamic `while` loops, Mixture-of-Experts routing, or helper methods returning tuples/dicts (`return logits, new_cache`)

Flattening these into a single static DAG either drops branches or hard-codes one trace path. When `has_dynamic_control_flow(source)` detects any of these constructs, `mode="auto"` automatically engages the **Surgical AST Source Rewriter** (`python/synop/translate/source_rewriter.py`).

### The 58-Op Rust `RewriteRegistry` SSOT (`crates/synop-translate/src/rewriter.rs`)

Even in Mode 2, **no framework-to-framework shortcut is allowed**. Every AST layer, tensor op, method call, and keyword argument passes through Rust's `RewriteRegistry` via `N -> CanonicalOpKey -> N`:

- **58 `CanonicalOpKey`s across 8 categories**:
  - **10 Layers / Containers**: `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential`
  - **7 Activations**: `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax`
  - **11 Arithmetic & Elementwise**: `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip`
  - **4 Reductions**: `sum`, `mean`, `max`, `argmax`
  - **13 Shape & Construction**: `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like`
  - **2 Attention / Contraction**: `sdpa`, `einsum`
  - **3 Stateful RNG**: `randn`, `randn_like`, `rand`
  - **8 In-Place Mutations**: `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid`

#### Hub Symbol & Keyword Argument Projections (`dim↔axis`, `keepdim↔keepdims`, `bias↔use_bias`, `eps↔epsilon`)

| Source Expression (PyTorch) | SynOP Hub Key | Projected `jax_flax_nnx` | Projected `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |

> **Real-World PyTorch Aliasing Pitfall Case Study — Why `h = x; h += delta` Silently Corrupts `x`**
>
> Consider a common residual loop written in PyTorch:
> ```python
> h = x
> for layer in self.layers:
>     delta = layer(h)
>     delta.relu_()
>     h += delta  # <-- BUG: mutates caller's `x` in place through alias `h`!
> ```
> In PyTorch, `h = x` binds a second name to the exact same underlying storage. Running `h += delta` silently overwrites `x`—corrupting residual skip connections, cached KV tensors, or triggering `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`. Under JAX, in-place mutation is forbidden outright.
>
> SynOP's `SourceRewriter` purifies both mutations inside the loop into pure SSA while leaving the `for` loop untouched:
> ```python
> delta = jnn.relu(delta)
> h = h + delta
> ```
> `x` is never mutated, every intermediate tensor is immutable SSA, and the rewritten module is both JAX-pure and PyTorch autograd-safe.

### Stateful RNG Lifting, JAX JIT Warnings, Diffs & `synop_rust` Skeletons

- **`jax.random.split` Lifting**: Inside dynamic branches or loops, `torch.randn_like(h)` is rewritten to:
  ```python
  rng_key, _synop_subkey_1 = jax.random.split(rng_key)
  noise = jax.random.normal(_synop_subkey_1, h.shape)
  ```
  and `SourceRewriter` automatically injects `rng_key=None` into the enclosing method signature (while `synop_python` rewrites it to deterministic `sc.randn_like(h, seed=...)`).
- **JAX JIT Data-Dependent Branch Warnings**: When targeting JAX/Flax, conditions reading tensor reductions (`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`) are preserved without breaking host logic, annotated inline with `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]`, and listed in `receipt.warnings`.
- **Full Audit Trail**: Every rewrite returns `receipt.diff` (standard unified patch), `receipt.rewrite_log` (structured per-node rule log), `receipt.warnings`, and a Rust-generated `receipt.weight_remap_script`.
- **Dynamic Python → `synop_rust` Structural Skeletons**: Static models emit complete, compilable Rust structs and forward methods. Dynamic Python control-flow rewrites targeting `synop_rust` emit structural Rust `struct` + `if`/`for` skeletons with explicit `// TODO(synop-hub)` markers wherever dynamic Python expressions require static Rust type annotations.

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

## 4. Calling `synop-translate` Across All 6 Languages

Because `synop-translate` is exported through `crates/synop-ffi` (**20 pure C99 symbols** + **2 fixed-layout PODs**: `SynopEquivalenceReport` `48B`, `SynopHubCertSummary` `32B`) and `crates/synop-node` (**22 N-API ops**), every host language calls the exact same Rust hub.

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

## 5. Scope, Verification Matrix & Honest Boundaries

### Live End-to-End Verification Matrix

| Language / Target | Crate / Suite | Verified Coverage |
| :--- | :--- | :--- |
| **Rust Core** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 0 external crates) |
| **Pure C99 FFI** | `crates/synop-ffi` | **5 / 5 PASS** (20 C99 symbols + `synop_string_free`, `48B`/`32B` static-asserted PODs) |
| **Python (Zero-Dep + Live ML)** | `python/synop/translate` | **102 / 102** zero-dep `.venv` PASS + **17 / 17** live `torch 2.10.0` + `transformers 4.57.6` + live SynOP Rust kernel execution (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) for both canonical static models and dynamic `if`/`for`/`ModuleList` models |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | **80 / 80** Node 20 tests PASS (22 N-API translate ops, strict `tsc --noEmit`) |
| **C99 & C++20** | `cpp/` (CTest) | **14 / 14** CTest PASS (strict C99 `-pedantic`, `synop_translate_test`, `synop_translate_no_except_test` under `-fno-exceptions -fno-rtti`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` verified `48B`/`32B`) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

### Honest Boundaries & Practical Tips

- **JAX Runtime Execution Is Optional**: Generated `jax_flax_linen`, `jax_flax_nnx`, and `jax_pure` targets are verified with `ast.parse` + `compile` and exact Rust weight-transposition algebra (`OutIn <-> InOut`, `OIHW <-> HWIO`, QKV split/fuse, RoPE permutation). Live JAX execution requires installing `jax` and `flax` in your Python environment.
- **Dynamic Python → `synop_rust`**: Static canonical models emit complete, compilable Rust structs and forward functions. Dynamic Python control-flow rewrites targeting `synop_rust` emit structural `struct` + `if`/`for` skeletons with explicit `// TODO(synop-hub)` markers wherever dynamic Python expressions need static Rust type annotations.
- **Custom Ops Are Never Silently Dropped**: Unrecognized layers or ops stay explicit as `LayerKind::Custom` / `GraphOp::CustomOp`, emit a `SeverityLevel::Warn`, and lower `verification.coverage_pct` honestly so you can inspect every gap before deployment.
- **Always Check `receipt.warnings` Before Deploying to JAX**: Review any `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` annotation before wrapping rewritten code in `@jax.jit`.
