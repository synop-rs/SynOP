# 07 — SynOP Central Hub Transpiler & Surgical Source Rewriter (`synop-translate`)

:::tldr
- **Goal** | Convert ML models, weights, and dynamic Python code across 7 dialects (`synop_rust`, `synop_python`, `pytorch`, `huggingface`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`) through one pure-Rust hub.
- **Order** | Select mode (`auto` / `canonical` / `rewrite`) -> ingest & purify (7 passes) -> remap weights -> certify with `HubOracle` / live runtime -> emit 1 or all 7 targets.
- **Guarantee** | `#![forbid(unsafe_code)]`, 0 external crates, zero `.unwrap()` in production paths, `max_abs_err < 1e-5` and `cosine_similarity > 0.999999` on live PyTorch/HF equivalence gates.
:::

## 1. Hub-and-Spoke Architecture & Mode Selection

`synop-translate` (**Interop Axis 1**) replaces $N(N - 1) = 42$ pairwise bridges for $N = 7$ dialects with $2N = 14$ spokes orbiting one Rust Single Source of Truth.

:::compare
@col bad Pairwise Mesh ($N \times N = 42$ Translators)
- **Quadratic drift**: Fixing RoPE permutation or GELU approximation in `PyTorch -> Flax Linen` leaves `HF -> Flax NNX` and `PyTorch -> Pure JAX` out of sync.
- **Duplicated safety checks**: In-place SSA purification, RNG lifting, `MaskSafe` tainting, and Conv2d layout rules drift across pairs.
- **No shared oracle**: Bugs shared by two frameworks go undetected without a canonical reference.

@col good SynOP Hub-and-Spoke ($2N = 14$ Spokes)
- **Single verification pass**: `DialectVerifier`, `WeightTranslator`, and `HubOracle` run once in pure Rust.
- **Exact layout algebra**: Every parameter normalizes to canonical `OutIn` / `Oihw` / unfused QKV before target projection.
- **Auditable output**: Every conversion returns target code, a `MigrationReceipt`, and a standalone safetensors remap script.
:::

`transpile_code(..., mode="auto")` inspects the input with `has_dynamic_control_flow(source)` and routes static graphs to the **Canonical IR Hub** and dynamic Python control flow (`if`, `for`, `while`, KV-cache, `nn.ModuleList`) to the **Surgical AST SourceRewriter**.

```mermaid
flowchart TD
    SRC["Source Input<br/>PyTorch / HF / Flax / SynOP"]:::copper --> DET{"mode='auto'<br/>Dynamic Control Flow?"}

    subgraph CAN_LANE["Mode 1: Canonical IR Hub"]
        CAN["Canonical IR Ingest<br/>AST / HF -&gt; SynopCanonicalModel"]
        VER["DialectVerifier + WeightTranslator<br/>7 SSA Passes · Layout Algebra"]
        ORA["HubOracle + 7-Target Emitter<br/>f64 Golden · All 7 Dialects"]
    end

    subgraph SRW_LANE["Mode 2: Surgical AST Rewriter"]
        SRW["Surgical SourceRewriter<br/>Preserves if / for / KV-Cache"]
        REG["58-Op RewriteRegistry (SSOT)<br/>N -&gt; CanonicalOpKey -&gt; N"]
        DIFF["Rewritten Source + Diff<br/>JIT Warnings + Weight Script"]
    end

    REC["MigrationReceipt<br/>Code · Weight Plan · Audit Log"]:::safe

    DET -->|"Static / HF Config"| CAN
    CAN --> VER
    VER --> ORA
    ORA --> REC

    DET -->|"Dynamic Host Logic"| SRW
    SRW <-->|"Symbol &amp; Kwarg Query"| REG
    REG --> DIFF
    DIFF --> REC
```

:::compare
@col a Mode 1: Canonical IR Hub
- Parses static Python AST, HuggingFace `config.json`, or canonical IR JSON into `SynopCanonicalModel` (`schema_version = 1`).
- Runs all 7 `DialectVerifier` passes, `PhiloxRng` + `f64` `HubOracle` certification, and 1-to-7 target weaving (`weave_all_targets`).
- Emits complete, compilable code for all 7 targets plus companion `extra_files["config.json"]` for `target="huggingface"`.

@col b Mode 2: Surgical AST Rewriter
- Preserves host `if use_cache:`, `for layer in self.layers:`, `while`, MoE routing, and tuple/dict returns verbatim.
- Queries Rust's 58-op `RewriteRegistry` (`N -> CanonicalOpKey -> N`) for every layer, tensor op, method, and kwarg (`dim<->axis`, `bias<->use_bias`, `eps<->epsilon`).
- Outputs rewritten source, unified `diff`, `rewrite_log`, JAX JIT data-dependent branch warnings, and a weight remap script.
:::

:::cards
@card [DEFAULT] `mode="auto"`
Calls `has_dynamic_control_flow(source)` to pick `canonical` for static models / HF configs and `rewrite` for dynamic Python control flow.

@card [STATIC / CERTIFY] `mode="canonical"`
Forces `SynopCanonicalModel` IR emission, 7-target weaving, `HubOracle` `f64` certification, and live PyTorch / HuggingFace equivalence checks.

@card [DYNAMIC AST] `mode="rewrite"`
Preserves host Python control flow while purifying in-place aliasing (`+=`, `relu_`) to SSA and lifting stateful RNG to `jax.random.split` or deterministic `sc.randn_like`.
:::

---

## 2. Canonical Certification Sequence

Every Mode 1 migration follows a deterministic pipeline from source ingestion through pure-Rust certification to target emission.

```mermaid
sequenceDiagram
    autonumber
    participant Source as Source / HF Config
    participant Ingest as Ingest
    participant Verifier as DialectVerifier
    participant Oracle as HubOracle
    participant Weights as WeightTranslator
    participant Emitter as CodeEmitter

    Source->>Ingest: Python AST or config.json
    Ingest->>Verifier: SynopCanonicalModel IR
    Verifier->>Verifier: 7 passes (SSA, Philox, MaskSafe)
    Verifier->>Oracle: Verified IR + InspectReport
    Oracle->>Oracle: PhiloxRng + f64 golden + Norm/Grad
    Verifier->>Weights: Canonical ParamSpecs (OutIn / OIHW)
    Weights->>Emitter: WeightRemapPlan + safetensors script
    Oracle-->>Emitter: HubCertificationReport
    Emitter-->>Source: Target code (1 or 7) + MigrationReceipt
```

:::steps
#### 1. Ingest Source or HF Config
Parse Python AST (`transpile_code`), HuggingFace `config.json` (`ingest_hf_config_json`, supporting 11 families / 20 `model_type`s and nested `text_config` / `vision_config`), or existing IR JSON (`SynopCanonicalModel::from_json`) into one canonical graph.

#### 2. Purify & Verify (7 Deterministic Passes)
`DialectVerifier::purify_and_verify(&mut model)` produces a `VerificationReport` backed by `synop-inspect::InspectReport`:
1. **`inplace_to_ssa`**: Rewrites `+=`/`add_`, `-=`/`sub_`, `*=`/`mul_`, `relu_`, `silu_`, `gelu_`, `tanh_`, `sigmoid_` into pure SSA nodes; unknown in-place ops emit `SeverityLevel::Critical` (`inplace_unpurifiable`) and block emission.
2. **`stateful_rng_to_philox`**: Lifts empty `prng_key` `GraphOp::RandomNormal` nodes to deterministic `synop_philox_key_{idx}` streams.
3. **Acyclic SSA Def-Before-Use**: Verifies unique layer/node/input IDs, topological order, and valid `CallLayer` targets.
4. **Hyperparameter Invariants**: Rejects `dim == 0`, non-finite/non-positive `eps`, `num_heads % num_kv_heads != 0`, dropout `p < 0` or `p >= 1`, and non-finite `Scale::factor`.
5. **`MaskSafe` Taint Propagation**: Tracks `-inf` from `GraphOp::CausalMask` and enforces Softmax purification (`MaskSafe -> Finite`).
6. **Parameter Synthesis & `tied_to` Audit**: Synthesizes canonical `ParamSpec`s and checks every `tied_to` alias exists in `model.params`.
7. **Honest `Custom` Op Accounting**: Emits `SeverityLevel::Warn` for `LayerKind::Custom` / `GraphOp::CustomOp` and computes `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`.

#### 3. Remap Weights Across Layouts
`WeightTranslator` compiles canonical `ParamSpec`s (`OutIn`, `Oihw`, unfused Q/K/V) into a JSON `WeightRemapPlan` and embeds a standalone Python 3 safetensors remap script (`receipt.weight_remap_script`) guarded by `_check_finite(...)` against `NaN`/`Inf`.

```bash
python -c '
from synop import translate as st
receipt = st.transpile_hf_config(open("config.json").read(), target="jax_flax_nnx")
open("remap_to_flax.py", "w").write(receipt.weight_remap_script)
'
python remap_to_flax.py model_pytorch.safetensors model_flax_nnx.safetensors
```

#### 4. Certify Numerical Equivalence
`HubOracle::certify_model_hub` initializes parameters via `PhiloxRng` (`init_deterministic_params`), executes `f64`-accumulated reference math (`execute_canonical_f32`) across `batch_dims=(1, 2, 4)`, and runs `NormChecker` + `GradientChecker` (up to 64 finite-difference coordinates). Setting `verify_live_torch=True` or calling `verify_huggingface_live` compiles and executes the emitted model against the Rust golden oracle.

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

> **GELU Parity Guard**: PyTorch's default `F.gelu(x)` uses exact $\operatorname{erf}(x/\sqrt{2})$, while JAX (`approximate=True`) and SynOP use the tanh approximation—a `~2.1e-4` per-layer gap near $x \approx \pm 0.8$ that compounds past `1e-3` across 24 layers. Both `CodeEmitter` and `RewriteRegistry` explicitly emit `F.gelu(x, approximate="tanh")` and `jax.nn.gelu(x, approximate=True)`.

$$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$

#### 5. Emit 1 or All 7 Targets (or Surgical AST Rewrite)
Weave one static model or HF `config.json` into all 7 targets at once, or surgically rewrite dynamic PyTorch code while keeping `if`/`for`/`ModuleList` logic intact.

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

### Surgical Rewriter Safeguards (Mode 2)

:::compare
@col bad PyTorch In-Place Aliasing Bug
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta.relu_()
    h += delta  # Mutates caller's `x` in place!
```
Overwrites residual inputs / cached KV tensors, breaks autograd, and is illegal in JAX.

@col good Purified SSA (Loop Preserved)
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta = jnn.relu(delta)
    h = h + delta
```
Leaves the `for` loop intact while keeping `x` immutable and JAX-pure.
:::

- **Stateful RNG lifting**: Rewrites `torch.randn_like(h)` to `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)` and injects `rng_key=None` into the method signature (or emits deterministic `sc.randn_like(h, seed=...)` for `synop_python`).
- **JAX JIT branch warnings**: Data-dependent conditions (`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`) stay intact with inline `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` annotations and entries in `receipt.warnings`.
- **Dynamic Python -> `synop_rust`**: Emits structural Rust `struct` + `if`/`for` skeletons with explicit `// TODO(synop-hub)` markers wherever dynamic Python expressions require static Rust types.

---

## 3. Calling the Hub Across All 6 Languages

`synop-translate` exports **20 pure C99 symbols** + **2 fixed-layout PODs** (`SynopEquivalenceReport` `48B`, `SynopHubCertSummary` `32B`) via `crates/synop-ffi` and **22 N-API ops** via `crates/synop-node`.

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

## 4. Deep Reference

:::details SynopCanonicalModel IR Schema & Example JSON
`SynopCanonicalModel` (`crates/synop-translate/src/ir.rs`, `CANONICAL_IR_SCHEMA_VERSION = 1`) round-trips strict RFC 8259 JSON via `to_json()` / `from_json()` with zero dependencies.

- **Dialects & Typed Ports**: `FrameworkDialect` (`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, `metadata`, and `TensorPort { name, shape, dtype }` (`F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`).
- **15 `LayerKind`s**: `Linear`, `Embedding`, `Conv2d`, `Dropout`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention`, `MlaAttention`, `SsmMamba`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`, `Custom { op_name, attrs }`.
- **20 Pure SSA `GraphOp`s**: `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **Parameters & Audit Trail**: `params: Vec<ParamSpec>` (canonical `OutIn`, `Oihw`, unfused Q/K/V, `ParamRole`: `Weight | Bias | Buffer | TiedAlias`, `tied_to: Option<String>`) and `rewrites: Vec<RewriteRecord>` (`kind`, `location`, `detail`).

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

:::details 11 HuggingFace Families (20 model_types)
`ingest_hf_config_json(config_json, model_name_override)` (`crates/synop-translate/src/hf_ingest.rs`) parses JSON in pure Rust (zero `serde_json`), reads nested `text_config` (Gemma) and `vision_config` (ViT/DINOv2/SigLIP), and expands up to `DEFAULT_MAX_EXPANDED_LAYERS = 64` blocks. Emitting to `target="huggingface"` generates both `PretrainedConfig` + `PreTrainedModel` (`receipt.code`) and `receipt.extra_files["config.json"]` for `AutoConfig.from_pretrained(...)`.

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
:::

:::details WeightTranslator Layout Permutations & Remap Script
`WeightTranslator` (`crates/synop-translate/src/weights.rs`) uses overflow-checked index math to produce `WeightRemapPlan` JSON and standalone Python 3 (`numpy` + `safetensors.numpy`) remapping scripts with `_check_finite(...)` validation.

| `WeightTransform` Variant | Framework Boundary | Exact Mathematical Permutation | Rust / Python / C99 Kernel |
| :--- | :--- | :--- | :--- |
| `Identity` | Same-layout copies (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ <-> Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` -> Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` -> PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | Fused `c_attn` / `qkv_proj` <-> separate `q_proj`, `k_proj`, `v_proj` | Row-slice / row-concat along `[q_dim + k_dim + v_dim, in_dim]` | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama interleaved `(re0, im0, ...)` -> HuggingFace split-half | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace split-half -> Meta Llama interleaved | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | Tied `lm_head.weight` <-> `embed_tokens.weight` | Copies canonical source tensor and validates finiteness | `TiedAlias { source_key }` |
:::

:::details 58-Op RewriteRegistry & Projection Rules
`crates/synop-translate/src/rewriter.rs` defines 58 `CanonicalOpKey`s across 8 categories (queried by `python/synop/translate/source_rewriter.py`):

| Category | Count | `CanonicalOpKey` Members |
| :--- | :-: | :--- |
| **Layers / Containers** | 10 | `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential` |
| **Activations** | 7 | `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax` |
| **Arithmetic & Elementwise** | 11 | `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip` |
| **Reductions** | 4 | `sum`, `mean`, `max`, `argmax` |
| **Shape & Construction** | 13 | `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like` |
| **Attention / Contraction** | 2 | `sdpa`, `einsum` |
| **Stateful RNG** | 3 | `randn`, `randn_like`, `rand` |
| **In-Place Mutations** | 8 | `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid` |

Sample symbol & keyword-argument projections (`dim<->axis`, `keepdim<->keepdims`, `bias<->use_bias`, `eps<->epsilon`):

| Source Expression (PyTorch) | SynOP Hub Key | Projected `jax_flax_nnx` | Projected `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |
:::

:::details Live Verification Matrix & Honest Boundaries
| Language / Target | Crate / Suite | Verified Coverage |
| :--- | :--- | :--- |
| **Rust Core** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 0 external crates) |
| **Pure C99 FFI** | `crates/synop-ffi` | **5 / 5 PASS** (20 C99 symbols + `synop_string_free`, `48B`/`32B` static-asserted PODs) |
| **Python (Zero-Dep + Live ML)** | `python/synop/translate` | **102 / 102** zero-dep `.venv` PASS + **17 / 17** live `torch 2.10.0` + `transformers 4.57.6` + live SynOP Rust kernel execution (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) for static and dynamic `if`/`for`/`ModuleList` models |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | **80 / 80** Node 20 tests PASS (22 N-API translate ops, strict `tsc --noEmit`) |
| **C99 & C++20** | `cpp/` (CTest) | **14 / 14** CTest PASS (strict C99 `-pedantic`, `synop_translate_test`, `synop_translate_no_except_test` under `-fno-exceptions -fno-rtti`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` verified `48B`/`32B`) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

**Honest Boundaries**:
- **JAX runtime is optional**: Emitted `jax_flax_linen`, `jax_flax_nnx`, and `jax_pure` targets pass `ast.parse` + `compile` and Rust weight-transposition tests; live execution requires `jax` and `flax` installed.
- **Dynamic Python -> `synop_rust`**: Static canonical models emit compilable Rust structs and forward functions; dynamic rewrites emit structural `struct` + `if`/`for` skeletons with `// TODO(synop-hub)` markers.
- **No silent drops**: Unknown layers or ops remain `LayerKind::Custom` / `GraphOp::CustomOp`, emit `SeverityLevel::Warn`, and lower `verification.coverage_pct`.
- **Inspect JAX JIT warnings**: Review every `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` entry in `receipt.warnings` before wrapping code in `@jax.jit`.
:::
