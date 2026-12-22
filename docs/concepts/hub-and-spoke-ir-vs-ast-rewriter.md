# Hub-and-Spoke IR vs Surgical AST Rewriter

:::tldr
- **Problem Solved** | Directly translating pairwise across $N = 7$ dialects—PyTorch, HuggingFace, JAX (Flax Linen/NNX/Pure), and SynOP—requires maintaining $N(N-1) = 42$ bridges. Moreover, forcing dynamic code with KV-cache branches, MoE routing, and `for`/`while` loops into a flat static graph strips out the original control flow.
- **Unified Design** | `synop-translate` routes all conversions through a central hub (`2N = 14` spokes). `transpile_code(mode="auto")` dispatches static DAGs to the **canonical IR pipeline (`SynopCanonicalModel` + `DialectVerifier` + `WeightTranslator` + `HubOracle`)**, and dynamic control flow to the **surgical `SourceRewriter` (`RewriteRegistry`, 58 `CanonicalOpKey` entries)**.
- **Runtime & Language Support** | `#![forbid(unsafe_code)]` across `synop-translate`, support for 20 HuggingFace model families (`HfIngest`), pure Rust `f64`-accumulated oracle certification, and equal support across **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23**.
:::

---

## 1. Key Terms to Know First

- **Hub-and-Spoke Translation**: Rather than wiring direct bridges $A \to B$, every input dialect lowers into **one neutral hub IR (`SynopCanonicalModel`)** and then emits to the target dialect. Adding a new dialect adds only **2 spokes (1 inbound + 1 outbound)** rather than $2N$ pairwise bridges.
- **Dialect (`FrameworkDialect`)**: A framework-specific syntax and convention for expressing the same deep learning model. SynOP treats 7 dialects as first-class: `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, and `JaxPure`.
- **In-Place Purification**: Operations like PyTorch's `x.add_(y)` or `relu_(x)` mutate existing tensor memory, conflicting with functional frameworks (JAX) and SSA graphs during backprop. `DialectVerifier` automatically rewrites them into pure SSA expressions returning a new value (`purified`).
- **Stateful RNG Lifting**: Lifts PyTorch's implicit global random state (`torch.randn`) into explicit key-passing conventions (`PhiloxRng` / `PRNGKey`) for JAX/SynOP to preserve deterministic reproducibility.
- **Surgical AST Rewriter**: Instead of flattening code into a static graph and regenerating everything from scratch, the rewriter keeps the original AST's `if`/`for`/`while` blocks, helper methods, and return tuples intact, **replacing only framework symbols and argument conventions locally**.

---

## 2. The Problem and SynOP's Approach

Cross-framework model porting typically fails for three reasons:

1. **$O(N^2)$ bridge maintenance explosion**: Wiring 7 dialects pairwise demands 42 converters, duplicating weight transposition (`OIHW ↔ HWIO`), `fused QKV` splitting, and `RoPE` interleaved/half layout rules across every pair.
2. **Lost dynamic control flow**: Force-tracing real model code containing KV-cache branches, MoE routing, `ModuleList` loops, or multi-value `tuple`/`dict` returns into a pure static DAG erases branching logic.
3. **Unverified numerical divergence**: Even syntactically clean translations silently produce wrong outputs if a single weight transpose, in-place mutation, or RNG rule is misaligned.

SynOP solves all three with a **dual-path architecture and central oracle certification** in `synop-translate`:
- **Static models and HuggingFace configs**: Lift into the `SynopCanonicalModel` hub and run once through `DialectVerifier` (in-place purification and RNG lifting) → `WeightTranslator` (`WeightRemapPlan`: `OIHW↔HWIO`, `fused QKV` split/merge, `RoPE` layout conversion) → `HubOracle` (`f64`-accumulated `PhiloxRng` golden check).
- **Dynamic control-flow models**: Whenever `has_dynamic_control_flow()` detects branches, loops, comprehensions, `ModuleList`, or multi-returns, dispatch to `SourceRewriter`, which preserves original AST structure and rewrites symbols only using Rust's `RewriteRegistry` (58 `CanonicalOpKey` SSOT entries).

---

## 3. Core Architecture

:::cards
- **7 `FrameworkDialect`s (`ir.rs`)** | Unifies `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, and `JaxPure` with `HfIngest` (ingesting `config.json` for 20 HF model families)
- **Static Hub Pipeline (`verifier.rs`, `weights.rs`, `oracle.rs`)** | Combines `DialectVerifier::purify_and_verify`, `WeightTranslator::build_remap_plan` (transpose, QKV split, RoPE transform), and `HubOracle::certify_model_hub` (pure Rust `f64` accumulation + `NormChecker`/`GradientChecker`)
- **Surgical `SourceRewriter` (`rewriter.rs`)** | Preserves `if`/`elif`/`else`/`for`/`while`/`ModuleList` and multi-returns while rewriting only symbols and keyword arguments (`KwargProjection`) via the 58-entry `CanonicalOpKey` SSOT
- **`SynopTranslationHub::weave_all`** | Emits multiple target dialect implementations, weight-remap scripts (`to_python_script`), and a verification receipt (`HubTranslationReceipt`) from a single canonical model or HF config
:::

```mermaid
flowchart TD
    IN_PT["PyTorch / HuggingFace (20 config families)"]:::copper
    IN_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
    IN_SY["SynOP Python / SynOP Rust"]:::copper
    MODE["mode=auto: has_dynamic_control_flow()"]:::teal
    IR["Static hub: SynopCanonicalModel"]:::teal
    VER["DialectVerifier: in-place purification + RNG lifting"]:::teal
    WT["WeightTranslator: OIHW/QKV/RoPE remapping"]:::teal
    ORA["HubOracle: f64 golden oracle certification"]:::teal
    RW["SourceRewriter + RewriteRegistry (58-entry SSOT)"]:::copper
    OUT["7 target dialect outputs + WeightRemapPlan"]:::slate

    IN_PT --> MODE
    IN_JX --> MODE
    IN_SY --> MODE
    MODE --> IR
    MODE --> RW
    IR --> VER --> WT --> ORA --> OUT
    RW --> OUT
```

---

## 4. Comparison with Conventional Approaches

:::compare
- **1:1 Direct Bridges `N(N-1)` / Forced Flattening** | Linking `7` dialects requires `42` converters, and adding a new dialect demands `14` more. Flattening dynamic branches and loops into static graphs strips helper methods and control flow.
- **SynOP Hub `2N` Spokes + `mode="auto"`** | Maintains only `14` spokes (`7` inbound + `7` outbound). Static DAGs pass through canonical IR and `HubOracle` numerical certification, while dynamic control flow preserves its original AST structure via `SourceRewriter`.
:::

---

## 5. Execution Flow and 6-Language Mapping

:::steps
1. **Detect execution mode**: `transpile_code(source, target, mode="auto")` runs `ast.parse(source)` followed by `has_dynamic_control_flow()` to check for `If`, `For`, `While`, `IfExp`, `Try`, `ModuleList`, comprehensions, or multi-value returns.
2. **Static path (`canonical`)**: When no dynamic control flow is present, lower to `SynopCanonicalModel`, execute `DialectVerifier::purify_and_verify()` → `WeightTranslator::build_remap_plan()` → optional `HubOracle::certify_model_hub()`, and emit the target dialect with `CodeEmitter`.
3. **Dynamic path (`rewrite`)**: When dynamic control flow is detected, `SourceRewriter` queries Rust's `RewriteRegistry` for the 58 `CanonicalOpKey` rules and argument mappings, rewriting only calls and in-place methods in the original AST while generating a unified `diff` and `rewrite_log`.
4. **Return receipt**: Both paths return a `MigrationReceipt` containing target source code, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, warnings, and verification metrics.
5. **Call identically from all 6 development languages**: `SynopTranslationHub`, `HfIngest`, `RewriteRegistry`, `WeightTranslator`, and `HubOracle` are exposed over the C99 ABI (`synop_c_translate.h`) in **Rust · Python (`synop.translate`) · TypeScript (`synop-node`) · C99/C++20 (`synop/translate.hpp`) · C#/Unity (`SynOP.Translate`) · Java 23 (`rs.synop.translate`)**.
:::

```mermaid
sequenceDiagram
    autonumber
    participant User as Caller
    participant Facade as transpile_code(mode=auto)
    participant AST as has_dynamic_control_flow
    participant Hub as Rust Hub (synop-translate)
    participant RW as SourceRewriter

    User->>Facade: transpile_code(source, target, mode=auto)
    Facade->>AST: ast.parse(source)
    alt Static DAG
        AST-->>Facade: False (canonical)
        Facade->>Hub: ingest -> purify_and_verify -> build_remap_plan
        opt certify_hub
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: Target code + IR JSON + WeightRemapPlan
    else Dynamic control flow detected
        AST-->>Facade: True (rewrite)
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: Query RewriteRegistry (58 CanonicalOpKey)
        Hub-->>RW: TargetRewriteRule + purification rules
        RW-->>Facade: Rewritten code + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

---

## 6. Current Limitations and Caveats

- **AST rewriter input language**: `has_dynamic_control_flow()` and `SourceRewriter` currently operate on **Python AST** source code. Pure Rust models enter and exit via the `SynopCanonicalModel` canonical IR path (`emitter.rs`).
- **Unregistered custom ops**: User-defined C++/CUDA custom extensions outside the 58 `CanonicalOpKey` entries in `RewriteRegistry` are not automatically rewritten; original calls are kept intact and logged in `MigrationReceipt` warnings.
- **`HubOracle` certification scope**: The canonical IR path certifies numerical equivalence directly via pure Rust `f64`-accumulated `EquivalenceVerifier`/`HubOracle`. For the dynamic AST rewrite path, execute both source and target frameworks afterward to compare outputs.

---

:::details Implementation Specification (58 `CanonicalOpKey` Entries and Core `synop-translate` Symbols)

| Category | Count | Key `CanonicalOpKey` Entries (`rewriter.rs`) |
| :--- | :---: | :--- |
| Layers / Containers | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| Activations | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| Arithmetic & Elementwise | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| Reductions | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| Shape & Tensor Creation | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| Attention / Contraction | 2 | `OpSdpa`, `OpEinsum` |
| Stateful RNG (Lifted) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| In-Place Mutations (Purified) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **Total** | **58** | `synop::<category>::<name>` SSOT |

| Core Symbol | Module | Role & Guarantee |
| :--- | :--- | :--- |
| `FrameworkDialect` / `SynopCanonicalModel` | `ir.rs` | 7 dialects and dialect-neutral canonical IR |
| `HfIngest` | `hf_ingest.rs` | `config.json` ingest for 20 HuggingFace model families |
| `DialectVerifier` | `verifier.rs` | In-place SSA purification, RNG key lifting, IR invariant checks |
| `WeightTranslator` | `weights.rs` | `OIHW↔HWIO`, `fused QKV` split/merge, `RoPE` layout remapping |
| `HubOracle` / `EquivalenceVerifier` | `oracle.rs` | Pure Rust `f64`-accumulated oracle and `(rtol, atol)` / cosine checks |
| `RewriteRegistry` | `rewriter.rs` | 58 `CanonicalOpKey` → 7-dialect `TargetRewriteRule` SSOT |
| `SynopTranslationHub::weave_all` | `lib.rs` | Single source → simultaneous multi-dialect emission |
:::
