# Hub-and-Spoke IR vs. Surgical AST Rewriter

:::tldr
- **Goal** | Replace $N(N-1) = 42$ brittle pairwise framework bridges with $2N = 14$ SynOP hub spokes, while keeping dynamic host control flow intact.
- **Pipeline** | `transpile_code(mode="auto")` -> `has_dynamic_control_flow()` -> static Canonical IR (`DialectVerifier` + `WeightTranslator` + `HubOracle`) or surgical `SourceRewriter` (`RewriteRegistry`, 58 `CanonicalOpKey`s).
- **Guarantee** | `#![forbid(unsafe_code)]` across `synop-translate`, zero silent in-place or RNG corruption, and single-source-of-truth symbol mapping across all 7 `FrameworkDialect` variants.
:::

---

## 1. Why `N -> SynOP -> N` Beats Pairwise Bridges

Connecting `PyTorch`, `HuggingFace`, `JAX/Flax Linen`, `JAX/Flax NNX`, `Pure JAX`, `SynOP Python`, and `SynOP Rust` directly requires $N(N-1) = 42$ bespoke translators for $N = 7$ dialects. Every new op, layout rule, or RNG convention multiplies maintenance across the matrix.

SynOP routes every translation through one canonical hub (`2N = 14` spokes). Each dialect only implements ingestion into the hub and emission out of it.

:::cards
@card [HUB DIALECTS] 7 `FrameworkDialect` Variants (`ir.rs`)
Unifies `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, and `JaxPure`. Adding an eighth dialect adds 2 spokes instead of 14 pairwise edges.

@card [STATIC PATH] Canonical IR (`verifier.rs`, `weights.rs`, `oracle.rs`)
Lowers pure feed-forward graphs into `SynopCanonicalModel`. Runs `DialectVerifier` to purify in-place ops and lift stateful RNG, `WeightTranslator` for exact layout remapping, and `HubOracle` for CPU `f64`-accumulated certification.

@card [DYNAMIC PATH] Surgical `SourceRewriter` (`rewriter.rs`, `source_rewriter.py`)
Preserves host `if`/`elif`/`else`, `for`, `while`, `ModuleList`, KV-cache branches, and `tuple`/`dict` returns directly in source AST. Rewrites only framework symbols through the Rust `RewriteRegistry` SSOT.

@card [REGISTRY] 58 `CanonicalOpKey` Entries (`rewriter.rs`)
Maps layers, activations, math ops, reductions, shape ops, `OpSdpa`/`OpEinsum`, stateful RNG (`OpRandn`/`OpRand`), and in-place mutations (`InPlaceAdd`..`InPlaceSigmoid`) under stable `synop::<category>::<name>` keys.
:::

```mermaid
flowchart TD
    subgraph IN["Source Dialects (N = 7 Spokes In)"]
        SRC_PT["PyTorch / HuggingFace"]:::copper
        SRC_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
        SRC_SY["SynOP Python / SynOP Rust"]:::copper
    end

    subgraph HUB["SynOP Central Hub (synop-translate)"]
        MODE{"mode=&quot;auto&quot;<br/>has_dynamic_control_flow()"}:::teal
        IR["Static Canonical IR<br/>SynopCanonicalModel"]:::teal
        VER["DialectVerifier<br/>Purify In-Place + Lift RNG"]:::teal
        WT["WeightTranslator<br/>Exact Layout Remap Plan"]:::teal
        ORA["HubOracle<br/>PhiloxRng + f64 Golden Cert"]:::teal
        RW["SourceRewriter + RewriteRegistry<br/>58 CanonicalOpKey Rules"]:::copper
    end

    subgraph OUT["Target Dialects (N = 7 Spokes Out)"]
        TGT["Any of 7 FrameworkDialect Targets<br/>+ Weight Remap Script"]:::teal
    end

    SRC_PT --> MODE
    SRC_JX --> MODE
    SRC_SY --> MODE

    MODE -->|"False (static DAG)"| IR
    IR --> VER --> WT --> ORA --> TGT
    MODE -->|"True (if/for/while/ModuleList)"| RW --> TGT
```

---

## 2. Pairwise Bridges vs. Hub-and-Spoke `mode="auto"`

Direct `A -> B` converters duplicate semantic rules for broadcasting, weight transposition, and PRNG threading across every pair. Worse, forcing dynamic models with KV-cache branching or MoE routing into a flat static graph strips out host control flow.

`mode="auto"` solves both problems at the boundary. Static modules lower to Canonical IR for full SSA verification and oracle execution; dynamic modules undergo surgical AST rewriting that leaves control flow intact.

:::compare
@col bad Pairwise `N(N-1)` Bridges / Forced Flattening
- Demands `42` separate converters for `7` dialects; every new dialect requires `14` new bridges.
- Duplicates in-place mutation fixes, RNG key plumbing, and layout transposes across pairs.
- Flattening `if`/`for`/`while` or MoE routing into a static DAG discards branch structure and helper methods.
- Offers no shared canonical golden reference to verify numerical equivalence across frameworks.

@col good SynOP Hub `2N` Spokes + `mode="auto"`
- Maintains `14` hub spokes (`7` ingest + `7` emit) governed by one `SynopCanonicalModel` and `RewriteRegistry`.
- `DialectVerifier::purify_and_verify` auto-purifies in-place ops and lifts stateful RNG once at the hub.
- `has_dynamic_control_flow` routes complex ASTs (`if`, `for`, `while`, `ModuleList`, multi-value returns) to `SourceRewriter`.
- `HubOracle::certify_model_hub` executes pure-Rust `f64`-accumulated golden checks with `NormChecker` and `GradientChecker`.
:::

---

## 3. How `mode="auto"` Dispatches Each Path

`transpile_code` parses the Python source AST and inspects it with `has_dynamic_control_flow`. Any presence of `If`, `For`, `While`, `IfExp`, `Try`, `Break`, `Continue`, comprehensions, `ModuleList`/`Sequential`, or `tuple`/`dict`/`list` returns switches execution to `rewrite`.

Otherwise, it selects `canonical`, lowers the module into `SynopCanonicalModel` JSON, and runs the Rust hub pipeline. Callers can still force either path explicitly with `mode="canonical"` or `mode="rewrite"`.

```mermaid
sequenceDiagram
    autonumber
    participant User as Caller
    participant Facade as transpile_code(mode="auto")
    participant AST as has_dynamic_control_flow()
    participant Hub as Rust Hub (synop-translate)
    participant RW as SourceRewriter (AST)

    User->>Facade: transpile_code(source, target, mode="auto")
    Facade->>AST: ast.parse(source)
    alt Static DAG (no dynamic control flow)
        AST-->>Facade: False -&gt; selected_mode = "canonical"
        Facade->>Hub: ingest_python_source_json() -&gt; transpile_ir_json()
        Hub->>Hub: DialectVerifier::purify_and_verify()
        Hub->>Hub: WeightTranslator::build_remap_plan()
        opt certify_hub = True
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: Target code + IR JSON + WeightRemapPlan
    else Dynamic control flow detected
        AST-->>Facade: True -&gt; selected_mode = "rewrite"
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: Query RewriteRegistry (58 CanonicalOpKey rules)
        Hub-->>RW: TargetRewriteRule + kwargs + purification
        RW-->>Facade: Rewritten code + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

:::steps
#### 1. Parse and classify source control flow
`transpile_code` accepts `"auto"`, `"canonical"`, or `"rewrite"`. Under `"auto"`, `has_dynamic_control_flow(source)` walks `ast.parse(source)` to detect branches, loops, comprehensions, container modules, or multi-value returns.

#### 2. Canonical path: lower to `SynopCanonicalModel`
Static modules call `ingest_python_source_json` and pass the canonical JSON graph into `_core_translate.transpile_ir_json`. Every op and shape lives in one dialect-neutral IR.

#### 3. Purify, remap weights, and certify
`DialectVerifier::purify_and_verify` converts `GraphOp::InPlaceFlagged` nodes to pure SSA and lifts stateful RNG. `WeightTranslator::build_remap_plan` computes shape-checked transposes and key remaps, and `HubOracle` certifies outputs via `PhiloxRng` initialization.

#### 4. Rewrite path: surgical AST replacement via `RewriteRegistry`
Dynamic modules pass through `SourceRewriter`, which leaves host control flow, class methods, and return tuples untouched. Each framework call or in-place tensor method resolves to a `CanonicalOpKey` inside the Rust `RewriteRegistry` before emitting the target dialect call.

#### 5. Emit unified `MigrationReceipt`
Both paths return a `MigrationReceipt` containing target code, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, warnings, and verification metadata. The rewrite path additionally records a unified `diff` and per-site `rewrite_log`.
:::

---

## 4. `RewriteRegistry` Categories and Core Symbols

:::details 58 `CanonicalOpKey` Categories (`crates/synop-translate/src/rewriter.rs`)
| Category | Count | Representative `CanonicalOpKey` Variants |
| :--- | :--- | :--- |
| Layers / Containers | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| Activations | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| Arithmetic &amp; Elementwise | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| Reductions | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| Shape &amp; Tensor Construction | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| Attention / Contraction | 2 | `OpSdpa`, `OpEinsum` |
| Stateful RNG (Lifted) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| In-Place Mutations (Purified) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **Total** | **58** | `ALL_CANONICAL_REWRITE_OPS` (`synop::<category>::<name>`) |
:::

:::details `synop-translate` Core Symbols Matrix
| Symbol | Module | Role / Guarantee |
| :--- | :--- | :--- |
| `FrameworkDialect` | `crates/synop-translate/src/ir.rs` | Enum of all 7 source/target dialects orbiting the hub. |
| `DialectVerifier` | `crates/synop-translate/src/verifier.rs` | Auto-purifies in-place ops to SSA, lifts RNG keys, and verifies IR invariants. |
| `WeightTranslator` | `crates/synop-translate/src/weights.rs` | Builds and executes overflow-checked `WeightRemapPlan` with finite guards. |
| `HubOracle` | `crates/synop-translate/src/oracle.rs` | Pure-Rust `f64`-accumulated golden forward oracle and `NormChecker`/`GradientChecker` certifier. |
| `EquivalenceVerifier` | `crates/synop-translate/src/oracle.rs` | Elementwise `(rtol, atol)` and cosine-similarity cross-framework check. |
| `RewriteRegistry` | `crates/synop-translate/src/rewriter.rs` | Rust SSOT mapping 58 `CanonicalOpKey`s across all 7 target dialects. |
| `has_dynamic_control_flow` | `python/synop/translate/source_rewriter.py` | AST classifier driving `mode="auto"` between canonical IR and rewrite paths. |
| `transpile_code` | `python/synop/translate/transpiler.py` | Public facade returning a `MigrationReceipt` for both modes. |
:::
