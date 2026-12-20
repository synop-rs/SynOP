# 星型中心 IR 与外科手术式 AST 重写器

:::tldr
- **目标** | 用 $2N = 14$ 条 SynOP 中心辐条替代 $N(N-1) = 42$ 条脆弱的成对框架桥接器，同时完整保留动态宿主控制流。
- **路径** | `transpile_code(mode="auto")` -> `has_dynamic_control_flow()` -> 静态规范 IR（`DialectVerifier` + `WeightTranslator` + `HubOracle`）或外科手术式 `SourceRewriter`（`RewriteRegistry`，58 个 `CanonicalOpKey`）。
- **保证** | `synop-translate` 全量 `#![forbid(unsafe_code)]`、零静默原地修改或 RNG 污染，以及跨全部 7 种 `FrameworkDialect` 变体的单一事实来源符号映射。
:::

---

## 1. 为何 `N -> SynOP -> N` 胜过成对桥接器

直接互连 `PyTorch`、`HuggingFace`、`JAX/Flax Linen`、`JAX/Flax NNX`、`Pure JAX`、`SynOP Python` 与 `SynOP Rust` 这 $N = 7$ 种方言，需要编写 $N(N-1) = 42$ 个定制转换器。每增加一个算子、布局规则或 RNG 约定，都会让维护矩阵成倍膨胀。

SynOP 将所有转换路由经由一个规范中心（$2N = 14$ 条辐条）。每种方言只需实现进入中心与从中心发射两个方向。

:::cards
@card [中心方言] 7 种 `FrameworkDialect` 变体（`ir.rs`）
统一 `SynopRust`、`SynopPython`、`PyTorch`、`HuggingFace`、`JaxFlaxLinen`、`JaxFlaxNnx` 与 `JaxPure`。新增第 8 种方言只需增加 2 条辐条，而非 14 条成对边。

@card [静态路径] 规范 IR（`verifier.rs`、`weights.rs`、`oracle.rs`）
将纯前馈图降级为 `SynopCanonicalModel`。运行 `DialectVerifier` 净化原地操作并提升有状态 RNG，运行 `WeightTranslator` 精确重映射布局，并运行 `HubOracle` 完成 CPU `f64` 累加认证。

@card [动态路径] 外科手术式 `SourceRewriter`（`rewriter.rs`、`source_rewriter.py`）
直接在源 AST 中保留宿主 `if`/`elif`/`else`、`for`、`while`、`ModuleList`、KV 缓存分支以及 `tuple`/`dict` 返回值。仅通过 Rust `RewriteRegistry` SSOT 重写框架符号。

@card [注册表] 58 个 `CanonicalOpKey` 条目（`rewriter.rs`）
以稳定的 `synop::<category>::<name>` 键映射层、激活、数学算子、归约、形状操作、`OpSdpa`/`OpEinsum`、有状态 RNG（`OpRandn`/`OpRand`）以及原地修改（`InPlaceAdd`..`InPlaceSigmoid`）。
:::

```mermaid
flowchart TD
    subgraph IN["源方言（N = 7 条入站辐条）"]
        SRC_PT["PyTorch / HuggingFace"]:::copper
        SRC_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
        SRC_SY["SynOP Python / SynOP Rust"]:::copper
    end

    subgraph HUB["SynOP 中心枢纽（synop-translate）"]
        MODE{"mode=&quot;auto&quot;<br/>has_dynamic_control_flow()"}:::teal
        IR["静态规范 IR<br/>SynopCanonicalModel"]:::teal
        VER["DialectVerifier<br/>净化原地操作 + 提升 RNG"]:::teal
        WT["WeightTranslator<br/>精确布局重映射计划"]:::teal
        ORA["HubOracle<br/>PhiloxRng + f64 基准认证"]:::teal
        RW["SourceRewriter + RewriteRegistry<br/>58 条 CanonicalOpKey 规则"]:::copper
    end

    subgraph OUT["目标方言（N = 7 条出站辐条）"]
        TGT["7 种 FrameworkDialect 目标中的任意一种<br/>+ 权重重映射脚本"]:::teal
    end

    SRC_PT --> MODE
    SRC_JX --> MODE
    SRC_SY --> MODE

    MODE -->|"False（静态 DAG）"| IR
    IR --> VER --> WT --> ORA --> TGT
    MODE -->|"True（if/for/while/ModuleList）"| RW --> TGT
```

---

## 2. 成对桥接器 vs 星型中心 `mode="auto"`

直接的 `A -> B` 转换器会在每对框架之间重复实现广播、权重转置与 PRNG 传递等语义规则。更糟的是，将带有 KV 缓存分支或 MoE 路由的动态模型强行压扁为静态图会丢失宿主控制流。

`mode="auto"` 在边界处同时解决了这两个问题。静态模块降级至规范 IR 以完成完整 SSA 验证与 Oracle 执行；动态模块则经过外科手术式 AST 重写，完整保留原有控制流。

:::compare
@col bad 成对 `N(N-1)` 桥接器 / 强行扁平化
- `7` 种方言需要 `42` 个独立转换器；每新增一种方言都必须补充 `14` 个新桥接器。
- 原地修改修复、RNG 键传递与布局转置在各语言对之间重复编写。
- 将 `if`/`for`/`while` 或 MoE 路由压扁为静态 DAG 会丢弃分支结构与辅助方法。
- 缺少共享的规范基准参考来跨框架验证数值等价性。

@col good SynOP 中心 `2N` 辐条 + `mode="auto"`
- 仅维护 `14` 条中心辐条（`7` 入 + `7` 出），由统一的 `SynopCanonicalModel` 与 `RewriteRegistry` 治理。
- `DialectVerifier::purify_and_verify` 在中心处一次性自动净化原地操作并提升有状态 RNG。
- `has_dynamic_control_flow` 将复杂 AST（`if`、`for`、`while`、`ModuleList`、多值返回）路由至 `SourceRewriter`。
- `HubOracle::certify_model_hub` 通过 `NormChecker` 与 `GradientChecker` 执行纯 Rust `f64` 累加基准检查。
:::

---

## 3. `mode="auto"` 如何分派两条路径

`transpile_code` 解析 Python 源 AST 并通过 `has_dynamic_control_flow` 检查。只要出现 `If`、`For`、`While`、`IfExp`、`Try`、`Break`、`Continue`、推导式、`ModuleList`/`Sequential` 或 `tuple`/`dict`/`list` 返回值，执行就会切换为 `rewrite`。

否则它选择 `canonical`，将模块降级为 `SynopCanonicalModel` JSON，并运行 Rust 中心流水线。调用方仍可通过 `mode="canonical"` 或 `mode="rewrite"` 显式强制指定路径。

```mermaid
sequenceDiagram
    autonumber
    participant User as 调用方
    participant Facade as transpile_code(mode="auto")
    participant AST as has_dynamic_control_flow()
    participant Hub as Rust 中心（synop-translate）
    participant RW as SourceRewriter（AST）

    User->>Facade: transpile_code(source, target, mode="auto")
    Facade->>AST: ast.parse(source)
    alt 静态 DAG（无动态控制流）
        AST-->>Facade: False -&gt; selected_mode = "canonical"
        Facade->>Hub: ingest_python_source_json() -&gt; transpile_ir_json()
        Hub->>Hub: DialectVerifier::purify_and_verify()
        Hub->>Hub: WeightTranslator::build_remap_plan()
        opt certify_hub = True
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: 目标代码 + IR JSON + WeightRemapPlan
    else 检测到动态控制流
        AST-->>Facade: True -&gt; selected_mode = "rewrite"
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: 查询 RewriteRegistry（58 条 CanonicalOpKey 规则）
        Hub-->>RW: TargetRewriteRule + kwargs + purification
        RW-->>Facade: 重写后代码 + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

:::steps
#### 1. 解析并分类源码控制流
`transpile_code` 接受 `"auto"`、`"canonical"` 或 `"rewrite"`。在 `"auto"` 下，`has_dynamic_control_flow(source)` 遍历 `ast.parse(source)` 以检测分支、循环、推导式、容器模块或多值返回。

#### 2. 规范路径：降级至 `SynopCanonicalModel`
静态模块调用 `ingest_python_source_json` 并将规范 JSON 图传入 `_core_translate.transpile_ir_json`。每个算子与形状都存在于同一个方言无关的 IR 中。

#### 3. 净化、权重重映射与认证
`DialectVerifier::purify_and_verify` 将 `GraphOp::InPlaceFlagged` 节点转换为纯 SSA 并提升有状态 RNG。`WeightTranslator::build_remap_plan` 计算带形状检查的转置与键重映射，`HubOracle` 通过 `PhiloxRng` 初始化完成输出认证。

#### 4. 重写路径：通过 `RewriteRegistry` 执行外科手术式 AST 替换
动态模块经由 `SourceRewriter` 处理，保留宿主控制流、类方法与返回元组原封不动。每个框架调用或原地张量方法都会先解析为 Rust `RewriteRegistry` 中的 `CanonicalOpKey`，再发射目标方言调用。

#### 5. 发射统一的 `MigrationReceipt`
两条路径均返回 `MigrationReceipt`，内含目标代码、`syntax_valid`、`weight_plan_json`、`weight_remap_script`、警告及验证元数据。重写路径还会额外记录统一 `diff` 与逐点 `rewrite_log`。
:::

---

## 4. `RewriteRegistry` 分类与核心符号

:::details 58 个 `CanonicalOpKey` 分类（`crates/synop-translate/src/rewriter.rs`）
| 分类 | 数量 | 代表性 `CanonicalOpKey` 变体 |
| :--- | :--- | :--- |
| 层 / 容器 | 10 | `LayerLinear`、`LayerEmbedding`、`LayerRmsNorm`、`LayerLayerNorm`、`LayerGroupNorm`、`LayerConv2d`、`LayerDropout`、`LayerMultiHeadAttention`、`LayerModuleList`、`LayerSequential` |
| 激活函数 | 7 | `OpSilu`、`OpGelu`、`OpRelu`、`OpTanh`、`OpSigmoid`、`OpSoftmax`、`OpLogSoftmax` |
| 算术与逐元素 | 11 | `OpAdd`、`OpSub`、`OpMul`、`OpMatMul`、`OpSqrt`、`OpRsqrt`、`OpExp`、`OpLog`、`OpAbs`、`OpWhere`、`OpClip` |
| 归约 | 4 | `OpSum`、`OpMean`、`OpMax`、`OpArgmax` |
| 形状与张量构造 | 13 | `OpConcat`、`OpStack`、`OpReshape`、`OpTranspose`、`OpPermute`、`OpSqueeze`、`OpUnsqueeze`、`OpZeros`、`OpOnes`、`OpFull`、`OpArange`、`OpZerosLike`、`OpOnesLike` |
| 注意力 / 张量缩并 | 2 | `OpSdpa`、`OpEinsum` |
| 有状态 RNG（已提升） | 3 | `OpRandn`、`OpRandnLike`、`OpRand` |
| 原地修改（已净化） | 8 | `InPlaceAdd`、`InPlaceSub`、`InPlaceMul`、`InPlaceRelu`、`InPlaceSilu`、`InPlaceGelu`、`InPlaceTanh`、`InPlaceSigmoid` |
| **总计** | **58** | `ALL_CANONICAL_REWRITE_OPS`（`synop::<category>::<name>`） |
:::

:::details `synop-translate` 核心符号矩阵
| 符号 | 模块 | 职责 / 保证 |
| :--- | :--- | :--- |
| `FrameworkDialect` | `crates/synop-translate/src/ir.rs` | 环绕中心枢纽的全部 7 种源/目标方言枚举。 |
| `DialectVerifier` | `crates/synop-translate/src/verifier.rs` | 自动将原地操作净化为 SSA、提升 RNG 键并验证 IR 不变量。 |
| `WeightTranslator` | `crates/synop-translate/src/weights.rs` | 构建并执行带溢出检查与有限性守卫的 `WeightRemapPlan`。 |
| `HubOracle` | `crates/synop-translate/src/oracle.rs` | 纯 Rust `f64` 累加基准前向 Oracle 以及 `NormChecker`/`GradientChecker` 认证器。 |
| `EquivalenceVerifier` | `crates/synop-translate/src/oracle.rs` | 逐元素 `(rtol, atol)` 与余弦相似度跨框架检查。 |
| `RewriteRegistry` | `crates/synop-translate/src/rewriter.rs` | 将 58 个 `CanonicalOpKey` 映射到全部 7 种目标方言的 Rust SSOT。 |
| `has_dynamic_control_flow` | `python/synop/translate/source_rewriter.py` | 在规范 IR 与重写路径之间驱动 `mode="auto"` 的 AST 分类器。 |
| `transpile_code` | `python/synop/translate/transpiler.py` | 为两种模式返回 `MigrationReceipt` 的公开门面函数。 |
:::
