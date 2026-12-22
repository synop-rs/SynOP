# 中心辐射式 IR vs 外科式 AST 重写器

:::tldr
- **解决的问题** | 若要在 PyTorch、HuggingFace、JAX（Flax Linen/NNX/Pure）、SynOP 等 $N = 7$ 种方言之间直接构建一对一转换，需要维护 $N(N-1) = 42$ 座桥接器；此外，把混有 KV 缓存分支、MoE 路由和 `for`/`while` 循环的动态代码强行拍平为静态图，会直接丢失原有控制流。
- **统一设计** | `synop-translate` 让所有转换都穿过中心枢纽（`2N = 14` 条辐条），由 `transpile_code(mode="auto")` 自动分流：静态 DAG 进入**规范 IR 路径（`SynopCanonicalModel` + `DialectVerifier` + `WeightTranslator` + `HubOracle`）**，动态控制流进入**外科式 `SourceRewriter`（`RewriteRegistry`，共 58 种 `CanonicalOpKey`）**。
- **运行时与语言支持** | `synop-translate` 全局启用 `#![forbid(unsafe_code)]`，支持 20 个 HuggingFace 模型家族（`HfIngest`），内置纯 Rust `f64` 累加预言机认证，并在 **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6 种开发语言间对等支持。
:::

---

## 1. 预备核心术语

- **中心辐射式（Hub-and-Spoke）转换**：不在框架 $A \to B$ 之间直接连线，而是先将所有输入方言提升到**统一的中立中间表示（Hub：`SynopCanonicalModel`）**，再下沉到目标方言。每新增一种方言，只需增加 **2 条辐条（1 入 + 1 出）**，而非成倍膨胀的桥接器。
- **方言（`FrameworkDialect`）**：表达同一深度学习模型的不同框架语法与约定体系。SynOP 将 `SynopRust`、`SynopPython`、`PyTorch`、`HuggingFace`、`JaxFlaxLinen`、`JaxFlaxNnx`、`JaxPure` 共 7 种作为一等方言处理。
- **原地变异净化（In-Place Purification）**：类似 PyTorch 的 `x.add_(y)` 或 `relu_(x)` 等直接覆写原张量内存的算子，在函数式框架（JAX）与 SSA 图中会破坏反向传播。`DialectVerifier` 会将其自动改写为返回新值的纯 SSA 算子（`purified`）。
- **RNG 状态提升（Stateful RNG Lifting）**：将 PyTorch 隐式的全局随机状态（`torch.randn`）提升为 JAX/SynOP 显式传递随机密钥（`PhiloxRng` / `PRNGKey`）的约定，以维持确定性可复现性。
- **外科式 AST 重写器（Surgical AST Rewriter）**：不把整段代码拍平成静态图后重新生成，而是完整保留原始抽象语法树（AST）中的 `if`/`for`/`while`/辅助方法/返回元组结构，**仅对框架符号与参数约定做局部替换**。

---

## 2. 常见问题与 SynOP 的解决思路

跨框架迁移模型最容易在 3 个方面失控：

1. **$O(N^2)$ 桥接维护爆炸**：在 7 种方言间两两直连会产生 42 个转换器，权重转置（`OIHW ↔ HWIO`）、`fused QKV` 拆分、`RoPE` 交错/半切布局转换规则会在各处重复维护。
2. **动态控制流丢失**：若把包含 KV 缓存分支、MoE 路由、`ModuleList` 循环及 `tuple`/`dict` 多返回值的真实模型源码强行追踪为纯静态 DAG，分支逻辑会直接蒸发。
3. **缺少数值一致性验证**：即便代码语法看似正确，只要权重转置、原地算子或 RNG 规则错了一处，输出就会静默偏离。

SynOP 通过 `synop-translate` 的**双路径 + 中心预言机认证**解决上述问题：
- **静态模型 / HuggingFace 配置**：先提升至 `SynopCanonicalModel` 中心枢纽，在单一管线中依次通过 `DialectVerifier`（原地净化与 RNG 提升）→ `WeightTranslator`（`WeightRemapPlan`：`OIHW↔HWIO`、`fused QKV` 拆分/合并、`RoPE` 布局转换）→ `HubOracle`（基于 `f64` 累加的 `PhiloxRng` 黄金基准验证）。
- **动态控制流模型**：当 `has_dynamic_control_flow()` 检测到分支、循环、推导式、`ModuleList` 或多返回值时，自动交由 `SourceRewriter`，在保留原始结构的前提下依据 Rust `RewriteRegistry`（58 个 `CanonicalOpKey` 单一真实来源）局部替换符号。

---

## 3. 核心架构

:::cards
- **7 种 `FrameworkDialect`（`ir.rs`）** | 整合 `SynopRust`、`SynopPython`、`PyTorch`、`HuggingFace`、`JaxFlaxLinen`、`JaxFlaxNnx`、`JaxPure` 以及支持 20 个 HF 模型家族 `config.json` 摄入的 `HfIngest`
- **静态中心管线（`verifier.rs`, `weights.rs`, `oracle.rs`）** | `DialectVerifier::purify_and_verify`、`WeightTranslator::build_remap_plan`（转置·QKV 拆分·RoPE 转换）、`HubOracle::certify_model_hub`（纯 Rust `f64` 累加 + `NormChecker`/`GradientChecker`）
- **外科式 `SourceRewriter`（`rewriter.rs`）** | 原样保留 `if`/`elif`/`else`/`for`/`while`/`ModuleList`/多返回值，仅按 58 个 `CanonicalOpKey` SSOT 替换框架符号与关键字参数（`KwargProjection`）
- **`SynopTranslationHub::weave_all`** | 从单个规范模型或 HF 配置一次性生成多种目标方言代码、权重重映射脚本（`to_python_script`）与验证凭证（`HubTranslationReceipt`）
:::

```mermaid
flowchart TD
    IN_PT["PyTorch / HuggingFace (20 种 config)"]:::copper
    IN_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
    IN_SY["SynOP Python / SynOP Rust"]:::copper
    MODE["mode=auto: has_dynamic_control_flow()"]:::teal
    IR["静态枢纽: SynopCanonicalModel"]:::teal
    VER["DialectVerifier: 原地净化 + RNG 提升"]:::teal
    WT["WeightTranslator: OIHW/QKV/RoPE 重映射"]:::teal
    ORA["HubOracle: f64 黄金预言机认证"]:::teal
    RW["SourceRewriter + RewriteRegistry (58 种 SSOT)"]:::copper
    OUT["7 种目标方言代码 + WeightRemapPlan"]:::slate

    IN_PT --> MODE
    IN_JX --> MODE
    IN_SY --> MODE
    MODE --> IR
    MODE --> RW
    IR --> VER
    VER --> WT
    WT --> ORA
    ORA --> OUT
    RW --> OUT
```

---

## 4. 与传统方案的差异

:::compare
- **一对一直连桥接 `N(N-1)` / 强行拍平** | 连接 `7` 种方言需维护 `42` 个转换器，每加一种方言就要多写 `14` 座桥。强行将动态分支和循环拍平为静态图会导致辅助方法与控制流丢失。
- **SynOP 中心枢纽 `2N` 辐条 + `mode="auto"`** | 仅需维护 `14` 条辐条（`7` 入 + `7` 出）。静态 DAG 经规范 IR 与 `HubOracle` 数值认证，动态控制流则由 `SourceRewriter` 完整保留原始 AST 结构。
:::

---

## 5. 执行流程与 6 种开发语言映射

:::steps
1. **自动模式判定**：`transpile_code(source, target, mode="auto")` 解析 `ast.parse(source)` 后，由 `has_dynamic_control_flow()` 检测是否存在 `If`/`For`/`While`/`IfExp`/`Try`/`ModuleList`/推导式/多返回值。
2. **静态路径（`canonical`）**：无动态控制流时，转换为 `SynopCanonicalModel`，依次执行 `DialectVerifier::purify_and_verify()` → `WeightTranslator::build_remap_plan()` → 可选的 `HubOracle::certify_model_hub()`，最后由 `CodeEmitter` 输出目标方言。
3. **动态路径（`rewrite`）**：检测到动态控制流时，`SourceRewriter` 向 Rust `RewriteRegistry` 查询 58 种 `CanonicalOpKey` 规则与参数映射，仅替换原 AST 中的调用与原地方法，并生成统一 `diff` 与 `rewrite_log`。
4. **返回凭证**：两条路径均返回 `MigrationReceipt`，其中包含目标代码、`syntax_valid`、`weight_plan_json`、`weight_remap_script`、告警列表及验证指标。
5. **6 种开发语言对等调用**：`SynopTranslationHub`、`HfIngest`、`RewriteRegistry`、`WeightTranslator`、`HubOracle` 均通过 C99 ABI（`synop_c_translate.h`）向 **Rust · Python（`synop.translate`） · TypeScript（`synop-node`） · C99/C++20（`synop/translate.hpp`） · C#/Unity（`SynOP.Translate`） · Java 23（`rs.synop.translate`）** 开放调用。
:::

```mermaid
sequenceDiagram
    autonumber
    participant User as 调用方
    participant Facade as transpile_code(mode=auto)
    participant AST as has_dynamic_control_flow
    participant Hub as Rust 枢纽 (synop-translate)
    participant RW as SourceRewriter

    User->>Facade: transpile_code(source, target, mode=auto)
    Facade->>AST: ast.parse(source)
    alt 静态 DAG
        AST-->>Facade: False (canonical)
        Facade->>Hub: ingest -> purify_and_verify -> build_remap_plan
        opt certify_hub
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: 目标代码 + IR JSON + WeightRemapPlan
    else 检测到动态控制流
        AST-->>Facade: True (rewrite)
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: 查询 RewriteRegistry (58 种 CanonicalOpKey)
        Hub-->>RW: TargetRewriteRule + 净化规则
        RW-->>Facade: 重写代码 + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

---

## 6. 当前限制与注意事项

- **AST 重写器的输入语言**：`has_dynamic_control_flow()` 与 `SourceRewriter` 当前仅面向基于 **Python AST** 的源代码。纯 Rust 模型代码统一通过 `SynopCanonicalModel` 规范 IR 路径（`emitter.rs`）输入与输出。
- **未注册自定义算子的处理**：不在 `RewriteRegistry` 58 个 `CanonicalOpKey` 内的自定义 C++/CUDA 扩展算子不会被自动替换，而是保留原始调用并记录到 `MigrationReceipt` 的告警列表中。
- **`HubOracle` 的认证范围**：在规范 IR 路径下可由纯 Rust `f64` 累加的 `EquivalenceVerifier`/`HubOracle` 直接认证数值等价性；而在动态 AST 重写路径下，仍需在转换后实际运行两端框架比对输出。

---

:::details 实现规范（58 种 `CanonicalOpKey` 与 `synop-translate` 核心符号）

| 分类 | 数量 | 主要 `CanonicalOpKey` 条目（`rewriter.rs`） |
| :--- | :---: | :--- |
| 层 / 容器 | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| 激活函数 | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| 算术与逐元素运算 | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| 归约运算 | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| 形状与张量生成 | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| 注意力 / 缩并 | 2 | `OpSdpa`, `OpEinsum` |
| 有状态 RNG（提升） | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| 原地变异（净化） | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **合计** | **58** | `synop::<category>::<name>` SSOT |

| 核心符号 | 模块 | 职责与保证 |
| :--- | :--- | :--- |
| `FrameworkDialect` / `SynopCanonicalModel` | `ir.rs` | 7 种方言及方言中立的规范 IR |
| `HfIngest` | `hf_ingest.rs` | 20 个 HuggingFace 模型家族 `config.json` 摄入器 |
| `DialectVerifier` | `verifier.rs` | 原地 SSA 净化、RNG 密钥提升与 IR 不变量校验 |
| `WeightTranslator` | `weights.rs` | `OIHW↔HWIO`、`fused QKV` 拆分/合并、`RoPE` 布局重映射 |
| `HubOracle` / `EquivalenceVerifier` | `oracle.rs` | 纯 Rust `f64` 累加预言机与 `(rtol, atol)`/余弦相似度校验 |
| `RewriteRegistry` | `rewriter.rs` | 58 种 `CanonicalOpKey` → 7 种方言 `TargetRewriteRule` SSOT |
| `SynopTranslationHub::weave_all` | `lib.rs` | 单一源 → 多方言并发代码生成 |
:::
