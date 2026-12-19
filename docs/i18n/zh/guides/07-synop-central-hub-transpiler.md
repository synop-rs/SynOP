# 07 — SynOP 中心枢纽转译器与精准源码重写器（`synop-translate`）

`synop-translate`（**互操作轴 1**，`#![forbid(unsafe_code)]`，**零外部 crate 依赖**）将 **SynOP 确立为必经中心枢纽**，在 **7 种目标方言**之间实现自动化跨框架代码转换、权重布局转置与数值等价性认证：

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

与脆弱的 $N \times N$ 两两互转不同，**所有源框架都必须经由 SynOP 中心枢纽中转**（`N -> SynOP Hub -> N`），从而统一保障副作用净化、布局代数变换与数值校验。

---

## 1. 中心辐射（Hub-and-Spoke）双模架构

真实世界中的机器学习代码主要分为两类：**静态架构模型**（配置驱动的 LLM/ViT、残差 MLP、标准网络块）与**动态宿主逻辑模型**（`if use_cache:`、`for layer in self.layers:`、KV 缓存切片、MoE 路由、多元组返回值）。

SynOP 通过单一统一接口（`mode="auto" | "canonical" | "rewrite"`）同时处理**两类场景**：

```mermaid
flowchart TD
    SRC["源码输入<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>或 HuggingFace config.json"] --> DET{"mode='auto'<br/>包含动态控制流？"}

    DET -->|"否（静态模型 / HF 配置）"| CAN["规范模式 (Canonical Mode)<br/>AST 导入 / HF 导入 -> SynopCanonicalModel IR"]
    CAN --> VER["DialectVerifier<br/>原地修改 -> SSA<br/>有状态 RNG -> PhiloxRng<br/>MaskSafe 与超参数审计"]
    VER --> ORA["HubOracle + synop-inspect<br/>PhiloxRng 权重 + f64 黄金参考<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>QKV 拆分/融合, RoPE 置换"]
    ORA & WT --> EMI["7 目标 CodeEmitter<br/>(一份规范源码 -> 全部 7 种目标)"]

    DET -->|"是（if / for / while / KV-Cache / ModuleList）"| SRW["精准 AST 源码重写器 (SourceRewriter)<br/>保留宿主控制流与业务逻辑"]
    SRW <-->|"逐符号与关键字参数查询"| REG["Rust Hub RewriteRegistry (SSOT)<br/>58 个 CanonicalOpKeys<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["重写后目标源码 + Unified Diff<br/>+ 权重重映射脚本 + JAX JIT 告警"]
```

---

## 2. 模式 1 — 规范 IR 枢纽与 7 目标编织（`mode="canonical"`）

### Rust 核心组件（`crates/synop-translate/src/`）

| 模块 | 核心职责 |
| :--- | :--- |
| `ir.rs` | `SynopCanonicalModel` 中间表示（`CANONICAL_IR_SCHEMA_VERSION = 1`），涵盖 7 种 `FrameworkDialect`、15 种 `LayerKind`（`Linear`、`Embedding`、`RmsNorm`、`LayerNorm`、`GroupNorm`、`Conv2d`、`MultiHeadAttention`、`MlaAttention`、`SwiGluMlp`、`GeluMlp`、`MoeBlock`、`SsmMamba`、`TransformerBlock`、`Dropout`、`Custom`）、20 种 SSA `GraphOp` 以及零依赖 RFC 8259 JSON 往返序列化。 |
| `verifier.rs` | `DialectVerifier::purify_and_verify` — 自动将 `InPlaceFlagged`（`+=`、`relu_` 等）净化为纯 SSA 形式，将空 `RandomNormal` 密钥自动提升为 `synop_philox_key_*`，校验无环 SSA 定义先于使用（def-before-use），审核超参数与 `tied_to` 共享权重别名，追踪 `MaskSafe` 传播，并对任何 `Custom` 算子输出显式 `Warn` 告警及 `coverage_pct` 覆盖率。 |
| `hf_ingest.rs` | 解析 **11 大 HuggingFace `config.json` 家族**（`llama`、`qwen2`/`qwen3`、`mistral`、`gemma`/`gemma2`/`gemma3`、`deepseek_v2`/`deepseek_v3` MLA+MoE、`mixtral`、`mamba`/`mamba2`、`gpt2`/`gpt_neox`、`vit`/`dinov2`/`siglip`、`whisper`、`dit`/`flux`）。 |
| `weights.rs` | `WeightTranslator` — 执行经过校验的精确张量布局变换（`OutIn <-> InOut`、`OIHW <-> HWIO`、`SplitFusedQkv` / `FuseQkv`、`RopeInterleavedToHalf` / `RopeHalfToInterleaved`、`TiedAlias`），支持导出 JSON 计划并生成独立可执行的 NumPy/Safetensors 权重重映射脚本。 |
| `oracle.rs` | `HubOracle` — 确定性 `PhiloxRng` 权重初始化、纯 Rust `f64` 累加的规范前向黄金参考、`verify_numerical_equivalence`，以及依托 `synop-inspect::NormChecker` + `GradientChecker` 的多批次 `certify_model_hub` 认证。 |
| `emitter.rs` | `CodeEmitter` — 将一份通过验证的 `SynopCanonicalModel` 同步投影为全部 **7 种目标代码**（`synop_rust`、`synop_python`、`pytorch`、`huggingface` 及配套 `config.json`、`jax_flax_linen`、`jax_flax_nnx`、`jax_pure`），严格保持跨框架数学一致性（包括 PyTorch `F.gelu(..., approximate="tanh")` 与 JAX/SynOP 对齐）。 |

### 示例：单源编织至全部 7 种目标并执行实时认证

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

## 3. 模式 2 — 混合精准源码重写器（`mode="rewrite"` / `"auto"`）

当模型包含动态宿主控制流（`if`、`for`、`while`、`ModuleList`、KV 缓存切片、MoE 路由、字典/元组返回）时，`has_dynamic_control_flow(source)` 会返回 `True`，`mode="auto"` 将自动切换至**精准 AST 源码重写器**（`python/synop/translate/source_rewriter.py`）：

- **Rust SSOT 规则引擎（`crates/synop-translate/src/rewriter.rs`）**：每一个网络层、算子、方法调用与关键字参数均通过 **58 个 `CanonicalOpKey`** 经由枢纽转译（`N -> SynOP Canonical -> N`）。
  - `torch.cat([h, x], dim=-1)` → `synop::op::concat` → JAX `jnp.concatenate([h, x], axis=-1)` / SynOP Python `sc.cat_dim([h, x], dim=-1)`
  - `h.mean(dim=-1, keepdim=True)` → `synop::op::mean` → JAX `jnp.mean(h, axis=-1, keepdims=True)` / SynOP Python `sc.mean_dim(h, dim=-1, keepdim=True)`
  - `nn.Linear(in, out, bias=True)` → `synop::layer::linear` → Flax Linen `nn.Dense(out, use_bias=True)` / Flax NNX `nnx.Linear(in, out, use_bias=True, rngs=rngs)` / SynOP Python `snn.Linear(in, out, bias=True)`
- **循环内部的原地操作与 RNG 净化**：
  - `for`/`if` 代码块内的 `h += delta` 与 `delta.relu_()` 会就地净化为纯 SSA 表达（`h = h + delta`、`delta = jnn.relu(delta)`）。
  - 动态分支内的有状态 `torch.randn_like(h)` 会自动提升为 `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)`（自动向方法签名注入 `rng_key=None`），或转换为 SynOP `sc.randn_like(..., seed=...)`。
- **JAX JIT 安全告警**：对于 `if h.sum() > 0:` 等数据依赖条件分支，工具会保留原逻辑并显式标注 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]`。
- **完整审计追踪**：返回 `receipt.diff`（统一补丁）、`receipt.rewrite_log`、`receipt.warnings` 以及 Rust 生成的 `weight_remap_script`。

### 示例：重写动态 KV-Cache / 循环模型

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

## 4. 真实范围与验证边界

- **跨全部 6 种语言的端到端实测验证**：
  - **Rust**：`synop-translate` **44 / 44 PASS**（`RUSTFLAGS="-D warnings"`，`#![forbid(unsafe_code)]`）+ `synop-ffi` **5 / 5 PASS**（20 个 C99 符号 + `synop_string_free`，2 个定长布局 POD `48B`/`32B`）。
  - **Python**：零依赖 `.venv` **102 / 102 PASS** + 实时 `torch 2.10.0` + `transformers 4.57.6` + SynOP Rust 内核端到端执行 **17 / 17 PASS**（`max_abs_err < 1e-5`，`cosine_similarity > 0.999999`），同时覆盖静态规范模型与多分支动态 `if`/`for`/`ModuleList` 模型。
  - **TypeScript（`@synop-rs/synop`，Node-API v9）**：Node 20 测试 **80 / 80 PASS**（22 个 N-API 转译算子，严格 `tsc --noEmit` 通过）。
  - **C99 & C++20（`-fno-exceptions -fno-rtti`）**：CTest **14 / 14 PASS**（含严格 C99 `-pedantic`、`synop_translate_test` 与 `synop_translate_no_except_test`）。
  - **C# / Unity（`netstandard2.1` + `net8.0`）**：xUnit **43 / 43 PASS**（启用 `TreatWarningsAsErrors`，`Unsafe.SizeOf` 验证 `48B`/`32B`）。
  - **Java 23 Panama FFM + Kotlin Multiplatform**：Gradle JUnit 5 **187 / 187 PASS**（`javac -Xlint:all -Werror`、`kotlinc allWarningsAsErrors = true`、`androidMain` `kotlinc -Werror` 全部通过）。
- **语法与代数已验证（运行时按需安装）**：
  - 生成的 `jax_flax_linen`、`jax_flax_nnx` 与 `jax_pure` 目标代码均已通过 `ast.parse` + `compile` 校验以及精确的 Rust 权重转置数学验证（`OutIn <-> InOut`、`OIHW <-> HWIO`、QKV、RoPE）；若需执行完整的 JAX 运行时测试，请在 Python 环境中自行安装 `jax` 与 `flax`。
- **动态 Python → Rust（`synop_rust`）**：
  - 静态模型会生成完整可编译的 Rust 结构体与前向函数。包含动态控制流的 Python 代码在重写至 `synop_rust` 时，会生成结构化的 `struct` 与 `if`/`for` 代码骨架，并在需要静态 Rust 类型标注的 Python 表达式处标记显式 `// TODO(synop-hub)` 注释。
