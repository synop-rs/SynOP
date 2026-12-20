# 07 — SynOP Central Hub 转译器与源码精准重写器（`synop-translate`）

:::tldr
- **目标** | 通过单一纯 Rust 枢纽，在 7 种方言（`synop_rust`、`synop_python`、`pytorch`、`huggingface`、`jax_flax_linen`、`jax_flax_nnx`、`jax_pure`）间转换模型、权重与动态 Python 代码。
- **路径** | 选择模式（`auto` / `canonical` / `rewrite`）-> 导入与净化（7 遍 Pass）-> 权重重映射 -> `HubOracle` / 实机运行时认证 -> 输出 1 个或全部 7 个目标。
- **保证** | `#![forbid(unsafe_code)]`、零外部 Crate、生产路径零 `.unwrap()`，实机 PyTorch/HF 等价门禁满足 `max_abs_err < 1e-5` 且 `cosine_similarity > 0.999999`。
:::

## 1. 中心辐射架构与模式选择

`synop-translate`（**互操作轴 1**）用围绕单一 Rust 唯一事实来源（SSOT）的 $2N = 14$ 条辐射路径，取代 $N = 7$ 种方言间的 $N(N - 1) = 42$ 条两两桥接。

:::compare
@col bad 两两网状桥接（$N \times N = 42$ 个转译器）
- **二次方漂移**：在 `PyTorch -> Flax Linen` 中修复 RoPE 排列或 GELU 近似后，`HF -> Flax NNX` 与 `PyTorch -> Pure JAX` 仍会失步。
- **重复安全检查**：原地 SSA 净化、RNG 提升、`MaskSafe` 污点与 Conv2d 布局规则在各条边之间逐渐分叉。
- **缺少共享基准**：若两个框架存在相同缺陷，缺乏规范参考基准便难以察觉。

@col good SynOP 中心辐射架构（$2N = 14$ 条辐射）
- **单次验证流水线**：`DialectVerifier`、`WeightTranslator` 与 `HubOracle` 全部在纯 Rust 中执行一次。
- **精确布局代数**：所有参数在投影至目标方言前先归一化为规范 `OutIn` / `Oihw` / 非融合 QKV。
- **可审计交付物**：每次转换均输出目标代码、`MigrationReceipt` 与独立 safetensors 重映射脚本。
:::

`transpile_code(..., mode="auto")` 通过 `has_dynamic_control_flow(source)` 检测输入，将静态图路由至 **Canonical IR Hub**，将动态 Python 控制流（`if`、`for`、`while`、KV-cache、`nn.ModuleList`）路由至 **Surgical AST SourceRewriter**。

```mermaid
flowchart TD
    SRC["源码输入<br/>PyTorch / HF / Flax / SynOP"]:::copper --> DET{"mode='auto'<br/>含动态控制流？"}

    subgraph CAN_LANE["模式 1：Canonical IR Hub"]
        CAN["Canonical IR 导入<br/>AST / HF -&gt; SynopCanonicalModel"]
        VER["DialectVerifier + WeightTranslator<br/>7 遍 SSA Pass · 布局代数"]
        ORA["HubOracle + 7 目标生成<br/>f64 基准 · 全部 7 方言"]
    end

    subgraph SRW_LANE["模式 2：Surgical AST 重写器"]
        SRW["Surgical SourceRewriter<br/>保留 if / for / KV-Cache"]
        REG["58 算子 RewriteRegistry (SSOT)<br/>N -&gt; CanonicalOpKey -&gt; N"]
        DIFF["重写源码 + Diff<br/>JIT 告警 + 权重脚本"]
    end

    REC["MigrationReceipt<br/>代码 · 权重方案 · 审计日志"]:::safe

    DET -->|"静态图 / HF 配置"| CAN
    CAN --> VER
    VER --> ORA
    ORA --> REC

    DET -->|"动态宿主逻辑"| SRW
    SRW <-->|"符号与参数查询"| REG
    REG --> DIFF
    DIFF --> REC
```

:::compare
@col a 模式 1：Canonical IR Hub
- 将静态 Python AST、HuggingFace `config.json` 或规范 IR JSON 解析为 `SynopCanonicalModel`（`schema_version = 1`）。
- 运行全部 7 遍 `DialectVerifier` Pass、`PhiloxRng` + `f64` `HubOracle` 认证，以及 1 对 7 目标编织（`weave_all_targets`）。
- 为全部 7 个目标输出完整可编译代码，并在 `target="huggingface"` 时附带 `extra_files["config.json"]`。

@col b 模式 2：Surgical AST 重写器
- 原样保留宿主 `if use_cache:`、`for layer in self.layers:`、`while`、MoE 路由及元组/字典返回。
- 对每个层、张量算子、方法与关键字参数（`dim<->axis`、`bias<->use_bias`、`eps<->epsilon`）查询 Rust 58 算子 `RewriteRegistry`（`N -> CanonicalOpKey -> N`）。
- 输出重写源码、统一 `diff`、`rewrite_log`、JAX JIT 数据依赖分支告警与权重重映射脚本。
:::

:::cards
@card [DEFAULT] `mode="auto"`
调用 `has_dynamic_control_flow(source)`，静态模型 / HF 配置自动选用 `canonical`，动态 Python 控制流自动选用 `rewrite`。

@card [STATIC / CERTIFY] `mode="canonical"`
强制生成 `SynopCanonicalModel` IR、7 目标编织、`HubOracle` `f64` 认证以及实机 PyTorch / HuggingFace 等价检验。

@card [DYNAMIC AST] `mode="rewrite"`
保留宿主 Python 控制流，同时将原地别名修改（`+=`、`relu_`）净化为 SSA，并将有状态 RNG 提升为 `jax.random.split` 或确定性 `sc.randn_like`。
:::

---

## 2. 规范认证时序

每次模式 1 迁移均沿确定性流水线从源码导入流向纯 Rust 认证与目标生成。

```mermaid
sequenceDiagram
    autonumber
    participant Source as 源码 / HF 配置
    participant Ingest as 导入器
    participant Verifier as DialectVerifier
    participant Oracle as HubOracle
    participant Weights as WeightTranslator
    participant Emitter as CodeEmitter

    Source->>Ingest: Python AST 或 config.json
    Ingest->>Verifier: SynopCanonicalModel IR
    Verifier->>Verifier: 7 遍 Pass (SSA、Philox、MaskSafe)
    Verifier->>Oracle: 经验证 IR + InspectReport
    Oracle->>Oracle: PhiloxRng + f64 基准 + Norm/Grad
    Verifier->>Weights: 规范 ParamSpecs (OutIn / OIHW)
    Weights->>Emitter: WeightRemapPlan + safetensors 脚本
    Oracle-->>Emitter: HubCertificationReport
    Emitter-->>Source: 目标代码 (1 或 7 个) + MigrationReceipt
```

:::steps
#### 1. 导入源码或 HF 配置
将 Python AST（`transpile_code`）、HuggingFace `config.json`（`ingest_hf_config_json`，支持 11 大家族 / 20 种 `model_type` 及嵌套 `text_config` / `vision_config`）或既有 IR JSON（`SynopCanonicalModel::from_json`）统一解析为单一规范计算图。

#### 2. 净化与验证（7 遍确定性 Pass）
`DialectVerifier::purify_and_verify(&mut model)` 生成由 `synop-inspect::InspectReport` 支撑的 `VerificationReport`：
1. **`inplace_to_ssa`**：将 `+=`/`add_`、`-=`/`sub_`、`*=`/`mul_`、`relu_`、`silu_`、`gelu_`、`tanh_`、`sigmoid_` 重写为纯 SSA 节点；未知原地操作触发 `SeverityLevel::Critical`（`inplace_unpurifiable`）并阻断输出。
2. **`stateful_rng_to_philox`**：将空 `prng_key` 的 `GraphOp::RandomNormal` 节点提升为确定性 `synop_philox_key_{idx}` 流。
3. **无环 SSA 先定义后使用**：校验层/节点/输入 ID 唯一性、拓扑顺序与 `CallLayer` 目标合法性。
4. **超参数不变量**：拒绝 `dim == 0`、非有限/非正 `eps`、`num_heads % num_kv_heads != 0`、dropout `p < 0` 或 `p >= 1` 以及非有限 `Scale::factor`。
5. **`MaskSafe` 污点传播**：追踪来自 `GraphOp::CausalMask` 的 `-inf`，并强制 Softmax 净化（`MaskSafe -> Finite`）。
6. **参数合成与 `tied_to` 审计**：合成规范 `ParamSpec`，并校验每个 `tied_to` 别名均存在于 `model.params`。
7. **诚实记录 `Custom` 算子**：对 `LayerKind::Custom` / `GraphOp::CustomOp` 发出 `SeverityLevel::Warn`，并计算 `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`。

#### 3. 跨布局重映射权重
`WeightTranslator` 将规范 `ParamSpec`（`OutIn`、`Oihw`、非融合 Q/K/V）编译为 JSON `WeightRemapPlan`，并内嵌由 `_check_finite(...)` 防护 `NaN`/`Inf` 的独立 Python 3 safetensors 重映射脚本（`receipt.weight_remap_script`）。

```bash
python -c '
from synop import translate as st
receipt = st.transpile_hf_config(open("config.json").read(), target="jax_flax_nnx")
open("remap_to_flax.py", "w").write(receipt.weight_remap_script)
'
python remap_to_flax.py model_pytorch.safetensors model_flax_nnx.safetensors
```

#### 4. 认证数值等价性
`HubOracle::certify_model_hub` 通过 `PhiloxRng` 初始化参数（`init_deterministic_params`），跨 `batch_dims=(1, 2, 4)` 执行 `f64` 累加参考计算（`execute_canonical_f32`），并运行 `NormChecker` + `GradientChecker`（最多 64 个有限差分坐标）。开启 `verify_live_torch=True` 或调用 `verify_huggingface_live` 时，将实机编译并执行生成的模型与 Rust 基准比对。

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

> **GELU 一致性守卫**：PyTorch 默认 `F.gelu(x)` 使用精确 $\operatorname{erf}(x/\sqrt{2})$，而 JAX（`approximate=True`）与 SynOP 使用 tanh 近似——在 $x \approx \pm 0.8$ 附近每层相差约 `2.1e-4`，24 层累积后会超过 `1e-3`。`CodeEmitter` 与 `RewriteRegistry` 均显式输出 `F.gelu(x, approximate="tanh")` 与 `jax.nn.gelu(x, approximate=True)`。

$$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$

#### 5. 生成 1 个或全部 7 个目标（或执行源码精准重写）
一次性将静态模型或 HF `config.json` 编织为全部 7 个目标，或精准重写动态 PyTorch 代码并保留原有 `if`/`for`/`ModuleList` 逻辑。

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

### 源码精准重写器安全守卫（模式 2）

:::compare
@col bad PyTorch 原地别名缺陷
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta.relu_()
    h += delta  # Mutates caller's `x` in place!
```
会原地覆盖残差输入或缓存的 KV 张量，破坏自动微分且在 JAX 中非法。

@col good 净化后的 SSA（保留循环）
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta = jnn.relu(delta)
    h = h + delta
```
原样保留 `for` 循环，同时确保 `x` 不可变且满足 JAX 纯函数约束。
:::

- **有状态 RNG 提升**：将 `torch.randn_like(h)` 重写为 `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)` 并在方法签名中注入 `rng_key=None`（面向 `synop_python` 时生成确定性 `sc.randn_like(h, seed=...)`）。
- **JAX JIT 分支告警**：数据依赖条件（`if h.sum() > 0:`、`mean`、`any`、`all`、`item`、`norm`）保持原样，但附带行内 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` 注释并记入 `receipt.warnings`。
- **动态 Python -> `synop_rust`**：输出结构化 Rust `struct` 与 `if`/`for` 骨架，并在动态 Python 表达式需要静态 Rust 类型处显式标注 `// TODO(synop-hub)`。

---

## 3. 在全部 6 种语言中调用中心枢纽

`synop-translate` 经 `crates/synop-ffi` 导出 **20 个纯 C99 符号** + **2 个定长 POD**（`SynopEquivalenceReport` `48B`、`SynopHubCertSummary` `32B`），并经 `crates/synop-node` 导出 **22 个 N-API 算子**。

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

## 4. 深度参考

:::details SynopCanonicalModel IR Schema 与示例 JSON
`SynopCanonicalModel`（`crates/synop-translate/src/ir.rs`，`CANONICAL_IR_SCHEMA_VERSION = 1`）零依赖地经 `to_json()` / `from_json()` 往返严格 RFC 8259 JSON。

- **方言与类型化端口**：`FrameworkDialect`（`SynopRust`、`SynopPython`、`PyTorch`、`HuggingFace`、`JaxFlaxLinen`、`JaxFlaxNnx`、`JaxPure`）、`architecture_family`、`metadata` 与 `TensorPort { name, shape, dtype }`（`F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`）。
- **15 种 `LayerKind`**：`Linear`、`Embedding`、`Conv2d`、`Dropout`、`RmsNorm`、`LayerNorm`、`GroupNorm`、`MultiHeadAttention`、`MlaAttention`、`SsmMamba`、`SwiGluMlp`、`GeluMlp`、`MoeBlock`、`TransformerBlock`、`Custom { op_name, attrs }`。
- **20 种纯 SSA `GraphOp`**：`CallLayer`、`Add`、`Sub`、`Mul`、`MatMul`、`Scale`、`Silu`、`Gelu`、`Relu`、`Tanh`、`Sigmoid`、`Softmax`、`LogSoftmax`、`Reshape`、`Transpose`、`CausalMask`、`ResidualAdd`、`RandomNormal`、`InPlaceFlagged`、`CustomOp`。
- **参数与审计轨迹**：`params: Vec<ParamSpec>`（规范 `OutIn`、`Oihw`、非融合 Q/K/V、`ParamRole`: `Weight | Bias | Buffer | TiedAlias`、`tied_to: Option<String>`）及 `rewrites: Vec<RewriteRecord>`（`kind`、`location`、`detail`）。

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

:::details 11 个 HuggingFace 家族（20 种 model_type）
`ingest_hf_config_json(config_json, model_name_override)`（`crates/synop-translate/src/hf_ingest.rs`）用纯 Rust 解析 JSON（零 `serde_json`），支持读取嵌套 `text_config`（Gemma）与 `vision_config`（ViT/DINOv2/SigLIP），最多展开 `DEFAULT_MAX_EXPANDED_LAYERS = 64` 块。导出至 `target="huggingface"` 时同时生成 `PretrainedConfig` + `PreTrainedModel`（`receipt.code`）及供 `AutoConfig.from_pretrained(...)` 使用的 `receipt.extra_files["config.json"]`。

| # | 家族 | `model_type` 字符串 | `SynopCanonicalModel` 展开规范层 |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$（`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`）+ 末尾 `RmsNorm` + `Linear`（`lm_head`，可选 `tied_to`） |
| 2 | **Qwen** | `qwen2`、`qwen3` | `Embedding` + $L \times$（`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + QKV bias / QK-norm 元数据] + `RmsNorm` + `SwiGluMlp`）+ 末尾 `RmsNorm` + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$（`RmsNorm` + `MultiHeadAttention` [GQA + 滑动窗口元数据 + RoPE] + `RmsNorm` + `SwiGluMlp`）+ 末尾 `RmsNorm` + `lm_head` |
| 4 | **Gemma** | `gemma`、`gemma2`、`gemma3` | `Embedding`（读取嵌套 `text_config`）+ $L \times$（`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`）+ 末尾 `RmsNorm` + 绑定 `lm_head` |
| 5 | **DeepSeek** | `deepseek_v2`、`deepseek_v3` | `Embedding` + $L \times$（`RmsNorm` + `MlaAttention` [KV/Q LoRA 秩 + RoPE 头维] + `RmsNorm` + 稠密 `SwiGluMlp` 或稀疏 `MoeBlock`）+ `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$（`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]）+ `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`、`mamba2` | `Embedding` + $L \times$（`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]）+ 末尾 `RmsNorm` + `lm_head` |
| 8 | **GPT** | `gpt2`、`gpt_neox` | `Embedding` + $L \times$（`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`）+ 末尾 `LayerNorm` + `lm_head` |
| 9 | **Vision Transformer** | `vit`、`dinov2`、`siglip` | `Conv2d` patch embedding（读取嵌套 `vision_config`）+ $L \times$（`LayerNorm` + `MultiHeadAttention` [非因果] + `LayerNorm` + `GeluMlp`）+ 末尾 `LayerNorm` |
| 10 | **Whisper** | `whisper` | 2 层 `Conv2d` 音频特征主干 + $L \times$ 编码器块（`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`）+ 末尾 `LayerNorm` |
| 11 | **Diffusion Transformer** | `dit`、`flux` | Patch/潜空间 `Linear` 投影 + $L \times$（`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [非因果] + `GeluMlp`/`SwiGluMlp`）+ 末尾投影 `Linear` |
:::

:::details WeightTranslator 布局置换与重映射脚本
`WeightTranslator`（`crates/synop-translate/src/weights.rs`）使用溢出检查索引算术生成 JSON `WeightRemapPlan` 与带 `_check_finite(...)` 校验的独立 Python 3（`numpy` + `safetensors.numpy`）重映射脚本。

| `WeightTransform` 变体 | 框架边界 | 精确数学置换 | Rust / Python / C99 内核 |
| :--- | :--- | :--- | :--- |
| `Identity` | 同布局拷贝（`Bias`、`Norm`、`Embedding`） | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ <-> Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$（`W.T`） | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` -> Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)`（$[O, I, k_H, k_W] \to [k_H, k_W, I, O]$） | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` -> PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)`（$[k_H, k_W, I, O] \to [O, I, k_H, k_W]$） | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | 融合 `c_attn` / `qkv_proj` <-> 分离 `q_proj`、`k_proj`、`v_proj` | 沿 `[q_dim + k_dim + v_dim, in_dim]` 按行切分/拼接 | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama 交错 `(re0, im0, ...)` -> HuggingFace 前后半切分 | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace 前后半切分 -> Meta Llama 交错 | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | 绑定 `lm_head.weight` <-> `embed_tokens.weight` | 拷贝规范源张量并校验有限性 | `TiedAlias { source_key }` |
:::

:::details 58 算子 RewriteRegistry 与投影规则
`crates/synop-translate/src/rewriter.rs` 定义横跨 8 大类别的 58 个 `CanonicalOpKey`（供 `python/synop/translate/source_rewriter.py` 查询）：

| 类别 | 数量 | `CanonicalOpKey` 成员 |
| :--- | :-: | :--- |
| **层 / 容器** | 10 | `linear`、`embedding`、`rmsnorm`、`layernorm`、`groupnorm`、`conv2d`、`dropout`、`mha`、`module_list`、`sequential` |
| **激活函数** | 7 | `silu`、`gelu`、`relu`、`tanh`、`sigmoid`、`softmax`、`log_softmax` |
| **算术与逐元素** | 11 | `add`、`sub`、`mul`、`matmul`、`sqrt`、`rsqrt`、`exp`、`log`、`abs`、`where`、`clip` |
| **归约** | 4 | `sum`、`mean`、`max`、`argmax` |
| **形状与构造** | 13 | `concat`、`stack`、`reshape`、`transpose`、`permute`、`squeeze`、`unsqueeze`、`zeros`、`ones`、`full`、`arange`、`zeros_like`、`ones_like` |
| **注意力 / 张量缩并** | 2 | `sdpa`、`einsum` |
| **有状态 RNG** | 3 | `randn`、`randn_like`、`rand` |
| **原地变更** | 8 | `inplace_add`、`inplace_sub`、`inplace_mul`、`inplace_relu`、`inplace_silu`、`inplace_gelu`、`inplace_tanh`、`inplace_sigmoid` |

典型符号与关键字参数投影（`dim<->axis`、`keepdim<->keepdims`、`bias<->use_bias`、`eps<->epsilon`）：

| 源表达式（PyTorch） | SynOP Hub 键 | 投影至 `jax_flax_nnx` | 投影至 `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |
:::

:::details 实机验证矩阵与诚实边界
| 语言 / 目标 | Crate / 测试套件 | 已验证覆盖 |
| :--- | :--- | :--- |
| **Rust 核心** | `crates/synop-translate` | **44 / 44 PASS**（`RUSTFLAGS="-D warnings"`、`#![forbid(unsafe_code)]`、零外部 Crate） |
| **纯 C99 FFI** | `crates/synop-ffi` | **5 / 5 PASS**（20 个 C99 符号 + `synop_string_free`、`48B`/`32B` 静态断言 POD） |
| **Python（零依赖 + 实机 ML）** | `python/synop/translate` | **102 / 102** 零依赖 `.venv` PASS + **17 / 17** 实机 `torch 2.10.0` + `transformers 4.57.6` + 实机 SynOP Rust 内核执行（`max_abs_err < 1e-5`、`cosine_similarity > 0.999999`），覆盖静态与动态 `if`/`for`/`ModuleList` 模型 |
| **TypeScript（Node-API v9）** | `@synop-rs/synop` | **80 / 80** Node 20 测试 PASS（22 个 N-API 转译算子，严格 `tsc --noEmit`） |
| **C99 & C++20** | `cpp/`（CTest） | **14 / 14** CTest PASS（严格 C99 `-pedantic`、`synop_translate_test`、`-fno-exceptions -fno-rtti` 下的 `synop_translate_no_except_test`） |
| **C# / Unity** | `csharp/`（`netstandard2.1` + `net8.0`） | **43 / 43** xUnit PASS（`TreatWarningsAsErrors`、`Unsafe.SizeOf` 校验 `48B`/`32B`） |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle JUnit 5 PASS（`javac -Xlint:all -Werror`、`kotlinc allWarningsAsErrors = true`、`androidMain` `kotlinc -Werror` PASS） |

**诚实边界**：
- **JAX 运行时可选**：生成的 `jax_flax_linen`、`jax_flax_nnx` 与 `jax_pure` 目标已通过 `ast.parse` + `compile` 及 Rust 权重转置测试；实机执行需安装 `jax` 与 `flax`。
- **动态 Python -> `synop_rust`**：静态规范模型生成可直接编译的 Rust 结构体与前向函数；动态重写输出结构化 `struct` + `if`/`for` 骨架并标注 `// TODO(synop-hub)`。
- **绝不静默丢弃**：未知层或算子保留为 `LayerKind::Custom` / `GraphOp::CustomOp`，发出 `SeverityLevel::Warn` 并如实降低 `verification.coverage_pct`。
- **检查 JAX JIT 告警**：用 `@jax.jit` 包装生成代码前，请逐条审阅 `receipt.warnings` 中的 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]`。
:::
