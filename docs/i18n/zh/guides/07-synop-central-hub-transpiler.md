# 07 — SynOP 中心枢纽转译器与精准源码重写器（`synop-translate`）

`synop-translate`（**互操作轴 1**，强制 `#![forbid(unsafe_code)]`，**0 个外部 crate 依赖**，生产路径零 `.unwrap()`）使 **SynOP 成为强制中心枢纽**，覆盖 **7 大机器学习方言**，提供自主跨框架代码转换、双向权重布局翻译以及实机数值等价性认证：

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

无论你是将 HuggingFace LLM 的 `config.json` 转换为 JAX Flax NNX、将包含动态 KV 缓存分支的 PyTorch 研究原型移植到 SynOP Rust/Python，还是认证重映射后的权重在不同框架中产出数值一致的激活值，所有产物都流经同一个可审计的 Rust 中心枢纽。

---

## 1. 为什么中心辐射（`N -> SynOP -> N`）完胜两两直连（`N × N`）转译器

朴素的跨框架转换工具会为每对框架编写直接桥接（`PyTorch -> Flax Linen`、`Flax Linen -> PyTorch`、`PyTorch -> Flax NNX`、`HF -> Pure JAX`……）。对于 $N = 7$ 种方言，全连接网状结构需要维护 $N(N - 1) = 42$ 套独立转译器：

- **平方级漂移**：在 `PyTorch -> Flax Linen` 中修复了一个 RoPE 行置换缺陷或 GELU 近似差异后，`HF -> Flax NNX`、`Flax NNX -> PyTorch` 与 `PyTorch -> Pure JAX` 仍会静默失步。
- **重复的安全检查**：原地修改检测、有状态 RNG 提升、因果掩码污点追踪以及 4D Conv2d 布局规则不得不在每对桥接中反复实现且难以保持一致。
- **缺乏共享数值预言机**：没有单一的规范参考实现，每条两两桥接都不得不临时拼凑各自的等价性测试框架——两个框架共有的缺陷根本无从发现。

SynOP 用**中心辐射架构**（围绕单一 Rust 事实来源的 $2N = 14$ 条辐射路径）彻底取代了 $N \times N$ 两两桥接：

1. **接入（Ingest）**：将任意受支持的源（Python AST、HuggingFace `config.json` 或规范 IR JSON）导入中心枢纽。
2. **一次性净化、校验与认证**：在纯 Rust 中一次性完成校验与认证（`DialectVerifier` + `WeightTranslator` + `HubOracle`）。
3. **投影（Project）**：干净地输出至任意一种——或全部 7 种——目标方言，保证精确数学对等，并附带可审计的 `MigrationReceipt` 与独立可运行的 safetensors 权重重映射脚本。

### 双模式中心辐射架构

现实世界的机器学习代码清晰地分为两类：**静态架构模型**（配置驱动的 LLM/ViT、残差 MLP、标准编码器/解码器块）与**动态宿主逻辑模型**（`if use_cache:`、`for layer in self.layers:`、`while`、KV 缓存切片、MoE 路由、多元组/字典返回值）。SynOP 通过单一统一 API（`mode="auto" | "canonical" | "rewrite"`）无缝覆盖两类模型：

```mermaid
flowchart TD
    SRC["源输入<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>或 HuggingFace config.json"] --> DET{"mode='auto'<br/>是否包含动态控制流？"}

    DET -->|"否 (静态模型 / HF 配置)"| CAN["规范模式 (Canonical Mode)<br/>AST 接入 / HF 接入 -> SynopCanonicalModel IR"]
    CAN --> VER["DialectVerifier<br/>原地操作 -> SSA<br/>有状态 RNG -> PhiloxRng<br/>MaskSafe &amp; 超参数审计"]
    VER --> ORA["HubOracle + synop-inspect<br/>PhiloxRng 权重 + f64 黄金预言机<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>QKV 拆分/融合, RoPE 置换"]
    ORA & WT --> EMI["7 目标代码生成器 (CodeEmitter)<br/>(一份规范源 -> 全部 7 大目标)"]

    DET -->|"是 (if / for / while / KV 缓存 / ModuleList)"| SRW["精准 AST 源码重写器 (SourceRewriter)<br/>完整保留宿主控制流与业务逻辑"]
    SRW <-->|"每次符号与关键字参数查询"| REG["Rust 中心枢纽 RewriteRegistry (SSOT)<br/>58 个 CanonicalOpKey<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["重写后目标源码 + 统一 Diff<br/>+ 权重重映射脚本 + JAX JIT 警告"]
```

### 模式选型对照

| 模式 | 选择规则 | 最佳适用场景 | 核心输出 |
| :--- | :--- | :--- | :--- |
| `mode="auto"` *（默认）* | 调用 `has_dynamic_control_flow(source)` | 通用迁移流水线 | 自动选择 `canonical` 或 `rewrite` |
| `mode="canonical"` | 显式静态 IR 转换或任意 HF `config.json` | 7 目标一键编织、`HubOracle` 认证、实机 PyTorch/HF 等价性验证 | 经校验 IR JSON、目标代码、`WeightRemapPlan`、`HubCertificationReport` |
| `mode="rewrite"` | 原样保留宿主 Python 控制流 | KV 缓存解码器、`nn.ModuleList` 循环、MoE 门控、元组/字典返回 | 重写后源码、统一 `diff`、`rewrite_log`、JAX JIT 警告、权重脚本 |

---

## 2. 模式 1 — 深入解析规范 IR 中心枢纽（`mode="canonical"`）

### 步骤 2.1：`SynopCanonicalModel` IR 解剖（`crates/synop-translate/src/ir.rs`）

模式 1 的核心是 `SynopCanonicalModel`（`CANONICAL_IR_SCHEMA_VERSION = 1`），这是一个零外部依赖的纯 Rust 中间表示，支持严格 RFC 8259 JSON 往返序列化（`SynopCanonicalModel::to_json()` / `from_json()`）。

每个规范模型包含五个结构化部分：
- **方言与强类型端口**：`source_dialect`（7 种 `FrameworkDialect` 变体之一：`SynopRust`、`SynopPython`、`PyTorch`、`HuggingFace`、`JaxFlaxLinen`、`JaxFlaxNnx`、`JaxPure`）、`architecture_family`、强类型 `inputs` 与 `outputs`（覆盖 `F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool` 的 `TensorPort { name, shape, dtype }`）以及 `metadata`。
- **15 种高层 `LayerKind`**（`layers: Vec<LayerSpec>`）：
  - 核心投影与嵌入：`Linear`、`Embedding`、`Conv2d`、`Dropout`
  - 归一化：`RmsNorm`、`LayerNorm`、`GroupNorm`
  - 注意力与序列：`MultiHeadAttention`（MHA/GQA/MQA + RoPE）、`MlaAttention`（多头潜变量注意力）、`SsmMamba`
  - 前馈与路由：`SwiGluMlp`、`GeluMlp`、`MoeBlock`、`TransformerBlock`
  - 诚实逃生舱：`Custom { op_name, attrs }`（绝不静默丢弃；始终由 `DialectVerifier` 显式上报）
- **20 种纯 SSA `GraphOp`**（`nodes: Vec<IrNode>`）：
  - `CallLayer`、`Add`、`Sub`、`Mul`、`MatMul`、`Scale`、`Silu`、`Gelu`、`Relu`、`Tanh`、`Sigmoid`、`Softmax`、`LogSoftmax`、`Reshape`、`Transpose`、`CausalMask`、`ResidualAdd`、`RandomNormal`、`InPlaceFlagged`、`CustomOp`。
- **规范参数清单**（`params: Vec<ParamSpec>`）：
  - 每个参数都统一归一化至 SynOP 规范内存布局（线性层权重 `[out, in]` 即 `OutIn`、Conv2d 权重 `[O, I, kH, kW]` 即 `Oihw`、拆分后的独立 Q/K/V），标注 `ParamRole`（`Weight | Bias | Buffer | TiedAlias`）与可选的 `tied_to: Option<String>`。
- **净化审计轨迹**（`rewrites: Vec<RewriteRecord>`）：
  - 完整记录中心枢纽执行的每一条自动净化操作（`kind`、`location`、`detail`）。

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

### 步骤 2.2：`DialectVerifier` — 自动净化与结构审计（`verifier.rs`）

在生成任何目标代码或权重迁移计划之前，`DialectVerifier::purify_and_verify(&mut model)` 会依次执行七趟确定性 Pass，并产出由 `synop-inspect::InspectReport` 支撑的 `VerificationReport`：

1. **原地修改净化（`inplace_to_ssa`）**：从 PyTorch AST 捕获的所有 `GraphOp::InPlaceFlagged` 均会自动重写为纯 SSA 并记录至 `model.rewrites`：
   - `+=` / `add_` → `GraphOp::Add`
   - `-=` / `sub_` → `GraphOp::Sub`
   - `*=` / `mul_` → `GraphOp::Mul`
   - `relu_` → `GraphOp::Relu` · `silu_` → `GraphOp::Silu` · `gelu_` → `GraphOp::Gelu` · `tanh_` → `GraphOp::Tanh` · `sigmoid_` → `GraphOp::Sigmoid`
   - 任何无法安全净化的未知原地操作会触发 `SeverityLevel::Critical`（`inplace_unpurifiable`）并阻断代码生成。
2. **有状态 RNG 提升（`stateful_rng_to_philox`）**：任何 `prng_key` 为空的 `GraphOp::RandomNormal` 都会自动提升为确定性密钥流（`synop_philox_key_{idx}`），确保 JAX 纯函数性与跨框架可复现性。
3. **无环 SSA 先定义后使用（Def-Before-Use）**：验证层/节点/输入 ID 的唯一性、拓扑先定义后使用顺序以及合法的 `CallLayer` 引用。
4. **超参数不变量校验**：拒绝非正维度（`dim == 0`）、非有限或非正 `eps`、不合法的 GQA 整除关系（`num_heads % num_kv_heads != 0`）、越界 dropout 概率（`p < 0` 或 `p >= 1`）以及非有限的 `Scale::factor`。
5. **`MaskSafe` 污点传播**：追踪 `GraphOp::CausalMask` 引入的 `-inf` 因果掩码流经后续节点的路径，并验证 Softmax 净化（`MaskSafe -> Finite`），确保被掩码的 logit 绝不会将 `-inf` 泄漏至下游有限层。
6. **规范参数合成与 `tied_to` 别名审计**：按规范布局补全缺失的 `ParamSpec`，并确认每个 `tied_to` 目标均存在于 `model.params` 中。
7. **诚实的 `Custom` 算子警告与 `coverage_pct`**：每个 `LayerKind::Custom` 或 `GraphOp::CustomOp` 都会发出显式 `SeverityLevel::Warn` 并更新 `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`——绝无静默占位符。

### 步骤 2.3：`HfIngest` — 11 大 HuggingFace 架构家族（20 种 `model_type`）（`hf_ingest.rs`）

`ingest_hf_config_json(config_json, model_name_override)` 在纯 Rust（零 `serde_json`）中直接解析 HuggingFace `config.json` 文件，自动识别嵌套的多模态子配置（Gemma 的 `text_config`、ViT/DINOv2/SigLIP 的 `vision_config`），并干净地展开最多 `DEFAULT_MAX_EXPANDED_LAYERS = 64` 个模块：

| 编号 | 家族 | `model_type` 字符串 | 在 `SynopCanonicalModel` 中展开的规范层 |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$（`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`）+ 末尾 `RmsNorm` + `Linear`（`lm_head`，可选 `tied_to`） |
| 2 | **Qwen** | `qwen2`、`qwen3` | `Embedding` + $L \times$（`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + QKV 偏置 / QK-norm 元数据] + `RmsNorm` + `SwiGluMlp`）+ 末尾 `RmsNorm` + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$（`RmsNorm` + `MultiHeadAttention` [GQA + 滑动窗口元数据 + RoPE] + `RmsNorm` + `SwiGluMlp`）+ 末尾 `RmsNorm` + `lm_head` |
| 4 | **Gemma** | `gemma`、`gemma2`、`gemma3` | `Embedding`（读取嵌套 `text_config`）+ $L \times$（`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`）+ 末尾 `RmsNorm` + 共享 `lm_head` |
| 5 | **DeepSeek** | `deepseek_v2`、`deepseek_v3` | `Embedding` + $L \times$（`RmsNorm` + `MlaAttention` [KV/Q LoRA 秩 + RoPE 头维度] + `RmsNorm` + 稠密 `SwiGluMlp` 或稀疏 `MoeBlock`）+ `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$（`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]）+ `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`、`mamba2` | `Embedding` + $L \times$（`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]）+ 末尾 `RmsNorm` + `lm_head` |
| 8 | **GPT** | `gpt2`、`gpt_neox` | `Embedding` + $L \times$（`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`）+ 末尾 `LayerNorm` + `lm_head` |
| 9 | **Vision Transformer** | `vit`、`dinov2`、`siglip` | `Conv2d` 块嵌入（读取嵌套 `vision_config`）+ $L \times$（`LayerNorm` + `MultiHeadAttention` [非因果] + `LayerNorm` + `GeluMlp`）+ 末尾 `LayerNorm` |
| 10 | **Whisper** | `whisper` | 2 层 `Conv2d` 音频特征主干 + $L \times$ 编码器块（`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`）+ 末尾 `LayerNorm` |
| 11 | **Diffusion Transformer** | `dit`、`flux` | Patch/潜变量 `Linear` 投影 + $L \times$（`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [非因果] + `GeluMlp`/`SwiGluMlp`）+ 末尾 `Linear` 投影 |

当输出目标设为 `target="huggingface"` 时，`CodeEmitter` 会同时生成可直接运行的 `PretrainedConfig` + `PreTrainedModel` Python 模块（`receipt.code`）**以及**可直接供 `AutoConfig.from_pretrained(...)` 加载的配套 `receipt.extra_files["config.json"]`。

### 步骤 2.4：`WeightTranslator` — 精确双向布局代数（`weights.rs`）

由于 `SynopCanonicalModel` 中的所有参数均采用统一规范内存布局（`OutIn`、`Oihw`、拆分 Q/K/V），`WeightTranslator` 可构建可审计的 `WeightRemapPlan`（JSON），并生成一份自带防溢出索引运算的**独立可执行 Python 3 safetensors 权重重映射脚本**：

| `WeightTransform` 变体 | 框架边界 | 精确数学置换 | Rust / Python / C99 内核 |
| :--- | :--- | :--- | :--- |
| `Identity` | 同布局拷贝（`Bias`、`Norm`、`Embedding`） | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ ↔ Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$（`W.T`） | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` → Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)`（$[O, I, k_H, k_W] \to [k_H, k_W, I, O]$） | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` → PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)`（$[k_H, k_W, I, O] \to [O, I, k_H, k_W]$） | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | 融合 `c_attn` / `qkv_proj` ↔ 独立 `q_proj`、`k_proj`、`v_proj` | 沿 `[q_dim + k_dim + v_dim, in_dim]` 按行切片 / 按行拼接 | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama 交错式 `(re₀, im₀, …)` → HuggingFace 对半式 | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace 对半式 → Meta Llama 交错式 | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | 共享 `lm_head.weight` ↔ `embed_tokens.weight` | 拷贝规范源张量并校验有限性 | `TiedAlias { source_key }` |

#### 运行生成的权重重映射脚本

每份 `MigrationReceipt` 都内嵌 `receipt.weight_remap_script`——一个仅依赖 `numpy` 与 `safetensors.numpy` 的独立 Python 3 脚本，内置 `_check_finite(...)` 守卫，在写出目标检查点前自动拦截 `NaN`/`Inf`：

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

### 步骤 2.5：`HubOracle` 与实机等价性认证（`oracle.rs` + `transpiler.py`）

仅仅翻译语法远远不够——少写一个转置或写错一个 `eps` 就会静默破坏模型质量。SynOP 提供两级验证流水线：

1. **纯 Rust `HubOracle`（`certify_hub=True`）**：
   - 通过 `PhiloxRng`（`init_deterministic_params(model, seed)`）确定性地初始化每个规范参数。
   - 在纯 Rust 中使用 **`f64` 累加的点积与归约**（`execute_canonical_f32`）执行规范图，彻底消除灾难性抵消误差。
   - 跨多个批次大小（`batch_dims=(1, 2, 4)`）运行 `certify_model_hub`，调用 `synop-inspect::NormChecker`（检测爆炸/消失的参数或激活范数）与 `synop-inspect::GradientChecker`（最多 64 维坐标的中心有限差分校验）。
2. **实机跨框架执行（`verify_live_torch=True` / `verify_huggingface_live`）**：
   - `verify_pytorch_equivalence` 在内存中即时编译生成的 PyTorch 模块、加载完全一致的 `PhiloxRng` 权重，并在 `batch_dims=(1, 2, 4)` 的确定性探针输入上同时运行真实 PyTorch 模型与 Rust `HubOracle`，严格核验 `max_abs_err`、`max_rel_err`、`cosine_similarity` 与 `non_finite_count`。
   - `verify_huggingface_live` 编译生成的 `PretrainedConfig` + `PreTrainedModel` 代码并运行真实的 `transformers` + `torch` 前向传播，验证 logits 全部有限且输出形状完全匹配。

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

> **真实数值对齐案例剖析 — PyTorch `F.gelu(x)`（精确 `erf`）vs `approximate="tanh"`（JAX & SynOP）**
>
> 每当把包含 GELU 的模型在 PyTorch 与 JAX/Flax 之间转换时，都会遇到一个臭名昭著的静默数值差异：
> - **PyTorch 默认**的 `F.gelu(x)` 通过 $\operatorname{erf}(x / \sqrt{2})$ 计算精确高斯累积分布函数。
> - **JAX 默认**的 `jax.nn.gelu(x)`（`approximate=True`）与 **SynOP** 计算的是 Hendrycks & Gimpel 的 tanh 近似公式：
>   $$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$
>
> 在 $x \approx \pm 0.8$ 附近，这两条曲线**每层**就相差约 `~2.1e-4`——经过 24 层 Transformer 累积后会突破 `1e-3` 并破坏 logit 对齐。SynOP 在中心枢纽彻底消除了这一分歧：`CodeEmitter`（模式 1）与 `RewriteRegistry`（模式 2）均会为 PyTorch 显式生成 `F.gelu(x, approximate="tanh")`，为 JAX/Flax 显式生成 `jax.nn.gelu(x, approximate=True)`，从而稳定达成 `max_abs_err < 1e-5` 与 `cosine_similarity > 0.999999`。

---

## 3. 模式 2 — 深入解析精准源码重写器（`mode="rewrite"` / `"auto"`）

### 为什么不应拍平动态控制流

一旦模型包含真实的推理或训练逻辑，静态图追踪就会力不从心：
- 自回归 KV 缓存分支（`if use_cache:` / `if past_key_value is not None:`）
- `nn.ModuleList` 循环（`for idx, block in enumerate(self.layers):`）
- 动态 `while` 循环、混合专家路由，或返回元组/字典的辅助方法（`return logits, new_cache`）

把这些结构强行拍平成单一静态 DAG，要么丢弃分支，要么把单次追踪路径写死。当 `has_dynamic_control_flow(source)` 检测到上述任意结构时，`mode="auto"` 会自动启用**精准 AST 源码重写器**（`python/synop/translate/source_rewriter.py`）。

### 58 算子 Rust `RewriteRegistry` SSOT（`crates/synop-translate/src/rewriter.rs`）

即使在模式 2 中，**依然严禁任何框架到框架的捷径直连**。每一个 AST 网络层、张量算子、方法调用与关键字参数都必须经由 Rust 的 `RewriteRegistry` 完成 `N -> CanonicalOpKey -> N` 映射：

- **覆盖 8 大类别的 58 个 `CanonicalOpKey`**：
  - **10 个网络层 / 容器**：`linear`、`embedding`、`rmsnorm`、`layernorm`、`groupnorm`、`conv2d`、`dropout`、`mha`、`module_list`、`sequential`
  - **7 个激活函数**：`silu`、`gelu`、`relu`、`tanh`、`sigmoid`、`softmax`、`log_softmax`
  - **11 个算术与逐元素算子**：`add`、`sub`、`mul`、`matmul`、`sqrt`、`rsqrt`、`exp`、`log`、`abs`、`where`、`clip`
  - **4 个归约算子**：`sum`、`mean`、`max`、`argmax`
  - **13 个形状与构造算子**：`concat`、`stack`、`reshape`、`transpose`、`permute`、`squeeze`、`unsqueeze`、`zeros`、`ones`、`full`、`arange`、`zeros_like`、`ones_like`
  - **2 个注意力 / 缩并算子**：`sdpa`、`einsum`
  - **3 个有状态 RNG**：`randn`、`randn_like`、`rand`
  - **8 个原地修改操作**：`inplace_add`、`inplace_sub`、`inplace_mul`、`inplace_relu`、`inplace_silu`、`inplace_gelu`、`inplace_tanh`、`inplace_sigmoid`

#### 中心枢纽符号与关键字参数投影（`dim↔axis`、`keepdim↔keepdims`、`bias↔use_bias`、`eps↔epsilon`）

| 源表达式（PyTorch） | SynOP 枢纽键 | 投影至 `jax_flax_nnx` | 投影至 `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |

> **真实 PyTorch 别名陷阱案例剖析 — 为什么 `h = x; h += delta` 会静默破坏 `x`**
>
> 观察一段 PyTorch 中常见的残差循环写法：
> ```python
> h = x
> for layer in self.layers:
>     delta = layer(h)
>     delta.relu_()
>     h += delta  # <-- BUG: mutates caller's `x` in place through alias `h`!
> ```
> 在 PyTorch 中，`h = x` 只是把第二个变量名绑定到完全相同的底层存储。执行 `h += delta` 会静默覆写 `x`——破坏残差跳跃连接、已缓存的 KV 张量，或者触发 `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`。而在 JAX 中，原地修改更是被彻底禁止。
>
> SynOP 的 `SourceRewriter` 在完整保留 `for` 循环结构的同时，将循环内的两处原地修改精准净化为纯 SSA：
> ```python
> delta = jnn.relu(delta)
> h = h + delta
> ```
> `x` 永远不会被修改，每个中间张量都是不可变 SSA，重写后的模块同时满足 JAX 纯函数要求与 PyTorch 自动微分安全要求。

### 有状态 RNG 提升、JAX JIT 警告、Diff 审计与 `synop_rust` 结构骨架

- **`jax.random.split` 提升**：在动态分支或循环内部，`torch.randn_like(h)` 会被重写为：
  ```python
  rng_key, _synop_subkey_1 = jax.random.split(rng_key)
  noise = jax.random.normal(_synop_subkey_1, h.shape)
  ```
  并且 `SourceRewriter` 会自动在所属方法签名中注入 `rng_key=None`（若目标为 `synop_python`，则重写为确定性的 `sc.randn_like(h, seed=...)`）。
- **JAX JIT 数据依赖分支警告**：当目标为 JAX/Flax 时，读取张量归约结果的条件分支（`if h.sum() > 0:`、`mean`、`any`、`all`、`item`、`norm`）会在不破坏宿主逻辑的前提下原样保留，同时在行内标注 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` 并汇入 `receipt.warnings`。
- **完整审计轨迹**：每次重写都会返回 `receipt.diff`（标准统一补丁）、`receipt.rewrite_log`（结构化逐节点规则日志）、`receipt.warnings` 以及由 Rust 生成的 `receipt.weight_remap_script`。
- **动态 Python → `synop_rust` 结构骨架**：静态模型会生成完整可编译的 Rust 结构体与前向方法；面向 `synop_rust` 的动态 Python 控制流重写则会生成带结构化 `struct` + `if`/`for` 的 Rust 骨架，并在动态 Python 表达式需要静态 Rust 类型标注处放置显式 `// TODO(synop-hub)` 标记。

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

## 4. 在全部 6 种语言中调用 `synop-translate`

由于 `synop-translate` 通过 `crates/synop-ffi`（**20 个纯 C99 符号** + **2 个定长布局 POD**：`SynopEquivalenceReport` `48B`、`SynopHubCertSummary` `32B`）与 `crates/synop-node`（**22 个 N-API 算子**）导出，所有宿主语言调用的都是同一个 Rust 中心枢纽。

### 1. Python（`synop.translate`）
```python
from synop import translate as st

receipt = st.transpile_hf_config(llama_cfg_json, target="jax_flax_linen", certify_hub=True)
w_flax = st.transpose_2d_f32(w_pytorch_out_in, rows=64, cols=32)
```

### 2. Rust（`synop_translate`）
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

### 3. TypeScript（`@synop-rs/synop`，`SynopTranslateHub`）
```ts
import { translate } from "@synop-rs/synop";

const receipt = translate.SynopTranslateHub.transpileHfConfig(llamaCfg, "jax_flax_nnx");
const wFlax: Float32Array = translate.SynopTranslateHub.transpose2dF32(wTorch, 64, 32);
const rule = translate.SynopTranslateHub.translateSymbolThroughHub("pytorch", "torch.cat", "jax_flax_nnx");
console.log(receipt.weight_entry_count, rule?.target_symbol);
```

### 4. C++20（`synop/translate.hpp`，`-fno-exceptions -fno-rtti`）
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

### 5. C# / .NET / Unity（`SynOP.Translate.SynopTranslationHub`）
```csharp
using SynOP.Translate;

var receipt = SynopTranslationHub.TranspileHfConfig(llamaCfgJson, "jax_flax_nnx", "TinyLlama");
if (!receipt.IsOk) throw new InvalidOperationException(receipt.Error.Message);
var hwio = SynopTranslationHub.TransposeOihwToHwioF32(oihwWeights, o: 16, i: 3, kh: 3, kw: 3);
```

### 6. Java 23 Panama FFM（`SynopTranslate`）与 Kotlin Multiplatform（`SynopTranslateKmp`）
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

## 5. 覆盖范围、验证矩阵与诚实边界

### 端到端实测验证矩阵

| 语言 / 目标 | Crate / 测试套件 | 已验证覆盖情况 |
| :--- | :--- | :--- |
| **Rust 核心** | `crates/synop-translate` | **44 / 44 PASS**（`RUSTFLAGS="-D warnings"`，`#![forbid(unsafe_code)]`，0 个外部 crate） |
| **纯 C99 FFI** | `crates/synop-ffi` | **5 / 5 PASS**（20 个 C99 符号 + `synop_string_free`，静态断言 `48B`/`32B` POD） |
| **Python（零依赖 + 实机 ML）** | `python/synop/translate` | **102 / 102** 零依赖 `.venv` PASS + **17 / 17** 实机 `torch 2.10.0` + `transformers 4.57.6` + 实机 SynOP Rust 内核执行（`max_abs_err < 1e-5`，`cosine_similarity > 0.999999`），覆盖静态规范模型与动态 `if`/`for`/`ModuleList` 模型 |
| **TypeScript（Node-API v9）** | `@synop-rs/synop` | **80 / 80** Node 20 测试 PASS（22 个 N-API 转译算子，严格 `tsc --noEmit`） |
| **C99 & C++20** | `cpp/`（CTest） | **14 / 14** CTest PASS（严格 C99 `-pedantic`，以及 `-fno-exceptions -fno-rtti` 下的 `synop_translate_test` 与 `synop_translate_no_except_test`） |
| **C# / Unity** | `csharp/`（`netstandard2.1` + `net8.0`） | **43 / 43** xUnit PASS（`TreatWarningsAsErrors`，`Unsafe.SizeOf` 验证 `48B`/`32B`） |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle JUnit 5 PASS（`javac -Xlint:all -Werror`，`kotlinc allWarningsAsErrors = true`，`androidMain` `kotlinc -Werror` PASS） |

### 诚实边界与实用建议

- **JAX 运行时执行为可选项**：生成的 `jax_flax_linen`、`jax_flax_nnx` 与 `jax_pure` 目标代码均经过 `ast.parse` + `compile` 语法编译检查与精确 Rust 权重转置代数验证（`OutIn <-> InOut`、`OIHW <-> HWIO`、QKV 拆分/融合、RoPE 置换）。如需实机执行 JAX，需在 Python 环境中自行安装 `jax` 与 `flax`。
- **动态 Python → `synop_rust`**：静态规范模型输出完整可编译的 Rust 结构体与前向函数；动态 Python 控制流重写至 `synop_rust` 时，会生成结构化 `struct` + `if`/`for` 骨架，并在动态 Python 表达式需要静态 Rust 类型标注的位置保留显式 `// TODO(synop-hub)` 标记。
- **自定义算子绝不静默丢弃**：未识别的层或算子会显式保留为 `LayerKind::Custom` / `GraphOp::CustomOp`，发出 `SeverityLevel::Warn` 并如实扣减 `verification.coverage_pct`，方便你在部署前逐一审视每处缺口。
- **部署到 JAX 前务必检查 `receipt.warnings`**：在为重写后的代码套上 `@jax.jit` 之前，请先审阅所有 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` 提示。
