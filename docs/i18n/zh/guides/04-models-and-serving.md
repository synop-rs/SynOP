# 04 — 模型库与高吞吐推理服务（`synop-model` & `synop-serve`）

第 4 层与第 5 层将第 3 层神经网络基础模块组装为 **31+ 种生产级模型架构**（`synop-model`），并在纯 Rust、零外部依赖的推理引擎（`synop-serve`）中跨 **6 大推理范式**高效执行。两个 crate 均严格贯彻架构隔离准则（`INV-5`）：**零训练循环、零优化器、零硬编码设备分支**，因此完全相同的推理服务代码可在 CPU、NVIDIA GPU、Apple Metal UMA、Vulkan 以及树外（OOT）加速器上表现如一。

---

## 1. Layer 4 — 模型组织与运行时状态（`synop-model`）

### 1.1 严格三向解耦：拓扑 vs 权重 vs CoW 运行时状态

传统机器学习代码库往往将图结构、权重张量、KV 缓存与 LoRA 补丁全部粘连在同一个可变 `nn.Module` 对象上——导致束搜索（beam search）、多租户适配器以及零停机权重热替换极易出错。`synop-model` 将每个模型清晰拆分为**六个正交子系统**（全部强制 `#![forbid(unsafe_code)]`）：

| 子系统 | 核心类型 | 核心职责 |
| :--- | :--- | :--- |
| **1. 冻结拓扑**（`topology`） | `NetRegistry`、`ModelConfig`（64B）、`ModelInstance`、`PathRegistry`、`ModelGraphBuilder` | 不可变多子网 DAG（例如 `VisionEncoder → Projector → CausalDecoder`），配备规范 `ParamPathId` 路径与 `PortEdgeBinding`。 |
| **2. 零拷贝权重**（`weights`） | `WeightBank`、`ShardedWeightManifest`、`SafetensorsWeightSource`、`GgufWeightSource`、`AliasGroupVerifier` | 内存映射权重绑定，内置 ZIP-slip 分片防护、共享权重（tied-weight）校验与零拷贝 `WeightBufferView`。 |
| **3. CoW 运行时状态**（`state`） | `ModelStateContainer`、`StateBank`、`StateEpochStamp`（32B）、`StateBranchId` | 纯函数式写时复制（`Arc`）状态容器，支持 **O(1) `fork_branch`**，覆盖 4 个核心槽位（`KvCache`、`SsmRecurrent`、`Spiking`、`CalibrationAndStats`）及轨迹槽位（`DenoisingTrajectorySlot`、`WorldLatentSlot`、`ControlWindowSlot`、`DiscreteDiffusionStateSlot`）。 |
| **4. 精度 SSOT**（`precision`） | `PrecisionMapManager`、`PathPrecisionEntry`（64B）、14 种 `QuantRecipePreset`、`KvCachePrecisionSpec` | 基于通配符的混合精度与量化规则（`PathGlobMatcher`）、`QatStePolicy` 以及 `GATE-07` FP32 坐标强制约束。 |
| **5. 无锁适配器**（`adapter`） | `AdapterBank`、`AdapterId`、`AdapterOverlayBinding`、`ParamTransform` | 可热插拔的 `LoRA`、`DoRA`、`QLoRA`、`Steering` 覆盖层以及正交的 `WeightNorm`/`SpectralNorm`/`SemiStructured2To4` 参数变换，**基础权重零字节复制**。 |
| **6. 模态与完整性**（`modality`、`blake2b`） | `ModalityRouter`、`ModalityHash`（32B RFC 7693 `Blake2b256`）、`ModalitySpanHeader`（48B）、`ActionSafetyBounds` | 面向多模态前缀缓存的内容寻址哈希，以及面向 3D 点云、体素与机器人动作块的硬件安全限幅（`GATE-07` FP32 强制）。 |

> **为什么 O(1) CoW `fork_branch` 至关重要**：在思维树（Tree-of-Thought）搜索、蒙特卡洛展开或束搜索过程中，整份复制一个 4 GB 的 KV 缓存或循环 SSM 状态会瞬间打满显存带宽。`StateBank::fork_branch` 仅需在纳秒内递增 `Arc` 引用计数；只有当子分支出现分歧并写入新 token 时，才会按页执行物理复制。

#### 精度、完整性与适配器如何在不复制权重的前提下正交组合

1. **`PrecisionMapManager` 与 14 种 `QuantRecipePreset`**：无需在模型代码中到处散落 `.to(bf16)` 调用，Layer 4 将每个 `ParamPathId` 绑定到一个 64 字节的 **`PathPrecisionEntry`**（前向 dtype、累加 dtype、权重存储格式与 KV 缓存 dtype）。`PathGlobMatcher` 支持声明式规则（例如 `"*.layers.*.mlp.*"` → `Nvfp4E2M1`、`"*.lm_head"` → `BF16`，同时 `GATE-07` 无条件将 3D 坐标与机器人动作块锁定为 `F32`）。
2. **RFC 7693 `Blake2b256` 完整性与 `ModalityHash`**：权重分片与多模态载荷（图像、音频帧、3D 点云）均经由纯 Rust `Blake2b256` 计算出 32 字节指纹摘要。检查点中的任何静默比特翻转或图像张量不匹配，都会在任何内核启动之前被不同的哈希值捕获。
3. **零拷贝 `AdapterBank` 与 `ScopedAdapterOverlay`**：微调后的 `LoRA`、`DoRA`、`QLoRA` 与 `Steering` 适配器驻留在按 `AdapterId` 索引的无锁快照库中。将适配器附加到前向传播仅创建一个 `ScopedAdapterOverlay`（`INV-5`：**基础权重 0 字节拷贝**），且正交的 `ParamTransform`（`WeightNorm`、`SpectralNorm`、`SemiStructured2To4`、`ScaleShift`）可干净地叠加其上。

### 1.2 全部 31+ 种内置模型配方（`ArchitectureRegistry::with_builtins()`）

`ArchitectureRegistry::with_builtins()` 内置 **31 个具体 `ModelArchitectureRecipe` 实现**，通过零外部依赖的 RFC 8259 JSON 解析器（`HfConfig::from_json_str`）覆盖 35+ 种 HuggingFace `model_type`：

| 模态 / 范式 | 内置配方结构体（`synop_model::recipe`） | 支持的模型家族（`model_type`） |
| :--- | :--- | :--- |
| **自回归 LLM 与前沿架构** | `CausalGqaDecoderRecipe`、`DeepSeekMlaRecipe`、`DeepSeekV4Recipe`、`Qwen4FrontierRecipe`、`KimiK3Recipe`、`RaonHelmertMhcRecipe`、`NemotronLatentMoeRecipe`、`MiniMaxM4Msa2Recipe`、`LoopedTransformerRecipe`、`MultilingualEncoderRecipe`、`MultilingualEncDecRecipe` | Llama 1/2/3/4、Qwen 2/2.5/3/4、Mistral、Mixtral、Gemma 1/2/3、GPT-2/NeoX、Phi、DeepSeek V2/V3/V4（MLA + MoE）、KRAFTON Raon（mHC Helmert）、Kimi-K3、Nemotron Latent MoE、MiniMax MSA-2、BERT/XLM-R/BGE/T5 |
| **线性注意力、SSM 与混合序列** | `HybridSsmRecipe`、`LinearAttentionHybridRecipe`、`TttTitansRecipe`、`HNetRecipe` | Mamba、Mamba-2（SSD）、RWKV-7、Gated DeltaNet / KDA、Hybrid Transformer-SSM、TTT-Linear / Titans、H-Net 动态分块 |
| **视觉与多模态** | `ConvNeXtVisionRecipe`、`MultimodalVlmRecipe` | ConvNeXt、ViT、DINOv2、SigLIP、CLIP、视觉语言模型（带 `EncoderProjectorBridge` 的 `VLM`）、Deformable DETR |
| **扩散、流匹配与离散 DLM** | `DiffusionFlowDiTRecipe`、`LLaDARecipe`、`TiDARRecipe`、`DiffusionGemmaRecipe` | DiT、Flux、SD3 / Rectified Flow、Wan Video DiT、LLaDA、TiDAR（单次前向混合自回归/扩散）、Diffusion-Gemma |
| **音频与语音** | `ConformerAudioRecipe`、`RnntConformerAsrRecipe` | Whisper、Conformer-ASR、RNN-T 流式换能器、多码本音频编解码语言模型（RVQ/FSQ） |
| **世界模型与具身物理 AI / 机器人** | `WorldModelRecipe`、`PhysicalVlaRecipe` | Cosmos / Genie / DIAMOND / V-JEPA2-AC 世界模型、带 `ActionSafetyBounds` 的 VLA 机器人策略 |
| **3D、科学计算与神经形态** | `GaussianSplatting3dRecipe`、`InstantNgpNerfRecipe`、`Fno2dPdeRecipe`、`GraphTransformerGpsRecipe`、`SpikformerRecipe`、`AelifNeuromorphicRecipe` | 3DGS、Instant-NGP HashGrid NeRF、FNO-2D PDE 求解器、GPS 等变图 Transformer、Spikformer、AELIF SNN |

### 1.3 分步指南：加载检查点与原生 Rust 分词器

每次检查点加载都遵循**零 Pickle 四步校验流水线**：

1. **解析 `config.json` 并构建冻结拓扑**：调用 `HfConfig::from_json_str` 与 `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)`，生成携带规范 `ParamPathId` 及负责将 HuggingFace/GGUF 张量名映射到 SynOP 路径的 `WeightKeyMapper` 的 `BuiltArchitecture`。
2. **安全内存映射权重**：
   - **Safetensors v1**：通过 `ShardedWeightManifest` + `SafetensorsWeightSource` 打开单文件或分片 `.safetensors`。每个分片文件名均经过 `synop_hal::PathNormalizer` 校验（拦截 `../` ZIP-slip 路径穿越），且每个张量切片都经过边界检查与可选有限性校验。
   - **GGUF v3**：通过 `GgufWeightSource` 打开量化 `.gguf` 文件（`Q4_0`、`Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ2_XXS`、`BF16`、`F16`、`F32`）。量化块在 `WeightBank` 中原位保持打包存储，绝不预先展开为 float32。
3. **验证完整性并挂载可选适配器**：对检查点头部/张量计算 32 字节 RFC 7693 `Blake2b256` 摘要，通过 `AliasGroupVerifier` 校验共享权重，并在不触碰基础权重缓冲区的前提下将 LoRA/DoRA 适配器注册至 `AdapterBank`。
4. **加载原生零依赖分词器**：`TokenizerLoader` / `TokenizerRegistry` 原生解析 HuggingFace `tokenizer.json`，覆盖三大主流算法：
   - **`ByteLevelBpeTokenizer`**（GPT-2/Llama-3/Qwen/DeepSeek，采用 `gpt2_byte_to_unicode`）
   - **`WordPieceTokenizer`**（BERT/BGE/E5，`##` 续词前缀）
   - **`UnigramTokenizer`**（SentencePiece / T5 / Gemma / XLM-R 维特比分词）

```python
import json
from synop import model

# 1. Build a live architecture from HuggingFace config.json
reg = model.ArchitectureRegistry.with_builtins()
cfg = model.HfConfig.from_json_str(json.dumps({
    "model_type": "llama", "architectures": ["LlamaForCausalLM"],
    "vocab_size": 32000, "hidden_size": 512, "intermediate_size": 1536,
    "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
}))
built = reg.build_from_config(cfg, seed=7)
print(f"Built {built.family_name}: {built.subnet_count} subnets, {built.param_count:,} params")

# 2. Load a native Rust tokenizer directly from HF tokenizer.json (zero tokenizers/Rust crate deps)
tok = model.Tokenizer.from_hf_tokenizer_json(json.dumps({
    "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
              "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "synop": 3, "serve": 4, "##ing": 5}},
    "added_tokens": [{"id": 1, "content": "[CLS]", "special": True},
                     {"id": 2, "content": "[SEP]", "special": True}],
    "normalizer": {"lowercase": True},
}))
ids = tok.encode("SynOP serving", add_special_tokens=False)   # -> [3, 4, 5]
text = tok.decode(ids, skip_special_tokens=True)              # -> "synop serving"
```

---

## 2. Layer 5 — 生产级推理服务引擎（`synop-serve`）

`synop-serve` 通过一条确定性、无锁流水线编排并发请求，在最大化 GPU/CPU 利用率的同时严守 TTFT（首 Token 延迟）与 TPOT（每输出 Token 延迟）SLO 目标。

```mermaid
flowchart LR
    REQ["传入请求<br/>(文本 / 图像 / 视频 / 音频)"] --> SCH["连续批处理<br/>调度器"]
    SCH --> RAD["前缀基数树缓存<br/>(共享 Prompt KV)"]
    SCH --> PKV["分页 KV 块分配器<br/>(零碎片)"]
    SCH --> LORA["多 LoRA 路由器<br/>(逐请求适配器)"]
    RAD & PKV & LORA --> EXEC["执行引擎<br/>(Prefill / Decode / 分离式)"]
    EXEC --> SPEC["投机解码校验器<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["流式输出 + 遥测"]
```

### 2.1 连续批处理调度器（`core::sched` & `exec::gov_and_transport`）

静态批处理会迫使短请求空等批次中最长序列结束，白白浪费 50–80% 的加速器算力。`ContinuousBatchScheduler` 以**迭代（token 步）粒度**进行调度：

- **基于 48B `TokenBudgetPlanner` 的分块 Prefill（Chunked Prefill）**：将超长提示词（例如 16k tokens）切分为有界分块（例如 512–2048 tokens），并与活跃 Decode token 打包进同一次 `StepSchedulePlan`，避免单个超大提示词拖垮所有其他用户的 Decode TPOT。
- **抢占调度（`PreemptionCoordinator`）**：当 KV 页吃紧时，依据可配置的 `PreemptionPolicy`（换出页至主机内存或在恢复时重算）抢占低优先级序列，而非因 OOM 令整个批次崩溃。
- **多租户 SLA 治理（`AdmissionGovernanceController`）**：强制执行精确的 **48 字节 `TenantSlaPolicy`** 预算（`ttft_slo_us`、`tpot_slo_us`、`max_in_flight_reqs`、`max_tokens_per_sec`、`max_kv_pages`、加权公平队列 `fair_share_weight` 与 `priority_tier`）。

### 2.2 分页 KV 缓存与 MLA 显存节省测算（`core::kv` & `offload_kv`）

为了避免为每个请求预留连续的 `[max_seq_len]` KV 缓冲区（这会因内部/外部碎片浪费 60–80% 显存），**`PagedKvPool`** 将显存切分为固定大小的物理块，由 **`KvBlockQuantDesc`**（48B，支持 `F32`、`BF16`、`F16`、`FP8` 及量化 KV）描述。**`KvCacheManager`** 通过受 RAII **`PageLeaseGuard`** 保护的 `PagedKvBlockTable` 将每条序列的逻辑位置映射到物理 `PagedBlockId`（防止异步 Decode 或经由 32B **`KvRewindReceipt`** 执行投机回滚时出现释放后使用）。

#### 显存实战测算：标准 GQA vs 吸收式 MLA 分页注意力

以一个 64 层、`hidden_size = 5120`、`head_dim = 128`、采用 `BF16` KV 缓存（每元素 2 字节）且上下文长度为 **32,768 tokens** 的模型为例：

| 注意力架构 | 推理内核（`synop-compute`） | 每 Token 每层 KV 字节数 | 单条 32k 序列总 KV 显存 | 48 GB KV 池最大并发 32k 序列数 |
| :--- | :--- | :--- | :---: | :---: |
| **标准 MHA**（`40` 个 KV 头） | `paged_attention_splitk` | `2 × 40 × 128 × 2B = 20,480 B` | **42.9 GB** | 1 条 |
| **GQA-8**（`8` 个 KV 头，如 Llama-3） | `paged_attention_splitk` | `2 × 8 × 128 × 2B = 4,096 B` | **8.59 GB** | 5 条 |
| **吸收式 MLA**（`d_c = 512`、`d_rope = 64`，DeepSeek V2/V3/V4） | `absorbed_mla_paged_attention` | `(512 + 64) × 2B = 1,152 B` | **2.42 GB** | **19 条**（相对 GQA 提升 3.6×，相对 MHA 提升 17.8×） |
| **吸收式 MLA + FP8 KV**（每元素 `1B`） | `absorbed_mla_paged_attention` | `(512 + 64) × 1B = 576 B` | **1.21 GB** | **39 条** |

针对超长稀疏上下文（`MSA-2`），**`OffloadedSparseKvPrefetcher`** 利用前瞻票据（`LookaheadPrefetchTicket`）在注意力计算之前，从主机内存异步预取冷 KV 页（`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`）。

### 2.3 前缀基数树缓存（`core::prefix_radix`）

共享系统提示词、工具模式（tool schemas）、少样本示例以及思维树分支通常占到输入提示词 token 数的 70–95%。**`PrefixRadixCache`** 将已计算的 KV 页存入一棵以**防碰撞四元组 `RadixEdgeKey`** 为键的基数树中：

1. **Token ID 切片**（精确页对齐的 token 序列块）
2. **`adapter_slot_id`**（杜绝 LoRA 适配器 A 的缓存 KV 状态泄漏给适配器 B）
3. **32 字节 `ModalityHash`（BLAKE2b-256）**（杜绝两张共享相同 `<image>` 占位 token 的不同图像/音频发生缓存碰撞！）
4. **KV 精度 / 量化标签**

在显存承压时，**`PrefixRadixCache`** 通过 **`RadixEvictionGuard`** 具备 **OOM 驱逐优先级 8（最先被驱逐）**——未被活跃请求引用的缓存前缀页会被立即回收，绝不先抢占正在执行的请求。

### 2.4 多 LoRA 热插拔与无饥饿权重切换（`exec::spec_and_lora`）

**`MultiLoraBatchDispatcher`** 能够在**同一个连续批次**内同时服务数十个客户微调模型，且**基础模型零字节复制**：
1. 从 Layer 4 `AdapterBank` 固定一份不可变的 `Arc<AdapterOverlayBinding>` 快照。
2. 按 `adapter_slot_id` 将批次内的 token 分组为精确的 **48 字节 GPU POD `SgmvSegmentEntry`** 描述符（`SgmvBatchDescriptor`）。
3. 对整个批次执行 **1× 共享冻结基础 GEMM**（稠密 BF16/FP8 或量化 Q4/NVFP4），随后按段叠加各自低秩 `LoRA` / `DoRA` / `Steering` 增量（`ΔW·x = (α/r) · B(A·x)`）。

当强化学习后训练或 CI 发布新版本基础权重时，**`WeightHotSwapCoordinator`** 原子性地切换活跃代际（48B `WeightSwapReceipt`，内嵌 24B `HalEventToken`），全程不断开在途请求流。

### 2.5 投机解码与块扩散解码（`exec::spec_and_lora` & `speculative_bridge`）

自回归解码本质上是显存带宽受限的（为了生成 1 个 token 需要读取数十 GB 权重）。**`SpeculativeDecodeCoordinator`**（与 **`FrontierSpeculativeBridge`**）利用 **8 种内置 `SpecDraftStrategy` 模式**将解码转化为算力密集型的批量校验步骤：

- **`DSparkConfidence`**（`L3 DSparkConfidenceDrafter` + `HardwareAwareConfidenceScheduler`）：半自回归低秩门控 RNN 草稿器，结合硬件 roofline 与 token 置信度动态调节草稿长度 `K`。
- **`DFlashBlockDiffusion`**（`L3 DFlashBlockDiffusionDrafter`）：单次前向非因果块扩散草稿器，支持多层目标 KV 注入。
- **`MtpChain`**（`L3 MtpModuleChain`）：直接挂载于目标主干上的 DeepSeek-V3 / Raon 原生多 Token 预测（MTP）头。
- **`TiDarSelfDraft`**：在单次前向传播中同时完成因果校验与双向草稿生成的混合自草稿模式。
- 经典模式：**`DraftModel`**、**`MedusaHeads`**、**`EagleTree`** 以及 **`PromptNgram`**（适用于代码/RAG 编辑的提示词查找草稿）。

#### 精确无损拒绝采样保障

给定由草稿分布 `q(x)` 采样得到的 `K` 个草稿 token `x_1, …, x_K`，以及一次批量目标前向传播得到的 `p(x_1), …, p(x_{K+1})`：
- 对每个位置 `i = 1..K`，从无状态 **`Philox4x32`**（`StatelessTokenSampler`）抽取确定性均匀随机数 `u_i ~ Uniform(0, 1)`，当且仅当 `u_i <= min(1, p(x_i) / q(x_i))` 时接受 `x_i`。
- 在首个被拒绝的位置 `j`，从残差修正分布 `norm(max(0, p(x) - q(x)))` 中采样补正 token，并**原子性地同时回滚 `KvCacheManager`（`KvRewindReceipt`）与 `PagedStatePool`（SSM/SNN CoW 快照回退）**至位置 `j`。
- **数学定理**：最终生成的 token 流在分布上**严格等价于单独从目标模型采样**——零质量折损，同时带来 2–4× 解码吞吐提升。

#### 如何选择合适的投机解码策略（`SpecDraftStrategy`）

| 策略 | 额外参数 / 显存 | 需要独立草稿检查点？ | 最佳负载与批次区间 |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | 极小型门控 RNN 草稿器 | 是（轻量草稿器） | 通用交互式 LLM 对话（`batch 1–16`）；`HardwareAwareConfidenceScheduler` 逐 token 自适应调整 `K`。 |
| **`DFlashBlockDiffusion`** | 轻量级非因果块扩散头 | 是（块扩散草稿器） | 推理 / 长思维链（CoT）生成，通过 8–16 个并行草稿 token 摊销庞大目标权重读取开销。 |
| **`MtpChain`** | 原生 MTP 投影头 | 否（内置于 DeepSeek-V3 / Raon） | 只要基础检查点已包含 `MtpDepthHead` 权重即可零配置开箱提速。 |
| **`TiDarSelfDraft`** | 0 额外参数 | 否（单次前向自草稿） | 混合 AR/扩散模型（`TiDARRecipe`），在校验前序 token 的同时生成下一块草稿。 |
| **`DraftModel`** | 小型伴随模型（如 70B 配 1B） | 是（须共用分词器） | 同家族存在匹配小型兄弟模型时的经典投机解码方案。 |
| **`EagleTree` / `MedusaHeads`** | 特征级树结构 / 多预测头 | 是（已训练预测头） | 通过树状并行校验（`SpecTreeCandidate`）在低温代码/数学任务上获得高接受率。 |
| **`PromptNgram`** | 0 额外参数 | 否 | 代码修改、RAG 摘要与文档改写等大量直接复写提示词片段的任务。 |

### 2.6 解码控制与无锁可观测性（`core::decode`、`exec::telemetry`）

- **确定性采样与语法约束**：`StatelessTokenSampler`（`Philox4x32` 保证输出与批次大小无关）、`LogitProcessorChain`（`NoRepeatNGramLogitsProcessor`、`TypicalLogitsWarper`、`EpsilonLogitsWarper`、`EtaLogitsWarper`）、基于 **32× `BitPackedWord` 的 `GrammarBitmaskFsm`**（实现零开销 JSON/正则约束解码）、`StopCriteriaEvaluator` 以及流式 UTF-8 `ByteVocabDetokenizer`。
- **零锁遥测**：`LiveTelemetrySidecar` 通过 Vyukov MPSC **`BoundedTelemetryRing`**（32B `KvLayerTelemetryRec`）收集 256 桶 **`LockFreeHdrHistogram`** 延迟分位数（TTFT 与 TPOT 的 p50/p95/p99），并向自动扩缩容控制器与 `synop-inspect` 暴露 **`ServingSloSnapshot`**。

### 2.7 逐步追踪：一次完整的引擎迭代

为了直观看到所有 Layer 5 子系统如何在无锁、无停顿的前提下咬合运行，我们追踪 `ServingEngine` 中一次毫秒级迭代的六个步骤：

1. **准入与 SLA 校验**：传入请求进入 `EngineCoreQueue` 并经过 `AdmissionGovernanceController::admit`，强制检查逐租户 `TenantSlaPolicy` 的 WFQ 权重、在途请求上限与 KV 页上限（`FLAG_REJECT_ON_SLO_BREACH` 或 `FLAG_ALLOW_PREEMPT`）。
2. **前缀基数树查找**：对每个新准入的请求，`PrefixRadixCache::match_prefix` 遍历四元组基数树 `(tokens, adapter_slot_id, mm_hash, kv_precision)`，直接将命中的物理 `PagedBlockId` 挂载至该序列的 `PagedKvBlockTable`——100% 跳过命中页的 Prefill 计算。
3. **迭代计划编排**：`ContinuousBatchScheduler::plan_next_step` 通过 `TokenBudgetPlanner` 将 `(活跃 Decode token) + (分块 Prefill 切片)` 打包进一次 `StepSchedulePlan`。若 `PagedKvPool` 空闲页不足，`RadixEvictionGuard` 会首先回收空闲的 8 级优先级前缀缓存页；仅在释放后仍不足时，`PreemptionCoordinator` 才抢占优先级最低的运行中序列。
4. **批量执行 + 多 LoRA SGMV**：执行引擎运行 **1× 冻结基础模型前向**（Decode 批次经由 `DecodeGraphBucketRunner` 分桶复用 CUDA Graph，不等长 Prefill 使用 `flash_attn_varlen`），同时 `MultiLoraBatchDispatcher` 实时叠加逐请求的 `SgmvSegmentEntry` 适配器增量。
5. **投机校验与原子回滚**：若开启投机解码，`SpeculativeDecodeCoordinator` 在单次前向中校验 `K` 个草稿 token，执行无状态 `Philox4x32` 拒绝采样，并在位置 `j < K` 被拒绝时原子性地同时回滚 `KvCacheManager`（`KvRewindReceipt`）与 `PagedStatePool`（针对混合 SSM/SNN 模型）。
6. **语法过滤、反分词与流式推送**：`GrammarBitmaskFsm` 在 `StatelessTokenSampler` 选词前屏蔽非法 token，`StopCriteriaEvaluator` 检查 EOS/停止词序列，`ByteVocabDetokenizer` 增量输出合法 UTF-8 到 `ServingTransportPort` 上的 32 字节 `TokenStreamFrame`，同时 `LiveTelemetrySidecar` 在不阻塞热路径的前提下记录本步延迟。

---

## 3. 全部 6 大推理服务范式（`exec::pipeline` & `exec::disagg`）

`PipelineRegistry` 通过统一的 `ServingPipeline` trait（`0 E0191`）覆盖六大生产部署范式：

| 编号 | 推理服务范式 | 内置流水线 / 原语 | 具体部署建议 |
| :-: | :--- | :--- | :--- |
| **1** | **自回归 Token 流式生成** | `AutoregressivePipeline`、`ContinuousBatchScheduler`、`PagedKvPool`、`PrefixRadixCache`、`SpeculativeDecodeCoordinator` | LLM 与 VLM；开启分块 Prefill（`TokenBudgetPlanner`）、FP8/BF16 分页 KV、系统提示词前缀缓存以及 `MtpChain`/`DSparkConfidence` 投机草稿。 |
| **2** | **迭代去噪 / 流匹配与离散扩散** | `DenoisingFlowPipeline`（`NoiseFlowScheduler`、`DenoisingTrajectorySlot`）、`DiscreteDiffusionPipeline`（`LLaDA`/`TiDAR`） | 图像/视频 DiT、Flux、SD3 Rectified Flow、DMD2/sCM 1–4 步生成器；按请求固定 `Philox4x32` 种子以确保批量 CFG 步间的可复现性。 |
| **3** | **音频/语音、世界模型推演与硬实时控制** | `AutoregressivePipeline`（编解码/Codec-LM）、`WorldRolloutPipeline`、`RealtimeControlPipeline`（`ActionSafetyBounds` + NaN 急停） | Whisper/Conformer-RNNT 流式 ASR、Cosmos/Genie 潜空间推演，或 10–500 Hz 机器人 VLA 控制循环（由 `LockFreeHdrHistogram` 监控微秒级硬截止期限 SLA）。 |
| **4** | **向量嵌入与重排序批处理** | `EncoderPipeline`（`MeanPool` / `ClsPool` / `LastTokenPool` + L2 归一化） | 高吞吐 BERT、XLM-R、BGE 与 E5 双向编码器；关闭 KV 分配（`total_blocks = 0`）并最大化 `flash_attn_varlen` 不等长紧凑打包。 |
| **5** | **Prefill / Decode 分离式推理** | `DisaggregatedKvTransferPort`、`DisaggConfig`、`KvTransferBackend`、`CoalescedPageRun`（32B）、`handle_peer_abort` | 专用 **Prefill 节点池**（算力受限、高 TFLOPS）逐层将合并后的 KV 页段流式发送至 **Decode 节点池**（带宽受限、大 HBM 容量）；对端异常中断时干净释放租约，防止级联故障。 |
| **6** | **边缘 / 移动端 / 游戏单文件部署** | `GgufWeightSource`（`Q4_0`/`Q4_K`）、`ServingEngine`、`InMemoryFrameTransport`（32B `TokenStreamFrame`） | 零依赖单二进制运行于 CPU AVX2/NEON、Apple Metal UMA、Android AAR、iOS XCFramework、Unity UPM 以及 Unreal Engine 5（`-fno-exceptions -fno-rtti`）。 |

#### 深入解析：分离式 Prefill/Decode 与硬实时安全

- **分离式推理服务（`exec::disagg`）**：长提示词处理受限于计算算力，而解码阶段受限于 HBM 显存带宽。将二者拆分到独立的 Prefill（`DisaggRole::Prefill`）与 Decode（`DisaggRole::Decode`）节点池，可彻底杜绝 TTFT 突发流量拖累 TPOT。`DisaggregatedKvTransferPort` 将连续页索引合并为 32 字节的 **`CoalescedPageRun`** 描述符，校验远端 slab 授权（`VerifiedRemoteSlabGrant`），并通过 `KvTransferBackend`（RDMA/NVLink/IPC/InProcess）异步流式传输各层 KV。若对端在传输中途崩溃，`handle_peer_abort` 会返回 `PeerAbortReport` 并确定性地释放全部已租用页块。
- **硬实时 VLA 与机器人控制（`RealtimeControlPipeline`）**：在 10–500 Hz 物理控制闭环中，静默 `NaN` 输出或未限幅的力矩突变具有极高的物理危险性。`RealtimeControlPipeline` 强制执行微秒级截止期限 SLA，通过 **`ActionSafetyBounds`**（`lower`、`upper` 与单步 `max_abs_delta`）限幅每个预测动作块，并在检测到任何非有限张量时触发确定性的零速度急停回退。
- **结构化语法约束输出（`GrammarBitmaskFsm`）**：由 32 个 Layer 0 `BitPackedWord` 位集构建而成，可在微秒级直接对 logits 施加精确的 JSON Schema 或工具调用语法掩码——零 Python 正则回溯、零额外主机-设备同步。

---

## 4. 端到端可运行示例

### 4.1 Python：分页 KV + 四元组前缀基数树缓存 + 连续批处理 + 确定性采样

```python
import synop
from synop import model, serve

# 1. Configure Paged KV Pool (4 tokens/page, 2 KV heads, head_dim=16, 2 layers)
qdesc = serve.KvBlockQuantDesc.dense_f32(page_size_tokens=4, num_kv_heads=2, head_dim=16, num_layers=2)
pool = serve.PagedKvPool(qdesc, total_blocks=64)
kvm = serve.KvCacheManager(pool, qdesc)
radix = serve.PrefixRadixCache(pool, qdesc, max_cached_pages=32)

# 2. Insert a shared multimodal prefix with collision-proof 4-tuple key (tokens + adapter + BLAKE2b hash)
prompt = [10, 20, 30, 40, 50, 60, 70, 80]
img_hash = model.modality_hash("vision", 1, [1, 3, 224, 224], synop.StorageFormat.dense(synop.float32), b"img_bytes")
radix.insert_prompt_pages(prompt, adapter_slot_id=1, mm_hash=img_hash)
hit = radix.match_prefix(prompt, adapter_slot_id=1, mm_hash=img_hash)
assert hit["matched_pages"] == 2 and hit["matched_tokens"] == 8

# 3. Schedule iteration-level chunked prefill + decode
sched = serve.ContinuousBatchScheduler()
req_id, seq_id = sched.submit_request(prompt, max_new_tokens=32)
plan = sched.plan_next_step()
assert not plan["is_empty"] and plan["prefill_chunks"] == 1
sched.commit_step_progress(seq_id, prompt_tokens_advanced=8, decode_tokens_added=0, allocated_kv_pages=2, finished=False)

# 4. Deterministic batch-invariant Philox4x32 sampling + stop criteria
sampler = serve.StatelessTokenSampler(seed=1234)
params = serve.SamplingParams.stochastic(seed=77, temperature=0.8, top_k=40, top_p=0.95, max_new_tokens=32)
out = sampler.sample_step([0.1, 3.5, 1.2, -0.5], params, seq_id=seq_id, step_index=0, eos_token_ids=[2])
print(f"req={req_id} sampled token={out['token_id']} logprob={out['logprob']:.4f} stop={out['stop_reason']}")

# 5. Robotics / VLA safety bounds clamping (GATE-07 FP32 coordinate guarantee)
bounds = model.ActionSafetyBounds(lower=[-1.0, -2.0], upper=[1.0, 2.0], max_abs_delta=0.5)
raw_action = synop.Tensor.from_list([0.0, 0.0, 5.0, -5.0], [2, 2])
safe_action = bounds.clamp_action_chunk(raw_action)  # step-1 delta clamped to [+0.5, -0.5]
```

### 4.2 Rust：组装带多 LoRA 与投机校验的 `ServingEngine`

```rust
use std::sync::Arc;
use synop_model::{AdapterBank, ArchitectureRegistry, HfConfig};
use synop_serve::{
    AdmissionGovernanceController, KvBlockQuantDesc, KvCacheManager, LiveTelemetrySidecar,
    MultiLoraBatchDispatcher, PagedKvPool, PrefixRadixCache, SamplingParams, ServingEngine,
    StatelessTokenSampler, TenantSlaPolicy,
};

fn build_serving_stack(cfg_json: &str) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = HfConfig::from_json_str(cfg_json)?;
    let _arch = ArchitectureRegistry::with_builtins().build_from_config(&cfg, 42)?;

    // Paged KV allocator + OOM-priority-8 Prefix Radix Cache
    let qdesc = KvBlockQuantDesc::dense_f32(16, cfg.num_key_value_heads as u16, 64, cfg.num_hidden_layers as u16)?;
    let pool = Arc::new(PagedKvPool::new(qdesc, 2048)?);
    let _kvm = Arc::new(KvCacheManager::new(pool.clone(), qdesc));
    let _radix = Arc::new(PrefixRadixCache::new(pool, qdesc, 1024));

    // Multi-tenant SLA governance + Multi-LoRA SGMV router + Stateless Philox sampler
    let gov = AdmissionGovernanceController::new();
    gov.set_tenant_policy(TenantSlaPolicy {
        ttft_slo_us: 250_000, tpot_slo_us: 25_000, max_in_flight_reqs: 128,
        ..TenantSlaPolicy::default_policy(1)
    })?;
    let adapters = Arc::new(AdapterBank::new());
    let telemetry = Arc::new(LiveTelemetrySidecar::default());
    let _lora_router = MultiLoraBatchDispatcher::new(adapters, 16, Some(telemetry));
    let _sampler = StatelessTokenSampler::new(1337);
    let _default_params = SamplingParams::greedy(128);
    let _ = core::any::type_name::<ServingEngine>();
    Ok(())
}
```

---

## 5. 生产环境配置调优清单

| 参数 | 推荐起始值 | 调优权衡 |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16`（Decode 为主）或 `32`（长上下文 Prefill） | 较小的页可降低尾部浪费并提升前缀缓存命中粒度；较大的页则提升 `paged_attention_splitk` 的显存合并访问效率。 |
| **KV 精度（`KvBlockQuantDesc`）** | `BF16` 基线 → ≥32k 上下文切换 `FP8`（`E4M3FN`） | 使 KV 显存减半、最大并发序列翻倍；上线前建议在大海捞针（needle-in-a-haystack）评测上校验困惑度。 |
| **分块 Prefill 预算（`TokenBudgetPlanner`）** | `1024–2048` tokens/步（交互式）/ `4096+`（离线批处理） | 较小预算可在长提示词涌入时收紧 p99 Decode TPOT；较大预算则提升 Prefill TFLOPS 利用率。 |
| **`max_cached_pages`（`PrefixRadixCache`）** | `PagedKvPool` 总块数的 `25–50%` | 可放心激进配置，因为 8 级优先级驱逐会在触发请求抢占前自动回收空闲前缀块。 |
| **投机前瞻长度（`max_draft_tokens`）** | `4–6`（`MtpChain` / `DSparkConfidence`）或 `8–16`（`DFlashBlockDiffusion`） | 小批次（1–8，带宽受限）时可调高；大批次（32+）时应调低或交由 `HardwareAwareConfidenceScheduler` 自动门控。 |
| **CUDA Graph 分桶（`DecodeGraphBucketRunner`）** | 2 的幂（`1, 2, 4, 8, 16, 32, 64`） | 消除小批次 Decode 的 CPU 启动开销，同时保持私有池虚拟地址空间占用有界。 |

#### 分步 KV 池容量规划公式

在将模型部署到生产环境前，请依据硬件显存预算精确计算 `PagedKvPool::new(qdesc, total_blocks)`，切忌凭感觉拍脑袋：

1. **计算可用 KV 显存**：
   ```text
   KV_Budget_Bytes = Total_GPU_VRAM - Model_Weight_Bytes - LoRA_Bank_Bytes - Activation_And_Graph_Headroom (typically 2–4 GB)
   ```
2. **计算单个 KV 页的精确字节数**（标准 GQA 使用 `qdesc.block_bytes`，MLA 则使用压缩潜变量页大小）：
   ```text
   Block_Bytes_GQA = 2 (K & V) * num_layers * page_size_tokens * num_kv_heads * head_dim * dtype_bytes
   Block_Bytes_MLA = num_layers * page_size_tokens * (d_c + d_rope) * dtype_bytes
   ```
3. **推导 `total_blocks` 与最大并发 Token 容量**：
   ```text
   total_blocks       = floor(KV_Budget_Bytes / Block_Bytes)
   max_kv_tokens_pool = total_blocks * page_size_tokens
   ```
4. **设置安全护栏**：将 `PrefixRadixCache` 的 `max_cached_pages` 设为 `total_blocks` 的 `25–50%`，在 `TenantSlaPolicy` 中为各租户配置 `max_kv_pages`，并在放开生产流量前于模拟峰值压测下监控 `ServingEngine::slo_snapshot()["kv_used_pages"]` 与 `PrefixCacheMetrics`。

*示例（RTX 6000 Ada 48 GB 服务 8B BF16 GQA-8 模型，32 层，`head_dim = 128`，`page_size_tokens = 16`，`BF16` KV）*：
- 扣除权重（`16 GB`）与余量（`4 GB`）后，剩余 `28 GB` 用于 KV 缓存。
- `Block_Bytes_GQA = 2 * 32 * 16 * 8 * 128 * 2B = 2,097,152 B`（精确为 **2 MiB / 页**）。
- `total_blocks = 28 GiB / 2 MiB = 14,336 页` → **`229,376` 个并发 KV token**（例如 56 名并发 4k 上下文用户；开启 FP8 KV 后可支撑超过 110 名用户）。

---

## 6. 常见推理服务故障排查手册

| 现象 | 常见根因 | `synop-serve` 中的具体修复方式 |
| :--- | :--- | :--- |
| **KV 池 OOM / 突发性抢占飙升** | `PagedKvPool` 对突发 `max_new_tokens` 配置过小，或流中断时未释放 `PageLeaseGuard`。 | 将 KV 块切换为 `FP8`（或使用 MLA `absorbed_mla_paged_attention`），在 `TenantSlaPolicy` 中限制逐租户 `max_kv_pages`，并确认流释放后 `KvCacheManager::used_pages` 归零。 |
| **Prefill 尾延迟高（p99 TTFT 尖刺）** | 未分块的数千 token 提示词阻塞了 Decode 迭代，或共享系统提示词缓存未命中。 | 通过 `TokenBudgetPlanner` 启用分块 Prefill（`1024–2048` token 预算），检查 `PrefixRadixCache` 命中率（`PrefixCacheMetrics`），并确认系统提示词在 `page_size_tokens` 边界上整齐对齐。 |
| **LoRA 秩 / 适配器槽位不匹配** | 请求的 `adapter_slot_id` 未在 `AdapterBank` 中注册，或 LoRA 秩 `r` 超出分发器配置的段缓冲区。 | 检查 `MultiLoraBatchDispatcher` 活跃槽位，确认 `AdapterId::as_overlay_tag()` 与已加载的 `AdapterLayerWeights` 一致，并确保 `max_active_adapters_per_batch` 覆盖并发租户数。 |
| **投机解码接受率偏低（< 40%）** | 草稿模型与目标模型存在领域漂移、采样温度过高（`T > 1.0`），或大批次饱和导致校验成本高于收益。 | 启用 `HardwareAwareConfidenceScheduler`（`DSparkConfidence`）在低置信度 token 上自动缩短草稿长度 `K`，切换至同分布的 `MtpChain`/`DFlashBlockDiffusion`，或在批次大小超过 32 时关闭投机解码。 |
| **前缀缓存抖动（0% 命中率）** | 将动态时间戳/UUID 放在了系统提示词第 0 个 token 位置，或 `RadixEdgeKey` 中的 `ModalityHash` / `adapter_slot_id` 不一致。 | 将逐请求的动态元数据移至提示词**末尾**以保持静态指令前缀对齐，并校验相同图像的 `modality_hash` 输入是否具备确定性。 |
| **工作节点崩溃后分离式节点池停滞** | Prefill 或 Decode 对端在传输中途断连，导致远端 KV 传输租约残留未释放。 | 确保传输层健康检查调用 `DisaggregatedKvTransferPort::handle_peer_abort`，检查 `PeerAbortReport` 并立即回收孤儿 `InFlightKvTransfer` 页块。 |

---

## 7. 快速验证清单（Layer 4–5）

运行以下 CPU 隔离测试，全面验证全部 31 种模型配方、分词器、CoW 状态分叉、分页 KV 池、前缀基数树、多 LoRA 分发、投机校验以及推理服务治理：

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```

---

如需了解 C99/C++20、C#/.NET/Unity、TypeScript、Java/Kotlin 以及 Android/iOS 的推理服务绑定，请参阅 [08 — 多语言互操作与游戏/移动端引擎](08-polyglot-interop-and-engines.md)。如需了解将更新后权重热替换进 `ServingEngine` 的强化学习后训练流水线，请参阅 [05 — 通用强化学习与后训练](05-universal-rl-and-post-training.md)。
