# 04 — 模型库与高吞吐推理服务（`synop-model` & `synop-serve`）

Layer 4 与 Layer 5 提供内置模型注册表、零拷贝运行时状态管理、多语言分词器，以及覆盖 **6 种推理范式**的生产级推理服务流水线。

---

## 1. Layer 4 — 内置模型架构目录（`synop-model`）

`synop-model` 内置 **31+ 种模型架构配方**，全面覆盖文本、视觉、音频、视频、3D、多模态、状态空间模型（SSM）与脉冲神经网络，并配备写时复制（`CoW`）运行时状态容器与 Blake2b 参数完整性校验哈希。

### 支持的模型家族

| 模态 / 范式 | 内置模型家族 |
| :--- | :--- |
| **自回归大语言模型（LLM）** | Llama（1/2/3/4）、Qwen（2/2.5/3）、Mistral、Gemma（1/2/3）、DeepSeek（V2/V3 MLA + MoE）、Mixtral、GPT-2、GPT-NeoX、Phi |
| **线性 / 混合 / 状态空间（SSM）** | Mamba、Mamba-2（SSD）、RWKV-7、Gated DeltaNet、Hybrid Transformer-SSM、TTT-Linear、H-Net |
| **视觉与多模态** | ViT、DINOv2、SigLIP、CLIP、ConvNeXt、视觉语言模型（`VLM`）、Deformable DETR |
| **扩散与流匹配（Diffusion & Flow Matching）** | DiT、Flux、SD3 / Rectified Flow、Video DiT、离散分块扩散（Discrete Block Diffusion） |
| **音频与语音** | Whisper、Conformer-RNNT、语音 Codec-LM（多码本 RVQ/FSQ） |
| **3D / 科学计算 / SNN** | Instant-NGP NeRF、3DGS、FNO-2D、等变 GNN、Spikformer / AELIF SNN |

### 分词器与权重加载（`synop-model` + `synop-io`）
- **原生 Rust 分词器**：零外部依赖的 BPE（字节级 / TikToken / HuggingFace `tokenizer.json`）、WordPiece 以及 Unigram/SentencePiece 分词器，支持特殊 token 与对话模板（chat template）。
- **零 Pickle 权重加载**：直接基于内存映射（mmap）加载 **Safetensors** 与 **GGUF v3**（`Q4_0`、`Q4_K`、`Q6_K`、`Q8_0`、`BF16`、`F16`、`F32`、`FP8`），自动执行形状、数据类型与有限值校验，并支持 LoRA 适配器热挂载（`adapter.rs`）。
- **CoW 运行时状态**：借助 O(1) `Arc` 写时复制句柄，实现可轻量克隆的 KV 缓存、循环 SSM 状态与适配器覆盖层。

---

## 2. Layer 5 — 生产级推理服务引擎（`synop-serve`）

`synop-serve` 提供可嵌入的纯 Rust 推理运行时，专为低延迟、高吞吐在线服务打造，且不依赖任何外部 C++ 库。

### 核心服务子系统

```mermaid
flowchart LR
    REQ["传入请求<br/>(Text / Image / Video / Audio)"] --> SCH["连续批处理调度器<br/>(Continuous Batching)"]
    SCH --> RAD["前缀基数树缓存<br/>(Shared Prompt KV)"]
    SCH --> PKV["分页 KV 块分配器<br/>(Zero Fragmentation)"]
    SCH --> LORA["多 LoRA 路由器<br/>(Per-Request Adapters)"]
    RAD & PKV & LORA --> EXEC["执行引擎<br/>(Prefill / Decode / Disaggregated)"]
    EXEC --> SPEC["投机解码验证器<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["流式输出 + 遥测监控"]
```

- **连续批处理调度器（Continuous Batching Scheduler）**：支持 token 级迭代调度，内置抢占机制、分块预填充（chunked prefill）、优先级队列与延迟 SLA 跟踪。
- **分页 KV 缓存（Paged KV Cache）**：通过每序列块表将定长物理 KV 块映射至逻辑序列（配合 `paged_attention_splitk` 与 `absorbed_mla_paged_attention`），彻底消除外部显存碎片。
- **前缀基数树缓存（Prefix Radix Cache）**：跨系统提示词、少样本模板与思维树（Tree-of-Thought）展开自动共享公共前缀，避免重复 Prefill 计算。
- **多 LoRA 热切换（Multi-LoRA Hot-Swapping）**：在同一连续批次内并发服务多个微调 LoRA 适配器。
- **投机解码与分块扩散草稿（Speculative & Block-Diffusion Drafting）**：
  - `DSparkConfidenceDrafter`（基于置信度门控的投机草稿生成）
  - `DFlashBlockDiffusionDrafter`（并行分块扩散草稿生成）
  - `MtpModuleChain`（多 token 预测头）
  采用严格拒绝采样（exact rejection sampling），确保最终输出分布与目标模型在数学上完全一致。

### 6 种推理服务范式

1. **自回归 Token 流式生成**（结合分页 KV 与投机解码的 LLM 与 VLM）
2. **迭代去噪 / 流采样**（图像/视频 DiT、Flux、Rectified Flow 以及 DMD2/sCM 少步生成器）
3. **编码器-解码器 / 音频流式处理**（Whisper、Conformer-RNNT、多码本 Audio-LM）
4. **向量嵌入与重排序批处理**（高吞吐双向编码器）
5. **Prefill / Decode 分离式部署**（通过 KV 传输互联的独立预填充池与解码池）
6. **边缘端 / 嵌入式单二进制推理**（在 CPU、Metal UMA、Android JNI、iOS、Unity 与 Unreal Engine 5 上运行 GGUF `Q4_0`/`Q4_K` 量化模型）

---

## 3. 快速示例（Python）

```python
import synop.serve as ss

# Configure continuous batching + paged KV serving engine
cfg = ss.EngineConfig(max_batch_size=32, max_seq_len=4096, kv_block_size=16)
print(cfg)
```

如需查阅完整的 C99/C++20、C#、TypeScript 与 Java 推理服务 API，请参阅 [08 — 多语言原生互操作与游戏/移动端引擎](08-polyglot-interop-and-engines.md)。
