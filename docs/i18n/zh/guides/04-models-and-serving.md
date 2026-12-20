# 04 — 模型与高吞吐推理服务（`synop-model` 与 `synop-serve`）

:::tldr
- **目标** | 在 `synop-model`（Layer 4）中组装 31+ 生产模型架构，并在 `synop-serve`（Layer 5）中跨 6 种推理范式部署服务。
- **路径** | 将 `config.json` 解析为冻结拓扑 → 内存映射 `WeightBank` 并绑定 `PrecisionMap`/`AdapterBank` → 执行带分页 KV、前缀基数复用与投机解码的连续批处理。
- **保证** | 严格 `INV-5` 隔离（零训练循环、零优化器、LoRA/CoW 分叉零基座权重拷贝）以及数学无损拒绝采样。
:::

---

## 1. 冻结拓扑（`synop-model`）vs 推理引擎（`synop-serve`）

`synop-model` 强制 `#![forbid(unsafe_code)]`，将不可变图结构、内存映射权重、写时复制（CoW）运行时状态、精度规则与热插拔适配器拆分为正交库。`synop-serve` 在 `INV-5` 约束下消费这些只读库，不含任何硬编码设备分支。

```mermaid
flowchart TD
    subgraph L4["Layer 4 — synop-model (冻结拓扑与存储库)"]
        TOPO["冻结拓扑<br/>NetRegistry 与 31+ 配方"]
        WB["WeightBank<br/>零拷贝 Mmap"]
        SB["StateBank<br/>O(1) CoW 分叉"]
        PM["PrecisionMap<br/>14 种量化预设"]
        AB["AdapterBank<br/>无锁 LoRA"]
        TOPO --> WB
        TOPO --> SB
        TOPO --> PM
        TOPO --> AB
    end

    subgraph L5["Layer 5 — synop-serve (纯推理引擎)"]
        RADIX["PrefixRadixCache<br/>四元组键与分页 KV"]
        EXEC["ContinuousBatch &amp; SGMV<br/>1x 基座 GEMM + LoRA"]
        SPEC["投机校验器<br/>8 种策略与回滚"]
        OUT["TokenStreamFrame<br/>文法 FSM + 遥测"]
        RADIX --> SPEC
        EXEC --> SPEC
        SPEC --> OUT
    end

    WB --> EXEC
    PM --> EXEC
    AB --> EXEC
    SB --> RADIX
    SB --> EXEC
```

:::cards
@card [WEIGHTS] `WeightBank`（零拷贝）
通过 `WeightBufferView` 直接映射单文件/分片 Safetensors v1（`ShardedWeightManifest`、`SafetensorsWeightSource`）与量化 GGUF v3（`GgufWeightSource`），零 float32 展开。强制 `PathNormalizer` ZIP-slip 拦截、`AliasGroupVerifier` 绑定权重检查与 32 字节 RFC 7693 `Blake2b256` 完整性摘要。

@card [STATE] `StateBank`（$O(1)$ CoW 分叉）
基于 `Arc` 的函数式 `ModelStateContainer`（32B `StateEpochStamp`、`StateBranchId`），支持纳秒级 `fork_branch` 以驱动束搜索与 Tree-of-Thought 采样。涵盖 4 类核心槽位（`KvCache`、`SsmRecurrent`、`Spiking`、`CalibrationAndStats`）与轨迹槽位（`DenoisingTrajectorySlot`、`WorldLatentSlot`、`ControlWindowSlot`、`DiscreteDiffusionStateSlot`）。

@card [PRECISION] `PrecisionMap`（声明式 SSOT）
`PrecisionMapManager` 通过 `PathGlobMatcher` 将规范 `ParamPathId` 绑定至 64B `PathPrecisionEntry`（如 `"*.layers.*.mlp.*"` → `Nvfp4E2M1`、`"*.lm_head"` → `BF16`）。内置 14 种 `QuantRecipePreset`、`KvCachePrecisionSpec`、`QatStePolicy` 与无条件 `GATE-07` `F32` 坐标固定。

@card [ADAPTERS] `AdapterBank`（无锁叠加层）
按 `AdapterId`（`AdapterOverlayBinding`、`ScopedAdapterOverlay`）存储可热插拔的 `LoRA`、`DoRA`、`QLoRA` 与 `Steering` 适配器，**基座权重零字节重复**。可组合正交 `ParamTransform`（`WeightNorm`、`SpectralNorm`、`SemiStructured2To4`、`ScaleShift`）。
:::

> **模态完整性与原生分词器**：`ModalityRouter` 将图像、音频与 3D 载荷指纹化为 32B `ModalityHash`（`Blake2b256`）+ 48B `ModalitySpanHeader`，`ActionSafetyBounds` 在 `GATE-07` 下限幅机器人 VLA 动作输出。`TokenizerLoader`/`TokenizerRegistry` 零外部 Crate 原生解析 HuggingFace `tokenizer.json`，覆盖 `ByteLevelBpeTokenizer`、`WordPieceTokenizer` 与 `UnigramTokenizer`。

---

## 2. 请求到 Token 的服务生命周期

`ServingEngine` 通过无锁迭代级主循环驱动请求，将分块 Prefill 切片与活跃 Decode token 混排，同时守护 TTFT 与 TPOT SLO。

```mermaid
sequenceDiagram
    autonumber
    participant Client as 客户端
    participant Batcher as ContinuousBatcher
    participant Radix as RadixPrefixCache
    participant KvPool as PagedKvPool
    participant Forward as 前向 / SGMV
    participant Sampler as PhiloxSampler

    Client->>Batcher: 提交请求 (TenantSlaPolicy)
    Batcher->>Radix: match_prefix(四元组 RadixEdgeKey)
    Radix-->>Batcher: 挂载命中缓存的 PagedBlockIds
    Batcher->>KvPool: 租用新页 (PageLeaseGuard)
    Batcher->>Forward: StepSchedulePlan (分块 Prefill + Decode)
    Forward->>Sampler: 1x 基座 GEMM + SGMV logits (+ K 草稿)
    Note over Sampler: GrammarBitmaskFsm + 无损拒绝采样
    Sampler-->>KvPool: 拒绝时返回 KvRewindReceipt (原子回滚)
    Sampler-->>Client: 32B TokenStreamFrame + HdrHistogram
```

:::steps
#### 1. 加载模型拓扑、权重与分词器
通过 `HfConfig::from_json_str` 解析 `config.json`，使用 `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)` 构建冻结 `BuiltArchitecture`（`NetRegistry`、64B `ModelConfig`、`ModelInstance`、`PathRegistry`、`WeightKeyMapper`）。内存映射 Safetensors/GGUF 权重、校验 `Blake2b256` 摘要并加载原生分词器。

#### 2. 绑定精度规则与多 LoRA 适配器
在 `PrecisionMapManager` 中绑定通配符量化规则，并在 `AdapterBank` 中注册租户适配器。`MultiLoraBatchDispatcher` 固定不可变 `Arc<AdapterOverlayBinding>` 快照，按 `adapter_slot_id` 将批次 token 分组为 48B GPU POD `SgmvSegmentEntry` 描述符（`SgmvBatchDescriptor`）；`WeightHotSwapCoordinator` 则经由 48B `WeightSwapReceipt`（内嵌 24B `HalEventToken`）原子热替换基座权重。

#### 3. 准入控制、前缀复用与分块 Prefill
`AdmissionGovernanceController::admit` 执行 48B `TenantSlaPolicy` WFQ 预算（`ttft_slo_us`、`tpot_slo_us`、`max_in_flight_reqs`、`max_tokens_per_sec`、`max_kv_pages`、`fair_share_weight`、`priority_tier`）。`PrefixRadixCache::match_prefix` 命中四元组 `(tokens, adapter_slot_id, ModalityHash, kv_precision)` 缓存页即可跳过 Prefill；`ContinuousBatchScheduler::plan_next_step` 混排分块 Prefill（48B `TokenBudgetPlanner`）与 Decode token，并在 `PreemptionCoordinator` 抢占活跃序列前优先回收空闲的 Priority-8 前缀页（`RadixEvictionGuard`）。

#### 4. 分页解码、投机校验与流式输出
在 `PagedKvPool`（48B `KvBlockQuantDesc`、`PageLeaseGuard`）上执行 1× 冻结基座前向（Decode 走 `DecodeGraphBucketRunner` CUDA Graph 分桶，变长 Prefill 走 `flash_attn_varlen`）与 SGMV 适配器增量。经 `GrammarBitmaskFsm`（32× `BitPackedWord`）、`LogitProcessorChain`（`NoRepeatNGramLogitsProcessor`、`Typical`/`Epsilon`/`Eta` warper）、`StatelessTokenSampler`（`Philox4x32`）、`StopCriteriaEvaluator` 与流式 UTF-8 `ByteVocabDetokenizer` 生成 32B `TokenStreamFrame` 输出到 `ServingTransportPort`，同时写入无锁 `LiveTelemetrySidecar`（`LockFreeHdrHistogram` + `BoundedTelemetryRing` + `ServingSloSnapshot`）。
:::

### 精确无损拒绝采样保证

给定 $K$ 个草稿 token $x_1, \dots, x_K \sim q(x)$ 以及单次批量目标前向得到的 $p(x_1), \dots, p(x_{K+1})$，从 `Philox4x32` 无状态采样 $u_i \sim \text{Uniform}(0, 1)$，当且仅当满足下式时接受 $x_i$：

$$
u_i \le \min\!\left(1,\, \frac{p(x_i)}{q(x_i)}\right)
$$

在首个被拒位置 $j$，从残差分布 $\text{norm}(\max(0,\, p(x) - q(x)))$ 采样修正 token，并将 `KvCacheManager`（32B `KvRewindReceipt`）与 `PagedStatePool`（SSM/SNN CoW 状态）原子回滚至位置 $j$。最终输出分布与纯目标模型采样在数学上完全等价。

---

## 3. 硬件后端选择与权衡

SynOP 将保留梯度的训练态与纯推理态严格隔离，使推理二进制零优化器负担并平滑路由至六种硬件后端。

:::compare
@col a 训练引擎（`synop-autograd`）
- **状态管理**：在 `Tape` 上保留前向激活以支持 VJP/JVP/IFT/ODE 反向传播，并分配 1×–2× 优化器动量（`AdamW`、`Muon`、`Lion`）。
- **权重变更**：严格经由 `VerifiedGrads` 有限性校验更新分片权重（`synop-dist` FSDP2/TP/CP/EP/PP）。
- **服务交接**：通过无饥饿 `WeightHotSwapCoordinator`（`WeightSwapReceipt`）将新权重热发布到在线推理服务。

@col b 纯推理引擎（`synop-serve`）
- **不变量（`INV-5`）**：零训练循环、零 autograd tape、零优化器、零硬编码设备分支。
- **内存架构**：不可变 mmap `WeightBank`、$O(1)$ CoW `StateBank`、零碎片 `PagedKvPool` 与 Priority-8 `PrefixRadixCache`。
- **吞吐能力**：连续迭代批处理、SGMV 多 LoRA、8 种投机策略、分离式 Prefill/Decode 与 6 种部署范式（`PipelineRegistry`）。
:::

:::cards
@card [CUDA / ROCM] 数据中心与工作站 GPU
动态 `libcuda`/`libamdhip64` 分发，支持 FlashAttention 1–4（`wgmma`/`tcgen05`）、FP8/NVFP4 Tensor Core、`DecodeGraphBucketRunner` CUDA Graph 分桶以及 RDMA/NVLink 分离式 KV 流传输。

@card [CPU] 并行 CPU 与边缘主机
零 OpenMP `CpuWorkStealingPool` + AVX2/AVX-512/NEON `SimdKernelVTable`，直接基于 mmap 原地执行 GGUF（`Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`）GEMV。

@card [METAL] Apple Silicon UMA
M1–M4 4 级统一内存零拷贝缓冲区、3 级 AOT Metallib 缓存与 `MTLSharedEvent` 同步，打包为单一零依赖二进制。

@card [VULKAN / TPU / OOT] 移动端、Cloud TPU 与 NPU
面向 Android/桌面/UE5/Unity（`InMemoryFrameTransport`）的 Vulkan 1.3 SPIR-V + Timeline Semaphores、面向 Cloud TPU v4–v6e 的 OpenXLA PJRT（`libtpu.so`），以及面向自定义 NPU 的开放 `HalDeviceRegistry`（`OOT_BASE`）。
:::

---

## 4. 可运行的推理与多 LoRA 示例

切换标签页查看覆盖分页 KV 分配、四元组前缀缓存、模型配方加载、原生分词、多 LoRA 调度与 SLA 治理的 Python 与 Rust 实战代码。

:::tabs group=serve
@tab [py-serve] Python：分页 KV、基数缓存与采样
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

@tab [py-model] Python：加载模型配方与原生分词器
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

# 2. Load a native Rust tokenizer directly from HF tokenizer.json (zero external crate deps)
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

@tab [rs-serve] Rust：ServingEngine、多 LoRA 与 SLA 治理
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
:::

---

## 5. 深度参考

:::details 31+ 内置模型配方与 6 种推理服务范式
### 全部 31+ 内置模型配方（`ArchitectureRegistry::with_builtins()`）

通过零外部 Crate 的 RFC 8259 JSON 解析器（`HfConfig::from_json_str`）覆盖 35+ HuggingFace `model_type`：

| 模态 / 范式 | 内置配方结构体（`synop_model::recipe`） | 支持的模型家族（`model_type`） |
| :--- | :--- | :--- |
| **自回归 LLM 与前沿架构** | `CausalGqaDecoderRecipe`、`DeepSeekMlaRecipe`、`DeepSeekV4Recipe`、`Qwen4FrontierRecipe`、`KimiK3Recipe`、`RaonHelmertMhcRecipe`、`NemotronLatentMoeRecipe`、`MiniMaxM4Msa2Recipe`、`LoopedTransformerRecipe`、`MultilingualEncoderRecipe`、`MultilingualEncDecRecipe` | Llama 1–4、Qwen 2–4、Mistral、Mixtral、Gemma 1–3、GPT-2/NeoX、Phi、DeepSeek V2/V3/V4（MLA + MoE）、KRAFTON Raon（mHC Helmert）、Kimi-K3、Nemotron Latent MoE、MiniMax MSA-2、BERT/XLM-R/BGE/T5 |
| **线性、SSM 与混合序列** | `HybridSsmRecipe`、`LinearAttentionHybridRecipe`、`TttTitansRecipe`、`HNetRecipe` | Mamba、Mamba-2（SSD）、RWKV-7、Gated DeltaNet / KDA、混合 Transformer-SSM、TTT-Linear / Titans、H-Net 动态分块 |
| **视觉与多模态** | `ConvNeXtVisionRecipe`、`MultimodalVlmRecipe` | ConvNeXt、ViT、DINOv2、SigLIP、CLIP、VLM（`EncoderProjectorBridge`）、Deformable DETR |
| **扩散、流与离散 DLM** | `DiffusionFlowDiTRecipe`、`LLaDARecipe`、`TiDARRecipe`、`DiffusionGemmaRecipe` | DiT、Flux、SD3 / Rectified Flow、Wan Video DiT、LLaDA、TiDAR（单遍混合 AR/扩散）、Diffusion-Gemma |
| **音频与语音** | `ConformerAudioRecipe`、`RnntConformerAsrRecipe` | Whisper、Conformer-ASR、RNN-T 流式换能器、多码本音频 Codec-LM（RVQ/FSQ） |
| **世界模型与具身 AI / 机器人** | `WorldModelRecipe`、`PhysicalVlaRecipe` | Cosmos / Genie / DIAMOND / V-JEPA2-AC 世界模型、带 `ActionSafetyBounds` 的 VLA 策略 |
| **3D、科学计算与神经形态** | `GaussianSplatting3dRecipe`、`InstantNgpNerfRecipe`、`Fno2dPdeRecipe`、`GraphTransformerGpsRecipe`、`SpikformerRecipe`、`AelifNeuromorphicRecipe` | 3DGS、Instant-NGP HashGrid NeRF、FNO-2D PDE 求解器、GPS 等变图 Transformer、Spikformer、AELIF SNN |

### 全部 6 种推理服务范式（`PipelineRegistry` 与 `ServingPipeline`）

| # | 推理范式 | 内置流水线 / 原语 | 部署配方 |
| :-: | :--- | :--- | :--- |
| **1** | **自回归 Token 流式生成** | `AutoregressivePipeline`、`ContinuousBatchScheduler`、`PagedKvPool`、`PrefixRadixCache`、`SpeculativeDecodeCoordinator` | 支持分块 Prefill（`TokenBudgetPlanner`）、FP8/BF16 分页 KV、前缀缓存与 `MtpChain`/`DSparkConfidence` 的 LLM/VLM 服务。 |
| **2** | **迭代去噪 / 流匹配与离散 DLM** | `DenoisingFlowPipeline`（`NoiseFlowScheduler`、`DenoisingTrajectorySlot`）、`DiscreteDiffusionPipeline`（`LLaDA`/`TiDAR`） | DiT、Flux、SD3、DMD2/sCM 1–4 步生成器；跨批量 CFG 步为每个请求固定 `Philox4x32` 种子。 |
| **3** | **音频、世界推演与实时控制** | `AutoregressivePipeline`、`WorldRolloutPipeline`、`RealtimeControlPipeline`（`ActionSafetyBounds` + NaN 急停） | Whisper/Conformer-RNNT 语音识别、Cosmos/Genie 推演，或带微秒截止期限 SLA 的 10–500 Hz 机器人 VLA 控制循环。 |
| **4** | **Embedding 与重排批处理** | `EncoderPipeline`（`MeanPool` / `ClsPool` / `LastTokenPool` + L2 归一化） | BERT、XLM-R、BGE、E5 双向编码器；设置 `total_blocks = 0` 并最大化 `flash_attn_varlen` 变长紧缩批处理。 |
| **5** | **分离式 Prefill / Decode** | `DisaggregatedKvTransferPort`、`DisaggConfig`、`DisaggRole::{Prefill,Decode}`、`KvTransferBackend`、`CoalescedPageRun`（32B）、`VerifiedRemoteSlabGrant`、`handle_peer_abort`（`PeerAbortReport`） | 计算密集的 Prefill 池通过 RDMA/NVLink/IPC/InProcess 向显存带宽密集的 Decode 池流式传输合并 KV 页段；对端宕机时确定性回收 `InFlightKvTransfer` 租约。 |
| **6** | **边缘 / 移动端 / 游戏单二进制** | `GgufWeightSource`（`Q4_0`/`Q4_K`）、`ServingEngine`、`InMemoryFrameTransport`（32B `TokenStreamFrame`） | 在 CPU AVX2/NEON、Apple Metal UMA、Android AAR、iOS XCFramework、Unity UPM 与 UE5（`-fno-exceptions -fno-rtti`）上运行零依赖单二进制。 |
:::

:::details 硬件 HAL 后端矩阵（CPU / CUDA / ROCm / Metal / Vulkan / TPU / OOT）
`synop-serve` 中的全部推理代码均与硬件无关；`synop-hal` 在运行时通过 `DynamicLib` 动态探测厂商驱动，并经由 24 字节 POD `HalEventToken` 协调跨设备缓冲区交接。

| 后端 | 硬件覆盖 | 推理运行时亮点 |
| :--- | :--- | :--- |
| **并行 CPU** | x86_64（AVX2+FMA/AVX-512）、ARM64（NEON） | 零 OpenMP `CpuWorkStealingPool`、BLIS GEMM、原地 GGUF `Q4_0`/`Q4_K`/`Q8_0` GEMV、NUMA 固定 slab。 |
| **NVIDIA CUDA** | `SM70`..`SM121`（Volta → Blackwell `SM100`/`SM120`） | FA1–FA4（`wgmma`/`tcgen05`）、FP8/NVFP4 Tensor Core、`DecodeGraphBucketRunner` 私有池 CUDA Graphs、`CudaVmmService`、`CudaGreenContextCarveout`。 |
| **AMD ROCm / HIP** | CDNA2/3（MI250/MI300）、RDNA3/4 | 动态 `libamdhip64` + `libhiprtc` JIT（`HiprtcCompiler`），原生 `F8E4M3FNUZ`/`F8E5M2FNUZ` FP8 支持。 |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | 4 级 UMA 零拷贝主机/GPU 缓冲区、3 级 AOT Metallib 缓存、`MTLSharedEvent`。 |
| **Vulkan 1.3** | 桌面端、Android、嵌入式 GPU | 面向游戏引擎与移动端的 SPIR-V 计算着色器、`VkFence` 与 Timeline Semaphores。 |
| **Google TPU（`PJRT`）** | Cloud TPU v4/v5e/v5p/v6e | 直连 OpenXLA PJRT C API（`libtpu.so` / `PJRT_PLUGIN_PATH`、`PjrtProgram`）。 |
| **边缘 NPU 与 OOT** | 自定义 NPU 与神经形态加速器 | 无需改动 SynOP 核心即可通过开放 `HalDeviceRegistry`（`DeviceKind::OOT_BASE`）接入。 |
:::

:::details 推理核心特性：投机解码、SGMV 多 LoRA 与 KV 缓存容量估算
### 8 种内置投机解码策略（`SpecDraftStrategy`）

| 策略 | 额外参数 / 显存 | 需要独立草稿权重？ | 最佳负载与批大小区间 |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | 极小门控 RNN 草稿器（`DSparkConfidenceDrafter`） | 是 | 交互对话（`batch 1–16`）；`HardwareAwareConfidenceScheduler` 根据屋顶线与置信度自适应调整 $K$。 |
| **`DFlashBlockDiffusion`** | 轻量非因果块预测头（`DFlashBlockDiffusionDrafter`） | 是 | 推理 / 长思维链，8–16 个并行草稿 token 摊销大目标权重访存。 |
| **`MtpChain`** | 原生 MTP 预测头（`MtpModuleChain` / `MtpDepthHead`） | 否 | 基座权重自带 MTP 头（DeepSeek-V3 / Raon）时的零配置加速。 |
| **`TiDarSelfDraft`** | 0 额外参数 | 否 | 混合 AR/扩散模型（`TiDARRecipe`），单遍同时校验前块并草拟下块。 |
| **`DraftModel`** | 小型配套模型（如 70B 配 1B） | 是（同分词器） | 经典的同族小模型投机解码。 |
| **`EagleTree` / `MedusaHeads`** | 特征级树 / 多预测头（`SpecTreeCandidate`） | 是 | 低温度代码/数学任务的树状并行校验。 |
| **`PromptNgram`** | 0 额外参数 | 否 | 代码编辑、RAG 摘要与改写等频繁复用提示词片段的场景。 |

### SGMV 多 LoRA 执行

`MultiLoraBatchDispatcher` 对连续批次中的所有租户仅执行 1× 共享冻结基座 GEMM，再按每个 `SgmvSegmentEntry`（48B GPU POD）原地叠加低秩增量：

$$
\Delta W \cdot x = \frac{\alpha}{r}\, B(A \cdot x)
$$

### KV 缓存显存对比：MHA vs GQA-8 vs 吸收式 MLA

参考模型：64 层、`hidden_size = 5120`、`head_dim = 128`、`BF16` KV（2B/元素）、32,768 token 上下文：

| 注意力架构 | 推理内核（`synop-compute`） | KV 字节 / Token / 层 | 总 KV 显存（1 序列 @ 32k） | 48 GB 并发 32k 序列数 |
| :--- | :--- | :--- | :---: | :---: |
| **标准 MHA**（40 KV 头） | `paged_attention_splitk` | $2 \times 40 \times 128 \times 2\text{B} = 20{,}480\text{ B}$ | **42.9 GB** | 1 条 |
| **GQA-8**（8 KV 头，如 Llama-3） | `paged_attention_splitk` | $2 \times 8 \times 128 \times 2\text{B} = 4{,}096\text{ B}$ | **8.59 GB** | 5 条 |
| **吸收式 MLA**（$d_c = 512$, $d_{\text{rope}} = 64$） | `absorbed_mla_paged_attention` | $(512 + 64) \times 2\text{B} = 1{,}152\text{ B}$ | **2.42 GB** | **19 条**（GQA 的 3.6×） |
| **吸收式 MLA + FP8 KV**（1B/元素） | `absorbed_mla_paged_attention` | $(512 + 64) \times 1\text{B} = 576\text{ B}$ | **1.21 GB** | **39 条** |

针对超长稀疏上下文（`MSA-2`），`OffloadedSparseKvPrefetcher` 通过 `LookaheadPrefetchTicket` 异步预取主机冷页（`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`）。

### KV 池容量逐步估算公式

$$
\text{KV\_Budget\_Bytes} = \text{Total\_GPU\_VRAM} - \text{Model\_Weight\_Bytes} - \text{LoRA\_Bank\_Bytes} - \text{Headroom}_{\text{(2--4 GB)}}
$$

$$
\text{Block\_Bytes}_{\text{GQA}} = 2 \cdot L \cdot P \cdot H_{\text{kv}} \cdot D_{\text{head}} \cdot B_{\text{dtype}}, \qquad
\text{Block\_Bytes}_{\text{MLA}} = L \cdot P \cdot (d_c + d_{\text{rope}}) \cdot B_{\text{dtype}}
$$

$$
\text{total\_blocks} = \left\lfloor \frac{\text{KV\_Budget\_Bytes}}{\text{Block\_Bytes}} \right\rfloor, \qquad
\text{max\_kv\_tokens\_pool} = \text{total\_blocks} \times P
$$

*算例（RTX 6000 Ada 48 GB，8B BF16 GQA-8，$L = 32$，$H_{\text{kv}} = 8$，$D_{\text{head}} = 128$，$P = 16$，BF16 KV）*：
- `16 GB` 权重 + `4 GB` 余量后剩余 `28 GB` KV 预算。
- $\text{Block\_Bytes}_{\text{GQA}} = 2 \times 32 \times 16 \times 8 \times 128 \times 2\text{B} = 2{,}097{,}152\text{ B}$（**2 MiB/页**）。
- `total_blocks` $= 28\text{ GiB} / 2\text{ MiB} = 14{,}336$ 页 → **229,376 并发 KV token**（支持 56 名 4k 并发用户；开启 FP8 KV 后超 110 名）。将 `PrefixRadixCache` 的 `max_cached_pages` 设为 `total_blocks` 的 25–50%，并监控 `ServingEngine::slo_snapshot()["kv_used_pages"]` 与 `PrefixCacheMetrics`。
:::

:::details 诊断、生产调优与排查手册
### 生产配置调优建议

| 参数 | 推荐起点 | 调优权衡 |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16`（偏 Decode）/ `32`（长上下文 Prefill） | 页越小尾部浪费越少、前缀命中率越高；页越大越利于 `paged_attention_splitk` 访存合并。 |
| **KV 精度（`KvBlockQuantDesc`）** | 基线用 `BF16` → ≥32k 上下文切 `FP8`（`E4M3FN`） | KV 显存减半、并发翻倍；上线前先验证大海捞针困惑度。 |
| **分块 Prefill（`TokenBudgetPlanner`）** | `1024–2048` tokens/步（交互）/ `4096+`（离线批处理） | 预算越小长提示词下 p99 TPOT 越稳；预算越大 Prefill 算力利用率越高。 |
| **`max_cached_pages`（`PrefixRadixCache`）** | `PagedKvPool` 总块数的 `25–50%` | 可放心设大：Priority-8 驱逐会在抢占活跃序列前优先回收空闲前缀页。 |
| **投机前瞻（`max_draft_tokens`）** | `4–6`（`MtpChain`/`DSparkConfidence`）/ `8–16`（`DFlashBlockDiffusion`） | 小批次（1–8）调大；批次 ≥32 时用 `HardwareAwareConfidenceScheduler` 自动门控。 |
| **CUDA Graph 分桶（`DecodeGraphBucketRunner`）** | 2 的幂次（`1, 2, 4, 8, 16, 32, 64`） | 消除小批次 Decode 的 CPU 启动税，同时限制私有池虚拟地址占用。 |

### 常见推理故障排查手册

| 现象 | 常见根因 | `synop-serve` 对应修复 |
| :--- | :--- | :--- |
| **KV 池 OOM / 抢占激增** | `PagedKvPool` 偏小，或中断流泄漏 `PageLeaseGuard`。 | KV 改用 `FP8`（或 MLA `absorbed_mla_paged_attention`），在 `TenantSlaPolicy` 中限制单租户 `max_kv_pages`，并核查流释放后 `KvCacheManager::used_pages` 归零。 |
| **Prefill 尾延迟（p99 TTFT 飙升）** | 未分块的数千 token 提示词阻塞 Decode，或前缀缓存未命中。 | 开启分块 Prefill（`TokenBudgetPlanner` `1024–2048`），查看 `PrefixCacheMetrics`，并将静态系统提示词对齐至 `page_size_tokens` 边界。 |
| **LoRA 秩 / 适配器槽位不匹配** | 未注册 `adapter_slot_id`，或秩 $r$ 超出调度器分段缓冲区。 | 检查 `MultiLoraBatchDispatcher` 活跃槽位，确认 `AdapterId::as_overlay_tag()` 与已加载 `AdapterLayerWeights` 匹配，调高 `max_active_adapters_per_batch`。 |
| **投机接受率偏低（< 40%）** | 草稿/目标分布偏移、高温度（$T > 1.0$）或大批次算力饱和。 | 启用 `HardwareAwareConfidenceScheduler`（`DSparkConfidence`），切换同分布 `MtpChain`/`DFlashBlockDiffusion`，或在批次超过 32 时关闭投机。 |
| **前缀缓存抖动（命中率 0%）** | 动态时间戳/UUID 放在 token 0，或 `ModalityHash`/`adapter_slot_id` 不一致。 | 将动态元数据移至提示词**末尾**以保持静态指令前缀对齐；核查 `modality_hash` 输入的确定性。 |
| **宕机后分离池卡死** | Prefill/Decode 对端断连后残留未关闭的远端 KV 租约。 | 将传输健康探针接入 `DisaggregatedKvTransferPort::handle_peer_abort`，检查 `PeerAbortReport` 并回收孤立的 `InFlightKvTransfer` 页。 |

### 快速验证清单（Layer 4–5）

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```
:::

---

**下一步**：查阅 [08 — 多语言互操作与游戏/移动端引擎](08-polyglot-interop-and-engines.md) 获取 C99/C++20、C#/.NET/Unity、TypeScript、Java/Kotlin 及 Android/iOS 推理绑定；查阅 [05 — 通用强化学习与后训练](05-universal-rl-and-post-training.md) 了解如何将 RL 后训练权重热更新到 `ServingEngine`。
