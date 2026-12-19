# 04 — Models & High-Throughput Serving (`synop-model` & `synop-serve`)

Layers 4 and 5 assemble Layer 3 neural building blocks into **31+ production model architectures** (`synop-model`) and execute them inside a pure-Rust, zero-external-dependency serving engine (`synop-serve`) across **6 inference paradigms**. Both crates enforce strict architectural separation (`INV-5`): **zero training loops, zero optimizers, and zero hardcoded device branches**, so the exact same serving code runs identically on CPU, NVIDIA GPUs, Apple Metal UMA, Vulkan, and Out-of-Tree (OOT) accelerators.

---

## 1. Layer 4 — Model Organization & Runtime State (`synop-model`)

### 1.1 Strict 3-Way Separation: Topology vs. Weights vs. CoW Runtime State

Conventional ML codebases glue graph structure, weight tensors, KV caches, and LoRA patches onto one mutable `nn.Module` object — making beam search, multi-tenant adapters, and zero-downtime weight reloads error-prone. `synop-model` splits every model into **six orthogonal subsystems** (all `#![forbid(unsafe_code)]`):

| Subsystem | Core Types | Responsibility |
| :--- | :--- | :--- |
| **1. Frozen Topology** (`topology`) | `NetRegistry`, `ModelConfig` (64B), `ModelInstance`, `PathRegistry`, `ModelGraphBuilder` | Immutable multi-subnet DAG (e.g., `VisionEncoder → Projector → CausalDecoder`) with canonical `ParamPathId` paths and `PortEdgeBinding`s. |
| **2. Zero-Copy Weights** (`weights`) | `WeightBank`, `ShardedWeightManifest`, `SafetensorsWeightSource`, `GgufWeightSource`, `AliasGroupVerifier` | Memory-mapped weight bindings with ZIP-slip shard protection, tied-weight verification, and zero-copy `WeightBufferView`s. |
| **3. CoW Runtime State** (`state`) | `ModelStateContainer`, `StateBank`, `StateEpochStamp` (32B), `StateBranchId` | Pure functional Copy-on-Write (`Arc`) state container with **O(1) `fork_branch`** across 4 core slots (`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`) plus trajectory slots (`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`). |
| **4. Precision SSOT** (`precision`) | `PrecisionMapManager`, `PathPrecisionEntry` (64B), 14 `QuantRecipePreset`s, `KvCachePrecisionSpec` | Per-glob mixed-precision & quantization rules (`PathGlobMatcher`), `QatStePolicy`, and `GATE-07` FP32 coordinate enforcement. |
| **5. Lock-Free Adapters** (`adapter`) | `AdapterBank`, `AdapterId`, `AdapterOverlayBinding`, `ParamTransform` | Hot-swappable `LoRA`, `DoRA`, `QLoRA`, and `Steering` overlays + orthogonal `WeightNorm`/`SpectralNorm`/`SemiStructured2To4` transforms with **0 bytes of base-weight duplication**. |
| **6. Modality & Integrity** (`modality`, `blake2b`) | `ModalityRouter`, `ModalityHash` (32B RFC 7693 `Blake2b256`), `ModalitySpanHeader` (48B), `ActionSafetyBounds` | Content-addressed hashing for multimodal prefix caching and hardware-safe clamping (`GATE-07` FP32 enforcement for 3D point clouds, voxels, and robotic action chunks). |

> **Why O(1) CoW `fork_branch` matters**: During Tree-of-Thought search, Monte Carlo rollouts, or beam search, cloning a 4 GB KV cache or recurrent SSM state would saturate memory bandwidth. `StateBank::fork_branch` increments an `Arc` reference count in nanoseconds; physical pages are copied only when a child branch diverges and writes a new token.

#### How Precision, Integrity, and Adapters Compose Without Copying Weights

1. **`PrecisionMapManager` & 14 `QuantRecipePreset`s**: Instead of scattering `.to(bf16)` calls through model code, Layer 4 binds every `ParamPathId` to a 64-byte **`PathPrecisionEntry`** (forward dtype, accumulation dtype, weight storage format, and KV cache dtype). `PathGlobMatcher` lets you write declarative rules (e.g., `"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`, while `GATE-07` unconditionally pins 3D coordinates and robotic action chunks to `F32`).
2. **RFC 7693 `Blake2b256` Integrity & `ModalityHash`**: Both weight shards and multimodal payloads (images, audio frames, 3D point clouds) are fingerprinted via pure-Rust `Blake2b256` into 32-byte digests. Any silent bit-flip in a checkpoint or mismatched image tensor produces a distinct hash before a single kernel launches.
3. **Zero-Copy `AdapterBank` & `ScopedAdapterOverlay`**: Fine-tuned `LoRA`, `DoRA`, `QLoRA`, and `Steering` adapters live in a lock-free snapshot bank indexed by `AdapterId`. Attaching an adapter to a forward pass creates a `ScopedAdapterOverlay` (`INV-5`: **0 bytes of base-weight copy**), and orthogonal `ParamTransform`s (`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`) compose cleanly on top.

### 1.2 All 31+ Built-In Model Recipes (`ArchitectureRegistry::with_builtins()`)

`ArchitectureRegistry::with_builtins()` ships **31 concrete `ModelArchitectureRecipe` implementations** covering 35+ HuggingFace `model_type`s via a zero-crate RFC 8259 JSON parser (`HfConfig::from_json_str`):

| Modality / Paradigm | Built-In Recipe Structs (`synop_model::recipe`) | Supported Model Families (`model_type`) |
| :--- | :--- | :--- |
| **Autoregressive LLMs & Frontier** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1/2/3/4, Qwen 2/2.5/3/4, Mistral, Mixtral, Gemma 1/2/3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **Linear, SSM & Hybrid Sequence** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, Hybrid Transformer-SSM, TTT-Linear / Titans, H-Net dynamic chunking |
| **Vision & Multimodal** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, Vision-Language (`VLM` with `EncoderProjectorBridge`), Deformable DETR |
| **Diffusion, Flow & Discrete DLM** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR (1-pass hybrid AR/diffusion), Diffusion-Gemma |
| **Audio & Speech** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, RNN-T Streaming Transducers, Multi-Codebook Audio Codec-LMs (RVQ/FSQ) |
| **World & Physical AI / Robotics** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Cosmos / Genie / DIAMOND / V-JEPA2-AC world models, VLA robotic policies with `ActionSafetyBounds` |
| **3D, Scientific & Neuromorphic** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, Instant-NGP HashGrid NeRF, FNO-2D PDE solvers, GPS Equivariant Graph Transformers, Spikformer, AELIF SNN |

### 1.3 Step-by-Step: Loading Checkpoints & Native Rust Tokenizers

Every checkpoint load follows a **zero-pickle, 4-step verification pipeline**:

1. **Parse `config.json` & build frozen topology**: Call `HfConfig::from_json_str` and `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)` to produce a `BuiltArchitecture` with canonical `ParamPathId`s and a `WeightKeyMapper` that maps HuggingFace/GGUF tensor names to SynOP paths.
2. **Memory-map weights safely**:
   - **Safetensors v1**: Open single or sharded `.safetensors` files via `ShardedWeightManifest` + `SafetensorsWeightSource`. Every shard filename passes `synop_hal::PathNormalizer` (blocking `../` ZIP-slip traversal), and every tensor slice is bounds-checked and optionally verified finite.
   - **GGUF v3**: Open quantized `.gguf` files via `GgufWeightSource` (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `BF16`, `F16`, `F32`). Blocks stay packed in place inside `WeightBank` — no upfront float32 expansion.
3. **Verify integrity & attach optional adapters**: Compute a 32-byte RFC 7693 `Blake2b256` digest over checkpoint headers/tensors, verify tied weights via `AliasGroupVerifier`, and register LoRA/DoRA adapters into `AdapterBank` without touching base weight buffers.
4. **Load a native zero-crate tokenizer**: `TokenizerLoader` / `TokenizerRegistry` natively parses HuggingFace `tokenizer.json` for all three major algorithms:
   - **`ByteLevelBpeTokenizer`** (GPT-2/Llama-3/Qwen/DeepSeek, using `gpt2_byte_to_unicode`)
   - **`WordPieceTokenizer`** (BERT/BGE/E5, `##` continuation prefixes)
   - **`UnigramTokenizer`** (SentencePiece / T5 / Gemma / XLM-R Viterbi segmentation)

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

## 2. Layer 5 — Production Serving Engine (`synop-serve`)

`synop-serve` orchestrates incoming requests through a deterministic, lock-free pipeline designed to maximize GPU/CPU utilization while holding strict TTFT (Time-To-First-Token) and TPOT (Time-Per-Output-Token) latency SLOs.

```mermaid
flowchart LR
    REQ["Incoming Requests<br/>(Text / Image / Video / Audio)"] --> SCH["Continuous Batching<br/>Scheduler"]
    SCH --> RAD["Prefix Radix Cache<br/>(Shared Prompt KV)"]
    SCH --> PKV["Paged KV Block Allocator<br/>(Zero Fragmentation)"]
    SCH --> LORA["Multi-LoRA Router<br/>(Per-Request Adapters)"]
    RAD & PKV & LORA --> EXEC["Execution Engine<br/>(Prefill / Decode / Disaggregated)"]
    EXEC --> SPEC["Speculative Verifier<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["Streaming Output + Telemetry"]
```

### 2.1 Continuous Batching Scheduler (`core::sched` & `exec::gov_and_transport`)

Static batching forces fast requests to wait for the longest sequence in a batch, wasting 50–80% of accelerator FLOPs. `ContinuousBatchScheduler` schedules at **iteration (token-step) granularity**:

- **Chunked Prefill via 48B `TokenBudgetPlanner`**: Splits long prompts (e.g., 16k tokens) into bounded chunks (e.g., 512–2048 tokens) and packs them alongside active decode tokens inside a single `StepSchedulePlan`. This prevents a single huge prompt from stalling decode TPOT for every other user.
- **Preemption (`PreemptionCoordinator`)**: When KV pages run low, low-priority sequences are preempted using a configurable `PreemptionPolicy` (swap pages to host RAM or recompute on resume) rather than crashing the batch with OOM.
- **Multi-Tenant SLA Governance (`AdmissionGovernanceController`)**: Enforces exact **48-byte `TenantSlaPolicy`** budgets (`ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, Weighted Fair Queuing `fair_share_weight`, and `priority_tier`).

### 2.2 Paged KV Cache & MLA Memory Savings Math (`core::kv` & `offload_kv`)

Instead of reserving a contiguous `[max_seq_len]` KV buffer per request (which wastes 60–80% of VRAM to internal/external fragmentation), **`PagedKvPool`** slices VRAM into fixed-size physical blocks described by **`KvBlockQuantDesc`** (48B, supporting `F32`, `BF16`, `F16`, `FP8`, and quantized KV). **`KvCacheManager`** maps each sequence's logical positions to physical `PagedBlockId`s through a `PagedKvBlockTable` protected by RAII **`PageLeaseGuard`**s (preventing use-after-free during async decode or speculative rewind via 32B **`KvRewindReceipt`**).

#### Concrete Memory Math: Standard GQA vs. Absorbed MLA Paged Attention

Consider a 64-layer model with `hidden_size = 5120`, `head_dim = 128`, `BF16` KV cache (2 bytes/elem), and a **32,768-token context**:

| Attention Architecture | Serving Kernel (`synop-compute`) | KV Bytes / Token / Layer | Total KV RAM (1 seq @ 32k) | Concurrent 32k Seqs in 48 GB KV Pool |
| :--- | :--- | :--- | :---: | :---: |
| **Standard MHA** (`40` KV heads) | `paged_attention_splitk` | `2 × 40 × 128 × 2B = 20,480 B` | **42.9 GB** | 1 seq |
| **GQA-8** (`8` KV heads, e.g., Llama-3) | `paged_attention_splitk` | `2 × 8 × 128 × 2B = 4,096 B` | **8.59 GB** | 5 seqs |
| **Absorbed MLA** (`d_c = 512`, `d_rope = 64`, DeepSeek V2/V3/V4) | `absorbed_mla_paged_attention` | `(512 + 64) × 2B = 1,152 B` | **2.42 GB** | **19 seqs** (3.6× over GQA, 17.8× over MHA) |
| **Absorbed MLA + FP8 KV** (`1B` / elem) | `absorbed_mla_paged_attention` | `(512 + 64) × 1B = 576 B` | **1.21 GB** | **39 seqs** |

For ultra-long sparse contexts (`MSA-2`), **`OffloadedSparseKvPrefetcher`** asynchronously stages cold KV pages (`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`) from host RAM ahead of attention using lookahead tickets (`LookaheadPrefetchTicket`).

### 2.3 Prefix Radix Cache (`core::prefix_radix`)

Shared system prompts, tool schemas, few-shot exemplars, and Tree-of-Thought branches often account for 70–95% of prompt tokens. **`PrefixRadixCache`** stores completed KV pages in a radix trie keyed by a **collision-proof 4-tuple `RadixEdgeKey`**:

1. **Token ID chunk** (exact page-aligned token slice)
2. **`adapter_slot_id`** (prevents LoRA adapter A from ever leaking cached KV states into adapter B)
3. **32-byte `ModalityHash` (BLAKE2b-256)** (prevents two different images/audio clips that share identical `<image>` placeholder tokens from colliding!)
4. **KV precision / quantization tag**

Under memory pressure, **`PrefixRadixCache`** carries **OOM eviction priority 8 (evicted FIRST)** via **`RadixEvictionGuard`** — unreferenced cached prefix blocks are reclaimed immediately before any active request is ever preempted.

### 2.4 Multi-LoRA Hot-Swapping & Starvation-Free Weight Cutover (`exec::spec_and_lora`)

**`MultiLoraBatchDispatcher`** serves dozens of customer fine-tunes inside a **single continuous batch** with **0 bytes of base model duplication**:
1. Pins an immutable `Arc<AdapterOverlayBinding>` snapshot from Layer 4 `AdapterBank`.
2. Groups batch tokens by `adapter_slot_id` into exact **48-byte GPU POD `SgmvSegmentEntry`** descriptors (`SgmvBatchDescriptor`).
3. Executes **1× shared frozen base GEMM** (dense BF16/FP8 or quantized Q4/NVFP4) across the entire batch, then adds each segment's low-rank `LoRA` / `DoRA` / `Steering` delta (`ΔW·x = (α/r) · B(A·x)`).

When RL post-training or CI publishes new base weights, **`WeightHotSwapCoordinator`** atomically swaps the active generation (`WeightSwapReceipt`, 48B embedding a 24B `HalEventToken`) without dropping in-flight streams.

### 2.5 Speculative & Block-Diffusion Decoding (`exec::spec_and_lora` & `speculative_bridge`)

Autoregressive decode is memory-bandwidth-bound (reading tens of GB of weights to generate 1 token). **`SpeculativeDecodeCoordinator`** (and **`FrontierSpeculativeBridge`**) turns decode into a compute-bound batched verification step using any of **8 built-in `SpecDraftStrategy` modes**:

- **`DSparkConfidence`** (`L3 DSparkConfidenceDrafter` + `HardwareAwareConfidenceScheduler`): Semi-AR low-rank gated-RNN drafter that dynamically adjusts draft length `K` from hardware roofline + token confidence.
- **`DFlashBlockDiffusion`** (`L3 DFlashBlockDiffusionDrafter`): 1-pass non-causal block diffusion drafter with multi-layer target KV injection.
- **`MtpChain`** (`L3 MtpModuleChain`): DeepSeek-V3 / Raon native Multi-Token Prediction heads attached directly to the target trunk.
- **`TiDarSelfDraft`**: 1-pass hybrid causal-verify + bidirectional-draft inside a single forward pass.
- Classic **`DraftModel`**, **`MedusaHeads`**, **`EagleTree`**, and **`PromptNgram`** (lookup drafting for code/RAG edits).

#### Exact Lossless Rejection Sampling Guarantee

Given `K` draft tokens `x_1, …, x_K` sampled from draft distribution `q(x)` and a single batched target forward pass yielding `p(x_1), …, p(x_{K+1})`:
- For each position `i = 1..K`, draw a deterministic uniform `u_i ~ Uniform(0, 1)` from stateless **`Philox4x32`** (`StatelessTokenSampler`) and accept `x_i` iff `u_i <= min(1, p(x_i) / q(x_i))`.
- At the first rejection `j`, sample a residual correction token from `norm(max(0, p(x) - q(x)))` and **atomically rewind BOTH `KvCacheManager` (`KvRewindReceipt`) AND `PagedStatePool` (SSM/SNN CoW snapshot rollback)** back to position `j`.
- **Mathematical theorem**: The resulting token stream is **provably identical in distribution** to sampling from the target model alone — zero quality degradation, while yielding 2–4× higher decode throughput.

#### Choosing the Right Speculative Strategy (`SpecDraftStrategy`)

| Strategy | Extra Params / Memory | Needs Separate Draft Checkpoint? | Best Workload & Batch Regime |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | Tiny gated-RNN drafter | Yes (lightweight drafter) | General interactive LLM chat (`batch 1–16`); `HardwareAwareConfidenceScheduler` auto-adapts `K` per token. |
| **`DFlashBlockDiffusion`** | Lightweight non-causal block head | Yes (block diffusion drafter) | Reasoning / long CoT generation where 8–16 parallel draft tokens amortize heavy target weights. |
| **`MtpChain`** | Native MTP projection heads | No (shipped inside DeepSeek-V3 / Raon) | Zero-setup native speedup whenever the base checkpoint already includes `MtpDepthHead` weights. |
| **`TiDarSelfDraft`** | 0 extra params | No (self-drafts in 1 pass) | Hybrid AR/diffusion models (`TiDARRecipe`) verifying prior tokens while drafting the next block simultaneously. |
| **`DraftModel`** | Small companion model (e.g., 1B for 70B) | Yes (same tokenizer required) | Classic speculative decoding when a matching small sibling model exists in the same family. |
| **`EagleTree` / `MedusaHeads`** | Feature-level tree / multi-heads | Yes (trained heads) | High acceptance on low-temperature coding/math tasks via tree-structured verification (`SpecTreeCandidate`). |
| **`PromptNgram`** | 0 extra params | No | Code editing, RAG summarization, and document rewriting where output tokens copy spans directly from the prompt. |

### 2.6 Decoding Controls & Lock-Free Observability (`core::decode`, `exec::telemetry`)

- **Deterministic Sampling & Grammar Constraints**: `StatelessTokenSampler` (`Philox4x32` ensures batch-invariant outputs regardless of batch size), `LogitProcessorChain` (`NoRepeatNGramLogitsProcessor`, `TypicalLogitsWarper`, `EpsilonLogitsWarper`, `EtaLogitsWarper`), **32× `BitPackedWord` `GrammarBitmaskFsm`** for zero-overhead JSON/regex constrained decoding, `StopCriteriaEvaluator`, and streaming UTF-8 `ByteVocabDetokenizer`.
- **Zero-Lock Telemetry**: `LiveTelemetrySidecar` collects 256-bucket **`LockFreeHdrHistogram`** latency quantiles (p50/p95/p99 TTFT & TPOT) over a Vyukov MPSC **`BoundedTelemetryRing`** (32B `KvLayerTelemetryRec`) and exposes **`ServingSloSnapshot`** for autoscalers and `synop-inspect`.

### 2.7 Step-by-Step Trace: One Complete Engine Iteration

To see how all Layer 5 subsystems interlock without locks or stalls, trace a single millisecond-scale step inside `ServingEngine`:

1. **Admission & SLA Check**: Incoming requests enter `EngineCoreQueue` and pass `AdmissionGovernanceController::admit`, which enforces per-tenant `TenantSlaPolicy` WFQ weights, in-flight caps, and KV page ceilings (`FLAG_REJECT_ON_SLO_BREACH` or `FLAG_ALLOW_PREEMPT`).
2. **Prefix Radix Lookup**: For each newly admitted request, `PrefixRadixCache::match_prefix` walks the 4-tuple radix tree `(tokens, adapter_slot_id, mm_hash, kv_precision)` and attaches existing physical `PagedBlockId`s directly to the sequence's `PagedKvBlockTable` — skipping 100% of prefill compute for matched pages.
3. **Iteration Planning**: `ContinuousBatchScheduler::plan_next_step` uses `TokenBudgetPlanner` to pack `(active decode tokens) + (chunked prefill slices)` into one `StepSchedulePlan`. If `PagedKvPool` cannot satisfy new page leases, `RadixEvictionGuard` first reclaims idle Priority-8 prefix pages; only if free blocks are still insufficient does `PreemptionCoordinator` evict the lowest-priority running sequence.
4. **Batched Execution + Multi-LoRA SGMV**: The execution engine runs **1× frozen base model pass** (CUDA Graph bucketed via `DecodeGraphBucketRunner` for decode batches, or `flash_attn_varlen` for ragged prefill) while `MultiLoraBatchDispatcher` overlays per-request `SgmvSegmentEntry` adapter deltas on the fly.
5. **Speculative Verify & Atomic Rollback**: If speculation is active, `SpeculativeDecodeCoordinator` verifies `K` draft tokens in one forward pass, runs stateless `Philox4x32` rejection sampling, and atomically rewinds both `KvCacheManager` (`KvRewindReceipt`) and `PagedStatePool` (for hybrid SSM/SNN models) if token `j < K` is rejected.
6. **Grammar Filter, Detokenize & Stream**: `GrammarBitmaskFsm` masks invalid tokens before `StatelessTokenSampler` selects the next token, `StopCriteriaEvaluator` checks EOS/stop sequences, `ByteVocabDetokenizer` emits valid UTF-8 incrementally into a 32-byte `TokenStreamFrame` on `ServingTransportPort`, and `LiveTelemetrySidecar` records step latency without blocking the hot path.

---

## 3. All 6 Serving Paradigms (`exec::pipeline` & `exec::disagg`)

`PipelineRegistry` exposes a uniform `ServingPipeline` trait (`0 E0191`) across six production deployment paradigms:

| # | Serving Paradigm | Built-In Pipeline / Primitives | Concrete Deployment Recipe |
| :-: | :--- | :--- | :--- |
| **1** | **Autoregressive Token Streaming** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | LLMs & VLMs; enable chunked prefill (`TokenBudgetPlanner`), FP8/BF16 paged KV, prefix caching for system prompts, and `MtpChain`/`DSparkConfidence` drafting. |
| **2** | **Iterative Denoising / Flow & Discrete Diffusion** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | Image/Video DiT, Flux, SD3 Rectified Flow, DMD2/sCM 1–4 step generators; pin `Philox4x32` seeds per request for reproducible seeds across batched CFG steps. |
| **3** | **Audio / Speech, World Rollout & Real-Time Control** | `AutoregressivePipeline` (Encoder-Decoder/Codec-LM), `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + NaN e-stop) | Whisper/Conformer-RNNT streaming ASR, Cosmos/Genie latent rollouts, or 10–500 Hz robotics VLA control loops with hard microsecond deadline SLAs tracked by `LockFreeHdrHistogram`. |
| **4** | **Embedding & Reranking Batches** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + L2 normalization) | High-throughput BERT, XLM-R, BGE, and E5 bidirectional encoders; disable KV allocation (`total_blocks = 0`) and maximize `flash_attn_varlen` ragged packing. |
| **5** | **Disaggregated Prefill / Decode** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `KvTransferBackend`, `CoalescedPageRun` (32B), `handle_peer_abort` | Dedicated **Prefill Pool** (compute-bound, high TFLOPS) streams coalesced KV page runs layer-by-layer to a **Decode Pool** (bandwidth-bound, high HBM capacity); peer aborts release leases cleanly without cascading failures. |
| **6** | **Edge / Mobile / Game Single-Binary** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (32B `TokenStreamFrame`) | Zero-dependency single binary on CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM, and Unreal Engine 5 (`-fno-exceptions -fno-rtti`). |

#### Deep Dive: Disaggregated Prefill/Decode & Hard Real-Time Safety

- **Disaggregated Serving (`exec::disagg`)**: Long prompts are compute-bound while decode is HBM-bandwidth-bound. Splitting them across separate Prefill (`DisaggRole::Prefill`) and Decode (`DisaggRole::Decode`) pools prevents TTFT bursts from degrading TPOT. `DisaggregatedKvTransferPort` merges contiguous page indices into 32-byte **`CoalescedPageRun`** descriptors, verifies remote slab grants (`VerifiedRemoteSlabGrant`), and streams KV layers asynchronously over `KvTransferBackend` (RDMA/NVLink/IPC/InProcess). If a peer crashes mid-flight, `handle_peer_abort` returns a `PeerAbortReport` and frees every leased block deterministically.
- **Hard Real-Time VLA & Robotics Control (`RealtimeControlPipeline`)**: For 10–500 Hz physical control loops, silent `NaN` outputs or unclipped torque deltas are physically dangerous. `RealtimeControlPipeline` enforces microsecond deadline SLAs, clamps every predicted action chunk through **`ActionSafetyBounds`** (`lower`, `upper`, and per-step `max_abs_delta`), and triggers a deterministic zero-velocity emergency-stop fallback on any non-finite tensor.
- **Constrained Structured Output (`GrammarBitmaskFsm`)**: Built from 32× Layer 0 `BitPackedWord` bitsets, `GrammarBitmaskFsm` applies exact JSON schema or tool-call grammar masks directly to logits in microseconds — zero Python regex backtracking or extra host-device syncs.

---

## 4. End-to-End Working Examples

### 4.1 Python: Paged KV + 4-Tuple Prefix Radix Cache + Continuous Batching + Sampling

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

### 4.2 Rust: Composing `ServingEngine` With Multi-LoRA & Speculative Verification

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

## 5. Production Configuration Tuning Checklist

| Parameter | Recommended Starting Point | Tuning Trade-Off |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (decode-heavy) or `32` (long-context prefill) | Smaller pages minimize tail waste & boost prefix cache hit granularity; larger pages improve `paged_attention_splitk` memory coalescing. |
| **KV Precision (`KvBlockQuantDesc`)** | `BF16` baseline → `FP8` (`E4M3FN`) for ≥32k contexts | Halves KV VRAM & doubles max concurrent sequences; validate perplexity on needle-in-a-haystack evals before enabling. |
| **Chunked Prefill Budget (`TokenBudgetPlanner`)** | `1024–2048` tokens/step (interactive) / `4096+` (offline batch) | Smaller budgets tighten p99 decode TPOT during long-prompt arrivals; larger budgets raise prefill TFLOPS utilization. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `25–50%` of `PagedKvPool` blocks | Safe to size aggressively because Priority-8 eviction reclaims idle prefix blocks automatically before preemption. |
| **Speculative Lookahead (`max_draft_tokens`)** | `4–6` (`MtpChain` / `DSparkConfidence`) or `8–16` (`DFlashBlockDiffusion`) | Raise when batch size is small (1–8, bandwidth-bound); lower or auto-gate via `HardwareAwareConfidenceScheduler` at large batch sizes (32+). |
| **CUDA Graph Buckets (`DecodeGraphBucketRunner`)** | Powers of 2 (`1, 2, 4, 8, 16, 32, 64`) | Eliminates CPU launch overhead for small-batch decode while keeping private-pool VA footprint bounded. |

#### Step-by-Step KV Pool Capacity Sizing Formula

Before deploying a model to production, size `PagedKvPool::new(qdesc, total_blocks)` from your hardware memory budget instead of guessing:

1. **Compute available KV VRAM**:
   ```text
   KV_Budget_Bytes = Total_GPU_VRAM - Model_Weight_Bytes - LoRA_Bank_Bytes - Activation_And_Graph_Headroom (typically 2–4 GB)
   ```
2. **Compute exact bytes per KV page** (`qdesc.block_bytes` for standard GQA, or compressed latent page size for MLA):
   ```text
   Block_Bytes_GQA = 2 (K & V) * num_layers * page_size_tokens * num_kv_heads * head_dim * dtype_bytes
   Block_Bytes_MLA = num_layers * page_size_tokens * (d_c + d_rope) * dtype_bytes
   ```
3. **Derive `total_blocks` & maximum concurrent token capacity**:
   ```text
   total_blocks       = floor(KV_Budget_Bytes / Block_Bytes)
   max_kv_tokens_pool = total_blocks * page_size_tokens
   ```
4. **Set guardrails**: Set `PrefixRadixCache` `max_cached_pages` to `25–50%` of `total_blocks`, configure per-tenant `max_kv_pages` in `TenantSlaPolicy`, and monitor `ServingEngine::slo_snapshot()["kv_used_pages"]` + `PrefixCacheMetrics` under synthetic peak load before opening production traffic.

*Example (RTX 6000 Ada 48 GB serving an 8B BF16 GQA-8 model, 32 layers, `head_dim = 128`, `page_size_tokens = 16`, `BF16` KV)*:
- Weights (`16 GB`) + headroom (`4 GB`) leaves `28 GB` for KV cache.
- `Block_Bytes_GQA = 2 * 32 * 16 * 8 * 128 * 2B = 2,097,152 B` (exact **2 MiB / page**).
- `total_blocks = 28 GiB / 2 MiB = 14,336 pages` → **`229,376` concurrent KV tokens** (e.g., 56 simultaneous 4k-context users, or >110 users with FP8 KV).

---

## 6. Common Serving Troubleshooting Playbook

| Symptom | Likely Root Cause | Concrete Fix in `synop-serve` |
| :--- | :--- | :--- |
| **KV Pool OOM / Sudden Preemption Spikes** | `PagedKvPool` undersized for bursty `max_new_tokens`, or leaked `PageLeaseGuard`s on aborted streams. | Switch KV blocks to `FP8` (or use MLA `absorbed_mla_paged_attention`), cap per-tenant `max_kv_pages` in `TenantSlaPolicy`, and verify `KvCacheManager::used_pages` returns to 0 after stream drop. |
| **Prefill Tail Latency (p99 TTFT Spikes)** | Unchunked multi-thousand-token prompts blocking decode iterations, or cache misses on shared system prompts. | Enable chunked prefill via `TokenBudgetPlanner` (`1024–2048` token budget) and verify `PrefixRadixCache` hit rate (`PrefixCacheMetrics`); check that system prompts align cleanly on `page_size_tokens` boundaries. |
| **LoRA Rank / Adapter Slot Mismatch** | Request `adapter_slot_id` not registered in `AdapterBank`, or LoRA rank `r` exceeds the dispatcher's configured segment buffer. | Inspect `MultiLoraBatchDispatcher` active slots, confirm `AdapterId::as_overlay_tag()` matches the loaded `AdapterLayerWeights`, and ensure `max_active_adapters_per_batch` covers concurrent tenant count. |
| **Low Speculative Acceptance Rate (< 40%)** | Domain shift between draft & target model, high sampling temperature (`T > 1.0`), or large batch saturation where verify cost > savings. | Enable `HardwareAwareConfidenceScheduler` (`DSparkConfidence`) to auto-shrink draft length `K` on low-confidence tokens, switch to on-distribution `MtpChain`/`DFlashBlockDiffusion`, or disable speculation above batch size 32. |
| **Prefix Cache Thrashing (0% Hit Rate)** | Dynamic timestamps/UUIDs placed at token 0 of the system prompt, or mismatched `ModalityHash` / `adapter_slot_id` in `RadixEdgeKey`. | Move per-request dynamic metadata to the **end** of the prompt so static instructions stay prefix-aligned, and verify `modality_hash` inputs are deterministic across identical images. |
| **Disaggregated Pool Stalls After Worker Crash** | Stale remote KV transfer lease left open when a prefill or decode peer disconnects mid-transfer. | Ensure transport health monitors invoke `DisaggregatedKvTransferPort::handle_peer_abort` to inspect `PeerAbortReport` and immediately reclaim orphaned `InFlightKvTransfer` pages. |

---

## 7. Quick Verification Checklist (Layers 4–5)

Run these CPU-isolated tests to verify all 31 model recipes, tokenizers, CoW state forks, paged KV pools, prefix radix trees, multi-LoRA dispatch, speculative verification, and serving governance:

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```

---

For C99/C++20, C#/.NET/Unity, TypeScript, Java/Kotlin, and Android/iOS serving bindings, see [08 — Polyglot Interop & Game/Mobile Engines](08-polyglot-interop-and-engines.md). For RL post-training pipelines that hot-swap updated weights into `ServingEngine`, see [05 — Universal RL & Post-Training](05-universal-rl-and-post-training.md).
