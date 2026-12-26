# 04 — Models & High-Throughput Serving (`synop-model` & `synop-serve`)

:::tldr
- **Goal** | Compose 31+ production model architectures in `synop-model` (Layer 4) and serve them across 6 inference paradigms in `synop-serve` (Layer 5).
- **Order** | Parse `config.json` into a frozen topology → memory-map `WeightBank` & bind `PrecisionMap`/`AdapterBank` → execute continuous batching with paged KV, prefix radix reuse, and speculative decode.
- **Guarantee** | Strict `INV-5` separation (zero training loops, zero optimizers, zero base-weight copies for LoRA/CoW forks) and mathematically lossless rejection sampling.
:::

---

## 1. Frozen Topology (`synop-model`) vs. Serving Engine (`synop-serve`)

`synop-model` enforces `#![forbid(unsafe_code)]` and splits immutable graph structure, memory-mapped weights, Copy-on-Write runtime state, precision rules, and hot-swappable adapters into orthogonal banks. `synop-serve` consumes those read-only banks under `INV-5` with zero hardcoded device branches.

```mermaid
flowchart TD
    subgraph L4["Layer 4 — synop-model (Frozen Topology &amp; Banks)"]
        TOPO["Frozen Topology<br/>NetRegistry &amp; 31+ Recipes"]
        WB["WeightBank<br/>Zero-Copy Mmap"]
        SB["StateBank<br/>O(1) CoW Forks"]
        PM["PrecisionMap<br/>14 Quant Presets"]
        AB["AdapterBank<br/>Lock-Free LoRA"]
        TOPO --> WB
        TOPO --> SB
        TOPO --> PM
        TOPO --> AB
    end

    subgraph L5["Layer 5 — synop-serve (Pure Serving Engine)"]
        RADIX["PrefixRadixCache<br/>4-Tuple Key &amp; Paged KV"]
        EXEC["ContinuousBatch &amp; SGMV<br/>1x Base GEMM + LoRA"]
        SPEC["Speculative Verifier<br/>10 Strategies &amp; Rollback"]
        OUT["TokenStreamFrame<br/>Grammar FSM + Telemetry"]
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
@card [WEIGHTS] `WeightBank` (Zero-Copy)
Maps single or sharded Safetensors v1 (`ShardedWeightManifest`, `SafetensorsWeightSource`) and quantized GGUF v3 (`GgufWeightSource`) directly via `WeightBufferView` with zero float32 expansion. Enforces `PathNormalizer` ZIP-slip blocking, `AliasGroupVerifier` tied-weight checks, and 32-byte RFC 7693 `Blake2b256` integrity digests.

@card [STATE] `StateBank` ($O(1)$ CoW Forks)
Functional `Arc`-backed `ModelStateContainer` (`StateEpochStamp` 32B, `StateBranchId`) with nanosecond `fork_branch` for beam search and Tree-of-Thought rollouts. Covers 4 core slots (`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`) plus trajectory slots (`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`).

@card [PRECISION] `PrecisionMap` (Declarative SSOT)
`PrecisionMapManager` binds each canonical `ParamPathId` to a 64B `PathPrecisionEntry` via `PathGlobMatcher` (`"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`). Ships 14 `QuantRecipePreset`s, `KvCachePrecisionSpec`, `QatStePolicy`, and unconditional `GATE-07` `F32` coordinate pinning.

@card [ADAPTERS] `AdapterBank` (Lock-Free Overlays)
Stores hot-swappable `LoRA`, `DoRA`, `QLoRA`, and `Steering` adapters indexed by `AdapterId` (`AdapterOverlayBinding`, `ScopedAdapterOverlay`) with **0 bytes of base-weight duplication**. Composes orthogonal `ParamTransform`s (`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`).
:::

> **Modality Integrity & Native Tokenizers**: `ModalityRouter` fingerprints images, audio, and 3D payloads into 32B `ModalityHash` (`Blake2b256`) + 48B `ModalitySpanHeader`, while `ActionSafetyBounds` clamps robotic VLA outputs under `GATE-07`. `TokenizerLoader`/`TokenizerRegistry` parse HuggingFace `tokenizer.json` natively with zero external crates across `ByteLevelBpeTokenizer`, `WordPieceTokenizer`, and `UnigramTokenizer`.

---

## 2. Request-to-Token Serving Lifecycle

`ServingEngine` drives incoming requests through a lock-free, iteration-level loop that packs chunked prefill slices alongside active decode tokens to protect both TTFT and TPOT SLOs.

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client
    participant Batcher as ContinuousBatcher
    participant Radix as RadixPrefixCache
    participant KvPool as PagedKvPool
    participant Forward as Forward / SGMV
    participant Sampler as PhiloxSampler

    Client->>Batcher: Submit request (TenantSlaPolicy)
    Batcher->>Radix: match_prefix(4-tuple RadixEdgeKey)
    Radix-->>Batcher: Attach cached PagedBlockIds
    Batcher->>KvPool: Lease new pages (PageLeaseGuard)
    Batcher->>Forward: StepSchedulePlan (chunked prefill + decode)
    Forward->>Sampler: 1x Base GEMM + SGMV logits (+ K drafts)
    Note over Sampler: GrammarBitmaskFsm + lossless rejection sampling
    Sampler-->>KvPool: KvRewindReceipt on reject (atomic rollback)
    Sampler-->>Client: 32B TokenStreamFrame + HdrHistogram
```

:::steps
#### 1. Load Model Topology, Weights & Tokenizer
Parse `config.json` via `HfConfig::from_json_str` and build a frozen `BuiltArchitecture` (`NetRegistry`, `ModelConfig` 64B, `ModelInstance`, `PathRegistry`, `WeightKeyMapper`) using `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)`. Memory-map Safetensors/GGUF weights, verify `Blake2b256` digests, and load the native tokenizer.

#### 2. Attach Precision Rules & Multi-LoRA Adapters
Bind per-glob quantization rules in `PrecisionMapManager` and register tenant adapters in `AdapterBank`. `MultiLoraBatchDispatcher` pins immutable `Arc<AdapterOverlayBinding>` snapshots and groups batch tokens by `adapter_slot_id` into 48B GPU POD `SgmvSegmentEntry` descriptors (`SgmvBatchDescriptor`), while `WeightHotSwapCoordinator` swaps new base weights atomically via 48B `WeightSwapReceipt` (embedding a 24B `HalEventToken`).

#### 3. Admit Requests, Reuse Prefixes & Chunk Prefill
`AdmissionGovernanceController::admit` enforces 48B `TenantSlaPolicy` WFQ budgets (`ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, `fair_share_weight`, `priority_tier`). `PrefixRadixCache::match_prefix` skips prefill on matched 4-tuple `(tokens, adapter_slot_id, ModalityHash, kv_precision)` pages; `ContinuousBatchScheduler::plan_next_step` packs chunked prefill (`TokenBudgetPlanner` 48B) + decode tokens, reclaiming idle Priority-8 prefix pages (`RadixEvictionGuard`) before `PreemptionCoordinator` ever preempts an active sequence.

#### 4. Run Paged Decode, Speculative Verify & Stream
Execute 1× frozen base pass (`DecodeGraphBucketRunner` CUDA Graph buckets for decode, `flash_attn_varlen` for ragged prefill) plus SGMV adapter deltas over `PagedKvPool` (`KvBlockQuantDesc` 48B, `PageLeaseGuard`). Apply `GrammarBitmaskFsm` (32× `BitPackedWord`), `LogitProcessorChain` (`NoRepeatNGramLogitsProcessor`, `Typical`/`Epsilon`/`Eta` warpers), `StatelessTokenSampler` (`Philox4x32`), `StopCriteriaEvaluator`, streaming UTF-8 `ByteVocabDetokenizer` into 32B `TokenStreamFrame` on `ServingTransportPort`, and zero-lock `LiveTelemetrySidecar` (`LockFreeHdrHistogram` + `BoundedTelemetryRing` + `ServingSloSnapshot`).
:::

### Exact Lossless Rejection Sampling Guarantee

Given $K$ draft tokens $x_1, \dots, x_K \sim q(x)$ and one batched target pass yielding $p(x_1), \dots, p(x_{K+1})$, draw stateless $u_i \sim \text{Uniform}(0, 1)$ from `Philox4x32` and accept $x_i$ iff:

$$
u_i \le \min\!\left(1,\, \frac{p(x_i)}{q(x_i)}\right)
$$

At the first rejection $j$, draw a residual correction token from $\text{norm}(\max(0,\, p(x) - q(x)))$ and atomically rewind both `KvCacheManager` (`KvRewindReceipt`, 32B) and `PagedStatePool` (SSM/SNN CoW rollback) to position $j$. The resulting distribution is mathematically identical to target-only sampling.

---

## 3. Hardware Backend Selection & Trade-offs

SynOP isolates gradient-retaining training state from pure inference serving so serving binaries carry zero optimizer overhead and route cleanly across six hardware backends.

:::compare
@col a Training Engine (`synop-math`)
- **State**: Retains forward activations on `Tape` for VJP/JVP/IFT/ODE backward passes and allocates 1×–2× optimizer moments (`AdamW`, `Muon`, `Lion`).
- **Mutation**: Updates sharded weights (`synop-dist` FSDP2/TP/CP/EP/PP) strictly through `VerifiedGrads` finiteness checks.
- **Handoff**: Publishes trained weights into live serving via starvation-free `WeightHotSwapCoordinator` (`WeightSwapReceipt`).

@col b Pure Inference Engine (`synop-serve`)
- **Invariant (`INV-5`)**: Zero training loops, zero autograd tapes, zero optimizers, and zero hardcoded device branches.
- **Memory**: Immutable mmap `WeightBank`, $O(1)$ CoW `StateBank`, zero-fragmentation `PagedKvPool`, and Priority-8 `PrefixRadixCache`.
- **Throughput**: Continuous iteration batching, SGMV Multi-LoRA, 10 speculative strategies (incl. `SelfLoopDraft` & `DLoopConfidenceGated`), hardware-aware looped scheduling (`CDB` / `LoopFold` / `LoopCache` / CUDA L2 Pinning), disaggregated prefill/decode, and 6 deployment paradigms (`PipelineRegistry`).
:::

:::cards
@card [CUDA / ROCM] Datacenter & Workstation GPUs
Dynamic `libcuda`/`libamdhip64` dispatch with FlashAttention 1–4 (`wgmma`/`tcgen05`), FP8/NVFP4 Tensor Cores, `DecodeGraphBucketRunner` CUDA Graph buckets, and RDMA/NVLink disaggregated KV streaming.

@card [CPU] Parallel-CPU & Edge Hosts
Zero-OpenMP `CpuWorkStealingPool` + AVX2/AVX-512/NEON `SimdKernelVTable` running in-place GGUF (`Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`) GEMV directly from mmap.

@card [METAL] Apple Silicon UMA
M1–M4 4-tier unified-memory zero-copy buffers, 3-tier AOT Metallib caching, and `MTLSharedEvent` synchronization in a zero-dependency single binary.

@card [VULKAN / TPU / OOT] Mobile, Cloud TPU & NPUs
Vulkan 1.3 SPIR-V + Timeline Semaphores for Android/desktop/UE5/Unity (`InMemoryFrameTransport`), OpenXLA PJRT (`libtpu.so`) for Cloud TPU v4–v6e, and open `HalDeviceRegistry` (`OOT_BASE`) for custom NPUs.
:::

---

## 3b. Production Serving Extensions (Block-Sparse KV, Runtime Hub, Graph Capture, TCP Disagg & Calibrated Decisions)

Layer 5 (`synop-serve`) ships five orthogonal, 100% model-agnostic production subsystems that preserve `INV-5` (zero training loops, zero optimizers, zero model-family branches):

:::cards
@card [SPARSE KV] Dynamic Block-Sparse PagedAttention
`BlockSparseConfig` (`top_k_blocks=8`, `sink_blocks=1`, `local_blocks=2`, `min_blocks_to_activate`) + `PagedBlockBounds` (`k_block_min`, `k_block_max` in `[num_blocks, H_kv, D]` F32) retain all KV pages losslessly while dynamically selecting sink + query-scored top-$K$ + local blocks per decode step (Quest/NSA/DSA) across both GQA and MLA caches.

@card [L4+L5 HUB] Extensible `UnifiedRuntimeHub`
Unifies Layer 4 (`WeightBank`, `AdapterBank`, `StateBank`, `ModalityRouter`, `ActionSafetyBounds`) with Layer 5 (`WeightHotSwapCoordinator`, `MultiLoraBatchDispatcher`, `PipelineRegistry`) via dyn-compatible `ServingCapabilityProvider` plugins (`CapabilityKind::{..., Custom(String)}`), `PolicySlotCoordinator` (0-byte base weight copy multi-role routing), and `CoWBranchCoordinator` ($O(1)$ fork/discard propagation).

@card [CUDA GRAPHS] Live `CapturedGraphExec` Buckets
`DecodeGraphBucketRunner` manages static decode buckets (`[1, 2, 4, 8, 16, 32, 64]`) backed by live Layer 0 `GraphCaptureService` + `Box<dyn CapturedGraphExec>` handles (`capture_bucket`, `replay_bucket`, `has_live_graph`, `total_graph_replays`), falling back cleanly to eager execution on CPU or uncaptured batches, with out-of-lock `invalidate_all_graphs()` on slab relocation.

@card [TCP DISAGG] Zero-Dep `TcpKvTransferBackend` & Server
`TcpKvTransferBackend` (Prefill sender) and `TcpKvTransferServer` (Decode receiver) stream KV pages across processes/nodes over standard TCP using a 100-byte little-endian `SKV1` frame (`TcpKvFrameHeader`), IEEE CRC-32 payload integrity, optional 32-byte RFC 2104 HMAC-SHA256 authentication (`TCP_KV_FLAG_AUTH_TAG`, constant-time verify, volatile key zeroization on drop), and atomic `TcpKvTelemetry`.
:::

### Layer 5 Calibrated Decision Runtime (`synop-serve::exec::decision`)

For latency-sensitive classification, routing, safety gating, and rubric scoring without autoregressive verbalization overhead, `synop-serve::exec::decision` provides:

- **`CandidateSuffixTrie`**: Prefix-free arena token trie (`from_candidates`, `from_candidates_with_eos`) with an $O(1)$ zero-extra-step single-token fast path (`score_single_token_logits`) and deduplicated multi-token prefix factorization (`score_trie_log_probs`).
- **`DecisionPrimitive` & `DecisionRuntime`**: Strongly typed `Binary`, `Choice`, and `OrdinalScore` (computing exact $\mathbb{E}[L]$, $\operatorname{Var}(L)$, and `score_std`) outputs behind `DecisionRuntime::{evaluate_single_token, evaluate_trie, evaluate_log_scores}`.
- **Statistical Calibration & Escalation Gating**: Exact multi-class `CalibrationMetrics` (`ECE`, `MCE`, `Brier`, `NLL`), damped Newton-Raphson `TemperatureScaler::fit_from_logits` on $u = \ln T$ with Armijo line search, confidence/margin/entropy/dispersion `EscalationPolicy` (`FastAccept` vs `EscalateSystem2`), and lock-free atomic `DecisionGateTelemetry`.

See the dedicated concept guide: [Calibrated System-1 Decisions & RLCD](../concepts/calibrated-decisions-and-rlcd.md).

### Looped KV Allocation & Hardware-Aware TPS Acceleration (`synop-serve::exec::cross_loop`)

For weight-tied looped / recurrent-depth backbones (and external `SynOP-Serve` architectures such as NVIDIA Nemotron Dory 2.0 `dory2` or `Intern-S2-Mobius`), Layer 5 provides model-agnostic recurrent KV and scheduling primitives:

- **Dual Recurrent KV Policy (`RecurrentKvCacheMode`) & Per-Layer Rewind**: `PerLoop` (`effective_loop_slots(K) = max(K, 1)`) allocates independent KV slots per recurrent pass, whereas `LastLoop` (`effective_loop_slots(K) = 1`) pins attention KV VRAM to $O(1)$ in `max_loops` by calling `ComposableKvCache::rewind_layer_sequence(&ctx, seq_id, layer_idx, new_len)` on intermediate loops.
- **L2 Persistence Planning (`LoopedL2ResidencyPlanner` & `GpuL2HardwareProfile`)**: Plans whole-block L2 pinning, 1–2 layer micro-loop L2 pinning, or HBM-bound cross-loop + self-speculation across H100 (`50 MiB`), RTX 4090 (`72 MiB`), RTX 5090 / RTX 6000 Ada (`96 MiB`), Blackwell B200 (`126 MiB`), or live L0 HAL probes (`from_hal_capabilities`), binding active CUDA streams via `LoopedL2Plan::try_pin_buffer` → `Option<StreamL2PinGuard>`.
- **Batching, Wavefront Folding & Roofline**: `CrossLoopBatchScheduler` + `DynamicHaltingCompactor` (ACT + Engram early-skip), `ContinuousDepthBatcher` (loop-step slot refill at `loop = 0`), `LoopFoldPlanner` (causal diagonal `(t, k)` waves compressing $T \cdot K \to T + K - 1$), `LoopCacheCycleBatcher` (nearest-matching recurrent KV cycle alignment for `Draft` + `Verify`), and `LoopedTpsRooflineEstimator`.

See the dedicated concept guide: [Looped Models & DLoop Acceleration](../concepts/looped-models-and-dloop-acceleration.md).

### Multimodal Streaming, Video, ASR & Physical AI Runtimes (`synop-serve::exec::multimodal_runtime`)

Under strict `INV-5` isolation (zero training loops, zero optimizers, zero model-family branches), `synop-serve::exec::multimodal_runtime` provides six composable runtimes spanning video generation, diffusion step-caching, decoupled vision prefill, streaming ASR, and 200 Hz asynchronous robotics control:

- **Constant-Budget Rolling Video KV (`RollingVideoKvCache` & `FramePackContextCompressor`)**: Combines hierarchical geometric token compression (`FramePackConfig::tokens_at_level`, `pack_middle_frames`) with per-frame noise tracking (`VideoFrameSlot`, `update_frame_noise` for Diffusion Forcing), atomic interactive rollback (`rewind_to_frame`), and `RollingVideoContextStats` to hold video context memory at $O(1)$ across arbitrary rollout durations.
- **Diffusion Feature Caching (`DiffusionStepCacheRuntime` & `DiffusionCachePolicy`)**: Integrates TeaCache relative-L1 embedding drift gating with `TaylorSeerForecaster` finite-difference extrapolation across denoising timesteps while publishing hit/skip rates via `DiffusionCacheTelemetry`.
- **Decoupled Vision-Language Prefill (`DecoupledVisionPrefillPipeline`, DvD)**: Separates asynchronous vision encoding (`VisionEncodeTicket`) from LLM prefill/decode queues (`DvDTelemetry`) so high-resolution multimodal encoders never stall autoregressive text decode batches.
- **Unified Offline/Streaming Speech Controller (`UnifiedAsrStreamController` & `AsrStreamSession`)**: Runs one acoustic checkpoint across offline and low-latency streaming modes (`AsrExecutionMode`), coordinating `AcousticFrame` ingestion, `AsrVadState` voice activity tracking, frame-skipping `TdtEmittedToken` emissions, CoW barge-in rollback, and `AsrControllerTelemetry`.
- **Asynchronous Dual-System Robotics & RTC Runtime (`AsyncDualSystemCoordinator`)**: Decouples low-frequency System 2 VLM planning (`System2LatentPlan` epoch & `max_stale_ms` deadline checks) from high-frequency 50–200 Hz System 1 action chunking (`RtcChunkConfig`, `DualSystemTickOutput`), enforcing `GATE-07` `F32` CoW safety bounds (`ActionSafetySpec`: joint limits, max slew-rate delta, and NaN e-stop) with `DualSystemTelemetry`.

See the dedicated concept guide: [Multimodal, Looped Diffusion, Intern-S2-Mobius & Physical AI](../concepts/multimodal-looped-diffusion-and-physical-ai.md).

### SubCubic-LLM Dynamic KV ↔ Weight Input-Sum ($I^W$) Controller (`synop-serve::exec::subcubic_kv`)

Under strict `#![forbid(unsafe_code)]` and `INV-5` (zero Layer 6 training imports), `synop-serve::exec::subcubic_kv` coordinates GPU HBM capacity between `PagedKvPool` pages ($K_t$) and cached Strassen–Winograd weight input-sum groups ($I^W$):

- **4-State Dynamic Memory FSM (`SubCubicKvIwState`)**: Transitions deterministically across `LowKtFullIw` → `HighKtFullIw` → `LargeKtPartialIw` → `FreeKtPartialIw` with configurable high/low watermark hysteresis (`SubCubicKvControllerConfig`), exact HBM byte conservation, and a bounded 64-entry transition history ring.
- **Dyadic Eviction & Reverse-Dyadic Restore (`dyadic_eviction_order`)**: Evicts $T_G$-layer groups in BFS binary-partition midpoint order (e.g., `8 -> [4, 2, 6, 1, 3, 5, 7, 0]`) so CPU-evicted groups remain maximally spaced across GPU-resident layers, hiding PCIe H2D streaming latency during compute-bound Prefill.
- **Roofline Decode Cubic Cut-Off (`SubCubicRooflineParams` & `SubCubicExecutionChoice`)**: Built-in hardware profiles (`rtx_a6000_ada`, `h100_pcie_gen5`, `blackwell_b200`) compare $T_{\text{stream}}(I^W)$ against $T_{\text{compute}}(\text{S-W})$ and immediately return `CubicFallback` (`BelowDimensionThreshold` or `StreamExceedsComputeDecodeCutoff`) during latency-sensitive Decode.

See the dedicated concept guide: [Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM](../concepts/cutlass-cute-evt-and-subcubic-llm.md).

---

## 4. Runnable Serving & Multi-LoRA Examples

Switch tabs to inspect live Python and Rust workflows covering paged KV allocation, 4-tuple prefix caching, model recipe loading, native tokenization, Multi-LoRA dispatch, and SLA governance.

:::tabs group=serve
@tab [py-serve] Python: Paged KV, Radix Cache & Sampling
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

@tab [py-model] Python: Load Model Recipe & Native Tokenizer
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

@tab [rs-serve] Rust: ServingEngine, Multi-LoRA & SLA Governance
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

## 5. Deep Reference

:::details 31+ Built-In Model Recipes & 6 Serving Paradigms
### All 31+ Built-In Model Recipes (`ArchitectureRegistry::with_builtins()`)

Covers 35+ HuggingFace `model_type`s via a zero-crate RFC 8259 JSON parser (`HfConfig::from_json_str`):

| Modality / Paradigm | Built-In Recipe Structs (`synop_model::recipe`) | Supported Model Families (`model_type`) |
| :--- | :--- | :--- |
| **Autoregressive LLMs & Frontier** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1–4, Qwen 2–4, Mistral, Mixtral, Gemma 1–3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **Linear, SSM & Hybrid Sequence** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, Hybrid Transformer-SSM, TTT-Linear / Titans, H-Net dynamic chunking |
| **Vision & Multimodal** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, VLM (`EncoderProjectorBridge`), Deformable DETR |
| **Diffusion, Flow & Discrete DLM** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR (1-pass hybrid AR/diffusion), Diffusion-Gemma |
| **Audio & Speech** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, RNN-T Streaming Transducers, Multi-Codebook Audio Codec-LMs (RVQ/FSQ) |
| **World & Physical AI / Robotics** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Cosmos / Genie / DIAMOND / V-JEPA2-AC world models, VLA policies with `ActionSafetyBounds` |
| **3D, Scientific & Neuromorphic** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, Instant-NGP HashGrid NeRF, FNO-2D PDE solvers, GPS Equivariant Graph Transformers, Spikformer, AELIF SNN |

### All 6 Serving Paradigms (`PipelineRegistry` & `ServingPipeline`)

| # | Serving Paradigm | Built-In Pipeline / Primitives | Deployment Recipe |
| :-: | :--- | :--- | :--- |
| **1** | **Autoregressive Token Streaming** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | LLMs/VLMs with chunked prefill (`TokenBudgetPlanner`), FP8/BF16 paged KV, prefix caching, and `MtpChain`/`DSparkConfidence`. |
| **2** | **Iterative Denoising / Flow & Discrete DLM** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | DiT, Flux, SD3, DMD2/sCM 1–4 step generators; pin `Philox4x32` seeds per request across batched CFG steps. |
| **3** | **Audio, World Rollout & Real-Time Control** | `AutoregressivePipeline`, `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + NaN e-stop) | Whisper/Conformer-RNNT ASR, Cosmos/Genie rollouts, or 10–500 Hz robotics VLA control loops with microsecond deadline SLAs. |
| **4** | **Embedding & Reranking Batches** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + L2 norm) | BERT, XLM-R, BGE, E5 bidirectional encoders; set `total_blocks = 0` and maximize `flash_attn_varlen` ragged packing. |
| **5** | **Disaggregated Prefill / Decode** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `DisaggRole::{Prefill,Decode}`, `KvTransferBackend`, `CoalescedPageRun` (32B), `VerifiedRemoteSlabGrant`, `handle_peer_abort` (`PeerAbortReport`) | Compute-bound Prefill Pool streams coalesced KV runs over RDMA/NVLink/IPC/InProcess to HBM-bound Decode Pool; peer crashes reclaim `InFlightKvTransfer` leases deterministically. |
| **6** | **Edge / Mobile / Game Single-Binary** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (32B `TokenStreamFrame`) | Zero-dep binary on CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM, and UE5 (`-fno-exceptions -fno-rtti`). |
:::

:::details Hardware HAL Backend Matrix (CPU / CUDA / ROCm / Metal / Vulkan / TPU / OOT)
All serving code in `synop-serve` is hardware-agnostic; `synop-hal` probes vendor drivers dynamically at runtime (`DynamicLib`) and coordinates cross-device buffer handoffs via the 24-byte POD `HalEventToken`.

| Backend | Hardware Coverage | Serving Runtime Highlights |
| :--- | :--- | :--- |
| **Parallel-CPU** | x86_64 (AVX2+FMA/AVX-512), ARM64 (NEON) | Zero-OpenMP `CpuWorkStealingPool`, BLIS GEMM, in-place GGUF `Q4_0`/`Q4_K`/`Q8_0` GEMV, NUMA-pinned slabs. |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell `SM100`/`SM120`) | FA1–FA4 (`wgmma`/`tcgen05`), FP8/NVFP4 Tensor Cores, `DecodeGraphBucketRunner` private-pool CUDA Graphs, `CudaVmmService`, `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | Dynamic `libamdhip64` + `libhiprtc` JIT (`HiprtcCompiler`), native `F8E4M3FNUZ`/`F8E5M2FNUZ` FP8 support. |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | 4-tier UMA zero-copy host/GPU buffers, 3-tier AOT Metallib cache, `MTLSharedEvent`. |
| **Vulkan 1.3** | Desktop, Android, embedded GPUs | SPIR-V compute shaders, `VkFence` & Timeline Semaphores for game engines & mobile. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | Direct OpenXLA PJRT C API (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **Edge NPU & OOT** | Custom NPUs & neuromorphic accelerators | Open `HalDeviceRegistry` (`DeviceKind::OOT_BASE`) without modifying SynOP core. |
:::

:::details Serving Features: Speculative Decoding, SGMV Multi-LoRA & KV Cache Budgeting
### 10 Built-In Speculative Strategies (`SpecDraftStrategy`)

| Strategy | Extra Params / Memory | Separate Draft Checkpoint? | Best Workload & Batch Regime |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | Tiny gated-RNN drafter (`DSparkConfidenceDrafter`) | Yes | Interactive chat (`batch 1–16`); `HardwareAwareConfidenceScheduler` auto-adapts $K$ from roofline + confidence. |
| **`DFlashBlockDiffusion`** | Lightweight non-causal block head (`DFlashBlockDiffusionDrafter`) | Yes | Reasoning / long CoT where 8–16 parallel draft tokens amortize heavy target weights. |
| **`MtpChain`** | Native MTP heads (`MtpModuleChain` / `MtpDepthHead`) | No | Zero-setup speedup whenever base weights include MTP heads (DeepSeek-V3 / Raon). |
| **`TiDarSelfDraft`** | 0 extra params | No | Hybrid AR/diffusion models (`TiDARRecipe`) verifying prior tokens while drafting the next block in 1 pass. |
| **`SelfLoopDraft`** | 0 extra params (`draft_loops < target_loops`) | No | Single-checkpoint self-speculative `loop_draft` for looped architectures (e.g., Dory 2.0, Ouro, Huginn). |
| **`DLoopConfidenceGated`** | 0 extra params (wraps any drafter via `DLoopSpeculativeDrafter<D>`) | Depends on inner drafter | NAVER AI Lab DLoop (`arXiv:2610.07659`): chains multiple unverified draft stages while stage confidence $\ge \tau$ before one joint target verify. |
| **`DraftModel`** | Small companion model (e.g., 1B for 70B) | Yes (same tokenizer) | Classic speculative decoding with a matching sibling model. |
| **`EagleTree` / `MedusaHeads`** | Feature-level tree / multi-heads (`SpecTreeCandidate`) | Yes | Low-temperature coding/math tasks with tree-structured verification. |
| **`PromptNgram`** | 0 extra params | No | Code edits, RAG summarization, and rewrites copying spans from the prompt. |

### SGMV Multi-LoRA Execution

`MultiLoraBatchDispatcher` executes 1× shared frozen base GEMM across all tenants in a continuous batch, then overlays each `SgmvSegmentEntry` (48B GPU POD) low-rank delta in place:

$$
\Delta W \cdot x = \frac{\alpha}{r}\, B(A \cdot x)
$$

### KV Cache Memory Math: MHA vs. GQA-8 vs. Absorbed MLA

Reference: 64-layer model, `hidden_size = 5120`, `head_dim = 128`, `BF16` KV (2B/elem), 32,768-token context:

| Attention Architecture | Serving Kernel (`synop-compute`) | KV Bytes / Token / Layer | Total KV RAM (1 seq @ 32k) | Concurrent 32k Seqs in 48 GB |
| :--- | :--- | :--- | :---: | :---: |
| **Standard MHA** (40 KV heads) | `paged_attention_splitk` | $2 \times 40 \times 128 \times 2\text{B} = 20{,}480\text{ B}$ | **42.9 GB** | 1 seq |
| **GQA-8** (8 KV heads, e.g., Llama-3) | `paged_attention_splitk` | $2 \times 8 \times 128 \times 2\text{B} = 4{,}096\text{ B}$ | **8.59 GB** | 5 seqs |
| **Absorbed MLA** ($d_c = 512$, $d_{\text{rope}} = 64$) | `absorbed_mla_paged_attention` | $(512 + 64) \times 2\text{B} = 1{,}152\text{ B}$ | **2.42 GB** | **19 seqs** (3.6× over GQA) |
| **Absorbed MLA + FP8 KV** (1B/elem) | `absorbed_mla_paged_attention` | $(512 + 64) \times 1\text{B} = 576\text{ B}$ | **1.21 GB** | **39 seqs** |

### Orthogonal Composable Serving Matrix (`ComposableKvCache` + `TurboQuant` Codec)

Core `SynOP` keeps model-specific serving engines **outside** the library (e.g., standalone `SynOP-Serve`) and exposes **decoupled, mix-and-match serving primitives** in `synop-compute` and `synop-serve::exec::composable_kv`:

| Axis 1 — Attention Execution & Layout (`AttentionExecutionMode`) | Supported Axis 2 — KV Codecs (`KvCompressionCodec`) | Core Kernels (`synop-compute`) | Key Trade-Off |
| :--- | :--- | :--- | :--- |
| **`FlashAttention`** (`flash`) | `f32`, `tq2_qjl`, `tq3_fast`, `tq3_qjl`, `tq4_fast`, `tq4_qjl` | `flash_attn_varlen`, `turboquant_flash_attention` | Contiguous zero-page-table layout; compresses causal prefill & decode |
| **`PagedAttention`** (`paged`) | `f32`, `int8`, `fp8_e4m3`, `tq2_qjl`, `tq3_fast`, `tq3_qjl`, `tq4_fast`, `tq4_qjl` | `paged_attention_splitk`, `turboquant_paged_attention_splitk` | Split-K FlashDecoding with Zero-Inverse-Rotation TurboQuant |
| **`AttentionSink`** (`sink`) | `f32`, `tq2_qjl`, `tq3_fast`, `tq3_qjl`, `tq4_fast`, `tq4_qjl` | `attention_sink_decode`, `turboquant_sink_attention` | Bounded $O(1)$ StreamingLLM ring buffer; **FP32 pinned sinks + TurboQuant window** merged via exact `cascade_merge_lse` |
| **`PagedAttentionSink`** (`paged_sink`) | `f32`, `int8`, `fp8_e4m3`, `tq2_qjl`, `tq3_fast`, `tq3_qjl`, `tq4_fast`, `tq4_qjl` | `paged_attention_splitk` / `turboquant_paged_attention_splitk` (`num_sink_tokens`) | Non-contiguous paged pool + sink/window Split-K visibility mask |
| **`CascadePrefixPaged`** (`cascade_paged`) | `f32`, `int8`, `fp8_e4m3`, `tq2_qjl`, `tq3_fast`, `tq3_qjl`, `tq4_fast`, `tq4_qjl` | `cascade_merge_lse` + Split-K paged suffix | Shared system-prompt KV reuse across continuous batches |

For hybrid SSM/DeltaNet/DeltaProduct/Mamba-2/GLA and looped architectures, pair `ComposableKvCache` (with `RecurrentKvCacheMode::{PerLoop, LastLoop}` and `rewind_layer_sequence`) with `RecurrentStatePool` (stream-ordered CoW snapshot/rollback) and model-agnostic `synop_compute::hybrid_ops` (`rmsnorm_zero_centered`, `rmsnorm_gated`, `adaln_rmsnorm`, `partial_mrope`, `causal_conv1d_silu`, `gated_deltanet_recurrence`, `gated_deltaproduct_recurrence`, `adaptive_delta_state_update`, `embedding_gather_f32`). All valid pairs are discoverable via `synop.serving_combos.list_serving_combinations()`. Live SM89/SM120 benchmarks are archived in `benchmarks/results/hw/serving_composable_matrix.md`.

For ultra-long sparse contexts (`MSA-2`), `OffloadedSparseKvPrefetcher` asynchronously stages cold host pages (`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`) via `LookaheadPrefetchTicket`.

### Step-by-Step KV Pool Capacity Sizing Formula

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

*Worked Example (RTX 6000 Ada 48 GB, 8B BF16 GQA-8, $L = 32$, $H_{\text{kv}} = 8$, $D_{\text{head}} = 128$, $P = 16$, BF16 KV)*:
- `16 GB` weights + `4 GB` headroom leaves `28 GB` KV budget.
- $\text{Block\_Bytes}_{\text{GQA}} = 2 \times 32 \times 16 \times 8 \times 128 \times 2\text{B} = 2{,}097{,}152\text{ B}$ (**2 MiB/page**).
- `total_blocks` $= 28\text{ GiB} / 2\text{ MiB} = 14{,}336$ pages → **229,376 concurrent KV tokens** (56 simultaneous 4k users, or >110 users with FP8 KV). Set `PrefixRadixCache` `max_cached_pages` to 25–50% of `total_blocks` and monitor `ServingEngine::slo_snapshot()["kv_used_pages"]` + `PrefixCacheMetrics`.
:::

:::details Diagnostics, Production Tuning & Troubleshooting Checklist
### Production Configuration Tuning

| Parameter | Recommended Starting Point | Tuning Trade-Off |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (decode-heavy) / `32` (long-context prefill) | Smaller pages cut tail waste & boost prefix cache hits; larger pages improve `paged_attention_splitk` coalescing. |
| **KV Precision (`KvBlockQuantDesc`)** | `BF16` baseline → `FP8` (`E4M3FN`) at ≥32k contexts | Halves KV VRAM & doubles concurrency; validate needle-in-a-haystack perplexity first. |
| **Chunked Prefill (`TokenBudgetPlanner`)** | `1024–2048` tokens/step (interactive) / `4096+` (batch) | Smaller budgets tighten p99 TPOT during long prompts; larger budgets raise prefill TFLOPS. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `25–50%` of `PagedKvPool` blocks | Safe to size aggressively because Priority-8 eviction reclaims idle prefix pages before preemption. |
| **Speculative Lookahead (`max_draft_tokens`)** | `4–6` (`MtpChain`/`DSparkConfidence`) / `8–16` (`DFlashBlockDiffusion`) | Raise at small batch sizes (1–8); auto-gate via `HardwareAwareConfidenceScheduler` at batch 32+. |
| **CUDA Graph Buckets (`DecodeGraphBucketRunner`)** | Powers of 2 (`1, 2, 4, 8, 16, 32, 64`) | Eliminates CPU launch tax for small-batch decode while bounding private-pool VA. |

### Common Serving Troubleshooting Playbook

| Symptom | Likely Root Cause | Concrete Fix in `synop-serve` |
| :--- | :--- | :--- |
| **KV Pool OOM / Preemption Spikes** | Undersized `PagedKvPool`, or leaked `PageLeaseGuard`s on aborted streams. | Switch KV to `FP8` (or MLA `absorbed_mla_paged_attention`), cap per-tenant `max_kv_pages` in `TenantSlaPolicy`, verify `KvCacheManager::used_pages` returns to 0 after drop. |
| **Prefill Tail Latency (p99 TTFT Spikes)** | Unchunked multi-thousand-token prompts blocking decode, or prefix misses. | Enable chunked prefill (`TokenBudgetPlanner` `1024–2048`), inspect `PrefixCacheMetrics`, align static system prompts on `page_size_tokens` boundaries. |
| **LoRA Rank / Adapter Slot Mismatch** | Unregistered `adapter_slot_id`, or rank $r$ exceeds dispatcher segment buffer. | Inspect `MultiLoraBatchDispatcher` active slots, confirm `AdapterId::as_overlay_tag()` matches loaded `AdapterLayerWeights`, raise `max_active_adapters_per_batch`. |
| **Low Speculative Acceptance (< 40%)** | Draft/target domain shift, high temperature ($T > 1.0$), or large batch saturation. | Enable `HardwareAwareConfidenceScheduler` (`DSparkConfidence`), switch to on-distribution `MtpChain`/`DFlashBlockDiffusion`, or disable speculation above batch 32. |
| **Prefix Cache Thrashing (0% Hit Rate)** | Dynamic timestamps/UUIDs at token 0, or mismatched `ModalityHash`/`adapter_slot_id`. | Move dynamic metadata to the **end** of the prompt so static instructions stay prefix-aligned; verify deterministic `modality_hash` inputs. |
| **Disaggregated Pool Stalls After Crash** | Stale remote KV lease open after prefill/decode peer disconnect. | Wire transport health monitors to `DisaggregatedKvTransferPort::handle_peer_abort` to inspect `PeerAbortReport` and reclaim orphaned `InFlightKvTransfer` pages. |

### Quick Verification Checklist (Layers 4–5)

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```
:::

---

**Next**: For C99/C++20, C#/.NET/Unity, TypeScript, Java/Kotlin, and Android/iOS serving bindings, see [08 — Polyglot Interop & Game/Mobile Engines](08-polyglot-interop-and-engines.md). For RL post-training pipelines that hot-swap updated weights into `ServingEngine`, see [05 — Universal RL & Post-Training](05-universal-rl-and-post-training.md).
