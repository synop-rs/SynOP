# 04 — Modelle & Hochdurchsatz-Serving (`synop-model` & `synop-serve`)

:::tldr
- **Ziel** | 31+ produktive Modellarchitekturen in `synop-model` (Schicht 4) zusammenbauen und über 6 Inferenzparadigmen in `synop-serve` (Schicht 5) ausliefern.
- **Reihenfolge** | `config.json` in eine eingefrorene Topologie parsen → `WeightBank` per mmap laden & `PrecisionMap`/`AdapterBank` binden → Continuous Batching mit Paged KV, Prefix-Radix-Wiederverwendung und spekulativem Decoding ausführen.
- **Garantie** | Strikte `INV-5`-Trennung (keine Trainingsschleifen, keine Optimierer, keine Basisgewichtskopien bei LoRA/CoW-Forks) und mathematisch verlustfreies Rejection Sampling.
:::

---

## 1. Eingefrorene Topologie (`synop-model`) vs. Serving-Engine (`synop-serve`)

`synop-model` erzwingt `#![forbid(unsafe_code)]` und trennt unveränderliche Graphstruktur, per mmap eingebundene Gewichte, Copy-on-Write-Laufzeitzustand, Präzisionsregeln und im Betrieb wechselbare Adapter in orthogonale Bänke. `synop-serve` konsumiert diese schreibgeschützten Bänke unter `INV-5` ohne fest verdrahtete Gerätezweige.

```mermaid
flowchart TD
    subgraph L4["Schicht 4 — synop-model (Eingefrorene Topologie &amp; Bänke)"]
        TOPO["Eingefrorene Topologie<br/>NetRegistry &amp; 31+ Rezepte"]
        WB["WeightBank<br/>Zero-Copy Mmap"]
        SB["StateBank<br/>O(1) CoW-Forks"]
        PM["PrecisionMap<br/>14 Quant-Presets"]
        AB["AdapterBank<br/>Lockfreies LoRA"]
        TOPO --> WB
        TOPO --> SB
        TOPO --> PM
        TOPO --> AB
    end

    subgraph L5["Schicht 5 — synop-serve (Reine Serving-Engine)"]
        RADIX["PrefixRadixCache<br/>4-Tupel-Key &amp; Paged KV"]
        EXEC["ContinuousBatch &amp; SGMV<br/>1x Basis-GEMM + LoRA"]
        SPEC["Spekulativer Verifier<br/>8 Strategien &amp; Rollback"]
        OUT["TokenStreamFrame<br/>Grammar-FSM + Telemetrie"]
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
Bildet einzelne oder geshardete Safetensors-v1-Dateien (`ShardedWeightManifest`, `SafetensorsWeightSource`) und quantisiertes GGUF v3 (`GgufWeightSource`) direkt über `WeightBufferView` ohne Float32-Expansion ab. Erzwingt `PathNormalizer`-ZIP-Slip-Schutz, `AliasGroupVerifier`-Tied-Weight-Checks und 32-Byte-RFC-7693-`Blake2b256`-Integritätsprüfsummen.

@card [STATE] `StateBank` ($O(1)$-CoW-Forks)
Funktionaler `Arc`-gestützter `ModelStateContainer` (`StateEpochStamp` 32B, `StateBranchId`) mit Nanosekunden-`fork_branch` für Beam Search und Tree-of-Thought-Rollouts. Deckt 4 Kernslots (`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`) plus Trajektorien-Slots (`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`) ab.

@card [PRECISION] `PrecisionMap` (Deklaratives SSOT)
`PrecisionMapManager` bindet jede kanonische `ParamPathId` über `PathGlobMatcher` an einen 64B-`PathPrecisionEntry` (`"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`). Bietet 14 `QuantRecipePreset`s, `KvCachePrecisionSpec`, `QatStePolicy` und bedingungsloses `GATE-07`-`F32`-Koordinaten-Pinning.

@card [ADAPTERS] `AdapterBank` (Lockfreie Overlays)
Speichert im Betrieb austauschbare `LoRA`-, `DoRA`-, `QLoRA`- und `Steering`-Adapter indiziert über `AdapterId` (`AdapterOverlayBinding`, `ScopedAdapterOverlay`) mit **0 Byte Basisgewichts-Duplizierung**. Kombiniert orthogonale `ParamTransform`s (`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`).
:::

> **Modalitäts-Integrität & native Tokenizer**: `ModalityRouter` erzeugt Fingerprints von Bild-, Audio- und 3D-Payloads als 32B-`ModalityHash` (`Blake2b256`) + 48B-`ModalitySpanHeader`, während `ActionSafetyBounds` robotische VLA-Ausgaben unter `GATE-07` begrenzt. `TokenizerLoader`/`TokenizerRegistry` parsen HuggingFace-`tokenizer.json` nativ ohne externe Crates über `ByteLevelBpeTokenizer`, `WordPieceTokenizer` und `UnigramTokenizer`.

---

## 2. Lebenszyklus von Anfrage bis Token

`ServingEngine` treibt eingehende Anfragen durch eine lockfreie Iterationsschleife, die gestückelte Prefill-Slices zusammen mit aktiven Decode-Tokens packt, um sowohl TTFT- als auch TPOT-SLOs zu schützen.

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client
    participant Batcher as ContinuousBatcher
    participant Radix as RadixPrefixCache
    participant KvPool as PagedKvPool
    participant Forward as Forward / SGMV
    participant Sampler as PhiloxSampler

    Client->>Batcher: Anfrage einreichen (TenantSlaPolicy)
    Batcher->>Radix: match_prefix(4-Tupel RadixEdgeKey)
    Radix-->>Batcher: Gecachte PagedBlockIds anhängen
    Batcher->>KvPool: Neue Pages leasen (PageLeaseGuard)
    Batcher->>Forward: StepSchedulePlan (Chunked Prefill + Decode)
    Forward->>Sampler: 1x Basis-GEMM + SGMV-Logits (+ K Drafts)
    Note over Sampler: GrammarBitmaskFsm + verlustfreies Rejection Sampling
    Sampler-->>KvPool: KvRewindReceipt bei Reject (atomarer Rollback)
    Sampler-->>Client: 32B TokenStreamFrame + HdrHistogram
```

:::steps
#### 1. Modelltopologie, Gewichte & Tokenizer laden
Parsen Sie `config.json` via `HfConfig::from_json_str` und bauen Sie eine eingefrorene `BuiltArchitecture` (`NetRegistry`, `ModelConfig` 64B, `ModelInstance`, `PathRegistry`, `WeightKeyMapper`) mit `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)`. Binden Sie Safetensors-/GGUF-Gewichte per mmap ein, prüfen Sie `Blake2b256`-Digests und laden Sie den nativen Tokenizer.

#### 2. Präzisionsregeln & Multi-LoRA-Adapter anhängen
Verknüpfen Sie Glob-Quantisierungsregeln im `PrecisionMapManager` und registrieren Sie Mandanten-Adapter in der `AdapterBank`. `MultiLoraBatchDispatcher` pinnt unveränderliche `Arc<AdapterOverlayBinding>`-Snapshots und gruppiert Batch-Tokens nach `adapter_slot_id` in 48B-GPU-POD-`SgmvSegmentEntry`-Deskriptoren (`SgmvBatchDescriptor`), während `WeightHotSwapCoordinator` neue Basisgewichte atomar per 48B-`WeightSwapReceipt` (mit eingebettetem 24B-`HalEventToken`) tauscht.

#### 3. Anfragen zulassen, Präfixe wiederverwenden & Prefill stückeln
`AdmissionGovernanceController::admit` erzwingt 48B-`TenantSlaPolicy`-WFQ-Budgets (`ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, `fair_share_weight`, `priority_tier`). `PrefixRadixCache::match_prefix` überspringt Prefill auf passenden 4-Tupel-`(tokens, adapter_slot_id, ModalityHash, kv_precision)`-Pages; `ContinuousBatchScheduler::plan_next_step` packt Chunked Prefill (`TokenBudgetPlanner` 48B) + Decode-Tokens und gibt ungenutzte Priority-8-Präfix-Pages (`RadixEvictionGuard`) frei, bevor `PreemptionCoordinator` eine aktive Sequenz verdrängt.

#### 4. Paged Decode, spekulative Verifikation & Streaming ausführen
Führen Sie 1× eingefrorenen Basis-Pass (`DecodeGraphBucketRunner`-CUDA-Graph-Buckets für Decode, `flash_attn_varlen` für Ragged Prefill) plus SGMV-Adapter-Deltas über `PagedKvPool` (`KvBlockQuantDesc` 48B, `PageLeaseGuard`) aus. Wenden Sie `GrammarBitmaskFsm` (32× `BitPackedWord`), `LogitProcessorChain` (`NoRepeatNGramLogitsProcessor`, `Typical`/`Epsilon`/`Eta`-Warper), `StatelessTokenSampler` (`Philox4x32`), `StopCriteriaEvaluator`, UTF-8-Streaming-`ByteVocabDetokenizer` in 32B-`TokenStreamFrame` auf `ServingTransportPort` sowie lockfreies `LiveTelemetrySidecar` (`LockFreeHdrHistogram` + `BoundedTelemetryRing` + `ServingSloSnapshot`) an.
:::

### Exakte Garantie für verlustfreies Rejection Sampling

Gegeben $K$ Draft-Tokens $x_1, \dots, x_K \sim q(x)$ und ein gebatchter Target-Pass mit $p(x_1), \dots, p(x_{K+1})$: Ziehen Sie zustandslos $u_i \sim \text{Uniform}(0, 1)$ aus `Philox4x32` und akzeptieren Sie $x_i$ genau dann, wenn gilt:

$$
u_i \le \min\!\left(1,\, \frac{p(x_i)}{q(x_i)}\right)
$$

Bei der ersten Ablehnung $j$ wird ein Residual-Korrekturtoken aus $\text{norm}(\max(0,\, p(x) - q(x)))$ gezogen und sowohl `KvCacheManager` (`KvRewindReceipt`, 32B) als auch `PagedStatePool` (SSM/SNN-CoW-Rollback) atomar auf Position $j$ zurückgerollt. Die resultierende Verteilung ist mathematisch identisch zu reinem Target-Sampling.

---

## 3. Hardware-Backend-Wahl & Abwägungen

SynOP isoliert gradientenhaltenden Trainingszustand von reinem Inferenz-Serving, sodass Serving-Binaries keinen Optimierer-Overhead tragen und sauber über sechs Hardware-Backends laufen.

:::compare
@col a Trainings-Engine (`synop-autograd`)
- **Zustand**: Hält Forward-Aktivierungen auf dem `Tape` für VJP/JVP/IFT/ODE-Backward-Pässe und alloziert 1×–2× Optimierer-Momente (`AdamW`, `Muon`, `Lion`).
- **Mutation**: Aktualisiert geshardete Gewichte (`synop-dist` FSDP2/TP/CP/EP/PP) ausschließlich über `VerifiedGrads`-Endlichkeitsprüfungen.
- **Übergabe**: Veröffentlicht trainierte Gewichte ohne Starvation ins laufende Serving via `WeightHotSwapCoordinator` (`WeightSwapReceipt`).

@col b Reine Inferenz-Engine (`synop-serve`)
- **Invariante (`INV-5`)**: Keine Trainingsschleifen, keine Autograd-Tapes, keine Optimierer und keine fest verdrahteten Gerätezweige.
- **Speicher**: Unveränderliche Mmap-`WeightBank`, $O(1)$-CoW-`StateBank`, fragmentierungsfreier `PagedKvPool` und Priority-8-`PrefixRadixCache`.
- **Durchsatz**: Continuous Iteration Batching, SGMV-Multi-LoRA, 8 spekulative Strategien, disaggregiertes Prefill/Decode und 6 Deployment-Paradigmen (`PipelineRegistry`).
:::

:::cards
@card [CUDA / ROCM] Rechenzentrums- & Workstation-GPUs
Dynamischer `libcuda`/`libamdhip64`-Dispatch mit FlashAttention 1–4 (`wgmma`/`tcgen05`), FP8/NVFP4 Tensor Cores, `DecodeGraphBucketRunner`-CUDA-Graph-Buckets und disaggregiertem RDMA/NVLink-KV-Streaming.

@card [CPU] Parallel-CPU & Edge-Hosts
OpenMP-freier `CpuWorkStealingPool` + AVX2/AVX-512/NEON-`SimdKernelVTable` mit In-Place-GGUF-(`Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`)-GEMV direkt aus mmap.

@card [METAL] Apple Silicon UMA
4-stufige M1–M4-Unified-Memory-Zero-Copy-Puffer, 3-stufiges AOT-Metallib-Caching und `MTLSharedEvent`-Synchronisation in einer abhängigkeitsfreien Einzel-Binary.

@card [VULKAN / TPU / OOT] Mobile, Cloud TPU & NPUs
Vulkan 1.3 SPIR-V + Timeline Semaphores für Android/Desktop/UE5/Unity (`InMemoryFrameTransport`), OpenXLA PJRT (`libtpu.so`) für Cloud TPU v4–v6e und offene `HalDeviceRegistry` (`OOT_BASE`) für eigene NPUs.
:::

---

## 4. Lauffähige Serving- & Multi-LoRA-Beispiele

Wechseln Sie die Tabs für Python- und Rust-Workflows zu Paged-KV-Allokation, 4-Tupel-Prefix-Caching, Modellrezept-Laden, nativer Tokenisierung, Multi-LoRA-Dispatch und SLA-Governance.

:::tabs group=serve
@tab [py-serve] Python: Paged KV, Radix-Cache & Sampling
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

@tab [py-model] Python: Modellrezept & nativen Tokenizer laden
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

@tab [rs-serve] Rust: ServingEngine, Multi-LoRA & SLA-Governance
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

## 5. Detailreferenz

:::details 31+ integrierte Modellrezepte & 6 Serving-Paradigmen
### Alle 31+ integrierten Modellrezepte (`ArchitectureRegistry::with_builtins()`)

Deckt 35+ HuggingFace-`model_type`s über einen abhängigkeitsfreien RFC-8259-JSON-Parser (`HfConfig::from_json_str`) ab:

| Modalität / Paradigma | Integrierte Rezept-Structs (`synop_model::recipe`) | Unterstützte Modellfamilien (`model_type`) |
| :--- | :--- | :--- |
| **Autoregressive LLMs & Frontier** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1–4, Qwen 2–4, Mistral, Mixtral, Gemma 1–3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **Lineare, SSM- & Hybrid-Sequenzen** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, Hybrid-Transformer-SSM, TTT-Linear / Titans, H-Net dynamisches Chunking |
| **Vision & Multimodal** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, VLM (`EncoderProjectorBridge`), Deformable DETR |
| **Diffusion, Flow & diskrete DLM** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR (1-Pass-Hybrid AR/Diffusion), Diffusion-Gemma |
| **Audio & Sprache** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, RNN-T-Streaming-Transducer, Multi-Codebook-Audio-Codec-LMs (RVQ/FSQ) |
| **World & Physical AI / Robotik** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Cosmos- / Genie- / DIAMOND- / V-JEPA2-AC-Weltmodelle, VLA-Policies mit `ActionSafetyBounds` |
| **3D, Scientific & Neuromorphic** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, Instant-NGP HashGrid NeRF, FNO-2D-PDE-Solver, GPS äquivariante Graph-Transformer, Spikformer, AELIF SNN |

### Alle 6 Serving-Paradigmen (`PipelineRegistry` & `ServingPipeline`)

| # | Serving-Paradigma | Integrierte Pipeline / Primitive | Deployment-Rezept |
| :-: | :--- | :--- | :--- |
| **1** | **Autoregressives Token-Streaming** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | LLMs/VLMs mit Chunked Prefill (`TokenBudgetPlanner`), FP8/BF16-Paged-KV, Prefix-Caching und `MtpChain`/`DSparkConfidence`. |
| **2** | **Iteratives Denoising / Flow & diskrete DLM** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | DiT, Flux, SD3, DMD2/sCM 1–4-Schritt-Generatoren; `Philox4x32`-Seeds pro Anfrage über gebatchte CFG-Schritte fixieren. |
| **3** | **Audio, World-Rollout & Echtzeitsteuerung** | `AutoregressivePipeline`, `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + NaN-Notstopp) | Whisper/Conformer-RNNT-ASR, Cosmos/Genie-Rollouts oder 10–500-Hz-Robotik-VLA-Regelschleifen mit Mikrosekunden-Deadlines. |
| **4** | **Embedding- & Reranking-Batches** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + L2-Norm) | Bidirektionale Encoder (BERT, XLM-R, BGE, E5); `total_blocks = 0` setzen und `flash_attn_varlen`-Ragged-Packing maximieren. |
| **5** | **Disaggregiertes Prefill / Decode** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `DisaggRole::{Prefill,Decode}`, `KvTransferBackend`, `CoalescedPageRun` (32B), `VerifiedRemoteSlabGrant`, `handle_peer_abort` (`PeerAbortReport`) | Rechengebundener Prefill-Pool streamt koaleszierte KV-Runs per RDMA/NVLink/IPC/InProcess an den HBM-gebundenen Decode-Pool; Peer-Ausfälle geben `InFlightKvTransfer`-Leases deterministisch frei. |
| **6** | **Edge- / Mobile- / Game-Einzel-Binary** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (32B `TokenStreamFrame`) | Abhängigkeitsfreie Binary auf CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM und UE5 (`-fno-exceptions -fno-rtti`). |
:::

:::details Hardware-HAL-Backend-Matrix (CPU / CUDA / ROCm / Metal / Vulkan / TPU / OOT)
Der gesamte Serving-Code in `synop-serve` ist hardwareunabhängig; `synop-hal` erkennt Herstellertreiber dynamisch zur Laufzeit (`DynamicLib`) und koordiniert geräteübergreifende Pufferübergaben über das 24-Byte-POD-`HalEventToken`.

| Backend | Hardware-Abdeckung | Serving-Laufzeit-Highlights |
| :--- | :--- | :--- |
| **Parallel-CPU** | x86_64 (AVX2+FMA/AVX-512), ARM64 (NEON) | OpenMP-freier `CpuWorkStealingPool`, BLIS-GEMM, In-Place-GGUF-`Q4_0`/`Q4_K`/`Q8_0`-GEMV, NUMA-gepinnte Slabs. |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell `SM100`/`SM120`) | FA1–FA4 (`wgmma`/`tcgen05`), FP8/NVFP4 Tensor Cores, `DecodeGraphBucketRunner` Private-Pool-CUDA-Graphs, `CudaVmmService`, `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | Dynamisches `libamdhip64` + `libhiprtc`-JIT (`HiprtcCompiler`), native `F8E4M3FNUZ`/`F8E5M2FNUZ`-FP8-Unterstützung. |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | 4-stufige UMA-Zero-Copy-Host/GPU-Puffer, 3-stufiger AOT-Metallib-Cache, `MTLSharedEvent`. |
| **Vulkan 1.3** | Desktop, Android, Embedded-GPUs | SPIR-V-Compute-Shader, `VkFence` & Timeline Semaphores für Game-Engines & Mobile. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | Direkte OpenXLA-PJRT-C-API (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **Edge-NPU & OOT** | Eigene NPUs & neuromorphe Beschleuniger | Offene `HalDeviceRegistry` (`DeviceKind::OOT_BASE`) ohne Änderungen am SynOP-Kern. |
:::

:::details Serving-Funktionen: Spekulatives Decoding, SGMV-Multi-LoRA & KV-Cache-Budgetierung
### 8 integrierte spekulative Strategien (`SpecDraftStrategy`)

| Strategie | Extra-Parameter / Speicher | Separater Draft-Checkpoint? | Idealer Workload & Batch-Bereich |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | Kompakter Gated-RNN-Drafter (`DSparkConfidenceDrafter`) | Ja | Interaktiver Chat (`Batch 1–16`); `HardwareAwareConfidenceScheduler` passt $K$ automatisch aus Roofline + Konfidenz an. |
| **`DFlashBlockDiffusion`** | Leichtgewichtiger nicht-kausaler Block-Head (`DFlashBlockDiffusionDrafter`) | Ja | Reasoning / lange CoTs, bei denen 8–16 parallele Draft-Tokens schwere Zielgewichte amortisieren. |
| **`MtpChain`** | Native MTP-Heads (`MtpModuleChain` / `MtpDepthHead`) | Nein | Sofortiger Speedup ohne Zusatzsetup, sobald Basisgewichte MTP-Heads enthalten (DeepSeek-V3 / Raon). |
| **`TiDarSelfDraft`** | 0 Extra-Parameter | Nein | Hybride AR/Diffusionsmodelle (`TiDARRecipe`), die vorige Tokens prüfen und den nächsten Block in 1 Pass entwerfen. |
| **`DraftModel`** | Kleines Begleitmodell (z. B. 1B für 70B) | Ja (gleicher Tokenizer) | Klassisches spekulatives Decoding mit passendem Geschwistermodell. |
| **`EagleTree` / `MedusaHeads`** | Feature-Level-Baum / Multi-Heads (`SpecTreeCandidate`) | Ja | Coding-/Mathe-Aufgaben bei niedriger Temperatur mit baumstrukturierter Verifikation. |
| **`PromptNgram`** | 0 Extra-Parameter | Nein | Code-Edits, RAG-Zusammenfassungen und Umschreibungen mit kopierten Prompt-Spannen. |

### SGMV-Multi-LoRA-Ausführung

`MultiLoraBatchDispatcher` führt 1× gemeinsame eingefrorene Basis-GEMM über alle Mandanten im Continuous Batch aus und überlagert anschließend jedes `SgmvSegmentEntry`-Niedrigrang-Delta (48B GPU-POD) in-place:

$$
\Delta W \cdot x = \frac{\alpha}{r}\, B(A \cdot x)
$$

### KV-Cache-Speicherrechnung: MHA vs. GQA-8 vs. absorbiertes MLA

Referenz: 64-Schichten-Modell, `hidden_size = 5120`, `head_dim = 128`, `BF16`-KV (2B/Elem), 32.768-Token-Kontext:

| Attention-Architektur | Serving-Kernel (`synop-compute`) | KV-Bytes / Token / Schicht | Gesamt-KV-RAM (1 Seq @ 32k) | Parallele 32k-Seqs in 48 GB |
| :--- | :--- | :--- | :---: | :---: |
| **Standard-MHA** (40 KV-Heads) | `paged_attention_splitk` | $2 \times 40 \times 128 \times 2\text{B} = 20{,}480\text{ B}$ | **42.9 GB** | 1 Seq |
| **GQA-8** (8 KV-Heads, z. B. Llama-3) | `paged_attention_splitk` | $2 \times 8 \times 128 \times 2\text{B} = 4{,}096\text{ B}$ | **8.59 GB** | 5 Seqs |
| **Absorbiertes MLA** ($d_c = 512$, $d_{\text{rope}} = 64$) | `absorbed_mla_paged_attention` | $(512 + 64) \times 2\text{B} = 1{,}152\text{ B}$ | **2.42 GB** | **19 Seqs** (3.6× gegenüber GQA) |
| **Absorbiertes MLA + FP8-KV** (1B/Elem) | `absorbed_mla_paged_attention` | $(512 + 64) \times 1\text{B} = 576\text{ B}$ | **1.21 GB** | **39 Seqs** |

Für ultralange spärliche Kontexte (`MSA-2`) lädt `OffloadedSparseKvPrefetcher` kalte Host-Pages (`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`) asynchron über `LookaheadPrefetchTicket` vor.

### Schrittweise Formel zur KV-Pool-Dimensionierung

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

*Rechenbeispiel (RTX 6000 Ada 48 GB, 8B BF16 GQA-8, $L = 32$, $H_{\text{kv}} = 8$, $D_{\text{head}} = 128$, $P = 16$, BF16-KV)*:
- `16 GB` Gewichte + `4 GB` Reserve lassen `28 GB` KV-Budget.
- $\text{Block\_Bytes}_{\text{GQA}} = 2 \times 32 \times 16 \times 8 \times 128 \times 2\text{B} = 2{,}097{,}152\text{ B}$ (**2 MiB/Page**).
- `total_blocks` $= 28\text{ GiB} / 2\text{ MiB} = 14{,}336$ Pages → **229.376 parallele KV-Tokens** (56 gleichzeitige 4k-Nutzer oder >110 Nutzer mit FP8-KV). Setzen Sie `PrefixRadixCache` `max_cached_pages` auf 25–50 % von `total_blocks` und überwachen Sie `ServingEngine::slo_snapshot()["kv_used_pages"]` + `PrefixCacheMetrics`.
:::

:::details Diagnostik, Produktions-Tuning & Fehlerbehebungs-Checkliste
### Produktions-Konfigurationstuning

| Parameter | Empfohlener Startwert | Tuning-Abwägung |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (decode-lastig) / `32` (Langkontext-Prefill) | Kleinere Pages senken Verschnitt & steigern Prefix-Treffer; größere Pages verbessern `paged_attention_splitk`-Koaleszierung. |
| **KV-Präzision (`KvBlockQuantDesc`)** | `BF16`-Baseline → `FP8` (`E4M3FN`) ab ≥32k Kontext | Halbiert KV-VRAM & verdoppelt Parallelität; Needle-in-a-Haystack-Perplexität vorab prüfen. |
| **Chunked Prefill (`TokenBudgetPlanner`)** | `1024–2048` Tokens/Schritt (interaktiv) / `4096+` (Batch) | Kleinere Budgets straffen p99-TPOT bei langen Prompts; größere Budgets erhöhen Prefill-TFLOPS. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `25–50%` der `PagedKvPool`-Blöcke | Kann großzügig dimensioniert werden, da Priority-8-Eviction freie Präfix-Pages vor jeder Preemption zurückholt. |
| **Spekulativer Lookahead (`max_draft_tokens`)** | `4–6` (`MtpChain`/`DSparkConfidence`) / `8–16` (`DFlashBlockDiffusion`) | Bei kleinen Batches (1–8) erhöhen; ab Batch 32+ per `HardwareAwareConfidenceScheduler` automatisch drosseln. |
| **CUDA-Graph-Buckets (`DecodeGraphBucketRunner`)** | Zweierpotenzen (`1, 2, 4, 8, 16, 32, 64`) | Beseitigt CPU-Launch-Overhead bei Small-Batch-Decode und begrenzt Private-Pool-VA. |

### Häufige Serving-Probleme & Lösungen

| Symptom | Wahrscheinliche Ursache | Konkreter Fix in `synop-serve` |
| :--- | :--- | :--- |
| **KV-Pool-OOM / Preemption-Spitzen** | Unterdimensionierter `PagedKvPool` oder geleakte `PageLeaseGuard`s bei abgebrochenen Streams. | KV auf `FP8` (oder MLA `absorbed_mla_paged_attention`) umstellen, `max_kv_pages` pro Mandant in `TenantSlaPolicy` deckeln, prüfen ob `KvCacheManager::used_pages` nach Drop auf 0 sinkt. |
| **Prefill-Tail-Latenz (p99-TTFT-Spitzen)** | Unzerteilte Multi-Tausend-Token-Prompts blockieren Decode oder verfehlen den Präfix-Cache. | Chunked Prefill (`TokenBudgetPlanner` `1024–2048`) aktivieren, `PrefixCacheMetrics` prüfen, statische System-Prompts auf `page_size_tokens`-Grenzen ausrichten. |
| **LoRA-Rang- / Adapter-Slot-Fehler** | Nicht registrierte `adapter_slot_id` oder Rang $r$ übersteigt Dispatcher-Segmentpuffer. | Aktive Slots in `MultiLoraBatchDispatcher` prüfen, `AdapterId::as_overlay_tag()` mit geladenen `AdapterLayerWeights` abgleichen, `max_active_adapters_per_batch` anheben. |
| **Geringe spekulative Akzeptanz (< 40 %)** | Domain-Shift zwischen Draft und Target, hohe Temperatur ($T > 1.0$) oder hohe Batch-Auslastung. | `HardwareAwareConfidenceScheduler` (`DSparkConfidence`) aktivieren, auf In-Distribution-`MtpChain`/`DFlashBlockDiffusion` wechseln oder Spekulation ab Batch 32 deaktivieren. |
| **Prefix-Cache-Thrashing (0 % Trefferrate)** | Dynamische Zeitstempel/UUIDs ab Token 0 oder abweichender `ModalityHash`/`adapter_slot_id`. | Dynamische Metadaten ans **Ende** des Prompts verschieben, damit statische Instruktionen präfix-ausgerichtet bleiben; deterministische `modality_hash`-Eingaben prüfen. |
| **Disaggregierter Pool hängt nach Absturz** | Verwaiste Remote-KV-Lease nach Verbindungsabbruch eines Prefill-/Decode-Peers. | Transport-Health-Checks mit `DisaggregatedKvTransferPort::handle_peer_abort` verbinden, `PeerAbortReport` auswerten und verwaiste `InFlightKvTransfer`-Pages zurückfordern. |

### Schnelle Verifikations-Checkliste (Schichten 4–5)

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```
:::

---

**Weiter**: Für C99/C++20-, C#/.NET/Unity-, TypeScript-, Java/Kotlin- und Android/iOS-Serving-Bindungen siehe [08 — Polyglot-Interop & Game-/Mobile-Engines](08-polyglot-interop-and-engines.md). Für RL-Post-Training-Pipelines mit Hot-Swap aktualisierter Gewichte in die `ServingEngine` siehe [05 — Universal RL & Post-Training](05-universal-rl-and-post-training.md).
