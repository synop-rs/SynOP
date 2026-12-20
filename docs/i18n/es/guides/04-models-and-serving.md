# 04 — Modelos y serving de alto rendimiento (`synop-model` y `synop-serve`)

:::tldr
- **Objetivo** | Componer más de 31 arquitecturas de producción en `synop-model` (Capa 4) y servirlas mediante 6 paradigmas de inferencia en `synop-serve` (Capa 5).
- **Orden** | Analizar `config.json` en una topología congelada → mapear `WeightBank` y vincular `PrecisionMap`/`AdapterBank` → ejecutar batching continuo con KV paginado, reutilización radix de prefijos y decodificación especulativa.
- **Garantía** | Separación estricta `INV-5` (cero bucles de entrenamiento, cero optimizadores, cero copias de pesos base para LoRA/bifurcaciones CoW) y muestreo por rechazo matemáticamente sin pérdida.
:::

---

## 1. Topología congelada (`synop-model`) frente a motor de serving (`synop-serve`)

`synop-model` impone `#![forbid(unsafe_code)]` y separa la estructura inmutable del grafo, los pesos mapeados en memoria, el estado Copy-on-Write en runtime, las reglas de precisión y los adaptadores intercambiables en bancos ortogonales. `synop-serve` consume esos bancos de solo lectura bajo `INV-5` sin ramas de dispositivo codificadas de forma fija.

```mermaid
flowchart TD
    subgraph L4["Capa 4 — synop-model (Topología congelada y bancos)"]
        TOPO["Topología congelada<br/>NetRegistry y 31+ recetas"]
        WB["WeightBank<br/>Mmap sin copia"]
        SB["StateBank<br/>Forks CoW O(1)"]
        PM["PrecisionMap<br/>14 presets Quant"]
        AB["AdapterBank<br/>LoRA sin bloqueos"]
        TOPO --> WB
        TOPO --> SB
        TOPO --> PM
        TOPO --> AB
    end

    subgraph L5["Capa 5 — synop-serve (Motor puro de serving)"]
        RADIX["PrefixRadixCache<br/>Clave 4-tupla y KV paginado"]
        EXEC["ContinuousBatch y SGMV<br/>1x GEMM base + LoRA"]
        SPEC["Verificador especulativo<br/>8 estrategias y rollback"]
        OUT["TokenStreamFrame<br/>FSM gramática + telemetría"]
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
@card [PESOS] `WeightBank` (sin copia)
Mapea Safetensors v1 individuales o particionados (`ShardedWeightManifest`, `SafetensorsWeightSource`) y GGUF v3 cuantizados (`GgufWeightSource`) directamente vía `WeightBufferView` sin expandir a float32. Aplica bloqueo ZIP-slip con `PathNormalizer`, validación de pesos atados con `AliasGroupVerifier` y resúmenes de integridad `Blake2b256` RFC 7693 de 32 bytes.

@card [ESTADO] `StateBank` (forks CoW $O(1)$)
Contenedor funcional `ModelStateContainer` respaldado por `Arc` (`StateEpochStamp` 32B, `StateBranchId`) con `fork_branch` en nanosegundos para beam search y rollouts Tree-of-Thought. Cubre 4 ranuras base (`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`) más ranuras de trayectoria (`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`).

@card [PRECISIÓN] `PrecisionMap` (SSOT declarativo)
`PrecisionMapManager` enlaza cada `ParamPathId` canónico a un `PathPrecisionEntry` de 64B mediante `PathGlobMatcher` (`"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`). Incluye 14 `QuantRecipePreset`, `KvCachePrecisionSpec`, `QatStePolicy` y fijación incondicional de coordenadas `F32` bajo `GATE-07`.

@card [ADAPTADORES] `AdapterBank` (capas superpuestas sin bloqueos)
Almacena adaptadores `LoRA`, `DoRA`, `QLoRA` y `Steering` intercambiables en caliente indexados por `AdapterId` (`AdapterOverlayBinding`, `ScopedAdapterOverlay`) con **0 bytes de duplicación de pesos base**. Compone `ParamTransform` ortogonales (`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`).
:::

> **Integridad modal y tokenizadores nativos**: `ModalityRouter` genera huellas digitales de imágenes, audio y cargas 3D en `ModalityHash` (`Blake2b256`) de 32B + `ModalitySpanHeader` de 48B, mientras `ActionSafetyBounds` acota salidas robóticas VLA bajo `GATE-07`. `TokenizerLoader`/`TokenizerRegistry` analizan `tokenizer.json` de HuggingFace de forma nativa sin crates externos en `ByteLevelBpeTokenizer`, `WordPieceTokenizer` y `UnigramTokenizer`.

---

## 2. Ciclo de vida de petición a token

`ServingEngine` conduce las peticiones entrantes a través de un bucle por iteración sin bloqueos que empaqueta fragmentos de prefill junto a tokens activos de decodificación para proteger los SLO de TTFT y TPOT.

```mermaid
sequenceDiagram
    autonumber
    participant Client as Cliente
    participant Batcher as ContinuousBatcher
    participant Radix as RadixPrefixCache
    participant KvPool as PagedKvPool
    participant Forward as Forward / SGMV
    participant Sampler as PhiloxSampler

    Client->>Batcher: Enviar petición (TenantSlaPolicy)
    Batcher->>Radix: match_prefix(RadixEdgeKey de 4-tupla)
    Radix-->>Batcher: Adjuntar PagedBlockIds en caché
    Batcher->>KvPool: Arrendar páginas nuevas (PageLeaseGuard)
    Batcher->>Forward: StepSchedulePlan (prefill fragmentado + decode)
    Forward->>Sampler: 1x GEMM base + logits SGMV (+ K borradores)
    Note over Sampler: GrammarBitmaskFsm + muestreo por rechazo sin pérdida
    Sampler-->>KvPool: KvRewindReceipt al rechazar (rollback atómico)
    Sampler-->>Client: TokenStreamFrame 32B + HdrHistogram
```

:::steps
#### 1. Cargar topología del modelo, pesos y tokenizador
Analice `config.json` mediante `HfConfig::from_json_str` y construya una `BuiltArchitecture` congelada (`NetRegistry`, `ModelConfig` 64B, `ModelInstance`, `PathRegistry`, `WeightKeyMapper`) con `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)`. Mapee pesos Safetensors/GGUF, verifique resúmenes `Blake2b256` y cargue el tokenizador nativo.

#### 2. Adjuntar reglas de precisión y adaptadores Multi-LoRA
Vincule reglas de cuantización por patrón glob en `PrecisionMapManager` y registre adaptadores por inquilino en `AdapterBank`. `MultiLoraBatchDispatcher` fija instantáneas inmutables `Arc<AdapterOverlayBinding>` y agrupa tokens del lote por `adapter_slot_id` en descriptores POD de GPU `SgmvSegmentEntry` de 48B (`SgmvBatchDescriptor`), mientras `WeightHotSwapCoordinator` sustituye pesos base atómicamente vía `WeightSwapReceipt` de 48B (con `HalEventToken` de 24B embebido).

#### 3. Admitir peticiones, reutilizar prefijos y fragmentar prefill
`AdmissionGovernanceController::admit` aplica presupuestos WFQ de `TenantSlaPolicy` (48B: `ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, `fair_share_weight`, `priority_tier`). `PrefixRadixCache::match_prefix` omite el prefill en páginas coincidentes por 4-tupla `(tokens, adapter_slot_id, ModalityHash, kv_precision)`; `ContinuousBatchScheduler::plan_next_step` combina prefill fragmentado (`TokenBudgetPlanner` 48B) + decodificación y reclama páginas inactivas de prefijo de prioridad 8 (`RadixEvictionGuard`) antes de que `PreemptionCoordinator` desaloje secuencias activas.

#### 4. Ejecutar decodificación paginada, verificación especulativa y streaming
Ejecute 1× pasada base congelada (buckets CUDA Graph `DecodeGraphBucketRunner` en decode, `flash_attn_varlen` en prefill irregular) más deltas SGMV sobre `PagedKvPool` (`KvBlockQuantDesc` 48B, `PageLeaseGuard`). Aplique `GrammarBitmaskFsm` (32× `BitPackedWord`), `LogitProcessorChain` (`NoRepeatNGramLogitsProcessor`, modificadores `Typical`/`Epsilon`/`Eta`), `StatelessTokenSampler` (`Philox4x32`), `StopCriteriaEvaluator`, `ByteVocabDetokenizer` UTF-8 en streaming hacia `TokenStreamFrame` de 32B en `ServingTransportPort` y `LiveTelemetrySidecar` sin bloqueos (`LockFreeHdrHistogram` + `BoundedTelemetryRing` + `ServingSloSnapshot`).
:::

### Garantía exacta de muestreo por rechazo sin pérdida

Dados $K$ tokens borrador $x_1, \dots, x_K \sim q(x)$ y una pasada objetivo por lotes que produce $p(x_1), \dots, p(x_{K+1})$, extraiga $u_i \sim \text{Uniform}(0, 1)$ sin estado desde `Philox4x32` y acepte $x_i$ si y solo si:

$$
u_i \le \min\!\left(1,\, \frac{p(x_i)}{q(x_i)}\right)
$$

En el primer rechazo $j$, muestree un token de corrección residual de $\text{norm}(\max(0,\, p(x) - q(x)))$ y rebobine atómicamente tanto `KvCacheManager` (`KvRewindReceipt`, 32B) como `PagedStatePool` (rollback CoW de SSM/SNN) a la posición $j$. La distribución resultante es matemáticamente idéntica al muestreo solo con el modelo objetivo.

---

## 3. Selección de backend de hardware y compromisos

SynOP aísla el estado de entrenamiento que retiene gradientes del serving de inferencia pura para que los binarios de serving no arrastren sobrecarga de optimizadores y operen limpiamente en seis backends de hardware.

:::compare
@col a Motor de entrenamiento (`synop-autograd`)
- **Estado**: Conserva activaciones forward en `Tape` para pasadas backward VJP/JVP/IFT/ODE y reserva 1×–2× momentos de optimizador (`AdamW`, `Muon`, `Lion`).
- **Mutación**: Actualiza pesos particionados (`synop-dist` FSDP2/TP/CP/EP/PP) estrictamente a través de comprobaciones de finitud `VerifiedGrads`.
- **Entrega**: Publica pesos entrenados en serving activo mediante `WeightHotSwapCoordinator` sin inanición (`WeightSwapReceipt`).

@col b Motor puro de inferencia (`synop-serve`)
- **Invariante (`INV-5`)**: Cero bucles de entrenamiento, cero cintas autograd, cero optimizadores y cero ramas de dispositivo codificadas de forma fija.
- **Memoria**: `WeightBank` mmap inmutable, `StateBank` CoW $O(1)$, `PagedKvPool` sin fragmentación y `PrefixRadixCache` de prioridad 8.
- **Rendimiento**: Batching continuo por iteración, Multi-LoRA SGMV, 8 estrategias especulativas, prefill/decode desagregado y 6 paradigmas de despliegue (`PipelineRegistry`).
:::

:::cards
@card [CUDA / ROCM] GPUs de centro de datos y estación de trabajo
Despacho dinámico `libcuda`/`libamdhip64` con FlashAttention 1–4 (`wgmma`/`tcgen05`), Tensor Cores FP8/NVFP4, buckets CUDA Graph `DecodeGraphBucketRunner` y transferencia KV desagregada por RDMA/NVLink.

@card [CPU] CPU paralela y hosts edge
`CpuWorkStealingPool` sin OpenMP + `SimdKernelVTable` AVX2/AVX-512/NEON ejecutando GEMV GGUF in situ (`Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`) directamente desde mmap.

@card [METAL] Apple Silicon UMA
Búferes de memoria unificada sin copia en 4 niveles M1–M4, caché Metallib AOT de 3 niveles y sincronización `MTLSharedEvent` en un único binario sin dependencias.

@card [VULKAN / TPU / OOT] Móvil, Cloud TPU y NPUs
Vulkan 1.3 SPIR-V + Timeline Semaphores para Android/escritorio/UE5/Unity (`InMemoryFrameTransport`), OpenXLA PJRT (`libtpu.so`) para Cloud TPU v4–v6e y `HalDeviceRegistry` abierto (`OOT_BASE`) para NPUs personalizadas.
:::

---

## 4. Ejemplos ejecutables de serving y Multi-LoRA

Cambie de pestaña para revisar flujos en vivo en Python y Rust que cubren asignación de KV paginado, caché de prefijos por 4-tupla, carga de recetas de modelos, tokenización nativa, despacho Multi-LoRA y gobernanza SLA.

:::tabs group=serve
@tab [py-serve] Python: KV paginado, caché Radix y muestreo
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

@tab [py-model] Python: cargar receta de modelo y tokenizador nativo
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

@tab [rs-serve] Rust: ServingEngine, Multi-LoRA y gobernanza SLA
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

## 5. Referencia técnica

:::details 31+ recetas integradas de modelos y 6 paradigmas de serving
### Todas las 31+ recetas integradas (`ArchitectureRegistry::with_builtins()`)

Cubre más de 35 `model_type` de HuggingFace mediante un analizador JSON RFC 8259 sin crates externos (`HfConfig::from_json_str`):

| Modalidad / Paradigma | Estructuras de receta integradas (`synop_model::recipe`) | Familias de modelos soportadas (`model_type`) |
| :--- | :--- | :--- |
| **LLMs autorregresivos y frontera** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1–4, Qwen 2–4, Mistral, Mixtral, Gemma 1–3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **Secuencias lineales, SSM e híbridas** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, Hybrid Transformer-SSM, TTT-Linear / Titans, fragmentación dinámica H-Net |
| **Visión y multimodal** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, VLM (`EncoderProjectorBridge`), Deformable DETR |
| **Difusión, flujo y DLM discreto** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR (híbrido AR/difusión en 1 pasada), Diffusion-Gemma |
| **Audio y voz** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, transductores streaming RNN-T, Audio Codec-LMs multi-codebook (RVQ/FSQ) |
| **Modelos de mundo y robótica VLA** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Modelos de mundo Cosmos / Genie / DIAMOND / V-JEPA2-AC, políticas VLA con `ActionSafetyBounds` |
| **3D, científico y neuromórfico** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, Instant-NGP HashGrid NeRF, solvers PDE FNO-2D, Graph Transformers equivariantes GPS, Spikformer, AELIF SNN |

### Los 6 paradigmas de serving (`PipelineRegistry` y `ServingPipeline`)

| # | Paradigma de serving | Pipeline / Primitivas integradas | Receta de despliegue |
| :-: | :--- | :--- | :--- |
| **1** | **Streaming autorregresivo de tokens** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | LLMs/VLMs con prefill fragmentado (`TokenBudgetPlanner`), KV paginado FP8/BF16, caché de prefijos y `MtpChain`/`DSparkConfidence`. |
| **2** | **Eliminación iterativa / flujo y DLM discreto** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | Generadores DiT, Flux, SD3, DMD2/sCM en 1–4 pasos; fije semillas `Philox4x32` por petición a través de pasos CFG por lotes. |
| **3** | **Audio, rollouts de mundo y control en tiempo real** | `AutoregressivePipeline`, `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + parada de emergencia NaN) | ASR Whisper/Conformer-RNNT, rollouts Cosmos/Genie o bucles robóticos VLA a 10–500 Hz con SLA de microsegundos. |
| **4** | **Lotes de embeddings y reranking** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + norma L2) | Codificadores bidireccionales BERT, XLM-R, BGE, E5; defina `total_blocks = 0` y maximice el empaquetado irregular `flash_attn_varlen`. |
| **5** | **Prefill / Decode desagregado** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `DisaggRole::{Prefill,Decode}`, `KvTransferBackend`, `CoalescedPageRun` (32B), `VerifiedRemoteSlabGrant`, `handle_peer_abort` (`PeerAbortReport`) | El pool de Prefill limitado por cómputo transmite secuencias KV fusionadas sobre RDMA/NVLink/IPC/InProcess al pool de Decode limitado por HBM; los fallos de pares reclaman arrendamientos `InFlightKvTransfer` deterministamente. |
| **6** | **Binario único Edge / Móvil / Videojuegos** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (`TokenStreamFrame` 32B) | Binario sin dependencias en CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM y UE5 (`-fno-exceptions -fno-rtti`). |
:::

:::details Matriz de backends HAL de hardware (CPU / CUDA / ROCm / Metal / Vulkan / TPU / OOT)
Todo el código de serving en `synop-serve` es agnóstico al hardware; `synop-hal` detecta dinámicamente drivers de fabricante en runtime (`DynamicLib`) y coordina entregas de búfer entre dispositivos mediante el POD `HalEventToken` de 24 bytes.

| Backend | Cobertura de hardware | Aspectos destacados en runtime de serving |
| :--- | :--- | :--- |
| **CPU paralela** | x86_64 (AVX2+FMA/AVX-512), ARM64 (NEON) | `CpuWorkStealingPool` sin OpenMP, BLIS GEMM, GEMV GGUF `Q4_0`/`Q4_K`/`Q8_0` in situ, slabs fijados a NUMA. |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell `SM100`/`SM120`) | FA1–FA4 (`wgmma`/`tcgen05`), Tensor Cores FP8/NVFP4, CUDA Graphs con pool privado `DecodeGraphBucketRunner`, `CudaVmmService`, `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | `libamdhip64` dinámico + JIT `libhiprtc` (`HiprtcCompiler`), soporte nativo FP8 `F8E4M3FNUZ`/`F8E5M2FNUZ`. |
| **Apple Metal** | Apple Silicon M1/M2/M3/M4 | Búferes UMA sin copia host/GPU en 4 niveles, caché Metallib AOT de 3 niveles, `MTLSharedEvent`. |
| **Vulkan 1.3** | Escritorio, Android, GPUs embebidas | Shaders de cómputo SPIR-V, `VkFence` y Timeline Semaphores para motores de juego y móvil. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | API C OpenXLA PJRT directa (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **Edge NPU y OOT** | NPUs personalizadas y aceleradores neuromórficos | `HalDeviceRegistry` abierto (`DeviceKind::OOT_BASE`) sin modificar el núcleo de SynOP. |
:::

:::details Funciones de serving: decodificación especulativa, Multi-LoRA SGMV y presupuesto de caché KV
### 8 estrategias especulativas integradas (`SpecDraftStrategy`)

| Estrategia | Parámetros / Memoria extra | ¿Checkpoint borrador separado? | Carga óptima y régimen de lote |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | Pequeño drafter RNN con compuertas (`DSparkConfidenceDrafter`) | Sí | Chat interactivo (`batch 1–16`); `HardwareAwareConfidenceScheduler` autoajusta $K$ según roofline y confianza. |
| **`DFlashBlockDiffusion`** | Cabeza ligera de bloque no causal (`DFlashBlockDiffusionDrafter`) | Sí | Razonamiento / CoT largo donde 8–16 tokens borrador en paralelo amortizan pesos objetivo grandes. |
| **`MtpChain`** | Cabezas MTP nativas (`MtpModuleChain` / `MtpDepthHead`) | No | Aceleración sin configuración adicional cuando los pesos base incluyen cabezas MTP (DeepSeek-V3 / Raon). |
| **`TiDarSelfDraft`** | 0 parámetros extra | No | Modelos híbridos AR/difusión (`TiDARRecipe`) que verifican tokens previos mientras redactan el siguiente bloque en 1 pasada. |
| **`DraftModel`** | Modelo compañero pequeño (p. ej. 1B para 70B) | Sí (mismo tokenizador) | Decodificación especulativa clásica con un modelo hermano compatible. |
| **`EagleTree` / `MedusaHeads`** | Árbol a nivel de características / multicabezas (`SpecTreeCandidate`) | Sí | Tareas de código/matemáticas a baja temperatura con verificación en árbol. |
| **`PromptNgram`** | 0 parámetros extra | No | Ediciones de código, resúmenes RAG y reescrituras que copian tramos del prompt. |

### Ejecución Multi-LoRA SGMV

`MultiLoraBatchDispatcher` ejecuta 1× GEMM base congelado compartido entre todos los inquilinos de un lote continuo y luego superpone in situ el delta de bajo rango de cada `SgmvSegmentEntry` (POD GPU de 48B):

$$
\Delta W \cdot x = \frac{\alpha}{r}\, B(A \cdot x)
$$

### Matemática de memoria de caché KV: MHA vs. GQA-8 vs. MLA absorbido

Referencia: modelo de 64 capas, `hidden_size = 5120`, `head_dim = 128`, KV en `BF16` (2B/elem), contexto de 32,768 tokens:

| Arquitectura de atención | Kernel de serving (`synop-compute`) | Bytes KV / Token / Capa | RAM KV total (1 sec @ 32k) | Secuencias 32k concurrentes en 48 GB |
| :--- | :--- | :--- | :---: | :---: |
| **MHA estándar** (40 cabezas KV) | `paged_attention_splitk` | $2 \times 40 \times 128 \times 2\text{B} = 20{,}480\text{ B}$ | **42.9 GB** | 1 sec |
| **GQA-8** (8 cabezas KV, p. ej. Llama-3) | `paged_attention_splitk` | $2 \times 8 \times 128 \times 2\text{B} = 4{,}096\text{ B}$ | **8.59 GB** | 5 secs |
| **MLA absorbido** ($d_c = 512$, $d_{\text{rope}} = 64$) | `absorbed_mla_paged_attention` | $(512 + 64) \times 2\text{B} = 1{,}152\text{ B}$ | **2.42 GB** | **19 secs** (3.6× sobre GQA) |
| **MLA absorbido + KV FP8** (1B/elem) | `absorbed_mla_paged_attention` | $(512 + 64) \times 1\text{B} = 576\text{ B}$ | **1.21 GB** | **39 secs** |

Para contextos dispersos ultralargos (`MSA-2`), `OffloadedSparseKvPrefetcher` precarga de forma asíncrona páginas frías en el host (`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`) mediante `LookaheadPrefetchTicket`.

### Fórmula paso a paso para dimensionar el pool KV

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

*Ejemplo práctico (RTX 6000 Ada 48 GB, 8B BF16 GQA-8, $L = 32$, $H_{\text{kv}} = 8$, $D_{\text{head}} = 128$, $P = 16$, KV BF16)*:
- `16 GB` de pesos + `4 GB` de margen dejan `28 GB` de presupuesto KV.
- $\text{Block\_Bytes}_{\text{GQA}} = 2 \times 32 \times 16 \times 8 \times 128 \times 2\text{B} = 2{,}097{,}152\text{ B}$ (**2 MiB/página**).
- `total_blocks` $= 28\text{ GiB} / 2\text{ MiB} = 14{,}336$ páginas → **229,376 tokens KV concurrentes** (56 usuarios simultáneos a 4k, o >110 usuarios con KV FP8). Ajuste `max_cached_pages` de `PrefixRadixCache` al 25–50% de `total_blocks` y monitorice `ServingEngine::slo_snapshot()["kv_used_pages"]` + `PrefixCacheMetrics`.
:::

:::details Diagnósticos, ajuste en producción y guía de resolución de problemas
### Ajuste de configuración en producción

| Parámetro | Punto de partida recomendado | Compromiso de ajuste |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (decode intensivo) / `32` (prefill de contexto largo) | Páginas menores reducen desperdicio final y suben aciertos de caché de prefijos; páginas mayores mejoran la coalescencia en `paged_attention_splitk`. |
| **Precisión KV (`KvBlockQuantDesc`)** | Base `BF16` → `FP8` (`E4M3FN`) en contextos ≥32k | Reduce a la mitad la VRAM KV y duplica concurrencia; valide primero la perplejidad en pruebas needle-in-a-haystack. |
| **Prefill fragmentado (`TokenBudgetPlanner`)** | `1024–2048` tokens/paso (interactivo) / `4096+` (lotes) | Presupuestos más pequeños ajustan p99 TPOT durante prompts largos; presupuestos mayores elevan TFLOPS de prefill. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `25–50%` de bloques de `PagedKvPool` | Seguro de sobredimensionar porque el desalojo de prioridad 8 reclama páginas inactivas antes de interrumpir peticiones activas. |
| **Anticipación especulativa (`max_draft_tokens`)** | `4–6` (`MtpChain`/`DSparkConfidence`) / `8–16` (`DFlashBlockDiffusion`) | Aumentar en lotes pequeños (1–8); regular automáticamente con `HardwareAwareConfidenceScheduler` en lotes 32+. |
| **Buckets CUDA Graph (`DecodeGraphBucketRunner`)** | Potencias de 2 (`1, 2, 4, 8, 16, 32, 64`) | Elimina sobrecarga de lanzamiento en CPU para decodificación de lote pequeño acotando la memoria virtual del pool privado. |

### Guía de resolución de problemas habituales en serving

| Síntoma | Causa raíz probable | Solución concreta en `synop-serve` |
| :--- | :--- | :--- |
| **OOM en pool KV / picos de desalojo** | `PagedKvPool` subdimensionado o fugas de `PageLeaseGuard` en streams abortados. | Cambie KV a `FP8` (o MLA `absorbed_mla_paged_attention`), limite `max_kv_pages` por inquilino en `TenantSlaPolicy` y verifique que `KvCacheManager::used_pages` vuelva a 0 tras liberar. |
| **Latencia de cola en prefill (picos p99 TTFT)** | Prompts de miles de tokens sin fragmentar bloqueando decode, o fallos de prefijo. | Active prefill fragmentado (`TokenBudgetPlanner` `1024–2048`), revise `PrefixCacheMetrics` y alinee prompts de sistema estáticos a múltiplos de `page_size_tokens`. |
| **Desajuste de rango LoRA / ranura de adaptador** | `adapter_slot_id` sin registrar o rango $r$ superior al búfer de segmento del despachador. | Inspeccione ranuras activas de `MultiLoraBatchDispatcher`, verifique que `AdapterId::as_overlay_tag()` coincida con `AdapterLayerWeights` y aumente `max_active_adapters_per_batch`. |
| **Baja aceptación especulativa (< 40%)** | Cambio de dominio borrador/objetivo, temperatura alta ($T > 1.0$) o saturación de lote grande. | Active `HardwareAwareConfidenceScheduler` (`DSparkConfidence`), cambie a `MtpChain`/`DFlashBlockDiffusion` en distribución o desactive especulación por encima de lote 32. |
| **Trashing de caché de prefijos (0% aciertos)** | Marcas de tiempo/UUID dinámicas en el token 0, o `ModalityHash`/`adapter_slot_id` distintos. | Mueva metadatos dinámicos al **final** del prompt para mantener alineadas las instrucciones estáticas; compruebe entradas deterministas de `modality_hash`. |
| **Bloqueos del pool desagregado tras caída** | Arrendamiento remoto KV obsoleto abierto tras desconexión de un par prefill/decode. | Conecte los monitores de salud de transporte a `DisaggregatedKvTransferPort::handle_peer_abort` para inspeccionar `PeerAbortReport` y reclamar páginas huérfanas `InFlightKvTransfer`. |

### Lista rápida de verificación (Capas 4–5)

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```
:::

---

**Siguiente**: Para bindings de serving en C99/C++20, C#/.NET/Unity, TypeScript, Java/Kotlin y Android/iOS, consulte [08 — Interoperabilidad políglota y motores de juegos/móvil](08-polyglot-interop-and-engines.md). Para pipelines de post-entrenamiento RL que sustituyen pesos en caliente en `ServingEngine`, consulte [05 — RL universal y post-entrenamiento](05-universal-rl-and-post-training.md).
