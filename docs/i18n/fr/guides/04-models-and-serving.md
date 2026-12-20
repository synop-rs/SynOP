# 04 — Modèles & inférence haut débit (`synop-model` & `synop-serve`)

:::tldr
- **Objectif** | Assembler plus de 31 architectures de production dans `synop-model` (Couche 4) et les servir selon 6 paradigmes d'inférence dans `synop-serve` (Couche 5).
- **Ordre** | Analyser `config.json` en topologie figée → mapper `WeightBank` & attacher `PrecisionMap`/`AdapterBank` → exécuter le batching continu avec KV paginé, réutilisation radix de préfixes et décodage spéculatif.
- **Garantie** | Séparation stricte `INV-5` (zéro boucle d'entraînement, zéro optimiseur, zéro copie des poids de base pour LoRA/forks CoW) et échantillonnage par rejet mathématiquement sans perte.
:::

---

## 1. Topologie figée (`synop-model`) vs moteur d'inférence (`synop-serve`)

`synop-model` impose `#![forbid(unsafe_code)]` et sépare structure de graphe immuable, poids mappés en mémoire, état runtime Copy-on-Write, règles de précision et adaptateurs interchangeables à chaud dans des banques orthogonales. `synop-serve` consomme ces banques en lecture seule sous `INV-5` sans aucun branchement matériel codé en dur.

```mermaid
flowchart TD
    subgraph L4["Couche 4 — synop-model (Topologie figée &amp; Banques)"]
        TOPO["Topologie figée<br/>NetRegistry &amp; 31+ recettes"]
        WB["WeightBank<br/>Mmap zéro-copie"]
        SB["StateBank<br/>Forks CoW O(1)"]
        PM["PrecisionMap<br/>14 préréglages Quant"]
        AB["AdapterBank<br/>LoRA sans verrou"]
        TOPO --> WB
        TOPO --> SB
        TOPO --> PM
        TOPO --> AB
    end

    subgraph L5["Couche 5 — synop-serve (Moteur d'inférence pur)"]
        RADIX["PrefixRadixCache<br/>Clé 4-uplet &amp; KV paginé"]
        EXEC["ContinuousBatch &amp; SGMV<br/>1x Base GEMM + LoRA"]
        SPEC["Vérificateur spéculatif<br/>8 stratégies &amp; rollback"]
        OUT["TokenStreamFrame<br/>FSM grammaire + Télémétrie"]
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
@card [POIDS] `WeightBank` (zéro-copie)
Mappe directement Safetensors v1 unique ou fragmenté (`ShardedWeightManifest`, `SafetensorsWeightSource`) et GGUF v3 quantifié (`GgufWeightSource`) via `WeightBufferView` sans décompression float32. Applique le blocage ZIP-slip `PathNormalizer`, les contrôles de poids liés `AliasGroupVerifier` et les empreintes d'intégrité `Blake2b256` RFC 7693 sur 32 octets.

@card [ÉTAT] `StateBank` (forks CoW $O(1)$)
`ModelStateContainer` fonctionnel sur `Arc` (`StateEpochStamp` 32 o, `StateBranchId`) offrant `fork_branch` à la nanoseconde pour le beam search et Tree-of-Thought. Couvre 4 emplacements de base (`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`) et 4 emplacements trajectoire (`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`).

@card [PRÉCISION] `PrecisionMap` (SSOT déclaratif)
`PrecisionMapManager` relie chaque `ParamPathId` canonique à une `PathPrecisionEntry` de 64 o via `PathGlobMatcher` (`"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`). Intègre 14 `QuantRecipePreset`, `KvCachePrecisionSpec`, `QatStePolicy` et l'épinglage inconditionnel `F32` des coordonnées sous `GATE-07`.

@card [ADAPTATEURS] `AdapterBank` (surcouches sans verrou)
Stocke les adaptateurs `LoRA`, `DoRA`, `QLoRA` et `Steering` interchangeables à chaud indexés par `AdapterId` (`AdapterOverlayBinding`, `ScopedAdapterOverlay`) avec **0 octet de duplication des poids de base**. Compose des `ParamTransform` orthogonaux (`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`).
:::

> **Intégrité multimodale & tokenizers natifs** : `ModalityRouter` calcule l'empreinte des charges image, audio et 3D dans un `ModalityHash` 32 o (`Blake2b256`) + `ModalitySpanHeader` 48 o, tandis que `ActionSafetyBounds` borne les sorties VLA robotiques sous `GATE-07`. `TokenizerLoader`/`TokenizerRegistry` lisent `tokenizer.json` HuggingFace nativement sans crate externe sur `ByteLevelBpeTokenizer`, `WordPieceTokenizer` et `UnigramTokenizer`.

---

## 2. Cycle de vie requête-vers-jeton

`ServingEngine` pilote les requêtes entrantes dans une boucle par itération sans verrou qui entrelace tranches de prefill découpées et jetons de décodage actifs afin de protéger les SLO TTFT et TPOT.

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client
    participant Batcher as ContinuousBatcher
    participant Radix as RadixPrefixCache
    participant KvPool as PagedKvPool
    participant Forward as Forward / SGMV
    participant Sampler as PhiloxSampler

    Client->>Batcher: Soumettre requête (TenantSlaPolicy)
    Batcher->>Radix: match_prefix(RadixEdgeKey 4-uplet)
    Radix-->>Batcher: Attacher PagedBlockIds en cache
    Batcher->>KvPool: Louer pages neuves (PageLeaseGuard)
    Batcher->>Forward: StepSchedulePlan (prefill découpé + decode)
    Forward->>Sampler: 1x Base GEMM + logits SGMV (+ K brouillons)
    Note over Sampler: GrammarBitmaskFsm + rejet sans perte
    Sampler-->>KvPool: KvRewindReceipt si rejet (rollback atomique)
    Sampler-->>Client: TokenStreamFrame 32 o + HdrHistogram
```

:::steps
#### 1. Charger topologie, poids et tokenizer
Analysez `config.json` via `HfConfig::from_json_str` et construisez une `BuiltArchitecture` figée (`NetRegistry`, `ModelConfig` 64 o, `ModelInstance`, `PathRegistry`, `WeightKeyMapper`) avec `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)`. Mappez les poids Safetensors/GGUF, vérifiez les empreintes `Blake2b256` et chargez le tokenizer natif.

#### 2. Attacher les règles de précision et les adaptateurs Multi-LoRA
Associez les règles de quantification par glob dans `PrecisionMapManager` et enregistrez les adaptateurs clients dans `AdapterBank`. `MultiLoraBatchDispatcher` épingle des instantanés `Arc<AdapterOverlayBinding>` immuables et regroupe les jetons du lot par `adapter_slot_id` en descripteurs GPU POD `SgmvSegmentEntry` de 48 o (`SgmvBatchDescriptor`), tandis que `WeightHotSwapCoordinator` remplace les poids de base de manière atomique via `WeightSwapReceipt` 48 o (intégrant un `HalEventToken` 24 o).

#### 3. Admettre les requêtes, réutiliser les préfixes et découper le prefill
`AdmissionGovernanceController::admit` applique les budgets WFQ `TenantSlaPolicy` de 48 o (`ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, `fair_share_weight`, `priority_tier`). `PrefixRadixCache::match_prefix` évite le prefill sur les pages correspondant au 4-uplet `(tokens, adapter_slot_id, ModalityHash, kv_precision)` ; `ContinuousBatchScheduler::plan_next_step` compacte prefill découpé (`TokenBudgetPlanner` 48 o) + jetons de décodage, récupérant les pages de préfixe inactives de priorité 8 (`RadixEvictionGuard`) avant que `PreemptionCoordinator` ne préempte une séquence active.

#### 4. Exécuter le décodage paginé, vérifier la spéculation et diffuser
Lancez 1× passe de base figée (paniers CUDA Graph `DecodeGraphBucketRunner` en décodage, `flash_attn_varlen` en prefill irrégulier) plus les deltas SGMV sur `PagedKvPool` (`KvBlockQuantDesc` 48 o, `PageLeaseGuard`). Appliquez `GrammarBitmaskFsm` (32× `BitPackedWord`), `LogitProcessorChain` (`NoRepeatNGramLogitsProcessor`, warpers `Typical`/`Epsilon`/`Eta`), `StatelessTokenSampler` (`Philox4x32`), `StopCriteriaEvaluator`, `ByteVocabDetokenizer` UTF-8 en flux vers `TokenStreamFrame` 32 o sur `ServingTransportPort`, et `LiveTelemetrySidecar` sans verrou (`LockFreeHdrHistogram` + `BoundedTelemetryRing` + `ServingSloSnapshot`).
:::

### Garantie exacte d'échantillonnage par rejet sans perte

Étant donnés $K$ jetons brouillons $x_1, \dots, x_K \sim q(x)$ et une passe cible groupée produisant $p(x_1), \dots, p(x_{K+1})$, tirez $u_i \sim \text{Uniform}(0, 1)$ sans état depuis `Philox4x32` et acceptez $x_i$ si et seulement si :

$$
u_i \le \min\!\left(1,\, \frac{p(x_i)}{q(x_i)}\right)
$$

Au premier rejet $j$, tirez un jeton correctif résiduel depuis $\text{norm}(\max(0,\, p(x) - q(x)))$ et rembobinez atomiquement `KvCacheManager` (`KvRewindReceipt`, 32 o) ainsi que `PagedStatePool` (rollback CoW SSM/SNN) à la position $j$. La distribution résultante est mathématiquement identique à celle du modèle cible seul.

---

## 3. Choix du backend matériel & compromis

SynOP isole l'état d'entraînement conservant les gradients de l'inférence pure afin que les binaires de serving n'embarquent aucun surcoût d'optimiseur et s'exécutent proprement sur six backends matériels.

:::compare
@col a Moteur d'entraînement (`synop-autograd`)
- **État** : Conserve les activations forward sur `Tape` pour les passes backward VJP/JVP/IFT/ODE et alloue 1×–2× moments d'optimiseur (`AdamW`, `Muon`, `Lion`).
- **Mutation** : Met à jour les poids partitionnés (`synop-dist` FSDP2/TP/CP/EP/PP) uniquement après validation de finitude `VerifiedGrads`.
- **Passation** : Publie les poids entraînés en inférence en direct via `WeightHotSwapCoordinator` sans famine (`WeightSwapReceipt`).

@col b Moteur d'inférence pur (`synop-serve`)
- **Invariant (`INV-5`)** : Zéro boucle d'entraînement, zéro tape autograd, zéro optimiseur et aucun branchement matériel codé en dur.
- **Mémoire** : `WeightBank` mmap immuable, `StateBank` CoW $O(1)$, `PagedKvPool` sans fragmentation et `PrefixRadixCache` priorité 8.
- **Débit** : Batching continu par itération, SGMV Multi-LoRA, 8 stratégies spéculatives, prefill/decode désagrégé et 6 paradigmes de déploiement (`PipelineRegistry`).
:::

:::cards
@card [CUDA / ROCM] GPU datacenter & station de travail
Dispatch dynamique `libcuda`/`libamdhip64` avec FlashAttention 1–4 (`wgmma`/`tcgen05`), Tensor Cores FP8/NVFP4, paniers CUDA Graph `DecodeGraphBucketRunner` et transfert KV désagrégé RDMA/NVLink.

@card [CPU] Hôtes CPU parallèle & Edge
`CpuWorkStealingPool` sans OpenMP + `SimdKernelVTable` AVX2/AVX-512/NEON exécutant des GEMV GGUF (`Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`) sur place directement depuis mmap.

@card [METAL] Apple Silicon UMA
Tampons mémoire unifiée zéro-copie 4 niveaux M1–M4, cache Metallib AOT 3 niveaux et synchronisation `MTLSharedEvent` dans un binaire unique sans dépendance.

@card [VULKAN / TPU / OOT] Mobile, Cloud TPU & NPU
Vulkan 1.3 SPIR-V + Timeline Semaphores pour Android/desktop/UE5/Unity (`InMemoryFrameTransport`), OpenXLA PJRT (`libtpu.so`) pour Cloud TPU v4–v6e et `HalDeviceRegistry` ouvert (`OOT_BASE`) pour NPU sur mesure.
:::

---

## 4. Exemples exécutables d'inférence & Multi-LoRA

Changez d'onglet pour voir les workflows Python et Rust complets couvrant allocation KV paginée, cache de préfixes 4-uplet, chargement de recette modèle, tokenisation native, dispatch Multi-LoRA et gouvernance SLA.

:::tabs group=serve
@tab [py-serve] Python : KV paginé, cache Radix & échantillonnage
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

@tab [py-model] Python : Recette modèle & tokenizer natif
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

@tab [rs-serve] Rust : ServingEngine, Multi-LoRA & gouvernance SLA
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

## 5. Référence approfondie

:::details 31+ recettes de modèles intégrées & 6 paradigmes d'inférence
### Les 31+ recettes intégrées (`ArchitectureRegistry::with_builtins()`)

Couvre plus de 35 `model_type` HuggingFace via un parseur JSON RFC 8259 zéro-crate (`HfConfig::from_json_str`) :

| Modalité / paradigme | Structures de recette (`synop_model::recipe`) | Familles supportées (`model_type`) |
| :--- | :--- | :--- |
| **LLM autorégressifs & frontier** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1–4, Qwen 2–4, Mistral, Mixtral, Gemma 1–3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **Séquences linéaires, SSM & hybrides** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, Transformer-SSM hybride, TTT-Linear / Titans, découpage dynamique H-Net |
| **Vision & multimodal** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, VLM (`EncoderProjectorBridge`), Deformable DETR |
| **Diffusion, flux & DLM discret** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR (hybride AR/diffusion 1 passe), Diffusion-Gemma |
| **Audio & parole** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, transducteurs streaming RNN-T, Audio Codec-LM multi-codebooks (RVQ/FSQ) |
| **Modèles du monde & IA physique / robotique** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Modèles du monde Cosmos / Genie / DIAMOND / V-JEPA2-AC, politiques VLA avec `ActionSafetyBounds` |
| **3D, scientifique & neuromorphique** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, Instant-NGP HashGrid NeRF, solveurs EDP FNO-2D, Graph Transformers équivariants GPS, Spikformer, SNN AELIF |

### Les 6 paradigmes d'inférence (`PipelineRegistry` & `ServingPipeline`)

| # | Paradigme d'inférence | Pipeline / primitives intégrées | Recette de déploiement |
| :-: | :--- | :--- | :--- |
| **1** | **Streaming autorégressif de jetons** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | LLM/VLM avec prefill découpé (`TokenBudgetPlanner`), KV paginé FP8/BF16, cache de préfixes et `MtpChain`/`DSparkConfidence`. |
| **2** | **Débruitage itératif / Flux & DLM discret** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | DiT, Flux, SD3, générateurs 1–4 étapes DMD2/sCM ; figez les graines `Philox4x32` par requête sur les étapes CFG groupées. |
| **3** | **Audio, rollouts monde & contrôle temps réel** | `AutoregressivePipeline`, `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + arrêt d'urgence NaN) | ASR Whisper/Conformer-RNNT, rollouts Cosmos/Genie ou boucles VLA robotiques 10–500 Hz avec SLA à la microseconde. |
| **4** | **Lots d'embeddings & reranking** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + norme L2) | Encodeurs bidirectionnels BERT, XLM-R, BGE, E5 ; réglez `total_blocks = 0` et maximisez le compactage `flash_attn_varlen`. |
| **5** | **Prefill / Decode désagrégé** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `DisaggRole::{Prefill,Decode}`, `KvTransferBackend`, `CoalescedPageRun` (32 o), `VerifiedRemoteSlabGrant`, `handle_peer_abort` (`PeerAbortReport`) | Le pool Prefill (limité calcul) diffuse les blocs KV fusionnés via RDMA/NVLink/IPC/InProcess vers le pool Decode (limité HBM) ; toute panne d'un pair libère déterministiquement les baux `InFlightKvTransfer`. |
| **6** | **Binaire unique Edge / Mobile / Jeu** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (`TokenStreamFrame` 32 o) | Binaire zéro-dep sur CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM et UE5 (`-fno-exceptions -fno-rtti`). |
:::

:::details Matrice des backends HAL matériel (CPU / CUDA / ROCm / Metal / Vulkan / TPU / OOT)
Tout le code d'inférence dans `synop-serve` est indépendant du matériel ; `synop-hal` sonde dynamiquement les pilotes constructeurs au runtime (`DynamicLib`) et coordonne les transferts inter-matériels via `HalEventToken` POD de 24 octets.

| Backend | Couverture matériel | Points forts en inférence |
| :--- | :--- | :--- |
| **CPU parallèle** | x86_64 (AVX2+FMA/AVX-512), ARM64 (NEON) | `CpuWorkStealingPool` sans OpenMP, BLIS GEMM, GEMV GGUF `Q4_0`/`Q4_K`/`Q8_0` sur place, slabs épinglés NUMA. |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell `SM100`/`SM120`) | FA1–FA4 (`wgmma`/`tcgen05`), Tensor Cores FP8/NVFP4, CUDA Graphs sur pool privé `DecodeGraphBucketRunner`, `CudaVmmService`, `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | `libamdhip64` + JIT `libhiprtc` dynamiques (`HiprtcCompiler`), support FP8 natif `F8E4M3FNUZ`/`F8E5M2FNUZ`. |
| **Apple Metal** | Apple Silicon M1/M2/M3/M4 | Tampons hôte/GPU zéro-copie UMA 4 niveaux, cache Metallib AOT 3 niveaux, `MTLSharedEvent`. |
| **Vulkan 1.3** | GPU desktop, Android, embarqués | Shaders compute SPIR-V, `VkFence` & Timeline Semaphores pour moteurs de jeu & mobile. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | API C OpenXLA PJRT directe (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **Edge NPU & OOT** | NPU dédiés & accélérateurs neuromorphiques | `HalDeviceRegistry` ouvert (`DeviceKind::OOT_BASE`) sans modifier le cœur SynOP. |
:::

:::details Fonctionnalités de serving : décodage spéculatif, SGMV Multi-LoRA & budget KV
### 8 stratégies spéculatives intégrées (`SpecDraftStrategy`)

| Stratégie | Paramètres / mémoire supp. | Checkpoint draft séparé ? | Charge & régime de lot optimaux |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | Mini drafter RNN à portes (`DSparkConfidenceDrafter`) | Oui | Chat interactif (`batch 1–16`) ; `HardwareAwareConfidenceScheduler` adapte automatiquement $K$ selon roofline + confiance. |
| **`DFlashBlockDiffusion`** | Tête de bloc non causale légère (`DFlashBlockDiffusionDrafter`) | Oui | Raisonnement / long CoT où 8–16 jetons parallèles amortissent des poids cibles lourds. |
| **`MtpChain`** | Têtes MTP natives (`MtpModuleChain` / `MtpDepthHead`) | Non | Accélération sans configuration dès que les poids incluent des têtes MTP (DeepSeek-V3 / Raon). |
| **`TiDarSelfDraft`** | 0 param supp. | Non | Modèles hybrides AR/diffusion (`TiDARRecipe`) vérifiant les jetons précédents tout en rédigeant le bloc suivant en 1 passe. |
| **`DraftModel`** | Petit modèle compagnon (ex. 1B pour 70B) | Oui (même tokenizer) | Décodage spéculatif classique avec un modèle frère compatible. |
| **`EagleTree` / `MedusaHeads`** | Arbre de caractéristiques / multi-têtes (`SpecTreeCandidate`) | Oui | Tâches code/maths basse température avec vérification arborescente. |
| **`PromptNgram`** | 0 param supp. | Non | Édition de code, synthèse RAG et réécritures recopiant des segments du prompt. |

### Exécution SGMV Multi-LoRA

`MultiLoraBatchDispatcher` exécute 1× GEMM de base figée partagée pour tous les clients d'un lot continu, puis applique sur place chaque delta bas rang `SgmvSegmentEntry` (GPU POD 48 o) :

$$
\Delta W \cdot x = \frac{\alpha}{r}\, B(A \cdot x)
$$

### Calcul mémoire du cache KV : MHA vs GQA-8 vs MLA absorbée

Référence : modèle 64 couches, `hidden_size = 5120`, `head_dim = 128`, KV `BF16` (2 o/élém.), contexte 32 768 jetons :

| Architecture d'attention | Noyau (`synop-compute`) | Octets KV / jeton / couche | RAM KV totale (1 seq @ 32k) | Séquences 32k simultanées dans 48 Go |
| :--- | :--- | :--- | :---: | :---: |
| **MHA standard** (40 têtes KV) | `paged_attention_splitk` | $2 \times 40 \times 128 \times 2\text{B} = 20{,}480\text{ B}$ | **42,9 Go** | 1 seq |
| **GQA-8** (8 têtes KV, ex. Llama-3) | `paged_attention_splitk` | $2 \times 8 \times 128 \times 2\text{B} = 4{,}096\text{ B}$ | **8,59 Go** | 5 seqs |
| **MLA absorbée** ($d_c = 512$, $d_{\text{rope}} = 64$) | `absorbed_mla_paged_attention` | $(512 + 64) \times 2\text{B} = 1{,}152\text{ B}$ | **2,42 Go** | **19 seqs** (3,6× vs GQA) |
| **MLA absorbée + KV FP8** (1 o/élém.) | `absorbed_mla_paged_attention` | $(512 + 64) \times 1\text{B} = 576\text{ B}$ | **1,21 Go** | **39 seqs** |

Pour les contextes creux ultra-longs (`MSA-2`), `OffloadedSparseKvPrefetcher` précharge de façon asynchrone les pages hôtes froides (`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`) via `LookaheadPrefetchTicket`.

### Formule de dimensionnement de capacité du pool KV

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

*Exemple chiffré (RTX 6000 Ada 48 Go, 8B BF16 GQA-8, $L = 32$, $H_{\text{kv}} = 8$, $D_{\text{head}} = 128$, $P = 16$, KV BF16)* :
- `16 Go` de poids + `4 Go` de marge laissent `28 Go` de budget KV.
- $\text{Block\_Bytes}_{\text{GQA}} = 2 \times 32 \times 16 \times 8 \times 128 \times 2\text{B} = 2{,}097{,}152\text{ B}$ (**2 Mio/page**).
- `total_blocks` $= 28\text{ GiB} / 2\text{ MiB} = 14{,}336$ pages → **229 376 jetons KV simultanés** (56 utilisateurs 4k concurrents, ou >110 en KV FP8). Réglez `max_cached_pages` de `PrefixRadixCache` à 25–50 % de `total_blocks` et surveillez `ServingEngine::slo_snapshot()["kv_used_pages"]` + `PrefixCacheMetrics`.
:::

:::details Diagnostics, réglage production & guide de dépannage
### Réglage de configuration en production

| Paramètre | Point de départ recommandé | Compromis de réglage |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (décodage intense) / `32` (prefill contexte long) | Les petites pages réduisent le gaspillage en fin de séquence et augmentent les hits préfixe ; les grandes améliorent la coalescence de `paged_attention_splitk`. |
| **Précision KV (`KvBlockQuantDesc`)** | `BF16` par défaut → `FP8` (`E4M3FN`) dès ≥32k | Divise la VRAM KV par 2 et double la concurrence ; validez d'abord la perplexité needle-in-a-haystack. |
| **Prefill découpé (`TokenBudgetPlanner`)** | `1024–2048` jetons/étape (interactif) / `4096+` (lot) | Un budget réduit resserre le TPOT p99 sur les longs prompts ; un budget élevé augmente les TFLOPS prefill. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `25–50%` des blocs de `PagedKvPool` | Peut être dimensionné généreusement car l'éviction priorité 8 récupère les pages préfixe inactives avant toute préemption. |
| **Anticipation spéculative (`max_draft_tokens`)** | `4–6` (`MtpChain`/`DSparkConfidence`) / `8–16` (`DFlashBlockDiffusion`) | À augmenter sur petits lots (1–8) ; auto-filtré par `HardwareAwareConfidenceScheduler` dès batch 32+. |
| **Paniers CUDA Graph (`DecodeGraphBucketRunner`)** | Puissances de 2 (`1, 2, 4, 8, 16, 32, 64`) | Supprime le coût CPU de lancement en décodage petit lot tout en bornant la mémoire virtuelle du pool privé. |

### Guide de dépannage courant en inférence

| Symptôme | Cause racine probable | Correctif concret dans `synop-serve` |
| :--- | :--- | :--- |
| **OOM pool KV / pics de préemption** | `PagedKvPool` sous-dimensionné ou fuite de `PageLeaseGuard` sur flux interrompus. | Basculez le KV en `FP8` (ou MLA `absorbed_mla_paged_attention`), plafonnez `max_kv_pages` par client dans `TenantSlaPolicy`, vérifiez le retour à 0 de `KvCacheManager::used_pages` après drop. |
| **Latence de queue prefill (pics TTFT p99)** | Prompts multi-milliers de jetons non découpés bloquant le décodage, ou défauts préfixe. | Activez le prefill découpé (`TokenBudgetPlanner` `1024–2048`), inspectez `PrefixCacheMetrics`, alignez les prompts système statiques sur des multiples de `page_size_tokens`. |
| **Incompatibilité rang LoRA / slot adaptateur** | `adapter_slot_id` non enregistré ou rang $r$ dépassant le tampon segment du répartiteur. | Inspectez les slots actifs de `MultiLoraBatchDispatcher`, vérifiez que `AdapterId::as_overlay_tag()` correspond aux `AdapterLayerWeights` chargés, augmentez `max_active_adapters_per_batch`. |
| **Faible taux d'acceptation spéculative (< 40 %)** | Écart de domaine draft/cible, température élevée ($T > 1.0$) ou saturation grand lot. | Activez `HardwareAwareConfidenceScheduler` (`DSparkConfidence`), passez sur `MtpChain`/`DFlashBlockDiffusion` en distribution ou désactivez la spéculation au-delà de batch 32. |
| **Bavardage cache préfixe (0 % de hit)** | Horodatages/UUID dynamiques au jeton 0, ou `ModalityHash`/`adapter_slot_id` divergent. | Déplacez les métadonnées dynamiques à la **fin** du prompt pour garder les instructions statiques alignées ; vérifiez le déterminisme des entrées `modality_hash`. |
| **Blocage du pool désagrégé après panne** | Bail KV distant obsolète resté ouvert après déconnexion d'un pair prefill/decode. | Reliez les sondes santé transport à `DisaggregatedKvTransferPort::handle_peer_abort` pour inspecter `PeerAbortReport` et libérer les pages `InFlightKvTransfer` orphelines. |

### Liste de vérification rapide (Couches 4–5)

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```
:::

---

**Suite** : Pour les bindings d'inférence C99/C++20, C#/.NET/Unity, TypeScript, Java/Kotlin et Android/iOS, consultez [08 — Interop polyglotte & moteurs de jeu](08-polyglot-interop-and-engines.md). Pour les pipelines de post-entraînement RL injectant à chaud les poids mis à jour dans `ServingEngine`, poursuivez avec [05 — RL universel & post-entraînement](05-universal-rl-and-post-training.md).
