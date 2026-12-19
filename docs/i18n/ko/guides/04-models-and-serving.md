# 04 — 모델 및 고처리량 서빙 (`synop-model` & `synop-serve`)

레이어 4와 레이어 5는 레이어 3 신경망 빌딩 블록을 **31개 이상의 프로덕션 모델 아키텍처**(`synop-model`)로 조립하고, **6가지 추론 패러다임**에 걸쳐 외부 의존성 제로의 순수 Rust 서빙 엔진(`synop-serve`) 안에서 실행합니다. 두 크레이트 모두 엄격한 아키텍처 분리(`INV-5`)를 강제하여 **학습 루프 제로, 옵티마이저 제로, 하드코딩된 디바이스 분기 제로**를 유지하므로, 정확히 동일한 서빙 코드가 CPU, NVIDIA GPU, Apple Metal UMA, Vulkan 및 Out-of-Tree(OOT) 가속기에서 동일하게 동작합니다.

---

## 1. 레이어 4 — 모델 구성 및 런타임 상태 (`synop-model`)

### 1.1 엄격한 3방향 분리: 토폴로지 vs 가중치 vs CoW 런타임 상태

전통적인 ML 코드베이스는 그래프 구조, 가중치 텐서, KV 캐시, LoRA 패치를 하나의 가변 `nn.Module` 객체에 모두 붙여두어 빔 서치, 멀티 테넌트 어댑터, 무중단 가중치 교체를 오류에 취약하게 만듭니다. `synop-model`은 모든 모델을 **여섯 개의 직교 하위 시스템**(전부 `#![forbid(unsafe_code)]`)으로 분리합니다.

| 하위 시스템 | 핵심 타입 | 책임 |
| :--- | :--- | :--- |
| **1. 동결 토폴로지** (`topology`) | `NetRegistry`, `ModelConfig` (64B), `ModelInstance`, `PathRegistry`, `ModelGraphBuilder` | 표준 `ParamPathId` 경로와 `PortEdgeBinding`을 갖춘 불변 다중 서브넷 DAG(예: `VisionEncoder → Projector → CausalDecoder`) |
| **2. 제로 카피 가중치** (`weights`) | `WeightBank`, `ShardedWeightManifest`, `SafetensorsWeightSource`, `GgufWeightSource`, `AliasGroupVerifier` | ZIP-slip 샤드 보호, 공유(tied) 가중치 검증, 제로 카피 `WeightBufferView`를 제공하는 메모리 매핑 가중치 바인딩 |
| **3. CoW 런타임 상태** (`state`) | `ModelStateContainer`, `StateBank`, `StateEpochStamp` (32B), `StateBranchId` | 4개 코어 슬롯(`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`)과 궤적 슬롯(`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`) 전반에서 **O(1) `fork_branch`**를 지원하는 순수 함수형 Copy-on-Write(`Arc`) 상태 컨테이너 |
| **4. 정밀도 SSOT** (`precision`) | `PrecisionMapManager`, `PathPrecisionEntry` (64B), 14종 `QuantRecipePreset`, `KvCachePrecisionSpec` | 글롭별 혼합 정밀도·양자화 규칙(`PathGlobMatcher`), `QatStePolicy`, `GATE-07` FP32 좌표 강제 |
| **5. 락프리 어댑터** (`adapter`) | `AdapterBank`, `AdapterId`, `AdapterOverlayBinding`, `ParamTransform` | **기본 가중치 복제 0바이트**로 핫스왑 가능한 `LoRA`, `DoRA`, `QLoRA`, `Steering` 오버레이 및 직교 `WeightNorm`/`SpectralNorm`/`SemiStructured2To4` 변환 |
| **6. 모달리티 및 무결성** (`modality`, `blake2b`) | `ModalityRouter`, `ModalityHash` (32B RFC 7693 `Blake2b256`), `ModalitySpanHeader` (48B), `ActionSafetyBounds` | 멀티모달 프리픽스 캐싱용 콘텐츠 주소 지정 해싱 및 하드웨어 안전 클램핑(3D 포인트 클라우드, 복셀, 로봇 액션 청크용 `GATE-07` FP32 강제) |

> **O(1) CoW `fork_branch`가 중요한 이유**: Tree-of-Thought 탐색, 몬테카를로 롤아웃, 빔 서치 중에 4 GB짜리 KV 캐시나 순환 SSM 상태를 통째로 복제하면 메모리 대역폭이 즉시 포화됩니다. `StateBank::fork_branch`는 나노초 단위로 `Arc` 참조 카운트만 증가시키며, 실제 물리 페이지는 자식 분기가 갈라져 새 토큰을 기록할 때만 복사됩니다.

#### 가중치를 복사하지 않고 정밀도, 무결성, 어댑터를 조합하는 방식

1. **`PrecisionMapManager` 및 14종 `QuantRecipePreset`**: 모델 코드 곳곳에 `.to(bf16)` 호출을 흩뿌리는 대신, 레이어 4는 모든 `ParamPathId`를 64바이트 **`PathPrecisionEntry`**(순전파 dtype, 누산 dtype, 가중치 저장 포맷, KV 캐시 dtype)에 바인딩합니다. `PathGlobMatcher`로 선언적 규칙을 작성할 수 있으며(예: `"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`), `GATE-07`은 3D 좌표와 로봇 액션 청크를 무조건 `F32`로 고정합니다.
2. **RFC 7693 `Blake2b256` 무결성 및 `ModalityHash`**: 가중치 샤드와 멀티모달 페이로드(이미지, 오디오 프레임, 3D 포인트 클라우드) 모두 순수 Rust `Blake2b256`으로 32바이트 다이제스트 지문을 생성합니다. 체크포인트의 조용한 비트 플립이나 불일치 이미지 텐서는 커널이 단 하나도 실행되기 전에 서로 다른 해시로 걸러집니다.
3. **제로 카피 `AdapterBank` 및 `ScopedAdapterOverlay`**: 파인튜닝된 `LoRA`, `DoRA`, `QLoRA`, `Steering` 어댑터는 `AdapterId`로 색인된 락프리 스냅샷 뱅크에 상주합니다. 순전파에 어댑터를 부착하면 `ScopedAdapterOverlay`(`INV-5`: **기본 가중치 복사 0바이트**)가 생성되며, 직교 `ParamTransform`(`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`)이 그 위에 깔끔하게 합성됩니다.

### 1.2 31개 이상의 내장 모델 레시피 전체 (`ArchitectureRegistry::with_builtins()`)

`ArchitectureRegistry::with_builtins()`는 외부 크레이트 없는 RFC 8259 JSON 파서(`HfConfig::from_json_str`)를 통해 35개 이상의 HuggingFace `model_type`을 포괄하는 **31개의 구체적 `ModelArchitectureRecipe` 구현**을 기본 제공합니다.

| 모달리티 / 패러다임 | 내장 레시피 구조체 (`synop_model::recipe`) | 지원 모델 계열 (`model_type`) |
| :--- | :--- | :--- |
| **자기회귀 LLM 및 프런티어** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1/2/3/4, Qwen 2/2.5/3/4, Mistral, Mixtral, Gemma 1/2/3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **선형, SSM 및 하이브리드 시퀀스** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, Hybrid Transformer-SSM, TTT-Linear / Titans, H-Net 동적 청킹 |
| **비전 및 멀티모달** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, Vision-Language (`EncoderProjectorBridge` 포함 `VLM`), Deformable DETR |
| **디퓨전, 플로우 및 이산 DLM** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR(1패스 하이브리드 AR/디퓨전), Diffusion-Gemma |
| **오디오 및 음성** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, RNN-T 스트리밍 트랜스듀서, 다중 코드북 오디오 코덱-LM (RVQ/FSQ) |
| **월드 모델 및 피지컬 AI / 로보틱스** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Cosmos / Genie / DIAMOND / V-JEPA2-AC 월드 모델, `ActionSafetyBounds`를 갖춘 VLA 로봇 정책 |
| **3D, 과학 및 뉴로모픽** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, Instant-NGP HashGrid NeRF, FNO-2D PDE 솔버, GPS 등변 그래프 트랜스포머, Spikformer, AELIF SNN |

### 1.3 단계별 가이드: 체크포인트 로딩 및 네이티브 Rust 토크나이저

모든 체크포인트 로드는 **제로 피클 4단계 검증 파이프라인**을 따릅니다.

1. **`config.json` 파싱 및 동결 토폴로지 구축**: `HfConfig::from_json_str`와 `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)`를 호출해 표준 `ParamPathId`와 HuggingFace/GGUF 텐서 이름을 SynOP 경로로 매핑하는 `WeightKeyMapper`가 포함된 `BuiltArchitecture`를 생성합니다.
2. **안전한 메모리 매핑 가중치 로드**:
   - **Safetensors v1**: `ShardedWeightManifest` + `SafetensorsWeightSource`로 단일 또는 샤딩된 `.safetensors` 파일을 엽니다. 모든 샤드 파일명은 `synop_hal::PathNormalizer`를 통과해 `../` ZIP-slip 순회를 차단하며, 모든 텐서 슬라이스는 범위 검사와 선택적 유한성 검증을 거칩니다.
   - **GGUF v3**: `GgufWeightSource`로 양자화된 `.gguf` 파일(`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `BF16`, `F16`, `F32`)을 엽니다. 블록은 사전 float32 확장 없이 `WeightBank` 내부에 패킹된 상태 그대로 유지됩니다.
3. **무결성 검증 및 선택적 어댑터 부착**: 체크포인트 헤더·텐서에 대해 32바이트 RFC 7693 `Blake2b256` 다이제스트를 계산하고, `AliasGroupVerifier`로 공유 가중치를 검증하며, 기본 가중치 버퍼를 건드리지 않고 LoRA/DoRA 어댑터를 `AdapterBank`에 등록합니다.
4. **외부 크레이트 없는 네이티브 토크나이저 로드**: `TokenizerLoader` / `TokenizerRegistry`는 세 가지 주요 알고리즘 전체에 대해 HuggingFace `tokenizer.json`을 네이티브로 파싱합니다.
   - **`ByteLevelBpeTokenizer`** (GPT-2/Llama-3/Qwen/DeepSeek, `gpt2_byte_to_unicode` 사용)
   - **`WordPieceTokenizer`** (BERT/BGE/E5, `##` 연속 접두사)
   - **`UnigramTokenizer`** (SentencePiece / T5 / Gemma / XLM-R Viterbi 분할)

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

## 2. 레이어 5 — 프로덕션 서빙 엔진 (`synop-serve`)

`synop-serve`는 엄격한 TTFT(첫 토큰 생성 시간) 및 TPOT(출력 토큰당 지연 시간) SLO를 지키면서 GPU/CPU 활용률을 극대화하도록 설계된 결정론적 락프리 파이프라인으로 유입 요청을 조율합니다.

```mermaid
flowchart LR
    REQ["유입 요청<br/>(텍스트 / 이미지 / 비디오 / 오디오)"] --> SCH["연속 배칭<br/>스케줄러"]
    SCH --> RAD["프리픽스 라딕스 캐시<br/>(공유 프롬프트 KV)"]
    SCH --> PKV["페이징 KV 블록 할당기<br/>(단편화 제로)"]
    SCH --> LORA["다중 LoRA 라우터<br/>(요청별 어댑터)"]
    RAD & PKV & LORA --> EXEC["실행 엔진<br/>(프리필 / 디코딩 / 분리 서빙)"]
    EXEC --> SPEC["투기적 검증기<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["스트리밍 출력 + 텔레메트리"]
```

### 2.1 연속 배칭 스케줄러 (`core::sched` 및 `exec::gov_and_transport`)

정적 배칭은 빠른 요청이 배치 내 가장 긴 시퀀스가 끝날 때까지 기다리게 만들어 가속기 FLOPs의 50–80%를 낭비합니다. `ContinuousBatchScheduler`는 **반복(토큰 스텝) 단위**로 스케줄링합니다.

- **48B `TokenBudgetPlanner` 기반 청크 프리필(Chunked Prefill)**: 긴 프롬프트(예: 16k 토큰)를 유계 청크(예: 512–2048 토큰)로 분할해 활성 디코딩 토큰과 함께 단일 `StepSchedulePlan`에 패킹합니다. 덕분에 거대한 프롬프트 하나가 다른 모든 사용자의 디코딩 TPOT를 정체시키는 현상을 방지합니다.
- **선점 (`PreemptionCoordinator`)**: KV 페이지가 부족해지면 배치 전체를 OOM으로 크래시시키는 대신 설정 가능한 `PreemptionPolicy`(페이지를 호스트 RAM으로 스왑하거나 재개 시 재계산)에 따라 낮은 우선순위 시퀀스를 선점합니다.
- **멀티 테넌트 SLA 거버넌스 (`AdmissionGovernanceController`)**: 정확한 **48바이트 `TenantSlaPolicy`** 예산(`ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, 가중 공정 큐잉 `fair_share_weight`, `priority_tier`)을 강제합니다.

### 2.2 페이징 KV 캐시 및 MLA 메모리 절감 계산 (`core::kv` 및 `offload_kv`)

요청마다 연속된 `[max_seq_len]` KV 버퍼를 예약해 내·외부 단편화로 VRAM의 60–80%를 낭비하는 대신, **`PagedKvPool`**은 **`KvBlockQuantDesc`**(48B; `F32`, `BF16`, `F16`, `FP8` 및 양자화 KV 지원)로 기술되는 고정 크기 물리 블록으로 VRAM을 분할합니다. **`KvCacheManager`**는 RAII **`PageLeaseGuard`**(비동기 디코딩이나 32B **`KvRewindReceipt`** 기반 투기적 되감기 중 use-after-free 방지)로 보호되는 `PagedKvBlockTable`을 통해 각 시퀀스의 논리적 위치를 물리적 `PagedBlockId`에 매핑합니다.

#### 구체적 메모리 계산: 표준 GQA vs 흡수(Absorbed) MLA 페이징 어텐션

64개 레이어, `hidden_size = 5120`, `head_dim = 128`, `BF16` KV 캐시(원소당 2바이트), **32,768토큰 컨텍스트** 모델을 가정해 봅니다.

| 어텐션 아키텍처 | 서빙 커널 (`synop-compute`) | 토큰·레이어당 KV 바이트 | 총 KV RAM (32k 1시퀀스) | 48 GB KV 풀의 동시 32k 시퀀스 수 |
| :--- | :--- | :--- | :---: | :---: |
| **표준 MHA** (`40` KV 헤드) | `paged_attention_splitk` | `2 × 40 × 128 × 2B = 20,480 B` | **42.9 GB** | 1 시퀀스 |
| **GQA-8** (`8` KV 헤드, 예: Llama-3) | `paged_attention_splitk` | `2 × 8 × 128 × 2B = 4,096 B` | **8.59 GB** | 5 시퀀스 |
| **Absorbed MLA** (`d_c = 512`, `d_rope = 64`, DeepSeek V2/V3/V4) | `absorbed_mla_paged_attention` | `(512 + 64) × 2B = 1,152 B` | **2.42 GB** | **19 시퀀스** (GQA 대비 3.6배, MHA 대비 17.8배) |
| **Absorbed MLA + FP8 KV** (원소당 `1B`) | `absorbed_mla_paged_attention` | `(512 + 64) × 1B = 576 B` | **1.21 GB** | **39 시퀀스** |

초장문 희소 컨텍스트(`MSA-2`)의 경우 **`OffloadedSparseKvPrefetcher`**가 룩어헤드 티켓(`LookaheadPrefetchTicket`)을 사용해 어텐션에 앞서 호스트 RAM에서 콜드 KV 페이지(`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`)를 비동기로 스테이징합니다.

### 2.3 프리픽스 라딕스 캐시 (`core::prefix_radix`)

공유 시스템 프롬프트, 도구 스키마, 퓨샷 예시, Tree-of-Thought 분기는 흔히 프롬프트 토큰의 70–95%를 차지합니다. **`PrefixRadixCache`**는 완료된 KV 페이지를 **충돌 방지 4튜플 `RadixEdgeKey`**로 색인된 라딕스 트라이에 저장합니다.

1. **토큰 ID 청크** (페이지 정렬된 정확한 토큰 슬라이스)
2. **`adapter_slot_id`** (LoRA 어댑터 A의 캐시된 KV 상태가 어댑터 B로 누출되는 것을 원천 차단)
3. **32바이트 `ModalityHash` (BLAKE2b-256)** (동일한 `<image>` 플레이스홀더 토큰을 공유하는 서로 다른 이미지/오디오 클립의 충돌을 방지)
4. **KV 정밀도 / 양자화 태그**

메모리 압박이 발생하면 **`PrefixRadixCache`**는 **`RadixEvictionGuard`**를 통해 **OOM 축출 우선순위 8(가장 먼저 축출)**을 적용받으므로, 활성 요청이 선점되기 전에 참조되지 않는 캐시 프리픽스 블록이 즉시 회수됩니다.

### 2.4 다중 LoRA 핫스왑 및 기아 없는 가중치 전환 (`exec::spec_and_lora`)

**`MultiLoraBatchDispatcher`**는 **기본 모델 복제 0바이트**로 **단일 연속 배치** 안에서 수십 개의 고객 파인튜닝 모델을 동시에 서빙합니다.
1. 레이어 4 `AdapterBank`에서 불변 `Arc<AdapterOverlayBinding>` 스냅샷을 고정합니다.
2. 배치 토큰을 `adapter_slot_id`별로 그룹화해 정확한 **48바이트 GPU POD `SgmvSegmentEntry`** 디스크립터(`SgmvBatchDescriptor`)를 생성합니다.
3. 전체 배치에 대해 **1회의 공유 동결 기본 GEMM**(밀집 BF16/FP8 또는 양자화 Q4/NVFP4)을 실행한 뒤, 각 세그먼트의 저랭크 `LoRA` / `DoRA` / `Steering` 델타(`ΔW·x = (α/r) · B(A·x)`)를 더합니다.

RL 사후 학습이나 CI가 새 기본 가중치를 배포하면 **`WeightHotSwapCoordinator`**가 진행 중인 스트림을 끊지 않고 활성 세대를 원자적으로 교체합니다(`WeightSwapReceipt`, 24B `HalEventToken`을 내장한 48B 구조체).

### 2.5 투기적 디코딩 및 블록 디퓨전 디코딩 (`exec::spec_and_lora` 및 `speculative_bridge`)

자기회귀 디코딩은 토큰 1개를 생성하기 위해 수십 GB의 가중치를 읽는 메모리 대역폭 병목 작업입니다. **`SpeculativeDecodeCoordinator`**(및 **`FrontierSpeculativeBridge`**)는 **8종의 내장 `SpecDraftStrategy` 모드** 중 하나를 사용해 디코딩을 연산 중심의 배치 검증 스텝으로 전환합니다.

- **`DSparkConfidence`** (`L3 DSparkConfidenceDrafter` + `HardwareAwareConfidenceScheduler`): 하드웨어 루프라인과 토큰 신뢰도에 따라 드래프트 길이 `K`를 동적으로 조절하는 준-자기회귀 저랭크 게이트 RNN 드래프터.
- **`DFlashBlockDiffusion`** (`L3 DFlashBlockDiffusionDrafter`): 다중 레이어 타깃 KV 주입을 갖춘 1패스 비인과 블록 디퓨전 드래프터.
- **`MtpChain`** (`L3 MtpModuleChain`): 타깃 트렁크에 직접 부착된 DeepSeek-V3 / Raon 네이티브 다중 토큰 예측(MTP) 헤드.
- **`TiDarSelfDraft`**: 단일 순전파 안에서 인과 검증과 양방향 드래프팅을 동시에 수행하는 1패스 하이브리드 방식.
- 고전적 **`DraftModel`**, **`MedusaHeads`**, **`EagleTree`**, 그리고 코드/RAG 편집용 조회 드래프팅 **`PromptNgram`**.

#### 정확한 무손실 기각 샘플링(Rejection Sampling) 보장

드래프트 분포 `q(x)`에서 샘플링된 `K`개의 드래프트 토큰 `x_1, …, x_K`와 단일 배치 타깃 순전파로 얻은 `p(x_1), …, p(x_{K+1})`가 주어졌을 때:
- 각 위치 `i = 1..K`에 대해 무상태 **`Philox4x32`**(`StatelessTokenSampler`)에서 결정론적 균등 난수 `u_i ~ Uniform(0, 1)`을 뽑아 `u_i <= min(1, p(x_i) / q(x_i))`일 때만 `x_i`를 수락합니다.
- 첫 기각 위치 `j`에서는 잔차 보정 분포 `norm(max(0, p(x) - q(x)))`에서 보정 토큰을 샘플링하고 **`KvCacheManager`(`KvRewindReceipt`)와 `PagedStatePool`(SSM/SNN CoW 스냅샷 롤백) 모두를 원자적으로 위치 `j`로 되감습니다**.
- **수학적 정리**: 결과 토큰 스트림은 타깃 모델 단독 샘플링과 **분포가 수학적으로 완전히 동일**하므로 품질 저하가 전혀 없으면서 디코딩 처리량을 2–4배 끌어올립니다.

#### 올바른 투기적 전략 선택하기 (`SpecDraftStrategy`)

| 전략 | 추가 파라미터 / 메모리 | 별도 드래프트 체크포인트 필요? | 최적 워크로드 및 배치 구간 |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | 초소형 게이트 RNN 드래프터 | 예 (경량 드래프터) | 범용 대화형 LLM 채팅(`배치 1–16`); `HardwareAwareConfidenceScheduler`가 토큰별로 `K` 자동 조절 |
| **`DFlashBlockDiffusion`** | 경량 비인과 블록 헤드 | 예 (블록 디퓨전 드래프터) | 8–16개 병렬 드래프트 토큰으로 무거운 타깃 가중치 비용을 상각하는 추론·장문 CoT 생성 |
| **`MtpChain`** | 네이티브 MTP 투영 헤드 | 아니요 (DeepSeek-V3 / Raon에 내장) | 기본 체크포인트에 `MtpDepthHead` 가중치가 이미 포함된 경우 설정 없이 즉각적인 네이티브 가속 |
| **`TiDarSelfDraft`** | 추가 파라미터 0 | 아니요 (1패스 자가 드래프팅) | 이전 토큰을 검증하면서 다음 블록을 동시에 드래프팅하는 하이브리드 AR/디퓨전 모델(`TiDARRecipe`) |
| **`DraftModel`** | 소형 동반 모델 (예: 70B에 1B) | 예 (동일 토크나이저 필수) | 같은 모델 계열에 소형 형제 모델이 존재하는 고전적 투기적 디코딩 |
| **`EagleTree` / `MedusaHeads`** | 피처 수준 트리 / 다중 헤드 | 예 (학습된 헤드) | 트리 구조 검증(`SpecTreeCandidate`)을 통해 저온도 코딩/수학 태스크에서 높은 수락률 달성 |
| **`PromptNgram`** | 추가 파라미터 0 | 아니요 | 출력 토큰이 프롬프트의 구간을 그대로 복사하는 코드 편집, RAG 요약, 문서 재작성 |

### 2.6 디코딩 제어 및 락프리 관측성 (`core::decode`, `exec::telemetry`)

- **결정론적 샘플링 및 문법 제약**: `StatelessTokenSampler`(`Philox4x32`로 배치 크기에 무관한 출력 보장), `LogitProcessorChain`(`NoRepeatNGramLogitsProcessor`, `TypicalLogitsWarper`, `EpsilonLogitsWarper`, `EtaLogitsWarper`), 제로 오버헤드 JSON/정규식 제약 디코딩용 **32× `BitPackedWord` `GrammarBitmaskFsm`**, `StopCriteriaEvaluator`, 스트리밍 UTF-8 `ByteVocabDetokenizer`.
- **제로 락 텔레메트리**: `LiveTelemetrySidecar`는 Vyukov MPSC **`BoundedTelemetryRing`**(32B `KvLayerTelemetryRec`) 위에서 256버킷 **`LockFreeHdrHistogram`** 지연 분위수(p50/p95/p99 TTFT 및 TPOT)를 수집하고, 오토스케일러와 `synop-inspect`에 **`ServingSloSnapshot`**을 노출합니다.

### 2.7 단계별 추적: 엔진 반복 1회 전체 흐름

모든 레이어 5 하위 시스템이 락이나 스톨 없이 어떻게 맞물리는지 `ServingEngine` 내부의 밀리초 단위 1스텝을 따라가 봅니다.

1. **수락 및 SLA 검사**: 유입 요청은 `EngineCoreQueue`로 들어가 `AdmissionGovernanceController::admit`을 통과하며, 여기서 테넌트별 `TenantSlaPolicy` WFQ 가중치, 동시 진행 한도, KV 페이지 상한(`FLAG_REJECT_ON_SLO_BREACH` 또는 `FLAG_ALLOW_PREEMPT`)이 강제됩니다.
2. **프리픽스 라딕스 조회**: 새로 수락된 각 요청에 대해 `PrefixRadixCache::match_prefix`가 4튜플 라딕스 트리 `(tokens, adapter_slot_id, mm_hash, kv_precision)`를 탐색하고, 기존 물리 `PagedBlockId`를 시퀀스의 `PagedKvBlockTable`에 직접 연결하여 일치한 페이지의 프리필 연산을 100% 생략합니다.
3. **반복 계획 수립**: `ContinuousBatchScheduler::plan_next_step`이 `TokenBudgetPlanner`로 `(활성 디코딩 토큰) + (청크 프리필 슬라이스)`를 단일 `StepSchedulePlan`에 패킹합니다. `PagedKvPool`이 새 페이지 임대를 충족하지 못하면 먼저 `RadixEvictionGuard`가 유휴 우선순위 8 프리픽스 페이지를 회수하고, 그래도 부족할 때만 `PreemptionCoordinator`가 최하위 우선순위 실행 시퀀스를 선점합니다.
4. **배치 실행 + 다중 LoRA SGMV**: 실행 엔진이 **1회의 동결 기본 모델 패스**(디코딩 배치는 `DecodeGraphBucketRunner`의 CUDA Graph 버킷, 가변 프리필은 `flash_attn_varlen`)를 실행하는 동안 `MultiLoraBatchDispatcher`가 요청별 `SgmvSegmentEntry` 어댑터 델타를 즉석에서 오버레이합니다.
5. **투기적 검증 및 원자적 롤백**: 투기적 디코딩이 활성화된 경우 `SpeculativeDecodeCoordinator`가 단일 순전파로 `K`개 드래프트 토큰을 검증하고, 무상태 `Philox4x32` 기각 샘플링을 실행하며, 토큰 `j < K`가 기각되면 `KvCacheManager`(`KvRewindReceipt`)와 `PagedStatePool`(하이브리드 SSM/SNN 모델용)을 모두 원자적으로 되감습니다.
6. **문법 필터, 디토크나이즈 및 스트리밍**: `StatelessTokenSampler`가 다음 토큰을 선택하기 전에 `GrammarBitmaskFsm`이 유효하지 않은 토큰을 마스킹하고, `StopCriteriaEvaluator`가 EOS/중지 시퀀스를 검사하며, `ByteVocabDetokenizer`가 유효한 UTF-8을 `ServingTransportPort`의 32바이트 `TokenStreamFrame`으로 점진 방출하고, `LiveTelemetrySidecar`가 핫패스를 차단하지 않고 스텝 지연을 기록합니다.

---

## 3. 6가지 서빙 패러다임 전체 (`exec::pipeline` 및 `exec::disagg`)

`PipelineRegistry`는 여섯 가지 프로덕션 배포 패러다임 전반에 걸쳐 균일한 `ServingPipeline` 트레이트(`0 E0191`)를 제공합니다.

| # | 서빙 패러다임 | 내장 파이프라인 / 프리미티브 | 구체적 배포 레시피 |
| :-: | :--- | :--- | :--- |
| **1** | **자기회귀 토큰 스트리밍** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | LLM 및 VLM; 청크 프리필(`TokenBudgetPlanner`), FP8/BF16 페이징 KV, 시스템 프롬프트용 프리픽스 캐싱, `MtpChain`/`DSparkConfidence` 드래프팅 활성화 |
| **2** | **반복 디노이징 / 플로우 및 이산 디퓨전** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | 이미지/비디오 DiT, Flux, SD3 Rectified Flow, DMD2/sCM 1–4스텝 생성기; 배치 CFG 스텝 전반의 재현성을 위해 요청별 `Philox4x32` 시드 고정 |
| **3** | **오디오 / 음성, 월드 롤아웃 및 실시간 제어** | `AutoregressivePipeline` (인코더-디코더/코덱-LM), `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + NaN 비상 정지) | Whisper/Conformer-RNNT 스트리밍 ASR, Cosmos/Genie 잠재 롤아웃, 또는 `LockFreeHdrHistogram`으로 엄격한 마이크로초 마감 SLA를 추적하는 10–500 Hz 로보틱스 VLA 제어 루프 |
| **4** | **임베딩 및 리랭킹 배치** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + L2 정규화) | 고처리량 BERT, XLM-R, BGE, E5 양방향 인코더; KV 할당 비활성화(`total_blocks = 0`) 및 `flash_attn_varlen` 가변 패킹 극대화 |
| **5** | **분리(Disaggregated) 프리필 / 디코딩** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `KvTransferBackend`, `CoalescedPageRun` (32B), `handle_peer_abort` | 전용 **프리필 풀**(연산 병목, 고 TFLOPS)이 병합된 KV 페이지 런을 레이어별로 **디코딩 풀**(대역폭 병목, 대용량 HBM)로 스트리밍; 피어 중단 시 연쇄 장애 없이 임대 깔끔하게 해제 |
| **6** | **엣지 / 모바일 / 게임 단일 바이너리** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (32B `TokenStreamFrame`) | CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM, Unreal Engine 5(`-fno-exceptions -fno-rtti`)용 무의존성 단일 바이너리 |

#### 심화 분석: 분리 프리필/디코딩 및 경성 실시간 안전성

- **분리 서빙 (`exec::disagg`)**: 긴 프롬프트는 연산 병목인 반면 디코딩은 HBM 대역폭 병목입니다. 이를 별도의 프리필(`DisaggRole::Prefill`) 풀과 디코딩(`DisaggRole::Decode`) 풀로 분리하면 TTFT 폭증이 TPOT를 저하시키는 것을 막을 수 있습니다. `DisaggregatedKvTransferPort`는 연속 페이지 인덱스를 32바이트 **`CoalescedPageRun`** 디스크립터로 병합하고, 원격 슬랩 허가(`VerifiedRemoteSlabGrant`)를 검증한 뒤 `KvTransferBackend`(RDMA/NVLink/IPC/InProcess)로 KV 레이어를 비동기 스트리밍합니다. 피어가 전송 중 크래시하면 `handle_peer_abort`가 `PeerAbortReport`를 반환하고 임대된 모든 블록을 결정론적으로 회수합니다.
- **경성 실시간 VLA 및 로보틱스 제어 (`RealtimeControlPipeline`)**: 10–500 Hz 물리 제어 루프에서는 침묵 `NaN` 출력이나 클리핑되지 않은 토크 델타가 물리적 위험을 초래합니다. `RealtimeControlPipeline`은 마이크로초 마감 SLA를 강제하고, 예측된 모든 액션 청크를 **`ActionSafetyBounds`**(`lower`, `upper`, 스텝당 `max_abs_delta`)로 클램핑하며, 비유한 텐서가 감지되면 즉시 결정론적 영속도 비상 정지 폴백을 발동합니다.
- **제약 구조화 출력 (`GrammarBitmaskFsm`)**: 레이어 0의 `BitPackedWord` 비트셋 32개로 구축된 `GrammarBitmaskFsm`은 Python 정규식 백트래킹이나 추가 호스트-디바이스 동기화 없이 마이크로초 단위로 정확한 JSON 스키마 또는 도구 호출 문법 마스크를 로짓에 직접 적용합니다.

---

## 4. 엔드투엔드 동작 예제

### 4.1 Python: 페이징 KV + 4튜플 프리픽스 라딕스 캐시 + 연속 배칭 + 샘플링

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

### 4.2 Rust: 다중 LoRA 및 투기적 검증을 결합한 `ServingEngine` 구성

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

## 5. 프로덕션 구성 튜닝 체크리스트

| 파라미터 | 권장 시작값 | 튜닝 트레이드오프 |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (디코딩 중심) 또는 `32` (장문 프리필) | 페이지가 작을수록 테일 낭비가 줄고 프리픽스 캐시 히트 세밀도가 높아지며, 클수록 `paged_attention_splitk` 메모리 병합 효율이 향상됩니다. |
| **KV 정밀도 (`KvBlockQuantDesc`)** | `BF16` 기본 → 32k 이상 컨텍스트에서 `FP8` (`E4M3FN`) | KV VRAM을 절반으로 줄이고 최대 동시 시퀀스 수를 2배로 늘립니다. 활성화 전 needle-in-a-haystack 평가로 퍼플렉시티를 검증합니다. |
| **청크 프리필 예산 (`TokenBudgetPlanner`)** | `1024–2048` 토큰/스텝 (대화형) / `4096+` (오프라인 배치) | 예산이 작을수록 긴 프롬프트 유입 중 p99 디코딩 TPOT가 촘촘해지고, 클수록 프리필 TFLOPS 활용률이 높아집니다. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `PagedKvPool` 블록의 `25–50%` | 우선순위 8 축출이 선점 전에 유휴 프리픽스 블록을 자동 회수하므로 공격적으로 설정해도 안전합니다. |
| **투기적 룩어헤드 (`max_draft_tokens`)** | `4–6` (`MtpChain` / `DSparkConfidence`) 또는 `8–16` (`DFlashBlockDiffusion`) | 배치 크기가 작을 때(1–8, 대역폭 병목) 높이고, 대배치(32+)에서는 낮추거나 `HardwareAwareConfidenceScheduler`로 자동 게이팅합니다. |
| **CUDA Graph 버킷 (`DecodeGraphBucketRunner`)** | 2의 거듭제곱 (`1, 2, 4, 8, 16, 32, 64`) | 프라이빗 풀 VA 점유를 제한하면서도 소배치 디코딩의 CPU 런치 오버헤드를 제거합니다. |

#### 단계별 KV 풀 용량 산정 공식

프로덕션에 모델을 배포하기 전에 추측 대신 하드웨어 메모리 예산으로부터 `PagedKvPool::new(qdesc, total_blocks)`를 계산합니다.

1. **가용 KV VRAM 계산**:
   ```text
   KV_Budget_Bytes = Total_GPU_VRAM - Model_Weight_Bytes - LoRA_Bank_Bytes - Activation_And_Graph_Headroom (typically 2–4 GB)
   ```
2. **KV 페이지당 정확한 바이트 수 계산** (표준 GQA는 `qdesc.block_bytes`, MLA는 압축 잠재 페이지 크기):
   ```text
   Block_Bytes_GQA = 2 (K & V) * num_layers * page_size_tokens * num_kv_heads * head_dim * dtype_bytes
   Block_Bytes_MLA = num_layers * page_size_tokens * (d_c + d_rope) * dtype_bytes
   ```
3. **`total_blocks` 및 최대 동시 토큰 용량 도출**:
   ```text
   total_blocks       = floor(KV_Budget_Bytes / Block_Bytes)
   max_kv_tokens_pool = total_blocks * page_size_tokens
   ```
4. **가드레일 설정**: `PrefixRadixCache`의 `max_cached_pages`를 `total_blocks`의 `25–50%`로 설정하고, `TenantSlaPolicy`에 테넌트별 `max_kv_pages`를 구성한 뒤, 프로덕션 트래픽을 열기 전에 합성 피크 부하에서 `ServingEngine::slo_snapshot()["kv_used_pages"]`와 `PrefixCacheMetrics`를 모니터링합니다.

*예시 (RTX 6000 Ada 48 GB에서 8B BF16 GQA-8 모델 서빙: 32레이어, `head_dim = 128`, `page_size_tokens = 16`, `BF16` KV)*:
- 가중치(`16 GB`) + 여유분(`4 GB`)을 제외하면 KV 캐시용으로 `28 GB`가 남습니다.
- `Block_Bytes_GQA = 2 * 32 * 16 * 8 * 128 * 2B = 2,097,152 B` (정확히 **2 MiB / 페이지**).
- `total_blocks = 28 GiB / 2 MiB = 14,336 페이지` → **`229,376` 동시 KV 토큰** (예: 4k 컨텍스트 동시 사용자 56명, FP8 KV 적용 시 110명 이상).

---

## 6. 주요 서빙 문제 해결 플레이북

| 증상 | 추정 근본 원인 | `synop-serve`의 구체적 해결책 |
| :--- | :--- | :--- |
| **KV 풀 OOM / 갑작스러운 선점 급증** | 급증하는 `max_new_tokens`에 비해 `PagedKvPool` 크기가 작거나, 중단된 스트림에서 `PageLeaseGuard`가 누수됨 | KV 블록을 `FP8`로 전환(또는 MLA `absorbed_mla_paged_attention` 사용)하고, `TenantSlaPolicy`에서 테넌트별 `max_kv_pages` 상한을 설정하며, 스트림 드롭 후 `KvCacheManager::used_pages`가 0으로 돌아오는지 확인합니다. |
| **프리필 테일 지연 (p99 TTFT 급증)** | 청크되지 않은 수천 토큰 프롬프트가 디코딩 반복을 차단하거나, 공유 시스템 프롬프트에서 캐시 미스 발생 | `TokenBudgetPlanner`(`1024–2048` 토큰 예산)로 청크 프리필을 활성화하고 `PrefixRadixCache` 히트율(`PrefixCacheMetrics`)을 점검하며, 시스템 프롬프트가 `page_size_tokens` 경계에 깔끔하게 정렬되는지 확인합니다. |
| **LoRA 랭크 / 어댑터 슬롯 불일치** | 요청의 `adapter_slot_id`가 `AdapterBank`에 미등록되었거나, LoRA 랭크 `r`이 디스패처의 설정 세그먼트 버퍼를 초과함 | `MultiLoraBatchDispatcher` 활성 슬롯을 검사하고, `AdapterId::as_overlay_tag()`가 로드된 `AdapterLayerWeights`와 일치하는지, `max_active_adapters_per_batch`가 동시 테넌트 수를 포괄하는지 확인합니다. |
| **낮은 투기적 수락률 (< 40%)** | 드래프트와 타깃 모델 간 도메인 편차, 높은 샘플링 온도(`T > 1.0`), 또는 검증 비용이 절감 효과를 초과하는 대배치 포화 | `HardwareAwareConfidenceScheduler`(`DSparkConfidence`)를 켜 낮은 신뢰도 토큰에서 드래프트 길이 `K`를 자동 축소하거나, 온-분포 `MtpChain`/`DFlashBlockDiffusion`으로 전환하거나, 배치 크기 32 이상에서 투기적 디코딩을 비활성화합니다. |
| **프리픽스 캐시 스래싱 (히트율 0%)** | 시스템 프롬프트의 0번 토큰에 동적 타임스탬프/UUID가 들어가거나, `RadixEdgeKey`의 `ModalityHash` / `adapter_slot_id`가 불일치함 | 정적 지침이 프리픽스 정렬을 유지하도록 요청별 동적 메타데이터를 프롬프트 **끝부분**으로 옮기고, 동일한 이미지에 대해 `modality_hash` 입력이 결정론적인지 확인합니다. |
| **워커 크래시 후 분리 풀 정체** | 프리필 또는 디코딩 피어가 전송 중 연결이 끊길 때 원격 KV 전송 임대가 열린 채로 남음 | 전송 헬스 모니터가 `DisaggregatedKvTransferPort::handle_peer_abort`를 호출해 `PeerAbortReport`를 확인하고 고아 `InFlightKvTransfer` 페이지를 즉시 회수하도록 보장합니다. |

---

## 7. 빠른 검증 체크리스트 (레이어 4–5)

아래의 CPU 격리 테스트를 실행하여 31개 모델 레시피, 토크나이저, CoW 상태 분기, 페이징 KV 풀, 프리픽스 라딕스 트리, 다중 LoRA 디스패치, 투기적 검증 및 서빙 거버넌스 전체를 검증합니다.

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```

---

C99/C++20, C#/.NET/Unity, TypeScript, Java/Kotlin 및 Android/iOS 서빙 바인딩은 [08 — 폴리글롯 상호운용성 및 게임·모바일 엔진](08-polyglot-interop-and-engines.md)을 참고하십시오. 갱신된 가중치를 `ServingEngine`에 핫스왑하는 RL 사후 학습 파이프라인은 [05 — 범용 강화학습 및 사후 학습](05-universal-rl-and-post-training.md)을 참고하십시오.
