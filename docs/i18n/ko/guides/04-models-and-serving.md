# 04 — 모델 및 고처리량 서빙 (`synop-model` 및 `synop-serve`)

:::tldr
- **목표** | `synop-model`(Layer 4)에서 31종 이상의 프로덕션 모델 아키텍처를 조립하고 `synop-serve`(Layer 5)에서 6가지 추론 패러다임으로 서빙합니다.
- **순서** | `config.json` 파싱으로 불변 토폴로지 구축 → `WeightBank` 메모리 매핑 및 `PrecisionMap`/`AdapterBank` 결합 → 페이징 KV·프리픽스 기수 재사용·투기적 디코딩 기반 연속 배칭 실행.
- **보장** | 엄격한 `INV-5` 분리(학습 루프 0, 옵티마이저 0, LoRA/CoW 분기 시 기본 가중치 복사 0)와 수학적으로 무손실인 기각 샘플링을 보장합니다.
:::

> **먼저 알아둘 용어**: **페이징 KV 풀(`PagedKvPool`)**은 OS 가상 메모리처럼 긴 문맥의 Key-Value 버퍼를 고정 크기 블록으로 쪼개 관리해 빈틈(단편화)을 없앱니다. **프리픽스 래딕스 캐시(`PrefixRadixCache`)**는 여러 요청이 공유하는 시스템 프롬프트의 KV 블록을 복사 없이 참조 카운트만 올려 재사용하며, **TurboQuant**는 블록별 min/max 메타데이터 없이 `Philox` 직교 회전 + `Lloyd-Max` + 1비트 `QJL`로 KV를 3~4비트까지 압축합니다. *(쉬운 개념 입문서: [`PagedKvPool`과 `PrefixRadixCache`](../concepts/paged-kv-and-radix-prefix-cache.html) · [제로 피클 Safetensors와 GGUF](../concepts/zero-pickle-safetensors-and-gguf.html))*

---

## 1. 불변 토폴로지 (`synop-model`) vs 서빙 엔진 (`synop-serve`)

`synop-model`은 `#![forbid(unsafe_code)]`를 강제하며 불변 그래프 구조, 메모리 매핑 가중치, Copy-on-Write 런타임 상태, 정밀도 규칙, 핫스왑 어댑터를 직교하는 뱅크로 분리합니다. `synop-serve`는 `INV-5` 규칙 아래 하드코딩된 디바이스 분기 없이 이 읽기 전용 뱅크를 소비합니다.

```mermaid
flowchart TD
    subgraph L4["Layer 4 — synop-model (불변 토폴로지 및 뱅크)"]
        TOPO["불변 토폴로지<br/>NetRegistry &amp; 31+ 레시피"]
        WB["WeightBank<br/>제로카피 Mmap"]
        SB["StateBank<br/>O(1) CoW 분기"]
        PM["PrecisionMap<br/>14종 양자화 프리셋"]
        AB["AdapterBank<br/>락프리 LoRA"]
        TOPO --> WB
        TOPO --> SB
        TOPO --> PM
        TOPO --> AB
    end

    subgraph L5["Layer 5 — synop-serve (순수 서빙 엔진)"]
        RADIX["PrefixRadixCache<br/>4튜플 키 &amp; 페이징 KV"]
        EXEC["ContinuousBatch &amp; SGMV<br/>1x 기본 GEMM + LoRA"]
        SPEC["투기적 검증기<br/>8전략 &amp; 롤백"]
        OUT["TokenStreamFrame<br/>문법 FSM + 텔레메트리"]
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
@card [WEIGHTS] `WeightBank` (제로카피)
단일·샤딩 Safetensors v1(`ShardedWeightManifest`, `SafetensorsWeightSource`)과 양자화 GGUF v3(`GgufWeightSource`)를 float32 확장 없이 `WeightBufferView`로 직접 매핑합니다. `PathNormalizer` ZIP-slip 차단, `AliasGroupVerifier` 공유 가중치 검사, 32바이트 RFC 7693 `Blake2b256` 무결성 다이제스트를 강제합니다.

@card [STATE] `StateBank` ($O(1)$ CoW 분기)
함수형 `Arc` 기반 `ModelStateContainer`(`StateEpochStamp` 32B, `StateBranchId`)로 빔 서치와 Tree-of-Thought 롤아웃용 나노초 단위 `fork_branch`를 제공합니다. 핵심 슬롯 4종(`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`)과 궤적 슬롯(`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`)을 지원합니다.

@card [PRECISION] `PrecisionMap` (선언형 SSOT)
`PrecisionMapManager`가 `PathGlobMatcher`로 각 표준 `ParamPathId`를 64B `PathPrecisionEntry`에 바인딩합니다(`"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`). 14종 `QuantRecipePreset`, `KvCachePrecisionSpec`, `QatStePolicy`, 무조건적 `GATE-07` `F32` 좌표 고정을 내장합니다.

@card [ADAPTERS] `AdapterBank` (락프리 오버레이)
`AdapterId`로 색인된 핫스왑 `LoRA`, `DoRA`, `QLoRA`, `Steering` 어댑터(`AdapterOverlayBinding`, `ScopedAdapterOverlay`)를 **기본 가중치 0바이트 복제**로 저장합니다. 직교 `ParamTransform`(`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`)을 조합합니다.
:::

> **모달리티 무결성 및 네이티브 토크나이저**: `ModalityRouter`는 이미지·오디오·3D 페이로드를 32B `ModalityHash`(`Blake2b256`) + 48B `ModalitySpanHeader`로 지문화하며, `ActionSafetyBounds`는 `GATE-07` 아래 로봇 VLA 출력을 클램핑합니다. `TokenizerLoader`/`TokenizerRegistry`는 외부 크레이트 없이 `ByteLevelBpeTokenizer`, `WordPieceTokenizer`, `UnigramTokenizer` 전반에서 HuggingFace `tokenizer.json`을 네이티브 파싱합니다.

---

## 2. 요청-토큰 서빙 라이프사이클

`ServingEngine`은 락프리 반복 단위 루프에서 청크 프리필 슬라이스와 활성 디코딩 토큰을 함께 패킹해 TTFT와 TPOT SLO를 동시에 보호합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Client as 클라이언트
    participant Batcher as ContinuousBatcher
    participant Radix as RadixPrefixCache
    participant KvPool as PagedKvPool
    participant Forward as Forward / SGMV
    participant Sampler as PhiloxSampler

    Client->>Batcher: 요청 제출 (TenantSlaPolicy)
    Batcher->>Radix: match_prefix(4튜플 RadixEdgeKey)
    Radix-->>Batcher: 캐시된 PagedBlockIds 연결
    Batcher->>KvPool: 신규 페이지 대여 (PageLeaseGuard)
    Batcher->>Forward: StepSchedulePlan (청크 프리필 + 디코딩)
    Forward->>Sampler: 1x 기본 GEMM + SGMV 로짓 (+ K 드래프트)
    Note over Sampler: GrammarBitmaskFsm + 무손실 기각 샘플링
    Sampler-->>KvPool: 기각 시 KvRewindReceipt (원자적 롤백)
    Sampler-->>Client: 32B TokenStreamFrame + HdrHistogram
```

:::steps
#### 1. 모델 토폴로지, 가중치 및 토크나이저 로드
`HfConfig::from_json_str`로 `config.json`을 파싱하고 `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)`로 불변 `BuiltArchitecture`(`NetRegistry`, `ModelConfig` 64B, `ModelInstance`, `PathRegistry`, `WeightKeyMapper`)를 구축합니다. Safetensors/GGUF 가중치를 메모리 매핑해 `Blake2b256` 다이제스트를 검증하고 네이티브 토크나이저를 로드합니다.

#### 2. 정밀도 규칙 및 다중 LoRA 어댑터 연결
`PrecisionMapManager`에 글롭별 양자화 규칙을 바인딩하고 `AdapterBank`에 테넌트 어댑터를 등록합니다. `MultiLoraBatchDispatcher`는 불변 `Arc<AdapterOverlayBinding>` 스냅샷을 고정하고 배치 토큰을 `adapter_slot_id`별로 묶어 48B GPU POD `SgmvSegmentEntry` 디스크립터(`SgmvBatchDescriptor`)를 생성하며, `WeightHotSwapCoordinator`는 24B `HalEventToken`을 내장한 48B `WeightSwapReceipt`로 새 기본 가중치를 원자적으로 교체합니다.

#### 3. 요청 수락, 프리픽스 재사용 및 청크 프리필
`AdmissionGovernanceController::admit`이 48B `TenantSlaPolicy` WFQ 예산(`ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, `fair_share_weight`, `priority_tier`)을 집행합니다. `PrefixRadixCache::match_prefix`는 일치하는 4튜플 `(tokens, adapter_slot_id, ModalityHash, kv_precision)` 페이지의 프리필을 건너뛰며, `ContinuousBatchScheduler::plan_next_step`은 청크 프리필(`TokenBudgetPlanner` 48B)과 디코딩 토큰을 패킹해 `PreemptionCoordinator`가 활성 시퀀스를 선점하기 전에 유휴 Priority-8 프리픽스 페이지(`RadixEvictionGuard`)를 먼저 회수합니다.

#### 4. 페이징 디코딩, 투기적 검증 및 스트리밍 실행
`PagedKvPool`(`KvBlockQuantDesc` 48B, `PageLeaseGuard`) 위에서 1× 불변 기본 패스(디코딩용 `DecodeGraphBucketRunner` CUDA Graph 버킷, 가변 프리필용 `flash_attn_varlen`)와 SGMV 어댑터 델타를 실행합니다. `GrammarBitmaskFsm`(32× `BitPackedWord`), `LogitProcessorChain`(`NoRepeatNGramLogitsProcessor`, `Typical`/`Epsilon`/`Eta` 워퍼), `StatelessTokenSampler`(`Philox4x32`), `StopCriteriaEvaluator`를 적용한 뒤 UTF-8 스트리밍 `ByteVocabDetokenizer`로 32B `TokenStreamFrame`을 `ServingTransportPort`에 전송하고 락프리 `LiveTelemetrySidecar`(`LockFreeHdrHistogram` + `BoundedTelemetryRing` + `ServingSloSnapshot`)에 기록합니다.
:::

### 정확한 무손실 기각 샘플링 보장

$K$개의 드래프트 토큰 $x_1, \dots, x_K \sim q(x)$와 배치 타깃 패스 1회로 얻은 $p(x_1), \dots, p(x_{K+1})$에 대해 `Philox4x32`에서 무상태 균등 난수 $u_i \sim \text{Uniform}(0, 1)$을 뽑고 아래 조건일 때만 $x_i$를 수락합니다.

$$
u_i \le \min\!\left(1,\, \frac{p(x_i)}{q(x_i)}\right)
$$

최초 기각 위치 $j$에서는 잔차 보정 분포 $\text{norm}(\max(0,\, p(x) - q(x)))$에서 보정 토큰을 샘플링하고 `KvCacheManager`(`KvRewindReceipt`, 32B)와 `PagedStatePool`(SSM/SNN CoW 롤백)을 위치 $j$로 원자적으로 되감습니다. 최종 출력 분포는 타깃 단독 샘플링과 수학적으로 동일합니다.

---

## 3. 하드웨어 백엔드 선택 및 트레이드오프

SynOP은 그래디언트를 유지하는 학습 상태와 순수 추론 서빙을 격리해 서빙 바이너리에 옵티마이저 오버헤드를 없애고 6개 하드웨어 백엔드로 일관되게 라우팅합니다.

:::compare
@col a 학습 엔진 (`synop-autograd`)
- **상태**: VJP/JVP/IFT/ODE 역전파용 순전파 활성화를 `Tape`에 보관하고 1×–2× 옵티마이저 모멘트(`AdamW`, `Muon`, `Lion`)를 할당합니다.
- **갱신**: 샤딩 가중치(`synop-dist` FSDP2/TP/CP/EP/PP)를 반드시 `VerifiedGrads` 유한성 검증을 거쳐 갱신합니다.
- **인계**: 기아 없는 `WeightHotSwapCoordinator`(`WeightSwapReceipt`)로 학습된 가중치를 라이브 서빙에 반영합니다.

@col b 순수 추론 엔진 (`synop-serve`)
- **불변량 (`INV-5`)**: 학습 루프 0, 자동미분 테이프 0, 옵티마이저 0, 하드코딩 디바이스 분기 0.
- **메모리**: 불변 mmap `WeightBank`, $O(1)$ CoW `StateBank`, 단편화 없는 `PagedKvPool`, Priority-8 `PrefixRadixCache`.
- **처리량**: 연속 반복 배칭, SGMV Multi-LoRA, 8종 투기적 전략, 분리 프리필/디코딩, 6종 배포 패러다임(`PipelineRegistry`).
:::

:::cards
@card [CUDA / ROCM] 데이터센터 및 워크스테이션 GPU
동적 `libcuda`/`libamdhip64` 디스패치, FlashAttention 1–4(`wgmma`/`tcgen05`), FP8/NVFP4 텐서 코어, `DecodeGraphBucketRunner` CUDA Graph 버킷, RDMA/NVLink 분리 KV 스트리밍을 제공합니다.

@card [CPU] 병렬 CPU 및 엣지 호스트
OpenMP 없는 `CpuWorkStealingPool`과 AVX2/AVX-512/NEON `SimdKernelVTable`로 mmap에서 직접 인플레이스 GGUF(`Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`) GEMV를 실행합니다.

@card [METAL] Apple Silicon UMA
M1–M4 4계층 통합 메모리 제로카피 버퍼, 3계층 AOT Metallib 캐싱, `MTLSharedEvent` 동기화를 무의존성 단일 바이너리로 제공합니다.

@card [VULKAN / TPU / OOT] 모바일, Cloud TPU 및 NPU
Android/데스크톱/UE5/Unity(`InMemoryFrameTransport`)용 Vulkan 1.3 SPIR-V + Timeline Semaphore, Cloud TPU v4–v6e용 OpenXLA PJRT(`libtpu.so`), 커스텀 NPU용 개방형 `HalDeviceRegistry`(`OOT_BASE`)를 지원합니다.
:::

---

## 4. 실행 가능한 서빙 및 Multi-LoRA 예제

탭을 전환해 페이징 KV 할당, 4튜플 프리픽스 캐싱, 모델 레시피 로드, 네이티브 토크나이징, Multi-LoRA 디스패치, SLA 거버넌스를 **6개 프로그래밍 언어**에서 확인합니다.

:::tabs group=lang
@tab [rs] Rust (ServingEngine · Multi-LoRA · TurboQuant KV)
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

    // Paged KV allocator (TurboQuant 3-bit: 0B block min/max metadata, ~4.74x vs FP16)
    let dev = synop_hal::DeviceHandle::new(synop_hal::DeviceKind::CPU, synop_hal::DeviceId(0));
    let qdesc = KvBlockQuantDesc::turboquant_3bit(16, cfg.num_key_value_heads as u32, 128, cfg.num_hidden_layers as u32)?;
    let pool = PagedKvPool::new(dev, qdesc, 2048)?;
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

@tab [py] Python (페이징 KV · 기수 캐시 · 모델 레시피 · 토크나이저)
```python
import json
import synop
from synop import model, serve

# 1. Configure Paged KV Pool (4 tokens/page, 2 KV heads, head_dim=16, 2 layers)
qdesc = serve.KvBlockQuantDesc.dense_f32(page_size_tokens=4, num_kv_heads=2, head_dim=16, num_layers=2)
pool = serve.PagedKvPool(qdesc, total_blocks=64)
kvm = serve.KvCacheManager(pool, qdesc)
radix = serve.PrefixRadixCache(pool, qdesc, max_cached_pages=32)

# 2. Insert a shared multimodal prefix with collision-proof 4-tuple key
prompt = [10, 20, 30, 40, 50, 60, 70, 80]
img_hash = model.modality_hash("vision", 1, [1, 3, 224, 224], synop.StorageFormat.dense(synop.float32), b"img_bytes")
radix.insert_prompt_pages(prompt, adapter_slot_id=1, mm_hash=img_hash)
hit = radix.match_prefix(prompt, adapter_slot_id=1, mm_hash=img_hash)
assert hit["matched_pages"] == 2 and hit["matched_tokens"] == 8

# 3. Schedule iteration-level chunked prefill + decode + deterministic Philox sampling
sched = serve.ContinuousBatchScheduler()
req_id, seq_id = sched.submit_request(prompt, max_new_tokens=32)
plan = sched.plan_next_step()
assert not plan["is_empty"] and plan["prefill_chunks"] == 1
sampler = serve.StatelessTokenSampler(seed=1234)
params = serve.SamplingParams.stochastic(seed=77, temperature=0.8, top_k=40, top_p=0.95, max_new_tokens=32)
out = sampler.sample_step([0.1, 3.5, 1.2, -0.5], params, seq_id=seq_id, step_index=0, eos_token_ids=[2])
print(f"req={req_id} token={out['token_id']} logprob={out['logprob']:.4f}")

# 4. Build live architecture from HF config.json & native HF tokenizer.json
reg = model.ArchitectureRegistry.with_builtins()
cfg = model.HfConfig.from_json_str(json.dumps({
    "model_type": "llama", "architectures": ["LlamaForCausalLM"],
    "vocab_size": 32000, "hidden_size": 512, "intermediate_size": 1536,
    "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
}))
built = reg.build_from_config(cfg, seed=7)
print(f"Built {built.family_name}: {built.subnet_count} subnets, {built.param_count:,} params")
```

@tab [ts] TypeScript (@synop-rs/synop)
```ts
import { KvBlockQuantDesc, PagedKvPool } from "@synop-rs/synop";

// 4 tokens/page, 2 KV heads, head_dim=16, 2 layers, 64 physical blocks
const qdesc = KvBlockQuantDesc.denseF32(4, 2, 16, 2);
const pool = new PagedKvPool(qdesc, 64);

console.log({
  blockBytes: qdesc.blockBytes.toString(),
  quantFingerprint: qdesc.quantFingerprint,
  totalBlocks: pool.totalBlocks,
  freeBlocks: pool.freeBlocks,
});
```

@tab [cpp] C++20 (synop/serve.hpp)
```cpp
#include <cstdio>
#include "synop/serve.hpp"

int main() {
    auto qdesc = synop::serve::KvBlockQuantDesc::dense_f32(4, 2, 16, 2);
    if (!qdesc) return 1;
    auto pool = synop::serve::PagedKvPool::create(qdesc.value(), 64);
    if (!pool) return 1;
    auto info = qdesc.value().info();
    if (!info) return 1;
    std::printf("KV blockBytes=%llu quantFp=%u\n",
                static_cast<unsigned long long>(info.value().block_bytes),
                info.value().quant_fingerprint);
    return 0;
}
```

@tab [cs] C# / Unity (SynOP.Serve)
```csharp
using System;
using SynOP.Serve;

using var qdesc = KvBlockQuantDesc.DenseF32(pageSizeTokens: 4, numKvHeads: 2, headDim: 16, numLayers: 2).Unwrap();
using var pool  = PagedKvPool.Create(qdesc, totalBlocks: 64).Unwrap();
var info = qdesc.Info().Unwrap();
Console.WriteLine($"KV blockBytes={info.BlockBytes}, quantFp={info.QuantFingerprint}");
```

@tab [java] Java 23 (rs.synop.serve)
```java
import rs.synop.serve.KvQuantDesc;
import rs.synop.serve.PagedKvPool;

try (KvQuantDesc qdesc = KvQuantDesc.denseF32(4, 2, 16, 2).unwrap();
     PagedKvPool pool  = PagedKvPool.create(qdesc, 64).unwrap()) {
    System.out.println("PagedKvPool stats=" + pool.stats().unwrap());
}
```
:::

---

## 5. 상세 참조

:::details 내장 모델 레시피 31종 이상 및 6가지 서빙 패러다임
### 내장 모델 레시피 31종 이상 (`ArchitectureRegistry::with_builtins()`)

무의존성 RFC 8259 JSON 파서(`HfConfig::from_json_str`)로 35종 이상의 HuggingFace `model_type`을 지원합니다.

| 모달리티 / 패러다임 | 내장 레시피 구조체 (`synop_model::recipe`) | 지원 모델 패밀리 (`model_type`) |
| :--- | :--- | :--- |
| **자기회귀 LLM 및 프론티어** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1–4, Qwen 2–4, Mistral, Mixtral, Gemma 1–3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **선형, SSM 및 하이브리드 시퀀스** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, Hybrid Transformer-SSM, TTT-Linear / Titans, H-Net 동적 청킹 |
| **비전 및 멀티모달** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, VLM (`EncoderProjectorBridge`), Deformable DETR |
| **확산, 플로우 및 이산 DLM** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR (1패스 하이브리드 AR/확산), Diffusion-Gemma |
| **오디오 및 음성** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, RNN-T 스트리밍 트랜스듀서, 멀티 코드북 오디오 코덱-LM (RVQ/FSQ) |
| **월드 모델 및 피지컬 AI / 로보틱스** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Cosmos / Genie / DIAMOND / V-JEPA2-AC 월드 모델, `ActionSafetyBounds` 적용 VLA 정책 |
| **3D, 과학 계산 및 뉴로모픽** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, Instant-NGP HashGrid NeRF, FNO-2D PDE 솔버, GPS 등변 그래프 트랜스포머, Spikformer, AELIF SNN |

### 6가지 서빙 패러다임 (`PipelineRegistry` 및 `ServingPipeline`)

| # | 서빙 패러다임 | 내장 파이프라인 / 프리미티브 | 배포 레시피 |
| :-: | :--- | :--- | :--- |
| **1** | **자기회귀 토큰 스트리밍** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | 청크 프리필(`TokenBudgetPlanner`), FP8/BF16 페이징 KV, 프리픽스 캐싱, `MtpChain`/`DSparkConfidence`를 조합한 LLM/VLM 서빙. |
| **2** | **반복 노이즈 제거 / 플로우 및 이산 DLM** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | DiT, Flux, SD3, DMD2/sCM 1–4스텝 생성기; 배치 CFG 스텝 전반에 요청별 `Philox4x32` 시드 고정. |
| **3** | **오디오, 월드 롤아웃 및 실시간 제어** | `AutoregressivePipeline`, `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + NaN 비상정지) | Whisper/Conformer-RNNT ASR, Cosmos/Genie 롤아웃, 마이크로초 마감 SLA를 갖는 10–500 Hz 로보틱스 VLA 제어 루프. |
| **4** | **임베딩 및 재정렬 배치** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + L2 정규화) | BERT, XLM-R, BGE, E5 양방향 인코더; `total_blocks = 0` 설정 후 `flash_attn_varlen` 가변 패킹 극대화. |
| **5** | **분리 프리필 / 디코딩** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `DisaggRole::{Prefill,Decode}`, `KvTransferBackend`, `CoalescedPageRun` (32B), `VerifiedRemoteSlabGrant`, `handle_peer_abort` (`PeerAbortReport`) | 연산 집약 프리필 풀이 병합된 KV 런을 RDMA/NVLink/IPC/InProcess로 HBM 집약 디코딩 풀에 스트리밍; 피어 장애 시 `InFlightKvTransfer` 대여 결정론적 회수. |
| **6** | **엣지 / 모바일 / 게임 단일 바이너리** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (32B `TokenStreamFrame`) | CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM, UE5(`-fno-exceptions -fno-rtti`)용 무의존성 바이너리. |
:::

:::details 하드웨어 HAL 백엔드 매트릭스 (CPU / CUDA / ROCm / Metal / Vulkan / TPU / OOT)
`synop-serve`의 모든 서빙 코드는 하드웨어 독립적입니다. `synop-hal`이 런타임에 벤더 드라이버를 동적 탐색(`DynamicLib`)하고 24바이트 POD `HalEventToken`으로 이종 디바이스 버퍼 인계를 조율합니다.

| 백엔드 | 지원 하드웨어 | 서빙 런타임 핵심 기능 |
| :--- | :--- | :--- |
| **병렬 CPU** | x86_64 (AVX2+FMA/AVX-512), ARM64 (NEON) | 무-OpenMP `CpuWorkStealingPool`, BLIS GEMM, 인플레이스 GGUF `Q4_0`/`Q4_K`/`Q8_0` GEMV, NUMA 고정 슬랩. |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell `SM100`/`SM120`) | FA1–FA4(`wgmma`/`tcgen05`), FP8/NVFP4 텐서 코어, `DecodeGraphBucketRunner` 전용 풀 CUDA Graph, `CudaVmmService`, `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | 동적 `libamdhip64` + `libhiprtc` JIT(`HiprtcCompiler`), 네이티브 `F8E4M3FNUZ`/`F8E5M2FNUZ` FP8 지원. |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | 4계층 UMA 제로카피 호스트/GPU 버퍼, 3계층 AOT Metallib 캐시, `MTLSharedEvent`. |
| **Vulkan 1.3** | 데스크톱, Android, 임베디드 GPU | 게임 엔진 및 모바일용 SPIR-V 컴퓨트 셰이더, `VkFence` 및 Timeline Semaphore. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | 직접 OpenXLA PJRT C API (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **엣지 NPU 및 OOT** | 커스텀 NPU 및 뉴로모픽 가속기 | SynOP 코어 수정 없이 확장 가능한 개방형 `HalDeviceRegistry`(`DeviceKind::OOT_BASE`). |
:::

:::details 서빙 기능: 투기적 디코딩, SGMV Multi-LoRA 및 KV 캐시 용량 산정
### 내장 투기적 전략 8종 (`SpecDraftStrategy`)

| 전략 | 추가 파라미터 / 메모리 | 별도 드래프트 체크포인트 | 최적 워크로드 및 배치 구간 |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | 초경량 게이트 RNN 드래프터 (`DSparkConfidenceDrafter`) | 필요 | 대화형 챗(`batch 1–16`); `HardwareAwareConfidenceScheduler`가 루프라인과 신뢰도 기반으로 $K$를 자동 조절. |
| **`DFlashBlockDiffusion`** | 경량 비인과 블록 헤드 (`DFlashBlockDiffusionDrafter`) | 필요 | 병렬 드래프트 8–16토큰으로 대형 타깃 가중치 비용을 상쇄하는 추론 / 장문 CoT. |
| **`MtpChain`** | 네이티브 MTP 헤드 (`MtpModuleChain` / `MtpDepthHead`) | 불필요 | 기본 가중치에 MTP 헤드가 포함된 모델(DeepSeek-V3 / Raon)의 무설정 가속. |
| **`TiDarSelfDraft`** | 추가 파라미터 0 | 불필요 | 단일 패스로 이전 토큰 검증과 다음 블록 드래프팅을 동시에 수행하는 하이브리드 AR/확산(`TiDARRecipe`). |
| **`DraftModel`** | 소형 동반 모델 (예: 70B 대비 1B) | 필요 (동일 토크나이저) | 동일 계열 소형 모델을 쓰는 전통적 투기적 디코딩. |
| **`EagleTree` / `MedusaHeads`** | 피처 레벨 트리 / 멀티 헤드 (`SpecTreeCandidate`) | 필요 | 트리 구조 검증이 유리한 저온도 코딩/수학 태스크. |
| **`PromptNgram`** | 추가 파라미터 0 | 불필요 | 프롬프트 구간을 재사용하는 코드 편집, RAG 요약, 문서 재작성. |

### SGMV Multi-LoRA 실행

`MultiLoraBatchDispatcher`는 연속 배치 내 모든 테넌트에 걸쳐 불변 기본 GEMM을 1회만 실행한 뒤 각 `SgmvSegmentEntry`(48B GPU POD) 저랭크 델타를 인플레이스로 중첩합니다.

$$
\Delta W \cdot x = \frac{\alpha}{r}\, B(A \cdot x)
$$

### KV 캐시 메모리 계산: MHA vs GQA-8 vs 흡수형 MLA

기준 사양: 64레이어 모델, `hidden_size = 5120`, `head_dim = 128`, `BF16` KV(원소당 2B), 32,768토큰 컨텍스트:

| 어텐션 아키텍처 | 서빙 커널 (`synop-compute`) | 레이어당 토큰별 KV 바이트 | 총 KV RAM (32k 1시퀀스) | 48 GB 내 동시 32k 시퀀스 |
| :--- | :--- | :--- | :---: | :---: |
| **표준 MHA** (KV 헤드 40개) | `paged_attention_splitk` | $2 \times 40 \times 128 \times 2\text{B} = 20{,}480\text{ B}$ | **42.9 GB** | 1 시퀀스 |
| **GQA-8** (KV 헤드 8개, 예: Llama-3) | `paged_attention_splitk` | $2 \times 8 \times 128 \times 2\text{B} = 4{,}096\text{ B}$ | **8.59 GB** | 5 시퀀스 |
| **GQA-8 + `TurboQuant4Bit`** (3b MSE + 1b QJL / V 4b) | `KvBlockQuantDesc::turboquant_4bit` | $8 \times (72 + 68)\text{ B} = 1{,}120\text{ B}$ | **2.35 GB** | **20 시퀀스** (BF16 대비 3.66배) |
| **GQA-8 + `TurboQuant3Bit`** (2b MSE + 1b QJL / V 3b) | `KvBlockQuantDesc::turboquant_3bit` | $8 \times (56 + 52)\text{ B} = 864\text{ B}$ | **1.81 GB** | **26 시퀀스** (BF16 대비 4.74배) |
| **흡수형 MLA** ($d_c = 512$, $d_{\text{rope}} = 64$) | `absorbed_mla_paged_attention` | $(512 + 64) \times 2\text{B} = 1{,}152\text{ B}$ | **2.42 GB** | **19 시퀀스** (GQA 대비 3.6배) |
| **흡수형 MLA + FP8 KV** (원소당 1B) | `absorbed_mla_paged_attention` | $(512 + 64) \times 1\text{B} = 576\text{ B}$ | **1.21 GB** | **39 시퀀스** |

초장문 희소 컨텍스트(`MSA-2`)에서는 `OffloadedSparseKvPrefetcher`가 `LookaheadPrefetchTicket`을 통해 콜드 호스트 페이지(`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`)를 비동기로 스테이징합니다.

### 단계별 KV 풀 용량 산정 공식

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

*계산 예시 (RTX 6000 Ada 48 GB, 8B BF16 GQA-8, $L = 32$, $H_{\text{kv}} = 8$, $D_{\text{head}} = 128$, $P = 16$, BF16 KV)*:
- 가중치 `16 GB` + 여유분 `4 GB`를 제외하면 KV 예산은 `28 GB`입니다.
- $\text{Block\_Bytes}_{\text{GQA}} = 2 \times 32 \times 16 \times 8 \times 128 \times 2\text{B} = 2{,}097{,}152\text{ B}$ (**페이지당 2 MiB**).
- `total_blocks` $= 28\text{ GiB} / 2\text{ MiB} = 14{,}336$페이지 → **동시 229,376 KV 토큰**(4k 사용자 56명 동시 처리, FP8 KV 적용 시 110명 이상). `PrefixRadixCache`의 `max_cached_pages`는 `total_blocks`의 25–50%로 설정하고 `ServingEngine::slo_snapshot()["kv_used_pages"]`와 `PrefixCacheMetrics`를 모니터링합니다.
:::

:::details 진단, 프로덕션 튜닝 및 문제 해결 체크리스트
### 프로덕션 설정 튜닝

| 파라미터 | 권장 시작값 | 튜닝 트레이드오프 |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (디코딩 중심) / `32` (장문 프리필) | 페이지가 작을수록 끝단 낭비가 줄고 프리픽스 히트율이 오르며, 클수록 `paged_attention_splitk` 병합 효율이 좋아짐. |
| **KV 정밀도 (`KvBlockQuantDesc`)** | `BF16` 기본 → 32k 이상에서 `FP8` (`E4M3FN`) | KV VRAM을 절반으로 줄여 동시성을 2배로 높임; 장문 검색(needle-in-a-haystack) 퍼플렉시티 선검증 필요. |
| **청크 프리필 (`TokenBudgetPlanner`)** | `1024–2048` 토큰/스텝 (대화형) / `4096+` (배치) | 예산이 작을수록 긴 프롬프트 중 p99 TPOT가 안정되고, 클수록 프리필 TFLOPS가 상승. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `PagedKvPool` 블록의 `25–50%` | Priority-8 축출이 선점 전에 유휴 프리픽스 페이지를 회수하므로 공격적 설정이 안전함. |
| **투기적 선행 길이 (`max_draft_tokens`)** | `4–6` (`MtpChain`/`DSparkConfidence`) / `8–16` (`DFlashBlockDiffusion`) | 소배치(1–8)에서 확대하고, 배치 32 이상에서는 `HardwareAwareConfidenceScheduler`로 자동 게이팅. |
| **CUDA Graph 버킷 (`DecodeGraphBucketRunner`)** | 2의 거듭제곱 (`1, 2, 4, 8, 16, 32, 64`) | 전용 풀 가상주소를 제한하면서 소배치 디코딩의 CPU 런치 오버헤드 제거. |

### 주요 서빙 문제 해결 플레이북

| 증상 | 추정 근본 원인 | `synop-serve` 구체 조치 |
| :--- | :--- | :--- |
| **KV 풀 OOM / 선점 급증** | `PagedKvPool` 과소 설정 또는 중단된 스트림의 `PageLeaseGuard` 누수. | KV를 `FP8`(또는 MLA `absorbed_mla_paged_attention`)로 전환, `TenantSlaPolicy`의 `max_kv_pages` 상한 설정, 드롭 후 `KvCacheManager::used_pages`가 0으로 복귀하는지 확인. |
| **프리필 꼬리 지연 (p99 TTFT 급등)** | 미청킹 장문 프롬프트가 디코딩을 차단하거나 프리픽스 미스 발생. | 청크 프리필(`TokenBudgetPlanner` `1024–2048`) 활성화, `PrefixCacheMetrics` 점검, 정적 시스템 프롬프트를 `page_size_tokens` 경계에 정렬. |
| **LoRA 랭크 / 어댑터 슬롯 불일치** | 미등록 `adapter_slot_id` 또는 랭크 $r$이 디스패처 세그먼트 버퍼 초과. | `MultiLoraBatchDispatcher` 활성 슬롯 점검, `AdapterId::as_overlay_tag()`와 로드된 `AdapterLayerWeights` 일치 확인, `max_active_adapters_per_batch` 상향. |
| **낮은 투기적 수락률 (< 40%)** | 드래프트/타깃 도메인 괴리, 고온도($T > 1.0$), 대배치 포화. | `HardwareAwareConfidenceScheduler`(`DSparkConfidence`) 활성화, 분포 일치 `MtpChain`/`DFlashBlockDiffusion` 전환, 배치 32 이상에서 투기 비활성화. |
| **프리픽스 캐시 스래싱 (히트율 0%)** | 토큰 0 위치의 동적 타임스탬프/UUID 또는 `ModalityHash`/`adapter_slot_id` 불일치. | 동적 메타데이터를 프롬프트 **끝**으로 이동해 정적 지시문을 프리픽스 정렬하고 `modality_hash` 입력 결정론 확인. |
| **장애 후 분리 풀 멈춤** | 프리필/디코딩 피어 연결 끊김 후 원격 KV 대여 미회수. | 전송 헬스 모니터를 `DisaggregatedKvTransferPort::handle_peer_abort`에 연결해 `PeerAbortReport`를 확인하고 고아 `InFlightKvTransfer` 페이지 회수. |

### 빠른 검증 체크리스트 (Layer 4–5)

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```
:::

---

**다음 단계**: C99/C++20, C#/.NET/Unity, TypeScript, Java/Kotlin, Android/iOS 서빙 바인딩은 [08 — 다중 언어 상호운용 및 게임/모바일 엔진](08-polyglot-interop-and-engines.md)을 참조합니다. 학습된 가중치를 `ServingEngine`에 핫스왑하는 RL 사후 학습 파이프라인은 [05 — 범용 RL 및 사후 학습](05-universal-rl-and-post-training.md)에서 다룹니다.
