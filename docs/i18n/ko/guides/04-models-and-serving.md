# 04 — 모델 및 고처리량 서빙 (`synop-model` & `synop-serve`)

Layer 4와 Layer 5는 내장 모델 레지스트리, 제로 카피 런타임 상태 관리, 다국어 토크나이징, 그리고 **6가지 추론 패러다임**에 걸친 프로덕션급 서빙 파이프라인을 제공합니다.

---

## 1. Layer 4 — 내장 모델 아키텍처 카탈로그 (`synop-model`)

`synop-model`은 텍스트, 비전, 오디오, 비디오, 3D, 멀티모달, 상태 공간(SSM), 스파이킹 아키텍처를 아우르는 **31종 이상의 내장 모델 레시피**를 제공하며, Copy-on-Write(`CoW`) 런타임 상태 컨테이너 및 Blake2b 파라미터 무결성 해싱을 함께 지원합니다.

### 지원 모델 패밀리

| 모달리티 / 패러다임 | 내장 모델 패밀리 |
| :--- | :--- |
| **자기회귀 LLM** | Llama (1/2/3/4), Qwen (2/2.5/3), Mistral, Gemma (1/2/3), DeepSeek (V2/V3 MLA + MoE), Mixtral, GPT-2, GPT-NeoX, Phi |
| **선형 / 하이브리드 / SSM** | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet, Hybrid Transformer-SSM, TTT-Linear, H-Net |
| **비전 및 멀티모달** | ViT, DINOv2, SigLIP, CLIP, ConvNeXt, Vision-Language (`VLM`), Deformable DETR |
| **디퓨전 및 플로 매칭** | DiT, Flux, SD3 / Rectified Flow, Video DiT, Discrete Block Diffusion |
| **오디오 및 음성** | Whisper, Conformer-RNNT, Speech Codec-LM (Multi-Codebook RVQ/FSQ) |
| **3D / 과학 / SNN** | Instant-NGP NeRF, 3DGS, FNO-2D, Equivariant GNN, Spikformer / AELIF SNN |

### 토크나이저 및 가중치 (`synop-model` + `synop-io`)
- **네이티브 Rust 토크나이저**: 특수 토큰 및 챗 템플릿을 지원하는 제로 의존성 BPE(바이트 레벨 / TikToken / HuggingFace `tokenizer.json`), WordPiece, Unigram/SentencePiece 토크나이저를 내장합니다.
- **제로 피클 가중치 로딩**: 형상(shape), dtype, 유한성 검증 및 LoRA 어댑터 핫 어태치먼트(`adapter.rs`)를 포함하여 **Safetensors** 및 **GGUF v3**(`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`, `FP8`)에서 메모리 매핑으로 직접 로드합니다.
- **CoW 런타임 상태**: O(1) `Arc` copy-on-write 핸들을 통해 KV-캐시, 순환 SSM 상태, 어댑터 오버레이를 복제할 수 있습니다.

---

## 2. Layer 5 — 프로덕션 서빙 엔진 (`synop-serve`)

`synop-serve`는 외부 C++ 의존성 없이 저지연·고처리량 서빙을 구현하도록 설계된 임베딩 가능한 순수 Rust 추론 런타임입니다.

### 핵심 서빙 서브시스템

```mermaid
flowchart LR
    REQ["수신 요청<br/>(텍스트 / 이미지 / 비디오 / 오디오)"] --> SCH["Continuous Batching<br/>스케줄러"]
    SCH --> RAD["Prefix Radix Cache<br/>(공유 프롬프트 KV)"]
    SCH --> PKV["Paged KV 블록 할당기<br/>(단편화 제로)"]
    SCH --> LORA["Multi-LoRA 라우터<br/>(요청별 어댑터)"]
    RAD & PKV & LORA --> EXEC["실행 엔진<br/>(Prefill / Decode / 분리 실행)"]
    EXEC --> SPEC["추측 검증기<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["스트리밍 출력 + 텔레메트리"]
```

- **Continuous Batching 스케줄러**: 선점(preemption), 청크 프리필(chunked prefill), 우선순위 큐 및 지연 시간 SLA 추적을 지원하는 토큰 단위 이터레이션 스케줄링을 수행합니다.
- **Paged KV 캐시**: 시퀀스별 블록 테이블을 통해 고정 크기 물리 KV 블록을 매핑하여(`paged_attention_splitk` 및 `absorbed_mla_paged_attention`), 외부 메모리 단편화를 제거합니다.
- **Prefix Radix 캐시**: 시스템 프롬프트, 퓨샷(few-shot) 템플릿, 트리 오브 소트(Tree-of-Thought) 롤아웃 간의 접두사를 자동으로 공유하여 중복 프리필 연산을 제거합니다.
- **Multi-LoRA 핫 스와핑**: 단일 연속 배치 내에서 여러 파인튜닝된 LoRA 어댑터를 동시에 서빙합니다.
- **추측 및 블록 디퓨전 드래프팅**:
  - `DSparkConfidenceDrafter` (신뢰도 게이팅 기반 추측 드래프팅)
  - `DFlashBlockDiffusionDrafter` (병렬 블록 디퓨전 드래프팅)
  - `MtpModuleChain` (다중 토큰 예측 헤드)
  정확한 기각 샘플링(rejection sampling)을 적용하여 출력 분포가 타깃 모델과 수학적으로 완전히 동일하게 유지됩니다.

### 6가지 서빙 패러다임

1. **자기회귀 토큰 스트리밍** (Paged KV + 추측 디코딩을 적용한 LLM 및 VLM)
2. **반복 디노이징 / 플로 샘플링** (이미지/비디오 DiT, Flux, Rectified Flow, DMD2/sCM 소수 스텝 생성기)
3. **인코더-디코더 / 오디오 스트리밍** (Whisper, Conformer-RNNT, Multi-Codebook Audio-LM)
4. **임베딩 및 리랭킹 배치** (고처리량 양방향 인코더)
5. **분리형 프리필 / 디코드(Disaggregated Prefill / Decode)** (KV 전송으로 연결된 독립 프리필 및 디코드 풀)
6. **엣지 / 임베디드 단일 바이너리 서빙** (CPU, Metal UMA, Android JNI, iOS, Unity, Unreal Engine 5 환경에서의 GGUF `Q4_0`/`Q4_K` 양자화 서빙)

---

## 3. 빠른 예제 (Python)

```python
import synop.serve as ss

# Configure continuous batching + paged KV serving engine
cfg = ss.EngineConfig(max_batch_size=32, max_seq_len=4096, kv_block_size=16)
print(cfg)
```

C99/C++20, C#, TypeScript, Java용 전체 서빙 API는 [08 — 다중 언어 네이티브 상호운용 및 게임/모바일 엔진](08-polyglot-interop-and-engines.md)을 참고하시기 바랍니다.
