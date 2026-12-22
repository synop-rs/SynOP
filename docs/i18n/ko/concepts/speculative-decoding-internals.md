# 추측 디코딩 내부 원리

:::tldr
- **해결하는 문제** | 자기회귀(autoregressive) LLM 디코딩은 토큰 1개마다 전체 가중치를 다시 읽어야 해 메모리 대역폭에 갇힙니다.
- **동작 경로** | 초안 제안기(`MtpModuleChain` · `DFlashBlockDiffusionDrafter` · `DSparkConfidenceDrafter`) + 검증 스케줄러(`StaticVerificationScheduler` · `HardwareAwareConfidenceScheduler`) + `SpeculativeDecodeCoordinator`
- **핵심 보증** | 초안 토큰을 병렬로 검증하되 최종 분포는 대상(target) 모델과 일치시켜 출력 품질 손실 없이 토큰당 가중치 읽기 횟수를 줄입니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **초안(Draft)과 검증(Verify)**: 가벼운 초안 모델이 다음 `K`개 토큰을 먼저 제안하면, 큰 대상 모델이 한 번의 순전파로 `K`개 토큰을 동시에 채점·검증합니다.
- **수락률 (Acceptance Rate)**: 초안이 제안한 토큰 중 대상 모델이 그대로 채택한 비율입니다. 수락률이 높고 초안 비용이 작을수록 속도 이득이 커집니다.
- **MTP (Multi-Token Prediction)**: 모델의 백본 은닉 상태 뒤에 여러 개의 깊이별 예측 헤드(`MtpDepthHead`, `MtpModuleChain`)를 붙여 한 번에 여러 미래 토큰을 제안하는 방식입니다.
- **블록 디퓨전 드래프터 (`DFlashBlockDiffusionDrafter`)**: 여러 미래 토큰을 한꺼번에 병렬 생성하는 블록 단위 초안기입니다.
- **신뢰도 기반 드래프터 (`DSparkConfidenceDrafter`)**: 초안 토큰의 신뢰도 점수를 함께 추정해, 검증 깊이를 상황에 따라 조절합니다.

---

## 2. SynOP 추측 디코딩 컴포넌트

| 계층 | 구성체 | 역할 |
| :--- | :--- | :--- |
| 모델 블록 (`synop-nn/src/speculative_draft.rs`) | `DrafterKind`, `DraftContext`, `DraftProposal` | 초안기 공통 인터페이스와 제안 결과 표현 |
| 모델 블록 | `MtpDepthHead`, `MtpModuleChain` | 다중 토큰 예측 헤드 체인 |
| 모델 블록 | `DFlashBlockDiffusionDrafter` | 블록 병렬 디퓨전 초안 생성 |
| 모델 블록 | `DSparkConfidenceDrafter` | 신뢰도 점수 동반 초안 생성 |
| 검증 스케줄러 (`synop-nn`) | `StaticVerificationScheduler`, `HardwareAwareConfidenceScheduler` | 고정 길이 vs 하드웨어·신뢰도 기반 동적 검증 깊이 결정 |
| 서빙 조율 (`synop-serve/src/exec/spec_and_lora.rs`) | `SpecDraftStrategy`, `SpecTreeCandidate`, `SpecVerifyOutcome`, `SpeculativeDecodeCoordinator` | 트리 후보 관리, 검증 결과 집계, KV 롤백/수락 반영 |

```mermaid
flowchart LR
    CTX["DraftContext<br/>(현재 KV · 은닉 상태)"] --> DRAFT["초안 제안<br/>(MTP / DFlash / DSpark)"]
    DRAFT --> SCHED["검증 깊이 결정<br/>(Static / HardwareAwareConfidence)"]
    SCHED --> VER["대상 모델 1회 병렬 검증<br/>(SpeculativeDecodeCoordinator)"]
    VER --> OUT["SpecVerifyOutcome<br/>수락 토큰 확정 + 미수락 KV 롤백"]
```

---

## 3. 성능이 잘 나오는 조건과 주의점

1. **초안 지연시간 < 대상 모델 검증 여유분**: 수락률이 높아도 초안 생성 자체가 무거우면 순이익이 사라집니다.
2. **하드웨어·배치 크기 민감도**: 매우 큰 배치에서는 GPU 연산기가 이미 포화되어 검증 병렬화 이득이 줄어듭니다. `HardwareAwareConfidenceScheduler`로 신뢰도가 낮은 구간에서 불필요한 후보 검증을 줄입니다.
3. **측정 기준**: 첫 요청의 JIT 워밍업을 제외하고 `LockFreeHdrHistogram`으로 `p50`/`p95`/`p99` 토큰당 지연시간(TPOT)과 평균 수락 길이를 함께 비교합니다.

---

## 관련 문서

- [추측 디코딩 구성](../tutorials/recipes/llm-speculative-decoding.html)
- [프로파일링 · 벤치마킹 가이드](../operations/profiling-and-benchmarking.html)
