# 추측 디코딩(DFlash / DSpark / MTP) 구성

작은 드래프터(drafter)가 후보 토큰 여러 개를 먼저 빠르게 제안하고, 큰 타깃 모델이 **단 한 번의 병렬 순전파**로 그 후보들을 일괄 검증해 **출력 분포는 정확히 보존하면서 토큰당 생성 지연(TPOT)만 줄이는** 레시피입니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **추측 디코딩(Speculative Decoding)** | 메모리 대역폭이 병목인 자기회귀 디코딩에서, 작은 모델로 $K$개 토큰을 미리 뽑아 큰 모델에 한꺼번에 검증시키는 기법입니다. 검증 기준(거절 샘플링)을 지키면 큰 모델 단독 생성과 수학적으로 동일한 분포를 얻습니다. |
| **수락률(Acceptance Rate)** | 드래프터가 제안한 $K$개 후보 중 타깃 모델이 채택한 비율입니다. 수락률이 높을수록 1회 타깃 순전파당 전진하는 토큰 수가 늘어납니다. |
| **MTP (Multi-Token Prediction)** | 타깃 모델의 은닉 상태에 얇은 예측 헤드를 여러 개 달아 다음 $t+1, t+2, \dots, t+K$ 토큰을 직접 제안하는 방식입니다. |
| **블록 디퓨전 드래프터 (DFlash)** | 토큰을 하나씩 순차 제안하는 대신, 블록 단위 디퓨전 스텝으로 여러 후보 토큰을 병렬 생성하는 드래프터입니다. |
| **신뢰도 적응형 드래프터 (DSpark)** | 드래프터의 토큰별 신뢰도(confidence)를 보고 초안 길이 $K$를 동적으로 늘리거나 조기 중단해 헛검증 비용을 줄입니다. |
| **KV 롤백(`KvRewindReceipt`)** | 후보 토큰 중 중간 위치에서 거절이 발생했을 때, 거절된 토큰 이후의 KV 캐시(및 SSM 순환 상태)를 안전하게 되돌리는 영수증입니다. |

---

## 2. SynOP 구성 요소와 동작 흐름

```text
[현재 컨텍스트 + KV 캐시]
        │
        ▼
드래프터 선택 (synop.nn)
  ├── nn.MtpModuleChain              (멀티-토큰 예측 헤드 체인)
  ├── nn.DFlashBlockDiffusionDrafter (블록 디퓨전 병렬 초안)
  └── nn.DSparkConfidenceDrafter     (신뢰도 기반 적응형 초안)
        │  후보 토큰 K개 제안
        ▼
serve.SpeculativeDecodeCoordinator / serve.FrontierSpeculativeBridge
        │  타깃 모델 1회 병렬 검증 + 거절 위치 계산
        ▼
수락 토큰 확정 + KvRewindReceipt 기반 KV/상태 롤백
```

| 클래스 | 계층 | 적합한 상황 |
| :--- | :--- | :--- |
| `nn.MtpModuleChain` | `synop.nn` | 타깃 모델 자체가 MTP 헤드를 함께 학습한 경우(외부 드래프터 메모리 부담 최소화) |
| `nn.DFlashBlockDiffusionDrafter` | `synop.nn` | 긴 초안 길이($K \ge 8$)를 한 번에 병렬 제안해야 할 때 |
| `nn.DSparkConfidenceDrafter` | `synop.nn` | 프롬프트 난이도(코드 vs 자유 작문)에 따라 초안 길이를 자동 조절하고 싶을 때 |
| `serve.SpeculativeDecodeCoordinator` | `synop.serve` | 제안–검증–롤백 루프와 수락 통계 관리 |
| `serve.FrontierSpeculativeBridge` | `synop.serve` | KV 캐시 페이지와 드래프터 상태를 묶어 되감기(`KvRewindReceipt`) 처리 |

---

## 3. 실전 코드 예제

```python
from synop import nn, serve

# 1. MTP 헤드 체인 또는 DSpark 신뢰도 드래프터를 구성합니다.
#    (실제 모델 은닉 차원·어휘 크기에 맞춰 초기화합니다.)
mtp_chain = nn.MtpModuleChain(hidden_dim=128, vocab_size=1024, num_heads=4, seed=7)

# 2. 서빙 계층의 추측 디코딩 코디네이터를 준비합니다.
coordinator = serve.SpeculativeDecodeCoordinator(max_draft_tokens=4)

print("drafter:", type(mtp_chain).__name__)
print("coordinator:", type(coordinator).__name__)
```

### 단계별 통합 절차

1. **드래프터 선택**: 별도 소형 모델 없이 가볍게 시작하려면 `nn.MtpModuleChain`을, 프롬프트별 난이도 편차가 크다면 `nn.DSparkConfidenceDrafter`를 선택합니다.
2. **코디네이터 연결**: `serve.SpeculativeDecodeCoordinator`에 최대 초안 길이(`max_draft_tokens`)를 설정하고, 타깃 모델의 로짓 검증 함수와 연결합니다.
3. **롤백 영수증 반영**: 거절된 토큰이 생기면 `FrontierSpeculativeBridge`가 반환하는 `KvRewindReceipt`의 위치로 KV 캐시 길이를 되돌립니다.
4. **지연 측정**: `LockFreeHdrHistogram`으로 추측 디코딩 ON/OFF 상태의 TPOT(ms/token)와 TTFT(첫 토큰 지연)를 나란히 비교합니다.

---

## 4. 자주 만나는 함정과 체크리스트

- **수락률이 낮을 때의 역효과**: 드래프터와 타깃 모델의 도메인이 어긋나 수락률이 떨어지면, 드래프터 실행 비용 + 긴 시퀀스 검증 비용 때문에 오히려 일반 디코딩보다 느려집니다. 반드시 `DSparkConfidenceDrafter`처럼 신뢰도 임계값으로 조기 중단하거나, `LockFreeHdrHistogram` 지표로 A/B 검증합니다.
- **하이브리드(Attention + SSM) 모델의 상태 되감기**: Mamba/SSM 계층이 섞인 모델은 KV 캐시만 되돌리면 순환 상태(recurrent state)가 어긋납니다. 검증 전 스냅샷을 저장해 KV와 SSM 상태를 함께 복원해야 합니다.
- **배치 크기가 매우 클 때**: 추측 디코딩은 메모리 대역폭 병목(소배치)에서 가장 큰 이득을 냅니다. 연산 병목(대배치) 구간에서는 초안 길이 $K$를 줄이거나 자동으로 비활성화하는 스케줄링이 안전합니다.
- **TurboQuant KV 압축과 병행**: 긴 문맥에서 KV 메모리 자체를 줄여야 한다면, [TurboQuant KV 캐시 압축 레시피](llm-turboquant-kv-compression.html)와 함께 구성해 메모리 대역폭 절감 효과를 극대화할 수 있습니다.

---

## 관련 문서

- [추측 디코딩 내부 구조](../../concepts/speculative-decoding-internals.html)
- [LLM 추론: Paged KV 캐시 서빙](llm-inference-paged-kv.html)
- [TurboQuant KV 캐시 압축 레시피](llm-turboquant-kv-compression.html)
- [프로파일링과 벤치마킹](../../operations/profiling-and-benchmarking.html)
