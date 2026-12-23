# LoRA 어댑터 및 다중 테넌트 서빙

기본 모델 가중치는 GPU·CPU 메모리에 **딱 한 번만** 올려 두고, 요청마다 서로 다른 고객·도메인용 LoRA 어댑터를 동적으로 결합해 서빙하는 레시피입니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **LoRA (Low-Rank Adaptation)** | 수십억 개의 기본 가중치 $W$는 그대로 두고, 작은 저랭크 행렬 $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$ ($r \ll \min(d,k)$)만 추가해 $\Delta W = \frac{\alpha}{r} B A$로 미세조정하는 기법입니다. |
| **다중 테넌트(Multi-Tenant) 서빙** | 한 번의 추론 배치 안에 A 고객의 어댑터 요청, B 고객의 어댑터 요청, 기본 모델(어댑터 없음) 요청이 동시에 섞여 들어오는 서빙 패턴입니다. |
| **SGMV (Segmented Gather Matrix-Vector)** | 배치 안의 요청을 어댑터 ID별로 구간(segment) 분할해, 각 구간에 맞는 $(A, B)$ 보정량만 한 번의 커널/디스패치로 계산하는 방식입니다. |
| **가중치 핫스왑(Weight Hot-Swap)** | RL 후학습이나 온라인 파인튜닝이 끝났을 때, 서빙 프로세스를 재시작하지 않고 다음 요청부터 새 세대 가중치로 원자적으로 전환하는 기능입니다. |

---

## 2. SynOP 구성 요소와 동작 흐름

```text
[클라이언트 요청 배치: req_0(adapter=A), req_1(adapter=B), req_2(base)]
        │
        ▼
serve.MultiLoraBatchDispatcher   ← 배치 내 어댑터 ID별 SGMV 세그먼트 구성
        │
        ├──▶ 기본 가중치 1회 GEMM (WeightBank — 읽기 전용 공유)
        │
        └──▶ 어댑터별 저랭크 보정 (AdapterBank — A, B 슬롯 조회 및 가산)
        │
        ▼
serve.WeightHotSwapCoordinator   ← 세대 번호(generation) 원자적 교체
```

| 모듈 / 클래스 | 역할 |
| :--- | :--- |
| `synop_model::AdapterBank` | 기본 가중치를 복제하지 않고 다수의 LoRA/DoRA 어댑터 슬롯과 랭크·스케일($\alpha/r$)을 관리합니다. |
| `serve.MultiLoraBatchDispatcher` | 서로 다른 어댑터 ID가 섞인 배치를 SGMV 세그먼트 단위로 묶어, 기본 GEMM 1회 + 어댑터 보정으로 처리합니다. |
| `serve.WeightHotSwapCoordinator` | 진행 중인 요청은 이전 세대로 마무리하고, 새 요청부터 다음 세대 어댑터·가중치를 참조하도록 안전하게 전환합니다. |

---

## 3. 실전 코드 예제

### 기본 모델 + 다중 어댑터 배치 처리 (Python)

```python
import synop
from synop import nn, serve

# 1. 기본 모델의 선형 계층(공유 가중치)을 준비합니다.
base_proj = nn.Linear(64, 64, bias=False, seed=7)

# 2. 다중 어댑터 디스패처를 구성합니다.
#    같은 배치 안에 adapter_id=0, 1, None(기본 모델)이 함께 들어와도 한 번에 처리합니다.
dispatcher = serve.MultiLoraBatchDispatcher(max_adapters=16)

# 3. 입력 활성화 배치 [batch=3, hidden=64]
x = synop.Tensor.from_list([0.05] * (3 * 64), [3, 64])
base_out = base_proj(x)

print("base_out shape:", base_out.shape, "dtype:", base_out.dtype)
print("dispatcher ready:", type(dispatcher).__name__)
```

### 온라인 가중치 핫스왑 흐름

1. **기본 가중치 고정**: `WeightBank`에 기본 모델 파라미터를 읽기 전용으로 올립니다.
2. **어댑터 등록**: 테넌트별 `(A, B, rank, alpha)`를 `AdapterBank`에 등록하고 고유 `adapter_id`를 발급합니다.
3. **세그먼트 실행**: 요청 배치의 `adapter_id` 목록을 `MultiLoraBatchDispatcher`에 전달하면, 어댑터가 없는 요청은 보정 연산을 건너뛰고 어댑터가 지정된 구간만 저랭크 보정을 합산합니다.
4. **무중단 세대 전환**: RL 트레이너나 파인튜닝 잡이 새 어댑터 가중치를 `safetensors`로 저장하면, `WeightHotSwapCoordinator`로 새 세대를 등록해 진행 중 요청의 일관성을 깨뜨리지 않고 교체합니다.

---

## 4. 자주 만나는 함정과 체크리스트

- **랭크(rank) 불일치**: 서로 다른 랭크($r=8$, $r=16$, $r=32$)를 가진 어댑터를 한 배치에 섞을 때는 최대 랭크 패딩 비용을 고려해, 운영 프로파일을 2~3개 표준 랭크로 통일하는 편이 지연 예측에 유리합니다.
- **비유한 어댑터 가중치 차단**: 외부에서 업로드된 테넌트 LoRA 파일은 등록 직전 `io.load_safetensors`와 유한성 검증을 통과시켜 `NaN`/`Inf`가 서빙 배치 전체를 오염시키지 않도록 막아야 합니다.
- **KV 캐시와 어댑터 혼용 주의**: 프리픽스 캐시(Radix KV Cache)를 함께 쓸 때는 캐시 키에 반드시 `adapter_id`와 세대 번호를 포함해야 다른 테넌트의 KV가 잘못 재사용되지 않습니다.
- **지연 모니터링**: 어댑터 수가 늘어날수록 `MultiLoraBatchDispatcher`의 세그먼트 오버헤드가 커질 수 있으므로, 기본 모델 단독 요청과 다중 어댑터 배치의 p99 지연을 분리해 추적합니다.

---

## 관련 문서

- [LoRA 및 어댑터 합성 구조](../../concepts/lora-and-adapter-composition.html)
- [PagedAttention KV 캐시와 Radix 프리픽스 캐시](../../concepts/paged-kv-and-radix-prefix-cache.html)
- [LLM 추론: Paged KV 캐시 서빙 레시피](llm-inference-paged-kv.html)
- [Safetensors · GGUF 저장과 불러오기](../basics/07-save-load-safetensors-gguf.html)
