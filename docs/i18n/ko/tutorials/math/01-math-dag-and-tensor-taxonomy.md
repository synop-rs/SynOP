# 01. 수학 단방향 DAG와 Tensor 분류 체계

인공신경망을 수학적으로 통제할 때 가장 먼저 생기는 문제는 **서로 다른 수학 영역(대수·기하·해석)과 서로 다른 텐서 표현(밀집·희소·사용자 정의)이 뒤섞여 연산 충돌이나 순환 의존성이 발생하는 것**입니다. 이 장에서는 SynOP이 이를 어떻게 단방향 DAG와 `Tensor` / `TensorType` 체계로 정리했는지 다룹니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **단방향 DAG (Directed Acyclic Graph)** | 하위 수학 계층이 상위 계층을 참조하지 못하도록 의존 방향을 한쪽으로 고정한 설계입니다. 대수 연산이 해석학 엔진에 역의존하지 않으므로 모듈 간 충돌이 원천 차단됩니다. |
| **`Tensor` (최상위 추상화)** | 밀집(`Dense`), 희소(`Sparse`), 사용자 확장(`Custom`) 표현을 하나의 추상화 아래 묶어, 서로 다른 표현 간 연산 충돌을 조기에 탐지·제어하는 공통 경계입니다. |
| **`TensorType`** | 어떤 텐서가 밀집 배열인지, CSR/COO/CSC/BSR 희소 행렬인지, 또는 사용자가 `TensorDescriptor`로 등록한 커스텀 타입인지 나타내는 분류 태그입니다. |
| **연산 3계층 (`compute` → `nn.functional` → `nn.Module`)** | `compute`는 순수 원자 연산, `nn.functional`은 `compute`를 승계해 `AnalysisEngine`과 연동하는 실행 함수, `nn.Module`은 파라미터와 수학 공간(`SpaceSpec`)을 소유하는 최상위 계층입니다. |

---

## 2. SynOP 수학 5계층 단방향 DAG

```text
Layer 0: Tensor (TensorType: Dense | Sparse | Custom) + compute (원자 연산)
             │
             ▼
Layer 1: algebra    (PrimeField, ModRing, SO3, SE3, MorphismSpec, AlgebraEngine)
             │
             ▼
Layer 2: geometry   (MetricTensor, wedge_product, Christoffel, Ricci/Scalar 곡률, Manifold)
             │
             ▼
Layer 3: analysis   (Domain, Norm/Distance, AnalysisEngine: 미분·적분·ODE·라플라시안·구근)
             │
             ▼
Layer 4: nn & controller (nn.Module, Parameter.space: SpaceSpec, TensorController)
```

이 순서 덕분에:
- **Layer 1(`algebra`)**은 미분이나 좌표계 없이도 군·환·체와 사상 합성을 사전 검증·접기(folding)합니다.
- **Layer 2(`geometry`)**는 계량 텐서($g_{ij}$)와 다양체(`Manifold`) 위에서 곡률과 접공간 투영을 정의합니다.
- **Layer 3(`analysis`)**은 미분(VJP/JVP/고계도함수)뿐 아니라 정적분·몬테카를로 적분·ODE·PDE 연산자까지 단일 `AnalysisEngine`에서 수행합니다.
- **Layer 4(`nn` + `TensorController`)**는 신경망의 각 파라미터에 `SpaceSpec`을 선언하고 매 스텝 이탈을 감사·복원합니다.

---

## 3. 실전 코드: `TensorType` 확인과 3계층 연산 흐름

```python
import synop
from synop import compute, nn

# 1. Layer 0: Tensor 생성 및 원자 연산(compute)
x = synop.Tensor.from_list([1.0, -2.0, 3.0, -0.5], [1, 4])
y_atomic = compute.relu(x)
print("atomic compute.relu:", y_atomic.tolist(), "shape:", y_atomic.shape)

# 2. nn.functional: compute를 승계하며 AnalysisEngine 그래프에 기록 가능
y_func = nn.functional.relu(x)
print("nn.functional.relu:", y_func.tolist())

# 3. nn.Module: 파라미터와 SpaceSpec을 소유하고 AnalysisEngine을 통제
layer = nn.Linear(4, 2, bias=True, seed=7)
out = layer(x)
print("nn.Linear output:", [round(v, 5) for v in out.tolist()])
```

### 새로운 텐서 표현을 추가하고 싶을 때 (`TensorType::Custom`)

프레임워크를 확장해 블록 희소·양자화·복소수 등 새 텐서 표현을 도입할 때는 별도의 임시 래퍼를 만들지 않고, Rust 측 `TensorDescriptor` SPI와 128바이트 C99 POD `TensorMeta`를 통해 `TensorType::Custom(type_id)`로 등록합니다. 이렇게 등록하면 C99/C++/C#/Java/TypeScript/Python 6개 언어 경계에서 동일한 메타데이터 규약을 공유할 수 있습니다.

---

## 4. 자주 만나는 함정과 체크리스트

- **`compute` vs `nn.functional` 혼용**: 학습 중 역전파 그래프(`AnalysisEngine`)에 기록돼야 하는 연산은 반드시 `nn.functional`이나 `nn.Module`을 통과시켜야 합니다. `compute.*`는 의도적으로 그래프 오버헤드 없는 원자 연산을 수행합니다.
- **임의 축약 별칭 금지**: `from synop import algebra, geometry, analysis, nn, compute`처럼 모듈 원명을 그대로 사용해 수학 계층이 코드에서 바로 드러나도록 유지합니다.
- **비유한(`NaN`/`Inf`) 값 조기 차단**: 모든 수학 엔진 계층은 입력·중간값·출력에서 `NaN`/`Inf`가 발생하면 조용히 전파하지 않고 경계에서 즉시 예외를 발생시킵니다.

---

## 관련 문서

- [텐서 기초와 TensorType 확장(128B TensorMeta)](../basics/02-tensor-fundamentals.html)
- [수학적 텐서 통제 아키텍처 개념서](../../concepts/mathematical-tensor-control-architecture.html)
- [다음 장: 02. 대수학 1 — 유한체·잉여환과 3D 리 군(SO3 · SE3)](02-algebra-groups-rings-fields.html)
