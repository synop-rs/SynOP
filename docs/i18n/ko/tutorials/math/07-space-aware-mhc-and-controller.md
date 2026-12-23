# 07. SpaceSpec 다양체 제약(mHC)과 TensorController

이 장에서는 앞선 대수·기하·해석 계층을 하나로 묶어, **신경망의 각 파라미터에 수학적 공간(`SpaceSpec`)을 선언하고 `TensorController`로 매 학습 스텝의 이탈·수치 폭주를 실시간 통제하는 완전한 파이프라인**을 구성합니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **`SpaceSpec`** | 파라미터가 학습 중 머물러야 할 수학 공간을 선언하는 명세입니다. 제약 없는 `free()`, 볼록 정의역 투영 `projected(Domain)`, 내재 리만 다양체 `intrinsic(Manifold)` 3가지를 지원합니다. |
| **mHC (Manifold-Constrained Hyper-Connections)** | 잔차 연결 혼합 행렬이 임의로 커지며 깊은 네트워크가 폭주하는 문제를 막기 위해, 가중치 행렬을 **이중확률 행렬(Birkhoff polytope, 모든 행합·열합 = 1, 비음수)** 다양체 위에 가두는 기법입니다. |
| **내재 리만 업데이트 (`Manifold`)** | 유클리드 경사 하강 뒤 억지로 자르는 대신, 기울기를 접공간에 투영(`tangent_project`)하고 리트랙션(`retract`)으로 다양체 위를 따라 이동합니다(`sphere`, `simplex`, `birkhoff`, `euclidean`). |
| **`TensorController`** | 모델의 모든 파라미터를 감시하는 실시간 통제 타워입니다. `audit()`로 유한성·노름·공간 이탈을 진단하고, `enforce_spaces()`로 이탈 파라미터를 즉시 복원하며, `controlled_step()`으로 사전 점검 → 학습 스텝 → 사후 감사를 일괄 실행합니다. |

---

## 2. 통제 학습 루프 아키텍처

```text
TensorController.controlled_step(optimizer, x, targets)
   │
   ├── [1] Pre-audit & enforce_spaces()  ──▶ 이탈 파라미터 자동 다양체 복원
   ├── [2] model.train_step(...)         ──▶ AnalysisEngine 역전파 + VerifiedGrads + SpaceSpec 적용
   └── [3] Post-audit (audit())          ──▶ healthy / drift_params / non_finite_params / L2·Linf 노름 보고
```

---

## 3. 실전 코드 예제: mHC 이중확률 + 단위 구면 동시 통제

전체 실행 가능 스크립트: `examples/python/04_space_aware_controller.py`

```python
import synop
from synop import geometry, nn, optim
from synop.controller import TensorController

class SpaceControlledMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 4, bias=True, seed=7)
        self.fc2 = nn.Linear(4, 2, bias=True, seed=13)
        # fc1 가중치(4x4) -> Birkhoff 이중확률 다양체 (mHC)
        self.fc1.weight_param.space = geometry.SpaceSpec.intrinsic(
            geometry.Manifold.birkhoff(4, 60)
        )
        # fc2 가중치(2x4) -> 단위 구면 (L2 norm = 1.0)
        self.fc2.weight_param.space = geometry.SpaceSpec.intrinsic(
            geometry.Manifold.sphere()
        )

    def forward(self, x: synop.Tensor) -> synop.Tensor:
        return self.fc2(nn.functional.relu(self.fc1(x)))

model = SpaceControlledMLP()
controller = TensorController(model)
controller.enforce_spaces(tol=1e-4)

opt = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
x = synop.Tensor.from_list(
    [1.0, 0.2, -0.3, 0.5, -0.8, 0.9, 0.1, -0.4,
     0.3, -0.6, 1.1, 0.2, -0.2, -0.5, -0.9, 0.8],
    [4, 4],
)
targets = synop.Tensor.from_u32_list([0, 1, 0, 1], [4])

for step in range(1, 6):
    res = controller.controlled_step(opt, x, targets, tol=1e-3)
    post = res["post_audit"]
    w2_l2 = post["per_param"]["fc2.weight"]["l2_norm"]
    print(f"step {step} | loss={res['loss']:.4f} | healthy={post['healthy']} | fc2.L2={w2_l2:.6f}")

# 의도적 이탈(drift) 주입 후 자동 복원 검증
model.fc2.weight_param.set_data(synop.Tensor.from_list([3.0] * 8, [2, 4]))
print("이탈 직후:", controller.audit(tol=1e-4)["drift_params"])
repaired = controller.enforce_spaces(tol=1e-4)
print("복원 완료:", repaired, "healthy=", controller.audit(tol=1e-4)["healthy"])
```

실행 결과 (검증 완료):

```text
step 1 | loss=0.6294 | healthy=True | fc2.L2=1.000000
step 2 | loss=0.5907 | healthy=True | fc2.L2=1.000000
step 3 | loss=0.5598 | healthy=True | fc2.L2=1.000000
step 4 | loss=0.5301 | healthy=True | fc2.L2=1.000000
step 5 | loss=0.4994 | healthy=True | fc2.L2=1.000000
이탈 직후: ['fc2.weight']
복원 완료: ['fc2.weight'] healthy= True
```

---

## 4. 자주 만나는 함정과 체크리스트

- **Sinkhorn 반복 횟수 (`Manifold.birkhoff(n, iters)`)**: 초기 가중치 편차가 클 때 반복 횟수가 너무 적으면(예: `10~20`) 행합이 `1.0`에 덜 수렴할 수 있습니다. `60` 이상으로 설정하거나 학습 시작 전 `enforce_spaces`로 정렬한 뒤 루프를 돌립니다.
- **`projected(Domain)` vs `intrinsic(Manifold)` 선택**: 박스 범위 제한(`[0, 1]`), 양수 원뿔(`positive_cone`)처럼 경계가 있는 볼록 집합은 `SpaceSpec.projected(Domain)`을, 단위 구면·Birkhoff·단순체처럼 매끄러운 리만 업데이트가 필요한 경우는 `SpaceSpec.intrinsic(Manifold)`를 선택합니다.
- **Weight Decay와의 상호작용**: 단위 구면(`Manifold.sphere()`)에 제약된 파라미터에 강한 `weight_decay`를 주면 매 스텝 반지름을 줄였다가 다시 1로 투영하는 불필요한 진동이 생깁니다. 다양체 제약 파라미터에는 `weight_decay=0.0`을 권장합니다.

---

## 관련 문서

- [이전 장: 06. 해석학 2 — 고계 미분·라플라시안·고정점·신경망 출력 적분](06-analysis-higher-order-and-pde.html)
- [다양체 제약(mHC)과 TensorController 빠른 레시피](../recipes/space-aware-mhc-and-tensor-controller.html)
- [수학적 텐서 통제 아키텍처 개념서](../../concepts/mathematical-tensor-control-architecture.html)
- [진단 플레이북(기울기·엔트로피·안전 경계)](../../operations/diagnostics-playbook.html)
