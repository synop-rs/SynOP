# 다양체 제약 학습(mHC)과 `TensorController` 실시간 통제

일반적인 딥러닝 프레임워크에서는 모든 가중치를 유클리드 배열로 취급하기 때문에, 확률 심플렉스($\Delta^{n-1}$)나 구면($S^{n-1}$), Birkhoff 이중확률 행렬($\mathcal{B}_n$) 같은 제약이 옵티마이저 스텝마다 깨집니다. SynOP은 **`Parameter.space` (`SpaceSpec`)** 와 **`TensorController`** 로 이를 자동 통제합니다.

---

## 1. `SpaceSpec` 3가지 모드

| 모드 | 생성 방법 | 옵티마이저 갱신 방식 | 적합한 파라미터 |
| :--- | :--- | :--- | :--- |
| `Free` | `SpaceSpec.free()` | 일반 유클리드 `AdamW` / `Sgd` | 표준 선형/컨볼루션 가중치, Raon-Helmert 매개변수 |
| `Projected` | `SpaceSpec.projected(Domain)` | 유클리드 스텝 후 `Domain.project` 경계 사영 | 유계 구간(`Box`, `Interval`), 양수 원뿔(`PositiveCone`) |
| `Intrinsic` | `SpaceSpec.intrinsic(Manifold)` | `tangent_project` + `retract`로 다양체 위에서만 이동 | `Birkhoff`(mHC `H_res`), `Simplex`(`alpha_pre`), `Sphere` |

---

## 2. mHC 4종 공간 동시 학습 예제 (`Birkhoff` + `Simplex` + `Box` + `Free`)

하나의 `optim.AdamW`가 서로 다른 4개 수학 공간의 파라미터를 동시에 갱신하면서도, `AnalysisEngine`의 `VerifiedGrads` 검증과 공간별 분기를 자동으로 수행합니다.

```python
import synop
from synop import nn, optim

h_space = synop.SpaceSpec.intrinsic(synop.Manifold.birkhoff(2, sinkhorn_iters=25))
a_space = synop.SpaceSpec.intrinsic(synop.Manifold.simplex())
b_space = synop.SpaceSpec.projected(synop.Domain.box_domain([0.0, 0.0], [1.0, 1.0]))
w_space = synop.SpaceSpec.free()

h_param = nn.Parameter(synop.Tensor.from_list([0.6, 0.4, 0.4, 0.6], [2, 2]), space=h_space)
a_param = nn.Parameter(synop.Tensor.from_list([0.5, 0.5], [2]), space=a_space)
b_param = nn.Parameter(synop.Tensor.from_list([0.5, 0.5], [2]), space=b_space)
w_param = nn.Parameter(synop.Tensor.from_list([1.0, -1.0], [2]), space=w_space)

optimizer = optim.AdamW([h_param, a_param, b_param, w_param], lr=0.2, weight_decay=0.0)

with synop.analysis_engine(clip_max_norm=10.0, non_finite="reject"):
    h_param.grad = synop.Tensor.from_list([2.0, -3.0, -1.5, 2.5], [2, 2])
    a_param.grad = synop.Tensor.from_list([1.5, -1.5], [2])
    b_param.grad = synop.Tensor.from_list([-10.0, 10.0], [2])
    w_param.grad = synop.Tensor.from_list([0.5, -0.5], [2])
    res = optimizer.step()

    assert res["status"] == "applied"
    assert h_space.contains(h_param.data.tolist(), tol=1e-6)  # 여전히 Birkhoff B_2 내부
    assert a_space.contains(a_param.data.tolist(), tol=1e-6)  # 여전히 Simplex 내부
    assert b_space.contains(b_param.data.tolist(), tol=1e-6)  # 여전히 [0, 1]^2 내부
```

---

## 3. `TensorController`로 실시간 감사 · 자동 복구 · 통제 스텝 실행

`TensorController`는 모델의 모든 `Parameter`에 대해 **유한성(`NaN`/`Inf`) · L2/Linf 노름 · `SpaceSpec` 이탈 여부 · 기울기 노름**을 전수 감사(`audit`)하고, 이탈이 감지되면 선언된 공간으로 자동 재사영(`enforce_spaces`)합니다.

```python
import synop
from synop import TensorController, nn, optim

class SphericalHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 3, seed=7)
        self.scale = nn.Parameter(
            synop.Tensor.from_list([3.0, 4.0], [2]),  # 의도적으로 단위구 이탈
            space=synop.SpaceSpec.intrinsic(synop.Manifold.sphere()),
        )

    def forward(self, x):
        return self.fc(x)

eng = synop.AnalysisEngineSession(synop.GradPolicy(clip_max_norm=5.0, non_finite="reject"))
model = SphericalHead().bind_engine(eng)
ctrl = TensorController(model)

# 1) 이탈 감지 및 자동 복구
report = ctrl.audit()
print("healthy:", report["healthy"], "drift:", report["drift_params"])  # False, ['scale']
repaired = ctrl.enforce_spaces()
print("repaired:", repaired, "after:", ctrl.audit()["healthy"])        # ['scale'], True

# 2) 사전 복구 -> AnalysisEngine 스텝 -> 사후 감사를 한 번에 실행
optimizer = optim.AdamW(model.fc.parameters(), lr=0.05, weight_decay=0.0)
x = synop.Tensor.from_list([0.5, -0.2, 0.8, 0.1, -0.3, 0.7, 0.2, 0.9], [2, 4])
y = synop.Tensor.from_u32_list([0, 2], [2])
step_info = ctrl.controlled_step(optimizer, x, y)
print("loss:", step_info["loss"], "healthy:", step_info["post_audit"]["healthy"])
```

---

## 관련 문서

- [수학 엔진 튜토리얼 07장: SpaceSpec 다양체(mHC)와 TensorController](../math/07-space-aware-mhc-and-controller.html)
- [수학 엔진으로 신경망 텐서 통제하기](math-engines-algebra-geometry-analysis.html)
- [대수 · 기하 · 해석학 단방향 DAG와 텐서 컨트롤 아키텍처](../../concepts/mathematical-tensor-control-architecture.html)
