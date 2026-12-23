# 03. 대수학 2 — AlgebraEngine 사상 합성 · 접기 · 등변성 검증

신경망을 실제로 실행하기 전에 대수적 성질만으로 **계층 연결 오류를 조기 차단**하고, **연속된 선형·강체 변환을 하나로 접어(folding) 연산량을 줄이며**, **3D 회전 등변성(equivariance)을 수치 검증**하는 `AlgebraEngine`의 활용법을 다룹니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **사상 합성 정합성 (`MorphismSpec`)** | 앞 계층 $f: A \to B$의 공역(codomain) $B$와 뒤 계층 $g: C \to D$의 정의역(domain) $C$가 같은 수학 공간(`SpaceSpec`)인지 실행 전에 검사하는 것입니다. |
| **대수적 접기 (Algebraic Folding)** | 결합법칙이 성립하는 변환 사슬을 미리 하나의 변환으로 합치는 최적화입니다. 예: 연속된 두 선형층 $W_2(W_1 x + b_1) + b_2 = (W_2 W_1) x + (W_2 b_1 + b_2)$, 또는 $SO(3)$/$SE(3)$ 사슬 $T_n \cdots T_1$. |
| **$SO(3)$ 등변성 (Equivariance)** | 입력을 회전시킨 뒤 함수를 적용한 결과와, 함수를 적용한 뒤 출력을 회전시킨 결과가 일치하는 성질입니다: $\|f(R \cdot x) - R \cdot f(x)\|_2 \le \epsilon$. 3D 분자·물리 신경망에서 핵심 불변식입니다. |

---

## 2. `AlgebraEngine` 핵심 메서드 (`synop.algebra`)

| 메서드 | 입력 | 반환 및 효과 |
| :--- | :--- | :--- |
| `AlgebraEngine.verify_composition(chain)` | `MorphismSpec(name, domain, codomain)` 목록 | `{"valid", "mismatch_index", "detail"}` — 공간 불일치 위치 즉시 보고 |
| `AlgebraEngine.fold_so3_chain(rotations)` | `[R_1, ..., R_n]` | 단일 `SO3` ($R_n \cdots R_1$)로 축약 |
| `AlgebraEngine.fold_se3_chain(transforms)` | `[T_1, ..., T_n]` | 단일 `SE3` ($T_n \cdots T_1$)로 축약 |
| `AlgebraEngine.fold_sequential_linears(seq)` | `nn.Sequential` | 비선형 활성화 없이 이어진 `nn.Linear` 블록을 단일 `nn.Linear`로 접음 |
| `AlgebraEngine.check_so3_equivariance(fn, x, omegas, tol=...)` | 3D 벡터 함수, 기준점, 회전각 프로브 목록 | `{"max_error", "is_equivariant", "num_trials"}` |

---

## 3. 실전 코드 예제

전체 실행 가능 스크립트: `examples/python/03_algebra_and_geometry.py`

```python
import math
import synop
from synop import algebra, geometry, nn

# 1. MorphismSpec으로 계층 간 수학 공간(SpaceSpec) 정합성 검증
free = geometry.SpaceSpec.free()
simplex = geometry.SpaceSpec.intrinsic(geometry.Manifold.simplex())
sphere = geometry.SpaceSpec.intrinsic(geometry.Manifold.sphere())

ok_report = algebra.AlgebraEngine.verify_composition([
    algebra.MorphismSpec("softmax", free, simplex),
    algebra.MorphismSpec("kl_head", simplex, free),
])
bad_report = algebra.AlgebraEngine.verify_composition([
    algebra.MorphismSpec("softmax", free, simplex),
    algebra.MorphismSpec("spherical_attn", sphere, free),
])
print("정합:", ok_report)
print("충돌:", bad_report)

# 2. 연속된 nn.Linear 2층 -> 1층 대수적 접기
seq = nn.Sequential(
    nn.Linear(4, 6, bias=True, seed=7),
    nn.Linear(6, 3, bias=True, seed=13),
)
folded = algebra.AlgebraEngine.fold_sequential_linears(seq)
x = synop.Tensor.from_list([0.2, -0.4, 0.7, 0.1], [1, 4])
diff = max(abs(a - b) for a, b in zip(seq(x).tolist(), folded(x).tolist()))
print(f"Linear 접기: {len(seq)}층 -> {len(folded)}층, max_diff={diff:.3e}")

# 3. SO(3) 등변성 검사 (등변 함수 vs 고정 축 편향 함수)
eq_good = algebra.AlgebraEngine.check_so3_equivariance(
    lambda u: [2.5 * c for c in u],
    [1.0, -0.5, 0.8],
    [[0.3, -0.2, 0.5], [-0.4, 0.7, 0.1]],
)
eq_bad = algebra.AlgebraEngine.check_so3_equivariance(
    lambda u: [u[0] + 1.0, u[1], u[2]],
    [1.0, -0.5, 0.8],
    [[0.3, -0.2, 0.5], [-0.4, 0.7, 0.1]],
)
print("등변 함수:", eq_good)
print("비등변 함수:", eq_bad)
```

실행 결과 (검증 완료):

```text
정합: {'valid': True, 'mismatch_index': None, 'detail': 'valid composition'}
충돌: {'valid': False, 'mismatch_index': 0, 'detail': "morphism mismatch between 'softmax' (out=Intrinsic(Simplex)) and 'spherical_attn' (in=Intrinsic(Sphere))"}
Linear 접기: 2층 -> 1층, max_diff=2.980e-08
등변 함수: {'max_error': 2.220446049250313e-16, 'is_equivariant': True, 'num_trials': 2}
등변성 위반(고정편향): {'max_error': 0.6878211407565502, 'is_equivariant': False, 'num_trials': 2}
```

---

## 4. 자주 만나는 함정과 체크리스트

- **활성화 함수가 끼어 있는 `Sequential` 접기**: `Linear -> ReLU -> Linear`처럼 비선형 계층이 중간에 있으면 `fold_sequential_linears`는 안전하게 접지 않고 원본 구조를 보존합니다. 추론 전용 LoRA 병합이나 연속 선형 투영 축약에 활용하세요.
- **학습 중 접기 주의**: `fold_sequential_linears`는 파라미터 구조를 1개 행렬로 합치므로, 학습 중이 아니라 **추론 배포 직전 최적화** 단계에서 적용합니다.
- **등변성 프로브 다양성**: `check_so3_equivariance`에서 단일 축(예: z축 회전만) 프로브만 쓰면 z축 대칭이지만 x/y축에는 깨지는 함수를 놓칠 수 있습니다. 반드시 서로 선형 독립인 2개 이상의 3D 회전 벡터 `omegas`로 검사합니다.

---

## 관련 문서

- [이전 장: 02. 대수학 1 — 유한체·잉여환과 3D 리 군(SO3 · SE3)](02-algebra-groups-rings-fields.html)
- [다음 장: 04. 텐서 기하학 — 계량 텐서·외적·크리스토펠 기호·곡률](04-tensor-geometry-and-curvature.html)
- [수학 엔진 실전 빠른 레시피](../recipes/math-engines-algebra-geometry-analysis.html)
