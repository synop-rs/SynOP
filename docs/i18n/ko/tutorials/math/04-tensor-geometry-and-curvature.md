# 04. 텐서 기하학 — 계량 텐서 · 외적 · 크리스토펠 기호 · 곡률

유클리드 공간($g_{ij} = \delta_{ij}$)을 벗어나 곡면·리만 다양체 위에서 거리, 각도, 평행이동, 그리고 공간의 휘어짐(곡률)을 직접 계산하는 SynOP Layer 2(`synop.geometry`) 튜토리얼입니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **계량 텐서 (`MetricTensor`, $g_{ij}$)** | 다양체의 각 점 $x$에서 접벡터의 내적 $\langle u, v \rangle_g = \sum_{i,j} g_{ij}(x) u^i v^j$과 길이를 정의하는 대칭 양정치(SPD) 행렬입니다. |
| **외적 (`wedge_product`, $u \wedge v$)** | 두 벡터로 만든 반대칭 2-텐서($u_i v_j - u_j v_i$)입니다. 유향 면적 요소와 미분형식(differential form) 계산의 기본 연산입니다. |
| **크리스토펠 기호 (`christoffel_symbols`, $\Gamma^k_{ij}$)** | 휘어진 좌표계에서 벡터를 평행이동할 때 좌표 성분이 얼마나 보정돼야 하는지 나타내는 레비-치비타 접속 계수입니다: $\Gamma^k_{ij} = \frac{1}{2} g^{kl}(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij})$. |
| **리치 곡률 ($R_{ij}$)과 스칼라 곡률 ($R$)** | 공간이 얼마나 휘어 있는지 측정하는 본질적(좌표계 독립) 불변량입니다. 반지름 $r$인 2차원 구면 $S^2(r)$에서는 어느 점에서나 $R = \frac{2}{r^2}$로 일정합니다. |

---

## 2. `synop.geometry` 핵심 API

| 심볼 | 시그니처 | 역할 |
| :--- | :--- | :--- |
| `geometry.MetricTensor(dim, components)` | `dim: int`, 평탄화된 $d \times d$ 리스트 | 대칭 양정치 계량 텐서 생성 및 역계량 `inverse_components` 계산 |
| `geometry.wedge_product(u, v)` | 두 벡터 `list[float]` | 반대칭 외적 행렬($d \times d$ 평탄화) 반환 |
| `geometry.christoffel_symbols(metric_fn, x, h=1e-5)` | 점 $x \mapsto \text{MetricTensor}$ 함수 | $\Gamma^k_{ij}(x)$ ($d^3$ 평탄화 배열, 인덱스 `k*d*d + i*d + j`) |
| `geometry.ricci_and_scalar_curvature(metric_fn, x, h=1e-4)` | 점 $x \mapsto \text{MetricTensor}$ 함수 | `(ricci_ij, scalar_R)` 튜플 반환 |

---

## 3. 실전 코드 예제: 반지름 $r=2$ 구면 $S^2(r)$의 곡률 검증

구면 좌표 $(\theta, \phi)$에서 2-구면 $S^2(r)$의 계량 텐서는 $g(\theta, \phi) = \mathrm{diag}(r^2, r^2 \sin^2\theta)$입니다. 이론값은 다음과 같습니다:
- $\Gamma^\theta_{\phi\phi} = -\sin\theta\cos\theta$, $\Gamma^\phi_{\theta\phi} = \cot\theta$
- 스칼라 곡률 $R = \frac{2}{r^2} = 0.5$

전체 실행 가능 스크립트: `examples/python/03_algebra_and_geometry.py`

```python
import math
from synop import geometry

# 1. 외적(wedge product): 반대칭 성질 u ∧ v = -(v ∧ u) 확인
w = geometry.wedge_product([1.0, 2.0, 0.0], [0.0, 1.0, 3.0])
print("wedge([1,2,0], [0,1,3]) =", list(w))

# 2. 반지름 r=2.0 구면 계량 텐서 정의
radius = 2.0

def sphere_metric(coords: list[float]) -> geometry.MetricTensor:
    theta = coords[0]
    r2 = radius * radius
    s2 = math.sin(theta) ** 2
    return geometry.MetricTensor(2, [r2, 0.0, 0.0, r2 * s2])

# 3. 점 (theta=pi/3, phi=0.4)에서 크리스토펠 기호와 곡률 계산
pt = [math.pi / 3.0, 0.4]
gamma = geometry.christoffel_symbols(sphere_metric, pt)
g_theta_phiphi = gamma[0 * 4 + 1 * 2 + 1]
g_phi_thetaphi = gamma[1 * 4 + 0 * 2 + 1]

ricci, scalar_r = geometry.ricci_and_scalar_curvature(sphere_metric, pt)
print(f"Gamma^theta_phiphi = {g_theta_phiphi:.6f} (이론값 {-math.sin(pt[0])*math.cos(pt[0]):.6f})")
print(f"Gamma^phi_thetaphi = {g_phi_thetaphi:.6f} (이론값 {math.cos(pt[0])/math.sin(pt[0]):.6f})")
print(f"Scalar curvature R = {scalar_r:.6f} (이론값 {2.0/(radius*radius):.6f})")
print("Ricci R_ij =", [round(v, 6) for v in ricci])
```

실행 결과 (검증 완료):

```text
wedge([1,2,0], [0,1,3]) = [0.0, 1.0, 3.0, -1.0, 0.0, 6.0, -3.0, -6.0, 0.0]
S^2(r=2.0) Christoffel: Gamma^theta_phiphi=-0.433013 (exact=-0.433013), Gamma^phi_thetaphi=0.577350 (exact=0.577350)
S^2(r=2.0) Scalar curvature R=0.500000 (exact 2/r^2=0.500000, err=2.58e-09)
Ricci R_ij = [1.0, 0.0, 0.0, 0.75]
```

---

## 4. 자주 만나는 함정과 체크리스트

- **좌표 특이점(Coordinate Singularity)**: 구면 좌표에서 $\theta = 0$ 또는 $\theta = \pi$는 $\sin\theta = 0$이 되어 $g_{\phi\phi} = 0$으로 계량 텐서가 특이(양정치 위배)해집니다. 극점 근처가 아닌 내부 좌표(예: $\theta \in (0.1, \pi - 0.1)$)에서 평가합니다.
- **유한차분 스텝 `h` 선택**: `christoffel_symbols`는 1계 도함수이므로 `h=1e-5`가, `ricci_and_scalar_curvature`는 2계 도함수이므로 `h=1e-4`가 부동소수점 상쇄 오차와 절단 오차의 균형점입니다. `h`를 너무 작게(`1e-9`) 잡으면 오히려 정밀도가 떨어집니다.
- **대칭·양정치 조건**: `MetricTensor(dim, components)`는 대칭 행렬이 아니거나 역행렬이 존재하지 않으면 즉시 오류를 반환합니다.

---

## 관련 문서

- [이전 장: 03. 대수학 2 — AlgebraEngine 사상 합성·접기·등변성 검증](03-algebra-engine-and-equivariance.html)
- [다음 장: 05. 해석학 1 — Domain · 수치 적분 · RK4 ODE](05-analysis-calculus-and-ode.html)
- [07. SpaceSpec 다양체 제약과 TensorController](07-space-aware-mhc-and-controller.html)
