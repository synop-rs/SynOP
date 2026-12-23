# 06. 해석학 2 — 고계 미분 · 라플라시안 · 고정점 · 신경망 출력 적분

이 장에서는 1차 역전파를 넘어 **벡터 미적분 연산자(라플라시안 $\Delta f$, 발산 $\nabla \cdot F$), 비선형 방정식 해법(바나흐 고정점 반복·뉴턴-랩슨법), 그리고 신경망 모델 자체의 출력 적분(`model.integrate_output`)**을 다루는 방법을 설명합니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **라플라시안 ($\Delta f = \sum_i \frac{\partial^2 f}{\partial x_i^2}$)** | 함수의 각 좌표축 방향 2계 편도함수의 합입니다. 열전도·파동·푸아송 방정식 같은 편미분방정식(PDE)과 물리 정보 신경망(PINN) 잔차 손실의 핵심 연산자입니다. |
| **발산 ($\nabla \cdot F = \sum_i \frac{\partial F_i}{\partial x_i}$)** | 벡터장 $F$가 한 점에서 바깥으로 퍼져 나가는 정도를 측정합니다. 연속 방정식(질량 보존)이나 연속 정규화 흐름(CNF)의 로그 행렬식 추적에 쓰입니다. |
| **바나흐 고정점 반복 (`fixed_point`)** | 축소 사상 $g$에 대해 $x_{k+1} = g(x_k)$를 반복해 $g(x^*) = x^*$를 찾는 방법입니다. 암묵적 평형 신경망(Deep Equilibrium Model, DEQ)의 순전파 원리입니다. |
| **뉴턴-랩슨 구근법 (`newton_1d`)** | $f(x) = 0$의 해를 접선 근사 $x_{k+1} = x_k - \frac{f(x_k)}{f'(x_k)}$로 이차 수렴(quadratic convergence) 속도로 구합니다. |
| **`model.integrate_output`** | `nn.Module`을 경로 $t \in [a, b]$에 따라 입력 생성기 `x_of_t(t)`로 평가하고, 그 텐서 출력 전체를 `AnalysisEngine` 구적법으로 적분하는 고수준 메서드입니다. |

---

## 2. `AnalysisEngine` 고계 해석학 API 요약

| 메서드 | 수식 | 용도 |
| :--- | :--- | :--- |
| `eng.laplacian(fn, x, h=1e-4)` | $\Delta f(x) = \sum_i \partial_{x_i}^2 f(x)$ | PDE 잔차, 곡률/확산 항 평가 |
| `eng.divergence(field, x, h=1e-4)` | $\nabla \cdot F(x) = \sum_i \partial_{x_i} F_i(x)$ | 유체 보존 법칙, 벡터장 발산 검사 |
| `eng.fixed_point(g, x0, tol=1e-9, max_iters=200)` | $x_{k+1} = g(x_k)$ | 평형점·DEQ 순전파 해 탐색 |
| `eng.newton_1d(f, df, x0, tol=1e-12, max_iters=50)` | $x_{k+1} = x_k - f/f'$ | 암묵적 방정식·임계점 정밀 해법 |
| `model.integrate_output(x_of_t, a, b, n_panels=..., rule=...)` | $\int_a^b \text{model}(x(t))\,dt$ | 연속 시간 특징 집계, 경로 적분 |

---

## 3. 실전 코드 예제

```python
import math
import synop
from synop import analysis, nn

with analysis.analysis_engine() as eng:
    # 1. 라플라시안: f(x, y) = x^2 + 3*y^2 => Δf = 2 + 6 = 8.0
    lap = eng.laplacian(lambda p: p[0] ** 2 + 3.0 * p[1] ** 2, [1.5, -2.0])
    print(f"Laplacian Δ(x^2 + 3y^2) = {lap:.6f} (exact=8.0)")

    # 2. 발산: F(x, y) = [2x, y^2] => ∇·F(1, 3) = 2 + 2*3 = 8.0
    div = eng.divergence(lambda p: [2.0 * p[0], p[1] ** 2], [1.0, 3.0])
    print(f"Divergence ∇·F(1, 3) = {div:.6f} (exact=8.0)")

    # 3. 바나흐 고정점: x = cos(x) 의 유일한 고정점 (Dottie number ≈ 0.739085)
    fp_x, fp_iters = eng.fixed_point(lambda p: [math.cos(p[0])], [0.5], tol=1e-9)
    print(f"Fixed point cos(x)=x: {fp_x[0]:.9f} ({fp_iters} iters)")

    # 4. 뉴턴-랩슨 구근법: x^2 - 2 = 0 => sqrt(2)
    root, n_iters = eng.newton_1d(lambda x: x * x - 2.0, lambda x: 2.0 * x, x0=1.5)
    print(f"Newton sqrt(2) = {root:.12f} ({n_iters} iters)")

# 5. 신경망 모델 출력 적분 (examples/python/02_integration_and_ode.py 연계)
model = nn.Linear(2, 2, bias=True, seed=7)
integral_out = model.integrate_output(
    lambda t: synop.Tensor.from_list([t, t * t], [1, 2]),
    a=0.0,
    b=1.0,
    n_panels=4,
    rule="gauss_legendre4",
)
print("model.integrate_output:", [round(v, 6) for v in integral_out.tolist()])
```

---

## 4. 자주 만나는 함정과 체크리스트

- **고정점 발산 조건**: `fixed_point(g, x0)`는 립시츠 상수 $L < 1$인 축소 사상에서만 수렴합니다. 반복 횟수가 `max_iters`에 도달했다면 완화된 감쇠 반복 $g_\alpha(x) = (1-\alpha)x + \alpha g(x)$로 바꿔 수렴 반경을 넓힙니다.
- **뉴턴법의 도함수 0 구간**: `newton_1d`는 $|f'(x)| < 10^{-15}$인 극값 근처에서 `ValueError`를 발생시켜 무한대 점프를 막습니다. 초기 추정값 `x0`를 극값에서 벗어나게 잡으세요.
- **라플라시안 스텝 `h`와 노이즈**: 2계 중앙 차분은 $1/h^2$이 곱해지므로, `f32` 정밀도의 신경망 출력에 `h=1e-6`처럼 너무 작은 스텝을 쓰면 반올림 노이즈가 증폭됩니다. 신경망 대상에서는 `h=1e-3 ~ 1e-4` 범위가 안정적입니다.
- **노름·거리 함수 활용**: 수렴 판정에는 `analysis.vector_norm(v, "l2" | "l1" | "linf")`와 `analysis.vector_distance(a, b, "l2")`를 직접 호출해 Rust와 동일한 정밀도를 유지할 수 있습니다.

---

## 관련 문서

- [이전 장: 05. 해석학 1 — Domain · 수치 적분 · RK4 ODE](05-analysis-calculus-and-ode.html)
- [다음 장: 07. SpaceSpec 다양체 제약(mHC)과 TensorController](07-space-aware-mhc-and-controller.html)
- [NaN/Inf 안전성 실험실](../basics/05-nan-inf-safety-lab.html)
