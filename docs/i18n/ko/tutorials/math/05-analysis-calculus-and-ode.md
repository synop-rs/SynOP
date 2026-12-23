# 05. 해석학 1 — Domain · 수치 적분 · RK4 ODE

일반 딥러닝 프레임워크의 자동미분 엔진은 1차 기울기(gradient)만 계산하도록 설계돼 있어, 정적분이나 상미분방정식(ODE)을 풀려면 외부 과학계산 라이브러리를 따로 붙여야 합니다. SynOP의 Layer 3(`synop.analysis`)은 **정의역(`Domain`), 노름·거리, 수치 적분(구적법·몬테카를로), 4차 룬게-쿠타(RK4) ODE 솔버**를 모두 단일 `AnalysisEngine` 안에서 제공합니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **정의역 (`Domain`)** | 적분·샘플링·투영이 일어나는 유계 집합입니다. 1D 구간 `Domain.interval(a, b)`, 다차원 상자 `Domain.box_domain(lo, hi)`, 구(`ball`), 단순체(`simplex`), 양수 원뿔(`positive_cone`)을 지원합니다. |
| **가우스-르장드르 구적법 (`gauss_legendre4`)** | 각 소구간(panel)마다 4개의 최적 절점과 가중치를 배치해, 7차 이하 다항식을 이론상 기계 정밀도로 적분하는 고정밀 1D 수치 적분법입니다. |
| **몬테카를로 적분 (`monte_carlo_integrate`)** | 고차원 정의역 $\Omega$에서 균일 표본을 뽑아 $\int_\Omega f(x)\,dx \approx \mathrm{vol}(\Omega) \cdot \frac{1}{N}\sum f(x_i)$로 추정합니다. 결정적 시드(`seed`)로 재현 가능합니다. |
| **RK4 ODE 솔버 (`ode_solve_rk4`)** | 미분방정식 $\frac{dy}{dt} = f(t, y)$의 초기값 문제를 4단계 기울기 가중 평균으로 $O(h^4)$ 정밀도로 적분합니다. Neural ODE와 연속 정규화 흐름의 기본 솔버입니다. |

---

## 2. `AnalysisEngine` 적분 · ODE 메서드 요약

| 메서드 | 대상 | 특징 |
| :--- | :--- | :--- |
| `eng.integrate_1d(fn, a, b, n_panels=..., rule=...)` | 스칼라 함수 $f: \mathbb{R} \to \mathbb{R}$ | `"trapezoid"`, `"simpson"`, `"gauss_legendre4"` 지원 |
| `eng.integrate_tensor(fn, a, b, n_panels=..., rule=...)` | 텐서 함수 $f: \mathbb{R} \to \text{Tensor}$ | 형상 일관성과 전 원소 유한성 자동 검증 |
| `eng.monte_carlo_integrate(domain, fn, n_samples=..., seed=...)` | 다차원 함수 $f: \mathbb{R}^d \to \mathbb{R}$ | `Domain.measure()`와 결정적 균일 샘플링 결합 |
| `eng.ode_solve_rk4(rhs, y0, t0, t1, steps=...)` | 텐서 ODE $\frac{dy}{dt} = \text{rhs}(t, y)$ | 매 서브스텝 비유한(`NaN`/`Inf`) 발생 시 즉시 중단 |

---

## 3. 실전 코드 예제 (Python · Rust 동일 수치 검증)

전체 실행 가능 스크립트:
- Python: `examples/python/02_integration_and_ode.py`
- Rust: `examples/integration_and_ode.rs` (`cargo run -p synop --example integration_and_ode`)

```python
import math
import synop
from synop import analysis, compute

with analysis.analysis_engine() as eng:
    # 1. 1D 정적분: ∫_0^pi sin(t) dt = 2.0
    val_gl4 = eng.integrate_1d(math.sin, 0.0, math.pi, n_panels=8, rule="gauss_legendre4")
    print(f"gauss_legendre4(sin, 0..pi) = {val_gl4:.12f}, err={abs(val_gl4 - 2.0):.3e}")

    # 2. 다차원 몬테카를로 적분: ∫_{[0,1]x[0,1]} (x + y) dx dy = 1.0
    box = analysis.Domain.box_domain([0.0, 0.0], [1.0, 1.0])
    mc_val = eng.monte_carlo_integrate(box, lambda pt: pt[0] + pt[1], n_samples=8192, seed=42)
    print(f"MC 2D(x+y on [0,1]^2) = {mc_val:.6f} (exact=1.0)")

    # 3. 텐서 ODE (RK4): dy/dt = -y, y(0) = [1.0, 2.0] => y(1) = [e^-1, 2e^-1]
    y0 = synop.Tensor.from_list([1.0, 2.0], [2])
    y1 = eng.ode_solve_rk4(
        lambda _t, y: compute.mul(y, synop.Tensor.from_list([-1.0, -1.0], [2])),
        y0,
        t0=0.0,
        t1=1.0,
        steps=40,
    )
    print("RK4 y(1) =", [round(v, 6) for v in y1.tolist()])
```

Python·Rust 양쪽에서 비트 단위로 일치한 실행 결과:

```text
gauss_legendre4(sin, 0..pi) = 2.000000000001, err=6.399e-13
MC 2D(x+y on [0,1]^2) = 1.002341 (exact=1.0)
RK4 y(1) = [0.367879, 0.735759]
```

---

## 4. 자주 만나는 함정과 체크리스트

- **무한 측도 정의역에 몬테카를로 적분 호출**: `Domain.positive_cone`처럼 부피(`measure()`)가 유한하지 않은 정의역을 `monte_carlo_integrate`에 넘기면 `ValueError`로 차단됩니다. 반드시 유계 정의역(`interval`, `box_domain`, `ball`, `simplex`)을 사용하세요.
- **경직(stiff) ODE에서의 스텝 크기**: `ode_solve_rk4`는 명시적(explicit) 적분기이므로 감쇠 상수가 매우 큰 경직 시스템에서는 `steps`를 충분히 늘려야 수치 발산을 피할 수 있습니다. 발산이 일어나면 `NaN`/`Inf` 안전 경계가 즉시 포착합니다.
- **적분 피적분함수의 불연속점**: 피적분함수에 불연속이나 특이점이 있다면 구간을 불연속점 기준으로 나눠 `integrate_1d`를 두 번 호출하는 편이 훨씬 정확합니다.

---

## 관련 문서

- [이전 장: 04. 텐서 기하학 — 계량 텐서·외적·크리스토펠 기호·곡률](04-tensor-geometry-and-curvature.html)
- [다음 장: 06. 해석학 2 — 고계 미분 · 라플라시안 · 고정점 · 신경망 출력 적분](06-analysis-higher-order-and-pde.html)
- [자동미분과 AnalysisEngine 학습 루프](../basics/04-autograd-and-training-loop.html)
