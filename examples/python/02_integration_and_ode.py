"""SynOP 적분 · ODE 실행 예제 (Python): AnalysisEngine 수치 정적분, 몬테카를로 적분, RK4 ODE, 모델 출력 적분.

실행:
    CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/02_integration_and_ode.py
"""

from __future__ import annotations

import math

import synop
from synop import nn


def main() -> None:
    with synop.analysis_engine() as eng:
        # 1. 1D 정적분 비교: ∫_0^π sin(x) dx = 2.0
        for rule in ("trapezoid", "simpson", "gauss_legendre4"):
            val = eng.integrate_1d(math.sin, 0.0, math.pi, n_panels=8, rule=rule)
            err = abs(val - 2.0)
            print(f"[1D sin] rule={rule:<15} value={val:.10f} err={err:.3e}")

        # 4점 Gauss-Legendre 1패널 정확 적분: ∫_0^1 x^3 dx = 0.25
        poly = eng.integrate_1d(lambda x: x**3, 0.0, 1.0, n_panels=1, rule="gauss_legendre4")
        print(f"[1D x^3] gl4(1 panel)    value={poly:.10f} err={abs(poly - 0.25):.3e}")

        # 2. 텐서 값 적분: ∫_0^1 [1, t, t^2] dt = [1.0, 0.5, 1/3]
        t_int = eng.integrate_tensor(
            lambda t: synop.Tensor.from_list([1.0, t, t * t], [3]),
            0.0,
            1.0,
            n_panels=4,
            rule="simpson",
        ).tolist()
        print(f"[Tensor] ∫_0^1 [1,t,t^2] dt = {[round(v, 6) for v in t_int]}")

        # 3. 다차원 몬테카를로 적분: ∫_[0,1]^2 (x + y) dx dy = 1.0
        box2 = synop.Domain.box_domain([0.0, 0.0], [1.0, 1.0])
        mc = eng.monte_carlo_integrate(box2, lambda p: p[0] + p[1], n_samples=4096, seed=7)
        print(f"[MC 2D ] ∫_[0,1]^2 (x+y) = {mc:.6f} err={abs(mc - 1.0):.3e}")

        # 4. 연속시간 텐서 ODE 적분: dy/dt = -y, y(0) = [1, 2] -> y(1) = [e^-1, 2e^-1]
        y0 = synop.Tensor.from_list([1.0, 2.0], [2])
        y1 = eng.ode_solve_rk4(
            lambda _t, s: synop.Tensor.from_list([-v for v in s.tolist()], [2]),
            y0,
            0.0,
            1.0,
            steps=20,
        ).tolist()
        e_inv = math.exp(-1.0)
        print(
            f"[RK4   ] y(1)={[round(v, 6) for v in y1]} "
            f"exact={[round(e_inv, 6), round(2 * e_inv, 6)]}"
        )

        # 5. 신경망 출력 적분: ∫_0^1 model(x(t)) dt
        model = nn.Sequential(
            nn.Linear(4, 8, seed=7),
            nn.ReLU(),
            nn.Linear(8, 3, seed=13),
        ).bind_engine(eng)
        net_int = model.integrate_output(
            lambda t: synop.Tensor.from_list([t, 1.0 - t, 0.5, 0.25], [1, 4]),
            0.0,
            1.0,
            n_panels=4,
            rule="simpson",
        )
        print(
            f"[NN Int] shape={list(net_int.shape)} "
            f"values={[round(v, 5) for v in net_int.tolist()]}"
        )

        # 6. 비유한(NaN) 피적분함수 차단 확인
        try:
            eng.integrate_1d(lambda _x: float("nan"), 0.0, 1.0, n_panels=2, rule="simpson")
        except RuntimeError as exc:
            print(f"[Guard ] NaN integrand blocked: {exc}")


if __name__ == "__main__":
    main()
