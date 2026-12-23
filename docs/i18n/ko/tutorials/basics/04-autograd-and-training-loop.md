# 04. 자동미분 · 적분과 학습 루프 (`AnalysisEngine`)

SynOP은 `Tensor`에 `retain_graph` 상태를 억지로 얹는 대신, 1계 역전파(`Tape`)·전방/고계 미분(`DualTensor`, `jvp`, `kth_derivative`)·수치 적분(`integrate_1d`, `integrate_tensor`, `ode_solve_rk4`)·`VerifiedGrads` 검증을 하나의 상위 수학 엔진인 **`AnalysisEngine`**으로 통합했습니다. `nn.Module`이 이 엔진을 직접 바인딩·컨트롤하므로 학습과 과학 계산(PINN·ODE·적분)을 같은 모델 위에서 일관되게 다룰 수 있습니다.

---

## 기본 학습 · 해석 루프 구성 요소

| 구성 요소 | 역할 |
| :--- | :--- |
| `AnalysisEngine` / `synop.analysis_engine(...)` | 역전파 VJP, 전방/고계 미분(`jvp`/`kth_derivative`), 수치 적분(`integrate_1d`/`ode_solve_rk4`), 누적·훅·`VerifiedGrads` 통제 |
| `nn.Module` · `nn.Sequential` · `Parameter` | 안정적 `ParamId` 부여, `model.bind_engine(eng)` / `model.train_step(...)` / `model.integrate_output(...)` |
| `optim.AdamW` · `optim.Sgd` · `optim.Lion` | `AnalysisEngine` 검증을 통과한 기울기만 파라미터에 제자리 반영 |
| `optim.CosineWarmupScheduler` | 워밍업 후 코사인 곡선으로 학습률 감소 |

---

## Python 예제 (MSE 회귀 + 엔진 정책 제어)

```python
import synop
from synop import nn, optim

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])

layer = nn.Linear(3, 2, bias=True, seed=123)
optimizer = optim.AdamW(layer.parameters(), lr=0.05, weight_decay=0.0)
scheduler = optim.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

with synop.analysis_engine(clip_max_norm=10.0, accum_steps=1, non_finite="reject") as eng:
    for step in range(8):
        optimizer.set_lr(scheduler.lr_at(step))
        optimizer.zero_grad()
        pred = layer(x)
        loss = nn.functional.mse_loss(pred, target)
        loss.backward()
        outcome = optimizer.step()
        print(f"step={step} loss={loss.item():.4f} status={outcome['status']}")
```

### 엔진 레벨 통제 (훅 · 동결 · 누적)

- **파라미터별 훅**: `eng.register_grad_hook(layer.weight_param, fn)`으로 역전파 직후·`VerifiedGrads` 검증 직전에 기울기를 검사하거나 변형합니다.
- **파라미터 동결**: `layer.weight_param.freeze()`를 호출하면 해당 `ParamId`의 가중치가 갱신되지 않습니다.
- **비유한 값 정책**: `non_finite="reject"`는 `NaN`/`Inf` 발생 시 가중치를 건드리지 않고 스텝을 건너뛰며(`skipped_non_finite` 증가), `non_finite="strict"`는 즉시 예외를 발생시킵니다.

---

## Python 자동 적분 예제 (`AnalysisEngine` + `model.integrate_output`)

같은 `AnalysisEngine` 세션 안에서 스칼라 정적분(`integrate_1d`), 텐서 적분(`integrate_tensor`), 4차 룬게-쿠타 ODE 적분(`ode_solve_rk4`), 그리고 신경망 출력 경로 적분(`model.integrate_output`)을 바로 실행할 수 있습니다. 전체 예제는 `examples/python/02_integration_and_ode.py`(Rust: `examples/integration_and_ode.rs`)에 있습니다.

```python
import math
import synop
from synop import nn

layer = nn.Linear(3, 2, bias=True, seed=123)

with synop.analysis_engine() as eng:
    # 1. 스칼라 정적분: ∫_0^π sin(t) dt = 2.0
    area = eng.integrate_1d(math.sin, 0.0, math.pi, n_panels=8, rule="gauss_legendre4")
    print(f"integrate_1d(sin, 0..pi) = {area:.12f} (err={abs(area - 2.0):.2e})")

    # 2. 텐서 값 적분: ∫_0^1 [1, t, t^2] dt = [1.0, 0.5, 0.333333]
    vec_int = eng.integrate_tensor(
        lambda t: synop.Tensor.from_list([1.0, t, t * t], [3]),
        0.0, 1.0, n_panels=4, rule="simpson",
    )
    print("integrate_tensor =", [round(v, 6) for v in vec_int.tolist()])

    # 3. RK4 ODE 적분: dy/dt = -y, y(0) = [1.0, 2.0] -> y(1) ≈ [e^-1, 2e^-1]
    y0 = synop.Tensor.from_list([1.0, 2.0], [2])
    y1 = eng.ode_solve_rk4(
        lambda _t, y: synop.Tensor.from_list([-v for v in y.tolist()], [2]),
        y0, t0=0.0, t1=1.0, steps=20,
    )
    print("ode_solve_rk4 y(1) =", [round(v, 6) for v in y1.tolist()])

    # 4. 신경망 모델 출력 적분: ∫_0^1 layer(x(t)) dt
    layer.bind_engine(eng)
    model_int = layer.integrate_output(
        lambda t: synop.Tensor.from_list([t, 1.0 - t, t * t], [1, 3]),
        a=0.0, b=1.0, n_panels=4, rule="gauss_legendre4",
    )
    print("model.integrate_output =", [round(v, 6) for v in model_int.tolist()])
```

실행 결과 (검증 완료):

```text
integrate_1d(sin, 0..pi) = 1.999999999999 (err=6.40e-13)
integrate_tensor = [1.0, 0.5, 0.333333]
ode_solve_rk4 y(1) = [0.367879, 0.735759]
model.integrate_output = [0.161852, -0.41601]
```

---

## Rust의 `BoundModule` + `AnalysisEngine` + `VerifiedGrads`

Rust 코어에서도 `BoundModule<Sequential>`이 모든 파라미터에 `ParamId`를 자동 바인딩하고, `AnalysisEngine`이 1계 역전파(`VerifiedGrads` + `step_verified`)뿐 아니라 `jvp`/`kth_derivative`, `integrate_1d`/`integrate_tensor`, `ode_solve_rk4`까지 같은 엔진 인터페이스에서 제공합니다.

```rust
let mut model = BoundModule::new(
    Sequential::new(vec![])
        .push(Linear::new_with_bias(&ctx, 3, 2, &mut rng)?),
);
let mut opt = AdamW::new(Arc::clone(&ctx), &model.param_refs(), AdamWConfig { lr: 0.05, weight_decay: 0.0, ..Default::default() })?;
let mut engine = AnalysisEngine::with_policy(
    Arc::clone(&ctx),
    GradPolicy::default().with_clip_l2(10.0)?.with_accum_steps(2)?,
);

let (loss, outcome) = model.train_step(&mut engine, &mut opt, &x, |tape, pred| {
    tape.mse_loss(pred, &target)
})?;
let area = engine.integrate_1d(|t| Ok(t.sin()), 0.0, std::f64::consts::PI, 8, QuadratureRule::GaussLegendre4)?;
```

---

## 다음 단계

- [05. NaN · Inf 안전성 실습](05-nan-inf-safety-lab.html)
- [수학 엔진 튜토리얼 05장: 해석학 1 — Domain · 수치 적분 · RK4 ODE](../math/05-analysis-calculus-and-ode.html)
