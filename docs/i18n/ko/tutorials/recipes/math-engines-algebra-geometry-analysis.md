# 수학 엔진으로 신경망 텐서 통제하기 (`Algebra` · `Geometry` · `Analysis`)

SynOP은 `Tensor`(다차원 배열) 위에 **대수학(`AlgebraEngine`) · 텐서 기하학(`geometry`) · 해석학(`AnalysisEngine`)** 을 단방향 계층으로 분리해 제공합니다. 일반 학습 루프뿐 아니라 리 군 회전(`SO(3)`/`SE(3)`), 리만 계량·곡률, 수치 적분·ODE, 연속 선형층 폴딩, 등변성 검증을 같은 모델 위에서 바로 사용할 수 있습니다.

---

## 1. 실행 전 대수 통제 (`AlgebraEngine`)

`AlgebraEngine`은 신경망을 실행하기 전에 **사상(Morphism)의 합성 호환성**을 검증하고, 동치 식을 미리 축약하며, 군 등변성을 확인합니다.

:::tabs group=lang
@tab [py] Python
```python
import synop
from synop import AlgebraEngine, MorphismSpec, algebra, nn

# 1) 사상 합성 호환성 검증 (Softmax -> KL Head)
simplex = synop.SpaceSpec.intrinsic(synop.Manifold.simplex())
report = AlgebraEngine.verify_composition([
    MorphismSpec("softmax", synop.SpaceSpec.free(), simplex),
    MorphismSpec("kl_head", simplex, synop.SpaceSpec.free()),
])
print("composition valid:", report["valid"])

# 2) 연속 Linear 층 대수적 아핀 폴딩: W2(W1 x + b1) + b2 -> 단일 Linear
seq = nn.Sequential(nn.Linear(4, 6, seed=7), nn.Linear(6, 3, seed=13), nn.ReLU())
folded = AlgebraEngine.fold_sequential_linears(seq)
print("layers:", len(seq), "->", len(folded))  # 3 -> 2

# 3) 리 군 SO(3) 합성 폴딩 & 등변성 검증
r1 = algebra.SO3.exp_map([0.2, 0.0, 0.0])
r2 = algebra.SO3.exp_map([0.0, -0.4, 0.3])
r_total = AlgebraEngine.fold_so3_chain([r1, r2])
eq = AlgebraEngine.check_so3_equivariance(
    lambda p: [2.5 * p[0], 2.5 * p[1], 2.5 * p[2]],
    [1.0, 2.0, -1.5],
    [[0.4, -0.2, 0.1]],
)
print("SO(3) equivariant:", eq["is_equivariant"])
```

@tab [rs] Rust
```rust
use synop_math::{AlgebraEngine, Manifold, MorphismSpec, SO3, SpaceSpec};

let simplex = SpaceSpec::Intrinsic(Manifold::Simplex);
let report = AlgebraEngine::verify_composition(&[
    MorphismSpec::new("softmax", SpaceSpec::Free, simplex.clone()),
    MorphismSpec::new("kl_head", simplex, SpaceSpec::Free),
]);
assert!(report.valid);

let r1 = SO3::exp_map([0.2, 0.0, 0.0])?;
let r2 = SO3::exp_map([0.0, -0.4, 0.3])?;
let folded = AlgebraEngine::fold_so3_chain(&[r1, r2]);
```
:::

---

## 2. 텐서 기하학 (`MetricTensor` · `Christoffel` · 스칼라 곡률 · 외적)

리만 계량 $g_{ij}$를 정의하면 공변/반변 인덱스 변환(`lower_index`, `raise_index`), Christoffel 기호 $\Gamma^k_{ij}$, 리치·스칼라 곡률 $R$, 외적 $u \wedge v$를 바로 계산합니다.

```python
import math
from synop import geometry

# 단위 2차원 구면 계량: g(theta, phi) = diag(1, sin^2(theta))
def sphere_metric(pt: list[float]) -> geometry.MetricTensor:
    s = math.sin(pt[0])
    return geometry.MetricTensor(2, [1.0, 0.0, 0.0, s * s])

m = sphere_metric([1.0, 0.5])
v_cov = m.lower_index([2.0, 3.0])
v_contra = m.raise_index(v_cov)  # [2.0, 3.0] 복원

gamma = geometry.christoffel_symbols(sphere_metric, [1.0, 0.5])
_ricci, scalar_r = geometry.ricci_and_scalar_curvature(sphere_metric, [1.0, 0.5])
print(f"unit sphere scalar curvature R = {scalar_r:.4f}")  # 2.0000
```

---

## 3. 해석학 엔진 (`AnalysisEngine`: 정적분 · 몬테카를로 · RK4 ODE · 라플라시안 · 해법기)

전체 실행 예제는 리포지토리에 포함되어 있습니다.

- Python: `examples/python/02_integration_and_ode.py`
- Rust: `examples/integration_and_ode.rs` (`cargo run -p synop --example integration_and_ode`)

`AnalysisEngine`은 1계 역전파(VJP)뿐만 아니라 전방·고계 미분(`jvp`, `kth_derivative`), 수치 정적분(`integrate_1d`, `integrate_tensor`), 다차원 몬테카를로 적분, RK4 ODE 적분, 라플라시안($\Delta f$)·발산($\nabla \cdot F$), Banach 부동점 및 Newton-Raphson 해법기를 하나의 인터페이스에서 제공합니다.

```python
import math
import synop

with synop.analysis_engine() as eng:
    # 1D 4점 Gauss-Legendre 정적분: ∫_0^π sin(x) dx = 2.0
    area = eng.integrate_1d(math.sin, 0.0, math.pi, n_panels=8, rule="gauss_legendre4")

    # 다차원 몬테카를로 적분: ∫_[0,1]^2 (x + y) dx dy = 1.0 (Philox 결정론 시드)
    box2 = synop.Domain.box_domain([0.0, 0.0], [1.0, 1.0])
    mc = eng.monte_carlo_integrate(box2, lambda p: p[0] + p[1], n_samples=4096, seed=7)

    # 텐서 ODE 적분: dy/dt = -y, y(0) = [1, 2] -> y(1) ≈ [e^-1, 2e^-1]
    y0 = synop.Tensor.from_list([1.0, 2.0], [2])
    y1 = eng.ode_solve_rk4(
        lambda _t, s: synop.Tensor.from_list([-v for v in s.tolist()], [2]),
        y0, 0.0, 1.0, steps=20,
    )

    # 라플라시안 & Newton 근 찾기
    lap = eng.laplacian(lambda p: p[0] ** 2 + 3.0 * p[1] ** 2, [1.0, -2.0])  # 8.0
    root, _ = eng.newton_1d(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5)   # sqrt(2)
    print(f"area={area:.6f}, mc={mc:.3f}, lap={lap:.2f}, root={root:.6f}")
```

---

## 4. Rust 코어 `synop-math`: 텐서 공리 제어(`MathTensor` · `AnalyticScope` · `MathDomainController`) & 확률 엔진

Rust 코어(`synop-math`)에서는 순수 `DenseTensor` 위에 공리 검증 텐서(`MathTensor<S>`), 해석학 미분 스코프(`AnalyticScope`), 교차 브리지(`So3ExpBridge`, `FourierBridge`, `KernelLiftBridge`), 배치 텐서 `ProbabilityEngine`, 그리고 `BoundModule::train_step_riemannian` / `DomainGuardCallback`까지 일관되게 연결해 사용할 수 있습니다.

```rust
use std::sync::Arc;
use synop_compute::{ComputeContext, DenseTensor};
use synop_math::{
    AnalysisEngine, AnalyticScope, Manifold, MathDomainController, MathTensor, ParamId,
    PoincareBall, ProbabilityEngine, StiefelManifold,
};

let ctx = ComputeContext::cpu(2)?;
let engine = AnalysisEngine::new(Arc::clone(&ctx));

// 1) 쌍곡 다양체(PoincareBall) 위 공리 검증 텐서 생성 -> AnalyticScope에서 Differential 추출 -> 리만 스텝
let hyp = PoincareBall::new(1.0)?;
let x = MathTensor::try_new(&ctx, DenseTensor::from_slice::<f32>(&ctx, &[3], &[0.2, -0.15, 0.1])?, hyp, 1e-5)?;
let diff = AnalyticScope::enter(&engine, |mut scope| {
    let xt = scope.track_in_space(&x)?;
    let sq = scope.tape_mut().mul(&xt, &xt)?;
    let loss = scope.tape_mut().sum_dim(&sq, 0, true)?;
    Ok(scope.into_differentials(&loss, &[xt])?.remove(0))
})?;
let x_next = x.riemannian_step_from_diff(&ctx, &diff, 0.25)?;
assert!(x_next.verify_axioms(&ctx).is_ok());

// 2) ProbabilityEngine 배치 로짓 엔트로피 & KL 발산
let p_logits = DenseTensor::from_slice::<f64>(&ctx, &[2, 4], &[0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0])?;
let ent = ProbabilityEngine::new().tensor_entropy_from_logits(&ctx, &p_logits)?;
assert_eq!(ent.dims()[0], 2);

// 3) MathDomainController로 이기종 다양체(Sphere + Stiefel) 일괄 등록·감사
let mut ctrl = MathDomainController::new(1e-4)?;
ctrl.register_riemannian(ParamId::next(), "attn.stiefel", StiefelManifold::new(4, 2)?);
ctrl.register_riemannian(ParamId::next(), "head.sphere", Manifold::Sphere);
```

### L4 `synop-nn`: 단일 `Layer::forward` + 선택적 커스텀 `backward_fn` + `Parameter::on_space`

`synop-nn`에서는 별도 `autograd.Function` 클래스나 수학 전용 래퍼 없이, 하나의 `Layer`가 `Parameter::on_space(...)`로 수학 공간을 직접 품고, 필요할 때 `backward_fn()`만 오버라이드하면 `dispatch_layer`가 자동으로 `Tape::register_boundary`(`CustomVjp`) 경계 노드로 연결합니다.

```rust
use synop_nn::{BoundModule, ExecCtx, ExecTensor, Layer, LayerBackwardFn, LayerGrads, LayerSeq, Linear, Parameter};
use synop_math::{Manifold, PoincareBall, StiefelManifold};

// 1) Parameter 자체가 수학 공간을 직접 소유
let gain = Parameter::new(weight_tensor).on_space(Manifold::Sphere);

// 2) LayerSeq로 일반 Linear와 커스텀 backward_fn 보유 Layer를 자유롭게 조합
let net = LayerSeq::new()
    .push(Linear::new_with_bias(&ctx, 4, 8, &mut r1)?)
    .push(custom_gain_layer) // forward_and_save + backward_fn 구현
    .push(Linear::new_with_bias(&ctx, 8, 3, &mut r2)?);

// 3) BoundModule이 하위 Layer::domain_specs()를 자동 수집해 추론/오버레이/리만 학습을 단일 forward로 구동
let mut model = BoundModule::new_with_module_domains(net, 1e-4)?;
let y_infer = model.infer(&ctx, &x)?;                          // Zero-tape 추론
let (loss, report) = model.train_step_riemannian(&mut engine, &x, 0.2, |tape, logits| {
    tape.cross_entropy_loss(logits, &targets)
})?;
assert!(report.all_valid);
```

---

## 관련 문서

- [수학 엔진 튜토리얼 시리즈 (01~07장 전체 과정)](../math/01-math-dag-and-tensor-taxonomy.html)
- [다양체 제약 학습(mHC)과 TensorController 실시간 통제](space-aware-mhc-and-tensor-controller.html)
- [대수 · 기하 · 해석학 단방향 DAG와 텐서 컨트롤 아키텍처](../../concepts/mathematical-tensor-control-architecture.html)
