# 대수 · 기하 · 해석학 단방향 DAG와 텐서 컨트롤 아키텍처

:::tldr
- **해결하는 문제** | `Tensor`에 `retain_graph`를 억지로 상속시켜 1계 역전파에 갇히는 한계, 수학 영역 간 이름 중복·순환 의존, 유클리드 옵티마이저가 다양체·정의역 제약을 깨뜨리는 문제.
- **동작 경로** | `Tensor`(`DenseTensor`) → `synop-compute` → `synop-math` (`algebra` → `geometry` → `analysis` · `probability` → `math_hierarchy` → `math_domain`) → `synop-dist` / `synop-nn` (`BoundModule`) → `synop-framework` (`DomainGuardCallback`)
- **핵심 보증** | 단방향 DAG로 영역 충돌을 차단하고, `MathTensor<S>` · `AnalyticScope` · `MathDomainController` · `VerifiedGrads`가 신경망 텐서의 공리·수치·기하 불변식을 일괄 통제하며, 핵심 공리 41개 정리를 Lean 4(`0 sorry`)로 기계 검증했습니다.
:::

---

## 1. 왜 `Tensor` 상속 대신 단방향 수학 DAG인가?

전통적인 프레임워크는 `Tensor`가 다차원 배열이자 계산 그래프 노드(`grad_fn`, `retain_graph`) 역할까지 겸합니다. 이 구조는 1계 역전파에는 편리하지만, 고계 미분(JVP/HVP/$k$차 도함수), 적분(Quadrature/ODE), 리 군(`SO(3)`/`SE(3)`), 리만 다양체(`Birkhoff`/`Sphere`/`Simplex`)를 결합하려 할 때 예외 플래그가 누적됩니다.

SynOP은 공개 체계를 **`Tensor`(연산 충돌을 중재하는 최상위 추상화)** 와 **`TensorType`(`Dense` | `Sparse(CSR/COO/CSC/BSR)` | 확장용 `Custom`)** 두 가지로 단순화하고, 새 텐서 타입 확장 시에는 128B 고정 ABI 디스크립터(`TensorMeta` · `TensorDescriptor`)로 편입되도록 설계했습니다. 그 위에 수학 5대 영역(**`1. Algebra → 2. Geometry → 3. Analysis → 4. Probability → 5. Optimization`**)을 **공리적 단방향 의존 순서(DAG)**로 분리합니다.

![SynOP 전체 6계층 및 5대 수학 영역 아키텍처](../../assets/diagrams/synop_overall_architecture.png)

| 순서 | 수학 영역 | 선행 영역이 필요한 공리적 이유 |
| :---: | :--- | :--- |
| **1** | **Algebra (대수)** | 거리·미분 없이 연산 규칙($+, \times$, 군·환·체·선형사상·접기)만 정의하는 가장 기초 구조 |
| **2** | **Geometry (기하)** | 대수적 벡터공간 위에 계량 텐서($g_{ij}$)와 다양체(`Manifold`/`SpaceSpec`)를 얹어 길이·각도·곡률 정의 |
| **3** | **Analysis (해석)** | 기하적 거리·공간 위에서 극한·미분(`Tape`/Dual)·적분·ODE/PDE 정의 (**유일하게 자동미분 활성화**) |
| **4** | **Probability (확률·정보)** | 해석학적 적분·측도 위에서 기댓값($\int x\,dP$), 엔트로피, KL/JSD 발산 정의 |
| **5** | **Optimization (수치·최적화)** | 확률 손실(4)을 미분(3)해 다양체 접공간(2)으로 투영하고 대수 연산(1)으로 파라미터 안전 갱신 |

```mermaid
flowchart TD
    L0["L0/L1: synop-dtype · synop-compute (순수 DenseTensor · 멀티-DType · MutKey)"]
    A["Branch 1: synop-math::algebra/<br/>finite_field (GF(p)/ModRing/CRT) · lie_groups (SO3/SE3) · linear (Cholesky/LU/QR/Eigen)"]
    G["Branch 2: synop-math::geometry/<br/>metric (Signature/PD) · exterior (Wedge/Hodge) · curvature (Riemann/Ricci/Sectional) · manifolds (Sphere/Simplex/Birkhoff/PoincareBall/Stiefel)"]
    AN["Branch 3: synop-math::analysis/<br/>domain · norms · measure · pde_ops (Grad/Jac/Hess/Curl) · solvers (Adaptive Simpson/Secant/Bisection) · Tape/Differential"]
    PR["Branch 4: synop-math::probability/<br/>distributions (Categorical/Normal/Dirichlet · ln_gamma/digamma/erf) · information (KL/JS/Wasserstein1D/MI) · ProbabilityEngine"]
    H["math_hierarchy/<br/>MathSpace (Algebraic/Metric/Riemannian/Measure/Probability) · MathEngine (5개 브랜치 완결) · MathBridge (SO3 Exp / KernelLift / Fourier)"]
    D["math_domain/<br/>MathTensor&lt;S&gt; · AnalyticScope · MathDomainController"]
    UP["상위 레이어 연결<br/>L1.5 synop-dist (DistributedTensorController) · L4 synop-nn (BoundModule) · L6 synop-framework (DomainGuardCallback)"]

    L0 --> A & G & AN & PR
    A -->|"Cholesky / Eigen / Householder QR"| G
    G -->|"Manifold / Simplex Duchi"| AN
    A & G & AN & PR --> H --> D --> UP
```

---

## 2. `synop-math` 내부 모듈 구조 및 런타임 4대 결합 통로

Layer 3 크레이트 **`synop-math`**(`#![forbid(unsafe_code)]`, 외부 수학 크레이트 0개)는 순수 `DenseTensor` 위에 수학 영역을 엄밀히 분리하되, 런타임에서는 아래 **4개의 명시적 통로**로만 상호작용합니다.

1. **수직 도구 호출 (`geometry → algebra`, `analysis → geometry`)**: `MetricTensor`의 양정치성·민코프스키 부호수 판정은 `algebra::linear`의 Cholesky/Jacobi Eigen을, `StiefelManifold` 직교 사영은 `householder_qr`을 직접 호출합니다.
2. **교차 영역 브리지 (`MathBridge<Src, Dst>` + `MathTensor::lift_via`)**: 서로 다른 수학 영역 간 이동은 상속 트리를 섞지 않고 `So3ExpBridge`($\mathfrak{so}(3) \to SO(3)$), `FourierBridge`(Parseval 에너지 보존 유니타리 DFT/IDFT), `KernelLiftBridge`(Theta-Lift형 적분 커널)를 통해 출발·도착 공리를 함께 검증하며 수행합니다.
3. **해석학 스코프 × 기하 업데이트 루프 (`AnalyticScope` ↔ `RiemannianSpace`)**: 일반 `DenseTensor` 밖에서는 `Differential`이 꺼져 있으며, `AnalyticScope` 안에서만 VJP/JVP/$k$차 도함수가 활성화됩니다. 이산 대수(`MathBranch::Algebra`)는 `AnalyticScope` 진입 시 즉시 차단되며, 연속 다양체 텐서는 추출된 `Differential`을 `riemannian_step_from_diff`로 넘겨 다양체 위에서 갱신됩니다.
4. **이기종 다중 공간 제어 (`MathDomainController` → L1.5 / L4 / L6)**:
   - **L1.5 (`synop-dist`)**: `ShardedParamSpec::with_riemannian`으로 `PoincareBall`·`StiefelManifold` 등 모든 `RiemannianSpace`를 멀티-GPU 샤드 단위로 감사·복구합니다.
   - **L4 (`synop-nn`)**: 통합 `Layer`(단일 `forward(&mut self, ctx: &mut ExecCtx, x)` + 선택적 커스텀 `backward_fn`)와 `Parameter::on_space`로 파라미터별 수학 공간을 내재하고, `BoundModule::new_with_module_domains` · `train_step_riemannian`으로 매 스텝 리만 업데이트와 사후 공리 감사를 완결합니다.
   - **L6 (`synop-framework`)**: `DomainGuardCallback`이 학습 루프 `StepEnd`마다 `DomainAuditReport`를 검사해 자동 사영 복구 또는 복구 불가 시 조기 중단(`StopTraining`)을 실행합니다.

---

## 3. L4 `Layer` vs `Module`: 단일 `forward`, 선택적 커스텀 `backward_fn`, `Parameter.space`

SynOP L4(`synop-nn`)는 PyTorch처럼 파라미터를 소유하는 `nn.Module`과 순전파·역전파를 통제하는 `autograd.Function`을 두 클래스로 분리하지 않고, 또한 "일반 레이어"와 "수학인식 레이어"를 별도 클래스로 중복 증식시키지 않습니다.

| 구분 | **`Layer` (원자적 사상 $f_\theta : \mathcal{X} \to \mathcal{Y}$)** | **`Module` (조합 · 통제 경계)** |
| :--- | :--- | :--- |
| **본질** | 단일 연산 단위 (`Linear`, `Embedding`, `RmsNorm`, 커스텀 레이어) | `Layer`·자식 `Module` 합성(`LayerSeq`/`Sequential`) + 실행·공리 경계(`BoundModule`) |
| **순전파 통일** | **`forward(&mut self, ctx: &mut ExecCtx, x: ExecTensor)` 단 1개** — 추론(`infer`), LoRA 어댑터(`infer_with_overlay`), 학습(`train`)을 `ExecCtx` 하나로 통합 | `ExecCtx`를 열어 하위 `Layer`에 전파 |
| **역전파 통제** | 기본값(`backward_fn() == None`)은 `Tape` 자동미분; **`backward_fn()` + `forward_and_save()` 오버라이드 시** `dispatch_layer`가 레이어 전체를 단일 `Tape::register_boundary`(`CustomVjp`)로 자동 등록 | `into_backward` 소비형 역전파 실행, 부모–자식 경계(적분/ODE/체크포인팅/파이프라인) 연결 |
| **수학 공간 위치** | 내부 **`Parameter::on_space(space)`** 가 직접 소유 (기본값: 유클리드 자유 공간, 별도 래퍼 불필요) | 하위 `Layer::domain_specs()`를 자동 수집해 `MathDomainController`로 공리 감사·리만 스텝 집행 |

---

## 4. 영역 간 4대 충돌 방지 규칙

| 충돌 지점 | SynOP의 해결 규칙 |
| :--- | :--- |
| **① `Domain`(집합) vs `Manifold`(다양체) 중복** | `Domain`은 기저 집합(`contains`, 유클리드 사영, Lebesgue 부피), `Manifold`는 그 위의 접공간·계량·리트랙션(`tangent_project`, `retract`, `vector_transport`)으로 역할 분리 |
| **② 유클리드 모멘텀 vs 다양체 이동** | `Manifold::vector_transport(x_next, v)`로 접벡터 수송 경로를 명시하고, 다양체 파라미터는 `Intrinsic` 리만 스텝으로 분리 |
| **③ 내재적 제약 vs 매개변수화 이중 적용** | `SpaceSpec` 3모드 고정: `Free`(자유/매개변수화) · `Projected(Domain)`(경계 사영) · `Intrinsic(Manifold)`(다양체 내재 갱신) |
| **④ 수치 붕괴 책임 경계** | 모든 수학 계층이 `ComputeError::NonFinite` / `InvalidArgument`를 반환하고, 최종 스텝 차단은 `AnalysisEngine`의 `VerifiedGrads`가 단일 관문으로 통제 |

---

## 5. 5대 수학 엔진 체계 (`MathEngine`)

- **`AlgebraEngine` (`Algebra`, `supports_differential = false`)**: `MorphismSpec` 합성 호환성 검증, `SO(3)`/`SE(3)`·선형층 아핀 폴딩, 군 등변성 검증
- **`GeometryEngine` (`Geometry`, `supports_differential = false`)**: 리만·리치·단면 곡률 계산 및 다양체(`Sphere`, `Simplex`, `Birkhoff`, `PoincareBall`, `StiefelManifold`) 사영
- **`AnalysisEngine` (`Analysis`, `supports_differential = true`)**: `AnalyticScope` 기반 VJP/JVP/$k$차 도함수(`Differential`), 적응형 Simpson·Gauss-Legendre·MonteCarlo 적분, RK4 ODE, 4차 중앙차분 `gradient_fd`/`jacobian_fd`/`hessian_fd`/`curl_3d`, `VerifiedGrads` 단일 패스 유한성 차단
- **`ProbabilityEngine` (`Probability`, `supports_differential = false`)**: `Categorical`/`Normal`/`Dirichlet` 분포, 고정밀 `ln_gamma`/`digamma`/`erf_f64`, KL/JS/1D Wasserstein/상호정보량 및 배치 `DenseTensor` 로짓 엔트로피·KL·JS 계산
- **`OptimizationEngine` (`Optimization`, `supports_differential = false`)**: 리만 경사 스텝 및 12종 퓨즈드 옵티마이저 오케스트레이션

---

## 6. Lean 4 형식 검증 (`verification/math_domains/`, 41개 정리 · `0 sorry`)

핵심 수학 공리와 도메인 제어 불변량은 **Lean 4 v4.33.1**로 기계 검증되었습니다(`0 sorry`, `0 custom axiom`):

| 검증 파일 | 검증 범위 | 정리 수 |
| :--- | :--- | :---: |
| `AlgebraProofs.lean` | $\mathbb{Z}/m\mathbb{Z}$ 가환환·역원, CRT 유일성, $\mathfrak{so}(3)$ `hat` 반대칭성·고정축 | 9 |
| `GeometryProofs.lean` | 외적 반대칭·교대성, 3D 호지 쌍대 $\star(u \wedge v) = u \times v$ 및 직교성, 4-인덱스 리만 곡률 반대칭성, 구면 접공간 직교성 | 7 |
| `AnalysisProofs.lean` | 구간 사영 소속·멱등성, $L_1$ 거리 공간 공리(삼각부등식), 이차함수 1·2차 중앙차분 정확성 | 10 |
| `ProbabilityProofs.lean` | 확률 심플렉스 단순 덧셈 공리 위반(`raw_add_violates_simplex`), 볼록 결합 닫힘, JS 대칭성·KL/JS 비음성 | 7 |
| `MathDomainProofs.lean` | 단방향 DAG 비순환성(`architecture_dag_acyclic`), `Geometry`의 `Analysis` 비의존성, 대수 영역 미분 차단, `MathTensor`/`MathBridge` 공리 보존 | 8 |

---

## 7. 6개 호스트 언어 동일 지원

핵심 대수·기하·해석 연산은 Rust 코어(`synop-math`, `#![forbid(unsafe_code)]`)를 단일 소스로 하여 Python(PyO3), C99 ABI(`synop-ffi`, 17개 신규 심볼), TypeScript(Node-API v9), C++20(`math_engines.hpp`), C#/.NET/Unity(`MathEngines.cs`), Java 23 Panama FFM(`NativeMathEngines.java`)에 일관되게 노출됩니다.

---

## 관련 문서

- [수학 엔진으로 신경망 텐서 통제하기](../tutorials/recipes/math-engines-algebra-geometry-analysis.html)
- [다양체 제약 학습(mHC)과 TensorController 실시간 통제](../tutorials/recipes/space-aware-mhc-and-tensor-controller.html)
- [04. 자동미분 · 적분과 학습 루프 (AnalysisEngine)](../tutorials/basics/04-autograd-and-training-loop.html)
