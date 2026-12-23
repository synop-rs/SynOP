# 대수 · 기하 · 해석학 단방향 DAG와 텐서 컨트롤 아키텍처

:::tldr
- **해결하는 문제** | `Tensor`에 `retain_graph`를 억지로 상속시켜 1계 역전파에 갇히는 한계, 수학 영역 간 이름 중복·순환 의존, 유클리드 옵티마이저가 다양체·정의역 제약을 깨뜨리는 문제.
- **동작 경로** | `Tensor`(`TensorType`) → `compute` → `algebra` → `geometry` → `analysis`(`AnalysisEngine`) → `nn.functional` → `nn.Module` × `TensorController`
- **핵심 보증** | 단방향 DAG로 영역 충돌을 차단하고, `SpaceSpec`(`Free` / `Projected` / `Intrinsic`)과 `VerifiedGrads`가 신경망 텐서의 수치·기하 불변식을 일괄 통제합니다.
:::

---

## 1. 왜 `Tensor` 상속 대신 단방향 수학 DAG인가?

전통적인 프레임워크는 `Tensor`가 다차원 배열이자 계산 그래프 노드(`grad_fn`, `retain_graph`) 역할까지 겸합니다. 이 구조는 1계 역전파에는 편리하지만, 고계 미분(JVP/HVP/$k$차 도함수), 적분(Quadrature/ODE), 리 군(`SO(3)`/`SE(3)`), 리만 다양체(`Birkhoff`/`Sphere`/`Simplex`)를 결합하려 할 때 예외 플래그가 누적됩니다.

SynOP은 공개 체계를 **`Tensor`(연산 충돌을 중재하는 최상위 추상화)** 와 **`TensorType`(`Dense` | `Sparse(CSR/COO/CSC/BSR)` | 확장용 `Custom`)** 두 가지로 단순화하고, 새 텐서 타입 확장 시에는 128B 고정 ABI 디스크립터(`TensorMeta` · `TensorDescriptor`)로 편입되도록 설계했습니다. 그 위에 수학 영역을 **순환 없는 단방향 DAG**로 분리합니다.

```mermaid
flowchart TD
    T["Layer 0: Tensor (다차원 배열 · TensorType)<br/>compute (원자적 배열 커널)"]
    A["Layer 1: algebra<br/>PrimeField GF(p) · ModRing · SO(3) · SE(3) · AlgebraEngine"]
    G["Layer 2: geometry<br/>MetricTensor · Christoffel · Ricci/Scalar 곡률 · Wedge · Manifold"]
    AN["Layer 3: analysis<br/>Domain(Set) · Norm · Measure · AnalysisEngine (VJP/JVP/적분/ODE/해법기)"]
    NN["Layer 4: nn.functional (compute 승계) → nn.Module<br/>Parameter.space (SpaceSpec) × TensorController"]

    T --> A --> G --> AN --> NN
```

---

## 2. 영역 간 4대 충돌 방지 규칙

| 충돌 지점 | SynOP의 해결 규칙 |
| :--- | :--- |
| **① `Domain`(집합) vs `Manifold`(다양체) 중복** | `Domain`은 기저 집합(`contains`, 유클리드 사영, Lebesgue 부피), `Manifold`는 그 위의 접공간·계량·리트랙션(`tangent_project`, `retract`, `vector_transport`)으로 역할 분리 |
| **② 유클리드 모멘텀 vs 다양체 이동** | `Manifold::vector_transport(x_next, v)`로 접벡터 수송 경로를 명시하고, 다양체 파라미터는 `Intrinsic` 리만 스텝으로 분리 |
| **③ 내재적 제약 vs 매개변수화 이중 적용** | `SpaceSpec` 3모드 고정: `Free`(자유/매개변수화) · `Projected(Domain)`(경계 사영) · `Intrinsic(Manifold)`(다양체 내재 갱신) |
| **④ 수치 붕괴 책임 경계** | 모든 수학 계층이 `ComputeError::NonFinite` / `InvalidArgument`를 반환하고, 최종 스텝 차단은 `AnalysisEngine`의 `VerifiedGrads`가 단일 관문으로 통제 |

---

## 3. 두 엔진의 직교 역할 (`AlgebraEngine` × `AnalysisEngine`)

- **`AlgebraEngine` (실행 전 — 구조 · 합성 · 대칭)**:
  - `MorphismSpec` 합성 호환성 검증(`verify_composition`)
  - 연속 `SO(3)`/`SE(3)` 체인 및 연속 `nn.Linear` 아핀 폴딩(`fold_sequential_linears`)
  - 군 등변성 검증(`check_so3_equivariance`)
- **`AnalysisEngine` (실행 중 — 미적분 · 수치 · 공간 갱신)**:
  - VJP / JVP / $k$차 도함수, Gauss-Legendre·Simpson·MonteCarlo 적분, RK4 ODE, 라플라시안·발산, Banach 부동점·Newton 해법기
  - `VerifiedGrads` 단일 패스 유한성 차단 + `SpaceSpec` 기반 Space-Aware 옵티마이저 스텝
- **`TensorController` (실시간 감시 · 개입)**:
  - `audit()`로 모델 전체 파라미터의 유한성·노름·`SpaceSpec` 이탈을 점검하고, `enforce_spaces()` / `controlled_step()`으로 자동 복구합니다.

---

## 4. 6개 호스트 언어 동일 지원

핵심 대수·기하·해석 연산은 Rust 코어(`synop-autograd`, `#![forbid(unsafe_code)]`)를 단일 소스로 하여 Python(PyO3), C99 ABI(`synop-ffi`, 17개 신규 심볼), TypeScript(Node-API v9), C++20(`math_engines.hpp`), C#/.NET/Unity(`MathEngines.cs`), Java 23 Panama FFM(`NativeMathEngines.java`)에 일관되게 노출됩니다.

---

## 관련 문서

- [수학 엔진으로 신경망 텐서 통제하기](../tutorials/recipes/math-engines-algebra-geometry-analysis.html)
- [다양체 제약 학습(mHC)과 TensorController 실시간 통제](../tutorials/recipes/space-aware-mhc-and-tensor-controller.html)
- [04. 자동미분 · 적분과 학습 루프 (AnalysisEngine)](../tutorials/basics/04-autograd-and-training-loop.html)
