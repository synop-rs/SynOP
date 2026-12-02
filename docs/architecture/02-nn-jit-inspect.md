# 02. Neural Network, JIT & General Introspection Platform (`synop-nn` · `synop-inspect`)

> **Status**: Design Frozen (Baseline v1.1)
> **Diagrams**: [02-jit-and-probe-weaving.puml](diagrams/07-state-activity/puml/02-jit-and-probe-weaving.puml) · [02-inspect-platform-class.puml](diagrams/06-class/puml/02-inspect-platform-class.puml) · [02-realtime-grad-param-inspection.puml](diagrams/05-sequence/puml/02-realtime-grad-param-inspection.puml)

## 1. Layer 3a: `synop-nn` (Path-Addressed Modules · Dual Autograd · SSA IR & JIT/AOT Compiler)

### 1.1 정형 경로 주소 체계 (`PathRegistry`)
모든 파라미터, 그래디언트, 중간 연산 출력은 불변 정형 경로로 인덱싱된다.
- `ParamPath`: `"blocks.12.attn.q_proj.weight"`
- `GradPath`: `"grad::blocks.12.attn.q_proj.weight"`
- `NodePath`: `"blocks.12.attn.sdpa.out"`

`ParamMeta`는 `path`, `shape`, `storage_format`, `master_dtype`, `trainable`, `quant_policy`, `sharding`을 보유한다.

### 1.2 Dual-Mode Autograd & 양자화 학습 연산자
- **Reverse-Mode (`VJP`)**: Forward IR을 Augmented Forward + Backward IR로 그래프 변환하며, 각 파라미터의 `GradPath`를 명시적 SSA 노드로 노출한다.
- **Forward-Mode (`JVP`)**: 탄젠트 전파 및 `JVP(VJP(f))` 조합으로 전체 행렬 구체화 없이 Hessian-Vector Product($Hv$) 및 레이어 간 Jacobian 스펙트럼을 선형 메모리로 계산한다.
- **QAT(STE) & FP8 Delayed Scaling**: `FakeQuantOp` / `ScaledFp8Op`는 순전파에 저비트 규약을, 역전파에 STE(`Identity` / `Clipped`)를 적용하며, FP8 `amax_history`는 명시적 `StateSlot`으로 관리한다.
- **Activation Checkpointing**: `CheckpointHint` 경계를 기반으로 메모리 예산에 따라 중간 활성화를 캐싱하거나 역전파 시 재계산한다.

### 1.3 Canonical SSA IR & 6단계 JIT/AOT 컴파일러
- **구조적 제어 흐름**: `Cond`, `Scan/Loop`, `DynamicSlice/Scatter`를 1급 SSA IR 연산자로 포함해 StableHLO/PyTorch 번역 및 SSM/Decode 루프와 1:1 정합성을 보장한다.
- **이중 코드 산출 (In-Memory JIT & AOT Shared Library)**:
  - **In-Memory JIT**: 런타임에 `ExecutableProgram` 및 `extern "C"` 네이티브 호출 엔트리포인트를 즉시 컴파일·캐싱(Python/Java/C++에서 직접 함수 포인터 호출 가능).
  - **AOT Emitter**: 확정된 SSA IR 그래프를 독립 배포 가능한 네이티브 공유 라이브러리(`.dll` / `.so` / `.dylib`) + C 헤더 심볼로 직접 컴파일.
- **GuardKey & Zero-Cost Probe Guarantee**:
  - `GuardKey = (SymbolicShape, StorageFormat, DeviceMesh, ActiveProbeSignature)`
  - `ActiveProbeSignature == Empty`일 때 프로브 오버헤드는 **0%**이다.

---

## 2. Layer 3b: `synop-inspect` (범용 파라미터·그래디언트·활성화·양자화 분석 플랫폼)

중간 파라미터 행렬의 형상/스펙트럼, 그래디언트 행렬과 동역학, 활성화, 고차 미분, 양자화 민감도를 분석·개입하는 모든 도구를 플러그인(`AnalyzerPlugin`)으로 수용하는 개방형 계층이다.

### 2.1 4대 표준 분석 도메인
1. **파라미터 행렬 기하학 (`ParamMatrixGeometryAnalyzer`)**: L2 `linalg`의 Exact/Randomized SVD를 재사용해 특이값 스펙트럼, Effective/Stable Rank, Condition Number, 행/열 노름 분포, 직교성 오차($\|W^T W - I\|$), 희소성, Heavy-Tail ESD/Marchenko-Pastur 이탈도, 두 파라미터 스냅샷 간 $\Delta W$ 랭크·서브스페이스 회전각을 산출한다.
2. **그래디언트 행렬 & 동역학 (`GradientDynamicsAnalyzer`)**: 역전파 `GradTap`으로 채집한 $\nabla_W L$ 행렬 자체의 SVD·Effective/Stable Rank, 레이어별 노름·업데이트 비율, 마이크로배치 SNR, 그래디언트 충돌(코사인 유사도), 폭발/소실/NaN 시점을 진단한다.
3. **고차 미분 기하 (`HigherOrderGeometryAnalyzer`)**: L3a `DiffOracle`(JVP+VJP) 기반 레이어 간 Jacobian 스펙트럼/민감도, Hessian Top-k 고유값(Sharpness), 대각/K-FAC 근사 Fisher Information을 계산한다.
4. **활성화 & 양자화 포렌식 (`ActivationAndQuantAnalyzer`)**: Outlier 채널(Kurtosis), Dead/Saturated 뉴런, CKA 표현 유사도, 후보 양자화(`fp8`/`GGUF`/`MXFP`/`CustomFloat`)별 레이어 SQNR 측정 및 L4 `PrecisionMap` 혼합 정밀도 권고안을 생성한다.

### 2.2 개입 및 OOM-Safe 네이티브 바이너리 캡처 계약
- **1급 개입 연산 (`InterventionSpec`)**: `Patch`, `Steer`, `Clamp` 및 역전파 그래디언트 정밀 개입(`GradMask`, `GradProjectOut`).
- **OOM 방지 `CapturePolicy`**: `OnlineReduce`(가속기 내 즉시 통계/Top-k SVD) · `SampledWindow` · `AsyncOffload(CorePartition::Inspect)`(Pinned Ring → 격리 CPU 코어).
- **네이티브 바이너리 결과 계약**: 모든 `InspectionReport`는 JSON 직렬화 없이 `#[repr(C)]` 고정 레이아웃 구조체 + 텐서/스펙트럼 배열 뷰(`Arrow C Data Interface` / `TensorDescriptor`)로 Rust·C/C++·Java·Python에 Zero-Copy 노출된다.
