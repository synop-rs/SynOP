# 02. Neural Network, JIT & General Introspection Platform (`synop-nn` · `synop-inspect`)

> **Status**: Design Frozen (Baseline v1.0)
> **Diagrams**: [02-jit-and-probe-weaving.puml](diagrams/02-jit-and-probe-weaving.puml) · [02-inspect-platform-class.puml](diagrams/02-inspect-platform-class.puml) · [02-realtime-grad-param-inspection.puml](diagrams/02-realtime-grad-param-inspection.puml)

## 1. Layer 3a: `synop-nn` (Path-Addressed Modules · Dual Autograd · SSA IR & JIT)

### 1.1 정형 경로 주소 체계 (`PathRegistry`)
모든 파라미터, 그래디언트, 중간 연산 출력은 불변 정형 경로로 인덱싱된다.
- `ParamPath`: `"blocks.12.attn.q_proj.weight"`
- `GradPath`: `"grad::blocks.12.attn.q_proj.weight"`
- `NodePath`: `"blocks.12.attn.sdpa.out"`

`ParamMeta`는 `path`, `shape`, `storage_format`, `master_dtype`, `trainable`, `quant_policy`, `sharding`을 보유한다.

### 1.2 Dual-Mode Autograd & 양자화 학습
- **Reverse-Mode (`VJP`)**: Forward IR을 Augmented Forward + Backward IR로 그래프 변환하며, 각 파라미터의 `GradPath`를 명시적 SSA 노드로 노출한다.
- **Forward-Mode (`JVP`)**: 탄젠트 전파 및 `JVP(VJP(f))` 조합을 통해 전체 행렬 구체화 없이 Hessian-Vector Product($Hv$) 및 레이어 간 Jacobian 스펙트럼을 선형 메모리로 계산한다.
- **QAT(STE) & FP8 Delayed Scaling**: `FakeQuantOp` / `ScaledFp8Op`는 순전파에 저비트 규약을, 역전파에 STE(`Identity` / `Clipped`)를 적용하며, FP8 `amax_history`는 ADR-003에 따라 명시적 `StateSlot`으로 관리한다.
- **Activation Checkpointing**: `CheckpointHint` 경계를 기반으로 메모리 예산에 따라 중간 활성화를 캐싱하거나 역전파 시 재계산(Rematerialization)한다.

### 1.3 Canonical SSA IR & 6단계 JIT 컴파일러 (Frozen Decision G2-Q3)
- **구조적 제어 흐름**: 기본 선형 연산 외에 **`Cond`**, **`Scan/Loop`**, **`DynamicSlice/Scatter`**를 1급 SSA IR 연산자로 포함해 StableHLO/PyTorch 번역 및 SSM/Decode 루프와 1:1 정합성을 보장한다.
- **GuardKey & Zero-Cost Probe Guarantee**:
  - `GuardKey = (SymbolicShape, StorageFormat, DeviceMesh, ActiveProbeSignature)`
  - `ActiveProbeSignature == Empty`일 때 컴파일된 `ExecutableProgram`은 프로브 관련 분기·오버헤드가 **0%**이다.
- **6단계 파이프라인**:
  1. Trace / External IR Capture (`NodePath`/`ParamPath` 메타 보존)
  2. Probe IR Weaving (활성 `ProbePlan` 존재 시 `ValueTap`/`GradTap`/`InterveneOp` 삽입)
  3. Dual-Mode Autograd Transform (`GradTap`을 정확한 $\nabla_W L$ SSA 노드에 바인딩)
  4. Target-Independent Optimization (Constant Folding, CSE, Probe Anchor를 보존하는 DCE)
  5. Fusion & Quantization Lowering (Elementwise Chain, Fused Dequant-GEMM, FP8 ScaledMatMul)
  6. Lowering to L1 `UnifiedProcessor::ExecutableProgram`

---

## 2. Layer 3b: `synop-inspect` (범용 파라미터·그래디언트·활성화·양자화 분석 플랫폼)

특정 기법에 종속되지 않고 **중간 파라미터 행렬의 형상/스펙트럼, 그래디언트 행렬과 동역학, 활성화, 고차 미분, 양자화 민감도를 분석·개입하는 모든 도구를 플러그인(`AnalyzerPlugin`)으로 수용하는 개방형 플랫폼 계층**이다.

### 2.1 4대 표준 분석 도메인
1. **파라미터 행렬 기하학 (`ParamMatrixGeometryAnalyzer`)**: L2 `linalg`의 Exact/Randomized SVD를 재사용해 특이값 스펙트럼, Effective/Stable Rank, Condition Number, 행/열 노름 분포, 직교성 오차($\|W^T W - I\|$), 희소성, Heavy-Tail ESD/Marchenko-Pastur 이탈도, 체크포인트 간 $\Delta W$ 랭크·서브스페이스 회전각을 산출한다.
2. **그래디언트 행렬 & 동역학 (`GradientDynamicsAnalyzer`)**: 역전파 중 `GradTap`으로 채집한 $\nabla_W L$ 행렬 자체의 SVD·Effective/Stable Rank, 레이어별 노름·업데이트 비율($\|\Delta W\|/\|W\|$), 마이크로배치 SNR, 태스크/레이어 간 Gradient Conflict(코사인 유사도), 폭발/소실/NaN 시점을 진단한다.
3. **고차 미분 기하 (`HigherOrderGeometryAnalyzer`)**: L3a `DiffOracle`(JVP+VJP) 기반 레이어 간 Jacobian 스펙트럼/민감도, Hessian Top-k 고유값(Sharpness), 대각/K-FAC 근사 Fisher Information을 계산한다.
4. **활성화 & 양자화 포렌식 (`ActivationAndQuantAnalyzer`)**: Outlier 채널(Kurtosis), Dead/Saturated 뉴런, CKA 표현 유사도, 후보 양자화(`fp8`/`GGUF`/`MXFP`/`CustomFloat`)별 레이어 SQNR 측정 및 L4 `PrecisionMap` 혼합 정밀도 권고안을 생성한다.

### 2.2 개입 및 OOM-Safe 캡처 계약 (Frozen Decisions G2-Q1, G2-Q2)
- **1급 개입 연산 (`InterventionSpec`)**: 순전파 개입(`Patch`, `Steer`, `Clamp`)뿐 아니라 역전파 그래디언트 행렬 정밀 개입(**`GradMask`, `GradProjectOut` — 특정 서브스페이스 투영 제거**)을 `ProbePlan`의 1급 연산자로 지원한다.
- **OOM 방지 `CapturePolicy`**:
  - `OnlineReduce`: 가속기 위에서 즉시 통계/Top-k Randomized SVD만 계산 후 원본 텐서 폐기(기본값).
  - `SampledWindow`: 지정 스텝 간격·선택 레이어만 캡처.
  - `AsyncOffload(CorePartition::Inspect)`: Pinned Ring Buffer로 비동기 D2H 전송 후 격리된 CPU 코어 파티션에서 풀 행렬 포렌식 수행(메인 추론/학습 지연 0).
- **언어 중립 리포트 계약**: 모든 `InspectionReport`는 Rust 구조체이면서 동시에 **Canonical Wire Schema(FlatBuffers + JSON)**로 무손실 직렬화되어 Python·C/C++·Java 도구에서 그대로 소비된다.
