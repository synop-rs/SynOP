# 제6권: 코어 수치 연산, 저비트 양자화, 오토그래드/JIT, 옵티마이저, 분산 병렬화(FSDP2), 과학/GNN/SNN 도메인 및 진단

:::tldr
- **레퍼런스 범위** | 웹 검색으로 교차 검증된 **74편의 연구 논문**을 `synop-dtype`, `synop-compute`, `synop-math`, `synop-tensor`, `synop-graph`, `synop-dist`, `synop-nn`, `synop-serve`, `synop-inspect`, `synop-io`, `synop-translate`(및 `synop-hal` 경계 포함) 전역의 **488여 개 실제 Rust 구현 객체**에 1:1로 매핑한 논문-구현 백과사전입니다.
- **무근사 엔지니어링** | 순수 Rust `#![no_std]`/`#![forbid(unsafe_code)]` IEEE-754 SoftFloat 및 26종 내장 양자화 코덱(`MXFP4`/`MXFP6`/`MXFP8`, `NVFP4`, `NF4`, `AWQ`, `GPTQ`, `BitNet b1.58`, `HQQ`, `GGUF` K/I-quant, `TurboQuant`/`QJL`), 네이티브 CUTLASS 3.x CuTe 레이아웃/스위즐 + 조립형 PVT/EVT 방문자 트리 + SubCubic-LLM Strassen–Winograd 엔진(`arXiv:2612.40290`), 결정론적 `Philox4x32` PRNG, 이중 모드 오토그래드(`Tape`, `DualTensor`, 정적 SSA `IrGraph` + 범용 DAG 퓨전 + CUDA Graph), 13종 옵티마이저 + 9종 스케줄러, 런타임 `dlopen` `libnccl.so.2` 기반 FSDP2/2D HSDP 및 5D LLM 집합 통신, GNN/SNN/SciML 모듈, 스펙트럼/야코비안/CKA/SQNR 진단, 제로-피클 `mmap` I/O, 허브-앤-스포크 가중치 대수를 망라합니다.
- **엄격한 근거 검증 및 범위 투명성** | 본 문서의 모든 식별자, 모듈 경로, 바이트 레이아웃 및 상수는 실제 Rust 소스 코드에서 직접 검증하였습니다. 별도 독립 struct로 구현되지 않은 비교 문헌(`Shampoo`, `SOAP`, `Schedule-Free`, `KAN`)은 존재하지 않는 타입을 지어내지 않고, 실제 구현 프리미티브(`Muon`, `Lbfgs`, `Sam`, `LrScheduler`, `Fno2dBlock`, `NeuralOdeAdjoint`, `ImplicitIftSolver`, `pinn_pde_derivatives`)와의 아키텍처적 대비로 명확히 서술합니다.
:::

---

## 아키텍처 개요: 논문에서 기판 객체로의 계층 매핑

SynOP은 외부 의존성 없는 비트 수준 수치 기판(`synop-dtype`)과 OS/하드웨어 추상화 계층(`synop-hal`)에서 출발하여 순수 수학(`synop-math`), 텐서 선형대수(`synop-tensor`), 정적 컴파일러(`synop-graph`), 분산 병렬화(`synop-dist`), 도메인 신경망(`synop-nn`), 읽기 전용 진단(`synop-inspect`), 제로-카피 I/O(`synop-io`), 프레임워크 간 변환(`synop-translate`)에 이르는 엄격한 비순환 계층 구조를 따릅니다.

```mermaid
flowchart LR
    subgraph M["수학적 기초 (synop-math / synop-dtype)"]
        M1["SoftFloat 및 비트 수치 (FloatSpec / GenericSoftFloatEngine / Fp8Codec / Philox4x32)"]
        M2["양자화 코덱 (Mxfp4Codec / Nvfp4TwoLevelCodec / Nf4DoubleQuantCodec / AwqInt4Codec / GptqInt4Codec / BitNet158Codec / TurboQuantCodec)"]
        M3["타입스테이트와 안전성 (FiniteF32 / UnitIntervalF32 / TypedTensor / DeviceNumericStatus / VerifiedGrads)"]
        M4["기하 및 확률론 (Manifold / PoincareBall / StiefelManifold / SO3 / SE3 / AnalysisEngine / Dirichlet)"]
    end

    subgraph L["수치 연산, 선형대수 및 SubCubic 연산 (synop-compute / synop-tensor / synop-hal)"]
        L1["정확 분해 엔진 (ExactDecompositionEngine / CusolverDnVTable / CudaLinalgBackend)"]
        L2["행렬 함수 (matrix_exp Pade-13 / matrix_sqrt_spd / newton_schulz_orthogonalize)"]
        L3["크릴로프 및 무작위 스펙트럼 (KrylovIterativeSolver / gpu_dot_f32 / RandomizedSpectralEngine)"]
        L4["희소 및 공간 프리미티브 (CooMatrix / CsrMatrix / knn_search / radius_search / scatter_reduce)"]
        L5["CUTLASS 3.x CuTe, EVT 및 SubCubic-LLM (CuteLayout / SwizzleAtom / EvtPlan / SubCubicPlan / SubCubicCommQueue / SubCubicWeightKvController)"]
    end

    subgraph G["오토그래드, JIT, 옵티마이저 및 분산 (synop-graph / synop-math / synop-dist)"]
        G1["이중 모드 오토그래드 및 SSA IR (Tape / DualTensor / IrGraph / GraphTracer / checkpoint)"]
        G2["컴파일러 및 계층형 JIT (general_fusion_pass / MemoryPlanner / GraphExecutor / TieredJitEngine / SynopModelContainer)"]
        G3["옵티마이저 및 스케줄러 (AdamW / Muon / Lion / Adafactor / Lbfgs / Sam / AsyncGradOffloader / CosineWarmupScheduler)"]
        G4["분산 및 FSDP2 (DTypeCompatibilityResolver / DeviceMesh / DTensor / FullyShardedModel / RingAttentionCp / ZeroBubblePpSchedule / DualPipeSchedule)"]
    end

    subgraph D["GNN, SNN, 과학 ML 및 초기화 (synop-nn / synop-math)"]
        D1["그래프 신경망 (GcnConv / GatV2Conv / GraphSageConv / GinConv / MpnnEdgeConv / RGcnConv / GraphTransformerGpsBlock)"]
        D2["스파이킹 및 뉴로모픽 (PlifNeuron / AlifNeuron / AelifNeuron / IzhikevichNeuron / BitPackedSpikeLinear / EpropLinear / SpikformerBlock)"]
        D3["과학 ML 및 음함수 계층 (SpectralConv2d / Fno2dBlock / TttLinearBlock / NeuralOdeAdjoint / ImplicitIftSolver / pinn_pde_derivatives)"]
        D4["가중치 초기화 (xavier_uniform / kaiming_normal / orthogonal Haar-QR / trunc_normal)"]
    end

    subgraph I["진단, I/O 및 변환 (synop-inspect / synop-io / synop-translate)"]
        I1["스펙트럼 및 그레디언트 프로브 (JacobianLens / GradientChecker / NormChecker / DiagnosticsSuite / HessianSpectrumProbe)"]
        I2["포렌식 및 기하 분석 (ActivationDistributionProbe / RepresentationSimilarityProbe / QuantSensitivityForensics / ParamMatrixSpectralAnalyzer)"]
        I3["제로-피클 I/O 및 변환 허브 (MmapFile / GgufFile / deserialize_safetensors / SynopTranslationHub / WeightTranslator)"]
    end

    M1 --> L1
    M2 --> L1
    M3 --> G1
    M4 --> L2
    M4 --> D3
    L1 --> G3
    L2 --> G3
    L3 --> I1
    L4 --> D1
    L5 --> G4
    G1 --> G2
    G2 --> G4
    G3 --> G4
    G4 --> D1
    G4 --> D2
    G4 --> D3
    D4 --> D1
    D4 --> D2
    D4 --> D3
    M2 --> I2
    G1 --> I1
    D1 --> I1
    D3 --> I1
    I2 --> I3
```

---

## 제1부: 코어 수치 연산, 타입스테이트 안전성, SoftFloat, 저비트 양자화 및 카운터 기반 PRNG

핵심 크레이트: `crates/synop-dtype/src/` (`#![no_std]`, `#![forbid(unsafe_code)]`, 외부 의존성 0개, `libm` 미사용), `crates/synop-hal/src/core/types.rs`, `crates/synop-compute/src/`, `crates/synop-dist/src/dtype_compat.rs`.

### 1.1 IEEE-754 파라미터화 SoftFloat, 복소수 연산 및 저장 포맷

**논문 인용**
- **R. L. Smith (1962)**, *"Algorithm 116: Complex division"*, *Communications of the ACM*, 5(8):435.

**핵심 수학적 정식화**
IEEE-754 지수 경계 부근에서 복소수 나눗셈 $\frac{a + bi}{c + di}$를 수행할 때 중간 제곱항 $c^2 + d^2$의 오버플로우·언더플로우를 방지하기 위해, Smith 알고리즘은 $|c| \ge |d|$ 여부로 분기합니다.
$$
r = \frac{d}{c}, \quad \text{denom} = c + d \cdot r, \quad \frac{a + bi}{c + di} = \frac{a + b r}{\text{denom}} + i \frac{b - a r}{\text{denom}} \quad (|c| \ge |d|)
$$
$|d| > |c|$인 경우에는 대칭적으로 $r = c / d$를 사용하여 제곱 연산 없이 전 구간에서 수치 안정성을 확보합니다.

총 비트 폭 $W$, 부호 비트 $S \in \{0, 1\}$, 지수 폭 $E$, 가수 폭 $M$, 바이어스 $B$로 정의되는 임의의 미니플로트(minifloat)는 정규수에 대해 $(-1)^s \cdot 2^{e - B} \cdot (1 + m \cdot 2^{-M})$, 비정규수에 대해 $(-1)^s \cdot 2^{1 - B} \cdot (m \cdot 2^{-M})$으로 디코딩되며, 정확 반올림(tie-to-even), 이중 반올림 면역(round-to-odd), Philox 기반 확률적 반올림(stochastic rounding)을 지원합니다.
$$
\mathrm{SR}(x) = \begin{cases} \lceil x \rceil_q & \text{확률 } \frac{x - \lfloor x \rfloor_q}{\lceil x \rceil_q - \lfloor x \rfloor_q} \\ \lfloor x \rfloor_q & \text{그 외.} \end{cases}
$$

**객체별 상세 분석**
- **`StorageFormat`** (`crates/synop-dtype/src/format.rs`): 밀집 스칼라(`Dense(ScalarDType)`), 컴팩트 커스텀 부동소수점(`CompactFloat(CompactFloatSpec)`), 내장 블록 양자화(`Quant(QuantScheme)`), 외부 확장 양자화 코덱(`CustomQuant(CustomQuantId)`)을 하나로 통합하는 8바이트 `Copy` 서술자입니다.
- **`ScalarDType`** (`crates/synop-dtype/src/format.rs`): 1바이트 NonZero 니치 최적화된 `enum`으로, 부동소수점(`F64`, `F32`, `F16`, `BF16`, `TF32`, `F128`), 9종 FP8(`F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ`), 서브바이트 부동소수점(`F6E3M2`, `F6E2M3`, `F4E2M1`), 복소수(`Complex64`, `Complex128`, `Complex256`), 부호/무부호 정수(`I64`–`I4`, `U64`–`U4`), `Bool`까지 총 **33종 스칼라 포맷**을 정의합니다. `size_of::<Option<ScalarDType>>() == 1` 불변식을 컴파일 타임에 보장합니다.
- **`CompactFloatSpec`** (`crates/synop-dtype/src/format.rs`): 힙 할당 없이 임의의 커스텀 부동소수점 레이아웃을 비트 패킹하는 4바이트 `NonZeroU32` 서술자입니다.
- **`CustomQuantId`** (`crates/synop-dtype/src/format.rs`): `CustomQuantRegistry`에 등록된 외부(out-of-tree) 양자화 코덱을 인덱싱하는 2바이트 타입 핸들입니다.
- **`AccumulationPolicyTable`** (`crates/synop-dtype/src/format.rs`): `(input_dtype, weight_dtype)` 쌍에 대해 안전한 최소 누산기 폭(예: `F16`/`BF16`/`FP8` -> `F32`, `F64` -> `F64`)을 매핑하는 컴파일 타임 정책 테이블로, 저정밀 내적의 치명적 소거(catastrophic cancellation)를 방지합니다.
- **`FloatSpec`**, **`GenericSoftFloatEngine`**, **`RoundingMode`**, **`OverflowPolicy`**, **`ZeroPolicy`**, **`NanEncoding`** (`crates/synop-dtype/src/softfloat.rs`): `FloatSpec`은 10개 속성을 담은 16바이트 선언적 포맷 명세이며, `GenericSoftFloatEngine`은 `libm` 없이 순수 정수 비트 연산으로 `encode_f64`/`decode_to_f64`를 수행합니다. 5종 `RoundingMode`(`TowardZero`, `NearestEven`, `TiesAway`, `RoundToOdd`, `Stochastic(PhiloxKey)`)를 지원하여 CPU·CUDA·ROCm·Metal·WASM 간 비트 동일(bit-exact) 결과를 보장합니다.
- **`ScalarCodec`**, **`ComplexScalar`**, **`F16`**, **`BF16`**, **`TF32`**, **`Complex64`**, **`Complex128`**, **`F128`**, **`Complex256`** (`crates/synop-dtype/src/scalar.rs`): 원시 비트 표현을 감싸는 제로-코스트 뉴타입으로, `ComplexScalar`는 Smith Algorithm 116 나눗셈과 스케일드 hypot(`abs`)을 구현하며, 경직(stiff) ODE 및 불량 조건(ill-conditioned) 고유값 솔버를 위한 소프트웨어 4배정밀 `F128`·`Complex256`까지 제공합니다.

---

### 1.2 FP8 포맷 및 분기 없는 SWAR 검증

**논문 인용**
- **P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu & H. Wu (NVIDIA, Arm, Intel, 2022)**, *"FP8 Formats for Deep Learning"*, `arXiv:2209.05433`.

**핵심 수학적 정식화**
Micikevicius 외는 딥러닝 학습과 추론을 위해 상호 보완적인 두 가지 8비트 부동소수점 포맷을 표준화합니다.
- **E4M3FN** (부호 1, 지수 4, 가수 3, 바이어스 7, 유한 전용, 최대 정규수 $448.0$, NaN=`0x7F`/`0xFF`): 순전파 활성화와 가중치의 가수 정밀도를 우선시합니다.
- **E5M2** (부호 1, 지수 5, 가수 2, 바이어스 15, IEEE Inf/NaN 포함, 최대 정규수 $57{,}344.0$): 역전파 그레디언트에 맞춰 FP16과 동일한 지수 동적 범위를 확보합니다.

**객체별 상세 분석**
- **`Fp8Codec`** (`crates/synop-dtype/src/fp8.rs`): `encode_f32`, `decode_f32`, `is_nan` 및 슬라이스 배치 변환을 제공하는 공통 트레이트로, 포맷당 256엔트리 L1 캐시 상주 `DECODE_LUT: [f32; 256]`($1\text{ KiB}$)을 컴파일 타임에 생성하여 디코딩 분기 예측 실패를 제거합니다.
- **`F8E4M3FN`**, **`F8E5M2`**, **`F8E4M3FNUZ`**, **`F8E5M2FNUZ`**, **`F8E8M0FNU`**, **`F8E5M3FNU`**, **`F8E3M4`**, **`F8E4M3`**, **`F8E4M3B11FNUZ`** (`crates/synop-dtype/src/fp8.rs`): NVIDIA Hopper/Ada/Blackwell(`E4M3FN`, `E5M2`), AMD MI300 CDNA3 음의 영 제거 포맷(`E4M3FNUZ`, `E5M2FNUZ`), OCP MX 공유 지수 스케일(`E8M0FNU`), Graphcore/Gaudi(`E4M3B11FNUZ`)를 모두 포괄하는 9종 FP8 구현체입니다.
- **`swar_has_nan_u64`** (`crates/synop-dtype/src/fp8.rs`): `u64` 1워드에 패킹된 8개 FP8 원소의 NaN 여부를 캐리 없는 비트마스크로 한 번에 판별하는 분기 없는 8-레인 SWAR 검출기입니다.

---

### 1.3 컴파일 타임 타입스테이트, 유한 도메인 및 하드웨어 DType 가드

**핵심 시스템 정식화**
IEEE-754 하드웨어 연산기는 `0 / 0`이나 지수 오버플로우로 인한 `NaN`/`Inf` 생성 자체를 물리적으로 막을 수 없으며, 매 커널마다 호스트 동기화 검사를 삽입하면 GPU 파이프라인 처리량이 붕괴합니다. SynOP은 3단계 제로-오버헤드 경계로 수치 오염 전파를 차단합니다.
1. `#[repr(transparent)]` 스칼라 도메인 뉴타입(`-0.0 -> +0.0` 정규화로 전순서 `Eq`/`Hash`/`Ord` 보장).
2. 텐서 팬텀 타입스테이트(`Unverified` -> `MaskSafe` / `Finite`) + 옵티마이저 스텝 경계에서 단 1회만 읽는 4바이트 디바이스 오류 래치(`DeviceNumericStatus`).
3. 커널·NCCL 호출 전 단일 랭크 및 이종 클러스터의 연산 DType과 통신 와이어 DType을 분리 판정하는 사전 호환성 협상.

**객체별 상세 분석**
- **`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`** (`crates/synop-dtype/src/finite.rs`): 생성 시점에 각각 유한성, `> 0.0`, `>= 0.0`, `[0.0, 1.0]`, `(-inf, 0.0]`을 강제하는 4바이트/8바이트 `#[repr(transparent)]` 스칼라 타입스테이트입니다. 추가 메모리 비용이 `0 B`이며 `-0.0`을 `+0.0`으로 정규화합니다.
- **`NonFiniteError`**, **`DomainScalarError`**, **`validate_slice_f32`**, **`validate_slice_f64`** (`crates/synop-dtype/src/finite.rs`): FFI·체크포인트·설정 경계에서 패닉 없이 비유한 값을 거부하는 검증기입니다.
- **`Access`**, **`Mutable`**, **`Immutable`**, **`MutKey`** (`crates/synop-dtype/src/finite.rs`): 읽기 전용 뷰와 유일 가변 버퍼를 컴파일 타임에 구분하는 제로-크기(ZST) 팬텀 권한 마커입니다.
- **`DeviceAddr` (`NonZeroU64`) 및 `NonZeroUsize` 할당 불변식** (`crates/synop-hal/src/core/types.rs`): 널 포인터 없는 디바이스 가상 주소(`size_of::<Option<DeviceAddr>>() == 8`)와 양수 바이트 길이를 HAL 타입 시스템에 고정합니다.
- **`TypedTensor<S>` (`Unverified` / `MaskSafe` / `Finite`) 및 `DeviceNumericStatus`** (`crates/synop-compute/src/`): 미검증 외부 입력, `-Inf` 어텐션 마스크를 합법적으로 허용하는 `MaskSafe`, 완전 유한 `Finite`를 0바이트 팬텀 상태로 분리하고, 연산 중 오류는 4바이트 `DeviceNumericStatus` 래치에 비동기 기록하여 호스트 스톨을 제거합니다.
- **`DTypeCompatibilityResolver`**, **`RuntimeSystemProfile`**, **`DTypeFallbackPolicy`**, **`DTypeConflictReason`**, **`DTypeResolutionReport`** (`crates/synop-dist/src/dtype_compat.rs`): `synop_hal::GpuArchProfile`과 `NcclApiVTable::version_tuple()` 위에 구축된 SynOP의 실제 하드웨어 DType 가드입니다. `resolve_rank`·`resolve_nvfp4`는 연산 DType(`resolved_compute`: 예 CUDA $\ge 11.8$ FP8, CUDA $\ge 12.8$ + SM100/SM120 NVFP4)과 집합 통신 와이어 DType(`resolved_collective_wire`: NCCL $\ge 2.24$ 네이티브 FP8 리덕션, 미만 시 BF16/U8 안전 분리)을 독립 판정합니다. 이종 클러스터에서는 `negotiate_cluster_dtype`가 전체 랭크 최대 공약 DType과 `bottleneck_rank`를 산출하며, `BF16 -> F16` 폴백 시 `GradScaler` 활성화 권고를 함께 반환합니다.

---

### 1.4 마이크로 스케일링(OCP MX·Blackwell NVFP4), 가중치 전용 양자화, GGUF K/I-Quant 및 TurboQuant/QJL

**논문 인용**
- **B. Darvish Rouhani 외 (Microsoft, AMD, Intel, NVIDIA, Qualcomm 등, 2023)**, *"Microscaling Data Formats for Deep Learning"*, `arXiv:2310.10537` (OCP MX Specification v1.0).
- **T. Dettmers, A. Pagnoni, A. Holtzman & L. Zettlemoyer (NeurIPS 2023)**, *"QLoRA: Efficient Finetuning of Quantized LLMs"*, `arXiv:2305.14314`.
- **J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan & S. Han (MLSys 2024)**, *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"*, `arXiv:2306.00978`.
- **E. Frantar, S. Ashkboos, T. Hoefler & D. Alistarh (ICLR 2023)**, *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"*, `arXiv:2210.17323`.
- **S. Ma, H. Wang, L. Ma 외 (Microsoft Research, 2024)**, *"The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"*, `arXiv:2402.17764`.
- **H. Badri & A. Shaji (Mobius Labs, 2023)**, *"Half-Quadratic Quantization of Large Machine Learning Models"* (HQQ).
- **A. Zandieh, M. Daliri & I. Han (AAAI 2025)**, *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*, `arXiv:2406.03482`.
- **A. Zandieh, M. Daliri, M. Hadian & V. Mirrokni (Google Research, 2025)**, *"TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate"*, `arXiv:2504.19874`.
- *(참고: SmoothQuant — Xiao 외, ICML 2023, `arXiv:2211.10438` — 은 `synop-inspect`의 읽기 전용 캘리브레이션 프로브 `ActivationDistributionProbe::compute_channel_equalization`으로 구현되어 있으며 제8부에서 상세히 다룹니다.)*

**핵심 수학적 정식화**
- **OCP 마이크로 스케일링(MX)**: 원소 $k = 32$개가 하나의 무부호 2의 거듭제곱 지수 $X = 2^{e_{\text{E8M0}} - 127}$을 공유하며 $x_i = X \cdot P_i$로 복원합니다($P_i \in \{\text{FP4 E2M1}, \text{FP6 E2M3}, \text{FP6 E3M2}, \text{FP8 E4M3}, \text{FP8 E5M2}\}$).
- **Blackwell NVFP4 2단계 스케일링**: 블록 크기를 FP4 E2M1 원소 $k = 16$(8바이트)으로 조이고 블록별 `F8E4M3FN` 국소 스케일 $s_{\text{block}}$과 텐서 전역 FP32 스케일 $s_{\text{global}}$을 결합합니다: $x_i = s_{\text{global}} \cdot s_{\text{block}} \cdot q_i$.
- **NF4 이중 양자화(QLoRA)**: 표준정규 가중치를 16개 등확률 분위수 중심 $q_k = \Phi^{-1}\!\left(\frac{k + 0.5}{16}\right)$에 매핑하고, 블록 스케일 자체를 동적 8비트 부동소수점(`BNB_DYNAMIC_FP8_LUT`)으로 재양자화합니다.
- **BitNet b1.58 3진 산술**: 가중치 $w \in \{-1, 0, +1\}$ ($\log_2 3 \approx 1.585$비트)로 곱셈-누산을 순수 가감산으로 대체합니다: $y = \gamma \sum_{w_i = +1} x_i - \gamma \sum_{w_i = -1} x_i$.
- **TurboQuant + QJL 잔차 스케치**: 직교 무작위 아다마르 변환(RHT) $y = \frac{1}{\sqrt{d}} H D x$으로 아웃라이어를 가우시안화한 뒤 스칼라 Lloyd-Max MSE 양자화 $\hat{y}$를 적용하고, 1비트 Johnson-Lindenstrauss 잔차 부호 $s = \mathrm{sign}(S(y - \hat{y}))$를 저장하여 편향 없는 내적 추정기를 구성합니다.
$$
\langle q, x \rangle \approx \langle \tilde{q}, \hat{y} \rangle + \sqrt{\frac{\pi}{2}} \frac{\|y - \hat{y}\|_2}{d} \langle S \tilde{q}, s \rangle.
$$

**객체별 상세 분석**
- **`QuantScheme`**, **`QuantBlockSpec`**, **`ScaleGranularity`**, **`ScaleStorageMode`**, **`QuantCodecPair`**, **`QuantBlockRegistry`** (`crates/synop-dtype/src/quant/spec.rs`): **26종 내장 `QuantScheme`**을 객체 안전한 `QuantCodecPair` 트레이트(`encode_from_f32`, `decode_to_f32`, `block_elements`, `required_dst_bytes`, `required_scale_f32s`) 뒤에 통합하는 중앙 레지스트리입니다.
- **`Mxfp4Codec`**, **`Mxfp6E2M3Codec`**, **`Mxfp6E3M2Codec`**, **`Mxfp8E4M3Codec`**, **`Mxfp8E5M2Codec`** (`crates/synop-dtype/src/quant/microscaling/mxfp.rs`): OCP MX v1.0 규격 32-원소 블록 코덱으로, E8M0 공유 지수 계산, 6비트 4원소/3바이트 비트 패킹, 모든 `RoundingMode` 전달을 정확히 구현합니다.
- **`Nvfp4TwoLevelCodec`** (`crates/synop-dtype/src/quant/microscaling/nvfp4.rs`): Blackwell SM100/SM120 `tcgen05` 블록 스케일 MMA 레이아웃과 정합하는 16-원소 FP4 E2M1 + `F8E4M3FN` + FP32 2단계 코덱입니다.
- **`Nf4DoubleQuantCodec`** (`crates/synop-dtype/src/quant/weight_only/nf4.rs`): 정확한 `NF4_LUT: [f32; 16]`과 `BNB_DYNAMIC_FP8_LUT: [f32; 256]`을 사용한 QLoRA NF4 이중 양자화 코덱입니다.
- **`AwqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/awq.rs`): 워프 친화적 디양자화를 위한 AutoAWQ 인터리브 순열(`PACK_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]` / `UNPACK_ORDER`) 기반 8-in-1 `u32` INT4 코덱입니다.
- **`GptqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/gptq.rs`): GPTQ v1(`zero_point + 1` 오프셋) 및 v2(`zero_point`) 패킹 규격과 활성화 순서(`desc_act`) 그룹 인덱스 디코딩(`decode_matrix_with_g_idx`)을 모두 지원합니다.
- **`BitNet158Codec`** (`crates/synop-dtype/src/quant/weight_only/bitnet.rs`): 2비트 3진 가중치 및 `bitnet.cpp` 호환 `interleaved_i2s` 레이아웃을 구현하며, 부동소수점 곱셈 없는 `dot_f32_add_only` 내부에 금지 상태 `0b11`을 검출하는 SWAR 가드를 내장합니다.
- **`BnbFp4Codec`**, **`HqqInt4Codec`**, **`HqqInt2Codec`** (`crates/synop-dtype/src/quant/extended_llm.rs`): BitsAndBytes FP4 E2M1 및 $\ell_p$-노름 닫힌 해 제로포인트를 사용하는 HQQ 4비트/2비트 그룹 비대칭 코덱입니다.
- **GGUF 블록 코덱 (`GgufBlockCodec`, `GgufScaleUnpacker`, `GgufQ4_0Block`, `GgufQ8_0Block`, `GgufQ4KBlock`, `GgufQ5KBlock`, `GgufQ6KBlock`, `GgufIq2XxsBlock`, `GgufIq4NlBlock`, `GgufQ4_1Codec`, `GgufQ2KCodec`, `GgufQ3KCodec`, `GgufIq4XsCodec`, `GgufIq3XxsCodec`, `GgufIq1SCodec`)** (`crates/synop-dtype/src/quant/gguf/`): llama.cpp 바이너리 호환 레거시 32-원소 블록(`Q4_0`/`Q4_1`/`Q8_0`), 256-원소 슈퍼블록 K-quant(`Q2_K`–`Q6_K`, 6비트 스케일/최솟값 언패커 `GgufScaleUnpacker`), 중요도 행렬 기반 I-quant(`IQ1_S`, E8 격자 룩업 기반 `IQ2_XXS`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`)를 순수 Rust로 구현합니다.
- **`TurboQuantBits`**, **`TurboQuantCodec`**, **`TurboQuantVector`**, **`rht_forward_inplace`**, **`rht_inverse_inplace`**, **`quantize_mse_into`**, **`dequantize_mse_into`**, **`qjl_sketch_residual_into`**, **`qjl_residual_inner_product`** (`crates/synop-dtype/src/turboquant.rs`): KV 캐시 압축을 위한 `#![no_std]` 제로-할당 TurboQuant + QJL 스택으로, 1/2/3/4비트 Lloyd-Max MSE 코드북, `PhiloxRng` 시드 $O(d \log d)$ 인플레이스 RHT, 1비트 QJL 잔차 내적 보정을 제공합니다.

---

### 1.5 카운터 기반 병렬 PRNG, 비트 패킹 스파이크 및 대리 그레디언트

**논문 인용**
- **J. K. Salmon, M. A. Moraes, R. O. Dror & D. E. Shaw (SC11 최우수 논문, 2011)**, *"Parallel Random Numbers: As Easy as 1, 2, 3"*, *Proceedings of SC11*.
- **D. Lemire (ACM TOMACS 2019)**, *"Fast Random Integer Generation in an Interval"*, `arXiv:1805.10941`.
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE Signal Processing Magazine 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.

**핵심 수학적 정식화**
Philox4x32-10은 무상태(stateless) 카운터 기반 전단사 함수 $E_k(c): \mathbb{Z}_{2^{32}}^4 \to \mathbb{Z}_{2^{32}}^4$로, Weyl 키 증가 상수 $(W_0 = \texttt{0x9E3779B9}, W_1 = \texttt{0xBB67AE85})$와 곱셈 상수 $(M_0 = \texttt{0xD2511F53}, M_1 = \texttt{0xCD9E8D57})$를 사용해 10라운드 Feistel 곱셈-상/하위 라운드를 수행합니다. 출력이 오직 `(key, counter)`에만 의존하므로 임의의 CPU 스레드나 CUDA 워프가 락 경합이나 상태 분기 없이 $O(1)$로 동일한 난수 스트림을 재현합니다. Lemire 알고리즘은 단일 `u64` 확장 곱셈 $m = x \cdot s$와 임계값 $t = (-s) \bmod s$로 모듈로 편향을 제거합니다.

**객체별 상세 분석**
- **`Philox4x32`**, **`PhiloxKey`**, **`PhiloxRng`**, **`RngDomain`**, **`fnv1a_64`** (`crates/synop-dtype/src/rng.rs`): 13종 `RngDomain` 도메인 분리 태그(드롭아웃, 초기화, 무작위 SVD, Hutchinson 프로브, 확률적 반올림, RL 롤아웃 간 상관 오염 방지), FNV-1a 64비트 기반 계층적 `.fork(substream_id)`, Lemire 무편향 정수 샘플링, Box-Muller 가우시안, Rademacher $\pm 1$ 생성을 제공하는 순수 Rust 엔진입니다.
- **`BitPackedWord`**, **`ActiveBitIter`**, **`BitPackedSliceCodec`** (`crates/synop-dtype/src/bitpacked.rs`): `f32` 대비 $32\times$ 메모리를 압축하는 64비트 이진 스파이크 워드(`u64`)로, `ActiveBitIter`가 `trailing_zeros()` + Brian Kernighan 비트 소거(`word &= word - 1`)로 발화 비트만 $O(\text{nnz})$ 순회합니다.
- **`SurrogateKind`**, **`SurrogateParams`**, **`SurrogateEvaluator`** (`crates/synop-dtype/src/bitpacked.rs`): CPU와 CUDA NVRTC SNN 역전파가 공유하는 16바이트 `#[repr(C)]` FFI 호환 대리 그레디언트 서술자(`FastSigmoid`, `Arctan`, `PiecewiseLinear`, `Gaussian`, `MultiGaussian`, `SuperSpike`)입니다.

---

## 제2부: 순수 수학적 기초, 다양체, 리 군, 확률론 및 미분 연산자

핵심 크레이트: `crates/synop-math/src/` (`#![forbid(unsafe_code)]`, 외부 수학 크레이트 0개).

### 2.1 심플렉스 사영, 리만 다양체, 리 군 및 해석적 적분

**논문 인용**
- **J. C. Duchi, S. Shalev-Shwartz, Y. Singer & T. D. Chandra (ICML 2008)**, *"Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions"*, *Proceedings of ICML 2008*.

**핵심 수학적 정식화**
- **확률 심플렉스 $\Delta^{n-1}$ 유클리드 사영(Duchi 외 2008)**: $u_1 \ge \dots \ge u_n$ 정렬 후 $\rho = \max\{j : u_j - \frac{1}{j}(\sum_{i=1}^j u_i - 1) > 0\}$, $\theta = \frac{1}{\rho}(\sum_{i=1}^\rho u_i - 1)$을 구해 $w_i = \max(v_i - \theta, 0)$으로 정확 사영합니다.
- **푸앵카레 공(Poincaré Ball) $\mathbb{D}_c^n$**: 등각 계량 $g_x = \lambda_x^2 I$ ($\lambda_x = \frac{2}{1 - c\|x\|^2}$), 뫼비우스 덧셈 $x \oplus_c y$, 지수/로그 사상, 쌍곡 거리 $d_c(x, y) = \frac{2}{\sqrt{c}} \operatorname{atanh}(\sqrt{c}\|-x \oplus_c y\|)$를 정의합니다.
- **리만 곡률**: 제2종 크리스토펠 기호 $\Gamma^k_{ij} = \frac{1}{2} g^{kl}(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij})$, 리만 곡률 텐서 $R^l_{ijk}$, 리치 텐서 $R_{ik}$, 스칼라 곡률 $R = g^{ik} R_{ik}$, 단면 곡률 $K(u, v)$를 계산합니다.
- **리 군 $\mathrm{SO}(3)$ 및 $\mathrm{SE}(3)$**: Rodrigues 지수 사상 $\exp([\omega]_\times) = I + \frac{\sin\theta}{\theta}[\omega]_\times + \frac{1-\cos\theta}{\theta^2}[\omega]_\times^2$에 $\theta \to 0$ 테일러 급수 폴백을 결합해 `0/0` 특이점을 제거합니다.

**객체별 상세 분석**
- **`Manifold`** (`crates/synop-math/src/geometry/manifolds.rs`): `Euclidean`, `Sphere`($S^{n-1}$ 사영 및 측지선 exp/log), `Simplex`(Duchi 외 2008 정확 사영), `Birkhoff`(안정화된 Sinkhorn-Knopp 이중 확률 행렬 다면체)를 통합합니다.
- **`PoincareBall`** (`crates/synop-math/src/geometry/manifolds.rs`): 곡률 $c > 0$ 파라미터화 쌍곡 다양체로, `atanh` 발산 방지를 위한 경계 클램핑 $\|x\| \le (1 - \varepsilon)/\sqrt{c}$, 리만 그레디언트 리스케일링 $\nabla_R = \lambda_x^{-2}\nabla_E$, 평행 이동을 구현합니다.
- **`StiefelManifold`** (`crates/synop-math/src/geometry/manifolds.rs`): 직교 프레임 다양체 $\mathrm{St}(n, p)$에 대한 접공간 사영 $P_X(Z) = Z - X\operatorname{sym}(X^T Z)$ 및 QR/Cayley 리트랙션을 제공합니다.
- **`MetricTensor`**, **`christoffel_symbols`**, **`riemann_curvature_tensor`**, **`ricci_and_scalar_curvature`**, **`sectional_curvature`** (`crates/synop-math/src/geometry/manifolds.rs`): FP64 정밀도의 미분기하 불변량 계산 프리미티브입니다.
- **`SO3`**, **`SE3`** (`crates/synop-math/src/algebra/lie_groups.rs`): 로보틱스·포즈 최적화·SE(3) 등변 신경망을 위해 소각도 테일러 가드($\theta < 10^{-6}$)를 내장한 3D 회전·강체 변환 리 군(`exp`, `log`, `hat`, `vee`, `adjoint`, `compose`, `inverse`)입니다.
- **`ModRing`**, **`PrimeField`** (`crates/synop-math/src/algebra/`): 확장 유클리드 역원을 갖춘 모듈러 환과 소수체 산술입니다.
- **`QuadratureRule`**, **`AnalysisEngine`**, **`CalculusMeta`**, **`CalculusOpKind`**, **`DifferentialTransform`**, **`Differential`** (`crates/synop-math/src/calculus.rs`): 사다리꼴(`Trapezoid`), 심슨(`Simpson`), 4점 가우스-르장드르(`GaussLegendre4`) 구적법, `integrate_1d`/`integrate_tensor`/`ode_solve_rk4`, 그리고 기호 미분과 텐서 디스패치를 연결하는 합성 가능 미분 연산자 메타데이터입니다.
- **`MathSpace`**, **`MathEngine`**, **`MathBridge`**, **`MathTensor`**, **`AnalyticScope`**, **`MathDomainController`** (`crates/synop-math/src/`): 수학 연산자 합성과 해석 스코프를 저수준 연산 버퍼와 분리하는 도메인 제어 평면입니다.

---

### 2.2 특수 함수, 확률 분포 및 정보 이론

**핵심 수학적 정식화**
- **로그-감마**: 9항 Lanczos 근사($g = 7$)와 반사 공식을 결합해 `libm` 없이 FP64 기계 입실론($\approx 10^{-15}$) 수준의 정확도를 달성합니다.
- **오차 함수 $\operatorname{erf}(x)$**: $|x| < 1.5$ 구간은 Maclaurin 거듭제곱 급수, $|x| \ge 1.5$ 꼬리 구간은 Lentz 수정 연분수($\operatorname{erfc}(x)$)로 매끄럽게 전환해 교대 급수 소거를 차단합니다.
- **1D Wasserstein 거리**: 정렬된 경험적 누적분포함수(CDF)로 $W_1(p, q) = \int |F_p(x) - F_q(x)|\,dx$를 $O(n \log n)$에 정확 계산합니다.

**객체별 상세 분석**
- **`ln_gamma`**, **`digamma`**, **`erf_f64`** (`crates/synop-math/src/probability/distributions.rs`): `libm` 없는 순수 Rust FP64 특수 함수(9항 Lanczos `ln_gamma`, 점화식 이동 + 점근 베르누이 전개 `digamma`, 하이브리드 급수/Lentz 연분수 `erf_f64`)입니다.
- **`Categorical`**, **`Normal`**, **`Dirichlet`** (`crates/synop-math/src/probability/distributions.rs`): 로그 확률, 엔트로피, KL 발산 및 `PhiloxRng` 기반 재파라미터화 샘플링(`Normal::rsample`, Marsaglia-Tsang 감마 기반 `Dirichlet`)을 제공합니다.
- **`shannon_entropy`**, **`cross_entropy`**, **`kl_divergence`**, **`js_divergence`**, **`wasserstein_1d`**, **`mutual_information_2d`** (`crates/synop-math/src/probability/information.rs`): $0 \log 0 = 0$ 경계 가드와 $[0, \ln 2]$ 유계 Jensen-Shannon 발산을 보장하는 정보 이론 범함수입니다.

---

## 제3부: 정확·크릴로프·무작위 스펙트럼 선형대수 및 희소/공간 프리미티브

핵심 크레이트: `crates/synop-tensor/src/linalg/` 및 `crates/synop-tensor/src/sparse_spatial/`.

### 3.1 정확 행렬 분해, 행렬 함수 및 런타임 cuSOLVER 바인딩

**논문 인용**
- **N. J. Higham (SIAM J. Matrix Anal. Appl. 2005 / SIAM Review 2009)**, *"The Scaling and Squaring Method for the Matrix Exponential Revisited"*, *SIAM J. Matrix Anal. Appl.* 26(4):1179–1193 (2005).

**핵심 수학적 정식화**
Higham(2005)은 $\theta_{13} = 5.371920351148152$를 기준으로 $s = \max(0, \lceil \log_2(\|A\|_1 / \theta_{13}) \rceil)$만큼 $B = 2^{-s} A$로 스케일링한 뒤, 단 6회의 행렬곱만으로 대각 Padé $[13/13]$ 근사 $r_{13}(B) = (V - U)^{-1}(V + U)$를 평가하고 $s$회 반복 제곱($R \leftarrow R^2$)하여 과도 스케일링 없이 FP64 후방 오차 $u = 2^{-53}$ 이내로 $\exp(A)$를 계산합니다.

**객체별 상세 분석**
- **`ExactDecompositionEngine`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs` 및 `matrix_functions.rs`): `cholesky`(SPD 검증), `lu`(부분 피벗팅), `qr`(Householder 반사), `eigh`(순환 야코비/삼중대각), `svd`(양측 야코비/Golub-Kahan), `triangular_solve`, `solve`, `inv`, `pinv`, `slogdet`, `det`, `matrix_norm`, `nuclear_norm`, `cond`, 배치 변형(`batched_cholesky`, `batched_solve`, `batched_svd`, `batched_eigh`), **`matrix_exp`**(Higham 2005 Padé `[13/13]`, `THETA_13 = 5.371920351148152`), **`matrix_sqrt_spd`**, **`newton_schulz_orthogonalize`**($X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k)$)를 구현합니다.
- **`SvdResult`**, **`QrResult`**, **`EighResult`**, **`LuResult`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs`): 차원 불변식과 피벗 부호를 보존하는 분해 결과 컨테이너입니다.
- **`LinalgBackend`**, **`LinalgBackendRegistry`**, **`CpuLinalgBackend`**, **`CudaLinalgBackend`**, **`CusolverDnVTable`**, **`CudaSolverHandle`** (`crates/synop-tensor/src/linalg/`): 순수 Rust FP64 `CpuLinalgBackend`와 `CudaLinalgBackend`를 통합하는 백엔드 레지스트리입니다. `CusolverDnVTable`은 컴파일 타임 `-lcusolver` 링크 없이 `synop_hal::pal::DynamicLib`으로 런타임 `libcusolver.so.11`을 동적 로드하고 RAII `CudaSolverHandle`로 안전하게 해제합니다.

---

### 3.2 행렬-프리 크릴로프 솔버 및 GPU 상주 NVRTC 프리미티브

**논문 인용**
- **M. R. Hestenes & E. Stiefel (1952)**, *"Methods of Conjugate Gradients for Solving Linear Systems"*, *J. Res. Nat. Bur. Standards*, 49(6):409–436.
- **Y. Saad & M. H. Schultz (1986)**, *"GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems"*, *SIAM J. Sci. Stat. Comput.*, 7(3):856–869.
- **C. Lanczos (1950)**, *"An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators"*, *J. Res. Nat. Bur. Standards*, 45(4):255–282.

**핵심 수학적 정식화**
행렬 $A$를 명시적으로 전개하지 않고 행렬-벡터 곱 $v \mapsto Av$만으로 크릴로프 부분공간 $\mathcal{K}_m(A, r_0) = \operatorname{span}\{r_0, A r_0, \dots, A^{m-1} r_0\}$에서 잔차를 최소화합니다.
- **CG / PCG**: 대칭 양정치(SPD) 시스템에서 $O(1)$ 벡터 메모리로 $A$-켤레 방향 수렴.
- **GMRES($m$)**: 직교성 상실을 막기 위해 **2패스 수정 그람-슈미트(MGS2)**로 Arnoldi 기저를 구성하고 Givens 평면 회전으로 $\min_y \|\beta e_1 - \bar{H}_m y\|_2$를 점진 풀이합니다.
- **MINRES**: 대칭 부정(indefinite) 시스템을 란초스 삼중대각 점화식 + Givens QR로 안정 풀이합니다.

**객체별 상세 분석**
- **`LinearOperator`**, **`DenseLinearOperator`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`): 밀집 행렬(`DenseLinearOperator`), 희소 `CsrMatrix`, 2차 오토그래드 `HvpLinearOperator`가 공통으로 구현하는 행렬-프리 연산자 트레이트입니다.
- **`KrylovIterativeSolver`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`): **`solve_cg`**, **`solve_pcg`**, **`solve_gmres`**(MGS2 재직교화 + Givens 회전), **`solve_bicgstab`**, **`solve_minres`**(대칭 Lanczos + Givens)를 명시적 잔차 허용오차 및 breakdown 가드와 함께 구현합니다.
- **`gpu_axpy_f32`**, **`gpu_axpby_f32`**, **`gpu_sub_f32`**, **`gpu_scale_copy_f32`**, **`gpu_lincomb3_f32`**, **`gpu_dot_f32`** (`crates/synop-tensor/src/linalg/gpu_krylov.rs`): PCIe 왕복 없이 GPU VRAM 내에서 크릴로프 반복을 직접 수행하는 NVRTC CUDA 커널群이며, `gpu_dot_f32`는 워프 셔플 + 공유 메모리 트리 리덕션을 사용합니다.

---

### 3.3 무작위 스펙트럼 선형대수 및 확률적 대각합 추정

**논문 인용**
- **N. Halko, P.-G. Martinsson & J. A. Tropp (SIAM Review 2011)**, *"Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions"*, `arXiv:0909.4061`, DOI `10.1137/090771806`.
- **M. F. Hutchinson (1990)**, *"A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines"*, *Commun. Stat. Simul. Comput.*, 19(2):433–450.

**핵심 수학적 정식화**
가우시안 스케치 $\Omega \in \mathbb{R}^{n \times (k + p)}$에 대해 매 거듭제곱 반복마다 QR 재직교화를 적용해 $Y = (AA^T)^q A \Omega$의 열공간 $Q$를 구한 뒤, 축소 행렬 $B = Q^T A$의 정확 SVD로 $A \approx (Q \tilde{U})\Sigma V^T$를 복원합니다. Hutchinson 추정기는 최소 분산 Rademacher 벡터 $z_i \in \{-1, +1\}^n$으로 $\operatorname{tr}(A) \approx \frac{1}{m}\sum_{i=1}^m z_i^T A z_i$를 추정합니다.

**객체별 상세 분석**
- **`RandomizedSpectralEngine`** (`crates/synop-tensor/src/linalg/randomized.rs`): 결정론적 `PhiloxRng` 시드 기반으로 `randomized_svd`(Halko 외 알고리즘 4.4/5.1 + 매 스텝 QR 안정화), `randomized_eigh`(Rayleigh-Ritz 투영 $H = Q^T A Q$), `hutchinson_trace`(임의 `LinearOperator` 대상 Rademacher 대각합 추정)를 제공합니다.

---

### 3.4 희소 행렬 및 공간/스캐터 프리미티브

**객체별 상세 분석**
- **`CooMatrix`**, **`CsrMatrix`**, **`CsrDeviceBuffers`** (`crates/synop-tensor/src/sparse_spatial/sparse.rs`): 중복 병합(coalescing), 희소-밀집 행렬곱(`spmm`), `LinearOperator` 트레이트 구현 및 GPU 상주 희소 버퍼(`CsrDeviceBuffers`)를 제공합니다.
- **`KnnResult`**, **`knn_search`**, **`radius_search`**, **`ScatterReduceOp`**, **`scatter_reduce`**, **`scatter_softmax`** (`crates/synop-tensor/src/sparse_spatial/spatial.rs`): 포인트 클라우드·기하 그래프 생성과 로그-합-지수 안정화 `scatter_softmax` 및 분할 스캐터 리덕션(`Sum`, `Mean`, `Max`, `Min`)을 제공하여 `synop-nn`의 모든 GNN 계층을 뒷받침합니다.

---

## 제4부: 이중 모드 오토그래드, 정적 SSA 컴파일러, 범용 DAG 퓨전, 그레디언트 체크포인팅 및 계층형 JIT

핵심 크레이트: `crates/synop-math/src/{tape,forward_dual}.rs` 및 `crates/synop-graph/src/` (`#![forbid(unsafe_code)]`).

### 4.1 즉시 실행 역방향 테이프, 순방향 테일러 제트 및 음함수 미분

**핵심 수학적 정식화**
- **역방향 VJP**: 선형 아레나 테이프에 최소 원시 스냅샷을 기록한 뒤 역위상 순서로 수반 $\bar{x} = J_f(x)^T \bar{y}$를 전파합니다.
- **순방향 임의 차수 테일러 제트(DualTensor)**: 절단 다항식 $x(\varepsilon) = \sum_{k=0}^K \frac{x^{(k)}}{k!} \varepsilon^k \pmod{\varepsilon^{K+1}}$을 연산 규칙에 통과시켜 정확한 $k$차 방향 도함수 $D_v^k f(x)$, JVP, 그리고 $H \in \mathbb{R}^{n \times n}$을 전개하지 않는 **순방향-역방향 헤시안-벡터 곱(HVP)** $H(x) v = \nabla_x (\nabla_x f(x) \cdot v)$을 계산합니다.

**객체별 상세 분석**
- **`Tape`**, **`TrackedTensor`**, **`GradStore`**, **`NodeId`**, **`BoundaryVjpFn`** (`crates/synop-math/src/tape/mod.rs`): 음함수 계층·SNN 대리 미분·퓨즈드 CUDA 커널이 커스텀 해석 역전파 클로저(`BoundaryVjpFn`)를 등록할 수 있는 즉시 실행 역방향 오토그래드 아레나입니다.
- **`DiffLevelId`**, **`ForwardDualGuard`**, **`DualTensor`**, **`jvp`**, **`kth_directional_derivative`**, **`HvpLinearOperator`** (`crates/synop-math/src/forward_dual.rs`): 중첩 고차 미분의 섭동 혼동(perturbation confusion)을 막는 4바이트 `NonZeroU32` 태그(`DiffLevelId`), `MAX_NESTING_DEPTH = 32`를 강제하는 12바이트 `#[repr(C)]` `!Send + !Sync` 스코프 가드(`ForwardDualGuard`), 임의 차수 테일러 제트(`DualTensor`), 그리고 `LinearOperator`를 구현해 `KrylovIterativeSolver` 및 `HessianSpectrumProbe`에 직결되는 `HvpLinearOperator`를 제공합니다.

---

### 4.2 정적 SSA IR, 그레디언트 체크포인팅, 범용 DAG 퓨전 및 계층형 JIT

**논문 인용**
- **T. Chen, B. Xu, C. Zhang & C. Guestrin (2016)**, *"Training Deep Nets with Sublinear Memory Cost"*, `arXiv:1604.06174`.

**핵심 수학적 및 컴파일러 정식화**
$L$개 계층의 활성화를 $\sqrt{L}$개 체크포인트 구간으로 분할하여 순전파 내부 활성화를 폐기하고 역전파 시 구간 단위로 재계산(rematerialization)함으로써 피크 활성화 메모리를 $O(L)$에서 $O(\sqrt{L})$로 축소합니다. 이때 공통 부분식 제거(CSE) 패스가 재계산 노드를 원본 순전파 값으로 다시 병합하면 메모리 절감이 무효화되므로, SynOP은 모든 노드에 `remat_epoch`를 부여해 에포크 경계를 넘는 병합을 구조적으로 금지합니다.

**객체별 상세 분석**
- **`IrGraph`**, **`IrNode`**, **`IrOp`**, **`ValueId`**, **`NodeId`**, **`ValueMeta`**, **`GraphBuilder`**, **`GraphTracer`**, **`TracedTensor`** (`crates/synop-graph/src/ir.rs` 및 `tracer.rs`): 모든 `IrNode`가 `checkpoint_group: Option<u32>`와 `remat_epoch: u32`를 보유하는 정적 단일 배정(SSA) 그래프 IR과 `checkpoint` 스코프 추적 트레이서입니다.
- **`GradGraphResult`**, **`build_mse_backward_graph`**, **`build_ce_backward_graph`** (`crates/synop-graph/src/autodiff.rs`): 순전파 `IrGraph`를 체크포인트 재계산 에포크가 자동 부여된 통합 순·역전파 SSA 그래프로 변환합니다.
- **`dce_pass`**, **`cse_pass`**, **`fusion_pass`**, **`general_fusion_pass`**, **`FusedRegionIr`**, **`FusedRegionKind`**, **`FusedMicroOp`**, **`FusionPolicy`**, **`GeneralFusionReport`**, **`optimize_graph`**, **`optimize_graph_general`**, **`PassReport`** (`crates/synop-graph/src/passes.rs` 및 `fusion/mod.rs`):
  - `cse_pass`: `(op, inputs, remat_epoch)` 복합 키 기반 에포크 격리 CSE.
  - `fusion_pass`: `FusedAddRmsNorm`, `FusedBiasAct` 등 대표 패턴 퓨전.
  - `general_fusion_pass`: 임의의 비순환 원소별/리덕션 부분 그래프를 `FusionPolicy` 레지스터·공유 메모리 예산 하에 `FusedRegionIr`(`Elementwise1D`, `Elementwise2D`, `RowRmsNormFused`) + 평탄 `FusedMicroOp` 프로그램으로 로어링하는 범용 DAG 퓨전 패스.
- **`MemoryPlanner`**, **`MemoryPlan`**, **`SlotSpec`**, **`StorageLoc`** (`crates/synop-graph/src/passes.rs`): 생존 구간(liveness interval)이 겹치지 않는 SSA 값들을 동일 디바이스/호스트 슬롯(`StorageLoc`)에 재사용 배치하여 피크 VRAM을 최소화합니다.
- **`GraphExecutor`**, **`PointsToAliasDb`**, **`GuardKey7Layer`**, **`SymbolicGuardCache`**, **`SynopModelContainer`** (`crates/synop-graph/src/`): 정적 부분 그래프를 단일 CUDA Graph(`CUgraphExec`)로 캡처·재생하는 `GraphExecutor`, 인플레이스 안전성을 검증하는 `PointsToAliasDb`, 7차원(형상·스트라이드·DType·디바이스·레이아웃·에일리어싱·기호 제약) 캐시 가드 `GuardKey7Layer`/`SymbolicGuardCache`, 그리고 `SYNPAOT3` 매직 헤더 AOT 배포 패키지 `SynopModelContainer`로 구성됩니다.
- **`SymEngine`**, **`SymVarId`**, **`SymExpr`**, **`SymConstraint`**, **`SymbolicJitExecutor`** (`crates/synop-graph/src/`): 배치·시퀀스 길이 변동에도 재컴파일을 피하는 기호 정수 대수 엔진입니다.
- **`TieredJitEngine`**, **`JitTier`**, **`LoopedGraphRunner`**, **`CpuJitKernelCache`**, **`emit_x86_64_avx2_kernel`**, **`CodegenRegistry`**, **`CodegenTarget`**, **`verify_spirv_binary`** (`crates/synop-graph/src/tiered_jit.rs`): 인터프리터 -> 기호 퓨전 실행 -> 네이티브 코드젠(x86-64 AVX2, CUDA NVRTC PTX, `verify_spirv_binary` 검증 SPIR-V)으로 단계 승격하는 계층형 JIT 및 루프 모델 전용 `LoopedGraphRunner`입니다.

---

## 제5부: 디바이스 상주·오프로드 옵티마이저, 안전 게이트 및 학습률 스케줄러

핵심 크레이트: `crates/synop-math/src/optim/` 및 `crates/synop-math/src/scheduler.rs`.

### 5.1 1차·적응형·직교화 및 준뉴턴 옵티마이저

**논문 인용**
- **I. Loshchilov & F. Hutter (ICLR 2019)**, *"Decoupled Weight Decay Regularization"*, `arXiv:1711.05101`.
- **K. Jordan 외 (2024) 및 J. Liu, J. Su, X. Yao 외 (Moonshot AI, 2025)**, *"Muon is Scalable for LLM Training"*, `arXiv:2502.16982`.
- **X. Chen, C. Liang, D. Huang, E. Real, K. Wang, Y. Liu, H. Pham, X. Dong, T. Luong, C.-J. Hsieh, Y. Lu & Q. V. Le (NeurIPS 2023)**, *"Symbolic Discovery of Optimization Algorithms"* (Lion), `arXiv:2302.06675`.
- **N. Shazeer & M. Stern (ICML 2018)**, *"Adafactor: Adaptive Learning Rates with Sublinear Memory Cost"*, `arXiv:1804.04235`.
- **D. C. Liu & J. Nocedal (1989)**, *"On the limited memory BFGS method for large scale optimization"*, *Mathematical Programming*, 45:503–528.
- **P. Foret, A. Kleiner, H. Mobahi & B. Neyshabur (ICLR 2021)**, *"Sharpness-Aware Minimization for Efficiently Improving Generalization"* (SAM), `arXiv:2010.01412`.
- **J. Kwon, J. Kim, H. Park & I. K. Choi (ICML 2021)**, *"ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks"*, `arXiv:2102.11600`.
- **J. Ren, S. Rajbhandari, R. Yazdani Aminabadi, O. Ruwase, S. Yang, M. Zhang, D. Li & Y. He (USENIX ATC 2021)**, *"ZeRO-Offload: Democratizing Billion-Scale Model Training"*, `arXiv:2101.06840`.
- *비교 문헌 포지셔닝(독립 struct 미구현)*: **V. Gupta, T. Koren & Y. Singer (ICML 2018)**, *"Shampoo: Preconditioned Stochastic Tensor Optimization"*, `arXiv:1802.09568`; **N. Vyas 외 (ICLR 2025)**, *"SOAP: Improving and Stabilizing Shampoo using Adam"*, `arXiv:2409.11321`; **A. Defazio 외 (NeurIPS 2024)**, *"The Road Less Scheduled"* (Schedule-Free), `arXiv:2405.15682`.

**핵심 수학적 정식화**
- **AdamW**: 가중치 감쇠를 적응형 2차 모멘트 정규화에서 분리합니다: $\theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$.
- **Muon + 5차 Newton-Schulz 및 Moonshot RMS 스케일링**: 2D 은닉 행렬 모멘텀 $B_t = \mu B_{t-1} + g_t$를 최적 5차 다항식 계수 $(a, b, c) = (3.4445, -4.7750, 2.0315)$로 5회 반복 직교화하여 극인자 $U V^T$에 근사합니다.
$$
X_0 = \frac{B_t}{\|B_t\|_F + \varepsilon}, \quad X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k
$$
여기에 분리 가중치 감쇠와 Moonshot/Kimi 종횡비 RMS 매칭 $\eta_{\text{eff}} = \eta \cdot 0.2 \sqrt{\max(m, n)}$을 적용해 모델 폭·깊이 확장 시 하이퍼파라미터 전이를 유지합니다.
- **Lion**: 단일 모멘텀 부호 업데이트 $u_t = \operatorname{sign}(\beta_1 m_{t-1} + (1-\beta_1)g_t)$로 옵티마이저 상태 메모리를 절반으로 줄입니다.
- **Adafactor**: $O(mn)$ 2차 모멘트를 행·열 랭크-1 인자 $R \in \mathbb{R}^m, C \in \mathbb{R}^n$로 분해($\hat{V}_{ij} = R_i C_j / (\mathbf{1}^T R)$)하여 $O(m + n)$ 메모리를 달성합니다.
- **SAM / ASAM**: 최악 섭동 $\epsilon = \rho \frac{T_\theta^2 \nabla \mathcal{L}(\theta)}{\|T_\theta \nabla \mathcal{L}(\theta)\|_2}$($T_\theta = I$ 또는 스케일 불변 $T_\theta = \operatorname{diag}(|\theta|)$)을 통한 2스텝 평탄 최솟값 탐색입니다.
- **L-BFGS**: 최근 $m$개 곡률 쌍 $(s_i, y_i)$에 대한 2-루프 재귀 + Armijo 백트래킹 선 탐색입니다.

**객체별 상세 분석**
- **`Optimizer`**, **`ParamGroup`**, **`OptimizerStateDict`** (`crates/synop-math/src/optim/mod.rs`): `step`, 컴파일 타임 검증 토큰을 소비하는 **`step_verified(&mut self, verified: VerifiedGrads<'_>)`**, 그룹별 하이퍼파라미터 오버라이드(`ParamGroup`) 및 직렬화 가능한 `OptimizerStateDict`를 정의합니다.
- **`Sgd`**, **`Adam`**, **`AdamW`**, **`Rmsprop`**, **`Adagrad`**, **`Adadelta`**, **`NAdam`**, **`RAdam`** (`crates/synop-math/src/optim/sgd_adam.rs`): Nesterov 모멘텀(`Sgd`), AMSGrad 최대 2차 모멘트 가드(`Adam`/`AdamW`), 분산 정류항 $\rho_t$ (`RAdam`)를 포함한 1차·적응형 옵티마이저 전체군입니다.
- **`Lion`**, **`Adafactor`**, **`Muon`**, **`muon_newton_schulz_5`**, **`Lbfgs`** (`crates/synop-math/src/optim/second_order_muon.rs`): 부호 기반 `Lion`, 아선형 메모리 `Adafactor`, 세로 행렬($m > n$) 전치 처리와 `a = 3.4445, b = -4.7750, c = 2.0315` 5차 Newton-Schulz 및 Moonshot RMS 스케일링을 구현한 `Muon`/`muon_newton_schulz_5`, 그리고 곡률 가드($s_i^T y_i > 0$) 포함 `Lbfgs`를 제공합니다.
- **`Sam`** (`crates/synop-math/src/optim/sam.rs`): 임의의 기반 옵티마이저를 감싸 `first_step`(상승 섭동)과 `second_step`(하강 갱신)을 수행하며 `SAM`과 스케일 불변 `ASAM`을 모두 지원합니다.
- **`AsyncGradOffloader`**, **`OffloadOptimizerKind`** (`crates/synop-math/src/optim/offload.rs`): ZeRO-Offload 철학을 구현하여 7종 옵티마이저(`Sgd`, `Adam`, `AdamW`, `Rmsprop`, `Lion`, `Adafactor`, `Muon`)를 `synop-hal` PAL `cuMemHostAlloc` 기반 2-슬롯 핑퐁 페이지 락 호스트 메모리 위에서 PCIe D2H 복사와 GPU 역전파를 중첩 실행합니다.
- **Shampoo / SOAP / Schedule-Free 아키텍처 포지셔닝**: SynOP은 별도의 `Shampoo`, `Soap`, `ScheduleFree` 독립 struct를 제공하지 않습니다. 대신 크로네커 역제곱근 비용 없이 행렬 직교 사전조건화를 달성하는 `Muon`과 준뉴턴 `Lbfgs`, 평탄 일반화를 담당하는 `Sam`(SAM/ASAM), 그리고 지표 반응형 `ReduceLROnPlateau` + 8종 결정론적 `LrScheduler` 조합으로 해당 최적화 축을 커버합니다.

---

### 5.2 그레디언트 안전 게이트, 동적 손실 스케일링 및 학습률 스케줄러

**객체별 상세 분석**
- **`VerifiedGrads<'a>`** (`crates/synop-math/src/optim/grad_utils.rs`): 모든 파라미터 그레디언트의 단일 패스 유한성 + L2 노름 검사 및 `DeviceNumericStatus == 0`을 통과해야만 발급되는 아핀(affine) 컴파일 타임 증명 토큰입니다. `Optimizer::step_verified`가 이를 소비하므로 미검증 `NaN`/`Inf`가 옵티마이저 모멘트(`m`, `v`)를 영구 오염시키는 경로를 컴파일 단계에서 차단합니다.
- **`GradScaler`**, **`clip_grad_norm_`**, **`GradAccumulator`** (`crates/synop-math/src/optim/grad_utils.rs`): FP16 혼합 정밀도 동적 손실 스케일링, 융합 전역 L2 클리핑, 마이크로배치 그레디언트 누산을 제공합니다.
- **`LrScheduler`**, **`CosineWarmupScheduler`**, **`StepLR`**, **`MultiStepLR`**, **`ExponentialLR`**, **`LinearLR`**, **`PolynomialLR`**, **`OneCycleLR`**, **`CosineAnnealingWarmRestarts`**, **`ReduceLROnPlateau`** (`crates/synop-math/src/scheduler.rs`): 무상태 스텝 기반 8종 결정론적 스케줄러와 검증 지표 기반 `ReduceLROnPlateau`로 구성된 9종 스케줄러입니다.

---

## 제6부: 분산 병렬화, DeviceMesh, DTensor, FSDP2/HSDP 및 N차원 LLM 집합 통신

핵심 크레이트: `crates/synop-dist/src/`.

### 6.1 런타임 동적 로드 NCCL 2.x ABI, DeviceMesh 및 DTensor

**논문 인용**
- **S. Rajbhandari, J. Rasley, O. Ruwase & Y. He (SC20)**, *"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"*, `arXiv:1910.02054`.
- **Y. Zhao, A. Gu, R. Varma, L. Luo, C.-C. Huang, M. Xu, L. Wright, H. Shojanazeri, M. Ott, S. Shleifer, A. Desmaison, C. Balioglu, P. Damania, B. Nguyen, G. Chauhan, Y. Hao, A. Mathews & S. Li (PVLDB 2023)**, *"PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel"*, `arXiv:2304.11277`.

**핵심 시스템 정식화**
ZeRO는 데이터 병렬 $N_d$개 랭크에 옵티마이저 상태(ZeRO-1), 그레디언트(ZeRO-2), 파라미터(ZeRO-3)를 분할하여 혼합 정밀도 AdamW 기준 랭크당 상주 메모리를 $16\Psi$ 바이트에서 $16\Psi / N_d$로 축소합니다. FSDP2는 모든 파라미터를 1D(`[shard]`) 또는 2D HSDP(`[replicate, shard]`) `DeviceMesh` 위의 dim-0 샤딩 `DTensor`로 관리하며, 전용 비동기 통신 스트림과 디바이스 이벤트 대기(`cuStreamWaitEvent`)를 사용해 선행 `AllGather` 프리페치와 후행 `ReduceScatter`를 호스트 CPU 스톨 없이 연산과 완전 중첩합니다.

**객체별 상세 분석**
- **`NcclApiVTable`**, **`NcclUniqueId`**, **`NcclDataType`**, **`NcclRedOp`** (`crates/synop-dist/src/nccl_sys.rs`): 컴파일 타임 `-lnccl` 링크 없이 `synop_hal::pal::DynamicLib`으로 `libnccl.so.2`를 런타임 바인딩합니다(RFC 1857 안전 드롭). `ncclCommSplit`(축별 서브 커뮤니케이터 분할)과 NCCL 2.24+ FP8 타입(`Float8e4m3`, `Float8e5m2`)을 지원하며, `NcclDataType::for_raw_transfer`가 비-리덕션 집합 통신(`AllGather`, `Broadcast`, `AllToAll`)의 FP8 전송을 1바이트 `Uint8`로 투명 매핑해 SM80/SM89 Ada부터 SM90/SM100/SM120까지 호환성을 확보합니다.
- **`CollectiveBackend`**, **`NcclCollectiveBackend`**, **`InProcessCollectiveBackend`**, **`NcclSpmdCommunicator`**, **`CommStreamPool`**, **`CommWorkHandle`**, **`ReduceOp`** (`crates/synop-dist/src/backend/`): 멀티 GPU NCCL과 결정론적 인-프로세스 테스트 백엔드를 단일 트레이트로 추상화합니다. `CommStreamPool`이 `AllGather`와 `ReduceScatter`를 별도 비차단 CUDA 스트림으로 격리하고, `CommWorkHandle`이 디바이스 이벤트와 스테이징 버퍼 수명을 호스트 차단 없이 관리합니다.
- **`DeviceMesh`**, **`init_device_mesh`**, **`MeshAxisGroup`** (`crates/synop-dist/src/mesh.rs`): N차원 프로세스 그룹 토폴로지(예: `[dp_replicate, dp_shard, cp, tp]`)와 `.submesh(...)` 슬라이싱을 제공합니다.
- **`DTensor`**, **`DTensorSpec`**, **`Placement`**, **`distribute_tensor`** (`crates/synop-dist/src/dtensor.rs`): 로컬 디바이스 샤드와 배치 명세(`Placement::Shard(dim)`, `Replicate`, `Partial(ReduceOp)`)를 결합하고 메시 축 간 자동 재분배를 수행합니다.

---

### 6.2 FSDP1, FSDP2 및 2D 하이브리드 샤딩 데이터 병렬(HSDP)

**객체별 상세 분석**
- **`FsdpShardedParam`** (`crates/synop-dist/src/fsdp.rs`): 1D ZeRO-3 파라미터 샤드/언샤드 생명주기 프리미티브입니다.
- **`fully_shard`**, **`FullyShardedModel`**, **`FullyShardConfig`**, **`Fsdp2UnitState`**, **`MixedPrecisionPolicy`**, **`ReshardAfterForwardPolicy`**, **`CpuOffloadPolicy`**, **`ShardableUnit`**, **`MlpBlockUnit`**, **`Fsdp2StepTelemetry`** (`crates/synop-dist/src/fsdp2/`):
  - `FullyShardedModel`: 1D/2D `DeviceMesh`에서 `prefetch_depth` 선행 비동기 `AllGather`, 파라미터 병합 버킷(`coalesce_all_gather`), 디바이스 스트림 이벤트 대기(`wait_on_compute`), D2D 패딩 트림(`trim_and_shape_on_stream`)으로 `forward_backward_step`을 실행합니다.
  - `ReshardAfterForwardPolicy`: `Always`(ZeRO-3 즉시 해제)와 `Never`(ZeRO-2 유지로 역전파 `AllGather` 생략)를 정책으로 전환합니다.
  - `MixedPrecisionPolicy` / `CpuOffloadPolicy` / `Fsdp2StepTelemetry`: 파라미터·리덕션·출력 정밀도 독립 설정, 호스트 오프로드 토글, 랭크별 상주/피크 바이트 및 제로-호스트-카피 검증 원격 측정을 제공합니다.

---

### 6.3 5D 및 차세대 LLM 병렬화(TP, PP, Zero-Bubble, DualPipe, CP, Ring/Ulysses, MoE EP)

**논문 인용**
- **M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper & B. Catanzaro (NVIDIA, 2019)**, *"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"*, `arXiv:1909.08053`.
- **D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley 외 (SC21)**, *"Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"*, `arXiv:2104.04473`.
- **H. Liu, M. Zaharia & P. Abbeel (ICLR 2024)**, *"Ring Attention with Blockwise Transformers for Near-Infinite Context"*, `arXiv:2310.01889`.
- **S. A. Jacobs, M. Tanaka, C. Zhang, M. Zhang, S. L. Song, S. Rajbhandari & Y. He (Microsoft, 2023)**, *"DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models"*, `arXiv:2309.14509`.
- **J. Fang & S. Zhao (Tencent, 2024)**, *"USP: A Unified Sequence Parallelism Approach for Long Context Generative AI"*, `arXiv:2405.07719`.
- **P. Qi, X. Wan, G. Huang & M. Lin (ICLR 2024)**, *"Zero Bubble Pipeline Parallelism"*, `arXiv:2401.10241`.
- **DeepSeek-AI (2024)**, *"DeepSeek-V3 Technical Report"* (DualPipe), `arXiv:2412.19437`.

**핵심 시스템 정식화**
- **Megatron-LM 텐서 병렬화**: 열 분할 선형 계층과 행 분할 선형 계층을 쌍으로 결합해 블록당 순·역전파 각 1회(총 2회) `AllReduce`만으로 완전 등가 계산을 달성합니다.
- **Ring Attention vs. DeepSpeed-Ulysses vs. USP**: Ring Attention은 시퀀스 토큰을 분할해 P2P 링 통신으로 K/V 블록을 순환시키며(인과 마스크 부하 균형은 지그재그 순열로 해결), Ulysses는 헤드-시퀀스 `AllToAll`을 수행하고, USP(`HybridUlyssesRingCp`)는 노드 내 NVLink Ulysses와 노드 간 Ring Attention을 2D로 합성합니다.
- **Zero-Bubble 및 DualPipe 파이프라인 병렬화**: 역전파 $B$를 임계 경로의 활성화 그레디언트 $B_x$와 유휴 슬롯에 끼워 넣을 수 있는 가중치 그레디언트 $W$로 분리해 파이프라인 버블을 0에 수렴시키며(`ZB-H1`/`ZB-H2`/`ZB-V`), DualPipe는 양방향 파이프라인 스트림으로 순·역전파 연산과 노드 간 MoE `AllToAll` 통신을 중첩합니다.

**객체별 상세 분석**
- **`DdpGroup`** (`crates/synop-dist/src/parallel/mod.rs`): 버킷화 DDP 그레디언트 `AllReduce` 래퍼입니다.
- **`ColwiseParallelLinear`**, **`RowwiseParallelLinear`**, **`TensorParallelMlp`**, **`AsyncTensorParallelLinear`** (`crates/synop-dist/src/parallel/tp.rs` 및 `llm_parallel/mod.rs`): Megatron-LM 열/행 분할 선형 계층, MLP 블록, GEMM 타일과 `AllGather`/`ReduceScatter`를 중첩하는 비동기 TP입니다.
- **`RingAttentionCp`**, **`ZigZagRingAttentionCp`**, **`UlyssesAllToAllCp`**, **`HybridUlyssesRingCp`**, **`MagiSparseCpEngine`** (`crates/synop-dist/src/parallel/cp.rs` 및 `llm_parallel/mod.rs`): 표준/지그재그 Ring Attention, DeepSpeed-Ulysses `AllToAll`, USP 2D 하이브리드, 초장문 희소 CP 엔진입니다.
- **`PipelineSchedule1F1B`**, **`PipelineAction`**, **`Interleaved1F1BSchedule`**, **`ZeroBubblePpSchedule`**, **`ZeroBubbleVariant`**, **`DualPipeSchedule`** (`crates/synop-dist/src/parallel/pp.rs` 및 `llm_parallel/mod.rs`): 1F1B, 인터리브 가상 스테이지 1F1B, `B`/`W` 분리 Zero Bubble, DeepSeek-V3 양방향 `DualPipeSchedule`의 결정론적 스케줄 상태 머신입니다.
- **`MoEAllToAllDispatcher`**, **`LatentMoEAllToAllDispatcher`**, **`DpAttnEpFfnRouter`** (`crates/synop-dist/src/parallel/ep.rs` 및 `llm_parallel/mod.rs`): 용량 인식 토큰-전문가 `AllToAll` 디스패치/결합기, 잠재 공간 MoE 라우터, DP 어텐션 / EP FFN 분리 라우터입니다.
- **`PdDisaggregationCoordinator`**, **`AutoShardingPropagator`**, **`DistriFusionPatchCache`**, **`SpatialHaloExchange`** (`crates/synop-dist/src/llm_parallel/mod.rs`): 서빙 Prefill-Decode 분리 조율기, 자동 DTensor 배치 전파기, 패치 병렬 디퓨전 캐시, 2D/3D PDE·고해상도 비전용 공간 경계 헤일로 교환기입니다.

---

## 제7부: 그래프, 스파이킹/뉴로모픽, 과학 기계학습 및 가중치 초기화

핵심 크레이트: `crates/synop-nn/src/{domains,gnn,snn,scientific,init}.rs` 및 `crates/synop-math/src/implicit.rs`.

### 7.1 그래프 신경망(GNN) 및 그래프 트랜스포머

**논문 인용**
- **T. N. Kipf & M. Welling (ICLR 2017)**, *"Semi-Supervised Classification with Graph Convolutional Networks"*, `arXiv:1609.02907`.
- **P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò & Y. Bengio (ICLR 2018)**, *"Graph Attention Networks"*, `arXiv:1710.10903`.
- **S. Brody, U. Alon & E. Yahav (ICLR 2022)**, *"How Attentive are Graph Attention Networks?"* (GATv2), `arXiv:2105.14491`.
- **W. L. Hamilton, R. Ying & J. Leskovec (NeurIPS 2017)**, *"Inductive Representation Learning on Large Graphs"* (GraphSAGE), `arXiv:1706.02216`.
- **K. Xu, W. Hu, J. Leskovec & S. Jegelka (ICLR 2019)**, *"How Powerful are Graph Neural Networks?"* (GIN), `arXiv:1810.00826`.
- **J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals & G. E. Dahl (ICML 2017)**, *"Neural Message Passing for Quantum Chemistry"* (MPNN), `arXiv:1704.01212`.
- **M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov & M. Welling (ESWC 2018)**, *"Modeling Relational Data with Graph Convolutional Networks"* (R-GCN), `arXiv:1703.06103`.
- **L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf & D. Beaini (NeurIPS 2022)**, *"Recipe for a General, Powerful, Scalable Graph Transformer"* (GraphGPS), `arXiv:2205.12454`.

**핵심 수학적 정식화**
- **GCN**: 자기 루프를 추가한 대칭 정규화 라플라시안 전파 $H^{(l+1)} = \sigma(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)})$.
- **GAT -> GATv2**: LeakyReLU 비선형성을 어텐션 벡터 내적 *이전*으로 이동시켜($e(h_i, h_j) = a^T \operatorname{LeakyReLU}(W_l h_i + W_r h_j)$) 정적 어텐션 붕괴를 해소한 동적 그래프 어텐션입니다.
- **GraphSAGE / GIN / MPNN / R-GCN / GraphGPS**: 귀납적 이웃 집계 + L2 정규화(GraphSAGE), 1-WL 최대 표현력 단사 다중집합 합 집계(GIN), 엣지 특성 조건부 메시지 전달(MPNN), 기저 분해 $W_r = \sum_b a_{rb} V_b$ 기반 다중 관계 합성곱(R-GCN), 국소 MPNN + 전역 다중 헤드 어텐션 병렬 융합(GraphGPS)을 각각 정식화합니다.

**객체별 상세 분석**
- **`GcnConv`** (`crates/synop-nn/src/domains.rs`): 자기 루프 삽입과 0-차수 가드($\tilde{d}_i = 0 \implies 0$)를 내장한 대칭 차수 정규화 GCN 계층입니다.
- **`GraphBatch`** (`crates/synop-nn/src/gnn.rs`): 노드 특성, COO 엣지 인덱스 `(src, dst)`, 선택적 엣지 속성/관계 ID, 그래프 세그먼트 인덱스를 담는 배치 희소 그래프 컨테이너입니다.
- **`GatV2Conv`**, **`GraphSageConv`**, **`GinConv`**, **`MpnnEdgeConv`**, **`RGcnConv`**, **`GlobalGraphPool`**, **`GraphTransformerGpsBlock`** (`crates/synop-nn/src/gnn.rs`): 안정화된 `scatter_softmax`와 `scatter_reduce` 위에 구축된 다중 헤드 동적 GATv2, 귀납적 GraphSAGE, 학습 가능 $\varepsilon$ GIN, 엣지-MLP MPNN, 기저 공유 R-GCN, 그래프 전역 풀링(`Sum`/`Mean`/`Max`), 병렬 국소-전역 GraphGPS 블록입니다.

---

### 7.2 스파이킹 및 뉴로모픽 신경망(SNN)

**논문 인용**
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE SPM 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.
- **W. Fang, Z. Yu, Y. Chen, T. Masquelier, T. Huang & Y. Tian (ICCV 2021)**, *"Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks"* (PLIF), `arXiv:2007.05785`.
- **G. Bellec, D. Salaj, A. Subramoney, R. Legenstein & W. Maass (NeurIPS 2018)**, *"Long short-term memory and learning-to-learn in networks of spiking neurons"* (LSNN / ALIF), `arXiv:1803.09574`.
- **G. Bellec, F. Scherr, A. Subramoney, E. Hajek, D. Salaj, R. Legenstein & W. Maass (Nature Communications 2020)**, *"A solution to the learning dilemma for recurrent networks of spiking neurons"* (e-prop), *Nat. Commun.* 11:3625.
- **E. M. Izhikevich (IEEE TNN 2003)**, *"Simple Model of Spiking Neurons"*, *IEEE Trans. Neural Networks*, 14(6):1569–1572.
- **R. Brette & W. Gerstner (J. Neurophysiology 2005)**, *"Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity"* (AdEx), *J. Neurophysiol.* 94(5):3637–3642.
- **Z. Zhou, Y. Zhu, C. He, Y. Wang, S. Yan, Y. Tian & L. Yuan (ICLR 2023)**, *"Spikformer: When Spiking Neural Network Meets Transformer"*, `arXiv:2209.15425`.

**핵심 수학적 정식화**
- **PLIF / ALIF / AdEx / Izhikevich**: 시그모이드 파라미터화 막 시정수 $\tau = 1/\sigma(a) \in (1, \infty)$와 대리 미분 $\psi'(U - V_{\text{th}})$ (PLIF), 장기 작업 기억용 적응 임계치 $A[t] = V_{\text{th}} + \beta b[t]$ (ALIF), 오버플로우 클램프 지수 발화(AdEx), 4대 피질 발화 패턴(RS/IB/CH/FS)을 재현하는 2변수 ODE(Izhikevich)를 구현합니다.
- **e-prop & Spikformer**: 국소 적격성 흔적 $e_{ji}^t$와 하향 학습 신호 $L_j^t$의 곱으로 $O(1)$ 메모리 온라인 학습을 수행하며(e-prop), Spikformer는 소프트맥스와 부동소수점 곱셈을 제거한 이진 스파이크 자기 어텐션 $\operatorname{SSA}(Q_s, K_s, V_s) = \operatorname{SN}(Q_s K_s^T V_s \cdot s)$을 실행합니다.

**객체별 상세 분석**
- **`PlifNeuron`**, **`AlifNeuron`**, **`IzhikevichNeuron`**, **`AelifNeuron`**, **`AelifSpikingBlock`** (`crates/synop-nn/src/snn/neurons.rs` 및 `blocks.rs`): `SurrogateEvaluator` 역전파 훅이 결합된 학습 가능 막 감쇠 `PlifNeuron`, 적응 임계치 `AlifNeuron`, 서브스텝 오일러 적분으로 2차 발산을 방지하는 `IzhikevichNeuron`, 지수 클램프 AdEx `AelifNeuron` 및 다중 타임스텝 `AelifSpikingBlock`입니다.
- **`BitPackedSpikeLinear`** (`crates/synop-nn/src/snn/blocks.rs`): `BitPackedWord` + `ActiveBitIter`를 소비해 발화 뉴런에만 곱셈 없는 희소 가중치 누산을 수행하는 이벤트 구동 시냅스 선형 계층입니다.
- **`EpropLinear`**, **`StdpSynapse`** (`crates/synop-nn/src/snn/plasticity.rs`): BPTT 테이프 전개 없는 $O(1)$-메모리 온라인 `EpropLinear`과 지수 흔적 기반 생물학적 가소성 `StdpSynapse`입니다.
- **`SpikformerBlock`**, **`SpikformerConfig`** (`crates/synop-nn/src/snn/blocks.rs`): 소프트맥스 없는 스파이킹 자기 어텐션(SSA)과 스파이킹 MLP 잔차 경로를 갖춘 완전한 Spikformer 블록입니다.

---

### 7.3 과학 기계학습(Neural ODE, DEQ, FNO, PINN, TTT-Linear)

**논문 인용**
- **R. T. Q. Chen, Y. Rubanova, J. Bettencourt & D. Duvenaud (NeurIPS 2018)**, *"Neural Ordinary Differential Equations"*, `arXiv:1806.07366`.
- **S. Bai, J. Z. Kolter & V. Koltun (NeurIPS 2019)**, *"Deep Equilibrium Models"*, `arXiv:1909.01377`.
- **Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart & A. Anandkumar (ICLR 2021)**, *"Fourier Neural Operator for Parametric Partial Differential Equations"*, `arXiv:2010.08895`.
- **M. Raissi, P. Perdikaris & G. E. Karniadakis (J. Comput. Phys. 2019)**, *"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations"*, *J. Comput. Phys.* 378:686–707.
- **Y. Sun, X. Li, K. Dalal 외 (2024 / ICML 2025)**, *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"* (TTT-Linear), `arXiv:2407.04620`.
- *비교 문헌 포지셔닝(독립 struct 미구현)*: **Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou & M. Tegmark (ICLR 2025)**, *"KAN: Kolmogorov-Arnold Networks"*, `arXiv:2404.19756`.

**핵심 수학적 정식화**
- **Neural ODE 수반법**: RK4로 $\frac{dz}{dt} = f_\theta(z, t)$를 순전파한 뒤 증강 수반 상태 $\frac{da}{dt} = -a^T \frac{\partial f}{\partial z}$를 역시간 적분하여 $O(1)$ 메모리로 정확 그레디언트를 계산합니다.
- **음함수 정리(DEQ)**: 고정점 $z^* = f_\theta(z^*, x)$에서 선형 수반 방정식 $(I - J_{f, z^*})^T u = \frac{\partial \mathcal{L}}{\partial z^*}$를 행렬-프리 GMRES(`KrylovIterativeSolver::solve_gmres`)로 풀어 반복 히스토리 저장 없이 미분합니다.
- **FNO 2D / PINN / TTT-Linear**: 저주파 $(k_{\max,1}, k_{\max,2})$ 절단 푸리에 스펙트럼 합성곱 $\mathcal{F}^{-1}(R_\phi \cdot \mathcal{F}(v)) + W v$ (FNO), `DualTensor` 순방향 테일러 제트 기반 고차 PDE 잔차 미분(PINN), 은닉 상태를 자기지도 경사하강법으로 온라인 갱신하는 고속 가중치 행렬 $W_t = W_{t-1} - \eta \nabla_W \|W_{t-1}\theta_K x_t - \theta_V x_t\|_2^2$ (TTT-Linear)를 정식화합니다.

**객체별 상세 분석**
- **`NeuralOdeAdjoint`** (`crates/synop-math/src/implicit.rs`): RK4 순전파와 $O(1)$-메모리 역시간 증강 수반 솔버를 결합한 연속 깊이 미분 모듈입니다.
- **`ImplicitIftSolver`** (`crates/synop-math/src/implicit.rs`): 고정점 솔버와 GMRES 기반 음함수 정리 역전파를 통합한 DEQ 엔진입니다.
- **`pinn_pde_derivatives`** (`crates/synop-math/src/implicit.rs`): `DualTensor` 제트를 이용해 1차·2차 편미분(그레디언트·라플라시안)을 정밀 계산하는 PINN 헬퍼입니다.
- **`SpectralConv2d`**, **`Fno2dBlock`** (`crates/synop-nn/src/scientific.rs`): 2D FFT, 양·음 켤레 주파수 모서리의 `Complex64` 절단 가중치 곱, 역 2D FFT 및 국소 $1 \times 1$ 우회 결합을 구현한 해상도 불변 2D FNO 블록입니다.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`): 미니배치 청크 단위 내부 자기지도 고속 가중치 갱신과 LayerNorm 안정화를 수행하는 선형 복잡도 TTT 계층입니다.
- **KAN 아키텍처 포지셔닝**: SynOP은 별도의 B-스플라인 `KanLayer` 독립 struct를 제공하지 않으며, 연속 함수·연산자 근사 영역을 스펙트럼 전역 연산자(`Fno2dBlock`), 연속 동역학(`NeuralOdeAdjoint`), 음함수 고정점(`ImplicitIftSolver`), 순방향 제트 PDE 잔차(`pinn_pde_derivatives`)로 커버합니다.

---

### 7.4 분산 보존 및 Haar-직교 가중치 초기화

**논문 인용**
- **X. Glorot & Y. Bengio (AISTATS 2010)**, *"Understanding the Difficulty of Training Deep Feedforward Neural Networks"*, *PMLR* 9:249–256.
- **K. He, X. Zhang, S. Ren & J. Sun (ICCV 2015)**, *"Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification"*, `arXiv:1502.01852`.
- **A. M. Saxe, J. L. McClelland & S. Ganguli (ICLR 2014)**, *"Exact solutions to the nonlinear dynamics of learning in deep linear neural networks"*, `arXiv:1312.6120`.
- **F. Mezzadri (Notices of the AMS 2007)**, *"How to Generate Random Matrices from the Classical Compact Groups"*, `arXiv:math-ph/0609050`.

**핵심 수학적 정식화**
Xavier/Glorot($\operatorname{Var}(W) = \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}$)와 Kaiming/He($\operatorname{Var}(W) = \frac{2}{(1 + a^2)\text{fan}_{\text{mode}}}$)가 활성화·그레디언트 분산을 보존하는 반면, 직교 초기화는 모든 초기 특이값을 $\sigma_i = 1$(동역학적 등거리성)에 배치합니다. 단순 QR 분해 $G = QR$은 $R$ 대각 부호 편향으로 인해 Haar 균등 분포를 따르지 않으므로, Mezzadri(2007) 부호 보정 $Q_{\text{Haar}} = Q \cdot \operatorname{diag}(\operatorname{sign}(\operatorname{diag}(R)))$이 필수적입니다.

**객체별 상세 분석**
- **`xavier_uniform`**, **`xavier_normal`**, **`kaiming_uniform`**, **`kaiming_normal`**, **`trunc_normal`**, **`orthogonal`**, **`constant`**, **`zeros`**, **`ones`** (`crates/synop-nn/src/init.rs`): 결정론적 `PhiloxRng` 시드 기반 순수 Rust 초기화 함수군입니다. `orthogonal`은 FP64 Householder QR 분해 후 Mezzadri 대각 부호 보정(`diag(R) -> +1`)을 적용하며, `trunc_normal`은 꼬리 절단 스파이크 없는 역-CDF/기각 샘플링을 수행합니다.

---

## 제8부: 스펙트럼, 그레디언트, 노름 및 양자화 진단

핵심 크레이트: `crates/synop-inspect/src/` (`#![forbid(unsafe_code)]`, 외부 의존성 0개, 엄격한 읽기 전용 원격 측정 분리).

### 8.1 야코비안 동역학적 등거리성, 헤시안 스펙트럼, 표현 CKA, SmoothQuant 및 중꼬리 ESD

**논문 인용**
- **Z. Yao, A. Gholami, K. Keutzer & M. W. Mahoney (IEEE BigData 2020)**, *"PyHessian: Neural Networks Through the Lens of the Hessian"*, `arXiv:1912.07145`.
- **S. Kornblith, M. Norouzi, H. Lee & G. Hinton (ICML 2019)**, *"Similarity of Neural Network Representations Revisited"* (Linear CKA), `arXiv:1905.00414`.
- **C. H. Martin & M. W. Mahoney (JMLR 2021)**, *"Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning"*, `arXiv:1810.01075`.
- **G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth & S. Han (ICML 2023)**, *"SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"*, `arXiv:2211.10438`.

**핵심 수학적 정식화**
- **동역학적 등거리성 및 행렬-프리 부분공간 SVD**: 결정론적 Rademacher Hutchinson 프로브로 $\chi_1 = \frac{1}{m}\|J\|_F^2$를 추정하고, $J^T J$에 대한 2패스 MGS 직교화 부분공간 반복 + Rayleigh-Ritz 순환 야코비 고유값 분해로 상위 $k$개 특이값을 $O(k(m+n))$ 메모리에 추출합니다.
- **Richardson 4차 유한차분**: $D_{\text{Rich}}^{(4)} f(x) = \frac{4 D_c(h/2) - D_c(h)}{3} = f'(x) + O(h^4)$로 $O(h^2)$ 절단 오차를 제거합니다.
- **선형 CKA(Kornblith 외 2019)**: 직교 변환·등방 스케일 불변 표현 유사도 $\operatorname{CKA}_{\text{lin}}(X, Y) = \frac{\|\tilde{Y}^T \tilde{X}\|_F^2}{\|\tilde{X}^T \tilde{X}\|_F \|\tilde{Y}^T \tilde{Y}\|_F}$.
- **SmoothQuant 채널 평활화(Xiao 외 2023)**: $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$로 활성화 아웃라이어 난이도를 가중치로 등가 이관합니다.
- **중꼬리 자기정규화(Martin & Mahoney 2021)**: $W^T W$의 경험적 스펙트럼 밀도(ESD)와 Marchenko-Pastur 벌크 경계 $\lambda_+ = \sigma^2(1 + \sqrt{Q})^2$를 비교하고 Hill 멱법칙 꼬리 지수 $\hat{\alpha}$를 적합해 과소학습($\alpha > 4$)·과상관($\alpha < 2$) 계층을 진단합니다.

**객체별 상세 분석**
- **`JacobianLens`**, **`JacobianLensConfig`**, **`JacobianSpectrumReport`**, **`LayerIsometryRecord`**, **`DynamicalIsometryProfile`**, **`SensitivityMap`** (`crates/synop-inspect/src/jacobian_lens/`): $\min(m, n) \le 32$일 때는 자동 정확 야코비안 전개(`exact_jacobian_from_jvp`/`vjp`/`fd` + 순환 야코비 SVD)를, 초과 시에는 `analyze_matrix_free`(Philox Rademacher Hutchinson + MGS2 부분공간 반복 + Rayleigh-Ritz)를 자동 선택해 누적 로그 이득, 소실·폭발·랭크 붕괴를 계층별로 보고합니다.
- **`GradientChecker`**, **`GradCheckConfig`**, **`FiniteDiffMethod`**, **`GradCheckReport`**, **`AdjointCheckReport`**, **`HessianSymmetryReport`**, **`DeterminismCheckReport`** (`crates/synop-inspect/src/grad_checker/`): `Forward1st`/`Central2nd`/`Richardson4th` 유한차분 대비 해석 미분 오차, 수반 일관성 $\langle Jv, u \rangle = \langle v, J^T u \rangle$, 헤시안 대칭성, 비트 동일 결정론을 검증합니다.
- **`NormChecker`**, **`NormCheckerConfig`**, **`TensorNormMetrics`**, **`LayerNormInput`**, **`LayerNormHealth`**, **`LayerFlowRatio`**, **`NormCheckReport`** (`crates/synop-inspect/src/norm_checker/`): 계층별 L1/L2/Linf/RMS 노름, 인접 계층 흐름 비율, 비활성·포화 뉴런을 감시합니다.
- **`DiagnosticsSuite`**, **`DiagnosticsSnapshot`**, **`NormLayerSummary`**, **`JacobianLayerSummary`**, **`GradCheckSummary`** (`crates/synop-inspect/src/diagnostics/`): 노름·야코비안·그레디언트 검증 결과를 단일 스냅샷으로 통합합니다.
- **`HessianSpectrumProbe`**, **`HessianSpectrumReport`** (`crates/synop-inspect/src/ext/probes.rs`): `HvpLinearOperator`를 소비하는 PyHessian 스타일 행렬-프리 상위 $k$개 헤시안 고유값 및 Hutchinson 대각합 프로브입니다.
- **`ActivationDistributionProbe`**, **`ActivationStatsRecord`**, **`ChannelEqualizationPlan`** (`crates/synop-inspect/src/ext/probes.rs`): 채널별 첨도·최댓값 통계와 0-채널 가드가 포함된 읽기 전용 SmoothQuant 평활화 스케일(`ChannelEqualizationPlan`)을 산출합니다.
- **`RepresentationSimilarityProbe`** (`crates/synop-inspect/src/ext/probes.rs`): 선형 CKA 및 직교 Procrustes 정렬 거리를 계산합니다.
- **`QuantSensitivityForensics`**, **`LayerQuantMetrics`**, **`CustomQuantMetrics`**, **`QuantPathRecommendation`**, **`QuantRecommendationReport`** (`crates/synop-inspect/src/ext/quant_forensics.rs`): 26종 내장 `QuantScheme`과 외부 `CustomQuantId`를 실제 `QuantBlockRegistry` 코덱으로 섀도우 인·디코딩하여 FP64 신호/잡음 에너지를 누산한 뒤 즉시 폐기($O(1)$ 메모리)하고, `min_safe_sqnr_db` 기준을 만족하는 혼합 정밀도 권고(`QuantRecommendationReport`)를 생성합니다.
- **`ParamGeometryConfig`**, **`ParamMatrixSpectralAnalyzer`**, **`ParamDistributionAnalyzer`**, **`ParamSnapshotDeltaAnalyzer`** (`crates/synop-inspect/src/param_grad.rs`): 64바이트 `#[repr(C)]` 설정 기반 ESD 스펙트럼, Marchenko-Pastur 경계, Hill 멱법칙 지수 $\hat{\alpha}$, 파라미터 분포 및 체크포인트 간 드리프트 분석기입니다.
- **`GradTap`**, **`GradConflictAnalyzer`**, **`GradScaleAndSnrAnalyzer`**, **`scan_non_finite`** (`crates/synop-inspect/src/param_grad.rs`): 다중 태스크 그레디언트 코사인 충돌, 업데이트 비율/SNR 및 비유한 값 스캐너입니다.
- **`ActiveSessionRegistry`**, **`ProbeSession`**, **`StepBoundaryMarker`**, **`OnlineWelfordState`**, **`WeightAuditor`**, **`WeightEditor`** (`crates/synop-inspect/src/`): 스레드 안전 세션 관리, Chan-Welford 온라인 분산(`OnlineWelfordState`), 읽기 전용 감사(`WeightAuditor`)와 명시적 편집(`WeightEditor`)의 엄격한 권한 분리입니다.

---

## 제9부: 제로-피클 모델 I/O 및 중앙 허브-앤-스포크 트랜스파일레이션

핵심 크레이트: `crates/synop-io/src/` 및 `crates/synop-translate/src/` (`#![forbid(unsafe_code)]`, 외부 의존성 0개).

### 9.1 제로-카피 Safetensors v1, GGUF v3 및 병렬 데이터 로더

**핵심 시스템 정식화**
Python `pickle` 역직렬화를 완전 배제해 임의 코드 실행(ACE) 공격 표면을 제거하고, OS 가상 메모리(`mmap` / `MapViewOfFile`)로 수 기가바이트 모델 파일을 힙 복사 없이 주소 공간에 직접 매핑합니다. 모든 헤더 파서는 뷰 반환 전 정수 오버플로우, 텐서 바이트 구간 중첩, 정렬 위반을 엄격히 차단합니다.

**객체별 상세 분석**
- **`MmapFile`** (`crates/synop-io/src/mmap.rs`): POSIX `mmap`/`munmap` 및 Windows `MapViewOfFile` 시스콜을 `synop_hal::OsMmapFile` PAL 계층으로만 위임해 `synop-hal` 외부에 원시 OS FFI가 노출되지 않도록 격리한 크로스-OS 읽기 전용 메모리 맵 핸들입니다.
- **`serialize_safetensors`**, **`serialize_safetensors_with_metadata`**, **`save_safetensors`**, **`deserialize_safetensors`**, **`load_safetensors`**, **`IoError`**, **`IoResult`** (`crates/synop-io/src/safetensors.rs`): 8바이트 리틀엔디안 JSON 헤더 길이, 비중첩 `[start, end)` 구간, 원소 수-바이트 정합성 및 `__metadata__` 보존을 검증하는 무의존 Safetensors v1 코덱입니다.
- **`GgufFile`**, **`GgufWriter`**, **`GgufMetaValue`**, **`GgufTensorInfo`**, **`ggml_type_to_storage_format`**, **`ggml_tensor_byte_len`** (`crates/synop-io/src/gguf.rs`): 정렬 텐서 페이로드와 타입 KV 메타데이터(`GgufMetaValue`)를 지원하며, `GGML_TYPE_{F32,F16,BF16,Q4_0,Q8_0,Q4_K,Q5_K,Q6_K,IQ2_XXS}`를 `synop_dtype::StorageFormat`으로 직결해 `QuantBlockRegistry`에서 즉시 디코딩할 수 있는 GGUF v3 리더/라이터입니다.
- **`DataLoaderConfig`**, **`Dataset`**, **`MapDataset`**, **`VecDataset`**, **`ParallelDataLoader`**, **`SamplerKind`** (`crates/synop-io/src/`): 결정론적 `PhiloxRng` 셔플과 순차·무작위·분산 샤딩 `SamplerKind` 정책을 지원하는 유계 프리페치 병렬 데이터 로더입니다.

---

### 9.2 중앙 허브-앤-스포크 모델 IR 및 가중치 대수

**핵심 시스템 정식화**
$D$개 ML 프레임워크 간 직접 AST 변환은 $O(D^2)$ 조합 폭발을 초래합니다. SynOP은 정규 **허브-앤-스포크 IR**(`SynopCanonicalModel`)로 변환 복잡도를 $O(D)$로 축소하고, 가역성이 증명된 텐서 레이아웃 및 RoPE 회전 임베딩 **가중치 대수(Weight Algebra)** 변환을 결합합니다.

**객체별 상세 분석**
- **`SynopTranslationHub`**, **`HubTranslationReceipt`**, **`SynopCanonicalModel`**, **`FrameworkDialect`** (`crates/synop-translate/src/lib.rs` 및 `ir/types.rs`): 7종 방언(`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`)을 지원하는 중앙 변환 허브(`transpile`, `transpile_hf_config`, `weave_all`)와 검증 영수증(`HubTranslationReceipt`)입니다.
- **`CanonicalDType`**, **`TensorLayout`**, **`ParamRole`**, **`ParamSpec`**, **`LayerKind`** (`crates/synop-translate/src/ir/types.rs`): 텐서 레이아웃(`RowMajor`, `OutIn`, `InOut`, `Oihw`, `Hwio`, `Nchw`, `Nhwc`), 파라미터 역할, 계층 토폴로지를 프레임워크 중립적으로 기술합니다.
- **`DialectVerifier`**, **`VerificationReport`**, **`CodeEmitter`**, **`EmittedArtifact`**, **`HfIngest`**, **`ingest_hf_config_json`**, **`HubOracle`**, **`EquivalenceVerifier`**, **`certify_model_hub`**, **`RewriteRegistry`** (`crates/synop-translate/src/`): HuggingFace `config.json` 인제스트(`HfIngest`), 정규 그래프 재작성(`RewriteRegistry`), 방언 코드 생성(`CodeEmitter`), 왕복 수치·구조 동치 인증(`HubOracle`, `EquivalenceVerifier`, `certify_model_hub`) 파이프라인입니다.
- **`WeightTranslator`**, **`WeightRemapPlan`**, **`WeightRemapEntry`**, **`WeightTransform`**, **`build_remap_plan`**, **`apply_remap_plan`**, **`transpose_2d_f32`**, **`transpose_oihw_to_hwio_f32`**, **`transpose_hwio_to_oihw_f32`**, **`split_fused_qkv_f32`**, **`fuse_qkv_f32`**, **`rope_interleaved_to_half_f32`**, **`rope_half_to_interleaved_f32`** (`crates/synop-translate/src/weights/algebra.rs`): PyTorch(`OutIn`/`Oihw`) <-> Flax/JAX(`InOut`/`Hwio`) 레이아웃 전치, 융합/분리 QKV 프로젝션, 인터리브/반분할(rotate-half) RoPE 가중치 순열을 정밀도 손실 없이 양방향 변환합니다.

---

## 제10부: 네이티브 CUTLASS 3.x CuTe/EVT 대수 및 SubCubic-LLM Strassen–Winograd 실행

핵심 크레이트: `crates/synop-compute/src/{cute.rs, evt.rs, subcubic.rs, kernels/subcubic_cuda.rs, kernels/shaders/subcubic_sw.cu}`, `crates/synop-dist/src/subcubic_comm.rs`, `crates/synop-serve/src/exec/subcubic_kv.rs`. 연계 개념 가이드: [네이티브 CUTLASS 3.x 엔진(CuTe + PVT/EVT) 및 SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md).

### 10.1 CuTe 레이아웃 대수, 대합 SMEM 스위즐 및 조립형 PVT/EVT 방문자 트리

**논문 및 명세 인용**
- **Z. Chen, A. Kerr, R. Cai, J. Kosaian, H. Wu, Y. Ding & Y. Xie (NVIDIA / UCSB, 2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` (Distinguished Artifact Award).
- **NVIDIA CUTLASS 3.x 공식 아키텍처 문서**, *"CUTLASS 3.x: Orthogonal, Reusable, and Composable Abstractions for GEMM Kernel Design (CuTe Layout Algebra & Collective Mainloop)"*.

**핵심 수학적 정식화**
CuTe 계층 레이아웃 $L = (S, D)$는 다중 인덱스 좌표 $c = (c_0, \dots, c_{r-1})$를 내적 $\phi_L(c) = \sum_i c_i d_i$로 선형 오프셋에 사상하며, 모드 병합(`coalesce`), 직교 보완(`complement`), 레이아웃 합성($(A \circ B)(c) = A(B(c))$), 논리 타일링($A \oslash B = A \circ (B, B^*)$)에 닫혀 있습니다. 공유 메모리 뱅크 충돌 회피는 비트-XOR 스위즐 원자로 표현됩니다.
$$
\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right), \quad S \ge B \implies \mathrm{Swizzle}^2 = \mathrm{Id}.
$$
프롤로그 전처리(PVT)와 에필로그 후처리(EVT)를 융합하면 레지스터 내에서 $Y = \mathcal{E}(\mathrm{GEMM}(\mathcal{P}_A(A), B), \{\mathrm{Aux}_k\})$를 단일 패스로 평가하여 중간 HBM 왕복을 제거합니다.

**객체별 상세 분석 (`cute.rs` 및 `evt.rs`)**
- **`QuadrantId`** (`crates/synop-compute/src/cute.rs`): $2\times 2$ 블록 분할을 인덱싱하는 `#[repr(u8)]` 사분면 태그(`Q00 = 0`, `Q01 = 1`, `Q10 = 2`, `Q11 = 3`)입니다.
- **`CuteQuadrantSlice`** (`crates/synop-compute/src/cute.rs`): 부모 `[parent_rows, parent_cols]` 행렬의 단일 사분면을 가리키는 제로-카피 논리 뷰로, `row_offset`, `col_offset`, `padded_rows`, `padded_cols`, `CuteLayout`, `base_offset()`, `parent_offset(local_r, local_c)` 및 홀수 차원 가드 `needs_padding()`을 제공합니다.
- **`CuteLayout`** (`crates/synop-compute/src/cute.rs`): 계층적 `(shape, stride)` 좌표 대수 구조체로 `row_major`, `col_major`, `rank`, `size`, `cosize`, `is_contiguous`, `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce`, `complement`, `composition`, `logical_divide`, `quadrant_views_2x2`를 제공합니다.
- **`quadrant_views_2x2`** (`crates/synop-compute/src/cute.rs`): 비어 있지 않은 임의의 2차원 형상에 대해 `[CuteQuadrantSlice; 4]` $2\times 2$ 분할 뷰를 구성합니다.
- **`SwizzleAtom`** (`crates/synop-compute/src/cute.rs`): `s_shift >= b_bits` 대합 조건을 검증하는 `(b_bits, m_base, s_shift)` XOR 스위즐로, `identity()`, `smem_bank_conflict_free_f16()`(`<3,3,3>`), `smem_bank_conflict_free_fp8()`(`<3,4,3>`), `smem_bank_conflict_free_f32()`(`<3,2,3>`), `apply(offset)`을 제공합니다.
- **`TiledMmaAtom`** (`crates/synop-compute/src/cute.rs`): 하드웨어 세대별 MMA 타일 서술자(`Sm80Mma16x8x16F16`, `Sm89Fp8Mma16x8x32`, `Sm90Wgmma64x128x16`, `Sm100Tcgen05Mma128x256`, `Sm120BlockScaledFp4Mma`, `CpuAvx2Fma8x8`)와 `tile_mnk()`, `for_gpu_profile(GpuArchProfile)`을 제공합니다.
- **`MainloopSchedule`** (`crates/synop-compute/src/cute.rs`): 집단 메인루프 파이프라인 정책(`MultiStageCpAsync`, `WarpSpecializedTmaWgmma`, `Tcgen05Tmem`, `BlockScaledMma`, `CpuTiled`)과 통신 전용 워프 옵션을 선택합니다(`for_gpu_profile`, `default_swizzle`).
- **`MAX_EVT_DEPTH`** (`crates/synop-compute/src/evt.rs`): 비정상적 방문자 트리 재귀를 차단하는 컴파일 타임 깊이 상한(`32`)입니다.
- **`PrologueVisitor`** (`crates/synop-compute/src/evt.rs`): 조립형 PVT 입력 변환(`Identity`, `RowColPermute`, `ScaleAndBias`, `DequantFp8E4m3ToBf16`, `SubCubicInputSumPrep { linear_weights: [i8; 4] }`)과 `is_identity()`, `validate_and_output_shape(m, k)` 검증을 제공합니다.
- **`EpilogueNode`** (`crates/synop-compute/src/evt.rs`): 대수적 EVT AST(`AccumLoad`, `AuxLoad`, `RowBiasBroadcast`, `ScalarConst`, `Add`, `Sub`, `Mul`, `LinearComb`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3`, `RoundBf16`)와 트리 생성 헬퍼를 제공합니다.
- **`EvtPlan`** (`crates/synop-compute/src/evt.rs`): 검증된 PVT+EVT 실행 계획으로 `depth`, `has_swiglu_interleaved`, `required_aux_slots`, `eliminated_hbm_roundtrips` 및 CUDA 코드 생성기 `emit_cuda_epilogue_expr`를 노출합니다.
- **`evt_matmul`** (`crates/synop-compute/src/evt.rs`): CPU와 CUDA NVRTC(`synop_evt_tiled_gemm_f32`) 양쪽에서 임의의 검증된 `PrologueVisitor`·`EpilogueNode` 트리를 단일 패스로 실행하는 통합 융합 GEMM입니다.

---

### 10.2 Strassen–Winograd 대수, 이상치 균형 저정밀 순열 및 SwiGLU 퓨전

**논문 인용**
- **V. Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
- **S. Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
- **A. Jangda (Microsoft Research, 2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
- **A. Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**핵심 수학적 정식화**
Winograd의 15-덧셈 변형은 $2\times 2$ 블록 곱셈을 8회에서 7회 부분 GEMM으로 축소하여 점근 복잡도 $O(n^{\log_2 7}) \approx O(n^{2.807})$, Level 1 이론 FLOP 비율 $7/8 = 0.875$, Level 2 비율 $49/64 = 0.765625$를 달성합니다.
$$
S_0 = A_{10} + A_{11},\; S_1 = S_0 - A_{00},\; S_2 = A_{00} - A_{10},\; S_3 = A_{01} - S_1, \quad T_0 = B_{01} - B_{00},\; T_1 = B_{11} - T_0,\; T_2 = B_{11} - B_{01},\; T_3 = B_{10} - T_1
$$
$$
M_0 = A_{00}B_{00},\; M_1 = A_{01}B_{10},\; M_2 = S_0 T_0,\; M_3 = S_1 T_1,\; M_4 = S_2 T_2,\; M_5 = S_3 B_{11},\; M_6 = A_{11} T_3
$$
$$
U_1 = M_0 + M_3,\; U_2 = U_1 + M_4,\; U_3 = U_1 + M_2,\quad C_{00} = M_0 + M_1,\; C_{01} = U_3 + M_5,\; C_{10} = U_2 + M_6,\; C_{11} = U_2 + M_2.
$$
BF16/FP8/FP4에서 LLM 이상치 채널 증폭을 상쇄하기 위해 직교 순열 행렬로 항등식 $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$를 유지하며 고에너지 채널을 대향 사분면에 균형 배치하고, 입력합($\mathcal{K}_1$)·EVT 출력합($6\times\mathcal{K}_4$)·열-인터리브 SwiGLU($W_{\text{interleaved}} = [\dots, w_{\text{up}, j}, w_{\text{gate}, j}, \dots]$)를 융합합니다.

**객체별 상세 분석 (`subcubic.rs` 및 `kernels/shaders/subcubic_sw.cu`)**
- **`SubCubicRecursion`** (`crates/synop-compute/src/subcubic.rs`): 재귀 깊이 열거형(`Cubic`: 부분 GEMM 1회 / $1.0\times$, `SwLevel1`: 7회 / $0.875\times$ / `1×K1 + 6×K4`, `SwLevel2`: 49회 / $0.765625\times$ / `8×K1 + 48×K4`)입니다.
- **`SubCubicPrecisionMode`** (`crates/synop-compute/src/subcubic.rs`): 정밀도·오차 제어 정책(`Fp32`, `Bf16`, `Fp8E4m3Bf16Out`, `Fp4E2m1Bf16Out`)으로 `preserves_bf16_output()`를 통해 FP8/FP4 부분 GEMM 시에도 출력합 누산을 BF16으로 보존합니다.
- **`SubCubicConfig`** (`crates/synop-compute/src/subcubic.rs`): 실행 설정(`recursion`, `precision`, `enable_permutation`, `cubic_cutoff_min_dim`, `sw2_min_dim`, `seed`) 및 프리셋(`sw1_f32`, `sw2_f32`, `sw1_bf16`, `sw1_fp8_bf16_out`, `sw1_fp4_bf16_out`)입니다.
- **`SubCubicPlan`** (`crates/synop-compute/src/subcubic.rs`): 결정론적 실행 계획(`select`, `select_for_profile`)으로 `theoretical_flop_ratio`, `sub_gemm_count`, `k1_count`, `k4_count`, `mainloop_schedule`, `precision`, `enable_permutation`을 반환합니다.
- **`SubCubicPermutationPlan`** (`crates/synop-compute/src/subcubic.rs`): 행·$K$·열 정/역순열(`identity`, `build_balanced`, SwiGLU 쌍 보존 균형 순열)을 계산하여 사분면 간 동적 범위를 균등화합니다.
- **`PrecomputedWeightInputSums`** (`crates/synop-compute/src/subcubic.rs`): 고정 추론 가중치의 7개 Winograd 피연산자 `(b00, b10, b11, t0, t1, t2, t3)`와 순열을 사전 계산(`precompute`, `memory_bytes`)해 런타임 가중치 덧셈 트래픽을 제거합니다.
- **`subcubic_matmul`**, **`subcubic_matmul_with_cached_weights`**, **`pack_swiglu_interleaved_weights`**, **`subcubic_matmul_swiglu_fused`** (`crates/synop-compute/src/subcubic.rs`): CPU와 NVRTC CUDA(`synop_subcubic_k1_input_sums_f32`, `synop_subcubic_w_input_sums_f32`, `synop_subcubic_k4_output_combine_evt_f32`) 기반 Strassen–Winograd GEMM 및 열-인터리브 SwiGLU 융합 커널입니다.

---

### 10.3 SubCubic-LLM TP 통신 중첩 및 4-상태 KV↔$I^W$ 이진 퇴거 메모리 컨트롤러

**논문 인용**
- **A. Jangda (2026)**, **SubCubic-LLM**, `arXiv:2612.40290` (5–6절: 사분면 의존성 타일 인터리빙 및 동적 KV/$I^W$ 메모리 공동 관리).

**객체별 상세 분석 (`synop-dist::subcubic_comm` 및 `synop-serve::exec::subcubic_kv`)**
- **`SwSubProductId`**, **`SwOutputQuadrant`**, **`SwOutputDependencyGraph`** (`crates/synop-dist/src/subcubic_comm.rs`): 비트마스크 의존성 DAG(`M0..M6` -> `C00:{M0,M1}`, `C01:{M0,M2,M3,M5}`, `C11:{M0,M2,M3,M4}`, `C10:{M0,M2,M3,M4,M6}`)와 `newly_ready_quadrants`, `validate_topological_order`, `validate_schedule` 검증기입니다.
- **`TileOpStep`**, **`TileInterleaveStats`**, **`SubCubicTileInterleaver`** (`crates/synop-dist/src/subcubic_comm.rs`): 단순 스케줄(`build_naive_schedule`, 최대 유휴 간격 `2` 웨이브) 대비 인접 2-타일 인터리빙(`build_interleaved_schedule`)으로 최대 유휴 간격을 `<= 1` 웨이브로 압축하고 활성 타일을 최대 2개로 제한합니다.
- **`CommWarpDescriptor`**, **`CommOverlapTelemetry`**, **`DispatchedQuadrantCollective`**, **`SubCubicCommQueue`**, **`AllRanksQuadrantTiles`**, **`subcubic_tp_allreduce_overlapped_all_ranks`**, **`subcubic_tp_allreduce_overlapped`** (`crates/synop-dist/src/subcubic_comm.rs`): 준비된 출력 사분면을 유한 통신 큐에 적재하고 `NcclCollectiveBackend`에 비동기 `AllReduce`를 중첩 발행합니다.
- **`DEFAULT_SW1_FLOP_FACTOR`**, **`DEFAULT_SW2_FLOP_FACTOR`**, **`SubCubicKvIwState`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): `#![forbid(unsafe_code)]` 및 `INV-5`(Layer 6 임포트 0건) 하의 정확한 `#[repr(u8)]` 4-상태 동적 메모리 FSM(`LowKtFullIw = 0`, `HighKtFullIw = 1`, `LargeKtPartialIw = 2`, `FreeKtPartialIw = 3`)입니다.
- **`dyadic_eviction_order`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): BFS 이진 분할 중점 순열(예: `8 -> [4, 2, 6, 1, 3, 5, 7, 0]`)로 CPU로 퇴거된 $I^W$ 그룹 간 GPU 상주 계층 간격을 최대화합니다.
- **`SubCubicRooflineParams`**, **`CubicFallbackReason`**, **`IwStreamDescriptor`**, **`SubCubicExecutionChoice`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): 결정론적 하드웨어 루프라인 추정기(`rtx_a6000_ada`, `h100_pcie_gen5`, `blackwell_b200`)로 `SubCubicGpuCached`, `SubCubicCpuStreamed`(Prefill), `CubicFallback`(`BelowDimensionThreshold`/`StreamExceedsComputeDecodeCutoff`/`HostBufferUnavailable`)을 판정합니다.
- **`SubCubicKvControllerConfig`**, **`LayerGroupResidence`**, **`EvictionReceipt`**, **`SubCubicControllerTelemetry`**, **`SubCubicWeightKvController`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): `PagedKvPool` 압박 연동(`on_kv_pool_pressure`, `on_kv_pool_freed`), 이진 퇴거(`evict_next_group`), 역-이진 복원(`restore_next_group`), 계층별 실행 계획(`plan_layer_execution`) 및 유한 64-엔트리 상태 전이 이력을 관리하는 HBM 바이트 보존 컨트롤러입니다.

---

## 검증 완료 전체 참고문헌표

| 번호 | 저자 및 연도 | 논문 제목 | 학회·학술지 / 식별자 | 핵심 SynOP 크레이트 및 객체 |
|---:|---|---|---|---|
| 1 | Rouhani 외 (2023) | *Microscaling Data Formats for Deep Learning* | `arXiv:2310.10537` (OCP MX v1.0) | `synop-dtype`: `Mxfp4Codec`, `Mxfp6E2M3Codec`, `Mxfp6E3M2Codec`, `Mxfp8E4M3Codec`, `Mxfp8E5M2Codec`, `F8E8M0FNU` |
| 2 | Micikevicius 외 (2022) | *FP8 Formats for Deep Learning* | `arXiv:2209.05433` | `synop-dtype`: `Fp8Codec`, `F8E4M3FN`, `F8E5M2`, `swar_has_nan_u64` |
| 3 | Dettmers 외 (2023) | *QLoRA: Efficient Finetuning of Quantized LLMs* | NeurIPS 2023, `arXiv:2305.14314` | `synop-dtype`: `Nf4DoubleQuantCodec`, `BnbFp4Codec` |
| 4 | Xiao 외 (2023) | *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* | ICML 2023, `arXiv:2211.10438` | `synop-inspect`: `ActivationDistributionProbe`, `ChannelEqualizationPlan` |
| 5 | Lin 외 (2024) | *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* | MLSys 2024, `arXiv:2306.00978` | `synop-dtype`: `AwqInt4Codec` |
| 6 | Frantar 외 (2023) | *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* | ICLR 2023, `arXiv:2210.17323` | `synop-dtype`: `GptqInt4Codec` |
| 7 | Ma 외 (2024) | *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* | `arXiv:2402.17764` | `synop-dtype`: `BitNet158Codec` |
| 8 | Badri & Shaji (2023) | *Half-Quadratic Quantization of Large Machine Learning Models* | Mobius Labs 기술 보고서 | `synop-dtype`: `HqqInt4Codec`, `HqqInt2Codec` |
| 9 | Zandieh, Daliri & Han (2025) | *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead* | AAAI 2025, `arXiv:2406.03482` | `synop-dtype`: `qjl_sketch_residual_into`, `qjl_residual_inner_product` |
| 10 | Zandieh, Daliri, Hadian & Mirrokni (2025) | *TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate* | `arXiv:2504.19874` | `synop-dtype`: `TurboQuantCodec`, `TurboQuantVector`, `rht_forward_inplace` |
| 11 | Salmon, Moraes, Dror & Shaw (2011) | *Parallel Random Numbers: As Easy as 1, 2, 3* | SC11 (최우수 논문) | `synop-dtype`: `Philox4x32`, `PhiloxKey`, `PhiloxRng`, `RngDomain` |
| 12 | Lemire (2019) | *Fast Random Integer Generation in an Interval* | ACM TOMACS 2019, `arXiv:1805.10941` | `synop-dtype`: `PhiloxRng` 무편향 범위 정수 샘플링 |
| 13 | Smith (1962) | *Algorithm 116: Complex division* | CACM 5(8):435 | `synop-dtype`: `ComplexScalar`, `Complex64`, `Complex128`, `Complex256` |
| 14 | Duchi, Shalev-Shwartz, Singer & Chandra (2008) | *Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions* | ICML 2008 | `synop-math`: `Manifold::Simplex` 사영 |
| 15 | Halko, Martinsson & Tropp (2011) | *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions* | SIAM Review 53(2), `arXiv:0909.4061` | `synop-tensor`: `RandomizedSpectralEngine::randomized_svd` |
| 16 | Higham (2005) | *The Scaling and Squaring Method for the Matrix Exponential Revisited* | SIAM J. Matrix Anal. Appl. 26(4) | `synop-tensor`: `ExactDecompositionEngine::matrix_exp` |
| 17 | Saad & Schultz (1986) | *GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems* | SIAM J. Sci. Stat. Comput. 7(3) | `synop-tensor`: `KrylovIterativeSolver::solve_gmres` |
| 18 | Hestenes & Stiefel (1952) | *Methods of Conjugate Gradients for Solving Linear Systems* | J. Res. Nat. Bur. Standards 49(6) | `synop-tensor`: `KrylovIterativeSolver::solve_cg`, `solve_pcg` |
| 19 | Lanczos (1950) | *An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators* | J. Res. Nat. Bur. Standards 45(4) | `synop-tensor`: `KrylovIterativeSolver::solve_minres` |
| 20 | Hutchinson (1990) | *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines* | Commun. Stat. Simul. Comput. 19(2) | `synop-tensor` 및 `synop-inspect`: `hutchinson_trace`, `JacobianLens` |
| 21 | Chen, Xu, Zhang & Guestrin (2016) | *Training Deep Nets with Sublinear Memory Cost* | `arXiv:1604.06174` | `synop-graph`: `IrNode::remat_epoch`, `TracedTensor::checkpoint`, `cse_pass` |
| 22 | Loshchilov & Hutter (2019) | *Decoupled Weight Decay Regularization* | ICLR 2019, `arXiv:1711.05101` | `synop-math`: `AdamW` |
| 23 | Jordan 외 (2024); Liu 외 (2025) | *Muon is Scalable for LLM Training* | `arXiv:2502.16982` | `synop-math`: `Muon`, `muon_newton_schulz_5` |
| 24 | Chen 외 (2023) | *Symbolic Discovery of Optimization Algorithms* (Lion) | NeurIPS 2023, `arXiv:2302.06675` | `synop-math`: `Lion` |
| 25 | Shazeer & Stern (2018) | *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost* | ICML 2018, `arXiv:1804.04235` | `synop-math`: `Adafactor` |
| 26 | Liu & Nocedal (1989) | *On the limited memory BFGS method for large scale optimization* | Mathematical Programming 45 | `synop-math`: `Lbfgs` |
| 27 | Foret, Kleiner, Mobahi & Neyshabur (2021) | *Sharpness-Aware Minimization for Efficiently Improving Generalization* | ICLR 2021, `arXiv:2010.01412` | `synop-math`: `Sam` |
| 28 | Kwon, Kim, Park & Choi (2021) | *ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks* | ICML 2021, `arXiv:2102.11600` | `synop-math`: `Sam` (적응형 스케일 모드) |
| 29 | Ren 외 (2021) | *ZeRO-Offload: Democratizing Billion-Scale Model Training* | USENIX ATC 2021, `arXiv:2101.06840` | `synop-math` 및 `synop-dist`: `AsyncGradOffloader`, `CpuOffloadPolicy` |
| 30 | Gupta, Koren & Singer (2018) | *Shampoo: Preconditioned Stochastic Tensor Optimization* | ICML 2018, `arXiv:1802.09568` | 비교 문헌 포지셔닝 (`Muon` / `Lbfgs`) |
| 31 | Vyas 외 (2025) | *SOAP: Improving and Stabilizing Shampoo using Adam* | ICLR 2025, `arXiv:2409.11321` | 비교 문헌 포지셔닝 (`Muon` / `AdamW`) |
| 32 | Defazio 외 (2024) | *The Road Less Scheduled* (Schedule-Free) | NeurIPS 2024, `arXiv:2405.15682` | 비교 문헌 포지셔닝 (`LrScheduler` / `ReduceLROnPlateau`) |
| 33 | Rajbhandari, Rasley, Ruwase & He (2020) | *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* | SC20, `arXiv:1910.02054` | `synop-dist`: `FsdpShardedParam`, `ReshardAfterForwardPolicy` |
| 34 | Zhao 외 (2023) | *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel* | PVLDB 16(12), `arXiv:2304.11277` | `synop-dist`: `fully_shard`, `FullyShardedModel`, `DeviceMesh`, `DTensor` |
| 35 | Shoeybi 외 (2019) | *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* | `arXiv:1909.08053` | `synop-dist`: `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` |
| 36 | Narayanan 외 (2021) | *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* | SC21, `arXiv:2104.04473` | `synop-dist`: `PipelineSchedule1F1B`, `Interleaved1F1BSchedule` |
| 37 | Liu, Zaharia & Abbeel (2024) | *Ring Attention with Blockwise Transformers for Near-Infinite Context* | ICLR 2024, `arXiv:2310.01889` | `synop-dist`: `RingAttentionCp`, `ZigZagRingAttentionCp` |
| 38 | Jacobs 외 (2023) | *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models* | `arXiv:2309.14509` | `synop-dist`: `UlyssesAllToAllCp` |
| 39 | Fang & Zhao (2024) | *USP: A Unified Sequence Parallelism Approach for Long Context Generative AI* | `arXiv:2405.07719` | `synop-dist`: `HybridUlyssesRingCp` |
| 40 | Qi, Wan, Huang & Lin (2024) | *Zero Bubble Pipeline Parallelism* | ICLR 2024, `arXiv:2401.10241` | `synop-dist`: `ZeroBubblePpSchedule`, `ZeroBubbleVariant` |
| 41 | DeepSeek-AI (2024) | *DeepSeek-V3 Technical Report* (DualPipe) | `arXiv:2412.19437` | `synop-dist`: `DualPipeSchedule`, `DpAttnEpFfnRouter` |
| 42 | Kipf & Welling (2017) | *Semi-Supervised Classification with Graph Convolutional Networks* | ICLR 2017, `arXiv:1609.02907` | `synop-nn`: `GcnConv` |
| 43 | Veličković 외 (2018) | *Graph Attention Networks* | ICLR 2018, `arXiv:1710.10903` | `synop-nn`: `GatV2Conv` (동적 어텐션 상위 집합) |
| 44 | Brody, Alon & Yahav (2022) | *How Attentive are Graph Attention Networks?* (GATv2) | ICLR 2022, `arXiv:2105.14491` | `synop-nn`: `GatV2Conv` |
| 45 | Hamilton, Ying & Leskovec (2017) | *Inductive Representation Learning on Large Graphs* (GraphSAGE) | NeurIPS 2017, `arXiv:1706.02216` | `synop-nn`: `GraphSageConv` |
| 46 | Xu, Hu, Leskovec & Jegelka (2019) | *How Powerful are Graph Neural Networks?* (GIN) | ICLR 2019, `arXiv:1810.00826` | `synop-nn`: `GinConv` |
| 47 | Gilmer 외 (2017) | *Neural Message Passing for Quantum Chemistry* (MPNN) | ICML 2017, `arXiv:1704.01212` | `synop-nn`: `MpnnEdgeConv` |
| 48 | Schlichtkrull 외 (2018) | *Modeling Relational Data with Graph Convolutional Networks* (R-GCN) | ESWC 2018, `arXiv:1703.06103` | `synop-nn`: `RGcnConv` |
| 49 | Rampášek 외 (2022) | *Recipe for a General, Powerful, Scalable Graph Transformer* (GraphGPS) | NeurIPS 2022, `arXiv:2205.12454` | `synop-nn`: `GraphTransformerGpsBlock` |
| 50 | Neftci, Mostafa & Zenke (2019) | *Surrogate Gradient Learning in Spiking Neural Networks* | IEEE SPM 2019, `arXiv:1901.09948` | `synop-dtype` 및 `synop-nn`: `SurrogateKind`, `SurrogateEvaluator` |
| 51 | Fang 외 (2021) | *Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks* (PLIF) | ICCV 2021, `arXiv:2007.05785` | `synop-nn`: `PlifNeuron` |
| 52 | Bellec 외 (2018) | *Long short-term memory and learning-to-learn in networks of spiking neurons* (LSNN) | NeurIPS 2018, `arXiv:1803.09574` | `synop-nn`: `AlifNeuron` |
| 53 | Bellec 외 (2020) | *A solution to the learning dilemma for recurrent networks of spiking neurons* (e-prop) | Nature Communications 11:3625 | `synop-nn`: `EpropLinear` |
| 54 | Izhikevich (2003) | *Simple Model of Spiking Neurons* | IEEE Trans. Neural Networks 14(6) | `synop-nn`: `IzhikevichNeuron` |
| 55 | Brette & Gerstner (2005) | *Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity* | J. Neurophysiology 94(5) | `synop-nn`: `AelifNeuron`, `AelifSpikingBlock` |
| 56 | Zhou 외 (2023) | *Spikformer: When Spiking Neural Network Meets Transformer* | ICLR 2023, `arXiv:2209.15425` | `synop-nn`: `SpikformerBlock`, `SpikformerConfig` |
| 57 | Chen, Rubanova, Bettencourt & Duvenaud (2018) | *Neural Ordinary Differential Equations* | NeurIPS 2018, `arXiv:1806.07366` | `synop-math`: `NeuralOdeAdjoint` |
| 58 | Bai, Kolter & Koltun (2019) | *Deep Equilibrium Models* | NeurIPS 2019, `arXiv:1909.01377` | `synop-math`: `ImplicitIftSolver` |
| 59 | Li 외 (2021) | *Fourier Neural Operator for Parametric Partial Differential Equations* | ICLR 2021, `arXiv:2010.08895` | `synop-nn`: `SpectralConv2d`, `Fno2dBlock` |
| 60 | Raissi, Perdikaris & Karniadakis (2019) | *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear PDEs* | J. Comput. Phys. 378 | `synop-math`: `pinn_pde_derivatives` |
| 61 | Sun 외 (2024) | *Learning to (Learn at Test Time): RNNs with Expressive Hidden States* (TTT) | ICML 2025, `arXiv:2407.04620` | `synop-nn`: `TttLinearBlock` |
| 62 | Liu 외 (2025) | *KAN: Kolmogorov-Arnold Networks* | ICLR 2025, `arXiv:2404.19756` | 비교 문헌 포지셔닝 (`Fno2dBlock` / `NeuralOdeAdjoint` / `pinn_pde_derivatives`) |
| 63 | Glorot & Bengio (2010) | *Understanding the Difficulty of Training Deep Feedforward Neural Networks* | AISTATS 2010 (PMLR 9) | `synop-nn`: `xavier_uniform`, `xavier_normal` |
| 64 | He, Zhang, Ren & Sun (2015) | *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification* | ICCV 2015, `arXiv:1502.01852` | `synop-nn`: `kaiming_uniform`, `kaiming_normal` |
| 65 | Saxe, McClelland & Ganguli (2014) | *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks* | ICLR 2014, `arXiv:1312.6120` | `synop-nn` 및 `synop-inspect`: `orthogonal`, `DynamicalIsometryProfile` |
| 66 | Mezzadri (2007) | *How to Generate Random Matrices from the Classical Compact Groups* | Notices of the AMS, `arXiv:math-ph/0609050` | `synop-nn`: `orthogonal` (Haar 부호 보정) |
| 67 | Yao, Gholami, Keutzer & Mahoney (2020) | *PyHessian: Neural Networks Through the Lens of the Hessian* | IEEE BigData 2020, `arXiv:1912.07145` | `synop-inspect`: `HessianSpectrumProbe`, `HessianSpectrumReport` |
| 68 | Kornblith, Norouzi, Lee & Hinton (2019) | *Similarity of Neural Network Representations Revisited* | ICML 2019, `arXiv:1905.00414` | `synop-inspect`: `RepresentationSimilarityProbe` (선형 CKA) |
| 69 | Martin & Mahoney (2021) | *Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning* | JMLR 22(165), `arXiv:1810.01075` | `synop-inspect`: `ParamMatrixSpectralAnalyzer` (ESD / Hill $\hat{\alpha}$) |
| 70 | Strassen (1969) | *Gaussian Elimination is not Optimal* | Numerische Mathematik 13(4):354–356 | `synop-compute`: `SubCubicRecursion`, `subcubic_matmul` |
| 71 | Winograd (1971) | *On Multiplication of 2×2 Matrices* | Linear Algebra and its Applications 4(4):381–388 | `synop-compute`: 8-입력 / 7-부분곱 / 7-출력 `subcubic.rs` 및 `subcubic_sw.cu` |
| 72 | Chen, Kerr, Cai, Kosaian, Wu, Ding & Xie (2024) | *EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree* (+ NVIDIA CUTLASS 3.x CuTe) | ASPLOS '24, DOI `10.1145/3620666.3651369` | `synop-compute`: `CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, `PrologueVisitor`, `EpilogueNode`, `EvtPlan`, `evt_matmul` |
| 73 | Jangda (2026) | *SubCuber: Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels* | PACMPL / PLDI 2026 | `synop-compute`: `SubCubicPlan`, `subcubic_sw.cu` ($\mathcal{K}_1 + 6\times\mathcal{K}_4$ 퓨전) |
| 74 | Jangda (2026) | *SubCubic-LLM: Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms* | `arXiv:2612.40290` | `synop-compute`, `synop-dist`, `synop-serve`: `SubCubicPermutationPlan`, `PrecomputedWeightInputSums`, `subcubic_matmul_swiglu_fused`, `SwOutputDependencyGraph`, `SubCubicTileInterleaver`, `SubCubicCommQueue`, `SubCubicWeightKvController`, `dyadic_eviction_order` |
