# 텐서 상태 구분과 `NaN`/`Inf` 전이 차단

:::tldr
- **해결하는 문제** | 계산 불능 값(`NaN`)이나 무한대(`Inf`)가 가중치와 `AdamW` 모멘트(`m`, `v`)로 퍼져 학습 전체가 망가지는 문제.
- **동작 경로** | 미검증 입력(`Unverified`) -> 마스크 안전(`MaskSafe`) / 완전 유한(`Finite`) -> 4바이트 결함 플래그 -> 검증 완료 그래디언트(`VerifiedGrads`) -> `step_verified`
- **런타임 비용** | 상태 구분 자체의 추가 메모리 `0 B`; 매 연산마다 GPU를 멈추는 대신 스텝 경계에서 한 번만 검사합니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

이 문서에서 다루는 기술 용어의 정확한 뜻과 발생 이유를 먼저 정리합니다.

- **`NaN` (Not a Number, 계산 불능 값)**: `0 / 0`, `√(-1)`, `Inf - Inf`처럼 수학적으로 값을 정할 수 없는 부동소수점 결과입니다. 한 번 생기면 어떤 정상 숫자와 더하거나 곱해도 결과가 계속 `NaN`으로 남습니다.
- **`Inf` (`+Inf` / `-Inf`, 무한대)**: `f32`가 담을 수 있는 최댓값(약 `3.4 × 10^38`)을 넘는 오버플로(`+Inf`)나, `log(0)`처럼 음의 방향으로 발산한 결과(`-Inf`)입니다. 어텐션에서는 미래 토큰을 가리기 위해 마스크에 `-Inf`를 의도적으로 넣습니다.
- **`FFI` (Foreign Function Interface, 외부 함수 호출 인터페이스)**: Python, C++, C#, Java 같은 다른 언어가 Rust로 작성된 SynOP 엔진의 함수를 직접 호출하는 경계입니다. 서로 다른 언어의 규칙을 넘나들기 때문에 타입 검증이 느슨해지고, 미검증 배열이나 잘못된 값이 그대로 유입되기 쉽습니다.
- **호스트-디바이스 동기화**: CPU(호스트)가 GPU(디바이스)의 계산이 끝날 때까지 멈춰 기다렸다가 결과를 읽어 오는 작업입니다. 매 연산마다 실행하면 GPU 파이프라인이 계속 끊겨 학습 속도가 급격히 떨어집니다.
- **옵티마이저 모멘트 (`m`, `v`)**: `AdamW` 같은 옵티마이저가 과거 그래디언트의 평균(`m`)과 제곱 평균(`v`)을 누적 저장하는 버퍼입니다. 여기에 `NaN`이 한 번 들어가면 이후 모든 스텝의 가중치 업데이트가 `NaN`으로 고정됩니다.

---

## 2. 발생하는 문제와 SynOP의 해결 방향

학습 중 역전파나 어텐션 연산에서 `NaN`이나 `Inf`가 단 하나라도 생기면, 그대로 옵티마이저로 흘러가 `m`, `v` 버퍼와 모델 가중치 전체를 오염시킵니다. 반대로 매 연산마다 호스트-디바이스 동기화를 걸어 모든 원소를 검사하면 학습 처리량이 무너집니다.

IEEE-754(컴퓨터가 실수를 표현하고 계산하는 국제 표준)를 따르는 CPU·GPU 연산기 자체는 `0 / 0`이나 오버플로에서 `NaN`/`Inf`가 **생성되는 것**을 물리적으로 막지 못합니다. 따라서 SynOP은 다음 세 가지 경계를 세워 오염된 값이 가중치로 **전이되는 것**을 끊습니다.

1. **입력 경계에서 텐서 상태 구분**: 외부·`FFI`·체크포인트에서 들어온 값과 검증된 값을 서로 다른 타입으로 분리합니다.
2. **스텝 중간에는 4바이트 결함 플래그만 기록**: 연산마다 멈추지 않고 결함 여부와 최초 원인 연산 태그만 누적합니다.
3. **가중치 갱신 직전에 단일 패스 검증**: L2 norm(그래디언트 전체 크기의 제곱합 제곱근) 계산과 유한성 검사를 한 번의 순회로 묶고, 실패 시 가중치를 건드리지 않고 스텝을 취소합니다.

---

## 3. 텐서의 세 가지 상태와 결함 플래그

같은 `f32` 배열이라도 용도에 따라 허용되는 값이 다릅니다. SynOP은 이를 컴파일 시점에 구분되는 세 가지 상태와 하나의 4바이트 플래그로 관리합니다.

:::cards
@card [상태 1] `Unverified` (미검증 입력)
`FFI` 경계, 디스크 체크포인트(저장된 모델 파일), 외부 호출자에서 막 들어온 텐서입니다. 검증 함수를 거쳐 `Finite`나 `MaskSafe`로 승격하기 전에는 유한 값 전용 연산에 넘길 수 없습니다.

@card [상태 2] `MaskSafe` (`NaN`·`+Inf` 금지, `-Inf` 허용)
인과(causal) 마스크나 패딩 마스크처럼 `-Inf`가 정상적으로 포함된 텐서입니다. `NaN`과 `+Inf`는 차단하고, `softmax_mask_safe`를 통과하면 한 행 전체가 `-Inf`여도 `0 / 0 = NaN`을 만들지 않고 `0.0` 확률로 정화해 `Finite`로 반환합니다.

@card [상태 3] `Finite` (`NaN`·`+Inf`·`-Inf` 전부 금지)
가중치, 활성화, 손실, RL 보상처럼 모든 원소가 유한한 수임이 확인된 텐서입니다. 추가 복사 없이 `MaskSafe`가 필요한 연산으로도 넘길 수 있습니다.

@card [결함 플래그] `DeviceNumericStatus` (`4 B`)
호스트-디바이스 동기화 없이 결함 종류(`NaN`, `+Inf`, `-Inf`)와 최초로 문제를 일으킨 연산 번호(`op_tag`)를 기록하는 4바이트 플래그입니다. 스텝 경계에서 한 번만 읽고 `0`으로 초기화합니다.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: FFI · 체크포인트 · 외부 입력
    Unverified --> Finite: verify_finite() (NaN, ±Inf 거부)
    Unverified --> MaskSafe: verify_mask_safe() (NaN, +Inf 거부)
    Finite --> MaskSafe: into_mask_safe() (추가 비용 없음)
    Finite --> Finite: add_finite() (오버플로 검사)
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() (전체 -Inf 행을 0.0으로 정화)
```

---

## 4. 기존 방식과 차이

:::compare
@col bad 일반 텐서 API (`f32` 단일 타입)
- 가중치, `-Inf` 어텐션 마스크, `FFI`로 막 들어온 미검증 버퍼가 같은 타입입니다.
- 마스크 처리나 `NaN` 검사가 한 곳만 빠져도 수천 스텝 뒤 `loss=nan`으로 드러납니다.
- `optimizer.step(params, grads)`가 오염된 그래디언트를 받아 `AdamW`의 `m`, `v`를 영구 오염시킵니다.
- 원인을 찾으려 `detect_anomaly(True)`처럼 매 연산 동기화를 켜면 GPU 파이프라인이 멈춥니다.

@col good SynOP 상태 구분 + 결함 플래그 + `VerifiedGrads`
- `Unverified` 텐서를 유한 전용 연산에 넣는 실수를 실행 전에 컴파일 오류로 막습니다.
- 전체 `-Inf` 행이 있는 `MaskSafe` 로짓을 `softmax_mask_safe`가 유한 `0.0` 확률(`Finite`)로 정화합니다.
- 스텝 중간에는 동기화 없이 4바이트 플래그에 결함 종류와 최초 원인 태그만 기록합니다.
- `Optimizer::step_verified`는 검증을 통과한 `VerifiedGrads<'a>` 없이는 호출할 수 없습니다.
:::

---

## 5. 학습 한 스텝의 실제 흐름

혼합 정밀도 학습에서 쓰는 `GradScaler`는 그래디언트 언더플로(`f16` 범위보다 작아 `0`으로 뭉개지는 현상)를 막으려고 손실을 `scale`배 키워 역전파한 뒤, 갱신 전에 다시 `1 / scale`로 줄입니다. 이 과정에서 값이 `f16`/`f32` 한계를 넘어 `Inf`가 되면 `scale`을 낮추고(백오프) 해당 스텝을 건너뛰어야 합니다.

SynOP에서는 `VerifiedGrads::verify`, `clip_and_verify`, `GradScaler::try_unscale_and_verify`가 이 검사와 L2 norm 계산을 한 번의 순회로 처리합니다. 이상이 발견되면 가중치(`params`)를 수정하기 전에 스텝 전체를 취소합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Op as 연산 커널 / FFI 경계
    participant Flag as DeviceNumericStatus (4 B)
    participant Gate as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Op->>Flag: NaN / +Inf / -Inf 관측 시 결함 비트 · 최초 태그 기록
    Note over Op,Flag: 호스트-디바이스 동기화 없이 플래그만 갱신
    Gate->>Flag: check_and_clear()
    alt 플래그 오염 또는 비유한 그래디언트 발견
        Flag-->>Gate: Err(NonFinite)
        Gate-->>Opt: Ok(None) — scale 백오프, 가중치 · (m, v) 미변경
    else 모든 그래디언트 유한 및 플래그 정상
        Gate->>Gate: 단일 패스 L2 norm 계산 + 유한성 확인 (+ 선택적 클리핑)
        Gate-->>Opt: Ok(VerifiedGrads&lt;'a&gt;) 발급 (불변 차용으로 변조 차단)
        Opt->>Opt: 검증된 그래디언트로 가중치 갱신
    end
```

:::steps
#### 1. 외부·`FFI` 입력을 `Unverified`로 감싸기
디스크 체크포인트나 `FFI`에서 받은 텐서는 `TypedTensor::<Unverified>::from_raw`로 감쌉니다. 이 상태에서는 `add_finite` 같은 유한 전용 연산이 컴파일되지 않습니다.

#### 2. 유입 경계에서 `Finite` 또는 `MaskSafe`로 승격
가중치·활성화는 `verify_finite`, 어텐션 마스크는 `verify_mask_safe`로 검사합니다. 거부된 값은 즉시 `ctx.numeric_status()`에 결함 비트를 남깁니다.

#### 3. 마스킹된 로짓을 `softmax_mask_safe`로 정화
가산 마스크를 적용한 텐서는 `MaskSafe`로 유지됩니다. `softmax_mask_safe`를 통과하면 한 행이 전부 `-Inf`여도 유한한 `0.0` 확률로 정화되어 `Finite` 텐서가 반환됩니다.

#### 4. `VerifiedGrads<'a>` 발급 후에만 가중치 갱신
`verify`, `clip_and_verify`, 또는 `GradScaler::try_unscale_and_verify`가 L2 norm과 유한성을 함께 확인한 뒤 `step_verified`에 토큰을 넘깁니다. 토큰이 살아 있는 동안에는 그래디언트를 수정할 수 없도록 잠깁니다.
:::

---

## 6. 최하위 가변성 통제 (`synop_dtype::mutability`)

값의 유한성(`Finite`/`MaskSafe`)과 별개로, SynOP은 최하위 `#![no_std]` 크레이트인 `synop-dtype`에서 **불변(`Immutable`)과 가변(`Mutable`)의 영역 경계**도 0바이트 타입스테이트로 통제합니다.

```mermaid
stateDiagram-v2
    [*] --> Immutable: Access::new(v) / DenseTensor::into_access()
    [*] --> LockedConstant: Access::constant(v) / DenseTensor::into_immutable()
    Immutable --> Mutable: MutKey::enter_region + in_mut_scope()
    Mutable --> Immutable: 클로저 종료 시 자동 복귀
    LockedConstant --> LockedConstant: 모든 가변 진입 차단 (LockedConstant 오류)
```

- **함수 밖은 불변, 함수 안만 가변**: `Access<T, Immutable>`에는 `as_mut()` 메서드가 컴파일 타임에 존재하지 않으며, 허가된 실행 구역에서 발급한 `MutKey`로 `in_mut_scope`에 들어갈 때만 `Access<T, Mutable>`이 열립니다. 클로저가 끝나면 자동으로 `Immutable`로 돌아옵니다.
- **영구 상수 잠금 + Copy-on-Write 이중 보호**: `DenseTensor::ensure_mutable(ctx)`는 ① `is_immutable()` 상수 텐서를 즉시 거부하고, ② `Tape`와 버퍼를 공유 중(`Arc::strong_count > 1`)이면 Copy-on-Write로 분리해 역전파 원본 텐서 오염을 구조적으로 차단합니다.
- **전 주요 정밀도 8-lane 패스트패스**: `synop_dtype::fast_convert`는 `#![forbid(unsafe_code)]`를 유지하면서 `BF16`/`F16`/`FP8(E4M3FN·E5M2)`/`F64`/`I8` 슬라이스 변환을 8-lane 무분기·L1 LUT로 처리하며, `TensorMutAssign`(`zero_assign`·`add_assign`·`sub_assign`·`mul_assign`·`div_assign`)과 `l2_norm_sq`가 `F32`에 묶이지 않고 전 부동소수점 정밀도를 지원합니다.

---

## 7. 현재 제약과 주의점

- **IEEE-754 연산기 내부 생성 자체는 막지 않습니다**: 커널 내부 계산에서 `0 / 0`이나 오버플로는 여전히 발생할 수 있으며, SynOP은 오염된 값이 **가중치와 옵티마이저 상태로 전이되는 경계**를 차단합니다.
- **기존 `Optimizer::step()` 호환 경로 존재**: `step_verified()` 외에 미검증 `&[&DenseTensor]`를 받는 `step()`도 트레이트에 함께 정의되어 있습니다.
- **GPU 커널 내부의 4바이트 플래그 배선은 진행 중**: `DeviceNumericStatus` 비트 배치는 GPU `atomicOr`과 호환되게 설계되어 있으나, 현재 GPU 커널에서 직접 해당 플래그를 갱신하는 연결부는 전체 적용되지 않았습니다. 대신 `VerifiedGrads`의 비-호스트 디바이스 경로는 `l2_norm_sq_f32`(제곱합)로 `NaN`/`Inf`를 검출합니다(제곱 시 `-Inf`가 `+Inf`로 합쳐지며 원소 인덱스 대신 텐서 인덱스를 보고합니다).
- **입구 검증 범위**: `verify_finite` / `verify_mask_safe`의 원소별 스캔은 현재 `as_host_f32()`가 가능한 호스트 접근 텐서를 대상으로 동작합니다.
- **터미널 경고와 사전 진단**: 결함·오버플로 스킵 시 터미널 경고를 바로 보려면 `SYNOP_WARN_NON_FINITE=1`을 설정합니다. `NaN` 발생 전 출력 로짓의 과도한 피크나 엔트로피 붕괴를 미리 확인하려면 `synop-inspect::analyze_logit_entropy`를 사용합니다.

---

:::details 구현 명세 (Rust 타입 · 비트 레이아웃 · 계약)
| 심볼 | 레이아웃 / 시그니처 | 보장 내용 |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` (`0 B`) | `const` 단언으로 `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()` 검증. |
| `DeviceNumericStatus` | `AtomicU32` (`4 B`) | 락프리 CAS로 최초 `op_tag`를 보존하며 결함 비트를 OR 누적. |
| `FLAG_NAN` | 비트 31 (`1u32 << 31`) | `NaN` 관측 시 설정. |
| `FLAG_POS_INF` | 비트 30 (`1u32 << 30`) | `+Inf` 관측 시 설정. |
| `FLAG_NEG_INF` | 비트 29 (`1u32 << 29`) | `-Inf` 관측 시 설정. |
| `OP_TAG_MASK` | 비트 0..=28 (`0x1FFF_FFFF`) | 최초의 0이 아닌 원인 연산 태그 보존. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | 비공개 필드로 위조 불가; 불변 대여로 토큰 생존 중 그래디언트 변경 차단. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | 비유한/오버플로 검출 시 `scale` 백오프, `skipped_steps` 증가, 래치 초기화 후 `Ok(None)` 반환. |
| `SYNOP_WARN_NON_FINITE=1` | 환경변수 | 결함·스킵 분기에서만 `[SYNOP CRITICAL]` / `[SYNOP WARN]`을 `stderr`에 출력(정상 스텝 오버헤드 0). |
:::
