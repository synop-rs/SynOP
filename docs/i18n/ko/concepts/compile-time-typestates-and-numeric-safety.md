# 컴파일 타임 타입스테이트와 수치 안전성이란 무엇인가?

:::tldr
- **목표** | 0바이트 Rust 타입스테이트, 4바이트 원자적 래치, 아핀 그래디언트 토큰이 `NaN`/`Inf` 조용한 오염을 차단하는 원리를 이해합니다.
- **상태 전이** | `Unverified` -> `MaskSafe` (`-Inf` 허용) -> `Finite` (`NaN`·`±Inf` 없음) -> `VerifiedGrads<'a>`
- **비용** | `PhantomData<M>` 런타임 메모리 오버헤드 `0 B`; 스텝 경계 사이 락프리 단일 `AtomicU32` 래치.
:::

---

## 1. Rust 타입스테이트란 무엇인가?

**타입스테이트(typestate)**는 값의 런타임 불변식을 컴파일 타임 타입 매개변수에 직접 새기는 기법입니다. `synop-compute`의 `TypedTensor<M>`은 `#[repr(transparent)]`로 `DenseTensor`와 `PhantomData<M>`을 함께 감쌉니다.

컴파일 타임 `const` 단언이 세 상태 모두에 대해 `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()`임을 증명합니다. 잘못된 호출은 추가 메모리 할당 없이 컴파일 단계에서 거부됩니다.

:::cards
@card [상태] `Unverified` (외부 유입)
FFI, 디스크 체크포인트, 외부 호출자에서 들어온 원시 텐서를 `TypedTensor::from_raw`로 감쌉니다. 승격 전에는 유한 전용 커널에 진입할 수 없습니다.

@card [상태] `MaskSafe` (`NaN` / `+Inf` 금지)
`NaN`과 `+Inf`를 거부하면서 인과·패딩 어텐션 마스크용 `-Inf`는 허용합니다. `causal_mask_f32` 또는 `verify_mask_safe`로 생성합니다.

@card [상태] `Finite` (엄격 유한)
가중치·활성화·손실·RL 텐서에서 `NaN`, `+Inf`, `-Inf`가 없음을 증명합니다. `into_mask_safe`로 비용 없이 `MaskSafe`로 확장됩니다.

@card [래치] `DeviceNumericStatus` (`4 B`)
단일 `AtomicU32`로 `FLAG_NAN`(비트 31), `FLAG_POS_INF`(비트 30), `FLAG_NEG_INF`(비트 29), 최초 `op_tag`(비트 0..=28)를 기록합니다. 커널마다 호스트 동기화를 유발하지 않습니다.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: from_raw(DenseTensor)
    Unverified --> Finite: verify_finite() [NaN, +Inf, -Inf 거부]
    Unverified --> MaskSafe: verify_mask_safe() [NaN, +Inf 거부]
    Finite --> MaskSafe: into_mask_safe() [0바이트 확장]
    Finite --> Finite: add_finite() [오버플로 검사]
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() [-Inf 행 정화]
```

---

## 2. 왜 원시 `f32`와 `void*`가 조용한 ML 오염을 일으키는가?

일반 텐서 API에서는 `-Inf`가 담긴 인과 마스크, 정상 가중치 텐서, `NaN`이 섞인 그래디언트가 모두 같은 런타임 타입을 공유합니다. 검사 하나만 빠져도 `NaN`이 옵티마이저 모멘텀 버퍼로 퍼져 수 시간의 학습을 망칩니다.

그렇다고 연산마다 블로킹 호스트 동기화로 모든 원소를 검사하면 처리량이 급락합니다. SynOP은 컴파일 타임 계약과 런타임 검증을 분리해 신뢰 경계와 스텝 커밋 시점에만 검사합니다.

:::compare
@col bad 원시 `f32` / 비타입 텐서 API
- 가중치, `-Inf` 마스크, 미검증 FFI 버퍼가 동일한 타입을 사용합니다.
- 마스크나 NaN 검사를 놓쳐도 수천 스텝 뒤 `nan`이 출력될 때까지 모릅니다.
- 옵티마이저 `step(params, grads)`가 오염된 그래디언트를 컴파일러 제지 없이 수용합니다.
- 연산마다 `cudaDeviceSynchronize()`를 호출하면 GPU 파이프라인이 멈춥니다.

@col good SynOP 타입스테이트 + `DeviceNumericStatus` + `VerifiedGrads`
- 봉인된 `NumericState`가 컴파일 타임에 `Unverified` 텐서의 `add_finite` 진입을 막습니다.
- `softmax_mask_safe`가 전체 `-Inf` 행이 포함된 `MaskSafe`를 받아 증명된 `Finite` 확률을 반환합니다.
- 핫 커널은 파이프라인을 멈추지 않고 4바이트 `AtomicU32` 래치에 오류를 기록합니다.
- `Optimizer::step_verified`는 위조 불가능한 비공개 필드 토큰 `VerifiedGrads<'a>`를 요구합니다.
:::

---

## 3. 종단 간 수치 안전 흐름

4바이트 `DeviceNumericStatus` 래치는 모든 옵티마이저 스텝에서 `VerifiedGrads<'a>` 및 `GradScaler::try_unscale_and_verify`와 협력합니다. `VerifiedGrads<'a>`가 `&'a [DenseTensor]` 불변 대여를 보유하므로 토큰 생존 중에는 그래디언트 변경이 차단됩니다.

```mermaid
sequenceDiagram
    autonumber
    participant Kernel as 연산 커널 / FFI
    participant Latch as DeviceNumericStatus (4B AtomicU32)
    participant Scaler as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Kernel->>Latch: NaN / +Inf / -Inf 발견 시 record(op_tag, kind)
    Note over Kernel,Latch: 락프리 CAS로 최초 op_tag 보존 및 오류 비트 OR 누적
    Scaler->>Latch: check_and_clear()
    alt 래치 오염 또는 비유한 그래디언트 발견
        Latch-->>Scaler: Err(NonFinite)
        Scaler-->>Opt: Ok(None) — scale 백오프, 가중치 미변경
    else 모든 그래디언트 유한 및 래치 정상
        Scaler->>Scaler: 단일 패스 융합 L2 노름 + 유한성 검사 (+ 선택적 클리핑)
        Scaler-->>Opt: Ok(VerifiedGrads&lt;'a&gt;) [비공개 필드]
        Opt->>Opt: 검증된 그래디언트로 가중치 안전 갱신
    end
```

:::steps
#### 1. 외부 입력을 `Unverified`로 태깅
FFI, 디스크, 사용자 버퍼에서 온 텐서는 `TypedTensor::<Unverified>::from_raw`로 감쌉니다. `add_finite`나 `apply_additive_mask`를 바로 호출하면 컴파일되지 않습니다.

#### 2. 유입 경계에서 상태 승격
가중치·활성화는 `verify_finite`로, `-Inf` 마스크가 포함될 수 있는 입력은 `verify_mask_safe`로 검증합니다. 거부된 값은 즉시 `ctx.numeric_status()`에 오류 비트를 기록합니다.

#### 3. `softmax_mask_safe`로 마스크된 로짓 정화
`apply_additive_mask`는 `TypedTensor<MaskSafe>`를 출력하고, `log_softmax_mask_safe`는 `MaskSafe`를 유지합니다. 마스크된 로짓을 `softmax_mask_safe`에 통과시키면 전체 `-Inf` 행이 유한 `0.0` 확률로 정화되어 `TypedTensor<Finite>`가 반환됩니다.

#### 4. `VerifiedGrads<'a>` 토큰으로만 가중치 갱신
`VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify`, 또는 `GradScaler::try_unscale_and_verify`를 호출합니다. 각 함수는 단일 융합 패스로 L2 노름과 유한성을 계산하고 `DeviceNumericStatus`를 비운 뒤 `Optimizer::step_verified`에 토큰을 넘깁니다.
:::

---

## 4. 비트 레이아웃 및 계약 레퍼런스

:::details `DeviceNumericStatus` 비트 레이아웃 및 타입스테이트 증명
| 심볼 | 레이아웃 / 시그니처 | 보장 내용 |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` | 오버헤드 `0 B`; `DenseTensor`와 컴파일 타임 `size_of` 동일 증명. |
| `FLAG_NAN` | 비트 31 (`1u32 << 31`) | 커널이 `NaN`을 관측할 때 래치됩니다. |
| `FLAG_POS_INF` | 비트 30 (`1u32 << 30`) | 커널이 `+Inf`를 관측할 때 래치됩니다. |
| `FLAG_NEG_INF` | 비트 29 (`1u32 << 29`) | 커널이 `-Inf`를 관측할 때 래치됩니다. |
| `OP_TAG_MASK` | 비트 0..=28 (`0x1FFF_FFFF`) | 동시 기록 중에도 최초의 0이 아닌 원인 `op_tag`를 보존합니다. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | 비공개 필드로 위조 불가; 불변 대여로 동시 그래디언트 변경 차단. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | 오버플로 시 `scale` 백오프, `skipped_steps` 증가, 래치 초기화 후 `Ok(None)` 반환. |
:::
