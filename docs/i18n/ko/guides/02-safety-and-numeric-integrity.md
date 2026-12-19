# 02 — 안전성 및 수치 무결성 아키텍처

딥러닝 프레임워크에서는 눈에 띄지 않는 프로덕션 버그가 빈번히 발생합니다. OOM이나 크기 0 할당 이후 발생하는 널 디바이스 포인터, 인과 어텐션 마스크(causal attention mask)나 혼합 정밀도 역전파 과정에서 조용히 전파되는 `NaN`/`Inf`, 그리고 비결정적인 전역 RNG 상태 변이가 대표적인 예입니다.

SynOP은 **NULL, NaN, Inf 제거를 사후 보완이 아닌 일급(first-class) 타입 시스템 불변량**으로 다룹니다.

---

## 1. 5계층 방어 모델

```mermaid
flowchart LR
    L1["1. 크레이트 경계<br/>#![forbid(unsafe_code)]<br/>프로덕션 .unwrap() 0건"]
    L2["2. 물리적 NULL 배제<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. 도메인 스칼라 뉴타입<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. 0바이트 타입스테이트<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. 추가 패스 없는 래치<br/>4B DeviceNumericStatus<br/>아핀 VerifiedGrads&lt;'a&gt;"]

    L1 --> L2 --> L3 --> L4 --> L5
```

---

## 2. 크레이트 수준 `unsafe` 격리 및 `.unwrap()` 제로 정책

- **순수 Rust 코어 크레이트**(`synop-dtype`, `synop-opschema`, `synop-dist`, `synop-graph`, `synop-tensor`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-serve`, `synop-framework`, `synop-translate`)는 크레이트 루트에서 `#![forbid(unsafe_code)]`를 강제합니다.
- **`unsafe` 격리**: `unsafe`는 OS 및 하드웨어 경계 모듈(`synop-hal::pal`, 디바이스 드라이버 동적 로더, `synop-ffi` / `synop-node`의 FFI ABI 진입점) 내부에만 엄격히 한정되며 명시적인 불변량에 따라 감사됩니다.
- **프로덕션 `.unwrap()` 금지**: 프로덕션 코드는 패닉(panic)을 일으키는 대신 타입이 지정된 오류(`ComputeError`, `HalError`, `InspectError`, `TranslateError` 등)를 반환합니다.
- **NaN 비안전 정렬 금지**: `clippy.toml`에서 `partial_cmp` 사용을 금지하고 전순서 비교(`f32::total_cmp` / `f64::total_cmp`)를 강제하여, `NaN`이 정렬, `argmax`, top-$k$ 라우팅을 조용히 망가뜨리지 않도록 합니다.

---

## 3. 물리적 NULL 배제 (`synop-hal`)

크기 0 텐서와 미할당 버퍼는 GPU 드라이버와 C FFI 경계 전반에서 널 포인터 역참조를 유발하는 흔한 원인입니다.

SynOP은 `synop-hal`에서 백킹 스토리지를 구조적으로 분리합니다:

- `DeviceAddr(NonZeroU64)`: 할당된 디바이스 포인터는 타입 수준에서 0이 아님이 보장됩니다. `DeviceAddr::new(0)` 호출은 `Err(HalError::NullPointer)`를 반환합니다.
- `DeviceBacking`:
  - `DeviceBacking::Empty` — 크기 0 뷰/텐서이며 디바이스 주소로 역참조할 수 없습니다.
  - `DeviceBacking::Allocated { addr: DeviceAddr, bytes: usize, ... }` — 물리적으로 널이 아닌 할당 영역입니다.
- C99/C++20/C#/Java FFI(`synop-ffi`) 전반에서 모든 불투명 핸들은 널 검사 방화벽과 스레드 로컬 `PanicFirewall`(`catch_unwind` + 오류 코드 + `synop_last_error_message()`)을 통과하므로, Rust 패닉이 ABI 경계를 넘어 언와인드(unwind)되는 일이 절대 발생하지 않습니다.

---

## 4. 도메인 수치 뉴타입 (`synop-dtype`)

하이퍼파라미터, 확률, 손실 가중치, 학습률은 오버헤드가 없는 뉴타입(newtype)을 통해 생성 시점에 단 한 번 검증됩니다:

| 타입 | 불변량 | 주요 용도 |
| :--- | :--- | :--- |
| `FiniteF32` / `FiniteF64` | `v.is_finite()` (`NaN`, `+Inf`, `-Inf` 거부) | 손실값, 보상(reward), 그래디언트 클립, 온도(temperature) |
| `PositiveF32` / `PositiveF64` | `v.is_finite() && v > 0.0` | `eps`, 학습률, 분산 하한, RoPE `theta` |
| `NonNegativeF32` | `v.is_finite() && v >= 0.0` | 가중치 감쇠(weight decay), L1/L2 노름, KL 페널티 |
| `UnitIntervalF32` | `0.0 <= v <= 1.0` | 드롭아웃 비율, EMA 감쇠율, PPO 클립 $\epsilon$ |
| `LogProbF32` | `v.is_finite() && v <= 0.0` | RLVR(`GRPO`, `PPO`, `DPO`)에서의 토큰 로그 확률 |

---

## 5. 0바이트 팬텀 타입스테이트: `TypedTensor<S>` (`synop-compute`)

인과 어텐션 마스크는 `softmax` 적용 전에 정당하게 $-\infty$ (`-inf`)를 포함합니다. 모든 텐서를 일괄적으로 "유한(finite)"으로 취급하면 표준 인과 마스킹을 금지하거나 NaN/Inf 검사를 통째로 포기해야 하는 딜레마에 빠집니다.

SynOP은 이를 **0바이트 `PhantomData` 타입스테이트**(`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()`)로 해결합니다:

- `TypedTensor<Unverified>`: 새로 로드되었거나 외부에서 유입된 텐서이며, 안전한 수치 파이프라인에 진입하기 전에 반드시 검증해야 합니다.
- `TypedTensor<Finite>`: `NaN` 및 `±Inf`가 없음이 증명된 상태입니다.
- `TypedTensor<MaskSafe>`: `NaN` 및 `+Inf`가 없음이 증명되었으며, 가산 어텐션 마스크 용도에 한해 `-Inf`를 허용하는 상태입니다.

### 상태 전이 (컴파일 타임 강제)

```
DenseTensor / Unverified
   ├── verify_finite() ──────────▶ TypedTensor<Finite>
   └── causal_mask_f32() ────────▶ TypedTensor<MaskSafe>

TypedTensor<Finite> + TypedTensor<MaskSafe>
   └── apply_additive_mask() ────▶ TypedTensor<MaskSafe>
           └── softmax_mask_safe() ──▶ TypedTensor<Finite>   (purifies -inf -> 0.0!)
```

이 동일한 타입스테이트는 Rust(`synop_compute::TypedTensor<S>`)뿐만 아니라 **C++20**(`synop::TypedTensor<synop::FiniteState>` / `MaskSafeState` / `UnverifiedState`, 런타임 오버헤드 0)과 **C#**(`TypedTensor<FiniteState>`)에서도 그대로 유지됩니다.

---

## 6. 추가 패스 없는 수치 래치 및 아핀 `VerifiedGrads<'a>`

대규모 모델에서 모든 그래디언트 텐서를 별도의 커널로 검사하면 메모리 대역폭이 크게 낭비됩니다. SynOP은 2단계 무추가패스(zero-extra-pass) 설계를 사용합니다:

1. **4바이트 락프리 `DeviceNumericStatus` 래치**: 연산 커널과 역전파 패스가 출력을 기록하는 동일한 메모리 패스 안에서 비트플래그(`HAS_NAN`, `HAS_INF`, `HAS_SUBNORMAL`)를 원자적으로 설정합니다.
2. **아핀 `VerifiedGrads<'a>` 토큰**:
   - `verify_grads(...)`가 래치 및 그래디언트 버퍼를 검사하여 모든 그래디언트가 유한할 때만 일회용 `VerifiedGrads<'a>` 권한 토큰을 생성합니다.
   - `Optimizer::step_verified(&mut self, verified: VerifiedGrads<'_>)`는 이 토큰을 값으로 **소비(consume)**하므로, 손상된 `NaN`/`Inf` 그래디언트가 모델 파라미터에 적용될 수 없음을 컴파일 타임에 보장합니다.

---

## 7. 결정적 키 기반 PRNG (`PhiloxRng`)

전역 가변 RNG 상태는 다중 GPU, 다중 스레드 및 크로스 프레임워크 실행에서 재현성을 깨뜨립니다.

- `synop-dtype::PhiloxRng`는 명시적 도메인 분리(`RngDomain::WEIGHT_INIT`, `RngDomain::DROPOUT`, `RngDomain::SAMPLING`, `RngDomain::EXPLORATION`)를 갖춘 카운터 기반 **Philox-4x32-10**을 구현합니다.
- `synop-translate`가 상태 기반 `torch.randn(...)`을 사용하는 PyTorch 모델을 수집하면, `DialectVerifier`(캐노니컬 모드)와 `SourceRewriter`(하이브리드 리라이트 모드) 모두 이를 명시적인 키 기반 `PhiloxRng` / `jax.random.split` 스트림으로 자동 승격(lift)합니다.
