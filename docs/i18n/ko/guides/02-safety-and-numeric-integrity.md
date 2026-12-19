# 02 — 안전성 및 수치 무결성 아키텍처

딥러닝 프레임워크는 프로덕션 환경에서 흔히 **조용히(silently)** 실패합니다. 버그가 발생하면 HTTP 500을 반환하는 웹 서버와 달리, 신경망의 수치 버그는 겉보기에 그럴듯한 텐서를 계속 출력하다가 사흘째 학습이 `NaN`으로 붕괴하거나, 고객 머신에서 실행 중인 게임 엔진 추론 워커가 세그폴트를 일으키고 나서야 드러납니다.

SynOP은 **NULL, NaN, Inf 및 비결정성 제거를 일급(first-class) 타입 시스템 불변식**으로 취급하며, 이를 `#![no_std]` 스칼라 리프 계층부터 C++20, C#, Java 23 바인딩에 이르기까지 일관되게 강제합니다.

---

## 1. 딥러닝 프레임워크가 프로덕션에서 조용히 실패하는 이유

SynOP의 타입 시스템을 살펴보기 전에, 기존 프레임워크에서 매주 반복되는 다섯 가지 구체적인 실패 양상을 확인해 봅니다.

1. **OOM 또는 빈 뷰(Empty View) 이후의 NULL / 0바이트 디바이스 포인터**: 길이가 0인 슬라이스(`shape = [0, 768]`)나 실패한 GPU 할당이 주소 `0x0`을 반환합니다. 후속 C/CUDA 커널이 이를 검사하지 않고 역참조하면 드라이버 세그폴트나 FFI 경계 너머의 미정의 동작(UB)이 발생합니다.
2. **인과 어텐션 `-Inf`가 그래디언트나 선형 레이어로 누출됨**: 상삼각 인과 마스크는 `softmax` 직전에 정당하게 `-Inf`를 사용합니다. 그런데 마스킹된 로짓 텐서가 실수로 투영 레이어나 잔차 합(residual sum)에 도달하거나, 전체가 패딩인 행이 모두 `-Inf` 값만 담고 있으면(`exp(-Inf) / 0.0 = 0.0 / 0.0 = NaN`), `NaN`이 역전파 전체를 조용히 오염시킵니다.
3. **NaN이 옵티마이저 모멘트를 영구 오염시킴**: 단 한 번의 FP16 오버플로가 `NaN` 그래디언트 하나를 만들어냅니다. 유한성 검증 없이 `optimizer.step()`이 실행되면 AdamW의 1차·2차 모멘트 버퍼(`m`, `v`)가 영구적으로 `NaN`에 고착되어, 다음 배치가 정상이어도 체크포인트 전체가 망가집니다.
4. **전역 가변 RNG 드리프트(`torch.manual_seed`)**: 전역 RNG 상태는 *어떤* 하위 시스템이든 난수를 뽑을 때마다 변합니다. 로깅 프로브를 하나 추가하거나 비동기 워커 순서를 바꾸거나 랭크 간 샤딩을 변경하는 것만으로 이후의 모든 드롭아웃 마스크와 토큰 샘플이 어긋나 비트 단위 재현성이 깨집니다.
5. **NaN 침묵 정렬과 인플레이스 에일리어싱**: 표준 IEEE-754 부동소수점 비교(`partial_cmp`)는 `NaN`에 대해 `None`을 반환하므로 `sort_by`, `argmax`, MoE top-$k$ 전문가 라우팅을 조용히 망가뜨립니다. 동시에 동적 그래프에서 검사되지 않은 인플레이스 에일리어싱은 역전파에 여전히 필요한 활성화 값을 덮어씁니다.

---

## 2. 5계층 방어 모델

SynOP은 중첩된 다섯 개의 방어 계층(그리고 모든 계층을 관통하는 키 기반 PRNG 결정론)을 통해 각 실패 양상을 가능한 가장 이른 경계에서 차단합니다.

```mermaid
flowchart LR
    L1["1. 크레이트 경계<br/>#![forbid(unsafe_code)]<br/>프로덕션 .unwrap() 0건"]
    L2["2. 물리적 NULL 배제<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. 도메인 스칼라 뉴타입<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. 0바이트 타입스테이트<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. 추가 패스 없는 래치<br/>4B DeviceNumericStatus<br/>아핀 VerifiedGrads&lt;'a&gt;"]

    L1 --> L2 --> L3 --> L4 --> L5
```

모든 계층은 **핫패스 런타임 비용 제로**를 목표로 설계되었습니다. 팬텀 마커는 `0`바이트를 차지하고, 도메인 스칼라는 `#[repr(transparent)]` 4바이트/8바이트 값이며, 수치 오류 래치는 옵티마이저 스텝당 한 번만 검사하는 단일 4바이트 `AtomicU32`입니다.

---

## 3. 계층 1 — `#![forbid(unsafe_code)]`, 감사된 경계, 제로 `.unwrap()` 및 `clippy.toml`

### 3.1 크레이트 루트 `#![forbid(unsafe_code)]` 및 감사된 Unsafe 경계 지도

12개의 순수 Rust 코어 크레이트는 크레이트 루트에서 `#![forbid(unsafe_code)]`를 강제합니다.
`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework`, `synop-translate`가 여기에 해당합니다. 또한 `synop-compute` 내부의 안전 연산 모듈(`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/`, `domains/`)도 `#![forbid(unsafe_code)]`를 강제합니다.

`unsafe`는 감사된 하드웨어/OS/ABI 경계에만 엄격하게 격리됩니다.

| 경계 크레이트 / 모듈 | `unsafe`가 존재하는 이유 | 감사된 불변식 |
| :--- | :--- | :--- |
| `synop-hal::pal` | `dlopen` / `dlsym` 동적 드라이버 로딩, OS 메모리 조회 | 널 검사된 심볼 포인터, 포크 에포크 가드 |
| `synop-hal::cpu` | 명시적 AVX2+FMA+F16C 인트린식, Linux THP 슬랩, MXCSR `DenormalGuard` | 디스패치 전 런타임 ISA 프로브, 범위 검사된 슬라이스 |
| `synop-hal::accel` | CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan, TPU PJRT C API | 모든 디바이스 포인터를 `DeviceAddr`/`DeviceBacking`으로 래핑 |
| `synop-ffi` | C99/C++20/C#/Java/UE5/Unity용 `extern "C"` 진입점 | 모든 진입점을 `ffi_guard`(`PanicFirewall`) + `NonNull`로 감쌈 |
| `synop-node` / `src/python` | Node-API v9 (`napi-rs`) 및 PyO3 FFI 바인딩 | 검증된 핸들, Rust 패닉을 JS/Python 예외로 변환 |
| `synop-dist` / `synop-io` / `synop-serve` | 런타임 `libnccl.so.2`, mmap 체크포인트 I/O, 저수준 풀 프리미티브 | 접근 전 범위 검증 및 헤더 매직/정렬 검사 |

### 3.2 프로덕션 `.unwrap()` 제로 및 워크스페이스 `clippy.toml`의 `partial_cmp` 금지

프로덕션 코드 경로에서는 절대 `.unwrap()`이나 `.expect()`를 호출하지 않으며, 항상 타입이 지정된 오류(`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`)를 반환합니다.

또한 저장소 루트의 `clippy.toml`은 워크스페이스 전역에서 `core::cmp::PartialOrd::partial_cmp` 사용을 금지합니다.

```toml
# clippy.toml
disallowed-methods = [
    { path = "core::cmp::PartialOrd::partial_cmp", reason = "Use FiniteF32/FiniteF64::cmp or validate finiteness + f32/f64::total_cmp to prevent silent NaN ordering corruption" },
]
```

**나쁜 예(BAD) — Clippy가 거부함 (`NaN` 발생 시 top-$k$ 라우팅을 조용히 망가뜨림):**

```rust
// FAILS clippy (`disallowed_methods`): partial_cmp returns None on NaN,
// turning unwrap_or(Ordering::Equal) into arbitrary order corruption!
scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
```

**좋은 예(GOOD) — 건전한 전순서(total ordering)로 깔끔하게 컴파일됨:**

```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into FiniteF32, which implements Ord + Eq + Hash soundly.
let mut finite_scores: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite_scores.sort_by(|a, b| b.cmp(a));

// Option B: After validating finiteness with validate_slice_f32(&scores)?, use f32::total_cmp.
scores.sort_by(|a, b| b.total_cmp(a));
```

---

## 4. 계층 2 — 물리적 NULL 배제(`synop-hal`) 및 FFI `PanicFirewall`(`synop-ffi`)

### 4.1 `DeviceAddr(NonZeroU64)`와 `DeviceBacking::{Empty, Allocated}`

`synop-hal::core::types`에서는 디바이스 포인터가 조용히 `0`이 될 수 없습니다.

- `DeviceAddr(core::num::NonZeroU64)`: `#[repr(transparent)]`, 8바이트입니다. `DeviceAddr::new(0)`은 `None`을 반환하며, `checked_add(offset)`은 `u64` 랩어라운드를 거부합니다.
- `DeviceBacking`: 0바이트 뷰와 실제 할당을 구조적으로 분리합니다.
  - `DeviceBacking::Empty` — 0바이트 텐서이며 **주소 필드 자체를 가지지 않습니다**.
  - `DeviceBacking::Allocated { addr: DeviceAddr, len: NonZeroUsize }` — 물리적으로 논널(non-null)인 포인터와 0이 아님이 보장된 바이트 길이를 쌍으로 보유합니다.
- `DeviceBacking::from_raw(raw_ptr, byte_len, op)`는 `byte_len == 0`일 때 `Ok(DeviceBacking::Empty)`, 둘 다 0이 아닐 때 `Ok(DeviceBacking::Allocated { .. })`를 반환하며, `byte_len > 0 && raw_ptr == 0`이면 즉시 **`Err(HalError::NullPointer { op })`**를 반환합니다.

**나쁜 예(BAD) — 원시 포인터 + 길이 쌍은 비어 있지 않은 버퍼에서 NULL 역참조를 허용함:**

```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 while byte_len == 4096!
    cuda_launch_raw(raw_ptr, byte_len); // Segfault or silent driver corruption
}
```

**좋은 예(GOOD) — 커널 런치에 NULL을 전달하는 것이 구조적으로 불가능함:**

```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (raw_ptr == 0, byte_len > 0) immediately with Err(HalError::NullPointer).
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;

    // Must explicitly handle Empty vs Allocated; require_allocated() returns (DeviceAddr, NonZeroUsize).
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let non_zero_ptr: u64 = addr.get(); // Type-guaranteed != 0
    let non_zero_len: usize = len.get();
    let _ = (non_zero_ptr, non_zero_len);
    Ok(())
}
```

### 4.2 FFI `PanicFirewall` 및 1032바이트 `dlclose` 안전 TLS `ErrorSlot`

Rust 패닉이 `extern "C"` 경계를 넘어 언와인딩되면 즉시 미정의 동작(UB)이 됩니다. 더 나아가, 동적 로드된 `.so`/`.dll` 내부의 `thread_local!`에 힙 할당된 `String`을 저장하면 Unity, UE5 또는 JVM이 `dlclose` / `FreeLibrary`로 라이브러리를 언로드할 때 등록된 TLS 소멸자 때문에 크래시가 발생할 수 있습니다.

`synop-ffi`는 `crates/synop-ffi/src/firewall.rs`에서 두 문제를 모두 해결합니다.
1. **`ffi_guard`**: 모든 `extern "C"` 진입점은 `std::panic::catch_unwind(AssertUnwindSafe(f))` 내부에서 실행되어, `Ok(())`는 `SYNOP_OK (0)`으로, 타입 오류는 고정 폭 `SynopStatus` 코드(`SYNOP_ERR_NULL_POINTER = 1`, `SYNOP_ERR_INVALID_ARG = 2`, `SYNOP_ERR_NON_FINITE = 3`, `SYNOP_ERR_OUT_OF_DOMAIN = 4`, `SYNOP_ERR_COMPUTE = 5`, `SYNOP_ERR_RL = 6`)로, 예기치 않은 패닉은 `SYNOP_ERR_PANIC (255)`로 매핑합니다.
2. **1032바이트 `Copy`(`!needs_drop`) TLS `ErrorSlot`**:
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy)]
   pub struct ErrorSlot {
       pub code: SynopStatus, // 4 bytes
       pub len: u32,          // 4 bytes
       pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
   }
   // Compile-time proof: size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
   ```
   `ErrorSlot`은 힙 할당이 전혀 없고 `!needs_drop`이므로 **TLS 소멸자가 전혀 필요하지 않으며** `dlclose`/`FreeLibrary`에 완전히 안전합니다.
3. **진단 C99 API**: 호출자는 현재 스레드의 오류를 `synop_last_error_code()`, `synop_last_error_utf8(&out_len)`, `synop_clear_last_error()`로 조회할 수 있습니다(C++20에서는 `synop::last_error_code()`, C#에서는 `SynopSafety.LastErrorCode()`, Java 23에서는 `SynopRuntime.lastErrorCode()`로 래핑됨).

---

## 5. 계층 3 — 도메인 스칼라 뉴타입(`synop-dtype`)

원시 `f32` 하이퍼파라미터를 그대로 전달하면 0으로 나누기(`eps = 0.0`), 음수 temperature, 범위 밖 드롭아웃 비율(`p = 1.5`), 손상된 양수 로그 확률(`log_p = +0.2`, 즉 $p > 1$) 같은 버그가 쉽게 침투합니다.

`synop-dtype::finite`는 생성 시점의 `try_new(...)`에서 단 한 번 검증되는 제로 오버헤드 `#[repr(transparent)]` 뉴타입 6종을 정의합니다.

| 뉴타입 | 크기 | 불변식 | 도우미 / 상수 | 방지하는 버그 유형 |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | 보상·손실·클립의 침묵 `NaN`/`Inf`, `-0.0` 해시 불일치 |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | 고정밀 손실·어드밴티지·메트릭 오염 |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | RMSNorm/Adam `eps` 0 나눗셈, 샘플링 `temperature`, `max_norm` 오류 |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | 음수 학습률, 가중치 감쇠, KL 페널티 가중치 |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | 잘못된 드롭아웃 `p`, Adam `beta1`/`beta2`, `top_p`, GAE `lambda` |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | GRPO/PPO/DPO 중요도 비율을 망가뜨리는 양수 로그 확률($p > 1$) 또는 `-Inf` |

**나쁜 예(BAD) — 원시 `f32`는 `eps = 0.0`이나 양수 로그 확률이 수학 커널에 도달하는 것을 막지 못함:**

```rust
// Nothing stops a caller from passing eps = 0.0 or log_prob = +0.5!
let bad_eps = 0.0_f32;
let bad_logp = 0.5_f32; // mathematically impossible: exp(0.5) = 1.65 > 1.0
```

**좋은 예(GOOD) — 경계에서 도메인 불변식을 강제하고 후속 연산에서는 런타임 비용 0:**

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;           // rejects 0.0, -1e-5, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed still in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN

    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

이 여섯 가지 타입은 모두 C++20(`synop/safety.hpp`), C#(`SynOP.Safety`), Java 23(`rs.synop.safety.DomainScalars`)에 정확히 동일한 4B/8B 미러 타입을 갖습니다.

---

## 6. 계층 4 — 0바이트 팬텀 타입스테이트: `TypedTensor<S>`(`synop-compute`)

단순하게 "모든 곳에서 무한대를 금지"하는 규칙은 표준 트랜스포머 어텐션을 깨뜨립니다. 인과 마스크는 `softmax` 내부에서 `exp(-Inf) == 0.0`이 되도록 미래 위치에 의도적으로 `-Inf`를 더하기 때문입니다.

SynOP은 `crates/synop-compute/src/typed_tensor.rs`의 봉인된 **0바이트 `PhantomData` 타입스테이트**로 이 문제를 깔끔하게 해결합니다.

```rust
#[repr(transparent)]
pub struct TypedTensor<M: NumericState = Finite> {
    inner: DenseTensor,
    _marker: PhantomData<M>,
}
// Enforced at compile time via `const _`:
// size_of::<TypedTensor<Finite>>()     == size_of::<DenseTensor>()
// size_of::<TypedTensor<MaskSafe>>()   == size_of::<DenseTensor>()
// size_of::<TypedTensor<Unverified>>() == size_of::<DenseTensor>()
```

### 6.1 정확한 상태 전이 표

| 시작 상태 | 연산 | 결과 상태 | 증명 / 수행 내용 |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `TypedTensor<Unverified>` | 미검증 FFI/디스크 입력을 감쌈(제로 카피) |
| `TypedTensor<Unverified>` | `.verify_finite(&ctx, op)` | `TypedTensor<Finite>` | `NaN`, `+Inf`, `-Inf` 거부 |
| `TypedTensor<Unverified>` | `.verify_mask_safe(&ctx, op)` | `TypedTensor<MaskSafe>` | `NaN`과 `+Inf` 거부, `-Inf` 허용 |
| `TypedTensor<Finite>` | `.into_mask_safe()` | `TypedTensor<MaskSafe>` | 제로 비용 확장(`Finite ⊂ MaskSafe`) |
| `TypedTensor<Finite>` + `Finite` | `add_finite(&ctx, &a, &b)` | `TypedTensor<Finite>` | `±Inf`로의 오버플로 거부 |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `TypedTensor<MaskSafe>` | 상삼각 `0.0` / `-Inf` 마스크 생성 |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `TypedTensor<MaskSafe>` | 인과/패딩 마스크 적용, `NaN` / `+Inf` 거부 |
| `TypedTensor<MaskSafe>` | `softmax_mask_safe(&ctx, &logits)` | `TypedTensor<Finite>` | `-Inf -> 0.0` **정화**(전체가 `-Inf`인 행도 `NaN` 대신 `0.0`으로 매핑) |
| `TypedTensor<MaskSafe>` | `log_softmax_mask_safe(&ctx, &logits)` | `TypedTensor<MaskSafe>` | 마스킹된 `-Inf` 항목은 `-Inf` 유지, `NaN` / `+Inf` 거부 |

### 6.2 Rust 코드 워크스루: BAD(컴파일 오류) vs GOOD(정상 컴파일)

**나쁜 예(BAD) — 컴파일되지 않음 (`MaskSafe`나 `Unverified`는 `add_finite`에 침투할 수 없음):**

```rust
use synop_compute::{add_finite, apply_additive_mask, ComputeContext, Finite, MaskSafe, TypedTensor};

fn broken_attention(ctx: &ComputeContext) {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5]).unwrap();
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2).unwrap();
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask).unwrap();

    // COMPILE ERROR [E0308]: expected `&TypedTensor<Finite>`, found `&TypedTensor<MaskSafe>`!
    // The compiler physically blocks `-Inf` masked logits from entering a finite residual add.
    let _leaked = add_finite(ctx, &masked, &scores);
}
```

**좋은 예(GOOD) — 먼저 `softmax_mask_safe`로 `MaskSafe -> Finite` 정화 수행:**

```rust
use synop_compute::{
    add_finite, apply_additive_mask, softmax_mask_safe, ComputeContext, ComputeResult, Finite,
    MaskSafe, TypedTensor,
};

fn safe_attention(ctx: &ComputeContext) -> ComputeResult<TypedTensor<Finite>> {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2)?;
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask)?;

    // Purifying transition: MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
    let probs: TypedTensor<Finite> = softmax_mask_safe(ctx, &masked)?;
    let residual = TypedTensor::<Finite>::zeros_f32(ctx, &[2, 2])?;

    // Compiles cleanly because `probs` is proven `Finite`!
    add_finite(ctx, &probs, &residual)
}
```

### 6.3 C++20 워크스루 (`cpp/include/synop/tensor.hpp`, C++20 `requires`)

C++20에서도 8바이트 `static_assert(sizeof(TypedTensor<State>) == sizeof(void*))`와 C++20 콘셉트(`requires std::is_same_v<State, ...>`)로 정확히 동일한 타입스테이트를 강제합니다.

```cpp
#include "synop/synop.hpp"

void cpp_typestate_demo() {
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) return;

    auto masked = fin.value().apply_additive_mask(mask.value()); // TypedTensor<MaskSafeState>
    if (!masked) return;

    // BAD — COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`!
    // auto bad = masked.value().add_finite(fin.value());

    // GOOD — `softmax_mask_safe()` requires `MaskSafeState` and returns `TypedTensor<FiniteState>`.
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value()); // Compiles cleanly!
        (void)combined;
    }
}
```

C# 역시 `TypedTensor<FiniteState>`, `TypedTensor<MaskSafeState>`, `TypedTensor<UnverifiedState>`와 `TypedTensorOps`의 확장 메서드(`AddFinite`, `ApplyAdditiveMask`, `SoftmaxMaskSafe`, `LogSoftmaxMaskSafe`)로 동일한 컴파일 타임 API를 미러링합니다.

---

## 7. 계층 5 — 락프리 4바이트 `DeviceNumericStatus` 래치 및 아핀 `VerifiedGrads<'a>`

### 7.1 별도의 NaN 검사 커널이 대역폭을 해치는 이유

7B–70B 파라미터 모델에서 매 연산 뒤에 별도의 `is_finite` 리덕션 커널을 실행하면 HBM 트래픽이 두 배로 늘어나고 잦은 CPU–GPU 동기화 스톨이 발생합니다. SynOP은 **4바이트 락프리 래치**(`synop_compute::DeviceNumericStatus`, CPU에서는 단일 `AtomicU32`, GPU에서는 4바이트 `atomicOr` 플래그 기반)로 두 비용을 모두 제거합니다.

| 비트 | 마스크 | 상수 | 의미 |
| :--- | :--- | :--- | :--- |
| Bit 31 | `0x8000_0000` | `FLAG_NAN` | 마지막 초기화 이후 `NaN`이 하나 이상 관측됨 |
| Bit 30 | `0x4000_0000` | `FLAG_POS_INF` | 마지막 초기화 이후 `+Inf`가 하나 이상 관측됨 |
| Bit 29 | `0x2000_0000` | `FLAG_NEG_INF` | 마지막 초기화 이후 `-Inf`가 하나 이상 관측됨 |
| Bits 0..=28 | `0x1FFF_FFFF` | `OP_TAG_MASK` | 최초 위반 `op_tag` / `OpCode` (후속 오류 발생 시에도 보존됨) |

커널은 단일 relaxed 원자적 쓰기만으로 오류를 래치합니다(호스트/디바이스 동기화 제로). 옵티마이저 스텝 경계에서는 `ctx.numeric_status().check_and_clear()`가 한 번의 원자적 연산으로 32비트 전체를 읽고 초기화합니다.

### 7.2 일회성 아핀 `VerifiedGrads<'a>` 및 `Optimizer::step_verified`

`crates/synop-autograd/src/optim.rs`의 `VerifiedGrads<'a>`는 비공개 필드를 가진 **비-`Copy`, 비-`Clone` 아핀 권한 토큰(affine capability token)**입니다.
- 오직 `VerifiedGrads::verify(ctx, &grads)`, `VerifiedGrads::clip_and_verify(ctx, &mut grads, max_norm)`(**단일 융합 메모리 패스**로 전역 L2 노름과 유한성을 동시 계산), 또는 `GradScaler::try_unscale_and_verify(ctx, &mut grads)`를 통해서만 생성할 수 있습니다.
- `&'a [DenseTensor]`를 빌려오므로 Rust 차용 검사기가 검증과 옵티마이저 스텝 사이에 그래디언트를 수정하는 것을 원천 차단합니다.
- `Optimizer::step_verified(&mut self, params, grads: VerifiedGrads<'_>)`는 **`VerifiedGrads`를 값으로 소비(move)**하므로, 미검증 업데이트와 실수로 인한 이중 스텝이 모두 컴파일되지 않습니다.

**나쁜 예(BAD) — 컴파일되지 않음 (토큰 위조 및 이중 스텝 불가):**

```rust
// 1. COMPILE ERROR: private fields prevent constructing VerifiedGrads directly!
// let forged = VerifiedGrads { grads: &grads, total_norm: FiniteF32::ONE };

// 2. COMPILE ERROR [E0382]: use of moved value `verified` (prevents accidental double-step)!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // <-- rejected by Rust borrow checker!
```

**좋은 예(GOOD) — `GradScaler`와 `synop-inspect`를 결합한 트랜잭션 AMP 스텝 및 깔끔한 NaN 복구:**

```rust
use synop_autograd::{GradScaler, Optimizer};
use synop_compute::{ComputeContext, ComputeResult, DenseTensor};
use synop_inspect::NormChecker;

fn train_step_amp<O: Optimizer>(
    ctx: &ComputeContext,
    scaler: &mut GradScaler,
    opt: &mut O,
    params: &mut [&mut DenseTensor],
    grads: &mut [DenseTensor],
    step: usize,
) -> ComputeResult<bool> {
    // Unscales by 1/scale, checks DeviceNumericStatus + gradient finiteness.
    // On NaN/Inf: backs off `scaler.scale`, clears latch, increments `skipped_steps`, returns Ok(None).
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            // Consumes the affine VerifiedGrads token; weights only mutate when 100% proven finite.
            opt.step_verified(params, verified)?;
            Ok(true)
        }
        None => {
            // Clean recovery: weights and optimizer moments were NEVER touched.
            let checker = NormChecker::default();
            for (idx, g) in grads.iter().enumerate() {
                if let Ok(slice) = g.as_host_f32() {
                    let m = checker.compute_tensor_norms(slice, None);
                    if m.nan_count > 0 || m.pos_inf_count > 0 || m.neg_inf_count > 0 {
                        eprintln!(
                            "[step {step}] skipped update: grad[{idx}] had {} NaN, {} +Inf, {} -Inf; new loss scale={}",
                            m.nan_count, m.pos_inf_count, m.neg_inf_count, scaler.scale
                        );
                    }
                }
            }
            Ok(false)
        }
    }
}
```
(레이어 2 `synop_tensor::Tensor` 핸들의 경우, `synop_inspect::scan_non_finite(ctx, &tensor)`로 읽기 전용 `(nan_count, inf_count)` 직접 스캔도 수행할 수 있습니다.)

---

## 8. 결정론적 키 기반 PRNG (`PhiloxRng` + `RngDomain`)

전역 가변 RNG(`torch.manual_seed`)는 독립된 하위 시스템들을 서로 얽히게 만듭니다. 드롭아웃 비율을 바꾸거나 랜덤 프로브를 로깅하면 이후의 가중치 초기화와 데이터 셔플링까지 조용히 달라집니다.

`synop-dtype::rng`는 카운터 기반 **Philox-4x32-10**(`Philox4x32`, `PhiloxKey`, `PhiloxRng`)을 구현하며 네 가지 수학적 보장을 제공합니다.
1. **명시적 `RngDomain` 분리**: 10라운드 Philox 믹싱(`PhiloxKey::from_seed_domain`)으로 폴딩되는 고유한 64비트 태그를 사용하여, 동일한 사용자 시드를 쓰더라도 하위 시스템 간 키스트림 충돌이 전혀 발생하지 않습니다.
   `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG`, `TELEMETRY`.
2. **암호학적 자식 분기(`fork`)**: `rng.fork(rank_id)` 또는 `rng.fork(layer_idx)`로 GPU 수나 스레드 수에 무관하게 비상관 스트림을 결정론적으로 파생합니다.
3. **모듈로 편향 제로**: `next_bounded_u32` / `next_bounded_u64` 및 `shuffle`은 Lemire의 정확한 상위 곱셈 기각법(multiply-high rejection)을 사용합니다.
4. **`ln(0)` 크래시 방지 및 53비트 전체 정밀도**: `next_open01_f64()`는 엄격히 `(0.0, 1.0)` 구간으로 매핑되어(Box-Muller 가우시안과 Gumbel-Max `-ln(-ln(u))`에 안전함) 대규모 어휘에서 24비트 범주형 양자화 편향을 방지합니다.

```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer child stream: unaffected by how many draws happen in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Fisher-Yates shuffle
let _ = (u, indices);
```

`synop-translate`가 상태 기반 `torch.randn(...)` 호출이 포함된 PyTorch 모델을 수집하면, `DialectVerifier`(표준 모드)와 `SourceRewriter`(하이브리드 재작성 모드) 모두 해당 호출을 명시적 키 기반 `PhiloxRng` / `jax.random.split` 스트림으로 자동 승격합니다.

---

## 9. 안전성 불변식 치트 시트

| 계층 | 메커니즘 | 강제 시점 | 핫패스 오버헤드 | 주요 크레이트 |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, `.unwrap()` 제로, `clippy.toml` `partial_cmp` 금지 | 컴파일 타임 | `0` | 12개 순수 Rust 코어 크레이트 전체 |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | 컴파일 타임 + 경계 | 추가 `0`바이트 (`NonZero` 니치) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + 1032B `Copy` TLS `ErrorSlot` | 런타임 경계 | FFI 호출당 TLS 셀 초기화 1회 | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | 생성 시 + 컴파일 타임 | `0` (`#[repr(transparent)]`, 4B/8B) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified \| Finite \| MaskSafe>` (`PhantomData`) | 컴파일 타임 + 유입 경계 | `0`바이트 (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | 4B `DeviceNumericStatus` + 아핀 `VerifiedGrads<'a>` + `step_verified` | 단일 융합 패스 + 컴파일 타임 | 추가 메모리 패스 `0` | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + Lemire 기각법 | 생성 시 + 명시적 키 | 4워드 블록 캐시 (라운드 4배 감소) | `synop-dtype` |

---

## 10. FAQ 및 문제 해결

- **`TypedTensor<S>`가 메모리나 런타임 오버헤드를 추가하나요?**
  아니요. `TypedTensor<S>`는 0바이트 `PhantomData<S>` 마커를 가진 `#[repr(transparent)]` 래퍼입니다(Rust에서는 `const _` 단언이 `DenseTensor`와 동일한 크기를 증명하고, C++20에서는 `static_assert(sizeof == sizeof(void*))`가 8바이트임을 증명합니다). 검증은 외부 입력 경계나 상태 전이 지점에서만 실행됩니다.
- **`softmax_mask_safe`가 모든 원소가 `-Inf`인 행에서 `NaN` 대신 정상 결과를 반환하는 이유는 무엇인가요?**
  가변 길이 패딩 배치에서는 완전히 패딩된 쿼리 행의 모든 키가 `-Inf`로 마스킹될 수 있습니다. 일반적인 `exp(x - max)`는 `exp(-Inf - (-Inf)) = exp(NaN) = NaN`을 계산합니다. `softmax_mask_safe`는 전체가 `-Inf`인 행을 명시적으로 정확한 `0.0` 확률로 매핑하여 반환되는 `TypedTensor<Finite>` 불변식이 항상 성립하도록 보장합니다.
- **Clippy가 `.partial_cmp()` 호출을 거부했습니다. 대신 무엇을 작성해야 하나요?**
  먼저 유한성을 검증(`FiniteF32::try_new` 또는 `validate_slice_f32`)한 뒤 `FiniteF32::cmp` 또는 `f32::total_cmp` / `f64::total_cmp`를 사용합니다.
- **C++20, C#, Java에서 `SYNOP_ERR_NON_FINITE`(코드 `3`)를 어떻게 진단하나요?**
  스레드 로컬 진단 메시지(`synop::Expected`의 `err.message` / `SynopResult` / `synop_last_error_utf8`)를 확인하고, `numeric_status_clear()`로 초기화하기 전에 `numeric_status_snapshot()`(`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`)을 조회합니다.
- **`VerifiedGrads::clip_and_verify`와 `GradScaler::try_unscale_and_verify`는 각각 언제 사용해야 하나요?**
  FP32/BF16 학습에서 단일 패스로 L2 그래디언트 클리핑과 유한성 검증을 동시에 수행하려면 `VerifiedGrads::clip_and_verify`를 사용합니다. FP16 AMP 학습에서는 `&mut params`를 차용하기 전에 동적 손실 스케일 언스케일링, 오버플로 감지, 자동 백오프, 스텝 건너뛰기를 원자적으로 처리하는 `GradScaler::try_unscale_and_verify`를 사용합니다.
