# 02 — 안전성 및 수치 무결성 아키텍처

:::tldr
- **목표** | 6개 언어 전반에서 NULL 디바이스 포인터, 무음 NaN/Inf 전파, 오염된 옵티마이저 모멘트, 전역 RNG 드리프트를 차단합니다.
- **순서** | 5계층 방어 파이프라인 -> 타입상태 및 스텝 실행 순서 -> 위험 패턴 vs SynOP 보장 -> FFI PanicFirewall 및 PhiloxRng -> 상세 참조.
- **보장** | 핫패스 런타임 비용 0: `0`바이트 팬텀 타입상태, `#[repr(transparent)]` 4B/8B 스칼라, 단일 4B `AtomicU32` 결함 래치만 사용합니다.
:::

> **먼저 알아둘 용어**: **타입스테이트(Typestate)**는 값의 상태(`Unverified`·`MaskSafe`·`Finite`)를 타입 이름에 적어 컴파일 시점에 잘못된 조합을 막는 기법입니다. **아핀 토큰(`VerifiedGrads<'a>`)**은 복사·복제가 불가능해 한 번만 소비할 수 있는 권한표입니다. **TLS(Thread-Local Storage)**는 스레드마다 따로 쓰는 고정 메모리 칸이며, **`dlclose`**는 다른 언어가 불러온 공유 라이브러리를 언로드하는 동작입니다. *(쉬운 개념 입문서: [텐서 상태 구분과 `NaN`/`Inf` 전이 차단](../concepts/compile-time-typestates-and-numeric-safety.html) · [하드웨어·CUDA·NCCL DType 호환성 가드](../concepts/hardware-dtype-compatibility-guard.html) · [다중 프로그래밍 언어 지원과 언어 간 ABI](../concepts/multi-language-abi.html))*

---

## 1. 5계층 방어 파이프라인

SynOP은 5개의 적층 계층과 키 분리 PRNG 결정론으로 수치·메모리 결함을 가장 이른 컴파일 타임 또는 경계 관문에서 차단합니다.

```mermaid
flowchart TD
    L1["1. 크레이트 경계<br/>#![forbid(unsafe_code)] · clippy.toml"]:::copper
    L2["2. 물리 NULL 및 FFI<br/>DeviceBacking · 1032B PanicFirewall"]:::teal
    L3["3. 도메인 스칼라 뉴타입<br/>FiniteF32 · PositiveF32 · LogProbF32"]:::teal
    L4["4. 0바이트 타입상태<br/>TypedTensor&lt;Unverified · MaskSafe · Finite&gt;"]:::teal
    L5["5. 결함 래치 및 아핀 토큰<br/>4B DeviceNumericStatus · VerifiedGrads&lt;'a&gt;"]:::copper

    L1 --> L2 --> L3 --> L4 --> L5
```

| 프로덕션 장애 유형 | 기존 프레임워크의 근본 원인 | SynOP 방어 계층 | 핵심 크레이트 |
| :--- | :--- | :--- | :--- |
| **NULL / 0바이트 디바이스 역참조** | OOM 또는 빈 뷰(`[0, 768]`)가 `0x0`을 C/CUDA 커널로 전달함 | **L2**: `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | `synop-hal` |
| **인과 `-Inf` 유출 / 전체 `-Inf` NaN** | 마스킹된 로짓이 선형 레이어로 유입되거나 `exp(-Inf)/0 = NaN` 발생 | **L4**: `TypedTensor<MaskSafe>`를 `softmax_mask_safe`로 정화 -> `Finite` | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **NaN 오염 옵티마이저 모멘트** | 미검증 `optimizer.step()`이 AdamW `(m, v)`를 `NaN`으로 영구 고착 | **L5**: 4B `DeviceNumericStatus` + 아핀 `VerifiedGrads<'a>` + `GradScaler` | `synop-compute`, `synop-autograd` |
| **전역 가변 RNG 드리프트** | `torch.manual_seed`가 드롭아웃, 로깅, 랭크 샤딩을 서로 결합시킴 | **PRNG**: `PhiloxRng` + 13개 `RngDomain` 태그 + 암호학적 `fork()` | `synop-dtype`, `synop-translate` |
| **NaN 무음 정렬 및 `.unwrap()` 패닉** | `partial_cmp`가 `NaN`에서 `None`을 반환해 top-$k$ 라우팅을 손상 | **L1**: `#![forbid(unsafe_code)]`, `.unwrap()` 금지, `clippy.toml` `partial_cmp` 금지 | 핵심 크레이트 12개 + `clippy.toml` |

---

## 2. 컴파일 타임 타입상태 및 런타임 실행 순서

### 타입상태 전이 (`TypedTensor<S>`)

`TypedTensor<S>`(`crates/synop-compute/src/typed_tensor.rs`)는 `DenseTensor` 위의 `#[repr(transparent)]` 래퍼이며 `0`바이트 `PhantomData<S>` 마커를 가집니다(Rust에서 `size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()`, C++20에서 `8`바이트).

```mermaid
stateDiagram-v2
    direction LR
    state "TypedTensor&lt;Unverified&gt;<br/>원시 FFI / 디스크 유입" as Unverified
    state "TypedTensor&lt;MaskSafe&gt;<br/>-Inf 허용; NaN/+Inf 금지" as MaskSafe
    state "NonFiniteError<br/>NaN 또는 Inf 거부" as NonFiniteError
    state "TypedTensor&lt;Finite&gt;<br/>100% 유한 값" as Finite

    [*] --> Unverified : from_raw()
    Unverified --> MaskSafe : verify_mask_safe()
    Unverified --> NonFiniteError : NaN / Inf
    Unverified --> Finite : verify_finite()
    MaskSafe --> Finite : softmax_mask_safe()
```

### 학습 스텝 실행 순서

커널은 연산별 호스트 동기화 없이 4바이트 relaxed 원자 쓰기(`DeviceNumericStatus`) 한 번으로 수치 결함을 기록합니다. `VerifiedGrads<'a>`는 가중치가 갱신되기 직전 옵티마이저 경계에서 래치를 한 번 읽고 초기화합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Host as 호스트
    participant Kern as Autograd / 커널
    participant Latch as DeviceNumericStatus (4B)
    participant Grads as VerifiedGrads&lt;'a&gt;
    participant Opt as 옵티마이저

    Host->>Kern: 순전파 및 역전파 실행
    Kern->>Latch: NaN/Inf 발생 시 atomicOr(flags | op_tag)
    Host->>Grads: clip_and_verify() / try_unscale_and_verify()
    Grads->>Latch: check_and_clear() (원자 swap)
    Latch-->>Grads: 정상(0) 또는 결함 마스크 + 최초 op_tag
    Note over Grads,Opt: 결함 시: GradScaler가 스케일 축소, 래치 초기화, None 반환(가중치 불변)
    Grads->>Opt: step_verified(params, verified) [토큰 소비]
    Opt-->>Host: 유한성 검증 완료 그래디언트로 가중치 갱신
```

### 5단계 안전성 라이프사이클

:::steps
#### 1. 크레이트 경계 및 전순서 강제

순수 Rust 크레이트 12개(`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework`, `synop-translate`)와 `synop-compute`의 안전성 모듈(`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/`, `domains/`)은 `#![forbid(unsafe_code)]`를 강제합니다. 프로덕션 코드는 `.unwrap()` 없이 타입 오류(`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`)를 반환하며, 워크스페이스 `clippy.toml`은 `core::cmp::PartialOrd::partial_cmp` 호출을 금지합니다.

#### 2. 디바이스 메모리를 `DeviceBacking`으로 감싸기

`synop-hal::core::types`는 8바이트 `DeviceAddr(NonZeroU64)`(오버플로 검사 `checked_add` 포함)와 `DeviceBacking::{Empty, Allocated { addr: DeviceAddr, len: NonZeroUsize }}`를 정의합니다. `DeviceBacking::from_raw(raw_ptr, byte_len, op)`은 빈 뷰(`byte_len == 0`)와 실제 할당을 구분하며 `byte_len > 0 && raw_ptr == 0`을 `Err(HalError::NullPointer { op })`로 즉시 거부합니다.

#### 3. 하이퍼파라미터를 도메인 스칼라로 검증

API 경계에서 `try_new(...)`로 `#[repr(transparent)]` 스칼라를 한 번만 생성합니다. C++20(`synop/safety.hpp`), C#(`SynOP.Safety`), Java 23(`rs.synop.safety.DomainScalars`)도 동일한 4B/8B 레이아웃을 노출합니다.

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;            // rejects <= 0.0, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN
    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

#### 4. `TypedTensor<S>` 상태 전이 전파

모든 전이는 Rust, C++20(`requires std::is_same_v<State, ...>`), C#(`TypedTensorOps` 확장 메서드)에서 컴파일 타임에 검사됩니다.

| 출발 상태 | 연산 | 도착 상태 | 보장 내용 |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `Unverified` | 제로카피 유입 래퍼 |
| `Unverified` | `.verify_finite(&ctx, op)` | `Finite` | `NaN`, `+Inf`, `-Inf` 거부 |
| `Unverified` | `.verify_mask_safe(&ctx, op)` | `MaskSafe` | `NaN`, `+Inf` 거부; `-Inf` 허용 |
| `Finite` | `.into_mask_safe()` | `MaskSafe` | 제로 비용 확장 (`Finite ⊂ MaskSafe`) |
| `Finite` + `Finite` | `add_finite(&ctx, &a, &b)` | `Finite` | `±Inf` 오버플로 거부 |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `MaskSafe` | 상삼각 `0.0` / `-Inf` 마스크 |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `MaskSafe` | `NaN` / `+Inf` 거부 |
| `MaskSafe` | `softmax_mask_safe(&ctx, &logits)` | `Finite` | `-Inf -> 0.0` 정화 (전체 `-Inf` 행도 `NaN` 없이 `0.0`) |
| `MaskSafe` | `log_softmax_mask_safe(&ctx, &logits)` | `MaskSafe` | `-Inf` 보존; `NaN` / `+Inf` 거부 |

#### 5. `DeviceNumericStatus` 및 `VerifiedGrads<'a>`로 업데이트 커밋

`DeviceNumericStatus`는 결함 플래그를 4바이트 `AtomicU32`(또는 GPU `atomicOr`) 하나에 패킹합니다: Bit 31(`0x8000_0000`, `FLAG_NAN`), Bit 30(`0x4000_0000`, `FLAG_POS_INF`), Bit 29(`0x2000_0000`, `FLAG_NEG_INF`), Bits 0..=28(`0x1FFF_FFFF`, 최초 위반 `OpCode`를 보존하는 `OP_TAG_MASK`). 복사·복제 불가 아핀 토큰은 `VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify`(단일 융합 L2 노름 + 유한성 패스), `GradScaler::try_unscale_and_verify`(AMP)로 생성합니다.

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
    // Unscales by 1/scale and checks DeviceNumericStatus + gradient finiteness.
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            opt.step_verified(params, verified)?; // Consumes affine token; weights mutate only when finite
            Ok(true)
        }
        None => {
            // Weights and optimizer moments were never touched; diagnose offending tensors.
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

Layer 2 `synop_tensor::Tensor` 핸들에는 `synop_inspect::scan_non_finite(ctx, &tensor)`로 읽기 전용 `(nan_count, inf_count)` 스캔을 직접 수행할 수 있습니다.
:::

---

## 3. 위험 패턴 vs SynOP 보장

### 1. 정렬 및 `clippy.toml` `partial_cmp` 금지

:::compare
@col bad NaN 무음 `partial_cmp` (Clippy에서 차단)
```rust
// FAILS clippy (`disallowed_methods`):
// partial_cmp returns None on NaN, turning
// unwrap_or(Ordering::Equal) into top-k corruption.
scores.sort_by(|a, b| {
    b.partial_cmp(a)
        .unwrap_or(std::cmp::Ordering::Equal)
});
```

@col good `FiniteF32` 또는 `total_cmp` 전순서 정렬
```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into Ord + Eq + Hash FiniteF32.
let mut finite: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite.sort_by(|a, b| b.cmp(a));

// Option B: After validate_slice_f32(&scores)?, sort totally.
scores.sort_by(|a, b| b.total_cmp(a));
```
:::

### 2. 원시 디바이스 포인터 vs `DeviceBacking`

:::compare
@col bad 미검증 `u64` 포인터 + 길이
```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 with byte_len == 4096.
    // Dereferences NULL inside GPU/C kernel.
    cuda_launch_raw(raw_ptr, byte_len);
}
```

@col good `DeviceBacking::from_raw` + `NonZeroU64`
```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (0, >0) immediately with HalError::NullPointer.
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let (_non_zero_ptr, _non_zero_len) = (addr.get(), len.get());
    Ok(())
}
```
:::

### 3. 미검증 갱신·마스크 유출 vs 타입상태 + 아핀 토큰

:::compare
@col bad 유출된 `MaskSafe` 또는 이중 스텝 옵티마이저
```rust
// 1. COMPILE ERROR [E0308]: MaskSafe cannot enter add_finite!
let masked = apply_additive_mask(&ctx, &scores, &mask)?;
let _leaked = add_finite(&ctx, &masked, &scores);

// 2. COMPILE ERROR: private fields block forging VerifiedGrads;
//    [E0382] blocks double-stepping after move!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // rejected!
```

@col good `softmax_mask_safe` 정화 + 일회성 `step_verified`
```rust
// 1. Purify MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
let masked: TypedTensor<MaskSafe> = apply_additive_mask(&ctx, &scores, &mask)?;
let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;
let residual = TypedTensor::<Finite>::zeros_f32(&ctx, &[2, 2])?;
let _out: TypedTensor<Finite> = add_finite(&ctx, &probs, &residual)?;

// 2. Borrow-checked, single-use affine optimizer update.
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
```
:::

:::details C++20 등가 구현 (`cpp/include/synop/tensor.hpp`, `requires` 콘셉트)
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

    // COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`
    // auto bad = masked.value().add_finite(fin.value());

    // Compiles: `softmax_mask_safe()` requires `MaskSafeState` -> returns `TypedTensor<FiniteState>`
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value());
        (void)combined;
    }
}
```
:::

---

## 4. 6개 프로그래밍 언어별 안전성 검증 호출 예제

동일한 `FiniteF32` / 슬라이스 유한성 검증 / `TypedTensor<Finite>` · `MaskSafe` 정화 경로를 6개 개발용 언어에서 그대로 호출할 수 있습니다.

:::tabs group=lang
@tab [rs] Rust
```rust
use synop_compute::{
    apply_additive_mask, softmax_mask_safe, ComputeContext, ComputeResult, Finite, MaskSafe,
    TypedTensor,
};
use synop_dtype::{FiniteF32, LogProbF32, PositiveF32};

fn check_and_softmax() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = ComputeContext::cpu(2)?;
    let _eps = PositiveF32::try_new(1e-5)?;
    let _lp = LogProbF32::try_new(-0.35)?;
    let _v = FiniteF32::try_new(1.25)?;

    let scores = TypedTensor::<Finite>::from_f32_slice(&ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, 2)?;
    let masked = apply_additive_mask(&ctx, &scores, &mask)?;
    let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;
    assert_eq!(probs.shape(), &[2, 2]);
    Ok(())
}
```

@tab [py] Python
```python
from synop._core import dtype as dt_core

# 도메인 유한 스칼라 및 슬라이스 유한성 검사 (NaN/Inf 유입 시 ValueError 발생)
val = dt_core.finite_f32_check(1.25)
dt_core.validate_slice_f32([1.0, 2.0, 0.5, 1.5])

# 무상태 결정론 Philox4x32 블록 추출 (동일 시드·도메인·블록 -> 비트 동일)
block = dt_core.philox4x32_block(seed=2026, domain=0, block_idx=0)
print(f"finite={val}, philox={block}")
```

@tab [ts] TypeScript
```ts
import {
  finiteF32,
  logProbF32,
  positiveF32,
  unitIntervalF32,
  validateSliceF32,
} from "@synop-rs/synop";

const eps = positiveF32(1e-5);
const dropP = unitIntervalF32(0.1);
const lp = logProbF32(-0.35);
const v = finiteF32(1.25);

// NaN / ±Inf 포함 시 즉시 오류 발생
validateSliceF32(new Float32Array([1.0, 2.0, 0.5, 1.5]));
console.log({ eps, dropP, lp, v });
```

@tab [cpp] C++20
```cpp
#include <cstdio>
#include "synop/synop.hpp"

int main() {
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) {
        std::fprintf(stderr, "error: %s\n", (!fin ? fin.error() : mask.error()).message.c_str());
        return 1;
    }
    auto masked = fin.value().apply_additive_mask(mask.value());
    auto probs  = masked ? masked.value().softmax_mask_safe() : synop::Expected<synop::TypedTensor<synop::FiniteState>>(masked.error());
    return probs ? 0 : 1;
}
```

@tab [cs] C# / Unity
```csharp
using System;
using SynOP.Core;
using SynOP.Safety;

var eps = PositiveF32.TryNew(1e-5f).Unwrap();
var v   = FiniteF32.TryNew(1.25f).Unwrap();

ReadOnlySpan<float> scores = stackalloc float[] { 1.0f, 2.0f, 0.5f, 1.5f };
SynopSafety.ValidateF32Slice(scores, out nuint badIndex).Unwrap();

ReadOnlySpan<long> dims = stackalloc long[] { 2, 2 };
using var tFin    = TypedTensorOps.FromF32Finite(scores, dims).Unwrap();
using var tMask   = TypedTensorOps.CausalMaskF32(2).Unwrap();
using var tMasked = tFin.ApplyAdditiveMask(tMask).Unwrap();
using var tProbs  = tMasked.SoftmaxMaskSafe().Unwrap();
Console.WriteLine($"eps={eps.Value}, v={v.Value}, lastErr={SynopSafety.LastErrorCode()}");
```

@tab [java] Java 23
```java
import rs.synop.SynopRuntime;
import rs.synop.core.TypedTensor;
import rs.synop.core.TypedTensor.FiniteState;
import rs.synop.core.TypedTensor.MaskSafeState;
import rs.synop.safety.DomainScalars.FiniteF32;
import rs.synop.safety.DomainScalars.PositiveF32;

PositiveF32 eps = PositiveF32.tryNew(1e-5f).unwrap();
FiniteF32 val   = FiniteF32.tryNew(1.25f).unwrap();

try (TypedTensor<FiniteState> tFin    = TypedTensor.fromF32Finite(new float[]{1f, 2f, 0.5f, 1.5f}, new long[]{2L, 2L}).unwrap();
     TypedTensor<MaskSafeState> tMask = TypedTensor.causalMaskF32(2L).unwrap();
     TypedTensor<MaskSafeState> m     = TypedTensor.applyAdditiveMask(tFin, tMask).unwrap();
     TypedTensor<FiniteState> probs   = TypedTensor.softmaxMaskSafe(m).unwrap()) {
    System.out.println("eps=" + eps.value() + " val=" + val.value() + " err=" + SynopRuntime.lastErrorCode());
}
```
:::

---

## 5. FFI PanicFirewall 및 키 분리 결정론

Rust 패닉이 `extern "C"` 경계를 넘어 unwind되면 미정의 동작(UB)이 되며, 힙 할당 TLS 문자열은 Unity·UE5·JVM이 `dlclose`/`FreeLibrary`를 호출할 때 크래시를 유발합니다. 별개로 전역 가변 RNG는 워커 간 비트 단위 재현성을 깨뜨립니다.

:::cards
@card [FIREWALL] `ffi_guard` (`synop-ffi`)
모든 `extern "C"` 진입점을 `catch_unwind(AssertUnwindSafe(f))`로 감싸 타입 오류를 `SynopStatus`(`0..6`)로, 예기치 않은 패닉을 `SYNOP_ERR_PANIC (255)`로 변환합니다.

@card [TLS] 1032B `!needs_drop` `ErrorSlot`
힙 할당과 TLS 소멸자가 없는 고정 `#[repr(C)]` `Copy` 버퍼이며 `synop_last_error_code()`, `synop_last_error_utf8(&out_len)`, `synop_clear_last_error()`로 조회합니다.

@card [PRNG] Philox-4x32-10 + `RngDomain`
13개의 명시적 64비트 도메인(`PhiloxKey::from_seed_domain`), 암호학적 `fork(id)`, Lemire 기각 샘플링(`next_bounded_u32/u64`, `shuffle`), `(0.0, 1.0)` 구간 53비트 `next_open01_f64()`를 제공합니다.

@card [TRANSLATE] 자동 RNG 리프팅
`synop-translate`(`DialectVerifier`와 `SourceRewriter`)가 전역 상태 기반 `torch.randn(...)` 호출을 키 분리 `PhiloxRng` / `jax.random.split` 스트림으로 자동 변환합니다.
:::

:::compare
@col a 1032바이트 `dlclose` 안전 TLS `ErrorSlot` (`crates/synop-ffi/src/firewall.rs`)
```rust
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ErrorSlot {
    pub code: SynopStatus, // 4 bytes
    pub len: u32,          // 4 bytes
    pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
}
// Compile-time proof:
// size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
```

@col b 도메인 분리 `PhiloxRng` 및 자식 분기 (`synop-dtype::rng`)
```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer stream: unaffected by draws in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Lemire Fisher-Yates
```
:::

---

## 6. 상세 참조

:::details 감사된 unsafe 경계 및 안전성 불변량 매트릭스
### 감사된 `unsafe` 경계

| 경계 크레이트 / 모듈 | `unsafe` 필요 사유 | 감사된 불변량 |
| :--- | :--- | :--- |
| `synop-hal::pal` | `dlopen` / `dlsym` 동적 드라이버 로드, OS 메모리 조회 | 심볼 포인터 NULL 검증, fork 에폭 가드 |
| `synop-hal::cpu` | 명시적 AVX2+FMA+F16C 인트린식, Linux THP 슬랩, MXCSR `DenormalGuard` | 디스패치 전 런타임 ISA 탐색, 슬라이스 경계 검증 |
| `synop-hal::accel` | CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan, TPU PJRT C API | 모든 디바이스 포인터를 `DeviceAddr`/`DeviceBacking`으로 래핑 |
| `synop-ffi` | C99/C++20/C#/Java/UE5/Unity용 `extern "C"` 진입점 | 모든 진입점을 `ffi_guard`(`PanicFirewall`) + `NonNull`로 보호 |
| `synop-node` / `src/python` | Node-API v9(`napi-rs`) 및 PyO3 FFI 바인딩 | 핸들 검증, Rust 패닉을 JS/Python 예외로 변환 |
| `synop-dist` / `synop-io` / `synop-serve` | 런타임 `libnccl.so.2`, mmap 체크포인트 I/O, 저수준 풀 프리미티브 | 접근 전 경계 검증 및 헤더 매직·정렬 검사 |

### 안전성 불변량 요약

| 계층 | 메커니즘 | 강제 시점 | 핫패스 오버헤드 | 핵심 크레이트 |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, `.unwrap()` 금지, `clippy.toml` `partial_cmp` 금지 | 컴파일 타임 | `0` | 순수 Rust 핵심 크레이트 12개 |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | 컴파일 타임 + 경계 | 추가 `0`바이트 (`NonZero` 니치) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + 1032B `Copy` TLS `ErrorSlot` | 런타임 경계 | FFI 호출당 TLS 셀 1회 초기화 | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | 생성 시점 + 컴파일 타임 | `0` (`#[repr(transparent)]`, 4B/8B) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified / MaskSafe / Finite>` (`PhantomData`) | 컴파일 타임 + 유입 시점 | `0`바이트 (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | 4B `DeviceNumericStatus` + 아핀 `VerifiedGrads<'a>` + `step_verified` | 단일 융합 패스 + 컴파일 타임 | 추가 메모리 패스 `0` | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + Lemire 기각 샘플링 | 생성 시점 + 명시적 키 | 4워드 블록 캐시 (라운드 4배 절감) | `synop-dtype` |
:::

:::details 도메인 스칼라 뉴타입, C99 상태 코드 및 FAQ
### 도메인 스칼라 뉴타입 (`synop-dtype::finite`)

| 뉴타입 | 크기 | 불변량 | 헬퍼 / 상수 | 차단하는 버그 유형 |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | 보상·손실·클립의 무음 `NaN`/`Inf`, `-0.0` 해시 불일치 |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | 고정밀 손실·어드밴티지·지표 손상 |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | RMSNorm/Adam `eps`, `temperature`, `max_norm`의 0 나눗셈 |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | 음수 학습률, 가중치 감쇠, KL 페널티 가중치 |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | 범위 이탈 드롭아웃 `p`, Adam `beta1`/`beta2`, `top_p`, GAE `lambda` |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | GRPO/PPO/DPO 비율을 붕괴시키는 양수 로그확률($p > 1$) 또는 `-Inf` |

### C99 `SynopStatus` 코드 및 `RngDomain` 태그

| 상수 | 코드 | 진단 래퍼 |
| :--- | :---: | :--- |
| `SYNOP_OK` | `0` | 성공 |
| `SYNOP_ERR_NULL_POINTER` | `1` | C99: `synop_last_error_code()` / `synop_last_error_utf8(&out_len)` / `synop_clear_last_error()` |
| `SYNOP_ERR_INVALID_ARG` | `2` | C++20: `synop::last_error_code()`, `synop::Expected<T>`의 `err.message` |
| `SYNOP_ERR_NON_FINITE` | `3` | `numeric_status_snapshot()`(`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`) 조회 후 `numeric_status_clear()` 호출 |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | C#: `SynopSafety.LastErrorCode()`, `SynopResult` |
| `SYNOP_ERR_COMPUTE` | `5` | Java 23: `SynopRuntime.lastErrorCode()` |
| `SYNOP_ERR_RL` | `6` | RL 트레이너 브리지 오류 |
| `SYNOP_ERR_PANIC` | `255` | `ffi_guard`가 포착한 Rust 패닉 |

전체 13개 `RngDomain` 태그: `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG`, `TELEMETRY`.

### 핵심 경계 사례 규칙

- **`softmax_mask_safe`의 전체 `-Inf` 행**: 일반 `exp(x - max)`는 전체 패딩된 쿼리 행에서 `exp(-Inf - (-Inf)) = NaN`을 만듭니다. `softmax_mask_safe`는 전체 `-Inf` 행을 정확한 `0.0`으로 매핑해 `TypedTensor<Finite>`를 유지합니다.
- **`clip_and_verify` vs `GradScaler::try_unscale_and_verify`**: FP32/BF16 단일 패스 융합 L2 클리핑+검증에는 `VerifiedGrads::clip_and_verify`를 사용합니다. FP16 AMP 동적 언스케일링, 오버플로 백오프, 원자적 스텝 건너뛰기에는 `GradScaler::try_unscale_and_verify`를 사용합니다.
:::

:::details 검증 명령
```bash
# 1. Core safety layers: Domain scalars, DeviceBacking, TypedTensor<S>, DeviceNumericStatus, VerifiedGrads
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd

# 2. Enforce workspace clippy.toml ban on partial_cmp
CUDA_VISIBLE_DEVICES= cargo clippy -p synop-dtype -p synop-compute -p synop-autograd -- -D warnings

# 3. FFI PanicFirewall, C++20 (-fno-exceptions -fno-rtti) TypedTensor, C#, and Java 23 parity
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check
```
:::
