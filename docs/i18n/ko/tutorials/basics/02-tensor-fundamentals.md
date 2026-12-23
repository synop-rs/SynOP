# 02. 텐서 생성과 기본 연산

딥러닝의 모든 입력·가중치·출력은 **텐서(Tensor)** 로 표현됩니다. 이 문서에서는 Python과 Rust에서 텐서를 만들고, 형상(shape)을 바꾸며, 기본 연산을 수행하는 흐름을 다룹니다.

---

## `Tensor`와 `TensorType` (그리고 새 `TensorType` 확장 방법)

SynOP의 공개 텐서 체계는 중복 개념 없이 두 가지로 단순화됩니다.

- **`Tensor` (최상위 추상화)**: 서로 다른 표현·자료형을 가진 텐서 간의 연산 충돌을 방지하고 중재하는 최상위 추상화입니다.
- **`TensorType` (표현 · 저장 갈래)**: `Tensor`가 어떤 저장 구조로 구체화되는지를 지정합니다.

| `TensorType` | 대상 | 용도 |
| :--- | :--- | :--- |
| `Dense` | `synop.Tensor` / `DenseTensor` | 일반 학습·추론의 연속 메모리 밀집 텐서 |
| `Sparse(Csr / Coo / Csc / Bsr)` | `tensor.CsrMatrix` 등 | 그래프·희소 행렬·대규모 인접 행렬 |
| `Custom(tag)` | 사용자 확장 텐서 | 새로운 텐서 개념(`Ragged`, `BlockSparse` 등) 추가 |

### 새 `TensorType`을 추가하고 싶을 때 (`TensorMeta` · `TensorDescriptor` 확장 SPI)

프레임워크 개발자가 새로운 텐서 개념을 추가할 때는 코어 ABI를 수정할 필요 없이, **`TensorDescriptor`** 를 구현해 `TensorType::Custom(tag)`와 **128B 고정 ABI 구조체 `TensorMeta`**(형상·스트라이드·자료형·디바이스)만 반환하면 됩니다.

```rust
use synop_dtype::ScalarDType;
use synop_tensor::{TensorDescriptor, TensorMeta, TensorResult, TensorType, build_tensor_meta};

struct MyRaggedTensor { rows: usize, cols: usize }

impl TensorDescriptor for MyRaggedTensor {
    fn tensor_type(&self) -> TensorType { TensorType::Custom(1001) }
    fn tensor_meta(&self) -> TensorResult<TensorMeta> {
        build_tensor_meta(&[self.rows as i64, self.cols as i64], ScalarDType::F32)
    }
}
```

연산 계층은 다음 3단 승계 구조와 `AnalysisEngine` 통제 모델을 따릅니다.

- **`compute`**: `Tensor`에 직접 작용하는 **원자적(atomic)·무상태** 기초 연산
- **`nn.functional`**: `compute`를 승계해 `AnalysisEngine` 추적과 신경망 실행을 담당하는 `nn.Module` 하위 함수
- **`nn.Module`**: `Parameter`(`ParamId`) 상태를 보유하며 `AnalysisEngine`을 직접 바인딩·컨트롤하고 내부 실행을 `nn.functional`에 위임

---

## 텐서 만들기

:::tabs group=lang
@tab [py] Python
```python
import synop
from synop import compute

# 리스트로부터 2x3 FP32 텐서 생성
x = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
zeros = synop.Tensor.zeros([2, 3])
ones = synop.Tensor.ones([3, 2])

print("shape:", x.shape, "numel:", x.numel())

# 행렬 곱과 활성화 함수
y = x.matmul(ones)
activated = compute.activation(y, "relu")
print("y shape:", y.shape, "values:", activated.tolist())
```

@tab [rs] Rust
```rust
use synop_compute::{ComputeContext, DenseTensor, activation, matmul, ActivationOp};

let ctx = ComputeContext::cpu(2)?;
let x = DenseTensor::from_f32_slice(&ctx, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
let ones = DenseTensor::ones_f32(&ctx, &[3, 2])?;

let y = matmul(&ctx, &x, &ones, false)?;
let activated = activation(&ctx, &y, ActivationOp::Relu)?;
println!("shape={:?} values={:?}", &y.dims()[..y.rank()], activated.to_f32_vec(&ctx)?);
```
:::

---

## 형상 변경과 슬라이싱

```python
import synop

t = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])
flat = t.reshape([6])
transposed = t.permute([1, 0])
first_row = t.slice(0, 0, 1)

print("flat:", flat.shape, "transposed:", transposed.shape, "slice:", first_row.shape)
```

---

## 정수 라벨 텐서 주의

분류 문제의 `cross_entropy_loss`는 클래스 인덱스를 **부호 없는 32비트 정수(`U32`)** 텐서로 받습니다.

```python
import synop

labels = synop.Tensor.from_u32_list([0, 3, 7, 1], [4])
print(labels.shape, labels.dtype)
```

---

## 불변 · 가변 영역 통제 (`synop_dtype::mutability` & `DenseTensor`)

SynOP은 최하위 `synop-dtype` 계층(`#![no_std]`, `#![forbid(unsafe_code)]`)에서부터 **불변(`Immutable`) 영역과 가변(`Mutable`) 영역을 타입으로 분리**합니다.

- **기본 상태 (`Access<T, Immutable>`)**: 함수 바깥에서는 읽기(`as_ref`)만 가능하며 가변 접근(`as_mut`) 자체가 컴파일 타임에 존재하지 않습니다.
- **구역 전환 키 (`MutKey`)**: 허가된 계산·레이어·옵티마이저 구역(`MutKey::enter_region`, `DenseTensor::with_mut`)에 들어갈 때만 일시적으로 `Access<T, Mutable>`이 되고, **클로저를 빠져나오는 순간 자동으로 `Immutable`로 복귀**합니다.
- **영구 상수 잠금 (`freeze()` / `into_immutable()` / `Access::constant`)**: LoRA 기본 가중치나 고정 마스크처럼 절대 변하면 안 되는 텐서를 잠그면, 어떤 가변 연산(`adamw_step`, `kv_cache_update`)이나 `MutKey` 진입도 즉시 차단됩니다.
- **Copy-on-Write 격리 (`ensure_mutable`)**: 단독 소유(`storage_ref_count == 1`)일 때는 0-할당 제자리 연산으로 동작하고, `Tape`와 버퍼를 공유 중이면 자동 복사 분리해 역전파 원본을 보호합니다.
- **다중 정밀도 · 1:1 대입 함수**: 공개 표면에서 raw `*_inplace`를 숨기고, 허가된 `MutKey` 구역 안에서만 `TensorMutAssign`(`zero_assign`, `add_assign`, `sub_assign`, `mul_assign`, `div_assign`)으로 `F32`/`F64`/`BF16`/`F16`을 일관되게 다룹니다.

```rust
use synop_compute::{DenseTensor, MutKey, TensorMutAssign, l2_norm_sq};

// 1. 기본 불변 Access 래퍼 생성 -> 허가된 MutKey 구역 안에서만 가변 전환 -> 탈출 시 자동 불변 복귀
let tensor = DenseTensor::from_f32_slice(&ctx, &[2], &[2.0, 4.0])?.into_access();
let (tensor, norm_sq) = MutKey::enter_region(|key| {
    tensor.in_mut_scope(key, |m| {
        m.mul_scalar_assign(&ctx, 0.5)?;
        l2_norm_sq(&ctx, m.as_ref())
    })
})?;
assert!(!tensor.is_mutable_state()); // 자동 Immutable 복귀

// 2. 영구 상수 잠금: 어떤 가변 진입도 즉시 거부
let frozen = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, 1.0])?
    .into_immutable()
    .into_access();
assert!(MutKey::enter_region(|key| {
    frozen.in_mut_scope(key, |m| m.zero_assign(&ctx))
}).is_err());
```

### Python 1:1 대응 (`synop.Access` · `mut_region` · 자동미분 연산자)

Python에서도 일반 `Access`는 `+=`/`-=`/`*=`/`/=`/`@=` 연산자까지 모두 **`synop.functional` 순수 함수(자동미분 가능, 원본 버퍼 무오염)**로 동작하고, `Access.constant(...)`로 잠긴 영구 상수만 `MutabilityError`로 즉시 차단합니다.

```python
import synop
from synop import Access, mut_region, nn

# 1. 일반 Access: +=, *=, /= 도 순수 함수로 동작 (원본 버퍼 미변경 + 자동미분 가능)
acc = Access(synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2]))
acc *= 2.0
acc /= 2.0

# 2. 함수를 매개한 가변 전환: 들어갈 때만 MutableAccess, 나올 때 자동 Immutable 복귀
with mut_region() as key:
    acc, _ = acc.in_mut_scope(
        key,
        lambda m: m.apply(lambda cur: synop.functional.scale(cur, 2.0)),
    )

# 3. 영구 상수 + 순수 연산자(`*`, `+`, `@`)는 nn.functional에 속해 그대로 자동미분 가능
shift = Access.constant(synop.Tensor.from_list([0.2, -0.2, 0.2, -0.2], [2, 2]))
layer = nn.Linear(3, 2, bias=True, seed=7)
x = synop.Tensor.from_list([1.0, -0.5, 0.25, -0.5, 0.75, 1.0], [2, 3])
target = synop.Tensor.from_list([1.0, -1.0, -0.5, 0.5], [2, 2])

with synop.analysis_engine():
    out = Access(layer(x)) * 2.0 + shift
    loss = nn.functional.mse_loss(out, target)
    loss.backward()
```

---

## 다음 단계

- [03. MNIST 손글씨 분류 처음부터 만들기](03-mnist-from-scratch.html)
- [컴파일 타임 타입스테이트 · 가변성 통제 · NaN/Inf 차단](../../concepts/compile-time-typestates-and-numeric-safety.html)
