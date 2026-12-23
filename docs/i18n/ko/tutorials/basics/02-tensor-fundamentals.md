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

## 다음 단계

- [03. MNIST 손글씨 분류 처음부터 만들기](03-mnist-from-scratch.md)
