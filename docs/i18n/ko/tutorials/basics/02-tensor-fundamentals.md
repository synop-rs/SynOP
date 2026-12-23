# 02. 텐서 생성과 기본 연산

딥러닝의 모든 입력·가중치·출력은 **텐서(Tensor)** 로 표현됩니다. 이 문서에서는 Python과 Rust에서 텐서를 만들고, 형상(shape)을 바꾸며, 기본 연산을 수행하는 흐름을 다룹니다.

---

## `Tensor` 분류 체계 (`TensorType`)와 연산 3계층

SynOP에서 밀집(Dense)·희소(CSR/COO/CSC/BSR)·메타(`MetaTensor`)는 모두 **단일 `Tensor` 가족**에 속하며, `TensorType`으로 표현 타입을 구분합니다.

| 표현 타입 (`TensorType`) | 대상 | 용도 |
| :--- | :--- | :--- |
| `Dense` | `synop.Tensor` / `DenseTensor` | 일반 학습·추론의 기본 밀집 텐서 |
| `Sparse(Csr / Coo / Csc / Bsr)` | `tensor.CsrMatrix` 등 | 그래프·희소 행렬·대규모 인접 행렬 |
| `Meta` | `MetaTensor` | 메모리 할당 없이 형상·스트라이드·자료형만 검증 |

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
