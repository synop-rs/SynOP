# 02. 텐서 생성과 기본 연산

딥러닝의 모든 입력·가중치·출력은 **텐서(Tensor)** 로 표현됩니다. 이 문서에서는 Python과 Rust에서 텐서를 만들고, 형상(shape)을 바꾸며, 기본 연산을 수행하는 흐름을 다룹니다.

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
print(labels.shape, labels.dtype())
```

---

## 다음 단계

- [03. MNIST 손글씨 분류 처음부터 만들기](03-mnist-from-scratch.md)
