# 04. 자동미분과 학습 루프

SynOP은 순전파 연산을 `Tape`에 기록하고, 역전파 시점에 기록된 그래프를 거꾸로 훑어 기울기를 계산합니다.

---

## 기본 학습 루프 구성 요소

| 구성 요소 | 역할 |
| :--- | :--- |
| `autograd.Tape` | 순전파 연산 기록 및 역전파(`backward_from_loss`) 실행 |
| `autograd.clip_grad_norm` | 기울기 폭발을 막기 위해 전역 L2 노름 제한 |
| `autograd.AdamW` | 분리 가중치 감쇠가 적용된 옵티마이저 |
| `autograd.CosineWarmupScheduler` | 워밍업 후 코사인 곡선으로 학습률 감소 |

---

## Python 예제 (MSE 회귀)

```python
import synop
from synop import autograd, nn

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])

layer = nn.Linear(3, 2, bias=True, seed=123)
w, b = layer.weight, layer.bias
optimizer = autograd.AdamW([w, b], lr=0.05, weight_decay=0.0)
scheduler = autograd.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

for step in range(8):
    optimizer.set_lr(scheduler.lr_at(step))
    layer.set_weight(w)
    layer.set_bias(b)

    tape = autograd.Tape()
    tx = tape.leaf(x, requires_grad=False)
    ty, leaves = layer.forward_train(tape, tx)
    loss, loss_id = tape.mse_loss(ty, target)

    grads = tape.backward_from_loss(loss_id)
    _, clipped = autograd.clip_grad_norm([grads.get(leaves[0]), grads.get(leaves[1])], max_norm=10.0)
    w, b = optimizer.step([w, b], clipped)
    print(f"step={step} loss={loss:.4f}")
```

---

## Rust의 `VerifiedGrads`와 `step_verified`

Rust 코어에서는 `VerifiedGrads::clip_and_verify`가 기울기를 **단 한 번** 훑으면서 유한성(NaN/Inf 없음) 확인과 노름 클리핑을 동시에 끝낸 토큰을 발급합니다. `optimizer.step_verified`는 이 토큰을 소비하므로 **중복 검증 스캔 없이** 안전하게 가중치를 갱신합니다.

```rust
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm)?;
optimizer.step_verified(&mut [&mut w, &mut b], verified)?;
```

---

## 다음 단계

- [05. NaN · Inf 안전성 실습](05-nan-inf-safety-lab.md)
