# 03. MNIST 손글씨 분류 처음부터 만들기

가장 기본적인 2층 다층 퍼셉트론(MLP)으로 `28×28`(784차원) 손글씨 숫자 이미지를 10개 클래스로 분류합니다.
이 튜토리얼의 전체 실행 파일은 리포지토리에 포함되어 있습니다.

- Python 스크립트: `examples/python/01_mnist_basics.py`
- Jupyter 노트북: `examples/python/01_mnist_basics.ipynb`
- Rust 실행 예제: `examples/mnist_train.rs`

> 로컬에 MNIST IDX 파일(`data/MNIST/raw/train-images-idx3-ubyte` 등)이 있으면 자동으로 실제 데이터를 읽고, 없으면 동일한 `28×28` 크기의 합성 숫자 패턴으로 대체해 오프라인 환경에서도 끝까지 실행됩니다.

---

## 바로 실행해 보기

:::tabs group=lang
@tab [py] Python
```bash
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/01_mnist_basics.py
```

@tab [rs] Rust
```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop --example mnist_train
```
:::

실행 결과(Python·Rust 동일 시드 기준, 6 epoch):

```text
[epoch 1/6] loss=0.8823 eval_acc=100.0% lr=0.00988
[epoch 2/6] loss=0.0002 eval_acc=100.0% lr=0.00864
[epoch 3/6] loss=0.0000 eval_acc=100.0% lr=0.00639
[epoch 4/6] loss=0.0000 eval_acc=100.0% lr=0.00387
[epoch 5/6] loss=0.0000 eval_acc=100.0% lr=0.00186
[epoch 6/6] loss=0.0000 eval_acc=100.0% lr=0.00101
```

*(위 `100.0%`는 오프라인 `synthetic-28x28` 데이터 기준입니다. 실제 MNIST IDX 파일을 `data/MNIST/raw/`에 두면 실제 손글씨 정확도가 출력됩니다.)*

---

## 핵심 코드 흐름

1. **모델 초기화**: `Philox` 결정론적 시드로 `784 → 64 → 10` 선형 계층을 생성합니다.
2. **순전파 + 손실**: `autograd.Tape()` 위에서 `fc1 → ReLU → fc2 → cross_entropy_loss`를 기록합니다.
3. **역전파 + 클리핑 + 갱신**: 기울기를 구하고 노름 클리핑 후 `AdamW`로 가중치를 업데이트합니다.
4. **평가**: `Tape` 없이 `fc1.forward → compute.activation(..., "relu") → fc2.forward`만 실행합니다.
5. **저장·복원**: `io.save_safetensors`로 피클 없이 안전하게 저장하고 다시 읽습니다.

```python
import synop
from synop import autograd, nn

fc1 = nn.Linear(784, 64, bias=True, seed=7)
fc2 = nn.Linear(64, 10, bias=True, seed=13)
w1, b1, w2, b2 = fc1.weight, fc1.bias, fc2.weight, fc2.bias
optimizer = autograd.AdamW([w1, b1, w2, b2], lr=0.01, weight_decay=0.0)

tape = autograd.Tape()
tx = tape.leaf(x_batch, requires_grad=False)
h, leaves1 = fc1.forward_train(tape, tx)
logits, leaves2 = fc2.forward_train(tape, tape.relu(h))
loss, loss_id = tape.cross_entropy_loss(logits, y_u32_batch)
grads = tape.backward_from_loss(loss_id)

raw_grads = [grads.get(leaves1[0]), grads.get(leaves1[1]), grads.get(leaves2[0]), grads.get(leaves2[1])]
_, clipped = autograd.clip_grad_norm(raw_grads, max_norm=5.0)
w1, b1, w2, b2 = optimizer.step([w1, b1, w2, b2], clipped)
```

---

## 다음 단계

- [04. 자동미분과 학습 루프](04-autograd-and-training-loop.md)
