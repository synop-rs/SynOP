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

1. **모델 구성**: `nn.Sequential`로 `784 → 64(ReLU) → 10` 2층 MLP를 구성합니다. 각 파라미터는 안정적 `ParamId`에 자동 바인딩됩니다.
2. **엔진 정책 설정**: `with synop.analysis_engine(clip_max_norm=5.0, non_finite="reject"):` 안에서 Rust `AnalysisEngine`이 기울기 클리핑·누적·`NaN`/`Inf` 차단을 일관되게 통제합니다.
3. **순전파 · 역전파 · 갱신**: `logits = model(xb)` → `loss = nn.functional.cross_entropy(logits, yb)` → `loss.backward()` → `optimizer.step()`.
4. **평가**: `model.eval()` + `with synop.no_grad():`로 `Tape` 없이 순전파만 실행합니다.
5. **저장·복원**: `io.save_safetensors(path, model.state_dict())`로 피클 없이 안전하게 저장하고 다시 읽습니다.

:::tabs group=lang
@tab [py] Python
```python
import synop
from synop import nn, optim

model = nn.Sequential(
    nn.Linear(784, 64, bias=True, seed=7),
    nn.ReLU(),
    nn.Linear(64, 10, bias=True, seed=13),
)
optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)

with synop.analysis_engine(clip_max_norm=5.0, non_finite="reject") as eng:
    optimizer.zero_grad()
    logits = model(x_batch)
    loss = nn.functional.cross_entropy(logits, y_u32_batch)
    loss.backward()
    optimizer.step()
```

@tab [rs] Rust
```rust
let mut model = BoundModule::new(
    Sequential::new(vec![])
        .push(Linear::new_with_bias(&ctx, 784, 64, &mut rng1)?)
        .push(Activation::relu())
        .push(Linear::new_with_bias(&ctx, 64, 10, &mut rng2)?),
);
let mut opt = AdamW::new(Arc::clone(&ctx), &model.param_refs(), AdamWConfig { lr: 0.01, weight_decay: 0.0, ..Default::default() })?;
let mut engine = AnalysisEngine::with_policy(Arc::clone(&ctx), GradPolicy::default().with_clip_l2(5.0)?);

let (loss, outcome) = model.train_step(&mut engine, &mut opt, &xb, |tape, logits| {
    tape.cross_entropy_loss(logits, &yb)
})?;
```
:::

---

## 다음 단계

- [04. 자동미분과 학습 루프](04-autograd-and-training-loop.md)
