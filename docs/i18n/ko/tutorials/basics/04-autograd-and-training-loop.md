# 04. 자동미분과 학습 루프 (`GradEngine`)

SynOP은 내부 `Tape`와 `VerifiedGrads`를 **1급 `GradEngine` 추상화**로 통합했습니다. 평소에는 PyTorch처럼 간결하게 작성하고, 그래디언트 누적·훅·`NaN` 차단 정책·파라미터 동결이 필요할 때도 모델 코드를 뜯어고치지 않고 `GradEngine` 레벨에서 직접 통제할 수 있습니다.

---

## 기본 학습 루프 구성 요소

| 구성 요소 | 역할 |
| :--- | :--- |
| `synop.grad_engine(...)` / `GradEngine` | 역전파 `Tape`, 마이크로 배치 누적(`accum_steps`), 훅, `VerifiedGrads` 클리핑·비유한 차단을 통합 제어 |
| `nn.Module` · `nn.Sequential` · `Parameter` | 모든 학습 파라미터에 안정적 `ParamId` 부여 (`freeze()` / `unfreeze()` 지원) |
| `optim.AdamW` · `optim.Sgd` · `optim.Lion` | `GradEngine`의 검증을 통과한 기울기만 파라미터에 제자리 반영 |
| `optim.CosineWarmupScheduler` | 워밍업 후 코사인 곡선으로 학습률 감소 |

---

## Python 예제 (MSE 회귀 + 엔진 정책 제어)

```python
import synop
from synop import nn, optim

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])

layer = nn.Linear(3, 2, bias=True, seed=123)
optimizer = optim.AdamW(layer.parameters(), lr=0.05, weight_decay=0.0)
scheduler = optim.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

with synop.grad_engine(clip_max_norm=10.0, accum_steps=1, non_finite="reject") as eng:
    for step in range(8):
        optimizer.set_lr(scheduler.lr_at(step))
        optimizer.zero_grad()
        pred = layer(x)
        loss = nn.functional.mse_loss(pred, target)
        loss.backward()
        outcome = optimizer.step()
        print(f"step={step} loss={loss.item():.4f} status={outcome['status']}")
```

### 엔진 레벨 통제 (훅 · 동결 · 누적)

- **파라미터별 훅**: `eng.register_grad_hook(layer.weight_param, fn)`으로 역전파 직후·`VerifiedGrads` 검증 직전에 기울기를 검사하거나 변형합니다.
- **파라미터 동결**: `layer.weight_param.freeze()`를 호출하면 해당 `ParamId`의 가중치가 갱신되지 않습니다.
- **비유한 값 정책**: `non_finite="reject"`는 `NaN`/`Inf` 발생 시 가중치를 건드리지 않고 스텝을 건너뛰며(`skipped_non_finite` 증가), `non_finite="strict"`는 즉시 예외를 발생시킵니다.

---

## Rust의 `BoundModule` + `GradEngine` + `VerifiedGrads`

Rust 코어에서도 `BoundModule<Sequential>`이 모든 파라미터에 `ParamId`를 자동 바인딩하고, `GradEngine`이 내부적으로 `VerifiedGrads::clip_and_verify`와 `optimizer.step_verified`를 단일 패스로 실행합니다.

```rust
let mut model = BoundModule::new(
    Sequential::new(vec![])
        .push(Linear::new_with_bias(&ctx, 3, 2, &mut rng)?),
);
let mut opt = AdamW::new(Arc::clone(&ctx), &model.param_refs(), AdamWConfig { lr: 0.05, weight_decay: 0.0, ..Default::default() })?;
let mut engine = GradEngine::with_policy(
    Arc::clone(&ctx),
    GradPolicy::default().with_clip_l2(10.0)?.with_accum_steps(2)?,
);

let (loss, outcome) = model.train_step(&mut engine, &mut opt, &x, |tape, pred| {
    tape.mse_loss(pred, &target)
})?;
```

---

## 다음 단계

- [05. NaN · Inf 안전성 실습](05-nan-inf-safety-lab.md)
