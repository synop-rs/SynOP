# 08. 추론 실행과 평가 기초

학습이 끝난 모델은 `autograd.Tape`를 만들지 않고 순전파(`forward`)만 호출해 메모리와 시간을 절약합니다.

---

## 추론 및 지연시간 측정

```python
import time
from synop import compute, nn
import synop

fc1 = nn.Linear(784, 64, bias=True, seed=7)
fc2 = nn.Linear(64, 10, bias=True, seed=13)

x = synop.Tensor.ones([32, 784])

# 워밍업
_ = fc2.forward(compute.activation(fc1.forward(x), "relu"))

t0 = time.perf_counter()
for _ in range(50):
    h = compute.activation(fc1.forward(x), "relu")
    logits = fc2.forward(h)
elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

print(f"logits shape={logits.shape}, avg latency={elapsed_ms:.3f} ms/batch")
```

---

## 양자화 추론 맛보기

선형 계층의 가중치를 블록 양자화(예: `gguf_q8_0`)로 변환해 메모리 사용량을 줄일 수 있습니다.

```python
import synop
from synop import nn

lin = nn.Linear(32, 8, bias=False, seed=11)
lin_q8 = lin.quantize_block(synop.QuantScheme.from_name("gguf_q8_0"))

x = synop.Tensor.ones([2, 32])
print("FP32:", lin.forward(x).shape, "Q8_0:", lin_q8.forward(x).shape)
```

---

## 다음 단계

- 언어별·플랫폼별 통합서(`python`, `rust`, `unity`, `typescript-node`, `cpp`, `java`) 및 도메인 쿡북 전체 계획은 [한국어 문서 로드맵](../../roadmap.html)에서 확인할 수 있습니다.
