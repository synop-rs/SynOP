# PyTorch 모델을 SynOP · JAX로 변환하기

`synop.translate` 중앙 허브는 PyTorch 모델 코드를 정규 IR로 파싱하거나, 동적 제어 흐름(`if`/`for`/`KV-cache`)이 있는 코드를 **AST 수준에서 정밀 재작성**합니다.

---

## 코드 변환 및 가중치 재매핑 스크립트 생성

```python
from synop import translate

receipt = translate.transpile_code(
    pytorch_source,
    target="synop_python",   # 또는 "jax_flax_nnx", "jax_flax_linen", "synop_rust" 등
    mode="auto",
)
print("mode:", receipt.mode)
print(receipt.code)
print(receipt.warnings)
```

---

## 변환 후 꼭 확인할 항목

1. **인플레이스 연산 제거**: `relu_()`, `+=` 같은 인플레이스 변이가 순수 함수 형태로 치환됐는지 `receipt.diff`로 확인합니다.
2. **GELU 근사 일치**: PyTorch의 정확한 `erf` 기반 GELU와 JAX/SynOP의 `tanh` 근사 차이를 줄이도록 `approximate="tanh"`가 들어갔는지 확인합니다.
3. **수치 동등성 검사**: `certify_hub=True` 및 `verify_live_torch=True`로 실제 출력 오차(`worst_max_abs_err`)를 확인합니다.
