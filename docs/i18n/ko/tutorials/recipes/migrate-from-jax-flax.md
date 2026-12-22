# JAX / Flax Linen · NNX 상호 변환하기

JAX/Flax Linen 및 NNX 모델 코드를 PyTorch, HuggingFace, SynOP으로 변환하고 가중치 레이아웃(`InOut` ↔ `OutIn`, `HWIO` ↔ `OIHW`)을 재매핑하는 흐름입니다.

---

## HuggingFace `config.json`에서 7개 방언 일괄 생성

```python
from synop import translate

woven = translate.weave_all_targets(llama_config_json, is_hf_config=True)
print("생성 타깃:", sorted(woven.keys()))
print(woven["jax_flax_nnx"].code)
```

---

## 동적 제어 흐름의 RNG 승격

JAX 코드에는 상태 없는(stateless) PRNG 키 분리가 필수입니다. `translate.transpile_code(..., mode="auto")`는 `torch.randn_like` 같은 상태 기반 난수 호출을 `jax.random.split` 기반 순수 함수 코드로 자동 변환합니다.

- 데이터 의존 조건문(`if h.sum() > 0:`)은 원본을 유지하면서 `receipt.warnings`에 `jax.lax.cond` 검토 경고를 남깁니다.
- 가중치 행렬 전치가 필요할 때는 `translate.transpose_2d_f32` 및 `receipt.weight_remap_script`를 그대로 실행합니다.
