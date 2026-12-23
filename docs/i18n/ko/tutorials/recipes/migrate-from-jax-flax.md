# JAX / Flax Linen · NNX 상호 변환하기

JAX/Flax(Linen, NNX) 모델 코드를 PyTorch, HuggingFace, SynOP(Python/Rust)으로 상호 변환하고, 프레임워크마다 다른 **가중치 텐서 레이아웃(`InOut` ↔ `OutIn`, `HWIO` ↔ `OIHW`)**과 **PRNG 키 분리 규칙**까지 함께 맞추는 레시피입니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **Flax Linen vs Flax NNX** | Linen은 순수 함수형(`@nn.compact`, `variables` 딕셔너리 분리) 스타일이고, NNX는 PyTorch와 유사한 객체 지향 상태(`rngs=nnx.Rngs(...)`) 스타일의 차세대 Flax API입니다. |
| **중앙 허브 IR (Hub-and-Spoke)** | 프레임워크 쌍마다 $N^2$개 변환기를 만들지 않고, 모든 방언을 하나의 정규 IR로 모은 뒤 원하는 타깃 방언으로 내보내는 구조입니다. |
| **AST 정밀 재작성(`mode="auto"`)** | `if`/`for` 분기나 동적 KV 캐시처럼 정적 그래프로 표현하기 어려운 Python 코드를 추상 구문 트리(AST) 수준에서 문맥을 유지하며 변환하는 모드입니다. |
| **가중치 레이아웃 전치** | PyTorch `Linear`는 `[out, in]`, Flax `Dense`는 `[in, out]`입니다. 합성곱도 PyTorch `OIHW` vs Flax `HWIO`로 축 순서가 달라 가중치 재매핑이 필수입니다. |
| **PRNG 키 승격(RNG Promotion)** | JAX는 전역 난수 상태가 없으므로, `torch.randn_like` 같은 호출을 `jax.random.split` 기반의 명시적 키 전달로 바꿔 주는 변환입니다. |

---

## 2. SynOP 변환 파이프라인

```text
[HuggingFace config.json 또는 PyTorch / Flax 소스]
        │
        ▼
synop.translate (중앙 허브 IR  또는  AST 재작성기)
        │
        ├──▶ 7개 방언 코드 생성 (jax_flax_nnx, jax_flax_linen, synop_python, synop_rust, pytorch 등)
        ├──▶ receipt.warnings (동적 분기 jax.lax.cond 검토 등 경고 목록)
        └──▶ receipt.weight_remap_script + translate.transpose_2d_f32 (가중치 축 변환)
```

---

## 3. 실전 코드 예제

### HuggingFace `config.json`에서 7개 방언 일괄 생성

```python
import json
from synop import translate

llama_config_json = json.dumps({
    "model_type": "llama",
    "hidden_size": 512,
    "intermediate_size": 1536,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "vocab_size": 32000,
})

woven = translate.weave_all_targets(llama_config_json, is_hf_config=True)
print("생성된 방언:", sorted(woven.keys()))
print(woven["jax_flax_nnx"].code[:400])
```

### PyTorch 코드를 Flax NNX로 변환하고 가중치 전치하기

```python
from synop import translate

pytorch_src = """
import torch
import torch.nn as nn

class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 32)

    def forward(self, x):
        noise = torch.randn_like(x)
        return torch.nn.functional.gelu(self.proj(x + 0.01 * noise))
"""

receipt = translate.transpile_code(pytorch_src, target="jax_flax_nnx", mode="auto")
print("사용된 모드:", receipt.mode)
print("경고 목록:", receipt.warnings)
print(receipt.code)

# PyTorch Linear [out=32, in=64] -> Flax Dense [in=64, out=32] 전치 예시
w_pt = [0.1] * (32 * 64)
w_flax = translate.transpose_2d_f32(w_pt, rows=32, cols=64)
print("전치 완료 원소 수:", len(w_flax))
```

---

## 4. 자주 만나는 함정과 체크리스트

- **데이터 의존 조건문(`if h.sum() > 0:`)**: `jax.jit` 내부에서는 트레이서(Tracer) 값을 Python `bool`로 평가할 수 없습니다. `translate.transpile_code`는 원본 분기를 보존하되 `receipt.warnings`에 `jax.lax.cond` 검토 경고를 남기므로, JIT 컴파일 대상이라면 경고 지점을 직접 `jax.lax.cond`로 치환합니다.
- **GELU 근사 모드 차이**: PyTorch 기본 `gelu`는 정확한 `erf` 기반이고, 일부 Flax/추론 코드는 `tanh` 근사를 씁니다. 수치 동등성 검증 시 오차가 `1e-3` 수준으로 벌어지면 GELU `approximate` 옵션을 먼저 확인합니다.
- **가중치 재매핑 스크립트 누락**: 코드만 변환하고 체크포인트의 `Linear`/`Conv2d` 축을 전치하지 않으면 형상 오류나 무음 정확도 붕괴가 납니다. 반드시 `receipt.weight_remap_script`로 가중치까지 함께 변환합니다.
- **인플레이스 연산**: JAX 배열은 불변(immutable)이므로 `x += y`, `relu_()` 같은 변이는 모두 순수 함수식(`x = x + y`)으로 바뀐 결과를 `receipt.diff`에서 확인합니다.

---

## 관련 문서

- [허브-앤-스포크 IR vs AST 재작성기](../../concepts/hub-and-spoke-ir-vs-ast-rewriter.html)
- [PyTorch 모델을 SynOP · JAX로 변환하기](migrate-from-pytorch.html)
- [Safetensors · GGUF 저장과 불러오기](../basics/07-save-load-safetensors-gguf.html)
