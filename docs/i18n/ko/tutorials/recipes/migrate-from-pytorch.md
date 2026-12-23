# PyTorch 모델을 SynOP · JAX로 변환하기

기존 PyTorch 모델(`nn.Module`)을 **SynOP(Python/Rust)**이나 **JAX/Flax**로 이식할 때, `synop.translate` 중앙 허브를 이용해 코드 변환·가중치 재매핑·수치 동등성 검증까지 한 번에 끝내는 레시피입니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **정규 IR 변환 vs AST 재작성** | 정형화된 모델 정의(예: 표준 Transformer, HF `config.json`)는 중앙 허브 IR을 거쳐 7개 방언으로 깔끔히 생성되고, 동적 제어 흐름(`if`/`for`/KV-cache)이 섞인 코드는 AST 재작성기가 구문을 보존하며 치환합니다. |
| **변환 영수증 (`receipt`)** | 변환된 소스 코드(`receipt.code`)뿐 아니라 변경 diff(`receipt.diff`), 수동 검토 경고(`receipt.warnings`), 가중치 재매핑 스크립트(`receipt.weight_remap_script`)를 함께 돌려주는 결과 객체입니다. |
| **수치 동등성 검증 (`verify_live_torch`)** | 변환된 코드가 문법만 맞는 게 아니라, 실제 PyTorch 모델과 같은 입력을 넣었을 때 출력 오차(`worst_max_abs_err`)가 허용 범위 안인지 검증하는 절차입니다. |
| **인플레이스(In-place) 변이** | `x.relu_()`, `x += y`처럼 기존 버퍼를 직접 덮어쓰는 연산입니다. 순수 함수형 엔진(SynOP/JAX)에서는 역전파 안전성과 불변성을 위해 비파괴 연산으로 치환해야 합니다. |

---

## 2. PyTorch → SynOP 핵심 API 대응표

| PyTorch | SynOP (Python) | 비고 |
| :--- | :--- | :--- |
| `import torch.nn as nn` | `from synop import nn` | `nn.Module`, `nn.Linear`, `nn.functional` 동일 패턴 |
| `torch.optim.AdamW(model.parameters(), lr=...)` | `optim.AdamW(model.parameters(), lr=...)` | `SpaceSpec` 기하 제약(`SO3`, `Stiefel` 등) 결합 가능 |
| `loss.backward()` | `loss.backward()` (`analysis.AnalysisEngine` 연동) | 역전파뿐 아니라 적분·ODE·이계도함수까지 동일 엔진 |
| `torch.no_grad()` | `model.eval()` / 추론 모드 | `NaN`/`Inf` 입력은 경계에서 즉시 차단 |
| `torch.save` (pickle) | `io.save_safetensors` | pickle 역직렬화 보안 취약점 원천 제거 |

---

## 3. 실전 코드 예제

### PyTorch 소스 코드를 SynOP Python / Rust / Flax로 변환하기

```python
from synop import translate

pytorch_source = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleMLP(nn.Module):
    def __init__(self, d_in=64, d_hid=128, d_out=10):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)

    def forward(self, x):
        h = F.gelu(self.fc1(x))
        return self.fc2(h)
"""

# 1. 타깃 방언을 지정해 자동 모드(IR 또는 AST)로 변환합니다.
receipt = translate.transpile_code(
    pytorch_source,
    target="synop_python",   # "synop_rust", "jax_flax_nnx", "jax_flax_linen" 등 가능
    mode="auto",
)

print("mode:", receipt.mode)
print("warnings:", receipt.warnings)
print(receipt.code)
```

### 변환 뒤 SynOP 학습 루프에서 바로 실행하기

```python
import synop
from synop import nn, optim

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 128, bias=True, seed=7)
        self.fc2 = nn.Linear(128, 10, bias=True, seed=13)

    def forward(self, x):
        return self.fc2(nn.functional.relu(self.fc1(x)))

model = SimpleMLP()
opt = optim.AdamW(model.parameters(), lr=1e-2)
x = synop.Tensor.from_list([0.1] * (4 * 64), [4, 64])
target = [0, 1, 2, 3]

opt.zero_grad()
loss = nn.functional.cross_entropy(model(x), target)
loss.backward()
opt.step()
print("step loss:", loss.item())
```

---

## 4. 자주 만나는 함정과 체크리스트

1. **인플레이스 연산 잔존 여부**: `relu_()`, `add_()`, `+=`가 순수 함수 형태로 치환됐는지 `receipt.diff`에서 확인합니다.
2. **GELU 근사 일치**: PyTorch의 `erf` 기반 GELU와 타깃의 `tanh` 근사가 섞이면 미세 오차가 누적됩니다. 필요 시 `approximate="tanh"` 옵션을 양쪽에 동일하게 맞춥니다.
3. **수치 동등성 검사**: 실제 가중치를 옮긴 뒤 `certify_hub=True` 및 `verify_live_torch=True`로 `worst_max_abs_err`가 허용치 이내인지 확인합니다.
4. **체크포인트 포맷 전환**: PyTorch `.pt`/`.pth`(pickle) 파일은 직접 읽지 말고 `safetensors`로 한 번 내보낸 뒤 `synop.io`로 불러옵니다.

---

## 관련 문서

- [허브-앤-스포크 IR vs AST 재작성기](../../concepts/hub-and-spoke-ir-vs-ast-rewriter.html)
- [JAX / Flax Linen · NNX 상호 변환하기](migrate-from-jax-flax.html)
- [MNIST 처음부터 학습하기](../basics/03-mnist-from-scratch.html)
- [자동미분과 AnalysisEngine 학습 루프](../basics/04-autograd-and-training-loop.html)
