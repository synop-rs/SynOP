# Python 통합 가이드

SynOP Python 패키지는 `python/synop/` 아래에 모듈별로 구성되어 있으며, 네이티브 Rust 코어를 `PyO3`로 직접 호출합니다.

---

## 설치 (`uv` 권장)

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv --features python
```

*(이미 `uv`로 관리 중인 `.venv`에 `pip install`을 섞지 마십시오.)*

---

## 권장 import 관례

PyTorch 사용자에게 익숙하고 읽기 쉬운 형태를 그대로 사용합니다.

```python
import synop
from synop import autograd, compute, dist, dtype, framework, inspect, io, nn, serve, translate
```

`import synop.nn as snn`이나 `from synop import translate as st` 같은 불필요한 축약 별칭 대신 모듈 이름을 그대로 쓰는 것을 권장합니다.

---

## 자주 쓰는 진입점

| 목적 | 모듈 / API |
| :--- | :--- |
| 텐서 생성 · 기본 연산 | `synop.Tensor`, `compute.activation`, `compute.sdpa` |
| 신경망 계층 · 학습 | `nn.Linear`, `autograd.Tape`, `autograd.AdamW` |
| 저장 · 불러오기 (무피클) | `io.save_safetensors`, `io.load_safetensors`, `io.GgufFile` |
| 서빙 · KV 압축 | `serve.PagedKvPool`, `dtype.turboquant_mse_roundtrip` |
| 학습 이상 감지 | `inspect.JacobianLens`, `inspect.NormChecker`, `framework.DiagnosticsCallback` |
| PyTorch/JAX 변환 | `translate.transpile_code`, `translate.rewrite_source` |

---

## Jupyter 노트북 연동

`examples/python/01_mnist_basics.ipynb`를 열어 셀을 순서대로 실행하면 데이터 준비 → 학습 → 평가 → `Safetensors` 저장까지 한 번에 따라갈 수 있습니다.

---

## PyTorch와 병행 사용하기

- 기존 PyTorch 모델 코드의 변환 및 수치 비교는 `translate.transpile_code(..., verify_live_torch=True)`로 수행합니다.
- 학습 서버에 GPU 작업이 돌고 있을 때 CPU 단위 테스트를 실행하려면 명령 앞에 `CUDA_VISIBLE_DEVICES=`를 붙입니다.
