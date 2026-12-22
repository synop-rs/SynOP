# 01. 설치와 환경 점검

SynOP은 외부 C 라이브러리 SDK 없이 순수 Rust 코어를 기반으로 Python·Rust·TypeScript·C++·C#/Unity·Java에서 실행됩니다. 이 문서에서는 가장 먼저 실행 환경을 만들고 정상 동작을 확인하는 방법을 안내합니다.

---

## Python 환경 설치 (`uv` 권장)

Python 환경은 `pip` 대신 `uv`로 격리 생성하고, `maturin`으로 네이티브 확장을 빌드해 설치합니다.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python maturin
CUDA_VISIBLE_DEVICES= .venv/bin/maturin develop --uv --features python
```

설치가 끝났다면 버전과 감지된 백엔드를 출력합니다.

```python
import synop

print("버전:", synop.version())
print("백엔드:", synop.target_backends())
```

---

## Rust 환경 확인

Rust 프로젝트에서는 Cargo만으로 바로 빌드하고 테스트할 수 있습니다.

```bash
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal --lib
CUDA_VISIBLE_DEVICES= cargo run -p synop --example mnist_train
```

---

## GPU를 쓰지 않을 때

다른 학습 작업이 GPU를 사용 중이라면 테스트·예제 명령 앞에 `CUDA_VISIBLE_DEVICES=`를 붙여 CPU 경로로 안전하게 실행합니다.

---

## 다음 단계

- [02. 텐서 생성과 기본 연산](02-tensor-fundamentals.md)
