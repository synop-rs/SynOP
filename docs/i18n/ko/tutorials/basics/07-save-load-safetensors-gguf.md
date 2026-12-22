# 07. Safetensors와 GGUF 저장·복원

SynOP은 임의 코드 실행 위험이 있는 Python `pickle`을 사용하지 않습니다.
학습 체크포인트와 배포 모델은 **Safetensors** 와 **GGUF** 로 저장하고 읽습니다.

---

## Safetensors 저장 및 불러오기

```python
from pathlib import Path
from synop import io, nn

layer = nn.Linear(16, 8, bias=True, seed=42)
path = Path("demo_model.safetensors")

io.save_safetensors(
    str(path),
    {
        "layer.weight": layer.weight,
        "layer.bias": layer.bias,
    },
)

loaded = io.load_safetensors(str(path))
print("복원된 키:", sorted(loaded.keys()))
print("가중치 형상:", loaded["layer.weight"].shape)

path.unlink(missing_ok=True)
```

---

## GGUF 포맷 활용

양자화된 LLM 가중치나 메타데이터를 함께 배포할 때는 `io.GgufWriter` / `io.GgufFile`을 사용합니다.

- 메모리 매핑(`MmapFile`)으로 큰 모델 파일도 불필요한 복사 없이 바로 열 수 있습니다.
- `io.ggml_tensor_byte_len`과 `io.ggml_type_to_storage_format`으로 포맷별 정확한 바이트 크기를 사전에 점검할 수 있습니다.

---

## 재현성을 위한 시드 관리

데이터 셔플·가중치 초기화·드롭아웃을 도메인별로 분리된 `PhiloxRng` 시드(`RngDomain.DATA_SHUFFLE`, `RngDomain.WEIGHT_INIT`, `RngDomain.DROPOUT`)로 관리하면 체크포인트 재개 후에도 동일한 난수 흐름을 유지할 수 있습니다.

---

## 다음 단계

- [08. 추론 실행과 평가 기초](08-first-inference-and-eval.md)
