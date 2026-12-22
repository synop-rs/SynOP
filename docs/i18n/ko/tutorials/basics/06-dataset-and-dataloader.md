# 06. 데이터셋과 미니배치 파이프라인

학습 데이터를 안정적으로 섞고 미니배치로 나누는 과정은 재현성과 속도에 직접 영향을 줍니다.
SynOP은 결정론적 `Philox` 시드 기반 인덱스 생성기와 병렬 배치 유틸리티를 `synop.io`에 제공합니다.

---

## 결정론적 셔플과 배치 구성

```python
from synop import io

num_samples = 25
batch_size = 8

# 같은 시드를 주면 어떤 OS/머신에서도 동일한 순서가 나옵니다.
indices = io.build_sample_indices(num_samples, shuffle=True, seed=42)
batches = [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]
print("배치 수:", len(batches), "첫 배치:", batches[0])

# 병렬 배치 인덱스 분할
parallel_ids = io.parallel_batch_indices(num_samples, batch_size=batch_size, seed=42)
print("병렬 배치:", parallel_ids)
```

---

## `TensorDataset`과 `DataLoader` (신경망 계층)

이미 텐서로 올라온 데이터라면 `nn.TensorDataset`과 `nn.DataLoader`로 바로 순회할 수 있습니다.

```python
import synop
from synop import nn

x = synop.Tensor.ones([16, 4])
y = synop.Tensor.zeros([16, 1])
dataset = nn.TensorDataset(x, y)
loader = nn.DataLoader(dataset, batch_size=4, shuffle=True, seed=7)
print("총 배치 수:", loader.num_batches())
```

---

## 다음 단계

- [07. Safetensors와 GGUF 저장·복원](07-save-load-safetensors-gguf.md)
