# 그래프 신경망(GNN) 및 스파이킹 신경망(SNN)

`synop.nn`은 비정형 그래프 데이터용 GNN 계층과 뉴로모픽 스파이킹 신경망(SNN) 뉴런·블록을 모두 제공합니다.

---

## SNN `PlifNeuron` 스텝 실행

```python
import synop
from synop import nn

neuron = nn.PlifNeuron(4, init_beta=0.8, threshold=1.0, surrogate="fast_sigmoid", reset_mode="soft")
x_step = synop.Tensor.from_list([1.5, 0.2, 2.0, 0.0], [1, 4])
v_prev = synop.Tensor.zeros([1, 4])

spikes, v_next, _ = neuron.step(x_step, v_prev)
print("spikes:", spikes.tolist(), "v_next shape:", v_next.shape)
```

---

## GNN 주요 계층 (`synop.nn`)

- `nn.GraphBatch` — 노드·엣지·배치 인덱스 표현
- `nn.GcnConv`, `nn.GatV2Conv`, `nn.GraphSageConv`, `nn.GinConv`
- `nn.GraphTransformerGpsBlock` — 전역 어텐션과 메시지 패싱 결합
- `nn.BitPackedSpikeLinear`, `nn.SpikformerBlock`, `nn.EpropLinear`, `nn.StdpSynapse` — SNN 학습·추론
