# 그래프 신경망(GNN) 및 스파이킹 신경망(SNN)

비정형 관계 데이터(분자, 소셜 그래프, 지식 그래프)를 다루는 **GNN 계층**과, 이벤트 기반 저전력·시간축 연산을 수행하는 **뉴로모픽 SNN 뉴런·블록**을 `synop.nn`에서 바로 조립하는 레시피입니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **메시지 패싱(Message Passing)** | 그래프의 각 노드가 인접한 이웃 노드들의 특징을 모으고(aggregate) 자신의 상태와 결합(update)해 새 임베딩을 만드는 GNN 기본 연산입니다. |
| **희소 인접 행렬 (`TensorType::Sparse`)** | 노드 수 $N$이 커질수록 $N \times N$ 밀집 행렬은 메모리 폭발을 일으킵니다. SynOP은 `Tensor` 아래 `TensorType::Sparse(CSR/COO/CSC/BSR)` 표현으로 실제 연결된 엣지만 저장합니다. |
| **LIF / PLIF 뉴런** | 생물학적 뉴런을 모사한 Leaky Integrate-and-Fire 모델입니다. 막전위(membrane potential) $V_t$가 임계값 $\theta$를 넘으면 스파이크(1)를 발화하고 전위를 리셋합니다. PLIF는 감쇠 계수 $\beta$를 학습합니다. |
| **대리 기울기(Surrogate Gradient)** | 스파이크 발화 함수(계단 함수)는 미분이 0 또는 발산하므로, 역전파 때만 `fast_sigmoid` 같은 매끄러운 근사 도함수로 바꿔 학습하는 기법입니다. |
| **e-prop / STDP** | 시간 역전파(BPTT) 없이도 국소적 시냅스 흔적(eligibility trace)이나 스파이크 발화 시점 차이(STDP)로 온라인 학습을 수행하는 생물학적 학습 규칙입니다. |

---

## 2. SynOP 제공 계층 한눈에 보기 (`synop.nn`)

| 도메인 | 클래스 | 역할 |
| :--- | :--- | :--- |
| **GNN 데이터** | `nn.GraphBatch` | 여러 그래프의 노드 특징, 엣지 인덱스, 그래프 소속 인덱스를 하나의 배치로 묶음 |
| **GNN 합성곱** | `nn.GcnConv`, `nn.GatV2Conv`, `nn.GraphSageConv`, `nn.GinConv` | 스펙트럴·어텐션·샘플링·동형(isomorphism) 기반 메시지 패싱 계층 |
| **GNN + Transformer** | `nn.GraphTransformerGpsBlock` | 국소 메시지 패싱과 전역 자기 어텐션을 결합한 GPS 블록 |
| **SNN 뉴런** | `nn.PlifNeuron` | 학습 가능한 감쇠 계수 $\beta$와 `soft`/`hard` 리셋을 지원하는 스파이킹 뉴런 |
| **SNN 가속·학습** | `nn.BitPackedSpikeLinear`, `nn.SpikformerBlock`, `nn.EpropLinear`, `nn.StdpSynapse` | 1비트 패킹 스파이크 선형층, 스파이킹 트랜스포머, 온라인 국소 학습 |

---

## 3. 실전 코드 예제

### SNN `PlifNeuron` 다중 타임스텝 시뮬레이션

```python
import synop
from synop import nn

# 1. 학습 가능한 감쇠(init_beta=0.8), 임계값 1.0, fast_sigmoid 대리 기울기 설정
neuron = nn.PlifNeuron(
    4,
    init_beta=0.8,
    threshold=1.0,
    surrogate="fast_sigmoid",
    reset_mode="soft",
)

# 2. 초기 막전위는 0으로 시작합니다.
v_state = synop.Tensor.zeros([1, 4])

# 3. 3개 타임스텝 동안 입력 전류를 흘려 스파이크와 막전위 변화를 관찰합니다.
inputs = [
    [1.5, 0.2, 2.0, 0.0],
    [0.4, 0.9, 0.3, 1.2],
    [0.8, 0.5, 0.9, 0.6],
]

for step_idx, cur in enumerate(inputs):
    x_step = synop.Tensor.from_list(cur, [1, 4])
    spikes, v_state, _ = neuron.step(x_step, v_state)
    print(f"t={step_idx} | spikes={spikes.tolist()} | v_next={v_state.tolist()}")
```

### GNN + 희소 텐서 조합 설계 포인트

1. **그래프 구성**: 노드 수와 엣지 인덱스를 `nn.GraphBatch`로 묶습니다.
2. **국소 + 전역 결합**: 이웃 정보만으로 장거리 의존성이 부족할 때는 `nn.GatV2Conv` 뒤에 `nn.GraphTransformerGpsBlock`을 붙여 전역 어텐션을 보강합니다.
3. **희소 행렬 활용**: 대규모 그래프 인접 행렬은 `TensorType::Sparse(CSR)` 표현을 사용해 밀집 행렬 대비 메모리 사용량을 줄입니다.

---

## 4. 자주 만나는 함정과 체크리스트

- **SNN 발화율 붕괴(Dead / Saturated Neurons)**: 임계값(`threshold`)이 너무 높으면 모든 타임스텝에서 스파이크가 0이 되어 기울기가 사라지고, 너무 낮으면 매 스텝 발화해 정보량이 없어집니다. 타임스텝 평균 발화율이 `10% ~ 30%` 범위에 머무는지 점검합니다.
- **리셋 모드 선택**: `reset_mode="soft"`(막전위에서 $\theta$만 차감)는 입력 강도 정보를 보존해 연속 신호에 유리하고, `"hard"`(0으로 초기화)는 엄격한 불응기 모델링에 적합합니다.
- **GNN 오버-스무딩(Over-Smoothing)**: `GcnConv`를 너무 깊게 쌓으면 모든 노드 표현이 비슷해집니다. 2~4층 수준에서 잔차 연결이나 `GraphTransformerGpsBlock`을 섞는 편이 안정적입니다.
- **배치 경계 누수**: 여러 그래프를 `GraphBatch`로 합칠 때 엣지 인덱스가 노드 오프셋만큼 정확히 이동했는지 확인해야 서로 다른 그래프 사이에 가짜 엣지가 생기지 않습니다.

---

## 관련 문서

- [텐서 기초와 TensorType 분류 체계](../basics/02-tensor-fundamentals.html)
- [멀티모달 및 도메인 특화 아키텍처](../../concepts/multimodal-and-domain-architectures.html)
- [단백질 3D 구조 예측(IPA · FAPE) 레시피](protein-3d-ipa-and-fape.html)
