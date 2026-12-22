# LoRA와 다중 어댑터 합성

:::tldr
- **해결하는 문제** | 고객사·태스크마다 거대한 기본(base) 모델 가중치를 통째로 복제해 서빙하면 GPU 메모리가 순식간에 고갈됩니다.
- **동작 경로** | 단일 기본 가중치 공유 + 저랭크(`r`) 어댑터 행렬 `(A, B)` + `SgmvSegmentEntry` / `SgmvBatchDescriptor` / `MultiLoraBatchDispatcher`
- **핵심 이점** | 한 배치 안에 서로 다른 어댑터를 요청하는 여러 테넌트 요청을 묶어 처리하면서 기본 모델 가중치는 한 번만 적재합니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **저랭크 적응 (LoRA, Low-Rank Adaptation)**: 기존 가중치 행렬 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$을 동결하고, 훨씬 작은 두 행렬 $B \in \mathbb{R}^{d_{\text{out}} \times r}$과 $A \in \mathbb{R}^{r \times d_{\text{in}}}$($r \ll \min(d_{\text{out}}, d_{\text{in}})$)의 곱 $\Delta W = \frac{\alpha}{r} B A$만 학습하는 기법입니다.
- **랭크(`r`)와 스케일(`alpha`)**: `r`이 클수록 표현력은 늘지만 어댑터 메모리와 연산량이 커집니다. `alpha / r`은 어댑터 기여도의 배율을 조절합니다.
- **어댑터 병합(Merge) vs 동적 분리(Multi-LoRA)**: 단일 서비스라면 $W' = W + \Delta W$로 미리 병합해 추론 오버헤드를 `0`으로 만들 수 있습니다. 반대로 수십~수백 개 테넌트를 동시에 서빙할 때는 동적 분리가 훨씬 경제적입니다.
- **SGMV (Segmented Gather Matrix-Vector Multiplication)**: 한 배치의 토큰 구간마다 서로 다른 어댑터 ID가 붙어 있을 때, 구간(`segment`)별로 알맞은 `(A, B)` 가중치를 모아 한 번의 디스패치로 계산하는 방식입니다.

---

## 2. SynOP 다중 LoRA 서빙 구조 (`crates/synop-serve/src/exec/spec_and_lora.rs`)

| 구성체 | 역할 |
| :--- | :--- |
| `SgmvSegmentEntry` | 배치 내 연속된 토큰 구간과 해당 어댑터 슬롯의 매핑 정보 |
| `SgmvBatchDescriptor` | 한 스텝의 전체 SGMV 구간 목록과 메타데이터 |
| `MultiLoraBatchDispatcher` | 기본 모델 출력에 요청별 LoRA 델타를 배치 단위로 라우팅·적용 |

```mermaid
flowchart TD
    REQ["혼합 배치 요청<br/>(테넌트 A · B · A · 기본)"] --> BASE["공유 기본 모델 가중치 (W)<br/>1회만 적재"]
    REQ --> DESC["SgmvBatchDescriptor<br/>(SgmvSegmentEntry 구간 목록)"]
    DESC --> DISP["MultiLoraBatchDispatcher<br/>요청별 (A, B) 델타 계산"]
    BASE --> ADD["출력 합산: Wx + (α/r)BAx"]
    DISP --> ADD
```

---

## 3. 정밀도 · 캐시 운용 주의점

1. **QLoRA 조합**: 기본 가중치를 `NF4` 또는 `GGUF`로 압축하고 어댑터만 `BF16`/`F32`로 학습하면 소형 VRAM에서도 미세조정이 가능합니다.
2. **JIT 캐시 태그 분리**: `SymbolicJitExecutor`를 쓸 때는 어댑터가 바뀔 때 `update_adapter_tag()`로 이전 어댑터 캐시와 혼용되지 않게 합니다.
3. **추측 디코딩과의 결합**: 기본 모델이 동일하더라도 어댑터마다 토큰 분포가 달라질 수 있으므로, 추측 디코딩의 수락률을 테넌트별로 모니터링합니다.

---

## 관련 문서

- [LoRA · 다중 테넌트 서빙](../tutorials/recipes/llm-lora-and-multilora-serving.html)
- [양자화 포맷 선택 기준](../operations/quantization-selection-guide.html)
