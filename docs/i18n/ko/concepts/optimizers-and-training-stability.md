# 옵티마이저와 학습 안정성

:::tldr
- **해결하는 문제** | 기울기 폭발·소실, `F16` 언더플로/오버플로, 비유한(`NaN`/`Inf`) 기울기로 인한 가중치 오염, 대규모 모델에서의 옵티마이저 상태 메모리 병목.
- **동작 경로** | `VerifiedGrads<'a>`(유한성 검증 후 소비) + `GradScaler` + `GradAccumulator` + 1차·적응형·2차·메모리 절감 옵티마이저 12종(`AdamW`, `Muon`, `Lion`, `Adafactor`, `Lbfgs` 등)
- **핵심 보증** | 비유한 기울기가 검증을 통과하지 못하면 파라미터 갱신이 물리적으로 일어나지 않도록 분리합니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **가중치 감쇠 분리 (Decoupled Weight Decay)**: `L2` 정규화를 기울기에 더하는 대신 파라미터 갱신 직전에 별도로 감쇠시키는 방식입니다(`AdamW`). 적응형 학습률의 분모에 감쇠 항이 섞이는 왜곡을 막습니다.
- **모멘텀과 2차 모멘트**: **모멘텀(`m`)**은 기울기의 지수이동평균으로 진동을 줄이고, **2차 모멘트(`v`)**는 기울기 제곱의 평균으로 파라미터별 보폭을 조절합니다.
- **아핀 타입 검증 토큰 (`VerifiedGrads<'a>`)**: 기울기가 모두 유한(`!NaN && !Inf`)하다고 검사한 뒤에만 발급되는 1회용 토큰입니다. 옵티마이저 스텝은 검증되지 않은 원본 기울기 대신 이 토큰을 요구해 오염 전파를 막습니다.
- **손실 스케일러 (`GradScaler`)**: `F16`의 좁은 표현 범위에서 작은 기울기가 `0`으로 사라지는 언더플로를 막기 위해 역전파 전에 손실을 키우고, 갱신 전에 다시 나누며 오버플로가 나면 해당 스텝을 건너뜁니다.
- **그래디언트 누적 (`GradAccumulator`)**: GPU 메모리 한계 때문에 한 번에 큰 배치를 올릴 수 없을 때 여러 마이크로 배치의 기울기를 누적해 유효 배치 크기를 맞춥니다.

---

## 2. SynOP 옵티마이저 계보 (`crates/synop-autograd/src/optim/`)

| 분류 | 옵티마이저 / 구성체 | 특징 및 적합한 상황 |
| :--- | :--- | :--- |
| 기본 · 적응형 | `Sgd`, `Adam`, `AdamW`, `NAdam`, `RAdam` | 일반 비전·언어 모델 학습의 표준 선택지. LLM 사전·사후 학습은 `AdamW`가 기본 |
| 스케일 적응형 | `Rmsprop`, `Adagrad`, `Adadelta` | 희소 특징, 순환 구조, 비정상(non-stationary) 보상 분포 |
| 메모리 절감 | `Lion`, `Adafactor` | `Lion`은 부호 기반 업데이트로 상태 1개만 유지, `Adafactor`는 2차 모멘트를 행·열 인수로 분해 |
| 직교화 · 2차 | `Muon`, `Lbfgs` | `Muon`은 행렬 기울기 직교화 기반 업데이트, `Lbfgs`는 소규모·정밀 최적화 |
| 안전 · 제어 | `VerifiedGrads<'a>`, `GradScaler`, `GradAccumulator`, `ParamGroup`, `OptimizerStateDict` | 유한성 확인, `F16` 오버플로 회피, 마이크로 배치 누적, 파라미터 그룹별 학습률·상태 저장 |

---

## 3. 안전한 학습 스텝 흐름

```mermaid
flowchart LR
    FWD["순전파 / 역전파<br/>Tape"] --> ACC["GradAccumulator<br/>(마이크로 배치 누적)"]
    ACC --> UNSC["GradScaler<br/>(F16 사용 시 언스케일)"]
    UNSC --> VER["유한성 검사<br/>VerifiedGrads 발급"]
    VER -->|정상| STEP["옵티마이저 갱신<br/>(AdamW / Muon 등)"]
    VER -->|NaN / Inf 감지| SKIP["갱신 스킵 · 경고 기록<br/>(스케일 축소)"]
```

---

## 4. 실전 안정성 점검 기준

1. **`BF16` → `F16` 폴백 시 `GradScaler` 활성화**: GPU 세대 제약으로 `DTypeCompatibilityResolver`가 `F16`으로 폴백하며 `recommend_grad_scaler = true`를 반환하면 반드시 손실 스케일러를 켭니다.
2. **정규화·바이어스 그룹 분리**: `ParamGroup`으로 LayerNorm/RMSNorm 스케일과 바이어스는 `weight_decay = 0.0`으로 분리하는 것이 표준입니다.
3. **진단 지표 동시 관측**: 학습이 불안정하면 `DiagnosticsCallback`과 `NormChecker`로 기울기 노름 급등 시점과 로짓 엔트로피 변화를 함께 확인합니다.
4. **체크포인트 복원**: `OptimizerStateDict`로 가중치와 모멘텀 상태를 함께 저장·복원해 재개 직후의 손실 스파이크를 막습니다.

---

## 관련 문서

- [자동미분과 학습 루프](../tutorials/basics/04-autograd-and-training-loop.html)
- [진단 플레이북](../operations/diagnostics-playbook.html)
- [GPU · CUDA 호환성](../operations/gpu-and-cuda-compatibility.html)
