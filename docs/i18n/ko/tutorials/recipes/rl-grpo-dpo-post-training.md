# GRPO · DPO · PPO 강화학습 및 사후 학습

선호도 데이터 또는 검증 가능한 보상(RLVR)을 사용해 모델을 정렬하는 워크플로입니다.

---

## 주요 알고리즘과 모듈 (`synop.rl`)

| 목적 | 트레이너 |
| :--- | :--- |
| 지도 미세조정 (SFT) | `SftTrainer` |
| 보상 모델 학습 | `RewardTrainer` |
| 선호도 정렬 (DPO / IPO / SimPO / KTO / ORPO) | `DpoTrainer` |
| 그룹 상대 정책 최적화 (GRPO / Dr.GRPO / RLOO) | `GrpoTrainer` |
| 클립 정책 최적화 | `PpoTrainer` |

---

## 다중 GPU에서 Learner → Rollout 가중치 동기화

학습기(`DTensor` 샤딩)와 추론기(복제 또는 다른 샤딩)의 배치가 다를 때는 호스트 왕복 없이 `dist.reshard_learner_to_rollout`으로 바로 재샤딩합니다.

```python
from synop import dist

mesh = dist.DeviceMesh.in_process([2], ["tp"])
rollout_dt = dist.reshard_learner_to_rollout(learner_dt, [dist.Placement.replicate()])
```

---

## 안정성 점검

- 학습 중 KL 발산, 보상 분산, 출력 엔트로피를 `framework.DiagnosticsCallback`으로 감시해 보상 해킹이나 비유한 손실을 조기에 차단합니다.
