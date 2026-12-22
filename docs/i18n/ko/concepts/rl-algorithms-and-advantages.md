# 강화학습 알고리즘과 어드밴티지 추정

:::tldr
- **해결하는 문제** | 보상 신호가 희소하거나 분산이 클 때 정책 기울기(policy gradient)가 쉽게 발산하고, 도메인(LLM · 오디오 · 디퓨전 · 비디오 · 제어 · 증류)마다 학습 루프가 제각각으로 흩어집니다.
- **동작 경로** | 공통 어드밴티지 추정기(`GrpoGroupNormalizer` · `RlooEstimator` · `GaeEstimator`) + 모듈화된 손실(`rl/losses/`) + 20개 라이브 트레이너(`rl/trainers/`)
- **핵심 이점** | RLVR 보상 함수와 어드밴티지 정규화, 비유한 값 차단 규칙을 한 구조 안에서 일관되게 재사용합니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **어드밴티지 (Advantage)**: 특정 행동(또는 생성 응답)이 "평균적인 기대치보다 얼마나 더 좋았는지"를 나타내는 상대 점수입니다. 원시 보상을 그대로 쓰는 것보다 학습 분산을 크게 줄입니다.
- **그룹 정규화 (`GRPO` / `Dr. GRPO`)**: 같은 프롬프트에 대해 여러 응답을 생성한 뒤, 그룹 내부의 평균(및 선택적으로 표준편차)으로 보상을 정규화합니다. 별도의 가치(critic) 모델을 두지 않아도 됩니다.
- **RLOO (REINFORCE Leave-One-Out)**: 그룹 내 각 응답의 기준선(baseline)으로 "자기 자신을 제외한 나머지 응답의 평균 보상"을 사용해 편향을 줄입니다.
- **GAE (Generalized Advantage Estimation)**: 시간차(TD) 오차를 할인율 $\gamma$와 평활화 계수 $\lambda$로 지수가중 합산해 편향과 분산의 균형을 맞춥니다.

---

## 2. 어드밴티지 · 리턴 추정기 (`crates/synop-framework/src/rl/advantage.rs`)

| 구성체 / 함수 | 방식 | 주요 사용처 |
| :--- | :--- | :--- |
| `GrpoGroupNormalizer::standard()` / `dr_grpo()` | 그룹 내 보상 정규화 (표준 GRPO 및 길이/분산 편향 완화 Dr. GRPO) | LLM / 오디오 / 비디오 / 플로우 GRPO |
| `RlooEstimator` | Leave-One-Out 기준선 | 가치 모델 없는 저분산 정책 최적화 |
| `GaeEstimator` / `GaeOutput` | $(\gamma, \lambda)$ 기반 일반화 어드밴티지 | `PPO`, 환경 제어(`EnvPpoTrainer`) |
| `monte_carlo_returns` | 에피소드 누적 할인 리턴 | 오프라인 평가·기초 정책 학습 |
| `n_step_td_targets` | `n`-스텝 TD 타깃 | 가치 함수 학습(`DQN`, `SAC` 보조) |

---

## 3. SynOP 라이브 RL 트레이너 20종 (`crates/synop-framework/src/rl/trainers/`)

| 도메인 | 트레이너 |
| :--- | :--- |
| **LLM (5종)** | `SftTrainer`, `RewardTrainer`, `PpoTrainer`, `DpoTrainer`, `GrpoTrainer` |
| **오디오 LM (3종)** | `AudioLmDpoTrainer`, `AudioLmGrpoTrainer`, `AudioLmOpdTrainer` |
| **디퓨전 (3종)** | `DiffusionDpoTrainer`, `FlowGrpoTrainer`, `ReflTrainer` |
| **비디오 (2종)** | `VideoGrpoTrainer`, `SelfForcingVideoTrainer` |
| **증류 (3종)** | `OpdTrainer`, `DmdTrainer`, `ScmTrainer` |
| **제어 (3종)** | `EnvPpoTrainer`, `SacTrainer`, `DqnTrainer` |
| **월드 모델 (1종)** | `DreamerTrainer` |

손실 함수는 `crates/synop-framework/src/rl/losses/`(`policy.rs`, `preference.rs`, `distillation.rs`, `diffusion_control.rs`, `multimodal_world.rs`)로 분리되어 있습니다.

---

## 4. 자주 발생하는 실패 모드와 점검 기준

1. **그룹 내 보상 분산 `0`**: 모든 응답이 같은 점수(예: 전부 오답 `0` 또는 전부 정답 `1`)를 받으면 어드밴티지가 `0`이 되어 학습 신호가 사라집니다. 프롬프트 난이도와 그룹 크기를 먼저 점검합니다.
2. **엔트로피 붕괴**: `KL` 페널티가 너무 약하거나 학습률이 높으면 출력 로짓 엔트로피가 급락해 같은 패턴만 반복합니다. `DiagnosticsCallback`으로 엔트로피 추이를 기록합니다.
3. **비유한 보상 차단**: 외부 검증기에서 `NaN`/`Inf` 보상이 들어오면 `SYNOP_ERR_RL` / `SYNOP_ERR_NON_FINITE`로 조기 중단되도록 보상 경계를 검증합니다.

---

## 관련 문서

- [GRPO · DPO · PPO 사후 학습](../tutorials/recipes/rl-grpo-dpo-post-training.html)
- [OPD · DMD · sCM 증류](../tutorials/recipes/rl-distillation-opd-dmd.html)
- [진단 플레이북](../operations/diagnostics-playbook.html)
