# OPD · DMD · sCM 증류 파이프라인

큰 교사 모델의 확률 분포나 수십 스텝이 걸리는 디퓨전 생성 과정을, **더 작고 빠른 학생 모델로 압축하는 증류(Distillation) 워크플로**입니다.

---

## 1. 먼저 알아둘 핵심 용어

| 용어 | 쉬운 설명 |
| :--- | :--- |
| **OPD (On-Policy Distillation)** | 고정된 오프라인 데이터셋이 아니라, **학생 모델이 직접 생성한 응답(on-policy)** 위에서 교사 모델의 토큰별 로그확률과 학생 로그확률 사이의 발산(KL/JSD)을 줄이는 증류 방식입니다. |
| **Reverse-KL vs Forward-KL** | Reverse-KL($D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$)은 교사가 높은 확률을 주는 핵심 모드에 집중(모드 추구)하고, Forward-KL($D_{\mathrm{KL}}(\pi_{\text{ref}} \| \pi_\theta)$)은 교사 분포 전체를 넓게 덮으려(모드 커버리지) 합니다. |
| **DMD / DMD2 (Distribution Matching Distillation)** | 다단계 디퓨전 모델의 생성 분포와 1~4스텝 학생 생성기의 분포를 두 시간 스케일(fake score + generator)로 맞추는 고속 디퓨전 증류 기법입니다. |
| **sCM / TrigFlow** | 연속 시간 일관성 모델(Consistency Model)을 삼각함수 매개변수화(TrigFlow)로 안정화해, 1~2스텝 만에 고품질 샘플을 생성하도록 학습하는 방식입니다. |
| **RLVR 결합** | 정답 검증기(수학·코드 등)의 이진 보상과 OPD 교사 증류 신호를 함께 섞어, 교사보다 더 나은 추론 성능을 끌어내는 하이브리드 학습입니다. |

---

## 2. SynOP 증류 트레이너 선택표 (`synop.rl`)

| 트레이너 | 대상 도메인 | 핵심 메커니즘 |
| :--- | :--- | :--- |
| `rl.OpdTrainer` | 텍스트 LLM | Reverse-KL / Forward-KL / JSD / Skew-KL 선택 + RLVR 보상 결합 |
| `rl.DmdTrainer` | 이미지·잠재 디퓨전 | DMD / DMD2 2시간스케일 분포 매칭 증류 |
| `rl.ScmTrainer` | 연속 시간 디퓨전 | sCM / TrigFlow 일관성 모델 증류 |
| `rl.AudioLmOpdTrainer` | 오디오-텍스트 LM | 음성 토큰과 텍스트 토큰 간 교차 모달리티 OPD |
| `rl.SelfForcingVideoTrainer` | 비디오 생성 모델 | 자기회귀 비디오 청크 단위 DMD 증류 |

---

## 3. 실전 코드 예제

### On-Policy Distillation (`OpdTrainer`) 기본 루프

```python
from synop import dtype_core, rl

# 1. 학생이 생성한 시퀀스에 대해 교사·학생 로그확률과 검증 보상을 준비합니다.
student_logprobs = [-0.42, -0.35, -0.80, -0.25]
teacher_logprobs = [-0.38, -0.40, -0.72, -0.30]

# 2. KL 발산 계산 전 비유한(NaN/Inf) 값을 경계에서 차단합니다.
dtype_core.validate_slice_f32(student_logprobs)
dtype_core.validate_slice_f32(teacher_logprobs)

# 3. 발산 모드에 따라 손실과 기울기 신호를 계산합니다.
#    - 모드 붕괴보다 정확도 집중이 중요할 때: Reverse-KL
#    - 다양한 표현력 유지가 중요할 때: Forward-KL 또는 JSD
trainer = rl.OpdTrainer(divergence="reverse_kl", kl_coef=0.1)
print("OPD trainer initialized:", type(trainer).__name__)
```

### 디퓨전 고속화 (`DmdTrainer` / `ScmTrainer`) 선택 기준

1. **기존 사전학습 디퓨전 모델을 1~4스텝으로 압축**할 때: `rl.DmdTrainer`로 fake-score 네트워크와 학생 생성기를 번갈아 업데이트합니다.
2. **연속 시간 궤적의 수치 안정성**이 중요하거나 소수 스텝 샘플링 품질을 극대화할 때: `rl.ScmTrainer`의 TrigFlow 매개변수화를 사용합니다.
3. **긴 비디오를 청크 단위로 스트리밍 생성**할 때: `rl.SelfForcingVideoTrainer`로 앞선 청크의 오차 누적을 줄이면서 증류합니다.

---

## 4. 자주 만나는 함정과 체크리스트

- **교사 로그확률의 `NaN`/`Inf` 폭주**: 교사 모델이 극단적 로짓(예: `-inf` 마스킹 토큰)을 내보내면 KL 항이 즉시 `NaN`으로 터집니다. 패딩·프롬프트 토큰 마스크를 먼저 적용한 뒤 `dtype_core.validate_slice_f32` 또는 `VerifiedGrads` 경계를 통과시킵니다.
- **토크나이저 불일치**: 교사와 학생의 어휘표(vocab)가 다르면 토큰 단위 KL을 직접 계산할 수 없습니다. 동일 토크나이저를 공유하는지 사전에 검사합니다.
- **DMD2 2시간스케일 비율**: 생성기(generator) 업데이트가 fake-score 네트워크보다 너무 빠르면 모드 붕괴가 발생합니다. fake-score를 여러 스텝 먼저 갱신한 뒤 생성기를 1스텝 업데이트하는 비율을 유지합니다.
- **OPD + RLVR 가중치 균형**: `kl_coef`가 너무 크면 학생이 교사를 넘어서지 못하고, 너무 작으면 보상 해킹(reward hacking)으로 문장이 망가집니다. 엔트로피와 평균 응답 길이를 함께 모니터링합니다.

---

## 관련 문서

- [RL 알고리즘과 어드밴티지 추정](../../concepts/rl-algorithms-and-advantages.html)
- [RL 후학습: GRPO · DPO 레시피](rl-grpo-dpo-post-training.html)
- [디퓨전 및 비디오 생성 레시피](diffusion-and-video-generation.html)
- [진단 플레이북(NaN/엔트로피/기울기)](../../operations/diagnostics-playbook.html)
