# OPD · DMD · sCM 증류 파이프라인

큰 교사 모델의 분포나 다단계 디퓨전 생성 과정을 빠르고 작은 학생 모델로 압축하는 증류 워크플로입니다.

---

## 제공하는 증류 트레이너 (`synop.rl`)

| 트레이너 | 용도 |
| :--- | :--- |
| `OpdTrainer` | On-Policy Distillation (Reverse-KL / Forward-KL / JSD / Skew-KL 및 RLVR 결합) |
| `DmdTrainer` | DMD / DMD2 2시간스케일 분포 매칭 증류 |
| `ScmTrainer` | sCM / TrigFlow 일관성 모델 증류 |
| `AudioLmOpdTrainer` | 음성-텍스트 교차 모달리티 OPD |
| `SelfForcingVideoTrainer` | 자기회귀 비디오 청크 DMD |

---

## 설계 팁

- 교사 로그확률이 비유한(`NaN`/`Inf`) 값을 포함하면 KL 손실이 즉시 폭발하므로, 손실 계산 전 `dtype_core.validate_slice_f32` 또는 `VerifiedGrads` 경계를 통과시킵니다.
- `OpdTrainer`의 발산 함수(`Reverse-KL` vs `Forward-KL`)는 모드 붕괴를 줄일지 모드 커버리지를 넓힐지에 따라 선택합니다.
