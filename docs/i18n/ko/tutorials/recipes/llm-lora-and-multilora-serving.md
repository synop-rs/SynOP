# LoRA 어댑터 및 다중 테넌트 서빙

기본 모델 가중치는 한 번만 메모리에 올리고, 요청마다 다른 LoRA 어댑터를 동적으로 조합해 서빙하는 패턴입니다.

---

## 핵심 구성 요소

- **`synop_model::AdapterBank`**: 기본 가중치 복제 없이 어댑터 슬롯을 관리합니다.
- **`serve.MultiLoraBatchDispatcher`**: 동일 배치에 섞여 들어온 서로 다른 어댑터 요청을 SGMV 세그먼트 단위로 처리합니다.
- **`serve.WeightHotSwapCoordinator`**: 서비스를 멈추지 않고 가중치/어댑터 세대를 교체합니다.

---

## 적용 흐름

1. 기본 가중치(`WeightBank`)를 읽기 전용으로 고정합니다.
2. 테넌트별 LoRA(`A`, `B`) 가중치를 `AdapterBank`에 등록합니다.
3. 서빙 요청에 어댑터 ID를 실어 보내면 `MultiLoraBatchDispatcher`가 기본 GEMM 1회 + 어댑터 보정을 수행합니다.
4. RL 학습 후 새 가중치를 반영할 때는 `WeightHotSwapCoordinator`로 세대 번호를 원자적으로 전환합니다.
