# 추측 디코딩(DFlash / DSpark / MTP) 구성

작은 드래프터 모델이 후보 토큰 여러 개를 먼저 제안하고, 큰 타깃 모델이 한 번의 병렬 순전파로 검증해 출력 품질은 유지하면서 생성 지연을 줄이는 기법입니다.

---

## SynOP에서 제공하는 드래프터

| 클래스 (`synop.nn`) | 방식 |
| :--- | :--- |
| `nn.MtpModuleChain` | Multi-Token Prediction 헤드 체인 |
| `nn.DFlashBlockDiffusionDrafter` | 블록 디퓨전 기반 병렬 초안 생성 |
| `nn.DSparkConfidenceDrafter` | 신뢰도 점수 기반 적응형 검증 길이 조절 |

서빙 계층에서는 `serve.SpeculativeDecodeCoordinator`와 `serve.FrontierSpeculativeBridge`가 제안·검증·롤백(`KvRewindReceipt`)을 조율합니다.

---

## 운영 체크리스트

- 드래프트 토큰 수락률이 낮아지면 오히려 추가 검증 비용이 커지므로, `LockFreeHdrHistogram`으로 TPOT(토큰당 생성 시간)를 함께 비교합니다.
- SSM/하이브리드 모델에서는 토큰 롤백 시 KV 캐시와 순환 상태를 함께 되돌려야 합니다.
