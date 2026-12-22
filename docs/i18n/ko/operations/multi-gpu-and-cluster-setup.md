# 다중 GPU · 클러스터 · PD 분리 서빙 설정

단일 GPU 메모리나 연산 한계를 넘길 때는 모델과 데이터를 어떻게 쪼개고, 이종 GPU가 섞인 환경에서 통신 정밀도를 어떻게 맞출지 먼저 결정해야 합니다.

---

## 병렬화 구성 요소

| 구성 요소 | 역할 |
| :--- | :--- |
| `DeviceMesh` | 랭크 배치를 논리적 다차원 토폴로지로 표현 (`dist.DeviceMesh.in_process(...)` 등) |
| `distribute_tensor` / `DTensor` | 텐서를 샤딩·복제 배치로 분산 (`local_shards()`로 로컬 샤드 조회) |
| `HybridUlyssesRingCp` | 긴 시퀀스를 위한 하이브리드 Ulysses + Ring Context Parallelism |
| `PdDisaggregationCoordinator` | LLM 서빙에서 Prefill과 Decode 워커 풀을 분리 조율 |
| `ServingPdCoordinator` | `synop-serve` 실행 계층에서 PD 분리 스텝과 핸드오프를 연결 |
| `DTypeCompatibilityResolver::negotiate_cluster_dtype` | 이종 클러스터 전체의 안전한 공통 `(compute_dtype, collective_wire_dtype)` 협상 |

---

## 이종 클러스터 `DType` 협상 절차

예를 들어 H100(`sm_90`)과 A100(`sm_80`) 또는 Ada(`sm_89`)와 Volta(`sm_70`)가 같은 잡에 묶여 있을 때, 일부 랭크만 `FP8`이나 `BF16`으로 통신하면 집단 통신 단계에서 오류가 나거나 수치가 깨질 수 있습니다.

1. 각 랭크의 `RuntimeSystemProfile`(GPU 아키텍처, CUDA, NCCL 버전)을 수집합니다.
2. `negotiate_cluster_dtype(profiles, requested, policy)`를 호출해 공통 안전 연산 `DType`과 통신 와이어 `DType`을 확정합니다.
3. `was_fallback`이 `true`이면 `bottleneck_rank`와 `reason`(`HeterogeneousClusterDowngrade`, `NcclVersionTooOldForFp8` 등)을 확인합니다.
4. `BF16 → F16` 강등이 일어났다면 `recommend_grad_scaler`에 따라 손실 스케일러를 켭니다.

---

## Prefill-Decode(PD) 분리 서빙 설계 포인트

- **Prefill 풀**: 계산 집약적(긴 프롬프트 병렬 처리). 큰 배치와 고처리량 GPU에 배치합니다.
- **Decode 풀**: 메모리 대역폭 집약적(토큰당 KV 캐시 읽기). 지연시간(TPOT)이 일정하도록 분리 운영합니다.
- **KV 핸드오프**: `KvBlockQuantDesc`의 `quant_fingerprint`가 양쪽 풀에서 일치하는지 반드시 검증합니다.

---

## 클러스터 점검 체크리스트

- 모든 랭크가 동일한 `SynOP` 빌드 버전과 `quant_fingerprint`를 쓰는지 확인합니다.
- `StrictError` 정책은 프로덕션 SLA 배포에서, `AutoFallback`은 개발·테스트나 이종 풀 탐색 단계에서 사용합니다.
- 컨텍스트 길이가 매우 길면 `HybridUlyssesRingCp`로 KV/활성화 메모리를 시퀀스 축으로 분산합니다.
- 장시간 학습을 돌리기 전에 `diagnostics-playbook.md`의 스냅샷 로깅을 연결해 랭크 간 비유한 값 발생 여부를 감시합니다.
