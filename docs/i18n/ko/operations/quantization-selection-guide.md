# 양자화 포맷 선택 기준

양자화는 메모리 절감량, 하드웨어 네이티브 가속 여부, 품질 손실, 적용 대상(가중치 vs KV 캐시)을 함께 보고 선택해야 합니다.

---

## 포맷별 비교

| 포맷 | 주 용도 | 비트 폭 / 구조 | 하드웨어 / 환경 고려사항 | 선택이 적합한 경우 |
| :--- | :--- | :--- | :--- | :--- |
| `BF16` | 학습 · 추론 기본값 | 16-bit | Ampere 이상 권장 (`Volta`는 `F16` 폴백 + `GradScaler`) | 안정적인 학습 및 품질 기준선 |
| `FP8` (`E4M3` / `E5M2`) | 학습 · 추론 가속 | 8-bit | Hopper(`sm_90`) 이상 네이티브, 집단 통신은 NCCL ≥ 2.24 | H100/B200/RTX 5090 등에서 고처리량 확보 |
| `NVFP4` | Blackwell 고속 추론·선형 계층 | 4-bit `E2M1` + `E4M3` 블록 스케일 | Blackwell(`sm_100`/`sm_120`) + CUDA ≥ 12.8 필요 | Blackwell GPU에서 대역폭·VRAM 극대화 |
| `MXFP4` | 블록 공유 지수 4-bit | 4-bit 마이크로 스케일 | 하드웨어 지원 확인 후 사용 | 표준화된 블록 스케일 4-bit 운용 |
| `GGUF` (`Q4_0` 등) | 로컬·모바일·CPU 배포 | 블록 양자화 파일 포맷 | GPU 없는 환경·Android/iOS·데스크톱 배포에 강점 | 단일 파일 무피클 배포 및 저메모리 추론 |
| `NF4` | 가중치 메모리 절감 | 4-bit 정규분포 양자화 | LoRA 기반 미세조정(QLoRA) 워크플로에 적합 | 한정된 VRAM에서 대형 모델 어댑터 학습 |
| `TurboQuant` | LLM KV 캐시 압축 | 3/4-bit KV 전용 압축 | `KvBlockQuantDesc`의 `quant_fingerprint`로 캐시 자동 분리 | 긴 컨텍스트·다중 동시 요청의 KV 병목 완화 |

---

## 빠른 결정 기준

1. **학습 기준선이 아직 없다** → `F32` 또는 `BF16`으로 정확도·손실 기준선을 먼저 확보합니다.
2. **H100/B200급 GPU에서 서빙 처리량이 부족하다** → `FP8` 또는(Blackwell + CUDA ≥ 12.8이라면) `NVFP4`를 검토합니다.
3. **긴 컨텍스트 LLM에서 KV 캐시가 VRAM을 다 먹는다** → 가중치보다 먼저 `TurboQuant` 3/4-bit KV 압축과 `PrefixRadixCache`를 적용합니다.
4. **CPU, 모바일(Android/iOS), 게임 엔진(Unity/Unreal)에 배포한다** → `GGUF` `Q4_0` 등 블록 양자화 포맷을 선택합니다.
5. **소형 VRAM에서 미세조정이 필요하다** → `NF4` 가중치 + LoRA 어댑터 구성을 사용합니다.

---

## 검증 체크리스트

- 양자화 적용 후 동일 평가 세트로 기준선 대비 정확도/퍼플렉시티 차이를 수치로 확인합니다.
- KV 캐시 포맷이 다른 요청을 같은 `PrefixRadixCache`에 섞지 않도록 `KvBlockQuantDesc` 구성을 모델별로 고정합니다.
- 배포 대상 GPU에서 네이티브 미지원 포맷이 자동 폴백되지 않는지 `DTypeCompatibilityResolver::resolve_rank` / `resolve_nvfp4`와 `StrictError` 정책으로 검증합니다.
