# GPU · CUDA · 이종 백엔드 호환성

같은 모델 코드라도 실행 기기의 GPU 세대, CUDA 버전, NCCL 버전, 비-NVIDIA 백엔드에 따라 지원하는 연산 정밀도(`DType`)와 텐서 코어 명령어가 다릅니다. SynOP은 `GpuArchFamily`와 `DTypeCompatibilityResolver`로 실행 전 충돌을 사전에 차단합니다.

---

## HAL 백엔드 구성

`crates/synop-hal/src/accel/`는 아래 5개 가속기 백엔드 디렉터리/모듈과 CPU 폴백을 제공합니다.

| 백엔드 | 대상 환경 | 주요 특징 |
| :--- | :--- | :--- |
| `cuda` | NVIDIA Volta ~ Blackwell | 세대별 어텐션·정밀도 분기, `CudaVmmService` 지원 |
| `rocm` | AMD ROCm GPU | HIP 기반 실행 경로 |
| `metal` | Apple Silicon (macOS / iOS) | 통합 메모리 기반 실행 경로 |
| `vulkan` | 크로스 플랫폼 GPU | 벤더 중립 컴퓨트 경로 |
| `tpu` | Cloud TPU | TPU 백엔드 인터페이스 |

---

## NVIDIA 아키텍처별 세대 구분 (`GpuArchFamily`)

같은 Blackwell 이름이라도 데이터센터용(`SM100`/`SM103`)과 워크스테이션·소비자용(`SM120`/`SM121`)은 명령어 세트가 다릅니다. SynOP은 두 계열을 명시적으로 분리해 잘못된 PTX/커널 실행을 막습니다.

| `GpuArchFamily` | 대표 GPU / SM | 어텐션 커널 경로 | `wgmma` | `tcgen05` / TMEM | 블록 스케일 `NVFP4` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `CudaVoltaSm70` | V100 (`sm_70`) | FlashAttention-1 (`FP16`/`FP32`) | 아니오 | 아니오 | 아니오 |
| `CudaAmpereDcSm80` | A100 (`sm_80`) | FlashAttention-2 (`mma.sync` + `cp.async`) | 아니오 | 아니오 | 아니오 |
| `CudaAmpereConsumerSm86` | RTX A6000 / 3090 (`sm_86`) | FlashAttention-2 | 아니오 | 아니오 | 아니오 |
| `CudaHopperSm90` | H100 / H200 (`sm_90`) | FlashAttention-3 (`wgmma` + TMA + `FP8`) | 예 | 아니오 | 아니오 |
| `CudaBlackwellDcSm100` | B100 / B200 / GB200 (`sm_100`/`103`) | FlashAttention-4 (`tcgen05` + TMEM + 2-CTA) | 아니오 | 예 | 예 |
| `CudaBlackwellWorkstationSm120` | RTX 5090 / RTX PRO 6000 BW / DGX Spark (`sm_120`/`121`) | FA-2 Blackwell 워크스테이션 특화 (`mma.sync` + TMA) | 아니오 | 아니오 | 예 |

> **주의**: `SM120`/`SM121`은 Hopper 전용 `wgmma`와 데이터센터 Blackwell 전용 `tcgen05.mma`/TMEM을 지원하지 않습니다.

---

## `DTypeCompatibilityResolver` 동작 규칙

| 요청 `DType` | 조건 미충족 시 폴백 | `DTypeConflictReason` / 비고 |
| :--- | :--- | :--- |
| `BF16` | `F16` | `HardwareLacksBf16` — `recommend_grad_scaler = true` 자동 권고 |
| `F8E4M3` / `F8E5M2` | `BF16` 또는 `F16` | `CudaVersionTooOldForFp8` 또는 `HardwareLacksFp8` |
| `FP8` 집단 통신(AllReduce 등) | `BF16` 또는 `F16` | NCCL < 2.24이면 `NcclVersionTooOldForFp8`로 통신 와이어만 안전하게 강등 |
| `NVFP4` | `F8E4M3` → `BF16` → `F16` | Blackwell(`sm_100`/`sm_120`) + CUDA ≥ 12.8 필요 (`resolve_nvfp4`) |
| `F64` | `F32` | `HardwareLacksFp64` |

`DTypeFallbackPolicy::StrictError`를 선택하면 폴백 대신 즉시 오류를 반환해, 벤치마크나 배포 환경에서 의도하지 않은 정밀도 강등을 조기에 탐지할 수 있습니다.

---

## 환경 점검 체크리스트

- 다중 GPU 클러스터에서는 `multi-gpu-and-cluster-setup.md`의 `negotiate_cluster_dtype`으로 모든 랭크의 공통 안전 `DType`을 먼저 협상합니다.
- 학습이 `BF16`에서 `F16`으로 자동 폴백된 경우 `recommend_grad_scaler` 플래그를 확인해 손실 스케일러를 반드시 활성화합니다.
- GPU 세대가 섞인 노드에서는 `bottleneck_rank`와 `HeterogeneousClusterDowngrade` 사유를 로그에 기록해 성능 병목 노드를 식별합니다.
