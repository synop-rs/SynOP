# 하드웨어·CUDA·NCCL DType 호환성 가드와 이종 클러스터 협상

:::tldr
- **해결하는 문제** | 같은 모델 코드라도 GPU 세대(Volta·Ampere·Ada·Hopper·Blackwell·ROCm·Metal), CUDA 툴킷 버전, NCCL 버전, 이종 클러스터 조합에 따라 `BF16`·`FP8`·`NVFP4`·`FP64` 지원 여부가 달라져 `CUDA_ERROR_INVALID_PTX`나 `ncclInvalidArgument`, 무음 수치 손상이 발생합니다.
- **통합 설계** | HAL의 `GpuArchProfile` + `RuntimeSystemProfile`(SM 아키텍처·CUDA·NCCL 버전) 위에 `DTypeCompatibilityResolver`를 두어 연산 DType(`resolved_compute`)과 집합 통신 와이어 DType(`resolved_collective_wire`)을 분리 검증하고, 이종 클러스터에서는 `negotiate_cluster_dtype()`로 전체 랭크의 최대 공약 DType과 병목 랭크를 산출합니다.
- **런타임·정책 지원** | `DTypeFallbackPolicy::AutoFallback`(안전 폴백 + `GradScaler` 권고·진단 리포트)과 `StrictError`(커널·NCCL 호출 전 즉시 차단)를 선택할 수 있으며, `tensor_core_cpu.rs`·`synop-dist` 전역에서 `BF16`/`FP16` 엔드-투-엔드 실행을 지원합니다.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **SM Compute Capability (`sm_XY`)**: NVIDIA GPU의 하드웨어 명령어 집합(ISA) 세대를 나타내는 번호입니다. 예를 들어 Volta(V100)는 `sm_70`, Turing(T4/RTX 20)은 `sm_75`, Ampere(A100/RTX 30)는 `sm_80`/`sm_86`, Ada Lovelace(RTX 40/6000 Ada)는 `sm_89`, Hopper(H100/H200)는 `sm_90`, Blackwell 데이터센터(B100/B200)는 `sm_100`, Blackwell 워크스테이션(RTX 5090/DGX Spark)은 `sm_120`입니다.
- **연산 DType (`Compute DType`) vs 통신 와이어 DType (`Collective Wire DType`)**: 행렬곱·어텐션 커널이 텐서 코어에서 사용하는 데이터 타입이 연산 DType이고, `AllReduce`·`AllGather`·`ReduceScatter`가 NVLink/InfiniBand 위로 실어 보내는 데이터 타입이 통신 와이어 DType입니다. GPU가 `FP8` 연산을 지원해도 호스트의 NCCL 버전이 낮으면 통신 와이어에서는 `FP8`을 쓸 수 없습니다.
- **`GradScaler` (동적 손실 스케일링)**: `FP16`은 지수부가 5비트(표현 범위 $6.1 \times 10^{-5} \sim 6.55 \times 10^4$)로 좁아 작은 그레디언트가 0으로 언더플로우되기 쉽습니다. `BF16`(지수부 8비트, FP32와 동일 범위)에서 `FP16`으로 폴백할 때는 손실에 큰 상수를 곱해 역전파한 뒤 옵티마이저 스텝 전에 되돌리는 `GradScaler`를 함께 켜야 학습 발산을 막을 수 있습니다.
- **이종 클러스터 (Heterogeneous Cluster)**: 하나의 분산 학습 잡 안에 서로 다른 GPU 세대(예: H100 + A100, Ada + Volta)나 서로 다른 CUDA/NCCL 버전의 노드가 섞여 있는 구성입니다. 단일 랭크만 검사하면 통과하더라도 집합 통신 단계에서 랭크 간 DType 불일치로 즉시 장애가 납니다.

---

## 2. 발생하는 문제와 SynOP의 해결 방향

실제 멀티 GPU·멀티 클러스터 환경에서 DType 충돌은 크게 5가지 패턴으로 터집니다.

1. **Volta/Turing·구형 Apple Silicon에서 `BF16` 실행**: `sm_70`/`sm_75`와 Apple M1/M2는 하드웨어 네이티브 `BF16` 명령이 없어 커널 실행 시 `CUDA_ERROR_INVALID_PTX`가 발생하거나 느린 소프트웨어 에뮬레이션으로 떨어집니다.
2. **Ampere/CDNA2에서 `FP8` 요청**: `sm_80`(A100)과 AMD MI250(`gfx90a`)은 `FP8` 텐서 코어가 없습니다.
3. **하드웨어는 지원하지만 툴킷 버전이 낮은 경우**: Ada(`sm_89`)나 Hopper(`sm_90`)라도 CUDA `< 11.8`이면 `FP8` PTX를 컴파일할 수 없고, Blackwell(`sm_100`/`sm_120`)이라도 CUDA `< 12.8`이면 `NVFP4` 블록 스케일 MMA를 실행할 수 없습니다.
4. **연산은 `FP8`이 되지만 `NCCL < 2.24`인 경우**: NCCL은 `2.24`부터 `ncclFloat8e4m3`/`ncclFloat8e5m2` 집합 통신을 네이티브 지원합니다. 구버전 NCCL에 FP8 텐서를 그대로 넘기면 `ncclInvalidArgument`로 학습이 중단됩니다.
5. **이종 클러스터 랭크 불일치**: 랭크 0(H100)은 `FP8`로, 랭크 1(A100)은 `BF16`으로 각자 폴백해 버리면 `AllGather`/`AllReduce` 바이트 길이가 달라져 교착(deadlock) 또는 메모리 오염이 발생합니다.

SynOP은 이를 커널 실행 직전 **3단계 사전 가드**로 차단합니다.
1. HAL 계층(`crates/synop-hal/src/core/types.rs`)의 `GpuArchProfile`이 SM/ROCm/Metal/CPU 하드웨어 능력을 정확히 식별합니다.
2. `RuntimeSystemProfile`이 `GpuArchProfile`에 실제 호스트의 `toolkit_version`(CUDA/ROCm)과 `nccl_version`(`NcclApiVTable::version_tuple()`)을 결합합니다.
3. `DTypeCompatibilityResolver`(`crates/synop-dist/src/dtype_compat.rs`)가 단일 랭크(`resolve_rank`, `resolve_nvfp4`) 또는 전체 클러스터(`negotiate_cluster_dtype`)에 대해 **연산 DType과 통신 와이어 DType을 분리 판정**하고, `AutoFallback` 또는 `StrictError` 정책에 따라 안전하게 확정합니다.

---

## 3. 핵심 구조

:::cards
- **RuntimeSystemProfile** | `GpuArchProfile`(SM·ROCm·Metal·CPU) + `toolkit_version`(CUDA/ROCm) + `nccl_version`을 하나의 불변 지문으로 캡슐화
- **연산·통신 분리 판정 (`resolve_rank`)** | 연산 DType(`resolved_compute`)과 집합 통신 와이어 DType(`resolved_collective_wire`)을 독립 검증해 `NCCL < 2.24`에서도 연산은 FP8·통신은 BF16으로 안전 분리
- **이종 클러스터 협상 (`negotiate_cluster_dtype`)** | 모든 랭크 프로파일을 순회해 전체 클러스터의 최대 공약 DType을 산출하고 `bottleneck_rank`와 `DTypeConflictReason`을 진단 리포트로 반환
- **DType-무관 메모리 재배치 커널** | `tensor_core_cpu.rs`의 `permute_nd`·`slice_dim`·`cat_dim`·`index_select`와 `synop-dist` 통신 버퍼가 `elem_bytes`·`input.dtype()`으로 동적 동작해 `BF16`/`FP16` 통과 보장
:::

```mermaid
flowchart TD
    REQ["요청 DType (BF16 / FP8 / NVFP4 / FP64)"]:::copper --> PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    PROF --> COMP{"하드웨어 + 툴킷 연산 지원?"}:::teal
    COMP -- "지원" --> WIRE{"NCCL/집합통신 와이어 지원?"}:::teal
    COMP -- "미지원" --> POL1{"Fallback 정책"}:::slate
    POL1 -- "AutoFallback" --> FB1["안전 폴백 (BF16→F16+GradScaler / FP8→BF16 / F64→F32)"]:::teal
    POL1 -- "StrictError" --> ERR["커널 실행 전 즉시 에러 차단"]:::slate
    WIRE -- "지원" --> OK["확정 (resolved_compute == resolved_wire)"]:::copper
    WIRE -- "NCCL < 2.24" --> SPLIT["분리 확정 (연산 FP8 / 와이어 BF16)"]:::copper
    FB1 --> CLUST["이종 클러스터 negotiate_cluster_dtype (전체 랭크 최대 공약 + bottleneck_rank)"]:::copper
    OK --> CLUST
    SPLIT --> CLUST
```

---

## 4. 기존 방식과 차이

:::compare
- **일반 프레임워크 (암묵적 실패)** | `dtype=torch.float8_e4m3fn`이나 `bfloat16`을 지정한 뒤 커널 런치·NCCL 호출 시점에 `CUDA_ERROR_INVALID_PTX`·`ncclInvalidArgument`로 뒤늦게 크래시. 이종 클러스터에서는 랭크별 임의 폴백으로 통신 행(hang) 위험.
- **SynOP `DTypeCompatibilityResolver`** | 커널·통신 실행 전에 `GpuArchProfile × CUDA × NCCL`을 교차 검증해 연산·와이어 DType을 분리 확정. `BF16→F16` 폴백 시 `recommend_grad_scaler=true` 플래그와 `bottleneck_rank`를 구조화 리포트로 제공.
:::

---

## 5. 실행 흐름

:::steps
1. **랭크별 시스템 프로파일 수집**: 각 랭크에서 `DeviceCapabilitiesSummary`, CUDA/ROCm 툴킷 버전, `NcclApiVTable::probe_and_load()`의 버전 튜플로 `RuntimeSystemProfile`을 생성합니다.
2. **단일 랭크 또는 클러스터 협상 호출**: 단일 노드에서는 `DTypeCompatibilityResolver::resolve_rank(&profile, requested, policy)`를, 이종 멀티 GPU/멀티 노드에서는 `TcpStore`로 모은 프로파일 배열에 `negotiate_cluster_dtype(&profiles, requested, policy)`를 호출합니다.
3. **정책 적용 및 `GradScaler` 연동**: `StrictError`에서 불일치가 발견되면 학습 시작 전 즉시 중단합니다. `AutoFallback`에서는 `report.resolved_compute`로 모델 연산 정밀도를, `report.resolved_collective_wire`로 `FSDP2`/`Ring`/`AllToAll` 통신 버퍼 정밀도를 설정하고, `report.recommend_grad_scaler == true`이면 손실 스케일러를 활성화합니다.
4. **관련 개념서 연결**: 양자화 포맷(FP8·NVFP4·Q4_0)의 비트 구조는 [양자화와 Philox 결정론](quantization-and-philox-determinism.html)에서, 이 가드가 보호하는 5D/도메인 분산 통신 구조는 [분산 병렬화와 DeviceMesh · FSDP2](distributed-parallelism-and-fsdp2.html)에서 이어서 확인할 수 있습니다.
:::

---

## 6. 현재 제약과 주의점

- **실기 이종 GPU 하드웨어 검증 범위**: `DTypeCompatibilityResolver`의 9개 세대·이종 클러스터 시나리오와 `BF16`/`FP16` 분산 엔드-투-엔드 실행은 CPU `InProcessCollectiveBackend` 및 프로파일 매트릭스 테스트(`crates/synop-dist/tests/dtype_compat_and_bf16_suite.rs`)로 검증되었습니다. 실제 물리 이종 GPU(예: H100 + A100 동시 장착 노드)에서의 NCCL 실기 테스트는 해당 하드웨어 환경에서 추가 확인이 필요합니다.
- **CPU 커널의 `BF16`/`FP16` 실행 방식**: `synop-compute`의 메모리 재배치 커널(`permute_nd`·`slice_dim`·`cat_dim`·`index_select`)은 모든 바이트 폭을 네이티브 복사하며, `sdpa`·`cascade_merge_lse`는 CPU에서 내부 `F32` 누산 후 원 `dtype`으로 복원합니다. 일부 특수 CPU 커널(`universal_cpu.rs`, `specialized_cpu.rs`, `optim_cpu.rs`)은 여전히 `F32` 전용이므로 GPU 실행 또는 명시적 `cast`가 필요합니다.

---

:::details 구현 명세 (하드웨어·툴킷·NCCL 세대별 DType 호환성 매트릭스)

| 아키텍처 / 백엔드 | `FP16` | `BF16` | `FP8 (E4M3/E5M2)` | `NVFP4` | `FP64` | 미지원 시 기본 폴백 & 진단 코드 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA Volta (`sm_70`) / Turing (`sm_75`)** | O | X | X | X | O | `BF16 → F16` (`HardwareLacksBf16`, `recommend_grad_scaler=true`) |
| **NVIDIA Ampere (`sm_80` / `sm_86`)** | O | O | X | X | O | `FP8 → BF16` (`HardwareLacksFp8`) |
| **NVIDIA Ada (`sm_89`) / Hopper (`sm_90`)** | O | O | O (`CUDA ≥ 11.8`) | X | O | `CUDA < 11.8`: `CudaVersionTooOldForFp8` / `NCCL < 2.24`: 와이어 `BF16` (`NcclVersionTooOldForFp8`) |
| **NVIDIA Blackwell (`sm_100` / `sm_120`)** | O | O | O (`CUDA ≥ 11.8`) | O (`CUDA ≥ 12.8`) | O | `CUDA < 12.8`: `NVFP4 → F8E4M3` (`CudaVersionTooOldForNvfp4`) |
| **AMD ROCm CDNA2 (`MI250`) / CDNA3 (`MI300X`)** | O | O | CDNA3만 O | X | O | CDNA2 `FP8 → BF16` (`HardwareLacksFp8`) |
| **Apple Metal (M1/M2 vs M3/M4)** | O | M3+만 O | X | X | X | `F64 → F32` (`HardwareLacksFp64`), M1/M2 `BF16 → F16` |
| **CPU SIMD (`x86_64` / `aarch64`)** | 브리지 O | 브리지 O | X | X | O | `FP8/NVFP4 → F32` (내부 F32 누산 브리지) |
:::
