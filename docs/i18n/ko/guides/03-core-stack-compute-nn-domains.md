# 03 — 코어 스택: HAL, Compute, 분산, JIT, Autograd, NN 및 도메인

이 매뉴얼은 SynOP 워크스페이스의 **기반(Foundation)부터 레이어 3까지** — 순수 Rust 기반의 수치 연산, 하드웨어, 컴파일러, 신경망, 과학 AI 코어를 상향식으로 안내합니다. `synop-dtype`에서 `synop-3d`까지 모든 크레이트는 **외부 런타임 의존성 제로**로 컴파일되며, 하드웨어 경계 위의 모든 계층에서 `#![forbid(unsafe_code)]`를 강제합니다.

---

## 1. 왜 엄격한 비순환(Acyclic) 계층 스택인가?

대부분의 ML 프레임워크는 시간이 지나면서 옵티마이저가 분산 훅을 임포트하고, 모델이 원시 CUDA API를 직접 호출하며, 직렬화가 Python pickle을 끌어오는 얽힌 의존성 그래프로 비대해집니다. SynOP은 상향식 6개 계층에 걸쳐 **엄격한 비순환 방향 그래프(DAG)**를 강제합니다.

```
Foundation (no_std, 0 crates):  synop-dtype  ──▶  synop-opschema (+ synop-xtask codegen)
                                      │
Layer 0 (Hardware & OS PAL):     synop-hal  (CPU SIMD, CUDA, ROCm, Metal, Vulkan, TPU, OOT)
                                      │
Layer 1 (Kernels & Allocator):   synop-compute  (CachingAllocator, DenseTensor, Fused Ops)
                                      │
Layer 1.5 (Scale & Compile):     synop-dist (Mesh/DTensor/FSDP2)   │   synop-graph (SSA JIT/AOT)
                                      │                                       │
Layer 2 (Math & Safe IO):        synop-tensor (Linalg/Sparse)      │   synop-io (Safetensors/GGUF)
                                      │
Layer 3 (Differentiation & NN):  synop-autograd ──▶ synop-nn ──▶ synop-vision / synop-audio / synop-3d
```

이 원칙은 세 가지 엔지니어링 불변식으로 즉각적인 이점을 제공합니다.

1. **순환 재빌드 제로 및 고속 CI**: `synop-nn`의 트랜스포머 블록을 수정해도 `synop-hal`이나 `synop-compute`는 절대 재컴파일되지 않습니다.
2. **임베디드 및 `#![no_std]` 이식성**: `synop-dtype`과 `synop-opschema`는 힙 할당기나 `libm` 없이도 베어메탈 마이크로컨트롤러, WebAssembly, 게임 엔진에서 동작합니다.
3. **컴파일 타임 안전성 경계**: 하드웨어 `unsafe`는 `synop-hal`과 저수준 커널 런치 브리지 내부에만 격리되며, 수치 타입, 오토그래드 테이프, 옵티마이저, 신경망 레이어는 100% 안전한 Rust로 작성됩니다.

---

## 2. 기반 계층 (`synop-dtype` 및 `synop-opschema`)

### 2.1 `synop-dtype`: 33종의 `ScalarDType` 및 `StorageFormat`

`synop-dtype`은 **논리적 원소 표현**과 **물리적 버퍼 패킹**을 분리합니다. 모든 텐서는 8바이트 `StorageFormat` 열거형(`Dense(ScalarDType)`, `BlockQuantized(QuantScheme)`, `PackedSubByte(CompactFloatSpec)`, `BitPacked1`, `CustomFloat`, 또는 `0x8000..=0xFFFF` 범위의 외부 포맷용 `CustomQuant(CustomQuantId)`)을 보유합니다.

#### 33종의 바이트 주소 지정 가능 `ScalarDType` (1바이트 NonZero 니치 열거형)

| 그룹 | 구체 변형 | 바이트 폭 | 주요 활용 사례 |
| :--- | :--- | :---: | :--- |
| **표준 및 확장 부동소수점** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | LLM 활성화·가중치용 `BF16`, 마스터 가중치·누산·3D 좌표용 `F32`(`GATE-07`), 강성 ODE 및 과학 PDE용 `F64`/`F128` |
| **복소수** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | 스펙트럼 합성곱(`SpectralConv1d`/`2d`), FFT/STFT 오디오 프론트엔드, 푸리에 신경 연산자(`Fno2dBlock`) |
| **9종 FP8 포맷** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Hopper/Blackwell/MI300 FP8 텐서 코어, 지연 amax 스케일링, OCP Microscaling 블록 지수 |
| **불리언 및 정수** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | 마스크, 토큰 ID, CSR/COO 희소 인덱스, Philox 카운터, 양자화 페이로드 |
| **아핀 양자화 정수** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | 전통적인 텐서별/채널별 INT8 추론 및 INT32 누산기 스테이징 |
| **서브바이트 및 패킹** *(`StorageFormat` 경유)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1` | 0.5B / 1비트 | Blackwell NVFP4/MXFP4 가중치(바이트당 2원소) 및 64비트 워드 패킹 `BitPackedWord` SNN 스파이크 트레인(64스파이크당 8바이트) |

#### 실전에서 올바른 FP8 포맷 선택하기

- **`F8E4M3FN`** (지수 4비트, 가수 3비트, 최댓값 `448.0`, Inf 없음): NVIDIA Hopper/Blackwell에서 **순전파 활성화와 가중치의 기본 선택지**입니다. 더 높은 가수 정밀도로 모델 퍼플렉시티를 보존합니다.
- **`F8E5M2`** (지수 5비트, 가수 2비트, 최댓값 `57344.0`, IEEE Inf/NaN 지원): **역전파 그래디언트(`dY`, `dX`)의 기본 선택지**입니다. 그래디언트는 동적 범위가 여러 자릿수에 걸쳐 넓어 가수 1비트보다 언더플로가 수렴에 훨씬 더 치명적입니다.
- **`F8E8M0FNU`** (부호 없는 지수 8비트, 가수 0비트, 순수 2의 거듭제곱 스케일 `2^(e-127)`): OCP Microscaling(`MXFP4`, `MXFP6`, `MXFP8`)의 **공유 블록 지수**입니다. `E8M0` 곱셈은 하드웨어에서 시프트 전용 지수 덧셈으로 처리됩니다.
- **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`**: AMD CDNA3(MI300) 및 Graphcore/Gaudi FP8 유닛이 요구하는 음의 영(-0) 제거 변형입니다(`Fp8Codec`은 9종 포맷 전체에 분기 없는 8레인 SWAR NaN 검사를 제공합니다).

#### 26가지 블록 양자화 방식(`QuantScheme`)과 메모리 계산 공식

SynOP은 세 가족으로 구성된 **26종의 일급 `QuantScheme`**을 제공하며, 각 방식은 컴파일 타임 `QuantBlockSpec`과 `BlockAlignmentGuard`(정렬되지 않은 슬라이스가 블록 경계를 넘어 읽기 전에 즉시 실패하도록 보장)로 보호됩니다.

| 계열 | 방식 (`QuantScheme`) | 블록 기하 (`원소 → 바이트`) | 실효 비트/가중치 | 7B 파라미터 RAM | 70B 파라미터 RAM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF 인라인** (13) | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18B (`F16` 스케일)<br>`Q4_K`: 256 → 144B (`F16`+6b)<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B (`F16` 스케일) | `Q4_0`: 4.50 bpw<br>`Q4_K`: 4.50 bpw<br>`Q6_K`: 6.56 bpw<br>`Q8_0`: 8.50 bpw | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX & NVFP4** (6) | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + `F32` 텐서 스케일 | `MXFP4`: 4.25 bpw<br>`NVFP4`: 4.50 bpw<br>`MXFP6`: 6.25 bpw | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **가중치 전용 및 삼진** (7) | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32B (2단계 스케일)<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B (삼진) | `NF4`: ~4.13 bpw<br>`AWQ/GPTQ`: ~4.25 bpw<br>`BitNet158`: ~2.25 bpw | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |

> **공식**: `Total Bytes = (NumParams / block_elements) * (data_block_bytes + per_block_scale_bytes)`. `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)`를 호출하면 런타임 오버헤드 없이 오버플로 검사와 정렬 검증이 완료된 크기를 계산할 수 있습니다.

`synop-dtype`은 또한 결정론적 카운터 기반 **`PhiloxRng` / `Philox4x32`**(CPU 스레드와 GPU 워프 전반에서 동일한 스트림 생성)와 API 경계에서 `NaN`/`Inf`를 거부하는 제로 비용 도메인 뉴타입(**`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`**)을 제공합니다.

### 2.2 `synop-opschema` 및 6개 언어 SSOT 코드 생성

`synop-opschema`는 14개 16진수 대역 도메인에 걸친 **63개 코어 연산자** 전체를 64바이트 캐시라인 정렬 `.rodata` 테이블(`CORE_OP_TABLE`)과 7 KiB O(1) 조회 테이블(`CORE_OP_SLOTS`)에 고정하여 **힙 할당 제로 및 `.init_array` 시작 비용 제로**를 달성합니다. 모든 `OpDescriptor`는 다음을 선언합니다.
- 고정 비트 **`OpFlags(u64)`** (`PURE`, `POINTWISE`, `FP32_COORD_REQUIRED` 등) — 컴파일 타임에 알 수 없는 비트가 없음을 검증합니다.
- **`FiveAxisNumericPolicy`** (누산 dtype, 정밀도 정책, 비정규화 수 모드, SDPA 백엔드 선호도, 좌표 FP32 고정).
- ARM64 TBI/MTE 안전 `SymDim`을 사용하는 스택 기반 **`infer_meta_fn`** 형상·dtype·레이아웃 추론.

`CORE_OP_TABLE`이 단일 진실 공급원(SSOT)이므로 **`synop-xtask codegen`**은 `generated/` 아래에 **6개 언어**(Rust, Python, TypeScript, C99/C++20, C#, Java/Kotlin)용으로 동기화된 연산자 테이블, 오피코드, 플래그 비트마스크를 생성합니다. 모든 PR 전에 드리프트가 없는지 다음 명령으로 검증합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
```

---

## 3. 레이어 0 — 하드웨어 및 OS 추상화 (`synop-hal`)

`synop-hal`은 모든 CPU, GPU, TPU 및 커스텀 가속기를 균일한 트레이트 표면(`HardwareDevice`, `DeviceBuffer`, `ExecutionStream`, `CompiledKernel`)으로 통합하며, **컴파일 타임 벤더 SDK 링크가 전혀 없습니다**. 모든 드라이버(`libcuda.so`, `libamdhip64.so`, `libtpu.so`, Metal, Vulkan)는 `DynamicLib`을 통해 런타임에 동적으로 탐색됩니다.

### 3.1 13행 크로스 플랫폼 OS PAL (`synop-hal::pal`)

SynOP은 엄격한 방화벽을 강제합니다: **`synop-hal::pal` 외부에는 `#[cfg(target_os)]` 속성이 단 하나도 존재하지 않습니다**. Linux, Windows, macOS 간의 모든 운영체제 차이는 13행 플랫폼 추상화 계층(`OsPal`)으로 흡수되어 상위 계층이 OS에 완전히 무관하게 유지됩니다.

| PAL 행 | 추상화 | Linux / macOS / Windows 보장 사항 |
| :--- | :--- | :--- |
| **1–2. 가상 메모리 및 `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | 페이지 정렬 예약·커밋 및 Safetensors/GGUF 가중치용 제로 카피 읽기 전용 파일 매핑 |
| **3. 대형 페이지 / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | 수 GB 버퍼에서 TLB 미스를 줄이기 위해 투명 대형 페이지(`MADV_HUGEPAGE` / Large Pages)를 권고 |
| **4. W^X JIT 페이지** | `WxCodeBuffer` | `RW`로 할당하고 기계어를 기록한 뒤 I-캐시를 플러시하고 `RX`로 전환 — 쓰기와 실행 권한을 동시에 부여하지 않음(macOS Apple Silicon 및 강화 Linux 필수 요건) |
| **5. 스레드 친화도 및 NUMA** | `NumaNodeId`, `NumaSlabAllocator` | 소켓 간 QPI/UPI 스톨을 피하기 위해 워커 스레드와 슬랩을 로컬 NUMA 소켓에 고정 |
| **6. 동적 드라이버 로더** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | 정제된 검색 경로로 런타임 `dlopen`/`LoadLibraryW` 수행 — 컴파일 타임 CUDA/ROCm/TPU 링크 제로 |
| **7. 심볼 해석** | `SymbolResolver`, `RawSymbolPtr` | `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64`, `libtpu`용 타입 안전 vtable 로딩 |
| **8. 포크 안전성** | `ForkEpochStamp` (`ForkGuard`) | 프로세스 PID + 포크 세대를 기록하여 POSIX `fork()`를 감지하고, 자식 프로세스가 상속된 GPU 컨텍스트나 뮤텍스를 오염시키기 전에 즉시 실패 처리 |
| **9. 단조 시계** | `monotonic_now_ns` | SLA 추적 및 프로파일링용 크로스 플랫폼 나노초 단조 시계 |
| **10. IPC 핸들 전송** | `OsPal` IPC 프리미티브 | 분리(disaggregated) 서빙 및 다중 GPU 콜렉티브를 위해 워커 프로세스 간 CUDA/Vulkan/SHM 메모리 핸들 전달 |
| **11. 경로 보안** | `PathNormalizer` | `..` 순회, 심볼릭 링크 탈출, 절대 경로 덮어쓰기를 차단(샤드 체크포인트용 ZIP-slip 방화벽) |
| **12–13. 하드웨어 및 환경 프로브** | `IsaCapabilityProbe`, `OsPal` 환경 가드 | 안전한 CPUID / sysctl 기능 탐지 및 스레드 안전 환경 변수 조회 |

### 3.2 병렬 CPU 백엔드 (OpenMP 제로)

`fork()` 경계에서 교착 상태를 일으키거나 Python 휠과 충돌하기 쉬운 `libgomp`나 `libiomp5`를 링크하는 대신, `synop-hal::cpu`는 다음을 직접 구현합니다.
- **`CpuWorkStealingPool`**: OpenMP 런타임 의존성이 전혀 없는 영속 락프리 Chase-Lev `WorkStealingDeque` 스레드 풀.
- **`IsaCapabilityProbe` 및 `SimdKernelVTable`**: 런타임 CPU 기능 감지를 통해 명시적 **AVX2+FMA+F16C**, **AVX-512**, **ARM NEON** 또는 **스칼라** 마이크로커널과 멀티코어 **BLIS 6×16 `blis_gemm_f32`**, 양자화 GEMV로 디스패치합니다.
- **`DenormalGuard`**: 장기 학습 중 비정규화 부동소수점(subnormal float)으로 인한 100배 성능 저하를 방지하는 RAII MXCSR FTZ/DAZ 가드.
- **`NumaSlabAllocator`**: `THP_THRESHOLD_BYTES` 이상에서 투명 대형 페이지 승격을 지원하는 NUMA 고정 슬랩 할당기.

### 3.3 가속기 프로파일 및 통합 24바이트 `HalEventToken`

| 백엔드 | 하드웨어 지원 범위 | `synop-hal::accel`의 핵심 기능 |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta, Ampere, Ada, Hopper, Blackwell DC `SM100`, Blackwell Workstation `SM120`) | 런타임 `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft`, Hopper **`wgmma`** 및 Blackwell **`tcgen05` + TMEM** 프로파일(`GpuArchProfile`), 캡처 중 할당기 에일리어싱을 막는 프라이빗 풀 VA 격리 기반 **`CudaGraphService`**, **`CudaVmmService`** 가상 메모리 및 **`CudaGreenContextCarveout`** SM 파티셔닝 |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | 동적 `libamdhip64` + `libhiprtc` JIT 컴파일(`HiprtcCompiler`), FNUZ FP8 네이티브 지원 |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | **UMA 4계층 제로 카피** 호스트/GPU 공유 버퍼, 3계층 AOT Metallib 캐싱, `MTLSharedEvent` 동기화 |
| **Vulkan 1.3 Compute** | 크로스 벤더 데스크톱, Android, 임베디드 GPU | SPIR-V 컴퓨트 셰이더, 스토리지 버퍼, 세밀한 비동기 큐용 **`VkFence` 및 Timeline Semaphore** |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | 직접 OpenXLA **PJRT C API**(`libtpu.so` / `PJRT_PLUGIN_PATH`) — `PjrtProgram` 버퍼를 네이티브로 컴파일·실행 |
| **엣지 NPU 및 OOT** | 커스텀 NPU, 뉴로모픽 칩 | 개방형 **`HalDeviceRegistry`**(`DeviceKind::OOT_BASE`)를 통해 외부 벤더가 SynOP 코어를 수정하지 않고 디바이스를 등록 가능 |

크로스 디바이스 동기화는 **`HalEventToken`**을 사용합니다. `(device, stream_id, stream_gen, event_id, flags)`를 담은 정확한 **24바이트 제로 패딩 POD** 구조체이므로 CUDA 스트림, Metal 큐, CPU 워커가 뮤텍스 없이 버퍼 소유권을 안전하게 주고받을 수 있습니다.

---

## 4. 레이어 1 및 레이어 1.5 — Compute, 분산 및 그래프 JIT

### 4.1 `synop-compute`: 어텐션, 양자화 GEMM 및 시계열 스캔

`ComputeContext`는 `ExecutionStream`, 디바이스 독립적인 2의 거듭제곱 기반 **`CachingAllocator`**(RAII `PooledBuffer` 반환), 캐시된 `CudaBlasService` 핸들, NVRTC 커널 캐시를 하나로 묶습니다.

#### 어텐션 커널 카탈로그

| 커널 진입점 | 최적 용도 | 동작 원리 |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | 표준 학습 및 프리필 | `resolve_flash_attention_version`을 통해 FA1/FA2 타일드, FA3 Hopper `wgmma`(`flash_attn_fa3_hopper_wgmma_bf16`), 또는 FA4 Blackwell `tcgen05`(`flash_attn_fa4_blackwell_tcgen05_bf16`)를 자동 선택합니다. |
| `flash_attn_varlen` | 패킹된 가변 길이(ragged) 배치 | 누적 `cu_seqlens` 오프셋을 사용한 제로 패딩 가변 길이 어텐션입니다. |
| `paged_attention_splitk` | 장문 컨텍스트 디코딩 | 비연속 물리 페이지에 걸친 긴 KV 시퀀스를 스레드블록 단위로 분할 처리하여 KV 단편화를 제거합니다. |
| `absorbed_mla_paged_attention` | DeepSeek V2/V3/V4 MLA | `W_UK`/`W_UV`를 Q/O 투영에 흡수하여 압축된 잠재 `c_KV` 페이지 위에서 직접 어텐션을 수행합니다(KV 메모리 4–16배 절감). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | 단일 패스에서 인과 프리픽스 + 양방향 블록 마스크(`BlockDiffMaskTag`)를 지원합니다. |
| `msa2_shared_kv_sparse_attn_fwd` | 초장문 희소 컨텍스트 | 공유 압축 KV 페이지 위에서 2단계 top-k 블록 선택(`msa2_exp_free_block_score_topk`)을 수행합니다. |
| `cascade_merge_lse` | 프리픽스 캐싱 및 Ring CP | 공유 프리픽스 + 고유 서픽스 또는 분산 청크 간의 정확한 log-sum-exp(`LSE`) 어텐션 출력을 병합합니다. |

#### 양자화 GEMM 및 코어 프리미티브
- 네이티브 텐서 코어 경로: `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul`(26종 `QuantScheme` 전체), `quantized_linear_q4_0`.
- 완전한 원소별·브로드캐스트·정규화·활성화 스위트: `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.

#### 시계열 및 시퀀스 스캔
1. **순차 융합 스캔 (`ssm_scan` / `ssm_scan_bwd`)**: 초장문 시퀀스에서 `O(log T)` 메모리를 달성하는 이항 리볼브(Binomial Revolve) 활성화 체크포인팅을 지원합니다.
2. **작업 효율적 `parallel_associative_scan`**: 선형 시간 시퀀스 모델인 **Mamba-2 SSD**, **Gated DeltaNet**, **RWKV-7**, `linear_attention_recurrence`, 그리고 테스트 시점 학습(TTT)용 **`ttt_linear_inner_step`**을 구동합니다.
3. **`log_semiring_dp_scan`**: CTC, RNN-T, CRF 정렬 손실을 위한 수치 안정 로그 공간 동적 프로그래밍입니다.

### 4.2 `synop-dist`: `DeviceMesh`, `DTensor` 및 조합 가능한 N차원 병렬화

`synop-dist`는 런타임에 `libnccl.so.2`를 동적 로드(`NcclCollectiveBackend`, 결정론적 단일 호스트 테스트용 `InProcessCollectiveBackend` 포함)하며, PyTorch 2.x 스타일의 **N차원 `DeviceMesh`**(`init_device_mesh`, `submesh`, `flatten`)와 **`DTensor`**(`Placement::Shard(dim)`, `Placement::Replicate`, `Placement::Partial`)를 제공합니다.

#### 어떤 병렬화 전략을 선택해야 할까요?

| 전략 | SynOP 프리미티브 | 샤딩 대상 | 통신 패턴 | 선택 기준 |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | 전체 GPU에 걸친 가중치, 그래디언트, 옵티마이저 상태 | AllGather(순전파) + ReduceScatter(역전파), 3레인 중첩 | 각 레이어가 GPU 1장에 올라가는 1–8노드 7B–70B 모델의 기본 시작점 |
| **HSDP (2D)** | 2D `("replicate", "shard")` 메시 위의 `fully_shard` | 노드 내 샤딩, 노드 간 복제 | 고속 NVLink AllGather/RS + 주기적 노드 간 AllReduce | 노드 간 InfiniBand/Ethernet이 노드 내 NVLink보다 느린 다중 노드 클러스터 |
| **텐서 병렬 (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | 각 행렬 곱의 히든 차원 | 트랜스포머 레이어당 AllReduce 2회(고대역폭 요구) | 단일 레이어나 KV 캐시가 GPU 1장을 초과하거나, 저지연 서빙을 위해 NVLink GPU들에 디코딩을 분산해야 할 때 |
| **시퀀스 병렬 (SP)** | 정규화/드롭아웃에서 TP와 조합 | TP 행렬 곱 바깥의 시퀀스 차원 | TP의 AllReduce를 ReduceScatter + AllGather로 대체 | 학습 중 복제되는 활성화 메모리를 제거하기 위해 항상 TP와 함께 사용 |
| **컨텍스트 병렬 (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | 어텐션 전반의 시퀀스 차원 | Ring KV P2P 또는 헤드-시퀀스 AllToAll(또는 클립된 희소 프래그먼트) | FlashAttention으로도 활성화가 폭발하는 장문 컨텍스트 학습(`32k–1M+` 토큰) |
| **전문가 병렬 (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | 랭크 전반의 MoE 전문가 | 토큰 AllToAll 디스패치/컴바인 | 64–256명의 전문가를 갖는 희소 MoE 모델(DeepSeek V3/V4, Mixtral, Qwen3-MoE) |
| **파이프라인 병렬 (PP)** | `PipelineSchedule1F1B` | 노드 전반의 레이어(스테이지) | 점대점 활성화/그래디언트 송수신 | 여러 노드에 걸친 100B+ 모델, 노드 간 대역폭이 낮을 때; 버블 오버헤드를 줄이기 위해 마이크로배칭과 결합 |

모든 콜렉티브는 즉각적인 행(hang) 포렌식을 위한 **플라이트 레코더 링 버퍼**와 페이로드에 대한 **SWAR NaN 검사**를 내장하여, 손상된 단일 랭크가 AllReduce 전체를 조용히 오염시키지 못하게 차단합니다.

#### 빠른 `DeviceMesh` + `DTensor` 샤딩 예제 (Python)

```python
import synop
from synop import dist

# Create a 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across the "tp" axis -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```

### 4.3 `synop-graph`: SSA IR, 퓨전 및 `SYNPAOT3` 바이너리 캐시

`synop-graph`는 동적 트레이스(`GraphTracer`)를 아레나 할당 **SSA IR (`IrGraph`)**로 변환하고 결정론적인 4단계 최적화 파이프라인을 실행합니다.

1. **정리 (`dce_pass` 및 에포크 범위 `cse_pass`)**: 죽은 노드를 제거하고, 활성화 체크포인트 에포크를 절대 가로질러 병합하지 않으면서 순수 부분식을 중복 제거합니다.
2. **연산자 퓨전 (`fusion_pass` 및 `general_fusion_pass`)**: 메모리 대역폭 병목 체인(`FusedAddRmsNorm`, `FusedBiasAct`, 범용 `FusedRegionIr` 마이크로연산 DAG)을 단일 커널 런치로 통합하여 중간 활성화 값을 레지스터/SRAM에 유지합니다.
3. **정적 메모리 계획 (`MemoryPlanner` + `PointsToAliasDb`)**: 선형 스캔 최적 적합 할당으로 모든 SSA `ValueId`를 재활용 물리 `StorageLoc::Slot(i)`에 배정한 뒤, **WAW/WAR 슬롯 중첩 해저드가 0건**임을 증명합니다(`PointsToAliasDb::verify_hazard_free()`).
4. **계층형 실행 및 `SYNPAOT3` 캐싱 (`TieredJitEngine`)**:
   - **Tier 0 / Tier 1**: `GuardKey7Layer` 형상·dtype·디바이스 가드(`SymbolicGuardCache`)를 갖춘 인터프리트 즉시 실행 및 트레이스 SSA 리플레이.
   - **Tier 2 (컴파일 JIT)**: 융합 CUDA NVRTC 커널 + `CudaGraphService` 캡처·리플레이(`GraphExecutor`), 또는 네이티브 x86_64 AVX2 W^X JIT 기계어(`emit_x86_64_avx2_kernel`) 생성.
   - **Tier 3 (`JitTier::Tier3AotFrozen`)**: 자체 검증 **`SYNPAOT3`** 바이너리 번들(매직 `SYNPAOT3` + 체크섬 + 직렬화된 `IrGraph` + 사전 컴파일된 타깃 아티팩트)을 내보내고 로드하여 프로덕션 프로세스가 **JIT 워밍업 지연 제로**로 즉시 기동합니다.

---

## 5. 레이어 2 — 독립 텐서 수학 및 제로 피클(Zero-Pickle) I/O

### 5.1 `synop-tensor`: 배치 선형대수 및 희소 포맷

`synop-tensor`는 오토그래드와 NN 아래에 깔끔하게 분리되어 있어 과학 솔버와 데이터 파이프라인이 학습 코드를 끌어오지 않고도 밀집·희소 선형대수를 사용할 수 있습니다.
- **밀집 BLAS 및 Einsum**: `einsum`(`EinsumSpec`), FP8/MX `scaled_mm`, MoE `grouped_mm`.
- **배치 선형대수** (CPU 및 `cuSOLVER` 기반 `ExactDecompositionEngine`, `KrylovIterativeSolver`, `RandomizedSpectralEngine`): **Cholesky**, **SVD**, 대칭 **`eigh`**, **LU / QR / 삼각 `solve`**, 행렬 지수(**`expm`**), 그리고 `Muon` 옵티마이저를 뒷받침하는 5스텝 **Newton-Schulz 직교화**(`muon_newton_schulz_5`).

#### 희소 포맷 선택 가이드

| 포맷 | 구조체 | 최적 워크로드 | 핵심 연산 |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | 행 슬라이스 SpMV/SpMM, GNN 메시지 전달, 온라인 서브그래프 조회 | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU 및 GPU) |
| **CSC** | `CscMatrix` | 열 우선 희소 풀이 및 CSR 그래프의 전치 뷰 | 열 개더, 희소 LU/Cholesky 인수 |
| **COO** | `CooMatrix` | 점진적 그래프 구성 및 엣지 리스트 수집 | CSR/CSC로의 고속 정렬·병합, `SDDMM` |
| **BSR** | `BsrMatrix` | 블록 희소 어텐션 및 2:4 / 16×16 텐서 코어 구조적 프루닝 | 블록 타일 `SpMM` 및 `SDDMM` |

`synop-tensor::sparse_spatial`은 또한 `synop-3d`와 기하학적 GNN이 직접 사용하는 공간 인덱싱 프리미티브(**`knn_search`**, **`ball_query`**, **`radius_search`**, **`farthest_point_sampling`**)를 제공합니다.

### 5.2 `synop-io`: 제로 피클 체크포인트 및 교착 없는 DataLoader

**Pickle이 엄격히 금지되는 이유**: PyTorch `.pt`/`.pth` 파일은 역직렬화 중 `pickle.loads()`를 통해 임의의 Python 바이트코드를 실행합니다. 이는 치명적인 공급망 원격 코드 실행(RCE) 벡터이며 Rust/C++/모바일 런타임에서는 애초에 사용할 수 없습니다. `synop-io`는 제로 카피 **`MmapFile`**로 뒷받침되는 **순수 바이너리·헤더 검증 포맷만** 지원합니다.
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`): 범위 검사된 헤더 파싱, 정확한 바이트 오프셋 검증, 선택적 유한성 검사.
- **GGUF v3** (`GgufFile`, `GgufWriter`): 중간 역양자화 복사 없이 mmap에서 직접 `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`를 읽고 쓰는 네이티브 리더·라이터.
- **교착 없는 DataLoader (`ParallelDataLoader` / `BatchPrefetchIter`)**: 결정론적 에포크 셔플링(`SamplerKind`), 유계 락프리 프리페치 큐, 조기 루프 탈출이나 `Ctrl-C`에서도 워커 스레드가 절대 멈추지 않는 깔끔한 드롭 시맨틱을 제공합니다.

---

## 6. 레이어 3 — 오토그래드, 옵티마이저, 신경망 블록 및 과학 도메인

### 6.1 `synop-autograd`: 4가지 미분 모드 선택 가이드

| 모드 | API 진입점 | 비용 특성 | 선택 기준 |
| :--- | :--- | :--- | :--- |
| **1. 역방향 모드 테이프** | `Tape`, `TrackedTensor`, `GradStore` | `N`개 파라미터에 대한 스칼라 손실 역전파 `O(1)` | 표준 딥러닝(`N ≫ 1` 입력, 스칼라 손실 1개); 깊은 네트워크에서는 `synop-graph` 활성화 체크포인팅과 결합 |
| **2. 순방향 모드 Dual / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | 입력 방향당 `O(1)`; `N×N` 헤시안을 만들지 않고 정확한 2차 `H·v` 계산 | 적은 입력 / 많은 출력, Newton-CG·자연 그래디언트용 정확한 헤시안-벡터 곱, `k`차 방향 미분 |
| **3. 음함수 정리 (IFT)** | `ImplicitIftSolver` | 순전파 솔버 반복 횟수와 무관한 `O(1)` 메모리 | Deep Equilibrium Models(DEQ), 미분 가능 볼록/QP 레이어, 고정점 물리 솔버(`f(x*, θ) = 0`) |
| **4. 연속 시간 Neural ODE 수반** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | 연속 시간 `[t0, t1]` 전체에 대해 `O(1)` 메모리 | 연속 정규화 플로우, 플로우 매칭 궤적, 불규칙 시계열, 물리 정보 신경망(PINN) |

### 6.2 내장 옵티마이저 12종 전체 (`VerifiedGrads` 안전성 포함)

모든 옵티마이저는 `Optimizer`를 구현하며 **`step_verified(VerifiedGrads<'_>)`**를 지원하여 어떤 그래디언트에든 `NaN`이나 `Inf`가 포함되면 파라미터 오염을 거부합니다(`GradScaler`, `GradAccumulator`, `clip_grad_norm_`, 그리고 `CosineWarmupScheduler`와 `OneCycleLR`을 포함한 9종 LR 스케줄러로 보완됩니다).

| 옵티마이저 | 파라미터당 메모리 | 핵심 메커니즘 | 최적 활용 사례 |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (모멘텀) | Heavy-ball / Nesterov 모멘텀 | 비전 CNN(ResNet/ConvNeXt), RL 정책 베이스라인, 날카로운 일반화 |
| **`Adam`** | 2× (`m`, `v`) | 적응형 1차·2차 모멘트(결합 L2) | 소형 모델, 빠른 프로토타이핑, RL 크리틱 |
| **`AdamW`** | 2× (`m`, `v`) | 분리된 가중치 감쇠 | 트랜스포머, 임베딩, 편향, 정규화 레이어의 **범용 기본값** |
| **`Muon`** | 1× (모멘텀) | 5스텝 Newton-Schulz 스펙트럼 직교화(`muon_newton_schulz_5`) | LLM/ViT 사전학습의 **2D 히든 가중치 행렬**(AdamW 대비 빠른 수렴과 낮은 메모리; 1D 정규화/임베딩은 AdamW와 병행) |
| **`Lion`** | 1× (`m`) | 부호 기반 모멘텀 업데이트 | 대배치 비전·디퓨전 학습; 옵티마이저 상태 RAM을 절반으로 절감 |
| **`Lbfgs`** | `2m` 이력 | 준뉴턴 제한 메모리 곡률 | PINN, 음함수 물리 레이어, 소규모 파라미터 과학 피팅 |
| **`Adafactor`** | `O(√N)` 인수분해 | 행/열 인수분해 2차 모멘트 | 단일 GPU 초저메모리 LLM 파인튜닝 |
| **`RMSprop`** | 1× (`v`) | 제곱 그래디언트 지수 이동 평균 | RNN, 비정상(non-stationary) 온라인 RL 가치 헤드 |
| **`Adagrad`** | 1× (`v`) | 누적 제곱 그래디언트 스케일링 | 희소 임베딩 및 추천 테이블 |
| **`Adadelta`** | 2× | 단위 일관 이동 윈도우 업데이트 | 학습률 설정 없는 레거시 시퀀스 모델 |
| **`RAdam`** | 2× (`m`, `v`) | 분산 교정 초기 스텝 | 스케줄 튜닝 비용이 큰 워밍업 없는 트랜스포머 실행 |
| **`NAdam`** | 2× (`m`, `v`) | Adam과 Nesterov 룩어헤드 결합 | 매끄러운 테이블/NLP 태스크에서의 빠른 수렴 |

#### 구체적인 학습 스텝 예제 — Python (`synop.autograd` + `synop.nn`)

```python
import synop
from synop import autograd, nn

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])
layer = nn.Linear(3, 2, bias=True, seed=123)
w, b = layer.weight, layer.bias

opt = autograd.AdamW([w, b], lr=0.05, weight_decay=0.01)
sched = autograd.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

for step in range(10):
    opt.set_lr(sched.lr_at(step))
    layer.set_weight(w); layer.set_bias(b)
    tape = autograd.Tape()
    tx = tape.leaf(x, requires_grad=False)
    ty, leaves = layer.forward_train(tape, tx)
    loss, loss_id = tape.mse_loss(ty, target)
    grads = tape.backward_from_loss(loss_id)
    _, clipped = autograd.clip_grad_norm([grads.get(leaves[0]), grads.get(leaves[1])], max_norm=1.0)
    w, b = opt.step([w, b], clipped)
```

#### 구체적인 학습 스텝 예제 — Rust (`synop_autograd` + `synop_nn`)

```rust
use synop_autograd::{AdamW, AdamWConfig, Optimizer, Tape, VerifiedGrads};
use synop_compute::ComputeContext;
use synop_nn::Linear;

fn train_step(ctx: &ComputeContext, layer: &mut Linear, opt: &mut AdamW, x: &DenseTensor, y: &DenseTensor) {
    let mut tape = Tape::new();
    let tx = tape.leaf(x.clone(), false);
    let (pred, param_leaves) = layer.forward_train(ctx, &mut tape, &tx).unwrap();
    let (_loss, loss_id) = tape.mse_loss(ctx, &pred, y).unwrap();
    let grads = tape.backward_from_loss(ctx, loss_id).unwrap();
    let raw_grads: Vec<_> = param_leaves.iter().map(|id| grads.get(*id).unwrap().clone()).collect();
    // VerifiedGrads guarantees zero NaN/Inf gradients ever reach parameter memory
    let verified = VerifiedGrads::try_from_slice(&raw_grads).expect("non-finite gradient!");
    opt.step_verified(ctx, layer.params_mut(), verified).unwrap();
}
```

### 6.3 `synop-nn` 프런티어 블록, SNN, GNN 및 멀티모달 도메인 크레이트

#### 최신 시퀀스, MoE 및 잔차 하이웨이 블록 (`synop-nn`)
- **코어 및 어텐션**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention`(MHA/GQA/MQA), `UniversalAttention`(MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock`(`AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor` 포함), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock`, `KvCache`.
- **전문가 혼합 (Mixture-of-Experts)**: `SharedExpertBranch`, `SwiGluExpertBank`, DeepSeek 스타일의 **`AuxLossFreeBiasState`**(그래디언트를 왜곡하는 보조 손실 없이 전문가 부하 균형 유지), `LatentBottleneckProjector`를 지원하는 `MoeLayer` 및 `UniversalMoeBlock`.
- **매니폴드 잔차 하이웨이**: `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection`, 그리고 **`RaonHelmertRadialProjector`**(Sinkhorn 반복 없이 O(1) 닫힌 해로 이중 확률적 Birkhoff 다면체 투영) 또는 `SinkhornKnoppProjector` 기반 **`ManifoldHyperConnection`**.
- **프런티어 메모리 및 투기적 디코딩**: **`EngramMemoryBlock`**(다중 헤드 N-gram LUT 메모리), **`HNetBlock`**(`DynamicChunkRouter` 기반 동적 가변 청킹), 그리고 투기적 드래프터(**`DSparkConfidenceDrafter`**, **`DFlashBlockDiffusionDrafter`**, **`MtpDepthHead` / `MtpModuleChain`**).

#### 스파이킹 신경망 (SNN) 풀스택 (`synop-nn::snn`)
SynOP은 이벤트 기반 뉴로모픽 컴퓨팅을 부수적 기능이 아닌 일급 기능으로 취급합니다.
- **뉴런 동역학**:
  - **`LifNeuron`**(Leaky Integrate-and-Fire) 및 **`PlifNeuron`**(채널별 학습 가능한 막 감쇠 `beta`).
  - **`AlifNeuron`**(적응형 발화 임계값) 및 **`AelifNeuron` / `AelifSpikingBlock`**(융합 CPU/CUDA `aelif_step`/`aelif_step_bwd` 기반 적응형 지수 LIF).
  - **`IzhikevichNeuron`**(2변수 생물물리학적 버스팅 동역학).
- **곱셈 제로 추론 및 국소 가소성**:
  - **`BitPackedSpikeLinear`**: 이진 스파이크를 64비트 `BitPackedWord`(`StorageFormat::BitPacked1`)로 패킹하고 덧셈 전용 `bitpacked_spike_matmul`을 실행하여, `ActiveBitIter`로 비활성 비트를 건너뛰고 부동소수점 곱셈 없이 추론합니다.
  - **`SpikformerBlock`**: softmax 지수 연산이 없는 스파이크 구동 트랜스포머 어텐션.
  - **`EpropLinear`**(시간 역전파 없이 `O(1)` 메모리로 온라인 적격성 트레이스 학습) 및 **`StdpSynapse`**(생물학적으로 국소적인 스파이크 타이밍 의존 가소성).

```python
import synop
from synop import nn

# Step a Parametric LIF neuron with fast-sigmoid surrogate gradients & soft reset
plif = nn.PlifNeuron(4, init_beta=0.8, threshold=1.0, surrogate="fast_sigmoid", reset_mode="soft")
current_in = synop.Tensor.from_list([1.5, 0.2, 2.0, 0.0], [1, 4])
v_mem = synop.Tensor.zeros([1, 4])
spikes, v_next, _ = plif.step(current_in, v_mem)
assert spikes.tolist() == [1.0, 0.0, 1.0, 0.0]
```

#### 그래프 신경망 (GNN) 및 E(3)/SE(3) 과학 레이어
- **메시지 전달 라이브러리 (`synop-nn::gnn`)**: CSR 기반 `GraphBatch` 위에서 동작하는 **`GcnConv`**, **`GatV2Conv`**, **`GraphSageConv`**, **`GinConv`**, **`MpnnEdgeConv`**, **`RGcnConv`**(관계형 다중 엣지 그래프), **`GlobalGraphPool`**, **`GraphTransformerGpsBlock`**.
- **등변(Equivariant) 및 스펙트럼 PDE 연산자 (`synop-nn::specialized`, `scientific`)**:
  - **`EquivariantTpLayer`**: 분자 동역학 및 단백질 접힘을 위해 `spherical_harmonics_l012`와 `e3_cg_tp`(Clebsch-Gordan 축약)를 사용하여 E(3)/SE(3) 회전·평행이동 등변 텐서 곱을 구성합니다.
  - **`Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`**: Navier-Stokes 유체 유동과 기후 PDE를 위한 복소수 값 푸리에 신경 연산자(`C64`).

#### 멀티모달 도메인 크레이트 (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`** (`torchvision` + `timm` 대응): `VisionTransforms` / `VisionPipeline`(크롭, 플립, 지터, 정규화, Mixup/CutMix), `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, Swin `window_partition_2d`/`window_reverse_2d`, 그리고 `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork`, `DeformConv2d`(`DCNv2–v4`).
- **`synop-audio`** (`torchaudio` 대응): 순수 Rust DSP(`stft`/`istft`, Slaney/HTK `LogMelFrontend`, `MfccFrontend` + Δ/ΔΔ, `GriffinLimVocoder`, Kaiser `SincResampler`, `MuLawCodec`, `SpecAugmentTransform`, `rnnt_loss_fwd_bwd`) 및 신경 음성 블록(**`ConformerBlock`**, **`RnntTransducerModel`**, **`ResidualVectorQuantizer`(RVQ)**, **`FsqQuantizer`(FSQ)**).
- **`synop-3d`** (3D 및 뉴럴 렌더링): 미분 가능한 **3D Gaussian Splatting**(`GaussianSplat3dScene`, EWA 스플랫 투영 + 타일 래스터라이저 순전파/역전파), **Instant-NGP** 다중 해상도 **`HashGrid`** NeRF(`InstantNgpNerfModel`, `nerf_volume_render_fwd`/`bwd`), **`PointNet2SetAbstraction`**(`ball_query` 및 `farthest_point_sampling` 기반), 그리고 희소 LiDAR 인식을 위한 **`VoxelRulebook` / `SubmanifoldSparseConv3d`**(모든 공간 좌표는 `GATE-07` 하에서 엄격히 FP32로 고정됩니다).

---

## 7. 빠른 검증 체크리스트 (Foundation → Layer 3)

코어 dtype, 커널, 오토그래드 또는 도메인 크레이트를 수정할 때마다 아래의 CPU 격리 명령을 실행합니다.

```bash
# 1. Verify SSOT 6-language OpSchema codegen & no_std dtype invariants
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-opschema

# 2. Verify HAL PAL, compute kernels, graph JIT/SYNPAOT3, and autograd/NN
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal -p synop-compute -p synop-graph -p synop-autograd -p synop-nn

# 3. Verify Python E2E parity for Layers 0–3
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_foundation.py tests/python/test_hal.py \
  tests/python/test_layer1.py tests/python/test_layer2.py tests/python/test_layer3.py
```

---

**다음 단계**: [04 — 모델 및 고처리량 서빙](04-models-and-serving.md)으로 이동하여 이러한 레이어 3 블록들을 31개 이상의 완전한 모델 아키텍처로 조립하고 연속 배칭, 페이징 KV 캐시, 프리픽스 라딕스 트리, 투기적 디코딩으로 서빙하는 방법을 살펴봅니다.
