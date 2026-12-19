# 03 — 코어 스택: HAL, 연산, 분산, JIT, 자동미분, NN 및 도메인

이 가이드는 SynOP 워크스페이스의 **Foundation부터 Layer 3까지** — 순수 Rust 수치 연산, 하드웨어 추상화, 컴파일러, 신경망 및 과학 AI 코어를 설명합니다.

---

## 1. Foundation (`no_std`, 외부 크레이트 0개)

### `synop-dtype`
- **33종 `ScalarDType`**: `F64`, `F32`, `F16`, `BF16`, `F128`, `C64`, `C128`, `C256`, **9종의 FP8 포맷**(`E4M3FN`, `E4M3FNUZ`, `E5M2`, `E5M2FNUZ`, `E4M3B11FNUZ`, `E8M0` 등), `FP4`/`MXFP4`/`NVFP4`, 부호 있는/없는 정수(`I8`..`I64`, `U8`..`U64`), `Bool`, 그리고 SNN용 1비트 스파이크 타입인 `BitPacked1`을 제공합니다.
- **26종 블록 양자화 스킴**: GGUF `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2`/`IQ3`/`IQ4`, `NF4`, `MXFP4`, `NVFP4`, `FP8` 블록별 스케일과 정렬 검사가 포함된 `QuantLayoutDescriptor`를 지원합니다.
- **카운터 기반 `PhiloxRng`** 및 **도메인 수치 뉴타입**(`FiniteF32`, `PositiveF32`, `LogProbF32`)을 제공합니다.

### `synop-opschema` & `synop-xtask`
- **63개 코어 연산**이 힙 할당 없이 `.rodata`(`CORE_OP_TABLE`)에 고정되어 있으며, 고정 비트 `OpFlags(u64)`와 5축 수치 안전 정책을 갖추고 있습니다.
- **`synop-xtask codegen`**: 동기화된 연산자 스키마 바인딩을 **6개 언어**(Rust, Python, TypeScript, C99/C++20, C#, Java, Kotlin)용으로 `generated/` 디렉터리에 생성합니다. `cargo run -p synop-xtask -- codegen --check` 명령으로 언제든지 정합성을 검증할 수 있습니다.

---

## 2. Layer 0 — 하드웨어 및 OS 추상화 (`synop-hal`)

- **13행 크로스 플랫폼 OS PAL (`synop-hal::pal`)**: Linux, Windows, macOS 간의 차이(가상 메모리, `mmap`, W^X JIT 메모리, 스레드 친화도/NUMA, 동적 라이브러리 로딩, IPC 핸들 전달, `ForkGuard`)를 단일 플랫폼 추상화 계층 뒤로 격리하여, PAL 외부에는 `#[cfg(target_os)]`가 전혀 존재하지 않습니다.
- **병렬 CPU 백엔드**: OpenMP 없이 동작하는 NUMA 인식 스레드 풀, 락프리 배리어, SIMD 디스패치(AVX2/AVX-512/NEON) 및 W^X JIT 실행을 지원합니다.
- **가속기 프로파일**:
  - **NVIDIA CUDA (`SM70`..`SM121`)**: Volta/Ampere, Hopper `wgmma`, Blackwell Datacenter(`tcgen05` + TMEM), Blackwell Workstation(`SM120`), 프라이빗 풀 VA 격리를 적용한 CUDA Graph 캡처를 지원합니다.
  - **AMD ROCm**, **Apple Metal**(UMA 4계층 제로 카피 + 3계층 AOT Metallib), **Vulkan**(타임라인 세마포어), **Google TPU**(`PJRT`), **Edge NPU**, 그리고 **Out-of-Tree(OOT) 뉴로모픽/커스텀 디바이스**를 지원합니다.
- 통합된 24바이트 `HalEventToken`이 이기종 가속기 간의 완료 동기화를 수행합니다.

---

## 3. Layer 1 & 1.5 — 연산, 분산 및 그래프 JIT

### `synop-compute`
- **어텐션 커널**: FlashAttention 1–4 디스패치, 가변 길이 FlashAttention, Paged Attention Split-K, Absorbed MLA Paged Attention, Block Diffusion Attention, Sparse MSA-2 Attention 및 Cascade LSE Merge를 제공합니다.
- **양자화 및 저정밀도 GEMM**: `f32`/`bf16`/`f16` 행렬 곱셈 및 단항/이항/브로드캐스트/리덕션 커널(`sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`, `softmax`, `log_softmax`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `swiglu`, `geglu`)과 함께 네이티브 `FP8`, `NVFP4`, `MXFP4`, `NF4`, `Q4_0` 행렬 곱셈 커널을 제공합니다.
- **시계열 및 시퀀스 스캔**: 순차 융합 스캔(Binomial Revolve 체크포인팅 포함), `parallel_associative_scan`(Mamba SSD / Gated DeltaNet / RWKV-7 / TTT) 및 Log-Semiring DP 스캔을 지원합니다.
- **과학 및 도메인 커널**: 1D/2D FFT(`SpectralOps`), Deformable Conv2d(`DCNv2–v4`), 스파이킹 뉴런 커널(`LIF`/`PLIF`/`ALIF`/`AELIF`/`Izhikevich`), `BitPacked1` 가산 전용 `bitpacked_spike_matmul`, GNN 희소 집계, E(3)/SE(3) 구면 조화 함수 및 Clebsch-Gordan 텐서 곱(`e3_cg_tp`), 3D 볼륨 렌더링 및 포인트 클라우드 연산을 포함합니다.

### `synop-dist`
- **N차원 `DeviceMesh` & `DTensor`**: 스트라이드/직교 샤딩 명세(`Shard`, `Replicate`, `Partial`)를 지원합니다.
- **병렬화 전략**: FSDP2 / HSDP(고정 아레나 슬롯, 3레인 스트림 중첩), 텐서 병렬화(TP), 시퀀스 병렬화(SP), 컨텍스트 병렬화(CP / `MagiSparse`) 및 파이프라인 병렬화(PP-1F1B)를 제공합니다.
- **집합 통신 건전성**: 플라이트 레코더 링 버퍼와 집합 통신 페이로드 대상 SWAR NaN 검사를 수행합니다.

### `synop-graph`
- **SSA IR 및 융합 컴파일러**: 연산자 융합(operator fusion), 죽은 코드 제거(DCE), 메모리 플래닝, 그리고 계층형 JIT / AOT 바이너리 캐싱(`SYNPAOT3` 포맷)을 제공합니다.

---

## 4. Layer 2 — 독립형 텐서 및 제로 피클(Zero-Pickle) IO

### `synop-tensor`
- **배치 선형대수**: Cholesky 분해, SVD, 대칭 고윳값 분해(`eigh`), 삼각 및 선형 방정식 `solve`, 행렬 지수(`expm`), 그리고 `Muon` 옵티마이저를 뒷받침하는 Newton-Schulz 직교화를 지원합니다.
- **희소 텐서**: `CSR`, `CSC`, `COO`, `BSR` 레이아웃과 희소-밀집 GEMM(`SpMM`), 샘플링된 밀집-밀집 행렬 곱(`SDDMM`)을 지원합니다.

### `synop-io`
- **제로 피클 모델 포맷**: 엄격한 경계 검사 및 유한값 검사를 수행하는 메모리 매핑 기반 **Safetensors** 및 **GGUF v3** 리더/라이터를 제공하여, 임의 코드 실행 위험을 원천 차단합니다.
- **병렬 DataLoader**: 결정적 에폭 셔플링과 데드락 없는 드롭 시맨틱을 갖춘 락프리 프리페치 파이프라인(`BatchPrefetchIter`)을 제공합니다.

---

## 5. Layer 3 — 자동미분, 신경망 및 멀티모달 도메인

### `synop-autograd`
- **4가지 미분 모드**:
  1. **역방향 모드 테이프(Reverse-Mode Tape)** (체크포인팅을 포함한 표준 역전파)
  2. **순방향 모드 이원수(Dual Numbers) / JVP** 및 **헤시안-벡터 곱(HVP)**
  3. **음함수 정리(IFT)** 고정점 미분
  4. **연속 시간 Neural ODE 수반법(Adjoint)** 및 $k$차 PINN 도함수

### `synop-nn`
- **12종 옵티마이저**: `SGD`(모멘텀/네스테로프), `Adam`, `AdamW`, `Muon`(Newton-Schulz 스펙트럼 직교화), `Lion`, `L-BFGS`, `Adagrad`, `Adadelta`, `RMSprop`, `RAdam`, `NAdam`, `Adafactor` — 모두 `step_verified(VerifiedGrads<'_>)`를 지원합니다.
- **최신 시퀀스 및 트랜스포머 블록**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv1d/2d/3d`, `DeformConv2d`, `MultiHeadAttention`(MHA/GQA/MQA), `UniversalAttention`, `LinearAttention`, `SsmBlock`(Mamba), `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `MoeLayer` / `UniversalMoeBlock`(`AuxLossFreeBiasState` 포함), `HyperConnection` / `ManifoldHyperConnection`(`mHC-Raon`), `EngramMemoryBlock`, `HNetBlock`, `ConditionedDiTBlock`, `KvCache`.
- **추측 디코딩(Speculative Decoding) 드래프터**: `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead`, `MtpModuleChain`.
- **스파이킹 신경망(SNN) 풀스택**: `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`, `AelifSpikingBlock`, `IzhikevichNeuron`, `SpikformerBlock`, `BitPackedSpikeLinear`, `EpropLinear`, `StdpSynapse`.
- **그래프 신경망(GNN) 및 등변(Equivariant) 레이어**: `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `EquivariantTpLayer`, `Fno2dBlock`(Fourier Neural Operator).

### 도메인 크레이트 (`synop-vision`, `synop-audio`, `synop-3d`)
- **`synop-vision`**: 이미지 변환, RoI Align, NMS, PatchEmbed, ViT/ConvNeXt/UNet/DiT 비전 빌딩 블록, 다중 스케일 deformable attention을 제공합니다.
- **`synop-audio`**: `STFT` / `iSTFT`, `LogMelSpectrogram`, `MFCC`, `Conformer`, `RNN-T` 트랜스듀서 손실, 잔차 벡터 양자화(`RVQ`), 유한 스칼라 양자화(`FSQ`), Whisper/Codec-LM 프런트엔드를 제공합니다.
- **`synop-3d`**: 3D Gaussian Splatting(`3DGS`) 타일 래스터라이저, Instant-NGP 다중 해상도 `HashGrid` NeRF, `PointNet++`, Ball Query, Farthest Point Sampling(`FPS`), 그리고 `VoxelRulebook` 서브매니폴드 3D 희소 합성곱을 제공합니다.
