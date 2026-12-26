# SynOP 연구 논문-구현 객체 레퍼런스 백과 — 마스터 카탈로그

:::tldr
- **중복 제거 검증 논문 코퍼스** | **중복 제거 기준 316편의 검증된 연구 논문 및 공식 기술 명세**(`283`편의 고유 arXiv 식별자 + `33`편의 비-arXiv 동료심사 논문·공식 하드웨어/연구소 기술 문서)를 **총 6권의 백과사전**에 걸쳐 **365건의 권별 인용**으로 집대성하였습니다(`47`편의 다도메인 핵심 논문이 권 간 `49`건의 교차 참조로 연결됩니다).
- **실제 코드베이스 1:1 근거 검증** | 1차 연구 문헌의 수식과 알고리즘을 SynOP **22개 비순환 Rust 워크스페이스 크레이트**, **1,863개 순수 C99 FFI 심볼**, **195개 고정 레이아웃 POD**, **31개 라이브 사후학습·RL 트레이너**, **7개 무의존성 호스트 언어**, 그리고 `INV-5`로 격리된 외부 **`SynOP-Serve`** 전반의 **2,092개 고유 라이브 Rust 심볼**(`1,079`개 구체 `struct`/`enum`/`trait`/`type` + `1,013`개 검증 `fn`/`const` 커널·헬퍼)에 원문 그대로 매핑하였습니다.
- **아키텍처 추적성** | **413개 PlantUML 소스 명세 / 414장 렌더링 UML 다이어그램**(`01-architecture`~`06-class`, `219`장 원자 클래스 뷰·`2,012`개 구체 타입) 및 개념 심화 가이드와 1:1로 연동됩니다.
:::

---

## 1. 연구 논문에서 아키텍처 계층으로의 계보도

6권의 백과사전은 1차 수학·시스템 문헌에서 출발해 SynOP의 무의존성 Rust 코어 기판(`Foundation` → `L0`–`L6`), 7개 호스트 언어 네이티브 바인딩(`Interop`), 그리고 엄격한 `INV-5` 경계 너머의 외부 서빙 엔진(`SynOP-Serve`)까지 끊김 없는 수직 계보를 추적합니다.

```mermaid
flowchart TD
    subgraph LIT["검증된 연구 논문 코퍼스 (고유 316편 / 권별 365건 인용)"]
        V1["제1권: 어텐션, KV 압축 & 시퀀스 믹싱<br/>66편 | FA1-4, MLA, NSA, Sage, TurboQuant, Mamba-2, DeltaNet, MoE"]:::copper
        V2["제2권: 루프 모델, Mobius & 추측 디코딩<br/>35편 | CUDA L2, ACT, Dory 2.0, Intern-S2-Mobius, MDLM, DLoop, CDB"]:::copper
        V3["제3권: 디퓨전, 플로우, 비디오 & 월드 모델<br/>65편 | MeanFlow, SCFM, TeaCache, FramePack, CausVid, ViR, V-JEPA 2"]:::copper
        V4["제4권: 음성 ASR, 오디오 & 피지컬 AI VLA<br/>59편 | Conformer, Parakeet-TDT, Moonshine, Moshi, FAST, RTC, FQL"]:::copper
        V5["제5권: 범용 RL, 정렬, 증류 & RLCD<br/>66편 | 31종 트레이너: SFT, DPO, OPD, GRPO, CascadeRL, ReinFlow, RLCD"]:::copper
        V6["제6권: 수치 연산, CUTLASS 3.x, SubCubic-LLM & 도메인<br/>74편 | SoftFloat, MXFP4/NVFP4, CuTe/EVT, SubCubic-LLM, FSDP2, Muon, GNN, SNN"]:::copper
    end

    subgraph SUB["SynOP 코어 기판 (Foundation + L0–L2, ZERO_EXT)"]
        FND["Foundation: synop-dtype & synop-opschema<br/>33종 ScalarDType, 26종 양자화 코덱, Philox4x32, 63개 SSOT 연산"]:::slate
        L0["L0 synop-hal<br/>13행 OS PAL, Parallel-CPU, CUDA L2 피닝, SM70-SM121, NCCL/RDMA"]:::teal
        L12["L1-L2 synop-compute, dist, graph, tensor, io<br/>FA1-4, CuTe/EVT, SubCubic-LLM, FP8/NVFP4, Radial/SVG2/Sage, TDT, FAST, FSDP2, SSA JIT"]:::teal
    end

    subgraph MOD["SynOP 신경망, 도메인 & 서빙 계층 (L3–L6)"]
        L3["L3 synop-math, nn, vision, audio, 3d, inspect<br/>Looped-DiT, Mobius, DLoop, ViR/HiCo, TDT/Ergodic, 3DGS, JacobianLens"]:::teal
        L45["L4-L5 synop-model & synop-serve (INV-5 무학습 격리)<br/>LastLoop KV, SubCubic KV-Iw FSM, CDB/LoopFold, FramePack, DvD, UnifiedASR, 200Hz RTC, Decision"]:::copper
        L6["L6 synop-framework (엄격한 4분할 사후학습)<br/>31종 라이브 트레이너: 1 SFT + 4 Align + 11 Distill + 15 RL + RLCD"]:::copper
    end

    subgraph OUT["다국어 인터롭 & 외부 서빙 경계"]
        INT["Interop: synop-translate & synop-ffi<br/>중앙 허브 트랜스파일러 (7타깃) | 1,863 C99 심볼, 195 POD | 7개 언어"]:::safe
        SRV["외부 SynOP-Serve (INV-5 격리)<br/>Dory 2.0, Mobius, Video/ASR/VLA & 237종 모델 서빙 카탈로그"]:::warn
    end

    V1 --> L12
    V2 --> L0
    V2 --> L3
    V3 --> L3
    V4 --> L3
    V5 --> L6
    V6 --> FND
    V6 --> L12
    FND --> L0
    L0 --> L12
    L12 --> L3
    L3 --> L45
    L45 --> L6
    L6 --> INT
    L45 -.->|"INV-5 공개 API 전용"| SRV
```

---

## 2. 6권 백과사전 디렉터리 (바로가기)

각 권은 검증된 1차 논문 인용(arXiv ID, DOI 또는 공식 연구소·하드웨어 명세 URL), 정확한 수학적 정식화, 원문 Rust `struct`/`enum`/`trait`/`fn` 시그니처, 크레이트·모듈 경로, 그리고 학습(Training) 대 서빙(Serving) 생명주기 역할을 빠짐없이 기술합니다.

| 권 | 백과사전 권명 | 검증 논문 수 | 검증 라이브 Rust 심볼 | 핵심 범위 및 프론티어 연구 축 | 주요 크레이트 및 경계 |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **제1권** | [**어텐션, 시퀀스 믹싱, 장기 문맥 KV 압축 및 희소·양자화 연산**](papers-attention-kv-and-sequence-mixing.md) | **66편** *(arXiv 63 + 비-arXiv 3)* | **250개** 주 카탈로그 *(395개 라이브 심볼)* | FlashAttention 1–4, Flash-Decoding, FlashInfer, FlexAttention; GQA/MLA/RoPE/YaRN/M-RoPE/ALiBi; MSA2/NSA/DSA/SageAttention/Radial/SVG2; PagedAttention, RadixAttention, StreamingLLM, SnapKV, FastKV, DuoAttention, Quest, QJL & TurboQuant; 선형 어텐션, Mamba 1–2, DeltaNet, GDN, DeltaProduct, RWKV-7, TTT & Titans; Hyper-Connections, mHC/Raon-mHC, AttnRes, Engram & H-Net; 조립형 6-SPI MoE; 공간 및 AlphaFold2 `SE(3)` IPA | `synop-compute`, `synop-nn`, `synop-serve`, 외부 `SynOP-Serve` |
| **제2권** | [**Looped Transformers, Intern-S2-Mobius, Dory 2.0, 이산 확산 언어 모델 & 자가 추론 서빙**](papers-looped-models-mobius-and-speculative.md) | **35편** *(arXiv 33 + 비-arXiv 2)* | **116개** 주 카탈로그 *(289개 라이브 심볼)* | CUDA L2 영속성 피닝(`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`); ACT, Universal Transformers, Huginn, Ouro & NVIDIA Dory 2.0; Householder Gated DeltaProduct & DiT AdaLN-RMSNorm; `Intern-S2-Mobius` 지식-추론 분리, Looped-DiT & Dual-Loop Carry; MDLM, LLaDA, Dream 7B, BD3-LM & TiDAR 이산 확산 LM; 추측 디코딩, MTP, Medusa, EAGLE 1–3, DFlash, DSpark & NAVER DLoop; CDB, PLT, LoopFold, LoopCache & 탄성 깊이 증류 | `synop-hal`, `synop-compute`, `synop-nn`, `synop-serve`, `synop-framework::distill`, 외부 `SynOP-Serve` |
| **제3권** | [**이미지 디퓨전, 플로우 매칭, 비디오 생성, 비전/3D 및 인터랙티브 월드 모델**](papers-diffusion-flow-video-and-world-models.md) | **65편** *(arXiv 65)* | **187개** 구체 타입 *(429개 라이브 심볼)* | 연속시간 플로우 매칭, Rectified Flow, DDPM/DDIM/EDM/DPM-Solver++; 소수 스텝 MeanFlow, Shortcut/SCFM, sCM(TrigFlow), DMD/DMD2, TeaCache & TaylorSeer; ReFL, DRaFT, Diffusion-DPO, DDPO, Flow-GRPO, DanceGRPO & GRPO-Guard; DiT/MMDiT/Wan 2.1–2.2, Radial/SVG2/Sage2 & Latent Cycle Shift; Diffusion Forcing, CausVid, Self-Forcing & FramePack; InternVL3.5(ViR, DvD, Cascade RL) & InternVideo2.5/3(HiCo); V-JEPA 2-AC, DreamerV3, Cosmos, DIAMOND & Genie; ViT/Swin/ConvNeXt/Deformable DETR, 3DGS, Instant-NGP & PointNet++ | `synop-compute`, `synop-nn`, `synop-vision`, `synop-3d`, `synop-serve`, `synop-framework`, 외부 `SynOP-Serve` |
| **제4권** | [**음성 인식(ASR), 실시간 풀듀플렉스 오디오 및 피지컬 AI / 로보틱스 VLA·WAM**](papers-speech-audio-and-physical-ai-vla.md) | **59편** *(arXiv 55 + 비-arXiv 4)* | **135개** 구체 타입 *(285개 라이브 심볼)* | Griffin-Lim/FGLA, CTC, RNN-T, Conformer, FastConformer, Whisper, Parakeet-TDT, Moonshine v2 에르고딕 슬라이딩 윈도우 & 오프라인-스트리밍 일관성; SoundStream/EnCodec/DAC RVQ, FSQ, Moshi/Kyutai Delayed Streams Modeling & CoW 바지인(Barge-In); $\pi_0/\pi_{0.5}$, Helix, ACT, Diffusion Policy, FAST DCT 스펙트럼 액션 코덱, 실시간 청킹(RTC), 비동기 듀얼 시스템 S2↔S1 200 Hz 제어, V-JEPA 2-AC WAM, ReinFlow, Flow Q-Learning(FQL) & `GATE-07` 액추에이터 안전성 | `synop-compute`, `synop-audio`, `synop-nn`, `synop-serve`, `synop-framework`, `synop-ffi`, 외부 `SynOP-Serve` |
| **제5권** | [**범용 강화학습(라이브 트레이너 31종 전체), 선호 정렬, 지식·깊이 증류 및 보정 System-1 의사결정(RLCD)**](papers-rl-alignment-distillation-and-rlcd.md) | **66편** *(arXiv 61 + 비-arXiv 5)* | **31종** 라이브 트레이너 + **249개** 타입 *(451개 라이브 심볼)* | 엄격한 4분할 Layer-6 모듈(`supervised::` 1 + `alignment::` 4 + `distill::` 11 + `rl::` 15); GAE, GRPO/Dr.GRPO/DAPO/RLOO/CISPO/GSPO 마스크 대리목적 & Schulman $k_1/k_2/k_3$ KL; SFT; DPO/IPO/SimPO/ORPO/KTO/cDPO/Bradley-Terry RM; OPD, 깊이 증류, DMD2, sCM, MeanFlow, SCFM, ASR 일관성, CausVid, Self-Forcing & ReFL; PPO, Agentic GRPO, Cascade RL, Flow-GRPO/GRPO-Guard, Video-GRPO, Audio-LM GRPO, SAC, DDQN, MAPPO, DreamerV3, RoboticsChunkPPO, ReinFlow & FQL; Layer 5 `CandidateSuffixTrie`/`TemperatureScaler`/`EscalationPolicy` + Layer 6 적정 점수 규칙 RLCD | `synop-serve::exec::decision`, `synop-framework::{supervised,alignment,distill,rl,runtime}`, `synop-ffi` |
| **제6권** | [**코어 수치 연산, 저비트 양자화, CUTLASS 3.x CuTe/EVT, SubCubic-LLM, 오토그래드/JIT, 옵티마이저, 분산 병렬화(FSDP2), 과학/GNN/SNN 도메인 및 진단**](papers-numerics-quant-distributed-and-domains.md) | **74편** *(arXiv 55 + 비-arXiv 19)* | **488개+** 주 카탈로그 *(548개 라이브 심볼)* | IEEE-754 SoftFloat, 9종 FP8, OCP MXFP4/6/8, NVFP4, NF4, AWQ, GPTQ, BitNet b1.58, HQQ, GGUF K/I-quant, Philox4x32 & 타입상태 안전성; 네이티브 CUTLASS 3.x CuTe 레이아웃/스위즐 + 조립형 PVT/EVT 방문자 트리 + SubCubic-LLM Strassen–Winograd(`arXiv:2612.40290`, 이상치 순열, $\mathcal{K}_1+6\times\mathcal{K}_4$ SwiGLU 퓨전, TP 타일 인터리빙 `AllReduce` & 4-상태 KV↔$I^W$ 이진 퇴거 컨트롤러); 리만 다양체(`PoincareBall`, `StiefelManifold`), `SO3`/`SE3`, 정밀·크릴로프·무작위 스펙트럼 선형대수; 이중 모드 역/전방향 AD, Binomial Revolve, IFT/DEQ, Neural ODE 수반, 정적 SSA JIT & DAG 퓨전; 13종 옵티마이저 + 9종 스케줄러; DeviceMesh, DTensor, FSDP2/HSDP, TP/SP/CP/PP; GNN, SNN, FNO/PINN; `JacobianLens`, `GradientChecker`, `NormChecker`, CKA & SQNR; 제로-피클 `mmap` I/O & 중앙 허브 트랜스파일러 | `synop-dtype`, `synop-compute`, `synop-math`, `synop-tensor`, `synop-graph`, `synop-dist`, `synop-nn`, `synop-serve`, `synop-inspect`, `synop-io`, `synop-translate` |
| **합계** | **6권 중복 제거 통합 백과사전** | **고유 316편** *(권별 365건 인용; arXiv 283 + 비-arXiv 33)* | **고유 2,092개 라이브 Rust 심볼** *(타입 1,079 + 함수/상수 1,013)* | 시퀀스 연산, 네이티브 CUTLASS 3.x CuTe/EVT & SubCubic-LLM, 루프·추측 모델, 멀티모달 디퓨전·비디오·월드 모델, 스트리밍 음성·200 Hz 피지컬 AI, 31종 사후학습 트레이너·RLCD, 코어 수치·양자화·분산·도메인 전 계층 완전 커버 | 전체 **22개** SynOP 크레이트 + **7개** 호스트 언어 + 외부 **`SynOP-Serve`** |

---

## 3. 계층별 연구-구현 객체 빠른 조회 매트릭스 (`Foundation` → `L0`–`L6` → `Interop` → `SynOP-Serve`)

원하는 아키텍처 계층에서 곧바로 실제 검증된 Rust/FFI 구현 객체와 해당 수식이 담긴 백과사전 권으로 이동할 수 있습니다.

| 계층 및 크레이트 | 핵심 연구 기반 | 주요 검증 Rust / ABI 구현 객체 | 수록 백과사전 |
| :--- | :--- | :--- | :--- |
| **Foundation (`no_std`)**<br/>`synop-dtype`, `synop-opschema` | IEEE-754 SoftFloat, 9종 FP8(E4M3/E5M2/FNUZ), OCP MXFP4/6/8, NVFP4, NF4, AWQ, GPTQ, BitNet b1.58, HQQ, GGUF K-quant, Philox4x32-10, NaN/Inf 도메인 타입상태 | `ScalarDType`, `FloatSpec`, `GenericSoftFloatEngine`, `Mxfp4Codec`, `Nvfp4TwoLevelCodec`, `Nf4DoubleQuantCodec`, `AwqInt4Codec`, `GptqInt4Codec`, `BitNet158Codec`, `HqqInt4Codec`, `Philox4x32`, `FiniteF32`, `UnitIntervalF32`, `LogProbF32`, `OpDescriptor`, `OpFlags` | [제6권](papers-numerics-quant-distributed-and-domains.md) · [제1권](papers-attention-kv-and-sequence-mixing.md) |
| **Layer 0 (HAL)**<br/>`synop-hal` | CUDA L2 접근 정책 윈도우(`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`), 13행 OS PAL 격리, NUMA 워크스틸링, GPU 텐서코어 프로파일(`SM70`–`SM121`), RDMA/NCCL 집합 통신 | `L2CacheCapabilities`, `L2AccessProperty`, `L2AccessPolicyWindow`, `StreamL2PinGuard`, `DeviceAddr`, `DeviceBacking`, `DeviceNumericStatus`, `HardwareDevice`, `HalEventToken`, `CudaBackend`, `MetalBackend`, `VulkanBackend` | [제2권](papers-looped-models-mobius-and-speculative.md) · [제6권](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 1 & 1.5 (Compute · Dist · Graph)**<br/>`synop-compute`, `synop-dist`, `synop-graph` | FlashAttention 1–4, Flash-Decoding, FlexAttention, 네이티브 CUTLASS 3.x CuTe/EVT & SubCubic-LLM(`arXiv:2612.40290`, Strassen–Winograd $\mathcal{K}_1+6\times\mathcal{K}_4$, SwiGLU 퓨전, TP 타일 인터리빙 `AllReduce`), SageAttention 1–2, Radial Attention, SVG2, TurboQuant/QJL, Householder Gated DeltaProduct, AdaLN-RMSNorm, Parakeet-TDT 격자, FAST DCT 액션 코덱, FSDP2/HSDP, 5D LLM 집합 통신, 일반 DAG 퓨전 & CUDA Graph | `TypedTensor`, `FlashAttnPort`, `CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, `PrologueVisitor`, `EpilogueNode`, `EvtPlan`, `evt_matmul`, `SubCubicPlan`, `SubCubicPermutationPlan`, `PrecomputedWeightInputSums`, `subcubic_matmul`, `subcubic_matmul_swiglu_fused`, `SwOutputDependencyGraph`, `SubCubicTileInterleaver`, `SubCubicCommQueue`, `subcubic_tp_allreduce_overlapped`, `radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn`, `TurboQuantCodec`, `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`, `tdt_transducer_forward_loss`, `tdt_greedy_decode`, `fast_dct_action_encode`, `fast_dct_action_decode`, `DeviceMesh`, `DTensor`, `Fsdp2ShardPlan`, `IrGraph`, `TieredJitEngine` | [제1권](papers-attention-kv-and-sequence-mixing.md) · [제2권](papers-looped-models-mobius-and-speculative.md) · [제3권](papers-diffusion-flow-video-and-world-models.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) · [제6권](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 2 (Tensor & 제로-피클 I/O)**<br/>`synop-tensor`, `synop-io` | Higham 스케일링-스퀘어링 `expm`, Newton-Schulz, GMRES, CG, Lanczos, HMT 무작위 SVD, Hutch++ 트레이스, CSR/CSC/COO/BSR 희소 선형대수, SafeTensors & GGUF v3 64비트 `mmap` | `Tensor`, `TensorMeta`, `ExactDecompositionEngine`, `RandomizedSpectralEngine`, `SparseTensor`, `GraphTopology`, `SafetensorsReader`, `GgufV3Reader`, `ParallelDataLoader` | [제6권](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 3a (수학 · 신경망 · 도메인 모듈)**<br/>`synop-math`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d` | 리만·리 군 기하(`SO3`/`SE3`/`PoincareBall`/`Stiefel`), 역/전방향 AD, IFT/DEQ, Neural ODE 수반, 13종 옵티마이저(`Muon`/`AdamW`/`Lion`/`L-BFGS`/`SAM`), MLA/GQA/RoPE/YaRN, Mamba-2/GDN/RWKV-7/TTT/Titans, mHC/Raon-mHC/Engram/H-Net, MoE, Looped-DiT & `Intern-S2-Mobius`, MDLM/LLaDA/BD3-LM, NAVER DLoop, InternVL3.5 ViR & InternVideo HiCo, V-JEPA 2-AC, Conformer/TDT/Moonshine 에르고딕/Moshi DSM/RVQ/FSQ, RTC 청크 스티칭, 3DGS/Instant-NGP/PointNet++, GNN/SNN(`e-prop`)/FNO/PINN | `PoincareBall`, `StiefelManifold`, `Tape`, `DualTensor`, `AdamW`, `Muon`, `Lbfgs`, `MlaAttention`, `Mamba2Block`, `GatedDeltaNetBlock`, `Rwkv7Block`, `HyperConnection`, `EngramMemory`, `HNetChunker`, `MoeLayer`, `FlowMapConditioner`, `LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShiftSchedule`, `TaylorSeerForecaster`, `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`, `DLoopSpeculativeDrafter`, `VisualResolutionRouter`, `HierarchicalVideoCompressor`, `Vjepa3dPredictorBlock`, `TdtTransducerHead`, `ErgodicSlidingWindowEncoder`, `DelayedStreamsCodecAdapter`, `ResidualVectorQuantizer`, `FsqQuantizer`, `RtcChunkStitcher`, `ActionConditionedDynamics`, `ContinuousActionHead`, `GaussianSplatRasterizer`, `Fno2dBlock`, `LifNeuron`, `GatV2Conv` | [제1권](papers-attention-kv-and-sequence-mixing.md) · [제2권](papers-looped-models-mobius-and-speculative.md) · [제3권](papers-diffusion-flow-video-and-world-models.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) · [제6권](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 3b (심층 진단 스위트)**<br/>`synop-inspect` | 동역학 등거리성(Jacobi SVD / Hutchinson / Rayleigh-Ritz), 4모드 유한차분·수반 그래디언트 검증, 스펙트럼 노름·FP8 여유도 감시, 선형 CKA / SVCCA, N-Shadow SQNR | `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, `DiagnosticsCallback`, `CkaSimilarity`, `SqnrProbe` | [제6권](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 4 (모델 조합 및 상태)**<br/>`synop-model` | 다중 네트워크 토폴로지 분리, 제로카피 가중치 바인딩·타이잉, CoW 런타임 상태 뱅크, LoRA/DoRA 어댑터 핫스왑, `GATE-07` 정밀도 핀닝 & 액추에이터 안전 한계 | `NetRegistry`, `WeightBufferBinder`, `StateBank`, `PrecisionMapManager`, `AdapterBank`, `ActionSafetyConfig` | [제1권](papers-attention-kv-and-sequence-mixing.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) · [제6권](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 5 (순수 추론 서빙, `INV-5`)**<br/>`synop-serve` | PagedAttention, RadixAttention, StreamingLLM, SnapKV, FastKV, DuoAttention, Quest, SubCubic-LLM 4-상태 KV↔$I^W$ 이진 퇴거 및 Decode Cubic Cut-Off, 연속 깊이 배칭(CDB), LoopFold, LoopCache, 순환 `LastLoop` KV, 루프 L2 상주 플래너, TeaCache/TaylorSeer 스텝 스킵, FramePack $O(1)$ 비디오 KV, InternVL3.5 DvD 프리필, 통합 스트리밍/오프라인 ASR & CoW 바지인, 듀얼 시스템 200 Hz RTC 로보틱스 코디네이터, System-1 보정 의사결정(트라이 + 뉴턴-랩슨 온도 + 에스컬레이션) | `ComposableKvCache`, `RecurrentKvCacheMode`, `PrefixRadixCache`, `BlockSparseConfig`, `SubCubicWeightKvController`, `SubCubicKvIwState`, `SubCubicRooflineParams`, `dyadic_eviction_order`, `LoopedL2ResidencyPlanner`, `CrossLoopBatchScheduler`, `DynamicHaltingCompactor`, `ContinuousDepthBatcher`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `LoopedTpsRooflineEstimator`, `RollingVideoKvCache`, `FramePackContextCompressor`, `DiffusionStepCacheRuntime`, `DecoupledVisionPrefillPipeline`, `UnifiedAsrStreamController`, `AsyncDualSystemCoordinator`, `CandidateSuffixTrie`, `DecisionPrimitive`, `TemperatureScaler`, `EscalationPolicy`, `DecisionRuntime` | [제1권](papers-attention-kv-and-sequence-mixing.md) · [제2권](papers-looped-models-mobius-and-speculative.md) · [제3권](papers-diffusion-flow-video-and-world-models.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) · [제5권](papers-rl-alignment-distillation-and-rlcd.md) · [제6권](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 6 (범용 RL & 사후학습)**<br/>`synop-framework` | **31종 라이브 트레이너** 엄격 4분할: `supervised::`(**1**: SFT), `alignment::`(**4**: DPO/IPO/SimPO/ORPO/KTO, RewardModel, Diffusion-DPO, AudioLM-DPO), `distill::`(**11**: OPD, 깊이 증류, DMD2, sCM, MeanFlow, Shortcut/SCFM, 오프라인-스트리밍 ASR 일관성, Self-Forcing, CausVid, ReFL, AudioLM-OPD), `rl::`(**15**: PPO, GRPO/Dr.GRPO/DAPO/RLOO/CISPO/GSPO, Agentic GRPO, Cascade RL, Flow-GRPO + GRPO-Guard, Video-GRPO, AudioLM-GRPO + `-WER`, EnvPPO, SAC, DDQN, MAPPO, DreamerV3, RoboticsChunkPPO, ReinFlow, Flow Q-Learning FQL) + 적정 점수 규칙 **RLCD** | `SftTrainer`, `DpoTrainer`, `RewardTrainer`, `DiffusionDpoTrainer`, `AudioLmDpoTrainer`, `OpdTrainer`, `DepthDistillationTrainer`, `DmdTrainer`, `ScmTrainer`, `MeanFlowTrainer`, `ShortcutScfmTrainer`, `OfflineStreamingConsistencyTrainer`, `SelfForcingTrainer`, `CausVidWorldDistillTrainer`, `ReflTrainer`, `AudioLmOpdTrainer`, `PpoTrainer`, `GrpoTrainer`, `AgenticGrpoTrainer`, `CascadeRlOrchestrator`, `FlowGrpoTrainer`, `GrpoGuardConfig`, `VideoGrpoTrainer`, `AudioLmGrpoTrainer`, `EnvPpoTrainer`, `SacTrainer`, `DdqnTrainer`, `MappoTrainer`, `DreamerTrainer`, `RoboticsChunkPpoTrainer`, `ReinFlowTrainer`, `FlowQlearningTrainer`, `ProperScoringRule`, `tree_path_calibrated_step`, `rlcd_reward_from_outcome` | [제5권](papers-rl-alignment-distillation-and-rlcd.md) · [제2권](papers-looped-models-mobius-and-speculative.md) · [제3권](papers-diffusion-flow-video-and-world-models.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) |
| **Interop 축 1·2 (중앙 허브 & 7개 언어)**<br/>`synop-translate`, `synop-ffi`, `synop-node`, `src/python/`, `cpp/`, `csharp/`, `jvm/`, `go/`, `ios/` | 허브-앤-스포크 정준 IR(`N -> SynOP -> N`), 58연산 외과적 AST 소스 리라이터, DLPack v1.3 제로카피 공유, 순수 C99 ABI(`1,863` 심볼 · `195` 고정 레이아웃 POD), Rust·Python·TypeScript·C99/C++20/UE5·C#/Unity·Java 23 Panama/KMP/Android/iOS·Go 1.22+ `cgo` 네이티브 패리티 | `SynopCanonicalModel`, `DialectVerifier`, `WeightTranslator`, `HubOracle`, `CodeEmitter`, `RewriteRegistry`, `synop_ffi_*` (`1,863` C99 심볼: 연산·CuTe/EVT/SubCubic-LLM·루프 디퓨전·멀티모달 프론티어·보정 의사결정·RLCD 및 20개 콜백 RL 트레이너), `go/synop` (`122` C99 심볼, `subcubic_evt.go` 포함) | [제6권](papers-numerics-quant-distributed-and-domains.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) · [제5권](papers-rl-alignment-distillation-and-rlcd.md) |
| **외부 서빙 플랫폼 (`INV-5` 격리)**<br/>`SynOP-Serve` *(별도 저장소/크레이트 경계)* | 코어 `SynOP/crates/`에서 완전히 분리된 모델 특화 서빙 엔진: Dory 2.0, Intern-S2-Mobius, 루프·이산 확산 LM, Wan/CogVideoX/FramePack 비디오 엔진, Parakeet/Moonshine/Moshi 스트리밍 ASR·오디오 생성 엔진, $\pi_0$/Helix/OpenVLA 피지컬 AI 엔진(총 237종 모델 / 129종 LLM) | `Dory2Llm`, `MobiusDecoupledLlm`, `LoopedDecoderLlm`, `DiffusionAdaptiveLlm`, `UniversalVideoGenEngine`, `UniversalAudioGenEngine`, `AudioStreamEngine`, `UniversalVlaEngine` | [제1권](papers-attention-kv-and-sequence-mixing.md) · [제2권](papers-looped-models-mobius-and-speculative.md) · [제3권](papers-diffusion-flow-video-and-world-models.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) |

---

## 4. 권 간 교차 참조 핵심 논문 브리지

47편의 핵심 논문은 연산 커널, 신경망 블록, 서빙 런타임, 사후학습 트레이너 전반에 걸쳐 수직 재사용되므로 2권 이상에서 교차 참조됩니다.

| 핵심 논문 / 연구 계열 | 주요 식별자 | 수록 권 | SynOP 내 수직 통합 경로 |
| :--- | :--- | :--- | :--- |
| **DiT (AdaLN-Zero)** | `arXiv:2212.09748` | [제2권](papers-looped-models-mobius-and-speculative.md) · [제3권](papers-diffusion-flow-video-and-world-models.md) | L1 `adaln_rmsnorm` → L3 `LoopedDiTBlock` & `FlowMapConditioner` → L6 `MeanFlowTrainer` / `FlowGrpoTrainer` |
| **Flow Matching & Rectified Flow** | `arXiv:2210.02747` · `arXiv:2209.03003` | [제3권](papers-diffusion-flow-video-and-world-models.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) · [제5권](papers-rl-alignment-distillation-and-rlcd.md) | 이미지·비디오 생성(`MeanFlow`, `Shortcut/SCFM`) + 로보틱스 액션 플로우(`ReinFlow`, `FQL`, `RTC`) |
| **GRPO / DeepSeekMath & PPO** | `arXiv:2402.03300` · `arXiv:1707.06347` | [제4권](papers-speech-audio-and-physical-ai-vla.md) · [제5권](papers-rl-alignment-distillation-and-rlcd.md) | LLM RLVR(`GrpoTrainer`), 디퓨전(`FlowGrpoTrainer`), 비디오(`VideoGrpoTrainer`), 오디오(`AudioLmGrpoTrainer`), 로보틱스(`RoboticsChunkPpoTrainer`) |
| **DPO & 오프라인 선호 정렬** | `arXiv:2305.18290` · `arXiv:2311.12908` | [제3권](papers-diffusion-flow-video-and-world-models.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) · [제5권](papers-rl-alignment-distillation-and-rlcd.md) | `alignment::` 오프라인 선호 트레이너: 텍스트(`DpoTrainer`), 디퓨전(`DiffusionDpoTrainer`), 오디오(`AudioLmDpoTrainer`) |
| **추측 디코딩 & NAVER DLoop** | `arXiv:2211.17192` · `arXiv:2302.01318` · `arXiv:2507.11079` | [제2권](papers-looped-models-mobius-and-speculative.md) · [제5권](papers-rl-alignment-distillation-and-rlcd.md) | L3 `DLoopSpeculativeDrafter<D>` → L5 `SpecDraftStrategy` & `CrossLoopBatchScheduler` → L6 `DepthDistillationTrainer` |
| **DreamerV3 & V-JEPA 2 월드 모델** | `arXiv:2301.04104` · `arXiv:2506.09985` | [제3권](papers-diffusion-flow-video-and-world-models.md) · [제4권](papers-speech-audio-and-physical-ai-vla.md) · [제5권](papers-rl-alignment-distillation-and-rlcd.md) | L3 `Vjepa3dPredictorBlock` & `ActionConditionedDynamics` → L6 `DreamerTrainer` & `RoboticsChunkPpoTrainer` |
| **InternVL3.5 (ViR, DvD, Cascade RL)** | `arXiv:2508.18265` | [제3권](papers-diffusion-flow-video-and-world-models.md) · [제5권](papers-rl-alignment-distillation-and-rlcd.md) | L3 `VisualResolutionRouter` → L5 `DecoupledVisionPrefillPipeline` → L6 `CascadeRlOrchestrator` |
| **TurboQuant & QJL 온라인 KV 양자화** | `arXiv:2504.19874` · `arXiv:2406.03482` | [제1권](papers-attention-kv-and-sequence-mixing.md) · [제6권](papers-numerics-quant-distributed-and-domains.md) | Foundation `synop-dtype` 코덱 → L1 `turboquant.rs` → L5 `ComposableKvCache` (`tq2`/`tq3`/`tq4` ± QJL) |

---

## 5. 검증 기준 및 관련 심화 문서

- **가짜 심볼 0건 원칙**: 6권 전체에 수록된 모든 Rust `struct`, `enum`, `trait`, `fn`, `const`, C99 FFI 심볼 및 크레이트 경로는 `SynOP/crates/`와 `SynOP-Serve/src/`의 실제 소스 코드에서 직접 대조 검증하였습니다. 독립 타입이 존재하지 않는 비교 문헌(`Shampoo`, `SOAP`, `Schedule-Free`, `KAN` 등)은 없는 식별자를 지어내지 않고 실제 구현된 프리미티브와의 관계를 명시합니다.
- **엄격한 `INV-5` 경계**: 코어 라이브러리 크레이트는 모델 비종속 수학 프리미티브, 학습 임포트가 0줄인 순수 추론 서빙 런타임(`synop-serve`), 그리고 4분할 사후학습 모듈(`synop-framework::{supervised, alignment, distill, rl}`)만 수용하며, 체크포인트·모델 특화 서빙 엔진은 외부 `SynOP-Serve`에 완전 분리합니다.
- **연계 개념 가이드 및 정식 UML 명세**:
  - [네이티브 CUTLASS 3.x 엔진(CuTe + PVT/EVT) 및 SubCubic-LLM (`arXiv:2612.40290`)](cutlass-cute-evt-and-subcubic-llm.md)
  - [보정된 System-1 의사결정과 RLCD](calibrated-decisions-and-rlcd.md)
  - [루프 모델 및 DLoop 가속 아키텍처](looped-models-and-dloop-acceleration.md)
  - [멀티모달 · 루프 디퓨전 · Intern-S2-Mobius 및 피지컬 AI](multimodal-looped-diffusion-and-physical-ai.md)
  - [정식 UML 아키텍처 저장소 (413 `.puml` / 414 렌더링 PNG)](../../../architecture/README.md)
