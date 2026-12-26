# 연구 논문 백과사전 (Vol. 2): Looped Transformers, Intern-S2-Mobius, Dory 2.0, 이산 확산 언어 모델 & 자가 추론 서빙

:::tldr
- **범위** | **검증된 연구 논문 및 하드웨어 명세 35편**을 SynOP 레이어 0·1·3·5·6 및 외부 **`SynOP-Serve`**의 **실제 Rust `struct` · `enum` · `trait` · `fn` 객체 116개**에 1:1로 매핑한 완전한 레퍼런스 백과사전입니다.
- **수직 아키텍처** | 하드웨어 L2 영속성 피닝(**L0** `synop-hal`), Householder Gated DeltaProduct · AdaLN-RMSNorm · Adaptive-Delta · Block-Diffusion GPU 커널(**L1** `synop-compute`), 가중치 공유 루프 트랜스포머 · `Intern-S2-Mobius` 지식-추론 분리 블록 · 이산 확산 스케줄러 · NAVER `DLoop` 추론 드래프터(**L3** `synop-nn`), 하드웨어 인지 CDB · `LoopFold` · `LoopCache` · `LastLoop` KV 서빙 런타임(**L5** `synop-serve`), 그리고 비(非)-RL 탄성 깊이 증류(**L6** `synop-framework::distill`)가 `INV-5`로 격리된 **`SynOP-Serve`** 모델 엔진 아래에서 어떻게 조합되는지 계층별로 추적합니다.
- **경계 원칙 (`INV-5`)** | 코어 `SynOP/crates/`에는 100% 모델 비종속 프리미티브만 배치하며, 체크포인트 전용 아키텍처(`Dory2Llm`, `MobiusDecoupledLlm`, `LoopedDecoderLlm`, `DiffusionAdaptiveLlm`)는 코어 크레이트 밖 `SynOP-Serve/src/models/`에 격리합니다.
:::

---

## 1. 아키텍처 종합: 연구 논문 계열에서 L0–L6 + `SynOP-Serve` 객체로의 매핑

가중치 공유 순환 깊이(weight-tied recurrent depth), 지식-추론 분리 메모리, 비자기회귀 이산 확산, 그리고 다단계 추론 디코딩(speculative decoding)은 모두 공통된 시스템 병목인 **가중치 읽기 HBM 대역폭, 루프 인덱스별 KV·상태 메모리 팽창, 그리고 동적 깊이 환경에서의 검증 지연 시간**으로 수렴합니다. SynOP은 모델 계열 분기를 하위 크레이트에 누출하지 않으면서(`INV-5`) 엄격한 비순환(acyclic) 계층 위에서 이 병목들을 분해·해결합니다.

```mermaid
flowchart TD
    subgraph PAPERS["연구 논문 계열 (검증된 35편)"]
        P_HW["하드웨어 명세: CUDA L2 Persistence Access Policy Window"]
        P_LOOP["루프 추론: ACT, Universal Transformers, Huginn, Ouro, Dory 2.0"]
        P_LIN["선형 RNN 및 정규화: DeltaProduct (Householder), DiT (AdaLN-Zero)"]
        P_MOB["분리형 및 루프 확산: Intern-S2-Mobius, Looped-DiT, LoopMDM, Dual-Loop Carry, Mobius Video"]
        P_DLM["이산 확산 LM: MDLM, LLaDA, Dream 7B, BD3-LM, TiDAR"]
        P_SPEC["추론 디코딩: Leviathan/Chen, MTP, DeepSeek-V3, Medusa, EAGLE 1-3, DFlash, DSpark, DLoop"]
        P_SYS["루프 서빙 및 증류: CDB, PLT, WaveFront, LoopFold, LoopCache, Hinton KD"]
    end

    subgraph L0["Layer 0: synop-hal (하드웨어 추상화)"]
        O_L0["L2AccessProperty, L2CacheCapabilities, L2AccessPolicyWindow, HardwareDevice L2 API, StreamL2PinGuard"]
    end

    subgraph L1["Layer 1: synop-compute (CPU + CUDA NVRTC 커널)"]
        O_L1A["gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update"]
        O_L1B["BlockDiffMaskTag, block_diffusion_attn_fwd, dlm_token_confidence_fwd, concat_last_dim_2d_fwd"]
    end

    subgraph L3["Layer 3: synop-nn (모델 비종속 신경망 프리미티브)"]
        O_L3A["LoopedTransformerBlock, LoopedTransformerConfig, InputInjectionMode"]
        O_L3B["LoopedDiTBlock, DualLoopStateCarry, LatentCycleShiftSchedule"]
        O_L3C["SharedMemoryFfnPool, MobiusBackwardResidual, MobiusAttentionReasoner, MobiusDecoupledBlock"]
        O_L3D["DiscreteDiffusionScheduler, DiscreteNoiseSchedule, RemaskPolicy, TiDarDualStepOutcome"]
        O_L3E["SpeculativeDrafter SPI, MtpModuleChain, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DLoopSpeculativeDrafter"]
    end

    subgraph L5["Layer 5: synop-serve (순수 추론 런타임, INV-5)"]
        O_L5A["LoopedL2ResidencyPlanner, CrossLoopBatchScheduler, DynamicHaltingCompactor, ContinuousDepthBatcher"]
        O_L5B["LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator"]
        O_L5C["RecurrentKvCacheMode, ComposableKvCache::rewind_layer_sequence, KvRewindReceipt, KvCacheManager"]
        O_L5D["SpecDraftStrategy (Medusa/EAGLE/SelfLoop/DLoop 포함 10종), SpeculativeDecodeCoordinator, FrontierSpeculativeBridge"]
    end

    subgraph L6["Layer 6: synop-framework::distill (비-RL 학습)"]
        O_L6["DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, OpdDivergenceKind, depth_distillation_step"]
    end

    subgraph EXT["외부 SynOP-Serve (모델 특화 서빙 엔진)"]
        O_EXT["Dory2Llm, MobiusDecoupledLlm, LoopedDecoderLlm, DiffusionAdaptiveLlm"]
    end

    P_HW --> O_L0
    P_LIN --> O_L1A
    P_DLM --> O_L1B
    P_LOOP --> O_L3A
    P_MOB --> O_L3B
    P_MOB --> O_L3C
    P_DLM --> O_L3D
    P_SPEC --> O_L3E
    P_SYS --> O_L5A
    P_SYS --> O_L5B
    P_LOOP --> O_L5C
    P_SPEC --> O_L5D
    P_SYS --> O_L6
    P_LOOP --> O_L6

    O_L0 --> O_L5A
    O_L0 --> O_EXT
    O_L1A --> O_L3B
    O_L1A --> O_EXT
    O_L1B --> O_L3D
    O_L1B --> O_L3E
    O_L1B --> O_EXT
    O_L3A --> O_EXT
    O_L3B --> O_EXT
    O_L3C --> O_EXT
    O_L3D --> O_EXT
    O_L3E --> O_L5D
    O_L5C --> O_L5B
    O_L5A --> O_EXT
    O_L5B --> O_EXT
    O_L5C --> O_EXT
    O_L5D --> O_EXT
    O_L6 -.->|"탄성 깊이 정렬"| O_EXT
```

### 계층 간 상호작용 라이프사이클

1. **L0 (`synop-hal`) -> L5 (`synop-serve`)**: `HardwareDevice::l2_cache_capabilities()`가 CUDA 영속 L2 캐시 용량(`CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`)을 탐지합니다. `LoopedL2ResidencyPlanner`는 루프 코어 워킹셋을 `L2PinnedWholeBlock`, `L2PinnedMicroLoop`, `HbmBoundCrossLoopAndSelfSpec` 중 하나로 분류하고, `LoopedL2Plan::try_pin_buffer`가 활성 실행 스트림에 `L2AccessPolicyWindow`를 바인딩하는 RAII `StreamL2PinGuard`를 생성합니다.
2. **L1 (`synop-compute`) -> L3 (`synop-nn`) & `SynOP-Serve`**: 융합 CPU/CUDA NVRTC 커널이 정확한 rank-$n_h$ Householder 순환(`gated_deltaproduct_recurrence`), 루프 조건화 정규화(`adaln_rmsnorm`), 루프 경계 보간(`adaptive_delta_state_update`), 5-모드 이산 확산 어텐션(`block_diffusion_attn_fwd`), 그리고 단일 커널 argmax/신뢰도/마진/엔트로피 축소(`dlm_token_confidence_fwd`)를 제공합니다.
3. **L3 (`synop-nn`) -> L5 (`synop-serve`)**: `SpeculativeDrafter` 구현체(`MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`)가 추가 파라미터 없는 `DLoopSpeculativeDrafter<D>`와 합성된 뒤, `FrontierSpeculativeBridge` 및 `SpeculativeDecodeCoordinator`를 통해 L5 `SpecTreeCandidate` 검증 및 롤백 경로에 그대로 연결됩니다.
4. **L5 (`synop-serve`) 스케줄링 및 KV 공동 설계**: `RecurrentKvCacheMode::{PerLoop, LastLoop}`와 `ComposableKvCache::rewind_layer_sequence`가 순환 어텐션 KV 메모리를 루프 횟수와 무관한 $O(1)$으로 묶는 동안, `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`가 이질적 깊이 및 Draft/Verify 역할에 걸쳐 HBM 가중치 읽기를 분할 상환합니다.
5. **L6 (`synop-framework::distill`) -> 서빙 수락률**: `DepthDistillationTrainer`는 얕은 루프 분포 $p_S$를 깊은 교사 루프 분포 $p_T$로 정렬하면서 `loop_draft` 자가 추론의 정확한 이론적 1-토큰 수락 확률 $p_{\text{accept}} = \sum_v \min(p_T(v), p_S(v))$를 추적해, 추론 런타임을 학습 프레임워크에 결합하지 않고도 학습-서빙 폐루프를 완성합니다.

---

## 2. 검증된 연구 논문 및 하드웨어 명세 총람

아래 모든 인용은 1차 arXiv 식별자 또는 공식 기술 문서로 검증되었습니다. arXiv 프리프린트가 아닌 공식 연구 릴리스나 하드웨어 명세는 임의 ID를 만들지 않고 검증된 공식 URL을 직접 인용합니다.

| # | 약칭 | 검증된 논문 / 명세 제목 | 저자 / 연구 기관 | 학회 / 연도 | 검증된 식별자 / URL | 매핑 계층 및 핵심 객체 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **ACT** | *Adaptive Computation Time for Recurrent Neural Networks* | Alex Graves (Google DeepMind) | arXiv 2016 | `arXiv:1603.08983` | L3 `LoopedTransformerBlock`; L5 `DynamicHaltingCompactor`, `HaltDecision`; `LoopedDecoderLlm` |
| 2 | **Universal Transformers** | *Universal Transformers* | Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser (Google Brain / DeepMind / UvA) | ICLR 2019 | `arXiv:1807.03819` | L3 `LoopedTransformerBlock`, `InputInjectionMode::Additive`; `LoopedDecoderLlm` |
| 3 | **Huginn (Recurrent Depth)** | *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | Jonas Geiping, Tom Goldstein et al. (UMD / MPI / LLNL) | 2025년 2월 | `arXiv:2502.05171` | L3 `LoopedTransformerConfig::huginn_gated`, `InputInjectionMode::Gated`; `LoopInjectionKind::ConcatAdapter`, `LoopedDecoderLlm` |
| 4 | **Ouro (LoopLM)** | *Scaling Latent Reasoning via Looped Language Models* | Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, ..., Tianle Cai, Ge Zhang, Wenhao Huang, Yoshua Bengio, Jason Eshraghian (ByteDance Seed 외) | 2025년 10월 | `arXiv:2510.25741` | L3 `LoopedTransformerBlock`; L5 `CrossLoopBatchScheduler`; `LoopedDecoderLlm` (`ouro`) |
| 5 | **Dory 2.0** | *NVIDIA Nemotron Labs Dory 2.0 (`Dory2.0-4B` — Elastic Latent Recurrence)* | NVIDIA Research / Nemotron Labs | 공식 연구 릴리스 | `https://research.nvidia.com/labs/nemotron/dory2.0/` | L1 `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`; L5 `RecurrentKvCacheMode::LastLoop`, `SpecDraftStrategy::SelfLoopDraft`; L6 `DepthDistillationTrainer`; `Dory2Llm` |
| 6 | **DeltaProduct** | *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products* | Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi | 2025년 2월 | `arXiv:2502.10297` | L1 `gated_deltaproduct_recurrence`; `Dory2GatedDeltaProductLayer` |
| 7 | **DiT (AdaLN-Zero)** | *Scalable Diffusion Models with Transformers* | William Peebles, Saining Xie | ICCV 2023 | `arXiv:2212.09748` | L1 `adaln_rmsnorm`; L3 `LoopedDiTBlock::zero_init_adaln`; `Dory2AdaLn` |
| 8 | **Intern-S2-Mobius / Mobius-v0** | *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* | Intern-S2-Mobius Team (Kai Chen, Jifeng Ding, Ning Ding, Dahua Lin 등, Shanghai AI Laboratory) | 2026년 8월 | `arXiv:2608.14290` | L3 `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock`; `MobiusDecoupledLlm` |
| 9 | **Looped-DiT** | *Looped Diffusion Transformer (Looped-DiT)* | Yong Xien Chng, Tianyi Chen, Wenwen Tong, Haiwen Diao, Zhongang Cai, Lei Yang, Ziwei Liu, Lewei Lu, Dahua Lin, Gao Huang (SenseTime / Tsinghua / NTU) | 2026년 9월 | `arXiv:2609.40305` | L3 `LoopedDiTConfig`, `LoopedDiTBlock` (Self-Modulating Attention + 심층 감독) |
| 10 | **LoopMDM** | *Looped Diffusion Language Models* | Sanghyun Lee, Chunsan Hong, Seungryong Kim, Jonghyun Lee, Jongho Park, Dongmin Park | 2026년 5월 | `arXiv:2605.26106` | L3 `DualLoopStateCarry`; `DiffusionAdaptiveVariant::LoopMdm`, `DiffusionAdaptiveLlm` |
| 11 | **Don't Restart the Loop** | *Don't Restart the Loop: Carrying State in Looped Diffusion Language Models* | Emmanouil Angelis, Tobias Höppe, Vincent Pauline, Kalyan Varma Nadimpalli, Stefan Bauer (Helmholtz AI / TUM / MCML) | 2026년 12월 | `arXiv:2612.24815` | L3 `DualLoopStateCarry` (수평 + 수직 상태 전달); `DualLoopDlmOutput`, `DiffusionAdaptiveLlm::run_iterative_dlm_denoise` |
| 12 | **Mobius Video Looping** | *Mobius: Text to Seamless Looping Video Generation via Latent Shift* | Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao | SIGGRAPH / 2025년 2월 | `arXiv:2502.20307` | L3 `LatentCycleShiftSchedule` |
| 13 | **MDLM** | *Simple and Effective Masked Diffusion Language Models* | Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, Volodymyr Kuleshov (Cornell) | NeurIPS 2024 | `arXiv:2406.07524` | L3 `DiscreteNoiseSchedule::{CosineMask, LogLinear}`, `DiscreteDiffusionScheduler` |
| 14 | **LLaDA** | *LLaDA: Large Language Diffusion Models* | Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, Chongxuan Li (RUC / Ant Group) | 2025년 2월 | `arXiv:2502.09992` | L1 `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`; L3 `DiscreteDiffusionScheduler::llada_default`, `RemaskPolicy::{LowConfidence, SemiArBlock}`; `DiffusionAdaptiveVariant::{LLaDA, LLaDAMoe}` |
| 15 | **Dream 7B** | *Dream 7B: Diffusion Large Language Models* | Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, Lingpeng Kong (HKU / Huawei Noah's Ark Lab) | 2025년 8월 | `arXiv:2508.15487` | L3 `RemaskPolicy::TopKMargin`, `DiscreteDiffusionScheduler`; `DiffusionAdaptiveVariant::Dream` |
| 16 | **Block Diffusion (BD3-LM)** | *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* | Marianne Arriola et al. (Cornell / Kuleshov Group) | ICLR 2025 (Oral) | `arXiv:2503.09573` | L1 `BlockDiffMaskTag::BlockDiffusion`; L3 `DiscreteDiffusionScheduler::diffusion_gemma_default`; `DiffusionAdaptiveVariant::DiffusionGemma` |
| 17 | **TiDAR** | *TiDAR: Think in Diffusion, Talk in Autoregression* | Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Jan Kautz, Ce Zhang, Pavlo Molchanov (NVIDIA / UChicago / GaTech) | 2025년 11월 | `arXiv:2511.08923` | L1 `BlockDiffMaskTag::HybridPrefixBidirectional`; L3 `TiDarJointLossReport`, `TiDarDualStepOutcome`, `compute_tidar_joint_loss`, `tidar_verify_and_draft_step`; L5 `SpecDraftStrategy::TiDarSelfDraft`; `DiffusionAdaptiveVariant::TiDAR` |
| 18 | **Speculative Decoding** | *Fast Inference from Transformers via Speculative Decoding* | Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research) | ICML 2023 (Oral) | `arXiv:2211.17192` | L3 `DiscreteDiffusionScheduler::tidar_verify_and_draft_step`, `SpeculativeDrafter`; L5 `SpecDraftStrategy::DraftModel`, `SpeculativeDecodeCoordinator`; L6 `self_spec_accept_prob` |
| 19 | **Speculative Sampling** | *Accelerating Large Language Model Decoding with Speculative Sampling* | Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper (Google DeepMind) | 2023년 2월 | `arXiv:2302.01318` | L5 `SpeculativeDecodeCoordinator::verify_and_commit_candidate`, `KvRewindReceipt` |
| 20 | **MTP (Multi-Token Prediction)** | *Better & Faster Large Language Models via Multi-token Prediction* | Gloeckle et al. (Meta FAIR) | ICML 2024 | `arXiv:2404.19737` | L3 `MtpDepthHead`, `MtpModuleChain`; L5 `SpecDraftStrategy::MtpChain` |
| 21 | **DeepSeek-V3 (순차 MTP)** | *DeepSeek-V3 Technical Report* | DeepSeek-AI | 2024년 12월 | `arXiv:2412.19437` | L3 `MtpDepthHead`, `MtpModuleChain::compute_mtp_training_loss` |
| 22 | **Medusa** | *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* | Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee et al. (Princeton / Together AI / UIUC / CMU) | ICML 2024 | `arXiv:2401.10774` | L5 `SpecDraftStrategy::MedusaHeads`, `SpecTreeCandidate` |
| 23 | **EAGLE** | *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (PKU / MSR / Waterloo / Vector) | ICML 2024 | `arXiv:2401.15077` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate`, `SpeculativeDecodeCoordinator` |
| 24 | **EAGLE-2** | *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | EMNLP 2024 | `arXiv:2406.16858` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate` (동적 트리 `parent_indices` / `depths`) |
| 25 | **EAGLE-3** | *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | 2025년 3월 | `arXiv:2503.01840` | L3 `DraftContext::target_layer_contexts`; L5 `SpecDraftStrategy::EagleTree` |
| 26 | **DFlash** | *DFlash: Block Diffusion for Flash Speculative Decoding* | Jian Chen, Yesheng Liang, Zhijian Liu (UC San Diego) | 2026년 2월 | `arXiv:2602.06036` | L3 `DFlashBlockDiffusionDrafter`, `DrafterKind::DFlashBlockDiffusion`; L5 `SpecDraftStrategy::DFlashBlockDiffusion` |
| 27 | **DSpark** | *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation* | Xin Cheng, Xingkai Yu, Chenze Shao et al. (Peking University / DeepSeek-AI) | 2026년 7월 | `arXiv:2607.05147` | L3 `DSparkConfidenceDrafter`, `VerificationLengthScheduler`, `HardwareAwareConfidenceScheduler`; L5 `SpecDraftStrategy::DSparkConfidence` |
| 28 | **NAVER DLoop** | *DLoop: Looped Speculative Decoding* | Geonmo Gu, Byeongho Heo, HeeJae Jun, Yoohoon Kang, Sangmin Lee, Sangdoo Yun, Dongyoon Han (NAVER AI Lab / NAVER AI Search Platform / Korea University) | 2026년 10월 | `arXiv:2610.07659` | L3 `DLoopConfidenceMetric`, `dloop_stage_confidence`, `DLoopConfig`, `DLoopStageRecord`, `DLoopLoopedProposal`, `DLoopLoopAwareLossReport`, `compute_dloop_loop_aware_loss`, `DLoopSpeculativeDrafter<D>`; L5 `SpecDraftStrategy::DLoopConfidenceGated` |
| 29 | **Continuous Depth Batching (CDB)** | *Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching* | Kristian Schwethelm, Daniel Rueckert, Georgios Kaissis | 2026년 8월 | `arXiv:2608.09444` | L5 `PendingDepthToken`, `CdbStepReport`, `CdbStats`, `ContinuousDepthBatcher`, `CrossLoopBatchScheduler` |
| 30 | **Parallel Loop Transformer (PLT)** | *Parallel Loop Transformer for Efficient Test-Time Computation Scaling* | Bohong Wu et al. (ByteDance Seed) | 2025년 10월 | `arXiv:2510.24824` | L5 `CrossLoopWave`, `CrossLoopBatchScheduler`, `LoopFoldPlanner` |
| 31 | **WaveFront Decoding (WFD)** | *WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models* | Ha & Kim | 2026년 9월 | `arXiv:2609.23033` | L5 `LoopFoldEntry`, `LoopFoldWave`, `LoopFoldSchedule`, `LoopFoldPlanner` |
| 32 | **LoopFold** | *LoopFold: Parallelizing Recurrent Depth in Looped Transformers* | Feichen Song, Boyi Zeng, Yiqin Hao, Shixiang Song, He Li, Yizhou Yang, Zitong Wang, Yifan Liu, Ziwei He, Zhouhan Lin | 2026년 10월 | `arXiv:2610.35556` | L5 `LoopFoldPlanner`, `LoopFoldSchedule`; `Dory2Llm::forward_loop_folded_prefill` |
| 33 | **LoopCache** | *LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers* | Zizhuo Fu, Haochen Huang, Shengxuan Qiu, Linye Wei, Ziyu Tang, Runsheng Wang, Meng Li | 2026년 11월 | `arXiv:2611.24301` | L5 `LoopCacheTokenRole`, `LoopCacheAlignedBatch`, `LoopCacheCycleBatcher` |
| 34 | **Knowledge Distillation** | *Distilling the Knowledge in a Neural Network* | Geoffrey Hinton, Oriol Vinyals, Jeff Dean (Google) | 2015 (NIPS 2014 Workshop) | `arXiv:1503.02531` | L6 `DepthDistillationConfig` ($T^2$ 스케일링), `depth_distillation_step`, `DepthDistillationTrainer` |
| 35 | **CUDA L2 Cache Persistence** | *CUDA C++ Programming Guide — L2 Cache Access Management (`cudaAccessPolicyWindow` / `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`)* | NVIDIA Developer Documentation | CUDA 11.0+ (SM 8.0+) | `https://docs.nvidia.com/cuda/cuda-c-programming-guide/#l2-cache-access-management` | L0 `L2AccessProperty`, `L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`; L5 `GpuL2HardwareProfile`, `LoopedL2ResidencyPlanner` |

---

## 3. Layer 0: 하드웨어 L2 캐시 영속성 피닝 (`synop-hal`)

### 연구 및 하드웨어 근거
- **명세:** NVIDIA CUDA 11.0+ L2 Cache Access Management (`cudaAccessPolicyWindow`, `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`, `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`, `cuCtxResetPersistingL2Cache`, Ampere SM 8.0 이상).
- **핵심 통찰:** 가중치 공유 루프 코어와 전역 공유 FFN 풀(`SharedMemoryFfnPool`, `Dory2Llm::recurrent_layers`)은 $k = 1, 2, \dots, K$ 루프마다 동일한 가중치 텐서를 반복 판독합니다. L2 캐시 영속 예약 영역(set-aside)을 확보하고 가중치 버퍼에는 `Persisting`, 일회성 활성화 텐서에는 `Streaming` 정책을 부여하면, $2 \dots K$번째 루프에서 HBM/GDDR(1–8 TB/s)을 다시 읽지 않고 온칩 L2 SRAM(5–24 TB/s)에서 바로 가중치를 공급받을 수 있습니다.

### 객체별 상세 해부 (`crates/synop-hal/src/`)

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 1 | `L2AccessProperty` | `enum` (`#[repr(i32)]`) | `crates/synop-hal/src/core/types.rs` |
| 2 | `L2CacheCapabilities` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 3 | `L2AccessPolicyWindow` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 4 | `HardwareDevice` L2 영속성 API | `trait` 메서드 + `CudaDevice` 구현 | `crates/synop-hal/src/core/device.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs` |
| 5 | `StreamL2PinGuard<'a>` | `struct` (RAII) | `crates/synop-hal/src/core/device.rs` |

#### 1. `L2AccessProperty` (`synop_hal::L2AccessProperty`)
- **정의:** CUDA `CUaccessProperty`와 바이트 단위로 일치하는 `#[repr(i32)]` 4바이트 ABI 고정 열거형입니다(`Normal = 0` 기본값, `Streaming = 1`, `Persisting = 2`).
- **불변식 및 계층 간 역할:** 컴파일 타임에 `size_of::<L2AccessProperty>() == 4`를 검증하며, `accel/cuda/driver/ffi_vtable.rs`에서 `CU_ACCESS_PROPERTY_*`로 1:1 변환됩니다.

#### 2. `L2CacheCapabilities` (`synop_hal::L2CacheCapabilities`)
- **필드:** `l2_cache_bytes: usize`, `max_persisting_l2_bytes: usize`, `max_access_policy_window_bytes: usize`, `supports_l2_pinning: bool`.
- **생성자 및 하드웨어 탐지:** `L2CacheCapabilities::unsupported_with_l2(l2_bytes)`는 CPU·Metal·SM80 미만 GPU에서 안전한 폴백 값을 반환합니다. CUDA 백엔드에서는 `CudaDevice`가 `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`와 `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE`를 조회해 `supports_l2_pinning = vtable.supports_l2_persistence_api() && max_persisting_l2_bytes > 0 && max_access_policy_window_bytes > 0`를 설정합니다.
- **계층 간 역할:** Layer 5 `GpuL2HardwareProfile::from_hal_capabilities`와 `LoopedL2Plan::try_pin_buffer`의 입력으로 직접 소비됩니다.

#### 3. `L2AccessPolicyWindow` (`synop_hal::L2AccessPolicyWindow`)
- **필드:** `base_ptr: u64`, `num_bytes: usize`, `hit_ratio: f32`, `hit_prop: L2AccessProperty`, `miss_prop: L2AccessProperty`.
- **메서드 및 불변식:**
  - `persisting(base_ptr, num_bytes, hit_ratio) -> HalResult<Self>`: `hit_prop = Persisting`, `miss_prop = Streaming`으로 구성하며, `num_bytes > 0 && base_ptr == 0`(`HalError::NullPointer`)이나 `[0.0, 1.0]` 밖의 비유한/범위 이탈 `hit_ratio`를 즉시 거부합니다.
  - `disabled() -> Self`: CUDA 명세 표준 해제 윈도우(`num_bytes = 0`, `Normal`/`Normal`)를 반환합니다.
  - `validate() -> HalResult<()>`: CUDA 규격에 따라 `miss_prop == Persisting` 조합을 추가 차단합니다.
  - `is_disabled() -> bool`: `self.num_bytes == 0` 여부를 반환합니다.

#### 4. `HardwareDevice` L2 영속성 트레이트 API 및 `CudaDevice` 디스패치
- **트레이트 메서드 (`crates/synop-hal/src/core/device.rs`):**
  - `l2_cache_capabilities(&self) -> L2CacheCapabilities`
  - `set_persisting_l2_cache_size(&self, bytes: usize) -> HalResult<usize>`
  - `reset_persisting_l2_cache(&self) -> HalResult<()>`
  - `set_stream_l2_access_window(&self, stream: &dyn ExecutionStream, window: &L2AccessPolicyWindow) -> HalResult<()>`
  - `clear_stream_l2_access_window(&self, stream: &dyn ExecutionStream) -> HalResult<()>` (기본 구현으로 `L2AccessPolicyWindow::disabled()` 제출).
- **CUDA 드라이버 바인딩 (`crates/synop-hal/src/accel/cuda/driver/backend.rs`):** 요청 바이트를 `max_persisting_l2_bytes`로 클램핑해 `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`를 호출하고, `cuCtxResetPersistingL2Cache()`를 실행하며, `window.num_bytes <= max_access_policy_window_bytes`를 검증한 뒤 64바이트 `CuStreamAttrValue`를 패킹해 `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)`로 전달합니다.

#### 5. `StreamL2PinGuard<'a>` (`synop_hal::StreamL2PinGuard`)
- **비공개 필드:** `device: &'a dyn HardwareDevice`, `stream: &'a dyn ExecutionStream`, `window: L2AccessPolicyWindow`, `active: bool`.
- **메서드 및 RAII 불변식:** `StreamL2PinGuard::pin(device, stream, window)`이 스트림에 윈도우를 바인딩합니다. `window()`와 `is_active()`로 상태를 조회하고, `release(self) -> HalResult<()>`는 명시적으로 윈도우를 해제하면서 `Drop`의 중복 호출을 방지합니다. 조기 오류 반환 시에도 `Drop`이 `clear_stream_l2_access_window`를 자동 실행해 잔류 영속 캐시 라인이 후속 비루프 커널의 L2 용량을 잠식하지 않도록 보장합니다.

---

## 4. Layer 1: 하이브리드 순환 · 루프 조건화 · 이산 확산 커널 (`synop-compute`)

### 연구 근거 및 핵심 수식
- **DeltaProduct (`arXiv:2502.10297`, Siems et al. 2025):** 기존 DeltaNet은 토큰당 rank-1 온라인 경사 하강을 1회만 수행합니다. DeltaProduct는 이를 토큰당 $n_h \ge 1$회 연속 rank-1 Householder 미세 스텝으로 일반화해 대각+rank-$n_h$ 상태 전이 행렬 $\prod_{j=1}^{n_h}(I - \beta_{t,j}\hat{k}_{t,j}\hat{k}_{t,j}^\top)$를 구성합니다. `allow_neg_eigval = true`로 $\beta_{t,j} \in (0, 2)$를 허용하면 음의 고유값(극한 $\beta \to 2$에서 Householder 반사)이 활성화되어 유한군 상태 추적과 길이 외삽 성능이 크게 향상됩니다.
- **DiT AdaLN (`arXiv:2212.09748`, Peebles & Xie 2023) 및 Dory 2.0 (`research.nvidia.com/labs/nemotron/dory2.0/`):** 루프 단계별 조건화를 위해 RMSNorm 위 아핀 변조(`adaln_rmsnorm`)와 루프 경계 상태 보간(`adaptive_delta_state_update`)이 필수적입니다.
- **이산 확산 어텐션 및 신뢰도 (`arXiv:2502.09992`, `arXiv:2503.09573`, `arXiv:2511.08923`):** Causal, Bidirectional, Sliding-Window, Block-Diffusion(BD3-LM), TiDAR Hybrid Prefix-Causal + Block-Bidirectional 마스크를 단일 디바이스 상주 온라인 소프트맥스 커널로 통합해 DLM 핫패스에서 호스트 동기화를 제거합니다.

### 객체별 상세 해부 (`crates/synop-compute/src/`)

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 6 | `gated_deltaproduct_recurrence` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 7 | `adaln_rmsnorm` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 8 | `adaptive_delta_state_update` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 9 | `BlockDiffMaskTag` | `enum` (`#[repr(u32)]`) | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 10 | `block_diffusion_attn_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 11 | `dlm_token_confidence_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 12 | `concat_last_dim_2d_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |

#### 6. `gated_deltaproduct_recurrence` (`synop_compute::gated_deltaproduct_recurrence`)
- **시그니처 및 텐서 계약:** `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]` (밀집 `F32`, 가변 상태, `H_v % H_k == 0`, `n_h >= 1`)를 받아 `[B, S, H_v, D_v]`를 반환합니다.
- **정확한 순환 수식:** 각 토큰 $t \in [0, S)$ 및 값 헤드 $h_v$(대응 키 헤드 $h_k = \lfloor h_v / (H_v / H_k) \rfloor$)에 대해:
  $$g_t = -\exp(a_{\log}[h_v]) \cdot \operatorname{softplus}(a_{t,h_v} + b_{\Delta t}[h_v]), \qquad S \leftarrow \exp(g_t)\, S$$
  각 Householder 스텝 $j = 0 \dots n_h - 1$에서:
  $$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + 10^{-6}}}, \quad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2 & \text{if } \texttt{allow\_neg\_eigval} \\ 1 & \text{otherwise} \end{cases}, \quad S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}(v_{t,j} - S^\top \hat{k}_{t,j})\right)^\top$$
  $$y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + 10^{-6}}\,\sqrt{D_k}}\right)$$
- **디스패치 및 계층 간 역할:** `NativeCuda`(`hcuda::cuda_gated_deltaproduct_recurrence`), `NativeCpu`, `HostBridged`를 지원하며 `SynOP-Serve::Dory2GatedDeltaProductLayer`의 핵심 연산을 수행합니다.

#### 7. `adaln_rmsnorm` (`synop_compute::adaln_rmsnorm`)
- **시그니처 및 텐서 계약:** `x: [..., D]`, `weight: [D]`, 브로드캐스트 가능한 `scale`·`shift`(`[D]` 또는 `[..., D]`), 유한 `eps >= 0.0` (밀집 `F32`).
- **수식:**
  $$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2, -1) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$
- **불변식 및 계층 간 역할:** `resolve_adaln_modulation`이 행별 변조와 단일 행 브로드캐스트를 판별해 불필요한 복사를 생략합니다. L3 `LoopedDiTBlock`과 `SynOP-Serve::Dory2AdaLn`에서 사용됩니다.

#### 8. `adaptive_delta_state_update` (`synop_compute::adaptive_delta_state_update`)
- **시그니처 및 텐서 계약:** `state: [..., D]`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]` (밀집 `F32`).
- **수식:**
  $$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$
  수치 안정화 $\operatorname{softplus}(u)$는 $u > 20$일 때 $u$, $u < -20$일 때 $e^u$, 그 외 $\ln(1 + e^u)$로 분기합니다.
- **계층 간 역할:** `SynOP-Serve::Dory2StateUpdate`의 루프 경계 상태 갱신을 담당합니다.

#### 9. `BlockDiffMaskTag` (`synop_compute::BlockDiffMaskTag`)
- **변형 (`#[repr(u32)]`):**
  - `Causal = 0`: $k_j \le q_i$
  - `Bidirectional = 1`: 전체 양방향 가시성 (LLaDA / Dream / DFlash)
  - `SlidingWindow = 2`: $k_j \le q_i < k_j + \text{param0}$
  - `BlockDiffusion = 3`: $B = \text{param0}$에 대해 $\lfloor k_j / B \rfloor \le \lfloor q_i / B \rfloor$ (BD3-LM / DiffusionGemma)
  - `HybridPrefixBidirectional = 4`: TiDAR 하이브리드 마스크 — 프리픽스 $[0, P)$($P = \text{param0}$)는 인과적이며, 서픽스 $q_i \ge P$는 클린 프리픽스 전체와 $\text{param1}$ 크기 서픽스 블록 내부를 양방향으로 참조합니다.

#### 10. `block_diffusion_attn_fwd` (`synop_compute::block_diffusion_attn_fwd`)
- **시그니처 및 텐서 계약:** `q: [B, H_q, S_q, D_k]`, `k: [B, H_kv, S_k, D_k]`, `v: [B, H_kv, S_k, D_v]` (`H_q % H_kv == 0`), `mask: BlockDiffMaskTag`, `param0`, `param1`, `softcap: f32`; `(out: [B, H_q, S_q, D_v], lse: [B, H_q, S_q])` 반환.
- **불변식 및 계층 간 역할:** CUDA NVRTC(`synop_block_diffusion_attn_fwd`)와 CPU에서 선택적 로짓 소프트캡 `softcap * tanh(score / softcap)`이 결합된 온라인 소프트맥스를 실행합니다. L3 `DFlashBlockDiffusionDrafter`와 `SynOP-Serve::DiffusionAdaptiveLlm`의 핵심 커널입니다.

#### 11. `dlm_token_confidence_fwd` (`synop_compute::dlm_token_confidence_fwd`)
- **시그니처 및 출력:** `logits: [N, V]` 또는 `[B, S, V]`와 `temperature: f32`($\ge 10^{-4}$ 클램프)를 받아 단일 CUDA NVRTC 패스(`synop_dlm_token_confidence_fwd`)로 디바이스 상주 4-튜플 `(pred_ids: I32, conf: F32, margin: F32, entropy: F32)`(argmax 토큰 ID, 최대 확률 $p_{(1)}$, top-2 마진 $p_{(1)} - p_{(2)}$, 섀넌 엔트로피)을 산출합니다.
- **계층 간 역할:** L3 `DiscreteDiffusionScheduler`, L3 `MtpModuleChain` · `DFlashBlockDiffusionDrafter` · `DSparkConfidenceDrafter`, 그리고 `SynOP-Serve::DiffusionAdaptiveLlm`에서 거대한 `[B, S, V]` 호스트 리드백을 제거합니다.

#### 12. `concat_last_dim_2d_fwd` (`synop_compute::concat_last_dim_2d_fwd`)
- **시그니처 및 역할:** 2D 마지막 축 디바이스 상주 결합 커널 `a: [N, Da], b: [N, Db] -> [N, Da + Db]` (`synop_concat_last_dim_2d_fwd`)으로, L3 `MtpDepthHead`와 `DSparkConfidenceDrafter`의 호스트 왕복을 없앱니다.

*(같은 `hybrid_ops.rs`의 보조 커널인 `causal_conv1d_silu`와 `rmsnorm_gated` 역시 `Dory2GatedDeltaProductLayer`의 인과 깊이별 합성곱 및 SiLU 게이티드 정규화 경로에 직접 결합됩니다.)*

---

## 5. Layer 3: 루프 트랜스포머 · 루프 확산 · Intern-S2-Mobius (`synop-nn`)

### 5.1 가중치 공유 순환 깊이 트랜스포머 (`crates/synop-nn/src/looped_transformer.rs`)

- **논문:**
  - **ACT** (*Adaptive Computation Time for Recurrent Neural Networks*, Graves 2016, `arXiv:1603.08983`): 스텝별 정지 확률 $p_k = \sigma(w_h^\top h_k + b_h)$를 누적해 $\sum_{j \le k} p_j \ge 1 - \epsilon$ 도달 시 조기 종료하고 잔여 가중치 $R = 1 - \sum_{j < k} p_j$로 볼록 가중합 $y = \sum_k w_k h_k$를 출력합니다.
  - **Universal Transformers** (Dehghani et al., ICLR 2019, `arXiv:1807.03819`): 공유 셀프 어텐션 + FFN 블록을 깊이 축으로 반복 적용하면서 스텝 좌표 임베딩과 ACT 조기 종료를 결합했습니다.
  - **Huginn-0125** (*Scaling up Test-Time Compute with Latent Reasoning*, Geiping et al. 2025, `arXiv:2502.05171`): `prelude -> K × shared core -> coda` 구조와 입력 재주입 어댑터로 연속 잠재 공간에서 테스트 타임 연산을 확장합니다.
  - **Ouro** (*Scaling Latent Reasoning via Looped Language Models*, Zhu et al. / ByteDance Seed 2025, `arXiv:2510.25741`): 7.7T 토큰으로 사전학습된 게이티드 LoopLM과 엔트로피 정규화 깊이 할당을 제시했습니다.

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 13 | `InputInjectionMode` | `enum` | `crates/synop-nn/src/looped_transformer.rs` |
| 14 | `LoopedTransformerConfig` | `struct` | `crates/synop-nn/src/looped_transformer.rs` |
| 15 | `LoopedTransformerBlock` | `struct` (`Module`, `PortModule`) | `crates/synop-nn/src/looped_transformer.rs` |

#### 13. `InputInjectionMode` (`synop_nn::InputInjectionMode`)
- **변형:** `None`(순수 순환 잔차 $h_{\text{in}} = h_k$), `Additive`(Universal Transformer / Inkling Mini 입력 앵커링 $h_{\text{in}} = h_k + x_0$, $k > 0$), `Gated`(Huginn/Ouro 볼록 앵커 게이트 $g = \sigma(W_g h_k)$, $h_{\text{in}} = g \odot h_k + (1 - g) \odot x_0$, $k > 0$).

#### 14. `LoopedTransformerConfig` (`synop_nn::LoopedTransformerConfig`)
- **필드:** `d_model`, `d_ff`, `min_loops`, `max_loops`, `input_injection: InputInjectionMode`, `use_step_embedding: bool`, `halting_threshold: Option<f32>`, `norm_eps: f32`.
- **프리셋:** `inkling_mini` (`Additive`, `use_step_embedding = true`, `halting_threshold = Some(0.92)`) 및 `huginn_gated` (`Gated`, `halting_threshold = None`).

#### 15. `LoopedTransformerBlock` (`synop_nn::LoopedTransformerBlock`)
- **필드:** `cfg`, `prelude_proj: Linear`, `recurrent_body: Vec<HybridSequenceBlock>`, `injection_gate: Option<Linear>`, `halting_gate: Option<Linear>`, `coda_norm: RmsNorm`.
- **포트 및 실행 불변식:** `PORT_LOOP_STEPS = "loop_steps"` 포트를 노출합니다. 임의의 `Vec<Arc<dyn SequenceMixer>>`(Softmax GQA/MLA, LinearAttention GDN/KDA, SSM `SsmBlock`)를 `recurrent_body`로 감싸며 `max_loops`와 무관하게 파라미터 수가 $O(1)$으로 유지됩니다. `forward_looped_with_overlay`는 `prelude_proj` 인코딩 $x_0$, 스텝별 입력 앵커링, 정현파 루프 스텝 임베딩 $e_k$ (`NoiseFlowScheduler::sinusoidal_timestep_embedding`, 기준 주기 `1_000.0`), 공유 코어 실행, 선택적 ACT 정지 게이트(`mean_dim(h, 1)` -> `halting_gate` -> `Sigmoid`, `k + 1 >= min_loops && cum_halt + p_k >= thresh` 시 종료), `coda_norm`을 차례로 수행하며 모든 루프에 `ParamOverlay`(LoRA/QLoRA)를 전파합니다.

---

### 5.2 루프 시각 확산, 이중 루프 상태 전달 및 무이음새 비디오 루핑 (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **논문:**
  - **Looped-DiT** (Chng et al., 2026년 9월, `arXiv:2609.40305`): 각 디노이징 스텝 내부에서 공유 DiT 블록을 $K$회 반복 실행하면서 루프 간 특징 붕괴를 방지하는 **Self-Modulating Attention**과 모든 중간 루프에 대한 **심층 감독(deep supervision)**을 도입했습니다.
  - **LoopMDM** (*Looped Diffusion Language Models*, Lee et al., 2026년 5월, `arXiv:2605.26106`) & **Don't Restart the Loop** (Angelis et al., 2026년 12월, `arXiv:2612.24815`): 매 디노이징 스텝마다 은닉 상태를 버리지 않고 외부 디노이징 스텝 $t$ 축의 **수평 전달(horizontal carry)**과 내부 깊이 루프 $k$ 축의 **수직 전달(vertical carry)**을 유지합니다.
  - **Mobius Video Looping** (*Mobius: Text to Seamless Looping Video Generation via Latent Shift*, Bi et al., SIGGRAPH / 2025년 2월, `arXiv:2502.20307`): 학습 없이 디노이징 스텝마다 잠재 프레임 축을 순환 시프트해 시작/끝 프레임의 경계 이음새를 제거합니다.

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 16 | `LoopedDiTConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 17 | `LoopedDiTBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 18 | `DualLoopStateCarry` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 19 | `LatentCycleShiftSchedule` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 16. `LoopedDiTConfig` (`synop_nn::LoopedDiTConfig`)
- **필드:** `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `use_swiglu: bool`, `qk_norm: bool`, `mask_mode: AttentionMaskMode`, `pos_encoding: PositionEncodingKind`, `norm_eps: f32`. `standard()`는 Bidirectional + SwiGLU + QK-Norm 구성을 생성합니다.

#### 17. `LoopedDiTBlock` (`synop_nn::LoopedDiTBlock`)
- **필드:** `cfg`, `norm1_weight`, `norm2_weight`, `ada_ln_proj: Linear` (`d_cond -> 6 * d_model`), `self_attn: UniversalAttention`, `self_mod_gate: Linear`, `mlp_gate: Option<Linear>`, `mlp_up: Linear`, `mlp_down: Linear`.
- **메서드 및 수식 불변식:**
  - `zero_init_adaln(&mut self, ctx)`: `ada_ln_proj` 가중치와 편향을 정확히 0으로 초기화해 AdaLN-Zero 항등 초기화(`arXiv:2212.09748`)를 적용합니다.
  - `forward_single_loop_with_overlay`: `SiLU(cond_k)`를 6개 청크(`shift_msa`, `scale_msa`, `tanh(gate_msa)`, `shift_mlp`, `scale_mlp`, `tanh(gate_mlp)`)로 분해하고, Layer 1 `adaln_rmsnorm` -> **Self-Modulating Attention** ($\text{attn\_mod} = \text{attn\_raw} \odot \sigma(W_{\text{sm}} h_{\text{mod1}})$) -> `gated_residual` -> FFN `adaln_rmsnorm` -> SwiGLU/GELU FFN -> `gated_residual` 순으로 실행합니다.
  - `forward_looped` / `forward_looped_with_overlay`: `K = cond_per_loop.len()`회 공유 가중치 반복을 수행하고 `collect_deep_supervision == true`일 때 중간 출력 $K$개를 전부 수집해 반환합니다.

#### 18. `DualLoopStateCarry` (`synop_nn::DualLoopStateCarry`)
- **필드:** `d_model`, `norm_eps`, `cur_norm: RmsNorm`, `horiz_norm: RmsNorm`, `vert_norm: RmsNorm`, `horiz_gate_proj: Linear` (`2D -> D`), `vert_gate_proj: Linear` (`2D -> D`).
- **메서드 및 수식 불변식:** `carry_step` / `carry_step_with_overlay`는 2D `[N, D]` 또는 3D `[B, S, D]` `h_cur`와 선택적 `h_prev_step_opt`(수평 $t$ 축), `h_prev_loop_opt`(수직 $k$ 축)을 받아 활성 축마다 볼록 시그모이드 보간을 수행합니다:
  $$g = \sigma\!\left(W \left[\operatorname{RMSNorm}(h_{\text{acc}});\,\operatorname{RMSNorm}(h_{\text{prev}})\right] + b\right) \in (0, 1), \qquad h_{\text{acc}} \leftarrow h_{\text{acc}} + g \odot (h_{\text{prev}} - h_{\text{acc}})$$
  고정점 보존($h_{\text{prev}} = h_{\text{acc}} \implies \text{출력} = h_{\text{acc}}$)과 임의 깊이 $t \times k$ 궤적에서의 엄격한 진폭 유계성을 보장합니다. `SynOP-Serve::DiffusionAdaptiveLlm`의 `loop_mdm`/`dloop_dlm` 백본에 직접 장착됩니다.

#### 19. `LatentCycleShiftSchedule` (`synop_nn::LatentCycleShiftSchedule`)
- **필드:** `num_frames: usize`, `stride: usize`.
- **메서드 및 비트 정밀 가역성:** `step_shift_offset`은 오버플로 안전한 `u128` 모듈러 곱 `(step_idx * stride) % num_frames`를 계산합니다. `shift_frames`와 `unshift_frames`는 4D `[B, F, S, D]` 비디오 잠재 텐서의 프레임 축(`dim = 1`)에 `roll(ctx, x, -k, 1)`과 `roll(ctx, x, +k, 1)`을 적용해 `unshift(shift(x, k), k) == x`의 비트 단위 완전 가역성을 보장합니다. 인스턴스 헬퍼로 `offset_at`, `shift_at_step`, `unshift_at_step`을 제공합니다.

---

### 5.3 지식-추론 분리: Intern-S2-Mobius (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **논문:** *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (Shanghai AI Laboratory, 2026년 8월, `arXiv:2608.14290`).
- **핵심 통찰:** 기존 트랜스포머는 사실 지식 저장(층별 FFN)과 조합 추론(층별 셀프 어텐션)을 층 단위로 강하게 결합합니다. Mobius-v0 / Intern-S2-Mobius는 이를 **(1) 전역 단일 공유 희소 라우팅 FFN 메모리 풀**, **(2) 은닉 상태 캐리어를 통해 공유 풀을 반복 조회하는 $M$개의 독립 셀프 어텐션 추론기(Reasoners)**, **(3) 깊은 단계가 얕은 표현을 다시 참조하고 얕은 단계가 전역 컨텍스트에 접근하도록 잇는 Indirect Backward Residual**로 분리합니다. 7B 스크래치 학습에서 62.6%의 학습 데이터만으로 밀집 7B 기준선에 필적하며, 35B 모델에서는 동적 잠재 추론으로 종단 간 추론 속도를 거의 $4\times$ 가속한 것으로 보고되었습니다.

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 20 | `SharedMemoryFfnPool` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 21 | `MobiusBackwardResidual` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 22 | `MobiusAttentionReasoner` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 23 | `MobiusDecoupledConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 24 | `MobiusReasoningOutput` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 25 | `MobiusDecoupledBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 20. `SharedMemoryFfnPool` (`synop_nn::SharedMemoryFfnPool`)
- **필드:** `d_model`, `d_ff`, `num_experts`, `top_k`, `norm: RmsNorm`, `router: Linear`, `expert_bank: SwiGluExpertBank`.
- **메서드 및 불변식:** `query_memory` / `query_memory_with_overlay`는 `[N, D]` 또는 `[B, S, D]` 입력을 정규화한 뒤 `router` 소프트맥스 상위 `top_k` 확률을 재정규화하고, Layer 1 `moe_topk_permute_fwd` -> `SwiGluExpertBank::forward_grouped_with_overlay` -> `moe_unpermute_combine_fwd` 경로로 SwiGLU 전문가를 실행해 `(memory_output, selected_expert_ids)`를 반환합니다. `expert_load_histogram`으로 전문가 부하 분포를 집계하며, `Arc<SharedMemoryFfnPool>`로 공유되어 모든 블록·추론기 간 파라미터 중복이 0바이트입니다.

#### 21. `MobiusBackwardResidual` (`synop_nn::MobiusBackwardResidual`)
- **필드:** `d_model`, `capacity`, `norm_eps`, `carrier_norm: RmsNorm`, `query_proj: Linear`, `carrier_proj: Linear`, `bwd_gate_proj: Linear` (`2D -> D`), 비공개 `carriers: Vec<DenseTensor>`, `ring_cursor: usize`.
- **메서드 및 수식 불변식:** `capacity >= 2`일 때 슬롯 `0`에 얕은 앵커 표현을 고정 보존하고 슬롯 `1..capacity`를 최근 깊은 상태로 순환 갱신합니다(`push_carrier`, `clear_carriers`, `carrier_count`, `carriers`, `step_and_fuse`). `fuse_with_carriers`는 캐리어 뱅크에 대한 내용 기반 소프트 어텐션과 게이티드 역방향 잔차 결합을 수행합니다:
  $$\alpha_i = \operatorname{softmax}_i\!\left(\frac{\langle W_q h_{\text{cur}},\,\operatorname{RMSNorm}(c_i)\rangle}{\sqrt{D}}\right), \qquad m = \sum_i \alpha_i c_i$$
  $$h_{\text{out}} = h_{\text{cur}} + \sigma\!\left(W_g [h_{\text{cur}};\, m]\right) \odot W_p(m)$$

#### 22. `MobiusAttentionReasoner` (`synop_nn::MobiusAttentionReasoner`)
- **필드 및 메서드:** `norm: RmsNorm`, `self_attn: UniversalAttention`. `forward_with_overlay`가 Pre-RMSNorm GQA 셀프 어텐션 잔차 $h \leftarrow h + \operatorname{Attn}(\operatorname{RMSNorm}(h))$를 수행하며, 각 추론기가 고유 어텐션 가중치를 보유한 채 단일 공유 FFN 풀을 질의합니다.

#### 23. `MobiusDecoupledConfig` (`synop_nn::MobiusDecoupledConfig`)
- **필드:** `d_model`, `d_ff`, `n_heads`, `n_kv_heads`, `num_reasoners` ($M$), `num_memory_experts`, `memory_top_k`, `carrier_capacity`, `qk_norm`, `mask_mode`, `pos_encoding`, `norm_eps`. `standard(...)`는 `carrier_capacity = num_reasoners.max(2) + 1`을 기본 설정합니다.

#### 24. `MobiusReasoningOutput` (`synop_nn::MobiusReasoningOutput`)
- **필드:** `hidden: DenseTensor`, `loop_states: Vec<DenseTensor>`(각 외부 추론 루프 종료 스냅샷), `expert_routing_history: Vec<Vec<usize>>`(각 `(loop, reasoner)` 호출의 선택된 전문가 ID), `carrier_snapshots: Vec<DenseTensor>`.

#### 25. `MobiusDecoupledBlock` (`synop_nn::MobiusDecoupledBlock`)
- **필드:** `cfg`, `reasoners: Vec<MobiusAttentionReasoner>`, `shared_memory: Arc<SharedMemoryFfnPool>`, `backward_residual: MobiusBackwardResidual`.
- **생성자 및 실행 흐름:** `new()`는 새 공유 풀을 생성하고 `with_shared_memory()`는 외부 전역 `Arc<SharedMemoryFfnPool>`을 바인딩합니다. `forward_reasoning` / `forward_reasoning_with_overlay`는 지역 캐리어 뱅크 슬롯 `0`을 `x`로 시드한 뒤 `num_loops` 사이클을 실행하며, 각 추론기 $r \in 0..M$마다 **(1)** 셀프 어텐션 추론 -> **(2)** `shared_memory.query_memory_with_overlay` 잔차 합산 -> **(3)** `backward_residual.fuse_with_carriers` 및 캐리어 링 적재를 순서대로 실행합니다.

---

## 6. Layer 3: 이산 확산 언어 모델 (`synop-nn::discrete_diffusion`)

### 연구 근거 및 핵심 수식
- **MDLM (`arXiv:2406.07524`, Sahoo et al., NeurIPS 2024):** 흡수 상태 `[MASK]` 연속 시간 이산 확산의 라오-블랙웰화(Rao-Blackwellized) ELBO 가중치 $w(t) = |\alpha'_t| / (1 - \alpha_t)$를 도출했습니다.
- **LLaDA (`arXiv:2502.09992`, Nie et al. 2025):** 선형 마스킹 $\alpha_t = 1 - t$(가중치 $1/t$), 몫+나머지 균등 전송 예산 `get_num_transfer_tokens`, Low-Confidence 언마스킹 및 Semi-AR 블록 디코딩을 정립했습니다.
- **Dream 7B (`arXiv:2508.15487`, Ye et al. 2025):** top-2 확률 마진(`TopKMargin`)과 엔트로피 기반 병렬 언마스킹을 지원하는 7B 오픈 확산 LLM입니다.
- **Block Diffusion / BD3-LM (`arXiv:2503.09573`, Arriola et al., ICLR 2025 Oral):** 블록 간 인과 어텐션과 블록 내 양방향 확산을 결합해 임의 길이 생성과 블록 단위 KV 캐시 재사용을 동시에 달성했습니다.
- **TiDAR (`arXiv:2511.08923`, Liu et al. / NVIDIA 2025):** *"Think in Diffusion, Talk in Autoregression"* — 단일 순전파(`HybridPrefixBidirectional`) 안에서 클린 프리픽스는 이전 드래프트를 자기회귀적으로 무손실 검증하고 서픽스는 다음 블록을 이산 확산으로 병렬 드래프팅하며, AR + 확산 결합 손실로 학습합니다.

### 객체별 상세 해부 (`crates/synop-nn/src/discrete_diffusion.rs`)

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 26 | `token_distribution_entropy` | `fn` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 27 | `DiscreteNoiseSchedule` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 28 | `RemaskPolicy` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 29 | `UnmaskStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 30 | `TiDarJointLossReport` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 31 | `TiDarDualStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 32 | `DiscreteDiffusionScheduler` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |

#### 26. `token_distribution_entropy` (`synop_nn::token_distribution_entropy`)
- `synop_math::probability::shannon_entropy`를 호출해 확률 분포의 정확한 섀넌 엔트로피(nats)를 `f64`로 산출한 뒤 `f32`로 반환합니다.

#### 27. `DiscreteNoiseSchedule` (`synop_nn::DiscreteNoiseSchedule`)
- **변형:** `LinearMask { min_t }`, `CosineMask { min_t }`, `LogLinear { eps }`.
- **메서드:** `mask_prob(t)`는 $t$ (`LinearMask`), $1 - \cos^2(\frac{\pi}{2} t)$ (`CosineMask`), $\varepsilon + (1 - \varepsilon)t$ (`LogLinear`)를 반환합니다. `elbo_weight(t)`는 각 스케줄의 정확한 연속 시간 ELBO 중요도 가중치($1/t$, 코사인 도함수 비, $\frac{1}{\varepsilon + (1-\varepsilon)t}$)를 계산합니다.

#### 28. `RemaskPolicy` (`synop_nn::RemaskPolicy`)
- **변형:**
  - `LowConfidence`: LLaDA 대표 전략 — 최대 확률 $p_{(1)}$ 상위 $k$개 마스크 위치를 언마스킹합니다.
  - `TopKMargin`: Dream/DiffusionGemma 전략 — top-2 확률 마진 $p_{(1)} - p_{(2)}$ 상위 $k$개 위치를 언마스킹합니다.
  - `EntropyThreshold { max_entropy, min_unmask_per_step }`: 엔트로피가 `max_entropy` 이하인 모든 위치를 병렬 언마스킹하되 최소 `min_unmask_per_step`개를 보장합니다.
  - `Random`: 무상태 `Philox4x32` 균등 난수 언마스킹.
  - `SemiArBlock { block_size }`: 가장 왼쪽의 미완료 `block_size` 블록을 `LowConfidence`로 우선 마감해 블록 단위 KV 캐시 전진을 지원합니다.

#### 29. `UnmaskStepOutcome` (`synop_nn::UnmaskStepOutcome`)
- **필드:** `next_tokens: Vec<Vec<u32>>`, `confidences: Vec<Vec<f32>>`, `newly_unmasked_total: usize`, `remaining_masks_total: usize`.

#### 30. `TiDarJointLossReport` (`synop_nn::TiDarJointLossReport`)
- **필드:** `total_loss`, `ar_prefix_ce`, `diffusion_block_ce`, `masked_tokens_evaluated`.

#### 31. `TiDarDualStepOutcome` (`synop_nn::TiDarDualStepOutcome`)
- **필드:** `accepted_count: usize`, `committed_tokens: Vec<u32>`(수락 토큰 + 보장된 AR 보너스/보정 토큰 1개), `next_draft_block: Vec<u32>`, `next_draft_confidences: Vec<f32>`.

#### 32. `DiscreteDiffusionScheduler` (`synop_nn::DiscreteDiffusionScheduler`)
- **필드 및 프리셋:** `mask_token_id`, `vocab_size`, `schedule`, `remask_policy`, `temperature`. 프리셋: `llada_default`, `diffusion_gemma_default`, `tidar_default`.
- **메서드 및 결정성 불변식:**
  - `get_num_transfer_tokens(n_masked, steps)`: 공식 LLaDA 몫+나머지 균등 예산(`base + (i < rem)`).
  - `forward_corrupt_tokens` / `forward_corrupt_batch`: 도메인 분리 L0 `Philox4x32`(`RngDomain::DLM_CORRUPT`)로 프롬프트 이후 토큰을 독립 마스킹하며, `t > 0`일 때 비편향 Lemire 추출(`sample_bounded_u64`)로 최소 1개 마스크를 보장합니다.
  - `compute_masked_diffusion_elbo_loss`: 정확한 가중 ELBO 손실 $\mathcal{L} = \frac{w(t)}{|\mathcal{M}_t|}\sum_{i \in \mathcal{M}_t} -\ln p_\theta(x_0^i \mid x_t)$.
  - `compute_tidar_joint_loss`: 클린 프리픽스 $[0..P-1]$ AR 교차 엔트로피와 서픽스 $[P..S]$ 확산 마스크 ELBO의 가중합 $\lambda_{\text{ar}}\mathcal{L}_{\text{AR}} + \lambda_{\text{diff}}\mathcal{L}_{\text{diff}}$.
  - `reverse_unmask_step`: L1 `dlm_token_confidence_fwd` 실행 후 소프트맥스 이전 `[MASK]` 억제가 적용된 `sample_gumbel_max_logits`(`RngDomain::DLM_SAMPLE`)로 샘플링하고 `remask_policy`를 적용합니다.
  - `tidar_verify_and_draft_step`: 단일 패스 로짓 `[1, P + K, V]`에서 프리픽스 구간은 53비트 `Philox4x32`(`RngDomain::SPEC_VERIFY`) 및 정확한 Leviathan 잔차 분포(`sample_lossless_residual_f64`)로 무손실 검증하고, 동시에 서픽스 구간에서 다음 병렬 확산 드래프트 블록을 추출합니다.

---

## 7. Layer 3: 추론 드래프팅 SPI 및 NAVER DLoop (`synop-nn::speculative_draft`)

### 연구 근거 및 핵심 수식
- **Speculative Decoding (`arXiv:2211.17192`, Leviathan et al., ICML 2023; `arXiv:2302.01318`, Chen et al. 2023):** 드래프트 토큰 $x_k$를 확률 $\min(1, p(x_k)/q(x_k))$로 수락하고 기각 시 잔차 분포 $\operatorname{norm}(\max(0, p - q))$에서 재샘플링해 타깃 모델과 수학적으로 동일한 분포를 유지합니다. 기대 수락 길이는 $E[A(L)] = 1 + \sum_{k=1}^{L}\prod_{j=0}^{k-1}\alpha_j$입니다.
- **Multi-Token Prediction (`arXiv:2404.19737`, Gloeckle et al., ICML 2024; `arXiv:2412.19437`, DeepSeek-V3):** DeepSeek-V3는 임베딩과 LM 헤드를 공유하는 순차 MTP 체인 $h^{(k)} = \operatorname{MTP}_k(\operatorname{RMSNorm}(h^{(k-1)}), \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k})))$으로 학습 보조 손실과 다중 토큰 드래프팅을 통합합니다.
- **DFlash (`arXiv:2602.06036`, Chen, Liang & Liu, UC San Diego 2026):** 타깃 다층 KV 컨텍스트를 주입한 경량 1-패스 비인과 블록 확산 드래프터(`drafter_forward_passes == 1`)로 전체 드래프트 블록을 한 번에 병렬 생성합니다.
- **DSpark (`arXiv:2607.05147`, Cheng, Yu, Shao et al., PKU / DeepSeek-AI 2026):** 저랭크 게이티드 RNN 반(半)-자기회귀 드래프터에 보정된 수락 신뢰도 헤드와 하드웨어 지연 루프라인 기반 동적 검증 길이 스케줄러 $L^\star = \arg\max_L \frac{E[A(L)]}{T_{\text{draft}}(L) + T_{\text{ver}}(L)}$를 결합했습니다.
- **NAVER AI Lab DLoop (`arXiv:2610.07659`, Gu, Heo, Jun, Kang, Lee, Yun & Han, 2026년 10월):** 고성능 드래프터에서 매 스테이지마다 무거운 타깃 검증을 수행하는 낭비를 줄이기 위해, 스테이지 신뢰도 $c_s \ge \tau$인 동안 드래프터 자신의 미검증 은닉 상태 $\tilde{h}$를 다음 스테이지로 연쇄 전달해 다단계 연속 드래프팅을 수행하고, 추가 파라미터 없는 **루프 인지 학습(loop-aware training)**으로 분포 이동을 해소합니다(EAGLE-3, DFlash, Domino, DSpark, MTP 전반에서 5%–41% 무손실 가속).

### 객체별 상세 해부 (`crates/synop-nn/src/speculative_draft.rs`)

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 33 | `DrafterKind` | `enum` | `crates/synop-nn/src/speculative_draft.rs` |
| 34 | `DraftContext` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 35 | `DraftProposal` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 36 | `VerificationLengthScheduler` | `trait` (동적 디스패치 안전) | `crates/synop-nn/src/speculative_draft.rs` |
| 37 | `StaticVerificationScheduler` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 38 | `HardwareAwareConfidenceScheduler` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 39 | `SpeculativeDrafter` | `trait` (동적 디스패치 안전) | `crates/synop-nn/src/speculative_draft.rs` |
| 40 | `MtpDepthHead` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 41 | `MtpModuleChain` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 42 | `DFlashBlockDiffusionDrafter` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 43 | `DSparkConfidenceDrafter` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 44 | `DLoopConfidenceMetric` | `enum` | `crates/synop-nn/src/speculative_draft.rs` |
| 45 | `dloop_stage_confidence` | `fn` | `crates/synop-nn/src/speculative_draft.rs` |
| 46 | `DLoopConfig` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 47 | `DLoopStageRecord` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 48 | `DLoopLoopedProposal` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 49 | `DLoopLoopAwareLossReport` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 50 | `compute_dloop_loop_aware_loss` | `fn` | `crates/synop-nn/src/speculative_draft.rs` |
| 51 | `DLoopSpeculativeDrafter<D>` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |

#### 33. `DrafterKind` (`synop_nn::DrafterKind`)
- **변형:** `MtpChain`, `DFlashBlockDiffusion`, `DSparkConfidence`. `FrontierSpeculativeBridge::strategy_descriptor`에서 L5 `SpecDraftStrategy`로 매핑됩니다.

#### 34. `DraftContext` (`synop_nn::DraftContext`)
- **필드:** `last_hidden: DenseTensor` (`[B, D]`), `anchor_tokens: Vec<u32>` (`[B]`), `target_layer_contexts: Vec<DenseTensor>` (DFlash / EAGLE-3 다층 타깃 은닉·KV 스냅샷 `[L_sel][B, S_ctx, D]`).

#### 35. `DraftProposal` (`synop_nn::DraftProposal`)
- **필드:** `kind: DrafterKind`, `draft_tokens: Vec<Vec<u32>>`, `draft_probs: Vec<Vec<f32>>`, `step_confidences: Vec<Vec<f32>>`, `drafter_forward_passes: usize`, `draft_logits: Option<DenseTensor>` (`[B, K, V]`), 그리고 DLoop 스테이지 연쇄의 핵심 입력인 `final_hidden: Option<DenseTensor>` ($\tilde{h} \in \mathbb{R}^{B \times D}$).

#### 36. `VerificationLengthScheduler` (`synop_nn::VerificationLengthScheduler`)
- **트레이트 메서드:** `scheduler_name()`, `min_draft_len()`, `max_draft_len()`, `should_stop_drafting(step_confidences)`, `choose_verify_length(step_confidences)`. 컴파일 타임 `const _: Option<&dyn VerificationLengthScheduler> = None`으로 객체 안전성을 보장합니다.

#### 37. `StaticVerificationScheduler` (`synop_nn::StaticVerificationScheduler`)
- **필드 및 동작:** 고정 검증 예산 `draft_len: usize`. `draft_len.max(1)`에 도달하면 드래프팅을 중단하고 `step_confidences.len().min(draft_len).max(1)`을 반환합니다.

#### 38. `HardwareAwareConfidenceScheduler` (`synop_nn::HardwareAwareConfidenceScheduler`)
- **필드 (기본값):** `min_len = 1`, `max_len = 16`, `target_base_latency = 1.0`, `target_per_token_latency = 0.04`, `draft_per_token_latency = 0.06`, `survival_stop_threshold = 0.25`.
- **수학적 불변식:** 누적 생존 확률 $\prod_j c_j < \tau_{\text{stop}}$이면 즉시 드래프팅을 조기 중단하고(`should_stop_drafting`), 초당 토큰 처리량을 최대화하는 최적 검증 길이 $L^\star$를 폐형식으로 선택합니다:
  $$L^\star = \arg\max_{L \in [L_{\min}, L_{\max}]} \frac{1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} c_j}{t_0 + (t_{\text{ver}} + t_{\text{draft}}) L}$$

#### 39. `SpeculativeDrafter` (`synop_nn::SpeculativeDrafter`)
- **트레이트 메서드:** `drafter_name()`, `drafter_kind()`, `vocab_size()`, `d_model()`, `max_draft_tokens()`, `propose_draft(ctx, draft_ctx, scheduler, prefix, overlay) -> ComputeResult<DraftProposal>`. 동적 디스패치(`&dyn SpeculativeDrafter`) 안전성이 컴파일 타임에 검증됩니다.

#### 40. `MtpDepthHead` (`synop_nn::MtpDepthHead`)
- **필드 및 순전파:** `norm_hidden: RmsNorm`, `norm_embed: RmsNorm`, `fuse_proj: Linear` (`2D -> D`), `refine_proj: Linear` (`D -> D`). `step()`은 `concat_last_dim_2d_fwd(RMSNorm(h_prev), RMSNorm(tok_emb))` -> `fuse_proj` -> `fused + refine_proj(SiLU(fused))`를 수행합니다.

#### 41. `MtpModuleChain` (`synop_nn::MtpModuleChain`)
- **필드 및 메서드:** `d_model`, `vocab_size`, `depth`, `loss_weight`, `shared_embed`, `shared_lm_head`, `heads: Vec<MtpDepthHead>`. `compute_mtp_training_loss`는 모든 `depth` 예측 지평의 DeepSeek-V3 보조 교차 엔트로피 `(loss_weight * mean_ce, per_depth_ce)`를 계산합니다. `SpeculativeDrafter` 구현은 L1 `dlm_token_confidence_fwd`로 GPU 상주 디코딩을 수행하고 `final_hidden = Some(h_cur)`를 내보냅니다.

#### 42. `DFlashBlockDiffusionDrafter` (`synop_nn::DFlashBlockDiffusionDrafter`)
- **필드:** `d_model`, `vocab_size`, `block_len`, `num_injected_layers`, 학습 마스크 슬롯 임베딩 `mask_slot_emb: DenseTensor` (`[block_len, D]`), `kv_inject_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `ffn_up`, `ffn_down`, `lm_head`, `norm`.
- **실행 불변식:** 최대 `num_injected_layers`개의 타깃 레이어 컨텍스트를 평균·투영(`kv_inject_proj`)해 교차 어텐션 K/V로 주입한 뒤, 병렬 마스크 쿼리 `anchor_hidden[:, None, :] + mask_slot_emb[:K, :]`에 대해 Layer 1 `block_diffusion_attn_fwd(..., BlockDiffMaskTag::Bidirectional, ...)`를 **정확히 1회 패스(`drafter_forward_passes == 1`)**로 실행하고, `scheduler.choose_verify_length`로 절단해 마지막 유지 슬롯의 `final_hidden`을 내보냅니다.

#### 43. `DSparkConfidenceDrafter` (`synop_nn::DSparkConfidenceDrafter`)
- **필드:** `d_model`, `low_rank`, `vocab_size`, `max_steps`, `embed`, `init_proj`, `emb_down`, `gate_proj`, `cand_proj`, `out_up`, `lm_head`, `confidence_head` (`low_rank -> 1`), `confidence_bias` (기본 `0.5`, 빌더 `with_confidence_bias`).
- **순환 수식:** 저랭크 상태 $s_k \in \mathbb{R}^r$를 $g_k = \sigma(W_g[s_{k-1}; e_k])$, $\tilde{s}_k = \operatorname{SiLU}(W_u[s_{k-1}; e_k])$, $s_k = (1 - g_k)s_{k-1} + g_k\tilde{s}_k$로 갱신하고, 보정 신뢰도 $c_k = \sigma(w_c^\top s_k + b_c)$와 다음 토큰 로짓을 동시에 산출합니다. 매 스텝 `scheduler.should_stop_drafting`을 검사하며 `final_hidden = last_h_up`을 반환합니다.

#### 44. `DLoopConfidenceMetric` (`synop_nn::DLoopConfidenceMetric`)
- **변형:**
  - `SumLogProb` *(기본값)*: $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$
  - `MeanLogProb`: $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$
  - `ProductProb`: $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$

#### 45. `dloop_stage_confidence` (`synop_nn::dloop_stage_confidence`)
- 드래프트 토큰 확률 슬라이스에 대해 `f64` 누적 정밀도로 `DLoopConfidenceMetric` 점수를 산출하며 빈 슬라이스, 비유한 값, 음수 확률을 거부합니다.

#### 46. `DLoopConfig` (`synop_nn::DLoopConfig`)
- **필드 (기본값):** `max_draft_loops = 4`, `max_total_draft_tokens = 32`, `confidence_threshold = -0.5` (`SumLogProb` 기준 $\prod q_i \ge e^{-0.5} \approx 0.6065$), `metric = SumLogProb`, `loop_aware_stage_weights: Vec<f32>`. 메서드: `validate()`, `effective_stage_weights(num_stages)`.

#### 47. `DLoopStageRecord` (`synop_nn::DLoopStageRecord`)
- **필드:** `stage_index`, `tokens_proposed`, `confidence_score`(배치 최솟값 기준 동기화 점수), `continued_loop: bool`.

#### 48. `DLoopLoopedProposal` (`synop_nn::DLoopLoopedProposal`)
- **필드:** `proposal: DraftProposal`, `stages: Vec<DLoopStageRecord>`, `stages_executed: usize`, `saved_target_verifies: usize` (`stages_executed.saturating_sub(1)`), `stopped_by_confidence_gate: bool`.

#### 49. `DLoopLoopAwareLossReport` (`synop_nn::DLoopLoopAwareLossReport`)
- **필드:** `per_stage_ce_loss: Vec<f32>`, `weighted_total_loss: f32`, `per_stage_mean_confidence: Vec<f32>`, `stages_trained: usize`.

#### 50. `compute_dloop_loop_aware_loss` (`synop_nn::compute_dloop_loop_aware_loss`)
- 다단계 미검증 롤아웃 로짓 `[B, K_s, V]` 또는 `[N_s, V]`와 정답 토큰 타깃에 대해 `f64` 안정 로그-소프트맥스 교차 엔트로피를 계산합니다:
  $$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$
  빈 입력, 어휘 범위 초과 타깃, 비유한 로짓, 가중치 합 $\le 0$을 엄격히 차단합니다.

#### 51. `DLoopSpeculativeDrafter<D: SpeculativeDrafter>` (`synop_nn::DLoopSpeculativeDrafter`)
- **필드:** `pub inner: D`, `pub config: DLoopConfig` (추가 학습 파라미터 0개).
- **메서드:**
  - `new(inner, config)`: 설정 검증 후 임의의 `SpeculativeDrafter`를 감쌉니다.
  - `propose_looped_draft`: `max_draft_loops` 및 `max_total_draft_tokens` 한도 내에서 스테이지를 반복하며, 배치 최솟값 신뢰도 $c_s \ge \tau$가 충족되면 `stage_prop.final_hidden`($\tilde{h}$)과 마지막 드래프트 토큰을 다음 스테이지의 `cur_ctx`로 전달합니다. 이때 검증된 `target_layer_contexts`는 보존되며 중간 타깃 모델 호출은 0회입니다.
  - `run_loop_aware_training_rollout`: 추론 조기 종료 게이트를 우회해 정확히 `num_stages`회 자기 은닉 연쇄 롤아웃을 실행한 뒤 `compute_dloop_loop_aware_loss`를 계산합니다.
  - `SpeculativeDrafter`를 구현하므로 Layer 5 `FrontierSpeculativeBridge`에 드롭인 교체 가능합니다.

*(참고: Medusa 다중 헤드 트리 드래프팅과 EAGLE / EAGLE-2 / EAGLE-3 동적 드래프트 트리는 Layer 5 `synop-serve::exec::spec_and_lora`의 `SpecDraftStrategy::{MedusaHeads, EagleTree}` · `SpecTreeCandidate` · `SpeculativeDecodeCoordinator` 1급 객체로 구현되며 8.3절에서 상세히 다룹니다.)*

---

## 8. Layer 5: 루프 서빙 가속, 순환 KV 할당 및 추론 검증 브리지 (`synop-serve`)

### 8.1 하드웨어 인지 루프 가속 엔진 (`crates/synop-serve/src/exec/cross_loop.rs`)

- **논문:**
  - **Continuous Depth Batching (CDB)** (*Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching*, Schwethelm, Rueckert & Kaissis, 2026년 8월, `arXiv:2608.09444`): 루프 스텝 단위 슬롯 재충진으로 이질적 ACT 조기 종료에 따른 배치 버블을 제거합니다.
  - **Parallel Loop Transformer (PLT)** (Wu et al. / ByteDance Seed, 2025년 10월, `arXiv:2510.24824`): 서로 다른 루프 단계의 토큰을 단일 공유 가중치 GEMM 패스로 통합하는 Cross-Loop Parallelism을 제안했습니다.
  - **WaveFront Decoding (WFD)** (Ha & Kim, 2026년 9월, `arXiv:2609.23033`) & **LoopFold** (Song, Zeng, Hao et al., 2026년 10월, `arXiv:2610.35556`): 대각선 웨이브프런트 $t + k = d$를 따라 $(t, k)$ 셀을 접어 인과 토큰·루프 의존성을 엄격히 보존하면서 순차 HBM 가중치 읽기를 $T \cdot K$에서 $T + K - 1$로 축소합니다.
  - **LoopCache** (*LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers*, Fu, Huang, Qiu et al., 2026년 11월, `arXiv:2611.24301`): 순환 KV 캐시 사이클 슬롯에 `Draft`와 `Verify` 토큰을 정렬·병합해 장문맥 환경의 $R\times$ KV 트래픽 폭증을 차단합니다.
  - **CUDA L2 Persistence 명세:** GPU L2 SRAM 영속 예산($\min(\text{max\_persisting}, 0.9 \cdot \text{L2})$) 산정의 기준이 됩니다.

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 52 | `GpuL2HardwareProfile` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 53 | `LoopedWorkingSetSpec` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 54 | `LoopedExecutionStrategy` | `enum` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 55 | `LoopedL2Plan` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 56 | `LoopedL2ResidencyPlanner` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 57 | `HaltDecision` | `enum` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 58 | `CrossLoopTokenSlot` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 59 | `CrossLoopWave` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 60 | `CrossLoopCompactionReport` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 61 | `CrossLoopSchedulerStats` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 62 | `DynamicHaltingCompactor` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 63 | `CrossLoopBatchScheduler` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 64 | `PendingDepthToken` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 65 | `CdbStepReport` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 66 | `CdbStats` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 67 | `ContinuousDepthBatcher` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 68 | `LoopFoldEntry` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 69 | `LoopFoldWave` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 70 | `LoopFoldSchedule` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 71 | `LoopFoldPlanner` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 72 | `LoopCacheTokenRole` | `enum` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 73 | `LoopCacheAlignedBatch` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 74 | `LoopCacheCycleBatcher` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 75 | `LoopedRooflineInput` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 76 | `LoopedRooflineReport` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 77 | `LoopedTpsRooflineEstimator` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |

#### 52. `GpuL2HardwareProfile`
- **필드 및 프리셋:** `name`, `l2_bytes`, `max_persisting_l2_bytes`, `max_window_bytes`, `hbm_bandwidth_gbps`, `l2_bandwidth_gbps`. 내장 `const fn` 프리셋: `h100_sxm()`(50 / 38 MiB, HBM 3,350 GB/s, L2 12 TB/s), `rtx_4090()`(72 / 54 MiB), `rtx_5090()`(96 / 72 MiB), `rtx_a6000_ada()`(96 / 72 MiB), `blackwell_b200()`(126 / 96 MiB, HBM 8 TB/s, L2 24 TB/s). `custom`, `from_hal_capabilities(&L2CacheCapabilities, ...)`, `validate`, `safe_persisting_l2_budget() = min(max_persisting_l2_bytes, 0.9 * l2_bytes)`를 제공합니다.

#### 53. `LoopedWorkingSetSpec`
- **필드 및 메서드:** `core_layers`, `dense_params_per_core_layer`, `active_experts_per_loop`, `params_per_expert`, `bits_per_weight`, `supports_micro_loop`, `max_loops`. `validate`, `u128` 오버플로 안전 `total_active_params()`, `total_working_set_bytes()`, `single_layer_bytes()`를 산출합니다.

#### 54. `LoopedExecutionStrategy`
- **변형:**
  - `L2PinnedWholeBlock { working_set_bytes, pin_window_bytes, hit_ratio }`: 양자화 코어 전체가 안전 영속 L2 예산에 상주합니다.
  - `L2PinnedMicroLoop { chunk_layers, chunk_bytes, pin_window_bytes, hit_ratio }`: 1–2층 마이크로 루프 청크(`MAX_MICRO_LOOP_CHUNK_LAYERS = 2`)를 L2에 피닝합니다.
  - `HbmBoundCrossLoopAndSelfSpec { working_set_bytes, l2_overflow_ratio, recommended_draft_loops, recommended_verify_tokens }`: L2 초과 시 교차 루프 배치 + 자가 추론(`draft_loops = 1`, `l2_overflow_ratio`에 따라 검증 폭 `4` / `6` / `8`)을 권고합니다.

#### 55. `LoopedL2Plan`
- **필드:** `strategy`, `total_core_working_set_bytes`, `single_layer_bytes`, `l2_fit_ratio`, `estimated_l2_hit_fraction`, `persisting_l2_request_bytes`.
- **L0 연동 (`try_pin_buffer`):** 실시간 `ctx.device().l2_cache_capabilities()`를 확인하고 `set_persisting_l2_cache_size` + `L2AccessPolicyWindow::persisting`을 설정해 `Option<StreamL2PinGuard<'a>>`를 반환합니다(CPU 또는 HBM-bound 계획에서는 깔끔하게 `None`).

#### 56. `LoopedL2ResidencyPlanner`
- **메서드:** `plan(hw, ws) -> ServeResult<LoopedL2Plan>`이 위 3단계 전략을 결정론적으로 선택하고 `estimated_l2_hit_fraction = ((K - 1) / K) * hit_ratio`를 계산합니다.

#### 57. `HaltDecision`
- **변형:** `Continue`, `HaltedByAct`, `HaltedByBudget`, `SkippedByEngram`.

#### 58. `CrossLoopTokenSlot`
- **필드:** `slot_id`, `seq_id`, `token_pos`, `current_loop`, `min_loops`, `target_loops`, `cum_halt_prob`, `halted`, `engram_bypassed`.

#### 59. `CrossLoopWave`
- **필드:** `active_slots`, `seq_ids`, `loop_indices`, `target_loops`, `distinct_loop_stages`, `hbm_weight_reads_without_cross_loop` (`= distinct_loop_stages`), `hbm_weight_reads_with_cross_loop` (`= 1`), `weight_reuse_factor`.

#### 60. `CrossLoopCompactionReport`
- **필드:** `active_before`, `halted_by_act`, `halted_by_budget`, `skipped_by_engram`, `active_after`, `mean_effective_loops`, `hbm_read_reduction_fraction`.

#### 61. `CrossLoopSchedulerStats`
- **필드:** `total_enqueued`, `active_slots`, `completed_slots`, `waves_executed`, `total_naive_hbm_weight_reads`, `total_actual_hbm_weight_reads`, `cumulative_weight_reuse_factor`, 정지 사유별 누적 건수, `mean_effective_loops`, `token_loop_reduction_fraction`.

#### 62. `DynamicHaltingCompactor`
- **필드 및 메서드:** `(0, 1]` 범위로 검증된 `halting_threshold`와 `engram_skip_threshold`. `should_engram_bypass`는 고신뢰 Engram N-gram 조회 적중(`>= engram_skip_threshold`) 시 `target_loops = min_loops`로 깊은 루프를 즉시 우회시킵니다. `evaluate_slot_step`은 `current_loop`와 `cum_halt_prob`를 갱신해 정확한 `HaltDecision`을 판정하고, `compact_active_slot_ids`는 생존 슬롯 ID를 연속 배열로 압축합니다.

#### 63. `CrossLoopBatchScheduler`
- **메서드:** `new`, `enqueue_token`, `enqueue_token_at_loop`(중간 루프 진입 지원), `next_cross_loop_wave`, `step_wave_and_compact`(중복·정지 슬롯 검증 및 HBM 읽기 절감 집계), `take_completed_slots`, `active_slots`, `telemetry_summary`.

#### 64. `PendingDepthToken`
- **필드:** `seq_id`, `token_pos`, `min_loops`, `target_loops`, `engram_confidence: Option<f32>`.

#### 65. `CdbStepReport`
- **필드:** `wave: CrossLoopWave`, `compaction: CrossLoopCompactionReport`, `newly_completed`, `refilled_slot_ids`, `active_after_refill`, `waiting_remaining`, `step_slot_utilization`, `cumulative_slot_utilization_ratio`, `refills_performed_total`, `bubbles_avoided_total`.

#### 66. `CdbStats`
- **필드:** `max_active_slots`, `total_loop_steps`, `active_slots`, `waiting_tokens`, `completed_tokens`, `slot_utilization_ratio`, `refills_performed`, `bubbles_avoided`, `total_naive_hbm_reads`, `total_actual_hbm_reads`, `cumulative_weight_reuse_factor`.

#### 67. `ContinuousDepthBatcher`
- **핵심 메커니즘 (`arXiv:2608.09444`):** 고정 폭 활성 슬롯(`max_active_slots`)과 FIFO `waiting_queue`를 운영합니다. `submit_token`은 빈 슬롯이 있으면 즉시 진입(`Ok(true)`), 없으면 대기열에 적재(`Ok(false)`)합니다. `step_cdb_wave(step_halt_probs)`는 공유 가중치 GEMM 웨이브 1스텝을 전진시킨 직후 정지 토큰을 압축 제거하고, **빈 슬롯을 `waiting_queue`의 새 토큰(`current_loop = 0`)으로 루프 스텝 단위 즉시 재충진**해 생존 토큰(`loop + 1`)과 함께 다음 웨이브에서 버블 없이 공동 실행합니다(`peek_next_wave`, `is_idle`, `active_slots`, `stats` 제공).

#### 68. `LoopFoldEntry`
- **필드:** `token_idx: usize`, `loop_idx: usize` — 대각선 웨이브프런트 내 단일 `(t, k)` 실행 셀.

#### 69. `LoopFoldWave`
- **필드:** `wave_step: usize`, `pairs: Vec<LoopFoldEntry>` — 단일 공유 가중치 GEMM 패스로 병렬 실행되는 상호 독립 `(t, k)` 쌍의 집합.

#### 70. `LoopFoldSchedule`
- **필드 및 인과 검증:** `total_tokens`, `num_loops`, `naive_sequential_stages` ($T \cdot K$), `folded_stages`, `stage_reduction_factor`, `waves`. `verify_causal_ordering()`은 모든 `(t, k)` 셀이 정확히 한 번 등장하며 토큰 인과성 $\text{wave}(t-1, k) < \text{wave}(t, k)$과 루프 인과성 $\text{wave}(t, k-1) < \text{wave}(t, k)$을 모두 만족함을 형식 검증합니다.

#### 71. `LoopFoldPlanner`
- **메서드:** `plan(num_tokens, num_loops, max_fold_width) -> ServeResult<LoopFoldSchedule>`가 반대각선 $t + k = d \in [0, T + K - 2]$를 따라 웨이브를 구성하며(선택적 `max_fold_width` 분할), 배치 크기 1에서도 순차 가중치 읽기를 $T \cdot K$에서 $T + K - 1$로 감축합니다. `Dory2Llm::forward_loop_folded_prefill`에서 실전 실행됩니다.

#### 72. `LoopCacheTokenRole`
- **변형:** `Draft { seq_id, token_pos, loop_idx }` 및 `Verify { seq_id, token_pos, loop_idx }` (`seq_id`, `token_pos`, `loop_idx`, `is_draft`, `is_verify` `const fn` 접근자 제공).

#### 73. `LoopCacheAlignedBatch`
- **필드:** `cycle_slot`, `draft_items`, `verify_items`, `total_tokens`, `shared_hbm_reads` (`= 1`), `saved_passes`(병합된 고유 `(역할, loop_idx)` 패스 수 - 1).

#### 74. `LoopCacheCycleBatcher`
- **핵심 메커니즘 (`arXiv:2611.24301`):** `new(cycle_period)` 또는 `from_recurrent_kv_mode(mode, max_loops)`(`LastLoop`이면 `1`, `PerLoop`이면 `K`)로 생성합니다. `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period`로 대기 중인 `Draft`와 `Verify` 토큰을 `BTreeMap` 기반 결정론적 순서의 `LoopCacheAlignedBatch`로 묶어(`build_aligned_batches`, `drain_aligned_batches`) 단일 HBM 가중치·KV 사이클 읽기로 공동 실행합니다.

#### 75. `LoopedRooflineInput`
- **필드:** `hw: GpuL2HardwareProfile`, `ws: LoopedWorkingSetSpec`, `batch_size`, `mean_effective_loops`, `self_spec_draft_loops`, `self_spec_verify_len`, `self_spec_expected_accepted`, `latent_cot_token_reduction` ($\in [0, 1)$, 예: Dory 2.0 44% CoT 단축 시 `0.44`).

#### 76. `LoopedRooflineReport`
- **필드:** `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps`, `time_to_solution_speedup`, `l2_plan: LoopedL2Plan`.

#### 77. `LoopedTpsRooflineEstimator`
- **메서드:** `estimate(&LoopedRooflineInput) -> ServeResult<LoopedRooflineReport>`. 첫 루프 HBM 콜드 읽기 + 반복 루프 $2 \dots K$의 L2 `hit_ratio` 분할, 자가 추론 사이클당 $1 + E[A]$ 토큰 분할 상환, 교차 루프 배치(`batch_size`) 분할 상환, $t_{\text{tok}} = \frac{B_{\text{HBM}}}{\text{BW}_{\text{HBM}}} + \frac{B_{\text{L2}}}{\text{BW}_{\text{L2}}}$ 대역폭 시간, 그리고 잠재 CoT 압축 효과($\text{TTS Speedup} = \frac{\text{Decode TPS Speedup}}{1 - r_{\text{CoT}}}$)를 폐형식으로 정량화합니다.

---

### 8.2 순환 KV 할당 및 원자적 롤백 (`crates/synop-serve/src/{exec/composable_kv, core/kv}/`)

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 78 | `RecurrentKvCacheMode` | `enum` | `crates/synop-serve/src/exec/composable_kv/spec.rs` |
| 79 | `ComposableKvCache::rewind_layer_sequence` | `fn` | `crates/synop-serve/src/exec/composable_kv/cache.rs` |
| 80 | `KvRewindReceipt` | `struct` (32B POD) | `crates/synop-serve/src/core/kv/types.rs` |
| 81 | `KvCacheManager::rewind_sequence_pages` | `fn` | `crates/synop-serve/src/core/kv/manager.rs` |

#### 78. `RecurrentKvCacheMode` (`synop_serve::RecurrentKvCacheMode`)
- **변형:** `PerLoop` *(기본값, `effective_loop_slots(K) = K.max(1)` — $O(K)$ VRAM)* 및 `LastLoop`(Dory 2.0 플랫 KV 정책, `effective_loop_slots(K) = 1` — 루프 횟수와 무관한 $O(1)$ VRAM). `from_str_name`, `as_str`, `effective_loop_slots`를 제공하며 `LoopCacheCycleBatcher::from_recurrent_kv_mode`와 `Dory2Llm`을 직접 제어합니다.

#### 79. `ComposableKvCache::rewind_layer_sequence`
- **시그니처:** `rewind_layer_sequence(&mut self, ctx, seq_id, layer_idx, new_len) -> ServeResult<()>`.
- **불변식:** Paged, Linear/Flash, AttentionSink, DuoAttention 레이아웃 전반에서 비순환 층과 `seen_len`은 건드리지 않고 **오직 `layer_idx`만** `new_len`으로 되감아 해제된 페이지를 `paged_pools[layer_idx].free_blocks`로 반납합니다. `Dory2Llm`의 `LastLoop` 중간 루프 덮어쓰기를 구현합니다.

#### 80. `KvRewindReceipt` (`synop_serve::KvRewindReceipt`)
- **레이아웃:** 정확한 32바이트 `#[repr(C)]` POD (`seq_id_raw`, `reclaimed_bytes`, `previous_token_len`, `committed_token_len`, `reclaimed_immediately_pages`, `deferred_pinned_pages`). 추론 기각 시 즉시 회수 페이지와 DMA 피닝 지연 회수 페이지를 구분 보고합니다.

#### 81. `KvCacheManager::rewind_sequence_pages`
- **시그니처:** `rewind_sequence_pages(&self, seq_id: SeqId, target_token_len: u32) -> ServeResult<KvRewindReceipt>`.
- **불변식:** 활성 `PageLeaseGuard` DMA 핀 카운트를 존중하면서 `KvBlockTable::truncate_to_tokens`를 통해 기각된 추론 토큰 페이지를 원자적으로 되감습니다.

---

### 8.3 추론 서빙 코디네이터, Medusa/EAGLE 전략 및 L3-L5 브리지 (`crates/synop-serve/src/{exec/spec_and_lora.rs, speculative_bridge.rs}`)

- **논문:** Speculative Decoding (`arXiv:2211.17192`, `arXiv:2302.01318`), Medusa (`arXiv:2401.10774`), EAGLE (`arXiv:2401.15077`), EAGLE-2 (`arXiv:2406.16858`), EAGLE-3 (`arXiv:2503.01840`), MTP (`arXiv:2404.19737`, `arXiv:2412.19437`), DFlash (`arXiv:2602.06036`), DSpark (`arXiv:2607.05147`), TiDAR (`arXiv:2511.08923`), Dory 2.0 `SelfLoopDraft`, NAVER DLoop (`arXiv:2610.07659`).

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 82 | `SpecDraftStrategy` | `enum` (10종 변형) | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 83 | `SpecTreeCandidate` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 84 | `SpecVerifyOutcome` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 85 | `SpeculativeDecodeCoordinator` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 86 | `FrontierSpeculativeBridge` | `struct` | `crates/synop-serve/src/speculative_bridge.rs` |

#### 82. `SpecDraftStrategy` (`synop_serve::SpecDraftStrategy`)
- **검증된 10개 전략 변형:**
  1. `DraftModel { draft_role, max_draft_tokens }` — Leviathan/Chen 보조 드래프트 모델.
  2. `MedusaHeads { num_heads, top_k_per_head, max_tree_nodes }` — Medusa (`arXiv:2401.10774`) 다중 디코딩 헤드 트리 어텐션.
  3. `EagleTree { draft_role, tree_depth, top_k_branch, max_tree_nodes }` — EAGLE / EAGLE-2 / EAGLE-3 (`arXiv:2401.15077`, `2406.16858`, `2503.01840`) 특징 수준 및 동적 드래프트 트리.
  4. `PromptNgram { min_ngram, max_ngram, max_draft_tokens }` — 프롬프트 N-gram 조회 추론.
  5. `MtpChain { depth }` — DeepSeek-V3 / Gloeckle MTP 체인.
  6. `DFlashBlockDiffusion { block_len, injected_layers }` — DFlash 1-패스 비인과 블록 확산 드래프팅.
  7. `DSparkConfidence { min_draft_tokens, max_draft_tokens }` — DSpark 신뢰도 스케줄링 반-AR 드래프팅.
  8. `TiDarSelfDraft { draft_block_len }` — TiDAR 1-패스 AR 검증 + 확산 드래프팅.
  9. `SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }` — 단일 체크포인트 루프 자가 추론(`1 <= draft_loops < target_loops`).
  10. `DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }` — NAVER DLoop 신뢰도 게이트 루핑(`-500` millinats $= -0.5$ nats `SumLogProb`).
- **메서드:** `validate()`, `max_candidate_nodes()`.

#### 83. `SpecTreeCandidate` (`synop_serve::SpecTreeCandidate`)
- **필드:** `req_id`, `seq_id`, `token_ids`, `parent_indices: Vec<i16>`(Medusa/EAGLE-2의 임의 트리 위상 또는 선형 체인 `-1, 0, 1, ...`), `depths: Vec<u8>`, `draft_probs`, `kv_len_before_draft`, `state_snapshot: Option<StateSnapshotToken>`(원자적 SSM/GDP CoW 롤백용). 메서드: `validate()`, `is_linear_chain()`.

#### 84. `SpecVerifyOutcome` (`synop_serve::SpecVerifyOutcome`)
- **필드 및 메서드:** `req_id`, `seq_id`, `accepted_tokens`, `bonus_token`, `proposed_count`, `accepted_count`, `rejected_count`, `new_logical_kv_len`, `kv_rewind_receipt: KvRewindReceipt`, `state_rolled_back: bool`; 헬퍼 `total_committed_tokens()`, `acceptance_ratio()`.

#### 85. `SpeculativeDecodeCoordinator` (`synop_serve::SpeculativeDecodeCoordinator`)
- **필드:** `strategy`, `target_role`, `model: Arc<dyn ModelExecutor>`, `kv_manager: Arc<KvCacheManager>`, `state_pool: Option<Arc<PagedStatePool>>`, `sampler: Arc<StatelessTokenSampler>`, `telemetry`, `max_batch_candidates`.
- **메서드:** `propose_draft_chain`이 실제 드래프트 서브넷을 실행하며(LoRA `AdapterId` 지원), `verify_and_commit_candidate`가 단일 배치 타깃 순전파 `[k+1, vocab]` -> L0 `Philox4x32` 무손실 기각 샘플링(`verify_speculative_draft_batch`) -> `kv_manager.rewind_sequence_pages` KV 롤백 -> 기각 발생 시 `PagedStatePool::rollback_to_snapshot` CoW 상태 롤백을 원자적으로 완결합니다.

#### 86. `FrontierSpeculativeBridge` (`synop_serve::FrontierSpeculativeBridge`)
- **필드:** `pub drafter: Arc<dyn SpeculativeDrafter>`, `pub scheduler: Arc<dyn VerificationLengthScheduler>`.
- **메서드:** `strategy_descriptor()`가 L3 `DrafterKind`를 L5 `SpecDraftStrategy`로 변환하고, `draft_candidates` / `draft_candidates_with_overlay`가 라이브 `ParamOverlay`(LoRA/QLoRA)를 전파해 L3 드래프터(`DLoopSpeculativeDrafter<D>` 포함)를 실행한 뒤 `scheduler.choose_verify_length`로 절단·검증된 `(candidates, proposal, verify_len)`을 반환합니다.

---

## 9. Layer 6: 탄성 깊이 증류 (`synop-framework::distill`)

### 연구 근거 및 핵심 수식
- **Knowledge Distillation (`arXiv:1503.02531`, Hinton, Vinyals & Dean 2015):** 온도 $T$로 스케일된 소프트 타깃 발산에 $T^2$ 손실 스케일링을 곱해 로짓 기울기 크기를 보존합니다($\partial(T^2 D)/\partial z_S = T \cdot \partial D/\partial u_S$).
- **NVIDIA Dory 2.0 Depth Distillation (`https://research.nvidia.com/labs/nemotron/dory2.0/`):** 단일 가중치 공유 체크포인트 안에서 깊은 루프가 얕은 루프를 교사로 지도함으로써 1-루프 기준선 정확도를 대폭 끌어올리고(38.5 -> 43.3) 자가 추론(`loop_draft`)의 얕은-깊은 분포 일치를 극대화합니다.
- **정확한 추론 수락 확률 항등식 (`arXiv:2211.17192`):** 얕은 루프 학생 $p_S^{(1)}$이 깊은 루프 교사 $p_T^{(1)}$에게 검증될 때의 이론적 1-토큰 자가 추론 수락 확률은 총변동(TV) 겹침량과 정확히 일치합니다:
  $$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

### 객체별 상세 해부 (`crates/synop-framework/src/distill/`)

| # | 객체 | 종류 | 정확한 모듈 경로 |
| :-: | :--- | :--- | :--- |
| 87 | `OpdDivergenceKind` | `enum` | `crates/synop-framework/src/distill/losses.rs` |
| 88 | `DepthDistillationMode` | `enum` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 89 | `DepthDistillationConfig` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 90 | `DepthDistillationStepOutput` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 91 | `DepthDistillationBatchReport` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 92 | `depth_ladder_schedule` | `fn` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 93 | `depth_distillation_step` | `fn` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 94 | `DepthDistillationTrainer` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |

#### 87. `OpdDivergenceKind` (`synop_framework::distill::OpdDivergenceKind`)
- **변형:** `ForwardKl`(모드 포괄 $\mathrm{KL}(p_T \| p_S)$), `ReverseKl`(모드 탐색 $\mathrm{KL}(p_S \| p_T)$), `GeneralizedJsd { beta }`($\beta \in (0, 1)$, $\beta = 0.5$일 때 대칭 JSD), `SkewKl { alpha }`($\alpha \in [0, 1)$, $\mathrm{KL}(p_S \| \alpha p_S + (1-\alpha)p_T)$).

#### 88. `DepthDistillationMode` (`synop_framework::distill::DepthDistillationMode`)
- **변형:** `Ladder` *(기본값)*는 모든 $k \in 1..K_{\max}$에 대해 인접 쌍 $(k, k+1)$을 연결하고, `TopTeacher`는 모든 얕은 깊이를 최심부 교사 $(k, K_{\max})$에 직접 연결합니다.

#### 89. `DepthDistillationConfig` (`synop_framework::distill::DepthDistillationConfig`)
- **필드 (기본값):** `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = ForwardKl`, `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`. 빌더 메서드(`with_max_loops`, `with_temperature`, `with_mode`, `with_divergence`, `with_kl_weight`, `with_ce_weight`, `with_anchor_kl_weight`)와 도메인 검증 `validate()`를 제공합니다.

#### 90. `DepthDistillationStepOutput` (`synop_framework::distill::DepthDistillationStepOutput`)
- **필드:** `student_depth`, `teacher_depth`, `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `teacher_student_top1_match: bool`, `self_spec_accept_prob: f64`, `d_student_logits: Vec<f64>`.

#### 91. `DepthDistillationBatchReport` (`synop_framework::distill::DepthDistillationBatchReport`)
- **필드:** `step`, `pair_outputs` (`len == max_loops - 1`), `anchor_kl_loss`, `anchor_ce_loss`, `mean_pair_loss`, `total_loss`, `per_depth_grads: Vec<Vec<f64>>` (`[max_loops][vocab_size]`, 교사 깊이 stop-gradient 적용 및 최심부 앵커+CE 기울기 포함), `mean_self_spec_accept_prob`, `top1_match_rate`, `metrics: MetricMap`.

#### 92. `depth_ladder_schedule` (`synop_framework::distill::depth_ladder_schedule`)
- $K_{\max} \ge 2$에 대해 `Ladder`는 `[(1, 2), ..., (K-1, K)]`, `TopTeacher`는 `[(1, K), ..., (K-1, K)]` 표준 쌍 목록을 반환합니다.

#### 93. `depth_distillation_step` (`synop_framework::distill::depth_distillation_step`)
- 정확한 `f64` 목적 함수와 4종 `OpdDivergenceKind`의 해석적 기울기 `d_student_logits`, 그리고 `self_spec_accept_prob`를 계산합니다:
  $$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 D\!\left(p_T^{(T)}, p_S^{(T)}\right) + w_{\text{ce}}\left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$

#### 94. `DepthDistillationTrainer` (`synop_framework::distill::DepthDistillationTrainer`)
- **상태 보유 비(非)-RL 트레이너 (`distill::` 모듈, `rl::`과 엄격 분리):** `total_steps`, 실행 평균 `per_depth_mean_kl()`, `per_depth_mean_accept_prob()`, `last_total_loss()`, 라이프사이클 콜백(`with_callback`, `TrainEvent::StepEnd` 발행)을 관리합니다. `step_multi_depth`는 깊이 `1..=max_loops` 로짓 전체와 선택적 `anchor_top_logits` · `target_token`을 받아 교사 stop-gradient 증류와 최심부 정책 드리프트 억제를 동시에 수행합니다.

---

## 10. 외부 `SynOP-Serve` 모델 엔진 (`INV-5` 격리)

체크포인트 전용 구조, HuggingFace 설정 파서, 구체 서빙 그래프는 코어 `SynOP/crates/` 바깥 `SynOP-Serve/src/models/`에만 위치하며, 공개 모델 비종속 계약을 통해서만 Layers 0–5를 소비합니다.

### 10.1 NVIDIA Nemotron Dory 2.0 (`SynOP-Serve/src/models/dory2.rs`)

- **근거:** NVIDIA Nemotron Labs Dory 2.0 (`https://research.nvidia.com/labs/nemotron/dory2.0/`) + DeltaProduct (`arXiv:2502.10297`) + LoopFold (`arXiv:2610.35556`).
- **공식 4B 구성:** 평탄 인덱스 52층 = **입력 14층** + **공유 순환 24층**($k \in 1..4$) + **출력 14층** (`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`, `max_position_embeddings = 262,144`, NoPE 기본 GQA `Hq = 24 / Hkv = 8 / D = 128`, GDP `Hk = 8 / Hv = 96 / Dk = 64 / Dv = 32 / conv_k = 4 / n_h = 3 / allow_neg_eigval = true`).

| # | 객체 | 종류 | 정확한 파일 경로 |
| :-: | :--- | :--- | :--- |
| 95 | `Dory2LayerKind` | `enum` | `SynOP-Serve/src/models/dory2.rs` |
| 96 | `Dory2Config` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 97 | `Dory2LoopConditioner` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 98 | `Dory2AdaLn` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 99 | `Dory2LoopSeam` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 100 | `Dory2StateUpdate` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 101 | `Dory2GatedDeltaProductLayer` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 102 | `Dory2FullAttentionLayer` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 103 | `Dory2Relu2MlpLayer` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 104 | `Dory2Llm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/dory2.rs` |

- **95. `Dory2LayerKind`**: 독립 잔차 서브블록 구분자 — `LinearAttention`(`"linear_attention"`, `'G'`), `FullAttention`(`"full_attention"`, `'*'`), `Mlp`(`"mlp"`, `'-'`).
- **96. `Dory2Config`**: 전체 형상·GDP·GQA·`cond_dim`·`recurrent_kv_cache_mode` 설정; `dory2_4b_official`, `tiny_preset`, `from_universal`, `gdp_{q,k,v,z,conv}_dim()`, `validate()`.
- **97. `Dory2LoopConditioner`**: 정현파 `(progress = (k+1)/K, budget = K/K_max)` 2층 SiLU MLP (`fc1`, `fc2`)로 `c_i: [1, cond_dim]` 생성. `new_zero_grafted`는 `fc2 = 0`으로 초기화해 초기 접합 시 AdaLN이 순수 RMSNorm으로 축퇴되도록 보장합니다.
- **98. `Dory2AdaLn`**: `c_i` -> `(scale, shift)` 투영 후 L1 `synop_compute::adaln_rmsnorm` 호출. 단일 스텝 `forward`와 대각선 폴딩 웨이브용 행별 `forward_batched`를 모두 제공합니다.
- **99. `Dory2LoopSeam`**: `loop_idx >= 1`에서 활성화되며 `input_adaln`으로 프렐루드 상태 `e_init`을 정규화한 뒤 $g = \sigma(W_s h + W_c c_i + b_c)$로 현재 상태 `h`와 혼합합니다(`forward`, `forward_batched`).
- **100. `Dory2StateUpdate`**: 매 루프 종료 경계에서 L1 `synop_compute::adaptive_delta_state_update(h_prev, h_proposal, gate_proj(x_input), base_alpha_raw)`를 호출합니다.
- **101. `Dory2GatedDeltaProductLayer`**: Q/K/V/Z/A/B 투영 -> L1 `causal_conv1d_silu` -> L1 `gated_deltaproduct_recurrence`(인플레이스 `[B, H_v, D_k, D_v]` 상태) -> L1 `rmsnorm_gated` -> `out_proj` 파이프라인(양자화 `LinearWeight` 지원).
- **102. `Dory2FullAttentionLayer`**: NoPE/RoPE GQA 투영(`project_qkv`)을 L5 `ComposableKvCache` Trifecta 모드로 100% 실행합니다.
- **103. `Dory2Relu2MlpLayer`**: 독립 제곱-ReLU MLP: `down_proj(relu(up_proj(x))^2)`.
- **104. `Dory2Llm`**: 완전한 `LlmModel` 구현체 — `Dory2SlotLayout`(`PerLoop` $O(K)$ vs `LastLoop` $O(1)$ `rewind_layer_sequence` + 스텝 이전 GDP 스냅샷 복원), `set_recurrent_kv_cache_mode_direct`, `working_set_spec`, `plan_l2_residency`, `try_pin_core_layer_l2`(`StreamL2PinGuard`), `estimate_roofline_tps`, `forward_loop_folded_prefill`(실전 `LoopFoldPlanner` 인과 웨이브프런트 실행), `set_loop_budget`, `to_safetensors_map`, 양자화 로더(`from_weights_with_mode`)를 통합 제공합니다.

---

### 10.2 Shanghai AI Lab Intern-S2-Mobius (`SynOP-Serve/src/models/mobius_decoupled.rs`)

- **근거:** *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (`arXiv:2608.14290`).

| # | 객체 | 종류 | 정확한 파일 경로 |
| :-: | :--- | :--- | :--- |
| 105 | `MobiusDecoupledLlmConfig` | `struct` | `SynOP-Serve/src/models/mobius_decoupled.rs` |
| 106 | `MobiusDecoupledLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/mobius_decoupled.rs` |

- **105. `MobiusDecoupledLlmConfig`**: `intern_s2_mobius` · `mobius_v0`용 `tiny_preset`과 HuggingFace `from_universal` 파서를 제공하며 `num_reasoners`, `num_memory_experts`, `memory_top_k`, `num_blocks`, `min_loops`, `max_loops`, `carrier_capacity`, RoPE 짝수 헤드 차원 불변식을 검증합니다.
- **106. `MobiusDecoupledLlm`**: **단일 전역 `Arc<SharedMemoryFfnPool>`**을 모든 `num_blocks` 블록과 모든 $M$개 추론기에 공유 바인딩하며(`weight_bytes`에 풀을 1회만 계상), `working_set_spec`, `plan_l2_residency`, `try_pin_shared_memory_l2`(L0 CUDA L2 피닝 지원 시 `forward_reasoning_trace` 중 공유 FFN 슬랩 자동 피닝), `last_expert_routing_history`, `set_loop_budget`, `loop_telemetry`를 제공합니다.

---

### 10.3 루프 / 순환 깊이 디코더 (`SynOP-Serve/src/models/looped_decoder.rs`)

- **근거:** Universal Transformers (`arXiv:1807.03819`), ACT (`arXiv:1603.08983`), Huginn (`arXiv:2502.05171`), Ouro (`arXiv:2510.25741`).

| # | 객체 | 종류 | 정확한 파일 경로 |
| :-: | :--- | :--- | :--- |
| 107 | `LoopInjectionKind` | `enum` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 108 | `LoopedDecoderConfig` | `struct` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 109 | `tiny_preset` | `fn` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 110 | `LoopedDecoderLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/looped_decoder.rs` |

- **107. `LoopInjectionKind`**: `Additive` (`h + e_init`, Inkling Mini / UT), `Gated` (`g * e_init + (1 - g) * h`, Ouro / Recursive Transformer), `ConcatAdapter` (`adapter(cat([h, e_init]))`, Huginn-0125 / Huginn Raven).
- **108. `LoopedDecoderConfig`**: `n_prelude`, `n_core`, `n_coda`, `min_loops`, `max_loops`, `injection_kind`, `halting_threshold`, 부분 RoPE, 슬라이딩 윈도우, 소프트캡을 구성하고 루프 인덱스 기반 평탄 KV 슬롯(`total_kv_layers`, `core_kv_layer_idx`, `coda_kv_layer_idx`)을 계산합니다.
- **109. `tiny_preset`**: 6개 HuggingFace `model_type`(`inkling_mini`, `ouro`, `huginn`, `huginn_raven`, `looped_transformer`, `recursive_transformer`)의 소형 결정론적 프리셋을 생성합니다.
- **110. `LoopedDecoderLlm`**: 가중치 공유 `core_layers`를 루프 인덱스 `ComposableKvCache` Trifecta 슬롯 위에서 실행하며, 토큰별 ACT `halting_proj` 조기 종료 및 `LoopDepthTelemetry`, 공유 루프 슬롯 간 DuoAttention 헤드 순서 조화(`harmonize_duo_profile`), FastKV 토큰 선택 프루닝(`FastKvTspConfig`)을 통합 지원합니다.

---

### 10.4 이산 확산 및 이중 루프 적응형 모델 (`SynOP-Serve/src/models/diffusion_adaptive.rs`)

- **근거:** LLaDA (`arXiv:2502.09992`), Dream 7B (`arXiv:2508.15487`), Block Diffusion / BD3-LM (`arXiv:2503.09573`), TiDAR (`arXiv:2511.08923`), LoopMDM (`arXiv:2605.26106`), Don't Restart the Loop (`arXiv:2612.24815`).

| # | 객체 | 종류 | 정확한 파일 경로 |
| :-: | :--- | :--- | :--- |
| 111 | `DiffusionAdaptiveVariant` | `enum` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 112 | `DiffusionAdaptiveConfig` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 113 | `token_confidences` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 114 | `token_confidences_ex` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 115 | `DualLoopDlmOutput` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 116 | `DiffusionAdaptiveLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/diffusion_adaptive.rs` |

- **111. `DiffusionAdaptiveVariant`**: `LLaDA`, `LLaDAMoe`, `Dream`, `TiDAR`, `DiffusionGemma`, `HNet`, `TttLinear`, `Titans`, `LoopMdm`, `DLoopDlm` 변형을 판별하고 `from_model_type`, `uses_kv_cache`, `uses_recurrent_pool`, `is_dual_loop_dlm`을 제공합니다.
- **112. `DiffusionAdaptiveConfig`**: 양방향 마스크 DLM, TiDAR(`prefix_len`, `block_size`), DiffusionGemma(`ZeroCenteredRmsNorm`, `GeGLU`, `attn_logit_softcapping = 30.0`, `sqrt(H)` 임베딩 스케일링), LLaDA-MoE(`num_experts`, `num_experts_per_tok`), 이중 루프 DLM(`mask_token_id`, `num_inner_loops`)을 단일 설정(`from_universal`, `norm_kind`, `act_kind`)으로 통합 파싱합니다.
- **113. `token_confidences`** 및 **114. `token_confidences_ex`**: L1 `synop_compute::dlm_token_confidence_fwd`의 직접 래퍼로, 역확산 루프에 토큰별 최대 확률 신뢰도 또는 전체 `(pred_ids, conf, margin, entropy)` 튜플을 제공합니다.
- **115. `DualLoopDlmOutput`**: 이중 반복 마스크 확산의 구조화 출력(`final_tokens`, `final_hidden`, `outer_step_confidences`, `outer_steps`, `inner_loops`).
- **116. `DiffusionAdaptiveLlm`**: 양방향 LLaDA/Dream/LLaDA-MoE, `HybridPrefixBidirectional` TiDAR, `BlockDiffusion` DiffusionGemma(`ComposableKvCache` Trifecta 디코드 포함), 그리고 L3 `DualLoopStateCarry`로 외부 디노이징 스텝 $t$ 수평 전달과 내부 깊이 루프 $k$ 수직 전달을 결합한 `DualLoopTransformer` 백본(`has_dual_loop_carry`, `forward_dual_loop_step`, `run_iterative_dlm_denoise`)을 통합 실행하는 `LlmModel` 엔진입니다.

---

## 11. 종단 간 계층 조합 매트릭스

| 배포 워크로드 | L0 (`synop-hal`) | L1 (`synop-compute`) | L3 (`synop-nn`) | L5 (`synop-serve`) | L6 (`synop-framework`) | 외부 (`SynOP-Serve`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dory 2.0 4B 탄성 디코드 + 자가 추론** | `L2CacheCapabilities`, `StreamL2PinGuard` | `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update` | `DLoopSpeculativeDrafter` | `RecurrentKvCacheMode::LastLoop`, `rewind_layer_sequence`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `SpecDraftStrategy::SelfLoopDraft`, `LoopedTpsRooflineEstimator` | `DepthDistillationTrainer` (`Ladder` / `TopTeacher`) | `Dory2Llm`, `Dory2GatedDeltaProductLayer`, `Dory2LoopConditioner`, `Dory2StateUpdate` |
| **Intern-S2-Mobius 지식-추론 분리 서빙** | `L2AccessPolicyWindow`, `StreamL2PinGuard` | `moe_topk_permute_fwd`, `moe_unpermute_combine_fwd` | `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock` | `LoopedL2ResidencyPlanner`, `LoopedL2Plan::try_pin_buffer` | — | `MobiusDecoupledLlm`, `MobiusDecoupledLlmConfig` |
| **Ouro / Huginn / UT 깊이 적응형 서빙** | `StreamL2PinGuard` | `sdpa`, `rmsnorm` | `LoopedTransformerBlock`, `InputInjectionMode` | `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `DynamicHaltingCompactor` | `DepthDistillationTrainer` | `LoopedDecoderLlm`, `LoopInjectionKind` |
| **LLaDA / Dream / BD3-LM / TiDAR / LoopMDM** | `Philox4x32` (`synop-dtype`) | `BlockDiffMaskTag`, `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd` | `DiscreteDiffusionScheduler`, `DiscreteNoiseSchedule`, `RemaskPolicy`, `DualLoopStateCarry` | `SpecDraftStrategy::TiDarSelfDraft`, `ComposableKvCache` | — | `DiffusionAdaptiveLlm`, `DiffusionAdaptiveVariant`, `DualLoopDlmOutput` |
| **Looped-DiT 및 무이음새 루핑 비디오** | `StreamL2PinGuard` | `adaln_rmsnorm`, `roll` | `LoopedDiTBlock`, `LatentCycleShiftSchedule` | `LoopedL2ResidencyPlanner` | — | Looped DiT / Video 파이프라인 |
| **다단계 추론 서빙 (MTP / DFlash / DSpark / Medusa / EAGLE × DLoop)** | `Philox4x32` (무손실 검증) | `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`, `concat_last_dim_2d_fwd` | `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`, `DLoopSpeculativeDrafter<D>`, `HardwareAwareConfidenceScheduler`, `compute_dloop_loop_aware_loss` | `FrontierSpeculativeBridge`, `SpecDraftStrategy` (10종), `SpecTreeCandidate`, `SpeculativeDecodeCoordinator`, `KvRewindReceipt`, `KvCacheManager::rewind_sequence_pages` | — | 모든 `LlmModel` 타깃 |

---

**연관 개념 문서**: [시퀀스 믹싱과 어텐션 아키텍처](sequence-mixing-and-attention.md) · [Paged KV & Radix 프리픽스 캐시](paged-kv-and-radix-prefix-cache.md) · [추론 디코딩 내부 구조](speculative-decoding-internals.md) · [Looped Models & DLoop Acceleration (EN)](../../../concepts/looped-models-and-dloop-acceleration.md)
