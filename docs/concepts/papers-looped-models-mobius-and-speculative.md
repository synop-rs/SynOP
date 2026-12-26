# Research Encyclopedia (Vol. 2): Looped Transformers, Intern-S2-Mobius, Dory 2.0, Discrete Diffusion LMs & Self-Speculative Serving

:::tldr
- **Scope** | Complete paper-to-object reference mapping **35 verified research papers and hardware specifications** onto **116 verbatim Rust `struct`, `enum`, `trait`, and `fn` objects** across SynOP Layers 0, 1, 3, 5, 6 and external `SynOP-Serve`.
- **Vertical Architecture** | Traces how hardware L2 persistence pinning (**L0** `synop-hal`), Householder Gated DeltaProduct / AdaLN-RMSNorm / Adaptive-Delta / Block-Diffusion GPU kernels (**L1** `synop-compute`), weight-tied looped transformers, `Intern-S2-Mobius` decoupled memory-reasoners, discrete diffusion schedulers, and NAVER `DLoop` speculative drafters (**L3** `synop-nn`), hardware-aware CDB / `LoopFold` / `LoopCache` / `LastLoop` KV serving runtimes (**L5** `synop-serve`), and non-RL Elastic Depth Distillation (**L6** `synop-framework::distill`) compose beneath `INV-5`-isolated model engines in **`SynOP-Serve`**.
- **Boundary Discipline** | Core `SynOP/crates/` holds exclusively model-agnostic primitives; checkpoint-specific architectures (`Dory2Llm`, `MobiusDecoupledLlm`, `LoopedDecoderLlm`, `DiffusionAdaptiveLlm`) live outside core crates in `SynOP-Serve/src/models/`.
:::

---

## 1. Architectural Synthesis: Paper Families to L0–L6 + `SynOP-Serve`

Weight-tied recurrent depth, decoupled knowledge-reasoning memory, non-autoregressive discrete diffusion, and multi-stage speculative decoding converge on a shared systems bottleneck: **weight-read HBM bandwidth, loop-indexed KV/state memory growth, and verification latency under dynamic depth**. SynOP resolves these constraints across strictly acyclic layers without leaking model-family logic into lower crates (`INV-5`):

```mermaid
flowchart TD
    subgraph PAPERS["Research Paper Families (35 Verified Sources)"]
        P_HW["Hardware Spec: CUDA L2 Persistence Access Policy Window"]
        P_LOOP["Looped Reasoning: ACT, Universal Transformers, Huginn, Ouro, Dory 2.0"]
        P_LIN["Linear RNN & Norm: DeltaProduct (Householder), DiT (AdaLN-Zero)"]
        P_MOB["Decoupled & Looped Diffusion: Intern-S2-Mobius, Looped-DiT, LoopMDM, Dual-Loop Carry, Mobius Video"]
        P_DLM["Discrete Diffusion LMs: MDLM, LLaDA, Dream 7B, BD3-LM, TiDAR"]
        P_SPEC["Speculative Decoding: Leviathan/Chen, MTP, DeepSeek-V3, Medusa, EAGLE 1-3, DFlash, DSpark, DLoop"]
        P_SYS["Looped Serving & Distill: CDB, PLT, WaveFront, LoopFold, LoopCache, Hinton KD"]
    end

    subgraph L0["Layer 0: synop-hal (Hardware Abstraction)"]
        O_L0["L2AccessProperty, L2CacheCapabilities, L2AccessPolicyWindow, HardwareDevice L2 API, StreamL2PinGuard"]
    end

    subgraph L1["Layer 1: synop-compute (CPU + CUDA NVRTC Kernels)"]
        O_L1A["gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update"]
        O_L1B["BlockDiffMaskTag, block_diffusion_attn_fwd, dlm_token_confidence_fwd, concat_last_dim_2d_fwd"]
    end

    subgraph L3["Layer 3: synop-nn (Model-Agnostic Neural Primitives)"]
        O_L3A["LoopedTransformerBlock, LoopedTransformerConfig, InputInjectionMode"]
        O_L3B["LoopedDiTBlock, DualLoopStateCarry, LatentCycleShiftSchedule"]
        O_L3C["SharedMemoryFfnPool, MobiusBackwardResidual, MobiusAttentionReasoner, MobiusDecoupledBlock"]
        O_L3D["DiscreteDiffusionScheduler, DiscreteNoiseSchedule, RemaskPolicy, TiDarDualStepOutcome"]
        O_L3E["SpeculativeDrafter SPI, MtpModuleChain, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DLoopSpeculativeDrafter"]
    end

    subgraph L5["Layer 5: synop-serve (Pure Inference Runtime, INV-5)"]
        O_L5A["LoopedL2ResidencyPlanner, CrossLoopBatchScheduler, DynamicHaltingCompactor, ContinuousDepthBatcher"]
        O_L5B["LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator"]
        O_L5C["RecurrentKvCacheMode, ComposableKvCache::rewind_layer_sequence, KvRewindReceipt, KvCacheManager"]
        O_L5D["SpecDraftStrategy (10 modes incl. Medusa/EAGLE/SelfLoop/DLoop), SpeculativeDecodeCoordinator, FrontierSpeculativeBridge"]
    end

    subgraph L6["Layer 6: synop-framework::distill (Non-RL Training)"]
        O_L6["DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, OpdDivergenceKind, depth_distillation_step"]
    end

    subgraph EXT["External SynOP-Serve (Model-Specific Serving Engines)"]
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
    O_L6 -.->|"Elastic Depth Alignment"| O_EXT
```

### Cross-Layer Execution Lifecycle

1. **L0 (`synop-hal`) -> L5 (`synop-serve`)**: `HardwareDevice::l2_cache_capabilities()` probes CUDA persisting L2 capacities (`CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`). `LoopedL2ResidencyPlanner` classifies a looped core working set as `L2PinnedWholeBlock`, `L2PinnedMicroLoop`, or `HbmBoundCrossLoopAndSelfSpec`, and `LoopedL2Plan::try_pin_buffer` creates an RAII `StreamL2PinGuard` that binds `L2AccessPolicyWindow` onto the active execution stream.
2. **L1 (`synop-compute`) -> L3 (`synop-nn`) & `SynOP-Serve`**: Fused CPU/CUDA NVRTC kernels supply exact rank-$n_h$ Householder recurrence (`gated_deltaproduct_recurrence`), loop-conditioned normalization (`adaln_rmsnorm`), loop-seam interpolation (`adaptive_delta_state_update`), 5-mode discrete diffusion attention (`block_diffusion_attn_fwd`), and single-kernel argmax/confidence/margin/entropy reduction (`dlm_token_confidence_fwd`).
3. **L3 (`synop-nn`) -> L5 (`synop-serve`)**: `SpeculativeDrafter` implementations (`MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`) compose with zero-extra-parameter `DLoopSpeculativeDrafter<D>` and adapt directly into L5 `SpecTreeCandidate` verification and rollback via `FrontierSpeculativeBridge` and `SpeculativeDecodeCoordinator`.
4. **L5 (`synop-serve`) Scheduling & KV Co-Design**: `RecurrentKvCacheMode::{PerLoop, LastLoop}` and `ComposableKvCache::rewind_layer_sequence` bound recurrent attention KV memory to $O(1)$ in loop count, while `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `LoopFoldPlanner`, and `LoopCacheCycleBatcher` amortize HBM weight reads across heterogeneous depths and Draft/Verify roles.
5. **L6 (`synop-framework::distill`) -> Serving Acceptance Rate**: `DepthDistillationTrainer` aligns shallower loop distributions $p_S$ toward deeper teacher loops $p_T$ while tracking the exact theoretical single-token `loop_draft` self-speculative acceptance probability $p_{\text{accept}} = \sum_v \min(p_T(v), p_S(v))$, closing the training-to-serving loop without coupling inference runtimes to training frameworks.

---

## 2. Verified Research Paper & Hardware Specification Catalog

Every citation below has been verified against primary arXiv identifiers or official technical documentation. Works published as official technical releases rather than arXiv preprints cite their exact official URLs directly.

| # | Short Name | Verified Title | Authors / Organization | Venue / Year | Verified Identifier / URL | Mapped Layers & Core Objects |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **ACT** | *Adaptive Computation Time for Recurrent Neural Networks* | Alex Graves (Google DeepMind) | arXiv 2016 | `arXiv:1603.08983` | L3 `LoopedTransformerBlock`; L5 `DynamicHaltingCompactor`, `HaltDecision`; `LoopedDecoderLlm` |
| 2 | **Universal Transformers** | *Universal Transformers* | Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser (Google Brain / DeepMind / UvA) | ICLR 2019 | `arXiv:1807.03819` | L3 `LoopedTransformerBlock`, `InputInjectionMode::Additive`; `LoopedDecoderLlm` |
| 3 | **Huginn (Recurrent Depth)** | *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | Jonas Geiping, Tom Goldstein et al. (UMD / MPI / LLNL) | Feb 2025 | `arXiv:2502.05171` | L3 `LoopedTransformerConfig::huginn_gated`, `InputInjectionMode::Gated`; `LoopInjectionKind::ConcatAdapter`, `LoopedDecoderLlm` |
| 4 | **Ouro (LoopLM)** | *Scaling Latent Reasoning via Looped Language Models* | Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, ..., Tianle Cai, Ge Zhang, Wenhao Huang, Yoshua Bengio, Jason Eshraghian (ByteDance Seed et al.) | Oct 2025 | `arXiv:2510.25741` | L3 `LoopedTransformerBlock`; L5 `CrossLoopBatchScheduler`; `LoopedDecoderLlm` (`ouro`) |
| 5 | **Dory 2.0** | *NVIDIA Nemotron Labs Dory 2.0 (`Dory2.0-4B` — Elastic Latent Recurrence)* | NVIDIA Research / Nemotron Labs | Official Research Release | `https://research.nvidia.com/labs/nemotron/dory2.0/` | L1 `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`; L5 `RecurrentKvCacheMode::LastLoop`, `SpecDraftStrategy::SelfLoopDraft`; L6 `DepthDistillationTrainer`; `Dory2Llm` |
| 6 | **DeltaProduct** | *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products* | Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi | Feb 2025 | `arXiv:2502.10297` | L1 `gated_deltaproduct_recurrence`; `Dory2GatedDeltaProductLayer` |
| 7 | **DiT (AdaLN-Zero)** | *Scalable Diffusion Models with Transformers* | William Peebles, Saining Xie | ICCV 2023 | `arXiv:2212.09748` | L1 `adaln_rmsnorm`; L3 `LoopedDiTBlock::zero_init_adaln`; `Dory2AdaLn` |
| 8 | **Intern-S2-Mobius / Mobius-v0** | *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* | Intern-S2-Mobius Team (Kai Chen, Jifeng Ding, Ning Ding, Dahua Lin, et al., Shanghai AI Laboratory) | Aug 2026 | `arXiv:2608.14290` | L3 `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock`; `MobiusDecoupledLlm` |
| 9 | **Looped-DiT** | *Looped Diffusion Transformer (Looped-DiT)* | Yong Xien Chng, Tianyi Chen, Wenwen Tong, Haiwen Diao, Zhongang Cai, Lei Yang, Ziwei Liu, Lewei Lu, Dahua Lin, Gao Huang (SenseTime / Tsinghua / NTU) | Sep 2026 | `arXiv:2609.40305` | L3 `LoopedDiTConfig`, `LoopedDiTBlock` (Self-Modulating Attention + deep supervision) |
| 10 | **LoopMDM** | *Looped Diffusion Language Models* | Sanghyun Lee, Chunsan Hong, Seungryong Kim, Jonghyun Lee, Jongho Park, Dongmin Park | May 2026 | `arXiv:2605.26106` | L3 `DualLoopStateCarry`; `DiffusionAdaptiveVariant::LoopMdm`, `DiffusionAdaptiveLlm` |
| 11 | **Don't Restart the Loop** | *Don't Restart the Loop: Carrying State in Looped Diffusion Language Models* | Emmanouil Angelis, Tobias Höppe, Vincent Pauline, Kalyan Varma Nadimpalli, Stefan Bauer (Helmholtz AI / TUM / MCML) | Dec 2026 | `arXiv:2612.24815` | L3 `DualLoopStateCarry` (Horizontal + Vertical state carry); `DualLoopDlmOutput`, `DiffusionAdaptiveLlm::run_iterative_dlm_denoise` |
| 12 | **Mobius Video Looping** | *Mobius: Text to Seamless Looping Video Generation via Latent Shift* | Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao | SIGGRAPH / Feb 2025 | `arXiv:2502.20307` | L3 `LatentCycleShiftSchedule` |
| 13 | **MDLM** | *Simple and Effective Masked Diffusion Language Models* | Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, Volodymyr Kuleshov (Cornell) | NeurIPS 2024 | `arXiv:2406.07524` | L3 `DiscreteNoiseSchedule::{CosineMask, LogLinear}`, `DiscreteDiffusionScheduler` |
| 14 | **LLaDA** | *LLaDA: Large Language Diffusion Models* | Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, Chongxuan Li (RUC / Ant Group) | Feb 2025 | `arXiv:2502.09992` | L1 `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`; L3 `DiscreteDiffusionScheduler::llada_default`, `RemaskPolicy::{LowConfidence, SemiArBlock}`; `DiffusionAdaptiveVariant::{LLaDA, LLaDAMoe}` |
| 15 | **Dream 7B** | *Dream 7B: Diffusion Large Language Models* | Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, Lingpeng Kong (HKU / Huawei Noah's Ark Lab) | Aug 2025 | `arXiv:2508.15487` | L3 `RemaskPolicy::TopKMargin`, `DiscreteDiffusionScheduler`; `DiffusionAdaptiveVariant::Dream` |
| 16 | **Block Diffusion (BD3-LM)** | *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* | Marianne Arriola et al. (Cornell / Kuleshov Group) | ICLR 2025 (Oral) | `arXiv:2503.09573` | L1 `BlockDiffMaskTag::BlockDiffusion`; L3 `DiscreteDiffusionScheduler::diffusion_gemma_default`; `DiffusionAdaptiveVariant::DiffusionGemma` |
| 17 | **TiDAR** | *TiDAR: Think in Diffusion, Talk in Autoregression* | Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Jan Kautz, Ce Zhang, Pavlo Molchanov (NVIDIA / UChicago / GaTech) | Nov 2025 | `arXiv:2511.08923` | L1 `BlockDiffMaskTag::HybridPrefixBidirectional`; L3 `TiDarJointLossReport`, `TiDarDualStepOutcome`, `compute_tidar_joint_loss`, `tidar_verify_and_draft_step`; L5 `SpecDraftStrategy::TiDarSelfDraft`; `DiffusionAdaptiveVariant::TiDAR` |
| 18 | **Speculative Decoding** | *Fast Inference from Transformers via Speculative Decoding* | Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research) | ICML 2023 (Oral) | `arXiv:2211.17192` | L3 `DiscreteDiffusionScheduler::tidar_verify_and_draft_step`, `SpeculativeDrafter`; L5 `SpecDraftStrategy::DraftModel`, `SpeculativeDecodeCoordinator`; L6 `self_spec_accept_prob` |
| 19 | **Speculative Sampling** | *Accelerating Large Language Model Decoding with Speculative Sampling* | Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper (Google DeepMind) | Feb 2023 | `arXiv:2302.01318` | L5 `SpeculativeDecodeCoordinator::verify_and_commit_candidate`, `KvRewindReceipt` |
| 20 | **MTP (Multi-Token Prediction)** | *Better & Faster Large Language Models via Multi-token Prediction* | Gloeckle et al. (Meta FAIR) | ICML 2024 | `arXiv:2404.19737` | L3 `MtpDepthHead`, `MtpModuleChain`; L5 `SpecDraftStrategy::MtpChain` |
| 21 | **DeepSeek-V3 (Sequential MTP)** | *DeepSeek-V3 Technical Report* | DeepSeek-AI | Dec 2024 | `arXiv:2412.19437` | L3 `MtpDepthHead`, `MtpModuleChain::compute_mtp_training_loss` |
| 22 | **Medusa** | *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* | Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee et al. (Princeton / Together AI / UIUC / CMU) | ICML 2024 | `arXiv:2401.10774` | L5 `SpecDraftStrategy::MedusaHeads`, `SpecTreeCandidate` |
| 23 | **EAGLE** | *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (PKU / MSR / Waterloo / Vector) | ICML 2024 | `arXiv:2401.15077` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate`, `SpeculativeDecodeCoordinator` |
| 24 | **EAGLE-2** | *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | EMNLP 2024 | `arXiv:2406.16858` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate` (dynamic tree `parent_indices` / `depths`) |
| 25 | **EAGLE-3** | *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | Mar 2025 | `arXiv:2503.01840` | L3 `DraftContext::target_layer_contexts`; L5 `SpecDraftStrategy::EagleTree` |
| 26 | **DFlash** | *DFlash: Block Diffusion for Flash Speculative Decoding* | Jian Chen, Yesheng Liang, Zhijian Liu (UC San Diego) | Feb 2026 | `arXiv:2602.06036` | L3 `DFlashBlockDiffusionDrafter`, `DrafterKind::DFlashBlockDiffusion`; L5 `SpecDraftStrategy::DFlashBlockDiffusion` |
| 27 | **DSpark** | *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation* | Xin Cheng, Xingkai Yu, Chenze Shao et al. (Peking University / DeepSeek-AI) | Jul 2026 | `arXiv:2607.05147` | L3 `DSparkConfidenceDrafter`, `VerificationLengthScheduler`, `HardwareAwareConfidenceScheduler`; L5 `SpecDraftStrategy::DSparkConfidence` |
| 28 | **NAVER DLoop** | *DLoop: Looped Speculative Decoding* | Geonmo Gu, Byeongho Heo, HeeJae Jun, Yoohoon Kang, Sangmin Lee, Sangdoo Yun, Dongyoon Han (NAVER AI Lab / NAVER AI Search Platform / Korea University) | Oct 2026 | `arXiv:2610.07659` | L3 `DLoopConfidenceMetric`, `dloop_stage_confidence`, `DLoopConfig`, `DLoopStageRecord`, `DLoopLoopedProposal`, `DLoopLoopAwareLossReport`, `compute_dloop_loop_aware_loss`, `DLoopSpeculativeDrafter<D>`; L5 `SpecDraftStrategy::DLoopConfidenceGated` |
| 29 | **Continuous Depth Batching (CDB)** | *Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching* | Kristian Schwethelm, Daniel Rueckert, Georgios Kaissis | Aug 2026 | `arXiv:2608.09444` | L5 `PendingDepthToken`, `CdbStepReport`, `CdbStats`, `ContinuousDepthBatcher`, `CrossLoopBatchScheduler` |
| 30 | **Parallel Loop Transformer (PLT)** | *Parallel Loop Transformer for Efficient Test-Time Computation Scaling* | Bohong Wu et al. (ByteDance Seed) | Oct 2025 | `arXiv:2510.24824` | L5 `CrossLoopWave`, `CrossLoopBatchScheduler`, `LoopFoldPlanner` |
| 31 | **WaveFront Decoding (WFD)** | *WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models* | Ha & Kim | Sep 2026 | `arXiv:2609.23033` | L5 `LoopFoldEntry`, `LoopFoldWave`, `LoopFoldSchedule`, `LoopFoldPlanner` |
| 32 | **LoopFold** | *LoopFold: Parallelizing Recurrent Depth in Looped Transformers* | Feichen Song, Boyi Zeng, Yiqin Hao, Shixiang Song, He Li, Yizhou Yang, Zitong Wang, Yifan Liu, Ziwei He, Zhouhan Lin | Oct 2026 | `arXiv:2610.35556` | L5 `LoopFoldPlanner`, `LoopFoldSchedule`; `Dory2Llm::forward_loop_folded_prefill` |
| 33 | **LoopCache** | *LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers* | Zizhuo Fu, Haochen Huang, Shengxuan Qiu, Linye Wei, Ziyu Tang, Runsheng Wang, Meng Li | Nov 2026 | `arXiv:2611.24301` | L5 `LoopCacheTokenRole`, `LoopCacheAlignedBatch`, `LoopCacheCycleBatcher` |
| 34 | **Knowledge Distillation** | *Distilling the Knowledge in a Neural Network* | Geoffrey Hinton, Oriol Vinyals, Jeff Dean (Google) | 2015 (NIPS 2014 Workshop) | `arXiv:1503.02531` | L6 `DepthDistillationConfig` ($T^2$ scaling), `depth_distillation_step`, `DepthDistillationTrainer` |
| 35 | **CUDA L2 Cache Persistence** | *CUDA C++ Programming Guide — L2 Cache Access Management (`cudaAccessPolicyWindow` / `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`)* | NVIDIA Developer Documentation | CUDA 11.0+ (SM 8.0+) | `https://docs.nvidia.com/cuda/cuda-c-programming-guide/#l2-cache-access-management` | L0 `L2AccessProperty`, `L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`; L5 `GpuL2HardwareProfile`, `LoopedL2ResidencyPlanner` |

---

## 3. Layer 0: Hardware L2 Cache Persistence Pinning (`synop-hal`)

### Research & Hardware Grounding
- **Specification:** NVIDIA CUDA 11.0+ L2 Cache Access Management (`cudaAccessPolicyWindow`, `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`, `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`, `cuCtxResetPersistingL2Cache`) on Ampere (SM 8.0) and newer GPUs.
- **Core Insight:** Weight-tied looped cores and globally shared FFN pools (`SharedMemoryFfnPool`, `Dory2Llm::recurrent_layers`) read identical weight tensors on loops $k = 1, 2, \dots, K$. Reserving a persisting L2 cache set-aside and marking weight buffers `Persisting` while streaming activations use `Streaming` keeps hot weights in on-chip L2 SRAM (5–24 TB/s) rather than re-fetching them from HBM/GDDR (1–8 TB/s) on loops $2 \dots K$.

### Object-by-Object Breakdown (`crates/synop-hal/src/`)

| # | Object | Kind | Exact Module Path |
| :-: | :--- | :--- | :--- |
| 1 | `L2AccessProperty` | `enum` (`#[repr(i32)]`) | `crates/synop-hal/src/core/types.rs` |
| 2 | `L2CacheCapabilities` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 3 | `L2AccessPolicyWindow` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 4 | `HardwareDevice` L2 Persistence API | `trait` methods + `CudaDevice` impl | `crates/synop-hal/src/core/device.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs` |
| 5 | `StreamL2PinGuard<'a>` | `struct` (RAII) | `crates/synop-hal/src/core/device.rs` |

#### 1. `L2AccessProperty` (`synop_hal::L2AccessProperty`)
- **Definition:** `#[repr(i32)]` 4-byte ABI-locked enum matching CUDA `CUaccessProperty`: `Normal = 0` (default), `Streaming = 1`, `Persisting = 2`.
- **Invariants & Cross-Layer Role:** Verified at compile time (`size_of::<L2AccessProperty>() == 4`) and translated directly to `CU_ACCESS_PROPERTY_*` inside `accel/cuda/driver/ffi_vtable.rs`.

#### 2. `L2CacheCapabilities` (`synop_hal::L2CacheCapabilities`)
- **Fields:** `l2_cache_bytes: usize`, `max_persisting_l2_bytes: usize`, `max_access_policy_window_bytes: usize`, `supports_l2_pinning: bool`.
- **Constructors & Probing:** `L2CacheCapabilities::unsupported_with_l2(l2_bytes)` provides a safe fallback for CPU, Metal, or pre-SM80 backends. On CUDA, `CudaDevice` probes `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` and `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE` and sets `supports_l2_pinning = vtable.supports_l2_persistence_api() && max_persisting_l2_bytes > 0 && max_access_policy_window_bytes > 0`.
- **Cross-Layer Role:** Consumed by Layer 5 `GpuL2HardwareProfile::from_hal_capabilities` and `LoopedL2Plan::try_pin_buffer`.

#### 3. `L2AccessPolicyWindow` (`synop_hal::L2AccessPolicyWindow`)
- **Fields:** `base_ptr: u64`, `num_bytes: usize`, `hit_ratio: f32`, `hit_prop: L2AccessProperty`, `miss_prop: L2AccessProperty`.
- **Methods & Invariants:**
  - `persisting(base_ptr, num_bytes, hit_ratio) -> HalResult<Self>`: assigns `hit_prop = Persisting`, `miss_prop = Streaming`; rejects `num_bytes > 0 && base_ptr == 0` (`HalError::NullPointer`) and non-finite or out-of-range `hit_ratio` outside `[0.0, 1.0]`.
  - `disabled() -> Self`: official CUDA reset window (`num_bytes = 0`, `Normal`/`Normal`).
  - `validate() -> HalResult<()>`: additionally forbids `miss_prop == Persisting` per CUDA specification.
  - `is_disabled() -> bool`: returns `self.num_bytes == 0`.

#### 4. `HardwareDevice` L2 Persistence Trait API & `CudaDevice` Dispatch
- **Trait Methods (`crates/synop-hal/src/core/device.rs`):**
  - `l2_cache_capabilities(&self) -> L2CacheCapabilities`
  - `set_persisting_l2_cache_size(&self, bytes: usize) -> HalResult<usize>`
  - `reset_persisting_l2_cache(&self) -> HalResult<()>`
  - `set_stream_l2_access_window(&self, stream: &dyn ExecutionStream, window: &L2AccessPolicyWindow) -> HalResult<()>`
  - `clear_stream_l2_access_window(&self, stream: &dyn ExecutionStream) -> HalResult<()>` (defaults to submitting `L2AccessPolicyWindow::disabled()`).
- **CUDA Driver Binding (`crates/synop-hal/src/accel/cuda/driver/backend.rs`):** Clamps `bytes` to `max_persisting_l2_bytes` before calling `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`, invokes `cuCtxResetPersistingL2Cache()`, and validates `window.num_bytes <= max_access_policy_window_bytes` before packing a 64-byte `CuStreamAttrValue` for `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)`.

#### 5. `StreamL2PinGuard<'a>` (`synop_hal::StreamL2PinGuard`)
- **Fields (private):** `device: &'a dyn HardwareDevice`, `stream: &'a dyn ExecutionStream`, `window: L2AccessPolicyWindow`, `active: bool`.
- **Methods & RAII Invariant:** `StreamL2PinGuard::pin(device, stream, window)` installs the window on `stream`; `window()` and `is_active()` inspect state; `release(self) -> HalResult<()>` explicitly clears the window and disarms `Drop`; `Drop` guarantees `clear_stream_l2_access_window` runs automatically even on early error returns, preventing lingering persisting lines from polluting subsequent non-looped kernels.

---

## 4. Layer 1: Hybrid Recurrent, Loop-Conditioning & Discrete Diffusion Kernels (`synop-compute`)

### Research Grounding & Core Mathematics
- **DeltaProduct (`arXiv:2502.10297`, Siems et al. 2025):** Standard DeltaNet performs one rank-1 online gradient step per token. DeltaProduct generalizes this to $n_h \ge 1$ sequential rank-1 Householder steps per token, forming a diagonal-plus-rank-$n_h$ transition operator $\prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$. Allowing $\beta_{t,j} \in (0, 2)$ (`allow_neg_eigval = true`) introduces negative eigenvalues (Householder reflections as $\beta \to 2$), enabling exact finite-group state tracking and stronger length extrapolation.
- **DiT AdaLN (`arXiv:2212.09748`, Peebles & Xie 2023) & Dory 2.0 (`research.nvidia.com/labs/nemotron/dory2.0/`):** Loop-index conditioning requires affine modulation over RMSNorm (`adaln_rmsnorm`) and smooth residual state interpolation across loop boundaries (`adaptive_delta_state_update`).
- **Discrete Diffusion Attention & Confidence (`arXiv:2502.09992`, `arXiv:2503.09573`, `arXiv:2511.08923`):** Unifying Causal, Bidirectional, Sliding-Window, Block-Diffusion (BD3-LM), and TiDAR Hybrid Prefix-Causal + Block-Bidirectional masks in a single device-resident online-softmax kernel eliminates host-device synchronization on DLM inference hot paths.

### Object-by-Object Breakdown (`crates/synop-compute/src/`)

| # | Object | Kind | Exact Module Path |
| :-: | :--- | :--- | :--- |
| 6 | `gated_deltaproduct_recurrence` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 7 | `adaln_rmsnorm` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 8 | `adaptive_delta_state_update` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 9 | `BlockDiffMaskTag` | `enum` (`#[repr(u32)]`) | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 10 | `block_diffusion_attn_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 11 | `dlm_token_confidence_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 12 | `concat_last_dim_2d_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |

#### 6. `gated_deltaproduct_recurrence` (`synop_compute::gated_deltaproduct_recurrence`)
- **Signature & Tensor Contracts:** Inputs `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]` (dense `F32`, mutable, `H_v % H_k == 0`, `n_h >= 1`); returns `[B, S, H_v, D_v]`.
- **Exact Recurrence:** For each token $t \in [0, S)$ and value head $h_v$ mapped to key head $h_k = \lfloor h_v / (H_v / H_k) \rfloor$:
  $$g_t = -\exp(a_{\log}[h_v]) \cdot \operatorname{softplus}(a_{t,h_v} + b_{\Delta t}[h_v]), \qquad S \leftarrow \exp(g_t)\, S$$
  For $j = 0 \dots n_h - 1$:
  $$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + 10^{-6}}}, \quad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2 & \text{if } \texttt{allow\_neg\_eigval} \\ 1 & \text{otherwise} \end{cases}, \quad S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}(v_{t,j} - S^\top \hat{k}_{t,j})\right)^\top$$
  $$y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + 10^{-6}}\,\sqrt{D_k}}\right)$$
- **Dispatch & Cross-Layer Role:** Supports `NativeCuda` (`hcuda::cuda_gated_deltaproduct_recurrence`), `NativeCpu`, and `HostBridged`. Powers `Dory2GatedDeltaProductLayer` in `SynOP-Serve`.

#### 7. `adaln_rmsnorm` (`synop_compute::adaln_rmsnorm`)
- **Signature & Tensor Contracts:** `x: [..., D]`, `weight: [D]`, broadcastable `scale` and `shift` (`[D]` or `[..., D]`), finite `eps >= 0.0` (dense `F32`).
- **Formula:**
  $$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2, -1) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$
- **Invariants & Cross-Layer Role:** Resolves per-row vs broadcast modulation via `resolve_adaln_modulation` without redundant allocations when `scale`/`shift` are 1-row. Consumed by L3 `LoopedDiTBlock` and `SynOP-Serve` `Dory2AdaLn`.

#### 8. `adaptive_delta_state_update` (`synop_compute::adaptive_delta_state_update`)
- **Signature & Tensor Contracts:** `state: [..., D]`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]` (dense `F32`).
- **Formula:**
  $$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$
  where $\operatorname{softplus}(u)$ switches smoothly to $u$ for $u > 20$ and $e^u$ for $u < -20$ to prevent float overflow/underflow.
- **Cross-Layer Role:** Powers loop-seam state transitions in `SynOP-Serve::Dory2StateUpdate`.

#### 9. `BlockDiffMaskTag` (`synop_compute::BlockDiffMaskTag`)
- **Variants (`#[repr(u32)]`):**
  - `Causal = 0`: $k_j \le q_i$
  - `Bidirectional = 1`: full all-to-all visibility (LLaDA / Dream / DFlash)
  - `SlidingWindow = 2`: $k_j \le q_i < k_j + \text{param0}$
  - `BlockDiffusion = 3`: $\lfloor k_j / B \rfloor \le \lfloor q_i / B \rfloor$ with $B = \text{param0}$ (BD3-LM / DiffusionGemma)
  - `HybridPrefixBidirectional = 4`: TiDAR mask — causal over $[0, P)$ ($P = \text{param0}$), while suffix tokens $q_i \ge P$ attend causally to the clean prefix $[0, P)$ and block-bidirectionally across suffix blocks of length $\text{param1}$.

#### 10. `block_diffusion_attn_fwd` (`synop_compute::block_diffusion_attn_fwd`)
- **Signature & Tensor Contracts:** `q: [B, H_q, S_q, D_k]`, `k: [B, H_kv, S_k, D_k]`, `v: [B, H_kv, S_k, D_v]` (`H_q % H_kv == 0`), `mask: BlockDiffMaskTag`, `param0`, `param1`, `softcap: f32`; returns `(out: [B, H_q, S_q, D_v], lse: [B, H_q, S_q])`.
- **Invariants & Cross-Layer Role:** Runs online softmax with optional `softcap * tanh(score / softcap)` on CUDA NVRTC (`synop_block_diffusion_attn_fwd`) or CPU. Powers L3 `DFlashBlockDiffusionDrafter` and `SynOP-Serve::DiffusionAdaptiveLlm`.

#### 11. `dlm_token_confidence_fwd` (`synop_compute::dlm_token_confidence_fwd`)
- **Signature & Outputs:** Takes `logits: [N, V]` or `[B, S, V]` and `temperature: f32` (clamped $\ge 10^{-4}$); returns 4 device-resident tensors: `(pred_ids: I32, conf: F32, margin: F32, entropy: F32)` computing argmax token ID, max probability $p_{(1)}$, top-2 margin $p_{(1)} - p_{(2)}$, and Shannon entropy $-\sum_v p_v \ln p_v$ in one fused CUDA NVRTC pass (`synop_dlm_token_confidence_fwd`).
- **Cross-Layer Role:** Eliminates `[B, S, V]` host readbacks across L3 `DiscreteDiffusionScheduler`, L3 `MtpModuleChain` / `DFlashBlockDiffusionDrafter` / `DSparkConfidenceDrafter`, and `SynOP-Serve::DiffusionAdaptiveLlm`.

#### 12. `concat_last_dim_2d_fwd` (`synop_compute::concat_last_dim_2d_fwd`)
- **Signature & Role:** Device-resident 2D last-dimension concatenation `a: [N, Da], b: [N, Db] -> [N, Da + Db]` (`synop_concat_last_dim_2d_fwd`), eliminating host roundtrips inside L3 `MtpDepthHead` and `DSparkConfidenceDrafter`.

*(Supporting L1 hybrid kernels in `hybrid_ops.rs` also invoked by `Dory2Llm` include `causal_conv1d_silu` for in-place `[B, C, K-1]` depthwise causal convolution + SiLU and `rmsnorm_gated` for SiLU-gated RMSNorm output projection.)*

---

## 5. Layer 3: Looped Transformers, Looped Diffusion & Intern-S2-Mobius (`synop-nn`)

### 5.1 Weight-Tied Recurrent-Depth Transformers (`crates/synop-nn/src/looped_transformer.rs`)

- **Papers:**
  - **ACT** (*Adaptive Computation Time for Recurrent Neural Networks*, Graves 2016, `arXiv:1603.08983`): scalar per-step halting probability $p_k = \sigma(w_h^\top h_k + b_h)$, halting once $\sum_{j \le k} p_j \ge 1 - \epsilon$, emitting convexly weighted state $y = \sum_k w_k h_k$ with remainder weight $R = 1 - \sum_{j < k} p_j$.
  - **Universal Transformers** (Dehghani et al., ICLR 2019, `arXiv:1807.03819`): weight-tied parallel self-attention + FFN block iterated across depth with step coordinate embeddings and ACT halting.
  - **Huginn-0125** (*Scaling up Test-Time Compute with Latent Reasoning*, Geiping et al. 2025, `arXiv:2502.05171`): `prelude -> K × shared core -> coda` with input re-injection adapter scaling test-time compute in continuous latent space.
  - **Ouro** (*Scaling Latent Reasoning via Looped Language Models*, Zhu et al. / ByteDance Seed 2025, `arXiv:2510.25741`): 7.7T-token pre-trained LoopLMs with gated recurrent depth and entropy-regularized depth allocation.

| # | Object | Kind | Exact Module Path |
| :-: | :--- | :--- | :--- |
| 13 | `InputInjectionMode` | `enum` | `crates/synop-nn/src/looped_transformer.rs` |
| 14 | `LoopedTransformerConfig` | `struct` | `crates/synop-nn/src/looped_transformer.rs` |
| 15 | `LoopedTransformerBlock` | `struct` (`Module`, `PortModule`) | `crates/synop-nn/src/looped_transformer.rs` |

#### 13. `InputInjectionMode` (`synop_nn::InputInjectionMode`)
- **Variants:**
  - `None`: pure recurrent residual $h_{\text{in}} = h_k$.
  - `Additive`: Universal Transformer / Inkling Mini input anchoring $h_{\text{in}} = h_k + x_0$ for $k > 0$.
  - `Gated`: Huginn/Ouro convex anchor gate $g = \sigma(W_g h_k)$, $h_{\text{in}} = g \odot h_k + (1 - g) \odot x_0$ for $k > 0$.

#### 14. `LoopedTransformerConfig` (`synop_nn::LoopedTransformerConfig`)
- **Fields:** `d_model`, `d_ff`, `min_loops`, `max_loops`, `input_injection: InputInjectionMode`, `use_step_embedding: bool`, `halting_threshold: Option<f32>`, `norm_eps: f32`.
- **Presets:** `inkling_mini(d_model, d_ff, max_loops)` (`Additive`, `use_step_embedding = true`, `halting_threshold = Some(0.92)`) and `huginn_gated(d_model, d_ff, max_loops)` (`Gated`, `halting_threshold = None`).

#### 15. `LoopedTransformerBlock` (`synop_nn::LoopedTransformerBlock`)
- **Fields:** `cfg`, `prelude_proj: Linear`, `recurrent_body: Vec<HybridSequenceBlock>`, `injection_gate: Option<Linear>`, `halting_gate: Option<Linear>`, `coda_norm: RmsNorm`.
- **Ports & Methods:** Exports `PORT_LOOP_STEPS = "loop_steps"`. Accepts any `Vec<Arc<dyn SequenceMixer>>` (Softmax GQA/MLA, LinearAttention GDN/KDA, or SSM `SsmBlock`) inside `recurrent_body` with $O(1)$ parameter count independent of `max_loops`. `forward_looped_with_overlay` applies prelude projection $x_0$, per-step input anchoring, sinusoidal loop-step embedding $e_k$ (`NoiseFlowScheduler::sinusoidal_timestep_embedding` with base period `1_000.0`), shared `recurrent_body` traversal, optional ACT halting accumulation (`mean_dim(h, 1)` -> `halting_gate` -> `Sigmoid`, stopping once `k + 1 >= min_loops && cum_halt + p_k >= thresh`), and `coda_norm`. Propagates `ParamOverlay` (LoRA/QLoRA) across every iteration.

---

### 5.2 Looped Visual Diffusion, Dual-Loop Carry & Seamless Video Looping (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **Papers:**
  - **Looped-DiT** (Chng et al., Sep 2026, `arXiv:2609.40305`): iterates a weight-tied DiT block $K$ times inside each denoising step, introducing **Self-Modulating Attention** to prevent inter-loop feature collapse and **intermediate-loop deep supervision** across all $K$ outputs.
  - **LoopMDM** (*Looped Diffusion Language Models*, Lee et al., May 2026, `arXiv:2605.26106`) & **Don't Restart the Loop** (Angelis et al., Dec 2026, `arXiv:2612.24815`): preserves internal latent states across both external denoising timesteps $t$ (**horizontal carry**) and internal depth iterations $k$ (**vertical carry**) rather than resetting hidden states at every denoising step.
  - **Mobius Video Looping** (*Mobius: Text to Seamless Looping Video Generation via Latent Shift*, Bi et al., SIGGRAPH / Feb 2025, `arXiv:2502.20307`): training-free cyclic frame shifting across denoising steps so start/end frames occupy interior receptive fields, eliminating temporal loop seams.

| # | Object | Kind | Exact Module Path |
| :-: | :--- | :--- | :--- |
| 16 | `LoopedDiTConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 17 | `LoopedDiTBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 18 | `DualLoopStateCarry` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 19 | `LatentCycleShiftSchedule` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 16. `LoopedDiTConfig` (`synop_nn::LoopedDiTConfig`)
- **Fields:** `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `use_swiglu: bool`, `qk_norm: bool`, `mask_mode: AttentionMaskMode`, `pos_encoding: PositionEncodingKind`, `norm_eps: f32`. `standard()` constructs a Bidirectional, SwiGLU, QK-Norm configuration.

#### 17. `LoopedDiTBlock` (`synop_nn::LoopedDiTBlock`)
- **Fields:** `cfg`, `norm1_weight`, `norm2_weight`, `ada_ln_proj: Linear` (`d_cond -> 6 * d_model`), `self_attn: UniversalAttention`, `self_mod_gate: Linear`, `mlp_gate: Option<Linear>`, `mlp_up: Linear`, `mlp_down: Linear`.
- **Methods & Mathematical Invariants:**
  - `zero_init_adaln(&mut self, ctx)`: zeroes `ada_ln_proj` weight and bias for exact AdaLN-Zero identity initialization (`arXiv:2212.09748`).
  - `forward_single_loop_with_overlay`: projects `SiLU(cond_k)` into 6 chunks (`shift_msa`, `scale_msa`, `tanh(gate_msa)`, `shift_mlp`, `scale_mlp`, `tanh(gate_mlp)`), runs Layer 1 `adaln_rmsnorm`, applies **Self-Modulating Attention** ($\text{attn\_mod} = \text{attn\_raw} \odot \sigma(W_{\text{sm}} h_{\text{mod1}})$) with `gated_residual`, then runs pre-FFN `adaln_rmsnorm` + SwiGLU/GELU FFN + `gated_residual`.
  - `forward_looped` / `forward_looped_with_overlay`: runs $K = \text{cond\_per\_loop.len()}$ weight-tied iterations and optionally collects all $K$ intermediate hidden states for deep supervision (`collect_deep_supervision == true`).

#### 18. `DualLoopStateCarry` (`synop_nn::DualLoopStateCarry`)
- **Fields:** `d_model`, `norm_eps`, `cur_norm: RmsNorm`, `horiz_norm: RmsNorm`, `vert_norm: RmsNorm`, `horiz_gate_proj: Linear` (`2D -> D`), `vert_gate_proj: Linear` (`2D -> D`).
- **Methods & Mathematical Invariants:** `carry_step` / `carry_step_with_overlay` accepts 2D `[N, D]` or 3D `[B, S, D]` `h_cur` plus optional `h_prev_step_opt` (horizontal axis $t$) and `h_prev_loop_opt` (vertical axis $k$). Each active axis executes a convex sigmoid interpolation:
  $$g = \sigma\!\left(W \left[\operatorname{RMSNorm}(h_{\text{acc}});\,\operatorname{RMSNorm}(h_{\text{prev}})\right] + b\right) \in (0, 1), \qquad h_{\text{acc}} \leftarrow h_{\text{acc}} + g \odot (h_{\text{prev}} - h_{\text{acc}})$$
  Guarantees exact fixed-point preservation ($h_{\text{prev}} = h_{\text{acc}} \implies \text{output} = h_{\text{acc}}$) and strict amplitude boundedness across arbitrary $t \times k$ trajectories. Consumed by `SynOP-Serve::DiffusionAdaptiveLlm` for `loop_mdm` and `dloop_dlm`.

#### 19. `LatentCycleShiftSchedule` (`synop_nn::LatentCycleShiftSchedule`)
- **Fields:** `num_frames: usize`, `stride: usize`.
- **Methods & Exact Invertibility:**
  - `step_shift_offset(step_idx, num_frames, stride)`: overflow-safe `u128` modular product `(step_idx * stride) % num_frames`.
  - `shift_frames(ctx, video_latent, shift_offset)` / `unshift_frames(ctx, shifted, shift_offset)`: applies `roll(ctx, tensor, -k, 1)` and `roll(ctx, tensor, +k, 1)` on 4D `[B, F, S, D]` video latent tensors so `out[:, f, :, :] == x[:, (f + k) % F, :, :]` and `unshift(shift(x, k), k) == x` bit-for-bit.
  - Instance helpers: `offset_at`, `shift_at_step`, `unshift_at_step`.

---

### 5.3 Knowledge-Reasoning Decoupling: Intern-S2-Mobius (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **Paper:** *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (Shanghai AI Laboratory, Aug 2026, `arXiv:2608.14290`).
- **Core Insight:** Standard Transformers couple factual memory (per-layer FFNs) tightly with compositional reasoning (per-layer Self-Attention). Mobius-v0 / Intern-S2-Mobius separates them into **(1) ONE globally shared sparse-routed FFN memory pool**, **(2) $M$ independent Self-Attention Reasoners** that iteratively query the shared pool via hidden-state carriers, and **(3) an Indirect Backward Residual** allowing deeper stages to revisit shallow representations and vice versa. Reportedly matches a 7B dense Transformer with 62.6% of training data and achieves nearly $4\times$ end-to-end speedup at 35B scale via dynamic latent reasoning.

| # | Object | Kind | Exact Module Path |
| :-: | :--- | :--- | :--- |
| 20 | `SharedMemoryFfnPool` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 21 | `MobiusBackwardResidual` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 22 | `MobiusAttentionReasoner` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 23 | `MobiusDecoupledConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 24 | `MobiusReasoningOutput` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 25 | `MobiusDecoupledBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 20. `SharedMemoryFfnPool` (`synop_nn::SharedMemoryFfnPool`)
- **Fields:** `d_model`, `d_ff`, `num_experts`, `top_k`, `norm: RmsNorm`, `router: Linear`, `expert_bank: SwiGluExpertBank`.
- **Methods & Invariants:** `query_memory` / `query_memory_with_overlay` normalizes input `[N, D]` or `[B, S, D]`, computes softmax routing over `num_experts`, renormalizes top-`k` probabilities, dispatches grouped SwiGLU experts via Layer 1 `moe_topk_permute_fwd` -> `SwiGluExpertBank::forward_grouped_with_overlay` -> `moe_unpermute_combine_fwd`, and returns `(memory_output, selected_expert_ids)`. `expert_load_histogram` tabulates routing balance. Wrapped in `Arc<SharedMemoryFfnPool>` so all blocks and all $M$ reasoners share one physical weight slab (zero duplication, L2-pinnable).

#### 21. `MobiusBackwardResidual` (`synop_nn::MobiusBackwardResidual`)
- **Fields:** `d_model`, `capacity`, `norm_eps`, `carrier_norm: RmsNorm`, `query_proj: Linear`, `carrier_proj: Linear`, `bwd_gate_proj: Linear` (`2D -> D`), private `carriers: Vec<DenseTensor>`, `ring_cursor: usize`.
- **Methods & Mathematical Invariants:** Maintains a bounded carrier ring where slot `0` pins the shallow anchor representation when `capacity >= 2` while slots `1..capacity` rotate across deep states (`push_carrier`, `clear_carriers`, `carrier_count`, `carriers`, `step_and_fuse`). `fuse_with_carriers` computes content-addressed soft attention over stored carriers followed by gated residual injection:
  $$\alpha_i = \operatorname{softmax}_i\!\left(\frac{\langle W_q h_{\text{cur}},\,\operatorname{RMSNorm}(c_i)\rangle}{\sqrt{D}}\right), \qquad m = \sum_i \alpha_i c_i$$
  $$h_{\text{out}} = h_{\text{cur}} + \sigma\!\left(W_g [h_{\text{cur}};\, m]\right) \odot W_p(m)$$

#### 22. `MobiusAttentionReasoner` (`synop_nn::MobiusAttentionReasoner`)
- **Fields:** `norm: RmsNorm`, `self_attn: UniversalAttention`.
- **Methods:** `forward_with_overlay` executes Pre-RMSNorm GQA self-attention with residual addition $h \leftarrow h + \operatorname{Attn}(\operatorname{RMSNorm}(h))$. Each reasoner owns distinct attention parameters while querying the same shared FFN pool.

#### 23. `MobiusDecoupledConfig` (`synop_nn::MobiusDecoupledConfig`)
- **Fields:** `d_model`, `d_ff`, `n_heads`, `n_kv_heads`, `num_reasoners` ($M$), `num_memory_experts`, `memory_top_k`, `carrier_capacity`, `qk_norm`, `mask_mode`, `pos_encoding`, `norm_eps`. `standard(...)` sets `carrier_capacity = num_reasoners.max(2) + 1`.

#### 24. `MobiusReasoningOutput` (`synop_nn::MobiusReasoningOutput`)
- **Fields:** `hidden: DenseTensor`, `loop_states: Vec<DenseTensor>` (snapshots after each outer reasoning cycle), `expert_routing_history: Vec<Vec<usize>>` (per `(loop, reasoner)` expert selections), `carrier_snapshots: Vec<DenseTensor>`.

#### 25. `MobiusDecoupledBlock` (`synop_nn::MobiusDecoupledBlock`)
- **Fields:** `cfg: MobiusDecoupledConfig`, `reasoners: Vec<MobiusAttentionReasoner>`, `shared_memory: Arc<SharedMemoryFfnPool>`, `backward_residual: MobiusBackwardResidual`.
- **Constructors & Execution:** `new()` allocates a fresh shared pool; `with_shared_memory()` binds an externally shared `Arc<SharedMemoryFfnPool>` across multiple blocks. `forward_reasoning` / `forward_reasoning_with_overlay` seeds slot 0 of a local carrier bank with `x`, then runs `num_loops` cycles; inside each cycle every reasoner $r \in 0..M$ executes **(1)** self-attention reasoning -> **(2)** `shared_memory.query_memory_with_overlay` residual -> **(3)** `backward_residual.fuse_with_carriers` + carrier ring push.

---

## 6. Layer 3: Discrete Diffusion Language Models (`synop-nn::discrete_diffusion`)

### Research Grounding & Core Mathematics
- **MDLM (`arXiv:2406.07524`, Sahoo et al., NeurIPS 2024):** Derives the simplified Rao-Blackwellized continuous-time absorbing-state masked diffusion ELBO weighting masked cross-entropy by $w(t) = |\alpha'_t| / (1 - \alpha_t)$.
- **LLaDA (`arXiv:2502.09992`, Nie et al. 2025):** Linear absorbing noise $\alpha_t = 1 - t$ with ELBO weight $1/t$, uniform quotient+remainder transfer schedule `get_num_transfer_tokens`, Low-Confidence unmasking, and Semi-Autoregressive Block decoding.
- **Dream 7B (`arXiv:2508.15487`, Ye et al. 2025):** Open 7B discrete diffusion LLM leveraging top-2 probability margin (`TopKMargin`) and entropy-based unmasking schedules.
- **Block Diffusion / BD3-LM (`arXiv:2503.09573`, Arriola et al., ICLR 2025 Oral):** Partitions sequences into blocks—causal across blocks (enabling arbitrary-length generation and KV caching) and bidirectional within each block.
- **TiDAR (`arXiv:2511.08923`, Liu et al. / NVIDIA 2025):** *"Think in Diffusion, Talk in Autoregression"* — a single forward pass under `HybridPrefixBidirectional` simultaneously verifies previously drafted tokens autoregressively on the clean prefix and drafts the next block in parallel via masked diffusion, trained with a joint AR + Diffusion objective.

### Object-by-Object Breakdown (`crates/synop-nn/src/discrete_diffusion.rs`)

| # | Object | Kind | Exact Module Path |
| :-: | :--- | :--- | :--- |
| 26 | `token_distribution_entropy` | `fn` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 27 | `DiscreteNoiseSchedule` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 28 | `RemaskPolicy` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 29 | `UnmaskStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 30 | `TiDarJointLossReport` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 31 | `TiDarDualStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 32 | `DiscreteDiffusionScheduler` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |

#### 26. `token_distribution_entropy` (`synop_nn::token_distribution_entropy`)
- Computes exact Shannon entropy in nats ($H(p) = -\sum_v p_v \ln p_v$) in `f64` via `synop_math::probability::shannon_entropy` and casts to `f32`.

#### 27. `DiscreteNoiseSchedule` (`synop_nn::DiscreteNoiseSchedule`)
- **Variants:** `LinearMask { min_t }`, `CosineMask { min_t }`, `LogLinear { eps }`.
- **Methods:**
  - `mask_prob(t)`: returns $t$ (`LinearMask`), $1 - \cos^2(\frac{\pi}{2} t)$ (`CosineMask`), or $\varepsilon + (1 - \varepsilon) t$ (`LogLinear`).
  - `elbo_weight(t)`: exact continuous-time ELBO importance weight $1/t$ (`LinearMask`), $\operatorname{clamp}(\frac{\pi \sin(\frac{\pi}{2}t)\cos(\frac{\pi}{2}t)}{1 - \cos^2(\frac{\pi}{2}t)}, 0.1, 100.0)$ (`CosineMask`), or $\frac{1}{\varepsilon + (1-\varepsilon)t}$ (`LogLinear`).

#### 28. `RemaskPolicy` (`synop_nn::RemaskPolicy`)
- **Variants:**
  - `LowConfidence`: LLaDA flagship—unmasks top-$k$ highest max-probability positions.
  - `TopKMargin`: Dream/DiffusionGemma—unmasks top-$k$ largest top-2 margin $p_{(1)} - p_{(2)}$ positions.
  - `EntropyThreshold { max_entropy, min_unmask_per_step }`: adaptive parallel unmasking of all masked tokens with entropy $\le \text{max\_entropy}$ (guaranteed floor `min_unmask_per_step`).
  - `Random`: stateless `Philox4x32` uniform random unmasking.
  - `SemiArBlock { block_size }`: finishes the leftmost unfinished block of length `block_size` via `LowConfidence` before advancing block-level KV cache.

#### 29. `UnmaskStepOutcome` (`synop_nn::UnmaskStepOutcome`)
- **Fields:** `next_tokens: Vec<Vec<u32>>`, `confidences: Vec<Vec<f32>>`, `newly_unmasked_total: usize`, `remaining_masks_total: usize`.

#### 30. `TiDarJointLossReport` (`synop_nn::TiDarJointLossReport`)
- **Fields:** `total_loss`, `ar_prefix_ce`, `diffusion_block_ce`, `masked_tokens_evaluated`.

#### 31. `TiDarDualStepOutcome` (`synop_nn::TiDarDualStepOutcome`)
- **Fields:** `accepted_count: usize`, `committed_tokens: Vec<u32>` (accepted tokens + 1 guaranteed AR bonus/corrected token), `next_draft_block: Vec<u32>`, `next_draft_confidences: Vec<f32>`.

#### 32. `DiscreteDiffusionScheduler` (`synop_nn::DiscreteDiffusionScheduler`)
- **Fields & Presets:** `mask_token_id: u32`, `vocab_size: usize`, `schedule: DiscreteNoiseSchedule`, `remask_policy: RemaskPolicy`, `temperature: f32`. Presets: `llada_default`, `diffusion_gemma_default`, `tidar_default`.
- **Methods & Determinism Invariants:**
  - `get_num_transfer_tokens(n_masked, steps)`: exact LLaDA uniform quotient+remainder budget (`base + (i < rem)`).
  - `forward_corrupt_tokens` / `forward_corrupt_batch`: stateless domain-separated L0 `Philox4x32` (`RngDomain::DLM_CORRUPT`) corruption guaranteeing at least 1 masked suffix token when `t > 0` via unbiased Lemire sampling (`sample_bounded_u64`).
  - `compute_masked_diffusion_elbo_loss`: exact $\mathcal{L} = \frac{w(t)}{|\mathcal{M}_t|}\sum_{i \in \mathcal{M}_t} -\ln p_\theta(x_0^i \mid x_t)$.
  - `compute_tidar_joint_loss`: joint $\lambda_{\text{ar}} \mathcal{L}_{\text{AR}}([0..P-1]) + \lambda_{\text{diff}} w(t) \mathcal{L}_{\text{diff}}([P..S])$.
  - `reverse_unmask_step`: invokes L1 `dlm_token_confidence_fwd`, samples via `sample_gumbel_max_logits` with pre-softmax `[MASK]` suppression (`RngDomain::DLM_SAMPLE`), and applies `remask_policy`.
  - `tidar_verify_and_draft_step`: performs lossless 53-bit `Philox4x32` rejection sampling (`RngDomain::SPEC_VERIFY`) with exact Leviathan residual sampling (`sample_lossless_residual_f64`) on prefix positions $[0..P)$ and simultaneously samples the next parallel diffusion draft block from suffix positions $[P..S)$ in the same forward pass.

---

## 7. Layer 3: Speculative Drafting SPIs & NAVER DLoop (`synop-nn::speculative_draft`)

### Research Grounding & Core Mathematics
- **Speculative Decoding (`arXiv:2211.17192`, Leviathan et al., ICML 2023; `arXiv:2302.01318`, Chen et al. 2023):** Accepts draft token $x_k$ with probability $\min(1, p(x_k)/q(x_k))$ and resamples on rejection from $\operatorname{norm}(\max(0, p - q))$, guaranteeing bit-exact target distribution preservation with expected accepted tokens $E[A(L)] = 1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} \alpha_j$.
- **Multi-Token Prediction (`arXiv:2404.19737`, Gloeckle et al., ICML 2024; `arXiv:2412.19437`, DeepSeek-V3):** DeepSeek-V3 chains sequential MTP modules $h^{(k)} = \operatorname{MTP}_k(\operatorname{RMSNorm}(h^{(k-1)}), \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k})))$ sharing `embed_tokens` and `lm_head` for both training auxiliary loss and multi-token drafting.
- **DFlash (`arXiv:2602.06036`, Chen, Liang & Liu, UCSD 2026):** Replaces sequential autoregressive drafting with a lightweight 1-pass non-causal block diffusion drafter conditioned via **Target Multi-Layer KV Injection** (`drafter_forward_passes == 1`).
- **DSpark (`arXiv:2607.05147`, Cheng, Yu, Shao et al., PKU / DeepSeek-AI 2026):** Couples a compact semi-autoregressive gated-RNN drafter with a **calibrated acceptance confidence head** and a **hardware-aware scheduler** choosing optimal verification length $L^\star = \arg\max_L \frac{E[A(L)]}{T_{\text{draft}}(L) + T_{\text{ver}}(L)}$.
- **NAVER AI Lab DLoop (`arXiv:2610.07659`, Gu, Heo, Jun, Kang, Lee, Yun & Han, Oct 2026):** Eliminates redundant target verifications when draft models exhibit high acceptance by **chaining multiple consecutive unverified drafting stages** via the drafter's own final hidden state $\tilde{h}$ whenever stage confidence $c_s \ge \tau$, paired with zero-extra-parameter **loop-aware training** across unverified self-hidden rollouts (5%–41% lossless speedup across EAGLE-3, DFlash, Domino, DSpark, and MTP).

### Object-by-Object Breakdown (`crates/synop-nn/src/speculative_draft.rs`)

| # | Object | Kind | Exact Module Path |
| :-: | :--- | :--- | :--- |
| 33 | `DrafterKind` | `enum` | `crates/synop-nn/src/speculative_draft.rs` |
| 34 | `DraftContext` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 35 | `DraftProposal` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 36 | `VerificationLengthScheduler` | `trait` (dyn-safe) | `crates/synop-nn/src/speculative_draft.rs` |
| 37 | `StaticVerificationScheduler` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 38 | `HardwareAwareConfidenceScheduler` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 39 | `SpeculativeDrafter` | `trait` (dyn-safe) | `crates/synop-nn/src/speculative_draft.rs` |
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
- **Variants:** `MtpChain`, `DFlashBlockDiffusion`, `DSparkConfidence`. Mapped to L5 `SpecDraftStrategy` inside `FrontierSpeculativeBridge::strategy_descriptor`.

#### 34. `DraftContext` (`synop_nn::DraftContext`)
- **Fields:** `last_hidden: DenseTensor` (`[B, D]`), `anchor_tokens: Vec<u32>` (`[B]`), `target_layer_contexts: Vec<DenseTensor>` (`[L_sel][B, S_ctx, D]` for DFlash/EAGLE-3 multi-layer context injection).

#### 35. `DraftProposal` (`synop_nn::DraftProposal`)
- **Fields:** `kind: DrafterKind`, `draft_tokens: Vec<Vec<u32>>`, `draft_probs: Vec<Vec<f32>>`, `step_confidences: Vec<Vec<f32>>`, `drafter_forward_passes: usize`, `draft_logits: Option<DenseTensor>` (`[B, K, V]`), and `final_hidden: Option<DenseTensor>` ($\tilde{h} \in \mathbb{R}^{B \times D}$, enabling zero-parameter DLoop stage chaining).

#### 36. `VerificationLengthScheduler` (`synop_nn::VerificationLengthScheduler`)
- **Trait Methods:** `scheduler_name()`, `min_draft_len()`, `max_draft_len()`, `should_stop_drafting(step_confidences)`, `choose_verify_length(step_confidences)`. Compile-time object-safety verified via `const _: Option<&dyn VerificationLengthScheduler> = None`.

#### 37. `StaticVerificationScheduler` (`synop_nn::StaticVerificationScheduler`)
- **Fields & Behavior:** Fixed `draft_len: usize`; stops drafting at `draft_len.max(1)` and verifies `step_confidences.len().min(draft_len).max(1)`.

#### 38. `HardwareAwareConfidenceScheduler` (`synop_nn::HardwareAwareConfidenceScheduler`)
- **Fields (Default):** `min_len = 1`, `max_len = 16`, `target_base_latency = 1.0`, `target_per_token_latency = 0.04`, `draft_per_token_latency = 0.06`, `survival_stop_threshold = 0.25`.
- **Mathematical Invariant:** Halts drafting once cumulative survival $\prod_j c_j < \tau_{\text{stop}}$ (`should_stop_drafting`), and picks exact throughput-maximizing verify length:
  $$L^\star = \arg\max_{L \in [L_{\min}, L_{\max}]} \frac{1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} c_j}{t_0 + (t_{\text{ver}} + t_{\text{draft}}) L}$$

#### 39. `SpeculativeDrafter` (`synop_nn::SpeculativeDrafter`)
- **Trait Methods:** `drafter_name()`, `drafter_kind()`, `vocab_size()`, `d_model()`, `max_draft_tokens()`, `propose_draft(ctx, draft_ctx, scheduler, prefix, overlay) -> ComputeResult<DraftProposal>`. Object-safety enforced at compile time.

#### 40. `MtpDepthHead` (`synop_nn::MtpDepthHead`)
- **Fields & Forward:** `norm_hidden: RmsNorm`, `norm_embed: RmsNorm`, `fuse_proj: Linear` (`2D -> D`), `refine_proj: Linear` (`D -> D`). `step()` computes `cat = concat_last_dim_2d_fwd(RMSNorm(h_prev), RMSNorm(tok_emb))`, `fused = fuse_proj(cat)`, returning `fused + refine_proj(SiLU(fused))`.

#### 41. `MtpModuleChain` (`synop_nn::MtpModuleChain`)
- **Fields:** `d_model`, `vocab_size`, `depth`, `loss_weight`, `shared_embed: Embedding`, `shared_lm_head: Linear`, `heads: Vec<MtpDepthHead>`.
- **Methods:** `compute_mtp_training_loss` evaluates DeepSeek-V3 auxiliary cross-entropy across all `depth` prediction horizons (weighted by `loss_weight`), returning `(weighted_mean_ce, per_depth_ce)`. Implements `SpeculativeDrafter` with GPU `dlm_token_confidence_fwd` argmax decoding, early stopping via `scheduler`, and `final_hidden = Some(h_cur)`.

#### 42. `DFlashBlockDiffusionDrafter` (`synop_nn::DFlashBlockDiffusionDrafter`)
- **Fields:** `d_model`, `vocab_size`, `block_len`, `num_injected_layers`, `mask_slot_emb: DenseTensor` (`[block_len, D]`), `kv_inject_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `ffn_up`, `ffn_down`, `lm_head`, `norm`.
- **Execution Invariant:** Averages up to `num_injected_layers` tensors from `draft_ctx.target_layer_contexts` through `kv_inject_proj`, constructs parallel masked queries `anchor_hidden[:, None, :] + mask_slot_emb[:K, :]`, and executes **one single** Layer 1 `block_diffusion_attn_fwd(..., BlockDiffMaskTag::Bidirectional, ...)` pass over concatenated `[k_tgt; k_blk]` / `[v_tgt; v_blk]` (`drafter_forward_passes == 1`), truncates via `scheduler.choose_verify_length`, and exports `final_hidden` from the last kept slot.

#### 43. `DSparkConfidenceDrafter` (`synop_nn::DSparkConfidenceDrafter`)
- **Fields:** `d_model`, `low_rank`, `vocab_size`, `max_steps`, `embed`, `init_proj`, `emb_down`, `gate_proj`, `cand_proj`, `out_up`, `lm_head`, `confidence_head` (`low_rank -> 1`), `confidence_bias` (default `0.5`, builder `with_confidence_bias`).
- **Recurrence:** Maintains compact low-rank state $s_k \in \mathbb{R}^r$ via $g_k = \sigma(W_g[s_{k-1}; e_k])$, $\tilde{s}_k = \operatorname{SiLU}(W_u[s_{k-1}; e_k])$, $s_k = (1 - g_k)s_{k-1} + g_k \tilde{s}_k$; predicts calibrated confidence $c_k = \sigma(w_c^\top s_k + b_c)$ and next token via `out_up -> lm_head`; checks `scheduler.should_stop_drafting` at every step; exports `final_hidden = last_h_up`.

#### 44. `DLoopConfidenceMetric` (`synop_nn::DLoopConfidenceMetric`)
- **Variants:**
  - `SumLogProb` *(default)*: $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$.
  - `MeanLogProb`: $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$.
  - `ProductProb`: $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$.

#### 45. `dloop_stage_confidence` (`synop_nn::dloop_stage_confidence`)
- Evaluates `DLoopConfidenceMetric` in `f64` precision for numerical stability, rejecting empty slices, NaN/Inf, or negative probabilities.

#### 46. `DLoopConfig` (`synop_nn::DLoopConfig`)
- **Fields (Default):** `max_draft_loops = 4`, `max_total_draft_tokens = 32`, `confidence_threshold = -0.5` ($\iff \prod q_i \ge e^{-0.5} \approx 0.6065$ under `SumLogProb`), `metric = SumLogProb`, `loop_aware_stage_weights: Vec<f32>`. Methods: `validate()`, `effective_stage_weights(num_stages)`.

#### 47. `DLoopStageRecord` (`synop_nn::DLoopStageRecord`)
- **Fields:** `stage_index`, `tokens_proposed`, `confidence_score` (synchronized batch minimum), `continued_loop: bool`.

#### 48. `DLoopLoopedProposal` (`synop_nn::DLoopLoopedProposal`)
- **Fields:** `proposal: DraftProposal`, `stages: Vec<DLoopStageRecord>`, `stages_executed: usize`, `saved_target_verifies: usize` (`stages_executed.saturating_sub(1)`), `stopped_by_confidence_gate: bool`.

#### 49. `DLoopLoopAwareLossReport` (`synop_nn::DLoopLoopAwareLossReport`)
- **Fields:** `per_stage_ce_loss: Vec<f32>`, `weighted_total_loss: f32`, `per_stage_mean_confidence: Vec<f32>`, `stages_trained: usize`.

#### 50. `compute_dloop_loop_aware_loss` (`synop_nn::compute_dloop_loop_aware_loss`)
- Computes `f64`-accumulated log-softmax cross-entropy across unverified multi-stage rollout logits `[B, K_s, V]` or `[N_s, V]` and ground-truth `stage_targets`:
  $$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$
  with strict validation against empty inputs, vocab out-of-range targets, non-finite logits, or zero total weight.

#### 51. `DLoopSpeculativeDrafter<D: SpeculativeDrafter>` (`synop_nn::DLoopSpeculativeDrafter`)
- **Fields:** `pub inner: D`, `pub config: DLoopConfig` (zero additional trainable weights).
- **Methods:**
  - `new(inner, config)`: validates config and wraps any `SpeculativeDrafter`.
  - `propose_looped_draft`: chains up to `max_draft_loops` stages bounded by `max_total_draft_tokens`, gates continuation on batch-minimum `dloop_stage_confidence >= confidence_threshold`, and feeds `stage_prop.final_hidden` ($\tilde{h}$) plus the last drafted tokens into the next stage while preserving verified `target_layer_contexts` with zero target-model calls.
  - `run_loop_aware_training_rollout`: unconditionally executes `num_stages` chained unverified stages (exposing the drafter to self-generated $\tilde{h}$) and evaluates `compute_dloop_loop_aware_loss`.
  - Implements `SpeculativeDrafter`, making `DLoopSpeculativeDrafter<D>` drop-in compatible with Layer 5 `FrontierSpeculativeBridge`.

*(Note on Medusa and EAGLE/EAGLE-2/EAGLE-3: At Layer 3, `speculative_draft.rs` implements the `MTP`, `DFlash`, `DSpark`, and `DLoop` drafter modules, whereas Medusa multi-head tree drafting and EAGLE / EAGLE-2 / EAGLE-3 dynamic draft trees are first-class strategy descriptors and tree-verification contracts at Layer 5 in `synop-serve::exec::spec_and_lora` — documented in Section 8.3.)*

---

## 8. Layer 5: Looped Serving Acceleration, Recurrent KV Allocation & Speculative Bridge (`synop-serve`)

### 8.1 Hardware-Aware Looped Acceleration Engine (`crates/synop-serve/src/exec/cross_loop.rs`)

- **Papers:**
  - **Continuous Depth Batching (CDB)** (*Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching*, Schwethelm, Rueckert & Kaissis, Aug 2026, `arXiv:2608.09444`): loop-step scheduling granularity eliminates batch bubbles caused by heterogeneous ACT early exits.
  - **Parallel Loop Transformer (PLT)** (Wu et al. / ByteDance Seed, Oct 2025, `arXiv:2510.24824`): Cross-Loop Parallelism merges heterogeneous loop stages into one shared-weight pass.
  - **WaveFront Decoding (WFD)** (Ha & Kim, Sep 2026, `arXiv:2609.23033`) & **LoopFold** (Song, Zeng, Hao et al., Oct 2026, `arXiv:2610.35556`): diagonal wavefront folding schedules pairs $(t, k)$ along anti-diagonals $t + k = d$, collapsing sequential HBM weight passes from $T \cdot K$ to $T + K - 1$ while preserving strict causal token and loop dependencies.
  - **LoopCache** (*LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers*, Fu, Huang, Qiu et al., Nov 2026, `arXiv:2611.24301`): cyclic KV slot alignment co-executes pending `Draft` and `Verify` tokens sharing a recurrent KV cycle slot in one HBM pass, avoiding $R\times$ KV traffic blow-up.
  - **CUDA L2 Persistence Spec**: informs hardware L2 residency sizing and persisting set-aside headroom ($\min(\text{max\_persisting}, 0.9 \cdot \text{L2})$).

| # | Object | Kind | Exact Module Path |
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
- **Fields:** `name`, `l2_bytes`, `max_persisting_l2_bytes`, `max_window_bytes`, `hbm_bandwidth_gbps`, `l2_bandwidth_gbps`.
- **Presets & Methods:** Built-in `const fn` profiles: `h100_sxm()` (50 MiB L2 / 38 MiB persisting / 3,350 GB/s HBM / 12 TB/s L2), `rtx_4090()` (72 / 54 MiB), `rtx_5090()` (96 / 72 MiB), `rtx_a6000_ada()` (96 / 72 MiB), `blackwell_b200()` (126 / 96 MiB / 8 TB/s HBM / 24 TB/s L2). Also supports `custom(...)`, `from_hal_capabilities(&L2CacheCapabilities, ...)`, `validate()`, and `safe_persisting_l2_budget() = min(max_persisting_l2_bytes, 90% * l2_bytes)`.

#### 53. `LoopedWorkingSetSpec`
- **Fields:** `core_layers`, `dense_params_per_core_layer`, `active_experts_per_loop`, `params_per_expert`, `bits_per_weight`, `supports_micro_loop`, `max_loops`.
- **Methods:** `validate()`, overflow-safe `total_active_params() -> ServeResult<u128>`, `total_working_set_bytes()`, and amortized `single_layer_bytes()`.

#### 54. `LoopedExecutionStrategy`
- **Variants:**
  - `L2PinnedWholeBlock { working_set_bytes, pin_window_bytes, hit_ratio }`: entire quantized core fits in safe persisting L2 budget.
  - `L2PinnedMicroLoop { chunk_layers, chunk_bytes, pin_window_bytes, hit_ratio }`: 1–2 layer micro-loop chunks pin in L2 (`MAX_MICRO_LOOP_CHUNK_LAYERS = 2`).
  - `HbmBoundCrossLoopAndSelfSpec { working_set_bytes, l2_overflow_ratio, recommended_draft_loops, recommended_verify_tokens }`: HBM-bound fallback recommending `draft_loops = 1` and verify width `4` / `6` / `8` scaled by `l2_overflow_ratio`.

#### 55. `LoopedL2Plan`
- **Fields:** `strategy`, `total_core_working_set_bytes`, `single_layer_bytes`, `l2_fit_ratio`, `estimated_l2_hit_fraction`, `persisting_l2_request_bytes`.
- **Cross-Layer Bridge (`try_pin_buffer`):** Probes live `ctx.device().l2_cache_capabilities()`, applies `set_persisting_l2_cache_size`, builds `L2AccessPolicyWindow::persisting`, and returns `Option<StreamL2PinGuard<'a>>` (gracefully `None` on CPU or HBM-bound plans).

#### 56. `LoopedL2ResidencyPlanner`
- **Method:** `plan(hw, ws) -> ServeResult<LoopedL2Plan>` deterministically resolves the 3-tier strategy hierarchy above and computes `estimated_l2_hit_fraction = ((K - 1) / K) * hit_ratio`.

#### 57. `HaltDecision`
- **Variants:** `Continue`, `HaltedByAct`, `HaltedByBudget`, `SkippedByEngram`.

#### 58. `CrossLoopTokenSlot`
- **Fields:** `slot_id`, `seq_id`, `token_pos`, `current_loop`, `min_loops`, `target_loops`, `cum_halt_prob`, `halted`, `engram_bypassed`.

#### 59. `CrossLoopWave`
- **Fields:** `active_slots`, `seq_ids`, `loop_indices`, `target_loops`, `distinct_loop_stages`, `hbm_weight_reads_without_cross_loop` (`= distinct_loop_stages`), `hbm_weight_reads_with_cross_loop` (`= 1`), `weight_reuse_factor`.

#### 60. `CrossLoopCompactionReport`
- **Fields:** `active_before`, `halted_by_act`, `halted_by_budget`, `skipped_by_engram`, `active_after`, `mean_effective_loops`, `hbm_read_reduction_fraction`.

#### 61. `CrossLoopSchedulerStats`
- **Fields:** Cumulative counters for `total_enqueued`, `active_slots`, `completed_slots`, `waves_executed`, `total_naive_hbm_weight_reads`, `total_actual_hbm_weight_reads`, `cumulative_weight_reuse_factor`, halt breakdown totals, `mean_effective_loops`, and `token_loop_reduction_fraction`.

#### 62. `DynamicHaltingCompactor`
- **Fields & Methods:** `halting_threshold`, `engram_skip_threshold` (both validated in `(0, 1]`). `should_engram_bypass(engram_confidence)` flags high-confidence Engram N-gram lookup hits (`>= engram_skip_threshold`) to bypass deep loops (`target_loops = min_loops`). `evaluate_slot_step(slot, step_halt_prob)` increments `current_loop`, accumulates `cum_halt_prob`, and returns the exact `HaltDecision`. `compact_active_slot_ids(slots)` returns contiguous surviving slot IDs.

#### 63. `CrossLoopBatchScheduler`
- **Methods:** `new(halting_threshold, engram_skip_threshold)`, `enqueue_token`, `enqueue_token_at_loop` (supports staggered mid-loop admission), `next_cross_loop_wave`, `step_wave_and_compact` (validates no duplicate/halted slots, steps all slots, records naive vs unified HBM weight reads), `take_completed_slots`, `active_slots`, `telemetry_summary`.

#### 64. `PendingDepthToken`
- **Fields:** `seq_id`, `token_pos`, `min_loops`, `target_loops`, `engram_confidence: Option<f32>`.

#### 65. `CdbStepReport`
- **Fields:** `wave: CrossLoopWave`, `compaction: CrossLoopCompactionReport`, `newly_completed`, `refilled_slot_ids`, `active_after_refill`, `waiting_remaining`, `step_slot_utilization`, `cumulative_slot_utilization_ratio`, `refills_performed_total`, `bubbles_avoided_total`.

#### 66. `CdbStats`
- **Fields:** `max_active_slots`, `total_loop_steps`, `active_slots`, `waiting_tokens`, `completed_tokens`, `slot_utilization_ratio`, `refills_performed`, `bubbles_avoided`, `total_naive_hbm_reads`, `total_actual_hbm_reads`, `cumulative_weight_reuse_factor`.

#### 67. `ContinuousDepthBatcher`
- **Core Mechanism (`arXiv:2608.09444`):** Maintains fixed-width active slots (`max_active_slots`) and a FIFO `waiting_queue`. `submit_token` admits immediately if capacity exists (`Ok(true)`) or queues (`Ok(false)`). `step_cdb_wave(step_halt_probs)` advances one shared-weight GEMM wave, compacts out halted tokens, and **immediately backfills vacated slots from `waiting_queue` at `current_loop = 0`** so surviving tokens at `loop + 1` co-execute with freshly admitted tokens in the next wave with zero iteration-level bubbles. Also exposes `peek_next_wave`, `is_idle`, `active_slots`, and `stats`.

#### 68. `LoopFoldEntry`
- **Fields:** `token_idx: usize`, `loop_idx: usize` — atomic `(t, k)` execution cell inside a diagonal wavefront.

#### 69. `LoopFoldWave`
- **Fields:** `wave_step: usize`, `pairs: Vec<LoopFoldEntry>` — mutually independent `(t, k)` pairs executed in one shared-weight GEMM pass.

#### 70. `LoopFoldSchedule`
- **Fields & Invariant Verification:** `total_tokens`, `num_loops`, `naive_sequential_stages` ($T \cdot K$), `folded_stages`, `stage_reduction_factor`, `waves`. `verify_causal_ordering()` formally proves every `(t, k)` appears exactly once and satisfies both token causality $\text{wave}(t-1, k) < \text{wave}(t, k)$ and loop causality $\text{wave}(t, k-1) < \text{wave}(t, k)$.

#### 71. `LoopFoldPlanner`
- **Method:** `plan(num_tokens, num_loops, max_fold_width) -> ServeResult<LoopFoldSchedule>` partitions cells along anti-diagonals $t + k = d \in [0, T + K - 2]$ (chunked if `max_fold_width` is set), reducing sequential weight passes from $T \cdot K$ to $T + K - 1$ even at batch size 1. Executed live in `Dory2Llm::forward_loop_folded_prefill`.

#### 72. `LoopCacheTokenRole`
- **Variants:** `Draft { seq_id, token_pos, loop_idx }` and `Verify { seq_id, token_pos, loop_idx }`, with `const fn` accessors (`seq_id`, `token_pos`, `loop_idx`, `is_draft`, `is_verify`).

#### 73. `LoopCacheAlignedBatch`
- **Fields:** `cycle_slot`, `draft_items`, `verify_items`, `total_tokens`, `shared_hbm_reads` (`= 1`), `saved_passes` (distinct `(role, loop_idx)` passes merged minus 1).

#### 74. `LoopCacheCycleBatcher`
- **Core Mechanism (`arXiv:2611.24301`):** Constructed via `new(cycle_period)` or `from_recurrent_kv_mode(mode, max_loops)` (`cycle_period = 1` for `LastLoop`, `K` for `PerLoop`). `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period`. `push` / `push_all` queue pending `Draft` and `Verify` tokens; `build_aligned_batches` and `drain_aligned_batches` deterministically group them by `cycle_slot` (via `BTreeMap`) into co-executed `LoopCacheAlignedBatch` waves sharing a single HBM weight and KV-cycle read.

#### 75. `LoopedRooflineInput`
- **Fields:** `hw: GpuL2HardwareProfile`, `ws: LoopedWorkingSetSpec`, `batch_size`, `mean_effective_loops`, `self_spec_draft_loops`, `self_spec_verify_len`, `self_spec_expected_accepted`, `latent_cot_token_reduction` ($\in [0, 1)$, e.g. `0.44` for Dory 2.0's 44% shorter CoT).

#### 76. `LoopedRooflineReport`
- **Fields:** `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps`, `time_to_solution_speedup`, `l2_plan: LoopedL2Plan`.

#### 77. `LoopedTpsRooflineEstimator`
- **Method:** `estimate(&LoopedRooflineInput) -> ServeResult<LoopedRooflineReport>`. Models cold loop 1 HBM fetch plus repeat loops $2 \dots K$ split by L2 `hit_ratio`, self-speculative draft+verify amortization ($1 + E[A]$ tokens per cycle), cross-loop batch amortization (`batch_size`), HBM + L2 bandwidth time $t_{\text{tok}} = \frac{B_{\text{HBM}}}{\text{BW}_{\text{HBM}}} + \frac{B_{\text{L2}}}{\text{BW}_{\text{L2}}}$, and latent CoT compression ($\text{TTS Speedup} = \frac{\text{Decode TPS Speedup}}{1 - r_{\text{CoT}}}$).

---

### 8.2 Recurrent KV Allocation & Atomic Rollback (`crates/synop-serve/src/{exec/composable_kv, core/kv}/`)

| # | Object | Kind | Exact Module Path |
| :-: | :--- | :--- | :--- |
| 78 | `RecurrentKvCacheMode` | `enum` | `crates/synop-serve/src/exec/composable_kv/spec.rs` |
| 79 | `ComposableKvCache::rewind_layer_sequence` | `fn` | `crates/synop-serve/src/exec/composable_kv/cache.rs` |
| 80 | `KvRewindReceipt` | `struct` (32B POD) | `crates/synop-serve/src/core/kv/types.rs` |
| 81 | `KvCacheManager::rewind_sequence_pages` | `fn` | `crates/synop-serve/src/core/kv/manager.rs` |

#### 78. `RecurrentKvCacheMode` (`synop_serve::RecurrentKvCacheMode`)
- **Variants:**
  - `PerLoop` *(default)*: allocates independent KV slots per recurrent loop (`effective_loop_slots(K) = K.max(1)` — $O(K)$ VRAM).
  - `LastLoop`: Dory 2.0 flat KV policy—shares one KV slot per recurrent attention layer across all $K$ passes (`effective_loop_slots(K) = 1` — $O(1)$ VRAM).
- **Methods:** `from_str_name`, `as_str`, `effective_loop_slots`. Directly parameterizes `LoopCacheCycleBatcher::from_recurrent_kv_mode` and `Dory2Llm`.

#### 79. `ComposableKvCache::rewind_layer_sequence`
- **Signature:** `rewind_layer_sequence(&mut self, ctx, seq_id, layer_idx, new_len) -> ServeResult<()>`.
- **Invariant:** Rewinds **only** `layer_idx` to `new_len` across Paged, Linear/Flash, AttentionSink, and DuoAttention layouts without touching other layers or `seen_len`, freeing reclaimed paged blocks cleanly back to `paged_pools[layer_idx].free_blocks`. Enables `LastLoop` intermediate-iteration overwrites in `Dory2Llm`.

#### 80. `KvRewindReceipt` (`synop_serve::KvRewindReceipt`)
- **Layout:** Exact 32-byte `#[repr(C)]` POD (`seq_id_raw`, `reclaimed_bytes`, `previous_token_len`, `committed_token_len`, `reclaimed_immediately_pages`, `deferred_pinned_pages`). Reports immediate vs DMA-pinned deferred page reclamation on speculative rejection.

#### 81. `KvCacheManager::rewind_sequence_pages`
- **Signature:** `rewind_sequence_pages(&self, seq_id: SeqId, target_token_len: u32) -> ServeResult<KvRewindReceipt>`.
- **Invariant:** Atomically truncates rejected speculative token pages while honoring active `PageLeaseGuard` DMA pins via `KvBlockTable::truncate_to_tokens`.

---

### 8.3 Speculative Serving Coordinator, Medusa/EAGLE Strategies & L3-to-L5 Bridge (`crates/synop-serve/src/{exec/spec_and_lora.rs, speculative_bridge.rs}`)

- **Papers:** Speculative Decoding (`arXiv:2211.17192`, `arXiv:2302.01318`), Medusa (`arXiv:2401.10774`), EAGLE (`arXiv:2401.15077`), EAGLE-2 (`arXiv:2406.16858`), EAGLE-3 (`arXiv:2503.01840`), MTP (`arXiv:2404.19737`, `arXiv:2412.19437`), DFlash (`arXiv:2602.06036`), DSpark (`arXiv:2607.05147`), TiDAR (`arXiv:2511.08923`), Dory 2.0 `SelfLoopDraft`, and NAVER DLoop (`arXiv:2610.07659`).

| # | Object | Kind | Exact Module Path |
| :-: | :--- | :--- | :--- |
| 82 | `SpecDraftStrategy` | `enum` (10 variants) | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 83 | `SpecTreeCandidate` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 84 | `SpecVerifyOutcome` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 85 | `SpeculativeDecodeCoordinator` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 86 | `FrontierSpeculativeBridge` | `struct` | `crates/synop-serve/src/speculative_bridge.rs` |

#### 82. `SpecDraftStrategy` (`synop_serve::SpecDraftStrategy`)
- **All 10 Validated Variants:**
  1. `DraftModel { draft_role, max_draft_tokens }` — Leviathan/Chen auxiliary draft model.
  2. `MedusaHeads { num_heads, top_k_per_head, max_tree_nodes }` — Medusa (`arXiv:2401.10774`) multi-head tree attention.
  3. `EagleTree { draft_role, tree_depth, top_k_branch, max_tree_nodes }` — EAGLE / EAGLE-2 / EAGLE-3 (`arXiv:2401.15077`, `2406.16858`, `2503.01840`) feature-level & dynamic draft trees.
  4. `PromptNgram { min_ngram, max_ngram, max_draft_tokens }` — prompt lookup n-gram speculation.
  5. `MtpChain { depth }` — DeepSeek-V3 / Gloeckle MTP chain.
  6. `DFlashBlockDiffusion { block_len, injected_layers }` — DFlash 1-pass non-causal block diffusion.
  7. `DSparkConfidence { min_draft_tokens, max_draft_tokens }` — DSpark calibrated confidence scheduling.
  8. `TiDarSelfDraft { draft_block_len }` — TiDAR 1-pass dual AR-verify + diffusion-draft.
  9. `SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }` — single-checkpoint looped self-speculation (`1 <= draft_loops < target_loops`).
  10. `DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }` — NAVER DLoop confidence-gated looping (`-500` millinats $= -0.5$ nats `SumLogProb`).
- **Methods:** `validate()`, `max_candidate_nodes()`.

#### 83. `SpecTreeCandidate` (`synop_serve::SpecTreeCandidate`)
- **Fields:** `req_id`, `seq_id`, `token_ids`, `parent_indices: Vec<i16>` (arbitrary tree topology for Medusa/EAGLE-2 or linear chain `-1, 0, 1, ...`), `depths: Vec<u8>`, `draft_probs`, `kv_len_before_draft`, `state_snapshot: Option<StateSnapshotToken>` (for atomic SSM/GDP CoW rollback). Methods: `validate()`, `is_linear_chain()`.

#### 84. `SpecVerifyOutcome` (`synop_serve::SpecVerifyOutcome`)
- **Fields & Methods:** `req_id`, `seq_id`, `accepted_tokens`, `bonus_token`, `proposed_count`, `accepted_count`, `rejected_count`, `new_logical_kv_len`, `kv_rewind_receipt: KvRewindReceipt`, `state_rolled_back: bool`; helpers `total_committed_tokens()` and `acceptance_ratio()`.

#### 85. `SpeculativeDecodeCoordinator` (`synop_serve::SpeculativeDecodeCoordinator`)
- **Fields:** `strategy`, `target_role`, `model: Arc<dyn ModelExecutor>`, `kv_manager: Arc<KvCacheManager>`, `state_pool: Option<Arc<PagedStatePool>>`, `sampler: Arc<StatelessTokenSampler>`, `telemetry`, `max_batch_candidates`.
- **Methods:** `propose_draft_chain` executes real draft role forwards (with optional LoRA `AdapterId`); `verify_and_commit_candidate` executes one batched target forward `[k+1, vocab]`, performs lossless L0 `Philox4x32` rejection sampling (`verify_speculative_draft_batch`), atomically rewinds KV pages via `kv_manager.rewind_sequence_pages`, and rolls back `PagedStatePool` CoW recurrent snapshots whenever `rejected_count > 0`.

#### 86. `FrontierSpeculativeBridge` (`synop_serve::FrontierSpeculativeBridge`)
- **Fields:** `pub drafter: Arc<dyn SpeculativeDrafter>`, `pub scheduler: Arc<dyn VerificationLengthScheduler>`.
- **Methods:** `strategy_descriptor()` maps L3 `DrafterKind` to L5 `SpecDraftStrategy`; `draft_candidates` / `draft_candidates_with_overlay` executes the L3 drafter (including `DLoopSpeculativeDrafter<D>`) with live `ParamOverlay` LoRA weights, truncates to `scheduler.choose_verify_length`, validates every `SpecTreeCandidate`, and returns `(candidates, proposal, verify_len)`.

---

## 9. Layer 6: Elastic Depth Distillation (`synop-framework::distill`)

### Research Grounding & Core Mathematics
- **Knowledge Distillation (`arXiv:1503.02531`, Hinton, Vinyals & Dean 2015):** Temperature-scaled soft-target distillation with $T^2$ loss scaling preserves logit-gradient magnitude ($\partial (T^2 D) / \partial z_S = T \cdot \partial D / \partial u_S$).
- **NVIDIA Dory 2.0 Depth Distillation (`https://research.nvidia.com/labs/nemotron/dory2.0/`):** Trains deeper loops to supervise shallower loops on a single weight-tied checkpoint, lifting 1-loop baseline accuracy (38.5 -> 43.3) and tightening shallow-vs-deep distribution alignment for self-speculative decoding (`loop_draft`).
- **Exact Speculative Acceptance Identity (`arXiv:2211.17192`):** The theoretical 1-token self-speculative acceptance probability of a shallower loop student $p_S^{(1)}$ verified by a deeper loop teacher $p_T^{(1)}$ equals total variation overlap:
  $$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

### Object-by-Object Breakdown (`crates/synop-framework/src/distill/`)

| # | Object | Kind | Exact Module Path |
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
- **Variants:** `ForwardKl` (mode-covering $\mathrm{KL}(p_T \| p_S)$), `ReverseKl` (mode-seeking $\mathrm{KL}(p_S \| p_T)$), `GeneralizedJsd { beta }` ($\beta \in (0, 1)$, symmetric JSD at $\beta = 0.5$), `SkewKl { alpha }` ($\alpha \in [0, 1)$, $\mathrm{KL}(p_S \| \alpha p_S + (1-\alpha)p_T)$).

#### 88. `DepthDistillationMode` (`synop_framework::distill::DepthDistillationMode`)
- **Variants:** `Ladder` *(default)* pairs $(k, k + 1)$ for $k \in 1..K_{\max}$; `TopTeacher` pairs $(k, K_{\max})$ for all shallower depths.

#### 89. `DepthDistillationConfig` (`synop_framework::distill::DepthDistillationConfig`)
- **Fields (Default):** `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = ForwardKl`, `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`. Fluent builders (`with_max_loops`, `with_temperature`, `with_mode`, `with_divergence`, `with_kl_weight`, `with_ce_weight`, `with_anchor_kl_weight`) and strict `validate()` checking `max_loops >= 2`, `temperature > 0`, non-negative weights, and divergence domain bounds.

#### 90. `DepthDistillationStepOutput` (`synop_framework::distill::DepthDistillationStepOutput`)
- **Fields:** `student_depth`, `teacher_depth`, `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `teacher_student_top1_match: bool`, `self_spec_accept_prob: f64`, `d_student_logits: Vec<f64>`.

#### 91. `DepthDistillationBatchReport` (`synop_framework::distill::DepthDistillationBatchReport`)
- **Fields:** `step`, `pair_outputs` (`len == max_loops - 1`), `anchor_kl_loss`, `anchor_ce_loss`, `mean_pair_loss`, `total_loss`, `per_depth_grads: Vec<Vec<f64>>` (`[max_loops][vocab_size]`, with stop-gradient on teacher depths and anchor+CE gradient at depth `max_loops`), `mean_self_spec_accept_prob`, `top1_match_rate`, `metrics: MetricMap`.

#### 92. `depth_ladder_schedule` (`synop_framework::distill::depth_ladder_schedule`)
- Pure schedule generator returning `[(1, 2), ..., (K-1, K)]` for `Ladder` or `[(1, K), ..., (K-1, K)]` for `TopTeacher` (`K >= 2`).

#### 93. `depth_distillation_step` (`synop_framework::distill::depth_distillation_step`)
- Evaluates exact `f64` objective:
  $$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 D\!\left(p_T^{(T)}, p_S^{(T)}\right) + w_{\text{ce}}\left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  together with exact closed-form analytical gradients `d_student_logits` for all 4 `OpdDivergenceKind` families and exact `self_spec_accept_prob`.

#### 94. `DepthDistillationTrainer` (`synop_framework::distill::DepthDistillationTrainer`)
- **Stateful Non-RL Trainer (`distill::` module, isolated from `rl::`):** Tracks `total_steps`, running `per_depth_mean_kl()`, `per_depth_mean_accept_prob()`, `last_total_loss()`, and lifecycle callbacks (`with_callback`, emitting `TrainEvent::StepEnd`). `step_multi_depth` takes `&[&[f64]]` depth logits across `1..=max_loops`, optional `anchor_top_logits`, and optional `target_token`, applying stop-gradient semantics on teachers and anchoring the deepest loop against policy drift.

---

## 10. External `SynOP-Serve` Model Engines (`INV-5` Isolation)

Model-specific checkpoints, HuggingFace config parsers, and concrete serving graphs live exclusively outside `SynOP/crates/` in `SynOP-Serve/src/models/`, consuming Layers 0–5 strictly through public model-agnostic contracts.

### 10.1 NVIDIA Nemotron Dory 2.0 (`SynOP-Serve/src/models/dory2.rs`)

- **Reference:** NVIDIA Nemotron Labs Dory 2.0 (`https://research.nvidia.com/labs/nemotron/dory2.0/`) + DeltaProduct (`arXiv:2502.10297`) + LoopFold (`arXiv:2610.35556`).
- **Official 4B Layout:** 52 flat layers = **14 input** + **24 shared recurrent** ($k \in 1..4$) + **14 output** (`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`, `max_position_embeddings = 262,144`, GQA `Hq = 24 / Hkv = 8 / D = 128` NoPE default, GDP `Hk = 8 / Hv = 96 / Dk = 64 / Dv = 32 / conv_k = 4 / n_h = 3 / allow_neg_eigval = true`).

| # | Object | Kind | Exact File Path |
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

- **95. `Dory2LayerKind`**: Standalone residual block discriminator: `LinearAttention` (`"linear_attention"`, `'G'`), `FullAttention` (`"full_attention"`, `'*'`), `Mlp` (`"mlp"`, `'-'`).
- **96. `Dory2Config`**: Full geometry, GDP, GQA, `cond_dim`, and `recurrent_kv_cache_mode` spec; constructors `dory2_4b_official`, `tiny_preset`, `from_universal`, plus `gdp_{q,k,v,z,conv}_dim()` and `validate()`.
- **97. `Dory2LoopConditioner`**: Sinusoidal `(progress = (k+1)/K, budget = K/K_max)` 2-layer SiLU MLP (`fc1`, `fc2`) emitting `c_i: [1, cond_dim]`. `new_zero_grafted` sets `fc2 = 0` so `c_i = 0` reduces AdaLN identically to plain RMSNorm at graft initialization.
- **98. `Dory2AdaLn`**: Maps `c_i` -> `(scale, shift)` (`mod_proj`) and invokes L1 `synop_compute::adaln_rmsnorm`. Exposes both `forward` and `forward_batched` (per-row conditioning across folded diagonal wavefronts).
- **99. `Dory2LoopSeam`**: Active for `loop_idx >= 1`; normalizes prelude state `e_init` via `input_adaln` and blends with `h` using sigmoid gate $g = \sigma(W_s h + W_c c_i + b_c)$ (`forward` and `forward_batched`).
- **100. `Dory2StateUpdate`**: Loop-exit seam invoking L1 `synop_compute::adaptive_delta_state_update(h_prev, h_proposal, gate_proj(x_input), base_alpha_raw)`.
- **101. `Dory2GatedDeltaProductLayer`**: Projects Q/K/V/Z/A/B, runs L1 `causal_conv1d_silu`, executes L1 `gated_deltaproduct_recurrence` (in-place `[B, H_v, D_k, D_v]` state), applies L1 `rmsnorm_gated`, and projects `out_proj`. Supports quantized `LinearWeight`.
- **102. `Dory2FullAttentionLayer`**: NoPE/RoPE GQA projections (`project_qkv`) executing 100% through L5 `ComposableKvCache` (Trifecta layouts + codecs).
- **103. `Dory2Relu2MlpLayer`**: Standalone Squared-ReLU MLP: `down_proj(relu(up_proj(x))^2)`.
- **104. `Dory2Llm`**: Complete `LlmModel` implementation wiring `Dory2SlotLayout` (`PerLoop` $O(K)$ vs `LastLoop` $O(1)$ with `rewind_layer_sequence` + pre-step GDP snapshot restore), `set_recurrent_kv_cache_mode_direct`, `working_set_spec`, `plan_l2_residency`, `try_pin_core_layer_l2` (`StreamL2PinGuard`), `estimate_roofline_tps`, `forward_loop_folded_prefill` (live `LoopFoldPlanner` causal wavefront execution), `set_loop_budget`, `to_safetensors_map`, and quantized loading (`from_weights_with_mode`).

---

### 10.2 Shanghai AI Lab Intern-S2-Mobius (`SynOP-Serve/src/models/mobius_decoupled.rs`)

- **Reference:** *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (`arXiv:2608.14290`).

| # | Object | Kind | Exact File Path |
| :-: | :--- | :--- | :--- |
| 105 | `MobiusDecoupledLlmConfig` | `struct` | `SynOP-Serve/src/models/mobius_decoupled.rs` |
| 106 | `MobiusDecoupledLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/mobius_decoupled.rs` |

- **105. `MobiusDecoupledLlmConfig`**: HuggingFace parser (`from_universal`) and presets (`tiny_preset` for `intern_s2_mobius` and `mobius_v0`) capturing `num_reasoners`, `num_memory_experts`, `memory_top_k`, `num_blocks`, `min_loops`, `max_loops`, `carrier_capacity`, RoPE, and QK-Norm invariants.
- **106. `MobiusDecoupledLlm`**: Binds **one single global `Arc<SharedMemoryFfnPool>`** across all `num_blocks` `MobiusDecoupledBlock`s and all $M$ reasoners (counting pool bytes once in `LlmModelSpec::weight_bytes`). Exposes `working_set_spec`, `plan_l2_residency`, `try_pin_shared_memory_l2` (auto-pinning the shared FFN knowledge slab during `forward_reasoning_trace` whenever L0 CUDA L2 pinning is supported), `last_expert_routing_history`, `set_loop_budget`, and `loop_telemetry`.

---

### 10.3 Looped / Recursive-Depth Decoders (`SynOP-Serve/src/models/looped_decoder.rs`)

- **References:** Universal Transformers (`arXiv:1807.03819`), ACT (`arXiv:1603.08983`), Huginn (`arXiv:2502.05171`), Ouro (`arXiv:2510.25741`).

| # | Object | Kind | Exact File Path |
| :-: | :--- | :--- | :--- |
| 107 | `LoopInjectionKind` | `enum` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 108 | `LoopedDecoderConfig` | `struct` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 109 | `tiny_preset` | `fn` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 110 | `LoopedDecoderLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/looped_decoder.rs` |

- **107. `LoopInjectionKind`**: `Additive` (`h + e_init`, Inkling Mini / UT), `Gated` (`g * e_init + (1 - g) * h`, Ouro / Recursive Transformer), `ConcatAdapter` (`adapter(cat([h, e_init]))`, Huginn-0125 / Huginn Raven).
- **108. `LoopedDecoderConfig`**: Configures `n_prelude`, `n_core`, `n_coda`, `min_loops`, `max_loops`, `injection_kind`, `halting_threshold`, partial RoPE, sliding window, and softcap; computes flat loop-indexed KV indices (`total_kv_layers`, `core_kv_layer_idx`, `coda_kv_layer_idx`).
- **109. `tiny_preset`**: Generates compact deterministic configs covering all 6 HuggingFace `model_type`s (`inkling_mini`, `ouro`, `huginn`, `huginn_raven`, `looped_transformer`, `recursive_transformer`).
- **110. `LoopedDecoderLlm`**: `LlmModel` engine executing weight-tied `core_layers` over loop-indexed `ComposableKvCache` Trifecta slots, per-token ACT `halting_proj` early exits with `LoopDepthTelemetry`, DuoAttention head-order harmonization across tied loop slots (`harmonize_duo_profile`), and FastKV token-selection pruning (`FastKvTspConfig`).

---

### 10.4 Discrete & Dual-Loop Diffusion Adaptive Models (`SynOP-Serve/src/models/diffusion_adaptive.rs`)

- **References:** LLaDA (`arXiv:2502.09992`), Dream 7B (`arXiv:2508.15487`), Block Diffusion / BD3-LM (`arXiv:2503.09573`), TiDAR (`arXiv:2511.08923`), LoopMDM (`arXiv:2605.26106`), Don't Restart the Loop (`arXiv:2612.24815`).

| # | Object | Kind | Exact File Path |
| :-: | :--- | :--- | :--- |
| 111 | `DiffusionAdaptiveVariant` | `enum` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 112 | `DiffusionAdaptiveConfig` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 113 | `token_confidences` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 114 | `token_confidences_ex` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 115 | `DualLoopDlmOutput` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 116 | `DiffusionAdaptiveLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/diffusion_adaptive.rs` |

- **111. `DiffusionAdaptiveVariant`**: Discriminates `LLaDA`, `LLaDAMoe`, `Dream`, `TiDAR`, `DiffusionGemma`, `HNet`, `TttLinear`, `Titans`, `LoopMdm`, and `DLoopDlm`; exposes `from_model_type`, `uses_kv_cache`, `uses_recurrent_pool`, and `is_dual_loop_dlm`.
- **112. `DiffusionAdaptiveConfig`**: Unified config parser (`from_universal`, `norm_kind`, `act_kind`) spanning bidirectional masked DLMs, TiDAR (`prefix_len`, `block_size`), DiffusionGemma (`ZeroCenteredRmsNorm`, `GeGLU`, `attn_logit_softcapping = 30.0`, `sqrt(H)` embedding scaling), LLaDA-MoE (`num_experts`, `num_experts_per_tok`), and dual-loop DLMs (`mask_token_id`, `num_inner_loops`).
- **113. `token_confidences`** & **114. `token_confidences_ex`**: Direct wrappers over L1 `synop_compute::dlm_token_confidence_fwd` returning per-token max-probability confidence or the full `(pred_ids, conf, margin, entropy)` tuple for reverse diffusion loops.
- **115. `DualLoopDlmOutput`**: Structured trajectory result (`final_tokens`, `final_hidden`, `outer_step_confidences`, `outer_steps`, `inner_loops`) for doubly iterative masked diffusion.
- **116. `DiffusionAdaptiveLlm`**: Unified `LlmModel` engine dispatching bidirectional LLaDA/Dream/LLaDA-MoE, `HybridPrefixBidirectional` TiDAR, `BlockDiffusion` DiffusionGemma (with `ComposableKvCache` Trifecta decode), and `DualLoopTransformer` backbones (`has_dual_loop_carry`, `forward_dual_loop_step`, `run_iterative_dlm_denoise`) carrying L3 `DualLoopStateCarry` horizontally across outer denoising steps $t$ and vertically across inner depth loops $k$.

---

## 11. End-to-End Cross-Layer Composition Matrix

| Target Workload | L0 (`synop-hal`) | L1 (`synop-compute`) | L3 (`synop-nn`) | L5 (`synop-serve`) | L6 (`synop-framework`) | External (`SynOP-Serve`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dory 2.0 4B Elastic Decode + Self-Spec** | `L2CacheCapabilities`, `StreamL2PinGuard` | `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update` | `DLoopSpeculativeDrafter` | `RecurrentKvCacheMode::LastLoop`, `rewind_layer_sequence`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `SpecDraftStrategy::SelfLoopDraft`, `LoopedTpsRooflineEstimator` | `DepthDistillationTrainer` (`Ladder` / `TopTeacher`) | `Dory2Llm`, `Dory2GatedDeltaProductLayer`, `Dory2LoopConditioner`, `Dory2StateUpdate` |
| **Intern-S2-Mobius Decoupled Reasoning** | `L2AccessPolicyWindow`, `StreamL2PinGuard` | `moe_topk_permute_fwd`, `moe_unpermute_combine_fwd` | `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock` | `LoopedL2ResidencyPlanner`, `LoopedL2Plan::try_pin_buffer` | — | `MobiusDecoupledLlm`, `MobiusDecoupledLlmConfig` |
| **Ouro / Huginn / UT Depth-Adaptive Serving** | `StreamL2PinGuard` | `sdpa`, `rmsnorm` | `LoopedTransformerBlock`, `InputInjectionMode` | `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `DynamicHaltingCompactor` | `DepthDistillationTrainer` | `LoopedDecoderLlm`, `LoopInjectionKind` |
| **LLaDA / Dream / BD3-LM / TiDAR / LoopMDM** | `Philox4x32` (in `synop-dtype`) | `BlockDiffMaskTag`, `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd` | `DiscreteDiffusionScheduler`, `DiscreteNoiseSchedule`, `RemaskPolicy`, `DualLoopStateCarry` | `SpecDraftStrategy::TiDarSelfDraft`, `ComposableKvCache` | — | `DiffusionAdaptiveLlm`, `DiffusionAdaptiveVariant`, `DualLoopDlmOutput` |
| **Looped-DiT & Seamless Looping Video** | `StreamL2PinGuard` | `adaln_rmsnorm`, `roll` | `LoopedDiTBlock`, `LatentCycleShiftSchedule` | `LoopedL2ResidencyPlanner` | — | Looped DiT / Video Pipelines |
| **Multi-Stage Speculative Serving (MTP / DFlash / DSpark / Medusa / EAGLE × DLoop)** | `Philox4x32` (lossless verify) | `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`, `concat_last_dim_2d_fwd` | `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`, `DLoopSpeculativeDrafter<D>`, `HardwareAwareConfidenceScheduler`, `compute_dloop_loop_aware_loss` | `FrontierSpeculativeBridge`, `SpecDraftStrategy` (10 variants), `SpecTreeCandidate`, `SpeculativeDecodeCoordinator`, `KvRewindReceipt`, `KvCacheManager::rewind_sequence_pages` | — | Any `LlmModel` Target |

---

**Related Concepts**: [Looped Models & DLoop Acceleration](looped-models-and-dloop-acceleration.md) · [Multimodal, Looped Diffusion & Physical AI](multimodal-looped-diffusion-and-physical-ai.md) · [Sequence Mixing & Attention](sequence-mixing-and-attention.md) · [Paged KV & Radix Prefix Cache](paged-kv-and-radix-prefix-cache.md)
