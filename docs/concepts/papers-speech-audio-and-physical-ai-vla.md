# Volume 4: Speech Recognition (ASR), Streaming Duplex Audio & Physical AI / Robotics VLA & WAM

:::tldr
- **Scope (Volume 4 of the SynOP Paper-to-Object Reference Encyclopedia)** | Maps **59 verified research papers and technical publications** across **Speech Recognition (ASR)**, **Neural Audio Codecs & Full-Duplex Streaming Audio**, and **Physical AI / Robotics VLA, Real-Time Chunking (RTC), World Action Models (WAM) & Flow Policy RL** directly onto every implemented Rust `struct`, `enum`, `trait`, and `fn` across Layers 1, 3, 5, 6 and external `SynOP-Serve`.
- **Architectural Separation** | Model-agnostic DSP, alignment lattices, and spectral action codecs live in Layer 1 (`synop-compute`); neural speech, codec, and physical-control modules live in Layer 3 (`synop-audio`, `synop-nn`); pure-inference streaming ASR and dual-system robotics coordinators live in Layer 5 (`synop-serve`, `INV-5` zero-training); distillation, preference alignment, and RL trainers live in Layer 6 (`synop-framework`); concrete HuggingFace/LeRobot model catalogs live exclusively in external `SynOP-Serve`.
- **Real-Time & Safety Guarantees** | Enforces bounded $O(W)$ ergodic sliding-window memory, zero-recomputation Copy-on-Write (CoW) barge-in rollback, `GATE-07` FP32/FP64 actuator precision, finite-value emergency stops, per-DoF workspace/velocity/jerk clamping, and zero-dependency polyglot exposure via `libsynop_ffi`.
:::

---

## 1. End-to-End Architecture: Unified Streaming ASR & Dual-System 200 Hz Robotics Control

SynOP unifies low-latency full-duplex speech pipelines and high-frequency closed-loop robotic control on the same layered substrate. Both domains share hard real-time constraints: bounded state memory over unbounded streams, exact deterministic fallback on discontinuity (barge-in or stale plans), and clean separation between high-frequency inner loops and low-frequency global context or post-training.

```mermaid
flowchart LR
    subgraph ASR["Unified Streaming ASR and Full-Duplex Audio Pipeline"]
        PCM["PCM Audio Stream (16-24 kHz)"] --> RING["AudioChunkRingBuffer and StreamingVad (RMS, ZCR, Flatness)"]
        RING --> FRONT["LogMelFrontend / STFT (synop-audio)"]
        FRONT --> ERG["ErgodicSlidingWindowEncoder (Bounded O(W) RoPE Ring)"]
        ERG --> TDT["TdtTransducerHead (tdt_greedy_decode Frame Skip)"]
        TDT --> CTRL["UnifiedAsrStreamController (AsrExecutionMode Switch + CoW Barge-In)"]
        CTRL --> DSM["DelayedStreamsCodecAdapter (Moshi / Kyutai RVQ + Text Delay)"]
        DSM --> VOC["OverlapAddSynthesizer / Vocoder (Hann COLA PCM)"]
    end

    subgraph VLA["Asynchronous Dual-System S2 VLM to S1 200 Hz RTC Robotics Loop"]
        CAM["Multi-Camera RGB + Prompt"] --> S2["System 2 VLM (7-9 Hz Latent Plan)"]
        S2 --> COORD["AsyncDualSystemCoordinator (Stale Watchdog + Epoch Lock)"]
        PROP["Proprioception State (50-200 Hz)"] --> S1["System 1 FlowActionExpert / ContinuousActionHead"]
        COORD --> S1
        S1 --> DCT["fast_dct_action_decode (FAST Orthonormal IDCT-III)"]
        DCT --> RTC["RtcChunkStitcher (Committed Prefix + Exp Soft-Mask)"]
        RTC --> SAFE["ActionSafetySpec and GATE-07 Clamp (Bounds + Slew + E-Stop)"]
        SAFE --> ACT["Robot Actuators (5 ms Tick Output + Telemetry)"]
    end

    subgraph POST["Layer 6 Post-Training and 7-Language FFI Substrate"]
        L6A["Audio Distill / Alignment / RL (OfflineStreamingConsistency, AudioLmOpd, AudioLmDpo, AudioLmGrpo + -WER)"]
        L6R["Robotics RL (ReinFlow SDE, FlowQlearning FQL, RoboticsChunkPpo + WAM)"]
        ABI["libsynop_ffi C99 ABI (Rust, Python, TS, C/C++, C#, Java 23, Go)"]
    end

    CTRL -.-> L6A
    SAFE -.-> L6R
    TDT --> ABI
    RTC --> ABI
    L6A --> ABI
    L6R --> ABI
```

---

## 2. Master Research Paper Index (59 Verified Publications)

Every citation below has been verified against primary publication records. Where an industrial system has no arXiv preprint (such as Figure AI's Helix), it is explicitly marked as a technical publication rather than assigned a speculative identifier.

### 2.1 Speech Recognition (ASR), Acoustic DSP & Unified Streaming Models

| # | Short Name | Exact Paper Title | Authors / Lab | Venue / Year | Reference |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **GLA** | *Signal Estimation from Modified Short-Time Fourier Transform* | D. W. Griffin, J. S. Lim (MIT) | IEEE Trans. ASSP 1984 | IEEE ASSP-32(2), pp. 236–243 |
| 2 | **FGLA** | *A Fast Griffin-Lim Algorithm* | N. Perraudin, P. Balazs, P. L. Søndergaard | IEEE WASPAA 2013 | WASPAA 2013 |
| 3 | **CTC** | *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks* | A. Graves, S. Fernández, F. Gomez, J. Schmidhuber (IDSIA) | ICML 2006 | ICML 2006, pp. 369–376 |
| 4 | **RNN-T** | *Sequence Transduction with Recurrent Neural Networks* | A. Graves (Univ. of Toronto) | ICML 2012 Workshop | [arXiv:1211.3711](https://arxiv.org/abs/1211.3711) |
| 5 | **SpecAugment** | *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition* | D. S. Park et al. (Google Brain) | Interspeech 2019 | [arXiv:1904.08779](https://arxiv.org/abs/1904.08779) |
| 6 | **Conformer** | *Conformer: Convolution-augmented Transformer for Speech Recognition* | A. Gulati et al. (Google) | Interspeech 2020 | [arXiv:2005.08100](https://arxiv.org/abs/2005.08100) |
| 7 | **Whisper** | *Robust Speech Recognition via Large-Scale Weak Supervision* | A. Radford et al. (OpenAI) | ICML 2023 | [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) |
| 8 | **TDT / Parakeet-TDT** | *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations* | H. Xu, F. Jia, S. Majumdar, H. Huang, S. Watanabe, B. Ginsburg (NVIDIA & CMU) | ICML 2023 | [arXiv:2304.06795](https://arxiv.org/abs/2304.06795) |
| 9 | **Whisper-Streaming** | *Turning Whisper into Real-Time Transcription System* | D. Macháček, R. Dabre, O. Bojar (Charles Univ. & NICT) | IJCNLP-AACL 2023 Demo | [arXiv:2307.14743](https://arxiv.org/abs/2307.14743) |
| 10 | **Cache-Aware FastConformer** | *Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition* | NVIDIA | Preprint 2023–2024 | [arXiv:2312.17279](https://arxiv.org/abs/2312.17279) |
| 11 | **Moonshine** | *Moonshine: Speech Recognition for Live Transcription and Voice Commands* | N. Jeffries, E. King, M. Kudlur, G. Nicholson, J. Wang, P. Warden (Useful Sensors) | Preprint 2024 | [arXiv:2410.15608](https://arxiv.org/abs/2410.15608) |
| 12 | **FireRedASR** | *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration* | Xiaohongshu Inc. | Preprint Jan 2025 | [arXiv:2501.14350](https://arxiv.org/abs/2501.14350) |
| 13 | **Qwen3-ASR** | *Qwen3-ASR Technical Report* | Qwen Team (Alibaba) | Tech Report Jan 2026 | [arXiv:2601.21337](https://arxiv.org/abs/2601.21337) |
| 14 | **Moonshine v2** | *Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications* | Useful Sensors / Moonshine AI | Preprint Feb 2026 | [arXiv:2602.12241](https://arxiv.org/abs/2602.12241) |
| 15 | **FireRedASR2S** | *FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System* | Xiaohongshu Inc. | Preprint Mar 2026 | [arXiv:2603.10420](https://arxiv.org/abs/2603.10420) |
| 16 | **Uni-ASR** | *Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition* | Alibaba (Qwen & Tongyi AI Lab) | Preprint Mar 2026 | [arXiv:2603.11123](https://arxiv.org/abs/2603.11123) |
| 17 | **MCR-RNNT** | *Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization* | NVIDIA | Preprint Apr 2026 | [arXiv:2604.19079](https://arxiv.org/abs/2604.19079) |

### 2.2 Neural Audio Codecs, Full-Duplex Speech, Audio Generation & Post-Training

| # | Short Name | Exact Paper Title | Authors / Lab | Venue / Year | Reference |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 18 | **HiFi-GAN** | *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis* | J. Kong, J. Kim, J. Bae | NeurIPS 2020 | [arXiv:2010.05646](https://arxiv.org/abs/2010.05646) |
| 19 | **SoundStream** | *SoundStream: An End-to-End Neural Audio Codec* | N. Zeghidour et al. (Google Research) | IEEE/ACM TASLP 2021 | [arXiv:2107.03312](https://arxiv.org/abs/2107.03312) |
| 20 | **EnCodec** | *High Fidelity Neural Audio Compression* | A. Défossez et al. (Meta AI) | TMLR 2023 | [arXiv:2210.13438](https://arxiv.org/abs/2210.13438) |
| 21 | **VALL-E** | *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* | C. Wang et al. (Microsoft) | Preprint 2023 | [arXiv:2301.02111](https://arxiv.org/abs/2301.02111) |
| 22 | **Vocos** | *Vocos: Closing the gap between time-domain and Fourier-based neural vocoders for high-quality audio synthesis* | H. Siuzdak | ICLR 2024 | [arXiv:2306.00814](https://arxiv.org/abs/2306.00814) |
| 23 | **MusicGen** | *Simple and Controllable Music Generation* | J. Copet et al. (Meta AI) | NeurIPS 2023 | [arXiv:2306.05284](https://arxiv.org/abs/2306.05284) |
| 24 | **AudioLDM 2** | *AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining* | H. Liu et al. | IEEE/ACM TASLP 2024 | [arXiv:2308.05734](https://arxiv.org/abs/2308.05734) |
| 25 | **FSQ** | *Finite Scalar Quantization: VQ-VAE Made Simple* | F. Mentzer et al. (Google DeepMind) | ICLR 2024 | [arXiv:2309.15505](https://arxiv.org/abs/2309.15505) |
| 26 | **Stable Audio Open** | *Stable Audio Open* | Z. Evans et al. (Stability AI) | ICASSP 2025 | [arXiv:2407.14358](https://arxiv.org/abs/2407.14358) |
| 27 | **Moshi** | *Moshi: a speech-text foundation model for real-time dialogue* | A. Défossez et al. (Kyutai Labs) | Tech Report Oct 2024 | [arXiv:2410.00037](https://arxiv.org/abs/2410.00037) |
| 28 | **F5-TTS** | *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* | Y. Chen et al. | Preprint Oct 2024 | [arXiv:2410.06885](https://arxiv.org/abs/2410.06885) |
| 29 | **Qwen2.5-Omni** | *Qwen2.5-Omni Technical Report* | Qwen Team (Alibaba) | Tech Report Mar 2025 | [arXiv:2503.20215](https://arxiv.org/abs/2503.20215) |
| 30 | **DSM (Kyutai STT/TTS)** | *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* | Kyutai Labs | Preprint Sep 2025 | [arXiv:2509.08753](https://arxiv.org/abs/2509.08753) |
| 31 | **Qwen3-Omni** | *Qwen3-Omni Technical Report* | Qwen Team (Alibaba) | Tech Report Sep 2025 | [arXiv:2509.17765](https://arxiv.org/abs/2509.17765) |
| 32 | **GKD / OPD** | *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* | R. Agarwal, N. Vieillard et al. (Google DeepMind) | ICLR 2024 | [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) |
| 33 | **DPO** | *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* | R. Rafailov et al. (Stanford) | NeurIPS 2023 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| 34 | **IPO** | *A General Theoretical Paradigm to Understand Learning from Human Preferences* | M. G. Azar et al. (Google DeepMind) | AISTATS 2024 | [arXiv:2310.12036](https://arxiv.org/abs/2310.12036) |
| 35 | **SimPO** | *Simple Preference Optimization with a Reference-Free Reward* | Y. Meng et al. | NeurIPS 2024 | [arXiv:2405.14734](https://arxiv.org/abs/2405.14734) |
| 36 | **GRPO (DeepSeekMath)** | *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* | Z. Shao et al. (DeepSeek) | Preprint Feb 2024 | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) |
| 37 | **RLOO** | *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs* | A. Ahmadian et al. (Cohere / Cohere For AI) | ACL 2024 | [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) |
| 38 | **Dr.GRPO** | *Understanding R1-Zero-Like Training: A Critical Perspective* | Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, M. Lin (Sea AI Lab / NUS / SMU) | Preprint Mar 2025 | [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) |

### 2.3 Physical AI, Robotics VLA, World Action Models & Flow Policy RL

| # | Short Name | Exact Paper Title | Authors / Lab | Venue / Year | Reference |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 39 | **PPO** | *Proximal Policy Optimization Algorithms* | J. Schulman et al. (OpenAI) | Preprint 2017 | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |
| 40 | **DreamerV3** | *Mastering Diverse Domains through World Models* | D. Hafner et al. | Nature / Preprint 2023 | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) |
| 41 | **ACT (ALOHA)** | *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* | T. Z. Zhao, V. Kumar, S. Levine, C. Finn (Stanford / UW / UC Berkeley) | RSS 2023 | [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) |
| 42 | **RT-2** | *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* | A. Brohan et al. (Google DeepMind) | CoRL 2023 | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) |
| 43 | **Octo** | *Octo: An Open-Source Generalist Robot Policy* | Octo Model Team (UC Berkeley / Stanford / CMU / DeepMind) | RSS 2024 | [arXiv:2405.12213](https://arxiv.org/abs/2405.12213) |
| 44 | **OpenVLA** | *OpenVLA: An Open-Source Vision-Language-Action Model* | M. J. Kim, K. Pertsch, S. Karamcheti et al. (Stanford / UC Berkeley / TRI) | CoRL 2024 | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) |
| 45 | **RDT-1B** | *RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation* | S. Liu, L. Wu, B. Li et al. (Tsinghua Univ.) | ICLR 2025 | [arXiv:2410.07864](https://arxiv.org/abs/2410.07864) |
| 46 | **$\pi_0$** | *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control* | Physical Intelligence | RSS 2025 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| 47 | **CogACT** | *CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation* | Q. Li, Y. Liang, Z. Wang et al. (MSRA & Tsinghua) | Preprint Nov 2024 | [arXiv:2411.19650](https://arxiv.org/abs/2411.19650) |
| 48 | **FAST** | *FAST: Efficient Action Tokenization for Vision-Language-Action Models* | K. Pertsch, K. Stachowicz, B. Ichter, D. Driess, S. Nair, Q. Vuong, O. Mees, C. Finn, S. Levine (Physical Intelligence / UC Berkeley / Stanford) | RSS 2025 | [arXiv:2501.09747](https://arxiv.org/abs/2501.09747) |
| 49 | **FQL** | *Flow Q-Learning* | S. Park, Q. Li, S. Levine (UC Berkeley) | ICML 2025 | [arXiv:2502.02538](https://arxiv.org/abs/2502.02538) |
| 50 | **OpenVLA-OFT** | *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success* | M. J. Kim, C. Finn, P. Liang (Stanford) | RSS 2025 | [arXiv:2502.19645](https://arxiv.org/abs/2502.19645) |
| 51 | **Helix** | *Helix: A Vision-Language-Action Model for Generalist Humanoid Control* | Figure AI | Technical Publication Feb 2025 | Official Figure AI Release (no arXiv ID) |
| 52 | **GR00T N1** | *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots* | NVIDIA Research (L. Fan, Y. Zhu et al.) | Preprint Mar 2025 | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) |
| 53 | **$\pi_{0.5}$** | *$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization* | Physical Intelligence | CoRL 2025 | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) |
| 54 | **ReinFlow** | *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* | T. Zhang, C. Yu, S. Su, Y. Wang (CMU / Tsinghua / UT Austin) | NeurIPS 2025 | [arXiv:2505.22094](https://arxiv.org/abs/2505.22094) |
| 55 | **SmolVLA** | *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* | M. Shukor, R. Cadene, T. Wolf et al. (Hugging Face & Sorbonne Univ.) | Preprint Jun 2025 | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) |
| 56 | **RTC** | *Real-Time Execution of Action Chunking Flow Policies* | Physical Intelligence | NeurIPS 2025 | [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) |
| 57 | **V-JEPA 2** | *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* | M. Assran et al. (Meta FAIR) | Preprint Jun 2025 | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |
| 58 | **InternVLA-M1** | *InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy* | Shanghai AI Laboratory (InternRobotics) | Preprint Oct 2025 | [arXiv:2510.13778](https://arxiv.org/abs/2510.13778) |
| 59 | **InternVLA-N1** | *Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation* | Shanghai AI Laboratory (InternRobotics) | Preprint Dec 2025 | [arXiv:2512.08186](https://arxiv.org/abs/2512.08186) |

---

## 3. Part I — Speech Recognition (ASR), Spectral DSP & Streaming Transducers

### 3.1 Token-and-Duration Transducer (TDT / NVIDIA Parakeet-TDT)

- **Paper Citation**: Hainan Xu, Fei Jia, Somshubra Majumdar, He Huang, Shinji Watanabe, Boris Ginsburg (NVIDIA & CMU), *"Efficient Sequence Transduction by Jointly Predicting Tokens and Durations"*, ICML 2023, [arXiv:2304.06795](https://arxiv.org/abs/2304.06795).
- **Core Insight & Mathematics**: Standard RNN-T advances the acoustic encoder frame index strictly by $t \leftarrow t + 1$ on blank emissions and $t \leftarrow t$ on label emissions, forcing every silence and steady-state vowel frame to execute a joint-network evaluation. TDT decouples the joint network into two conditionally independent heads over tokens $v \in \mathcal{V} \cup \{\varnothing\}$ and candidate durations $d \in \mathcal{D} \subset \mathbb{Z}_{\ge 0}$:
  $$P(v, d \mid t, u) = P_{\text{tok}}(v \mid t, u)\, P_{\text{dur}}(d \mid t, u)$$
  The exact log-space forward recursion over the $(T+1) \times (U+1)$ lattice sums over multi-frame blank skips ($d > 0$) and label emissions ($d \ge 0$):
  $$\alpha(t', u) = \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{>0}}} \big[\alpha(t, u) + \log P_{\text{tok}}(\varnothing \mid t, u) + \log P_{\text{dur}}(d \mid t, u)\big] \;\oplus\; \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{\ge 0}}} \big[\alpha(t, u-1) + \log P_{\text{tok}}(y_u \mid t, u-1) + \log P_{\text{dur}}(d \mid t, u-1)\big]$$
  where $\oplus$ denotes `log_add_exp`. At inference, emitting token $v$ with predicted duration $d > 0$ skips $d - 1$ intermediate frames directly, achieving up to $2.82\times$ ASR decoding speedup.

#### Object 1: `tdt_transducer_forward_loss` (`synop-compute`)
- **Location**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (kernel in `crates/synop-compute/src/kernels/multimodal_frontier_cpu.rs::cpu_tdt_transducer_forward_loss_slice`).
- **Signature**: `pub fn tdt_transducer_forward_loss(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, targets: &[Vec<u32>], input_lengths: &[usize], durations: &[usize], blank_id: u32) -> ComputeResult<f32>`.
- **Tensor Shapes & Invariants**:
  - `token_logits: [B, T, U+1, V]` (`F32`, contiguous, strictly finite) and `duration_logits: [B, T, U+1, D_dur]` (`F32`, matching `[B, T, U+1]`).
  - `durations` must be non-empty, match `D_dur`, and contain at least one $d > 0$ so blank transitions guarantee forward progress.
  - Rejects `blank_id >= V`, `input_lengths[b] == 0 || > T`, target labels `>= V` or equal to `blank_id`, non-finite logits, and unreachable terminal states `(T_b, U_b)`.
  - Accumulates DP table $\alpha$ in `f64` log-space with stabilized `log_softmax_into_f64` and `log_add_exp_f64`, returning batch-mean NLL clamped to $\ge 0.0$.
- **FFI Exposure (All 7 Languages)**: `synop_tdt_transducer_forward_loss` (`crates/synop-ffi/src/compute/multimodal_frontier.rs`) -> Rust, Python `synop.compute.tdt_transducer_forward_loss`, TypeScript `compute.tdtTransducerForwardLoss`, C99/C++20 `synop::compute::tdt_transducer_forward_loss`, C# `SynopCompute.TdtTransducerForwardLoss`, Java 23 `Compute.tdtTransducerForwardLoss`, Go `synop.TdtTransducerForwardLoss`.

#### Object 2: `tdt_greedy_decode` (`synop-compute`)
- **Location**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (kernel `cpu_tdt_greedy_decode_slice`).
- **Signature**: `pub fn tdt_greedy_decode(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, durations: &[usize], blank_id: u32, max_symbols_per_step: usize) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)>`.
- **Invariants & Latency Safety**:
  - Takes single-utterance `[T, V]` and `[T, D_dur]` logits and returns `(emitted_tokens, frame_timestamps, frames_skipped)`.
  - **Blank progress guarantee**: if `argmax(token_logits[t]) == blank_id` and `argmax(duration_logits[t])` selects $d = 0$, the decoder automatically selects the highest-scoring positive duration $d > 0$, preventing infinite decoding loops.
  - **Zero-duration emission bound**: consecutive $d = 0$ non-blank emissions at a single frame $t$ are capped at `max_symbols_per_step >= 1`, after which `t += 1` is forced.
  - Tracks exact `frames_skipped += next_t - t - 1` whenever a step skips frames.
- **FFI Exposure (All 7 Languages)**: `synop_tdt_greedy_decode` -> Rust, Python `synop.compute.tdt_greedy_decode`, TypeScript `compute.tdtGreedyDecode`, C99/C++20 `synop::compute::tdt_greedy_decode`, C# `SynopCompute.TdtGreedyDecode`, Java 23 `Compute.tdtGreedyDecode`, Go `synop.TdtGreedyDecode`.

#### Object 3: `TdtTransducerHead` (`synop-audio`)
- **Location**: `crates/synop-audio/src/streaming_tdt.rs`.
- **Fields**: `enc_dim`, `pred_dim`, `joint_dim`, `vocab_size`, `num_durations: usize`; `enc_proj`, `pred_proj`, `token_proj`, `duration_proj: Linear`; `init_pred_state: DenseTensor` (`[1, 1, D_pred]` BOS/blank initial state).
- **Methods & Traits**:
  - `new(ctx, enc_dim, pred_dim, joint_dim, vocab_size, num_durations, rng)` — deterministic `SplitMix64` init, rejects zero dimensions.
  - `forward_joint(ctx, enc_out, pred_out)` — computes `tanh(enc_proj(enc_out)[:, :, None, :] + pred_proj(pred_out)[:, None, :, :])` via L1 `binary_broadcast(Add)` + `activation(Tanh)`, projecting to `(token_logits [B, T, U+1, V], duration_logits [B, T, U+1, D_dur])`.
  - `compute_loss(...)` — runs `forward_joint` and delegates directly to L1 `tdt_transducer_forward_loss`.
  - `greedy_decode_utterance(...)` & `greedy_decode_with_pred_state(...)` — accepts `[T, D_enc]` or `[1, T, D_enc]`, runs `forward_joint` against `init_pred_state` or explicit `[1, 1, D_pred]` state, and delegates directly to `tdt_greedy_decode`.
  - Implements `synop_nn::Module` (`param_refs`, `param_muts`, `named_parameters`).
- **FFI Exposure**: Rust-native L3 module (consumed by `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel`); its underlying L1 kernels `tdt_transducer_forward_loss` and `tdt_greedy_decode` are exposed across all 7 languages.

---

### 3.2 CTC & RNN-Transducer (Graves 2006 / Graves 2012)

- **Paper Citations**:
  - Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber, *"Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks"*, ICML 2006.
  - Alex Graves, *"Sequence Transduction with Recurrent Neural Networks"*, ICML 2012 Workshop, [arXiv:1211.3711](https://arxiv.org/abs/1211.3711).
- **Core Insight & Mathematics**: CTC eliminates frame-level pre-segmentation via a blank-augmented collapse map $\mathcal{B}$ and forward-backward marginalization over `[T, B, V]` frame distributions under conditional independence. RNN-T removes CTC's conditional independence assumption by pairing an acoustic transcription encoder $f_t$ with an autoregressive label prediction network $g_u$ inside a joint lattice $J(t, u) \in \mathbb{R}^{V}$ and computing exact forward ($\alpha$) and backward ($\beta$) probabilities for streaming alignment:
  $$\frac{\partial (-\log P(\mathbf{y}|\mathbf{x}))}{\partial \text{logit}_{t,u,v}} = \frac{e^{\alpha(t,u)+\beta(t,u)}}{P(\mathbf{y}|\mathbf{x})}\, p(v|t,u) - \mathbb{1}[v=\varnothing]\,\gamma_\varnothing(t,u) - \mathbb{1}[v=y_{u+1}]\,\gamma_y(t,u)$$

#### Object 4: `ctc_loss_fwd_bwd` (`synop-compute`)
- **Location**: `crates/synop-compute/src/specialized_ops.rs`.
- **Signature**: `pub fn ctc_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[Vec<u32>], blank: u32) -> ComputeResult<(f32, DenseTensor)>`.
- **Invariants**: Expects 3D `[T, B, V]` logits; executes exact `f64` log-space forward-backward DP, enforces `assert_finite_if_strict` on scalar loss and gradient tensor `dlogits`, and connects cleanly into `synop-math` autograd (`Tape::ctc_loss`).
- **FFI Exposure**: `synop_compute_ctc_loss_fwd_bwd` (`crates/synop-ffi/src/compute/extra_ops.rs`) -> Rust, Python, TypeScript (`compute_ctc_loss_fwd_bwd`), C99/C++20, C# (`SynopCompute.CtcLossFwdBwd`), Java 23 Panama FFM (callable via C99 header in Go).

#### Object 5: `rnnt_loss_fwd_bwd` (`synop-compute::domains::audio`, re-exported in `synop-audio::dsp`)
- **Location**: `crates/synop-compute/src/domains/audio.rs`.
- **Signature**: `pub fn rnnt_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[i32], logit_lens: &[i32], target_lens: &[i32], blank_id: i32) -> ComputeResult<(f32, DenseTensor)>`.
- **Invariants & Execution**: Validates 4D `[B, T, U, V]`, `targets.len() == B * (U - 1)`, and `0 <= blank_id < V`. Runs natively on CUDA via compiled NVRTC kernel `synop_rnnt_fwd_bwd_f32` (with `F64` device `d_alpha`/`d_beta` DP tables) and exact `f64` CPU reference path, returning `(batch_mean_loss, grad_logits)`.
- **FFI Exposure**: `synop_audio_rnnt_loss_fwd_bwd` (`crates/synop-ffi/src/audio/dsp.rs`) -> Rust, Python, TypeScript, C99/C++20, C#, Java 23.

#### Object 6: `RnntTransducerModel` (`synop-audio::models`)
- **Location**: `crates/synop-audio/src/models.rs`.
- **Fields**: `d_model`, `joint_dim`, `vocab_size`, `blank_id: usize`; `enc_proj: Linear`, `pred_embed: Embedding`, `pred_proj: Linear`, `joint_out: Linear`.
- **Methods & Traits**:
  - `forward_joint(ctx, enc_frames, pred_tokens, batch, u_len)` — 100% device-resident `binary_broadcast(Add)` + `activation(Tanh)` + `joint_out` producing `[B, T, U, V]` with zero D2H copies.
  - `compute_rnnt_loss(...)` — prepends `blank_id` BOS token to build `[B, U]` prediction inputs and calls `rnnt_loss_fwd_bwd`.
  - `greedy_decode(ctx, enc_frames, max_symbols_per_step)` — frame-synchronous streaming greedy decode with strict non-finite logit rejection and bounded per-frame emission count (`max_symbols_per_step.max(1)`).
  - Implements `Module` and `PortModule` (with `ParamOverlay` LoRA/quantization injection).
- **FFI Exposure**: `synop_audio_rnnt_model_{new,free,forward_joint,greedy_decode}` (`crates/synop-ffi/src/audio/models_catalog.rs`, opaque handle `SynopAudioRnntModelHandle`) -> Rust, Python (`synop.audio.RnntTransducerModel`), TypeScript (`audio.RnntTransducerModel`), C99/C++20, C#, Java 23.

---

### 3.3 Conformer, Spectral DSP Frontends, SpecAugment & Fast Griffin-Lim

- **Paper Citations**:
  - Anmol Gulati et al. (Google), *"Conformer: Convolution-augmented Transformer for Speech Recognition"*, Interspeech 2020, [arXiv:2005.08100](https://arxiv.org/abs/2005.08100).
  - Daniel S. Park et al. (Google Brain), *"SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition"*, Interspeech 2019, [arXiv:1904.08779](https://arxiv.org/abs/1904.08779).
  - Daniel W. Griffin & Jae S. Lim, *"Signal Estimation from Modified Short-Time Fourier Transform"*, IEEE Trans. ASSP 1984; Nathanaël Perraudin, Peter Balazs, Peter L. Søndergaard, *"A Fast Griffin-Lim Algorithm"*, IEEE WASPAA 2013.
  - Alec Radford et al. (OpenAI), *"Robust Speech Recognition via Large-Scale Weak Supervision"* (Whisper), ICML 2023, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356).
- **Core Insight & Mathematics**:
  - **Conformer Macaron Block**: Sandwiches global multi-head self-attention (MHSA) and local gated depthwise convolution between two half-step feed-forward networks:
    $$\tilde{x} = x + \tfrac{1}{2}\operatorname{FFN}_1(x), \quad x' = \tilde{x} + \operatorname{MHSA}(\tilde{x}), \quad x'' = x' + \operatorname{Conv}(x'), \quad y = \operatorname{Norm}\!\left(x'' + \tfrac{1}{2}\operatorname{FFN}_2(x'')\right)$$
  - **Fast Griffin-Lim Momentum Phase Retrieval**: Accelerates alternating STFT/iSTFT magnitude projection via inertial extrapolation $\tilde{c}_k = \mathcal{S}(x_k) - \frac{\mu}{1+\mu} c_{k-1}$ followed by unit-phase normalization $c_{k+1} = M \odot \tilde{c}_k / \|\tilde{c}_k\|$.

#### Object 7: `ConformerBlock` (`synop-audio::models`)
- **Location**: `crates/synop-audio/src/models.rs`.
- **Fields**: `d_model`, `num_heads`, `conv_kernel: usize`; `ffn1_up`, `ffn1_down`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `conv_pw1` (`D -> 2D` for GLU), `conv_dw: DenseTensor` (`[D, K]`), `conv_pw2`, `ffn2_up`, `ffn2_down: Linear`; `norm_ffn1`, `norm_attn`, `norm_conv`, `norm_ffn2`, `norm_final: RmsNorm`.
- **Invariants & Execution**: Enforces `d_model % num_heads == 0` and odd `conv_kernel` (symmetric padding `K / 2`). Entire forward pass (`forward_infer` / `forward_infer_with_overlay`) is 100% device-resident using L1 `sdpa`, `scale_inplace_f32(0.5)`, `conv1d(..., groups = d_model)`, `activation(Sigmoid/Silu)`, and `ParamOverlay` LoRA support. Implements `Module` and `PortModule`.
- **FFI Exposure**: `synop_audio_conformer_block_{new,free,forward}` (`SynopAudioConformerBlockHandle`) -> Rust, Python (`synop.audio.ConformerBlock`), TypeScript (`audio.ConformerBlock`), C99/C++20, C# (`SynOP.Domains.ConformerBlock`), Java 23.

#### Object 8: Layer 1 Audio DSP Kernel Suite (`synop-compute::domains::audio` + `special_domain_ops::spectral` + `synop-audio::dsp`)
- **Location**: `crates/synop-compute/src/domains/audio.rs`, `crates/synop-compute/src/special_domain_ops/spectral.rs`, re-exported in `crates/synop-audio/src/dsp.rs`.
- **Implemented Primitives & Types**:
  - **STFT / iSTFT**: `stft`, `istft` (COLA squared-window normalization), `StftPadMode` (`Reflect`, `ConstantZero`), `StftConfig` (`n_fft`, `hop_length`, `window`, `center`, `pad_mode`, `normalized`), `stft_ex`, `istft_ex` (exact center-pad trim to `orig_len`), `stft_batch`, `istft_batch` (multi-core CPU parallel over batch).
  - **Mel & Cepstral**: `MelScaleKind` (`Htk`, `Slaney`), `mel_filterbank_matrix`, `mel_filterbank_ex` (with optional Slaney area normalization $2 / (f_r - f_l)$), `log_mel_spectrogram`, `DbScaleKind` (`Power` $10\log_{10}$, `Magnitude` $20\log_{10}$), `amplitude_to_db` (with `amin` floor & `top_db` clamp), `dct_ii_matrix` (orthonormal DCT-II), `mfcc`, `compute_deltas` (linear regression $\Delta / \Delta\Delta$), `cmvn_normalize` (per-utterance `f64` mean-variance normalization).
  - **Vocoding, Resampling & Companding**: `griffin_lim` (Fast Griffin-Lim momentum $\mu \in [0, 0.99]$ with deterministic `PhiloxSampler` random initial phase), `resample_sinc` (Kaiser-Bessel $I_0$ windowed anti-aliased sinc resampler), `preemphasis` ($y_n = x_n - \alpha x_{n-1}$), `mu_law_encode` / `mu_law_decode` (ITU-T G.711 companding).
  - **Augmentation & Phase Vocoder**: `spec_augment` (Philox-seeded `FrequencyMasking` + `TimeMasking`), `spec_augment_batch` (adds piecewise-linear `TimeWarping` per batch item), `time_stretch_complex` (Phase Vocoder preserving pitch), `pitch_shift_waveform` (Phase Vocoder stretch + sinc resample).
- **FFI Exposure**: All 24 DSP kernels exported as `synop_audio_*` in `crates/synop-ffi/src/audio/dsp.rs` with size-locked `SynopAudioStftConfig` (`20 B`, `align(4)`) and `SynopAudioCatalog` (`72 B`, `align(4)`).

#### Object 9: Layer 3 Acoustic Frontend & Vocoder Objects (`synop-audio::frontend`)
- **Location**: `crates/synop-audio/src/frontend.rs`.
- **Structs**:
  - `LogMelFrontend` (`whisper_default()` sets `16_000 Hz`, `n_fft = 400`, `hop_length = 160`, `n_mels = 80`, `eps = 1e-6`; `extract(ctx, pcm) -> [T, n_mels]`).
  - `MfccFrontend` (`speech_16k()` sets `16_000 Hz`, `n_mels = 40`, `n_mfcc = 13`, `preemphasis_coeff = 0.97`, `include_deltas = true` -> `out_dim() = 39`; `extract`).
  - `SpectrogramController` (`stft: StftConfig`, `power: f32`; `spectrogram_batch`).
  - `SpecAugmentTransform`, `GriffinLimVocoder`, `SincResampler`, `MuLawCodec`, `TimeStretchTransform`, `PitchShiftTransform`, `CmvnTransform`.
- **FFI Exposure**: All 10 frontend/vocoder structs exposed as opaque handles (`SynopAudioLogMelFrontendHandle`, ..., `SynopAudioTimeStretchTransformHandle`) in `crates/synop-ffi/src/audio/frontends.rs` across Rust, Python, TypeScript, C99/C++20, C#, and Java 23.

---

### 3.4 Moonshine & Moonshine v2 — Ergodic Sliding-Window Streaming ASR

- **Paper Citations**:
  - Nat Jeffries, Evan King, Manjunath Kudlur, Guy Nicholson, James Wang, Pete Warden (Useful Sensors), *"Moonshine: Speech Recognition for Live Transcription and Voice Commands"*, 2024, [arXiv:2410.15608](https://arxiv.org/abs/2410.15608).
  - Useful Sensors / Moonshine AI, *"Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications"*, Feb 2026, [arXiv:2602.12241](https://arxiv.org/abs/2602.12241).
- **Core Insight & Mathematics**: Whisper pads all inputs to fixed 30-second windows with absolute positional embeddings; Moonshine v1 replaced absolute positions with 1D RoPE for variable-length audio, and Moonshine v2 replaced quadratic $O(T^2)$ full self-attention with an **ergodic causal sliding-window attention** of fixed width $W$:
  $$\text{Attn}(q_t) = \sum_{j = \max(0, t - W + 1)}^{t} \operatorname{softmax}_j\!\left(\frac{\langle \operatorname{RoPE}(q_t, t),\, \operatorname{RoPE}(k_j, j)\rangle}{\sqrt{d_h}}\right) v_j$$
  Because every query depends strictly on the latest $W$ rotated key/value frames, the encoder becomes translation-invariant ("ergodic") with constant $O(W \cdot d_{\text{model}})$ memory and utterance-length-independent TTFT, while remaining bit-consistent between arbitrary chunked streaming and full causal offline passes.

#### Object 10: `ErgodicEncoderState` & `ErgodicSlidingWindowEncoder` (`synop-audio::streaming_tdt`)
- **Location**: `crates/synop-audio/src/streaming_tdt.rs`.
- **`ErgodicEncoderState` Fields & Methods**: `k_ring: Vec<f32>`, `v_ring: Vec<f32>`, `frames_seen: usize`; `new()`, `cached_frames(d_model) -> usize`.
- **`ErgodicSlidingWindowEncoder` Fields**: `d_model`, `num_heads`, `d_ff`, `window_size: usize`, `rope_theta: f32`; `norm1`, `norm2: RmsNorm`; `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj: Linear`.
- **Methods & Invariants**:
  - `new(...)` (`rope_theta = 10_000.0`) & `new_with_rope_theta(...)` — requires `d_model % num_heads == 0`, even `head_dim` for 1D RoPE, finite `rope_theta > 0`, and `window_size > 0`.
  - `forward_streaming_chunk(ctx, chunk: [1, C, D], state)` — validates `state.k_ring.len() == min(frames_seen, window_size) * D`, applies Pre-RMSNorm, rotates `Q`/`K` at absolute stream offset `prev_seen` via L1 `synop_compute::rope`, concatenates historical ring tail + new chunk, runs exact `f64`-accumulated sliding-window attention over `[max(0, p_q + 1 - W), p_q]`, trims and `shrink_to(window_size * d)` both KV rings, and applies residual SwiGLU FFN (`synop_compute::swiglu`).
  - `forward_full_causal(ctx, full: [B, T, D])` — offline causal sliding-window pass with identical `window_size`. Unit-verified to match arbitrary regular and irregular streaming chunk partitions (`C = 4`, `C = 3+5+8`) to `< 1e-4` max absolute difference with strict zero leakage from frame `0` into frame `>= window_size`.
  - Implements `Module`.
- **Streaming Latency & Memory Guarantee**: Strictly bounded `k_ring.len() <= window_size * d_model` and `v_ring.len() <= window_size * d_model` across arbitrarily long audio streams (`shrink_to` prevents allocator high-water drift).
- **FFI Exposure**: Rust-native L3 module; wired directly inside `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel` (`parakeet_tdt`, `moonshine_v2`, `qwen3_asr`, `firered_asr`).

---

### 3.5 Unified Offline-Streaming ASR: Consistency Distillation, Single-Checkpoint Switching & Negative-WER RL

- **Paper Citations**:
  - NVIDIA, *"Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition"*, 2023–2024, [arXiv:2312.17279](https://arxiv.org/abs/2312.17279).
  - NVIDIA, *"Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization"* (MCR-RNNT), April 2026, [arXiv:2604.19079](https://arxiv.org/abs/2604.19079).
  - Alibaba (Qwen & Tongyi AI Lab), *"Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition"*, March 2026, [arXiv:2603.11123](https://arxiv.org/abs/2603.11123).
  - Qwen Team (Alibaba), *"Qwen3-ASR Technical Report"*, January 2026, [arXiv:2601.21337](https://arxiv.org/abs/2601.21337).
  - Xiaohongshu Inc., *"FireRedASR"* ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350)) & *"FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System"* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)).
- **Core Insight & Mathematics**: Serving one unified checkpoint for both high-accuracy full-context offline transcription and low-latency streaming requires closing the offline-vs-streaming accuracy gap during training and managing live mode switches + VAD endpointing + barge-in at serving time. Consistency distillation minimizes temperature-scaled divergence between streaming student frame logits $z_s$ and frozen full-context offline teacher logits $z_t$, optionally anchored by frame-aligned CE/CTC targets $y_f$:
  $$\mathcal{L}_{\text{cons}} = w_{\text{distill}} \cdot \frac{T^2}{|\mathcal{M}|} \sum_{f \in \mathcal{M}} D\!\left(p_s^{(T)}(f) \,\|\, p_t^{(T)}(f)\right) + w_{\text{ce}} \cdot \frac{1}{|\mathcal{M}_y|} \sum_{f \in \mathcal{M}_y} \big(-\log p_s^{(1)}(y_f \mid f)\big)$$
  where $D$ spans Forward KL, Reverse KL, Generalized JSD ($\beta$), or Skew KL ($\alpha$). For RLVR ASR post-training (Qwen3-ASR / FireRedASR2S style), verifiable negative Word Error Rate ($-\text{WER}$) provides exact sequence-level supervision without a learned reward model.

#### Object 11: `UnifiedAsrStreamController`, `AsrStreamSession` & `AsrExecutionMode` (`synop-serve`)
- **Location**: `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **Naming Verification**: In SynOP's Layer 5 runtime, the execution mode enum is named **`AsrExecutionMode`** (rather than `AsrDecodeMode`), with variants:
  - `AsrExecutionMode::OfflineFullContext` — full acoustic context with no sliding-window eviction.
  - `AsrExecutionMode::StreamingLowLatency { chunk_ms: u32, right_lookahead_frames: usize, ergodic_window_frames: usize }` — validates `chunk_ms > 0`, `ergodic_window_frames > 0`, and `right_lookahead_frames <= ergodic_window_frames`.
- **Supporting Structs & Enums**:
  - `AsrVadState` (`Silence`, `SpeechActive`, `EndpointDetected`)
  - `AcousticFrame` (`frame_idx`, `features: Vec<f32>`, `rms_energy`, `is_speech`)
  - `TdtEmittedToken` (`token_id`, `start_frame`, `duration_skip`)
  - `AsrFramePushReport` (`frames_pushed`, `buffered_frames`, `total_frames_ingested`, `speech_frames_in_batch`, `endpoint_triggered`, `vad_state`, `latest_rms_energy`)
  - `AsrControllerTelemetry` (`active_sessions`, `total_buffered_frames`, `total_emitted_tokens`, `total_barge_in_rollbacks`, `total_endpoint_events`)
- **Methods & Guarantees**:
  - `AsrStreamSession::set_mode(new_mode)` — single-checkpoint live switching; transitioning into `StreamingLowLatency` immediately evicts older frames so `buffered_frame_count() <= ergodic_window_frames`.
  - `push_acoustic_frames(frames)` — validates finite non-empty frames, computes per-frame RMS energy, updates hangover VAD endpointer (`DEFAULT_VAD_HANGOVER_FRAMES = 3`, configurable via `with_vad_hangover_frames`), and enforces ergodic sliding-window cap in streaming mode.
  - `commit_tdt_step(token_id, duration_skip)` & `commit_tdt_blank(duration_skip >= 1)` — advances `frame_cursor` with checked arithmetic, rejecting advancement past `total_frames_ingested`, and tracks `mean_tdt_duration_skip()`.
  - `snapshot_cursor() -> u64` & `rollback_barge_in(snapshot_id)` — atomic Copy-on-Write (`Arc<Vec<AcousticFrame>>`) snapshot and rollback of mode, cursor, emitted tokens, VAD state, hangover counter, TDT counters, and acoustic buffer on user barge-in; invalid snapshot IDs return `ServeError::SnapshotNotFound`.
  - `UnifiedAsrStreamController` manages multi-session lifecycles (`open_session`, `open_session_with_mode`, `close_session`, `set_mode`, `push_acoustic_frames`, `commit_tdt_step`, `snapshot_cursor`, `rollback_barge_in`, `telemetry`) under strict `INV-5` (zero Layer 6 imports).
- **FFI Exposure**: Rust-native Layer 5 pure-inference controller; embedded inside `SynOP-Serve::modalities::audio_stream::AudioStreamEngine`.

#### Object 12: `OfflineStreamingConsistencyTrainer`, `AsrConsistencyConfig` & `asr_consistency_sequence_step` (`synop-framework::distill`)
- **Location**: `crates/synop-framework/src/distill/asr_consistency.rs`.
- **`AsrConsistencyConfig` Fields**: `temperature: f64` (`2.0`), `divergence: OpdDivergenceKind` (`ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`), `distill_weight: f64` (`1.0`), `ce_weight: f64` (`0.5`), `streaming_chunk_ms: f64` (`160.0`), `blank_token_id: Option<usize>`.
- **Functions & Trainer**:
  - `asr_consistency_sequence_step(streaming_logits, offline_logits, target_tokens, frame_mask, cfg) -> FrameworkResult<AsrConsistencyStepOutput>` & single-frame wrapper `asr_consistency_frame_step`.
  - Computes Hinton $T^2$-scaled divergence loss, optional unscaled frame CE/CTC loss, exact analytical gradients `d_student_logits[frame][vocab]` (factoring the $T = T^2 \cdot \frac{1}{T}$ temperature chain rule), overall `top1_agreement`, and `non_blank_top1_agreement` when `blank_token_id` is configured.
  - `OfflineStreamingConsistencyTrainer` wraps stateful multi-step telemetry (`total_steps`, `total_active_frames`, `mean_loss`, `mean_distill_loss`, `mean_ce_loss`, `mean_top1_agreement`, `last_total_loss`, `reset_telemetry`) and emits `TrainEvent::StepEnd` via `CallbackChain`.
- **Invariants**: Pure non-RL distillation (`crate::distill`); rejects empty batches, non-finite inputs, `temperature <= 0`, negative weights, out-of-bounds `blank_token_id` or `target_token`, and invalid JSD/Skew parameters.
- **FFI Exposure**: Rust-native Layer 6 distillation trainer.

#### Object 13: `negative_wer_reward` (`synop-framework::rl`)
- **Location**: `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **Signature**: `pub fn negative_wer_reward(reference_words: &[&str], hypothesis_words: &[&str]) -> f64`.
- **Mathematics & Edge Cases**: Exact $O(|R| \cdot |H|)$ time, $O(|H|)$ space Levenshtein word edit distance returning $-\text{WER} = -\frac{S + D + I}{\max(|R|, 1)} \in (-\infty, 0.0]$:
  - Both empty or exact match $\rightarrow 0.0$.
  - Empty reference, non-empty hypothesis $\rightarrow -|H|$.
  - Non-empty reference, empty hypothesis $\rightarrow -1.0$.
  - Excess insertions can yield rewards strictly below $-1.0$, faithfully penalizing hallucinated transcripts in GRPO rollouts.
- **FFI Exposure (All 7 Languages)**: `synop_negative_wer_reward` (`crates/synop-ffi/src/rl/multimodal_training.rs`) -> Rust, Python `synop.rl.negative_wer_reward`, TypeScript `rl.negativeWerReward`, C99/C++20 `synop::rl::negative_wer_reward`, C# `RlOps.NegativeWerReward`, Java 23 `Rl.negativeWerReward`, Go `synop.NegativeWerReward`.

---

## 4. Part II — Neural Audio Codecs, Full-Duplex Speech & Audio Generation / Post-Training

### 4.1 Residual Vector Quantization & Finite Scalar Quantization (SoundStream / EnCodec / FSQ)

- **Paper Citations**:
  - Neil Zeghidour et al. (Google Research), *"SoundStream: An End-to-End Neural Audio Codec"*, IEEE/ACM TASLP 2021, [arXiv:2107.03312](https://arxiv.org/abs/2107.03312).
  - Alexandre Défossez et al. (Meta AI), *"High Fidelity Neural Audio Compression"* (EnCodec), TMLR 2023, [arXiv:2210.13438](https://arxiv.org/abs/2210.13438).
  - Fabian Mentzer et al. (Google DeepMind), *"Finite Scalar Quantization: VQ-VAE Made Simple"*, ICLR 2024, [arXiv:2309.15505](https://arxiv.org/abs/2309.15505).
- **Core Insight & Mathematics**:
  - **RVQ**: Iteratively quantizes residual vectors across $Q$ stages ($r_0 = z$, $k_q = \arg\min_k \|r_q - e_{q,k}\|_2^2$, $r_{q+1} = r_q - e_{q,k_q}$, $\hat{z} = \sum_{q=0}^{Q-1} e_{q,k_q}$) with EMA codebook updates and mean commitment MSE $\mathcal{L}_{\text{commit}}$.
  - **FSQ**: Eliminates codebook collapse and commitment losses entirely by squashing each coordinate $j$ into $\operatorname{round}\!\big(\tanh(z_j) \cdot \frac{L_j - 1}{2}\big)$ and encoding the hypercube bijectively as $c = \sum_j i_j \prod_{m < j} L_m$.

#### Object 14: `ResidualVectorQuantizer` (`synop-audio::models`)
- **Location**: `crates/synop-audio/src/models.rs`.
- **Fields**: `num_quantizers`, `codebook_size`, `dim: usize`, `ema_decay: f32`, `codebooks: Vec<Vec<f32>>`, `ema_counts: Vec<Vec<f32>>`.
- **Methods**: `new(...)`, `quantize(&mut self, ctx, x: [N, dim], update_ema: bool) -> ComputeResult<(DenseTensor, Vec<Vec<usize>>, f32)>` (CPU thread-pool parallel nearest-neighbor search per stage + optional EMA codebook update + mean commitment loss), `decode_codes(ctx, codes) -> ComputeResult<DenseTensor>`.
- **FFI Exposure**: `synop_audio_rvq_{new,free,num_quantizers,quantize,decode_codes}` (`SynopAudioRvqHandle`) -> Rust, Python (`synop.audio.ResidualVectorQuantizer`), TypeScript (`audio.ResidualVectorQuantizer`), C99/C++20, C#, Java 23.

#### Object 15: `FsqQuantizer` (`synop-audio::models`)
- **Location**: `crates/synop-audio/src/models.rs`.
- **Fields**: `levels: Vec<usize>` (all $\ge 2$), `basis: Vec<usize>`, `codebook_size: usize`.
- **Methods & Traits**: `new(levels)`, `quantize(ctx, z: [N, D]) -> (quantized, flat_codes)` (multi-core CPU parallel `tanh` + round + mixed-radix index), `decode_codes(ctx, codes) -> [N, D]`; implements parameter-free `Module`.
- **FFI Exposure**: `synop_audio_fsq_{new,free,codebook_size,quantize,decode_codes}` (`SynopAudioFsqHandle`) -> Rust, Python (`synop.audio.FsqQuantizer`), TypeScript (`audio.FsqQuantizer`), C99/C++20, C#, Java 23.

---

### 4.2 Moshi & Kyutai Delayed Streams Modeling (DSM)

- **Paper Citations**:
  - Alexandre Défossez et al. (Kyutai Labs), *"Moshi: a speech-text foundation model for real-time dialogue"*, October 2024, [arXiv:2410.00037](https://arxiv.org/abs/2410.00037).
  - Kyutai Labs, *"Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling"*, September 2025, [arXiv:2509.08753](https://arxiv.org/abs/2509.08753).
- **Core Insight & Mathematics**: Rather than cascading offline VAD $\to$ ASR $\to$ LLM $\to$ TTS, Moshi and DSM align parallel streams on a single frame-synchronous clock (e.g., 12.5 Hz / 80 ms Mimi codec frames) using fixed deterministic offsets:
  - Text tokens are shifted right by $\tau_{\text{text}}$ frames (`text_delay_frames`) relative to semantic audio ($k = 0$), with leading `0..tau_text` padded by `text_pad_id`.
  - Acoustic RVQ codebooks ($k \in \{1, \dots, K-1\}$) are optionally delayed by $\tau_{\text{ac}}$ frames (`acoustic_delay_frames`, Moshi split-delay) relative to semantic codebook $k = 0$, letting the temporal/depth transformer predict semantics before fine acoustics.
  - Total aligned length is $T_{\text{aligned}} = T + \max(\tau_{\text{text}}, \tau_{\text{ac}}\,\mathbb{1}[K > 1])$, guaranteeing exact bijective recovery of the original unpadded streams.

#### Object 16: `DelayedStreamsCodecAdapter` & `AlignedDuplexStreams` (`synop-audio::streaming_tdt`)
- **Location**: `crates/synop-audio/src/streaming_tdt.rs`.
- **`AlignedDuplexStreams` Fields**: `audio_tokens: Vec<u32>` (`[aligned_frames, num_codebooks]`), `text_tokens: Vec<u32>` (`[aligned_frames]`), `original_frames`, `aligned_frames`, `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`.
- **`DelayedStreamsCodecAdapter` Fields**: `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`, `text_pad_id`, `audio_pad_id: u32`.
- **Methods & Invariants**:
  - `new(num_codebooks, text_delay_frames, text_pad_id, audio_pad_id)` & `new_with_acoustic_delay(...)` — requires `num_codebooks >= 1`.
  - `max_delay() -> usize`, `align_streams(audio_tokens, text_tokens) -> ComputeResult<AlignedDuplexStreams>`.
  - `extract_streams(aligned)` & `extract_from_slices(aligned_audio, aligned_text)` — exact lossless round-trip inverse, including edge case $T = 0$.
  - `align_tensors(ctx, audio_tokens, text_tokens)` & `extract_tensors(ctx, aligned_audio, aligned_text)` — `U32` `DenseTensor` wrappers.
  - `pack_joint_frame_tokens(aligned)` & `unpack_joint_frame_tokens(packed)` — packs/unpacks `[T_aligned, 1 + num_codebooks]` single-pass Moshi multi-stream tables `[text_tok, cb_0, ..., cb_{K-1}]`.
- **FFI Exposure**: Rust-native L3 adapter; exposed operationally via `AudioStreamEngine::{align_delayed_duplex_streams, extract_delayed_duplex_streams, pack_delayed_joint_tokens, unpack_delayed_joint_tokens}` in `SynOP-Serve`.

---

### 4.3 Audio LM Post-Training: Multi-Codebook GRPO, On-Policy Distillation (OPD) & DPO

- **Paper Citations**:
  - Zhihong Shao et al., *"DeepSeekMath"* (GRPO, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); *"Understanding R1-Zero-Like Training"* (Dr.GRPO, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Arash Ahmadian et al., *"Back to Basics: Revisiting REINFORCE-Style Optimization..."* (RLOO, [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)).
  - Rishabh Agarwal, Nino Vieillard et al. (Google DeepMind), *"On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"* (GKD/OPD), ICLR 2024, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649).
  - Rafael Rafailov et al., *"Direct Preference Optimization"* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Mohammad Gheshlaghi Azar et al., *"IPO"* ([arXiv:2310.12036](https://arxiv.org/abs/2310.12036)); Yu Meng et al., *"SimPO"* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)).
- **Core Insight & Mathematics**: Speech/Audio LMs generate coupled text tokens and $Q$ hierarchical RVQ codebook streams. Naive token-flat RL either ignores acoustic naturalness or lets fine acoustic codebooks overwhelm semantic updates. SynOP decomposes log-probabilities into `(text, cb_0, ..., cb_{Q-1})`, weights channels explicitly ($w_{\text{text}}, w_0, \dots, w_{Q-1}$, default `[1.0, 0.5, 0.25, 0.25]`), penalizes abnormal audio-to-text speech rates via quadratic span bounds `audio_text_alignment_loss`, and supports cross-modal OPD where a text-only LLM teacher supervises semantic tokens while a frozen acoustic reference anchors RVQ codebooks $1\dots Q-1$ via Reverse KL.

#### Object 17: `AudioLmGrpoTrainer` & `AudioLmGrpoConfig` (`synop-framework::rl`)
- **Location**: `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **`AudioLmGrpoConfig` Fields**: `train: TrainConfig`, `group_size` (`4`), `ppo_epochs` (`1`), `clip_low` (`0.2`), `clip_high` (`0.2`), `kl_beta` (`0.04`), `kl_estimator: KlEstimator` (`K3`), `advantage_kind: GrpoAdvantageKind` (`StandardGrpo`, `DrGrpo`, `Rloo`), `text_weight` (`1.0`), `codebook_weights` (`[1.0, 0.5, 0.25, 0.25]`), `alignment_penalty_weight` (`0.05`), `min_frames_per_tok` (`1.0`), `max_frames_per_tok` (`8.0`).
- **Execution Flow (`train_step`)**: Generates `group_size` `AudioLmRollout` samples per prompt, scores rewards via `RewardFn` (e.g., `negative_wer_reward`, UTMOS, speaker similarity), subtracts `alignment_penalty_weight * audio_text_alignment_loss(spans, min, max)`, normalizes group advantages (`GrpoGroupNormalizer` or `RlooEstimator`), unflatten-splits log-probs via `unflatten_audio_log_probs`, optimizes `rvq_multi_codebook_grpo_loss` across `ppo_epochs`, applies clipped policy step, optionally publishes weights via `WeightSyncPort`, and validates finite metrics.
- **FFI Exposure**: `synop_rl_audio_lm_grpo_trainer_{new,free,step}`, `synop_rl_audio_text_alignment_loss`, `SynopRlAudioLmGrpoConfig` (`176 B`, `align(8)`), `SynopAudioLmGrpoTrainerHandle` -> Rust, Python (`synop.rl.AudioLmGrpoTrainer` + `AudioLmGrpoStepRunner`), TypeScript (`AudioLmGrpoTrainer`), C99/C++20, C# (`SynOP.Rl.AudioLmGrpoTrainer`), Java 23.

#### Object 18: `AudioLmOpdTrainer`, `AudioLmOpdConfig` & `AudioLmOpdMode` (`synop-framework::distill`)
- **Location**: `crates/synop-framework/src/distill/audio_opd.rs`.
- **`AudioLmOpdMode` Variants**:
  - `SpeechToSpeech` — full Audio LM teacher supervising both text and multi-codebook RVQ log-probs via weighted `opd_divergence_loss` (`ReverseKl` default).
  - `TextTeacherToAudioStudent` — cross-modal OPD where a text-only LLM teacher scores `text_ids` while acoustic codebooks are anchored via `ReverseKl` (`acoustic_anchor_weight = 0.2`) to `acoustic_ref: Option<Arc<dyn ReferencePolicy>>` (falling back to cached ref or old log-probs) to preserve speaker identity and voice naturalness.
- **FFI Exposure**: `synop_rl_audio_lm_opd_trainer_{new,free,step}`, `SynopRlAudioLmOpdConfig` (`144 B`, `align(8)`), `SynopAudioLmOpdTrainerHandle` -> Rust, Python (`synop.distill.AudioLmOpdTrainer`), TypeScript (`AudioLmOpdTrainer`), C99/C++20, C#, Java 23.

#### Object 19: `AudioLmDpoTrainer` & `AudioLmDpoConfig` (`synop-framework::alignment`)
- **Location**: `crates/synop-framework/src/alignment/audio_dpo.rs`.
- **`AudioLmDpoConfig` Fields**: `train: TrainConfig`, `beta` (`0.1`, finite `> 0`), `loss_kind: DpoLossKind` (`Sigmoid`/DPO, IPO, cDPO, SimPO), `text_weight` (`1.0`), `codebook_weights` (`[1.0, 0.5, 0.25, 0.25]`), `length_normalize` (`true`).
- **Execution Flow (`train_step`)**: Consumes `PreferencePair<AudioLmRollout>`, computes length-normalized channel-weighted scalar log-probs and exact per-token backprop factors (`weighted_scalar_and_factors`), evaluates `dpo_loss`, distributes gradients across text and RVQ channels, and applies the step while logging `audio_lm_dpo/{loss,accuracy,margin}`.
- **FFI Exposure**: `synop_rl_audio_lm_dpo_trainer_{new,free,step}`, `SynopRlAudioLmDpoConfig` (`128 B`, `align(8)`), `SynopAudioLmDpoTrainerHandle` -> Rust, Python (`synop.alignment.AudioLmDpoTrainer`), TypeScript (`AudioLmDpoTrainer`), C99/C++20, C#, Java 23.

---

### 4.4 `SynOP-Serve` Audio Generation & Real-Time Duplex Streaming Engines

- **Paper Citations**: MusicGen ([arXiv:2306.05284](https://arxiv.org/abs/2306.05284)), VALL-E ([arXiv:2301.02111](https://arxiv.org/abs/2301.02111)), F5-TTS ([arXiv:2410.06885](https://arxiv.org/abs/2410.06885)), Stable Audio Open ([arXiv:2407.14358](https://arxiv.org/abs/2407.14358)), AudioLDM 2 ([arXiv:2308.05734](https://arxiv.org/abs/2308.05734)), Vocos ([arXiv:2306.00814](https://arxiv.org/abs/2306.00814)), HiFi-GAN ([arXiv:2010.05646](https://arxiv.org/abs/2010.05646)), Whisper-Streaming LocalAgreement-n ([arXiv:2307.14743](https://arxiv.org/abs/2307.14743)), Qwen2.5-Omni ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)), Qwen3-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)).

#### Object 20: `UniversalAudioGenEngine` & Audio Generation Primitives (`SynOP-Serve/src/modalities/audio_gen.rs`)
- **Architecture Families (`AudioGenArchFamily`) & 13-Model Catalog (`AudioGenCatalogEntry`)**:
  - `ArMultiCodebookLm` (8 models: `musicgen`, `musicgen_melody`, `bark`, `parler_tts`, `orpheus_tts`, `cosyvoice`, `valle`, `kokoro_ar`) — executes causal attention exclusively through `synop_serve::ComposableKvCache` (unlocking Flash/Paged/AttentionSink/TurboQuant + batched `B=2` CFG).
  - `FlowAudioDiT` (5 models: `stable_audio`, `audioldm2`, `f5_tts`, `kokoro`, `kokoro_flow`) — 1D RoPE + QK-RMSNorm + AdaLN-Zero DiT + optional zero-shot voice-cloning reference prefix mask.
- **Key Functions & Types**:
  - `apply_delay_pattern(codes, pad_token_id)` & `deinterleave_delay_pattern(delayed, num_frames, pad_token_id)` — exact MusicGen/Parler-TTS $K$-codebook diagonal stagger ($T \leftrightarrow T + K - 1$).
  - `sway_time_schedule(num_steps, sway_coef)` — exact F5-TTS Sway Sampling ODE schedule $t(u) = \operatorname{clamp}(u + s(\cos(\frac{\pi}{2}u) - 1 + u), 0, 1)$ for $s \in [-1, 1]$ with exact endpoints $t_0 = 0, t_N = 1$.
  - `AudioVocoderKind` (`Conv1dNeuralCodec` HiFi-GAN/EnCodec transposed conv, `IstftComplexHead` Vocos/ISTFTNet via `istft_ex`, `MelGriffinLim` via `mel_filterbank_ex` + `griffin_lim`).
  - `AudioGenConfig`, `AudioGenRequest`, `AudioGenOutput` (`to_wav_bytes`), `AudioGenTelemetry`, `encode_wav_pcm16`, `pcm_to_wav_bytes`, `interleave_channels`, `extract_log_mel_frames`.
- **FFI Exposure**: External `SynOP-Serve` Rust serving engine (isolated from core crates under `INV-5`).

#### Object 21: `AudioStreamEngine` & Real-Time Duplex Primitives (`SynOP-Serve/src/modalities/audio_stream.rs`)
- **Architecture Families (`AudioStreamArchFamily`) & 11-Model Catalog (`AudioStreamCatalogEntry`)**:
  - `FullDuplexAudioLm` (`moshi`, `moshi_delayed`, `qwen2_5_omni`, `qwen3_omni`) — Temporal + Depth Transformer over `PagedAttentionSink` (`ComposableKvCache`) + `RecurrentStatePool` (`causal_conv1d_silu` + `gated_deltanet_recurrence`).
  - `StreamingConformerRnnt` (`conformer_rnnt`) — causal Conformer + left-context `ComposableKvCache` + streaming RNN-T Predictor/Joiner.
  - `ChunkedWhisperAsr` (`whisper_streaming`) — sliding PCM window + `log_mel_spectrogram` + Whisper Encoder-Decoder + exact `LocalAgreement-2`.
  - `StreamingTtsVocoder` (`kyutai_tts`) — delayed-streams incremental text-to-RVQ codec + causal spectral vocoder + COLA OLA.
  - `UnifiedStreamingTdtAsr` (`parakeet_tdt`, `moonshine_v2`, `qwen3_asr`, `firered_asr`) — composes L3 `ErgodicSlidingWindowEncoder` + `TdtTransducerHead` + L5 `UnifiedAsrStreamController`.
- **Real-Time Primitives**:
  - `AudioChunkRingBuffer` — circular `f32` PCM buffer with overrun tracking and bounded sliding `history_window`.
  - `OverlapAddSynthesizer` — exact Hann Constant-Overlap-Add (COLA) partition of unity (`fade_in[i] + fade_out[i] == 1.0`), onset ramp, and click-free `fade_out_reset()` on barge-in.
  - `StreamingVad` & `StreamingVadConfig` (`VadState::{Silence, SpeechStart, Speaking, EndpointDetected}`, `VadFrameMetrics`) — adaptive background noise floor (`-42 dBFS`, `8 dB` SNR margin), zero-crossing rate `[0.003, 0.45]`, STFT Wiener spectral flatness (`<= 0.62`), `[80 Hz, 4000 Hz]` speech-band ratio (`>= 0.30`), and hangover endpointing.
  - `LocalAgreementBuffer` — exact Macháček et al. LocalAgreement-$n$ longest-common-prefix stabilizer (`insert_hypothesis`, `flush`, `rollback_to`).
  - `checkpoint_session` & `interrupt_and_rollback -> BargeInRollbackReceipt` — stream-ordered atomic CoW barge-in rewinding `ComposableKvCache`, `RecurrentStatePool`, `UnifiedAsrStreamController`, `ErgodicEncoderState`, and `LocalAgreementBuffer` simultaneously while fading out residual PCM tail with zero conversation recomputation.
- **FFI Exposure**: External `SynOP-Serve` Rust serving engine (`INV-5` isolated).

---

## 5. Part III — Physical AI, Robotics VLA, Real-Time Chunking, WAM & Flow Policy RL

### 5.1 FAST — Frequency-Space Action Sequence Tokenization (DCT-II)

- **Paper Citation**: Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, Sergey Levine (Physical Intelligence / UC Berkeley / Stanford), *"FAST: Efficient Action Tokenization for Vision-Language-Action Models"*, RSS 2025, [arXiv:2501.09747](https://arxiv.org/abs/2501.09747).
- **Core Insight & Mathematics**: Naive per-timestep binning of high-frequency (50–200 Hz) robotic trajectories produces highly correlated token sequences whose marginal information approaches zero as control frequency increases, hurting autoregressive VLA training. FAST transforms each action horizon chunk $a_{0:H-1, d}$ into the frequency domain via the **orthonormal Type-II Discrete Cosine Transform (DCT-II)**, concentrating smooth motion energy into low-frequency coefficients, then quantizes via scale $s > 0$:
  $$c_k = \alpha_k \sum_{n=0}^{H-1} a_n \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right), \quad \alpha_0 = \sqrt{\frac{1}{H}}, \quad \alpha_{k>0} = \sqrt{\frac{2}{H}}, \quad q_k = \operatorname{round}(s \cdot c_k) \in \mathbb{Z}$$
  Decoding dequantizes $\hat{c}_k = q_k / s$ and applies the **orthonormal Type-III Inverse DCT (IDCT-III)** $\hat{a}_n = \sum_{k=0}^{H-1} \alpha_k \hat{c}_k \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right)$, yielding exact inversion ($\|\hat{a} - a\|_\infty < 10^{-5}$) on unquantized coefficients.

#### Object 22: `fast_dct_action_encode` (`synop-compute`)
- **Location**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_encode`, CUDA `cuda_fast_dct_action_encode` / `synop_fast_dct_ii`).
- **Signature**: `pub fn fast_dct_action_encode(ctx: &ComputeContext, actions: &DenseTensor, scale: f32) -> ComputeResult<(DenseTensor, DenseTensor)>`.
- **Invariants & Execution**: Validates dense `F32` `[B, H, A]` with non-empty dimensions and finite `scale > 0`. Runs natively on multi-core CPU (`f64` basis accumulation) and CUDA NVRTC (`synop_fast_dct_ii`), returning `(quantized_tokens_i32: [B, H, A] I32, exact_coeffs_f32: [B, H, A] F32)` with clamped `i32` rounding.
- **FFI Exposure (All 7 Languages)**: `synop_fast_dct_action_encode` (`crates/synop-ffi/src/compute/multimodal_frontier.rs`) -> Rust, Python `synop.compute.fast_dct_action_encode`, TypeScript `compute.fastDctActionEncode`, C99/C++20, C# `SynopCompute.FastDctActionEncode`, Java 23 `Compute.fastDctActionEncode`, Go `synop.FastDctActionEncode`.

#### Object 23: `fast_dct_action_decode` (`synop-compute`)
- **Location**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_decode`, CUDA `cuda_fast_dct_action_decode` / `synop_fast_idct_iii`).
- **Signature**: `pub fn fast_dct_action_decode(ctx: &ComputeContext, tokens: &DenseTensor, scale: f32) -> ComputeResult<DenseTensor>`.
- **Invariants & Execution**: Accepts dense `[B, H, A]` in either `ScalarDType::I32` (quantized spectral bins) or `ScalarDType::F32` (continuous coefficients; `scale = 1.0` recovers exact round-trip), returning reconstructed continuous trajectories `[B, H, A]` (`F32`) on CPU or CUDA.
- **FFI Exposure (All 7 Languages)**: `synop_fast_dct_action_decode` -> Rust, Python, TypeScript, C99/C++20, C#, Java 23, Go.

---

### 5.2 Real-Time Chunking (RTC) Prefix Inpainting

- **Paper Citation**: Physical Intelligence, *"Real-Time Execution of Action Chunking Flow Policies"* (RTC), NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339).
- **Core Insight & Mathematics**: Asynchronous action-chunk execution overlaps policy inference of chunk $k+1$ with physical execution of chunk $k$. Because $d$ timesteps elapse during inference, naive chunk replacement introduces abrupt acceleration discontinuities (jerk spikes) at chunk seams. RTC freezes the already-committed prefix $0 \le t < L_{\text{pre}}$ bit-identically and smoothly transitions over the inference delay window $L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H)$ using a strictly decreasing normalized exponential soft mask:
  $$w_{\text{prev}}(t) = \begin{cases} 1, & 0 \le t < L_{\text{pre}}, \\ \dfrac{e^{-\lambda u_t} - e^{-\lambda}}{1 - e^{-\lambda}}, & u_t = \dfrac{t - L_{\text{pre}} + 1}{W_{\text{trans}} + 1}, \; L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H), \\ 0, & \text{otherwise}, \end{cases}$$
  producing $a_{\text{out}}[t] = w_{\text{prev}}(t)\, a_{\text{prev}}[t] + (1 - w_{\text{prev}}(t))\, a_{\text{prop}}[t]$.

#### Object 24: `RtcChunkStitcher` (`synop-nn::looped_diffusion_mobius`)
- **Location**: `crates/synop-nn/src/looped_diffusion_mobius.rs`.
- **Methods & Invariants**:
  - `soft_mask_weights(horizon, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — validates `horizon > 0`, `committed_prefix_len <= horizon`, finite `soft_mask_decay > 0`; falls back gracefully to linear `1.0 - u` when `1 - exp(-decay) <= 1e-6`.
  - `blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon, action_dim, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — validates exact slice lengths `horizon * action_dim`, rejects any non-finite (`NaN`/`Inf`) value in either chunk, copies `0..committed_prefix_len` **bit-identically** from `prev_chunk`, blends the transition zone, and copies remaining suffix steps **bit-identically** from `proposed_chunk`.
  - `build_rtc_training_prefix_mask(horizon, simulated_delay) -> Vec<f32>` — builds Training-Time RTC binary conditioning masks (`1.0` on frozen prefix `0..simulated_delay.min(horizon)`, `0.0` on predicted suffix).
- **FFI Exposure (All 7 Languages)**: `synop_rtc_blend_prefix_inpaint` (`crates/synop-ffi/src/nn/looped_diffusion.rs`) -> Rust, Python `synop.nn.rtc_blend_prefix_inpaint`, TypeScript `nn.rtcBlendPrefixInpaint`, C99/C++20 `synop::nn::rtc_blend_prefix_inpaint`, C# `NnUtils.RtcBlendPrefixInpaint`, Java 23 `Nn.rtcBlendPrefixInpaint`, Go `synop.RtcBlendPrefixInpaint`.

---

### 5.3 Action-Conditioned Latent World Models & Continuous Control Heads

- **Paper Citations**:
  - Danijar Hafner et al., *"Mastering Diverse Domains through World Models"* (DreamerV3, [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)); Mahmoud Assran et al., *"V-JEPA 2"* ([arXiv:2506.09985](https://arxiv.org/abs/2506.09985)).
  - Physical Intelligence, *$\pi_0$* ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)) & *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)); Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Moo Jin Kim et al., *OpenVLA* ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)) & *OpenVLA-OFT* ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)).
- **Core Insight & Mathematics**: Latent World Action Models roll out $z_{t+1} = f_\theta(z_t, a_t, c)$ in compact latent space (avoiding pixel-space error accumulation), while continuous VLA heads unify direct L1/MSE action-chunk regression (ACT / OpenVLA-OFT) and Rectified Flow velocity fields $v_\theta(a_\tau, \tau, c)$ integrated from Gaussian noise $a_1 \sim \mathcal{N}(0, I)$ to clean actions $a_0$ ($\pi_0$ / GR00T N1).

#### Object 25: `ActionConditionedDynamics` & `ActionConditionedDynamicsConfig` (`synop-nn::world_physical`)
- **Location**: `crates/synop-nn/src/world_physical.rs`.
- **Fields**: `d_latent`, `d_action`, `d_cond: usize`; `action_in`, `action_out: Linear` (`Linear -> SiLU -> Linear` action encoder); `dit_block: ConditionedDiTBlock` (AdaLN-Zero DiT transition); `reward_head: Option<Linear>` (pooled scalar reward/continuation predictor on `PORT_REWARD = "reward"`).
- **Methods & Traits**: `new(ctx, cfg, rng)`, `step_dynamics_with_overlay(ctx, latent: [B, S, D_latent], action: [B, D_action] | [B, H, D_action], extra_cond, encoder_kv, position_ids, prefix, overlay) -> (z_next, Option<reward>)` (automatically mean-pools 3D action chunks across horizon `H`). Implements `Module` and `PortModule` (`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, optional `"reward"`).
- **FFI Exposure**: `synop_nn_action_dynamics_{new,free,step}` (`crates/synop-ffi/src/nn/world_data.rs`, `SynopNnActionDynamicsHandle`) -> Rust, Python (`synop.nn.ActionConditionedDynamics`), TypeScript, C99/C++20, C# (`ActionConditionedDynamics`), Java 23.

#### Object 26: `ContinuousActionHead`, `ActionHeadMode` & `ActionSafetyConfig` (`synop-nn::world_physical`)
- **Location**: `crates/synop-nn/src/world_physical.rs`.
- **Enums & Safety Config**:
  - `ActionHeadMode::{DirectRegression, FlowVelocity}`.
  - `ActionSafetyConfig`: `min_bounds: Vec<f32>`, `max_bounds: Vec<f32>`, `max_delta_per_step: Option<Vec<f32>>`, `enforce_finite: bool`; `symmetric(action_dim, limit, max_delta)`, `validate(action_dim)`, `enforce_on_chunk(ctx, raw_chunk, prev_proprio)` — enforces **mandatory `GATE-07` `F32`/`F64` dtype check** (rejecting BF16/FP16/INT8 actuator outputs), immediate `NaN`/`Inf` rejection, sequential slew-rate clamping anchored to `prev_proprio`, and hard per-DoF workspace bounds.
- **Methods & Traits**:
  - `forward_action_with_overlay(...)` — in `DirectRegression` mode outputs safety-enforced `[B, H, D_action]`; in `FlowVelocity` mode predicts raw velocity $v_\theta(x_t, t, c)$.
  - `denoise_action_chunk(ctx, scheduler, cond, prev_proprio, num_steps, seed, counter, prefix, overlay)` — runs full `num_steps` Rectified Flow / Diffusion integration from deterministic Layer 0 `Philox4x32` Gaussian noise and enforces `ActionSafetyConfig` on the final chunk.
  - Implements `Module` and `PortModule` (full `ParamOverlay` LoRA support).
- **FFI Exposure**: `synop_nn_action_head_{new,free,forward}` (`crates/synop-ffi/src/nn/world_data.rs`, `SynopNnActionHeadHandle`) and Layer 4 `synop_model_action_safety_bounds_{new,free,clamp}` (`crates/synop-ffi/src/model/multimodal.rs`) -> Rust, Python (`synop.nn.ContinuousActionHead`), TypeScript, C99/C++20, C#, Java 23.

---

### 5.4 Asynchronous Dual-System S2 VLM <-> S1 High-Frequency Control Runtime

- **Paper Citations**:
  - NVIDIA Research, *"GR00T N1: An Open Foundation Model for Generalist Humanoid Robots"*, March 2025, [arXiv:2503.14734](https://arxiv.org/abs/2503.14734).
  - Figure AI, *"Helix: A Vision-Language-Action Model for Generalist Humanoid Control"*, Technical Publication, February 2025.
  - Mustafa Shukor et al. (Hugging Face & Sorbonne Univ.), *"SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics"*, June 2025, [arXiv:2506.01844](https://arxiv.org/abs/2506.01844).
  - Shanghai AI Laboratory, *"Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation"* (`InternVLA-N1` / DualVLN, [arXiv:2512.08186](https://arxiv.org/abs/2512.08186)) & *"InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy"* ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)).
  - Physical Intelligence, *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)) + *RTC* ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)).
- **Core Insight & Mathematics**: Humanoid and agile mobile manipulation decouple semantic reasoning (**System 2**: 2–9 Hz VLM/VLN publishing latent goals and subtask tags) from reactive visuomotor execution (**System 1**: 50–200 Hz Flow/Diffusion policy running at 5–20 ms ticks without waiting on System 2). Safety requires strict monotonic plan epochs, real-time RTC chunk stitching, stale-plan watchdog damping ($a_t = \gamma_{\text{damp}} a_{t-1}$ when `now_ms - issued_at_ms > max_stale_ms`), chunk-underrun damping, hard per-tick magnitude/slew clamping, and instantaneous zero-torque/zero-velocity emergency stop.

#### Object 27: `AsyncDualSystemCoordinator`, `ActionSafetySpec`, `RtcChunkConfig` & `System2LatentPlan` (`synop-serve`)
- **Location**: `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **Structs**:
  - `ActionSafetySpec` (`action_dim: usize`, `max_abs_action: f32`, `max_delta_per_tick: f32`, `emergency_stop: bool`; `validate()`).
  - `RtcChunkConfig` (`chunk_horizon`, `committed_prefix_len`, `inference_delay_steps: usize`, `soft_mask_decay: f32`; `validate()`).
  - `System2LatentPlan` (`epoch: u64`, `issued_at_ms: f64`, `latent_goal: Vec<f32>`, `subtask_tag: String`).
  - `DualSystemTickOutput` (`action: Vec<f32>`, `active_plan_epoch`, `plan_age_ms`, `stale_plan_fallback`, `emergency_stopped`, `clamped_by_safety`, `chunk_step_idx`, `tick_jitter_ms`).
  - `DualSystemTelemetry` (`total_ticks`, `system2_plans_published`, `system1_chunks_stitched`, `rtc_prefix_steps_preserved`, `rtc_transition_steps_blended`, `stale_plan_ticks`, `safety_clamp_events`, `emergency_stop_ticks`, `max_tick_jitter_ms`, `mean_tick_jitter_ms`).
- **Methods & Real-Time Guarantees**:
  - `new(safety, rtc_config, nominal_tick_ms, max_stale_ms)` & `with_stale_damping(factor)` (`DEFAULT_STALE_DAMPING = 0.85`).
  - `publish_system2_plan(plan)` — enforces strictly increasing `epoch`, monotonically non-decreasing `issued_at_ms`, and finite non-empty `latent_goal`.
  - `submit_system1_chunk(plan_epoch, raw_chunk, now_ms)` — stitches new chunk onto unexecuted tail of `active_chunk`: preserves `0..committed_prefix_len` identically, blends `committed_prefix_len..committed_prefix_len + inference_delay_steps` with $w_{\text{old}} = \exp(-\lambda k)$, and clamps every step sequentially against `ActionSafetySpec`.
  - `control_tick(now_ms) -> ServeResult<DualSystemTickOutput>` — rejects non-monotonic timestamps, measures tick jitter `|dt - nominal_tick_ms|`, enforces priority safety hierarchy: (1) immediate zero vector on `emergency_stop`, (2) multiplicative velocity damping (`stale_damping_factor`) when no plan exists or `plan_age_ms > max_stale_ms`, (3) chunk underrun damping if S1 chunk exhausts, and (4) final `clamp_action_step` enforcing `|a_t - a_{t-1}| <= max_delta_per_tick` and `|a_t| <= max_abs_action`.
- **FFI Exposure**: Rust-native Layer 5 pure-inference coordinator (`INV-5`); wired per-session inside `SynOP-Serve::modalities::vla::UniversalVlaEngine`.

---

### 5.5 Robotics & Flow Policy Reinforcement Learning: ReinFlow, Flow Q-Learning (FQL) & Action-Chunk PPO

#### 5.5.1 ReinFlow — Online RL for Flow Matching Policies
- **Paper Citation**: Tonghe Zhang, Chao Yu, Sichang Su, Yu Wang (CMU / Tsinghua / UT Austin), *"ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning"*, NeurIPS 2025, [arXiv:2505.22094](https://arxiv.org/abs/2505.22094).
- **Core Insight & Mathematics**: Deterministic ODE flow trajectories lack tractable action likelihoods and suffer exploration collapse in online RL. ReinFlow injects learnable bounded per-step exploration noise $\sigma_{k,d} = \exp(\log \sigma_{k,d})$ into each of the $K$ denoising transitions, turning the flow path into a discrete-time Gaussian Markov chain with exact closed-form trajectory log-likelihood and joint differential entropy:
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \sum_{d=0}^{D-1} -\frac{1}{2}\!\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right), \quad H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1}\!\left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right)$$
  Optimizing the clipped PPO/GRPO surrogate $\mathcal{L} = -\min(r A, \operatorname{clip}(r) A) - c_H H(\pi_\theta) + \beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ yields exact analytical gradients w.r.t. both flow means $\mu_{k,d}$ and noise scales $\log\sigma_{k,d}$:
  $$\frac{\partial \log \pi_\theta}{\partial \mu_{k,d}} = \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \log \pi_\theta}{\partial \log\sigma_{k,d}} = \frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1$$

##### Object 28: `ReinFlowTrainer`, `ReinFlowConfig`, `reinflow_gaussian_log_prob` & `reinflow_step_loss` (`synop-framework::rl`)
- **Location**: `crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`.
- **Types**: `ReinFlowConfig` (`clip_low = 0.2`, `clip_high = 0.2`, `entropy_coef = 0.01`, `kl_beta = 0.02`, `kl_estimator = KlEstimator::K3`, `min_log_sigma = -10.0`, `max_log_sigma = 2.0`, `use_dr_grpo = false`), `ReinFlowTrajectoryInput<'a>`, `ReinFlowStepOutput`, `ReinFlowGroupReport`, `ReinFlowTrainer`.
- **Functions & Methods**:
  - `reinflow_gaussian_log_prob(mu, log_sigma, next_actions) -> (total_lp, per_step_lps)`.
  - `reinflow_step_loss(mu, log_sigma, next_actions, old_log_prob, advantage, ref_log_prob, cfg) -> ReinFlowStepOutput` — clamps `log_ratio` to `[-20, 20]` to prevent overflow, computes exact analytical `d_mu` and `d_log_sigma` (subtracting `entropy_coef` from `d_log_sigma`), and supports Schulman `K1`/`K2`/`K3` reference KL.
  - `ReinFlowTrainer::{new, with_callback, step_trajectory, step_group, reset_telemetry}` — `step_group` performs GRPO or Dr.GRPO group-relative normalization across trajectories sharing `group_id` and scales item gradients by $1 / B$.
- **Invariants**: Rejects `log_sigma` outside `[min_log_sigma, max_log_sigma]` (globally bounded to `[-20.0, 10.0]`), prevents $\sigma \to 0$ singularity or overflow, and validates all gradients and metrics for finiteness.
- **FFI Exposure (All 7 Languages)**: `synop_reinflow_step_loss` (`crates/synop-ffi/src/rl/multimodal_training.rs`) with size-locked PODs `SynopReinFlowConfig` (`56 B`, `align(8)`) and `SynopReinFlowResult` (`64 B`, `align(8)`) -> Rust, Python `synop.rl.reinflow_step_loss`, TypeScript `rl.reinflowStepLoss`, C99/C++20 `synop::rl::reinflow_step_loss`, C# `RlOps.ReinFlowStepLoss`, Java 23 `Rl.reinFlowStepLoss`, Go `synop.ReinFlowStepLoss`.

#### 5.5.2 Flow Q-Learning (FQL) — Zero-BPTT Offline & Online Flow RL
- **Paper Citation**: Seohong Park, Qiyang Li, Sergey Levine (UC Berkeley), *"Flow Q-Learning"*, ICML 2025, [arXiv:2502.02538](https://arxiv.org/abs/2502.02538).
- **Core Insight & Mathematics**: Backpropagating Q-function gradients through $K$-step iterative flow ODE solvers causes severe gradient explosion/vanishing (BPTT instability). FQL decouples multi-step expressiveness from single-step RL optimization via three coupled losses with **zero ODE backpropagation**:
  $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\big\|v_\theta(a_t, s, t) - (a_1 - a_0)\big\|_2^2, \qquad \mathcal{L}_Q = \Big(Q_\psi(s, a) - \big(r + \gamma(1 - d) Q_{\bar{\psi}}(s', a')\big)\Big)^2$$
  $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{1\text{step}}) + \frac{\alpha_{\text{distill}}}{D}\big\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\big\|_2^2$$
  yielding exact closed-form gradients `d_v_pred`, `d_q_pred`, and `d_a_1step = actor_weight * (-d_q_da + alpha_distill * (2 / D) * (a_1step - a_flow_sg))`.

##### Object 29: `FlowQlearningTrainer`, `FlowQlearningConfig`, `flow_bc_interpolant` & `fql_step` (`synop-framework::rl`)
- **Location**: `crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`.
- **Types**: `FlowQlearningConfig` (`gamma = 0.99`, `alpha_distill = 10.0`, `bc_weight = 1.0`, `critic_weight = 1.0`, `actor_weight = 1.0`), `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `FlowQlearningTrainer`.
- **Functions & Methods**:
  - `flow_bc_interpolant(a0_noise, a1_data, t) -> FrameworkResult<Vec<f64>>` — validates `t in [0, 1]` and computes linear rectified-flow interpolant $(1 - t) a_0 + t a_1$.
  - `fql_step(input, cfg) -> FrameworkResult<FqlStepOutput>` — evaluates all 3 terms and returns exact analytical `(d_v_pred, d_q_pred, d_a_1step)` plus `td_target`, `td_error`, `distill_mse`, and structured `fql/*` metrics.
  - `FlowQlearningTrainer::{new, with_callback, step_fql, step_fql_batch, reset_telemetry}` — tracks running mean BC, critic, actor, distillation MSE, and Q-values across batches.
- **FFI Exposure (All 7 Languages)**: `synop_fql_step` (`crates/synop-ffi/src/rl/multimodal_training.rs`) with size-locked PODs `SynopFqlConfig` (`40 B`, `align(8)`) and `SynopFqlResult` (`64 B`, `align(8)`) -> Rust, Python `synop.rl.fql_step`, TypeScript `rl.fqlStep`, C99/C++20 `synop::rl::fql_step`, C# `RlOps.FqlStep`, Java 23 `Rl.fqlStep`, Go `synop.FqlStep`.

#### 5.5.3 Action-Chunk PPO with Safety Clamping & Dyna/WAM Imagination
- **Paper Citations**: John Schulman et al., *"Proximal Policy Optimization Algorithms"* ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)); Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Danijar Hafner et al., *DreamerV3* ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104)).

##### Object 30: `RoboticsChunkPpoTrainer`, `RoboticsChunkPpoConfig` & `clamp_action_chunk_safe` (`synop-framework::rl`)
- **Location**: `crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`.
- **`clamp_action_chunk_safe(raw_chunk, horizon, action_dim, low, high, max_delta) -> FrameworkResult<(Vec<f32>, u32)>`**: Rejects any non-finite input, enforces joint position bounds `[low[d], high[d]]`, enforces consecutive slew-rate limit `|a[t,d] - a[t-1,d]| <= max_delta`, and counts exact violations for reward shaping.
- **`RoboticsChunkPpoConfig` Fields**: `train: TrainConfig`, `rollout_chunks` (`16`), `ppo_epochs` (`4`), `gamma` (`0.99`), `gae_lambda` (`0.95`), `clip_range` (`0.2`), `vf_coef` (`0.5`), `entropy_coef` (`0.005`), `kl_beta` (`0.05`, pretrained VLA/BC anchor), `kl_estimator` (`K3`), `safety_penalty_coef` (`0.1`), `enforce_safety_bounds` (`true`), `imagination_horizon` (`0`), `imagined_loss_weight` (`0.5`).
- **`RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`**: Collects receding-horizon action chunks, re-evaluates exact log-probs when safety clamping modifies raw actions, shapes rewards (`raw_rew - safety_penalty_coef * violations`), computes GAE on real chunks plus segmented GAE on optional Dyna/WAM synthetic rollouts (`ChunkWorldImaginer`), mixes real and imagined policy gradients with normalized weighting $1 / (1 + w_{\text{imag}})$, anchors to pretrained BC/VLA reference log-probs, and synchronizes weights via `WeightSyncPort`.
- **FFI Exposure**: Rust-native generic Layer 6 trainer (`ActionChunkPolicy`, `ActionChunkEnv`, `ChunkWorldImaginer` SPI traits).

---

### 5.6 `SynOP-Serve` Universal Robotics VLA Serving Engine

- **Paper Citations**: $\pi_0$ ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)), $\pi_{0.5}$ ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)), FAST ([arXiv:2501.09747](https://arxiv.org/abs/2501.09747)), RTC ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)), GR00T N1 ([arXiv:2503.14734](https://arxiv.org/abs/2503.14734)), Helix (Figure AI 2025), SmolVLA ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844)), InternVLA-N1 ([arXiv:2512.08186](https://arxiv.org/abs/2512.08186)), InternVLA-M1 ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)), RDT-1B ([arXiv:2410.07864](https://arxiv.org/abs/2410.07864)), CogACT ([arXiv:2411.19650](https://arxiv.org/abs/2411.19650)), OpenVLA ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)), OpenVLA-OFT ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)), RT-2 ([arXiv:2307.15818](https://arxiv.org/abs/2307.15818)), Octo ([arXiv:2405.12213](https://arxiv.org/abs/2405.12213)), ACT ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)).

#### Object 31: `UniversalVlaEngine` & Robotics VLA Components (`SynOP-Serve/src/modalities/vla.rs`)
- **Architecture Families (`VlaArchFamily`) & 14-Model Catalog (`VlaCatalogEntry`)**:
  - `FlowMatchingExpert` (11 models: `pi0`, `pi0_5`, `pi0_5_fast_rtc`, `gr00t_n1`, `groot_n1_async`, `helix`, `internvla_n1`, `internvla_m1`, `smolvla`, `rdt_1b`, `cogact`) — SigLIP/ViT multi-camera patch encoder (`SiglipVisionEncoder`) + `ProprioEncoder` + shared `UniversalLlmEngine` KV-cached VLM backbone + `FlowActionExpert` (AdaLN-Zero cross-attention Transformer + Rectified Flow Euler ODE from `NoiseFlowScheduler`).
  - `DiscreteActionToken` (3 models: `openvla`, `rt2`, `octo`) — VLM constrained by 1-bit `GrammarBitmaskFsm` (`synop_serve::compile_action_chunk_fsm`) mathematically forcing emission of valid 256-bin discrete action tokens for `horizon * action_dim` steps followed by EOS, then dequantized via `ActionNormStats` (`quantize_bin`, `dequantize_bin`, `dequantize_tokens`, `normalize_continuous_dim`, `unnormalize_chunk`).
- **Closed-Loop Real-Time Subsystems**:
  - `TemporalEnsembler` — exact ACT/OpenVLA/$\pi_0$ exponential temporal ensembling $w(\text{age}) = e^{-k \cdot \text{age}} / \sum_j e^{-k \cdot \text{age}_j}$ across overlapping action chunks, backed by Layer 4 `ControlWindowSlot`.
  - `enforce_action_safety` — 4-stage safety barrier: (1) immediate NaN/Inf emergency-stop fallback holding last known safe command, (2) Layer 4 `ActionSafetyBounds` via `ActionConstraintMode::ContinuousSafetyBounds`, (3) optional 2nd-order jerk/acceleration limiting (`max_accel_per_step`), and (4) per-DoF velocity limiting (`max_delta_per_step`).
  - **Integrated Frontier Hooks**: `encode_action_chunk_fast_dct`, `decode_action_chunk_fast_dct`, `stitch_rtc_action_chunk`, `build_rtc_training_prefix_mask`, `init_dual_system_coordinator`, `init_default_dual_system_coordinator` (auto-configures `5.0 ms` / 200 Hz for `helix`, `8.33 ms` / 120 Hz for `groot_n1_async`, `20.0 ms` / 50 Hz for `pi0_5_fast_rtc` & `internvla_n1`), `publish_system2_vlm_plan`, `submit_system1_rtc_chunk`, `step_system1_control_tick`, `set_dual_system_emergency_stop`, `dual_system_telemetry`.
  - **WAM / MPC & Live RL Hooks**: `propose_action_candidates` (zero-recomputation CoW KV fork via `UniversalLlmEngine::fork_sequence` for Best-of-N / MPC world-model scoring) and `LiveActionChunkAdapter` online policy update methods (`predict_action_chunk_with_logprob`, `evaluate_action_chunk_logprob`, `update_live_action_adapter`, `apply_action_chunk_grad_step`).
- **FFI Exposure**: External `SynOP-Serve` Rust serving engine (`INV-5` isolated).

---

## 6. Complete Cross-Language FFI & POD Verification Matrix

SynOP exposes its Layer 1, Layer 3, Layer 4, and Layer 6 speech/audio and robotics primitives through `crates/synop-ffi` (`libsynop_ffi`, guarded by `ffi_guard` panic firewall, `1032 B` `!needs_drop` TLS `ErrorSlot`, and 4-tier POD size assertions).

### 6.1 Direct 7-Language Frontier Primitives (Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go 1.22+)

| Layer | Rust Core Object | C99 ABI Symbol (`libsynop_ffi`) | Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | C# / .NET 8 (`SynOP.*`) | Java 23 Panama (`rs.synop.*`) | Go 1.22+ (`synop.*`) |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| L1 | `tdt_transducer_forward_loss` | `synop_tdt_transducer_forward_loss` | `compute.tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| L1 | `tdt_greedy_decode` | `synop_tdt_greedy_decode` | `compute.tdt_greedy_decode` | `compute.tdtGreedyDecode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| L1 | `fast_dct_action_encode` | `synop_fast_dct_action_encode` | `compute.fast_dct_action_encode` | `compute.fastDctActionEncode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| L1 | `fast_dct_action_decode` | `synop_fast_dct_action_decode` | `compute.fast_dct_action_decode` | `compute.fastDctActionDecode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| L3 | `RtcChunkStitcher::blend_prefix_inpaint` | `synop_rtc_blend_prefix_inpaint` | `nn.rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| L6 | `negative_wer_reward` | `synop_negative_wer_reward` | `rl.negative_wer_reward` | `rl.negativeWerReward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| L6 | `reinflow_step_loss` | `synop_reinflow_step_loss` | `rl.reinflow_step_loss` | `rl.reinflowStepLoss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| L6 | `fql_step` | `synop_fql_step` | `rl.fql_step` | `rl.fqlStep` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 6.2 Core Audio, World/Physical NN & Trainer FFI Handles + Size-Locked PODs

| Category | Rust Core Object(s) | C99 ABI Export(s) | POD / Handle Size | Language Coverage |
| :--- | :--- | :--- | :---: | :--- |
| L1 CTC / RNN-T | `ctc_loss_fwd_bwd`, `rnnt_loss_fwd_bwd` | `synop_compute_ctc_loss_fwd_bwd`, `synop_audio_rnnt_loss_fwd_bwd` | Tensor Handle | Rust, Py, TS, C/C++, C#, Java 23 (Go via C99 ABI) |
| L1 Audio DSP | 24 spectral/DSP kernels (`stft_ex`, `griffin_lim`, `mfcc`, `spec_augment_batch`, ...) | `synop_audio_*` (`synop_c_audio.h`) | `SynopAudioStftConfig` (`20 B`), `SynopAudioCatalog` (`72 B`) | Rust, Py, TS, C/C++, C#, Java 23 (Go via C99 ABI) |
| L3 Audio Models & Frontends | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer`, `FsqQuantizer`, 10 frontends | `synop_audio_{conformer_block,rnnt_model,rvq,fsq,...}_*` | Opaque 8B Handles | Rust, Py, TS, C/C++, C#, Java 23 (Go via C99 ABI) |
| L3/L4 Physical Control | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyBounds` | `synop_nn_action_dynamics_*`, `synop_nn_action_head_*`, `synop_model_action_safety_bounds_*` | Opaque 8B Handles | Rust, Py, TS, C/C++, C#, Java 23 (Go via C99 ABI) |
| L6 Audio Trainers | `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`, `audio_text_alignment_loss` | `synop_rl_audio_lm_{grpo,dpo,opd}_trainer_*`, `synop_rl_audio_text_alignment_loss` | `176 B` / `128 B` / `144 B` / `32 B` PODs | Rust, Py, TS, C/C++, C#, Java 23 (Go via C99 ABI) |
| L6 Robotics RL PODs | `ReinFlowConfig`/`Result`, `FlowQlearningConfig`/`Result` | `synop_reinflow_step_loss`, `synop_fql_step` | `56 B` / `64 B` / `40 B` / `64 B` PODs | All 7 Languages |
| Rust-Native Orchestrators | `TdtTransducerHead`, `ErgodicSlidingWindowEncoder`, `DelayedStreamsCodecAdapter`, `UnifiedAsrStreamController`, `AsyncDualSystemCoordinator`, `OfflineStreamingConsistencyTrainer`, `RoboticsChunkPpoTrainer`, `SynOP-Serve` engines | Rust crate APIs (`synop_audio`, `synop_serve`, `synop_framework`, `synop_llm_serve`) | Zero-overhead native Rust | Rust (and `SynOP-Serve` binary/service layer) |

---

:::details Verification & Architectural Invariants Checklist
- **Layer Isolation (`INV-5`)**: `crates/synop-serve/src/exec/multimodal_runtime.rs` imports zero symbols from Layer 6 (`synop-framework`) and contains zero training loops or optimizers.
- **Actuator Numeric Precision (`GATE-07`)**: Both `ContinuousActionHead::ActionSafetyConfig::enforce_on_chunk` (`synop-nn`) and `UniversalVlaEngine::enforce_action_safety` (`SynOP-Serve`) mandate `F32`/`F64` precision and reject or emergency-stop on any non-finite (`NaN`/`Inf`) actuator command.
- **Bounded Streaming Memory**: `ErgodicSlidingWindowEncoder` trims and shrinks `k_ring`/`v_ring` to `<= window_size * d_model`; `AsrStreamSession` caps `frame_buffer` to `<= ergodic_window_frames` in `StreamingLowLatency` mode; `AudioStreamEngine` pairs `PagedAttentionSink` eviction with atomic CoW barge-in rollback.
- **Deterministic Reproducibility**: `griffin_lim`, `spec_augment`, `spec_augment_batch`, `ContinuousActionHead::denoise_action_chunk`, and `FlowActionExpert::denoise_action_chunk` derive stochasticity exclusively from deterministic `Philox4x32` or `SplitMix64` PRNG streams.
:::
