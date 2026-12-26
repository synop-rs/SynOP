# 제4권: 음성 인식(ASR), 실시간 풀듀플렉스 오디오 및 피지컬 AI / 로보틱스 VLA·WAM

:::tldr
- **범위 (SynOP 논문-구현 객체 레퍼런스 백과사전 제4권)** | **음성 인식(ASR)**, **신경 오디오 코덱·풀듀플렉스 스트리밍 오디오**, 그리고 **피지컬 AI / 로보틱스 VLA·실시간 청킹(RTC)·월드 액션 모델(WAM)·플로우 정책 강화학습** 분야의 **검증된 논문 및 기술 보고서 59편**을 Layer 1·3·5·6 및 외부 `SynOP-Serve`에 구현된 모든 Rust `struct`, `enum`, `trait`, `fn` 객체와 1:1로 매핑합니다.
- **계층 분리 아키텍처** | 모델 비의존적 DSP·정렬 격자·스펙트럼 액션 코덱은 Layer 1(`synop-compute`), 신경 음성·코덱·물리 제어 블록은 Layer 3(`synop-audio`, `synop-nn`), 학습 코드가 완전히 격리된 순수 추론 스트리밍 ASR 및 듀얼 시스템 로보틱스 코디네이터는 Layer 5(`synop-serve`, `INV-5`), 증류·선호도 정렬·강화학습 트레이너는 Layer 6(`synop-framework`), 구체적 HuggingFace/LeRobot 체크포인트 카탈로그는 외부 `SynOP-Serve`가 소유합니다.
- **실시간·안전성 불변량** | 무한 스트림에서 상수 $O(W)$ 에르고딕 슬라이딩 윈도우 메모리, 재계산 없는 CoW(Copy-on-Write) 바지인(Barge-In) 롤백, `GATE-07` FP32/FP64 액추에이터 정밀도 강제, 비유한(`NaN`/`Inf`) 비상 정지, 관절 범위·속도·저크 클램핑, 그리고 `libsynop_ffi` 기반 다국어 ABI 노출을 보장합니다.
:::

---

## 1. 종단간 아키텍처: 통합 스트리밍 ASR 및 듀얼 시스템 200 Hz 로보틱스 제어

SynOP은 저지연 풀듀플렉스 음성 파이프라인과 고주파 폐루프 로보틱스 제어를 동일한 계층형 기판 위에서 통합합니다. 두 도메인 모두 무한 입력 스트림에서의 유한 메모리 경계, 불연속 이벤트(사용자 발화 끼어들기 또는 계획 지연) 시 결정론적 안전 폴백, 그리고 고속 내부 루프와 저속 전역 추론·사후 학습 간의 명확한 분리를 공유합니다.

```mermaid
flowchart LR
    subgraph ASR["통합 스트리밍 ASR 및 풀듀플렉스 오디오 파이프라인"]
        PCM["PCM 오디오 스트림 (16-24 kHz)"] --> RING["AudioChunkRingBuffer 및 StreamingVad (RMS, ZCR, Flatness)"]
        RING --> FRONT["LogMelFrontend / STFT (synop-audio)"]
        FRONT --> ERG["ErgodicSlidingWindowEncoder (상수 O(W) RoPE 링 버퍼)"]
        ERG --> TDT["TdtTransducerHead (tdt_greedy_decode 프레임 스킵)"]
        TDT --> CTRL["UnifiedAsrStreamController (AsrExecutionMode 전환 및 CoW 바지인)"]
        CTRL --> DSM["DelayedStreamsCodecAdapter (Moshi / Kyutai RVQ + 텍스트 지연)"]
        DSM --> VOC["OverlapAddSynthesizer / Vocoder (Hann COLA PCM)"]
    end

    subgraph VLA["비동기 듀얼 시스템 S2 VLM - S1 200 Hz RTC 로보틱스 루프"]
        CAM["멀티카메라 RGB + 명령어"] --> S2["System 2 VLM (7-9 Hz 잠재 계획)"]
        S2 --> COORD["AsyncDualSystemCoordinator (지연 감시 + 에포크 잠금)"]
        PROP["고유수용감각 상태 (50-200 Hz)"] --> S1["System 1 FlowActionExpert / ContinuousActionHead"]
        COORD --> S1
        S1 --> DCT["fast_dct_action_decode (FAST 정규직교 IDCT-III)"]
        DCT --> RTC["RtcChunkStitcher (확정 프리픽스 + 지수 소프트 마스크)"]
        RTC --> SAFE["ActionSafetySpec 및 GATE-07 클램프 (범위 + 슬루 + 비상정지)"]
        SAFE --> ACT["로봇 액추에이터 (5 ms 틱 출력 + 텔레메트리)"]
    end

    subgraph POST["Layer 6 사후 학습 및 7개 언어 FFI 기반"]
        L6A["오디오 증류 / 정렬 / RL (OfflineStreamingConsistency, AudioLmOpd, AudioLmDpo, AudioLmGrpo + -WER)"]
        L6R["로보틱스 RL (ReinFlow SDE, FlowQlearning FQL, RoboticsChunkPpo + WAM)"]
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

## 2. 검증된 연구 논문 마스터 색인 (59편)

아래의 모든 인용은 1차 출판 기록을 통해 제목·저자/기관·학회/연도·식별자를 검증했습니다. 아카이브 프리프린트가 없는 산업 기술 발표(Figure AI의 Helix)는 추측성 ID를 부여하지 않고 공식 기술 발표로 명시합니다.

### 2.1 음성 인식(ASR), 음향 DSP 및 통합 스트리밍 모델

| # | 약칭 | 원논문 제목 | 저자 / 기관 | 학회 / 연도 | 링크 / 식별자 |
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

### 2.2 신경 오디오 코덱, 풀듀플렉스 음성, 오디오 생성 및 사후 학습

| # | 약칭 | 원논문 제목 | 저자 / 기관 | 학회 / 연도 | 링크 / 식별자 |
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

### 2.3 피지컬 AI, 로보틱스 VLA, 월드 액션 모델 및 플로우 정책 RL

| # | 약칭 | 원논문 제목 | 저자 / 기관 | 학회 / 연도 | 링크 / 식별자 |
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
| 51 | **Helix** | *Helix: A Vision-Language-Action Model for Generalist Humanoid Control* | Figure AI | 기술 발표 Feb 2025 | Figure AI 공식 발표 (arXiv 미발간) |
| 52 | **GR00T N1** | *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots* | NVIDIA Research (L. Fan, Y. Zhu et al.) | Preprint Mar 2025 | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) |
| 53 | **$\pi_{0.5}$** | *$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization* | Physical Intelligence | CoRL 2025 | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) |
| 54 | **ReinFlow** | *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* | T. Zhang, C. Yu, S. Su, Y. Wang (CMU / Tsinghua / UT Austin) | NeurIPS 2025 | [arXiv:2505.22094](https://arxiv.org/abs/2505.22094) |
| 55 | **SmolVLA** | *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* | M. Shukor, R. Cadene, T. Wolf et al. (Hugging Face & Sorbonne Univ.) | Preprint Jun 2025 | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) |
| 56 | **RTC** | *Real-Time Execution of Action Chunking Flow Policies* | Physical Intelligence | NeurIPS 2025 | [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) |
| 57 | **V-JEPA 2** | *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* | M. Assran et al. (Meta FAIR) | Preprint Jun 2025 | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |
| 58 | **InternVLA-M1** | *InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy* | Shanghai AI Laboratory (InternRobotics) | Preprint Oct 2025 | [arXiv:2510.13778](https://arxiv.org/abs/2510.13778) |
| 59 | **InternVLA-N1** | *Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation* | Shanghai AI Laboratory (InternRobotics) | Preprint Dec 2025 | [arXiv:2512.08186](https://arxiv.org/abs/2512.08186) |

---

## 3. 제1부 — 음성 인식(ASR), 스펙트럼 DSP 및 스트리밍 트랜스듀서

### 3.1 Token-and-Duration Transducer (TDT / NVIDIA Parakeet-TDT)

- **논문 인용**: Hainan Xu, Fei Jia, Somshubra Majumdar, He Huang, Shinji Watanabe, Boris Ginsburg (NVIDIA & CMU), *"Efficient Sequence Transduction by Jointly Predicting Tokens and Durations"*, ICML 2023, [arXiv:2304.06795](https://arxiv.org/abs/2304.06795).
- **핵심 통찰 및 수식**: 기존 RNN-T는 블랭크 출력 시 인코더 프레임 인덱스를 항상 $t \leftarrow t + 1$만큼만 전진하고 라벨 출력 시 $t \leftarrow t$에 머물러, 침묵 구간이나 정상 상태 모음 프레임마다 불필요한 조인트 네트워크 평가를 반복합니다. TDT는 조인트 출력을 토큰 분포 $v \in \mathcal{V} \cup \{\varnothing\}$와 후보 지속시간(프레임 스킵) 분포 $d \in \mathcal{D} \subset \mathbb{Z}_{\ge 0}$의 조건부 독립 헤드 두 개로 분해합니다:
  $$P(v, d \mid t, u) = P_{\text{tok}}(v \mid t, u)\, P_{\text{dur}}(d \mid t, u)$$
  $(T+1) \times (U+1)$ 격자에서의 정확한 로그 공간 전방 점화식은 다중 프레임 블랭크 스킵($d > 0$)과 라벨 방출($d \ge 0$)을 모두 합산합니다:
  $$\alpha(t', u) = \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{>0}}} \big[\alpha(t, u) + \log P_{\text{tok}}(\varnothing \mid t, u) + \log P_{\text{dur}}(d \mid t, u)\big] \;\oplus\; \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{\ge 0}}} \big[\alpha(t, u-1) + \log P_{\text{tok}}(y_u \mid t, u-1) + \log P_{\text{dur}}(d \mid t, u-1)\big]$$
  여기서 $\oplus$는 `log_add_exp`입니다. 추론 시 토큰 $v$와 지속시간 $d > 0$을 동시에 예측하면 중간 $d - 1$ 프레임을 즉시 건너뛰어 최대 $2.82\times$ 빠른 ASR 디코딩을 달성합니다.

#### 객체 1: `tdt_transducer_forward_loss` (`synop-compute`)
- **위치**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (커널: `crates/synop-compute/src/kernels/multimodal_frontier_cpu.rs::cpu_tdt_transducer_forward_loss_slice`).
- **시그니처**: `pub fn tdt_transducer_forward_loss(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, targets: &[Vec<u32>], input_lengths: &[usize], durations: &[usize], blank_id: u32) -> ComputeResult<f32>`.
- **텐서 형상 및 불변량**:
  - `token_logits: [B, T, U+1, V]`(`F32`, 연속 메모리, 유한값) 및 `duration_logits: [B, T, U+1, D_dur]`(`F32`, 앞 3축 일치).
  - `durations`는 비어 있지 않고 `D_dur`와 길이가 같으며, 블랭크 전이의 전진을 보장하기 위해 최소 하나 이상의 $d > 0$를 포함해야 합니다.
  - `blank_id >= V`, `input_lengths[b] == 0 || > T`, 범위 이탈·블랭크와 동일한 타깃 라벨, 비유한 로짓, 도달 불가능한 종단 상태 `(T_b, U_b)`를 즉시 거부합니다.
  - 안정화된 `log_softmax_into_f64` 및 `log_add_exp_f64`로 `f64` 로그 공간 DP 테이블 $\alpha$를 누적해 배치 평균 NLL($\ge 0.0$)을 반환합니다.
- **7개 언어 FFI 노출**: `synop_tdt_transducer_forward_loss` (`crates/synop-ffi/src/compute/multimodal_frontier.rs`) -> Rust, Python `synop.compute.tdt_transducer_forward_loss`, TypeScript `compute.tdtTransducerForwardLoss`, C99/C++20 `synop::compute::tdt_transducer_forward_loss`, C# `SynopCompute.TdtTransducerForwardLoss`, Java 23 `Compute.tdtTransducerForwardLoss`, Go `synop.TdtTransducerForwardLoss`.

#### 객체 2: `tdt_greedy_decode` (`synop-compute`)
- **위치**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (커널 `cpu_tdt_greedy_decode_slice`).
- **시그니처**: `pub fn tdt_greedy_decode(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, durations: &[usize], blank_id: u32, max_symbols_per_step: usize) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)>`.
- **불변량 및 지연 안전 보장**:
  - 단일 발화 `[T, V]`와 `[T, D_dur]` 로짓을 입력받아 `(emitted_tokens, frame_timestamps, frames_skipped)`를 반환합니다.
  - **블랭크 전진 보장**: `argmax(token_logits[t]) == blank_id`이면서 `argmax(duration_logits[t])`가 $d = 0$을 선택한 경우, 가장 점수가 높은 양수 지속시간 $d > 0$을 자동 선택하여 무한 루프를 방지합니다.
  - **0-지속시간 방출 상한**: 단일 프레임 $t$에서 연속되는 $d = 0$ 비블랭크 토큰 방출을 `max_symbols_per_step >= 1`로 상한 제어하고 초과 시 `t += 1`을 강제합니다.
  - 프레임 스킵이 발생할 때마다 정확한 `frames_skipped += next_t - t - 1`을 누적합니다.
- **7개 언어 FFI 노출**: `synop_tdt_greedy_decode` -> Rust, Python, TypeScript, C99/C++20, C#, Java 23, Go 전체 지원.

#### 객체 3: `TdtTransducerHead` (`synop-audio`)
- **위치**: `crates/synop-audio/src/streaming_tdt.rs`.
- **필드**: `enc_dim`, `pred_dim`, `joint_dim`, `vocab_size`, `num_durations: usize`; `enc_proj`, `pred_proj`, `token_proj`, `duration_proj: Linear`; `init_pred_state: DenseTensor`(`1x1xD_pred` 초기 BOS/블랭크 예측 상태).
- **메서드 및 트레이트**:
  - `new(...)` — 결정론적 `SplitMix64` 초기화, 0 차원 입력 거부.
  - `forward_joint(ctx, enc_out, pred_out)` — L1 `binary_broadcast(Add)` + `activation(Tanh)`로 가산-`tanh` 조인트 특징을 계산해 `(token_logits [B, T, U+1, V], duration_logits [B, T, U+1, D_dur])`를 출력합니다.
  - `compute_loss(...)` — `forward_joint` 후 L1 `tdt_transducer_forward_loss`에 직접 위임합니다.
  - `greedy_decode_utterance(...)` 및 `greedy_decode_with_pred_state(...)` — `[T, D_enc]` 또는 `[1, T, D_enc]` 입력을 받아 `init_pred_state` 또는 명시적 `[1, 1, D_pred]` 상태로 조인트를 평가한 뒤 `tdt_greedy_decode`에 위임합니다.
  - `synop_nn::Module` 구현(`param_refs`, `param_muts`, `named_parameters`).
- **FFI 노출**: Rust 네이티브 L3 모듈(`SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel` 내부 구성 요소). 하부 L1 커널 2종은 7개 언어 전체에 노출됩니다.

---

### 3.2 CTC 및 RNN-Transducer (Graves 2006 / Graves 2012)

- **논문 인용**:
  - Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber, *"Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks"*, ICML 2006.
  - Alex Graves, *"Sequence Transduction with Recurrent Neural Networks"*, ICML 2012 Workshop, [arXiv:1211.3711](https://arxiv.org/abs/1211.3711).
- **핵심 통찰 및 수식**: CTC는 블랭크 포함 축약 사상 $\mathcal{B}$와 전방-후방 주변화를 통해 사전 분할 없는 시퀀스 학습을 가능하게 하며, RNN-T는 음향 전사 인코더 $f_t$와 자기회귀 라벨 예측 네트워크 $g_u$를 조인트 격자 $J(t,u) \in \mathbb{R}^{V}$에서 결합하여 조건부 독립성 가정을 제거합니다:
  $$\frac{\partial (-\log P(\mathbf{y}|\mathbf{x}))}{\partial \text{logit}_{t,u,v}} = \frac{e^{\alpha(t,u)+\beta(t,u)}}{P(\mathbf{y}|\mathbf{x})}\, p(v|t,u) - \mathbb{1}[v=\varnothing]\,\gamma_\varnothing(t,u) - \mathbb{1}[v=y_{u+1}]\,\gamma_y(t,u)$$

#### 객체 4: `ctc_loss_fwd_bwd` (`synop-compute`)
- **위치**: `crates/synop-compute/src/specialized_ops.rs`.
- **시그니처**: `pub fn ctc_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[Vec<u32>], blank: u32) -> ComputeResult<(f32, DenseTensor)>`.
- **불변량**: 3D `[T, B, V]` 로짓을 검증하고 `f64` 로그 공간 전방-후방 DP를 수행하며, 스칼라 손실과 `dlogits` 텐서에 `assert_finite_if_strict`를 강제하고 `synop-math` 자동미분(`Tape::ctc_loss`)과 직결됩니다.
- **FFI 노출**: `synop_compute_ctc_loss_fwd_bwd` (`crates/synop-ffi/src/compute/extra_ops.rs`) -> Rust, Python, TypeScript(`compute_ctc_loss_fwd_bwd`), C99/C++20, C#(`SynopCompute.CtcLossFwdBwd`), Java 23(Go는 C99 헤더 경유 호출 가능).

#### 객체 5: `rnnt_loss_fwd_bwd` (`synop-compute::domains::audio`, `synop-audio::dsp` 재내보내기)
- **위치**: `crates/synop-compute/src/domains/audio.rs`.
- **시그니처**: `pub fn rnnt_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[i32], logit_lens: &[i32], target_lens: &[i32], blank_id: i32) -> ComputeResult<(f32, DenseTensor)>`.
- **불변량 및 실행 경로**: 4D `[B, T, U, V]`, `targets.len() == B * (U - 1)`, `0 <= blank_id < V`를 검증합니다. CUDA 디바이스에서는 NVRTC 커널 `synop_rnnt_fwd_bwd_f32`(`F64` `d_alpha`/`d_beta` DP 버퍼)로 직접 실행되고, CPU에서는 정확한 `f64` 레퍼런스 경로로 손실과 기울기 텐서를 반환합니다.
- **FFI 노출**: `synop_audio_rnnt_loss_fwd_bwd` (`crates/synop-ffi/src/audio/dsp.rs`) -> Rust, Python, TypeScript, C99/C++20, C#, Java 23.

#### 객체 6: `RnntTransducerModel` (`synop-audio::models`)
- **위치**: `crates/synop-audio/src/models.rs`.
- **필드**: `d_model`, `joint_dim`, `vocab_size`, `blank_id: usize`; `enc_proj: Linear`, `pred_embed: Embedding`, `pred_proj: Linear`, `joint_out: Linear`.
- **메서드 및 트레이트**:
  - `forward_joint(...)` — 0-D2H 디바이스 상주 `binary_broadcast(Add)` + `activation(Tanh)` + `joint_out`으로 `[B, T, U, V]` 로짓을 생성합니다.
  - `compute_rnnt_loss(...)` — `blank_id` BOS 토큰을 앞에 붙여 `[B, U]` 예측 입력을 구성하고 `rnnt_loss_fwd_bwd`를 호출합니다.
  - `greedy_decode(ctx, enc_frames, max_symbols_per_step)` — 비유한 로짓 검증 및 프레임당 방출 상한(`max_symbols_per_step.max(1)`)을 적용한 실시간 그리디 디코딩을 수행합니다.
  - `Module` 및 `PortModule`(`ParamOverlay` LoRA/양자화 주입 지원) 구현.
- **FFI 노출**: `synop_audio_rnnt_model_{new,free,forward_joint,greedy_decode}` (`SynopAudioRnntModelHandle`) -> Rust, Python(`synop.audio.RnntTransducerModel`), TypeScript(`audio.RnntTransducerModel`), C99/C++20, C#, Java 23.

---

### 3.3 Conformer, 스펙트럼 DSP 프론트엔드, SpecAugment 및 Fast Griffin-Lim

- **논문 인용**:
  - Anmol Gulati et al. (Google), *"Conformer: Convolution-augmented Transformer for Speech Recognition"*, Interspeech 2020, [arXiv:2005.08100](https://arxiv.org/abs/2005.08100).
  - Daniel S. Park et al. (Google Brain), *"SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition"*, Interspeech 2019, [arXiv:1904.08779](https://arxiv.org/abs/1904.08779).
  - Daniel W. Griffin & Jae S. Lim, *"Signal Estimation from Modified Short-Time Fourier Transform"*, IEEE Trans. ASSP 1984; Nathanaël Perraudin, Peter Balazs, Peter L. Søndergaard, *"A Fast Griffin-Lim Algorithm"*, IEEE WASPAA 2013.
  - Alec Radford et al. (OpenAI), *"Robust Speech Recognition via Large-Scale Weak Supervision"* (Whisper), ICML 2023, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356).
- **핵심 통찰 및 수식**:
  - **Conformer 마카롱 블록**: 두 개의 반스텝(0.5) FFN 사이에 전역 멀티헤드 자기어텐션(MHSA)과 국소 GLU 깊이별 합성곱 모듈을 배치합니다:
    $$\tilde{x} = x + \tfrac{1}{2}\operatorname{FFN}_1(x), \quad x' = \tilde{x} + \operatorname{MHSA}(\tilde{x}), \quad x'' = x' + \operatorname{Conv}(x'), \quad y = \operatorname{Norm}\!\left(x'' + \tfrac{1}{2}\operatorname{FFN}_2(x'')\right)$$
  - **Fast Griffin-Lim 모멘텀 위상 복원**: 교대 STFT/iSTFT 사영에 관성 외삽 $\tilde{c}_k = \mathcal{S}(x_k) - \frac{\mu}{1+\mu} c_{k-1}$과 진폭 정규화 $c_{k+1} = M \odot \tilde{c}_k / \|\tilde{c}_k\|$를 적용해 수렴을 가속합니다.

#### 객체 7: `ConformerBlock` (`synop-audio::models`)
- **위치**: `crates/synop-audio/src/models.rs`.
- **필드**: `d_model`, `num_heads`, `conv_kernel: usize`; `ffn1_up`, `ffn1_down`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `conv_pw1`(`D -> 2D` GLU 게이팅), `conv_dw: DenseTensor`(`[D, K]`), `conv_pw2`, `ffn2_up`, `ffn2_down: Linear`; `norm_ffn1`, `norm_attn`, `norm_conv`, `norm_ffn2`, `norm_final: RmsNorm`.
- **불변량 및 실행 경로**: `d_model % num_heads == 0` 및 홀수 `conv_kernel`(대칭 패딩 `K / 2`)을 검증합니다. `forward_infer` / `forward_infer_with_overlay` 전체가 L1 `sdpa`, `scale_inplace_f32(0.5)`, `conv1d(..., groups = d_model)`, `activation(Sigmoid/Silu)`로 100% 디바이스 상주(0-D2H) 실행되며 `Module`과 `PortModule`을 구현합니다.
- **FFI 노출**: `synop_audio_conformer_block_{new,free,forward}` (`SynopAudioConformerBlockHandle`) -> Rust, Python(`synop.audio.ConformerBlock`), TypeScript(`audio.ConformerBlock`), C99/C++20, C#(`SynOP.Domains.ConformerBlock`), Java 23.

#### 객체 8: Layer 1 오디오 DSP 커널 모음 (`synop-compute::domains::audio` + `special_domain_ops::spectral` + `synop-audio::dsp`)
- **위치**: `crates/synop-compute/src/domains/audio.rs`, `crates/synop-compute/src/special_domain_ops/spectral.rs`, `crates/synop-audio/src/dsp.rs` 재내보내기.
- **구현 프리미티브 및 타입**:
  - **STFT / iSTFT**: `stft`, `istft`(COLA 제곱 윈도우 정규화), `StftPadMode`(`Reflect`, `ConstantZero`), `StftConfig`(`n_fft`, `hop_length`, `window`, `center`, `pad_mode`, `normalized`), `stft_ex`, `istft_ex`(`orig_len` 중심 패딩 복원), `stft_batch`, `istft_batch`(멀티코어 배치 병렬화).
  - **멜·켑스트럼**: `MelScaleKind`(`Htk`, `Slaney`), `mel_filterbank_matrix`, `mel_filterbank_ex`(Slaney 면적 정규화 $2/(f_r - f_l)$ 선택 가능), `log_mel_spectrogram`, `DbScaleKind`(`Power` $10\log_{10}$, `Magnitude` $20\log_{10}$), `amplitude_to_db`(`amin` 바닥값 및 `top_db` 클램프), `dct_ii_matrix`(정규직교 DCT-II), `mfcc`, `compute_deltas`(선형 회귀 $\Delta / \Delta\Delta$), `cmvn_normalize`(발화별 `f64` 평균-분산 정규화).
  - **보코딩·리샘플링·컴팬딩**: `griffin_lim`(`PhiloxSampler` 결정론적 초기 위상 + 모멘텀 $\mu \in [0, 0.99]$), `resample_sinc`(Kaiser-Bessel $I_0$ 윈도우 안티앨리어싱 sinc 리샘플러), `preemphasis`($y_n = x_n - \alpha x_{n-1}$), `mu_law_encode` / `mu_law_decode`(ITU-T G.711).
  - **증강 및 위상 보코더**: `spec_augment`(Philox 시드 `FrequencyMasking` + `TimeMasking`), `spec_augment_batch`(배치별 구간 선형 `TimeWarping` 포함), `time_stretch_complex`(피치 보존 위상 보코더), `pitch_shift_waveform`(위상 보코더 시간 신축 + sinc 리샘플링).
- **FFI 노출**: 24개 DSP 커널 전체가 `crates/synop-ffi/src/audio/dsp.rs`의 `synop_audio_*`로 노출되며 크기 고정 POD `SynopAudioStftConfig`(`20 B`, `align(4)`) 및 `SynopAudioCatalog`(`72 B`, `align(4)`)와 함께 검증됩니다.

#### 객체 9: Layer 3 음향 프론트엔드 및 보코더 객체 (`synop-audio::frontend`)
- **위치**: `crates/synop-audio/src/frontend.rs`.
- **구조체 목록**:
  - `LogMelFrontend`(`whisper_default()` 기본값: `16_000 Hz`, `n_fft = 400`, `hop_length = 160`, `n_mels = 80`, `eps = 1e-6`; `extract(ctx, pcm) -> [T, n_mels]`).
  - `MfccFrontend`(`speech_16k()` 기본값: `16_000 Hz`, `n_mels = 40`, `n_mfcc = 13`, `preemphasis_coeff = 0.97`, `include_deltas = true` -> `out_dim() = 39`; `extract`).
  - `SpectrogramController`(`stft: StftConfig`, `power: f32`; `spectrogram_batch`).
  - `SpecAugmentTransform`, `GriffinLimVocoder`, `SincResampler`, `MuLawCodec`, `TimeStretchTransform`, `PitchShiftTransform`, `CmvnTransform`.
- **FFI 노출**: 10개 프론트엔드·보코더 구조체 모두 `crates/synop-ffi/src/audio/frontends.rs`에 불투명 핸들(`SynopAudioLogMelFrontendHandle` ~ `SynopAudioTimeStretchTransformHandle`)로 Rust, Python, TypeScript, C99/C++20, C#, Java 23에 노출됩니다.

---

### 3.4 Moonshine 및 Moonshine v2 — 에르고딕 슬라이딩 윈도우 스트리밍 ASR

- **논문 인용**:
  - Nat Jeffries, Evan King, Manjunath Kudlur, Guy Nicholson, James Wang, Pete Warden (Useful Sensors), *"Moonshine: Speech Recognition for Live Transcription and Voice Commands"*, 2024, [arXiv:2410.15608](https://arxiv.org/abs/2410.15608).
  - Useful Sensors / Moonshine AI, *"Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications"*, Feb 2026, [arXiv:2602.12241](https://arxiv.org/abs/2602.12241).
- **핵심 통찰 및 수식**: Whisper가 30초 고정 제로 패딩과 절대 위치 임베딩에 의존하는 것과 달리, Moonshine v1은 1D RoPE로 가변 길이 입력을 처리했고 Moonshine v2는 $O(T^2)$ 전역 어텐션을 고정 폭 $W$의 **에르고딕 인과 슬라이딩 윈도우 어텐션**으로 대체했습니다:
  $$\text{Attn}(q_t) = \sum_{j = \max(0, t - W + 1)}^{t} \operatorname{softmax}_j\!\left(\frac{\langle \operatorname{RoPE}(q_t, t),\, \operatorname{RoPE}(k_j, j)\rangle}{\sqrt{d_h}}\right) v_j$$
  각 쿼리가 직전 $W$개의 회전된 키/값 프레임만 참조하므로 발화 길이와 무관한 상수 $O(W \cdot d_{\text{model}})$ 메모리 및 일정한 첫 토큰 지연(TTFT)을 보장하면서도 임의 청크 스트리밍과 전체 인과 오프라인 패스가 수치적으로 일치합니다.

#### 객체 10: `ErgodicEncoderState` 및 `ErgodicSlidingWindowEncoder` (`synop-audio::streaming_tdt`)
- **위치**: `crates/synop-audio/src/streaming_tdt.rs`.
- **`ErgodicEncoderState` 필드·메서드**: `k_ring: Vec<f32>`, `v_ring: Vec<f32>`, `frames_seen: usize`; `new()`, `cached_frames(d_model) -> usize`.
- **`ErgodicSlidingWindowEncoder` 필드**: `d_model`, `num_heads`, `d_ff`, `window_size: usize`, `rope_theta: f32`; `norm1`, `norm2: RmsNorm`; `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj: Linear`.
- **메서드 및 불변량**:
  - `new(...)`(`rope_theta = 10_000.0`) 및 `new_with_rope_theta(...)` — `d_model % num_heads == 0`, 1D RoPE용 짝수 `head_dim`, 유한 `rope_theta > 0`, `window_size > 0`를 검증합니다.
  - `forward_streaming_chunk(ctx, chunk: [1, C, D], state)` — `state.k_ring.len() == min(frames_seen, window_size) * D` 불변량을 확인한 뒤 Pre-RMSNorm, 절대 스트림 오프셋 `prev_seen` 기준 L1 `synop_compute::rope` 회전, `f64` 누적 슬라이딩 윈도우 어텐션(`[max(0, p_q + 1 - W), p_q]`), 링 버퍼 절단 및 `shrink_to(window_size * d)`, 잔차 SwiGLU FFN(`synop_compute::swiglu`)을 실행합니다.
  - `forward_full_causal(ctx, full: [B, T, D])` — 동일한 `window_size`의 오프라인 인과 패스. 단위 테스트로 균일(`C = 4`) 및 비균일(`C = 3+5+8`) 청크 분할 스트리밍과의 최대 절대 오차 `< 1e-4` 및 프레임 `0`의 `>= window_size` 누출 부재를 검증합니다.
  - `Module` 구현.
- **스트리밍 메모리 보장**: 무한 길이 오디오에서도 `k_ring.len() <= window_size * d_model` 및 `v_ring.len() <= window_size * d_model`을 엄격히 유지합니다(`shrink_to`로 할당자 워터마크 상승 차단).
- **FFI 노출**: Rust 네이티브 L3 모듈(`SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel`에 통합).

---

### 3.5 통합 오프라인-스트리밍 ASR: 일관성 증류, 단일 체크포인트 모드 전환 및 음수 WER 강화학습

- **논문 인용**:
  - NVIDIA, *"Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition"*, 2023–2024, [arXiv:2312.17279](https://arxiv.org/abs/2312.17279).
  - NVIDIA, *"Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization"* (MCR-RNNT), April 2026, [arXiv:2604.19079](https://arxiv.org/abs/2604.19079).
  - Alibaba (Qwen & Tongyi AI Lab), *"Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition"*, March 2026, [arXiv:2603.11123](https://arxiv.org/abs/2603.11123).
  - Qwen Team (Alibaba), *"Qwen3-ASR Technical Report"*, January 2026, [arXiv:2601.21337](https://arxiv.org/abs/2601.21337).
  - Xiaohongshu Inc., *"FireRedASR"* ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350)) 및 *"FireRedASR2S"* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)).
- **핵심 통찰 및 수식**: 하나의 체크포인트로 고정밀 오프라인 전사와 저지연 스트리밍을 모두 서빙하려면 학습 시 오프라인-스트리밍 분포 격차를 줄이고 서빙 시 실시간 모드 전환·VAD 엔드포인팅·바지인을 제어해야 합니다. 일관성 증류는 온도 $T$ 스케일 발산을 최소화합니다:
  $$\mathcal{L}_{\text{cons}} = w_{\text{distill}} \cdot \frac{T^2}{|\mathcal{M}|} \sum_{f \in \mathcal{M}} D\!\left(p_s^{(T)}(f) \,\|\, p_t^{(T)}(f)\right) + w_{\text{ce}} \cdot \frac{1}{|\mathcal{M}_y|} \sum_{f \in \mathcal{M}_y} \big(-\log p_s^{(1)}(y_f \mid f)\big)$$
  또한 Qwen3-ASR / FireRedASR2S 계열의 RLVR 사후 학습에서는 검증 가능한 음수 단어 오류율($-\text{WER}$)을 직접 보상으로 사용합니다.

#### 객체 11: `UnifiedAsrStreamController`, `AsrStreamSession` 및 `AsrExecutionMode` (`synop-serve`)
- **위치**: `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **실제 코드 명칭 확인**: Layer 5 코드베이스의 실행 모드 열거형 이름은 **`AsrExecutionMode`**(`AsrDecodeMode`가 아님)이며 다음 두 변형을 가집니다:
  - `AsrExecutionMode::OfflineFullContext` — 슬라이딩 윈도우 축출 없는 전체 음향 컨텍스트 모드.
  - `AsrExecutionMode::StreamingLowLatency { chunk_ms: u32, right_lookahead_frames: usize, ergodic_window_frames: usize }` — `chunk_ms > 0`, `ergodic_window_frames > 0`, `right_lookahead_frames <= ergodic_window_frames` 검증.
- **연관 구조체·열거형**:
  - `AsrVadState` (`Silence`, `SpeechActive`, `EndpointDetected`)
  - `AcousticFrame` (`frame_idx`, `features: Vec<f32>`, `rms_energy`, `is_speech`)
  - `TdtEmittedToken` (`token_id`, `start_frame`, `duration_skip`)
  - `AsrFramePushReport` (`frames_pushed`, `buffered_frames`, `total_frames_ingested`, `speech_frames_in_batch`, `endpoint_triggered`, `vad_state`, `latest_rms_energy`)
  - `AsrControllerTelemetry` (`active_sessions`, `total_buffered_frames`, `total_emitted_tokens`, `total_barge_in_rollbacks`, `total_endpoint_events`)
- **메서드 및 실시간 보장**:
  - `AsrStreamSession::set_mode(new_mode)` — 단일 체크포인트 실시간 전환; `StreamingLowLatency` 진입 즉시 버퍼를 `<= ergodic_window_frames`로 축출합니다.
  - `push_acoustic_frames(frames)` — 비유한/빈 프레임 거부, 프레임별 RMS 에너지 계산, 행오버 VAD 엔드포인팅(`DEFAULT_VAD_HANGOVER_FRAMES = 3`, `with_vad_hangover_frames` 설정 가능), 스트리밍 모드 버퍼 상한 적용.
  - `commit_tdt_step(token_id, duration_skip)` 및 `commit_tdt_blank(duration_skip >= 1)` — 오버플로우 검사 덧셈으로 `frame_cursor`를 전진하고 수신 프레임 수 초과를 차단하며 `mean_tdt_duration_skip()`을 제공합니다.
  - `snapshot_cursor() -> u64` 및 `rollback_barge_in(snapshot_id)` — `Arc<Vec<AcousticFrame>>` 기반 원자적 CoW 스냅샷·롤백으로 모드, 커서, 방출 토큰, VAD 상태, 행오버 카운터, TDT 카운터, 음향 버퍼를 무손실 복원합니다(미존재 ID는 `ServeError::SnapshotNotFound` 반환).
  - `UnifiedAsrStreamController` — 다중 세션 관리(`open_session`, `open_session_with_mode`, `close_session`, `set_mode`, `push_acoustic_frames`, `commit_tdt_step`, `snapshot_cursor`, `rollback_barge_in`, `telemetry`), `INV-5` 엄격 준수(Layer 6 의존성 0).
- **FFI 노출**: Rust 네이티브 Layer 5 순수 추론 컨트롤러(`SynOP-Serve::modalities::audio_stream::AudioStreamEngine` 내장).

#### 객체 12: `OfflineStreamingConsistencyTrainer`, `AsrConsistencyConfig` 및 `asr_consistency_sequence_step` (`synop-framework::distill`)
- **위치**: `crates/synop-framework/src/distill/asr_consistency.rs`.
- **`AsrConsistencyConfig` 필드**: `temperature: f64`(`2.0`), `divergence: OpdDivergenceKind`(`ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`), `distill_weight: f64`(`1.0`), `ce_weight: f64`(`0.5`), `streaming_chunk_ms: f64`(`160.0`), `blank_token_id: Option<usize>`.
- **함수 및 트레이너**:
  - `asr_consistency_sequence_step(streaming_logits, offline_logits, target_tokens, frame_mask, cfg) -> FrameworkResult<AsrConsistencyStepOutput>` 및 단일 프레임 래퍼 `asr_consistency_frame_step`.
  - Hinton $T^2$ 스케일 발산 손실, 선택적 비스케일 CE/CTC 손실, 정확한 해석적 기울기 `d_student_logits[frame][vocab]`(연쇄법칙 $T = T^2 \cdot \frac{1}{T}$ 반영), 전체 `top1_agreement`, 그리고 `blank_token_id` 설정 시 `non_blank_top1_agreement`를 계산합니다.
  - `OfflineStreamingConsistencyTrainer` — 누적 평균 손실·일치율 텔레메트리(`total_steps`, `total_active_frames`, `mean_loss`, `mean_distill_loss`, `mean_ce_loss`, `mean_top1_agreement`, `last_total_loss`, `reset_telemetry`) 및 `CallbackChain`(`TrainEvent::StepEnd`) 지원.
- **불변량**: 순수 비-RL 증류(`crate::distill`); 빈 배치, 비유한 입력, `temperature <= 0`, 음수 가중치, 범위 초과 토큰 ID, 유효하지 않은 JSD/Skew 계수를 거부합니다.
- **FFI 노출**: Rust 네이티브 Layer 6 증류 트레이너.

#### 객체 13: `negative_wer_reward` (`synop-framework::rl`)
- **위치**: `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **시그니처**: `pub fn negative_wer_reward(reference_words: &[&str], hypothesis_words: &[&str]) -> f64`.
- **수식 및 경계 조건**: $O(|R|\cdot|H|)$ 시간, $O(|H|)$ 공간의 정확한 레벤슈타인 단어 편집 거리로 $-\text{WER} = -\frac{S + D + I}{\max(|R|, 1)} \in (-\infty, 0.0]$을 계산합니다:
  - 둘 다 비어 있거나 완전 일치 시 `0.0`.
  - 빈 참조 대비 비어 있지 않은 가설은 `-|H|`.
  - 비어 있지 않은 참조 대비 빈 가설은 `-1.0`.
  - 과도한 삽입 환각은 `-1.0` 미만의 페널티를 그대로 반영합니다.
- **7개 언어 FFI 노출**: `synop_negative_wer_reward` (`crates/synop-ffi/src/rl/multimodal_training.rs`) -> Rust, Python `synop.rl.negative_wer_reward`, TypeScript `rl.negativeWerReward`, C99/C++20 `synop::rl::negative_wer_reward`, C# `RlOps.NegativeWerReward`, Java 23 `Rl.negativeWerReward`, Go `synop.NegativeWerReward`.

---

## 4. 제2부 — 신경 오디오 코덱, 풀듀플렉스 음성 및 오디오 생성 / 사후 학습

### 4.1 잔차 벡터 양자화(RVQ) 및 유한 스칼라 양자화(FSQ) (SoundStream / EnCodec / FSQ)

- **논문 인용**:
  - Neil Zeghidour et al. (Google Research), *"SoundStream: An End-to-End Neural Audio Codec"*, IEEE/ACM TASLP 2021, [arXiv:2107.03312](https://arxiv.org/abs/2107.03312).
  - Alexandre Défossez et al. (Meta AI), *"High Fidelity Neural Audio Compression"* (EnCodec), TMLR 2023, [arXiv:2210.13438](https://arxiv.org/abs/2210.13438).
  - Fabian Mentzer et al. (Google DeepMind), *"Finite Scalar Quantization: VQ-VAE Made Simple"*, ICLR 2024, [arXiv:2309.15505](https://arxiv.org/abs/2309.15505).
- **핵심 통찰 및 수식**:
  - **RVQ**: $Q$개 코드북 단계에서 잔차를 순차 양자화($r_0 = z$, $k_q = \arg\min_k \|r_q - e_{q,k}\|_2^2$, $r_{q+1} = r_q - e_{q,k_q}$, $\hat{z} = \sum_{q=0}^{Q-1} e_{q,k_q}$)하고 EMA 코드북 갱신과 커밋먼트 MSE를 계산합니다.
  - **FSQ**: 각 차원 $j$를 $\operatorname{round}\!\big(\tanh(z_j)\cdot\frac{L_j - 1}{2}\big)$로 직접 반올림해 혼합 기수 인덱스 $c = \sum_j i_j \prod_{m < j} L_m$에 전단사 매핑함으로써 코드북 붕괴와 커밋먼트 손실을 근본적으로 제거합니다.

#### 객체 14: `ResidualVectorQuantizer` (`synop-audio::models`)
- **위치**: `crates/synop-audio/src/models.rs`.
- **필드**: `num_quantizers`, `codebook_size`, `dim: usize`, `ema_decay: f32`, `codebooks: Vec<Vec<f32>>`, `ema_counts: Vec<Vec<f32>>`.
- **메서드**: `new(...)`, `quantize(&mut self, ctx, x: [N, dim], update_ema: bool) -> ComputeResult<(DenseTensor, Vec<Vec<usize>>, f32)>`(CPU 스레드풀 병렬 최근접 탐색 + 선택적 EMA 코드북 갱신 + 평균 커밋먼트 손실), `decode_codes(ctx, codes)`.
- **FFI 노출**: `synop_audio_rvq_{new,free,num_quantizers,quantize,decode_codes}` (`SynopAudioRvqHandle`) -> Rust, Python(`synop.audio.ResidualVectorQuantizer`), TypeScript(`audio.ResidualVectorQuantizer`), C99/C++20, C#, Java 23.

#### 객체 15: `FsqQuantizer` (`synop-audio::models`)
- **위치**: `crates/synop-audio/src/models.rs`.
- **필드**: `levels: Vec<usize>`(모든 원소 $\ge 2$), `basis: Vec<usize>`, `codebook_size: usize`.
- **메서드 및 트레이트**: `new(levels)`, `quantize(ctx, z: [N, D]) -> (quantized, flat_codes)`(멀티코어 병렬 `tanh`·반올림·혼합 기수 인코딩), `decode_codes(ctx, codes) -> [N, D]`; 파라미터 없는 `Module` 구현.
- **FFI 노출**: `synop_audio_fsq_{new,free,codebook_size,quantize,decode_codes}` (`SynopAudioFsqHandle`) -> Rust, Python(`synop.audio.FsqQuantizer`), TypeScript(`audio.FsqQuantizer`), C99/C++20, C#, Java 23.

---

### 4.2 Moshi 및 Kyutai 지연 스트림 모델링 (Delayed Streams Modeling, DSM)

- **논문 인용**:
  - Alexandre Défossez et al. (Kyutai Labs), *"Moshi: a speech-text foundation model for real-time dialogue"*, Oct 2024, [arXiv:2410.00037](https://arxiv.org/abs/2410.00037).
  - Kyutai Labs, *"Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling"*, Sep 2025, [arXiv:2509.08753](https://arxiv.org/abs/2509.08753).
- **핵심 통찰 및 수식**: Moshi와 DSM은 VAD $\to$ ASR $\to$ LLM $\to$ TTS 직렬 캐스케이드 대신, 단일 프레임 클록(예: 12.5 Hz / 80 ms Mimi 코덱 프레임) 위에서 텍스트 스트림과 다중 RVQ 오디오 코드북 스트림을 고정 오프셋으로 정렬합니다:
  - 텍스트 토큰은 의미 오디오 코드북($k=0$) 대비 $\tau_{\text{text}}$ 프레임(`text_delay_frames`)만큼 오른쪽으로 지연되며 앞선 `0..tau_text` 구간은 `text_pad_id`로 채워집니다.
  - 음향 코드북($k \ge 1$)은 선택적으로 `acoustic_delay_frames`($\tau_{\text{ac}}$)만큼 추가 지연되어(Moshi 의미/음향 분할 지연) 의미 토큰 예측 이후 세부 음향을 생성합니다.
  - 정렬된 전체 길이는 $T_{\text{aligned}} = T + \max(\tau_{\text{text}}, \tau_{\text{ac}}\,\mathbb{1}[K > 1])$이며 무손실 역추출이 성립합니다.

#### 객체 16: `DelayedStreamsCodecAdapter` 및 `AlignedDuplexStreams` (`synop-audio::streaming_tdt`)
- **위치**: `crates/synop-audio/src/streaming_tdt.rs`.
- **`AlignedDuplexStreams` 필드**: `audio_tokens: Vec<u32>`(`[aligned_frames, num_codebooks]`), `text_tokens: Vec<u32>`(`[aligned_frames]`), `original_frames`, `aligned_frames`, `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`.
- **`DelayedStreamsCodecAdapter` 필드**: `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`, `text_pad_id`, `audio_pad_id: u32`.
- **메서드 및 불변량**:
  - `new(...)` 및 `new_with_acoustic_delay(...)` — `num_codebooks >= 1` 검증.
  - `max_delay()`, `align_streams(audio_tokens, text_tokens)`, `extract_streams(aligned)`, `extract_from_slices(aligned_audio, aligned_text)` — $T = 0$ 빈 시퀀스 포함 비트 단위 무손실 왕복 복원 보장.
  - `align_tensors(ctx, audio_tokens, text_tokens)` / `extract_tensors(...)` — `U32` `DenseTensor` 래퍼.
  - `pack_joint_frame_tokens(aligned)` / `unpack_joint_frame_tokens(packed)` — Moshi 단일 패스 디코딩용 `[T_aligned, 1 + num_codebooks]` 통합 테이블(`[text_tok, cb_0, ..., cb_{K-1}]`) 패킹/언패킹.
- **FFI 노출**: Rust 네이티브 L3 어댑터(`SynOP-Serve::modalities::audio_stream::AudioStreamEngine`의 `align_delayed_duplex_streams` 등 메서드로 운용).

---

### 4.3 오디오 LM 사후 학습: 다중 코드북 GRPO, 온폴리시 증류(OPD) 및 DPO

- **논문 인용**:
  - GRPO ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)), Dr.GRPO ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)), RLOO ([arXiv:2402.14740](https://arxiv.org/abs/2402.14740)).
  - GKD / OPD ([arXiv:2306.13649](https://arxiv.org/abs/2306.13649)).
  - DPO ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)), IPO ([arXiv:2310.12036](https://arxiv.org/abs/2310.12036)), SimPO ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)).
- **핵심 통찰 및 수식**: 오디오 LM은 텍스트 채널과 $Q$개의 계층적 RVQ 코드북을 동시에 생성합니다. SynOP은 평탄화된 로그 확률을 `(text, cb_0, ..., cb_{Q-1})`로 역분해하고 채널별 가중치(기본값 `[1.0, 0.5, 0.25, 0.25]`)와 오디오-텍스트 발화 속도 정렬 페널티(`audio_text_alignment_loss`)를 적용하며, 텍스트 전용 LLM 교사가 의미 채널을 지도하는 동안 동결된 음향 참조 정책이 Reverse KL로 화자 정체성을 보존하는 교차 모달 OPD를 지원합니다.

#### 객체 17: `AudioLmGrpoTrainer` 및 `AudioLmGrpoConfig` (`synop-framework::rl`)
- **위치**: `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **`AudioLmGrpoConfig` 필드**: `train`, `group_size`(`4`), `ppo_epochs`(`1`), `clip_low`(`0.2`), `clip_high`(`0.2`), `kl_beta`(`0.04`), `kl_estimator`(`K3`), `advantage_kind`(`StandardGrpo`, `DrGrpo`, `Rloo`), `text_weight`(`1.0`), `codebook_weights`(`[1.0, 0.5, 0.25, 0.25]`), `alignment_penalty_weight`(`0.05`), `min_frames_per_tok`(`1.0`), `max_frames_per_tok`(`8.0`).
- **실행 흐름(`train_step`)**: 프롬프트당 `group_size`개의 `AudioLmRollout`을 샘플링하고 `RewardFn`(`negative_wer_reward`, UTMOS, 화자 유사도 등) 점수에서 `alignment_penalty_weight * audio_text_alignment_loss`를 차감한 뒤 그룹 정규화 어드밴티지를 산출하고 `rvq_multi_codebook_grpo_loss`로 `ppo_epochs`회 정책을 갱신합니다.
- **FFI 노출**: `synop_rl_audio_lm_grpo_trainer_{new,free,step}`, `synop_rl_audio_text_alignment_loss`, `SynopRlAudioLmGrpoConfig`(`176 B`, `align(8)`), `SynopAudioLmGrpoTrainerHandle` -> Rust, Python(`synop.rl.AudioLmGrpoTrainer` + `AudioLmGrpoStepRunner`), TypeScript, C99/C++20, C#, Java 23.

#### 객체 18: `AudioLmOpdTrainer`, `AudioLmOpdConfig` 및 `AudioLmOpdMode` (`synop-framework::distill`)
- **위치**: `crates/synop-framework/src/distill/audio_opd.rs`.
- **`AudioLmOpdMode` 변형**:
  - `SpeechToSpeech` — 대형 오디오 LM 교사의 텍스트+RVQ 전체 채널 로그 확률을 가중 `opd_divergence_loss`(기본 `ReverseKl`)로 증류합니다.
  - `TextTeacherToAudioStudent` — 텍스트 전용 LLM 교사가 `text_ids`를 지도하는 동시에 음향 코드북 `1..Q-1`은 `acoustic_ref: Option<Arc<dyn ReferencePolicy>>`(또는 캐시된 참조/이전 로그 확률)에 `ReverseKl`(`acoustic_anchor_weight = 0.2`)로 고정하여 음색과 자연스러움을 유지합니다.
- **FFI 노출**: `synop_rl_audio_lm_opd_trainer_{new,free,step}`, `SynopRlAudioLmOpdConfig`(`144 B`, `align(8)`), `SynopAudioLmOpdTrainerHandle` -> Rust, Python(`synop.distill.AudioLmOpdTrainer`), TypeScript, C99/C++20, C#, Java 23.

#### 객체 19: `AudioLmDpoTrainer` 및 `AudioLmDpoConfig` (`synop-framework::alignment`)
- **위치**: `crates/synop-framework/src/alignment/audio_dpo.rs`.
- **`AudioLmDpoConfig` 필드**: `train`, `beta`(`0.1`, 유한 `> 0`), `loss_kind: DpoLossKind`(`Sigmoid`/DPO, IPO, cDPO, SimPO), `text_weight`(`1.0`), `codebook_weights`(`[1.0, 0.5, 0.25, 0.25]`), `length_normalize`(`true`).
- **실행 흐름(`train_step`)**: `PreferencePair<AudioLmRollout>` 쌍에 대해 길이 정규화·채널 가중 스칼라 로그 확률과 토큰별 역전파 계수(`weighted_scalar_and_factors`)를 계산하고 `dpo_loss`로 정책을 갱신하며 `audio_lm_dpo/{loss,accuracy,margin}`을 기록합니다.
- **FFI 노출**: `synop_rl_audio_lm_dpo_trainer_{new,free,step}`, `SynopRlAudioLmDpoConfig`(`128 B`, `align(8)`), `SynopAudioLmDpoTrainerHandle` -> Rust, Python(`synop.alignment.AudioLmDpoTrainer`), TypeScript, C99/C++20, C#, Java 23.

---

### 4.4 `SynOP-Serve` 오디오 생성 및 실시간 풀듀플렉스 스트리밍 엔진

- **논문 인용**: MusicGen ([arXiv:2306.05284](https://arxiv.org/abs/2306.05284)), VALL-E ([arXiv:2301.02111](https://arxiv.org/abs/2301.02111)), F5-TTS ([arXiv:2410.06885](https://arxiv.org/abs/2410.06885)), Stable Audio Open ([arXiv:2407.14358](https://arxiv.org/abs/2407.14358)), AudioLDM 2 ([arXiv:2308.05734](https://arxiv.org/abs/2308.05734)), Vocos ([arXiv:2306.00814](https://arxiv.org/abs/2306.00814)), HiFi-GAN ([arXiv:2010.05646](https://arxiv.org/abs/2010.05646)), Whisper-Streaming LocalAgreement-n ([arXiv:2307.14743](https://arxiv.org/abs/2307.14743)), Qwen2.5-Omni ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)), Qwen3-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)).

#### 객체 20: `UniversalAudioGenEngine` 및 오디오 생성 프리미티브 (`SynOP-Serve/src/modalities/audio_gen.rs`)
- **아키텍처 계열(`AudioGenArchFamily`) 및 13종 모델 카탈로그(`AudioGenCatalogEntry`)**:
  - `ArMultiCodebookLm` (8종: `musicgen`, `musicgen_melody`, `bark`, `parler_tts`, `orpheus_tts`, `cosyvoice`, `valle`, `kokoro_ar`) — 모든 인과 자기어텐션을 `synop_serve::ComposableKvCache`로 실행(Flash/Paged/AttentionSink/TurboQuant + 배치 `B=2` CFG 지원).
  - `FlowAudioDiT` (5종: `stable_audio`, `audioldm2`, `f5_tts`, `kokoro`, `kokoro_flow`) — 1D RoPE + QK-RMSNorm + AdaLN-Zero DiT + 제로샷 음성 복제용 참조 프리픽스 마스크.
- **핵심 함수 및 타입**:
  - `apply_delay_pattern` / `deinterleave_delay_pattern` — MusicGen/Parler-TTS $K$-코드북 대각 지연 스케줄($T \leftrightarrow T + K - 1$).
  - `sway_time_schedule(num_steps, sway_coef)` — F5-TTS Sway Sampling ODE 시간 스케줄 $t(u) = \operatorname{clamp}(u + s(\cos(\frac{\pi}{2}u) - 1 + u), 0, 1)$.
  - `AudioVocoderKind` (`Conv1dNeuralCodec`, `IstftComplexHead` Vocos/ISTFTNet + `istft_ex`, `MelGriffinLim` + `griffin_lim`).
  - `AudioGenConfig`, `AudioGenRequest`, `AudioGenOutput`(`to_wav_bytes`), `AudioGenTelemetry`, `encode_wav_pcm16`, `pcm_to_wav_bytes`, `interleave_channels`, `extract_log_mel_frames`.
- **FFI 노출**: 외부 `SynOP-Serve` Rust 서빙 엔진(`INV-5` 격리).

#### 객체 21: `AudioStreamEngine` 및 실시간 풀듀플렉스 프리미티브 (`SynOP-Serve/src/modalities/audio_stream.rs`)
- **아키텍처 계열(`AudioStreamArchFamily`) 및 11종 모델 카탈로그(`AudioStreamCatalogEntry`)**:
  - `FullDuplexAudioLm` (`moshi`, `moshi_delayed`, `qwen2_5_omni`, `qwen3_omni`) — `PagedAttentionSink`(`ComposableKvCache`) + `RecurrentStatePool`(`causal_conv1d_silu` + `gated_deltanet_recurrence`) 기반 Temporal + Depth Transformer.
  - `StreamingConformerRnnt` (`conformer_rnnt`) — 인과 Conformer + 좌측 컨텍스트 `ComposableKvCache` + 스트리밍 RNN-T Predictor/Joiner.
  - `ChunkedWhisperAsr` (`whisper_streaming`) — 슬라이딩 PCM 윈도우 + `log_mel_spectrogram` + Whisper Encoder-Decoder + 정확한 `LocalAgreement-2`.
  - `StreamingTtsVocoder` (`kyutai_tts`) — 지연 스트림 증분 텍스트-RVQ 코덱 + 인과 스펙트럼 보코더 + COLA OLA.
  - `UnifiedStreamingTdtAsr` (`parakeet_tdt`, `moonshine_v2`, `qwen3_asr`, `firered_asr`) — L3 `ErgodicSlidingWindowEncoder` + `TdtTransducerHead` + L5 `UnifiedAsrStreamController` 결합.
- **실시간 보조 객체**:
  - `AudioChunkRingBuffer` — 오버런 계수 및 유한 슬라이딩 `history_window`를 갖춘 순환 `f32` PCM 버퍼.
  - `OverlapAddSynthesizer` — 단위 분할(`fade_in[i] + fade_out[i] == 1.0`) Hann COLA 중첩-가산 합성기 및 클릭 없는 바지인용 `fade_out_reset()`.
  - `StreamingVad` 및 `StreamingVadConfig`(`VadState`, `VadFrameMetrics`) — 적응형 배경 잡음 바닥(`-42 dBFS`, `8 dB` SNR 마진), 영교차율 `[0.003, 0.45]`, STFT 위너 스펙트럼 평탄도(`<= 0.62`), `[80 Hz, 4000 Hz]` 음성 대역 에너지 비율(`>= 0.30`), 행오버 엔드포인팅.
  - `LocalAgreementBuffer` — Macháček et al. LocalAgreement-$n$ 최장 공통 접두사 확정 버퍼(`insert_hypothesis`, `flush`, `rollback_to`).
  - `checkpoint_session` / `interrupt_and_rollback -> BargeInRollbackReceipt` — `ComposableKvCache`, `RecurrentStatePool`, `UnifiedAsrStreamController`, `ErgodicEncoderState`, `LocalAgreementBuffer`를 단일 스트림 순서 CoW로 동시에 되감고 잔여 PCM 테일을 페이드아웃하여 대화 재계산 없는 바지인을 달성합니다.
- **FFI 노출**: 외부 `SynOP-Serve` Rust 서빙 엔진(`INV-5` 격리).

---

## 5. 제3부 — 피지컬 AI, 로보틱스 VLA, 실시간 청킹(RTC), WAM 및 플로우 정책 RL

### 5.1 FAST — 주파수 공간 액션 시퀀스 토큰화 (DCT-II)

- **논문 인용**: Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, Sergey Levine (Physical Intelligence / UC Berkeley / Stanford), *"FAST: Efficient Action Tokenization for Vision-Language-Action Models"*, RSS 2025, [arXiv:2501.09747](https://arxiv.org/abs/2501.09747).
- **핵심 통찰 및 수식**: 고주파(50–200 Hz) 로봇 궤적을 타임스텝별 단순 균등 양자화하면 인접 토큰 간 상관관계가 지나치게 높아 자기회귀 VLA의 학습 효율이 급락합니다. FAST는 호라이즌 축 $H$를 따라 **정규직교 Type-II 이산 코사인 변환(DCT-II)**으로 매끄러운 운동 에너지를 저주파 계수에 압축한 뒤 스케일 $s > 0$로 정수 양자화합니다:
  $$c_k = \alpha_k \sum_{n=0}^{H-1} a_n \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right), \quad \alpha_0 = \sqrt{\frac{1}{H}}, \quad \alpha_{k>0} = \sqrt{\frac{2}{H}}, \quad q_k = \operatorname{round}(s \cdot c_k) \in \mathbb{Z}$$
  디코딩은 역양자화 $\hat{c}_k = q_k / s$ 후 **정규직교 Type-III 역 DCT(IDCT-III)** $\hat{a}_n = \sum_{k=0}^{H-1} \alpha_k \hat{c}_k \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right)$로 연속 궤적을 복원하며, 비양자화 계수 왕복 오차는 $10^{-5}$ 미만입니다.

#### 객체 22: `fast_dct_action_encode` (`synop-compute`)
- **위치**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_encode`, CUDA `cuda_fast_dct_action_encode` / `synop_fast_dct_ii`).
- **시그니처**: `pub fn fast_dct_action_encode(ctx: &ComputeContext, actions: &DenseTensor, scale: f32) -> ComputeResult<(DenseTensor, DenseTensor)>`.
- **불변량 및 실행 경로**: 비어 있지 않은 연속 `F32` `[B, H, A]`와 유한 `scale > 0`을 검증합니다. 멀티코어 CPU(`f64` 기저 누적) 및 CUDA NVRTC(`synop_fast_dct_ii`) 네이티브 실행으로 `(quantized_tokens_i32: [B, H, A] I32, exact_coeffs_f32: [B, H, A] F32)`를 반환합니다.
- **7개 언어 FFI 노출**: `synop_fast_dct_action_encode` -> Rust, Python, TypeScript, C99/C++20, C#, Java 23, Go 전체 지원.

#### 객체 23: `fast_dct_action_decode` (`synop-compute`)
- **위치**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_decode`, CUDA `cuda_fast_dct_action_decode` / `synop_fast_idct_iii`).
- **시그니처**: `pub fn fast_dct_action_decode(ctx: &ComputeContext, tokens: &DenseTensor, scale: f32) -> ComputeResult<DenseTensor>`.
- **불변량 및 실행 경로**: `[B, H, A]` 형상의 `ScalarDType::I32`(양자화 스펙트럼 빈) 또는 `ScalarDType::F32`(연속 계수; `scale = 1.0`으로 무손실 복원)를 입력받아 CPU/CUDA에서 연속 궤적 `[B, H, A]`(`F32`)를 복원합니다.
- **7개 언어 FFI 노출**: `synop_fast_dct_action_decode` -> Rust, Python, TypeScript, C99/C++20, C#, Java 23, Go 전체 지원.

---

### 5.2 실시간 청킹(RTC) 프리픽스 인페인팅

- **논문 인용**: Physical Intelligence, *"Real-Time Execution of Action Chunking Flow Policies"* (RTC), NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339).
- **핵심 통찰 및 수식**: 비동기 액션 청킹은 이전 청크 $k$를 실행하는 동안 다음 청크 $k+1$을 병렬 추론합니다. 추론 지연 $d$ 스텝 동안 이미 확정된 구간을 단순 교체하면 경계에서 급격한 가속도·저크 불연속이 발생합니다. RTC는 이미 커밋된 프리픽스 $0 \le t < L_{\text{pre}}$를 비트 동일하게 동결하고 지연 전이 구간 $L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H)$에 단조 감소 정규화 지수 소프트 마스크를 적용합니다:
  $$w_{\text{prev}}(t) = \begin{cases} 1, & 0 \le t < L_{\text{pre}}, \\ \dfrac{e^{-\lambda u_t} - e^{-\lambda}}{1 - e^{-\lambda}}, & u_t = \dfrac{t - L_{\text{pre}} + 1}{W_{\text{trans}} + 1}, \; L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H), \\ 0, & \text{그 외}, \end{cases}$$
  이를 통해 $a_{\text{out}}[t] = w_{\text{prev}}(t)\, a_{\text{prev}}[t] + (1 - w_{\text{prev}}(t))\, a_{\text{prop}}[t]$를 산출합니다.

#### 객체 24: `RtcChunkStitcher` (`synop-nn::looped_diffusion_mobius`)
- **위치**: `crates/synop-nn/src/looped_diffusion_mobius.rs`.
- **메서드 및 불변량**:
  - `soft_mask_weights(horizon, committed_prefix_len, delay_steps, soft_mask_decay)` — `horizon > 0`, `committed_prefix_len <= horizon`, 유한 `soft_mask_decay > 0` 검증; `1 - exp(-decay) <= 1e-6`일 때 선형 `1.0 - u`로 안전 폴백.
  - `blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon, action_dim, committed_prefix_len, delay_steps, soft_mask_decay)` — `horizon * action_dim` 길이 및 전 원소 유한성 검증, `0..committed_prefix_len` 비트 동일 복사, 전이 구간 지수 소프트 블렌딩, 나머지 꼬리 구간 비트 동일 복사.
  - `build_rtc_training_prefix_mask(horizon, simulated_delay)` — 학습 시 RTC 조건화 이진 마스크(`0..simulated_delay.min(horizon)`은 `1.0`, 이후 `0.0`) 생성.
- **7개 언어 FFI 노출**: `synop_rtc_blend_prefix_inpaint` (`crates/synop-ffi/src/nn/looped_diffusion.rs`) -> Rust, Python `synop.nn.rtc_blend_prefix_inpaint`, TypeScript `nn.rtcBlendPrefixInpaint`, C99/C++20 `synop::nn::rtc_blend_prefix_inpaint`, C# `NnUtils.RtcBlendPrefixInpaint`, Java 23 `Nn.rtcBlendPrefixInpaint`, Go `synop.RtcBlendPrefixInpaint`.

---

### 5.3 액션 조건부 잠재 월드 모델 및 연속 제어 헤드

- **논문 인용**: DreamerV3 ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104)), V-JEPA 2 ([arXiv:2506.09985](https://arxiv.org/abs/2506.09985)), $\pi_0$ ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)), $\pi_{0.5}$ ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)), ACT ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)), OpenVLA ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)), OpenVLA-OFT ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)).
- **핵심 통찰 및 수식**: 잠재 월드 모델은 픽셀 공간 오차 누적 없이 압축 잠재 공간에서 $z_{t+1} = f_\theta(z_t, a_t, c)$ 전이를 롤아웃하며, 연속 액션 헤드는 직접 회귀(ACT / OpenVLA-OFT)와 Rectified Flow 속도장 적분($\pi_0$ / GR00T N1)을 단일 안전 경계(`GATE-07`) 아래 통합합니다.

#### 객체 25: `ActionConditionedDynamics` 및 `ActionConditionedDynamicsConfig` (`synop-nn::world_physical`)
- **위치**: `crates/synop-nn/src/world_physical.rs`.
- **필드**: `d_latent`, `d_action`, `d_cond: usize`; `action_in`, `action_out: Linear`(`Linear -> SiLU -> Linear` 액션 인코더); `dit_block: ConditionedDiTBlock`(AdaLN-Zero DiT 전이 블록); `reward_head: Option<Linear>`(`PORT_REWARD = "reward"` 스칼라 보상/지속 예측 헤드).
- **메서드 및 트레이트**: `new(ctx, cfg, rng)`, `step_dynamics_with_overlay(...)`(`[B, H, D_action]` 3D 청크는 호라이즌 축 평균 풀링 후 조건화). `Module` 및 `PortModule`(`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, 선택 `"reward"`) 구현.
- **FFI 노출**: `synop_nn_action_dynamics_{new,free,step}` (`crates/synop-ffi/src/nn/world_data.rs`, `SynopNnActionDynamicsHandle`) -> Rust, Python(`synop.nn.ActionConditionedDynamics`), TypeScript, C99/C++20, C#, Java 23.

#### 객체 26: `ContinuousActionHead`, `ActionHeadMode` 및 `ActionSafetyConfig` (`synop-nn::world_physical`)
- **위치**: `crates/synop-nn/src/world_physical.rs`.
- **열거형 및 안전 설정**:
  - `ActionHeadMode::{DirectRegression, FlowVelocity}`.
  - `ActionSafetyConfig`(`min_bounds`, `max_bounds`, `max_delta_per_step`, `enforce_finite`; `symmetric`, `validate`, `enforce_on_chunk`) — **필수 `GATE-07` `F32`/`F64` dtype 검사**(BF16/FP16/INT8 액추에이터 출력 거부), `NaN`/`Inf` 즉시 차단, `prev_proprio` 기준 순차 슬루율 제한, DoF별 하드 작업 공간 클램핑을 강제합니다.
- **메서드 및 트레이트**:
  - `forward_action_with_overlay(...)` — `DirectRegression`은 안전 클램핑된 `[B, H, D_action]`을 반환하고, `FlowVelocity`는 비클램핑 속도장 $v_\theta(x_t, t, c)$를 반환합니다.
  - `denoise_action_chunk(...)` — 결정론적 L0 `Philox4x32` 가우시안 노이즈로부터 `NoiseFlowScheduler` 기반 `num_steps` 적분 후 최종 청크에 `ActionSafetyConfig`를 강제합니다.
  - `Module` 및 `PortModule`(`ParamOverlay` LoRA 지원) 구현.
- **FFI 노출**: `synop_nn_action_head_{new,free,forward}` (`SynopNnActionHeadHandle`) 및 Layer 4 `synop_model_action_safety_bounds_{new,free,clamp}` (`crates/synop-ffi/src/model/multimodal.rs`) -> Rust, Python(`synop.nn.ContinuousActionHead`), TypeScript, C99/C++20, C#, Java 23.

---

### 5.4 비동기 듀얼 시스템 S2 VLM <-> S1 고주파 제어 런타임

- **논문 인용**: GR00T N1 ([arXiv:2503.14734](https://arxiv.org/abs/2503.14734)), Helix (Figure AI Feb 2025), SmolVLA ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844)), InternVLA-N1 / DualVLN ([arXiv:2512.08186](https://arxiv.org/abs/2512.08186)), InternVLA-M1 ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)), $\pi_{0.5}$ ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)) + RTC ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)).
- **핵심 통찰 및 수식**: 휴머노이드 및 민첩한 이동 조작 제어는 저주파 의미 계획(**System 2**: 2–9 Hz VLM/VLN)과 고주파 반응형 모터 실행(**System 1**: 50–200 Hz, 5–20 ms 틱)을 비동기로 분리합니다. 물리적 안전을 위해 단조 증가 계획 에포크, RTC 청크 스티칭, 지연 계획 감시 감쇠($a_t = \gamma_{\text{damp}} a_{t-1}$ when `now_ms - issued_at_ms > max_stale_ms`), 청크 언더런 감쇠, 틱별 크기/슬루 클램핑, 즉시 비상 정지가 필수적입니다.

#### 객체 27: `AsyncDualSystemCoordinator`, `ActionSafetySpec`, `RtcChunkConfig` 및 `System2LatentPlan` (`synop-serve`)
- **위치**: `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **구조체**:
  - `ActionSafetySpec`(`action_dim`, `max_abs_action`, `max_delta_per_tick`, `emergency_stop`; `validate()`).
  - `RtcChunkConfig`(`chunk_horizon`, `committed_prefix_len`, `inference_delay_steps`, `soft_mask_decay`; `validate()`).
  - `System2LatentPlan`(`epoch: u64`, `issued_at_ms: f64`, `latent_goal: Vec<f32>`, `subtask_tag: String`).
  - `DualSystemTickOutput`(`action`, `active_plan_epoch`, `plan_age_ms`, `stale_plan_fallback`, `emergency_stopped`, `clamped_by_safety`, `chunk_step_idx`, `tick_jitter_ms`).
  - `DualSystemTelemetry`(`total_ticks`, `system2_plans_published`, `system1_chunks_stitched`, `rtc_prefix_steps_preserved`, `rtc_transition_steps_blended`, `stale_plan_ticks`, `safety_clamp_events`, `emergency_stop_ticks`, `max_tick_jitter_ms`, `mean_tick_jitter_ms`).
- **메서드 및 실시간 안전 계층**:
  - `new(safety, rtc_config, nominal_tick_ms, max_stale_ms)`, `with_stale_damping(factor)`(`DEFAULT_STALE_DAMPING = 0.85`), `set_emergency_stop(enabled)`.
  - `publish_system2_plan(plan)` — 엄격 증가 `epoch`, 단조 비감소 `issued_at_ms`, 유한 비어 있지 않은 `latent_goal`을 검증합니다.
  - `submit_system1_chunk(plan_epoch, raw_chunk, now_ms)` — `active_chunk` 잔여 꼬리에 새 청크를 RTC 스티칭(`0..committed_prefix_len` 동일 보존, `committed_prefix_len..+inference_delay_steps` 지수 블렌딩 $w_{\text{old}} = \exp(-\lambda k)$)하고 전 스텝에 `ActionSafetySpec`을 순차 적용합니다.
  - `control_tick(now_ms) -> ServeResult<DualSystemTickOutput>` — 비단조 타임스탬프 거부, 틱 지터 `|dt - nominal_tick_ms|` 계측, 우선순위 안전 계층 강제: (1) `emergency_stop` 시 즉시 영벡터 출력, (2) 계획 부재 또는 `plan_age_ms > max_stale_ms` 시 곱셈 속도 감쇠, (3) S1 청크 소진(언더런) 시 안전 감쇠, (4) 최종 `clamp_action_step`(`|a_t - a_{t-1}| <= max_delta_per_tick`, `|a_t| <= max_abs_action`).
- **FFI 노출**: Rust 네이티브 Layer 5 순수 추론 코디네이터(`INV-5`; `SynOP-Serve::modalities::vla::UniversalVlaEngine` 세션별 통합).

---

### 5.5 로보틱스 및 플로우 정책 강화학습: ReinFlow, Flow Q-Learning(FQL) 및 Action-Chunk PPO

#### 5.5.1 ReinFlow — 플로우 매칭 정책의 온라인 강화학습
- **논문 인용**: Tonghe Zhang, Chao Yu, Sichang Su, Yu Wang (CMU / Tsinghua / UT Austin), *"ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning"*, NeurIPS 2025, [arXiv:2505.22094](https://arxiv.org/abs/2505.22094).
- **핵심 통찰 및 수식**: 결정론적 ODE 플로우 경로는 다루기 쉬운 액션 우도가 없고 온라인 RL 탐색이 붕괴합니다. ReinFlow는 $K$개 디노이징 스텝 각각에 학습 가능한 유계 가우시안 탐색 잡음 $\sigma_{k,d} = \exp(\log\sigma_{k,d})$을 주입하여 정확한 닫힌형 궤적 로그 우도와 결합 미분 엔트로피를 얻습니다:
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \sum_{d=0}^{D-1} -\frac{1}{2}\!\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right), \quad H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1}\!\left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right)$$
  클립된 PPO/GRPO 대리 목적함수 $\mathcal{L} = -\min(r A, \operatorname{clip}(r) A) - c_H H(\pi_\theta) + \beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$의 정확한 해석적 기울기는 다음과 같습니다:
  $$\frac{\partial \log \pi_\theta}{\partial \mu_{k,d}} = \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \log \pi_\theta}{\partial \log\sigma_{k,d}} = \frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1$$

##### 객체 28: `ReinFlowTrainer`, `ReinFlowConfig`, `reinflow_gaussian_log_prob` 및 `reinflow_step_loss` (`synop-framework::rl`)
- **위치**: `crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`.
- **타입**: `ReinFlowConfig`(`clip_low = 0.2`, `clip_high = 0.2`, `entropy_coef = 0.01`, `kl_beta = 0.02`, `kl_estimator = KlEstimator::K3`, `min_log_sigma = -10.0`, `max_log_sigma = 2.0`, `use_dr_grpo = false`), `ReinFlowTrajectoryInput<'a>`, `ReinFlowStepOutput`, `ReinFlowGroupReport`, `ReinFlowTrainer`.
- **함수 및 메서드**:
  - `reinflow_gaussian_log_prob(mu, log_sigma, next_actions) -> (total_lp, per_step_lps)`.
  - `reinflow_step_loss(...) -> ReinFlowStepOutput` — 지수 오버플로우 방지를 위해 `log_ratio`를 `[-20, 20]`으로 클램핑하고, 정확한 해석적 `d_mu`와 `d_log_sigma`(엔트로피 보너스 `-entropy_coef` 반영) 및 Schulman `K1`/`K2`/`K3` 참조 KL을 산출합니다.
  - `ReinFlowTrainer::{new, with_callback, step_trajectory, step_group, reset_telemetry}` — `step_group`은 동일 `group_id` 궤적에 대해 표준 GRPO 또는 Dr.GRPO 정규화를 수행하고 항목별 기울기를 $1/B$로 스케일합니다.
- **불변량**: `[min_log_sigma, max_log_sigma]`(전역 허용 `[-20.0, 10.0]`) 이탈 시 즉시 거부하여 $\sigma \to 0$ 특이점과 발산을 차단합니다.
- **7개 언어 FFI 노출**: `synop_reinflow_step_loss` (`crates/synop-ffi/src/rl/multimodal_training.rs`) 및 크기 고정 POD `SynopReinFlowConfig`(`56 B`, `align(8)`), `SynopReinFlowResult`(`64 B`, `align(8)`) -> Rust, Python, TypeScript, C99/C++20, C#, Java 23, Go 전체 지원.

#### 5.5.2 Flow Q-Learning (FQL) — 무-BPTT 오프라인/온라인 플로우 RL
- **논문 인용**: Seohong Park, Qiyang Li, Sergey Levine (UC Berkeley), *"Flow Q-Learning"*, ICML 2025, [arXiv:2502.02538](https://arxiv.org/abs/2502.02538).
- **핵심 통찰 및 수식**: 다중 스텝 플로우 ODE 솔버를 관통하는 Q-기울기 역전파(BPTT)는 기울기 폭발/소실로 극도로 불안정합니다. FQL은 **ODE 역전파 0회**의 3항 결합 갱신으로 다중 스텝 표현력과 단일 스텝 RL 최적화를 분리합니다:
  $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\big\|v_\theta(a_t, s, t) - (a_1 - a_0)\big\|_2^2, \qquad \mathcal{L}_Q = \Big(Q_\psi(s, a) - \big(r + \gamma(1 - d) Q_{\bar{\psi}}(s', a')\big)\Big)^2$$
  $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{1\text{step}}) + \frac{\alpha_{\text{distill}}}{D}\big\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\big\|_2^2$$
  이를 통해 정확한 닫힌형 기울기 `d_v_pred`, `d_q_pred`, `d_a_1step = actor_weight * (-d_q_da + alpha_distill * (2 / D) * (a_1step - a_flow_sg))`을 산출합니다.

##### 객체 29: `FlowQlearningTrainer`, `FlowQlearningConfig`, `flow_bc_interpolant` 및 `fql_step` (`synop-framework::rl`)
- **위치**: `crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`.
- **타입**: `FlowQlearningConfig`(`gamma = 0.99`, `alpha_distill = 10.0`, `bc_weight = 1.0`, `critic_weight = 1.0`, `actor_weight = 1.0`), `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `FlowQlearningTrainer`.
- **함수 및 메서드**:
  - `flow_bc_interpolant(a0_noise, a1_data, t)` — `t in [0, 1]` 검증 및 선형 보간 $(1 - t) a_0 + t a_1$ 계산.
  - `fql_step(input, cfg) -> FrameworkResult<FqlStepOutput>` — 3항 손실과 정확한 해석적 `(d_v_pred, d_q_pred, d_a_1step)` 및 `fql/*` 텔레메트리 반환.
  - `FlowQlearningTrainer::{new, with_callback, step_fql, step_fql_batch, reset_telemetry}` — 배치별 누적 평균 BC·크리틱·액터·증류 MSE·Q-값 추적.
- **7개 언어 FFI 노출**: `synop_fql_step` (`crates/synop-ffi/src/rl/multimodal_training.rs`) 및 크기 고정 POD `SynopFqlConfig`(`40 B`, `align(8)`), `SynopFqlResult`(`64 B`, `align(8)`) -> Rust, Python, TypeScript, C99/C++20, C#, Java 23, Go 전체 지원.

#### 5.5.3 안전 클램핑 및 Dyna/WAM 상상 혼합 기반 Action-Chunk PPO
- **논문 인용**: PPO ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)), ACT ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)), DreamerV3 ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104)).

##### 객체 30: `RoboticsChunkPpoTrainer`, `RoboticsChunkPpoConfig` 및 `clamp_action_chunk_safe` (`synop-framework::rl`)
- **위치**: `crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`.
- **`clamp_action_chunk_safe(raw_chunk, horizon, action_dim, low, high, max_delta) -> FrameworkResult<(Vec<f32>, u32)>`**: 비유한 입력 즉시 거부, 관절 위치 범위 `[low[d], high[d]]` 및 연속 슬루율 `|a[t,d] - a[t-1,d]| <= max_delta` 강제, 보상 셰이핑용 위반 횟수 반환.
- **`RoboticsChunkPpoConfig` 필드**: `train`, `rollout_chunks`(`16`), `ppo_epochs`(`4`), `gamma`(`0.99`), `gae_lambda`(`0.95`), `clip_range`(`0.2`), `vf_coef`(`0.5`), `entropy_coef`(`0.005`), `kl_beta`(`0.05`), `kl_estimator`(`K3`), `safety_penalty_coef`(`0.1`), `enforce_safety_bounds`(`true`), `imagination_horizon`(`0`), `imagined_loss_weight`(`0.5`).
- **`RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`**: 후퇴 수평선 액션 청크를 수집하고, 안전 클램핑 발생 시 수정된 액션의 로그 확률을 재평가하며, 위반 페널티가 반영된 보상으로 실측 GAE를 계산합니다. `ChunkWorldImaginer`가 연결된 경우 Dyna/WAM 합성 청크에 분할 GAE를 적용해 $1 / (1 + w_{\text{imag}})$ 정규화 비율로 정책 기울기를 혼합하고, 사전학습 BC/VLA 참조 KL 앵커링과 `WeightSyncPort` 가중치 동기화를 수행합니다.
- **FFI 노출**: Rust 네이티브 제네릭 Layer 6 트레이너(`ActionChunkPolicy`, `ActionChunkEnv`, `ChunkWorldImaginer` SPI 트레이트 기반).

---

### 5.6 `SynOP-Serve` 범용 로보틱스 VLA 서빙 엔진

- **논문 인용**: $\pi_0$ ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)), $\pi_{0.5}$ ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)), FAST ([arXiv:2501.09747](https://arxiv.org/abs/2501.09747)), RTC ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)), GR00T N1 ([arXiv:2503.14734](https://arxiv.org/abs/2503.14734)), Helix (Figure AI 2025), SmolVLA ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844)), InternVLA-N1 ([arXiv:2512.08186](https://arxiv.org/abs/2512.08186)), InternVLA-M1 ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)), RDT-1B ([arXiv:2410.07864](https://arxiv.org/abs/2410.07864)), CogACT ([arXiv:2411.19650](https://arxiv.org/abs/2411.19650)), OpenVLA ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)), OpenVLA-OFT ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)), RT-2 ([arXiv:2307.15818](https://arxiv.org/abs/2307.15818)), Octo ([arXiv:2405.12213](https://arxiv.org/abs/2405.12213)), ACT ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)).

#### 객체 31: `UniversalVlaEngine` 및 로보틱스 VLA 구성 요소 (`SynOP-Serve/src/modalities/vla.rs`)
- **아키텍처 계열(`VlaArchFamily`) 및 14종 모델 카탈로그(`VlaCatalogEntry`)**:
  - `FlowMatchingExpert` (11종: `pi0`, `pi0_5`, `pi0_5_fast_rtc`, `gr00t_n1`, `groot_n1_async`, `helix`, `internvla_n1`, `internvla_m1`, `smolvla`, `rdt_1b`, `cogact`) — `SiglipVisionEncoder` 멀티카메라 패치 인코더 + `ProprioEncoder` + 공유 `UniversalLlmEngine` KV 캐시 백본 + `FlowActionExpert`(AdaLN-Zero 교차 어텐션 트랜스포머 및 `NoiseFlowScheduler` Rectified Flow 오일러 ODE 적분기).
  - `DiscreteActionToken` (3종: `openvla`, `rt2`, `octo`) — 1비트 `GrammarBitmaskFsm`(`synop_serve::compile_action_chunk_fsm`) 제약 디코딩으로 `horizon * action_dim`개의 유효한 256-빈 이산 액션 토큰과 EOS만 방출하도록 수학적으로 강제한 뒤 `ActionNormStats`(`quantize_bin`, `dequantize_bin`, `dequantize_tokens`, `normalize_continuous_dim`, `unnormalize_chunk`)로 물리 단위로 역양자화합니다.
- **폐루프 실시간 안전·제어 서브시스템**:
  - `TemporalEnsembler` — ACT/OpenVLA/$\pi_0$ 지수 가중 시간 앙상블($w(\text{age}) = e^{-k \cdot \text{age}} / \sum_j e^{-k \cdot \text{age}_j}$), Layer 4 `ControlWindowSlot` 연동.
  - `enforce_action_safety` — 4단계 안전 장벽: (1) `NaN`/`Inf` 시 직전 안전 명령 유지 비상 정지 폴백, (2) Layer 4 `ActionSafetyBounds`(`ActionConstraintMode::ContinuousSafetyBounds`), (3) 선택적 2차 저크/가속도 제한(`max_accel_per_step`), (4) DoF별 속도 제한(`max_delta_per_step`).
  - **통합 프론티어 제어 API**: `encode_action_chunk_fast_dct`, `decode_action_chunk_fast_dct`, `stitch_rtc_action_chunk`, `build_rtc_training_prefix_mask`, `init_dual_system_coordinator`, `init_default_dual_system_coordinator`(`helix` 5.0 ms / 200 Hz, `groot_n1_async` 8.33 ms / 120 Hz, `pi0_5_fast_rtc`·`internvla_n1` 20.0 ms / 50 Hz 자동 구성), `publish_system2_vlm_plan`, `submit_system1_rtc_chunk`, `step_system1_control_tick`, `set_dual_system_emergency_stop`, `dual_system_telemetry`.
  - **WAM / MPC 및 온라인 RL 훅**: `propose_action_candidates`(`UniversalLlmEngine::fork_sequence` 기반 0-재계산 CoW 분기로 WAM/MPC Best-of-N 후보 생성) 및 `LiveActionChunkAdapter` 실시간 정책 갱신 메서드(`predict_action_chunk_with_logprob`, `evaluate_action_chunk_logprob`, `update_live_action_adapter`, `apply_action_chunk_grad_step`).
- **FFI 노출**: 외부 `SynOP-Serve` Rust 서빙 엔진(`INV-5` 격리).

---

## 6. 7개 언어 FFI 노출 및 POD 크기 잠금 검증 매트릭스

SynOP은 `crates/synop-ffi`(`libsynop_ffi`, `ffi_guard` 패닉 방화벽·`1032 B` `!needs_drop` TLS `ErrorSlot`·4계층 POD 크기 검증)를 통해 Layer 1·3·4·6 음성·오디오 및 로보틱스 프리미티브를 노출합니다.

### 6.1 7개 언어 직접 노출 프론티어 프리미티브 (Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go 1.22+)

| 계층 | Rust 코어 객체 | C99 ABI 심볼 (`libsynop_ffi`) | Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | C# / .NET 8 (`SynOP.*`) | Java 23 Panama (`rs.synop.*`) | Go 1.22+ (`synop.*`) |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| L1 | `tdt_transducer_forward_loss` | `synop_tdt_transducer_forward_loss` | `compute.tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| L1 | `tdt_greedy_decode` | `synop_tdt_greedy_decode` | `compute.tdt_greedy_decode` | `compute.tdtGreedyDecode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| L1 | `fast_dct_action_encode` | `synop_fast_dct_action_encode` | `compute.fast_dct_action_encode` | `compute.fastDctActionEncode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| L1 | `fast_dct_action_decode` | `synop_fast_dct_action_decode` | `compute.fast_dct_action_decode` | `compute.fastDctActionDecode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| L3 | `RtcChunkStitcher::blend_prefix_inpaint` | `synop_rtc_blend_prefix_inpaint` | `nn.rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| L6 | `negative_wer_reward` | `synop_negative_wer_reward` | `rl.negative_wer_reward` | `rl.negativeWerReward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| L6 | `reinflow_step_loss` | `synop_reinflow_step_loss` | `rl.reinflow_step_loss` | `rl.reinflowStepLoss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| L6 | `fql_step` | `synop_fql_step` | `rl.fql_step` | `rl.fqlStep` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 6.2 오디오·물리 월드 모델·트레이너 FFI 핸들 및 크기 고정 POD 요약

| 분류 | Rust 코어 객체 | C99 ABI 심볼 | POD / 핸들 크기 | 언어 지원 범위 |
| :--- | :--- | :--- | :---: | :--- |
| L1 CTC / RNN-T | `ctc_loss_fwd_bwd`, `rnnt_loss_fwd_bwd` | `synop_compute_ctc_loss_fwd_bwd`, `synop_audio_rnnt_loss_fwd_bwd` | 텐서 핸들 | Rust, Py, TS, C/C++, C#, Java 23 (Go는 C99 ABI 경유) |
| L1 오디오 DSP | 스펙트럼/DSP 커널 24종 (`stft_ex`, `griffin_lim`, `mfcc`, `spec_augment_batch` 등) | `synop_audio_*` (`synop_c_audio.h`) | `SynopAudioStftConfig`(`20 B`), `SynopAudioCatalog`(`72 B`) | Rust, Py, TS, C/C++, C#, Java 23 (Go는 C99 ABI 경유) |
| L3 오디오 모델·프론트엔드 | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer`, `FsqQuantizer`, 프론트엔드 10종 | `synop_audio_{conformer_block,rnnt_model,rvq,fsq,...}_*` | 8B 불투명 핸들 | Rust, Py, TS, C/C++, C#, Java 23 (Go는 C99 ABI 경유) |
| L3/L4 물리 제어 | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyBounds` | `synop_nn_action_dynamics_*`, `synop_nn_action_head_*`, `synop_model_action_safety_bounds_*` | 8B 불투명 핸들 | Rust, Py, TS, C/C++, C#, Java 23 (Go는 C99 ABI 경유) |
| L6 오디오 트레이너 | `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`, `audio_text_alignment_loss` | `synop_rl_audio_lm_{grpo,dpo,opd}_trainer_*`, `synop_rl_audio_text_alignment_loss` | `176 B` / `128 B` / `144 B` / `32 B` POD | Rust, Py, TS, C/C++, C#, Java 23 (Go는 C99 ABI 경유) |
| L6 로보틱스 RL POD | `ReinFlowConfig`/`Result`, `FlowQlearningConfig`/`Result` | `synop_reinflow_step_loss`, `synop_fql_step` | `56 B` / `64 B` / `40 B` / `64 B` POD | 7개 언어 전체 |
| Rust 네이티브 오케스트레이터 | `TdtTransducerHead`, `ErgodicSlidingWindowEncoder`, `DelayedStreamsCodecAdapter`, `UnifiedAsrStreamController`, `AsyncDualSystemCoordinator`, `OfflineStreamingConsistencyTrainer`, `RoboticsChunkPpoTrainer`, `SynOP-Serve` 엔진 | Rust 크레이트 API (`synop_audio`, `synop_serve`, `synop_framework`, `synop_llm_serve`) | 무오버헤드 네이티브 Rust | Rust 및 `SynOP-Serve` 서비스 계층 |

---

:::details 검증 및 아키텍처 불변량 체크리스트
- **계층 격리 (`INV-5`)**: `crates/synop-serve/src/exec/multimodal_runtime.rs`는 Layer 6(`synop-framework`) 심볼을 단 하나도 임포트하지 않으며 학습 루프와 옵티마이저가 완전히 배제되어 있습니다.
- **액추에이터 수치 정밀도 (`GATE-07`)**: `ContinuousActionHead::ActionSafetyConfig::enforce_on_chunk`(`synop-nn`)와 `UniversalVlaEngine::enforce_action_safety`(`SynOP-Serve`) 모두 `F32`/`F64` 정밀도를 강제하고 비유한(`NaN`/`Inf`) 제어 명령 시 즉시 거부하거나 비상 정지 폴백으로 전환합니다.
- **유한 스트리밍 메모리**: `ErgodicSlidingWindowEncoder`는 `k_ring`/`v_ring`을 `<= window_size * d_model`로 절단·축소(`shrink_to`)하며, `AsrStreamSession`은 `StreamingLowLatency` 모드에서 `frame_buffer`를 `<= ergodic_window_frames`로 제한하고, `AudioStreamEngine`은 `PagedAttentionSink` 축출과 원자적 CoW 바지인 롤백을 결합합니다.
- **결정론적 재현성**: `griffin_lim`, `spec_augment`, `spec_augment_batch`, `ContinuousActionHead::denoise_action_chunk`, `FlowActionExpert::denoise_action_chunk`의 모든 확률 과정은 결정론적 `Philox4x32` 또는 `SplitMix64` PRNG 스트림에서 파생됩니다.
:::
