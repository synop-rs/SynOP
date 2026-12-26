# Multimodal, Looped Diffusion, Intern-S2-Mobius, Streaming ASR, Video/World & Physical AI Architecture

:::tldr
- **Unified 6-Domain Architecture** | SynOP unifies **Image Diffusion & Flow Matching**, **Looped Diffusion**, **Shanghai AI Lab Intern Series & `Intern-S2-Mobius`**, **Streaming ASR & Full-Duplex Speech**, **Video Generation & World Models**, and **Physical AI / Robotics VLA & WAM** onto one strict, model-agnostic layered substrate (`L0 HAL` -> `L1 synop-compute` -> `L3 synop-nn / synop-vision / synop-audio` -> `L5 synop-serve` -> `L6 synop-framework` -> External `SynOP-Serve`).
- **Strict Taxonomy & Isolation** | Pure inference runtimes in Layer 5 preserve `INV-5` (zero training loops, zero optimizers, zero model-family branches); Layer 6 strictly separates `distill::` (11 non-RL distillation/direct-reward trainers), `rl::` (15 online/offline RL trainers), `alignment::` (4 offline preference trainers), and `supervised::` (1 SFT trainer) for **31 live trainers**.
- **7-Language Polyglot Parity** | **15 new C99 FFI symbols** (`1,857` total) and **8 fixed-layout PODs** (`193` total) expose zero-dependency compute, looped diffusion, RTC inpainting, distillation, and robotics RL primitives across **Rust, Python (zero-NumPy), TypeScript (Node-API v9), C99/C++20, C#/.NET 8, Java 23 (Panama FFM), and Go 1.22+ (cgo)**.
:::

---

## 1. Strict 6-Layer Ownership Map Across All 6 Domains

Rather than duplicating modality-specific pipelines, SynOP decomposes all six frontier domains into orthogonal, model-agnostic primitives owned by their exact acyclic architectural layer. Concrete model checkpoints and serving catalogs (e.g., `intern_s2_mobius`, `internvl3_5`, `internvideo3`, `internvla_n1`, `looped_dit`, `loop_mdm`, `parakeet_tdt`, `moonshine_v2`, `wan2_2_moe`, `pi0_5_fast_rtc`, `helix`) remain strictly outside core crates in standalone **`SynOP-Serve`** under `INV-5`.

```mermaid
flowchart TD
    subgraph L0["Layer 0: synop-hal (ZERO_EXT)"]
        H0["StreamL2PinGuard &amp; L2AccessPolicyWindow<br/>CUDA Persisting L2 Pinning for Shared FFN / Looped Core"]:::copper
    end

    subgraph L1["Layer 1: synop-compute (CPU + CUDA NVRTC, ZERO_EXT)"]
        C1["radial_spatiotemporal_attn &amp;<br/>svg2_semantic_block_sparse_attn"]:::teal
        C2["sage_smooth_quant_attn<br/>Channel-Smoothed INT8 Attention"]:::teal
        C3["tdt_transducer_forward_loss &amp;<br/>tdt_greedy_decode (Token + Duration)"]:::teal
        C4["fast_dct_action_encode &amp;<br/>fast_dct_action_decode (FAST DCT-II)"]:::teal
    end

    subgraph L3["Layer 3: synop-nn / synop-vision / synop-audio"]
        N1["Diffusion &amp; Looped Core (synop-nn)<br/>FlowMapConditioner · LoopedDiTBlock · DualLoopStateCarry<br/>TaylorSeerForecaster · LatentCycleShiftSchedule"]:::teal
        N2["Intern-S2-Mobius &amp; Routers (synop-nn / synop-vision)<br/>SharedMemoryFfnPool · MobiusBackwardResidual · MobiusDecoupledBlock<br/>VisualResolutionRouter (ViR) · HierarchicalVideoCompressor (HiCo)"]:::teal
        N3["Streaming Speech &amp; Physical AI (synop-audio / synop-nn / synop-vision)<br/>TdtTransducerHead · ErgodicSlidingWindowEncoder · DelayedStreamsCodecAdapter<br/>RtcChunkStitcher · Vjepa3dPredictorBlock"]:::teal
    end

    subgraph L5["Layer 5: synop-serve (Pure Inference, INV-5: 0 Framework)"]
        S1["Diffusion &amp; Vision Runtimes<br/>DiffusionStepCacheRuntime (TeaCache + TaylorSeer)<br/>DecoupledVisionPrefillPipeline (DvD)"]:::copper
        S2["Video &amp; Audio Streaming Runtimes<br/>RollingVideoKvCache · FramePackContextCompressor<br/>UnifiedAsrStreamController · AsrStreamSession"]:::copper
        S3["Physical AI Control Runtime<br/>AsyncDualSystemCoordinator (S2 VLM + S1 200Hz RTC)<br/>ActionSafetySpec &amp; CoW Bounds"]:::copper
    end

    subgraph L6["Layer 6: synop-framework (31 Live Trainers, Strict Taxonomy)"]
        F1["distill:: (11 Non-RL)<br/>MeanFlowTrainer · ShortcutScfmTrainer · CausVidWorldDistillTrainer<br/>OfflineStreamingConsistencyTrainer · DepthDistillation · SelfForcing"]:::slate
        F2["rl:: (15 Pure RL)<br/>FlowGrpoTrainer (+ GrpoGuardConfig) · AudioLmGrpo (+ -WER)<br/>CascadeRlOrchestrator · ReinFlowTrainer · FlowQlearningTrainer (FQL)"]:::slate
        F3["alignment:: (4) &amp; supervised:: (1)<br/>DpoTrainer · DiffusionDpo · AudioLmDpo · RewardTrainer · SftTrainer"]:::slate
    end

    subgraph EXT["External: SynOP-Serve (Model Catalog, INV-5 Isolated)"]
        E1["Image / Looped / VideoGen<br/>FLUX · Looped-DiT · LoopMDM · Wan2.2 · FramePack"]:::warn
        E2["Intern &amp; Speech / VLA Catalog<br/>Intern-S2-Mobius · InternVL3.5 · Parakeet-TDT · Moonshine v2<br/>pi0.5-FAST-RTC · GR00T N1 · Helix · InternVLA-N1 · V-JEPA 2-AC"]:::warn
    end

    H0 --> C1
    H0 --> N2
    C1 --> N1
    C2 --> N1
    C3 --> N3
    C4 --> N3
    N1 --> S1
    N2 --> S1
    N3 --> S2
    N3 --> S3
    N1 --> F1
    N2 --> F2
    N3 --> F2
    F3 --> F2
    S1 --> E1
    S2 --> E2
    S3 --> E2
    F1 -.->|"WeightHotSwap (1-Way)"| E1
    F2 -.->|"WeightHotSwap (1-Way)"| E2
```

---

## 2. Domain-by-Domain Technical Architecture

### 2.1 Domain 1 — Image Diffusion & Flow Matching

SynOP separates flow-map conditioning, inference feature forecasting, quantized attention, few-step flow distillation (`distill::`), and variance-regulated online RL (`rl::`) across Layers 1, 3, 5, and 6:

- **Channel-Smoothed Quantized Attention (L1 `synop-compute::sage_smooth_quant_attn`)**: Subtracts per-channel key means $\bar{K}_c$ before block-wise INT8 quantization (`block_size`, default `16`) and rescales $Q K^\top$ dot products cleanly, preserving softmax shift invariance even under $\pm 500$ channel outliers while keeping identical CPU and CUDA NVRTC paths.
- **Unified Flow-Map Conditioning & Forecasting (L3 `synop-nn`)**:
  - `TransportFormulation` unifies `RectifiedFlow`, `MeanFlow { r_t_ratio }`, `ShortcutFlow { step_size_d }`, `DiffusionForcing { per_frame_t }`, and `FlowSdeExploration { sigma_scale }`.
  - `FlowMapConditioner` encodes primary timestep $t$ paired with secondary interval endpoint $r$ (MeanFlow) or step size $d$ (Shortcut/SCFM) through sinusoidal Fourier embeddings and validated conditioning channels.
  - `TaylorSeerForecaster` implements `FeatureCacheForecaster`, extrapolating denoising-step hidden activations via finite-difference $k$-th order Taylor polynomials between full DiT evaluations.
- **Step-Skip Caching Runtime (L5 `synop-serve::DiffusionStepCacheRuntime`)**: Combines `DiffusionCachePolicy` (TeaCache relative-L1 embedding drift gating + TaylorSeer finite-difference forecasting) with lock-free `DiffusionCacheTelemetry` under `INV-5`.
- **1-Step & Few-Step Velocity Distillation (L6 `synop-framework::distill`)**:
  - **`MeanFlowTrainer` (`mean_flow_step`, `MeanFlowConfig`)**: Learns average velocity $u_\theta(z_t, r, t)$ over $[r, t]$ via the MeanFlow JVP identity:
    $$u_{\text{target}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad \mathcal{L}_{\text{MF}} = \frac{\|u_\theta - u_{\text{target}}\|_2^2}{\big(\|u_\theta - u_{\text{target}}\|_2^2 + c\big)^{p}}$$
    with optional `jvp_clip_norm` stabilization and exact analytical gradient `d_u_pred`.
  - **`ShortcutScfmTrainer` (`shortcut_scfm_step`, `ShortcutScfmConfig`)**: Enforces two-step self-consistency $s_{\text{target}} = \frac{1}{2}(s_1 + s_2)$ for double step size $2d$ (`sc_weight = 1.0`), optionally anchored by base flow matching (`fm_weight = 0.25`) and cumulative trajectory consistency (`cumulative_weight = 0.1`).
- **Variance-Regulated Flow RL (L6 `synop-framework::rl::GrpoGuardConfig`)**: Extends `FlowGrpoTrainer` via `grpo_guard_regulated_ratio`, normalizing per-timestep cross-group log-ratio variance toward `target_std` (`0.2`) before asymmetric clipping (`eps_low = 0.2`, `eps_high = 0.28`), preventing reward hacking caused by high-noise timestep ratio dispersion.

### 2.2 Domain 2 — Looped Diffusion (`Looped-DiT` · `LoopMDM` · `dLoop` · Latent Cycle Shift)

Looped diffusion iterates a shared core across two orthogonal axes: external denoising timesteps $t$ and internal depth loops $k$. SynOP integrates these directly with Layer 0 L2 pinning and Layer 5 `CrossLoop` / `CDB` / `LoopFold` runtimes:

- **`LoopedDiTBlock` (`synop-nn`)**: Executes a weight-tied DiT core $K$ times per denoising step with `zero_init_adaln`, loop-indexed AdaLN conditioning (`adaln_rmsnorm`), self-modulating attention to prevent inter-loop feature collapse, and intermediate-loop deep supervision hooks (`forward_looped`, `forward_looped_with_overlay`).
- **`DualLoopStateCarry` (`synop-nn`)**: Implements dual-axis recurrent state persistence for masked and continuous looped diffusion (`LoopMDM`, `dLoop`, *Don't Restart the Loop*) — preserving both **horizontal carry** across external denoising steps $t \to t - 1$ and **vertical carry** across internal depth iterations $k \to k + 1$ without resetting latent state at loop seams.
- **`LatentCycleShiftSchedule` & `latent_cycle_shift_frames` (`synop-nn`)**: Applies deterministic temporal circular shifts (`shift_offset = step_idx * stride % num_frames`) and exact inverse unshifts on 4D `[B, F, S, D]` video latent token tensors across denoising steps, producing seamless looping videos with zero additional training parameters.
- **Intra-Block Causal Looped Speculation**: Composes `DFlashBlockDiffusionDrafter` with `DLoopSpeculativeDrafter<D>` for confidence-gated multi-stage parallel drafting (see [Looped Models & DLoop Acceleration](looped-models-and-dloop-acceleration.md)).

### 2.3 Domain 3 — Shanghai AI Lab Intern Series & `Intern-S2-Mobius`

SynOP implements the model-agnostic building blocks of the Intern ecosystem — including `Intern-S2-Mobius` (`Mobius-v0`) decoupled knowledge/reasoning, `InternVL3.5` dynamic vision routing/deployment/Cascade RL, and `InternVideo` hierarchical video compression — across Layers 0, 3, 5, and 6:

- **Decoupled Knowledge & Reasoning (`Intern-S2-Mobius` / `Mobius-v0`, L3 `synop-nn` + L0/L5 L2 Pinning)**:
  - **`SharedMemoryFfnPool`**: Central globally shared FFN memory bank queried across recurrent reasoning steps rather than duplicating per-layer static FFNs. Pairs directly with Layer 0 `StreamL2PinGuard` and Layer 5 `LoopedL2ResidencyPlanner` to pin active shared-FFN weight slabs in GPU L2 cache.
  - **`MobiusBackwardResidual`**: Indirect backward residual connection allowing deeper reasoning passes to attend to shallow-layer representations while shallow layers access global shared context.
  - **`MobiusDecoupledBlock` & `MobiusAttentionReasoner`**: Coordinates multiple lightweight self-attention reasoners carrying hidden states across repeated queries into `SharedMemoryFfnPool`, returning structured `MobiusReasoningOutput`.
- **Dynamic Visual Token Routing & Video Compression (L3 `synop-vision`)**:
  - **`VisualResolutionRouter` (ViR, `InternVL3.5`)**: Scores per-patch visual complexity to route simple patches to compressed token budgets and complex patches to high-resolution streams (`VisualRoutingOutput`).
  - **`HierarchicalVideoCompressor` (HiCo, `InternVideo 2.5 / 3`)**: Compresses long-horizon video feature sequences hierarchically across temporal keyframes (`new_with_keyframe_stride`) while reporting `HiCoCompressionStats`.
- **Decoupled Vision-Language Deployment (L5 `synop-serve::DecoupledVisionPrefillPipeline`, DvD)**: Decouples asynchronous vision encoding (`VisionEncodeTicket`) from LLM text prefill/decode queues with lock-free `DvDTelemetry`, extending SynOP's disaggregated serving model cleanly to multimodal inputs.
- **Cascade RL (`InternVL3.5`, L6 `synop-framework::rl::CascadeRlOrchestrator`)**: Orchestrates serialized **Stage 1 Offline Preference Alignment (`alignment::` MPO/DPO)** into **Stage 2 Online RL (`rl::` GRPO)** under a unified `CascadeKlHandoff` KL budget (`total_kl_budget = 1.0`, `offline_kl_budget_fraction = 0.4`, `CascadeTransitionPolicy::{MinSteps, TargetMargin, Either, Both}`), cleanly bridging `alignment::` and `rl::` without blurring module boundaries.

### 2.4 Domain 4 — Speech Recognition (ASR) & Full-Duplex Streaming Audio

SynOP unifies duration-aware transducers, bounded-memory streaming encoders, full-duplex delayed codec streams, offline-streaming consistency distillation, and WER-based speech RL:

- **Token-and-Duration Transducer (L1 `synop-compute` + L3 `synop-audio`)**:
  - `tdt_transducer_forward_loss`: Exact log-semiring forward-backward lattice loss jointly scoring token logits `[B, T, U+1, V]` and duration-skip logits `[B, T, U+1, D]` over arbitrary integer frame-skip sets (e.g., `durations = [0, 1, 2, 4]`), skipping redundant acoustic frames natively on CPU and CUDA NVRTC.
  - `tdt_greedy_decode`: Deterministic frame-skipping greedy decoder returning `(tokens, timestamps, frames_skipped)` with bounded zero-duration emission safety (`max_symbols_per_step`).
  - `TdtTransducerHead` (`synop-audio`): Stateful joint encoder-predictor-duration head supporting streaming utterances (`greedy_decode_with_pred_state`).
- **Bounded-Memory Streaming & Full-Duplex Codecs (L3 `synop-audio` + L5 `synop-serve`)**:
  - `ErgodicSlidingWindowEncoder` (`Moonshine v2` pattern): Replaces $O(T^2)$ full-utterance encoder attention with sliding-window 1D-RoPE self-attention and bounded `ErgodicEncoderState` for constant-memory streaming chunks (`forward_streaming_chunk`).
  - `DelayedStreamsCodecAdapter` (`Moshi` / `Kyutai STT` pattern): Aligns multi-codebook acoustic frames with text tokens shifted by configurable `text_delay_frames` and `acoustic_delay` (`AlignedDuplexStreams`, `pack_joint_frame_tokens`).
  - `UnifiedAsrStreamController` & `AsrStreamSession` (`synop-serve`): Switches one checkpoint cleanly between `AsrExecutionMode` offline and streaming chunks, managing `AsrVadState`, `TdtEmittedToken` streaming emissions, and CoW barge-in rollback.
- **Streaming Distillation & Speech RL (L6 `synop-framework`)**:
  - `distill::OfflineStreamingConsistencyTrainer` (`AsrConsistencyConfig`, default `streaming_chunk_ms = 160.0`, `temperature = 2.0`, `ForwardKl`): Distills full-context offline acoustic-text distributions into low-latency causal streaming chunks (`asr_consistency_frame_step`, `asr_consistency_sequence_step`).
  - `rl::negative_wer_reward`: Exact dynamic-programming Levenshtein word edit distance returning $-\text{WER} \in (-\infty, 0.0]$ for `AudioLmGrpoTrainer`.

### 2.5 Domain 5 — Video Generation & Interactive World Models

Long-horizon video generation and interactive world simulation require sub-quadratic spatiotemporal attention, constant-budget rolling context compression, and causal exposure-bias-free distillation:

- **Sub-Quadratic Spatiotemporal Attention (L1 `synop-compute`)**:
  - `radial_spatiotemporal_attn` (`Radial Attention` pattern): Applies a static hierarchical $O(n \log n)$ spatiotemporal energy-decay band mask over `(frames, spatial_tokens, base_band_width)` with optional `causal_temporal` enforcement (strict zero future-frame leakage) and returns `(output, active_density)`.
  - `svg2_semantic_block_sparse_attn` (`Sparse VideoGen 2` pattern): Runs deterministic $k$-means clustering (`num_clusters`, `kmeans_iters`) to permute and attend strictly over the top-$K$ semantically relevant key/value clusters (`top_k_clusters`), returning `(output, active_density)` and reducing identically to dense SDPA when `top_k_clusters == num_clusters`.
- **Constant-Budget Rolling Video KV & Frame Packing (L5 `synop-serve`)**:
  - `FramePackContextCompressor` (`FramePackConfig`): Compresses historical video frames along a geometric importance pyramid (`tokens_at_level`) so total context tokens stay $O(1)$ regardless of video duration (`pack_middle_frames`).
  - `RollingVideoKvCache`: Tracks per-frame noise levels (`Diffusion Forcing` via `update_frame_noise`), manages `VideoFrameSlot` windows, supports atomic `rewind_to_frame(frame_idx)` for interactive rollbacks, and exposes `RollingVideoContextStats`.
- **Causal World-Model Distillation (L6 `synop-framework::distill::CausVidWorldDistillTrainer`)**: Combines score-matching (`score_matching_weight = 1.0`), DMD distribution matching (`dmd_weight = 0.5`, `normalize_dmd = true`), and `ActionGuidanceScores` (`action_guidance_weight = 0.25`) with temporal `frame_weight_decay` to distill bidirectional video DiTs into causal action-conditioned world models (`causvid_world_distill_step`).

### 2.6 Domain 6 — Physical AI, Robotics VLA & World Action Models (WAM)

Real-time robotic control bridges slow multimodal semantic planning (System 2 VLM at 7–9 Hz) with high-frequency continuous motor execution (System 1 Flow/Diffusion policy at 50–200 Hz) while enforcing deterministic action safety limits:

- **High-Frequency Continuous Action Codec (L1 `synop-compute::fast_dct_action_encode` / `decode`)**: Implements the $\pi_0$-FAST orthonormal DCT-II action tokenizer — transforming continuous `[..., horizon, action_dim]` motor chunks into scaled quantized `I32` spectral tokens (`fast_dct_action_encode(actions, scale)`) and reconstructing smooth continuous motor trajectories via inverse DCT-III (`fast_dct_action_decode(tokens, scale)`).
- **Real-Time Chunking (RTC) Prefix Inpainting (L3 `synop-nn::RtcChunkStitcher` & `rtc_blend_prefix_inpaint`)**: Freezes the committed action prefix of length `committed_prefix_len` during inference delay `delay_steps`, then smoothly blends the newly proposed chunk across the remaining horizon with an exponential soft mask (`soft_mask_decay`), eliminating jerk discontinuities at chunk boundaries.
- **3D-RoPE Latent World Predictor (L3 `synop-vision::Vjepa3dPredictorBlock`)**: Predicts future 3D spatiotemporal latent representations conditioned on continuous actions (`forward_predict`, `rollout_latent_plan`) and scores image-goal MPC trajectories (`mpc_goal_l1_energy`).
- **Asynchronous Dual-System Control Runtime (L5 `synop-serve::AsyncDualSystemCoordinator`)**: Coordinates slow System 2 latent-plan publication (`System2LatentPlan`, stale deadline checks) with high-frequency System 1 RTC prefix inpainting (`RtcChunkConfig`) and `GATE-07` `F32` CoW safety bounds (`ActionSafetySpec`: joint limits + consecutive slew-rate clamping + NaN e-stop), unifying `GR00T N1`, `Helix`, `SmolVLA`, `InternVLA-N1 (DualVLN)`, and `pi0.5 + RTC` onto one `INV-5` runtime.
- **Online & Offline Flow Policy RL (L6 `synop-framework::rl`)**:
  - **`ReinFlowTrainer` (`reinflow_step_loss`, `ReinFlowConfig`)**: Injects learnable bounded Gaussian exploration noise ($\log\sigma \in [\text{min\_log\_sigma}, \text{max\_log\_sigma}]$) along flow denoising trajectories and computes clipped PPO/GRPO surrogate loss, entropy bonus, K3 KL regularization, and exact analytical `(d_mu, d_log_sigma)` gradients.
  - **`FlowQlearningTrainer` (FQL, `fql_step`, `FlowQlearningConfig`)**: Eliminates unstable backpropagation-through-time (BPTT) across multi-step flow ODEs via a 3-term update:
    $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2, \quad \mathcal{L}_Q = \big(Q_\phi - (r + \gamma(1-d)Q_{\text{targ}})\big)^2, \quad \mathcal{L}_{\pi_1} = -Q(s, a_{1\text{step}}) + \frac{\alpha}{D}\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2$$
    returning exact `d_v_pred`, `d_q_pred`, and `d_a_1step` with zero ODE unrolling.

---

## 3. Asynchronous Dual-System S2 VLM <-> S1 200 Hz RTC Execution Protocol

The diagram below shows how Layer 5 `AsyncDualSystemCoordinator`, Layer 3 `RtcChunkStitcher`, Layer 1 `fast_dct_action_decode`, and `ActionSafetySpec` coordinate non-blocking 7–9 Hz VLM latent planning with deterministic 200 Hz motor ticks:

```mermaid
sequenceDiagram
    autonumber
    participant Cam as Sensor &amp; State
    participant S2 as System 2 VLM (7-9 Hz)
    participant Coord as AsyncDualSystemCoordinator
    participant S1 as System 1 Policy (200 Hz)
    participant RTC as RtcChunkStitcher + Bounds
    participant Motor as Robot Actuators

    Cam->>S2: RGB-D frame + task prompt
    S2-->>Coord: Publish System2LatentPlan (epoch e, stale budget)
    Note over Coord,S1: S1 runs asynchronously at 200 Hz without waiting for S2
    Cam->>S1: Proprioceptive state at tick t
    Coord->>S1: Read latest non-stale System2LatentPlan (CoW snapshot)
    S1-->>RTC: Proposed action chunk (or fast_dct_action_decode)
    RTC->>RTC: Freeze committed prefix (delay d) + soft-mask inpaint blend
    RTC->>RTC: ActionSafetySpec clamp (joint limits + max slew delta + finite guard)
    RTC-->>Motor: Safe 5 ms motor command + DualSystemTelemetry
    Note over Coord,Motor: If S2 plan exceeds max_stale_ms or NaN occurs, trigger bounded hold/e-stop
```

---

## 4. Complete 15-Symbol Polyglot API Reference & 8 Fixed-Layout C99 PODs

Every new cross-domain primitive is exported through `crates/synop-ffi` (`libsynop_ffi`, **1,857** C99 symbols, **193** size-locked PODs) with zero external runtime dependencies across all 7 host languages.

### 4.1 15 Exported Polyglot Symbols (All 7 Host Languages)

| # | Domain / Layer | Rust & Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | C99 ABI (`synop_c_*.h`) & C++20 | C# / .NET 8 (`SynOP.*`) | Java 23 Panama FFM (`rs.synop.*`) | Go 1.22+ cgo (`synop.*`) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Video / L1 | `radial_spatiotemporal_attn` | `compute.radialSpatiotemporalAttn` | `synop_radial_spatiotemporal_attn` | `SynopCompute.RadialSpatiotemporalAttn` | `Compute.radialSpatiotemporalAttn` | `synop.RadialSpatiotemporalAttn` |
| 2 | Video / L1 | `svg2_semantic_block_sparse_attn` | `compute.svg2SemanticBlockSparseAttn` | `synop_svg2_semantic_block_sparse_attn` | `SynopCompute.Svg2SemanticBlockSparseAttn` | `Compute.svg2SemanticBlockSparseAttn` | `synop.Svg2SemanticBlockSparseAttn` |
| 3 | Diffusion / L1 | `sage_smooth_quant_attn` | `compute.sageSmoothQuantAttn` | `synop_sage_smooth_quant_attn` | `SynopCompute.SageSmoothQuantAttn` | `Compute.sageSmoothQuantAttn` | `synop.SageSmoothQuantAttn` |
| 4 | ASR / L1 | `tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `synop_tdt_transducer_forward_loss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| 5 | ASR / L1 | `tdt_greedy_decode` | `compute.tdtGreedyDecode` | `synop_tdt_greedy_decode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| 6 | Robotics / L1 | `fast_dct_action_encode` | `compute.fastDctActionEncode` | `synop_fast_dct_action_encode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| 7 | Robotics / L1 | `fast_dct_action_decode` | `compute.fastDctActionDecode` | `synop_fast_dct_action_decode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| 8 | Robotics / L3 | `rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `synop_rtc_blend_prefix_inpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| 9 | Looped Video / L3 | `latent_cycle_shift_frames` | `nn.latentCycleShiftFrames` | `synop_latent_cycle_shift_frames` | `NnUtils.LatentCycleShiftFrames` | `Nn.latentCycleShiftFrames` | `synop.LatentCycleShiftFrames` |
| 10 | Distill / L6 | `mean_flow_step` | `framework.meanFlowStep` | `synop_mean_flow_step` | `RlOps.MeanFlowStep` | `Rl.meanFlowStep` | `synop.MeanFlowStep` |
| 11 | Distill / L6 | `shortcut_scfm_step` | `framework.shortcutScfmStep` | `synop_shortcut_scfm_step` | `RlOps.ShortcutScfmStep` | `Rl.shortcutScfmStep` | `synop.ShortcutScfmStep` |
| 12 | Diffusion RL / L6 | `grpo_guard_regulated_ratio` | `rl.grpoGuardRegulatedRatio` | `synop_grpo_guard_regulated_ratio` | `RlOps.GrpoGuardRegulatedRatio` | `Rl.grpoGuardRegulatedRatio` | `synop.GrpoGuardRegulatedRatio` |
| 13 | Audio RL / L6 | `negative_wer_reward` | `rl.negativeWerReward` | `synop_negative_wer_reward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| 14 | Robotics RL / L6 | `reinflow_step_loss` | `rl.reinflowStepLoss` | `synop_reinflow_step_loss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| 15 | Robotics RL / L6 | `fql_step` | `rl.fqlStep` | `synop_fql_step` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 4.2 8 New Fixed-Layout C99 ABI PODs (`synop_c_rl.h`)

| POD Struct | Locked Size | Key Fields |
| :--- | :---: | :--- |
| `SynopMeanFlowResult` | `64 B` | `r`, `t`, `interval_span`, `adaptive_weight`, `mse_loss`, `loss`, `effective_potential_loss`, `one_step_nfe_residual` |
| `SynopShortcutScfmResult` | `48 B` | `t`, `step_size_d`, `sc_loss`, `fm_loss`, `cumulative_loss`, `total_loss` |
| `SynopGrpoGuardConfig` | `40 B` | `target_std`, `variance_eps`, `eps_low`, `eps_high`, `center_log_ratios`, `always_normalize`, `_pad0[6]` |
| `SynopGrpoGuardResult` | `32 B` | `raw_mean`, `raw_std`, `normalization_scale`, `clip_fraction` |
| `SynopReinFlowConfig` | `56 B` | `clip_low`, `clip_high`, `entropy_coef`, `kl_beta`, `min_log_sigma`, `max_log_sigma`, `kl_kind`, `use_dr_grpo`, `_pad0[3]` |
| `SynopReinFlowResult` | `64 B` | `total_log_prob`, `importance_ratio`, `policy_loss`, `entropy`, `kl_loss`, `approx_kl`, `total_loss`, `clipped`, `_pad0[7]` |
| `SynopFqlConfig` | `40 B` | `gamma`, `alpha_distill`, `bc_weight`, `critic_weight`, `actor_weight` |
| `SynopFqlResult` | `64 B` | `bc_loss`, `td_target`, `td_error`, `critic_loss`, `distill_mse`, `actor_loss`, `total_loss`, `d_q_pred` |

---

## 5. Multi-Language Usage Across All 7 Host Languages

:::tabs group=lang
@tab [rs] Rust
```rust
use synop_compute::{
    fast_dct_action_decode, fast_dct_action_encode, radial_spatiotemporal_attn,
    sage_smooth_quant_attn, svg2_semantic_block_sparse_attn, tdt_greedy_decode,
    tdt_transducer_forward_loss, ComputeContext, DenseTensor,
};
use synop_framework::{
    fql_step, grpo_guard_regulated_ratio, mean_flow_step, negative_wer_reward,
    reinflow_step_loss, shortcut_scfm_step, FlowQlearningConfig, FqlStepInput,
    GrpoGuardConfig, MeanFlowConfig, ReinFlowConfig, ReinFlowTrajectoryInput,
    ShortcutScfmConfig,
};
use synop_nn::{LatentCycleShiftSchedule, RtcChunkStitcher};

let ctx = ComputeContext::cpu(4)?;
// Video sparse attention + Sage smooth-quant attention
let (rad_out, rad_density) = radial_spatiotemporal_attn(&ctx, &q, &k, &v, 4, 8, 4, true)?;
let (svg_out, svg_density) = svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 4, 2, 4, false)?;
let _sage_out = sage_smooth_quant_attn(&ctx, &q, &k, &v, 8, false)?;

// ASR TDT loss + greedy decode + -WER reward
let _tdt_loss = tdt_transducer_forward_loss(&ctx, &tok_logits, &dur_logits, &[&[1, 2]], &[4], &[0, 1, 2], 0)?;
let (_toks, _ts, _skipped) = tdt_greedy_decode(&ctx, &frame_tok, &frame_dur, &[0, 1, 2], 0, 4)?;
let _wer_r = negative_wer_reward(&["pick", "red", "cube"], &["pick", "blue", "cube"]);

// FAST DCT action codec + RTC prefix inpainting + Latent Cycle Shift
let (toks_i32, _coeffs) = fast_dct_action_encode(&ctx, &actions, 10.0)?;
let _recon = fast_dct_action_decode(&ctx, &toks_i32, 10.0)?;
let _blended = RtcChunkStitcher::new(4, 2, 1, 1, 2.0)?.blend_prefix_inpaint(&prev_chunk, &prop_chunk)?;
let _shifted = LatentCycleShiftSchedule::new(4, 1)?.shift_frames(&ctx, &vid_latent, 1)?;

// L6 Distill (MeanFlow, Shortcut/SCFM) & RL (GRPO-Guard, ReinFlow, FQL)
let _mf = mean_flow_step(&[0.5, -0.2], &[0.6, -0.1], &[0.1, 0.05], 0.2, 0.8, &MeanFlowConfig::default())?;
let _sc = shortcut_scfm_step(&[0.4, 0.2], &[0.5, 0.1], &[0.3, 0.3], 0.25, 0.25, None, None, &ShortcutScfmConfig::default())?;
let _gg = grpo_guard_regulated_ratio(&[-0.6, -0.1, 0.2, 0.7], &GrpoGuardConfig::default())?;
let _rf = reinflow_step_loss(&ReinFlowTrajectoryInput { mu: &[&[0.1, -0.2]], log_sigma: &[&[-1.0, -1.0]], next_actions: &[&[0.12, -0.18]], old_log_prob: -0.5, advantage: 1.0, ref_log_prob: Some(-0.55) }, &ReinFlowConfig::default())?;
let _fq = fql_step(&FqlStepInput { v_pred: &[0.4, -0.3], a0_noise: &[0.1, 0.2], a1_data: &[0.5, -0.1], q_pred: 1.1, reward: 0.8, done: false, next_target_q: 0.9, a_1step: &[0.45, -0.12], a_flow_sg: &[0.48, -0.1], q_1step: 1.25, d_q_da: &[0.2, -0.1] }, &FlowQlearningConfig::default())?;
let _ = (rad_out, rad_density, svg_out, svg_density);
```

@tab [py] Python (Zero-NumPy)
```python
import synop
from synop import compute, distill, nn, rl

# Video sparse & Sage smooth-quant attention (0 NumPy)
rad_out, rad_density = compute.radial_spatiotemporal_attn(q, k, v, frames=4, spatial_tokens=8, base_band_width=4, causal_temporal=True)
svg_out, svg_density = compute.svg2_semantic_block_sparse_attn(q, k, v, num_clusters=4, top_k_clusters=2, kmeans_iters=4, causal=False)
sage_out = compute.sage_smooth_quant_attn(q, k, v, block_size=8, causal=False)

# Streaming ASR TDT loss + greedy decode + -WER reward
tdt_loss = compute.tdt_transducer_forward_loss(tok_logits, dur_logits, targets=[[1, 2]], input_lengths=[4], durations=[0, 1, 2], blank_id=0)
tokens, timestamps, skipped = compute.tdt_greedy_decode(frame_tok, frame_dur, durations=[0, 1, 2], blank_id=0, max_symbols_per_step=4)
wer_r = rl.negative_wer_reward("pick red cube", "pick blue cube")

# FAST DCT action codec, RTC prefix inpainting & Looped Video Latent Cycle Shift
tok_i32, coeffs_f32 = compute.fast_dct_action_encode(actions, scale=10.0)
recon_actions = compute.fast_dct_action_decode(tok_i32, scale=10.0)
blended = nn.rtc_blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon=4, action_dim=2, committed_prefix_len=1, delay_steps=1, soft_mask_decay=2.0)
shifted = nn.latent_cycle_shift_frames(video_latent, shift_offset=1, inverse=False)

# L6 Distillation (distill::) & Online/Offline RL (rl::)
mf = distill.mean_flow_step([0.5, -0.2], [0.6, -0.1], [0.1, 0.05], r=0.2, t=0.8)
sc = distill.shortcut_scfm_step([0.4, 0.2], [0.5, 0.1], [0.3, 0.3], t=0.25, step_size_d=0.25)
gg = rl.grpo_guard_regulated_ratio([-0.6, -0.1, 0.2, 0.7])
rf = rl.reinflow_step_loss([[0.1, -0.2]], [[-1.0, -1.0]], [[0.12, -0.18]], old_log_prob=-0.5, advantage=1.0, ref_log_prob=-0.55)
fq = rl.fql_step([0.4, -0.3], [0.1, 0.2], [0.5, -0.1], 1.1, 0.8, False, 0.9, [0.45, -0.12], [0.48, -0.1], 1.25, [0.2, -0.1])
```

Full runnable zero-NumPy script: [`examples/python/multimodal_6domains_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/multimodal_6domains_quickstart.py).

@tab [ts] TypeScript (Node-API v9)
```ts
import { Tensor, compute, framework, nn, rl } from "@synop-rs/synop";

// Video sparse attention + Sage smooth-quant attention + FAST DCT codec
const rad = compute.radialSpatiotemporalAttn(q, k, v, 4, 8, 4, true);
const svg = compute.svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false);
using sageOut = compute.sageSmoothQuantAttn(q, k, v, 8, false);
const tdtLoss = compute.tdtTransducerForwardLoss(tokLogits, durLogits, [[1, 2]], [4], [0, 1, 2], 0);
const tdtDec = compute.tdtGreedyDecode(frameTok, frameDur, [0, 1, 2], 0, 4);
const dct = compute.fastDctActionEncode(actions, 10.0);
using recon = compute.fastDctActionDecode(dct.tokens, 10.0);

// Looped video cycle shift + RTC prefix inpainting
using shifted = nn.latentCycleShiftFrames(videoLatent, 1, false);
const blended = nn.rtcBlendPrefixInpaint(prevChunk, proposedChunk, 4, 2, 1, 1, 2.0);

// L6 Distill & RL
const mf = framework.meanFlowStep([0.5, -0.2], [0.6, -0.1], [0.1, 0.05], 0.2, 0.8);
const sc = framework.shortcutScfmStep([0.4, 0.2], [0.5, 0.1], [0.3, 0.3], 0.25, 0.25);
const gg = rl.grpoGuardRegulatedRatio([-0.6, -0.1, 0.2, 0.7]);
const werR = rl.negativeWerReward(["pick", "red", "cube"], ["pick", "blue", "cube"]);
const rf = rl.reinflowStepLoss([[0.1, -0.2]], [[-1.0, -1.0]], [[0.12, -0.18]], -0.5, 1.0, { refLogProb: -0.55 });
const fq = rl.fqlStep({ vPred: [0.4, -0.3], a0Noise: [0.1, 0.2], a1Data: [0.5, -0.1], qPred: 1.1, reward: 0.8, done: false, nextTargetQ: 0.9, a1Step: [0.45, -0.12], aFlowSg: [0.48, -0.1], q1Step: 1.25, dQDa: [0.2, -0.1] });
rad.out[Symbol.dispose](); svg.out[Symbol.dispose](); dct.tokens[Symbol.dispose](); dct.coeffs[Symbol.dispose]();
```

@tab [cpp] C99 / C++20
```cpp
#include "synop/synop.hpp"

// L1 Compute: Radial, SVG2, Sage, TDT, FAST DCT (-fno-exceptions -fno-rtti)
auto rad = synop::compute::radial_spatiotemporal_attn(q, k, v, 4, 8, 4, true);
auto svg = synop::compute::svg2_semantic_block_sparse_attn(q, k, v, 4, 2, 4, false);
auto sage = synop::compute::sage_smooth_quant_attn(q, k, v, 8, false);
auto tdt_l = synop::compute::tdt_transducer_forward_loss(tok_l, dur_l, targets_flat, tgt_lens, in_lens, durs, 0);
auto tdt_d = synop::compute::tdt_greedy_decode(frame_tok, frame_dur, durs, 0, 4);
auto enc = synop::compute::fast_dct_action_encode(actions, 10.0f);
auto dec = synop::compute::fast_dct_action_decode(enc.value().tokens_i32, 10.0f);

// L3 NN: RTC prefix inpainting + Latent Cycle Shift
auto blended = synop::nn::rtc_blend_prefix_inpaint(prev_chunk, prop_chunk, 4, 2, 1, 1, 2.0f);
auto shifted = synop::nn::latent_cycle_shift_frames(video_latent, 1, false);

// L6 Distill & RL: MeanFlow, Shortcut/SCFM, GRPO-Guard, -WER, ReinFlow, FQL
auto mf = synop::rl::mean_flow_step(u_pred, v_t, jvp, 0.2, 0.8);
auto sc = synop::rl::shortcut_scfm_step(s_2d, s_1, s_2, 0.25, 0.25);
auto gg = synop::rl::grpo_guard_regulated_ratio(group_log_ratios);
auto wer = synop::rl::negative_wer_reward(ref_words, hyp_words);
auto rf = synop::rl::reinflow_step_loss(mu_flat, log_sig_flat, next_act_flat, 1, 2, -0.5, 1.0, -0.55);
auto fq = synop::rl::fql_step(v_pred, a0, a1, a_1step, a_flow_sg, d_q_da, 1.1, 0.8, false, 0.9, 1.25);
```

@tab [cs] C# / .NET 8
```csharp
using SynOP.Compute;
using SynOP.Nn;
using SynOP.Rl;

// L1 Compute: Radial, SVG2, Sage, TDT, FAST DCT (0 NuGet runtime deps)
using var rad = SynopCompute.RadialSpatiotemporalAttn(q, k, v, 4, 8, 4, causalTemporal: true).Unwrap();
using var svg = SynopCompute.Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, causal: false).Unwrap();
using var sage = SynopCompute.SageSmoothQuantAttn(q, k, v, 8, causal: false).Unwrap();
float tdtLoss = SynopCompute.TdtTransducerForwardLoss(tokLogits, durLogits, targetsFlat, tgtLens, inLens, durations, 0).Unwrap();
var tdtDec = SynopCompute.TdtGreedyDecode(frameTok, frameDur, durations, 0, 4).Unwrap();
using var dct = SynopCompute.FastDctActionEncode(actions, scale: 10.0f).Unwrap();
using var recon = SynopCompute.FastDctActionDecode(dct.TokensI32, scale: 10.0f).Unwrap();

// L3 NN: RTC prefix inpainting + Looped Video Latent Cycle Shift
float[] blended = NnUtils.RtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0f).Unwrap();
using var shifted = NnUtils.LatentCycleShiftFrames(videoLatent, shiftOffset: 1, inverse: false).Unwrap();

// L6 Distill & RL: MeanFlow, Shortcut/SCFM, GRPO-Guard, -WER, ReinFlow, FQL
var mf = RlOps.MeanFlowStep(uPred, vT, jvp, r: 0.2, t: 0.8).Unwrap();
var sc = RlOps.ShortcutScfmStep(s2d, s1, s2, t: 0.25, stepSizeD: 0.25).Unwrap();
var gg = RlOps.GrpoGuardRegulatedRatio(groupLogRatios).Unwrap();
double wer = RlOps.NegativeWerReward(new[] { "pick", "red", "cube" }, new[] { "pick", "blue", "cube" }).Unwrap();
var rf = RlOps.ReinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, refLogProb: -0.55).Unwrap();
var fq = RlOps.FqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25).Unwrap();
```

@tab [java] Java 23 (Panama FFM)
```java
import java.util.List;
import rs.synop.compute.Compute;
import rs.synop.nn.Nn;
import rs.synop.rl.Rl;

// L1 Compute + L3 NN (0 runtime JARs, AutoCloseable RAII)
try (var rad = Compute.radialSpatiotemporalAttn(q, k, v, 4, 8, 4, true).unwrap();
     var svg = Compute.svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false).unwrap();
     var sage = Compute.sageSmoothQuantAttn(q, k, v, 8, false).unwrap();
     var dct = Compute.fastDctActionEncode(actions, 10.0f, true).unwrap();
     var recon = Compute.fastDctActionDecode(dct.tokens(), 10.0f).unwrap();
     var shifted = Nn.latentCycleShiftFrames(videoLatent, 1, false).unwrap()) {
    float tdtLoss = Compute.tdtTransducerForwardLoss(tokLogits, durLogits, targetsFlat, tgtLens, inLens, durations, 0).unwrap();
    var tdtDec = Compute.tdtGreedyDecode(frameTok, frameDur, durations, 0, 4).unwrap();
    float[] blended = Nn.rtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0f).unwrap();

    // L6 Distill & RL
    var mf = Rl.meanFlowStep(uPred, vT, jvp, 0.2, 0.8, 1.0, 1e-3, null, true).unwrap();
    var sc = Rl.shortcutScfmStep(s2d, s1, s2, 0.25, 0.25, null, null, null, 1.0, 0.25, 0.1, true).unwrap();
    var gg = Rl.grpoGuardRegulatedRatio(groupLogRatios, null, true).unwrap();
    double wer = Rl.negativeWerReward(List.of("pick", "red", "cube"), List.of("pick", "blue", "cube")).unwrap();
    var rf = Rl.reinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, -0.55, null, true).unwrap();
    var fq = Rl.fqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25, null, true).unwrap();
}
```

@tab [go] Go 1.22+ (cgo)
```go
import "github.com/synop-rs/SynOP/go/synop"

// L1 Compute + L3 NN (0 external Go modules, io.Closer RAII + LockOSThread TLS)
radOut, radDensity, err := synop.RadialSpatiotemporalAttn(q, k, v, 4, 8, 4, true)
defer radOut.Close()
svgOut, svgDensity, err := synop.Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false)
defer svgOut.Close()
sageOut, err := synop.SageSmoothQuantAttn(q, k, v, 8, false)
defer sageOut.Close()
tdtLoss, err := synop.TdtTransducerForwardLoss(tokLogits, durLogits, targets, inLens, durations, 0)
tdtDec, err := synop.TdtGreedyDecode(frameTok, frameDur, durations, 0, 4)
tokI32, coeffsF32, err := synop.FastDctActionEncode(actions, 10.0, true)
defer tokI32.Close(); defer coeffsF32.Close()
recon, err := synop.FastDctActionDecode(tokI32, 10.0)
defer recon.Close()
blended, err := synop.RtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0)
shifted, err := synop.LatentCycleShiftFrames(videoLatent, 1, false)
defer shifted.Close()

// L6 Distill & RL
mf, err := synop.MeanFlowStep(uPred, vT, jvp, 0.2, 0.8, 1.0, 1e-3, nil)
sc, err := synop.ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, nil, nil, nil, 1.0, 0.25, 0.1)
gg, err := synop.GrpoGuardRegulatedRatio(groupLogRatios, nil)
wer, err := synop.NegativeWerReward([]string{"pick", "red", "cube"}, []string{"pick", "blue", "cube"})
refLp := -0.55
rf, err := synop.ReinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, &refLp, nil)
fq, err := synop.FqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25, nil)
```
:::

---

**Related Guides**: [04 — Models & High-Throughput Serving](../guides/04-models-and-serving.md) · [05 — Universal RL & Post-Training](../guides/05-universal-rl-and-post-training.md) · [08 — Polyglot Interop & Game/Mobile Engines](../guides/08-polyglot-interop-and-engines.md) · [Looped Models & DLoop Acceleration](looped-models-and-dloop-acceleration.md) · [Calibrated System-1 Decisions & RLCD](calibrated-decisions-and-rlcd.md)
