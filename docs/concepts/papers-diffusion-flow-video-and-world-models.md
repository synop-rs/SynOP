# Research Paper Reference Encyclopedia — Volume 3: Image Diffusion, Flow Matching, Video Generation, Vision/3D & Interactive World Models

:::tldr
- **Scope & Grounding** | Volume 3 maps **65 peer-reviewed and arXiv research papers** across **Image Diffusion & Flow Matching**, **Few-Step Flow/Consistency Distillation & Step Caching**, **Diffusion Preference Alignment & Online RL**, **Spatiotemporal Video Diffusion & Sparse/Quantized Attention**, **Autoregressive Causal Video & Context Packing**, **Multimodal Vision-Language Efficiency**, **Interactive World Models**, and **Vision Backbones & 3D Neural Rendering** directly to their verified Rust `struct`, `enum`, `trait`, and `fn` implementations across SynOP Layers 1, 3, 5, 6, and external `SynOP-Serve`.
- **Strict Layer Isolation (`INV-5`)** | Mathematical kernels reside in Layer 1 (`synop-compute`), differentiable architecture primitives in Layer 3 (`synop-nn`, `synop-vision`, `synop-3d`), pure zero-training inference runtimes in Layer 5 (`synop-serve`), strictly partitioned trainers (`distill::`, `alignment::`, `rl::`) in Layer 6 (`synop-framework`), and concrete model serving catalogs in standalone `SynOP-Serve`.
- **Object-by-Object Precision** | Every implemented symbol is documented with its exact crate/module path, verbatim identifier, configuration invariants, mathematical formulation, and Training vs. Serving lifecycle role.
:::

---

## Architecture Map: Research Papers to SynOP L1 / L3 / L5 / L6 / Serving Objects

```mermaid
flowchart TD
    subgraph PAPERS["Research Literature Foundations"]
        P1["Flow Matching / Rectified Flow / DDPM / DDIM / EDM / DPM-Solver++"]
        P2["MeanFlow / Shortcut / SCFM / sCM (TrigFlow) / DMD & DMD2"]
        P3["TeaCache / TaylorSeer / Radial Attn / SVG2 / SageAttention2"]
        P4["ReFL / DRaFT / Diffusion-DPO / DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard"]
        P5["DiT / SD3 MMDiT / Wan 2.1-2.2 / Mobius Shift / Diffusion Forcing / CausVid / Self-Forcing / FramePack"]
        P6["InternVL3.5 (ViR, DvD, Cascade RL) / InternVideo2.5 (HiCo)"]
        P7["V-JEPA 2-AC / DreamerV3 / Cosmos / DIAMOND / Genie / IRIS"]
        P8["ResNet / ViT / Swin / ConvNeXt / Deformable DETR / FPN / SENet / 3DGS / NeRF / Instant-NGP / PointNet++"]
    end

    subgraph L1["Layer 1: synop-compute (CPU + CUDA NVRTC Kernels)"]
        C1["radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn"]
        C2["roi_align_2d / grid_sample_2d / giou_loss_boxes / nms_2d / window_partition_2d"]
        C3["gaussian_3d_project_splats / gaussian_splat_rasterize_fwd / hash_grid_encode_fwd / nerf_volume_render_fwd"]
    end

    subgraph L3["Layer 3: synop-nn / synop-vision / synop-3d (Differentiable Modules)"]
        N1["NoiseFlowScheduler / TransportFormulation / FlowMapConditioner / SinusoidalTimestepEmbed / cfg_combine"]
        N2["ConditionedDiTBlock / MMDiTBlock / LoopedDiTBlock / DualLoopStateCarry / LatentCycleShiftSchedule"]
        N3["CausalConv3d / ConvTranspose3d / PatchEmbed3d / Unpatchify3d / TaylorSeerForecaster"]
        N4["VisualResolutionRouter / HierarchicalVideoCompressor / Vjepa3dPredictorBlock / ActionConditionedDynamics"]
        N5["ResidualBlock / VitVisionBlock / SwinTransformerBlock / ConvNeXtBlock / MultiScaleDeformableAttention / FeaturePyramidNetwork"]
        N6["GaussianSplat3dScene / InstantNgpNerfModel / PointNet2SetAbstraction"]
    end

    subgraph L5["Layer 5: synop-serve (Pure Inference Runtime, INV-5)"]
        S1["DiffusionStepCacheRuntime (TeaCache + TaylorSeer)"]
        S2["RollingVideoKvCache / FramePackContextCompressor"]
        S3["DecoupledVisionPrefillPipeline (DvD)"]
    end

    subgraph L6["Layer 6: synop-framework (Distillation, Alignment & RL Trainers)"]
        F1["distill:: MeanFlowTrainer / ShortcutScfmTrainer / ScmTrainer / DmdTrainer / CausVidWorldDistillTrainer / SelfForcingVideoTrainer / ReflTrainer"]
        F2["alignment:: DiffusionDpoTrainer / diffusion_dpo_loss"]
        F3["rl:: FlowGrpoTrainer (GrpoGuardConfig) / VideoGrpoTrainer / CascadeRlOrchestrator / DreamerTrainer"]
    end

    subgraph SERVE["External: SynOP-Serve (Model Serving Catalogs)"]
        E1["UniversalImageGenEngine (MMDiT / DiT / UNet / LoopedDiT + DPM-Solver++ 2M)"]
        E2["UniversalVideoGenEngine (Wan 2.1-2.2 MoE / FramePack / CausVid / Self-Forcing + CausalVideoVae3d)"]
        E3["UniversalMllmEngine (ViR + HiCo + DvD + 20 MLLM Catalog)"]
        E4["UniversalWorldModelEngine (DiffusionForcing / AutoregressiveToken / LatentDynamics + MPC/CEM)"]
    end

    P1 --> N1
    P1 --> E1
    P2 --> F1
    P3 --> C1
    P3 --> N3
    P3 --> S1
    P4 --> F1
    P4 --> F2
    P4 --> F3
    P5 --> N2
    P5 --> N3
    P5 --> S2
    P5 --> F1
    P5 --> E2
    P6 --> N4
    P6 --> S3
    P6 --> F3
    P6 --> E3
    P7 --> N4
    P7 --> F3
    P7 --> E4
    P8 --> C2
    P8 --> C3
    P8 --> N5
    P8 --> N6
    C1 --> E2
    N1 --> E1
    N2 --> E1
    N2 --> E2
    N3 --> E2
    N4 --> E3
    N4 --> E4
    S1 --> E1
    S1 --> E2
    S2 --> E2
    S2 --> E4
    S3 --> E3
```

---

## 1. Continuous-Time Flow Matching, Rectified Flow & Diffusion Solvers

### 1.1 Foundational Research Papers

1. **DDPM** — Jonathan Ho, Ajay Jain, Pieter Abbeel (UC Berkeley), *"Denoising Diffusion Probabilistic Models"*, NeurIPS 2020, [`arXiv:2006.11239`](https://arxiv.org/abs/2006.11239).
   - **Core Insight & Math**: Models data generation as reversing a discrete-time Gaussian Markov corruption chain $q(x_t \mid x_0) = \mathcal{N}\!\big(\sqrt{\bar{\alpha}_t}\,x_0, (1 - \bar{\alpha}_t) I\big)$ with $\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$, trained via simplified $\epsilon$-prediction MSE $\mathbb{E}_{t, x_0, \epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|_2^2\right]$ and reverse posterior variance choices $\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$ (`FixedSmall`) or $\beta_t$ (`FixedLarge`).
2. **Improved DDPM** — Alex Nichol, Prafulla Dhariwal (OpenAI), *"Improved Denoising Diffusion Probabilistic Models"*, ICML 2021, [`arXiv:2102.09672`](https://arxiv.org/abs/2102.09672).
   - **Core Insight & Math**: Replaces linear $\beta_t$ schedules—which destroy signal too abruptly near $t \to T$—with the cosine cumulative alpha schedule:
     $$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right).$$
3. **DDIM** — Jiaming Song, Chenlin Meng, Stefano Ermon (Stanford), *"Denoising Diffusion Implicit Models"*, ICLR 2021, [`arXiv:2010.02502`](https://arxiv.org/abs/2010.02502).
   - **Core Insight & Math**: Generalizes DDPM to non-Markovian inference trajectories sharing identical marginals $q(x_t \mid x_0)$, permitting sub-sequence step skipping via:
     $$x_{t_{\text{next}}} = \sqrt{\bar{\alpha}_{t_{\text{next}}}}\,\hat{x}_0(x_t, \epsilon_\theta) + \sqrt{1 - \bar{\alpha}_{t_{\text{next}}} - \sigma_t^2}\,\epsilon_\theta(x_t, t) + \sigma_t z, \qquad \sigma_t = \eta \sqrt{\frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t_{\text{next}}}}\right)},$$
     where $\eta = 0$ yields a deterministic probability-flow ODE sampler.
4. **Classifier-Free Diffusion Guidance (CFG)** — Jonathan Ho, Tim Salimans (Google Research), *"Classifier-Free Diffusion Guidance"*, NeurIPS 2021 Workshop / 2022, [`arXiv:2207.12598`](https://arxiv.org/abs/2207.12598).
   - **Core Insight & Math**: Jointly trains conditional and null-conditioned score/velocity estimators and extrapolates along the conditional score direction without an auxiliary classifier:
     $$\tilde{f}_\theta(x_t, c) = f_\theta(x_t, \varnothing) + w\big(f_\theta(x_t, c) - f_\theta(x_t, \varnothing)\big).$$
5. **EDM** — Tero Karras, Miika Aittala, Timo Aila, Samuli Laine (NVIDIA), *"Elucidating the Design Space of Diffusion-Based Generative Models"*, NeurIPS 2022, [`arXiv:2206.00364`](https://arxiv.org/abs/2206.00364).
   - **Core Insight & Math**: Decouples preconditioning, noise schedules, and ODE/SDE integration, introducing controlled stochastic churn (`S_churn`, `S_tmin`, `S_tmax`, `S_noise`) that temporarily raises noise level $\hat{\sigma}_i = \sigma_i(1 + \gamma_i)$ with $\gamma_i = \min(S_{\text{churn}} / N, \sqrt{2} - 1)$ before taking a deterministic integration step.
6. **DPM-Solver & DPM-Solver++** — Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, Jun Zhu (Tsinghua), *"DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps"*, NeurIPS 2022, [`arXiv:2206.00927`](https://arxiv.org/abs/2206.00927); and *"DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models"*, 2022, [`arXiv:2211.01095`](https://arxiv.org/abs/2211.01095).
   - **Core Insight & Math**: Formulates the diffusion probability-flow ODE in log-SNR space $\lambda_t = \ln(\alpha_t / \sigma_t)$ using data prediction $D_\theta(x_t, t) \approx \hat{x}_0$ so guided sampling remains numerically stable. The 2nd-order multistep update (DPM-Solver++ 2M) with $h_i = \lambda_{t_{\text{next}}} - \lambda_{t}$ and $r_i = h_{i-1} / h_i$ forms:
     $$D_{\text{eff}} = \left(1 + \frac{1}{2 r_i}\right) D_i - \frac{1}{2 r_i} D_{i-1}, \qquad x_{t_{\text{next}}} = \frac{\sigma_{t_{\text{next}}}}{\sigma_t} x_t + \alpha_{t_{\text{next}}}\big(1 - e^{-h_i}\big) D_{\text{eff}}.$$
7. **Input Perturbation** — Mang Ning, Enver Sangineto, Angelo Porrello, Simone Calderara, Rita Cucchiara (Utrecht / Modena), *"Input Perturbation Reduces Exposure Bias in Diffusion Models"*, ICML 2023, [`arXiv:2301.11706`](https://arxiv.org/abs/2301.11706).
   - **Core Insight & Math**: Mitigates train-inference exposure bias by corrupting only the forward noised input $x_t$ with perturbed noise $\epsilon_{\text{in}} = \epsilon + \gamma \xi$ ($\xi \sim \mathcal{N}(0, I)$) while retaining the clean unperturbed $\epsilon$ as the regression target.
8. **Flow Matching** — Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le (Meta FAIR / Weizmann), *"Flow Matching for Generative Modeling"*, ICLR 2023, [`arXiv:2210.02747`](https://arxiv.org/abs/2210.02747).
   - **Core Insight & Math**: Trains Continuous Normalizing Flows simulation-free by regressing a neural velocity field $v_\theta(x_t, t)$ onto conditional vector fields $u_t(x \mid x_1)$ generating conditional Gaussian probability paths $p_t(x \mid x_1)$, proving identical expected gradients to intractable marginal flow matching. Under Optimal Transport (OT) linear displacement paths, velocity is constant along rays.
9. **Rectified Flow** — Xingchao Liu, Chengyue Gong, Qiang Liu (UT Austin), *"Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"*, ICLR 2023, [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003).
   - **Core Insight & Math**: Couples noise $\epsilon \sim \mathcal{N}(0, I)$ and data $x_0$ along linear trajectories $x_t = (1 - t) x_0 + t \epsilon$ with target velocity $v = \epsilon - x_0$ and exact Euler ODE stepping $x_{t_{\text{next}}} = x_t + (t_{\text{next}} - t) v_\theta(x_t, t)$. Recursive reflow straightens trajectories with non-increasing convex transport cost.

### 1.2 Implemented SynOP Objects

- **`NoiseScheduleKind`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::scheduler::NoiseScheduleKind`, re-exported at `synop_nn::diffusion_flow::NoiseScheduleKind`)
  - **Variants & Invariants**:
    - `DdpmLinear { num_train_steps: usize, beta_start: f32, beta_end: f32 }` (`num_train_steps >= 2`, `0 < beta_start < beta_end < 1`)
    - `DdpmCosine { num_train_steps: usize, s: f32 }` (`num_train_steps >= 2`, `s >= 0.0`, clamps $\bar{\alpha}_t \in [10^{-5}, 0.9999]$)
    - `Ddim { num_train_steps: usize, beta_start: f32, beta_end: f32, eta: f32 }` (`eta` clamped to `[0.0, 1.0]`)
    - `RectifiedFlow { shift: f32 }` (`shift > 0.0`; `shift > 1.0` applies SD3/Flux/Wan resolution time-shifting $t' = \frac{s \cdot t}{1 + (s - 1) t}$)
  - **Lifecycle**: Shared across L3/L6 forward noising (Training) and L3/`SynOP-Serve` reverse ODE/SDE integration (Serving).
- **`PredictionType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::PredictionType`)
  - **Variants**: `Epsilon` (default noise prediction), `Sample` (direct clean $x_0$ prediction), and `VPrediction` ($v = \sqrt{\bar{\alpha}_t}\epsilon - \sqrt{1 - \bar{\alpha}_t} x_0$).
  - **Lifecycle**: Controls conversion between backbone output and $(\hat{x}_0, \hat{\epsilon})$ inside `NoiseFlowScheduler::step_ex` and `UniversalImageGenEngine` (`SchedulerRuntime`).
- **`VarianceType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::VarianceType`)
  - **Variants**: `FixedSmall` ($\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}(1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}})$) and `FixedLarge` ($\beta_{\text{step}} = 1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}}$).
  - **Lifecycle**: Serving posterior variance selection for stochastic DDPM/DDIM steps.
- **`NoiseInjectionConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseInjectionConfig`)
  - **Fields & Invariants**: `noise_offset: f32` (channel-broadcasted `[B, C, 1, ...]` offset added to both input noise and target), `input_perturbation: f32` (Ning et al. perturbation added exclusively to input noise while leaving target noise unperturbed).
  - **Lifecycle**: Training-only noise augmentation via `NoiseFlowScheduler::prepare_training_noise`.
- **`FlowChurnConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::FlowChurnConfig`)
  - **Fields & Defaults**: `s_churn: f32` (`0.0`), `s_tmin: f32` (`0.0`), `s_tmax: f32` (`f32::INFINITY`), `s_noise: f32` (`1.0`). Applies Karras EDM churn $\gamma = \min(s_{\text{churn}} / N, \sqrt{2} - 1)$ before Euler integration when `s_churn > 0` and $t \in [s_{\text{tmin}}, s_{\text{tmax}}]$.
  - **Lifecycle**: Serving stochastic churn for `RectifiedFlow` inside `NoiseFlowScheduler::step_ex`.
- **`DiffusionStepOptions`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::DiffusionStepOptions`)
  - **Fields**: `prediction_type: PredictionType`, `variance_type: VarianceType`, `clip_sample: Option<f32>`, `dynamic_thresholding_ratio: Option<f32>` (Imagen quantile thresholding on $\hat{x}_0$), `flow_churn: FlowChurnConfig`, `num_inference_steps: usize` (default `50`).
  - **Lifecycle**: Serving parameter pack passed to `NoiseFlowScheduler::step_ex`.
- **`NoiseFlowScheduler`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseFlowScheduler`)
  - **Fields & Methods**: Stores `kind: NoiseScheduleKind` and precomputed `alpha_cumprod: Vec<f32>`. Exposes deterministic L0/L1 `Philox4x32` noise generation (`sample_gaussian`, `sample_gaussian_with_key` domain-separated under `RngDomain::DIFFUSION_INIT` and `RngDomain::DIFFUSION_STEP`), `sample_logit_normal_timesteps` ($t = \sigma(\mu + s \cdot \mathcal{N}(0, 1))$), `timesteps(num_inference_steps)` (descending `[1.0 -> 0.0]` of length `N + 1`), `alpha_bar`, `add_noise`, `add_noise_batch`, `prepare_training_noise`, `get_velocity`, `step`, `step_ex`, and `sinusoidal_timestep_embedding`.
  - **Lifecycle**: Training (noise preparation, logit-normal sampling, velocity targets, forward noising) and Serving (deterministic reverse ODE/SDE stepping across image, video, world model, and VLA action heads).
- **`integrate_schedule_curve`** (`fn`, `synop-nn` :: `synop_nn::diffusion_flow::integrate_schedule_curve`)
  - **Signature & Invariants**: Integrates a schedule weighting function $f(t)$ over $[t_0, t_1]$ using composite 4-point Gauss-Legendre quadrature (`synop_math::calculus::QuadratureRule::GaussLegendre4`) over `panels.max(1)` intervals.
  - **Lifecycle**: Schedule calibration and ELBO/SNR weighting analysis in Training and scheduler setup.
- **`SinusoidalTimestepEmbed`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::SinusoidalTimestepEmbed`)
  - **Fields & Invariants**: `freq_dim: usize` (even `> 0`), `d_out: usize` (`> 0`), `max_period: f32` (`10_000.0`), `fc1: Linear`, `fc2: Linear`. Implements `Module`; maps `[B]` scalar timesteps via Fourier cosine/sine frequencies through `Linear -> SiLU -> Linear` into `[B, d_out]`.
  - **Lifecycle**: Training & Serving timestep conditioning for DiT, MMDiT, and UNet backbones.
- **`cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::cfg_combine`)
  - **Semantics & Invariants**: Device-resident Classifier-Free Guidance `out = uncond + guidance_scale * (cond - uncond)`; validates identical rank and shape between `uncond` and `cond`.
  - **Lifecycle**: Serving inference guidance inside image and video generation engines.
- **`multi_cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::multi_cfg_combine`)
  - **Semantics & Invariants**: Multi-condition generalization `out = uncond + sum_k scale_k * (cond_k - uncond)` across arbitrary slices `&[(&DenseTensor, f32)]` (e.g., text + image + audio guidance) without host round-trips.
  - **Lifecycle**: Serving inference guidance for multimodal diffusion pipelines.
- **`TransportFormulation`** (`enum`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TransportFormulation`)
  - **Variants & Validation Invariants** (`validate`, `validate_conditioning_pair`):
    - `RectifiedFlow`: requires $t \in [0, 1]$.
    - `MeanFlow { r_t_ratio: f32 }`: requires finite `r_t_ratio` in `[0, 1]` and per-batch $0 \le r \le t \le 1$.
    - `ShortcutFlow { step_size_d: f32 }`: requires finite `step_size_d > 0` and per-batch $t \in [0, 1]$, $d > 0$.
    - `DiffusionForcing { per_frame_t: Vec<f32> }`: requires non-empty `per_frame_t` with all entries in `[0, 1]`.
    - `FlowSdeExploration { sigma_scale: f32 }`: requires finite `sigma_scale >= 0`.
  - **Lifecycle**: Unified conditioning contract bridging L3 `FlowMapConditioner`, L6 flow distillation/RL trainers, and `SynOP-Serve` `ImageGenRequest::with_transport_formulation`.
- **`FlowMapConditioner`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FlowMapConditioner`)
  - **Fields & Invariants**: `freq_dim: usize` (even `> 0`), `cond_dim: usize` (`> 0`), `max_period: f32` (`10_000.0`), `fc1: Linear` (`2 * freq_dim -> cond_dim`), `fc2: Linear` (`cond_dim -> cond_dim`). Implements `Module` and `ParamOverlay` (`forward_with_overlay`), plus `derive_secondary_channel` mapping primary timesteps `t` to default secondary channel values per `TransportFormulation`.
  - **Lifecycle**: Training & Serving dual-scalar `(t, r_or_d)` conditioning for Rectified Flow, MeanFlow, Shortcut/SCFM, Diffusion Forcing, and Flow-SDE backbones.
- **`ImageGenSchedulerKind`** (`enum`, `SynOP-Serve` :: `modalities::image_gen::ImageGenSchedulerKind`)
  - **Variants**: `RectifiedFlowEuler`, `Ddim`, and `DpmSolver2` (2nd-order multistep DPM-Solver++ 2M in log-SNR space inside `SchedulerRuntime`, storing `prev_d0` and `prev_lambda` across steps and supporting `RectifiedFlow`, `Epsilon`, `Sample`, and `VPrediction` conversions to $D_i = \hat{x}_0$).
  - **Lifecycle**: External `SynOP-Serve` Serving scheduler selector for `UniversalImageGenEngine`.
- **`shift_flow_timestep`** (`fn`, `SynOP-Serve` :: `modalities::video_gen::shift_flow_timestep`)
  - **Formula**: Exact SD3/Wan2.1/HunyuanVideo/LTX-Video shifted rectified-flow warp $t_{\text{shifted}} = \frac{\text{shift}\cdot t}{1 + (\text{shift} - 1)t}$ for $t \in (0, 1)$ with boundary clamping to $[0, 1]$.
  - **Lifecycle**: Serving timestep schedule warping in `UniversalVideoGenEngine`.

---

## 2. Few-Step Flow/Consistency Distillation & Training-Free Step Caching

### 2.1 Foundational Research Papers

10. **MeanFlow** — Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He (CMU / MIT), *"Mean Flows for One-step Generative Modeling"*, NeurIPS 2025 (Oral), [`arXiv:2505.13447`](https://arxiv.org/abs/2505.13447).
    - **Core Insight & Math**: Models the average velocity $u_\theta(z_t, r, t) = \frac{1}{t - r}\int_r^t v(z_\tau, \tau)\,d\tau$ over interval $[r, t]$ rather than instantaneous velocity $v_t$. Differentiating $(t - r) u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\,d\tau$ with respect to $t$ yields the **MeanFlow Identity** with Jacobian-vector product (JVP) tangent $\frac{d}{dt} u_\theta$:
      $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_\theta - u_{\text{tgt}}\|_2^2 + c)^p}\right), \qquad \mathcal{L}_{\text{MF}} = w \cdot \frac{1}{D}\|u_\theta - u_{\text{tgt}}\|_2^2.$$
      Evaluating $u_\theta(z_1, 0, 1)$ directly yields a 1-NFE generator without multi-stage distillation.
11. **Shortcut Models** — Kevin Frans, Danijar Hafner, Sergey Levine, Pieter Abbeel (UC Berkeley), *"One Step Diffusion via Shortcut Models"*, ICLR 2025 (Oral), [`arXiv:2410.12557`](https://arxiv.org/abs/2410.12557).
    - **Core Insight & Math**: Conditions the velocity network $s_\theta(x_t, t, d)$ on both timestep $t$ and step size $d \in \{2^{-k}\}$, jointly minimizing base flow matching ($d = 0$) and two-step self-consistency:
      $$x_{t+d} = x_t + d\,s_1, \quad s_{\text{tgt}} = \operatorname{sg}\!\left(\tfrac{1}{2}\big(s_\theta(x_t, t, d) + s_\theta(x_{t+d}, t + d, d)\big)\right), \quad \mathcal{L}_{\text{sc}} = \frac{1}{D}\|s_\theta(x_t, t, 2d) - s_{\text{tgt}}\|_2^2.$$
12. **SCFM** — Xu Cai, Yang Wu, Qianli Chen, Haoran Wu, Lichuan Xiang, Hongkai Wen, *"Shortcutting Pre-trained Flow Matching Diffusion Models is Almost Free Lunch"*, NeurIPS 2025, [`arXiv:2510.17858`](https://arxiv.org/abs/2510.17858).
    - **Core Insight & Math**: Extends velocity-space shortcutting to post-training distillation of pretrained flow-matching models by enforcing cumulative displacement consistency across multi-substep velocity averages $s_{\text{cum}} = \frac{1}{M}\sum_{m=1}^M s^{(m)}$ over span $2d$:
      $$\mathcal{L}_{\text{cum}} = \frac{4 d^2}{D}\|s_{2d} - s_{\text{cum}}\|_2^2.$$
13. **sCM & TrigFlow** — Cheng Lu, Yang Song (OpenAI), *"Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models"*, ICLR 2025 (Oral), [`arXiv:2410.11081`](https://arxiv.org/abs/2410.11081).
    - **Core Insight & Math**: Unifies diffusion and flow parameterizations on the **TrigFlow** hypersphere $x_t = \cos\!\left(\frac{\pi}{2}t\right) x_0 + \sin\!\left(\frac{\pi}{2}t\right)\epsilon$ and stabilizes continuous-time consistency training $G_\theta(x_t, c, t) \approx \operatorname{sg}(G_\theta(x_{t - \Delta t}, c, t - \Delta t))$ using Pseudo-Huber loss $\sqrt{\|d\|^2 + c^2} - c$ and linear tangent warmup.
14. **DMD** — Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park (MIT / Adobe), *"One-step Diffusion with Distribution Matching Distillation"*, CVPR 2024, [`arXiv:2311.18828`](https://arxiv.org/abs/2311.18828).
    - **Core Insight & Math**: Distills a multi-step teacher into a 1-step generator $x_{\text{fake}} = G_\theta(z, c)$ by minimizing the approximate KL divergence between re-noised fake and real distributions whose gradient reduces to the normalized difference between an online fake score network and the frozen real teacher score, stabilized with an ODE regression anchor:
      $$\nabla_{x_{\text{fake}}}\mathcal{L}_{\text{DMD}} = \frac{s_{\text{fake}}(x_t, c, t) - s_{\text{real}}(x_t, c, t)}{\operatorname{mean}(|x_{\text{fake}} - s_{\text{real}}|)}.$$
15. **DMD2** — Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman (MIT / Adobe), *"Improved Distribution Matching Distillation for Fast Image Synthesis"*, NeurIPS 2024 (Oral), [`arXiv:2405.14867`](https://arxiv.org/abs/2405.14867).
    - **Core Insight & Math**: Eliminates the expensive paired ODE regression dataset of DMD via a **Two Time-Scale Update Rule (TTUR)** (running $K$ online fake-score critic updates per generator step) paired with a non-saturating GAN discriminator loss on real vs. fake noisy latents:
      $$\mathcal{L}_D = -\log\sigma(D(x_{\text{real},t})) - \log\sigma(-D(x_{\text{fake},t})), \qquad \mathcal{L}_G^{\text{GAN}} = -\log\sigma(D(x_{\text{fake},t})).$$
16. **TeaCache** — Feng Liu, Shiwei Zhang, Xiaofeng Wang, Yujie Wei, Haonan Qiu, Yuzhong Zhao et al. (CAS / Alibaba / Fudan / NTU), *"Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model"*, CVPR 2025, [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108).
    - **Core Insight & Math**: Exploits strong correlation between cheap modulated timestep-embedding relative L1 changes $\delta_t$ and expensive DiT block output changes. A fitted cubic polynomial $p(\delta_t) = |c_0 + c_1 \delta_t + c_2 \delta_t^2 + c_3 \delta_t^3|$ accumulates drift $\sum p(\delta_t)$ across skipped steps, triggering full DiT recomputation only when accumulated drift reaches threshold $\tau_{\text{L1}}$.
17. **TaylorSeer** — Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, Linfeng Zhang (SJTU / SDU / UESTC / HKUST-GZ), *"From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers"*, ICCV 2025, [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923).
    - **Core Insight & Math**: Replaces passive feature reuse with $k$-th order ($k \in \{1, 2, 3\}$) Taylor extrapolation over recent exact feature snapshots $\{F(t_i)\}$ via exact Newton backward divided differences (handling both uniform and non-uniform timestep grids):
      $$\hat{F}(t_{\text{target}}) = \sum_{m=0}^{n-1} F[t_K, t_{K-1}, \dots, t_{K-m}] \prod_{j=0}^{m-1} (t_{\text{target}} - t_{K-j}).$$

### 2.2 Implemented SynOP Objects

- **`MeanFlowConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowConfig`)
  - **Fields & Invariants**: `adaptive_p: f64` (`>= 0.0`, default `1.0`; `0.0` = unweighted MSE, `0.5` = Pseudo-Huber gradient scaling, `1.0` = log-Cauchy scaling), `adaptive_c: f64` (`> 0.0`, default `1e-3`), `jvp_clip_norm: Option<f64>` (`> 0.0` if set). Validated via `validate()`.
  - **Lifecycle**: L6 Training configuration for 1-NFE MeanFlow distillation.
- **`MeanFlowStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowStepOutput`)
  - **Fields**: `r`, `t`, `interval_span` ($t - r$), `u_target`, `adaptive_weight`, `mse_loss`, `loss`, `effective_potential_loss` (exact smooth antiderivative $\Phi_p$ whose unconstrained gradient equals `d_u_pred`), `one_step_nfe_residual` ($\sqrt{\text{mse\_loss}}$), `d_u_pred`, and `metrics: MetricMap`.
  - **Lifecycle**: L6 Training step diagnostic and gradient payload.
- **`mean_flow_step`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_step`)
  - **Invariants**: Enforces finite equal-length slices `(u_pred, v_t, jvp_du_dt)` and $0 \le r \le t \le 1$, applies optional L2 clipping on the stop-gradient JVP tangent, and computes both `d_u_pred[i] = w * (2/D) * (u_pred[i] - u_target[i])` and the smooth antiderivative potential $\Phi_p$ (`ln_1p(sq_err_sum / c) / D` at $p = 1$).
  - **Lifecycle**: L6 pure functional Training loss/gradient kernel.
- **`mean_flow_fixed_weight_surrogate`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_fixed_weight_surrogate`)
  - **Semantics**: Evaluates `fixed_weight * (1 / D) * ||u_pred - u_target||_2^2` for explicit stop-gradient verification.
  - **Lifecycle**: L6 Training verification utility.
- **`MeanFlowTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowTrainer`)
  - **Fields & Methods**: Stateful trainer wrapping `MeanFlowConfig`, `CallbackChain`, running `total_steps`, `mean_loss`, `one_step_nfe_residual`, `last_loss`, `last_one_step_nfe_residual`. `step_mean_flow` executes `mean_flow_step`, emits `TrainEvent::StepEnd`, and updates running telemetry atomically.
  - **Lifecycle**: L6 Training (`distill::`) non-RL flow distiller.
- **`ShortcutScfmConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmConfig`)
  - **Fields & Invariants**: `sc_weight: f64` (`>= 0.0`, default `1.0`), `fm_weight: f64` (`>= 0.0`, default `0.25`), `cumulative_weight: f64` (`>= 0.0`, default `0.1`).
  - **Lifecycle**: L6 Training configuration combining Shortcut Models and SCFM.
- **`ShortcutScfmStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmStepOutput`)
  - **Fields**: `t`, `step_size_d`, `s_target` ($\frac{1}{2}(s_1 + s_2)$), `sc_loss`, `fm_loss`, `cumulative_loss`, `total_loss`, `d_s_2d`, `d_s_base: Option<Vec<f64>>`, `metrics: MetricMap`.
  - **Lifecycle**: L6 Training gradient and metric payload.
- **`shortcut_midpoint_state`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_midpoint_state`)
  - **Invariants**: Computes Euler midpoint $x_{t+d} = x_t + d\,s_1$ for finite equal-length slices and $d \in (0, 1]$.
  - **Lifecycle**: L6 Training trajectory bootstrapping helper.
- **`cumulative_velocity_from_steps`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::cumulative_velocity_from_steps`)
  - **Invariants**: Averages $M \ge 1$ equal-substep velocities into $s_{\text{cum}} = \frac{1}{M}\sum_m s^{(m)}$ over $[t, t + 2d]$.
  - **Lifecycle**: L6 Training SCFM cumulative target builder.
- **`shortcut_step_sizes`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_step_sizes`)
  - **Invariants**: Emits dyadic step sizes $[2^{-\text{max\_pow2}}, \dots, 1/2]$ for `max_pow2 in 1..=30`.
  - **Lifecycle**: L6 Training & Serving dyadic step schedule generator.
- **`shortcut_scfm_step`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_scfm_step`)
  - **Invariants**: Enforces $t \in [0, 1)$, $d > 0$, $t + 2d \le 1 + 10^{-9}$; returns exact analytical gradients `d_s_2d` (combining self-consistency and optional $4 d^2$-scaled SCFM cumulative consistency) and optional `d_s_base` for flow-matching anchor loss.
  - **Lifecycle**: L6 Training pure functional kernel.
- **`ShortcutScfmTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmTrainer`)
  - **Methods**: `new`, `with_callback`, `step_shortcut`, `reset_telemetry`, and running mean accessors (`mean_total_loss`, `mean_sc_loss`, `mean_fm_loss`, `mean_cumulative_loss`).
  - **Lifecycle**: L6 Training (`distill::`) stateful trainer.
- **`ScmBatchItem` & `ScmConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::scm::{ScmBatchItem, ScmConfig}`)
  - **Fields**: `ScmBatchItem` holds `clean_sample`, `noise`, `conditioning`, `t_high`, `t_low`; `ScmConfig` configures `train: TrainConfig`, `huber_c: f64` (`0.05`), and `tangent_warmup_steps: usize` (`10`).
  - **Lifecycle**: L6 Training batch & config for sCM/TrigFlow distillation.
- **`ScmTrainer<G: GeneratorBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::scm::ScmTrainer`)
  - **Mechanics**: Constructs TrigFlow spherical states $x_t = \cos(\frac{\pi}{2}t) x_0 + \sin(\frac{\pi}{2}t)\epsilon$ (`trigflow_state`), enforces exact clean boundary target when `t_low <= 1e-4` else stop-grad generator self-prediction, scales loss by linear warmup $\min(1, (\text{step} + 1) / \text{tangent\_warmup\_steps})$, and applies clipped parameter steps through `GeneratorBackend`.
  - **Lifecycle**: L6 Training (`distill::`) continuous-time consistency distiller.
- **`scm_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::scm_consistency_loss`)
  - **Formula & Invariants**: Computes weighted Pseudo-Huber loss $\frac{w}{D}\sum_i (\sqrt{d_i^2 + c^2} - c)$ with $c = \max(\text{huber\_c}, 10^{-5})$ and exact analytical gradient $\frac{w}{D}\frac{d_i}{\sqrt{d_i^2 + c^2}}$.
  - **Lifecycle**: L6 Training kernel invoked by `ScmTrainer`.
- **`DmdBatchItem` & `DmdConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::dmd::{DmdBatchItem, DmdConfig}`)
  - **Fields**: `DmdBatchItem` carries `noise`, `conditioning`, `diffusion_noise`, `timestep`, optional `real_sample` (for DMD2 GAN head), and optional `ode_anchor` (for DMD regression anchor). `DmdConfig` sets `train: TrainConfig`, `fake_score_lr: f64` (`1e-4`, strictly finite `> 0`), `fake_score_steps_per_gen_step: usize` (default `2`, TTUR critic ratio), `normalize_dmd_grad: bool` (`true`), `gan_weight: f64` (`0.0`), `regression_anchor_weight: f64` (`0.0`).
  - **Lifecycle**: L6 Training batch and hyperparameter specification for DMD/DMD2.
- **`DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::dmd::DmdTrainer`)
  - **Mechanics**: Runs a 4-stage `train_step`: (1) 1-step generation $x_{\text{fake}} = G_\theta(z, c, 1.0)$ and Rectified-Flow re-noising $x_t = (1 - t) x_{\text{fake}} + t\epsilon$ with $t$ clamped to $[10^{-4}, 1 - 10^{-4}]$; (2) TTUR online Fake Score critic updates for `fake_score_steps_per_gen_step` iterations; (3) optional DMD2 GAN critic update on re-noised real vs. fake samples; (4) normalized DMD score-matching generator gradient plus optional ODE regression anchor, clipped step, and optional `WeightSyncPort` publication.
  - **Lifecycle**: L6 Training (`distill::`) with 1-way `WeightSyncPort` handoff to Serving.
- **`dmd_score_matching_grad`**, **`fake_score_denoising_loss`**, **`dmd2_gan_critic_loss`**, **`dmd2_gan_generator_loss`**, **`dmd_regression_anchor_loss`** (`fn`s, `synop-framework` :: `synop_framework::distill::losses`)
  - **Formulas**:
    - `dmd_score_matching_grad`: $g_i = \frac{w_t}{D\cdot\text{norm}}(s_{\text{fake},i} - s_{\text{real},i})$ with $\text{norm} = \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4})$ when `normalize == true`.
    - `fake_score_denoising_loss`: `weight * mean((pred - target)^2)`.
    - `dmd2_gan_critic_loss`: $\operatorname{mean}(-\log\sigma(r) - \log\sigma(-f))$; `dmd2_gan_generator_loss`: $\operatorname{mean}(-\log\sigma(f))$.
    - `dmd_regression_anchor_loss`: $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$ with exact gradient $\frac{w}{D}(x_{\text{fake}} - x_{\text{anchor}})$.
  - **Lifecycle**: L6 Training analytical loss/gradient primitives shared by `DmdTrainer` and `SelfForcingVideoTrainer`.
- **`FeatureCacheForecaster`** (`trait`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FeatureCacheForecaster`)
  - **Contract**: Dyn-compatible (`Send + Sync`, verified via `const _: Option<&dyn FeatureCacheForecaster> = None`) L3 interface with `name`, `order`, `len`, `is_empty`, `reset`, `observe(&mut self, t: f32, feature: DenseTensor)`, and `forecast(&self, ctx: &ComputeContext, target_t: f32) -> ComputeResult<DenseTensor>`.
  - **Lifecycle**: L3 Serving inference acceleration SPI for DiT and Looped-DiT denoising loops.
- **`TaylorSeerForecaster`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TaylorSeerForecaster`)
  - **Fields & Invariants**: `order: usize` (`1..=3`), sliding `history: Vec<(f32, DenseTensor)>` capped at `order + 1` strictly distinct timesteps (deduplicating coordinates within `1e-9`), and `expected_shape` guard. `newton_weights(target_t)` solves the `f64` Newton divided-difference table on unit basis vectors via Horner evaluation, and `forecast` executes a 100% device-resident weighted tensor sum over cached `DenseTensor`s.
  - **Lifecycle**: L3 Serving zero-training feature forecasting primitive.
- **`DiffusionCachePolicy`**, **`DiffusionCacheTelemetry`**, & **`DiffusionStepCacheRuntime`** (`enum`, `struct`, `struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Variants & Invariants**:
    - `DiffusionCachePolicy::TeaCache { l1_drift_threshold: f32, rescale_poly: [f32; 4] }`: evaluates $|c_0 + x(c_1 + x(c_2 + x c_3))|$ via Horner's method on $|{\text{timestep\_embed\_delta\_l1}}|$, accumulates drift until `>= l1_drift_threshold`, and serves last cached features on skipped steps.
    - `DiffusionCachePolicy::TaylorSeer { order: usize, compute_interval: usize, max_extrapolation_steps: usize }`: requires `order in 1..=3` and `compute_interval >= 1`; warms up `order + 1` exact snapshots, enforces monotonic `step_idx` and `max_extrapolation_steps`, and evaluates exact in-place `f64` Newton backward divided differences inside `predict_or_get_features`.
    - `DiffusionCacheTelemetry` reports `total_steps`, `computed_steps`, `skipped_steps`, and `speedup_factor = total_steps / computed_steps`.
  - **Lifecycle**: L5 pure Serving runtime (`INV-5`: zero training imports) consumed directly by `UniversalImageGenEngine` and `UniversalVideoGenEngine`.

---

## 3. Direct Differentiable Reward, Preference Alignment & Online Diffusion/Flow RL

### 3.1 Foundational Research Papers

18. **ImageReward & ReFL** — Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai Li, Ming Ding, Jie Tang, Yuxiao Dong (Tsinghua / Zhipu), *"ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation"*, NeurIPS 2023, [`arXiv:2304.05977`](https://arxiv.org/abs/2304.05977).
    - **Core Insight & Math**: Trains a general-purpose human preference reward model (`ImageReward`) and introduces **Reward Feedback Learning (ReFL)**, backpropagating differentiable reward gradients directly through a late-step denoised prediction $\hat{x}_0$ while regularizing against pretrained drift.
19. **DRaFT** — Kevin Clark, Paul Vicol, Kevin Swersky, David J. Fleet (Google DeepMind), *"Directly Fine-Tuning Diffusion Models on Differentiable Rewards"*, ICLR 2024, [`arXiv:2309.17400`](https://arxiv.org/abs/2309.17400).
    - **Core Insight & Math**: Demonstrates that full-trajectory backpropagation through differentiable rewards is memory-prohibitive and proposes **DRaFT-$K$**, truncating gradient flow strictly to the last $K$ denoising steps (`trunc_backprop_steps`).
20. **Diffusion-DPO** — Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, Nikhil Naik (Salesforce AI / Stanford), *"Diffusion Model Alignment Using Direct Preference Optimization"*, CVPR 2024, [`arXiv:2311.12908`](https://arxiv.org/abs/2311.12908).
    - **Core Insight & Math**: Adapts DPO to diffusion/flow models by substituting the intractable trajectory log-likelihood ratio with the ELBO denoising MSE difference between preferred (`w`) and dispreferred (`l`) trajectories relative to a frozen reference model:
      $$m = -\frac{\beta}{2}\Big[\big(\text{MSE}_\theta(w) - \text{MSE}_{\text{ref}}(w)\big) - \big(\text{MSE}_\theta(l) - \text{MSE}_{\text{ref}}(l)\big)\Big], \qquad \mathcal{L}_{\text{Diff-DPO}} = -\log\sigma(m).$$
21. **DDPO** — Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine (UC Berkeley / MIT), *"Training Diffusion Models with Reinforcement Learning"*, ICLR 2024, [`arXiv:2305.13301`](https://arxiv.org/abs/2305.13301).
    - **Core Insight & Math**: Casts multi-step reverse denoising as a finite-horizon Markov Decision Process where each stochastic transition step provides exact Gaussian transition log-probabilities $\log p_\theta(x_{t-1} \mid x_t, c)$, enabling PPO-clipped policy-gradient updates for arbitrary non-differentiable black-box rewards.
22. **Flow-GRPO** — Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, Wanli Ouyang, *"Flow-GRPO: Training Flow Matching Models via Online RL"*, 2025, [`arXiv:2505.05470`](https://arxiv.org/abs/2505.05470).
    - **Core Insight & Math**: Converts deterministic Rectified Flow ODEs into marginals-equivalent Flow-SDEs to expose stochastic per-step transition log-probabilities, pairing them with critic-free Group Relative Policy Optimization (GRPO) advantages computed across prompt-grouped rollouts.
23. **DanceGRPO** — Zeyue Xue, Jie Wu, Yu Gao et al. (ByteDance Seed / HKU), *"DanceGRPO: Unleashing GRPO on Visual Generation"*, 2025, [`arXiv:2505.07818`](https://arxiv.org/abs/2505.07818).
    - **Core Insight & Math**: Unifies GRPO across both diffusion and rectified-flow visual generation (text-to-image, text-to-video, and image-to-video), using shared initialization noise per group and weighted per-timestep/per-chunk surrogate aggregation across spatiotemporal trajectories.
24. **GRPO-Guard** — Jing Wang, Jiajun Liang, Jie Liu, Henglin Liu, Gongye Liu, Jun Zheng, Wanyuan Pang, Ao Ma, Zhenyu Xie, Xintao Wang, Meng Wang, Pengfei Wan, Xiaodan Liang, *"GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping"*, 2025, [`arXiv:2510.22319`](https://arxiv.org/abs/2510.22319).
    - **Core Insight & Math**: Diagnoses reward hacking in Flow-GRPO/DanceGRPO as severe cross-group log-ratio variance explosion $\sigma_t \gg \sigma_{\text{target}}$ at noisy timesteps. Normalizes per-timestep cross-group log-ratios $\Delta_i = \log \pi_\theta - \log \pi_{\text{old}}$ by $s_t = \max\!\big(1, \sqrt{\operatorname{Var}(\Delta) + \epsilon} / \sigma_{\text{target}}\big)$ before asymmetric clipping $\operatorname{clip}(\exp(\Delta_i / s_t), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})$ and scales unclipped gradients by $1 / s_t$.

### 3.2 Implemented SynOP Objects

- **`DifferentiableReward`** (`trait`, `synop-framework` :: `synop_framework::distill::refl::DifferentiableReward`)
  - **Contract**: Open `Send + Sync` SPI with `score_and_grad(&self, traj: &DenoisingTrajectory, pred: &[f32]) -> FrameworkResult<(f32, Vec<f32>)>` for ImageReward, HPSv2, PickScore, or VideoAlign differentiable reward evaluators.
  - **Lifecycle**: L6 Training SPI (`distill::`).
- **`ReflConfig` & `ReflTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::refl`)
  - **Fields & Mechanics**: `ReflConfig` sets `train: TrainConfig`, `reward_scale: f64` (`1.0`), `anchor_weight: f64` (`0.1`), and `trunc_backprop_steps: usize` (`1`, DRaFT-$K$). `ReflTrainer::train_step` queries `PolicyBackend`, evaluates `DifferentiableReward::score_and_grad`, combines anchor MSE gradient with `-reward_scale * d_rew_d_pred`, validates finiteness, and applies clipped policy steps.
  - **Lifecycle**: L6 Training (`distill::`, strictly separated from online `rl::` because it uses analytical reward gradients rather than policy-gradient exploration).
- **`refl_direct_reward_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::refl_direct_reward_loss`)
  - **Formula**: Evaluates $-\text{reward\_scale}\cdot r + \text{anchor\_weight}\cdot \frac{1}{D}\|p - p_{\text{ref}}\|_2^2$ and returns exact anchor gradients $\frac{2\cdot\text{anchor\_weight}}{D}(p_i - p_{\text{ref},i})$.
  - **Lifecycle**: L6 Training loss primitive.
- **`DiffusionDpoConfig` & `DiffusionDpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::alignment::diffusion_dpo`)
  - **Fields & Mechanics**: `DiffusionDpoConfig` holds `train: TrainConfig` and `beta: f64` (default `100.0`, strictly finite `> 0`; typically `500..5000` for raw diffusion MSE or `1..10` for normalized flow velocity). `DiffusionDpoTrainer::train_step` pairs `PreferencePair<DenoisingTrajectory>` into chosen/rejected samples, calls `diffusion_dpo_loss`, tracks `diffusion_dpo/{loss,margin,accuracy}`, and updates `PolicyBackend`.
  - **Lifecycle**: L6 Training (`alignment::`) offline pairwise preference trainer for both image (`T = 1`) and video (`T > 1`) trajectories.
- **`diffusion_dpo_loss`** (`fn`, `synop-framework` :: `synop_framework::alignment::losses::diffusion_dpo_loss`)
  - **Formula**: Computes $m = -0.5\beta\big((\text{MSE}_w - \text{MSE}_{\text{ref},w}) - (\text{MSE}_l - \text{MSE}_{\text{ref},l})\big)$, $\mathcal{L} = -\log\sigma(m)$, and exact analytical gradients `grad_w` and `grad_l` with respect to predicted velocity/noise vectors.
  - **Lifecycle**: L6 Training preference loss kernel.
- **`ddpo_flow_grpo_loss`** (`fn`, `synop-framework` :: `synop_framework::rl::losses::diffusion_control::ddpo_flow_grpo_loss`)
  - **Formula & Invariants**: Computes normalized per-step weighted clipped PPO/GRPO surrogate loss with asymmetric bounds `[1 - clip_low, 1 + clip_high]`, exact log-prob gradients (`0.0` when clipped, `-wt * ratio * adv` otherwise), and optional reference KL penalty under `KlEstimator::{K1, K2, K3}`.
  - **Lifecycle**: L6 Training (`rl::`) core loss shared by `FlowGrpoTrainer` and `VideoGrpoTrainer`.
- **`GrpoGuardConfig`**, **`GrpoGuardRatioOutput`**, & **`grpo_guard_regulated_ratio`** (`struct`, `struct`, `fn`, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **Fields & Invariants**: `target_std: f64` (`0.2`, `> 0`), `variance_eps: f64` (`1e-8`, `> 0`), `eps_low: f64` (`0.2`, in `(0, 1)`), `eps_high: f64` (`0.28`, `> 0`), `center_log_ratios: bool` (`false`), `always_normalize: bool` (`false` = dampen only when $\sigma_t > \text{target\_std}$). `grpo_guard_regulated_ratio` computes cross-group mean/std, divisor `normalization_scale`, clamped regulated log-ratios (`[-20, 20]`), `unclipped_ratios`, `regulated_ratios` in `[1 - eps_low, 1 + eps_high]`, and `clip_fraction`.
  - **Lifecycle**: L6 Training (`rl::`) variance-regulation guard against diffusion/flow reward hacking.
- **`FlowGrpoConfig` & `FlowGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **Fields & Mechanics**: Configures `group_size` (`4`), `ppo_epochs` (`1`), `clip_low`/`clip_high` (`0.1`), `kl_beta` (`0.02`), `kl_estimator` (`K3`), `advantage_kind: GrpoAdvantageKind` (`StandardGrpo`, `DrGrpo`, `Rloo`), and `video_early_step_boost: f32` (`1.0`). Opt-in `with_grpo_guard(GrpoGuardConfig)` routes every `(group_id, t)` slice through `grpo_guard_regulated_ratio` and `guarded_flow_grpo_sample_loss` (scaling unclipped gradients by `1 / scale_t`), while emitting `flow_grpo/grpo_guard_mean_scale` and optional `WeightSyncPort` snapshots.
  - **Lifecycle**: L6 Training (`rl::`) unified DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard trainer over 5D `[B, T, C, H, W]` trajectories.
- **`VideoGrpoConfig` & `VideoGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::video::video_grpo`)
  - **Fields & Mechanics**: Operates natively on `SamplePayload::Video` (`VideoTrajectory`) with `temporal_smoothness_penalty: f64` (`0.1`), `flicker_penalty: f64` (`0.2`), and `early_chunk_weight: f32` (`1.25` multiplier on first half of causal chunks). Subtracts `video_temporal_consistency_loss` from raw multi-axis rewards before group advantage normalization (`StandardGrpo` / `DrGrpo` / `Rloo`) and `ddpo_flow_grpo_loss`.
  - **Lifecycle**: L6 Training (`rl::`) video-native RL trainer with optional `WeightSyncPort`.
- **`video_temporal_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::video_temporal_consistency_loss`)
  - **Formula**: Computes $w_1 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - z_t\|_2^2 + w_2 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$ (1st-order motion jump + 2nd-order anti-flicker acceleration penalty) over `frame_latents: &[Vec<f32>]`.
  - **Lifecycle**: L6 Training regularizer shared by `VideoGrpoTrainer` and `SelfForcingVideoTrainer`.

---

## 4. Image & Video Diffusion Backbones, Looped Diffusion & Spatiotemporal Attention

### 4.1 Foundational Research Papers

25. **DiT** — William Peebles, Saining Xie (UC Berkeley / NYU), *"Scalable Diffusion Models with Transformers"*, ICCV 2023, [`arXiv:2212.09748`](https://arxiv.org/abs/2212.09748).
    - **Core Insight & Math**: Replaces U-Net convolutional backbones with isotropic patchified Vision Transformers conditioned via **AdaLN-Zero**: a zero-initialized projection maps $\operatorname{SiLU}(c) \mapsto (\beta_1, \gamma_1, \alpha_1, \beta_2, \gamma_2, \alpha_2) \in \mathbb{R}^{6D}$ modulating LayerNorm as $\operatorname{LN}(x) \odot (1 + \gamma) + \beta$ and residual branches as $x + \alpha \odot f(\cdot)$, guaranteeing exact identity initialization (`y == x`).
26. **Stable Diffusion 3 (MMDiT)** — Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller et al. (Stability AI), *"Scaling Rectified Flow Transformers for High-Resolution Image Synthesis"*, ICML 2024, [`arXiv:2403.03206`](https://arxiv.org/abs/2403.03206).
    - **Core Insight & Math**: Introduces **Multimodal Diffusion Transformer (MMDiT)** dual-stream blocks maintaining separate weights (AdaLN-Zero, QKV projections, QK-RMSNorm, output projections, and FFNs) for visual latent tokens $A \in \mathbb{R}^{B \times S_a \times D}$ and text tokens $B \in \mathbb{R}^{B \times S_b \times D}$ while concatenating $Q, K, V$ along the sequence axis ($S_a + S_b$) for joint bidirectional attention, paired with logit-normal Rectified Flow timestep sampling and resolution-dependent shift schedules.
27. **Wan 2.1 / Wan 2.2 MoE-DiT** — Wan Team (Alibaba Group), *"Wan: Open and Advanced Large-Scale Video Generative Models"*, 2025, [`arXiv:2503.20314`](https://arxiv.org/abs/2503.20314).
    - **Core Insight & Math**: Pairs a temporal-causal 3D Video VAE (strict left-side temporal padding for zero future leakage and streaming tiled decode) with a 3D tubelet-patchified Flow DiT using 3D factorized $(t, h, w)$ RoPE and shifted Rectified Flow (`shift = 5.0`). Wan 2.2 extends the architecture to dual-boundary Mixture-of-Experts denoising (`boundary = 0.875`) specializing high-noise vs. low-noise experts.
28. **Mobius (Latent Cycle Shift)** — Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao, *"Mobius: Text to Seamless Looping Video Generation via Latent Shift"*, 2025, [`arXiv:2502.20307`](https://arxiv.org/abs/2502.20307).
    - **Core Insight & Math**: Eliminates start/end loop seams in video diffusion without retraining by applying a cyclic frame-axis shift $f \mapsto (f + s_k) \bmod F$ to the video latent tensor prior to each denoising step and exact inverse unshifting after velocity prediction.
29. **Radial Attention** — Muyang Li, Haocheng Xi, Song Han, Yujun Lin, Xingyang Li (MIT), *"Radial Attention: $\mathcal{O}(n\log n)$ Sparse Attention with Energy Decay for Long Video Generation"*, 2025, [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852).
    - **Core Insight & Math**: Exploits spatiotemporal energy decay across temporal distance $\Delta t = |t_q - t_k|$ by decaying the permitted spatial attention band logarithmically, $\operatorname{band}(\Delta t) = \max\!\big(1, \lfloor W_{\text{base}} / 2^{\lfloor\log_2(\Delta t + 1)\rfloor}\rfloor\big)$, reducing attention complexity from $O(N^2)$ to $O(N \log N)$.
30. **Sparse VideoGen2 (SVG2)** — Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang et al. (UC Berkeley / MIT / Stanford / Tsinghua), *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*, 2025, [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875).
    - **Core Insight & Math**: Clusters key tokens via $k$-means to permute semantically related tokens into contiguous blocks, scores queries against cluster centroids to select top-$k$ semantic clusters, computes densified block-sparse attention, and scatters outputs back to original token order.
31. **SageAttention2** — Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen (Tsinghua), *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*, ICML 2025, [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958).
    - **Core Insight & Math**: Exploits softmax shift invariance $\operatorname{softmax}(q (K - \bar{k})^\top) = \operatorname{softmax}(q K^\top)$ by subtracting channel-wise key means $\bar{K}_c = \operatorname{mean}_t K_{t,c}$ before low-bit block quantization, eliminating severe channel-outlier quantization error in attention logits.

### 4.2 Implemented SynOP Objects

- **`ConditionedDiTConfig` & `ConditionedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::diffusion_flow::dit`)
  - **Fields & Invariants**: `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `cross_attn_kv_dim: Option<usize>`, `qk_norm`, `use_swiglu`, `mask_mode`, `pos_encoding`, `norm_eps`. `ada_ln_proj` is strictly zero-initialized at construction so the block begins as exact identity (`y == x`). Implements `Module` and `PortModule` (`PORT_HIDDEN`/`PORT_LATENT`/`PORT_INPUT` + `PORT_COND`/`PORT_TIMESTEP` + optional `PORT_ENCODER_KV`/`PORT_MASK`/`PORT_POSITION_IDS`) with full `ParamOverlay` (LoRA/Quant) propagation.
  - **Lifecycle**: L3 Training & Serving core DiT building block.
- **`MMDiTConfig` & `MMDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::mmdit`)
  - **Fields & Invariants**: Dual streams A (`ada_a`, `qkv_a`, optional `q_norm_a`/`k_norm_a` per head dim, `proj_a`, SwiGLU `mlp_{gate,up,down}_a`) and B (`*_b`), both AdaLN-Zero initialized. `forward` executes 100% device-resident `cat_dim` over $S_a + S_b$ followed by native L1 `sdpa` and `slice_dim` split-back. Requires `d_model % n_heads == 0`.
  - **Lifecycle**: L3 Training & Serving dual-stream multimodal DiT block for SD3, FLUX, AuraFlow, and audio-video DiTs.
- **`CausalConv3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::CausalConv3d`)
  - **Fields & Invariants**: Wraps `Conv3d` with `kernel_t` and `spatial_padding: [usize; 2]`. Prepends `kernel_t - 1` zero frames strictly on the left (past) side of temporal axis `dim = 2` via device-resident `cat_dim` before `conv3d`, guaranteeing zero future frame leakage on 5D `[N, C, T, H, W]` tensors.
  - **Lifecycle**: L3 Training & Serving causal 3D video VAE encoder/decoder layer.
- **`ConvTranspose3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::ConvTranspose3d`)
  - **Fields & Invariants**: `weight: [C_in, C_out, kD, kH, kW]`, optional `bias`, `stride`, `padding`, `output_padding: [usize; 3]`. Computes volumetric transposed convolution on `[N, C_in, D, H, W]` with work-stealing CPU parallelism.
  - **Lifecycle**: L3 Training & Serving 3D Video VAE decoder and volumetric upsampling layer.
- **`PatchEmbed3d` & `Unpatchify3d`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::video3d`)
  - **Fields & Invariants**: `patch_size: [pt, ph, pw]` and linear `proj`. `PatchEmbed3d::forward` executes device-resident rank-8 `reshape` + `permute_nd(&[0, 2, 4, 6, 1, 3, 5, 7])` mapping `[B, C, T, H, W]` into `(tokens: [B, gt*gh*gw, D], coords: Vec<[usize; 3]>)` emitting `(t, h, w)` grid indices for 3D M-RoPE. `Unpatchify3d::forward` performs the exact inverse rank-8 `permute_nd(&[0, 4, 1, 5, 2, 6, 3, 7])` back to 5D video latents.
  - **Lifecycle**: L3 Training & Serving video DiT input/output tubelet codec.
- **`AudioVisualSyncBlock`**, **`ConvTranspose1d`**, & **`SnakeActivation`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::audio_av`)
  - **Fields & Invariants**: `AudioVisualSyncBlock` synchronizes video `[B, T_v, D]` and audio `[B, T_a, D]` via bidirectional residual cross-attention biased by a Gaussian relative-time alignment prior $-\frac{(t_q - t_k)^2}{2\sigma^2}$ (`temporal_sigma.max(1e-3)`). `ConvTranspose1d` implements device-resident 1D transposed convolution via `conv_transpose2d(H=1)` and `SnakeActivation` computes $x + \frac{1}{\alpha}\sin^2(\alpha x)$ with per-channel learnable `alpha`.
  - **Lifecycle**: L3 Training & Serving audio-visual synchronization and neural vocoder primitives co-located in `multimodal_gen`.
- **`LoopedDiTConfig` & `LoopedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **Fields & Invariants**: Shared-weight recurrent DiT block using fused L1 `adaln_rmsnorm` with `tanh`-bounded residual gates (`gate_msa`, `gate_mlp`), **Self-Modulating Attention** (`sigmoid(self_mod_gate(h_mod1)) * attn_raw`) to prevent cross-loop feature collapse, `zero_init_adaln`, SwiGLU/GELU FFN, and `forward_looped` / `forward_looped_with_overlay` collecting all $K$ intermediate loop hidden states when `collect_deep_supervision == true`.
  - **Lifecycle**: L3 Training (deep supervision across $K$ weight-tied loops) and Serving (parameter-efficient iterative refinement).
- **`DualLoopStateCarry`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::DualLoopStateCarry`)
  - **Fields & Invariants**: Maintains `cur_norm`, `horiz_norm`, `vert_norm` (`RmsNorm`) and `horiz_gate_proj`, `vert_gate_proj` (`Linear(2D -> D)`). `carry_step` applies convex sigmoid interpolation $\text{acc} + \sigma(W[\operatorname{norm}(\text{acc}); \operatorname{norm}(\text{prev})])\odot(\text{prev} - \text{acc})$ independently along the horizontal denoising-step axis $t$ and vertical depth-loop axis $k$, guaranteeing exact fixed-point preservation and strict convex-hull boundedness.
  - **Lifecycle**: L3 Training & Serving state-carry bridge for doubly iterative masked and continuous looped diffusion.
- **`LatentCycleShiftSchedule`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::LatentCycleShiftSchedule`)
  - **Fields & Invariants**: `num_frames: usize` (`> 0`), `stride: usize`. `step_shift_offset` computes `(step_idx * stride) % num_frames` using overflow-safe `u128` arithmetic; `shift_frames` / `unshift_frames` invoke L1 `roll(ctx, x, ±k, 1)` on 4D `[B, F, S, D]` latents guaranteeing bit-identical round-trip invertibility `unshift(shift(x, k), k) == x`.
  - **Lifecycle**: L3 Serving (and zero-parameter training-free inference) invoked by `UniversalVideoGenEngine` when `VideoGenRequest::cycle_shift_stride` is set.
- **`SharedMemoryFfnPool`**, **`MobiusBackwardResidual`**, **`MobiusAttentionReasoner`**, **`MobiusDecoupledConfig`**, **`MobiusReasoningOutput`**, & **`MobiusDecoupledBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **Fields & Invariants**: Decoupled knowledge-reasoning architecture co-located with looped diffusion primitives. `SharedMemoryFfnPool` holds ONE `Arc`-shareable `SwiGluExpertBank` (`num_experts`, `1 <= top_k <= num_experts`) routed via `moe_topk_permute_fwd` / `moe_unpermute_combine_fwd` with zero parameter duplication across blocks. `MobiusBackwardResidual` maintains a shallow-anchor + rotating deep carrier bank (`capacity >= 1`, pinning slot `0` when `capacity >= 2`) performing content-addressed soft attention and gated backward residual fusion $h + \sigma(W_g[h; c_{\text{mix}}])\odot W_p(c_{\text{mix}})$. `MobiusDecoupledBlock` runs `M = num_reasoners` independent `MobiusAttentionReasoner` stages querying the single `SharedMemoryFfnPool` across `num_loops >= 1` cycles and returns `MobiusReasoningOutput`.
  - **Lifecycle**: L3 Training & Serving decoupled reasoning-memory primitives pairing with L0 CUDA L2 pinning.
- **`radial_spatiotemporal_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::radial_spatiotemporal_attn`)
  - **Signature & Invariants**: Dispatches across `NativeCuda`, `NativeCpu`, and `HostBridged` on dense F32 `[B, H, N, D]` `Q` and `[B, H_kv, N, D]` `K, V` (`H % H_kv == 0`, `frames * spatial_tokens == N`). Applies $\operatorname{band}(\Delta t) = \max(1, \text{base\_band\_width} \gg \lfloor\log_2(\Delta t + 1)\rfloor)$ and optional `causal_temporal` masking, returning `(out, active_density)`.
  - **Lifecycle**: L1 compute kernel for Training and Serving long-video DiT self-attention.
- **`svg2_semantic_block_sparse_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::svg2_semantic_block_sparse_attn`)
  - **Signature & Invariants**: Validates `1 <= top_k_clusters <= num_clusters <= N`; runs deterministic strided-init Lloyd $k$-means (`kmeans_iters`), permutes `K`/`V` into cluster blocks, routes each query to `top_k_clusters` plus its own cluster (guaranteeing strictly positive softmax mass), and scatters outputs back. Matches exact dense SDPA when `top_k_clusters == num_clusters`.
  - **Lifecycle**: L1 compute kernel for Serving and long-context Training.
- **`sage_smooth_quant_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::sage_smooth_quant_attn`)
  - **Signature & Invariants**: Validates `block_size >= 1` and `H % H_kv == 0`; subtracts channel-wise key mean $\bar{K}_c$, quantizes `Q` and $K_{\text{smooth}}$ per `block_size` block to symmetric INT8 (`[-127, 127]`), and computes stabilized online softmax with FP32 value accumulation on CPU and CUDA NVRTC.
  - **Lifecycle**: L1 quantized attention kernel for high-throughput Serving.
- **`ImageGenArchFamily`**, **`ImageGenCatalogEntry`**, **`ImageGenConfig`**, **`ImageGenRequest`**, **`ImageGenTelemetry`**, **`ImageGenOutput`**, **`ImageVae2d`**, & **`UniversalImageGenEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::image_gen`, with catalog helpers `supported_image_gen_models`, `normalize_image_gen_model_type`, `lookup_image_gen_model`, `rgb_tensor_to_ppm_bytes`)
  - **Architecture Coverage**: Catalogs 11 models across 4 `ImageGenArchFamily` variants: `MmDiTFlow` (`flux`, `sd3`, `auraflow`, `qwen_image`), `CrossAttnDiT` (`dit`, `pixart`, `lumina`, `hunyuan_dit`), `LatentUNet` (`sdxl`, `sd15`), and `LoopedDiTFlow` (`looped_dit`, wired directly to L3 `LoopedDiTBlock` + `FlowMapConditioner`). Includes AutoencoderKL-compatible `ImageVae2d`, Diffusers + FLUX BFL/ComfyUI dialect canonicalization (`from_hf_dir`, `from_hf_dir_with_lora`), `with_transport_formulation`, `with_step_cache_policy` (`DiffusionStepCacheRuntime`), and `forward_looped_deep_supervision`.
  - **Lifecycle**: External `SynOP-Serve` pure inference engine (strictly outside core crates per `INV-5`).
- **`VideoGenArchFamily`**, **`VideoGenCatalogEntry`**, **`VideoGenConfig`**, **`VideoAttentionBackend`**, **`VideoGenRequest`**, **`I2vConditioning`**, **`VideoGenTelemetry`**, **`VideoGenOutput`**, **`CausalVideoVae3d`**, **`UniversalVideoGenEngine`**, & **`RollingVideoStreamSession`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::video_gen`, with `supported_video_gen_models`, `normalize_video_gen_model_type`, `lookup_video_gen_model`)
  - **Architecture Coverage**: Catalogs 13 video architectures across 3 `VideoGenArchFamily` variants: `SpatioTemporalFlowDiT` (`wan`, `wan2_2`, `wan2_2_moe`, `framepack`, `causvid`, `self_forcing`, `hunyuan_video`, `ltx_video`, `mochi`, `cosmos_predict`), `ExpertAdaptiveVideoDiT` (`cogvideox`, `opensora`), and `ImageToVideoUNet3D` (`svd`). Exposes selectable `VideoAttentionBackend::{DenseFlash, RadialSpatiotemporal, Svg2SemanticSparse, SageSmoothInt8}`, `CausalVideoVae3d` with streaming temporal tiling (`temporal_tile_frames`), TeaCache/TaylorSeer via `DiffusionStepCacheRuntime`, Mobius `cycle_shift_stride`, and `RollingVideoStreamSession` backed by L5 `RollingVideoKvCache`.
  - **Lifecycle**: External `SynOP-Serve` pure inference engine (`generate_video`, `generate_i2v`, `generate_streaming_rolling_video`).

---

## 5. Autoregressive Causal Video Generation & Long-Horizon Context Packing

### 5.1 Foundational Research Papers

32. **Diffusion Forcing** — Boyuan Chen, Diego Marti Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann (MIT), *"Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion"*, NeurIPS 2024, [`arXiv:2407.01392`](https://arxiv.org/abs/2407.01392).
    - **Core Insight & Math**: Unifies next-token autoregressive prediction and full-sequence diffusion by assigning an independent continuous noise level $t_f \in [0, 1]$ to every frame $f$ in a sequence $x_{1:T}$. At inference, past context frames remain pinned at low noise $t_{\text{ctx}}$ while the newly generated frame(s) denoise from $t = 1 \to 0$, supporting variable-horizon rollout and causal stabilization.
33. **CausVid** — Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang (MIT / Adobe), *"From Slow Bidirectional to Fast Autoregressive Video Diffusion Models"*, CVPR 2025, [`arXiv:2412.07772`](https://arxiv.org/abs/2412.07772).
    - **Core Insight & Math**: Distills a slow bidirectional video diffusion teacher into a fast few-step causal autoregressive student with KV caching by matching frame-wise causal student scores against the bidirectional teacher score (and optional online DMD fake-score critic shift).
34. **Vid2World** — Siqiao Huang et al., *"Vid2World: Crafting Video Diffusion Models to Interactive World Models"*, 2025, [`arXiv:2505.14357`](https://arxiv.org/abs/2505.14357).
    - **Core Insight & Math**: Converts pretrained non-causal video diffusion models into action-conditioned interactive world models via causalization and **causal action guidance** matching the student's action-induced score shift $(s_{\text{student}} - s_{\text{student},\varnothing})$ to the scaled teacher action delta $\gamma_a (s_{\text{teacher}} - s_{\text{teacher},\varnothing})$.
35. **Self-Forcing** — Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman (Adobe / UT Austin), *"Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion"*, NeurIPS 2025, [`arXiv:2506.08009`](https://arxiv.org/abs/2506.08009).
    - **Core Insight & Math**: Eliminates train-test exposure bias in autoregressive video diffusion by rolling out causal chunks during training conditioned on the **student's own previously generated chunks** (rather than ground-truth teacher-forced frames), applying holistic DMD distribution matching and cross-chunk seam continuity regularization over the self-rolled trajectory.
36. **FramePack** — Lvmin Zhang, Shengqu Cai, Muyang Li, Gordon Wetzstein, Maneesh Agrawala (Stanford), *"Packing Input Frame Context in Next-Frame Prediction Models for Video Generation"*, 2025, [`arXiv:2504.12626`](https://arxiv.org/abs/2504.12626).
    - **Core Insight & Math**: Bounds transformer context length to $O(1)$ regardless of video duration by preserving anchor sink frames and the latest recent window at $1\times$ resolution while compressing progressively older middle history frames through geometric multi-stride pooling tiers ($s \in [2, 4, 8, \dots]$) so total active tokens never exceed a hard memory budget.

### 5.2 Implemented SynOP Objects

- **`FramePackConfig`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackConfig`)
  - **Fields & Invariants**: `num_sink_frames`, `recent_window_frames`, `compression_strides: Vec<usize>` (every entry `>= 2`), `max_total_context_tokens` (`> 0`), `tokens_per_frame` (`> 0`). `validate()` enforces overflow-checked satisfiability `max_total_context_tokens >= (num_sink_frames + recent_window_frames).max(1) * tokens_per_frame`; `tokens_at_level(level)` computes `tokens_per_frame.div_ceil(stride).max(1)` for `level >= 1`.
  - **Lifecycle**: L5 pure Serving configuration (`INV-5`).
- **`VideoFrameSlot` & `RollingVideoContextStats`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Fields**: `VideoFrameSlot` tracks `frame_idx`, Diffusion Forcing per-frame `noise_level_t` ($\ge 0$), `compression_level` (`0` = 1x uncompressed, `1..=L` = pooled tier), `token_count`, and pooled `features: Vec<f32>`. `RollingVideoContextStats` reports `total_frames_seen`, `active_frames_stored`, `active_context_tokens`, `compression_ratio`, and `mean_active_noise_t`.
  - **Lifecycle**: L5 Serving per-frame KV slot and context telemetry.
- **`FramePackContextCompressor`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackContextCompressor`)
  - **Methods & Mechanics**: `compress_frame` performs deterministic `f64`-accumulated average pooling across `[tokens_per_frame, feat_dim]` rows (or contiguous feature chunks) at stride `compression_strides[level - 1]`. `pack_middle_frames` allocates remaining middle token budget across finer-to-coarser pooling tiers from newest to oldest, then restores chronological ordering.
  - **Lifecycle**: L5 Serving hierarchical video KV compressor.
- **`RollingVideoKvCache`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::RollingVideoKvCache`)
  - **Methods & Invariants**: Maintains pinned `sink_history`, `non_sink_history`, and bounded chronological `active_slots`. `push_frame` enforces strictly increasing `frame_idx`, finite `noise_level_t >= 0`, and $O(1)$ rebuild work bounded by `max_total_context_tokens` even after $10{,}000+$ frames. `update_frame_noise` updates an existing frame's Diffusion Forcing noise level $t_f$ in place as it denoises. `rewind_to_frame(frame_idx)` atomically truncates history back to `frame_idx` for exact interactive world-model branching and rollback.
  - **Lifecycle**: L5 pure Serving runtime embedded by both `UniversalVideoGenEngine` (`RollingVideoStreamSession`) and `UniversalWorldModelEngine`.
- **`CausVidConfig`**, **`ActionGuidanceScores`**, **`CausVidStepOutput`**, **`causvid_world_distill_step`**, & **`CausVidWorldDistillTrainer`** (`struct`s + `fn`, `synop-framework` :: `synop_framework::distill::causvid`)
  - **Fields & Formulas**: `CausVidConfig` holds `score_matching_weight` (`1.0`), `dmd_weight` (`0.5`), `normalize_dmd` (`true`), `action_guidance_weight` (`0.25`), `action_guidance_scale` (`1.0`), and geometric `frame_weight_decay` (`1.0`, strictly `> 0`). `causvid_world_distill_step` computes per-frame normalized weights $w_f$, optional DMD shift $s_{\text{eff}} = s_{\text{teacher}} - \lambda_{\text{dmd}}(s_{\text{fake}} - s_{\text{teacher}}) / \text{norm}_f$, optional Vid2World action-guidance consistency loss $\frac{1}{D}\|(s_{\text{stud}} - s_{\text{stud},\varnothing}) - \gamma_a(s_{\text{teach}} - s_{\text{teach},\varnothing})\|_2^2$, and exact analytical gradients `d_student_score` and `d_student_uncond_score`. `CausVidWorldDistillTrainer::step_world_distill` tracks cumulative frames and running losses with callbacks.
  - **Lifecycle**: L6 Training (`distill::`) bidirectional-to-causal video and interactive world-model distiller.
- **`SelfForcingVideoItem`**, **`SelfForcingConfig`**, & **`SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::self_forcing`)
  - **Fields & Mechanics**: `SelfForcingVideoItem` supplies per-chunk `chunk_noises`, `chunk_diff_noises`, independent Diffusion Forcing `chunk_timesteps`, and shared `prompt_conditioning`. `SelfForcingConfig` adds `boundary_continuity_weight` (`0.1`) and optional `grad_horizon_chunks` (gradient truncation to trailing $H$ chunks for long horizons). `SelfForcingVideoTrainer::train_step` autoregressively rolls out chunk $k$ conditioned on the student's own prior generated chunk $k - 1$, updates the online Fake Score critic on self-rolled chunks, computes causal DMD score-matching gradients plus cross-chunk seam continuity gradients $\frac{2 w_b}{D}(c_k - c_{k-1})$, masks early chunks outside `grad_horizon_chunks`, updates `GeneratorBackend`, and triggers optional `WeightSyncPort`.
  - **Lifecycle**: L6 Training (`distill::`) causal autoregressive video distiller.

---

## 6. Multimodal Vision-Language Efficiency: InternVL3.5 & InternVideo2.5/3

### 6.1 Foundational Research Papers

37. **InternVL3.5** — Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui et al. (Shanghai AI Lab / OpenGVLab), *"InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency"*, 2025, [`arXiv:2508.18265`](https://arxiv.org/abs/2508.18265).
    - **Core Insight & Math**: Introduces three orthogonal efficiency and reasoning pillars:
      1. **Visual Resolution Router (ViR)**: Partitions 2D ViT patch grids into $s \times s$ spatial groups ($2 \times 2$ default), scores patch complexity via a learned linear gate combined with local spatial variance, preserves the top-$\rho$ (`high_res_ratio`) complex groups at full $1\times$ resolution ($s^2$ tokens), and merges smooth background groups to 1 mean-pooled token each.
      2. **Decoupled Vision-Language Deployment (DvD)**: Separates asynchronous ViT encoding from LLM prefill/decode queues using content-hash deduplication (`modality_hash`) and token-budget batch packing to avoid head-of-line stalls.
      3. **Cascade RL**: Sequences **Stage 1 Offline Preference Optimization** (DPO/MPO) into **Stage 2 Online Group-Relative RL** (GRPO) under a shared cumulative KL budget with calibrated KL-penalty handoff.
38. **InternVideo2.5** — Yi Wang, Xinhao Li, Ziang Yan, Yinan He, Jiashuo Yu et al. (Shanghai AI Lab / OpenGVLab), *"InternVideo2.5: Empowering Video MLLMs with Long and Rich Context Modeling"*, 2025, [`arXiv:2501.12386`](https://arxiv.org/abs/2501.12386).
    - **Core Insight & Math**: Introduces **Hierarchical Token Compression (HiCo)** for long-context video MLLMs, preserving periodic keyframes at fine spatial granularity (`keyframe_spatial_stride`) while pooling inter-keyframe segments across both temporal (`temporal_stride`) and spatial (`spatial_stride`) dimensions, tagging each tier with learned tier embeddings before RMSNorm residual projection.

### 6.2 Implemented SynOP Objects

- **`VisualRoutingOutput` & `VisualResolutionRouter`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **Fields & Invariants**: `d_model` (`> 0`), `merge_stride` (`>= 2`, default `2`), `high_res_ratio` (`in [0.0, 1.0]`), `variance_weight` (`>= 0.0`, default `1.0`), `router_gate: Linear(d_model -> 1)`. `forward_route` accepts dense F32 4D `[B, H, W, D]` patch grids (edge-replicating non-divisible borders), computes per-group `f64` mean and spatial variance, scores each group as `gate_logits[g] + variance_weight * group_vars[g]`, selects top-`k_high` groups deterministically (tie-breaking by group index), emits `[B, S_routed, D]` in spatial order, and reports `VisualRoutingOutput { tokens, group_high_res_flags, raw_token_count, routed_token_count, compression_ratio }`. Implements `Module`.
  - **Lifecycle**: L3 Training (trainable `router_gate`) and Serving (wired into `UniversalMllmEngine::encode_image_with_vir`).
- **`HiCoCompressionStats` & `HierarchicalVideoCompressor`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **Fields & Invariants**: `d_model`, `temporal_keyframe_stride`, `keyframe_spatial_stride` (default `1`), `temporal_stride`, `spatial_stride` (all `>= 1`), learnable `keyframe_tier_emb` & `context_tier_emb` (`[d_model]`), `out_norm: RmsNorm`, `out_proj: Linear`. `forward_compress` processes 5D `[B, T, H, W, D]` video grids chronologically across keyframe (`t % temporal_keyframe_stride == 0`) and context-bin segments, applies `f64` spatiotemporal mean pooling + tier embedding + residual `out_proj(out_norm(x))`, and returns `(DenseTensor [B, S_compressed, D], HiCoCompressionStats)`. Implements `Module`.
  - **Lifecycle**: L3 Training & Serving (wired into `UniversalMllmEngine::encode_video_with_hico`).
- **`VisionEncodeTicket`**, **`DvDTelemetry`**, & **`DecoupledVisionPrefillPipeline`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Fields & Invariants**: `VisionEncodeTicket` encapsulates `req_id`, `modality_hash`, `raw_patch_count` (`> 0`), `routed_token_count` (`> 0`), `resolution_compression_ratio`, and finite non-empty `embeddings`. `DecoupledVisionPrefillPipeline` maintains a bounded FIFO-evicting `vision_cache` (`DEFAULT_CACHE_CAPACITY = 1024`) keyed by `modality_hash` and an async `ready_queue`. `submit_cached_for_request` bypasses ViT execution entirely on cache hit; `submit_vision_encoded` deduplicates and caches unique encodes; `pop_ready_for_prefill(max_tokens_budget)` packs fitting tickets in FIFO order while deferring oversized head tickets to prevent head-of-line blocking; `telemetry()` returns `DvDTelemetry`.
  - **Lifecycle**: L5 pure Serving runtime (`INV-5`).
- **`CascadeRlStage`**, **`CascadeTransitionPolicy`**, **`CascadeRlConfig`**, **`CascadeKlHandoff`**, **`CascadeOfflineStepOutput`**, **`CascadeOnlineStepOutput`**, **`CascadeRlTelemetry`**, & **`CascadeRlOrchestrator`** (`enum`s + `struct`s, `synop-framework` :: `synop_framework::rl::trainers::llm::cascade_rl`)
  - **Fields & Invariants**: `CascadeRlStage::{OfflinePreference, OnlineGrpo}` and `CascadeTransitionPolicy::{Either, Both}`. `CascadeRlConfig` enforces `dpo_beta > 0`, `min_offline_steps >= 1`, `total_kl_budget > 0` (`1.0`), `offline_kl_budget_fraction in (0, 1)` (`0.4`), `0 <= online_kl_beta_initial <= online_kl_beta_max` (`0.04..0.5`), `clip_low in (0, 1)` (`0.2`), `clip_high > 0` (`0.28`), `kl_estimator: KlEstimator` (`K3`), and `use_dr_grpo`. `step_offline_preference` calls `alignment::losses::dpo_loss`, tracks Stage 1 KL expenditure, and upon meeting step, margin, or offline KL cap criteria emits a `CascadeKlHandoff` receipt calibrating `initial_online_kl_beta`. `step_online_grpo` runs `rl::losses::grpo_loss_masked` with adaptive KL beta tightening when remaining budget drops below 50% of allocated online budget.
  - **Lifecycle**: L6 Training (`rl::`) multi-stage preference-to-RL orchestrator cleanly bridging `alignment::` and `rl::`.
- **`MllmArchFamily`**, **`VisionTowerKind`**, **`MmProjectorKind`**, **`AudioTowerKind`**, **`MllmCatalogEntry`**, **`MllmConfig`**, **`VisionTower`**, **`MmProjector`**, **`AudioTower`**, **`VirEncodedVisionOutput`**, **`HiCoEncodedVideoOutput`**, **`DvdSubmissionReceipt`**, **`DvdPrefillResult`**, & **`UniversalMllmEngine`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::mllm`, with `compute_image_modality_hash`, `merge_multimodal_embeddings`, `build_multimodal_radix_key`)
  - **Architecture Coverage**: Serves 20 HuggingFace MLLM architectures across `DynamicRotaryVlm` (`qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `qwen3_5`, `pixtral`, `kimi_vl`), `SigLipVlm` (`paligemma`, `gemma3_mm`, `idefics3`, `smolvlm`, `llava_next`, `minicpm_v`), `ClipVlm` (`llava`, `internvl`, `internvl3_5`, `internvideo3`, `molmo`), and `OmniMultimodal` (`phi4_multimodal`, `qwen2_5_omni`, `qwen3_omni`). Auto-initializes L3 `VisualResolutionRouter` and `HierarchicalVideoCompressor` for `internvl3_5` / `internvideo3` and wires RFC 7693 BLAKE2b-256 `ModalityHash` digests into L5 `DecoupledVisionPrefillPipeline` (`submit_image_dvd`, `submit_video_dvd`, `run_dvd_prefill_batch`) and prefix-cached `RadixEdgeKey` merging on top of `UniversalLlmEngine`.
  - **Lifecycle**: External `SynOP-Serve` pure inference engine.

---

## 7. Interactive World Models & Representation-Space Dynamics

### 7.1 Foundational Research Papers

39. **V-JEPA 2 / V-JEPA 2-AC** — Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes et al. (Meta FAIR), *"V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"*, 2025, [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985).
    - **Core Insight & Math**: Pretrains a Joint-Embedding Predictive Architecture on large-scale video in representation space (avoiding pixel-space reconstruction) and post-trains an action-conditioned 3D-RoPE spatiotemporal predictor (**V-JEPA 2-AC**) predicting future latent states $\hat{z}_{t+1:t+H} = P_\phi(z_t, a_{t:t+H-1})$. Enables zero-shot goal-conditioned Model Predictive Control (MPC) by scoring candidate open-loop action sequences via terminal latent L1 energy:
      $$E(a_{0:H-1}) = \frac{1}{N}\big\|\hat{z}_{t+H}(a_{0:H-1}) - z_{\text{goal}}\big\|_1.$$
40. **DreamerV3** — Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap (Google DeepMind / University of Toronto), *"Mastering Diverse Domains through World Models"*, Nature 2025, [`arXiv:2301.04104`](https://arxiv.org/abs/2301.04104).
    - **Core Insight & Math**: Learns a Recurrent State-Space Model (RSSM) with deterministic recurrent state, unimix categorical stochastic latents (1% uniform mixture floor preventing zero-probability collapse), free-bits balanced KL dynamics loss $\max(b_{\text{free}}, \operatorname{KL}(q \| p))$, and symlog reward/value predictors. Trains actor-critic purely in latent imagination over horizon $H$ using $\lambda$-returns:
      $$R_t^\lambda = r_t + \gamma c_t \Big((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big).$$
41. **Cosmos World Foundation Model** — Niket Agarwal, Arslan Ali et al. (NVIDIA), *"Cosmos World Foundation Model Platform for Physical AI"*, 2025, [`arXiv:2501.03575`](https://arxiv.org/abs/2501.03575).
    - **Core Insight & Math**: Combines causal 3D visual tokenizers with Diffusion-Forcing / Rectified-Flow spatio-temporal DiTs conditioned on ego/robot actions and prompts for physical-AI future world simulation.
42. **DIAMOND** — Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos Storkey, Tim Pearce, François Fleuret (University of Geneva / Edinburgh / Microsoft), *"Diffusion for World Modeling: Visual Details Matter in Atari"*, NeurIPS 2024, [`arXiv:2405.12399`](https://arxiv.org/abs/2405.12399).
    - **Core Insight & Math**: Demonstrates that continuous diffusion world models conditioned on past observations and actions preserve fine-grained visual details crucial for long-horizon interactive gameplay and RL policy training.
43. **Genie** — Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi et al. (Google DeepMind), *"Genie: Generative Interactive Environments"*, ICML 2024, [`arXiv:2402.15391`](https://arxiv.org/abs/2402.15391).
    - **Core Insight & Math**: Pairs a spatial-temporal discrete video tokenizer (VQ/FSQ), an unsupervised Latent Action Model (LAM) quantizing frame-to-frame transitions into discrete latent actions, and an autoregressive dynamics transformer generating interactive playable rollouts.
44. **IRIS** — Vincent Micheli, Eloi Alonso, François Fleuret (University of Geneva), *"Transformers are Sample-Efficient World Models"*, ICLR 2023, [`arXiv:2209.00588`](https://arxiv.org/abs/2209.00588).
    - **Core Insight & Math**: Models interactive environments as autoregressive discrete token sequences by encoding each frame with a VQ-VAE and predicting subsequent frame tokens, rewards, and episode terminations via a causal Transformer.

### 7.2 Implemented SynOP Objects

- **`ActionConditionedDynamicsConfig` & `ActionConditionedDynamics`** (`struct`s, `synop-nn` :: `synop_nn::world_physical`)
  - **Fields & Invariants**: `d_latent`, `d_action`, `d_cond`, `n_heads`, `d_ff` (all `> 0`), `with_reward_head: bool`, `norm_eps`. Encodes continuous actions (`[B, d_action]` or horizon-pooled `[B, H, d_action]`) through `action_in -> SiLU -> action_out`, fuses optional `extra_cond`/`timestep`, modulates 3D `[B, S, d_latent]` latent tokens through an AdaLN-Zero `ConditionedDiTBlock`, and optionally predicts scalar reward via mean-pooled `reward_head`. Implements `Module`, `PortModule` (`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, optional `PORT_REWARD`), and `ParamOverlay`.
  - **Lifecycle**: L3 Training & Serving model-agnostic latent world transition block.
- **`ActionHeadMode`**, **`ActionSafetyConfig`**, & **`ContinuousActionHead`** (`enum`, `struct`, `struct`, `synop-nn` :: `synop_nn::world_physical`)
  - **Fields & Invariants**: `ActionHeadMode::{DirectRegression, FlowVelocity}`. `ActionSafetyConfig` enforces `GATE-07` FP32/FP64 precision (rejecting FP16/BF16/INT8 actuator outputs), `enforce_finite` (`NaN`/`Inf` rejection), optional per-DoF `max_delta_per_step` slew-rate clamping relative to `prev_proprio` (`PORT_PROPRIO`) and across horizon steps $h = 0 \dots H - 1$, and hard `[min_bounds, max_bounds]` workspace clamping via `enforce_on_chunk`. `ContinuousActionHead::denoise_action_chunk` runs deterministic L0 `Philox4x32` Rectified Flow / Diffusion integration via `NoiseFlowScheduler` before final safety clamping. Implements `Module` and `PortModule`.
  - **Lifecycle**: L3 Training & Serving continuous control head bridging world models and VLA policies.
- **`Vjepa3dPredictorBlock`** (`struct`, `synop-vision` :: `synop_vision::multimodal_routers::Vjepa3dPredictorBlock`)
  - **Fields & Invariants**: `d_model`, `action_dim`, `num_heads`, `d_ff` (`d_model % num_heads == 0`, even `head_dim` for 3D-RoPE), `rope_theta` (`10_000.0`, `> 0`), `causal: bool` (`true`), `action_proj -> SiLU -> action_gate` broadcast conditioning, Pre-RMSNorm + Q/K/V/O + L1 `partial_mrope` 3D $(T, H, W)$ RoPE + `sdpa` + SwiGLU FFN. Exposes `forward_predict`, `forward_predict_at_step`, `forward_predict_with_overlay`, multi-step autoregressive `rollout_latent_plan` (`[B, H_plan, action_dim] -> Vec<DenseTensor>`), and `mpc_goal_l1_energy` computing exact mean L1 latent distance to `goal_latent`. Implements `Module` and `PortModule`.
  - **Lifecycle**: L3 Training & Serving representation-space predictor embedded in `UniversalWorldModelEngine`.
- **`DreamerConfig` & `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::world::dreamer`)
  - **Fields & Mechanics**: `DreamerConfig` configures `train: TrainConfig`, `world_model_lr` (`3e-4`), `batch_size` (`16`), `learning_starts` (`16`), `imagination_horizon` (`8`), `gamma` (`0.99`), `lambda` (`0.95`). `DreamerTrainer::train_step` (1) collects real `Env` transitions into `ReplayBuffer`; (2) updates world model dynamics/reconstruction/reward/continue heads once `replay.len() >= learning_starts.max(batch_size)`; (3) imagines latent trajectories via `world.imagine_rollouts`; (4) computes `dreamer_lambda_returns` and advantages `r - v`; and (5) updates actor-critic purely in imagination while logging `dreamer/{total_loss,world_model_loss,dynamics_kl,actor_loss,critic_loss,real_step_reward,env_steps}`.
  - **Lifecycle**: L6 Training (`rl::`) model-based world-model RL trainer.
- **`dreamer_lambda_returns` & `world_dynamics_kl_loss`** (`fn`s, `synop-framework` :: `synop_framework::rl::losses::multimodal_world`)
  - **Formulas & Invariants**: `dreamer_lambda_returns` performs backward recursion $R_t^\lambda = r_t + \gamma \cdot \operatorname{clamp}(c_t, 0, 1)\cdot ((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda)$ in `f64` with full finiteness validation. `world_dynamics_kl_loss` evaluates free-bits lower-bounded categorical KL $\max(\text{free\_bits}, \sum_i e^{\ell_{\text{post},i}}(\ell_{\text{post},i} - \ell_{\text{prior},i}))$.
  - **Lifecycle**: L6 Training loss/return primitives for DreamerV3/Dyna world models.
- **`WorldModelArchFamily`**, **`WorldModelCatalogEntry`**, **`WorldModelConfig`**, & **`UniversalWorldModelEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::world_model`, with `supported_world_models`, `lookup_world_model_entry`)
  - **Architecture Coverage**: Serves 11 World Action Model architectures across 3 `WorldModelArchFamily` variants:
    1. `DiffusionForcingWorld` (`cosmos_world`, `diamond`, `oasis`, `gaia`, `framepack`, `causvid`, `self_forcing`) over `ComposableKvCache` + optional L5 `RollingVideoKvCache`.
    2. `AutoregressiveTokenWorld` (`genie2`, `iris`) combining L1 `fsq_quantize` / `rvq_quantize` codebooks with exact `fork_sequence` tree branching.
    3. `LatentDynamicsPredictor` (`vjepa2_ac`, `dreamerv3`) backed by $O(1)$ `RecurrentStatePool` (`causal_conv1d_silu` + `gated_deltanet_recurrence`) and optional L3 `Vjepa3dPredictorBlock`.
  - **Runtime Capabilities**: Enforces L4 `ActionSafetyBounds` on every `step_world`; tracks per-session `WorldLatentSlot`; supports $O(1)$/D2D Copy-on-Write `fork_world_session`, `snapshot_world_session`, `restore_world_session`, `rewind_world_rolling_kv`, `vjepa3d_zero_shot_goal_mpc`, and zero-leak tree/MPC planners (`plan_best_action_sequence`, `plan_best_flat_action_chunks`, `plan_cem_action_sequence`).
  - **Lifecycle**: External `SynOP-Serve` interactive simulation and planning engine.

---

## 8. Vision Backbones, Spatial Ops, Augmentation & 3D Neural Rendering

### 8.1 Foundational Research Papers

45. **ResNet** — Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research), *"Deep Residual Learning for Image Recognition"*, CVPR 2016, [`arXiv:1512.03385`](https://arxiv.org/abs/1512.03385).
    - **Core Insight & Math**: Reformulates deep layers as learning residual mappings $\mathcal{F}(x) = \mathcal{H}(x) - x$ with identity skip connections $y = x + \mathcal{F}(x)$, eliminating optimization degradation across arbitrarily deep stacks.
46. **ViT** — Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai et al. (Google Research), *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021, [`arXiv:2010.11929`](https://arxiv.org/abs/2010.11929).
    - **Core Insight & Math**: Splits images $[N, C, H, W]$ into non-overlapping $P \times P$ patches via strided convolution into $[N, (H/P)(W/P), D]$ token sequences processed by Pre-Norm Multi-Head Self-Attention and GELU MLPs.
47. **CaiT / LayerScale** — Hugo Touvron, Matthieu Cord, Alexandre Sablayrolles, Gabriel Synnaeve, Hervé Jégou (Meta FAIR / Sorbonne), *"Going deeper with Image Transformers"*, ICCV 2021, [`arXiv:2103.17239`](https://arxiv.org/abs/2103.17239).
    - **Core Insight & Math**: Stabilizes deep Vision Transformers and ConvNets by multiplying each residual branch output by a learnable per-channel diagonal vector $\gamma \in \mathbb{R}^C$ initialized to a small constant (e.g., $10^{-6}$).
48. **Swin Transformer** — Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo (Microsoft Research Asia), *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*, ICCV 2021, [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030).
    - **Core Insight & Math**: Restricts self-attention to local $M \times M$ non-overlapping windows (`W-MSA`) with learnable 2D relative position bias table $B \in \mathbb{R}^{(2M-1)^2 \times H}$ and alternates with cyclic-shifted windows (`SW-MSA`) to achieve cross-window interaction at linear complexity in image pixels.
49. **ConvNeXt** — Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining Xie (FAIR / UC Berkeley), *"A ConvNet for the 2020s"*, CVPR 2022, [`arXiv:2201.03545`](https://arxiv.org/abs/2201.03545).
    - **Core Insight & Math**: Modernizes residual ConvNets with large-kernel ($7 \times 7$) depthwise convolution, channel-last `LayerNorm`, $4\times$ inverted-bottleneck pointwise `Linear -> GELU -> Linear`, and `LayerScale` residual gating.
50. **Deformable DETR** — Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai (SenseTime / USTC / CUHK), *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*, ICLR 2021, [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159).
    - **Core Insight & Math**: Replaces quadratic dense attention with **Multi-Scale Deformable Attention (`MSDeformAttn`)**, attending only to $P$ learned sampling offsets around reference point $p_q$ across $L$ multi-scale feature maps using bilinear grid interpolation:
      $$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}_{l=1}^L) = \sum_{m=1}^{M} W_m \left[\sum_{l=1}^{L}\sum_{k=1}^{P} A_{mlqk} \cdot W'_m x^l\!\big(\phi_l(\hat{p}_q) + \Delta p_{mlqk}\big)\right].$$
51. **FPN** — Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, Serge Belongie (FAIR / Cornell), *"Feature Pyramid Networks for Object Detection"*, CVPR 2017, [`arXiv:1612.03144`](https://arxiv.org/abs/1612.03144).
    - **Core Insight & Math**: Builds a semantically strong multi-scale pyramid $\{P_2, P_3, \dots\}$ via $1 \times 1$ lateral channel projections, top-down $2\times$ bilinear upsampling addition, and $3 \times 3$ anti-aliasing smoothing convolutions.
52. **SENet** — Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu (Momenta / Oxford), *"Squeeze-and-Excitation Networks"*, CVPR 2018, [`arXiv:1709.01507`](https://arxiv.org/abs/1709.01507).
    - **Core Insight & Math**: Recalibrates channel responses via spatial global average pooling (`squeeze`) followed by bottleneck gating $\sigma(W_2\,\text{act}(W_1\,\operatorname{GAP}(x)))$ (`excitation`).
53. **EfficientNet** — Mingxing Tan, Quoc V. Le (Google Brain), *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"*, ICML 2019, [`arXiv:1905.11946`](https://arxiv.org/abs/1905.11946).
    - **Core Insight & Math**: Stacks Mobile Inverted Bottleneck (`MBConv`) blocks (`1x1 expand -> depthwise conv -> Squeeze-and-Excitation -> 1x1 project` with conditional residual skip when `stride == 1 && C_in == C_out`).
54. **Spatial Transformer Networks / Mask R-CNN / GIoU** — Max Jaderberg, Karen Simonyan, Andrew Zisserman, Koray Kavukcuoglu (DeepMind), *"Spatial Transformer Networks"*, NeurIPS 2015, [`arXiv:1506.02025`](https://arxiv.org/abs/1506.02025); Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick (FAIR), *"Mask R-CNN"*, ICCV 2017, [`arXiv:1703.06870`](https://arxiv.org/abs/1703.06870) (`RoIAlign`); Hamid Rezatofighi, Nathan Tsoi, JunYoung Gwak, Amir Sadeghian, Ian Reid, Silvio Savarese, *"Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression"*, CVPR 2019, [`arXiv:1902.09630`](https://arxiv.org/abs/1902.09630).
    - **Core Insight & Math**: Establish differentiable bilinear spatial sampling (`grid_sample_2d`), quantization-free bilinear RoI pooling (`roi_align_2d`), and non-overlapping bounding-box gradient preservation $\mathcal{L}_{\text{GIoU}} = 1 - \left(\text{IoU} - \frac{|C \setminus (A \cup B)|}{|C|}\right)$.
55. **Mixup / CutMix / Random Erasing** — Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz (FAIR), *"mixup: Beyond Empirical Risk Minimization"*, ICLR 2018, [`arXiv:1710.09412`](https://arxiv.org/abs/1710.09412); Sangdoo Yun, Dongyoon Han, Seong Joon Oh, Sanghyuk Chun, Junsuk Choe, Youngjoon Yoo (Clova AI), *"CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features"*, ICCV 2019, [`arXiv:1905.04899`](https://arxiv.org/abs/1905.04899); Zhun Zhong, Liang Zheng, Guoliang Kang, Shaozi Li, Yi Yang, *"Random Erasing Data Augmentation"*, AAAI 2020, [`arXiv:1708.04896`](https://arxiv.org/abs/1708.04896).
    - **Core Insight & Math**: Regularize vision classifiers through convex image-label interpolation ($\tilde{x} = \lambda x_i + (1 - \lambda) x_j$), rectangular spatial patch replacement with area-proportional label mixing, and random occlusion masking.
56. **3D Gaussian Splatting (3DGS)** — Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis (Inria / MPII), *"3D Gaussian Splatting for Real-Time Radiance Field Rendering"*, SIGGRAPH 2023 (ACM TOG), [`arXiv:2308.04079`](https://arxiv.org/abs/2308.04079).
    - **Core Insight & Math**: Represents scenes as anisotropic 3D Gaussians $(\mu_i, \Sigma_i = R_i S_i S_i^\top R_i^\top, c_i, \alpha_i)$, projects covariances to 2D via EWA splatting $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$, depth-sorts splats front-to-back, composites $C = \sum_i c_i \alpha'_i \prod_{j < i}(1 - \alpha'_j)$, and adapts scene topology via gradient-based cloning and low-opacity pruning.
57. **NeRF** — Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng (UC Berkeley / Google / UCSD), *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"*, ECCV 2020, [`arXiv:2003.08934`](https://arxiv.org/abs/2003.08934).
    - **Core Insight & Math**: Maps continuous 3D coordinates to volume density $\sigma \ge 0$ and color $c \in [0, 1]^3$, rendering camera rays via discrete emission-absorption volumetric quadrature:
      $$T_i = \exp\!\left(-\sum_{j < i} \sigma_j \delta_j\right), \qquad \alpha_i = 1 - \exp(-\sigma_i \delta_i), \qquad \hat{C} = \sum_i T_i \alpha_i c_i + T_{\text{end}} c_{\text{bg}}.$$
58. **Instant-NGP** — Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller (NVIDIA), *"Instant Neural Graphics Primitives with a Multiresolution Hash Encoding"*, SIGGRAPH 2022 (ACM TOG), [`arXiv:2201.05989`](https://arxiv.org/abs/2201.05989).
    - **Core Insight & Math**: Replaces deep positional-encoding MLPs with an $L$-level multiresolution spatial hash table (`[L, T, F]`) using XOR prime hashing $h(x, y, z) = (x \oplus y\pi_2 \oplus z\pi_3) \bmod T$ and trilinear interpolation across geometrically growing grid resolutions $N_l = \lfloor N_{\min} b^l \rfloor$, feeding a compact 2-layer density/RGB MLP.
59. **PointNet & PointNet++** — Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas (Stanford), *"PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation"*, CVPR 2017, [`arXiv:1612.00593`](https://arxiv.org/abs/1612.00593); Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas, *"PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space"*, NeurIPS 2017, [`arXiv:1706.02413`](https://arxiv.org/abs/1706.02413).
    - **Core Insight & Math**: Achieves permutation-invariant point-set learning via shared point MLPs + symmetric max-pooling (`PointNet`), extended hierarchically (`PointNet++`) via Set Abstraction layers combining **Farthest Point Sampling (FPS)**, metric **Ball Query** local grouping, relative-coordinate encoding $[p_j - p_c \| f_j]$, shared MLP, and per-centroid max-pooling.

### 8.2 Implemented SynOP Objects

- **`ResidualBlock`** (`struct`, `synop-nn` :: `synop_nn::module::ResidualBlock`)
  - **Fields & Mechanics**: Wraps any boxed `Box<dyn UnaryModule>` (`inner`) and computes `x + inner(x)` across `forward_train` (autodiff `Tape::add`), `forward_infer`, and `forward_infer_with_overlay` with full `Module` parameter and Riemannian domain forwarding.
  - **Lifecycle**: L3 Training & Serving general ResNet skip wrapper.
- **`PatchEmbed2d` & `VitVisionBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::transformer`)
  - **Fields & Mechanics**: `PatchEmbed2d` runs strided `Conv2d(k=P, s=P)` + device-resident `permute_nd(&[0, 2, 3, 1])` into `[N, (H/P)(W/P), embed_dim]`. `VitVisionBlock` implements Pre-LayerNorm ViT / DINOv2 / EVA-02 attention (`sdpa`, `LayerScale2d` `ls1`/`ls2`, GELU MLP) with `Module`, `PortModule`, and live `ParamOverlay` (`forward_tokens_with_overlay`).
  - **Lifecycle**: L3 Training & Serving Vision Transformer primitives.
- **`LayerScale2d`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::LayerScale2d`)
  - **Fields & Mechanics**: Learnable `[channels]` `gamma` initialized to `init_value` (e.g., `1e-6`), supporting both NCHW (`forward_nchw`) and token-last (`forward_last_dim`) broadcast scaling. Implements `Module`.
  - **Lifecycle**: L3 Training & Serving residual stabilization primitive for ViT and ConvNeXt.
- **`SwinTransformerBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::transformer::SwinTransformerBlock`)
  - **Fields & Invariants**: `dim % num_heads == 0`, `window_size`, `shift_size`, `norm1`/`norm2`, `qkv`, `proj`, learnable `rel_pos_bias_table: [(2*Ws - 1)^2, num_heads]`, and GELU MLP (`fc1`, `fc2`). `forward_nhwc` runs 100% device-resident `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, `index_select` relative-bias attention, `window_reverse_2d_tensor`, and inverse cyclic shift. Implements `Module` and `PortModule`.
  - **Lifecycle**: L3 Training & Serving hierarchical windowed Vision Transformer block.
- **`SwinWindowAttention`**, **`AxialAttentionConfig`**, & **`AxialAttention`** (`struct`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **Fields & Mechanics**: `SwinWindowAttention` composes `UniversalAttention` (`PositionEncodingKind::RelativeBias2D`) with L1 `cyclic_shift_2d_tensor` and `window_partition_2d_tensor` / `window_reverse_2d_tensor`. `AxialAttention` decomposes 2D `[B, H, W, C]` attention into $O(HW(H + W))$ (`forward_2d`) and 3D `[B, T, H, W, C]` attention into $O(THW(T + H + W))$ (`forward_3d`, optional `causal_time`) via device-resident `permute_nd` over `UniversalAttention` instances.
  - **Lifecycle**: L3 Training & Serving spatial/spatiotemporal attention modules.
- **`ConvNeXtBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::ConvNeXtBlock`)
  - **Fields & Mechanics**: Depthwise `Conv2d` (`groups = channels`, e.g., $7 \times 7$), channel-last `LayerNorm`, inverted-bottleneck `pwconv1 -> GELU -> pwconv2`, and `LayerScale2d` residual addition via device-resident `permute_nd`. Supports both 4D NCHW (`forward_nchw_with_overlay`) and reshaped 2D token grids via `PortModule` with `ParamOverlay`.
  - **Lifecycle**: L3 Training & Serving ConvNeXt backbone block.
- **`MSDeformAttnConfig`**, **`MultiScaleDeformableAttention`**, **`ms_deform_attn_core_f32`**, & **`ms_deform_attn_core_bwd_f32`** (`struct`s + `fn`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **Fields & Invariants**: `d_model % n_heads == 0`, `n_levels`, `n_points > 0`; learnable `value_proj`, `sampling_offsets` (`d_model -> H*L*P*2`), `attention_weights` (`d_model -> H*L*P`, softmax-normalized over `L*P`), and `output_proj`. `ms_deform_attn_core_f32` performs zero-padded bilinear sampling (`align_corners = false`: `ix = loc_x * W - 0.5`), and `ms_deform_attn_core_bwd_f32` provides exact analytical gradients `(d_value, d_sampling_locations, d_attention_weights)`.
  - **Lifecycle**: L3 Training (analytical forward/backward) & Serving multi-scale deformable attention.
- **`FeaturePyramidNetwork`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::FeaturePyramidNetwork`)
  - **Fields & Mechanics**: `lateral_convs` ($1 \times 1$) and `output_convs` ($3 \times 3$) per pyramid level; `forward_pyramid_with_overlay` fuses coarse-to-fine via L1 `interpolate_2d(Bilinear, false)` + `add`. Implements `Module` and `PortModule` (`c2, c3, ... -> p2, p3, ...`).
  - **Lifecycle**: L3 Training & Serving multi-scale detection/segmentation neck.
- **`SqueezeExcite2d` & `MbConvBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::conv`)
  - **Fields & Mechanics**: `SqueezeExcite2d` computes `mean_dim` GAP -> `fc_reduce -> SiLU -> fc_expand -> Sigmoid` channel gating. `MbConvBlock` executes `conv_expand (1x1) -> SiLU -> conv_dw (groups=mid) -> SiLU -> SqueezeExcite2d -> conv_project (1x1)` with residual skip when `stride == 1 && in_channels == out_channels`, supporting `Module`, `PortModule`, and `ParamOverlay`.
  - **Lifecycle**: L3 Training & Serving EfficientNet / MobileNetV3 blocks.
- **Spatial Vision Ops** (`fn`s + `enum`, `synop-vision::ops` re-exporting `synop_compute::domains::vision` & `synop_compute::vision_ext_ops`):
  - `roi_align_2d`: Exact Mask R-CNN bilinear `RoIAlign` (`aligned` half-pixel shift, CPU parallel + CUDA NVRTC `synop_roi_align_2d_f32`).
  - `grid_sample_2d` & `GridPaddingMode`: Differentiable spatial transformer bilinear sampling with configurable border padding.
  - `box_iou_matrix` / `box_iou_matrix_tensor`, `nms_2d`, `giou_loss_boxes`: Detection pairwise IoU, greedy non-maximum suppression, and Generalized IoU regression loss.
  - `window_partition_2d` / `window_partition_2d_tensor`, `window_reverse_2d` / `window_reverse_2d_tensor`, `cyclic_shift_2d` / `cyclic_shift_2d_tensor`: Swin windowed partitioning and 2D cyclic roll kernels.
  - `interpolate_2d` / `interpolate_2d_bwd` & `pad_2d` / `pad_2d_bwd`: Pluggable `NativeCpu` / `NativeCuda` / `HostBridged` 2D spatial resampling and padding with analytical backward passes.
  - **Lifecycle**: L1 compute kernels shared by Training and Serving vision models.
- **`PadMode`**, **`VisionTransformOp`**, **`VisionPipeline`**, & **`VisionTransforms`** (`enum`s + `struct`s, `synop-vision` :: `synop_vision::transforms`)
  - **Variants & Methods**: Composable `torchvision.transforms.v2` / `timm` augmentation pipeline with deterministic Philox sub-seeds (`PhiloxKey::from_seed_domain(_, RngDomain::DROPOUT)`). Exposes `horizontal_flip_nchw`, `vertical_flip_nchw`, `random_horizontal_flip_nchw`, `random_vertical_flip_nchw`, `pad_nchw` (`PadMode::{Constant, Reflect, Edge}`, zero-copy fast path via L1 `pad_2d`), `center_crop_nchw`, `random_crop_nchw`, `random_resized_crop_nchw` (bilinear), `color_jitter_nchw` (BT.601 luma contrast + exact RGB $\leftrightarrow$ HSV hue shift), `random_erasing_nchw`, `normalize_image_nchw`, and `mixup_cutmix_batch` (returning `(mixed_images, mixed_soft_labels, effective_lambda)`).
  - **Lifecycle**: Training data augmentation and Serving preprocessing.
- **`CameraIntrinsics`**, **`ProjectedSplatSet`**, **`gaussian_3d_project_splats`**, **`gaussian_splat_rasterize_fwd`**, **`gaussian_splat_rasterize_bwd` / `gaussian_splat_rasterize_bwd_tensor`**, & **`GaussianSplat3dScene`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, gs3d}`, kernels in `synop_compute::domains::rendering`)
  - **Fields & Invariants**: `GaussianSplat3dScene` stores learnable `means3d: [N, 3]`, `log_scales: [N, 3]`, `quats_wxyz: [N, 4]`, `sh_dc: [N, 3]`, and `opacity_logits: [N]`. `gaussian_3d_project_splats` computes EWA perspective projection $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$, SH-0 color `sh_dc * 0.2820948 + 0.5`, and IEEE-754 total-order front-to-back depth sort (`f32::total_cmp`, culling `tz <= 0.1` or `det <= 1e-8`; fallible strict variant `try_gaussian_3d_project_splats` rejects `NaN`/`Inf`). `render_camera` invokes `gaussian_splat_rasterize_fwd`, `backward_raster` exposes analytical gradients `(d_means2d, d_conics, d_colors, d_opacities)`, and `densify_and_prune` clones splats exceeding `grad_threshold` (shrinking `log_scales` by `-0.2`) while pruning splats with $\sigma(\text{opacity}) < \text{min\_opacity}$. Implements `Module` and `PortModule` with `ParamOverlay`.
  - **Lifecycle**: L1 kernels + L3 differentiable 3D scene optimization (Training) and real-time view rendering (Serving).
- **`HashGridConfig`**, **`hash_grid_encode_fwd`**, **`hash_grid_encode_bwd`**, **`nerf_volume_render_fwd` / `nerf_volume_render_fwd_tensor`**, **`nerf_volume_render_bwd` / `nerf_volume_render_bwd_tensor`**, & **`InstantNgpNerfModel`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, nerf}`, kernels in `synop_compute::domains::rendering`)
  - **Fields & Invariants**: `HashGridConfig` specifies `num_levels` (`8`), `table_size` (`4096`), `feat_dim` (`2`), `base_resolution` (`8`), `per_level_scale` (`1.5`), with `level_resolutions()` computing $\lfloor N_0 s^l \rfloor$. `hash_grid_encode_fwd` and `hash_grid_encode_bwd` run on CUDA NVRTC (`atomicAdd` scatter-add) or lock-free per-level CPU threads using prime XOR hashing (`2_654_435_761`, `805_459_861`). `InstantNgpNerfModel` couples `hash_table: [L, T, F]` with `mlp_fc1 -> ReLU -> mlp_out` emitting `softplus` density $\sigma$ and `sigmoid` RGB (`query_points_with_overlay`), volumetric ray quadrature (`render_rays`), and analytical backward hooks (`backward_hash_grid`, `backward_volume_render`). Implements `Module` and `PortModule`.
  - **Lifecycle**: L1 kernels + L3 differentiable NeRF Training and novel-view Serving.
- **`PointNet2SetAbstraction`** (`struct`, `synop-3d` :: `synop_3d::pointnet::PointNet2SetAbstraction`) & **`ball_query_gpu` / `scatter_sum_gpu`** (`fn`s, `synop-3d::ops`)
  - **Fields & Mechanics**: `num_centroids`, `radius`, `max_samples`, `coord_dim`, `in_feat_dim`, `out_dim`, `mlp_1: Linear(coord_dim + in_feat_dim -> hidden_dim)`, `mlp_2: Linear(hidden_dim -> out_dim)`. `forward_infer` runs deterministic `synop_tensor::farthest_point_sampling`, `synop_tensor::ball_query` grouping (defaulting empty slots to the centroid), relative coordinate subtraction `p_j - p_c`, `mlp_1 -> ReLU -> mlp_2`, and symmetric per-centroid max-pooling returning `(centroid_coords, pooled_features, centroid_indices)`. Implements `Module`.
  - **Lifecycle**: L3 Training & Serving 3D point-cloud encoder layer.

---

## Master Paper-to-Object Cross-Reference Matrix

| Domain | Verified Papers (arXiv ID) | Primary SynOP Crate & Module Paths | Key Verified Objects |
| :--- | :--- | :--- | :--- |
| **1. Flow & Diffusion Solvers** | DDPM (`2006.11239`), iDDPM (`2102.09672`), DDIM (`2010.02502`), CFG (`2207.12598`), EDM (`2206.00364`), DPM-Solver (`2206.00927`), DPM-Solver++ (`2211.01095`), Input Perturb (`2301.11706`), Flow Matching (`2210.02747`), Rectified Flow (`2209.03003`) | `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `NoiseFlowScheduler`, `NoiseScheduleKind`, `PredictionType`, `VarianceType`, `NoiseInjectionConfig`, `FlowChurnConfig`, `DiffusionStepOptions`, `integrate_schedule_curve`, `SinusoidalTimestepEmbed`, `cfg_combine`, `multi_cfg_combine`, `TransportFormulation`, `FlowMapConditioner`, `ImageGenSchedulerKind`, `shift_flow_timestep` |
| **2. Distillation & Step Caching** | MeanFlow (`2505.13447`), Shortcut (`2410.12557`), SCFM (`2510.17858`), sCM (`2410.11081`), DMD (`2311.18828`), DMD2 (`2405.14867`), TeaCache (`2411.19108`), TaylorSeer (`2503.06923`) | `synop_framework::distill::{mean_flow, shortcut_scfm, scm, dmd, losses}`, `synop_nn::looped_diffusion_mobius`, `synop_serve::exec::multimodal_runtime` | `MeanFlowTrainer`, `mean_flow_step`, `ShortcutScfmTrainer`, `shortcut_scfm_step`, `ScmTrainer`, `scm_consistency_loss`, `DmdTrainer`, `dmd_score_matching_grad`, `dmd2_gan_critic_loss`, `FeatureCacheForecaster`, `TaylorSeerForecaster`, `DiffusionCachePolicy`, `DiffusionStepCacheRuntime` |
| **3. Reward, Alignment & Flow RL** | ReFL (`2304.05977`), DRaFT (`2309.17400`), Diffusion-DPO (`2311.12908`), DDPO (`2305.13301`), Flow-GRPO (`2505.05470`), DanceGRPO (`2505.07818`), GRPO-Guard (`2510.22319`) | `synop_framework::{distill::refl, alignment::diffusion_dpo, rl::trainers::{diffusion::flow_grpo, video::video_grpo}}` | `DifferentiableReward`, `ReflTrainer`, `refl_direct_reward_loss`, `DiffusionDpoTrainer`, `diffusion_dpo_loss`, `ddpo_flow_grpo_loss`, `FlowGrpoTrainer`, `GrpoGuardConfig`, `grpo_guard_regulated_ratio`, `VideoGrpoTrainer`, `video_temporal_consistency_loss` |
| **4. Backbones, Looped & Video Attn** | DiT (`2212.09748`), SD3 MMDiT (`2403.03206`), Wan 2.1/2.2 (`2503.20314`), Mobius Shift (`2502.20307`), Radial Attn (`2506.19852`), SVG2 (`2505.18875`), SageAttention2 (`2411.10958`) | `synop_compute::multimodal_frontier_ops`, `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `ConvTranspose3d`, `PatchEmbed3d`, `Unpatchify3d`, `AudioVisualSyncBlock`, `LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShiftSchedule`, `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`, `radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn`, `UniversalImageGenEngine`, `UniversalVideoGenEngine` |
| **5. Causal Video & Context Packing** | Diffusion Forcing (`2407.01392`), CausVid (`2412.07772`), Vid2World (`2505.14357`), Self-Forcing (`2506.08009`), FramePack (`2504.12626`) | `synop_serve::exec::multimodal_runtime`, `synop_framework::distill::{causvid, self_forcing}` | `FramePackConfig`, `VideoFrameSlot`, `FramePackContextCompressor`, `RollingVideoKvCache`, `CausVidWorldDistillTrainer`, `causvid_world_distill_step`, `SelfForcingVideoTrainer` |
| **6. InternVL3.5 & InternVideo** | InternVL3.5 (`2508.18265`), InternVideo2.5 (`2501.12386`) | `synop_vision::multimodal_routers`, `synop_serve::exec::multimodal_runtime`, `synop_framework::rl::trainers::llm::cascade_rl`, `SynOP-Serve::modalities::mllm` | `VisualResolutionRouter`, `HierarchicalVideoCompressor`, `VisionEncodeTicket`, `DecoupledVisionPrefillPipeline`, `CascadeRlOrchestrator`, `CascadeKlHandoff`, `UniversalMllmEngine`, `VisionTower`, `MmProjector`, `AudioTower` |
| **7. Interactive World Models** | V-JEPA 2 (`2506.09985`), DreamerV3 (`2301.04104`), Cosmos (`2501.03575`), DIAMOND (`2405.12399`), Genie (`2402.15391`), IRIS (`2209.00588`) | `synop_nn::world_physical`, `synop_vision::multimodal_routers`, `synop_framework::rl::trainers::world::dreamer`, `SynOP-Serve::modalities::world_model` | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyConfig`, `Vjepa3dPredictorBlock`, `DreamerTrainer`, `dreamer_lambda_returns`, `world_dynamics_kl_loss`, `UniversalWorldModelEngine` |
| **8. Vision Backbones & 3D Rendering** | ResNet (`1512.03385`), ViT (`2010.11929`), CaiT (`2103.17239`), Swin (`2103.14030`), ConvNeXt (`2201.03545`), Deformable DETR (`2010.04159`), FPN (`1612.03144`), SENet (`1709.01507`), EfficientNet (`1905.11946`), STN (`1506.02025`), Mask R-CNN (`1703.06870`), GIoU (`1902.09630`), Mixup (`1710.09412`), CutMix (`1905.04899`), Random Erasing (`1708.04896`), 3DGS (`2308.04079`), NeRF (`2003.08934`), Instant-NGP (`2201.05989`), PointNet (`1612.00593`), PointNet++ (`1706.02413`) | `synop_nn::{module, spatial_attn}`, `synop_vision::{blocks, ops, transforms}`, `synop_3d::{gs3d, nerf, pointnet, ops}` | `ResidualBlock`, `PatchEmbed2d`, `VitVisionBlock`, `LayerScale2d`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `ConvNeXtBlock`, `MultiScaleDeformableAttention`, `FeaturePyramidNetwork`, `SqueezeExcite2d`, `MbConvBlock`, `roi_align_2d`, `grid_sample_2d`, `giou_loss_boxes`, `VisionPipeline`, `VisionTransforms`, `GaussianSplat3dScene`, `InstantNgpNerfModel`, `PointNet2SetAbstraction` |
