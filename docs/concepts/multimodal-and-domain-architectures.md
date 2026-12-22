# Multimodal Generation and Domain Extension Architectures

:::tldr
- **Problem Solved** | Fragmentation caused by maintaining separate frameworks, C++ extensions, and custom build pipelines for image/video/audio generation, 3D neural rendering (`3DGS`/`NeRF`), protein folding (`SE(3)` geometry), and graphs (`GNN`).
- **Unified Design** | On top of the same `DenseTensor`, `CachingAllocator`, `PortModule`, and `ParamOverlay` (LoRA/quantization) core, SynOP stacks modular crates for **vision (`synop-vision`), audio (`synop-audio`), multimodal generation (`multimodal_gen.rs` · `diffusion_flow.rs`), 3D rendering/voxels (`synop-3d`), 3D geometry/protein (`bio_attn.rs` · `EquivariantTpLayer`), and graphs/scientific ML (`gnn.rs` · `scientific.rs`)**.
- **Runtime & Language Support** | Every domain crate upholds `#![forbid(unsafe_code)]` with zero external C++ dependencies, and core generation/geometry modules (`MMDiTBlock` · `AudioVisualSyncBlock` · `CausalConv3d` · `ConvTranspose1d` · `SnakeActivation` · `TriangleAttention` · `TriangleMultiplicativeUpdate` · `InvariantPointAttention`) are immediately callable from **6 host languages (Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23)**.
:::

---

## 1. Core Terms to Know First

- **Multimodal Generation (`Diffusion` / `Rectified Flow` / `MMDiT`)**: A generative paradigm that iteratively recovers image, video, or audio latents from Gaussian noise. **`Rectified Flow`** interpolates linearly between noise and data ($x_t = (1-t)x_0 + t\epsilon$) for high quality in fewer steps, while **`MMDiT`** (`SD3`, `Flux`, `Veo`) keeps independent `AdaLN-Zero` modulation and `QKV` projections for media and text/conditioning streams during joint bidirectional attention.
- **Classifier-Free Guidance (`CFG`)**: Amplifies the difference between unconditional (`uncond`) and conditional (`cond`) predictions by guidance scale $w$ ($\hat{\epsilon} = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$) to sharpen prompt, audio, or image alignment.
- **Temporally Causal 3D Convolution (`CausalConv3d`) and Periodic Activation (`SnakeActivation`)**:
  - **`CausalConv3d`**: In video 3D VAEs (`Wan-VAE`, `CogVideoX`, `Sora`), pads the time axis `T` only on the past (left) side by `(kT - 1)` so output frame `t` can never attend to future frames `> t`.
  - **`SnakeActivation`**: A periodic activation $x + \frac{1}{\alpha}\sin^2(\alpha x)$ that helps audio/music neural vocoders (`BigVGAN`, `DAC`) faithfully reconstruct high-frequency periodic waveforms.
- **Differentiable 3D Representations (`3D Gaussian Splatting` & `HashGrid NeRF`)**:
  - **`3DGS` (3D Gaussian Splatting)**: Represents a scene with tens of thousands to millions of 3D Gaussian ellipsoids (position, covariance, opacity, spherical-harmonic color), projects them onto the 2D screen via **EWA (Elliptical Weighted Average) splatting**, and rasterizes differentiably with front-to-back alpha blending.
  - **`HashGrid NeRF` (Instant-NGP)**: Maps 3D coordinates $(x, y, z)$ across multi-resolution grid corners using a spatial hash (`(x·p1 ^ y·p2 ^ z·p3) mod T`), trilinearly interpolates features, and integrates color/density through a compact MLP.
- **`SE(3)` Equivariance / Invariance and Rigid Frames (`Rigid3D`)**: **`SE(3)`** is the group of 3D rotations and translations. In molecular and protein structure prediction (`AlphaFold2/3`, `NequIP`, `MACE`), rotating or translating the input coordinates leaves scalar predictions unchanged (**invariant**) while vector predictions rotate identically (**equivariant**).
- **Message Passing (`GNN`) and Fourier Neural Operators (`FNO2D`)**:
  - **`GNN`**: Updates node representations on irregular graphs by gathering neighbor/edge features (`index_select` → `scatter_add_dim`) (`GATv2`, `GraphSAGE`, `GIN`, `MPNN`, `R-GCN`).
  - **`FNO2D`**: Performs convolution in frequency space via 2D FFT to learn continuous physical fields such as PDEs independently of grid resolution.

---

## 2. The Problem and SynOP's Domain Integration Approach

Real-world deep-learning pipelines rarely stop at text LLMs. Combining multimodal generation (video+audio+image), 3D reconstruction (Unity/UE5 embedding), structural biology/molecular simulation, and graph recommendation in traditional ecosystems forces teams to compile **separate C++/CUDA extensions per domain (`diff-gaussian-rasterization`, `tiny-cuda-nn`, `PyG`, `torchaudio`, `OpenFold`)**, fragmenting tensor allocators, autograd tapes, LoRA adapters, and deployment ABIs.

SynOP locks down **three core contracts (`DenseTensor` + `PortModule` + `ParamOverlay`)** and layers every non-LLM domain onto the same Layer-1 ops, memory pool, and autograd boundary.

| Domain | SynOP Crate · Module | Core Primitives | Execution Path (CPU / CUDA) |
| :--- | :--- | :--- | :--- |
| **Image · Video Generation** | `synop-nn` (`diffusion_flow.rs`, `multimodal_gen.rs`) | `NoiseFlowScheduler` (DDPM/DDIM/Rectified Flow), `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `PatchEmbed3d`/`Unpatchify3d`, `ConvTranspose3d`, `cfg_combine`/`multi_cfg_combine` | **`MMDiT`·`CausalConv3d`·`PatchEmbed3d`·`CFG` 0-D2H device-resident**; `ConvTranspose3d` multi-core thread pool |
| **Audio · Speech · AV Sync** | `synop-audio` + `multimodal_gen.rs` | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer` (RVQ), `FsqQuantizer`, `ConvTranspose1d`, `SnakeActivation`, `AudioVisualSyncBlock`, `STFT`/`LogMel`/`MFCC` | **`Conformer`·`RNN-T Joint`·`ConvTranspose1d`·`Snake`·`AVSync` 0-D2H device-resident**; `RVQ`/`FSQ` multi-core parallel |
| **Vision Backbones** | `synop-vision` (`blocks.rs`, `ops.rs`) + `spatial_attn.rs` | `ConvNeXtBlock`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `VitVisionBlock`, `MbConvBlock`, `FPN`, `DeformConv2d`, `MSDeformAttn`, `RoIAlign`, `NMS` | **Entire `synop-vision/blocks.rs` 0-D2H device-resident**; analytic backward built into `MSDeformAttn` |
| **3D · Differentiable Rendering** | `synop-3d` (`gs3d.rs`, `nerf.rs`, `pointnet.rs`) + `specialized.rs` | `GaussianSplat3dScene` (EWA projection + alpha compositing), `InstantNgpNerfModel` (multi-res `HashGrid`), `PointNet2SetAbstraction`, `Conv3d`, `SubmanifoldSparseConv3d` (`VoxelRulebook`) | `domains/rendering.rs` + `Conv3d` + `SparseConv3d` CPU/CUDA kernels + analytic backward |
| **Protein Folding · `SE(3)` Geometry** | `synop-nn` (`bio_attn.rs`, `specialized.rs`) | `Rigid3D`, `InvariantPointAttention` (`IPA`), `TriangleMultiplicativeUpdate`, `TriangleAttention`, `fape_loss`, `EquivariantTpLayer` ($Y_{lm}$ $l=0,1,2$ + Clebsch-Gordan TP) | **`TriangleMult`·`TriangleAttn`·`EquivariantTpLayer` 0-D2H device-resident**; `IPA` multi-core parallel with verified `SE(3)` invariance |
| **Graphs · SciML · SNN** | `synop-nn` (`gnn.rs`, `scientific.rs`, `snn.rs`) | `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `Fno2dBlock`, `TttLinearBlock`, `AelifSpikingBlock`, `SpikformerBlock` | **`GIN`·`MPNN`·`R-GCN`·`GraphSAGE(Sum/Mean)` 0-D2H device-resident**; `FNO2D` 2D FFT kernel |

---

## 3. Core Architecture

:::cards
@card [Multimodal Generation Stack] `diffusion_flow.rs` · `multimodal_gen.rs`
Composes `NoiseFlowScheduler` (deterministic Philox4x32 noise + DDPM/DDIM/Rectified Flow) with `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `PatchEmbed3d`, `ConvTranspose1d`, and `SnakeActivation` to build image, video, and audio generators in one framework.

@card [Differentiable 3D · Rendering] `synop-3d` · `domains/rendering.rs`
Runs `GaussianSplat3dScene` (EWA projection, depth sorting, tiled alpha blending, adaptive densify/prune) and `InstantNgpNerfModel` (multi-res `HashGrid` + volume integration) in `#![forbid(unsafe_code)]` Rust + CUDA kernels with no external C++ extensions, ready to embed directly in Unity, UE5, or mobile apps.

@card [Protein · `SE(3)` Geometry Stack] `bio_attn.rs` · `EquivariantTpLayer`
Supports 3D molecular and protein models with rigid-frame `Rigid3D` `InvariantPointAttention` (`IPA`) and `fape_loss`, batched-GEMM `TriangleMultiplicativeUpdate` and `TriangleAttention`, and spherical-harmonic + Clebsch-Gordan `EquivariantTpLayer` (CPU/CUDA/Autograd).

@card [Shared Extension Contracts] `PortModule` · `TensorPacket` · `ParamOverlay`
Every domain block shares the same `DenseTensor` memory pool, named `TensorPacket` ports, and non-invasive `ParamOverlay` (LoRA/quantization injection), eliminating glue adapter layers when linking modalities.
:::

```mermaid
flowchart TD
    subgraph CORE["Shared Core Contracts (Layers 0–3)"]
        DT["DenseTensor + CachingAllocator + Philox4x32"]:::copper
        PM["PortModule (TensorPacket) + ParamOverlay (LoRA/Quant)"]:::copper
        L1["Layer-1 Parallel Kernels: sdpa · matmul · conv1d/2d/3d · permute_nd · scatter_add_dim"]:::copper
    end

    subgraph GEN["Multimodal Generation (Image · Video · Audio)"]
        MM["MMDiTBlock · ConditionedDiTBlock · NoiseFlowScheduler"]:::teal
        VID["CausalConv3d · PatchEmbed3d · AudioVisualSyncBlock"]:::teal
        AUD["Conformer · RNN-T · RVQ/FSQ · ConvTranspose1d · Snake"]:::teal
    end

    subgraph PHYS["3D · Geometry · Graphs · Scientific ML"]
        R3D["synop-3d: 3DGS (EWA) · HashGrid NeRF · SparseConv3d"]:::teal
        BIO["bio_attn.rs: IPA (SE(3)) · Triangle · EquivariantTp"]:::teal
        GNN["gnn.rs · scientific.rs: GATv2/GIN/R-GCN · FNO2D · TTT"]:::teal
    end

    DT & PM & L1 --> MM & VID & AUD
    DT & PM & L1 --> R3D & BIO & GNN
```

---

## 4. Comparison with Traditional Approaches

:::compare
@col bad Fragmented Domain-Specific C++/CUDA Extension Ecosystems
- Video DiT (`diffusers`), audio (`torchaudio`), 3DGS (`diff-gaussian-rasterization`), NeRF (`tiny-cuda-nn`), GNN (`PyG`), and protein folding (`OpenFold`) each demand their own pinned C++/CUDA builds.
- Mismatched tensor formats, memory pools, and RNGs introduce copy overhead and break reproducibility across modalities.
- Embedding 3DGS, audio, or video models directly into game engines (Unity/UE5) or JVM/C# runtimes is painful.

@col good SynOP Single Core + Modular Domain Extensions
- Vision, audio, video generation, 3D rendering (`3DGS`/`NeRF`), protein `SE(3)`, and GNNs all share **one `DenseTensor` + `CachingAllocator` + `Philox4x32`**.
- Compiles and ships as pure Rust + runtime-`dlopen` GPU kernels with zero external C++ SDK builds.
- Runs the same generation and domain modules not only from Python but also from **C++20, C#/Unity, Java 23, and TypeScript** over one C99 ABI firewall.
:::

---

## 5. Execution Flow and Integration Across 6 Host Languages

:::steps
#### 1. Configure Modality-Specific Encoders and Patchifiers
Project images with `PatchEmbed2d` / `ConvNeXtBlock`, video with `CausalConv3d` + `PatchEmbed3d` (emitting `3D M-RoPE` coordinates alongside patches), audio with `LogMelFrontend` / `ConformerBlock` / `RVQ`·`FSQ`, and 3D/molecules with `HashGrid` / `SubmanifoldSparseConv3d` / `Rigid3D` into the shared `DenseTensor` space.

#### 2. Compose the Backbone and Run the Generation Schedule
Execute image/video/audio generation via `NoiseFlowScheduler` (Rectified Flow/DDIM) + `MMDiTBlock` + `AudioVisualSyncBlock` + `cfg_combine`, or protein structure prediction via `TriangleMultiplicativeUpdate` + `TriangleAttention` + `InvariantPointAttention`.

#### 3. Decode, Synthesize, or Differentiably Render
Reconstruct video via `Unpatchify3d` + `ConvTranspose3d`, audio waveforms via `ConvTranspose1d` + `SnakeActivation`, and 3D scenes via `GaussianSplat3dScene::render_camera` (3DGS) or `InstantNgpNerfModel` (HashGrid NeRF).

#### 4. Call the Same Modules from 6 Host Languages
All 10 blocks—`MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `SwinWindowAttention`, `AxialAttention`, `TriangleAttention`, `TriangleMultiplicativeUpdate`, and `InvariantPointAttention`—are exposed and verified across all 6 host languages: **Rust · Python (`synop.nn`) · TypeScript (`synop-node`) · C99 (`synop_c_nn.h`) · C++20 (`synop/nn.hpp`) · C#/Unity (`SynOP.Nn`) · Java 23 (`rs.synop.nn.AttentionModules`)**.
:::

---

## 6. Current Limitations and Caveats

- **Host boundaries in 3DGS, NeRF, and helper ops**: While `synop-compute::domains::rendering` implements CUDA kernels for 3DGS rasterization, HashGrid encoding, and volume rendering, parts of the higher-level wrappers (`synop-3d/src/gs3d.rs`, `pointnet.rs`)—such as camera preprocessing and `densify_and_prune`—still pass through host CPU paths.
- **Items without dedicated CUDA kernels yet**: `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `ConformerBlock`, `RNN-T Joint`, `TriangleMult/Attn`, and `GIN`/`MPNN`/`R-GCN` run on 0-D2H device-resident paths (CUDA + multi-core CPU). `ConvTranspose3d`, `InvariantPointAttention` (`IPA`), `MSDeformAttn`, and `RVQ`/`FSQ` currently execute on multi-core CPU thread pools and do not yet have separate fused CUDA kernels.
- **FFI scope for certain 3D/generation helpers**: `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d`, `MSDeformAttn`, and `fape_loss` are currently Rust `synop-nn` only, without other-language FFI wrappers yet.

---

:::details Implementation Reference (Core Equations: Rectified Flow · Snake · SE(3) IPA/FAPE · 3DGS EWA · HashGrid)
**1. Rectified Flow & Multi-Condition CFG (`diffusion_flow.rs` · `multimodal_gen.rs`)**:

$$
x_t = (1 - t)\,x_0 + t\,\epsilon, \qquad v_\theta(x_t, t) \approx \epsilon - x_0
$$

$$
\hat{v} = v_\varnothing + \sum_{k} w_k\,(v_{c_k} - v_\varnothing)
$$

**2. Audio Vocoder Snake Activation (`multimodal_gen.rs`)**:

$$
\operatorname{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)
$$

**3. Protein Folding `SE(3)`-Invariant FAPE Loss (`bio_attn.rs`)**:

$$
\mathcal{L}_{\text{FAPE}} = \frac{1}{N M} \sum_{i=1}^{N}\sum_{j=1}^{M}
\frac{\min\!\left(\left\| T_{\text{pred}, i}^{-1}(x_{\text{pred}, j}) - T_{\text{true}, i}^{-1}(x_{\text{true}, j}) \right\|_2,\; d_{\text{clamp}}\right)}{Z}
$$

**4. 3D Gaussian Splatting EWA Projection & Alpha Compositing (`synop-3d` · `domains/rendering.rs`)**:

$$
\Sigma_{3D} = R\, S\, S^\top R^\top, \qquad
\Sigma_{2D} = J\, W\, \Sigma_{3D}\, W^\top J^\top + \epsilon I
$$

$$
C = \sum_{i=1}^{K} c_i\,\alpha_i \prod_{j=1}^{i-1}(1 - \alpha_j), \qquad
T_i = \prod_{j=1}^{i-1}(1 - \alpha_j)
$$

**5. Instant-NGP Multi-Resolution Spatial Hash (`HashGrid`, `domains/rendering.rs`)**:

$$
h(x, y, z) = \bigl((x \cdot \pi_1) \oplus (y \cdot \pi_2) \oplus (z \cdot \pi_3)\bigr) \bmod T,
\qquad \pi_1 = 1,\; \pi_2 = 2{,}654{,}435{,}761,\; \pi_3 = 805{,}459{,}861
$$
:::
