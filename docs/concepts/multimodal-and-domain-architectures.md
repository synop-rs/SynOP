# Multimodal Generation & Domain Extension Architectures

:::tldr
- **Goal** | See how SynOP layers Vision (`synop-vision`), Audio (`synop-audio`), Image/Video/Audio Generation (`MMDiTBlock`, `CausalConv3d`, `AudioVisualSyncBlock`, `ConvTranspose1d`, `SnakeActivation`), 3D Differentiable Rendering (`3DGS`, `HashGrid NeRF`), Protein Folding `SE(3)` Geometry (`IPA`, `TriangleAttention`, `EquivariantTpLayer`), and GNN/Scientific ML onto one unified `DenseTensor` + `PortModule` + `ParamOverlay` core.
- **Pipeline** | Modality encoders (`PatchEmbed3d` / `Conformer` / `HashGrid` / `Rigid3D`) -> Core backbones (`MMDiTBlock` / `NoiseFlowScheduler` / `IPA` / `GNN`) -> Decoders & Differentiable Renderers (`Unpatchify3d` / `ConvTranspose1d`+`Snake` / `GaussianSplat3dScene` / `InstantNgpNerfModel`)
- **Guarantee** | `#![forbid(unsafe_code)]`, zero external C++ SDKs, 0-D2H device-resident paths for core multimodal/vision/audio/GNN/triangle blocks, and 6-programming-language parity (`Rust`, `Python`, `TypeScript`, `C99/C++20`, `C#/Unity`, `Java 23`).
:::

---

## 1. Two Complementary Neural Rendering Models

Neural 3D scenes trade off training representation, query cost, and runtime deployment footprint. `synop-3d` ships both flagship paradigms side by side with zero external dependencies and `#![forbid(unsafe_code)]`.

**3D Gaussian Splatting (3DGS)** stores an explicit cloud of anisotropic 3D Gaussians that project into 2D ellipses and composite front-to-back. **Instant-NGP NeRF** stores an implicit radiance field inside a compact multi-resolution spatial hash table decoded by a 2-layer MLP.

:::cards
@card [3DGS] `GaussianSplat3dScene` (`gs3d.rs`)
Holds learnable `means3d [N, 3]`, `log_scales [N, 3]`, `quats_wxyz [N, 4]`, `sh_dc [N, 3]`, and `opacity_logits [N]`. Implements `render_camera`, `backward_raster`, and adaptive density control via `densify_and_prune`.

@card [EWA + RASTER] Projection & Alpha Compositing (`rendering.rs`)
`gaussian_3d_project_splats` projects 3D covariance with EWA affine linearization and sorts depths using IEEE-754 `f32::total_cmp`. `gaussian_splat_rasterize_fwd`/`bwd` runs front-to-back alpha blending on CUDA NVRTC (`synop_gaussian_splat_rasterize_fwd_f32`) or CPU parallel row chunks.

@card [HASHGRID] `HashGridConfig` (`rendering.rs`)
Maps 3D coordinates in $[0, 1]^3$ across `num_levels` (default `8`) geometric grids into a table of `[L, T, F]` (default `table_size = 4096`, `feat_dim = 2`). Performs trilinear corner interpolation with deterministic prime-XOR hashing.

@card [NERF] `InstantNgpNerfModel` (`nerf.rs`)
Pairs `hash_table [L, T, F]` with `mlp_fc1` (ReLU) and `mlp_out` (`[sigma_raw, r, g, b]`). Uses softplus density, sigmoid RGB, and differentiable emission-absorption quadrature (`nerf_volume_render_fwd_tensor` / `nerf_volume_render_bwd`).
:::

```mermaid
flowchart TD
    subgraph GS["3D Gaussian Splatting (gs3d.rs)"]
        GPARAM["means3d, log_scales, quats_wxyz<br/>sh_dc, opacity_logits"]:::copper
        EWA["gaussian_3d_project_splats()<br/>EWA Sigma_2D = J W Sigma_3D W^T J^T + 0.3 I"]:::teal
        RAST["gaussian_splat_rasterize_fwd/bwd()<br/>Front-to-back alpha + T &lt; 1e-4 early stop"]:::teal
    end

    subgraph NGP["Instant-NGP HashGrid NeRF (nerf.rs)"]
        COORDS["Ray Sample Coords [N, 3] in [0, 1]^3"]:::copper
        HASH["hash_grid_encode_fwd/bwd()<br/>Multi-res trilinear + ngp_spatial_hash"]:::teal
        MLP["mlp_fc1 (ReLU) -&gt; mlp_out<br/>softplus(sigma), sigmoid(RGB)"]:::teal
        VOL["nerf_volume_render_fwd/bwd()<br/>Emission-absorption quadrature"]:::teal
    end

    subgraph OUT["Shared Pure-Rust Output"]
        IMG["RGB Image, Depth, Transmittance<br/>Zero external crates (#![forbid(unsafe_code)])"]
    end

    GPARAM --> EWA --> RAST --> IMG
    COORDS --> HASH --> MLP --> VOL --> IMG
```

---

## 2. The Core Math: EWA Projection, Alpha Blending, and Spatial Hashing

In 3DGS, **Elliptical Weighted Average (EWA)** splatting projects each 3D covariance $\Sigma_{3D}$ through viewing rotation $W$ and perspective Jacobian $J$, adding a `0.3 I` low-pass filter to prevent sub-pixel aliasing:

$$
\Sigma_{2D} = J W \Sigma_{3D} W^\top J^\top + 0.3 I
$$

During front-to-back rasterization, each splat evaluates its 2D conic exponent $p = -\frac{1}{2}(a\,\Delta x^2 + 2b\,\Delta x\Delta y + c\,\Delta y^2)$, skips splats outside $[-20, 0]$ or with $\alpha < 1/255$, clamps $\alpha \le 0.99$, and stops early when residual transmittance drops below $10^{-4}$:

$$
C = \sum_i T_i \alpha_i c_i + T_{\text{rem}} c_{\text{bg}}, \qquad
T_{i+1} = T_i (1 - \alpha_i)
$$

In Instant-NGP, each level $l$ computes resolution $N_l = \lfloor N_{\text{base}} \cdot b^l \rfloor$, hashes the eight cube corners $(x, y, z)$ into a flat table of size $T$, and trilinearly interpolates their feature vectors:

$$
h(x, y, z) = (x \oplus 2654435761\,y \oplus 805459861\,z) \bmod T
$$

:::compare
@col bad Heavy Python + Custom C++/CUDA Extensions
- Pulls in PyTorch, `nvcc`, `ninja`, and platform-specific wheel toolchains just to render a frame.
- Crashes or refuses to build on Unity, Unreal Engine 5, iOS, Android, or Web targets lacking Python.
- Separate training and engine codebases cause numeric drift between checkpoints and runtime output.
- Unchecked `NaN` depths during sorting can panic or corrupt splat order.

@col good Pure-Rust `synop-3d` (Zero External Crates)
- Compiles under `#![forbid(unsafe_code)]` using only workspace crates (`synop-dtype`..`synop-nn`).
- Embeds directly via `synop-ffi` / C-ABI into Unity, UE5, desktop games, and mobile apps without Python.
- Runs the same analytical forward/backward ops on CPU threads or CUDA NVRTC (`AUDIO_VISION_3D_CUDA_SRC`).
- Sorts splats with IEEE-754 `f32::total_cmp` and exposes fallible `try_gaussian_3d_project_splats`.
:::

---

## 3. Why Pure-Rust Embeds Into Unity, UE5, and Mobile

Game engines and mobile apps ship native C/C++ plugins with strict binary size, safety, and cross-compilation rules. Embedding a Python interpreter or giant vendor CUDA build pipeline breaks mobile packaging and adds gigabytes of runtime weight.

Because `synop-3d` has zero external crates and zero `unsafe` blocks, it compiles cleanly into a small native library alongside `synop-ffi`. The same scene weights (`GaussianSplat3dScene` or `InstantNgpNerfModel`) run deterministically on developer CPUs, mobile devices, and CUDA workstations.

:::steps
#### 1. Choose 3DGS for explicit real-time scenes or HashGrid NeRF for compact fields
Use `GaussianSplat3dScene` when you want editable point-like primitives with `densify_and_prune` adaptive density control. Use `InstantNgpNerfModel` when you want a fixed-size hash table `[L, T, F]` plus a tiny 2-layer MLP queried at arbitrary 3D points.

#### 2. Run projection and rendering through `ComputeContext`
On CUDA contexts, `gaussian_splat_rasterize_fwd`, `hash_grid_encode_fwd`, and `nerf_volume_render_fwd_tensor` compile and launch NVRTC kernels from `AUDIO_VISION_3D_CUDA_SRC`. On CPU contexts, they execute parallel chunked loops without changing caller code.

#### 3. Note the exact rasterizer execution model
In the current `synop-compute::domains::rendering` kernel, `synop_gaussian_splat_rasterize_fwd_f32` launches a 1D pixel-parallel grid `(height * width).div_ceil(256)` over the depth-sorted splat list (not yet a shared-memory 2D tile-binned pass), keeping the kernel concise and portable across small/medium scenes.

#### 4. Train or fine-tune with analytical backward passes
Call `backward_raster`, `backward_hash_grid`, and `backward_volume_render` directly to obtain exact gradients for splat parameters, hash-table entries, densities, and colors.
:::

---

## 4. Module & Configuration Reference

:::details `synop-3d` Public API and `HashGridConfig` Defaults
| Symbol | Module | Role / Default |
| :--- | :--- | :--- |
| `GaussianSplat3dScene` | `synop-3d::gs3d` | Holds `means3d`, `log_scales`, `quats_wxyz`, `sh_dc`, `opacity_logits`; implements `Module` & `PortModule`. |
| `CameraIntrinsics` | `synop-3d::ops` | Pinhole model: `width`, `height`, `fx`, `fy`, `cx`, `cy`, `view_r: [f32; 9]`, `view_t: [f32; 3]`. |
| `ProjectedSplatSet` | `synop-3d::ops` | Depth-sorted `indices`, `means2d`, `conics`, `colors`, `opacities`, `depths`. |
| `try_gaussian_3d_project_splats` | `synop-compute` | Fallible projection rejecting `NaN`/`Inf` inputs and depths with `Err(ComputeError::InvalidArgument)`. |
| `InstantNgpNerfModel` | `synop-3d::nerf` | Combines `hash_table [L, T, F]`, `mlp_fc1` (ReLU), and `mlp_out` (4 outputs). |
| `HashGridConfig::default()` | `synop-3d::ops` | `num_levels: 8`, `table_size: 4096`, `feat_dim: 2`, `base_resolution: 8`, `per_level_scale: 1.5`. |
| `ngp_spatial_hash` | `domains/rendering.rs` | Prime-XOR hash: `(x ^ y.wrapping_mul(2_654_435_761) ^ z.wrapping_mul(805_459_861)) % table_size`. |
| `PointNet2SetAbstraction` | `synop-3d::pointnet` | 3D point-cloud set-abstraction layer paired with `ball_query_gpu` and `scatter_sum_gpu`. |
:::
