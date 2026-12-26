# 03 — Core Stack: HAL, Compute, Autograd, NN & Domains

:::tldr
- **Goal** | Navigate SynOP's pure-Rust numerical core from `synop-dtype` through hardware PAL, compute kernels, distributed sharding, SSA JIT, autograd, and domain crates.
- **Order** | Acyclic DAG: Foundation (`synop-dtype`, `synop-opschema`) → Layer 0 (`synop-hal`) → Layer 1/1.5 (`synop-compute`, `synop-dist`, `synop-graph`) → Layer 2 (`synop-tensor`, `synop-io`) → Layer 3 (`synop-math`, `synop-nn`, `vision`/`audio`/`3d`).
- **Guarantee** | Zero external runtime crates, `#![forbid(unsafe_code)]` above hardware boundaries, and zero circular rebuilds.
:::

---

## 1. Core Execution Stack

SynOP enforces a strictly acyclic crate DAG from bare-metal `#![no_std]` scalar types up to multimodal neural layers. Hardware `unsafe` stays quarantined inside `synop-hal` and low-level kernel bridges, so editing a layer in `synop-nn` never recompiles lower tiers.

```mermaid
flowchart TD
    subgraph FND["Foundation &amp; Hardware PAL"]
        DTYPE["synop-dtype<br/>33 DTypes &amp; 26 Quant"]
        SCHEMA["synop-opschema<br/>63 Core Ops SSOT"]
        HAL["synop-hal<br/>13-Row PAL &amp; 6 Backends"]
        DTYPE --> HAL
        SCHEMA --> HAL
    end

    subgraph COMP_AUTO["Compute, Scale &amp; Autograd"]
        COMP["synop-compute<br/>Allocator, FlashAttn, Scans"]
        DIST["synop-dist &amp; synop-graph<br/>DTensor/FSDP2 &amp; SSA JIT"]
        TIO["synop-tensor &amp; synop-io<br/>Linalg/Sparse &amp; Mmap IO"]
        AUTO["synop-math<br/>4 Diff Modes &amp; 12 Optims"]
        COMP --> TIO
        COMP --> AUTO
        DIST --> AUTO
        TIO --> AUTO
    end

    subgraph NN_DOM["NN &amp; Domains"]
        NN["synop-nn<br/>LLM, MoE, SNN &amp; GNN"]
        VIS["synop-vision<br/>ViT, Swin, RoIAlign"]
        AUD["synop-audio<br/>STFT, Conformer, RVQ"]
        D3["synop-3d<br/>3DGS, HashGrid NeRF"]
        NN --> VIS
        NN --> AUD
        NN --> D3
    end

    HAL --> COMP
    HAL --> DIST
    AUTO --> NN
```

:::cards
@card [DTYPE] Logical vs. Physical Storage
`synop-dtype` splits logical elements (33 `ScalarDType`s) from 8-byte `StorageFormat` packing (`Dense`, `BlockQuantized`, `PackedSubByte`, `BitPacked1`, `CustomFloat`, `CustomQuant`). Ships deterministic `PhiloxRng`/`Philox4x32` and `NaN`-rejecting newtypes (`FiniteF32`..`LogProbF32`).

@card [SSOT] 63 Core Ops & 6-Lang Codegen
`synop-opschema` pins 63 operators across 14 hex-banded domains in a 64B-aligned `.rodata` `CORE_OP_TABLE` + 7 KiB $O(1)$ `CORE_OP_SLOTS` with `OpFlags(u64)`, `FiveAxisNumericPolicy`, and ARM64-safe `SymDim`. `synop-xtask codegen` syncs Rust, Python, TS, C99/C++20, C#, and Java/Kotlin.

@card [PAL] 13-Row OS Firewall & Zero OpenMP
Zero `#[cfg(target_os)]` exists outside `synop-hal::pal`. Dynamic driver loading (`DynamicLib`), W^X JIT pages (`WxCodeBuffer`), `ForkGuard`, lock-free `CpuWorkStealingPool` (no `libgomp`/`libiomp5`), `DenormalGuard`, and 24B `HalEventToken` isolate every OS and accelerator.

@card [KERNELS] FlashAttn 1–4, Quant & Scans
`ComputeContext` pairs an `ExecutionStream` with a power-of-two `CachingAllocator` (`PooledBuffer`), auto-dispatched FlashAttention 1–4 (`wgmma`/`tcgen05`), absorbed MLA paged attention, 26-scheme quantized matmuls, and linear-time associative/SSM scans.
:::

---

## 2. Forward-Backward Training Step Flow

Every training step moves through `DenseTensor`, pooled kernels, reverse-mode `Tape`, and `VerifiedGrads` so a single `NaN` or `Inf` gradient can never corrupt optimizer moments.

```mermaid
sequenceDiagram
    autonumber
    participant User as User Code
    participant Tensor as DenseTensor
    participant Alloc as Allocator / Kernel
    participant Tape as AutogradTape
    participant VGrads as VerifiedGrads
    participant Opt as Optimizer

    User->>Tensor: Build input &amp; leaf tensors
    User->>Tape: tape.leaf(x) &amp; forward_train()
    Tape->>Alloc: Launch fused kernel (PooledBuffer)
    Alloc-->>Tape: Output tensor + VJP context
    User->>Tape: mse_loss() &amp; backward_from_loss()
    Tape-->>VGrads: GradStore to try_from_slice()
    Note over VGrads: Blocks any NaN / Inf before weight update
    VGrads->>Opt: step_verified(params_mut, verified)
    Opt-->>User: Updated parameters
```

:::steps
#### 1. Allocate Tensors & Register Leaves
Construct `DenseTensor` buffers from the device-agnostic power-of-two `CachingAllocator` (RAII `PooledBuffer`) and attach inputs/parameters onto a fresh `Tape` via `tape.leaf(...)`.

#### 2. Run Forward Kernels & Record VJP Graph
Call `layer.forward_train(...)` to dispatch fused `synop-compute` kernels (`flash_attn_dispatch`, `rmsnorm`, `rope`, `swiglu`, `ssm_scan`) while recording lightweight backward closures on `Tape`.

#### 3. Compute Loss & Differentiate
Evaluate the scalar objective (`tape.mse_loss`) and invoke `tape.backward_from_loss(loss_id)` to populate `GradStore`. Clip norms with `clip_grad_norm_` or scale mixed-precision losses with `GradScaler` and `GradAccumulator`.

#### 4. Gate With `VerifiedGrads` & Step Optimizer
Wrap raw gradients in `VerifiedGrads::try_from_slice(&raw_grads)` and call `opt.step_verified(...)` (with any of 12 optimizers and 9 LR schedulers such as `CosineWarmupScheduler` or `OneCycleLR`).
:::

:::tabs group=lang
@tab [py] Python (synop.autograd + synop.nn)
```python
import synop
from synop import autograd, nn

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])
layer = nn.Linear(3, 2, bias=True, seed=123)
w, b = layer.weight, layer.bias

opt = autograd.AdamW([w, b], lr=0.05, weight_decay=0.01)
sched = autograd.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

for step in range(10):
    opt.set_lr(sched.lr_at(step))
    layer.set_weight(w); layer.set_bias(b)
    tape = autograd.Tape()
    tx = tape.leaf(x, requires_grad=False)
    ty, leaves = layer.forward_train(tape, tx)
    loss, loss_id = tape.mse_loss(ty, target)
    grads = tape.backward_from_loss(loss_id)
    _, clipped = autograd.clip_grad_norm([grads.get(leaves[0]), grads.get(leaves[1])], max_norm=1.0)
    w, b = opt.step([w, b], clipped)
```

@tab [rs] Rust (synop_math + synop_nn)
```rust
use synop_math::{AdamW, AdamWConfig, Optimizer, Tape, VerifiedGrads};
use synop_compute::ComputeContext;
use synop_nn::Linear;

fn train_step(ctx: &ComputeContext, layer: &mut Linear, opt: &mut AdamW, x: &DenseTensor, y: &DenseTensor) {
    let mut tape = Tape::new();
    let tx = tape.leaf(x.clone(), false);
    let (pred, param_leaves) = layer.forward_train(ctx, &mut tape, &tx).unwrap();
    let (_loss, loss_id) = tape.mse_loss(ctx, &pred, y).unwrap();
    let grads = tape.backward_from_loss(ctx, loss_id).unwrap();
    let raw_grads: Vec<_> = param_leaves.iter().map(|id| grads.get(*id).unwrap().clone()).collect();
    // VerifiedGrads guarantees zero NaN/Inf gradients ever reach parameter memory
    let verified = VerifiedGrads::try_from_slice(&raw_grads).expect("non-finite gradient!");
    opt.step_verified(ctx, layer.params_mut(), verified).unwrap();
}
```
:::

---

## 3. Eager vs. Compiled Graph & Precision Trade-offs

Choose eager tape execution for dynamic control flow and debugging, or lower hot traces through `synop-graph` for fused kernels, hazard-free static memory planning, and zero-warmup AOT bundles.

:::compare
@col a Eager Tape (`synop-math`)
- **Execution**: Direct `Tier 0` dispatch via `ComputeContext`; handles dynamic branching, ragged batches, and H-Net routing with zero guard misses.
- **4 Differentiation Modes**: Reverse `Tape`/`TrackedTensor`, Forward `DualTensor`/`jvp`/`HvpLinearOperator`/`kth_directional_derivative`, Implicit `ImplicitIftSolver` ($O(1)$ memory for DEQs/QPs), and `NeuralOdeAdjoint`/`pinn_pde_derivatives`.
- **Memory Control**: Pairs with Binomial Revolve activation checkpointing ($O(\log T)$ memory on long sequential scans).

@col b Static SSA Graph (`synop-graph`)
- **4-Stage Pipeline**: `GraphTracer` → arena SSA `IrGraph` → `dce_pass` & epoch-scoped `cse_pass` → `fusion_pass`/`general_fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`, `FusedRegionIr`) → `MemoryPlanner` (`StorageLoc::Slot(i)` + `PointsToAliasDb::verify_hazard_free()` proving zero WAW/WAR overlap).
- **Tiered JIT (`TieredJitEngine`)**: Tier 1 traced replay (`GuardKey7Layer` / `SymbolicGuardCache`); Tier 2 NVRTC + `CudaGraphService` (`GraphExecutor`) or x86_64 AVX2 W^X JIT (`emit_x86_64_avx2_kernel`).
- **Zero-Warmup AOT**: Tier 3 (`JitTier::Tier3AotFrozen`) exports/loads checksummed `SYNPAOT3` binary bundles with pre-compiled artifacts.
:::

### Choosing FP8 & Block-Quantized Precision

| FP8 Format | Bits (E/M) & Range | Default Role | Hardware / Codec Note |
| :--- | :--- | :--- | :--- |
| **`F8E4M3FN`** | 4E / 3M, max `448.0`, no Inf | Forward activations & weights | Default on NVIDIA Hopper/Blackwell; extra mantissa preserves perplexity. |
| **`F8E5M2`** | 5E / 2M, max `57344.0`, IEEE Inf/NaN | Backward gradients (`dY`, `dX`) | Wide dynamic range prevents gradient underflow during training. |
| **`F8E8M0FNU`** | 8E / 0M, pure scale $2^{e-127}$ | Shared block exponent (`MXFP4`/`6`/`8`) | Shift-only exponent add in OCP Microscaling hardware. |
| **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`** | Negative-zero-free variants | AMD CDNA3 (MI300), Graphcore/Gaudi | `Fp8Codec` ships branchless 8-lane SWAR NaN checks for all 9 FP8 formats. |

Block-quantized buffer sizing is overflow-checked and alignment-verified at zero runtime cost via `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)` (backed by `QuantBlockSpec` and `BlockAlignmentGuard`):

$$
\text{Total Bytes} = \frac{N_{\text{params}}}{\text{block\_elements}} \times \left(\text{data\_block\_bytes} + \text{per\_block\_scale\_bytes}\right)
$$

### Layer 1 Quantized Linear & Fused Decode Kernels (GGUF, Group-INT4, FP8 & Micro-Ops)

Layer 1 (`synop-compute::quant_linear_ops` and `synop-compute::kernels::fused_decode_{cpu,cuda}`) provides model-agnostic packers, dequantizers, fused quantized linear projections, and single-launch decode micro-ops across CPU, CUDA NVRTC/`cuBLASLt`, and C99 FFI (`synop_c_compute.h`):

| Kernel Family | Entrypoints (`synop-compute` / `synop_c_compute.h`) | Wire Layout & Dispatch Mechanics |
| :--- | :--- | :--- |
| **Block-Quantized GGUF Linear** | `pack_gguf_{q4_0,q8_0,q4_k,q6_k}`, `dequantize_gguf_blocks`, `quantized_linear_gguf` (`synop_compute_gguf_*`) | Supports `Q4_0` (`18B/32e`, MSE-optimal scale refinement), `Q8_0` (`34B/32e`), `Q4_K` (`144B/256e`), and `Q6_K` (`210B/256e`). CUDA runs warp-cooperative decode (`synop_gguf_*_linear`) for `M < 4` and automatically switches to register-tiled `TILE_M = 8` prefill GEMM (`synop_gguf_*_linear_tile8`) for `M >= 4`. |
| **AutoAWQ / GPTQ `Group-INT4`** | `pack_group_int4_weights`, `pack_group_int4_weights_symmetric`, `repack_awq_k_major_to_n_major`, `repack_gptq_col_packed_to_n_major`, `quantized_linear_group_int4` (`synop_compute_group_int4_*`) | Canonical N-major layout (`qweight_u32 [N, K/8]` LSB-first nibbles, `scales [N, K/G]`, optional `qzeros_u32 [N, ceil((K/G)/8)]` or symmetric `zero_point = 8`). Load-time repackers eliminate inference-time transposition; CUDA selects `TILE_M = 8` prefill GEMM (`synop_group_int4_linear_tile8`) when `M >= 4`. |
| **Native `FP8` Scaled Linear** | `cuda_fp8_scaled_linear` / `cpu_fp8_scaled_linear` (`synop_compute_quantize_fp8_e4m3`, `synop_compute_fp8_scaled_linear`) | On SM89+ (`M >= 16`, `N % 16 == 0`, `K % 16 == 0`), executes zero-host-sync GPU absmax + padded `F8E4M3FN` quantization → `cuBLASLt` FP8 Tensor Core GEMM → fused per-channel scale + bias epilogue (`synop_fp8_epilogue_typed`). On decode (`K % 16 == 0`, `F32`/`BF16`, 16B-aligned), runs `uint4` 16-byte vectorized `synop_fp8_warp_gemv_vec16` (`M == 1`) or `TILE_M = 4` `synop_fp8_warp_gemv_vec16_tile4` (`M >= 2`). |
| **Fused Decode Micro-Ops** | `fused_residual_rmsnorm`, `fused_silu_mul` (`synop_compute_fused_residual_rmsnorm`, `synop_compute_fused_silu_mul`) | Single-launch kernels for `F32`/`BF16`/`F16`: `fused_residual_rmsnorm` computes and returns both `new_residual = residual + delta` and RMS-normalized output in one pass; `fused_silu_mul` fuses `silu(gate) * up` with zero intermediate materialization. |
| **Hybrid-Loop & Recurrent Primitives** | `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update` (`synop_compute_gated_deltaproduct_recurrence`, `synop_compute_adaln_rmsnorm`, `synop_compute_adaptive_delta_state_update`) | CPU + fused CUDA NVRTC dense `F32` kernels for recurrent-depth and hybrid sequence backbones: rank-$n_h$ generalized Householder DeltaProduct recurrence with `allow_neg_eigval` and GVA (`H_v % H_k == 0`), AdaLN-modulated RMSNorm `(rmsnorm(x) * weight) * (1 + scale) + shift`, and gated loop-seam interpolation `state + sigmoid(gate) * softplus(alpha) * (proposal - state)`. See [Looped Models & DLoop Acceleration](../concepts/looped-models-and-dloop-acceleration.md). |
| **Native CUTLASS 3.x (CuTe + PVT/EVT) & SubCubic-LLM** | `CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, `EvtPlan`, `evt_matmul`, `SubCubicPlan`, `SubCubicPermutationPlan`, `PrecomputedWeightInputSums`, `subcubic_matmul`, `subcubic_matmul_swiglu_fused` (`synop_cute_swizzle_offset`, `synop_evt_matmul`, `synop_subcubic_*`) | Pure-Rust CuTe layout/swizzle algebra (exact involution `s_shift >= b_bits`), bounded composable PVT/EVT visitor trees (`MAX_EVT_DEPTH = 32`), and **SubCubic-LLM** (`arXiv:2612.40290`) Strassen–Winograd $\mathcal{K}_1 + 6\times\mathcal{K}_4$ fusion ($0.875\times$ SW1 / $0.765625\times$ SW2 FLOPs), outlier-balanced BF16/FP8/FP4 permutation with BF16 output preservation, column-interleaved SwiGLU warp-shuffle fusion (`subcubic_sw.cu`), and L1.5 `SubCubicTileInterleaver` + `SubCubicCommQueue` TP `AllReduce` overlap. See [Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM](../concepts/cutlass-cute-evt-and-subcubic-llm.md). |

---

## 4. Domain Modules (`synop-nn`, `vision`, `audio`, `3d`)

Switch tabs to inspect Layer 3 neural building blocks across sequence/LLM/SNN/GNN, computer vision, audio DSP, and 3D neural rendering.

:::tabs group=domain
@tab [nn] Core NN, LLM, SNN & GNN
- **Attention & Sequence**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention` (MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock` (`AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor`), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock`, `KvCache`.
- **MoE & Manifold Highways**: `MoeLayer`, `UniversalMoeBlock` (`SharedExpertBranch`, `SwiGluExpertBank`, DeepSeek-style `AuxLossFreeBiasState`, `LatentBottleneckProjector`); `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection`, `ManifoldHyperConnection` ($O(1)$ `RaonHelmertRadialProjector` or `SinkhornKnoppProjector`).
- **Memory & Speculation**: `EngramMemoryBlock` (multi-head N-gram LUT), `HNetBlock` (`DynamicChunkRouter`), `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead` / `MtpModuleChain`, and NAVER AI Lab **DLoop** (`arXiv:2610.07659`, ICLR 2027) zero-extra-parameter wrapper `DLoopSpeculativeDrafter<D>` (`DLoopConfidenceMetric::{SumLogProb, MeanLogProb, ProductProb}`, `dloop_stage_confidence`, `DraftProposal.final_hidden` self-hidden carry-over, and `compute_dloop_loop_aware_loss` — see [Looped Models & DLoop Acceleration](../concepts/looped-models-and-dloop-acceleration.md)).
- **Spiking Neural Networks (`synop-nn::snn`)**: `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`/`AelifSpikingBlock` (fused `aelif_step`/`aelif_step_bwd`), `IzhikevichNeuron`, zero-multiply `BitPackedSpikeLinear` (`BitPackedWord` + `ActiveBitIter` + `bitpacked_spike_matmul`), `SpikformerBlock`, $O(1)$-memory `EpropLinear`, and local `StdpSynapse`.
- **GNN & Scientific (`synop-nn::gnn`, `specialized`, `scientific`)**: `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GlobalGraphPool`, `GraphTransformerGpsBlock` (over CSR `GraphBatch`); E(3)/SE(3) `EquivariantTpLayer` (`spherical_harmonics_l012` + `e3_cg_tp`); complex `C64` `Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`.

```python
import synop
from synop import nn

# Step a Parametric LIF neuron with fast-sigmoid surrogate gradients & soft reset
plif = nn.PlifNeuron(4, init_beta=0.8, threshold=1.0, surrogate="fast_sigmoid", reset_mode="soft")
current_in = synop.Tensor.from_list([1.5, 0.2, 2.0, 0.0], [1, 4])
v_mem = synop.Tensor.zeros([1, 4])
spikes, v_next, _ = plif.step(current_in, v_mem)
assert spikes.tolist() == [1.0, 0.0, 1.0, 0.0]
```

@tab [vision] Vision (synop-vision)
Pure-Rust `torchvision` + `timm` equivalent with zero external image-processing runtime dependencies.

| Category | Primitives & Blocks |
| :--- | :--- |
| **Augmentation Pipelines** | `VisionTransforms`, `VisionPipeline` (crop, flip, color jitter, normalize, Mixup, CutMix) |
| **Detection & Spatial Ops** | `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, Swin `window_partition_2d` / `window_reverse_2d` |
| **Backbone & Neck Blocks** | `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork`, `DeformConv2d` (`DCNv2–v4`) |

@tab [audio] Audio DSP (synop-audio)
Pure-Rust `torchaudio` equivalent combining front-end signal processing with neural speech and codec layers.

| Category | Primitives & Blocks |
| :--- | :--- |
| **Spectral & Waveform DSP** | `stft` / `istft`, Slaney & HTK `LogMelFrontend`, `MfccFrontend` (+ $\Delta$/$\Delta\Delta$), `GriffinLimVocoder`, Kaiser `SincResampler`, `MuLawCodec`, `SpecAugmentTransform` |
| **Alignment & Speech Models** | `rnnt_loss_fwd_bwd` (backed by `log_semiring_dp_scan`), `ConformerBlock`, `RnntTransducerModel` |
| **Neural Audio Codecs** | `ResidualVectorQuantizer` (RVQ), `FsqQuantizer` (FSQ) |

@tab [3d] 3D / 3DGS / NeRF (synop-3d)
Differentiable neural rendering, point-cloud processing, and sparse LiDAR convolutions with all spatial coordinates strictly pinned to `F32` under `GATE-07`.

| Domain | Core Structs & Kernels |
| :--- | :--- |
| **3D Gaussian Splatting** | `GaussianSplat3dScene`, differentiable EWA splat projection + tile rasterizer (fwd/bwd) |
| **Instant-NGP NeRF** | `InstantNgpNerfModel`, multi-resolution `HashGrid`, `nerf_volume_render_fwd` / `nerf_volume_render_bwd` |
| **Point Clouds** | `PointNet2SetAbstraction` backed by `synop-tensor::sparse_spatial` (`ball_query`, `farthest_point_sampling`, `knn_search`, `radius_search`) |
| **Sparse 3D Voxels** | `VoxelRulebook`, `SubmanifoldSparseConv3d` for LiDAR perception |
:::

---

## 5. Deep Reference

:::details 26 Quantization Formats, 33 ScalarDTypes & FP8 Table
### 33 Byte-Addressable `ScalarDType`s (1-Byte NonZero-Niche Enum)

| Group | Concrete Variants | Byte Width | Primary Use Case |
| :--- | :--- | :---: | :--- |
| **Standard & Extended Floats** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | `BF16` LLM weights/activations; `F32` master weights, accumulators & `GATE-07` 3D coords; `F64`/`F128` stiff ODEs/PDEs. |
| **Complex Numbers** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | `SpectralConv1d`/`2d`, FFT/STFT audio frontends, `Fno2dBlock`. |
| **9× FP8 Formats** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Hopper/Blackwell/MI300 FP8 Tensor Cores, delayed-amax scaling, OCP MX block exponents. |
| **Boolean & Integers** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | Masks, token IDs, CSR/COO indices, Philox counters, quantized payloads. |
| **Affine Quantized Ints** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | Per-tensor/per-channel INT8 inference and INT32 accumulator staging. |
| **Sub-Byte & Packed** *(via `StorageFormat`)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1`, `CustomQuant(CustomQuantId)` (`0x8000..=0xFFFF`) | 0.5B / 1 bit | Blackwell NVFP4/MXFP4 (2 elems/byte), 64-bit `BitPackedWord` SNN spike trains (8B per 64 spikes), and out-of-tree formats. |

### 26 First-Class `QuantScheme`s & Memory Footprints

| Family | Schemes (`QuantScheme`) | Block Geometry (`elems → bytes`) | Effective bpw | 7B RAM | 70B RAM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF Inline (13)** | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18B (`F16` scale)<br>`Q4_K`: 256 → 144B (`F16`+6b)<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B (`F16` scale) | `Q4_0`: 4.50<br>`Q4_K`: 4.50<br>`Q6_K`: 6.56<br>`Q8_0`: 8.50 | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX & NVFP4 (6)** | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + `F32` scale | `MXFP4`: 4.25<br>`NVFP4`: 4.50<br>`MXFP6`: 6.25 | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **Weight-Only & Ternary (7)** | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32B (2-level scale)<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B (ternary) | `NF4`: ~4.13<br>`AWQ/GPTQ`: ~4.25<br>`BitNet158`: ~2.25 | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |
:::

:::details 12 Fused Optimizers, 4 Autograd Modes & Distributed (`synop-dist`)
### 4 Differentiation Modes (`synop-math`)

| Mode | API Entrypoint | Cost Profile | When to Pick It |
| :--- | :--- | :--- | :--- |
| **1. Reverse-Mode Tape** | `Tape`, `TrackedTensor`, `GradStore` | $O(1)$ backward pass for scalar loss w.r.t. $N$ params | Standard deep learning ($N \gg 1$ inputs, 1 scalar loss); pair with `synop-graph` activation checkpointing. |
| **2. Forward-Mode Dual / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | $O(1)$ per input direction; exact $H \cdot v$ without $N \times N$ Hessian | Few inputs / many outputs, Newton-CG/natural gradients, $k$-th directional derivatives. |
| **3. Implicit Function Theorem (IFT)** | `ImplicitIftSolver` | $O(1)$ memory independent of forward solver iterations | DEQs, differentiable convex/QP layers, fixed-point physics solvers ($f(x^*, \theta) = 0$). |
| **4. Continuous-Time Neural ODE Adjoint** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | $O(1)$ memory over continuous time $[t_0, t_1]$ | Continuous normalizing flows, flow-matching trajectories, irregular time series, PINNs. |

### All 12 Built-In Optimizers (With `step_verified(VerifiedGrads<'_>)`)

| Optimizer | State / Param | Key Mechanism | Best Used For |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (momentum) | Heavy-ball / Nesterov momentum | Vision CNNs (ResNet/ConvNeXt), RL policy baselines. |
| **`Adam`** | 2× (`m`, `v`) | Adaptive 1st & 2nd moments (coupled L2) | Small models, quick prototyping, RL critics. |
| **`AdamW`** | 2× (`m`, `v`) | Decoupled weight decay | Universal default for Transformers, embeddings, biases, norms. |
| **`Muon`** | 1× (momentum) | 5-step Newton-Schulz orthogonalization (`muon_newton_schulz_5`) | 2D hidden matrices in LLM/ViT pretraining (pair with `AdamW` on 1D params). |
| **`Lion`** | 1× (`m`) | Sign-based momentum update | Large-batch vision/diffusion; halves optimizer state RAM. |
| **`Lbfgs`** | $2m$ history | Quasi-Newton limited-memory curvature | PINNs, implicit physics layers, small scientific fits. |
| **`Adafactor`** | $O(\sqrt{N})$ factored | Row/col factored second moments | Memory-constrained single-GPU LLM fine-tuning. |
| **`RMSprop`** | 1× (`v`) | EMA of squared gradients | RNNs, non-stationary online RL value heads. |
| **`Adagrad`** | 1× (`v`) | Cumulative squared gradient scaling | Sparse embeddings and recommendation tables. |
| **`Adadelta`** | 2× | Unit-consistent moving-window updates | LR-free legacy sequence models. |
| **`RAdam`** | 2× (`m`, `v`) | Variance-rectified early steps | Warmup-free Transformer runs. |
| **`NAdam`** | 2× (`m`, `v`) | Nesterov lookahead + Adam | Smooth tabular/NLP convergence. |

### Composable N-D Parallelism (`synop-dist`)

`synop-dist` dynamically loads `libnccl.so.2` (`NcclCollectiveBackend`, plus `InProcessCollectiveBackend` for deterministic tests) and exposes `DeviceMesh` (`init_device_mesh`, `submesh`, `flatten`) and `DTensor` (`Placement::Shard(dim)`, `Replicate`, `Partial`). Every collective attaches a flight-recorder ring buffer and SWAR NaN payload checks.

| Strategy | SynOP Primitive | Shards What? | Comm Pattern | When to Choose It |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | Weights, grads, optimizer states | 3-lane overlapped AllGather + ReduceScatter | Default for 7B–70B models when 1 layer fits on 1 GPU. |
| **HSDP (2D)** | `fully_shard` on `("replicate", "shard")` | Shards intra-node, replicates inter-node | NVLink AG/RS + periodic inter-node AllReduce | Multi-node clusters with slower IB/Ethernet than NVLink. |
| **Tensor Parallel (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | Hidden dim of matmuls | 2× AllReduce per layer | Single layer/KV exceeds 1 GPU, or low-latency NVLink decode. |
| **Sequence Parallel (SP)** | Composed with TP on norm/dropout | Sequence dim outside TP matmuls | ReduceScatter + AllGather | Always pair with TP in training to cut replicated activations. |
| **Context Parallel (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | Sequence dim across attention | Ring KV P2P / head-to-seq AllToAll / sparse clips | Long-context training (`32k–1M+` tokens). |
| **Expert Parallel (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | MoE experts across ranks | Token AllToAll dispatch/combine | Sparse MoE (DeepSeek V3/V4, Mixtral, Qwen3-MoE, 64–256 experts). |
| **Pipeline Parallel (PP)** | `PipelineSchedule1F1B` | Layers across nodes | P2P activation/grad send/recv | 100B+ models across many nodes with micro-batching. |

```python
import synop
from synop import dist

# 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across "tp" -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```
:::

:::details Attention Kernels, Scans, Linear Algebra, Sparse & I/O (`synop-compute`, `synop-tensor`, `synop-io`)
### Attention Kernel Catalog (`synop-compute`)

| Kernel Entrypoint | Best For | Mechanics |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | Training & prefill | Auto-selects FA1/FA2 tiled, FA3 Hopper `wgmma` (`flash_attn_fa3_hopper_wgmma_bf16`), or FA4 Blackwell `tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) via `resolve_flash_attention_version`. |
| `flash_attn_varlen` | Packed ragged batches | Zero-padding variable-length attention via cumulative `cu_seqlens` offsets. |
| `paged_attention_splitk` | Long-context decode | Splits long KV sequences across threadblocks over non-contiguous physical pages. |
| `absorbed_mla_paged_attention` | DeepSeek V2/V3/V4 MLA | Absorbs $W_{UK}$/$W_{UV}$ into Q/O and attends directly over compressed latent $c_{KV}$ pages (4–16× less KV RAM). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | Single-pass causal-prefix + bidirectional-block masks (`BlockDiffMaskTag`). |
| `msa2_shared_kv_sparse_attn_fwd` | Ultra-long sparse context | Two-stage top-$k$ block selection (`msa2_exp_free_block_score_topk`) over shared compressed KV pages. |
| `cascade_merge_lse` | Prefix caching & Ring CP | Exact log-sum-exp (`LSE`) output merge across shared prefix + suffix or distributed chunks. |

- **Quantized GEMM & Core Primitives**: `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul` (all 26 `QuantScheme`s), `quantized_linear_q4_0`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.
- **Temporal & Sequence Scans**: Sequential fused `ssm_scan`/`ssm_scan_bwd` (Binomial Revolve $O(\log T)$ checkpointing), work-efficient `parallel_associative_scan` (Mamba-2 SSD, Gated DeltaNet, RWKV-7, `linear_attention_recurrence`, `ttt_linear_inner_step`), and `log_semiring_dp_scan` (CTC, RNN-T, CRF).

### Linear Algebra & Sparse Formats (`synop-tensor`)

- **Dense BLAS & Solvers**: `einsum` (`EinsumSpec`), FP8/MX `scaled_mm`, MoE `grouped_mm`, batched `ExactDecompositionEngine`, `KrylovIterativeSolver`, and `RandomizedSpectralEngine` (CPU & `cuSOLVER`: Cholesky, SVD, `eigh`, LU/QR/triangular `solve`, `expm`, `muon_newton_schulz_5`).
- **Spatial Indexing (`synop-tensor::sparse_spatial`)**: `knn_search`, `ball_query`, `radius_search`, `farthest_point_sampling`.

| Format | Struct | Best Workload | Key Operations |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | Row-sliced SpMV/SpMM, GNN message passing | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU & GPU) |
| **CSC** | `CscMatrix` | Column-major sparse solves & CSR transposes | Column gather, sparse LU/Cholesky factors |
| **COO** | `CooMatrix` | Incremental graph build & edge-list ingestion | Fast sort/coalesce into CSR/CSC, `SDDMM` |
| **BSR** | `BsrMatrix` | Block-sparse attention & 2:4 / 16×16 pruning | Block-tiled `SpMM` & `SDDMM` |

### Zero-Pickle Checkpoints & DataLoader (`synop-io`)

Pickle (`.pt`/`.pth`) executes arbitrary Python bytecode on load and is banned. `synop-io` reads only bounds-checked binary formats over zero-copy `MmapFile`:
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`): Exact byte-offset validation and optional finiteness checks.
- **GGUF v3** (`GgufFile`, `GgufWriter`): Direct mmap access for `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and `IQ2_XXS` without upfront dequantization copies.
- **Deadlock-Free DataLoader** (`ParallelDataLoader` / `BatchPrefetchIter`): Deterministic epoch shuffling (`SamplerKind`), bounded lock-free prefetch queue, and clean drop semantics on early exit or `Ctrl-C`.
:::

:::details 13-Row OS PAL & 6 Accelerator Backends (`synop-hal`)
### 13-Row Cross-Platform OS PAL (`synop-hal::pal`)

| PAL Row | Abstraction | Linux / macOS / Windows Guarantees |
| :--- | :--- | :--- |
| **1–2. VM & `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | Page-aligned reserve/commit and zero-copy read-only weight mapping. |
| **3. Huge Pages / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | Advises THP (`MADV_HUGEPAGE` / large pages) to cut TLB misses. |
| **4. W^X JIT Pages** | `WxCodeBuffer` | Allocates `RW`, writes code, flushes I-cache, flips to `RX` (never `RWX`). |
| **5. Affinity & NUMA** | `NumaNodeId`, `NumaSlabAllocator` | Pins worker threads and slabs to local NUMA sockets. |
| **6. Driver Loader** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | Runtime `dlopen`/`LoadLibraryW` with sanitized paths; zero compile-time vendor linkage. |
| **7. Symbol Resolver** | `SymbolResolver`, `RawSymbolPtr` | Type-safe vtable loading for `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64`, `libtpu`. |
| **8. Fork Safety** | `ForkEpochStamp` (`ForkGuard`) | Tracks PID + fork generation to fail fast after POSIX `fork()`. |
| **9. Monotonic Clocks** | `monotonic_now_ns` | Nanosecond monotonic clock for SLA tracking and profiling. |
| **10. IPC Handles** | `OsPal` IPC primitives | Cross-process CUDA/Vulkan/SHM handle transfer for disaggregated serving & collectives. |
| **11. Path Security** | `PathNormalizer` | Blocks `..` traversal, symlink escapes, and absolute overrides (ZIP-slip firewall). |
| **12–13. Probes** | `IsaCapabilityProbe`, `OsPal` env guards | Safe CPUID/sysctl feature detection and thread-safe env inspection. |

### Parallel-CPU & Accelerator Profiles (`synop-hal::cpu`, `synop-hal::accel`)

- **Parallel-CPU (Zero OpenMP)**: `CpuWorkStealingPool` (Chase-Lev `WorkStealingDeque`), `IsaCapabilityProbe` + `SimdKernelVTable` (AVX2+FMA+F16C, AVX-512, ARM NEON, Scalar, BLIS 6×16 `blis_gemm_f32`), RAII MXCSR `DenormalGuard`, and `NumaSlabAllocator`.
- **Cross-Device Sync**: 24-byte zero-padding POD `HalEventToken` `(device, stream_id, stream_gen, event_id, flags)` hands off buffers across CUDA, Metal, and CPU streams without mutexes.

| Backend | Hardware Coverage | Key Capabilities |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell DC `SM100` / WS `SM120`) | Runtime `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft`; Hopper `wgmma` & Blackwell `tcgen05`+TMEM (`GpuArchProfile`); real CUDA L2 persistence pinning (`L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`, `cuCtxSetLimit`, `cuStreamSetAttribute`); private-pool `CudaGraphService`; `CudaVmmService`; `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | Dynamic `libamdhip64` + `libhiprtc` (`HiprtcCompiler`), native FNUZ FP8. |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | UMA 4-tier zero-copy host/GPU buffers, 3-tier AOT Metallib cache, `MTLSharedEvent`. |
| **Vulkan 1.3** | Desktop, Android, embedded GPUs | SPIR-V compute shaders, storage buffers, `VkFence` & Timeline Semaphores. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | Direct OpenXLA PJRT C API (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **Edge NPU & OOT** | Custom NPUs, neuromorphic chips | Open `HalDeviceRegistry` (`DeviceKind::OOT_BASE`) for out-of-tree devices. |
:::

:::details Quick Verification Checklist (Foundation → Layer 3)
Run these CPU-isolated commands after modifying dtypes, kernels, autograd, or domain crates:

```bash
# 1. Verify SSOT 6-language OpSchema codegen & no_std dtype invariants
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-opschema

# 2. Verify HAL PAL, compute kernels, graph JIT/SYNPAOT3, and autograd/NN
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal -p synop-compute -p synop-graph -p synop-math -p synop-nn

# 3. Verify Python E2E parity for Layers 0–3
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_foundation.py tests/python/test_hal.py \
  tests/python/test_layer1.py tests/python/test_layer2.py tests/python/test_layer3.py
```
:::

---

**Next**: Continue to [04 — Models & High-Throughput Serving](04-models-and-serving.md) to assemble Layer 3 blocks into 31+ model architectures and deploy continuous batching, paged KV caches, prefix radix trees, and speculative decoding.
