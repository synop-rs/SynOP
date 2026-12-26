# Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM (`arXiv:2612.40290`)

:::tldr
- **Goal** | Provide a pure-Rust, zero-external-crate CUTLASS 3.x linear-algebra engine (`CuteLayout` + `SwizzleAtom` + `TiledMmaAtom` + `MainloopSchedule` + Composable PVT/EVT Visitor Tree + NVRTC CUDA PTX) powering **SubCubic-LLM** (`arXiv:2612.40290`) Strassen–Winograd matrix multiplication across L1 compute, L1.5 Tensor Parallelism, and L5 pure-inference serving.
- **4 Algorithmic & Systems Pillars** | (1) Exact 8-input / 7-product / 7-output Strassen–Winograd algebra ($7/8 = 0.875\times$ FLOPs at Level 1; $49/64 = 0.765625\times$ at Level 2) with outlier-balanced BF16/FP8/FP4 permutation and BF16 output preservation; (2) $\mathcal{K}_1 + 6\times\mathcal{K}_4$ EVT kernel fusion and column-interleaved SwiGLU; (3) `SwOutputDependencyGraph` adjacent-tile interleaving ($\le 1$ idle wave vs. 2) and overlapped TP `AllReduce` (`SubCubicCommQueue`); (4) `PrecomputedWeightInputSums` ($I^W$), 4-state `SubCubicKvIwState` KV↔$I^W$ FSM, dyadic eviction order, roofline Decode Cubic Cut-Off, and looped-model weight amortization.
- **Strict Boundaries & 7-Language Parity** | Zero third-party Rust crates (`ZERO_EXT`), `#![forbid(unsafe_code)]` across L1.5/L5/public Rust APIs, zero Layer 6 imports in `synop-serve` (`INV-5`), and full native parity across **7 host languages** via **6 Pure C99 FFI symbols** and **2 fixed-layout PODs** (`SynopSubCubicConfig` 40B, `SynopSubCubicPlanResult` 32B).
:::

---

## 1. Cross-Layer Architecture (`L1` → `L1.5` → `L5` → External `SynOP-Serve`)

SynOP implements the CUTLASS 3.x layout/epilogue algebra and SubCubic-LLM execution stack natively across three acyclic core crates plus the Pure C99 ABI boundary, keeping model-specific serving loops strictly outside core crates under `INV-5`.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (Native CUTLASS 3.x Engine & SubCubic Algebra)"]
        CUTE["cute.rs: CuteLayout | SwizzleAtom | TiledMmaAtom | MainloopSchedule | quadrant_views_2x2"]:::teal
        EVT["evt.rs: PrologueVisitor (PVT) | EpilogueNode (EVT) | EvtPlan | evt_matmul"]:::teal
        SW["subcubic.rs: SubCubicPlan | SubCubicPermutationPlan | PrecomputedWeightInputSums | subcubic_matmul | subcubic_matmul_swiglu_fused"]:::copper
        CU["kernels/shaders/subcubic_sw.cu: K1 Input Sums | W Input Sums | K4 Output Combine + SwiGLU | EVT Tiled GEMM (NVRTC PTX)"]:::slate
        CUTE --> EVT
        EVT --> SW
        SW --> CU
    end

    subgraph L15["L1.5 synop-dist (TP Communication-Compute Overlap)"]
        DEP["SwOutputDependencyGraph: 7 Sub-Products M0..M6 to 4 Quadrants C00..C11"]:::teal
        INTL["SubCubicTileInterleaver: Adjacent-Tile Wave Interleaving (max idle wave <= 1)"]:::teal
        COMMQ["SubCubicCommQueue & subcubic_tp_allreduce_overlapped: CommWarpDescriptor -> NcclCollectiveBackend"]:::copper
        DEP --> INTL
        INTL --> COMMQ
    end

    subgraph L5["L5 synop-serve (Pure-Inference KV <-> Iw Co-Management, INV-5 Zero Training)"]
        FSM["SubCubicWeightKvController: 4-State SubCubicKvIwState FSM + PagedKvPool Integration"]:::copper
        DYAD["dyadic_eviction_order: BFS Midpoint Layer-Group Eviction & Reverse-Dyadic Restore"]:::teal
        ROOF["SubCubicRooflineParams: Ada / H100 / B200 Ridge Point & Decode Cubic Cut-Off"]:::slate
        DYAD --> FSM
        ROOF --> FSM
    end

    subgraph ABI["Interop (synop-ffi, 6 Pure C99 Symbols, 2 Fixed-Layout PODs)"]
        FFI["synop_cute_swizzle_offset | synop_evt_matmul | synop_subcubic_select_plan | synop_subcubic_matmul | synop_subcubic_matmul_swiglu_fused | synop_subcubic_dyadic_eviction_order"]:::safe
    end

    subgraph EXT["External SynOP-Serve (INV-5 One-Way Boundary)"]
        SERVE["External LLM / Looped / Mobius Engines (Consumes L1/L1.5/L5 Public APIs Only)"]:::warn
    end

    SW --> DEP
    SW --> FSM
    COMMQ --> FFI
    FSM --> FFI
    FSM -.->|"INV-5 Public API Only"| SERVE
```

---

## 2. Native CUTLASS 3.x Three-Pillar Engine (`cute.rs`, `evt.rs`, `subcubic_sw.cu`)

Inspired by **NVIDIA CUTLASS 3.x** (CuTe layout algebra and Chen et al., ASPLOS '24 Epilogue Visitor Trees), SynOP replaces ad-hoc stride math and hardcoded GEMM post-ops with three orthogonal, composable primitives inside `crates/synop-compute/src/`.

### 2.1 CuTe Layout Algebra, Bank-Conflict-Free Swizzle & Collective Mainloop (`cute.rs`)

- **`CuteLayout`**: Represents hierarchical tensor mappings as paired `(shape, stride)` tuples with exact coordinate algebra: `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce` (merges contiguous modes), `complement` (constructs orthogonal stride-covering layouts), `composition` ($A \circ B$), and `logical_divide` (hierarchical tiling).
- **`quadrant_views_2x2` & `CuteQuadrantSlice` (`QuadrantId::{Q00, Q01, Q10, Q11}`)**: Zero-copy logical $2\times 2$ block partitioning over any dense matrix `[rows, cols]`, recording odd-dimension padding requirements (`needs_padding()`) without physically copying quadrants up front.
- **`SwizzleAtom(B, M, S)`**: Computes the exact bit-XOR shared-memory bank swizzle:
  $$\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right)$$
  Enforcing $S \ge B$ guarantees an exact mathematical **involution** ($\mathrm{Swizzle}(\mathrm{Swizzle}(x)) = x$) so shared-memory writes and reads cancel cleanly without storing inverse tables. Built-in presets cover `smem_bank_conflict_free_f16()` (`<3,3,3>`), `smem_bank_conflict_free_fp8()` (`<3,4,3>`), and `smem_bank_conflict_free_f32()` (`<3,2,3>`).
- **`TiledMmaAtom` & `MainloopSchedule`**: Maps live Layer 0 `GpuArchProfile` targets cleanly onto architecture-specific Tensor Core atoms and collective mainloop pipelines:

| Target Architecture | `TiledMmaAtom` (`tile_mnk`) | `MainloopSchedule` |
| :--- | :--- | :--- |
| **Ampere (`SM80`)** | `Sm80Mma16x8x16F16` `(16, 8, 16)` | `MultiStageCpAsync { stages }` |
| **Ada Lovelace (`SM89`)** | `Sm89Fp8Mma16x8x32` `(16, 8, 32)` | `MultiStageCpAsync { stages }` |
| **Hopper (`SM90`)** | `Sm90Wgmma64x128x16` `(64, 128, 16)` | `WarpSpecializedTmaWgmma { producer_warps, consumer_warps, comm_warps }` |
| **Blackwell DC (`SM100`)** | `Sm100Tcgen05Mma128x256` `(128, 256, 32)` | `Tcgen05Tmem { comm_warps }` |
| **Blackwell WS (`SM120`)** | `Sm120BlockScaledFp4Mma` `(16, 8, 64)` | `BlockScaledMma { comm_warps }` |
| **Parallel CPU** | `CpuAvx2Fma8x8` `(8, 8, 1)` | `CpuTiled { tile_m, tile_n, tile_k }` |

### 2.2 Composable PVT / EVT Visitor Tree (`evt.rs`)

`evt.rs` implements a validated, bounded-depth (`MAX_EVT_DEPTH = 32`) visitor DAG that fuses input preprocessing (Prologue Visitor Tree) and accumulator post-processing (Epilogue Visitor Tree) into a single GEMM pass—eliminating intermediate HBM round-trips (`EvtPlan::eliminated_hbm_roundtrips()`):

- **`PrologueVisitor` (PVT)**: `Identity`, `RowColPermute { row_perm, col_perm }`, `ScaleAndBias { scale, bias }`, `DequantFp8E4m3ToBf16 { scale }`, and `SubCubicInputSumPrep { linear_weights: [i8; 4] }`.
- **`EpilogueNode` (EVT)**: Composable algebraic tree over `AccumLoad`, `AuxLoad { slot }`, `RowBiasBroadcast { slot }`, `ScalarConst(f32)`, `Add`, `Sub`, `Mul`, `LinearComb { alpha, beta, left, right }`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3 { inv_scale, inner }`, and `RoundBf16`.
- **`EvtPlan` & `evt_matmul`**: Validates tree depth, auxiliary tensor slot bounds, and even-column invariants for `SwiGluInterleaved`; emits inline CUDA expressions (`emit_cuda_epilogue_expr`) and executes identically across CPU and CUDA NVRTC (`synop_evt_tiled_gemm_f32`).

### 2.3 NVRTC CUDA PTX Shader Suite (`kernels/shaders/subcubic_sw.cu`)

Zero static CUDA SDK linkage (`GATE-03`): four runtime-compiled `extern "C" __global__` kernels execute all native CUDA paths via `kernels/subcubic_cuda.rs`:
1. `synop_subcubic_k1_input_sums_f32`: Single-pass fused quadrant read + Winograd $S_0 \dots S_3$ + optional row/K permutation + BF16/FP8/FP4 quantization.
2. `synop_subcubic_w_input_sums_f32`: Single-pass weight quadrant + $T_0 \dots T_3$ precomputation for `PrecomputedWeightInputSums`.
3. `synop_subcubic_k4_output_combine_evt_f32`: Fuses the 7 Winograd output sums $U_1 \dots U_7 \to C_{00} \dots C_{11}$ with CuTe `SwizzleAtom` SMEM staging, ReLU/GeLU/SiLU, BF16 rounding, and register-level `SwiGluInterleaved`.
4. `synop_evt_tiled_gemm_f32`: `16×16` `Swizzle<2,2,2>` SMEM tiled GEMM + fused bias/residual/activation + warp-shuffle (`__shfl_xor_sync`) `SwiGluInterleaved` + BF16/FP8 output quantization.

---

## 3. SubCubic-LLM Four Pillars (`arXiv:2612.40290`)

### 3.1 Pillar 1: Exact Strassen–Winograd Algebra & Low-Precision Error Control (`subcubic.rs`)

Standard cubic GEMM of $A \in \mathbb{R}^{M \times K}$ and $B \in \mathbb{R}^{K \times N}$ requires $8$ half-size sub-multiplications (2 FLOPs per MAC: $2MNK$). Partitioning $A, B, C$ into $2\times 2$ quadrants via `quadrant_views_2x2`, **Winograd's 15-addition variant** (Winograd 1971, building on Strassen 1969) computes $C = AB$ with **8 input additions/subtractions, 7 sub-GEMMs, and 7 output additions/subtractions**:

$$
\begin{aligned}
S_0 &= A_{10} + A_{11}, & S_1 &= S_0 - A_{00}, & S_2 &= A_{00} - A_{10}, & S_3 &= A_{01} - S_1 \\
T_0 &= B_{01} - B_{00}, & T_1 &= B_{11} - T_0, & T_2 &= B_{11} - B_{01}, & T_3 &= B_{10} - T_1
\end{aligned}
$$

$$
\begin{aligned}
M_0 &= A_{00} B_{00}, & M_1 &= A_{01} B_{10}, & M_2 &= S_0 T_0, & M_3 &= S_1 T_1, \\
M_4 &= S_2 T_2, & M_5 &= S_3 B_{11}, & M_6 &= A_{11} T_3
\end{aligned}
$$

$$
\begin{aligned}
U_1 &= M_0 + M_3, & U_2 &= U_1 + M_4, & U_3 &= U_1 + M_2, \\
C_{00} &= M_0 + M_1, & C_{01} &= U_3 + M_5, & C_{10} &= U_2 + M_6, & C_{11} &= U_2 + M_2
\end{aligned}
$$

- **Asymptotic FLOP Reduction**: One recursion level (`SubCubicRecursion::SwLevel1`) reduces multiply-add FLOPs by $7/8 = 0.875$ (12.5% theoretical FLOP reduction); two levels (`SubCubicRecursion::SwLevel2`, 49 sub-GEMMs) reduce FLOPs to $(7/8)^2 = 49/64 = 0.765625$ (23.4375% theoretical FLOP reduction).
- **Outlier-Balanced Permutation (`SubCubicPermutationPlan`)**: Naive Strassen–Winograd degrades in BF16/FP8/FP4 when LLM activation outlier channels land in the same quadrant difference ($S_i$ or $T_i$), inflating dynamic range and causing catastrophic cancellation. `SubCubicPermutationPlan::build_balanced` measures per-row, per-$K$, and per-column energy ($\max |x| + \mathrm{RMS}$) and pairs high-energy indices symmetrically across opposing quadrants—preserving exact algebraic equivalence $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$ while bounding low-precision rounding error.
- **BF16 Output Preservation (`SubCubicPrecisionMode`)**: In `Fp8E4m3Bf16Out` and `Fp4E2m1Bf16Out` (`preserves_bf16_output() == true`), input sums are quantized for sub-GEMM throughput while the 7 output-sum accumulations ($U_1 \dots U_7 \to C_{ij}$) stay in FP32 and round to **BF16**, preventing double-quantization collapse on the Winograd recombination tree.

### 3.2 Pillar 2: $\mathcal{K}_1 + 6\times\mathcal{K}_4$ Kernel Fusion & Column-Interleaved SwiGLU (`subcubic.rs` + `evt.rs`)

Running 8 input sums + 7 sub-GEMMs + 7 output sums as 22 separate kernels saturates HBM bandwidth. SubCubic-LLM collapses the schedule into **`1 × K1 + 6 × K4`** at SW-Level 1 (and **`8 × K1 + 48 × K4`** at SW-Level 2), reported verbatim by `SubCubicPlan::{k1_count, k4_count}`:
- **$\mathcal{K}_1$ (Input-Sum Fusion)**: Single-pass kernel computing $S_0 \dots S_3$ alongside $A_{00}, A_{01}, A_{11}$ (while $T_0 \dots T_3$ come from `PrecomputedWeightInputSums` during inference).
- **$6 \times \mathcal{K}_4$ (EVT Output-Sum Fusion)**: Fuses the Winograd output additions directly into the GEMM epilogue accumulator via `EpilogueNode` (`Add`/`Sub`/`LinearComb`), eliminating intermediate $M_i$ writebacks.
- **Column-Interleaved SwiGLU (`pack_swiglu_interleaved_weights` + `subcubic_matmul_swiglu_fused`)**: Packs $W_{\text{up}}, W_{\text{gate}} \in \mathbb{R}^{K \times D_{\text{ff}}}$ into a single interleaved matrix $W_{\text{interleaved}} \in \mathbb{R}^{K \times 2D_{\text{ff}}}$ where adjacent column pairs `[2j, 2j+1]` hold `(up_j, gate_j)`. Using pair-preserving energy permutation (`build_balanced_swiglu_pairs`), a single SubCubic GEMM computes both projections and evaluates $\mathrm{SiLU}(\text{gate}_j) \cdot \text{up}_j$ inside the `SwiGluInterleaved` EVT epilogue (via warp shuffle `__shfl_xor_sync` on CUDA)—never materializing the `[M, 2*D_ff]` intermediate tensor in HBM.

### 3.3 Pillar 3: Output Dependency Graph, Tile Interleaving & TP `AllReduce` Overlap (`synop-dist::subcubic_comm`)

In Tensor Parallelism (TP), waiting for all 7 sub-products $M_0 \dots M_6$ to finish before starting `AllReduce` serializes communication behind compute. `crates/synop-dist/src/subcubic_comm.rs` models the exact quadrant readiness graph:

| Output Quadrant | Required Sub-Products (`SwOutputDependencyGraph`) | Triggering Completion |
| :--- | :--- | :--- |
| **`C00`** | `{M0, M1}` | Ready after just 2 sub-products |
| **`C01`** | `{M0, M2, M3, M5}` | Ready once `M5` finishes |
| **`C11`** | `{M0, M2, M3, M4}` | Ready once `M4` finishes |
| **`C10`** | `{M0, M2, M3, M4, M6}` | Ready once `M6` finishes |

- **`SubCubicTileInterleaver`**: A naive single-tile schedule (`build_naive_schedule`) leaves up to **2 consecutive idle communication waves** between quadrant emissions. `build_interleaved_schedule` pipelines adjacent tiles `(t-1, t)` via the 7-wave cadence `(t-1, M1)->C00, (t, M0), (t-1, M5)->C01, (t, M3), (t-1, M4)->C11, (t, M2), (t-1, M6)->C10`, proving `max_idle_waves_between_emits <= 1` while keeping at most 2 tiles live in memory (`TileInterleaveStats`).
- **`SubCubicCommQueue` & `subcubic_tp_allreduce_overlapped`**: Enqueues each newly ready quadrant into a bounded `CommWarpDescriptor` ring and dispatches quadrant-granularity `AllReduce` collectives asynchronously to `NcclCollectiveBackend` (tracking overlap efficiency via `CommOverlapTelemetry`).

### 3.4 Pillar 4: Weight Input-Sum Caching, 4-State KV↔$I^W$ FSM, Dyadic Eviction & Decode Cut-Off (`synop-serve::exec::subcubic_kv`)

For frozen inference weights, `PrecomputedWeightInputSums` ($I^W = \{B_{00}, B_{10}, B_{11}, T_0, T_1, T_2, T_3\}$) eliminates runtime weight-side additions at a fixed extra HBM footprint. Under dynamic serving loads, GPU memory must be shared elastically between KV cache pages ($K_t$ in `PagedKvPool`) and cached $I^W$ layer groups ($T_G$ layers per group). `SubCubicWeightKvController` implements an exact **4-state dynamic memory FSM** with hysteresis and strict HBM byte conservation (`#![forbid(unsafe_code)]`, zero Layer 6 imports):

```mermaid
stateDiagram-v2
    direction LR
    state "LowKtFullIw (All Iw in GPU HBM | Run SubCubic GPU-Cached)" as LowKtFullIw
    state "HighKtFullIw (KV > High Watermark | Evict Tg Group in Dyadic Order)" as HighKtFullIw
    state "LargeKtPartialIw (Partial Iw on CPU | Prefill Stream vs Decode Cubic Cut-Off)" as LargeKtPartialIw
    state "FreeKtPartialIw (KV < Low Watermark | Restore Iw in Reverse-Dyadic Order)" as FreeKtPartialIw

    [*] --> LowKtFullIw : Init (All Iw GPU-Resident)
    LowKtFullIw --> HighKtFullIw : KV pressure >= high_kv_watermark_ratio
    HighKtFullIw --> LargeKtPartialIw : Evict next Dyadic group to CPU RAM
    LargeKtPartialIw --> LargeKtPartialIw : Continued KV growth -> evict next Dyadic group
    LargeKtPartialIw --> FreeKtPartialIw : Requests finish & KV <= low_kv_restore_ratio
    FreeKtPartialIw --> LargeKtPartialIw : KV spike before full restore
    FreeKtPartialIw --> LowKtFullIw : All evicted Iw groups restored (reverse-dyadic)
```

- **Dyadic Eviction Order (`dyadic_eviction_order`)**: Rather than evicting contiguous layer prefixes (which creates back-to-back PCIe stalls), BFS binary-partition midpoint ordering maximally spaces CPU-evicted groups across depth so GPU-resident layers overlap PCIe H2D transfers. For `num_groups = 8`:
  $$\mathrm{dyadic\_eviction\_order}(8) = [4,\; 2,\; 6,\; 1,\; 3,\; 5,\; 7,\; 0]$$
  Restoration runs in exact **reverse-dyadic** order when KV pressure falls below `low_kv_restore_ratio`.
- **Roofline Decode Cubic Cut-Off (`SubCubicRooflineParams`)**: Built-in hardware profiles (`rtx_a6000_ada()`, `h100_pcie_gen5()`, `blackwell_b200()`) compare per-layer PCIe streaming latency $T_{\text{stream}}(I^W)$ against Strassen–Winograd compute latency $T_{\text{compute}}(\text{S-W})$. During compute-bound **Prefill**, $T_{\text{stream}} \le T_{\text{compute}}$ selects `SubCubicExecutionChoice::SubCubicCpuStreamed`; during latency-sensitive **Decode**, when $T_{\text{stream}}(I^W) > T_{\text{compute}}(\text{S-W})$ or `min(m, n, k) < min_subcubic_dim`, the controller immediately returns `SubCubicExecutionChoice::CubicFallback { reason: StreamExceedsComputeDecodeCutoff | BelowDimensionThreshold }`.
- **Synergy with Looped & `Intern-S2-Mobius` Models**: In weight-tied looped backbones (`LoopedTransformerBlock`, `SharedMemoryFfnPool`, external `Dory 2.0` / `Intern-S2-Mobius`), the same `PrecomputedWeightInputSums` tensor is reused across all $K$ recurrent iterations, amortizing $I^W$ HBM footprint by $1/K$ and pairing cleanly with L0 CUDA L2 persistence pinning (`StreamL2PinGuard`) and L5 `RecurrentKvCacheMode::LastLoop`.

---

## 4. 7-Language Native API Surface (`6` Pure C99 Symbols + `2` Fixed-Layout PODs)

Every host language binds the exact same Rust core (zero duplicated math, zero NumPy, zero external runtime packages) and size-locks both new fixed-layout PODs: `SynopSubCubicConfig` (**40 bytes**, `align(8)`) and `SynopSubCubicPlanResult` (**32 bytes**, `align(8)`).

| Capability | C99 ABI (`libsynop_ffi`) | Rust (`synop_compute` / `synop_serve`) | Python (`synop`, 0 NumPy) | TypeScript (`@synop-rs/synop`) | C++20 (`synop::*`) | C# / .NET 8 / Unity | Java 23 Panama FFM | Go 1.22+ (`go/synop`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CuTe Swizzle** | `synop_cute_swizzle_offset` | `SwizzleAtom::apply` | `compute.cute_swizzle_offset` | `compute.cuteSwizzleOffset` | `compute::cute_swizzle_offset` | `Compute.CuteSwizzleOffset` | `Compute.cuteSwizzleOffset` | `synop.CuteSwizzleOffset` |
| **Composable EVT GEMM** | `synop_evt_matmul` | `evt_matmul` | `compute.evt_matmul` | `compute.evtMatmul` | `compute::evt_matmul` | `Compute.EvtMatmul` | `Compute.evtMatmul` | `synop.EvtMatmul` |
| **SubCubic Plan Select** | `synop_subcubic_select_plan` | `SubCubicPlan::select` | `compute.subcubic_select_plan` | `compute.subcubicSelectPlan` | `compute::subcubic_select_plan` | `Compute.SubCubicSelectPlan` | `Compute.subCubicSelectPlan` | `synop.SubCubicSelectPlan` |
| **SubCubic S–W GEMM** | `synop_subcubic_matmul` | `subcubic_matmul` | `compute.subcubic_matmul` | `compute.subcubicMatmul` | `compute::subcubic_matmul` | `Compute.SubCubicMatmul` | `Compute.subCubicMatmul` | `synop.SubCubicMatmul` |
| **Fused SwiGLU S–W** | `synop_subcubic_matmul_swiglu_fused` | `subcubic_matmul_swiglu_fused` | `compute.subcubic_matmul_swiglu_fused` | `compute.subcubicMatmulSwigluFused` | `compute::subcubic_matmul_swiglu_fused` | `Compute.SubCubicMatmulSwiGluFused` | `Compute.subCubicMatmulSwiGluFused` | `synop.SubCubicMatmulSwigluFused` |
| **Dyadic Eviction Order** | `synop_subcubic_dyadic_eviction_order` | `dyadic_eviction_order` | `serve.subcubic_dyadic_eviction_order` | `serve.subcubicDyadicEvictionOrder` | `serve::subcubic_dyadic_eviction_order` | `Serve.SubCubicDyadicEvictionOrder` | `Serve.subCubicDyadicEvictionOrder` | `synop.SubCubicDyadicEvictionOrder` |

### Runnable Zero-NumPy Python Example

See [`examples/python/cutlass_evt_subcubic_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/cutlass_evt_subcubic_quickstart.py) for an end-to-end runnable script that blocks `numpy` (`sys.modules["numpy"] = None`) and verifies CuTe involution, fused EVT bias+residual+SiLU matmul, SW-Level 1 & SW-Level 2 plan/execution parity, outlier-balanced permutation in BF16/FP8, column-interleaved fused SwiGLU, and `dyadic_eviction_order(8)` / `(16)`.

---

## 5. Verified Research References & Cross-Links

1. **Volker Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
2. **Shmuel Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
3. **Zhaodong Chen, Andrew Kerr, Richard Cai, Jack Kosaian, Haicheng Wu, Yufei Ding & Yuan Xie (2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` & **NVIDIA CUTLASS 3.x CuTe Architecture Documentation**.
4. **Abhinav Jangda (2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
5. **Abhinav Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**Companion Documentation**:
- [Papers Vol. 6: Core Numerics, Quantization, CUTLASS 3.x CuTe/EVT & SubCubic-LLM](papers-numerics-quant-distributed-and-domains.md)
- [Research Paper-to-Object Encyclopedia — Master Catalog](papers-research-catalog.md)
- [Looped Models & DLoop Acceleration](looped-models-and-dloop-acceleration.md)
- [Formal UML Architecture Diagrams (Component 26 · Object 73 · Sequence 71 · Class 219)](../architecture/README.md)
