# Volume 6: Core Numerics, Low-Bit Quantization, Autograd/JIT, Optimizers, Distributed Parallelism (FSDP2), Scientific/GNN/SNN Domains & Diagnostics

:::tldr
- **Encyclopedia Scope** | Grounded research-paper-to-implementation reference mapping **74 web-verified papers** onto **488+ verbatim Rust objects** across `synop-dtype`, `synop-compute`, `synop-math`, `synop-tensor`, `synop-graph`, `synop-dist`, `synop-nn`, `synop-serve`, `synop-inspect`, `synop-io`, and `synop-translate` (plus HAL boundaries in `synop-hal`).
- **Zero-Approximation Engineering** | Pure-Rust `#![no_std]`/`#![forbid(unsafe_code)]` IEEE-754 SoftFloat & 26 built-in quantization codecs (`MXFP4`/`MXFP6`/`MXFP8`, `NVFP4`, `NF4`, `AWQ`, `GPTQ`, `BitNet b1.58`, `HQQ`, `GGUF` K/I-quants, `TurboQuant`/`QJL`), native CUTLASS 3.x CuTe layout/swizzle + composable PVT/EVT visitor tree + SubCubic-LLM Strassen–Winograd engine (`arXiv:2612.40290`), deterministic `Philox4x32` PRNG, dual-mode autograd (`Tape`, `DualTensor`, static SSA `IrGraph` + general DAG fusion + CUDA Graph), 13 optimizers + 9 schedulers, FSDP2/2D HSDP & 5D LLM collectives over runtime-`dlopen`ed `libnccl.so.2`, GNN/SNN/SciML modules, spectral/Jacobian/CKA/SQNR diagnostics, zero-pickle `mmap` I/O, and Hub-and-Spoke weight algebra.
- **Strict Grounding & Scope Transparency** | Every identifier, module path, byte layout, and constant below is verified directly against the Rust source tree; comparative literature without a dedicated standalone Rust struct (`Shampoo`, `SOAP`, `Schedule-Free`, `KAN`) is explicitly positioned against the implemented primitives (`Muon`, `Lbfgs`, `Sam`, `LrScheduler`, `Fno2dBlock`, `NeuralOdeAdjoint`, `ImplicitIftSolver`, `pinn_pde_derivatives`) rather than fabricated.
:::

---

## Architecture Overview: Papers to Substrate Objects

SynOP enforces a strict acyclic layer hierarchy from zero-dependency bit-level numerics (`synop-dtype`) and OS/hardware abstraction (`synop-hal`) up through pure mathematics (`synop-math`), tensor linear algebra (`synop-tensor`), static compilation (`synop-graph`), distributed parallelism (`synop-dist`), domain neural modules (`synop-nn`), read-only diagnostics (`synop-inspect`), zero-copy I/O (`synop-io`), and cross-framework translation (`synop-translate`).

```mermaid
flowchart LR
    subgraph M["Mathematical Foundations (synop-math / synop-dtype)"]
        M1["SoftFloat and Bit Numerics (FloatSpec / GenericSoftFloatEngine / Fp8Codec / Philox4x32)"]
        M2["Quantization Codecs (Mxfp4Codec / Nvfp4TwoLevelCodec / Nf4DoubleQuantCodec / AwqInt4Codec / GptqInt4Codec / BitNet158Codec / TurboQuantCodec)"]
        M3["Typestates and Safety (FiniteF32 / UnitIntervalF32 / TypedTensor / DeviceNumericStatus / VerifiedGrads)"]
        M4["Geometry and Probability (Manifold / PoincareBall / StiefelManifold / SO3 / SE3 / AnalysisEngine / Dirichlet)"]
    end

    subgraph L["Numerics, Linear Algebra and SubCubic Compute (synop-compute / synop-tensor / synop-hal)"]
        L1["Exact Decompositions (ExactDecompositionEngine / CusolverDnVTable / CudaLinalgBackend)"]
        L2["Matrix Functions (matrix_exp Pade-13 / matrix_sqrt_spd / newton_schulz_orthogonalize)"]
        L3["Krylov and Randomized Spectral (KrylovIterativeSolver / gpu_dot_f32 / RandomizedSpectralEngine)"]
        L4["Sparse and Spatial Primitives (CooMatrix / CsrMatrix / knn_search / radius_search / scatter_reduce)"]
        L5["CUTLASS 3.x CuTe, EVT and SubCubic-LLM (CuteLayout / SwizzleAtom / EvtPlan / SubCubicPlan / SubCubicCommQueue / SubCubicWeightKvController)"]
    end

    subgraph G["Autograd, JIT, Optimizers and Distributed (synop-graph / synop-math / synop-dist)"]
        G1["Dual-Mode Autograd and SSA IR (Tape / DualTensor / IrGraph / GraphTracer / checkpoint)"]
        G2["Compiler and Tiered JIT (general_fusion_pass / MemoryPlanner / GraphExecutor / TieredJitEngine / SynopModelContainer)"]
        G3["Optimizers and Schedulers (AdamW / Muon / Lion / Adafactor / Lbfgs / Sam / AsyncGradOffloader / CosineWarmupScheduler)"]
        G4["Distributed and FSDP2 (DTypeCompatibilityResolver / DeviceMesh / DTensor / FullyShardedModel / RingAttentionCp / ZeroBubblePpSchedule / DualPipeSchedule)"]
    end

    subgraph D["GNN, SNN, SciML and Init (synop-nn / synop-math)"]
        D1["Graph Neural Networks (GcnConv / GatV2Conv / GraphSageConv / GinConv / MpnnEdgeConv / RGcnConv / GraphTransformerGpsBlock)"]
        D2["Spiking and Neuromorphic (PlifNeuron / AlifNeuron / AelifNeuron / IzhikevichNeuron / BitPackedSpikeLinear / EpropLinear / SpikformerBlock)"]
        D3["Scientific ML and Implicit (SpectralConv2d / Fno2dBlock / TttLinearBlock / NeuralOdeAdjoint / ImplicitIftSolver / pinn_pde_derivatives)"]
        D4["Weight Initialization (xavier_uniform / kaiming_normal / orthogonal Haar-QR / trunc_normal)"]
    end

    subgraph I["Diagnostics, I/O and Translation (synop-inspect / synop-io / synop-translate)"]
        I1["Spectral and Gradient Probes (JacobianLens / GradientChecker / NormChecker / DiagnosticsSuite / HessianSpectrumProbe)"]
        I2["Forensics and Geometry (ActivationDistributionProbe / RepresentationSimilarityProbe / QuantSensitivityForensics / ParamMatrixSpectralAnalyzer)"]
        I3["Zero-Pickle I/O and Translation (MmapFile / GgufFile / deserialize_safetensors / SynopTranslationHub / WeightTranslator)"]
    end

    M1 --> L1
    M2 --> L1
    M3 --> G1
    M4 --> L2
    M4 --> D3
    L1 --> G3
    L2 --> G3
    L3 --> I1
    L4 --> D1
    L5 --> G4
    G1 --> G2
    G2 --> G4
    G3 --> G4
    G4 --> D1
    G4 --> D2
    G4 --> D3
    D4 --> D1
    D4 --> D2
    D4 --> D3
    M2 --> I2
    G1 --> I1
    D1 --> I1
    D3 --> I1
    I2 --> I3
```

---

## Part I: Core Numerics, Typestate Safety, SoftFloat, Low-Bit Quantization & Counter-Based PRNG

Primary crates: `crates/synop-dtype/src/` (`#![no_std]`, `#![forbid(unsafe_code)]`, zero external dependencies, zero `libm`), `crates/synop-hal/src/core/types.rs`, `crates/synop-compute/src/`, and `crates/synop-dist/src/dtype_compat.rs`.

### 1.1 IEEE-754 Parameterized SoftFloat, Complex Arithmetic & Storage Formats

**Paper Citation**
- **R. L. Smith (1962)**, *"Algorithm 116: Complex division"*, *Communications of the ACM*, 5(8):435.

**Core Mathematical Formulation**
To prevent intermediate overflow/underflow when evaluating $\frac{a + bi}{c + di}$ near IEEE-754 exponent boundaries, Smith's algorithm branches on $|c| \ge |d|$ vs. $|d| > |c|$:
$$
r = \frac{d}{c}, \quad \text{denom} = c + d \cdot r, \quad \frac{a + bi}{c + di} = \frac{a + b r}{\text{denom}} + i \frac{b - a r}{\text{denom}} \quad (|c| \ge |d|)
$$
and symmetrically with $r = c / d$ when $|d| > |c|$, eliminating squaring of $c^2 + d^2$.

For arbitrary minifloats defined by total bit width $W$, sign bit $S \in \{0, 1\}$, exponent width $E$, mantissa width $M$, and bias $B$, IEEE-754-like decoding computes $(-1)^s \cdot 2^{e - B} \cdot (1 + m \cdot 2^{-M})$ for normals and $(-1)^s \cdot 2^{1 - B} \cdot (m \cdot 2^{-M})$ for subnormals, with exact tie-to-even, round-to-odd (for double-rounding immunity), or Philox-backed stochastic rounding:
$$
\mathrm{SR}(x) = \begin{cases} \lceil x \rceil_q & \text{with prob. } \frac{x - \lfloor x \rfloor_q}{\lceil x \rceil_q - \lfloor x \rfloor_q} \\ \lfloor x \rfloor_q & \text{otherwise.} \end{cases}
$$

**Object-by-Object Breakdown**
- **`StorageFormat`** (`crates/synop-dtype/src/format.rs`): 8-byte `Copy` descriptor unifying dense scalars (`Dense(ScalarDType)`), compact custom float descriptors (`CompactFloat(CompactFloatSpec)`), built-in block quantization schemes (`Quant(QuantScheme)`), and open out-of-tree quantization codecs (`CustomQuant(CustomQuantId)`).
- **`ScalarDType`** (`crates/synop-dtype/src/format.rs`): 1-byte non-zero niche-optimized `enum` enumerating 33 scalar formats across floats (`F64`, `F32`, `F16`, `BF16`, `TF32`, `F128`), 9 FP8 variants (`F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ`), sub-byte floats (`F6E3M2`, `F6E2M3`, `F4E2M1`), complex scalars (`Complex64`, `Complex128`, `Complex256`), signed/unsigned integers (`I64`, `I32`, `I16`, `I8`, `I4`, `U64`, `U32`, `U16`, `U8`, `U4`), and `Bool`. Guarantees `size_of::<Option<ScalarDType>>() == 1`.
- **`CompactFloatSpec`** (`crates/synop-dtype/src/format.rs`): 4-byte `NonZeroU32` bit-packed descriptor encoding arbitrary custom floating-point layouts without heap allocation.
- **`CustomQuantId`** (`crates/synop-dtype/src/format.rs`): 2-byte typed handle indexing open out-of-tree quantization codecs registered in `CustomQuantRegistry`.
- **`AccumulationPolicyTable`** (`crates/synop-dtype/src/format.rs`): Compile-time policy lookup table mapping `(input_dtype, weight_dtype)` pairs to safe minimum accumulator widths (e.g., `F16`/`BF16`/`FP8` -> `F32`, `F64` -> `F64`), preventing low-precision inner-product catastrophic cancellation.
- **`FloatSpec`**, **`GenericSoftFloatEngine`**, **`RoundingMode`**, **`OverflowPolicy`**, **`ZeroPolicy`**, **`NanEncoding`** (`crates/synop-dtype/src/softfloat.rs`): `FloatSpec` is a 16-byte 10-attribute declarative format specification (`total_bits`, `exp_bits`, `mantissa_bits`, `bias`, `has_sign`, `has_inf`, `nan_encoding`, `zero_policy`, `overflow_policy`, `subnormals`). `GenericSoftFloatEngine` executes pure-integer `#![no_std]` bit-exact `encode_f64` / `decode_to_f64` across all 5 `RoundingMode` variants (`TowardZero`, `NearestEven`, `TiesAway`, `RoundToOdd`, `Stochastic(PhiloxKey)`), preserving bit-identical behavior across CPU, CUDA, ROCm, Metal, and WASM without `libm`.
- **`ScalarCodec`**, **`ComplexScalar`**, **`F16`**, **`BF16`**, **`TF32`**, **`Complex64`**, **`Complex128`**, **`F128`**, **`Complex256`** (`crates/synop-dtype/src/scalar.rs`): Zero-cost newtype wrappers over raw bit representations implementing `ScalarCodec` (bit-exact `f32`/`f64` conversions) and `ComplexScalar` (Smith's Algorithm 116 division, scaled hypot `abs` avoiding $a^2 + b^2$ overflow, and IEEE-128 software quad precision `F128` / `Complex256` for stiff ODEs and ill-conditioned eigensolvers).

---

### 1.2 FP8 Formats & Branchless SWAR Validation

**Paper Citation**
- **P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu & H. Wu (NVIDIA, Arm, Intel, 2022)**, *"FP8 Formats for Deep Learning"*, `arXiv:2209.05433`.

**Core Mathematical Formulation**
Micikevicius et al. standardize two complementary 8-bit floating-point formats:
- **E4M3FN** (1 sign, 4 exponent, 3 mantissa, bias 7, finite-only, max normal $448.0$, NaN at `0x7F`/`0xFF`): prioritizes mantissa precision for forward activations and weights.
- **E5M2** (1 sign, 5 exponent, 2 mantissa, bias 15, IEEE Inf/NaN, max normal $57{,}344.0$): matches FP16 dynamic range for backward gradients.

**Object-by-Object Breakdown**
- **`Fp8Codec`** (`crates/synop-dtype/src/fp8.rs`): Unified trait providing `encode_f32`, `decode_f32`, `is_nan`, and batch slice codecs with compile-time 256-entry L1-resident `DECODE_LUT: [f32; 256]` tables ($1\text{ KiB}$ per format) eliminating runtime branch mispredictions during dequantization.
- **`F8E4M3FN`**, **`F8E5M2`**, **`F8E4M3FNUZ`**, **`F8E5M2FNUZ`**, **`F8E8M0FNU`**, **`F8E5M3FNU`**, **`F8E3M4`**, **`F8E4M3`**, **`F8E4M3B11FNUZ`** (`crates/synop-dtype/src/fp8.rs`): Complete 9-variant FP8 family covering NVIDIA Hopper/Ada/Blackwell (`E4M3FN`, `E5M2`), AMD MI300 CDNA3 negative-zero-free formats (`E4M3FNUZ`, `E5M2FNUZ`), OCP MX shared power-of-two scale exponents (`E8M0FNU`), and Graphcore/Gaudi (`E4M3B11FNUZ`).
- **`swar_has_nan_u64`** (`crates/synop-dtype/src/fp8.rs`): Branchless 8-lane SIMD-Within-A-Register (SWAR) NaN detector operating on packed `u64` words (8 FP8 elements per cycle) using bitmask carry-free comparisons, allowing O(1)-branch validation before GPU/NPU dispatch.

---

### 1.3 Compile-Time Typestates, Finite Domains & Hardware DType Guard

**Core Systems Formulation**
IEEE-754 hardware cannot prevent `NaN`/`Inf` generation inside arithmetic units (`0 / 0`, exponent overflow), while synchronous host checks after every kernel stall GPU command queues. SynOP enforces numeric safety across three zero-overhead boundaries:
1. Scalar domain newtypes (`#[repr(transparent)]`, canonicalizing `-0.0 -> +0.0` so `Eq`/`Hash`/`Ord` are total).
2. Tensor phantom typestates (`Unverified` -> `MaskSafe` / `Finite`) coupled with a 4-byte device-side atomic fault latch (`DeviceNumericStatus`) read once per optimizer step.
3. Pre-launch hardware/toolkit/NCCL capability negotiation computing independent compute DType and collective wire DType across single ranks or heterogeneous multi-GPU clusters.

**Object-by-Object Breakdown**
- **`FiniteF32`**, **`FiniteF64`**, **`PositiveF32`**, **`NonNegativeF32`**, **`UnitIntervalF32`**, **`LogProbF32`** (`crates/synop-dtype/src/finite.rs`): `#[repr(transparent)]` 4-byte/8-byte scalar typestates guaranteeing `is_finite()`, `> 0.0`, `>= 0.0`, `[0.0, 1.0]`, and `(-inf, 0.0]` respectively at construction time. Zero memory overhead and canonical `-0.0` normalization.
- **`NonFiniteError`**, **`DomainScalarError`**, **`validate_slice_f32`**, **`validate_slice_f64`** (`crates/synop-dtype/src/finite.rs`): Boundary validators rejecting non-finite scalars at FFI, checkpoint, and configuration entrypoints without panicking.
- **`Access`**, **`Mutable`**, **`Immutable`**, **`MutKey`** (`crates/synop-dtype/src/finite.rs`): Sealed zero-sized phantom capability markers separating read-only views from uniquely mutable buffers at compile time.
- **`DeviceAddr` (`NonZeroU64`) & `NonZeroUsize` allocation invariant** (`crates/synop-hal/src/core/types.rs`): Encodes non-null GPU virtual addresses and strictly positive byte capacities into the HAL type system (`size_of::<Option<DeviceAddr>>() == 8`), preventing null-pointer device launches.
- **`TypedTensor<S>` (`Unverified` / `MaskSafe` / `Finite`) & `DeviceNumericStatus`** (`crates/synop-compute/src/`): Zero-byte phantom state machine distinguishing unverified external inputs, additive-mask tensors legitimately carrying `-Inf`, and strictly finite activations/weights; `DeviceNumericStatus` is a 4-byte device latch recording fault bitmasks and first offending op tag with zero per-op host synchronization.
- **`DTypeCompatibilityResolver`**, **`RuntimeSystemProfile`**, **`DTypeFallbackPolicy`**, **`DTypeConflictReason`**, **`DTypeResolutionReport`** (`crates/synop-dist/src/dtype_compat.rs`): SynOP's concrete Hardware DType Guard layered over `synop_hal::GpuArchProfile` and `NcclApiVTable::version_tuple()`. `resolve_rank` and `resolve_nvfp4` independently validate `resolved_compute` (SM/ROCm/Metal ISA + CUDA/ROCm toolkit version, e.g., CUDA $\ge 11.8$ for FP8, CUDA $\ge 12.8$ + SM100/SM120 for NVFP4) and `resolved_collective_wire` (NCCL $\ge 2.24$ for native FP8 reductions, else safely splitting FP8 compute from BF16/U8 wire). `negotiate_cluster_dtype` computes the cluster-wide lowest common denominator across heterogeneous GPUs, returning `bottleneck_rank`, `GradScaler` recommendation on `BF16 -> F16` fallback, and enforcing `AutoFallback` vs. `StrictError`.

---

### 1.4 Microscaling (OCP MX & Blackwell NVFP4), Weight-Only LLM Quantization, GGUF K/I-Quants & TurboQuant/QJL

**Paper Citations**
- **B. Darvish Rouhani et al. (Microsoft, AMD, Intel, NVIDIA, Qualcomm et al., 2023)**, *"Microscaling Data Formats for Deep Learning"*, `arXiv:2310.10537` (OCP MX Specification v1.0).
- **T. Dettmers, A. Pagnoni, A. Holtzman & L. Zettlemoyer (NeurIPS 2023)**, *"QLoRA: Efficient Finetuning of Quantized LLMs"*, `arXiv:2305.14314`.
- **J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan & S. Han (MLSys 2024)**, *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"*, `arXiv:2306.00978`.
- **E. Frantar, S. Ashkboos, T. Hoefler & D. Alistarh (ICLR 2023)**, *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"*, `arXiv:2210.17323`.
- **S. Ma, H. Wang, L. Ma et al. (Microsoft Research, 2024)**, *"The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"*, `arXiv:2402.17764`.
- **H. Badri & A. Shaji (Mobius Labs, 2023)**, *"Half-Quadratic Quantization of Large Machine Learning Models"* (HQQ).
- **A. Zandieh, M. Daliri & I. Han (AAAI 2025)**, *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*, `arXiv:2406.03482`.
- **A. Zandieh, M. Daliri, M. Hadian & V. Mirrokni (Google Research, 2025)**, *"TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate"*, `arXiv:2504.19874`.
- *(Note: SmoothQuant — Xiao et al., ICML 2023, `arXiv:2211.10438` — is implemented as a read-only calibration probe `ActivationDistributionProbe::compute_channel_equalization` in `synop-inspect`, detailed in Part VIII.)*

**Core Mathematical Formulations**
- **OCP Microscaling (MX)**: Groups $k = 32$ elements sharing one unsigned power-of-two exponent $X = 2^{e_{\text{E8M0}} - 127}$, reconstructing $x_i = X \cdot P_i$ with $P_i \in \{\text{FP4 E2M1}, \text{FP6 E2M3}, \text{FP6 E3M2}, \text{FP8 E4M3}, \text{FP8 E5M2}\}$.
- **Blackwell NVFP4 Two-Level Scaling**: Tightens block size to $k = 16$ FP4 E2M1 elements (8 bytes) paired with a fine-grained `F8E4M3FN` local scale $s_{\text{block}}$ and a coarse FP32 tensor scale $s_{\text{global}}$: $x_i = s_{\text{global}} \cdot s_{\text{block}} \cdot q_i$.
- **NF4 Double Quantization (QLoRA)**: Quantizes standard-normal weights to 16 equal-probability quantile centroids $q_k = \Phi^{-1}\!\left(\frac{k + 0.5}{16}\right)$ (asymmetric around exact zero), then quantizes block scales themselves with dynamic 8-bit floating-point (`BNB_DYNAMIC_FP8_LUT`).
- **BitNet b1.58 Ternary Arithmetic**: Weights $w \in \{-1, 0, +1\}$ ($\log_2 3 \approx 1.585$ bits) replace multiply-accumulate with pure add/subtract: $y = \gamma \sum_{w_i = +1} x_i - \gamma \sum_{w_i = -1} x_i$.
- **TurboQuant + QJL Residual Sketching**: Applies an orthogonal Randomized Hadamard Transform $y = \frac{1}{\sqrt{d}} H D x$ (converting heavy-tailed coordinates into near-Gaussian i.i.d. entries), performs scalar Lloyd-Max MSE quantization $\hat{y}$, and stores a 1-bit Johnson-Lindenstrauss residual sketch $s = \mathrm{sign}(S (y - \hat{y}))$ yielding an unbiased inner-product estimator:
$$
\langle q, x \rangle \approx \langle \tilde{q}, \hat{y} \rangle + \sqrt{\frac{\pi}{2}} \frac{\|y - \hat{y}\|_2}{d} \langle S \tilde{q}, s \rangle.
$$

**Object-by-Object Breakdown**
- **`QuantScheme`**, **`QuantBlockSpec`**, **`ScaleGranularity`**, **`ScaleStorageMode`**, **`QuantCodecPair`**, **`QuantBlockRegistry`** (`crates/synop-dtype/src/quant/spec.rs`): Registry unifying **26 built-in `QuantScheme` variants** behind the object-safe `QuantCodecPair` trait (`encode_from_f32`, `decode_to_f32`, `block_elements`, `required_dst_bytes`, `required_scale_f32s`), enabling downstream crates (`synop-compute`, `synop-inspect`, `synop-io`) to operate polymorphically across all quantization schemes.
- **`Mxfp4Codec`**, **`Mxfp6E2M3Codec`**, **`Mxfp6E3M2Codec`**, **`Mxfp8E4M3Codec`**, **`Mxfp8E5M2Codec`** (`crates/synop-dtype/src/quant/microscaling/mxfp.rs`): Exact OCP MX v1.0 32-element block encoders/decoders with E8M0 shared exponent selection (`floor(log2(max_abs)) - max_normal_exp`), bit-exact 6-bit packing (4 elements / 3 bytes), and rounding mode plumbing.
- **`Nvfp4TwoLevelCodec`** (`crates/synop-dtype/src/quant/microscaling/nvfp4.rs`): Blackwell-native 16-element FP4 E2M1 codec (8 payload bytes + 1 `F8E4M3FN` local scale per block + 1 global `f32` tensor scale) designed to match SM100/SM120 `tcgen05` block-scaled MMA layout.
- **`Nf4DoubleQuantCodec`** (`crates/synop-dtype/src/quant/weight_only/nf4.rs`): Implements QLoRA NF4 using exact `NF4_LUT: [f32; 16]` and `BNB_DYNAMIC_FP8_LUT: [f32; 256]` for double-quantized absmax scales.
- **`AwqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/awq.rs`): Exact AutoAWQ INT4 8-in-1 `u32` packing/unpacking following the interleaved `PACK_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]` / `UNPACK_ORDER` bit permutation for warp-friendly dequantization.
- **`GptqInt4Codec`** (`crates/synop-dtype/src/quant/weight_only/gptq.rs`): Supports both GPTQ v1 (`zero_point + 1` bias convention) and v2 (`zero_point`) packed `u32` weights plus `decode_matrix_with_g_idx` for activation-order (`desc_act`) group-index permutations.
- **`BitNet158Codec`** (`crates/synop-dtype/src/quant/weight_only/bitnet.rs`): Encodes ternary weights $\{-1, 0, +1\}$ in 2-bit packed words and `interleaved_i2s` (`bitnet.cpp` compatible layout), featuring `dot_f32_add_only` (zero floating-point multiplications) with a SWAR `0b11` forbidden-state guard preventing invalid 2-bit patterns from corrupting accumulation.
- **`BnbFp4Codec`**, **`HqqInt4Codec`**, **`HqqInt2Codec`** (`crates/synop-dtype/src/quant/extended_llm.rs`): BitsAndBytes FP4 E2M1 weight-only codec and Half-Quadratic Quantization (HQQ) 4-bit / 2-bit groupwise asymmetric codecs with closed-form $\ell_p$-norm zero-point solving.
- **GGUF Block Codecs (`GgufBlockCodec`, `GgufScaleUnpacker`, `GgufQ4_0Block`, `GgufQ8_0Block`, `GgufQ4KBlock`, `GgufQ5KBlock`, `GgufQ6KBlock`, `GgufIq2XxsBlock`, `GgufIq4NlBlock`, `GgufQ4_1Codec`, `GgufQ2KCodec`, `GgufQ3KCodec`, `GgufIq4XsCodec`, `GgufIq3XxsCodec`, `GgufIq1SCodec`)** (`crates/synop-dtype/src/quant/gguf/`): Pure-Rust binary-layout-compatible decoders/encoders for llama.cpp GGUF legacy blocks (32-elem `Q4_0`/`Q4_1`/`Q8_0`), 256-element super-block K-quants (`Q2_K`–`Q6_K` with 6-bit packed scale/min unpacking in `GgufScaleUnpacker`), and importance-matrix I-quants (`IQ1_S`, `IQ2_XXS` with E8 lattice grid lookup, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`).
- **`TurboQuantBits`**, **`TurboQuantCodec`**, **`TurboQuantVector`**, **`rht_forward_inplace`**, **`rht_inverse_inplace`**, **`quantize_mse_into`**, **`dequantize_mse_into`**, **`qjl_sketch_residual_into`**, **`qjl_residual_inner_product`** (`crates/synop-dtype/src/turboquant.rs`): Complete zero-allocation `#![no_std]` TurboQuant + QJL vector quantization stack supporting 1/2/3/4-bit MSE codebooks, in-place $O(d \log d)$ power-of-two Randomized Hadamard Transform (seeded by `PhiloxRng`), and 1-bit QJL inner-product bias correction for KV-cache compression.

---

### 1.5 Counter-Based Parallel PRNG, Bit-Packed Spikes & Surrogate Gradients

**Paper Citations**
- **J. K. Salmon, M. A. Moraes, R. O. Dror & D. E. Shaw (SC11 Best Paper, 2011)**, *"Parallel Random Numbers: As Easy as 1, 2, 3"*, *Proceedings of SC11*.
- **D. Lemire (ACM TOMACS 2019)**, *"Fast Random Integer Generation in an Interval"*, `arXiv:1805.10941`.
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE Signal Processing Magazine 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.

**Core Mathematical Formulation**
Philox4x32-10 is a stateless counter-based bijection $E_k(c): \mathbb{Z}_{2^{32}}^4 \to \mathbb{Z}_{2^{32}}^4$ iterating 10 Feistel-like multiply-high/multiply-low S-box rounds with Weyl key increments $(W_0 = \texttt{0x9E3779B9}, W_1 = \texttt{0xBB67AE85})$ and multipliers $(M_0 = \texttt{0xD2511F53}, M_1 = \texttt{0xCD9E8D57})$. Because outputs depend purely on `(key, counter)`, thread $t$ on any CPU core or CUDA warp computes identical pseudorandom streams in $O(1)$ without lock contention or state divergence.

Lemire's nearly-divisionless algorithm maps uniform $x \in [0, 2^{32})$ onto $[0, s)$ without modulo bias using one `u64` widening multiply $m = x \cdot s$ and a single rejection threshold $t = (-s) \bmod s$.

**Object-by-Object Breakdown**
- **`Philox4x32`**, **`PhiloxKey`**, **`PhiloxRng`**, **`RngDomain`**, **`fnv1a_64`** (`crates/synop-dtype/src/rng.rs`): Pure-Rust Philox4x32-10 engine with 13 typed `RngDomain` separation tags (preventing accidental correlation between dropout, init, randomized SVD, Hutchinson probes, stochastic rounding, and RL rollouts), deterministic hierarchical `.fork(substream_id)` via FNV-1a 64-bit domain mixing, Lemire debiased bounded integers, Box-Muller `f32`/`f64` Gaussians, and exact Rademacher $\pm 1$ draws.
- **`BitPackedWord`**, **`ActiveBitIter`**, **`BitPackedSliceCodec`** (`crates/synop-dtype/src/bitpacked.rs`): 64-bit bit-packed binary spike word (`u64`) achieving $32\times$ memory compression over `f32` activations; `ActiveBitIter` iterates strictly over set bits via `trailing_zeros()` + Brian Kernighan bit clearing (`word &= word - 1`), turning sparse SNN matrix multiplies into event-driven $O(\text{nnz})$ additions.
- **`SurrogateKind`**, **`SurrogateParams`**, **`SurrogateEvaluator`** (`crates/synop-dtype/src/bitpacked.rs`): 16-byte `#[repr(C)]` FFI-safe surrogate gradient descriptor supporting 6 smooth pseudo-derivatives of the Heaviside step function (`FastSigmoid`, `Arctan`, `PiecewiseLinear`, `Gaussian`, `MultiGaussian`, `SuperSpike`) shared across CPU and CUDA NVRTC SNN backward passes.

---

## Part II: Pure Mathematical Foundations, Manifolds, Lie Groups, Probability & Differential Operators

Primary crate: `crates/synop-math/src/` (`#![forbid(unsafe_code)]`, zero external mathematical dependencies).

### 2.1 Simplex Projection, Riemannian Manifolds, Lie Groups & Analytic Integration

**Paper Citation**
- **J. C. Duchi, S. Shalev-Shwartz, Y. Singer & T. D. Chandra (ICML 2008)**, *"Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions"*, *Proceedings of ICML 2008*.

**Core Mathematical Formulations**
- **Euclidean Projection onto the Probability Simplex $\Delta^{n-1}$ (Duchi et al. 2008)**: Sort $u_1 \ge \dots \ge u_n$, locate $\rho = \max\{j : u_j - \frac{1}{j}(\sum_{i=1}^j u_i - 1) > 0\}$, set $\theta = \frac{1}{\rho}(\sum_{i=1}^\rho u_i - 1)$, and project $w_i = \max(v_i - \theta, 0)$.
- **Poincaré Ball Model $\mathbb{D}_c^n$**: Conformal metric $g_x = \lambda_x^2 I$ with $\lambda_x = \frac{2}{1 - c\|x\|^2}$, Möbius addition $x \oplus_c y$, exponential map $\exp_x^c(v)$, logarithmic map $\log_x^c(y)$, and hyperbolic distance $d_c(x, y) = \frac{2}{\sqrt{c}} \operatorname{atanh}(\sqrt{c}\|-x \oplus_c y\|)$.
- **Riemannian Curvature**: Christoffel symbols of the second kind $\Gamma^k_{ij} = \frac{1}{2} g^{kl}(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij})$, Riemann tensor $R^l_{ijk} = \partial_j \Gamma^l_{ik} - \partial_k \Gamma^l_{ij} + \Gamma^m_{ik}\Gamma^l_{mj} - \Gamma^m_{ij}\Gamma^l_{mk}$, Ricci tensor $R_{ik} = R^j_{ijk}$, scalar curvature $R = g^{ik} R_{ik}$, and sectional curvature $K(u, v)$.
- **Lie Groups $\mathrm{SO}(3)$ & $\mathrm{SE}(3)$**: Rodrigues exponential map $\exp([\omega]_\times) = I + \frac{\sin\theta}{\theta}[\omega]_\times + \frac{1-\cos\theta}{\theta^2}[\omega]_\times^2$ with Taylor series fallback as $\theta \to 0$ eliminating $0/0$ singularity, plus closed-form left Jacobian $V(\omega)$ for rigid-body twists in $\mathfrak{se}(3)$.

**Object-by-Object Breakdown**
- **`Manifold`** (`crates/synop-math/src/geometry/manifolds.rs`): Unified projection/retraction enum covering `Euclidean`, `Sphere` ($S^{n-1}$ projection & geodesic exp/log), `Simplex` (Duchi et al. 2008 exact Euclidean projection), and `Birkhoff` (doubly stochastic polytope via stabilized Sinkhorn-Knopp iterative scaling).
- **`PoincareBall`** (`crates/synop-math/src/geometry/manifolds.rs`): Curvature-parameterized hyperbolic manifold ($c > 0$) with boundary clamping $\|x\| \le (1 - \varepsilon)/\sqrt{c}$ guarding `atanh` divergence, Möbius addition, Riemannian gradient rescaling $\nabla_R = \lambda_x^{-2} \nabla_E$, and parallel transport.
- **`StiefelManifold`** (`crates/synop-math/src/geometry/manifolds.rs`): Orthonormal frame manifold $\mathrm{St}(n, p) = \{X \in \mathbb{R}^{n \times p} : X^T X = I_p\}$ supporting tangent-space projection $P_X(Z) = Z - X \operatorname{sym}(X^T Z)$ and QR/Cayley retraction.
- **`MetricTensor`**, **`christoffel_symbols`**, **`riemann_curvature_tensor`**, **`ricci_and_scalar_curvature`**, **`sectional_curvature`** (`crates/synop-math/src/geometry/manifolds.rs`): Finite-difference / analytic tensor calculus primitives computing local differential-geometric invariants in FP64 with symmetry verification.
- **`SO3`**, **`SE3`** (`crates/synop-math/src/algebra/lie_groups.rs`): 3D rotation and rigid-body transformation Lie groups implementing `exp`, `log`, `hat`, `vee`, `adjoint`, `compose`, and `inverse` with small-angle Taylor series guards ($\theta < 10^{-6}$) for robotics, SE(3)-equivariant networks, and pose optimization.
- **`ModRing`**, **`PrimeField`** (`crates/synop-math/src/algebra/`): Exact modular ring and prime-field arithmetic ($p$-prime inversion via extended Euclidean algorithm) for algebraic coding, discrete Fourier transforms, and cryptographic/combinatorial kernels.
- **`QuadratureRule`**, **`AnalysisEngine`**, **`CalculusMeta`**, **`CalculusOpKind`**, **`DifferentialTransform`**, **`Differential`** (`crates/synop-math/src/calculus.rs`): Pure-Rust numerical calculus engine offering `QuadratureRule::{Trapezoid, Simpson, GaussLegendre4}`, `AnalysisEngine::{integrate_1d, integrate_tensor, ode_solve_rk4}`, and composable differential operator metadata (`DifferentialTransform`, `Differential`) cleanly bridging symbolic calculus with tensor dispatch.
- **`MathSpace`**, **`MathEngine`**, **`MathBridge`**, **`MathTensor`**, **`AnalyticScope`**, **`MathDomainController`** (`crates/synop-math/src/`): Domain control plane isolating mathematical operator composition and analytic scopes from raw compute buffers while guaranteeing zero host-copy round-trips where device backends apply.

---

### 2.2 Special Functions, Probability Distributions & Information Theory

**Core Mathematical Formulations**
- **Log-Gamma**: 9-term Lanczos approximation ($g = 7$) achieving near-FP64 machine epsilon ($\approx 10^{-15}$) across $\mathbb{R}_{>0}$ with reflection formula for continuation.
- **Error Function $\operatorname{erf}(x)$**: Maclaurin power series for $|x| < 1.5$ smoothly stitched to Lentz's modified continued fraction for $\operatorname{erfc}(x)$ at $|x| \ge 1.5$, preventing catastrophic alternating-series cancellation in the tails.
- **1D Wasserstein Distance**: Exact order-statistic optimal transport $W_1(p, q) = \int_{-\infty}^{\infty} |F_p(x) - F_q(x)|\,dx$ computed in $O(n \log n)$ via sorted empirical CDFs.

**Object-by-Object Breakdown**
- **`ln_gamma`**, **`digamma`**, **`erf_f64`** (`crates/synop-math/src/probability/distributions.rs`): Pure-Rust FP64 special functions without `libm` dependency, employing Lanczos 9-term coefficients (`ln_gamma`), recurrence shifting + asymptotic Bernoulli expansion (`digamma`), and hybrid series/Lentz CF (`erf_f64`).
- **`Categorical`**, **`Normal`**, **`Dirichlet`** (`crates/synop-math/src/probability/distributions.rs`): Differentiable probability distributions providing log-prob, entropy, KL divergence, and Philox-seeded reparameterized sampling (`Normal::rsample`, `Dirichlet` via Marsaglia-Tsang Gamma draws).
- **`shannon_entropy`**, **`cross_entropy`**, **`kl_divergence`**, **`js_divergence`**, **`wasserstein_1d`**, **`mutual_information_2d`** (`crates/synop-math/src/probability/information.rs`): Numerically stabilized information-theoretic functionals clamping zero-probability terms ($0 \log 0 = 0$) and computing bounded Jensen-Shannon divergence in $[0, \ln 2]$.

---

## Part III: Exact, Krylov, Randomized Spectral Linear Algebra & Sparse/Spatial Primitives

Primary crate: `crates/synop-tensor/src/linalg/` and `crates/synop-tensor/src/sparse_spatial/`.

### 3.1 Exact Decompositions, Matrix Functions & cuSOLVER Runtime Binding

**Paper Citation**
- **N. J. Higham (SIAM J. Matrix Anal. Appl. 2005 / SIAM Review 2009)**, *"The Scaling and Squaring Method for the Matrix Exponential Revisited"*, *SIAM J. Matrix Anal. Appl.* 26(4):1179–1193 (2005).

**Core Mathematical Formulation**
Higham (2005) computes $\exp(A)$ via scaling $B = 2^{-s} A$ with $s = \max(0, \lceil \log_2(\|A\|_1 / \theta_{13}) \rceil)$ where $\theta_{13} = 5.371920351148152$, evaluating the diagonal Padé $[13/13]$ approximant $r_{13}(B) = (V - U)^{-1}(V + U)$ using only 6 matrix multiplications ($B_2 = B^2, B_4 = B_2^2, B_6 = B_2 B_4$), followed by $s$ repeated squarings $R \leftarrow R^2$. This guarantees backward error bounded by $u = 2^{-53}$ in FP64 without overscaling.

**Object-by-Object Breakdown**
- **`ExactDecompositionEngine`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs` & `matrix_functions.rs`): Comprehensive dense linear algebra suite providing `cholesky` (SPD check), `lu` (partial pivoting), `qr` (Householder reflections), `eigh` (cyclic Jacobi / tridiagonal symmetric eigen), `svd` (two-sided Jacobi / Golub-Kahan), `triangular_solve`, `solve`, `inv`, `pinv` (SVD Moore-Penrose with relative cutoff), `slogdet`, `det`, `matrix_norm`, `nuclear_norm`, `cond`, batched variants (`batched_cholesky`, `batched_solve`, `batched_svd`, `batched_eigh`), **`matrix_exp`** (Higham 2005 Padé `[13/13]` with exact `THETA_13 = 5.371920351148152`), **`matrix_sqrt_spd`** (spectral $Q \Lambda^{1/2} Q^T$ with eigenvalue clamping), and **`newton_schulz_orthogonalize`** ($X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k)$ polar factor).
- **`SvdResult`**, **`QrResult`**, **`EighResult`**, **`LuResult`** (`crates/synop-tensor/src/linalg/exact/decompositions.rs`): Typed factor containers guaranteeing dimensional invariants and pivot sign preservation.
- **`LinalgBackend`**, **`LinalgBackendRegistry`**, **`CpuLinalgBackend`**, **`CudaLinalgBackend`**, **`CusolverDnVTable`**, **`CudaSolverHandle`** (`crates/synop-tensor/src/linalg/`): Pluggable backend registry pairing pure-Rust FP64 `CpuLinalgBackend` with `CudaLinalgBackend`, which dynamically loads `libcusolver.so.11` at runtime via `synop_hal::pal::DynamicLib` (`dlopen`/`LoadLibrary`, zero compile-time `-lcusolver` link dependency) and wraps `cusolverDnHandle_t` in RAII `CudaSolverHandle` for safe drop.

---

### 3.2 Matrix-Free Krylov Solvers & GPU-Resident NVRTC Primitives

**Paper Citations**
- **M. R. Hestenes & E. Stiefel (1952)**, *"Methods of Conjugate Gradients for Solving Linear Systems"*, *Journal of Research of the National Bureau of Standards*, 49(6):409–436.
- **Y. Saad & M. H. Schultz (1986)**, *"GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems"*, *SIAM J. Sci. Stat. Comput.*, 7(3):856–869.
- **C. Lanczos (1950)**, *"An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators"*, *Journal of Research of the National Bureau of Standards*, 45(4):255–282.

**Core Mathematical Formulation**
Given an implicit linear operator $A: \mathbb{R}^n \to \mathbb{R}^n$ accessible only through matrix-vector products $v \mapsto Av$, Krylov methods minimize residuals over $\mathcal{K}_m(A, r_0) = \operatorname{span}\{r_0, A r_0, \dots, A^{m-1} r_0\}$:
- **CG / PCG**: Exploits $A$-conjugacy for SPD systems ($A = A^T \succ 0$) in $O(1)$ vector storage.
- **GMRES($m$)**: Builds an Arnoldi orthonormal basis $A V_m = V_{m+1} \bar{H}_m$ via **two-pass Modified Gram-Schmidt (MGS2)** for loss-of-orthogonality immunity, solving $\min_y \|\beta e_1 - \bar{H}_m y\|_2$ progressively via plane Givens rotations.
- **MINRES**: Reduces symmetric indefinite systems to a tridiagonal Lanczos recurrence solved via incremental Givens QR factorization.

**Object-by-Object Breakdown**
- **`LinearOperator`**, **`DenseLinearOperator`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`): Matrix-free operator abstraction (`matvec`, `dim`) implemented uniformly by `DenseLinearOperator`, sparse `CsrMatrix`, and second-order autograd `HvpLinearOperator`.
- **`KrylovIterativeSolver`** (`crates/synop-tensor/src/linalg/exact/krylov.rs`): Implements **`solve_cg`** (SPD), **`solve_pcg`** (preconditioned CG), **`solve_gmres`** (restarted GMRES with double MGS re-orthogonalization + Givens rotations), **`solve_bicgstab`** (non-symmetric stabilized bi-conjugate gradient), and **`solve_minres`** (symmetric indefinite Lanczos + Givens) with explicit residual tolerances and breakdown guards.
- **`gpu_axpy_f32`**, **`gpu_axpby_f32`**, **`gpu_sub_f32`**, **`gpu_scale_copy_f32`**, **`gpu_lincomb3_f32`**, **`gpu_dot_f32`** (`crates/synop-tensor/src/linalg/gpu_krylov.rs`): NVRTC-compiled CUDA vector kernels executing Krylov updates entirely on device VRAM without PCIe round-trips; `gpu_dot_f32` performs warp-shuffle + shared-memory tree reduction into FP32/FP64 accumulators.

---

### 3.3 Randomized Spectral Linear Algebra & Stochastic Trace Estimation

**Paper Citations**
- **N. Halko, P.-G. Martinsson & J. A. Tropp (SIAM Review 2011)**, *"Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions"*, `arXiv:0909.4061`, DOI `10.1137/090771806`.
- **M. F. Hutchinson (1990)**, *"A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines"*, *Communications in Statistics — Simulation and Computation*, 19(2):433–450.

**Core Mathematical Formulations**
- **Randomized Range Finder + Power Subspace Iteration (Halko et al., Algorithm 4.4 / 5.1)**: Draw Gaussian sketch $\Omega \in \mathbb{R}^{n \times (k + p)}$ ($p$ oversampling vectors), form $Y = (A A^T)^q A \Omega$ with QR re-orthonormalization at every power step $q$ (preventing singular-value underflow), project $B = Q^T A \in \mathbb{R}^{(k+p) \times n}$, and take exact SVD of the tiny matrix $B = \tilde{U} \Sigma V^T \implies A \approx (Q \tilde{U}) \Sigma V^T$.
- **Hutchinson Trace Estimator**: For Rademacher vectors $z_i \in \{-1, +1\}^n$ ($\mathbb{E}[z z^T] = I$ with minimal variance among zero-mean unit-variance probes), $\operatorname{tr}(A) = \mathbb{E}[z^T A z] \approx \frac{1}{m} \sum_{i=1}^m z_i^T A z_i$.

**Object-by-Object Breakdown**
- **`RandomizedSpectralEngine`** (`crates/synop-tensor/src/linalg/randomized.rs`): Deterministic `PhiloxRng`-seeded randomized spectral engine implementing:
  - `randomized_svd`: Halko-Martinsson-Tropp range finder with power iterations + intermediate QR stabilization + truncated SVD.
  - `randomized_eigh`: Randomized symmetric eigendecomposition via Rayleigh-Ritz projection $H = Q^T A Q$.
  - `hutchinson_trace`: Matrix-free Rademacher stochastic trace estimator operating directly on any `LinearOperator`.

---

### 3.4 Sparse Matrices & Spatial / Scatter Primitives

**Object-by-Object Breakdown**
- **`CooMatrix`**, **`CsrMatrix`**, **`CsrDeviceBuffers`** (`crates/synop-tensor/src/sparse_spatial/sparse.rs`): Coordinate (COO) and Compressed Sparse Row (CSR) sparse linear algebra containers supporting coalescing/deduplication, `spmm` (sparse-dense matrix multiply), `impl LinearOperator for CsrMatrix` (plugging directly into `KrylovIterativeSolver`), and `CsrDeviceBuffers` for zero-copy GPU-resident sparse topology uploads.
- **`KnnResult`**, **`knn_search`**, **`radius_search`**, **`ScatterReduceOp`**, **`scatter_reduce`**, **`scatter_softmax`** (`crates/synop-tensor/src/sparse_spatial/spatial.rs`): Point-cloud & geometric graph construction (`knn_search`, `radius_search`) paired with numerically stabilized segmented scatter reductions (`Sum`, `Mean`, `Max`, `Min`, and log-sum-exp stabilized `scatter_softmax`) forming the computational backbone for all GNN layers in `synop-nn`.

---

## Part IV: Dual-Mode Autograd, Static SSA Compiler, General DAG Fusion, Gradient Checkpointing & Tiered JIT

Primary crates: `crates/synop-math/src/{tape,forward_dual}.rs` and `crates/synop-graph/src/` (`#![forbid(unsafe_code)]`).

### 4.1 Eager Reverse-Mode Tape, Forward-Mode Taylor Jets & Implicit Differentiation

**Core Mathematical Formulations**
- **Reverse-Mode VJP**: Given $y = f(x)$, records minimal primal snapshots on a linear arena tape and propagates adjoints $\bar{x} = J_f(x)^T \bar{y}$ in reverse topological order in $O(1)$ passes per scalar loss.
- **Forward-Mode Arbitrary-Order Dual / Taylor Jets**: Propagates truncated polynomials $x(\varepsilon) = \sum_{k=0}^K \frac{x^{(k)}}{k!} \varepsilon^k \pmod{\varepsilon^{K+1}}$ through arithmetic rules, enabling exact directional derivatives $D_v^k f(x)$, Jacobian-vector products (JVPs), and matrix-free **Forward-over-Reverse Hessian-Vector Products** $H(x) v = \nabla_x (\nabla_x f(x) \cdot v)$ without ever materializing $H \in \mathbb{R}^{n \times n}$.

**Object-by-Object Breakdown**
- **`Tape`**, **`TrackedTensor`**, **`GradStore`**, **`NodeId`**, **`BoundaryVjpFn`** (`crates/synop-math/src/tape/mod.rs`): Eager reverse-mode autograd arena storing compact `NodeId` edges and custom `BoundaryVjpFn` closures (allowing implicit layers, SNN surrogates, and fused CUDA kernels to register exact analytic backward rules without polluting the op enum).
- **`DiffLevelId`**, **`ForwardDualGuard`**, **`DualTensor`**, **`jvp`**, **`kth_directional_derivative`**, **`HvpLinearOperator`** (`crates/synop-math/src/forward_dual.rs`):
  - `DiffLevelId`: 4-byte `NonZeroU32` perturbation tag preventing perturbation confusion across nested higher-order differentiation.
  - `ForwardDualGuard`: 12-byte `#[repr(C)]`, `!Send + !Sync` RAII scope guard enforcing `MAX_NESTING_DEPTH = 32` for nested forward-mode levels on the calling thread.
  - `DualTensor`: Arbitrary-order truncated Taylor jet supporting `jvp` and `kth_directional_derivative`.
  - `HvpLinearOperator`: Implements `synop_tensor::linalg::LinearOperator`, directly feeding Hessian-vector products into `KrylovIterativeSolver` (Newton-CG) and `RandomizedSpectralEngine` / `HessianSpectrumProbe`.

---

### 4.2 Static SSA IR, Gradient Checkpointing, General DAG Fusion & Tiered JIT

**Paper Citation**
- **T. Chen, B. Xu, C. Zhang & C. Guestrin (2016)**, *"Training Deep Nets with Sublinear Memory Cost"*, `arXiv:1604.06174`.

**Core Mathematical & Compiler Formulation**
Standard reverse-mode AD stores all $L$ layer activations ($O(L)$ memory). Partitioning a computation graph into $\sqrt{L}$ checkpoint segments discards internal activations during forward execution and rematerializes each segment on demand during backward execution, reducing peak activation memory to $O(\sqrt{L})$ at the cost of one additional forward evaluation per segment. Critically, any Common Subexpression Elimination (CSE) pass MUST respect rematerialization boundaries; merging a recomputed node back into the original forward value silently undoes the memory savings.

**Object-by-Object Breakdown**
- **`IrGraph`**, **`IrNode`**, **`IrOp`**, **`ValueId`**, **`NodeId`**, **`ValueMeta`**, **`GraphBuilder`**, **`GraphTracer`**, **`TracedTensor`** (`crates/synop-graph/src/ir.rs` & `tracer.rs`): Static Single Assignment (SSA) graph IR where every `IrNode` carries `checkpoint_group: Option<u32>` and `remat_epoch: u32`. `GraphTracer` and `TracedTensor` capture imperative Rust/Python model traces including `checkpoint` scopes directly into canonical SSA graphs.
- **`GradGraphResult`**, **`build_mse_backward_graph`**, **`build_ce_backward_graph`** (`crates/synop-graph/src/autodiff.rs`): Graph-level reverse-mode differentiation transforming a forward `IrGraph` into a joint forward+backward SSA graph with automatic segment rematerialization (assigning fresh `remat_epoch` values to recomputed checkpoint segments).
- **`dce_pass`**, **`cse_pass`**, **`fusion_pass`**, **`general_fusion_pass`**, **`FusedRegionIr`**, **`FusedRegionKind`**, **`FusedMicroOp`**, **`FusionPolicy`**, **`GeneralFusionReport`**, **`optimize_graph`**, **`optimize_graph_general`**, **`PassReport`** (`crates/synop-graph/src/passes.rs` & `fusion/mod.rs`):
  - `cse_pass`: **Epoch-scoped** CSE (`(op, inputs, remat_epoch)` key) guaranteeing checkpoint-rematerialized nodes are never illegally merged back into forward activations.
  - `fusion_pass`: Pattern fusion for canonical Transformer motifs (`FusedAddRmsNorm`, `FusedBiasAct`).
  - `general_fusion_pass`: Arbitrary-DAG multi-op region fusion lowering acyclic elementwise/reduction subgraphs into `FusedRegionIr` (`Elementwise1D`, `Elementwise2D`, `RowRmsNormFused`) expressed as flat `FusedMicroOp` programs governed by `FusionPolicy` register/shared-memory budgets.
- **`MemoryPlanner`**, **`MemoryPlan`**, **`SlotSpec`**, **`StorageLoc`** (`crates/synop-graph/src/passes.rs`): Static liveness-interval buffer reuse planner assigning disjoint SSA lifetimes to shared device/host memory slots (`StorageLoc`), minimizing peak VRAM allocation before execution.
- **`GraphExecutor`**, **`PointsToAliasDb`**, **`GuardKey7Layer`**, **`SymbolicGuardCache`**, **`SynopModelContainer`** (`crates/synop-graph/src/`):
  - `GraphExecutor`: Captures and replays whole static subgraphs as single CUDA Graphs (`CUgraphExec`), eliminating host launch overhead.
  - `PointsToAliasDb`: Static alias analysis preventing unsafe in-place buffer reuse.
  - `GuardKey7Layer` & `SymbolicGuardCache`: 7-dimension specialization guard (shape signature, strides, dtype, device, layout, aliasing, symbolic constraints) caching compiled artifacts with zero false hits.
  - `SynopModelContainer`: Binary AOT package container (`SYNPAOT3` magic header) bundling serialized IR, memory plans, and compiled device binaries for zero-compiler-overhead deployment.
- **`SymEngine`**, **`SymVarId`**, **`SymExpr`**, **`SymConstraint`**, **`SymbolicJitExecutor`** (`crates/synop-graph/src/`): Symbolic integer algebra engine (`SymVarId` / `SymExpr` / `SymConstraint`) enabling dynamic batch/sequence dimensions without recompiling per shape.
- **`TieredJitEngine`**, **`JitTier`**, **`LoopedGraphRunner`**, **`CpuJitKernelCache`**, **`emit_x86_64_avx2_kernel`**, **`CodegenRegistry`**, **`CodegenTarget`**, **`verify_spirv_binary`** (`crates/synop-graph/src/tiered_jit.rs`): Multi-tier compilation pipeline escalating hot graphs from eager interpretation through symbolic fused execution to native codegen (`emit_x86_64_avx2_kernel` on x86-64 CPUs, CUDA NVRTC PTX, and validated SPIR-V binaries via `verify_spirv_binary`), plus `LoopedGraphRunner` for fixed-depth / recurrent looped-model graph replay.

---

## Part V: Device-Resident & Offloaded Optimizers, Safety Gates & Learning Rate Schedulers

Primary crate: `crates/synop-math/src/optim/` and `crates/synop-math/src/scheduler.rs`.

### 5.1 Core First-Order, Adaptive, Orthogonalized & Second-Order Optimizers

**Paper Citations**
- **I. Loshchilov & F. Hutter (ICLR 2019)**, *"Decoupled Weight Decay Regularization"*, `arXiv:1711.05101`.
- **K. Jordan et al. (2024) & J. Liu, J. Su, X. Yao et al. (Moonshot AI, 2025)**, *"Muon is Scalable for LLM Training"*, `arXiv:2502.16982`.
- **X. Chen, C. Liang, D. Huang, E. Real, K. Wang, Y. Liu, H. Pham, X. Dong, T. Luong, C.-J. Hsieh, Y. Lu & Q. V. Le (NeurIPS 2023)**, *"Symbolic Discovery of Optimization Algorithms"* (Lion), `arXiv:2302.06675`.
- **N. Shazeer & M. Stern (ICML 2018)**, *"Adafactor: Adaptive Learning Rates with Sublinear Memory Cost"*, `arXiv:1804.04235`.
- **D. C. Liu & J. Nocedal (1989)**, *"On the limited memory BFGS method for large scale optimization"*, *Mathematical Programming*, 45:503–528.
- **P. Foret, A. Kleiner, H. Mobahi & B. Neyshabur (ICLR 2021)**, *"Sharpness-Aware Minimization for Efficiently Improving Generalization"* (SAM), `arXiv:2010.01412`.
- **J. Kwon, J. Kim, H. Park & I. K. Choi (ICML 2021)**, *"ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks"*, `arXiv:2102.11600`.
- **J. Ren, S. Rajbhandari, R. Yazdani Aminabadi, O. Ruwase, S. Yang, M. Zhang, D. Li & Y. He (USENIX ATC 2021)**, *"ZeRO-Offload: Democratizing Billion-Scale Model Training"*, `arXiv:2101.06840`.
- *Comparative Literature Positioning (No Separate Standalone Struct)*: **V. Gupta, T. Koren & Y. Singer (ICML 2018)**, *"Shampoo: Preconditioned Stochastic Tensor Optimization"*, `arXiv:1802.09568`; **N. Vyas et al. (ICLR 2025)**, *"SOAP: Improving and Stabilizing Shampoo using Adam"*, `arXiv:2409.11321`; **A. Defazio et al. (NeurIPS 2024)**, *"The Road Less Scheduled"* (Schedule-Free), `arXiv:2405.15682`.

**Core Mathematical Formulations**
- **AdamW (Loshchilov & Hutter 2019)**: Decouples weight decay from adaptive preconditioning:
$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \quad \theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}.
$$
- **Muon + Quintic Newton-Schulz & Moonshot RMS Scaling (Jordan 2024; Liu et al. 2025)**: Orthogonalizes 2D hidden-matrix momentum $B_t = \mu B_{t-1} + g_t$ toward its polar factor $U V^T$ via 5 quintic iterations:
$$
X_0 = \frac{B_t}{\|B_t\|_F + \varepsilon}, \quad X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k
$$
with optimal slope coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$, followed by decoupled weight decay and Moonshot/Kimi aspect-ratio RMS matching $\eta_{\text{eff}} = \eta \cdot 0.2 \sqrt{\max(m, n)}$ so hyperparameter transfer holds across width/depth scaling (1D/embedding parameters route to AdamW).
- **Lion (Chen et al. 2023)**: Single-momentum sign update halving optimizer state memory: $u_t = \operatorname{sign}(\beta_1 m_{t-1} + (1 - \beta_1) g_t)$, $m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t$, $\theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta u_t$.
- **Adafactor (Shazeer & Stern 2018)**: Replaces $O(mn)$ second-moment matrix $V$ with rank-1 row/column factor vectors $R \in \mathbb{R}^m, C \in \mathbb{R}^n$: $\hat{V}_{ij} = R_i C_j / (\mathbf{1}^T R)$, reducing state memory to $O(m + n)$ with update-RMS clipping.
- **SAM / ASAM (Foret et al. 2021; Kwon et al. 2021)**: Solves minimax sharpness objective $\min_\theta \max_{\|\epsilon\|_2 \le \rho} \mathcal{L}(\theta + \epsilon)$ via two-step perturbation $\epsilon = \rho \frac{T_\theta^2 \nabla \mathcal{L}(\theta)}{\|T_\theta \nabla \mathcal{L}(\theta)\|_2}$ ($T_\theta = I$ for SAM, $T_\theta = \operatorname{diag}(|\theta|)$ for scale-invariant ASAM).
- **L-BFGS (Liu & Nocedal 1989)**: Two-loop recursion reconstructing $H_k \nabla f_k$ from the last $m$ curvature pairs $(s_i, y_i)$ with Armijo backtracking line search and curvature guard $s_i^T y_i > 0$.

**Object-by-Object Breakdown**
- **`Optimizer`**, **`ParamGroup`**, **`OptimizerStateDict`** (`crates/synop-math/src/optim/mod.rs`): Unified trait defining `step`, **`step_verified(&mut self, verified: VerifiedGrads<'_>)`**, per-group hyperparameter overrides (`ParamGroup`), and checkpointable `OptimizerStateDict`.
- **`Sgd`**, **`Adam`**, **`AdamW`**, **`Rmsprop`**, **`Adagrad`**, **`Adadelta`**, **`NAdam`**, **`RAdam`** (`crates/synop-math/src/optim/sgd_adam.rs`): Full family of classic and rectified adaptive first-order optimizers (including Nesterov momentum for `Sgd`, AMSGrad max-second-moment guard for `Adam`/`AdamW`, and variance rectification term $\rho_t$ in `RAdam`).
- **`Lion`**, **`Adafactor`**, **`Muon`**, **`muon_newton_schulz_5`**, **`Lbfgs`** (`crates/synop-math/src/optim/second_order_muon.rs`):
  - `Lion`: Sign-based single-moment optimizer.
  - `Adafactor`: Sublinear factored second-moment estimator with RMS clipping and relative step sizing.
  - `Muon` & `muon_newton_schulz_5`: 5-step quintic Newton-Schulz orthogonalizer (`a = 3.4445`, `b = -4.7750`, `c = 2.0315`) with transpose handling for tall matrices ($m > n$), Frobenius normalization epsilon guard, and Moonshot/Kimi aspect-ratio RMS scaling.
  - `Lbfgs`: History-bounded quasi-Newton solver with two-loop recursion and Armijo line search.
- **`Sam`** (`crates/synop-math/src/optim/sam.rs`): Wraps any base optimizer to execute `first_step` (ascent perturbation) and `second_step` (descent update from perturbed gradient), supporting both Euclidean `SAM` and parameter-scaled `ASAM`.
- **`AsyncGradOffloader`**, **`OffloadOptimizerKind`** (`crates/synop-math/src/optim/offload.rs`): ZeRO-Offload-inspired heterogeneous CPU optimizer engine supporting 7 offloaded optimizer variants (`Sgd`, `Adam`, `AdamW`, `Rmsprop`, `Lion`, `Adafactor`, `Muon`) over 2-slot ping-pong page-locked host memory (`cuMemHostAlloc` via `synop-hal` PAL) overlapping PCIe D2H gradient copies with GPU backward passes.
- **Architectural Positioning on Shampoo / SOAP / Schedule-Free**: SynOP does not ship separate standalone `Shampoo`, `Soap`, or `ScheduleFree` structs. Instead, matrix-preconditioned optimization is delivered with far lower memory and compute overhead by `Muon` (Newton-Schulz polar orthogonalization without Kronecker root inversion) and `Lbfgs`, sharpness-flattened generalization is covered by `Sam` (SAM/ASAM), and adaptive/metric-driven learning-rate control is handled by `ReduceLROnPlateau` alongside the 8 closed-form `LrScheduler` implementations below.

---

### 5.2 Gradient Safety Gates, Dynamic Loss Scaling & Learning Rate Schedulers

**Object-by-Object Breakdown**
- **`VerifiedGrads<'a>`** (`crates/synop-math/src/optim/grad_utils.rs`): Affine compile-time proof token produced only after a fused single-pass finiteness + L2-norm check passes on all parameter gradients (and `DeviceNumericStatus == 0`). `Optimizer::step_verified` consumes `VerifiedGrads<'a>`, making it a compile-time error to corrupt optimizer moment buffers (`m`, `v`) with unverified or `NaN`/`Inf` gradients.
- **`GradScaler`**, **`clip_grad_norm_`**, **`GradAccumulator`** (`crates/synop-math/src/optim/grad_utils.rs`): Dynamic loss scaling for FP16 mixed-precision training (automatic scale backoff on overflow + growth interval), fused global L2 gradient clipping, and micro-batch gradient accumulation.
- **`LrScheduler`**, **`CosineWarmupScheduler`**, **`StepLR`**, **`MultiStepLR`**, **`ExponentialLR`**, **`LinearLR`**, **`PolynomialLR`**, **`OneCycleLR`**, **`CosineAnnealingWarmRestarts`**, **`ReduceLROnPlateau`** (`crates/synop-math/src/scheduler.rs`): Complete deterministic scheduler suite implementing stateless step-to-LR functions (`CosineWarmupScheduler`, `OneCycleLR`, SGDR `CosineAnnealingWarmRestarts`, polynomial/linear/step decay) plus metric-reactive `ReduceLROnPlateau`.

---

## Part VI: Distributed Parallelism, DeviceMesh, DTensor, FSDP2/HSDP & N-D LLM Collectives

Primary crate: `crates/synop-dist/src/`.

### 6.1 Runtime-Loaded NCCL 2.x ABI, DeviceMesh & DTensor

**Paper Citations**
- **S. Rajbhandari, J. Rasley, O. Ruwase & Y. He (SC20)**, *"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"*, `arXiv:1910.02054`.
- **Y. Zhao, A. Gu, R. Varma, L. Luo, C.-C. Huang, M. Xu, L. Wright, H. Shojanazeri, M. Ott, S. Shleifer, A. Desmaison, C. Balioglu, P. Damania, B. Nguyen, G. Chauhan, Y. Hao, A. Mathews & S. Li (PVLDB 2023)**, *"PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel"*, `arXiv:2304.11277`.

**Core Systems Formulation**
ZeRO partitions the three dominant training memory components across $N_d$ data-parallel ranks — optimizer states ($P_{\text{os}}$, ZeRO-1), gradients ($P_g$, ZeRO-2), and parameters ($P_p$, ZeRO-3) — collapsing per-rank persistent memory from $(2 + 2 + 12)\Psi = 16\Psi$ bytes (mixed-precision AdamW) down to $16\Psi / N_d$. FSDP2 refines ZeRO-3 by storing every parameter natively as a per-parameter `DTensor` sharded on dim-0 over a 1D (`[shard]`) or 2D HSDP (`[replicate, shard]`) `DeviceMesh`, using dedicated asynchronous collective streams and event waits (`cuStreamWaitEvent`) so look-ahead `AllGather` prefetch and trailing `ReduceScatter` overlap compute with zero host CPU stalls.

**Object-by-Object Breakdown**
- **`NcclApiVTable`**, **`NcclUniqueId`**, **`NcclDataType`**, **`NcclRedOp`** (`crates/synop-dist/src/nccl_sys.rs`): Pure-Rust runtime binding to `libnccl.so.2` via `synop_hal::pal::DynamicLib` (zero compile-time `-lnccl` linkage, RFC 1857 safe drop). Resolves NCCL 2.x symbols including `ncclCommSplit` (sub-communicators per mesh axis) and NCCL 2.24+ FP8 datatypes (`Float8e4m3`, `Float8e5m2`), while `NcclDataType::for_raw_transfer` transparently maps FP8 non-reduction collectives (`AllGather`, `Broadcast`, `AllToAll`) onto 1-byte `Uint8` so FP8 weight transfers work seamlessly on SM80/SM89 Ada as well as SM90/SM100/SM120.
- **`CollectiveBackend`**, **`NcclCollectiveBackend`**, **`InProcessCollectiveBackend`**, **`NcclSpmdCommunicator`**, **`CommStreamPool`**, **`CommWorkHandle`**, **`ReduceOp`** (`crates/synop-dist/src/backend/`): Unified collective trait supporting `all_reduce`, `all_gather`, `all_gather_coalesced`, `reduce_scatter`, `all_to_all`, and point-to-point `send`/`recv` across real multi-GPU NCCL (`NcclCollectiveBackend`) and deterministic single-host/multi-thread testing (`InProcessCollectiveBackend`). `CommStreamPool` isolates `AllGather` and `ReduceScatter` onto separate non-blocking CUDA streams; `CommWorkHandle` tracks device events and keeps staging buffers alive until GPU completion without blocking the host CPU.
- **`DeviceMesh`**, **`init_device_mesh`**, **`MeshAxisGroup`** (`crates/synop-dist/src/mesh.rs`): N-dimensional process-group topology (e.g., `[dp_replicate, dp_shard, cp, tp]` or `[pp, dp, ep]`) creating orthogonal axis sub-communicators via `ncclCommSplit` and supporting `.submesh(...)` slicing.
- **`DTensor`**, **`DTensorSpec`**, **`Placement`**, **`distribute_tensor`** (`crates/synop-dist/src/dtensor.rs`): Distributed tensor pairing a local device shard with `DTensorSpec` placements (`Placement::Shard(dim)`, `Placement::Replicate`, `Placement::Partial(ReduceOp)`) and automatic redistribution (`AllGather`, `ReduceScatter`, `AllReduce`, `AllToAll`) across mesh axes.

---

### 6.2 FSDP1, FSDP2 & 2D Hybrid Sharded Data Parallel (HSDP)

**Object-by-Object Breakdown**
- **`FsdpShardedParam`** (`crates/synop-dist/src/fsdp.rs`): 1D ZeRO-3 parameter shard primitive with unshard/reshard lifecycle management.
- **`fully_shard`**, **`FullyShardedModel`**, **`FullyShardConfig`**, **`Fsdp2UnitState`**, **`MixedPrecisionPolicy`**, **`ReshardAfterForwardPolicy`**, **`CpuOffloadPolicy`**, **`ShardableUnit`**, **`MlpBlockUnit`**, **`Fsdp2StepTelemetry`** (`crates/synop-dist/src/fsdp2/`):
  - `FullyShardedModel`: Root FSDP2 / 2D HSDP orchestrator accepting 1D (`[shard]`) or 2D (`[replicate, shard]`) `DeviceMesh`. Executes `forward_backward_step` with look-ahead `prefetch_depth` async `AllGather`, coalesced parameter bucketing (`coalesce_all_gather`), device-side stream-event synchronization (`wait_on_compute`), and D2D tail trimming (`trim_and_shape_on_stream`).
  - `ReshardAfterForwardPolicy`: Switches cleanly between ZeRO-3 (`Always`, freeing unsharded weights immediately post-forward) and ZeRO-2 (`Never`, retaining unsharded weights to skip backward `AllGather`s).
  - `MixedPrecisionPolicy`: Independently configures `param_dtype`, `reduce_dtype`, and `output_dtype`.
  - `CpuOffloadPolicy`: Toggles persistent device VRAM storage vs. host pinned offload (`permanent_device_bytes_per_rank` vs. `permanent_host_offload_bytes_per_rank`).
  - `Fsdp2StepTelemetry`: Reports exact per-rank permanent bytes, peak transient unsharded bytes, coalesced bucket counts, ZeRO-2 skipped AllGathers, and zero-host-copy verification flag.

---

### 6.3 5D & Next-Gen LLM Parallelism (TP, PP, Zero-Bubble, DualPipe, CP, Ring/Ulysses, MoE EP)

**Paper Citations**
- **M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper & B. Catanzaro (NVIDIA, 2019)**, *"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"*, `arXiv:1909.08053`.
- **D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley et al. (SC21)**, *"Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"*, `arXiv:2104.04473`.
- **H. Liu, M. Zaharia & P. Abbeel (ICLR 2024)**, *"Ring Attention with Blockwise Transformers for Near-Infinite Context"*, `arXiv:2310.01889`.
- **S. A. Jacobs, M. Tanaka, C. Zhang, M. Zhang, S. L. Song, S. Rajbhandari & Y. He (Microsoft, 2023)**, *"DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models"*, `arXiv:2309.14509`.
- **J. Fang & S. Zhao (Tencent, 2024)**, *"USP: A Unified Sequence Parallelism Approach for Long Context Generative AI"*, `arXiv:2405.07719`.
- **P. Qi, X. Wan, G. Huang & M. Lin (ICLR 2024)**, *"Zero Bubble Pipeline Parallelism"*, `arXiv:2401.10241`.
- **DeepSeek-AI (2024)**, *"DeepSeek-V3 Technical Report"* (DualPipe), `arXiv:2412.19437`.

**Core Systems Formulations**
- **Megatron-LM Tensor Parallelism**: Pairs a column-parallel linear ($Y = [X A_1, X A_2]$, zero forward comm, backward `AllReduce`) with a row-parallel linear ($Z = \sum_r Y_r B_r$, single forward `AllReduce`, zero backward comm), yielding just 2 `AllReduce`s per MLP/Attention block.
- **Ring Attention vs. DeepSpeed-Ulysses vs. USP**: Ring Attention shards sequence tokens across $P_{\text{ring}}$ ranks and circulates K/V blocks via peer-to-peer ring `send`/`recv` overlapped with online-softmax FlashAttention (load-balanced for causal masks via Zig-Zag token permutation). Ulysses performs head-to-sequence `AllToAll` (requiring $P_{\text{ulysses}} \le H_{\text{kv}}$). USP (`HybridUlyssesRingCp`) composes an inner intra-node NVLink Ulysses ring with an outer inter-node Ring Attention axis.
- **Zero-Bubble & DualPipe Pipeline Parallelism**: Splits backward pass $B$ into activation-gradient $B_x$ (on critical path) and weight-gradient $W$ (schedulable into idle pipeline slots), reducing bubble fraction from $\frac{p-1}{m + p - 1}$ (1F1B) toward zero (`ZB-H1`/`ZB-H2`/`ZB-V`), while DualPipe runs bidirectional dual-end micro-batch streams overlapping forward/backward compute with inter-node MoE `AllToAll` dispatch.

**Object-by-Object Breakdown**
- **`DdpGroup`** (`crates/synop-dist/src/parallel/mod.rs`): Classic bucketed Distributed Data Parallel gradient `AllReduce` wrapper.
- **`ColwiseParallelLinear`**, **`RowwiseParallelLinear`**, **`TensorParallelMlp`**, **`AsyncTensorParallelLinear`** (`crates/synop-dist/src/parallel/tp.rs` & `llm_parallel/mod.rs`): Megatron-LM column/row sharded linear layers, paired `TensorParallelMlp`, and tile-overlapped `AsyncTensorParallelLinear` overlapping GEMM slices with `AllGather`/`ReduceScatter`.
- **`RingAttentionCp`**, **`ZigZagRingAttentionCp`**, **`UlyssesAllToAllCp`**, **`HybridUlyssesRingCp`**, **`MagiSparseCpEngine`** (`crates/synop-dist/src/parallel/cp.rs` & `llm_parallel/mod.rs`): Full Context Parallelism suite covering standard Ring Attention, causal-load-balanced Zig-Zag Ring Attention, DeepSpeed-Ulysses `AllToAll`, USP 2D Hybrid Ulysses-Ring, and sparse ultra-long-context dispatch (`MagiSparseCpEngine`).
- **`PipelineSchedule1F1B`**, **`PipelineAction`**, **`Interleaved1F1BSchedule`**, **`ZeroBubblePpSchedule`**, **`ZeroBubbleVariant`**, **`DualPipeSchedule`** (`crates/synop-dist/src/parallel/pp.rs` & `llm_parallel/mod.rs`): Deterministic schedule state machines emitting ordered `PipelineAction` sequences across standard 1F1B, Megatron Interleaved 1F1B (virtual stages), Zero Bubble (`B`/`W` split variants), and DeepSeek-V3 bidirectional `DualPipeSchedule`.
- **`MoEAllToAllDispatcher`**, **`LatentMoEAllToAllDispatcher`**, **`DpAttnEpFfnRouter`** (`crates/synop-dist/src/parallel/ep.rs` & `llm_parallel/mod.rs`): Token-to-expert capacity-aware `AllToAll` dispatch/combine engines, compressed-latent MoE routing (`LatentMoEAllToAllDispatcher`), and decoupled Data-Parallel Attention / Expert-Parallel FFN routing (`DpAttnEpFfnRouter`).
- **`PdDisaggregationCoordinator`**, **`AutoShardingPropagator`**, **`DistriFusionPatchCache`**, **`SpatialHaloExchange`** (`crates/synop-dist/src/llm_parallel/mod.rs`): Serving Prefill-Decode KV-transfer coordinator, automatic DTensor placement propagation (`AutoShardingPropagator`), displaced patch-parallel diffusion caching (`DistriFusionPatchCache`), and multi-GPU spatial boundary halo exchange (`SpatialHaloExchange`) for 2D/3D PDEs and high-res vision.

---

## Part VII: Graph, Spiking/Neuromorphic, Scientific ML & Weight Initialization

Primary crates: `crates/synop-nn/src/{domains,gnn,snn,scientific,init}.rs` and `crates/synop-math/src/implicit.rs`.

### 7.1 Graph Neural Networks (GNNs) & Graph Transformers

**Paper Citations**
- **T. N. Kipf & M. Welling (ICLR 2017)**, *"Semi-Supervised Classification with Graph Convolutional Networks"*, `arXiv:1609.02907`.
- **P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò & Y. Bengio (ICLR 2018)**, *"Graph Attention Networks"*, `arXiv:1710.10903`.
- **S. Brody, U. Alon & E. Yahav (ICLR 2022)**, *"How Attentive are Graph Attention Networks?"* (GATv2), `arXiv:2105.14491`.
- **W. L. Hamilton, R. Ying & J. Leskovec (NeurIPS 2017)**, *"Inductive Representation Learning on Large Graphs"* (GraphSAGE), `arXiv:1706.02216`.
- **K. Xu, W. Hu, J. Leskovec & S. Jegelka (ICLR 2019)**, *"How Powerful are Graph Neural Networks?"* (GIN), `arXiv:1810.00826`.
- **J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals & G. E. Dahl (ICML 2017)**, *"Neural Message Passing for Quantum Chemistry"* (MPNN), `arXiv:1704.01212`.
- **M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov & M. Welling (ESWC 2018)**, *"Modeling Relational Data with Graph Convolutional Networks"* (R-GCN), `arXiv:1703.06103`.
- **L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf & D. Beaini (NeurIPS 2022)**, *"Recipe for a General, Powerful, Scalable Graph Transformer"* (GraphGPS), `arXiv:2205.12454`.

**Core Mathematical Formulations**
- **GCN (Kipf & Welling 2017)**: Renormalized symmetric Laplacian propagation $H^{(l+1)} = \sigma(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)})$ with $\tilde{A} = A + I_N$.
- **GAT -> GATv2 (Veličković et al. 2018; Brody et al. 2022)**: Fixes static attention collapse in GAT by moving the LeakyReLU nonlinearity *before* the attention vector dot product: $e(h_i, h_j) = a^T \operatorname{LeakyReLU}(W_l h_i + W_r h_j)$, followed by neighborhood `scatter_softmax`.
- **GraphSAGE (Hamilton et al. 2017)**: Inductive neighborhood aggregation $h_v^{(k)} = \sigma(W \cdot [h_v^{(k-1)} \,\|\, \operatorname{AGG}(\{h_u^{(k-1)} : u \in \mathcal{N}(v)\})])$ with L2 normalization.
- **GIN (Xu et al. 2019)**: Provably 1-WL maximally discriminative injective multiset update $h_v^{(k)} = \operatorname{MLP}^{(k)}\!\left((1 + \varepsilon^{(k)}) h_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} h_u^{(k-1)}\right)$.
- **MPNN (Gilmer et al. 2017)**: Edge-conditioned message passing $m_v = \sum_{u \in \mathcal{N}(v)} M(h_v, h_u, e_{uv})$, $h_v' = U(h_v, m_v)$.
- **R-GCN (Schlichtkrull et al. 2018)**: Relation-typed aggregation with basis decomposition $W_r = \sum_{b=1}^B a_{rb} V_b$ controlling parameter growth on multi-relational knowledge graphs.
- **GraphGPS (Rampášek et al. 2022)**: Parallel local MPNN + global multi-head self-attention with residual fusion and positional encodings.

**Object-by-Object Breakdown**
- **`GcnConv`** (`crates/synop-nn/src/domains.rs`): Symmetric degree-normalized GCN layer with self-loop insertion and zero-degree guard ($\tilde{d}_i^{-1/2} = 0$ when $\tilde{d}_i = 0$).
- **`GraphBatch`** (`crates/synop-nn/src/gnn.rs`): Batched sparse graph container holding node features, COO edge index `(src, dst)`, optional edge attributes/relation IDs, and graph-membership segment indices.
- **`GatV2Conv`** (`crates/synop-nn/src/gnn.rs`): Multi-head dynamic graph attention implementing Brody et al. (ICLR 2022) atop stabilized `scatter_softmax`.
- **`GraphSageConv`** (`crates/synop-nn/src/gnn.rs`): Inductive mean/max neighborhood aggregator with concatenated self/neighbor projections.
- **`GinConv`** (`crates/synop-nn/src/gnn.rs`): Learnable-$\varepsilon$ sum-aggregation Graph Isomorphism Network layer backed by a 2-layer MLP.
- **`MpnnEdgeConv`** (`crates/synop-nn/src/gnn.rs`): General edge-feature message-passing block aggregating `edge_mlp([h_src, h_dst, e_uv])` via `scatter_reduce`.
- **`RGcnConv`** (`crates/synop-nn/src/gnn.rs`): Multi-relational graph convolution with per-relation degree normalization and optional basis weight sharing.
- **`GlobalGraphPool`** (`crates/synop-nn/src/gnn.rs`): Graph-level readout (`Sum`, `Mean`, `Max`) collapsing node embeddings per graph segment.
- **`GraphTransformerGpsBlock`** (`crates/synop-nn/src/gnn.rs`): Hybrid GraphGPS block executing a local GNN branch and a global Transformer attention branch in parallel with Pre-Norm residual connections and FFN.

---

### 7.2 Spiking & Neuromorphic Neural Networks (SNNs)

**Paper Citations**
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE SPM 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.
- **W. Fang, Z. Yu, Y. Chen, T. Masquelier, T. Huang & Y. Tian (ICCV 2021)**, *"Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks"* (PLIF), `arXiv:2007.05785`.
- **G. Bellec, D. Salaj, A. Subramoney, R. Legenstein & W. Maass (NeurIPS 2018)**, *"Long short-term memory and learning-to-learn in networks of spiking neurons"* (LSNN / ALIF), `arXiv:1803.09574`.
- **G. Bellec, F. Scherr, A. Subramoney, E. Hajek, D. Salaj, R. Legenstein & W. Maass (Nature Communications 2020)**, *"A solution to the learning dilemma for recurrent networks of spiking neurons"* (e-prop), *Nat. Commun.* 11:3625.
- **E. M. Izhikevich (IEEE TNN 2003)**, *"Simple Model of Spiking Neurons"*, *IEEE Trans. Neural Networks*, 14(6):1569–1572.
- **R. Brette & W. Gerstner (J. Neurophysiology 2005)**, *"Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity"* (AdEx), *J. Neurophysiol.* 94(5):3637–3642.
- **Z. Zhou, Y. Zhu, C. He, Y. Wang, S. Yan, Y. Tian & L. Yuan (ICLR 2023)**, *"Spikformer: When Spiking Neural Network Meets Transformer"*, `arXiv:2209.15425`.

**Core Mathematical Formulations**
- **PLIF Membrane Dynamics**: $U[t] = U[t-1] + \frac{1}{\tau}(I[t] - (U[t-1] - U_{\text{reset}}))$ with learnable time constant $\tau = 1 / \sigma(a) \in (1, \infty)$ guaranteed stable without hard clipping; spike $S[t] = \Theta(U[t] - V_{\text{th}})$ with surrogate gradient $\frac{\partial S}{\partial U} \approx \psi'(U - V_{\text{th}})$.
- **ALIF (LSNN)**: Couples membrane potential with an adaptive firing threshold $A[t] = V_{\text{th}} + \beta b[t]$, $b[t+1] = \rho b[t] + S[t]$, granting LSTM-grade long temporal memory.
- **AdEx (AELIF)**: $C \dot{V} = -g_L(V - E_L) + g_L \Delta_T \exp\!\left(\frac{V - V_T}{\Delta_T}\right) - w + I$, $\tau_w \dot{w} = a(V - E_L) - w$, with overflow-clamped exponential argument.
- **Izhikevich 2D ODE**: $\dot{v} = 0.04 v^2 + 5 v + 140 - u + I$, $\dot{u} = a(b v - u)$, reproducing Regular Spiking (RS), Intrinsically Bursting (IB), Chattering (CH), and Fast Spiking (FS) cortical regimes.
- **e-prop Online Learning**: Factorizes BPTT into local eligibility traces $e_{ji}^t$ updated forward in $O(1)$ time-memory and top-down learning signals $L_j^t$: $\Delta W_{ji} = -\eta \sum_t L_j^t e_{ji}^t$.
- **Spikformer SSA**: Replaces softmax dot-product attention with multiplication-free binary spike attention $\operatorname{SSA}(Q_s, K_s, V_s) = \operatorname{SN}(Q_s K_s^T V_s \cdot s)$.

**Object-by-Object Breakdown**
- **`PlifNeuron`** (`crates/synop-nn/src/snn/neurons.rs`): Parametric LIF neuron with sigmoid-parameterized decay $\beta = \sigma(a)$, soft/hard reset, and `SurrogateEvaluator` backward hook.
- **`AlifNeuron`** (`crates/synop-nn/src/snn/neurons.rs`): Adaptive-threshold LIF neuron (Bellec et al. 2018) maintaining per-neuron adaptation trace $b[t]$ for temporal working memory.
- **`IzhikevichNeuron`** (`crates/synop-nn/src/snn/neurons.rs`): Two-variable biological cortical neuron with preset regimes (`RS`, `IB`, `CH`, `FS`) and sub-stepped Euler integration preventing quadratic blowup.
- **`AelifNeuron`**, **`AelifSpikingBlock`** (`crates/synop-nn/src/snn/neurons.rs` & `blocks.rs`): Adaptive Exponential Integrate-and-Fire (AdEx) neuron with clamped exponential initiation and multi-timestep block wrapper.
- **`BitPackedSpikeLinear`** (`crates/synop-nn/src/snn/blocks.rs`): Event-driven synaptic linear layer consuming `BitPackedWord` slices via `ActiveBitIter`, executing zero-multiply sparse weight accumulation strictly over firing presynaptic neurons.
- **`EpropLinear`**, **`StdpSynapse`** (`crates/synop-nn/src/snn/plasticity.rs`): Biologically plausible local learning rules — `EpropLinear` maintains filtered presynaptic/postsynaptic eligibility traces for $O(1)$-memory online training without BPTT tape unrolling; `StdpSynapse` implements Spike-Timing-Dependent Plasticity exponential pre/post trace updates.
- **`SpikformerBlock`**, **`SpikformerConfig`** (`crates/synop-nn/src/snn/blocks.rs`): Full Spikformer Transformer block implementing softmax-free Spiking Self-Attention (SSA) with spike-form Q/K/V and spiking MLP residual paths.

---

### 7.3 Scientific Machine Learning (Neural ODEs, DEQ, FNO, PINN, TTT-Linear)

**Paper Citations**
- **R. T. Q. Chen, Y. Rubanova, J. Bettencourt & D. Duvenaud (NeurIPS 2018)**, *"Neural Ordinary Differential Equations"*, `arXiv:1806.07366`.
- **S. Bai, J. Z. Kolter & V. Koltun (NeurIPS 2019)**, *"Deep Equilibrium Models"*, `arXiv:1909.01377`.
- **Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart & A. Anandkumar (ICLR 2021)**, *"Fourier Neural Operator for Parametric Partial Differential Equations"*, `arXiv:2010.08895`.
- **M. Raissi, P. Perdikaris & G. E. Karniadakis (J. Comput. Phys. 2019)**, *"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations"*, *J. Comput. Phys.* 378:686–707.
- **Y. Sun, X. Li, K. Dalal et al. (2024 / ICML 2025)**, *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"* (TTT-Linear), `arXiv:2407.04620`.
- *Comparative Literature Positioning (No Separate Standalone Struct)*: **Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou & M. Tegmark (ICLR 2025)**, *"KAN: Kolmogorov-Arnold Networks"*, `arXiv:2404.19756`.

**Core Mathematical Formulations**
- **Neural ODE Adjoint Method**: Evolves state $\frac{dz}{dt} = f_\theta(z, t)$ via RK4, then integrates the augmented adjoint state backwards from $t_1$ to $t_0$ in $O(1)$ memory:
$$
\frac{da}{dt} = -a(t)^T \frac{\partial f}{\partial z}, \quad \frac{d\mathcal{L}}{d\theta} = -\int_{t_1}^{t_0} a(t)^T \frac{\partial f}{\partial \theta}\,dt.
$$
- **Implicit Function Theorem (DEQ)**: At fixed point $z^* = f_\theta(z^*, x)$, solves the linear adjoint system $(I - J_{f, z^*})^T u = \frac{\partial \mathcal{L}}{\partial z^*}$ via matrix-free GMRES (`KrylovIterativeSolver::solve_gmres`) and returns $\frac{\partial \mathcal{L}}{\partial \theta} = u^T \frac{\partial f_\theta(z^*, x)}{\partial \theta}$ without backpropagating through fixed-point iterations.
- **Fourier Neural Operator (FNO 2D)**: Applies spectral convolution in frequency space truncated to $(k_{\max, 1}, k_{\max, 2})$ lowest Fourier modes, $\mathcal{K}(v) = \mathcal{F}^{-1}(R_\phi \cdot \mathcal{F}(v))$, summed with a local $1 \times 1$ spatial bypass $W v$ for resolution-invariant PDE operator learning.
- **PINN Higher-Order PDE Derivatives**: Computes exact spatial/temporal derivatives $\partial_t u, \nabla_x u, \Delta_x u$ via forward-mode truncated Taylor jets (`DualTensor`) to form PDE residuals $\mathcal{N}[u]\,(x, t) = 0$.
- **TTT-Linear**: Treats the RNN hidden state as a fast weight matrix $W_t$ updated online by self-supervised reconstruction gradient descent $W_t = W_{t-1} - \eta \nabla_W \|W_{t-1} \theta_K x_t - \theta_V x_t\|_2^2$ with LayerNorm stabilization.

**Object-by-Object Breakdown**
- **`NeuralOdeAdjoint`** (`crates/synop-math/src/implicit.rs`): RK4 forward integrator coupled with reverse-time augmented adjoint solver yielding $O(1)$-memory exact gradients w.r.t. initial state and vector-field parameters.
- **`ImplicitIftSolver`** (`crates/synop-math/src/implicit.rs`): Fixed-point root finder paired with Implicit Function Theorem differentiation solved via `KrylovIterativeSolver::solve_gmres` for DEQ layers and implicit optimization blocks.
- **`pinn_pde_derivatives`** (`crates/synop-math/src/implicit.rs`): Higher-order differential operator helper leveraging `DualTensor` forward jets to compute first and second partial derivatives (gradient, Laplacian) cleanly for Physics-Informed Neural Networks.
- **`SpectralConv2d`**, **`Fno2dBlock`** (`crates/synop-nn/src/scientific.rs`): Resolution-invariant 2D Fourier Neural Operator layer executing 2D FFT, complex mode-truncated linear weights (`Complex64` across positive and negative conjugate frequency corners), inverse 2D FFT, and local $1 \times 1$ residual channel mixing.
- **`TttLinearBlock`** (`crates/synop-nn/src/scientific.rs`): Linear-complexity Test-Time Training sequence layer performing inner-loop self-supervised fast-weight updates over mini-batch chunks with LayerNorm output projection.
- **Architectural Positioning on KAN**: SynOP does not ship a standalone `KanLayer` B-spline activation struct; continuous function/operator approximation is covered natively by spectral global operators (`Fno2dBlock`), continuous-depth dynamics (`NeuralOdeAdjoint`), implicit fixed-point solvers (`ImplicitIftSolver`), and forward-jet PDE residuals (`pinn_pde_derivatives`).

---

### 7.4 Variance-Preserving & Haar-Orthogonal Weight Initialization

**Paper Citations**
- **X. Glorot & Y. Bengio (AISTATS 2010)**, *"Understanding the Difficulty of Training Deep Feedforward Neural Networks"*, *PMLR* 9:249–256.
- **K. He, X. Zhang, S. Ren & J. Sun (ICCV 2015)**, *"Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification"*, `arXiv:1502.01852`.
- **A. M. Saxe, J. L. McClelland & S. Ganguli (ICLR 2014)**, *"Exact solutions to the nonlinear dynamics of learning in deep linear neural networks"*, `arXiv:1312.6120`.
- **F. Mezzadri (Notices of the AMS 2007)**, *"How to Generate Random Matrices from the Classical Compact Groups"*, `arXiv:math-ph/0609050`.

**Core Mathematical Formulation**
- **Xavier / Glorot**: Preserves forward & backward variance for linear/tanh layers: $\operatorname{Var}(W) = \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}$.
- **Kaiming / He**: Accounts for half-wave rectification (ReLU/LeakyReLU slope $a$): $\operatorname{Var}(W) = \frac{2}{(1 + a^2)\text{fan}_{\text{mode}}}$.
- **Haar-Uniform Orthogonal Init (Saxe et al. 2014; Mezzadri 2007)**: Naive QR decomposition of an i.i.d. Gaussian matrix $G = Q R$ does *not* yield Haar-uniform orthogonal matrices because $R$'s diagonal signs are unconstrained. Mezzadri's sign correction $Q_{\text{Haar}} = Q \cdot \operatorname{diag}(\operatorname{sign}(\operatorname{diag}(R)))$ guarantees exact Haar measure on $O(n)$, placing all initial singular values identically at $\sigma_i = 1$ (dynamical isometry).

**Object-by-Object Breakdown**
- **`xavier_uniform`**, **`xavier_normal`**, **`kaiming_uniform`**, **`kaiming_normal`**, **`trunc_normal`**, **`orthogonal`**, **`constant`**, **`zeros`**, **`ones`** (`crates/synop-nn/src/init.rs`): Pure-Rust deterministic `PhiloxRng`-seeded initializers. `orthogonal` executes FP64 Householder QR factorization followed by Mezzadri diagonal sign correction (`diag(R) -> +1`), and `trunc_normal` uses inverse-CDF / rejection sampling within $[a, b]$ without tail clipping spikes.

---

## Part VIII: Spectral, Gradient, Norm & Quantization Diagnostics

Primary crate: `crates/synop-inspect/src/` (`#![forbid(unsafe_code)]`, zero external dependencies, strict read-only telemetry separation).

### 8.1 Jacobian Dynamical Isometry, Hessian Spectrum, Representation CKA, SmoothQuant & Heavy-Tailed ESD

**Paper Citations**
- **Z. Yao, A. Gholami, K. Keutzer & M. W. Mahoney (IEEE BigData 2020)**, *"PyHessian: Neural Networks Through the Lens of the Hessian"*, `arXiv:1912.07145`.
- **S. Kornblith, M. Norouzi, H. Lee & G. Hinton (ICML 2019)**, *"Similarity of Neural Network Representations Revisited"* (Linear CKA), `arXiv:1905.00414`.
- **C. H. Martin & M. W. Mahoney (JMLR 2021)**, *"Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning"*, `arXiv:1810.01075`.
- **G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth & S. Han (ICML 2023)**, *"SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"*, `arXiv:2211.10438`.

**Core Mathematical Formulations**
- **Dynamical Isometry & Matrix-Free Subspace SVD**: Evaluates $\chi_1 = \frac{1}{m}\|J\|_F^2$ via deterministic Rademacher Hutchinson probes $\mathbb{E}[\|J v\|_2^2] = \|J\|_F^2$, plus top-$k$ singular values $\sigma_1, \dots, \sigma_k$ via orthonormalized two-pass MGS subspace iteration on $J^T J$ followed by Rayleigh-Ritz symmetric Jacobi eigendecomposition.
- **Richardson 4th-Order Finite Differences**: Eliminates $O(h^2)$ truncation error for high-accuracy gradient verification:
$$
D_{\text{Rich}}^{(4)} f(x) = \frac{4 D_c(h/2) - D_c(h)}{3} = f'(x) + O(h^4).
$$
- **Linear Centered Kernel Alignment (Kornblith et al. 2019)**: Orthogonal-transformation and isotropic-scaling invariant representation similarity:
$$
\operatorname{CKA}_{\text{lin}}(X, Y) = \frac{\|\tilde{Y}^T \tilde{X}\|_F^2}{\|\tilde{X}^T \tilde{X}\|_F \|\tilde{Y}^T \tilde{Y}\|_F}
$$
where $\tilde{X}, \tilde{Y}$ are column-centered activation matrices.
- **SmoothQuant Migration Scales (Xiao et al. 2023)**: Migrates activation quantization difficulty into weights via per-channel factor $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$ ($\alpha \in [0, 1]$), preserving mathematical equivalence $Y = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$.
- **Heavy-Tailed Self-Regularization (Martin & Mahoney 2021)**: Fits the Hill power-law tail exponent $\hat{\alpha}$ to the empirical spectral density (ESD) of $W^T W$ relative to the Marchenko-Pastur bulk edge $\lambda_+ = \sigma^2(1 + \sqrt{Q})^2$, flagging undertrained ($\alpha > 4$) vs. over-correlated ($\alpha < 2$) layers.

**Object-by-Object Breakdown**
- **`JacobianLens`**, **`JacobianLensConfig`**, **`JacobianSpectrumReport`**, **`LayerIsometryRecord`**, **`DynamicalIsometryProfile`**, **`SensitivityMap`** (`crates/synop-inspect/src/jacobian_lens/`): Automatically dispatches exact Jacobian materialization (`exact_jacobian_from_jvp`, `exact_jacobian_from_vjp`, `exact_jacobian_from_fd` + cyclic Jacobi SVD on smaller Gram matrix) when $\min(m, n) \le 32$, and switches to `analyze_matrix_free` (Philox Rademacher Hutchinson $\|J\|_F^2$ + MGS2 subspace iteration + Rayleigh-Ritz) for larger dimensions, aggregating cumulative log-gain, vanishing/exploding/rank-collapse diagnostics across layers.
- **`GradientChecker`**, **`GradCheckConfig`**, **`FiniteDiffMethod`**, **`GradCheckReport`**, **`AdjointCheckReport`**, **`HessianSymmetryReport`**, **`DeterminismCheckReport`** (`crates/synop-inspect/src/grad_checker/`): Verifies analytic VJP/JVP derivatives against `Forward1st`, `Central2nd`, and `Richardson4th` finite differences, tests adjoint consistency $\langle J v, u \rangle = \langle v, J^T u \rangle$, checks Hessian symmetry $\langle u, H v \rangle = \langle v, H u \rangle$, and verifies bit-exact determinism across repeated runs.
- **`NormChecker`**, **`NormCheckerConfig`**, **`TensorNormMetrics`**, **`LayerNormInput`**, **`LayerNormHealth`**, **`LayerFlowRatio`**, **`NormCheckReport`** (`crates/synop-inspect/src/norm_checker/`): Monitors per-layer L1/L2/Linf/RMS norms, activation/gradient flow ratios between adjacent layers, and dead-neuron/saturation flags.
- **`DiagnosticsSuite`**, **`DiagnosticsSnapshot`**, **`NormLayerSummary`**, **`JacobianLayerSummary`**, **`GradCheckSummary`** (`crates/synop-inspect/src/diagnostics/`): Unified snapshot aggregator combining norm health, Jacobian spectrum, and gradient-check summaries into a single structured report.
- **`HessianSpectrumProbe`**, **`HessianSpectrumReport`** (`crates/synop-inspect/src/ext/probes.rs`): PyHessian-style matrix-free top-$k$ Hessian eigenvalue (Lanczos/power iteration) and Hutchinson trace estimator consuming `HvpLinearOperator`.
- **`ActivationDistributionProbe`**, **`ActivationStatsRecord`**, **`ChannelEqualizationPlan`** (`crates/synop-inspect/src/ext/probes.rs`): Tracks per-channel outlier kurtosis/max-abs statistics and computes read-only SmoothQuant `ChannelEqualizationPlan` scales (`s_j`) with zero-channel guards.
- **`RepresentationSimilarityProbe`** (`crates/synop-inspect/src/ext/probes.rs`): Computes Linear CKA (Kornblith et al. 2019) and Orthogonal Procrustes alignment distance across checkpoints, layers, or model pairs.
- **`QuantSensitivityForensics`**, **`LayerQuantMetrics`**, **`CustomQuantMetrics`**, **`QuantPathRecommendation`**, **`QuantRecommendationReport`** (`crates/synop-inspect/src/ext/quant_forensics.rs`): $O(1)$-memory N-Shadow SQNR evaluator running real `QuantBlockRegistry` codecs (all 26 built-in `QuantScheme`s) and open `CustomQuantRegistry` OOT codecs in shadow buffers, accumulating signal/noise energy in FP64, discarding shadows immediately, and emitting downward mixed-precision recommendations (`QuantRecommendationReport`) meeting `min_safe_sqnr_db`.
- **`ParamGeometryConfig`**, **`ParamMatrixSpectralAnalyzer`**, **`ParamDistributionAnalyzer`**, **`ParamSnapshotDeltaAnalyzer`** (`crates/synop-inspect/src/param_grad.rs`): 64-byte `#[repr(C)]` configured parameter analyzers computing ESD spectra, Marchenko-Pastur edge checks, Hill power-law exponent $\hat{\alpha}$ (Martin & Mahoney 2021), parameter histograms, and checkpoint-to-checkpoint cosine/L2 drift.
- **`GradTap`**, **`GradConflictAnalyzer`**, **`GradScaleAndSnrAnalyzer`**, **`scan_non_finite`** (`crates/synop-inspect/src/param_grad.rs`): Multi-task gradient cosine-conflict detector, gradient-to-weight update ratio & SNR tracker, and branchless non-finite scanner.
- **`ActiveSessionRegistry`**, **`ProbeSession`**, **`StepBoundaryMarker`**, **`OnlineWelfordState`**, **`WeightAuditor`**, **`WeightEditor`** (`crates/synop-inspect/src/`): Thread-safe session lifecycle management, numerically stable Chan-Welford online mean/variance state (`OnlineWelfordState`), and strict separation between read-only `WeightAuditor` and explicit opt-in `WeightEditor`.

---

## Part IX: Zero-Pickle Model I/O & Central Hub-and-Spoke Transpilation

Primary crates: `crates/synop-io/src/` and `crates/synop-translate/src/` (`#![forbid(unsafe_code)]`, zero external deps).

### 9.1 Zero-Copy Safetensors v1, GGUF v3 & Parallel DataLoading

**Core Systems Formulation**
Eliminating Python `pickle` deserialization removes arbitrary code execution (ACE) surfaces while allowing OS virtual memory (`mmap` on Unix / `MapViewOfFile` on Windows) to map multi-gigabyte model files directly into address space with zero heap copies. Header parsers enforce strict bounds checks against integer overflow, overlapping tensor byte ranges, and unaligned offsets before returning immutable tensor views.

**Object-by-Object Breakdown**
- **`MmapFile`** (`crates/synop-io/src/mmap.rs`): Cross-OS read-only memory-mapped file handle delegating OS syscalls strictly to `synop_hal::OsMmapFile` (`mmap`/`munmap` on POSIX, `CreateFileMappingW`/`MapViewOfFile` on Windows) so zero raw OS FFI leaks outside `synop-hal`.
- **`serialize_safetensors`**, **`serialize_safetensors_with_metadata`**, **`save_safetensors`**, **`deserialize_safetensors`**, **`load_safetensors`**, **`IoError`**, **`IoResult`** (`crates/synop-io/src/safetensors.rs`): Zero-dependency Safetensors v1 codec validating 8-byte little-endian JSON header size, non-overlapping `[start, end)` data slices, exact element-count-to-byte-length consistency, and `__metadata__` preservation.
- **`GgufFile`**, **`GgufWriter`**, **`GgufMetaValue`**, **`GgufTensorInfo`**, **`ggml_type_to_storage_format`**, **`ggml_tensor_byte_len`** (`crates/synop-io/src/gguf.rs`): Complete GGUF v3 binary reader/writer supporting aligned tensor payloads, typed KV metadata (`GgufMetaValue`), and seamless mapping of `GGML_TYPE_{F32,F16,BF16,Q4_0,Q8_0,Q4_K,Q5_K,Q6_K,IQ2_XXS}` onto `synop_dtype::StorageFormat` for direct decoding via `QuantBlockRegistry`.
- **`DataLoaderConfig`**, **`Dataset`**, **`MapDataset`**, **`VecDataset`**, **`ParallelDataLoader`**, **`SamplerKind`** (`crates/synop-io/src/`): Deterministic Philox-shuffled parallel data-loading pipeline supporting sequential, random, and distributed sharded `SamplerKind` policies with bounded prefetch queues.

---

### 9.2 Central Hub-and-Spoke Model IR & Weight Algebra

**Core Systems Formulation**
Translating models directly across $D$ ML frameworks requires $O(D^2)$ brittle AST converters. SynOP implements a canonical **Hub-and-Spoke IR** (`SynopCanonicalModel`) reducing complexity to $O(D)$ dialect frontends/emitters paired with provably invertible tensor-layout and rotary-embedding **Weight Algebra** transforms.

**Object-by-Object Breakdown**
- **`SynopTranslationHub`**, **`HubTranslationReceipt`**, **`SynopCanonicalModel`**, **`FrameworkDialect`** (`crates/synop-translate/src/lib.rs` & `ir/types.rs`): Central hub supporting 7 dialects (`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`) with `transpile`, `transpile_hf_config`, and `weave_all` emitting certified `HubTranslationReceipt` bundles.
- **`CanonicalDType`**, **`TensorLayout`**, **`ParamRole`**, **`ParamSpec`**, **`LayerKind`** (`crates/synop-translate/src/ir/types.rs`): Framework-neutral IR capturing exact tensor layouts (`RowMajor`, `OutIn`, `InOut`, `Oihw`, `Hwio`, `Nchw`, `Nhwc`), semantic parameter roles, and layer topology.
- **`DialectVerifier`**, **`VerificationReport`**, **`CodeEmitter`**, **`EmittedArtifact`**, **`HfIngest`**, **`ingest_hf_config_json`**, **`HubOracle`**, **`EquivalenceVerifier`**, **`certify_model_hub`**, **`RewriteRegistry`** (`crates/synop-translate/src/`): End-to-end ingestion of HuggingFace `config.json` (`HfIngest`), canonical graph rewrites (`RewriteRegistry`), dialect code emission (`CodeEmitter`), and round-trip numerical/structural equivalence certification (`HubOracle`, `EquivalenceVerifier`, `certify_model_hub`).
- **`WeightTranslator`**, **`WeightRemapPlan`**, **`WeightRemapEntry`**, **`WeightTransform`**, **`build_remap_plan`**, **`apply_remap_plan`**, **`transpose_2d_f32`**, **`transpose_oihw_to_hwio_f32`**, **`transpose_hwio_to_oihw_f32`**, **`split_fused_qkv_f32`**, **`fuse_qkv_f32`**, **`rope_interleaved_to_half_f32`**, **`rope_half_to_interleaved_f32`** (`crates/synop-translate/src/weights/algebra.rs`): Exact bidirectional weight transformation algebra converting between PyTorch (`OutIn` / `Oihw`), Flax/JAX (`InOut` / `Hwio`), fused vs. split QKV projections, and interleaved vs. rotate-half RoPE weight permutations without precision loss.

---

## Part X: Native CUTLASS 3.x CuTe/EVT Algebra & SubCubic-LLM Strassen–Winograd Execution

Primary crates: `crates/synop-compute/src/{cute.rs, evt.rs, subcubic.rs, kernels/subcubic_cuda.rs, kernels/shaders/subcubic_sw.cu}`, `crates/synop-dist/src/subcubic_comm.rs`, and `crates/synop-serve/src/exec/subcubic_kv.rs`. Companion concept guide: [Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md).

### 10.1 CuTe Layout Algebra, Involutive SMEM Swizzle & Composable PVT/EVT Visitor Trees

**Paper & Specification Citations**
- **Z. Chen, A. Kerr, R. Cai, J. Kosaian, H. Wu, Y. Ding & Y. Xie (NVIDIA / UCSB, 2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` (Distinguished Artifact Award).
- **NVIDIA CUTLASS 3.x Architecture Documentation**, *"CUTLASS 3.x: Orthogonal, Reusable, and Composable Abstractions for GEMM Kernel Design (CuTe Layout Algebra & Collective Mainloop)"*.

**Core Mathematical Formulation**
A CuTe hierarchical layout $L = (S, D)$ maps a multi-index coordinate $c = (c_0, \dots, c_{r-1})$ to a linear offset via inner product $\phi_L(c) = \sum_i c_i d_i$, closed under mode coalescence, orthogonal complementation, layout composition $(A \circ B)(c) = A(B(c))$, and logical tiling $A \oslash B = A \circ (B, B^*)$. Bank-conflict-free shared-memory staging applies the bit-XOR swizzle atom:
$$
\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right), \quad S \ge B \implies \mathrm{Swizzle}^2 = \mathrm{Id}.
$$
Fusing prologue preprocessing (PVT) and epilogue post-ops (EVT) evaluates $Y = \mathcal{E}(\mathrm{GEMM}(\mathcal{P}_A(A), B), \{\mathrm{Aux}_k\})$ inside registers before HBM store, eliminating intermediate memory round-trips.

**Object-by-Object Breakdown (`cute.rs` & `evt.rs`)**
- **`QuadrantId`** (`crates/synop-compute/src/cute.rs`): `#[repr(u8)]` quadrant tag (`Q00 = 0`, `Q01 = 1`, `Q10 = 2`, `Q11 = 3`) indexing $2\times 2$ block decompositions.
- **`CuteQuadrantSlice`** (`crates/synop-compute/src/cute.rs`): Zero-copy logical view over a single quadrant of a parent `[parent_rows, parent_cols]` matrix with `row_offset`, `col_offset`, `padded_rows`, `padded_cols`, `CuteLayout`, `base_offset()`, `parent_offset(local_r, local_c)`, and odd-dimension guard `needs_padding()`.
- **`CuteLayout`** (`crates/synop-compute/src/cute.rs`): Hierarchical `(shape, stride)` coordinate algebra supporting `row_major`, `col_major`, `rank`, `size`, `cosize`, `is_contiguous`, `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce`, `complement`, `composition`, `logical_divide`, and `quadrant_views_2x2`.
- **`quadrant_views_2x2`** (`crates/synop-compute/src/cute.rs`): Constructs the `[CuteQuadrantSlice; 4]` $2\times 2$ partition for any non-empty 2D shape.
- **`SwizzleAtom`** (`crates/synop-compute/src/cute.rs`): Parameterized `(b_bits, m_base, s_shift)` XOR swizzle enforcing exact involution (`s_shift >= b_bits`), with built-in bank-conflict-free presets `identity()`, `smem_bank_conflict_free_f16()` (`<3,3,3>`), `smem_bank_conflict_free_fp8()` (`<3,4,3>`), `smem_bank_conflict_free_f32()` (`<3,2,3>`), and `apply(offset)`.
- **`TiledMmaAtom`** (`crates/synop-compute/src/cute.rs`): Architecture-targeted MMA tile descriptor covering `Sm80Mma16x8x16F16`, `Sm89Fp8Mma16x8x32`, `Sm90Wgmma64x128x16`, `Sm100Tcgen05Mma128x256`, `Sm120BlockScaledFp4Mma`, and `CpuAvx2Fma8x8` (`tile_mnk()`, `for_gpu_profile(GpuArchProfile)`).
- **`MainloopSchedule`** (`crates/synop-compute/src/cute.rs`): Collective mainloop pipeline selector (`MultiStageCpAsync`, `WarpSpecializedTmaWgmma`, `Tcgen05Tmem`, `BlockScaledMma`, `CpuTiled`) with optional dedicated communication warps (`for_gpu_profile`, `default_swizzle`).
- **`MAX_EVT_DEPTH`** (`crates/synop-compute/src/evt.rs`): Compile-time depth bound (`32`) preventing pathological visitor-tree recursion.
- **`PrologueVisitor`** (`crates/synop-compute/src/evt.rs`): Composable PVT input transform (`Identity`, `RowColPermute`, `ScaleAndBias`, `DequantFp8E4m3ToBf16`, `SubCubicInputSumPrep { linear_weights: [i8; 4] }`) with `is_identity()` and `validate_and_output_shape(m, k)`.
- **`EpilogueNode`** (`crates/synop-compute/src/evt.rs`): Algebraic EVT AST (`AccumLoad`, `AuxLoad`, `RowBiasBroadcast`, `ScalarConst`, `Add`, `Sub`, `Mul`, `LinearComb`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3`, `RoundBf16`) with ergonomic tree constructors.
- **`EvtPlan`** (`crates/synop-compute/src/evt.rs`): Validated PVT+EVT execution plan exposing `depth`, `has_swiglu_interleaved`, `required_aux_slots`, `eliminated_hbm_roundtrips`, and CUDA code emitter `emit_cuda_epilogue_expr`.
- **`evt_matmul`** (`crates/synop-compute/src/evt.rs`): Unified CPU + CUDA NVRTC (`synop_evt_tiled_gemm_f32`) fused GEMM executing arbitrary validated `PrologueVisitor` and `EpilogueNode` visitor trees.

---

### 10.2 Strassen–Winograd Algebra, Outlier-Balanced Low-Precision Permutation & SwiGLU Fusion

**Paper Citations**
- **V. Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
- **S. Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
- **A. Jangda (Microsoft Research, 2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
- **A. Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**Core Mathematical Formulation**
Winograd's 15-addition variant reduces $2\times 2$ block multiplication from 8 to 7 sub-GEMMs ($O(n^{\log_2 7}) \approx O(n^{2.807})$ asymptotically; $7/8 = 0.875\times$ FLOPs at Level 1 and $49/64 = 0.765625\times$ at Level 2):
$$
S_0 = A_{10} + A_{11},\; S_1 = S_0 - A_{00},\; S_2 = A_{00} - A_{10},\; S_3 = A_{01} - S_1, \quad T_0 = B_{01} - B_{00},\; T_1 = B_{11} - T_0,\; T_2 = B_{11} - B_{01},\; T_3 = B_{10} - T_1
$$
$$
M_0 = A_{00}B_{00},\; M_1 = A_{01}B_{10},\; M_2 = S_0 T_0,\; M_3 = S_1 T_1,\; M_4 = S_2 T_2,\; M_5 = S_3 B_{11},\; M_6 = A_{11} T_3
$$
$$
U_1 = M_0 + M_3,\; U_2 = U_1 + M_4,\; U_3 = U_1 + M_2,\quad C_{00} = M_0 + M_1,\; C_{01} = U_3 + M_5,\; C_{10} = U_2 + M_6,\; C_{11} = U_2 + M_2.
$$
To neutralize LLM outlier-channel amplification in BF16/FP8/FP4, orthogonal permutation matrices satisfy $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$ while pairing high-energy channels symmetrically across quadrants. Fusing input sums ($\mathcal{K}_1$) and EVT output sums ($6\times\mathcal{K}_4$) plus column-interleaved SwiGLU $W_{\text{interleaved}} = [\dots, w_{\text{up}, j}, w_{\text{gate}, j}, \dots]$ eliminates intermediate HBM traffic.

**Object-by-Object Breakdown (`subcubic.rs` & `kernels/shaders/subcubic_sw.cu`)**
- **`SubCubicRecursion`** (`crates/synop-compute/src/subcubic.rs`): Exact recursion depth selector (`Cubic` = 1 sub-GEMM / $1.0\times$, `SwLevel1` = 7 sub-GEMMs / $0.875\times$ / `1×K1 + 6×K4`, `SwLevel2` = 49 sub-GEMMs / $0.765625\times$ / `8×K1 + 48×K4`).
- **`SubCubicPrecisionMode`** (`crates/synop-compute/src/subcubic.rs`): Precision & error-control policy (`Fp32`, `Bf16`, `Fp8E4m3Bf16Out`, `Fp4E2m1Bf16Out`) with `preserves_bf16_output()` guaranteeing BF16 output-sum accumulation under FP8/FP4 sub-GEMMs.
- **`SubCubicConfig`** (`crates/synop-compute/src/subcubic.rs`): Execution configuration (`recursion`, `precision`, `enable_permutation`, `cubic_cutoff_min_dim`, `sw2_min_dim`, `seed`) with presets `sw1_f32`, `sw2_f32`, `sw1_bf16`, `sw1_fp8_bf16_out`, and `sw1_fp4_bf16_out`.
- **`SubCubicPlan`** (`crates/synop-compute/src/subcubic.rs`): Deterministic execution plan (`select`, `select_for_profile`) exposing `theoretical_flop_ratio`, `sub_gemm_count`, `k1_count`, `k4_count`, `mainloop_schedule`, `precision`, and `enable_permutation`.
- **`SubCubicPermutationPlan`** (`crates/synop-compute/src/subcubic.rs`): Forward/inverse row, $K$, and column permutations (`identity`, `build_balanced`, and pair-preserving SwiGLU balancing) equalizing quadrant dynamic range for low-precision stability.
- **`PrecomputedWeightInputSums`** (`crates/synop-compute/src/subcubic.rs`): Cached Winograd weight operands `(b00, b10, b11, t0, t1, t2, t3)` + stored `k_perm`/`col_perm`/`inv_col_perm` (`precompute`, `memory_bytes`) eliminating runtime weight-side additions.
- **`subcubic_matmul`**, **`subcubic_matmul_with_cached_weights`**, **`pack_swiglu_interleaved_weights`**, **`subcubic_matmul_swiglu_fused`** (`crates/synop-compute/src/subcubic.rs`): End-to-end CPU + NVRTC CUDA (`synop_subcubic_k1_input_sums_f32`, `synop_subcubic_w_input_sums_f32`, `synop_subcubic_k4_output_combine_evt_f32`) Strassen–Winograd GEMM and column-interleaved fused SwiGLU kernels.

---

### 10.3 SubCubic-LLM TP Communication Overlap & 4-State KV↔$I^W$ Dyadic Memory Controller

**Paper Citation**
- **A. Jangda (2026)**, **SubCubic-LLM**, `arXiv:2612.40290` (Sections 5–6: Quadrant Dependency Interleaving & Dynamic KV/$I^W$ Memory Co-Management).

**Object-by-Object Breakdown (`synop-dist::subcubic_comm` & `synop-serve::exec::subcubic_kv`)**
- **`SwSubProductId`**, **`SwOutputQuadrant`**, **`SwOutputDependencyGraph`** (`crates/synop-dist/src/subcubic_comm.rs`): Bitmask dependency DAG (`M0..M6` -> `C00:{M0,M1}`, `C01:{M0,M2,M3,M5}`, `C11:{M0,M2,M3,M4}`, `C10:{M0,M2,M3,M4,M6}`) with `newly_ready_quadrants`, `validate_topological_order`, and `validate_schedule`.
- **`TileOpStep`**, **`TileInterleaveStats`**, **`SubCubicTileInterleaver`** (`crates/synop-dist/src/subcubic_comm.rs`): Contrasts `build_naive_schedule` (max idle gap `2` waves) against `build_interleaved_schedule` (adjacent two-tile interleaving reducing max idle wave gap to `<= 1` with at most 2 tiles live).
- **`CommWarpDescriptor`**, **`CommOverlapTelemetry`**, **`DispatchedQuadrantCollective`**, **`SubCubicCommQueue`**, **`AllRanksQuadrantTiles`**, **`subcubic_tp_allreduce_overlapped_all_ranks`**, **`subcubic_tp_allreduce_overlapped`** (`crates/synop-dist/src/subcubic_comm.rs`): Bounded asynchronous communication queue dispatching completed output quadrants to `NcclCollectiveBackend` in overlap with remaining sub-GEMM waves.
- **`DEFAULT_SW1_FLOP_FACTOR`**, **`DEFAULT_SW2_FLOP_FACTOR`**, **`SubCubicKvIwState`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Exact `#[repr(u8)]` 4-state dynamic memory FSM (`LowKtFullIw = 0`, `HighKtFullIw = 1`, `LargeKtPartialIw = 2`, `FreeKtPartialIw = 3`) under `#![forbid(unsafe_code)]` and `INV-5` (zero Layer 6 imports).
- **`dyadic_eviction_order`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): BFS binary-partition midpoint permutation (e.g., `8 -> [4, 2, 6, 1, 3, 5, 7, 0]`) maximizing GPU-resident layer spacing between CPU-evicted $I^W$ groups.
- **`SubCubicRooflineParams`**, **`CubicFallbackReason`**, **`IwStreamDescriptor`**, **`SubCubicExecutionChoice`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Deterministic roofline estimator (`rtx_a6000_ada`, `h100_pcie_gen5`, `blackwell_b200`) enforcing `SubCubicGpuCached`, `SubCubicCpuStreamed` (Prefill), or `CubicFallback` (`BelowDimensionThreshold` / `StreamExceedsComputeDecodeCutoff` / `HostBufferUnavailable`).
- **`SubCubicKvControllerConfig`**, **`LayerGroupResidence`**, **`EvictionReceipt`**, **`SubCubicControllerTelemetry`**, **`SubCubicWeightKvController`** (`crates/synop-serve/src/exec/subcubic_kv.rs`): Stateful HBM byte-conserving controller coupling `PagedKvPool` pressure (`on_kv_pool_pressure`, `on_kv_pool_freed`), dyadic eviction (`evict_next_group`), reverse-dyadic restoration (`restore_next_group`), per-layer execution planning (`plan_layer_execution`), and bounded 64-entry transition history.

---

## Complete Verified Bibliography

| # | Authors & Year | Paper Title | Venue / Identifier | Primary SynOP Crate & Objects |
|---:|---|---|---|---|
| 1 | Rouhani et al. (2023) | *Microscaling Data Formats for Deep Learning* | `arXiv:2310.10537` (OCP MX v1.0) | `synop-dtype`: `Mxfp4Codec`, `Mxfp6E2M3Codec`, `Mxfp6E3M2Codec`, `Mxfp8E4M3Codec`, `Mxfp8E5M2Codec`, `F8E8M0FNU` |
| 2 | Micikevicius et al. (2022) | *FP8 Formats for Deep Learning* | `arXiv:2209.05433` | `synop-dtype`: `Fp8Codec`, `F8E4M3FN`, `F8E5M2`, `swar_has_nan_u64` |
| 3 | Dettmers et al. (2023) | *QLoRA: Efficient Finetuning of Quantized LLMs* | NeurIPS 2023, `arXiv:2305.14314` | `synop-dtype`: `Nf4DoubleQuantCodec`, `BnbFp4Codec` |
| 4 | Xiao et al. (2023) | *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* | ICML 2023, `arXiv:2211.10438` | `synop-inspect`: `ActivationDistributionProbe`, `ChannelEqualizationPlan` |
| 5 | Lin et al. (2024) | *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* | MLSys 2024, `arXiv:2306.00978` | `synop-dtype`: `AwqInt4Codec` |
| 6 | Frantar et al. (2023) | *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* | ICLR 2023, `arXiv:2210.17323` | `synop-dtype`: `GptqInt4Codec` |
| 7 | Ma et al. (2024) | *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* | `arXiv:2402.17764` | `synop-dtype`: `BitNet158Codec` |
| 8 | Badri & Shaji (2023) | *Half-Quadratic Quantization of Large Machine Learning Models* | Mobius Labs Technical Report | `synop-dtype`: `HqqInt4Codec`, `HqqInt2Codec` |
| 9 | Zandieh, Daliri & Han (2025) | *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead* | AAAI 2025, `arXiv:2406.03482` | `synop-dtype`: `qjl_sketch_residual_into`, `qjl_residual_inner_product` |
| 10 | Zandieh, Daliri, Hadian & Mirrokni (2025) | *TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate* | `arXiv:2504.19874` | `synop-dtype`: `TurboQuantCodec`, `TurboQuantVector`, `rht_forward_inplace` |
| 11 | Salmon, Moraes, Dror & Shaw (2011) | *Parallel Random Numbers: As Easy as 1, 2, 3* | SC11 (Best Paper) | `synop-dtype`: `Philox4x32`, `PhiloxKey`, `PhiloxRng`, `RngDomain` |
| 12 | Lemire (2019) | *Fast Random Integer Generation in an Interval* | ACM TOMACS 2019, `arXiv:1805.10941` | `synop-dtype`: `PhiloxRng` bounded integer sampling |
| 13 | Smith (1962) | *Algorithm 116: Complex division* | CACM 5(8):435 | `synop-dtype`: `ComplexScalar`, `Complex64`, `Complex128`, `Complex256` |
| 14 | Duchi, Shalev-Shwartz, Singer & Chandra (2008) | *Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions* | ICML 2008 | `synop-math`: `Manifold::Simplex` projection |
| 15 | Halko, Martinsson & Tropp (2011) | *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions* | SIAM Review 53(2), `arXiv:0909.4061` | `synop-tensor`: `RandomizedSpectralEngine::randomized_svd` |
| 16 | Higham (2005) | *The Scaling and Squaring Method for the Matrix Exponential Revisited* | SIAM J. Matrix Anal. Appl. 26(4) | `synop-tensor`: `ExactDecompositionEngine::matrix_exp` |
| 17 | Saad & Schultz (1986) | *GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems* | SIAM J. Sci. Stat. Comput. 7(3) | `synop-tensor`: `KrylovIterativeSolver::solve_gmres` |
| 18 | Hestenes & Stiefel (1952) | *Methods of Conjugate Gradients for Solving Linear Systems* | J. Res. Nat. Bur. Standards 49(6) | `synop-tensor`: `KrylovIterativeSolver::solve_cg`, `solve_pcg` |
| 19 | Lanczos (1950) | *An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators* | J. Res. Nat. Bur. Standards 45(4) | `synop-tensor`: `KrylovIterativeSolver::solve_minres` |
| 20 | Hutchinson (1990) | *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines* | Commun. Stat. Simul. Comput. 19(2) | `synop-tensor` & `synop-inspect`: `hutchinson_trace`, `JacobianLens` |
| 21 | Chen, Xu, Zhang & Guestrin (2016) | *Training Deep Nets with Sublinear Memory Cost* | `arXiv:1604.06174` | `synop-graph`: `IrNode::remat_epoch`, `TracedTensor::checkpoint`, `cse_pass` |
| 22 | Loshchilov & Hutter (2019) | *Decoupled Weight Decay Regularization* | ICLR 2019, `arXiv:1711.05101` | `synop-math`: `AdamW` |
| 23 | Jordan et al. (2024); Liu et al. (2025) | *Muon is Scalable for LLM Training* | `arXiv:2502.16982` | `synop-math`: `Muon`, `muon_newton_schulz_5` |
| 24 | Chen et al. (2023) | *Symbolic Discovery of Optimization Algorithms* (Lion) | NeurIPS 2023, `arXiv:2302.06675` | `synop-math`: `Lion` |
| 25 | Shazeer & Stern (2018) | *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost* | ICML 2018, `arXiv:1804.04235` | `synop-math`: `Adafactor` |
| 26 | Liu & Nocedal (1989) | *On the limited memory BFGS method for large scale optimization* | Mathematical Programming 45 | `synop-math`: `Lbfgs` |
| 27 | Foret, Kleiner, Mobahi & Neyshabur (2021) | *Sharpness-Aware Minimization for Efficiently Improving Generalization* | ICLR 2021, `arXiv:2010.01412` | `synop-math`: `Sam` |
| 28 | Kwon, Kim, Park & Choi (2021) | *ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks* | ICML 2021, `arXiv:2102.11600` | `synop-math`: `Sam` (adaptive scaling mode) |
| 29 | Ren et al. (2021) | *ZeRO-Offload: Democratizing Billion-Scale Model Training* | USENIX ATC 2021, `arXiv:2101.06840` | `synop-math` & `synop-dist`: `AsyncGradOffloader`, `CpuOffloadPolicy` |
| 30 | Gupta, Koren & Singer (2018) | *Shampoo: Preconditioned Stochastic Tensor Optimization* | ICML 2018, `arXiv:1802.09568` | Positioning reference (`Muon` / `Lbfgs`) |
| 31 | Vyas et al. (2025) | *SOAP: Improving and Stabilizing Shampoo using Adam* | ICLR 2025, `arXiv:2409.11321` | Positioning reference (`Muon` / `AdamW`) |
| 32 | Defazio et al. (2024) | *The Road Less Scheduled* (Schedule-Free) | NeurIPS 2024, `arXiv:2405.15682` | Positioning reference (`LrScheduler` / `ReduceLROnPlateau`) |
| 33 | Rajbhandari, Rasley, Ruwase & He (2020) | *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* | SC20, `arXiv:1910.02054` | `synop-dist`: `FsdpShardedParam`, `ReshardAfterForwardPolicy` |
| 34 | Zhao et al. (2023) | *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel* | PVLDB 16(12), `arXiv:2304.11277` | `synop-dist`: `fully_shard`, `FullyShardedModel`, `DeviceMesh`, `DTensor` |
| 35 | Shoeybi et al. (2019) | *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* | `arXiv:1909.08053` | `synop-dist`: `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` |
| 36 | Narayanan et al. (2021) | *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* | SC21, `arXiv:2104.04473` | `synop-dist`: `PipelineSchedule1F1B`, `Interleaved1F1BSchedule` |
| 37 | Liu, Zaharia & Abbeel (2024) | *Ring Attention with Blockwise Transformers for Near-Infinite Context* | ICLR 2024, `arXiv:2310.01889` | `synop-dist`: `RingAttentionCp`, `ZigZagRingAttentionCp` |
| 38 | Jacobs et al. (2023) | *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models* | `arXiv:2309.14509` | `synop-dist`: `UlyssesAllToAllCp` |
| 39 | Fang & Zhao (2024) | *USP: A Unified Sequence Parallelism Approach for Long Context Generative AI* | `arXiv:2405.07719` | `synop-dist`: `HybridUlyssesRingCp` |
| 40 | Qi, Wan, Huang & Lin (2024) | *Zero Bubble Pipeline Parallelism* | ICLR 2024, `arXiv:2401.10241` | `synop-dist`: `ZeroBubblePpSchedule`, `ZeroBubbleVariant` |
| 41 | DeepSeek-AI (2024) | *DeepSeek-V3 Technical Report* (DualPipe) | `arXiv:2412.19437` | `synop-dist`: `DualPipeSchedule`, `DpAttnEpFfnRouter` |
| 42 | Kipf & Welling (2017) | *Semi-Supervised Classification with Graph Convolutional Networks* | ICLR 2017, `arXiv:1609.02907` | `synop-nn`: `GcnConv` |
| 43 | Veličković et al. (2018) | *Graph Attention Networks* | ICLR 2018, `arXiv:1710.10903` | `synop-nn`: `GatV2Conv` (superset dynamic attention) |
| 44 | Brody, Alon & Yahav (2022) | *How Attentive are Graph Attention Networks?* (GATv2) | ICLR 2022, `arXiv:2105.14491` | `synop-nn`: `GatV2Conv` |
| 45 | Hamilton, Ying & Leskovec (2017) | *Inductive Representation Learning on Large Graphs* (GraphSAGE) | NeurIPS 2017, `arXiv:1706.02216` | `synop-nn`: `GraphSageConv` |
| 46 | Xu, Hu, Leskovec & Jegelka (2019) | *How Powerful are Graph Neural Networks?* (GIN) | ICLR 2019, `arXiv:1810.00826` | `synop-nn`: `GinConv` |
| 47 | Gilmer et al. (2017) | *Neural Message Passing for Quantum Chemistry* (MPNN) | ICML 2017, `arXiv:1704.01212` | `synop-nn`: `MpnnEdgeConv` |
| 48 | Schlichtkrull et al. (2018) | *Modeling Relational Data with Graph Convolutional Networks* (R-GCN) | ESWC 2018, `arXiv:1703.06103` | `synop-nn`: `RGcnConv` |
| 49 | Rampášek et al. (2022) | *Recipe for a General, Powerful, Scalable Graph Transformer* (GraphGPS) | NeurIPS 2022, `arXiv:2205.12454` | `synop-nn`: `GraphTransformerGpsBlock` |
| 50 | Neftci, Mostafa & Zenke (2019) | *Surrogate Gradient Learning in Spiking Neural Networks* | IEEE SPM 2019, `arXiv:1901.09948` | `synop-dtype` & `synop-nn`: `SurrogateKind`, `SurrogateEvaluator` |
| 51 | Fang et al. (2021) | *Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks* (PLIF) | ICCV 2021, `arXiv:2007.05785` | `synop-nn`: `PlifNeuron` |
| 52 | Bellec et al. (2018) | *Long short-term memory and learning-to-learn in networks of spiking neurons* (LSNN) | NeurIPS 2018, `arXiv:1803.09574` | `synop-nn`: `AlifNeuron` |
| 53 | Bellec et al. (2020) | *A solution to the learning dilemma for recurrent networks of spiking neurons* (e-prop) | Nature Communications 11:3625 | `synop-nn`: `EpropLinear` |
| 54 | Izhikevich (2003) | *Simple Model of Spiking Neurons* | IEEE Trans. Neural Networks 14(6) | `synop-nn`: `IzhikevichNeuron` |
| 55 | Brette & Gerstner (2005) | *Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity* | J. Neurophysiology 94(5) | `synop-nn`: `AelifNeuron`, `AelifSpikingBlock` |
| 56 | Zhou et al. (2023) | *Spikformer: When Spiking Neural Network Meets Transformer* | ICLR 2023, `arXiv:2209.15425` | `synop-nn`: `SpikformerBlock`, `SpikformerConfig` |
| 57 | Chen, Rubanova, Bettencourt & Duvenaud (2018) | *Neural Ordinary Differential Equations* | NeurIPS 2018, `arXiv:1806.07366` | `synop-math`: `NeuralOdeAdjoint` |
| 58 | Bai, Kolter & Koltun (2019) | *Deep Equilibrium Models* | NeurIPS 2019, `arXiv:1909.01377` | `synop-math`: `ImplicitIftSolver` |
| 59 | Li et al. (2021) | *Fourier Neural Operator for Parametric Partial Differential Equations* | ICLR 2021, `arXiv:2010.08895` | `synop-nn`: `SpectralConv2d`, `Fno2dBlock` |
| 60 | Raissi, Perdikaris & Karniadakis (2019) | *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear PDEs* | J. Comput. Phys. 378 | `synop-math`: `pinn_pde_derivatives` |
| 61 | Sun et al. (2024) | *Learning to (Learn at Test Time): RNNs with Expressive Hidden States* (TTT) | ICML 2025, `arXiv:2407.04620` | `synop-nn`: `TttLinearBlock` |
| 62 | Liu et al. (2025) | *KAN: Kolmogorov-Arnold Networks* | ICLR 2025, `arXiv:2404.19756` | Positioning reference (`Fno2dBlock` / `NeuralOdeAdjoint` / `pinn_pde_derivatives`) |
| 63 | Glorot & Bengio (2010) | *Understanding the Difficulty of Training Deep Feedforward Neural Networks* | AISTATS 2010 (PMLR 9) | `synop-nn`: `xavier_uniform`, `xavier_normal` |
| 64 | He, Zhang, Ren & Sun (2015) | *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification* | ICCV 2015, `arXiv:1502.01852` | `synop-nn`: `kaiming_uniform`, `kaiming_normal` |
| 65 | Saxe, McClelland & Ganguli (2014) | *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks* | ICLR 2014, `arXiv:1312.6120` | `synop-nn` & `synop-inspect`: `orthogonal`, `DynamicalIsometryProfile` |
| 66 | Mezzadri (2007) | *How to Generate Random Matrices from the Classical Compact Groups* | Notices of the AMS, `arXiv:math-ph/0609050` | `synop-nn`: `orthogonal` (Haar sign correction) |
| 67 | Yao, Gholami, Keutzer & Mahoney (2020) | *PyHessian: Neural Networks Through the Lens of the Hessian* | IEEE BigData 2020, `arXiv:1912.07145` | `synop-inspect`: `HessianSpectrumProbe`, `HessianSpectrumReport` |
| 68 | Kornblith, Norouzi, Lee & Hinton (2019) | *Similarity of Neural Network Representations Revisited* | ICML 2019, `arXiv:1905.00414` | `synop-inspect`: `RepresentationSimilarityProbe` (Linear CKA) |
| 69 | Martin & Mahoney (2021) | *Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning* | JMLR 22(165), `arXiv:1810.01075` | `synop-inspect`: `ParamMatrixSpectralAnalyzer` (ESD / Hill $\hat{\alpha}$) |
| 70 | Strassen (1969) | *Gaussian Elimination is not Optimal* | Numerische Mathematik 13(4):354–356 | `synop-compute`: `SubCubicRecursion`, `subcubic_matmul` |
| 71 | Winograd (1971) | *On Multiplication of 2×2 Matrices* | Linear Algebra and its Applications 4(4):381–388 | `synop-compute`: 8-input / 7-product / 7-output `subcubic.rs` & `subcubic_sw.cu` |
| 72 | Chen, Kerr, Cai, Kosaian, Wu, Ding & Xie (2024) | *EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree* (+ NVIDIA CUTLASS 3.x CuTe) | ASPLOS '24, DOI `10.1145/3620666.3651369` | `synop-compute`: `CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, `PrologueVisitor`, `EpilogueNode`, `EvtPlan`, `evt_matmul` |
| 73 | Jangda (2026) | *SubCuber: Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels* | PACMPL / PLDI 2026 | `synop-compute`: `SubCubicPlan`, `subcubic_sw.cu` ($\mathcal{K}_1 + 6\times\mathcal{K}_4$ fusion) |
| 74 | Jangda (2026) | *SubCubic-LLM: Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms* | `arXiv:2612.40290` | `synop-compute`, `synop-dist`, `synop-serve`: `SubCubicPermutationPlan`, `PrecomputedWeightInputSums`, `subcubic_matmul_swiglu_fused`, `SwOutputDependencyGraph`, `SubCubicTileInterleaver`, `SubCubicCommQueue`, `SubCubicWeightKvController`, `dyadic_eviction_order` |
