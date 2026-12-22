# Block Quantization and `Philox` Deterministic RNG

:::tldr
- **Problem Solved** | Excessive memory and bandwidth costs of `f32` weights and KV vectors, wasted block scale range from outliers, plus irreproducible experiments, modulo bias, and `ln(0)` errors caused by sharing global mutable RNG state.
- **Execution Path** | Fixed-layout block quantization (`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`) + `Philox` orthogonal-rotation online **TurboQuant** (`RHT` + `Lloyd-Max` + `1-bit QJL`) + stateless `(key, counter)` `Philox4x32-10` · `13` isolated `RngDomain` tags
- **Runtime Cost** | `4`-word block caching cuts `Philox` invocations by 4×; compresses weights down to `2.06`–`8.50` bits per weight and online KV vectors to `3`–`4` bits with `TurboQuant` (up to `4.7×` over FP16).
:::

---

## 1. Core Terms to Know First

This section defines the quantization and RNG terms used throughout this primer.

- **Block Quantization**: A compression scheme that groups `N` consecutive real numbers (e.g., `32`, `64`, or `256`) into a block and stores **one shared scale factor** per block instead of giving every element its own exponent bits. It preserves relative magnitudes inside each block while dramatically cutting storage size and memory bandwidth.
- **Nibble and LUT (Lookup Table)**: A **nibble** is a `4-bit` unit, half of a byte (`8 bits`), packing two values per byte. A **LUT** precomputes frequently used real values in a small array so weights only need to store short indices into that table.
- **`FP8` / `GGUF` / `NF4` / `MXFP4` / `NVFP4`**:
  - **`FP8`**: `1-byte (8-bit)` floating-point formats (`E4M3` has 4 exponent / 3 mantissa bits for precision; `E5M2` favors dynamic range).
  - **`GGUF` K-quant**: Fixed-byte block formats packing weights and scales over `32` or `256` elements (`Q4_0`, `Q8_0`, `Q4_K`–`Q6_K`, `IQ2_XXS`).
  - **`NF4` (NormalFloat 4-bit)**: The `QLoRA` format using a `16`-entry `LUT` tailored to normally distributed weights, plus double quantization that compresses the block scales themselves.
  - **`MXFP4`**: The `OCP` microscaling standard pairing `32` `4-bit` floats with one `1-byte` power-of-two shared scale (`F8E8M0FNU`).
  - **`NVFP4`**: A two-level scaled `4-bit` format for NVIDIA Blackwell (`QuantScheme::Nvfp4E2M1`). Every `16` `FP4 E2M1` elements (`8 B`) share a `1 B` block scale (`F8E4M3FN`), wrapped by a tensor-wide `f32` global scale (half the block size of `MXFP4` for better outlier handling, with a zero-block guard returning `0.0` instead of `NaN` when `s_eff == 0.0`).
- **TurboQuant (`TurboQuant_mse` · `TurboQuant_prod`)**: A **data-oblivious online vector and KV-cache quantization** method proposed by Google Research. Requiring no offline calibration or per-block min/max metadata, it (1) derives deterministic signs from `Philox4x32` to apply an `O(d log d)` **Randomized Fast Walsh-Hadamard Transform (RHT)** orthogonal rotation that spreads outlier energy evenly across all coordinates, and (2) quantizes each coordinate with information-theoretically optimal **Lloyd-Max scalar centroids (`2`/`3`/`4`-bit)** for $\mathcal{N}(0, 1)$ (`TurboQuant_mse`). For bias-sensitive operations such as attention inner products ($\langle q, k \rangle$), it (3) appends a **1-bit QJL (Quantized Johnson-Lindenstrauss) sign sketch** of the `(b-1)`-bit MSE residual $r = x - \hat{x}_{\text{mse}}$, yielding a mathematically **unbiased inner-product estimator** (`TurboQuant_prod`).
- **`PRNG` (Pseudo-Random Number Generator)**: An algorithm that generates a seemingly random sequence deterministically from a seed number.
- **Global-stateful RNG vs. Counter-based RNG**: A **global-stateful RNG** (like `torch.manual_seed`) shares a single mutable cursor across the entire process—one extra draw changes every subsequent value. A **counter-based RNG** (`Philox4x32-10`) is a pure function mapping `(key, counter)` directly to outputs with no mutable cursor, so the same coordinates always produce the exact same values regardless of call order or thread scheduling.
- **Modulo Bias**: When truncating a random integer to `[0, bound)` via naive remainder (`r % bound`), lower remainders appear slightly more often than upper ones whenever `bound` does not divide `2^32` or `2^64`.
- **Open Interval `(0, 1)` and `ln(0)`**: A range excluding both `0` and `1`. Gumbel-Max sampling and the Box-Muller transform compute `ln(u)`, so drawing `u == 0.0` would produce `-Inf`.

---

## 2. The Problem and SynOP's Approach

For models with tens or hundreds of billions of parameters stored in `f32` (`4 bytes` per element), **memory bandwidth for reading weights**—not just capacity—bottlenecks inference. Meanwhile, sharing one global RNG entangles dropout, data shuffling, diffusion noise, and token sampling so that inserting a single logging draw alters an entire experiment.

In `synop-dtype`, SynOP addresses both issues with two principles:

1. **Fixed-layout block quantization + orthogonal-rotation online quantization (TurboQuant)**: Weight formats (`FP8`, `GGUF`, `NF4`, `MXFP4`, `NVFP4`) use compile-time fixed block sizes (with 8-lane bitwise `SWAR` for `FP8` `NaN` scanning), while live KV-cache and embedding vectors are compressed with zero per-block metadata via `#![no_std]` **TurboQuant** (`synop-dtype/src/turboquant.rs`) combining `Philox4x32` orthogonal rotation, Lloyd-Max centroids, and a 1-bit QJL residual sketch.
2. **Domain-isolated counter RNG**: Instead of a single global seed, a `16-byte` `PhiloxKey`, a `u64` counter, and `13` distinct `RngDomain` tags isolate every subsystem from cross-interference. TurboQuant's orthogonal rotation signs and QJL projection matrices also draw directly from `Philox4x32`, guaranteeing bit-exact parity across devices and languages.

---

## 3. Core Architecture

:::cards
@card [FP8 Family] 9 `1 B` Wrappers
Provides `F8E4M3FN`, `F8E5M2`, `F8E3M4`, `F8E4M3`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E4M3B11FNUZ`, `F8E8M0FNU`, and `F8E5M3FNU`, complete with `DECODE_LUT[256]` and branchless 8-lane `swar_has_nan_u64` checking.

@card [GGUF] K-quants and Base Blocks
Fixed-byte layouts: `Q4_0` (`18 B/32`), `Q8_0` (`34 B/32`), `IQ4_NL` (`18 B/32`), `Q4_K` (`144 B/256`), `Q5_K` (`176 B/256`), `Q6_K` (`210 B/256`), and `IQ2_XXS` (`66 B/256`).

@card [NF4 · MXFP4 · NVFP4] Specialized 4-bit Codecs
`Nf4DoubleQuantCodec` (`8 B`) uses `block_size: 64`, `dq_group_size: 256`, and a `16`-entry `NF4_LUT`. `Mxfp4Codec` (`0 B`) packs `32` `FP4_E2M1FN` (`16 B`) + `F8E8M0FNU` (`1 B`); `Nvfp4TwoLevelCodec` (`0 B`) packs `16` `FP4 E2M1` (`8 B`) + `F8E4M3FN` (`1 B`) + an `f32` global scale.

@card [TurboQuant] Orthogonal Rotation + Lloyd-Max + 1-bit QJL
`synop-dtype/src/turboquant.rs` (`#![no_std]`, `#![forbid(unsafe_code)]`, no `libm`). Combines 2-round `Philox4x32` Fast Walsh-Hadamard rotation (`rht_forward_inplace`), optimal `2`/`3`/`4`-bit Lloyd-Max codebooks (`TurboQuant_mse`), and a 1-bit residual QJL sketch for unbiased inner products (`TurboQuant_prod`), with full parity across 6 languages (`Rust` · `Python` · `TypeScript` · `C99/C++20` · `C#` · `Java 23`).

@card [Deterministic RNG] `PhiloxRng` · `13` `RngDomain` Tags
Computes and caches 4-word output blocks from `(key, counter)` with `Philox4x32-10`. Uses Lemire rejection sampling to eliminate modulo bias and strict `53`-bit `f64` `(0, 1)` draws to prevent `ln(0)`.
:::

```mermaid
flowchart TD
    subgraph SEED["Root Seed & Domain Isolation"]
        ROOT["User Seed (u64)"]:::copper
        DOM["13 RngDomain 64-bit Tags<br/>Init · Dropout · Shuffle · Sampling · Diagnostics"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>10-Round fold_in Separates Domains & Streams"]:::teal
    end

    subgraph ENGINE["Philox4x32-10 Counter Engine"]
        BLK["PhiloxRng (4-Word Block Cache)<br/>4x Fewer Round Invocations"]:::teal
        OUT1["53-bit f64 Open Interval (0, 1)<br/>Prevents ln(0) (Box-Muller / Gumbel-Max)"]
        OUT2["Lemire Rejection Bounded Sampling<br/>Unbiased u32/u64 · Fisher-Yates Shuffle"]
        OUT3["Rademacher {-1.0, +1.0}<br/>Stochastic Rounding · TurboQuant RHT/QJL"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 4. Comparison with Traditional Approaches

:::compare
@col bad Global Stateful RNG (`torch.manual_seed`)
- Dropout, data shuffling, diffusion noise, and token sampling share one mutable cursor.
- Adding a single telemetry draw or changing worker counts shifts every downstream tensor.
- `r % bound` introduces modulo bias for vocab or dataset sizes that are not powers of two.
- `24`-bit `f32` uniforms lose small-probability resolution and risk `ln(0)` in Gumbel-Max.

@col good SynOP `PhiloxRng` + `13` `RngDomain` Tags
- Combining a `16 B` `PhiloxKey` with a `u64` counter yields identical outputs regardless of device or thread order.
- `13` unique 64-bit `RngDomain` tags separated via 10-round `fold_in` eliminate cross-subsystem interference.
- Lemire multiply-high rejection (`sample_bounded_u32` / `u64`) removes modulo bias completely.
- Strict open-interval `53`-bit `f64` (`sample_open01_f64`) prevents both precision loss and `ln(0)`.
:::

---

## 5. RNG Derivation and Sampling Flow

:::steps
#### 1. Derive a Domain-Isolated `PhiloxKey`
Create keys with `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` or `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)`. Different subsystems never collide even with the same `(seed, counter)`.

#### 2. Split Independent Child Streams with `fork(sub_tag)`
`PhiloxRng::fork` applies a 10-round `fold_in(sub_tag)` to derive uncorrelated child generators. Per-layer and per-rank workers reproduce bit-identical streams regardless of scheduling order.

#### 3. Amortize Round Calls with the 4-Word Block Cache
`PhiloxRng` keeps its latest `[u32; 4]` block internally, running the encryption rounds only once every 4 `u32` draws.

#### 4. Call the Distribution Helper Matching Your Use Case
Use `next_open01_f64()` before `ln(u)`, `next_bounded_u64(bound)` for unbiased index selection, and `shuffle(slice)` for in-place permutations.
:::

---

## 6. Current Limitations and Caveats

- **Block quantization is lossy**: Compressing `f32` down to `2`–`8` bits inevitably introduces rounding error. Check sensitive layers first with `synop-inspect::QuantSensitivityForensics` (SQNR measurement).
- **FP8 variant compatibility**: `FNUZ` variants (AMD CDNA/MI300, etc.) and `FN` variants (NVIDIA Ada/Hopper, etc.) use different `NaN` bit encodings and exponent biases; select the wrapper matching the target hardware.
- **`NVFP4` hardware scope**: `Nvfp4TwoLevelCodec` and the CPU/generic `quant_matmul` path are verified by unit tests, while the true TensorCore path `cuda_nvfp4_tensorcore_gemm_raw` requires Blackwell (SM100/SM120) hardware.
- **TurboQuant dimension constraint and QJL variance**: The Fast Walsh-Hadamard Transform (`FWHT`) operates strictly on power-of-two vector dimensions `d` (e.g., `32`, `64`, `128`, `256`), returning `TurboQuantError::DimNotPowerOfTwo` otherwise. In addition, while `TurboQuant_prod`'s 1-bit QJL correction is unbiased in expectation (`bias ≈ 0`), any single-seed sample carries $O(\|q\|_2 \|r\|_2 / \sqrt{d})$ variance; `4`-bit (`3b MSE + 1b QJL`) is recommended for precision-sensitive attention heads.

---

:::details Implementation Reference (Block Layouts · `Philox` Constants · 13 `RngDomain` Tags)
`Philox4x32-10` constants: `M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`, `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`. `SWAR` (`SIMD Within A Register`) packs `8` `FP8` bytes into a single `64`-bit integer to check all lanes for `NaN` branchlessly (`swar_has_nan_u64`).

| Format / Struct | Block Elements | Packed Bytes | Bits / Weight (Approx.) | Key Features |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | `1` | `1 B` | `8.00` | `9` wrappers; `DECODE_LUT[256]`; 8-lane SWAR `NaN` check |
| `GgufQ8_0Block` | `32` | `34 B` | `8.50` | `32 × i8` + `2 B` scale |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | `32` | `18 B` | `4.50` | `16 B` packed nibbles + `2 B` scale |
| `GgufQ4KBlock` | `256` | `144 B` | `4.50` | K-quant super-block with sub-block scales |
| `GgufQ5KBlock` | `256` | `176 B` | `5.50` | 5-bit K-quant super-block |
| `GgufQ6KBlock` | `256` | `210 B` | `6.56` | 6-bit K-quant super-block |
| `GgufIq2XxsBlock` | `256` | `66 B` | `2.06` | Ultra-low-bit importance-quantized block |
| `Mxfp4Codec` (`0 B` ZST) | `32` | `16 B` + `1 B` scale | `4.25` | `FP4_E2M1FN` + shared `F8E8M0FNU` (`2^-127..=2^127`, `0xFF`=`NaN`) |
| `Nvfp4TwoLevelCodec` (`0 B` ZST) | `16` | `8 B` + `1 B` + global `f32` | `~4.50` (+`4 B` global) | `FP4 E2M1` + `F8E4M3FN` block scale + `f32` global scale; zero-block guard; fused GPU GEMM entry (`cuda_nvfp4_tensorcore_gemm_raw`) |
| `Nf4DoubleQuantCodec` (`8 B`) | `64` (`dq=256`) | `32 B` nibbles + dq scale | `~4.13` | `[-1.0, +1.0]` `16`-entry `NF4_LUT`, MSB-first nibbles |
| `TurboQuantCodec` (`MSE` 2/3/4b) | `d` (`2^k`, e.g., `128`) | `d·b/8` + `4 B` norm | `2.25` / `3.25` / `4.25` | `Philox4x32` 2-round FWHT orthogonal rotation + $\mathcal{N}(0,1)$ Lloyd-Max centroids; 0 B per-block min/max metadata |
| `TurboQuantCodec` (`Prod` 3/4b) | `d` (`2^k`, e.g., `128`) | `d·(b-1)/8` + `d/8` QJL + `8 B` | `3.50` / `4.50` | `(b-1)`-bit MSE + 1-bit QJL residual sign sketch; unbiased inner-product estimator $\widehat{\langle q, k\rangle}$; exposed across all 6 languages |

| `RngDomain` Constant | Hex Tag | Isolated Subsystem |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | Parameter initialization |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Dropout masks |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | Diffusion initial latent noise |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | Denoising step noise injection |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | Training timestep sampling |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | Diffusion LM token masking / corruption |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | Diffusion LM reverse sampling |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | Diffusion LM confidence remasking |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | Autoregressive token sampling |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | Speculative decoding verification |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | Dataset / batch Fisher-Yates shuffle |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | Randomized linear-algebra sketching |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | Sampling / diagnostic telemetry |
:::
