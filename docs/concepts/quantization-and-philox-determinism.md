# What Are Block Quantization and Philox Determinism?

:::tldr
- **Goal** | Understand SynOP's block quantization formats (FP8, GGUF K-quants, NF4, MXFP4) and counter-based `PhiloxRng` determinism.
- **Core Idea** | Share per-block scales to shrink weights to 2–8 bits, and replace global RNG state with pure `(key, counter)` math.
- **Guarantee** | Branchless 8-lane SWAR NaN checks on FP8, unbiased Lemire bounded sampling, and 13 isolated `RngDomain` streams.
:::

---

## 1. What Is Block Quantization?

**Block quantization** groups `N` consecutive floats (such as 32, 64, or 256) and stores one shared scale per block instead of one full FP32 exponent per weight. This cuts memory bandwidth while preserving local dynamic range.

`synop-dtype` implements four major families in `#![no_std]` Rust with exact compile-time block sizes. Every FP8 wrapper is verified at `1 byte`, and every codec exposes deterministic encode/decode paths.

:::cards
@card [1 BYTE] FP8 Family (9 Wrappers)
`F8E4M3FN`, `F8E5M2`, `F8E3M4`, `F8E4M3`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E4M3B11FNUZ`, `F8E8M0FNU`, and `F8E5M3FNU`. Includes branchless 8-lane `swar_has_nan_u64` checks.

@card [GGUF] K-Quants & Legacy Blocks
Fixed byte layouts: `Q4_0` (18B/32), `Q8_0` (34B/32), `IQ4_NL` (18B/32), `Q4_K` (144B/256), `Q5_K` (176B/256), `Q6_K` (210B/256), and `IQ2_XXS` (66B/256).

@card [QLORA] NF4 Double Quantization
`Nf4DoubleQuantCodec` (8B) uses `block_size: 64`, `dq_group_size: 256`, and `msb_first_nibbles: true`. Maps 4-bit indices through the 16-entry `NF4_LUT` in `[-1.0, +1.0]`.

@card [OCP] MXFP4 Microscaling (`0 B` ZST)
`Mxfp4Codec` packs 32 `FP4_E2M1FN` elements into 16 data bytes plus one `F8E8M0FNU` shared power-of-two scale (`2^-127..=2^127`, `0xFF` = `NaN`).
:::

---

## 2. What Is `Philox4x32-10` and Why Global RNG Fails?

A **counter-based PRNG** computes random bits as a stateless mathematical function of `(key, counter)`. `Philox4x32` runs 10 rounds of multiply-high mixing with fixed constants (`M0 = 0xD251_1F53`, `M1 = 0xCD9E_8D57`, `W0 = 0x9E37_79B9`, `W1 = 0xBB67_AE85`).

By contrast, global `torch.manual_seed` mutates one shared cursor across every kernel and layer. Thread scheduling, batch splits, or adding one logging draw silently shift every downstream random number.

:::compare
@col bad Global Stateful Seed (`torch.manual_seed`)
- One mutable generator shared by dropout, data shuffle, diffusion, and token sampling.
- Adding a single telemetry draw or changing worker count alters all later tensors.
- `% bound` introduces modulo bias on non-power-of-two vocabulary or dataset sizes.
- 24-bit `f32` uniforms quantize small probabilities and risk `ln(0)` in Gumbel-Max.

@col good SynOP `PhiloxRng` + 13 `RngDomain` Tags
- Pure 16-byte `#[repr(C)] PhiloxKey` + `u64` counter produces identical outputs on any device or thread order.
- `PhiloxKey::from_seed_domain` folds one of 13 unique 64-bit `RngDomain` tags via 10-round `fold_in`.
- Lemire multiply-high rejection (`sample_bounded_u32` / `u64`) eliminates modulo bias completely.
- Strict open-interval 53-bit `f64` (`sample_open01_f64`) eliminates 24-bit bias and prevents `ln(0)`.
:::

```mermaid
flowchart TD
    subgraph SEED["Root Seed &amp; Domain Separation"]
        ROOT["User Seed (u64)"]:::copper
        DOM["13 RngDomain 64-bit Tags<br/>WEIGHT_INIT .. TELEMETRY"]:::teal
        FOLD["PhiloxKey::from_seed_domain_stream()<br/>10-round fold_in(domain).fold_in(stream_id)"]:::teal
    end

    subgraph ENGINE["Philox4x32-10 Counter Engine"]
        BLK["PhiloxRng (4-word block cache)<br/>4x fewer cipher calls than stateless index"]:::teal
        OUT1["53-bit f64 open (0, 1)<br/>Box-Muller / Gumbel-Max"]
        OUT2["Lemire Rejection Bounds<br/>Unbiased u32/u64 + Fisher-Yates shuffle"]
        OUT3["Rademacher {-1.0, +1.0}<br/>Stochastic Rounding (PhiloxKey)"]
    end

    ROOT --> FOLD
    DOM --> FOLD
    FOLD --> BLK
    BLK --> OUT1 & OUT2 & OUT3
```

---

## 3. Caching, Forking & Unbiased Sampling Steps

:::steps
#### 1. Derive a domain-separated `PhiloxKey`
Call `PhiloxRng::from_seed(seed, RngDomain::DLM_SAMPLE)` or `PhiloxKey::from_seed_domain_stream(seed, domain, stream_id)`. Identical `(seed, counter)` pairs in different subsystems never share a keystream.

#### 2. Fork independent child streams with `fork(sub_tag)`
`PhiloxRng::fork` applies full 10-round `fold_in(sub_tag)` to derive an uncorrelated child generator. Per-layer or per-rank workers reproduce bit-identical streams regardless of launch order.

#### 3. Amortize cipher evaluations with the 4-word block cache
`PhiloxRng` buffers each `[u32; 4]` output block (`block_idx`, `buf`, `lane`) and refills every four `u32` draws. That cuts `Philox4x32` evaluations by 4x compared to stateless per-element indexing.

#### 4. Draw exact uniforms, bounds, or shuffles
Use `next_open01_f64()` for `ln(u)` transforms, `next_bounded_u64(bound)` for zero-bias indexing, and `shuffle(slice)` for unbiased in-place Fisher-Yates permutations.
:::

---

## 4. Reference Tables: Quantization & All 13 `RngDomain` Tags

:::details Quantization Block Layouts & Effective Precision
| Format / Struct | Block Elements | Packed Bytes | Bits / Weight (approx.) | Key Detail |
| :--- | :---: | :---: | :---: | :--- |
| FP8 (`F8E4M3FN` .. `F8E5M3FNU`) | 1 | `1 B` | 8.00 | 9 wrappers; `DECODE_LUT[256]`; 8-lane SWAR NaN check |
| `GgufQ8_0Block` | 32 | `34 B` | 8.50 | 32×`i8` + 2B scale |
| `GgufQ4_0Block` / `GgufIq4NlBlock` | 32 | `18 B` | 4.50 | 16B packed nibbles + 2B scale |
| `GgufQ4KBlock` | 256 | `144 B` | 4.50 | K-quant super-block with packed sub-block scales |
| `GgufQ5KBlock` | 256 | `176 B` | 5.50 | 5-bit K-quant super-block |
| `GgufQ6KBlock` | 256 | `210 B` | 6.56 | 6-bit K-quant super-block |
| `GgufIq2XxsBlock` | 256 | `66 B` | 2.06 | Ultra-low-bit importance-quantized block |
| `Mxfp4Codec` (`0 B` ZST) | 32 | `16 B` + `1 B` scale | 4.25 | `FP4_E2M1FN` data + shared `F8E8M0FNU` pow2 scale |
| `Nf4DoubleQuantCodec` (`8 B`) | 64 (`dq=256`) | `32 B` nibbles + dq scale | ~4.13 | 16-entry `NF4_LUT` in `[-1.0, +1.0]`, MSB-first nibbles |
:::

:::details All 13 Canonical `RngDomain` 64-bit Separation Tags
| Constant | Hex Tag | Isolated Subsystem |
| :--- | :--- | :--- |
| `WEIGHT_INIT` | `0x5749_4E49_5400_0001` | Parameter initialization |
| `DROPOUT` | `0x4452_4F50_4F55_5402` | Dropout masks |
| `DIFFUSION_INIT` | `0x4449_4646_494E_4903` | Initial diffusion latent noise |
| `DIFFUSION_STEP` | `0x4449_4646_5354_4504` | Denoising step noise injection |
| `DIFFUSION_TIMESTEP` | `0x4449_4646_5449_4D05` | Training timestep sampling |
| `DLM_CORRUPT` | `0x444C_4D43_4F52_5206` | Diffusion LM token masking / corruption |
| `DLM_SAMPLE` | `0x444C_4D53_414D_5007` | Diffusion LM reverse sampling |
| `DLM_REMASK` | `0x444C_4D52_454D_4108` | Diffusion LM confidence remasking |
| `TOKEN_SAMPLE` | `0x544F_4B53_414D_5009` | Autoregressive token sampling |
| `SPEC_VERIFY` | `0x5350_4543_5645_520A` | Speculative decoding verification |
| `DATA_SHUFFLE` | `0x4441_5441_5348_550B` | Dataset / batch Fisher-Yates shuffling |
| `SKETCH_LINALG` | `0x534B_4554_4348_4C0C` | Randomized linear-algebra sketching |
| `TELEMETRY` | `0x5445_4C45_4D45_540D` | Sampling / diagnostics telemetry |
:::
