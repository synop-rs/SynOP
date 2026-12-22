# Tensor Typestates and `NaN`/`Inf` Propagation Prevention

:::tldr
- **Problem Solved** | Not-a-Number (`NaN`) or infinity (`Inf`) values silently propagating into model weights and `AdamW` moments (`m`, `v`), corrupting an entire training run.
- **Execution Path** | Unverified input (`Unverified`) -> Mask-safe (`MaskSafe`) / Strictly finite (`Finite`) -> 4-byte fault flag -> Verified gradients (`VerifiedGrads`) -> `step_verified`
- **Runtime Cost** | `0 B` extra memory for typestate markers; instead of stalling the GPU after every op, checks run once at the step boundary.
:::

---

## 1. Core Terms to Know First

This section defines the numeric-safety terms used throughout this primer.

- **`NaN` (Not a Number)**: A floating-point result for mathematically undefined operations such as `0 / 0`, `√(-1)`, or `Inf - Inf`. Once produced, adding or multiplying it with any normal number keeps yielding `NaN`.
- **`Inf` (`+Inf` / `-Inf`, Infinity)**: Either overflow past the maximum representable `f32` value (about `3.4 × 10^38`) yielding `+Inf`, or divergence in the negative direction such as `log(0)` yielding `-Inf`. In attention, `-Inf` is intentionally placed in masks to suppress future tokens.
- **`FFI` (Foreign Function Interface)**: The boundary where other languages such as Python, C++, C#, or Java call directly into functions inside the Rust SynOP engine. Crossing language rules weakens type guarantees, making unverified arrays or invalid values easy to leak in.
- **Host-Device Synchronization**: Stalling the CPU (host) until the GPU (device) finishes computing so the host can read back a result. Doing this after every op repeatedly drains the GPU pipeline and collapses training throughput.
- **Optimizer Moments (`m`, `v`)**: Buffers where optimizers like `AdamW` accumulate the running mean (`m`) and squared mean (`v`) of past gradients. Once a single `NaN` enters these buffers, every subsequent weight update stays permanently stuck at `NaN`.

---

## 2. The Problem and SynOP's Approach

If even a single `NaN` or `Inf` appears during backpropagation or attention and flows into the optimizer, it permanently poisons the `m` and `v` buffers and the entire parameter set. Conversely, inserting a host-device synchronization after every op to inspect every element destroys training throughput.

CPU and GPU arithmetic units conforming to IEEE-754 (the international standard for floating-point representation and arithmetic) cannot physically prevent `NaN`/`Inf` from being **generated** by `0 / 0` or overflow. Instead, SynOP establishes three boundaries to stop corrupted values from **propagating** into weights:

1. **Typestate separation at input boundaries**: Values arriving from external callers, `FFI`, or checkpoints use a distinct type from verified tensors.
2. **4-byte fault flag during the step**: Rather than stalling on every op, execution only latches fault bits and the first offending op tag.
3. **Single-pass verification right before weight updates**: L2 norm computation and finiteness checking are fused into a single traversal; on failure, the step is aborted before touching weights.

---

## 3. The Three Tensor States and the Fault Flag

Even among `f32` arrays, allowed value ranges depend on purpose. SynOP tracks these with three compile-time states and one 4-byte latch flag.

:::cards
@card [State 1] `Unverified` (Raw Input)
Tensors freshly arriving from `FFI`, disk checkpoints, or external callers. They cannot be passed to finite-only ops until promoted to `Finite` or `MaskSafe` through a verification function.

@card [State 2] `MaskSafe` (No `NaN`/`+Inf`, Allows `-Inf`)
Tensors that legitimately contain `-Inf`, such as causal or padding attention masks. `NaN` and `+Inf` are rejected, and passing through `softmax_mask_safe` sanitizes all-`-Inf` rows into `0.0` probabilities (returning `Finite`) instead of producing `0 / 0 = NaN`.

@card [State 3] `Finite` (No `NaN`, `+Inf`, or `-Inf`)
Tensors confirmed to contain only finite values, such as weights, activations, losses, and RL rewards. They can be passed to ops expecting `MaskSafe` with zero extra copy.

@card [Fault Flag] `DeviceNumericStatus` (`4 B`)
A 4-byte latch that records fault kinds (`NaN`, `+Inf`, `-Inf`) and the first offending op tag (`op_tag`) without host-device synchronization. It is read and cleared to `0` once per step boundary.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: FFI · Checkpoint · External Input
    Unverified --> Finite: verify_finite() (rejects NaN, ±Inf)
    Unverified --> MaskSafe: verify_mask_safe() (rejects NaN, +Inf)
    Finite --> MaskSafe: into_mask_safe() (zero cost)
    Finite --> Finite: add_finite() (overflow checked)
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() (sanitizes all -Inf rows to 0.0)
```

---

## 4. Comparison with Traditional Approaches

:::compare
@col bad Plain Tensor API (Single `f32` Type)
- Weights, `-Inf` attention masks, and unverified `FFI` buffers share the exact same type.
- A single missed mask or `NaN` check can surface thousands of steps later as `loss=nan`.
- `optimizer.step(params, grads)` accepts corrupted gradients and permanently poisons `AdamW` `m` and `v`.
- Turning on per-op sync like `detect_anomaly(True)` to debug stalls the GPU pipeline.

@col good SynOP Typestates + Fault Flag + `VerifiedGrads`
- Passing an `Unverified` tensor to a finite-only op is a compile-time error before execution.
- `softmax_mask_safe` sanitizes `MaskSafe` logits containing all-`-Inf` rows into finite `0.0` probabilities (`Finite`).
- Mid-step, only a 4-byte flag records fault kinds and the first offending tag with no sync stall.
- `Optimizer::step_verified` cannot be called without a verified `VerifiedGrads<'a>` token.
:::

---

## 5. Actual Flow of One Training Step

In mixed-precision training, `GradScaler` multiplies the loss by `scale` before backpropagation to prevent gradient underflow (values shrinking below `f16` range to `0`), then divides back by `scale` before updating. If that overflows `f16`/`f32` into `Inf`, `scale` must back off and the step must be skipped.

In SynOP, `VerifiedGrads::verify`, `clip_and_verify`, and `GradScaler::try_unscale_and_verify` combine this check with L2 norm calculation in a single pass. If any anomaly is found, the entire step is aborted before `params` are modified.

```mermaid
sequenceDiagram
    autonumber
    participant Op as Compute Kernel / FFI Boundary
    participant Flag as DeviceNumericStatus (4 B)
    participant Gate as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Op->>Flag: Latch fault bit & first op_tag on NaN / +Inf / -Inf
    Note over Op,Flag: Flag updated without host-device synchronization
    Gate->>Flag: check_and_clear()
    alt Fault flag latched or non-finite gradient found
        Flag-->>Gate: Err(NonFinite)
        Gate-->>Opt: Ok(None) — backoff scale; weights & (m, v) untouched
    else All gradients finite and flag clean
        Gate->>Gate: Single-pass L2 norm + finiteness check (+ optional clipping)
        Gate-->>Opt: Issue Ok(VerifiedGrads&lt;'a&gt;) (immutable borrow prevents mutation)
        Opt->>Opt: Update weights using verified gradients
    end
```

:::steps
#### 1. Wrap External and `FFI` Inputs as `Unverified`
Tensors coming from disk checkpoints or `FFI` are wrapped with `TypedTensor::<Unverified>::from_raw`. In this state, finite-only ops such as `add_finite` will not compile.

#### 2. Promote to `Finite` or `MaskSafe` at the Entry Boundary
Weights and activations are validated with `verify_finite`, and attention masks with `verify_mask_safe`. Rejected values immediately set fault bits on `ctx.numeric_status()`.

#### 3. Sanitize Masked Logits with `softmax_mask_safe`
Tensors with additive masks stay in `MaskSafe`. Passing them through `softmax_mask_safe` turns even all-`-Inf` rows into finite `0.0` probabilities and returns a `Finite` tensor.

#### 4. Update Weights Only After Issuing `VerifiedGrads<'a>`
`verify`, `clip_and_verify`, or `GradScaler::try_unscale_and_verify` checks both L2 norm and finiteness before issuing the token to `step_verified`. While the token is alive, the borrow checker prevents the gradients from being mutated.
:::

---

## 6. Current Limitations and Caveats

- **Does not prevent IEEE-754 generation inside kernels**: `0 / 0` or overflow can still happen inside a kernel; SynOP blocks corrupted values at the **boundary where they would propagate into weights and optimizer state**.
- **Legacy `Optimizer::step()` compatibility path exists**: Alongside `step_verified()`, the trait also exposes `step()`, which accepts unverified `&[&DenseTensor]`.
- **GPU-kernel wiring of the 4-byte flag is in progress**: The bit layout of `DeviceNumericStatus` is designed for GPU `atomicOr`, but not all GPU kernels currently write to the flag directly. Instead, `VerifiedGrads` detects `NaN`/`Inf` on non-host devices via `l2_norm_sq_f32` (sum of squares, which folds `-Inf` into `+Inf` and reports a tensor index rather than an element index).
- **Entry-check scope**: Elementwise scanning in `verify_finite` / `verify_mask_safe` currently targets host-accessible tensors supporting `as_host_f32()`.
- **Terminal warnings and early diagnostics**: Set `SYNOP_WARN_NON_FINITE=1` to print immediate warnings on faults or overflow skips. To spot excessive logit peaks or entropy collapse before `NaN` occurs, use `synop-inspect::analyze_logit_entropy`.

---

:::details Implementation Reference (Rust Types · Bit Layout · Contracts)
| Symbol | Layout / Signature | Guarantee |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` (`0 B`) | `const` assertion verifies `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()`. |
| `DeviceNumericStatus` | `AtomicU32` (`4 B`) | Lock-free CAS OR-accumulates fault bits while preserving the first `op_tag`. |
| `FLAG_NAN` | Bit 31 (`1u32 << 31`) | Set when `NaN` is observed. |
| `FLAG_POS_INF` | Bit 30 (`1u32 << 30`) | Set when `+Inf` is observed. |
| `FLAG_NEG_INF` | Bit 29 (`1u32 << 29`) | Set when `-Inf` is observed. |
| `OP_TAG_MASK` | Bits 0..=28 (`0x1FFF_FFFF`) | Preserves the first non-zero offending op tag. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | Private fields prevent forgery; immutable borrow prevents mutation while alive. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | On non-finite/overflow, backs off `scale`, increments `skipped_steps`, clears the latch, and returns `Ok(None)`. |
| `SYNOP_WARN_NON_FINITE=1` | Environment variable | Prints `[SYNOP CRITICAL]` / `[SYNOP WARN]` to `stderr` only on fault/skip branches (zero overhead on clean steps). |
:::
