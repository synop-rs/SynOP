# What Are Compile-Time Typestates and Numeric Safety?

:::tldr
- **Goal** | Understand how zero-byte Rust typestates, a 4-byte atomic latch, and affine gradient tokens block silent `NaN`/`Inf` corruption.
- **States** | `Unverified` -> `MaskSafe` (`-Inf` allowed) -> `Finite` (no `NaN`, no `±Inf`) -> `VerifiedGrads<'a>`
- **Cost** | `0 B` runtime memory overhead for `PhantomData<M>`; lock-free single `AtomicU32` latch between step boundaries.
:::

---

## 1. What Is a Rust Typestate?

A **typestate** encodes a value's runtime invariant directly into its compile-time type parameter. In `synop-compute`, `TypedTensor<M>` wraps `DenseTensor` alongside `PhantomData<M>` using `#[repr(transparent)]`.

A compile-time `const` assertion proves `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()` for all three states. The type system rejects invalid calls at compile time with zero extra bytes allocated.

:::cards
@card [STATE] `Unverified` (Ingress)
Wraps raw tensors from FFI, disk checkpoints, or external callers via `TypedTensor::from_raw`. Cannot enter finite-only kernels until promoted.

@card [STATE] `MaskSafe` (No `NaN` / `+Inf`)
Rejects `NaN` and `+Inf`, while permitting `-Inf` for causal and padding attention masks. Built directly with `causal_mask_f32` or `verify_mask_safe`.

@card [STATE] `Finite` (Strictly Finite)
Proven free of `NaN`, `+Inf`, and `-Inf` for weights, activations, losses, and RL tensors. Widens to `MaskSafe` at zero cost via `into_mask_safe`.

@card [LATCH] `DeviceNumericStatus` (`4 B`)
A single `AtomicU32` tracking `FLAG_NAN` (bit 31), `FLAG_POS_INF` (bit 30), `FLAG_NEG_INF` (bit 29), and first `op_tag` (bits 0..=28). Avoids per-kernel host/device stalls.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: from_raw(DenseTensor)
    Unverified --> Finite: verify_finite() [reject NaN, +Inf, -Inf]
    Unverified --> MaskSafe: verify_mask_safe() [reject NaN, +Inf]
    Finite --> MaskSafe: into_mask_safe() [0-cost widening]
    Finite --> Finite: add_finite() [overflow checked]
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() [purifies -Inf rows]
```

---

## 2. Why Raw `f32` and `void*` Cause Silent ML Corruption

In standard tensor APIs, a causal mask holding `-Inf`, a valid weight tensor, and a corrupted `NaN` gradient all share the same runtime type. A single missed check propagates `NaN` into optimizer momentum buffers and ruins hours of training.

Checking every tensor with a blocking host sync after every op destroys throughput. SynOP separates compile-time contracts from runtime verification so checks happen only at trust boundaries and step commits.

:::compare
@col bad Raw `f32` / Untyped Tensor APIs
- Weights, masks containing `-Inf`, and unvalidated FFI buffers share one type.
- Missing a mask or NaN check fails silently until loss prints `nan` thousands of steps later.
- Optimizer `step(params, grads)` accepts poisoned gradients without compiler resistance.
- Calling `cudaDeviceSynchronize()` per op to inspect values stalls GPU pipelines.

@col good SynOP Typestates + `DeviceNumericStatus` + `VerifiedGrads`
- Sealed `NumericState` prevents `Unverified` tensors from entering `add_finite` at compile time.
- `softmax_mask_safe` consumes `MaskSafe` (including all-`-Inf` rows) and emits proven `Finite` probabilities.
- Hot kernels record faults in a 4-byte `AtomicU32` latch without blocking the pipeline.
- `Optimizer::step_verified` requires a private-field `VerifiedGrads<'a>` token that cannot be forged.
:::

---

## 3. End-to-End Numeric Safety Flow

The 4-byte `DeviceNumericStatus` latch cooperates with `VerifiedGrads<'a>` and `GradScaler::try_unscale_and_verify` at every optimizer step. Because `VerifiedGrads<'a>` holds `&'a [DenseTensor]`, Rust's borrow checker blocks mutating gradients while the token lives.

```mermaid
sequenceDiagram
    autonumber
    participant Kernel as Compute Kernel / FFI
    participant Latch as DeviceNumericStatus (4B AtomicU32)
    participant Scaler as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Kernel->>Latch: record(op_tag, kind) on NaN / +Inf / -Inf
    Note over Kernel,Latch: Lock-free CAS preserves first op_tag and ORs fault bits
    Scaler->>Latch: check_and_clear()
    alt Latch dirty or non-finite grad found
        Latch-->>Scaler: Err(NonFinite)
        Scaler-->>Opt: Ok(None) — scale backed off, params untouched
    else All grads finite and latch clean
        Scaler->>Scaler: Fused single-pass L2 norm + finite check (+ optional clip)
        Scaler-->>Opt: Ok(VerifiedGrads&lt;'a&gt;) [private fields]
        Opt->>Opt: Mutate weights safely using verified grads
    end
```

:::steps
#### 1. Tag external inputs as `Unverified`
Wrap untrusted tensors from FFI, disk, or user buffers in `TypedTensor::<Unverified>::from_raw`. Direct calls to `add_finite` or `apply_additive_mask` fail to compile.

#### 2. Promote at the ingress boundary
Call `verify_finite` for weights and activations, or `verify_mask_safe` when `-Inf` masks are expected. Any rejected value records the fault bit inside `ctx.numeric_status()`.

#### 3. Purify masked logits through `softmax_mask_safe`
`apply_additive_mask` outputs `TypedTensor<MaskSafe>`, and `log_softmax_mask_safe` preserves `MaskSafe`. Passing masked logits into `softmax_mask_safe` converts fully masked `-Inf` rows to finite `0.0` probabilities and returns `TypedTensor<Finite>`.

#### 4. Commit weights only with `VerifiedGrads<'a>`
Call `VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify`, or `GradScaler::try_unscale_and_verify`. Each reads gradients in a single fused pass for L2 norm and finiteness, clears `DeviceNumericStatus`, and hands the affine token to `Optimizer::step_verified`.
:::

---

## 4. Bit Layout & Contract Reference

:::details `DeviceNumericStatus` Bit Layout & Typestate Proofs
| Symbol | Layout / Signature | Guarantee |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` | `0 B` overhead; compile-time `size_of` equality with `DenseTensor`. |
| `FLAG_NAN` | Bit 31 (`1u32 << 31`) | Latched when any kernel observes `NaN`. |
| `FLAG_POS_INF` | Bit 30 (`1u32 << 30`) | Latched when any kernel observes `+Inf`. |
| `FLAG_NEG_INF` | Bit 29 (`1u32 << 29`) | Latched when any kernel observes `-Inf`. |
| `OP_TAG_MASK` | Bits 0..=28 (`0x1FFF_FFFF`) | Preserves the first non-zero offending `op_tag` across concurrent writes. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | Private fields forbid forging; immutable borrow blocks concurrent gradient mutation. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | On overflow, backs off `scale`, increments `skipped_steps`, clears latch, returns `Ok(None)`. |
:::
