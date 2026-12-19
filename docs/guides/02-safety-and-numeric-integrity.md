# 02 — Safety & Numeric Integrity Architecture

Deep learning frameworks routinely fail **silently** in production. Unlike web servers that return HTTP 500 on a bug, a numerical bug in a neural network quietly produces plausible-looking tensors until a three-day training run collapses to `NaN` or a game-engine inference worker segfaults on a customer's machine.

SynOP treats **NULL, NaN, Inf, and non-determinism elimination as first-class type-system invariants** enforced from the `#![no_std]` scalar leaf layer all the way through C++20, C#, and Java 23 bindings.

---

## 1. Why Deep Learning Frameworks Fail Silently in Production

Before looking at SynOP's type system, consider five concrete failure modes that occur every week in traditional frameworks:

1. **NULL / Zero-Byte Device Pointers After OOM or Empty Views**: A zero-length slice (`shape = [0, 768]`) or failed GPU allocation returns address `0x0`. Downstream C/CUDA kernels dereference it without checking, causing a driver segfault or undefined behavior across FFI.
2. **Causal Attention `-Inf` Leaking Into Gradients or Linear Layers**: Upper-triangular causal masks legitimately use `-Inf` before `softmax`. If a masked logit tensor accidentally reaches a projection layer or residual sum—or if an all-padding row contains all `-Inf` values (`exp(-Inf) / 0.0 = 0.0 / 0.0 = NaN`)—`NaN` silently infects the entire backward pass.
3. **NaN Poisoning Optimizer Moments**: A single FP16 overflow produces one `NaN` gradient. If `optimizer.step()` runs without verifying finiteness, AdamW's first and second moment buffers (`m`, `v`) permanently latch to `NaN`, destroying the checkpoint even if the next batch is clean.
4. **Global Mutable RNG Drift (`torch.manual_seed`)**: Global RNG state mutates whenever *any* subsystem draws random numbers. Adding a logging probe, reordering async workers, or sharding across ranks shifts every subsequent dropout mask and token sample, breaking bit-exact reproducibility.
5. **NaN-Silent Ordering & In-Place Aliasing**: Standard IEEE-754 floating-point comparison (`partial_cmp`) returns `None` for `NaN`, silently corrupting `sort_by`, `argmax`, and MoE top-$k$ expert routing. Meanwhile, unchecked in-place aliasing in dynamic graphs overwrites activations still needed by backward passes.

---

## 2. The Five-Layer Defense Model

SynOP stops each of these failure modes at the earliest possible boundary using five stacked layers (plus cross-cutting keyed PRNG determinism):

```mermaid
flowchart LR
    L1["1. Crate Boundary<br/>#![forbid(unsafe_code)]<br/>0 production .unwrap()"]
    L2["2. Physical NULL Exclusion<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. Domain Scalar Newtypes<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. Zero-Byte Typestate<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. Zero-Extra-Pass Latch<br/>4B DeviceNumericStatus<br/>Affine VerifiedGrads&lt;'a&gt;"]

    L1 --> L2 --> L3 --> L4 --> L5
```

Every layer is designed for **zero hot-path runtime tax**: phantom markers occupy `0` bytes, domain scalars are `#[repr(transparent)]` 4-byte/8-byte values, and the numeric fault latch is a single 4-byte `AtomicU32` inspected once per optimizer step.

---

## 3. Layer 1 — `#![forbid(unsafe_code)]`, Audited Boundaries, Zero `.unwrap()`, & `clippy.toml`

### 3.1 Crate-Root `#![forbid(unsafe_code)]` & Audited Unsafe Boundary Map

Twelve pure-Rust core crates enforce `#![forbid(unsafe_code)]` at the crate root:
`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework`, and `synop-translate`. In addition, compute safety modules inside `synop-compute` (`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/`, and `domains/`) also enforce `#![forbid(unsafe_code)]`.

`unsafe` is isolated strictly to audited hardware/OS/ABI boundaries:

| Boundary Crate / Module | Why `unsafe` Exists | Audited Invariant |
| :--- | :--- | :--- |
| `synop-hal::pal` | `dlopen` / `dlsym` dynamic driver loading, OS memory queries | Null-checked symbol pointers; fork epoch guards |
| `synop-hal::cpu` | Explicit AVX2+FMA+F16C intrinsics, Linux THP slab, MXCSR `DenormalGuard` | Runtime ISA probe before dispatch; bounds-checked slices |
| `synop-hal::accel` | CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan, TPU PJRT C APIs | Every device pointer wrapped in `DeviceAddr`/`DeviceBacking` |
| `synop-ffi` | `extern "C"` entry points for C99/C++20/C#/Java/UE5/Unity | Every entry point wrapped in `ffi_guard` (`PanicFirewall`) + `NonNull` |
| `synop-node` / `src/python` | Node-API v9 (`napi-rs`) and PyO3 FFI bindings | Checked handles; Rust panics converted to JS/Python exceptions |
| `synop-dist` / `synop-io` / `synop-serve` | Runtime `libnccl.so.2`, mmap checkpoint I/O, low-level pool primitives | Bounds validation + header magic/alignment checks before access |

### 3.2 Zero Production `.unwrap()` & Workspace `clippy.toml` Ban on `partial_cmp`

Production code paths never `.unwrap()` or `.expect()`; they return typed errors (`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`).

Additionally, `clippy.toml` at the repository root bans `core::cmp::PartialOrd::partial_cmp` workspace-wide:

```toml
# clippy.toml
disallowed-methods = [
    { path = "core::cmp::PartialOrd::partial_cmp", reason = "Use FiniteF32/FiniteF64::cmp or validate finiteness + f32/f64::total_cmp to prevent silent NaN ordering corruption" },
]
```

**BAD — Rejected by Clippy (silently breaks top-$k$ routing if `NaN` appears):**

```rust
// FAILS clippy (`disallowed_methods`): partial_cmp returns None on NaN,
// turning unwrap_or(Ordering::Equal) into arbitrary order corruption!
scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
```

**GOOD — Compiles cleanly with sound total ordering:**

```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into FiniteF32, which implements Ord + Eq + Hash soundly.
let mut finite_scores: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite_scores.sort_by(|a, b| b.cmp(a));

// Option B: After validating finiteness with validate_slice_f32(&scores)?, use f32::total_cmp.
scores.sort_by(|a, b| b.total_cmp(a));
```

---

## 4. Layer 2 — Physical NULL Exclusion (`synop-hal`) & FFI `PanicFirewall` (`synop-ffi`)

### 4.1 `DeviceAddr(NonZeroU64)` and `DeviceBacking::{Empty, Allocated}`

In `synop-hal::core::types`, a device pointer can never silently equal `0`:

- `DeviceAddr(core::num::NonZeroU64)`: `#[repr(transparent)]`, 8 bytes. `DeviceAddr::new(0)` returns `None`; `checked_add(offset)` rejects u64 wrap-around.
- `DeviceBacking`: Splits zero-byte views from live allocations structurally:
  - `DeviceBacking::Empty` — zero-byte tensor; holds **no address field at all**.
  - `DeviceBacking::Allocated { addr: DeviceAddr, len: NonZeroUsize }` — physically non-null pointer paired with a guaranteed non-zero byte length.
- `DeviceBacking::from_raw(raw_ptr, byte_len, op)` returns `Ok(DeviceBacking::Empty)` when `byte_len == 0`, `Ok(DeviceBacking::Allocated { .. })` when both are non-zero, and **`Err(HalError::NullPointer { op })`** if `byte_len > 0 && raw_ptr == 0`.

**BAD — Raw pointer + length allows NULL dereference on non-empty buffer:**

```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 while byte_len == 4096!
    cuda_launch_raw(raw_ptr, byte_len); // Segfault or silent driver corruption
}
```

**GOOD — Structurally impossible to pass NULL into a kernel launch:**

```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (raw_ptr == 0, byte_len > 0) immediately with Err(HalError::NullPointer).
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;

    // Must explicitly handle Empty vs Allocated; require_allocated() returns (DeviceAddr, NonZeroUsize).
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let non_zero_ptr: u64 = addr.get(); // Type-guaranteed != 0
    let non_zero_len: usize = len.get();
    let _ = (non_zero_ptr, non_zero_len);
    Ok(())
}
```

### 4.2 FFI `PanicFirewall` & 1032-Byte `dlclose`-Safe TLS `ErrorSlot`

Unwinding a Rust panic across `extern "C"` is immediate Undefined Behavior. Worse, storing a heap-allocated `String` inside a `thread_local!` inside a dynamically loaded `.so`/`.dll` can crash when Unity, UE5, or the JVM unloads the library via `dlclose` / `FreeLibrary` while TLS destructors are still registered.

`synop-ffi` solves both problems in `crates/synop-ffi/src/firewall.rs`:
1. **`ffi_guard`**: Every `extern "C"` entry point runs inside `std::panic::catch_unwind(AssertUnwindSafe(f))`, mapping `Ok(())` to `SYNOP_OK (0)`, typed errors to fixed-width `SynopStatus` codes (`SYNOP_ERR_NULL_POINTER = 1`, `SYNOP_ERR_INVALID_ARG = 2`, `SYNOP_ERR_NON_FINITE = 3`, `SYNOP_ERR_OUT_OF_DOMAIN = 4`, `SYNOP_ERR_COMPUTE = 5`, `SYNOP_ERR_RL = 6`), and any unexpected panic to `SYNOP_ERR_PANIC (255)`.
2. **1032-Byte `Copy` (`!needs_drop`) TLS `ErrorSlot`**:
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy)]
   pub struct ErrorSlot {
       pub code: SynopStatus, // 4 bytes
       pub len: u32,          // 4 bytes
       pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
   }
   // Compile-time proof: size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
   ```
   Because `ErrorSlot` has zero heap allocations and `!needs_drop`, it requires **zero TLS destructors** and is completely `dlclose`/`FreeLibrary`-safe.
3. **Diagnostic C99 API**: Callers inspect errors on the current thread with `synop_last_error_code()`, `synop_last_error_utf8(&out_len)`, and `synop_clear_last_error()` (wrapped as `synop::last_error_code()` in C++20, `SynopSafety.LastErrorCode()` in C#, and `SynopRuntime.lastErrorCode()` in Java 23).

---

## 5. Layer 3 — Domain Scalar Newtypes (`synop-dtype`)

Passing raw `f32` hyperparameters invites division-by-zero (`eps = 0.0`), negative temperatures, out-of-range dropout rates (`p = 1.5`), and corrupted positive log-probabilities (`log_p = +0.2`, which means $p > 1$).

`synop-dtype::finite` defines six zero-overhead `#[repr(transparent)]` newtypes validated once at construction via `try_new(...)`:

| Newtype | Size | Invariant | Helpers / Constants | Bug Class Prevented |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Silent `NaN`/`Inf` in rewards, losses, clips; `-0.0` hash mismatches |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | High-precision loss/advantage/metric corruption |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | Division-by-zero in RMSNorm/Adam `eps`, sampling `temperature`, `max_norm` |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | Negative learning rates, weight decay, or KL penalty weights |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | Invalid dropout `p`, Adam `beta1`/`beta2`, `top_p`, GAE `lambda` |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | Positive log-probs (`p > 1`) or `-Inf` crashing GRPO/PPO/DPO importance ratios |

**BAD — Raw `f32` lets `eps = 0.0` or positive log-probs reach math kernels:**

```rust
// Nothing stops a caller from passing eps = 0.0 or log_prob = +0.5!
let bad_eps = 0.0_f32;
let bad_logp = 0.5_f32; // mathematically impossible: exp(0.5) = 1.65 > 1.0
```

**GOOD — Domain invariants enforced at the boundary with zero runtime cost downstream:**

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;           // rejects 0.0, -1e-5, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed still in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN

    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

All six types have exact 4B/8B mirrors in C++20 (`synop/safety.hpp`), C# (`SynOP.Safety`), and Java 23 (`rs.synop.safety.DomainScalars`).

---

## 6. Layer 4 — Zero-Byte Phantom Typestate: `TypedTensor<S>` (`synop-compute`)

A naive "ban all infinities everywhere" rule breaks standard transformer attention, because causal masks intentionally add `-Inf` to future positions so `exp(-Inf) == 0.0` inside `softmax`.

SynOP resolves this cleanly with a sealed, **0-byte `PhantomData` typestate** in `crates/synop-compute/src/typed_tensor.rs`:

```rust
#[repr(transparent)]
pub struct TypedTensor<M: NumericState = Finite> {
    inner: DenseTensor,
    _marker: PhantomData<M>,
}
// Enforced at compile time via `const _`:
// size_of::<TypedTensor<Finite>>()     == size_of::<DenseTensor>()
// size_of::<TypedTensor<MaskSafe>>()   == size_of::<DenseTensor>()
// size_of::<TypedTensor<Unverified>>() == size_of::<DenseTensor>()
```

### 6.1 Exact State Transition Table

| From State | Operation | To State | What It Proves / Does |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `TypedTensor<Unverified>` | Wraps unvalidated FFI/disk ingress (zero copy) |
| `TypedTensor<Unverified>` | `.verify_finite(&ctx, op)` | `TypedTensor<Finite>` | Rejects `NaN`, `+Inf`, and `-Inf` |
| `TypedTensor<Unverified>` | `.verify_mask_safe(&ctx, op)` | `TypedTensor<MaskSafe>` | Rejects `NaN` and `+Inf`; permits `-Inf` |
| `TypedTensor<Finite>` | `.into_mask_safe()` | `TypedTensor<MaskSafe>` | Zero-cost widening (`Finite ⊂ MaskSafe`) |
| `TypedTensor<Finite>` + `Finite` | `add_finite(&ctx, &a, &b)` | `TypedTensor<Finite>` | Rejects overflow to `±Inf` |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `TypedTensor<MaskSafe>` | Upper-triangular `0.0` / `-Inf` mask |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `TypedTensor<MaskSafe>` | Adds causal/padding mask; rejects `NaN` / `+Inf` |
| `TypedTensor<MaskSafe>` | `softmax_mask_safe(&ctx, &logits)` | `TypedTensor<Finite>` | **Purifies** `-Inf -> 0.0` (even all-`-Inf` rows become `0.0`, never `NaN`) |
| `TypedTensor<MaskSafe>` | `log_softmax_mask_safe(&ctx, &logits)` | `TypedTensor<MaskSafe>` | Keeps masked `-Inf` entries as `-Inf`; rejects `NaN` / `+Inf` |

### 6.2 Rust Walkthrough: BAD (Compile Error) vs GOOD (Compiles Cleanly)

**BAD — Does NOT compile (`MaskSafe` or `Unverified` cannot sneak into `add_finite`):**

```rust
use synop_compute::{add_finite, apply_additive_mask, ComputeContext, Finite, MaskSafe, TypedTensor};

fn broken_attention(ctx: &ComputeContext) {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5]).unwrap();
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2).unwrap();
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask).unwrap();

    // COMPILE ERROR [E0308]: expected `&TypedTensor<Finite>`, found `&TypedTensor<MaskSafe>`!
    // The compiler physically blocks `-Inf` masked logits from entering a finite residual add.
    let _leaked = add_finite(ctx, &masked, &scores);
}
```

**GOOD — Purify `MaskSafe -> Finite` through `softmax_mask_safe` first:**

```rust
use synop_compute::{
    add_finite, apply_additive_mask, softmax_mask_safe, ComputeContext, ComputeResult, Finite,
    MaskSafe, TypedTensor,
};

fn safe_attention(ctx: &ComputeContext) -> ComputeResult<TypedTensor<Finite>> {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2)?;
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask)?;

    // Purifying transition: MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
    let probs: TypedTensor<Finite> = softmax_mask_safe(ctx, &masked)?;
    let residual = TypedTensor::<Finite>::zeros_f32(ctx, &[2, 2])?;

    // Compiles cleanly because `probs` is proven `Finite`!
    add_finite(ctx, &probs, &residual)
}
```

### 6.3 C++20 Walkthrough (`cpp/include/synop/tensor.hpp`, C++20 `requires`)

C++20 enforces the exact same typestate with 8-byte `static_assert(sizeof(TypedTensor<State>) == sizeof(void*))` and C++20 concepts (`requires std::is_same_v<State, ...>`):

```cpp
#include "synop/synop.hpp"

void cpp_typestate_demo() {
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) return;

    auto masked = fin.value().apply_additive_mask(mask.value()); // TypedTensor<MaskSafeState>
    if (!masked) return;

    // BAD — COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`!
    // auto bad = masked.value().add_finite(fin.value());

    // GOOD — `softmax_mask_safe()` requires `MaskSafeState` and returns `TypedTensor<FiniteState>`.
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value()); // Compiles cleanly!
        (void)combined;
    }
}
```

C# mirrors this exact compile-time API via `TypedTensor<FiniteState>`, `TypedTensor<MaskSafeState>`, `TypedTensor<UnverifiedState>`, and extension methods in `TypedTensorOps` (`AddFinite`, `ApplyAdditiveMask`, `SoftmaxMaskSafe`, `LogSoftmaxMaskSafe`).

---

## 7. Layer 5 — Lock-Free 4-Byte `DeviceNumericStatus` Latch & Affine `VerifiedGrads<'a>`

### 7.1 Why Separate NaN-Checking Kernels Hurt Bandwidth

On a 7B–70B parameter model, launching a separate `is_finite` reduction kernel after every op doubles HBM traffic and forces frequent CPU–GPU synchronization stalls. SynOP eliminates both with a **4-byte lock-free latch** (`synop_compute::DeviceNumericStatus`, backed by a single `AtomicU32` on CPU or a 4-byte `atomicOr` flag on GPU):

| Bits | Mask | Constant | Meaning |
| :--- | :--- | :--- | :--- |
| Bit 31 | `0x8000_0000` | `FLAG_NAN` | At least one `NaN` was observed since last clear |
| Bit 30 | `0x4000_0000` | `FLAG_POS_INF` | At least one `+Inf` was observed since last clear |
| Bit 29 | `0x2000_0000` | `FLAG_NEG_INF` | At least one `-Inf` was observed since last clear |
| Bits 0..=28 | `0x1FFF_FFFF` | `OP_TAG_MASK` | First offending `op_tag` / `OpCode` (preserved on subsequent faults) |

Kernels latch faults with a single relaxed atomic write (zero host/device sync). At the optimizer step boundary, `ctx.numeric_status().check_and_clear()` atomically reads and clears all 32 bits in one operation.

### 7.2 Single-Use Affine `VerifiedGrads<'a>` & `Optimizer::step_verified`

In `crates/synop-autograd/src/optim.rs`, `VerifiedGrads<'a>` is a **non-`Copy`, non-`Clone` affine capability token** with private fields:
- It can only be constructed by `VerifiedGrads::verify(ctx, &grads)`, `VerifiedGrads::clip_and_verify(ctx, &mut grads, max_norm)` (which computes global L2 norm + finiteness in a **single fused memory pass**), or `GradScaler::try_unscale_and_verify(ctx, &mut grads)`.
- Because it borrows `&'a [DenseTensor]`, Rust's borrow checker forbids mutating the gradients between verification and the optimizer step.
- `Optimizer::step_verified(&mut self, params, grads: VerifiedGrads<'_>)` **consumes `VerifiedGrads` by value**, making both unverified updates and accidental double-steps impossible to compile.

**BAD — Does NOT compile (cannot forge token or double-step):**

```rust
// 1. COMPILE ERROR: private fields prevent constructing VerifiedGrads directly!
// let forged = VerifiedGrads { grads: &grads, total_norm: FiniteF32::ONE };

// 2. COMPILE ERROR [E0382]: use of moved value `verified` (prevents accidental double-step)!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // <-- rejected by Rust borrow checker!
```

**GOOD — Transactional AMP step + clean NaN recovery with `GradScaler` and `synop-inspect`:**

```rust
use synop_autograd::{GradScaler, Optimizer};
use synop_compute::{ComputeContext, ComputeResult, DenseTensor};
use synop_inspect::NormChecker;

fn train_step_amp<O: Optimizer>(
    ctx: &ComputeContext,
    scaler: &mut GradScaler,
    opt: &mut O,
    params: &mut [&mut DenseTensor],
    grads: &mut [DenseTensor],
    step: usize,
) -> ComputeResult<bool> {
    // Unscales by 1/scale, checks DeviceNumericStatus + gradient finiteness.
    // On NaN/Inf: backs off `scaler.scale`, clears latch, increments `skipped_steps`, returns Ok(None).
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            // Consumes the affine VerifiedGrads token; weights only mutate when 100% proven finite.
            opt.step_verified(params, verified)?;
            Ok(true)
        }
        None => {
            // Clean recovery: weights and optimizer moments were NEVER touched.
            let checker = NormChecker::default();
            for (idx, g) in grads.iter().enumerate() {
                if let Ok(slice) = g.as_host_f32() {
                    let m = checker.compute_tensor_norms(slice, None);
                    if m.nan_count > 0 || m.pos_inf_count > 0 || m.neg_inf_count > 0 {
                        eprintln!(
                            "[step {step}] skipped update: grad[{idx}] had {} NaN, {} +Inf, {} -Inf; new loss scale={}",
                            m.nan_count, m.pos_inf_count, m.neg_inf_count, scaler.scale
                        );
                    }
                }
            }
            Ok(false)
        }
    }
}
```
(For Layer 2 `synop_tensor::Tensor` handles, `synop_inspect::scan_non_finite(ctx, &tensor)` also provides a direct read-only `(nan_count, inf_count)` scan.)

---

## 8. Deterministic Keyed PRNG (`PhiloxRng` + `RngDomain`)

Global mutable RNG (`torch.manual_seed`) couples independent subsystems together: changing a dropout rate or logging a random probe silently alters weight initialization and data shuffling downstream.

`synop-dtype::rng` implements counter-based **Philox-4x32-10** (`Philox4x32`, `PhiloxKey`, `PhiloxRng`) with four mathematical guarantees:
1. **Explicit `RngDomain` Separation**: Distinct 64-bit tags folded through 10-round Philox mixing (`PhiloxKey::from_seed_domain`) guarantee zero keystream collision across subsystems even with the same user seed:
   `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG`, and `TELEMETRY`.
2. **Cryptographic Child Forking (`fork`)**: `rng.fork(rank_id)` or `rng.fork(layer_idx)` derives uncorrelated streams deterministically across any number of GPUs or threads.
3. **Zero Modulo Bias**: `next_bounded_u32` / `next_bounded_u64` and `shuffle` use Lemire's exact multiply-high rejection method.
4. **No `ln(0)` Crashes & Full 53-Bit Precision**: `next_open01_f64()` maps strictly to `(0.0, 1.0)` (safe for Box-Muller Gaussians and Gumbel-Max `-ln(-ln(u))`), avoiding 24-bit categorical quantization bias on large vocabularies.

```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer child stream: unaffected by how many draws happen in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Fisher-Yates shuffle
let _ = (u, indices);
```

When `synop-translate` ingests a PyTorch model containing stateful `torch.randn(...)` calls, both `DialectVerifier` (canonical mode) and `SourceRewriter` (hybrid rewrite mode) automatically lift those calls into explicit keyed `PhiloxRng` / `jax.random.split` streams.

---

## 9. Safety Invariants Cheat Sheet

| Layer | Mechanism | Enforcement | Hot-Path Overhead | Primary Crate |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, zero `.unwrap()`, `clippy.toml` `partial_cmp` ban | Compile time | `0` | All 12 pure-Rust core crates |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | Compile time + boundary | `0` bytes extra (`NonZero` niche) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + 1032B `Copy` TLS `ErrorSlot` | Runtime boundary | 1 TLS cell clear per FFI call | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | Construction + compile time | `0` (`#[repr(transparent)]`, 4B/8B) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified \| Finite \| MaskSafe>` (`PhantomData`) | Compile time + ingress | `0` bytes (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | 4B `DeviceNumericStatus` + affine `VerifiedGrads<'a>` + `step_verified` | Single fused pass + compile time | `0` extra memory pass | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + Lemire rejection | Construction + explicit key | 4-word block cache (4× fewer rounds) | `synop-dtype` |

---

## 10. FAQ & Troubleshooting

- **Does `TypedTensor<S>` add memory or runtime overhead?**
  No. `TypedTensor<S>` is `#[repr(transparent)]` with a 0-byte `PhantomData<S>` marker (`const _` asserts prove identical size to `DenseTensor` in Rust, and `static_assert(sizeof == sizeof(void*))` proves 8 bytes in C++20). Validation runs only at external ingress or state-changing boundaries.
- **Why does `softmax_mask_safe` succeed on an all-`-Inf` row instead of returning `NaN`?**
  In padded variable-length batches, a fully padded query row can have every key masked to `-Inf`. Standard `exp(x - max)` computes `exp(-Inf - (-Inf)) = exp(NaN) = NaN`. `softmax_mask_safe` explicitly maps all-`-Inf` rows to exact `0.0` probabilities so the returned `TypedTensor<Finite>` invariant always holds.
- **Clippy rejected my `.partial_cmp()` call — what should I write instead?**
  Validate finiteness first (`FiniteF32::try_new` or `validate_slice_f32`), then use `FiniteF32::cmp` or `f32::total_cmp` / `f64::total_cmp`.
- **How do I diagnose `SYNOP_ERR_NON_FINITE` (code `3`) from C++20, C#, or Java?**
  Inspect the thread-local diagnostic message (`err.message` in `synop::Expected` / `SynopResult` / `synop_last_error_utf8`) and query `numeric_status_snapshot()` (`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`) before clearing with `numeric_status_clear()`.
- **When should I use `VerifiedGrads::clip_and_verify` vs `GradScaler::try_unscale_and_verify`?**
  Use `VerifiedGrads::clip_and_verify` for FP32/BF16 training where you want fused L2 gradient clipping + finite verification in one pass. Use `GradScaler::try_unscale_and_verify` for FP16 AMP training so dynamic loss-scale unscaling, overflow detection, automatic backoff, and step skipping happen atomically before borrowing `&mut params`.
