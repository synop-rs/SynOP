# 02 — Safety & Numeric Integrity Architecture

:::tldr
- **Goal** | Eliminate NULL device pointers, silent NaN/Inf propagation, corrupted optimizer moments, and global RNG drift across all 6 languages.
- **Order** | 5-layer pipeline -> Typestate & step sequence -> Unsafe vs SynOP comparisons -> FFI PanicFirewall & PhiloxRng -> Deep reference.
- **Guarantee** | Zero hot-path runtime tax: `0`-byte phantom typestates, `#[repr(transparent)]` 4B/8B scalars, and a single 4B `AtomicU32` fault latch.
:::

---

## 1. The 5-Layer Defense Pipeline

SynOP stops numerical and memory faults at the earliest compile-time or boundary gate using five stacked layers plus keyed PRNG determinism.

```mermaid
flowchart TD
    L1["1. Crate Boundary<br/>#![forbid(unsafe_code)] · clippy.toml"]:::copper
    L2["2. Physical NULL & FFI<br/>DeviceBacking · 1032B PanicFirewall"]:::teal
    L3["3. Domain Scalar Newtypes<br/>FiniteF32 · PositiveF32 · LogProbF32"]:::teal
    L4["4. Zero-Byte Typestate<br/>TypedTensor&lt;Unverified · MaskSafe · Finite&gt;"]:::teal
    L5["5. Fault Latch & Affine Token<br/>4B DeviceNumericStatus · VerifiedGrads&lt;'a&gt;"]:::copper

    L1 --> L2 --> L3 --> L4 --> L5
```

| Production Failure Mode | Root Cause in Traditional Frameworks | SynOP Defense Layer | Primary Crate(s) |
| :--- | :--- | :--- | :--- |
| **NULL / zero-byte device deref** | OOM or empty view (`[0, 768]`) passes `0x0` into C/CUDA kernels | **L2**: `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | `synop-hal` |
| **Causal `-Inf` leak / all-`-Inf` NaN** | Masked logits enter linear layers or `exp(-Inf)/0 = NaN` | **L4**: `TypedTensor<MaskSafe>` purified via `softmax_mask_safe` -> `Finite` | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **NaN-poisoned optimizer moments** | Unchecked `optimizer.step()` latches AdamW `(m, v)` to `NaN` | **L5**: 4B `DeviceNumericStatus` + affine `VerifiedGrads<'a>` + `GradScaler` | `synop-compute`, `synop-autograd` |
| **Global mutable RNG drift** | `torch.manual_seed` couples dropout, logging, and rank sharding | **PRNG**: `PhiloxRng` + 13 `RngDomain` tags + cryptographic `fork()` | `synop-dtype`, `synop-translate` |
| **NaN-silent sort & `.unwrap()` panics** | `partial_cmp` returns `None` on `NaN`, corrupting top-$k$ routing | **L1**: `#![forbid(unsafe_code)]`, zero `.unwrap()`, `clippy.toml` `partial_cmp` ban | 12 core crates + `clippy.toml` |

---

## 2. Compile-Time Typestate & Runtime Execution Order

### Typestate Transitions (`TypedTensor<S>`)

`TypedTensor<S>` (`crates/synop-compute/src/typed_tensor.rs`) is `#[repr(transparent)]` over `DenseTensor` with a `0`-byte `PhantomData<S>` marker (`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()` in Rust; `8` bytes in C++20).

```mermaid
stateDiagram-v2
    direction LR
    state "TypedTensor&lt;Unverified&gt;<br/>Raw FFI / disk ingress" as Unverified
    state "TypedTensor&lt;MaskSafe&gt;<br/>-Inf allowed; no NaN/+Inf" as MaskSafe
    state "NonFiniteError<br/>NaN or Inf rejected" as NonFiniteError
    state "TypedTensor&lt;Finite&gt;<br/>100% finite values" as Finite

    [*] --> Unverified : from_raw()
    Unverified --> MaskSafe : verify_mask_safe()
    Unverified --> NonFiniteError : NaN / Inf
    Unverified --> Finite : verify_finite()
    MaskSafe --> Finite : softmax_mask_safe()
```

### Training Step Execution Order

Kernels record numeric faults via a single relaxed 4-byte atomic write (`DeviceNumericStatus`) with zero per-op host synchronization. `VerifiedGrads<'a>` reads and clears the latch once at the optimizer boundary before weights can mutate.

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host
    participant Kern as Autograd / Kernel
    participant Latch as DeviceNumericStatus (4B)
    participant Grads as VerifiedGrads&lt;'a&gt;
    participant Opt as Optimizer

    Host->>Kern: forward &amp; backward pass
    Kern->>Latch: atomicOr(flags | op_tag) on NaN/Inf
    Host->>Grads: clip_and_verify() / try_unscale_and_verify()
    Grads->>Latch: check_and_clear() (atomic swap)
    Latch-->>Grads: clean (0) or fault mask + first op_tag
    Note over Grads,Opt: On fault: GradScaler backs off scale, clears latch, returns None (weights untouched)
    Grads->>Opt: step_verified(params, verified) [consumes token]
    Opt-->>Host: weights updated with proven-finite grads
```

### Five-Step Safety Lifecycle

:::steps
#### 1. Enforce Crate Boundaries & Total Ordering

Twelve pure-Rust crates (`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework`, `synop-translate`) and `synop-compute`'s safety modules (`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/`, `domains/`) enforce `#![forbid(unsafe_code)]`. Production code returns typed errors (`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`) with zero `.unwrap()`, and workspace `clippy.toml` forbids `core::cmp::PartialOrd::partial_cmp`.

#### 2. Wrap Device Memory in `DeviceBacking`

`synop-hal::core::types` defines 8-byte `DeviceAddr(NonZeroU64)` (with overflow-checked `checked_add`) and `DeviceBacking::{Empty, Allocated { addr: DeviceAddr, len: NonZeroUsize }}`. Calling `DeviceBacking::from_raw(raw_ptr, byte_len, op)` separates empty views (`byte_len == 0`) from live allocations and rejects `byte_len > 0 && raw_ptr == 0` with `Err(HalError::NullPointer { op })`.

#### 3. Validate Hyperparameters into Domain Scalars

Construct `#[repr(transparent)]` scalars once at the API boundary via `try_new(...)`; C++20 (`synop/safety.hpp`), C# (`SynOP.Safety`), and Java 23 (`rs.synop.safety.DomainScalars`) expose identical 4B/8B layouts.

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;            // rejects <= 0.0, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN
    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

#### 4. Propagate `TypedTensor<S>` State Transitions

Every transition is checked at compile time in Rust, C++20 (`requires std::is_same_v<State, ...>`), and C# (`TypedTensorOps` extension methods).

| From State | Operation | To State | Guarantee |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `Unverified` | Zero-copy ingress wrapper |
| `Unverified` | `.verify_finite(&ctx, op)` | `Finite` | Rejects `NaN`, `+Inf`, `-Inf` |
| `Unverified` | `.verify_mask_safe(&ctx, op)` | `MaskSafe` | Rejects `NaN`, `+Inf`; allows `-Inf` |
| `Finite` | `.into_mask_safe()` | `MaskSafe` | Zero-cost widening (`Finite ⊂ MaskSafe`) |
| `Finite` + `Finite` | `add_finite(&ctx, &a, &b)` | `Finite` | Rejects overflow to `±Inf` |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `MaskSafe` | Upper-triangular `0.0` / `-Inf` mask |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `MaskSafe` | Rejects `NaN` / `+Inf` |
| `MaskSafe` | `softmax_mask_safe(&ctx, &logits)` | `Finite` | Purifies `-Inf -> 0.0` (all-`-Inf` rows -> `0.0`, never `NaN`) |
| `MaskSafe` | `log_softmax_mask_safe(&ctx, &logits)` | `MaskSafe` | Preserves `-Inf`; rejects `NaN` / `+Inf` |

#### 5. Commit Updates via `DeviceNumericStatus` & `VerifiedGrads<'a>`

`DeviceNumericStatus` packs fault flags into one 4-byte `AtomicU32` (or GPU `atomicOr`): Bit 31 (`0x8000_0000`, `FLAG_NAN`), Bit 30 (`0x4000_0000`, `FLAG_POS_INF`), Bit 29 (`0x2000_0000`, `FLAG_NEG_INF`), and Bits 0..=28 (`0x1FFF_FFFF`, `OP_TAG_MASK` preserving the first offending `OpCode`). Construct the non-`Copy`, non-`Clone` affine token via `VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify` (single fused L2-norm + finiteness pass), or `GradScaler::try_unscale_and_verify` (AMP).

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
    // Unscales by 1/scale and checks DeviceNumericStatus + gradient finiteness.
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            opt.step_verified(params, verified)?; // Consumes affine token; weights mutate only when finite
            Ok(true)
        }
        None => {
            // Weights and optimizer moments were never touched; diagnose offending tensors.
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

For Layer 2 `synop_tensor::Tensor` handles, `synop_inspect::scan_non_finite(ctx, &tensor)` provides a direct read-only `(nan_count, inf_count)` scan.
:::

---

## 3. Unsafe Patterns vs SynOP Guarantees

### 1. Ordering & `clippy.toml` `partial_cmp` Ban

:::compare
@col bad NaN-Silent `partial_cmp` (Blocked by Clippy)
```rust
// FAILS clippy (`disallowed_methods`):
// partial_cmp returns None on NaN, turning
// unwrap_or(Ordering::Equal) into top-k corruption.
scores.sort_by(|a, b| {
    b.partial_cmp(a)
        .unwrap_or(std::cmp::Ordering::Equal)
});
```

@col good Total Ordering via `FiniteF32` or `total_cmp`
```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into Ord + Eq + Hash FiniteF32.
let mut finite: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite.sort_by(|a, b| b.cmp(a));

// Option B: After validate_slice_f32(&scores)?, sort totally.
scores.sort_by(|a, b| b.total_cmp(a));
```
:::

### 2. Raw Device Pointers vs `DeviceBacking`

:::compare
@col bad Unchecked `u64` Pointer + Length
```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 with byte_len == 4096.
    // Dereferences NULL inside GPU/C kernel.
    cuda_launch_raw(raw_ptr, byte_len);
}
```

@col good `DeviceBacking::from_raw` + `NonZeroU64`
```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (0, >0) immediately with HalError::NullPointer.
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let (_non_zero_ptr, _non_zero_len) = (addr.get(), len.get());
    Ok(())
}
```
:::

### 3. Unchecked Updates & Leaked Masks vs Typestate + Affine Token

:::compare
@col bad Leaked `MaskSafe` or Double-Stepped Optimizer
```rust
// 1. COMPILE ERROR [E0308]: MaskSafe cannot enter add_finite!
let masked = apply_additive_mask(&ctx, &scores, &mask)?;
let _leaked = add_finite(&ctx, &masked, &scores);

// 2. COMPILE ERROR: private fields block forging VerifiedGrads;
//    [E0382] blocks double-stepping after move!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // rejected!
```

@col good Purifying `softmax_mask_safe` + Single-Use `step_verified`
```rust
// 1. Purify MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
let masked: TypedTensor<MaskSafe> = apply_additive_mask(&ctx, &scores, &mask)?;
let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;
let residual = TypedTensor::<Finite>::zeros_f32(&ctx, &[2, 2])?;
let _out: TypedTensor<Finite> = add_finite(&ctx, &probs, &residual)?;

// 2. Borrow-checked, single-use affine optimizer update.
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
```
:::

:::details C++20 Equivalent (`cpp/include/synop/tensor.hpp`, `requires` Concepts)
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

    // COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`
    // auto bad = masked.value().add_finite(fin.value());

    // Compiles: `softmax_mask_safe()` requires `MaskSafeState` -> returns `TypedTensor<FiniteState>`
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value());
        (void)combined;
    }
}
```
:::

---

## 4. FFI PanicFirewall & Keyed Determinism

Unwinding a Rust panic across `extern "C"` is UB, and heap-allocated TLS strings crash when Unity, UE5, or the JVM calls `dlclose`/`FreeLibrary`. Separately, global mutable RNG breaks bit-exact reproducibility across workers.

:::cards
@card [FIREWALL] `ffi_guard` (`synop-ffi`)
Wraps every `extern "C"` entry in `catch_unwind(AssertUnwindSafe(f))`, mapping typed errors to `SynopStatus` (`0..6`) and unexpected panics to `SYNOP_ERR_PANIC (255)`.

@card [TLS] 1032B `!needs_drop` `ErrorSlot`
Fixed `#[repr(C)]` `Copy` buffer with zero heap allocation and zero TLS destructors, inspected via `synop_last_error_code()`, `synop_last_error_utf8(&out_len)`, and `synop_clear_last_error()`.

@card [PRNG] Philox-4x32-10 + `RngDomain`
13 explicit 64-bit domains (`PhiloxKey::from_seed_domain`), cryptographic `fork(id)`, Lemire rejection (`next_bounded_u32/u64`, `shuffle`), and 53-bit `next_open01_f64()` in `(0.0, 1.0)`.

@card [TRANSLATE] Automatic RNG Lifting
`synop-translate` (`DialectVerifier` and `SourceRewriter`) automatically lifts stateful `torch.randn(...)` calls into keyed `PhiloxRng` / `jax.random.split` streams.
:::

:::compare
@col a 1032-Byte `dlclose`-Safe TLS `ErrorSlot` (`crates/synop-ffi/src/firewall.rs`)
```rust
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ErrorSlot {
    pub code: SynopStatus, // 4 bytes
    pub len: u32,          // 4 bytes
    pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
}
// Compile-time proof:
// size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
```

@col b Domain-Separated `PhiloxRng` & Child Forking (`synop-dtype::rng`)
```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer stream: unaffected by draws in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Lemire Fisher-Yates
```
:::

---

## 5. Deep Reference

:::details Audited Unsafe Boundaries & Safety Invariants Matrix
### Audited `unsafe` Boundaries

| Boundary Crate / Module | Why `unsafe` Exists | Audited Invariant |
| :--- | :--- | :--- |
| `synop-hal::pal` | `dlopen` / `dlsym` dynamic driver loading, OS memory queries | Null-checked symbol pointers; fork epoch guards |
| `synop-hal::cpu` | Explicit AVX2+FMA+F16C intrinsics, Linux THP slab, MXCSR `DenormalGuard` | Runtime ISA probe before dispatch; bounds-checked slices |
| `synop-hal::accel` | CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan, TPU PJRT C APIs | Every device pointer wrapped in `DeviceAddr`/`DeviceBacking` |
| `synop-ffi` | `extern "C"` entry points for C99/C++20/C#/Java/UE5/Unity | Every entry point wrapped in `ffi_guard` (`PanicFirewall`) + `NonNull` |
| `synop-node` / `src/python` | Node-API v9 (`napi-rs`) and PyO3 FFI bindings | Checked handles; Rust panics converted to JS/Python exceptions |
| `synop-dist` / `synop-io` / `synop-serve` | Runtime `libnccl.so.2`, mmap checkpoint I/O, low-level pool primitives | Bounds validation + header magic/alignment checks before access |

### Safety Invariants Summary

| Layer | Mechanism | Enforcement | Hot-Path Overhead | Primary Crate |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, zero `.unwrap()`, `clippy.toml` `partial_cmp` ban | Compile time | `0` | 12 pure-Rust core crates |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | Compile time + boundary | `0` bytes extra (`NonZero` niche) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + 1032B `Copy` TLS `ErrorSlot` | Runtime boundary | 1 TLS cell clear per FFI call | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | Construction + compile time | `0` (`#[repr(transparent)]`, 4B/8B) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified / MaskSafe / Finite>` (`PhantomData`) | Compile time + ingress | `0` bytes (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | 4B `DeviceNumericStatus` + affine `VerifiedGrads<'a>` + `step_verified` | Single fused pass + compile time | `0` extra memory pass | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + Lemire rejection | Construction + explicit key | 4-word block cache (4x fewer rounds) | `synop-dtype` |
:::

:::details Domain Scalar Newtypes, C99 Status Codes & FAQ
### Domain Scalar Newtypes (`synop-dtype::finite`)

| Newtype | Size | Invariant | Helpers / Constants | Bug Class Prevented |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Silent `NaN`/`Inf` in rewards, losses, clips; `-0.0` hash mismatches |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | High-precision loss/advantage/metric corruption |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | Division-by-zero in RMSNorm/Adam `eps`, `temperature`, `max_norm` |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | Negative learning rates, weight decay, or KL penalty weights |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | Invalid dropout `p`, Adam `beta1`/`beta2`, `top_p`, GAE `lambda` |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | Positive log-probs ($p > 1$) or `-Inf` crashing GRPO/PPO/DPO ratios |

### C99 `SynopStatus` Codes & `RngDomain` Tags

| Constant | Code | Diagnostic Wrappers |
| :--- | :---: | :--- |
| `SYNOP_OK` | `0` | Success |
| `SYNOP_ERR_NULL_POINTER` | `1` | C99: `synop_last_error_code()` / `synop_last_error_utf8(&out_len)` / `synop_clear_last_error()` |
| `SYNOP_ERR_INVALID_ARG` | `2` | C++20: `synop::last_error_code()`, `err.message` in `synop::Expected<T>` |
| `SYNOP_ERR_NON_FINITE` | `3` | Query `numeric_status_snapshot()` (`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`) then `numeric_status_clear()` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | C#: `SynopSafety.LastErrorCode()`, `SynopResult` |
| `SYNOP_ERR_COMPUTE` | `5` | Java 23: `SynopRuntime.lastErrorCode()` |
| `SYNOP_ERR_RL` | `6` | RL trainer bridge error |
| `SYNOP_ERR_PANIC` | `255` | Caught Rust panic via `ffi_guard` |

All 13 `RngDomain` tags: `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG`, `TELEMETRY`.

### Key Edge-Case Rules

- **All-`-Inf` rows in `softmax_mask_safe`**: Standard `exp(x - max)` computes `exp(-Inf - (-Inf)) = NaN` on fully padded query rows. `softmax_mask_safe` maps all-`-Inf` rows to exact `0.0`, preserving `TypedTensor<Finite>`.
- **`clip_and_verify` vs `GradScaler::try_unscale_and_verify`**: Use `VerifiedGrads::clip_and_verify` for FP32/BF16 fused L2 clipping + verification in one pass; use `GradScaler::try_unscale_and_verify` for FP16 AMP dynamic unscaling, overflow backoff, and atomic step skipping.
:::

:::details Verification Commands
```bash
# 1. Core safety layers: Domain scalars, DeviceBacking, TypedTensor<S>, DeviceNumericStatus, VerifiedGrads
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd

# 2. Enforce workspace clippy.toml ban on partial_cmp
CUDA_VISIBLE_DEVICES= cargo clippy -p synop-dtype -p synop-compute -p synop-autograd -- -D warnings

# 3. FFI PanicFirewall, C++20 (-fno-exceptions -fno-rtti) TypedTensor, C#, and Java 23 parity
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check
```
:::
