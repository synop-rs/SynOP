# 02 — Safety & Numeric Integrity Architecture

Deep learning frameworks routinely suffer from silent production bugs: null device pointers after OOM or zero-sized allocations, silent `NaN`/`Inf` propagation through causal attention masks or mixed-precision backward passes, and non-deterministic global RNG mutation.

SynOP treats **NULL, NaN, and Inf elimination as a first-class type-system invariant**, not an afterthought.

---

## 1. The Five-Layer Defense Model

```mermaid
flowchart LR
    L1["1. Crate Boundary<br/>#![forbid(unsafe_code)]<br/>0 production .unwrap()"]
    L2["2. Physical NULL Exclusion<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. Domain Scalar Newtypes<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. Zero-Byte Typestate<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. Zero-Extra-Pass Latch<br/>4B DeviceNumericStatus<br/>Affine VerifiedGrads&lt;'a&gt;"]

    L1 --> L2 --> L3 --> L4 --> L5
```

---

## 2. Crate-Level `unsafe` Containment & Zero `.unwrap()`

- **Pure-Rust core crates** (`synop-dtype`, `synop-opschema`, `synop-dist`, `synop-graph`, `synop-tensor`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-serve`, `synop-framework`, `synop-translate`) enforce `#![forbid(unsafe_code)]` at the crate root.
- **Unsafe isolation**: `unsafe` exists strictly inside OS/hardware boundary modules (`synop-hal::pal`, device driver dynamic loaders, and FFI ABI entry points in `synop-ffi` / `synop-node`), audited against explicit invariants.
- **No production `.unwrap()`**: Production code returns typed errors (`ComputeError`, `HalError`, `InspectError`, `TranslateError`, etc.) rather than panicking.
- **NaN-unsafe ordering ban**: `clippy.toml` disallows `partial_cmp` in favor of total ordering (`f32::total_cmp` / `f64::total_cmp`) so NaN never silently breaks sorting, `argmax`, or top-$k$ routing.

---

## 3. Physical NULL Exclusion (`synop-hal`)

Zero-byte tensors and unallocated buffers are a common source of null pointer dereferences across GPU drivers and C FFI boundaries.

SynOP splits backing storage structurally in `synop-hal`:

- `DeviceAddr(NonZeroU64)`: An allocated device pointer is guaranteed non-zero at the type level. Constructing `DeviceAddr::new(0)` returns `Err(HalError::NullPointer)`.
- `DeviceBacking`:
  - `DeviceBacking::Empty` — zero-sized view/tensor; cannot be dereferenced as a device address.
  - `DeviceBacking::Allocated { addr: DeviceAddr, bytes: usize, ... }` — physically non-null allocation.
- Across C99/C++20/C#/Java FFI (`synop-ffi`), every opaque handle passes through a null-check firewall and a thread-local `PanicFirewall` (`catch_unwind` + error code + `synop_last_error_message()`), ensuring Rust panics never unwind across ABI boundaries.

---

## 4. Domain Numeric Newtypes (`synop-dtype`)

Hyperparameters, probabilities, loss weights, and learning rates are validated once at construction time using zero-overhead newtypes:

| Type | Invariant | Typical Use |
| :--- | :--- | :--- |
| `FiniteF32` / `FiniteF64` | `v.is_finite()` (rejects `NaN`, `+Inf`, `-Inf`) | Losses, rewards, gradient clips, temperatures |
| `PositiveF32` / `PositiveF64` | `v.is_finite() && v > 0.0` | `eps`, learning rates, variance floors, RoPE `theta` |
| `NonNegativeF32` | `v.is_finite() && v >= 0.0` | Weight decay, L1/L2 norms, KL penalties |
| `UnitIntervalF32` | `0.0 <= v <= 1.0` | Dropout rates, EMA decay, PPO clip $\epsilon$ |
| `LogProbF32` | `v.is_finite() && v <= 0.0` | Token log-probabilities in RLVR (`GRPO`, `PPO`, `DPO`) |

---

## 5. Zero-Byte Phantom Typestate: `TypedTensor<S>` (`synop-compute`)

Causal attention masks legitimately contain $-\infty$ (`-inf`) before `softmax`. Treating all tensors as identically "finite" either forbids standard causal masking or disables NaN/Inf checking altogether.

SynOP solves this with a **zero-byte `PhantomData` typestate** (`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()`):

- `TypedTensor<Unverified>`: Newly loaded or externally imported tensor; must be verified before entering safe math pipelines.
- `TypedTensor<Finite>`: Proven free of `NaN` and `±Inf`.
- `TypedTensor<MaskSafe>`: Proven free of `NaN` and `+Inf`, permitting `-Inf` exclusively for additive attention masks.

### State Transitions (Enforced at Compile Time)

```
DenseTensor / Unverified
   ├── verify_finite() ──────────▶ TypedTensor<Finite>
   └── causal_mask_f32() ────────▶ TypedTensor<MaskSafe>

TypedTensor<Finite> + TypedTensor<MaskSafe>
   └── apply_additive_mask() ────▶ TypedTensor<MaskSafe>
           └── softmax_mask_safe() ──▶ TypedTensor<Finite>   (purifies -inf -> 0.0!)
```

This exact typestate is preserved not only in Rust (`synop_compute::TypedTensor<S>`), but also in **C++20** (`synop::TypedTensor<synop::FiniteState>` / `MaskSafeState` / `UnverifiedState`, zero runtime overhead) and **C#** (`TypedTensor<FiniteState>`).

---

## 6. Zero-Extra-Pass Numeric Latch & Affine `VerifiedGrads<'a>`

Checking every gradient tensor in a separate kernel wastes memory bandwidth on large models. SynOP uses a two-part zero-extra-pass design:

1. **4-Byte Lock-Free `DeviceNumericStatus` Latch**: Compute kernels and backward passes atomically set bitflags (`HAS_NAN`, `HAS_INF`, `HAS_SUBNORMAL`) while writing outputs in the same memory pass.
2. **Affine `VerifiedGrads<'a>` Token**:
   - `verify_grads(...)` inspects the latch / gradient buffers and produces a single-use `VerifiedGrads<'a>` capability token only when every gradient is finite.
   - `Optimizer::step_verified(&mut self, verified: VerifiedGrads<'_>)` **consumes** the token by value, guaranteeing at compile time that an optimizer step cannot apply corrupted `NaN`/`Inf` gradients to model parameters.

---

## 7. Deterministic Keyed PRNG (`PhiloxRng`)

Global mutable RNG state breaks reproducibility across multi-GPU, multi-threaded, and cross-framework runs.

- `synop-dtype::PhiloxRng` implements counter-based **Philox-4x32-10** with explicit domain separation (`RngDomain::WEIGHT_INIT`, `RngDomain::DROPOUT`, `RngDomain::SAMPLING`, `RngDomain::EXPLORATION`).
- When `synop-translate` ingests a PyTorch model using stateful `torch.randn(...)`, both `DialectVerifier` (canonical mode) and `SourceRewriter` (hybrid rewrite mode) automatically lift it into explicit keyed `PhiloxRng` / `jax.random.split` streams.
