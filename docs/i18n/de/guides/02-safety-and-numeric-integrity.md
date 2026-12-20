# 02 — Architektur für Sicherheit & numerische Integrität

:::tldr
- **Ziel** | NULL-Device-Pointer, stille NaN/Inf-Ausbreitung, beschädigte Optimierer-Momente und globalen RNG-Drift in allen 6 Sprachen ausschließen.
- **Reihenfolge** | 5-Schichten-Pipeline -> Typestate & Schrittfolge -> Unsicher vs. SynOP -> FFI-PanicFirewall & PhiloxRng -> Detailreferenz.
- **Garantie** | Kein Hot-Path-Laufzeit-Overhead: `0`-Byte-Phantom-Typestates, `#[repr(transparent)]`-4B/8B-Skalare und ein einziges 4B-`AtomicU32`-Fault-Latch.
:::

---

## 1. Die 5-Schichten-Schutzpipeline

SynOP stoppt numerische und Speicherfehler am frühestmöglichen Compile-Time- oder Grenz-Gate über fünf gestapelte Schichten plus schlüsselbasierten PRNG-Determinismus.

```mermaid
flowchart TD
    L1["1. Crate-Grenze<br/>#![forbid(unsafe_code)] · clippy.toml"]:::copper
    L2["2. Physisches NULL & FFI<br/>DeviceBacking · 1032B PanicFirewall"]:::teal
    L3["3. Domänen-Skalar-Newtypes<br/>FiniteF32 · PositiveF32 · LogProbF32"]:::teal
    L4["4. Zero-Byte-Typestate<br/>TypedTensor&lt;Unverified · MaskSafe · Finite&gt;"]:::teal
    L5["5. Fault-Latch & affines Token<br/>4B DeviceNumericStatus · VerifiedGrads&lt;'a&gt;"]:::copper

    L1 --> L2 --> L3 --> L4 --> L5
```

| Produktionsfehler | Ursache in klassischen Frameworks | SynOP-Schutzschicht | Primäre Crate(s) |
| :--- | :--- | :--- | :--- |
| **NULL- / Zero-Byte-Device-Deref** | OOM oder leere View (`[0, 768]`) übergibt `0x0` an C/CUDA-Kernel | **L2**: `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | `synop-hal` |
| **Kausaler `-Inf`-Leak / All-`-Inf`-NaN** | Maskierte Logits gelangen in Linear-Layer oder `exp(-Inf)/0 = NaN` | **L4**: `TypedTensor<MaskSafe>` bereinigt über `softmax_mask_safe` -> `Finite` | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **NaN-vergiftete Optimierer-Momente** | Ungeprüftes `optimizer.step()` kippt AdamW `(m, v)` dauerhaft auf `NaN` | **L5**: 4B `DeviceNumericStatus` + affines `VerifiedGrads<'a>` + `GradScaler` | `synop-compute`, `synop-autograd` |
| **Globaler veränderlicher RNG-Drift** | `torch.manual_seed` koppelt Dropout, Logging und Rank-Sharding | **PRNG**: `PhiloxRng` + 13 `RngDomain`-Tags + kryptografisches `fork()` | `synop-dtype`, `synop-translate` |
| **NaN-stille Sortierung & `.unwrap()`-Panics** | `partial_cmp` liefert `None` bei `NaN` und verfälscht Top-$k$-Routing | **L1**: `#![forbid(unsafe_code)]`, null `.unwrap()`, `clippy.toml`-Verbot für `partial_cmp` | 12 Kern-Crates + `clippy.toml` |

---

## 2. Compile-Time-Typestate & Ausführungsreihenfolge

### Typestate-Übergänge (`TypedTensor<S>`)

`TypedTensor<S>` (`crates/synop-compute/src/typed_tensor.rs`) ist `#[repr(transparent)]` über `DenseTensor` mit einem `0`-Byte-`PhantomData<S>`-Marker (`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()` in Rust; `8` Byte in C++20).

```mermaid
stateDiagram-v2
    direction LR
    state "TypedTensor&lt;Unverified&gt;<br/>Roher FFI- / Disk-Eingang" as Unverified
    state "TypedTensor&lt;MaskSafe&gt;<br/>-Inf erlaubt; kein NaN/+Inf" as MaskSafe
    state "NonFiniteError<br/>NaN oder Inf abgewiesen" as NonFiniteError
    state "TypedTensor&lt;Finite&gt;<br/>100% endliche Werte" as Finite

    [*] --> Unverified : from_raw()
    Unverified --> MaskSafe : verify_mask_safe()
    Unverified --> NonFiniteError : NaN / Inf
    Unverified --> Finite : verify_finite()
    MaskSafe --> Finite : softmax_mask_safe()
```

### Ausführungsreihenfolge im Trainingsschritt

Kernel protokollieren numerische Fehler über einen einzigen relaxierten 4-Byte-Atomicschreibzugriff (`DeviceNumericStatus`) ohne Host-Synchronisation pro Op. `VerifiedGrads<'a>` liest und löscht das Latch einmal an der Optimierergrenze, bevor Gewichte mutieren dürfen.

```mermaid
sequenceDiagram
    autonumber
    participant Host as Host
    participant Kern as Autograd / Kernel
    participant Latch as DeviceNumericStatus (4B)
    participant Grads as VerifiedGrads&lt;'a&gt;
    participant Opt as Optimierer

    Host->>Kern: Forward- &amp; Backward-Pass
    Kern->>Latch: atomicOr(flags | op_tag) bei NaN/Inf
    Host->>Grads: clip_and_verify() / try_unscale_and_verify()
    Grads->>Latch: check_and_clear() (atomarer Swap)
    Latch-->>Grads: sauber (0) oder Fehlermaske + erstes op_tag
    Note over Grads,Opt: Bei Fehler: GradScaler senkt Scale, leert Latch, liefert None (Gewichte unverändert)
    Grads->>Opt: step_verified(params, verified) [verbraucht Token]
    Opt-->>Host: Gewichte mit nachweislich endlichen Gradienten aktualisiert
```

### Fünfstufiger Sicherheits-Lebenszyklus

:::steps
#### 1. Crate-Grenzen & Totalordnung erzwingen

Zwölf reine Rust-Crates (`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework`, `synop-translate`) sowie die Sicherheitsmodule von `synop-compute` (`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/`, `domains/`) erzwingen `#![forbid(unsafe_code)]`. Produktivcode liefert typisierte Fehler (`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`) ohne `.unwrap()`, und `clippy.toml` untersagt `core::cmp::PartialOrd::partial_cmp` workspace-weit.

#### 2. Gerätespeicher in `DeviceBacking` kapseln

`synop-hal::core::types` definiert 8-Byte-`DeviceAddr(NonZeroU64)` (mit überlaufgeprüftem `checked_add`) und `DeviceBacking::{Empty, Allocated { addr: DeviceAddr, len: NonZeroUsize }}`. `DeviceBacking::from_raw(raw_ptr, byte_len, op)` trennt leere Views (`byte_len == 0`) von echten Allokationen und lehnt `byte_len > 0 && raw_ptr == 0` mit `Err(HalError::NullPointer { op })` ab.

#### 3. Hyperparameter in Domänenskalare validieren

Erzeugen Sie `#[repr(transparent)]`-Skalare einmalig an der API-Grenze per `try_new(...)`; C++20 (`synop/safety.hpp`), C# (`SynOP.Safety`) und Java 23 (`rs.synop.safety.DomainScalars`) bieten identische 4B/8B-Layouts.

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

#### 4. `TypedTensor<S>`-Zustandsübergänge propagieren

Jeder Übergang wird zur Compile-Zeit in Rust, C++20 (`requires std::is_same_v<State, ...>`) und C# (`TypedTensorOps`-Erweiterungsmethoden) geprüft.

| Ausgangszustand | Operation | Zielzustand | Garantie |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `Unverified` | Zero-Copy-Eingangswrapper |
| `Unverified` | `.verify_finite(&ctx, op)` | `Finite` | Lehnt `NaN`, `+Inf`, `-Inf` ab |
| `Unverified` | `.verify_mask_safe(&ctx, op)` | `MaskSafe` | Lehnt `NaN`, `+Inf` ab; erlaubt `-Inf` |
| `Finite` | `.into_mask_safe()` | `MaskSafe` | Kostenlose Erweiterung (`Finite ⊂ MaskSafe`) |
| `Finite` + `Finite` | `add_finite(&ctx, &a, &b)` | `Finite` | Lehnt Überlauf nach `±Inf` ab |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `MaskSafe` | Obere Dreiecksmaske `0.0` / `-Inf` |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `MaskSafe` | Lehnt `NaN` / `+Inf` ab |
| `MaskSafe` | `softmax_mask_safe(&ctx, &logits)` | `Finite` | Bereinigt `-Inf -> 0.0` (Voll-`-Inf`-Zeilen -> `0.0`, nie `NaN`) |
| `MaskSafe` | `log_softmax_mask_safe(&ctx, &logits)` | `MaskSafe` | Erhält `-Inf`; lehnt `NaN` / `+Inf` ab |

#### 5. Updates über `DeviceNumericStatus` & `VerifiedGrads<'a>` freigeben

`DeviceNumericStatus` packt Fehlerflags in ein 4-Byte-`AtomicU32` (oder GPU-`atomicOr`): Bit 31 (`0x8000_0000`, `FLAG_NAN`), Bit 30 (`0x4000_0000`, `FLAG_POS_INF`), Bit 29 (`0x2000_0000`, `FLAG_NEG_INF`) und Bits 0..=28 (`0x1FFF_FFFF`, `OP_TAG_MASK` für den ersten auslösenden `OpCode`). Das nicht-`Copy`, nicht-`Clone` affine Token entsteht über `VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify` (fusionierter L2-Norm- + Endlichkeitspass) oder `GradScaler::try_unscale_and_verify` (AMP).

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

Für Schicht-2-`synop_tensor::Tensor`-Handles bietet `synop_inspect::scan_non_finite(ctx, &tensor)` einen direkten schreibgeschützten `(nan_count, inf_count)`-Scan.
:::

---

## 3. Unsichere Muster vs. SynOP-Garantien

### 1. Sortierung & `clippy.toml`-Verbot von `partial_cmp`

:::compare
@col bad NaN-stilles `partial_cmp` (von Clippy blockiert)
```rust
// FAILS clippy (`disallowed_methods`):
// partial_cmp returns None on NaN, turning
// unwrap_or(Ordering::Equal) into top-k corruption.
scores.sort_by(|a, b| {
    b.partial_cmp(a)
        .unwrap_or(std::cmp::Ordering::Equal)
});
```

@col good Totalordnung über `FiniteF32` oder `total_cmp`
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

### 2. Rohe Device-Pointer vs. `DeviceBacking`

:::compare
@col bad Ungeprüfter `u64`-Pointer + Länge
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

### 3. Ungeprüfte Updates & durchsickernde Masken vs. Typestate + affines Token

:::compare
@col bad Durchgesickertes `MaskSafe` oder doppeltes `step_verified`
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

@col good Bereinigendes `softmax_mask_safe` + einmaliges `step_verified`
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

:::details C++20-Äquivalent (`cpp/include/synop/tensor.hpp`, `requires`-Concepts)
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

## 4. FFI-PanicFirewall & schlüsselbasierter Determinismus

Das Unwinding einer Rust-Panic über `extern "C"` ist UB, und Heap-allozierte TLS-Strings stürzen ab, sobald Unity, UE5 oder die JVM `dlclose`/`FreeLibrary` aufrufen. Unabhängig davon zerstört globaler veränderlicher RNG die bitgenaue Reproduzierbarkeit über Worker hinweg.

:::cards
@card [FIREWALL] `ffi_guard` (`synop-ffi`)
Kapselt jeden `extern "C"`-Einstiegspunkt in `catch_unwind(AssertUnwindSafe(f))`, bildet typisierte Fehler auf `SynopStatus` (`0..6`) und unerwartete Panics auf `SYNOP_ERR_PANIC (255)` ab.

@card [TLS] 1032B `!needs_drop` `ErrorSlot`
Fester `#[repr(C)]`-`Copy`-Puffer ohne Heap-Allokation und ohne TLS-Destruktoren, abfragbar über `synop_last_error_code()`, `synop_last_error_utf8(&out_len)` und `synop_clear_last_error()`.

@card [PRNG] Philox-4x32-10 + `RngDomain`
13 explizite 64-Bit-Domänen (`PhiloxKey::from_seed_domain`), kryptografisches `fork(id)`, Lemire-Rejection (`next_bounded_u32/u64`, `shuffle`) und 53-Bit-`next_open01_f64()` in `(0.0, 1.0)`.

@card [TRANSLATE] Automatisches RNG-Lifting
`synop-translate` (`DialectVerifier` und `SourceRewriter`) hebt zustandsbehaftete `torch.randn(...)`-Aufrufe automatisch in schlüsselbasierte `PhiloxRng`- / `jax.random.split`-Streams an.
:::

:::compare
@col a 1032-Byte `dlclose`-sicherer TLS-`ErrorSlot` (`crates/synop-ffi/src/firewall.rs`)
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

@col b Domänengetrennter `PhiloxRng` & Child-Forking (`synop-dtype::rng`)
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

## 5. Detailreferenz

:::details Auditierte Unsafe-Grenzen & Sicherheitsinvarianten-Matrix
### Auditierte `unsafe`-Grenzen

| Grenz-Crate / Modul | Grund für `unsafe` | Auditierte Invariante |
| :--- | :--- | :--- |
| `synop-hal::pal` | Dynamisches Treiberladen via `dlopen` / `dlsym`, OS-Speicherabfragen | Null-geprüfte Symbolpointer; Fork-Epochen-Guards |
| `synop-hal::cpu` | Explizite AVX2+FMA+F16C-Intrinsics, Linux-THP-Slab, MXCSR-`DenormalGuard` | Laufzeit-ISA-Probe vor Dispatch; bereichsgeprüfte Slices |
| `synop-hal::accel` | C-APIs für CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan, TPU PJRT | Jeder Device-Pointer in `DeviceAddr`/`DeviceBacking` gekapselt |
| `synop-ffi` | `extern "C"`-Einstiegspunkte für C99/C++20/C#/Java/UE5/Unity | Jeder Einstiegspunkt in `ffi_guard` (`PanicFirewall`) + `NonNull` gekapselt |
| `synop-node` / `src/python` | Node-API-v9- (`napi-rs`) und PyO3-FFI-Bindungen | Geprüfte Handles; Rust-Panics in JS-/Python-Exceptions gewandelt |
| `synop-dist` / `synop-io` / `synop-serve` | Dynamisches `libnccl.so.2`, mmap-Checkpoint-I/O, Low-Level-Pool-Primitive | Bereichsprüfung + Header-Magic-/Alignment-Checks vor Zugriff |

### Zusammenfassung der Sicherheitsinvarianten

| Schicht | Mechanismus | Durchsetzung | Hot-Path-Overhead | Primäre Crate |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, null `.unwrap()`, `clippy.toml`-`partial_cmp`-Verbot | Compile-Zeit | `0` | 12 reine Rust-Kern-Crates |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | Compile-Zeit + Grenze | `0` Zusatzbytes (`NonZero`-Nische) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + 1032B `Copy`-TLS-`ErrorSlot` | Laufzeitgrenze | 1 TLS-Zell-Clear pro FFI-Aufruf | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | Konstruktion + Compile-Zeit | `0` (`#[repr(transparent)]`, 4B/8B) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified / MaskSafe / Finite>` (`PhantomData`) | Compile-Zeit + Eingang | `0` Byte (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | 4B `DeviceNumericStatus` + affines `VerifiedGrads<'a>` + `step_verified` | Ein fusionierter Pass + Compile-Zeit | `0` extra Speicherpass | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + Lemire-Rejection | Konstruktion + expliziter Key | 4-Word-Block-Cache (4x weniger Runden) | `synop-dtype` |
:::

:::details Domänen-Skalar-Newtypes, C99-Statuscodes & FAQ
### Domänen-Skalar-Newtypes (`synop-dtype::finite`)

| Newtype | Größe | Invariante | Hilfsfunktionen / Konstanten | Verhinderte Fehlerklasse |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Stilles `NaN`/`Inf` in Rewards, Losses, Clips; `-0.0`-Hash-Diskrepanzen |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()` (`-0.0` -> `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Hochpräzise Loss-/Advantage-/Metrik-Verfälschung |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | Division durch Null in RMSNorm/Adam `eps`, `temperature`, `max_norm` |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | Negative Lernraten, Weight Decay oder KL-Strafgewichte |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | Ungültiges Dropout `p`, Adam `beta1`/`beta2`, `top_p`, GAE `lambda` |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | Positive Log-Probs ($p > 1$) oder `-Inf`, die GRPO/PPO/DPO-Ratios zerstören |

### C99-`SynopStatus`-Codes & `RngDomain`-Tags

| Konstante | Code | Diagnostik-Wrapper |
| :--- | :---: | :--- |
| `SYNOP_OK` | `0` | Erfolg |
| `SYNOP_ERR_NULL_POINTER` | `1` | C99: `synop_last_error_code()` / `synop_last_error_utf8(&out_len)` / `synop_clear_last_error()` |
| `SYNOP_ERR_INVALID_ARG` | `2` | C++20: `synop::last_error_code()`, `err.message` in `synop::Expected<T>` |
| `SYNOP_ERR_NON_FINITE` | `3` | Abfrage `numeric_status_snapshot()` (`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`), dann `numeric_status_clear()` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | C#: `SynopSafety.LastErrorCode()`, `SynopResult` |
| `SYNOP_ERR_COMPUTE` | `5` | Java 23: `SynopRuntime.lastErrorCode()` |
| `SYNOP_ERR_RL` | `6` | RL-Trainer-Brückenfehler |
| `SYNOP_ERR_PANIC` | `255` | Abgefangene Rust-Panic über `ffi_guard` |

Alle 13 `RngDomain`-Tags: `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG`, `TELEMETRY`.

### Zentrale Randfallregeln

- **Voll-`-Inf`-Zeilen in `softmax_mask_safe`**: Standard-`exp(x - max)` berechnet `exp(-Inf - (-Inf)) = NaN` auf vollständig gepaddeten Query-Zeilen. `softmax_mask_safe` bildet Voll-`-Inf`-Zeilen exakt auf `0.0` ab und bewahrt `TypedTensor<Finite>`.
- **`clip_and_verify` vs. `GradScaler::try_unscale_and_verify`**: Nutzen Sie `VerifiedGrads::clip_and_verify` für fusioniertes FP32/BF16-L2-Clipping + Verifikation in einem Pass; nutzen Sie `GradScaler::try_unscale_and_verify` für dynamisches FP16-AMP-Unscaling, Überlauf-Backoff und atomares Überspringen von Schritten.
:::

:::details Verifikationsbefehle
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
