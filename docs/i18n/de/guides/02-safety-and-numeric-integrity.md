# 02 — Architektur für Sicherheit & Numerische Integrität

Deep-Learning-Frameworks versagen im Produktivbetrieb regelmäßig **stillschweigend**. Anders als Webserver, die bei einem Fehler HTTP 500 zurückgeben, produziert ein numerischer Fehler in einem neuronalen Netz unauffällig plausibel wirkende Tensoren, bis ein dreitägiger Trainingslauf plötzlich zu `NaN` kollabiert oder ein Inferenz-Worker in einer Game-Engine auf dem Rechner eines Kunden per Segfault abstürzt.

SynOP behandelt **die Eliminierung von NULL, NaN, Inf und Nicht-Determinismus als erstklassige Typsystem-Invarianten**, die von der `#![no_std]`-Skalar-Blattschicht bis hinauf in die C++20-, C#- und Java-23-Bindings durchgesetzt werden.

---

## 1. Warum Deep-Learning-Frameworks in der Produktion stillschweigend versagen

Bevor wir uns dem Typsystem von SynOP zuwenden, betrachten wir fünf konkrete Fehlermuster, die in traditionellen Frameworks jede Woche auftreten:

1. **NULL- / Zero-Byte-Gerätezeiger nach OOM oder leeren Views**: Ein Slice der Länge null (`shape = [0, 768]`) oder eine fehlgeschlagene GPU-Allokation liefert die Adresse `0x0`. Nachgelagerte C-/CUDA-Kernel dereferenzieren sie ungeprüft — mit der Folge eines Treiber-Segfaults oder von Undefined Behavior über FFI.
2. **Durchsickern von `-Inf` aus kausaler Attention in Gradienten oder lineare Schichten**: Obere Dreiecksmasken für kausale Attention verwenden vor `softmax` legitimerweise `-Inf`. Gelangt ein maskierter Logit-Tensor versehentlich in eine Projektionsschicht oder eine Residual-Summe — oder enthält eine reine Padding-Zeile ausschließlich `-Inf`-Werte (`exp(-Inf) / 0.0 = 0.0 / 0.0 = NaN`) —, infiziert `NaN` stillschweigend den gesamten Backward-Pass.
3. **NaN-Vergiftung von Optimizer-Momenten**: Ein einziger FP16-Überlauf erzeugt einen einzigen `NaN`-Gradienten. Läuft `optimizer.step()` ohne Endlichkeitsprüfung, rasten die ersten und zweiten Momentpuffer (`m`, `v`) von AdamW dauerhaft auf `NaN` ein und zerstören den Checkpoint selbst dann, wenn der nächste Batch sauber ist.
4. **Globaler mutierbarer RNG-Drift (`torch.manual_seed`)**: Globaler RNG-Zustand verändert sich immer dann, wenn *irgendein* Subsystem Zufallszahlen zieht. Das Hinzufügen einer Logging-Sonde, das Umordnen asynchroner Worker oder das Sharding über Ranks verschiebt jede nachfolgende Dropout-Maske und jedes Token-Sample und bricht bitgenaue Reproduzierbarkeit.
5. **NaN-stille Sortierung & In-Place-Aliasing**: Der Standard-IEEE-754-Gleitkommaver­gleich (`partial_cmp`) liefert für `NaN` `None` und korrumpiert dadurch stillschweigend `sort_by`, `argmax` und MoE-Top-$k$-Experten-Routing. Gleichzeitig überschreibt ungeprüftes In-Place-Aliasing in dynamischen Graphen Aktivierungen, die noch vom Backward-Pass benötigt werden.

---

## 2. Das Fünf-Schichten-Verteidigungsmodell

SynOP fängt jedes dieser Fehlermuster an der frühestmöglichen Grenze über fünf gestapelte Schichten ab (ergänzt durch querschnittlichen Keyed-PRNG-Determinismus):

```mermaid
flowchart LR
    L1["1. Crate-Grenze<br/>#![forbid(unsafe_code)]<br/>0 Produktiv-.unwrap()"]
    L2["2. Physischer NULL-Ausschluss<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. Domänenskalar-Newtypes<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. Zero-Byte-Typestate<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. Zero-Extra-Pass-Latch<br/>4B DeviceNumericStatus<br/>Affines VerifiedGrads&lt;'a&gt;"]

    L1 --> L2 --> L3 --> L4 --> L5
```

Jede Schicht ist auf **null Laufzeitkosten im Hot Path** ausgelegt: Phantom-Marker belegen `0` Byte, Domänenskalare sind `#[repr(transparent)]`-Werte mit 4 bzw. 8 Byte, und der numerische Fehler-Latch ist ein einzelnes 4-Byte-`AtomicU32`, das einmal pro Optimizer-Schritt geprüft wird.

---

## 3. Schicht 1 — `#![forbid(unsafe_code)]`, auditierte Grenzen, null `.unwrap()` & `clippy.toml`

### 3.1 Crate-Root `#![forbid(unsafe_code)]` & Karte der auditierten `unsafe`-Grenzen

Zwölf reine Rust-Core-Crates erzwingen `#![forbid(unsafe_code)]` direkt an der Crate-Wurzel:
`synop-dtype`, `synop-opschema`, `synop-graph`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-framework` und `synop-translate`. Zusätzlich erzwingen die Compute-Sicherheitsmodule innerhalb von `synop-compute` (`typed_tensor.rs`, `rng.rs`, `optim_ops.rs`, `kernels/` und `domains/`) ebenfalls `#![forbid(unsafe_code)]`.

`unsafe` ist strikt auf auditierte Hardware-/OS-/ABI-Grenzen isoliert:

| Grenz-Crate / Modul | Warum `unsafe` existiert | Auditierte Invariante |
| :--- | :--- | :--- |
| `synop-hal::pal` | Dynamisches Treiberladen per `dlopen` / `dlsym`, OS-Speicherabfragen | Null-geprüfte Symbolzeiger; Fork-Epochen-Guards |
| `synop-hal::cpu` | Explizite AVX2+FMA+F16C-Intrinsics, Linux-THP-Slab, MXCSR-`DenormalGuard` | Laufzeit-ISA-Prüfung vor Dispatch; bereichsgeprüfte Slices |
| `synop-hal::accel` | C-APIs für CUDA Driver/NVRTC/cuBLASLt, ROCm/HIP, Metal, Vulkan, TPU PJRT | Jeder Gerätezeiger in `DeviceAddr`/`DeviceBacking` gekapselt |
| `synop-ffi` | `extern "C"`-Einstiegspunkte für C99/C++20/C#/Java/UE5/Unity | Jeder Einstiegspunkt umschlossen von `ffi_guard` (`PanicFirewall`) + `NonNull` |
| `synop-node` / `src/python` | Node-API-v9- (`napi-rs`) und PyO3-FFI-Bindings | Geprüfte Handles; Rust-Panics werden in JS-/Python-Exceptions übersetzt |
| `synop-dist` / `synop-io` / `synop-serve` | Laufzeit-`libnccl.so.2`, mmap-Checkpoint-I/O, Low-Level-Pool-Primitive | Bereichsvalidierung + Header-Magic-/Alignment-Prüfungen vor Zugriff |

### 3.2 Null Produktiv-`.unwrap()` & Workspace-weites `clippy.toml`-Verbot von `partial_cmp`

Produktivcodepfade verwenden niemals `.unwrap()` oder `.expect()`; sie liefern typisierte Fehler zurück (`ComputeError`, `HalError`, `NonFiniteError`, `DomainScalarError`, `InspectError`, `TranslateError`).

Darüber hinaus verbietet `clippy.toml` im Repository-Wurzelverzeichnis workspace-weit `core::cmp::PartialOrd::partial_cmp`:

```toml
# clippy.toml
disallowed-methods = [
    { path = "core::cmp::PartialOrd::partial_cmp", reason = "Use FiniteF32/FiniteF64::cmp or validate finiteness + f32/f64::total_cmp to prevent silent NaN ordering corruption" },
]
```

**SCHLECHT — von Clippy abgelehnt (zerstört stillschweigend Top-$k$-Routing, sobald `NaN` auftritt):**

```rust
// FAILS clippy (`disallowed_methods`): partial_cmp returns None on NaN,
// turning unwrap_or(Ordering::Equal) into arbitrary order corruption!
scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
```

**GUT — kompiliert sauber mit mathematisch sauberer Totalordnung:**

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

## 4. Schicht 2 — Physischer NULL-Ausschluss (`synop-hal`) & FFI-`PanicFirewall` (`synop-ffi`)

### 4.1 `DeviceAddr(NonZeroU64)` und `DeviceBacking::{Empty, Allocated}`

In `synop-hal::core::types` kann ein Gerätezeiger niemals stillschweigend `0` sein:

- `DeviceAddr(core::num::NonZeroU64)`: `#[repr(transparent)]`, 8 Byte. `DeviceAddr::new(0)` liefert `None`; `checked_add(offset)` weist `u64`-Überläufe ab.
- `DeviceBacking`: Trennt Zero-Byte-Views strukturell von echten Allokationen:
  - `DeviceBacking::Empty` — Zero-Byte-Tensor; besitzt **überhaupt kein Adressfeld**.
  - `DeviceBacking::Allocated { addr: DeviceAddr, len: NonZeroUsize }` — physisch nicht-leerer Zeiger gepaart mit garantiert positiver Byte-Länge.
- `DeviceBacking::from_raw(raw_ptr, byte_len, op)` liefert `Ok(DeviceBacking::Empty)` bei `byte_len == 0`, `Ok(DeviceBacking::Allocated { .. })`, wenn beide ungleich null sind, und **`Err(HalError::NullPointer { op })`** bei `byte_len > 0 && raw_ptr == 0`.

**SCHLECHT — Roher Zeiger + Länge erlaubt NULL-Dereferenzierung auf nicht-leerem Puffer:**

```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 while byte_len == 4096!
    cuda_launch_raw(raw_ptr, byte_len); // Segfault or silent driver corruption
}
```

**GUT — Strukturell unmöglich, NULL an einen Kernel-Launch zu übergeben:**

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

### 4.2 FFI-`PanicFirewall` & 1032-Byte `dlclose`-sicherer TLS-`ErrorSlot`

Das Abwickeln (Unwinding) einer Rust-Panic über `extern "C"` hinweg ist sofortiges Undefined Behavior. Schlimmer noch: Ein heap-allokierter `String` in einem `thread_local!` innerhalb einer dynamisch geladenen `.so`/`.dll` kann zum Absturz führen, wenn Unity, UE5 oder die JVM die Bibliothek über `dlclose` / `FreeLibrary` entlädt, während noch TLS-Destruktoren registriert sind.

`synop-ffi` löst beide Probleme in `crates/synop-ffi/src/firewall.rs`:
1. **`ffi_guard`**: Jeder `extern "C"`-Einstiegspunkt läuft in `std::panic::catch_unwind(AssertUnwindSafe(f))` und bildet `Ok(())` auf `SYNOP_OK (0)`, typisierte Fehler auf `SynopStatus`-Codes fester Breite (`SYNOP_ERR_NULL_POINTER = 1`, `SYNOP_ERR_INVALID_ARG = 2`, `SYNOP_ERR_NON_FINITE = 3`, `SYNOP_ERR_OUT_OF_DOMAIN = 4`, `SYNOP_ERR_COMPUTE = 5`, `SYNOP_ERR_RL = 6`) und jede unerwartete Panic auf `SYNOP_ERR_PANIC (255)` ab.
2. **1032-Byte `Copy`- (`!needs_drop`) TLS-`ErrorSlot`**:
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
   Da `ErrorSlot` null Heap-Allokationen und `!needs_drop` besitzt, benötigt er **null TLS-Destruktoren** und ist vollständig `dlclose`/`FreeLibrary`-sicher.
3. **Diagnostische C99-API**: Aufrufer inspizieren Fehler auf dem aktuellen Thread mit `synop_last_error_code()`, `synop_last_error_utf8(&out_len)` und `synop_clear_last_error()` (gekapselt als `synop::last_error_code()` in C++20, `SynopSafety.LastErrorCode()` in C# und `SynopRuntime.lastErrorCode()` in Java 23).

---

## 5. Schicht 3 — Domänenskalar-Newtypes (`synop-dtype`)

Das Übergeben roher `f32`-Hyperparameter lädt geradezu zu Division durch null (`eps = 0.0`), negativen Temperaturen, ungültigen Dropout-Raten (`p = 1.5`) und korrupten positiven Log-Wahrscheinlichkeiten (`log_p = +0.2`, was $p > 1$ bedeutet) ein.

`synop-dtype::finite` definiert sechs Zero-Overhead-`#[repr(transparent)]`-Newtypes, die einmalig bei der Konstruktion über `try_new(...)` validiert werden:

| Newtype | Größe | Invariante | Hilfsfunktionen / Konstanten | Verhinderte Fehlerklasse |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Stilles `NaN`/`Inf` in Rewards, Losses, Clips; `-0.0`-Hash-Abweichungen |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()` (`-0.0` → `+0.0`) | `ZERO`, `ONE`, `checked_add/sub/mul/div`, `Ord`/`Eq`/`Hash` | Hochpräzise Loss-/Advantage-/Metrik-Korruption |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`, `EPS_1E8`, `ONE`, `as_finite()` | Division durch null in RMSNorm-/Adam-`eps`, Sampling-`temperature`, `max_norm` |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`, `ONE`, `as_finite()` | Negative Lernraten, Weight Decay oder KL-Strafgewichte |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`, `ONE`, `complement()` (`1.0 - v`) | Ungültiges Dropout-`p`, Adam-`beta1`/`beta2`, `top_p`, GAE-`lambda` |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`, `as_finite()` | Positive Log-Probs ($p > 1$) oder `-Inf`, die GRPO-/PPO-/DPO-Importance-Ratios sprengen |

**SCHLECHT — Rohes `f32` lässt `eps = 0.0` oder positive Log-Probs bis zu den Mathematik-Kerneln durch:**

```rust
// Nothing stops a caller from passing eps = 0.0 or log_prob = +0.5!
let bad_eps = 0.0_f32;
let bad_logp = 0.5_f32; // mathematically impossible: exp(0.5) = 1.65 > 1.0
```

**GUT — Domäneninvarianten an der Grenze erzwungen, mit null Laufzeitkosten dahinter:**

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

Alle sechs Typen besitzen exakte 4B-/8B-Spiegelungen in C++20 (`synop/safety.hpp`), C# (`SynOP.Safety`) und Java 23 (`rs.synop.safety.DomainScalars`).

---

## 6. Schicht 4 — Zero-Byte-Phantom-Typestate: `TypedTensor<S>` (`synop-compute`)

Eine naive Regel wie „alle Unendlichkeiten überall verbieten“ bricht Standard-Transformer-Attention, da kausale Masken künftigen Positionen bewusst `-Inf` hinzufügen, damit in `softmax` exakt `exp(-Inf) == 0.0` entsteht.

SynOP löst dies sauber über einen versiegelten **0-Byte-`PhantomData`-Typestate** in `crates/synop-compute/src/typed_tensor.rs`:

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

### 6.1 Exakte Zustandsübergangstabelle

| Ausgangszustand | Operation | Zielzustand | Was bewiesen / ausgeführt wird |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `TypedTensor<Unverified>` | Kapselt unvalidierten FFI-/Disk-Eingang (Zero-Copy) |
| `TypedTensor<Unverified>` | `.verify_finite(&ctx, op)` | `TypedTensor<Finite>` | Lehnt `NaN`, `+Inf` und `-Inf` ab |
| `TypedTensor<Unverified>` | `.verify_mask_safe(&ctx, op)` | `TypedTensor<MaskSafe>` | Lehnt `NaN` und `+Inf` ab; erlaubt `-Inf` |
| `TypedTensor<Finite>` | `.into_mask_safe()` | `TypedTensor<MaskSafe>` | Kostenlose Erweiterung (`Finite ⊂ MaskSafe`) |
| `TypedTensor<Finite>` + `Finite` | `add_finite(&ctx, &a, &b)` | `TypedTensor<Finite>` | Lehnt Überlauf nach `±Inf` ab |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `TypedTensor<MaskSafe>` | Obere Dreiecksmaske mit `0.0` / `-Inf` |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `TypedTensor<MaskSafe>` | Addiert Kausal-/Padding-Maske; lehnt `NaN` / `+Inf` ab |
| `TypedTensor<MaskSafe>` | `softmax_mask_safe(&ctx, &logits)` | `TypedTensor<Finite>` | **Bereinigt** `-Inf -> 0.0` (selbst reine `-Inf`-Zeilen werden zu `0.0`, niemals `NaN`) |
| `TypedTensor<MaskSafe>` | `log_softmax_mask_safe(&ctx, &logits)` | `TypedTensor<MaskSafe>` | Belässt maskierte `-Inf`-Einträge als `-Inf`; lehnt `NaN` / `+Inf` ab |

### 6.2 Rust-Durchgang: SCHLECHT (Kompilierfehler) vs. GUT (kompiliert sauber)

**SCHLECHT — kompiliert NICHT (`MaskSafe` oder `Unverified` können sich nicht in `add_finite` einschleichen):**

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

**GUT — zuerst `MaskSafe -> Finite` über `softmax_mask_safe` bereinigen:**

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

### 6.3 C++20-Durchgang (`cpp/include/synop/tensor.hpp`, C++20 `requires`)

C++20 erzwingt exakt denselben Typestate mit 8-Byte-`static_assert(sizeof(TypedTensor<State>) == sizeof(void*))` und C++20-Concepts (`requires std::is_same_v<State, ...>`):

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

C# spiegelt exakt diese Kompilierzeit-API über `TypedTensor<FiniteState>`, `TypedTensor<MaskSafeState>`, `TypedTensor<UnverifiedState>` und Erweiterungsmethoden in `TypedTensorOps` (`AddFinite`, `ApplyAdditiveMask`, `SoftmaxMaskSafe`, `LogSoftmaxMaskSafe`).

---

## 7. Schicht 5 — Lock-freier 4-Byte-`DeviceNumericStatus`-Latch & affines `VerifiedGrads<'a>`

### 7.1 Warum separate NaN-Prüfkernel Bandbreite kosten

Bei einem 7B–70B-Parameter-Modell verdoppelt der Start eines separaten `is_finite`-Reduktionskernels nach jeder Operation den HBM-Verkehr und erzwingt häufige CPU-GPU-Synchronisationspausen. SynOP eliminiert beides durch einen **4-Byte-lock-freien Latch** (`synop_compute::DeviceNumericStatus`, realisiert über ein einzelnes `AtomicU32` auf der CPU oder ein 4-Byte-`atomicOr`-Flag auf der GPU):

| Bits | Maske | Konstante | Bedeutung |
| :--- | :--- | :--- | :--- |
| Bit 31 | `0x8000_0000` | `FLAG_NAN` | Mindestens ein `NaN` seit dem letzten Zurücksetzen beobachtet |
| Bit 30 | `0x4000_0000` | `FLAG_POS_INF` | Mindestens ein `+Inf` seit dem letzten Zurücksetzen beobachtet |
| Bit 29 | `0x2000_0000` | `FLAG_NEG_INF` | Mindestens ein `-Inf` seit dem letzten Zurücksetzen beobachtet |
| Bits 0..=28 | `0x1FFF_FFFF` | `OP_TAG_MASK` | Erster auslösender `op_tag` / `OpCode` (bleibt bei Folgefehlern erhalten) |

Kernel vermerken Fehler mit einem einzigen relaxierten atomaren Schreibvorgang (ohne Host-/Device-Synchronisation). An der Grenze des Optimizer-Schritts liest und löscht `ctx.numeric_status().check_and_clear()` alle 32 Bits atomar in einer einzigen Operation.

### 7.2 Einmal nutzbares affines `VerifiedGrads<'a>` & `Optimizer::step_verified`

In `crates/synop-autograd/src/optim.rs` ist `VerifiedGrads<'a>` ein **nicht-`Copy`, nicht-`Clone` affines Capability-Token** mit privaten Feldern:
- Es lässt sich ausschließlich über `VerifiedGrads::verify(ctx, &grads)`, `VerifiedGrads::clip_and_verify(ctx, &mut grads, max_norm)` (berechnet globale L2-Norm + Endlichkeit in einem **einzigen fusionierten Speicherdurchlauf**) oder `GradScaler::try_unscale_and_verify(ctx, &mut grads)` erzeugen.
- Da es `&'a [DenseTensor]` ausleiht, verbietet Rusts Borrow Checker jegliche Mutation der Gradienten zwischen Verifikation und Optimizer-Schritt.
- `Optimizer::step_verified(&mut self, params, grads: VerifiedGrads<'_>)` **konsumiert `VerifiedGrads` per Wert**, sodass weder ungeprüfte Updates noch versehentliche Doppelschritte kompilieren.

**SCHLECHT — kompiliert NICHT (Token lässt sich weder fälschen noch doppelt anwenden):**

```rust
// 1. COMPILE ERROR: private fields prevent constructing VerifiedGrads directly!
// let forged = VerifiedGrads { grads: &grads, total_norm: FiniteF32::ONE };

// 2. COMPILE ERROR [E0382]: use of moved value `verified` (prevents accidental double-step)!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // <-- rejected by Rust borrow checker!
```

**GUT — Transaktionaler AMP-Schritt + saubere NaN-Wiederherstellung mit `GradScaler` und `synop-inspect`:**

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
(Für Layer-2-`synop_tensor::Tensor`-Handles stellt `synop_inspect::scan_non_finite(ctx, &tensor)` zudem einen direkten schreibgeschützten `(nan_count, inf_count)`-Scan bereit.)

---

## 8. Deterministischer Keyed-PRNG (`PhiloxRng` + `RngDomain`)

Ein globaler mutierbarer RNG (`torch.manual_seed`) koppelt unabhängige Subsysteme aneinander: Das Ändern einer Dropout-Rate oder das Protokollieren einer Zufallssonde verändert stillschweigend die nachgelagerte Gewichtsinitialisierung und Datenmischung.

`synop-dtype::rng` implementiert das zählerbasierte **Philox-4x32-10** (`Philox4x32`, `PhiloxKey`, `PhiloxRng`) mit vier mathematischen Garantien:
1. **Explizite `RngDomain`-Trennung**: Eindeutige 64-Bit-Tags, die durch 10-Runden-Philox-Mischung gefaltet werden (`PhiloxKey::from_seed_domain`), garantieren selbst bei identischem Benutzer-Seed null Keystream-Kollisionen zwischen Subsystemen:
   `WEIGHT_INIT`, `DROPOUT`, `DIFFUSION_INIT`, `DIFFUSION_STEP`, `DIFFUSION_TIMESTEP`, `DLM_CORRUPT`, `DLM_SAMPLE`, `DLM_REMASK`, `TOKEN_SAMPLE`, `SPEC_VERIFY`, `DATA_SHUFFLE`, `SKETCH_LINALG` und `TELEMETRY`.
2. **Kryptografisches Child-Forking (`fork`)**: `rng.fork(rank_id)` oder `rng.fork(layer_idx)` leitet über beliebig viele GPUs oder Threads deterministisch unkorrelierte Ströme ab.
3. **Kein Modulo-Bias**: `next_bounded_u32` / `next_bounded_u64` und `shuffle` nutzen Lemires exakte Multiply-High-Rejection-Methode.
4. **Keine `ln(0)`-Abstürze & volle 53-Bit-Präzision**: `next_open01_f64()` bildet strikt auf `(0.0, 1.0)` ab (sicher für Box-Muller-Normalverteilungen und Gumbel-Max `-ln(-ln(u))`) und vermeidet 24-Bit-Kategorien-Quantisierungsbias bei großen Vokabularen.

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

Wenn `synop-translate` ein PyTorch-Modell mit zustandsbehafteten `torch.randn(...)`-Aufrufen einliest, heben sowohl `DialectVerifier` (kanonischer Modus) als auch `SourceRewriter` (hybrider Rewrite-Modus) diese Aufrufe automatisch in explizit geschlüsselte `PhiloxRng`- / `jax.random.split`-Ströme an.

---

## 9. Spickzettel der Sicherheitsinvarianten

| Schicht | Mechanismus | Durchsetzung | Hot-Path-Overhead | Primäres Crate |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`, null `.unwrap()`, `clippy.toml`-`partial_cmp`-Verbot | Kompilierzeit | `0` | Alle 12 reinen Rust-Core-Crates |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | Kompilierzeit + Grenze | `0` Extra-Bytes (`NonZero`-Nische) | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall` (`ffi_guard`) + 1032B `Copy`-TLS-`ErrorSlot` | Laufzeitgrenze | 1 TLS-Cell-Clear pro FFI-Aufruf | `synop-ffi` |
| **L3** | `FiniteF32`, `FiniteF64`, `PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32` | Konstruktion + Kompilierzeit | `0` (`#[repr(transparent)]`, 4B/8B) | `synop-dtype` |
| **L4** | `TypedTensor<Unverified \| Finite \| MaskSafe>` (`PhantomData`) | Kompilierzeit + Eingang | `0` Bytes (`size_of == DenseTensor`) | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | 4B `DeviceNumericStatus` + affines `VerifiedGrads<'a>` + `step_verified` | Einzelner fusionierter Pass + Kompilierzeit | `0` Extra-Speicherdurchläufe | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + Lemire-Rejection | Konstruktion + expliziter Schlüssel | 4-Wort-Blockcache (4× weniger Runden) | `synop-dtype` |

---

## 10. FAQ & Fehlerbehebung

- **Verursacht `TypedTensor<S>` Speicher- oder Laufzeit-Overhead?**
  Nein. `TypedTensor<S>` ist `#[repr(transparent)]` mit einem 0-Byte-`PhantomData<S>`-Marker (`const _`-Assertions beweisen identische Größe zu `DenseTensor` in Rust, und `static_assert(sizeof == sizeof(void*))` beweist 8 Byte in C++20). Die Validierung läuft ausschließlich an externen Eingangs- oder zustandsändernden Grenzen.
- **Warum gelingt `softmax_mask_safe` bei einer reinen `-Inf`-Zeile, statt `NaN` zurückzugeben?**
  In gepaddeten Batches variabler Länge kann bei einer vollständig gepaddeten Query-Zeile jeder Key auf `-Inf` maskiert sein. Standardmäßiges `exp(x - max)` berechnet `exp(-Inf - (-Inf)) = exp(NaN) = NaN`. `softmax_mask_safe` bildet reine `-Inf`-Zeilen explizit auf exakte `0.0`-Wahrscheinlichkeiten ab, sodass die Invariante des zurückgegebenen `TypedTensor<Finite>` stets gilt.
- **Clippy hat meinen `.partial_cmp()`-Aufruf abgelehnt — was soll ich stattdessen schreiben?**
  Validieren Sie zuerst die Endlichkeit (`FiniteF32::try_new` oder `validate_slice_f32`) und verwenden Sie anschließend `FiniteF32::cmp` oder `f32::total_cmp` / `f64::total_cmp`.
- **Wie diagnostiziere ich `SYNOP_ERR_NON_FINITE` (Code `3`) aus C++20, C# oder Java?**
  Prüfen Sie die thread-lokale Diagnosemeldung (`err.message` in `synop::Expected` / `SynopResult` / `synop_last_error_utf8`) und fragen Sie `numeric_status_snapshot()` (`has_nan`, `has_pos_inf`, `has_neg_inf`, `first_op_tag`) ab, bevor Sie mit `numeric_status_clear()` zurücksetzen.
- **Wann sollte ich `VerifiedGrads::clip_and_verify` statt `GradScaler::try_unscale_and_verify` verwenden?**
  Verwenden Sie `VerifiedGrads::clip_and_verify` für FP32-/BF16-Training, wenn Sie fusioniertes L2-Gradienten-Clipping plus Endlichkeitsprüfung in einem einzigen Durchlauf wünschen. Verwenden Sie `GradScaler::try_unscale_and_verify` für FP16-AMP-Training, damit dynamisches Loss-Scale-Unscaling, Überlauferkennung, automatisches Backoff und Schritt-Überspringen atomar vor dem Ausleihen von `&mut params` stattfinden.
