# 02 — Sicherheits- & Numerische Integritätsarchitektur

Deep-Learning-Frameworks kämpfen im Produktivbetrieb regelmäßig mit stillen Fehlern: Null-Gerätezeigern nach OOM oder Null-Byte-Allokationen, unbemerkter `NaN`/`Inf`-Ausbreitung durch kausale Attention-Masken oder Mixed-Precision-Backward-Pässe sowie nicht-deterministischer Mutation globaler Zufallszahlengeneratoren (RNG).

SynOP behandelt **die Eliminierung von NULL, NaN und Inf als erstklassige Invariante des Typsystems** — nicht als nachträgliche Fehlerbehandlung.

---

## 1. Das Fünf-Schichten-Abwehrmodell

```mermaid
flowchart LR
    L1["1. Crate-Grenze<br/>#![forbid(unsafe_code)]<br/>0 produktive .unwrap()"]
    L2["2. Physischer NULL-Ausschluss<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. Domänenspezifische Skalar-Newtypes<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. Zero-Byte-Typestate<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. Zero-Extra-Pass-Latch<br/>4B DeviceNumericStatus<br/>Affines VerifiedGrads&lt;'a&gt;"]

    L1 --> L2 --> L3 --> L4 --> L5
```

---

## 2. Crate-weite `unsafe`-Eindämmung & null `.unwrap()`

- **Reine Rust-Kern-Crates** (`synop-dtype`, `synop-opschema`, `synop-dist`, `synop-graph`, `synop-tensor`, `synop-autograd`, `synop-nn`, `synop-vision`, `synop-audio`, `synop-3d`, `synop-inspect`, `synop-model`, `synop-serve`, `synop-framework`, `synop-translate`) erzwingen `#![forbid(unsafe_code)]` direkt im Crate-Root.
- **Isolation von `unsafe`**: `unsafe`-Code existiert ausschließlich in OS-/Hardware-Grenzmodulen (`synop-hal::pal`, dynamischen Gerätetreiber-Loadern sowie FFI-ABI-Einstiegspunkten in `synop-ffi` / `synop-node`) und ist anhand expliziter Invarianten auditiert.
- **Kein produktives `.unwrap()`**: Produktivcode gibt typisierte Fehler (`ComputeError`, `HalError`, `InspectError`, `TranslateError` usw.) zurück, statt Panics auszulösen.
- **Verbot NaN-unsicherer Ordnung**: `clippy.toml` untersagt `partial_cmp` zugunsten totaler Ordnung (`f32::total_cmp` / `f64::total_cmp`), sodass `NaN` niemals stillschweigend Sortierungen, `argmax` oder Top-$k$-Routing verfälscht.

---

## 3. Physischer NULL-Ausschluss (`synop-hal`)

Null-Byte-Tensoren und unallokierte Puffer sind eine häufige Ursache für Nullzeiger-Dereferenzierungen über GPU-Treiber und C-FFI-Grenzen hinweg.

SynOP trennt den zugrunde liegenden Speicher in `synop-hal` strukturell auf:

- `DeviceAddr(NonZeroU64)`: Ein allokierter Gerätezeiger ist auf Typebene garantiert ungleich null. Der Aufruf `DeviceAddr::new(0)` liefert `Err(HalError::NullPointer)`.
- `DeviceBacking`:
  - `DeviceBacking::Empty` — View oder Tensor der Größe 0; kann nicht als Geräteadresse dereferenziert werden.
  - `DeviceBacking::Allocated { addr: DeviceAddr, bytes: usize, ... }` — physisch nicht-leere Allokation.
- Über die C99-/C++20-/C#-/Java-FFI (`synop-ffi`) passiert jedes opake Handle eine Null-Prüf-Firewall sowie eine Thread-lokale `PanicFirewall` (`catch_unwind` + Fehlercode + `synop_last_error_message()`), sodass Rust-Panics niemals über ABI-Grenzen hinweg abwickeln.

---

## 4. Domänenspezifische numerische Newtypes (`synop-dtype`)

Hyperparameter, Wahrscheinlichkeiten, Verlustgewichte und Lernraten werden einmalig bei der Konstruktion über Zero-Overhead-Newtypes validiert:

| Typ | Invariante | Typische Verwendung |
| :--- | :--- | :--- |
| `FiniteF32` / `FiniteF64` | `v.is_finite()` (weist `NaN`, `+Inf`, `-Inf` ab) | Verluste, Belohnungen, Gradienten-Clips, Temperaturen |
| `PositiveF32` / `PositiveF64` | `v.is_finite() && v > 0.0` | `eps`, Lernraten, Varianz-Untergrenzen, RoPE-`theta` |
| `NonNegativeF32` | `v.is_finite() && v >= 0.0` | Weight Decay, L1/L2-Normen, KL-Strafen |
| `UnitIntervalF32` | `0.0 <= v <= 1.0` | Dropout-Raten, EMA-Decay, PPO-Clip $\epsilon$ |
| `LogProbF32` | `v.is_finite() && v <= 0.0` | Token-Log-Wahrscheinlichkeiten in RLVR (`GRPO`, `PPO`, `DPO`) |

---

## 5. Zero-Byte-Phantom-Typestate: `TypedTensor<S>` (`synop-compute`)

Kausale Attention-Masken enthalten vor `softmax` legitimerweise $-\infty$ (`-inf`). Würde man alle Tensoren pauschal als „endlich“ behandeln, müsste man entweder Standard-Kausalmaskierung verbieten oder die NaN/Inf-Prüfung komplett abschalten.

SynOP löst dieses Problem durch einen **Zero-Byte-`PhantomData`-Typestate** (`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()`):

- `TypedTensor<Unverified>`: Neu geladener oder extern importierter Tensor; muss vor dem Eintritt in sichere Rechen-Pipelines verifiziert werden.
- `TypedTensor<Finite>`: Nachweislich frei von `NaN` und `±Inf`.
- `TypedTensor<MaskSafe>`: Nachweislich frei von `NaN` und `+Inf`; erlaubt `-Inf` ausschließlich für additive Attention-Masken.

### Zustandsübergänge (zur Kompilierzeit erzwungen)

```
DenseTensor / Unverified
   ├── verify_finite() ──────────▶ TypedTensor<Finite>
   └── causal_mask_f32() ────────▶ TypedTensor<MaskSafe>

TypedTensor<Finite> + TypedTensor<MaskSafe>
   └── apply_additive_mask() ────▶ TypedTensor<MaskSafe>
           └── softmax_mask_safe() ──▶ TypedTensor<Finite>   (purifies -inf -> 0.0!)
```

Genau dieser Typestate bleibt nicht nur in Rust (`synop_compute::TypedTensor<S>`) erhalten, sondern auch in **C++20** (`synop::TypedTensor<synop::FiniteState>` / `MaskSafeState` / `UnverifiedState`, ohne Laufzeit-Overhead) und **C#** (`TypedTensor<FiniteState>`).

---

## 6. Zero-Extra-Pass-Numeric-Latch & affines `VerifiedGrads<'a>`

Jeden Gradiententensor in einem separaten Kernel zu prüfen, verschwendet bei großen Modellen wertvolle Speicherbandbreite. SynOP setzt daher auf ein zweistufiges Zero-Extra-Pass-Design:

1. **4-Byte Lock-Free `DeviceNumericStatus`-Latch**: Compute-Kernel und Backward-Pässe setzen atomar Bitflags (`HAS_NAN`, `HAS_INF`, `HAS_SUBNORMAL`), während die Ausgaben im selben Speicherdurchlauf geschrieben werden.
2. **Affines `VerifiedGrads<'a>`-Token**:
   - `verify_grads(...)` prüft den Latch bzw. die Gradientenpuffer und erzeugt genau dann ein einmalig verwendbares `VerifiedGrads<'a>`-Capability-Token, wenn sämtliche Gradienten endlich sind.
   - `Optimizer::step_verified(&mut self, verified: VerifiedGrads<'_>)` **konsumiert** das Token by-value und garantiert zur Kompilierzeit, dass ein Optimiererschritt keine korrupten `NaN`/`Inf`-Gradienten auf Modellparameter anwenden kann.

---

## 7. Deterministischer Keyed-PRNG (`PhiloxRng`)

Globaler, veränderlicher RNG-Zustand zerstört die Reproduzierbarkeit über Multi-GPU-, Multi-Threaded- und Cross-Framework-Läufe hinweg.

- `synop-dtype::PhiloxRng` implementiert den zählerbasierten **Philox-4x32-10** mit expliziter Domänentrennung (`RngDomain::WEIGHT_INIT`, `RngDomain::DROPOUT`, `RngDomain::SAMPLING`, `RngDomain::EXPLORATION`).
- Wenn `synop-translate` ein PyTorch-Modell mit zustandsbehaftetem `torch.randn(...)` einliest, heben sowohl `DialectVerifier` (kanonischer Modus) als auch `SourceRewriter` (hybrider Rewrite-Modus) diesen Aufruf automatisch in explizite, schlüsselbasierte `PhiloxRng`- bzw. `jax.random.split`-Streams an.
