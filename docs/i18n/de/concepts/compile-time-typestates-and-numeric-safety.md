# Was sind Compile-Time-Typestates und numerische Sicherheit?

:::tldr
- **Ziel** | Verstehen, wie 0-Byte-Rust-Typestates, ein 4-Byte-Atomar-Latch und affine Gradient-Tokens stille `NaN`/`Inf`-Korruption verhindern.
- **Zustände** | `Unverified` -> `MaskSafe` (`-Inf` erlaubt) -> `Finite` (kein `NaN`, kein `±Inf`) -> `VerifiedGrads<'a>`
- **Kosten** | `0 B` Laufzeit-Speicheroverhead für `PhantomData<M>`; lock-freies einzelnes `AtomicU32`-Latch zwischen Schrittgrenzen.
:::

---

## 1. Was ist ein Rust-Typestate?

Ein **Typestate** codiert die Laufzeitinvariante eines Werts direkt in seinen Compile-Time-Typparameter. In `synop-compute` umschließt `TypedTensor<M>` einen `DenseTensor` zusammen mit `PhantomData<M>` per `#[repr(transparent)]`.

Eine Compile-Time-`const`-Assertion beweist `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()` für alle drei Zustände. Das Typsystem weist ungültige Aufrufe bereits zur Kompilierzeit zurück, ohne ein einziges zusätzliches Byte zu allozieren.

:::cards
@card [ZUSTAND] `Unverified` (Eingang)
Kapselt rohe Tensoren aus FFI, Festplatten-Checkpoints oder externen Aufrufern über `TypedTensor::from_raw`. Darf nicht in Kernel nur für endliche Werte eintreten, bevor eine Hochstufung erfolgt.

@card [ZUSTAND] `MaskSafe` (Kein `NaN` / `+Inf`)
Weist `NaN` und `+Inf` ab, erlaubt jedoch `-Inf` für kausale und Padding-Attention-Masken. Direkt erstellt mit `causal_mask_f32` oder `verify_mask_safe`.

@card [ZUSTAND] `Finite` (Strikt endlich)
Nachweislich frei von `NaN`, `+Inf` und `-Inf` für Gewichte, Aktivierungen, Losses und RL-Tensoren. Lässt sich über `into_mask_safe` kostenfrei auf `MaskSafe` ausweiten.

@card [LATCH] `DeviceNumericStatus` (`4 B`)
Ein einzelnes `AtomicU32`, das `FLAG_NAN` (Bit 31), `FLAG_POS_INF` (Bit 30), `FLAG_NEG_INF` (Bit 29) und das erste `op_tag` (Bits 0..=28) festhält. Vermeidet Host/Device-Stalls pro Kernel.
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: from_raw(DenseTensor)
    Unverified --> Finite: verify_finite() [NaN, +Inf, -Inf abweisen]
    Unverified --> MaskSafe: verify_mask_safe() [NaN, +Inf abweisen]
    Finite --> MaskSafe: into_mask_safe() [0-Kosten-Ausweitung]
    Finite --> Finite: add_finite() [Überlauf geprüft]
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() [bereinigt -Inf-Zeilen]
```

---

## 2. Warum rohes `f32` und `void*` stille ML-Korruption verursachen

In Standard-Tensor-APIs teilen sich eine kausale Maske mit `-Inf`, ein gültiger Gewichtstensor und ein beschädigter `NaN`-Gradient denselben Laufzeittyp. Eine einzige vergessene Prüfung trägt `NaN` in die Momentum-Puffer des Optimizers und ruiniert stundenlanges Training.

Jeden Tensor nach jeder Operation per blockierender Host-Synchronisation zu prüfen, zerstört den Durchsatz. SynOP trennt Compile-Time-Verträge von der Laufzeitprüfung, sodass Kontrollen nur an Vertrauensgrenzen und Schrittabschlüssen stattfinden.

:::compare
@col bad Rohes `f32` / untypisierte Tensor-APIs
- Gewichte, Masken mit `-Inf` und ungeprüfte FFI-Puffer teilen sich einen einzigen Typ.
- Eine fehlende Masken- oder NaN-Prüfung scheitert still, bis der Loss tausende Schritte später `nan` ausgibt.
- `step(params, grads)` des Optimizers akzeptiert vergiftete Gradienten ohne Widerstand des Compilers.
- Ein `cudaDeviceSynchronize()` pro Op zur Wertkontrolle blockiert GPU-Pipelines.

@col good SynOP-Typestates + `DeviceNumericStatus` + `VerifiedGrads`
- Versiegeltes `NumericState` verhindert zur Kompilierzeit, dass `Unverified`-Tensoren in `add_finite` gelangen.
- `softmax_mask_safe` konsumiert `MaskSafe` (einschließlich reiner `-Inf`-Zeilen) und liefert nachweislich `Finite`-Wahrscheinlichkeiten.
- Heiße Kernel vermerken Fehler in einem 4-Byte-`AtomicU32`-Latch, ohne die Pipeline zu blockieren.
- `Optimizer::step_verified` verlangt ein nicht fälschbares `VerifiedGrads<'a>`-Token mit privaten Feldern.
:::

---

## 3. Durchgängiger Ablauf der numerischen Sicherheit

Das 4-Byte-Latch `DeviceNumericStatus` arbeitet bei jedem Optimizer-Schritt mit `VerifiedGrads<'a>` und `GradScaler::try_unscale_and_verify` zusammen. Da `VerifiedGrads<'a>` ein `&'a [DenseTensor]` hält, blockiert Rusts Borrow Checker jegliche Mutation der Gradienten, solange das Token lebt.

```mermaid
sequenceDiagram
    autonumber
    participant Kernel as Compute-Kernel / FFI
    participant Latch as DeviceNumericStatus (4B AtomicU32)
    participant Scaler as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Kernel->>Latch: record(op_tag, kind) bei NaN / +Inf / -Inf
    Note over Kernel,Latch: Lock-freies CAS bewahrt erstes op_tag und verodert Fehlerbits
    Scaler->>Latch: check_and_clear()
    alt Latch gesetzt oder nicht-endlicher Gradient gefunden
        Latch-->>Scaler: Err(NonFinite)
        Scaler-->>Opt: Ok(None) — Skalierung reduziert, Parameter unverändert
    else Alle Gradienten endlich und Latch sauber
        Scaler->>Scaler: Verschmolzener Single-Pass L2-Norm- + Endlichkeitscheck (+ opt. Clip)
        Scaler-->>Opt: Ok(VerifiedGrads&lt;'a&gt;) [private Felder]
        Opt->>Opt: Gewichte sicher mit verifizierten Gradienten aktualisieren
    end
```

:::steps
#### 1. Externe Eingaben als `Unverified` markieren
Kapseln Sie nicht vertrauenswürdige Tensoren aus FFI, Datenträger oder Nutzerpuffern in `TypedTensor::<Unverified>::from_raw`. Direkte Aufrufe von `add_finite` oder `apply_additive_mask` schlagen beim Kompilieren fehl.

#### 2. An der Eingangsgrenze hochstufen
Rufen Sie `verify_finite` für Gewichte und Aktivierungen auf, oder `verify_mask_safe`, wenn `-Inf`-Masken erwartet werden. Jeder abgewiesene Wert setzt das Fehlerbit in `ctx.numeric_status()`.

#### 3. Maskierte Logits über `softmax_mask_safe` bereinigen
`apply_additive_mask` erzeugt `TypedTensor<MaskSafe>`, und `log_softmax_mask_safe` erhält `MaskSafe`. Durch `softmax_mask_safe` werden vollständig maskierte `-Inf`-Zeilen in endliche `0.0`-Wahrscheinlichkeiten überführt und als `TypedTensor<Finite>` zurückgegeben.

#### 4. Gewichte nur mit `VerifiedGrads<'a>` fortschreiben
Rufen Sie `VerifiedGrads::verify`, `VerifiedGrads::clip_and_verify` oder `GradScaler::try_unscale_and_verify` auf. Jede Funktion prüft Gradienten in einem einzigen verschmolzenen Durchlauf auf L2-Norm und Endlichkeit, leert `DeviceNumericStatus` und übergibt das affine Token an `Optimizer::step_verified`.
:::

---

## 4. Bit-Layout & Vertragsreferenz

:::details `DeviceNumericStatus`-Bit-Layout & Typestate-Beweise
| Symbol | Layout / Signatur | Garantie |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` | `0 B` Overhead; Compile-Time-Gleichheit von `size_of` mit `DenseTensor`. |
| `FLAG_NAN` | Bit 31 (`1u32 << 31`) | Gesetzt, sobald ein Kernel `NaN` beobachtet. |
| `FLAG_POS_INF` | Bit 30 (`1u32 << 30`) | Gesetzt, sobald ein Kernel `+Inf` beobachtet. |
| `FLAG_NEG_INF` | Bit 29 (`1u32 << 29`) | Gesetzt, sobald ein Kernel `-Inf` beobachtet. |
| `OP_TAG_MASK` | Bits 0..=28 (`0x1FFF_FFFF`) | Bewahrt das erste verursachende `op_tag` ungleich null bei nebenläufigen Schreibzugriffen. |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | Private Felder verhindern Fälschungen; unveränderlicher Borrow blockiert gleichzeitige Gradientenmutation. |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | Bei Überlauf wird `scale` reduziert, `skipped_steps` erhöht, das Latch geleert und `Ok(None)` zurückgegeben. |
:::
